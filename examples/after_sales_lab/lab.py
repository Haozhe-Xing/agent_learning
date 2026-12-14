"""Offline after-sales Agent: propose, approve, submit and verify a local ticket."""

import argparse
import hashlib
import json
import sqlite3
import sys
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Order:
    item: str
    days_since_delivery: int


def lookup_order(order_id: str) -> Order:
    orders = {
        "ORD-1001": Order("Desk lamp", 2),
        "ORD-1002": Order("Coffee mug", 7),
        "ORD-1003": Order("Notebook", 8),
    }
    if order_id not in orders:
        raise ValueError("Unknown order")
    return orders[order_id]


def check_policy(order: Order, issue: str) -> dict[str, str]:
    if issue != "damaged" or not 0 <= order.days_since_delivery <= 7:
        raise ValueError("DAMAGE-7D-v1 only covers damage reported within 7 days")
    return {
        "policy_id": "DAMAGE-7D-v1",
        "evidence": f"Delivered {order.days_since_delivery} days ago; damage review allowed through day 7.",
    }


def plan(order_id: str, issue: str) -> str:
    """A deterministic planner can propose an action, never approve or execute it."""
    order = lookup_order(order_id)
    proposal = {
        "order_id": order_id,
        "item": order.item,
        "issue": issue,
        **check_policy(order, issue),
        "proposed_action": "create_review_ticket",
    }
    return json.dumps(proposal, sort_keys=True, separators=(",", ":"))


def fingerprint(payload: str) -> str:
    # Identical proposals in this lab mean the same case, even across restarts.
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def create_workflow_schema(workflow: sqlite3.Connection) -> None:
    workflow.execute("""
        CREATE TABLE IF NOT EXISTS drafts (
            draft_id TEXT PRIMARY KEY,
            payload TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN ('pending', 'approved', 'verified')),
            ticket_id INTEGER,
            CHECK ((status = 'verified') = (ticket_id IS NOT NULL))
        )
    """)


def create_provider_schema(provider: sqlite3.Connection) -> None:
    provider.execute("""
        CREATE TABLE IF NOT EXISTS tickets (
            ticket_id INTEGER PRIMARY KEY,
            idempotency_key TEXT NOT NULL UNIQUE,
            payload TEXT NOT NULL
        )
    """)


def load_draft(workflow: sqlite3.Connection, draft_id: str) -> sqlite3.Row:
    row = workflow.execute("SELECT * FROM drafts WHERE draft_id = ?", (draft_id,)).fetchone()
    if row is None:
        raise ValueError("Unknown draft")
    if fingerprint(row["payload"]) != draft_id:
        raise ValueError("Draft changed; do not reuse its approval")
    return row


def receipt(provider: sqlite3.Connection, draft: sqlite3.Row) -> int | None:
    row = provider.execute(
        "SELECT ticket_id, payload FROM tickets WHERE idempotency_key = ?",
        (draft["draft_id"],),
    ).fetchone()
    if row is None:
        return None
    if row["payload"] != draft["payload"]:
        raise ValueError("Provider payload differs from the approved draft")
    return row["ticket_id"]


def run(
    workflow: sqlite3.Connection, provider: sqlite3.Connection,
    draft: sqlite3.Row, stop_after_write: bool,
) -> int:
    if draft["status"] == "pending":
        raise ValueError("Approve this exact draft before running it")
    if draft["status"] == "verified":
        return 0  # The status read below still checks the stored proof.

    # The provider owns its own transaction. A retry must use the same key.
    with provider:
        provider.execute(
            """INSERT INTO tickets (idempotency_key, payload) VALUES (?, ?)
               ON CONFLICT(idempotency_key) DO NOTHING""",
            (draft["draft_id"], draft["payload"]),
        )
    if stop_after_write:
        return 75  # Simulate a lost acknowledgement before any local checkpoint.

    # A successful request is not proof. Read back the actual ticket.
    ticket_id = receipt(provider, draft)
    if ticket_id is None:
        raise ValueError("Cannot verify ticket")
    with workflow:
        workflow.execute(
            """UPDATE drafts SET status = 'verified', ticket_id = ?
               WHERE draft_id = ? AND payload = ? AND status = 'approved'""",
            (ticket_id, draft["draft_id"], draft["payload"]),
        )
    return 0


def status(provider: sqlite3.Connection, draft: sqlite3.Row) -> dict:
    # Report the provider's actual row count, independently of local progress.
    count = provider.execute(
        "SELECT COUNT(*) FROM tickets WHERE idempotency_key = ?", (draft["draft_id"],)
    ).fetchone()[0]
    if draft["status"] == "verified" and receipt(provider, draft) != draft["ticket_id"]:
        raise ValueError("Stored checkpoint does not match provider receipt")
    return {
        **json.loads(draft["payload"]),
        "draft_id": draft["draft_id"],
        "status": draft["status"],
        "ticket_id": draft["ticket_id"],  # Local proof, absent until verified.
        "ticket_count": count,
    }


def connect(path: Path, mode: str) -> sqlite3.Connection:
    db = sqlite3.connect(f"{path.as_uri()}?mode={mode}", uri=True)
    db.row_factory = sqlite3.Row
    return db


def draft_request(db: Path, store: Path, payload: str) -> dict:
    draft_id = fingerprint(payload)
    with closing(connect(db, "rwc")) as workflow, workflow:
        # Acquire the same lock before inspecting schema state, even on first
        # startup. A crash rolls back this transaction, including its DDL.
        workflow.execute("BEGIN IMMEDIATE")
        initialized = workflow.execute(
            "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'drafts'"
        ).fetchone() is not None
        if not initialized:
            with closing(connect(store, "rwc")) as provider, provider:
                provider.execute("BEGIN IMMEDIATE")
                create_provider_schema(provider)
                if provider.execute("SELECT 1 FROM tickets LIMIT 1").fetchone():
                    raise ValueError("Workflow missing; restore the matching pair of files")
            # The provider schema is durable first. Replaying bootstrap can
            # safely reuse it only while it contains no tickets.
            create_workflow_schema(workflow)

        with closing(connect(store, "rw")) as provider:
            workflow.execute(
                """INSERT INTO drafts (draft_id, payload, status) VALUES (?, ?, 'pending')
                   ON CONFLICT(draft_id) DO NOTHING""",
                (draft_id, payload),
            )
            return status(provider, load_draft(workflow, draft_id))


def execute(args: argparse.Namespace) -> int:
    db = args.db.resolve()
    store = Path(str(db) + ".provider.sqlite3")
    if args.command == "draft":
        # Validate before opening either database.
        payload = plan(args.order, args.issue)
        print(json.dumps(draft_request(db, store, payload)))
        return 0

    # Never silently recreate a missing provider for an existing workflow.
    with closing(connect(db, "rw")) as workflow, closing(connect(store, "rw")) as provider:
        code = 0
        draft = load_draft(workflow, args.draft_id)
        if args.command == "approve":
            with workflow:
                workflow.execute(
                    """UPDATE drafts SET status = 'approved'
                       WHERE draft_id = ? AND payload = ? AND status = 'pending'""",
                    (args.draft_id, draft["payload"]),
                )
        elif args.command == "run":
            code = run(workflow, provider, draft, args.stop_after_write)

        print(json.dumps(status(provider, load_draft(workflow, args.draft_id))))
        return code


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--db", required=True, type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    draft = commands.add_parser("draft", allow_abbrev=False)
    draft.add_argument("--order", required=True)
    draft.add_argument("--issue", required=True)
    for command in ("approve", "run", "status"):
        sub = commands.add_parser(command, allow_abbrev=False)
        sub.add_argument("--draft-id", required=True)
        if command == "run":
            sub.add_argument("--stop-after-write", action="store_true")
    try:
        return execute(parser.parse_args())
    except (ValueError, OSError, sqlite3.Error) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
