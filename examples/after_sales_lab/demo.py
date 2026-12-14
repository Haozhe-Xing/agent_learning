"""Run the reader's workflow from a fresh pair of temporary databases."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

LAB = Path(__file__).with_name("lab.py")


def call(db: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(LAB), "--db", str(db), *args],
        check=False,
        capture_output=True,
        text=True,
        timeout=15,
    )


def expect(db: Path, *args: str, code: int = 0) -> dict:
    result = call(db, *args)
    if result.returncode != code:
        raise RuntimeError(
            f"{args}: expected exit {code}, received {result.returncode}: {result.stderr}"
        )
    data = json.loads(result.stdout)
    if not isinstance(data, dict):
        raise RuntimeError(f"{args}: expected a JSON record")
    return data


def check(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def demo(db: Path) -> None:
    draft = expect(db, "draft", "--order", "ORD-1001", "--issue", "damaged")
    draft_arg = ("--draft-id", draft["draft_id"])
    check(draft["status"] == "pending" and draft["evidence"], "Missing pending draft or evidence.")
    print(f"draft: {draft['status']}; policy={draft['policy_id']}; evidence={draft['evidence']}")

    attempt = call(db, "run", *draft_arg)
    check(attempt.returncode != 0, "An unapproved write was accepted.")
    pending = expect(db, "status", *draft_arg)
    check(pending["status"] == "pending" and pending["ticket_count"] == 0,
          "An unapproved attempt changed the workflow or provider.")
    print(f"write before approval: rejected; tickets={pending['ticket_count']}")

    approved = expect(db, "approve", *draft_arg)
    check(approved["status"] == "approved", "Approval was not recorded.")
    expect(db, "run", *draft_arg, "--stop-after-write", code=75)
    interrupted = expect(db, "status", *draft_arg)
    check(interrupted["status"] == "approved" and interrupted["ticket_count"] == 1
          and interrupted.get("ticket_id") is None,
          "The simulated stop did not land between the provider commit and verification.")
    print(f"after injected stop (exit 75): {interrupted['status']}; tickets={interrupted['ticket_count']}")

    first = expect(db, "run", *draft_arg)
    second = expect(db, "run", *draft_arg)
    final = expect(db, "status", *draft_arg)
    ticket_id = first["ticket_id"]
    check(
        bool(ticket_id)
        and all(item["status"] == "verified" and item["ticket_id"] == ticket_id
                for item in (first, second, final))
        and final["ticket_count"] == 1,
        "Recovery did not preserve exactly one verified provider ticket.",
    )
    print(f"retry twice: {final['status']}; ticket={ticket_id}; tickets={final['ticket_count']}")


if __name__ == "__main__":
    with TemporaryDirectory(prefix="after-sales-lab-") as directory:
        demo(Path(directory) / "workflow.sqlite3")
