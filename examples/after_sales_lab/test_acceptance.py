"""Exercise the public CLI only. Each invocation starts a new Python process."""

import json
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


LAB = Path(__file__).resolve().with_name("lab.py")


class AfterSalesAcceptance(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.db = Path(workspace.name) / "my cases.sqlite"

    def invoke(self, *args):
        return subprocess.run(
            [sys.executable, "-B", LAB, "--db", self.db, *args],
            cwd=self.db.parent, capture_output=True, encoding="utf-8", timeout=15,
        )

    def cli(self, *args, exit_code=0):
        result = self.invoke(*args)
        self.assertEqual(result.returncode, exit_code, result.stderr or result.stdout)
        return json.loads(result.stdout)

    def rejected(self, *args):
        result = self.invoke(*args)
        self.assertNotEqual(result.returncode, 0, result.stdout)
        self.assertTrue(json.loads(result.stderr)["error"])

    def draft(self, order="ORD-1001"):
        return self.cli("draft", "--order", order, "--issue", "damaged")

    def check_state(self, draft_id, status, count):
        state = self.cli("status", "--draft-id", draft_id)
        self.assertEqual(state["draft_id"], draft_id)
        self.assertEqual(state["status"], status)
        self.assertEqual(state["ticket_count"], count)
        return state["ticket_id"]

    def test_invalid_requests_fail_closed(self):
        for order, issue in (
            ("ORD-UNKNOWN", "damaged"),
            ("ORD-1003", "damaged"),  # Day 8 is outside the policy window.
            ("ORD-1001", "wrong_size"),
        ):
            with self.subTest(order=order, issue=issue):
                self.rejected("draft", "--order", order, "--issue", issue)
        draft_id = self.draft()["draft_id"]  # Exercise missing IDs, not a missing DB.
        for command in ("approve", "run"):
            with self.subTest(command=command):
                self.rejected(command, "--draft-id", "nonexistent")
                self.assertNotEqual(self.invoke(command).returncode, 0)
        self.check_state(draft_id, "pending", 0)

    def test_only_the_reviewed_draft_can_create_a_ticket(self):
        first = self.draft()
        self.assertEqual(first["status"], "pending")
        self.assertEqual(first["order_id"], "ORD-1001")
        self.assertEqual(first["issue"], "damaged")
        self.assertEqual(first["policy_id"], "DAMAGE-7D-v1")
        self.assertTrue(first["evidence"].strip())
        self.assertEqual(first["proposed_action"], "create_review_ticket")
        a, b = first["draft_id"], self.draft("ORD-1002")["draft_id"]
        self.assertNotEqual(a, b)
        self.rejected("run", "--draft-id", a)
        self.check_state(a, "pending", 0)
        self.assertEqual(self.cli("approve", "--draft-id", a)["status"], "approved")
        self.check_state(a, "approved", 0)
        self.rejected("run", "--draft-id", b, "--stop-after-write")
        ticket_a = self.cli("run", "--draft-id", a)["ticket_id"]
        self.assertTrue(ticket_a)
        self.assertEqual(self.check_state(a, "verified", 1), ticket_a)
        self.check_state(b, "pending", 0)
        self.cli("approve", "--draft-id", b)
        ticket_b = self.cli("run", "--draft-id", b)["ticket_id"]
        self.assertTrue(ticket_b)
        self.assertNotEqual(ticket_b, ticket_a)
        self.assertEqual(self.check_state(b, "verified", 1), ticket_b)
        self.assertEqual(self.check_state(a, "verified", 1), ticket_a)

    def test_recover_after_provider_write_before_verification(self):
        draft_id = self.draft()["draft_id"]
        self.cli("approve", "--draft-id", draft_id)
        self.cli("run", "--draft-id", draft_id, "--stop-after-write", exit_code=75)
        # Ask a fresh process: the provider has a ticket, the workflow has no receipt.
        self.assertIsNone(self.check_state(draft_id, "approved", 1))
        recovered = self.cli("run", "--draft-id", draft_id)
        self.assertEqual(recovered["status"], "verified")
        ticket_id = recovered["ticket_id"]
        self.assertTrue(ticket_id)
        self.assertEqual(self.check_state(draft_id, "verified", 1), ticket_id)

        # Replay the entire command sequence, not just the final write.
        duplicate = self.draft()
        self.assertEqual(duplicate["draft_id"], draft_id)
        self.assertEqual(duplicate["status"], "verified")
        self.cli("approve", "--draft-id", draft_id)
        self.assertEqual(self.check_state(draft_id, "verified", 1), ticket_id)
        self.assertEqual(self.cli("run", "--draft-id", draft_id)["ticket_id"], ticket_id)
        self.assertEqual(self.check_state(draft_id, "verified", 1), ticket_id)

    def test_two_workers_converge_on_one_ticket(self):
        draft_id = self.draft()["draft_id"]
        self.cli("approve", "--draft-id", draft_id)
        with ThreadPoolExecutor(max_workers=2) as workers:
            runs = [workers.submit(self.cli, "run", "--draft-id", draft_id) for _ in range(2)]
        ticket_id = self.check_state(draft_id, "verified", 1)
        self.assertTrue(ticket_id)
        for run in runs:
            self.assertEqual(run.result()["ticket_id"], ticket_id)


if __name__ == "__main__":
    unittest.main()
