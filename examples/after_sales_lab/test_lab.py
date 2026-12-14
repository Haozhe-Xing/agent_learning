"""White-box checks: a changed draft or receipt must never authorize a ticket."""

import json
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path


class ApprovalAndReceiptTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.workflow = Path(tmp.name) / "case.db"
        self.provider = Path(str(self.workflow) + ".provider.sqlite3")
        draft = self.cli("draft", "--order", "ORD-1001", "--issue", "damaged")
        self.target = ("--draft-id", draft["draft_id"])
        self.cli("approve", *self.target)

    def cli(self, *args, code=0):
        result = subprocess.run(
            [sys.executable, Path(__file__).with_name("lab.py"), "--db", self.workflow, *args],
            text=True, capture_output=True, timeout=10,
        )
        self.assertEqual(result.returncode, code, result.stderr or result.stdout)
        return json.loads(result.stderr if code == 1 else result.stdout)

    @staticmethod
    def sql(path, statement):
        with closing(sqlite3.connect(path)) as db, db:
            return db.execute(statement).fetchall()

    def test_modified_draft_cannot_spend_old_approval(self):
        self.sql(self.workflow, "UPDATE drafts SET payload = replace(payload, '1001', '1002')")
        self.assertIn("Draft changed", self.cli("run", *self.target, code=1)["error"])
        self.assertEqual(self.sql(self.provider, "SELECT COUNT(*) FROM tickets"), [(0,)])

    def test_wrong_payload_under_same_key_is_not_a_receipt(self):
        self.cli("run", *self.target, "--stop-after-write", code=75)
        self.sql(self.provider, "UPDATE tickets SET payload = '{}'")
        self.assertIn("payload differs", self.cli("run", *self.target, code=1)["error"])
        self.assertEqual(self.sql(self.workflow, "SELECT status, ticket_id FROM drafts"),
                         [("approved", None)])
        self.assertEqual(self.sql(self.provider, "SELECT payload FROM tickets"), [("{}",)])

    def test_verified_replay_still_checks_the_ticket_id(self):
        self.cli("run", *self.target)
        self.sql(self.provider, "UPDATE tickets SET ticket_id = ticket_id + 10")
        self.assertIn("checkpoint", self.cli("run", *self.target, code=1)["error"])
        self.assertEqual(self.sql(self.provider, "SELECT COUNT(*) FROM tickets"), [(1,)])

    def test_missing_provider_is_not_silently_recreated(self):
        self.cli("run", *self.target, "--stop-after-write", code=75)
        moved = self.provider.rename(self.provider.with_suffix(".bak"))
        original_id = self.sql(moved, "SELECT ticket_id FROM tickets")[0][0]
        self.cli("run", *self.target, code=1)
        self.cli("draft", "--order", "ORD-1002", "--issue", "damaged", code=1)
        self.assertFalse(self.provider.exists())
        moved.rename(self.provider)
        recovered = self.cli("run", *self.target)
        self.assertEqual(recovered["ticket_count"], 1)
        self.assertEqual(recovered["ticket_id"], original_id)


if __name__ == "__main__":
    unittest.main()
