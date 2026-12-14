"""Process-level checks of first-start recovery, not just ticket replay."""

import json
import sqlite3
import subprocess
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

LAB = Path(__file__).with_name("lab.py").resolve()
CRASH_AT_SQL = """
import os
import sys
import lab

prefix, script, *args = sys.argv[1:]
connect = lab.sqlite3.connect

def instrument(*args, **kwargs):
    db = connect(*args, **kwargs)
    def stop(statement):
        if statement.lstrip().startswith(prefix):
            os._exit(86)
    db.set_trace_callback(stop)
    return db

lab.sqlite3.connect = instrument
sys.argv = [script, *args]
lab.main()
"""


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.db = self.root / "workflow.db"

    def call(self, *args, python_args=None):
        if python_args is None:
            python_args = [str(LAB)]
        return subprocess.run(
            [sys.executable, *python_args, "--db", str(self.db), *args],
            cwd=LAB.parent, capture_output=True, text=True, timeout=20,
        )

    def draft(self, order="ORD-1001", **kwargs):
        return self.call("draft", "--order", order, "--issue", "damaged", **kwargs)

    def test_interrupted_bootstrap_can_retry_on_same_path(self):
        for i, prefix in enumerate(("CREATE TABLE IF NOT EXISTS tickets", "INSERT INTO drafts")):
            with self.subTest(prefix=prefix):
                self.db = self.root / f"bootstrap-{i}.db"
                stopped = self.draft(python_args=["-c", CRASH_AT_SQL, prefix, str(LAB)])
                self.assertEqual(stopped.returncode, 86, stopped.stderr)
                retry = self.draft()
                self.assertEqual(retry.returncode, 0, retry.stderr)
                self.assertEqual(json.loads(retry.stdout)["ticket_count"], 0)

    def test_concurrent_first_drafts_share_one_bootstrap(self):
        count = 12
        barrier = threading.Barrier(count, timeout=10)

        def create(index):
            order = "ORD-1001" if index % 2 else "ORD-1002"
            barrier.wait()
            return self.draft(order)

        with ThreadPoolExecutor(max_workers=count) as pool:
            results = list(pool.map(create, range(count)))
        self.assertEqual([r.stderr for r in results if r.returncode], [])
        states = [json.loads(r.stdout) for r in results]
        self.assertEqual(len({s["draft_id"] for s in states}), 2)
        self.assertTrue(all(s["status"] == "pending" and s["ticket_count"] == 0 for s in states))
        with sqlite3.connect(self.db) as workflow:
            self.assertEqual(workflow.execute("SELECT COUNT(*) FROM drafts").fetchone(), (2,))

    def test_nonempty_provider_without_workflow_is_not_rebootstrapped(self):
        initial = self.draft()
        self.assertEqual(initial.returncode, 0, initial.stderr)
        draft_id = json.loads(initial.stdout)["draft_id"]
        for command in ("approve", "run"):
            result = self.call(command, "--draft-id", draft_id)
            self.assertEqual(result.returncode, 0, result.stderr)
        previous = self.db.rename(self.root / "saved.db")
        blocked = self.draft("ORD-1002")
        self.assertNotEqual(blocked.returncode, 0)
        self.assertIn("restore the matching pair", blocked.stderr)
        previous.replace(self.db)
        existing = self.call("status", "--draft-id", draft_id)
        self.assertEqual(existing.returncode, 0, existing.stderr)
        self.assertEqual(json.loads(existing.stdout)["ticket_count"], 1)


if __name__ == "__main__":
    unittest.main()
