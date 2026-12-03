import sqlite3
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path


class ResumableTaskTest(unittest.TestCase):
    def test_restart_after_apply_keeps_one_report(self):
        script = Path(__file__).with_name("resumable_task.py")
        with tempfile.TemporaryDirectory() as folder:
            database = Path(folder) / "jobs.sqlite"
            steps = [
                (["start"], "proposed"),
                (["approve"], "approved"),
                (["run", "--stop-after-apply"], "applied"),
                (["run"], "verified"),
                (["run"], "verified"),
            ]
            for arguments, stage in steps:
                output = subprocess.check_output(
                    [sys.executable, script, *arguments, "--db", database], text=True,
                )
                self.assertEqual(output.strip(), f"report-001: {stage}")

            with closing(sqlite3.connect(database)) as connection:
                reports = connection.execute("SELECT job_id, content FROM artifacts").fetchall()
                self.assertEqual(reports, [("report-001", "Publish the reviewed example report.")])
