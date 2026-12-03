import contextlib
import io
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from verify_fix import CHAPTER, WORKSHOP, check, verify_candidates


class RankingWorkshopTest(unittest.TestCase):
    def run_verifier(self, sandbox, proposals, expected_status):
        with contextlib.redirect_stdout(io.StringIO()) as output, contextlib.redirect_stderr(io.StringIO()) as log:
            self.assertEqual(verify_candidates(sandbox, proposals), expected_status, log.getvalue())
            return output.getvalue()

    def test_reviewable_patch_and_negative_control(self):
        fixture = CHAPTER.parent / WORKSHOP.name
        proposals = sorted((CHAPTER / "proposals").glob("*.patch"))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sandbox = root / WORKSHOP
            sandbox.mkdir(parents=True)
            for name in ("ranking.py", "check_ranking.py"):
                shutil.copyfile(fixture / name, sandbox / name)

            self.assertEqual(self.run_verifier(sandbox, proposals[:1], expected_status=1), "")
            accepted = self.run_verifier(sandbox, proposals, expected_status=0)
            self.assertNotEqual(check(sandbox).returncode, 0)
            subprocess.run(
                ["git", "apply", "--no-index", "-"], input=accepted, text=True, cwd=root, check=True,
            )
            self.assertEqual(check(sandbox).returncode, 0)
            self.assertEqual((fixture / "check_ranking.py").read_bytes(), (sandbox / "check_ranking.py").read_bytes())
            self.assertEqual(self.run_verifier(sandbox, proposals, expected_status=0), "")
