"""Exercise the offline modules printed in both editions of section 8.5."""

import re
import runpy
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

SOURCE = Path(__file__).resolve().parents[2] / "src"
FILES = (
    "harness/tool_registry.py",
    "harness/validation_gate.py",
    "harness/loop_detector.py",
    "check_gate.py",
)


class HarnessGateTest(unittest.TestCase):
    def test_offline_exercise(self):
        for lang in ("zh", "en"):
            with self.subTest(lang=lang), TemporaryDirectory() as folder:
                chapter = SOURCE / lang / "chapter_harness/05_practice_harness_builder.md"
                text = chapter.read_text(encoding="utf-8")
                blocks = dict(re.findall(r"^\x60{3}python\n# ([\w/]+\.py)\n(.*?)^\x60{3}$",
                                         text, re.MULTILINE | re.DOTALL))
                root = Path(folder)
                (root / "harness").mkdir()
                (root / "harness/__init__.py").touch()
                for name in FILES:
                    (root / name).write_text(blocks[name], encoding="utf-8")
                module = runpy.run_path(str(root / "harness/loop_detector.py"))
                detector = module["HarnessLoopDetector"](threshold=1)
                self.assertIsNone(detector.record_edit("a.py"))
                self.assertIsNone(detector.record_edit("b.py"))
                self.assertEqual(detector.record_edit("a.py").edit_count, 2)
                result = subprocess.run(
                    [sys.executable, "check_gate.py"], cwd=root, timeout=90,
                    capture_output=True, text=True,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.splitlines(), ["False", "False", "True"])


if __name__ == "__main__":
    unittest.main()
