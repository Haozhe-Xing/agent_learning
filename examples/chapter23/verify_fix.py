"""Run the ranking workshop's acceptance checks and print the first passing patch."""

import shutil
import subprocess
import sys
import tempfile
from difflib import unified_diff
from pathlib import Path


CHAPTER = Path(__file__).resolve().parent
WORKSHOP = Path("examples/opencode-workshop")
RANKING_PATH = (WORKSHOP / "ranking.py").as_posix()


def check(workshop):
    return subprocess.run(
        [sys.executable, "-E", "-B", "check_ranking.py"],
        cwd=workshop, capture_output=True, text=True, check=False,
    )


def verdict(result):
    lines = (result.stderr or result.stdout).strip().splitlines()
    return lines[-1] if lines else f"Check exited with status {result.returncode}"


def verify_candidates(fixture, candidates):
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        workshop = root / WORKSHOP
        workshop.mkdir(parents=True)
        for name in ("ranking.py", "check_ranking.py"):
            shutil.copyfile(fixture / name, workshop / name)

        baseline = check(workshop)
        if baseline.returncode == 0:
            print("Baseline passes; no patch needed.", file=sys.stderr)
            return 0
        print(f"Baseline: {verdict(baseline)}", file=sys.stderr)

        for patch in candidates:
            # Each proposal starts with the same source and the same acceptance test.
            shutil.copyfile(fixture / "ranking.py", workshop / "ranking.py")
            applied = subprocess.run(
                ["git", "apply", "--no-index", f"--include={RANKING_PATH}", str(patch)],
                cwd=root, capture_output=True, text=True, check=False,
            )
            if applied.returncode:
                print(f"{patch.name}: {applied.stderr.strip()}", file=sys.stderr)
                continue
            result = check(workshop)
            print(f"{patch.name}: {verdict(result)}", file=sys.stderr)
            if result.returncode == 0:
                # Generate the reviewed change from the file that passed the checks.
                before = (fixture / "ranking.py").read_text(encoding="utf-8")
                after = (workshop / "ranking.py").read_text(encoding="utf-8")
                sys.stdout.writelines(unified_diff(
                    before.splitlines(keepends=True), after.splitlines(keepends=True),
                    fromfile=f"a/{RANKING_PATH}", tofile=f"b/{RANKING_PATH}",
                ))
                return 0
        print("No proposal passed the acceptance check.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    proposals = sorted((CHAPTER / "proposals").glob("*.patch"))
    sys.exit(verify_candidates(CHAPTER.parent / WORKSHOP.name, proposals))
