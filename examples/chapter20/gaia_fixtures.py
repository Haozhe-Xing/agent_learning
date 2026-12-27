"""Verify teaching fixtures against a user-supplied official GAIA scorer.

Uses the exact leaderboard scorer revision linked in §20.2. No model,
benchmark answers, or scorer implementation are bundled or downloaded.
"""

import argparse
from contextlib import redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path

SCORER_SHA256 = "0d44c07f3046eec521697c22e3eaca8719cc81e422a8eaf32695c5f22bdac6e2"
FIXTURES = (
    ("Paris", "Paris", True),
    ("The answer is Paris.", "Paris", False),
    ("0.12345641", "0.12345644", False),
    ("1,23", "12,3", False),
    ("sea gull", "seagull", True),
)


def verify(path: Path) -> list[dict]:
    source = path.read_bytes()
    if hashlib.sha256(source).hexdigest() != SCORER_SHA256:
        raise ValueError("Use the official scorer from the exact revision linked in §20.2.")
    # Run only the bytes we verified, without consulting a local bytecode cache.
    namespace = {"__name__": "official_gaia_scorer"}
    exec(compile(source, str(path), "exec"), namespace)
    question_scorer = namespace["question_scorer"]

    results = []
    for prediction, reference, expected in FIXTURES:
        with redirect_stdout(StringIO()):
            correct = bool(question_scorer(prediction, reference))
        if correct != expected:
            raise AssertionError((prediction, reference, expected, correct))
        results.append({"prediction": prediction, "reference": reference, "correct": correct})
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scorer", type=Path)
    args = parser.parse_args()
    print(json.dumps(verify(args.scorer), indent=2))
