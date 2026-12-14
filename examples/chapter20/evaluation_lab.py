"""Offline Chapter 20 lab: paired comparisons and evidence-based gates."""

from collections import Counter
from collections.abc import Callable, Mapping
import json
import math
from statistics import mean


def is_score(value: object) -> bool:
    return type(value) in (int, float) and 0 <= value <= 1 and math.isfinite(value)


def jaccard(expected: list[str], actual: list[str]) -> float:
    """Tool-name set overlap; does not check order, multiplicity or arguments."""
    left, right = set(expected), set(actual)
    return len(left & right) / len(left | right) if left or right else 1.0


def compare(
    cases: Mapping[str, str],
    variant_a: Callable[[str], float],
    variant_b: Callable[[str], float],
    *,
    min_pairs: int,
    min_coverage: float,
) -> dict:
    """Both callables run the same cases; a failure is not a quality score."""
    if type(min_pairs) is not int or min_pairs < 1 or not is_score(min_coverage) or not min_coverage:
        raise ValueError("Declare a positive minimum pair count and coverage before comparing.")

    attempts = {}
    for case_id, query in cases.items():
        row = {}
        for name, variant in (("A", variant_a), ("B", variant_b)):
            try:
                score = variant(query)
                if not is_score(score):
                    raise ValueError("Invalid score")
                row[name] = {"score": score, "error": None}
            except Exception as error:
                row[name] = {"score": None, "error": type(error).__name__}
        attempts[case_id] = row

    pairs = {key: (row["A"]["score"], row["B"]["score"])
             for key, row in attempts.items()
             if row["A"]["score"] is not None and row["B"]["score"] is not None}
    total = len(cases)
    coverage = len(pairs) / total if total else 0.0
    readiness = len(pairs) >= min_pairs and coverage >= min_coverage
    scores_a = [a for a, _ in pairs.values()]
    scores_b = [b for _, b in pairs.values()]
    return {
        "attempted_cases": total,
        "successful_attempts": {name: sum(row[name]["error"] is None for row in attempts.values())
                                for name in ("A", "B")},
        "paired_count": len(pairs),
        "paired_case_ids": list(pairs),
        "pair_coverage": coverage,
        "status": "comparable" if readiness else "insufficient_evidence",
        "quality_A": mean(scores_a) if readiness else None,
        "quality_B": mean(scores_b) if readiness else None,
        "delta_B_minus_A": mean(b - a for a, b in pairs.values()) if readiness else None,
        "attempts": attempts,
    }


def regression(cases: Mapping[str, tuple[str, str]], agent, baselines: Mapping[str, str]) -> dict:
    """A frozen snapshot is required; 'not evaluated' never means 'passed'."""
    attempts = {}
    for case_id, (kind, query) in cases.items():
        if kind != "snapshot":
            raise ValueError(f"Unknown test type: {kind}")
        if case_id not in baselines or not isinstance(baselines[case_id], str):
            attempts[case_id] = "not_evaluated"
            continue
        try:
            answer = agent(query)
            attempts[case_id] = ("passed" if isinstance(answer, str) and
                                 answer == baselines[case_id] else "failed")
        except Exception:
            attempts[case_id] = "failed"
    counts = Counter(attempts.values())
    return {
        "total": len(cases), "passed": counts["passed"], "failed": counts["failed"],
        "not_evaluated": counts["not_evaluated"], "outcomes": attempts,
    }


def quality_gate(
    mode: str, *, ab: dict | None = None, regress: dict | None = None,
    min_pairs: int = 2, min_coverage: float = 1.0, min_reliability: float = 1.0,
    max_quality_drop: float = 0.05, min_pass_rate: float = 1.0,
) -> dict:
    """Missing/invalid required evidence blocks; optional modes are explicit."""
    if mode not in ("ab", "regression", "both"):
        raise ValueError("Select ab, regression, or both.")
    if type(min_pairs) is not int or min_pairs < 1:
        raise ValueError("min_pairs must be a positive integer.")
    if (not all(map(is_score, (min_coverage, min_reliability, max_quality_drop, min_pass_rate)))
            or min_coverage == 0 or min_reliability == 0 or min_pass_rate == 0):
        raise ValueError("Invalid gate thresholds.")

    reasons = []
    if mode in ("ab", "both"):
        data = ab if isinstance(ab, dict) else {}
        total, pairs = data.get("attempted_cases"), data.get("paired_count")
        successes = data.get("successful_attempts")
        a, b = data.get("quality_A"), data.get("quality_B")
        if (
            data.get("status") != "comparable" or type(total) is not int or type(pairs) is not int
            or not min_pairs <= pairs <= total or not isinstance(successes, dict)
            or not all(type(successes.get(v)) is int and pairs <= successes[v] <= total
                       for v in ("A", "B"))
            or not is_score(a) or not is_score(b)
        ):
            reasons.append("Missing, invalid, or insufficient A/B evidence.")
        else:
            if pairs / total < min_coverage:
                reasons.append("A/B paired coverage below minimum.")
            if successes["A"] + successes["B"] - total > pairs:
                reasons.append("A/B success counts are inconsistent with matched pairs.")
            if any(successes[v] / total < min_reliability for v in ("A", "B")):
                reasons.append("A/B reliability below minimum.")
            if a - b > max_quality_drop and not math.isclose(a - b, max_quality_drop):
                reasons.append("Paired quality dropped too far.")

    if mode in ("regression", "both"):
        data = regress if isinstance(regress, dict) else {}
        total, passed, failed, skipped = (data.get(k) for k in ("total", "passed", "failed", "not_evaluated"))
        if (not all(type(n) is int and n >= 0 for n in (total, passed, failed, skipped))
                or total == 0 or total != passed + failed + skipped):
            reasons.append("Missing or invalid regression evidence.")
        elif skipped or passed / total < min_pass_rate:
            reasons.append("Regression coverage or pass rate below requirement.")
    return {"passed": not reasons, "reasons": reasons}


def demo() -> dict:
    def a(task: str) -> float:
        if task == "Z":
            raise TimeoutError
        return {"X": 0.9, "Y": 0.1}[task]

    def b(task: str) -> float:
        return {"X": 0.8, "Y": 0.0, "Z": 0.99}[task]

    summary = compare({k: k for k in ("X", "Y", "Z")}, a, b,
                      min_pairs=2, min_coverage=2 / 3)
    snapshot_cases = {"receipt": ("snapshot", "Get order status")}
    snapshot = regression(snapshot_cases, lambda _: "pending", {"receipt": "pending"})
    return {
        "paired_comparison": summary,
        "ab_gate": quality_gate("ab", ab=summary),
        "valid_regression_only_gate": quality_gate("regression", regress=snapshot),
        "empty_gate": quality_gate("both"),
        "missing_baseline": regression(snapshot_cases, lambda _: "pending", {}),
        "tool_jaccard": jaccard(["lookup"], ["lookup", "unneeded"]),
    }


if __name__ == "__main__":
    print(json.dumps(demo(), indent=2, allow_nan=False))
