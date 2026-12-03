"""A real evaluation harness with a fixed task set.

The old book draft defined many "evaluator classes" but never ran them on a
fixed dataset. Here evaluation is a function over a fixed JSONL sample set,
producing a reproducible pass-rate report.
"""

from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation
from importlib.resources import files
from pathlib import Path

from ..agent import Agent
from ..provider import FakeProvider

_NUMBER = r"[+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
# Numeric tasks request one final answer. Keep the accepted wrappers explicit.
_ANSWER = re.compile(
    rf"(?:计算结果是|答案是|(?:the )?(?:answer|result) is)?\s*({_NUMBER})[.。]?",
    re.IGNORECASE,
)


def load_samples(path: str | Path | None = None) -> list[dict]:
    source = Path(path) if path is not None else files(__package__).joinpath("eval_samples.jsonl")
    with source.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _matches_number(output: str, expected: str | int | float) -> bool:
    match = _ANSWER.fullmatch(output.strip())
    if match is None:
        return False
    try:
        return Decimal(match[1]) == Decimal(str(expected))
    except InvalidOperation:
        return False


def run_case(agent: Agent, sample: dict) -> dict:
    output = agent.run(sample["input"])
    if "expected_number" in sample:
        passed = _matches_number(output, sample["expected_number"])
    else:
        # Older custom fixtures used expect_contains for both numbers and text.
        needles = sample.get("expect_contains", [])
        if len(needles) == 1 and re.fullmatch(_NUMBER, needles[0]):
            passed = _matches_number(output, needles[0])
        else:
            passed = bool(needles) and all(needle in output for needle in needles)
    return {"id": sample.get("id"), "passed": passed, "output": output}


def evaluate(agent: Agent | None = None, samples: list[dict] | None = None) -> dict:
    agent = agent or Agent(FakeProvider())
    samples = load_samples() if samples is None else samples
    results = [run_case(agent, s) for s in samples]
    passed = sum(1 for r in results if r["passed"])
    total = len(results)
    return {
        "total": total,
        "passed": passed,
        "pass_rate": (passed / total) if total else 0.0,
        "results": results,
    }
