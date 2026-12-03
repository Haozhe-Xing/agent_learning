from pathlib import Path
from unittest.mock import Mock

import pytest

from reference_agent.evaluation.harness import evaluate, load_samples, run_case


def test_eval_runs_on_fixed_set():
    report = evaluate()
    assert report["total"] == 3
    assert report["passed"] == 3
    assert report["pass_rate"] == 1.0


def test_load_samples_shape():
    samples = load_samples()
    assert all("input" in s and "expected_number" in s for s in samples)


@pytest.mark.parametrize("output", ["960 250 420", "960", "96 or 25 or 42", "1e" + "9" * 24])
def test_wrong_answers_do_not_pass(output):
    agent = Mock()
    agent.run.return_value = output
    assert evaluate(agent)["passed"] == 0


def test_normalized_number_and_legacy_numeric_fixture():
    agent = Mock()
    agent.run.return_value = "The answer is 96.00."
    sample = {"input": "12*8", "expect_contains": ["96"]}
    assert run_case(agent, sample)["passed"]
    agent.run.return_value = "960"
    assert not run_case(agent, sample)["passed"]


def test_legacy_task_file_remains_usable():
    legacy = Path(__file__).resolve().parents[1] / "data" / "eval_samples.jsonl"
    samples = load_samples(legacy)
    assert evaluate(samples=samples)["passed"] == 3
    agent = Mock()
    agent.run.return_value = "960 250 420"
    assert evaluate(agent, samples)["passed"] == 0


def test_empty_suite_has_no_results():
    assert evaluate(samples=[])["total"] == 0
