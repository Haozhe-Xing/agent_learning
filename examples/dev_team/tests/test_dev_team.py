"""Check the graph's effects as well as the routing decisions."""

import pytest

from dev_team import DeterministicDeveloper, develop, route_after_test


REQUIREMENT = "Implement add and multiply for integers"


class ScriptedDeveloper(DeterministicDeveloper):
    """Keep the tests fixed, but subtract instead of adding on the first N tries."""

    def __init__(self, bad_attempts):
        self.bad_attempts = bad_attempts
        self.calls = 0

    def develop(self, design, requirement):
        self.calls += 1
        code, tests = super().develop(design, requirement)
        if self.calls <= self.bad_attempts:
            code = code.replace("a + b", "a - b")
        return code, tests


def test_offline_dev_team_passes_tests(tmp_path):
    out = develop(REQUIREMENT, workspace_dir=str(tmp_path))
    assert out["test_passed"] is True, out["test_output"]
    assert out["iteration"] == 1
    assert out["current_phase"] == "docs"
    for name in ("app.py", "app_test.py", "Dockerfile", "README.md"):
        assert (tmp_path / name).is_file()


@pytest.mark.parametrize("passed,attempt,expected", [
    (False, 1, "fix"),
    (True, 1, "deliver"),
    (False, 3, "fail"),
    (True, 3, "deliver"),
])
def test_route_after_test(passed, attempt, expected):
    state = {"test_passed": passed, "iteration": attempt, "max_iterations": 3}
    assert route_after_test(state) == expected


def test_failed_last_attempt_keeps_evidence_without_delivery(tmp_path):
    dev = ScriptedDeveloper(bad_attempts=3)
    out = develop(REQUIREMENT, dev=dev, workspace_dir=str(tmp_path))
    assert out["iteration"] == dev.calls == 3
    assert out["test_passed"] is False
    assert out["current_phase"] == "failed"
    assert "test_add" in out["test_output"]
    assert (tmp_path / "app.py").is_file()
    assert (tmp_path / "app_test.py").is_file()
    assert out["deployment_config"] is None and out["documentation"] is None
    assert not (tmp_path / "Dockerfile").exists()
    assert not (tmp_path / "README.md").exists()


def test_passing_last_attempt_can_deliver(tmp_path):
    dev = ScriptedDeveloper(bad_attempts=2)
    out = develop(REQUIREMENT, dev=dev, workspace_dir=str(tmp_path))
    assert out["iteration"] == dev.calls == 3
    assert out["test_passed"] is True, out["test_output"]
    assert out["current_phase"] == "docs"
    assert (tmp_path / "Dockerfile").read_text(encoding="utf-8") == out["deployment_config"]
    assert (tmp_path / "README.md").read_text(encoding="utf-8") == out["documentation"]


def test_rejects_stale_delivery_artifacts(tmp_path):
    previous = tmp_path / "README.md"
    previous.write_text("previous run", encoding="utf-8")
    with pytest.raises(ValueError, match="empty workspace"):
        develop(REQUIREMENT, workspace_dir=str(tmp_path))
    assert previous.read_text(encoding="utf-8") == "previous run"
    assert not (tmp_path / "app.py").exists()
