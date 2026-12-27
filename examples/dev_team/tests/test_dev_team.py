import os

import pytest

from dev_team import (
    DeterministicDeveloper,
    develop,
    route_after_test,
)


def test_offline_dev_team_passes_tests(tmp_path):
    out = develop("加法和乘法", dev=DeterministicDeveloper(), workspace_dir=str(tmp_path))
    assert out["test_passed"] is True, out["test_output"]
    assert out["iteration"] == 1
    ws = out["workspace_dir"]
    # 角色真的写出了文件，而不是只返回文本
    assert os.path.exists(os.path.join(ws, "app.py"))
    assert os.path.exists(os.path.join(ws, "app_test.py"))
    assert os.path.exists(os.path.join(ws, "Dockerfile"))
    assert os.path.exists(os.path.join(ws, "README.md"))


def test_route_fixes_on_failure():
    assert route_after_test(
        {"test_passed": False, "iteration": 1, "max_iterations": 3}
    ) == "fix"


def test_route_delivers_when_passed():
    assert route_after_test(
        {"test_passed": True, "iteration": 1, "max_iterations": 3}
    ) == "deliver"


def test_route_escalates_failure_at_cap():
    # 即使测试没过，达到最大迭代次数也要停止循环（防止死循环）
    assert route_after_test(
        {"test_passed": False, "iteration": 3, "max_iterations": 3}
    ) == "manual"


class ScriptedDeveloper(DeterministicDeveloper):
    def __init__(self, failures):
        self.remaining = failures

    def develop(self, design, requirement):
        code, tests = super().develop(design, requirement)
        self.remaining -= 1
        if self.remaining >= 0:
            code = code.replace("a + b", "a - b")
        return code, tests


def test_retry_then_deliver(tmp_path):
    out = develop("add and multiply", ScriptedDeveloper(1), str(tmp_path))
    assert out["test_passed"] and out["iteration"] == 2
    assert (tmp_path / "README.md").exists()


def test_failed_run_stops_before_delivery(tmp_path):
    out = develop("add and multiply", ScriptedDeveloper(3), str(tmp_path))
    assert out["test_passed"] is False and out["iteration"] == 3
    assert out["current_phase"] == "manual" and "failed" in out["test_output"]
    assert not (tmp_path / "Dockerfile").exists()
    assert not (tmp_path / "README.md").exists()


def test_last_attempt_can_still_deliver(tmp_path):
    out = develop("add and multiply", ScriptedDeveloper(2), str(tmp_path))
    assert out["iteration"] == 3 and out["test_passed"]
    assert out["current_phase"] == "docs"
    assert (tmp_path / "Dockerfile").read_text() == out["deployment_config"]
    assert (tmp_path / "README.md").read_text() == out["documentation"]


def test_workspace_with_old_output_is_left_untouched(tmp_path):
    previous = tmp_path / "Dockerfile"
    previous.write_text("earlier delivery")
    with pytest.raises(ValueError, match="empty workspace"):
        develop("add and multiply", workspace_dir=str(tmp_path))
    assert list(tmp_path.iterdir()) == [previous]
    assert previous.read_text() == "earlier delivery"
