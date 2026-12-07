"""确认策略。"""
from __future__ import annotations

import pytest

from mimir.approval import ApprovalPolicy


def test_needs_and_allow():
    p = ApprovalPolicy(["run_shell", "write_file"])
    assert p.needs("run_shell", {})
    assert not p.needs("read_file", {})
    p.allow("run_shell")
    assert not p.needs("run_shell", {})
    assert p.needs("write_file", {})


def test_disabled():
    p = ApprovalPolicy(["run_shell"], enabled=False)
    assert not p.needs("run_shell", {})


@pytest.mark.parametrize("value,expected", [(1, False), (3, True)])
def test_argument_rule_uses_current_call_args(value, expected):
    p = ApprovalPolicy([], arg_rules={"read_file": lambda args: args["max_lines"] > 2})
    assert p.needs("read_file", {"max_lines": value}) is expected
    assert not p.needs("other_tool", {})


def test_required_tool_does_not_depend_on_argument_rule():
    p = ApprovalPolicy(["run_shell"], arg_rules={"run_shell": lambda args: False})
    assert p.needs("run_shell", {"command": "echo hello"})


def test_argument_rule_exception_requires_approval():
    def invalid_rule(args):
        raise ValueError("无法判断参数")

    p = ApprovalPolicy([], arg_rules={"read_file": invalid_rule})
    assert p.needs("read_file", {"path": "a.txt"})


@pytest.mark.parametrize("disabled,allowed", [(True, False), (False, True)])
def test_disabled_or_session_allowed_skips_argument_rule(disabled, allowed):
    def should_not_run(args):
        pytest.fail("关闭确认或已始终允许的工具不应执行参数规则")

    p = ApprovalPolicy([], enabled=not disabled, arg_rules={"read_file": should_not_run})
    if allowed:
        p.allow("read_file")
    assert not p.needs("read_file", {"path": "a.txt"})


def test_requires_only_reflects_required_names():
    p = ApprovalPolicy(["run_shell"], arg_rules={"read_file": lambda args: True})
    assert p.requires("run_shell")
    assert not p.requires("read_file")
    assert p.needs("read_file", {"path": "a.txt"})
    p.enabled = False
    p.allow("run_shell")
    assert p.requires("run_shell")
    assert not p.requires("read_file")


def test_rule_mapping_is_fixed_when_policy_is_built():
    rules = {"read_file": lambda args: True}
    p = ApprovalPolicy([], arg_rules=rules)
    rules["read_file"] = lambda args: False
    assert p.needs("read_file", {"path": "a.txt"})
