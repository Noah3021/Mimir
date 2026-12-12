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


def test_policy_with_permission_engine_three_states(tmp_path):
    import yaml

    from mimir.permissions import PermissionEngine, project_settings_path

    ws = tmp_path / "ws"
    (ws / ".mimir").mkdir(parents=True)
    project_settings_path(ws).write_text(
        yaml.safe_dump(
            {
                "permissions": {
                    "allow": ["run_shell(pytest*)"],
                    "ask": ["run_shell(git push*)"],
                    "deny": ["read_file(.env*)"],
                }
            }
        ),
        encoding="utf-8",
    )
    engine = PermissionEngine.from_workspace(ws, mimir_home_dir=tmp_path / "home")
    p = ApprovalPolicy(["run_shell", "edit_file"], engine=engine)

    # allow 规则跳过确认
    r_allow = p.evaluate("run_shell", {"command": "pytest -q"})
    assert r_allow.decision == "allow"
    assert not p.needs("run_shell", {"command": "pytest -q"})

    # 内置只读 Shell 白名单跳过确认
    assert p.evaluate("run_shell", {"command": "git status"}).decision == "allow"

    # ask 规则触发确认
    r_ask = p.evaluate("run_shell", {"command": "git push origin main"})
    assert r_ask.decision == "ask"
    assert r_ask.rule == "run_shell(git push*)"
    assert p.needs("run_shell", {"command": "git push origin main"})

    # deny 规则直接拒绝（needs 返回 False，避免弹窗）
    r_deny = p.evaluate("read_file", {"path": ".env"})
    assert r_deny.decision == "deny"
    assert not p.needs("read_file", {"path": ".env"})

    # auto（enabled=False）跳过 ask，但 deny 依然拦截
    p.enabled = False
    assert p.evaluate("run_shell", {"command": "git push origin main"}).decision == "allow"
    assert p.evaluate("read_file", {"path": ".env"}).decision == "deny"
    assert p.evaluate("run_shell", {"command": "rm -rf /"}).decision == "deny"

    # accept-edits 放行工作区内编辑，但仍拦截 deny
    p.enabled = True
    assert p.evaluate("edit_file", {"path": "src/a.py"}, mode="accept-edits").decision == "allow"
    assert p.evaluate("read_file", {"path": ".env"}, mode="accept-edits").decision == "deny"

    # session_allowed 放行 fallback（含重定向 shell），但不能绕过 deny 或显式 ask
    p.allow("run_shell")
    p.allow("read_file")
    assert p.evaluate("run_shell", {"command": "echo hi > out.txt"}).decision == "allow"
    assert p.evaluate("run_shell", {"command": "git push origin main"}).decision == "ask"
    assert p.evaluate("read_file", {"path": ".env"}).decision == "deny"

    # suggest_rule 与 set_engine
    assert p.suggest_rule("run_shell", {"command": "pytest -q"}) == "run_shell(pytest*)"
    p.set_engine(None)
    assert p.suggest_rule("run_shell", {"command": "pytest -q"}) is None
