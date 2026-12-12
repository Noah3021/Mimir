"""计划模式单元测试：四态切换、保缓存模式提醒、submit_plan 参数与决策规范化。"""
from __future__ import annotations

import io

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import ValidationError
from rich.console import Console

from mimir.plan import (
    MODE_REMINDER_KEY,
    SubmitPlanArgs,
    build_plan_tools,
    inject_mode_reminders,
    is_plan_task_arg,
    mode_label,
    mode_reminder_of,
    next_mode,
    normalize_mode,
    normalize_plan_decision,
    plan_mode_reminder_for_turn,
    plan_panel,
    plan_result_text,
    render_mode_reminder,
    with_mode_reminder,
)
from mimir.subagents import SUBAGENT_FORBIDDEN_TOOLS, SubagentSpec, select_role_tools


def _render_plain(renderable) -> str:
    console = Console(file=io.StringIO(), width=100, force_terminal=False, color_system=None)
    console.print(renderable)
    return console.file.getvalue()


def test_mode_cycle_and_labels():
    assert next_mode("default") == "accept-edits"
    assert next_mode("accept-edits") == "plan"
    assert next_mode("plan") == "auto"
    assert next_mode("auto") == "default"
    assert mode_label("default") == "默认（需审批）"
    assert mode_label("accept-edits") == "自动编辑"
    assert mode_label("plan") == "计划（只读）"
    assert mode_label("auto") == "免审批"
    with pytest.raises(ValueError, match="未知运行模式"):
        normalize_mode("invalid")


def test_is_plan_task_arg():
    for switch in ("", "   ", "on", "ON", "off", "OFF", "开", "关"):
        assert is_plan_task_arg(switch) is False
    for task in ("重构鉴权模块", "onboard new user", "plan this"):
        assert is_plan_task_arg(task) is True


@pytest.mark.parametrize("current,previous,expected", [
    ("default", "default", None),
    ("default", None, None),
    ("accept-edits", "default", None),
    ("default", "accept-edits", None),
    ("accept-edits", "auto", None),
    ("auto", "default", None),
    ("default", "auto", None),
    ("plan", "default", "enter_plan"),
    ("plan", "accept-edits", "enter_plan"),
    ("plan", "plan", "enter_plan"),
    ("plan", "auto", "enter_plan"),
    ("default", "plan", "exit_plan"),
    ("accept-edits", "plan", "exit_plan"),
    ("auto", "plan", "exit_plan"),
])
def test_plan_mode_reminder_for_turn(current, previous, expected):
    assert plan_mode_reminder_for_turn(current, previous) == expected


def test_inject_mode_reminders_preserves_original_and_strips_metadata():
    original = with_mode_reminder(HumanMessage("请帮我重构", id="h1"), "enter_plan")
    exit_blocks = with_mode_reminder(HumanMessage([{"type": "text", "text": "继续"}], id="h2"), "exit_plan")
    ai = AIMessage("好的", id="a1")

    assert mode_reminder_of(original) == "enter_plan"
    assert mode_reminder_of(ai) is None

    rendered = inject_mode_reminders([original, ai, exit_blocks])
    # 原消息不被修改
    assert MODE_REMINDER_KEY in original.additional_kwargs
    assert original.content == "请帮我重构"
    # 发送副本前置了 <system-reminder> 且剥离了内部键
    assert MODE_REMINDER_KEY not in rendered[0].additional_kwargs
    assert rendered[0].id == "h1"
    assert rendered[0].content.startswith("<system-reminder>")
    assert "计划模式（只读）" in rendered[0].content
    assert rendered[0].content.endswith("请帮我重构")
    assert rendered[1] is ai
    assert isinstance(rendered[2].content, list)
    assert MODE_REMINDER_KEY not in rendered[2].additional_kwargs
    assert rendered[2].content[0]["text"] == render_mode_reminder("exit_plan")
    assert rendered[2].content[1] == {"type": "text", "text": "继续"}


def test_submit_plan_args_and_direct_invocation():
    args = SubmitPlanArgs(title="重构配置加载", plan="## 步骤\n1. 修改 config.py")
    assert args.title == "重构配置加载"
    with pytest.raises(ValidationError):
        SubmitPlanArgs(title="   ", plan="正文")
    with pytest.raises(ValidationError):
        SubmitPlanArgs(title="标题", plan="  \n ")

    tools = build_plan_tools()
    assert len(tools) == 1
    tool = tools[0]
    assert tool.name == "submit_plan"
    assert (tool.metadata or {}).get("read_only") is True
    assert tool.invoke({"title": "标题", "plan": "内容"}) == "已记录方案摘要"


def test_subagents_never_receive_submit_plan():
    assert "submit_plan" in SUBAGENT_FORBIDDEN_TOOLS
    plan_tools = build_plan_tools()
    for tools_spec in ("readonly", "all", ["submit_plan"]):
        spec = SubagentSpec(name="test-role", description="测试", system_prompt="提示", tools_spec=tools_spec)
        assert select_role_tools(spec, plan_tools) == []


@pytest.mark.parametrize("raw,expected", [
    ({"action": "approve"}, ("approve", "")),
    ({"action": "approve_edits"}, ("approve_edits", "")),
    ({"action": "exit"}, ("exit", "")),
    ({"action": "revise", "feedback": "请补充测试步骤"}, ("revise", "请补充测试步骤")),
    ({"feedback": "缺少回滚"}, ("revise", "缺少回滚")),
    ({"approved": True}, ("approve", "")),
    ("approve", ("approve", "")),
    ("approve_edits", ("approve_edits", "")),
    ("exit", ("exit", "")),
    ("改为分两阶段", ("revise", "改为分两阶段")),
    (None, ("exit", "")),
])
def test_normalize_plan_decision(raw, expected):
    assert normalize_plan_decision(raw) == expected


def test_plan_panel_and_result_text():
    rendered = _render_plain(plan_panel({"title": "新增计划模式", "plan": "## 目标\n- 保护缓存"}))
    assert "实施计划：新增计划模式" in rendered
    assert "目标" in rendered and "保护缓存" in rendered

    assert "已批准计划，退出计划模式" in plan_result_text({"action": "approve"}).plain
    assert "本轮免批文件编辑" in plan_result_text({"action": "approve_edits"}).plain
    assert "暂不执行" in plan_result_text({"action": "exit"}).plain
    assert "补充回滚" in plan_result_text({"action": "revise", "feedback": "补充回滚"}).plain
    assert "保持计划模式" in plan_result_text(None, interrupted=True).plain
