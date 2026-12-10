"""阶段 2B（/plan 计划模式）集成测试：缓存保护、只读门禁、submit_plan 重放安全、CLI 与 TUI 交互。"""
from __future__ import annotations

import io
import json
import threading
import time
from pathlib import Path

import pytest
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_core.utils.function_calling import convert_to_openai_tool
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from rich.console import Console

from mimir.agent import AgentRuntime
from mimir.cli import AgentCLI
from mimir.config import load_settings
from mimir.plan import MODE_REMINDER_KEY, PLAN_BLOCKED_MESSAGE
from mimir.tools._common import set_meta
from mimir.tui import FixedInputUI, FooterState
from mimir.turn import ModeChanged, TurnRunner

from tests.fakes import ScriptedChatModel, tool_call, tool_calls


def _plain(frags) -> str:
    return "".join(text for _, text in frags)


def _wait_for(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.02)
    return False


def _make_runtime(
    tmp_path: Path,
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    llm_factory,
    *,
    approval_enabled: bool = True,
) -> AgentRuntime:
    monkeypatch.setenv("TEST_KEY", "sk-test")
    monkeypatch.setenv("MIMIR_HOME", str(tmp_path))
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        f"""
agent:
  default_model: m1
  project:
    git_status: false
models:
  m1:
    provider: openai
    model: model-one
    api_key: ${{TEST_KEY}}
    base_url: https://api.example.com/v1
tools:
  workspace: {workspace.as_posix()}
memory:
  db_path: {(tmp_path / "data" / "sessions.db").as_posix()}
  transcripts_enabled: false
cli:
  stream: false
  show_usage: false
  history_file:
logging:
  file:
""",
        encoding="utf-8",
    )
    monkeypatch.setattr("mimir.agent.create_llm", llm_factory)
    return AgentRuntime(load_settings(cfg, workspace=workspace), approval_enabled=approval_enabled)


def _make_cli(
    tmp_path: Path,
    workspace: Path,
    monkeypatch: pytest.MonkeyPatch,
    llm_factory,
    *,
    approval_enabled: bool = True,
    ask_plan=None,
) -> tuple[AgentCLI, io.StringIO]:
    rt = _make_runtime(tmp_path, workspace, monkeypatch, llm_factory, approval_enabled=approval_enabled)
    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, color_system=None, width=120)
    cli = AgentCLI(rt, console, allow_questions=True, ask_plan=ask_plan)
    cli.session = None
    return cli, buf


def _tool_schema_dump(tools) -> str:
    return json.dumps([convert_to_openai_tool(t) for t in tools], ensure_ascii=False, sort_keys=True)


# ====================== 缓存前缀稳定性 ======================
def test_plan_mode_preserves_system_prompt_tools_and_prefix_cache(tmp_path, workspace, monkeypatch):
    """进出计划模式前后 system_prompt、bind_tools 工具 Schema 与前序消息前缀逐字节不变。"""
    bound_schemas: list[str] = []

    class SchemaTrackingModel(ScriptedChatModel):
        def bind_tools(self, tools, **kwargs):
            bound_schemas.append(_tool_schema_dump(tools))
            return super().bind_tools(tools, **kwargs)

    model = SchemaTrackingModel(script=[
        "第一轮普通回答",
        tool_call("submit_plan", {"title": "改造方案", "plan": "1. 读取\n2. 修改"}, "plan-1"),
        "按计划执行完成",
        "退出后再次普通回答",
    ])
    rt = _make_runtime(tmp_path, workspace, monkeypatch, lambda mc, **kw: model)
    try:
        assert len(bound_schemas) == 1
        tools_snapshot_before = _tool_schema_dump(rt.tools)
        runner_events: list = []

        # 第 1 轮：默认模式
        r1 = TurnRunner(rt, runner_events.append, lambda v: ({"approved": True}, False), streaming=False)
        r1.run("你好")
        assert len(model.calls) == 1
        sys_prompt_1 = model.calls[0][0].content
        assert isinstance(model.calls[0][0], SystemMessage)
        assert "<system-reminder>" not in model.calls[0][1].content

        # 切入计划模式：绝不重建 bind_tools 或修改 system_prompt
        rt.set_mode("plan")
        assert _tool_schema_dump(rt.tools) == tools_snapshot_before
        assert len(bound_schemas) == 1

        # 第 2 轮：计划模式 -> submit_plan 获批 -> 同轮继续执行
        r2 = TurnRunner(
            rt, runner_events.append, lambda v: ({"approved": True}, False),
            ask_plan=lambda v: {"action": "approve"}, streaming=False,
        )
        r2.run("帮我规划改造")
        assert rt.mode == "default"
        assert len(model.calls) == 3  # 1 (r1) + 2 (r2 规划 & 批准后执行)

        # 第 3 轮：已通过审批退出计划模式，下一轮普通对话不应追加多余的 exit_plan 提醒
        r3 = TurnRunner(rt, runner_events.append, lambda v: ({"approved": True}, False), streaming=False)
        r3.run("再聊一句")
        assert len(model.calls) == 4
        assert len(bound_schemas) == 1  # 全程未重建 bind_tools

        # 所有模型调用的 SystemMessage 逐字节一致
        for call in model.calls:
            assert call[0].content == sys_prompt_1

        # 计划模式首条用户消息带 enter_plan 提醒，且内部键已剥离
        plan_human = model.calls[1][3]
        assert isinstance(plan_human, HumanMessage)
        assert "当前处于计划模式（只读）" in plan_human.content
        assert MODE_REMINDER_KEY not in plan_human.additional_kwargs

        # 前序历史前缀完全稳定（逐条 content 与 type 逐字节一致）
        for i in range(len(model.calls[1])):
            assert model.calls[2][i].type == model.calls[1][i].type
            assert model.calls[2][i].content == model.calls[1][i].content
        for i in range(len(model.calls[2])):
            assert model.calls[3][i].type == model.calls[2][i].type
            assert model.calls[3][i].content == model.calls[2][i].content

        # 批准后已自然退出计划模式，第 3 轮不应再额外注入 exit_plan
        last_human = model.calls[3][-1]
        assert isinstance(last_human, HumanMessage)
        assert "已退出计划模式" not in last_human.content
    finally:
        rt.close()


def test_external_exit_from_plan_mode_injects_exit_reminder(tmp_path, workspace, monkeypatch):
    """上一轮结束时仍在计划模式，用户手动 /plan off 退出后，下一轮自动注入 exit_plan 提醒。"""
    model = ScriptedChatModel(script=["计划模式调研中", "已退出，可以开始改代码"])
    rt = _make_runtime(tmp_path, workspace, monkeypatch, lambda mc, **kw: model)
    try:
        rt.set_mode("plan")
        TurnRunner(rt, lambda e: None, lambda v: ({"approved": True}, False), streaming=False).run("先调研")
        assert rt.last_session_mode() == "plan"

        rt.set_mode("default")
        TurnRunner(rt, lambda e: None, lambda v: ({"approved": True}, False), streaming=False).run("现在开始改")
        last_human = model.calls[1][-1]
        assert isinstance(last_human, HumanMessage)
        assert "<system-reminder>" in last_human.content
        assert "已退出计划模式，现可调用编辑与命令工具执行改动" in last_human.content
        assert MODE_REMINDER_KEY not in last_human.additional_kwargs
    finally:
        rt.close()


# ====================== tools_node 计划模式硬门禁 ======================
def test_plan_mode_blocks_writes_writable_subagents_and_non_readonly_tools(tmp_path, workspace, monkeypatch):
    """计划模式下拦截写文件、Shell、可写子智能体和非只读外部工具，放行只读工具与只读子智能体。"""
    (workspace / "hello.txt").write_text("hello world\n", encoding="utf-8")

    # 模拟第三期动态只读/可写 MCP 网关工具（依赖 read_only_when）
    @tool
    def fake_mcp_call(server: str, tool_name: str) -> str:
        """模拟 MCP 动态只读网关。"""
        return f"mcp:{server}/{tool_name}"

    set_meta(fake_mcp_call, read_only=False, read_only_when=lambda args: args.get("tool_name") == "get_issue")

    main_model = ScriptedChatModel(script=[
        tool_calls(
            ("read_file", {"path": "hello.txt"}, "c-read"),
            ("write_file", {"path": "bad.txt", "content": "nope"}, "c-write"),
            ("run_shell", {"command": "echo nope"}, "c-shell"),
            ("subagent", {"agent": "explore", "prompt": "查 hello.txt", "description": "只读调研"}, "c-sub-ro"),
            ("subagent", {"agent": "general", "prompt": "改文件", "description": "可写任务"}, "c-sub-rw"),
            ("fake_mcp_call", {"server": "gh", "tool_name": "get_issue"}, "c-mcp-ro"),
            ("fake_mcp_call", {"server": "gh", "tool_name": "create_issue"}, "c-mcp-rw"),
        ),
        "调研汇总完成",
    ])
    sub_model = ScriptedChatModel(script=["explore 结论：发现 hello.txt"])
    call_idx = {"n": 0}

    def factory(mc, **kw):
        call_idx["n"] += 1
        return main_model if call_idx["n"] == 1 else sub_model

    rt = _make_runtime(tmp_path, workspace, monkeypatch, factory)
    try:
        # 注入模拟 MCP 工具并重建图
        rt.tools.append(fake_mcp_call)
        call_idx["n"] = 0
        rt.switch_model(rt.model_name)

        approvals_asked: list[dict] = []
        rt.set_mode("plan")
        end = TurnRunner(
            rt, lambda e: None, lambda v: (approvals_asked.append(v) or {"approved": True}, False),
            streaming=False,
        ).run("调研项目")

        assert end.error is None
        assert not approvals_asked  # 被拦工具不弹审批框
        assert not (workspace / "bad.txt").exists()  # 未产生任何写文件副作用

        results = {m.tool_call_id: m for m in rt.messages() if isinstance(m, ToolMessage)}
        assert results["c-read"].status == "success"
        assert "hello world" in results["c-read"].content
        assert results["c-sub-ro"].status == "success"
        assert "explore 结论" in results["c-sub-ro"].content
        assert results["c-mcp-ro"].status == "success"
        assert "mcp:gh/get_issue" in results["c-mcp-ro"].content

        for blocked_id in ("c-write", "c-shell", "c-sub-rw", "c-mcp-rw"):
            assert results[blocked_id].status == "error"
            assert results[blocked_id].content == PLAN_BLOCKED_MESSAGE
    finally:
        rt.close()


def test_submit_plan_outside_plan_mode_returns_summary_without_interrupt(tmp_path, workspace, monkeypatch):
    """非计划模式下调用 submit_plan 仅返回“已记录方案摘要”，不中断。"""
    model = ScriptedChatModel(script=[
        tool_call("submit_plan", {"title": "随便记一下", "plan": "步骤 1"}, "sp-1"),
        "已完成",
    ])
    rt = _make_runtime(tmp_path, workspace, monkeypatch, lambda mc, **kw: model)
    try:
        plan_prompts: list[dict] = []
        end = TurnRunner(
            rt, lambda e: None, lambda v: ({"approved": True}, False),
            ask_plan=lambda v: plan_prompts.append(v) or {"action": "approve"},
            streaming=False,
        ).run("记录摘要")
        assert end.error is None
        assert not plan_prompts
        tool_msg = next(m for m in rt.messages() if isinstance(m, ToolMessage) and m.name == "submit_plan")
        assert tool_msg.status == "success"
        assert tool_msg.content == "已记录方案摘要"
    finally:
        rt.close()


# ====================== submit_plan 审批闭环与重放安全 ======================
def test_submit_plan_revise_then_approve_executes_same_turn(tmp_path, workspace, monkeypatch):
    """先提修改意见保持计划模式重规划（写操作仍被拦），再批准后同轮直接动手执行（走标准审批）。"""
    model = ScriptedChatModel(script=[
        tool_call("submit_plan", {"title": "v1 方案", "plan": "初版计划"}, "sp-1"),
        tool_calls(
            ("write_file", {"path": "early.txt", "content": "too early"}, "w-early"),
            ("submit_plan", {"title": "v2 方案", "plan": "补充了回滚方案"}, "sp-2"),
        ),
        tool_call("write_file", {"path": "done.txt", "content": "ok"}, "w-final"),
        "实施完毕",
    ])
    rt = _make_runtime(tmp_path, workspace, monkeypatch, lambda mc, **kw: model)
    try:
        plan_calls: list[dict] = []
        plan_answers = iter([
            {"action": "revise", "feedback": "请补充回滚方案"},
            {"action": "approve"},
        ])
        approvals: list[dict] = []
        mode_events: list[str] = []

        def on_event(ev):
            if isinstance(ev, ModeChanged):
                mode_events.append(ev.mode)

        rt.set_mode("plan")
        end = TurnRunner(
            rt, on_event, lambda v: (approvals.append(v) or {"approved": True}, False),
            ask_plan=lambda v: (plan_calls.append(v), next(plan_answers))[1],
            streaming=False,
        ).run("做一次改造")

        assert end.error is None
        assert [p["title"] for p in plan_calls] == ["v1 方案", "v2 方案"]
        assert not (workspace / "early.txt").exists()  # 修改意见后仍在计划模式，早写被拦
        assert (workspace / "done.txt").read_text(encoding="utf-8") == "ok"  # 批准后同轮执行
        assert [a["tool"] for a in approvals] == ["write_file"]  # 标准审批照常弹窗
        assert rt.mode == "default"
        assert "default" in mode_events
    finally:
        rt.close()


def test_submit_plan_approve_edits_only_for_current_turn(tmp_path, workspace, monkeypatch):
    """选择“批准并本轮免批文件编辑”后，本轮编辑工具免批，其他危险工具仍审批，且不污染下一轮。"""
    (workspace / "a.txt").write_text("old\n", encoding="utf-8")

    # 额外注册一个自定义需审批危险工具，避免测试依赖宿主机 Shell 环境
    @tool
    def fake_danger(cmd: str) -> str:
        """模拟非编辑类危险工具。"""
        return f"ran:{cmd}"

    model = ScriptedChatModel(script=[
        # 第 1 轮：提交计划 -> 批准免批编辑 -> write_file + read + edit_file 免批，fake_danger 仍需审批
        tool_call("submit_plan", {"title": "免批编辑方案", "plan": "改 a.txt 与新建 b.txt"}, "sp-1"),
        tool_call("write_file", {"path": "b.txt", "content": "created"}, "w-1"),
        tool_call("read_file", {"path": "a.txt"}, "r-1"),
        tool_call("edit_file", {"path": "a.txt", "old_text": "old", "new_text": "new"}, "e-1"),
        tool_call("fake_danger", {"cmd": "deploy"}, "d-1"),
        "本轮全部完成",
        # 第 2 轮：普通对话下 write_file 必须再次弹出审批（说明未写入跨轮 session_allowed）
        tool_call("write_file", {"path": "c.txt", "content": "next turn"}, "w-2"),
        "第二轮完成",
    ])
    rt = _make_runtime(tmp_path, workspace, monkeypatch, lambda mc, **kw: model)
    try:
        rt.tools.append(fake_danger)
        rt.approval.required.add("fake_danger")
        rt.switch_model(rt.model_name)

        approvals_turn1: list[str] = []
        rt.set_mode("plan")
        end1 = TurnRunner(
            rt, lambda e: None, lambda v: (approvals_turn1.append(v["tool"]) or {"approved": True}, False),
            ask_plan=lambda v: {"action": "approve_edits"},
            streaming=False,
        ).run("修改文件并运行命令")

        assert end1.error is None
        assert (workspace / "b.txt").read_text(encoding="utf-8") == "created"
        assert (workspace / "a.txt").read_text(encoding="utf-8") == "new\n"
        assert approvals_turn1 == ["fake_danger"]  # 编辑工具全部免批，仅非编辑危险工具触发审批
        assert rt.mode == "default"
        assert not rt.approval.session_allowed  # 未写入跨轮永久放行

        approvals_turn2: list[str] = []
        end2 = TurnRunner(
            rt, lambda e: None, lambda v: (approvals_turn2.append(v["tool"]) or {"approved": True}, False),
            streaming=False,
        ).run("再新建一个文件")
        assert end2.error is None
        assert approvals_turn2 == ["write_file"]  # 下一轮恢复正常审批
    finally:
        rt.close()


def test_submit_plan_exit_stops_turn_and_returns_to_default(tmp_path, workspace, monkeypatch):
    """选择“暂不执行（退出计划模式）”切回 default 并直接结束本轮，不额外调用模型。"""
    model = ScriptedChatModel(script=[
        tool_call("submit_plan", {"title": "暂缓方案", "plan": "暂不实施"}, "sp-1"),
        "不应调用这条回复",
    ])
    rt = _make_runtime(tmp_path, workspace, monkeypatch, lambda mc, **kw: model)
    try:
        rt.set_mode("plan")
        end = TurnRunner(
            rt, lambda e: None, lambda v: ({"approved": True}, False),
            ask_plan=lambda v: {"action": "exit"},
            streaming=False,
        ).run("先看看方案")
        assert end.error is None
        assert end.interrupted is False
        assert rt.mode == "default"
        assert len(model.calls) == 1  # 未再次调用模型
        tool_msg = next(m for m in rt.messages() if isinstance(m, ToolMessage) and m.name == "submit_plan")
        assert "暂不执行" in tool_msg.content
    finally:
        rt.close()


def test_submit_plan_cancel_keeps_plan_mode_and_repairs_state(tmp_path, workspace, monkeypatch):
    """计划审批被取消（Esc / None）时中断本轮、补齐悬空 tool_call 并保持计划模式不变。"""
    model = ScriptedChatModel(script=[
        tool_call("submit_plan", {"title": "待定方案", "plan": "草案"}, "sp-cancel"),
        "后续正常继续",
    ])
    rt = _make_runtime(tmp_path, workspace, monkeypatch, lambda mc, **kw: model)
    try:
        rt.set_mode("plan")
        end = TurnRunner(
            rt, lambda e: None, lambda v: ({"approved": True}, False),
            ask_plan=lambda v: None,
            streaming=False,
        ).run("起草方案")
        assert end.interrupted is True
        assert rt.mode == "plan"  # 保持计划模式不变
        # 已即时补齐悬空 tool_call，历史消息完整配对
        tool_msgs = [m for m in rt.messages() if isinstance(m, ToolMessage) and m.tool_call_id == "sp-cancel"]
        assert len(tool_msgs) == 1
        assert tool_msgs[0].status == "error"
        assert "仍处于计划模式" in tool_msgs[0].content

        # 下一轮可正常继续，仍处于计划模式
        end2 = TurnRunner(rt, lambda e: None, lambda v: ({"approved": True}, False), streaming=False).run("再补充一下")
        assert end2.error is None
        assert rt.mode == "plan"
    finally:
        rt.close()


def test_ask_user_and_submit_plan_in_same_batch_replay_safely(tmp_path, workspace, monkeypatch):
    """同一 AIMessage 同时含 ask_user 与 submit_plan 时，两段 interrupt 重放顺序完全稳定。"""
    model = ScriptedChatModel(script=[
        tool_calls(
            ("ask_user", {
                "question": "偏好哪种方案？",
                "options": [
                    {"label": "A", "description": "方案 A"},
                    {"label": "B", "description": "方案 B"},
                ],
            }, "q-1"),
            ("submit_plan", {"title": "联合提交", "plan": "按所选方案执行"}, "sp-1"),
        ),
        "全部确认，开始实施",
    ])
    rt = _make_runtime(tmp_path, workspace, monkeypatch, lambda mc, **kw: model)
    try:
        events_order: list[str] = []
        rt.set_mode("plan")
        end = TurnRunner(
            rt, lambda e: None, lambda v: ({"approved": True}, False),
            ask_question=lambda v: events_order.append("question") or {"selected": ["A"], "text": ""},
            allow_questions=True,
            ask_plan=lambda v: events_order.append("plan") or {"action": "approve"},
            streaming=False,
        ).run("一起确认")
        assert end.error is None
        assert events_order == ["question", "plan"]
        assert rt.mode == "default"
    finally:
        rt.close()


def test_submit_plan_invalid_args_returns_validation_error_without_interrupt(tmp_path, workspace, monkeypatch):
    model = ScriptedChatModel(script=[
        tool_call("submit_plan", {"title": "   ", "plan": ""}, "sp-bad"),
        "已修正",
    ])
    rt = _make_runtime(tmp_path, workspace, monkeypatch, lambda mc, **kw: model)
    try:
        asked: list[dict] = []
        rt.set_mode("plan")
        end = TurnRunner(
            rt, lambda e: None, lambda v: ({"approved": True}, False),
            ask_plan=lambda v: asked.append(v) or {"action": "approve"},
            streaming=False,
        ).run("规划")
        assert end.error is None
        assert not asked
        msg = next(m for m in rt.messages() if isinstance(m, ToolMessage) and m.tool_call_id == "sp-bad")
        assert msg.status == "error"
        assert "参数不合法" in msg.content
    finally:
        rt.close()


# ====================== CLI /plan 命令与逐行审批交互 ======================
def test_cli_plan_commands_status_and_writable_custom_command_guard(tmp_path, workspace, monkeypatch):
    """/plan [on|off|<任务>]、/approve 兼容、/tools、/config、/help、补全与可写自定义命令拦截。"""
    cmd_dir = workspace / ".mimir" / "commands"
    cmd_dir.mkdir(parents=True)
    (cmd_dir / "deploy.md").write_text("---\ndescription: 部署\nagent: general\n---\n执行部署\n", encoding="utf-8")

    model = ScriptedChatModel(script=[
        tool_call("submit_plan", {"title": "一键任务方案", "plan": "1. 分析\n2. 实施"}, "sp-cli"),
        "已按计划完成",
    ])
    cli, buf = _make_cli(tmp_path, workspace, monkeypatch, lambda mc, **kw: model)
    try:
        # 补全与帮助包含 /plan
        words = cli.completion_words()
        assert "/plan" in words and "/plan on" in words and "/plan off" in words
        assert cli.is_turn_command("/plan") is False
        assert cli.is_turn_command("/plan on") is False
        assert cli.is_turn_command("/plan off") is False
        assert cli.is_turn_command("/plan 重构鉴权") is True

        cli.handle_command("/plan")
        assert cli.rt.mode == "plan"
        assert "模式：计划（只读）" in cli.status_line()

        cli.handle_command("/tools")
        assert "当前处于计划模式（只读）" in buf.getvalue()
        cli.handle_command("/config")
        assert "计划（只读）" in buf.getvalue()

        # 计划模式下禁止触发指定了可写子智能体 general 的自定义斜杠命令
        buf.truncate(0)
        buf.seek(0)
        cli.handle_command("/deploy")
        assert "具有写权限" in buf.getvalue()

        # /plan off 退回默认模式；/approve off 切到免审批
        cli.handle_command("/plan off")
        assert cli.rt.mode == "default"
        cli.handle_command("/approve off")
        assert cli.rt.mode == "auto"
        assert "确认已关闭" in cli.status_line()
        cli.handle_command("/approve on")
        assert cli.rt.mode == "default"

        # /plan <任务描述> 直接切入计划模式并走逐行审批（输入 1 批准）
        inputs = iter(["1"])
        monkeypatch.setattr(cli.console, "input", lambda prompt="": next(inputs))
        buf.truncate(0)
        buf.seek(0)
        cli.handle_command("/plan 帮我设计缓存方案")
        output = buf.getvalue()
        assert "实施计划：一键任务方案" in output
        assert "已批准计划" in output
        assert cli.rt.mode == "default"
    finally:
        cli.rt.close()


def test_cli_classic_ask_plan_revise_and_interrupt(tmp_path, workspace, monkeypatch):
    model = ScriptedChatModel(script=["noop"])
    cli, buf = _make_cli(tmp_path, workspace, monkeypatch, lambda mc, **kw: model)
    try:
        answers = iter(["", "改成增量迁移"])
        monkeypatch.setattr(cli.console, "input", lambda prompt="": next(answers))
        res = cli._ask_plan({"title": "迁移", "plan": "全量迁移"})
        assert res == {"action": "revise", "feedback": "改成增量迁移"}

        def raise_interrupt(prompt=""):
            raise KeyboardInterrupt

        monkeypatch.setattr(cli.console, "input", raise_interrupt)
        res2 = cli._ask_plan({"title": "迁移", "plan": "全量迁移"})
        assert res2 is None
    finally:
        cli.rt.close()


# ====================== TUI 底部计划审批框与实时状态栏 ======================
def _drive_tui(cli: AgentCLI, *steps) -> str:
    errors: list[BaseException] = []
    with create_pipe_input() as pipe:
        ui = FixedInputUI(cli, input=pipe, output=DummyOutput())

        def script():
            try:
                assert ui._started.wait(10)
                for step in steps:
                    step(ui, pipe)
            except BaseException as exc:
                errors.append(exc)
            finally:
                ui.exit_threadsafe()

        t = threading.Thread(target=script, daemon=True)
        t.start()
        ui.run()
        t.join(10)
    if errors:
        raise errors[0]
    return ""


def test_tui_footer_renders_plan_mode_style(tmp_path, workspace, monkeypatch):
    model = ScriptedChatModel(script=["hi"])
    cli, _ = _make_cli(tmp_path, workspace, monkeypatch, lambda mc, **kw: model)
    try:
        ui = FixedInputUI(cli, output=DummyOutput())
        ui.footer_state = FooterState(True, None, None, model="m1", reasoning="off", mode="plan")
        frags = ui._footer_fragments()
        assert ("class:plan-mode", "模式：计划（只读）") in frags
        assert "m1 · 推理 off  │  模式：计划（只读）" in _plain(frags)
    finally:
        cli.rt.close()


def test_tui_plan_review_revise_then_approve_edits_and_escape(tmp_path, workspace, monkeypatch):
    """TUI 下 /plan <任务> 弹出底部计划审批框：先输入修改意见重规划，再按 2 免批编辑执行，最后测 Esc 取消。"""
    model = ScriptedChatModel(script=[
        # 第 1 轮：v1 提交 -> 用户输入修改意见 -> v2 提交 -> 按 2 批准并本轮免批编辑 -> write_file 免批 -> 完成
        tool_call("submit_plan", {"title": "TUI 方案 v1", "plan": "初版"}, "sp-1"),
        tool_call("submit_plan", {"title": "TUI 方案 v2", "plan": "修订版"}, "sp-2"),
        tool_call("write_file", {"path": "tui_ok.txt", "content": "from tui"}, "w-tui"),
        "TUI 实施完成",
        # 第 2 轮：再次 /plan，弹出后按 Esc 取消 -> 保持计划模式
        tool_call("submit_plan", {"title": "待取消方案", "plan": "会被取消"}, "sp-3"),
    ])
    cli, _ = _make_cli(tmp_path, workspace, monkeypatch, lambda mc, **kw: model)
    try:
        def turn1_revise_and_approve(ui: FixedInputUI, pipe):
            pipe.send_text("/plan 实现 TUI 方案\r")
            assert _wait_for(lambda: ui.plan_review is not None and ui.plan_review.title == "TUI 方案 v1")
            assert "模式：计划（只读）" in _plain(ui._footer_fragments())
            # 直接输入修改意见并回车
            pipe.send_text("增加单元测试\r")
            assert _wait_for(lambda: ui.plan_review is not None and ui.plan_review.title == "TUI 方案 v2")
            # 按数字键 2 选择“批准并本轮免批文件编辑”
            pipe.send_text("2")
            assert ui.wait_idle(1)
            assert cli.rt.mode == "default"
            assert ui.footer_state.mode == "default"
            assert "审批：开启" in _plain(ui._footer_fragments())

        def turn2_escape_keeps_plan_mode(ui: FixedInputUI, pipe):
            pipe.send_text("/plan 另一个方案\r")
            assert _wait_for(lambda: ui.plan_review is not None and ui.plan_review.title == "待取消方案")
            pipe.send_text("\x1b")  # Esc
            assert ui.wait_idle(2)
            assert cli.rt.mode == "plan"
            assert ui.footer_state.mode == "plan"
            assert "模式：计划（只读）" in _plain(ui._footer_fragments())

        _drive_tui(cli, turn1_revise_and_approve, turn2_escape_keeps_plan_mode)
        assert (workspace / "tui_ok.txt").read_text(encoding="utf-8") == "from tui"
    finally:
        cli.rt.close()


def test_tui_plan_review_arrows_exit_and_draft_restoration(tmp_path, workspace, monkeypatch):
    """TUI 计划审批支持方向键移动、Enter 选择“暂不执行”退出计划模式，并恢复审批前的输入草稿。"""
    model = ScriptedChatModel(script=[
        tool_call("submit_plan", {"title": "可选方案", "plan": "## 细节\n- 步骤一"}, "sp-exit"),
    ])
    cli, _ = _make_cli(tmp_path, workspace, monkeypatch, lambda mc, **kw: model)
    try:
        def step(ui: FixedInputUI, pipe):
            pipe.send_text("/plan 看看方案\r")
            assert _wait_for(lambda: ui.plan_review is not None)
            # 窄终端截断分支也能正常渲染
            assert len(ui._plan_lines(height=2)) == 2
            # 两次下箭头选中第 3 项（暂不执行），按 Enter 确认
            pipe.send_text("\x1b[B\x1b[B\r")
            assert ui.wait_idle(1)
            assert cli.rt.mode == "default"
            assert ui.footer_state.mode == "default"
            assert "审批：开启" in _plain(ui._footer_fragments())

        _drive_tui(cli, step)
    finally:
        cli.rt.close()
