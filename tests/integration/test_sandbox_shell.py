"""Shell 前后台沙箱执行、失败诊断与单次审批。"""
from __future__ import annotations

import sys
import tempfile
from dataclasses import replace
from unittest.mock import Mock

import pytest
from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.types import Command

from mimir.approval import ApprovalPolicy, unsandboxed_approved
from mimir.cli import AgentCLI
from mimir.commands import BUILTIN_COMMANDS
from mimir.permissions import PermissionEngine, local_settings_path, project_settings_path
from mimir.sandbox import (
    SANDBOX_MODES,
    LinuxSandboxBackend,
    SandboxBackend,
    SandboxPolicy,
    WindowsSandboxBackend,
    WrappedCommand,
)
from mimir.sandbox.status import UNSANDBOXED_WARNING
from mimir.tools import shell
from mimir.tools._common import ToolResult
from mimir.tools.context import ToolContext
from mimir.tui import _Approval
from mimir.turn import TurnRunner
from tests.fakes import ScriptedChatModel, pending_interrupts, run_config, tool_call, tool_calls
from tests.integration.test_permissions_flow import _make_cli
from tests.integration.test_subagents import CONFIG, _make_runtime
from tests.integration.test_tui import drive, wait_for
from tests.unit.test_tools_background import wait_finished


@pytest.fixture
def sandbox_tools(tools_config, tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    backend = Mock(spec=SandboxBackend)
    backend.diagnose_failure.side_effect = SandboxBackend.diagnose_failure
    backend.available.return_value = (True, "测试沙箱")
    ctx = ToolContext(sandbox_backend=backend, session_id="sandbox")
    cfg = replace(tools_config, shell_output_dir=tmp_path / "logs", max_output_chars=600)
    tools = {tool.name: tool for tool in shell.build_shell_tools(cfg, ctx)}
    try:
        yield tools, ctx, backend
    finally:
        ctx.background.close()


@pytest.mark.parametrize("background", [False, True])
def test_restricted_failure_is_reported_without_retry(sandbox_tools, workspace, background):
    tools, ctx, backend = sandbox_tools
    project = project_settings_path(workspace)
    project.parent.mkdir()
    project.write_text("sandbox: {mode: read-only}\n", encoding="utf-8")
    ctx.permission_engine = PermissionEngine.from_workspace(workspace)
    script = "import sys; print('output' * 200); print('Read-only file system', file=sys.stderr); sys.exit(1)"
    wrapped = WrappedCommand([sys.executable, "-I", "-c", script], workspace, {})
    backend.wrap_command.return_value = wrapped
    result = tools["run_shell"].invoke({"command": "echo test", "run_in_background": background})
    if background:
        assert "bg-1" in result
        ctx.permission_engine = PermissionEngine(workspace)
        wait_finished(ctx, "bg-1")
        result = tools["shell_output"].invoke({"task_id": "bg-1", "filter": "no-match"})
    backend.wrap_command.assert_called_once()
    options = backend.wrap_command.call_args.kwargs
    assert options["workspace"] == options["cwd"] == workspace
    assert options["policy"] == SandboxPolicy(mode="read-only")
    assert "MIMIR_CWD_FILE" not in options["env"]
    assert isinstance(result, ToolResult) and result.is_error
    assert result.text.startswith("[沙箱提示]") and "read-only / 断网" in result.text
    assert "Read-only file system" in result.text and "unsandboxed=true" in result.text
    assert len(result.text) <= 600


@pytest.mark.parametrize("background", [False, True])
def test_wrap_failure_never_spawns_plain_command(sandbox_tools, monkeypatch, background):
    tools, ctx, backend = sandbox_tools
    backend.wrap_command.side_effect = RuntimeError("沙箱初始化失败")
    spawn = Mock(side_effect=AssertionError("不应在沙箱外重试"))
    monkeypatch.setattr(shell, "spawn_managed_process", spawn)
    result = tools["run_shell"].invoke({"command": "echo test", "run_in_background": background})
    assert result.is_error and "沙箱初始化失败" in result.text
    assert ctx.background.list_tasks() == []
    backend.wrap_command.assert_called_once()
    spawn.assert_not_called()


def test_missing_bubblewrap_reports_degradation(sandbox_tools, monkeypatch):
    tools, ctx, _ = sandbox_tools
    ctx.sandbox_backend = LinuxSandboxBackend()
    monkeypatch.setattr(ctx.sandbox_backend, "executable", None)
    run = Mock(return_value=shell.ProcessResult(0, "ok", "", 0.1))
    monkeypatch.setattr(shell, "run_process", run)
    result = tools["run_shell"].invoke({"command": "echo test"})
    assert "未检测到 bubblewrap" in result and "已降级" in result
    assert run.call_args.kwargs["sandbox"] is None


def test_windows_cleanup_error_preserves_command_result(sandbox_tools, workspace, monkeypatch, caplog):
    tools, ctx, _ = sandbox_tools
    ctx.sandbox_backend = WindowsSandboxBackend()
    command = ctx.sandbox_backend.wrap_command(
        ["echo"], cwd=workspace, workspace=workspace, env={}, policy=SandboxPolicy(),
    )
    with monkeypatch.context() as patch:
        patch.setattr(ctx.sandbox_backend, "wrap_command", Mock(return_value=command))
        patch.setattr(type(command), "spawn", Mock(return_value=(Mock(), None)))
        patch.setattr(command.temporary, "cleanup", Mock(side_effect=PermissionError("busy")))
        patch.setattr(shell, "_collect_foreground", Mock(return_value=shell.ProcessResult(0, "ok", "", 0.1)))
        result = tools["run_shell"].invoke({"command": "echo ok"})
    command.close()
    assert "退出码：0" in result and "ok" in result
    assert "清理沙箱临时目录" in caplog.text and "busy" in caplog.text


def test_danger_full_access_skips_backend_but_keeps_env_and_denials(sandbox_tools, workspace, monkeypatch):
    tools, ctx, backend = sandbox_tools
    engine = PermissionEngine.from_workspace(workspace)
    settings = replace(engine.settings, sandbox=SandboxPolicy(mode="danger-full-access"))
    ctx.permission_engine = PermissionEngine(workspace, settings=settings, builtin_deny=engine.builtin_deny)
    monkeypatch.setenv("TEST_API_KEY", "hidden")
    run = Mock(return_value=shell.ProcessResult(1, "", "Permission denied", 0.1))
    monkeypatch.setattr(shell, "run_process", run)
    result = tools["run_shell"].invoke({"command": "echo test"})
    assert "[沙箱提示]" not in result and "Permission denied" in result
    assert run.call_args.kwargs["sandbox"] is None and "TEST_API_KEY" not in run.call_args.kwargs["env"]
    assert tools["run_shell"].invoke({"command": "rm -rf /"}).is_error
    backend.wrap_command.assert_not_called()
    run.assert_called_once()


@pytest.mark.parametrize("mode", ["default", "accept-edits", "auto"])
def test_each_unsandboxed_call_requires_approval_before_execution(
    make_graph, sandbox_tools, workspace, monkeypatch, mode,
):
    tools, ctx, backend = sandbox_tools
    project = project_settings_path(workspace)
    project.parent.mkdir()
    project.write_text('permissions:\n  allow: ["run_shell"]\n  deny: ["run_shell(echo blocked)"]\n', encoding="utf-8")
    ctx.permission_engine = PermissionEngine.from_workspace(workspace)
    policy = ApprovalPolicy([], enabled=mode != "auto", engine=ctx.permission_engine)
    policy.allow("run_shell")
    run = Mock(return_value=shell.ProcessResult(0, "ok", "", 0.1))
    monkeypatch.setattr(shell, "run_process", run)
    args = {"command": "echo test", "unsandboxed": True}
    assert tools["run_shell"].args["unsandboxed"]["default"] is False
    assert tools["run_shell"].invoke(args).is_error
    batch = tool_calls(
        ("run_shell", {**args, "command": "echo blocked"}, "deny"),
        ("run_shell", args, "once"),
        ("run_shell", args, "again"),
        ("run_shell", {"command": "echo normal"}, "normal"),
    )
    graph = make_graph(ScriptedChatModel(script=[batch, "完成"]), tools=list(tools.values()), approval=policy)
    config = run_config()
    graph.invoke({"messages": [HumanMessage("执行")], "execution_mode": mode}, config)
    request = pending_interrupts(graph, config)[0].value
    assert request["id"] == "once" and request["unsandboxed"] is True and "suggested_rule" not in request
    graph.invoke(Command(resume={"approved": True}), config)
    assert pending_interrupts(graph, config)[0].value["id"] == "again"
    run.assert_not_called()
    final = graph.invoke(Command(resume={"approved": False}), config)
    results = [msg for msg in final["messages"] if isinstance(msg, ToolMessage)]
    assert [(msg.tool_call_id, msg.status) for msg in results] == [
        ("deny", "error"), ("once", "success"), ("again", "error"), ("normal", "success"),
    ]
    assert "echo blocked" in results[0].content and "用户拒绝" in results[2].content
    assert [call.kwargs["sandbox"] for call in run.call_args_list] == [
        None, shell.ShellSandbox(backend, workspace, SandboxPolicy()),
    ]
    assert not unsandboxed_approved.get()


def test_denial_then_explicit_background_retry(make_graph, sandbox_tools, monkeypatch):
    tools, ctx, _ = sandbox_tools
    blocked = shell.ProcessResult(1, "", "Network is unreachable", 0.1)
    monkeypatch.setattr(shell, "run_process", Mock(return_value=blocked))
    start = Mock(return_value=Mock(task_id="bg-1"))
    monkeypatch.setattr(ctx.background, "start", start)
    model = ScriptedChatModel(script=[
        tool_call("run_shell", {"command": "echo test"}, "initial"),
        tool_call("run_shell", {"command": "echo test", "unsandboxed": True, "run_in_background": True}, "retry"),
        "完成",
    ])
    graph = make_graph(model, tools=list(tools.values()), approval=ApprovalPolicy([], enabled=False))
    config = run_config()
    graph.invoke({"messages": [HumanMessage("运行")]}, config)
    first = model.calls[1][-1]
    assert first.status == "error" and first.content.startswith("[沙箱提示]")
    assert "unsandboxed=true" in first.content and "Network is unreachable" in first.content
    assert pending_interrupts(graph, config)[0].value["id"] == "retry"
    start.assert_not_called()
    graph.invoke(Command(resume={"approved": True}), config)
    start.assert_called_once()
    assert start.call_args.kwargs["sandbox"] is None


@pytest.mark.parametrize("args", [
    {"command": "echo test", "unsandboxed": "true"},
    {"command": "echo test", "unsandboxed": True},
])
def test_validation_and_plan_gate_run_before_approval(make_graph, sandbox_tools, args):
    tools, _, backend = sandbox_tools
    model = ScriptedChatModel(script=[tool_call("run_shell", args), "完成"])
    graph = make_graph(model, tools=list(tools.values()))
    config = run_config()
    mode = "plan" if args["unsandboxed"] is True else "default"
    final = graph.invoke({"messages": [HumanMessage("执行")], "execution_mode": mode}, config)
    assert not pending_interrupts(graph, config)
    result = next(msg for msg in final["messages"] if isinstance(msg, ToolMessage))
    assert result.status == "error" and ("计划模式" if mode == "plan" else "参数不合法") in result.content
    backend.wrap_command.assert_not_called()


def test_approval_interfaces_only_offer_one_time_authorization(monkeypatch):
    value = {"tool": "run_shell", "unsandboxed": True, "args": {"command": "echo test", "unsandboxed": True}}
    options = _Approval(value, Mock()).choices()
    assert [(answer, always) for _, answer, always in options] == [
        ({"approved": True}, False), ({"approved": False}, False),
    ]
    cli = Mock()
    monkeypatch.setattr(sys.stdin, "isatty", lambda: False)
    decision, always = AgentCLI._ask_approval(cli, value)
    assert not decision["approved"] and not always
    cli.console.input.assert_not_called()
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    cli.console.input.side_effect = ["a", "y"]
    decision, always = AgentCLI._ask_approval(cli, value)
    assert not decision["approved"] and not always
    assert AgentCLI._ask_approval(cli, value) == ({"approved": True}, False)
    assert "始终允许" not in cli.console.input.call_args.args[0]


def test_subagent_asks_even_after_parent_always_allow(tmp_path, workspace, monkeypatch):
    main = ScriptedChatModel(script=[
        tool_call("run_shell", {"command": "pytest -q"}, "normal"),
        tool_call("subagent", {"agent": "general", "prompt": "运行测试", "description": "测试"}, "sub"),
        "完成",
    ])
    args = {"command": "pytest -q", "unsandboxed": True}
    sub = ScriptedChatModel(script=[
        tool_call("run_shell", args, "child1"), tool_call("run_shell", args, "child2"), "已完成",
    ])
    run = Mock(return_value=shell.ProcessResult(0, "ok", "", 0.1))
    monkeypatch.setattr(shell, "run_process", run)
    rt = _make_runtime(
        tmp_path, workspace, monkeypatch, lambda mc, **kw: main if mc.name == "main-model" else sub,
        CONFIG.replace("explore: fast-model", "general: fast-model"),
    )
    requests = []

    def ask(value):
        requests.append(value)
        if value.get("subagent"):
            assert value["unsandboxed"] and "suggested_rule" not in value
            return {"approved": value["id"] == "child1", "project_rule": "run_shell(pytest*)"}, True
        return {"approved": True}, True

    try:
        end = TurnRunner(rt, lambda event: None, ask, streaming=False).run("测试")
        assert end.error is None
        assert [item["id"] for item in requests] == ["normal", "child1", "child2"]
        assert run.call_count == 2 and run.call_args.kwargs["sandbox"] is None
        assert not local_settings_path(workspace).exists()
    finally:
        rt.close()


def test_sandbox_command_is_session_local_and_preserves_model_cache(tmp_path, workspace, monkeypatch):
    project = project_settings_path(workspace)
    project.parent.mkdir()
    project.write_text("sandbox: {mode: read-only}\n", encoding="utf-8")
    cli, output = _make_cli(tmp_path, workspace, monkeypatch, ScriptedChatModel())
    runtime = cli.rt
    ctx = runtime.tool_ctx
    backend = LinuxSandboxBackend()
    backend.executable = "/usr/bin/bwrap"
    ctx.sandbox_backend = backend
    graph = runtime.graph
    original_session = runtime.thread_id
    prompt = runtime._system_prompt(runtime.model_config)
    tools = runtime.tools
    run = Mock(return_value=shell.ProcessResult(0, "ok", "", 0.1))
    monkeypatch.setattr(shell, "run_process", run)
    try:
        assert "sandbox" in BUILTIN_COMMANDS
        assert {"/sandbox", *(f"/sandbox {mode}" for mode in SANDBOX_MODES)} <= set(cli.completion_words())
        cli.handle_command("/sandbox")
        assert "read-only" in output.getvalue()
        cli.handle_command("/sandbox invalid")
        assert "用法" in output.getvalue() and ctx.sandbox_mode is None
        cli._runner = Mock()
        cli.handle_command("/sandbox danger-full-access")
        assert "当前轮次结束" in output.getvalue() and ctx.sandbox_mode is None
        cli._runner = None
        tool = next(tool for tool in tools if tool.name == "run_shell")
        for mode in SANDBOX_MODES:
            cli.handle_command(f"/sandbox {mode}")
            assert ctx.sandbox_policy.mode == mode
            tool.invoke({"command": "echo test"})
            sandbox = run.call_args.kwargs["sandbox"]
            if mode == "danger-full-access":
                assert sandbox is None and "无文件/网络隔离" in output.getvalue()
            else:
                assert sandbox.policy.mode == mode
        assert runtime.graph is graph and runtime.tools is tools
        assert runtime._system_prompt(runtime.model_config) == prompt
        assert runtime.permissions.sandbox_policy.mode == "read-only"
        assert not local_settings_path(workspace).exists()
        runtime.new_session()
        assert ctx.sandbox_policy.mode == "read-only"
        cli.handle_command("/sandbox workspace-write")
        runtime.resume_session(original_session)
        assert ctx.sandbox_policy.mode == "read-only"
    finally:
        runtime.close()


def test_startup_and_sandbox_show_actual_platform_limits(tmp_path, workspace, monkeypatch):
    cli, output = _make_cli(tmp_path, workspace, monkeypatch, ScriptedChatModel())
    backend = WindowsSandboxBackend()
    monkeypatch.setattr(backend, "available", lambda: (True, "Job Object · 受限令牌 · 尚无文件系统和网络硬隔离"))
    cli.rt.tool_ctx.sandbox_backend = backend
    try:
        cli.handle_command("/sandbox")
        assert "Windows Restricted Token" in output.getvalue() and "尚无文件系统和网络硬隔离" in output.getvalue()
        assert "断网" not in output.getvalue()
        linux = LinuxSandboxBackend()
        linux.executable = None
        cli.rt.tool_ctx.sandbox_backend = linux
        cli.banner()
        assert "未检测到 bubblewrap" in output.getvalue() and "已降级" in output.getvalue()
    finally:
        cli.rt.close()


def test_general_subagent_inherits_current_session_sandbox(tmp_path, workspace, monkeypatch):
    parent = ScriptedChatModel(script=[tool_call("subagent", {
        "agent": "general", "prompt": "检查", "description": "子任务",
    }), "完成"])
    child = ScriptedChatModel(script=[tool_call("run_shell", {"command": "echo test"}), "完成"])
    run = Mock(return_value=shell.ProcessResult(0, "ok", "", 0.1))
    monkeypatch.setattr(shell, "run_process", run)
    backend = Mock(spec=SandboxBackend)
    monkeypatch.setattr(shell, "detect_sandbox_backend", lambda **kwargs: backend)
    runtime = _make_runtime(
        tmp_path, workspace, monkeypatch, lambda mc, **kw: parent if mc.name == "main-model" else child,
        CONFIG.replace("explore: fast-model", "general: fast-model"),
    )
    try:
        runtime.tool_ctx.sandbox_mode = "read-only"
        end = TurnRunner(runtime, lambda event: None, lambda request: ({"approved": True}, False)).run("测试")
        assert end.error is None
        run.assert_called_once()
        assert run.call_args.kwargs["sandbox"].policy.mode == "read-only"
    finally:
        runtime.close()


@pytest.mark.parametrize("choice, approved", [("1", True), ("2", False)])
def test_unsandboxed_tui_warning_and_single_choice(tmp_path, workspace, monkeypatch, choice, approved):
    model = ScriptedChatModel(script=[tool_call("run_shell", {
        "command": "echo test", "description": "访问额外目录", "unsandboxed": True,
    }), "结束"])
    cli, _ = _make_cli(tmp_path, workspace, monkeypatch, model)
    run = Mock(return_value=shell.ProcessResult(0, "ok", "", 0.1))
    monkeypatch.setattr(shell, "run_process", run)

    def approve(ui, pipe):
        pipe.send_text("运行命令\r")
        assert wait_for(lambda: ui.approval is not None)
        style, title = ui._approval_lines()[0][0]
        assert style == "class:approval-unsandboxed" and UNSANDBOXED_WARNING in title
        assert not run.called
        pipe.send_text(choice)
        assert ui.wait_idle(1)

    try:
        text = drive(cli, approve)
        assert UNSANDBOXED_WARNING in text and "访问额外目录" in text and "echo test" in text
        assert run.call_count == int(approved)
        assert "run_shell" not in cli.rt.approval.session_allowed
        assert not local_settings_path(workspace).exists()
    finally:
        cli.rt.close()
