"""AgentCLI：斜杠命令分发、一轮对话（含工具确认）、main() 入口和 `python -m mimir` 冒烟测试。

模型换成假模型，Console 输出写进 StringIO，不用真实终端。
"""
from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path

import pytest
from rich.console import Console

from mimir import cli as cli_mod
from mimir.agent import AgentRuntime
from mimir.approval import ApprovalPolicy
from mimir.cli import AgentCLI, main
from mimir.config import ConfigError, load_settings
from mimir.sandbox import LinuxSandboxBackend
from tests.fakes import ScriptedChatModel, tool_call
from tests.unit.test_shell_process import _wait_for_file, _wait_pid_dead
from tests.unit.test_tools_shell import _py_exec

CONFIG = """
agent:
  name: Mimir
  default_model: m1
  system_prompt: "测试"
  project:
    git_status: false
models:
  m1: {provider: openai, model: model-one, api_key: x}
  m2: {provider: openai, model: model-two, api_key: x}
tools:
  require_approval: [write_file]
memory:
  db_path: data/sessions.db
  transcripts: {enabled: true, dir: data/transcripts}
cli:
  stream: false
  history_file: ""
logging:
  file: ""
"""

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def models():
    return {"m1": ScriptedChatModel(responder=lambda m: "来自 m1"),
            "m2": ScriptedChatModel(responder=lambda m: "来自 m2")}


@pytest.fixture
def config_file(tmp_path, workspace, models, monkeypatch):
    monkeypatch.setattr("mimir.agent.create_llm", lambda mc, **kw: models[mc.name])
    # 测试里没有真实终端，不创建 prompt_toolkit 会话
    monkeypatch.setattr(AgentCLI, "_make_prompt_session", lambda self: None)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(CONFIG, encoding="utf-8")
    return cfg


@pytest.fixture
def app(config_file, workspace):
    rt = AgentRuntime(load_settings(config_file, workspace=workspace))
    console = Console(file=io.StringIO(), width=120, force_terminal=False, color_system=None)
    yield AgentCLI(rt, console)
    rt.close()


def out(app: AgentCLI) -> str:
    return app.console.file.getvalue()


def test_history_and_transcript_keep_todo_reminders_internal(app):
    from langchain_core.messages import HumanMessage, ToolMessage

    from mimir.todo import TODO_REMINDER_KEY, with_todo_reminder

    todos = [{"content": "只在提醒中的任务", "status": "pending"}]
    messages = [
        with_todo_reminder(HumanMessage("用户正文"), "snapshot", todos),
        tool_call("read_file", {"path": "a.txt"}, "read"),
        with_todo_reminder(ToolMessage("工具结果", tool_call_id="read", name="read_file"), "nudge", todos),
    ]
    app.rt.graph.update_state(app.rt.run_config(), {"messages": messages}, as_node="tools")
    app.rt.sync_transcript()
    app.handle_command("/history")
    transcript = app.rt.transcript.path(app.rt.thread_id).read_text(encoding="utf-8")
    assert "用户正文" in out(app) and "工具结果" in out(app)
    for text in (out(app), transcript):
        assert TODO_REMINDER_KEY not in text and "<system-reminder>" not in text
        assert "只在提醒中的任务" not in text


def answers(monkeypatch, app, *replies):
    """依次回答 console.input 的提问。"""
    it = iter(replies)
    monkeypatch.setattr(app.console, "input", lambda prompt="": next(it))


# ---------------- 斜杠命令 ----------------
def test_unknown_command(app):
    app.handle_command("/nope")
    assert "未知命令 /nope" in out(app)


@pytest.mark.parametrize("cmd", ["/help", "/h", "/?"])
def test_help_lists_commands(app, cmd):
    app.handle_command(cmd)
    text = out(app)
    for c in ("/new", "/resume", "/usage", "/tasks", "/todos", "/agents", "/exit"):
        assert c in text


def test_tools_command_shows_read_only_column(app):
    """需求文档 1.6 节：/tools 表格加“只读”列（read_file 只读，write_file 不是）。"""
    app.handle_command("/tools")
    text = out(app)
    assert "只读" in text
    lines = text.splitlines()
    read_line = next(line for line in lines if "read_file" in line)
    write_line = next(line for line in lines if "write_file" in line)
    cols_read = [c.strip() for c in read_line.split("│")]
    cols_write = [c.strip() for c in write_line.split("│")]
    assert "是" in cols_read
    # write_file 所在行的“只读”列不应为“是”（写工具不是只读）
    assert cols_write[2] != "是" if len(cols_write) > 2 else True


@pytest.mark.parametrize("required,allowed,enabled,expected", [
    (False, False, True, "按参数"),
    (True, False, True, "是"),
    (False, True, True, "已始终允许"),
    (False, False, False, "按参数"),
])
def test_tools_displays_argument_rules_without_evaluating_them(app, required, allowed, enabled, expected):
    def should_not_run(args):
        pytest.fail("显示工具列表不应执行参数规则")

    app.rt.approval = ApprovalPolicy(
        ["read_file"] if required else [], enabled=enabled, arg_rules={"read_file": should_not_run},
    )
    if allowed:
        app.rt.approval.allow("read_file")
    app.handle_command("/tools")
    line = next(line for line in out(app).splitlines() if "read_file" in line)
    assert [cell.strip() for cell in line.split("│")][3] == expected


def test_config_lists_only_tools_declared_required(app):
    app.rt.approval = ApprovalPolicy(
        ["write_file", "disabled_tool"], enabled=False, arg_rules={"read_file": lambda args: True},
    )
    app.rt.approval.allow("write_file")
    app.handle_command("/config")
    text = out(app)
    assert "write_file" in text and "disabled_tool" in text
    assert "read_file" not in text


def test_config_command_and_runtime_logs_do_not_expose_search_key(config_file, workspace, monkeypatch, caplog):
    secret = "sk-search-cli-test"
    monkeypatch.setenv("MIMIR_SEARCH_API_KEY", secret)
    settings = load_settings(config_file, workspace=workspace)
    assert settings.tools.web_search_api_key == secret
    console = Console(file=io.StringIO(), width=120, color_system=None)
    with caplog.at_level("INFO", logger="mimir"):
        runtime = AgentRuntime(settings)
        try:
            AgentCLI(runtime, console).handle_command("/config")
        finally:
            runtime.close()
    assert "当前配置" in console.file.getvalue()
    assert "使用模型" in caplog.text
    assert secret not in console.file.getvalue()
    assert secret not in caplog.text


@pytest.mark.parametrize("cmd", [
    "/tools", "/config", "/usage", "/model", "/think", "/sessions", "/history", "/tasks", "/todos", "/agents",
])
def test_info_commands_do_not_fail(app, cmd):
    app.handle_command(cmd)
    assert "命令执行失败" not in out(app)


def test_todos_command_shows_empty_and_full_ordered_list(app):
    app.handle_command("/todos")
    assert "当前没有任务清单" in out(app)

    todos = [
        {"content": "第一步完整描述", "status": "pending"},
        {"content": "第二步完整描述", "status": "in_progress"},
        {"content": "第三步已完成", "status": "completed"},
    ]
    app.rt.graph.update_state(app.rt.run_config(), {"todos": todos}, as_node="tools")
    app.handle_command("/todos")
    text = out(app)
    assert "第一步完整描述" in text and "第二步完整描述" in text and "第三步已完成" in text
    assert text.index("第一步完整描述") < text.index("第二步完整描述") < text.index("第三步已完成")
    assert "待做" in text and "进行中" in text and "已完成" in text
    assert "/todos" in app.completion_words()


def test_agents_catalog_shows_role_sources_effective_models_and_loading_warnings(app):
    from dataclasses import replace

    app.console.width = 180
    specs = app.rt.subagents.specs
    specs["review"] = replace(specs["explore"], name="review", source="project", model="missing-profile")
    specs["plan"] = replace(specs["plan"], source="user", model="m2", reasoning="medium")
    app.rt.settings.agent.subagents.models["explore"] = "m2"
    app.rt.subagents.warnings.append("加载子智能体角色 bad.md 失败：description 必须非空")
    app.handle_command("/agents")
    text = out(app)
    for word in ("可用子智能体角色", "explore", "plan", "general", "review", "内置", "用户", "项目", "只读", "可写",
                 "m2", "medium", "25", "30", "40", "回退", "角色加载警告", "bad.md", "当前会话暂无子智能体运行记录"):
        assert word in text
    assert "/agents" in app.completion_words()


@pytest.mark.parametrize("outcome", ["success", "error"])
def test_subagent_cli_receipt_and_agents_history_are_scoped_to_current_session(app, models, workspace,
                                                                            monkeypatch, outcome):
    from langchain_core.messages import AIMessage

    (workspace / "module.py").write_text("def useful(): pass\n", encoding="utf-8")
    child = ScriptedChatModel(script=[
        tool_call("read_file", {"path": "module.py"}, "child-read"),
        AIMessage("结论：module.py:1 定义 useful。", usage_metadata={
            "input_tokens": 300, "output_tokens": 50, "total_tokens": 350,
        }) if outcome == "success" else RuntimeError("子模型测试失败"),
    ])
    monkeypatch.setattr(app.rt, "create_subagent_llm", lambda *args, **kwargs: child)
    models["m1"].script = [tool_call("subagent", {
        "agent": "explore", "prompt": "详细任务内容，不应出现在调用摘要中", "description": "调研模块",
    }, "dispatch"), "主汇总"]
    app.run_turn("调研模块")
    text = out(app)
    run = app.rt.store.list_subagent_runs(app.rt.thread_id)[0]
    assert text.count("● subagent(explore: 调研模块)") == 1
    assert text.count(f"[explore #{run.agent_id}]") == 1
    assert "详细任务内容" not in text and "启动中" not in text and "整理结论" not in text
    assert "1 步" in text and "主汇总" in text
    if outcome == "success":
        assert "↑ 300 ↓ 50" in text and "module.py:1" in text and "✓" in text
    else:
        assert "✗" in text and "子模型测试失败" in text

    previous_messages = app.rt.messages()
    app.handle_command("/agents")
    app.handle_command(f"/agents #{run.agent_id}")
    text = out(app)
    assert "当前会话子智能体运行记录" in text and run.agent_id in text
    assert "最近对话摘要" in text and "read_file" in text
    jsonl = app.rt.transcript.path(f"sub:{app.rt.thread_id}:{run.agent_id}")
    assert jsonl.as_posix() in "".join(text.split()) and jsonl.exists()
    assert app.rt.messages() == previous_messages
    app.handle_command("/new")
    app.console.file.seek(0)
    app.console.file.truncate()
    app.handle_command(f"/agents {run.agent_id}")
    assert "当前会话中找不到子智能体" in out(app)
    assert "module.py:1" not in out(app)


def test_agents_metadata_without_checkpoint_shows_empty_history(app, tmp_path):
    app.rt.store.save_subagent_run(app.rt.thread_id, "a1b2c3d4", agent_name="explore",
                                  description="尚未开始", model="m1")
    app.rt.transcript.enabled = False
    app.rt.transcript.dir = tmp_path / ("very-long-segment-" * 6)
    app.console.width = 60
    app.handle_command("/agents a1b2c3d4")
    assert "暂无对话记录" in out(app) and "明文记录已关闭" in out(app)


def test_subagent_receipt_handles_a_call_without_final_progress(app):
    from langchain_core.messages import ToolMessage

    from mimir.turn import SubagentProgress, ToolResult

    app.on_event(SubagentProgress("call", "a1b2c3d4", "explore", "调研", 0, "启动中…"))
    app.on_event(ToolResult(ToolMessage("调用失败", name="subagent", tool_call_id="call", status="error")))
    assert "执行失败" in out(app) and "调用失败" in out(app)
    assert app._subagent_progress == {}


def test_todos_follow_new_resume_and_model_switch(app, models):
    from langchain_core.messages import HumanMessage

    from mimir.todo import todo_reminder_of

    thread_id = app.rt.thread_id
    todos = [{"content": "恢复后继续的任务", "status": "in_progress"}]
    app.rt.graph.update_state(app.rt.run_config(), {
        "todos": todos, "todo_calls_since_update": 7, "todo_nudge_sent": True,
    }, as_node="tools")
    app.rt.store.touch(thread_id, "任务会话", app.rt.model_name)

    app.handle_command("/model m2")
    assert app.rt.todos() == todos
    assert app.rt.state().values["todo_calls_since_update"] == 7
    assert app.rt.state().values["todo_nudge_sent"] is True

    app.handle_command("/new")
    assert app.rt.todos() == []
    app.handle_command(f"/resume {thread_id}")
    assert app.rt.todos() == todos
    assert app.rt._todo_snapshot_pending is True

    models["m2"].script = ["已继续"]
    app.run_turn("继续任务")
    message = next(m for m in app.rt.messages() if isinstance(m, HumanMessage) and m.content == "继续任务")
    assert todo_reminder_of(message) == {"kind": "snapshot", "todos": todos}


def test_command_exception_is_reported(app, monkeypatch):
    def boom(_):
        raise RuntimeError("坏了")

    monkeypatch.setattr(app, "cmd_tools", boom)
    app.handle_command("/tools")
    assert "命令执行失败：坏了" in out(app)


def test_tasks_empty_list_and_completion(app):
    app.handle_command("/tasks")
    assert "暂无后台任务" in out(app)
    assert "/tasks" in app.completion_words()
    assert "/tasks kill" in app.completion_words()


def test_tasks_list_does_not_consume_output_and_kill_needs_no_confirmation(app, monkeypatch):
    tools = {t.name: t for t in app.rt.tools}
    command = _py_exec(
        app.rt.tool_ctx.shell_spec.kind, "import time; print('UNREAD_MARKER', flush=True); time.sleep(60)",
    )
    tools["run_shell"].invoke({"command": command, "description": "测试开发服务器", "run_in_background": True})
    info = app.rt.tool_ctx.background.list_tasks()[0]
    _wait_for_file(info.log_path)
    app.handle_command("/tasks")
    assert "bg-1" in out(app) and "运行中" in out(app)
    assert "测试开发服务器" in out(app)
    assert "后台任务 1" in app.status_line()
    assert "UNREAD_MARKER" in tools["shell_output"].invoke({"task_id": "bg-1"}).text
    monkeypatch.setattr(app.console, "input", lambda *a, **kw: pytest.fail("显式结束后台任务无需确认"))
    app.handle_command("/tasks kill bg-1")
    assert "已结束" in out(app)
    assert app.rt.tool_ctx.background.running_count() == 0
    assert _wait_pid_dead(info.pid)
    assert "后台任务" not in app.status_line()
    app.handle_command("/tasks")
    assert "退出码" in out(app)


@pytest.mark.parametrize("arg", ["unknown", "kill", "kill bg-1 extra"])
def test_tasks_invalid_arguments(app, arg):
    app.handle_command(f"/tasks {arg}")
    assert "用法：/tasks" in out(app)


def test_tasks_unknown_id(app):
    app.handle_command("/tasks kill bg-99")
    assert "找不到后台任务 bg-99" in out(app)


def test_model_switch(app):
    # /model 通过交互式分组选择器切换模型并同时调整推理强度
    app.model_selector = lambda groups: ("m2", "high")
    app.handle_command("/model")
    assert app.rt.model_name == "m2"
    assert app.rt.reasoning_level == "high"
    assert "已切换到" in out(app)

    # 再次打开保持同一模型但只调推理强度
    app.model_selector = lambda groups: ("m2", "low")
    app.handle_command("/model")
    assert app.rt.model_name == "m2"
    assert app.rt.reasoning_level == "low"
    assert "推理强度已设为" in out(app)

    # 模型与推理强度都未变
    app.model_selector = lambda groups: ("m2", "low")
    app.handle_command("/model")
    assert "当前已是" in out(app) and "m2" in out(app)

    # 取消选择（返回 None）不改变当前模型
    app.model_selector = lambda groups: None
    app.handle_command("/model")
    assert app.rt.model_name == "m2" and app.rt.reasoning_level == "low"


def test_model_and_reasoning_selection_survive_restart(app, workspace):
    app.model_selector = lambda groups: ("m2", "high")
    app.handle_command("/model")
    settings = load_settings(app.settings.config_path, workspace=workspace)
    assert settings.agent.default_model == "m2"
    assert settings.models["m2"].reasoning == "high"
    reopened = AgentRuntime(settings)
    try:
        assert reopened.model_name == "m2" and reopened.reasoning_level == "high"
    finally:
        reopened.close()
    app.handle_command("/think low")
    assert load_settings(app.settings.config_path, workspace=workspace).models["m2"].reasoning == "low"


def test_model_selection_cancel_and_failed_save_preserve_config(app, monkeypatch):
    original = app.settings.config_path.read_text(encoding="utf-8")
    graph = app.rt.graph
    app.model_selector = lambda groups: None
    app.handle_command("/model")
    assert app.settings.config_path.read_text(encoding="utf-8") == original

    def fail(*args, **kwargs):
        raise OSError("无法写入配置")

    monkeypatch.setattr("mimir.model_management.save_user_config", fail)
    app.model_selector = lambda groups: ("m2", "high")
    app.handle_command("/model")
    assert app.rt.model_name == "m1" and app.rt.graph is graph
    assert app.rt.reasoning_level == "off"
    assert app.settings.config_path.read_text(encoding="utf-8") == original
    assert "切换并保存模型失败" in out(app)


@pytest.mark.parametrize("kind", ["model", "provider"])
def test_delete_model_or_provider_updates_config_runtime_and_restart(app, workspace, monkeypatch, kind):
    import yaml

    from mimir.config import load_providers_and_models

    raw = yaml.safe_load(app.settings.config_path.read_text(encoding="utf-8"))
    raw["providers"] = {"Keep": {"protocol": "openai_compat"}, "Ariva": {"protocol": "responses"}}
    raw["models"]["m1"]["provider_name"] = "Keep"
    raw["models"]["m2"]["provider_name"] = "Ariva"
    app.settings.config_path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    providers, models = load_providers_and_models(app.settings.config_path)
    app.rt.reload_models(providers, models)
    app.model_selector = lambda groups: ("m2", "high")
    app.handle_command("/model")
    app.run_turn("保留的历史")
    history = app.rt.messages()
    if kind == "model":
        from mimir.select import ModelDeletion

        app.model_selector = lambda groups: ModelDeletion("m2")
        app.handle_command("/model")
    else:
        answers(monkeypatch, app, "n", "y")
        app.handle_command("/provider delete Ariva")
        assert "m2" in app.settings.models
        app.handle_command("/provider delete Ariva")
    assert list(app.settings.models) == ["m1"] and app.rt.model_name == "m1"
    assert app.rt.messages() == history
    reloaded = load_settings(app.settings.config_path, workspace=workspace)
    assert reloaded.agent.default_model == "m1" and list(reloaded.models) == ["m1"]
    assert ("Ariva" in reloaded.providers) is (kind == "model")
    assert "Keep" in reloaded.providers
    assert "已删除" in out(app)


def test_delete_model_from_selector_prevents_removing_last_model(app):
    from mimir.select import ModelDeletion

    app.model_selector = lambda groups: ModelDeletion("m2")
    app.handle_command("/model")
    assert list(app.settings.models) == ["m1"]
    app.model_selector = lambda groups: ModelDeletion("m1")
    app.handle_command("/model")
    assert list(app.settings.models) == ["m1"]
    assert "至少保留一个模型" in out(app)


def test_delete_failure_preserves_runtime_and_config(app, monkeypatch):
    from mimir.model_management import delete_models

    graph = app.rt.graph
    original = app.settings.config_path.read_text(encoding="utf-8")

    def fail(*args, **kwargs):
        raise OSError("无法写入配置")

    monkeypatch.setattr("mimir.model_management.save_user_config", fail)
    with pytest.raises(OSError):
        delete_models(app.rt, ["m1"])
    assert app.rt.graph is graph and app.rt.model_name == "m1" and set(app.settings.models) == {"m1", "m2"}
    assert app.settings.config_path.read_text(encoding="utf-8") == original


def test_model_arg_deprecated_and_noninteractive_fallback(app, monkeypatch):
    # 放弃 /model <名称> 参数切换
    app.handle_command("/model m2")
    assert app.rt.model_name == "m1"
    assert "使用 Delete 删除选中模型" in out(app)
    app.handle_command("/model delete")
    assert list(app.settings.models) == ["m1", "m2"]
    assert "/model delete" not in app.completion_words()

    # 非 TTY 环境下退回按提供商分组的只读列表
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    monkeypatch.setattr("sys.stdout.isatty", lambda: False)
    app.handle_command("/model")
    text = out(app)
    assert "模型列表" in text and "未分组" in text and "m1" in text and "m2" in text
    assert "/model m1" not in app.completion_words()
    assert "/provider add" in app.completion_words()


def test_provider_list_and_add_hot_reload(app, monkeypatch):
    import yaml

    from mimir.onboarding import provider_and_model_specs, save_provider_models
    from mimir.onboarding_ui import WizardResult
    from mimir.providers import PROTOCOLS, provider_env_key
    from mimir.select import ModelRow

    monkeypatch.delenv(provider_env_key("阿里云百炼"), raising=False)
    app.handle_command("/provider")
    assert "暂无已命名的提供商" in out(app)

    app.handle_command("/provider bad")
    assert "用法：/provider 或 /provider add" in out(app)

    # 取消添加
    app.provider_adder = lambda: WizardResult(saved=False)
    app.handle_command("/provider add")
    assert "已取消" in out(app)

    # 模拟向导写入新提供商并选择不切换当前模型
    def fake_add_keep():
        raw = yaml.safe_load(app.settings.config_path.read_text(encoding="utf-8"))
        pspec, mspecs = provider_and_model_specs(
            raw, "阿里云百炼", "https://dashscope.example.com/v1", "sk-dash",
            PROTOCOLS[0], [ModelRow("deepseek-chat", checked=True, reasoning="high")],
            env_path=app.settings.config_path.parent / ".env",
        )
        save_provider_models(
            raw, pspec, mspecs, default_name=None,
            config_path=app.settings.config_path,
            env_path=app.settings.config_path.parent / ".env",
        )
        return WizardResult(saved=True, provider_name="阿里云百炼", model_names=["deepseek-chat"], selected_model=None)

    app.provider_adder = fake_add_keep
    app.handle_command("/provider add")
    assert "阿里云百炼" in app.settings.providers
    assert "deepseek-chat" in app.settings.models
    assert app.rt.model_name == "m1"  # 保持当前模型
    assert "已添加提供商" in out(app)

    # /provider 列表展示新提供商与未分组提示
    app.handle_command("/provider")
    text = out(app)
    assert "阿里云百炼" in text and "OpenAI 兼容" in text and "未分组模型" in text

    # model_choice_groups 按提供商分组（新提供商在前，旧模型在末尾未分组）
    groups = app.model_choice_groups()
    assert [g.title for g in groups] == ["阿里云百炼", "未分组"]
    assert [item.name for item in groups[0].items] == ["deepseek-chat"]
    assert [item.name for item in groups[1].items] == ["m1", "m2"]

    # 再添加一个提供商并选择立即切换当前模型
    monkeypatch.delenv(provider_env_key("OpenAI官方"), raising=False)
    monkeypatch.setattr(
        "mimir.agent.create_llm",
        lambda mc, **kw: ScriptedChatModel(responder=lambda m, n=mc.name: f"来自 {n}"),
    )

    def fake_add_switch():
        raw = yaml.safe_load(app.settings.config_path.read_text(encoding="utf-8"))
        pspec, mspecs = provider_and_model_specs(
            raw, "OpenAI官方", "https://api.openai.com/v1", "sk-openai",
            PROTOCOLS[1], [ModelRow("gpt-5", checked=True, reasoning="medium")],
            env_path=app.settings.config_path.parent / ".env",
        )
        save_provider_models(
            raw, pspec, mspecs, default_name=None,
            config_path=app.settings.config_path,
            env_path=app.settings.config_path.parent / ".env",
        )
        return WizardResult(saved=True, provider_name="OpenAI官方", model_names=["gpt-5"], selected_model="gpt-5")

    app.provider_adder = fake_add_switch
    app.handle_command("/provider add")
    assert app.rt.model_name == "gpt-5"
    assert app.rt.reasoning_level == "medium"
    assert "已切换当前模型为 gpt-5" in out(app)
    app.handle_command("/config")
    assert "OpenAI官方" in out(app)


def test_think(app):
    app.handle_command("/think high")
    assert app.rt.reasoning_level == "high"
    app.handle_command("/think extreme")
    assert app.rt.reasoning_level == "high"


def test_approve_toggle(app):
    app.handle_command("/approve off")
    assert app.rt.approval.enabled is False
    app.handle_command("/approve on")
    assert app.rt.approval.enabled is True
    app.handle_command("/approve")
    assert "当前为：开启" in out(app)


@pytest.mark.parametrize("arg", ["0", "-1", "abc"])
def test_history_rejects_bad_count(app, arg):
    app.handle_command(f"/history {arg}")
    assert "条数必须是正整数" in out(app)


def test_new_session_changes_thread(app):
    before = app.rt.thread_id
    app.handle_command("/new")
    assert app.rt.thread_id != before


# ---------------- 一轮对话 ----------------
def test_run_turn_prints_answer_and_saves_session(app):
    app.run_turn("你好")
    assert "来自 m1" in out(app)
    assert [s.thread_id for s in app.rt.store.list(10)] == [app.rt.thread_id]


def test_sessions_resume_and_delete(app, monkeypatch):
    app.run_turn("第一个会话")
    first = app.rt.thread_id
    app.handle_command("/new")
    app.run_turn("第二个会话")

    app.handle_command("/sessions")
    assert len(app.listing) == 2
    idx = [s.thread_id for s in app.listing].index(first) + 1
    app.handle_command(f"/resume {idx}")
    assert app.rt.thread_id == first
    assert "第一个会话" in out(app)

    answers(monkeypatch, app, "y")
    app.handle_command(f"/delete {first}")
    assert first not in [s.thread_id for s in app.rt.store.list(10)]
    assert app.rt.thread_id != first  # 删的是当前会话，自动开新会话


@pytest.mark.parametrize("delete_current", [False, True])
def test_delete_cascades_subagents_and_preserves_other_sessions_and_usage(app, monkeypatch, delete_current):
    from langchain_core.messages import AIMessage, HumanMessage

    from mimir.tools._common import sanitize_filename_part

    app.run_turn("待删除的会话")
    parent = app.rt.thread_id
    app.handle_command("/new")
    app.run_turn("保留的会话")
    other = app.rt.thread_id
    threads = {}
    for thread_id in (parent, other):
        children = []
        for agent_id in ("a1b2c3d4", "b1c2d3e4"):
            child = f"sub:{thread_id}:{agent_id}"
            children.append(child)
            app.rt.store.save_subagent_run(thread_id, agent_id, agent_name="explore", description="调研", model="fast")
            config = {"configurable": {"thread_id": child}}
            result = app.rt.graph.invoke({"messages": [HumanMessage("子任务")]}, config)
            app.rt.transcript.sync(child, result["messages"], profile="explore", model_id="fast")
            app.rt.usage.record(thread_id, [AIMessage("子回复", id=child, usage_metadata={
                "input_tokens": 10, "output_tokens": 2, "total_tokens": 12,
            })], profile="explore", model_id="fast")
        threads[thread_id] = [thread_id, *children]
        for tid in threads[thread_id]:
            path = app.settings.tools.shell_output_dir / sanitize_filename_part(tid) / "call.log"
            path.parent.mkdir(parents=True)
            path.write_text("完整工具输出", encoding="utf-8")

    app.handle_command("/sessions")
    assert {session.thread_id for session in app.listing} == {parent, other}
    if delete_current:
        app.handle_command(f"/resume {parent}")
    answers(monkeypatch, app, "n", "y")
    app.handle_command(f"/delete {parent}")
    assert len(app.rt.store.list_subagent_runs(parent)) == 2
    assert all(app.rt.transcript.path(tid).exists() for tid in threads[parent])
    app.handle_command(f"/delete {parent}")
    assert app.rt.store.find(parent) == []
    assert app.rt.store.list_subagent_runs(parent) == []
    assert len(app.rt.store.list_subagent_runs(other)) == 2
    assert not (app.rt.transcript.dir / f"{parent}.subagents").exists()
    for tid in threads[parent]:
        assert app.rt.store.checkpointer.get_tuple({"configurable": {"thread_id": tid}}) is None
        assert not app.rt.transcript.path(tid).exists()
        assert not (app.settings.tools.shell_output_dir / sanitize_filename_part(tid)).exists()
    for tid in threads[other]:
        assert app.rt.store.checkpointer.get_tuple({"configurable": {"thread_id": tid}}) is not None
        assert app.rt.transcript.path(tid).exists()
        assert (app.settings.tools.shell_output_dir / sanitize_filename_part(tid) / "call.log").exists()
    assert app.rt.usage.by_model(thread_id=parent)[0].usage.calls == 2
    assert app.rt.thread_id != parent
    if not delete_current:
        assert app.rt.thread_id == other


def test_delete_session_with_running_background_preserves_records_and_logs(app, monkeypatch):
    app.run_turn("来源会话")
    original_id = app.rt.thread_id
    tools = {t.name: t for t in app.rt.tools}
    command = _py_exec(app.rt.tool_ctx.shell_spec.kind, "import time; time.sleep(60)")
    tools["run_shell"].invoke({"command": command, "run_in_background": True})
    info = app.rt.tool_ctx.background.list_tasks()[0]
    app.handle_command("/new")
    answers(monkeypatch, app, "y")
    app.handle_command(f"/delete {original_id}")
    assert app.rt.store.find(original_id)
    assert info.log_path.exists()
    assert app.rt.transcript.path(original_id).exists()
    assert app.rt.tool_ctx.background.running_count() == 1
    assert "先用 /tasks kill" in out(app)
    tools["kill_shell"].invoke({"task_id": info.task_id})
    app.handle_command(f"/delete {original_id}")
    assert app.rt.store.find(original_id) == []
    assert not info.log_path.exists()
    assert app.rt.tool_ctx.background.list_tasks() == []
    assert tools["shell_output"].invoke({"task_id": info.task_id}).is_error


def test_run_turn_approval_allow(app, models, monkeypatch, workspace):
    models["m1"].script = [tool_call("write_file", {"path": "a.txt", "content": "hi"}), "写好了"]
    answers(monkeypatch, app, "y")
    app.run_turn("写个文件")
    assert (workspace / "a.txt").read_text(encoding="utf-8") == "hi"
    assert "需要确认：write_file" in out(app)
    assert "写好了" in out(app)


def test_run_turn_approval_deny_with_feedback(app, models, monkeypatch, workspace):
    models["m1"].script = [tool_call("write_file", {"path": "a.txt", "content": "hi"}), "好的，不写了"]
    answers(monkeypatch, app, "别写这个文件")
    app.run_turn("写个文件")
    assert not (workspace / "a.txt").exists()
    tool_msg = models["m1"].calls[-1][-1]
    assert "别写这个文件" in str(tool_msg.content)


def test_run_turn_always_allow(app, models, monkeypatch):
    models["m1"].script = [tool_call("write_file", {"path": "a.txt", "content": "1"}), "ok"]
    answers(monkeypatch, app, "a")
    app.run_turn("写")
    assert "write_file" in app.rt.approval.session_allowed


def test_run_turn_model_error_is_reported(app, models):
    models["m1"].script = [RuntimeError("接口挂了")]
    app.run_turn("你好")
    assert "出错：RuntimeError: 接口挂了" in out(app)


def test_line_question_flow_creates_todo_answers_and_displays_completion(app, models, monkeypatch):
    from langchain_core.messages import ToolMessage

    pending = [{"content": "完成逐行问题流程", "status": "in_progress"}]
    completed = [{"content": "完成逐行问题流程", "status": "completed"}]
    models["m1"].script = [
        tool_call("todo_write", {"todos": pending}, "todo-start"),
        tool_call("ask_user", {
            "question": "采用哪种方案？",
            "options": [{"label": "方案甲", "description": "按第一种方式继续"},
                        {"label": "方案乙", "description": "按第二种方式继续"}],
        }, "question"),
        tool_call("calculator", {"expression": "2+2"}, "calculation"),
        tool_call("todo_write", {"todos": completed}, "todo-complete"),
        "任务已完成",
    ]
    app.allow_questions = True
    answers(monkeypatch, app, "2")

    app.run_turn("建立清单并继续")
    question = next(m for m in app.rt.messages() if isinstance(m, ToolMessage) and m.tool_call_id == "question")
    assert json.loads(question.content) == {"selected": ["方案乙"], "text": ""}
    assert "清单已更新" in out(app)
    assert "采用哪种方案？" in out(app)
    assert "按第一种方式继续" in out(app) and "按第二种方式继续" in out(app)

    app.handle_command("/todos")
    assert "完成逐行问题流程" in out(app) and "已完成" in out(app)
    assert "任务已完成" in out(app)


def test_line_question_supports_multi_select_and_other(app, monkeypatch):
    answers(monkeypatch, app, "3,1", "兼容两种方式")
    answer = app._ask_question({
        "question": "可以组合选择吗？",
        "options": [{"label": "方案甲", "description": "甲的说明"},
                    {"label": "方案乙", "description": "乙的说明"}],
        "multi_select": True,
    })
    assert answer == {"selected": ["方案甲"], "text": "兼容两种方式"}
    assert "其他（自己输入）" in out(app)


# ---------------- main() ----------------
def test_main_single_prompt(config_file, workspace, capsys):
    assert main(["-c", str(config_file), "-w", str(workspace), "-p", "你好"]) == 0
    assert "来自 m1" in capsys.readouterr().out


@pytest.mark.parametrize("executable", [None, "/usr/bin/bwrap"])
def test_single_prompt_sandbox_warnings_go_to_stderr(config_file, workspace, monkeypatch, capsys, executable):
    backend = LinuxSandboxBackend()
    backend.executable = executable
    monkeypatch.setattr("mimir.sandbox.status.detect_sandbox_backend", lambda: backend)

    assert main(["-c", str(config_file), "-w", str(workspace), "-p", "你好"]) == 0
    captured = capsys.readouterr()
    assert "来自 m1" in captured.out and "Shell 沙箱" not in captured.out
    if executable is None:
        assert "未检测到 bubblewrap" in captured.err and "已降级" in captured.err
    else:
        assert "Shell 沙箱" not in captured.err


def _configure_question(model):
    model.script = [tool_call("ask_user", {
        "question": "选择一个方案",
        "options": [{"label": "方案甲", "description": "第一种"},
                    {"label": "方案乙", "description": "第二种"}],
    }, "main-question"), "我会根据回答继续"]


def _fake_stdin(monkeypatch, isatty):
    class InputStream:
        def isatty(self):
            return isatty

    monkeypatch.setattr(cli_mod.sys, "stdin", InputStream())


def _question_result(model):
    from langchain_core.messages import ToolMessage

    return next(m for call in model.calls for m in call
                if isinstance(m, ToolMessage) and m.name == "ask_user")


def test_single_prompt_never_waits_for_questions_with_tty(config_file, workspace, models, monkeypatch, capsys):
    _configure_question(models["m1"])
    _fake_stdin(monkeypatch, True)
    monkeypatch.setattr(AgentCLI, "_ask_question", lambda self, value: pytest.fail("-p must not wait"))

    assert main(["-c", str(config_file), "-w", str(workspace), "-p", "选择方案"]) == 0
    assert _question_result(models["m1"]).content == (
        "当前无法询问用户，请根据已有信息自行做出合理选择，并在回答中说明你的假设"
    )
    assert "我会根据回答继续" in capsys.readouterr().out


def test_pipe_mode_does_not_wait_for_questions(config_file, workspace, models, monkeypatch, capsys):
    _configure_question(models["m1"])
    _fake_stdin(monkeypatch, False)
    monkeypatch.setattr(AgentCLI, "_ask_question", lambda self, value: pytest.fail("pipe input must not wait"))
    inputs = iter(["选择方案"])

    def input_line(self, prompt=""):
        try:
            return next(inputs)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr(Console, "input", input_line)
    assert main(["-c", str(config_file), "-w", str(workspace)]) == 0
    assert _question_result(models["m1"]).content == (
        "当前无法询问用户，请根据已有信息自行做出合理选择，并在回答中说明你的假设"
    )
    assert "我会根据回答继续" in capsys.readouterr().out


def test_interactive_line_mode_accepts_question_answer(config_file, workspace, models, monkeypatch, capsys):
    _configure_question(models["m1"])
    _fake_stdin(monkeypatch, True)
    inputs = iter(["准备开始", "2"])

    def input_line(self, prompt=""):
        try:
            return next(inputs)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr(Console, "input", input_line)
    assert main(["-c", str(config_file), "-w", str(workspace)]) == 0
    assert json.loads(_question_result(models["m1"]).content) == {"selected": ["方案乙"], "text": ""}
    printed = capsys.readouterr().out
    assert "选择一个方案" in printed and "第二种" in printed


@pytest.mark.parametrize("last_reply", ["已启动", RuntimeError("模型失败")])
def test_single_prompt_cleans_background_on_completion_or_error(
    config_file, workspace, models, monkeypatch, last_reply,
):
    runtimes = []

    def create_runtime(*args, **kwargs):
        runtime = AgentRuntime(*args, **kwargs)
        runtimes.append(runtime)
        command = _py_exec(runtime.tool_ctx.shell_spec.kind, "import time; time.sleep(60)")
        models["m1"].script = [tool_call("run_shell", {"command": command, "run_in_background": True}), last_reply]
        return runtime

    monkeypatch.setattr(cli_mod, "AgentRuntime", create_runtime)
    main(["-c", str(config_file), "-w", str(workspace), "-p", "启动后台任务"])
    manager = runtimes[0].tool_ctx.background
    assert manager.running_count() == 0
    assert _wait_pid_dead(manager.list_tasks()[0].pid)


def test_main_model_option(config_file, workspace, capsys):
    assert main(["-c", str(config_file), "-w", str(workspace), "-m", "m2", "-p", "你好"]) == 0
    assert "来自 m2" in capsys.readouterr().out


def test_main_config_error(tmp_path, capsys):
    cfg = tmp_path / "bad.yaml"
    cfg.write_text("models:\n  m1: {provider: openai, model: x}\nagent: {default_model: m1}\n", encoding="utf-8")
    assert main(["-c", str(cfg), "-w", str(tmp_path), "-p", "hi"]) == 1
    assert "配置错误" in capsys.readouterr().out


def test_main_falls_back_to_available_model(tmp_path, workspace, models, monkeypatch, capsys):
    def fake_create_llm(mc, **kw):  # 和真实的 create_llm 一样：配置不完整时报 ConfigError
        if not mc.available:
            raise ConfigError(f"模型 '{mc.name}' 配置不完整")
        return models[mc.name]

    monkeypatch.setattr("mimir.agent.create_llm", fake_create_llm)
    monkeypatch.setattr(AgentCLI, "_make_prompt_session", lambda self: None)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(CONFIG.replace("m1: {provider: openai, model: model-one, api_key: x}",
                                  "m1: {provider: openai, model: model-one}"), encoding="utf-8")
    assert main(["-c", str(cfg), "-w", str(workspace), "-p", "你好"]) == 0
    printed = capsys.readouterr().out
    assert "已改用模型 m2" in printed and "来自 m2" in printed


# ---------------- 冒烟测试：真实入口 ----------------
@pytest.mark.parametrize("flag", ["--help", "--version"])
def test_module_entrypoint(flag):
    proc = subprocess.run([sys.executable, "-m", "mimir", flag], cwd=ROOT, capture_output=True, timeout=60)
    assert proc.returncode == 0, proc.stderr.decode(errors="replace")
    assert b"mimir" in proc.stdout.lower()


def test_cli_module_imports():
    assert callable(cli_mod.main)


# ---------------- 阶段 1：FileTracker 随会话切换清空、审批预览 ----------------
def _read_into_tracker(app, workspace):
    (workspace / "a.txt").write_text("v1\n", encoding="utf-8")
    read = next(t for t in app.rt.tools if t.name == "read_file")
    read.invoke({"path": "a.txt"})
    assert app.rt.tool_ctx.files.is_tracked((workspace / "a.txt").resolve())


def test_new_session_clears_file_tracker(app, workspace):
    _read_into_tracker(app, workspace)
    app.handle_command("/new")
    assert not app.rt.tool_ctx.files.is_tracked((workspace / "a.txt").resolve())


def test_resume_clears_file_tracker(app, workspace):
    app.run_turn("第一个会话")
    first = app.rt.thread_id
    app.handle_command("/new")
    _read_into_tracker(app, workspace)
    app.handle_command(f"/resume {first}")
    assert app.rt.thread_id == first
    assert not app.rt.tool_ctx.files.is_tracked((workspace / "a.txt").resolve())


def test_model_switch_keeps_file_tracker(app, workspace):
    """/model 切换不清空登记（需求文档第 3.4 节）。"""
    _read_into_tracker(app, workspace)
    app.handle_command("/model m2")
    assert app.rt.tool_ctx.files.is_tracked((workspace / "a.txt").resolve())


def test_continue_flag_resumes_via_resume_session(config_file, workspace, monkeypatch, capsys):
    """--continue 必须走 AgentRuntime.resume_session，而不是直接给 thread_id 赋值。"""
    assert main(["-c", str(config_file), "-w", str(workspace), "-p", "第一轮"]) == 0
    seen = []
    real = AgentRuntime.resume_session
    monkeypatch.setattr(AgentRuntime, "resume_session", lambda self, tid: (seen.append(tid), real(self, tid)))
    assert main(["-c", str(config_file), "-w", str(workspace), "--continue", "-p", "第二轮"]) == 0
    assert len(seen) == 1


def _render(app, renderable) -> str:
    app.console.print(renderable)
    return out(app)


def test_approval_panel_shows_edit_diff(app, workspace):
    (workspace / "e.py").write_text("x = 1\ny = 2\n", encoding="utf-8")
    next(t for t in app.rt.tools if t.name == "read_file").invoke({"path": "e.py"})
    text = _render(app, app.approval_panel(
        {"tool": "edit_file", "args": {"path": "e.py", "old_text": "y = 2", "new_text": "y = 3"}}))
    assert "edit_file：e.py" in text
    assert "-y = 2" in text and "+y = 3" in text and "@@" in text


def test_approval_panel_shows_expected_failure(app, workspace):
    """预览算出来会失败时，审批框提示“预计会失败”，用户仍可放行。"""
    (workspace / "e.py").write_text("x = 1\n", encoding="utf-8")
    text = _render(app, app.approval_panel(
        {"tool": "edit_file", "args": {"path": "e.py", "old_text": "x = 1", "new_text": "x = 2"}}))
    assert "预计会失败" in text and "请先用 read_file 读取" in text


def test_approval_panel_preview_exception_is_reported(app, monkeypatch):
    t = next(t for t in app.rt.tools if t.name == "write_file")

    def broken(args):
        raise RuntimeError("预览坏了")

    monkeypatch.setitem(t.metadata, "preview", broken)
    text = _render(app, app.approval_panel({"tool": "write_file", "args": {"path": "a.txt", "content": "x"}}))
    assert "预览生成失败：RuntimeError: 预览坏了" in text


def test_approval_panel_new_file_content_not_colored_as_diff(app):
    """新建文件时展示的是原始内容，以 - 开头的行（YAML 列表）不能按 diff 着色。"""
    panel = app.approval_panel({"tool": "write_file", "args": {"path": "n.yaml", "content": "- a\n- b\n"}})
    group = panel.renderable
    body = group.renderables[1]
    assert "新建 n.yaml（2 行）" in body.plain and "- a" in body.plain
    assert all(span.style != "red" for span in body.spans)


def test_approval_panel_run_shell_unchanged(app):
    text = _render(app, app.approval_panel({"tool": "run_shell", "args": {"command": "echo hi"}}))
    assert "命令：" in text and "echo hi" in text


@pytest.mark.parametrize("description", ["跑单元测试", "检查 [bold] 标记"])
def test_subagent_approval_panel_displays_source_as_literal_text(app, description):
    app.console.width = 160
    text = _render(app, app.approval_panel({
        "tool": "run_shell", "args": {"command": "python -m pytest", "description": "执行测试"},
        "subagent": {"agent": "general", "agent_id": "a1b2c3d4", "description": description},
    }))
    assert f"[子智能体: general · {description}]" in text
    assert "run_shell" in text and "python -m pytest" in text


@pytest.mark.parametrize("kind,required,warning", [
    ("path", False, True), ("query", False, True), ("short", True, False),
])
def test_web_approval_panel_displays_full_url_and_rule_reason(app, kind, required, warning):
    url = "https://example.com/" + ({"path": "x" * 2100, "query": "?" + "q" * 501, "short": "doc"}[kind])
    if required:
        app.rt.approval.required.add("web_fetch")
    app.console.width = 32
    text = _render(app, app.approval_panel({"tool": "web_fetch", "args": {"url": url}}))
    assert url in "".join(ch for ch in text if ch not in " \n│")
    details = app._format_args("web_fetch", {"url": url}).renderables
    assert details[1].plain == url
    assert ("可能在向外发送数据" in "".join(item.plain for item in details)) is warning
    if warning:
        assert f"URL 过长（{len(url)} 字符）" in details[2].plain
        assert f"查询参数过长（{501 if kind == 'query' else 0} 字符）" in details[2].plain
