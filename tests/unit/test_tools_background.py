"""后台 Shell 工具：启动、读输出、停止以及文件工具回读日志。"""
from __future__ import annotations

import dataclasses
import time

import pytest

from mimir.tools import build_tools
from mimir.tools._common import ToolResult
from mimir.tools.context import ToolContext
from tests.unit.test_tools_shell import _cwd_shell_params, _default_test_shell, _py_exec


@pytest.fixture
def make_tools(tools_config, tmp_path):
    contexts = []

    def create(**overrides):
        args = dict(shell_executable=_default_test_shell(), shell_output_dir=tmp_path / "tool-output")
        args.update(overrides)
        cfg = dataclasses.replace(tools_config, **args)
        ctx = ToolContext(session_id="session-bg")
        contexts.append(ctx)
        return {t.name: t for t in build_tools(cfg, ctx)}, ctx

    yield create
    for ctx in contexts:
        if ctx.background is not None:
            ctx.background.close()


def wait_finished(ctx, task_id, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        info = next(t for t in ctx.background.list_tasks() if t.task_id == task_id)
        if not info.running:
            return info
        time.sleep(0.02)
    raise AssertionError(f"后台任务 {task_id} 未按时退出")


def test_background_tool_schema_metadata_and_disabled(make_tools):
    tools, _ = make_tools()
    assert tools["run_shell"].args["run_in_background"]["default"] is False
    assert tools["run_shell"].metadata["approval_default"] is True
    assert tools["shell_output"].metadata["read_only"] is True
    assert tools["shell_output"].metadata["approval_default"] is False
    assert tools["kill_shell"].metadata["read_only"] is False
    assert tools["kill_shell"].metadata["approval_default"] is False
    disabled, _ = make_tools(disabled=["shell_output"])
    assert "shell_output" not in disabled and "kill_shell" in disabled
    no_shell, _ = make_tools(shell_enabled=False)
    assert not {"run_shell", "shell_output", "kill_shell"} & no_shell.keys()


def test_background_ignores_foreground_timeout_and_survives_cancel(make_tools):
    tools, ctx = make_tools()
    command = _py_exec(ctx.shell_spec.kind, "import time; print('ready', flush=True); time.sleep(60)")
    started = time.monotonic()
    result = tools["run_shell"].invoke({"command": command, "run_in_background": True, "timeout": 1})
    assert time.monotonic() - started < 2
    assert "任务 ID：bg-1" in result
    time.sleep(1.1)
    ctx.cancel_event.set()
    assert ctx.background.running_count() == 1
    rejected = tools["run_shell"].invoke({"command": command, "run_in_background": True})
    assert rejected.is_error and "未启动后台任务" in rejected.text
    assert len(ctx.background.list_tasks()) == 1
    stopped = tools["kill_shell"].invoke({"task_id": "bg-1"})
    assert isinstance(stopped, ToolResult) and not stopped.is_error
    assert "已结束" in stopped.text
    assert ctx.background.running_count() == 0


def test_shell_output_filter_errors_and_exit_status(make_tools):
    tools, ctx = make_tools()
    command = _py_exec(ctx.shell_spec.kind, "import sys; print('INFO start'); print('ERROR broken'); sys.exit(7)")
    tools["run_shell"].invoke({"command": command, "run_in_background": True})
    wait_finished(ctx, "bg-1")
    invalid = tools["shell_output"].invoke({"task_id": "bg-1", "filter": "["})
    assert invalid.is_error and "正则语法错误" in invalid.text
    filtered = tools["shell_output"].invoke({"task_id": "bg-1", "filter": "ERROR"})
    assert filtered.is_error and "退出码：7" in filtered.text
    assert "ERROR broken" in filtered.text and "INFO start" not in filtered.text
    again = tools["shell_output"].invoke({"task_id": "bg-1"})
    assert "暂无新增输出" in again.text
    assert "退出码：7" in tools["kill_shell"].invoke({"task_id": "bg-1"}).text


def test_long_output_preserves_log_and_can_be_read_by_file_tools(make_tools):
    tools, ctx = make_tools(max_output_chars=600)
    script = (
        "print('HEAD_MARKER'); "
        "print('\\n'.join(f'line-{i:04d}-NEEDLE_MIDDLE' for i in range(100))); "
        "print('TAIL_MARKER')"
    )
    tools["run_shell"].invoke({"command": _py_exec(ctx.shell_spec.kind, script), "run_in_background": True})
    info = wait_finished(ctx, "bg-1")
    original = info.log_path.read_text(encoding="utf-8")
    result = tools["shell_output"].invoke({"task_id": "bg-1"})
    assert not result.is_error and len(result.text) <= 600
    assert info.log_path.as_posix() in result.text and "TAIL_MARKER" in result.text
    assert info.log_path.read_text(encoding="utf-8") == original
    read = tools["read_file"].invoke({"path": info.log_path.as_posix(), "start_line": 50, "max_lines": 3})
    assert "NEEDLE_MIDDLE" in read
    found = tools["grep"].invoke({"pattern": "line-0050", "path": info.log_path.as_posix(), "output_mode": "content"})
    assert "line-0050-NEEDLE_MIDDLE" in found


@pytest.mark.parametrize("executable", _cwd_shell_params())
def test_background_uses_start_directory_without_changing_foreground(make_tools, workspace, executable):
    tools, ctx = make_tools(shell_executable=executable)
    sub = workspace / "前台 目录"
    nested = sub / "后台 子目录"
    nested.mkdir(parents=True)
    tools["run_shell"].invoke({"command": 'cd "前台 目录"'})
    separator = " && " if ctx.shell_spec.kind in ("bash", "sh", "cmd") else "; "
    command = 'cd "后台 子目录"' + separator + _py_exec(ctx.shell_spec.kind, "import os; print(os.getcwd())")
    tools["run_shell"].invoke({"command": command, "run_in_background": True})
    info = wait_finished(ctx, "bg-1")
    assert info.cwd == sub
    assert "后台 子目录" in tools["shell_output"].invoke({"task_id": "bg-1"}).text
    assert ctx.shell.relative_cwd == "前台 目录"


def test_background_errors_and_missing_output_directory(make_tools, monkeypatch):
    tools, ctx = make_tools(blocked_patterns=["rm -rf /"])

    def unexpected_spawn(*args, **kwargs):
        raise AssertionError("不应启动进程")

    monkeypatch.setattr("mimir.tools.shell._spawn_process", unexpected_spawn)
    blocked = tools["run_shell"].invoke({"command": "rm -rf /", "run_in_background": True})
    assert blocked.is_error and "已拒绝" in blocked.text
    assert ctx.background.list_tasks() == []
    for name in ("shell_output", "kill_shell"):
        error = tools[name].invoke({"task_id": "bg-99"})
        assert error.is_error and "找不到后台任务" in error.text
    no_logs, _ = make_tools(shell_output_dir=None)
    error = no_logs["run_shell"].invoke({"command": "echo test", "run_in_background": True})
    assert error.is_error and "tools.shell.output_dir" in error.text


def test_subagent_cannot_start_background_process(make_tools, monkeypatch):
    tools, ctx = make_tools()
    assert ctx.is_subagent is False
    ctx.is_subagent = True

    def unexpected_start(*args, **kwargs):
        pytest.fail("子智能体后台命令应在启动进程前被拒绝")

    monkeypatch.setattr(ctx.background, "start", unexpected_start)
    monkeypatch.setattr("mimir.tools.shell._spawn_process", unexpected_start)
    result = tools["run_shell"].invoke({"command": "echo background", "run_in_background": True})
    assert isinstance(result, ToolResult) and result.is_error
    assert result.text == (
        "错误：子智能体不支持后台运行命令（run_in_background=true），请改为前台执行或交由主智能体启动。"
    )
    assert ctx.background.list_tasks() == []


def test_subagent_can_run_foreground_command(make_tools):
    tools, ctx = make_tools()
    ctx.is_subagent = True
    result = tools["run_shell"].invoke({"command": _py_exec(ctx.shell_spec.kind, "print('SUBAGENT_FOREGROUND')")})
    assert "退出码：0" in result and "SUBAGENT_FOREGROUND" in result
    assert ctx.background.list_tasks() == []
