"""Shell 工具（run_shell）与落盘清理测试。

每个执行真实子进程的测试都显式指定 shell 或按 shell 类型参数化，不依赖系统默认值。
"""
from __future__ import annotations

import dataclasses
import os
import re
import shutil
import sys
import time
from pathlib import Path

import pytest

from mimir.tools import build_tools
from mimir.tools._common import ToolResult, current_tool_call_id
from mimir.tools.context import ToolContext
from mimir.tools.shell import (
    ProcessResult,
    build_shell_tools,
    cleanup_expired_tool_outputs,
    delete_session_tool_outputs,
    detect_shell,
    find_blocked_pattern,
)


def _find_git_bash() -> str | None:
    if os.name != "nt":
        return None
    spec, _ = detect_shell("auto")
    return spec.executable if spec.is_git_bash else None


def _available_posix_or_git_bash() -> str | None:
    if os.name == "nt":
        return _find_git_bash()
    return shutil.which("bash") or "/bin/sh"


def _available_pwsh() -> str | None:
    return shutil.which("pwsh") or shutil.which("powershell")


def _default_test_shell() -> str:
    """本机用于通用测试的显式 shell（优先 Git Bash / bash，其次 PowerShell / sh / cmd）。"""
    return _available_posix_or_git_bash() or _available_pwsh() or (shutil.which("cmd.exe") or "/bin/sh")


def _py_exec(kind: str, script: str) -> str:
    """按 shell 类型拼出调用当前 Python 解释器执行 script 的命令（script 不含双引号）。"""
    assert '"' not in script
    exe = Path(sys.executable).as_posix() if kind in ("bash", "sh") else sys.executable
    if kind == "pwsh":
        return f'& "{exe}" -c "{script}"'
    return f'"{exe}" -c "{script}"'


def _shell_tool(cfg, *, ctx: ToolContext | None = None, executable: str | None = None, **overrides):
    exe = executable if executable is not None else _default_test_shell()
    c = dataclasses.replace(cfg, shell_executable=exe, **overrides)
    ctx = ctx if ctx is not None else ToolContext(session_id="sess-test")
    tool = build_shell_tools(c, ctx)[0]
    return tool, ctx


@pytest.fixture
def fake_run_process(monkeypatch):
    """替换 run_process，只记录调用参数、不真正起进程（用于黑名单测试）。"""
    seen = []

    def fake(argv, *, cwd, env, timeout, cancel_event=None, on_output=None, **kwargs):
        seen.append({"argv": argv, "cwd": cwd, "env": env, "timeout": timeout})
        return ProcessResult(returncode=0, stdout="", stderr="", elapsed=0.01)

    monkeypatch.setattr("mimir.tools.shell.run_process", fake)
    return seen


# ---------- 基础功能 ----------

def test_background_manager_created_with_configured_limit(tools_config):
    _, ctx = _shell_tool(tools_config, shell_max_background=2)
    assert ctx.background is not None
    assert ctx.background.max_background == 2


def test_echo_exit_code_stderr_and_metadata(tools_config):
    run, ctx = _shell_tool(tools_config)
    kind = ctx.shell_spec.kind
    assert run.metadata["read_only"] is False
    assert run.metadata["approval_default"] is True

    out = run.invoke({"command": _py_exec(kind, "print('hello')"), "description": "打印问候"})
    assert re.match(r"^退出码：0 · 耗时 \d+\.\d+s\n", out)
    assert "[stdout]\nhello" in out
    assert "当前目录" not in out.splitlines()[0]

    out_exit = run.invoke({"command": _py_exec(kind, "import sys; sys.exit(3)")})
    assert out_exit.startswith("退出码：3 · 耗时 ")
    assert "（无输出）" in out_exit

    out_err = run.invoke({"command": _py_exec(kind, "import sys; print('oops', file=sys.stderr)")})
    assert "[stderr]\noops" in out_err


def test_runs_in_workspace(tools_config, workspace):
    (workspace / "marker.txt").write_text("x", encoding="utf-8")
    run, ctx = _shell_tool(tools_config)
    out = run.invoke({"command": _py_exec(ctx.shell_spec.kind, "import os; print(os.listdir())")})
    assert "marker.txt" in out


def test_timeout_includes_partial_output(tools_config):
    run, ctx = _shell_tool(tools_config)
    code = "import time; print('before-timeout', flush=True); time.sleep(5)"
    out = run.invoke({"command": _py_exec(ctx.shell_spec.kind, code), "timeout": 1})
    assert isinstance(out, ToolResult) and out.is_error
    assert "超时" in out.text and "进程树" in out.text
    assert "before-timeout" in out.text


def test_disabled(tools_config):
    assert build_shell_tools(dataclasses.replace(tools_config, shell_enabled=False)) == []


# ---------- 环境变量过滤 ----------

def test_env_filtering_and_passthrough(tools_config, monkeypatch):
    monkeypatch.setenv("TEST_SECRET_API_KEY", "secret-val")
    monkeypatch.setenv("TEST_ALLOW_TOKEN", "allowed-val")
    monkeypatch.setenv("TEST_BLOCK_TOKEN", "blocked-val")
    monkeypatch.setenv("MIMIR_INTERNAL_X", "internal-val")

    run, ctx = _shell_tool(tools_config, shell_env_passthrough=["TEST_ALLOW_TOKEN"])
    code = (
        "import os; "
        "keys = ['TEST_SECRET_API_KEY', 'TEST_ALLOW_TOKEN', 'TEST_BLOCK_TOKEN', "
        "'MIMIR_INTERNAL_X', 'GIT_TERMINAL_PROMPT']; "
        "print({k: os.environ.get(k) for k in keys})"
    )
    out = run.invoke({"command": _py_exec(ctx.shell_spec.kind, code)})
    assert "secret-val" not in out
    assert "blocked-val" not in out
    assert "internal-val" not in out
    assert "'TEST_ALLOW_TOKEN': 'allowed-val'" in out
    assert "'GIT_TERMINAL_PROMPT': '0'" in out


# ---------- ANSI 剥离、首尾截断、落盘与回读 ----------

def test_ansi_stripped_and_spill_readable_by_read_file_and_grep(tools_config, tmp_path, monkeypatch):
    out_dir = tmp_path / "tool-output"
    exe = _default_test_shell()
    cfg = dataclasses.replace(
        tools_config,
        shell_executable=exe,
        shell_output_dir=out_dir,
        max_output_chars=400,
    )
    ctx = ToolContext(session_id="sess-42")
    tools = {t.name: t for t in build_tools(cfg, ctx)}

    live_chunks: list[str] = []
    monkeypatch.setattr("mimir.graph._stream_writer", lambda: live_chunks.append)

    kind = ctx.shell_spec.kind
    code = (
        "print('\\x1b[32mHEAD_MARKER\\x1b[0m'); "
        "print('\\n'.join(f'mid-{i:04d}-NEEDLE_MID' if i == 50 else f'mid-{i:04d}' for i in range(120))); "
        "print('\\x1b[31mTAIL_MARKER\\x1b[0m')"
    )
    tok = current_tool_call_id.set("call-99")
    try:
        out = tools["run_shell"].invoke({"command": _py_exec(kind, code)})
    finally:
        current_tool_call_id.reset(tok)

    # 返回给模型的结果：总长守住上限、剥离 ANSI、保留首尾与落盘路径
    assert len(out) <= 400
    assert "\x1b[" not in out
    assert "HEAD_MARKER" in out and "TAIL_MARKER" in out
    assert "完整输出已保存到" in out

    # 实时流事件保留原始 ANSI
    live_text = "".join(ev["text"] for ev in live_chunks if ev.get("type") == "tool_output")
    assert "\x1b[32mHEAD_MARKER\x1b[0m" in live_text

    # 落盘文件存在、无 ANSI，且 read_file / grep 可回读（写工具拒绝）
    spill = out_dir / "sess-42" / "call-99.log"
    assert spill.is_file()
    assert spill.as_posix() in out
    spilled_text = spill.read_text(encoding="utf-8")
    assert "\x1b[" not in spilled_text and "mid-0050-NEEDLE_MID" in spilled_text

    read_res = tools["read_file"].invoke({"path": spill.as_posix(), "start_line": 50, "max_lines": 10})
    assert "mid-0050-NEEDLE_MID" in read_res
    grep_res = tools["grep"].invoke({"pattern": "NEEDLE_MID", "path": spill.as_posix(), "output_mode": "content"})
    assert "mid-0050-NEEDLE_MID" in grep_res


# ---------- 工作目录保持（真实 bash / Git Bash 与 PowerShell） ----------

def _cwd_shell_params():
    params = []
    bash_exe = _available_posix_or_git_bash()
    if bash_exe:
        params.append(pytest.param(bash_exe, id="git-bash" if os.name == "nt" else "posix-bash"))
    pwsh_exe = _available_pwsh()
    if pwsh_exe:
        params.append(pytest.param(pwsh_exe, id="powershell"))
    return params


@pytest.mark.parametrize("exe", _cwd_shell_params())
def test_cwd_persistence_full_lifecycle(tools_config, workspace, tmp_path, exe):
    """cd 跨调用保持、中文与空格路径、exit 1 保持目录、越界/删目录重置、超时不变、/new 重置、文件工具不受影响。"""
    sub = workspace / "前端 目录" / "sub dir"
    sub.mkdir(parents=True)
    (workspace / "root_only.txt").write_text("at-root\n", encoding="utf-8")
    outside = tmp_path / "outside_dir"
    outside.mkdir()

    cfg = dataclasses.replace(tools_config, shell_executable=exe)
    ctx = ToolContext(session_id="sess-cwd")
    tools = {t.name: t for t in build_tools(cfg, ctx)}
    run = tools["run_shell"]
    kind = ctx.shell_spec.kind

    # 1. cd 到含中文和空格的子目录，下一次调用仍在其中，且首行注明当前目录
    cd_cmd = 'cd "前端 目录/sub dir"'
    out1 = run.invoke({"command": cd_cmd})
    assert "退出码：0" in out1 and "当前目录：前端 目录/sub dir" in out1.splitlines()[0]
    assert ctx.shell.relative_cwd == "前端 目录/sub dir"

    # 文件工具的相对路径始终相对工作区根目录，不受 Shell 当前目录影响
    assert "at-root" in tools["read_file"].invoke({"path": "root_only.txt"})

    # 2. 命令中 cd 后 exit 1：目录仍被记下且退出码保持 1
    out2 = run.invoke({"command": "cd .. && exit 1" if kind in ("bash", "sh") else "cd ..; exit 1"})
    assert out2.startswith("退出码：1 · 耗时 ")
    assert "当前目录：前端 目录" in out2.splitlines()[0]
    assert ctx.shell.relative_cwd == "前端 目录"

    # 3. 超时后工作目录保持不变
    out_to = run.invoke({
        "command": _py_exec(kind, "import time; time.sleep(5)"),
        "timeout": 1,
    })
    assert isinstance(out_to, ToolResult) and out_to.is_error
    assert ctx.shell.relative_cwd == "前端 目录"

    # 4. cd 离开工作区：重置回根目录并给出提示
    outside_arg = outside.as_posix() if kind in ("bash", "sh") else str(outside)
    out_esc = run.invoke({"command": f'cd "{outside_arg}"'})
    assert "不在工作区内" in out_esc and "已重置" in out_esc
    assert ctx.shell.is_at_root is True

    # 5. 进入子目录后，/new (reset_session) 重置回根目录
    run.invoke({"command": cd_cmd})
    assert ctx.shell.relative_cwd == "前端 目录/sub dir"
    ctx.reset_session()
    assert ctx.shell.is_at_root is True

    # 6. 当前目录被外部删除后，下一次调用自动重置回根目录并提示
    victim = workspace / "to_delete"
    victim.mkdir()
    run.invoke({"command": 'cd "to_delete"'})
    assert ctx.shell.relative_cwd == "to_delete"
    victim.rmdir()
    out_del = run.invoke({"command": _py_exec(kind, "print('recovered')")})
    assert "recovered" in out_del and "已重置" in out_del
    assert ctx.shell.is_at_root is True


@pytest.mark.skipif(os.name != "nt" or shutil.which("cmd.exe") is None, reason="仅 Windows cmd.exe 测试")
def test_cmd_does_not_persist_cwd(tools_config, workspace):
    (workspace / "sub").mkdir()
    run, ctx = _shell_tool(tools_config, executable="cmd.exe")
    assert ctx.shell_spec.kind == "cmd"
    assert "不保留 cd" in run.description

    out1 = run.invoke({"command": "cd sub"})
    assert out1.startswith("退出码：0")
    assert ctx.shell.is_at_root is True
    assert "当前目录" not in out1.splitlines()[0]


def test_git_bash_description_mentions_path_syntax(tools_config):
    gb = _find_git_bash()
    if not gb:
        pytest.skip("当前环境无 Git Bash")
    run, ctx = _shell_tool(tools_config, executable=gb)
    assert ctx.shell_spec.is_git_bash is True
    assert "Git Bash" in run.description and "/d/..." in run.description


# ---------- 黑名单拦截 ----------

@pytest.mark.parametrize("command", ["rm -rf /", "RM -RF /", "sudo rm -rf / --no-preserve-root"])
def test_blocked_patterns(tools_config, fake_run_process, command):
    run, _ = _shell_tool(tools_config, blocked_patterns=["rm -rf /"])
    out = run.invoke({"command": command})
    assert isinstance(out, ToolResult) and out.is_error and "已拒绝" in out.text
    assert fake_run_process == []


@pytest.mark.parametrize(
    "command",
    [
        "rm  -rf /",          # 多一个空格
        "rm\t-rf /",          # 制表符
        "rm -rf  /",
        "r'm' -rf /",         # sh 引号拆开关键字
        'r"m" -rf /',
        "\\rm -rf /",         # sh 反斜杠
        "r^m -rf /",          # cmd 转义符
        "echo ok &&\n rm -rf /",
    ],
)
def test_blocked_patterns_obfuscation(tools_config, fake_run_process, command):
    run, _ = _shell_tool(tools_config, blocked_patterns=["rm -rf /"])
    out = run.invoke({"command": command})
    assert isinstance(out, ToolResult) and out.is_error and "已拒绝" in out.text
    assert fake_run_process == []


@pytest.mark.parametrize(
    "command, pattern",
    [
        (":(){ :|:& };:", ":(){"),
        (": ( ) { : | : & } ; :", ":(){"),   # 带空格的 fork bomb
        ("FORMAT  C:", "format c:"),
        ("mkfs.ext4 /dev/sda1", "mkfs"),
    ],
)
def test_default_patterns(command, pattern):
    assert find_blocked_pattern(command, ["rm -rf /", "format c:", "mkfs", ":(){"]) == pattern


@pytest.mark.parametrize("command", ["rm -rf ./build", "echo hello world", "git status"])
def test_normal_commands_not_blocked(tools_config, fake_run_process, command):
    run, _ = _shell_tool(tools_config, blocked_patterns=["rm -rf /", "format c:", "mkfs", ":(){"])
    assert "已拒绝" not in run.invoke({"command": command})
    assert len(fake_run_process) == 1


def test_empty_pattern_ignored():
    assert find_blocked_pattern("echo hi", ["", "   "]) is None


# ---------- 落盘清理 ----------

def test_cleanup_expired_and_delete_session_outputs(tmp_path):
    out_dir = tmp_path / "tool-output"
    old_sess = out_dir / "old-session"
    new_sess = out_dir / "new-session"
    old_sess.mkdir(parents=True)
    new_sess.mkdir(parents=True)

    old_file = old_sess / "c1.log"
    old_file.write_text("old", encoding="utf-8")
    ten_days_ago = time.time() - 10 * 86400
    os.utime(old_file, (ten_days_ago, ten_days_ago))

    fresh_file = new_sess / "c2.log"
    fresh_file.write_text("fresh", encoding="utf-8")

    removed = cleanup_expired_tool_outputs(out_dir, max_age_days=7)
    assert removed == 1
    assert not old_file.exists()
    assert not old_sess.exists()  # 变空的会话目录被顺带删掉
    assert fresh_file.is_file()

    delete_session_tool_outputs(out_dir, "new-session")
    assert not new_sess.exists()
    assert out_dir.is_dir()  # 根目录保留
