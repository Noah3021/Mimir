"""CLI 的纯函数、输出渲染和命令行参数。用写入 StringIO 的 Console 断言输出。"""
from __future__ import annotations

import io

import pytest
from rich.console import Console
from rich.text import Text

from pathlib import Path

from langchain_core.messages import ToolMessage
from rich.markdown import Markdown

from mimir.cli import (
    StreamPrinter,
    _Tail,
    bullet,
    clip_lines,
    parse_args,
    short,
    short_path,
    tool_call_text,
    tool_result_text,
)
from mimir.subagents import subagent_result_text
from mimir.turn import SubagentProgress


def make_console(**kw) -> Console:
    kw.setdefault("width", 100)
    return Console(file=io.StringIO(), force_terminal=False, color_system=None, **kw)


def output(console: Console) -> str:
    return console.file.getvalue()


# ---------------- short / clip_lines ----------------
def test_short_collapses_whitespace():
    assert short("a\n  b\tc") == "a b c"


def test_short_truncates():
    assert short("x" * 200, limit=10) == "x" * 10 + "…"


def test_short_serializes_non_str():
    assert short({"路径": "a.txt", "n": 1}) == '{"路径": "a.txt", "n": 1}'


def test_clip_lines_keeps_short_text():
    assert clip_lines("a\nb", 5) == "a\nb"


def test_clip_lines_truncates():
    out = clip_lines("\n".join(str(i) for i in range(100)), 3)
    assert out.splitlines()[:3] == ["0", "1", "2"]
    assert "共 100 行，仅显示前 3 行" in out


# ---------------- short_path ----------------
def test_short_path_under_home():
    assert short_path(Path.home() / "Desktop" / "test") == str(Path("~") / "Desktop" / "test")
    assert short_path(Path.home()) == "~"


def test_short_path_outside_home_unchanged(tmp_path, monkeypatch):
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    assert short_path(tmp_path / "other") == str(tmp_path / "other")


# ---------------- 工具调用展示 ----------------
def test_tool_call_text_shows_key_argument_only():
    t = tool_call_text({"name": "run_shell", "args": {"command": "git status", "timeout": 30}})
    assert t.plain == "● run_shell(git status)"
    assert tool_call_text({"name": "read_file", "args": {"path": "a.txt", "start": 1}}).plain == "● read_file(a.txt)"


def test_tool_call_text_shows_shell_description():
    t = tool_call_text({"name": "run_shell", "args": {"command": "pytest -q", "description": "运行单元测试"}})
    assert t.plain == "● run_shell(pytest -q)  运行单元测试"
    assert "dim" in str(t.spans[-1].style)


@pytest.mark.parametrize("resume", [None, "a1b2c3d4"])
def test_subagent_call_shows_role_description_and_resume_without_prompt(resume):
    args = {"agent": "explore", "description": "梳理鉴权流程", "prompt": "只发给子智能体的详细任务"}
    if resume:
        args["resume"] = resume
    text = tool_call_text({"name": "subagent", "args": args}).plain
    assert text == "● subagent(explore: 梳理鉴权流程" + (" · resume=#a1b2c3d4" if resume else "") + ")"
    assert "详细任务" not in text


@pytest.mark.parametrize("activity,error,style", [("已完成", False, "green"),
                                               ("已达步数上限（25）", False, "yellow"),
                                               ("已中断", True, "red")])
def test_subagent_receipt_shows_metrics_and_three_line_preview(activity, error, style):
    progress = SubagentProgress(
        "call-1", "a1b2c3d4", "explore", "梳理鉴权流程", 3, activity, done=True, error=error,
        input_tokens=1500, output_tokens=100, elapsed_ms=2300,
    )
    message = ToolMessage("[subagent: explore | agent_id: a1b2c3d4]\n\n结论一\n证据二\n补充三\n更多四",
                          name="subagent", tool_call_id="call-1", status="error" if error else "success")
    receipt = subagent_result_text(message, progress)
    assert "[explore #a1b2c3d4] 梳理鉴权流程" in receipt.plain
    assert f"{activity} · 3 步 · ↑ 1.5k ↓ 100 · 2.3s" in receipt.plain
    assert receipt.style == style
    assert receipt.plain.splitlines()[1:] == ["    结论一", "    证据二", "    补充三"]
    assert "agent_id:" not in receipt.plain and "更多四" not in receipt.plain


def test_web_tool_call_keeps_full_url_and_wraps_long_lines():
    url = "https://example.com/" + "x" * 2100 + "?query=END"
    call = tool_call_text({"name": "web_fetch", "args": {"url": url, "max_chars": 100}})
    assert call.plain == f"● web_fetch({url})"
    console = make_console(width=32)
    console.print(call)
    text = output(console)
    assert url in "".join(text.split())
    assert len(text.splitlines()) > 60 and "…" not in text


def test_format_args_run_shell_description_and_banner_fallback(tmp_path, workspace, monkeypatch):
    from types import SimpleNamespace
    from mimir.cli import AgentCLI
    from mimir.tools.context import ToolContext
    from mimir.tools.shell import ShellSession, ShellSpec

    sub = workspace / "frontend"
    sub.mkdir()
    ctx = ToolContext(
        shell=ShellSession(workspace),
        shell_spec=ShellSpec(
            kind="pwsh",
            executable="powershell.exe",
            display_name="PowerShell",
            fallback_from_git_bash=True,
        ),
    )
    cwd_file = tmp_path / "cwd.txt"
    cwd_file.write_text(str(sub), encoding="utf-8")
    ctx.shell.update_from_file(cwd_file)

    settings = SimpleNamespace(
        agent=SimpleNamespace(name="Mimir", context=SimpleNamespace(window=128000)),
        models={},
        tools=SimpleNamespace(workspace=workspace, shell_enabled=True),
        cli=SimpleNamespace(show_reasoning=True),
    )
    rt = SimpleNamespace(
        settings=settings,
        tools=[],
        tool_ctx=ctx,
        model_config=SimpleNamespace(model="m1", context_window=None),
        reasoning_level="off",
        approval=SimpleNamespace(enabled=True),
        messages=lambda: [],
    )
    monkeypatch.setattr(AgentCLI, "_make_prompt_session", lambda self: None)
    console = make_console()
    cli = AgentCLI(rt, console)

    # _format_args：有 description 时在命令上方显示“说明：”
    c_args = make_console()
    c_args.print(cli._format_args("run_shell", {"command": "npm test", "description": "运行前端测试"}))
    rendered = output(c_args)
    assert "说明：运行前端测试" in rendered and "命令：" in rendered and "npm test" in rendered
    assert rendered.index("说明：") < rendered.index("命令：")

    # banner：fallback_from_git_bash=True 时打印 Git for Windows 安装提示
    cli.banner()
    banner_out = output(console)
    assert "未找到 Git Bash" in banner_out and "winget install Git.Git" in banner_out

    # status_line：非根目录时显示 Shell: frontend
    assert "Shell: frontend" in cli.status_line()
    ctx.shell.reset()
    assert "Shell:" not in cli.status_line()


def test_stream_printer_tool_output_is_noop():
    console = make_console()
    p = StreamPrinter(console)
    p.tool_output("c1", "hello\n")
    assert output(console) == ""


def test_tool_call_text_falls_back_to_all_args():
    assert tool_call_text({"name": "calc", "args": {"a": 1}}).plain == '● calc({"a": 1})'
    assert tool_call_text({"name": "get_current_time", "args": {}}).plain == "● get_current_time()"


def test_tool_result_text_marks_errors():
    ok = tool_result_text(ToolMessage("第一行\n第二行", tool_call_id="1"))
    assert ok.plain == "  └ 第一行 第二行"
    err = tool_result_text(ToolMessage("找不到文件", tool_call_id="2", status="error"))
    assert err.plain == "  └ 找不到文件"
    assert "red" in str(err.spans[-1].style)


# ---------------- bullet ----------------
def test_bullet_prefixes_first_line_and_indents_rest():
    console = make_console(width=30)
    console.print(bullet(Markdown("第一段\n\n- " + "很长" * 20)))
    lines = output(console).rstrip("\n").splitlines()
    assert lines[0].startswith("● 第一段")
    assert all(line.startswith("  ") for line in lines[1:])
    assert "…" not in output(console)  # 列表项换行显示，不截断
    assert output(console).count("很长") == 20


# ---------------- _Tail ----------------
def test_tail_keeps_last_lines_within_terminal_height():
    console = make_console(height=10)
    console.print(_Tail(Text("\n".join(f"line{i}" for i in range(50)))))
    lines = output(console).splitlines()
    assert len(lines) == 8  # 终端高度 - 2
    assert lines[-1].strip() == "line49"
    assert lines[0].strip() == "line42"


def test_tail_short_content_unchanged():
    console = make_console(height=10)
    console.print(_Tail(Text("a\nb")))
    assert [s.strip() for s in output(console).splitlines()] == ["a", "b"]


# ---------------- StreamPrinter ----------------
def test_stream_printer_prints_text_once():
    console = make_console()
    p = StreamPrinter(console)
    p.wait()
    for piece in ["你好", "，", "世界"]:
        p.feed("text", piece)
    p.end()
    assert output(console).count("你好，世界") == 1
    assert p.live is None and p.buf == ""


def test_stream_printer_reasoning_then_text():
    console = make_console()
    p = StreamPrinter(console)
    p.feed("reasoning", "先想一想")
    p.feed("text", "答案")
    p.end()
    out = output(console)
    assert "思考过程" in out and "先想一想" in out
    assert out.index("先想一想") < out.index("答案")


def test_stream_printer_hides_reasoning():
    console = make_console()
    p = StreamPrinter(console, show_reasoning=False)
    p.feed("reasoning", "不该显示")
    p.feed("text", "答案")
    p.end()
    assert "不该显示" not in output(console)
    assert "答案" in output(console)


def test_stream_printer_discard_prints_nothing():
    console = make_console()
    p = StreamPrinter(console)
    p.feed("text", "半截输出")
    p.discard()
    p.end()
    assert "半截输出" not in output(console)


def test_stream_printer_ignores_empty_and_whitespace():
    console = make_console()
    p = StreamPrinter(console)
    p.feed("text", "")
    p.feed("text", "   ")
    p.end()
    assert output(console).strip() == ""


# ---------------- parse_args ----------------
def test_parse_args_defaults():
    a = parse_args([])
    assert (a.config, a.model, a.think, a.workspace, a.resume, a.cont, a.prompt, a.yolo) == (
        None, None, None, None, None, False, None, False)


def test_parse_args_all_options():
    a = parse_args(["-c", "c.yaml", "-m", "gpt", "-t", "high", "-w", "ws", "-r", "abc", "-p", "hi", "--yolo"])
    assert (a.config, a.model, a.think, a.workspace, a.resume, a.prompt, a.yolo) == (
        "c.yaml", "gpt", "high", "ws", "abc", "hi", True)


@pytest.mark.parametrize("argv", [["-r", "abc", "--continue"], ["-t", "extreme"]])
def test_parse_args_rejects_invalid(argv, capsys):
    with pytest.raises(SystemExit) as e:
        parse_args(argv)
    assert e.value.code == 2
