"""阶段 1（稳定性与错误恢复）集成测试：死循环检测与 GraphRecursionError 续跑。"""
from __future__ import annotations

import io
import threading

import pytest
from langchain_core.messages import ToolMessage
from rich.console import Console

from mimir import turn
from mimir.agent import AgentRuntime
from mimir.cli import AgentCLI
from mimir.config import load_settings
from tests.fakes import ScriptedChatModel, tool_call


def _make_runtime(mimir_home, workspace, monkeypatch, *, recursion_limit=50, loop_detect_threshold=3):
    mimir_home.mkdir(parents=True, exist_ok=True)
    cfg = mimir_home / "config.yaml"
    cfg.write_text(
        f"models:\n  m1:\n    model: fake\n    api_key: k\n"
        f"agent:\n  default_model: m1\n  recursion_limit: {recursion_limit}\n"
        f"  loop_detect_threshold: {loop_detect_threshold}\n",
        encoding="utf-8",
    )
    settings = load_settings(cfg, workspace=workspace)
    model = ScriptedChatModel(script=[])
    monkeypatch.setattr("mimir.agent.create_llm", lambda *a, **kw: model)
    rt = AgentRuntime(settings)
    return rt, model


def test_loop_detect_non_interactive_blocks_and_recovers(mimir_home, workspace, monkeypatch):
    """非交互模式下连续 3 次相同参数失败后，第 4 次自动拦截防死循环，模型换方案后恢复。"""
    rt, model = _make_runtime(mimir_home, workspace, monkeypatch, loop_detect_threshold=3)
    try:
        bad_call = lambda cid: tool_call("read_file", {"path": "nope.txt"}, cid)  # noqa: E731
        model.script = [
            bad_call("c1"),
            bad_call("c2"),
            bad_call("c3"),
            bad_call("c4"),
            "文件不存在，已改用其他方案说明。",
        ]
        runner = turn.TurnRunner(rt, lambda ev: None, lambda v: ({"approved": True}, False),
                                 allow_questions=False, streaming=False)
        end = runner.run("读取 nope.txt")
        assert not end.interrupted and end.error is None
        tool_msgs = [m for m in rt.messages() if isinstance(m, ToolMessage)]
        assert [m.tool_call_id for m in tool_msgs] == ["c1", "c2", "c3", "c4"]
        assert "已拦截以防死循环" in tool_msgs[3].content
        assert rt.messages()[-1].content == "文件不存在，已改用其他方案说明。"
    finally:
        rt.close()


def test_loop_detect_no_false_positive_on_different_args_or_success(mimir_home, workspace, monkeypatch):
    """参数不同或中间成功调用会重置计数，不会误触发死循环拦截。"""
    (workspace / "ok.txt").write_text("content\n", encoding="utf-8")
    rt, model = _make_runtime(mimir_home, workspace, monkeypatch, loop_detect_threshold=2)
    try:
        model.script = [
            tool_call("read_file", {"path": "missing-1.txt"}, "c1"),
            tool_call("read_file", {"path": "missing-2.txt"}, "c2"),
            tool_call("read_file", {"path": "missing-2.txt"}, "c3"),
            tool_call("read_file", {"path": "ok.txt"}, "c4"),
            tool_call("read_file", {"path": "missing-2.txt"}, "c5"),
            "全部正常完成",
        ]
        runner = turn.TurnRunner(rt, lambda ev: None, lambda v: ({"approved": True}, False),
                                 allow_questions=False, streaming=False)
        end = runner.run("测试重置")
        assert not end.interrupted and end.error is None
        tool_msgs = [m for m in rt.messages() if isinstance(m, ToolMessage)]
        assert all("死循环" not in m.content for m in tool_msgs)
        assert rt.messages()[-1].content == "全部正常完成"
    finally:
        rt.close()


def test_loop_detect_disabled_when_threshold_zero(mimir_home, workspace, monkeypatch):
    rt, model = _make_runtime(mimir_home, workspace, monkeypatch, loop_detect_threshold=0)
    try:
        model.script = [
            tool_call("read_file", {"path": "missing.txt"}, f"c{i}") for i in range(4)
        ] + ["结束"]
        runner = turn.TurnRunner(rt, lambda ev: None, lambda v: ({"approved": True}, False),
                                 allow_questions=False, streaming=False)
        end = runner.run("关闭检测")
        assert not end.interrupted and end.error is None
        tool_msgs = [m for m in rt.messages() if isinstance(m, ToolMessage)]
        assert all("死循环" not in m.content for m in tool_msgs)
    finally:
        rt.close()


@pytest.mark.parametrize("user_decision, expected_snippet", [
    ({"action": "stop"}, "已拦截以防死循环"),
    ({"action": "guide", "feedback": "请先调用 list_directory"}, "请先调用 list_directory"),
])
def test_loop_detect_interactive_stop_and_guide(
    mimir_home, workspace, monkeypatch, user_decision, expected_snippet,
):
    rt, model = _make_runtime(mimir_home, workspace, monkeypatch, loop_detect_threshold=2)
    try:
        asked = []
        model.script = [
            tool_call("read_file", {"path": "missing.txt"}, "c1"),
            tool_call("read_file", {"path": "missing.txt"}, "c2"),
            tool_call("read_file", {"path": "missing.txt"}, "c3"),
            "好的，已调整思路",
        ]

        def ask_loop(value):
            asked.append(value)
            return user_decision

        runner = turn.TurnRunner(
            rt, lambda ev: None, lambda v: ({"approved": True}, False),
            ask_question=lambda v: {"selected": [], "text": ""},
            allow_questions=True,
            ask_loop=ask_loop,
            streaming=False,
        )
        end = runner.run("读文件")
        assert not end.interrupted and end.error is None
        assert len(asked) == 1
        assert asked[0]["type"] == "loop_detect" and asked[0]["tool"] == "read_file" and asked[0]["count"] == 2
        tool_msgs = [m for m in rt.messages() if isinstance(m, ToolMessage)]
        assert expected_snippet in tool_msgs[2].content
    finally:
        rt.close()


def test_loop_detect_interactive_continue_executes_once_more(mimir_home, workspace, monkeypatch):
    """用户选择“允许继续再试一次”时，本次调用正常执行；成功后计数清零。"""
    rt, model = _make_runtime(mimir_home, workspace, monkeypatch, loop_detect_threshold=2)
    try:
        target = workspace / "later.txt"
        asked = []
        model.script = [
            tool_call("read_file", {"path": "later.txt"}, "c1"),
            tool_call("read_file", {"path": "later.txt"}, "c2"),
            tool_call("read_file", {"path": "later.txt"}, "c3"),
            "终于读到了",
        ]

        def ask_loop(value):
            asked.append(value)
            target.write_text("ready!\n", encoding="utf-8")
            return {"action": "continue"}

        runner = turn.TurnRunner(
            rt, lambda ev: None, lambda v: ({"approved": True}, False),
            ask_question=lambda v: {"selected": [], "text": ""},
            allow_questions=True,
            ask_loop=ask_loop,
            streaming=False,
        )
        end = runner.run("等待文件")
        assert not end.interrupted and end.error is None
        assert len(asked) == 1
        tool_msgs = [m for m in rt.messages() if isinstance(m, ToolMessage)]
        assert tool_msgs[2].status == "success" and "ready!" in tool_msgs[2].content
        assert rt.state().values["consecutive_tool_failures"] == 0
    finally:
        rt.close()


def test_loop_detect_interactive_cancel_repairs_dangling(mimir_home, workspace, monkeypatch):
    rt, model = _make_runtime(mimir_home, workspace, monkeypatch, loop_detect_threshold=2)
    try:
        model.script = [
            tool_call("read_file", {"path": "missing.txt"}, "c1"),
            tool_call("read_file", {"path": "missing.txt"}, "c2"),
            tool_call("read_file", {"path": "missing.txt"}, "c3"),
        ]
        runner = turn.TurnRunner(
            rt, lambda ev: None, lambda v: ({"approved": True}, False),
            ask_question=lambda v: {"selected": [], "text": ""},
            allow_questions=True,
            ask_loop=lambda v: None,
            streaming=False,
        )
        end = runner.run("读文件")
        assert end.interrupted is True and end.error is None
        # 下一轮可安全继续（悬空调用会被修复）
        model.script = ["继续完成"]
        end2 = turn.TurnRunner(
            rt, lambda ev: None, lambda v: ({"approved": True}, False),
            allow_questions=False, streaming=False,
        ).run("换个办法")
        assert not end2.interrupted and end2.error is None
        assert rt.messages()[-1].content == "继续完成"
    finally:
        rt.close()


def test_recursion_limit_repairs_dangling_and_allows_seamless_continue(mimir_home, workspace, monkeypatch):
    """达到 recursion_limit 时自动补齐悬空 tool_call、给出续跑提示，且用户输入“继续”可直接接着跑。"""
    (workspace / "a.txt").write_text("hello\n", encoding="utf-8")
    # 奇数步数上限（3：agent -> tools -> agent）会在工具调用前停下，留下悬空 tool_call，验证自动修复
    rt, model = _make_runtime(mimir_home, workspace, monkeypatch, recursion_limit=3, loop_detect_threshold=0)
    try:
        model.script = [
            tool_call("read_file", {"path": "a.txt"}, "c1"),
            tool_call("read_file", {"path": "a.txt"}, "c2"),
            tool_call("read_file", {"path": "a.txt"}, "c3"),
        ]
        buf = io.StringIO()
        console = Console(file=buf, force_terminal=False, width=120)
        cli = AgentCLI(rt, console)
        cli.run_turn("不断读取")
        out = buf.getvalue()
        assert "已达到单轮最大步数（3）" in out
        assert "继续" in out

        # GraphRecursionError 后历史末端已是合法的 ToolMessage，无悬空 tool_call
        assert rt.repair_dangling_tool_calls() == 0
        last_msg = rt.messages()[-1]
        assert isinstance(last_msg, ToolMessage) and last_msg.status == "error"
        assert "最大步数限制" in last_msg.content

        # 用户输入“继续”后下一轮顺利完成
        model.script = ["已从刚才的进度继续并完成！"]
        end2 = turn.TurnRunner(
            rt, lambda ev: None, lambda v: ({"approved": True}, False), streaming=False,
        ).run("继续")
        assert not end2.interrupted and end2.error is None
        assert rt.messages()[-1].content == "已从刚才的进度继续并完成！"
    finally:
        rt.close()


def test_tui_loop_review_choose_and_guide(mimir_home, workspace, monkeypatch):
    """TUI 底部死循环确认框支持数字选择与自由文本指导。"""
    from prompt_toolkit.input import create_pipe_input
    from prompt_toolkit.output import DummyOutput

    from mimir.tui import FixedInputUI

    rt, model = _make_runtime(mimir_home, workspace, monkeypatch, loop_detect_threshold=2)
    try:
        model.script = [
            tool_call("read_file", {"path": "missing.txt"}, "c1"),
            tool_call("read_file", {"path": "missing.txt"}, "c2"),
            tool_call("read_file", {"path": "missing.txt"}, "c3"),
            "收到指导，已改用目录列表",
        ]
        buf = io.StringIO()
        console = Console(file=buf, force_terminal=False, width=100)
        cli = AgentCLI(rt, console, allow_questions=True)
        with create_pipe_input() as pipe:
            ui = FixedInputUI(cli, input=pipe, output=DummyOutput())
            runner_thread = threading.Thread(target=ui.run, daemon=True)
            runner_thread.start()
            # 等待事件循环与首帧渲染就绪（确保输入管道已挂接）
            deadline = threading.Event()
            for _ in range(250):
                if ui.loop is not None and ui.app.is_running and ui.app.renderer.last_rendered_screen is not None:
                    break
                deadline.wait(0.02)
            pipe.send_text("帮我读 missing.txt\r")
            # 等待死循环确认框弹出
            for _ in range(200):
                if ui.loop_review is not None:
                    break
                deadline.wait(0.02)
            assert ui.loop_review is not None
            assert ui.loop_review.tool == "read_file" and ui.loop_review.count == 2
            lines = ui._interaction_lines()
            assert any("检测到重复失败循环" in "".join(t for _, t in line) for line in lines)
            # 按 1 选择停止循环
            pipe.send_text("1")
            assert ui.wait_idle(1, timeout=5)
            pipe.send_text("/exit\r")
            runner_thread.join(timeout=5)

        assert rt.messages()[-1].content == "收到指导，已改用目录列表"
        tool_msgs = [m for m in rt.messages() if isinstance(m, ToolMessage)]
        assert "已拦截以防死循环" in tool_msgs[2].content
    finally:
        rt.close()
