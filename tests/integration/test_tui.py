"""输入框固定在底部的界面：用管道输入模拟按键，记录界面写到终端的内容。"""
from __future__ import annotations

import io
import json
import re
import threading
import time
from dataclasses import replace

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from prompt_toolkit.data_structures import Size
from prompt_toolkit.document import Document
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from prompt_toolkit.utils import get_cwidth
from rich.console import Console

from mimir import cli as cli_mod
from mimir import turn
from mimir.agent import AgentRuntime
from mimir.cli import AgentCLI, banner_renderable
from mimir.config import load_settings
from mimir.tools.web import FetchResult
from mimir.tui import FixedInputUI, FooterState, cache_text, context_bar
from mimir.usage import Usage
from tests.fakes import ScriptedChatModel, tool_call, tool_calls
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
tools:
  require_approval: [write_file]
memory:
  db_path: data/sessions.db
  transcripts: {enabled: false}
cli:
  stream: true
  history_file: ""
logging:
  file: ""
"""

ANSI_RE = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]|\x1b\][^\x07]*\x07")


class RecordingOutput(DummyOutput):
    """不连终端的输出：记下界面打印到上方的内容。"""

    def __init__(self, rows=30, columns=100) -> None:
        self.raw: list[str] = []
        self.rows, self.columns = rows, columns

    def write_raw(self, data: str) -> None:
        self.raw.append(data)

    def get_size(self) -> Size:
        return Size(rows=self.rows, columns=self.columns)

    def text(self) -> str:
        return ANSI_RE.sub("", "".join(self.raw))


@pytest.fixture
def model():
    return ScriptedChatModel(responder=lambda m: "来自 m1")


@pytest.fixture
def cli(tmp_path, workspace, model, monkeypatch):
    monkeypatch.setattr("mimir.agent.create_llm", lambda mc, **kw: model)
    monkeypatch.setattr(AgentCLI, "_make_prompt_session", lambda self: None)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(CONFIG, encoding="utf-8")
    rt = AgentRuntime(load_settings(cfg, workspace=workspace))
    console = Console(file=io.StringIO(), width=100, force_terminal=False, color_system=None)
    yield AgentCLI(rt, console, allow_questions=True)
    rt.close()


def drive(cli, *steps, timeout=20, output=None):
    """启动界面，在另一个线程里依次执行 steps（每步拿到 (ui, pipe)），最后退出界面。返回界面输出。"""
    out = output or RecordingOutput()
    errors: list[BaseException] = []
    with create_pipe_input() as pipe:
        ui = FixedInputUI(cli, input=pipe, output=out)

        def script():
            try:
                assert ui._started.wait(10), "界面没有启动"
                for step in steps:
                    step(ui, pipe)
            except BaseException as e:  # 断言失败也要退出界面，再在主线程里抛出
                errors.append(e)
            finally:
                ui.exit_threadsafe()

        t = threading.Thread(target=script, daemon=True)
        t.start()
        ui.run()
        t.join(timeout)
    if errors:
        raise errors[0]
    return out.text()


def send(text, n):
    """输入 text 并回车，等前 n 条输入都处理完。"""
    def step(ui, pipe):
        pipe.send_text(text + "\r")
        assert ui.wait_idle(n), f"第 {n} 条输入没有处理完"
    return step


def seed_child_view(cli, agent_id, description, *, parent_id=None):
    from langchain_core.messages import HumanMessage, ToolMessage

    parent = parent_id or cli.rt.thread_id
    cli.rt.store.save_subagent_run(parent, agent_id, agent_name="explore", description=description,
                                  model="m1", status="completed", input_tokens=100, output_tokens=20)
    messages = [HumanMessage("独立子任务说明"), tool_call("read_file", {"path": "module.py"}),
                ToolMessage("完整工具结果" * 100, tool_call_id="call_1", name="read_file"),
                AIMessage(f"{description} 最终结论 END_OF_CHILD")]
    cli.rt.graph.update_state({"configurable": {"thread_id": f"sub:{parent}:{agent_id}"}},
                              {"messages": messages}, as_node="agent")


def test_left_selects_child_enter_opens_view_and_escape_restores_main_draft(cli):
    seed_child_view(cli, "a1b2c3d4", "第一个子任务")
    seed_child_view(cli, "b1c2d3e4", "第二个子任务")
    seed_child_view(cli, "deadbeef", "其他会话内容", parent_id="other-parent")

    def browse(ui, pipe):
        pipe.send_text("草稿\x1b[D")
        assert wait_for(lambda: ui.buffer.cursor_position == 1)
        assert ui.agent_browser is None
        pipe.send_text("\x01\x1b[D")
        assert wait_for(lambda: ui.agent_browser is not None and ui.agent_browser.loaded)
        assert len(ui.agent_browser.runs) == 2
        assert "其他会话" not in ui.agent_browser.body_text()
        assert ui.app.layout.current_control is ui.browser_control
        pipe.send_text("\x1b[B\r")
        assert wait_for(lambda: ui.agent_browser.agent_id == "b1c2d3e4" and ui.agent_browser.messages)
        assert "第二个子任务" in plain(ui.agent_browser.title())
        assert "完整工具结果" * 100 in ui.agent_browser.body_text()
        assert "END_OF_CHILD" in ui.agent_browser.body_text()
        pipe.send_text("\x1b[F")
        assert wait_for(lambda: ui.agent_browser.cursor > 0)
        pipe.send_text("\x1b[H")
        assert wait_for(lambda: ui.agent_browser.cursor == 0)
        pipe.send_text("\x1b")
        assert wait_for(lambda: ui.agent_browser is None)
        assert ui.buffer.text == "草稿" and ui.buffer.cursor_position == 0
        assert ui.app.layout.current_control is ui.input_window.content
        pipe.send_text("\x05\x15")
        assert wait_for(lambda: ui.buffer.text == "")
        pipe.send_text("返回主会话\r")
        assert ui.wait_idle(1)

    text = drive(cli, browse)
    assert "来自 m1" in text
    assert "END_OF_CHILD" not in text
    assert cli.rt.model_name == "m1" and all("END_OF_CHILD" not in str(m.content) for m in cli.rt.messages())


def test_child_view_refreshes_while_running_and_yields_to_approval(cli, model, monkeypatch, workspace):
    gate = threading.Event()

    def write_after_wait(messages):
        assert gate.wait(10)
        return tool_call("write_file", {"path": "child-view.txt", "content": "完成"})

    child = ScriptedChatModel(script=[write_after_wait, "子任务已完成"])
    monkeypatch.setattr(cli.rt, "create_subagent_llm", lambda *args, **kwargs: child)
    model.script = [tool_call("subagent", {"agent": "general", "description": "实时子任务", "prompt": "写入结果"}),
                    "主任务已完成"]

    def interact(ui, pipe):
        pipe.send_text("执行子任务\r")
        assert wait_for(lambda: len(ui.subagents) == 1)
        pipe.send_text("\x1b[D")
        assert wait_for(lambda: ui.agent_browser is not None and ui.agent_browser.loaded)
        pipe.send_text("\r")
        assert wait_for(lambda: ui.agent_browser.agent_id is not None and ui.agent_browser.messages)
        assert "运行中" in plain(ui.agent_browser.title())
        assert not cli._runner.cancelled
        gate.set()
        assert wait_for(lambda: ui.approval is not None)
        assert ui.agent_browser is None and ui.approval.subagent["agent"] == "general"
        pipe.send_text("1")
        assert ui.wait_idle(1)
        assert wait_for(lambda: not ui.running)
        pipe.send_text("\x1b[D")
        assert wait_for(lambda: ui.agent_browser is not None and ui.agent_browser.loaded)
        pipe.send_text("\r")
        assert wait_for(lambda: "子任务已完成" in ui.agent_browser.body_text())
        assert "已完成" in plain(ui.agent_browser.title())
        pipe.send_text("\x1b[C")
        assert wait_for(lambda: ui.agent_browser is None)

    try:
        text = drive(cli, interact)
    finally:
        gate.set()
    assert (workspace / "child-view.txt").exists()
    assert "主任务已完成" in text


def test_empty_child_selector_returns_without_changing_input(cli):
    def browse(ui, pipe):
        pipe.send_text("\x1b[D")
        assert wait_for(lambda: ui.agent_browser is not None and ui.agent_browser.loaded)
        assert "暂无子智能体" in ui.agent_browser.body_text()
        pipe.send_text("\r\x1b")
        assert wait_for(lambda: ui.agent_browser is None)
        assert ui.buffer.text == ""

    drive(cli, browse)


# ---------------- 纯函数 ----------------
def test_context_bar_levels():
    def plain(frags):
        return "".join(t for _, t, *_ in frags)

    assert plain(context_bar(None)) == "上下文 —"
    low = context_bar((10_000, 100_000), width=10)
    assert plain(low) == "上下文 █░░░░░░░░░ 10% · 10.0k/100.0k"
    assert low[1][0] == "class:ctx-low"
    assert context_bar((60_000, 100_000))[1][0] == "class:ctx-mid"
    assert context_bar((95_000, 100_000))[1][0] == "class:ctx-high"
    assert plain(context_bar((200_000, 100_000), width=4)).startswith("上下文 ████ 200%")



def plain(frags) -> str:
    return "".join(t for _, t, *_ in frags)


def test_cache_text():
    assert plain(cache_text(None)) == "缓存 —"
    assert plain(cache_text(Usage(input=0))) == "缓存 —"
    assert plain(cache_text(Usage(input=4000, cache_read=3000))) == "缓存 75% · 命中 3.0k"
    assert plain(cache_text(Usage(input=1600))) == "缓存 0% · 命中 0"


def test_cache_text_levels():
    """命中率 ≥60% 青色，30%~60% 浅灰，更低黄色。"""
    assert cache_text(Usage(input=100, cache_read=60))[1][0] == "class:cache-high"
    assert cache_text(Usage(input=100, cache_read=59))[1][0] == "class:cache-mid"
    assert cache_text(Usage(input=100, cache_read=30))[1][0] == "class:cache-mid"
    assert cache_text(Usage(input=100, cache_read=29))[1][0] == "class:cache-low"
    assert cache_text(Usage(input=100))[1][0] == "class:cache-low"


def test_cache_text_is_session_cumulative():
    """会话累计：一次没命中不会把整体拉到 0%。"""
    session = Usage()
    for u in (Usage(input=4000, cache_read=3000), Usage(input=4000), Usage(input=4000, cache_read=3500)):
        session.add(u)
    assert plain(cache_text(session)) == "缓存 54% · 命中 6.5k"


def test_footer_order(cli):
    """底部一行从左到右：审批 │ 上下文 │ 缓存，紧挨着排，不再把进度条推到最右边。"""
    ui = FixedInputUI(cli, output=RecordingOutput())
    ui.footer_state = FooterState(True, (16_000, 128_000), Usage(input=16_000, cache_read=12_000))
    text = plain(ui._footer_fragments())
    assert text.startswith("  审批：开启  │  上下文 ")
    assert text.index("上下文") < text.index("缓存 75% · 命中 12.0k")
    assert "   " not in text.split("│")[-1].strip()  # 末尾没有填充空格
    ui.footer_state = FooterState(False, None, None)
    assert plain(ui._footer_fragments()) == "  审批：关闭  │  上下文 —  │  缓存 —"


def test_footer_background_count_preserved_when_other_fields_change(cli):
    ui = FixedInputUI(cli, output=RecordingOutput())
    ui.footer_state = FooterState(True, None, None, "sub", 2)
    assert "Shell: sub  │  后台任务 2" in plain(ui._footer_fragments())
    ui.end_stream()
    assert ui.footer_state.background_count == 2
    ui.toggle_approval()
    assert ui.footer_state.background_count == 2
    assert "后台任务 2" in plain(ui._footer_fragments())


def render(renderable, width):
    c = Console(file=io.StringIO(), width=width, force_terminal=False, color_system=None)
    c.print(renderable)
    return c.file.getvalue()


def test_banner_shows_logo_when_wide():
    out = render(banner_renderable("Mimir", "0.2.0", "model-one", "high", "~\\proj", width=100), 100)
    lines = out.splitlines()
    assert len(lines) == 6
    assert lines[0].startswith("███╗")
    assert "Mimir v0.2.0" in out and "model-one · 推理 high" in out and "~\\proj" in out


@pytest.mark.parametrize("width,unicode", [(50, True), (100, False)])
def test_banner_falls_back_to_text(width, unicode):
    out = render(banner_renderable("Mimir", "0.2.0", "model-one", "high", "~", width=width, unicode=unicode), width)
    assert "█" not in out
    assert out.splitlines()[0] == "Mimir v0.2.0"


# ---------------- 界面 ----------------
def test_message_is_echoed_and_answered(cli):
    text = drive(cli, send("你好", 1))
    assert "› 你好" in text
    assert "● 来自 m1" in text
    assert text.index("› 你好") < text.index("来自 m1")
    assert "再见" in cli.console.file.getvalue()  # 退出后恢复原来的 Console


def test_queued_messages_run_in_order(cli, model):
    gate = threading.Event()

    def slow(messages):
        gate.wait(10)
        return "第一条的回答"

    model.script = [slow, "第二条的回答"]

    def step(ui, pipe):
        pipe.send_text("第一条\r")
        pipe.send_text("第二条\r")
        gate.set()
        assert ui.wait_idle(2)

    text = drive(cli, step)
    assert text.index("第一条的回答") < text.index("› 第二条") < text.index("第二条的回答")
    assert len(model.calls) == 2


def test_slash_command_runs_in_worker(cli):
    text = drive(cli, send("/approve off", 1))
    assert cli.rt.approval.enabled is False
    assert "已关闭危险操作确认" in text


SHIFT_TAB = "\x1b[Z"


def test_shift_tab_toggles_approval(cli):
    """空闲时 Shift+Tab 按 默认 → 自动编辑 → 计划 → 免审批 → 默认 四态循环切换，回到默认时清掉“始终允许”。"""
    approval = cli.rt.approval
    approval.allow("write_file")

    def to_accept_edits(ui, pipe):
        pipe.send_text(SHIFT_TAB)
        assert wait_for(lambda: ui.cli.rt.mode == "accept-edits")
        assert wait_for(lambda: ui.footer_state.mode == "accept-edits")
        assert "模式：自动编辑" in plain(ui._footer_fragments())
        assert ("class:accept-edits-mode", "模式：自动编辑") in ui._footer_fragments()
        assert "自动编辑" in ui.hint
        assert approval.enabled is True
        assert "write_file" in approval.session_allowed

    def to_plan(ui, pipe):
        pipe.send_text(SHIFT_TAB)
        assert wait_for(lambda: ui.cli.rt.mode == "plan")
        assert wait_for(lambda: ui.footer_state.mode == "plan")
        assert "模式：计划（只读）" in plain(ui._footer_fragments())
        assert "计划模式" in ui.hint
        assert approval.enabled is True
        assert "write_file" in approval.session_allowed

    def to_auto(ui, pipe):
        pipe.send_text(SHIFT_TAB)
        assert wait_for(lambda: ui.cli.rt.mode == "auto")
        assert wait_for(lambda: ui.footer_state.approval_enabled is False)
        assert "审批：关闭" in plain(ui._footer_fragments())
        assert "免审批" in ui.hint
        assert "沙箱外执行仍需单次确认" in ui.hint and "拒绝规则仍生效" in ui.hint
        assert approval.enabled is False
        assert "write_file" in approval.session_allowed  # 关闭时不动“始终允许”

    def to_default(ui, pipe):
        pipe.send_text(SHIFT_TAB)
        assert wait_for(lambda: ui.cli.rt.mode == "default")
        assert wait_for(lambda: ui.footer_state.approval_enabled is True)
        assert "审批：开启" in plain(ui._footer_fragments())
        assert "默认模式" in ui.hint
        assert approval.enabled is True
        assert not approval.session_allowed

    drive(cli, to_accept_edits, to_plan, to_auto, to_default)
    assert cli.rt.mode == "default"
    assert approval.enabled is True


def test_shift_tab_refused_while_busy(cli, model):
    """回答期间同一轮内策略不能变，Shift+Tab 只提示不切换。"""
    started, gate = threading.Event(), threading.Event()

    def slow(messages):
        started.set()
        gate.wait(10)
        return "好了"

    model.script = [slow]

    def step(ui, pipe):
        pipe.send_text("你好\r")
        assert started.wait(10)
        pipe.send_text(SHIFT_TAB)
        assert wait_for(lambda: "回答期间不能切换模式" in ui.hint)
        assert cli.rt.mode == "default"
        assert cli.rt.approval.enabled is True
        gate.set()
        assert ui.wait_idle(1)

    drive(cli, step)
    assert cli.rt.mode == "default"
    assert cli.rt.approval.enabled is True


def test_escape_interrupts_turn(cli, model):
    started, gate = threading.Event(), threading.Event()

    def slow(messages):
        started.set()
        gate.wait(10)
        return "不该显示"

    model.script = [slow]

    def step(ui, pipe):
        pipe.send_text("你好\r")
        assert started.wait(10)
        pipe.send_text("\x1b")  # Esc
        for _ in range(100):
            if ui.cli._runner is not None and ui.cli._runner.cancelled:
                break
            threading.Event().wait(0.05)
        gate.set()
        assert ui.wait_idle(1)

    text = drive(cli, step)
    assert "已中断本轮回答" in text


# ---------------- 危险操作确认 ----------------
WRITE = tool_call("write_file", {"path": "a.txt", "content": "hi"})


def wait_for(cond, timeout=10) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


def answer_approval(keys, wait_done=True):
    """发一条会触发确认的消息，等底部出现选择框后按下 keys。"""
    def step(ui, pipe):
        pipe.send_text("写个文件\r")
        assert wait_for(lambda: ui.approval is not None), "没有出现确认框"
        if keys:
            pipe.send_text(keys)
        if wait_done:
            assert ui.wait_idle(1)
    return step


@pytest.mark.parametrize("keys", ["1", "\r"])  # 回车 = 选中的第一项“允许”
def test_approval_allow(cli, model, workspace, keys):
    model.script = [WRITE, "写好了"]
    text = drive(cli, answer_approval(keys))
    assert (workspace / "a.txt").read_text(encoding="utf-8") == "hi"
    assert "需要确认：write_file" in text  # 详情打印在消息区
    assert "└ 已允许" in text
    assert "写好了" in text
    assert "write_file" not in cli.rt.approval.session_allowed


def test_approval_always(cli, model):
    model.script = [WRITE, "ok"]
    text = drive(cli, answer_approval("2"))
    assert "本次运行不再询问 write_file" in text
    assert "write_file" in cli.rt.approval.session_allowed


def test_approval_reject_with_arrow_keys(cli, model, workspace):
    model.script = [WRITE, "好的"]
    # 4 个选项：下 4 次回到第 1 项，再上 1 次绕到最后的“拒绝”
    text = drive(cli, answer_approval("\x1b[B\x1b[B\x1b[B\x1b[B\x1b[A\r"))
    assert not (workspace / "a.txt").exists()
    assert "└ 已拒绝" in text


def test_approval_feedback(cli, model, workspace):
    model.script = [WRITE, "好的，不写了"]
    text = drive(cli, answer_approval("别写这个文件\r"))
    assert not (workspace / "a.txt").exists()
    assert "已拒绝，反馈：别写这个文件" in text
    assert "别写这个文件" in str(model.calls[-1][-1].content)


def test_approval_escape_interrupts(cli, model, workspace):
    model.script = [WRITE]
    text = drive(cli, answer_approval("\x1b"))
    assert not (workspace / "a.txt").exists()
    assert "└ 已中断" in text and "已中断本轮回答" in text
    assert len(model.calls) == 1


def test_approval_keeps_draft(cli, model):
    """确认框出现前输入框里没发出去的内容，确认完要还回来，不能被当成反馈。"""
    gate = threading.Event()

    def slow(messages):
        gate.wait(10)
        return WRITE

    model.script = [slow, "写好了"]
    seen = {}

    def step(ui, pipe):
        pipe.send_text("写个文件\r")
        pipe.send_text("草稿")
        assert wait_for(lambda: ui.buffer.text == "草稿")
        gate.set()
        assert wait_for(lambda: ui.approval is not None)
        assert ui.buffer.text == ""
        pipe.send_text("1")
        assert ui.wait_idle(1)
        seen["draft"] = ui.buffer.text

    text = drive(cli, step)
    assert seen["draft"] == "草稿"
    assert "└ 已允许" in text


@pytest.mark.parametrize("action", ["allow", "always", "feedback", "escape", "exit"])
def test_child_approval_uses_bottom_panel_and_keeps_input_during_worker_events(cli, model, workspace, action):
    gate = threading.Event()
    decisions = []
    source = {"agent": "general", "agent_id": "a1b2c3d4", "description": "写入子任务结果"}

    @tool
    def child_step() -> str:
        """通过本轮审批通道写入测试文件。"""
        bridge = cli.rt.tool_ctx.turn_bridge
        decision, always = bridge.request_approval({
            "tool": "write_file", "args": {"path": "child.txt", "content": "完成"}, "subagent": source,
        })
        decisions.append((decision, always))
        if decision["approved"]:
            (workspace / "child.txt").write_text("完成", encoding="utf-8")
        return "已处理子任务"

    cli.rt.tools.append(child_step)
    cli.rt.switch_model(cli.rt.model_name)

    def dispatch(messages):
        assert gate.wait(10)
        return tool_call("child_step", {})

    model.script = [dispatch, "子任务结束"]
    seen = {}

    def interact(ui, pipe):
        pipe.send_text("执行子任务\r")
        pipe.send_text("保留的草稿")
        assert wait_for(lambda: ui.buffer.text == "保留的草稿")
        gate.set()
        assert wait_for(lambda: ui.approval is not None)
        assert ui.approval.subagent == source
        assert "[子智能体: general · 写入子任务结果]" in plain(ui._approval_lines()[0])
        assert ui.buffer.text == ""
        pipe.send_text("\x1b[B")
        assert wait_for(lambda: ui.approval.selected == 1)
        pipe.send_text("请缩小修改范围")
        assert wait_for(lambda: ui.buffer.text == "请缩小修改范围")
        focus = ui.app.layout.current_control
        cli.rt.tool_ctx.turn_bridge.emit_event(turn.Status("子任务状态刷新"))
        assert wait_for(lambda: ui.status == "子任务状态刷新")
        progress = turn.SubagentProgress("running-child", "b1c2d3e4", "explore", "并行调研", 2, 'grep "token"')
        bridge = cli.rt.tool_ctx.turn_bridge
        thread = threading.Thread(target=lambda: bridge.emit_event(progress), daemon=True)
        thread.start()
        thread.join(5)
        assert wait_for(lambda: len(ui.subagents) == 1)
        assert "并行调研" in plain(ui._subagent_lines()[0])
        assert "[子智能体: general · 写入子任务结果]" in plain(ui._approval_lines()[0])
        assert ui.approval.selected == 1 and ui.app.layout.current_control is focus
        assert ui.buffer.text == "请缩小修改范围"
        if action == "exit":
            ui.exit_threadsafe()
            return
        if action in {"allow", "always"}:
            pipe.send_text("\x15")  # Ctrl+U 清空反馈，再按数字选择
            assert wait_for(lambda: ui.buffer.text == "")
            pipe.send_text("1" if action == "allow" else "2")
        else:
            pipe.send_text("\r" if action == "feedback" else "\x1b")
        assert ui.wait_idle(1)
        seen["draft"] = ui.buffer.text

    text = drive(cli, interact)
    assert "[子智能体: general · 写入子任务结果]" in text
    assert (workspace / "child.txt").exists() is (action in {"allow", "always"})
    assert ("write_file" in cli.rt.approval.session_allowed) is (action == "always")
    assert len(decisions) == 1
    if action == "feedback":
        assert decisions[0] == ({"approved": False, "feedback": "请缩小修改范围"}, False)
    elif action in {"escape", "exit"}:
        assert decisions[0] == ({"approved": False}, False)
    if action != "exit":
        assert seen["draft"] == "保留的草稿"
    assert cli.rt.tool_ctx.turn_bridge is None


@pytest.mark.parametrize("streaming", [False, True])
def test_parallel_subagent_progress_receipts_and_agents_command(cli, model, workspace, monkeypatch, streaming):
    cli.settings.cli.stream = streaming
    barrier = threading.Barrier(3)
    gate = threading.Event()
    child_lock = threading.Lock()
    children = []
    for index in range(3):
        (workspace / f"module-{index}.py").write_text(f"value = {index}\n", encoding="utf-8")
    calls = tool_calls(*(("subagent", {"agent": "explore", "prompt": f"读取模块 {index}",
                                      "description": f"调研模块{index}"}, f"dispatch-{index}") for index in range(3)))
    calls.usage_metadata = {"input_tokens": 40, "output_tokens": 20, "total_tokens": 60}
    final = AIMessage("主智能体已汇总三个模块", usage_metadata={
        "input_tokens": 50, "output_tokens": 10, "total_tokens": 60,
    })
    model.script = [calls, final]

    def create_child(*args, **kwargs):
        with child_lock:
            index = len(children)
            children.append(index)

        def finish(messages):
            barrier.wait(5)
            assert gate.wait(10)
            return AIMessage(f"子结论 {index}", usage_metadata={
                "input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100,
            })

        return ScriptedChatModel(script=[tool_call("read_file", {"path": f"module-{index}.py"}), finish])

    monkeypatch.setattr(cli.rt, "create_subagent_llm", create_child)
    seen = {}

    def inspect_progress(ui, pipe):
        pipe.send_text("并行调研三个模块\r")
        try:
            assert wait_for(lambda: len(ui.subagents) == 3
                            and all(event.step == 1 for event, _ in ui.subagents.values()))
            lines = ui._subagent_lines()
            assert len(lines) == 3 and ui._region_heights()["subagents"] == 3
            text = "\n".join(plain(line) for line in lines)
            for index in range(3):
                assert f"调研模块{index}" in text
            assert "第 1 步" in text and "s）" in text
            assert sum(ui._region_heights().values()) + ui._input_height() + 3 <= 30
        finally:
            gate.set()
        assert ui.wait_idle(1)
        assert wait_for(lambda: not ui.subagents and not ui.running)
        assert ui._subagent_lines() == []
        seen["context"] = ui.footer_state.context
        assert [message.content for message in cli.rt.messages() if message.type == "ai"][-1] == final.content
        runs = cli.rt.store.list_subagent_runs(cli.rt.thread_id)
        seen["ids"] = [run.agent_id for run in runs]
        pipe.send_text("/agents\r")
        assert ui.wait_idle(2)
        pipe.send_text(f"/agents {runs[0].agent_id}\r")
        assert ui.wait_idle(3)

    text = drive(cli, inspect_progress)
    assert seen["context"] == (60, 128000)
    assert text.count("● subagent(explore:") == 3
    for agent_id in seen["ids"]:
        assert text.count(f"[explore #{agent_id}]") == 1
    assert "↑ 1.0k ↓ 100" in text and "主智能体已汇总三个模块" in text
    assert sum(text.count(f"子结论 {index}") for index in range(3)) == 4
    assert "可用子智能体角色" in text and "当前会话子智能体运行记录" in text
    assert "最近对话摘要" in text and "明文记录已关闭" in text
    assert "调用失败" not in text and "命令执行失败" not in text


@pytest.mark.parametrize("keys,status", [("1", "completed"), ("\x1b", "interrupted")])
def test_general_subagent_approval_and_progress_finish_together(cli, model, workspace, monkeypatch, keys, status):
    child = ScriptedChatModel(script=[
        tool_call("write_file", {"path": "child-result.txt", "content": "子任务结果"}), "文件已写入",
    ])
    monkeypatch.setattr(cli.rt, "create_subagent_llm", lambda *args, **kwargs: child)
    model.script = [tool_call("subagent", {
        "agent": "general", "prompt": "写入结果文件", "description": "写入结果",
    }), "主汇总"]
    seen = {}

    def approve(ui, pipe):
        pipe.send_text("执行可写子任务\r")
        assert wait_for(lambda: ui.approval is not None)
        assert ui.approval.subagent["agent"] == "general"
        assert wait_for(lambda: len(ui.subagents) == 1
                        and "等待审批" in next(iter(ui.subagents.values()))[0].activity)
        seen["id"] = ui.approval.subagent["agent_id"]
        pipe.send_text(keys)
        assert ui.wait_idle(1)
        assert wait_for(lambda: not ui.subagents and not ui.running and ui.approval is None)
        assert ui._subagent_lines() == []

    text = drive(cli, approve)
    assert (workspace / "child-result.txt").exists() is (status == "completed")
    assert cli.rt.store.get_subagent_run(cli.rt.thread_id, seen["id"]).status == status
    assert f"[general #{seen['id']}]" in text
    assert ("已中断本轮回答" in text) is (status == "interrupted")


@pytest.mark.parametrize("count", [1, 3, 4, 6])
def test_subagent_progress_reserves_four_lines_and_collapses(cli, count):
    ui = FixedInputUI(cli, output=RecordingOutput(rows=30, columns=140))
    progress = [turn.SubagentProgress(f"call-{i}", f"{i:08x}", "explore", f"调研模块{i}", 2, 'grep "token"')
                for i in range(count)]
    for event in progress:
        ui.update_subagent(event)
    assert len(ui._subagent_lines()) == min(count, 4)
    assert ui._region_heights()["subagents"] == min(count, 4)
    if count > 4:
        assert "另有 3 个子智能体运行中" in plain(ui._subagent_lines()[-1])
    ui.update_subagent(replace(progress[0], step=3, activity='read_file "module.py"'))
    assert "第 3 步" in plain(ui._subagent_lines()[0])
    for event in progress:
        ui.update_subagent(replace(event, done=True))
    assert ui._subagent_lines() == [] and ui._region_heights()["subagents"] == 0


def test_subagent_narrow_line_preserves_step_and_elapsed_and_partial_done(cli):
    ui = FixedInputUI(cli, output=RecordingOutput(rows=24, columns=60))
    p1 = turn.SubagentProgress("c1", "ed6fa37f", "explore", "审阅Windows打包需求文档细节", 3,
                               '思考中 · 刚完成 read_file "prs/2026-11-30_win-binary-packaging.md"')
    p2 = turn.SubagentProgress("c2", "9e8f6921", "explore", "审阅工具实施计划", 2, 'grep "token"')
    ui.update_subagent(p1)
    ui.update_subagent(p2)
    lines = ui._subagent_lines()
    assert len(lines) == 2
    first_plain = plain(lines[0])
    assert get_cwidth(first_plain) <= 60
    assert "第 3 步" in first_plain and "s）" in first_plain

    # 并发批次里先完成的项保留为 ✓，直到整批全部完成才一起收起
    ui.update_subagent(replace(p1, done=True, activity="已完成", elapsed_ms=12_000))
    lines = ui._subagent_lines()
    assert len(lines) == 2
    assert "✓" in plain(lines[0]) and "12s）" in plain(lines[0])
    assert "◐" in plain(lines[1])
    ui.update_subagent(replace(p2, done=True, activity="已完成", elapsed_ms=18_000))
    assert ui._subagent_lines() == []


def test_agents_command_runs_immediately_during_active_turn(cli, model, workspace, monkeypatch):
    """回答期间输入 /agents 与 /agents <序号|前缀> 立即输出实时状态，不排队等本轮结束。"""
    (workspace / "doc.md").write_text("重要内容\n", encoding="utf-8")
    entered = threading.Event()
    release = threading.Event()

    def after_read(msgs):
        entered.set()
        assert release.wait(10)
        return "子调研完成"

    child = ScriptedChatModel(script=[tool_call("read_file", {"path": "doc.md"}), after_read])
    monkeypatch.setattr(cli.rt, "create_subagent_llm", lambda *args, **kwargs: child)
    model.script = [tool_call("subagent", {
        "agent": "explore", "prompt": "查看 doc.md", "description": "实时查看测试",
    }), "主总结完成"]

    def interact(ui, pipe):
        pipe.send_text("启动一个子智能体\r")
        try:
            assert entered.wait(10)
            assert wait_for(lambda: len(ui.subagents) == 1
                            and "刚完成 read_file" in next(iter(ui.subagents.values()))[0].activity)
            pipe.send_text("/agents\r")
            assert wait_for(lambda: ui._submitted == 2 and ui._outstanding == 1)
            pipe.send_text("/agents 1\r")
            assert wait_for(lambda: ui._submitted == 3 and ui._outstanding == 1)
        finally:
            release.set()
        assert ui.wait_idle(3)

    text = drive(cli, interact)
    assert "实时查看测试" in text
    assert "运行中 · 思考中" in text
    assert "工具(read_file)" in text
    assert "主总结完成" in text


@pytest.mark.parametrize("rows,columns", [(30, 100), (12, 32), (7, 20)])
@pytest.mark.parametrize("interaction", ["approval", "question"])
def test_subagent_progress_with_interaction_fits_terminal_and_preserves_input(cli, rows, columns, interaction):
    import concurrent.futures

    ui = FixedInputUI(cli, output=RecordingOutput(rows=rows, columns=columns))
    ui.update_todos([{"content": "待做任务", "status": "pending"}] * 8)
    ui.feed("text", "流式输出\n" * 20)
    ui.append_tool_output("shell", "实时输出\n" * 8)
    ui.pending.extend(["排队消息"] * 3)
    ui.buffer.document = Document("原草稿")
    future = concurrent.futures.Future()
    if interaction == "approval":
        ui._open_approval({"tool": "write_file", "subagent": {"agent": "general", "description": "修改"}}, future)
        ui.move_choice(1)
    else:
        ui._open_question(QUESTION, future)
    ui.buffer.document = Document("用户反馈")
    focus = ui.app.layout.current_control
    for index in range(6):
        ui.update_subagent(turn.SubagentProgress(f"c{index}", f"{index:08x}", "explore", "很长的描述" * 6, 3, "思考中"))
    assert sum(ui._region_heights().values()) + ui._input_height() + 3 <= rows
    assert ui._interaction_lines() and ui.app.layout.current_control is focus
    assert ui.buffer.text == "用户反馈" and ui._stash.text == "原草稿"
    if interaction == "approval":
        assert ui.approval.selected == 1
    for line in [*ui._subagent_lines(), *ui._interaction_lines()]:
        assert get_cwidth(plain(line)) <= columns
    if rows == 30:
        assert len(ui._subagent_lines()) == 4


def test_approval_letters_go_to_feedback(cli, model, workspace):
    """英文反馈的首字母不能被当成快捷键：a 开头的反馈不能变成“始终允许”。"""
    model.script = [WRITE, "好的"]
    text = drive(cli, answer_approval("actually no\r"))
    assert not (workspace / "a.txt").exists()
    assert "已拒绝，反馈：actually no" in text
    assert "write_file" not in cli.rt.approval.session_allowed


def test_exit_while_waiting_for_approval(cli, model, workspace):
    model.script = [WRITE]
    drive(cli, answer_approval("", wait_done=False))  # 确认框出现后直接退出界面
    assert not (workspace / "a.txt").exists()


def test_exit_word_quits(cli):
    out = RecordingOutput()
    with create_pipe_input() as pipe:
        ui = FixedInputUI(cli, input=pipe, output=out)
        threading.Thread(target=lambda: (ui._started.wait(10), pipe.send_text("/exit\r")), daemon=True).start()
        ui.run()  # 不退出的话测试会超时
    assert "再见" in cli.console.file.getvalue()


def test_tool_output_rolling_window_cr_ansi_and_clear(cli):
    """动态区实时输出：保留最近 5 行、正确处理 \\r 覆盖、保留 ANSI 颜色，并在 end_stream 时收起。"""
    ui = FixedInputUI(cli, output=RecordingOutput())
    ui.append_tool_output("c1", "\x1b[32mline1\x1b[0m\nline2\nline3\nline4\nline5\nline6\nline7\n")
    lines = ui._tool_output_lines()
    assert len(lines) == 5
    plain_lines = [ANSI_RE.sub("", ln) for ln in lines]
    assert plain_lines == ["  │ line3", "  │ line4", "  │ line5", "  │ line6", "  │ line7"]

    # \r 覆盖当前行（进度条模式）与保留 ANSI 颜色
    ui.append_tool_output("c2", "progress 10%\r")
    assert [ANSI_RE.sub("", ln) for ln in ui._tool_output_lines()] == ["  │ progress 10%"]
    ui.append_tool_output("c2", "\x1b[33mprogress 50%\x1b[0m\r")
    assert "\x1b[33mprogress 50%\x1b[0m" in ui._tool_output_lines()[0]
    assert [ANSI_RE.sub("", ln) for ln in ui._tool_output_lines()] == ["  │ progress 50%"]
    ui.append_tool_output("c2", "done\n")
    assert [ANSI_RE.sub("", ln) for ln in ui._tool_output_lines()] == ["  │ done"]

    # 结束后立刻收起
    ui.end_stream()
    assert ui._tool_output_lines() == []


def test_footer_shows_shell_cwd_and_resets_on_new_session(cli, model, workspace):
    """run_shell cd 进子目录后状态栏显示 Shell: sub，/new 后重置并隐藏。"""
    if cli.rt.tool_ctx.shell_spec.kind == "cmd":
        pytest.skip("cmd.exe 不支持工作目录保持")
    (workspace / "sub").mkdir()
    model.script = [tool_call("run_shell", {"command": "cd sub", "description": "进入子目录"}), "已切换"]
    seen = {}

    def check_after_cd(ui, pipe):
        assert wait_for(lambda: "Shell: sub" in plain(ui._footer_fragments()))
        seen["after_cd"] = plain(ui._footer_fragments())

    def check_after_new(ui, pipe):
        assert wait_for(lambda: "Shell:" not in plain(ui._footer_fragments()))
        seen["after_new"] = plain(ui._footer_fragments())

    text = drive(cli, send("进子目录", 1), check_after_cd, send("/new", 2), check_after_new)
    assert "进入子目录" in text
    assert "Shell: sub" in seen["after_cd"]
    assert "Shell:" not in seen["after_new"]


def test_background_count_updates_while_idle_and_survives_new_session(cli, model, workspace):
    gate = workspace / "finish-background"
    script = (
        "import pathlib, time\n"
        "print('ready', flush=True)\n"
        f"while not pathlib.Path({gate.as_posix()!r}).exists(): time.sleep(0.02)\n"
    )
    kind = cli.rt.tool_ctx.shell_spec.kind
    model.script = [tool_calls(
        ("run_shell", {"command": _py_exec(kind, script), "run_in_background": True}, "bg-start-1"),
        ("run_shell", {"command": _py_exec(kind, "import time; time.sleep(60)"),
                       "run_in_background": True}, "bg-start-2"),
    ), "两个任务已启动"]

    def check_two(ui, pipe):
        first = cli.rt.tool_ctx.background.list_tasks()[0]
        assert "ready" in _wait_for_file(first.log_path)
        assert wait_for(lambda: not ui.running and ui.footer_state.background_count == 2)
        assert "后台任务 2" in plain(ui._footer_fragments())

    def finish_while_idle(ui, pipe):
        assert wait_for(lambda: not ui.running and ui.footer_state.background_count == 1)
        calls = len(model.calls)
        assert not ui.hint
        gate.write_text("done", encoding="utf-8")
        assert wait_for(lambda: ui.footer_state.background_count == 0)
        assert "后台任务" not in plain(ui._footer_fragments())
        assert len(model.calls) == calls
        assert not ui.running

    drive(cli, send("启动后台任务", 1), check_two, send("/new", 2), check_two,
          send("/tasks kill bg-2", 3), finish_while_idle)


@pytest.mark.parametrize("keys", ["/exit\r", "\x03\x03", "\x04"], ids=["exit-command", "ctrl-c-twice", "ctrl-d"])
def test_main_tui_exit_cleans_background(cli, monkeypatch, keys):
    run = next(t for t in cli.rt.tools if t.name == "run_shell")
    command = _py_exec(cli.rt.tool_ctx.shell_spec.kind, "import time; time.sleep(60)")
    run.invoke({"command": command, "run_in_background": True})
    info = cli.rt.tool_ctx.background.list_tasks()[0]

    def exit_with_keys(ui, pipe):
        pipe.send_text(keys)
        assert wait_for(lambda: ui.exiting)

    monkeypatch.setattr(cli_mod, "load_settings", lambda *a, **kw: cli.settings)
    monkeypatch.setattr(cli_mod, "setup_logging", lambda settings: None)
    monkeypatch.setattr(cli_mod, "_create_runtime", lambda *a: cli.rt)
    monkeypatch.setattr(AgentCLI, "loop", lambda self: drive(self, exit_with_keys))
    assert cli_mod.main([]) == 0
    assert cli.rt.tool_ctx.background.running_count() == 0
    assert _wait_pid_dead(info.pid)


# ---------------- 任务清单与用户问题 ----------------
QUESTION = {
    "question": "采用哪种方案？",
    "options": [{"label": "方案甲", "description": "保留现有配置"},
                {"label": "方案乙", "description": "使用新的配置"}],
}


def test_todo_region_orders_limits_and_never_queries_checkpoint(cli, monkeypatch):
    ui = FixedInputUI(cli, output=RecordingOutput())
    todos = [{"content": f"任务{i}", "status": "pending"} for i in range(8)]
    todos[1]["status"] = "completed"
    todos[7]["status"] = "in_progress"
    ui.update_todos(todos)
    monkeypatch.setattr(cli.rt, "state", lambda: pytest.fail("绘制时不应读取 checkpoint"))

    lines = [plain(line) for line in ui._todo_lines()]
    assert len(lines) == 7 and "◐ 任务7" in lines[0]
    assert [line.strip() for line in lines[1:6]] == [f"☐ 任务{i}" for i in (0, 2, 3, 4, 5)]
    assert "还有 2 项" in lines[-1] and "/todos" in lines[-1]
    ui.update_todos([])
    assert ui._todo_lines() == []


def test_todos_update_during_turn_and_completed_hide_on_next_user_message(cli, model):
    ready, finish = threading.Event(), threading.Event()
    tasks = [{"content": "工具节点实时更新", "status": "in_progress"}]
    completed = [{"content": "工具节点实时更新", "status": "completed"}]

    def pause(messages):
        ready.set()
        assert finish.wait(10)
        return tool_call("todo_write", {"todos": completed})

    model.script = [tool_call("todo_write", {"todos": tasks}), pause, "本轮已完成", "下一轮"]
    cli.settings.cli.show_tool_calls = False

    def inspect_in_progress(ui, pipe):
        pipe.send_text("开始任务\r")
        assert ready.wait(10)
        assert wait_for(lambda: ui.todos == tasks)
        assert "◐ 工具节点实时更新" in plain(ui._join_lines(ui._todo_lines()))
        finish.set()
        assert ui.wait_idle(1)
        assert wait_for(lambda: ui.todos == completed and not ui.running)
        assert "☑" in plain(ui._join_lines(ui._todo_lines()))

    def check_command_keeps_completed(ui, pipe):
        assert not ui._todos_hidden
        assert "☑" in plain(ui._join_lines(ui._todo_lines()))

    def check_next_turn_hides(ui, pipe):
        assert wait_for(lambda: ui._todos_hidden)
        assert ui._todo_lines() == []
        assert cli.rt.todos() == completed

    text = drive(cli, inspect_in_progress, send("/todos", 2), check_command_keeps_completed,
                 send("继续", 3), check_next_turn_hides)
    assert "工具节点实时更新" in text and "已完成" in text


def test_todos_initial_resume_new_and_clear_snapshots(cli, model):
    tasks = [{"content": "恢复的任务", "status": "pending"}]
    cli.rt.graph.update_state(cli.rt.run_config(), {"todos": tasks}, as_node="tools")
    session_id = cli.rt.thread_id
    cli.rt.store.touch(session_id, "任务会话", cli.rt.model_name)
    model.script = [tool_call("todo_write", {"todos": []}), "已清空"]

    def check_saved(ui, pipe):
        assert wait_for(lambda: ui.todos == tasks)
        assert not ui._todos_hidden

    def check_empty(ui, pipe):
        assert wait_for(lambda: ui.todos == [])
        assert ui._todo_lines() == []

    drive(cli, check_saved, send("/new", 1), check_empty,
          send(f"/resume {session_id}", 2), check_saved, send("清空任务", 3), check_empty)


@pytest.mark.parametrize("keys,selected,text", [
    ("\r", ["方案甲"], ""),
    ("2", ["方案乙"], ""),
    ("\x1b[B\r", ["方案乙"], ""),
    ("3其他方案2026\r", [], "其他方案2026"),
    ("\x1b[B\x1b[B\r2026\r", [], "2026"),
    ("3\x1b[A\r", ["方案乙"], ""),
])
def test_question_single_choice_arrows_numbers_and_other(cli, model, keys, selected, text):
    from langchain_core.messages import ToolMessage

    model.script = [tool_call("ask_user", QUESTION, "question"), "按照回答继续"]
    cli.rt.approval.enabled = False

    def answer(ui, pipe):
        pipe.send_text("开始提问\r")
        assert wait_for(lambda: ui.question is not None)
        lines = plain(ui._join_lines(ui._interaction_lines()))
        assert "采用哪种方案" in lines and "保留现有配置" in lines and "其他（自己输入）" in lines
        future = ui.question.future
        pipe.send_text(keys)
        assert ui.wait_idle(1)
        assert wait_for(lambda: ui.question is None)
        assert future.done() and not ui._waiting

    result = drive(cli, answer)
    answer_message = next(m for m in cli.rt.messages() if isinstance(m, ToolMessage) and m.name == "ask_user")
    assert json.loads(answer_message.content) == {"selected": selected, "text": text}
    assert answer_message.status == "success" and "按照回答继续" in result


@pytest.mark.parametrize("keys,selected,text", [
    ("21\r", ["方案甲", "方案乙"], ""),
    ("\x1b[B \x1b[A \r", ["方案甲", "方案乙"], ""),
    ("13补充说明\r", ["方案甲"], "补充说明"),
    ("3自定义组合\r", [], "自定义组合"),
])
def test_question_multi_select_and_free_text(cli, model, keys, selected, text):
    from langchain_core.messages import ToolMessage

    model.script = [tool_call("ask_user", {**QUESTION, "multi_select": True}, "question"), "已选择"]

    def answer(ui, pipe):
        pipe.send_text("多选\r")
        assert wait_for(lambda: ui.question is not None)
        pipe.send_text("\r")
        assert wait_for(lambda: "至少选择" in ui.hint)
        assert ui.question is not None
        pipe.send_text(keys)
        assert ui.wait_idle(1)

    drive(cli, answer)
    message = next(m for m in cli.rt.messages() if isinstance(m, ToolMessage) and m.name == "ask_user")
    assert json.loads(message.content) == {"selected": selected, "text": text}


@pytest.mark.parametrize("keys,cancelled", [("2", False), ("\x1b", True), ("\x03", True)])
def test_question_restores_draft_on_submit_or_cancel(cli, model, keys, cancelled):
    gate = threading.Event()

    def slow(messages):
        assert gate.wait(10)
        return tool_call("ask_user", QUESTION, "question")

    model.script = [slow, "已回答"]

    def check(ui, pipe):
        pipe.send_text("提问\r草稿内容")
        assert wait_for(lambda: ui.buffer.text == "草稿内容")
        draft = ui.buffer.document
        gate.set()
        assert wait_for(lambda: ui.question is not None)
        assert ui.buffer.text == ""
        future = ui.question.future
        pipe.send_text(keys)
        assert ui.wait_idle(1)
        assert wait_for(lambda: ui.buffer.document == draft)
        assert future.done() and ui.question is None and not ui._waiting

    text = drive(cli, check)
    assert ("已中断本轮回答" in text) is cancelled
    assert cli.rt.pending_interrupts() == []
    assert cli.rt.repair_dangling_tool_calls() == 0


def test_mixed_questions_and_approval_restore_draft_and_execute_once(cli, model, workspace):
    gate = threading.Event()

    def calls(messages):
        assert gate.wait(10)
        return tool_calls(
            ("ask_user", QUESTION, "first-question"),
            ("write_file", {"path": "approved.txt", "content": "只写一次"}, "write"),
            ("ask_user", {**QUESTION, "multi_select": True}, "second-question"),
        )

    model.script = [calls, "已按两个回答执行"]

    def answer(ui, pipe):
        pipe.send_text("完整流程\r保留的草稿")
        assert wait_for(lambda: ui.buffer.text == "保留的草稿")
        gate.set()
        assert wait_for(lambda: ui.question is not None)
        first = ui.question.future
        pipe.send_text("1")
        assert wait_for(lambda: ui.approval is not None)
        assert first.done() and ui.buffer.text == ""
        pipe.send_text("1")
        assert wait_for(lambda: ui.question is not None and ui.question.future is not first)
        assert not (workspace / "approved.txt").exists()
        pipe.send_text("21\r")
        assert ui.wait_idle(1)
        assert wait_for(lambda: ui.buffer.text == "保留的草稿")
        assert not ui._waiting

    text = drive(cli, answer)
    assert (workspace / "approved.txt").read_text(encoding="utf-8") == "只写一次"
    assert "已按两个回答执行" in text and len(model.calls) == 2


@pytest.mark.parametrize("exit_mode", ["command", "ctrl-d", "ctrl-c-twice", "request", "app-end"])
def test_exit_while_waiting_for_question_releases_worker(cli, model, workspace, exit_mode):
    from langchain_core.messages import ToolMessage

    model.script = [tool_calls(
        ("ask_user", QUESTION, "question"),
        ("write_file", {"path": "never.txt", "content": "未执行"}, "write"),
    )]
    seen = {}

    def close(ui, pipe):
        pipe.send_text("需要决策\r")
        assert wait_for(lambda: ui.question is not None)
        seen["ui"], seen["future"] = ui, ui.question.future
        if exit_mode == "command":
            pipe.send_text("/exit\r")
        elif exit_mode == "ctrl-d":
            pipe.send_text("\x04")
        elif exit_mode == "ctrl-c-twice":
            pipe.send_text("\x03\x03")
        elif exit_mode == "app-end":
            ui.call(ui.app.exit)
        else:
            ui.call(ui.request_exit)
        assert wait_for(lambda: seen["future"].done())

    drive(cli, close)
    ui = seen["ui"]
    assert not ui.worker.is_alive() and not ui._waiting and ui.question is None
    assert not (workspace / "never.txt").exists()
    messages = [m for m in cli.rt.messages() if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in messages] == ["question", "write"]
    assert json.loads(messages[0].content)["text"] == "用户未回答"
    assert all(message.status == "error" for message in messages)
    assert cli.rt.pending_interrupts() == []


@pytest.mark.parametrize("rows,columns", [(30, 100), (12, 32), (7, 20)])
def test_question_todos_shell_queue_and_stream_fit_terminal(cli, rows, columns):
    import concurrent.futures

    ui = FixedInputUI(cli, output=RecordingOutput(rows=rows, columns=columns))
    ui.update_todos([{"content": "任务描述很长" * 10, "status": "pending"} for _ in range(9)])
    ui.feed("text", "流式回答\n" * 40)
    ui.append_tool_output("shell", "Shell 输出\n" * 8)
    ui.pending.extend(["排队消息" * 20] * 4)
    ui.buffer.document = Document("草稿")
    future = concurrent.futures.Future()
    ui._open_question({**QUESTION, "multi_select": True}, future)
    regions = ui._region_heights()
    assert sum(regions.values()) + ui._input_height() + 3 <= rows
    assert ui._interaction_lines()
    assert regions["interaction"] == len(ui._interaction_lines())
    for line in [*ui._todo_lines(), *ui._interaction_lines()]:
        assert get_cwidth(plain(line)) <= columns
    if rows == 30:
        assert all(regions[name] for name in ("stream", "tool_output", "interaction", "queued", "todos"))
    else:
        assert regions["todos"] < 7
    ui.move_question_choice(2)
    assert "其他" in plain(ui._join_lines(ui._interaction_lines()))
    ui.buffer.document = Document("多行回答\n" * 12)
    assert ui._interaction_lines()
    assert sum(ui._region_heights().values()) + ui._input_height() + 3 <= rows
    ui.cancel_question()
    assert future.done() and ui.buffer.text == "草稿"


@pytest.mark.parametrize("rows,columns", [(30, 100), (12, 32), (7, 20)])
def test_long_web_url_approval_and_call_wrap_without_breaking_input(cli, model, monkeypatch, rows, columns):
    url = "https://example.com/" + "x" * 2050 + "?END"
    requested = []

    def fetch(url, **kwargs):
        requested.append(url)
        return FetchResult(url, content_type="text/plain", text="文档正文")

    monkeypatch.setattr("mimir.tools.web.fetch_url", fetch)
    model.script = [tool_call("web_fetch", {"url": url}, "web"), "文档已读取"]

    def approve(ui, pipe):
        pipe.send_text("读取文档\r")
        assert wait_for(lambda: ui.approval is not None)
        assert requested == []
        assert sum(ui._region_heights().values()) + ui._input_height() + 3 <= rows
        pipe.send_text("1")
        assert ui.wait_idle(1)
        assert wait_for(lambda: ui.approval is None and not ui.running)
        pipe.send_text("保留草稿")
        assert wait_for(lambda: ui.buffer.text == "保留草稿")
        assert sum(ui._region_heights().values()) + ui._input_height() + 3 <= rows

    text = drive(cli, approve, output=RecordingOutput(rows=rows, columns=columns))
    assert requested == [url] and "文档已读取" in text
    assert url in "".join(text.split())


@pytest.mark.parametrize("interrupt", [False, True], ids=["continue-and-question", "interrupt-shell"])
def test_live_shell_with_todos_queue_and_narrow_question(cli, model, workspace, interrupt):
    gate = workspace / "finish-shell"
    script = (
        "import pathlib, time\n"
        "print('LIVE_SHELL', flush=True)\n"
        f"while not pathlib.Path({gate.as_posix()!r}).exists(): time.sleep(0.02)\n"
    )
    tasks = [{"content": "运行命令并回答问题", "status": "in_progress"}]
    completed = [{**tasks[0], "status": "completed"}]
    model.script = [
        tool_call("todo_write", {"todos": tasks}),
        tool_call("run_shell", {"command": _py_exec(cli.rt.tool_ctx.shell_spec.kind, script)}, "live-shell"),
        tool_call("ask_user", QUESTION, "question"),
        tool_call("todo_write", {"todos": completed}),
        "任务结束", "排队消息已执行",
    ]

    def interact(ui, pipe):
        pipe.send_text("执行任务\r")
        assert wait_for(lambda: "LIVE_SHELL" in "".join(ui._tool_output_lines()))
        assert ui.todos == tasks
        if interrupt:
            pipe.send_text("\x1b")
            assert ui.wait_idle(1)
            assert wait_for(lambda: not ui.running)
            assert ui.question is None and ui._tool_output_lines() == []
        else:
            pipe.send_text("后续消息\r")
            assert wait_for(lambda: len(ui.pending) == 1)
            assert ui._todo_lines() and "LIVE_SHELL" in "".join(ui._tool_output_lines())
            gate.write_text("结束命令", encoding="utf-8")
            assert wait_for(lambda: ui.question is not None)
            assert ui._interaction_lines() and ui.pending
            assert sum(ui._region_heights().values()) + ui._input_height() + 3 <= 12
            pipe.send_text("2")
            assert ui.wait_idle(2)
            assert wait_for(lambda: ui.question is None and not ui.running)

    text = drive(cli, interact, output=RecordingOutput(rows=12, columns=32))
    if interrupt:
        assert "已中断本轮回答" in text and cli.rt.todos() == tasks
        assert len(model.calls) == 2
    else:
        assert cli.rt.todos() == completed
        assert "任务结束" in text and "排队消息已执行" in text


def test_cli_loop_keeps_question_interaction_enabled(cli, model, monkeypatch):
    model.script = [tool_call("ask_user", QUESTION), "回答已收到"]
    cli.session = object()
    output = RecordingOutput()
    errors = []
    with create_pipe_input() as pipe:
        def build_ui(app):
            ui = FixedInputUI(app, input=pipe, output=output)

            def answer():
                try:
                    assert ui._started.wait(10)
                    pipe.send_text("提问\r")
                    assert wait_for(lambda: ui.question is not None)
                    pipe.send_text("1")
                    assert ui.wait_idle(1)
                except BaseException as exc:
                    errors.append(exc)
                finally:
                    ui.exit_threadsafe()

            threading.Thread(target=answer, daemon=True).start()
            return ui

        monkeypatch.setattr("mimir.tui.FixedInputUI", build_ui)
        cli.loop()
    assert not errors
    assert "回答已收到" in output.text() and cli.allow_questions is True


def test_tui_in_chat_provider_add_and_grouped_model_selector(cli, monkeypatch):
    """在 FixedInputUI 对话中通过真实按键完成 /provider add 热重载，再用 /model 方向键切换模型和推理强度。"""
    from mimir import onboarding_ui
    from mimir import select as select_mod
    from mimir.providers import provider_env_key

    monkeypatch.setattr(onboarding_ui, "list_models", lambda *a, **kw: ["deepseek-chat", "gpt-5"])
    monkeypatch.delenv(provider_env_key("中转站A"), raising=False)

    created_wizards: list[onboarding_ui.OnboardingUI] = []
    orig_cls = onboarding_ui.OnboardingUI

    def spy_wizard(*args, **kwargs):
        inst = orig_cls(*args, **kwargs)
        created_wizards.append(inst)
        return inst

    monkeypatch.setattr(onboarding_ui, "OnboardingUI", spy_wizard)

    created_selector_apps = []
    orig_app_cls = select_mod.Application

    def spy_selector_app(*args, **kwargs):
        app = orig_app_cls(*args, **kwargs)
        created_selector_apps.append(app)
        return app

    monkeypatch.setattr(select_mod, "Application", spy_selector_app)

    def add_and_switch(ui, pipe):
        # 1. 对话内输入 /provider add，等首帧渲染完成再输入，避免 pre_run 与 input.attach 竞态
        pipe.send_text("/provider add\r")
        assert wait_for(
            lambda: bool(created_wizards) and created_wizards[0].app.renderer.last_rendered_screen is not None,
        )
        wiz = created_wizards[0]
        pipe.send_text("中转站A\r")
        assert wait_for(lambda: wiz.step == "url")
        pipe.send_text("https://relay.example.com/v1\r")
        assert wait_for(lambda: wiz.step == "key")
        pipe.send_text("sk-tui-secret\r")
        assert wait_for(lambda: wiz.step == "protocol")
        pipe.send_text("\r")
        assert wait_for(lambda: wiz.step == "models")
        pipe.send_text(" \t")
        assert wait_for(lambda: wiz.step == "switch")
        pipe.send_text("\r")  # 保持当前模型 m1
        assert wait_for(lambda: wiz.step == "confirm")
        pipe.send_text("\r")
        assert ui.wait_idle(1)
        assert cli.rt.model_name == "m1"
        assert "deepseek-chat" in cli.settings.models

        # 2. 输入 /model：分组为 [中转站A: deepseek-chat, 未分组: m1]，初始光标在 m1，
        # 上移到 deepseek-chat，右移两次 off->low->medium，回车确认
        pipe.send_text("/model\r")
        assert wait_for(
            lambda: (
                len(created_selector_apps) >= 1
                and created_selector_apps[0].is_running
                and created_selector_apps[0].renderer.last_rendered_screen is not None
            ),
        )
        pipe.send_text("\x1b[A\x1b[C\x1b[C\r")
        assert ui.wait_idle(2)
        assert cli.rt.model_name == "deepseek-chat"
        assert cli.rt.reasoning_level == "medium"
        assert wait_for(lambda: "deepseek-chat · 推理 medium" in plain(ui._footer_fragments()))

        # 3. 在分组模型选择器中按 Delete 删除当前模型并回退到 m1
        pipe.send_text("/model\r")
        assert wait_for(
            lambda: (
                len(created_selector_apps) >= 2
                and created_selector_apps[1].is_running
                and created_selector_apps[1].renderer.last_rendered_screen is not None
            ),
        )
        pipe.send_text("\x1b[3~")
        assert ui.wait_idle(2)
        assert cli.rt.model_name == "m1"
        assert "deepseek-chat" not in cli.settings.models

    text = drive(cli, add_and_switch)
    assert "已添加提供商 中转站A" in text
    assert "已切换到 deepseek-chat" in text
    assert "已删除模型 deepseek-chat，当前模型：m1" in text
    assert "sk-tui-secret" not in text
