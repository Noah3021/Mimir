"""输入框固定在终端底部的交互界面（参考 Claude Code）。

画面分两块：
- 上面是固定区：说完的内容（用户消息、回答、工具调用、命令输出）打印成普通的终端输出，之后不再改动，
  终端自带的滚动和复制都能用。打印时先擦掉底部的界面，打印完再重画（prompt_toolkit 的 run_in_terminal）。
- 下面是动态区：正在流式输出的内容、等待动画和状态、审批或问题选择框、排队的消息、任务清单、输入框、
  底部状态栏，一直在原地刷新。
  界面不是全屏的：它从光标位置一直铺到终端底部，顶部用一块空白把输入框压在最下面。

线程：
- 主线程跑 prompt_toolkit 的事件循环，负责输入和绘制。界面状态只在这个线程里修改。
- 后台线程按顺序处理提交的消息和命令（回答期间提交的会排队），一轮对话由 TurnRunner 执行。
  它要显示的东西都通过 call() 交给主线程：rich 的输出先写进 _AppWriter，flush 时整段交给主线程打印。
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import functools
import io
import logging
import queue
import threading
import time
from collections import deque
from collections.abc import Awaitable, Callable
from typing import IO, Any, Literal, NamedTuple, cast

from prompt_toolkit.application import Application, run_in_terminal
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.data_structures import Point
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import ANSI, StyleAndTextTuples
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.key_binding.bindings.completion import generate_completions
from prompt_toolkit.layout import ConditionalContainer, Float, FloatContainer, HSplit, Layout, Window
from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.layout.menus import CompletionsMenu
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth
from rich.console import Console, ConsoleDimensions
from rich.padding import Padding
from rich.text import Text

from .cli import EXIT_WORDS, AgentCLI, stream_renderable
from .graph import LOOP_CHOICES
from .plan import PLAN_CHOICES, ExecutionMode, next_mode, plan_panel, plan_result_text
from .sandbox.status import UNSANDBOXED_WARNING
from .subagent_ui import SubagentBrowser
from .turn import THINKING, SubagentProgress
from .usage import Usage, fmt_tokens, summarize

logger = logging.getLogger("mimir")

SPINNER = "·✢✳✻✽✻✳✢"
HINT = "/help 查看命令 · ← 选择子智能体 · Esc+Enter 换行 · Esc 中断回答 · Shift+Tab 切换模式 · 连按两次 Ctrl+C 退出"
INTERRUPTING = "正在中断…（当前步骤结束后停止）"

STYLE = Style.from_dict({
    "rule": "#5f5f5f",
    "prompt": "bold ansicyan",
    "dim": "#7a7a7a",
    "spinner": "bold #00afff",
    "status": "#00afff",
    "queued": "#8a8a8a",
    "approval": "#8a8a8a",
    "approval-off": "ansiyellow",
    "accept-edits-mode": "bold #5faf5f",
    "plan-mode": "bold #00afff",
    "ctx-low": "#8a8a8a",
    "ctx-mid": "ansiyellow",
    "ctx-high": "ansired",
    "ctx-empty": "#444444",
    "cache-high": "#5fafaf",
    "cache-mid": "#bcbcbc",
    "cache-low": "ansiyellow",
    "approval-title": "bold ansiyellow",
    "approval-unsandboxed": "bold ansired",
    "choice": "#bcbcbc",
    "choice-selected": "bold #00afff",
})

# 危险操作确认的选项：(显示文字, 是否允许, 是否本次运行始终允许该工具)
APPROVAL_CHOICES = (
    ("允许", True, False),
    ("本次运行始终允许 {tool}", True, True),
    ("拒绝", False, False),
)


def context_bar(usage: tuple[int, int] | None, width: int = 20) -> StyleAndTextTuples:
    """上下文用量进度条：上下文 ███████░░░░░ 34% · 43.5k/128k。

    usage 是 (已用 token, 上下文窗口)，还没调用过模型时为 None。占用低于 50% 灰色，50%~80% 黄色，更高红色。
    """
    if not usage or usage[1] <= 0:
        return [("class:dim", "上下文 —")]
    used, window = usage
    ratio = used / window
    filled = max(0, min(width, round(ratio * width)))
    level = "low" if ratio < 0.5 else "mid" if ratio < 0.8 else "high"
    return [
        ("class:dim", "上下文 "),
        (f"class:ctx-{level}", "█" * filled),
        ("class:ctx-empty", "░" * (width - filled)),
        ("class:dim", f" {ratio:.0%} · {fmt_tokens(used)}/{fmt_tokens(window)}"),
    ]


def cache_text(session: Usage | None) -> StyleAndTextTuples:
    """整个会话累计的缓存命中：缓存 75% · 命中 1.2k。还没调用过时为“缓存 —”。

    命中率 ≥60% 青色，30%~60% 浅灰，更低黄色。累计值比只看最后一次调用稳，不会在 0% 和高值之间跳。
    """
    if session is None or session.input <= 0:
        return [("class:dim", "缓存 —")]
    rate = session.cache_rate
    level = "high" if rate >= 0.6 else "mid" if rate >= 0.3 else "low"
    return [("class:dim", "缓存 "), (f"class:cache-{level}", f"{rate:.0%}"),
            ("class:dim", f" · 命中 {fmt_tokens(session.cache_read)}")]


# 底部状态栏数据：审批、上下文、会话用量、Shell 子目录、后台任务数、当前模型、推理强度与运行模式
class FooterState(NamedTuple):
    approval_enabled: bool
    context: tuple[int, int] | None
    session: Usage | None
    shell_cwd: str | None = None
    background_count: int = 0
    model: str = ""
    reasoning: str = ""
    mode: str = ""


TOOL_OUTPUT_MAX_LINES = 5
TODO_MAX_ITEMS = 6
SUBAGENT_MAX_LINES = 4


class _Approval:
    """底部正在等待的一次危险操作确认。future 的结果是 (决定, 是否始终允许)，由后台线程等待。"""

    __slots__ = ("tool", "allow_key", "suggested_rule", "subagent", "future", "selected", "unsandboxed")

    def __init__(self, value: dict, future: concurrent.futures.Future):
        self.tool, self.future, self.selected = str(value.get("tool", "?")), future, 0
        self.allow_key = str(value.get("approval_key") or self.tool)
        self.suggested_rule = str(value.get("suggested_rule") or "").strip()
        self.subagent = value.get("subagent")
        self.unsandboxed = value.get("unsandboxed", False)

    def choices(self) -> list[tuple[str, dict[str, Any], bool]]:
        if self.unsandboxed:
            return [("仅允许本次沙箱外执行", {"approved": True}, False), ("拒绝", {"approved": False}, False)]
        items: list[tuple[str, dict[str, Any], bool]] = [
            ("允许", {"approved": True}, False),
            (f"本次运行始终允许 {self.allow_key}", {"approved": True}, True),
        ]
        if self.suggested_rule:
            items.append((
                f"本项目始终允许 {self.suggested_rule}",
                {"approved": True, "project_rule": self.suggested_rule},
                False,
            ))
        items.append(("拒绝", {"approved": False}, False))
        return items


class _PlanReview:
    """底部正在等待的一次实施计划审批。future 的结果是计划决策字典或 None（取消）。"""

    __slots__ = ("title", "future", "selected")

    def __init__(self, value: dict, future: concurrent.futures.Future):
        self.title = str(value.get("title") or "实施方案").strip()
        self.future = future
        self.selected = 0


class _LoopReview:
    """底部正在等待的一次死循环拦截确认。future 的结果是决策字典或 None（中断）。"""

    __slots__ = ("tool", "count", "future", "selected")

    def __init__(self, value: dict, future: concurrent.futures.Future):
        self.tool = str(value.get("tool") or "?")
        self.count = int(value.get("count") or 0)
        self.future = future
        self.selected = 0


class _Question:
    """底部正在等待的问题，勾选项按原选项序号保存。"""

    def __init__(self, value: dict, future: concurrent.futures.Future):
        self.value, self.future = value, future
        self.selected = 0
        self.checked: set[int] = set()
        self.other_input = False


def approval_result_text(decision: dict, always: bool, tool: str, interrupted: bool = False) -> Text:
    """确认结果，接在确认详情下面打印到消息区。"""
    if interrupted:
        return Text("  └ 已中断", style="yellow")
    if decision.get("approved"):
        project_rule = str(decision.get("project_rule") or "").strip()
        if project_rule:
            return Text(f"  └ 已允许（已将 {project_rule} 写入 .mimir/settings.local.yaml）", style="green")
        return Text("  └ 已允许" + (f"（本次运行不再询问 {tool}）" if always else ""), style="green")
    feedback = decision.get("feedback")
    return Text("  └ 已拒绝" + (f"，反馈：{feedback}" if feedback else ""), style="red")


class _Segment:
    """动态区里的一段流式内容（思考过程或正文），缓存渲染结果。"""

    __slots__ = ("mode", "buf", "_key", "_lines")

    def __init__(self, mode: str):
        self.mode, self.buf = mode, ""
        self._key: tuple[int, int] | None = None
        self._lines: list[str] = []


class _AppWriter(io.TextIOBase):
    """给 rich Console 用的输出文件：攒下一次 print 的内容，flush 时交给界面线程打印到输入框上方。"""

    encoding = "utf-8"

    def __init__(self, ui: FixedInputUI):
        super().__init__()
        self.ui = ui
        self._parts: list[str] = []
        self._lock = threading.Lock()

    def writable(self) -> bool:
        return True

    def isatty(self) -> bool:
        return True

    def write(self, s: str) -> int:
        with self._lock:
            self._parts.append(s)
        return len(s)

    def flush(self) -> None:
        with self._lock:
            text = "".join(self._parts)
            self._parts.clear()
        if text:
            self.ui.call(lambda: self.ui.print_ansi(text))


class _TuiConsole(Console):
    """界面运行期间 AgentCLI 使用的 Console：输出打印到输入框上方，宽度跟随终端，input 暂停界面后再读。"""

    def __init__(self, ui: FixedInputUI, **kw: Any):
        self._ui = ui  # 先设置：Console.__init__ 里可能就会读 size
        super().__init__(file=cast(IO[str], _AppWriter(ui)), **kw)

    @property
    def size(self) -> ConsoleDimensions:
        cols, rows = self._ui.term_size()
        return ConsoleDimensions(cols, rows)

    @size.setter
    def size(self, new_size: tuple[int, int]) -> None:  # 尺寸始终跟随终端
        pass

    def input(self, prompt: Any = "", **kw: Any) -> str:
        real = self._ui.real_console
        return self._ui.run_in_terminal_sync(lambda: real.input(prompt, **kw))


class DynamicPrinter:
    """StreamPrinter 的替代：流式内容显示在动态区，一段结束后打印到上方。

    接口和 StreamPrinter 一样（wait / feed / discard / end），由后台线程调用，实际修改在界面线程里进行。
    """

    def __init__(self, ui: FixedInputUI, show_reasoning: bool = True):
        self.ui = ui
        self.show_reasoning = show_reasoning

    def wait(self, msg: str = THINKING) -> None:
        self.ui.call(self.ui.end_stream)
        self.ui.call(lambda: self.ui.set_status(msg))

    def feed(self, kind: str, s: str) -> None:
        if not s or (kind == "reasoning" and not self.show_reasoning):
            return
        self.ui.call(lambda: self.ui.feed(kind, s))

    def tool_output(self, call_id: str, text: str) -> None:
        if not text:
            return
        self.ui.call(lambda: self.ui.append_tool_output(call_id, text))

    def todos_updated(self, todos: list[dict]) -> None:
        snapshot = [dict(item) for item in todos]
        self.ui.call(lambda: self.ui.update_todos(snapshot))

    def subagent_progress(self, progress: SubagentProgress) -> None:
        self.ui.call(lambda: self.ui.update_subagent(progress))

    def mode_changed(self, mode: str) -> None:
        self.ui.call(lambda: self.ui.update_mode(mode))

    def discard(self) -> None:
        self.ui.call(self.ui.discard_stream)

    def end(self) -> None:
        self.ui.call(self.ui.end_stream)


class FixedInputUI:
    def __init__(self, cli: AgentCLI, *, input: Any = None, output: Any = None):  # noqa: A002
        self.cli = cli
        self.real_console: Console = cli.console
        self._input = input
        self._output = output
        cs = self.real_console.color_system
        self.color_system: Literal["auto", "standard", "256", "truecolor", "windows"] | None = (
            "truecolor" if cs == "windows" else cast(
                Literal["auto", "standard", "256", "truecolor", "windows"] | None, cs,
            )
        )  # 输出经 prompt_toolkit 走 VT 序列
        self.loop: asyncio.AbstractEventLoop | None = None
        self._started = threading.Event()
        self._ctx: contextvars.Context | None = None

        # 界面状态（只在界面线程里修改）
        self.current: _Segment | None = None  # 正在流式输出的一段
        self.flushing: list[_Segment] = []  # 已经说完、正在打印到上方的段落（打印完之前仍显示在动态区）
        self._tool_out_id: str | None = None
        self._tool_out_lines: list[str] = []
        self._tool_out_cur = ""
        self._tool_out_cr = False
        self.subagents: dict[str, tuple[SubagentProgress, float]] = {}
        self.pending: deque[str] = deque()  # 排队等待处理的输入
        self.approval: _Approval | None = None  # 正在等待的危险操作确认
        self.question: _Question | None = None
        self.plan_review: _PlanReview | None = None  # 正在等待的实施计划审批
        self.loop_review: _LoopReview | None = None  # 正在等待的死循环拦截确认
        self.todos = [dict(item) for item in cli.rt.todos()]
        self._todos_hidden = False
        self._stash: Document | None = None  # 确认期间输入框用来写反馈，原来没发出去的内容先存起来
        self.status = THINKING
        self.running = False
        self.exiting = False
        self.turn_started = 0.0
        self.hint, self.hint_until = "", 0.0
        self._last_ctrl_c = 0.0
        self.footer_state = self._footer_state()
        self._prints: set[asyncio.Future] = set()
        self.agent_browser: SubagentBrowser | None = None
        self._browser_loading = False
        self._browser_updated = 0.0
        self._deferred_prints: list[tuple[str, Callable[[], None] | None]] = []

        # 后台线程：按顺序处理输入
        self.queue: queue.Queue[str | None] = queue.Queue()
        self.worker = threading.Thread(target=self._work, name="mimir-agent", daemon=True)
        self._cv = threading.Condition()
        self._submitted = 0
        self._outstanding = 0
        self._waiting: set[concurrent.futures.Future] = set()
        self._active_sub_cancel: Callable[[], None] | None = None

        session = cli.session
        self.buffer = Buffer(
            multiline=True,
            history=getattr(session, "history", None) or InMemoryHistory(),
            completer=WordCompleter(cli.completion_words(), ignore_case=True, sentence=True),
            # 只在输入斜杠命令时边输边补全
            complete_while_typing=Condition(
                lambda: (
                    self.question is None and self.plan_review is None
                    and self.loop_review is None and self.buffer.text.startswith("/")
                ),
            ),
        )
        self.input_window = Window(
            BufferControl(self.buffer),
            height=lambda: Dimension.exact(self._input_height()),
            dont_extend_height=True,
            wrap_lines=True,
            get_line_prefix=lambda line, wrap: [("class:prompt", "› ")] if line == 0 and wrap == 0 else [("", "  ")],
        )
        self.browser_control = FormattedTextControl(
            lambda: self.agent_browser.body() if self.agent_browser else [], focusable=True,
            get_cursor_position=lambda: Point(x=0, y=(self.agent_browser.selected
                                                     if self.agent_browser and self.agent_browser.agent_id is None
                                                     else self.agent_browser.cursor if self.agent_browser else 0)),
        )
        self.app: Application = Application(
            layout=Layout(self._layout(), focused_element=self.input_window),
            key_bindings=self._key_bindings(),
            style=STYLE,
            full_screen=False,
            mouse_support=False,
            erase_when_done=True,
            min_redraw_interval=0.05,
            input=input,
            output=output,
        )
        self.app.timeoutlen = 0.3  # Esc 后等多久判断是不是 Esc+Enter
        self.app.ttimeoutlen = 0.05

    # ====================== 运行 ======================
    def run(self) -> None:
        self.cli.banner(hint=HINT)
        old_printer = self.cli.printer
        self.cli.console = _TuiConsole(self, force_terminal=True, color_system=self.color_system,
                                       legacy_windows=False)
        self.cli.printer = DynamicPrinter(self, self.cli.settings.cli.show_reasoning)
        old_approver, self.cli.approver = self.cli.approver, self.ask_approval
        old_questioner, self.cli.questioner = self.cli.questioner, self.ask_question
        old_plan_approver, self.cli.plan_approver = self.cli.plan_approver, self.ask_plan
        old_loop_approver, self.cli.loop_approver = self.cli.loop_approver, self.ask_loop
        old_provider_adder = self.cli.provider_adder
        if self.cli.provider_adder == self.cli._add_provider:
            self.cli.provider_adder = self.run_provider_wizard
        old_model_selector = self.cli.model_selector
        if self.cli.model_selector == self.cli._select_model:
            self.cli.model_selector = self.run_model_selector
        old_removal_selector = self.cli.removal_selector
        if self.cli.removal_selector == self.cli._select_removal:
            self.cli.removal_selector = self.run_removal_selector
        old_choice_selector = self.cli.choice_selector
        if self.cli.choice_selector == self.cli._select_choice:
            self.cli.choice_selector = self.run_choice_selector
        old_mcp_prompt = self.cli.mcp_prompt_fn
        if self.cli.mcp_prompt_fn is None:
            self.cli.mcp_prompt_fn = self.run_mcp_trust_prompt
        try:
            self.app.run(pre_run=self._pre_run)
        finally:
            self.exiting = True
            self.interrupt()
            self.resolve_question(None)
            self.resolve_plan(None)
            self.resolve_loop(None)
            self.resolve_approval({"approved": False})
            self.loop = None
            for f in list(self._waiting):
                if not f.done():
                    f.set_exception(EOFError("界面已退出"))
            self.queue.put(None)
            if self.worker.is_alive():
                self.worker.join(2)
            self.cli.console, self.cli.printer = self.real_console, old_printer
            self.cli.approver, self.cli.questioner = old_approver, old_questioner
            self.cli.plan_approver = old_plan_approver
            self.cli.loop_approver = old_loop_approver
            self.cli.provider_adder = old_provider_adder
            self.cli.model_selector = old_model_selector
            self.cli.removal_selector = old_removal_selector
            self.cli.choice_selector = old_choice_selector
            self.cli.mcp_prompt_fn = old_mcp_prompt
        self.real_console.print("[dim]再见！[/]")

    def _pre_run(self) -> None:
        self.loop = asyncio.get_running_loop()
        self._ctx = contextvars.copy_context()  # 后台线程交过来的回调在界面线程的上下文里执行（get_app 要用）
        self.buffer.load_history_if_not_yet_loaded()
        self.worker.start()
        self.app.create_background_task(self._tick())
        self._started.set()

    def call(self, fn: Callable[[], Any]) -> None:
        """在界面线程里执行 fn 并重画，可以从任何线程调用。界面已退出时忽略。"""
        loop = self.loop
        if loop is None:
            return

        def run() -> None:
            try:
                fn()
            except Exception:
                logger.exception("界面更新失败")
            self.app.invalidate()

        try:
            ctx = self._ctx
            loop.call_soon_threadsafe(run, context=ctx.copy() if ctx is not None else None)
        except RuntimeError:  # 事件循环已关闭
            pass

    def term_size(self) -> tuple[int, int]:
        try:
            size = self.app.output.get_size()
            return max(size.columns, 20), max(size.rows, 5)
        except Exception:
            return 80, 24

    async def _tick(self) -> None:
        """定时刷新动画、提示和后台任务数量。"""
        while True:
            await asyncio.sleep(0.12)
            if self.agent_browser is not None and time.monotonic() - self._browser_updated >= 0.25:
                self._refresh_agent_browser()
            count = self._current_background_count()
            if count != self.footer_state.background_count:
                self.footer_state = self.footer_state._replace(background_count=count)
                self.app.invalidate()
            if self.hint and time.monotonic() >= self.hint_until:
                self.hint = ""
                self.app.invalidate()
            if self.running or self.exiting or self.hint:
                self.app.invalidate()

    # ====================== 打印到上方 ======================
    def print_ansi(self, text: str, done: Callable[[], None] | None = None) -> None:
        """（界面线程）暂时擦掉界面，把 text 打印到上方，再重画界面。按调用顺序依次打印。"""
        if self.agent_browser is not None:
            self._deferred_prints.append((text, done))
            return
        def write() -> None:
            out = self.app.output
            out.write_raw(text.replace("\r\n", "\n").replace("\n", "\r\n"))  # 不依赖终端把 LF 当作换行 + 回车
            out.flush()
            if done is not None:
                done()

        self._track(run_in_terminal(write))

    def run_in_terminal_sync(self, func: Callable[[], Any], *, in_executor: bool = False) -> Any:
        """（后台线程）暂停界面，在终端里执行 func（例如读一行确认输入或子交互界面），返回结果或抛出异常。"""
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self._waiting.add(fut)

        def body() -> None:
            if fut.done():
                return
            try:
                fut.set_result(func())
            except BaseException as e:  # 包括 Ctrl+C 的 KeyboardInterrupt，交给后台线程处理
                fut.set_exception(e)

        self.call(lambda: self._track(run_in_terminal(body, in_executor=in_executor)))
        try:
            return fut.result()
        finally:
            self._waiting.discard(fut)

    def run_provider_wizard(self):
        """（后台线程）暂停聊天界面，在终端中运行添加提供商向导，结束后自动恢复界面。"""
        from .onboarding_ui import OnboardingUI

        def body():
            ui = OnboardingUI(
                self.real_console,
                mode="in_chat",
                current_model=self.cli.rt.model_name,
                workspace=self.cli.settings.tools.workspace,
                config_path=self.cli.settings.config_path,
                input=self._input,
                output=self._output,
            )

            def cancel_wizard() -> None:
                loop = ui._loop
                if loop is not None and not loop.is_closed():
                    try:
                        loop.call_soon_threadsafe(ui._cancel)
                    except RuntimeError:
                        pass

            self._active_sub_cancel = cancel_wizard
            try:
                return ui.run_result()
            finally:
                self._active_sub_cancel = None

        try:
            return self.run_in_terminal_sync(body, in_executor=True)
        except (KeyboardInterrupt, EOFError):
            return None

    def run_model_selector(self, groups):
        """（后台线程）暂停聊天界面，在终端中运行按提供商分组的模型选择器。"""
        from .select import Cancelled, select_grouped_model

        def body():
            try:
                return select_grouped_model(groups, app_input=self._input, app_output=self._output)
            except Cancelled:
                return None

        try:
            return self.run_in_terminal_sync(body, in_executor=True)
        except (KeyboardInterrupt, EOFError):
            return None

    def run_removal_selector(self, title: str, labels: list[str]) -> int | None:
        return self.run_choice_selector(title, labels, default=0)

    def run_choice_selector(self, title: str, labels: list[str], *, default: int = 0) -> int | None:
        from .select import Cancelled, arrow_select

        def body():
            try:
                return arrow_select(title, labels, default=default, app_input=self._input, app_output=self._output)
            except Cancelled:
                return None

        return self.run_in_terminal_sync(body, in_executor=True)

    def run_mcp_trust_prompt(self, spec: Any) -> bool:
        """（后台线程）暂停聊天界面，在终端中运行项目级 stdio MCP 服务信任确认。"""
        from .mcp.config import prompt_trust_server

        def body() -> bool:
            return prompt_trust_server(
                spec,
                console=self.real_console,
                app_input=self._input,
                app_output=self._output,
            )

        try:
            return bool(self.run_in_terminal_sync(body, in_executor=True))
        except (KeyboardInterrupt, EOFError):
            return False

    def open_agent_browser(self) -> None:
        self.agent_browser = SubagentBrowser(self.cli.rt)
        self.app.layout.focus(self.browser_control)
        self._refresh_agent_browser()

    def close_agent_browser(self) -> None:
        self.agent_browser = None
        self.app.layout.focus(self.input_window)
        prints, self._deferred_prints = self._deferred_prints, []
        for text, done in prints:
            self.print_ansi(text, done)

    def _refresh_agent_browser(self) -> None:
        browser = self.agent_browser
        if browser is None or self._browser_loading:
            return
        agent_id = browser.agent_id
        self._browser_loading = True

        def read():
            try:
                snapshot = browser.snapshot(agent_id)
            except Exception:
                logger.exception("读取子智能体界面失败")
                snapshot = None

            def apply():
                self._browser_loading = False
                self._browser_updated = time.monotonic()
                if self.agent_browser is browser and browser.agent_id == agent_id and snapshot is not None:
                    browser.update(snapshot)

            self.call(apply)

        threading.Thread(target=read, name="mimir-subagent-view", daemon=True).start()

    def _track(self, task: Awaitable[Any]) -> None:
        fut = asyncio.ensure_future(task)
        self._prints.add(fut)
        fut.add_done_callback(self._prints.discard)

    def _render_ansi(self, renderable: Any, width: int) -> str:
        c = Console(file=io.StringIO(), force_terminal=True, color_system=self.color_system,
                    width=width, legacy_windows=False)
        c.print(renderable)
        return c.file.getvalue()  # type: ignore[attr-defined]

    # ====================== 流式内容（界面线程） ======================
    def set_status(self, text: str) -> None:
        runner = self.cli._runner
        if runner is not None and runner.cancelled:
            return  # 已经在中断，保持“正在中断”的提示
        self.status = text

    def feed(self, kind: str, s: str) -> None:
        if self.current is None or self.current.mode != kind:
            self.end_stream()
            self.current = _Segment(kind)
        self.current.buf += s

    def append_tool_output(self, call_id: str, text: str) -> None:
        """（界面线程）追加工具实时输出，保留最近 5 行，正确处理 \\r 覆盖与 ANSI 颜色。"""
        if not text:
            return
        if self._tool_out_id != call_id:
            self._tool_out_id = call_id
            self._tool_out_lines.clear()
            self._tool_out_cur = ""
            self._tool_out_cr = False

        data = text.replace("\r\n", "\n")
        parts = data.split("\n")
        for i, part in enumerate(parts):
            if "\r" in part:
                segs = part.split("\r")
                trailing_cr = part.endswith("\r")
                non_empty = [s for s in segs if s]
                if non_empty:
                    # 有新内容覆盖当前行（含首段之前若 _tool_out_cr 已置位，也直接替换）
                    if segs[0] and not self._tool_out_cr and len(non_empty) == 1 and trailing_cr:
                        self._tool_out_cur += segs[0]
                    else:
                        self._tool_out_cur = non_empty[-1]
                self._tool_out_cr = trailing_cr
            elif part:
                if self._tool_out_cr:
                    self._tool_out_cur = part
                    self._tool_out_cr = False
                else:
                    self._tool_out_cur += part

            if i < len(parts) - 1:
                self._tool_out_lines.append(self._tool_out_cur)
                if len(self._tool_out_lines) > TOOL_OUTPUT_MAX_LINES:
                    del self._tool_out_lines[:-TOOL_OUTPUT_MAX_LINES]
                self._tool_out_cur = ""
                self._tool_out_cr = False

    def clear_tool_output(self) -> None:
        """（界面线程）清空动态区里的工具实时输出窗口。"""
        self._tool_out_id = None
        self._tool_out_lines.clear()
        self._tool_out_cur = ""
        self._tool_out_cr = False

    def _tool_output_lines(self) -> list[str]:
        limit = self._region_heights()["tool_output"]
        return self._raw_tool_output_lines()[-limit:] if limit else []

    def _raw_tool_output_lines(self) -> list[str]:
        raw = [*self._tool_out_lines, *([self._tool_out_cur] if self._tool_out_cur else [])]
        if not raw:
            return []
        return [f"\x1b[90m  │ \x1b[0m{line}\x1b[0m" for line in raw[-TOOL_OUTPUT_MAX_LINES:]]

    def _current_shell_cwd(self) -> str | None:
        shell = getattr(getattr(self.cli.rt, "tool_ctx", None), "shell", None)
        if shell is None or shell.is_at_root:
            return None
        return shell.relative_cwd

    def _sync_shell_cwd(self) -> None:
        self.footer_state = self.footer_state._replace(shell_cwd=self._current_shell_cwd())

    def _current_background_count(self) -> int:
        background = getattr(getattr(self.cli.rt, "tool_ctx", None), "background", None)
        return background.running_count() if background is not None else 0

    def end_stream(self) -> None:
        self.clear_tool_output()
        self._sync_shell_cwd()
        seg, self.current = self.current, None
        if seg is None or not seg.buf.strip():
            return
        self.flushing.append(seg)
        text = self._render_ansi(stream_renderable(seg.mode, seg.buf), self.term_size()[0])
        self.print_ansi(text, done=lambda: self.flushing.remove(seg))

    def discard_stream(self) -> None:
        self.clear_tool_output()
        self.current = None

    def _stream_lines(self) -> list[str]:
        width = self.term_size()[0]
        segs = [*self.flushing, *([self.current] if self.current and self.current.buf.strip() else [])]
        lines: list[str] = []
        for seg in segs:
            key = (len(seg.buf), width)
            if seg._key != key:
                seg._lines = self._render_ansi(stream_renderable(seg.mode, seg.buf), width).rstrip("\n").split("\n")
                seg._key = key
            lines.extend(seg._lines)
        limit = self._region_heights()["stream"]
        return lines[-limit:] if limit else []

    def update_todos(self, todos: list[dict]) -> None:
        """（界面线程）保存工具更新或会话切换带来的清单快照。"""
        self.todos = [dict(item) for item in todos]
        self._todos_hidden = False

    def update_mode(self, mode: str) -> None:
        """（界面线程）实时更新底部状态栏的运行模式。"""
        self.footer_state = self.footer_state._replace(approval_enabled=(mode != "auto"), mode=mode)

    def update_subagent(self, progress: SubagentProgress) -> None:
        """（界面线程）更新活跃子任务；同批全部完成时自动收起，保留审批、焦点和输入状态。"""
        if progress.done:
            if progress.call_id in self.subagents:
                started = self.subagents[progress.call_id][1]
                self.subagents[progress.call_id] = (progress, started)
            if all(event.done for event, _ in self.subagents.values()):
                self.subagents.clear()
        else:
            started = self.subagents.get(progress.call_id, (progress, time.monotonic()))[1]
            self.subagents[progress.call_id] = (progress, started)

    def _subagent_lines(self) -> list[StyleAndTextTuples]:
        height = self._region_heights()["subagents"]
        if not height:
            return []
        width = self.term_size()[0]
        entries = list(self.subagents.values())
        visible = height if len(entries) <= height else height - 1
        now = time.monotonic()
        lines: list[StyleAndTextTuples] = []
        for event, started in entries[:visible]:
            elapsed = int(event.elapsed_ms / 1000) if event.done and event.elapsed_ms else int(now - started)
            if event.done:
                icon = "✗" if event.error else "✓"
                style = "class:ctx-high" if event.error else "class:cache-high"
            else:
                icon = "◐"
                style = "class:status"
            head = f"  {icon} [{event.agent} #{event.agent_id}] {event.description} · {event.activity}"
            suffix = f"（第 {event.step} 步 · {elapsed}s）"
            lines.append([(style, self._fit_with_suffix(head, suffix, width))])
        if visible < len(entries):
            lines.append([("class:dim", self._one_line(f"  …另有 {len(entries) - visible} 个子智能体运行中", width))])
        return lines

    @classmethod
    def _fit_with_suffix(cls, head: str, suffix: str, width: int) -> str:
        """窄终端下优先保留末尾（步数与耗时），只截断前面的描述和活动。"""
        suffix_w = get_cwidth(suffix)
        if suffix_w >= width - 4:
            return cls._one_line(head + suffix, width)
        fitted_head = cls._one_line(head, width - suffix_w)
        return cls._one_line(fitted_head + suffix, width)

    @staticmethod
    def _one_line(text: str, width: int) -> str:
        line = Text(text.replace("\n", " ").replace("\r", " ").expandtabs(4))
        line.truncate(max(1, width), overflow="ellipsis")
        return line.plain

    def _input_height(self) -> int:
        columns, rows = self.term_size()
        width = max(1, columns - 2)
        has_modal = (
            self.question is not None or self.approval is not None
            or self.plan_review is not None or self.loop_review is not None
        )
        reserve = min(3, max(1, rows - 4)) if has_modal else 0
        limit = min(10, max(1, rows - 3 - reserve))
        return min(limit, sum(max(1, (get_cwidth(line) + width - 1) // width)
                              for line in self.buffer.document.lines))

    def _region_heights(self) -> dict[str, int]:
        """按实际行数分配一屏空间，优先保留输入和当前问题。"""
        available = max(0, self.term_size()[1] - 3 - self._input_height())
        if self.question is not None:
            interaction = len(self._question_lines(available))
        elif self.plan_review is not None:
            interaction = len(self._plan_lines(available))
        elif self.loop_review is not None:
            interaction = len(self._loop_lines(available))
        else:
            interaction = len(self._approval_lines(available))
        status = int((self.running or self.exiting) and not interaction and available > 0)
        remaining = max(0, available - interaction - status)
        has_stream = bool(self.flushing or (self.current and self.current.buf.strip()))
        tool_lines = len(self._raw_tool_output_lines())
        queued = len(self.pending)
        count = len(self.todos) if not self._todos_hidden else 0
        todo_rows = min(count, TODO_MAX_ITEMS) + int(count > TODO_MAX_ITEMS)
        subagents = min(len(self.subagents), SUBAGENT_MAX_LINES,
                        max(0, remaining - int(has_stream) - int(bool(tool_lines)) - int(bool(queued))
                            - int(bool(todo_rows))))
        remaining -= subagents
        todos = min(todo_rows, max(0, remaining - int(has_stream) - int(bool(tool_lines)) - int(bool(queued))))
        remaining -= todos
        tool_output = min(tool_lines, max(0, remaining - int(has_stream) - int(bool(queued))))
        remaining -= tool_output
        queued = min(queued, max(0, remaining - int(has_stream)))
        remaining -= queued
        return {"stream": remaining if has_stream else 0, "tool_output": tool_output,
                "interaction": interaction, "status": status, "queued": queued, "todos": todos,
                "subagents": subagents}

    def _todo_lines(self) -> list[StyleAndTextTuples]:
        height = self._region_heights()["todos"]
        if not height:
            return []
        width = self.term_size()[0]
        order = {"in_progress": 0, "pending": 1, "completed": 2}
        items = sorted(self.todos, key=lambda item: order[item["status"]])
        visible = min(len(items), TODO_MAX_ITEMS, height)
        if visible < len(items):
            visible = min(visible, height - 1)
        symbols = {"pending": "☐", "in_progress": "◐", "completed": "☑"}
        lines: list[StyleAndTextTuples] = [
            [(
                "class:choice-selected" if item["status"] == "in_progress" else "class:dim",
                self._one_line(f"  {symbols[item['status']]} {item['content']}", width),
            )]
            for item in items[:visible]
        ]
        if visible < len(items):
            lines.append([("class:dim", self._one_line(f"  …还有 {len(items) - visible} 项 · /todos 查看", width))])
        return lines

    @staticmethod
    def _join_lines(lines: list[StyleAndTextTuples]) -> StyleAndTextTuples:
        out: StyleAndTextTuples = []
        for index, line in enumerate(lines):
            if index:
                out.append(("", "\n"))
            out.extend(line)
        return out

    def _approval_lines(self, height: int | None = None) -> list[StyleAndTextTuples]:
        ap = self.approval
        if ap is None:
            return []
        width = self.term_size()[0]
        source = f" [子智能体: {ap.subagent['agent']} · {ap.subagent['description']}]" if ap.subagent else ""
        if ap.unsandboxed:
            title, style = f"{UNSANDBOXED_WARNING}{source}", "class:approval-unsandboxed"
        else:
            title, style = f"⚠ 需要确认{source}：{ap.allow_key}（详情见上方）", "class:approval-title"
        lines: list[StyleAndTextTuples] = [
            [(style, self._one_line(f"  {title}", width))],
        ]
        for index, (label, _, _) in enumerate(ap.choices()):
            selected = index == ap.selected
            text = f"  {'❯' if selected else ' '} {index + 1}. {label}"
            lines.append([("class:choice-selected" if selected else "class:choice", self._one_line(text, width))])
        lines.append([("class:dim", self._one_line(
            "  ↑↓ 选择 · Enter 确认 · 输入内容后回车 = 拒绝并反馈 · Esc 拒绝并中断", width,
        ))])
        if height is not None and len(lines) > height:
            lines = [lines[0], lines[1 + ap.selected], lines[-1]][:height]
        return lines

    def _question_lines(self, height: int | None = None) -> list[StyleAndTextTuples]:
        question = self.question
        if question is None or height == 0:
            return []
        width = self.term_size()[0]
        value = question.value
        multi = value.get("multi_select", False)
        options = [*value["options"], {"label": "其他（自己输入）", "description": "在输入框填写回答"}]
        title = str(value["question"])

        def option_line(index: int, *, compact: bool = False) -> StyleAndTextTuples:
            option = options[index]
            selected = index == question.selected
            check = f"{'☑' if index in question.checked else '☐'} " if multi else ""
            text = f"  {'❯' if selected else ' '} {index + 1}. {check}{option['label']}"
            if compact:
                text += f"：{option['description']}"
            return [("class:choice-selected" if selected else "class:choice", self._one_line(text, width))]

        lines: list[StyleAndTextTuples] = [
            [("class:choice-selected", "  " + line.plain)]
            for line in Text(title).wrap(self.real_console, max(1, width - 2))
        ]
        for index, option in enumerate(options):
            lines.append(option_line(index))
            lines.extend([[("class:dim", "     " + line.plain)]
                          for line in Text(str(option["description"])).wrap(self.real_console, max(1, width - 5))])
        hint = self._one_line("  ↑↓ 移动 · 空格/数字 勾选 · Enter 提交 · Esc 取消" if multi else
                              "  ↑↓ 移动 · 数字/Enter 选择 · Esc 取消", width)
        if question.other_input:
            hint = self._one_line("  输入其他内容后按 Enter 提交 · Esc 取消", width)
        lines.append([("class:dim", hint)])
        if height is None or len(lines) <= height:
            return lines
        if height == 1:
            return [[("class:choice-selected", self._one_line(
                f"{title} · {question.selected + 1}. {options[question.selected]['label']}", width,
            ))]]
        compact: list[StyleAndTextTuples] = [[("class:choice-selected", self._one_line(title, width))]]
        count = min(len(options), height - 1 if height == 2 else height - 2)
        start = min(max(0, question.selected - count // 2), len(options) - count)
        compact.extend(option_line(index, compact=True) for index in range(start, start + count))
        if len(compact) < height:
            compact.append([("class:dim", hint)])
        return compact

    def _plan_lines(self, height: int | None = None) -> list[StyleAndTextTuples]:
        pr = self.plan_review
        if pr is None or height == 0:
            return []
        width = self.term_size()[0]
        lines: list[StyleAndTextTuples] = [
            [("class:plan-mode", self._one_line(f"  ◆ 审批实施计划：{pr.title}（完整方案见上方）", width))],
        ]
        for index, (label, _) in enumerate(PLAN_CHOICES):
            selected = index == pr.selected
            text = f"  {'❯' if selected else ' '} {index + 1}. {label}"
            lines.append([("class:choice-selected" if selected else "class:choice", self._one_line(text, width))])
        lines.append([("class:dim", self._one_line(
            "  ↑↓ 选择 · 1-3/Enter 确认 · 直接输入文字回车 = 提修改意见 · Esc 取消并保持计划模式", width,
        ))])
        if height is not None and len(lines) > height:
            lines = [lines[0], lines[1 + pr.selected], lines[-1]][:height]
        return lines

    def _loop_lines(self, height: int | None = None) -> list[StyleAndTextTuples]:
        lr = self.loop_review
        if lr is None or height == 0:
            return []
        width = self.term_size()[0]
        lines: list[StyleAndTextTuples] = [
            [("class:approval-title", self._one_line(
                f"  ⚠ 检测到重复失败循环：{lr.tool}（已连续失败 {lr.count} 次，详情见上方）", width,
            ))],
        ]
        for index, (label, _) in enumerate(LOOP_CHOICES):
            selected = index == lr.selected
            text = f"  {'❯' if selected else ' '} {index + 1}. {label}"
            lines.append([("class:choice-selected" if selected else "class:choice", self._one_line(text, width))])
        lines.append([("class:dim", self._one_line(
            "  ↑↓ 选择 · 1-2/Enter 确认 · 直接输入文字回车 = 拦截并附指导 · Esc 中断本轮", width,
        ))])
        if height is not None and len(lines) > height:
            lines = [lines[0], lines[1 + lr.selected], lines[-1]][:height]
        return lines

    def _interaction_lines(self) -> list[StyleAndTextTuples]:
        height = self._region_heights()["interaction"]
        if self.question is not None:
            return self._question_lines(height)
        if self.plan_review is not None:
            return self._plan_lines(height)
        if self.loop_review is not None:
            return self._loop_lines(height)
        return self._approval_lines(height)

    # ====================== 布局 ======================
    def _layout(self) -> FloatContainer:
        rule = lambda: Window(char="─", height=1, style="class:rule")  # noqa: E731
        body = HSplit([
            Window(),  # 空白，把下面的内容压到终端底部
            ConditionalContainer(
                Window(FormattedTextControl(lambda: ANSI("\n".join(self._stream_lines()))),
                       height=lambda: Dimension.exact(len(self._stream_lines())), wrap_lines=False),
                filter=Condition(lambda: bool(self._stream_lines())),
            ),
            ConditionalContainer(
                Window(FormattedTextControl(lambda: ANSI("\n".join(self._tool_output_lines()))),
                       height=lambda: Dimension.exact(len(self._tool_output_lines())), wrap_lines=False),
                filter=Condition(lambda: bool(self._tool_output_lines())),
            ),
            ConditionalContainer(
                Window(FormattedTextControl(lambda: self._join_lines(self._subagent_lines())),
                       height=lambda: Dimension.exact(len(self._subagent_lines())), wrap_lines=False),
                filter=Condition(lambda: bool(self._subagent_lines())),
            ),
            ConditionalContainer(
                Window(FormattedTextControl(lambda: self._join_lines(self._interaction_lines())),
                       height=lambda: Dimension.exact(len(self._interaction_lines())), wrap_lines=False),
                filter=Condition(lambda: bool(self._interaction_lines())),
            ),
            ConditionalContainer(Window(FormattedTextControl(self._status_fragments), height=1, wrap_lines=False),
                                 filter=Condition(lambda: bool(self._region_heights()["status"]))),
            ConditionalContainer(Window(FormattedTextControl(self._queued_fragments),
                                        height=lambda: Dimension.exact(self._region_heights()["queued"]),
                                        wrap_lines=False),
                                 filter=Condition(lambda: bool(self._region_heights()["queued"]))),
            ConditionalContainer(
                Window(FormattedTextControl(lambda: self._join_lines(self._todo_lines())),
                       height=lambda: Dimension.exact(len(self._todo_lines())), wrap_lines=False),
                filter=Condition(lambda: bool(self._todo_lines())),
            ),
            rule(),
            self.input_window,
            rule(),
            Window(FormattedTextControl(self._footer_fragments), height=1),
        ])
        browser = HSplit([
            Window(FormattedTextControl(lambda: self.agent_browser.title() if self.agent_browser else []),
                   height=lambda: 2 if self.agent_browser and self.agent_browser.agent_id else 1, wrap_lines=False),
            rule(), Window(self.browser_control, wrap_lines=True), rule(),
            Window(FormattedTextControl(lambda: self.agent_browser.footer() if self.agent_browser else []), height=1),
        ])
        content = HSplit([
            ConditionalContainer(body, filter=Condition(lambda: self.agent_browser is None)),
            ConditionalContainer(browser, filter=Condition(lambda: self.agent_browser is not None)),
        ])
        return FloatContainer(content, floats=[
            Float(xcursor=True, ycursor=True, content=CompletionsMenu(max_height=8, scroll_offset=1)),
        ])

    def _status_fragments(self) -> StyleAndTextTuples:
        if self.exiting:
            return [("class:status", "  正在退出（等待当前步骤结束）…")]
        now = time.monotonic()
        frame = SPINNER[int(now * 8) % len(SPINNER)]
        return [("class:spinner", f"{frame} "), ("class:status", self.status),
                ("class:dim", f"  ({int(now - self.turn_started)}s · Esc 中断)")]

    def _queued_fragments(self) -> StyleAndTextTuples:
        width = self.term_size()[0]
        out: StyleAndTextTuples = []
        limit = self._region_heights()["queued"]
        for i, item in enumerate(list(self.pending)[:limit]):
            if i:
                out.append(("", "\n"))
            first = item.split("\n")[0]
            if i == limit - 1 and len(self.pending) > limit:
                out.append(("class:dim", self._one_line(f"  …还有 {len(self.pending) - i} 条排队消息", width)))
            else:
                out += [("class:dim", "  ⧗ 排队 "),
                        ("class:queued", self._one_line(first, max(1, width - 12)))]
        return out

    def _footer_fragments(self) -> StyleAndTextTuples:
        """底部一行：（模型 · 推理 │ ）模式/审批 │ 上下文 │ 缓存（│ Shell: 子目录）（│ 后台任务 N）（│ 临时提示）。"""
        enabled, usage, session, shell_cwd, background_count, model, reasoning, mode = self.footer_state
        effective_mode = mode or ("default" if enabled else "auto")
        sep = ("class:rule", "  │  ")
        out: StyleAndTextTuples = []
        prefix = "" if model else "  "
        if model:
            model_text = f"{model} · 推理 {reasoning}" if reasoning else model
            out += [("class:status", f"  {model_text}"), sep]
        if effective_mode == "plan":
            out += [("class:plan-mode", f"{prefix}模式：计划（只读）")]
        elif effective_mode == "accept-edits":
            out += [("class:accept-edits-mode", f"{prefix}模式：自动编辑")]
        elif effective_mode == "auto":
            out += [("class:approval-off", f"{prefix}审批：关闭")]
        else:
            out += [("class:approval", f"{prefix}审批：开启")]
        out += [sep, *context_bar(usage), sep, *cache_text(session)]
        if shell_cwd:
            out += [sep, ("class:dim", f"Shell: {shell_cwd}")]
        if background_count:
            out += [sep, ("class:dim", f"后台任务 {background_count}")]
        if self.hint:
            out += [sep, ("class:ctx-mid", self.hint)]
        return out

    # ====================== 按键 ======================
    def _key_bindings(self) -> KeyBindings:
        kb = KeyBindings()
        browsing = Condition(lambda: self.agent_browser is not None)
        can_browse = Condition(lambda: self.agent_browser is None and self.approval is None and self.question is None
                               and self.plan_review is None and self.loop_review is None
                               and not self.buffer.complete_state
                               and self.buffer.cursor_position == 0)

        @kb.add("left", filter=can_browse, eager=True)
        def _(event):
            self.open_agent_browser()

        @kb.add("right", filter=browsing, eager=True)
        def _(event):
            self.close_agent_browser()

        for key, amount in (("up", -1), ("down", 1), ("pageup", -10), ("pagedown", 10),
                            ("home", -1000000), ("end", 1000000)):
            @kb.add(key, filter=browsing, eager=True)
            def _(event, amount=amount):
                if self.agent_browser is not None:
                    self.agent_browser.move(amount)

        @kb.add("enter", eager=True)
        def _(event):
            self.submit()

        @kb.add("escape", "enter")  # Esc+Enter（或 Alt+Enter）换行
        def _(event):
            event.current_buffer.insert_text("\n")

        @kb.add("escape")
        def _(event):
            if self.agent_browser is not None:
                self.close_agent_browser()
            elif self.question is not None:
                self.cancel_question()
            elif self.plan_review is not None:
                self.cancel_plan()
            elif self.loop_review is not None:
                self.cancel_loop()
            elif self.buffer.complete_state:
                self.buffer.cancel_completion()
            elif self.approval is not None:
                self.reject_and_interrupt()
            elif self.running:
                self.interrupt()

        @kb.add("c-c")
        def _(event):
            now = time.monotonic()
            if self.agent_browser is not None:
                self.close_agent_browser()
            elif now - self._last_ctrl_c < 2:
                self.request_exit()
            elif self.question is not None:
                self.cancel_question()
                self._last_ctrl_c = now
            elif self.plan_review is not None:
                self.cancel_plan()
                self._last_ctrl_c = now
            elif self.loop_review is not None:
                self.cancel_loop()
                self._last_ctrl_c = now
            elif self.approval is not None:
                self.reject_and_interrupt()
                self._last_ctrl_c = now
            elif self.running:
                self.interrupt()
                self._last_ctrl_c = now
            elif self.buffer.text:
                self.buffer.reset()
            else:
                self._last_ctrl_c = now
                self._set_hint("再按一次 Ctrl+C 退出", 2.0)

        @kb.add("c-d")
        def _(event):
            if not self.buffer.text:
                self.request_exit()

        # 危险操作确认：方向键选择；输入框为空时 1/2/3 直接选。
        # 不用 y/a/n：会和英文反馈的首字母冲突（输入 "actually…" 时第一个 a 就成了“始终允许”）
        approving = Condition(lambda: self.approval is not None)
        empty = Condition(lambda: not self.buffer.text)

        @kb.add("up", filter=approving, eager=True)
        def _(event):
            self.move_choice(-1)

        @kb.add("down", filter=approving, eager=True)
        def _(event):
            self.move_choice(1)

        for key, idx in (("1", 0), ("2", 1), ("3", 2), ("4", 3)):
            kb.add(key, filter=approving & empty, eager=True)(lambda event, idx=idx: self.choose(idx))

        reviewing_plan = Condition(lambda: self.plan_review is not None)

        @kb.add("up", filter=reviewing_plan, eager=True)
        def _(event):
            self.move_plan_choice(-1)

        @kb.add("down", filter=reviewing_plan, eager=True)
        def _(event):
            self.move_plan_choice(1)

        for key, idx in (("1", 0), ("2", 1), ("3", 2)):
            kb.add(key, filter=reviewing_plan & empty, eager=True)(lambda event, idx=idx: self.choose_plan(idx))

        reviewing_loop = Condition(lambda: self.loop_review is not None)

        @kb.add("up", filter=reviewing_loop, eager=True)
        def _(event):
            self.move_loop_choice(-1)

        @kb.add("down", filter=reviewing_loop, eager=True)
        def _(event):
            self.move_loop_choice(1)

        for key, idx in (("1", 0), ("2", 1)):
            kb.add(key, filter=reviewing_loop & empty, eager=True)(lambda event, idx=idx: self.choose_loop(idx))

        questioning = Condition(lambda: self.question is not None)
        selecting = questioning & empty & Condition(lambda: self.question is not None and not self.question.other_input)

        @kb.add("up", filter=questioning, eager=True)
        def _(event):
            self.move_question_choice(-1)

        @kb.add("down", filter=questioning, eager=True)
        def _(event):
            self.move_question_choice(1)

        for index in range(5):
            kb.add(str(index + 1), filter=selecting, eager=True)(
                lambda event, index=index: self.choose_question(index),
            )

        @kb.add(
            " ",
            filter=questioning & empty & Condition(
                lambda: self.question is not None and bool(self.question.value.get("multi_select", False)),
            ),
            eager=True,
        )
        def _(event):
            if self.question is not None:
                self.choose_question(self.question.selected)

        kb.add("tab", filter=~questioning & ~reviewing_plan & ~reviewing_loop)(generate_completions)

        @kb.add("s-tab")
        def _(event):
            if self.buffer.complete_state:  # 补全菜单打开时保持 prompt_toolkit 的默认行为：向后选
                self.buffer.complete_previous()
            else:
                self.cycle_mode()

        return kb

    def cycle_mode(self) -> None:
        """（界面线程）Shift+Tab：按 默认（需审批） → 自动编辑 → 计划（只读） → 免审批 循环切换。

        同一轮对话内策略不能变（否则 interrupt 重放时顺序会错位），所以只在空闲时切换：
        有回答在进行、有输入在排队、正在确认时，只提示不切换。
        """
        with self._cv:
            busy = self._outstanding > 0
        if (
            busy or self.approval is not None or self.question is not None
            or self.plan_review is not None or self.loop_review is not None
        ):
            self._set_hint("回答期间不能切换模式，等这一轮结束后再按 Shift+Tab")
            return
        target: ExecutionMode = next_mode(self.cli.rt.mode)
        self.cli.set_mode(target, clear_session_allowed=(target == "default"))
        self.footer_state = self.footer_state._replace(approval_enabled=(target != "auto"), mode=target)
        hints = {
            "accept-edits": "已进入自动编辑模式，工作区内文件编辑将自动放行（deny/ask 规则仍生效）",
            "plan": "已进入计划模式（只读），禁止修改文件与运行命令",
            "auto": "已切换到免审批模式；沙箱外执行仍需单次确认，拒绝规则仍生效",
            "default": "已恢复默认模式（需审批），写文件和执行命令将询问确认",
        }
        self._set_hint(hints[target])

    toggle_approval = cycle_mode

    def _set_hint(self, text: str, seconds: float = 3.0) -> None:
        self.hint, self.hint_until = text, time.monotonic() + seconds

    def submit(self) -> None:
        if self.agent_browser is not None:
            self.agent_browser.enter()
            self._refresh_agent_browser()
            return
        line = self.buffer.text.strip()
        if self.question is not None:
            if line.lower() in EXIT_WORDS:
                self.request_exit()
            else:
                self.submit_question(line)
            return
        if self.plan_review is not None:  # 计划审批期间：有输入就是提修改意见，没有就选当前选项
            if line:
                self.resolve_plan({"action": "revise", "feedback": line})
            else:
                self.choose_plan(self.plan_review.selected)
            return
        if self.loop_review is not None:  # 死循环拦截期间：有输入就是附指导，没有就选当前选项
            if line:
                self.resolve_loop({"action": "guide", "feedback": line})
            else:
                self.choose_loop(self.loop_review.selected)
            return
        if self.approval is not None:  # 确认期间：有输入就是拒绝并反馈，没有就选当前选项
            if line:
                self.resolve_approval({"approved": False, "feedback": line})
            else:
                self.choose(self.approval.selected)
            return
        if not line:
            return
        self.buffer.reset(append_to_history=True)
        if line.lower() in EXIT_WORDS:
            self.request_exit()
            return
        if self.running and (line.lower() == "/agents" or line.lower().startswith("/agents ")):
            self._run_immediate_command(line)
            return
        self.pending.append(line)
        with self._cv:
            self._submitted += 1
            self._outstanding += 1
        self.queue.put(line)

    def _run_immediate_command(self, line: str) -> None:
        """回答期间即时执行只读查询命令（如 /agents），不排队等本轮结束。"""
        with self._cv:
            self._submitted += 1
            self._outstanding += 1

        def body() -> None:
            try:
                self.cli.handle_command(line)
            except Exception as e:
                logger.exception("即时命令执行失败：%s", line)
                self.cli.console.print(f"[red]出错：{type(e).__name__}: {e}[/]", markup=True)
            finally:
                with self._cv:
                    self._outstanding -= 1
                    self._cv.notify_all()

        threading.Thread(target=body, name="mimir-cmd", daemon=True).start()

    def interrupt(self) -> None:
        runner = self.cli._runner
        if runner is not None and not runner.cancelled:
            runner.cancel()
            self.status = INTERRUPTING

    def request_exit(self) -> None:
        """（界面线程）退出：中断当前回答，丢弃排队的输入，等后台线程结束、输出打印完再退出界面。"""
        if self.exiting:
            return
        if self.agent_browser is not None:
            self.close_agent_browser()
        self.exiting = True
        self.interrupt()
        if self._active_sub_cancel is not None:
            self._active_sub_cancel()
        self.resolve_question(None)
        self.resolve_plan(None)
        self.resolve_approval({"approved": False})
        self.pending.clear()
        while True:
            try:
                item = self.queue.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                with self._cv:
                    self._outstanding -= 1
                    self._cv.notify_all()
        self.queue.put(None)
        self.app.create_background_task(self._shutdown())

    async def _shutdown(self) -> None:
        await asyncio.get_running_loop().run_in_executor(None, self.worker.join, 60)
        await asyncio.sleep(0)  # 让后台线程最后提交的打印先排进去
        while self._prints:
            await asyncio.gather(*list(self._prints), return_exceptions=True)
        self.app.exit()

    def exit_threadsafe(self) -> None:
        self._started.wait(10)
        self.call(self.request_exit)

    def wait_idle(self, submitted: int, timeout: float = 10) -> bool:
        """等到至少提交了 submitted 条输入、并且都处理完。测试用。"""
        with self._cv:
            return self._cv.wait_for(lambda: self._submitted >= submitted and self._outstanding == 0, timeout)

    # ====================== 危险操作确认 ======================
    def ask_approval(self, value: dict) -> tuple[dict, bool]:
        """（后台线程）TurnRunner 的确认回调：详情打印到消息区，底部显示选择框，等用户选完。"""
        cli = self.cli
        display_tool = str(value.get("approval_key") or value.get("tool", "?"))
        cli.printer.end()
        cli.console.print(cli.approval_panel(value))
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self._waiting.add(fut)
        try:
            if self.loop is None:  # 界面已退出
                raise EOFError
            self.call(lambda: self._open_approval(value, fut))
            decision, always = fut.result()
        except EOFError:
            decision, always = {"approved": False}, False
        finally:
            self._waiting.discard(fut)
        runner = cli._runner
        cli.console.print(approval_result_text(decision, always, display_tool,
                                               interrupted=runner is not None and runner.cancelled))
        return decision, always

    def _open_approval(self, value: dict, fut: concurrent.futures.Future) -> None:
        if fut.done():
            return
        if self.exiting:  # 正在退出：不再询问，直接拒绝
            fut.set_result(({"approved": False}, False))
            return
        if self.agent_browser is not None:
            self.close_agent_browser()
        self._stash, self.approval = self.buffer.document, _Approval(value, fut)
        self.buffer.reset()
        if self.buffer.complete_state:
            self.buffer.cancel_completion()

    def move_choice(self, step: int) -> None:
        if self.approval is not None:
            total = len(self.approval.choices())
            self.approval.selected = (self.approval.selected + step) % total

    def choose(self, idx: int) -> None:
        if self.approval is None:
            return
        choices = self.approval.choices()
        if not 0 <= idx < len(choices):
            return
        _, decision, always = choices[idx]
        self.resolve_approval(dict(decision), always)

    def resolve_approval(self, decision: dict, always: bool = False) -> None:
        """（界面线程）关闭选择框，把结果交给等待中的后台线程，恢复输入框里原来的内容。"""
        ap, self.approval = self.approval, None
        if ap is None:
            return
        self.buffer.document = self._stash or Document()
        self._stash = None
        if not ap.future.done():
            ap.future.set_result((decision, always))
        self.set_status(THINKING)

    def reject_and_interrupt(self) -> None:
        """确认时按 Esc / Ctrl+C：拒绝这次操作并中断本轮（先中断，TurnRunner 拿到结果后就不会继续执行）。"""
        self.interrupt()
        self.resolve_approval({"approved": False})

    # ====================== 计划审批 ======================
    def ask_plan(self, value: dict) -> dict[str, Any] | None:
        """（后台线程）TurnRunner 的计划审批回调：上方完整渲染 Markdown 计划，底部弹出审批选择框。"""
        cli = self.cli
        cli.printer.end()
        cli.console.print(plan_panel(value))
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self._waiting.add(fut)
        try:
            if self.loop is None:
                raise EOFError
            self.call(lambda: self._open_plan(value, fut))
            decision = fut.result()
        except EOFError:
            decision = None
        finally:
            self._waiting.discard(fut)
        runner = cli._runner
        cli.console.print(plan_result_text(decision, interrupted=runner is not None and runner.cancelled))
        return decision

    def _open_plan(self, value: dict, fut: concurrent.futures.Future) -> None:
        if fut.done():
            return
        if self.exiting:
            fut.set_result(None)
            return
        if self.agent_browser is not None:
            self.close_agent_browser()
        self._stash, self.plan_review = self.buffer.document, _PlanReview(value, fut)
        self.buffer.reset()
        if self.buffer.complete_state:
            self.buffer.cancel_completion()

    def move_plan_choice(self, step: int) -> None:
        if self.plan_review is not None:
            self.plan_review.selected = (self.plan_review.selected + step) % len(PLAN_CHOICES)

    def choose_plan(self, idx: int) -> None:
        _, action = PLAN_CHOICES[idx]
        self.resolve_plan({"action": action})

    def resolve_plan(self, decision: dict[str, Any] | None) -> None:
        """（界面线程）关闭计划审批框，把结果交给后台线程，恢复输入框草稿。"""
        pr, self.plan_review = self.plan_review, None
        if pr is None:
            return
        self.buffer.document = self._stash or Document()
        self._stash = None
        if not pr.future.done():
            pr.future.set_result(decision)
        self.set_status(THINKING)

    def cancel_plan(self) -> None:
        """计划审批时按 Esc / Ctrl+C：取消提交并中断本轮，保持计划模式不变。"""
        self.interrupt()
        self.resolve_plan(None)

    # ====================== 死循环拦截确认 ======================
    def ask_loop(self, value: dict) -> dict[str, Any] | None:
        """（后台线程）TurnRunner 的死循环确认回调：上方展示详情面板，底部弹出确认框。"""
        cli = self.cli
        cli.printer.end()
        cli.console.print(cli.loop_detect_panel(value))
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self._waiting.add(fut)
        try:
            if self.loop is None:
                raise EOFError
            self.call(lambda: self._open_loop(value, fut))
            decision = fut.result()
        except EOFError:
            decision = None
        finally:
            self._waiting.discard(fut)
        runner = cli._runner
        cli.console.print(
            cli.loop_detect_result_text(decision, interrupted=runner is not None and runner.cancelled),
        )
        return decision

    def _open_loop(self, value: dict, fut: concurrent.futures.Future) -> None:
        if fut.done():
            return
        if self.exiting:
            fut.set_result(None)
            return
        if self.agent_browser is not None:
            self.close_agent_browser()
        self._stash, self.loop_review = self.buffer.document, _LoopReview(value, fut)
        self.buffer.reset()
        if self.buffer.complete_state:
            self.buffer.cancel_completion()

    def move_loop_choice(self, step: int) -> None:
        if self.loop_review is not None:
            self.loop_review.selected = (self.loop_review.selected + step) % len(LOOP_CHOICES)

    def choose_loop(self, idx: int) -> None:
        _, action = LOOP_CHOICES[idx]
        self.resolve_loop({"action": action})

    def resolve_loop(self, decision: dict[str, Any] | None) -> None:
        """（界面线程）关闭死循环确认框，把结果交给后台线程并恢复输入框草稿。"""
        lr, self.loop_review = self.loop_review, None
        if lr is None:
            return
        self.buffer.document = self._stash or Document()
        self._stash = None
        if not lr.future.done():
            lr.future.set_result(decision)
        self.set_status(THINKING)

    def cancel_loop(self) -> None:
        """死循环确认时按 Esc / Ctrl+C：取消并中断本轮。"""
        self.interrupt()
        self.resolve_loop(None)

    # ====================== 用户问题 ======================
    def ask_question(self, value: dict) -> dict | None:
        """（后台线程）等待底部问题框提交，界面退出时按未回答处理。"""
        self.cli.printer.end()
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self._waiting.add(fut)
        try:
            if self.loop is None:
                return None
            self.call(lambda: self._open_question(value, fut))
            return fut.result()
        except EOFError:
            return None
        finally:
            self._waiting.discard(fut)

    def _open_question(self, value: dict, fut: concurrent.futures.Future) -> None:
        if fut.done():
            return
        if self.exiting:
            fut.set_result(None)
            return
        self._stash = self.buffer.document
        if self.agent_browser is not None:
            self.close_agent_browser()
        self.question = _Question(value, fut)
        self.buffer.reset()

    def move_question_choice(self, step: int) -> None:
        question = self.question
        if question is not None:
            question.selected = (question.selected + step) % (len(question.value["options"]) + 1)
            if not question.value.get("multi_select", False):
                question.other_input = question.selected == len(question.value["options"])

    def choose_question(self, index: int) -> None:
        question = self.question
        if question is None or not 0 <= index <= len(question.value["options"]):
            return
        question.selected = index
        if question.value.get("multi_select", False):
            question.checked.symmetric_difference_update({index})
            question.other_input = len(question.value["options"]) in question.checked
        elif index == len(question.value["options"]):
            question.other_input = True
        else:
            self.resolve_question({"selected": [question.value["options"][index]["label"]], "text": ""})

    def submit_question(self, text: str) -> None:
        question = self.question
        if question is None:
            return
        options = question.value["options"]
        if question.value.get("multi_select", False):
            selected = [option["label"] for index, option in enumerate(options) if index in question.checked]
        elif question.other_input or question.selected == len(options):
            question.other_input = True
            selected = []
        else:
            selected = [options[question.selected]["label"]]
        if question.other_input and not text:
            self._set_hint("请在输入框填写其他内容")
            return
        if not selected and not text:
            self._set_hint("请至少选择一项或填写其他内容")
            return
        self.resolve_question({"selected": selected, "text": text})

    def resolve_question(self, answer: dict | None) -> None:
        """（界面线程）释放等待中的回答，并恢复提问前的输入草稿。"""
        question, self.question = self.question, None
        if question is None:
            return
        self.buffer.document = self._stash or Document()
        self._stash = None
        if not question.future.done():
            question.future.set_result(answer)
        self.set_status(THINKING)

    def cancel_question(self) -> None:
        self.interrupt()
        self.resolve_question(None)

    # ====================== 后台线程 ======================
    def _work(self) -> None:
        while True:
            item = self.queue.get()
            if item is None:
                return
            if self.exiting:
                with self._cv:
                    self._outstanding -= 1
                    self._cv.notify_all()
                continue
            self.call(functools.partial(self._begin, item))
            try:
                if item.startswith("/"):
                    if self.cli.is_turn_command(item):
                        self._echo(item)
                    self.cli.handle_command(item)
                else:
                    self._echo(item)
                    self.cli.run_turn(item)
            except Exception as e:
                logger.exception("处理输入失败：%s", item)
                self.cli.console.print(f"[red]出错：{type(e).__name__}: {e}[/]", markup=True)
            state = self._footer_state()
            self.call(functools.partial(self._end, state))
            with self._cv:
                self._outstanding -= 1
                self._cv.notify_all()

    def _begin(self, item: str) -> None:
        if self.pending:
            self.pending.popleft()
        if not item.startswith("/") or self.cli.is_turn_command(item):
            self.subagents.clear()
            if self.todos and all(item["status"] == "completed" for item in self.todos):
                self._todos_hidden = True
            self.running, self.turn_started, self.status = True, time.monotonic(), THINKING

    def _end(self, state: FooterState) -> None:
        self.running = False
        self.subagents.clear()
        self.clear_tool_output()
        self.footer_state = state

    def _echo(self, text: str) -> None:
        """把用户消息打印到消息区：灰底整行，› 开头。"""
        first, *rest = text.split("\n")
        body = Text.assemble(("› ", "bold cyan"), first)
        for line in rest:
            body.append("\n  " + line)
        self.cli.console.print(Padding(body, (0, 1), style="on #303030", expand=True))

    def _footer_state(self) -> FooterState:
        """（后台线程）底部状态栏要显示的数据：读会话状态比较慢，只在每次处理完输入后算一次。"""
        try:
            msgs = self.cli.rt.messages()
            usage = self.cli.context_usage(self.cli.last_call_usage(msgs))  # 上下文只看最后一次调用
            session = summarize(msgs)  # 缓存看整个会话累计
        except Exception:
            logger.exception("计算上下文占用失败")
            usage = session = None
        mode = self.cli.rt.mode
        return FooterState(
            mode != "auto", usage, session,
            self._current_shell_cwd(), self._current_background_count(),
            self.cli.rt.model_config.model or self.cli.rt.model_name,
            self.cli.rt.reasoning_level,
            mode,
        )
