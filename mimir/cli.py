"""富文本命令行界面：流式输出、Markdown 渲染、工具调用展示、危险操作确认、斜杠命令。"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langgraph.errors import GraphRecursionError
from rich.console import Console, Group
from rich.live import Live
from rich.markdown import Markdown
from rich.markup import escape
from rich.padding import Padding
from rich.panel import Panel
from rich.segment import Segment
from rich.spinner import Spinner
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text

from . import __version__, turn
from .agent import AgentRuntime
from .branding import banner_renderable, short_path
from .commands import (
    CommandSpec,
    build_command_origin,
    command_origin_of,
    render_command_prompt,
    render_skills_overview,
)
from .config import (
    REASONING_LEVELS,
    ConfigError,
    Settings,
    SetupRequired,
    load_providers_and_models,
    load_settings,
)
from .graph import LOOP_CHOICES, extract_chunk, message_text, normalize_loop_decision
from .mcp.config import TrustPromptFn
from .mcp.ui import format_mcp_approval_args, handle_mcp_command
from .model_management import delete_models, select_model
from .onboarding import run_doctor, run_import, run_init
from .permissions import render_permissions_overview
from .plan import (
    MODE_CYCLE,
    PLAN_CHOICES,
    ExecutionMode,
    is_plan_task_arg,
    mode_label,
    plan_panel,
    plan_result_text,
)
from .providers import protocol_label
from .sandbox import SANDBOX_MODES, normalize_sandbox_mode
from .sandbox.status import UNSANDBOXED_WARNING, render_sandbox_status, sandbox_status
from .select import (
    Cancelled,
    ModelChoiceGroup,
    ModelChoiceItem,
    ModelDeletion,
    arrow_select,
    format_model_label,
    select_grouped_model,
)
from .snapshots import (
    REWIND_SCOPE_CHOICES,
    SHELL_UNDO_WARNING,
    SnapshotError,
    format_turn_option,
    parse_rewind_scope,
    render_conflicts_lines,
    render_restore_summary,
    render_turns_table,
)
from .subagents import render_agents, subagent_result_text
from .tools.web import web_fetch_needs_approval
from .turn import TurnRunner
from .usage import Usage, fmt_tokens, format_usage_line, usage_of

logger = logging.getLogger("mimir")

COMMANDS = [
    ("/help", "显示帮助"),
    ("/new", "开始新会话"),
    ("/sessions", "列出历史会话"),
    ("/resume <ID|序号>", "恢复历史会话（序号来自 /sessions）"),
    ("/delete <ID|序号>", "删除历史会话"),
    ("/undo", "撤销当前会话最近一轮的文件改动（保留对话）"),
    ("/rewind [轮次序号]", "按轮次回退对话与/或工作区文件"),
    ("/history [条数]", "查看当前会话的消息记录（如 /history 20 只看最近 20 条，省略则显示全部）"),
    ("/provider [add|delete 名称]", "查看、添加或删除提供商及其模型"),
    ("/model", "选择模型与推理强度，按 Delete 删除选中模型"),
    ("/think [级别]", "查看或设置推理强度（off/low/medium/high/xhigh）"),
    ("/usage", "查看 token 用量（当前会话 / 今天 / 全部）"),
    ("/tools", "查看可用工具"),
    ("/tasks [kill <ID>]", "查看后台任务，或结束指定任务"),
    ("/todos", "查看当前会话的完整任务清单"),
    ("/agents [agent_id]", "查看子智能体角色、运行记录或指定子任务的对话摘要"),
    ("/skills", "查看已加载的技能（Skills）与自定义斜杠命令"),
    ("/mcp [status|tools|reconnect]", "查看 MCP 服务与工具，或重新连接 MCP 服务"),
    ("/plan [on|off|<任务>]", "进入/退出计划模式（只读），或直接以计划模式发起任务"),
    ("/permissions [reload]", "查看生效权限规则与来源，或重新加载三层 settings.yaml"),
    ("/sandbox [模式]", "查看 Shell 沙箱状态，或切换当前会话的隔离模式"),
    ("/approve on|off", "开启/关闭危险操作确认"),
    ("/config", "查看当前配置"),
    ("/clear", "清屏"),
    ("/exit", "退出（也可输入“退出”或按 Ctrl+D）"),
]
EXIT_WORDS = {"/exit", "/quit", "/q", "退出", "exit", "quit"}


# ====================== 输出渲染 ======================
def short(obj: Any, limit: int = 160) -> str:
    s = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, default=str)
    s = " ".join(s.split())
    return s if len(s) <= limit else s[:limit] + "…"


def clip_lines(text: str, max_lines: int = 40) -> str:
    lines = text.splitlines()
    if len(lines) <= max_lines:
        return text
    return "\n".join(lines[:max_lines]) + f"\n…（共 {len(lines)} 行，仅显示前 {max_lines} 行）"


class bullet:  # noqa: N801 —— 用起来像函数：bullet(Markdown(...))
    """在内容左侧加一个标记，后续行缩进 2 列对齐。

    不用 Table.grid：表格单元格里的 Markdown 列表项会被截断成“…”，不会换行。
    """

    def __init__(self, renderable: Any, mark: str = "●", style: str = "cyan"):
        self.renderable, self.mark, self.style = renderable, mark, style

    def __rich_console__(self, console: Console, options):
        inner = options.update_width(max(options.max_width - 2, 10))
        lines = console.render_lines(self.renderable, inner, pad=False)
        while lines and not "".join(s.text for s in lines[-1]).strip():
            lines.pop()  # 去掉 Markdown 末尾的空行
        for i, line in enumerate(lines):
            yield Segment(self.mark + " ", console.get_style(self.style)) if i == 0 else Segment("  ")
            yield from line
            yield Segment.line()


# 工具调用只显示最能说明意图的那个参数，完整参数在确认框和 /history 里看
_BRIEF_KEYS = ("command", "path", "pattern", "query", "url", "expression")


def tool_call_text(tc: Mapping[str, Any]) -> Text:
    """一次工具调用：● run_shell(git status)  查看仓库状态"""
    args = tc.get("args") or {}
    brief = None
    if isinstance(args, dict):
        brief = next((str(args[k]) for k in _BRIEF_KEYS if args.get(k) not in (None, "")), None)
    if tc.get("name") == "subagent" and isinstance(args, dict):
        brief = f"{args.get('agent', '?')}: {args.get('description') or '子任务'}"
        if args.get("resume"):
            brief += f" · resume=#{args['resume']}"
        brief = short(brief)
    elif tc.get("name") == "web_fetch" and isinstance(args, dict):
        brief = str(args.get("url") or "")
    elif tc.get("name") == "load_skill" and isinstance(args, dict):
        brief = short(str(args.get("name") or ""))
    elif tc.get("name") == "submit_plan" and isinstance(args, dict):
        brief = short(str(args.get("title") or ""))
    elif tc.get("name") in ("mcp_inspect", "mcp_call") and isinstance(args, dict):
        brief = short(f"{args.get('server', '?')}/{args.get('tool', '?')}")
    elif tc.get("name") == "mcp_list_resources" and isinstance(args, dict):
        brief = short(str(args.get("server") or "?"))
    elif tc.get("name") == "mcp_read_resource" and isinstance(args, dict):
        brief = short(f"{args.get('server', '?')}: {args.get('uri', '?')}")
    else:
        brief = short(brief if brief is not None else (args or ""))
    out = Text.assemble(("● ", "magenta"), (tc.get("name", "?"), "bold"), ("(", "dim"), brief, (")", "dim"))
    if tc.get("name") == "run_shell" and isinstance(args, dict):
        desc = str(args.get("description") or "").strip()
        if desc:
            out.append("  " + short(desc, 80), style="dim")
    return out


def tool_result_text(m: ToolMessage, limit: int = 200) -> Text:
    """工具结果，接在调用下面：  └ 结果摘要（出错时为红色）"""
    ok = m.status != "error"
    return Text.assemble(("  └ ", "dim"), (short(message_text(m) or str(m.content), limit), "dim" if ok else "red"))


class _Tail:
    """只渲染内容的最后若干行，保证 Live 区域始终不超过终端高度。

    Live 刷新时需要把光标移回上一帧顶部重绘；内容一旦高于终端，顶部已滚出屏幕、
    无法擦除，旧帧就会残留在滚动区里，看起来像重复输出。
    """

    def __init__(self, renderable: Any):
        self.renderable = renderable

    def __rich_console__(self, console: Console, options):
        max_lines = max(console.size.height - 2, 3)
        lines = console.render_lines(self.renderable, options, pad=False)
        if len(lines) > max_lines:
            lines = lines[-max_lines:]
        for line in lines:
            yield from line
            yield Segment.line()


def stream_renderable(mode: str, buf: str) -> Any:
    """一段流式内容的显示：思考过程（标题 + 缩进的灰色斜体）或正文（● + Markdown）。"""
    if mode == "reasoning":
        return Group(Text("✻ 思考过程", style="dim bold"),
                     Padding(Text(buf.strip(), style="dim italic"), (0, 0, 0, 2)))
    return bullet(Markdown(buf.strip()))


class StreamPrinter:
    """管理流式输出：等待动画 / 推理过程 / 正文（Markdown 实时渲染）。

    流式过程中只在 Live 区域显示末尾一屏；结束时清除 Live 区域，再完整打印一次，
    终端中最终只保留一份完整内容。
    """

    def __init__(self, console: Console, show_reasoning: bool = True):
        self.console = console
        self.show_reasoning = show_reasoning
        self.live: Live | None = None
        self.mode: str | None = None
        self.buf = ""

    def wait(self, msg: str = "思考中…") -> None:
        self.end()
        self.mode = "wait"
        self.live = Live(Spinner("dots", text=Text(msg, style="dim")), console=self.console,
                         transient=True, refresh_per_second=12)
        self.live.start()

    def feed(self, kind: str, s: str) -> None:
        if not s or (kind == "reasoning" and not self.show_reasoning):
            return
        if self.mode != kind:
            self.end()
            self.mode, self.buf = kind, ""
            self.live = Live(_Tail(self._render()), console=self.console, refresh_per_second=10,
                             transient=True, vertical_overflow="crop")
            self.live.start()
        self.buf += s
        if self.live is not None:
            self.live.update(_Tail(self._render()))

    def tool_output(self, call_id: str, text: str) -> None:
        """逐行输入退回模式下不展示工具实时输出（TUI 的 DynamicPrinter 会覆盖此方法）。"""
        pass

    def todos_updated(self, todos: list[dict]) -> None:
        """逐行模式沿用工具结果展示，完整清单由 /todos 查看。"""
        pass

    def subagent_progress(self, progress: turn.SubagentProgress) -> None:
        """逐行模式由工具调用和完成回执展示状态，不打印子任务的中间步骤。"""
        pass

    def mode_changed(self, mode: str) -> None:
        """运行模式变化通知（逐行模式无需实时重绘底部状态栏，TUI 会覆盖此方法）。"""
        pass

    def _render(self):
        # 思考过程的标题也放在 Live 内，重试丢弃时一并清除
        return stream_renderable(self.mode or "text", self.buf)

    def discard(self) -> None:
        """丢弃当前流式区域的内容（不打印），用于请求中断后重试。"""
        if self.live is not None:
            try:
                self.live.stop()  # transient=True：清除已显示的半截内容
            finally:
                self.live = None
        self.mode, self.buf = None, ""

    def end(self) -> None:
        if self.live is not None:
            try:
                self.live.stop()  # transient=True：清除流式区域
            finally:
                self.live = None
            if self.mode in ("text", "reasoning") and self.buf.strip():
                self.console.print(self._render())  # 最终只完整打印一次
        self.mode, self.buf = None, ""


# ====================== CLI 主体 ======================
class AgentCLI:
    def __init__(
        self,
        runtime: AgentRuntime,
        console: Console,
        *,
        ask_question=None,
        allow_questions: bool = False,
        ask_plan=None,
        ask_loop=None,
        provider_adder=None,
        model_selector=None,
    ):
        self.rt = runtime
        self.console = console
        self.settings: Settings = runtime.settings
        self.printer: Any = StreamPrinter(console, self.settings.cli.show_reasoning)
        self.listing: list = []  # 最近一次 /sessions 的结果，用于按序号恢复
        self._status = ""  # 输入框下方的状态栏，每次等待输入前刷新
        self._runner: TurnRunner | None = None  # 正在执行的一轮对话
        self._subagent_progress: dict[str, turn.SubagentProgress] = {}
        self.approver = self._ask_approval  # 危险操作确认；新界面运行时换成底部的选择框
        self.questioner = ask_question or self._ask_question
        self.plan_approver = ask_plan or self._ask_plan
        self.loop_approver = ask_loop or self._ask_loop_detect
        self.provider_adder = provider_adder or self._add_provider
        self.model_selector = model_selector or self._select_model
        self.removal_selector = self._select_removal
        self.choice_selector = self._select_choice
        self.mcp_prompt_fn: TrustPromptFn | None = None
        self.allow_questions = allow_questions
        self.onboarding_complete = False
        self.session = self._make_prompt_session()

    # ---------- 输入 ----------
    def _make_prompt_session(self):
        try:
            from prompt_toolkit import PromptSession
            from prompt_toolkit.application import get_app
            from prompt_toolkit.completion import WordCompleter
            from prompt_toolkit.filters import Condition
            from prompt_toolkit.history import FileHistory
            from prompt_toolkit.key_binding import KeyBindings
            from prompt_toolkit.styles import Style

            words = self.completion_words()
            kb = KeyBindings()

            @kb.add("escape", "enter")  # Esc+Enter（或 Alt+Enter）换行
            def _(event):
                event.current_buffer.insert_text("\n")

            hist = self.settings.cli.history_file
            history = None
            if hist:
                hist.parent.mkdir(parents=True, exist_ok=True)
                history = FileHistory(str(hist))
            # 只在输入斜杠命令时边输边补全。补全开启时 prompt_toolkit 会在输入行下方预留菜单的空间，
            # 一直开着的话，输入行和状态栏之间总隔着几行空白
            slash = Condition(lambda: get_app().current_buffer.text.startswith("/"))
            return PromptSession(
                history=history,
                completer=WordCompleter(words, ignore_case=True, sentence=True),
                key_bindings=kb,
                complete_while_typing=slash,
                bottom_toolbar=self._toolbar,
                style=Style.from_dict({
                    "bottom-toolbar": "noreverse",  # 默认是反色的整条色块
                    "rule": "#5f5f5f",
                    "prompt": "bold ansicyan",
                    "status": "#8a8a8a",
                    "hint": "#5f5f5f",
                }),
            )
        except Exception as e:  # 例如 Git Bash(mintty) 中没有 Windows 控制台
            logger.warning("prompt_toolkit 不可用，改用简单输入：%s", e)
            return None

    def completion_words(self) -> list[str]:
        words = [c.split()[0] for c, _ in COMMANDS] + [
            "/quit", "/plan on", "/plan off", "/approve on", "/approve off", "/tasks kill",
            "/provider add", "/provider delete",
            "/mcp status", "/mcp tools", "/mcp reconnect",
        ]
        words += [f"/provider delete {name}" for name in self.settings.providers]
        mcp = getattr(self.rt, "mcp", None)
        if mcp is not None:
            for st in mcp.server_states():
                words.append(f"/mcp tools {st.name}")
                words.append(f"/mcp reconnect {st.name}")
        words += [f"/think {lv}" for lv in REASONING_LEVELS]
        words += [f"/sandbox {mode}" for mode in SANDBOX_MODES]
        commands = getattr(self.rt, "commands", None)
        if commands is not None:
            words += commands.slash_names()
        return list(dict.fromkeys(words))

    @staticmethod
    def _pt_width() -> int:
        from prompt_toolkit.application import get_app
        try:
            return max(get_app().output.get_size().columns, 20)
        except Exception:
            return 80

    def _prompt_message(self):
        """输入行上方一条横线，留在滚动区里正好把每轮对话隔开。"""
        return [("class:rule", "─" * self._pt_width() + "\n"), ("class:prompt", "› ")]

    def _toolbar(self):
        """输入行下方：横线 + 状态栏 + 快捷键提示。按回车后自动消失，不留在滚动区。"""
        return [
            ("class:rule", "─" * self._pt_width() + "\n"),
            ("class:status", f"  {self._status}\n"),
            ("class:hint", "  /help 查看命令 · Esc+Enter 换行 · Ctrl+C 中断回答"),
        ]

    def last_call_usage(self, messages: Sequence[BaseMessage] | None = None) -> Usage | None:
        """当前会话最近一次模型调用的用量（含缓存命中），还没调用过时为 None。传入 messages 可免去重复读状态。"""
        for m in reversed(self.rt.messages() if messages is None else messages):
            u = usage_of(m)
            if u is not None:
                return u
        return None

    def context_usage(self, last: Usage | None = None) -> tuple[int, int] | None:
        """(最近一次模型调用的 输入 + 输出 token, 上下文窗口)，还没调用过时为 None。"""
        window = self.rt.model_config.context_window or self.settings.agent.context.window
        last = last if last is not None else self.last_call_usage()
        if last is None or not window:
            return None
        return last.input + last.output, window

    def _context_ratio(self) -> float | None:
        """最近一次模型调用的 输入 + 输出 token 占上下文窗口的比例，还没调用过时为 None。"""
        usage = self.context_usage()
        return usage[0] / usage[1] if usage else None

    def _runtime_mode(self) -> ExecutionMode:
        mode = getattr(self.rt, "mode", None)
        if mode in MODE_CYCLE:
            return mode
        return "default" if self.rt.approval.enabled else "auto"

    def status_line(self) -> str:
        parts = [self.rt.model_config.model, f"推理 {self.rt.reasoning_level}",
                 short_path(self.settings.tools.workspace)]
        tool_ctx = getattr(self.rt, "tool_ctx", None)
        shell = getattr(tool_ctx, "shell", None)
        if shell is not None and not shell.is_at_root:
            parts.append(f"Shell: {shell.relative_cwd}")
        background = getattr(tool_ctx, "background", None)
        count = background.running_count() if background is not None else 0
        if count:
            parts.append(f"后台任务 {count}")
        try:
            ratio = self._context_ratio()
        except Exception:
            logger.exception("计算上下文占用失败")
            ratio = None
        if ratio is not None:
            parts.append(f"上下文 {ratio:.0%}")
        mode = self._runtime_mode()
        if mode == "plan":
            parts.append("模式：计划（只读）")
        elif mode == "accept-edits":
            parts.append("模式：自动编辑")
        elif mode == "auto":
            parts.append("确认已关闭")
        return " · ".join(parts)

    def read_input(self) -> str:
        if self.session is not None:
            self._status = self.status_line()
            try:
                return self.session.prompt(self._prompt_message)
            except (KeyboardInterrupt, EOFError):
                raise
            except Exception as e:
                logger.warning("prompt_toolkit 输入失败，改用简单输入：%s", e)
                self.session = None
        self.console.rule(style="grey35")
        return self.console.input("[bold cyan]› [/]")

    # ---------- 主循环 ----------
    def _show_sandbox_startup(self, *, single_prompt: bool = False) -> None:
        if not any(tool.name == "run_shell" for tool in self.rt.tools):
            return
        ctx = self.rt.tool_ctx
        if single_prompt:
            status, detail, _ = sandbox_status(ctx.sandbox_policy, ctx.sandbox_backend)
            if status in ("!", "✗"):
                print(f"Shell 沙箱 · {detail}", file=sys.stderr)
        else:
            self.console.print(render_sandbox_status(ctx, enabled=True, brief=True))

    def banner(self, hint: str | None = None) -> None:
        c = self.console
        if self.onboarding_complete:
            self.onboarding_complete = False
            self._show_sandbox_startup()
            return
        c.print()
        c.print(banner_renderable(
            self.settings.agent.name, __version__, "", "",
            short_path(self.settings.tools.workspace),
            width=c.width, unicode=(c.encoding or "").lower().replace("-", "").startswith("utf"),
        ))
        if hint is None and self.session is None:  # 没有状态栏时，把提示放在这里
            hint = "/help 查看命令 · Ctrl+C 中断回答"
        if hint:
            c.print()
            c.print(Text(hint, style="dim"))
        spec = getattr(getattr(self.rt, "tool_ctx", None), "shell_spec", None)
        if self.settings.tools.shell_enabled and spec is not None and spec.fallback_from_git_bash:
            c.print(Text(
                f"未找到 Git Bash，Shell 命令将使用 {spec.display_name}。"
                "建议安装 Git for Windows：winget install Git.Git",
                style="yellow",
            ))
        self._show_sandbox_startup()
        c.print()

    def loop(self) -> None:
        if self.session is not None:  # 能用 prompt_toolkit 时，用输入框固定在底部的界面
            try:
                from .tui import FixedInputUI
                ui = FixedInputUI(self)
            except Exception as e:
                logger.warning("无法启动新界面，改用逐行输入：%s", e)
            else:
                ui.run()
                return
        self.classic_loop()

    def classic_loop(self) -> None:
        """逐行输入：等待输入时才显示输入框，回答期间输出直接追加到终端。"""
        self.banner()
        while True:
            try:
                line = self.read_input().strip()
            except KeyboardInterrupt:
                self.console.print("[dim]（输入 /exit 退出）[/]")
                continue
            except EOFError:
                break
            if not line:
                continue
            if line.lower() in EXIT_WORDS:
                break
            if line.startswith("/"):
                self.handle_command(line)
            else:
                self.run_turn(line)
        self.console.print("[dim]再见！[/]")

    # ---------- 一轮对话 ----------
    def run_turn(
        self,
        user_input: str,
        *,
        display_input: str | None = None,
        command_origin: dict[str, Any] | None = None,
    ) -> None:
        """执行一轮对话。执行逻辑在 TurnRunner 里，这里只负责显示它发出的事件。"""
        self.console.print()
        self._subagent_progress.clear()
        self._runner = TurnRunner(
            self.rt, self.on_event, self.approver,
            ask_question=self.questioner, allow_questions=self.allow_questions,
            ask_plan=self.plan_approver, ask_loop=self.loop_approver,
            streaming=self.settings.cli.stream,
        )
        try:
            self._runner.run(user_input, display_input=display_input, command_origin=command_origin)
        finally:
            self._runner = None
            self._subagent_progress.clear()
            self.printer.end()
        self.console.print()

    def run_subagent_command(
        self,
        spec: CommandSpec,
        raw_line: str,
        raw_args: str,
        expanded: str,
        origin: dict[str, Any],
    ) -> None:
        assert spec.agent is not None
        if spec.agent not in self.rt.subagents.specs:
            self.console.print(
                f"[red]命令 {escape(spec.slash_name)} 指定的子智能体角色不存在：{escape(spec.agent)}[/]"
            )
            return
        if self.rt.mode == "plan" and not self.rt.subagents.is_read_only(spec.agent):
            self.console.print(
                f"[#00afff]当前处于计划模式（只读），命令 {escape(spec.slash_name)} 指定的子智能体 "
                f"{escape(spec.agent)} 具有写权限；请先输入 /plan off 退出计划模式后再执行。[/]"
            )
            return
        self.console.print()
        self._subagent_progress.clear()
        self._runner = TurnRunner(
            self.rt, self.on_event, self.approver,
            ask_question=self.questioner, allow_questions=self.allow_questions,
            ask_plan=self.plan_approver, ask_loop=self.loop_approver,
            streaming=self.settings.cli.stream,
        )
        try:
            desc = short(f"{spec.slash_name} {raw_args}".strip(), 80) if raw_args else spec.slash_name
            self._runner.run_subagent(
                agent=spec.agent,
                prompt=expanded,
                description=desc,
                display_input=raw_line,
                command_origin=origin,
                model_override=spec.model,
            )
        finally:
            self._runner = None
            self._subagent_progress.clear()
            self.printer.end()
        self.console.print()

    def on_event(self, ev: turn.Event) -> None:
        show_tools = self.settings.cli.show_tool_calls
        if isinstance(ev, turn.Status):
            self.printer.wait(ev.text)
        elif isinstance(ev, turn.ReasoningDelta):
            self.printer.feed("reasoning", ev.text)
        elif isinstance(ev, turn.TextDelta):
            self.printer.feed("text", ev.text)
        elif isinstance(ev, turn.ToolCall):
            self.printer.end()
            if show_tools:
                self.console.print(tool_call_text(ev.call))
        elif isinstance(ev, turn.ToolOutput):
            if show_tools:
                self.printer.tool_output(ev.call_id, ev.text)
        elif isinstance(ev, turn.ToolResult):
            self.printer.end()
            progress = self._subagent_progress.pop(ev.message.tool_call_id, None)
            if show_tools:
                if ev.message.name == "subagent" and progress is not None:
                    if not progress.done:
                        failed = ev.message.status == "error"
                        progress = replace(progress, done=True, error=failed,
                                           activity="执行失败" if failed else "已完成")
                        self.printer.subagent_progress(progress)
                    self.console.print(subagent_result_text(ev.message, progress))
                else:
                    self.console.print(tool_result_text(ev.message))
        elif isinstance(ev, turn.SubagentProgress):
            self._subagent_progress[ev.call_id] = ev
            if show_tools:
                self.printer.subagent_progress(ev)
        elif isinstance(ev, turn.TodosUpdated):
            self.printer.todos_updated(ev.todos)
        elif isinstance(ev, turn.ModeChanged):
            self.printer.mode_changed(ev.mode)
        elif isinstance(ev, turn.Retry):
            self.printer.discard()  # 清掉半截输出
            delay_text = f"{round(float(ev.delay), 1):g}"
            self.console.print(Text.assemble(
                ("  ⟳ ", "yellow"), (f"请求暂时失败，{delay_text}s 后重试（{ev.attempt}/{ev.max}）", "yellow"),
                " ", (short(ev.error, 100), "dim")))
        elif isinstance(ev, turn.Compact):
            self._show_compact(ev)
        elif isinstance(ev, turn.ProjectUpdated):
            self.console.print(Text(f"  ◇ 检测到 {ev.file} 已{'删除' if ev.deleted else '修改'}，"
                                    "本轮会把最新内容告诉模型", style="cyan"))
        elif isinstance(ev, turn.TurnEnd):
            self._show_turn_end(ev)

    def _show_compact(self, ev: turn.Compact) -> None:
        """上下文压缩：开始时由随后的 Status 显示等待动画，结束时提示压缩结果。"""
        if ev.stage == "start":
            return
        self.printer.end()
        if ev.stage == "done":
            self.console.print(Text.assemble(
                ("  ◇ ", "cyan"), (f"已将较早的 {ev.messages} 条消息压缩为摘要", "cyan"),
                (f"（约 {ev.before:,} → {ev.after:,} tokens）", "dim")))
        else:
            self.console.print(Text.assemble(
                ("  ⚠ ", "yellow"), (f"摘要生成失败，已省略较早的 {ev.messages} 条消息", "yellow"),
                " ", (short(ev.error, 100), "dim")))

    def _show_turn_end(self, ev: turn.TurnEnd) -> None:
        self.printer.end()
        e = ev.error
        if ev.interrupted:
            self.console.print("[yellow]已中断本轮回答[/]")
        elif isinstance(e, GraphRecursionError):
            limit = self.settings.agent.recursion_limit
            self.console.print(
                f"[yellow]已达到单轮最大步数（{limit}），已安全暂停。"
                "直接输入「继续」即可从当前进度接着执行，也可在 config.yaml 调大 agent.recursion_limit[/]"
            )
        elif e is not None:
            self.console.print(f"[red]出错：{type(e).__name__}: {escape(str(e))}[/]")
            from .graph import is_transient_error
            if is_transient_error(e):
                retries = self.settings.agent.stream_retries
                self.console.print(
                    f"[yellow]请求多次遇到网络中断、限流或服务端异常（已自动重试 {retries} 次），"
                    "请检查网络/代理或稍后重新发送；可在 config.yaml 调整 agent.stream_retries[/]"
                )
        u = ev.usage
        if u is not None and self.settings.cli.show_usage and u.calls:
            self.console.print(Text(format_usage_line(u, ev.elapsed), style="dim"))

    # ---------- 危险操作确认 ----------
    def _format_args(self, tool: str, args: dict):
        meta = next((t.metadata for t in self.rt.tools if t.name == tool), None) or {}
        preview = meta.get("preview")
        if preview is not None:
            try:
                text = preview(args)
            except Exception as e:
                text = f"预览生成失败：{type(e).__name__}: {e}"
            title_suffix = ""
            if tool in ("write_file", "edit_file", "multi_edit") and args.get("path"):
                title_suffix = f"：{args['path']}"
            lines = (text or "").splitlines()
            # 只有 unified diff 格式的预览（_unified_diff 生成，以 "--- "/"+++ " 文件头开头）才按
            # 行首的 -/+ 做红绿着色；write_file 对新建文件/追加展示的是原始内容而不是 diff，内容
            # 本身以 - 或 + 开头时（如 YAML 列表、Markdown 列表）不应被误判为删除/新增行。
            is_diff = len(lines) >= 2 and lines[0].startswith("--- ") and lines[1].startswith("+++ ")
            diff = Text()
            for line in clip_lines(text or "", 80).splitlines():
                style = None
                if is_diff:
                    style = "red" if line.startswith("-") and not line.startswith("---") else \
                            "green" if line.startswith("+") and not line.startswith("+++") else None
                diff.append(line + "\n", style=style)
            return Group(Text(f"{tool}{title_suffix}", style="bold"), diff) if lines else Text("（无内容）")
        if tool == "run_shell":
            items: list[Any] = []
            desc = str(args.get("description") or "").strip()
            if desc:
                items.append(Text.assemble(("说明：", "bold"), desc))
            items.append(Text("命令：", style="bold"))
            items.append(Syntax(str(args.get("command", "")), "bash", word_wrap=True))
            return Group(*items)
        if tool == "web_fetch":
            url = str(args.get("url") or "")
            items = [Text("URL：", style="bold"), Text(url, overflow="fold")]
            if not self.rt.approval.requires(tool) and web_fetch_needs_approval(args):
                try:
                    query_length = len(urlsplit(url).query)
                except ValueError:
                    query_length = 0
                items.append(Text(f"URL 过长（{len(url)} 字符）或查询参数过长（{query_length} 字符），"
                                  "可能在向外发送数据", style="yellow"))
            return Group(*items)
        mcp_renderable = format_mcp_approval_args(tool, args, tool_meta=meta)
        if mcp_renderable is not None:
            return mcp_renderable
        return Text(clip_lines(json.dumps(args, ensure_ascii=False, indent=2, default=str)))

    def approval_panel(self, value: dict) -> Panel:
        """需要确认的操作详情：命令、要写入的内容或修改的 diff。"""
        tool = value.get("tool", "?")
        display_tool = str(value.get("approval_key") or tool)
        subagent = value.get("subagent")
        source = f" [子智能体: {subagent['agent']} · {subagent['description']}]" if subagent else ""
        body: Any = self._format_args(tool, value.get("args") or {})
        if value.get("unsandboxed"):
            return Panel(Group(Text(UNSANDBOXED_WARNING, style="bold red"), body),
                         title=f"[bold red]需要确认{escape(source)}：{escape(display_tool)}[/]", border_style="red")
        matched_rule = str(value.get("matched_rule") or "").strip()
        if matched_rule:
            matched_source = str(value.get("matched_source") or "").strip()
            src_part = f"（来源：{matched_source}）" if matched_source else ""
            body = Group(body, Text(f"触发规则：{matched_rule}{src_part}", style="dim"))
        return Panel(body,
                     title=f"[bold yellow]需要确认{escape(source)}：{escape(display_tool)}[/]", border_style="yellow")

    def _ask_approval(self, value: dict) -> tuple[dict, bool]:
        self.printer.end()
        self.console.print(self.approval_panel(value))
        allow_key = str(value.get("approval_key") or value.get("tool") or "该工具")
        once = value.get("unsandboxed", False)
        if once and not sys.stdin.isatty():
            return {"approved": False, "feedback": "沙箱外执行需要在交互终端中确认。"}, False
        suggested = str(value.get("suggested_rule") or "").strip()
        project_part = f"  p=本项目始终允许 {escape(suggested)}" if suggested else ""
        hint = "是否允许本次沙箱外执行？ y=允许一次  n=拒绝  其他内容=拒绝并反馈给助手 › " if once else (
            f"[yellow]是否允许？[/] y=允许  n=拒绝  "
            f"a=本次运行始终允许 {escape(allow_key)}{project_part}  其他内容=拒绝并反馈给助手 › "
        )
        while True:
            ans = self.console.input(hint).strip()
            low = ans.lower()
            if not ans:
                continue
            if low in ("y", "yes", "是", "允许"):
                return {"approved": True}, False
            if not once and low in ("a", "always"):
                return {"approved": True}, True
            if not once and suggested and low in ("p", "project"):
                return {"approved": True, "project_rule": suggested}, False
            if low in ("n", "no", "否", "拒绝"):
                return {"approved": False}, False
            return {"approved": False, "feedback": ans}, False

    def _ask_question(self, value: dict) -> dict[str, Any] | None:
        """逐行显示结构化问题，按选项序号收集回答。"""
        self.printer.end()
        options = value["options"]
        multi_select = bool(value.get("multi_select", False))
        other_index = len(options) + 1

        table = Table(show_header=True, box=None, padding=(0, 1))
        table.add_column("序号", justify="right", style="cyan")
        table.add_column("选项", style="bold")
        table.add_column("说明")
        for index, option in enumerate(options, 1):
            table.add_row(str(index), str(option["label"]), str(option["description"]))
        table.add_row(str(other_index), "其他（自己输入）", "填写自定义回答")
        self.console.print(Panel(Group(Text(str(value["question"]), style="bold"), table),
                                 title="需要你决定", border_style="cyan"))

        hint = "[cyan]请选择序号（多选请用逗号分隔） › [/]" if multi_select else "[cyan]请选择序号 › [/]"
        while True:
            answer = self.console.input(hint).strip()
            try:
                indexes = [int(part.strip()) for part in answer.split(",")] if multi_select else [int(answer)]
            except ValueError:
                self.console.print(f"[yellow]请输入 1 至 {other_index} 之间的序号[/]")
                continue
            if not answer or not indexes or any(index < 1 or index > other_index for index in indexes):
                self.console.print(f"[yellow]请输入 1 至 {other_index} 之间的序号[/]")
                continue

            indexes = list(dict.fromkeys(indexes))
            selected = [str(option["label"]) for index, option in enumerate(options, 1) if index in indexes]
            text = ""
            if other_index in indexes:
                while not text:
                    text = self.console.input("[cyan]其他内容 › [/]").strip()
                    if not text:
                        self.console.print("[yellow]请填写其他内容[/]")
            return {"selected": selected, "text": text}

    def _ask_plan(self, value: dict) -> dict[str, Any] | None:
        """逐行模式下的实施计划审批：渲染 Markdown 面板，按 1-3 选择或直接输入修改意见。"""
        self.printer.end()
        self.console.print(plan_panel(value))
        for idx, (label, _) in enumerate(PLAN_CHOICES, 1):
            self.console.print(f"  [cyan]{idx}.[/] {label}")
        self.console.print("[dim]  直接输入文字回车 = 提出修改意见（保持计划模式） · Ctrl+C 取消并保持计划模式[/]")
        while True:
            try:
                ans = self.console.input("[#00afff]请选择（1-3 或输入修改意见） › [/]").strip()
            except (KeyboardInterrupt, EOFError):
                self.console.print(plan_result_text(None, interrupted=True))
                return None
            if not ans:
                continue
            if ans in ("1", "2", "3"):
                decision: dict[str, Any] = {"action": PLAN_CHOICES[int(ans) - 1][1]}
            else:
                decision = {"action": "revise", "feedback": ans}
            self.console.print(plan_result_text(decision))
            return decision

    def loop_detect_panel(self, value: dict) -> Panel:
        """死循环警告面板：展示重复失败的工具、次数、参数与最近报错。"""
        tool = str(value.get("tool") or "?")
        count = int(value.get("count") or 0)
        last_error = str(value.get("last_error") or "").strip()
        items: list[Any] = [
            Text(f"工具 {tool} 已连续 {count} 次以相同参数调用失败，模型正试图再次重复该调用。", style="bold yellow"),
            self._format_args(tool, value.get("args") or {}),
        ]
        if last_error:
            items.append(Text.assemble(("最近报错：", "bold"), short(last_error, 200)))
        return Panel(
            Group(*items),
            title=f"[bold yellow]检测到重复失败循环：{escape(tool)}[/]",
            border_style="yellow",
        )

    @staticmethod
    def loop_detect_result_text(decision: dict[str, Any] | None, *, interrupted: bool = False) -> Text:
        if interrupted or decision is None:
            return Text("  └ 已中断", style="yellow")
        action, feedback = normalize_loop_decision(decision)
        if action == "continue":
            return Text("  └ 允许继续再试一次", style="cyan")
        if action == "guide" and feedback:
            return Text(f"  └ 已拦截循环并附指导：{short(feedback, 80)}", style="yellow")
        return Text("  └ 已停止重复循环，要求模型换用其他方案", style="yellow")

    def _ask_loop_detect(self, value: dict) -> dict[str, Any] | None:
        """逐行模式下的死循环确认：1 停止、2 继续、直接输入文字附指导、Ctrl+C 中断。"""
        self.printer.end()
        self.console.print(self.loop_detect_panel(value))
        for idx, (label, _) in enumerate(LOOP_CHOICES, 1):
            self.console.print(f"  [yellow]{idx}.[/] {label}")
        self.console.print("[dim]  直接输入文字回车 = 拦截循环并向模型补充指导 · Ctrl+C 中断本轮[/]")
        while True:
            try:
                ans = self.console.input("[yellow]请选择（1-2 或输入指导） › [/]").strip()
            except (KeyboardInterrupt, EOFError):
                self.console.print(self.loop_detect_result_text(None, interrupted=True))
                return None
            if not ans:
                continue
            if ans in ("1", "2"):
                decision: dict[str, Any] = {"action": LOOP_CHOICES[int(ans) - 1][1]}
            else:
                decision = {"action": "guide", "feedback": ans}
            self.console.print(self.loop_detect_result_text(decision))
            return decision

    # ---------- 斜杠命令 ----------
    def _builtin_handlers(self) -> dict[str, Any]:
        return {
            "/help": self.cmd_help, "/h": self.cmd_help, "/?": self.cmd_help,
            "/new": self.cmd_new,
            "/sessions": self.cmd_sessions, "/ls": self.cmd_sessions,
            "/resume": self.cmd_resume,
            "/delete": self.cmd_delete,
            "/undo": self.cmd_undo,
            "/rewind": self.cmd_rewind,
            "/history": self.cmd_history,
            "/provider": self.cmd_provider, "/providers": self.cmd_provider,
            "/model": self.cmd_model, "/models": self.cmd_model,
            "/think": self.cmd_think, "/reasoning": self.cmd_think,
            "/usage": self.cmd_usage,
            "/tools": self.cmd_tools,
            "/tasks": self.cmd_tasks,
            "/todos": self.cmd_todos,
            "/agents": self.cmd_agents,
            "/skills": self.cmd_skills,
            "/mcp": self.cmd_mcp,
            "/plan": self.cmd_plan,
            "/permissions": self.cmd_permissions,
            "/sandbox": self.cmd_sandbox,
            "/approve": self.cmd_approve,
            "/config": self.cmd_config,
            "/clear": self.cmd_clear,
        }

    def _match_custom_command(self, cmd: str) -> CommandSpec | None:
        if cmd in self._builtin_handlers():
            return None
        commands = getattr(self.rt, "commands", None)
        return commands.get(cmd) if commands is not None else None

    def is_turn_command(self, line: str) -> bool:
        """判断斜杠输入是否会触发一轮对话执行（供 TUI 决定是否回显与进入运行态）。"""
        if not line.startswith("/"):
            return False
        parts = line.split(maxsplit=1)
        cmd, arg = parts[0].lower(), (parts[1].strip() if len(parts) > 1 else "")
        if cmd == "/plan":
            return is_plan_task_arg(arg)
        return self._match_custom_command(cmd) is not None

    def handle_command(self, line: str) -> None:
        parts = line.split(maxsplit=1)
        cmd, arg = parts[0].lower(), (parts[1].strip() if len(parts) > 1 else "")
        handler = self._builtin_handlers().get(cmd)
        if handler is None:
            custom = self._match_custom_command(cmd)
            if custom is not None:
                self._run_custom_command(custom, line, arg)
                return
            self.console.print(f"[red]未知命令 {escape(cmd)}[/]，输入 /help 查看可用命令")
            return
        try:
            handler(arg)
        except Exception as e:
            logger.exception("命令执行失败：%s", line)
            self.console.print(f"[red]命令执行失败：{escape(str(e))}[/]")

    def _run_custom_command(self, spec: CommandSpec, raw_line: str, raw_args: str) -> None:
        expanded = render_command_prompt(spec, raw_args)
        origin = build_command_origin(spec, raw_line)
        if spec.agent:
            self.run_subagent_command(spec, raw_line, raw_args, expanded, origin)
        else:
            self.run_turn(expanded, display_input=raw_line, command_origin=origin)

    def cmd_help(self, _: str) -> None:
        table = Table(show_header=False, box=None, padding=(0, 2))
        for c, desc in COMMANDS:
            table.add_row(Text(c, style="cyan"), desc)
        self.console.print(Panel(table, title="命令", border_style="cyan", expand=False))
        self.console.print("[dim]输入 /skills 查看已加载的技能与自定义命令[/]")

    def cmd_todos(self, _: str) -> None:
        todos = self.rt.todos()
        if not todos:
            self.console.print("当前没有任务清单")
            return

        statuses = {"pending": "待做", "in_progress": "进行中", "completed": "已完成"}
        table = Table(title="当前任务清单", title_justify="left")
        table.add_column("#", justify="right")
        table.add_column("任务")
        table.add_column("状态")
        for index, item in enumerate(todos, 1):
            table.add_row(str(index), Text(item["content"]), statuses[item["status"]])
        self.console.print(table)

    def cmd_agents(self, arg: str) -> None:
        self.console.print(render_agents(self.rt, arg))

    def cmd_skills(self, _: str) -> None:
        self.console.print(render_skills_overview(self.rt.skills, self.rt.commands))

    def cmd_new(self, _: str) -> None:
        sid = self.rt.new_session()
        self.printer.todos_updated(self.rt.todos())
        self.console.print(f"[green]已开始新会话[/] {sid}")

    def cmd_sessions(self, _: str) -> None:
        self.listing = self.rt.store.list(20)
        if not self.listing:
            self.console.print("[dim]暂无历史会话[/]")
            return
        table = Table(title="历史会话（最近 20 个）", title_justify="left")
        for col in ("#", "ID", "标题", "模型", "最后更新"):
            table.add_column(col)
        for i, s in enumerate(self.listing, 1):
            mark = " *" if s.thread_id == self.rt.thread_id else ""
            table.add_row(str(i), s.thread_id + mark, s.title, s.model, s.updated_at)
        self.console.print(table)
        self.console.print("[dim]用 /resume <序号或ID> 恢复会话（* 为当前会话）[/]")

    def _resolve_session(self, arg: str):
        if not arg:
            self.console.print("[yellow]请提供会话 ID 或序号（先用 /sessions 查看）[/]")
            return None
        if arg.isdigit() and self.listing and 1 <= int(arg) <= len(self.listing):
            return self.listing[int(arg) - 1]
        matches = self.rt.store.find(arg)
        if not matches:
            self.console.print(f"[red]找不到会话：{escape(arg)}[/]")
            return None
        if len(matches) > 1:
            self.console.print(f"[yellow]有 {len(matches)} 个会话匹配，请输入更完整的 ID[/]")
            return None
        return matches[0]

    def cmd_resume(self, arg: str) -> None:
        s = self._resolve_session(arg)
        if s is None:
            return
        self.rt.resume_session(s.thread_id)
        self.printer.todos_updated(self.rt.todos())
        self.console.print(f"[green]已恢复会话[/] {s.thread_id}：{escape(s.title)}")
        self.show_history(limit=10)

    def cmd_delete(self, arg: str) -> None:
        s = self._resolve_session(arg)
        if s is None:
            return
        background = self.rt.tool_ctx.background
        active = [t.task_id for t in background.list_tasks() if t.running and t.session_id == s.thread_id] \
            if background is not None else []
        if active:
            self.console.print(Text(
                f"会话仍有运行中的后台任务：{'、'.join(active)}。请先用 /tasks kill <任务ID> 结束后再删除。",
                style="yellow",
            ))
            return
        ans = self.console.input(f"确认删除会话 {s.thread_id}（{escape(s.title)}）？[y/N] ").strip().lower()
        if ans not in ("y", "yes", "是"):
            return
        subagent_threads = [f"sub:{s.thread_id}:{run.agent_id}"
                            for run in self.rt.store.list_subagent_runs(s.thread_id)]
        self.rt.store.delete(s.thread_id)
        try:
            self.rt.snapshots.delete_session(s.thread_id)
        except Exception:
            logger.exception("删除会话快照目录失败")
        try:
            self.rt.transcript.delete(s.thread_id)
        except OSError:
            logger.exception("删除对话记录文件失败")
        from .tools.shell import delete_session_tool_outputs
        for thread_id in (s.thread_id, *subagent_threads):
            try:
                delete_session_tool_outputs(self.settings.tools.shell_output_dir, thread_id)
            except Exception:
                logger.exception("删除工具输出目录失败")
        if background is not None:
            background.discard_session(s.thread_id)
        self.listing = [x for x in self.listing if x.thread_id != s.thread_id]
        self.console.print("[green]已删除[/]")
        if s.thread_id == self.rt.thread_id:
            self.cmd_new("")

    def _select_choice(self, title: str, labels: list[str], *, default: int = 0) -> int | None:
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            return None
        try:
            return arrow_select(title, labels, default=default)
        except Cancelled:
            return None

    def _confirm_snapshot_conflicts(self, conflicts) -> bool:
        self.console.print("[yellow]检测到以下文件在快照后被外部修改或删除：[/]")
        for line in render_conflicts_lines(conflicts):
            self.console.print(Text(line, style="yellow"))
        try:
            ans = self.console.input("是否仍要覆盖这些文件并继续还原？[y/N] ").strip().lower()
        except (KeyboardInterrupt, EOFError):
            return False
        return ans in ("y", "yes", "是")

    def cmd_undo(self, _: str) -> None:
        latest = self.rt.latest_file_turn()
        if latest is None:
            if not self.settings.memory.snapshots.enabled:
                self.console.print("[dim]文件快照已关闭（可在 config.yaml 的 memory.snapshots.enabled 中开启）[/]")
            else:
                self.console.print("[dim]当前会话暂无可撤销的文件改动[/]")
            return
        plan = self.rt.plan_file_restore(latest.turn_index)
        allow_conflicts = False
        if plan.conflicts:
            if not self._confirm_snapshot_conflicts(plan.conflicts):
                self.console.print("[dim]已取消撤销[/]")
                return
            allow_conflicts = True
        try:
            cp, _plan, result = self.rt.undo_last_file_turn(allow_conflicts=allow_conflicts)
        except SnapshotError as e:
            self.console.print(Text(str(e), style="red"))
            return
        header = f"已撤销轮次 #{cp.turn_index} 的文件改动（对话历史保持不变）："
        self.console.print(render_restore_summary(result, header=header))

    def cmd_rewind(self, arg: str) -> None:
        turns = self.rt.list_turns()
        if not turns:
            self.console.print("[dim]当前会话暂无可回退的轮次记录[/]")
            return

        parts = arg.split()
        target_cp = None
        explicit_scope = None

        if parts:
            raw_idx = parts[0].lstrip("#")
            if not raw_idx.isdigit():
                self.console.print("[red]用法：/rewind [轮次序号] [both|files|conversation][/]")
                return
            idx = int(raw_idx)
            target_cp = next((c for c in turns if c.turn_index == idx), None)
            if target_cp is None:
                self.console.print(f"[red]找不到轮次 #{idx}（可选：1..{turns[-1].turn_index}）[/]")
                return
            if len(parts) >= 2:
                explicit_scope = parse_rewind_scope(parts[1])
                if explicit_scope is None:
                    self.console.print(
                        "[red]未知回退方式，可选：both（对话与文件）/ files（仅文件）/ conversation（仅对话）[/]"
                    )
                    return
        else:
            labels = [format_turn_option(cp) for cp in turns]
            picked = self.choice_selector("选择要回退到的轮次（恢复到该轮发送之前）", labels, default=len(labels) - 1)
            if picked is None:
                if not sys.stdin.isatty() or not sys.stdout.isatty():
                    self.console.print(render_turns_table(turns))
                    self.console.print("[dim]非交互终端请指定参数：/rewind <轮次序号> [both|files|conversation][/]")
                else:
                    self.console.print("[dim]已取消回退[/]")
                return
            target_cp = turns[picked]

        scope = explicit_scope
        if scope is None:
            scope_labels = [label for label, _ in REWIND_SCOPE_CHOICES]
            picked_scope = self.choice_selector(f"选择回退轮次 #{target_cp.turn_index} 的方式", scope_labels, default=0)
            if picked_scope is None:
                if not sys.stdin.isatty() or not sys.stdout.isatty():
                    for i, (label, _) in enumerate(REWIND_SCOPE_CHOICES, 1):
                        self.console.print(f"  [cyan]{i}.[/] {label}")
                    try:
                        ans = self.console.input("请选择回退方式（1-3，回车取消）› ").strip()
                    except (KeyboardInterrupt, EOFError):
                        ans = ""
                    scope = parse_rewind_scope(ans) if ans else None
                if scope is None:
                    self.console.print("[dim]已取消回退[/]")
                    return
            else:
                scope = REWIND_SCOPE_CHOICES[picked_scope][1]

        allow_conflicts = False
        if scope in ("both", "files"):
            plan = self.rt.plan_file_restore(target_cp.turn_index)
            if plan.conflicts:
                if not self._confirm_snapshot_conflicts(plan.conflicts):
                    self.console.print("[dim]已取消回退[/]")
                    return
                allow_conflicts = True

        try:
            outcome = self.rt.rewind(target_cp.turn_index, scope=scope, allow_conflicts=allow_conflicts)
        except SnapshotError as e:
            self.console.print(Text(str(e), style="red"))
            return

        self.printer.todos_updated(self.rt.todos())
        self.printer.mode_changed(self.rt.mode)

        if scope == "conversation":
            self.console.print(
                f"[green]已将对话回退到轮次 #{target_cp.turn_index} 之前[/]"
                f"（磁盘文件未改动，当前保留 {outcome.restored_messages} 条消息）"
            )
            if outcome.used_shell:
                self.console.print(Text(SHELL_UNDO_WARNING, style="bold yellow"))
            return

        file_res = outcome.file_result
        if scope == "both":
            header = (
                f"已同时回退对话与文件到轮次 #{target_cp.turn_index} 之前"
                f"（当前保留 {outcome.restored_messages} 条消息）："
            )
        else:
            header = f"已回退轮次 #{target_cp.turn_index} 及之后的文件改动（对话历史保持不变）："

        if file_res is not None and (file_res.restored or file_res.deleted or file_res.skipped or file_res.warnings):
            self.console.print(render_restore_summary(file_res, header=header))
        else:
            self.console.print(Text(header.rstrip("：") + "（该范围无文件快照改动）", style="green"))
            if outcome.used_shell:
                self.console.print(Text(SHELL_UNDO_WARNING, style="bold yellow"))

    def cmd_history(self, arg: str) -> None:
        if not arg or arg.lower() in ("all", "全部"):
            self.show_history()
            return
        try:
            limit = int(arg)
        except ValueError:
            limit = 0
        if limit <= 0:
            self.console.print("[red]条数必须是正整数[/]，例如 /history 20；省略则显示全部")
            return
        self.show_history(limit=limit)

    def show_history(self, limit: int | None = None) -> None:
        msgs = self.rt.messages()
        if not msgs:
            self.console.print("[dim]当前会话暂无消息[/]")
            return
        if limit and len(msgs) > limit:
            self.console.print(f"[dim]……（省略前 {len(msgs) - limit} 条，/history 查看全部）[/]")
            msgs = msgs[-limit:]
        self.console.rule("[dim]会话记录[/]")
        for i, m in enumerate(msgs):
            if isinstance(m, HumanMessage):
                if i:
                    self.console.print()
                cmd_meta = command_origin_of(m)
                if cmd_meta is not None:
                    label = "技能命令" if cmd_meta.get("kind") == "skill" else "自定义命令"
                    raw_cmd = str(cmd_meta.get("input") or cmd_meta.get("command") or "")
                    self.console.print(Text.assemble(("› ", "bold cyan"), (raw_cmd, "cyan"), (f"  [{label}]", "dim")))
                    body = message_text(m)
                    if body and body != raw_cmd:
                        self.console.print(Padding(Text(short(body, 200), style="dim"), (0, 0, 0, 2)))
                else:
                    self.console.print(Text.assemble(("› ", "bold cyan"), message_text(m)))
            elif isinstance(m, AIMessage):
                _, text = extract_chunk(m)
                if text.strip():
                    self.console.print(bullet(Markdown(text.strip())))
                for tc in m.tool_calls:
                    self.console.print(tool_call_text(tc))
            elif isinstance(m, ToolMessage):
                self.console.print(tool_result_text(m, 120))
        self.console.rule()

    def _add_provider(self):
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            self.console.print("[red]添加提供商需要交互终端，请在终端中运行 /provider add。[/]")
            return None
        from .onboarding_ui import OnboardingUI

        return OnboardingUI(
            self.console,
            mode="in_chat",
            current_model=self.rt.model_name,
            workspace=self.settings.tools.workspace,
            config_path=self.settings.config_path,
        ).run_result()

    def cmd_provider(self, arg: str) -> None:
        sub = arg.strip().lower()
        if sub == "delete" or sub.startswith("delete "):
            self._delete_model_or_provider("provider", arg.partition(" ")[2].strip())
            return
        if not sub:
            counts: dict[str, int] = {name: 0 for name in self.settings.providers}
            ungrouped = 0
            for mc in self.settings.models.values():
                if mc.provider_name and mc.provider_name in counts:
                    counts[mc.provider_name] += 1
                else:
                    ungrouped += 1
            if not self.settings.providers:
                if ungrouped:
                    self.console.print(
                        f"[dim]暂无已命名的提供商（当前有 {ungrouped} 个未分组模型），输入 /provider add 添加[/]"
                    )
                else:
                    self.console.print("[dim]暂无已配置的提供商，输入 /provider add 添加[/]")
                return
            table = Table(title="提供商列表", title_justify="left")
            for col in ("名称", "接口协议", "Base URL", "模型数", "状态"):
                table.add_column(col)
            for name, pc in self.settings.providers.items():
                status = "[green]可用[/]" if pc.available else f"[red]缺少 {', '.join(pc.missing_fields())}[/]"
                table.add_row(
                    escape(name),
                    protocol_label(pc.protocol),
                    escape(pc.base_url or "-"),
                    str(counts.get(name, 0)),
                    status,
                )
            self.console.print(table)
            if ungrouped:
                self.console.print(f"[dim]另有 {ungrouped} 个未分组模型，输入 /model 查看[/]")
            self.console.print("[dim]用 /provider add 添加 · /provider delete 删除 · /model 选择或删除模型[/]")
            return

        if sub != "add":
            self.console.print("[yellow]用法：/provider 或 /provider add 或 /provider delete [名称][/]")
            return

        result = self.provider_adder()
        if result is None or not result.saved:
            self.console.print("[dim]已取消，没有保存任何内容。[/]")
            return

        providers, models = load_providers_and_models(self.settings.config_path)
        self.rt.reload_models(providers, models)
        names = "、".join(result.model_names)
        if result.selected_model:
            try:
                select_model(self.rt, result.selected_model, self.rt.reasoning_for(result.selected_model))
            except ConfigError as e:
                self.console.print(f"[green]已添加提供商[/] {escape(result.provider_name)}：{escape(names)}")
                self.console.print(f"[red]自动切换模型失败：{escape(str(e))}[/]")
                return
            mc = self.rt.model_config
            self.console.print(
                f"[green]已添加提供商[/] {escape(result.provider_name)}（{escape(names)}），"
                f"已切换当前模型为 {escape(mc.name)}（推理 {self.rt.reasoning_level}），当前会话上下文保留"
            )
            return
        self.console.print(
            f"[green]已添加提供商[/] {escape(result.provider_name)}：{escape(names)}"
            "[dim]（输入 /model 选择切换）[/]"
        )

    def model_choice_groups(self) -> list[ModelChoiceGroup]:
        """按提供商分组组装模型选择项；旧配置中未关联提供商的模型归入末尾的“未分组”。"""
        grouped: dict[str, list[ModelChoiceItem]] = {name: [] for name in self.settings.providers}
        ungrouped: list[ModelChoiceItem] = []
        for name, mc in self.settings.models.items():
            item = ModelChoiceItem(
                name=name,
                model_id=mc.model or "-",
                reasoning=self.rt.reasoning_for(name),
                available=mc.available,
                missing_fields=tuple(mc.missing_fields()),
                current=(name == self.rt.model_name),
                provider_type=mc.provider,
            )
            if mc.provider_name and mc.provider_name in grouped:
                grouped[mc.provider_name].append(item)
            else:
                ungrouped.append(item)

        groups: list[ModelChoiceGroup] = []
        for pname, pc in self.settings.providers.items():
            items = grouped.get(pname) or []
            if not items:
                continue
            subtitle = protocol_label(pc.protocol)
            if pc.base_url:
                subtitle = f"{subtitle} · {pc.base_url}"
            groups.append(ModelChoiceGroup(title=pname, subtitle=subtitle, items=items))
        if ungrouped:
            groups.append(ModelChoiceGroup(title="未分组", items=ungrouped))
        return groups

    def _print_grouped_models(self, groups: Sequence[ModelChoiceGroup]) -> None:
        self.console.print("[bold]模型列表[/]")
        for group in groups:
            header = Text.assemble(("● ", "cyan"), (group.title, "bold cyan"))
            if group.subtitle:
                header.append(f"  {group.subtitle}", style="dim")
            self.console.print()
            self.console.print(header)
            id_counts: dict[str, int] = {}
            for item in group.items:
                key = item.model_id or item.name
                id_counts[key] = id_counts.get(key, 0) + 1
            table = Table(show_header=False, box=None, padding=(0, 2))
            for _ in range(4):
                table.add_column()
            for item in group.items:
                cur = "*" if item.current else " "
                primary, alias = format_model_label(
                    item.name, item.model_id, duplicate_model_id=id_counts[item.model_id or item.name] > 1,
                )
                label = escape(primary) + (f"[dim]{escape(alias)}[/]" if alias else "")
                status = "[green]可用[/]" if item.available else f"[red]缺少 {', '.join(item.missing_fields)}[/]"
                table.add_row(f"  {cur}", label, f"推理 {item.reasoning}", status)
            self.console.print(table)
        self.console.print()
        self.console.print("[dim]/model 选择模型与推理强度 · Delete 删除选中模型 · /provider add 添加提供商[/]")

    def _select_removal(self, title: str, labels: list[str]) -> int | None:
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            self.console.print(Text("请指定要删除的名称：" + "、".join(labels), style="yellow"))
            return None
        try:
            return arrow_select(title, labels)
        except Cancelled:
            return None

    def _delete_model_or_provider(self, kind: str, name: str) -> None:
        entries = self.settings.providers if kind == "provider" else self.settings.models
        label = "提供商" if kind == "provider" else "模型"
        if not entries:
            self.console.print(f"[yellow]暂无可删除的{label}[/]")
            return
        if not name:
            names = list(entries)
            index = self.removal_selector(f"选择要删除的{label}", names)
            if index is None:
                return
            name = names[index]
        if name not in entries:
            self.console.print(Text(f"找不到{label}：{name}", style="red"))
            return
        models = ([key for key, mc in self.settings.models.items() if mc.provider_name == name]
                  if kind == "provider" else [name])
        if len(models) == len(self.settings.models):
            self.console.print("[yellow]至少保留一个模型，请先添加替代模型后再删除。[/]")
            return
        detail = f"，以及下属模型：{'、'.join(models)}" if kind == "provider" and models else ""
        self.console.print(Text(f"将删除{label} {name}{detail}。", style="yellow"))
        answer = self.console.input("确认删除？[y/N] ").strip().lower()
        if answer not in ("y", "yes", "是"):
            self.console.print("[dim]已取消删除[/]")
            return
        current = delete_models(self.rt, models, provider=name if kind == "provider" else None)
        self.console.print(Text(f"已删除{label} {name}，当前模型：{current}。", style="green"))

    def _select_model(self, groups: Sequence[ModelChoiceGroup]) -> tuple[str, str] | ModelDeletion | None:
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            self._print_grouped_models(groups)
            return None
        try:
            return select_grouped_model(groups)
        except Cancelled:
            return None

    def cmd_model(self, arg: str) -> None:
        if arg.strip():
            self.console.print(
                "[yellow]请直接输入 /model 打开模型选择界面，使用 Delete 删除选中模型[/]"
            )
            return
        groups = self.model_choice_groups()
        if not groups:
            self.console.print("[dim]暂无已配置的模型，输入 /provider add 添加提供商[/]")
            return
        picked = self.model_selector(groups)
        if picked is None:
            return
        if isinstance(picked, ModelDeletion):
            try:
                current = delete_models(self.rt, [picked.name])
            except (ConfigError, OSError) as e:
                self.console.print(Text(f"删除模型失败：{e}", style="red"))
                return
            self.console.print(Text(f"已删除模型 {picked.name}，当前模型：{current}。", style="green"))
            return
        name, reasoning = picked
        old_name = self.rt.model_name
        old_reasoning = self.rt.reasoning_level
        try:
            select_model(self.rt, name, reasoning)
        except (ConfigError, OSError) as e:
            self.console.print(Text(f"切换并保存模型失败：{e}", style="red"))
            return
        if name == old_name and reasoning == old_reasoning:
            mc = self.rt.model_config
            primary, alias = format_model_label(mc.name, mc.model)
            self.console.print(f"[dim]当前已是 {escape(primary + alias)}（推理 {reasoning}）[/]")
            return
        mc = self.rt.model_config
        primary, alias = format_model_label(mc.name, mc.model)
        display = primary + alias
        if name == old_name:
            self.console.print(
                f"[green]{escape(display)} 的推理强度已设为[/] {self.rt.reasoning_level}"
                "[dim]（已保存，下次启动继续使用）[/]"
            )
            return
        details = [f"{mc.provider_name}" if mc.provider_name else "", f"推理 {self.rt.reasoning_level}"]
        detail_text = "，".join(part for part in details if part)
        self.console.print(
            f"[green]已切换到[/] {escape(display)}（{escape(detail_text)}），"
            "当前会话上下文保留，已记住本次选择"
        )

    def cmd_think(self, arg: str) -> None:
        if not arg:
            self.console.print(f"模型 {self.rt.model_name} 当前推理强度：[cyan]{self.rt.reasoning_level}[/]"
                               f"（可选：{' / '.join(REASONING_LEVELS)}）")
            if self.rt.model_config.provider == "deepseek":
                self.console.print("[dim]DeepSeek 只区分开/关：off 为关闭，其他级别均为开启[/]")
            return
        try:
            select_model(self.rt, self.rt.model_name, arg)
        except ConfigError as e:
            self.console.print(f"[red]{escape(str(e))}[/]")
            return
        self.console.print(f"[green]{self.rt.model_name} 的推理强度已设为[/] {self.rt.reasoning_level}"
                           "[dim]（已保存，下次启动继续使用）[/]")

    @staticmethod
    def _usage_cells(u: Usage) -> list[str]:
        cache = f"{fmt_tokens(u.cache_read)}（{u.cache_rate:.0%}）" if u.input else fmt_tokens(u.cache_read)
        return [str(u.calls), fmt_tokens(u.input), cache, fmt_tokens(u.output),
                fmt_tokens(u.reasoning), fmt_tokens(u.total)]

    def cmd_usage(self, _: str) -> None:
        scopes = [
            ("当前会话", self.rt.usage.by_model(thread_id=self.rt.thread_id)),
            ("今天", self.rt.usage.by_model(day=date.today().isoformat())),
            ("全部", self.rt.usage.by_model()),
        ]
        table = Table(title="Token 用量", title_justify="left")
        table.add_column("范围")
        table.add_column("模型")
        for col in ("调用", "输入", "缓存命中", "输出", "推理", "合计"):
            table.add_column(col, justify="right")
        for scope, rows in scopes:
            if not rows:
                table.add_row(scope, "[dim]暂无[/]", *[""] * 6)
            else:
                total = Usage()
                for i, r in enumerate(rows):
                    total.add(r.usage)
                    label = Text.assemble((r.profile, "cyan"), " ", (r.model, "dim"))
                    table.add_row(scope if i == 0 else "", label, *self._usage_cells(r.usage))
                if len(rows) > 1:
                    table.add_row("", Text("小计", style="bold"), *self._usage_cells(total))
            table.add_section()
        self.console.print(table)
        self.console.print("[dim]输入包含缓存命中部分；推理 token 计入输出。[/]")

    def cmd_tools(self, _: str) -> None:
        table = Table(title="可用工具", title_justify="left")
        table.add_column("名称", style="cyan")
        table.add_column("只读")
        table.add_column("需确认")
        table.add_column("说明")
        for t in self.rt.tools:
            need = "是" if self.rt.approval.requires(t.name) else \
                   "按参数" if t.name in self.rt.approval.arg_rules else ""
            if t.name in self.rt.approval.session_allowed:
                need = "已始终允许"
            meta = t.metadata or {}
            read_only = "是" if meta.get("read_only") else ("按参数" if callable(meta.get("read_only_when")) else "")
            table.add_row(t.name, read_only, need, (t.description or "").strip().splitlines()[0])
        self.console.print(table)
        if self.rt.mode == "plan":
            self.console.print("[#00afff]注意：当前处于计划模式（只读），非只读工具将被拦截[/]")
        elif not self.rt.approval.enabled:
            self.console.print("[yellow]注意：危险操作确认已关闭[/]")

    def cmd_tasks(self, arg: str) -> None:
        background = self.rt.tool_ctx.background
        if background is None:
            self.console.print("[dim]Shell 已关闭，后台任务不可用[/]")
            return
        args = arg.split()
        if args:
            if len(args) != 2 or args[0].lower() != "kill":
                self.console.print("[yellow]用法：/tasks 或 /tasks kill <任务ID>[/]")
                return
            from .tools.shell import format_background_output

            try:
                result = format_background_output(*background.stop(args[1]), self.settings.tools.max_output_chars)
            except (OSError, ValueError, RuntimeError) as exc:
                self.console.print(Text(f"错误：{exc}", style="red"))
                return
            self.console.print(Text(result.text, style="red" if result.is_error else ""))
            return
        tasks = background.list_tasks()
        if not tasks:
            self.console.print("[dim]暂无后台任务[/]")
            return
        table = Table(title="后台任务", title_justify="left")
        for name in ("ID", "状态", "命令 / 说明", "启动目录"):
            table.add_column(name)
        for task in tasks:
            state = "运行中" if task.running else ("已结束" if task.stop_reason else "已退出")
            if not task.running:
                state += f" · 退出码 {task.returncode}"
            style = "yellow" if task.running else ("red" if task.error else "dim")
            table.add_row(
                Text(task.task_id, style="cyan"), Text(state, style=style),
                Text(short(task.description or task.command, 100)), Text(short_path(task.cwd)),
            )
        self.console.print(table)
        self.console.print("[dim]用 /tasks kill <任务ID> 结束任务[/]")

    def set_mode(self, mode: ExecutionMode, *, clear_session_allowed: bool = False) -> ExecutionMode:
        """切换四态运行模式。只能在两轮之间或计划审批结束时调用：同一轮内审批策略不能随意变化。"""
        target = self.rt.set_mode(mode, clear_session_allowed=clear_session_allowed)
        self.printer.mode_changed(target)
        return target

    def cmd_sandbox(self, arg: str) -> None:
        ctx = self.rt.tool_ctx
        enabled = any(tool.name == "run_shell" for tool in self.rt.tools)
        if arg and enabled:
            if self._runner is not None:
                self.console.print("[yellow]请等当前轮次结束后再切换沙箱模式[/]")
                return
            try:
                ctx.sandbox_mode = normalize_sandbox_mode(arg.lower())
            except ValueError:
                self.console.print(Text(f"用法：/sandbox [{' | '.join(SANDBOX_MODES)}]", style="yellow"))
                return
        self.console.print(render_sandbox_status(ctx, enabled=enabled))

    def cmd_permissions(self, arg: str) -> None:
        raw = arg.strip().lower()
        if not raw:
            engine = getattr(self.rt, "permissions", None) or getattr(self.rt.approval, "engine", None)
            if engine is None:
                self.console.print("[dim]当前未启用规则权限引擎[/]")
                return
            self.console.print(
                render_permissions_overview(
                    engine,
                    mode=self._runtime_mode(),
                    mode_label_text=mode_label(self._runtime_mode()),
                    session_allowed=self.rt.approval.session_allowed,
                    require_approval=self.rt.approval.required,
                )
            )
            return
        if raw == "reload":
            if self._runner is not None:
                self.console.print(
                    "[yellow]回答期间不能重新加载权限规则，请等当前轮次结束后再执行 /permissions reload[/]"
                )
                return
            engine = self.rt.reload_permissions()
            grouped = engine.all_rules()
            self.console.print(
                f"[green]已重新加载权限规则[/]（已加载 {len(engine.loaded_files)} 个配置文件，"
                f"deny {len(grouped['deny'])} / ask {len(grouped['ask'])} / allow {len(grouped['allow'])} 条）"
            )
            for warning in engine.warnings:
                self.console.print(Text(f"警告：{warning}", style="yellow"))
            return
        self.console.print("[yellow]用法：/permissions 或 /permissions reload[/]")

    def set_approval(self, enabled: bool) -> None:
        """开关危险操作确认。开启时切回默认模式并清掉“本次运行始终允许”。"""
        self.set_mode("default" if enabled else "auto", clear_session_allowed=enabled)

    def cmd_mcp(self, arg: str) -> None:
        interactive = self.mcp_prompt_fn is not None or (sys.stdin.isatty() and sys.stdout.isatty())
        handle_mcp_command(
            self.rt,
            arg,
            self.console,
            interactive=interactive,
            prompt_fn=self.mcp_prompt_fn,
        )

    def cmd_plan(self, arg: str) -> None:
        raw = arg.strip()
        low = raw.lower()
        if low in ("", "on", "开"):
            self.set_mode("plan")
            self.console.print(
                "[#00afff]已进入计划模式（只读）[/]：禁止修改文件与运行命令，"
                "调研后调用 submit_plan 审批执行；输入 /plan off 退出"
            )
            return
        if low in ("off", "关"):
            self.set_mode("default")
            self.console.print("[green]已退出计划模式，恢复默认模式（需审批）[/]")
            return
        self.set_mode("plan")
        self.console.print("[#00afff]已进入计划模式（只读）[/]")
        self.run_turn(raw)

    def cmd_approve(self, arg: str) -> None:
        a = arg.lower()
        if a in ("on", "开"):
            self.set_approval(True)
            self.console.print("[green]已开启危险操作确认[/]")
        elif a in ("off", "关"):
            self.set_approval(False)
            self.console.print("[yellow]已关闭危险操作确认。拒绝规则仍生效，沙箱外执行仍需单次确认。[/]")
        else:
            state = "开启" if self.rt.approval.enabled else "关闭"
            extra = "（当前处于计划模式）" if self.rt.mode == "plan" else ""
            self.console.print(f"危险操作确认当前为：{state}{extra}（用法：/approve on|off）")

    def cmd_config(self, _: str) -> None:
        s = self.settings
        table = Table(show_header=False, box=None, padding=(0, 2))
        rows = [
            ("配置文件", str(s.config_path)),
            ("智能体名称", s.agent.name),
            (
                "当前模型",
                f"{self.rt.model_name}（{self.rt.model_config.provider_name or self.rt.model_config.provider}"
                f" / {self.rt.model_config.model}）",
            ),
            ("推理强度", self.rt.reasoning_level),
            ("运行模式", mode_label(self._runtime_mode())),
            ("权限规则", self._permissions_desc()),
            ("当前会话", self.rt.thread_id),
            ("工作目录", str(s.tools.workspace)),
            ("项目上下文", self._project_desc()),
            ("会话数据库", str(s.memory.db_path)),
            ("对话记录", str(self.rt.transcript.path(self.rt.thread_id)) if s.memory.transcripts_enabled else "已关闭"),
            (
                "文件快照",
                f"{s.memory.snapshots.dir}（每会话最多保留 {s.memory.snapshots.max_turns_per_session} 轮）"
                if s.memory.snapshots.enabled else "已关闭",
            ),
            ("日志文件", str(s.logging.file or "-")),
            ("单轮最大步数", str(s.agent.recursion_limit)),
            ("上下文窗口", self._context_desc()),
            ("早期对话摘要", self._summary_desc()),
            ("需确认的工具", ", ".join(sorted(self.rt.approval.required)) or "-"),
            ("禁用的工具", ", ".join(s.tools.disabled) or "-"),
            ("流式输出", "是" if s.cli.stream else "否"),
        ]
        for k, v in rows:
            table.add_row(Text(k, style="dim"), v)
        self.console.print(Panel(table, title="当前配置", border_style="cyan", expand=False))

    def _permissions_desc(self) -> str:
        engine = getattr(self.rt, "permissions", None) or getattr(self.rt.approval, "engine", None)
        if engine is None:
            return "-"
        grouped = engine.all_rules()
        return (
            f"deny {len(grouped['deny'])} / ask {len(grouped['ask'])} / allow {len(grouped['allow'])} 条"
            f"（已加载 {len(engine.loaded_files)} 个 settings.yaml）"
        )

    def _context_desc(self) -> str:
        c = self.settings.agent.context
        window = self.rt.model_config.context_window or c.window
        clear = f"清理 {c.clear_keep_turns} 轮前的工具输出，" if c.clear_keep_turns else ""
        return f"{window:,} tokens（{c.high:.0%} 触发压缩 → {c.low:.0%}，{clear}较早对话压缩为摘要）"

    def _project_desc(self) -> str:
        p = self.settings.agent.project
        try:
            ctx = self.rt.project_info()
        except Exception:
            return "-"
        if ctx.project_file:
            note = "，已截断" if ctx.project_truncated else ""
            doc = f"{ctx.project_file.name}（{len(ctx.project_text):,} 字{note}）"
        else:
            doc = f"未找到 {p.file}" if p.file else "未启用项目说明"
        git = "git 状态" if ctx.git else ("非 git 仓库" if p.git_status else "未启用 git 状态")
        return f"{doc} + {git}（会话开始时的快照）"

    def _summary_desc(self) -> str:
        try:
            summary, cut = self.rt.context_info()
        except Exception:
            return "-"
        return f"已将较早的 {cut} 条消息压缩为摘要（约 {len(summary):,} 字）" if cut else "无"

    def cmd_clear(self, _: str) -> None:
        self.console.clear()


# ====================== 入口 ======================
def setup_logging(settings: Settings) -> None:
    root = logging.getLogger()
    root.setLevel(getattr(logging, settings.logging.level, logging.INFO))
    for h in list(root.handlers):
        root.removeHandler(h)
    if settings.logging.file:
        settings.logging.file.parent.mkdir(parents=True, exist_ok=True)
        handler = logging.FileHandler(settings.logging.file, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        root.addHandler(handler)
    else:
        root.addHandler(logging.NullHandler())
    for noisy in ("httpx", "httpcore", "openai"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


SUBCOMMANDS = ("init", "doctor")


def bundled_ripgrep_version() -> str | None:
    """exe 自带的 ripgrep 版本号：读打包时放进 mimir/bin 的 ripgrep.txt 第一行。

    只在 PyInstaller 打包的 exe 里有值；pip / pipx 安装时即使 PATH 里有 rg 也返回 None
    （那不是“内置”的，PATH 里的 rg 看 mimir doctor）。不在运行时执行 rg --version：
    --version 要快，而且版本号在打包时就已确定。读不到时返回 None，不报错。
    """
    if not getattr(sys, "frozen", False):
        return None
    from .tools.search import bundled_bin_dir  # 延迟导入：search 依赖 langchain_core

    d = bundled_bin_dir()
    if d is None:
        return None
    try:
        first = (d / "ripgrep.txt").read_text(encoding="utf-8").splitlines()[0].strip()
    except (OSError, IndexError, UnicodeDecodeError):
        return None
    return first or None


def version_text() -> str:
    text = f"mimir {__version__}"
    rg = bundled_ripgrep_version()
    return f"{text}\n内置 ripgrep {rg}" if rg else text


class _VersionAction(argparse.Action):
    """和 argparse 自带的 version 动作一样打印到 stdout 后退出，但保留换行
    （自带的会经过 HelpFormatter 重新折行，把多行版本信息挤成一行）。"""

    def __init__(self, option_strings, dest=argparse.SUPPRESS, default=argparse.SUPPRESS,
                 help="show program's version number and exit"):
        super().__init__(option_strings, dest=dest, default=default, nargs=0, help=help)

    def __call__(self, parser, namespace, values, option_string=None):
        print(version_text())
        parser.exit()


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="mimir", description="Mimir —— 基于 LangChain + LangGraph 的个人 CLI 智能体",
        epilog="子命令：mimir init（添加模型 / --import 导入旧版本配置）、mimir doctor（检查环境、模型和搜索）",
    )
    p.add_argument("-c", "--config", help="配置文件路径（默认为 ~/.mimir/config.yaml，可用环境变量 MIMIR_HOME 改目录）")
    p.add_argument("-m", "--model", help="使用的模型名称（配置中 models 的键名）")
    p.add_argument("-t", "--think", choices=REASONING_LEVELS, help="本次运行的推理强度（覆盖配置）")
    p.add_argument("-w", "--workspace", help="文件/命令工具的工作目录（默认为当前目录）")
    g = p.add_mutually_exclusive_group()
    g.add_argument("-r", "--resume", metavar="ID", help="恢复指定会话（ID 或 ID 前缀）")
    g.add_argument("--continue", dest="cont", action="store_true", help="继续最近一次会话")
    p.add_argument("-p", "--prompt", help="单次提问，回答后退出")
    p.add_argument("--yolo", action="store_true", help="跳过常规审批，沙箱外执行仍需单次确认（慎用）")
    p.add_argument("-V", "--version", action=_VersionAction)
    return p.parse_args(argv)


def _create_runtime(settings: Settings, args: argparse.Namespace, console: Console) -> AgentRuntime:
    default = settings.agent.default_model
    candidates = [args.model] if args.model else [default, *[n for n in settings.models if n != default]]
    mcp_interactive = args.prompt is None and sys.stdin.isatty() and sys.stdout.isatty()
    errors = []
    for name in candidates:
        try:
            rt = AgentRuntime(
                settings,
                name,
                approval_enabled=not args.yolo,
                reasoning=args.think,
                mcp_interactive=mcp_interactive,
                mcp_console=console,
            )
        except ConfigError as e:
            errors.append(str(e))
            continue
        if errors:
            console.print(f"[yellow]{escape(errors[0])}，已改用模型 {name}[/]")
        return rt
    raise ConfigError("没有可用的模型：\n  " + "\n  ".join(errors)
                      + "\n运行 mimir doctor 查看原因，或运行 mimir init 重新添加模型")


def run_subcommand(name: str, rest: list[str]) -> int:
    p = argparse.ArgumentParser(prog=f"mimir {name}")
    if name == "init":
        p.description = "在终端界面中连接模型服务、选择模型并保存到 ~/.mimir/。可重复运行以添加模型。"
        p.add_argument("--import", dest="import_dir", metavar="DIR",
                       help="从旧版本的目录（含 config.yaml、.env、data/）导入模型、设置和会话数据，原目录不改动")
    else:
        p.description = "检查运行环境、配置文件、模型连接和联网搜索。"
        p.add_argument("-c", "--config", help="要检查的配置文件（默认为 ~/.mimir/config.yaml）")
        p.add_argument("--offline", action="store_true", help="不测试模型和搜索连接")
    a = p.parse_args(rest)
    console = Console()
    if name == "init":
        return run_import(console, Path(a.import_dir)) if a.import_dir else run_init(console)
    return run_doctor(console, a.config, offline=a.offline)


def main(argv: list[str] | None = None) -> int:
    if sys.platform == "win32":
        for stream in (sys.stdout, sys.stderr):
            try:
                reconfigure = getattr(stream, "reconfigure", None)
                if callable(reconfigure):
                    reconfigure(encoding="utf-8")
            except Exception:
                pass
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in SUBCOMMANDS:
        return run_subcommand(argv[0], argv[1:])
    args = parse_args(argv)
    console = Console()
    onboarded = False
    try:
        try:
            settings = load_settings(args.config, workspace=args.workspace)
        except SetupRequired:
            # 第一次运行：交互终端里直接进入配置向导；单次提问 / 管道输入时只提示
            if args.prompt is not None or not sys.stdin.isatty() or not sys.stdout.isatty():
                raise
            if run_init(console, start_chat=True, workspace=args.workspace) != 0:
                return 1
            onboarded = True
            settings = load_settings(args.config, workspace=args.workspace)
        setup_logging(settings)
        runtime = _create_runtime(settings, args, console)
    except ConfigError as e:
        console.print(f"[red]配置错误：[/]{escape(str(e))}")
        return 1

    allow_questions = sys.stdin.isatty() and not args.prompt
    cli = AgentCLI(runtime, console, allow_questions=allow_questions)
    cli.onboarding_complete = onboarded
    try:
        if args.resume or args.cont:
            sessions = runtime.store.find(args.resume) if args.resume else runtime.store.list(1)
            if len(sessions) == 1:
                runtime.resume_session(sessions[0].thread_id)
            else:
                console.print("[yellow]未找到唯一匹配的会话，已开始新会话[/]")
        if args.prompt:
            cli._show_sandbox_startup(single_prompt=True)
            cli.run_turn(args.prompt)
        else:
            if args.resume or args.cont:
                cli.show_history(limit=10)
            cli.loop()
    finally:
        runtime.close()
    return 0
