"""执行一轮对话：驱动 LangGraph 运行，把过程转换成事件交给界面。

界面只负责显示事件、回答危险操作确认和用户问题，不直接接触 LangGraph。同一套执行逻辑可以配不同的界面：
现在的逐行输出、输入框固定在底部的界面，以及以后的无头模式。

中断：界面调用 `TurnRunner.cancel()`（可以从其他线程调用），模型输出或确认阶段停止请求；
工具执行阶段先收尾并保存本批结果，再结束本轮。本轮以 `TurnEnd(interrupted=True)` 结束，
KeyboardInterrupt 也按中断处理。
"""
from __future__ import annotations

import logging
import signal
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langgraph.types import Command

from .graph import extract_chunk
from .permissions import PermissionEngine
from .plan import (
    MODE_CYCLE,
    PLAN_EDIT_TOOLS,
    ExecutionMode,
    ModeReminderKind,
    plan_mode_reminder_for_turn,
    with_mode_reminder,
)
from .usage import Usage

logger = logging.getLogger("mimir")

THINKING = "思考中…"
RUNNING_TOOLS = "执行工具…"
RECONNECTING = "重新连接中…"


# ====================== 事件 ======================
@dataclass
class Status:
    """Agent 当前在做什么，界面显示在等待动画后面。"""
    text: str


@dataclass
class ReasoningDelta:
    """一段思考过程。"""
    text: str


@dataclass
class TextDelta:
    """一段正文。"""
    text: str


@dataclass
class ToolCall:
    """模型发起的一次工具调用（LangChain 的 tool_call 字典：name / args / id）。"""
    call: Mapping[str, Any]


@dataclass
class ToolOutput:
    """工具执行过程中的实时增量输出（如 run_shell 的 stdout / stderr，保留 ANSI 颜色）。"""
    call_id: str
    text: str


@dataclass
class ToolResult:
    """一次工具调用的结果。"""
    message: ToolMessage


@dataclass
class TodosUpdated:
    """工具节点保存后的当前任务清单。"""
    todos: list[dict]


@dataclass
class Retry:
    """模型请求连接中断，即将重试。界面应丢弃这次请求已显示的半截输出。"""
    attempt: int
    max: int
    delay: float
    error: str


@dataclass
class Compact:
    """上下文压缩。stage：start / done / failed。"""
    stage: str
    messages: int
    before: int = 0
    after: int = 0
    error: str = ""


@dataclass
class ProjectUpdated:
    """项目说明文件（MIMIR.md 等）在会话中途被修改或删除，本轮会把最新内容告诉模型。"""
    file: str
    deleted: bool


@dataclass
class SubagentProgress:
    """子智能体执行进度，供终端动态区实时展示。"""
    call_id: str
    agent_id: str
    agent: str
    description: str
    step: int
    activity: str = ""
    done: bool = False
    error: bool = False
    input_tokens: int = 0
    output_tokens: int = 0
    elapsed_ms: int = 0


@dataclass
class ModeChanged:
    """运行模式发生变化（如计划获批退出计划模式），供界面实时刷新状态栏。"""
    mode: str


@dataclass
class TurnEnd:
    """本轮结束。interrupted：被用户中断；error：出错时的异常。"""
    usage: Usage | None
    elapsed: float
    interrupted: bool = False
    error: Exception | None = None


Event = (
    Status | ReasoningDelta | TextDelta | ToolCall | ToolOutput | ToolResult | TodosUpdated
    | Retry | Compact | ProjectUpdated | SubagentProgress | ModeChanged | TurnEnd
)
Emit = Callable[[Event], None]
# 危险操作确认：收到 interrupt 的值（tool / args / id），返回 (决定, 是否本次运行始终允许该工具)
Approver = Callable[[dict], tuple[Any, bool]]
Questioner = Callable[[dict], dict | None]
PlanApprover = Callable[[dict], dict[str, Any] | None]
LoopApprover = Callable[[dict], dict[str, Any] | None]


class TurnCancelled(Exception):
    """界面请求中断本轮。"""


class TurnBridge:
    """本轮工具与主界面之间的通道：串行审批，子调用临时免批与项目规则沉淀不改变父图重放条件。"""

    def __init__(self, runner: TurnRunner, always_allow: set[str]):
        self._runner = runner
        self._always_allow = always_allow
        self._subagent_allowed: set[str] = set()
        self._subagent_engine: PermissionEngine | None = None
        self._permissions_dirty = False
        self._approval_lock = threading.Lock()

    @property
    def permissions_dirty(self) -> bool:
        with self._approval_lock:
            return self._permissions_dirty

    @property
    def subagent_permission_engine(self) -> PermissionEngine | None:
        with self._approval_lock:
            return self._subagent_engine

    def _subagent_auto_allowed(self, value: dict, allow_key: str) -> bool:
        if not value.get("subagent"):
            return False
        # 显式 ask 规则不可被工具级 session_allowed 静默绕过
        matched_source = value.get("matched_source")
        if allow_key in self._subagent_allowed and matched_source not in ("user", "project", "local"):
            return True
        if self._subagent_engine is not None:
            tool_name = str(value.get("tool") or "")
            args = value.get("args") if isinstance(value.get("args"), dict) else {}
            mode = getattr(self._runner.rt, "mode", "default")
            eval_mode = mode if mode in MODE_CYCLE else "default"
            res = self._subagent_engine.evaluate(
                tool_name,
                args,
                mode=eval_mode,
                approval_key=value.get("approval_key"),
                default_needs_approval=True,
            )
            if res.decision == "allow":
                return True
        return False

    def _persist_project_rule(self, rule: str) -> None:
        rt = self._runner.rt
        add_fn = getattr(rt, "add_project_allow_rule", None)
        if not callable(add_fn):
            return
        try:
            add_fn(rule, reload_now=False)
        except Exception:
            logger.exception("写入项目权限规则 %r 失败", rule)
            return
        self._permissions_dirty = True
        build_fn = getattr(rt, "build_permission_engine", None)
        if callable(build_fn):
            try:
                self._subagent_engine = build_fn()
            except Exception:
                logger.exception("刷新子智能体权限快照失败")

    def request_approval(self, value: dict) -> tuple[dict, bool]:
        with self._approval_lock:
            if self._runner.cancelled:
                return {"approved": False}, False
            once = value.get("unsandboxed", False)
            allow_key = str(value.get("approval_key") or value.get("tool") or "")
            if not once and self._subagent_auto_allowed(value, allow_key):
                return {"approved": True}, False
            decision, always = self._runner.ask(value)
            if self._runner.cancelled:
                return {"approved": False}, False
            if once:
                return decision, False
            if always and allow_key:
                self._always_allow.add(allow_key)
                self._subagent_allowed.add(allow_key)
            if isinstance(decision, dict) and decision.get("approved") and decision.get("project_rule"):
                rule = str(decision["project_rule"]).strip()
                if rule:
                    self._persist_project_rule(rule)
            return decision, always

    def allow_subagent_tools(self, tools: Iterable[str]) -> None:
        """仅在本轮内为子智能体放行指定工具，不写入跨轮 session_allowed。"""
        with self._approval_lock:
            self._subagent_allowed.update(tools)

    def emit_event(self, event: Event) -> None:
        self._runner.emit(event)


# ====================== 执行 ======================
class TurnRunner:
    def __init__(
        self,
        runtime: Any,
        emit: Emit,
        ask: Approver,
        *,
        ask_question: Questioner | None = None,
        allow_questions: bool = False,
        ask_plan: PlanApprover | None = None,
        ask_loop: LoopApprover | None = None,
        streaming: bool = True,
    ):
        self.rt = runtime
        self._emit = emit
        self._emit_lock = threading.Lock()
        self.ask = ask
        self.ask_question = ask_question
        self.allow_questions = allow_questions and ask_question is not None
        self.ask_plan = ask_plan
        self.ask_loop = ask_loop
        self.streaming = streaming
        self._cancel = threading.Event()
        self._active_bridge: TurnBridge | None = None

    def emit(self, event: Event) -> None:
        """串行派发主轮次和工具工作线程的事件；TUI 回调再将刷新交给界面线程。"""
        with self._emit_lock:
            self._emit(event)

    def cancel(self) -> None:
        self._cancel.set()
        ctx = getattr(self.rt, "tool_ctx", None)
        if ctx is not None:
            ctx.cancel_event.set()

    @property
    def cancelled(self) -> bool:
        return self._cancel.is_set()

    def _check_cancel(self) -> None:
        if self._cancel.is_set():
            raise TurnCancelled

    def run(
        self,
        user_input: str,
        *,
        display_input: str | None = None,
        command_origin: dict[str, Any] | None = None,
    ) -> TurnEnd:
        rt = self.rt
        ctx = getattr(rt, "tool_ctx", None)
        if ctx is not None and not self._cancel.is_set():
            ctx.cancel_event.clear()
        started = time.perf_counter()
        payload: Any = None
        always_allow: set[str] = set()
        bridge = TurnBridge(self, always_allow)
        self._active_bridge = bridge
        if ctx is not None:
            ctx.turn_bridge = bridge
        question_answers: dict[str, dict] = {}
        pending_question_id: str | None = None
        pending_plan_id: str | None = None
        interrupted, error = False, None
        try:
            raw_mode = getattr(rt, "mode", "default")
            current_mode: ExecutionMode = raw_mode if raw_mode in MODE_CYCLE else "default"
            prev_mode = rt.last_session_mode() if hasattr(rt, "last_session_mode") else "default"
            mode_reminder = plan_mode_reminder_for_turn(current_mode, prev_mode)
            config = rt.run_config()
            config["configurable"]["allow_user_questions"] = self.allow_questions
            config["configurable"]["execution_mode"] = current_mode
            try:
                rt.repair_dangling_tool_calls()
            except Exception:
                logger.exception("修复中断的工具调用失败")
            rt.begin_turn()
            while True:
                self._check_cancel()
                if payload is None:
                    payload = {
                        "messages": [
                            self._user_message(
                                user_input, command_origin=command_origin, mode_reminder=mode_reminder,
                            )
                        ],
                        "execution_mode": current_mode,
                        "plan_auto_approve_edits": False,
                        "plan_exit_turn": False,
                        "last_failed_tool_sig": "",
                        "consecutive_tool_failures": 0,
                        "last_failed_tool_error": "",
                    }
                self._stream(payload, config)
                self._check_cancel()
                interrupts = rt.pending_interrupts()
                if not interrupts:
                    break
                value = interrupts[0].value or {}
                if value.get("type") == "question":
                    pending_question_id = str(value.get("id") or "")
                    answer = (
                        self.ask_question(value)
                        if self.allow_questions and self.ask_question is not None
                        else None
                    )
                    if answer is None:
                        self.cancel()
                        raise TurnCancelled
                    from .tools.collaboration import AskUserArgs, question_answer

                    args = AskUserArgs.model_validate({
                        "question": value.get("question"),
                        "options": value.get("options"),
                        "multi_select": value.get("multi_select", False),
                    })
                    answer = question_answer(args, answer)
                    question_answers[pending_question_id] = answer
                    pending_question_id = None
                    self._check_cancel()
                    payload = Command(resume=answer)
                elif value.get("type") == "plan":
                    pending_plan_id = str(value.get("id") or "")
                    decision = self.ask_plan(value) if self.ask_plan is not None else {"action": "exit"}
                    if decision is None or self.cancelled:
                        self.cancel()
                        raise TurnCancelled
                    pending_plan_id = None
                    self._check_cancel()
                    # 重放安全：此时绝不修改 config["configurable"]["execution_mode"] 或 rt.mode，
                    # 等 tools_node 重放命中同一 interrupt 并返回新状态后再在 _on_update 同步。
                    payload = Command(resume=decision)
                elif value.get("type") == "loop_detect":
                    decision = self.ask_loop(value) if self.ask_loop is not None else {"action": "stop"}
                    if decision is None or self.cancelled:
                        self.cancel()
                        raise TurnCancelled
                    self._check_cancel()
                    payload = Command(resume=decision)
                else:
                    decision, _ = bridge.request_approval(value)
                    self._check_cancel()  # 确认期间被中断：不再继续执行
                    payload = Command(resume=decision)
        except (KeyboardInterrupt, TurnCancelled):
            self.cancel()
            interrupted = True
            if question_answers or pending_question_id or pending_plan_id:
                try:
                    rt.repair_dangling_tool_calls(
                        answered_questions=question_answers,
                        unanswered_question_id=pending_question_id,
                        cancelled_plan_id=pending_plan_id,
                    )
                except Exception:
                    logger.exception("修复中断的工具调用失败")
        except Exception as e:
            from langgraph.errors import GraphRecursionError
            is_recursion = isinstance(e, GraphRecursionError)
            if not is_recursion:
                logger.exception("对话出错")
            error = e
            if is_recursion or pending_question_id or pending_plan_id:
                try:
                    rt.repair_dangling_tool_calls(
                        answered_questions=question_answers,
                        unanswered_question_id=pending_question_id,
                        cancelled_plan_id=pending_plan_id,
                        reason=(
                            "已达到单轮最大步数限制，此调用未执行。若用户要求继续，请从当前进度接着完成。"
                            if is_recursion else None
                        ),
                    )
                except Exception:
                    logger.exception("修复未完成的工具调用失败")
        finally:
            self._active_bridge = None
            if ctx is not None:
                ctx.turn_bridge = None
            for name in always_allow:  # 一轮结束后再更新策略，避免中断恢复时重放不一致
                rt.approval.allow(name)
            if bridge.permissions_dirty and hasattr(rt, "reload_permissions"):
                try:
                    rt.reload_permissions()
                except Exception:
                    logger.exception("轮次结束后重载权限规则失败")
            if hasattr(rt, "commit_turn_checkpoint"):
                try:
                    rt.commit_turn_checkpoint(display_input or user_input)
                except Exception:
                    logger.exception("保存轮次检查点与文件快照失败")
            try:
                rt.record_turn(display_input or user_input)
            except Exception:
                logger.exception("保存会话信息失败")
            rt.sync_transcript()  # 兜底：中断/出错时也把已产生的消息写入明文记录

        usage = None
        try:
            usage = rt.finish_turn()
        except Exception:
            logger.exception("统计用量失败")
        end = TurnEnd(usage=usage, elapsed=time.perf_counter() - started, interrupted=interrupted, error=error)
        self.emit(end)
        return end

    def run_subagent(
        self,
        *,
        agent: str,
        prompt: str,
        description: str,
        display_input: str,
        command_origin: dict[str, Any] | None = None,
        model_override: str | None = None,
    ) -> TurnEnd:
        """直接驱动子智能体执行指定了 agent 的自定义命令，并把结论记入主会话以便后续追问。"""
        from .tools._common import ToolResult as ToolCallResult

        rt = self.rt
        ctx = getattr(rt, "tool_ctx", None)
        if ctx is not None and not self._cancel.is_set():
            ctx.cancel_event.clear()
        started = time.perf_counter()
        always_allow: set[str] = set()
        bridge = TurnBridge(self, always_allow)
        if ctx is not None:
            ctx.turn_bridge = bridge
        interrupted = False
        error: Exception | None = None
        recorded = False
        try:
            try:
                rt.repair_dangling_tool_calls()
            except Exception:
                logger.exception("修复中断的工具调用失败")
            rt.begin_turn()
            self._check_cancel()
            self.emit(Status(f"子智能体 {agent} 执行中…"))
            result = rt.subagents.run(
                agent=agent,
                prompt=prompt,
                description=description,
                model_override=model_override,
            )
            is_error = isinstance(result, ToolCallResult) and result.is_error
            full_text = result.text if isinstance(result, ToolCallResult) else str(result)
            if self._cancel.is_set() or (ctx is not None and ctx.cancel_event.is_set()):
                interrupted = True
            elif is_error:
                error = RuntimeError(full_text)
            else:
                if full_text.startswith("[subagent:") and "\n\n" in full_text:
                    header, _, body = full_text.partition("\n\n")
                    display_body = f"{header}\n\n{body}" if "已达步数上限" in header else body
                else:
                    display_body = full_text
                if display_body.strip():
                    self.emit(TextDelta(display_body))
                human_msg = self._user_message(display_input.strip(), command_origin=command_origin)
                ai_msg = AIMessage(
                    content=full_text,
                    response_metadata={
                        "agent_profile": rt.model_name,
                        "model_name": rt.model_config.model,
                    },
                )
                rt.graph.update_state(rt.run_config(), {"messages": [human_msg, ai_msg]}, as_node="agent")
                recorded = True
        except (KeyboardInterrupt, TurnCancelled):
            self.cancel()
            interrupted = True
        except Exception as e:
            logger.exception("子智能体命令执行出错")
            error = e
        finally:
            if ctx is not None:
                ctx.turn_bridge = None
            for name in always_allow:
                rt.approval.allow(name)
            if bridge.permissions_dirty and hasattr(rt, "reload_permissions"):
                try:
                    rt.reload_permissions()
                except Exception:
                    logger.exception("子智能体轮次结束后重载权限规则失败")
            if hasattr(rt, "commit_turn_checkpoint"):
                try:
                    rt.commit_turn_checkpoint(display_input)
                except Exception:
                    logger.exception("保存轮次检查点与文件快照失败")
            if recorded:
                try:
                    rt.record_turn(display_input)
                except Exception:
                    logger.exception("保存会话信息失败")
                rt.sync_transcript()

        usage = None
        try:
            usage = rt.finish_turn()
        except Exception:
            logger.exception("统计用量失败")
        end = TurnEnd(usage=usage, elapsed=time.perf_counter() - started, interrupted=interrupted, error=error)
        self.emit(end)
        return end

    def _user_message(
        self,
        user_input: str,
        *,
        command_origin: dict[str, Any] | None = None,
        mode_reminder: ModeReminderKind | None = None,
    ) -> HumanMessage:
        # 项目说明（MIMIR.md）在会话中途变化时，把最新内容记在本轮用户消息上，发送时附带提醒
        from .commands import COMMAND_ORIGIN_KEY
        from .project_context import PROJECT_UPDATE_KEY
        from .snapshots import with_rewind_reminder
        from .todo import with_todo_reminder
        update = None
        try:
            update = self.rt.check_project_update()
        except Exception:
            logger.exception("检查项目说明更新失败")
        kwargs: dict[str, Any] = {}
        if update:
            self.emit(ProjectUpdated(file=update["file"], deleted=not update["text"]))
            kwargs[PROJECT_UPDATE_KEY] = update
        if command_origin is not None:
            kwargs[COMMAND_ORIGIN_KEY] = dict(command_origin)
        message: HumanMessage = HumanMessage(user_input, additional_kwargs=kwargs)
        if mode_reminder is not None:
            message = with_mode_reminder(message, mode_reminder)  # type: ignore[assignment]
        if hasattr(self.rt, "take_rewind_notice"):
            rewind_notice = self.rt.take_rewind_notice()
            if rewind_notice:
                message = with_rewind_reminder(message, rewind_notice)  # type: ignore[assignment]
        snapshot = self.rt.take_todo_snapshot()
        return with_todo_reminder(message, "snapshot", snapshot) if snapshot else message

    def _stream(self, payload: Any, config: dict) -> None:
        modes = ["messages", "updates", "custom"] if self.streaming else ["updates", "custom"]
        self.emit(Status(THINKING))
        stream = self.rt.graph.stream(payload, config, stream_mode=modes)
        previous_sigint = None

        def defer_sigint() -> None:
            nonlocal previous_sigint
            if previous_sigint is None and threading.current_thread() is threading.main_thread():
                previous_sigint = signal.signal(signal.SIGINT, lambda signum, frame: self.cancel())

        def restore_sigint() -> None:
            nonlocal previous_sigint
            if previous_sigint is not None:
                signal.signal(signal.SIGINT, previous_sigint)
                previous_sigint = None

        try:
            if isinstance(payload, Command):
                defer_sigint()
            for mode, data in stream:
                if mode == "messages":
                    chunk, meta = data
                    if meta.get("langgraph_node") != "tools":
                        restore_sigint()
                        self._check_cancel()
                    if meta.get("langgraph_node") == "agent" and isinstance(chunk, (AIMessageChunk, AIMessage)):
                        self._emit_content(chunk)
                elif mode == "custom" and isinstance(data, dict):
                    if data.get("type") in {"retry", "compact"}:
                        restore_sigint()
                        self._check_cancel()
                    self._on_custom(data)
                elif mode == "updates" and isinstance(data, dict):
                    if "agent" in data:
                        restore_sigint()
                        if any(isinstance(m, AIMessage) and m.tool_calls
                               for m in (data["agent"] or {}).get("messages", [])):
                            defer_sigint()
                    # 工具取消后仍消费节点结果，让图完成 checkpoint 后自然结束。
                    self._on_update(data)
                    self.rt.sync_transcript()  # 每个节点完成后立即追加，时间戳更准确
        finally:
            try:
                close = getattr(stream, "close", None)
                if close is not None:
                    close()
            finally:
                restore_sigint()

    def _emit_content(self, m: AIMessage | AIMessageChunk) -> None:
        reasoning, text = extract_chunk(m)
        if reasoning:
            self.emit(ReasoningDelta(reasoning))
        if text:
            self.emit(TextDelta(text))

    def _on_custom(self, data: dict) -> None:
        kind = data.get("type")
        if kind == "retry":
            self.emit(Retry(attempt=data.get("attempt", 0), max=data.get("max", 0),
                            delay=data.get("delay", 0), error=str(data.get("error", ""))))
            self.emit(Status(RECONNECTING))
        elif kind == "compact":
            n = data.get("messages", 0)
            stage = data.get("stage", "")
            self.emit(Compact(stage=stage, messages=n, before=data.get("before", 0),
                              after=data.get("after", 0), error=str(data.get("error", ""))))
            self.emit(Status(f"上下文接近上限，正在摘要较早的 {n} 条消息…" if stage == "start" else THINKING))
        elif kind == "tool_output":
            text = str(data.get("text") or "")
            if text:
                self.emit(ToolOutput(call_id=str(data.get("id") or ""), text=text))

    def _on_update(self, data: dict) -> None:
        for node, value in data.items():
            if not isinstance(value, dict):
                continue
            msgs = value.get("messages") or []
            if node == "agent":
                if self.cancelled:
                    continue
                for m in msgs:
                    if not isinstance(m, AIMessage):
                        continue
                    if not self.streaming:  # 非流式：整条消息在这里才拿到
                        self._emit_content(m)
                    if m.tool_calls:
                        for tc in m.tool_calls:
                            self.emit(ToolCall(tc))
                        self.emit(Status(RUNNING_TOOLS))
            elif node == "tools":
                for m in msgs:
                    if isinstance(m, ToolMessage):
                        self.emit(ToolResult(m))
                if "todos" in value:
                    self.emit(TodosUpdated([dict(item) for item in value["todos"]]))
                if "execution_mode" in value:
                    new_mode = value["execution_mode"]
                    if new_mode in MODE_CYCLE:
                        set_mode = getattr(self.rt, "set_mode", None)
                        if callable(set_mode):
                            set_mode(new_mode)
                        self.emit(ModeChanged(new_mode))
                if value.get("plan_auto_approve_edits") and self._active_bridge is not None:
                    self._active_bridge.allow_subagent_tools(PLAN_EDIT_TOOLS)
                self.emit(Status(THINKING))
