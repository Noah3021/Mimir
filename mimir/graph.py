"""LangGraph 工作流：

    START -> [需要压缩] -> compact -> agent(LLM) -> [有工具调用] -> tools -> [需要压缩] -> compact -> agent ... -> END

tools 节点在执行需要确认的工具前调用 interrupt() 暂停，由 CLI 询问用户后用
Command(resume=...) 恢复。审批放在执行之前统一进行，保证恢复重放节点时不会重复产生副作用。

compact 节点只在历史超过高水位时进入：清理旧工具输出，仍超出时把最早的若干轮对话交给模型
生成摘要。压缩状态（summary / summary_cut / clear_before）写入图状态，随 Checkpointer 持久化；
agent 节点只按状态拼装请求，两次压缩之间发送内容的前缀保持不变，便于命中提示词缓存。
"""
from __future__ import annotations

import json
import logging
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable, RunnableConfig
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.errors import GraphBubbleUp
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import interrupt
from pydantic import ValidationError

from .approval import ApprovalPolicy, requests_unsandboxed, unsandboxed_approved
from .commands import strip_command_metadata
from .config import ContextConfig
from .context import ContextPlan, estimate_message_tokens, estimate_text_tokens, history_budget, plan_context
from .plan import (
    MODE_CYCLE,
    PLAN_ALLOWED_TOOLS,
    PLAN_BLOCKED_MESSAGE,
    PLAN_EDIT_TOOLS,
    ExecutionMode,
    SubmitPlanArgs,
    inject_mode_reminders,
    normalize_plan_decision,
)
from .project_context import ProjectContext, inject_context, inject_updates, latest_update
from .snapshots import inject_rewind_reminders
from .summary import build_summary_request, split_chunks, summary_block, todo_summary_block
from .todo import inject_todo_reminders, with_todo_reminder
from .tool_clearing import clear_boundary, clear_old_tool_outputs

get_stream_writer: Callable[[], Callable[[Any], None]] | None
try:
    from langgraph.config import get_stream_writer
except ImportError:  # 旧版 langgraph
    get_stream_writer = None

logger = logging.getLogger(__name__)


class AgentState(MessagesState):
    summary: str        # 早期对话摘要（拼接在系统提示词后面）
    summary_cut: int    # messages[:summary_cut] 已由摘要代替，不再发送
    clear_before: int   # messages[:clear_before] 中的大段工具输出发送时替换为占位文字
    todos: list[dict]   # 当前会话的完整任务清单
    todo_calls_since_update: int  # 上次成功更新清单之后的工具调用数
    todo_nudge_sent: bool         # 当前更新周期是否已经提醒
    execution_mode: str           # 当前生效的运行模式："default" | "plan" | "auto"
    plan_auto_approve_edits: bool # 批准计划后仅对本轮后续工具自动放行文件编辑
    plan_exit_turn: bool          # 计划审批选择“暂不执行”时直接结束本轮
    last_failed_tool_sig: str     # 最近连续失败工具调用的规范签名（成功调用时清空）
    consecutive_tool_failures: int  # 连续以相同签名失败的次数
    last_failed_tool_error: str   # 最近一次失败的工具错误摘要


LOOP_CHOICES: tuple[tuple[str, str], ...] = (
    ("停止当前循环并要求模型换方案", "stop"),
    ("允许继续再试一次", "continue"),
)


def tool_call_signature(name: str, args: Any) -> str:
    """生成工具调用的稳定签名，用于检测连续相同参数失败的死循环。"""
    try:
        serialized = json.dumps(args if args is not None else {}, ensure_ascii=False, sort_keys=True, default=str)
    except (TypeError, ValueError):
        serialized = str(args)
    return f"{name}:{serialized}"


def normalize_loop_decision(decision: Any) -> tuple[str, str]:
    """规范化死循环确认结果，返回 (action, feedback)，action 为 stop | continue | guide。"""
    if isinstance(decision, dict):
        action = str(decision.get("action") or "").strip().lower()
        feedback = str(decision.get("feedback") or "").strip()
        if action in ("stop", "continue", "guide"):
            return action, feedback
        if feedback:
            return "guide", feedback
        return "stop", ""
    if isinstance(decision, bool):
        return ("continue" if decision else "stop"), ""
    if isinstance(decision, str):
        text = decision.strip()
        if text.lower() in ("continue", "y", "yes", "继续"):
            return "continue", ""
        if not text or text.lower() in ("stop", "n", "no", "停止"):
            return "stop", ""
        return "guide", text
    return "stop", ""


def message_text(msg: BaseMessage) -> str:
    t = getattr(msg, "text", "")
    if isinstance(t, str):  # 新版 .text 是属性（str 子类）
        return str(t)
    if callable(t):  # 兼容旧版 langchain-core 的 .text()
        t = t()
    return t or ""


def extract_chunk(msg: BaseMessage) -> tuple[str, str]:
    """从（流式）AI 消息中提取 (推理内容, 正文)。兼容 Chat Completions / Responses API / reasoning_content。"""
    reasoning, text = "", ""
    content = msg.content
    if isinstance(content, str):
        text = content
    else:
        for block in content or []:
            if isinstance(block, str):
                text += block
            elif isinstance(block, dict):
                kind = block.get("type")
                if kind in ("text", "output_text"):
                    text += block.get("text") or ""
                elif kind == "reasoning":
                    if isinstance(block.get("reasoning"), str):
                        reasoning += block["reasoning"]
                    for s in block.get("summary") or []:
                        if isinstance(s, dict):
                            reasoning += s.get("text") or ""
                elif kind == "thinking":
                    reasoning += block.get("thinking") or ""
    rc = msg.additional_kwargs.get("reasoning_content") if hasattr(msg, "additional_kwargs") else None
    if isinstance(rc, str):
        reasoning += rc
    return reasoning, text


# 可重试的瞬态错误（按类名匹配，兼容 openai / anthropic / httpx 及 LangChain 的包装类）
_TRANSIENT_ERROR_NAMES = {
    "APIConnectionError", "APITimeoutError", "OpenAIConnectionError",
    "RemoteProtocolError", "ReadError", "ConnectError", "ReadTimeout", "ConnectTimeout",
    "RateLimitError", "InternalServerError", "ServiceUnavailableError", "OverloadedError",
}
_TRANSIENT_STATUS_CODES = {429, 529}
MAX_RETRY_AFTER_SECONDS = 60.0


def _iter_exception_chain(exc: BaseException):
    """沿 __cause__ / __context__ 安全遍历异常链（防循环引用）。"""
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        yield cur
        cur = cur.__cause__ or cur.__context__


def _extract_status_code(exc: BaseException) -> int | None:
    code = getattr(exc, "status_code", None)
    if isinstance(code, int) and not isinstance(code, bool):
        return code
    response = getattr(exc, "response", None)
    code = getattr(response, "status_code", None)
    if isinstance(code, int) and not isinstance(code, bool):
        return code
    return None


def is_transient_error(exc: BaseException) -> bool:
    """沿异常链判断是否为连接中断、超时、限流（429）或服务端暂时异常（5xx / 529）等可重试错误。"""
    for cur in _iter_exception_chain(exc):
        if any(c.__name__ in _TRANSIENT_ERROR_NAMES for c in type(cur).__mro__):
            return True
        code = _extract_status_code(cur)
        if code is not None and (code in _TRANSIENT_STATUS_CODES or code >= 500):
            return True
    return False


def _header_value(headers: Any, name: str) -> str | None:
    if not isinstance(headers, Mapping) and not hasattr(headers, "items"):
        return None
    target = name.lower()
    for key, value in headers.items():
        if str(key).lower() == target and value is not None:
            text = str(value).strip()
            if text:
                return text
    return None


def _parse_retry_after_value(raw: str, *, now: datetime | None = None) -> float | None:
    try:
        seconds = float(raw)
    except ValueError:
        seconds = None
    if seconds is not None:
        return seconds if math.isfinite(seconds) else None
    try:
        dt = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    ref = now if now is not None else datetime.now(UTC)
    return (dt - ref).total_seconds()


def extract_retry_after(
    exc: BaseException,
    *,
    max_delay: float = MAX_RETRY_AFTER_SECONDS,
    now: datetime | None = None,
) -> float | None:
    """沿异常链提取 Retry-After（秒数或 HTTP-date，亦兼容 retry-after-ms）并钳制到 [0, max_delay]。"""
    cap = max(0.0, float(max_delay))
    for cur in _iter_exception_chain(exc):
        for candidate in (getattr(cur, "headers", None), getattr(getattr(cur, "response", None), "headers", None)):
            if candidate is None:
                continue
            raw = _header_value(candidate, "retry-after")
            if raw is not None:
                parsed = _parse_retry_after_value(raw, now=now)
                if parsed is not None:
                    return max(0.0, min(parsed, cap))
            raw_ms = _header_value(candidate, "retry-after-ms")
            if raw_ms is not None:
                try:
                    ms = float(raw_ms)
                except ValueError:
                    ms = None
                if ms is not None and math.isfinite(ms):
                    return max(0.0, min(ms / 1000.0, cap))
    return None


def _wait_retry(cancel_event: threading.Event, delay: float) -> bool:
    """等待重试退避；等待期间收到取消信号时立即唤醒并返回 True。"""
    if delay <= 0:
        return cancel_event.is_set()
    return cancel_event.wait(delay)


def _format_retry_delay(delay: float) -> str:
    return f"{round(float(delay), 1):g}"


def _stream_writer() -> Callable[[Any], None]:
    """获取 LangGraph 自定义流写入器，用于通知 CLI 重试 / 压缩；不可用时返回空函数。"""
    if get_stream_writer is None:
        return lambda _: None
    try:
        return get_stream_writer()
    except Exception:
        return lambda _: None


def _to_text(output: Any) -> tuple[str, bool]:
    """把工具返回值转成 (文本, is_error)。识别 mimir.tools._common.ToolResult；
    其他类型保持原有行为，is_error 恒为 False（由调用方按异常与否决定 status）。"""
    from .tools._common import ToolResult
    if isinstance(output, ToolResult):
        return output.text, output.is_error
    if isinstance(output, str):
        return output, False
    try:
        return json.dumps(output, ensure_ascii=False, default=str), False
    except (TypeError, ValueError):
        return str(output), False


def _execute_tool_call(
    call: dict,
    tools_by_name: dict[str, BaseTool],
    decision: tuple[bool, str] | None,
    max_output_chars: int,
) -> tuple[ToolMessage, dict | None]:
    """执行一次调用，返回工具消息与成功时的状态更新，状态由调用方统一合并。"""
    from .tools._common import ToolResult, current_tool_call_id, truncate_output

    name, call_id = call["name"], call["id"]
    if decision is not None and not decision[0]:
        feedback = decision[1]
        content = "用户拒绝执行此操作。"
        content += f"用户反馈：{feedback}" if feedback else "请询问用户下一步怎么做，不要重复尝试相同操作。"
        return ToolMessage(content, tool_call_id=call_id, name=name, status="error"), None
    tool = tools_by_name.get(name)
    if tool is None:
        return ToolMessage(f"错误：不存在工具 {name}", tool_call_id=call_id, name=name, status="error"), None

    state_update = None
    token = current_tool_call_id.set(call_id)
    approval_token = unsandboxed_approved.set(decision is not None and requests_unsandboxed(name, call["args"]))
    try:
        result = tool.invoke(call["args"])
        output, is_error = _to_text(result)
        status = "error" if is_error else "success"
        if isinstance(result, ToolResult) and not is_error:
            state_update = result.state_update
    except GraphBubbleUp:
        raise
    except Exception as e:  # 工具异常反馈给模型，而不是中断整个对话
        logger.exception("工具 %s 执行失败", name)
        output, status = f"工具执行出错：{type(e).__name__}: {e}", "error"
    finally:
        unsandboxed_approved.reset(approval_token)
        current_tool_call_id.reset(token)
    output = truncate_output(output, max_output_chars)
    return ToolMessage(output, tool_call_id=call_id, name=name, status=status), state_update


def is_tool_call_read_only(call: dict, tools_by_name: Mapping[str, BaseTool]) -> bool:
    """判断单次工具调用是否只读且可并行（支持静态 read_only 与按参数动态判定的 read_only_when）。"""
    name = call.get("name", "")
    tool = tools_by_name.get(name)
    if tool is None or name == "shell_output":
        return False
    meta = tool.metadata or {}
    predicate = meta.get("read_only_when")
    if callable(predicate):
        try:
            return bool(predicate(call.get("args") or {}))
        except Exception:
            return False
    return bool(meta.get("read_only"))


def _group_tool_calls(calls: Sequence[dict], tools_by_name: dict[str, BaseTool]) -> list[list[dict]]:
    """连续只读调用并行成组，其余调用与消费日志游标的 shell_output 单独成组。"""
    groups: list[list[dict]] = []
    reads: list[dict] = []
    for call in calls:
        if is_tool_call_read_only(call, tools_by_name):
            reads.append(call)
        else:
            if reads:
                groups.append(reads)
                reads = []
            groups.append([call])
    if reads:
        groups.append(reads)
    return groups


def _cancelled_tool_result(call: dict) -> tuple[ToolMessage, None]:
    return ToolMessage(
        "操作已被用户中断，未执行。", tool_call_id=call["id"], name=call["name"], status="error",
    ), None


def _normalize_decision(decision: Any) -> tuple[bool, str]:
    if isinstance(decision, dict):
        return bool(decision.get("approved")), str(decision.get("feedback") or "")
    if isinstance(decision, bool):
        return decision, ""
    if isinstance(decision, str):
        return decision.strip().lower() in {"y", "yes", "是"}, ""
    return False, ""


def _tools_overhead(tools: Sequence[BaseTool]) -> int:
    """估算工具定义（JSON Schema）占用的 token。"""
    try:
        schemas = [convert_to_openai_tool(t) for t in tools]
    except Exception:  # 估算失败不影响对话
        schemas = [{"name": t.name, "description": t.description} for t in tools]
    return estimate_text_tokens(json.dumps(schemas, ensure_ascii=False, default=str))


def invalid_tool_call_message(call: Mapping[str, Any], *, index: int = 0) -> ToolMessage:
    """把 JSON 解析失败的 invalid_tool_call 转成错误 ToolMessage，引导模型自行修正参数。"""
    name = str(call.get("name") or "unknown")
    call_id = str(call.get("id") or f"invalid_call_{index}")
    error = str(call.get("error") or "参数不是合法 JSON")
    raw_args = call.get("args")
    snippet = ""
    if isinstance(raw_args, str) and raw_args.strip():
        preview = raw_args.strip()
        if len(preview) > 200:
            preview = preview[:200] + "…"
        snippet = f"（原始参数片段：{preview}）"
    content = (
        f"错误：工具 {name} 的调用参数 JSON 解析失败（{error}）{snippet}。"
        "请修正参数格式并重新以合法 JSON 调用该工具。"
    )
    return ToolMessage(content, tool_call_id=call_id, name=name, status="error")


def _build_invalid_tool_results(
    invalid_calls: Sequence[Mapping[str, Any]],
    *,
    seen_ids: set[str],
) -> list[ToolMessage]:
    out: list[ToolMessage] = []
    for idx, call in enumerate(invalid_calls):
        msg = invalid_tool_call_message(call, index=idx)
        if msg.tool_call_id in seen_ids:
            continue
        seen_ids.add(msg.tool_call_id)
        out.append(msg)
    return out


def _adapt_for_profile(messages: Sequence[BaseMessage], profile: str) -> list[BaseMessage]:
    result = []
    for m in messages:
        # 切换模型后，把其他模型产生的消息简化为纯文本，避免不同接口格式（如推理块）不兼容
        if isinstance(m, AIMessage):
            origin = m.response_metadata.get("agent_profile")
            if origin and origin != profile:
                m = AIMessage(
                    content=message_text(m),
                    tool_calls=m.tool_calls,
                    invalid_tool_calls=list(getattr(m, "invalid_tool_calls", None) or []),
                    id=m.id,
                )
        result.append(m)
    return result


def context_state(state: Mapping[str, Any]) -> tuple[str, int, int]:
    """读取压缩状态 (summary, summary_cut, clear_before)；旧会话没有这些字段时取默认值。"""
    return (state.get("summary") or "", int(state.get("summary_cut") or 0), int(state.get("clear_before") or 0))


def build_agent_graph(
    *,
    llm: BaseChatModel,
    tools: Sequence[BaseTool],
    system_prompt: Callable[[], str],
    approval: ApprovalPolicy,
    project_context: Callable[[], ProjectContext] | None = None,
    checkpointer: BaseCheckpointSaver | None,
    context: ContextConfig | None = None,
    context_window: int | None = None,
    profile: str = "default",
    max_tool_output_chars: int = 8000,
    max_stream_retries: int = 5,
    on_usage: Callable[[AIMessage], None] | None = None,
    cancel_event: threading.Event | None = None,
    todo_nudge_calls: int = 10,
    loop_detect_threshold: int = 3,
    questions_enabled: bool = True,
):
    tools_by_name = {t.name: t for t in tools}
    model = llm.bind_tools(list(tools)) if tools else llm
    ctx = context or ContextConfig()
    window = context_window or ctx.window
    tools_tokens = _tools_overhead(tools)
    clearing = ctx.clear_keep_turns > 0
    cancel_event = cancel_event or threading.Event()
    # 新摘要的预估 token（摘要按 summary_chars 字控制长度，按最坏情况 1 字 1 token 计）
    summary_reserve = estimate_text_tokens(summary_block("中" * ctx.summary_chars))

    def project_text(msgs: Sequence[BaseMessage], cut: int) -> str:
        """拼在第一条用户消息前的项目上下文。已被摘要压缩掉的消息里如有项目说明更新，
        改用其中最新的版本（更新提醒随消息一起被压缩，最新内容要保留下来）；只在压缩点前移时变化。"""
        if project_context is None:
            return ""
        return project_context().with_update(latest_update(msgs[:cut])).render()

    def invoke_with_retry(runnable: Runnable, messages: list[BaseMessage], config: RunnableConfig) -> AIMessage | None:
        writer = _stream_writer()
        attempt = 0
        while True:
            if cancel_event.is_set():
                return None
            try:
                return runnable.invoke(messages, config)
            except GraphBubbleUp:
                raise
            except Exception as e:
                if cancel_event.is_set():
                    return None
                # SDK 自带的 max_retries 只在收到响应前重试；流式传输中途断开、限流（429）或 5xx
                # 需要在这里重发整个请求。失败的那次没有产生任何消息，重发不会污染历史，也不影响提示词缓存。
                if attempt >= max_stream_retries or not is_transient_error(e):
                    raise
                attempt += 1
                retry_after = extract_retry_after(e)
                delay = retry_after if retry_after is not None else min(2 ** (attempt - 1), 8)  # 1, 2, 4, 8, 8 秒
                logger.warning("模型请求暂时失败（%s: %s），%ss 后第 %d/%d 次重试",
                               type(e).__name__, e, _format_retry_delay(delay), attempt, max_stream_retries)
                writer({"type": "retry", "attempt": attempt, "max": max_stream_retries,
                        "delay": delay, "error": f"{type(e).__name__}: {e}"})
                if _wait_retry(cancel_event, delay):
                    return None

    def message_cost(message: BaseMessage) -> int:
        return estimate_message_tokens(
            strip_command_metadata(
                inject_todo_reminders(
                    inject_rewind_reminders(inject_mode_reminders(inject_updates([message])))
                )
            )[0]
        )

    def cleared_message_cost(message: BaseMessage) -> int:
        return message_cost(clear_old_tool_outputs([message], 1, min_chars=ctx.clear_min_chars)[0])

    def plan(state: AgentState) -> tuple[ContextPlan, int, int]:
        summary, cut, cb = context_state(state)
        msgs = state["messages"]
        todos = state.get("todos", [])
        snapshot_reserve = 0
        if todos and msgs:
            snapshot = with_todo_reminder(msgs[-1], "snapshot", todos)
            snapshot_reserve = max(0, message_cost(snapshot) - message_cost(msgs[-1]))
        overhead = (estimate_text_tokens(system_prompt()) + tools_tokens
                    + estimate_text_tokens(project_text(state["messages"], cut)))
        high, low = history_budget(window, ctx.high, ctx.low, reserve=ctx.output_reserve, overhead=overhead)
        p = plan_context(
            msgs, high=high, low=low, cut=cut, clear_before=cb,
            summary_tokens=estimate_text_tokens(summary_block(summary)),
            summary_reserve=summary_reserve + snapshot_reserve,
            cost=message_cost,
            cleared_cost=cleared_message_cost if clearing else None,
            clear_boundary=(lambda end: clear_boundary(msgs[:end], ctx.clear_keep_turns)) if clearing else None,
        )
        return p, high, low

    def route_in(state: AgentState) -> str:
        """进入 agent 前判断是否需要压缩（只在越过高水位时为真）。"""
        if cancel_event.is_set():
            return END
        p, _, _ = plan(state)
        _, cut, cb = context_state(state)
        return "compact" if (p.cut, p.clear_before) != (cut, cb) else "agent"

    def summarize(
        previous: str, msgs: Sequence[BaseMessage], chunk_budget: int, config: RunnableConfig,
        todos: Sequence[dict] | None,
    ) -> str | None:
        summary = previous
        for chunk in split_chunks(msgs, chunk_budget):
            request = build_summary_request(summary, chunk, ctx.summary_chars, todos=todos)
            resp = invoke_with_retry(llm, request, config)
            if resp is None:
                return None
            resp.response_metadata["agent_profile"] = profile
            if on_usage is not None:
                on_usage(resp)
            text = message_text(resp).strip()
            if not text:
                raise RuntimeError("模型返回了空摘要")
            summary = text
        return summary

    def compact_node(state: AgentState, config: RunnableConfig):
        if cancel_event.is_set():
            return {}
        p, high, low = plan(state)
        summary, cut, cb = context_state(state)
        update: dict[str, Any] = {"clear_before": p.clear_before}
        if p.cut <= cut:
            logger.info("上下文压缩：清理第 %d 条之前的旧工具输出，约 %d → %d tokens（高水位 %d / 低水位 %d，窗口 %d）",
                        p.clear_before, p.before, p.tokens, high, low, window)
            return update

        writer = _stream_writer()
        n = p.cut - cut
        writer({"type": "compact", "stage": "start", "messages": n})
        todos = state.get("todos", [])
        chunk_budget = max(1, max(2000, low - summary_reserve) - estimate_text_tokens(todo_summary_block(todos)))
        try:
            summarized = summarize(
                summary, state["messages"][cut:p.cut], chunk_budget, config, todos,
            )
            if summarized is None:
                return {}
            new_summary, ok, error = summarized, True, ""
        except GraphBubbleUp:
            raise
        except Exception as e:  # 摘要失败时退化为直接省略，避免请求超出上下文窗口
            logger.exception("生成对话摘要失败")
            note = f"（另有 {n} 条更早的消息因摘要生成失败而被省略。）"
            new_summary, ok, error = f"{summary}\n\n{note}".strip(), False, f"{type(e).__name__}: {e}"
        msgs: list[BaseMessage] = list(state["messages"])
        if todos:
            msgs[-1] = with_todo_reminder(msgs[-1], "snapshot", todos)
            update["messages"] = [msgs[-1]]
        if p.clear_before:
            msgs = clear_old_tool_outputs(msgs, p.clear_before, min_chars=ctx.clear_min_chars)
        after = estimate_text_tokens(summary_block(new_summary)) + sum(message_cost(m) for m in msgs[p.cut:])
        logger.info("上下文压缩：%s前 %d 条消息（第 %d~%d 条），清理第 %d 条之前的旧工具输出，约 %d → %d tokens"
                    "（高水位 %d / 低水位 %d，窗口 %d）", "摘要" if ok else "省略", p.cut, cut, p.cut - 1,
                    p.clear_before, p.before, after, high, low, window)
        writer({"type": "compact", "stage": "done" if ok else "failed", "messages": n,
                "before": p.before, "after": after, "error": error})
        update.update(summary=new_summary, summary_cut=p.cut)
        return update

    def agent_node(state: AgentState, config: RunnableConfig):
        if cancel_event.is_set():
            return {}
        summary, cut, cb = context_state(state)
        msgs: Sequence[BaseMessage] = state["messages"]
        if cb:
            msgs = clear_old_tool_outputs(msgs, cb, min_chars=ctx.clear_min_chars)
        history = _adapt_for_profile(list(msgs)[cut:], profile)
        # 项目说明更新提醒拼在记录它的那条用户消息前面；项目上下文拼在（压缩后剩余的）第一条用户消息前面。
        # 两者都只影响发送内容，不改动状态里的消息
        history = inject_updates(history)
        history = inject_mode_reminders(history)
        history = inject_rewind_reminders(history)
        history = inject_todo_reminders(history)
        history = strip_command_metadata(history)
        history = inject_context(history, project_text(state["messages"], cut))
        messages = [SystemMessage(system_prompt() + summary_block(summary)), *history]
        response = invoke_with_retry(model, messages, config)
        if response is None:
            return {}
        response.response_metadata["agent_profile"] = profile
        return {"messages": [response]}

    def tools_node(state: AgentState, config: RunnableConfig):
        last = state["messages"][-1]
        calls = getattr(last, "tool_calls", None) or []
        invalid_calls = getattr(last, "invalid_tool_calls", None) or []

        # 阶段 1：先校验，再按调用顺序处理计划门禁、审批和提问；不执行任何副作用。
        decisions: dict[str, tuple[bool, str]] = {}
        prepared_results: dict[str, ToolMessage] = {}
        configurable = (config or {}).get("configurable", {})
        allow_questions = configurable.get("allow_user_questions", questions_enabled)
        # 重放安全：整次 tools_node 期间只读取入口状态，绝不在恢复 submit_plan 前改变分支条件
        current_mode = state.get("execution_mode") or configurable.get("execution_mode") or "default"
        auto_approve_edits = bool(state.get("plan_auto_approve_edits", False))
        plan_state_updates: dict[str, Any] = {"plan_exit_turn": False}
        last_failed_sig = str(state.get("last_failed_tool_sig") or "")
        consecutive_failures = int(state.get("consecutive_tool_failures") or 0)
        last_failed_error = str(state.get("last_failed_tool_error") or "")
        loop_intercepted_ids: set[str] = set()
        for tc in calls:
            name, call_id = tc["name"], tc["id"]
            sig = tool_call_signature(name, tc.get("args"))
            if (
                loop_detect_threshold > 0
                and consecutive_failures >= loop_detect_threshold
                and sig == last_failed_sig
            ):
                if allow_questions:
                    loop_decision = interrupt({
                        "type": "loop_detect",
                        "tool": name,
                        "args": tc.get("args") or {},
                        "count": consecutive_failures,
                        "last_error": last_failed_error,
                        "id": call_id,
                    })
                    loop_action, loop_feedback = normalize_loop_decision(loop_decision)
                else:
                    loop_action, loop_feedback = "stop", ""
                if loop_action == "stop":
                    loop_intercepted_ids.add(call_id)
                    prepared_results[call_id] = ToolMessage(
                        f"错误：检测到连续 {consecutive_failures} 次以相同参数调用工具 {name} 均失败，"
                        "已拦截以防死循环。请换用其他方案或直接向用户说明阻塞原因，不要重复相同调用。",
                        tool_call_id=call_id, name=name, status="error",
                    )
                    continue
                if loop_action == "guide":
                    loop_intercepted_ids.add(call_id)
                    detail = f"用户补充指导：{loop_feedback}" if loop_feedback else "请换用其他方案。"
                    prepared_results[call_id] = ToolMessage(
                        f"错误：检测到连续 {consecutive_failures} 次以相同参数调用工具 {name} 均失败，"
                        f"已拦截本次重复调用。{detail}",
                        tool_call_id=call_id, name=name, status="error",
                    )
                    continue
            tool = tools_by_name.get(name)
            if tool is None:
                prepared_results[call_id] = ToolMessage(
                    f"错误：不存在工具 {name}", tool_call_id=call_id, name=name, status="error",
                )
                continue
            from .tools.collaboration import AskUserArgs

            try:
                if name == "ask_user":
                    question_args = AskUserArgs.model_validate(tc.get("args") or {})
                elif name == "submit_plan":
                    plan_args = SubmitPlanArgs.model_validate(tc.get("args") or {})
                else:
                    schema = tool.get_input_schema()
                    if hasattr(schema, "model_validate"):
                        schema.model_validate(tc.get("args") or {})
            except ValidationError as exc:
                error = exc.errors()[0]
                location = ".".join(str(part) for part in error["loc"])
                prepared_results[call_id] = ToolMessage(
                    f"错误：参数不合法（{location}）：{error['msg']}",
                    tool_call_id=call_id, name=name, status="error",
                )
                continue

            if name == "submit_plan" and current_mode == "plan":
                decision = interrupt({
                    "type": "plan",
                    "title": plan_args.title,
                    "plan": plan_args.plan,
                    "id": call_id,
                })
                action, feedback = normalize_plan_decision(decision)
                if action == "approve":
                    prepared_results[call_id] = ToolMessage(
                        "用户已批准该计划，已退出计划模式。请立即按计划逐步实施。",
                        tool_call_id=call_id, name=name,
                    )
                    plan_state_updates["execution_mode"] = "default"
                    plan_state_updates["plan_auto_approve_edits"] = False
                    plan_state_updates["plan_exit_turn"] = False
                elif action == "approve_edits":
                    prepared_results[call_id] = ToolMessage(
                        "用户已批准该计划并授权本轮自动放行文件编辑（write_file / edit_file / multi_edit），"
                        "已退出计划模式。请立即按计划逐步实施。",
                        tool_call_id=call_id, name=name,
                    )
                    plan_state_updates["execution_mode"] = "default"
                    plan_state_updates["plan_auto_approve_edits"] = True
                    plan_state_updates["plan_exit_turn"] = False
                elif action == "exit":
                    prepared_results[call_id] = ToolMessage(
                        "用户选择暂不执行该计划，已退出计划模式。",
                        tool_call_id=call_id, name=name,
                    )
                    plan_state_updates["execution_mode"] = "default"
                    plan_state_updates["plan_auto_approve_edits"] = False
                    plan_state_updates["plan_exit_turn"] = True
                else:
                    detail = f"修改意见如下：{feedback}\n" if feedback else ""
                    prepared_results[call_id] = ToolMessage(
                        f"用户未批准当前计划，{detail}请调整后重新调用 submit_plan。",
                        tool_call_id=call_id, name=name,
                    )
                    plan_state_updates["execution_mode"] = "plan"
                    plan_state_updates["plan_auto_approve_edits"] = False
                    plan_state_updates["plan_exit_turn"] = False
                continue

            if (
                current_mode == "plan"
                and name not in PLAN_ALLOWED_TOOLS
                and not is_tool_call_read_only(tc, tools_by_name)
            ):
                prepared_results[call_id] = ToolMessage(
                    PLAN_BLOCKED_MESSAGE, tool_call_id=call_id, name=name, status="error",
                )
                continue

            if name == "ask_user":
                from .tools.collaboration import question_answer, question_answer_json

                if not allow_questions:
                    prepared_results[call_id] = ToolMessage(
                        "当前无法询问用户，请根据已有信息自行做出合理选择，并在回答中说明你的假设",
                        tool_call_id=call_id, name=name,
                    )
                    continue
                answer = interrupt({
                    "type": "question", "question": question_args.question,
                    "options": [option.model_dump() for option in question_args.options],
                    "multi_select": question_args.multi_select, "id": call_id,
                })
                try:
                    normalized = question_answer(question_args, answer)
                except ValueError as exc:
                    prepared_results[call_id] = ToolMessage(
                        f"错误：问题回答格式不合法：{exc}",
                        tool_call_id=call_id, name=name, status="error",
                    )
                else:
                    prepared_results[call_id] = ToolMessage(
                        question_answer_json(normalized), tool_call_id=call_id, name=name,
                    )
                continue

            approval_key: str | None = None
            key_fn = (tool.metadata or {}).get("approval_key")
            if callable(key_fn):
                key = key_fn(tc.get("args") or {})
                if key and key != tc["name"]:
                    approval_key = key

            eval_mode: ExecutionMode = current_mode if current_mode in MODE_CYCLE else "default"
            perm = approval.evaluate(
                tc["name"],
                tc.get("args") or {},
                mode=eval_mode,
                approval_key=approval_key,
            )
            if perm.decision == "deny":
                prepared_results[call_id] = ToolMessage(
                    f"错误：工具 {name} 的本次调用{perm.reason}，已拒绝执行，未产生任何副作用。"
                    "请勿重复相同操作，请换用合规方案或向用户说明限制。",
                    tool_call_id=call_id,
                    name=name,
                    status="error",
                )
                continue

            needs_approval = perm.decision == "ask"
            if needs_approval and auto_approve_edits and tc["name"] in PLAN_EDIT_TOOLS and perm.source == "fallback":
                needs_approval = False
            if needs_approval:
                approval_payload: dict[str, Any] = {
                    "type": "approval",
                    "tool": tc["name"],
                    "args": tc["args"],
                    "id": tc["id"],
                }
                if approval_key:
                    approval_payload["approval_key"] = approval_key
                if requests_unsandboxed(name, tc["args"]):
                    approval_payload["unsandboxed"] = True
                suggested = approval.suggest_rule(tc["name"], tc.get("args") or {}, approval_key=approval_key)
                if suggested:
                    approval_payload["suggested_rule"] = suggested
                if perm.rule:
                    approval_payload["matched_rule"] = perm.rule
                    approval_payload["matched_source"] = perm.source
                decision = interrupt(approval_payload)
                decisions[tc["id"]] = _normalize_decision(decision)

        # 阶段 2：执行
        results: list[ToolMessage] = []
        state_updates: dict[str, Any] = {}
        todo_calls = state.get("todo_calls_since_update", 0)
        todo_nudge_sent = state.get("todo_nudge_sent", False)
        cur_failed_sig = last_failed_sig
        cur_failures = consecutive_failures
        cur_failed_err = last_failed_error

        def execute(call: dict) -> tuple[ToolMessage, dict | None]:
            prepared = prepared_results.get(call["id"])
            if prepared is not None:
                return prepared, None
            if cancel_event.is_set():
                return _cancelled_tool_result(call)
            return _execute_tool_call(
                call, tools_by_name, decisions.get(call["id"]), max_tool_output_chars,
            )

        with ThreadPoolExecutor(max_workers=8, thread_name_prefix="mimir-tool") as executor:
            for group in _group_tool_calls(calls, tools_by_name):
                if len(group) == 1 or cancel_event.is_set():
                    outputs = [execute(call) for call in group]
                else:
                    futures = [executor.submit(copy_context().run, execute, call) for call in group]
                    outputs = []
                    for call, future in zip(group, futures, strict=True):
                        if cancel_event.is_set():
                            future.cancel()
                        outputs.append(_cancelled_tool_result(call) if future.cancelled() else future.result())
                for call, (message, state_update) in zip(group, outputs, strict=True):
                    results.append(message)
                    if state_update:
                        state_updates.update(state_update)
                    if message.name == "todo_write":
                        if message.status == "success":
                            todo_calls, todo_nudge_sent = 0, False
                    else:
                        todo_calls += 1
                    if call["id"] not in loop_intercepted_ids and not cancel_event.is_set():
                        if message.status == "success":
                            cur_failed_sig, cur_failures, cur_failed_err = "", 0, ""
                        else:
                            sig = tool_call_signature(call["name"], call.get("args"))
                            if sig == cur_failed_sig:
                                cur_failures += 1
                            else:
                                cur_failed_sig = sig
                                cur_failures = 1
                            cur_failed_err = str(message.content or "").strip()[:240]
        if invalid_calls:
            seen_ids = {str(tc.get("id")) for tc in calls if tc.get("id")}
            invalid_results = _build_invalid_tool_results(invalid_calls, seen_ids=seen_ids)
            results.extend(invalid_results)
            todo_calls += len(invalid_results)
        todos = state_updates.get("todos", state.get("todos", []))
        if todos and results and any(item["status"] != "completed" for item in todos):
            if todo_calls >= todo_nudge_calls and not todo_nudge_sent:
                results[-1] = with_todo_reminder(results[-1], "nudge", todos)
                todo_nudge_sent = True
        return {
            **state_updates,
            **plan_state_updates,
            "messages": results,
            "todo_calls_since_update": todo_calls,
            "todo_nudge_sent": todo_nudge_sent,
            "last_failed_tool_sig": cur_failed_sig,
            "consecutive_tool_failures": cur_failures,
            "last_failed_tool_error": cur_failed_err,
        }

    def route_after_tools(state: AgentState) -> str:
        if state.get("plan_exit_turn"):
            return END
        return route_in(state)

    def route(state: AgentState) -> str:
        if cancel_event.is_set() or not state["messages"]:
            return END
        last = state["messages"][-1]
        has_calls = bool(getattr(last, "tool_calls", None) or getattr(last, "invalid_tool_calls", None))
        return "tools" if isinstance(last, AIMessage) and has_calls else END

    graph = StateGraph(AgentState)
    graph.add_node("compact", compact_node)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    graph.add_conditional_edges(START, route_in, ["compact", "agent", END])
    graph.add_edge("compact", "agent")
    graph.add_conditional_edges("agent", route, ["tools", END])
    graph.add_conditional_edges("tools", route_after_tools, ["compact", "agent", END])
    return graph.compile(checkpointer=checkpointer)
