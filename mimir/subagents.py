"""子智能体角色定义、执行器与 subagent 工具。"""
from __future__ import annotations

import fnmatch
import logging
import re
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langgraph.errors import GraphRecursionError
from langgraph.types import Command
from pydantic import Field
from rich.console import Group
from rich.table import Table
from rich.text import Text

from .approval import ApprovalPolicy
from .config import REASONING_LEVELS, ModelConfig
from .frontmatter import parse_frontmatter
from .graph import build_agent_graph, invalid_tool_call_message, message_text
from .prompts import render_system_prompt
from .skills import build_skill_tools
from .tools import build_tools
from .tools._common import ToolResult, current_tool_call_id, fail, sanitize_filename_part, set_meta, truncate_output
from .tools.context import ToolContext
from .transcript import now_iso
from .turn import SubagentProgress
from .usage import fmt_tokens, summarize

if TYPE_CHECKING:
    from .agent import AgentRuntime

logger = logging.getLogger(__name__)

SUBAGENT_FORBIDDEN_TOOLS = frozenset({
    "subagent",
    "ask_user",
    "todo_write",
    "submit_plan",
    "shell_output",
    "kill_shell",
})

_MAX_STEPS_SUMMARY_PROMPT = (
    "已达到最大步数上限，不能再调用工具。请基于目前已经收集到的所有信息，"
    "立即输出一份清晰、客观的阶段性总结（包括已完成的部分、关键发现与路径证据、以及尚未完成的部分）。"
)

_NAME_PATTERN = re.compile(r"[A-Za-z0-9_-]+")
_COMMON_PROMPT = """你在独立子上下文中工作，无法查看主会话的聊天历史，所需背景以收到的任务说明为准。
主智能体只能看到你的最终回复；把结论、关键证据与尚缺的信息写进最终回复。
引用代码时写清准确的 `路径:行号`，以实际读取内容为依据，不编造文件、行号或执行结果。
不要反问用户；信息不足时先完成可确定的部分，并在结论中说明缺什么、哪些判断依赖假设。"""


@dataclass(frozen=True)
class SubagentSpec:
    name: str
    description: str
    system_prompt: str
    tools_spec: Literal["readonly", "all"] | list[str] = "readonly"
    model: str = "inherit"
    reasoning: str | None = None
    max_steps: int = 25
    source: Literal["builtin", "user", "project"] = "builtin"


def _builtin_specs() -> dict[str, SubagentSpec]:
    return {
        "explore": SubagentSpec(
            name="explore",
            description="只读搜索代码库、阅读文件与查阅资料，定位实现和调用关系。",
            system_prompt=f"""你是负责代码与资料调研的 explore 子智能体。
{_COMMON_PROMPT}

仅使用只读工具。先按任务定位关键文件，再读取必要上下文，沿调用关系核实结论。
最终回复先回答任务问题，再列出关键位置与证据；区分已确认事实与推测，避免粘贴大段文件内容。""",
        ),
        "plan": SubagentSpec(
            name="plan",
            description="只读调研架构与改动影响，给出可执行的实现方案和验证方法。",
            system_prompt=f"""你是负责架构调研与实现规划的 plan 子智能体。
{_COMMON_PROMPT}

仅使用只读工具。先理解现有实现、项目约定与任务约束，再判断改动范围和依赖。
最终回复给出推荐方案、需要修改的文件与关键接口、实施顺序及对应的验证方法。
存在多种可行方案时做出选择并说明主要取舍；列明影响范围、真实风险和未决信息。""",
            max_steps=30,
        ),
        "general": SubagentSpec(
            name="general",
            description="独立完成文件修改、前台命令与测试验证等完整子任务。",
            system_prompt=f"""你是负责工程任务执行的 general 子智能体。
{_COMMON_PROMPT}

按任务范围完成调研、修改和必要验证。修改文件前先读取，遵守工具审批，仅以前台方式运行 Shell 命令。
保持改动聚焦，尊重已有代码风格与用户修改。根据实际验证结果说明完成的行为和仍待解决的问题。
最终回复包含改动结果、关键文件位置与验证结论，便于主智能体汇总并继续工作。""",
            tools_spec="all",
            max_steps=40,
        ),
    }


def _parse_spec(
    metadata: dict[str, Any],
    body: str,
    default_name: str,
    source: Literal["user", "project"],
    *,
    default_max_steps: int = 25,
) -> SubagentSpec:
    name = metadata.get("name", default_name)
    if not isinstance(name, str) or not _NAME_PATTERN.fullmatch(name):
        raise ValueError("name 仅允许字母、数字、_、-")
    description = metadata.get("description")
    if not isinstance(description, str) or not description.strip():
        raise ValueError("description 必须是非空字符串")
    if not body.strip():
        raise ValueError("正文必须包含系统提示词")

    tools = metadata.get("tools", "readonly")
    if isinstance(tools, list):
        if any(not isinstance(tool, str) or not tool.strip() for tool in tools):
            raise ValueError("tools 列表中的工具名必须是非空字符串")
        tools = [tool.strip() for tool in tools]
    elif not isinstance(tools, str) or tools not in ("readonly", "all"):
        raise ValueError("tools 必须为 readonly、all 或工具名列表")

    model = metadata.get("model", "inherit")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model 必须为 inherit 或模型 profile 名")
    reasoning = metadata.get("reasoning")
    if reasoning is False:  # YAML 1.1 会把未加引号的 off 解析成 False
        reasoning = "off"
    if reasoning is not None and (not isinstance(reasoning, str) or reasoning not in REASONING_LEVELS):
        raise ValueError(f"reasoning 必须为 {' / '.join(REASONING_LEVELS)}")
    max_steps = metadata.get("max_steps", default_max_steps)
    if type(max_steps) is not int or not 1 <= max_steps <= 100:
        raise ValueError("max_steps 必须为 1..100 的正整数")

    return SubagentSpec(
        name=name, description=description.strip(), system_prompt=body.strip(), tools_spec=tools,
        model=model.strip(), reasoning=reasoning, max_steps=max_steps, source=source,
    )


def load_subagent_specs(
    workspace: Path,
    home: Path,
    *,
    default_max_steps: int = 25,
) -> tuple[dict[str, SubagentSpec], list[str]]:
    """按 builtin < user < project 合并角色；home 为 MIMIR_HOME，错误文件跳过并返回加载警告。"""
    specs = _builtin_specs()
    warnings: list[str] = []
    sources: tuple[tuple[Literal["user", "project"], Path], ...] = (
        ("user", home / "agents"),
        ("project", workspace / ".mimir" / "agents"),
    )
    for source, directory in sources:
        for path in sorted(directory.glob("*.md")):
            if not path.is_file():
                continue
            try:
                metadata, body = parse_frontmatter(path.read_text(encoding="utf-8"))
                spec = _parse_spec(metadata, body, path.stem, source, default_max_steps=default_max_steps)
            except (OSError, UnicodeError, ValueError) as e:
                warning = f"加载子智能体角色 {path.as_posix()} 失败：{e}"
                warnings.append(warning)
                logger.warning("%s", warning)
                continue
            specs[spec.name] = spec
    return specs, warnings


def _is_mcp_tool(tool: BaseTool) -> bool:
    meta = tool.metadata or {}
    return bool(meta.get("mcp_direct") or meta.get("mcp_gateway") or meta.get("mcp_resource"))


def select_role_tools(
    spec: SubagentSpec,
    tools: Sequence[BaseTool],
    *,
    mcp: Any = None,
    disabled: Sequence[str] = (),
) -> list[BaseTool]:
    """按角色定义筛选子智能体可用工具，始终剔除禁止递归或干扰主会话的工具。

    传入 mcp（McpManager）时，同时按角色规则纳入只读/全部或通配匹配的 MCP 工具（含延迟服务）。
    """
    candidates = [t for t in tools if t.name not in SUBAGENT_FORBIDDEN_TOOLS]
    if mcp is not None:
        candidates = [t for t in candidates if not _is_mcp_tool(t)]
    if spec.tools_spec == "readonly":
        selected = [t for t in candidates if (t.metadata or {}).get("read_only")]
    elif spec.tools_spec == "all":
        selected = list(candidates)
    else:
        patterns = list(spec.tools_spec)
        selected = [
            t for t in candidates
            if any(fnmatch.fnmatchcase(t.name, pat) if "*" in pat else t.name == pat for pat in patterns)
        ]
    if mcp is not None and getattr(mcp, "enabled", False):
        selected.extend(mcp.build_subagent_tools(spec.tools_spec, disabled=disabled))
    return selected


def is_role_read_only(
    spec: SubagentSpec,
    tools: Sequence[BaseTool],
    *,
    mcp: Any = None,
    disabled: Sequence[str] = (),
) -> bool:
    """角色最终可用工具全部标记 read_only=True 时，该角色为只读（可并行、免批）。"""
    role_tools = select_role_tools(spec, tools, mcp=mcp, disabled=disabled)
    return all(bool((t.metadata or {}).get("read_only")) for t in role_tools)


def _pending_interrupts(graph: Any, config: dict) -> list:
    st = graph.get_state(config)
    ints = getattr(st, "interrupts", None)
    if ints is None:
        ints = [i for t in st.tasks for i in getattr(t, "interrupts", ())]
    return list(ints)


def _repair_dangling(graph: Any, config: dict, reason: str) -> int:
    """补齐子图末尾悬空的 tool_calls / invalid_tool_calls，保证检查点可安全用于总结或后续 resume。"""
    st = graph.get_state(config)
    msgs = list((st.values or {}).get("messages", []))
    last = msgs[-1] if msgs else None
    valid_calls = list(last.tool_calls) if isinstance(last, AIMessage) and last.tool_calls else []
    invalid_calls = list(getattr(last, "invalid_tool_calls", None) or []) if isinstance(last, AIMessage) else []
    if not valid_calls and not invalid_calls:
        return 0
    repairs: list[ToolMessage] = []
    seen_ids: set[str] = set()
    for tc in valid_calls:
        seen_ids.add(str(tc["id"]))
        repairs.append(ToolMessage(reason, tool_call_id=tc["id"], name=tc["name"], status="error"))
    for idx, ic in enumerate(invalid_calls):
        msg = invalid_tool_call_message(ic, index=idx)
        if msg.tool_call_id in seen_ids:
            continue
        seen_ids.add(msg.tool_call_id)
        repairs.append(msg)
    graph.update_state(config, {"messages": repairs}, as_node="tools")
    return len(repairs)


def _format_tool_activity(calls: Sequence[Mapping[str, Any]]) -> str:
    parts: list[str] = []
    for tc in calls[:2]:
        name = str(tc.get("name") or "?")
        args = tc.get("args") or {}
        detail = ""
        if isinstance(args, dict):
            for key in ("pattern", "path", "command", "query", "url"):
                val = args.get(key)
                if isinstance(val, str) and val.strip():
                    detail = val.strip().splitlines()[0]
                    if len(detail) > 28:
                        detail = detail[:27] + "…"
                    break
        parts.append(f'{name} "{detail}"' if detail else name)
    if len(calls) > 2:
        parts.append(f"等 {len(calls)} 项")
    return " · ".join(parts)


def _last_ai_text(messages: Sequence[BaseMessage]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, AIMessage):
            text = message_text(msg).strip()
            if text:
                return text
    return ""


def _build_subagent_system_prompt(
    spec: SubagentSpec, *, workspace: Path, model: str, tools: Sequence[BaseTool],
) -> str:
    env_line = render_system_prompt(
        "当前环境：日期 {date}（{weekday}），系统 {os}，工作目录 {workspace}，模型 {model}，可用工具：{tools}。",
        agent_name=spec.name, workspace=workspace, model=model, tools=[t.name for t in tools],
    )
    return f"{spec.system_prompt}\n\n{env_line}"


class SubagentRunner:
    """子智能体执行器：隔离工具上下文与图状态，复用主运行时的审批锁、取消信号与用量统计。"""

    def __init__(
        self,
        runtime: AgentRuntime,
        specs: dict[str, SubagentSpec],
        warnings: list[str] | None = None,
    ):
        self.rt = runtime
        self.specs = dict(specs)
        self.warnings = list(warnings or [])
        self._lock = threading.Lock()
        self._contexts: dict[tuple[str, str], ToolContext] = {}
        self._run_locks: dict[tuple[str, str], threading.Lock] = {}
        self._active: dict[tuple[str, str], dict[str, Any]] = {}

    def clear_contexts(self) -> None:
        """主会话新建或切换时清空子智能体的内存上下文缓存（FileTracker / ShellSession）。"""
        with self._lock:
            self._contexts.clear()
            self._run_locks.clear()
            self._active.clear()

    def clear_file_trackers(self) -> None:
        """文件回退后清空所有已缓存子智能体的 FileTracker，防止持旧 mtime/hash 误判。"""
        with self._lock:
            for ctx in self._contexts.values():
                ctx.files.clear()

    def active_snapshot(self, parent_thread_id: str) -> dict[str, dict[str, Any]]:
        """返回指定父会话中正在运行的子智能体实时快照（供 /agents 即时查看）。"""
        with self._lock:
            return {
                aid: dict(info)
                for (pid, aid), info in self._active.items()
                if pid == parent_thread_id
            }

    def is_read_only(self, agent_name: str) -> bool:
        spec = self.specs.get(agent_name)
        if spec is None:
            return False
        return is_role_read_only(
            spec,
            self.rt.tools,
            mcp=getattr(self.rt, "mcp", None),
            disabled=self.rt.settings.tools.disabled,
        )

    def is_call_read_only(self, args: dict[str, Any]) -> bool:
        """供 graph._group_tool_calls 与未来计划模式按参数动态判定本次 subagent 调用是否只读。"""
        agent_name = str(args.get("agent") or "").strip()
        spec = self.specs.get(agent_name)
        if spec is None:
            return False
        resume = str(args.get("resume") or "").strip()
        if resume:
            existing = self.rt.store.get_subagent_run(self.rt.thread_id, resume)
            if existing is None or existing.agent_name != spec.name:
                return False
        return self.is_read_only(spec.name)

    def resolve_model(
        self,
        spec: SubagentSpec,
        *,
        warn: bool = True,
        model_override: str | None = None,
    ) -> tuple[str, ModelConfig, str]:
        """动态读取当前运行时配置解析模型与推理强度（兼容 v1.3.0 会话内 /provider 热更新）。"""
        models = self.rt.settings.models
        override = model_override.strip() if isinstance(model_override, str) and model_override.strip() else None
        if override and override != "inherit":
            if override in models:
                mc = models[override]
                reasoning = spec.reasoning if spec.reasoning is not None else self.rt.reasoning_for(override)
                return override, mc, reasoning
            if warn:
                logger.warning(
                    "命令为子智能体 %s 指定的模型 %r 不在当前配置中，自动回退为默认解析模型",
                    spec.name, override,
                )
        configured = (
            spec.model if spec.model != "inherit"
            else self.rt.settings.agent.subagents.models.get(spec.name, "inherit")
        )
        if not configured or configured == "inherit":
            model_name = self.rt.model_name
        elif configured in models:
            model_name = configured
        else:
            if warn:
                logger.warning(
                    "子智能体 %s 指定的模型 %r 不在当前配置中，自动回退为主会话模型 %s",
                    spec.name, configured, self.rt.model_name,
                )
            model_name = self.rt.model_name
        mc = models[model_name]
        reasoning = spec.reasoning if spec.reasoning is not None else self.rt.reasoning_for(model_name)
        return model_name, mc, reasoning

    def _get_context_and_lock(self, parent_thread_id: str, agent_id: str) -> tuple[ToolContext, threading.Lock]:
        key = (parent_thread_id, agent_id)
        with self._lock:
            ctx = self._contexts.get(key)
            if ctx is None:
                parent_ctx = self.rt.tool_ctx
                ctx = ToolContext(
                    rg_path=parent_ctx.rg_path,
                    session_id=f"sub:{parent_thread_id}:{agent_id}",
                    is_subagent=True,
                    cancel_event=parent_ctx.cancel_event,
                    shell_spec=parent_ctx.shell_spec,
                    web_cache=parent_ctx.web_cache,
                )
                self._contexts[key] = ctx
            run_lock = self._run_locks.get(key)
            if run_lock is None:
                run_lock = threading.Lock()
                self._run_locks[key] = run_lock
            return ctx, run_lock

    def _emit_progress(
        self,
        call_id: str,
        agent_id: str,
        agent: str,
        description: str,
        step: int,
        activity: str,
        *,
        parent_thread_id: str = "",
        done: bool = False,
        error: bool = False,
        input_tokens: int = 0,
        output_tokens: int = 0,
        elapsed_ms: int = 0,
    ) -> None:
        if parent_thread_id:
            key = (parent_thread_id, agent_id)
            with self._lock:
                if done:
                    self._active.pop(key, None)
                else:
                    prev = self._active.get(key)
                    self._active[key] = {
                        "step": step,
                        "activity": activity,
                        "started_at": prev["started_at"] if prev else time.monotonic(),
                    }
        bridge = self.rt.tool_ctx.turn_bridge
        if bridge is not None:
            bridge.emit_event(SubagentProgress(
                call_id=call_id, agent_id=agent_id, agent=agent,
                description=description, step=step, activity=activity,
                done=done, error=error,
                input_tokens=input_tokens, output_tokens=output_tokens, elapsed_ms=elapsed_ms,
            ))

    def _summarize_on_max_steps(
        self,
        llm: Any,
        sub_graph: Any,
        sub_config: dict,
        sub_system_prompt: str,
        model_name: str,
        model_id: str,
        fallback_messages: Sequence[BaseMessage],
    ) -> str:
        """达到 max_steps 时，用无工具绑定的模型基于已收集信息输出阶段性总结。"""
        st = sub_graph.get_state(sub_config)
        history = list((st.values or {}).get("messages", []))
        request = [SystemMessage(sub_system_prompt), *history, HumanMessage(_MAX_STEPS_SUMMARY_PROMPT)]
        try:
            resp = llm.invoke(request, sub_config)
        except Exception:
            logger.warning("子智能体达到步数上限后生成阶段性总结失败，退回已有进展", exc_info=True)
            return _last_ai_text(fallback_messages) or "（已达步数上限，未生成总结，可用 resume 继续）"
        text = message_text(resp).strip()
        if isinstance(resp, AIMessage):
            meta = dict(resp.response_metadata or {})
            meta["agent_profile"] = model_name
            meta.setdefault("model_name", model_id)
            clean_resp = resp.model_copy(update={
                "tool_calls": [],
                "response_metadata": meta,
            })
            sub_graph.update_state(sub_config, {"messages": [clean_resp]}, as_node="agent")
        return text or _last_ai_text(fallback_messages) or "（已达步数上限，未生成总结，可用 resume 继续）"

    def run(
        self,
        *,
        agent: str,
        prompt: str,
        description: str,
        resume: str | None = None,
        model_override: str | None = None,
    ) -> str | ToolResult:
        agent_name = agent.strip()
        spec = self.specs.get(agent_name)
        if spec is None:
            return fail(f"未知子智能体角色：{agent_name}（可选：{', '.join(self.specs)}）")
        if not prompt.strip():
            return fail("prompt 不能为空，请写清交给子智能体的具体任务与背景。")

        parent_thread_id = self.rt.thread_id
        resume_id = resume.strip() if isinstance(resume, str) and resume.strip() else None
        if resume_id is not None:
            existing = self.rt.store.get_subagent_run(parent_thread_id, resume_id)
            if existing is None:
                return fail(f"找不到属于当前会话的子智能体 {resume_id}（请确认 agent_id 是否正确且属于当前会话）")
            if existing.agent_name != spec.name:
                return fail(f"子智能体 {resume_id} 的角色为 {existing.agent_name}，与请求的 {spec.name} 不匹配")
            agent_id = resume_id
        else:
            existing = None
            agent_id = uuid.uuid4().hex[:8]

        desc = " ".join(description.split()) or spec.name
        call_id = current_tool_call_id.get() or f"sub-{agent_id}"
        sub_ctx, run_lock = self._get_context_and_lock(parent_thread_id, agent_id)

        with run_lock:
            sub_ctx.snapshot_recorder = self.rt.tool_ctx.snapshot_recorder
            sub_ctx.sandbox_mode = self.rt.tool_ctx.sandbox_mode
            bridge = self.rt.tool_ctx.turn_bridge
            sub_engine = (
                bridge.subagent_permission_engine
                if bridge is not None and bridge.subagent_permission_engine is not None
                else getattr(self.rt.approval, "engine", None)
            )
            sub_ctx.permission_engine = sub_engine
            try:
                return self._execute(
                    spec=spec,
                    parent_thread_id=parent_thread_id,
                    agent_id=agent_id,
                    description=desc,
                    prompt=prompt,
                    call_id=call_id,
                    sub_ctx=sub_ctx,
                    existing=existing,
                    model_override=model_override,
                )
            finally:
                sub_ctx.snapshot_recorder = None
                sub_ctx.permission_engine = None

    def _execute(
        self,
        *,
        spec: SubagentSpec,
        parent_thread_id: str,
        agent_id: str,
        description: str,
        prompt: str,
        call_id: str,
        sub_ctx: ToolContext,
        existing: Any,
        model_override: str | None = None,
    ) -> str | ToolResult:
        started = time.perf_counter()
        started_iso = now_iso()
        sub_thread_id = f"sub:{parent_thread_id}:{agent_id}"
        model_name, mc, reasoning = self.resolve_model(spec, model_override=model_override)
        llm = self.rt.create_subagent_llm(mc, reasoning=reasoning)
        skills = getattr(self.rt, "skills", None)
        skill_dirs = skills.read_dirs if skills is not None else ()
        candidate_tools = build_tools(
            self.rt.settings.tools, sub_ctx, reuse_probes=True, extra_read_dirs=skill_dirs,
        )
        if skills is not None and "load_skill" not in self.rt.settings.tools.disabled:
            candidate_tools.extend(build_skill_tools(skills))
        role_tools = select_role_tools(
            spec,
            candidate_tools,
            mcp=getattr(self.rt, "mcp", None),
            disabled=self.rt.settings.tools.disabled,
        )
        sub_approval = ApprovalPolicy(
            self.rt.approval.required,
            enabled=self.rt.approval.enabled,
            arg_rules=self.rt.approval.arg_rules,
            engine=sub_ctx.permission_engine,
        )
        sub_approval.session_allowed = set(self.rt.approval.session_allowed)
        parent_mode = getattr(self.rt, "mode", "default")
        sub_mode = parent_mode if parent_mode in ("default", "accept-edits", "auto") else "default"
        sub_system_prompt = _build_subagent_system_prompt(
            spec,
            workspace=self.rt.settings.tools.workspace,
            model=f"{mc.name}（{mc.model}）",
            tools=role_tools,
        )
        sub_extra: list[AIMessage] = []
        sub_graph = build_agent_graph(
            llm=llm,
            tools=role_tools,
            system_prompt=lambda: sub_system_prompt,
            project_context=self.rt.project_info,
            approval=sub_approval,
            checkpointer=self.rt.store.checkpointer,
            context=self.rt.settings.agent.context,
            context_window=mc.context_window,
            profile=model_name,
            max_tool_output_chars=self.rt.settings.tools.max_output_chars,
            max_stream_retries=self.rt.settings.agent.stream_retries,
            on_usage=sub_extra.append,
            cancel_event=sub_ctx.cancel_event,
            loop_detect_threshold=self.rt.settings.agent.loop_detect_threshold,
            questions_enabled=False,
        )
        sub_config = {
            "configurable": {
                "thread_id": sub_thread_id,
                "allow_user_questions": False,
                "execution_mode": sub_mode,
            },
            "recursion_limit": spec.max_steps * 2 + 4,
        }

        if existing is not None:
            _repair_dangling(sub_graph, sub_config, "上次执行被中断，未执行该工具调用。")
        prior_msgs = list((sub_graph.get_state(sub_config).values or {}).get("messages", []))
        start_count = len(prior_msgs)

        base_steps = existing.steps if existing is not None else 0
        base_input = existing.input_tokens if existing is not None else 0
        base_output = existing.output_tokens if existing is not None else 0
        base_elapsed_ms = existing.elapsed_ms if existing is not None else 0

        self.rt.store.save_subagent_run(
            parent_thread_id, agent_id,
            agent_name=spec.name, description=description, model=model_name,
            status="running", steps=base_steps,
            input_tokens=base_input, output_tokens=base_output, elapsed_ms=base_elapsed_ms,
        )
        self._emit_progress(
            call_id, agent_id, spec.name, description, 0, "启动中…",
            parent_thread_id=parent_thread_id,
        )

        step = 0
        tool_rounds = 0
        last_tool = ""
        hit_max_steps = False
        cancelled = False
        error_text = ""
        payload: Any = {"messages": [HumanMessage(prompt)], "execution_mode": sub_mode}

        try:
            while True:
                if sub_ctx.cancel_event.is_set():
                    cancelled = True
                    break
                stream = sub_graph.stream(payload, sub_config, stream_mode=["updates"])
                try:
                    for _, data in stream:
                        if not isinstance(data, dict):
                            continue
                        for node, value in data.items():
                            if not isinstance(value, dict):
                                continue
                            if node == "agent":
                                for msg in value.get("messages") or []:
                                    if not isinstance(msg, AIMessage):
                                        continue
                                    if msg.tool_calls:
                                        tool_rounds += 1
                                        if tool_rounds > spec.max_steps:
                                            hit_max_steps = True
                                            break
                                        step += 1
                                        last_tool = _format_tool_activity(msg.tool_calls)
                                        self._emit_progress(
                                            call_id, agent_id, spec.name, description,
                                            step, last_tool, parent_thread_id=parent_thread_id,
                                        )
                                    else:
                                        self._emit_progress(
                                            call_id, agent_id, spec.name, description,
                                            step, "整理结论…", parent_thread_id=parent_thread_id,
                                        )
                                if hit_max_steps:
                                    break
                            elif node == "tools":
                                activity = f"思考中 · 刚完成 {last_tool}" if last_tool else "思考中…"
                                self._emit_progress(
                                    call_id, agent_id, spec.name, description,
                                    step, activity, parent_thread_id=parent_thread_id,
                                )
                        if hit_max_steps or sub_ctx.cancel_event.is_set():
                            break
                except GraphRecursionError:
                    hit_max_steps = True
                    break
                finally:
                    close = getattr(stream, "close", None)
                    if close is not None:
                        close()

                if hit_max_steps:
                    break
                if sub_ctx.cancel_event.is_set():
                    cancelled = True
                    break

                interrupts = _pending_interrupts(sub_graph, sub_config)
                if not interrupts:
                    break
                val = dict(interrupts[0].value or {})
                val["subagent"] = {"agent": spec.name, "agent_id": agent_id, "description": description}
                self._emit_progress(
                    call_id, agent_id, spec.name, description,
                    step, f"等待审批：{val.get('approval_key') or val.get('tool', '?')}",
                    parent_thread_id=parent_thread_id,
                )
                bridge = self.rt.tool_ctx.turn_bridge
                if bridge is not None:
                    decision, _ = bridge.request_approval(val)
                else:
                    decision = {"approved": False, "feedback": "当前环境无法进行人工审批，已拒绝执行。"}
                if sub_ctx.cancel_event.is_set():
                    cancelled = True
                    break
                payload = Command(resume=decision)

            if cancelled:
                _repair_dangling(sub_graph, sub_config, "操作已被用户中断，未执行。")
                status = "interrupted"
                result: str | ToolResult = ToolResult("操作已被用户中断，子智能体未完成。", is_error=True)
            elif hit_max_steps:
                _repair_dangling(sub_graph, sub_config, "已达到子智能体步数上限，未执行本次工具调用。")
                snapshot_msgs = list((sub_graph.get_state(sub_config).values or {}).get("messages", []))[start_count:]
                reply_text = self._summarize_on_max_steps(
                    llm, sub_graph, sub_config, sub_system_prompt, model_name, mc.model, snapshot_msgs,
                )
                status = "max_steps"
                header = (
                    f"[subagent: {spec.name} | agent_id: {agent_id}]"
                    f"（已达步数上限 {spec.max_steps}，以下为阶段性进展，可用 resume 继续）"
                )
                result = self._format_output(parent_thread_id, agent_id, call_id, header, reply_text)
            else:
                new_msgs = list((sub_graph.get_state(sub_config).values or {}).get("messages", []))[start_count:]
                reply_text = _last_ai_text(new_msgs) or "（子智能体未返回正文）"
                status = "completed"
                header = f"[subagent: {spec.name} | agent_id: {agent_id}]"
                result = self._format_output(parent_thread_id, agent_id, call_id, header, reply_text)
        except Exception as exc:
            logger.exception("子智能体 %s (#%s) 执行失败", spec.name, agent_id)
            _repair_dangling(sub_graph, sub_config, f"子智能体执行异常中止：{type(exc).__name__}")
            status = "error"
            error_text = f"{type(exc).__name__}: {exc}"
            result = fail(f"子智能体 {spec.name} 执行失败：{error_text}")

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        self._finalize_run(
            sub_graph=sub_graph,
            sub_config=sub_config,
            sub_thread_id=sub_thread_id,
            parent_thread_id=parent_thread_id,
            agent_id=agent_id,
            spec=spec,
            description=description,
            model_name=model_name,
            model_id=mc.model,
            start_count=start_count,
            started_iso=started_iso,
            sub_extra=sub_extra,
            status=status,
            step=step,
            base_steps=base_steps,
            base_input=base_input,
            base_output=base_output,
            base_elapsed_ms=base_elapsed_ms,
            elapsed_ms=elapsed_ms,
            call_id=call_id,
            error_text=error_text,
        )
        return result

    def _format_output(
        self,
        parent_thread_id: str,
        agent_id: str,
        call_id: str,
        header: str,
        body: str,
    ) -> str:
        full_text = f"{header}\n\n{body}"
        limit = self.rt.settings.tools.max_output_chars
        if len(full_text) <= limit:
            return full_text
        spill_path: Path | None = None
        if self.rt.settings.tools.shell_output_dir is not None:
            safe_session = sanitize_filename_part(parent_thread_id or "default")
            safe_call = sanitize_filename_part(call_id)
            spill_path = (
                self.rt.settings.tools.shell_output_dir
                / safe_session
                / f"subagent-{agent_id}-{safe_call}.txt"
            )
        return truncate_output(full_text, limit, keep="head_tail", spill_to=spill_path)

    def _finalize_run(
        self,
        *,
        sub_graph: Any,
        sub_config: dict,
        sub_thread_id: str,
        parent_thread_id: str,
        agent_id: str,
        spec: SubagentSpec,
        description: str,
        model_name: str,
        model_id: str,
        start_count: int,
        started_iso: str,
        sub_extra: Sequence[AIMessage],
        status: str,
        step: int,
        base_steps: int,
        base_input: int,
        base_output: int,
        base_elapsed_ms: int,
        elapsed_ms: int,
        call_id: str,
        error_text: str,
    ) -> None:
        all_msgs = list((sub_graph.get_state(sub_config).values or {}).get("messages", []))
        new_msgs = all_msgs[start_count:]
        raw_ai = [m for m in new_msgs if isinstance(m, AIMessage)] + list(sub_extra)
        seen_ids: set[str] = set()
        ai_msgs: list[AIMessage] = []
        for idx, msg in enumerate(raw_ai):
            mid = msg.id or f"sub:{agent_id}:{start_count}:{idx}:{uuid.uuid4().hex[:8]}"
            if mid in seen_ids:
                continue
            seen_ids.add(mid)
            meta = dict(msg.response_metadata or {})
            meta.setdefault("agent_profile", model_name)
            meta.setdefault("model_name", model_id)
            normalized = msg.model_copy(update={"id": mid, "response_metadata": meta})
            ai_msgs.append(normalized)
            self.rt.record_extra_call(normalized)

        run_usage = summarize(ai_msgs)
        try:
            self.rt.usage.record(parent_thread_id, ai_msgs, profile=model_name, model_id=model_id)
        except Exception:
            logger.exception("记录子智能体用量失败")

        try:
            self.rt.transcript.sync(
                sub_thread_id, all_msgs,
                profile=model_name, model_id=model_id,
                backfill_before=start_count, user_time=started_iso,
            )
        except Exception:
            logger.exception("写入子智能体对话记录失败")

        try:
            self.rt.store.save_subagent_run(
                parent_thread_id, agent_id,
                agent_name=spec.name, description=description, model=model_name,
                status=status,
                steps=base_steps + step,
                input_tokens=base_input + run_usage.input,
                output_tokens=base_output + run_usage.output,
                elapsed_ms=base_elapsed_ms + elapsed_ms,
            )
        except Exception:
            logger.exception("保存子智能体运行记录失败")

        final_activity = {
            "completed": "已完成",
            "max_steps": f"已达步数上限（{spec.max_steps}）",
            "interrupted": "已中断",
            "error": error_text or "执行失败",
        }.get(status, status)
        self._emit_progress(
            call_id, agent_id, spec.name, description, step, final_activity,
            parent_thread_id=parent_thread_id,
            done=True, error=status in {"error", "interrupted"},
            input_tokens=run_usage.input, output_tokens=run_usage.output, elapsed_ms=elapsed_ms,
        )


_RUN_STATUSES = {"running": "运行中", "completed": "已完成", "max_steps": "已达步数上限",
                 "interrupted": "已中断", "error": "执行失败"}


def _brief(text: str, limit: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[:limit] + "…"


def subagent_result_text(message: ToolMessage, progress: SubagentProgress) -> Text:
    """子任务完成回执：本次调用的状态、步数、用量与结论预览。"""
    failed = message.status == "error" or progress.error
    style = "red" if failed else ("yellow" if progress.activity.startswith("已达") else "green")
    text = Text(f"  └ {'✗' if failed else '✓'} [{progress.agent} #{progress.agent_id}] "
                f"{progress.description} · {progress.activity} · {progress.step} 步 · "
                f"↑ {fmt_tokens(progress.input_tokens)} ↓ {fmt_tokens(progress.output_tokens)} · "
                f"{progress.elapsed_ms / 1000:.1f}s", style=style)
    body = message_text(message).strip()
    if body.startswith("[subagent:"):
        body = body.partition("\n\n")[2]
    for line in [line for line in body.splitlines() if line.strip()][:3]:
        text.append("\n    " + _brief(line), style="dim" if not failed else "red")
    return text


def _resolve_subagent_run(runs: Sequence[Any], query: str) -> tuple[Any | None, str]:
    """按序号、完整 ID（可带 #）或唯一前缀查找当前会话的子智能体运行记录。"""
    key = query.strip().removeprefix("#")
    if not key:
        return None, ""
    if key.isdigit():
        idx = int(key)
        if 1 <= idx <= len(runs):
            return runs[idx - 1], ""
    exact = [r for r in runs if r.agent_id == key]
    if exact:
        return exact[0], ""
    matched = [r for r in runs if r.agent_id.startswith(key)]
    if len(matched) == 1:
        return matched[0], ""
    if len(matched) > 1:
        ids = ", ".join(r.agent_id for r in matched[:5])
        return None, f"前缀 {key} 匹配到多个子智能体（{ids}），请多输入几位 ID。"
    return None, f"当前会话中找不到子智能体 {key}，用 /agents 查看运行记录。"


def render_agents(runtime: AgentRuntime, agent_id: str = "") -> Group | Text:
    """组装 /agents 角色目录、加载警告和当前父会话的运行记录或历史摘要。"""
    runner = runtime.subagents
    runs = runtime.store.list_subagent_runs(runtime.thread_id)
    active = runner.active_snapshot(runtime.thread_id)
    tokens = agent_id.strip().split()
    if tokens:
        query = tokens[0]
        show_all = len(tokens) > 1 and tokens[1].lower() in ("all", "全部")
        run, err = _resolve_subagent_run(runs, query)
        if run is None:
            return Text(err, style="yellow")
        live = active.get(run.agent_id)
        steps = run.steps + live["step"] if live else run.steps
        elapsed_s = (
            (run.elapsed_ms / 1000) + max(0.0, time.monotonic() - live["started_at"])
            if live else run.elapsed_ms / 1000
        )
        status_label = _RUN_STATUSES.get(run.status, run.status)
        if live and live.get("activity"):
            status_label = f"{status_label} · {live['activity']}"
        parts: list[Any] = [
            Text(f"{run.agent_name} #{run.agent_id} · {run.description}", style="bold cyan"),
            Text(f"{status_label} · 模型 {run.model} · {steps} 步 · "
                 f"↑ {fmt_tokens(run.input_tokens)} ↓ {fmt_tokens(run.output_tokens)} · {elapsed_s:.1f}s"),
            Text(f"创建：{run.created_at} · 更新：{run.updated_at}", style="dim"),
        ]
        path = runtime.transcript.path(f"sub:{runtime.thread_id}:{run.agent_id}")
        label = "JSONL（明文记录已关闭）：" if not runtime.transcript.enabled else "JSONL："
        parts.append(Text(f"{label}{path.as_posix()}", style="dim", overflow="fold"))
        snapshot = runtime.store.checkpointer.get_tuple({"configurable": {
            "thread_id": f"sub:{runtime.thread_id}:{run.agent_id}", "checkpoint_ns": "",
        }})
        messages = snapshot.checkpoint.get("channel_values", {}).get("messages", []) if snapshot else []
        limit = len(messages) if show_all else 20
        shown = messages[-limit:] if limit else []
        parts.append(Text("最近对话摘要" if not show_all else "完整对话记录", style="bold"))
        if not show_all and len(messages) > limit:
            parts.append(Text(
                f"  ……（共 {len(messages)} 条消息，仅显示最近 {limit} 条；用 /agents {run.agent_id} all 查看全部）",
                style="dim",
            ))
        for message in shown:
            if isinstance(message, HumanMessage):
                text = message_text(message).strip()
                if text:
                    parts.append(Text(f"  任务：{_brief(text, 240)}"))
            elif isinstance(message, AIMessage):
                text = message_text(message).strip()
                if text:
                    parts.append(Text(f"  回复：{_brief(text, 240)}"))
                if message.tool_calls:
                    parts.append(Text(f"  调用：{_format_tool_activity(message.tool_calls)}", style="cyan"))
            elif isinstance(message, ToolMessage):
                text = message_text(message).strip()
                if text:
                    tname = f"({message.name})" if message.name else ""
                    style = "red" if message.status == "error" else "dim"
                    parts.append(Text(f"  工具{tname}：{_brief(text, 240)}", style=style))
            else:
                text = message_text(message).strip()
                if text:
                    parts.append(Text(f"  {message.type}：{_brief(text, 240)}"))
        if not messages:
            parts.append(Text("暂无对话记录", style="dim"))
        return Group(*parts)

    roles = Table(title="可用子智能体角色", title_justify="left")
    for column in ("角色", "来源", "权限", "模型", "推理", "步数上限", "说明"):
        roles.add_column(column)
    sources = {"builtin": "内置", "user": "用户", "project": "项目"}
    for spec in runner.specs.values():
        model_name, _, reasoning = runner.resolve_model(spec, warn=False)
        configured = spec.model if spec.model != "inherit" else runtime.settings.agent.subagents.models.get(spec.name)
        model = f"继承 → {model_name}" if not configured or configured == "inherit" else model_name
        if configured and configured not in ("inherit", model_name):
            model = f"{configured} → {model_name}（回退）"
        roles.add_row(Text(spec.name), sources[spec.source], "只读" if runner.is_read_only(spec.name) else "可写",
                      Text(model), reasoning, str(spec.max_steps), Text(spec.description))
    parts = [roles]
    if runner.warnings:
        parts.append(Text("角色加载警告", style="bold yellow"))
        parts.extend(Text(warning, style="yellow") for warning in runner.warnings)
    if runs:
        table = Table(title="当前会话子智能体运行记录", title_justify="left")
        for column in ("#", "ID", "角色", "任务", "状态", "模型", "步数", "Token ↑ / ↓", "耗时"):
            table.add_column(column)
        for index, run in enumerate(runs, 1):
            live = active.get(run.agent_id)
            status_text = _RUN_STATUSES.get(run.status, run.status) or ""
            if live and live.get("activity"):
                status_text = f"运行中 · {_brief(live['activity'], 32)}"
            steps = run.steps + live["step"] if live else run.steps
            elapsed_s = (
                (run.elapsed_ms / 1000) + max(0.0, time.monotonic() - live["started_at"])
                if live else run.elapsed_ms / 1000
            )
            table.add_row(str(index), run.agent_id, Text(run.agent_name), Text(run.description),
                          Text(status_text), Text(run.model), str(steps),
                          f"{fmt_tokens(run.input_tokens)} / {fmt_tokens(run.output_tokens)}",
                          f"{elapsed_s:.1f}s")
        parts.extend([table, Text("用 /agents <ID|前缀|序号> [all] 查看对话摘要和 JSONL 路径。", style="dim")])
    else:
        parts.append(Text("当前会话暂无子智能体运行记录", style="dim"))
    return Group(*parts)


def build_subagent_tool(runner: SubagentRunner) -> BaseTool:
    """构建主智能体可见的 subagent 工具；角色清单静态拼入工具描述以保持缓存稳定。"""

    @tool
    def subagent(
        agent: Annotated[str, Field(description="子智能体角色名称（见可用角色列表，如 explore、plan、general）")],
        prompt: Annotated[
            str, Field(description="交给子智能体的完整任务说明、背景上下文与期望输出格式；子智能体看不到主会话历史"),
        ],
        description: Annotated[str, Field(description="3–10 个字的任务简述，用于终端进度展示与记录标题")],
        resume: Annotated[
            str | None, Field(description="可选，之前某次 subagent 返回的 agent_id，用于在原有上下文上继续追问"),
        ] = None,
    ) -> str | ToolResult:
        """派发独立子任务给指定角色的子智能体在隔离上下文中执行，主对话只接收最终结论。"""
        return runner.run(agent=agent, prompt=prompt, description=description, resume=resume)

    role_lines = [
        f"- {spec.name}（{'只读' if runner.is_read_only(spec.name) else '可写'}）：{spec.description}"
        for spec in runner.specs.values()
    ]
    subagent.description = (
        "派发独立子任务给指定角色的子智能体在隔离上下文中执行，主对话只接收最终结论。\n"
        "【重要：并行派发】当有多个互不依赖的只读子任务（如同时阅读或调研多个文件、目录或模块）时，"
        "必须在同一次回复中一次性发出全部 subagent 工具调用，Mimir 会多线程并发执行；"
        "不要一次只发一个、等返回后再发下一个。可写子智能体按顺序串行执行并遵循人工审批。\n"
        "子智能体看不到主会话历史，请把所需背景、目标和输出要求写全在 prompt 中；"
        "如需在同一子上下文继续追问，传入上次返回的 agent_id 到 resume。\n\n"
        "可用角色：\n" + "\n".join(role_lines)
    )
    set_meta(subagent, read_only=False, approval_default=False, read_only_when=runner.is_call_read_only)
    return subagent
