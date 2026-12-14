"""智能体运行时：组装 模型 + 工具 + 记忆 + 图，管理当前会话、推理强度与用量统计。"""
from __future__ import annotations

import atexit
import logging
import threading
from pathlib import Path
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, RemoveMessage, ToolMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES
from rich.console import Console

from .approval import ApprovalPolicy
from .commands import load_commands
from .config import ConfigError, ModelConfig, ProviderConfig, Settings, mimir_home, normalize_reasoning
from .graph import build_agent_graph, invalid_tool_call_message
from .llm import create_llm
from .mcp.config import TrustPromptFn
from .mcp.tools import ClientConnector, McpManager
from .memory import SessionStore
from .permissions import PermissionEngine, add_local_allow_rule
from .plan import MODE_CYCLE, ExecutionMode, build_plan_tools, normalize_mode
from .project_context import ProjectContext, collect_project_context, latest_update, read_project_file
from .prompts import render_system_prompt
from .skills import build_skill_tools, load_skills, render_skills_catalog
from .snapshots import (
    RestorePlan,
    RestoreResult,
    RewindOutcome,
    RewindScope,
    SnapshotError,
    SnapshotStore,
    TurnCheckpoint,
    TurnSnapshotRecorder,
)
from .subagents import SubagentRunner, build_subagent_tool, load_subagent_specs
from .tools import build_tools
from .tools.context import ToolContext
from .tools.shell import cleanup_expired_tool_outputs
from .tools.web import web_fetch_needs_approval
from .transcript import TranscriptWriter, now_iso
from .usage import Usage, UsageStore, summarize

logger = logging.getLogger(__name__)


class AgentRuntime:
    def __init__(
        self,
        settings: Settings,
        model_name: str | None = None,
        *,
        approval_enabled: bool = True,
        reasoning: str | None = None,
        mcp_interactive: bool = False,
        mcp_prompt_fn: TrustPromptFn | None = None,
        mcp_console: Console | None = None,
        mcp_connector: ClientConnector | None = None,
    ):
        self.settings = settings
        self.tool_ctx = ToolContext()
        try:
            cleanup_expired_tool_outputs(settings.tools.shell_output_dir)
        except Exception:
            logger.exception("清理过期工具输出文件失败")
        home = mimir_home()
        self.skills = load_skills(settings.tools.workspace, home, settings.skills)
        self.commands = load_commands(
            settings.tools.workspace, home, self.skills, enabled=settings.skills.enabled,
        )
        self._base_tools = build_tools(settings.tools, self.tool_ctx, extra_read_dirs=self.skills.read_dirs)
        if "load_skill" not in settings.tools.disabled:
            self._base_tools.extend(build_skill_tools(self.skills))
        if "submit_plan" not in settings.tools.disabled:
            self._base_tools.extend(build_plan_tools())
        self.mcp = McpManager(
            workspace=settings.tools.workspace,
            home=home,
            tool_ctx=self.tool_ctx,
            direct_tool_limit=settings.mcp.direct_tool_limit,
            max_output_chars=settings.tools.max_output_chars,
            output_dir=settings.tools.shell_output_dir,
            config_servers=settings.mcp.servers,
            config_path=settings.config_path,
            enabled=settings.mcp.enabled,
            connector=mcp_connector,
        )
        self.mcp.start(interactive=mcp_interactive, prompt_fn=mcp_prompt_fn, console=mcp_console)
        self._home = home
        self._base_require_approval = set(settings.tools.require_approval)
        shell_kind = self.tool_ctx.shell_spec.kind if self.tool_ctx.shell_spec is not None else "bash"
        self.permissions = PermissionEngine.from_workspace(
            settings.tools.workspace,
            mimir_home_dir=home,
            blocked_patterns=settings.tools.blocked_patterns,
            shell_kind=shell_kind,
        )
        self.tool_ctx.permission_engine = self.permissions
        if not approval_enabled:
            initial_mode: ExecutionMode = "auto"
        elif self.permissions.default_mode is not None:
            initial_mode = self.permissions.default_mode
        else:
            initial_mode = "default"
        self._mode: ExecutionMode = initial_mode
        arg_rules = {"web_fetch": web_fetch_needs_approval}
        arg_rules.update(self.mcp.build_approval_arg_rules(lambda: self.approval))
        self.approval = ApprovalPolicy(
            self._base_require_approval | self.mcp.direct_approval_required(),
            enabled=(initial_mode != "auto"),
            arg_rules=arg_rules,
            engine=self.permissions,
        )
        self.store = SessionStore(settings.memory.db_path)
        self.usage = UsageStore(self.store.conn, lock=self.store.lock)
        self.transcript = TranscriptWriter(
            settings.memory.transcripts_dir, settings.tools.workspace, enabled=settings.memory.transcripts_enabled
        )
        snap_cfg = settings.memory.snapshots
        self.snapshots = SnapshotStore(
            snap_cfg.dir,
            enabled=snap_cfg.enabled,
            max_turns_per_session=snap_cfg.max_turns_per_session,
            max_file_bytes=snap_cfg.max_file_bytes,
        )
        # 推理强度优先级：/think 设置（按模型）> 启动参数 --think > config.yaml
        self._reasoning_cli = normalize_reasoning(reasoning, "--think") if reasoning else None
        self._reasoning_override: dict[str, str] = {}
        self._turn_start = 0
        self._turn_started_at: str | None = None
        self._active_turn_index: int | None = None
        self._active_before_ckpt = ""
        self._active_recorder: TurnSnapshotRecorder | None = None
        self._pending_rewind_notice: dict[str, list[str]] | None = None
        self._extra_calls: list[AIMessage] = []  # 本轮不在消息历史里的模型调用（如上下文摘要、子智能体）
        self._extra_calls_lock = threading.Lock()
        # 系统提示词缓存：键为 (会话 ID, 模型名)。同一会话内保持逐字不变，以命中提示词缓存
        self._prompt_cache: tuple[tuple[str, str], str] | None = None
        # 项目上下文缓存：键为会话 ID。每个会话只收集一次（快照），会话内保持不变
        self._project_cache: tuple[str, ProjectContext] | None = None
        self._project_cache_lock = threading.Lock()
        self._todo_snapshot_pending = False
        self.thread_id = SessionStore.new_session_id()
        self.tool_ctx.session_id = self.thread_id
        self.tools = [*self._base_tools, *self.mcp.build_tools(disabled=settings.tools.disabled)]
        specs, subagent_warnings = load_subagent_specs(
            settings.tools.workspace, home,
            default_max_steps=settings.agent.subagents.max_steps,
        )
        self.subagents = SubagentRunner(self, specs, subagent_warnings)
        if "subagent" not in settings.tools.disabled:
            subagent_tool = build_subagent_tool(self.subagents)
            self._base_tools.append(subagent_tool)
            self.tools.append(subagent_tool)
        self.model_name = ""
        self.graph: Any = None
        try:
            self.switch_model(model_name or settings.agent.default_model)
        except Exception:
            self.mcp.close()
            self.store.close()
            raise
        if self.tool_ctx.background is not None:
            atexit.register(self._close_background)
        atexit.register(self._close_mcp)

    # ---------- 模型 / 推理 ----------
    @property
    def model_config(self) -> ModelConfig:
        return self.settings.models[self.model_name]

    def reasoning_for(self, name: str) -> str:
        return self._reasoning_override.get(name) or self._reasoning_cli or self.settings.models[name].reasoning

    @property
    def reasoning_level(self) -> str:
        return self.reasoning_for(self.model_name)

    def reload_models(
        self,
        providers: dict[str, ProviderConfig],
        models: dict[str, ModelConfig],
    ) -> None:
        """热更新运行时可用的提供商与模型列表，不影响当前会话上下文与状态。"""
        self.settings.providers = dict(providers)
        self.settings.models = dict(models)

    def create_subagent_llm(self, mc: ModelConfig, *, reasoning: str | None = None):
        """按当前运行时配置创建子智能体模型实例，供 SubagentRunner 调用。"""
        level = reasoning if reasoning is not None else self.reasoning_for(mc.name)
        return create_llm(mc, streaming=self.settings.cli.stream, reasoning=level)

    def switch_model(self, name: str, *, reasoning: str | None = None) -> None:
        mc = self.settings.models.get(name)
        if mc is None:
            raise ConfigError(f"未知模型：{name}（可选：{', '.join(self.settings.models)}）")
        has_old = name in self._reasoning_override
        old_reasoning = self._reasoning_override.get(name)
        if reasoning is not None:
            self._reasoning_override[name] = normalize_reasoning(reasoning, "推理强度")
        try:
            llm = create_llm(mc, streaming=self.settings.cli.stream, reasoning=self.reasoning_for(name))
            self.graph = build_agent_graph(
                llm=llm,
                tools=self.tools,
                system_prompt=lambda: self._system_prompt(mc),
                project_context=self.project_info,
                approval=self.approval,
                checkpointer=self.store.checkpointer,
                context=self.settings.agent.context,
                context_window=mc.context_window,
                profile=name,
                max_tool_output_chars=self.settings.tools.max_output_chars,
                max_stream_retries=self.settings.agent.stream_retries,
                on_usage=self.record_extra_call,  # 摘要请求不进入消息历史，单独记录用量
                cancel_event=self.tool_ctx.cancel_event,
                todo_nudge_calls=self.settings.agent.todo_nudge_calls,
                loop_detect_threshold=self.settings.agent.loop_detect_threshold,
            )
            self.model_name = name
        except Exception:
            if reasoning is not None:
                if has_old:
                    assert old_reasoning is not None
                    self._reasoning_override[name] = old_reasoning
                else:
                    self._reasoning_override.pop(name, None)
            raise
        logger.info("使用模型 %s (%s)，推理强度 %s", name, mc.model, self.reasoning_for(name))

    def set_reasoning(self, level: str) -> None:
        self.switch_model(self.model_name, reasoning=level)

    def refresh_mcp_tools(self) -> None:
        """在 /mcp reconnect 后刷新 MCP 工具绑定、审批集合与图（正常运行中途绝不调用以保护缓存）。"""
        self.tools = [*self._base_tools, *self.mcp.build_tools(disabled=self.settings.tools.disabled)]
        self.approval.required = set(self._base_require_approval) | self.mcp.direct_approval_required()
        self._prompt_cache = None
        with self._project_cache_lock:
            self._project_cache = None
        if self.model_name:
            self.switch_model(self.model_name)

    def _system_prompt(self, mc: ModelConfig) -> str:
        """每个会话（及模型）只渲染一次。

        图中每一步 LLM 调用都会取系统提示词；若每次重新渲染，任何变化都会让后续历史
        全部无法命中缓存。新建 / 恢复会话（thread_id 变化）或切换模型时才重新渲染。
        """
        key = (self.thread_id, mc.name)
        if self._prompt_cache and self._prompt_cache[0] == key:
            return self._prompt_cache[1]
        text = render_system_prompt(
            self.settings.agent.system_prompt,
            agent_name=self.settings.agent.name,
            workspace=self.settings.tools.workspace,
            model=f"{mc.name}（{mc.model}）",
            tools=[t.name for t in self.tools],
        )
        self._prompt_cache = (key, text)
        return text

    def project_info(self) -> ProjectContext:
        """当前会话的项目上下文快照（项目说明文件 + git 状态 + 技能目录）。新建 / 恢复会话时才重新收集，会话内不变。"""
        with self._project_cache_lock:
            if self._project_cache and self._project_cache[0] == self.thread_id:
                return self._project_cache[1]
            p = self.settings.agent.project
            skills_catalog = render_skills_catalog(list(self.skills.skills.values())) if self.skills.enabled else ""
            mcp_catalog = self.mcp.render_deferred_catalog() if self.mcp.enabled else ""
            ctx = collect_project_context(
                self.settings.tools.workspace,
                file=p.file,
                git=p.git_status,
                max_chars=p.max_chars,
                skills_catalog=skills_catalog,
                mcp_catalog=mcp_catalog,
            )
            self._project_cache = (self.thread_id, ctx)
            logger.info(
                "项目上下文：项目说明 %s，git 状态%s，技能目录%s，延迟 MCP 目录%s",
                ctx.project_file or "无",
                "已收集" if ctx.git else "无",
                "已收集" if ctx.skills_catalog else "无",
                "已收集" if ctx.mcp_catalog else "无",
            )
            return ctx

    def check_project_update(self) -> dict | None:
        """每轮开始时调用：项目说明文件与模型最近看到的版本不同时，返回要记在本轮用户消息上的更新记录。

        “最近看到的版本”是会话历史中最后一次更新记录；没有更新记录时是会话开始时的快照。
        文件被删除时返回 text 为空的记录。
        """
        p = self.settings.agent.project
        if not p.file:
            return None
        base = self.project_info()
        try:
            last = latest_update(self.messages())
        except Exception:
            logger.exception("读取会话历史失败")
            last = None
        if last is not None:
            known = (str(last.get("text") or ""), bool(last.get("truncated")))
        else:
            known = (base.project_text, base.project_truncated)
        _, text, truncated = read_project_file(self.settings.tools.workspace, p.file, p.max_chars)
        if (text, truncated) == known:
            return None
        logger.info(
            "项目说明 %s 在会话中途%s，本轮附带最新内容（%d 字）", p.file, "被修改" if text else "被删除", len(text)
        )
        return {"file": p.file, "text": text, "truncated": truncated}

    # ---------- 运行模式与权限 ----------
    @property
    def mode(self) -> ExecutionMode:
        """当前运行模式：default（需审批） / accept-edits（自动编辑） / plan（计划只读） / auto（免审批）。"""
        if self._mode == "plan":
            return "plan"
        if not self.approval.enabled:
            return "auto"
        return self._mode if self._mode in ("default", "accept-edits") else "default"

    def set_mode(self, mode: ExecutionMode, *, clear_session_allowed: bool = False) -> ExecutionMode:
        """切换四态运行模式并联动 approval.enabled，不重建图或工具绑定以保护提示词缓存。"""
        target = normalize_mode(mode)
        self._mode = target
        self.approval.enabled = target != "auto"
        if clear_session_allowed and target != "auto":
            self.approval.session_allowed.clear()
        return target

    def last_session_mode(self) -> ExecutionMode:
        """当前会话检查点中最近一次持久化的运行模式（空会话或旧检查点默认为 default）。"""
        try:
            values = self.state().values or {}
        except Exception:
            return "default"
        raw = values.get("execution_mode")
        return raw if raw in MODE_CYCLE else "default"

    def build_permission_engine(self) -> PermissionEngine:
        """重新从磁盘读取三层 settings.yaml 并构造新的不可变 PermissionEngine 快照。"""
        shell_kind = self.tool_ctx.shell_spec.kind if self.tool_ctx.shell_spec is not None else "bash"
        return PermissionEngine.from_workspace(
            self.settings.tools.workspace,
            mimir_home_dir=self._home,
            blocked_patterns=self.settings.tools.blocked_patterns,
            shell_kind=shell_kind,
        )

    def reload_permissions(self) -> PermissionEngine:
        """重新加载权限规则快照并同步到 approval 与 tool_ctx（仅在空闲或单轮结束后调用）。"""
        engine = self.build_permission_engine()
        self.permissions = engine
        self.tool_ctx.permission_engine = engine
        self.approval.set_engine(engine)
        return engine

    def add_project_allow_rule(self, rule: str, *, reload_now: bool = False) -> tuple[Path, bool]:
        """将一条 allow 规则写入项目 `.mimir/settings.local.yaml`；单轮内传 reload_now=False 以保证重放安全。"""
        target, added = add_local_allow_rule(self.settings.tools.workspace, rule)
        if reload_now:
            self.reload_permissions()
        return target, added

    # ---------- 会话 ----------
    def run_config(self) -> dict:
        return {
            "configurable": {"thread_id": self.thread_id, "execution_mode": self.mode},
            "recursion_limit": self.settings.agent.recursion_limit,
        }

    def state(self):
        return self.graph.get_state(self.run_config())

    def messages(self) -> list[BaseMessage]:
        values = self.state().values or {}
        return list(values.get("messages", []))

    def todos(self) -> list[dict]:
        """读取当前会话的任务清单，尚无清单的会话返回空列表。"""
        values = self.state().values or {}
        return list(values.get("todos", []))

    def take_todo_snapshot(self) -> list[dict] | None:
        """恢复后的第一条用户消息取一次当前清单。"""
        if not self._todo_snapshot_pending:
            return None
        todos = self.todos()
        self._todo_snapshot_pending = False
        return todos or None

    def pending_interrupts(self) -> list:
        st = self.state()
        ints = getattr(st, "interrupts", None)
        if ints is None:
            ints = [i for t in st.tasks for i in getattr(t, "interrupts", ())]
        return list(ints)

    def repair_dangling_tool_calls(
        self,
        *,
        answered_questions: dict[str, dict] | None = None,
        unanswered_question_id: str | None = None,
        cancelled_plan_id: str | None = None,
        reason: str | None = None,
    ) -> int:
        """补齐中断轮次里未完成的工具调用，保留已经收到的问题回答。"""
        msgs = self.messages()
        last = msgs[-1] if msgs else None
        valid_calls = list(last.tool_calls) if isinstance(last, AIMessage) and last.tool_calls else []
        invalid_calls = list(getattr(last, "invalid_tool_calls", None) or []) if isinstance(last, AIMessage) else []
        if not valid_calls and not invalid_calls:
            return 0
        from .tools.collaboration import AskUserArgs, question_answer, question_answer_json

        answered_questions = answered_questions or {}
        tool_msgs: list[ToolMessage] = []
        seen_ids: set[str] = set()
        for tc in valid_calls:
            call_id, name = tc["id"], tc["name"]
            seen_ids.add(str(call_id))
            if name == "ask_user" and call_id in answered_questions:
                args = AskUserArgs.model_validate(tc["args"])
                answer = question_answer(args, answered_questions[call_id])
                tool_msgs.append(ToolMessage(
                    question_answer_json(answer), tool_call_id=call_id, name=name,
                ))
            elif name == "ask_user" and call_id == unanswered_question_id:
                tool_msgs.append(ToolMessage(
                    question_answer_json({"selected": [], "text": "用户未回答"}),
                    tool_call_id=call_id, name=name, status="error",
                ))
            elif name == "submit_plan" and call_id == cancelled_plan_id:
                tool_msgs.append(ToolMessage(
                    "计划提交已被用户取消，当前仍处于计划模式。",
                    tool_call_id=call_id, name=name, status="error",
                ))
            else:
                tool_msgs.append(ToolMessage(
                    reason or "操作已被用户中断，未执行。", tool_call_id=call_id, name=name, status="error",
                ))
        for idx, ic in enumerate(invalid_calls):
            msg = invalid_tool_call_message(ic, index=idx)
            if msg.tool_call_id in seen_ids:
                continue
            seen_ids.add(msg.tool_call_id)
            tool_msgs.append(msg)
        self.graph.update_state(self.run_config(), {"messages": tool_msgs}, as_node="tools")
        return len(tool_msgs)

    def new_session(self) -> str:
        self._todo_snapshot_pending = False
        self._pending_rewind_notice = None
        self.thread_id = SessionStore.new_session_id()
        self.tool_ctx.session_id = self.thread_id
        self.tool_ctx.reset_session()
        self.subagents.clear_contexts()
        return self.thread_id

    def resume_session(self, thread_id: str) -> None:
        """切换到一个已存在的会话（/resume、--continue、--resume）。

        磁盘内容可能早已变化，所以和 new_session 一样清空 FileTracker 等会话绑定状态。
        """
        self.thread_id = thread_id
        self.tool_ctx.session_id = thread_id
        self.tool_ctx.reset_session()
        self.subagents.clear_contexts()
        self._todo_snapshot_pending = True
        self._pending_rewind_notice = None

    def record_turn(self, user_input: str) -> None:
        title = " ".join(user_input.split())[:40] or "(空)"
        self.store.touch(self.thread_id, title, self.model_name)

    # ---------- 每轮开始 / 结束 ----------
    def record_extra_call(self, message: AIMessage) -> None:
        """收集不进入主会话历史的模型调用，供摘要与子智能体共享。"""
        with self._extra_calls_lock:
            self._extra_calls.append(message)

    def current_checkpoint_id(self) -> str:
        """返回当前会话最新的 LangGraph checkpoint_id（空会话返回空串）。"""
        try:
            st = self.state()
            cfg = getattr(st, "config", None) or {}
            return str((cfg.get("configurable") or {}).get("checkpoint_id") or "")
        except Exception:
            logger.exception("读取当前检查点 ID 失败")
            return ""

    def begin_turn(self) -> None:
        """记录本轮开始时的消息数、时间与检查点，并挂载本轮文件快照记录器。"""
        self._turn_started_at = now_iso()
        with self._extra_calls_lock:
            self._extra_calls.clear()
        try:
            self._turn_start = len(self.messages())
        except Exception:
            logger.exception("读取会话状态失败")
            self._turn_start = 0
        self._active_before_ckpt = self.current_checkpoint_id()
        try:
            self._active_turn_index = self.store.next_turn_index(self.thread_id)
            self._active_recorder = self.snapshots.new_recorder(
                self.thread_id, self._active_turn_index, self.settings.tools.workspace,
            )
            self.tool_ctx.snapshot_recorder = self._active_recorder
        except Exception:
            logger.exception("初始化本轮快照记录器失败")
            self._active_turn_index = None
            self._active_recorder = None
            self.tool_ctx.snapshot_recorder = None

    def commit_turn_checkpoint(self, user_input: str) -> TurnCheckpoint | None:
        """落盘本轮检查点与文件快照索引，自动淘汰超出上限的最旧轮次快照目录。"""
        self.tool_ctx.snapshot_recorder = None
        recorder = self._active_recorder
        turn_index = self._active_turn_index
        before_ckpt = self._active_before_ckpt
        self._active_recorder = None
        self._active_turn_index = None
        self._active_before_ckpt = ""
        if recorder is None or turn_index is None:
            return None
        files = recorder.finalize()
        after_ckpt = self.current_checkpoint_id()
        try:
            msg_count = len(self.messages())
        except Exception:
            msg_count = self._turn_start
        if after_ckpt == before_ckpt and not files and msg_count <= self._turn_start:
            return None
        preview = " ".join(user_input.split())[:60] or "(空)"
        cp = self.store.save_turn_checkpoint(
            self.thread_id,
            turn_index,
            user_preview=preview,
            before_checkpoint_id=before_ckpt,
            after_checkpoint_id=after_ckpt,
            files=files,
            used_shell=recorder.used_shell,
        )
        if files:
            evicted = self.snapshots.compute_evicted_turns(self.store.list_file_turn_indices(self.thread_id))
            if evicted:
                self.snapshots.delete_turns(self.thread_id, evicted)
                self.store.clear_snapshot_files_for_turns(self.thread_id, evicted)
        return cp

    # ---------- 文件快照与 /undo、/rewind ----------
    def list_turns(self) -> list[TurnCheckpoint]:
        return self.store.list_turn_checkpoints(self.thread_id)

    def latest_file_turn(self) -> TurnCheckpoint | None:
        return self.store.latest_file_turn(self.thread_id)

    def _clear_all_file_trackers(self) -> None:
        self.tool_ctx.files.clear()
        self.subagents.clear_file_trackers()

    def _record_rewind_notice(self, result: RestoreResult) -> None:
        if not result.restored and not result.deleted:
            return
        prev = self._pending_rewind_notice or {"restored": [], "deleted": []}
        self._pending_rewind_notice = {
            "restored": list(dict.fromkeys([*prev["restored"], *result.restored])),
            "deleted": list(dict.fromkeys([*prev["deleted"], *result.deleted])),
        }

    def take_rewind_notice(self) -> dict[str, list[str]] | None:
        notice = self._pending_rewind_notice
        self._pending_rewind_notice = None
        return notice

    def _range_used_shell(self, from_turn: int, to_turn: int | None = None) -> bool:
        for cp in self.store.list_turn_checkpoints(self.thread_id):
            if cp.turn_index < from_turn:
                continue
            if to_turn is not None and cp.turn_index > to_turn:
                continue
            if cp.used_shell:
                return True
        return False

    def plan_file_restore(self, target_turn: int, *, to_turn: int | None = None) -> RestorePlan:
        records_by_turn = self.store.list_snapshot_files(self.thread_id, from_turn=target_turn, to_turn=to_turn)
        used_shell = self._range_used_shell(target_turn, to_turn)
        return self.snapshots.build_restore_plan(
            self.thread_id,
            self.settings.tools.workspace,
            records_by_turn,
            target_turn=target_turn,
            used_shell=used_shell,
        )

    def undo_last_file_turn(
        self,
        *,
        allow_conflicts: bool = False,
    ) -> tuple[TurnCheckpoint, RestorePlan, RestoreResult]:
        """撤销当前会话最近一轮有文件改动的轮次（仅回退文件，不丢对话）。"""
        latest = self.latest_file_turn()
        if latest is None:
            raise SnapshotError("当前会话没有可撤销的文件改动")
        plan = self.plan_file_restore(latest.turn_index)
        result = self.snapshots.apply_restore_plan(
            self.settings.tools.workspace, plan, allow_conflicts=allow_conflicts,
        )
        self._clear_all_file_trackers()
        self.snapshots.delete_turn(self.thread_id, latest.turn_index)
        self.store.clear_snapshot_files_for_turns(self.thread_id, [latest.turn_index])
        self._record_rewind_notice(result)
        return latest, plan, result

    def _reset_conversation_to_checkpoint(self, before_checkpoint_id: str) -> None:
        if not before_checkpoint_id:
            vals: dict = {}
        else:
            cfg = {"configurable": {"thread_id": self.thread_id, "checkpoint_id": before_checkpoint_id}}
            snap = self.graph.get_state(cfg)
            vals = dict(snap.values or {})
            if not vals:
                raise SnapshotError(f"找不到对应的历史检查点（{before_checkpoint_id}），无法回退对话")
        restored_msgs = list(vals.get("messages", []))
        raw_mode = vals.get("execution_mode")
        restored_mode: ExecutionMode = raw_mode if raw_mode in MODE_CYCLE else "default"
        update = {
            "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES), *restored_msgs],
            "summary": vals.get("summary") or "",
            "summary_cut": int(vals.get("summary_cut") or 0),
            "clear_before": int(vals.get("clear_before") or 0),
            "todos": list(vals.get("todos", [])),
            "todo_calls_since_update": int(vals.get("todo_calls_since_update") or 0),
            "todo_nudge_sent": bool(vals.get("todo_nudge_sent", False)),
            "execution_mode": restored_mode,
            "plan_auto_approve_edits": bool(vals.get("plan_auto_approve_edits", False)),
            "plan_exit_turn": bool(vals.get("plan_exit_turn", False)),
            "last_failed_tool_sig": vals.get("last_failed_tool_sig") or "",
            "consecutive_tool_failures": int(vals.get("consecutive_tool_failures") or 0),
            "last_failed_tool_error": vals.get("last_failed_tool_error") or "",
        }
        self.graph.update_state(self.run_config(), update, as_node="agent")
        self.set_mode(restored_mode)
        self.repair_dangling_tool_calls()

    def rewind(
        self,
        target_turn: int,
        *,
        scope: RewindScope = "both",
        allow_conflicts: bool = False,
    ) -> RewindOutcome:
        """按轮次回退对话与/或工作区文件到 target_turn 执行之前的状态。"""
        if scope not in ("both", "files", "conversation"):
            raise SnapshotError(f"未知的回退范围：{scope!r}")
        cp = self.store.get_turn_checkpoint(self.thread_id, target_turn)
        if cp is None:
            raise SnapshotError(f"找不到轮次 #{target_turn}")

        used_shell = self._range_used_shell(target_turn)
        file_result: RestoreResult | None = None

        if scope in ("both", "files"):
            plan = self.plan_file_restore(target_turn)
            if plan.has_changes:
                file_result = self.snapshots.apply_restore_plan(
                    self.settings.tools.workspace, plan, allow_conflicts=allow_conflicts,
                )
                self._clear_all_file_trackers()
            else:
                file_result = RestoreResult(used_shell=used_shell)

        if scope == "files":
            affected = [t for t, _ in self.store.list_snapshot_files(self.thread_id, from_turn=target_turn)]
            if affected:
                self.snapshots.delete_turns(self.thread_id, affected)
                self.store.clear_snapshot_files_for_turns(self.thread_id, affected)
            if file_result is not None:
                self._record_rewind_notice(file_result)
        else:
            self._reset_conversation_to_checkpoint(cp.before_checkpoint_id)
            self._pending_rewind_notice = None
            removed = self.store.delete_turns_from(self.thread_id, target_turn)
            if removed:
                self.snapshots.delete_turns(self.thread_id, removed)
            self.rewrite_transcript()

        return RewindOutcome(
            checkpoint=cp,
            scope=scope,
            file_result=file_result,
            used_shell=used_shell,
            restored_messages=len(self.messages()),
        )

    def rewrite_transcript(self) -> None:
        if not self.transcript.enabled:
            return
        try:
            self.transcript.rewrite(
                self.thread_id,
                self.messages(),
                profile=self.model_name,
                model_id=self.model_config.model,
            )
        except Exception:
            logger.exception("重写对话记录失败")

    def finish_turn(self) -> Usage:
        """把本轮新产生的模型调用用量写入数据库，并返回本轮用量。"""
        msgs = self.messages()[self._turn_start:]
        with self._extra_calls_lock:
            msgs.extend(self._extra_calls)
            self._extra_calls.clear()
        self.usage.record(self.thread_id, msgs, profile=self.model_name, model_id=self.model_config.model)
        return summarize(msgs)

    def context_info(self) -> tuple[str, int]:
        """当前会话的 (早期对话摘要, 已被摘要代替的消息数)。"""
        values = self.state().values or {}
        return values.get("summary") or "", int(values.get("summary_cut") or 0)

    def session_usage(self) -> Usage:
        return summarize(self.messages())

    # ---------- 明文对话记录 ----------
    def sync_transcript(self) -> None:
        if not self.transcript.enabled:
            return
        try:
            self.transcript.sync(
                self.thread_id,
                self.messages(),
                profile=self.model_name,
                model_id=self.model_config.model,
                backfill_before=self._turn_start,
                user_time=self._turn_started_at,
            )
        except Exception:  # 记录失败不影响对话
            logger.exception("写入对话记录失败")

    def _close_background(self) -> None:
        if self.tool_ctx.background is not None:
            self.tool_ctx.background.close()

    def _close_mcp(self) -> None:
        self.mcp.close()

    def close(self) -> None:
        atexit.unregister(self._close_background)
        atexit.unregister(self._close_mcp)
        try:
            self._close_mcp()
        finally:
            try:
                self._close_background()
            finally:
                self.store.close()
