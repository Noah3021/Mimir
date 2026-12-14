"""评测执行引擎：为每个任务构造完全隔离的临时工作区与 MIMIR_HOME，驱动真实 AgentRuntime + TurnRunner。"""
from __future__ import annotations

import os
import sys
import tempfile
import time
from collections.abc import Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import patch

from langchain_core.messages import AIMessage

from mimir.agent import AgentRuntime
from mimir.config import (
    AgentConfig,
    CLIConfig,
    ConfigError,
    LoggingConfig,
    McpConfig,
    MemoryConfig,
    ModelConfig,
    Settings,
    SkillsConfig,
    SnapshotsConfig,
    ToolsConfig,
    load_settings,
)
from mimir.turn import Event, TextDelta, ToolCall, ToolResult, TurnRunner
from mimir.usage import Usage

from .fixtures import hash_workspace_files, select_tasks
from .models import CheckResult, EvalMode, EvalReport, EvalTask, EvalTaskResult, EvalTrace


@contextmanager
def _isolated_mimir_home(home: Path):
    """临时切换 MIMIR_HOME，防止本机 ~/.mimir 配置污染评测或被评测写入。"""
    prev = os.environ.get("MIMIR_HOME")
    os.environ["MIMIR_HOME"] = str(home)
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("MIMIR_HOME", None)
        else:
            os.environ["MIMIR_HOME"] = prev


def _prepare_windows_acl(path: Path) -> None:
    if sys.platform != "win32":
        return
    try:
        from mimir.sandbox.windows import grant_current_user_directory_access

        grant_current_user_directory_access(path)
    except OSError:
        pass


def _build_task_settings(
    *,
    base_settings: Settings | None,
    workspace: Path,
    home: Path,
    task: EvalTask,
    offline: bool,
) -> tuple[Settings, str, str]:
    """基于隔离目录构造单任务的 Settings，返回 (settings, profile_name, model_id)。"""
    data_dir = home / "data"
    memory = MemoryConfig(
        db_path=data_dir / "sessions.db",
        transcripts_dir=data_dir / "transcripts",
        transcripts_enabled=True,
        snapshots=SnapshotsConfig(
            enabled=True,
            dir=data_dir / "snapshots",
            max_turns_per_session=20,
        ),
    )
    tools = ToolsConfig(
        workspace=workspace,
        max_output_chars=8000,
        shell_enabled=True,
        shell_timeout=task.shell_timeout,
        shell_output_dir=data_dir / "tool_outputs",
        require_approval=["run_shell", "write_file", "edit_file", "multi_edit"],
    )
    if offline:
        profile = "offline"
        model_id = "eval-scripted"
        models = {
            profile: ModelConfig(
                name=profile,
                provider="openai",
                model=model_id,
                api_key="eval-offline-dummy-key",
                base_url="http://127.0.0.1:1/v1",
                context_window=64000,
                reasoning="off",
            )
        }
        providers = {}
        agent_cfg = AgentConfig(
            name="Mimir",
            system_prompt="你是 Mimir 编程智能体（评测模式）。工作目录：{workspace}，可用工具：{tools}。",
            default_model=profile,
            recursion_limit=task.recursion_limit,
            stream_retries=0,
            loop_detect_threshold=3,
        )
    else:
        assert base_settings is not None
        profile = base_settings.agent.default_model
        mc = base_settings.models[profile]
        model_id = mc.model
        models = dict(base_settings.models)
        providers = dict(base_settings.providers)
        agent_cfg = replace(
            base_settings.agent,
            default_model=profile,
            recursion_limit=task.recursion_limit,
        )

    settings = Settings(
        agent=agent_cfg,
        providers=providers,
        models=models,
        tools=tools,
        memory=memory,
        cli=CLIConfig(stream=False, show_reasoning=False, history_file=None),
        logging=LoggingConfig(level="WARNING", file=None),
        skills=SkillsConfig(enabled=False),
        mcp=McpConfig(enabled=False),
        config_path=base_settings.config_path if base_settings is not None else home / "config.yaml",
    )
    return settings, profile, model_id


def run_task(
    task: EvalTask,
    *,
    offline: bool = True,
    base_settings: Settings | None = None,
    profile: str | None = None,
) -> EvalTaskResult:
    """在完全隔离的临时目录中运行单个评测任务并判分。"""
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix=f"mimir-eval-{task.task_id}-") as tmp:
        root = Path(tmp)
        _prepare_windows_acl(root)
        workspace = root / "workspace"
        home = root / "mimir_home"
        workspace.mkdir(parents=True, exist_ok=True)
        home.mkdir(parents=True, exist_ok=True)
        _prepare_windows_acl(workspace)
        _prepare_windows_acl(home)

        task.setup_workspace(workspace)
        initial_hashes = hash_workspace_files(workspace)

        effective_base = base_settings
        if not offline:
            if effective_base is None:
                raise ConfigError("在线评测需要提供已加载的 Settings")
            if profile is not None:
                if profile not in effective_base.models:
                    available = ", ".join(effective_base.models)
                    raise ConfigError(f"未知模型配置：{profile}（可选：{available}）")
                effective_base = replace(
                    effective_base,
                    agent=replace(effective_base.agent, default_model=profile),
                )

        settings, resolved_profile, _model_id = _build_task_settings(
            base_settings=effective_base,
            workspace=workspace,
            home=home,
            task=task,
            offline=offline,
        )

        trace = EvalTrace(
            task_id=task.task_id,
            workspace=workspace,
            initial_hashes=initial_hashes,
        )
        text_chunks: list[str] = []

        def emit(event: Event) -> None:
            if isinstance(event, TextDelta):
                text_chunks.append(event.text)
            elif isinstance(event, ToolCall):
                trace.tool_calls.append(dict(event.call))
            elif isinstance(event, ToolResult):
                msg = event.message
                trace.tool_results.append({
                    "name": msg.name or "",
                    "status": getattr(msg, "status", "success"),
                    "tool_call_id": msg.tool_call_id,
                    "content": str(msg.content or ""),
                })

        def ask_approval(payload: dict[str, Any]) -> tuple[dict[str, Any], bool]:
            trace.approval_requests.append(dict(payload))
            if payload.get("unsandboxed"):
                return {"approved": False, "feedback": "评测默认拒绝沙箱外执行"}, False
            return {"approved": task.approve_all}, False

        def ask_plan(payload: dict[str, Any]) -> dict[str, Any]:
            trace.submitted_plans.append(dict(payload))
            return dict(task.plan_decision)

        def ask_loop(payload: dict[str, Any]) -> dict[str, Any]:
            trace.loop_interrupts.append(dict(payload))
            return {"action": "stop"}

        rt: AgentRuntime | None = None
        checks: list[CheckResult] = []
        try:
            with _isolated_mimir_home(home):
                if offline:
                    fake_llm = task.build_offline_model(workspace)
                    patcher: Any = patch("mimir.agent.create_llm", return_value=fake_llm)
                else:
                    patcher = _noop_ctx()

                with patcher:
                    rt = AgentRuntime(
                        settings,
                        model_name=resolved_profile,
                        approval_enabled=(task.initial_mode != "auto"),
                    )
                    rt.set_mode(task.initial_mode)
                    runner = TurnRunner(
                        rt,
                        emit=emit,
                        ask=ask_approval,
                        ask_plan=ask_plan,
                        ask_loop=ask_loop,
                        streaming=False,
                    )
                    end = runner.run(task.prompt)
                    trace.elapsed_s = end.elapsed
                    trace.interrupted = end.interrupted
                    trace.usage = end.usage or Usage()
                    trace.final_text = "".join(text_chunks).strip()
                    trace.final_todos = [dict(item) for item in rt.todos()]
                    latest = rt.latest_file_turn()
                    trace.latest_file_turn_count = latest.file_count if latest is not None else 0
                    ai_steps = sum(1 for m in rt.messages() if isinstance(m, AIMessage))
                    trace.steps = max(ai_steps, trace.usage.calls)
                    if end.error is not None:
                        trace.error = f"{type(end.error).__name__}: {end.error}"
                    checks = task.grade(trace, rt)
        except Exception as exc:
            trace.error = f"{type(exc).__name__}: {exc}"
            trace.elapsed_s = time.perf_counter() - started
        finally:
            if rt is not None:
                rt.close()

        passed = trace.error is None and bool(checks) and all(c.passed for c in checks)
        usage = trace.usage
        return EvalTaskResult(
            task_id=task.task_id,
            title=task.title,
            category=task.category,
            passed=passed,
            checks=tuple(checks),
            steps=trace.steps,
            tool_calls=len(trace.tool_calls),
            tool_errors=len(trace.error_tool_results),
            elapsed_s=trace.elapsed_s or (time.perf_counter() - started),
            input_tokens=usage.input,
            output_tokens=usage.output,
            reasoning_tokens=usage.reasoning,
            cache_read_tokens=usage.cache_read,
            cache_write_tokens=usage.cache_write,
            cache_hit_rate=usage.cache_rate,
            error=trace.error,
        )


@contextmanager
def _noop_ctx():
    yield


def run_suite(
    *,
    offline: bool = True,
    model_profile: str | None = None,
    config_path: Path | None = None,
    task_ids: Sequence[str] | None = None,
    tasks: Sequence[EvalTask] | None = None,
) -> EvalReport:
    """运行整套（或指定子集）评测任务并返回汇总报告。"""
    selected = list(tasks) if tasks is not None else select_tasks(task_ids)
    base_settings: Settings | None = None
    profile_name = "offline"
    model_id = "eval-scripted"
    mode: EvalMode = "offline" if offline else "online"

    if not offline:
        base_settings = load_settings(config_path)
        profile_name = model_profile or base_settings.agent.default_model
        if profile_name not in base_settings.models:
            available = ", ".join(base_settings.models)
            raise ConfigError(f"未知模型配置：{profile_name}（可选：{available}）")
        model_id = base_settings.models[profile_name].model

    results = tuple(
        run_task(task, offline=offline, base_settings=base_settings, profile=profile_name if not offline else None)
        for task in selected
    )
    return EvalReport(
        mode=mode,
        profile=profile_name,
        model_id=model_id,
        created_at=datetime.now().isoformat(timespec="seconds"),
        results=results,
    )
