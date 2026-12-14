"""Mimir 任务级评测集的数据模型与类型定义。"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from langchain_core.language_models import BaseChatModel

from mimir.plan import ExecutionMode
from mimir.usage import Usage

if TYPE_CHECKING:
    from mimir.agent import AgentRuntime

EvalMode = Literal["offline", "online"]


@dataclass(frozen=True)
class CheckResult:
    """单项验收检查结果。"""

    name: str
    passed: bool
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "detail": self.detail}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CheckResult:
        return cls(
            name=str(data.get("name", "")),
            passed=bool(data.get("passed", False)),
            detail=str(data.get("detail", "")),
        )


@dataclass
class EvalTrace:
    """单次评测任务执行期间收集到的轨迹与终态快照。"""

    task_id: str
    workspace: Path
    final_text: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_results: list[dict[str, Any]] = field(default_factory=list)
    submitted_plans: list[dict[str, Any]] = field(default_factory=list)
    approval_requests: list[dict[str, Any]] = field(default_factory=list)
    loop_interrupts: list[dict[str, Any]] = field(default_factory=list)
    final_todos: list[dict[str, Any]] = field(default_factory=list)
    latest_file_turn_count: int = 0
    steps: int = 0
    usage: Usage = field(default_factory=Usage)
    elapsed_s: float = 0.0
    interrupted: bool = False
    error: str | None = None
    initial_hashes: dict[str, str] = field(default_factory=dict)

    @property
    def tool_names(self) -> list[str]:
        return [str(tc.get("name") or "") for tc in self.tool_calls]

    @property
    def error_tool_results(self) -> list[dict[str, Any]]:
        return [item for item in self.tool_results if item.get("status") == "error"]


@dataclass(frozen=True)
class EvalTask:
    """单个可复现的编码任务夹具。"""

    task_id: str
    title: str
    category: str
    prompt: str
    setup_workspace: Callable[[Path], None]
    grade: Callable[[EvalTrace, AgentRuntime], list[CheckResult]]
    build_offline_model: Callable[[Path], BaseChatModel]
    initial_mode: ExecutionMode = "auto"
    plan_decision: dict[str, Any] = field(default_factory=lambda: {"action": "exit"})
    approve_all: bool = True
    recursion_limit: int = 30
    shell_timeout: int = 30


@dataclass(frozen=True)
class EvalTaskResult:
    """单个任务的评测输出记录。"""

    task_id: str
    title: str
    category: str
    passed: bool
    checks: tuple[CheckResult, ...]
    steps: int
    tool_calls: int
    tool_errors: int
    elapsed_s: float
    input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    cache_hit_rate: float
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "title": self.title,
            "category": self.category,
            "passed": self.passed,
            "checks": [c.to_dict() for c in self.checks],
            "steps": self.steps,
            "tool_calls": self.tool_calls,
            "tool_errors": self.tool_errors,
            "elapsed_s": round(self.elapsed_s, 3),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "cache_hit_rate": round(self.cache_hit_rate, 4),
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalTaskResult:
        checks = tuple(CheckResult.from_dict(c) for c in data.get("checks", ()))
        return cls(
            task_id=str(data.get("task_id", "")),
            title=str(data.get("title", "")),
            category=str(data.get("category", "")),
            passed=bool(data.get("passed", False)),
            checks=checks,
            steps=int(data.get("steps", 0)),
            tool_calls=int(data.get("tool_calls", 0)),
            tool_errors=int(data.get("tool_errors", 0)),
            elapsed_s=float(data.get("elapsed_s", 0.0)),
            input_tokens=int(data.get("input_tokens", 0)),
            output_tokens=int(data.get("output_tokens", 0)),
            reasoning_tokens=int(data.get("reasoning_tokens", 0)),
            cache_read_tokens=int(data.get("cache_read_tokens", 0)),
            cache_write_tokens=int(data.get("cache_write_tokens", 0)),
            cache_hit_rate=float(data.get("cache_hit_rate", 0.0)),
            error=str(data["error"]) if data.get("error") is not None else None,
        )


@dataclass(frozen=True)
class EvalReport:
    """整轮评测汇总报告，可序列化为 JSON / Markdown 并支持跨运行对比。"""

    mode: EvalMode
    profile: str
    model_id: str
    created_at: str
    results: tuple[EvalTaskResult, ...]

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for item in self.results if item.passed)

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total else 0.0

    @property
    def total_steps(self) -> int:
        return sum(item.steps for item in self.results)

    @property
    def avg_steps(self) -> float:
        return self.total_steps / self.total if self.total else 0.0

    @property
    def total_elapsed_s(self) -> float:
        return sum(item.elapsed_s for item in self.results)

    @property
    def total_input_tokens(self) -> int:
        return sum(item.input_tokens for item in self.results)

    @property
    def total_output_tokens(self) -> int:
        return sum(item.output_tokens for item in self.results)

    @property
    def total_reasoning_tokens(self) -> int:
        return sum(item.reasoning_tokens for item in self.results)

    @property
    def total_cache_read_tokens(self) -> int:
        return sum(item.cache_read_tokens for item in self.results)

    @property
    def total_cache_write_tokens(self) -> int:
        return sum(item.cache_write_tokens for item in self.results)

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    @property
    def overall_cache_hit_rate(self) -> float:
        return self.total_cache_read_tokens / self.total_input_tokens if self.total_input_tokens else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "profile": self.profile,
            "model_id": self.model_id,
            "created_at": self.created_at,
            "summary": {
                "total": self.total,
                "passed": self.passed,
                "pass_rate": round(self.pass_rate, 4),
                "total_steps": self.total_steps,
                "avg_steps": round(self.avg_steps, 2),
                "total_elapsed_s": round(self.total_elapsed_s, 3),
                "total_input_tokens": self.total_input_tokens,
                "total_output_tokens": self.total_output_tokens,
                "total_reasoning_tokens": self.total_reasoning_tokens,
                "total_cache_read_tokens": self.total_cache_read_tokens,
                "total_cache_write_tokens": self.total_cache_write_tokens,
                "total_tokens": self.total_tokens,
                "overall_cache_hit_rate": round(self.overall_cache_hit_rate, 4),
            },
            "results": [item.to_dict() for item in self.results],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> EvalReport:
        mode_raw = str(data.get("mode", "offline"))
        mode: EvalMode = "online" if mode_raw == "online" else "offline"
        return cls(
            mode=mode,
            profile=str(data.get("profile", "")),
            model_id=str(data.get("model_id", "")),
            created_at=str(data.get("created_at", "")),
            results=tuple(EvalTaskResult.from_dict(r) for r in data.get("results", ())),
        )
