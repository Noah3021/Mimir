"""Mimir 任务级评测集（离线框架验证 + 真实模型质量基线对比）。"""
from __future__ import annotations

from .fixtures import EVAL_TASKS, select_tasks
from .harness import run_suite, run_task
from .models import CheckResult, EvalMode, EvalReport, EvalTask, EvalTaskResult, EvalTrace
from .report import build_comparison, load_report, render_json, render_markdown, render_text

__all__ = [
    "CheckResult",
    "EVAL_TASKS",
    "EvalMode",
    "EvalReport",
    "EvalTask",
    "EvalTaskResult",
    "EvalTrace",
    "build_comparison",
    "load_report",
    "render_json",
    "render_markdown",
    "render_text",
    "run_suite",
    "run_task",
    "select_tasks",
]
