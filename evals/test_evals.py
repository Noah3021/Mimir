"""通过 `pytest evals/` 单独运行离线任务评测集。"""
from __future__ import annotations

import pytest

from evals.fixtures import EVAL_TASKS
from evals.harness import run_task
from evals.models import EvalTask


@pytest.mark.parametrize("task", EVAL_TASKS, ids=[t.task_id for t in EVAL_TASKS])
def test_eval_task_offline(task: EvalTask) -> None:
    result = run_task(task, offline=True)
    failed_details = [f"{c.name}: {c.detail}" for c in result.checks if not c.passed]
    assert result.error is None, f"任务 {task.task_id} 抛出异常：{result.error}"
    assert result.passed, f"任务 {task.task_id} 判分失败：{'; '.join(failed_details)}"
