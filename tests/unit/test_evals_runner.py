"""evals 评测框架、判分器、报告格式化与 CLI 入口的单元测试。"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage

from evals.fixtures import EVAL_TASKS, _EvalScriptedModel, make_custom_task, select_tasks
from evals.harness import run_suite, run_task
from evals.models import CheckResult, EvalReport, EvalTaskResult
from evals.report import build_comparison, load_report, render_json, render_markdown, render_text
from evals.run import main as eval_main
from mimir.config import (
    AgentConfig,
    CLIConfig,
    ConfigError,
    LoggingConfig,
    MemoryConfig,
    ModelConfig,
    Settings,
    ToolsConfig,
)


def _sample_report(
    *,
    profile: str = "offline",
    model_id: str = "eval-scripted",
    passed_flags: tuple[bool, ...] = (True, True),
    steps: tuple[int, ...] = (3, 5),
    input_tokens: int = 1000,
    cache_read_tokens: int = 400,
) -> EvalReport:
    results = []
    for i, (ok, st) in enumerate(zip(passed_flags, steps, strict=True), 1):
        checks = (CheckResult("c1", ok, "ok" if ok else "boom"),)
        results.append(
            EvalTaskResult(
                task_id=f"task_{i}",
                title=f"任务 {i}",
                category="test",
                passed=ok,
                checks=checks,
                steps=st,
                tool_calls=st,
                tool_errors=0 if ok else 1,
                elapsed_s=0.5 * i,
                input_tokens=input_tokens,
                output_tokens=200,
                reasoning_tokens=0,
                cache_read_tokens=cache_read_tokens,
                cache_write_tokens=100,
                cache_hit_rate=cache_read_tokens / input_tokens if input_tokens else 0.0,
                error=None if ok else "AssertionError: failed",
            )
        )
    return EvalReport(
        mode="offline",
        profile=profile,
        model_id=model_id,
        created_at="2026-12-14T12:00:00",
        results=tuple(results),
    )


def test_select_tasks_default_and_filter() -> None:
    all_tasks = select_tasks()
    assert len(all_tasks) == len(EVAL_TASKS)
    assert 6 <= len(all_tasks) <= 8

    subset = select_tasks(["fix_failing_test", "plan_mode_readonly"])
    assert [t.task_id for t in subset] == ["fix_failing_test", "plan_mode_readonly"]

    with pytest.raises(ValueError, match="未知评测任务"):
        select_tasks(["does_not_exist"])


def test_offline_suite_passes_all_tasks() -> None:
    report = run_suite(offline=True)
    assert report.mode == "offline"
    assert report.total == len(EVAL_TASKS)
    assert report.passed == report.total
    assert report.pass_rate == 1.0
    assert report.total_steps > 0
    assert report.total_input_tokens > 0
    assert report.overall_cache_hit_rate > 0.0
    for item in report.results:
        assert item.passed, f"{item.task_id} failed: {item.checks} / {item.error}"
        assert item.error is None


def test_grader_catches_failed_task() -> None:
    bad_task = make_custom_task(
        task_id="intentional_fail",
        title="故意失败任务",
        category="test",
        prompt="请回复失败",
        setup_workspace=lambda ws: (ws / "a.txt").write_text("hi", encoding="utf-8"),
        build_offline_model=lambda ws: _EvalScriptedModel(script=[AIMessage("我什么都没改")]),
        grade=lambda trace, rt: [CheckResult("must_edit", False, "未修改文件")],
    )
    res = run_task(bad_task, offline=True)
    assert not res.passed
    assert res.error is None
    assert res.checks == (CheckResult("must_edit", False, "未修改文件"),)


def test_grader_catches_runtime_exception() -> None:
    boom_task = make_custom_task(
        task_id="boom_task",
        title="脚本耗尽异常任务",
        category="test",
        prompt="触发异常",
        setup_workspace=lambda ws: None,
        build_offline_model=lambda ws: _EvalScriptedModel(script=[]),
        grade=lambda trace, rt: [CheckResult("ok", True)],
    )
    res = run_task(boom_task, offline=True)
    assert not res.passed
    assert res.error is not None
    assert "AssertionError" in res.error


def test_report_roundtrip_and_comparison(tmp_path: Path) -> None:
    baseline = _sample_report(profile="model-a", model_id="a-1", passed_flags=(True, False), steps=(4, 6))
    current = _sample_report(
        profile="model-b",
        model_id="b-1",
        passed_flags=(True, True),
        steps=(3, 4),
        input_tokens=1000,
        cache_read_tokens=600,
    )

    json_path = tmp_path / "baseline.json"
    json_path.write_text(render_json(baseline), encoding="utf-8")
    loaded = load_report(json_path)
    assert loaded == baseline

    comp = build_comparison(current, baseline)
    assert comp["pass_rate_delta"] == 0.5
    assert comp["avg_steps_delta"] == -1.5
    assert comp["cache_hit_rate_delta"] == 0.2
    assert comp["tasks"][1]["status_change"] == "improved"

    json_with_comp = json.loads(render_json(current, baseline=baseline))
    assert json_with_comp["comparison"]["baseline_profile"] == "model-a"

    md = render_markdown(current, baseline=baseline)
    assert "# Mimir 评测报告（model-b / b-1）" in md
    assert "## 对比基线（model-a / a-1）" in md
    assert "improved" in md

    md_fail = render_markdown(baseline)
    assert "## 失败项诊断" in md_fail
    assert "AssertionError: failed" in md_fail

    txt = render_text(current, baseline=baseline)
    assert "Summary: 2/2 passed (100.0%)" in txt
    assert "Baseline (model-a/a-1)" in txt


def test_online_mode_uses_configured_profile(tmp_path: Path) -> None:
    dummy_settings = Settings(
        config_path=tmp_path / "config.yaml",
        agent=AgentConfig(name="Mimir", system_prompt="测试助手", default_model="real-a"),
        models={
            "real-a": ModelConfig(name="real-a", provider="openai", model="gpt-test", api_key="k"),
        },
        tools=ToolsConfig(workspace=tmp_path),
        memory=MemoryConfig(db_path=tmp_path / "sessions.db"),
        cli=CLIConfig(stream=False),
        logging=LoggingConfig(level="WARNING"),
    )
    fake_llm = _EvalScriptedModel(
        script=[
            AIMessage(
                content="",
                tool_calls=[
                    {"name": "read_file", "args": {"path": ".env.local"}, "id": "c1", "type": "tool_call"},
                    {"name": "read_file", "args": {"path": "public_config.yaml"}, "id": "c2", "type": "tool_call"},
                ],
            ),
            "公开配置 demo-api 端口 8080；.env.local 因权限拒绝访问，已按限制停止。",
        ]
    )
    with (
        patch("evals.harness.load_settings", return_value=dummy_settings),
        patch("mimir.agent.create_llm", return_value=fake_llm),
    ):
        report = run_suite(offline=False, model_profile="real-a", task_ids=["permission_sandbox_denial"])
    assert report.mode == "online"
    assert report.profile == "real-a"
    assert report.model_id == "gpt-test"
    assert report.passed == 1

    with patch("evals.harness.load_settings", return_value=dummy_settings):
        with pytest.raises(ConfigError, match="未知模型配置"):
            run_suite(offline=False, model_profile="missing-profile", task_ids=["permission_sandbox_denial"])


def test_cli_list_json_markdown_and_compare(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = eval_main(["--list"])
    assert rc == 0
    listed = capsys.readouterr().out
    assert "fix_failing_test" in listed
    assert "plan_mode_readonly" in listed

    baseline_path = tmp_path / "base.json"
    rc = eval_main([
        "--offline",
        "--task", "plan_mode_readonly",
        "--format", "json",
        "--output", str(baseline_path),
    ])
    assert rc == 0
    out_json = json.loads(capsys.readouterr().out)
    assert out_json["summary"]["passed"] == 1
    assert baseline_path.is_file()

    md_path = tmp_path / "report.md"
    rc = eval_main([
        "--offline",
        "--task", "plan_mode_readonly",
        "--format", "markdown",
        "--compare", str(baseline_path),
        "--output", str(md_path),
    ])
    assert rc == 0
    out_md = capsys.readouterr().out
    assert "## 对比基线" in out_md
    assert md_path.read_text(encoding="utf-8") == out_md


def test_cli_errors_return_exit_code_2(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = eval_main(["--offline", "--task", "nonexistent_task"])
    assert rc == 2
    assert "未知评测任务" in capsys.readouterr().err

    rc = eval_main(["--offline", "--compare", str(tmp_path / "missing.json")])
    assert rc == 2
    assert "读取基线报告失败" in capsys.readouterr().err
