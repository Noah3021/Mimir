"""评测报告格式化（JSON / Markdown / 终端摘要）与基线对比。"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mimir.usage import fmt_tokens

from .models import EvalReport


def load_report(path: Path) -> EvalReport:
    """从 JSON 文件读取历史评测报告（用于 `--compare` 对比）。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"无效的评测报告格式：{path}")
    return EvalReport.from_dict(data)


def build_comparison(current: EvalReport, baseline: EvalReport) -> dict[str, Any]:
    """计算当前报告相对于基线报告的指标变化与逐任务差异。"""
    base_by_id = {item.task_id: item for item in baseline.results}
    task_diffs: list[dict[str, Any]] = []
    for item in current.results:
        prev = base_by_id.get(item.task_id)
        if prev is None:
            status_change = "new"
            delta_steps = None
            delta_elapsed_s = None
        else:
            if prev.passed == item.passed:
                status_change = "unchanged"
            elif item.passed:
                status_change = "improved"
            else:
                status_change = "regressed"
            delta_steps = item.steps - prev.steps
            delta_elapsed_s = round(item.elapsed_s - prev.elapsed_s, 3)
        task_diffs.append({
            "task_id": item.task_id,
            "baseline_passed": prev.passed if prev is not None else None,
            "current_passed": item.passed,
            "status_change": status_change,
            "delta_steps": delta_steps,
            "delta_elapsed_s": delta_elapsed_s,
        })
    return {
        "baseline_profile": baseline.profile,
        "baseline_model_id": baseline.model_id,
        "baseline_created_at": baseline.created_at,
        "pass_rate_delta": round(current.pass_rate - baseline.pass_rate, 4),
        "avg_steps_delta": round(current.avg_steps - baseline.avg_steps, 2),
        "total_elapsed_s_delta": round(current.total_elapsed_s - baseline.total_elapsed_s, 3),
        "total_tokens_delta": current.total_tokens - baseline.total_tokens,
        "cache_hit_rate_delta": round(current.overall_cache_hit_rate - baseline.overall_cache_hit_rate, 4),
        "tasks": task_diffs,
    }


def render_json(report: EvalReport, *, baseline: EvalReport | None = None) -> str:
    payload = report.to_dict()
    if baseline is not None:
        payload["comparison"] = build_comparison(report, baseline)
    return json.dumps(payload, ensure_ascii=False, indent=2) + "\n"


def _fmt_delta_pct(delta: float) -> str:
    sign = "+" if delta > 0 else ""
    return f"{sign}{delta:.1%}"


def _fmt_delta_num(delta: float, suffix: str = "") -> str:
    sign = "+" if delta > 0 else ""
    return f"{sign}{delta:.2f}{suffix}" if isinstance(delta, float) else f"{sign}{delta}{suffix}"


def render_markdown(report: EvalReport, *, baseline: EvalReport | None = None) -> str:
    """渲染 Markdown 评测报告（可选附带与基线报告的指标对比表）。"""
    lines: list[str] = [
        f"# Mimir 评测报告（{report.profile} / {report.model_id}）",
        "",
        f"- 模式：`{report.mode}`",
        f"- 时间：`{report.created_at}`",
        f"- 通过率：**{report.passed}/{report.total} ({report.pass_rate:.1%})**",
        f"- 总步数 / 平均步数：{report.total_steps} / {report.avg_steps:.2f}",
        f"- 总耗时：{report.total_elapsed_s:.2f}s",
        (
            f"- Token 消耗：↑ {fmt_tokens(report.total_input_tokens)} / "
            f"↓ {fmt_tokens(report.total_output_tokens)}（合计 {fmt_tokens(report.total_tokens)}）"
        ),
        (
            f"- 缓存命中率：{report.overall_cache_hit_rate:.1%}"
            f"（cache_read={fmt_tokens(report.total_cache_read_tokens)}）"
        ),
        "",
        "## 逐任务明细",
        "",
        "| 任务 ID | 类别 | 结果 | 步数 | 工具调用 | 错误次 | 耗时 | Token (↑/↓) | 缓存命中率 |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for item in report.results:
        status = "PASS" if item.passed else "FAIL"
        toks = f"{fmt_tokens(item.input_tokens)} / {fmt_tokens(item.output_tokens)}"
        lines.append(
            f"| `{item.task_id}` | {item.category} | {status} | {item.steps} | "
            f"{item.tool_calls} | {item.tool_errors} | {item.elapsed_s:.2f}s | {toks} | {item.cache_hit_rate:.1%} |"
        )

    failed = [item for item in report.results if not item.passed]
    if failed:
        lines.extend(["", "## 失败项诊断", ""])
        for item in failed:
            lines.append(f"### `{item.task_id}` — {item.title}")
            if item.error:
                lines.append(f"- 异常：`{item.error}`")
            for chk in item.checks:
                mark = "✓" if chk.passed else "✗"
                detail = f"：{chk.detail}" if chk.detail else ""
                lines.append(f"- [{mark}] {chk.name}{detail}")
            lines.append("")

    if baseline is not None:
        comp = build_comparison(report, baseline)
        lines.extend([
            "",
            f"## 对比基线（{baseline.profile} / {baseline.model_id}）",
            "",
            "| 指标 | 基线 | 当前 | 变化 |",
            "| --- | ---: | ---: | ---: |",
            (
                f"| 通过率 | {baseline.pass_rate:.1%} | {report.pass_rate:.1%} | "
                f"{_fmt_delta_pct(comp['pass_rate_delta'])} |"
            ),
            (
                f"| 平均步数 | {baseline.avg_steps:.2f} | {report.avg_steps:.2f} | "
                f"{_fmt_delta_num(comp['avg_steps_delta'])} |"
            ),
            (
                f"| 总耗时 | {baseline.total_elapsed_s:.2f}s | {report.total_elapsed_s:.2f}s | "
                f"{_fmt_delta_num(comp['total_elapsed_s_delta'], 's')} |"
            ),
            (
                f"| 总 Token | {fmt_tokens(baseline.total_tokens)} | {fmt_tokens(report.total_tokens)} | "
                f"{comp['total_tokens_delta']:+d} |"
            ),
            (
                f"| 缓存命中率 | {baseline.overall_cache_hit_rate:.1%} | {report.overall_cache_hit_rate:.1%} | "
                f"{_fmt_delta_pct(comp['cache_hit_rate_delta'])} |"
            ),
            "",
            "| 任务 ID | 基线 | 当前 | 变化 | 步数差 |",
            "| --- | --- | --- | --- | ---: |",
        ])
        for diff in comp["tasks"]:
            b_str = "-" if diff["baseline_passed"] is None else ("PASS" if diff["baseline_passed"] else "FAIL")
            c_str = "PASS" if diff["current_passed"] else "FAIL"
            d_steps = "-" if diff["delta_steps"] is None else f"{diff['delta_steps']:+d}"
            lines.append(f"| `{diff['task_id']}` | {b_str} | {c_str} | {diff['status_change']} | {d_steps} |")

    return "\n".join(lines).rstrip() + "\n"


def render_text(report: EvalReport, *, baseline: EvalReport | None = None) -> str:
    """渲染简洁的纯文本终端摘要。"""
    lines: list[str] = [
        f"Mimir Evals [{report.mode}] profile={report.profile} model={report.model_id}",
        "-" * 72,
    ]
    for item in report.results:
        tag = "PASS" if item.passed else "FAIL"
        lines.append(
            f"[{tag}] {item.task_id:<28} steps={item.steps:<2} tools={item.tool_calls:<2} "
            f"err={item.tool_errors:<2} {item.elapsed_s:>5.2f}s "
            f"tok={fmt_tokens(item.input_tokens)}/{fmt_tokens(item.output_tokens)} "
            f"cache={item.cache_hit_rate:>4.0%}"
        )
        if not item.passed:
            if item.error:
                lines.append(f"       error: {item.error}")
            for chk in item.checks:
                if not chk.passed:
                    lines.append(f"       failed check [{chk.name}]: {chk.detail}")
    lines.append("-" * 72)
    lines.append(
        f"Summary: {report.passed}/{report.total} passed ({report.pass_rate:.1%}) | "
        f"steps={report.total_steps} (avg {report.avg_steps:.2f}) | "
        f"elapsed={report.total_elapsed_s:.2f}s | "
        f"tokens=↑{fmt_tokens(report.total_input_tokens)} ↓{fmt_tokens(report.total_output_tokens)} | "
        f"cache={report.overall_cache_hit_rate:.1%}"
    )
    if baseline is not None:
        comp = build_comparison(report, baseline)
        lines.append(
            f"Baseline ({baseline.profile}/{baseline.model_id}): "
            f"pass_rate {_fmt_delta_pct(comp['pass_rate_delta'])}, "
            f"avg_steps {_fmt_delta_num(comp['avg_steps_delta'])}, "
            f"tokens {comp['total_tokens_delta']:+d}, "
            f"cache {_fmt_delta_pct(comp['cache_hit_rate_delta'])}"
        )
    return "\n".join(lines) + "\n"
