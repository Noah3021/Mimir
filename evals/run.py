"""Mimir 任务级评测集命令行入口：`python -m evals.run`。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from mimir.config import ConfigError, SetupRequired

from .fixtures import EVAL_TASKS
from .harness import run_suite
from .report import load_report, render_json, render_markdown, render_text


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evals.run",
        description="运行 Mimir 任务级评测集（支持 --offline 离线冒烟与 --model 真实模型跑分）",
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--offline",
        action="store_true",
        help="使用内置脚本化模型离线运行全部任务，快速验证评测框架与判分器（默认模式）",
    )
    mode_group.add_argument(
        "--model",
        metavar="PROFILE",
        help="使用 config.yaml 中配置的真实模型档位跑分（如 --model deepseek）",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="指定 config.yaml 路径（仅 --model 模式下生效，默认读取 ~/.mimir/config.yaml）",
    )
    parser.add_argument(
        "--task",
        action="append",
        dest="tasks",
        metavar="TASK_ID",
        help="仅运行指定任务 ID，可重复传入（如 --task fix_failing_test --task plan_mode_readonly）",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="列出所有可用评测任务后退出",
    )
    parser.add_argument(
        "--format",
        choices=("text", "json", "markdown"),
        default="text",
        help="标准输出报告格式（默认 text）",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="将报告写入指定文件（按扩展名 .json / .md 自动选择格式，其余沿用 --format）",
    )
    parser.add_argument(
        "--compare",
        type=Path,
        default=None,
        help="指定历史 JSON 评测报告作为基线，输出通过率/步数/耗时/Token/缓存命中率对比",
    )
    return parser


def _render_for_path(report, *, path: Path, fallback_format: str, baseline) -> str:
    suffix = path.suffix.lower()
    if suffix == ".json":
        return render_json(report, baseline=baseline)
    if suffix in (".md", ".markdown"):
        return render_markdown(report, baseline=baseline)
    return _render_by_format(report, fmt=fallback_format, baseline=baseline)


def _render_by_format(report, *, fmt: str, baseline) -> str:
    if fmt == "json":
        return render_json(report, baseline=baseline)
    if fmt == "markdown":
        return render_markdown(report, baseline=baseline)
    return render_text(report, baseline=baseline)


def main(argv: list[str] | None = None) -> int:
    if sys.platform == "win32":
        for stream in (sys.stdout, sys.stderr):
            reconfigure = getattr(stream, "reconfigure", None)
            if callable(reconfigure):
                try:
                    reconfigure(encoding="utf-8")
                except Exception:
                    pass

    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list:
        for task in EVAL_TASKS:
            print(f"{task.task_id:<28} [{task.category:<9}] {task.title}")
        return 0

    offline = args.offline or not args.model
    baseline = None
    if args.compare is not None:
        try:
            baseline = load_report(args.compare)
        except (OSError, ValueError) as exc:
            print(f"读取基线报告失败：{exc}", file=sys.stderr)
            return 2

    try:
        report = run_suite(
            offline=offline,
            model_profile=args.model,
            config_path=args.config,
            task_ids=args.tasks,
        )
    except (ConfigError, SetupRequired, ValueError) as exc:
        print(f"评测运行失败：{exc}", file=sys.stderr)
        return 2

    rendered = _render_by_format(report, fmt=args.format, baseline=baseline)
    sys.stdout.write(rendered)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        file_content = _render_for_path(report, path=args.output, fallback_format=args.format, baseline=baseline)
        args.output.write_text(file_content, encoding="utf-8")

    return 0 if report.passed == report.total else 1


if __name__ == "__main__":
    raise SystemExit(main())
