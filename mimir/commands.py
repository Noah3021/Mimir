"""自定义斜杠命令：扫描 commands/*.md、合并可调用 Skills、参数展开与 /skills 展示。"""
from __future__ import annotations

import logging
import re
import shlex
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import BaseMessage, HumanMessage
from rich.console import Group
from rich.table import Table
from rich.text import Text

from .branding import short_path
from .frontmatter import parse_frontmatter
from .skills import SKILL_SOURCE_LABELS, SkillRegistry, SkillSpec, format_skill_content

logger = logging.getLogger(__name__)

COMMAND_ORIGIN_KEY = "mimir_command"

CommandKind = Literal["command", "skill"]
CommandSource = Literal["user", "project", "user_agents", "project_agents", "extra"]

_SEGMENT_PATTERN = re.compile(r"^[a-z0-9_-]+$")
_PLACEHOLDER_RE = re.compile(r"\$(?:ARGUMENTS(?![A-Za-z0-9_])|([1-9])(?![0-9]))")

# 核心内置命令及别名（含后续阶段保留命令 /plan、/mcp），禁止被自定义命令或技能斜杠名劫持
BUILTIN_COMMANDS: frozenset[str] = frozenset({
    "help", "h", "?",
    "new",
    "sessions", "ls",
    "resume",
    "delete",
    "history",
    "provider", "providers",
    "model", "models",
    "think", "reasoning",
    "usage",
    "tools",
    "tasks",
    "todos",
    "agents",
    "skills",
    "approve",
    "config",
    "clear",
    "exit", "quit", "q",
    "plan",
    "mcp",
    "undo",
    "rewind",
    "permissions",
    "sandbox",
})

_COMMAND_SOURCE_LABELS: dict[str, str] = {
    "user": "用户 (.mimir/commands)",
    "project": "项目 (.mimir/commands)",
    **{str(k): v for k, v in SKILL_SOURCE_LABELS.items()},
}


@dataclass(frozen=True)
class CommandSpec:
    name: str                    # 不带前导 /，如 "review" 或 "git:commit"
    description: str
    body: str
    file_path: Path
    source: CommandSource
    kind: CommandKind = "command"
    argument_hint: str = ""
    agent: str | None = None
    model: str | None = None
    skill: SkillSpec | None = None

    @property
    def slash_name(self) -> str:
        return f"/{self.name}"


@dataclass
class CommandRegistry:
    commands: dict[str, CommandSpec] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    overridden: list[tuple[str, Path, Path]] = field(default_factory=list)
    skipped: list[tuple[str, Path, str]] = field(default_factory=list)
    enabled: bool = True

    def get(self, slash_or_name: str) -> CommandSpec | None:
        key = slash_or_name.strip().removeprefix("/").lower()
        return self.commands.get(key)

    def slash_names(self) -> list[str]:
        return [spec.slash_name for spec in self.commands.values()]

    def file_commands(self) -> list[CommandSpec]:
        return [spec for spec in self.commands.values() if spec.kind == "command"]


def _first_line_description(body: str) -> str:
    for line in body.splitlines():
        cleaned = line.strip().lstrip("#").strip()
        if cleaned:
            return " ".join(cleaned.split())
    return ""


def _command_name_from_path(base_dir: Path, file_path: Path) -> str:
    rel = file_path.relative_to(base_dir)
    segments = [part.strip().lower() for part in (*rel.parts[:-1], rel.stem)]
    if not segments or any(not _SEGMENT_PATTERN.fullmatch(seg) for seg in segments):
        raise ValueError(f"命令路径 {rel.as_posix()!r} 含非法字符，仅允许小写字母、数字、-、_")
    return ":".join(segments)


def _parse_command_file(
    base_dir: Path,
    file_path: Path,
    source: Literal["user", "project"],
) -> tuple[CommandSpec, list[str]]:
    name = _command_name_from_path(base_dir, file_path)
    metadata, body = parse_frontmatter(file_path.read_text(encoding="utf-8"))
    body_text = body.strip()
    if not body_text:
        raise ValueError("命令正文不能为空")

    raw_desc = metadata.get("description")
    if raw_desc is None or (isinstance(raw_desc, str) and not raw_desc.strip()):
        description = _first_line_description(body_text) or f"自定义命令 /{name}"
    elif isinstance(raw_desc, str):
        description = " ".join(raw_desc.split())
    else:
        raise ValueError("description 必须是字符串")

    raw_hint = metadata.get("argument_hint") if "argument_hint" in metadata else metadata.get("argument-hint")
    if raw_hint is None:
        argument_hint = ""
    elif isinstance(raw_hint, str):
        argument_hint = raw_hint.strip()
    else:
        raise ValueError("argument_hint 必须是字符串")

    raw_agent = metadata.get("agent")
    if raw_agent is None or raw_agent == "":
        agent = None
    elif isinstance(raw_agent, str) and raw_agent.strip():
        agent = raw_agent.strip()
    else:
        raise ValueError("agent 必须是非空角色名")

    local_warnings: list[str] = []
    raw_model = metadata.get("model")
    if raw_model is None or raw_model == "":
        model = None
    elif isinstance(raw_model, str) and raw_model.strip():
        if agent is None:
            local_warnings.append(f"自定义命令 /{name} 未配置 agent，已忽略 model 字段")
            model = None
        else:
            model = raw_model.strip()
    else:
        raise ValueError("model 必须是非空模型名")

    return CommandSpec(
        name=name,
        description=description,
        body=body_text,
        file_path=file_path.resolve(),
        source=source,
        kind="command",
        argument_hint=argument_hint,
        agent=agent,
        model=model,
    ), local_warnings


def load_commands(
    workspace: Path,
    home: Path,
    skill_registry: SkillRegistry | None = None,
    *,
    enabled: bool = True,
) -> CommandRegistry:
    """扫描 ~/.mimir/commands 与 <workspace>/.mimir/commands，并合并 user_invocable 的 Skills。

    优先级：内置命令（不可覆盖） > 项目 commands/ > 用户 commands/ > 可调用 Skills。
    """
    if not enabled:
        return CommandRegistry(enabled=False)

    commands: dict[str, CommandSpec] = {}
    warnings: list[str] = []
    overridden: list[tuple[str, Path, Path]] = []
    skipped: list[tuple[str, Path, str]] = []

    scan_dirs: list[tuple[Path, Literal["user", "project"]]] = [
        (home / "commands", "user"),
        (workspace / ".mimir" / "commands", "project"),
    ]
    for base_dir, source in scan_dirs:
        if not base_dir.is_dir():
            continue
        try:
            md_files = sorted(
                (p for p in base_dir.rglob("*.md") if p.is_file()),
                key=lambda p: p.relative_to(base_dir).as_posix().lower(),
            )
        except OSError as e:
            warning = f"扫描命令目录 {base_dir.as_posix()} 失败：{e}"
            warnings.append(warning)
            logger.warning("%s", warning)
            continue
        for md_file in md_files:
            try:
                spec, local_warnings = _parse_command_file(base_dir, md_file, source)
            except (OSError, UnicodeError, ValueError) as e:
                warning = f"加载自定义命令 {md_file.as_posix()} 失败：{e}"
                warnings.append(warning)
                logger.warning("%s", warning)
                continue
            if spec.name in BUILTIN_COMMANDS:
                reason = f"与内置命令 /{spec.name} 重名，已忽略"
                warning = f"跳过自定义命令 {md_file.as_posix()}：{reason}"
                warnings.append(warning)
                skipped.append((spec.slash_name, spec.file_path, reason))
                logger.warning("%s", warning)
                continue
            for w in local_warnings:
                warnings.append(w)
                logger.warning("%s", w)
            prev = commands.get(spec.name)
            if prev is not None and prev.file_path != spec.file_path:
                overridden.append((spec.slash_name, prev.file_path, spec.file_path))
            commands[spec.name] = spec

    if skill_registry is not None and skill_registry.enabled:
        for skill in skill_registry.user_invocable_skills():
            slash_name = f"/{skill.name}"
            if skill.name in BUILTIN_COMMANDS:
                reason = f"与内置命令 {slash_name} 重名，跳过斜杠入口（仍可通过 load_skill 调用）"
                warning = f"技能 {skill.name}（{skill.skill_file.as_posix()}）：{reason}"
                warnings.append(warning)
                skipped.append((slash_name, skill.skill_file, reason))
                logger.warning("%s", warning)
                continue
            existing = commands.get(skill.name)
            if existing is not None:
                overridden.append((slash_name, skill.skill_file, existing.file_path))
                continue
            model = skill.model if skill.agent else None
            commands[skill.name] = CommandSpec(
                name=skill.name,
                description=skill.description,
                body=skill.body,
                file_path=skill.skill_file,
                source=skill.source,
                kind="skill",
                argument_hint=skill.argument_hint,
                agent=skill.agent,
                model=model,
                skill=skill,
            )

    ordered = {name: commands[name] for name in sorted(commands)}
    return CommandRegistry(
        commands=ordered,
        warnings=warnings,
        overridden=overridden,
        skipped=skipped,
        enabled=True,
    )


def _unquote(token: str) -> str:
    if len(token) >= 2 and token[0] == token[-1] and token[0] in ("'", '"'):
        return token[1:-1]
    return token


def _split_positional_args(raw_args: str) -> list[str]:
    text = raw_args.strip()
    if not text:
        return []
    try:
        # posix=False 保留 Windows 路径中的反斜杠，再剥去配对引号
        return [_unquote(tok) for tok in shlex.split(text, posix=False)]
    except ValueError:
        return text.split()


def expand_command_prompt(template: str, raw_args: str) -> str:
    """展开自定义命令或技能模板中的 $ARGUMENTS 与 $1..$9 占位符；无占位符时尾附补充参数。"""
    arg = (raw_args or "").strip()
    positional = _split_positional_args(arg)
    matched = False

    def _replace(match: re.Match[str]) -> str:
        nonlocal matched
        matched = True
        digit = match.group(1)
        if digit is None:
            return arg
        idx = int(digit) - 1
        return positional[idx] if idx < len(positional) else ""

    expanded = _PLACEHOLDER_RE.sub(_replace, template)
    if not matched and arg:
        return f"{expanded}\n\n用户补充参数与要求：{arg}"
    return expanded


def render_command_prompt(spec: CommandSpec, raw_args: str) -> str:
    """生成最终发送给模型或子智能体的完整指令文本。"""
    expanded = expand_command_prompt(spec.body, raw_args)
    if spec.kind == "skill" and spec.skill is not None:
        return format_skill_content(spec.skill, body_override=expanded)
    return expanded


def build_command_origin(spec: CommandSpec, raw_line: str) -> dict[str, Any]:
    """构造记录在 HumanMessage.additional_kwargs 中的命令来源元数据。"""
    return {
        "command": spec.slash_name,
        "input": raw_line.strip(),
        "kind": spec.kind,
        "source": spec.source,
    }


def command_origin_of(message: BaseMessage) -> dict[str, Any] | None:
    if not isinstance(message, HumanMessage):
        return None
    meta = (message.additional_kwargs or {}).get(COMMAND_ORIGIN_KEY)
    return meta if isinstance(meta, dict) else None


def strip_command_metadata(history: Sequence[BaseMessage]) -> list[BaseMessage]:
    """发送给模型前剥离内部命令来源元数据，避免透传给上游接口。"""
    out: list[BaseMessage] = []
    for msg in history:
        if isinstance(msg, HumanMessage) and COMMAND_ORIGIN_KEY in (msg.additional_kwargs or {}):
            kwargs = {k: v for k, v in msg.additional_kwargs.items() if k != COMMAND_ORIGIN_KEY}
            msg = msg.model_copy(update={"additional_kwargs": kwargs})
        out.append(msg)
    return out


def _skill_trigger_label(spec: SkillSpec, commands: CommandRegistry) -> str:
    has_slash = spec.user_invocable and (
        (cmd := commands.get(spec.name)) is not None and cmd.kind == "skill"
    )
    if spec.auto_invocable and has_slash:
        return f"自动 + /{spec.name}"
    if spec.auto_invocable:
        return "自动加载"
    if has_slash:
        return f"仅 /{spec.name}"
    return "手动 load_skill"


def _clip(text: str, limit: int = 80) -> str:
    s = " ".join(text.split())
    return s if len(s) <= limit else s[: limit - 1] + "…"


def render_skills_overview(
    skills: SkillRegistry,
    commands: CommandRegistry,
) -> Group | Text:
    """组装 /skills 展示内容：已加载 Skills、自定义命令以及被覆盖/禁用/跳过项。"""
    if not skills.enabled and not commands.enabled:
        return Text(
            "Skills 与自定义斜杠命令当前已禁用（可在 config.yaml 中设置 skills.enabled: true 开启）。",
            style="dim",
        )

    blocks: list[Any] = []
    if skills.skills:
        table = Table(title="已加载技能（Skills）", title_justify="left")
        table.add_column("名称", style="cyan")
        table.add_column("触发方式")
        table.add_column("来源")
        table.add_column("子智能体")
        table.add_column("说明")
        table.add_column("路径", style="dim")
        for spec in skills.skills.values():
            agent_text = spec.agent or "-"
            if spec.agent and spec.model:
                agent_text += f" ({spec.model})"
            table.add_row(
                spec.name,
                _skill_trigger_label(spec, commands),
                SKILL_SOURCE_LABELS.get(spec.source, spec.source),
                agent_text,
                _clip(spec.description, 60),
                short_path(spec.root_dir),
            )
        blocks.append(table)
    else:
        blocks.append(
            Text(
                "暂无已加载的技能（可在 ~/.mimir/skills/ 或 .mimir/skills/ 下添加 <名称>/SKILL.md）。",
                style="dim",
            )
        )

    file_cmds = commands.file_commands()
    if file_cmds:
        table = Table(title="自定义斜杠命令", title_justify="left")
        table.add_column("命令", style="cyan")
        table.add_column("参数提示", style="dim")
        table.add_column("来源")
        table.add_column("子智能体")
        table.add_column("说明")
        table.add_column("路径", style="dim")
        for cmd in file_cmds:
            agent_text = cmd.agent or "-"
            if cmd.agent and cmd.model:
                agent_text += f" ({cmd.model})"
            table.add_row(
                cmd.slash_name,
                cmd.argument_hint or "-",
                _COMMAND_SOURCE_LABELS.get(cmd.source, cmd.source),
                agent_text,
                _clip(cmd.description, 60),
                short_path(cmd.file_path),
            )
        blocks.append(table)
    else:
        blocks.append(
            Text(
                "暂无自定义斜杠命令（可在 ~/.mimir/commands/ 或 .mimir/commands/ 下添加 .md 文件）。",
                style="dim",
            )
        )

    notes: list[str] = []
    for name, path in skills.disabled:
        notes.append(f"已禁用技能：{name}（{short_path(path)}）")
    for name, old_path, new_path in skills.overridden:
        notes.append(f"技能被覆盖：{name}（{short_path(old_path)} → {short_path(new_path)}）")
    for name, old_path, new_path in commands.overridden:
        notes.append(f"命令被覆盖：{name}（{short_path(old_path)} → {short_path(new_path)}）")
    for name, path, reason in commands.skipped:
        notes.append(f"已跳过：{name}（{short_path(path)}）— {reason}")
    for warn in (*skills.warnings, *commands.warnings):
        notes.append(f"警告：{warn}")

    if notes:
        note_text = Text()
        note_text.append("覆盖 / 跳过 / 警告：\n", style="yellow bold")
        for i, line in enumerate(notes):
            if i:
                note_text.append("\n")
            note_text.append(f"  · {line}", style="yellow")
        blocks.append(note_text)

    return Group(*blocks)
