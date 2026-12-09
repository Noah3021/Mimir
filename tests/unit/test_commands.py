"""自定义斜杠命令扫描、内置命令保护、Skills 合并、参数展开与 /skills 渲染单元测试。"""
from __future__ import annotations

import io
from pathlib import Path

from langchain_core.messages import HumanMessage
from rich.console import Console

from mimir.commands import (
    COMMAND_ORIGIN_KEY,
    build_command_origin,
    command_origin_of,
    expand_command_prompt,
    load_commands,
    render_command_prompt,
    render_skills_overview,
    strip_command_metadata,
)
from mimir.config import SkillsConfig
from mimir.skills import load_skills


def _write_cmd(base_dir: Path, rel_path: str, content: str) -> Path:
    p = base_dir / rel_path
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return p


def _write_skill(base_dir: Path, folder: str, frontmatter: str, body: str = "技能正文") -> Path:
    p = base_dir / folder / "SKILL.md"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"---\n{frontmatter.strip()}\n---\n\n{body}\n", encoding="utf-8")
    return p


def test_discover_nested_commands_project_priority_and_builtin_protection(workspace, mimir_home):
    _write_cmd(mimir_home / "commands", "review.md", "用户级审查：$ARGUMENTS\n")
    _write_cmd(mimir_home / "commands", "git/commit.md", "---\ndescription: 生成提交信息\n---\n提交 $1\n")
    _write_cmd(
        workspace / ".mimir" / "commands",
        "review.md",
        "---\ndescription: 项目级代码审查\nargument_hint: <文件>\nagent: explore\nmodel: fast\n---\n请审查 $1\n",
    )
    # 与内置命令及保留命令重名都必须被忽略
    _write_cmd(workspace / ".mimir" / "commands", "help.md", "企图覆盖 help\n")
    _write_cmd(workspace / ".mimir" / "commands", "plan.md", "企图覆盖 plan\n")

    reg = load_commands(workspace, mimir_home)
    assert set(reg.commands) == {"review", "git:commit"}
    assert reg.slash_names() == ["/git:commit", "/review"]

    rev = reg.get("/review")
    assert rev is not None
    assert rev.source == "project"
    assert rev.description == "项目级代码审查"
    assert rev.argument_hint == "<文件>"
    assert rev.agent == "explore"
    assert rev.model == "fast"

    commit = reg.get("git:commit")
    assert commit is not None and commit.source == "user"
    assert len(reg.overridden) == 1
    assert reg.overridden[0][0] == "/review"
    assert {name for name, _, _ in reg.skipped} == {"/help", "/plan"}


def test_merge_user_invocable_skills_and_command_override(workspace, mimir_home):
    _write_skill(workspace / ".mimir" / "skills", "deploy", "description: 部署助手\nagent: general", "部署 $ARGUMENTS")
    _write_skill(
        workspace / ".mimir" / "skills",
        "hidden-cmd",
        "description: 不可斜杠调用\nuser-invocable: false",
        "仅模型自动加载",
    )
    _write_skill(workspace / ".mimir" / "skills", "skills", "description: 与内置 /skills 同名", "内容")
    _write_skill(workspace / ".mimir" / "skills", "review", "description: 技能版 review", "技能正文")
    _write_cmd(workspace / ".mimir" / "commands", "review.md", "# 命令版审查\n检查 $ARGUMENTS\n")

    skill_reg = load_skills(workspace, mimir_home, SkillsConfig())
    cmd_reg = load_commands(workspace, mimir_home, skill_reg)

    assert "deploy" in cmd_reg.commands
    assert cmd_reg.commands["deploy"].kind == "skill"
    assert cmd_reg.commands["deploy"].agent == "general"
    assert "hidden-cmd" not in cmd_reg.commands
    assert "skills" not in cmd_reg.commands
    assert any(name == "/skills" for name, _, _ in cmd_reg.skipped)
    # 同名时 commands/ 优先于 skills/
    assert cmd_reg.commands["review"].kind == "command"
    assert cmd_reg.commands["review"].description == "命令版审查"
    assert any(name == "/review" for name, _, _ in cmd_reg.overridden)


def test_model_without_agent_warns_and_ignores_and_bad_files_skipped(workspace, mimir_home):
    _write_cmd(workspace / ".mimir" / "commands", "warn-model.md", "---\nmodel: m1\n---\n仅正文\n")
    _write_cmd(workspace / ".mimir" / "commands", "empty.md", "---\ndescription: 空\n---\n   \n")
    _write_cmd(workspace / ".mimir" / "commands", "bad name.md", "非法文件名\n")

    reg = load_commands(workspace, mimir_home)
    assert list(reg.commands) == ["warn-model"]
    assert reg.commands["warn-model"].model is None
    assert any("未配置 agent" in w for w in reg.warnings)
    assert any("正文不能为空" in w for w in reg.warnings)
    assert any("含非法字符" in w for w in reg.warnings)


def test_expand_command_prompt_arguments_positional_and_fallback():
    assert expand_command_prompt("检查 $ARGUMENTS", "src/auth.py 重点看异常") == "检查 src/auth.py 重点看异常"
    assert expand_command_prompt("检查 $ARGUMENTS", "") == "检查 "

    # 引号分组、Windows 路径反斜杠保留、缺失位替换为空串
    assert (
        expand_command_prompt("文件=$1 要求=$2 额外=$3", r'src\auth.py "重点看 异常处理"')
        == r"文件=src\auth.py 要求=重点看 异常处理 额外="
    )
    # 未闭合引号退回空白切分
    assert expand_command_prompt("A=$1 B=$2", '"unclosed second') == 'A="unclosed B=second'
    # 无占位符且有参数时尾附
    assert (
        expand_command_prompt("请总结当前改动。", "聚焦性能")
        == "请总结当前改动。\n\n用户补充参数与要求：聚焦性能"
    )
    # 无占位符且无参数时保持不变
    assert expand_command_prompt("请总结当前改动。", "   ") == "请总结当前改动。"
    # 用户参数里含 $1 / $ARGUMENTS 不会被二次展开
    assert expand_command_prompt("输出：$ARGUMENTS", "$1 $ARGUMENTS") == "输出：$1 $ARGUMENTS"


def test_render_command_prompt_for_skill_and_metadata_strip(workspace, mimir_home):
    _write_skill(workspace / ".mimir" / "skills", "lint", "description: 风格检查", "检查 $1")
    skill_reg = load_skills(workspace, mimir_home, SkillsConfig())
    cmd_reg = load_commands(workspace, mimir_home, skill_reg)
    spec = cmd_reg.commands["lint"]

    prompt = render_command_prompt(spec, "app.py")
    assert "[skill: lint]" in prompt
    assert "技能目录：" in prompt
    assert "检查 app.py" in prompt

    origin = build_command_origin(spec, "/lint app.py")
    msg = HumanMessage(prompt, additional_kwargs={COMMAND_ORIGIN_KEY: origin, "keep": 1})
    assert command_origin_of(msg) == origin
    stripped = strip_command_metadata([msg])[0]
    assert COMMAND_ORIGIN_KEY not in stripped.additional_kwargs
    assert stripped.additional_kwargs["keep"] == 1
    assert COMMAND_ORIGIN_KEY in msg.additional_kwargs  # 原消息未被就地修改


def test_render_skills_overview_includes_tables_and_notes(workspace, mimir_home):
    _write_skill(workspace / ".mimir" / "skills", "alpha", "description: 技能 A", "正文 A")
    _write_skill(workspace / ".mimir" / "skills", "off-skill", "description: 已禁用", "正文 B")
    _write_cmd(
        workspace / ".mimir" / "commands",
        "review.md",
        "---\ndescription: 审查代码\nagent: explore\n---\n审查 $1\n",
    )
    _write_cmd(workspace / ".mimir" / "commands", "help.md", "非法覆盖\n")

    skill_reg = load_skills(workspace, mimir_home, SkillsConfig(disabled=["off-skill"]))
    cmd_reg = load_commands(workspace, mimir_home, skill_reg)

    buf = io.StringIO()
    console = Console(file=buf, width=120, force_terminal=False, color_system=None)
    console.print(render_skills_overview(skill_reg, cmd_reg))
    text = buf.getvalue()
    assert "已加载技能（Skills）" in text
    assert "alpha" in text
    assert "自定义斜杠命令" in text
    assert "/review" in text
    assert "已禁用技能：off-skill" in text
    assert "已跳过：/help" in text

    buf2 = io.StringIO()
    console2 = Console(file=buf2, width=120, force_terminal=False, color_system=None)
    console2.print(
        render_skills_overview(
            load_skills(workspace, mimir_home, SkillsConfig(enabled=False)),
            load_commands(workspace, mimir_home, enabled=False),
        )
    )
    assert "当前已禁用" in buf2.getvalue()
