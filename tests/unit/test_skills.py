"""Skills 发现、Frontmatter 解析、目录快照、附属文件清单与 load_skill 工具单元测试。"""
from __future__ import annotations

from pathlib import Path

import pytest

from mimir.config import SkillsConfig
from mimir.skills import (
    CATALOG_DESC_MAX_CHARS,
    build_skill_tools,
    format_skill_content,
    list_skill_aux_files,
    load_skills,
    render_skills_catalog,
)
from mimir.tools._common import ToolResult


def _write_skill(base_dir: Path, folder: str, frontmatter: str, body: str = "技能正文指引") -> Path:
    skill_dir = base_dir / folder
    skill_dir.mkdir(parents=True, exist_ok=True)
    skill_file = skill_dir / "SKILL.md"
    skill_file.write_text(f"---\n{frontmatter.strip()}\n---\n\n{body}\n", encoding="utf-8")
    return skill_dir


def test_five_layer_priority_and_override_records(workspace, mimir_home, user_home, tmp_path):
    extra_dir = tmp_path / "extra_skills"
    _write_skill(user_home / ".agents" / "skills", "shared", "description: 层1-user-agents", "body-1")
    _write_skill(user_home / ".agents" / "skills", "only-ua", "description: 仅用户通用", "ua-body")
    _write_skill(mimir_home / "skills", "shared", "description: 层2-user-mimir", "body-2")
    _write_skill(workspace / ".agents" / "skills", "shared", "description: 层3-proj-agents", "body-3")
    _write_skill(workspace / ".mimir" / "skills", "shared", "description: 层4-proj-mimir", "body-4")
    _write_skill(extra_dir, "shared", "description: 层5-extra", "body-5")
    _write_skill(extra_dir, "only-extra", "description: 仅扩展目录", "extra-body")

    reg = load_skills(
        workspace,
        mimir_home,
        SkillsConfig(extra_dirs=[extra_dir]),
    )
    assert reg.warnings == []
    assert set(reg.skills) == {"shared", "only-ua", "only-extra"}
    assert reg.skills["shared"].description == "层5-extra"
    assert reg.skills["shared"].source == "extra"
    assert reg.skills["only-ua"].source == "user_agents"
    assert len(reg.overridden) == 4
    assert reg.skills["shared"].root_dir in reg.read_dirs

    # 不配置 extra_dirs 时，项目 .mimir 覆盖项目 .agents
    reg_proj = load_skills(workspace, mimir_home, SkillsConfig())
    assert reg_proj.skills["shared"].source == "project"
    assert reg_proj.skills["shared"].body == "body-4"


def test_compat_agents_dir_disabled_and_disabled_list(workspace, mimir_home, user_home):
    _write_skill(user_home / ".agents" / "skills", "ua-skill", "description: 用户通用")
    _write_skill(workspace / ".agents" / "skills", "pa-skill", "description: 项目通用")
    _write_skill(mimir_home / "skills", "u-skill", "description: 用户技能")
    _write_skill(workspace / ".mimir" / "skills", "p-skill", "description: 项目技能")

    reg = load_skills(
        workspace,
        mimir_home,
        SkillsConfig(compat_agents_dir=False, disabled=["u-skill"]),
    )
    assert list(reg.skills) == ["p-skill"]
    assert [name for name, _ in reg.disabled] == ["u-skill"]
    assert reg.read_dirs == ((workspace / ".mimir" / "skills" / "p-skill").resolve(),)


def test_skills_enabled_false_skips_scanning(workspace, mimir_home):
    _write_skill(workspace / ".mimir" / "skills", "demo", "description: 示例")
    reg = load_skills(workspace, mimir_home, SkillsConfig(enabled=False))
    assert reg.enabled is False
    assert reg.skills == {}
    assert reg.read_dirs == ()


def test_frontmatter_compatibility_flags_and_fields(workspace, mimir_home):
    _write_skill(
        workspace / ".mimir" / "skills",
        "Hyphen_Case",
        """
description: 支持连字符写法
user-invocable: false
disable-model-invocation: true
agent: explore
model: fast-model
argument-hint: <文件路径>
""",
        "完整内容",
    )
    _write_skill(
        workspace / ".mimir" / "skills",
        "explicit-auto",
        """
name: Custom_Name-1
description: 下划线写法
user_invocable: true
auto_invocable: false
""",
        "正文内容",
    )

    reg = load_skills(workspace, mimir_home, SkillsConfig())
    assert reg.warnings == []
    s1 = reg.skills["hyphen_case"]
    assert s1.user_invocable is False
    assert s1.auto_invocable is False
    assert s1.agent == "explore"
    assert s1.model == "fast-model"
    assert s1.argument_hint == "<文件路径>"

    s2 = reg.skills["custom_name-1"]
    assert s2.user_invocable is True
    assert s2.auto_invocable is False
    assert reg.auto_invocable_skills() == []
    assert [s.name for s in reg.user_invocable_skills()] == ["custom_name-1"]


@pytest.mark.parametrize(
    ("folder", "raw", "err_hint"),
    [
        ("bad-name", "---\nname: bad name!\ndescription: ok\n---\n\nbody\n", "无效"),
        ("no-desc", "---\nname: ok-skill\n---\n\nbody\n", "description"),
        ("empty-body", "---\ndescription: ok\n---\n\n   \n", "正文不能为空"),
        ("bad-bool", "---\ndescription: ok\nuser-invocable: 'yes'\n---\n\nbody\n", "布尔值"),
        ("bad-yaml", "---\n: [\n---\n\nbody\n", "Frontmatter"),
    ],
)
def test_invalid_skill_warns_and_skips_without_blocking_valid(workspace, mimir_home, folder, raw, err_hint):
    bad_dir = workspace / ".mimir" / "skills" / folder
    bad_dir.mkdir(parents=True)
    (bad_dir / "SKILL.md").write_text(raw, encoding="utf-8")
    _write_skill(workspace / ".mimir" / "skills", "good", "description: 正常技能", "正文")

    reg = load_skills(workspace, mimir_home, SkillsConfig())
    assert list(reg.skills) == ["good"]
    assert len(reg.warnings) == 1
    assert err_hint in reg.warnings[0]


def test_render_skills_catalog_truncation_and_filtering(workspace, mimir_home):
    long_desc = "长描述" * 150
    _write_skill(workspace / ".mimir" / "skills", "auto-one", f"description: {long_desc}", "正文")
    _write_skill(
        workspace / ".mimir" / "skills",
        "hidden-one",
        "description: 不自动公开\nauto_invocable: false",
        "正文",
    )
    reg = load_skills(workspace, mimir_home, SkillsConfig())
    catalog = render_skills_catalog(list(reg.skills.values()))
    assert "load_skill" in catalog
    assert "`auto-one`" in catalog
    assert "hidden-one" not in catalog
    bullet_line = next(line for line in catalog.splitlines() if line.startswith("- `auto-one`"))
    desc_part = bullet_line.split("：", 1)[1]
    assert len(desc_part) <= CATALOG_DESC_MAX_CHARS
    assert desc_part.endswith("…")

    assert render_skills_catalog([]) == ""


def test_list_aux_files_limit_skip_dirs_and_load_skill_tool(workspace, mimir_home):
    skill_dir = _write_skill(workspace / ".mimir" / "skills", "demo", "description: 演示技能", "# 使用指南\n按步骤执行")
    (skill_dir / "references").mkdir()
    for i in range(55):
        (skill_dir / "references" / f"doc-{i:02d}.md").write_text("ref", encoding="utf-8")
    (skill_dir / "scripts").mkdir()
    (skill_dir / "scripts" / "run.py").write_text("print(1)", encoding="utf-8")
    (skill_dir / "__pycache__").mkdir()
    (skill_dir / "__pycache__" / "ignored.pyc").write_bytes(b"0")

    files, total = list_skill_aux_files(skill_dir, skill_dir / "SKILL.md")
    assert total == 56
    assert len(files) == 50
    assert all("SKILL.md" not in f and "__pycache__" not in f for f in files)

    reg = load_skills(workspace, mimir_home, SkillsConfig())
    tools = build_skill_tools(reg)
    assert len(tools) == 1
    load_tool = tools[0]
    assert load_tool.name == "load_skill"
    assert (load_tool.metadata or {}).get("read_only") is True

    content = load_tool.invoke({"name": "DEMO"})
    assert isinstance(content, str)
    assert "[skill: demo]" in content
    assert skill_dir.resolve().as_posix() in content
    assert "共 56 个附属文件，仅显示前 50 项" in content
    assert "# 使用指南" in content
    assert format_skill_content(reg.skills["demo"]) == content

    missing = load_tool.invoke({"name": "nope"})
    assert isinstance(missing, ToolResult) and missing.is_error
    assert "找不到技能" in missing.text

    empty_arg = load_tool.invoke({"name": ""})
    assert isinstance(empty_arg, ToolResult) and empty_arg.is_error

    # 无可用技能与禁用状态也保留同一工具 Schema，调用返回友好提示
    empty_tool = build_skill_tools(load_skills(workspace, mimir_home, SkillsConfig(disabled=["demo"])))[0]
    res_empty = empty_tool.invoke({"name": "demo"})
    assert isinstance(res_empty, ToolResult) and res_empty.is_error
    assert "当前没有可用的技能" in res_empty.text

    disabled_tool = build_skill_tools(load_skills(workspace, mimir_home, SkillsConfig(enabled=False)))[0]
    res_disabled = disabled_tool.invoke({"name": "demo"})
    assert isinstance(res_disabled, ToolResult) and res_disabled.is_error
    assert "已禁用" in res_disabled.text
