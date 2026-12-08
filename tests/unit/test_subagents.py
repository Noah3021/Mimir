"""子智能体角色加载：内置预设、覆盖优先级与错误文件隔离。"""
from __future__ import annotations

from pathlib import Path

import pytest

from mimir.subagents import SUBAGENT_FORBIDDEN_TOOLS, is_role_read_only, load_subagent_specs, select_role_tools
from mimir.tools import build_tools


def write_role(directory, filename, metadata="description: 自定义角色", body="按任务完成工作。"):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    path.write_text(f"---\n{metadata}\n---\n{body}\n", encoding="utf-8")
    return path


def test_builtin_roles_without_custom_directories(workspace, mimir_home):
    specs, warnings = load_subagent_specs(workspace, mimir_home)
    assert warnings == []
    assert set(specs) == {"explore", "plan", "general"}
    assert {name: (spec.tools_spec, spec.max_steps) for name, spec in specs.items()} == {
        "explore": ("readonly", 25), "plan": ("readonly", 30), "general": ("all", 40),
    }
    for spec in specs.values():
        assert spec.source == "builtin"
        assert spec.model == "inherit"
        assert spec.reasoning is None
        assert spec.description
        assert "独立子上下文" in spec.system_prompt
        assert "只能看到你的最终回复" in spec.system_prompt
        assert "路径:行号" in spec.system_prompt
        assert "不要反问用户" in spec.system_prompt


def test_user_overrides_builtin_and_project_overrides_user(workspace, mimir_home):
    user_dir = mimir_home / "agents"
    project_dir = workspace / ".mimir" / "agents"
    write_role(user_dir, "explore.md", "description: 用户调研", "用户提示词")
    write_role(user_dir, "reviewer.md", "description: 用户审查")
    specs, warnings = load_subagent_specs(workspace, mimir_home)
    assert not warnings
    assert specs["explore"].source == "user"
    assert specs["explore"].system_prompt == "用户提示词"
    assert specs["reviewer"].source == "user"

    write_role(project_dir, "override.md", "name: explore\ndescription: 项目调研", "项目提示词")
    specs, warnings = load_subagent_specs(workspace, mimir_home)
    assert not warnings
    assert specs["explore"].source == "project"
    assert specs["explore"].description == "项目调研"
    assert specs["explore"].system_prompt == "项目提示词"
    assert specs["reviewer"].source == "user"
    assert specs["plan"].source == "builtin"


def test_custom_role_fields_from_documented_example(workspace, mimir_home):
    write_role(workspace / ".mimir" / "agents", "review.md", """name: security-reviewer
description: 审查代码变更中的注入、越权、密钥泄露与 SSRF 风险（只读）
tools: [read_file, list_directory, glob, grep]
model: inherit
reasoning: medium
max_steps: 25""", "你是一名专注应用安全的代码审查专家。")
    specs, warnings = load_subagent_specs(workspace, mimir_home)
    assert not warnings
    spec = specs["security-reviewer"]
    assert spec.source == "project"
    assert spec.tools_spec == ["read_file", "list_directory", "glob", "grep"]
    assert spec.model == "inherit"
    assert spec.reasoning == "medium"
    assert spec.max_steps == 25
    assert spec.system_prompt == "你是一名专注应用安全的代码审查专家。"


def test_custom_role_defaults_to_filename_and_readonly(workspace, mimir_home):
    write_role(mimir_home / "agents", "Review_2-test.md")
    specs, warnings = load_subagent_specs(workspace, mimir_home)
    assert not warnings
    spec = specs["Review_2-test"]
    assert spec.tools_spec == "readonly"
    assert spec.model == "inherit"
    assert spec.reasoning is None
    assert spec.max_steps == 25


@pytest.mark.parametrize("tools", ["all", "readonly", "[]"])
def test_custom_tool_presets_and_empty_list(workspace, mimir_home, tools):
    write_role(mimir_home / "agents", "custom.md", f"description: 定制工具\ntools: {tools}")
    specs, warnings = load_subagent_specs(workspace, mimir_home)
    assert not warnings
    assert specs["custom"].tools_spec == ([] if tools == "[]" else tools)


@pytest.mark.parametrize("reasoning", ["off", "low", "medium", "high", "xhigh"])
def test_custom_reasoning_levels(workspace, mimir_home, reasoning):
    write_role(mimir_home / "agents", "custom.md", f"description: 推理角色\nreasoning: {reasoning}")
    specs, warnings = load_subagent_specs(workspace, mimir_home)
    assert not warnings
    assert specs["custom"].reasoning == reasoning


@pytest.mark.parametrize("max_steps", [1, 100])
def test_custom_model_profile_and_step_boundaries(workspace, mimir_home, max_steps):
    write_role(mimir_home / "agents", "custom.md",
               f"description: 指定模型\nmodel: fast-profile\nmax_steps: {max_steps}")
    specs, warnings = load_subagent_specs(workspace, mimir_home)
    assert not warnings
    assert specs["custom"].model == "fast-profile"
    assert specs["custom"].max_steps == max_steps


@pytest.mark.parametrize("metadata, error", [
    ("name: bad.name\ndescription: 角色", "name"),
    ("name: 42\ndescription: 角色", "name"),
    ("name: valid", "description"),
    ("description: ''", "description"),
    ("description: [角色]", "description"),
    ("description: 角色\ntools: shell", "tools"),
    ("description: 角色\ntools: [read_file, null]", "tools"),
    ("description: 角色\nmodel: null", "model"),
    ("description: 角色\nreasoning: invalid", "reasoning"),
    ("description: 角色\nreasoning: true", "reasoning"),
    ("description: 角色\nmax_steps: 0", "max_steps"),
    ("description: 角色\nmax_steps: 101", "max_steps"),
    ("description: 角色\nmax_steps: true", "max_steps"),
    ("description: 角色\nmax_steps: 2.5", "max_steps"),
    ("description: [", "YAML 解析失败"),
])
def test_invalid_role_warns_and_preserves_lower_priority_role(workspace, mimir_home, caplog, metadata, error):
    write_role(mimir_home / "agents", "reviewer.md", "description: 用户角色", "保留用户角色")
    bad_path = write_role(workspace / ".mimir" / "agents", "reviewer.md", metadata)
    write_role(workspace / ".mimir" / "agents", "valid.md")
    specs, warnings = load_subagent_specs(workspace, mimir_home)
    assert specs["reviewer"].source == "user"
    assert specs["reviewer"].system_prompt == "保留用户角色"
    assert specs["valid"].source == "project"
    assert len(warnings) == 1
    assert bad_path.as_posix() in warnings[0]
    assert error in warnings[0]
    assert warnings[0] in caplog.text


@pytest.mark.parametrize("text, error", [
    ("没有 Frontmatter 的提示词", "description"),
    ("---\ndescription: 角色\n", "缺少结束分隔符"),
    ("---\n- item\n---\n提示词", "顶层必须是键值对"),
    ("---\ndescription: 角色\n---\n  \n", "系统提示词"),
])
def test_malformed_role_file_is_skipped(workspace, mimir_home, text, error):
    directory = mimir_home / "agents"
    directory.mkdir(parents=True)
    (directory / "explore.md").write_text(text, encoding="utf-8")
    specs, warnings = load_subagent_specs(workspace, mimir_home)
    assert specs["explore"].source == "builtin"
    assert len(warnings) == 1
    assert error in warnings[0]


def test_unreadable_role_file_warns_without_stopping_load(workspace, mimir_home, monkeypatch):
    bad_path = write_role(mimir_home / "agents", "bad.md")
    write_role(mimir_home / "agents", "valid.md")
    original_read = Path.read_text

    def read_text(path, *args, **kwargs):
        if path == bad_path:
            raise OSError("无法读取角色文件")
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text)
    specs, warnings = load_subagent_specs(workspace, mimir_home)
    assert "bad" not in specs
    assert "valid" in specs
    assert len(warnings) == 1
    assert "无法读取角色文件" in warnings[0]


def test_role_tool_selection_boundaries_and_read_only_detection(workspace, mimir_home, tools_config):
    write_role(
        workspace / ".mimir" / "agents", "custom-ro.md",
        "description: 定制只读\ntools: [read_file, grep, subagent, ask_user, todo_write]",
    )
    write_role(
        workspace / ".mimir" / "agents", "custom-rw.md",
        "description: 定制可写\ntools: [read_file, write_file, shell_output, kill_shell]",
    )
    write_role(
        workspace / ".mimir" / "agents", "wildcard.md",
        "description: 通配选择\ntools: [read_*]",
    )
    specs, warnings = load_subagent_specs(workspace, mimir_home, default_max_steps=18)
    assert warnings == []
    assert specs["custom-ro"].max_steps == 18

    all_tools = build_tools(tools_config)
    for role_name in ("explore", "plan", "general", "custom-ro", "custom-rw", "wildcard"):
        selected = select_role_tools(specs[role_name], all_tools)
        selected_names = {t.name for t in selected}
        assert selected_names.isdisjoint(SUBAGENT_FORBIDDEN_TOOLS)

    explore_tools = select_role_tools(specs["explore"], all_tools)
    assert all((t.metadata or {}).get("read_only") for t in explore_tools)
    assert {"read_file", "list_directory", "glob", "grep"}.issubset({t.name for t in explore_tools})
    assert is_role_read_only(specs["explore"], all_tools) is True
    assert is_role_read_only(specs["plan"], all_tools) is True
    assert is_role_read_only(specs["general"], all_tools) is False
    assert is_role_read_only(specs["custom-ro"], all_tools) is True
    assert is_role_read_only(specs["custom-rw"], all_tools) is False
    assert [t.name for t in select_role_tools(specs["wildcard"], all_tools)] == ["read_file"]
