"""配置加载：环境变量插值、校验、路径解析。"""
from __future__ import annotations

import pytest

from mimir.config import ConfigError, _interpolate, load_settings, normalize_reasoning

BASE = """
agent:
  default_model: m1
models:
  m1:
    provider: openai
    model: ${T_MODEL:gpt-x}
    api_key: ${T_KEY}
    timeout: ${T_TIMEOUT:30}
"""


@pytest.fixture
def cfg_dir(tmp_path):
    d = tmp_path / "cfg"
    d.mkdir()
    return d


def load(cfg_dir, text, workspace):
    p = cfg_dir / "config.yaml"
    p.write_text(text, encoding="utf-8")
    return load_settings(p, workspace=workspace)


def test_env_interpolation_and_defaults(cfg_dir, workspace, monkeypatch):
    for k in ("T_MODEL", "T_KEY", "T_TIMEOUT"):
        monkeypatch.delenv(k, raising=False)
    m = load(cfg_dir, BASE, workspace).models["m1"]
    assert m.model == "gpt-x"
    assert m.api_key is None
    assert m.timeout == 30.0
    assert m.missing_fields() == ["api_key"]
    assert not m.available

    monkeypatch.setenv("T_KEY", "sk-test")
    m = load(cfg_dir, BASE, workspace).models["m1"]
    assert m.api_key == "sk-test"
    assert m.available


def test_interpolate_restores_scalars_only_for_whole_value(monkeypatch):
    monkeypatch.delenv("T_X", raising=False)
    assert _interpolate("${T_X:5}") == 5
    assert _interpolate("${T_X:true}") is True
    assert _interpolate("${T_X:0.5}") == 0.5
    assert _interpolate("a-${T_X:1}") == "a-1"
    assert _interpolate({"k": ["${T_X:-x}"]}) == {"k": ["x"]}


@pytest.mark.parametrize("ctx", [
    "{low: 0.8, high: 0.5}",
    "{low: 0.5, high: 1.5}",
    "{low: 0, high: 0.8}",
    "{window: 0}",
])
def test_invalid_context_rejected(cfg_dir, workspace, ctx):
    text = BASE.replace("agent:\n", f"agent:\n  context: {ctx}\n")
    with pytest.raises(ConfigError):
        load(cfg_dir, text, workspace)


@pytest.mark.parametrize("value, expected", [
    (None, "off"), ("", "off"), (False, "off"), (True, "high"), ("max", "xhigh"),
    ("开", "high"), ("关", "off"), ("Medium", "medium"), ({"effort": "low"}, "low"),
])
def test_normalize_reasoning(value, expected):
    assert normalize_reasoning(value) == expected


def test_normalize_reasoning_invalid():
    with pytest.raises(ConfigError):
        normalize_reasoning("bogus")


def test_unknown_provider(cfg_dir, workspace):
    with pytest.raises(ConfigError, match="provider"):
        load(cfg_dir, BASE.replace("provider: openai", "provider: nope"), workspace)


def test_default_model_must_exist(cfg_dir, workspace):
    with pytest.raises(ConfigError, match="default_model"):
        load(cfg_dir, BASE.replace("default_model: m1", "default_model: m9"), workspace)


def test_todo_nudge_calls_default_and_override(cfg_dir, workspace):
    assert load(cfg_dir, BASE, workspace).agent.todo_nudge_calls == 10
    text = BASE.replace("agent:\n", "agent:\n  todo_nudge_calls: 3\n")
    assert load(cfg_dir, text, workspace).agent.todo_nudge_calls == 3


@pytest.mark.parametrize("value", ["0", "-1", "true", "1.5", "bad"])
def test_todo_nudge_calls_requires_positive_integer(cfg_dir, workspace, value):
    text = BASE.replace("agent:\n", f"agent:\n  todo_nudge_calls: {value}\n")
    with pytest.raises(ConfigError, match="agent.todo_nudge_calls"):
        load(cfg_dir, text, workspace)


def test_relative_paths_resolve_against_config_dir(cfg_dir, workspace):
    s = load(cfg_dir, BASE + "memory:\n  db_path: data/x.db\n", workspace)
    assert s.memory.db_path == (cfg_dir / "data" / "x.db").resolve()
    assert s.memory.transcripts_dir == (cfg_dir / "data" / "transcripts").resolve()
    assert s.tools.workspace == workspace.resolve()


def test_missing_workspace_rejected(cfg_dir, tmp_path):
    with pytest.raises(ConfigError, match="工作目录"):
        load(cfg_dir, BASE, tmp_path / "nope")


def test_model_context_window_and_extra_passthrough(cfg_dir, workspace):
    text = BASE + "    context_window: 32000\n    use_responses_api: true\n"
    m = load(cfg_dir, text, workspace).models["m1"]
    assert m.context_window == 32000
    assert m.extra == {"use_responses_api": True}


def test_reasoning_content_defaults_off_and_not_in_extra(cfg_dir, workspace):
    m = load(cfg_dir, BASE, workspace).models["m1"]
    assert m.reasoning_content is False
    assert m.extra == {}


def test_reasoning_content_can_be_enabled(cfg_dir, workspace):
    text = BASE + "    reasoning_content: true\n"
    m = load(cfg_dir, text, workspace).models["m1"]
    assert m.reasoning_content is True
    assert m.extra == {}  # 已知字段，不会漏进 extra


def test_legacy_max_history_messages_ignored(cfg_dir, workspace):
    s = load(cfg_dir, BASE.replace("agent:\n", "agent:\n  max_history_messages: 10\n"), workspace)
    assert s.agent.context.window == 128_000


def test_require_approval_auto_adds_multi_edit(cfg_dir, workspace, caplog):
    """老用户的 require_approval 里有 edit_file 但没有 multi_edit 时自动补上（需求文档第 8 节）。"""
    with caplog.at_level("INFO", logger="mimir.config"):
        s = load(cfg_dir, BASE + "tools:\n  require_approval: [edit_file, run_shell]\n", workspace)
    assert s.tools.require_approval == ["edit_file", "run_shell", "multi_edit"]
    assert "multi_edit" in caplog.text


def test_require_approval_without_edit_file_untouched(cfg_dir, workspace):
    s = load(cfg_dir, BASE + "tools:\n  require_approval: [run_shell]\n", workspace)
    assert s.tools.require_approval == ["run_shell"]


def test_default_require_approval_includes_multi_edit(cfg_dir, workspace):
    assert "multi_edit" in load(cfg_dir, BASE, workspace).tools.require_approval


def test_read_options(cfg_dir, workspace):
    s = load(cfg_dir, BASE + "tools:\n  read:\n    max_lines: 100\n    max_line_chars: 300\n", workspace)
    assert (s.tools.read_max_lines, s.tools.read_max_line_chars) == (100, 300)
    d = load(cfg_dir, BASE, workspace).tools
    assert (d.read_max_lines, d.read_max_line_chars) == (500, 2000)


# ---------- tools.search.ripgrep ----------

@pytest.mark.parametrize("raw, expected", [
    (None, "auto"),                 # 不写 search 段：走默认配置
    ("auto", "auto"),
    ("AUTO", "auto"),
    ("off", "off"),                 # YAML 1.1 会把不加引号的 off 解析成 False
    ("'off'", "off"),
    ("no", "off"),
    ("on", "auto"),
    ("C:/tools/rg.exe", "C:/tools/rg.exe"),
])
def test_search_ripgrep_parsing(cfg_dir, workspace, raw, expected):
    text = BASE if raw is None else BASE + f"tools:\n  search:\n    ripgrep: {raw}\n"
    assert load(cfg_dir, text, workspace).tools.search_ripgrep == expected


@pytest.mark.parametrize("key", ["disabled", "require_approval"])
def test_search_files_in_config_warns(cfg_dir, workspace, caplog, key):
    """search_files 已移除：写在 disabled / require_approval 里只打警告，不报错（需求文档第 4.7 节）。"""
    with caplog.at_level("WARNING", logger="mimir.config"):
        s = load(cfg_dir, BASE + f"tools:\n  {key}: [search_files]\n", workspace)
    assert "search_files" in getattr(s.tools, key)
    assert "glob" in caplog.text and "grep" in caplog.text


def test_no_search_files_no_warning(cfg_dir, workspace, caplog):
    with caplog.at_level("WARNING", logger="mimir.config"):
        load(cfg_dir, BASE, workspace)
    assert "search_files" not in caplog.text


# ---------- tools.shell ----------

@pytest.mark.parametrize("raw, expected", [
    (None, "auto"),
    ("auto", "auto"),
    ("AUTO", "auto"),
    ("null", "auto"),
    ('""', "auto"),
    ("cmd.exe", "cmd.exe"),
    ("C:/Program Files/Git/bin/bash.exe", "C:/Program Files/Git/bin/bash.exe"),
])
def test_shell_executable_parsing(cfg_dir, workspace, raw, expected):
    text = BASE if raw is None else BASE + f"tools:\n  shell:\n    executable: {raw}\n"
    assert load(cfg_dir, text, workspace).tools.shell_executable == expected


def test_shell_env_passthrough_and_output_dir(cfg_dir, workspace):
    d = load(cfg_dir, BASE, workspace).tools
    assert d.shell_env_passthrough == []
    assert d.shell_output_dir == (cfg_dir / "data" / "tool-output").resolve()

    custom = load(
        cfg_dir,
        BASE + "tools:\n  shell:\n    env_passthrough: [GITHUB_TOKEN, '  NPM_TOKEN  ', '']\n"
               "    output_dir: logs/out\n",
        workspace,
    ).tools
    assert custom.shell_env_passthrough == ["GITHUB_TOKEN", "NPM_TOKEN"]
    assert custom.shell_output_dir == (cfg_dir / "logs" / "out").resolve()


@pytest.mark.parametrize("raw, expected", [(None, 4), ("1", 1), ("8", 8), ("'6'", 6)])
def test_shell_max_background(cfg_dir, workspace, raw, expected):
    text = BASE if raw is None else BASE + f"tools:\n  shell:\n    max_background: {raw}\n"
    assert load(cfg_dir, text, workspace).tools.shell_max_background == expected


@pytest.mark.parametrize("raw", ["0", "-1", "1.5", "true", "false", "many"])
def test_shell_max_background_invalid(cfg_dir, workspace, raw):
    with pytest.raises(ConfigError, match=r"tools\.shell\.max_background"):
        load(cfg_dir, BASE + f"tools:\n  shell:\n    max_background: {raw}\n", workspace)
