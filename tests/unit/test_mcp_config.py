"""MCP 三层配置合并、环境变量插值与项目级 stdio 信任存储单元测试。"""
from __future__ import annotations

import json
import os
from io import StringIO
from pathlib import Path

from rich.console import Console

from mimir.config import load_settings
from mimir.mcp.config import (
    McpServerSpec,
    McpTrustStore,
    build_env_lookup,
    compute_server_fingerprint,
    format_trust_details,
    interpolate_mcp_string,
    load_mcp_configs,
    load_mcp_configs_for_settings,
    prompt_trust_server,
    resolve_server_trust,
)
from mimir.select import Cancelled


def _write_json(path: Path, data: object) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def test_three_layer_merge_priority_and_formats(tmp_path):
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    ws.mkdir()

    config_servers = {
        "shared": {"command": "python", "args": ["from_config.py"], "cwd": "sub_cfg"},
        "only_config": {"url": "https://cfg.example.com/mcp"},
    }
    # ~/.mimir/mcp.json 使用扁平格式覆盖 shared 并新增 user_http
    _write_json(
        home / "mcp.json",
        {
            "shared": {"command": "python", "args": ["from_user.py"], "cwd": "sub_user"},
            "user_http": {
                "url": "https://user.example.com/sse",
                "transport": "sse",
                "timeout": 45,
                "defer": True,
            },
        },
    )
    # <workspace>/.mimir/mcp.json 使用 mcpServers 包装格式覆盖 shared 并新增 proj_tool
    _write_json(
        ws / ".mimir" / "mcp.json",
        {
            "mcpServers": {
                "shared": {
                    "command": "python",
                    "args": ["from_project.py"],
                    "cwd": "tools_dir",
                    "read_only": True,
                    "include_tools": ["read_doc", "read_doc", "search"],
                    "exclude_tools": ["search"],
                },
                "proj_http": {
                    "url": "https://proj.example.com/mcp",
                    "type": "http",
                    "read_only_tools": ["get_item", "get_item"],
                    "defer": False,
                    "timeout": 5,
                },
            }
        },
    )

    res = load_mcp_configs(workspace=ws, home=home, config_servers=config_servers)
    assert res.errors == []
    assert res.warnings == []
    assert set(res.servers) == {"only_config", "shared", "user_http", "proj_http"}
    assert len(res.sources_loaded) == 3

    only_cfg = res.servers["only_config"]
    assert only_cfg.source == "config"
    assert only_cfg.scope_label == "全局"
    assert only_cfg.transport == "streamable_http"
    assert only_cfg.is_http and not only_cfg.is_stdio
    assert not only_cfg.needs_trust

    shared = res.servers["shared"]
    assert shared.source == "project"
    assert shared.scope_label == "项目"
    assert shared.is_project and shared.is_stdio and shared.needs_trust
    assert shared.args == ("from_project.py",)
    # 项目级相对 cwd 相对于 workspace
    assert shared.cwd == (ws / "tools_dir").resolve()
    assert shared.is_tool_read_only("anything") is True
    assert shared.is_tool_allowed("read_doc") is True
    assert shared.is_tool_allowed("search") is False
    assert shared.is_tool_allowed("other") is False

    user_http = res.servers["user_http"]
    assert user_http.source == "user"
    assert user_http.transport == "sse"
    assert user_http.defer is True
    assert user_http.timeout == 45.0
    assert user_http.handshake_timeout == 8.0

    proj_http = res.servers["proj_http"]
    assert proj_http.source == "project"
    assert proj_http.transport == "streamable_http"
    assert proj_http.needs_trust is False
    assert proj_http.defer is False
    assert proj_http.handshake_timeout == 5.0
    assert proj_http.is_tool_read_only("get_item") is True
    assert proj_http.is_tool_read_only("delete_item") is False


def test_global_relative_cwd_resolves_against_home(tmp_path):
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    ws.mkdir()

    _write_json(
        home / "mcp.json",
        {"mcpServers": {"local": {"command": "python", "cwd": "servers/local"}}},
    )
    res = load_mcp_configs(workspace=ws, home=home)
    assert res.errors == []
    assert res.servers["local"].cwd == (home / "servers" / "local").resolve()
    assert res.servers["local"].needs_trust is False


def test_env_interpolation_priority_and_unset_warning(tmp_path, monkeypatch):
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    ws.mkdir()

    monkeypatch.setenv("MCP_PROC_TOKEN", "from-proc")
    monkeypatch.delenv("MCP_WS_TOKEN", raising=False)
    monkeypatch.delenv("MCP_HOME_TOKEN", raising=False)
    monkeypatch.delenv("MCP_MISSING", raising=False)
    monkeypatch.delenv("MCP_PORT", raising=False)

    (ws / ".env").write_text("MCP_PROC_TOKEN=ws-loses\nMCP_WS_TOKEN=from-ws\nMCP_PORT=8080\n", encoding="utf-8")
    (home / ".env").write_text("MCP_WS_TOKEN=home-loses\nMCP_HOME_TOKEN=from-home\n", encoding="utf-8")

    _write_json(
        ws / ".mimir" / "mcp.json",
        {
            "mcpServers": {
                "api": {
                    "url": "https://api.example.com:${MCP_PORT}/mcp",
                    "headers": {
                        "X-Proc": "Bearer ${MCP_PROC_TOKEN}",
                        "X-Ws": "${MCP_WS_TOKEN}",
                        "X-Home": "${MCP_HOME_TOKEN}",
                        "X-Default": "${MCP_MISSING:fallback}",
                        "X-Missing": "${MCP_MISSING}",
                    },
                },
                "runner": {
                    "command": "python",
                    "args": ["--port", "${MCP_PORT}", "--opt", "${MCP_MISSING:-none}"],
                    "env": {
                        "PORT": "${MCP_PORT}",
                        "TOKEN": "${MCP_HOME_TOKEN}",
                    },
                },
            }
        },
    )

    res = load_mcp_configs(workspace=ws, home=home)
    assert res.errors == []
    # 不污染 os.environ
    assert "MCP_WS_TOKEN" not in os.environ
    assert "MCP_HOME_TOKEN" not in os.environ

    api = res.servers["api"]
    assert api.url == "https://api.example.com:8080/mcp"
    assert api.headers == {
        "X-Proc": "Bearer from-proc",
        "X-Ws": "from-ws",
        "X-Home": "from-home",
        "X-Default": "fallback",
        "X-Missing": "",
    }
    runner = res.servers["runner"]
    assert runner.args == ("--port", "8080", "--opt", "none")
    # mcp.json 字符串插值保持字符串类型，不强转 int
    assert runner.env == {"PORT": "8080", "TOKEN": "from-home"}
    assert len(res.warnings) == 1
    assert "MCP_MISSING" in res.warnings[0]


def test_interpolate_explicit_empty_env_does_not_warn():
    missing: list[str] = []
    out = interpolate_mcp_string("v=${EMPTY}", lambda k: "" if k == "EMPTY" else None, missing=missing)
    assert out == "v="
    assert missing == []


def test_yaml_scalar_coerced_args_and_env_handled(tmp_path):
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    ws.mkdir()

    # 模拟 config.py 的 _interpolate 把 "${PORT:8080}" 还原为 int 8080
    res = load_mcp_configs(
        workspace=ws,
        home=home,
        config_servers={
            "demo": {
                "command": "python",
                "args": ["-p", 8080],
                "env": {"PORT": 8080},
            }
        },
    )
    assert res.errors == []
    assert res.servers["demo"].args == ("-p", "8080")
    assert res.servers["demo"].env == {"PORT": "8080"}


def test_invalid_configs_collected_without_crashing_and_override_drops_lower(tmp_path):
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    ws.mkdir()

    # 低优先级有效
    config_servers = {"s1": {"command": "python", "args": ["ok.py"]}}
    # 用户级 JSON 语法错误
    (home / "mcp.json").write_text("{bad json", encoding="utf-8")
    # 项目级包含一个覆盖 s1 的无效定义 + 多个校验失败项 + 一个有效项
    _write_json(
        ws / ".mimir" / "mcp.json",
        {
            "mcpServers": {
                "s1": {"command": "python", "url": "https://conflict.example.com"},
                "missing_both": {"enabled": True},
                "bad_url": {"url": "ftp://example.com/mcp"},
                "bad_transport": {"command": "python", "transport": "sse"},
                "bad_http_transport": {"url": "https://example.com", "transport": "stdio"},
                "bad_defer": {"command": "python", "defer": "sometimes"},
                "bad_timeout": {"command": "python", "timeout": 0},
                "bad_bool": {"command": "python", "read_only": "yes"},
                "bad_entry": "not-a-dict",
                "good": {"command": "python", "args": ["good.py"]},
            }
        },
    )

    res = load_mcp_configs(workspace=ws, home=home, config_servers=config_servers)
    # s1 被无效项目级配置覆盖后必须移除，绝不回退执行旧配置
    assert list(res.servers) == ["good"]
    assert any("JSON 语法错误" in e for e in res.errors)
    assert any("不能同时指定 command 和 url" in e for e in res.errors)
    assert any("必须指定 command（stdio）或 url（http/sse）" in e for e in res.errors)
    assert any("http:// 或 https://" in e for e in res.errors)
    assert any("transport 不能为 'sse'" in e for e in res.errors)
    assert any("transport 不能为 'stdio'" in e for e in res.errors)
    assert any('只能为 "auto"、true 或 false' in e for e in res.errors)
    assert any("必须大于 0" in e for e in res.errors)
    assert any("必须为布尔值" in e for e in res.errors)
    assert any("必须是对象/键值对" in e for e in res.errors)


def test_invalid_mcp_json_top_level_and_mcp_servers_type(tmp_path):
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    ws.mkdir()

    _write_json(home / "mcp.json", ["not", "an", "object"])
    _write_json(ws / ".mimir" / "mcp.json", {"mcpServers": ["bad"]})

    res = load_mcp_configs(workspace=ws, home=home)
    assert res.servers == {}
    assert any("顶层必须是 JSON 对象" in e for e in res.errors)
    assert any("mcpServers 必须是 JSON 对象" in e for e in res.errors)


def test_load_mcp_configs_for_settings_respects_enabled(tmp_path):
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    ws.mkdir()
    cfg = home / "config.yaml"
    cfg.write_text(
        "agent:\n  default_model: m1\nmodels:\n  m1:\n    model: gpt-x\n    api_key: sk\n"
        "mcp:\n  enabled: false\n  servers:\n    a:\n      command: python\n",
        encoding="utf-8",
    )
    settings = load_settings(cfg, workspace=ws)
    assert load_mcp_configs_for_settings(settings, home=home).servers == {}

    cfg.write_text(
        "agent:\n  default_model: m1\nmodels:\n  m1:\n    model: gpt-x\n    api_key: sk\n"
        "mcp:\n  enabled: true\n  servers:\n    a:\n      command: python\n",
        encoding="utf-8",
    )
    settings = load_settings(cfg, workspace=ws)
    res = load_mcp_configs_for_settings(settings, home=home)
    assert list(res.servers) == ["a"]


# ==================== 项目级 stdio 信任存储与确认测试 ====================


def _make_project_stdio(
    ws: Path,
    name: str = "local-tools",
    command: str = "python",
    args: tuple[str, ...] = ("-m", "server"),
    env: dict[str, str] | None = None,
    cwd: Path | None = None,
) -> McpServerSpec:
    return McpServerSpec(
        name=name,
        transport="stdio",
        source="project",
        source_path=ws / ".mimir" / "mcp.json",
        workspace=ws,
        command=command,
        args=args,
        env=dict(env or {}),
        cwd=cwd,
    )


def test_fingerprint_sensitivity_and_env_value_invariance(tmp_path):
    ws1 = tmp_path / "ws1"
    ws2 = tmp_path / "ws2"
    ws1.mkdir()
    ws2.mkdir()

    base = _make_project_stdio(ws1, env={"API_KEY": "secret-1", "MODE": "a"})
    same_keys_diff_val = _make_project_stdio(ws1, env={"MODE": "b", "API_KEY": "secret-2"})
    assert compute_server_fingerprint(base) == compute_server_fingerprint(same_keys_diff_val)

    # 任一关键维度变化都导致指纹改变
    variants = [
        _make_project_stdio(ws1, command="node", env={"API_KEY": "secret-1", "MODE": "a"}),
        _make_project_stdio(ws1, args=("-m", "evil"), env={"API_KEY": "secret-1", "MODE": "a"}),
        _make_project_stdio(ws1, env={"API_KEY": "secret-1", "MODE": "a", "EXTRA": "1"}),
        _make_project_stdio(ws1, cwd=ws1 / "sub", env={"API_KEY": "secret-1", "MODE": "a"}),
        _make_project_stdio(ws1, name="other-name", env={"API_KEY": "secret-1", "MODE": "a"}),
        _make_project_stdio(ws2, env={"API_KEY": "secret-1", "MODE": "a"}),
    ]
    base_fp = compute_server_fingerprint(base)
    for variant in variants:
        assert compute_server_fingerprint(variant) != base_fp


def test_trust_store_lifecycle_and_non_project_bypass(tmp_path):
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    ws.mkdir()

    store = McpTrustStore(home=home)
    assert store.path == (home / "data" / "trusted_mcp.json").resolve()

    # 全局 stdio 和项目级 HTTP 默认信任，且不写入 trusted_mcp.json
    global_stdio = McpServerSpec(name="g", transport="stdio", source="user", command="python")
    proj_http = McpServerSpec(name="h", transport="streamable_http", source="project", workspace=ws, url="https://a.com")
    assert store.is_trusted(global_stdio) is True
    assert store.is_trusted(proj_http) is True
    assert store.trust(global_stdio) == ""
    assert store.trust(proj_http) == ""
    assert not store.path.exists()

    # 项目级 stdio 初始未信任
    proj_stdio = _make_project_stdio(ws, args=("-m", "v1"), env={"TOKEN": "t1"})
    assert store.is_trusted(proj_stdio) is False

    fp = store.trust(proj_stdio)
    assert len(fp) == 64
    assert store.path.is_file()
    assert store.is_trusted(proj_stdio) is True
    assert len(store.list_trusted()) == 1

    # 文件中不保存环境变量的值，只保存键名
    raw_text = store.path.read_text(encoding="utf-8")
    assert "TOKEN" in raw_text
    assert "t1" not in raw_text

    # 命令参数被修改后，指纹立即失效
    tampered = _make_project_stdio(ws, args=("-m", "v2"), env={"TOKEN": "t1"})
    assert store.is_trusted(tampered) is False

    # 撤销信任
    assert store.revoke(proj_stdio) is True
    assert store.is_trusted(proj_stdio) is False
    assert store.revoke(proj_stdio) is False


def test_trust_store_corrupted_file_fails_closed(tmp_path):
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    ws.mkdir()

    store = McpTrustStore(home=home)
    store.path.parent.mkdir(parents=True, exist_ok=True)
    store.path.write_text("{corrupt", encoding="utf-8")

    spec = _make_project_stdio(ws)
    assert store.is_trusted(spec) is False
    assert store.list_trusted() == []


def test_resolve_server_trust_non_interactive_skips_with_warning(tmp_path):
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    ws.mkdir()

    store = McpTrustStore(home=home)
    proj_stdio = _make_project_stdio(ws, name="repo-mcp")
    global_stdio = McpServerSpec(name="global-mcp", transport="stdio", source="user", command="python")
    disabled_stdio = McpServerSpec(
        name="disabled-mcp", transport="stdio", source="project", workspace=ws, command="python", enabled=False
    )

    buf = StringIO()
    console = Console(file=buf, force_terminal=False, color_system=None)
    prompted = []
    res = resolve_server_trust(
        [proj_stdio, global_stdio, disabled_stdio],
        store,
        interactive=False,
        prompt_fn=lambda s: prompted.append(s.name) or True,
        console=console,
    )

    assert prompted == []
    assert [s.name for s in res.allowed] == ["global-mcp"]
    assert [s.name for s in res.untrusted] == ["repo-mcp"]
    assert len(res.warnings) == 1
    assert "repo-mcp" in res.warnings[0]
    assert "repo-mcp" in buf.getvalue()
    assert not store.is_trusted(proj_stdio)


def test_resolve_server_trust_interactive_approve_and_skip(tmp_path):
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    ws.mkdir()

    store = McpTrustStore(home=home)
    s_allow = _make_project_stdio(ws, name="allow-me", args=("run.py", "--safe"), env={"SECRET_KEY": "super-secret"})
    s_skip = _make_project_stdio(ws, name="skip-me", args=("other.py",))

    details = format_trust_details(s_allow)
    assert "allow-me" in details
    assert "python run.py --safe" in details
    assert "SECRET_KEY" in details
    assert "super-secret" not in details

    asked: list[str] = []
    buf = StringIO()
    console = Console(file=buf, force_terminal=False, color_system=None)

    def fake_choice(title: str, labels: list[str]) -> int:
        asked.append(title)
        assert labels == ["允许并记住当前配置", "本次跳过"]
        return 0 if "allow-me" in title else 1

    res1 = resolve_server_trust(
        [s_allow, s_skip],
        store,
        interactive=True,
        console=console,
        choice_fn=fake_choice,
    )
    assert [s.name for s in res1.allowed] == ["allow-me"]
    assert [s.name for s in res1.untrusted] == ["skip-me"]
    assert len(asked) == 2
    assert store.is_trusted(s_allow) is True
    assert store.is_trusted(s_skip) is False

    # 第二次：allow-me 已记住不再询问，skip-me 仍会询问
    asked.clear()
    res2 = resolve_server_trust(
        [s_allow, s_skip],
        store,
        interactive=True,
        console=console,
        choice_fn=fake_choice,
    )
    assert [s.name for s in res2.allowed] == ["allow-me"]
    assert [s.name for s in res2.untrusted] == ["skip-me"]
    assert len(asked) == 1
    assert "skip-me" in asked[0]


def test_prompt_trust_server_cancel_returns_false(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    spec = _make_project_stdio(ws, command="python", args=("my script.py",))
    assert spec.command_display == 'python "my script.py"'

    buf = StringIO()
    console = Console(file=buf, force_terminal=False, color_system=None)

    def cancel_choice(_title: str, _labels: list[str]) -> int:
        raise Cancelled

    assert prompt_trust_server(spec, console=console, choice_fn=cancel_choice) is False
    assert "my script.py" in buf.getvalue()


def test_build_env_lookup_uses_home_when_workspace_omitted(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.delenv("ONLY_IN_HOME_ENV", raising=False)
    (home / ".env").write_text("ONLY_IN_HOME_ENV=hello\n", encoding="utf-8")
    lookup = build_env_lookup(home=home)
    assert lookup("ONLY_IN_HOME_ENV") == "hello"
    assert lookup("NOT_DEFINED_ANYWHERE") is None
