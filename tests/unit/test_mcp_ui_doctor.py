"""/mcp 命令、MCP 审批框渲染与 mimir doctor MCP 检查单元测试。"""
from __future__ import annotations

import json
import sys
from io import StringIO
from types import SimpleNamespace

from rich.console import Console

from mimir.agent import AgentRuntime
from mimir.cli import AgentCLI, tool_call_text
from mimir.config import load_settings
from mimir.mcp.client import LATEST_PROTOCOL_VERSION, McpClient, McpServerInfo, McpToolInfo
from mimir.mcp.config import McpServerSpec, McpTrustStore
from mimir.mcp.tools import McpManager
from mimir.mcp.transport import JsonRpcTransport, McpTransportError
from mimir.mcp.ui import format_mcp_approval_args, handle_mcp_command, render_mcp_status, render_mcp_tools
from mimir.onboarding import check_mcp, run_doctor
from mimir.tools.context import ToolContext
from tests.fakes import ScriptedChatModel


class _FakeTransport(JsonRpcTransport):
    def __init__(self, handler, *, stderr_text: str = "") -> None:
        super().__init__(default_timeout=5.0)
        self._handler = handler
        self._stderr = stderr_text
        self.closed = False

    def start(self, *, timeout=None, cancel_event=None) -> None:
        return None

    def request(self, method: str, params=None, *, timeout=None, cancel_event=None):
        return self._handler(method, params or {})

    def notify(self, method: str, params=None) -> None:
        return None

    def close(self) -> None:
        self.closed = True

    def stderr_tail(self, max_chars: int = 2000) -> str:
        return self._stderr[-max_chars:]


def _make_console() -> tuple[Console, StringIO]:
    buf = StringIO()
    return Console(file=buf, force_terminal=False, color_system=None, width=160), buf


def _fake_client(tools: list[McpToolInfo], *, resources: bool = False) -> tuple[McpClient, McpServerInfo]:
    def handler(method: str, _params: dict):
        if method == "initialize":
            caps = {"tools": {}}
            if resources:
                caps["resources"] = {}
            return {
                "protocolVersion": LATEST_PROTOCOL_VERSION,
                "serverInfo": {"name": "demo", "version": "1.0"},
                "capabilities": caps,
            }
        if method == "tools/list":
            return {
                "tools": [
                    {"name": t.name, "description": t.description, "inputSchema": t.input_schema}
                    for t in tools
                ]
            }
        return {}

    c = McpClient(_FakeTransport(handler))
    return c, c.initialize()


# ==================== 1. MCP 审批框与工具调用摘要 ====================


def test_format_mcp_approval_args_and_tool_call_text():
    console, buf = _make_console()

    # mcp_call 格式化
    r_call = format_mcp_approval_args(
        "mcp_call",
        {"server": "github", "tool": "create_issue", "arguments": {"title": "bug"}},
    )
    assert r_call is not None
    console.print(r_call)
    out = buf.getvalue()
    assert "MCP 服务：github" in out
    assert "工具：create_issue" in out
    assert '"title": "bug"' in out

    # 直绑工具格式化
    buf.truncate(0)
    buf.seek(0)
    r_direct = format_mcp_approval_args(
        "mcp__github__create_issue",
        {"repo": "mimir"},
        tool_meta={"mcp_direct": True, "mcp_server": "github", "mcp_tool": "create_issue"},
    )
    assert r_direct is not None
    console.print(r_direct)
    out2 = buf.getvalue()
    assert "MCP 服务：github" in out2
    assert "工具：create_issue" in out2
    assert '"repo": "mimir"' in out2

    # mcp_read_resource 格式化
    buf.truncate(0)
    buf.seek(0)
    r_res = format_mcp_approval_args("mcp_read_resource", {"server": "docs", "uri": "doc://spec"})
    assert r_res is not None
    console.print(r_res)
    assert "资源 URI：doc://spec" in buf.getvalue()

    # 非 MCP 工具返回 None
    assert format_mcp_approval_args("run_shell", {"command": "ls"}) is None

    # tool_call_text 摘要
    assert "docs/get_doc" in tool_call_text(
        {"name": "mcp_call", "args": {"server": "docs", "tool": "get_doc"}}
    ).plain
    assert "docs/get_doc" in tool_call_text(
        {"name": "mcp_inspect", "args": {"server": "docs", "tool": "get_doc"}}
    ).plain
    assert "docs" in tool_call_text({"name": "mcp_list_resources", "args": {"server": "docs"}}).plain
    assert "docs: doc://a" in tool_call_text(
        {"name": "mcp_read_resource", "args": {"server": "docs", "uri": "doc://a"}}
    ).plain


# ==================== 2. /mcp status | tools | reconnect ====================


def test_render_mcp_status_tools_and_reconnect_cli(tmp_path, monkeypatch):
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    ws.mkdir()
    monkeypatch.setenv("MIMIR_HOME", str(home))

    # 项目级 stdio（初始未信任）+ 全局连接失败 + 全局正常
    (ws / ".mimir").mkdir()
    (ws / ".mimir" / "mcp.json").write_text(
        json.dumps({"mcpServers": {"proj": {"command": "python", "args": ["p.py"], "read_only": True}}}),
        encoding="utf-8",
    )
    cfg = home / "config.yaml"
    cfg.write_text(
        """
agent:
  default_model: fake
  project:
    git_status: false
models:
  fake:
    provider: openai
    model: fake-model
    api_key: sk-fake
mcp:
  enabled: true
  servers:
    ok_srv:
      command: python
      read_only_tools: ["search"]
    bad_srv:
      command: python
    off_srv:
      command: python
      enabled: false
""",
        encoding="utf-8",
    )

    def connector(spec: McpServerSpec):
        if spec.name == "bad_srv":
            raise McpTransportError("dial failed")
        if spec.name == "proj":
            return _fake_client([McpToolInfo(name="proj_read", description="项目读工具")])
        return _fake_client(
            [
                McpToolInfo(name="search", description="搜索"),
                McpToolInfo(name="mutate", description="修改"),
            ],
            resources=True,
        )

    monkeypatch.setattr("mimir.agent.create_llm", lambda *a, **kw: ScriptedChatModel(script=[]))
    settings = load_settings(cfg, workspace=ws)
    rt = AgentRuntime(settings, mcp_connector=connector)
    try:
        console, buf = _make_console()
        cli = AgentCLI(rt, console)

        # 补全词包含 /mcp 子命令与服务名
        words = cli.completion_words()
        assert "/mcp" in words
        assert "/mcp status" in words
        assert "/mcp tools ok_srv" in words
        assert "/mcp reconnect proj" in words

        # /mcp status
        cli.handle_command("/mcp")
        out = buf.getvalue()
        assert "ok_srv" in out and "已连接" in out
        assert "bad_srv" in out and "连接失败" in out
        assert "proj" in out and "未信任" in out
        assert "off_srv" in out and "已禁用" in out

        # /mcp tools
        buf.truncate(0)
        buf.seek(0)
        cli.handle_command("/mcp tools ok_srv")
        out_tools = buf.getvalue()
        assert "mcp__ok_srv__search" in out_tools
        assert "mcp__ok_srv__mutate" in out_tools

        # /mcp tools 不存在服务
        buf.truncate(0)
        buf.seek(0)
        cli.handle_command("/mcp tools nope")
        assert "未找到 MCP 服务" in buf.getvalue()

        # /mcp reconnect proj 触发交互信任确认并刷新工具绑定
        prompted: list[str] = []
        cli.mcp_prompt_fn = lambda spec: prompted.append(spec.name) or True
        buf.truncate(0)
        buf.seek(0)
        cli.handle_command("/mcp reconnect proj")
        assert prompted == ["proj"]
        assert "已完成 MCP 重连并刷新工具绑定" in buf.getvalue()
        assert any(t.name == "mcp__proj__proj_read" for t in rt.tools)

        # approval_panel 使用 approval_key 作为标题并渲染 MCP 详情
        panel = cli.approval_panel({
            "type": "approval",
            "tool": "mcp_call",
            "approval_key": "mcp__ok_srv__mutate",
            "args": {"server": "ok_srv", "tool": "mutate", "arguments": {"id": 7}},
        })
        buf.truncate(0)
        buf.seek(0)
        console.print(panel)
        panel_out = buf.getvalue()
        assert "mcp__ok_srv__mutate" in panel_out
        assert "MCP 服务：ok_srv" in panel_out
        assert "工具：mutate" in panel_out

        # 非法子命令打印用法
        buf.truncate(0)
        buf.seek(0)
        cli.handle_command("/mcp bogus arg1 arg2")
        assert "用法：/mcp" in buf.getvalue()
    finally:
        rt.close()


def test_render_mcp_disabled_and_empty(tmp_path):
    console, buf = _make_console()
    mgr_disabled = McpManager(workspace=tmp_path, home=tmp_path, tool_ctx=ToolContext(), enabled=False)
    render_mcp_status(mgr_disabled, console)
    assert "已禁用" in buf.getvalue()
    buf.truncate(0)
    buf.seek(0)
    render_mcp_tools(mgr_disabled, console)
    assert "已禁用" in buf.getvalue()
    buf.truncate(0)
    buf.seek(0)
    handle_mcp_command(SimpleNamespace(mcp=mgr_disabled), "reconnect", console)
    assert "无法重连" in buf.getvalue()

    buf.truncate(0)
    buf.seek(0)
    mgr_empty = McpManager(workspace=tmp_path, home=tmp_path, tool_ctx=ToolContext(), enabled=True)
    render_mcp_status(mgr_empty, console)
    assert "未配置任何 MCP 服务" in buf.getvalue()


# ==================== 3. mimir doctor MCP 检查 ====================


def test_check_mcp_unconfigured_disabled_and_syntax_error(tmp_path):
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    ws.mkdir()

    status, detail, problems = check_mcp(None, workspace=ws, home=home, offline=True)
    assert status == "·"
    assert "未配置" in detail
    assert problems == 0

    # 配置语法错误标 ✗ 计入问题数
    (ws / ".mimir").mkdir()
    (ws / ".mimir" / "mcp.json").write_text("{bad json", encoding="utf-8")
    status, detail, problems = check_mcp(None, workspace=ws, home=home, offline=True)
    assert status == "✗"
    assert "配置错误" in detail
    assert problems == 1


def test_check_mcp_offline_checks_stdio_command_and_online_handshakes(tmp_path):
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    ws.mkdir()

    # 离线模式：存在的命令通过，缺失的命令报 ✗
    (home / "mcp.json").write_text(
        json.dumps({"mcpServers": {"missing": {"command": "definitely-missing-mcp-cmd-xyz"}}}),
        encoding="utf-8",
    )
    status, detail, problems = check_mcp(None, workspace=ws, home=home, offline=True)
    assert status == "✗"
    assert "missing" in detail
    assert problems == 1

    (home / "mcp.json").write_text(
        json.dumps({"mcpServers": {"py": {"command": sys.executable, "args": ["-V"]}}}),
        encoding="utf-8",
    )
    status, detail, problems = check_mcp(None, workspace=ws, home=home, offline=True)
    assert status == "✓"
    assert "已配置 1 个服务" in detail
    assert problems == 0

    # 在线模式：握手 + tools/list 成功，客户端被关闭
    created_clients: list[McpClient] = []

    def ok_connector(_spec: McpServerSpec):
        c, info = _fake_client([McpToolInfo(name="a"), McpToolInfo(name="b")])
        created_clients.append(c)
        return c, info

    status, detail, problems = check_mcp(None, workspace=ws, home=home, offline=False, connector=ok_connector)
    assert status == "✓"
    assert "已连接 1 个服务 · 共 2 个工具" in detail
    assert problems == 0
    assert created_clients[0].transport.closed is True

    # 在线模式：握手失败标 ✗ 并带错误摘要
    def fail_connector(_spec: McpServerSpec):
        raise McpTransportError("handshake timeout; stderr: boom-err")

    status, detail, problems = check_mcp(None, workspace=ws, home=home, offline=False, connector=fail_connector)
    assert status == "✗"
    assert "boom-err" in detail
    assert problems == 1


def test_check_mcp_online_skips_untrusted_project_stdio(tmp_path):
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    (ws / ".mimir").mkdir(parents=True)
    (ws / ".mimir" / "mcp.json").write_text(
        json.dumps({"mcpServers": {"repo_srv": {"command": sys.executable, "args": ["x.py"]}}}),
        encoding="utf-8",
    )

    called = []
    status, detail, problems = check_mcp(
        None,
        workspace=ws,
        home=home,
        offline=False,
        connector=lambda s: called.append(s.name) or _fake_client([]),
    )
    assert called == []
    assert status == "!"
    assert "repo_srv" in detail
    assert problems == 0

    # 信任后在线模式即可握手
    spec = McpServerSpec(
        name="repo_srv",
        transport="stdio",
        source="project",
        workspace=ws,
        command=sys.executable,
        args=("x.py",),
    )
    McpTrustStore(home=home).trust(spec)
    status2, detail2, problems2 = check_mcp(
        None,
        workspace=ws,
        home=home,
        offline=False,
        connector=lambda s: called.append(s.name) or _fake_client([McpToolInfo(name="t1")]),
    )
    assert called == ["repo_srv"]
    assert status2 == "✓"
    assert "共 1 个工具" in detail2
    assert problems2 == 0


def test_run_doctor_includes_mcp_line(tmp_path, monkeypatch):
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    ws.mkdir()
    monkeypatch.setenv("MIMIR_HOME", str(home))
    monkeypatch.chdir(ws)

    console, buf = _make_console()
    run_doctor(console, offline=True)
    output = buf.getvalue()
    assert "MCP" in output
    assert "未配置" in output
