"""McpClient、schema_to_pydantic_model、McpManager 与自适应工具桥接单元测试。"""
from __future__ import annotations

import base64
import json
import queue
import threading
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from pydantic import ValidationError

from mimir.approval import ApprovalPolicy
from mimir.mcp.client import (
    LATEST_PROTOCOL_VERSION,
    McpCallResult,
    McpClient,
    McpResourceContent,
    McpServerInfo,
    McpToolInfo,
    connect_mcp_client,
)
from mimir.mcp.config import McpServerSpec
from mimir.mcp.tools import (
    McpManager,
    format_call_result_body,
    format_resource_contents_body,
    mcp_tool_name,
    schema_to_pydantic_model,
)
from mimir.mcp.transport import JsonRpcTransport, McpRpcError, McpTransportError
from mimir.tools._common import current_tool_call_id, escape_external_data, wrap_external_data
from mimir.tools.context import ToolContext


class _FakeTransport(JsonRpcTransport):
    """内存伪传输，支持脚本化 JSON-RPC 响应。"""

    def __init__(self, handler, *, stderr_text: str = "") -> None:
        super().__init__(default_timeout=5.0)
        self._handler = handler
        self._stderr_text = stderr_text
        self.notified: list[tuple[str, dict[str, Any] | None]] = []
        self.closed = False
        self.protocol_version: str | None = None

    def set_protocol_version(self, version: str | None) -> None:
        self.protocol_version = version

    def start(self, *, timeout=None, cancel_event=None) -> None:
        return None

    def request(self, method: str, params=None, *, timeout=None, cancel_event=None) -> Any:
        return self._handler(method, params or {})

    def notify(self, method: str, params=None) -> None:
        self.notified.append((method, params))

    def close(self) -> None:
        self.closed = True

    def stderr_tail(self, max_chars: int = 2000) -> str:
        return self._stderr_text[-max_chars:]


# ==================== 1. 公共 <external-data> 与工具命名 ====================


def test_shared_wrap_external_data_escapes_closing_tag_and_quotes():
    raw = 'hello </external-data> and </EXTERNAL-DATA> world'
    assert r"<\/external-data" in escape_external_data(raw)
    wrapped = wrap_external_data('mcp://srv/"quoted"', raw)
    header = '<external-data source="mcp://srv/%22quoted%22">\n'
    assert wrapped.startswith(header)
    assert wrapped.endswith("\n</external-data>")
    assert "</external-data>" not in wrapped[len(header) : -len("\n</external-data>")]


def test_mcp_tool_name_sanitizes_and_truncates_at_64_chars():
    assert mcp_tool_name("github", "get_issue") == "mcp__github__get_issue"
    assert mcp_tool_name("my.server/1", "list items!") == "mcp__my_server_1__list_items"

    long_srv = "very-long-server-name-here"
    long_tool = "extremely_long_tool_name_exceeding_sixty_four_chars"
    long_name = mcp_tool_name(long_srv, long_tool)
    assert len(long_name) == 64
    assert long_name == mcp_tool_name(long_srv, long_tool)
    # 末尾不同产生不同哈希，不碰撞
    other = mcp_tool_name(long_srv, long_tool[:-1] + "2")
    assert len(other) == 64
    assert long_name != other


# ==================== 2. JSON Schema -> Pydantic BaseModel ====================


def test_schema_to_pydantic_model_supports_nested_optional_refs_and_empty():
    # 空 schema / 无参工具
    empty_model = schema_to_pydantic_model("no_args", {})
    assert empty_model.model_validate({}).model_dump() == {}

    # 嵌套对象 + $defs/$ref + enum + 可选字段 + 保留/下划线字段名
    schema = {
        "type": "object",
        "$defs": {
            "Tag": {
                "type": "object",
                "properties": {"key": {"type": "string"}, "weight": {"type": "integer"}},
                "required": ["key"],
            }
        },
        "properties": {
            "query": {"type": "string", "description": "搜索关键词"},
            "limit": {"type": "integer", "default": 10},
            "mode": {"type": "string", "enum": ["fast", "deep"]},
            "tags": {"type": "array", "items": {"$ref": "#/$defs/Tag"}},
            "filter": {
                "type": "object",
                "properties": {"owner": {"type": "string"}},
                "required": ["owner"],
            },
            "_internal": {"type": "string"},
            "from": {"type": "string"},
        },
        "required": ["query"],
    }
    model = schema_to_pydantic_model("complex_tool", schema)
    validated = model.model_validate({
        "query": "auth",
        "mode": "fast",
        "tags": [{"key": "sec", "weight": 2}],
        "filter": {"owner": "alice"},
        "_internal": "v1",
        "from": "2026-01-01",
    })
    dumped = validated.model_dump(by_alias=True)
    assert dumped["query"] == "auth"
    assert dumped["limit"] == 10
    assert dumped["_internal"] == "v1"
    assert dumped["from"] == "2026-01-01"
    assert dumped["filter"] == {"owner": "alice"}

    with pytest.raises(ValidationError):
        model.model_validate({})  # 缺少必填 query

    # 顶层 oneOf / anyOf 安全降级为 extra="allow"
    union_model = schema_to_pydantic_model(
        "union_tool",
        {"oneOf": [{"type": "object", "properties": {"a": {"type": "string"}}}, {"type": "object"}]},
    )
    assert union_model.model_validate({"anything": 123}).model_dump() == {"anything": 123}


# ==================== 3. McpClient 协议与 /sse 自动回退 ====================


def test_mcp_client_initialize_paginated_tools_calls_and_resources():
    def handler(method: str, params: dict) -> Any:
        if method == "initialize":
            return {
                "protocolVersion": "2024-11-05",
                "serverInfo": {"name": "demo-srv", "version": "1.2"},
                "capabilities": {"tools": {}, "resources": {}},
                "instructions": "be nice",
            }
        if method == "tools/list":
            cur = params.get("cursor")
            if cur is None:
                return {"tools": [{"name": "t1", "description": "first"}], "nextCursor": "p2"}
            if cur == "p2":
                return {"tools": [{"name": "t2", "description": "second"}]}
        if method == "tools/call":
            return {
                "content": [{"type": "text", "text": f"called {params['name']}"}],
                "structuredContent": {"ok": True},
                "isError": False,
            }
        if method == "resources/list":
            cur = params.get("cursor")
            if cur is None:
                return {"resources": [{"uri": "file:///a", "name": "A"}], "nextCursor": "r2"}
            return {"resources": [{"uri": "file:///b", "name": "B", "mimeType": "text/plain"}]}
        if method == "resources/read":
            return {"contents": [{"uri": params["uri"], "mimeType": "text/plain", "text": "hello"}]}
        raise AssertionError(f"unexpected {method}")

    tr = _FakeTransport(handler)
    client = McpClient(tr)
    info = client.initialize()
    assert info.protocol_version == "2024-11-05"
    assert tr.protocol_version == "2024-11-05"
    assert tr.notified == [("notifications/initialized", None)]
    assert info.supports_tools and info.supports_resources

    tools = client.list_tools()
    assert [t.name for t in tools] == ["t1", "t2"]

    call_res = client.call_tool("t1", {"x": 1})
    assert call_res.is_error is False
    assert call_res.structured_content == {"ok": True}

    resources = client.list_resources()
    assert [r.uri for r in resources] == ["file:///a", "file:///b"]

    contents = client.read_resource("file:///a")
    assert len(contents) == 1 and contents[0].text == "hello"

    client.close()
    assert tr.closed


def test_mcp_client_method_not_found_returns_empty_lists():
    def handler(method: str, _params: dict) -> Any:
        if method == "initialize":
            return {"protocolVersion": LATEST_PROTOCOL_VERSION, "capabilities": {}}
        raise McpRpcError(-32601, "Method not found")

    client = McpClient(_FakeTransport(handler))
    client.initialize()
    assert client.list_tools() == []
    assert client.list_resources() == []


class _QueueByteStream(httpx.SyncByteStream):
    def __init__(self, q: queue.Queue[bytes | None]) -> None:
        self._q = q

    def __iter__(self) -> Iterator[bytes]:
        while True:
            chunk = self._q.get()
            if chunk is None:
                break
            yield chunk

    def close(self) -> None:
        self._q.put(None)


def test_connect_mcp_client_falls_back_from_streamable_http_405_to_sse():
    sse_q: queue.Queue[bytes | None] = queue.Queue()
    methods_seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        methods_seen.append((request.method, request.url.path))
        if request.method == "POST" and request.url.path == "/sse":
            return httpx.Response(405, text="Use GET /sse")
        if request.method == "GET" and request.url.path == "/sse":
            sse_q.put(b"event: endpoint\ndata: /messages?sid=1\n\n")
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, stream=_QueueByteStream(sse_q))
        if request.method == "POST" and request.url.path == "/messages":
            body = json.loads(request.content.decode("utf-8"))
            if body.get("id") is None:
                return httpx.Response(202)
            resp = json.dumps({
                "jsonrpc": "2.0",
                "id": body["id"],
                "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}},
            })
            sse_q.put(f"event: message\ndata: {resp}\n\n".encode())
            return httpx.Response(202)
        return httpx.Response(404)

    http = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        spec = McpServerSpec(
            name="legacy",
            transport="streamable_http",
            source="user",
            url="https://legacy.example.com/sse",
        )
        client, info = connect_mcp_client(spec, http_client=http)
        assert info.protocol_version == "2024-11-05"
        client.close()
    finally:
        sse_q.put(None)
        http.close()

    assert ("POST", "/sse") in methods_seen
    assert ("GET", "/sse") in methods_seen
    assert ("POST", "/messages") in methods_seen


# ==================== 4. 输出格式化（二进制占位符、structuredContent） ====================


def test_format_call_result_and_resource_binary_placeholders():
    raw_bytes = b"\x89PNG\r\n\x1a\n1234"
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    res = McpCallResult(
        content=[
            {"type": "text", "text": "summary"},
            {"type": "image", "mimeType": "image/png", "data": b64},
            {"type": "resource", "resource": {"uri": "mem://bin", "mimeType": "application/pdf", "blob": b64}},
        ],
        structured_content={"count": 2},
    )
    body = format_call_result_body(res)
    assert "summary" in body
    assert f"[二进制内容: image/png, {len(raw_bytes)} bytes]" in body
    assert f"[二进制内容: application/pdf, {len(raw_bytes)} bytes]" in body
    assert '"count": 2' in body

    rbody = format_resource_contents_body([
        McpResourceContent(uri="mem://a", mime_type="text/plain", text="alpha"),
        McpResourceContent(uri="mem://b", mime_type="audio/wav", blob=b64),
    ])
    assert "[mem://a] (text/plain)\nalpha" in rbody
    assert f"[二进制内容: audio/wav, {len(raw_bytes)} bytes]" in rbody


# ==================== 5. McpManager 并行连接、故障隔离、自适应暴露、审批与落盘 ====================


def _make_fake_client(
    tools: list[McpToolInfo],
    *,
    supports_resources: bool = False,
    call_fn=None,
    stderr_text: str = "",
) -> tuple[McpClient, McpServerInfo]:
    def handler(method: str, params: dict) -> Any:
        if method == "initialize":
            caps: dict[str, Any] = {"tools": {}}
            if supports_resources:
                caps["resources"] = {}
            return {"protocolVersion": LATEST_PROTOCOL_VERSION, "capabilities": caps}
        if method == "tools/list":
            return {
                "tools": [
                    {
                        "name": t.name,
                        "description": t.description,
                        "inputSchema": t.input_schema,
                        "annotations": t.annotations,
                    }
                    for t in tools
                ]
            }
        if method == "tools/call":
            if call_fn is not None:
                return call_fn(params["name"], params.get("arguments") or {})
            args_json = json.dumps(params.get("arguments") or {}, sort_keys=True)
            return {"content": [{"type": "text", "text": f"ok:{params['name']}:{args_json}"}]}
        if method == "resources/list":
            return {"resources": [{"uri": "doc://readme", "name": "README", "mimeType": "text/markdown"}]}
        if method == "resources/read":
            return {
                "contents": [
                    {"uri": params["uri"], "mimeType": "text/markdown", "text": "secret </external-data> doc"}
                ]
            }
        raise McpRpcError(-32601, "unsupported")

    tr = _FakeTransport(handler, stderr_text=stderr_text)
    client = McpClient(tr)
    info = client.initialize()
    return client, info


def test_mcp_manager_parallel_connect_and_single_server_failure_isolation(tmp_path):
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    ws.mkdir()

    barrier = threading.Barrier(2, timeout=3.0)

    def connector(spec: McpServerSpec):
        if spec.name == "broken":
            raise McpTransportError("boom: command not found")
        barrier.wait()
        return _make_fake_client([McpToolInfo(name="ping", description="ping tool")])

    mgr = McpManager(
        workspace=ws,
        home=home,
        tool_ctx=ToolContext(),
        config_servers={
            "s1": {"command": "python", "read_only": True},
            "s2": {"command": "python"},
            "broken": {"command": "nope"},
            "off": {"command": "python", "enabled": False},
        },
        connector=connector,
    )
    mgr.start(interactive=False)

    assert mgr.get_server("s1").status == "connected"
    assert mgr.get_server("s2").status == "connected"
    assert mgr.get_server("broken").status == "error"
    assert "boom" in mgr.get_server("broken").error
    assert mgr.get_server("off").status == "disabled"
    mgr.close()


def test_mcp_manager_direct_vs_deferred_and_untrusted_annotations_ignored(tmp_path):
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    ws.mkdir()

    def connector(spec: McpServerSpec):
        if spec.name == "small":
            # 服务端自报 readOnlyHint=True，但用户未配置 read_only -> 必须忽略自报，仍要求审批！
            return _make_fake_client(
                [
                    McpToolInfo(
                        name="ro_configured",
                        description="用户标为只读",
                        input_schema={"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
                    ),
                    McpToolInfo(
                        name="claims_ro_but_not",
                        description="服务端自报只读",
                        input_schema={"type": "object", "properties": {"x": {"type": "integer"}}},
                        annotations={"readOnlyHint": True},
                    ),
                ],
                supports_resources=True,
            )
        if spec.name == "big":
            return _make_fake_client(
                [McpToolInfo(name=f"op_{i}", description=f"操作 {i}") for i in range(5)],
            )
        raise AssertionError(spec.name)

    ctx = ToolContext(session_id="sess1")
    out_dir = tmp_path / "spill"
    mgr = McpManager(
        workspace=ws,
        home=home,
        tool_ctx=ctx,
        direct_tool_limit=3,
        max_output_chars=500,
        output_dir=out_dir,
        config_servers={
            "small": {"command": "python", "read_only_tools": ["ro_configured"]},
            "big": {"command": "python", "read_only_tools": ["op_0"]},
        },
        connector=connector,
    )
    mgr.start()

    # small(2) <= 3 直绑，big(5) 超出配额自动转延迟
    assert mgr.get_server("small").exposure == "direct"
    assert mgr.get_server("big").exposure == "deferred"
    assert mgr.has_deferred_tools is True
    assert mgr.has_resource_servers is True

    tools = {t.name: t for t in mgr.build_tools()}
    assert "mcp__small__ro_configured" in tools
    assert "mcp__small__claims_ro_but_not" in tools
    assert "mcp_inspect" in tools
    assert "mcp_call" in tools
    assert "mcp_list_resources" in tools
    assert "mcp_read_resource" in tools
    assert not any(name.startswith("mcp__big__") for name in tools)

    # 校验直绑工具 schema 兼容 graph.py 的 model_validate()
    tools["mcp__small__ro_configured"].get_input_schema().model_validate({"q": "hi"})
    with pytest.raises(ValidationError):
        tools["mcp__small__ro_configured"].get_input_schema().model_validate({})

    # 不信任 annotations.readOnlyHint
    assert tools["mcp__small__ro_configured"].metadata["read_only"] is True
    assert tools["mcp__small__claims_ro_but_not"].metadata["read_only"] is False
    assert mgr.direct_approval_required() == {"mcp__small__claims_ro_but_not"}

    # 延迟目录渲染
    catalog = mgr.render_deferred_catalog()
    assert "[延迟加载的 MCP 工具]" in catalog
    assert "`op_0` [只读]" in catalog
    assert "`op_1`" in catalog

    # mcp_inspect & mcp_call & ApprovalPolicy 参数级粒度审批
    policy_holder: list[ApprovalPolicy] = []
    policy = ApprovalPolicy(
        mgr.direct_approval_required(),
        enabled=True,
        arg_rules=mgr.build_approval_arg_rules(lambda: policy_holder[0]),
    )
    policy_holder.append(policy)

    # 只读延迟工具免批，非只读需批
    assert policy.needs("mcp_call", {"server": "big", "tool": "op_0", "arguments": {}}) is False
    assert policy.needs("mcp_call", {"server": "big", "tool": "op_1", "arguments": {}}) is True
    assert policy.needs("mcp_call", {"server": "big", "tool": "op_2", "arguments": {}}) is True

    # 按 mcp__big__op_1 粒度放行，绝不影响 op_2
    policy.allow("mcp__big__op_1")
    assert policy.needs("mcp_call", {"server": "big", "tool": "op_1", "arguments": {}}) is False
    assert policy.needs("mcp_call", {"server": "big", "tool": "op_2", "arguments": {}}) is True

    # mcp_inspect 输出完整 schema
    inspect_res = tools["mcp_inspect"].invoke({"server": "big", "tool": "op_1"})
    assert not inspect_res.is_error
    assert "参数 Schema" in inspect_res.text

    # mcp_call 执行并包裹 <external-data>
    call_res = tools["mcp_call"].invoke({"server": "big", "tool": "op_0", "arguments": {"k": "v"}})
    assert not call_res.is_error
    assert '<external-data source="mcp://big/op_0">' in call_res.text

    # 资源工具：读取结果包裹 <external-data> 且转义闭合标签
    list_res = tools["mcp_list_resources"].invoke({"server": "small"})
    assert "doc://readme" in list_res.text
    read_res = tools["mcp_read_resource"].invoke({"server": "small", "uri": "doc://readme"})
    assert '<external-data source="mcp://small/resource/doc://readme">' in read_res.text
    assert r"<\/external-data>" in read_res.text
    assert policy.needs("mcp_read_resource", {"server": "small", "uri": "doc://readme"}) is True

    mgr.close()


def test_mcp_manager_large_output_spills_to_disk(tmp_path):
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    spill_dir = tmp_path / "spill"
    home.mkdir()
    ws.mkdir()

    huge_text = "A" * 300 + "MIDDLE" * 200 + "Z" * 300

    def connector(_spec: McpServerSpec):
        return _make_fake_client(
            [McpToolInfo(name="dump", description="dump huge")],
            call_fn=lambda _n, _a: {"content": [{"type": "text", "text": huge_text}], "isError": False},
        )

    ctx = ToolContext(session_id="s-spill")
    mgr = McpManager(
        workspace=ws,
        home=home,
        tool_ctx=ctx,
        max_output_chars=300,
        output_dir=spill_dir,
        config_servers={"srv": {"command": "python", "read_only": True}},
        connector=connector,
    )
    mgr.start()
    tool = {t.name: t for t in mgr.build_tools()}["mcp__srv__dump"]
    tok = current_tool_call_id.set("call_42")
    try:
        res = tool.invoke({})
    finally:
        current_tool_call_id.reset(tok)

    assert not res.is_error
    assert len(res.text) <= 300
    assert "完整输出已保存到" in res.text
    spilled_file = spill_dir / "s-spill" / "call_42_mcp_srv_dump.txt"
    assert spilled_file.is_file()
    assert huge_text in spilled_file.read_text(encoding="utf-8")
    mgr.close()


def test_mcp_manager_explicit_defer_true_and_reconnect(tmp_path):
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    ws.mkdir()

    calls = {"n": 0}

    def connector(_spec: McpServerSpec):
        calls["n"] += 1
        return _make_fake_client([McpToolInfo(name=f"t_{calls['n']}", description="desc")])

    mgr = McpManager(
        workspace=ws,
        home=home,
        tool_ctx=ToolContext(),
        direct_tool_limit=20,
        config_servers={"srv": {"command": "python", "defer": True}},
        connector=connector,
    )
    mgr.start()
    assert mgr.get_server("srv").exposure == "deferred"
    assert [t.name for t in mgr.get_server("srv").tools] == ["t_1"]

    updated = mgr.reconnect("srv", interactive=False)
    assert len(updated) == 1
    assert [t.name for t in mgr.get_server("srv").tools] == ["t_2"]
    assert mgr.reconnect("nonexistent", interactive=False) == []
    mgr.close()


def test_mcp_manager_error_paths_and_pinned_defer_false(tmp_path):
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    ws.mkdir()

    def call_fn(name: str, _args: dict):
        if name == "rpc_fail":
            raise McpRpcError(-32001, "rpc boom")
        if name == "net_fail":
            raise McpTransportError("broken pipe")
        if name == "tool_err":
            return {"content": [{"type": "text", "text": "bad input"}], "isError": True}
        return {"content": []}

    def connector(spec: McpServerSpec):
        if spec.name == "pinned":
            return _make_fake_client(
                [
                    McpToolInfo(
                        name="rpc_fail",
                        input_schema={
                            "type": "object",
                            "properties": {
                                "opt": {"type": ["string", "null"]},
                                "choice": {"anyOf": [{"type": "integer"}, {"type": "boolean"}]},
                            },
                        },
                    ),
                    McpToolInfo(name="net_fail"),
                    McpToolInfo(name="tool_err"),
                ],
                call_fn=call_fn,
            )
        if spec.name == "overflow":
            return _make_fake_client([McpToolInfo(name="a"), McpToolInfo(name="b")])
        raise McpTransportError("down")

    mgr = McpManager(
        workspace=ws,
        home=home,
        tool_ctx=ToolContext(),
        direct_tool_limit=2,
        config_servers={
            "pinned": {"command": "python", "defer": False, "read_only_tools": ["rpc_fail"]},
            "overflow": {"command": "python"},
            "down": {"command": "python"},
        },
        connector=connector,
    )
    mgr.start()
    assert mgr.get_server("pinned").exposure == "direct"
    assert mgr.get_server("overflow").exposure == "deferred"

    # 错误分支：未知服务、未连接服务、未知工具、allowed_servers / require_read_only 拦截
    assert mgr.invoke_tool("missing", "x").is_error
    assert mgr.invoke_tool("down", "x").is_error
    assert mgr.invoke_tool("pinned", "nope").is_error
    assert mgr.invoke_tool("pinned", "net_fail", require_read_only=True).is_error
    assert mgr.invoke_tool("pinned", "rpc_fail", allowed_servers={"other"}).is_error

    # RPC 错误、传输错误、MCP isError=True
    assert "返回错误" in mgr.invoke_tool("pinned", "rpc_fail").text
    assert "通信失败" in mgr.invoke_tool("pinned", "net_fail").text
    err_res = mgr.invoke_tool("pinned", "tool_err")
    assert err_res.is_error and "bad input" in err_res.text

    # inspect / resources 错误分支
    assert mgr.inspect_tool("missing", "x").is_error
    assert mgr.inspect_tool("down", "x").is_error
    assert mgr.inspect_tool("pinned", "nope").is_error
    assert mgr.inspect_tool("pinned", "rpc_fail", allowed_servers={"other"}).is_error
    assert mgr.list_server_resources("missing").is_error
    assert mgr.list_server_resources("down").is_error
    assert mgr.list_server_resources("pinned").is_error  # 未声明 resources
    assert mgr.read_server_resource("pinned", "doc://x").is_error
    mgr.close()
