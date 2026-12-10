"""MCP 同步 JSON-RPC 2.0 传输层（stdio / streamable_http / sse）全离线单元测试。"""
from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from mimir.mcp.config import McpServerSpec
from mimir.mcp.transport import (
    McpCancelledError,
    McpHttpStatusError,
    McpRpcError,
    McpTimeoutError,
    McpTransportError,
    SseTransport,
    StderrRingBuffer,
    StdioTransport,
    StreamableHttpTransport,
    _resolve_stdio_argv,
    build_mcp_env,
    create_transport,
    iter_sse_events,
)

# 本地 Python 假 MCP stdio 服务端脚本（完全离线，不依赖外部包）
_FAKE_STDIO_SERVER = r"""
import json, os, subprocess, sys, time

# 启动时故意往 stdout 打非 JSON 杂音，往 stderr 打启动日志
sys.stdout.write("Fake MCP server booting...\n")
sys.stdout.write("not valid json {broken\n")
sys.stdout.flush()
sys.stderr.write("stderr-boot-ok\n")
sys.stderr.flush()

grandchildren = []

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    msg = json.loads(line)
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}

    # 记录客户端通知
    if req_id is None:
        if method == "notifications/cancelled":
            sys.stderr.write(f"got-cancel:{params.get('requestId')}\n")
            sys.stderr.flush()
        elif method == "notifications/initialized":
            sys.stderr.write("got-initialized\n")
            sys.stderr.flush()
        continue

    if method == "echo":
        # 中间夹杂一条非 JSON 行和一条通知
        sys.stdout.write("noise line between responses\n")
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/progress", "params": {}}) + "\n")
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": params}) + "\n")
        sys.stdout.flush()
    elif method == "env_dump":
        keys = params.get("keys") or []
        out = {k: os.environ.get(k) for k in keys}
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": out}) + "\n")
        sys.stdout.flush()
    elif method == "fail_rpc":
        sys.stdout.write(json.dumps({
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32602, "message": "bad params", "data": {"field": "x"}},
        }) + "\n")
        sys.stdout.flush()
    elif method == "slow":
        delay = float(params.get("delay", 5.0))
        time.sleep(delay)
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"ok": True}}) + "\n")
        sys.stdout.flush()
    elif method == "crash":
        sys.stderr.write("fatal-boom-detail\n")
        sys.stderr.flush()
        sys.exit(2)
    elif method == "spawn_grandchild":
        child = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        grandchildren.append(child)
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"pid": child.pid}}) + "\n")
        sys.stdout.flush()
    elif method == "ping_client":
        # 服务端反向发 ping 请求给客户端，收到客户端空响应后再完成本次调用
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": "srv-ping-1", "method": "ping"}) + "\n")
        sys.stdout.flush()
        reply = json.loads(sys.stdin.readline())
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"pong": reply}}) + "\n")
        sys.stdout.flush()
"""


def _is_pid_alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
        kernel32.GetExitCodeProcess.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
        kernel32.CloseHandle.restype = wintypes.BOOL
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return False
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _write_fake_server(tmp_path: Path) -> Path:
    script = tmp_path / "fake_mcp_server.py"
    script.write_text(_FAKE_STDIO_SERVER, encoding="utf-8")
    return script


# ==================== 基础工具测试 ====================


def test_stderr_ring_buffer_caps_at_max_bytes():
    buf = StderrRingBuffer(max_bytes=10)
    buf.append(b"12345")
    buf.append(b"67890")
    assert buf.text() == "1234567890"
    buf.append(b"abc")
    assert buf.text() == "4567890abc"
    buf.append(b"0123456789XYZ")
    assert buf.text() == "3456789XYZ"
    assert buf.tail(4) == "9XYZ"


def test_iter_sse_events_handles_multiline_comments_and_eof():
    lines = [
        ": keepalive comment",
        "event: endpoint",
        "data: /messages?session=42",
        "",
        "data: line1",
        "data: line2",
        "\r\n",
        "event: custom",
        "data: trailing-without-blank-line",
    ]
    assert list(iter_sse_events(iter(lines))) == [
        ("endpoint", "/messages?session=42"),
        ("message", "line1\nline2"),
        ("custom", "trailing-without-blank-line"),
    ]


def test_build_mcp_env_strips_host_secrets_and_overlays_spec_env():
    host = {
        "PATH": "/usr/bin",
        "HOME": "/home/u",
        "OPENAI_API_KEY": "sk-host",
        "GITHUB_TOKEN": "ghp-host",
        "AWS_SECRET_ACCESS_KEY": "aws-secret",
        "DB_PASSWORD": "pw",
        "MIMIR_SEARCH_API_KEY": "mimir-secret",
    }
    env = build_mcp_env({"GITHUB_TOKEN": "ghp-allowed", "CUSTOM_OPT": "1"}, base_env=host, is_windows=False)
    assert env["PATH"] == "/usr/bin"
    assert env["CUSTOM_OPT"] == "1"
    assert env["GITHUB_TOKEN"] == "ghp-allowed"
    for leaked in ("OPENAI_API_KEY", "AWS_SECRET_ACCESS_KEY", "DB_PASSWORD", "MIMIR_SEARCH_API_KEY"):
        assert leaked not in env


def test_resolve_stdio_argv_wraps_windows_cmd_scripts():
    assert _resolve_stdio_argv("npx", ["-y", "pkg"], {"PATH": ""}, is_windows=False) == ["npx", "-y", "pkg"]
    argv = _resolve_stdio_argv(
        r"C:\Program Files\nodejs\npx.cmd",
        ["-y", "pkg"],
        {"COMSPEC": r"C:\Windows\System32\cmd.exe"},
        is_windows=True,
    )
    assert argv == [r"C:\Windows\System32\cmd.exe", "/d", "/c", r"C:\Program Files\nodejs\npx.cmd", "-y", "pkg"]


# ==================== StdioTransport 测试 ====================


def test_stdio_transport_noise_tolerance_rpc_error_ping_and_env_isolation(tmp_path):
    script = _write_fake_server(tmp_path)
    base_env = dict(os.environ)
    base_env["OPENAI_API_KEY"] = "sk-must-not-leak"
    base_env["MIMIR_TEST_SECRET"] = "mimir-must-not-leak"

    with StdioTransport(
        sys.executable,
        ["-u", str(script)],
        env={"MCP_EXPLICIT_TOKEN": "only-this"},
        base_env=base_env,
        cwd=tmp_path,
        default_timeout=10.0,
    ) as tr:
        # stdout 非 JSON 杂音被忽略，正常拿到 JSON-RPC 结果
        assert tr.request("echo", {"hello": "world"}) == {"hello": "world"}

        # 环境变量过滤 + 显式声明变量注入
        dumped = tr.request("env_dump", {"keys": ["OPENAI_API_KEY", "MIMIR_TEST_SECRET", "MCP_EXPLICIT_TOKEN"]})
        assert dumped == {
            "OPENAI_API_KEY": None,
            "MIMIR_TEST_SECRET": None,
            "MCP_EXPLICIT_TOKEN": "only-this",
        }

        # 服务端反向 ping 自动回应
        pong_res = tr.request("ping_client")
        assert pong_res["pong"] == {"jsonrpc": "2.0", "id": "srv-ping-1", "result": {}}

        # JSON-RPC 错误转为 McpRpcError
        with pytest.raises(McpRpcError) as exc_info:
            tr.request("fail_rpc")
        assert exc_info.value.code == -32602
        assert exc_info.value.rpc_message == "bad params"
        assert exc_info.value.data == {"field": "x"}

        # 通知可正常发送，stderr 缓冲可读取
        tr.notify("notifications/initialized")
        time.sleep(0.1)
        assert "stderr-boot-ok" in tr.stderr_tail()


def test_stdio_transport_timeout_and_cancel_event(tmp_path):
    script = _write_fake_server(tmp_path)
    with StdioTransport(sys.executable, ["-u", str(script)], cwd=tmp_path, default_timeout=10.0) as tr:
        with pytest.raises(McpTimeoutError, match="超时"):
            tr.request("slow", {"delay": 5.0}, timeout=0.15)

        cancel = threading.Event()
        timer = threading.Timer(0.12, cancel.set)
        timer.start()
        try:
            t0 = time.monotonic()
            with pytest.raises(McpCancelledError, match="取消"):
                tr.request("slow", {"delay": 5.0}, timeout=10.0, cancel_event=cancel)
            assert time.monotonic() - t0 < 2.0
        finally:
            timer.cancel()


def test_stdio_transport_process_crash_wakes_waiter_with_stderr(tmp_path):
    script = _write_fake_server(tmp_path)
    with StdioTransport(sys.executable, ["-u", str(script)], cwd=tmp_path, default_timeout=5.0) as tr:
        with pytest.raises(McpTransportError) as exc_info:
            tr.request("crash")
        msg = str(exc_info.value)
        assert "退出码 2" in msg or "已退出" in msg
        assert "fatal-boom-detail" in msg


def test_stdio_transport_close_kills_grandchild_process_tree(tmp_path):
    script = _write_fake_server(tmp_path)
    tr = StdioTransport(sys.executable, ["-u", str(script)], cwd=tmp_path, default_timeout=10.0)
    tr.start()
    try:
        res = tr.request("spawn_grandchild")
        grandchild_pid = int(res["pid"])
        assert _is_pid_alive(grandchild_pid)
    finally:
        tr.close()
        # 幂等二次 close 不报错
        tr.close()

    # 等待内核回收（Windows Job Object / Unix 进程组应在极短时间内终止整个进程树）
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and _is_pid_alive(grandchild_pid):
        time.sleep(0.05)
    assert not _is_pid_alive(grandchild_pid), f"孙进程 {grandchild_pid} 未随 stdio 传输关闭而终止"


def test_stdio_transport_missing_command_raises_transport_error(tmp_path):
    tr = StdioTransport("definitely-not-a-real-mcp-binary-xyz-999", cwd=tmp_path)
    with pytest.raises(McpTransportError, match="无法启动 MCP 命令"):
        tr.start()


# ==================== StreamableHttpTransport 测试 ====================


def test_streamable_http_json_session_id_and_delete_on_close():
    seen: list[tuple[str, dict[str, str], object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8")) if request.content else None
        seen.append((request.method, dict(request.headers), body))
        if request.method == "DELETE":
            return httpx.Response(204)
        assert isinstance(body, dict)
        if body.get("method") == "initialize":
            return httpx.Response(
                200,
                headers={"Content-Type": "application/json", "Mcp-Session-Id": "sess-abc"},
                json={"jsonrpc": "2.0", "id": body["id"], "result": {"protocolVersion": "2025-03-26"}},
            )
        if body.get("id") is None:
            return httpx.Response(202)
        return httpx.Response(
            200,
            headers={"Content-Type": "application/json"},
            json={"jsonrpc": "2.0", "id": body["id"], "result": {"tools": ["t1"]}},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        tr = StreamableHttpTransport(
            "https://mcp.example.com/rpc",
            headers={"Authorization": "Bearer secret"},
            client=client,
        )
        init_res = tr.request("initialize", {"protocolVersion": "2025-03-26"})
        assert init_res == {"protocolVersion": "2025-03-26"}
        assert tr.session_id == "sess-abc"
        tr.set_protocol_version("2025-03-26")

        tr.notify("notifications/initialized")
        tools_res = tr.request("tools/list")
        assert tools_res == {"tools": ["t1"]}
        tr.close()
        tr.close()  # 幂等
    finally:
        client.close()

    assert len(seen) == 4
    # 第 2、3 个请求自动带 Mcp-Session-Id 与 MCP-Protocol-Version
    assert seen[1][1]["mcp-session-id"] == "sess-abc"
    assert seen[2][1]["mcp-session-id"] == "sess-abc"
    assert seen[2][1]["mcp-protocol-version"] == "2025-03-26"
    assert seen[2][1]["authorization"] == "Bearer secret"
    # close() 发送 DELETE 释放远端会话
    assert seen[3][0] == "DELETE"
    assert seen[3][1]["mcp-session-id"] == "sess-abc"


def test_streamable_http_sse_response_and_errors():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        method = body["method"]
        if method == "sse_ok":
            sse_payload = (
                ": keepalive\n"
                'data: {"jsonrpc":"2.0","method":"notifications/progress","params":{"step":1}}\n\n'
                f'data: {{"jsonrpc":"2.0","id":{body["id"]},"result":{{"from":"sse"}}}}\n\n'
            )
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream; charset=utf-8"},
                content=sse_payload.encode("utf-8"),
            )
        if method == "rpc_err":
            return httpx.Response(
                200,
                headers={"Content-Type": "application/json"},
                json={"jsonrpc": "2.0", "id": body["id"], "error": {"code": -32601, "message": "not found"}},
            )
        if method == "http_405":
            return httpx.Response(405, text="Method Not Allowed")
        raise httpx.ConnectError("connection refused")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        tr = StreamableHttpTransport("https://mcp.example.com/mcp", client=client)
        assert tr.request("sse_ok") == {"from": "sse"}

        with pytest.raises(McpRpcError) as rpc_exc:
            tr.request("rpc_err")
        assert rpc_exc.value.code == -32601

        with pytest.raises(McpHttpStatusError) as http_exc:
            tr.request("http_405")
        assert http_exc.value.status_code == 405

        with pytest.raises(McpTransportError, match="失败"):
            tr.request("net_err")

        # cancel_event 预置时立即取消
        cancelled = threading.Event()
        cancelled.set()
        with pytest.raises(McpCancelledError):
            tr.request("sse_ok", cancel_event=cancelled)
        tr.close()
    finally:
        client.close()


def test_streamable_http_cancels_in_flight_request():
    started = threading.Event()
    release = threading.Event()

    def handler(request: httpx.Request) -> httpx.Response:
        started.set()
        release.wait(timeout=5.0)
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": 1, "result": {}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        tr = StreamableHttpTransport("https://mcp.example.com/mcp", client=client)
        cancel = threading.Event()

        def trigger_cancel() -> None:
            started.wait(timeout=2.0)
            cancel.set()

        t = threading.Thread(target=trigger_cancel, daemon=True)
        t.start()
        t0 = time.monotonic()
        with pytest.raises(McpCancelledError):
            tr.request("slow_http", timeout=10.0, cancel_event=cancel)
        assert time.monotonic() - t0 < 2.0
        release.set()
        t.join(timeout=1.0)
        tr.close()
    finally:
        client.close()


# ==================== SseTransport（旧版 MCP HTTP+SSE）测试 ====================


class _QueueByteStream(httpx.SyncByteStream):
    """可推送、可关闭的离线 SSE 字节流，供 httpx.MockTransport 模拟旧版 SSE 服务端。"""

    def __init__(self, q: queue.Queue[bytes | None]) -> None:
        self._q = q

    def __iter__(self) -> Iterator[bytes]:
        while True:
            item = self._q.get()
            if item is None:
                break
            yield item

    def close(self) -> None:
        self._q.put(None)


def test_sse_transport_endpoint_event_async_response_and_close():
    sse_queue: queue.Queue[bytes | None] = queue.Queue()
    posted: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/sse":
            sse_queue.put(b"event: endpoint\ndata: /messages?session_id=s99\n\n")
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                stream=_QueueByteStream(sse_queue),
            )
        if request.method == "POST" and request.url.path == "/messages":
            body = json.loads(request.content.decode("utf-8"))
            posted.append((str(request.url), body))
            if body.get("id") is None:
                return httpx.Response(202)
            if body["method"] == "direct_200":
                return httpx.Response(
                    200,
                    headers={"Content-Type": "application/json"},
                    json={"jsonrpc": "2.0", "id": body["id"], "result": {"direct": True}},
                )
            if body["method"] == "slow_sse":
                return httpx.Response(202)
            # 通过长连接 SSE 异步回推 JSON-RPC 响应
            payload = json.dumps({"jsonrpc": "2.0", "id": body["id"], "result": {"echo": body.get("params")}})
            sse_queue.put(f"event: message\ndata: {payload}\n\n".encode())
            return httpx.Response(202)
        return httpx.Response(404)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        tr = SseTransport("https://legacy.example.com/sse", headers={"X-Key": "k1"}, client=client)
        tr.start(timeout=5.0)
        assert tr.post_url == "https://legacy.example.com/messages?session_id=s99"

        assert tr.request("tools/list", {"cursor": "c1"}) == {"echo": {"cursor": "c1"}}
        assert tr.request("direct_200") == {"direct": True}
        tr.notify("notifications/initialized")

        # 支持 cancel_event 中断等待中的 SSE 响应
        cancel = threading.Event()
        timer = threading.Timer(0.1, cancel.set)
        timer.start()
        try:
            with pytest.raises(McpCancelledError):
                tr.request("slow_sse", timeout=5.0, cancel_event=cancel)
        finally:
            timer.cancel()

        tr.close()
        tr.close()
    finally:
        sse_queue.put(None)
        client.close()

    assert len(posted) == 4
    assert all(url == "https://legacy.example.com/messages?session_id=s99" for url, _ in posted)


def test_sse_transport_http_error_on_connect():
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="Unauthorized")

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        tr = SseTransport("https://legacy.example.com/sse", client=client)
        with pytest.raises(McpHttpStatusError) as exc_info:
            tr.start(timeout=5.0)
        assert exc_info.value.status_code == 401
        tr.close()
    finally:
        client.close()


# ==================== 工厂函数测试 ====================


def test_create_transport_factory(tmp_path):
    s_stdio = McpServerSpec(name="s", transport="stdio", source="user", command="python", args=("-V",))
    s_http = McpServerSpec(name="h", transport="streamable_http", source="user", url="https://a.example/mcp")
    s_sse = McpServerSpec(name="e", transport="sse", source="user", url="https://a.example/sse")

    assert isinstance(create_transport(s_stdio, workspace=tmp_path), StdioTransport)
    t_http = create_transport(s_http)
    assert isinstance(t_http, StreamableHttpTransport)
    t_http.close()
    t_sse = create_transport(s_sse)
    assert isinstance(t_sse, SseTransport)
    t_sse.close()
    # transport_override 支持 streamable_http -> sse 降级
    t_fallback = create_transport(s_http, transport_override="sse")
    assert isinstance(t_fallback, SseTransport)
    t_fallback.close()
    with pytest.raises(McpTransportError, match="不支持的 MCP 传输类型"):
        create_transport(s_http, transport_override="unknown")


def test_streamable_http_edge_cases_and_closed_guards():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            raise httpx.ConnectError("delete failed")
        body = json.loads(request.content.decode("utf-8"))
        m = body["method"]
        if m == "batch_ok":
            return httpx.Response(
                200,
                headers={"Content-Type": "application/json", "Mcp-Session-Id": "s1"},
                json=[
                    {"jsonrpc": "2.0", "id": 9999, "result": {"other": True}},
                    {"jsonrpc": "2.0", "id": body["id"], "result": {"matched": True}},
                ],
            )
        if m == "empty_202":
            return httpx.Response(202)
        if m == "empty_body":
            return httpx.Response(200, headers={"Content-Type": "application/json"}, content=b"")
        if m == "bad_json":
            return httpx.Response(200, headers={"Content-Type": "application/json"}, content=b"{oops")
        if m == "wrong_id":
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": 99999, "result": {}})
        if m == "sse_incomplete":
            return httpx.Response(
                200,
                headers={"Content-Type": "text/event-stream"},
                content=b"data: not-json\n\ndata: {}\n\n",
            )
        if m == "timeout":
            raise httpx.ReadTimeout("timed out")
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": body["id"], "result": {}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    try:
        tr = StreamableHttpTransport("https://mcp.example.com/mcp", client=client)
        tr.start()
        assert tr.request("batch_ok") == {"matched": True}

        with pytest.raises(McpTransportError, match="空响应"):
            tr.request("empty_202")
        with pytest.raises(McpTransportError, match="空响应体"):
            tr.request("empty_body")
        with pytest.raises(McpTransportError, match="有效 JSON"):
            tr.request("bad_json")
        with pytest.raises(McpTransportError, match="匹配的 id"):
            tr.request("wrong_id")
        with pytest.raises(McpTransportError, match="SSE 响应流"):
            tr.request("sse_incomplete")
        with pytest.raises(McpTimeoutError, match="超时"):
            tr.request("timeout")

        tr.close()  # DELETE 异常被静默忽略
        with pytest.raises(McpTransportError, match="已关闭"):
            tr.start()
        with pytest.raises(McpTransportError, match="已关闭"):
            tr.request("batch_ok")
        with pytest.raises(McpTransportError, match="已关闭"):
            tr.notify("notifications/initialized")
    finally:
        client.close()


def test_sse_transport_edge_cases_and_errors():
    # 1. 无效 endpoint 地址
    def bad_ep_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"Content-Type": "text/event-stream"},
            content=b"event: endpoint\ndata: ftp://invalid\n\n",
        )

    c1 = httpx.Client(transport=httpx.MockTransport(bad_ep_handler))
    try:
        t1 = SseTransport("https://legacy.example.com/sse", client=c1)
        with pytest.raises(McpTransportError, match="无效 endpoint"):
            t1.start(timeout=2.0)
        t1.close()
    finally:
        c1.close()

    # 2. SSE 流未返回 endpoint 就断开
    def eof_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=b": empty\n\n")

    c2 = httpx.Client(transport=httpx.MockTransport(eof_handler))
    try:
        t2 = SseTransport("https://legacy.example.com/sse", client=c2)
        with pytest.raises(McpTransportError, match="已断开|endpoint"):
            t2.start(timeout=2.0)
        t2.close()
    finally:
        c2.close()

    # 3. POST 失败、超时与 notify HTTP 4xx
    sse_q: queue.Queue[bytes | None] = queue.Queue()

    def post_err_handler(req: httpx.Request) -> httpx.Response:
        if req.method == "GET":
            sse_q.put(b"event: endpoint\ndata: /post\n\n")
            return httpx.Response(
                200, headers={"Content-Type": "text/event-stream"}, stream=_QueueByteStream(sse_q)
            )
        body = json.loads(req.content.decode("utf-8"))
        m = body["method"]
        if m == "http_500":
            return httpx.Response(500, text="server error")
        if m == "post_timeout":
            raise httpx.ReadTimeout("timeout")
        if m == "post_net":
            raise httpx.ConnectError("boom")
        if m == "wait_timeout":
            return httpx.Response(202)
        if m == "bad_notify":
            return httpx.Response(400, text="bad")
        return httpx.Response(202)

    c3 = httpx.Client(transport=httpx.MockTransport(post_err_handler))
    try:
        t3 = SseTransport("https://legacy.example.com/sse", client=c3)
        with pytest.raises(McpHttpStatusError) as e500:
            t3.request("http_500", timeout=2.0)
        assert e500.value.status_code == 500
        with pytest.raises(McpTimeoutError):
            t3.request("post_timeout", timeout=2.0)
        with pytest.raises(McpTransportError):
            t3.request("post_net", timeout=2.0)
        with pytest.raises(McpTimeoutError):
            t3.request("wait_timeout", timeout=0.12)
        with pytest.raises(McpHttpStatusError):
            t3.notify("bad_notify")
        t3.close()
        with pytest.raises(McpTransportError, match="已关闭"):
            t3.request("http_500")
    finally:
        sse_q.put(None)
        c3.close()


def test_stdio_transport_closed_guards_and_auto_start(tmp_path):
    script = _write_fake_server(tmp_path)
    tr = StdioTransport(sys.executable, ["-u", str(script)], cwd=tmp_path, default_timeout=5.0)
    assert tr.pid is None
    # 未显式 start 时，request 会自动启动
    assert tr.request("echo", {"auto": 1}) == {"auto": 1}
    assert tr.pid is not None
    tr.close()
    with pytest.raises(McpTransportError, match="已关闭"):
        tr.start()
    with pytest.raises(McpTransportError, match="已关闭"):
        tr.request("echo")
    with pytest.raises(McpTransportError, match="已关闭"):
        tr.notify("notifications/initialized")

