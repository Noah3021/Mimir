"""MCP 零依赖同步 JSON-RPC 2.0 传输层（stdio / streamable_http / sse）。

- StdioTransport：复用 shell.py 的敏感环境变量剥离与 Windows Job Object / Unix 进程组，
  后台守护线程分别读取 stdout JSON-RPC 行（容忍非 JSON 杂音）与 stderr 64 KB 环形缓冲。
- StreamableHttpTransport：基于 httpx.Client，支持 Mcp-Session-Id 透传、
  application/json 与 text/event-stream 双响应格式，以及 close() 时 DELETE 释放会话。
- SseTransport：兼容旧版 MCP HTTP+SSE，长连接监听 endpoint 事件并向会话地址 POST 请求。
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx

from ..tools.shell import (
    _set_env_var,
    build_child_env,
    spawn_managed_process,
    terminate_managed_process,
)
from .config import DEFAULT_TIMEOUT, McpServerSpec

logger = logging.getLogger(__name__)

STDERR_RING_BYTES = 64 * 1024
_POLL_INTERVAL = 0.05
_DELETE_TIMEOUT = 3.0


# ==================== 异常体系 ====================


class McpError(Exception):
    """MCP 客户端基础异常。"""


class McpTransportError(McpError):
    """底层传输失败（进程退出、管道中断、网络错误、协议帧异常等）。"""


class McpHttpStatusError(McpTransportError):
    """HTTP 传输返回 4xx / 5xx 状态码。"""

    def __init__(self, status_code: int, message: str, body: str = "") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.body = body


class McpTimeoutError(McpTransportError):
    """MCP 请求或握手超时。"""


class McpCancelledError(McpTransportError):
    """MCP 请求被用户取消（cancel_event 触发）。"""


class McpRpcError(McpError):
    """MCP 服务端返回标准 JSON-RPC 2.0 error 对象。"""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(f"JSON-RPC 错误 ({code}): {message}")
        self.code = code
        self.rpc_message = message
        self.data = data


# ==================== 公共工具：环形缓冲、SSE 解析、JSON-RPC 解包 ====================


class StderrRingBuffer:
    """线程安全的固定字节上限（默认 64 KB）stderr 环形缓冲。"""

    def __init__(self, max_bytes: int = STDERR_RING_BYTES) -> None:
        self.max_bytes = max(1, int(max_bytes))
        self._lock = threading.Lock()
        self._chunks: deque[bytes] = deque()
        self._size = 0

    def append(self, data: bytes) -> None:
        if not data:
            return
        with self._lock:
            if len(data) >= self.max_bytes:
                self._chunks.clear()
                self._chunks.append(data[-self.max_bytes :])
                self._size = self.max_bytes
                return
            self._chunks.append(data)
            self._size += len(data)
            while self._size > self.max_bytes and self._chunks:
                head = self._chunks[0]
                overflow = self._size - self.max_bytes
                if len(head) <= overflow:
                    self._chunks.popleft()
                    self._size -= len(head)
                else:
                    self._chunks[0] = head[overflow:]
                    self._size -= overflow

    def raw_bytes(self) -> bytes:
        with self._lock:
            return b"".join(self._chunks)

    def text(self) -> str:
        return self.raw_bytes().decode("utf-8", errors="replace")

    def tail(self, max_chars: int = 2000) -> str:
        content = self.text().strip()
        if max_chars <= 0 or len(content) <= max_chars:
            return content
        return content[-max_chars:]


def iter_sse_events(lines: Iterator[str]) -> Iterator[tuple[str, str]]:
    """按 W3C Server-Sent Events 规范解析行流，产出 (event_type, data) 元组。"""
    event_type = "message"
    data_lines: list[str] = []

    for raw_line in lines:
        line = raw_line.rstrip("\r\n")
        if line == "":
            if data_lines:
                yield event_type, "\n".join(data_lines)
                data_lines = []
            event_type = "message"
            continue
        if line.startswith(":"):
            continue
        field_name, sep, value = line.partition(":")
        if sep and value.startswith(" "):
            value = value[1:]
        if field_name == "event":
            event_type = value or "message"
        elif field_name == "data":
            data_lines.append(value)

    if data_lines:
        yield event_type, "\n".join(data_lines)


def _extract_rpc_result(message: dict[str, Any], method: str) -> Any:
    if "error" in message and message["error"] is not None:
        err = message["error"]
        if isinstance(err, dict):
            code = err.get("code", -32000)
            msg = str(err.get("message") or "未知 RPC 错误")
            raise McpRpcError(code if isinstance(code, int) else -32000, msg, err.get("data"))
        raise McpRpcError(-32000, str(err))
    if "result" not in message:
        raise McpTransportError(f"MCP 响应缺少 result 字段（method={method}）")
    return message["result"]


def _find_matching_rpc_message(payload: Any, req_id: int) -> dict[str, Any] | None:
    if isinstance(payload, dict):
        if payload.get("id") == req_id and ("result" in payload or "error" in payload):
            return payload
        return None
    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict) and item.get("id") == req_id and ("result" in item or "error" in item):
                return item
    return None


def _merge_headers(base: Mapping[str, str], overrides: Mapping[str, str]) -> dict[str, str]:
    """大小写不敏感合并 HTTP 请求头，overrides 覆盖 base 中的同名头。"""
    merged: dict[str, str] = {}
    lower_to_key: dict[str, str] = {}
    for source in (base, overrides):
        for k, v in source.items():
            lk = k.lower()
            if lk in lower_to_key:
                del merged[lower_to_key[lk]]
            lower_to_key[lk] = k
            merged[k] = v
    return merged


def build_mcp_env(
    spec_env: Mapping[str, str] | None = None,
    *,
    base_env: Mapping[str, str] | None = None,
    is_windows: bool | None = None,
) -> dict[str, str]:
    """基于 shell.build_child_env 剥离宿主机敏感变量后，叠加 MCP 服务显式声明的 env。"""
    is_win = (os.name == "nt") if is_windows is None else is_windows
    env = build_child_env(base_env, passthrough=(), cwd_file=None, is_windows=is_win)
    if spec_env:
        for k, v in spec_env.items():
            _set_env_var(env, str(k), str(v), is_win=is_win)
    return env


def _resolve_stdio_argv(
    command: str,
    args: Sequence[str],
    env: Mapping[str, str],
    *,
    is_windows: bool | None = None,
) -> list[str]:
    is_win = (os.name == "nt") if is_windows is None else is_windows
    if not is_win:
        return [command, *args]

    resolved = command
    if "/" not in command and "\\" not in command:
        path_val = next((v for k, v in env.items() if k.lower() == "path"), None)
        found = shutil.which(command, path=path_val)
        if found:
            resolved = found

    if resolved.lower().endswith((".cmd", ".bat")):
        comspec = next((v for k, v in env.items() if k.lower() == "comspec"), None)
        comspec = comspec or os.environ.get("COMSPEC") or "cmd.exe"
        return [comspec, "/d", "/c", resolved, *args]
    return [resolved, *args]


@dataclass
class _PendingCall:
    event: threading.Event = field(default_factory=threading.Event)
    response: dict[str, Any] | None = None
    error: Exception | None = None


# ==================== 传输基类 ====================


class JsonRpcTransport(ABC):
    """MCP 同步 JSON-RPC 2.0 传输抽象基类。"""

    def __init__(self, *, default_timeout: float = DEFAULT_TIMEOUT) -> None:
        self.default_timeout = float(default_timeout)
        self._protocol_version: str | None = None

    def set_protocol_version(self, version: str | None) -> None:
        """记录协商后的 MCP 协议版本（HTTP 传输用于附加 MCP-Protocol-Version 头）。"""
        self._protocol_version = version

    @abstractmethod
    def start(
        self,
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        """启动底层连接（可幂等调用）。"""

    @abstractmethod
    def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Any:
        """发送 JSON-RPC 2.0 请求并同步等待 result。"""

    @abstractmethod
    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        """发送 JSON-RPC 2.0 通知（无 id，不等待响应）。"""

    @abstractmethod
    def close(self) -> None:
        """释放连接或终止子进程树（幂等）。"""

    def stderr_tail(self, max_chars: int = 2000) -> str:
        """返回最近 stderr 摘要（仅 stdio 传输有内容）。"""
        return ""

    def __enter__(self) -> JsonRpcTransport:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


# ==================== 1. StdioTransport ====================


class StdioTransport(JsonRpcTransport):
    """本地子进程 stdin/stdout 换行分隔 JSON-RPC 2.0 传输。"""

    def __init__(
        self,
        command: str,
        args: Sequence[str] = (),
        *,
        env: Mapping[str, str] | None = None,
        base_env: Mapping[str, str] | None = None,
        cwd: Path | None = None,
        default_timeout: float = DEFAULT_TIMEOUT,
        stderr_max_bytes: int = STDERR_RING_BYTES,
    ) -> None:
        super().__init__(default_timeout=default_timeout)
        self.command = command
        self.args = tuple(args)
        self._spec_env = dict(env or {})
        self._base_env = base_env
        self.cwd = (Path(cwd).expanduser() if cwd is not None else Path.cwd()).resolve()
        self._stderr = StderrRingBuffer(max_bytes=stderr_max_bytes)

        self._lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._next_id = 1
        self._pending: dict[int, _PendingCall] = {}
        self._proc: subprocess.Popen[bytes] | None = None
        self._job_handle: int | None = None
        self._stdout_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._started = False
        self._closed = False
        self._eof_error: Exception | None = None

    @property
    def pid(self) -> int | None:
        with self._lock:
            return self._proc.pid if self._proc is not None else None

    def stderr_tail(self, max_chars: int = 2000) -> str:
        return self._stderr.tail(max_chars=max_chars)

    def start(
        self,
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise McpCancelledError("启动 MCP stdio 进程前已取消")

        with self._lock:
            if self._closed:
                raise McpTransportError("MCP stdio 传输已关闭")
            if self._started:
                return

        child_env = build_mcp_env(self._spec_env, base_env=self._base_env)
        argv = _resolve_stdio_argv(self.command, self.args, child_env)
        try:
            proc, job_handle = spawn_managed_process(
                argv,
                cwd=self.cwd,
                env=child_env,
                stdin=subprocess.PIPE,
                merge_stderr=False,
            )
        except OSError as e:
            raise McpTransportError(f"无法启动 MCP 命令 '{self.command}'：{e}") from e

        stdout_thread = threading.Thread(
            target=self._read_stdout_loop,
            args=(proc,),
            name=f"mimir-mcp-stdout-{proc.pid}",
            daemon=True,
        )
        stderr_thread = threading.Thread(
            target=self._read_stderr_loop,
            args=(proc,),
            name=f"mimir-mcp-stderr-{proc.pid}",
            daemon=True,
        )

        with self._lock:
            if self._closed:
                # 启动竞态中外部已 close
                terminate_managed_process(proc, job_handle)
                raise McpTransportError("MCP stdio 传输已关闭")
            self._proc = proc
            self._job_handle = job_handle
            self._stdout_thread = stdout_thread
            self._stderr_thread = stderr_thread
            self._started = True

        stderr_thread.start()
        stdout_thread.start()

    def _fail_all_pending(self, err: Exception) -> None:
        with self._lock:
            if self._eof_error is None:
                self._eof_error = err
            waiters = list(self._pending.values())
            self._pending.clear()
        for waiter in waiters:
            waiter.error = err
            waiter.event.set()

    def _read_stderr_loop(self, proc: subprocess.Popen[bytes]) -> None:
        stream = proc.stderr
        if stream is None:
            return
        read_fn = getattr(stream, "read1", stream.read)
        try:
            while True:
                chunk = read_fn(4096)
                if not chunk:
                    break
                self._stderr.append(chunk)
        except (OSError, ValueError):
            pass

    def _read_stdout_loop(self, proc: subprocess.Popen[bytes]) -> None:
        stream = proc.stdout
        if stream is None:
            return
        try:
            while True:
                raw_line = stream.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    # 容忍不规范服务端在 stdout 打印启动横幅或调试日志
                    logger.debug("忽略 MCP stdio 非 JSON 输出行: %.200s", line)
                    continue
                if not isinstance(msg, dict):
                    logger.debug("忽略 MCP stdio 非对象 JSON 消息: %.200s", line)
                    continue
                self._handle_incoming(msg)
        except (OSError, ValueError):
            pass
        finally:
            if proc.poll() is None:
                try:
                    proc.wait(timeout=0.2)
                except subprocess.TimeoutExpired:
                    pass
            # 给 stderr 读线程极短时间吸收最后一行退出错误
            stderr_t = self._stderr_thread
            if stderr_t is not None and stderr_t.is_alive():
                stderr_t.join(timeout=0.15)
            code = proc.poll()
            tail = self.stderr_tail(max_chars=500)
            detail = f"MCP 子进程已退出（退出码 {code}）" if code is not None else "MCP 子进程输出管道已关闭"
            if tail:
                detail = f"{detail}；stderr: {tail}"
            self._fail_all_pending(McpTransportError(detail))

    def _handle_incoming(self, msg: dict[str, Any]) -> None:
        msg_id = msg.get("id")
        if msg_id is not None and ("result" in msg or "error" in msg):
            with self._lock:
                waiter = self._pending.pop(msg_id, None)
            if waiter is not None:
                waiter.response = msg
                waiter.event.set()
            return

        # 对服务端发来的 ping 请求礼貌回应空结果
        if msg_id is not None and msg.get("method") == "ping":
            try:
                self._send_json({"jsonrpc": "2.0", "id": msg_id, "result": {}})
            except McpTransportError:
                pass
            return

        logger.debug("忽略 MCP 服务端通知/未处理消息: %s", msg.get("method"))

    def _send_json(self, payload: dict[str, Any]) -> None:
        encoded = (json.dumps(payload, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        with self._lock:
            if self._closed:
                raise McpTransportError("MCP stdio 传输已关闭")
            if self._eof_error is not None:
                raise self._eof_error
            proc = self._proc
        if proc is None or proc.stdin is None:
            raise McpTransportError("MCP stdio 进程未启动")
        try:
            with self._write_lock:
                proc.stdin.write(encoded)
                proc.stdin.flush()
        except (OSError, ValueError) as e:
            tail = self.stderr_tail(max_chars=500)
            detail = f"向 MCP 子进程写入失败：{e}"
            if tail:
                detail = f"{detail}；stderr: {tail}"
            raise McpTransportError(detail) from e

    def _send_cancelled_best_effort(self, req_id: int, reason: str) -> None:
        try:
            self._send_json({
                "jsonrpc": "2.0",
                "method": "notifications/cancelled",
                "params": {"requestId": req_id, "reason": reason},
            })
        except McpTransportError:
            pass

    def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Any:
        if cancel_event is not None and cancel_event.is_set():
            raise McpCancelledError(f"MCP 请求 '{method}' 已取消")

        if not self._started:
            self.start(timeout=timeout, cancel_event=cancel_event)

        effective_timeout = self.default_timeout if timeout is None else float(timeout)
        waiter = _PendingCall()
        with self._lock:
            if self._closed:
                raise McpTransportError("MCP stdio 传输已关闭")
            if self._eof_error is not None:
                raise self._eof_error
            req_id = self._next_id
            self._next_id += 1
            self._pending[req_id] = waiter

        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params

        try:
            self._send_json(payload)
        except Exception:
            with self._lock:
                self._pending.pop(req_id, None)
            raise

        deadline = time.monotonic() + effective_timeout
        while True:
            remaining = deadline - time.monotonic()
            if waiter.event.wait(timeout=min(_POLL_INTERVAL, max(0.0, remaining))):
                break
            if cancel_event is not None and cancel_event.is_set():
                with self._lock:
                    self._pending.pop(req_id, None)
                self._send_cancelled_best_effort(req_id, "cancelled")
                raise McpCancelledError(f"MCP 请求 '{method}' 已取消")
            if time.monotonic() >= deadline:
                with self._lock:
                    self._pending.pop(req_id, None)
                self._send_cancelled_best_effort(req_id, "timeout")
                raise McpTimeoutError(f"MCP 请求 '{method}' 超时（{effective_timeout:.1f} 秒）")

        if waiter.error is not None:
            raise waiter.error
        if waiter.response is None:
            raise McpTransportError(f"MCP 请求 '{method}' 未收到有效响应")
        return _extract_rpc_result(waiter.response, method)

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        if not self._started:
            self.start()
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self._send_json(payload)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            proc = self._proc
            job_handle = self._job_handle
            stdout_thread = self._stdout_thread
            stderr_thread = self._stderr_thread
            self._proc = None
            self._job_handle = None
            waiters = list(self._pending.values())
            self._pending.clear()

        err = McpTransportError("MCP stdio 传输已关闭")
        for waiter in waiters:
            waiter.error = err
            waiter.event.set()

        if proc is not None:
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            if proc.poll() is None:
                try:
                    proc.wait(timeout=0.25)
                except subprocess.TimeoutExpired:
                    pass
            # 无论主进程是否已退出，统一终结整个 Job Object / 进程组以防孤儿孙进程残留
            terminate_managed_process(proc, job_handle)
            for pipe in (proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass

        cur = threading.current_thread()
        for t in (stdout_thread, stderr_thread):
            if t is not None and t is not cur and t.is_alive():
                t.join(timeout=1.0)


# ==================== 2. StreamableHttpTransport ====================


class StreamableHttpTransport(JsonRpcTransport):
    """MCP 2025-03-26 Streamable HTTP 传输（支持 JSON 与 SSE 响应、Mcp-Session-Id 与 DELETE 关闭）。"""

    def __init__(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        default_timeout: float = DEFAULT_TIMEOUT,
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(default_timeout=default_timeout)
        self.url = url
        self._headers = dict(headers or {})
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client(follow_redirects=True)

        self._lock = threading.Lock()
        self._next_id = 1
        self._session_id: str | None = None
        self._closed = False

    @property
    def session_id(self) -> str | None:
        with self._lock:
            return self._session_id

    def start(
        self,
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise McpCancelledError("MCP HTTP 传输启动前已取消")
        with self._lock:
            if self._closed:
                raise McpTransportError("MCP HTTP 传输已关闭")

    def _build_headers(
        self,
        *,
        accept: str = "application/json, text/event-stream",
        include_ct: bool = True,
    ) -> dict[str, str]:
        base: dict[str, str] = {"Accept": accept}
        if include_ct:
            base["Content-Type"] = "application/json"
        merged = _merge_headers(base, self._headers)
        with self._lock:
            sid = self._session_id
            ver = self._protocol_version
        if sid:
            merged["Mcp-Session-Id"] = sid
        if ver:
            merged["MCP-Protocol-Version"] = ver
        return merged

    def _update_session_id(self, response: httpx.Response) -> None:
        sid = response.headers.get("mcp-session-id")
        if sid:
            with self._lock:
                self._session_id = sid.strip()

    def _post_and_parse(
        self,
        payload: dict[str, Any],
        req_id: int | None,
        method: str,
        timeout: float,
        cancel_event: threading.Event | None,
        active_response: list[httpx.Response],
    ) -> Any:
        headers = self._build_headers()
        try:
            with self._client.stream(
                "POST",
                self.url,
                json=payload,
                headers=headers,
                timeout=httpx.Timeout(timeout),
            ) as response:
                active_response.append(response)
                self._update_session_id(response)
                if response.status_code >= 400:
                    body = response.read().decode("utf-8", errors="replace")[:2000]
                    raise McpHttpStatusError(
                        response.status_code,
                        f"MCP HTTP 请求 '{method}' 返回状态码 {response.status_code}"
                        + (f"：{body.strip()}" if body.strip() else ""),
                        body=body,
                    )

                # 通知不期待 JSON-RPC result
                if req_id is None:
                    if response.status_code not in (202, 204):
                        response.read()
                    return None

                if response.status_code in (202, 204):
                    raise McpTransportError(f"MCP HTTP 请求 '{method}' 收到空响应（HTTP {response.status_code}）")

                ctype = response.headers.get("content-type", "").split(";")[0].strip().lower()
                if ctype == "text/event-stream":
                    for _event_type, data in iter_sse_events(response.iter_lines()):
                        if cancel_event is not None and cancel_event.is_set():
                            raise McpCancelledError(f"MCP 请求 '{method}' 已取消")
                        text = data.strip()
                        if not text:
                            continue
                        try:
                            msg = json.loads(text)
                        except json.JSONDecodeError:
                            logger.debug("忽略 MCP HTTP SSE 非 JSON 事件: %.200s", text)
                            continue
                        matched = _find_matching_rpc_message(msg, req_id)
                        if matched is not None:
                            return _extract_rpc_result(matched, method)
                    raise McpTransportError(f"MCP SSE 响应流在收到 '{method}' 结果前结束")

                raw_body = response.read().decode("utf-8", errors="replace").strip()
                if not raw_body:
                    raise McpTransportError(f"MCP HTTP 请求 '{method}' 收到空响应体")
                try:
                    parsed = json.loads(raw_body)
                except json.JSONDecodeError as e:
                    raise McpTransportError(f"MCP HTTP 响应不是有效 JSON（method={method}）：{e}") from e
                matched = _find_matching_rpc_message(parsed, req_id)
                if matched is None:
                    raise McpTransportError(f"MCP HTTP 响应未包含匹配的 id={req_id}（method={method}）")
                return _extract_rpc_result(matched, method)
        except McpError:
            raise
        except httpx.TimeoutException as e:
            raise McpTimeoutError(f"MCP HTTP 请求 '{method}' 超时（{timeout:.1f} 秒）") from e
        except httpx.HTTPError as e:
            if cancel_event is not None and cancel_event.is_set():
                raise McpCancelledError(f"MCP 请求 '{method}' 已取消") from e
            raise McpTransportError(f"MCP HTTP 请求 '{method}' 失败：{e}") from e

    def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Any:
        if cancel_event is not None and cancel_event.is_set():
            raise McpCancelledError(f"MCP 请求 '{method}' 已取消")
        with self._lock:
            if self._closed:
                raise McpTransportError("MCP HTTP 传输已关闭")
            req_id = self._next_id
            self._next_id += 1

        effective_timeout = self.default_timeout if timeout is None else float(timeout)
        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params

        if cancel_event is None:
            return self._post_and_parse(payload, req_id, method, effective_timeout, None, [])

        # 带 cancel_event 时在短生命周期工作线程执行，以便按 Esc 时立即中断阻塞
        done = threading.Event()
        holder: dict[str, Any] = {}
        active_response: list[httpx.Response] = []

        def worker() -> None:
            try:
                holder["result"] = self._post_and_parse(
                    payload, req_id, method, effective_timeout, cancel_event, active_response
                )
            except BaseException as exc:  # noqa: BLE001
                holder["error"] = exc
            finally:
                done.set()

        t = threading.Thread(target=worker, name=f"mimir-mcp-http-{req_id}", daemon=True)
        t.start()
        deadline = time.monotonic() + effective_timeout + 1.0
        while not done.wait(timeout=_POLL_INTERVAL):
            if cancel_event.is_set():
                for resp in list(active_response):
                    try:
                        resp.close()
                    except Exception:
                        pass
                raise McpCancelledError(f"MCP 请求 '{method}' 已取消")
            if time.monotonic() >= deadline:
                for resp in list(active_response):
                    try:
                        resp.close()
                    except Exception:
                        pass
                raise McpTimeoutError(f"MCP HTTP 请求 '{method}' 超时（{effective_timeout:.1f} 秒）")

        if "error" in holder:
            raise holder["error"]
        return holder.get("result")

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        with self._lock:
            if self._closed:
                raise McpTransportError("MCP HTTP 传输已关闭")
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        self._post_and_parse(payload, None, method, self.default_timeout, None, [])

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            sid = self._session_id

        if sid:
            headers = _merge_headers({"Mcp-Session-Id": sid}, self._headers)
            headers["Mcp-Session-Id"] = sid
            if self._protocol_version:
                headers["MCP-Protocol-Version"] = self._protocol_version
            try:
                self._client.delete(self.url, headers=headers, timeout=httpx.Timeout(_DELETE_TIMEOUT))
            except httpx.HTTPError as e:
                logger.debug("关闭 MCP Streamable HTTP 会话时 DELETE 失败（已忽略）：%s", e)

        if self._owns_client:
            try:
                self._client.close()
            except Exception:
                pass


# ==================== 3. SseTransport（旧版 MCP HTTP+SSE） ====================


class SseTransport(JsonRpcTransport):
    """兼容旧版 MCP（2024-11-05）HTTP+SSE 传输：GET 长连接获取 endpoint，POST 发请求。"""

    def __init__(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        default_timeout: float = DEFAULT_TIMEOUT,
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(default_timeout=default_timeout)
        self.url = url
        self._headers = dict(headers or {})
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client(follow_redirects=True)

        self._lock = threading.Lock()
        self._next_id = 1
        self._pending: dict[int, _PendingCall] = {}
        self._post_url: str | None = None
        self._endpoint_ready = threading.Event()
        self._sse_thread: threading.Thread | None = None
        self._active_stream: httpx.Response | None = None
        self._stream_error: Exception | None = None
        self._started = False
        self._closed = False

    @property
    def post_url(self) -> str | None:
        with self._lock:
            return self._post_url

    def _fail_stream(self, err: Exception) -> None:
        with self._lock:
            if self._stream_error is None:
                self._stream_error = err
            waiters = list(self._pending.values())
            self._pending.clear()
        self._endpoint_ready.set()
        for waiter in waiters:
            waiter.error = err
            waiter.event.set()

    def _sse_loop(self, connect_timeout: float) -> None:
        headers = _merge_headers({"Accept": "text/event-stream", "Cache-Control": "no-cache"}, self._headers)
        try:
            with self._client.stream(
                "GET",
                self.url,
                headers=headers,
                timeout=httpx.Timeout(connect=connect_timeout, read=None, write=connect_timeout, pool=connect_timeout),
            ) as response:
                with self._lock:
                    if self._closed:
                        return
                    self._active_stream = response
                if response.status_code >= 400:
                    body = response.read().decode("utf-8", errors="replace")[:2000]
                    self._fail_stream(
                        McpHttpStatusError(
                            response.status_code,
                            f"MCP SSE 连接返回状态码 {response.status_code}"
                            + (f"：{body.strip()}" if body.strip() else ""),
                            body=body,
                        )
                    )
                    return

                for event_type, data in iter_sse_events(response.iter_lines()):
                    if self._closed:
                        break
                    if event_type == "endpoint":
                        raw_ep = data.strip()
                        if raw_ep:
                            resolved = urljoin(self.url, raw_ep)
                            parsed = urlparse(resolved)
                            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                                self._fail_stream(McpTransportError(f"MCP SSE 返回无效 endpoint 地址：{raw_ep!r}"))
                                return
                            with self._lock:
                                self._post_url = resolved
                            self._endpoint_ready.set()
                        continue

                    text = data.strip()
                    if not text:
                        continue
                    try:
                        msg = json.loads(text)
                    except json.JSONDecodeError:
                        logger.debug("忽略 MCP SSE 非 JSON 消息: %.200s", text)
                        continue
                    if isinstance(msg, dict) and msg.get("id") is not None and ("result" in msg or "error" in msg):
                        with self._lock:
                            waiter = self._pending.pop(msg["id"], None)
                        if waiter is not None:
                            waiter.response = msg
                            waiter.event.set()
        except httpx.TimeoutException as e:
            if not self._closed:
                self._fail_stream(McpTimeoutError(f"MCP SSE 连接超时：{e}"))
        except httpx.HTTPError as e:
            if not self._closed:
                self._fail_stream(McpTransportError(f"MCP SSE 连接异常：{e}"))
        except Exception as e:  # noqa: BLE001
            if not self._closed:
                self._fail_stream(McpTransportError(f"MCP SSE 读流异常：{e}"))
        finally:
            with self._lock:
                self._active_stream = None
            if not self._closed:
                self._fail_stream(McpTransportError("MCP SSE 连接已断开"))

    def start(
        self,
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> None:
        if cancel_event is not None and cancel_event.is_set():
            raise McpCancelledError("建立 MCP SSE 连接前已取消")

        effective_timeout = self.default_timeout if timeout is None else float(timeout)
        with self._lock:
            if self._closed:
                raise McpTransportError("MCP SSE 传输已关闭")
            if self._post_url is not None and self._stream_error is None:
                return
            if self._stream_error is not None:
                raise self._stream_error
            if not self._started:
                self._started = True
                t = threading.Thread(
                    target=self._sse_loop,
                    args=(effective_timeout,),
                    name="mimir-mcp-sse",
                    daemon=True,
                )
                self._sse_thread = t
                t.start()

        deadline = time.monotonic() + effective_timeout
        while not self._endpoint_ready.wait(timeout=min(_POLL_INTERVAL, max(0.0, deadline - time.monotonic()))):
            if cancel_event is not None and cancel_event.is_set():
                self.close()
                raise McpCancelledError("建立 MCP SSE 连接已取消")
            if time.monotonic() >= deadline:
                self.close()
                raise McpTimeoutError(f"等待 MCP SSE endpoint 事件超时（{effective_timeout:.1f} 秒）")

        with self._lock:
            if self._stream_error is not None:
                raise self._stream_error
            if not self._post_url:
                raise McpTransportError("MCP SSE 未收到有效的 endpoint 事件")

    def request(
        self,
        method: str,
        params: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> Any:
        if cancel_event is not None and cancel_event.is_set():
            raise McpCancelledError(f"MCP 请求 '{method}' 已取消")

        effective_timeout = self.default_timeout if timeout is None else float(timeout)
        self.start(timeout=effective_timeout, cancel_event=cancel_event)

        waiter = _PendingCall()
        with self._lock:
            if self._closed:
                raise McpTransportError("MCP SSE 传输已关闭")
            if self._stream_error is not None:
                raise self._stream_error
            post_url = self._post_url
            if not post_url:
                raise McpTransportError("MCP SSE endpoint 尚未就绪")
            req_id = self._next_id
            self._next_id += 1
            self._pending[req_id] = waiter

        payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
        if params is not None:
            payload["params"] = params

        headers = _merge_headers({"Content-Type": "application/json", "Accept": "application/json"}, self._headers)
        try:
            resp = self._client.post(post_url, json=payload, headers=headers, timeout=httpx.Timeout(effective_timeout))
        except httpx.TimeoutException as e:
            with self._lock:
                self._pending.pop(req_id, None)
            raise McpTimeoutError(f"MCP SSE POST '{method}' 超时（{effective_timeout:.1f} 秒）") from e
        except httpx.HTTPError as e:
            with self._lock:
                self._pending.pop(req_id, None)
            raise McpTransportError(f"MCP SSE POST '{method}' 失败：{e}") from e

        if resp.status_code >= 400:
            with self._lock:
                self._pending.pop(req_id, None)
            body = resp.text[:2000]
            raise McpHttpStatusError(
                resp.status_code,
                f"MCP SSE POST '{method}' 返回状态码 {resp.status_code}"
                + (f"：{body.strip()}" if body.strip() else ""),
                body=body,
            )

        # 兼容部分旧服务端直接在 POST 200 响应体中返回 JSON-RPC 结果
        ctype = resp.headers.get("content-type", "").split(";")[0].strip().lower()
        if resp.status_code == 200 and ctype == "application/json" and resp.text.strip():
            try:
                parsed = json.loads(resp.text)
            except json.JSONDecodeError:
                parsed = None
            matched = _find_matching_rpc_message(parsed, req_id)
            if matched is not None:
                with self._lock:
                    self._pending.pop(req_id, None)
                return _extract_rpc_result(matched, method)

        deadline = time.monotonic() + effective_timeout
        while not waiter.event.wait(timeout=min(_POLL_INTERVAL, max(0.0, deadline - time.monotonic()))):
            if cancel_event is not None and cancel_event.is_set():
                with self._lock:
                    self._pending.pop(req_id, None)
                raise McpCancelledError(f"MCP 请求 '{method}' 已取消")
            if time.monotonic() >= deadline:
                with self._lock:
                    self._pending.pop(req_id, None)
                raise McpTimeoutError(f"MCP SSE 请求 '{method}' 等待响应超时（{effective_timeout:.1f} 秒）")

        if waiter.error is not None:
            raise waiter.error
        if waiter.response is None:
            raise McpTransportError(f"MCP SSE 请求 '{method}' 未收到有效响应")
        return _extract_rpc_result(waiter.response, method)

    def notify(self, method: str, params: dict[str, Any] | None = None) -> None:
        self.start()
        with self._lock:
            if self._closed:
                raise McpTransportError("MCP SSE 传输已关闭")
            post_url = self._post_url
        if not post_url:
            raise McpTransportError("MCP SSE endpoint 尚未就绪")
        payload: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            payload["params"] = params
        headers = _merge_headers({"Content-Type": "application/json"}, self._headers)
        try:
            resp = self._client.post(
                post_url,
                json=payload,
                headers=headers,
                timeout=httpx.Timeout(self.default_timeout),
            )
        except httpx.TimeoutException as e:
            raise McpTimeoutError(f"MCP SSE 通知 '{method}' 超时") from e
        except httpx.HTTPError as e:
            raise McpTransportError(f"MCP SSE 通知 '{method}' 失败：{e}") from e
        if resp.status_code >= 400:
            body = resp.text[:2000]
            raise McpHttpStatusError(
                resp.status_code,
                f"MCP SSE 通知 '{method}' 返回状态码 {resp.status_code}",
                body=body,
            )

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            active = self._active_stream
            self._active_stream = None
            sse_thread = self._sse_thread
            waiters = list(self._pending.values())
            self._pending.clear()

        err = McpTransportError("MCP SSE 传输已关闭")
        self._endpoint_ready.set()
        for waiter in waiters:
            waiter.error = err
            waiter.event.set()

        if active is not None:
            try:
                active.close()
            except Exception:
                pass

        cur = threading.current_thread()
        if sse_thread is not None and sse_thread is not cur and sse_thread.is_alive():
            sse_thread.join(timeout=1.0)

        if self._owns_client:
            try:
                self._client.close()
            except Exception:
                pass


# ==================== 工厂函数 ====================


def create_transport(
    spec: McpServerSpec,
    *,
    workspace: Path | None = None,
    base_env: Mapping[str, str] | None = None,
    http_client: httpx.Client | None = None,
    transport_override: str | None = None,
) -> JsonRpcTransport:
    """根据 McpServerSpec 创建对应的同步 JSON-RPC 传输实例。"""
    kind = transport_override or spec.transport
    if kind == "stdio":
        if not spec.command:
            raise McpTransportError(f"MCP 服务 '{spec.name}' 缺少 command")
        cwd = spec.cwd or workspace or spec.workspace or Path.cwd()
        return StdioTransport(
            spec.command,
            spec.args,
            env=spec.env,
            base_env=base_env,
            cwd=cwd,
            default_timeout=spec.timeout,
        )
    if kind == "streamable_http":
        if not spec.url:
            raise McpTransportError(f"MCP 服务 '{spec.name}' 缺少 url")
        return StreamableHttpTransport(
            spec.url,
            headers=spec.headers,
            default_timeout=spec.timeout,
            client=http_client,
        )
    if kind == "sse":
        if not spec.url:
            raise McpTransportError(f"MCP 服务 '{spec.name}' 缺少 url")
        return SseTransport(
            spec.url,
            headers=spec.headers,
            default_timeout=spec.timeout,
            client=http_client,
        )
    raise McpTransportError(f"不支持的 MCP 传输类型：{kind!r}")
