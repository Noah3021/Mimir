"""MCP 协议客户端：生命周期握手、分页发现工具/资源及同步调用。

支持协议版本 2025-03-26 并向下兼容 2024-11-05；对 streamable_http 端点以 /sse 结尾且
首次 initialize 返回 404/405 的旧版服务，自动回退为 SseTransport 重试握手。
"""
from __future__ import annotations

import logging
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from .. import __version__
from .config import McpServerSpec
from .transport import (
    JsonRpcTransport,
    McpHttpStatusError,
    McpRpcError,
    McpTransportError,
    create_transport,
)

logger = logging.getLogger(__name__)

LATEST_PROTOCOL_VERSION = "2025-03-26"
SUPPORTED_PROTOCOL_VERSIONS = ("2025-03-26", "2024-11-05")
_METHOD_NOT_FOUND_CODE = -32601


@dataclass(frozen=True)
class McpToolInfo:
    """MCP 服务端声明的单个工具元数据。"""

    name: str
    description: str = ""
    input_schema: dict[str, Any] = field(default_factory=lambda: {"type": "object", "properties": {}})
    annotations: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class McpResourceInfo:
    """MCP 服务端声明的单个资源元数据。"""

    uri: str
    name: str = ""
    description: str = ""
    mime_type: str = ""


@dataclass(frozen=True)
class McpCallResult:
    """tools/call 的结构化返回结果。"""

    content: list[dict[str, Any]] = field(default_factory=list)
    structured_content: Any = None
    is_error: bool = False


@dataclass(frozen=True)
class McpResourceContent:
    """resources/read 返回的单段资源内容。"""

    uri: str
    mime_type: str = ""
    text: str | None = None
    blob: str | None = None


@dataclass(frozen=True)
class McpServerInfo:
    """initialize 握手返回的服务端信息与能力声明。"""

    protocol_version: str = LATEST_PROTOCOL_VERSION
    server_name: str = ""
    server_version: str = ""
    capabilities: dict[str, Any] = field(default_factory=dict)
    instructions: str = ""

    @property
    def supports_tools(self) -> bool:
        if not self.capabilities:
            return True
        return self.capabilities.get("tools") is not None

    @property
    def supports_resources(self) -> bool:
        return self.capabilities.get("resources") is not None


def _parse_tool_info(raw: Any) -> McpToolInfo | None:
    if not isinstance(raw, dict):
        return None
    name = str(raw.get("name") or "").strip()
    if not name:
        return None
    desc = str(raw.get("description") or "").strip()
    raw_schema = raw.get("inputSchema")
    schema = dict(raw_schema) if isinstance(raw_schema, dict) else {"type": "object", "properties": {}}
    raw_ann = raw.get("annotations")
    annotations = dict(raw_ann) if isinstance(raw_ann, dict) else {}
    return McpToolInfo(name=name, description=desc, input_schema=schema, annotations=annotations)


def _parse_resource_info(raw: Any) -> McpResourceInfo | None:
    if not isinstance(raw, dict):
        return None
    uri = str(raw.get("uri") or "").strip()
    if not uri:
        return None
    return McpResourceInfo(
        uri=uri,
        name=str(raw.get("name") or "").strip(),
        description=str(raw.get("description") or "").strip(),
        mime_type=str(raw.get("mimeType") or "").strip(),
    )


def _parse_resource_content(raw: Any, fallback_uri: str) -> McpResourceContent | None:
    if not isinstance(raw, dict):
        return None
    uri = str(raw.get("uri") or fallback_uri)
    mime_type = str(raw.get("mimeType") or "")
    text = raw.get("text")
    blob = raw.get("blob")
    return McpResourceContent(
        uri=uri,
        mime_type=mime_type,
        text=str(text) if text is not None else None,
        blob=str(blob) if blob is not None else None,
    )


class McpClient:
    """同步 MCP 协议客户端，封装握手、分页列表与工具/资源调用。"""

    def __init__(
        self,
        transport: JsonRpcTransport,
        *,
        client_name: str = "mimir",
        client_version: str = __version__,
    ) -> None:
        self.transport = transport
        self.client_name = client_name
        self.client_version = client_version
        self.server_info: McpServerInfo | None = None

    def initialize(
        self,
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> McpServerInfo:
        """执行 initialize 握手并发送 notifications/initialized。"""
        self.transport.start(timeout=timeout, cancel_event=cancel_event)
        res = self.transport.request(
            "initialize",
            {
                "protocolVersion": LATEST_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": self.client_name, "version": self.client_version},
            },
            timeout=timeout,
            cancel_event=cancel_event,
        )
        if not isinstance(res, dict):
            raise McpTransportError(f"MCP initialize 响应格式异常：{type(res).__name__}")

        negotiated = str(res.get("protocolVersion") or LATEST_PROTOCOL_VERSION)
        if negotiated not in SUPPORTED_PROTOCOL_VERSIONS:
            logger.debug("MCP 服务端返回较新/非常规协议版本 %s，继续按兼容模式运行", negotiated)
        self.transport.set_protocol_version(negotiated)

        raw_info = res.get("serverInfo")
        server_name = str(raw_info.get("name") or "") if isinstance(raw_info, dict) else ""
        server_version = str(raw_info.get("version") or "") if isinstance(raw_info, dict) else ""
        raw_caps = res.get("capabilities")
        capabilities = dict(raw_caps) if isinstance(raw_caps, dict) else {}
        instructions = str(res.get("instructions") or "")

        info = McpServerInfo(
            protocol_version=negotiated,
            server_name=server_name,
            server_version=server_version,
            capabilities=capabilities,
            instructions=instructions,
        )
        self.server_info = info
        self.transport.notify("notifications/initialized")
        return info

    def list_tools(
        self,
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
        max_pages: int = 100,
    ) -> list[McpToolInfo]:
        """分页拉取服务端全部工具（自动跟随 nextCursor）。"""
        tools: list[McpToolInfo] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()

        for _ in range(max_pages):
            params = {"cursor": cursor} if cursor is not None else {}
            try:
                res = self.transport.request("tools/list", params, timeout=timeout, cancel_event=cancel_event)
            except McpRpcError as e:
                if e.code == _METHOD_NOT_FOUND_CODE and not tools:
                    return []
                raise
            if not isinstance(res, dict):
                raise McpTransportError(f"MCP tools/list 响应格式异常：{type(res).__name__}")
            raw_tools = res.get("tools") or []
            if isinstance(raw_tools, list):
                for item in raw_tools:
                    parsed = _parse_tool_info(item)
                    if parsed is not None:
                        tools.append(parsed)

            next_cursor = res.get("nextCursor")
            if not isinstance(next_cursor, str) or not next_cursor or next_cursor in seen_cursors:
                break
            seen_cursors.add(next_cursor)
            cursor = next_cursor

        return tools

    def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> McpCallResult:
        """调用指定 MCP 工具并返回结构化内容。"""
        res = self.transport.request(
            "tools/call",
            {"name": name, "arguments": dict(arguments or {})},
            timeout=timeout,
            cancel_event=cancel_event,
        )
        if not isinstance(res, dict):
            raise McpTransportError(f"MCP tools/call 响应格式异常：{type(res).__name__}")
        raw_content = res.get("content")
        content = [item for item in raw_content if isinstance(item, dict)] if isinstance(raw_content, list) else []
        structured = res.get("structuredContent")
        is_error = bool(res.get("isError", False))
        return McpCallResult(content=content, structured_content=structured, is_error=is_error)

    def list_resources(
        self,
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
        max_pages: int = 100,
    ) -> list[McpResourceInfo]:
        """分页拉取服务端全部资源列表。"""
        resources: list[McpResourceInfo] = []
        cursor: str | None = None
        seen_cursors: set[str] = set()

        for _ in range(max_pages):
            params = {"cursor": cursor} if cursor is not None else {}
            try:
                res = self.transport.request("resources/list", params, timeout=timeout, cancel_event=cancel_event)
            except McpRpcError as e:
                if e.code == _METHOD_NOT_FOUND_CODE and not resources:
                    return []
                raise
            if not isinstance(res, dict):
                raise McpTransportError(f"MCP resources/list 响应格式异常：{type(res).__name__}")
            raw_items = res.get("resources") or []
            if isinstance(raw_items, list):
                for item in raw_items:
                    parsed = _parse_resource_info(item)
                    if parsed is not None:
                        resources.append(parsed)

            next_cursor = res.get("nextCursor")
            if not isinstance(next_cursor, str) or not next_cursor or next_cursor in seen_cursors:
                break
            seen_cursors.add(next_cursor)
            cursor = next_cursor

        return resources

    def read_resource(
        self,
        uri: str,
        *,
        timeout: float | None = None,
        cancel_event: threading.Event | None = None,
    ) -> list[McpResourceContent]:
        """读取指定 URI 的 MCP 资源内容。"""
        res = self.transport.request(
            "resources/read",
            {"uri": uri},
            timeout=timeout,
            cancel_event=cancel_event,
        )
        if not isinstance(res, dict):
            raise McpTransportError(f"MCP resources/read 响应格式异常：{type(res).__name__}")
        raw_contents = res.get("contents") or []
        out: list[McpResourceContent] = []
        if isinstance(raw_contents, list):
            for item in raw_contents:
                parsed = _parse_resource_content(item, uri)
                if parsed is not None:
                    out.append(parsed)
        return out

    def stderr_tail(self, max_chars: int = 2000) -> str:
        return self.transport.stderr_tail(max_chars=max_chars)

    def close(self) -> None:
        self.transport.close()

    def __enter__(self) -> McpClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _should_fallback_to_sse(spec: McpServerSpec, exc: McpHttpStatusError) -> bool:
    if spec.transport != "streamable_http" or not spec.url:
        return False
    if exc.status_code not in (404, 405):
        return False
    path = urlparse(spec.url).path.rstrip("/").lower()
    return path.endswith("/sse")


def connect_mcp_client(
    spec: McpServerSpec,
    *,
    workspace: Path | None = None,
    base_env: Mapping[str, str] | None = None,
    http_client: httpx.Client | None = None,
    timeout: float | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[McpClient, McpServerInfo]:
    """根据服务规格建立传输并完成 MCP initialize 握手；必要时对 /sse 自动回退旧版 SSE。"""
    handshake_timeout = spec.handshake_timeout if timeout is None else float(timeout)
    transport = create_transport(spec, workspace=workspace, base_env=base_env, http_client=http_client)
    client = McpClient(transport)
    try:
        info = client.initialize(timeout=handshake_timeout, cancel_event=cancel_event)
        return client, info
    except McpHttpStatusError as e:
        if _should_fallback_to_sse(spec, e):
            client.close()
            logger.info("MCP 服务 '%s' 的 Streamable HTTP 返回 %d，回退为旧版 SSE 重试", spec.name, e.status_code)
            sse_transport = create_transport(
                spec,
                workspace=workspace,
                base_env=base_env,
                http_client=http_client,
                transport_override="sse",
            )
            sse_client = McpClient(sse_transport)
            try:
                info = sse_client.initialize(timeout=handshake_timeout, cancel_event=cancel_event)
                return sse_client, info
            except Exception:
                sse_client.close()
                raise
        client.close()
        raise
    except Exception:
        client.close()
        raise
