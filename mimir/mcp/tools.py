"""MCP 工具桥接与 McpManager：并行连接、自适应直绑/延迟暴露、Pydantic Schema 转换与安全包裹。"""
from __future__ import annotations

import base64
import fnmatch
import functools
import hashlib
import json
import keyword
import logging
import operator
import re
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ConfigDict, Field, create_model
from rich.console import Console

from ..approval import ApprovalPolicy
from ..tools._common import (
    ToolResult,
    current_tool_call_id,
    fail,
    sanitize_filename_part,
    set_meta,
    truncate_output,
    wrap_external_data,
)
from ..tools.context import ToolContext
from .client import McpCallResult, McpClient, McpResourceContent, McpServerInfo, McpToolInfo, connect_mcp_client
from .config import (
    McpConfigLoadResult,
    McpServerSpec,
    McpTrustStore,
    TrustPromptFn,
    load_mcp_configs,
    resolve_server_trust,
)
from .transport import (
    McpCancelledError,
    McpError,
    McpRpcError,
    McpTimeoutError,
    McpTransportError,
)

logger = logging.getLogger(__name__)

MAX_TOOL_NAME_LEN = 64
_TOOL_NAME_SAFE_RE = re.compile(r"[^A-Za-z0-9_-]")
_RESERVED_MODEL_ATTRS = frozenset(dir(BaseModel)) | {"model_config", "model_fields", "model_computed_fields"}

ServerStatus = Literal["connected", "untrusted", "disabled", "error"]
ExposureMode = Literal["none", "direct", "deferred"]
ClientConnector = Callable[[McpServerSpec], tuple[McpClient, McpServerInfo]]


# ==================== 合规工具命名 ====================


def sanitize_mcp_identifier(raw: str, fallback: str = "item") -> str:
    cleaned = _TOOL_NAME_SAFE_RE.sub("_", str(raw or "")).strip("_")
    return cleaned or fallback


def mcp_tool_name(server: str, tool: str) -> str:
    """生成符合 OpenAI/Anthropic/Gemini 64 字符上限的 MCP 工具名：mcp__{server}__{tool}。

    超过 64 字符时保留前 55 字符 + '_' + 8 位确定性 SHA-256 前缀（共 64 字符）。
    """
    clean_server = sanitize_mcp_identifier(server, "server")
    clean_tool = sanitize_mcp_identifier(tool, "tool")
    full = f"mcp__{clean_server}__{clean_tool}"
    if len(full) <= MAX_TOOL_NAME_LEN:
        return full
    digest = hashlib.sha256(f"{server}\0{tool}".encode()).hexdigest()[:8]
    return f"{full[:55]}_{digest}"


# ==================== JSON Schema -> 动态 Pydantic BaseModel ====================


def _resolve_ref(ref: str, root: Mapping[str, Any]) -> Mapping[str, Any] | None:
    if not ref.startswith("#/"):
        return None
    cur: Any = root
    for part in ref[2:].split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, Mapping) and key in cur:
            cur = cur[key]
        else:
            return None
    return cur if isinstance(cur, Mapping) else None


def _safe_field_name(prop_name: str, index: int, used: set[str]) -> tuple[str, bool]:
    """把任意 JSON 属性名映射为合法 Pydantic 字段名，返回 (字段名, 是否需要 alias)。"""
    is_valid = (
        prop_name.isidentifier()
        and not keyword.iskeyword(prop_name)
        and not prop_name.startswith("_")
        and not prop_name.startswith("model_")
        and prop_name not in _RESERVED_MODEL_ATTRS
    )
    if is_valid and prop_name not in used:
        used.add(prop_name)
        return prop_name, False
    candidate = f"arg_{index}"
    while candidate in used:
        index += 1
        candidate = f"arg_{index}"
    used.add(candidate)
    return candidate, True


def _allows_null(schema: Mapping[str, Any]) -> bool:
    t = schema.get("type")
    if t == "null" or (isinstance(t, list) and "null" in t):
        return True
    for comb in ("anyOf", "oneOf"):
        variants = schema.get(comb)
        if isinstance(variants, list):
            if any(isinstance(v, Mapping) and v.get("type") == "null" for v in variants):
                return True
    return False


def _json_schema_to_type(
    schema: Any,
    root: Mapping[str, Any],
    name_hint: str,
    depth: int = 0,
) -> Any:
    if depth > 6 or not isinstance(schema, Mapping):
        return Any

    if "$ref" in schema and isinstance(schema["$ref"], str):
        target = _resolve_ref(schema["$ref"], root)
        if target is not None:
            return _json_schema_to_type(target, root, name_hint, depth + 1)
        return Any

    if "enum" in schema and isinstance(schema["enum"], list) and schema["enum"]:
        vals = schema["enum"]
        if all(isinstance(v, (str, int, float, bool)) or v is None for v in vals):
            return Literal[tuple(vals)]  # type: ignore[valid-type]
        return Any

    for comb in ("anyOf", "oneOf"):
        variants = schema.get(comb)
        if isinstance(variants, list) and variants:
            mapped = [
                _json_schema_to_type(v, root, f"{name_hint}_{i}", depth + 1)
                for i, v in enumerate(variants)
            ]
            # 过滤重复并组装 Union
            unique: list[Any] = []
            for m in mapped:
                if m not in unique:
                    unique.append(m)
            if not unique or Any in unique:
                return Any
            if len(unique) == 1:
                return unique[0]
            return functools.reduce(operator.or_, unique)

    if "allOf" in schema and isinstance(schema["allOf"], list):
        return dict[str, Any]

    t = schema.get("type")
    if isinstance(t, list) and t:
        mapped = [_json_schema_to_type({**schema, "type": sub}, root, name_hint, depth + 1) for sub in t]
        unique = []
        for m in mapped:
            if m not in unique:
                unique.append(m)
        if not unique or Any in unique:
            return Any
        if len(unique) == 1:
            return unique[0]
        return functools.reduce(operator.or_, unique)

    if t == "string":
        return str
    if t == "integer":
        return int
    if t == "number":
        return float
    if t == "boolean":
        return bool
    if t == "null":
        return type(None)
    if t == "array":
        items = schema.get("items")
        if isinstance(items, Mapping):
            item_t = _json_schema_to_type(items, root, f"{name_hint}_item", depth + 1)
            return list[item_t]  # type: ignore[valid-type]
        return list[Any]
    if t == "object" or "properties" in schema:
        props = schema.get("properties")
        if isinstance(props, Mapping) and props:
            nested_model, _, _ = _build_pydantic_model(f"{name_hint}_Obj", schema, root=root, depth=depth + 1)
            return nested_model
        return dict[str, Any]
    return Any


def _build_pydantic_model(
    model_name: str,
    schema: Mapping[str, Any] | None,
    *,
    root: Mapping[str, Any] | None = None,
    depth: int = 0,
) -> tuple[type[BaseModel], dict[str, str], set[str]]:
    """将 JSON Schema 转为动态 Pydantic BaseModel。

    返回 (BaseModel 类, {安全字段名: 原始 JSON 键名}, {未显式传值时应省略 None 的原始键名集合})。
    复杂组合类型（顶层 oneOf/anyOf/allOf）或畸形 schema 安全降级为 ConfigDict(extra="allow")。
    """
    safe_model_name = sanitize_mcp_identifier(model_name, "McpArgs")
    if not isinstance(schema, Mapping) or not schema:
        model = create_model(safe_model_name, __config__=ConfigDict(extra="allow"))
        return model, {}, set()

    root_schema = root if root is not None else schema
    has_top_combinator = any(k in schema for k in ("oneOf", "anyOf", "allOf"))
    raw_props = schema.get("properties")
    if has_top_combinator and not isinstance(raw_props, Mapping):
        model = create_model(safe_model_name, __config__=ConfigDict(extra="allow"))
        return model, {}, set()

    extra_policy: Literal["allow", "ignore", "forbid"] = (
        "allow" if (has_top_combinator or schema.get("additionalProperties", True) is not False) else "ignore"
    )
    if not isinstance(raw_props, Mapping) or not raw_props:
        model = create_model(safe_model_name, __config__=ConfigDict(extra=extra_policy))
        return model, {}, set()

    required_raw = schema.get("required")
    required_set = {str(x) for x in required_raw} if isinstance(required_raw, list) else set()

    fields: dict[str, Any] = {}
    name_to_raw: dict[str, str] = {}
    omittable_none: set[str] = set()
    used_names: set[str] = set()

    for idx, (prop_name, prop_schema) in enumerate(raw_props.items()):
        if not isinstance(prop_name, str) or not prop_name:
            continue
        p_schema = prop_schema if isinstance(prop_schema, Mapping) else {}
        field_name, needs_alias = _safe_field_name(prop_name, idx, used_names)
        name_to_raw[field_name] = prop_name

        py_type = _json_schema_to_type(p_schema, root_schema, f"{safe_model_name}_{field_name}", depth)
        desc = p_schema.get("description") if isinstance(p_schema.get("description"), str) else None
        field_kwargs: dict[str, Any] = {}
        if desc:
            field_kwargs["description"] = desc
        if needs_alias:
            field_kwargs["alias"] = prop_name

        if prop_name in required_set:
            fields[field_name] = (py_type, Field(..., **field_kwargs))
        elif "default" in p_schema:
            default_val = p_schema["default"]
            if default_val is None and py_type is not Any:
                py_type = py_type | None
            fields[field_name] = (py_type, Field(default=default_val, **field_kwargs))
        else:
            if not _allows_null(p_schema):
                omittable_none.add(prop_name)
            opt_type = Any if py_type is Any else (py_type | None)
            fields[field_name] = (opt_type, Field(default=None, **field_kwargs))

    try:
        model = create_model(
            safe_model_name,
            __config__=ConfigDict(extra=extra_policy, populate_by_name=True),
            **fields,
        )
        return model, name_to_raw, omittable_none
    except Exception as e:  # noqa: BLE001
        logger.warning("构造 MCP 工具 '%s' 的 Pydantic Schema 失败，降级为宽松模型：%s", model_name, e)
        fallback = create_model(safe_model_name, __config__=ConfigDict(extra="allow"))
        return fallback, {}, set()


def schema_to_pydantic_model(model_name: str, schema: Mapping[str, Any] | None) -> type[BaseModel]:
    """将 MCP inputSchema 转为兼容 model_validate() 的动态 Pydantic BaseModel。"""
    model, _, _ = _build_pydantic_model(model_name, schema)
    return model


def _to_plain_json_value(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return {k: _to_plain_json_value(v) for k, v in value.model_dump(by_alias=True, exclude_none=True).items()}
    if isinstance(value, dict):
        return {k: _to_plain_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_plain_json_value(v) for v in value]
    return value


# ==================== MCP 输出格式化、<external-data> 包裹与落盘 ====================


def _base64_byte_size(b64_text: str) -> int:
    cleaned = "".join(b64_text.split())
    if not cleaned:
        return 0
    try:
        return len(base64.b64decode(cleaned, validate=False))
    except Exception:
        return len(cleaned.encode("utf-8"))


def _format_binary_placeholder(mime_type: str, b64_data: str) -> str:
    mime = mime_type.strip() or "application/octet-stream"
    size = _base64_byte_size(b64_data)
    return f"[二进制内容: {mime}, {size} bytes]"


def format_call_result_body(result: McpCallResult) -> str:
    """将 MCP tools/call 返回的内容块与 structuredContent 转为可读文本。"""
    parts: list[str] = []
    for block in result.content:
        btype = str(block.get("type") or "")
        if btype == "text":
            text = block.get("text")
            if text is not None:
                parts.append(str(text))
        elif btype in ("image", "audio"):
            parts.append(_format_binary_placeholder(str(block.get("mimeType") or btype), str(block.get("data") or "")))
        elif btype == "resource":
            res = block.get("resource")
            if isinstance(res, dict):
                uri = str(res.get("uri") or "")
                if res.get("text") is not None:
                    prefix = f"[{uri}]\n" if uri else ""
                    parts.append(f"{prefix}{res['text']}")
                elif res.get("blob") is not None:
                    parts.append(_format_binary_placeholder(str(res.get("mimeType") or ""), str(res.get("blob") or "")))
                else:
                    parts.append(json.dumps(res, ensure_ascii=False))
            else:
                parts.append(json.dumps(block, ensure_ascii=False))
        elif "data" in block and isinstance(block["data"], str):
            parts.append(_format_binary_placeholder(str(block.get("mimeType") or ""), block["data"]))
        else:
            parts.append(json.dumps(block, ensure_ascii=False))

    if result.structured_content is not None:
        structured_json = json.dumps(result.structured_content, ensure_ascii=False, indent=2)
        if not parts:
            parts.append(structured_json)
        elif structured_json not in parts:
            parts.append(structured_json)

    body = "\n\n".join(p for p in parts if p != "")
    return body if body else "(无输出)"


def format_resource_contents_body(contents: Sequence[McpResourceContent]) -> str:
    if not contents:
        return "(资源内容为空)"
    parts: list[str] = []
    multi = len(contents) > 1
    for item in contents:
        header = f"[{item.uri}]" + (f" ({item.mime_type})" if item.mime_type else "") + "\n" if multi else ""
        if item.text is not None:
            parts.append(f"{header}{item.text}")
        elif item.blob is not None:
            parts.append(f"{header}{_format_binary_placeholder(item.mime_type, item.blob)}")
        else:
            parts.append(f"{header}(空)")
    return "\n\n".join(parts)


def _one_line_summary(text: str, max_chars: int = 100) -> str:
    collapsed = " ".join((text or "").split())
    if not collapsed:
        return "（无描述）"
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 1] + "…"


# ==================== 服务状态与 McpManager ====================


@dataclass
class McpServerState:
    """单个 MCP 服务的运行时连接状态与工具清单。"""

    spec: McpServerSpec
    status: ServerStatus = "disabled"
    error: str = ""
    server_info: McpServerInfo | None = None
    tools: list[McpToolInfo] = field(default_factory=list)
    client: McpClient | None = None
    exposure: ExposureMode = "none"
    _captured_stderr: str = ""

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def connected(self) -> bool:
        return self.status == "connected" and self.client is not None

    @property
    def supports_resources(self) -> bool:
        return bool(self.connected and self.server_info is not None and self.server_info.supports_resources)

    def stderr_tail(self, max_chars: int = 2000) -> str:
        if self.client is not None:
            tail = self.client.stderr_tail(max_chars=max_chars)
            if tail:
                return tail
        if max_chars <= 0 or len(self._captured_stderr) <= max_chars:
            return self._captured_stderr
        return self._captured_stderr[-max_chars:]


class _McpInspectArgs(BaseModel):
    server: str = Field(..., description="MCP 服务名称")
    tool: str = Field(..., description="该服务下的工具名称")


class _McpCallArgs(BaseModel):
    server: str = Field(..., description="MCP 服务名称")
    tool: str = Field(..., description="该服务下的工具名称")
    arguments: dict[str, Any] = Field(default_factory=dict, description="传给 MCP 工具的参数对象（JSON 键值对）")


class _McpListResourcesArgs(BaseModel):
    server: str = Field(..., description="支持 resources 能力的 MCP 服务名称")


class _McpReadResourceArgs(BaseModel):
    server: str = Field(..., description="MCP 服务名称")
    uri: str = Field(..., description="要读取的资源 URI")


class McpManager:
    """管理全部 MCP 服务的加载、信任确认、并行连接、自适应工具暴露与生命周期清理。"""

    def __init__(
        self,
        *,
        workspace: Path,
        home: Path,
        tool_ctx: ToolContext,
        direct_tool_limit: int = 20,
        max_output_chars: int = 8000,
        output_dir: Path | None = None,
        config_servers: Mapping[str, Mapping[str, Any]] | None = None,
        config_path: Path | None = None,
        enabled: bool = True,
        trust_store: McpTrustStore | None = None,
        connector: ClientConnector | None = None,
    ) -> None:
        self.workspace = Path(workspace).expanduser().resolve()
        self.home = Path(home).expanduser().resolve()
        self.tool_ctx = tool_ctx
        self.direct_tool_limit = max(0, int(direct_tool_limit))
        self.max_output_chars = max(100, int(max_output_chars))
        self.output_dir = output_dir
        self._config_servers = dict(config_servers or {})
        self._config_path = config_path
        self.enabled = enabled
        self.trust_store = trust_store or McpTrustStore(home=self.home)
        self._connector = connector or self._default_connect

        self._lock = threading.RLock()
        self._closed = False
        self.load_errors: list[str] = []
        self.load_warnings: list[str] = []
        self.servers: dict[str, McpServerState] = {}
        self._direct_map: dict[str, tuple[str, McpToolInfo]] = {}

    def _default_connect(self, spec: McpServerSpec) -> tuple[McpClient, McpServerInfo]:
        return connect_mcp_client(spec, workspace=self.workspace)

    # ---------- 加载与并行连接 ----------

    def start(
        self,
        *,
        interactive: bool = False,
        prompt_fn: TrustPromptFn | None = None,
        console: Console | None = None,
    ) -> None:
        """读取三层配置、执行项目级 stdio 信任检查并并行连接所有允许的服务（永不抛异常阻断启动）。"""
        if not self.enabled:
            return
        loaded = self._load_configs()
        self._apply_loaded_and_connect(
            loaded,
            target_names=None,
            interactive=interactive,
            prompt_fn=prompt_fn,
            console=console,
        )

    def reconnect(
        self,
        server_name: str | None = None,
        *,
        interactive: bool = True,
        prompt_fn: TrustPromptFn | None = None,
        console: Console | None = None,
    ) -> list[McpServerState]:
        """重新加载配置并重连指定服务（或全部服务），返回受影响的服务状态列表。"""
        if not self.enabled:
            return []
        loaded = self._load_configs()
        if server_name is not None and server_name not in loaded.servers:
            # 仍保留已有状态，调用方可据此提示“未找到该服务”
            return []
        target = {server_name} if server_name is not None else None
        return self._apply_loaded_and_connect(
            loaded,
            target_names=target,
            interactive=interactive,
            prompt_fn=prompt_fn,
            console=console,
        )

    def _load_configs(self) -> McpConfigLoadResult:
        return load_mcp_configs(
            workspace=self.workspace,
            home=self.home,
            config_servers=self._config_servers,
            config_path=self._config_path,
        )

    def _connect_one(self, spec: McpServerSpec) -> McpServerState:
        client: McpClient | None = None
        try:
            client, info = self._connector(spec)
            raw_tools = client.list_tools(timeout=spec.handshake_timeout) if info.supports_tools else []
            filtered = [t for t in raw_tools if spec.is_tool_allowed(t.name)]
            return McpServerState(
                spec=spec,
                status="connected",
                server_info=info,
                tools=filtered,
                client=client,
            )
        except Exception as e:  # noqa: BLE001 — 单服务失败绝不阻断启动
            captured = ""
            if client is not None:
                captured = client.stderr_tail(max_chars=2000)
                try:
                    client.close()
                except Exception:
                    pass
            msg = str(e).strip() or type(e).__name__
            logger.warning("连接 MCP 服务 '%s' 失败：%s", spec.name, msg)
            return McpServerState(
                spec=spec,
                status="error",
                error=msg,
                _captured_stderr=captured,
            )

    def _apply_loaded_and_connect(
        self,
        loaded: McpConfigLoadResult,
        *,
        target_names: set[str] | None,
        interactive: bool,
        prompt_fn: TrustPromptFn | None,
        console: Console | None,
    ) -> list[McpServerState]:
        with self._lock:
            self._closed = False
            self.load_errors = list(loaded.errors)
            self.load_warnings = list(loaded.warnings)

            # 关闭即将被重连或已从配置中移除的旧连接
            to_close: list[McpClient] = []
            for name, old_state in list(self.servers.items()):
                if target_names is None or name in target_names or name not in loaded.servers:
                    if old_state.client is not None:
                        to_close.append(old_state.client)
                    if target_names is None or name not in loaded.servers:
                        self.servers.pop(name, None)

        for old_client in to_close:
            try:
                old_client.close()
            except Exception:
                pass

        specs_to_process = [
            spec
            for name, spec in loaded.servers.items()
            if target_names is None or name in target_names
        ]
        trust_res = resolve_server_trust(
            specs_to_process,
            self.trust_store,
            interactive=interactive,
            workspace=self.workspace,
            prompt_fn=prompt_fn,
            console=console,
        )
        if trust_res.warnings:
            with self._lock:
                self.load_warnings.extend(trust_res.warnings)

        new_states: dict[str, McpServerState] = {}
        for spec in specs_to_process:
            if not spec.enabled:
                new_states[spec.name] = McpServerState(spec=spec, status="disabled")
        for spec in trust_res.untrusted:
            new_states[spec.name] = McpServerState(
                spec=spec,
                status="untrusted",
                error="项目级 stdio 服务尚未获得用户信任",
            )

        if trust_res.allowed:
            workers = min(8, len(trust_res.allowed))
            if workers == 1:
                st = self._connect_one(trust_res.allowed[0])
                new_states[st.name] = st
            else:
                with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="mimir-mcp-conn") as pool:
                    futures = [pool.submit(self._connect_one, spec) for spec in trust_res.allowed]
                    for fut in futures:
                        st = fut.result()
                        new_states[st.name] = st

        with self._lock:
            # 保持与配置文件一致的服务顺序
            ordered: dict[str, McpServerState] = {}
            for name in loaded.servers:
                if name in new_states:
                    ordered[name] = new_states[name]
                elif name in self.servers:
                    ordered[name] = self.servers[name]
            self.servers = ordered
            self._recompute_exposure_locked()
            return [self.servers[s.name] for s in specs_to_process if s.name in self.servers]

    def _recompute_exposure_locked(self) -> None:
        """按 direct_tool_limit 与各服务 defer 配置划分直绑与延迟暴露，并分配唯一工具名。"""
        for st in self.servers.values():
            st.exposure = "none"

        connected_with_tools = [st for st in self.servers.values() if st.connected and st.tools]
        auto_candidates: list[tuple[int, McpServerState]] = []
        pinned_direct: list[McpServerState] = []

        for idx, st in enumerate(connected_with_tools):
            if st.spec.defer is True:
                st.exposure = "deferred"
            elif st.spec.defer is False:
                pinned_direct.append(st)
            else:
                auto_candidates.append((idx, st))

        total_non_deferred = sum(len(st.tools) for st in pinned_direct) + sum(
            len(st.tools) for _, st in auto_candidates
        )
        if total_non_deferred <= self.direct_tool_limit:
            for st in pinned_direct:
                st.exposure = "direct"
            for _, st in auto_candidates:
                st.exposure = "direct"
        else:
            remaining = self.direct_tool_limit
            for st in pinned_direct:
                st.exposure = "direct"
                remaining -= len(st.tools)
            # 优先直绑工具数较少的服务，大工具集服务自动转为延迟模式
            for _, st in sorted(auto_candidates, key=lambda pair: (len(pair[1].tools), pair[0])):
                if remaining >= len(st.tools):
                    st.exposure = "direct"
                    remaining -= len(st.tools)
                else:
                    st.exposure = "deferred"

        direct_map: dict[str, tuple[str, McpToolInfo]] = {}
        for st in self.servers.values():
            if st.exposure != "direct":
                continue
            for tool_info in st.tools:
                qname = mcp_tool_name(st.name, tool_info.name)
                if qname in direct_map:
                    digest = hashlib.sha256(f"{st.name}\0{tool_info.name}".encode()).hexdigest()[:8]
                    qname = f"{qname[:55]}_{digest}"
                direct_map[qname] = (st.name, tool_info)
        self._direct_map = direct_map

    # ---------- 查询接口（供审批、子智能体、/plan、/mcp 使用） ----------

    @property
    def has_deferred_tools(self) -> bool:
        with self._lock:
            return any(st.exposure == "deferred" and st.tools for st in self.servers.values())

    @property
    def has_resource_servers(self) -> bool:
        with self._lock:
            return any(st.supports_resources for st in self.servers.values())

    def server_states(self) -> list[McpServerState]:
        with self._lock:
            return list(self.servers.values())

    def get_server(self, name: str) -> McpServerState | None:
        with self._lock:
            return self.servers.get(name)

    def qualified_tool_name(self, server: str, tool: str) -> str:
        return mcp_tool_name(server, tool)

    def find_tool(self, server: str, tool: str) -> tuple[McpServerState, McpToolInfo] | None:
        with self._lock:
            st = self.servers.get(server)
            if st is None or not st.connected:
                return None
            for t in st.tools:
                if t.name == tool:
                    return st, t
            return None

    def is_tool_read_only(self, server: str, tool: str) -> bool:
        with self._lock:
            st = self.servers.get(server)
            if st is None or not st.connected:
                return False
            if not any(t.name == tool for t in st.tools):
                return False
            return st.spec.is_tool_read_only(tool)

    def is_server_read_only(self, server: str) -> bool:
        with self._lock:
            st = self.servers.get(server)
            return bool(st is not None and st.connected and st.spec.read_only)

    def direct_approval_required(self) -> set[str]:
        """返回所有需要默认人工确认的直绑 MCP 工具名集合。"""
        with self._lock:
            required: set[str] = set()
            for qname, (srv_name, tool_info) in self._direct_map.items():
                st = self.servers.get(srv_name)
                if st is not None and not st.spec.is_tool_read_only(tool_info.name):
                    required.add(qname)
            return required

    def has_readonly_deferred_tools(self) -> bool:
        with self._lock:
            for st in self.servers.values():
                if st.exposure == "deferred" and any(st.spec.is_tool_read_only(t.name) for t in st.tools):
                    return True
            return False

    def call_approval_key(self, args: Mapping[str, Any]) -> str:
        server = str(args.get("server") or "").strip()
        tool = str(args.get("tool") or "").strip()
        if not server or not tool:
            return "mcp_call"
        return mcp_tool_name(server, tool)

    def resource_approval_key(self, args: Mapping[str, Any]) -> str:
        server = str(args.get("server") or "").strip()
        if not server:
            return "mcp_read_resource"
        return mcp_tool_name(server, "read_resource")

    def build_approval_arg_rules(
        self,
        get_policy: Callable[[], ApprovalPolicy],
    ) -> dict[str, Callable[[dict], bool]]:
        """构造供 ApprovalPolicy.arg_rules 使用的参数级审批规则（按具体 mcp__{server}__{tool} 粒度）。"""

        def mcp_call_needs_approval(args: dict) -> bool:
            server = str(args.get("server") or "").strip()
            tool = str(args.get("tool") or "").strip()
            if not server or not tool:
                return False
            # 未找到或未连接的服务交给工具本身返回清晰错误，不弹无意义审批框
            if self.find_tool(server, tool) is None:
                return False
            policy = get_policy()
            key = mcp_tool_name(server, tool)
            if key in policy.session_allowed:
                return False
            if key in policy.required:
                return True
            return not self.is_tool_read_only(server, tool)

        def mcp_read_resource_needs_approval(args: dict) -> bool:
            server = str(args.get("server") or "").strip()
            if not server:
                return False
            st = self.get_server(server)
            if st is None or not st.connected:
                return False
            policy = get_policy()
            key = self.resource_approval_key(args)
            if key in policy.session_allowed:
                return False
            if key in policy.required:
                return True
            return not st.spec.read_only

        return {
            "mcp_call": mcp_call_needs_approval,
            "mcp_read_resource": mcp_read_resource_needs_approval,
        }

    # ---------- 延迟目录渲染（拼入 <project-context>） ----------

    def render_deferred_catalog(self) -> str:
        """渲染紧凑的延迟 MCP 工具目录，供首轮 <project-context> 注入。"""
        with self._lock:
            deferred = [st for st in self.servers.values() if st.exposure == "deferred" and st.tools]
        if not deferred:
            return ""
        lines = [
            "## [延迟加载的 MCP 工具]",
            "以下 MCP 工具未直接加载参数定义。调用前请先用 `mcp_inspect(server, tool)` 查看完整参数 Schema，"
            "再用 `mcp_call(server, tool, arguments)` 执行。",
            "",
        ]
        for st in deferred:
            ro_note = "（只读）" if st.spec.read_only else ""
            lines.append(f"- **{st.name}**{ro_note}（{len(st.tools)} 个工具）：")
            for tool_info in st.tools:
                ro_tag = " [只读]" if (not st.spec.read_only and st.spec.is_tool_read_only(tool_info.name)) else ""
                lines.append(f"  - `{tool_info.name}`{ro_tag}: {_one_line_summary(tool_info.description)}")
        return "\n".join(lines)

    # ---------- 工具执行与 LangChain BaseTool 构造 ----------

    def _spill_path(self, label: str) -> Path | None:
        if self.output_dir is None:
            return None
        session_part = sanitize_filename_part(self.tool_ctx.session_id or "session")
        call_part = sanitize_filename_part(current_tool_call_id.get() or "call")
        return self.output_dir / session_part / f"{call_part}_{sanitize_filename_part(label)}.txt"

    def invoke_tool(
        self,
        server: str,
        tool: str,
        arguments: dict[str, Any] | None = None,
        *,
        require_read_only: bool = False,
        allowed_servers: set[str] | None = None,
        allowed_tools: Mapping[str, set[str]] | None = None,
    ) -> ToolResult:
        """执行指定 MCP 工具调用，统一处理取消、异常、<external-data> 包裹与超长落盘。"""
        if allowed_servers is not None and server not in allowed_servers:
            return fail(f"当前上下文不允许调用 MCP 服务 '{server}'")
        if allowed_tools is not None:
            server_allowed = allowed_tools.get(server)
            if server_allowed is None or tool not in server_allowed:
                return fail(f"当前上下文不允许调用 MCP 工具 '{server}/{tool}'")
        found = self.find_tool(server, tool)
        if found is None:
            st = self.get_server(server)
            if st is None:
                return fail(f"未知的 MCP 服务 '{server}'")
            if not st.connected:
                reason = f"（{st.error}）" if st.error else ""
                return fail(f"MCP 服务 '{server}' 当前未连接（状态：{st.status}）{reason}")
            return fail(f"MCP 服务 '{server}' 中不存在工具 '{tool}'")

        st, _tool_info = found
        if require_read_only and not st.spec.is_tool_read_only(tool):
            return fail(f"只读模式不允许调用非只读 MCP 工具 '{server}/{tool}'")

        assert st.client is not None
        try:
            call_res = st.client.call_tool(
                tool,
                dict(arguments or {}),
                timeout=st.spec.timeout,
                cancel_event=self.tool_ctx.cancel_event,
            )
        except McpCancelledError:
            return fail(f"MCP 工具 '{server}/{tool}' 调用已取消")
        except McpTimeoutError as e:
            return fail(f"MCP 工具 '{server}/{tool}' 调用超时：{e}")
        except McpRpcError as e:
            return fail(f"MCP 工具 '{server}/{tool}' 返回错误：{e}")
        except (McpTransportError, McpError) as e:
            return fail(f"MCP 服务 '{server}' 通信失败：{e}")

        body = format_call_result_body(call_res)
        wrapped = wrap_external_data(f"mcp://{server}/{tool}", body)
        spill = self._spill_path(f"mcp_{server}_{tool}")
        final_text = truncate_output(wrapped, self.max_output_chars, keep="head_tail", spill_to=spill)
        return ToolResult(final_text, is_error=call_res.is_error)

    def inspect_tool(
        self,
        server: str,
        tool: str,
        *,
        allowed_servers: set[str] | None = None,
        allowed_tools: Mapping[str, set[str]] | None = None,
    ) -> ToolResult:
        if allowed_servers is not None and server not in allowed_servers:
            return fail(f"当前上下文不允许查看 MCP 服务 '{server}'")
        if allowed_tools is not None:
            server_allowed = allowed_tools.get(server)
            if server_allowed is None or tool not in server_allowed:
                return fail(f"当前上下文不允许查看 MCP 工具 '{server}/{tool}'")
        found = self.find_tool(server, tool)
        if found is None:
            st = self.get_server(server)
            if st is None:
                return fail(f"未知的 MCP 服务 '{server}'")
            if not st.connected:
                return fail(f"MCP 服务 '{server}' 当前未连接（状态：{st.status}）")
            return fail(f"MCP 服务 '{server}' 中不存在工具 '{tool}'")

        st, info = found
        ro_text = "是（用户配置免批）" if st.spec.is_tool_read_only(tool) else "否（默认需要确认）"
        schema_json = json.dumps(info.input_schema, ensure_ascii=False, indent=2)
        text = (
            f"MCP 工具：{server} / {info.name}\n"
            f"只读：{ro_text}\n"
            f"描述：{info.description or '（无描述）'}\n\n"
            f"参数 Schema (JSON Schema)：\n```json\n{schema_json}\n```"
        )
        return ToolResult(text)

    def list_server_resources(self, server: str) -> ToolResult:
        st = self.get_server(server)
        if st is None:
            return fail(f"未知的 MCP 服务 '{server}'")
        if not st.connected or st.client is None:
            return fail(f"MCP 服务 '{server}' 当前未连接（状态：{st.status}）")
        if not st.supports_resources:
            return fail(f"MCP 服务 '{server}' 未声明支持 resources 能力")
        try:
            items = st.client.list_resources(timeout=st.spec.timeout, cancel_event=self.tool_ctx.cancel_event)
        except McpCancelledError:
            return fail(f"读取 MCP 服务 '{server}' 资源列表已取消")
        except McpError as e:
            return fail(f"获取 MCP 服务 '{server}' 资源列表失败：{e}")

        if not items:
            body = "(暂无可用资源)"
        else:
            lines = []
            for item in items:
                meta = f" [{item.mime_type}]" if item.mime_type else ""
                name = f" {item.name}" if item.name else ""
                desc = f" — {_one_line_summary(item.description, 120)}" if item.description else ""
                lines.append(f"- {item.uri}{name}{meta}{desc}")
            body = "\n".join(lines)
        wrapped = wrap_external_data(f"mcp://{server}/resources", body)
        spill = self._spill_path(f"mcp_{server}_resources")
        return ToolResult(truncate_output(wrapped, self.max_output_chars, keep="head_tail", spill_to=spill))

    def read_server_resource(self, server: str, uri: str, *, require_read_only: bool = False) -> ToolResult:
        st = self.get_server(server)
        if st is None:
            return fail(f"未知的 MCP 服务 '{server}'")
        if not st.connected or st.client is None:
            return fail(f"MCP 服务 '{server}' 当前未连接（状态：{st.status}）")
        if not st.supports_resources:
            return fail(f"MCP 服务 '{server}' 未声明支持 resources 能力")
        if require_read_only and not st.spec.read_only:
            return fail(f"只读模式不允许读取非只读 MCP 服务 '{server}' 的资源")
        try:
            contents = st.client.read_resource(uri, timeout=st.spec.timeout, cancel_event=self.tool_ctx.cancel_event)
        except McpCancelledError:
            return fail(f"读取 MCP 资源 '{server}/{uri}' 已取消")
        except McpError as e:
            return fail(f"读取 MCP 资源 '{server}/{uri}' 失败：{e}")

        body = format_resource_contents_body(contents)
        wrapped = wrap_external_data(f"mcp://{server}/resource/{uri}", body)
        spill = self._spill_path(f"mcp_{server}_resource")
        return ToolResult(truncate_output(wrapped, self.max_output_chars, keep="head_tail", spill_to=spill))

    def _build_direct_tool(self, qname: str, server_name: str, tool_info: McpToolInfo, *, is_ro: bool) -> BaseTool:
        schema_model, name_to_raw, omittable_none = _build_pydantic_model(f"{qname}_Args", tool_info.input_schema)

        def _invoke(**kwargs: Any) -> ToolResult:
            payload: dict[str, Any] = {}
            for k, v in kwargs.items():
                raw_key = name_to_raw.get(k, k)
                if v is None and raw_key in omittable_none:
                    continue
                payload[raw_key] = _to_plain_json_value(v)
            return self.invoke_tool(server_name, tool_info.name, payload)

        desc = tool_info.description or f"调用 MCP 服务 {server_name} 的工具 {tool_info.name}"
        t = StructuredTool.from_function(
            func=_invoke,
            name=qname,
            description=f"[MCP:{server_name}] {desc}",
            args_schema=schema_model,
        )
        set_meta(t, read_only=is_ro, approval_default=not is_ro)
        meta = dict(t.metadata or {})
        meta["mcp_server"] = server_name
        meta["mcp_tool"] = tool_info.name
        meta["mcp_direct"] = True
        t.metadata = meta
        return t

    def build_deferred_gateway_tools(
        self,
        *,
        require_read_only: bool = False,
        allowed_servers: set[str] | None = None,
        allowed_tools: Mapping[str, set[str]] | None = None,
        disabled: Iterable[str] = (),
    ) -> list[BaseTool]:
        """构建 mcp_inspect 与 mcp_call 网关工具（支持为主智能体或受限子智能体构建）。"""
        disabled_set = set(disabled)
        out: list[BaseTool] = []

        if "mcp_inspect" not in disabled_set:
            def _inspect(server: str, tool: str) -> ToolResult:
                return self.inspect_tool(
                    server,
                    tool,
                    allowed_servers=allowed_servers,
                    allowed_tools=allowed_tools,
                )

            inspect_tool = StructuredTool.from_function(
                func=_inspect,
                name="mcp_inspect",
                description="查看延迟加载 MCP 工具的完整描述与参数 JSON Schema（只读，调用 mcp_call 前先查阅）。",
                args_schema=_McpInspectArgs,
            )
            set_meta(inspect_tool, read_only=True, approval_default=False)
            meta = dict(inspect_tool.metadata or {})
            meta["mcp_gateway"] = True
            inspect_tool.metadata = meta
            out.append(inspect_tool)

        if "mcp_call" not in disabled_set:
            def _call(server: str, tool: str, arguments: dict[str, Any] | None = None) -> ToolResult:
                return self.invoke_tool(
                    server,
                    tool,
                    arguments or {},
                    require_read_only=require_read_only,
                    allowed_servers=allowed_servers,
                    allowed_tools=allowed_tools,
                )

            def _is_ro(args: dict) -> bool:
                srv = str(args.get("server") or "").strip()
                tl = str(args.get("tool") or "").strip()
                if allowed_servers is not None and srv not in allowed_servers:
                    return False
                if allowed_tools is not None and tl not in allowed_tools.get(srv, set()):
                    return False
                return self.is_tool_read_only(srv, tl)

            call_tool = StructuredTool.from_function(
                func=_call,
                name="mcp_call",
                description=(
                    "按服务名和工具名调用延迟加载的 MCP 工具；请先使用 mcp_inspect 确认参数 Schema。"
                    + ("（当前仅允许调用只读工具）" if require_read_only else "")
                ),
                args_schema=_McpCallArgs,
            )
            set_meta(
                call_tool,
                read_only=require_read_only,
                approval_default=not require_read_only,
                read_only_when=None if require_read_only else _is_ro,
            )
            meta = dict(call_tool.metadata or {})
            meta["mcp_gateway"] = True
            meta["approval_key"] = self.call_approval_key
            call_tool.metadata = meta
            out.append(call_tool)

        return out

    def _build_resource_tools(
        self,
        *,
        require_read_only: bool = False,
        disabled: Iterable[str] = (),
    ) -> list[BaseTool]:
        disabled_set = set(disabled)
        out: list[BaseTool] = []
        if "mcp_list_resources" not in disabled_set:
            list_res_tool = StructuredTool.from_function(
                func=self.list_server_resources,
                name="mcp_list_resources",
                description="列出指定 MCP 服务提供的外部资源 URI 清单（只读）。",
                args_schema=_McpListResourcesArgs,
            )
            set_meta(list_res_tool, read_only=True, approval_default=False)
            meta = dict(list_res_tool.metadata or {})
            meta["mcp_resource"] = True
            list_res_tool.metadata = meta
            out.append(list_res_tool)

        if "mcp_read_resource" not in disabled_set:
            def _read_res(server: str, uri: str) -> ToolResult:
                return self.read_server_resource(server, uri, require_read_only=require_read_only)

            read_res_tool = StructuredTool.from_function(
                func=_read_res,
                name="mcp_read_resource",
                description=(
                    "读取指定 MCP 服务下某个资源 URI 的内容。"
                    + ("（当前仅允许只读服务）" if require_read_only else "")
                ),
                args_schema=_McpReadResourceArgs,
            )
            set_meta(
                read_res_tool,
                read_only=require_read_only,
                approval_default=not require_read_only,
                read_only_when=None
                if require_read_only
                else (lambda args: self.is_server_read_only(str(args.get("server") or "").strip())),
            )
            meta = dict(read_res_tool.metadata or {})
            meta["mcp_resource"] = True
            meta["approval_key"] = self.resource_approval_key
            read_res_tool.metadata = meta
            out.append(read_res_tool)
        return out

    def build_subagent_tools(
        self,
        tools_spec: Literal["readonly", "all"] | Sequence[str],
        *,
        disabled: Iterable[str] = (),
    ) -> list[BaseTool]:
        """按子智能体角色（readonly / all / 自定义列表含 mcp__<server>__* 通配）构造 MCP 工具集。"""
        if not self.enabled:
            return []
        disabled_set = set(disabled)
        if tools_spec == "all":
            return self.build_tools(disabled=disabled_set)

        with self._lock:
            direct_items = list(self._direct_map.items())
            states = dict(self.servers)

        if tools_spec == "readonly":
            tools: list[BaseTool] = []
            for qname, (srv_name, tool_info) in direct_items:
                if qname in disabled_set:
                    continue
                st = states.get(srv_name)
                if st is not None and st.spec.is_tool_read_only(tool_info.name):
                    tools.append(self._build_direct_tool(qname, srv_name, tool_info, is_ro=True))
            if self.has_readonly_deferred_tools():
                tools.extend(self.build_deferred_gateway_tools(require_read_only=True, disabled=disabled_set))
            if any(st.supports_resources for st in states.values()):
                has_ro_res = any(st.supports_resources and st.spec.read_only for st in states.values())
                res_disabled = disabled_set if has_ro_res else (disabled_set | {"mcp_read_resource"})
                tools.extend(self._build_resource_tools(require_read_only=True, disabled=res_disabled))
            return tools

        # 自定义工具列表：支持精确名与 mcp__<server>__* 通配展开（兼容直绑和延迟两种模式）
        patterns = list(tools_spec)
        tools = []
        for qname, (srv_name, tool_info) in direct_items:
            if qname in disabled_set:
                continue
            st = states.get(srv_name)
            if st is None:
                continue
            clean_srv = sanitize_mcp_identifier(srv_name, "server")
            raw_prefix = f"mcp__{srv_name}__"
            clean_prefix = f"mcp__{clean_srv}__"
            matched = any(
                (fnmatch.fnmatchcase(qname, pat) if "*" in pat else qname == pat)
                or (pat == f"{raw_prefix}*")
                or (pat == f"{clean_prefix}*")
                for pat in patterns
            )
            if matched:
                is_ro = st.spec.is_tool_read_only(tool_info.name)
                tools.append(self._build_direct_tool(qname, srv_name, tool_info, is_ro=is_ro))

        # 若显式列出 mcp_inspect / mcp_call，直接按配置提供
        explicit_gateway = [p for p in patterns if p in ("mcp_inspect", "mcp_call")]
        if explicit_gateway and self.has_deferred_tools:
            gw_disabled = disabled_set | ({"mcp_inspect", "mcp_call"} - set(explicit_gateway))
            tools.extend(self.build_deferred_gateway_tools(disabled=gw_disabled))
        else:
            # 对延迟服务按通配符或具体工具名展开：自动附带 mcp_inspect + 限定服务/工具的 mcp_call
            matched_deferred_tools: dict[str, set[str]] = {}
            for srv_name, st in states.items():
                if st.exposure != "deferred" or not st.tools:
                    continue
                clean_srv = sanitize_mcp_identifier(srv_name, "server")
                srv_wildcards = {f"mcp__{srv_name}__*", f"mcp__{clean_srv}__*"}
                if any(pat in srv_wildcards for pat in patterns):
                    matched_deferred_tools[srv_name] = {t.name for t in st.tools}
                    continue
                matched_names: set[str] = set()
                for t in st.tools:
                    qname = mcp_tool_name(srv_name, t.name)
                    if any(fnmatch.fnmatchcase(qname, pat) if "*" in pat else qname == pat for pat in patterns):
                        matched_names.add(t.name)
                if matched_names:
                    matched_deferred_tools[srv_name] = matched_names

            if matched_deferred_tools:
                all_ro = all(
                    states[s].spec.is_tool_read_only(t)
                    for s, tnames in matched_deferred_tools.items()
                    for t in tnames
                )
                tools.extend(
                    self.build_deferred_gateway_tools(
                        require_read_only=all_ro,
                        allowed_servers=set(matched_deferred_tools),
                        allowed_tools=matched_deferred_tools,
                        disabled=disabled_set,
                    )
                )

        explicit_res = [p for p in patterns if p in ("mcp_list_resources", "mcp_read_resource")]
        if explicit_res and self.has_resource_servers:
            res_disabled = disabled_set | ({"mcp_list_resources", "mcp_read_resource"} - set(explicit_res))
            tools.extend(self._build_resource_tools(disabled=res_disabled))

        return tools

    def build_tools(self, *, disabled: Iterable[str] = ()) -> list[BaseTool]:
        """构建当前会话需要暴露给主智能体的全部 MCP 工具（直绑 + 延迟网关 + 资源工具）。"""
        disabled_set = set(disabled)
        tools: list[BaseTool] = []

        with self._lock:
            direct_items = list(self._direct_map.items())
            has_deferred = self.has_deferred_tools
            has_resources = self.has_resource_servers

        for qname, (srv_name, tool_info) in direct_items:
            if qname in disabled_set:
                continue
            st = self.get_server(srv_name)
            if st is None:
                continue
            is_ro = st.spec.is_tool_read_only(tool_info.name)
            tools.append(self._build_direct_tool(qname, srv_name, tool_info, is_ro=is_ro))

        if has_deferred:
            tools.extend(self.build_deferred_gateway_tools(disabled=disabled_set))

        if has_resources:
            tools.extend(self._build_resource_tools(disabled=disabled_set))

        return tools

    def close(self) -> None:
        """幂等关闭所有已连接的 MCP 客户端并释放子进程树与远端会话。"""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            clients = [st.client for st in self.servers.values() if st.client is not None]
            for st in self.servers.values():
                st.client = None

        for client in clients:
            try:
                client.close()
            except Exception:
                logger.exception("关闭 MCP 客户端失败")
