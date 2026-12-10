"""MCP 三层配置合并、环境变量插值与项目级 stdio 信任存储。

配置合并优先级（同名服务高优先级整体覆盖低优先级）：
  1. ~/.mimir/config.yaml 中的 mcp.servers
  2. ~/.mimir/mcp.json（用户全局独立 JSON）
  3. <workspace>/.mimir/mcp.json（项目级 JSON）

mcp.json 同时兼容 Claude Desktop / Cursor / Claude Code 的
`{"mcpServers": {...}}` 结构与扁平 `{ "<name>": {...} }` 结构。
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from dotenv import dotenv_values
from rich.console import Console
from rich.panel import Panel

from ..config import _ENV_PATTERN, Settings, mimir_home
from ..select import Cancelled, ChoiceFn, arrow_select

logger = logging.getLogger(__name__)

McpSource = Literal["config", "user", "project"]
McpTransport = Literal["stdio", "streamable_http", "sse"]
McpDefer = Literal["auto"] | bool

DEFAULT_TIMEOUT = 30.0
MAX_HANDSHAKE_TIMEOUT = 8.0
TRUST_STORE_FILENAME = "trusted_mcp.json"

_TRANSPORT_ALIASES: dict[str, McpTransport] = {
    "stdio": "stdio",
    "streamable_http": "streamable_http",
    "streamable-http": "streamable_http",
    "http": "streamable_http",
    "sse": "sse",
}
_NEEDS_QUOTE_RE = re.compile(r'[\s"\'`$\\]')


def _format_command(command: str, args: Sequence[str]) -> str:
    parts: list[str] = []
    for token in (command, *args):
        if token == "" or _NEEDS_QUOTE_RE.search(token):
            escaped = token.replace("\\", "\\\\").replace('"', '\\"')
            parts.append(f'"{escaped}"')
        else:
            parts.append(token)
    return " ".join(parts)


@dataclass(frozen=True)
class McpServerSpec:
    """单个已解析的 MCP 服务定义。"""

    name: str
    transport: McpTransport
    source: McpSource
    source_path: Path | None = None
    workspace: Path | None = None
    # stdio 传输字段
    command: str | None = None
    args: tuple[str, ...] = ()
    env: dict[str, str] = field(default_factory=dict)
    cwd: Path | None = None
    # streamable_http / sse 传输字段
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    # 控制与安全扩展字段
    enabled: bool = True
    read_only: bool = False
    read_only_tools: tuple[str, ...] = ()
    defer: McpDefer = "auto"
    timeout: float = DEFAULT_TIMEOUT
    include_tools: tuple[str, ...] = ()
    exclude_tools: tuple[str, ...] = ()

    @property
    def is_stdio(self) -> bool:
        return self.transport == "stdio"

    @property
    def is_http(self) -> bool:
        return self.transport in ("streamable_http", "sse")

    @property
    def is_project(self) -> bool:
        return self.source == "project"

    @property
    def needs_trust(self) -> bool:
        """仅来源为项目级（.mimir/mcp.json）且类型为 stdio 的服务需要信任确认。"""
        return self.is_project and self.is_stdio

    @property
    def scope_label(self) -> str:
        return "项目" if self.is_project else "全局"

    @property
    def handshake_timeout(self) -> float:
        return min(float(self.timeout), MAX_HANDSHAKE_TIMEOUT)

    @property
    def command_display(self) -> str:
        if not self.command:
            return ""
        return _format_command(self.command, self.args)

    def is_tool_read_only(self, tool_name: str) -> bool:
        """仅用户显式配置的 read_only / read_only_tools 才视为只读，不信任服务端自报。"""
        return self.read_only or tool_name in self.read_only_tools

    def is_tool_allowed(self, tool_name: str) -> bool:
        if self.include_tools and tool_name not in self.include_tools:
            return False
        if tool_name in self.exclude_tools:
            return False
        return True


@dataclass
class McpConfigLoadResult:
    """三层 MCP 配置加载结果：单个文件或单个服务错误不阻断其他服务加载。"""

    servers: dict[str, McpServerSpec] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    sources_loaded: list[Path] = field(default_factory=list)


def _read_dotenv(path: Path) -> dict[str, str]:
    if not path.is_file():
        return {}
    try:
        raw = dotenv_values(path)
    except OSError as e:
        logger.warning("无法读取 .env 文件 %s：%s", path, e)
        return {}
    return {k: v for k, v in raw.items() if k and v is not None}


def build_env_lookup(
    *,
    workspace: Path | None = None,
    home: Path | None = None,
) -> Callable[[str], str | None]:
    """构建只读环境变量查询函数：进程环境变量 > <workspace>/.env > <home>/.env。

    不修改全局 os.environ，避免污染进程环境或并发测试。
    """
    resolved_home = (Path(home).expanduser() if home is not None else mimir_home()).resolve()
    layers: list[dict[str, str]] = []
    seen: set[Path] = set()
    candidates: list[Path] = []
    if workspace is not None:
        candidates.append(Path(workspace).expanduser().resolve() / ".env")
    candidates.append(resolved_home / ".env")
    for env_path in candidates:
        rp = env_path.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        values = _read_dotenv(rp)
        if values:
            layers.append(values)

    def lookup(key: str) -> str | None:
        if key in os.environ:
            return os.environ[key]
        for layer in layers:
            if key in layer:
                return layer[key]
        return None

    return lookup


def interpolate_mcp_string(
    text: str,
    lookup: Callable[[str], str | None],
    *,
    missing: list[str] | None = None,
) -> str:
    """对 MCP 配置字符串执行 ${VAR} / ${VAR:默认值} / ${VAR:-默认值} 插值，始终返回字符串。"""

    def replace(match: re.Match[str]) -> str:
        var_name = match.group(1)
        default_val = match.group(2)
        val = lookup(var_name)
        if val is not None and val != "":
            return val
        if default_val is not None:
            return default_val
        if val == "":
            return ""
        if missing is not None and var_name not in missing:
            missing.append(var_name)
        return ""

    return _ENV_PATTERN.sub(replace, text)


def _as_string_value(value: Any, field_label: str) -> str:
    """接受字符串或被 YAML 标量插值转换后的数字，拒绝布尔/容器/空值。"""
    if isinstance(value, str):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return str(value)
    raise ValueError(f"{field_label} 必须是字符串")


def _parse_string_list(raw: Any, field_label: str, *, allow_empty_item: bool = False) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError(f"{field_label} 必须是字符串列表")
    out: list[str] = []
    for i, item in enumerate(raw):
        text = _as_string_value(item, f"{field_label}[{i}]")
        if not allow_empty_item and not text.strip():
            raise ValueError(f"{field_label}[{i}] 不能为空字符串")
        out.append(text if allow_empty_item else text.strip())
    return tuple(out)


def _parse_unique_names(raw: Any, field_label: str) -> tuple[str, ...]:
    items = _parse_string_list(raw, field_label, allow_empty_item=False)
    return tuple(dict.fromkeys(items))


def _parse_string_mapping(
    raw: Any,
    field_label: str,
    lookup: Callable[[str], str | None],
    missing_vars: list[str],
) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"{field_label} 必须是键值对")
    out: dict[str, str] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not k.strip():
            raise ValueError(f"{field_label} 的键必须是非空字符串")
        text = _as_string_value(v, f"{field_label}.{k}")
        out[k] = interpolate_mcp_string(text, lookup, missing=missing_vars)
    return out


def _parse_defer(raw: Any, field_label: str) -> McpDefer:
    if raw is None:
        return "auto"
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str) and raw.strip().lower() == "auto":
        return "auto"
    raise ValueError(f'{field_label} 只能为 "auto"、true 或 false')


def _parse_timeout(raw: Any, field_label: str) -> float:
    if raw is None:
        return DEFAULT_TIMEOUT
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{field_label} 必须为正数（秒）")
    value = float(raw)
    if value <= 0:
        raise ValueError(f"{field_label} 必须大于 0")
    return value


def _parse_transport_hint(raw: Mapping[str, Any], prefix: str) -> McpTransport | None:
    raw_transport = raw.get("transport")
    if raw_transport is None:
        raw_transport = raw.get("type")
    if raw_transport is None or raw_transport == "":
        return None
    if not isinstance(raw_transport, str):
        raise ValueError(f"{prefix}.transport 必须是字符串")
    key = raw_transport.strip().lower()
    if key not in _TRANSPORT_ALIASES:
        raise ValueError(f"{prefix}.transport 无效：{raw_transport!r}（可选：stdio / streamable_http / sse）")
    return _TRANSPORT_ALIASES[key]


def _parse_server_entry(
    name: str,
    raw: Mapping[str, Any],
    *,
    source: McpSource,
    source_path: Path | None,
    cwd_base: Path,
    workspace: Path,
    lookup: Callable[[str], str | None],
    warnings: list[str],
) -> McpServerSpec:
    prefix = f"MCP 服务 '{name}'"
    missing_vars: list[str] = []

    has_command = "command" in raw and raw["command"] is not None
    has_url = "url" in raw and raw["url"] is not None
    if has_command and has_url:
        raise ValueError(f"{prefix} 不能同时指定 command 和 url")
    if not has_command and not has_url:
        raise ValueError(f"{prefix} 必须指定 command（stdio）或 url（http/sse）")

    transport_hint = _parse_transport_hint(raw, prefix)

    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ValueError(f"{prefix}.enabled 必须为布尔值（true / false）")
    read_only = raw.get("read_only", False)
    if not isinstance(read_only, bool):
        raise ValueError(f"{prefix}.read_only 必须为布尔值（true / false）")

    read_only_tools = _parse_unique_names(raw.get("read_only_tools"), f"{prefix}.read_only_tools")
    include_tools = _parse_unique_names(raw.get("include_tools"), f"{prefix}.include_tools")
    exclude_tools = _parse_unique_names(raw.get("exclude_tools"), f"{prefix}.exclude_tools")
    defer = _parse_defer(raw.get("defer"), f"{prefix}.defer")
    timeout = _parse_timeout(raw.get("timeout"), f"{prefix}.timeout")

    command: str | None = None
    args: tuple[str, ...] = ()
    env: dict[str, str] = {}
    cwd: Path | None = None
    url: str | None = None
    headers: dict[str, str] = {}

    if has_command:
        if transport_hint is not None and transport_hint != "stdio":
            raise ValueError(f"{prefix} 指定了 command，transport 不能为 {transport_hint!r}")
        transport: McpTransport = "stdio"
        if not isinstance(raw["command"], str):
            raise ValueError(f"{prefix}.command 必须是非空字符串")
        command = interpolate_mcp_string(raw["command"], lookup, missing=missing_vars).strip()
        if not command:
            raise ValueError(f"{prefix}.command 不能为空")
        raw_args = _parse_string_list(raw.get("args"), f"{prefix}.args", allow_empty_item=True)
        args = tuple(interpolate_mcp_string(a, lookup, missing=missing_vars) for a in raw_args)
        env = _parse_string_mapping(raw.get("env"), f"{prefix}.env", lookup, missing_vars)
        raw_cwd = raw.get("cwd")
        if raw_cwd is not None and raw_cwd != "":
            if not isinstance(raw_cwd, str):
                raise ValueError(f"{prefix}.cwd 必须是路径字符串")
            cwd_str = interpolate_mcp_string(raw_cwd, lookup, missing=missing_vars).strip()
            if cwd_str:
                p = Path(cwd_str).expanduser()
                cwd = p.resolve() if p.is_absolute() else (cwd_base / p).resolve()
    else:
        if transport_hint == "stdio":
            raise ValueError(f"{prefix} 指定了 url，transport 不能为 'stdio'")
        transport = transport_hint or "streamable_http"
        if not isinstance(raw["url"], str):
            raise ValueError(f"{prefix}.url 必须是非空字符串")
        url = interpolate_mcp_string(raw["url"], lookup, missing=missing_vars).strip()
        parsed_url = urlparse(url)
        if parsed_url.scheme not in ("http", "https") or not parsed_url.netloc:
            raise ValueError(f"{prefix}.url 必须是有效的 http:// 或 https:// 地址：{url!r}")
        headers = _parse_string_mapping(raw.get("headers"), f"{prefix}.headers", lookup, missing_vars)

    if missing_vars:
        warnings.append(
            f"{prefix} 引用的环境变量未设置：{', '.join(missing_vars)}（已按空字符串处理）"
        )

    return McpServerSpec(
        name=name,
        transport=transport,
        source=source,
        source_path=source_path,
        workspace=workspace,
        command=command,
        args=args,
        env=env,
        cwd=cwd,
        url=url,
        headers=headers,
        enabled=enabled,
        read_only=read_only,
        read_only_tools=read_only_tools,
        defer=defer,
        timeout=timeout,
        include_tools=include_tools,
        exclude_tools=exclude_tools,
    )


def _merge_server_entries(
    entries: Mapping[Any, Any],
    *,
    source: McpSource,
    source_path: Path | None,
    cwd_base: Path,
    workspace: Path,
    lookup: Callable[[str], str | None],
    result: McpConfigLoadResult,
) -> None:
    label = str(source_path) if source_path is not None else source
    for raw_name, raw_entry in entries.items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            result.errors.append(f"{label}: MCP 服务名必须是非空字符串（收到 {raw_name!r}）")
            continue
        name = raw_name.strip()
        if not isinstance(raw_entry, Mapping):
            result.servers.pop(name, None)
            result.errors.append(f"{label}: MCP 服务 '{name}' 的配置必须是对象/键值对")
            continue
        try:
            spec = _parse_server_entry(
                name,
                raw_entry,
                source=source,
                source_path=source_path,
                cwd_base=cwd_base,
                workspace=workspace,
                lookup=lookup,
                warnings=result.warnings,
            )
        except ValueError as e:
            # 高优先级配置覆盖同名低优先级服务时若定义无效，移除低优先级项以防静默运行旧配置
            result.servers.pop(name, None)
            result.errors.append(f"{label}: {e}")
            continue
        result.servers[name] = spec


def _load_json_layer(
    path: Path,
    *,
    source: McpSource,
    cwd_base: Path,
    workspace: Path,
    lookup: Callable[[str], str | None],
    result: McpConfigLoadResult,
) -> None:
    if not path.is_file():
        return
    resolved = path.resolve()
    result.sources_loaded.append(resolved)
    try:
        text = resolved.read_text(encoding="utf-8")
    except OSError as e:
        result.errors.append(f"无法读取 MCP 配置文件 {resolved}：{e}")
        return
    if not text.strip():
        return
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as e:
        result.errors.append(f"MCP 配置文件 {resolved} JSON 语法错误：{e}")
        return
    if not isinstance(raw, dict):
        result.errors.append(f"MCP 配置文件 {resolved} 顶层必须是 JSON 对象")
        return

    if "mcpServers" in raw:
        entries = raw["mcpServers"]
        if not isinstance(entries, dict):
            result.errors.append(f"MCP 配置文件 {resolved} 中的 mcpServers 必须是 JSON 对象")
            return
    else:
        entries = raw

    _merge_server_entries(
        entries,
        source=source,
        source_path=resolved,
        cwd_base=cwd_base,
        workspace=workspace,
        lookup=lookup,
        result=result,
    )


def load_mcp_configs(
    *,
    workspace: Path,
    home: Path | None = None,
    config_servers: Mapping[str, Mapping[str, Any]] | None = None,
    config_path: Path | None = None,
    env_lookup: Callable[[str], str | None] | None = None,
) -> McpConfigLoadResult:
    """按 config.yaml < ~/.mimir/mcp.json < <workspace>/.mimir/mcp.json 三层加载并合并 MCP 服务。"""
    resolved_ws = Path(workspace).expanduser().resolve()
    resolved_home = (Path(home).expanduser() if home is not None else mimir_home()).resolve()
    lookup = env_lookup if env_lookup is not None else build_env_lookup(workspace=resolved_ws, home=resolved_home)
    result = McpConfigLoadResult()

    # 第 1 层：config.yaml 中的 mcp.servers
    if config_servers:
        cfg_file = (
            Path(config_path).expanduser().resolve()
            if config_path is not None
            else resolved_home / "config.yaml"
        )
        result.sources_loaded.append(cfg_file)
        _merge_server_entries(
            config_servers,
            source="config",
            source_path=cfg_file,
            cwd_base=resolved_home,
            workspace=resolved_ws,
            lookup=lookup,
            result=result,
        )

    # 第 2 层：~/.mimir/mcp.json
    _load_json_layer(
        resolved_home / "mcp.json",
        source="user",
        cwd_base=resolved_home,
        workspace=resolved_ws,
        lookup=lookup,
        result=result,
    )

    # 第 3 层：<workspace>/.mimir/mcp.json
    _load_json_layer(
        resolved_ws / ".mimir" / "mcp.json",
        source="project",
        cwd_base=resolved_ws,
        workspace=resolved_ws,
        lookup=lookup,
        result=result,
    )

    return result


def load_mcp_configs_for_settings(
    settings: Settings,
    *,
    home: Path | None = None,
    env_lookup: Callable[[str], str | None] | None = None,
) -> McpConfigLoadResult:
    """从 Settings 加载三层 MCP 配置；若 mcp.enabled=False 则直接返回空结果。"""
    if not settings.mcp.enabled:
        return McpConfigLoadResult()
    return load_mcp_configs(
        workspace=settings.tools.workspace,
        home=home,
        config_servers=settings.mcp.servers,
        config_path=settings.config_path,
        env_lookup=env_lookup,
    )


# ==================== 项目级 stdio 信任存储（防恶意仓库 RCE） ====================


def _norm_path(path: Path) -> str:
    return os.path.normcase(str(Path(path).expanduser().resolve()))


def _resolve_spec_workspace(spec: McpServerSpec, workspace: Path | None) -> Path:
    ws = workspace if workspace is not None else spec.workspace
    if ws is None:
        raise ValueError(f"计算 MCP 服务 '{spec.name}' 的信任指纹需要 workspace 路径")
    return Path(ws).expanduser().resolve()


def compute_server_fingerprint(spec: McpServerSpec, *, workspace: Path | None = None) -> str:
    """计算项目级 stdio 服务的规范化 SHA-256 指纹。

    覆盖字段：workspace 规范路径、server_name、command、args、env_keys（不含值）、cwd。
    命令、参数、工作目录或环境变量键名任一变化都会导致指纹改变并重新要求用户确认。
    """
    if not spec.is_stdio:
        raise ValueError(f"只有 stdio 类型的 MCP 服务需要计算命令指纹（当前：{spec.transport}）")
    ws = _resolve_spec_workspace(spec, workspace)
    payload = {
        "workspace": _norm_path(ws),
        "name": spec.name,
        "command": spec.command or "",
        "args": list(spec.args),
        "env_keys": sorted(spec.env.keys()),
        "cwd": _norm_path(spec.cwd) if spec.cwd is not None else "",
    }
    canonical = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class McpTrustStore:
    """项目级 stdio MCP 服务信任记录，持久化于 ~/.mimir/data/trusted_mcp.json。"""

    def __init__(self, path: Path | None = None, *, home: Path | None = None) -> None:
        if path is not None:
            self.path = Path(path).expanduser().resolve()
        else:
            resolved_home = (Path(home).expanduser() if home is not None else mimir_home()).resolve()
            self.path = resolved_home / "data" / TRUST_STORE_FILENAME

    def _entry_key(self, spec: McpServerSpec, *, workspace: Path | None = None) -> str:
        ws = _resolve_spec_workspace(spec, workspace)
        return f"{_norm_path(ws)}::{spec.name}"

    def _load(self) -> dict[str, dict[str, Any]]:
        if not self.path.is_file():
            return {}
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as e:
            logger.warning("读取 MCP 信任文件 %s 失败（按空记录处理）：%s", self.path, e)
            return {}
        if not isinstance(raw, dict):
            return {}
        trusted = raw.get("trusted")
        if not isinstance(trusted, dict):
            return {}
        return {str(k): dict(v) for k, v in trusted.items() if isinstance(v, dict)}

    def _save(self, entries: dict[str, dict[str, Any]]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "trusted": entries}
        text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=".trusted_mcp.", suffix=".tmp", dir=self.path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
            os.replace(tmp_name, self.path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise

    def is_trusted(self, spec: McpServerSpec, *, workspace: Path | None = None) -> bool:
        """非项目级或非 stdio 服务默认信任；项目级 stdio 必须精确命中已保存的 SHA-256 指纹。"""
        if not spec.needs_trust:
            return True
        entries = self._load()
        entry = entries.get(self._entry_key(spec, workspace=workspace))
        if not entry:
            return False
        expected = compute_server_fingerprint(spec, workspace=workspace)
        return entry.get("fingerprint") == expected

    def trust(self, spec: McpServerSpec, *, workspace: Path | None = None) -> str:
        """记住当前项目级 stdio 服务的指纹；非项目级或非 stdio 服务无需持久化。"""
        if not spec.needs_trust:
            return ""
        ws = _resolve_spec_workspace(spec, workspace)
        fingerprint = compute_server_fingerprint(spec, workspace=ws)
        entries = self._load()
        entries[self._entry_key(spec, workspace=ws)] = {
            "fingerprint": fingerprint,
            "workspace": _norm_path(ws),
            "server": spec.name,
            "command": spec.command or "",
            "args": list(spec.args),
            "env_keys": sorted(spec.env.keys()),
            "cwd": _norm_path(spec.cwd) if spec.cwd is not None else "",
            "trusted_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
        self._save(entries)
        return fingerprint

    def revoke(self, spec: McpServerSpec, *, workspace: Path | None = None) -> bool:
        """撤销项目级 stdio 服务的信任记录。"""
        if not spec.needs_trust:
            return False
        entries = self._load()
        key = self._entry_key(spec, workspace=workspace)
        if key not in entries:
            return False
        del entries[key]
        self._save(entries)
        return True

    def list_trusted(self) -> list[dict[str, Any]]:
        """返回当前保存的全部项目级信任记录副本。"""
        return [dict(v) for v in self._load().values()]


# ==================== 首次信任确认流程 ====================

TrustPromptFn = Callable[[McpServerSpec], bool]


@dataclass
class TrustResolution:
    """信任检查结果：allowed 可启动，untrusted 被跳过，warnings 供终端或日志提示。"""

    allowed: list[McpServerSpec] = field(default_factory=list)
    untrusted: list[McpServerSpec] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def format_trust_details(spec: McpServerSpec) -> str:
    """格式化待确认的项目级 stdio MCP 服务信息（仅显示环境变量键名，不泄露敏感值）。"""
    lines = [f"服务名称：{spec.name}"]
    if spec.source_path is not None:
        lines.append(f"配置文件：{spec.source_path}")
    lines.append(f"启动命令：{spec.command_display}")
    if spec.cwd is not None:
        lines.append(f"工作目录：{spec.cwd}")
    env_keys = ", ".join(sorted(spec.env.keys())) if spec.env else "无"
    lines.append(f"环境变量：{env_keys}")
    return "\n".join(lines)


def prompt_trust_server(
    spec: McpServerSpec,
    *,
    console: Console | None = None,
    choice_fn: ChoiceFn | None = None,
    app_input: Any = None,
    app_output: Any = None,
) -> bool:
    """交互终端询问用户是否信任并运行项目级 stdio MCP 服务。"""
    out = console or Console()
    body = (
        f"{format_trust_details(spec)}\n\n"
        "[dim]此配置来自项目目录，将在本机执行上述命令。若后续命令或参数变更，会再次确认。[/dim]"
    )
    out.print(Panel(body, title="项目级 MCP 服务信任确认", border_style="yellow"))
    try:
        idx = arrow_select(
            f"是否允许运行项目级 MCP 服务「{spec.name}」？",
            ["允许并记住当前配置", "本次跳过"],
            default=1,
            choice_fn=choice_fn,
            app_input=app_input,
            app_output=app_output,
        )
    except (Cancelled, KeyboardInterrupt, EOFError):
        return False
    return idx == 0


def resolve_server_trust(
    specs: Sequence[McpServerSpec],
    trust_store: McpTrustStore,
    *,
    interactive: bool,
    workspace: Path | None = None,
    prompt_fn: TrustPromptFn | None = None,
    console: Console | None = None,
    choice_fn: ChoiceFn | None = None,
    app_input: Any = None,
    app_output: Any = None,
) -> TrustResolution:
    """过滤出允许启动的 MCP 服务：未信任的项目级 stdio 在交互模式询问，非交互模式自动跳过。"""
    resolution = TrustResolution()
    for spec in specs:
        if not spec.enabled:
            continue
        if trust_store.is_trusted(spec, workspace=workspace):
            resolution.allowed.append(spec)
            continue

        if not interactive:
            warning = (
                f"已跳过未信任的项目级 MCP 服务 '{spec.name}'"
                "（非交互模式不会启动未信任的本地命令；请在交互终端启动并确认）"
            )
            resolution.untrusted.append(spec)
            resolution.warnings.append(warning)
            if console is not None:
                console.print(f"[yellow]⚠ {warning}[/yellow]")
            continue

        approved = (
            bool(prompt_fn(spec))
            if prompt_fn is not None
            else prompt_trust_server(
                spec,
                console=console,
                choice_fn=choice_fn,
                app_input=app_input,
                app_output=app_output,
            )
        )
        if approved:
            trust_store.trust(spec, workspace=workspace)
            resolution.allowed.append(spec)
        else:
            resolution.untrusted.append(spec)

    return resolution
