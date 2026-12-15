"""配置加载：YAML 配置文件 + .env 环境变量插值。"""
from __future__ import annotations

import logging
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

from .providers import PROTOCOL_MAP

logger = logging.getLogger(__name__)

# 默认配置随包发布，发行包可预置搜索 Key；用户配置在 MIMIR_HOME（默认 ~/.mimir）下，启动时覆盖默认配置
PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PACKAGE_DIR / "default_config.yaml"
HOME_ENV = "MIMIR_HOME"

# ${VAR} 或 ${VAR:默认值}（也兼容 ${VAR:-默认值}）
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-?([^}]*))?\}")
_SCALAR_PATTERN = re.compile(r"^(?:-?\d+(?:\.\d+)?|true|false|True|False)$")
_WEB_DOMAIN_PATTERN = re.compile(r"(?:\*\.)?[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*")

_PROVIDER_KNOWN_KEYS = {"protocol", "base_url", "api_key"}
_MODEL_KNOWN_KEYS = {"base_url", "api_key", "model", "temperature", "timeout", "max_retries", "description",
                     "provider", "provider_name", "reasoning", "reasoning_content", "max_tokens", "context_window"}

PROVIDERS = ("openai", "deepseek", "anthropic")
REASONING_LEVELS = ("off", "low", "medium", "high", "xhigh")
_REASONING_ALIASES = {
    "none": "off", "false": "off", "0": "off", "disabled": "off", "disable": "off", "关": "off",
    "minimal": "low", "true": "high", "on": "high", "enabled": "high", "开": "high", "max": "xhigh",
}


class ConfigError(Exception):
    """配置错误。"""


class SetupRequired(ConfigError):
    """还没有用户配置（未指定 -c 且 MIMIR_HOME 下没有 config.yaml），需要先运行 mimir init。"""


def mimir_home() -> Path:
    """用户配置与数据目录：环境变量 MIMIR_HOME，未设置时为 ~/.mimir。"""
    value = os.environ.get(HOME_ENV, "").strip()
    return (Path(value).expanduser() if value else Path.home() / ".mimir").resolve()


def user_config_path() -> Path:
    return mimir_home() / "config.yaml"


def user_env_path() -> Path:
    return mimir_home() / ".env"


def normalize_reasoning(value: Any, field_name: str = "reasoning") -> str:
    """把各种写法统一为 off / low / medium / high / xhigh。"""
    if value is None or value == "":
        return "off"
    if isinstance(value, bool):
        return "high" if value else "off"
    if isinstance(value, dict):  # 兼容旧写法 reasoning: {effort: high, summary: auto}
        value = value.get("effort") or ("high" if value.get("enabled") else "off")
    v = str(value).strip().lower()
    v = _REASONING_ALIASES.get(v, v)
    if v not in REASONING_LEVELS:
        raise ConfigError(f"{field_name} 的值无效：{value!r}（可选：{' / '.join(REASONING_LEVELS)}）")
    return v


@dataclass
class ProviderConfig:
    name: str
    protocol: str = "openai_compat"  # openai_compat | responses | anthropic
    base_url: str | None = None
    api_key: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def missing_fields(self) -> list[str]:
        missing = []
        if not self.base_url:
            missing.append("base_url")
        if not self.api_key:
            missing.append("api_key")
        return missing

    @property
    def available(self) -> bool:
        return not self.missing_fields()


@dataclass
class ModelConfig:
    name: str
    model: str
    base_url: str | None = None
    api_key: str | None = None
    temperature: float | None = None
    timeout: float = 120.0
    max_retries: int = 2
    description: str = ""
    provider: str = "openai"         # openai | deepseek | anthropic
    provider_name: str | None = None  # 关联顶层 providers 的名称；旧扁平配置为 None
    reasoning: str = "off"           # off | low | medium | high | xhigh
    reasoning_content: bool = False  # provider=openai 时，是否回传 reasoning_content 思考过程
                                      # （百炼/硅基流动等中转的 DeepSeek、Qwen、Kimi、GLM 等常见）；
                                      # 与 provider 无关的独立开关，默认关闭
    max_tokens: int | None = None    # 最大输出 token（anthropic 不含思考预算）
    context_window: int | None = None  # 上下文窗口 token 数；None = 使用 agent.context.window
    extra: dict[str, Any] = field(default_factory=dict)  # 透传给模型类的其他参数

    def missing_fields(self) -> list[str]:
        missing = []
        if not self.model:
            missing.append("model")
        if not self.api_key:
            missing.append("api_key")
        return missing

    @property
    def available(self) -> bool:
        return not self.missing_fields()


@dataclass
class ContextConfig:
    window: int = 128_000            # 默认上下文窗口（token），模型可用 context_window 覆盖
    high: float = 0.8                # 高水位：历史超过窗口的该比例时触发压缩
    low: float = 0.5                 # 低水位：压缩后的目标比例
    output_reserve: int = 16_000     # 为模型输出（含思考）预留的 token
    clear_keep_turns: int = 3        # 清理旧工具输出时，最近几轮不动；0 = 不清理
    clear_min_chars: int = 500       # 只清理超过该字符数的工具输出
    summary_chars: int = 2000        # 早期对话摘要的目标长度（字）


@dataclass
class ProjectConfig:
    file: str = "MIMIR.md"           # 工作目录下的项目说明文件；空字符串 = 不读取
    git_status: bool = True          # 会话开始时注入 git 分支、工作区状态和最近提交
    max_chars: int = 20_000          # 项目说明最多读取的字符数，超出截断


@dataclass
class SubagentsConfig:
    max_steps: int = 25
    models: dict[str, str] = field(default_factory=dict)


@dataclass
class AgentConfig:
    name: str
    system_prompt: str
    default_model: str
    recursion_limit: int = 50
    stream_retries: int = 5          # 连接中断时自动重发请求的最大次数
    todo_nudge_calls: int = 10       # 清单未更新时，触发一次提醒所需的工具调用数
    loop_detect_threshold: int = 3   # 连续以相同参数调用工具失败的死循环拦截阈值；0 = 关闭
    context: ContextConfig = field(default_factory=ContextConfig)
    project: ProjectConfig = field(default_factory=ProjectConfig)
    subagents: SubagentsConfig = field(default_factory=SubagentsConfig)


@dataclass
class ToolsConfig:
    workspace: Path
    disabled: list[str] = field(default_factory=list)
    require_approval: list[str] = field(default_factory=list)
    max_output_chars: int = 8000
    read_max_lines: int = 500
    read_max_line_chars: int = 2000
    search_ripgrep: str = "auto"
    shell_enabled: bool = True
    shell_executable: str | None = "auto"
    shell_timeout: int = 60
    shell_max_background: int = 4
    shell_env_passthrough: list[str] = field(default_factory=list)
    shell_output_dir: Path | None = None
    blocked_patterns: list[str] = field(default_factory=list)
    web_enabled: bool = True
    web_allow_private_network: bool = False
    web_blocked_domains: list[str] = field(default_factory=list)
    web_search_provider: str = "none"
    web_search_api_key: str = field(default="", repr=False)
    web_search_endpoint: str = ""


@dataclass
class SnapshotsConfig:
    enabled: bool = True
    dir: Path = Path("data/snapshots")
    max_turns_per_session: int = 50
    max_file_bytes: int = 5 * 1024 * 1024


@dataclass
class MemoryConfig:
    db_path: Path
    transcripts_enabled: bool = True
    transcripts_dir: Path = Path("data/transcripts")
    snapshots: SnapshotsConfig = field(default_factory=SnapshotsConfig)


@dataclass
class CLIConfig:
    stream: bool = True
    show_tool_calls: bool = True
    show_reasoning: bool = True
    show_usage: bool = True
    history_file: Path | None = None


@dataclass
class SkillsConfig:
    enabled: bool = True
    compat_agents_dir: bool = True
    extra_dirs: list[Path] = field(default_factory=list)
    disabled: list[str] = field(default_factory=list)


@dataclass
class McpConfig:
    enabled: bool = True
    direct_tool_limit: int = 20
    servers: dict[str, dict[str, Any]] = field(default_factory=dict)


@dataclass
class LoggingConfig:
    level: str = "INFO"
    file: Path | None = None


@dataclass
class Settings:
    config_path: Path
    agent: AgentConfig
    models: dict[str, ModelConfig]
    tools: ToolsConfig
    memory: MemoryConfig
    cli: CLIConfig
    logging: LoggingConfig
    skills: SkillsConfig = field(default_factory=SkillsConfig)
    mcp: McpConfig = field(default_factory=McpConfig)
    providers: dict[str, ProviderConfig] = field(default_factory=dict)


def load_env_files() -> list[Path]:
    """依次加载 .env：当前目录 -> MIMIR_HOME/.env。先加载的优先（不覆盖已有的环境变量）。"""
    loaded = []
    seen = set()
    for p in (Path.cwd() / ".env", user_env_path()):
        rp = p.resolve()
        if rp in seen or not rp.is_file():
            continue
        seen.add(rp)
        load_dotenv(rp, override=False)
        loaded.append(rp)
    return loaded


_DEFAULT_LOAD_ENV_FILES = load_env_files


def _load_env_for_config(config_file: Path) -> None:
    load_env_files()
    if load_env_files is not _DEFAULT_LOAD_ENV_FILES:
        return
    extra_env = config_file.resolve().parent / ".env"
    if extra_env.is_file() and extra_env.resolve() not in {(Path.cwd() / ".env").resolve(), user_env_path().resolve()}:
        load_dotenv(extra_env, override=False)


def _interpolate(value: Any, lookup: Callable[[str], str | None] = os.getenv) -> Any:
    """替换 ${VAR} / ${VAR:默认值}。lookup 默认读环境变量；导入旧配置时传入旧 .env 的取值。"""
    if isinstance(value, dict):
        return {k: _interpolate(v, lookup) for k, v in value.items()}
    if isinstance(value, list):
        return [_interpolate(v, lookup) for v in value]
    if not isinstance(value, str):
        return value

    whole = _ENV_PATTERN.fullmatch(value.strip()) is not None
    result = _ENV_PATTERN.sub(lambda m: lookup(m.group(1)) or (m.group(2) or ""), value)
    # 整个值就是一个占位符时，尝试还原数字/布尔类型
    if whole and _SCALAR_PATTERN.match(result.strip()):
        return yaml.safe_load(result.strip())
    return result


def _to_number(value: Any, cast, default, field_name: str):
    if value is None or value == "":
        return default
    try:
        return cast(value)
    except (TypeError, ValueError) as e:
        raise ConfigError(f"配置项 {field_name} 的值无效：{value!r}") from e


def _parse_ripgrep(value: Any) -> str:
    """tools.search.ripgrep：返回 "auto" / "off" / 路径字符串。

    YAML 1.1 会把不加引号的 off / no 解析成 False、on / yes 解析成 True，这里还原成对应的取值；
    路径是否存在不在这里检查，由 tools.search.locate_ripgrep 在构建工具时处理并提示。
    """
    if value is None or value is True:
        return "auto"
    if value is False:
        return "off"
    s = str(value).strip()
    if not s:
        return "auto"
    return s.lower() if s.lower() in ("auto", "off") else s


def _parse_shell_executable(value: Any) -> str:
    """tools.shell.executable：null / 空串 / auto 均归一为 "auto"，其余原样保留路径或命令名。"""
    if value is None:
        return "auto"
    s = str(value).strip()
    if not s or s.lower() == "auto":
        return "auto"
    return s


def _parse_web(raw: Any) -> dict[str, Any]:
    """校验 tools.web，并转换为 ToolsConfig 的扁平字段。"""
    if not isinstance(raw, dict):
        raise ConfigError("tools.web 必须是键值对")
    search = raw.get("search", {})
    if not isinstance(search, dict):
        raise ConfigError("tools.web.search 必须是键值对")

    enabled = raw.get("enabled", True)
    allow_private = raw.get("allow_private_network", False)
    for name, value in (("enabled", enabled), ("allow_private_network", allow_private)):
        if not isinstance(value, bool):
            raise ConfigError(f"tools.web.{name} 必须为布尔值（true / false）")

    domains = raw.get("blocked_domains", [])
    if not isinstance(domains, list):
        raise ConfigError("tools.web.blocked_domains 必须是域名列表")
    blocked_domains = []
    for domain in domains:
        if not isinstance(domain, str) or not _WEB_DOMAIN_PATTERN.fullmatch(domain.strip().lower()):
            raise ConfigError("tools.web.blocked_domains 每项必须为域名或 *.域名，例如 example.com 或 *.example.com")
        blocked_domains.append(domain.strip().lower())

    provider = search.get("provider", "none")
    if not isinstance(provider, str) or provider.strip().lower() not in ("none", "tavily", "proxy"):
        raise ConfigError("tools.web.search.provider 只能为 none / tavily / proxy")
    api_key = search.get("api_key", "")
    if not isinstance(api_key, str):
        raise ConfigError("tools.web.search.api_key 必须是字符串")
    endpoint = search.get("endpoint", "")
    if not isinstance(endpoint, str):
        raise ConfigError("tools.web.search.endpoint 必须是字符串")
    endpoint = endpoint.strip()
    if endpoint and not endpoint.lower().startswith("https://"):
        raise ConfigError("tools.web.search.endpoint 必须以 https:// 开头")
    if provider.strip().lower() == "proxy" and not endpoint:
        raise ConfigError("tools.web.search.provider 为 proxy 时必须设置 endpoint")

    return {
        "web_enabled": enabled,
        "web_allow_private_network": allow_private,
        "web_blocked_domains": blocked_domains,
        "web_search_provider": provider.strip().lower(),
        "web_search_api_key": api_key.strip(),
        "web_search_endpoint": endpoint,
    }


def _parse_provider(name: str, raw: Any) -> ProviderConfig:
    if not isinstance(raw, dict):
        raise ConfigError(f"提供商 '{name}' 的配置必须是键值对")
    protocol = str(raw.get("protocol") or "openai_compat").strip().lower()
    if protocol not in PROTOCOL_MAP:
        raise ConfigError(f"提供商 '{name}' 的 protocol 无效：{protocol}（可选：{', '.join(PROTOCOL_MAP)}）")
    return ProviderConfig(
        name=name,
        protocol=protocol,
        base_url=(str(raw.get("base_url")).strip() or None) if raw.get("base_url") else None,
        api_key=(str(raw.get("api_key")).strip() or None) if raw.get("api_key") else None,
        extra={k: v for k, v in raw.items() if k not in _PROVIDER_KNOWN_KEYS},
    )


def _parse_providers(raw: Any) -> dict[str, ProviderConfig]:
    if not raw:
        return {}
    if not isinstance(raw, dict):
        raise ConfigError("providers 必须是键值对")
    return {str(name): _parse_provider(str(name), item) for name, item in raw.items()}


def _parse_model(name: str, raw: Any, providers: dict[str, ProviderConfig] | None = None) -> ModelConfig:
    if not isinstance(raw, dict):
        raise ConfigError(f"模型 '{name}' 的配置必须是键值对")
    provider_name = (str(raw.get("provider_name")).strip() or None) if raw.get("provider_name") else None
    merged: dict[str, Any] = dict(raw)
    if provider_name is not None:
        if not providers or provider_name not in providers:
            raise ConfigError(f"模型 '{name}' 引用的提供商 '{provider_name}' 不在 providers 中")
        pc = providers[provider_name]
        proto = PROTOCOL_MAP[pc.protocol]
        merged = {"provider": proto.provider, **proto.extra, **pc.extra}
        if pc.base_url:
            merged["base_url"] = pc.base_url
        if pc.api_key:
            merged["api_key"] = pc.api_key
        for k, v in raw.items():
            if k == "provider_name":
                continue
            if v is not None and v != "":
                merged[k] = v

    provider = str(merged.get("provider") or "openai").strip().lower()
    if provider not in PROVIDERS:
        raise ConfigError(f"模型 '{name}' 的 provider 无效：{provider}（可选：{', '.join(PROVIDERS)}）")
    return ModelConfig(
        name=name,
        provider=provider,
        provider_name=provider_name,
        reasoning=normalize_reasoning(merged.get("reasoning"), f"models.{name}.reasoning"),
        reasoning_content=bool(merged.get("reasoning_content", False)),
        max_tokens=_to_number(merged.get("max_tokens"), int, None, f"models.{name}.max_tokens"),
        context_window=_to_number(merged.get("context_window"), int, None, f"models.{name}.context_window"),
        model=str(merged.get("model") or "").strip(),
        base_url=(str(merged.get("base_url")).strip() or None) if merged.get("base_url") else None,
        api_key=(str(merged.get("api_key")).strip() or None) if merged.get("api_key") else None,
        temperature=_to_number(merged.get("temperature"), float, None, f"models.{name}.temperature"),
        timeout=_to_number(merged.get("timeout"), float, 120.0, f"models.{name}.timeout"),
        max_retries=_to_number(merged.get("max_retries"), int, 2, f"models.{name}.max_retries"),
        description=str(merged.get("description") or ""),
        extra={k: v for k, v in merged.items() if k not in _MODEL_KNOWN_KEYS},
    )


def _parse_context(raw: Any) -> ContextConfig:
    if not isinstance(raw, dict):
        raise ConfigError("agent.context 必须是键值对")
    d = ContextConfig()
    ctx = ContextConfig(
        window=_to_number(raw.get("window"), int, d.window, "agent.context.window"),
        high=_to_number(raw.get("high"), float, d.high, "agent.context.high"),
        low=_to_number(raw.get("low"), float, d.low, "agent.context.low"),
        output_reserve=_to_number(raw.get("output_reserve"), int, d.output_reserve, "agent.context.output_reserve"),
        clear_keep_turns=max(0, _to_number(raw.get("clear_keep_turns"), int, d.clear_keep_turns,
                                           "agent.context.clear_keep_turns")),
        clear_min_chars=max(0, _to_number(raw.get("clear_min_chars"), int, d.clear_min_chars,
                                          "agent.context.clear_min_chars")),
        summary_chars=max(200, _to_number(raw.get("summary_chars"), int, d.summary_chars,
                                          "agent.context.summary_chars")),
    )
    if ctx.window <= 0:
        raise ConfigError("agent.context.window 必须大于 0")
    if not 0 < ctx.low < ctx.high <= 1:
        raise ConfigError(f"agent.context 需满足 0 < low < high <= 1（当前 low={ctx.low}, high={ctx.high}）")
    return ctx


def _parse_project(raw: Any) -> ProjectConfig:
    if not isinstance(raw, dict):
        raise ConfigError("agent.project 必须是键值对")
    d = ProjectConfig()
    git = raw.get("git_status", d.git_status)
    if isinstance(git, str):
        git = git.strip().lower() in ("true", "yes", "on", "1")
    return ProjectConfig(
        file=str(raw.get("file", d.file) or "").strip(),
        git_status=bool(git),
        max_chars=max(1000, _to_number(raw.get("max_chars"), int, d.max_chars, "agent.project.max_chars")),
    )


def _parse_subagents(raw: Any) -> SubagentsConfig:
    if not isinstance(raw, dict):
        raise ConfigError("agent.subagents 必须是键值对")
    max_steps = raw.get("max_steps", 25)
    if type(max_steps) is not int or not 1 <= max_steps <= 100:
        raise ConfigError("agent.subagents.max_steps 必须为 1..100 的正整数")
    models = raw.get("models", {})
    if not isinstance(models, dict) or any(
        not isinstance(name, str) or not name.strip() or not isinstance(model, str) or not model.strip()
        for name, model in models.items()
    ):
        raise ConfigError("agent.subagents.models 必须是角色名到模型 profile 名的非空字符串映射")
    return SubagentsConfig(max_steps=max_steps, models={name.strip(): model.strip() for name, model in models.items()})


def _parse_skills(raw: Any, base_dir: Path) -> SkillsConfig:
    if raw is None:
        return SkillsConfig()
    if not isinstance(raw, dict):
        raise ConfigError("skills 必须是键值对")
    enabled = raw.get("enabled", True)
    compat_agents_dir = raw.get("compat_agents_dir", True)
    for key, value in (("enabled", enabled), ("compat_agents_dir", compat_agents_dir)):
        if not isinstance(value, bool):
            raise ConfigError(f"skills.{key} 必须为布尔值（true / false）")
    raw_dirs = raw.get("extra_dirs", [])
    if raw_dirs is None:
        raw_dirs = []
    if not isinstance(raw_dirs, list) or any(not isinstance(item, str) or not item.strip() for item in raw_dirs):
        raise ConfigError("skills.extra_dirs 必须是非空目录路径列表")
    extra_dirs: list[Path] = []
    for item in raw_dirs:
        p = Path(item.strip()).expanduser()
        extra_dirs.append(p.resolve() if p.is_absolute() else (base_dir / p).resolve())
    raw_disabled = raw.get("disabled", [])
    if raw_disabled is None:
        raw_disabled = []
    if not isinstance(raw_disabled, list) or any(
        not isinstance(item, str) or not item.strip() for item in raw_disabled
    ):
        raise ConfigError("skills.disabled 必须是非空技能名列表")
    disabled = list(dict.fromkeys(item.strip().lower() for item in raw_disabled))
    return SkillsConfig(
        enabled=enabled,
        compat_agents_dir=compat_agents_dir,
        extra_dirs=extra_dirs,
        disabled=disabled,
    )


def _parse_snapshots(raw: Any, resolve_path: Callable[[Any, str], Path]) -> SnapshotsConfig:
    if raw is None:
        return SnapshotsConfig(dir=resolve_path(None, "data/snapshots"))
    if not isinstance(raw, dict):
        raise ConfigError("memory.snapshots 必须是键值对")
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ConfigError("memory.snapshots.enabled 必须为布尔值（true / false）")
    raw_max_turns = raw.get("max_turns_per_session")
    max_turns = _to_number(raw_max_turns, int, 50, "memory.snapshots.max_turns_per_session")
    if isinstance(raw_max_turns, (bool, float)) or max_turns < 1:
        raise ConfigError("配置项 memory.snapshots.max_turns_per_session 必须为正整数")
    raw_max_bytes = raw.get("max_file_bytes")
    max_file_bytes = _to_number(raw_max_bytes, int, 5 * 1024 * 1024, "memory.snapshots.max_file_bytes")
    if isinstance(raw_max_bytes, (bool, float)) or max_file_bytes < 1:
        raise ConfigError("配置项 memory.snapshots.max_file_bytes 必须为正整数")
    return SnapshotsConfig(
        enabled=enabled,
        dir=resolve_path(raw.get("dir"), "data/snapshots"),
        max_turns_per_session=max_turns,
        max_file_bytes=max_file_bytes,
    )


def _parse_mcp(raw: Any) -> McpConfig:
    if raw is None:
        return McpConfig()
    if not isinstance(raw, dict):
        raise ConfigError("mcp 必须是键值对")
    enabled = raw.get("enabled", True)
    if not isinstance(enabled, bool):
        raise ConfigError("mcp.enabled 必须为布尔值（true / false）")
    raw_limit = raw.get("direct_tool_limit", 20)
    direct_tool_limit = 20 if raw_limit is None else raw_limit
    if type(direct_tool_limit) is not int or direct_tool_limit < 0:
        raise ConfigError("mcp.direct_tool_limit 必须为非负整数")
    raw_servers = raw.get("servers", {})
    if raw_servers is None:
        raw_servers = {}
    if not isinstance(raw_servers, dict):
        raise ConfigError("mcp.servers 必须是键值对")
    servers: dict[str, dict[str, Any]] = {}
    for name, item in raw_servers.items():
        if not isinstance(name, str) or not name.strip():
            raise ConfigError("mcp.servers 的服务名必须是非空字符串")
        if not isinstance(item, dict):
            raise ConfigError(f"mcp.servers.{name.strip()} 必须是键值对")
        servers[name.strip()] = dict(item)
    return McpConfig(enabled=enabled, direct_tool_limit=direct_tool_limit, servers=servers)


def read_yaml(path: Path) -> dict[str, Any]:
    """读取 YAML 配置文件；空文件返回 {}。"""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"配置文件 {path} 解析失败：{e}") from e
    except OSError as e:
        raise ConfigError(f"无法读取配置文件 {path}：{e}") from e
    if not isinstance(raw, dict):
        raise ConfigError(f"配置文件 {path} 的顶层必须是键值对")
    return raw


def deep_merge(base: Any, override: Any) -> Any:
    """用户配置覆盖默认配置：两边都是字典时逐键合并，否则（标量、列表）整体替换。不修改传入的对象。"""
    if isinstance(base, dict) and isinstance(override, dict):
        merged = dict(base)
        for k, v in override.items():
            merged[k] = deep_merge(base[k], v) if k in base else v
        return merged
    return override


def load_providers_and_models(
    config_path: str | Path,
) -> tuple[dict[str, ProviderConfig], dict[str, ModelConfig]]:
    """从指定配置文件重新加载 providers 和 models（用于对话内添加提供商后的热重载）。"""
    path = Path(config_path).expanduser().resolve()
    if not path.is_file():
        raise ConfigError(f"找不到配置文件：{path}")
    _load_env_for_config(path)
    data = _interpolate(deep_merge(read_yaml(DEFAULT_CONFIG_PATH), read_yaml(path)))
    providers = _parse_providers(data.get("providers"))
    models_raw = data.get("models") or {}
    if not models_raw:
        raise ConfigError(f"{path} 中还没有配置模型（models），请运行 mimir init 或 /provider add 添加")
    models = {str(name): _parse_model(str(name), m, providers=providers) for name, m in models_raw.items()}
    return providers, models


def load_settings(config_path: str | Path | None = None, *, workspace: str | Path | None = None) -> Settings:
    """读取默认配置，再用用户配置覆盖。

    用户配置：-c 指定的文件；未指定时为 MIMIR_HOME/config.yaml，不存在则抛出 SetupRequired。
    相对路径（数据库、对话记录、日志等）相对用户配置所在目录。
    """
    if config_path:
        path = Path(config_path).expanduser()
        if not path.is_file():
            raise ConfigError(f"找不到配置文件：{path}")
    else:
        path = user_config_path()
        if not path.is_file():
            raise SetupRequired(f"还没有配置模型（{path} 不存在），请先运行 mimir init")
    _load_env_for_config(path)
    data = _interpolate(deep_merge(read_yaml(DEFAULT_CONFIG_PATH), read_yaml(path)))
    base_dir = path.resolve().parent

    def resolve_path(value: Any, default: str) -> Path:
        p = Path(str(value or default)).expanduser()
        return p if p.is_absolute() else (base_dir / p).resolve()

    # ---- providers & models ----
    providers = _parse_providers(data.get("providers"))
    models_raw = data.get("models") or {}
    if not models_raw:
        raise ConfigError(f"{path} 中还没有配置模型（models），请运行 mimir init 添加")
    models = {str(name): _parse_model(str(name), m, providers=providers) for name, m in models_raw.items()}

    # ---- agent ----
    a = data.get("agent") or {}
    default_model = str(a.get("default_model") or next(iter(models)))
    if default_model not in models:
        raise ConfigError(f"agent.default_model '{default_model}' 不在 models 中：{', '.join(models)}")
    raw_todo_nudge = a.get("todo_nudge_calls")
    todo_nudge_calls = _to_number(raw_todo_nudge, int, 10, "agent.todo_nudge_calls")
    if isinstance(raw_todo_nudge, (bool, float)) or todo_nudge_calls < 1:
        raise ConfigError("配置项 agent.todo_nudge_calls 必须为正整数")
    raw_loop_threshold = a.get("loop_detect_threshold")
    loop_detect_threshold = _to_number(raw_loop_threshold, int, 3, "agent.loop_detect_threshold")
    if isinstance(raw_loop_threshold, (bool, float)) or not 0 <= loop_detect_threshold <= 20:
        raise ConfigError("配置项 agent.loop_detect_threshold 必须为 0..20 的整数")
    agent = AgentConfig(
        name=str(a.get("name") or "Mimir"),
        system_prompt=str(a.get("system_prompt") or "你是一个乐于助人的 AI 助手。"),
        default_model=default_model,
        recursion_limit=_to_number(a.get("recursion_limit"), int, 50, "agent.recursion_limit"),
        stream_retries=max(0, _to_number(a.get("stream_retries"), int, 5, "agent.stream_retries")),
        todo_nudge_calls=todo_nudge_calls,
        loop_detect_threshold=loop_detect_threshold,
        context=_parse_context(a.get("context") or {}),
        project=_parse_project(a.get("project") or {}),
        subagents=_parse_subagents(a.get("subagents", {})),
    )

    # ---- tools ----
    t = data.get("tools") or {}
    sh = t.get("shell") or {}
    if workspace:  # 命令行参数：相对当前目录
        ws = Path(workspace).expanduser()
        ws = ws if ws.is_absolute() else Path.cwd() / ws
    elif t.get("workspace"):  # 配置文件：相对配置文件目录
        ws = resolve_path(t["workspace"], ".")
    else:
        ws = Path.cwd()
    ws = ws.resolve()
    if not ws.is_dir():
        raise ConfigError(f"工作目录不存在：{ws}")
    rd = t.get("read") or {}
    se = t.get("search") or {}
    require_approval = [str(x) for x in (t.get("require_approval") or [])]
    if "edit_file" in require_approval and "multi_edit" not in require_approval:
        # 已有用户的 require_approval 显式覆盖了默认值，因而不包含新工具：自动把 multi_edit
        # 视为需要确认（它和 edit_file 的风险等级一致），并提示一声。
        require_approval.append("multi_edit")
        logger.info("tools.require_approval 中有 edit_file 但没有 multi_edit，已自动补上 multi_edit")
    disabled = [str(x) for x in (t.get("disabled") or [])]
    for key, names in (("disabled", disabled), ("require_approval", require_approval)):
        if "search_files" in names:
            # 工具已移除（需求文档第 4.7 节）：只提示，不报错，留在名单里也不影响任何工具
            logger.warning("tools.%s 里的 search_files 已移除，可以删掉这一项："
                           "按文件名查找请用 glob，按内容搜索请用 grep", key)
    raw_max_background = sh.get("max_background")
    max_background = _to_number(raw_max_background, int, 4, "tools.shell.max_background")
    if isinstance(raw_max_background, (bool, float)) or max_background < 1:
        raise ConfigError("配置项 tools.shell.max_background 必须为正整数")
    tools = ToolsConfig(
        workspace=ws,
        disabled=disabled,
        require_approval=require_approval,
        max_output_chars=_to_number(t.get("max_output_chars"), int, 8000, "tools.max_output_chars"),
        read_max_lines=max(1, _to_number(rd.get("max_lines"), int, 500, "tools.read.max_lines")),
        read_max_line_chars=max(100, _to_number(rd.get("max_line_chars"), int, 2000, "tools.read.max_line_chars")),
        search_ripgrep=_parse_ripgrep(se.get("ripgrep")),
        shell_enabled=bool(sh.get("enabled", True)),
        shell_executable=_parse_shell_executable(sh.get("executable")),
        shell_timeout=_to_number(sh.get("timeout"), int, 60, "tools.shell.timeout"),
        shell_max_background=max_background,
        shell_env_passthrough=[str(x).strip() for x in (sh.get("env_passthrough") or []) if str(x).strip()],
        shell_output_dir=resolve_path(sh.get("output_dir"), "data/tool-output"),
        blocked_patterns=[str(x) for x in (sh.get("blocked_patterns") or [])],
        **_parse_web(t.get("web", {})),
    )

    # ---- memory / cli / logging ----
    m = data.get("memory") or {}
    tr = m.get("transcripts") or {}
    c = data.get("cli") or {}
    lg = data.get("logging") or {}
    return Settings(
        config_path=path.resolve(),
        agent=agent,
        models=models,
        providers=providers,
        tools=tools,
        skills=_parse_skills(data.get("skills"), base_dir),
        mcp=_parse_mcp(data.get("mcp")),
        memory=MemoryConfig(
            db_path=resolve_path(m.get("db_path"), "data/sessions.db"),
            transcripts_enabled=bool(tr.get("enabled", True)),
            transcripts_dir=resolve_path(tr.get("dir"), "data/transcripts"),
            snapshots=_parse_snapshots(m.get("snapshots"), resolve_path),
        ),
        cli=CLIConfig(
            stream=bool(c.get("stream", True)),
            show_tool_calls=bool(c.get("show_tool_calls", True)),
            show_reasoning=bool(c.get("show_reasoning", True)),
            show_usage=bool(c.get("show_usage", True)),
            history_file=resolve_path(c.get("history_file"), "data/input_history.txt"),
        ),
        logging=LoggingConfig(
            level=str(lg.get("level") or "INFO").upper(),
            file=resolve_path(lg.get("file"), "data/agent.log") if lg.get("file", "data/agent.log") else None,
        ),
    )
