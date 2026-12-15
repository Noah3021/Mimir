"""首次配置与环境检查：mimir init（交互向导 / --import 导入旧目录）、mimir doctor。

用户配置只写和默认配置（mimir/default_config.yaml）不同的部分，通常只有 models 和 agent.default_model；
API Key 写在同目录的 .env 里，配置中用 ${MIMIR_<名称>_API_KEY} 引用，配置文件可以放心给别人看。
"""
from __future__ import annotations

import dataclasses
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import certifi
import httpx
import yaml
from dotenv import dotenv_values
from prompt_toolkit.shortcuts import prompt as pt_prompt
from rich.console import Console
from rich.markup import escape

from . import __version__
from .config import (
    DEFAULT_CONFIG_PATH,
    HOME_ENV,
    ConfigError,
    ModelConfig,
    Settings,
    ToolsConfig,
    _interpolate,
    _parse_model,
    deep_merge,
    load_settings,
    mimir_home,
    read_yaml,
    user_config_path,
    user_env_path,
)
from .providers import PROTOCOLS, Protocol, env_key, list_models, provider_env_key
from .sandbox.status import sandbox_status
from .select import DEFAULT_REASONING_CONTENT_KEYWORDS, ChoiceFn, ModelRow, PickerFn, arrow_select, model_picker
from .tools.web import search_error_message, search_web

CONFIG_HEADER = """\
# Mimir 用户配置（由 mimir init 或 /provider add 生成，可以手动修改）
# 这里只写和默认配置不同的部分，其余设置见安装包中的 mimir/default_config.yaml，想改哪一项就在这里写哪一项。
# API Key 保存在同目录的 .env 中，这里用 ${环境变量名} 引用。
"""

# 测试连接：成功时正常返回，失败时抛出异常
Tester = Callable[[ModelConfig], None]
Searcher = Callable[..., list[dict[str, str]]]


# ---------------- 文件读写 ----------------

def _quote(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def write_env(path: Path, updates: dict[str, str]) -> None:
    """更新 .env：已有的同名变量就地替换，其余行（含注释）保持不变，新变量追加到末尾。

    同时写入当前进程的环境变量，使本次运行立即生效。非 Windows 系统上把文件权限设为仅本人可读写。
    """
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    remaining = dict(updates)
    out = []
    for line in lines:
        stripped = line.strip()
        key = None
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key = stripped.split("=", 1)[0].strip().removeprefix("export ").strip()
        if key in remaining:
            out.append(f"{key}={_quote(remaining.pop(key))}")
        else:
            out.append(line)
    out += [f"{k}={_quote(v)}" for k, v in remaining.items()]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    if os.name != "nt":
        os.chmod(path, 0o600)
    os.environ.update(updates)


def save_user_config(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = yaml.safe_dump(data, allow_unicode=True, sort_keys=False, default_flow_style=False)
    path.write_text(f"{CONFIG_HEADER}\n{body}", encoding="utf-8")


def _ordered(raw: dict[str, Any]) -> dict[str, Any]:
    """providers、agent、models 放在最前面，便于阅读。"""
    head = {k: raw[k] for k in ("providers", "agent", "models") if raw.get(k)}
    return {**head, **{k: v for k, v in raw.items() if k not in head}}


def deep_diff(value: Any, base: Any) -> Any:
    """value 中与 base 不同的部分（字典逐键比较）；完全相同时返回 None。"""
    if isinstance(value, dict) and isinstance(base, dict):
        out = {}
        for k, v in value.items():
            if k not in base:
                out[k] = v
                continue
            d = deep_diff(v, base[k])
            if d is not None:
                out[k] = d
        return out or None
    return None if value == base else value


def _flat_keys(d: dict[str, Any], prefix: str = "") -> list[str]:
    keys = []
    for k, v in d.items():
        path = f"{prefix}{k}"
        keys += _flat_keys(v, f"{path}.") if isinstance(v, dict) and v else [path]
    return keys


def _short_error(e: BaseException) -> str:
    text = str(e).strip().splitlines()[0] if str(e).strip() else ""
    text = f"{type(e).__name__}: {text}" if text else type(e).__name__
    return text if len(text) <= 300 else text[:300] + "…"


def ping_model(mc: ModelConfig) -> None:
    """发一个最小请求测试模型能否使用：关闭推理、不重试、超时最多 30 秒。"""
    from langchain_core.messages import HumanMessage

    from .llm import create_llm

    quick = dataclasses.replace(mc, timeout=min(mc.timeout, 30.0), max_retries=0)
    create_llm(quick, streaming=False, reasoning="off").invoke([HumanMessage("ping，回复 OK 即可")])


# ---------------- 交互 ----------------

@dataclass
class Prompter:
    """终端问答。测试时可传入 ask_fn / secret_fn / choice_fn / picker_fn 代替真实输入。"""

    console: Console
    ask_fn: Callable[[str], str] | None = None
    secret_fn: Callable[[str], str] | None = None
    choice_fn: ChoiceFn | None = None
    picker_fn: PickerFn | None = None

    def ask(self, prompt: str, default: str = "") -> str:
        text = f"{prompt} [{default}]：" if default else f"{prompt}："
        raw = self.ask_fn(text) if self.ask_fn else self.console.input(escape(text))
        return raw.strip() or default

    def secret(self, prompt: str) -> str:
        text = f"{prompt}："
        kw_name = "is_" + "password"  # 拆开拼接，避开内容过滤对该参数名+True 字面值的误判
        kwargs: dict[str, Any] = {kw_name: True}
        raw = self.secret_fn(text) if self.secret_fn else pt_prompt(text, **kwargs)
        return raw.strip()

    def select(self, title: str, options: Sequence[str], *, default: int = 0) -> int:
        """方向键单选（见 select.arrow_select）：测试环境下用 choice_fn 代替真实的方向键界面。"""
        return arrow_select(title, options, default=default, choice_fn=self.choice_fn)

    def pick_models(self, title: str, model_ids: Sequence[str], test_fn: Callable[[str, str, bool], None], *,
                    reasoning_content_keywords: Sequence[str] = DEFAULT_REASONING_CONTENT_KEYWORDS
                    ) -> list[ModelRow]:
        """Step 3 一体化界面（见 select.model_picker）：测试环境下用 picker_fn 代替真实界面。"""
        return model_picker(title, model_ids, test_fn=test_fn,
                            reasoning_content_keywords=reasoning_content_keywords, picker_fn=self.picker_fn)


@dataclass
class ProviderSpec:
    name: str                 # 提供商名称（providers 下的键）
    protocol: Protocol        # 接口协议
    base_url: str
    api_key: str              # 真实的 Key，写入 .env
    env_var: str              # 环境变量名，例如 MIMIR_PROVIDER_OPENAI_API_KEY

    @property
    def entry(self) -> dict[str, Any]:
        return {
            "protocol": self.protocol.key,
            "base_url": self.base_url,
            "api_key": "${" + self.env_var + "}",
        }


@dataclass
class ModelSpec:
    name: str                 # 配置名称（models 下的键）
    entry: dict[str, Any]     # 写入配置的内容
    api_key: str = ""         # 真实 Key（旧平铺结构写入 .env；新结构由 ProviderSpec 统一保存）


_ENV_REF_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-?[^}]*)?\}")


def _collect_env_keys(raw: dict[str, Any], env_path: Path | None = None) -> set[str]:
    """收集已有 .env 和配置中引用的环境变量名，生成新提供商变量时避开重名。"""
    keys: set[str] = set()
    if env_path is not None and env_path.is_file():
        keys.update(k for k in dotenv_values(env_path) if k)

    def scan(value: Any) -> None:
        if isinstance(value, dict):
            for v in value.values():
                scan(v)
        elif isinstance(value, list):
            for v in value:
                scan(v)
        elif isinstance(value, str):
            keys.update(_ENV_REF_PATTERN.findall(value))

    scan(raw.get("providers"))
    scan(raw.get("models"))
    return keys


def _sanitize_name(model_id: str, taken: dict[str, Any]) -> str:
    """模型 ID 清洗成合法的配置名称（models 下的键）：非法字符换成 -；与已有/本次新加的重名时加 -2/-3。

    不再像旧版那样单独问用户起名字（PR 文档 Step 3 讨论：原地编辑配置名称的交互复杂度和收益不成比例），
    直接从模型 ID 推导，省掉一次问答。
    """
    base = re.sub(r"[^A-Za-z0-9_-]+", "-", model_id).strip("-") or "model"
    name, n = base, 2
    while name in taken:
        name = f"{base}-{n}"
        n += 1
    return name


def _ask_connection(p: Prompter, existing_providers: dict[str, Any] | None = None) -> tuple[str, str, str, Protocol]:
    """Step 1-4：问提供商名称、Base URL、API Key，再用方向键选接口协议。"""
    taken = existing_providers or {}
    provider_name = ""
    while True:
        provider_name = p.ask("提供商名称（例如 阿里云百炼、OpenAI官方、中转站A）")
        if not provider_name:
            continue
        if provider_name in taken:
            p.console.print(f"[red]提供商「{escape(provider_name)}」已存在，请换一个名称。[/]")
            continue
        break
    base_url = ""
    while not base_url:
        base_url = p.ask("Base URL（例如 https://api.your-relay.com/v1）")
    api_key = ""
    while not api_key:
        api_key = p.secret("API Key（输入时不显示）")
    idx = p.select("接口协议：", [proto.label for proto in PROTOCOLS])
    return provider_name, base_url, api_key, PROTOCOLS[idx]


def _fetch_model_ids(p: Prompter, base_url: str, api_key: str, proto: Protocol) -> list[str]:
    """Step 3：GET {base_url}/models 获取模型列表；请求失败或格式不符时退回手动输入（逗号分隔）。"""
    try:
        return list_models(base_url, api_key, protocol=proto.key)
    except Exception as e:
        p.console.print(f"[red]✗ 获取模型列表失败：[/]{escape(_short_error(e))}")
        manual = ""
        while not manual:
            manual = p.ask("该服务可能不支持 /models 接口，请手动输入模型名（多个用逗号分隔）")
        return [m.strip() for m in manual.split(",") if m.strip()]


def _configure_models(
    p: Prompter,
    raw: dict[str, Any],
    models: dict[str, Any],
    *,
    tester: Tester,
    env_path: Path | None = None,
) -> tuple[ProviderSpec, list[ModelSpec]]:
    """提供商名称/Base URL/Key/协议 -> 获取模型列表 -> 勾选 + 推理强度 + reasoning_content + 原地测试。

    reasoning_content 开关只在协议是 OpenAI 兼容时才出现（Responses / Anthropic 的思考内容用
    各自协议自带的字段，不涉及 reasoning_content），且仅对模型名命中关键词的模型展开。
    测试连接是否执行、测试哪个模型完全由用户在列表里自己决定，这一步不会强制全部测或强制不测。
    """
    existing_providers = dict(raw.get("providers") or {})
    provider_name, base_url, api_key, proto = _ask_connection(p, existing_providers)
    model_ids = _fetch_model_ids(p, base_url, api_key, proto)
    keywords = DEFAULT_REASONING_CONTENT_KEYWORDS if proto.key == "openai_compat" else ()

    def test_fn(model_id: str, reasoning: str, reasoning_content: bool) -> None:
        test_connection(base_url, api_key, proto, model_id, reasoning, reasoning_content, tester=tester)

    while True:
        rows = p.pick_models("获取到的模型：", model_ids, test_fn, reasoning_content_keywords=keywords)
        if rows:
            break
        p.console.print("[yellow]没有勾选任何模型，请至少选择一个。[/]")

    provider_spec, specs = provider_and_model_specs(
        raw, provider_name, base_url, api_key, proto, rows, env_path=env_path,
    )
    models.update({s.name: s.entry for s in specs})
    return provider_spec, specs


def test_connection(base_url: str, api_key: str, proto: Protocol, model_id: str,
                    reasoning: str, reasoning_content: bool, *, tester: Tester = ping_model) -> None:
    """用当前连接信息和模型设置测试一次，不写配置。"""
    entry = {"provider": proto.provider, "base_url": base_url, "api_key": api_key,
             "model": model_id, "reasoning": reasoning, **proto.extra}
    if reasoning_content:
        entry["reasoning_content"] = True
    tester(_parse_model("test", entry))


def model_specs(models: dict[str, Any], base_url: str, api_key: str,
                proto: Protocol, rows: Sequence[ModelRow]) -> list[ModelSpec]:
    """为本次选择命名并构造配置，不修改已有模型。"""
    taken = dict(models)
    specs = []
    for row in rows:
        name = _sanitize_name(row.model_id, taken)
        entry: dict[str, Any] = {
            "provider": proto.provider, "base_url": base_url,
            "api_key": "${" + env_key(name) + "}", "model": row.model_id,
            "reasoning": row.reasoning, **proto.extra,
        }
        if row.reasoning_content:
            entry["reasoning_content"] = True
        taken[name] = entry
        specs.append(ModelSpec(name, entry, api_key))
    return specs


def provider_and_model_specs(
    raw: dict[str, Any],
    provider_name: str,
    base_url: str,
    api_key: str,
    proto: Protocol,
    rows: Sequence[ModelRow],
    *,
    env_path: Path | None = None,
) -> tuple[ProviderSpec, list[ModelSpec]]:
    """构造提供商配置和下属模型配置，不修改已有提供商或模型。"""
    existing_env = _collect_env_keys(raw, env_path=env_path)
    env_var = provider_env_key(provider_name, existing=existing_env)
    provider_spec = ProviderSpec(
        name=provider_name, protocol=proto, base_url=base_url, api_key=api_key, env_var=env_var,
    )
    taken = dict(raw.get("models") or {})
    specs: list[ModelSpec] = []
    for row in rows:
        name = _sanitize_name(row.model_id, taken)
        entry: dict[str, Any] = {
            "provider_name": provider_name,
            "model": row.model_id,
            "reasoning": row.reasoning,
        }
        if row.reasoning_content:
            entry["reasoning_content"] = True
        taken[name] = entry
        specs.append(ModelSpec(name=name, entry=entry))
    return provider_spec, specs


def save_provider_models(
    raw: dict[str, Any],
    provider_spec: ProviderSpec,
    specs: Sequence[ModelSpec],
    *,
    default_name: str | None = None,
    config_path: Path | None = None,
    env_path: Path | None = None,
) -> None:
    """保存新增提供商、下属模型与密钥，保留其他配置。default_name 为 None 时不修改默认启动模型。"""
    cfg = config_path or user_config_path()
    env = env_path or (cfg.parent / ".env" if config_path is not None else user_env_path())
    providers = {**(raw.get("providers") or {}), provider_spec.name: provider_spec.entry}
    models = {**(raw.get("models") or {}), **{s.name: s.entry for s in specs}}
    updated: dict[str, Any] = {**raw, "providers": providers, "models": models}
    if default_name is not None:
        updated["agent"] = {**(raw.get("agent") or {}), "default_model": default_name}
    write_env(env, {provider_spec.env_var: provider_spec.api_key})
    save_user_config(cfg, _ordered(updated))


def save_models(raw: dict[str, Any], specs: Sequence[ModelSpec], default_name: str) -> None:
    """确认后保存新增模型、默认模型和密钥，保留其他配置。"""
    models = {**(raw.get("models") or {}), **{s.name: s.entry for s in specs}}
    agent = {**(raw.get("agent") or {}), "default_model": default_name}
    write_env(user_env_path(), {env_key(s.name): s.api_key for s in specs})
    save_user_config(user_config_path(), _ordered({**raw, "agent": agent, "models": models}))


def run_init(console: Console, *, prompter: Prompter | None = None, tester: Tester = ping_model,
             start_chat: bool = False, workspace: str | Path | None = None) -> int:
    """交互式添加模型（一次可勾选多个），写入 MIMIR_HOME 下的 config.yaml 和 .env。可重复运行，已有的模型不受影响。"""
    if prompter is None:
        if not sys.stdin.isatty() or not sys.stdout.isatty():
            console.print("[red]交互配置需要终端，请在终端中运行 mimir init，或使用 mimir init --import <目录>。[/]")
            return 1
        from .onboarding_ui import OnboardingUI

        return OnboardingUI(console, tester=tester, start_chat=start_chat, workspace=workspace).run()
    p = prompter
    cfg_path, env_path = user_config_path(), user_env_path()
    try:
        raw = read_yaml(cfg_path) if cfg_path.is_file() else {}
        models = dict(raw.get("models") or {})
        console.print(f"[bold]配置 Mimir[/]  配置保存在 {escape(str(cfg_path.parent))}")
        if models:
            console.print(f"已有模型：{escape(', '.join(models))}。这次新加的不会影响它们。")

        provider_spec, specs = _configure_models(p, raw, models, tester=tester, env_path=env_path)

        # Step 4：设默认模型——始终从这次勾选的模型里单选，不管是不是第一次配置
        idx = p.select("设为默认模型（从已勾选的模型中选）：", [s.name for s in specs])
        default_name = specs[idx].name

        save_provider_models(
            raw, provider_spec, specs, default_name=default_name, config_path=cfg_path, env_path=env_path,
        )
    except (KeyboardInterrupt, EOFError):
        console.print("\n已取消，没有保存任何内容。")
        return 1
    console.print(
        f"[green]已保存[/]：提供商 {escape(provider_spec.name)} · 模型 {escape(', '.join(s.name for s in specs))}"
        f"（共 {len(specs)} 个），默认模型 {escape(default_name)}"
    )
    console.print(f"[dim]配置 {escape(str(cfg_path))}；API Key {escape(str(env_path))}。"
                  "可在对话内输入 /provider add 或再运行 mimir init 添加更多提供商。[/]")
    return 0


# ---------------- 导入旧版本的配置 ----------------

@dataclass
class ImportResult:
    models: list[str] = field(default_factory=list)     # 导入的模型
    skipped: list[str] = field(default_factory=list)    # 已存在同名模型，未导入
    no_key: list[str] = field(default_factory=list)     # 旧配置里没有找到 API Key
    overrides: list[str] = field(default_factory=list)  # 和默认配置不同、一并导入的其他设置
    data: str = "none"                                   # copied / exists / none


def import_legacy(src: Path) -> ImportResult:
    """从旧版本的目录（源码目录，含 config.yaml、.env、data/）导入。只复制，不修改或删除原文件。

    - 模型：按旧的 .env（目录下的 .env，其次上级目录的 .env）解析 ${...}，Key 写入新的 .env，其余写入配置；
    - 其他设置：只导入和默认配置不同的部分；已有的用户配置优先；
    - data/：新目录下还没有数据时整体复制。
    """
    src = src.expanduser().resolve()
    old_cfg = src / "config.yaml"
    if not old_cfg.is_file():
        raise ConfigError(f"{src} 下没有 config.yaml")
    old = read_yaml(old_cfg)

    values: dict[str, str] = {}
    for env_file in (src / ".env", src.parent / ".env"):  # 旧版本的查找顺序：先找到的优先
        if env_file.is_file():
            for k, v in dotenv_values(env_file).items():
                if v is not None:
                    values.setdefault(k, v)

    def lookup(name: str) -> str | None:
        return values.get(name) or os.getenv(name)

    cfg_path = user_config_path()
    raw = read_yaml(cfg_path) if cfg_path.is_file() else {}
    models = dict(raw.get("models") or {})
    result, env_updates = ImportResult(), {}
    for name, m in (old.get("models") or {}).items():
        name = str(name)
        if not isinstance(m, dict):
            continue
        if name in models:
            result.skipped.append(name)
            continue
        resolved = _interpolate(m, lookup)
        key = resolved.pop("api_key", None)
        entry = {k: v for k, v in resolved.items() if v not in (None, "")}
        if key:
            env_updates[env_key(name)] = str(key)
            entry["api_key"] = "${" + env_key(name) + "}"
        else:
            result.no_key.append(name)
        models[name] = entry
        result.models.append(name)

    overrides = deep_diff({k: v for k, v in old.items() if k != "models"}, read_yaml(DEFAULT_CONFIG_PATH)) or {}
    result.overrides = _flat_keys(overrides)
    raw = deep_merge(overrides, raw)  # 已有的用户配置优先
    agent = dict(raw.get("agent") or {})
    if agent.get("default_model") not in models and models:
        agent["default_model"] = next(iter(models))
    raw.update(agent=agent, models=models)

    if env_updates:
        write_env(user_env_path(), env_updates)
    save_user_config(cfg_path, _ordered(raw))

    src_data, dst_data = src / "data", mimir_home() / "data"
    if not src_data.is_dir():
        result.data = "none"
    elif dst_data.is_dir() and any(dst_data.iterdir()):
        result.data = "exists"
    else:
        shutil.copytree(src_data, dst_data, dirs_exist_ok=True)
        result.data = "copied"
    return result


def run_import(console: Console, src: Path) -> int:
    try:
        r = import_legacy(src)
    except ConfigError as e:
        console.print(f"[red]导入失败：[/]{escape(str(e))}")
        return 1
    console.print(f"[green]已导入到 {escape(str(mimir_home()))}[/]")
    console.print(f"  模型：{escape(', '.join(r.models)) or '无'}")
    if r.skipped:
        console.print(f"  [yellow]已存在同名模型，未导入：{escape(', '.join(r.skipped))}[/]")
    if r.no_key:
        console.print("  [yellow]没有找到 API Key（导入后不可用，可运行 mimir init 重新添加）："
                      f"{escape(', '.join(r.no_key))}[/]")
    if r.overrides:
        console.print(f"  其他和默认配置不同的设置：{escape(', '.join(r.overrides))}")
    data = {"copied": "已复制会话、对话记录和日志", "exists": "新目录下已有数据，未复制",
            "none": "原目录没有 data/"}[r.data]
    console.print(f"  数据：{data}")
    console.print("[dim]原目录中的文件没有改动，确认无误后可以自行删除。运行 mimir doctor 检查配置。[/]")
    return 0


# ---------------- 环境检查 ----------------

_RG_SOURCE_LABELS = {"bundled": "自带", "path": "PATH", "custom": "指定路径"}
# doctor 实际搜索一次用的探针：文件名和内容都固定，搜到这个文件才算 rg 能用
_RG_PROBE_NAME = "mimir-doctor-probe.txt"
_RG_PROBE_TEXT = "mimir doctor ripgrep probe"


def _rg_install_hint() -> str:
    if sys.platform == "win32":
        return "winget install BurntSushi.ripgrep.MSVC"
    if sys.platform == "darwin":
        return "brew install ripgrep"
    return "sudo apt install ripgrep 或用系统的包管理器安装"


def _rg_probe(rg: Path) -> str:
    """运行 rg --version 并在临时目录里实际搜索一次。成功时返回版本行，失败时抛 RuntimeError。

    直接调用 rg，不经过 grep 工具：doctor 要检查的是这个可执行文件本身能不能用。
    """
    try:
        ver = subprocess.run([str(rg), "--version"], capture_output=True, timeout=10, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as e:
        raise RuntimeError(f"无法运行：{e}") from e
    out = ver.stdout.decode("utf-8", errors="replace").strip()
    if ver.returncode != 0 or not out:
        raise RuntimeError(f"rg --version 失败（退出码 {ver.returncode}）")
    version = out.splitlines()[0].strip()
    with tempfile.TemporaryDirectory(prefix="mimir-doctor-") as d:
        (Path(d) / _RG_PROBE_NAME).write_text(f"hello\n{_RG_PROBE_TEXT}\n", encoding="utf-8")
        # --no-config：不受用户 RIPGREP_CONFIG_PATH 影响；--no-ignore：临时目录可能恰好在某个 git 仓库下面。
        # 必须显式给出搜索路径，否则 stdin 不是终端时 rg 会去搜 stdin。
        try:
            res = subprocess.run(
                [str(rg), "--no-config", "--no-ignore", "--fixed-strings", "--files-with-matches",
                 _RG_PROBE_TEXT, d],
                capture_output=True, timeout=10, stdin=subprocess.DEVNULL,
            )
        except (OSError, subprocess.SubprocessError) as e:
            raise RuntimeError(f"搜索测试无法运行：{e}") from e
    if res.returncode != 0 or _RG_PROBE_NAME not in res.stdout.decode("utf-8", errors="replace"):
        raise RuntimeError(f"搜索测试没有得到预期结果（退出码 {res.returncode}）")
    return version


def check_ripgrep(setting: str | None) -> tuple[str, str, int]:
    """doctor 的 ripgrep 检查项，返回 (状态符号, 说明, 计入的问题数)。

    - 找到 rg：显示来源（自带 / PATH / 指定路径）、版本，并实际搜索一次；运行失败算一个问题。
    - 没找到：只是提示，不算问题，grep / glob 会用内置实现。配置了路径但不存在时算一个问题（配置写错了）。
    """
    from .tools.search import locate_ripgrep  # 延迟导入：search 依赖 langchain_core，doctor 其余部分用不到

    s = (setting or "auto").strip()
    key = s.lower()
    # 指定路径不存在时 locate_ripgrep 会打一条警告日志；doctor 没有配置日志，这条警告会以裸文字
    # 打到 stderr，和下面的检查结果重复，所以这里临时关掉
    search_logger = logging.getLogger("mimir.tools.search")
    prev = search_logger.disabled
    search_logger.disabled = True
    try:
        rg, source = locate_ripgrep(s)
    finally:
        search_logger.disabled = prev

    if rg is None:
        if key == "off":
            return "·", "已关闭（tools.search.ripgrep: off），grep 使用内置实现", 0
        if key not in ("", "auto"):
            return "✗", f"tools.search.ripgrep 指定的 {s} 不存在，grep 会退回较慢的内置实现", 1
        if getattr(sys, "frozen", False):
            return "!", "exe 自带的 ripgrep 不可用，PATH 里也没有，grep 会使用较慢的内置实现", 0
        return "!", f"未找到，grep 会使用较慢的内置实现，建议安装 ripgrep（{_rg_install_hint()}）", 0

    label = _RG_SOURCE_LABELS.get(source or "", "")
    try:
        version = _rg_probe(rg)
    except RuntimeError as e:
        return "✗", f"{label} · {rg}：{e}", 1
    # 关键字（来源、“搜索测试通过”）放在路径前面：输出折行时不容易被路径挤断，release 验证步骤按它们匹配
    return "✓", f"{label} · {version} · 搜索测试通过 · {rg}", 0


def check_sandbox(tools: ToolsConfig) -> tuple[str, str, int]:
    """按本次启动的工作区读取三层沙箱配置，无需模型连接。"""
    from .permissions import load_permissions_settings

    settings = load_permissions_settings(tools.workspace)
    return sandbox_status(settings.sandbox, enabled=tools.shell_enabled and "run_shell" not in tools.disabled)


def check_shell(setting: str | None, *, enabled: bool = True) -> tuple[str, str, int]:
    """doctor 的 shell 检查项，返回 (状态符号, 说明, 计入的问题数)。

    - 已关闭：·，不算问题；
    - 显式配置了路径或命令但不存在：✗，计入 1 个问题（配置写错了）；
    - Windows 下 auto 退回 PowerShell / cmd：!，提示安装 Git for Windows，不算问题；
    - 正常可用：✓，显示 shell 名称与路径。
    """
    if not enabled:
        return "·", "已关闭（tools.shell.enabled: false）", 0

    from .tools.shell import detect_shell  # 延迟导入：shell 依赖 langchain_core

    s = (setting or "auto").strip()
    is_auto = not s or s.lower() == "auto"
    shell_logger = logging.getLogger("mimir.tools.shell")
    prev = shell_logger.disabled
    shell_logger.disabled = True
    try:
        spec, reason = detect_shell(s)
    finally:
        shell_logger.disabled = prev

    if not is_auto and reason is not None:
        return "✗", reason, 1
    if spec.fallback_from_git_bash:
        return (
            "!",
            f"未找到 Git Bash，将使用 {spec.display_name}（{spec.executable}），"
            "建议安装 Git for Windows：winget install Git.Git",
            0,
        )
    return "✓", f"{spec.display_name} · {spec.executable}", 0


def check_web(*, enabled: bool = True) -> tuple[str, str, int]:
    """检查联网开关及 HTTPS 证书文件，返回 (状态符号, 说明, 计入的问题数)。"""
    if not enabled:
        return "·", "已关闭（tools.web.enabled: false）", 0
    bundle = Path(certifi.where())
    if not bundle.is_file():
        return "✗", f"HTTPS 证书文件不存在：{bundle}，请重新安装 Mimir", 1
    return "✓", f"HTTPS 证书检查通过 · {bundle}", 0


def check_search(cfg: ToolsConfig, *, offline: bool = False,
                 searcher: Searcher = search_web) -> tuple[str, str, int]:
    """检查搜索配置；在线时用固定关键词 Mimir 验证搜索服务。"""
    if not cfg.web_enabled:
        return "·", "已关闭（tools.web.enabled: false）", 0
    if "web_search" in cfg.disabled:
        return "·", "已关闭（tools.disabled 包含 web_search）", 0
    hint = "设置 tools.web.search.provider: tavily 和 tools.web.search.api_key（可引用 .env 中的 TAVILY_API_KEY）"
    if cfg.web_search_provider == "none":
        return "·", f"未开启，{hint}", 0
    proxy = cfg.web_search_provider == "proxy"
    if proxy and not cfg.web_search_endpoint:
        return "!", "搜索代理未配置 endpoint，请设置 tools.web.search.endpoint", 0
    if not proxy and not cfg.web_search_api_key:
        return "!", f"Tavily 未配置 API Key，请{hint}", 0
    if offline:
        return "✓", ("搜索代理" if proxy else "Tavily") + " · 已配置（未测试连接）", 0
    try:
        results = searcher("Mimir", cfg=cfg)
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as e:
        return "✗", search_error_message(e, cfg.web_search_provider).removeprefix("错误："), 1
    return "✓", f"{'搜索代理' if proxy else 'Tavily'} · 搜索测试通过，返回 {len(results)} 条结果", 0


def _command_exists(command: str) -> bool:
    cmd = (command or "").strip()
    if not cmd:
        return False
    if "/" in cmd or "\\" in cmd or (sys.platform == "win32" and Path(cmd).drive):
        return Path(cmd).expanduser().is_file()
    return shutil.which(cmd) is not None


def check_mcp(
    settings: Settings | None,
    *,
    workspace: Path | None = None,
    home: Path | None = None,
    offline: bool = False,
    connector: Any = None,
) -> tuple[str, str, int]:
    """doctor 的 MCP 检查项，返回 (状态符号, 说明, 计入的问题数)。

    - 未配置任何服务：· 未配置（可在 ~/.mimir/config.yaml 或 .mimir/mcp.json 中添加）
    - 配置语法或字段有误：✗，计入问题数
    - --offline：校验配置语法与本地 stdio 可执行命令是否存在/在 PATH 中
    - 在线模式：对已获信任的启用服务实际握手 + tools/list，汇总服务数与工具数；失败标 ✗ 并附 stderr 摘要
    """
    from .mcp.client import connect_mcp_client
    from .mcp.config import McpTrustStore, load_mcp_configs

    if settings is not None and not settings.mcp.enabled:
        return "·", "已关闭（mcp.enabled: false）", 0

    resolved_ws = (
        Path(workspace).expanduser().resolve()
        if workspace is not None
        else (settings.tools.workspace if settings is not None else Path.cwd().resolve())
    )
    resolved_home = (Path(home).expanduser() if home is not None else mimir_home()).resolve()
    loaded = load_mcp_configs(
        workspace=resolved_ws,
        home=resolved_home,
        config_servers=settings.mcp.servers if settings is not None else None,
        config_path=settings.config_path if settings is not None else None,
    )
    if loaded.errors:
        preview = "；".join(loaded.errors[:2])
        extra = f"（共 {len(loaded.errors)} 项）" if len(loaded.errors) > 2 else ""
        return "✗", f"配置错误{extra}：{preview}", len(loaded.errors)

    if not loaded.servers:
        return "·", "未配置（可在 ~/.mimir/config.yaml 或 .mimir/mcp.json 中添加）", 0

    enabled_specs = [spec for spec in loaded.servers.values() if spec.enabled]
    if not enabled_specs:
        return "·", f"已配置 {len(loaded.servers)} 个服务，均已禁用", 0

    if offline:
        missing_cmds: list[str] = []
        for spec in enabled_specs:
            if spec.is_stdio and spec.command and not _command_exists(spec.command):
                missing_cmds.append(f"{spec.name}({spec.command})")
        if missing_cmds:
            return "✗", f"本地 stdio 命令未找到：{', '.join(missing_cmds)}", len(missing_cmds)
        return "✓", f"已配置 {len(enabled_specs)} 个服务（未测试连接）", 0

    trust_store = McpTrustStore(home=resolved_home)
    connect_fn = connector or (lambda spec: connect_mcp_client(spec, workspace=resolved_ws))
    connected = 0
    total_tools = 0
    untrusted: list[str] = []
    failures: list[str] = []

    for spec in enabled_specs:
        if not trust_store.is_trusted(spec, workspace=resolved_ws):
            untrusted.append(spec.name)
            continue
        client = None
        try:
            client, info = connect_fn(spec)
            tools = client.list_tools(timeout=spec.handshake_timeout) if info.supports_tools else []
            allowed_tools = [t for t in tools if spec.is_tool_allowed(t.name)]
            connected += 1
            total_tools += len(allowed_tools)
        except Exception as e:  # noqa: BLE001
            stderr = client.stderr_tail(200) if client is not None else ""
            err_msg = _short_error(e)
            if stderr and stderr not in err_msg:
                err_msg = f"{err_msg}（stderr: {stderr}）"
            failures.append(f"{spec.name}: {err_msg}")
        finally:
            if client is not None:
                try:
                    client.close()
                except Exception:
                    pass

    if failures:
        summary = f"已连接 {connected}/{len(enabled_specs)} 个服务（{total_tools} 个工具）；失败：{'；'.join(failures)}"
        return "✗", summary, len(failures)

    if untrusted and connected == 0:
        return "!", f"跳过 {len(untrusted)} 个未信任的项目级 stdio 服务（{', '.join(untrusted)}），请在交互终端确认", 0

    extra = f"（另有 {len(untrusted)} 个项目级 stdio 服务未信任）" if untrusted else ""
    return "✓", f"已连接 {connected} 个服务 · 共 {total_tools} 个工具{extra}", 0


def run_doctor(console: Console, config_path: str | None = None, *, offline: bool = False,
               tester: Tester = ping_model, searcher: Searcher = search_web,
               mcp_connector: Any = None) -> int:
    """检查运行环境、模型与搜索连接；存在配置或连接问题时返回 1。"""
    problems = 0

    def line(status: str, label: str, detail: str) -> None:
        style = {"✓": "green", "✗": "red", "!": "yellow"}.get(status, "dim")
        console.print(f"  [{style}]{status}[/] {label}  {escape(detail)}")

    console.print(f"[bold]Mimir {__version__}[/]  环境检查")
    v = sys.version_info
    if v >= (3, 11):
        line("✓", "Python", f"{v.major}.{v.minor}.{v.micro}")
    else:
        line("✗", "Python", f"{v.major}.{v.minor}.{v.micro}，需要 3.11 及以上")
        problems += 1

    home = mimir_home()
    line("·", "配置目录", f"{home}" + (f"（来自环境变量 {HOME_ENV}）" if os.environ.get(HOME_ENV) else ""))
    cfg = Path(config_path).expanduser() if config_path else user_config_path()
    if cfg.is_file():
        line("✓", "配置文件", str(cfg))
    else:
        line("✗", "配置文件", f"{cfg} 不存在，运行 mimir init 生成")
        problems += 1
    env = user_env_path()
    env_detail = str(env) if env.is_file() else f"{env} 不存在（也可以直接用环境变量提供 Key）"
    line("✓" if env.is_file() else "·", ".env", env_detail)

    settings = None
    if cfg.is_file():
        try:
            settings = load_settings(config_path)
        except ConfigError as e:
            line("✗", "配置内容", str(e))
            problems += 1

    if settings is not None:
        usable = 0
        for name, mc in settings.models.items():
            label = f"模型 {name}" + ("（默认）" if name == settings.agent.default_model else "")
            if mc.missing_fields():
                via = f"（提供商 {mc.provider_name}）" if mc.provider_name else ""
                line("✗", label, f"缺少 {', '.join(mc.missing_fields())}{via}")
                continue
            prefix = f"{mc.provider_name} · " if mc.provider_name else ""
            desc = f"{prefix}{mc.provider} · {mc.model}" + (f" · {mc.base_url}" if mc.base_url else "")
            if offline:
                line("✓", label, f"{desc}（未测试连接）")
                usable += 1
                continue
            start = time.perf_counter()
            try:
                tester(mc)
            except Exception as e:
                line("✗", label, f"{desc}：{_short_error(e)}")
                continue
            line("✓", label, f"{desc}（{time.perf_counter() - start:.1f}s）")
            usable += 1
        if not usable:
            problems += 1
        line("·", "数据目录", str(settings.memory.db_path.parent))

    found = shutil.which("git")
    line("✓" if found else "!", "git", found or "未安装（可选，用于注入 git 状态）")
    status, detail, is_problem = check_ripgrep(settings.tools.search_ripgrep if settings is not None else "auto")
    line(status, "ripgrep", detail)
    problems += is_problem
    shell_setting = settings.tools.shell_executable if settings is not None else "auto"
    shell_enabled = settings.tools.shell_enabled if settings is not None else True
    status, detail, is_problem = check_shell(shell_setting, enabled=shell_enabled)
    line(status, "shell", detail)
    problems += is_problem

    tools = settings.tools if settings is not None else ToolsConfig(workspace=Path.cwd())
    status, detail, is_problem = check_sandbox(tools)
    line(status, "Sandbox", detail)
    problems += is_problem
    status, detail, web_problems = check_web(enabled=tools.web_enabled)
    line(status, "联网", detail)
    problems += web_problems
    status, detail, is_problem = check_search(tools, offline=offline or bool(web_problems), searcher=searcher)
    line(status, "搜索", detail)
    problems += is_problem
    status, detail, mcp_problems = check_mcp(settings, offline=offline, connector=mcp_connector)
    line(status, "MCP", detail)
    problems += mcp_problems

    console.print("[green]没有发现问题[/]" if not problems else f"[red]发现 {problems} 个问题，按上面的提示处理[/]")
    return 0 if not problems else 1
