"""模型选择持久化与模型、提供商配置删除。"""
from __future__ import annotations

from typing import TYPE_CHECKING

from .config import ConfigError, normalize_reasoning, read_yaml
from .onboarding import save_user_config

if TYPE_CHECKING:
    from .agent import AgentRuntime


def select_model(runtime: AgentRuntime, name: str, reasoning: str) -> None:
    """切换当前模型并保存启动选择；持久化失败时恢复当前运行时。"""
    level = normalize_reasoning(reasoning)
    previous_name, previous_graph = runtime.model_name, runtime.graph
    previous_overrides = dict(runtime._reasoning_override)
    raw = read_yaml(runtime.settings.config_path)
    if name not in (raw.get("models") or {}):
        raise ConfigError(f"模型 {name} 不在当前配置文件中，请重新打开 /model")
    raw["agent"] = {**(raw.get("agent") or {}), "default_model": name}
    raw["models"][name] = {**raw["models"][name], "reasoning": level}
    try:
        if name != previous_name or level != runtime.reasoning_level:
            runtime.switch_model(name, reasoning=level)
        save_user_config(runtime.settings.config_path, raw)
    except Exception:
        runtime.model_name, runtime.graph = previous_name, previous_graph
        runtime._reasoning_override = previous_overrides
        raise
    runtime.settings.agent.default_model = name
    runtime.settings.models[name].reasoning = level


def delete_models(runtime: AgentRuntime, names: list[str], *, provider: str | None = None) -> str:
    """删除指定配置并选择可用替代模型，返回删除后的当前模型。"""
    remaining = {name: mc for name, mc in runtime.settings.models.items() if name not in names}
    if not remaining:
        raise ConfigError("至少保留一个模型，请先添加替代模型后再删除。")
    current = runtime.model_name
    fallback = current if current in remaining else next((name for name, mc in remaining.items() if mc.available), None)
    if fallback is None:
        raise ConfigError("剩余模型的配置均不完整，请先添加可用的替代模型。")
    raw = read_yaml(runtime.settings.config_path)
    raw["models"] = {name: entry for name, entry in raw["models"].items() if name not in names}
    if provider is not None:
        raw["providers"] = {name: entry for name, entry in (raw.get("providers") or {}).items() if name != provider}
    default = (raw.get("agent") or {}).get("default_model")
    if default not in remaining:
        default = fallback
        raw["agent"] = {**(raw.get("agent") or {}), "default_model": default}

    old_models, old_providers = runtime.settings.models, runtime.settings.providers
    old_graph = runtime.graph
    providers = {name: pc for name, pc in old_providers.items() if name != provider}
    try:
        runtime.reload_models(providers, remaining)
        if fallback != current:
            runtime.switch_model(fallback)
        save_user_config(runtime.settings.config_path, raw)
    except Exception:
        runtime.reload_models(old_providers, old_models)
        runtime.model_name, runtime.graph = current, old_graph
        raise
    runtime.settings.agent.default_model = default
    for name in names:
        runtime._reasoning_override.pop(name, None)
    return fallback
