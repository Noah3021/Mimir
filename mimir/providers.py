"""接口协议：`mimir init` 向导用的选项。

mimir init 重新设计后，向导不再让用户先选供应商品牌、也不提供官方 Base URL 快捷方式——
Base URL 一律手动填写，用户只需要在 PROTOCOLS 里选一种接口协议：

  - OpenAI 兼容：Chat Completions，默认，绝大多数服务和中转站
  - OpenAI Responses：OpenAI Responses API（use_responses_api）
  - Anthropic 兼容：Anthropic Messages API（Claude 中转）

三者分别对应 llm.py 里 openai / openai（Responses 模式）/ anthropic 三个构造函数；key 字段供
其他判断逻辑使用（例如模型名含 deepseek/qwen/kimi/glm 时，是否展示 reasoning_content 开关，
只在 OpenAI 兼容协议下生效）。
"""
from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import httpx


@dataclass(frozen=True)
class Protocol:
    key: str                  # 内部标识：openai_compat | responses | anthropic
    label: str                # 菜单里显示的名字，不带括号说明
    provider: str             # 底层接口：对应 llm.py 的 openai | anthropic 构造函数
    extra: dict[str, Any] = field(default_factory=dict)  # 额外写入模型配置的字段


PROTOCOLS: list[Protocol] = [
    Protocol(key="openai_compat", label="OpenAI 兼容", provider="openai"),
    Protocol(key="responses", label="OpenAI Responses", provider="openai",
             extra={"use_responses_api": True, "reasoning_summary": "auto"}),
    Protocol(key="anthropic", label="Anthropic 兼容", provider="anthropic", extra={"max_tokens": 8192}),
]
PROTOCOL_MAP: dict[str, Protocol] = {proto.key: proto for proto in PROTOCOLS}


def get_protocol(key: str) -> Protocol:
    """按协议键名查找 Protocol，未知键名时抛出 ValueError。"""
    normalized = key.strip().lower()
    if normalized not in PROTOCOL_MAP:
        raise ValueError(f"不支持的接口协议：{key!r}（可选：{', '.join(PROTOCOL_MAP)}）")
    return PROTOCOL_MAP[normalized]


def protocol_label(key: str) -> str:
    """返回接口协议的中文展示名称；未知键名原样返回。"""
    proto = PROTOCOL_MAP.get(key.strip().lower())
    return proto.label if proto else key


def list_models(base_url: str, api_key: str, *, protocol: str = "openai_compat", timeout: float = 15.0) -> list[str]:
    """请求 {base_url}/models，返回模型 ID 列表（Step 3：获取模型列表 + 勾选）。

    OpenAI 兼容 / OpenAI Responses 协议：GET /models，Authorization: Bearer <key>，
    响应 {"data": [{"id": "..."}, ...]}（OpenAI 官方和绝大多数中转站一致）。
    Anthropic 兼容协议：GET /models，x-api-key: <key>，响应同样是 {"data": [{"id": "..."}, ...]}
    （Anthropic 官方 Models API 的格式）。

    请求失败、超时，或响应不是预期的 JSON 结构时抛出异常（httpx.HTTPError 或 ValueError），
    调用方应捕获后退回手动输入模型名。
    """
    url = base_url.rstrip("/") + "/models"
    headers = {"x-api-key": api_key} if protocol == "anthropic" else {"Authorization": f"Bearer {api_key}"}
    resp = httpx.get(url, headers=headers, timeout=timeout)
    resp.raise_for_status()
    body = resp.json()
    try:
        items = body["data"]
        return [str(item["id"]) for item in items]
    except (KeyError, TypeError) as e:
        raise ValueError(f"/models 响应格式不符合预期：{body!r}") from e


def _ascii_env_token(name: str, *, fallback: str) -> str:
    """生成仅含 ASCII 字母数字和下划线的环境变量片段，确保能被 ${VAR} 规则匹配。"""
    ascii_part = re.sub(r"[^A-Za-z0-9]+", "_", name.upper()).strip("_")
    has_non_ascii = any(ord(ch) >= 128 for ch in name)
    if has_non_ascii:
        digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:6].upper()
        return f"{ascii_part}_{digest}" if ascii_part else digest
    return ascii_part or fallback


def env_key(name: str) -> str:
    """模型名称 -> 保存 API Key 的环境变量名，例如 claude -> MIMIR_CLAUDE_API_KEY。"""
    safe = _ascii_env_token(name, fallback="MODEL")
    return f"MIMIR_{safe}_API_KEY"


def provider_env_key(name: str, existing: Iterable[str] = ()) -> str:
    """提供商名称 -> 唯一的 ASCII API Key 环境变量名。

    纯英文提供商生成可读名称（如 OpenAI -> MIMIR_PROVIDER_OPENAI_API_KEY）；
    含中文或非 ASCII 字符时附带稳定 6 位哈希，避免无法被 ${VAR} 插值或撞名。
    """
    taken = set(existing)
    safe = _ascii_env_token(name.strip(), fallback="PROVIDER")
    candidate = f"MIMIR_PROVIDER_{safe}_API_KEY"
    n = 2
    while candidate in taken:
        candidate = f"MIMIR_PROVIDER_{safe}_{n}_API_KEY"
        n += 1
    return candidate
