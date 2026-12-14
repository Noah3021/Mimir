"""根据模型配置创建 LangChain 聊天模型，并统一三类接口的推理（思考）参数。

provider：
- openai    : ChatOpenAI。use_responses_api=true 时传 reasoning={effort, summary}，否则传 reasoning_effort。
              mc.reasoning_content=true 时额外回传 reasoning_content 思考过程（百炼/硅基流动等中转的
              DeepSeek、Qwen、Kimi、GLM 等常见），与 provider 无关，默认关闭
- deepseek  : ChatDeepSeek（OpenAI 兼容接口，能解析 reasoning_content）。推理只区分开/关，由 thinking_param 控制。
              沿用旧版行为，始终回传 reasoning_content（历史上这是唯一支持回传的 provider）
- anthropic : ChatAnthropic。thinking={type: enabled, budget_tokens}，按推理强度映射思考预算
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage

from .config import ConfigError, ModelConfig, normalize_reasoning

logger = logging.getLogger(__name__)

ANTHROPIC_THINKING_BUDGETS = {"low": 2048, "medium": 8192, "high": 16384, "xhigh": 32000}
DEFAULT_MAX_OUTPUT = 8192


def create_llm(mc: ModelConfig, *, streaming: bool = True, reasoning: str | None = None) -> BaseChatModel:
    if not mc.available:
        raise ConfigError(
            f"模型 '{mc.name}' 配置不完整，缺少：{', '.join(mc.missing_fields())}"
            "（运行 mimir doctor 查看，或运行 mimir init 重新添加）"
        )
    level = normalize_reasoning(reasoning) if reasoning else mc.reasoning
    builders: dict[str, Callable[[ModelConfig, str, bool], BaseChatModel]] = {
        "openai": _build_openai,
        "deepseek": _build_deepseek,
        "anthropic": _build_anthropic,
    }
    try:
        return builders[mc.provider](mc, level, streaming)
    except ImportError as e:
        raise ConfigError(
            f"模型 '{mc.name}' 缺少依赖 {e.name or e}，请重新安装 Mimir（pipx reinstall mimir-agent）"
        ) from e


# ---------------- reasoning_content 回传（跨 provider 复用） ----------------
if TYPE_CHECKING:
    from langchain_openai import ChatOpenAI as _PassbackBase
else:
    _PassbackBase = object


class _ReasoningContentPassback(_PassbackBase):
    """在本轮工具调用循环中，把 assistant 消息的 reasoning_content 回传给接口。

    思考模式下调用工具时，同一轮内后续请求需要带上之前的 reasoning_content；之前轮次的不回传
    （旧版接口带上会报错，新版会忽略）。混入 ChatOpenAI / ChatDeepSeek 均可使用，只依赖父类的
    _get_request_payload / _convert_input。
    """

    def _get_request_payload(self, input_: Any, *, stop: list[str] | None = None, **kwargs: Any) -> dict[str, Any]:
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        try:
            src = self._convert_input(input_).to_messages()
            dst = payload.get("messages") or []
            if len(src) == len(dst):
                last_human = max((i for i, m in enumerate(src) if isinstance(m, HumanMessage)), default=-1)
                for m, d in zip(src[last_human + 1:], dst[last_human + 1:], strict=True):
                    if isinstance(m, AIMessage) and isinstance(d, dict) and d.get("role") == "assistant":
                        rc = m.additional_kwargs.get("reasoning_content")
                        if rc:
                            d.setdefault("reasoning_content", rc)
        except Exception:  # 回传失败不影响请求本身
            logger.debug("回传 reasoning_content 失败", exc_info=True)
        return payload


@lru_cache(maxsize=1)
def _openai_reasoning_class():
    from langchain_openai import ChatOpenAI

    class ChatOpenAIWithReasoning(_ReasoningContentPassback, ChatOpenAI):
        """OpenAI 兼容接口下回传 reasoning_content；由 mc.reasoning_content 开关控制是否使用。"""

    return ChatOpenAIWithReasoning


# ---------------- OpenAI（GPT） ----------------
def _build_openai(mc: ModelConfig, level: str, streaming: bool) -> BaseChatModel:
    from langchain_openai import ChatOpenAI

    extra = dict(mc.extra)
    summary = extra.pop("reasoning_summary", "auto")
    kw: dict[str, Any] = dict(
        model=mc.model, api_key=mc.api_key, base_url=mc.base_url, timeout=mc.timeout,
        max_retries=mc.max_retries, streaming=streaming, stream_usage=True,
    )
    if level != "off":
        if extra.get("use_responses_api"):
            kw["reasoning"] = {"effort": level, "summary": summary}
        else:
            kw["reasoning_effort"] = level
    elif mc.temperature is not None:  # 推理模型不支持自定义 temperature
        kw["temperature"] = mc.temperature
    if mc.max_tokens:
        kw["max_tokens"] = mc.max_tokens
    kw.update(extra)
    cls = _openai_reasoning_class() if mc.reasoning_content else ChatOpenAI
    return cls(**kw)


# ---------------- DeepSeek ----------------
@lru_cache(maxsize=1)
def _deepseek_class():
    from langchain_deepseek import ChatDeepSeek

    class ChatDeepSeekWithReasoning(_ReasoningContentPassback, ChatDeepSeek):
        """沿用旧版行为：provider=deepseek 始终回传 reasoning_content（见 _ReasoningContentPassback）。"""

    return ChatDeepSeekWithReasoning


def _build_deepseek(mc: ModelConfig, level: str, streaming: bool) -> BaseChatModel:
    cls = _deepseek_class()
    extra = dict(mc.extra)
    param = extra.pop("thinking_param", "enable_thinking")
    body = dict(extra.pop("extra_body", None) or {})
    on = level != "off"
    if param == "thinking":  # DeepSeek 官方接口：thinking={"type": "enabled"}
        body["thinking"] = {"type": "enabled" if on else "disabled"}
    elif param:  # 阿里云百炼等：enable_thinking=true
        body[param] = on
    kw: dict[str, Any] = dict(
        model=mc.model, api_key=mc.api_key, timeout=mc.timeout, max_retries=mc.max_retries,
        streaming=streaming, stream_usage=True,
    )
    if mc.base_url:
        kw["api_base"] = mc.base_url
    if body:
        kw["extra_body"] = body
    if mc.temperature is not None and not on:
        kw["temperature"] = mc.temperature
    if mc.max_tokens:
        kw["max_tokens"] = mc.max_tokens
    kw.update(extra)
    return cls(**kw)


# ---------------- Anthropic（Claude） ----------------
def _build_anthropic(mc: ModelConfig, level: str, streaming: bool) -> BaseChatModel:
    from langchain_anthropic import ChatAnthropic

    extra = dict(mc.extra)
    budgets = {**ANTHROPIC_THINKING_BUDGETS, **(extra.pop("thinking_budgets", None) or {})}
    max_output = mc.max_tokens or DEFAULT_MAX_OUTPUT
    kw: dict[str, Any] = dict(
        model=mc.model, api_key=mc.api_key, timeout=mc.timeout, max_retries=mc.max_retries,
        streaming=streaming, stream_usage=True,
    )
    if mc.base_url:
        kw["base_url"] = mc.base_url
    if level != "off":
        budget = int(budgets[level])
        kw["thinking"] = {"type": "enabled", "budget_tokens": budget}
        kw["max_tokens"] = max_output + budget  # max_tokens 必须大于思考预算
    else:
        kw["max_tokens"] = max_output
        if mc.temperature is not None:  # 开启思考时不允许设置 temperature
            kw["temperature"] = mc.temperature
    kw.update(extra)
    return ChatAnthropic(**kw)
