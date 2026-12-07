"""危险操作的人工确认策略。"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from types import MappingProxyType


class ApprovalPolicy:
    """决定某个工具调用是否需要用户确认。

    注意：同一轮对话内（中断 -> 恢复之间）策略不能变化，否则 LangGraph 重放节点时
    interrupt 的顺序会错位。因此“本次运行总是允许”由 CLI 在一轮结束后再调用 allow()。
    """

    def __init__(
        self,
        required: Iterable[str],
        enabled: bool = True,
        *,
        arg_rules: Mapping[str, Callable[[dict], bool]] | None = None,
    ):
        self.required = set(required)
        self.enabled = enabled
        self.session_allowed: set[str] = set()
        self.arg_rules = MappingProxyType(dict(arg_rules or {}))

    def requires(self, tool_name: str) -> bool:
        """工具是否声明为始终需要确认，不受开关、会话允许或参数规则影响。"""
        return tool_name in self.required

    def needs(self, tool_name: str, args: dict) -> bool:
        """判断本次调用；参数规则只依赖调用参数和构建时确定的配置。"""
        if not self.enabled or tool_name in self.session_allowed:
            return False
        if self.requires(tool_name):
            return True
        rule = self.arg_rules.get(tool_name)
        if rule is None:
            return False
        try:
            return bool(rule(args))
        except Exception:
            return True

    def allow(self, tool_name: str) -> None:
        self.session_allowed.add(tool_name)
