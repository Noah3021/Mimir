"""危险操作的人工确认策略与规则式权限桥接。"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from contextvars import ContextVar
from types import MappingProxyType
from typing import Any

from .permissions import EDIT_TOOLS, PermissionEngine, PermissionMode, PermissionResult, suggest_project_rule

unsandboxed_approved: ContextVar[bool] = ContextVar("mimir_unsandboxed_approved", default=False)


def requests_unsandboxed(tool_name: str, args: Mapping[str, Any] | None) -> bool:
    return tool_name == "run_shell" and (args or {}).get("unsandboxed") is True


class ApprovalPolicy:
    """决定某个工具调用是放行（allow）、确认（ask）还是直接拒绝（deny）。

    注意：同一轮对话内（中断 -> 恢复之间）策略不能变化，否则 LangGraph 重放节点时
    interrupt 的顺序会错位。因此“本次运行总是允许”以及项目规则重载均由 CLI / TurnRunner
    在一轮结束后再应用。
    """

    def __init__(
        self,
        required: Iterable[str],
        enabled: bool = True,
        *,
        arg_rules: Mapping[str, Callable[[dict], bool]] | None = None,
        engine: PermissionEngine | None = None,
    ):
        self.required = set(required)
        self.enabled = enabled
        self.session_allowed: set[str] = set()
        self.arg_rules = MappingProxyType(dict(arg_rules or {}))
        self.engine: PermissionEngine | None = engine

    def requires(self, tool_name: str) -> bool:
        """工具是否声明为始终需要确认，不受开关、会话允许或参数规则影响。"""
        return tool_name in self.required

    def set_engine(self, engine: PermissionEngine | None) -> None:
        """替换底层规则引擎快照（仅可在空闲或单轮结束后调用）。"""
        self.engine = engine

    def _default_needs(self, tool_name: str, args: dict[str, Any]) -> bool:
        """未命中显式权限规则时的默认回退判定（兼容 tools.require_approval 与 arg_rules）。"""
        if self.requires(tool_name):
            return True
        rule = self.arg_rules.get(tool_name)
        if rule is None:
            return False
        try:
            return bool(rule(args))
        except Exception:
            return True

    def _matched_session_key(self, tool_name: str, approval_key: str | None) -> str | None:
        if tool_name in self.session_allowed:
            return tool_name
        if approval_key and approval_key in self.session_allowed:
            return approval_key
        return None

    def evaluate(
        self,
        tool_name: str,
        args: Mapping[str, Any] | None = None,
        *,
        mode: PermissionMode | None = None,
        approval_key: str | None = None,
    ) -> PermissionResult:
        """返回三态权限评估结果（allow / ask / deny）及命中规则与来源详情。"""
        call_args = dict(args or {})
        if requests_unsandboxed(tool_name, call_args):
            if self.engine is not None:
                denied = self.engine.check_shell_deny(str(call_args.get("command") or ""))
                if denied is not None:
                    return denied
            return PermissionResult("ask", reason="沙箱外执行需要用户单次授权")

        effective_mode: PermissionMode
        if not self.enabled:
            effective_mode = "auto"
        elif mode is not None:
            effective_mode = mode
        else:
            effective_mode = "default"

        session_key = self._matched_session_key(tool_name, approval_key)

        if self.engine is None:
            if effective_mode == "auto":
                return PermissionResult("allow", rule="mode:auto", source="mode", reason="当前处于免审批模式（auto）")
            if session_key is not None:
                return PermissionResult(
                    "allow", rule=f"session:{session_key}", source="mode", reason="本次会话已始终允许该工具"
                )
            if effective_mode == "accept-edits" and tool_name in EDIT_TOOLS:
                return PermissionResult(
                    "allow",
                    rule="mode:accept-edits",
                    source="mode",
                    reason="当前处于自动编辑模式（accept-edits）",
                )
            if self._default_needs(tool_name, call_args):
                return PermissionResult("ask", source="fallback", reason="按默认审批策略确认")
            return PermissionResult("allow", source="fallback")

        # auto 或会话已允许时不触发 arg_rules；但依然必须先经过 engine 的 deny（及显式 ask）校验
        skip_default_rules = effective_mode == "auto" or session_key is not None
        default_needs = False if skip_default_rules else self._default_needs(tool_name, call_args)
        result = self.engine.evaluate(
            tool_name,
            call_args,
            mode=effective_mode,
            approval_key=approval_key,
            default_needs_approval=default_needs,
        )
        if result.decision == "deny":
            return result
        if result.decision == "ask" and session_key is not None and result.source == "fallback":
            return PermissionResult(
                "allow",
                rule=f"session:{session_key}",
                source="mode",
                reason="本次会话已始终允许该工具",
            )
        return result

    def needs(
        self,
        tool_name: str,
        args: dict,
        *,
        mode: PermissionMode | None = None,
        approval_key: str | None = None,
    ) -> bool:
        """判断本次调用是否需要弹窗确认；deny 返回 False（直接拒绝而非弹窗）。"""
        return self.evaluate(tool_name, args, mode=mode, approval_key=approval_key).decision == "ask"

    def suggest_rule(
        self,
        tool_name: str,
        args: Mapping[str, Any] | None = None,
        *,
        approval_key: str | None = None,
    ) -> str | None:
        """为审批弹窗的“本项目始终允许”选项生成建议规则。"""
        if self.engine is None or requests_unsandboxed(tool_name, args):
            return None
        return suggest_project_rule(
            tool_name,
            args,
            workspace=self.engine.workspace,
            approval_key=approval_key,
            shell_kind=self.engine.shell_kind,
        )

    def allow(self, tool_name: str) -> None:
        self.session_allowed.add(tool_name)
