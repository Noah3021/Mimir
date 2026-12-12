"""计划模式（/plan）：四态运行模式、保缓存模式提醒、submit_plan 工具与计划审批辅助。"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

from langchain_core.messages import BaseMessage, HumanMessage
from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field, field_validator
from rich.markdown import Markdown
from rich.markup import escape
from rich.panel import Panel
from rich.text import Text

from .tools._common import set_meta

ExecutionMode = Literal["default", "accept-edits", "plan", "auto"]
ModeReminderKind = Literal["enter_plan", "exit_plan"]
PlanAction = Literal["approve", "approve_edits", "revise", "exit"]

MODE_CYCLE: tuple[ExecutionMode, ...] = ("default", "accept-edits", "plan", "auto")
PLAN_EDIT_TOOLS: frozenset[str] = frozenset({"write_file", "edit_file", "multi_edit"})
PLAN_ALLOWED_TOOLS: frozenset[str] = frozenset({"submit_plan", "ask_user", "todo_write"})
MODE_REMINDER_KEY = "mimir_mode_reminder"

PLAN_BLOCKED_MESSAGE = (
    "错误：当前处于计划模式（只读），禁止执行修改或命令工具。"
    "请先完成代码调研并调用 submit_plan 提交方案，待用户批准后再执行。"
)

PLAN_CHOICES: tuple[tuple[str, PlanAction], ...] = (
    ("批准并开始执行（标准审批）", "approve"),
    ("批准并本轮免批文件编辑", "approve_edits"),
    ("暂不执行（退出计划模式）", "exit"),
)

_MODE_LABELS: dict[ExecutionMode, str] = {
    "default": "默认（需审批）",
    "accept-edits": "自动编辑",
    "plan": "计划（只读）",
    "auto": "免审批",
}


def normalize_mode(mode: str) -> ExecutionMode:
    if mode in MODE_CYCLE:
        return mode  # type: ignore[return-value]
    raise ValueError(f"未知运行模式：{mode!r}（可选：default / accept-edits / plan / auto）")


def next_mode(mode: ExecutionMode) -> ExecutionMode:
    """Shift+Tab 四态循环：默认（需审批） → 自动编辑 → 计划（只读） → 免审批 → 默认。"""
    idx = MODE_CYCLE.index(normalize_mode(mode))
    return MODE_CYCLE[(idx + 1) % len(MODE_CYCLE)]


def mode_label(mode: ExecutionMode) -> str:
    return _MODE_LABELS[normalize_mode(mode)]


def is_plan_task_arg(arg: str) -> bool:
    """判断 /plan 后面的参数是否为任务描述（而非 on/off 开关）。"""
    return arg.strip().lower() not in ("", "on", "off", "开", "关")


def plan_mode_reminder_for_turn(current_mode: ExecutionMode, previous_mode: str | None) -> ModeReminderKind | None:
    """决定本轮用户消息需要固化的模式切换提醒标记，保持前序历史缓存不变。"""
    if current_mode == "plan":
        return "enter_plan"
    if previous_mode == "plan":
        return "exit_plan"
    return None


def with_mode_reminder(message: BaseMessage, kind: ModeReminderKind) -> BaseMessage:
    """在消息副本上记录模式提醒标记，保留消息 ID 与其他元数据。"""
    return message.model_copy(
        update={"additional_kwargs": {**message.additional_kwargs, MODE_REMINDER_KEY: kind}},
    )


def mode_reminder_of(message: BaseMessage) -> ModeReminderKind | None:
    if not isinstance(message, HumanMessage):
        return None
    val = (message.additional_kwargs or {}).get(MODE_REMINDER_KEY)
    if val in ("enter_plan", "exit_plan"):
        return val  # type: ignore[return-value]
    return None


def render_mode_reminder(kind: ModeReminderKind) -> str:
    if kind == "enter_plan":
        text = (
            "当前处于计划模式（只读），禁止修改文件、运行命令或执行有副作用的工具（包括可写子智能体）。"
            "请先使用只读工具或只读子智能体（如 explore、plan）查清代码现状，"
            "再调用 submit_plan 提交结构化实施方案（包含改动目标、涉及文件、关键步骤、潜在风险与验证方法）。"
        )
    else:
        text = "已退出计划模式，现可调用编辑与命令工具执行改动。"
    return f"<system-reminder>\n{text}\n</system-reminder>"


def _prepend_reminder(text: str, content: Any) -> Any:
    if isinstance(content, str):
        return f"{text}\n\n{content}"
    return [{"type": "text", "text": text}, *(content or [])]


def inject_mode_reminders(history: Sequence[BaseMessage]) -> list[BaseMessage]:
    """返回发送用副本：把用户消息上记录的模式提醒渲染为 <system-reminder> 并移除内部字段。"""
    out: list[BaseMessage] = []
    for message in history:
        kind = mode_reminder_of(message)
        if kind is not None:
            kwargs = {k: v for k, v in message.additional_kwargs.items() if k != MODE_REMINDER_KEY}
            message = message.model_copy(
                update={
                    "content": _prepend_reminder(render_mode_reminder(kind), message.content),
                    "additional_kwargs": kwargs,
                },
            )
        out.append(message)
    return out


class SubmitPlanArgs(BaseModel):
    """在计划模式下提交完整的结构化实施方案供用户审批。"""

    title: str = Field(min_length=1, description="方案简短标题（一句话概括要做什么）")
    plan: str = Field(
        min_length=1,
        description="完整的 Markdown 实施计划（背景与现状、改动文件清单、分步实施细节、风险与测试验证步骤）",
    )

    @field_validator("title", "plan")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("内容不能为空")
        return value


def normalize_plan_decision(decision: Any) -> tuple[PlanAction, str]:
    """规范化 submit_plan 中断恢复值，返回 (action, feedback)。"""
    if isinstance(decision, dict):
        action = str(decision.get("action") or "").strip().lower()
        feedback = str(decision.get("feedback") or "").strip()
        if action in ("approve", "approve_edits", "revise", "exit"):
            return action, feedback  # type: ignore[return-value]
        if feedback:
            return "revise", feedback
        if decision.get("approved"):
            return "approve", ""
        return "exit", ""
    if isinstance(decision, str):
        text = decision.strip()
        low = text.lower()
        if low in ("approve", "approve_edits", "exit"):
            return low, ""  # type: ignore[return-value]
        if text:
            return "revise", text
    return "exit", ""


def plan_panel(value: dict[str, Any]) -> Panel:
    """用青蓝色边框完整渲染 Markdown 实施计划。"""
    title = str(value.get("title") or "实施方案").strip()
    plan_md = str(value.get("plan") or "").strip() or "（空方案）"
    return Panel(
        Markdown(plan_md),
        title=f"[bold #00afff]实施计划：{escape(title)}[/]",
        border_style="#00afff",
    )


def plan_result_text(decision: dict[str, Any] | None, *, interrupted: bool = False) -> Text:
    """计划审批回执，打印在计划面板下方。"""
    if interrupted or decision is None:
        return Text("  └ 已取消提交（保持计划模式）", style="yellow")
    action, feedback = normalize_plan_decision(decision)
    if action == "approve":
        return Text("  └ 已批准计划，退出计划模式并开始执行", style="green")
    if action == "approve_edits":
        return Text("  └ 已批准计划（本轮免批文件编辑），退出计划模式并开始执行", style="green")
    if action == "exit":
        return Text("  └ 暂不执行，已退出计划模式", style="dim")
    detail = f"：{feedback}" if feedback else ""
    return Text(f"  └ 已提出修改意见{detail}（保持计划模式）", style="cyan")


def build_plan_tools() -> list[BaseTool]:
    """构建始终注册的 submit_plan 工具；进出计划模式不增删工具列表以保持缓存稳定。"""

    @tool(args_schema=SubmitPlanArgs)
    def submit_plan(title: str, plan: str) -> str:
        """在计划模式（/plan）下完成调研后提交完整 Markdown 实施方案供用户审批；非计划模式下仅记录方案摘要。"""
        return "已记录方案摘要"

    set_meta(submit_plan, read_only=True)
    return [submit_plan]
