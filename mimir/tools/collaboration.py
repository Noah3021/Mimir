"""协作工具：任务清单与用户问题。"""
from __future__ import annotations

import json
from typing import Any, Literal

from langchain_core.tools import BaseTool, tool
from pydantic import BaseModel, Field, ValidationError, field_validator

from ._common import ToolResult, fail, set_meta


class TodoItem(BaseModel):
    """任务清单中的一项。"""

    content: str = Field(min_length=1, description="非空任务描述")
    status: Literal["pending", "in_progress", "completed"] = Field(
        description="任务状态：pending 待做、in_progress 进行中、completed 已完成",
    )

    @field_validator("content")
    @classmethod
    def content_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("任务描述不能为空")
        return value


class TodoWriteArgs(BaseModel):
    """以完整列表替换当前任务清单。"""

    todos: list[TodoItem] = Field(max_length=30, description="完整任务列表，最多 30 项；空列表清空清单")

    @field_validator("todos")
    @classmethod
    def at_most_one_in_progress(cls, value: list[TodoItem]) -> list[TodoItem]:
        if sum(item.status == "in_progress" for item in value) > 1:
            raise ValueError("同一时刻最多 1 项 in_progress，请调整任务状态")
        return value


class AskUserOption(BaseModel):
    """一个供用户选择的答案。"""

    label: str = Field(min_length=1, description="选项标签")
    description: str = Field(min_length=1, description="选项说明")

    @field_validator("label", "description")
    @classmethod
    def value_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("内容不能为空")
        return value


class AskUserArgs(BaseModel):
    """向用户提出一个需要决策的问题。"""

    question: str = Field(min_length=1, description="需要用户决定的问题")
    options: list[AskUserOption] = Field(min_length=2, max_length=4, description="2—4 个可选方案")
    multi_select: bool = Field(default=False, description="是否允许选择多个方案")

    @field_validator("question")
    @classmethod
    def question_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("问题不能为空")
        return value

    @field_validator("options")
    @classmethod
    def unique_labels(cls, value: list[AskUserOption]) -> list[AskUserOption]:
        labels = [option.label for option in value]
        if len(set(labels)) != len(labels):
            raise ValueError("选项标签不能重复")
        return value


def question_answer(args: AskUserArgs, answer: Any) -> dict[str, Any]:
    """校验回调答案，并按工具原选项顺序返回公共回答结构。"""
    if not isinstance(answer, dict):
        raise ValueError("回答必须包含 selected 和 text")
    selected = answer.get("selected", [])
    text = answer.get("text", "")
    if not isinstance(selected, list) or any(not isinstance(item, str) for item in selected):
        raise ValueError("selected 必须是选项标签列表")
    if not isinstance(text, str):
        raise ValueError("text 必须是字符串")

    option_labels = [option.label for option in args.options]
    unknown = set(selected) - set(option_labels)
    if unknown:
        raise ValueError("selected 包含不存在的选项")
    ordered = [label for label in option_labels if label in set(selected)]
    if not args.multi_select and len(ordered) > 1:
        raise ValueError("单选问题只能选择一个选项")
    if not ordered and not text.strip():
        raise ValueError("至少选择一个选项或填写其他内容")
    return {"selected": ordered, "text": text}


def question_answer_json(answer: dict[str, Any]) -> str:
    return json.dumps(answer, ensure_ascii=False)


def build_collaboration_tools() -> list[BaseTool]:
    # JSON schema 声明参数结构，函数内统一校验并返回 ToolResult 错误。
    @tool(args_schema=TodoWriteArgs.model_json_schema())
    def todo_write(**arguments: Any) -> ToolResult:
        """更新多步任务的清单。三步及以上或用户一次提出多项要求时使用，发生实际进展时更新；单步任务无需使用。每次提交完整列表，整体替换旧清单；最多一项进行中，空列表清空。"""  # noqa: E501
        try:
            args = TodoWriteArgs.model_validate(arguments)
        except ValidationError as exc:
            error = exc.errors()[0]
            location = ".".join(str(part) for part in error["loc"])
            return fail(f"参数不合法（{location}）：{error['msg']}。请修正后重新提交完整清单。")

        items = [item.model_dump() for item in args.todos]
        completed = sum(item.status == "completed" for item in args.todos)
        text = f"清单已更新（{completed}/{len(items)} 完成）" if items else "清单已清空"
        return ToolResult(text, state_update={"todos": items})

    set_meta(todo_write, read_only=True)

    @tool(args_schema=AskUserArgs.model_json_schema())
    def ask_user(**arguments: Any) -> ToolResult:
        """仅在确实需要用户决定、且无法从代码和上下文推断时提问。调用后由界面等待用户选择；选项外始终另有“其他（自己输入）”。"""
        return fail("ask_user 只能由对话运行时处理")

    set_meta(ask_user, read_only=True)
    return [todo_write, ask_user]
