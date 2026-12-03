"""协作工具：任务清单的参数校验与状态更新。"""
from __future__ import annotations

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
    return [todo_write]
