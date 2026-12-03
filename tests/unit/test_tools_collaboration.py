"""任务清单工具：参数结构、校验、完整替换与工具注册。"""
from __future__ import annotations

import dataclasses

import pytest
from pydantic import ValidationError
from langchain_core.utils.function_calling import convert_to_openai_tool

from mimir.tools import build_tools
from mimir.tools._common import ToolResult
from mimir.tools.collaboration import AskUserArgs, build_collaboration_tools, question_answer


@pytest.fixture
def todo_write():
    return next(t for t in build_collaboration_tools() if t.name == "todo_write")


def test_todo_schema_and_metadata(todo_write):
    schema = convert_to_openai_tool(todo_write)["function"]
    assert schema["name"] == "todo_write"
    parameters = schema["parameters"]
    assert parameters["required"] == ["todos"]
    assert parameters["properties"]["todos"]["maxItems"] == 30
    item = parameters["properties"]["todos"]["items"]
    assert item["required"] == ["content", "status"]
    assert item["properties"]["status"]["enum"] == ["pending", "in_progress", "completed"]
    assert todo_write.metadata["read_only"] is True
    assert todo_write.metadata["approval_default"] is False


def test_todo_result_contains_full_snapshot_and_only_count_text(todo_write):
    todos = [
        {"content": "读取代码", "status": "completed"},
        {"content": "实现修改", "status": "in_progress"},
        {"content": "  运行验证  ", "status": "pending"},
    ]
    result = todo_write.invoke({"todos": todos})
    assert isinstance(result, ToolResult) and not result.is_error
    assert result.text == "清单已更新（1/3 完成）"
    assert result.state_update == {"todos": todos}
    todos[0]["content"] = "其他任务"
    assert result.state_update["todos"][0]["content"] == "读取代码"


@pytest.mark.parametrize("todos, expected", [
    ([], "清单已清空"),
    ([{"content": f"任务 {i}", "status": "pending"} for i in range(30)], "清单已更新（0/30 完成）"),
])
def test_todo_empty_and_maximum_list(todo_write, todos, expected):
    result = todo_write.invoke({"todos": todos})
    assert not result.is_error and result.text == expected
    assert result.state_update == {"todos": todos}


@pytest.mark.parametrize("arguments, expected", [
    ({"todos": [{"content": "任务", "status": "pending"}] * 31}, "30"),
    ({"todos": [{"content": "任务", "status": "in_progress"}] * 2}, "最多 1 项"),
    ({"todos": [{"content": "", "status": "pending"}]}, "content"),
    ({"todos": [{"content": "  \n\t ", "status": "pending"}]}, "任务描述不能为空"),
    ({"todos": [{"content": "任务", "status": "done"}]}, "status"),
    ({"todos": [{"status": "pending"}]}, "content"),
    ({"todos": [{"content": "任务"}]}, "status"),
    ({"todos": "任务"}, "todos"),
    ({}, "todos"),
])
def test_todo_invalid_arguments_return_error(todo_write, arguments, expected):
    result = todo_write.invoke(arguments)
    assert isinstance(result, ToolResult) and result.is_error
    assert result.text.startswith("错误：") and expected in result.text
    assert "请修正" in result.text
    assert result.state_update is None


def test_todo_registration_and_disabled(tools_config):
    cfg = dataclasses.replace(tools_config, shell_enabled=False)
    names = {t.name for t in build_tools(cfg)}
    assert {"todo_write", "ask_user"} <= names
    disabled = {t.name for t in build_tools(dataclasses.replace(cfg, disabled=["todo_write", "ask_user"]))}
    assert disabled == names - {"todo_write", "ask_user"}


def test_ask_user_schema_and_answer_order():
    ask_user = next(t for t in build_collaboration_tools() if t.name == "ask_user")
    schema = convert_to_openai_tool(ask_user)["function"]["parameters"]
    assert schema["required"] == ["question", "options"]
    assert schema["properties"]["options"]["minItems"] == 2
    assert schema["properties"]["options"]["maxItems"] == 4
    assert schema["properties"]["multi_select"]["default"] is False
    assert ask_user.metadata["read_only"] is True

    args = AskUserArgs.model_validate({
        "question": "选择方案",
        "options": [
            {"label": "A", "description": "第一项"},
            {"label": "B", "description": "第二项"},
            {"label": "C", "description": "第三项"},
        ],
        "multi_select": True,
    })
    assert question_answer(args, {"selected": ["C", "A"], "text": "补充"}) == {
        "selected": ["A", "C"], "text": "补充",
    }


@pytest.mark.parametrize("payload", [
    {"question": " ", "options": [{"label": "A", "description": "a"},
                                      {"label": "B", "description": "b"}]},
    {"question": "选择", "options": [{"label": "A", "description": "a"}]},
    {"question": "选择", "options": [{"label": "A", "description": "a"},
                                      {"label": "A", "description": "b"}]},
])
def test_ask_user_rejects_invalid_question(payload):
    with pytest.raises(ValidationError):
        AskUserArgs.model_validate(payload)
