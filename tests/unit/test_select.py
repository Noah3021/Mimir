"""方向键选择组件：注入 choice_fn / multi_choice_fn 的单元测试，以及真实按键驱动的集成测试。"""
from __future__ import annotations

import pytest
from prompt_toolkit.data_structures import Size
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput

from mimir.select import Cancelled, Option, arrow_multiselect, arrow_select


class _Output(DummyOutput):
    def get_size(self) -> Size:
        return Size(rows=30, columns=80)


# ---------------- 注入 choice_fn / multi_choice_fn（非 tty / 测试退路） ----------------
def test_arrow_select_choice_fn_injection():
    assert arrow_select("选一个", ["a", "b", "c"], choice_fn=lambda title, labels: 1) == 1


def test_arrow_select_choice_fn_out_of_range_raises():
    with pytest.raises(ValueError, match="超出范围"):
        arrow_select("选一个", ["a", "b"], choice_fn=lambda title, labels: 9)


def test_arrow_multiselect_choice_fn_injection():
    idxs = arrow_multiselect("选几个", ["a", "b", "c"], multi_choice_fn=lambda title, labels: [2, 0])
    assert idxs == [0, 2]  # 按原顺序排好，不管注入时的顺序


def test_arrow_multiselect_choice_fn_out_of_range_raises():
    with pytest.raises(ValueError, match="超出范围"):
        arrow_multiselect("选几个", ["a", "b"], multi_choice_fn=lambda title, labels: [5])


def test_arrow_select_accepts_option_objects():
    opts = [Option("GPT", value="gpt"), Option("Claude", value="claude")]
    assert arrow_select("选一个", opts, choice_fn=lambda title, labels: labels.index("Claude")) == 1


def test_empty_options_rejected():
    with pytest.raises(ValueError):
        arrow_select("选一个", [], choice_fn=lambda title, labels: 0)


# ---------------- 真实按键驱动（短生命周期 Application） ----------------
def test_arrow_select_real_keys_move_and_confirm():
    with create_pipe_input() as pipe:
        pipe.send_text("\x1b[B\x1b[B\r")  # 下 下 回车：从第 0 项移到第 2 项
        idx = arrow_select("选一个", ["a", "b", "c"], app_input=pipe, app_output=_Output())
    assert idx == 2


def test_arrow_select_real_keys_wrap_around():
    with create_pipe_input() as pipe:
        pipe.send_text("\x1b[A\r")  # 上：从第 0 项绕到最后一项
        idx = arrow_select("选一个", ["a", "b", "c"], app_input=pipe, app_output=_Output())
    assert idx == 2


def test_arrow_select_default_start_index():
    with create_pipe_input() as pipe:
        pipe.send_text("\r")  # 不移动，直接确认
        idx = arrow_select("选一个", ["a", "b", "c"], default=1, app_input=pipe, app_output=_Output())
    assert idx == 1


def test_arrow_multiselect_real_keys_space_toggles():
    with create_pipe_input() as pipe:
        pipe.send_text(" \x1b[B \r")  # 空格勾第 0 项，下移，空格勾第 1 项，回车确认
        idxs = arrow_multiselect("选几个", ["a", "b", "c"], app_input=pipe, app_output=_Output())
    assert idxs == [0, 1]


def test_arrow_multiselect_space_untoggles():
    with create_pipe_input() as pipe:
        pipe.send_text("  \r")  # 空格勾选第 0 项，再按一次空格取消
        idxs = arrow_multiselect("选几个", ["a", "b", "c"], app_input=pipe, app_output=_Output())
    assert idxs == []


def test_arrow_multiselect_preselected():
    with create_pipe_input() as pipe:
        pipe.send_text("\r")  # 不动，直接确认
        idxs = arrow_multiselect("选几个", ["a", "b", "c"], preselected=[0, 2],
                                 app_input=pipe, app_output=_Output())
    assert idxs == [0, 2]


def test_escape_cancels_select():
    with create_pipe_input() as pipe:
        pipe.send_text("\x1b")  # Esc
        with pytest.raises(Cancelled):
            arrow_select("选一个", ["a", "b"], app_input=pipe, app_output=_Output())


def test_ctrl_c_cancels_multiselect():
    with create_pipe_input() as pipe:
        pipe.send_text("\x03")  # Ctrl+C
        with pytest.raises(Cancelled):
            arrow_multiselect("选几个", ["a", "b"], app_input=pipe, app_output=_Output())


# ==================== model_picker（Step 3：模型勾选 + 推理强度 + reasoning_content + 测试） ====================
from mimir.select import ModelRow, model_picker  # noqa: E402


def test_model_picker_picker_fn_injection():
    rows = [ModelRow(model_id="gpt-5", checked=True, reasoning="high")]
    result = model_picker("标题", ["gpt-5", "claude"], test_fn=lambda *a: None,
                           picker_fn=lambda title, ids: rows)
    assert result is rows


def test_model_picker_rejects_empty_model_list():
    with pytest.raises(ValueError):
        model_picker("标题", [], test_fn=lambda *a: None, picker_fn=lambda t, i: [])


def test_model_picker_space_checks_and_tab_confirms():
    """空格勾选第一个模型，Tab 直接确认（不展开测试），返回该模型，reasoning 默认 off。"""
    with create_pipe_input() as pipe:
        pipe.send_text(" \t")  # 空格勾选 gpt-5，Tab 确认
        result = model_picker("标题", ["gpt-5", "claude"], test_fn=lambda *a: None,
                               app_input=pipe, app_output=_Output())
    assert len(result) == 1
    assert result[0].model_id == "gpt-5"
    assert result[0].reasoning == "off"
    assert result[0].tested is None


def test_model_picker_arrow_right_cycles_reasoning():
    """勾选后下移到推理行，按右键切到下一级（off -> low）。"""
    with create_pipe_input() as pipe:
        pipe.send_text(" \x1b[B\x1b[C\t")  # 空格勾选，下移到推理行，右键，Tab 确认
        result = model_picker("标题", ["gpt-5"], test_fn=lambda *a: None,
                               app_input=pipe, app_output=_Output())
    assert result[0].reasoning == "low"


def test_model_picker_reasoning_content_only_for_matching_keywords():
    """deepseek-chat 命中关键词，展开出 reasoning_content 行；gpt-5 不命中，不展开。"""
    with create_pipe_input() as pipe:
        # 勾选第一个模型（gpt-5，不含关键词），Tab 直接确认，检查没有 reasoning_content 行可切
        pipe.send_text(" \t")
        result = model_picker("标题", ["gpt-5"], test_fn=lambda *a: None,
                               app_input=pipe, app_output=_Output())
    assert result[0].reasoning_content is False

    with create_pipe_input() as pipe:
        # 勾选 deepseek-chat，下移到 reasoning_content 行（推理行之后），左键切到"开"，Tab 确认
        pipe.send_text(" \x1b[B\x1b[B\x1b[D\t")
        result = model_picker("标题", ["deepseek-chat"], test_fn=lambda *a: None,
                               app_input=pipe, app_output=_Output())
    assert result[0].reasoning_content is True


def test_model_picker_enter_runs_test_fn_and_shows_result():
    calls = []

    def test_fn(model_id, reasoning, reasoning_content):
        calls.append((model_id, reasoning, reasoning_content))

    with create_pipe_input() as pipe:
        # 勾选，下移到推理行，再下移到测试行，回车测试，Tab 确认
        pipe.send_text(" \x1b[B\x1b[B\r\t")
        result = model_picker("标题", ["gpt-5"], test_fn=test_fn, app_input=pipe, app_output=_Output())
    assert calls == [("gpt-5", "off", False)]
    assert result[0].tested is not None and result[0].tested.startswith("ok:")


def test_model_picker_enter_test_failure_shown_and_retestable():
    attempts = {"n": 0}

    def flaky_test_fn(model_id, reasoning, reasoning_content):
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise RuntimeError("401 Unauthorized")

    with create_pipe_input() as pipe:
        # 勾选，移到测试行，第一次回车失败，光标不动，第二次回车重测成功，Tab 确认
        pipe.send_text(" \x1b[B\x1b[B\r\r\t")
        result = model_picker("标题", ["gpt-5"], test_fn=flaky_test_fn, app_input=pipe, app_output=_Output())
    assert attempts["n"] == 2
    assert result[0].tested is not None and result[0].tested.startswith("ok:")


def test_model_picker_escape_cancels():
    with create_pipe_input() as pipe:
        pipe.send_text("\x1b")
        with pytest.raises(Cancelled):
            model_picker("标题", ["gpt-5"], test_fn=lambda *a: None, app_input=pipe, app_output=_Output())


def test_model_picker_up_key_moves_cursor_and_wraps():
    """↑ 键也要覆盖：从第 0 行（第一个模型名）按一次上，绕到可见列表的最后一行。"""
    with create_pipe_input() as pipe:
        # 勾选第一个模型展开出 3 行子行，光标在模型名行（第0行）按上绕到最后一行（test行），回车测试，Tab 确认
        pipe.send_text(" \x1b[A\r\t")
        result = model_picker("标题", ["gpt-5"], test_fn=lambda *a: None, app_input=pipe, app_output=_Output())
    assert result[0].tested is not None and result[0].tested.startswith("ok:")


def test_model_picker_enter_on_model_line_does_nothing():
    """光标停在"模型名"这一行（kind == "model"）时按 Enter：不应该触发任何测试，也不应该报错。"""
    calls = []

    def test_fn(model_id, reasoning, reasoning_content):
        calls.append(model_id)

    with create_pipe_input() as pipe:
        # 勾选，光标仍在模型名行，直接回车（kind=model，应被忽略），再 Tab 确认
        pipe.send_text(" \r\t")
        result = model_picker("标题", ["gpt-5"], test_fn=test_fn, app_input=pipe, app_output=_Output())
    assert calls == []
    assert result[0].tested is None


def test_model_picker_enter_on_reasoning_line_does_nothing():
    """光标停在"推理强度"这一行（kind == "reasoning"）时按 Enter：不触发测试。"""
    calls = []

    def test_fn(model_id, reasoning, reasoning_content):
        calls.append(model_id)

    with create_pipe_input() as pipe:
        # 勾选，下移到推理行，回车（kind=reasoning，应被忽略），Tab 确认
        pipe.send_text(" \x1b[B\r\t")
        result = model_picker("标题", ["gpt-5"], test_fn=test_fn, app_input=pipe, app_output=_Output())
    assert calls == []
    assert result[0].tested is None


def test_arrow_select_arrow_key_only_alias():
    """选中项以外的其他 kb.add 分支（↑ 在 arrow_multiselect 上同样要绕圈），用 multiselect 补一遍。"""
    with create_pipe_input() as pipe:
        pipe.send_text("\x1b[A\r")  # 上：从第 0 项绕到最后一项，不勾选，直接确认
        idxs = arrow_multiselect("选几个", ["a", "b", "c"], app_input=pipe, app_output=_Output())
    assert idxs == []


# ---------------- 分组模型选择器（/model） ----------------
def test_select_grouped_model_selector_fn_injection():
    from mimir.select import ModelChoiceGroup, ModelChoiceItem, select_grouped_model

    groups = [
        ModelChoiceGroup(
            title="阿里云百炼",
            subtitle="OpenAI 兼容 · https://dashscope.example.com/v1",
            items=[ModelChoiceItem(name="ds", model_id="deepseek-chat", reasoning="high", current=True)],
        ),
    ]
    assert select_grouped_model(groups, selector_fn=lambda g: ("ds", "medium")) == ("ds", "medium")
    with pytest.raises(Cancelled):
        select_grouped_model(groups, selector_fn=lambda g: None)


def test_select_grouped_model_empty_raises():
    from mimir.select import ModelChoiceGroup, select_grouped_model

    with pytest.raises(ValueError, match="不能为空"):
        select_grouped_model([ModelChoiceGroup(title="空组", items=[])])


def test_select_grouped_model_real_keys_skip_group_header_and_adjust_reasoning():
    from mimir.select import ModelChoiceGroup, ModelChoiceItem, select_grouped_model

    groups = [
        ModelChoiceGroup(
            title="阿里云百炼",
            subtitle="OpenAI 兼容",
            items=[
                ModelChoiceItem(name="ds", model_id="deepseek-chat", reasoning="off", current=True),
                ModelChoiceItem(name="qwen", model_id="qwen3-max", reasoning="low"),
            ],
        ),
        ModelChoiceGroup(
            title="OpenAI官方",
            subtitle="OpenAI Responses",
            items=[
                ModelChoiceItem(name="gpt5", model_id="gpt-5", reasoning="medium"),
            ],
        ),
    ]
    with create_pipe_input() as pipe:
        # 初始光标在 ds（第 0 项）；下移两次跨过 OpenAI官方分组头到达 gpt5；右移一次 medium -> high；回车确认
        pipe.send_text("\x1b[B\x1b[B\x1b[C\r")
        picked = select_grouped_model(groups, app_input=pipe, app_output=_Output())
    assert picked == ("gpt5", "high")


def test_select_grouped_model_delete_key_returns_selected_model():
    from mimir.select import ModelChoiceGroup, ModelChoiceItem, ModelDeletion, select_grouped_model

    groups = [
        ModelChoiceGroup(
            title="未分组",
            items=[
                ModelChoiceItem(name="m1", model_id="m1", current=True),
                ModelChoiceItem(name="m2", model_id="m2"),
            ],
        ),
    ]
    with create_pipe_input() as pipe:
        pipe.send_text("\x1b[B\x1b[3~")  # 选中第二个模型，按 Delete
        picked = select_grouped_model(groups, app_input=pipe, app_output=_Output())
    assert picked == ModelDeletion("m2")


def test_select_grouped_model_starts_on_current_and_blocks_unavailable():
    from mimir.select import ModelChoiceGroup, ModelChoiceItem, select_grouped_model

    groups = [
        ModelChoiceGroup(
            title="提供商A",
            items=[
                ModelChoiceItem(name="broken", model_id="bad", available=False, missing_fields=("api_key",)),
                ModelChoiceItem(name="ok", model_id="good", reasoning="high", current=True),
            ],
        ),
    ]
    with create_pipe_input() as pipe:
        # 初始在 ok；上移到 broken 按 Enter（被拦截不退出）；下移回 ok，左移一次 high -> medium，回车确认
        pipe.send_text("\x1b[A\r\x1b[B\x1b[D\r")
        picked = select_grouped_model(groups, app_input=pipe, app_output=_Output())
    assert picked == ("ok", "medium")


def test_select_grouped_model_escape_cancels():
    from mimir.select import ModelChoiceGroup, ModelChoiceItem, select_grouped_model

    groups = [
        ModelChoiceGroup(
            title="未分组",
            items=[ModelChoiceItem(name="m1", model_id="m1", reasoning="off", current=True)],
        ),
    ]
    with create_pipe_input() as pipe:
        pipe.send_text("\x1b")
        with pytest.raises(Cancelled):
            select_grouped_model(groups, app_input=pipe, app_output=_Output())


def test_format_model_label_deduplicates_sanitized_names():
    from mimir.select import format_model_label

    assert format_model_label("gpt-6-1-sol", "gpt-6.1-sol") == ("gpt-6.1-sol", "")
    assert format_model_label("gpt-6-1-sol-2", "gpt-6.1-sol") == ("gpt-6.1-sol", "")
    assert format_model_label("custom", "gpt-6.1-sol") == ("gpt-6.1-sol", "（custom）")
    assert format_model_label("gpt-6-1-sol-2", "gpt-6.1-sol", duplicate_model_id=True) == (
        "gpt-6.1-sol", "（gpt-6-1-sol-2）",
    )
