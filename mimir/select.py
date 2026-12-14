"""方向键选择组件：mimir init 向导用的单选 / 多选列表，以及 Step 3 的模型勾选+配置一体化界面。

每次调用临时起一个短生命周期的 prompt_toolkit.Application(full_screen=False)，渲染方式和
按键约定参考 tui.py 里危险操作确认框的那一套（❯ 选中标记、↑↓ 移动、Enter 确认，多选额外
支持空格勾选），但不依赖会话里的 FixedInputUI（没有后台线程、没有输入框 buffer），用完即退出。

非 tty / 测试环境：调用方可以传入 choice_fn / multi_choice_fn / picker_fn 代替真实的
Application，测试里直接返回约定好的结果，不用真的起界面。也可以用 app_input / app_output
注入真实的 prompt_toolkit 输入输出（和 tui.py 测试里用的 create_pipe_input / DummyOutput
一致），驱动真实的按键逻辑做集成测试。
"""
from __future__ import annotations

import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from prompt_toolkit.application import Application
from prompt_toolkit.data_structures import Point
from prompt_toolkit.formatted_text import StyleAndTextTuples
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import HSplit, Layout, Window
from prompt_toolkit.layout.controls import FormattedTextControl
from prompt_toolkit.layout.dimension import Dimension
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth

from .config import REASONING_LEVELS

STYLE = Style.from_dict({
    "select-title": "bold",
    "select-group": "bold #00afff",
    "select-choice": "#bcbcbc",
    "select-choice-selected": "bold #00afff",
    "select-dim": "#7a7a7a",
    "select-ok": "ansigreen",
    "select-error": "ansired",
})

ChoiceFn = Callable[[str, list[str]], int]
MultiChoiceFn = Callable[[str, list[str]], list[int]]

DEFAULT_REASONING_CONTENT_KEYWORDS = ("deepseek", "qwen", "kimi", "glm")


@dataclass
class Option:
    """单选 / 多选列表里的一项：label 用于显示，value 是调用方想拿回的任意数据（不参与渲染）。"""

    label: str
    value: Any = None


class Cancelled(KeyboardInterrupt):
    """选择过程中按 Esc / Ctrl+C 取消。继承 KeyboardInterrupt，和 Prompter 遇到中断时的处理方式一致。"""


def _labels(options: Sequence[str | Option]) -> list[str]:
    return [o.label if isinstance(o, Option) else str(o) for o in options]


def _run(title: str, labels: list[str], *, multi: bool, checked: set[int], start: int = 0,
         app_input: Any = None, app_output: Any = None) -> tuple[int, set[int]]:
    if not labels:
        raise ValueError("选项列表不能为空")
    state = {"idx": start % len(labels), "cancelled": False}

    def fragments() -> StyleAndTextTuples:
        out: StyleAndTextTuples = [("class:select-title", title), ("", "\n\n")]
        for i, label in enumerate(labels):
            sel = i == state["idx"]
            mark = "❯ " if sel else "  "
            box = ("[✓] " if i in checked else "[ ] ") if multi else ""
            style = "class:select-choice-selected" if sel else "class:select-choice"
            out.append((style, f"{mark}{box}{label}\n"))
        hint = "↑↓ 移动 · 空格 勾选/取消 · Enter 确认" if multi else "↑↓ 选择 · Enter 确认"
        out.append(("", "\n"))
        out.append(("class:select-dim", hint))
        return out

    kb = KeyBindings()

    @kb.add("up", eager=True)
    def _move_up(event):
        state["idx"] = (state["idx"] - 1) % len(labels)

    @kb.add("down", eager=True)
    def _move_down(event):
        state["idx"] = (state["idx"] + 1) % len(labels)

    if multi:
        @kb.add("space", eager=True)
        def _toggle_space(event):
            checked.symmetric_difference_update({state["idx"]})

    @kb.add("enter", eager=True)
    def _confirm(event):
        event.app.exit(result=True)

    @kb.add("c-c", eager=True)
    @kb.add("escape", eager=True)
    def _cancel(event):
        state["cancelled"] = True
        event.app.exit(result=False)

    window = Window(FormattedTextControl(fragments), height=Dimension(min=len(labels) + 3))
    app: Application = Application(
        layout=Layout(HSplit([window])), key_bindings=kb, style=STYLE,
        full_screen=False, mouse_support=False, erase_when_done=True,
        input=app_input, output=app_output,
    )
    app.run()
    if state["cancelled"]:
        raise Cancelled
    return state["idx"], checked


def arrow_select(title: str, options: Sequence[str | Option], *, default: int = 0,
                  choice_fn: ChoiceFn | None = None, app_input: Any = None, app_output: Any = None) -> int:
    """单选：方向键 + Enter，返回选中项的下标（0-based）。

    choice_fn(title, labels) -> index：非 tty / 测试环境注入，跳过真实的 Application；
    返回的下标超出范围时报错，便于测试脚本写错时尽早发现。
    """
    labels = _labels(options)
    if choice_fn is not None:
        idx = choice_fn(title, labels)
        if not 0 <= idx < len(labels):
            raise ValueError(f"choice_fn 返回的下标超出范围：{idx}（共 {len(labels)} 项）")
        return idx
    idx, _ = _run(title, labels, multi=False, checked=set(), start=default,
                  app_input=app_input, app_output=app_output)
    return idx


def arrow_multiselect(title: str, options: Sequence[str | Option], *, preselected: Sequence[int] = (),
                      multi_choice_fn: MultiChoiceFn | None = None, app_input: Any = None,
                      app_output: Any = None) -> list[int]:
    """多选：方向键移动、空格勾选/取消、Enter 确认，返回选中下标列表（按原顺序排好）。"""
    labels = _labels(options)
    if multi_choice_fn is not None:
        idxs = multi_choice_fn(title, labels)
        for idx in idxs:
            if not 0 <= idx < len(labels):
                raise ValueError(f"multi_choice_fn 返回的下标超出范围：{idx}（共 {len(labels)} 项）")
        return sorted(set(idxs))
    _, checked = _run(title, labels, multi=True, checked=set(preselected),
                      app_input=app_input, app_output=app_output)
    return sorted(checked)


# ==================== Step 3：模型勾选 + 推理强度 + reasoning_content + 原地测试 ====================

TestFn = Callable[[str, str, bool], None]  # (model_id, reasoning, reasoning_content) -> 失败时抛出异常
PickerFn = Callable[[str, list[str]], "list[ModelRow]"]


@dataclass
class ModelRow:
    """model_picker 的一行：一个模型及其推理设置、测试结果。"""

    model_id: str
    checked: bool = False
    reasoning: str = "off"
    reasoning_content: bool = False
    tested: str | None = None  # None=未测试；"ok:<耗时>s"；"error:<简短错误信息>"


def _needs_reasoning_content(model_id: str, keywords: Sequence[str]) -> bool:
    """模型名/ID（不区分大小写）命中任一关键词时，才展示 reasoning_content 开关。"""
    low = model_id.lower()
    return any(kw in low for kw in keywords)


def _visible_lines(rows: list[ModelRow], keywords: Sequence[str]) -> list[tuple[int, str]]:
    """展开成 (行所属模型下标, 行类型) 的扁平列表；只有勾选的模型才展开子行。"""
    lines: list[tuple[int, str]] = []
    for i, row in enumerate(rows):
        lines.append((i, "model"))
        if row.checked:
            lines.append((i, "reasoning"))
            if _needs_reasoning_content(row.model_id, keywords):
                lines.append((i, "reasoning_content"))
            lines.append((i, "test"))
    return lines


def _test_label(tested: str | None) -> str:
    if tested is None:
        return "测试模型"
    if tested.startswith("ok:"):
        return f"✓ 可用（{tested[3:]}）"
    return f"✗ 连接失败：{tested[len('error:'):]}"


def model_picker(title: str, model_ids: Sequence[str], *, test_fn: TestFn,
                  reasoning_content_keywords: Sequence[str] = DEFAULT_REASONING_CONTENT_KEYWORDS,
                  preselected: Sequence[int] = (), picker_fn: PickerFn | None = None,
                  app_input: Any = None, app_output: Any = None) -> list[ModelRow]:
    """获取模型列表后的勾选 + 推理强度 + (条件性) reasoning_content + 原地测试一体化界面。

    只有勾选的模型才展开"推理 / [reasoning_content] / 测试模型"这几行：
      - ↑↓ 在所有可见行间移动；空格在"模型名"这一行勾选/取消（展开或收起子行）；
      - ←→ 在"推理"行按 REASONING_LEVELS 循环切换，在"reasoning_content"行切换 开/关；
      - Enter 在"测试模型"这一行调用 test_fn，结果原地显示；失败后光标留在该行，再按一次
        Enter 即是重测；
      - Tab 结束选择，返回所有勾选的 ModelRow（按原始顺序）；Esc / Ctrl+C 取消（抛 Cancelled）。

    reasoning_content 这一行只在模型名/ID（不区分大小写）命中 reasoning_content_keywords
    任一关键词时才出现，默认关键词见 DEFAULT_REASONING_CONTENT_KEYWORDS。

    picker_fn(title, model_ids) -> list[ModelRow]：非 tty / 测试环境注入，跳过真实的
    Application，直接返回约定好的最终状态，用于单元测试。
    """
    model_ids = list(model_ids)
    if not model_ids:
        raise ValueError("模型列表不能为空")
    if picker_fn is not None:
        return picker_fn(title, model_ids)

    rows = [ModelRow(model_id=m, checked=i in preselected) for i, m in enumerate(model_ids)]
    state = {"cursor": 0, "cancelled": False}

    def visible() -> list[tuple[int, str]]:
        return _visible_lines(rows, reasoning_content_keywords)

    def clamp_cursor() -> None:
        n = len(visible())
        state["cursor"] = max(0, min(state["cursor"], n - 1)) if n else 0

    def fragments() -> StyleAndTextTuples:
        lines = visible()
        out: StyleAndTextTuples = [("class:select-title", title), ("", "\n\n")]
        for pos, (ridx, kind) in enumerate(lines):
            row = rows[ridx]
            sel = pos == state["cursor"]
            mark = "❯ " if sel else "  "
            style = "class:select-choice-selected" if sel else "class:select-choice"
            if kind == "model":
                box = "[✓] " if row.checked else "[ ] "
                out.append((style, f"{mark}{box}{row.model_id}\n"))
            elif kind == "reasoning":
                out.append((style, f"{mark}    推理 ◂ {row.reasoning} ▸\n"))
            elif kind == "reasoning_content":
                onoff = "开" if row.reasoning_content else "关"
                out.append((style, f"{mark}    思考内容(reasoning_content) ◂ {onoff} ▸\n"))
            else:  # test
                out.append((style, f"{mark}    【 {_test_label(row.tested)} 】\n"))
        checked_n = sum(1 for r in rows if r.checked)
        out.append(("", "\n"))
        out.append(("class:select-dim", f"已勾选 {checked_n} 个 · ↑↓ 移动 · 空格 勾选/取消 · "
                                        "←→ 调整 · Enter 测试该模型 · Tab 完成选择"))
        return out

    kb = KeyBindings()

    @kb.add("up", eager=True)
    def _(event):
        lines = visible()
        if lines:
            state["cursor"] = (state["cursor"] - 1) % len(lines)

    @kb.add("down", eager=True)
    def _(event):
        lines = visible()
        if lines:
            state["cursor"] = (state["cursor"] + 1) % len(lines)

    @kb.add("space", eager=True)
    def _(event):
        lines = visible()
        ridx, kind = lines[state["cursor"]]
        if kind == "model":
            rows[ridx].checked = not rows[ridx].checked
            clamp_cursor()

    @kb.add("left", eager=True)
    def _(event):
        lines = visible()
        ridx, kind = lines[state["cursor"]]
        row = rows[ridx]
        if kind == "reasoning":
            i = REASONING_LEVELS.index(row.reasoning)
            row.reasoning = REASONING_LEVELS[(i - 1) % len(REASONING_LEVELS)]
        elif kind == "reasoning_content":
            row.reasoning_content = not row.reasoning_content

    @kb.add("right", eager=True)
    def _(event):
        lines = visible()
        ridx, kind = lines[state["cursor"]]
        row = rows[ridx]
        if kind == "reasoning":
            i = REASONING_LEVELS.index(row.reasoning)
            row.reasoning = REASONING_LEVELS[(i + 1) % len(REASONING_LEVELS)]
        elif kind == "reasoning_content":
            row.reasoning_content = not row.reasoning_content

    @kb.add("enter", eager=True)
    def _(event):
        lines = visible()
        ridx, kind = lines[state["cursor"]]
        if kind != "test":
            return
        row = rows[ridx]
        start = time.perf_counter()
        try:
            test_fn(row.model_id, row.reasoning, row.reasoning_content)
        except Exception as e:  # noqa: BLE001 —— 测试失败原因原样显示给用户，不区分异常类型
            msg = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
            row.tested = f"error:{msg[:200]}"
        else:
            row.tested = f"ok:{time.perf_counter() - start:.1f}s"

    @kb.add("tab", eager=True)
    def _(event):
        event.app.exit(result=True)

    @kb.add("c-c", eager=True)
    @kb.add("escape", eager=True)
    def _(event):
        state["cancelled"] = True
        event.app.exit(result=False)

    window = Window(FormattedTextControl(fragments), height=lambda: Dimension(min=len(visible()) + 4))
    app: Application = Application(
        layout=Layout(HSplit([window])), key_bindings=kb, style=STYLE,
        full_screen=False, mouse_support=False, erase_when_done=True,
        input=app_input, output=app_output,
    )
    app.run()
    if state["cancelled"]:
        raise Cancelled
    return [r for r in rows if r.checked]


# ==================== 对话内按提供商分组的模型选择器（/model） ====================

@dataclass
class ModelChoiceItem:
    """分组模型选择器中的单个模型选项。"""

    name: str
    model_id: str
    reasoning: str = "off"
    available: bool = True
    missing_fields: tuple[str, ...] = ()
    current: bool = False
    provider_type: str = "openai"


@dataclass
class ModelChoiceGroup:
    """分组模型选择器中的一个提供商分组（或未分组）。"""

    title: str
    subtitle: str = ""
    items: list[ModelChoiceItem] = field(default_factory=list)


@dataclass(frozen=True)
class ModelDeletion:
    """分组模型选择器中按 Delete 请求删除当前高亮模型。"""

    name: str


GroupedModelSelectorFn = Callable[[Sequence[ModelChoiceGroup]], tuple[str, str] | ModelDeletion | None]


def _pad_cwidth(text: str, width: int) -> str:
    pad = width - get_cwidth(text)
    return text + (" " * max(0, pad))


def _norm_model_token(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def format_model_label(
    name: str,
    model_id: str,
    *,
    duplicate_model_id: bool = False,
) -> tuple[str, str]:
    """返回 (主显示名, 可选别名后缀)。

    优先显示真实 model_id；仅当配置名不是从 model_id 自动清洗出来的（如旧配置别名 custom），
    或同一分组内存在多个相同 model_id 时，才附加 `（<配置名>）`。
    """
    primary = model_id if model_id and model_id != "-" else name
    if not name or not primary:
        return primary or name, ""
    if duplicate_model_id:
        return primary, f"（{name}）"
    n_name = _norm_model_token(name)
    n_model = _norm_model_token(primary)
    # _sanitize_name 重名时会在末尾加 -2/-3，也视为同一来源不重复显示（同组重复已由 duplicate_model_id 兜底）
    if n_name == n_model or (n_model and re.fullmatch(re.escape(n_model) + r"\d+", n_name)):
        return primary, ""
    return primary, f"（{name}）"


def select_grouped_model(
    groups: Sequence[ModelChoiceGroup],
    *,
    selector_fn: GroupedModelSelectorFn | None = None,
    app_input: Any = None,
    app_output: Any = None,
) -> tuple[str, str] | ModelDeletion:
    """按提供商分组的交互式模型选择器：↑↓ 选择模型，←→ 调整推理强度，Enter 切换，Delete 删除，Esc 取消。

    返回 (模型配置名称, 推理强度)。按 Esc / Ctrl+C 取消时抛出 Cancelled。
    """
    non_empty_groups = [g for g in groups if g.items]
    flat_items = [item for g in non_empty_groups for item in g.items]
    if not flat_items:
        raise ValueError("模型列表不能为空")
    if selector_fn is not None:
        picked = selector_fn(non_empty_groups)
        if picked is None:
            raise Cancelled
        return picked

    start_idx = next((i for i, item in enumerate(flat_items) if item.current), 0)
    current_item = flat_items[start_idx]
    initial_reasoning = current_item.reasoning
    state: dict[str, Any] = {"idx": start_idx, "cancelled": False, "delete": False, "error": ""}

    # 预先计算每项的主显示名与可选别名后缀（避免清洗键名与真实 model_id 重复并排显示）
    item_labels: list[tuple[str, str]] = []
    for group in non_empty_groups:
        id_counts: dict[str, int] = {}
        for item in group.items:
            key = item.model_id or item.name
            id_counts[key] = id_counts.get(key, 0) + 1
        for item in group.items:
            key = item.model_id or item.name
            item_labels.append(format_model_label(
                item.name, item.model_id, duplicate_model_id=id_counts[key] > 1,
            ))

    label_col = min(max(get_cwidth(p + s) for p, s in item_labels), 44)
    cur_primary, cur_alias = item_labels[start_idx]

    item_line_y: dict[int, int] = {}

    def header_fragments() -> StyleAndTextTuples:
        out: StyleAndTextTuples = [
            ("class:select-group", "● "),
            ("class:select-title", "选择模型"),
            ("class:select-dim", f"（当前：{cur_primary}{cur_alias} · 推理 {initial_reasoning}）"),
        ]
        return out

    def list_fragments() -> StyleAndTextTuples:
        out: StyleAndTextTuples = []
        y = 0
        flat_pos = 0
        for gi, group in enumerate(non_empty_groups):
            if gi:
                out.append(("", "\n"))
                y += 1
            out.append(("class:select-group", f"  {group.title}"))
            if group.subtitle:
                out.append(("class:select-dim", f"  {group.subtitle}"))
            out.append(("", "\n"))
            y += 1
            for item in group.items:
                item_line_y[flat_pos] = y
                sel = flat_pos == state["idx"]
                prefix = "  ❯ " if sel else "    "
                cur = "* " if item.current else "  "
                style = "class:select-choice-selected" if sel else "class:select-choice"
                primary, alias = item_labels[flat_pos]
                full_width = get_cwidth(primary + alias)
                pad = " " * max(0, label_col - full_width)
                out.append((style, f"{prefix}{cur}{primary}"))
                if alias:
                    out.append(("class:select-choice-selected" if sel else "class:select-dim", alias))
                if pad:
                    out.append(("", pad))
                reasoning_txt = _pad_cwidth(f"推理 ◂ {item.reasoning} ▸", 14)
                out.append((style, f"  {reasoning_txt}"))
                if item.available:
                    out.append(("class:select-ok" if sel else "class:select-dim", "  可用"))
                else:
                    missing = ", ".join(item.missing_fields) or "配置不完整"
                    out.append(("class:select-error", f"  缺少 {missing}"))
                out.append(("", "\n"))
                y += 1
                flat_pos += 1
        if out and out[-1] == ("", "\n"):
            out.pop()
        return out

    def footer_fragments() -> StyleAndTextTuples:
        active = flat_items[state["idx"]]
        hint = "↑↓ 选择模型 · ←→ 调整推理强度 · Enter 确认切换 · Delete 删除模型 · Esc 取消"
        if active.provider_type == "deepseek":
            hint += " · DeepSeek 仅区分开/关"
        out: StyleAndTextTuples = [("class:select-dim", hint)]
        if state["error"]:
            out.append(("", "\n"))
            out.append(("class:select-error", f"✗ {state['error']}"))
        return out

    kb = KeyBindings()

    @kb.add("up", eager=True)
    def _(event):
        state["idx"] = (state["idx"] - 1) % len(flat_items)
        state["error"] = ""

    @kb.add("down", eager=True)
    def _(event):
        state["idx"] = (state["idx"] + 1) % len(flat_items)
        state["error"] = ""

    @kb.add("left", eager=True)
    def _(event):
        item = flat_items[state["idx"]]
        i = REASONING_LEVELS.index(item.reasoning)
        item.reasoning = REASONING_LEVELS[(i - 1) % len(REASONING_LEVELS)]
        state["error"] = ""

    @kb.add("right", eager=True)
    def _(event):
        item = flat_items[state["idx"]]
        i = REASONING_LEVELS.index(item.reasoning)
        item.reasoning = REASONING_LEVELS[(i + 1) % len(REASONING_LEVELS)]
        state["error"] = ""

    @kb.add("enter", eager=True)
    def _(event):
        item = flat_items[state["idx"]]
        if not item.available:
            missing = "、".join(item.missing_fields) or "必要配置"
            state["error"] = f"模型 {item.name} 缺少 {missing}，无法切换"
            return
        event.app.exit(result=True)

    @kb.add("delete", eager=True)
    def _(event):
        state["delete"] = True
        event.app.exit(result=True)

    @kb.add("c-c", eager=True)
    @kb.add("c-d", eager=True)
    @kb.add("escape", eager=True)
    def _(event):
        state["cancelled"] = True
        event.app.exit(result=False)

    # 预先计算一次行号，确保首帧 get_cursor_position 有效
    list_fragments()

    list_window = Window(
        FormattedTextControl(
            list_fragments,
            get_cursor_position=lambda: Point(x=0, y=item_line_y.get(state["idx"], 0)),
        ),
        wrap_lines=False,
    )
    app: Application = Application(
        layout=Layout(HSplit([
            Window(FormattedTextControl(header_fragments), height=1, dont_extend_height=True),
            Window(height=1, dont_extend_height=True),
            list_window,
            Window(height=1, dont_extend_height=True),
            Window(FormattedTextControl(footer_fragments), height=lambda: 2 if state["error"] else 1,
                   dont_extend_height=True),
        ])),
        key_bindings=kb,
        style=STYLE,
        full_screen=False,
        mouse_support=False,
        erase_when_done=True,
        input=app_input,
        output=app_output,
    )
    app.run()
    if state["cancelled"]:
        raise Cancelled
    chosen = flat_items[state["idx"]]
    if state["delete"]:
        return ModelDeletion(chosen.name)
    return chosen.name, chosen.reasoning
