"""持续运行的配置界面：连接服务、选择模型、确认保存。"""
from __future__ import annotations

import asyncio
import io
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from prompt_toolkit.application import Application
from prompt_toolkit.buffer import Buffer
from prompt_toolkit.data_structures import Point
from prompt_toolkit.document import Document
from prompt_toolkit.filters import Condition
from prompt_toolkit.formatted_text import ANSI, StyleAndTextTuples
from prompt_toolkit.history import DummyHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.layout import ConditionalContainer, Float, FloatContainer, HSplit, Layout, Window
from prompt_toolkit.layout.controls import BufferControl, FormattedTextControl
from prompt_toolkit.layout.processors import ConditionalProcessor, PasswordProcessor
from prompt_toolkit.styles import Style
from prompt_toolkit.utils import get_cwidth
from rich.console import Console
from rich.text import Text

from . import __version__
from .branding import banner_renderable, short_path
from .config import REASONING_LEVELS, read_yaml, user_config_path, user_env_path
from .onboarding import (
    ModelSpec,
    ProviderSpec,
    Tester,
    _short_error,
    ping_model,
    provider_and_model_specs,
    save_provider_models,
    test_connection,
)
from .providers import PROTOCOLS, list_models
from .select import DEFAULT_REASONING_CONTENT_KEYWORDS, ModelRow, _test_label, _visible_lines

STYLE = Style.from_dict({
    "accent": "bold #00afff",
    "dim": "#8a8a8a",
    "rule": "#5f5f5f",
    "success": "ansigreen",
    "error": "ansired",
})
TEXT_STEPS = {"name", "url", "key", "manual"}
QUESTIONS = {
    "name": ("请输入提供商名称", "自定义名称，例如 阿里云百炼、OpenAI官方、中转站A"),
    "url": ("请输入模型服务地址", "例如 https://api.example.com/v1"),
    "key": ("请输入 API Key", "输入时显示掩码"),
    "protocol": ("请选择接口协议", ""),
    "fetch": ("正在获取模型列表…", ""),
    "fetch_error": ("获取模型列表失败", ""),
    "manual": ("请输入模型名", "多个模型用逗号分隔"),
    "models": ("请选择要添加的模型", ""),
    "default": ("请选择默认模型", "从本次选择的模型中确定"),
    "switch": ("是否切换当前对话模型", "不修改启动默认模型"),
    "confirm": ("确认配置", ""),
}
PLACEHOLDERS = {
    "name": "输入提供商名称…",
    "url": "输入服务地址…",
    "key": "输入 API Key…",
    "protocol": "↑↓ 选择接口协议，Enter 继续",
    "fetch": "正在获取模型列表…",
    "fetch_error": "↑↓ 选择下一步，Enter 继续",
    "manual": "输入模型名，多个用逗号分隔…",
    "models": "空格勾选模型，Tab 完成选择",
    "default": "↑↓ 选择默认模型，Enter 继续",
    "switch": "↑↓ 选择当前对话模型，Enter 继续",
    "confirm": "Enter 保存配置",
}


@dataclass
class WizardResult:
    """配置向导结果：供首次配置与对话内 /provider add 共用。"""

    saved: bool
    provider_name: str = ""
    model_names: list[str] = field(default_factory=list)
    selected_model: str | None = None   # in_chat 模式下选择切换的模型；None = 保持当前模型
    default_model: str | None = None    # init 模式下选定的启动默认模型


class OnboardingUI:
    def __init__(
        self,
        console: Console,
        *,
        tester: Tester = ping_model,
        start_chat: bool = False,
        workspace: str | Path | None = None,
        mode: str = "init",
        current_model: str | None = None,
        config_path: str | Path | None = None,
        env_path: str | Path | None = None,
        input: Any = None,  # noqa: A002
        output: Any = None,
    ):
        self.console, self.tester, self.start_chat = console, tester, start_chat
        self.mode = mode
        self.current_model = current_model
        self.workspace = Path(workspace or Path.cwd()).expanduser().resolve()
        self.config_path = Path(config_path).expanduser().resolve() if config_path else user_config_path()
        self.env_path = (
            Path(env_path).expanduser().resolve() if env_path
            else (self.config_path.parent / ".env" if config_path else user_env_path())
        )
        self.raw = read_yaml(self.config_path) if self.config_path.is_file() else {}
        self.existing_providers = dict(self.raw.get("providers") or {})
        self.existing = dict(self.raw.get("models") or {})
        self.step = "name"
        self.drafts = {"name": "", "url": "", "key": "", "manual": ""}
        self.provider_name = ""
        self.base_url, self.api_key = "", ""
        self.protocol_idx = 0
        self.rows: list[ModelRow] = []
        self.provider_spec: ProviderSpec | None = None
        self.specs: list[ModelSpec] = []
        self.cursor = 0
        self.model_cursor = 0
        self.default_idx = 0
        self.switch_idx = 0
        self.manual_models = False
        self.error = ""
        self.fetch_error = ""
        self.busy = ""
        self.testing_row: ModelRow | None = None
        self._request_id = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._started = threading.Event()
        self.exiting = False
        self.saved = False
        self._header_cache: tuple[int, str] | None = None

        self.buffer = Buffer(history=DummyHistory(), multiline=False,
                             read_only=Condition(lambda: self.step not in TEXT_STEPS))
        self.input_window = Window(
            BufferControl(self.buffer, input_processors=[ConditionalProcessor(
                PasswordProcessor(), filter=Condition(lambda: self.step == "key"),
            )]),
            height=1, wrap_lines=False,
            get_line_prefix=lambda line, wrap: [("class:accent", "› ")],
        )
        self.list_control = FormattedTextControl(
            self._list_fragments,
            get_cursor_position=lambda: Point(x=0, y=len(self.specs) + 3 if self.step == "confirm" else self.cursor),
        )
        self.list_window = Window(self.list_control, wrap_lines=True)
        self.app: Application = Application(
            layout=Layout(self._layout(), focused_element=self.input_window),
            key_bindings=self._key_bindings(), style=STYLE,
            full_screen=False, mouse_support=False, erase_when_done=True,
            min_redraw_interval=0.05, input=input, output=output,
        )
        self.app.timeoutlen = 0.3
        self.app.ttimeoutlen = 0.05

    def run_result(self) -> WizardResult:
        try:
            self.app.run(pre_run=self._pre_run)
        except (KeyboardInterrupt, EOFError):
            self.saved = False
        finally:
            self.exiting = True
            self._cancel_request()
            self._loop = None
            self.buffer.reset()
            self.drafts["key"] = self.api_key = ""
        if self.mode == "in_chat":
            if not self.saved:
                return WizardResult(saved=False)
            selected = self.specs[self.switch_idx - 1].name if self.switch_idx > 0 else None
            return WizardResult(
                saved=True,
                provider_name=self.provider_name,
                model_names=[s.name for s in self.specs],
                selected_model=selected,
            )

        self.console.print(banner_renderable(
            "Mimir", __version__, "", "", short_path(self.workspace), width=self.console.width,
        ))
        if self.saved:
            names = ", ".join(s.name for s in self.specs)
            default_name = self.specs[self.default_idx].name
            self.console.print(Text(
                f"● 已保存：提供商 {self.provider_name} · 模型 {names}（共 {len(self.specs)} 个），"
                f"默认模型 {default_name}",
                style="green",
            ))
            if not self.start_chat:
                self.console.print(Text(f"  配置 {self.config_path}；API Key {self.env_path}。", style="dim"))
            return WizardResult(
                saved=True,
                provider_name=self.provider_name,
                model_names=[s.name for s in self.specs],
                default_model=default_name,
            )
        self.console.print("已取消，没有保存任何内容。")
        return WizardResult(saved=False)

    def run(self) -> int:
        return 0 if self.run_result().saved else 1

    def _pre_run(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._started.set()

    def _header(self) -> str:
        width = self.app.output.get_size().columns
        if self._header_cache is None or self._header_cache[0] != width:
            stream = io.StringIO()
            console = Console(file=stream, width=width, force_terminal=True, color_system="truecolor",
                              legacy_windows=False)
            console.print(banner_renderable("Mimir", __version__, "", "", short_path(self.workspace), width=width))
            self._header_cache = (width, stream.getvalue().rstrip("\n"))
        return self._header_cache[1]

    def _conversation(self) -> StyleAndTextTuples:
        if self.mode == "in_chat":
            out: StyleAndTextTuples = [
                ("class:accent", "● "), ("", "添加模型提供商"),
                ("class:dim", "\n  配置完成后立即生效，无需重启 Mimir。\n\n"),
            ]
        else:
            out = [("class:accent", "● "), ("", "配置 Mimir" if self.existing else "欢迎使用 Mimir"),
                   ("class:dim", f"\n  已有 {len(self.existing)} 个模型，可继续添加。\n\n" if self.existing
                    else "\n  连接模型服务后，即可开始对话。\n\n")]
        if self.step != "name":
            if self.step == "url":
                out += [("class:accent", "● "), ("", f"提供商 {self.provider_name}\n\n")]
            else:
                out += [("class:accent", "● "), ("", f"提供商 {self.provider_name} · {self.base_url}\n")]
        if self.step not in {"name", "url", "key"}:
            out += [("class:accent", "● "), ("", "API Key ********")]
            if self.step != "protocol":
                out += [("class:dim", f" · {PROTOCOLS[self.protocol_idx].label}")]
            out += [("", "\n\n")]
        title, detail = QUESTIONS[self.step]
        out += [("class:accent", "● "), ("", title)]
        if detail:
            out += [("class:dim", f"\n  {detail}")]
        if self.step == "fetch_error":
            out += [("class:error", f"\n  {self.fetch_error}")]
        return out

    def _keywords(self) -> tuple[str, ...]:
        return DEFAULT_REASONING_CONTENT_KEYWORDS if self.protocol_idx == 0 else ()

    def _conversation_height(self) -> int:
        width = self.app.output.get_size().columns
        text = "".join(frag[1] for frag in self._conversation())
        return sum(max(1, (get_cwidth(line) + width - 1) // width) for line in text.split("\n"))

    def _model_lines(self) -> list[tuple[int, str]]:
        return _visible_lines(self.rows, self._keywords())

    def _options(self) -> list[str]:
        if self.step == "protocol":
            return [p.label for p in PROTOCOLS]
        if self.step == "fetch_error":
            return ["重试获取模型列表", "修改连接信息", "手动输入模型名"]
        if self.step == "default":
            return [s.name for s in self.specs]
        if self.step == "switch":
            keep = f"保持当前模型（{self.current_model}）" if self.current_model else "保持当前模型"
            return [keep, *[f"切换到 {s.name}" for s in self.specs]]
        if self.step == "confirm":
            if self.mode == "in_chat":
                return ["保存提供商"]
            return ["保存并开始对话" if self.start_chat else "保存配置"]
        return []

    def _list_fragments(self) -> StyleAndTextTuples:
        out: StyleAndTextTuples = []
        if self.step == "models":
            for pos, (idx, kind) in enumerate(self._model_lines()):
                row = self.rows[idx]
                if kind == "model":
                    label = ("[✓] " if row.checked else "[ ] ") + row.model_id
                elif kind == "reasoning":
                    label = f"    推理 ◂ {row.reasoning} ▸"
                elif kind == "reasoning_content":
                    label = f"    思考内容(reasoning_content) ◂ {'开' if row.reasoning_content else '关'} ▸"
                else:
                    label = "    " + ("正在测试连接…" if self.testing_row is row else _test_label(row.tested))
                style = "class:accent" if pos == self.cursor else ""
                if kind == "test" and row.tested and self.testing_row is not row:
                    style = "class:success" if row.tested.startswith("ok:") else "class:error"
                out += [(style, ("❯ " if pos == self.cursor else "  ") + label), ("", "\n")]
        elif self.step == "confirm":
            out += [("class:dim", f"  提供商 {self.provider_name} · {PROTOCOLS[self.protocol_idx].label}\n")]
            for spec in self.specs:
                out += [("", f"  {spec.name} · 推理 {spec.entry['reasoning']}"), ("", "\n")]
            if self.mode == "in_chat":
                if self.switch_idx > 0:
                    note = f"保存后切换当前模型为 {self.specs[self.switch_idx - 1].name}（启动默认模型不变）"
                else:
                    cur = f"（{self.current_model}）" if self.current_model else ""
                    note = f"保存后保持当前模型{cur}（启动默认模型不变）"
            else:
                note = f"默认模型 {self.specs[self.default_idx].name}"
            out += [("class:dim", f"  {note}\n\n"),
                    ("class:accent", "❯ " + self._options()[0])]
        else:
            for i, label in enumerate(self._options()):
                out += [("class:accent" if i == self.cursor else "", ("❯ " if i == self.cursor else "  ") + label),
                        ("", "\n")]
        if out and out[-1] == ("", "\n"):
            out.pop()
        return out

    def _input_fragments(self) -> StyleAndTextTuples:
        return [("class:dim", PLACEHOLDERS[self.step])]

    def _footer(self) -> StyleAndTextTuples:
        if self.step in {"name", "url", "key", "protocol"}:
            stage = "连接服务 1/3"
        elif self.step in {"default", "switch", "confirm"}:
            stage = "完成配置 3/3"
        else:
            stage = "选择模型 2/3"
        if self.step == "models":
            selected = sum(r.checked for r in self.rows)
            hint = f"已选 {selected} · ↑↓ 移动 · 空格 勾选 · ←→ 调整 · Enter 测试 · Tab 继续"
        elif self.step in TEXT_STEPS:
            hint = "Enter 继续"
        elif self.step == "fetch":
            hint = "等待模型服务响应"
        else:
            hint = "↑↓ 选择 · Enter 继续" if self.step != "confirm" else "Enter 保存"
        out: StyleAndTextTuples = [("class:dim", f"{stage} · {hint}\nEsc 返回 · Ctrl+C 取消")]
        if self.error:
            out += [("class:error", " · " + self.error)]
        elif self.busy:
            out += [("class:accent", " · " + self.busy)]
        return out

    def _layout(self) -> HSplit:
        conversation = Window(FormattedTextControl(self._conversation), height=self._conversation_height,
                              dont_extend_height=True, wrap_lines=True)
        rule = lambda: Window(char="─", height=1, style="class:rule")  # noqa: E731
        input_area = FloatContainer(self.input_window, floats=[Float(
            left=2, top=0, content=ConditionalContainer(
                Window(FormattedTextControl(self._input_fragments), height=1),
                filter=Condition(lambda: not self.buffer.text or self.step not in TEXT_STEPS),
            ),
        )])
        children: list[Any] = []
        if self.mode != "in_chat":
            header = Window(FormattedTextControl(lambda: ANSI(self._header())),
                            height=lambda: self._header().count("\n") + 1, dont_extend_height=True)
            children.extend([header, Window(height=1)])
        children.extend([
            conversation, self.list_window,
            rule(), input_area, rule(),
            Window(FormattedTextControl(self._footer), height=2, wrap_lines=False),
        ])
        return HSplit(children)

    def _set_step(self, step: str, *, cursor: int = 0) -> None:
        if self.step in TEXT_STEPS:
            self.drafts[self.step] = self.buffer.text
        text = self.drafts.get(step, "")
        self.buffer.reset(Document(text, len(text)))
        self.cursor, self.error = cursor, ""
        self.step = step
        self.app.invalidate()

    def _error_text(self, error: Exception) -> str:
        text = _short_error(error)
        return text.replace(self.api_key, "********") if self.api_key else text

    def _cancel_request(self) -> None:
        self._request_id += 1
        self.busy = ""
        self.testing_row = None

    def _request(self, label: str, fn: Callable, success: Callable, failure: Callable) -> None:
        self._cancel_request()
        request_id, loop = self._request_id, self._loop
        self.busy = label
        self.error = ""

        def work() -> None:
            try:
                result = fn()
                error = None
            except Exception as exc:
                result, error = None, exc

            def finish() -> None:
                if self.exiting or request_id != self._request_id:
                    return
                self.busy = ""
                self.error = ""
                self.testing_row = None
                if error is None:
                    success(result)
                else:
                    failure(error)
                self.app.invalidate()

            if loop is not None and not loop.is_closed():
                try:
                    loop.call_soon_threadsafe(finish)
                except RuntimeError:
                    pass

        threading.Thread(target=work, name="mimir-onboarding", daemon=True).start()

    def _fetch(self) -> None:
        self._set_step("fetch")

        def success(ids: list[str]) -> None:
            ids = list(dict.fromkeys(m for m in ids if m.strip()))
            if not ids:
                failure(ValueError("该服务没有返回可用模型"))
                return
            previous = {r.model_id: r for r in self.rows}
            self.rows = [previous.get(m, ModelRow(m)) for m in ids]
            self.manual_models = False
            self._set_step("models", cursor=min(self.model_cursor, len(self._model_lines()) - 1))

        def failure(error: Exception) -> None:
            self.fetch_error = self._error_text(error)
            self._set_step("fetch_error")

        self._request("正在获取模型列表…", partial(list_models, self.base_url, self.api_key,
                                              protocol=PROTOCOLS[self.protocol_idx].key), success, failure)

    def _test(self, row: ModelRow) -> None:
        if self.busy:
            return
        start = time.perf_counter()

        def success(_result: Any) -> None:
            row.tested = f"ok:{time.perf_counter() - start:.1f}s"

        def failure(error: Exception) -> None:
            row.tested = "error:" + self._error_text(error)

        self._request("正在测试连接…", partial(
            test_connection, self.base_url, self.api_key, PROTOCOLS[self.protocol_idx],
            row.model_id, row.reasoning, row.reasoning_content, tester=self.tester,
        ), success, failure)
        self.testing_row = row

    def _submit(self) -> None:
        value = self.buffer.text.strip()
        if self.step == "name":
            if not value:
                self.error = "请输入提供商名称"
                return
            if value in self.existing_providers:
                self.error = f"提供商「{value}」已存在，请换一个名称"
                return
            self.provider_name = value
            self._set_step("url")
        elif self.step == "url":
            parsed = urlsplit(value)
            if parsed.scheme not in {"http", "https"} or not parsed.netloc:
                self.error = "请输入 http:// 或 https:// 开头的服务地址"
                return
            if value != self.base_url:
                self.rows = []
            self.base_url = value
            self._set_step("key")
        elif self.step == "key":
            if not value:
                self.error = "请输入 API Key"
                return
            if value != self.api_key:
                self.rows = []
            self.api_key = value
            self._set_step("protocol", cursor=self.protocol_idx)
        elif self.step == "protocol":
            if self.protocol_idx != self.cursor:
                self.rows = []
            self.protocol_idx = self.cursor
            self._fetch()
        elif self.step == "fetch_error":
            if self.cursor == 0:
                self._fetch()
            elif self.cursor == 1:
                self._set_step("url")
            else:
                self._set_step("manual")
        elif self.step == "manual":
            ids = list(dict.fromkeys(m.strip() for m in value.replace("，", ",").split(",") if m.strip()))
            if not ids:
                self.error = "请至少输入一个模型名"
                return
            previous = {r.model_id: r for r in self.rows}
            self.rows = [previous.get(m, ModelRow(m)) for m in ids]
            self.manual_models = True
            self._set_step("models")
        elif self.step == "models":
            idx, kind = self._model_lines()[self.cursor]
            if kind == "test":
                self._test(self.rows[idx])
        elif self.step == "default":
            self.default_idx = self.cursor
            self._set_step("confirm")
        elif self.step == "switch":
            self.switch_idx = self.cursor
            self._set_step("confirm")
        elif self.step == "confirm":
            assert self.provider_spec is not None
            default_name = None if self.mode == "in_chat" else self.specs[self.default_idx].name
            try:
                save_provider_models(
                    self.raw,
                    self.provider_spec,
                    self.specs,
                    default_name=default_name,
                    config_path=self.config_path,
                    env_path=self.env_path,
                )
            except OSError as error:
                self.error = "保存失败：" + self._error_text(error)
                return
            self.saved = True
            self.exiting = True
            self.app.exit()

    def _back(self) -> None:
        self._cancel_request()
        if self.step == "name":
            self._cancel()
        elif self.step == "url":
            self._set_step("name")
        elif self.step == "key":
            self._set_step("url")
        elif self.step == "protocol":
            self._set_step("key")
        elif self.step in {"fetch", "fetch_error"}:
            self._set_step("protocol", cursor=self.protocol_idx)
        elif self.step == "manual":
            self._set_step("fetch_error", cursor=2)
        elif self.step == "models":
            self.model_cursor = self.cursor
            self._set_step("manual" if self.manual_models else "protocol", cursor=self.protocol_idx)
        elif self.step in {"default", "switch"}:
            self._set_step("models", cursor=self.model_cursor)
        elif self.step == "confirm":
            if self.mode == "in_chat":
                self._set_step("switch", cursor=self.switch_idx)
            else:
                self._set_step("default", cursor=self.default_idx)

    def _cancel(self) -> None:
        self.exiting = True
        self._cancel_request()
        self.app.exit()

    def _finish_models(self) -> None:
        if self.step != "models":
            return
        if self.busy:
            self.error = "连接测试中，可按 Esc 返回或 Ctrl+C 取消"
            return
        rows = [r for r in self.rows if r.checked]
        if not rows:
            self.error = "没有勾选任何模型，请至少选择一个"
            return
        prev_default = self.specs[self.default_idx].name if self.specs else None
        prev_switch = self.specs[self.switch_idx - 1].name if self.switch_idx > 0 and self.specs else None
        self.provider_spec, self.specs = provider_and_model_specs(
            self.raw,
            self.provider_name,
            self.base_url,
            self.api_key,
            PROTOCOLS[self.protocol_idx],
            rows,
            env_path=self.env_path,
        )
        self.model_cursor = self.cursor
        if self.mode == "in_chat":
            self.switch_idx = next((i + 1 for i, s in enumerate(self.specs) if s.name == prev_switch), 0)
            self._set_step("switch", cursor=self.switch_idx)
        else:
            self.default_idx = next((i for i, s in enumerate(self.specs) if s.name == prev_default), 0)
            self._set_step("default", cursor=self.default_idx)

    def _move(self, offset: int) -> None:
        if self.step in TEXT_STEPS:
            return
        size = len(self._model_lines()) if self.step == "models" else len(self._options())
        if size:
            self.cursor = (self.cursor + offset) % size

    def _adjust(self, offset: int) -> None:
        if self.step != "models" or self.busy:
            return
        idx, kind = self._model_lines()[self.cursor]
        row = self.rows[idx]
        if kind == "reasoning":
            row.reasoning = REASONING_LEVELS[(REASONING_LEVELS.index(row.reasoning) + offset) % len(REASONING_LEVELS)]
        elif kind == "reasoning_content":
            row.reasoning_content = not row.reasoning_content
        else:
            return
        row.tested = None

    def _key_bindings(self) -> KeyBindings:
        kb = KeyBindings()
        text = Condition(lambda: self.step in TEXT_STEPS)

        @kb.add("enter", eager=True)
        def _enter(event):
            self._submit()

        @kb.add("escape", eager=True)
        def _escape(event):
            self._back()

        @kb.add("c-c", eager=True)
        @kb.add("c-d", eager=True)
        def _cancel(event):
            self._cancel()

        @kb.add("up", filter=~text, eager=True)
        def _up(event):
            self._move(-1)

        @kb.add("down", filter=~text, eager=True)
        def _down(event):
            self._move(1)

        @kb.add("left", filter=~text, eager=True)
        def _left(event):
            self._adjust(-1)

        @kb.add("right", filter=~text, eager=True)
        def _right(event):
            self._adjust(1)

        @kb.add("space", filter=~text, eager=True)
        def _space(event):
            if self.step == "models" and not self.busy:
                idx, kind = self._model_lines()[self.cursor]
                if kind == "model":
                    self.rows[idx].checked = not self.rows[idx].checked
                    self.error = ""

        @kb.add("tab", eager=True)
        def _tab(event):
            self._finish_models()

        return kb
