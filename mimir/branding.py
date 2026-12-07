"""终端品牌头部与路径展示。"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from rich.cells import cell_len
from rich.table import Table
from rich.text import Text

LOGO = (
    "███╗   ███╗██╗███╗   ███╗██╗██████╗ ",
    "████╗ ████║██║████╗ ████║██║██╔══██╗",
    "██╔████╔██║██║██╔████╔██║██║██████╔╝",
    "██║╚██╔╝██║██║██║╚██╔╝██║██║██╔══██╗",
    "██║ ╚═╝ ██║██║██║ ╚═╝ ██║██║██║  ██║",
    "╚═╝     ╚═╝╚═╝╚═╝     ╚═╝╚═╝╚═╝  ╚═╝",
)
LOGO_COLORS = ("#00d7ff", "#00c3ff", "#00afff", "#009bff", "#0087ff", "#0073ff")
LOGO_GAP = 3
INFO_MUTED = "#5f87af"


def short_path(p: Any) -> str:
    """用户目录下的路径缩写成 ~ 开头。"""
    p = Path(p)
    try:
        rel = p.resolve().relative_to(Path.home().resolve())
    except (ValueError, OSError):
        return str(p)
    return "~" if rel == Path(".") else str(Path("~") / rel)


def banner_renderable(name: str, version: str, model: str, reasoning: str, workspace: str,
                      *, width: int, unicode: bool = True) -> Any:
    """青蓝 Logo、版本、模型和工作目录；窄窗口只显示文字，配置时省略模型行。"""
    c1, c2, c3 = LOGO_COLORS[1:4]
    info = Text.assemble((name, f"bold {c1}"), (f" v{version}", INFO_MUTED), "\n")
    if model:
        info.append(model, c2)
        info.append(f" · 推理 {reasoning}\n", INFO_MUTED)
    info.append(workspace, c3)
    info_width = max(cell_len(line) for line in info.plain.split("\n"))
    logo_width = max(cell_len(line) for line in LOGO)
    if not unicode or width < logo_width + LOGO_GAP + info_width:
        return info
    logo = Text()
    for i, (line, color) in enumerate(zip(LOGO, LOGO_COLORS, strict=True)):
        logo.append(("\n" if i else "") + line, style=f"bold {color}")
    grid = Table.grid(padding=(0, LOGO_GAP))
    grid.add_column(no_wrap=True)
    grid.add_column(vertical="middle", no_wrap=True)
    grid.add_row(logo, info)
    return grid
