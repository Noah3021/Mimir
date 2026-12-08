"""工具注册。新增工具：在对应模块的 build_* 函数中添加，或新建模块并在这里汇总。"""
from __future__ import annotations

from langchain_core.tools import BaseTool

from ..config import ToolsConfig
from .basic import build_basic_tools
from .collaboration import build_collaboration_tools
from .context import ToolContext
from .filesystem import build_filesystem_tools
from .search import build_search_tools, find_ripgrep
from .shell import build_shell_tools
from .web import build_web_tools


def build_tools(
    cfg: ToolsConfig,
    ctx: ToolContext | None = None,
    *,
    reuse_probes: bool = False,
) -> list[BaseTool]:
    # 不传 ctx 时（测试里常见）也新建一份共享给所有工具，保证 FileTracker 等检查照常生效
    if ctx is None:
        ctx = ToolContext()
    # ripgrep 只查找一次：工具描述和后端选择在 AgentRuntime 的生命周期内都不变
    if not reuse_probes:
        ctx.rg_path = find_ripgrep(cfg.search_ripgrep)
    extra_read_dirs = (cfg.shell_output_dir,) if cfg.shell_output_dir is not None else ()
    tools: list[BaseTool] = [
        *build_basic_tools(),
        *build_filesystem_tools(cfg, ctx, extra_read_dirs=extra_read_dirs),
        *build_search_tools(cfg, ctx, extra_read_dirs=extra_read_dirs),
        *build_shell_tools(cfg, ctx),
        *build_collaboration_tools(),
        *build_web_tools(cfg, ctx),
    ]
    disabled = set(cfg.disabled)
    return [t for t in tools if t.name not in disabled]
