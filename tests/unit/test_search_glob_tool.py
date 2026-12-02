"""glob 工具（需求文档第 4.5 节、第 9 节 glob 一行）。匹配函数本身的语义见 test_search_glob.py。"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from mimir.tools import build_tools
from mimir.tools._common import ToolResult
from mimir.tools.context import ToolContext
from mimir.tools.search import MAX_BRACE_EXPANSIONS, build_search_tools

RG = shutil.which("rg")
GIT = shutil.which("git")
needs_rg = pytest.mark.skipif(RG is None, reason="PATH 里没有 rg（CI 的 Ubuntu 任务会装上）")
needs_git = pytest.mark.skipif(GIT is None, reason="没有安装 git")


@pytest.fixture(autouse=True)
def isolated_git(monkeypatch, tmp_path):
    """git 不读本机的全局 / 系统配置，也不向 tmp_path 以上查找仓库。"""
    empty = tmp_path / "empty-gitconfig"
    empty.write_text("")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    monkeypatch.delenv("RIPGREP_CONFIG_PATH", raising=False)


def make(root: Path, files: dict[str, str], *, base_mtime: int = 1_700_000_000) -> None:
    """建文件；按字典顺序依次设置递增的 mtime（越靠后越新），方便断言排序。"""
    for i, (rel, text) in enumerate(files.items()):
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        os.utime(p, (base_mtime + i * 10, base_mtime + i * 10))


def glob_tool(tools_config, rg_path=None):
    ctx = ToolContext(rg_path=Path(rg_path) if rg_path else None)
    return {t.name: t for t in build_search_tools(tools_config, ctx)}["glob"]


def run(tool, **args) -> str:
    out = tool.invoke(args)
    assert not (isinstance(out, ToolResult) and out.is_error), out
    return out.text if isinstance(out, ToolResult) else out


def run_error(tool, **args) -> str:
    out = tool.invoke(args)
    assert isinstance(out, ToolResult) and out.is_error, out
    assert out.text.startswith("错误：")
    return out.text


TREE = {
    "old.py": "",
    "mimir/tools/test_x.py": "",
    "mimir/a.py": "",
    "conf.yaml": "",
    "conf.yml": "",
    "docs/readme.md": "",
    "mimir/tools/search.py": "",   # 最新
}


@pytest.fixture
def tree(workspace):
    make(workspace, TREE)
    return workspace


def test_recursive_double_star_sorted_by_mtime(tools_config, tree):
    out = run(glob_tool(tools_config), pattern="**/*.py")
    assert out.splitlines() == ["mimir/tools/search.py", "mimir/a.py", "mimir/tools/test_x.py", "old.py"]


def test_single_star_only_top_level(tools_config, tree):
    """*.py 只匹配 path 这一层（需求文档第 4.5 节，2026-12-01 确定）。"""
    assert run(glob_tool(tools_config), pattern="*.py").splitlines() == ["old.py"]


def test_braces(tools_config, tree):
    assert run(glob_tool(tools_config), pattern="*.{yaml,yml}").splitlines() == ["conf.yml", "conf.yaml"]


def test_middle_double_star(tools_config, tree):
    assert run(glob_tool(tools_config), pattern="mimir/**/test_*.py").splitlines() == ["mimir/tools/test_x.py"]


def test_path_subdirectory(tools_config, tree):
    """pattern 相对 path 匹配，输出仍是相对工作目录的路径。"""
    out = run(glob_tool(tools_config), pattern="*.py", path="mimir/tools")
    assert out.splitlines() == ["mimir/tools/search.py", "mimir/tools/test_x.py"]


def test_backslash_pattern(tools_config, tree):
    """Windows 上模型写的反斜杠路径当作 / 处理。"""
    out = run(glob_tool(tools_config), pattern="mimir\\tools\\*.py")
    assert out.splitlines() == ["mimir/tools/search.py", "mimir/tools/test_x.py"]


def test_max_results_note(tools_config, tree):
    out = run(glob_tool(tools_config), pattern="**/*", max_results=2).splitlines()
    assert out[:2] == ["mimir/tools/search.py", "docs/readme.md"]
    assert "共 7 个结果" in out[2] and "只显示最近修改的 2 个" in out[2] and "缩小 pattern 或 path" in out[2]


def test_no_match(tools_config, tree):
    out = run(glob_tool(tools_config), pattern="**/*.rs")
    assert "没有找到" in out and "**/*.rs" in out


def test_errors(tools_config, tree):
    tool = glob_tool(tools_config)
    assert "超出工作目录" in run_error(tool, pattern="*", path="..")
    assert "不是目录" in run_error(tool, pattern="*", path="old.py")
    assert "不是目录" in run_error(tool, pattern="*", path="nope")
    assert "pattern 不能为空" in run_error(tool, pattern="  ")


def test_brace_explosion_is_expected_failure(tools_config, tree):
    pattern = "{a,b}" * (MAX_BRACE_EXPANSIONS.bit_length() + 1)
    assert "花括号" in run_error(glob_tool(tools_config), pattern=pattern)


def test_skip_git_dir_and_includes_hidden(tools_config, workspace):
    make(workspace, {".git/config": "", ".env": "", "a.txt": ""})
    assert sorted(run(glob_tool(tools_config), pattern="**/*").splitlines()) == [".env", "a.txt"]


def test_timeout_is_expected_failure(tools_config, tree, monkeypatch):
    def boom(*a, **kw):
        raise subprocess.TimeoutExpired("rg", 30)
    monkeypatch.setattr("mimir.tools.search.list_files", boom)
    assert "超时" in run_error(glob_tool(tools_config), pattern="**/*")


def test_metadata_and_registered(tools_config):
    tools = {t.name: t for t in build_tools(tools_config)}
    assert tools["glob"].metadata["read_only"] is True
    assert tools["glob"].metadata["approval_default"] is False


# ---------- gitignore 与三种后端 ----------

def _git_init(root: Path) -> None:
    subprocess.run(["git", "init", "-q"], cwd=root, check=True, capture_output=True)


@needs_git
def test_gitignore_respected_git_backend(tools_config, workspace):
    make(workspace, {".gitignore": "build/\n*.log\n", "a.py": "", "build/out.py": "", "x.log": ""})
    _git_init(workspace)
    out = run(glob_tool(tools_config), pattern="**/*").splitlines()
    assert sorted(out) == [".gitignore", "a.py"]


@needs_rg
def test_gitignore_respected_rg_backend(tools_config, workspace):
    make(workspace, {".gitignore": "build/\n*.log\n", "a.py": "", "build/out.py": "", "x.log": ""})
    _git_init(workspace)   # rg 只在 git 仓库里认 .gitignore
    out = run(glob_tool(tools_config, RG), pattern="**/*").splitlines()
    assert sorted(out) == [".gitignore", "a.py"]


@pytest.mark.parametrize("backend", [
    pytest.param("rg", marks=needs_rg),
    pytest.param("git", marks=needs_git),
    "walk",
])
def test_three_backends_same_output(tools_config, workspace, backend):
    """三种后端给出的结果（含排序）逐字一致；数据里不放 .gitignore（os.walk 后端不认它）。"""
    make(workspace, {"a.py": "", "sub/b.py": "", "sub/deep/c.py": "", "中 文/名 字.py": "", ".hidden/d.py": "",
                     "e.md": ""})
    if backend in ("rg", "git"):
        _git_init(workspace)
    tool = glob_tool(tools_config, RG if backend == "rg" else None)
    out = run(tool, pattern="**/*.py")
    assert out.splitlines() == [".hidden/d.py", "中 文/名 字.py", "sub/deep/c.py", "sub/b.py", "a.py"]
