"""list_directory 的 depth / respect_gitignore（需求文档第 4.8 节）。"""
from __future__ import annotations

import os
import shutil
import subprocess
from datetime import datetime

import pytest

from mimir.tools._common import ToolResult
from mimir.tools.filesystem import _human_size, build_filesystem_tools

needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="没有安装 git")


@pytest.fixture(autouse=True)
def isolated_git(monkeypatch, tmp_path):
    """git 不读本机的全局 / 系统配置，也不向 tmp_path 以上查找仓库。"""
    empty = tmp_path / "empty-gitconfig"
    empty.write_text("")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))


@pytest.fixture
def ls(tools_config):
    tools_config.max_output_chars = 100_000  # 300 项的输出超过默认的 8000 字符，这里只测条目本身
    tool = {t.name: t for t in build_filesystem_tools(tools_config)}["list_directory"]

    def call(**args):
        out = tool.invoke(args)
        return out.text if isinstance(out, ToolResult) else out
    return call


def make(root, files):
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")


def git_init(root):
    subprocess.run(["git", "init", "-q"], cwd=root, check=True, capture_output=True)


def body(out):
    """去掉表头，只留条目行。"""
    return out.splitlines()[1:]


def names(out):
    """每行去掉大小 / 时间，只留缩进 + 类型 + 名字，便于断言树的形状。"""
    result = []
    for line in body(out):
        stripped = line.lstrip(" ")
        indent = line[: len(line) - len(stripped)]
        if stripped.startswith(("[D] ", "[F] ")) and "（已被 .gitignore 忽略）" not in stripped:
            stripped = stripped.split("  ")[0]
        result.append(indent + stripped)
    return result


def _old_list_directory(d, show_hidden=False):
    """阶段 2 之前 list_directory 的实现（照抄，d 固定是工作目录本身），用来确认 depth=1 时输出完全不变。"""
    entries = [e for e in d.iterdir() if show_hidden or not e.name.startswith(".")]
    entries.sort(key=lambda e: (not e.is_dir(), e.name.lower()))
    lines = [f"目录 .（共 {len(entries)} 项）"]
    for e in entries[:300]:
        st = e.stat()
        mtime = datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M")
        if e.is_dir():
            lines.append(f"[D] {e.name}/  {mtime}")
        else:
            lines.append(f"[F] {e.name}  {_human_size(st.st_size)}  {mtime}")
    if len(entries) > 300:
        lines.append("...（仅显示前 300 项）")
    return "\n".join(lines)


TREE = {
    "a.py": "a\n",
    "b.md": "bb\n",
    ".env": "x\n",
    "sub/c.py": "c\n",
    "sub/.hidden.txt": "h\n",
    "sub/inner/d.py": "d\n",
    "sub/inner/deeper/e.py": "e\n",
    "node_modules/pkg/i.js": "i\n",
}


# ---------- depth=1：和以前完全一样 ----------

@pytest.mark.parametrize("show_hidden", [False, True])
def test_depth_1_output_unchanged(ls, workspace, show_hidden):
    make(workspace, TREE)
    assert ls(show_hidden=show_hidden) == _old_list_directory(workspace, show_hidden)
    assert ls(show_hidden=show_hidden, depth=1) == _old_list_directory(workspace, show_hidden)


def test_depth_1_over_300_unchanged(ls, workspace):
    for i in range(305):
        (workspace / f"f{i:03d}.txt").write_text("x")
    out = ls()
    assert out == _old_list_directory(workspace)
    assert out.endswith("...（仅显示前 300 项）")


# ---------- depth > 1 ----------

def test_depth_2_tree(ls, workspace):
    make(workspace, TREE)
    assert names(ls(depth=2)) == [
        "[D] node_modules/",       # SKIP_DIRS 照旧显示，但不展开
        "[D] sub/",
        "  [D] inner/",
        "  [F] c.py",
        "[F] a.py",
        "[F] b.md",
    ]


def test_depth_3_tree(ls, workspace):
    make(workspace, TREE)
    assert names(ls(depth=3)) == [
        "[D] node_modules/",
        "[D] sub/",
        "  [D] inner/",
        "    [D] deeper/",
        "    [F] d.py",
        "  [F] c.py",
        "[F] a.py",
        "[F] b.md",
    ]


def test_depth_clamped(ls, workspace):
    make(workspace, TREE)
    assert ls(depth=10) == ls(depth=3)
    assert ls(depth=0) == ls(depth=1)
    assert ls(depth=-5) == ls(depth=1)


def test_depth_show_hidden_applies_to_all_levels(ls, workspace):
    make(workspace, TREE)
    (workspace / ".git").mkdir()
    (workspace / ".git" / "HEAD").write_text("ref")
    out = names(ls(depth=2, show_hidden=True, respect_gitignore=False))
    assert "  [F] .hidden.txt" in out and "[F] .env" in out
    assert "[D] .git/" in out and "  [F] HEAD" not in out  # .git 在 SKIP_DIRS 里，不展开


def test_depth_limit_300_breadth_first(ls, workspace):
    """总数 300 项按层分配：先保证本层完整，不让第一个大目录占满名额；超出的在对应目录下注明。"""
    for d in range(5):
        for i in range(100):
            make(workspace, {f"d{d}/f{i:03d}.txt": "x"})
    lines = body(ls(depth=2))
    entries = [line for line in lines if line.lstrip().startswith(("[D]", "[F]"))]
    assert len(entries) == 300
    assert [line for line in lines if not line.startswith(" ")] == [line for line in lines if line.startswith("[D]")]
    assert lines.count("  …（还有 5 项）") == 1        # d2 显示 95 项
    assert lines.count("  …（还有 100 项）") == 2      # d3、d4 一项都没显示
    i_d2 = lines.index(next(line for line in lines if line.startswith("[D] d2/")))
    i_d3 = lines.index(next(line for line in lines if line.startswith("[D] d3/")))
    assert lines[i_d3 - 1] == "  …（还有 5 项）" and i_d3 - i_d2 == 97
    assert lines[i_d3 + 1] == "  …（还有 100 项）"


def test_depth_top_level_over_300(ls, workspace):
    for i in range(305):
        (workspace / f"f{i:03d}.txt").write_text("x")
    out = ls(depth=2)
    assert out.endswith("\n…（还有 5 项）")
    assert "仅显示前 300 项" not in out


def test_depth_empty_subdir(ls, workspace):
    (workspace / "empty").mkdir()
    assert names(ls(depth=3)) == ["[D] empty/"]


def test_depth_on_subdirectory(ls, workspace):
    make(workspace, TREE)
    out = ls(path="sub", depth=2)
    assert out.splitlines()[0] == "目录 sub（共 2 项）"
    assert names(out) == ["[D] inner/", "  [D] deeper/", "  [F] d.py", "[F] c.py"]


def test_depth_non_ascii(ls, workspace):
    make(workspace, {"中 文/名 字.txt": "z"})
    assert names(ls(depth=2)) == ["[D] 中 文/", "  [F] 名 字.txt"]


def test_symlink_dir_not_expanded(ls, workspace, tmp_path):
    outside = tmp_path / "outside"
    make(outside, {"secret.txt": "s"})
    try:
        os.symlink(outside, workspace / "link", target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("当前环境不能创建目录符号链接")
    out = names(ls(depth=2))
    assert out == ["[D] link/"]


# ---------- respect_gitignore ----------

GIT_TREE = {
    ".gitignore": "build/\npkg/out/\n*.log\n",
    "build/bundle.js": "b",
    "pkg/out/x.js": "x",
    "pkg/src/y.py": "y",
    "logs/app.log": "l",
    "keep.py": "k",
}


@needs_git
def test_gitignored_dir_marked_depth_1(ls, workspace):
    make(workspace, GIT_TREE)
    git_init(workspace)
    lines = body(ls())
    assert "[D] build/  （已被 .gitignore 忽略）" in lines
    assert any(line.startswith("[D] logs/  ") and "忽略" not in line for line in lines)  # 只有内容被忽略
    assert any(line.startswith("[D] pkg/  ") and "忽略" not in line for line in lines)


@needs_git
def test_gitignored_dir_not_expanded(ls, workspace):
    make(workspace, GIT_TREE)
    (workspace / "empty").mkdir()
    git_init(workspace)
    assert names(ls(depth=3)) == [
        "[D] build/  （已被 .gitignore 忽略）",
        "[D] empty/",               # 空目录不会被误标
        "[D] logs/",
        "  [F] app.log",           # 只标目录，被忽略的文件照常列出
        "[D] pkg/",
        "  [D] out/  （已被 .gitignore 忽略）",
        "  [D] src/",
        "    [F] y.py",
        "[F] keep.py",
    ]


@needs_git
def test_respect_gitignore_false(ls, workspace):
    make(workspace, GIT_TREE)
    git_init(workspace)
    out = names(ls(depth=2, respect_gitignore=False))
    assert "[D] build/" in out and "  [F] bundle.js" in out
    assert "忽略" not in ls(depth=2, respect_gitignore=False)


def test_not_git_repo_no_marks(ls, workspace):
    """不是 git 仓库时不标注、正常展开，即使目录里有 .gitignore 文件。"""
    make(workspace, GIT_TREE)
    out = ls(depth=2)
    assert "忽略" not in out
    assert "  [F] bundle.js" in names(out)


@needs_git
def test_gitignored_dir_inside_subpath(ls, workspace):
    """list_directory 的 path 是子目录时，按工作区仓库的 .gitignore 判断。"""
    make(workspace, GIT_TREE)
    git_init(workspace)
    assert names(ls(path="pkg")) == ["[D] out/  （已被 .gitignore 忽略）", "[D] src/"]


def test_unreadable_subdir_not_expanded(ls, workspace, monkeypatch):
    """子目录读不了（没有权限）时只显示这一行、不展开，不让整个调用失败。"""
    from pathlib import Path
    make(workspace, {"locked/x.txt": "x", "ok/y.txt": "y"})
    real_iterdir = Path.iterdir

    def iterdir(self):
        if self.name == "locked":
            raise PermissionError("denied")
        return real_iterdir(self)
    monkeypatch.setattr(Path, "iterdir", iterdir)
    assert names(ls(depth=2)) == ["[D] locked/", "[D] ok/", "  [F] y.txt"]
