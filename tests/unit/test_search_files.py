"""文件列表 list_files 的三种后端（rg / git / os.walk）和 ignored_dirs（需求文档第 4.5、4.8、9 节）。"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from mimir.tools import search
from mimir.tools.search import (
    _list_files_git,
    _list_files_rg,
    _list_files_walk,
    ignored_dirs,
    list_files,
)

RG = shutil.which("rg")
GIT = shutil.which("git")
needs_rg = pytest.mark.skipif(RG is None, reason="PATH 里没有 rg（CI 的 Ubuntu 任务会装上）")
needs_git = pytest.mark.skipif(GIT is None, reason="没有安装 git")


@pytest.fixture(autouse=True)
def isolated_git(monkeypatch, tmp_path):
    """git 不读本机的全局 / 系统配置（core.excludesFile 之类会改变结果），也不向 tmp_path 以上查找仓库。"""
    empty = tmp_path / "empty-gitconfig"
    empty.write_text("")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    monkeypatch.delenv("RIPGREP_CONFIG_PATH", raising=False)


def make(root, files):
    for rel, text in files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")


def git(root, *args):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def rels(root, paths):
    return [p.relative_to(root).as_posix() for p in paths]


# 不放 .gitignore、不放 SKIP_DIRS 里的目录（.git 除外）：三种后端在这样的数据上结果必须一致
CONSISTENT_TREE = {
    "a.py": "a\n",
    "b.md": "b\n",
    ".env": "x\n",
    ".hidden/h.txt": "h\n",
    "sub/c.py": "c\n",
    "sub/deep/d.txt": "d\n",
    "中 文/名 字.txt": "z\n",
    "with space/e f.py": "e\n",
}
CONSISTENT_EXPECTED = sorted(CONSISTENT_TREE)


# ---------- os.walk ----------

def test_walk_skips_skip_dirs_and_includes_hidden(workspace):
    make(workspace, {**CONSISTENT_TREE, "node_modules/y.js": "y\n", ".git/HEAD": "ref\n",
                     "sub/__pycache__/c.pyc": "x\n"})
    out = _list_files_walk(workspace, workspace)
    assert rels(workspace, out) == CONSISTENT_EXPECTED
    assert all(p.is_absolute() for p in out)


def test_walk_does_not_read_gitignore(workspace):
    make(workspace, {".gitignore": "build/\n", "build/x.txt": "x\n", "a.py": "a\n"})
    assert rels(workspace, _list_files_walk(workspace, workspace)) == [".gitignore", "a.py", "build/x.txt"]


def test_walk_sub_directory(workspace):
    make(workspace, CONSISTENT_TREE)
    out = _list_files_walk(workspace, workspace / "sub")
    assert rels(workspace, out) == ["sub/c.py", "sub/deep/d.txt"]


def test_walk_explicit_skip_dir_as_sub(workspace):
    """SKIP_DIRS 只裁剪下面的子目录：明确指定在 node_modules 里找时照常列出。"""
    make(workspace, {"node_modules/pkg/i.js": "x\n"})
    assert rels(workspace, _list_files_walk(workspace, workspace / "node_modules")) == ["node_modules/pkg/i.js"]


# ---------- 三种后端一致 ----------

BACKENDS = [pytest.param("walk", id="walk"), pytest.param("git", id="git", marks=needs_git),
            pytest.param("rg", id="rg", marks=needs_rg)]


def _run_backend(name, root, sub):
    if name == "walk":
        return _list_files_walk(root, sub)
    if name == "git":
        return _list_files_git(root, sub, timeout=30)
    return _list_files_rg(Path(RG), root, sub, timeout=30)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("sub", [".", "sub", "中 文"])
def test_backends_consistent(workspace, backend, sub):
    """测试数据里不放 .gitignore 规则：rg / git / os.walk 三种后端结果逐项一致（需求文档第 9 节）。"""
    make(workspace, CONSISTENT_TREE)
    if GIT:
        git(workspace, "init", "-q")  # 有 .git 目录：三种后端都要跳过它
        git(workspace, "add", "a.py", "sub/c.py")  # 一部分已跟踪、一部分未跟踪
    target = (workspace / sub).resolve()
    expected = [r for r in CONSISTENT_EXPECTED if sub == "." or r.startswith(sub + "/")]
    out = _run_backend(backend, workspace, target)
    assert rels(workspace, out) == expected
    assert all(p.is_absolute() and p.is_file() for p in out)


# ---------- gitignore 生效（只对 rg / git 后端） ----------

IGNORE_TREE = {
    ".gitignore": "build/\n*.log\n",
    "keep.py": "k\n",
    "app.log": "l\n",
    "build/out.js": "o\n",
    "src/x.py": "x\n",
    "src/debug.log": "d\n",
}


@needs_git
def test_git_respects_gitignore(workspace):
    make(workspace, IGNORE_TREE)
    git(workspace, "init", "-q")
    assert rels(workspace, _list_files_git(workspace, workspace, timeout=30)) == [".gitignore", "keep.py", "src/x.py"]


@needs_rg
def test_rg_respects_gitignore(workspace):
    make(workspace, IGNORE_TREE)
    if GIT:
        git(workspace, "init", "-q")
    else:
        (workspace / ".git").mkdir()  # rg 只要看到 .git 目录就认为在 git 仓库里，会读 .gitignore
    out = _list_files_rg(Path(RG), workspace, workspace, timeout=30)
    assert rels(workspace, out) == [".gitignore", "keep.py", "src/x.py"]


@needs_git
def test_list_files_uses_git_when_no_rg(workspace):
    make(workspace, IGNORE_TREE)
    git(workspace, "init", "-q")
    out = list_files(workspace, workspace, rg_path=None)
    assert rels(workspace, out) == [".gitignore", "keep.py", "src/x.py"]


@needs_git
def test_list_files_respect_gitignore_false_uses_walk(workspace):
    make(workspace, IGNORE_TREE)
    git(workspace, "init", "-q")
    out = list_files(workspace, workspace, rg_path=None, respect_gitignore=False)
    assert rels(workspace, out) == sorted(IGNORE_TREE)


def test_list_files_walk_outside_git(workspace):
    make(workspace, IGNORE_TREE)
    assert rels(workspace, list_files(workspace, workspace, rg_path=None)) == sorted(IGNORE_TREE)


# ---------- git 后端细节 ----------

@needs_git
def test_git_filters_deleted_tracked_files(workspace):
    """--cached 会列出已删除但仍在索引里的文件，要过滤掉。"""
    make(workspace, {"a.py": "a\n", "gone.py": "g\n"})
    git(workspace, "init", "-q")
    git(workspace, "add", "a.py", "gone.py")
    (workspace / "gone.py").unlink()
    assert rels(workspace, _list_files_git(workspace, workspace, timeout=30)) == ["a.py"]


@needs_git
def test_git_skips_nested_untracked_repo(workspace):
    """未跟踪的嵌套仓库被 --others 输出成以 / 结尾的目录，不能当成文件。"""
    make(workspace, {"a.py": "a\n", "nested/n.py": "n\n"})
    git(workspace, "init", "-q")
    git(workspace / "nested", "init", "-q")
    assert rels(workspace, _list_files_git(workspace, workspace, timeout=30)) == ["a.py"]


@needs_git
def test_git_non_ascii_paths(workspace):
    make(workspace, {"中 文/名 字.txt": "z\n", "é.py": "e\n"})
    git(workspace, "init", "-q")
    git(workspace, "add", ".")  # 已跟踪的中文路径：没有 -z 时会被转义成 "\344\270\255..."
    assert rels(workspace, _list_files_git(workspace, workspace, timeout=30)) == ["é.py", "中 文/名 字.txt"]


def test_git_returns_none_outside_repo(workspace):
    make(workspace, {"a.py": "a\n"})
    assert _list_files_git(workspace, workspace, timeout=30) is None


def test_git_returns_none_without_git(workspace, monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("git")
    monkeypatch.setattr(search.subprocess, "run", boom)
    assert _list_files_git(workspace, workspace, timeout=30) is None


# ---------- rg 后端失败 / 超时 ----------

def _fake_run(returncode, stdout=b"", stderr=b""):
    def run(argv, **kwargs):
        return subprocess.CompletedProcess(argv, returncode, stdout, stderr)
    return run


def test_rg_missing_falls_back(workspace, caplog):
    """配置的 rg 运行不了时退回下一个后端，并打警告。"""
    make(workspace, {"a.py": "a\n"})
    with caplog.at_level("WARNING", logger="mimir.tools.search"):
        out = list_files(workspace, workspace, rg_path=workspace / "no-such-rg.exe")
    assert rels(workspace, out) == ["a.py"]
    assert "ripgrep" in caplog.text


def test_rg_error_without_output_falls_back(workspace, monkeypatch):
    make(workspace, {"a.py": "a\n"})
    real_run = subprocess.run

    def run(argv, **kwargs):
        if "--files" in argv:
            return subprocess.CompletedProcess(argv, 2, b"", b"boom")
        return real_run(argv, **kwargs)
    monkeypatch.setattr(search.subprocess, "run", run)
    assert rels(workspace, list_files(workspace, workspace, rg_path=workspace / "rg")) == ["a.py"]


def test_rg_error_with_output_is_used(workspace, monkeypatch):
    """退出码 2 但有输出（通常是个别目录没有权限）：照常使用已列出的文件。"""
    monkeypatch.setattr(search.subprocess, "run", _fake_run(2, b"b.py\0a.py\0", b"permission denied"))
    out = _list_files_rg(workspace / "rg", workspace, workspace, timeout=30)
    assert rels(workspace, out) == ["a.py", "b.py"]


def test_rg_no_files_exit_1(workspace, monkeypatch):
    monkeypatch.setattr(search.subprocess, "run", _fake_run(1))
    assert _list_files_rg(workspace / "rg", workspace, workspace, timeout=30) == []


def test_rg_output_deduplicated_and_sorted(workspace, monkeypatch):
    monkeypatch.setattr(search.subprocess, "run", _fake_run(0, b"z/b.py\0a.py\0z/a.py\0a.py\0"))
    out = _list_files_rg(workspace / "rg", workspace, workspace, timeout=30)
    assert rels(workspace, out) == ["a.py", "z/a.py", "z/b.py"]


def test_rg_sub_paths_joined_to_sub(workspace, monkeypatch):
    """rg 在 sub 目录下运行，输出相对 sub 的路径；返回值要拼回 sub。"""
    monkeypatch.setattr(search.subprocess, "run", _fake_run(0, b"c.py\0"))
    out = _list_files_rg(workspace / "rg", workspace, workspace / "sub", timeout=30)
    assert out == [workspace / "sub" / "c.py"]


def test_timeout_propagates(workspace, monkeypatch):
    def run(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, kwargs.get("timeout"))
    monkeypatch.setattr(search.subprocess, "run", run)
    with pytest.raises(subprocess.TimeoutExpired):
        list_files(workspace, workspace, rg_path=workspace / "rg", timeout=1)


# ---------- ignored_dirs ----------

@needs_git
def test_ignored_dirs_in_git_repo(workspace):
    make(workspace, {".gitignore": "build/\ndist\n*.log\n", "build/a.js": "a\n", "dist/b.js": "b\n",
                     "logs/x.log": "x\n", "src/m.py": "m\n", "中 文/f.txt": "f\n"})
    (workspace / "empty").mkdir()
    git(workspace, "init", "-q")
    dirs = [workspace / n for n in ("build", "dist", "logs", "src", "empty", "中 文", ".git")]
    assert ignored_dirs(workspace, dirs) == {workspace / "build", workspace / "dist"}


@needs_git
def test_ignored_dirs_empty_dir_not_marked(workspace):
    """空目录不会被误标成已忽略（不能用“文件列表里没有它下面的文件”来推断）。"""
    make(workspace, {"a.py": "a\n"})
    (workspace / "empty").mkdir()
    git(workspace, "init", "-q")
    assert ignored_dirs(workspace, [workspace / "empty"]) == set()


@needs_git
def test_ignored_dirs_nested(workspace):
    make(workspace, {".gitignore": "out/\n", "pkg/out/x.js": "x\n", "pkg/src/y.py": "y\n"})
    git(workspace, "init", "-q")
    dirs = [workspace / "pkg" / "out", workspace / "pkg" / "src"]
    assert ignored_dirs(workspace, dirs) == {workspace / "pkg" / "out"}


@needs_git
def test_ignored_dirs_skips_outside_root_and_root(workspace, tmp_path):
    make(workspace, {".gitignore": "*\n"})
    git(workspace, "init", "-q")
    outside = tmp_path / "outside"
    outside.mkdir()
    assert ignored_dirs(workspace, [outside, workspace]) == set()


def test_ignored_dirs_not_a_repo(workspace):
    make(workspace, {".gitignore": "build/\n", "build/a.js": "a\n"})
    assert ignored_dirs(workspace, [workspace / "build"]) == set()


def test_ignored_dirs_without_git(workspace, monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError("git")
    monkeypatch.setattr(search.subprocess, "run", boom)
    assert ignored_dirs(workspace, [workspace / "build"]) == set()


def test_ignored_dirs_timeout_means_no_marks(workspace, monkeypatch):
    def run(argv, **kwargs):
        raise subprocess.TimeoutExpired(argv, 1)
    monkeypatch.setattr(search.subprocess, "run", run)
    assert ignored_dirs(workspace, [workspace / "build"]) == set()


def test_ignored_dirs_no_dirs_skips_git(workspace, monkeypatch):
    def run(*a, **k):
        raise AssertionError("没有要判断的目录时不应启动 git")
    monkeypatch.setattr(search.subprocess, "run", run)
    assert ignored_dirs(workspace, []) == set()
