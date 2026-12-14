"""公共 fixture。所有测试离线运行：不访问网络，不读取真实的 .env。"""
from __future__ import annotations

import os

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from mimir.approval import ApprovalPolicy
from mimir.config import ToolsConfig
from mimir.graph import build_agent_graph

SYSTEM_PROMPT = "你是测试助手。"


@pytest.fixture(scope="session", autouse=True)
def _windows_basetemp_acl(tmp_path_factory):
    """Windows 提权环境下 Python 3.12+ 的 os.mkdir(0o700) 会关闭 DACL 继承并仅授权
    SYSTEM / Administrators / OWNER RIGHTS（Owner 为 Administrators）。PowerShell 7 启动时
    会沿父目录规范化路径，需对 pytest-of-* 与 basetemp 一并授予当前用户权限。"""
    if os.name == "nt":
        from mimir.sandbox.windows import grant_current_user_directory_access

        basetemp = tmp_path_factory.getbasetemp()
        if basetemp.parent.name.startswith("pytest-of-"):
            grant_current_user_directory_access(basetemp.parent)
        grant_current_user_directory_access(basetemp)


@pytest.fixture(autouse=True)
def _windows_tmp_acl(tmp_path):
    """pytest 创建每个用例的 tmp_path 时也会传 0o700（关闭继承），需显式授予当前用户可继承权限。"""
    if os.name == "nt":
        from mimir.sandbox.windows import grant_current_user_directory_access

        grant_current_user_directory_access(tmp_path)


@pytest.fixture(autouse=True)
def no_env_files(monkeypatch):
    """不加载任何 .env，避免读到本机的真实密钥。"""
    monkeypatch.setattr("mimir.config.load_env_files", lambda: [])


@pytest.fixture(autouse=True)
def mimir_home(tmp_path, monkeypatch):
    """MIMIR_HOME 指向临时目录，测试不会读写本机的 ~/.mimir。"""
    home = tmp_path / "mimir_home"
    monkeypatch.setenv("MIMIR_HOME", str(home))
    return home


@pytest.fixture(autouse=True)
def user_home(tmp_path, monkeypatch):
    """隔离 ~/.agents/skills 扫描目录，测试不会读取本机真实的 ~/.agents/skills。"""
    home = tmp_path / "user_home"
    monkeypatch.setattr("mimir.skills.user_home", lambda: home.resolve())
    return home


@pytest.fixture
def workspace(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    return ws


@pytest.fixture
def tools_config(workspace):
    return ToolsConfig(workspace=workspace, max_output_chars=8000, shell_timeout=10)


@pytest.fixture
def make_graph():
    """用假模型构造完整的图：make_graph(model, tools=[...], approval=..., **build_agent_graph 的其他参数)。"""

    def factory(model, *, tools=(), approval=None, checkpointer=None, system_prompt=SYSTEM_PROMPT, **kwargs):
        kwargs.setdefault("max_stream_retries", 5)
        return build_agent_graph(
            llm=model,
            tools=list(tools),
            system_prompt=lambda: system_prompt,
            approval=approval or ApprovalPolicy([]),
            checkpointer=checkpointer or InMemorySaver(),
            profile="test",
            **kwargs,
        )

    return factory


def pytest_sessionstart(session):
    """CI 的环境完整性断言，防止可选依赖缺失导致专属测试静默跳过：

    - Ubuntu 任务设置 MIMIR_TEST_REQUIRE_RG=1：PATH 里必须有 rg；
    - Windows 任务设置 MIMIR_TEST_REQUIRE_GIT_BASH=1：必须检测到真实 Git Bash。
    """
    import os
    import shutil

    if os.environ.get("MIMIR_TEST_REQUIRE_RG") == "1" and shutil.which("rg") is None:
        pytest.exit("MIMIR_TEST_REQUIRE_RG=1，但 PATH 里找不到 rg：rg 后端的测试会被全部跳过。"
                    "请先安装 ripgrep（CI 里检查“安装 ripgrep”这一步）", returncode=1)

    if os.environ.get("MIMIR_TEST_REQUIRE_GIT_BASH") == "1":
        from mimir.tools.shell import detect_shell

        spec, _ = detect_shell("auto")
        if not spec.is_git_bash:
            pytest.exit(
                "MIMIR_TEST_REQUIRE_GIT_BASH=1，但未检测到 Git Bash"
                f"（当前退回：{spec.display_name} / {spec.executable}）："
                "Git Bash 工作目录保持与路径测试会被静默跳过。请检查 Windows runner 上的 Git for Windows",
                returncode=1,
            )
