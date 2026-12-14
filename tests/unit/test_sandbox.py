"""Shell 沙箱的分层策略与失败诊断。"""
from __future__ import annotations

import io
from unittest.mock import Mock

import pytest
import yaml
from rich.console import Console

from mimir.onboarding import check_sandbox, run_doctor
from mimir.permissions import (
    PermissionEngine,
    load_permissions_settings,
    local_settings_path,
    project_settings_path,
    user_settings_path,
)
from mimir.sandbox import LinuxSandboxBackend, MacOSSandboxBackend, SandboxBackend, SandboxDenial, SandboxPolicy
from mimir.sandbox.status import sandbox_status


def _write_settings(path, sandbox, **sections):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"sandbox": sandbox, **sections}), encoding="utf-8")


def test_default_policy(workspace):
    engine = PermissionEngine.from_workspace(workspace)
    policy = engine.sandbox_policy
    assert policy.mode == "workspace-write"
    assert policy.network is False
    assert policy.extra_write_dirs == policy.extra_read_dirs == ()
    assert engine.warnings == ()


def test_user_can_disable_sandbox_and_lower_layers_can_restrict_it(workspace, mimir_home):
    _write_settings(user_settings_path(mimir_home), {"mode": "danger-full-access", "network": True})
    initial = PermissionEngine.from_workspace(workspace)
    _write_settings(project_settings_path(workspace), {"mode": "workspace-write", "network": False})
    _write_settings(local_settings_path(workspace), {"mode": "read-only", "network": True})

    updated = PermissionEngine.from_workspace(workspace)
    assert initial.sandbox_policy == SandboxPolicy(mode="danger-full-access", network=True)
    assert updated.sandbox_policy == SandboxPolicy(mode="read-only")
    assert len(updated.warnings) == 1
    assert "settings.local.yaml" in updated.warnings[0] and "sandbox.network" in updated.warnings[0]


@pytest.mark.parametrize("settings_path", [project_settings_path, local_settings_path])
def test_workspace_settings_cannot_expand_default_access(workspace, settings_path):
    path = settings_path(workspace)
    _write_settings(path, {
        "mode": "danger-full-access",
        "network": True,
        "extra_write_dirs": ["../cache"],
        "extra_read_dirs": ["../docs"],
    })
    settings = load_permissions_settings(workspace)
    assert settings.sandbox == SandboxPolicy()
    assert len(settings.warnings) == 4
    assert all(str(path) in warning for warning in settings.warnings)


def test_read_only_disables_extra_writes_and_cannot_be_relaxed(workspace, mimir_home):
    _write_settings(user_settings_path(mimir_home), {"mode": "read-only", "extra_write_dirs": ["../cache"]})
    _write_settings(project_settings_path(workspace), {"mode": "workspace-write"})
    _write_settings(local_settings_path(workspace), {"mode": "danger-full-access"})
    settings = load_permissions_settings(workspace)
    assert settings.sandbox == SandboxPolicy(mode="read-only")
    assert len(settings.warnings) == 2
    assert all("sandbox.mode" in warning for warning in settings.warnings)


def test_directory_lists_can_narrow_and_clear_but_not_expand(workspace, mimir_home, tmp_path):
    cache = (tmp_path / "cache").resolve()
    docs = (tmp_path / "docs").resolve()
    _write_settings(user_settings_path(mimir_home), {
        "extra_write_dirs": ["../cache", str(cache)],
        "extra_read_dirs": [str(docs)],
    })
    user = load_permissions_settings(workspace)
    assert user.sandbox.extra_write_dirs == (cache,)
    assert user.sandbox.extra_read_dirs == (docs,)

    _write_settings(project_settings_path(workspace), {"extra_write_dirs": ["../cache/build"]})
    _write_settings(local_settings_path(workspace), {
        "extra_write_dirs": ["../cache/build/pkg", "../cache/build/../other", "../cache/build2"],
        "extra_read_dirs": [],
    })
    settings = load_permissions_settings(workspace)
    assert settings.sandbox.extra_write_dirs == (cache / "build" / "pkg",)
    assert settings.sandbox.extra_read_dirs == ()
    assert len(settings.warnings) == 1 and "sandbox.extra_write_dirs" in settings.warnings[0]


def test_invalid_fields_keep_inherited_limits_and_valid_siblings(workspace, mimir_home):
    _write_settings(user_settings_path(mimir_home), {"mode": "read-only"})
    _write_settings(project_settings_path(workspace), ["invalid"])
    _write_settings(
        local_settings_path(workspace),
        {"mode": "unknown", "network": "false", "extra_write_dirs": "../cache", "extra_read_dirs": [""]},
        permissions={"deny": ["run_shell"]},
    )
    engine = PermissionEngine.from_workspace(workspace)
    assert engine.sandbox_policy == SandboxPolicy(mode="read-only")
    assert len(engine.warnings) == 5
    assert engine.evaluate("run_shell", {"command": "git status"}).decision == "deny"


def test_policy_rejects_invalid_mode_and_non_boolean_network():
    with pytest.raises(ValueError, match="sandbox.mode"):
        SandboxPolicy(mode="auto")
    with pytest.raises(ValueError, match="sandbox.network"):
        SandboxPolicy(network=1)


@pytest.mark.parametrize("kind, reason", [
    ("permission", "Permission denied"),
    ("permission", "Read-only file system"),
    ("permission", "Operation not permitted"),
    ("permission", "拒绝访问"),
    ("permission", "0xC0000022"),
    ("network", "Network is unreachable"),
    ("network", "Temporary failure in name resolution"),
    ("network", "Could not resolve host"),
    ("network", "DNS lookup failed"),
])
def test_diagnose_failure_preserves_matched_reason(kind, reason):
    assert SandboxBackend.diagnose_failure(1, f"error: {reason}\n") == SandboxDenial(kind, reason)


def test_diagnose_failure_ignores_success_and_unrelated_errors():
    assert SandboxBackend.diagnose_failure(0, "Permission denied") is None
    assert SandboxBackend.diagnose_failure(1, "No such file or directory") is None
    assert SandboxBackend.diagnose_failure(2, "") is None


def test_doctor_uses_project_and_local_sandbox_settings(tools_config, workspace, mimir_home, monkeypatch):
    backend = Mock(spec=MacOSSandboxBackend, name="macOS")
    backend.name = "sandbox-exec"
    backend.available.return_value = (True, "Seatbelt")
    monkeypatch.setattr("mimir.sandbox.status.detect_sandbox_backend", lambda: backend)
    _write_settings(user_settings_path(mimir_home), {"network": True})
    _write_settings(project_settings_path(workspace), {"mode": "read-only"})
    assert "允许联网" in check_sandbox(tools_config)[1]
    _write_settings(local_settings_path(workspace), {"network": False})
    status, detail, count = check_sandbox(tools_config)
    assert (status, count) == ("✓", 0)
    assert "read-only" in detail and "sandbox-exec" in detail and "断网" in detail
    tools_config.disabled = ["run_shell"]
    assert check_sandbox(tools_config) == ("·", "run_shell 已禁用", 0)


def test_doctor_missing_bubblewrap_warns_without_config(workspace, monkeypatch):
    backend = LinuxSandboxBackend()
    backend.executable = None
    monkeypatch.setattr("mimir.sandbox.status.detect_sandbox_backend", lambda: backend)
    monkeypatch.chdir(workspace)
    status, detail, count = sandbox_status(SandboxPolicy())
    assert (status, count) == ("!", 0)
    assert "已降级" in detail and "建议安装 bubblewrap" in detail
    output = io.StringIO()
    assert run_doctor(Console(file=output, width=200), offline=True) == 1
    assert f"! Sandbox  {detail}" in output.getvalue()


def test_unavailable_backend_reports_problem_unless_explicitly_disabled(monkeypatch):
    backend = MacOSSandboxBackend()
    backend.executable = None
    status, detail, count = sandbox_status(SandboxPolicy(), backend)
    assert (status, count) == ("✗", 1) and "未检测到 sandbox-exec" in detail
    unrestricted = SandboxPolicy(mode="danger-full-access")
    assert "无文件/网络隔离" in sandbox_status(unrestricted, backend)[1]
    monkeypatch.setattr("mimir.sandbox.status.detect_sandbox_backend", Mock(side_effect=RuntimeError("不支持的平台")))
    assert sandbox_status(SandboxPolicy()) == ("✗", "workspace-write · 不支持的平台", 1)
    assert sandbox_status(unrestricted)[2] == 0
