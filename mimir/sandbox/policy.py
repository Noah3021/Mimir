"""Shell 沙箱策略与三层 settings.yaml 的合并规则。"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, cast

SandboxMode = Literal["read-only", "workspace-write", "danger-full-access"]
SANDBOX_MODES: tuple[SandboxMode, ...] = ("read-only", "workspace-write", "danger-full-access")


def normalize_sandbox_mode(value: object) -> SandboxMode:
    if isinstance(value, str) and value.strip() in SANDBOX_MODES:
        return cast(SandboxMode, value.strip())
    raise ValueError(f"sandbox.mode={value!r} 无效（可选：{' / '.join(SANDBOX_MODES)}）")


def _parse_dirs(value: object, workspace: Path) -> tuple[Path, ...]:
    if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError("必须是由非空路径组成的列表")
    paths = ((workspace / Path(item.strip()).expanduser()).resolve() for item in value)
    return tuple(dict.fromkeys(paths))


@dataclass(frozen=True)
class SandboxPolicy:
    """单次加载得到的沙箱策略快照，额外目录为规范化后的绝对路径。"""

    mode: SandboxMode = "workspace-write"
    network: bool = False
    extra_write_dirs: tuple[Path, ...] = ()
    extra_read_dirs: tuple[Path, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "mode", normalize_sandbox_mode(self.mode))
        if not isinstance(self.network, bool):
            raise ValueError("sandbox.network 必须为布尔值（true / false）")
        if self.mode == "read-only":
            object.__setattr__(self, "extra_write_dirs", ())

    def merge_layer(
        self, section: object, *, workspace: Path, user_level: bool,
    ) -> tuple[SandboxPolicy, list[str]]:
        """仅用户级可放宽限制。项目和本地级可缩小目录范围，显式空列表清空授权。"""
        if not isinstance(section, Mapping):
            return self, ["sandbox 必须是映射对象，已忽略"]

        warnings: list[str] = []
        try:
            mode = normalize_sandbox_mode(section.get("mode", self.mode))
        except ValueError as exc:
            warnings.append(f"{exc}，保留 {self.mode}")
            mode = self.mode
        if not user_level and SANDBOX_MODES.index(mode) > SANDBOX_MODES.index(self.mode):
            warnings.append(f"sandbox.mode 不允许从 {self.mode} 放宽为 {mode}，已忽略")
            mode = self.mode

        network = section.get("network", self.network)
        if not isinstance(network, bool):
            warnings.append("sandbox.network 必须为布尔值（true / false），已忽略")
            network = self.network
        elif not user_level and network and not self.network:
            warnings.append("sandbox.network 不允许开启网络，已忽略")
            network = False

        def merge_dirs(key: str, inherited: tuple[Path, ...]) -> tuple[Path, ...]:
            if key not in section:
                return inherited
            try:
                requested = _parse_dirs(section[key], workspace)
            except (ValueError, OSError, RuntimeError) as exc:
                warnings.append(f"sandbox.{key} 无效（{exc}），已忽略")
                return inherited
            if user_level:
                return requested
            allowed = tuple(path for path in requested if any(path.is_relative_to(root) for root in inherited))
            if len(allowed) != len(requested):
                warnings.append(f"sandbox.{key} 已忽略超出上层授权范围的目录")
            return allowed

        return SandboxPolicy(
            mode=mode,
            network=network,
            extra_write_dirs=merge_dirs("extra_write_dirs", self.extra_write_dirs),
            extra_read_dirs=merge_dirs("extra_read_dirs", self.extra_read_dirs),
        ), warnings
