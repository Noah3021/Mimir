"""规则式权限引擎：三层 settings.yaml、规则解析与通配匹配、Shell 复合命令拆解与只读白名单。"""
from __future__ import annotations

import fnmatch
import functools
import logging
import os
import re
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Literal
from urllib.parse import urlsplit

import yaml
from rich.console import Group
from rich.table import Table
from rich.text import Text

from .branding import short_path
from .config import mimir_home
from .sandbox import SandboxPolicy

logger = logging.getLogger(__name__)

Decision = Literal["allow", "ask", "deny"]
RuleSource = Literal["builtin", "user", "project", "local"]
ResultSource = Literal["builtin", "user", "project", "local", "fallback", "mode"]
PermissionMode = Literal["default", "accept-edits", "plan", "auto"]
ShellKind = Literal["bash", "sh", "pwsh", "cmd"]

PERMISSION_MODES: tuple[PermissionMode, ...] = ("default", "accept-edits", "plan", "auto")
FILE_TOOLS: frozenset[str] = frozenset({
    "read_file", "write_file", "edit_file", "multi_edit",
    "list_directory", "glob", "grep",
})
EDIT_TOOLS: frozenset[str] = frozenset({"write_file", "edit_file", "multi_edit"})

# 默认内置高危 Shell 拦截规则（fragment 用于防引号/空格/转义混淆的兜底匹配）
BUILTIN_HIGH_RISK_SHELL_DENY: tuple[tuple[str, str], ...] = (
    ("run_shell(rm -rf /)", "rm -rf /"),
    ("run_shell(rm -fr /)", "rm -fr /"),
    ("run_shell(format c:*)", "format c:"),
    ("run_shell(mkfs*)", "mkfs"),
    ("run_shell(:(){*)", ":(){"),
)

# 去掉空白、引号和常见转义符，防止 `r'm' -rf /`、`\rm -rf /`、`r^m -rf /`、`rm  -rf /` 绕过黑名单
_OBFUSCATION_CHARS = re.compile(r"[\s'\"`\\^]+")
_ENV_ASSIGN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_UNSAFE_WRAPPER_VERBS: frozenset[str] = frozenset({"eval", "exec", "xargs"})

# 内置只读白名单：文件查看/统计
_READONLY_SIMPLE_CMDS: frozenset[str] = frozenset({
    "ls", "dir", "pwd", "cat", "head", "tail", "wc", "stat",
    "file", "which", "where", "type", "echo", "printf", "grep",
})
# tree 需排除 -o / --output
_TREE_DANGEROUS_FLAGS: frozenset[str] = frozenset({"-o", "--output"})
# find 需排除会执行命令或删除/写文件的选项
_FIND_DANGEROUS_FLAGS: frozenset[str] = frozenset({
    "-exec", "-execdir", "-ok", "-okdir", "-delete",
    "-fprint", "-fprint0", "-fprintf", "-fls",
})
# fd 需排除执行命令的选项
_FD_DANGEROUS_FLAGS: frozenset[str] = frozenset({"-x", "--exec", "-X", "--exec-batch"})
# rg 需排除预处理器命令执行
_RG_DANGEROUS_FLAGS: frozenset[str] = frozenset({"--pre"})

# git 全局安全前缀选项（严格禁止 -c / --config-env，避免通过 core.pager / diff.external 执行命令）
_GIT_SAFE_VALUELESS_OPTS: frozenset[str] = frozenset({
    "--no-pager", "-P", "--paginate", "-p", "--bare",
    "--no-replace-objects", "--literal-pathspecs", "--glob-pathspecs", "--noglob-pathspecs",
})
_GIT_SAFE_VALUE_OPTS: frozenset[str] = frozenset({"-C", "--git-dir", "--work-tree", "--namespace"})
_GIT_READONLY_SUBCMDS: frozenset[str] = frozenset({"status", "diff", "log", "show", "rev-parse", "ls-files"})
_GIT_OUTPUT_DANGEROUS_OPTS: frozenset[str] = frozenset({"--output", "--ext-diff"})
_GIT_BRANCH_READONLY_FLAGS: frozenset[str] = frozenset({
    "-a", "--all", "-r", "--remotes", "-v", "-vv", "--verbose",
    "--list", "--show-current", "--merged", "--no-merged",
    "--contains", "--no-contains", "--points-at", "--sort", "--format",
    "--color", "--no-color", "--abbrev", "--no-abbrev", "--column", "--no-column",
    "-i", "--ignore-case",
})
_GIT_BRANCH_VALUE_FLAGS: frozenset[str] = frozenset({
    "--merged", "--no-merged", "--contains", "--no-contains",
    "--points-at", "--sort", "--format", "--color", "--abbrev", "--column",
})
_GIT_TAG_READONLY_FLAGS: frozenset[str] = frozenset({
    "-l", "--list", "-n", "--sort", "--contains", "--no-contains",
    "--merged", "--no-merged", "--points-at", "--format",
    "--color", "--no-color", "-i", "--ignore-case", "--column", "--no-column",
})
_GIT_TAG_VALUE_FLAGS: frozenset[str] = frozenset({
    "--sort", "--contains", "--no-contains", "--merged", "--no-merged",
    "--points-at", "--format", "--color", "--column",
})

# 纯版本查询白名单命令（仅允许 bare 命令名 + --version / -v / -V）
_VERSION_QUERY_CMDS: frozenset[str] = frozenset({
    "python", "python3", "py", "node", "npm", "pnpm", "yarn", "bun", "deno",
    "git", "pytest", "ruff", "mypy", "pip", "pip3", "uv", "poetry",
    "cargo", "rustc", "rustup", "go", "java", "javac", "mvn", "gradle",
    "dotnet", "gcc", "g++", "clang", "make", "cmake", "ninja",
    "docker", "kubectl", "helm", "terraform", "gh", "rg", "fd",
    "bash", "sh", "zsh", "pwsh", "powershell", "ruby", "php", "perl", "sqlite3",
})
_PYTHON_VERSION_MODULES: frozenset[str] = frozenset({
    "pytest", "pip", "ruff", "mypy", "venv", "unittest", "build", "twine",
})

# 建议规则生成时，保留子命令的多命令 CLI（避免生成过于宽泛的 run_shell(git*)）
_SUBCOMMAND_CLIS: frozenset[str] = frozenset({
    "git", "npm", "pnpm", "yarn", "bun", "cargo", "docker", "kubectl",
    "helm", "uv", "pip", "pip3", "poetry", "gh", "dotnet", "go", "ruff",
})
# 不主动建议宽泛通配规则的危险/通用解释器命令
_NO_WILDCARD_SUGGEST_CMDS: frozenset[str] = frozenset({
    "rm", "rmdir", "del", "erase", "rd", "dd", "mkfs", "format", "fdisk",
    "chmod", "chown", "sudo", "su", "sh", "bash", "zsh", "cmd", "pwsh", "powershell",
    "eval", "exec", "xargs", "kill", "pkill", "killall", "taskkill",
})
_MCP_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9_-]")


def normalize_obfuscated(text: str) -> str:
    """移除空白、引号与转义符并转小写，供高危命令兜底比对使用。"""
    return _OBFUSCATION_CHARS.sub("", text).lower()


def _normalize_whitespace(text: str) -> str:
    return " ".join(text.strip().split())


@dataclass(frozen=True)
class PermissionRule:
    """单条权限规则及其来源标注。"""

    raw: str
    decision: Decision
    tool_pattern: str
    specifier: str | None
    source: RuleSource
    origin: str = ""
    legacy_blocked_fragment: str | None = None


@dataclass(frozen=True)
class PermissionResult:
    """单次工具调用的权限评估结果。"""

    decision: Decision
    rule: str = ""
    source: ResultSource = "fallback"
    reason: str = ""
    matched_rule: PermissionRule | None = None


@dataclass(frozen=True)
class PermissionsSettings:
    """合并三层 settings.yaml 后的权限与沙箱配置快照。"""

    default_mode: PermissionMode | None = None
    allow: tuple[PermissionRule, ...] = ()
    ask: tuple[PermissionRule, ...] = ()
    deny: tuple[PermissionRule, ...] = ()
    loaded_files: tuple[tuple[RuleSource, Path], ...] = ()
    warnings: tuple[str, ...] = ()
    sandbox: SandboxPolicy = SandboxPolicy()


# ====================== 路径辅助与规则解析 ======================


def user_settings_path(home: Path | None = None) -> Path:
    return (Path(home).expanduser().resolve() if home is not None else mimir_home()) / "settings.yaml"


def project_settings_path(workspace: Path) -> Path:
    return Path(workspace).resolve() / ".mimir" / "settings.yaml"


def local_settings_path(workspace: Path) -> Path:
    return Path(workspace).resolve() / ".mimir" / "settings.local.yaml"


def parse_rule(
    raw: str,
    *,
    decision: Decision,
    source: RuleSource = "local",
    origin: str = "",
    legacy_blocked_fragment: str | None = None,
) -> PermissionRule:
    """解析 `<tool_pattern>` 或 `<tool_pattern>(<specifier>)` 格式规则。"""
    text = str(raw or "").strip()
    if not text:
        raise ValueError("权限规则不能为空")

    open_idx = text.find("(")
    if open_idx == -1:
        if ")" in text:
            raise ValueError(f"权限规则括号不匹配：{text!r}")
        tool_pattern = text.strip()
        if not tool_pattern:
            raise ValueError(f"权限规则缺少工具名：{text!r}")
        return PermissionRule(
            raw=text,
            decision=decision,
            tool_pattern=tool_pattern,
            specifier=None,
            source=source,
            origin=origin,
            legacy_blocked_fragment=legacy_blocked_fragment,
        )

    if not text.endswith(")"):
        raise ValueError(f"权限规则括号未闭合：{text!r}")
    tool_pattern = text[:open_idx].strip()
    specifier = text[open_idx + 1 : -1].strip()
    if not tool_pattern:
        raise ValueError(f"权限规则缺少工具名：{text!r}")
    if not specifier:
        raise ValueError(f"权限规则括号内不能为空：{text!r}")
    return PermissionRule(
        raw=text,
        decision=decision,
        tool_pattern=tool_pattern,
        specifier=specifier,
        source=source,
        origin=origin,
        legacy_blocked_fragment=legacy_blocked_fragment,
    )


def build_builtin_deny_rules(
    blocked_patterns: Sequence[str] = (),
    *,
    include_defaults: bool = True,
) -> tuple[PermissionRule, ...]:
    """构建内置高危 deny 规则，并自动转译历史 tools.blocked_patterns。"""
    rules: list[PermissionRule] = []
    seen_fragments: set[str] = set()

    if include_defaults:
        for raw, fragment in BUILTIN_HIGH_RISK_SHELL_DENY:
            key = normalize_obfuscated(fragment)
            if key:
                seen_fragments.add(key)
            rules.append(
                parse_rule(
                    raw,
                    decision="deny",
                    source="builtin",
                    origin="内置高危规则",
                    legacy_blocked_fragment=fragment,
                )
            )

    for item in blocked_patterns:
        frag = str(item or "").strip()
        key = normalize_obfuscated(frag)
        if not key or key in seen_fragments:
            continue
        seen_fragments.add(key)
        raw = f"run_shell({frag})"
        rules.append(
            PermissionRule(
                raw=raw,
                decision="deny",
                tool_pattern="run_shell",
                specifier=frag,
                source="builtin",
                origin="tools.blocked_patterns",
                legacy_blocked_fragment=frag,
            )
        )
    return tuple(rules)


# ====================== 三层 settings.yaml 加载与原子写回 ======================


def load_permissions_settings(
    workspace: Path,
    *,
    mimir_home_dir: Path | None = None,
) -> PermissionsSettings:
    """按 user -> project -> local 顺序加载并合并三层 settings.yaml。"""
    layers: tuple[tuple[RuleSource, Path], ...] = (
        ("user", user_settings_path(mimir_home_dir)),
        ("project", project_settings_path(workspace)),
        ("local", local_settings_path(workspace)),
    )

    default_mode: PermissionMode | None = None
    buckets: dict[Decision, list[PermissionRule]] = {"allow": [], "ask": [], "deny": []}
    seen: set[tuple[Decision, str, RuleSource]] = set()
    loaded_files: list[tuple[RuleSource, Path]] = []
    warnings: list[str] = []
    sandbox = SandboxPolicy()

    for source, path in layers:
        if not path.is_file():
            continue
        try:
            content = path.read_text(encoding="utf-8")
            data = yaml.safe_load(content)
        except (OSError, yaml.YAMLError) as exc:
            msg = f"读取权限配置 {path} 失败：{exc}"
            logger.warning(msg)
            warnings.append(msg)
            continue

        loaded_files.append((source, path))
        if data is None:
            continue
        if not isinstance(data, Mapping):
            msg = f"权限配置 {path} 顶层必须是 YAML 映射对象，已忽略"
            logger.warning(msg)
            warnings.append(msg)
            continue

        if "sandbox" in data:
            sandbox, sandbox_warnings = sandbox.merge_layer(
                data["sandbox"], workspace=workspace, user_level=source == "user",
            )
            for warning in sandbox_warnings:
                msg = f"沙箱配置 {path} 中 {warning}"
                logger.warning(msg)
                warnings.append(msg)

        perm_section = data.get("permissions")
        if perm_section is None:
            continue
        if not isinstance(perm_section, Mapping):
            msg = f"权限配置 {path} 的 permissions 字段必须是映射对象，已忽略"
            logger.warning(msg)
            warnings.append(msg)
            continue

        raw_mode = perm_section.get("default_mode")
        if raw_mode is not None and str(raw_mode).strip() != "":
            mode_str = str(raw_mode).strip()
            if mode_str in PERMISSION_MODES:
                default_mode = mode_str
            else:
                msg = (
                    f"权限配置 {path} 中 permissions.default_mode={mode_str!r} 无效"
                    f"（可选：{' / '.join(PERMISSION_MODES)}），已忽略"
                )
                logger.warning(msg)
                warnings.append(msg)

        decisions: tuple[Decision, ...] = ("allow", "ask", "deny")
        for decision in decisions:
            entries = perm_section.get(decision)
            if entries is None:
                continue
            if not isinstance(entries, list):
                msg = f"权限配置 {path} 中 permissions.{decision} 必须是列表，已忽略"
                logger.warning(msg)
                warnings.append(msg)
                continue
            for entry in entries:
                if not isinstance(entry, str):
                    msg = f"权限配置 {path} 中 permissions.{decision} 存在非字符串条目 {entry!r}，已忽略"
                    logger.warning(msg)
                    warnings.append(msg)
                    continue
                try:
                    rule = parse_rule(entry, decision=decision, source=source, origin=str(path))
                except ValueError as exc:
                    msg = f"权限配置 {path} 中规则无效：{exc}，已忽略"
                    logger.warning(msg)
                    warnings.append(msg)
                    continue
                dedup_key = (decision, rule.raw, source)
                if dedup_key not in seen:
                    seen.add(dedup_key)
                    buckets[decision].append(rule)

    return PermissionsSettings(
        default_mode=default_mode,
        allow=tuple(buckets["allow"]),
        ask=tuple(buckets["ask"]),
        deny=tuple(buckets["deny"]),
        loaded_files=tuple(loaded_files),
        warnings=tuple(warnings),
        sandbox=sandbox,
    )


def _format_yaml_string(value: str) -> str:
    """将单行规则字符串安全格式化为双引号 YAML 标量。"""
    escaped = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "\\r")
    return f'"{escaped}"'


def _insert_allow_rule_preserving_text(text: str, rule: str) -> str | None:
    """尽量保留原有注释与其他顶层区块（如 sandbox/hooks），向 permissions.allow 追加一条规则。"""
    newline = "\r\n" if "\r\n" in text else "\n"
    lines = text.splitlines()
    scalar = _format_yaml_string(rule)

    def _indent_of(line: str) -> int:
        return len(line) - len(line.lstrip(" "))

    def _is_meaningful(line: str) -> bool:
        stripped = line.strip()
        return bool(stripped) and not stripped.startswith("#")

    # 查找顶层 permissions:
    perm_idx: int | None = None
    for idx, line in enumerate(lines):
        if _indent_of(line) == 0 and re.match(r"^permissions\s*:(?:\s*(?:#.*)?)?$", line):
            perm_idx = idx
            break
        if _indent_of(line) == 0 and re.match(r"^permissions\s*:\s*\{\s*\}\s*(?:#.*)?$", line):
            perm_idx = idx
            lines[idx] = "permissions:"
            break

    if perm_idx is None:
        base = text.rstrip("\r\n")
        prefix = (base + newline + newline) if base else ""
        return f"{prefix}permissions:{newline}  allow:{newline}    - {scalar}{newline}"

    # 定位 permissions 块结束行（不含）
    perm_end = len(lines)
    for idx in range(perm_idx + 1, len(lines)):
        if _is_meaningful(lines[idx]) and _indent_of(lines[idx]) == 0:
            perm_end = idx
            break

    # 在 permissions 块内查找 allow:
    allow_idx: int | None = None
    allow_indent = 2
    for idx in range(perm_idx + 1, perm_end):
        line = lines[idx]
        if not _is_meaningful(line):
            continue
        indent = _indent_of(line)
        stripped = line.lstrip(" ")
        if re.match(r"^allow\s*:", stripped):
            allow_idx = idx
            allow_indent = indent
            break

    if allow_idx is None:
        # permissions 块内没有 allow 字段：插入到 permissions 块最后一个有效行之后
        child_indent = 2
        insert_at = perm_idx + 1
        for idx in range(perm_idx + 1, perm_end):
            if _is_meaningful(lines[idx]):
                if child_indent == 2 and _indent_of(lines[idx]) > 0:
                    child_indent = _indent_of(lines[idx])
                insert_at = idx + 1
        pad = " " * child_indent
        new_lines = [
            *lines[:insert_at],
            f"{pad}allow:",
            f"{pad}  - {scalar}",
            *lines[insert_at:],
        ]
        return newline.join(new_lines) + newline

    allow_line = lines[allow_idx]
    after_colon = allow_line.split(":", 1)[1]
    comment_part = ""
    code_part = after_colon
    if "#" in after_colon:
        # 简单分离行尾注释（跳过引号内的 #）
        in_quote: str | None = None
        for pos, ch in enumerate(after_colon):
            if in_quote:
                if ch == in_quote:
                    in_quote = None
            elif ch in ("'", '"'):
                in_quote = ch
            elif ch == "#":
                code_part = after_colon[:pos]
                comment_part = after_colon[pos:]
                break
    code_stripped = code_part.strip()

    if code_stripped == "[]":
        prefix = allow_line[: allow_line.index(":") + 1]
        suffix = f" {comment_part}" if comment_part else ""
        lines[allow_idx] = f"{prefix}{suffix}"
        item_pad = " " * (allow_indent + 2)
        lines.insert(allow_idx + 1, f"{item_pad}- {scalar}")
        return newline.join(lines) + newline

    if code_stripped.startswith("[") and code_stripped.endswith("]"):
        # 行内流式列表：展开为多行块列表，保证格式清晰且保留其他区块注释
        try:
            existing = yaml.safe_load(code_stripped)
        except yaml.YAMLError:
            return None
        if not isinstance(existing, list):
            return None
        prefix = allow_line[: allow_line.index(":") + 1]
        suffix = f" {comment_part}" if comment_part else ""
        item_pad = " " * (allow_indent + 2)
        expanded = [f"{prefix}{suffix}"]
        for item in existing:
            expanded.append(f"{item_pad}- {_format_yaml_string(str(item))}")
        expanded.append(f"{item_pad}- {scalar}")
        lines[allow_idx : allow_idx + 1] = expanded
        return newline.join(lines) + newline

    if code_stripped != "":
        # 非常规单行值，回退到标准 YAML 写回
        return None

    # 块列表：找到 allow 下的最后一个条目
    insert_at = allow_idx + 1
    item_indent = allow_indent + 2
    for idx in range(allow_idx + 1, perm_end):
        line = lines[idx]
        if not _is_meaningful(line):
            continue
        indent = _indent_of(line)
        stripped = line.lstrip(" ")
        if indent < allow_indent or (indent == allow_indent and not stripped.startswith("-")):
            break
        if stripped.startswith("-"):
            item_indent = indent
            insert_at = idx + 1
        elif indent > item_indent:
            # 多行标量续行
            insert_at = idx + 1
        else:
            break

    lines.insert(insert_at, f"{' ' * item_indent}- {scalar}")
    return newline.join(lines) + newline


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".mimir-settings-", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def add_local_allow_rule(
    workspace: Path,
    rule: str,
    *,
    path: Path | None = None,
) -> tuple[Path, bool]:
    """将一条 allow 规则原子写入 `<workspace>/.mimir/settings.local.yaml`。

    返回 `(目标文件路径, 是否新增写入)`；若规则已存在则不修改文件并返回 `(path, False)`。
    """
    parsed_rule = parse_rule(rule, decision="allow", source="local")
    target = Path(path) if path is not None else local_settings_path(workspace)

    if not target.is_file():
        content = (
            "# Mimir 项目本地权限配置（建议加入 .gitignore）\n"
            "permissions:\n"
            "  allow:\n"
            f"    - {_format_yaml_string(parsed_rule.raw)}\n"
        )
        _atomic_write_text(target, content)
        return target, True

    original_text = target.read_text(encoding="utf-8")
    if not original_text.strip():
        content = (
            "# Mimir 项目本地权限配置（建议加入 .gitignore）\n"
            "permissions:\n"
            "  allow:\n"
            f"    - {_format_yaml_string(parsed_rule.raw)}\n"
        )
        _atomic_write_text(target, content)
        return target, True

    data = yaml.safe_load(original_text)
    if data is None:
        data = {}
    if not isinstance(data, dict):
        raise ValueError(f"{target} 顶层必须是 YAML 映射对象，无法写入权限规则")

    perm = data.get("permissions")
    if perm is not None and not isinstance(perm, dict):
        raise ValueError(f"{target} 中的 permissions 必须是映射对象，无法写入权限规则")

    existing_allow = list((perm or {}).get("allow") or [])
    if parsed_rule.raw in existing_allow:
        return target, False

    candidate = _insert_allow_rule_preserving_text(original_text, parsed_rule.raw)
    if candidate is not None:
        try:
            verified = yaml.safe_load(candidate)
            if (
                isinstance(verified, dict)
                and set(verified.keys()) >= set(data.keys())
                and isinstance(verified.get("permissions"), dict)
                and parsed_rule.raw in (verified["permissions"].get("allow") or [])
                and all(item in (verified["permissions"].get("allow") or []) for item in existing_allow)
            ):
                _atomic_write_text(target, candidate)
                return target, True
        except yaml.YAMLError:
            pass

    # 回退到标准 YAML 序列化（保留所有顶层区块如 sandbox / hooks）
    if perm is None:
        data["permissions"] = {"allow": [parsed_rule.raw]}
    else:
        allow_list = list(perm.get("allow") or [])
        allow_list.append(parsed_rule.raw)
        perm["allow"] = allow_list
    dumped = yaml.safe_dump(data, allow_unicode=True, sort_keys=False)
    _atomic_write_text(target, dumped)
    return target, True


# ====================== 路径与 URL 通配匹配 ======================


@functools.lru_cache(maxsize=512)
def _compile_glob_regex(pattern: str, case_sensitive: bool) -> re.Pattern[str]:
    """将 POSIX 风格 glob（支持 **、*、?、[...]）编译为正则。"""
    pat = pattern.replace("\\", "/")
    if pat.startswith("./"):
        pat = pat[2:]
    regex_parts: list[str] = ["^"]
    i = 0
    n = len(pat)
    while i < n:
        ch = pat[i]
        if ch == "*":
            if i + 1 < n and pat[i + 1] == "*":
                if i + 2 < n and pat[i + 2] == "/":
                    # **/ 匹配零或多层目录
                    regex_parts.append("(?:.*/)?")
                    i += 3
                else:
                    regex_parts.append(".*")
                    i += 2
            else:
                regex_parts.append("[^/]*")
                i += 1
        elif ch == "?":
            regex_parts.append("[^/]")
            i += 1
        elif ch == "[":
            j = i + 1
            if j < n and pat[j] in ("!", "^"):
                j += 1
            if j < n and pat[j] == "]":
                j += 1
            while j < n and pat[j] != "]":
                j += 1
            if j >= n:
                regex_parts.append(re.escape(ch))
                i += 1
            else:
                body = pat[i + 1 : j]
                if body.startswith("!"):
                    body = "^" + body[1:]
                regex_parts.append(f"[{body}]")
                i = j + 1
        else:
            regex_parts.append(re.escape(ch))
            i += 1
    regex_parts.append("$")
    flags = 0 if case_sensitive else re.IGNORECASE
    return re.compile("".join(regex_parts), flags)


def match_path_glob(path_str: str, pattern: str, *, case_sensitive: bool = True) -> bool:
    """用 POSIX glob 匹配规范化路径。"""
    norm = path_str.replace("\\", "/")
    if norm.startswith("./") and norm != "./":
        norm = norm[2:]
    if norm == "":
        return False
    return bool(_compile_glob_regex(pattern, case_sensitive).match(norm))


def _lexical_posix(path: Path) -> str:
    return PurePosixPath(os.path.normpath(str(path)).replace("\\", "/")).as_posix()


def normalize_workspace_paths(raw_path: str, workspace: Path) -> tuple[list[str], bool]:
    """将工具路径参数规范化为待匹配候选列表，并返回是否位于工作区内。

    同时考虑词法路径与符号链接解析后的真实路径，防止 `./src/../.env` 或软链接绕过。
    """
    text = str(raw_path or "").strip()
    if not text:
        return [], False

    root = Path(workspace).resolve()
    raw_posix = text.replace("\\", "/")
    raw_obj = Path(text)
    if raw_obj.is_absolute():
        lexical_abs = Path(os.path.normpath(str(raw_obj)))
    else:
        lexical_abs = Path(os.path.normpath(str(root / raw_posix)))

    candidates: list[str] = []

    def _to_rel_or_abs(p: Path) -> tuple[str, bool]:
        try:
            rel = p.relative_to(root).as_posix()
            return (rel if rel else "."), True
        except ValueError:
            return _lexical_posix(p), False

    lex_str, lex_in_ws = _to_rel_or_abs(lexical_abs)
    candidates.append(lex_str)

    resolved_in_ws = lex_in_ws
    try:
        resolved_abs = (raw_obj if raw_obj.is_absolute() else (root / raw_posix)).resolve()
        res_str, resolved_in_ws = _to_rel_or_abs(resolved_abs)
        if res_str not in candidates:
            candidates.append(res_str)
    except OSError:
        resolved_in_ws = False

    return candidates, (lex_in_ws and resolved_in_ws)


def match_web_specifier(url: str, specifier: str) -> bool:
    """匹配 web_fetch 的域名或 URL 通配规则（如 `docs.python.org/**`、`*.example.com`）。"""
    raw_url = str(url or "").strip()
    spec = str(specifier or "").strip()
    if not raw_url or not spec:
        return False

    parsed = urlsplit(raw_url)
    host = (parsed.hostname or "").lower()
    if not host:
        return fnmatch.fnmatchcase(raw_url.lower(), spec.lower())

    path = parsed.path or "/"
    host_and_path = f"{host}{path}"

    if "://" in spec:
        scheme = (parsed.scheme or "https").lower()
        normalized_url = f"{scheme}://{host}{path}"
        if parsed.query:
            normalized_url += f"?{parsed.query}"
        return match_path_glob(normalized_url, spec, case_sensitive=False)

    if "/" in spec:
        # docs.python.org/** 既能匹配 docs.python.org/3/os.html 也能匹配 docs.python.org/
        return match_path_glob(host_and_path, spec, case_sensitive=False)

    # 纯域名匹配（不区分大小写）
    spec_low = spec.lower()
    if fnmatch.fnmatchcase(host, spec_low):
        return True
    return False


# ====================== Shell 复合命令拆解与内置只读白名单 ======================


def _consume_safe_redirection(command: str, start: int, shell_kind: ShellKind) -> int | None:
    """检查从 start 开始是否为安全的丢弃/流合并重定向（如 `2>/dev/null`、`>/dev/null`、`2>&1`）。

    若安全，返回重定向结束位置（不含）；否则返回 None。
    """
    rest = command[start:]
    # 2>&1 / 1>&2 / >&2
    m = re.match(r"^(?:[012])?>&[12](?=$|[\s;|&])", rest)
    if m:
        return start + m.end()
    # >/dev/null / 1>/dev/null / 2>/dev/null / &>/dev/null（允许 > 与 /dev/null 间有空白，但不能紧跟其他字符）
    m = re.match(r"^(?:&|[012])?>\s*/dev/null(?=$|[\s;|&])", rest)
    if m:
        return start + m.end()
    # Windows cmd/pwsh 下允许 >nul / 2>nul / >$null / 2>$null
    if shell_kind in ("cmd", "pwsh"):
        m = re.match(r"^(?:[012])?>\s*(?:nul|\$null)(?=$|[\s;|&])", rest, re.IGNORECASE)
        if m:
            return start + m.end()
    return None


def _tokenize_simple_segment(segment: str, shell_kind: ShellKind) -> list[str] | None:
    """将单条简单子命令切分为参数列表（无外部依赖），未闭合引号返回 None。"""
    tokens: list[str] = []
    buf: list[str] = []
    in_token = False
    quote: str | None = None
    i = 0
    n = len(segment)

    while i < n:
        ch = segment[i]
        if quote is not None:
            if quote == "'" and shell_kind != "cmd":
                if ch == "'":
                    quote = None
                else:
                    buf.append(ch)
                i += 1
            else:
                if (
                    ch == "\\"
                    and shell_kind in ("bash", "sh")
                    and i + 1 < n
                    and segment[i + 1] in ('"', "\\", "$", "`")
                ):
                    buf.append(segment[i + 1])
                    i += 2
                elif ch == quote:
                    quote = None
                    i += 1
                else:
                    buf.append(ch)
                    i += 1
            continue

        if ch in (" ", "\t"):
            if in_token:
                tokens.append("".join(buf))
                buf.clear()
                in_token = False
            i += 1
            continue

        if ch == '"' or (ch == "'" and shell_kind != "cmd"):
            quote = ch
            in_token = True
            i += 1
            continue

        if ch == "\\" and shell_kind in ("bash", "sh") and i + 1 < n:
            buf.append(segment[i + 1])
            in_token = True
            i += 2
            continue

        # 跳过已判安全的丢弃重定向（如 2>/dev/null、2>&1），避免污染参数判定
        if ch in (">", "&", "0", "1", "2") and not in_token:
            end_pos = _consume_safe_redirection(segment, i, shell_kind)
            if end_pos is not None:
                i = end_pos
                continue

        buf.append(ch)
        in_token = True
        i += 1

    if quote is not None:
        return None
    if in_token:
        tokens.append("".join(buf))
    return tokens


def _extract_effective_verb(tokens: Sequence[str]) -> tuple[str, list[str]]:
    """跳过前置 VAR=val 环境变量赋值，返回 (小写命令基名, 剩余参数列表)。"""
    idx = 0
    while idx < len(tokens) and _ENV_ASSIGN_RE.match(tokens[idx]):
        idx += 1
    if idx >= len(tokens):
        return "", []
    raw_cmd = tokens[idx]
    rest = list(tokens[idx + 1 :])
    # 取路径基名并去掉 Windows .exe 后缀
    base = raw_cmd.replace("\\", "/").rsplit("/", 1)[-1].lower()
    if base.endswith(".exe"):
        base = base[:-4]
    return base, rest


def split_shell_commands(command: str, shell_kind: ShellKind = "bash") -> tuple[list[str], bool]:
    """将复合 Shell 命令按 && / || / | / ; / 换行拆为子命令段，并返回是否可安全评估。

    Fail-Closed 规则：
    检测到未闭合引号、命令替换（`$(...)` / 反引号）、进程替换（`<(...)` / `>(...)`）、
    子 shell 括号、非 `/dev/null` 输出重定向、heredoc（`<<`）、后台 `&` 或 `eval`/`exec`/`xargs`
    嵌套执行时，返回 `is_safe_to_evaluate = False`。
    """
    text = str(command or "")
    segments: list[str] = []
    buf: list[str] = []
    safe = True
    quote: str | None = None
    i = 0
    n = len(text)

    def _flush() -> None:
        seg = "".join(buf).strip()
        buf.clear()
        if seg:
            segments.append(seg)

    while i < n:
        ch = text[i]

        if quote is not None:
            if quote == "'" and shell_kind != "cmd":
                buf.append(ch)
                if ch == "'":
                    quote = None
                i += 1
                continue

            # 双引号内：bash/sh/pwsh 下 $(...) 仍会触发命令替换，bash/sh 下反引号也会触发
            if ch == "\\" and shell_kind in ("bash", "sh") and i + 1 < n:
                buf.append(ch)
                buf.append(text[i + 1])
                i += 2
                continue
            if ch == "$" and i + 1 < n and text[i + 1] == "(":
                safe = False
            elif ch == "`":
                safe = False
            buf.append(ch)
            if ch == quote:
                quote = None
            i += 1
            continue

        # 未在引号内
        if ch == "\\" and shell_kind in ("bash", "sh") and i + 1 < n:
            if text[i + 1] == "\n":
                # 行续接符
                buf.append(" ")
                i += 2
                continue
            buf.append(ch)
            buf.append(text[i + 1])
            i += 2
            continue

        if ch == '"' or (ch == "'" and shell_kind != "cmd"):
            quote = ch
            buf.append(ch)
            i += 1
            continue

        # 注释（# 出现在行首或空白之后，bash/sh/pwsh）
        if ch == "#" and shell_kind != "cmd" and (not buf or buf[-1] in (" ", "\t")):
            while i < n and text[i] != "\n":
                i += 1
            continue

        # 命令替换与反引号
        if ch == "$" and i + 1 < n and text[i + 1] == "(":
            safe = False
            buf.append("$(")
            i += 2
            continue
        if ch == "`":
            safe = False
            buf.append(ch)
            i += 1
            continue

        # 进程替换 <(...) / >(...) 或 heredoc <<
        if ch == "<" and i + 1 < n and text[i + 1] in ("(", "<"):
            safe = False
            buf.append(text[i : i + 2])
            i += 2
            continue
        if ch == ">" and i + 1 < n and text[i + 1] == "(":
            safe = False
            buf.append(">(")
            i += 2
            continue

        # 未加引号的括号（子 shell / 函数定义如 fork bomb）
        if ch in ("(", ")"):
            safe = False
            buf.append(ch)
            i += 1
            continue

        # 分隔符：换行、;、&&、||、|
        if ch in ("\n", "\r", ";"):
            _flush()
            i += 1
            continue
        if ch == "|" and i + 1 < n and text[i + 1] == "|":
            _flush()
            i += 2
            continue
        if ch == "|":
            _flush()
            i += 1
            continue
        if ch == "&" and i + 1 < n and text[i + 1] == "&":
            _flush()
            i += 2
            continue

        # 检查重定向（含带 fd 前缀的 1>、2>、&>）
        is_redir_start = (
            ch == ">"
            or (ch == "&" and i + 1 < n and text[i + 1] == ">")
            or (
                ch in ("0", "1", "2")
                and i + 1 < n
                and text[i + 1] == ">"
                and (not buf or buf[-1] in (" ", "\t"))
            )
        )
        if is_redir_start:
            safe_end = _consume_safe_redirection(text, i, shell_kind)
            if safe_end is not None:
                buf.append(text[i:safe_end])
                i = safe_end
                continue
            safe = False
            buf.append(ch)
            i += 1
            continue

        # 单独的后台符 &
        if ch == "&":
            safe = False
            _flush()
            i += 1
            continue

        buf.append(ch)
        i += 1

    _flush()

    if quote is not None:
        safe = False

    if not segments:
        return [], False

    # 检查每个分段是否存在 eval / exec / xargs 嵌套执行
    for seg in segments:
        tokens = _tokenize_simple_segment(seg, shell_kind)
        if tokens is None or not tokens:
            safe = False
            continue
        verb, _ = _extract_effective_verb(tokens)
        if verb in _UNSAFE_WRAPPER_VERBS:
            safe = False

    return segments, safe


def _is_git_readonly(args: Sequence[str]) -> bool:
    """严格判定 git 命令是否为只读查询。"""
    idx = 0
    n = len(args)
    while idx < n and args[idx].startswith("-"):
        opt = args[idx]
        if opt in ("--version", "-v"):
            return idx == n - 1
        if opt in _GIT_SAFE_VALUELESS_OPTS:
            idx += 1
            continue
        if opt in _GIT_SAFE_VALUE_OPTS:
            idx += 2
            continue
        if any(opt.startswith(f"{prefix}=") for prefix in ("--git-dir", "--work-tree", "--namespace")):
            idx += 1
            continue
        # 未知或危险全局参数（如 -c、--config-env、--exec-path）一律不放行
        return False

    if idx >= n:
        return False

    subcmd = args[idx]
    rest = list(args[idx + 1 :])

    if subcmd in _GIT_READONLY_SUBCMDS:
        for arg in rest:
            if arg in _GIT_OUTPUT_DANGEROUS_OPTS or arg.startswith("--output="):
                return False
        return True

    if subcmd == "branch":
        return _is_git_branch_readonly(rest)

    if subcmd == "tag":
        return _is_git_tag_readonly(rest)

    return False


def _is_git_branch_readonly(args: Sequence[str]) -> bool:
    """只允许 git branch 的纯查询用法，禁止创建、重命名、删除、设置上游等变更操作。"""
    allow_pattern_positional = False
    idx = 0
    n = len(args)
    while idx < n:
        arg = args[idx]
        if arg == "--list":
            allow_pattern_positional = True
            idx += 1
            continue
        if arg in _GIT_BRANCH_VALUE_FLAGS:
            # 某些标志如 --merged / --contains 可选跟值，消耗下一个非选项参数
            idx += 1
            if idx < n and not args[idx].startswith("-"):
                idx += 1
            continue
        if arg in _GIT_BRANCH_READONLY_FLAGS:
            idx += 1
            continue
        if any(arg.startswith(f"{flag}=") for flag in _GIT_BRANCH_VALUE_FLAGS):
            idx += 1
            continue
        if arg.startswith("-"):
            # 含 -d / -D / -m / -M / -c / -C / -f / -u 等任何未白名单化的选项均拒绝
            return False
        # 位置参数：只有带 --list 时才是匹配模式，否则是在创建新分支！
        if not allow_pattern_positional:
            return False
        idx += 1
    return True


def _is_git_tag_readonly(args: Sequence[str]) -> bool:
    """只允许 git tag 的无参或只读列举用法，禁止创建或删除标签。"""
    allow_pattern_positional = False
    idx = 0
    n = len(args)
    while idx < n:
        arg = args[idx]
        if arg in ("-l", "--list"):
            allow_pattern_positional = True
            idx += 1
            continue
        if arg == "-n" or (arg.startswith("-n") and arg[2:].isdigit()):
            idx += 1
            continue
        if arg in _GIT_TAG_VALUE_FLAGS:
            idx += 1
            if idx < n and not args[idx].startswith("-"):
                idx += 1
            continue
        if arg in _GIT_TAG_READONLY_FLAGS:
            idx += 1
            continue
        if any(arg.startswith(f"{flag}=") for flag in _GIT_TAG_VALUE_FLAGS):
            idx += 1
            continue
        if arg.startswith("-"):
            return False
        if not allow_pattern_positional:
            return False
        idx += 1
    return True


def is_readonly_shell_command(segment: str, shell_kind: ShellKind = "bash") -> bool:
    """判断单条已拆解的简单子命令是否命中内置只读白名单。"""
    tokens = _tokenize_simple_segment(segment, shell_kind)
    if not tokens:
        return False

    # 原始命令名不能含路径分隔符来绕过版本检查（但允许标准系统工具名）
    idx = 0
    while idx < len(tokens) and _ENV_ASSIGN_RE.match(tokens[idx]):
        idx += 1
    if idx >= len(tokens):
        return False
    raw_cmd = tokens[idx]
    args = tokens[idx + 1 :]
    verb, _ = _extract_effective_verb(tokens)
    if not verb or verb.startswith("$"):
        return False

    # 1. 纯版本/环境查询（仅允许裸命令名，排除 ./evil --version）
    has_path_sep = ("/" in raw_cmd) or ("\\" in raw_cmd)
    if not has_path_sep:
        if verb in _VERSION_QUERY_CMDS and len(args) == 1 and args[0] in ("--version", "-V", "-v"):
            return True
        if verb == "go" and args == ["version"]:
            return True
        if verb == "java" and args == ["-version"]:
            return True
        if verb in ("python", "python3", "py") and len(args) == 3 and args[0] == "-m":
            if args[1] in _PYTHON_VERSION_MODULES and args[2] in ("--version", "-V"):
                return True

    # 2. 文件查看/统计与基础搜索
    if verb in _READONLY_SIMPLE_CMDS:
        return True

    if verb == "tree":
        for arg in args:
            if arg in _TREE_DANGEROUS_FLAGS or arg.startswith("--output="):
                return False
        return True

    if verb == "find":
        for arg in args:
            if arg in _FIND_DANGEROUS_FLAGS:
                return False
        return True

    if verb == "fd":
        for arg in args:
            if arg in _FD_DANGEROUS_FLAGS or arg.startswith("--exec=") or arg.startswith("--exec-batch="):
                return False
        return True

    if verb == "rg":
        for arg in args:
            if arg in _RG_DANGEROUS_FLAGS or arg.startswith("--pre="):
                return False
        return True

    # 3. Git 只读命令
    if verb == "git":
        return _is_git_readonly(args)

    return False


# ====================== 建议规则生成 ======================


def suggest_project_rule(
    tool_name: str,
    args: Mapping[str, Any] | None = None,
    *,
    workspace: Path,
    approval_key: str | None = None,
    shell_kind: ShellKind = "bash",
) -> str | None:
    """为审批弹窗的“本项目始终允许”选项生成建议规则；不适合泛化的调用返回 None。"""
    call_args = args or {}

    if tool_name == "run_shell":
        command = str(call_args.get("command") or "").strip()
        if not command:
            return None
        segments, safe = split_shell_commands(command, shell_kind)
        if not safe or len(segments) != 1:
            return None
        tokens = _tokenize_simple_segment(segments[0], shell_kind)
        if not tokens:
            return None
        verb, rest = _extract_effective_verb(tokens)
        if not verb or verb.startswith("$") or verb in _NO_WILDCARD_SUGGEST_CMDS:
            return None
        # python -m <module> ...
        if verb in ("python", "python3", "py"):
            if len(rest) >= 2 and rest[0] == "-m" and not rest[1].startswith("-"):
                return f"run_shell({tokens[0]} -m {rest[1]}*)"
            return None
        # 多子命令 CLI（git / npm / cargo / docker 等）保留子命令
        if verb in _SUBCOMMAND_CLIS:
            sub = next((tok for tok in rest if not tok.startswith("-")), None)
            if not sub:
                return None
            if verb in ("npm", "pnpm", "yarn", "bun") and sub == "run":
                script = next((tok for tok in rest[rest.index(sub) + 1 :] if not tok.startswith("-")), None)
                if script:
                    return f"run_shell({verb} run {script}*)"
            return f"run_shell({verb} {sub}*)"
        return f"run_shell({verb}*)"

    if tool_name in FILE_TOOLS:
        raw_path = str(call_args.get("path") or "").strip()
        if not raw_path:
            return None
        candidates, in_ws = normalize_workspace_paths(raw_path, workspace)
        if not in_ws or not candidates:
            return None
        rel = candidates[0]
        if rel in ("", "."):
            return None
        if "/" in rel:
            parent = rel.rsplit("/", 1)[0]
            return f"{tool_name}({parent}/**)"
        return f"{tool_name}({rel})"

    if tool_name == "web_fetch":
        raw_url = str(call_args.get("url") or "").strip()
        host = (urlsplit(raw_url).hostname or "").lower()
        if host:
            return f"web_fetch({host}/**)"
        return None

    if tool_name == "mcp_call":
        key = approval_key or _infer_mcp_approval_key(call_args)
        if key:
            return key
        return "mcp_call"

    if tool_name.startswith("mcp__"):
        return tool_name

    if approval_key and approval_key != tool_name:
        return approval_key
    return tool_name


def _infer_mcp_approval_key(args: Mapping[str, Any]) -> str | None:
    server = str(args.get("server") or "").strip()
    tool = str(args.get("tool") or "").strip()
    if not server or not tool:
        return None
    clean_server = _MCP_SAFE_ID_RE.sub("_", server).strip("_") or "server"
    clean_tool = _MCP_SAFE_ID_RE.sub("_", tool).strip("_") or "tool"
    return f"mcp__{clean_server}__{clean_tool}"


# ====================== 核心权限评估引擎 ======================


class PermissionEngine:
    """不可变快照式规则权限引擎（单轮内保持稳定，轮次结束后可整体热加载替换）。"""

    def __init__(
        self,
        workspace: Path,
        *,
        settings: PermissionsSettings | None = None,
        builtin_deny: Sequence[PermissionRule] = (),
        shell_kind: ShellKind = "bash",
        case_sensitive_paths: bool | None = None,
    ):
        self.workspace = Path(workspace).resolve()
        self.settings = settings or PermissionsSettings()
        self.builtin_deny: tuple[PermissionRule, ...] = tuple(builtin_deny)
        self.shell_kind: ShellKind = shell_kind
        self.case_sensitive_paths: bool = (os.name != "nt") if case_sensitive_paths is None else case_sensitive_paths

        self._deny_rules: tuple[PermissionRule, ...] = (*self.builtin_deny, *self.settings.deny)
        self._ask_rules: tuple[PermissionRule, ...] = self.settings.ask
        self._allow_rules: tuple[PermissionRule, ...] = self.settings.allow

    @classmethod
    def from_workspace(
        cls,
        workspace: Path,
        *,
        mimir_home_dir: Path | None = None,
        blocked_patterns: Sequence[str] = (),
        shell_kind: ShellKind = "bash",
        include_builtin_deny: bool = True,
        case_sensitive_paths: bool | None = None,
    ) -> PermissionEngine:
        settings = load_permissions_settings(workspace, mimir_home_dir=mimir_home_dir)
        builtin_deny = build_builtin_deny_rules(blocked_patterns, include_defaults=include_builtin_deny)
        return cls(
            workspace,
            settings=settings,
            builtin_deny=builtin_deny,
            shell_kind=shell_kind,
            case_sensitive_paths=case_sensitive_paths,
        )

    @property
    def default_mode(self) -> PermissionMode | None:
        return self.settings.default_mode

    @property
    def sandbox_policy(self) -> SandboxPolicy:
        return self.settings.sandbox

    @property
    def loaded_files(self) -> tuple[tuple[RuleSource, Path], ...]:
        return self.settings.loaded_files

    @property
    def warnings(self) -> tuple[str, ...]:
        return self.settings.warnings

    def all_rules(self) -> dict[Decision, tuple[PermissionRule, ...]]:
        """返回按 deny / ask / allow 分组的全部生效规则（供 /permissions 展示）。"""
        return {
            "deny": self._deny_rules,
            "ask": self._ask_rules,
            "allow": self._allow_rules,
        }

    def check_shell_deny(self, command: str) -> PermissionResult | None:
        """检查一条 Shell 命令是否命中任一 deny 规则（同时检查整条命令与拆分后的每个子段）。"""
        cmd_text = str(command or "").strip()
        if not cmd_text:
            return None
        segments, _ = split_shell_commands(cmd_text, self.shell_kind)
        targets = [cmd_text, *(seg for seg in segments if seg != cmd_text)]
        for rule in self._deny_rules:
            if not self._matches_tool_pattern(rule, "run_shell", None):
                continue
            for target in targets:
                if self._matches_shell_rule(rule, target, is_deny=True):
                    return PermissionResult(
                        decision="deny",
                        rule=rule.raw,
                        source=rule.source,
                        reason=self._deny_reason(rule),
                        matched_rule=rule,
                    )
        return None

    def evaluate(
        self,
        tool_name: str,
        args: Mapping[str, Any] | None = None,
        *,
        mode: PermissionMode = "default",
        approval_key: str | None = None,
        default_needs_approval: bool = False,
    ) -> PermissionResult:
        """按严格优先级 `deny > ask > allow > fallback` 评估单次工具调用。"""
        call_args = args or {}
        eff_key = approval_key
        if eff_key is None and tool_name == "mcp_call":
            eff_key = _infer_mcp_approval_key(call_args)

        if tool_name == "run_shell":
            return self._evaluate_shell(
                str(call_args.get("command") or ""),
                mode=mode,
                default_needs_approval=default_needs_approval,
            )

        # 1. deny 规则最高优先（即使在 auto / accept-edits 模式下依然生效）
        denied = self._match_non_shell_rules(self._deny_rules, tool_name, call_args, eff_key, is_allow=False)
        if denied is not None:
            return PermissionResult(
                decision="deny",
                rule=denied.raw,
                source=denied.source,
                reason=self._deny_reason(denied),
                matched_rule=denied,
            )

        # 2. auto 模式跳过 ask（但已在上方执行过 deny 检查）
        if mode == "auto":
            return PermissionResult(
                decision="allow",
                rule="mode:auto",
                source="mode",
                reason="当前处于免审批模式（auto）",
            )

        # 3. ask 规则优先于 allow 与 accept-edits
        asked = self._match_non_shell_rules(self._ask_rules, tool_name, call_args, eff_key, is_allow=False)
        if asked is not None:
            return PermissionResult(
                decision="ask",
                rule=asked.raw,
                source=asked.source,
                reason=f"命中确认规则 {asked.raw}（来源：{asked.source}）",
                matched_rule=asked,
            )

        # 4. 显式 allow 规则
        allowed = self._match_non_shell_rules(self._allow_rules, tool_name, call_args, eff_key, is_allow=True)
        if allowed is not None:
            return PermissionResult(
                decision="allow",
                rule=allowed.raw,
                source=allowed.source,
                reason=f"命中允许规则 {allowed.raw}（来源：{allowed.source}）",
                matched_rule=allowed,
            )

        # 5. accept-edits 模式：自动放行工作区内的文件编辑
        if mode == "accept-edits" and tool_name in EDIT_TOOLS:
            raw_path = str(call_args.get("path") or "").strip()
            _, in_ws = normalize_workspace_paths(raw_path, self.workspace)
            if raw_path and in_ws:
                return PermissionResult(
                    decision="allow",
                    rule="mode:accept-edits",
                    source="mode",
                    reason="当前处于自动编辑模式（accept-edits），自动放行工作区内文件编辑",
                )

        # 6. 回退到默认审批判定（兼容 tools.require_approval）
        if default_needs_approval:
            return PermissionResult(
                decision="ask",
                rule="",
                source="fallback",
                reason="未命中显式规则，按默认审批策略确认",
            )
        return PermissionResult(
            decision="allow",
            rule="",
            source="fallback",
            reason="未命中显式规则，默认放行",
        )

    def _evaluate_shell(
        self,
        command: str,
        *,
        mode: PermissionMode,
        default_needs_approval: bool,
    ) -> PermissionResult:
        # 1. deny 最高优先（含 auto 模式）
        denied = self.check_shell_deny(command)
        if denied is not None:
            return denied

        # 2. auto 模式跳过 ask（已过 deny）
        if mode == "auto":
            return PermissionResult(
                decision="allow",
                rule="mode:auto",
                source="mode",
                reason="当前处于免审批模式（auto）",
            )

        cmd_text = str(command or "").strip()
        segments, is_safe = split_shell_commands(cmd_text, self.shell_kind)

        # 3. 逐段检查 ask 规则（同时也检查整条命令，兼容带连接符的显式 ask 规则）
        ask_targets = [cmd_text, *(seg for seg in segments if seg != cmd_text)] if cmd_text else []
        for rule in self._ask_rules:
            if not self._matches_tool_pattern(rule, "run_shell", None):
                continue
            for target in ask_targets:
                if self._matches_shell_rule(rule, target, is_deny=False):
                    return PermissionResult(
                        decision="ask",
                        rule=rule.raw,
                        source=rule.source,
                        reason=f"命中确认规则 {rule.raw}（来源：{rule.source}）",
                        matched_rule=rule,
                    )

        # 4. Fail-Closed：含重定向、命令替换、未闭合引号、嵌套执行等不可安全评估的语法 → 至少返回 ask
        if not is_safe or not segments:
            return PermissionResult(
                decision="ask",
                rule="",
                source="fallback",
                reason="命令包含重定向、命令替换、嵌套执行或不可安全拆解的语法，需要人工确认",
            )

        # 5. 逐段检查 allow 规则与内置只读白名单；必须所有子段全部放行才整体 allow
        first_allow_result: PermissionResult | None = None
        for seg in segments:
            seg_allowed: PermissionResult | None = None
            for rule in self._allow_rules:
                if self._matches_tool_pattern(rule, "run_shell", None) and self._matches_shell_rule(
                    rule, seg, is_deny=False
                ):
                    seg_allowed = PermissionResult(
                        decision="allow",
                        rule=rule.raw,
                        source=rule.source,
                        reason=f"命中允许规则 {rule.raw}（来源：{rule.source}）",
                        matched_rule=rule,
                    )
                    break
            if seg_allowed is None and is_readonly_shell_command(seg, self.shell_kind):
                seg_allowed = PermissionResult(
                    decision="allow",
                    rule="builtin:readonly-shell",
                    source="builtin",
                    reason="命中内置只读 Shell 命令白名单",
                )
            if seg_allowed is None:
                if default_needs_approval:
                    return PermissionResult(
                        decision="ask",
                        rule="",
                        source="fallback",
                        reason=f"子命令 `{seg}` 未命中允许规则或只读白名单，需要人工确认",
                    )
                return PermissionResult(
                    decision="allow",
                    rule="",
                    source="fallback",
                    reason="未命中显式规则，默认放行",
                )
            if first_allow_result is None or (
                first_allow_result.source == "builtin" and seg_allowed.source != "builtin"
            ):
                first_allow_result = seg_allowed

        return first_allow_result or PermissionResult(
            decision="ask",
            rule="",
            source="fallback",
            reason="空命令需要人工确认",
        )

    def _matches_tool_pattern(self, rule: PermissionRule, tool_name: str, approval_key: str | None) -> bool:
        if fnmatch.fnmatchcase(tool_name, rule.tool_pattern):
            return True
        if rule.specifier is None and approval_key and fnmatch.fnmatchcase(approval_key, rule.tool_pattern):
            return True
        return False

    def _matches_shell_rule(self, rule: PermissionRule, segment: str, *, is_deny: bool) -> bool:
        if rule.specifier is None:
            return True
        if rule.legacy_blocked_fragment:
            frag_key = normalize_obfuscated(rule.legacy_blocked_fragment)
            if frag_key and frag_key in normalize_obfuscated(segment):
                return True
        norm_seg = _normalize_whitespace(segment)
        norm_spec = _normalize_whitespace(rule.specifier)
        if not norm_seg:
            return False
        if is_deny:
            return fnmatch.fnmatchcase(norm_seg.lower(), norm_spec.lower())
        return fnmatch.fnmatchcase(norm_seg, norm_spec)

    def _match_non_shell_rules(
        self,
        rules: Sequence[PermissionRule],
        tool_name: str,
        args: Mapping[str, Any],
        approval_key: str | None,
        *,
        is_allow: bool,
    ) -> PermissionRule | None:
        for rule in rules:
            if not self._matches_tool_pattern(rule, tool_name, approval_key):
                continue
            if rule.specifier is None:
                return rule
            if tool_name in FILE_TOOLS:
                if self._matches_file_specifier(rule.specifier, tool_name, args, is_allow=is_allow):
                    return rule
            elif tool_name == "web_fetch":
                if match_web_specifier(str(args.get("url") or ""), rule.specifier):
                    return rule
            elif tool_name == "mcp_call":
                if self._matches_mcp_specifier(rule.specifier, args, approval_key):
                    return rule
            else:
                # 兜底：若其他工具写了 specifier，按 approval_key 或常见主参数匹配
                target = approval_key or str(args.get("path") or args.get("url") or args.get("command") or "")
                if target and fnmatch.fnmatchcase(target, rule.specifier):
                    return rule
        return None

    def _matches_file_specifier(
        self,
        specifier: str,
        tool_name: str,
        args: Mapping[str, Any],
        *,
        is_allow: bool,
    ) -> bool:
        raw_path = args.get("path")
        if raw_path is None or str(raw_path).strip() == "":
            if tool_name in ("list_directory", "glob", "grep"):
                raw_path = "."
            else:
                return False
        candidates, in_ws = normalize_workspace_paths(str(raw_path), self.workspace)
        if not candidates:
            return False
        if is_allow:
            # allow 规则必须保证路径解析后仍在工作区内，且所有候选（含符号链接真实目标）均匹配
            if not in_ws:
                return False
            return all(
                match_path_glob(cand, specifier, case_sensitive=self.case_sensitive_paths)
                for cand in candidates
            )
        # deny / ask 规则：词法路径或符号链接真实路径任一命中即拦截（Fail-Closed）
        return any(
            match_path_glob(cand, specifier, case_sensitive=self.case_sensitive_paths)
            for cand in candidates
        )

    @staticmethod
    def _matches_mcp_specifier(specifier: str, args: Mapping[str, Any], approval_key: str | None) -> bool:
        targets: list[str] = []
        if approval_key:
            targets.append(approval_key)
        server = str(args.get("server") or "").strip()
        tool = str(args.get("tool") or "").strip()
        if server and tool:
            targets.append(f"{server}:{tool}")
            targets.append(f"{server}/{tool}")
        return any(fnmatch.fnmatchcase(t, specifier) for t in targets)

    @staticmethod
    def _deny_reason(rule: PermissionRule) -> str:
        origin = f"（来源：{rule.source}，{rule.origin}）" if rule.origin else f"（来源：{rule.source}）"
        return f"被权限规则 `{rule.raw}` 拒绝{origin}"


_DECISION_STYLE: dict[Decision, str] = {
    "deny": "bold red",
    "ask": "bold yellow",
    "allow": "bold green",
}
_SOURCE_LABELS: dict[RuleSource, str] = {
    "builtin": "内置 (builtin)",
    "user": "用户 (user)",
    "project": "项目 (project)",
    "local": "本地 (local)",
}


def render_permissions_overview(
    engine: PermissionEngine,
    *,
    mode: PermissionMode,
    mode_label_text: str,
    session_allowed: Iterable[str] = (),
    require_approval: Iterable[str] = (),
) -> Group:
    """渲染 /permissions 分组概览表：当前运行模式、加载的三层配置文件与全部规则及来源。"""
    items: list[Any] = [
        Text.assemble(
            ("当前运行模式：", "bold"),
            (f"{mode_label_text}（{mode}）", "cyan"),
        ),
    ]

    if engine.loaded_files:
        files_text = "、".join(f"{src}: {short_path(path)}" for src, path in engine.loaded_files)
    else:
        files_text = "无（未检测到 settings.yaml，仅使用内置与默认规则）"
    items.append(Text.assemble(("已加载配置文件：", "dim"), files_text))

    for warning in engine.warnings:
        items.append(Text(f"警告：{warning}", style="yellow"))

    grouped = engine.all_rules()
    table = Table(title="生效权限规则（优先级：deny > ask > allow）", title_justify="left")
    table.add_column("决策", no_wrap=True)
    table.add_column("规则", style="bold")
    table.add_column("来源", no_wrap=True)
    table.add_column("文件 / 说明", style="dim")

    row_count = 0
    for decision in ("deny", "ask", "allow"):
        for rule in grouped[decision]:
            origin_display = rule.origin or "-"
            if rule.source in ("user", "project", "local") and rule.origin:
                origin_display = short_path(Path(rule.origin))
            table.add_row(
                Text(decision, style=_DECISION_STYLE[decision]),
                Text(rule.raw),
                Text(_SOURCE_LABELS[rule.source]),
                Text(origin_display),
            )
            row_count += 1

    if row_count:
        items.append(table)
    else:
        items.append(Text("当前没有显式权限规则。", style="dim"))

    session_list = sorted(set(session_allowed))
    if session_list:
        items.append(Text.assemble(("本次会话始终允许：", "green"), ", ".join(session_list)))
    fallback_list = sorted(set(require_approval))
    if fallback_list:
        items.append(Text.assemble(("未命中规则时的默认确认工具：", "dim"), ", ".join(fallback_list)))
    items.append(
        Text(
            "内置只读 Shell 白名单已启用 · 修改 settings.yaml 后可执行 /permissions reload 热加载",
            style="dim",
        )
    )
    return Group(*items)

