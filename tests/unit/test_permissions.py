"""规则式权限引擎单元测试与安全绕过防护测试。"""
from __future__ import annotations

import pytest
import yaml

from mimir.permissions import (
    PermissionEngine,
    add_local_allow_rule,
    build_builtin_deny_rules,
    is_readonly_shell_command,
    load_permissions_settings,
    local_settings_path,
    match_path_glob,
    match_web_specifier,
    parse_rule,
    project_settings_path,
    split_shell_commands,
    suggest_project_rule,
    user_settings_path,
)

# ==================== 1. 规则解析 ====================


def test_parse_rule_valid_forms():
    r1 = parse_rule("run_shell", decision="allow", source="local")
    assert r1.tool_pattern == "run_shell"
    assert r1.specifier is None

    r2 = parse_rule("run_shell(git status*)", decision="allow", source="project")
    assert r2.tool_pattern == "run_shell"
    assert r2.specifier == "git status*"

    r3 = parse_rule("mcp__github__*", decision="ask", source="user")
    assert r3.tool_pattern == "mcp__github__*"
    assert r3.specifier is None

    r4 = parse_rule("edit_file(src/**/*.py)", decision="allow", source="local")
    assert r4.tool_pattern == "edit_file"
    assert r4.specifier == "src/**/*.py"


@pytest.mark.parametrize("bad", ["", "   ", "run_shell()", "(foo)", "run_shell(abc", "run_shell)abc"])
def test_parse_rule_invalid(bad):
    with pytest.raises(ValueError):
        parse_rule(bad, decision="allow")


# ==================== 2. 三层 settings.yaml 加载与合并 ====================


def test_load_three_layers_and_merge_semantics(tmp_path):
    home = tmp_path / "home"
    ws = tmp_path / "workspace"
    home.mkdir()
    ws.mkdir()

    user_file = user_settings_path(home)
    user_file.write_text(
        yaml.safe_dump(
            {
                "permissions": {
                    "default_mode": "default",
                    "allow": ["run_shell(pytest*)"],
                    "deny": ["read_file(.env*)"],
                },
                "sandbox": {"mode": "workspace-write"},
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    proj_file = project_settings_path(ws)
    proj_file.parent.mkdir(parents=True)
    proj_file.write_text(
        yaml.safe_dump(
            {
                "permissions": {
                    "default_mode": "accept-edits",
                    "ask": ["run_shell(git push*)"],
                    "deny": ["write_file(.env*)"],
                },
                "hooks": {},
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    local_file = local_settings_path(ws)
    local_file.write_text(
        yaml.safe_dump(
            {
                "permissions": {
                    "allow": ["edit_file(src/**)", "read_file(.env*)"],
                },
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    settings = load_permissions_settings(ws, mimir_home_dir=home)
    assert settings.default_mode == "accept-edits"
    assert settings.warnings == ()
    assert [src for src, _ in settings.loaded_files] == ["user", "project", "local"]
    assert [(r.raw, r.source) for r in settings.allow] == [
        ("run_shell(pytest*)", "user"),
        ("edit_file(src/**)", "local"),
        ("read_file(.env*)", "local"),
    ]
    assert [(r.raw, r.source) for r in settings.ask] == [("run_shell(git push*)", "project")]
    assert [(r.raw, r.source) for r in settings.deny] == [
        ("read_file(.env*)", "user"),
        ("write_file(.env*)", "project"),
    ]

    # 本地 allow 绝不能绕过用户/项目级 deny
    engine = PermissionEngine.from_workspace(ws, mimir_home_dir=home)
    res = engine.evaluate("read_file", {"path": ".env"}, default_needs_approval=False)
    assert res.decision == "deny"
    assert res.source == "user"
    assert res.rule == "read_file(.env*)"


def test_load_settings_handles_invalid_files_gracefully(tmp_path):
    home = tmp_path / "home"
    ws = tmp_path / "ws"
    home.mkdir()
    (ws / ".mimir").mkdir(parents=True)

    user_settings_path(home).write_text("permissions: [not-a-dict\n", encoding="utf-8")
    project_settings_path(ws).write_text(
        "permissions:\n"
        "  default_mode: bogus\n"
        "  allow:\n"
        "    - 123\n"
        "    - 'run_shell('\n"
        "    - 'run_shell(pytest*)'\n"
        "  deny: not-a-list\n",
        encoding="utf-8",
    )
    local_settings_path(ws).write_text("- just-a-list\n", encoding="utf-8")

    settings = load_permissions_settings(ws, mimir_home_dir=home)
    assert settings.default_mode is None
    assert [r.raw for r in settings.allow] == ["run_shell(pytest*)"]
    assert len(settings.warnings) >= 5


# ==================== 3. settings.local.yaml 原子写回（保注释与扩展段） ====================


def test_add_local_allow_rule_creates_and_is_idempotent(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()

    target, added = add_local_allow_rule(ws, "run_shell(pytest*)")
    assert added is True
    assert target == local_settings_path(ws)
    assert target.is_file()

    # 重复写入幂等
    _, added_again = add_local_allow_rule(ws, "run_shell(pytest*)")
    assert added_again is False

    loaded = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert loaded["permissions"]["allow"] == ["run_shell(pytest*)"]


def test_add_local_allow_rule_preserves_comments_and_other_sections(tmp_path):
    ws = tmp_path / "ws"
    target = local_settings_path(ws)
    target.parent.mkdir(parents=True)
    target.write_text(
        "# 顶部注释\n"
        "permissions:\n"
        "  # 默认模式注释\n"
        "  default_mode: accept-edits\n"
        "  allow:\n"
        '    - "run_shell(pytest*)"\n'
        "  deny:\n"
        '    - "read_file(.env*)"\n'
        "\n"
        "# 预留沙箱配置\n"
        "sandbox:\n"
        "  mode: workspace-write\n"
        "  network: false\n",
        encoding="utf-8",
    )

    _, added = add_local_allow_rule(ws, "edit_file(src/**)")
    assert added is True

    text = target.read_text(encoding="utf-8")
    assert "# 顶部注释" in text
    assert "# 默认模式注释" in text
    assert "# 预留沙箱配置" in text
    data = yaml.safe_load(text)
    assert data["permissions"]["default_mode"] == "accept-edits"
    assert data["permissions"]["allow"] == ["run_shell(pytest*)", "edit_file(src/**)"]
    assert data["permissions"]["deny"] == ["read_file(.env*)"]
    assert data["sandbox"] == {"mode": "workspace-write", "network": False}


@pytest.mark.parametrize(
    "initial",
    [
        "permissions:\n  allow: []\n",
        'permissions:\n  allow: ["run_shell(pytest*)"]\n',
        "permissions:\n  deny:\n    - 'read_file(.env*)'\n",
        "sandbox:\n  mode: read-only\n",
        "",
    ],
)
def test_add_local_allow_rule_various_existing_layouts(tmp_path, initial):
    ws = tmp_path / "ws"
    target = local_settings_path(ws)
    target.parent.mkdir(parents=True)
    target.write_text(initial, encoding="utf-8")

    _, added = add_local_allow_rule(ws, "run_shell(ruff check*)")
    assert added is True
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    assert "run_shell(ruff check*)" in data["permissions"]["allow"]


# ==================== 4. 优先级、文件防穿越、Web 与 MCP 匹配 ====================


def test_priority_deny_over_ask_over_allow_and_modes(tmp_path):
    ws = tmp_path / "ws"
    (ws / ".mimir").mkdir(parents=True)
    project_settings_path(ws).write_text(
        yaml.safe_dump(
            {
                "permissions": {
                    "allow": [
                        "run_shell(git push*)",
                        "edit_file(pyproject.toml)",
                        "write_file(.env*)",
                    ],
                    "ask": [
                        "run_shell(git push*)",
                        "edit_file(pyproject.toml)",
                        "run_shell(git status*)",
                    ],
                    "deny": [
                        "write_file(.env*)",
                        "run_shell(rm -rf /tmp/forbidden*)",
                    ],
                },
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    engine = PermissionEngine.from_workspace(ws, mimir_home_dir=tmp_path / "empty_home")

    # deny > ask > allow
    r_deny = engine.evaluate("write_file", {"path": ".env"}, mode="default", default_needs_approval=True)
    assert r_deny.decision == "deny"

    # deny 在 auto 和 accept-edits 模式下依然拦截
    assert engine.evaluate("write_file", {"path": ".env"}, mode="auto", default_needs_approval=True).decision == "deny"
    assert (
        engine.evaluate("write_file", {"path": ".env"}, mode="accept-edits", default_needs_approval=True).decision
        == "deny"
    )
    assert (
        engine.evaluate("run_shell", {"command": "rm -rf /"}, mode="auto", default_needs_approval=True).decision
        == "deny"
    )

    # ask > allow，且 ask > accept-edits 与内置只读白名单
    assert (
        engine.evaluate("run_shell", {"command": "git push origin main"}, mode="default", default_needs_approval=True)
        .decision
        == "ask"
    )
    assert (
        engine.evaluate(
            "edit_file", {"path": "pyproject.toml"}, mode="accept-edits", default_needs_approval=True
        ).decision
        == "ask"
    )
    assert (
        engine.evaluate("run_shell", {"command": "git status"}, mode="default", default_needs_approval=True).decision
        == "ask"
    )

    # auto 跳过 ask
    assert (
        engine.evaluate("run_shell", {"command": "git push origin main"}, mode="auto", default_needs_approval=True)
        .decision
        == "allow"
    )

    # accept-edits 自动放行工作区内其他文件编辑，但不放行工作区外路径或普通 Shell
    assert (
        engine.evaluate("edit_file", {"path": "src/app.py"}, mode="accept-edits", default_needs_approval=True).decision
        == "allow"
    )
    assert (
        engine.evaluate("edit_file", {"path": "../outside.py"}, mode="accept-edits", default_needs_approval=True)
        .decision
        == "ask"
    )
    assert (
        engine.evaluate("run_shell", {"command": "pytest"}, mode="accept-edits", default_needs_approval=True).decision
        == "ask"
    )


def test_file_path_traversal_and_case_defense(tmp_path):
    ws = tmp_path / "ws"
    (ws / "src" / "sub").mkdir(parents=True)
    (ws / ".mimir").mkdir(parents=True)
    project_settings_path(ws).write_text(
        yaml.safe_dump(
            {
                "permissions": {
                    "allow": ["edit_file(src/**)"],
                    "deny": ["read_file(.env*)", "edit_file(.env*)"],
                },
            }
        ),
        encoding="utf-8",
    )
    engine = PermissionEngine.from_workspace(ws, mimir_home_dir=tmp_path / "home", case_sensitive_paths=False)

    # 相对路径穿越 ./src/../.env、src/sub/../../.env、反斜杠、绝对路径、大小写变体全部拦截
    for sneaky in (
        ".env",
        "./.env",
        "./src/../.env",
        "src/sub/../../.env.local",
        r"src\..\.env",
        ".ENV",
        str(ws / ".env"),
    ):
        res = engine.evaluate("read_file", {"path": sneaky}, default_needs_approval=False)
        assert res.decision == "deny", f"failed to deny {sneaky!r}"

    # 正常 src/** 命中 allow
    assert engine.evaluate("edit_file", {"path": "src/sub/main.py"}, default_needs_approval=True).decision == "allow"
    # 穿越出工作区不能命中 allow
    assert engine.evaluate("edit_file", {"path": "src/../../outside.py"}, default_needs_approval=True).decision == "ask"


def test_path_glob_patterns():
    assert match_path_glob("src/a.py", "src/**/*.py")
    assert match_path_glob("src/a/b/c.py", "src/**/*.py")
    assert not match_path_glob("src/a/b/c.txt", "src/**/*.py")
    assert match_path_glob(".env.local", ".env*")
    assert match_path_glob("src/deep/file.py", "src/**")
    assert not match_path_glob("other/file.py", "src/**")


def test_web_fetch_and_mcp_matching(tmp_path):
    ws = tmp_path / "ws"
    (ws / ".mimir").mkdir(parents=True)
    project_settings_path(ws).write_text(
        yaml.safe_dump(
            {
                "permissions": {
                    "allow": [
                        "web_fetch(docs.python.org/**)",
                        "mcp__github__list_*",
                        "mcp_call(mcp__linear__get_issue)",
                    ],
                    "deny": [
                        "web_fetch(*.evil.com)",
                        "mcp__github__delete_*",
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    engine = PermissionEngine.from_workspace(ws, mimir_home_dir=tmp_path / "home")

    assert match_web_specifier("https://docs.python.org/3/library/os.html", "docs.python.org/**")
    assert match_web_specifier("https://sub.evil.com/path", "*.evil.com")
    assert not match_web_specifier("https://example.org/docs.python.org", "docs.python.org/**")

    assert (
        engine.evaluate("web_fetch", {"url": "https://docs.python.org/3/index.html"}, default_needs_approval=True)
        .decision
        == "allow"
    )
    assert (
        engine.evaluate("web_fetch", {"url": "https://api.evil.com/x"}, default_needs_approval=False).decision
        == "deny"
    )

    # 直接 MCP 工具与延迟网关 mcp_call 无缝互通
    assert (
        engine.evaluate("mcp__github__list_issues", {}, default_needs_approval=True).decision == "allow"
    )
    assert (
        engine.evaluate(
            "mcp_call", {"server": "github", "tool": "list_prs", "arguments": {}}, default_needs_approval=True
        ).decision
        == "allow"
    )
    assert (
        engine.evaluate(
            "mcp_call", {"server": "github", "tool": "delete_repo", "arguments": {}}, default_needs_approval=True
        ).decision
        == "deny"
    )
    assert (
        engine.evaluate(
            "mcp_call", {"server": "linear", "tool": "get_issue", "arguments": {}}, default_needs_approval=True
        ).decision
        == "allow"
    )


# ==================== 5. Shell 分段器、内置只读白名单与安全绕过测试 ====================


def test_split_shell_commands_quotes_and_operators():
    segs, safe = split_shell_commands('git status && echo "a && b | c" | head -n 5; ls -la')
    assert safe is True
    assert segs == ["git status", 'echo "a && b | c"', "head -n 5", "ls -la"]

    segs2, safe2 = split_shell_commands("ls 2>/dev/null && cat foo.txt 2>&1")
    assert safe2 is True
    assert segs2 == ["ls 2>/dev/null", "cat foo.txt 2>&1"]

    segs3, safe3 = split_shell_commands("git status\ngit diff --stat")
    assert safe3 is True
    assert segs3 == ["git status", "git diff --stat"]


@pytest.mark.parametrize(
    "cmd",
    [
        "ls -la",
        "dir",
        "pwd",
        "cat README.md",
        "head -n 20 file.py",
        "tail -n 10 app.log",
        "wc -l file.py",
        "stat file.py",
        "file binary.dat",
        "tree src",
        "which python",
        "where git",
        "type ls",
        "echo hello world",
        "printf '%s\\n' hi",
        "rg TODO mimir/",
        "grep -rn pattern src/",
        "fd '*.py' src",
        "find . -name '*.py' -maxdepth 3",
        "git status",
        "git status -s",
        "git -C subdir status",
        "git --no-pager diff HEAD~1",
        "git log --oneline -n 10",
        "git show HEAD:README.md",
        "git branch",
        "git branch -a",
        "git branch -r",
        "git branch -v",
        "git branch --show-current",
        "git branch --list 'feat/*'",
        "git rev-parse --abbrev-ref HEAD",
        "git ls-files",
        "git tag",
        "git tag -l 'v*'",
        "python --version",
        "node -v",
        "git --version",
        "pytest --version",
        "python -m pytest --version",
        "go version",
        "java -version",
        "git status && ls -la",
        "git log --oneline | head -n 5",
        "cat a.txt 2>/dev/null",
        "rg foo src | wc -l",
    ],
)
def test_readonly_shell_whitelist_allows_safe_commands(tmp_path, cmd):
    engine = PermissionEngine.from_workspace(tmp_path, mimir_home_dir=tmp_path / "home")
    res = engine.evaluate("run_shell", {"command": cmd}, default_needs_approval=True)
    assert res.decision == "allow", f"expected allow for {cmd!r}, got {res}"


@pytest.mark.parametrize(
    "cmd",
    [
        # 复合命令夹带破坏性子命令
        "git status && rm -rf src",
        "ls; touch hacked.txt",
        "pwd || mkdir evil",
        # 输出重定向写文件
        "cat a.txt > b.txt",
        "echo hacked >> README.md",
        "ls 2> err.log",
        "ls > /dev/null_evil",
        "ls >/dev/null > evil.txt",
        # 命令替换与进程替换
        "echo $(whoami)",
        'echo "$(rm -rf src)"',
        "echo `whoami`",
        "cat <(whoami)",
        "echo hi >(cat)",
        # 未闭合引号与子 shell
        "echo 'unclosed",
        'ls "unclosed',
        "(ls && rm -rf src)",
        # 嵌套执行
        "eval 'ls'",
        "exec ls",
        "git ls-files | xargs rm",
        "FOO=1 eval ls",
        # 危险标志绕过
        "find . -delete",
        "find . -exec rm {} \\;",
        "find . -execdir sh {} +",
        "find . -ok rm {} \\;",
        "find . -fprint out.txt",
        "fd . -x rm",
        "fd . --exec-batch rm",
        "rg foo --pre=evil",
        "tree -o dump.txt",
        # git 变更/危险配置绕过
        "git branch -D main",
        "git branch -d feat",
        "git branch -m old new",
        "git branch new-branch-name",
        "git tag v1.0",
        "git tag -d v1.0",
        "git -c core.pager=evil log",
        "git diff --output=patch.diff",
        "git diff --ext-diff",
        # 伪造版本查询执行任意脚本
        "./evil.sh --version",
        "../malicious -v",
    ],
)
def test_bypass_attempts_never_auto_allowed(tmp_path, cmd):
    engine = PermissionEngine.from_workspace(tmp_path, mimir_home_dir=tmp_path / "home")
    res = engine.evaluate("run_shell", {"command": cmd}, default_needs_approval=True)
    assert res.decision == "ask", f"bypass attempt {cmd!r} must NOT be allowed, got {res}"


@pytest.mark.parametrize(
    "cmd",
    [
        "rm -rf /",
        "RM -RF /",
        "rm -fr /",
        "sudo rm -rf / --no-preserve-root",
        "rm  -rf /",
        "r'm' -rf /",
        'r"m" -rf /',
        "\\rm -rf /",
        "r^m -rf /",
        "echo ok &&\n rm -rf /",
        "echo $(rm -rf /)",
        ":(){ :|:& };:",
        ": ( ) { : | : & } ; :",
        "FORMAT  C:",
        "mkfs.ext4 /dev/sda1",
    ],
)
def test_builtin_high_risk_shell_deny_blocks_obfuscation(tmp_path, cmd):
    engine = PermissionEngine.from_workspace(tmp_path, mimir_home_dir=tmp_path / "home")
    res = engine.evaluate("run_shell", {"command": cmd}, mode="auto", default_needs_approval=True)
    assert res.decision == "deny", f"high-risk command {cmd!r} must be denied, got {res}"
    assert res.source == "builtin"


def test_legacy_blocked_patterns_translation_and_dedup(tmp_path):
    rules = build_builtin_deny_rules(["rm -rf /", "dd if=/dev/zero", "", "   "])
    # rm -rf / 与内置规则去重，dd if=/dev/zero 被转译为内置规则
    raws = [r.raw for r in rules]
    assert raws.count("run_shell(rm -rf /)") == 1
    assert "run_shell(dd if=/dev/zero)" in raws

    engine = PermissionEngine.from_workspace(
        tmp_path, mimir_home_dir=tmp_path / "home", blocked_patterns=["dd if=/dev/zero"]
    )
    assert engine.evaluate("run_shell", {"command": "dd  if=/dev/zero of=/dev/sda"}).decision == "deny"
    # 正常命令不误拦
    assert engine.evaluate("run_shell", {"command": "rm -rf ./build"}, default_needs_approval=True).decision == "ask"


def test_user_allow_combined_with_readonly_and_fail_closed(tmp_path):
    ws = tmp_path / "ws"
    (ws / ".mimir").mkdir(parents=True)
    local_settings_path(ws).write_text(
        yaml.safe_dump({"permissions": {"allow": ["run_shell(pytest*)"]}}),
        encoding="utf-8",
    )
    engine = PermissionEngine.from_workspace(ws, mimir_home_dir=tmp_path / "home")

    # 多段：只读 + 显式 allow -> allow
    assert (
        engine.evaluate("run_shell", {"command": "git status && pytest -q"}, default_needs_approval=True).decision
        == "allow"
    )
    # 含额外空格依然命中
    assert (
        engine.evaluate("run_shell", {"command": "  pytest   -q  "}, default_needs_approval=True).decision == "allow"
    )
    # 夹带未授权段 -> ask
    assert (
        engine.evaluate("run_shell", {"command": "pytest -q && rm -rf build"}, default_needs_approval=True).decision
        == "ask"
    )
    # 含输出重定向 -> fail-closed -> ask
    assert (
        engine.evaluate("run_shell", {"command": "pytest -q > report.txt"}, default_needs_approval=True).decision
        == "ask"
    )


def test_is_readonly_shell_command_direct():
    assert is_readonly_shell_command("ls -la") is True
    assert is_readonly_shell_command("pytest -q") is False
    assert is_readonly_shell_command("git commit -m hi") is False


# ==================== 6. 建议规则生成 ====================


@pytest.mark.parametrize(
    "tool_name, args, approval_key, expected",
    [
        ("run_shell", {"command": "pytest -q tests/unit"}, None, "run_shell(pytest*)"),
        ("run_shell", {"command": "python -m pytest tests/"}, None, "run_shell(python -m pytest*)"),
        ("run_shell", {"command": "git push origin feat"}, None, "run_shell(git push*)"),
        ("run_shell", {"command": "npm run test -- --watch"}, None, "run_shell(npm run test*)"),
        ("run_shell", {"command": "rm -rf build"}, None, None),
        ("run_shell", {"command": "pytest -q && echo ok"}, None, None),
        ("run_shell", {"command": "pytest -q > out.log"}, None, None),
        ("run_shell", {"command": "python script.py"}, None, None),
        ("edit_file", {"path": "src/app/main.py"}, None, "edit_file(src/app/**)"),
        ("edit_file", {"path": "pyproject.toml"}, None, "edit_file(pyproject.toml)"),
        ("write_file", {"path": "../outside.py"}, None, None),
        ("web_fetch", {"url": "https://docs.python.org/3/library/os.html"}, None, "web_fetch(docs.python.org/**)"),
        (
            "mcp_call",
            {"server": "github", "tool": "create_issue"},
            "mcp__github__create_issue",
            "mcp__github__create_issue",
        ),
        ("mcp__github__create_issue", {}, None, "mcp__github__create_issue"),
    ],
)
def test_suggest_project_rule(tmp_path, tool_name, args, approval_key, expected):
    assert (
        suggest_project_rule(tool_name, args, workspace=tmp_path, approval_key=approval_key)
        == expected
    )


# ==================== 7. 边界场景补充（覆盖率与跨平台兼容） ====================


def test_shell_comments_line_continuation_heredoc_and_windows_discard():
    segs, safe = split_shell_commands("ls -la # list files\npwd", "bash")
    assert safe is True
    assert segs == ["ls -la", "pwd"]

    segs2, safe2 = split_shell_commands("git \\\nstatus", "bash")
    assert safe2 is True
    assert segs2 == ["git  status"]

    _, safe_heredoc = split_shell_commands("cat <<EOF\nhi\nEOF", "bash")
    assert safe_heredoc is False

    _, safe_bg = split_shell_commands("sleep 10 &", "bash")
    assert safe_bg is False

    segs_win, safe_win = split_shell_commands("dir 2>nul", "cmd")
    assert safe_win is True
    assert segs_win == ["dir 2>nul"]
    assert is_readonly_shell_command("dir 2>nul", "cmd") is True

    segs_pwsh, safe_pwsh = split_shell_commands("ls 2>$null", "pwsh")
    assert safe_pwsh is True
    assert is_readonly_shell_command("ls 2>$null", "pwsh") is True

    segs_esc, safe_esc = split_shell_commands(r'echo "hello \"world\""', "bash")
    assert safe_esc is True
    assert is_readonly_shell_command(segs_esc[0], "bash") is True


def test_glob_char_class_and_web_full_url():
    assert match_path_glob("file1.py", "file[0-9].py")
    assert match_path_glob("filea.py", "file[!0-9].py")
    assert not match_path_glob("file1.py", "file[!0-9].py")
    assert match_path_glob("ab.py", "a?.py")
    assert match_path_glob("a[b.py", "a[b.py")
    assert not match_path_glob("", "*.py")

    assert match_web_specifier(
        "https://docs.python.org/3/library/os.html?foo=1",
        "https://docs.python.org/3/**",
    )
    assert not match_web_specifier("", "docs.python.org")


def test_git_readonly_extra_flags():
    assert is_readonly_shell_command("git --git-dir=.git status") is True
    assert is_readonly_shell_command("git branch --merged main --format=%(refname:short)") is True
    assert is_readonly_shell_command("git tag -n5 --sort=-creatordate --contains HEAD") is True
    assert is_readonly_shell_command("git --version") is True
    assert is_readonly_shell_command("git") is False
    assert is_readonly_shell_command("git tag --unknown-flag") is False
    assert is_readonly_shell_command("git branch --unknown-flag") is False


def test_add_local_allow_rule_errors_and_inline_comment(tmp_path):
    ws = tmp_path / "ws"
    target = local_settings_path(ws)
    target.parent.mkdir(parents=True)

    target.write_text("permissions: {}\n", encoding="utf-8")
    _, added = add_local_allow_rule(ws, "run_shell(pytest*)")
    assert added is True

    target.write_text("permissions:\n  allow: [] # 保留注释\n", encoding="utf-8")
    _, added2 = add_local_allow_rule(ws, "run_shell(ruff*)")
    assert added2 is True
    assert "# 保留注释" in target.read_text(encoding="utf-8")

    target.write_text("- not-a-mapping\n", encoding="utf-8")
    with pytest.raises(ValueError, match="YAML 映射"):
        add_local_allow_rule(ws, "run_shell(pytest*)")

    target.write_text("permissions: invalid\n", encoding="utf-8")
    with pytest.raises(ValueError, match="permissions"):
        add_local_allow_rule(ws, "run_shell(pytest*)")


def test_engine_introspection_and_misc_tools(tmp_path):
    ws = tmp_path / "ws"
    (ws / ".mimir").mkdir(parents=True)
    project_settings_path(ws).write_text(
        yaml.safe_dump(
            {
                "permissions": {
                    "default_mode": "default",
                    "allow": ["list_directory(.)", "custom_tool(foo*)"],
                    "ask": ["custom_tool(bar*)"],
                }
            }
        ),
        encoding="utf-8",
    )
    engine = PermissionEngine.from_workspace(ws, mimir_home_dir=tmp_path / "home")
    assert engine.default_mode == "default"
    assert len(engine.loaded_files) == 1
    assert engine.warnings == ()
    grouped = engine.all_rules()
    assert len(grouped["deny"]) >= 5
    assert len(grouped["ask"]) == 1
    assert len(grouped["allow"]) == 2

    # list_directory 省略 path 默认按 "." 匹配
    assert engine.evaluate("list_directory", {}, default_needs_approval=True).decision == "allow"
    # 通用工具兜底匹配与默认放行回退
    assert engine.evaluate("custom_tool", {"command": "foobar"}, default_needs_approval=True).decision == "allow"
    assert engine.evaluate("custom_tool", {"command": "barbaz"}, default_needs_approval=False).decision == "ask"
    assert engine.evaluate("unknown_tool", {}, default_needs_approval=False).decision == "allow"
    assert engine.evaluate("run_shell", {"command": ""}, default_needs_approval=True).decision == "ask"
    assert engine.evaluate("run_shell", {"command": "pytest"}, default_needs_approval=False).decision == "allow"
    assert engine.check_shell_deny("") is None

