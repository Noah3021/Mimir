"""glob 匹配函数：`**`、花括号展开、字符类、大小写、match_basename（需求文档第 4.5、4.6 节）。"""
from __future__ import annotations

import pytest

from mimir.tools.search import MAX_BRACE_EXPANSIONS, expand_braces, glob_match

# ---------- expand_braces ----------


@pytest.mark.parametrize("pattern, expected", [
    ("*.py", ["*.py"]),
    ("*.{yaml,yml}", ["*.yaml", "*.yml"]),
    ("{a,b}{c,d}", ["ac", "ad", "bc", "bd"]),            # 多组：笛卡尔积
    ("{a,{b,c}}", ["a", "b", "c"]),                      # 嵌套
    ("x{a,{b,c}d}y", ["xay", "xbdy", "xcdy"]),
    ("{,x}y", ["y", "xy"]),                              # 空选项
    ("{a}", ["a"]),                                      # 只有一项（与 ripgrep 的 globset 一致）
    ("{a,a}", ["a"]),                                    # 去重
    ("a{b", ["a{b"]),                                    # 未配对的 { 按字面量
    ("a}b", ["a}b"]),                                    # 未配对的 } 按字面量
    ("a{b{c,d}", ["a{bc", "a{bd"]),                      # 未配对的 { 后面还有配对的组
    ("[{]x{1,2}", ["[{]x1", "[{]x2"]),                   # 字符类里的 { 不参与展开
    ("{[,]a,b}", ["[,]a", "b"]),                         # 字符类里的 , 不切分
    ("src/{a,b}/**/*.{ts,tsx}", ["src/a/**/*.ts", "src/a/**/*.tsx", "src/b/**/*.ts", "src/b/**/*.tsx"]),
])
def test_expand_braces(pattern, expected):
    assert expand_braces(pattern) == expected


def test_expand_braces_limit():
    """组合数爆炸时抛 ValueError，而不是耗尽内存。"""
    pattern = "{a,b}" * 11  # 2048 > MAX_BRACE_EXPANSIONS
    assert 2 ** 11 > MAX_BRACE_EXPANSIONS
    with pytest.raises(ValueError, match="花括号"):
        expand_braces(pattern)
    with pytest.raises(ValueError):
        glob_match(pattern, "a")


# ---------- glob_match（完整路径） ----------

# (pattern, path, 是否匹配)
FULL_CASES = [
    # ** 匹配零层或多层目录
    ("**/*.py", "a.py", True),
    ("**/*.py", "a/b.py", True),
    ("**/*.py", "a/b/c/d.py", True),
    ("**/*.py", "a/b.txt", False),
    ("**", "a", True),
    ("**", "a/b/c", True),
    ("**/x", "x", True),
    ("**/x", "a/b/x", True),
    ("**/x", "a/bx", False),
    ("a/**/b", "a/b", True),
    ("a/**/b", "a/x/b", True),
    ("a/**/b", "a/x/y/b", True),
    ("a/**/b", "ab", False),
    ("a/**/b", "a/xb", False),
    ("a/**", "a/b", True),
    ("a/**", "a/b/c", True),
    ("a/**", "a", False),                  # a/** 只匹配 a 下面的内容
    ("a/**", "ab/c", False),
    ("a/**/**/b", "a/b", True),            # 连续的 ** 等价于一个
    ("mimir/**/test_*.py", "mimir/test_x.py", True),
    ("mimir/**/test_*.py", "mimir/tools/sub/test_x.py", True),
    ("mimir/**/test_*.py", "tests/test_x.py", False),
    ("mimir/**/test_*.py", "mimir/x_test.py", False),
    # 不是完整一段的 ** 当作两个 *，不跨 /
    ("a**b", "axxb", True),
    ("a**b", "a/b", False),
    # * 和 ? 不跨 /
    ("*.py", "a.py", True),
    ("*.py", "a/b.py", False),             # glob 工具：*.py 只匹配第一层
    ("*", "a", True),
    ("*", "a/b", False),
    ("a/*.py", "a/b.py", True),
    ("a/*.py", "a/b/c.py", False),
    ("*/b.py", "a/b.py", True),
    ("?.py", "a.py", True),
    ("?.py", "ab.py", False),
    ("a?b", "a/b", False),
    # 花括号
    ("*.{yaml,yml}", "config.yaml", True),
    ("*.{yaml,yml}", "config.yml", True),
    ("*.{yaml,yml}", "config.json", False),
    ("*.{yaml,yml}", "sub/config.yml", False),
    ("{src,tests}/**/*.py", "tests/unit/a.py", True),
    ("{src,tests}/**/*.py", "docs/a.py", False),
    ("x{,.bak}", "x", True),
    ("x{,.bak}", "x.bak", True),
    ("{**/,}a.txt", "deep/dir/a.txt", True),  # 花括号里的 ** 展开后仍按完整一段处理
    ("a{b", "a{b", True),                   # 未配对的花括号按字面量
    # 字符类
    ("[abc].txt", "b.txt", True),
    ("[abc].txt", "d.txt", False),
    ("[a-c].txt", "b.txt", True),
    ("[a-c].txt", "B.txt", False),
    ("[!abc].txt", "d.txt", True),
    ("[!abc].txt", "a.txt", False),
    ("[^abc].txt", "d.txt", True),
    ("[]].txt", "].txt", True),             # 开头的 ] 是字面量
    ("[!]].txt", "a.txt", True),
    ("[*].txt", "*.txt", True),             # 字面量的特殊字符用字符类表示
    ("[*].txt", "a.txt", False),
    ("[[]x].txt", "[x].txt", True),
    ("[{]a}", "{a}", True),
    ("a[/]b", "a/b", False),                # 字符类永远不匹配 /
    ("a[!x]b", "a/b", False),
    ("a[b", "a[b", True),                   # 未配对的 [ 按字面量
    ("[z-a].txt", "[z-a].txt", True),       # 范围写反：整段按字面量
    ("[a-].txt", "-.txt", True),            # 末尾的 - 是字面量
    ("[\\].txt", "\\.txt", True),           # 字符类里的反斜杠是字面量
    # 正则特殊字符按字面量
    ("a.b", "a.b", True),
    ("a.b", "axb", False),
    ("a+b", "a+b", True),
    ("a+b", "aab", False),
    ("(x)", "(x)", True),
    ("(x)", "x", False),
    ("$x^", "$x^", True),
    ("a|b", "a|b", True),
    ("a|b", "a", False),
    # 大小写敏感（Windows 上也一样，与 ripgrep 一致）
    ("*.py", "A.PY", False),
    ("*.PY", "A.PY", True),
    ("README.md", "readme.md", False),
    # 中文、空格
    ("文档/*.md", "文档/说明.md", True),
    ("**/说明*.md", "a/b/说明 v2.md", True),
    ("**/说明*.md", "a/b/介绍.md", False),
    ("my dir/*.txt", "my dir/a b.txt", True),
    # 开头的 ./ 去掉
    ("./*.py", "a.py", True),
    ("././a/*.py", "a/b.py", True),
    # 完整匹配，不是前缀 / 子串
    ("a", "ab", False),
    ("b", "ab", False),
    ("a/b", "a/b/c", False),
    # 反斜杠不是转义符，也不是路径分隔符
    ("a\\*.py", "a/b.py", False),
]


@pytest.mark.parametrize("pattern, path, expected", FULL_CASES)
def test_glob_match_full_path(pattern, path, expected):
    assert glob_match(pattern, path) is expected


# ---------- glob_match（match_basename） ----------

BASENAME_CASES = [
    # 不含 / 时只和文件名比较，*.py 匹配任意层（与 rg --glob 一致）
    ("*.py", "a.py", True),
    ("*.py", "a/b/c.py", True),
    ("*.py", "a/b/c.txt", False),
    ("*.py", "a.py/b.txt", False),         # 只看最后一段
    ("*.{ts,tsx}", "src/ui/App.tsx", True),
    ("test_*", "tests/unit/test_a.py", True),
    ("**", "a/b/c", True),
    ("*.PY", "a/b.py", False),
    ("说明.md", "文档/说明.md", True),
    # 含 / 时仍和完整路径比较
    ("a/*.py", "a/b.py", True),
    ("a/*.py", "x/a/b.py", False),
    ("**/*.py", "a/b/c.py", True),
    ("{a/b,c}.py", "a/b.py", True),        # 花括号里含 / 也算含 /
    ("{a/b,c}.py", "x/c.py", False),
    ("./*.py", "x/a.py", True),            # 去掉 ./ 后不含 /
]


@pytest.mark.parametrize("pattern, path, expected", BASENAME_CASES)
def test_glob_match_basename(pattern, path, expected):
    assert glob_match(pattern, path, match_basename=True) is expected


def test_match_basename_off_by_default():
    assert glob_match("*.py", "a/b.py") is False
    assert glob_match("*.py", "a/b.py", match_basename=True) is True


def test_compiled_pattern_is_cached():
    """同一个 pattern 只编译一次（glob 工具会对成千上万个路径调用同一个 pattern）。"""
    from mimir.tools.search import _compile_glob

    _compile_glob.cache_clear()
    for i in range(50):
        glob_match("**/*.py", f"d{i}/f.py")
    info = _compile_glob.cache_info()
    assert info.misses == 1 and info.hits == 49
