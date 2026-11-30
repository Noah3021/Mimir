"""PyInstaller 打包用的入口脚本。

和 mimir/__main__.py 的区别：这个文件在包外面，用绝对导入，
不依赖"作为包内模块执行"的相对导入上下文，PyInstaller 把它当顶层脚本编译时才能正常工作。

mimir/__main__.py（python -m mimir 用）不受影响，继续保留。
"""
import sys

from mimir.cli import main

if __name__ == "__main__":
    sys.exit(main())
