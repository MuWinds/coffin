"""以「进程里根本不存在 numpy」为前提运行一个模块。

Module: ``coffin/tools``。``cxrt`` 的张量层已经从 numpy 搬到 :mod:`cxrt.xt`，
但「换完了」不能靠 grep 源码证明：只要有一条懒加载的 ``import numpy`` 躲在
``Tensor.numpy()``、``Array.from_numpy()`` 这一类桥里，表面上一切正常，实际仍然
依赖 numpy。这个入口在**任何模块导入之前**往 ``sys.meta_path`` 插一个阻断器，
让 ``numpy`` 在导入期直接抛 ``ImportError``，堆栈会指出是谁要它。

用法::

    python3 tools/numpy_ban.py cxrt.run_qwen35 --model ~/models/Qwen3.5-4B-int8-nk

退出码：目标模块自己的退出码；若某处硬要 numpy，会在导入期失败并带上堆栈。
"""

from __future__ import annotations

import runpy
import sys
import traceback


class NumpyBlocker:
    """把 ``numpy`` 及其子模块的导入一律拒掉。"""

    def find_spec(self, name: str, path: object = None, target: object = None) -> None:
        """拦截 ``numpy*`` 的导入。

        Args:
            name: 被导入的模块名。
            path: 父包路径（未用）。
            target: 目标模块（未用）。

        Raises:
            ImportError: 只要名字以 ``numpy`` 开头就抛，并把调用栈打出来。
        """
        del path, target
        if name.split(".")[0] != "numpy":
            return None
        print(f"[numpy-ban] somebody asked for {name!r}:", file=sys.stderr)
        traceback.print_stack(file=sys.stderr)
        raise ImportError(f"{name} is banned in this run (tools/numpy_ban.py)")


def main(argv: list[str] | None = None) -> int:
    """装上阻断器并运行 ``argv[0]`` 指定的模块。

    Args:
        argv: ``[模块名, 该模块的参数...]``；``None`` 取 ``sys.argv[1:]``。

    Returns:
        目标模块的退出码（正常跑完为 0）。

    Raises:
        SystemExit: 没给模块名时由 :mod:`argparse` 风格的用法提示退出。
    """
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        print("usage: python3 tools/numpy_ban.py <module> [args...]", file=sys.stderr)
        return 2
    module, rest = args[0], args[1:]
    sys.argv = [module] + rest
    sys.meta_path.insert(0, NumpyBlocker())
    try:
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


if __name__ == "__main__":                                  # pragma: no cover - 入口
    sys.exit(main())
