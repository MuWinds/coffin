"""GEMM 的 M 台阶：``M % 4`` 还是 ``M % 8``？

Module: ``coffin/tools``。

逐算子计时里只有 GEMM 出现台阶：``M=1043`` 9.6 ms、``M=1052`` 0.7 ms（同样的
``3072x3072``）。这条探针把 M 从 1024 扫到 1064，逐个记下墙钟与 ``M % 8``，好定
"补到几的倍数"这个修法。

用法（卡上）：``python -m tools.probe_moss_gemm_m``。
"""

from __future__ import annotations

import sys
import time

import numpy as np


def main() -> int:
    """扫 M。

    Returns:
        0。
    """
    from cxrt import BF16
    from models.mossimage.rt import Eng

    eng = Eng(0)
    rng = np.random.default_rng(9)
    wq = eng.to_dev(np.ascontiguousarray(rng.standard_normal((3072, 3072), dtype=np.float32)
                                         * 0.01), BF16)
    print(f'{"M":>6} {"%8":>3} {"ms":>7} {"TFLOP/s":>8}', flush=True)
    for m in list(range(1024, 1065)) + [2048, 2049, 2050, 2051, 2052, 4096, 4100, 4101]:
        x = eng.to_dev(np.ascontiguousarray(rng.standard_normal((m, 3072), dtype=np.float32)
                                            * 0.01), BF16)
        best = 1e9
        for _ in range(2):
            t0 = time.perf_counter()
            eng.gemm(x, wq)
            eng.sync()
            best = min(best, time.perf_counter() - t0)
        fl = 2.0 * m * 3072 * 3072
        print(f'{m:6d} {m % 8:3d} {1000 * best:7.2f} {fl / best / 1e12:8.1f}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
