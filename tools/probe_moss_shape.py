"""单步计时对拍：同一进程里交替跑两种序列长度，看步时差到底是形状还是卡的状态。

Module: ``coffin/tools``。

线上观察：``s = 1024 + 28 = 1052`` 时一步 0.81 s，``s = 1024 + 19 = 1043`` /
``1024 + 25 = 1049`` 时一步 5.9 s——**同一个作业、同一块卡**，差别只在文本 token 数。
而且同进程的文本塔编码也从 0.1 s 变成 0.6 s，说明是整个进程在慢，不像某个算子在挑
形状。这一条把两种长度放进**同一个进程**交替跑：如果仍然 7 倍，是形状/内核选择；如果
一样快，是卡或别的进程在抢。

用法（卡上）：``python -m tools.probe_moss_shape``。
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np

MODEL = Path('/data/home/2024240384035/coffin-work/models/MOSS-Image-SFT')


def main() -> int:
    """交替计时。

    Returns:
        0。
    """
    from cxrt import BF16
    from models.mossimage.dit import Dit
    from models.mossimage.rt import Eng

    eng = Eng(0)
    print(f'[env] {eng.stats()}', flush=True)
    dit = Dit(eng, MODEL / 'transformer', verbose=True)
    rng = np.random.default_rng(5)
    lat = rng.standard_normal((1, 128, 32, 32), dtype=np.float32)
    cases = {'s=1043': 19, 's=1049': 25, 's=1052': 28}
    ctxs = {k: eng.to_dev(np.ascontiguousarray(
        (rng.standard_normal((n, 4096)) * 2).astype(np.float32)), BF16)
        for k, n in cases.items()}
    for rep in range(4):
        line = []
        for k, ctx in ctxs.items():
            t0 = time.perf_counter()
            dit.forward(lat, 1000.0, ctx)
            eng.sync()
            line.append(f'{k}: {1000 * (time.perf_counter() - t0):7.1f} ms')
        print(f'[rep {rep}] ' + '  '.join(line), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
