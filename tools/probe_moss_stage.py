"""逐算子计时：找出 M=1043/1049 与 M=1052 之间那条 13 倍的台阶。

Module: ``coffin/tools``。

起因：同一进程里 DiT 前向 ``s=1052`` 是 0.41 s，``s=1049`` / ``s=1043`` 是 5.5 s。这条
探针把 DiT 用到的每一类算子在三个长度上各跑一遍（含 flash attention、GEMM、RMSNorm、
逐元素族、RoPE），计时带 ``sync``，两轮取小。哪个算子出台阶，就把范围缩到那一个内核。

用法（卡上）：``python -m tools.probe_moss_stage``。
"""

from __future__ import annotations

import sys
import time

import numpy as np

#: 要扫的序列长度：三个出问题的、两个参照的。
SIZES = (1043, 1049, 1052, 2048, 4096)


def main() -> int:
    """逐算子计时。

    Returns:
        0。
    """
    from cxrt import BF16, F32
    from models.mossimage.rt import Eng

    eng = Eng(0)
    print(f'[env] {eng.stats()}', flush=True)
    rng = np.random.default_rng(7)

    def bf(shape):
        return eng.to_dev(np.ascontiguousarray(rng.standard_normal(shape) * 0.1,
                                               dtype=np.float32), BF16)

    def timeit(fn, reps=2):
        best = 1e9
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            eng.sync()
            best = min(best, time.perf_counter() - t0)
        return 1000 * best

    w_q = bf((3072, 3072))
    w_f = bf((8192, 3072))
    gain = bf((128,))
    gain2 = bf((3072,))
    cos = eng.to_dev(np.ascontiguousarray(rng.standard_normal((4096, 128)), dtype=np.float32), F32)
    sin = eng.to_dev(np.ascontiguousarray(rng.standard_normal((4096, 128)), dtype=np.float32), F32)

    print(f'{"s":>6} {"gemm3072":>9} {"gemm8192":>9} {"rms":>8} {"rope":>8} {"flash":>9} '
          f'{"modul":>8} {"res":>7} {"situ":>8} {"cast":>7}', flush=True)
    for s in SIZES:
        x = bf((s, 3072))
        y = bf((s, 8192))
        hn = bf((s * 24, 128))
        q = bf((s, 24, 128))
        k = bf((s, 24, 128))
        v = bf((s, 24, 128))
        acc = bf((s, 3072))
        add = bf((s, 3072))
        g1 = bf((1, 3072))
        r = []
        r.append(timeit(lambda: eng.gemm(x, w_q)))
        r.append(timeit(lambda: eng.gemm(x, w_f)))
        r.append(timeit(lambda: eng.rms(hn, gain)))
        r.append(timeit(lambda: eng.attn.rope_apply(q, k, cos.rows(0, s), sin.rows(0, s),
                                                    rotary_dim=128)))
        r.append(timeit(lambda: eng.attn.flash_attn_bf16(q.view((1, s, 24, 128)),
                                                         k.view((1, s, 24, 128)),
                                                         v.view((1, s, 24, 128)))))
        r.append(timeit(lambda: eng.moss.modulate(acc, g1, g1)))
        r.append(timeit(lambda: eng.moss.res(acc, add, g1)))
        r.append(timeit(lambda: eng.moss.situ(y, y)))
        r.append(timeit(lambda: eng.moss.cast(x, F32)))
        print(f'{s:6d} ' + ' '.join(f'{v2:9.1f}' for v2 in r), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
