"""DiT 注意力的一种实现：分块 GEMM（张量核心）+ 掩码 + 行 softmax。

为什么另写一份：``qwenimg`` 里的 ``blk_attn`` 是纯 fp32 CUDA core 的 flash 版，
实测只有 0.1 TFLOP/s，而同一张卡上 ``eng.gemm`` 能到 27~30 TFLOP/s ——1024² 时
它一层吃掉 2.2 s，占了整层的九成。这里把同一套语义（``bound`` 上界 + 段内因果）
拆成三件事：

1. ``[J, nh, hd] → [nh, J, hd]`` 重排，每个头拿到连续的行；
2. 按行块算 ``Q·Kᵀ``（GEMM）→ ``mask_blk``（乘 scale、越界写 ``-inf``）→ 行 softmax；
3. ``P·V``（GEMM，V 先转置成 ``[hd, J]``）。

数学上与 ``blk_attn`` 逐元素等价，差别只在 ``Q·Kᵀ`` 和 softmax 之间的往返走了 bf16。
掩码语义与内核一致：``lim = bound[i]``，``qcausal[i]`` 时再夹到 ``i + 1``。

Module: ``models/qwenimage``。
"""

from __future__ import annotations

from cxrt import BF16, Array

from models.qwenimage.rt import Eng

RB = 512    # 行块大小：分数矩阵 [RB, J] bf16 在 1024² 下约 4 MB


def _head(a: Array, h: int, j: int, hd: int) -> Array:
    """取第 h 个头，视图成 ``[j, hd]``。

    Args:
        a: ``[nh, j, hd]``。
        h: 头号。
        j: 序列长度。
        hd: 头维。

    Returns:
        ``[j, hd]`` 视图（不复制）。
    """
    return a.view((int(a.shape[0]), j * hd)).rows(h, h + 1).view((j, hd))


def attn_gemm(eng: Eng, q: Array, k: Array, v: Array, bound: Array, qcausal: Array, *,
              scale: float, rb: int = RB) -> Array:
    """分块 GEMM 的块内因果注意力。

    Args:
        eng: 算子面。
        q: ``[J, nh, hd]`` bf16（已过 RoPE）。
        k: ``[J, nh, hd]`` bf16（已过 RoPE）。
        v: ``[J, nh, hd]`` bf16。
        bound: ``[J]`` int32，每行可见的 key 上界。
        qcausal: ``[J]`` int32，非零则该行夹到 ``j <= i``。
        scale: 分数缩放（``hd ** -0.5``）。
        rb: 行块大小。

    Returns:
        ``[J, nh, hd]`` bf16。
    """
    j, nh, hd = (int(x) for x in q.shape)
    qh = eng.qwen.split_heads(q, eng.empty((nh, j, hd), BF16))
    kh = eng.qwen.split_heads(k, eng.empty((nh, j, hd), BF16))
    vh = eng.qwen.split_heads(v, eng.empty((nh, j, hd), BF16))
    oh = eng.empty((nh, j, hd), BF16)
    sc = eng.empty((min(rb, j), j), BF16)

    for h in range(nh):
        vt = eng.moss.transpose(_head(vh, h, j, hd))        # [hd, j]
        qhh = _head(qh, h, j, hd)
        khh = _head(kh, h, j, hd)
        ohh = _head(oh, h, j, hd)
        for r0 in range(0, j, rb):
            n = min(rb, j - r0)
            s = sc.rows(0, n)
            eng.gemm(qhh.rows(r0, r0 + n), khh, s)           # [n, J]
            eng.qwen.mask_blk(s, bound, qcausal, r0, scale=scale)
            eng.moss.softmax(s)                             # 行内归一
            eng.gemm(s, vt, ohh.rows(r0, r0 + n))           # [n, hd]

    out = eng.empty((j, nh, hd), BF16)
    return eng.qwen.merge_heads(oh, out)
