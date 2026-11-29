"""``moss_abi.cu`` 的卡上数值探针：逐算子对拍 numpy 参考，不加载任何权重。

Module: ``coffin/tools``。

为什么先跑这一层：MOSS-Image 引擎把 GEMM 之外的活全压在这一族稠密算子上（逐元素、
转置、softmax、2D 卷积、分组归一化、上采样、GDN 前处理、稠密注意力）。这些算子的
参数是「按行广播的门 / srows=1 的调制 / 卷积的 padding 顺序」这类**错一格不报错、
只会出糊图**的东西，所以每个出口都要有一条独立的 numpy 参考路径。

用法（卡上，PYTHONPATH 指到 ``coffin``）：``python -m tools.probe_moss_ops``。
"""

from __future__ import annotations

import math
import sys

import numpy as np

from cxrt import Array, BF16, F32, I32
from cxrt.dtypes import bf16_bits, bf16_to_f32
from models.mossimage.rt import Eng

FAILS: list[str] = []


def _dev(eng: Eng, values: np.ndarray, dtype=F32) -> Array:
    """宿主 fp64/fp32 → 设备。

    Args:
        eng: 算子面。
        values: 宿主数组。
        dtype: 目标 dtype。

    Returns:
        设备数组。
    """
    return eng.to_dev(np.ascontiguousarray(values, dtype=np.float32), dtype)


def _host(a: Array) -> np.ndarray:
    """设备 → 宿主 fp32（bf16 走位模式转换）。

    Args:
        a: 设备数组。

    Returns:
        fp32 宿主数组。
    """
    v = a.to_numpy()
    return bf16_to_f32(v) if a.dtype is BF16 else v.astype(np.float32)


def check(tag: str, got: np.ndarray, want: np.ndarray, tol: float = 2e-3) -> None:
    """比较两个数组，超差记一条失败。

    Args:
        tag: 用例名。
        got: 设备结果。
        want: 参考。
        tol: 允许的最大绝对差（bf16 用例要放宽）。
    """
    g, w = np.asarray(got, dtype=np.float64), np.asarray(want, dtype=np.float64)
    if g.shape != w.shape:
        FAILS.append(f'{tag}: shape {g.shape} != {w.shape}')
        print(f'  FAIL {tag}: shape {g.shape} != {w.shape}', flush=True)
        return
    err = float(np.abs(g - w).max()) if g.size else 0.0
    ok = err <= tol and np.all(np.isfinite(g))
    print(f'  {"ok  " if ok else "FAIL"} {tag}: max_err={err:.3e}', flush=True)
    if not ok:
        FAILS.append(f'{tag}: max_err={err:.3e}')


def check_bf16(tag: str, eng: Eng, values: np.ndarray, tol: float = 2e-2) -> None:
    """bf16 往返：``fp32 → bf16 位 → fp32`` 应该就是就近取偶的舍入。

    Args:
        tag: 用例名。
        eng: 算子面。
        values: 输入。
        tol: 相对容差。
    """
    src = _dev(eng, values, BF16)
    check(tag, _host(src), bf16_to_f32(bf16_bits(values.astype(np.float32))), tol)


def main() -> int:
    """跑全部算子用例。

    Returns:
        0 全过；1 有失败。
    """
    eng = Eng(0)
    print(f'[env] {eng.stats()}', flush=True)
    rng = np.random.default_rng(20261129)

    print('[cast/搬]', flush=True)
    vals = rng.standard_normal((7, 13)).astype(np.float32)
    check_bf16('bf16 roundtrip', eng, vals)
    b = _dev(eng, vals, BF16)
    check('cast bf16->f32', _host(eng.moss.cast(b, F32)), bf16_to_f32(bf16_bits(vals)))
    check('cast f32->f32', _host(eng.moss.cast(_dev(eng, vals), F32)), vals)
    x = _dev(eng, rng.standard_normal((37, 53)))
    check('transpose', _host(eng.moss.transpose(x)), _host(x).T)

    print('[逐元素]', flush=True)
    out = _dev(eng, np.zeros((9, 11)))
    bias = _dev(eng, rng.standard_normal(11))
    base = rng.standard_normal((9, 11))
    out = _dev(eng, base.copy())
    check('add_bias', _host(eng.moss.add_bias(out, bias)), base + _host(bias)[None])
    gate1 = _dev(eng, rng.standard_normal((1, 11)))
    addv = rng.standard_normal((9, 11))
    res = _dev(eng, base.copy())
    check('res gate bcast', _host(eng.moss.res(res, _dev(eng, addv), gate1)),
          base + addv * _host(gate1)[0])
    gater = _dev(eng, rng.standard_normal((9, 11)))
    res = _dev(eng, base.copy())
    check('res gate rows', _host(eng.moss.res(res, _dev(eng, addv), gater)),
          base + addv * _host(gater))
    res = _dev(eng, base.copy())
    check('res plain', _host(eng.moss.res(res, _dev(eng, addv))), base + addv)
    scale1 = _dev(eng, rng.standard_normal((1, 11)) * 0.1)
    shift1 = _dev(eng, rng.standard_normal((1, 11)) * 0.1)
    check('modulate bcast', _host(eng.moss.modulate(_dev(eng, base), scale1, shift1)),
          base * (1 + _host(scale1)[0]) + _host(shift1)[0])
    # DiT 里那一对是 bf16 上的：广播路径要在 bf16 上也走一遍。
    bb = _dev(eng, base, BF16)
    s1 = _dev(eng, rng.standard_normal((1, 11)) * 0.1, BF16)
    h1 = _dev(eng, rng.standard_normal((1, 11)) * 0.1, BF16)
    want_bf = bf16_to_f32(bf16_bits(base.astype(np.float32))) * \
        (1 + bf16_to_f32(bf16_bits(_host(s1)[None].astype(np.float32)))[0]) + \
        bf16_to_f32(bf16_bits(_host(h1)[None].astype(np.float32)))[0]
    check('modulate bcast bf16', _host(eng.moss.modulate(bb, s1, h1)), want_bf, 5e-2)
    add2 = _dev(eng, addv, BF16)
    g2 = _dev(eng, rng.standard_normal((1, 11)), BF16)
    resb = _dev(eng, base, BF16)
    eg = bf16_to_f32(bf16_bits(_host(g2)[None].astype(np.float32)))[0]
    want_rb = bf16_to_f32(bf16_bits(base.astype(np.float32))) + \
        bf16_to_f32(bf16_bits(addv.astype(np.float32))) * eg
    check('res gate bcast bf16', _host(eng.moss.res(resb, add2, g2)), want_rb, 5e-2)
    scaler = _dev(eng, rng.standard_normal((9, 11)) * 0.1)
    shifter = _dev(eng, rng.standard_normal((9, 11)) * 0.1)
    check('modulate rows', _host(eng.moss.modulate(_dev(eng, base), scaler, shifter)),
          base * (1 + _host(scaler)) + _host(shifter))

    hid, gt = rng.standard_normal((6, 5)), rng.standard_normal((6, 5))
    want = (4.0 * np.tanh(gt / 4.0) / (1 + np.exp(-gt))) * (25.0 * np.tanh(hid / 25.0))
    check('situ', _host(eng.moss.situ(_dev(eng, hid), _dev(eng, gt))), want, 5e-3)
    silu = hid / (1 + np.exp(-hid))
    check('silu', _host(eng.moss.silu(_dev(eng, hid))), silu, 5e-3)
    sm = hid / (1 + np.exp(-gt))
    check('sigmoid_mul', _host(eng.moss.sigmoid_mul(_dev(eng, hid), _dev(eng, gt))), sm, 5e-3)
    probs = np.exp(hid - hid.max(1, keepdims=True))
    probs /= probs.sum(1, keepdims=True)
    check('softmax', _host(eng.moss.softmax(_dev(eng, hid.copy()))), probs, 5e-5)

    print('[embed / conv1d]', flush=True)
    table = rng.standard_normal((17, 4))
    ids = np.array([3, 0, 16, 3], dtype=np.int32)
    got = _host(eng.moss.embed(eng.to_dev(ids, I32), _dev(eng, table)))
    check('embed', got, table[ids])
    s, c = 6, 5
    act = rng.standard_normal((s, c))
    taps = rng.standard_normal((c, 4))
    # checkpoint 的 ``conv1d.weight`` 是 torch 布局 ``[C, 1, 4]``，即
    # ``out[t] = Σ_k w[k] * x[t - 3 + k]``（左 pad 3 的因果卷积）。
    want = np.zeros((s, c))
    for t in range(s):
        for ch in range(c):
            z = sum(taps[ch, k] * act[t - 3 + k, ch] for k in range(4) if t - 3 + k >= 0)
            want[t, ch] = z / (1 + math.exp(-z))
    check('conv1d4_silu', _host(eng.moss.conv1d4_silu(_dev(eng, act, BF16),
                                                     _dev(eng, taps))), want, 5e-2)

    print('[GDN split]', flush=True)
    nk, nv, dk, dv = 2, 4, 3, 3
    s = 3
    conv_dim = 2 * nk * dk + nv * dv
    act = rng.standard_normal((s, conv_dim))
    bq = rng.standard_normal((s, nv)) * 0.3
    aq = rng.standard_normal((s, nv)) * 0.3
    a_log = rng.standard_normal(nv) * 0.2
    dt_bias = rng.standard_normal(nv) * 0.2
    q = eng.empty((s, nv, dk), F32)
    k = eng.empty((s, nv, dk), F32)
    v = eng.empty((s, nv, dv), F32)
    g = eng.empty((s, nv), F32)
    beta = eng.empty((s, nv), F32)
    eng.moss.gdn_split(_dev(eng, act), _dev(eng, bq, BF16), _dev(eng, aq, BF16),
                       _dev(eng, a_log), _dev(eng, dt_bias), q, k, v, g, beta,
                       nk=nk, nv=nv, dk=dk, dv=dv)
    reps = nv // nk
    want_q = np.zeros((s, nv, dk))
    want_k = np.zeros((s, nv, dk))
    want_v = np.zeros((s, nv, dv))
    for t in range(s):
        for hv in range(nv):
            hk = hv // reps
            src_k = act[t, nk * dk + hk * dk:nk * dk + (hk + 1) * dk]
            src_q = act[t, hk * dk:(hk + 1) * dk]
            want_q[t, hv] = src_q / max(np.linalg.norm(src_q), 1e-6) / math.sqrt(dk)
            want_k[t, hv] = src_k / max(np.linalg.norm(src_k), 1e-6)
            want_v[t, hv] = act[t, 2 * nk * dk + hv * dv:2 * nk * dk + (hv + 1) * dv]
    check('gdn q', _host(q), want_q, 2e-3)
    check('gdn k', _host(k), want_k, 2e-3)
    check('gdn v', _host(v), want_v, 2e-6)
    gb = bf16_to_f32(bf16_bits(bq.astype(np.float32)))
    ab = bf16_to_f32(bf16_bits(aq.astype(np.float32)))
    check('gdn beta', _host(beta), 1 / (1 + np.exp(-gb)), 2e-3)
    sp = np.where(ab + dt_bias[None] > 20, ab + dt_bias[None], np.log1p(np.exp(ab + dt_bias[None])))
    check('gdn g', _host(g), -np.exp(a_log)[None] * sp, 2e-3)

    print('[attn]', flush=True)
    s, nh, nkv, hd = 6, 2, 1, 8
    q3 = rng.standard_normal((s, nh, hd))
    k3 = rng.standard_normal((s, nkv, hd))
    v3 = rng.standard_normal((s, nkv, hd))
    qb = bf16_to_f32(bf16_bits(q3.astype(np.float32)))
    kb = bf16_to_f32(bf16_bits(k3.astype(np.float32)))
    vb = bf16_to_f32(bf16_bits(v3.astype(np.float32)))
    for causal in (False, True):
        got = _host(eng.moss.attn(_dev(eng, q3, BF16), _dev(eng, k3, BF16),
                                  _dev(eng, v3, BF16), scale=hd ** -0.5, causal=causal)).reshape(
            s, nh, hd)
        want = np.zeros((s, nh, hd))
        for h in range(nh):
            hk = h * nkv // nh
            sc = qb[:, h] @ kb[:, hk].T * hd ** -0.5
            if causal:
                sc = np.where(np.arange(s)[None, :] > np.arange(s)[:, None], -np.inf, sc)
            sc = np.exp(sc - sc.max(1, keepdims=True))
            sc /= sc.sum(1, keepdims=True)
            want[:, h] = sc @ vb[:, hk]
        check(f'attn causal={causal}', got, want, 3e-2)

    print('[conv2d]', flush=True)
    for ks in (1, 3):
        cin, cout, hh, ww = 3, 4, 5, 7
        xs = rng.standard_normal((cin, hh, ww))
        ws = rng.standard_normal((cout, cin, ks, ks))
        bs = rng.standard_normal(cout)
        got = _host(eng.moss.conv2d(_dev(eng, xs), _dev(eng, ws), _dev(eng, bs),
                                    ks=ks, pad=ks // 2))
        want = np.zeros((cout, hh, ww))
        for co in range(cout):
            for y in range(hh):
                for xx2 in range(ww):
                    z = bs[co]
                    for ci in range(cin):
                        for ky in range(ks):
                            yy = y + ky - ks // 2
                            if yy < 0 or yy >= hh:
                                continue
                            for kx in range(ks):
                                x2 = xx2 + kx - ks // 2
                                if x2 < 0 or x2 >= ww:
                                    continue
                                z += xs[ci, yy, x2] * ws[co, ci, ky, kx]
                    want[co, y, xx2] = z
        check(f'conv2d ks={ks}', got, want, 2e-4)

    print('[groupnorm]', flush=True)
    for silu in (False, True):
        c, hh, ww, groups = 8, 3, 5, 2
        xs = rng.standard_normal((c, hh, ww))
        gam = rng.standard_normal(c) * 0.5 + 1
        bet = rng.standard_normal(c) * 0.5
        got = _host(eng.moss.groupnorm(_dev(eng, xs), _dev(eng, gam), _dev(eng, bet),
                                       groups=groups, eps=1e-6, silu=silu))
        want = np.zeros_like(xs)
        per = c // groups
        for gidx in range(groups):
            sl = slice(gidx * per, (gidx + 1) * per)
            m = xs[sl].mean()
            vv = xs[sl].var()
            yy = (xs[sl] - m) / math.sqrt(vv + 1e-6)
            for i in range(per):
                want[gidx * per + i] = yy[i] * gam[gidx * per + i] + bet[gidx * per + i]
        if silu:
            want = want / (1 + np.exp(-want))
        check(f'groupnorm silu={silu}', got, want, 1e-3)

    print('[upsample]', flush=True)
    c, hh, ww = 2, 3, 4
    xs = rng.standard_normal((c, hh, ww))
    check('upsample2x', _host(eng.moss.upsample2x(_dev(eng, xs))),
          np.repeat(np.repeat(xs, 2, axis=1), 2, axis=2))

    print(f'[result] fails={len(FAILS)}', flush=True)
    for f in FAILS:
        print(f'  - {f}', flush=True)
    return 0 if not FAILS else 1


if __name__ == '__main__':
    sys.exit(main())
