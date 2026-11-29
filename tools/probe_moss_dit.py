"""DiT 对拍：纯 cxrt ``Dit`` vs torch 基准 ``dit.py``（同一 latent、同一条件、同一 sigma）。

Module: ``coffin/tools``。

两边都在层边界留快照（``layers[i]`` 的输出），所以偏差从哪一层开始、是逐层放大还是
某处爆掉，一眼能看出来。基准跑完立刻卸掉再装 cxrt 版本（各 9.5 GiB，装不下两份）。

条件用固定种子的 ``randn * 2``（与真实文本塔的 per-token rms ≈ 2 同量级）：
这一步只验 DiT 自身的数值路径，真要端到端就 ``--ctx-npy`` 喂真实条件。

用法（卡上）：``python -m tools.probe_moss_dit [--size 32]``。
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np

MODEL = Path('/data/home/2024240384035/coffin-work/models/MOSS-Image-SFT')

#: 留快照的层号：开头两层、每 8 层一个、最后一层。
SNAP = (0, 1, 3, 8, 16, 24, 32, 41)


def rel(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """两组数的全局余弦、相对 L2 误差与 rms。

    Args:
        a: 设备结果。
        b: 基准结果。

    Returns:
        ``(cos, rel_l2, rms_ratio)``。
    """
    fa, fb = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    cos = float((fa @ fb) / (np.linalg.norm(fa) * np.linalg.norm(fb) + 1e-12))
    return cos, float(np.linalg.norm(fa - fb) / (np.linalg.norm(fb) + 1e-12)), \
        float(np.linalg.norm(fa) / (np.linalg.norm(fb) + 1e-12))


def main(argv: list[str] | None = None) -> int:
    """跑一次单步对拍。

    Args:
        argv: 命令行参数。

    Returns:
        0 通过；1 有偏差。
    """
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', type=int, default=32, help='latent 边长（32 → 512 图）')
    ap.add_argument('--sigma', type=float, default=1.0)
    ap.add_argument('--ctx-len', type=int, default=110)
    ap.add_argument('--ctx-npy', default='')
    ap.add_argument('--seed', type=int, default=7)
    args = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'golden'))

    import torch

    from cxrt import BF16
    from cxrt.dtypes import bf16_bits, bf16_to_f32
    from models.mossimage.rt import Eng

    rng = np.random.default_rng(args.seed)
    lat = rng.standard_normal((1, 128, args.size, args.size), dtype=np.float32)
    if args.ctx_npy:
        raw = np.load(args.ctx_npy)
        ctx = raw.astype(np.float32) if raw.dtype != np.uint16 else bf16_to_f32(raw)
    else:
        ctx = (rng.standard_normal((args.ctx_len, 4096)) * 2.0).astype(np.float32)
    bits = bf16_bits(ctx)

    print(f'[cfg] lat={lat.shape} ctx={ctx.shape} sigma={args.sigma}', flush=True)

    # ---- 基准 ----
    from dit import AttentionFn, load_transformer

    dev = torch.device('cuda')
    t0 = time.time()
    model = load_transformer(MODEL / 'transformer', dev)
    print(f'[golden] loaded in {time.time() - t0:.1f}s', flush=True)
    snaps: dict[int, np.ndarray] = {}
    hooks = []
    for i in SNAP:
        def hook(module, inp, out, i=i):
            snaps[i] = out.float().cpu().numpy()
        hooks.append(model.layers[i].register_forward_hook(hook))
    t0 = time.time()
    with torch.no_grad():
        v = model(torch.from_numpy(lat).to(dev), torch.tensor([args.sigma], device=dev),
                  torch.from_numpy(ctx)[None].to(dev), None,
                  attn=AttentionFn('bf16'))
    ref = v.float().cpu().numpy()[0]
    print(f'[golden] fwd {time.time() - t0:.2f}s v_rms={np.linalg.norm(ref) / np.sqrt(ref.size):.4f} '
          f'absmax={np.abs(ref).max():.3f}', flush=True)
    for h in hooks:
        h.remove()
    del model
    gc.collect()
    torch.cuda.empty_cache()

    # ---- cxrt ----
    from models.mossimage.dit import Dit

    eng = Eng(0)
    print(f'[cxrt] {eng.stats()}', flush=True)
    t0 = time.time()
    dit = Dit(eng, MODEL / 'transformer', verbose=True)
    print(f'[cxrt] loaded in {time.time() - t0:.1f}s', flush=True)

    got: dict[int, np.ndarray] = {}
    mark = {'i': -1}
    orig = dit._block

    def wrapped(L, x, mod, s, cos, sin):
        orig(L, x, mod, s, cos, sin)
        mark['i'] += 1
        if mark['i'] in SNAP:
            got[mark['i']] = x.to_numpy().astype(np.float32) if x.dtype is not BF16 \
                else bf16_to_f32(x.to_numpy()).astype(np.float32)

    dit._block = wrapped
    ctx_dev = eng.to_dev(np.ascontiguousarray(bits), BF16)
    t0 = time.time()
    out = dit.forward(lat, args.sigma, ctx_dev)
    print(f'[cxrt] fwd {time.time() - t0:.2f}s', flush=True)
    dit._block = orig

    bad = 0
    for i in SNAP:
        if i not in snaps or i not in got:
            continue
        c, r, br = rel(got[i], snaps[i])
        ok = c > 0.99
        bad += 0 if ok else 1
        print(f'  {"ok  " if ok else "FAIL"} L{i:02d}: cos={c:.5f} rel_l2={r:.4e} '
              f'rms_ratio={br:.4f}', flush=True)
    c, r, br = rel(out[0], ref)
    ok = c > 0.99
    bad += 0 if ok else 1
    print(f'  {"ok  " if ok else "FAIL"} v   : cos={c:.5f} rel_l2={r:.4e} rms_ratio={br:.4f} '
          f'absmax={np.abs(out).max():.3f}/{np.abs(ref).max():.3f}', flush=True)
    print(f'[result] bad={bad}', flush=True)
    return 0 if bad == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
