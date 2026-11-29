"""分歧研究：28 步 CFG 轨迹对初值微扰有多敏感，以及我们的逐级偏差是不是纯放大。

Module: ``coffin/tools``。

端到端对拍里最终 latent 的 ``cos = 0.989``（``rel_l2 = 0.15``），而单步 DiT 的
``rel_l2`` 只有 ``3.5e-3``——看上去像错了什么。这一条实验把两件事分开：

* **基准自己**跑两遍，第二遍只把初值挪一个 ``3.5e-3`` 的相对 RMS（就是单步误差的量级），
  于是得到「同一套权重、同一份代码，仅初值不同」的放大曲线；
* 把我们的 28 步轨迹逐级贴上去。

如果两条曲线重合，说明 ``0.989`` 是流程本身的混沌放大，不是内核算错。条件与初值都从
``--work`` 里读（``ctx.npy`` / ``nctx.npy`` / ``lat0.npy``，由端到端探针导出），所以这里
不用装文本塔。

用法（卡上）：``python -m tools.probe_moss_chaos --work <e2e art 目录>``。
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np

MODEL = Path('/data/home/2024240384035/coffin-work/models/MOSS-Image-SFT')


def cos_of(a: np.ndarray, b: np.ndarray) -> float:
    """全局余弦。

    Args:
        a: 结果。
        b: 基准。

    Returns:
        余弦值。
    """
    fa, fb = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    return float((fa @ fb) / (np.linalg.norm(fa) * np.linalg.norm(fb) + 1e-12))


def main(argv: list[str] | None = None) -> int:
    """跑分歧研究。

    Args:
        argv: 命令行参数。

    Returns:
        0 总是（这是一条诊断，不是验收）。
    """
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True)
    ap.add_argument('--steps', type=int, default=28)
    ap.add_argument('--guidance', type=float, default=3.0)
    ap.add_argument('--skip-layer', type=int, default=22)
    ap.add_argument('--eps', type=float, default=3.5e-3, help='初值微扰的相对 RMS')
    args = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'golden'))

    import torch

    from dit import AttentionFn, load_transformer

    work = Path(args.work).resolve()
    lat0 = np.load(work / 'lat0.npy').astype(np.float32)
    ctx = np.load(work / 'ctx.npy').astype(np.float32)
    nctx = np.load(work / 'nctx.npy').astype(np.float32)
    print(f'[cfg] lat0={lat0.shape} ctx={ctx.shape}/{nctx.shape} eps={args.eps}', flush=True)

    step = np.arange(args.steps, dtype=np.float64)
    shift, total = 5.0, 1000
    v = np.linspace(1.0, shift / (total + shift - 1), args.steps)
    grid = shift * v / (1 + (shift - 1) * v)
    sig = np.concatenate((grid, [0.0])).astype(np.float32)
    ts = (sig[:-1] * total).astype(np.float32)

    def euler(x, preds, i):
        return (x + np.float32(sig[i + 1] - sig[i]) * preds).astype(np.float32)

    dev = torch.device('cuda')
    model = load_transformer(MODEL / 'transformer', dev)
    attn = AttentionFn('bf16')
    c_t = torch.from_numpy(ctx)[None].to(dev)
    n_t = torch.from_numpy(nctx)[None].to(dev)
    skip = (args.skip_layer,) if args.skip_layer >= 0 else None
    runs = {}
    for tag, lat in (('A', lat0),
                     ('B', lat0 + args.eps * lat0.std() *
                      np.random.default_rng(3).standard_normal(lat0.shape).astype(np.float32))):
        tr = [lat]
        cur = torch.from_numpy(lat.copy()).to(dev)
        t0 = time.time()
        with torch.no_grad():
            for i, t in enumerate(ts):
                tt = torch.tensor([float(t)], device=dev)
                cond = model(cur, tt, c_t, None, attn=attn).float()
                unc = model(cur, tt, n_t, None, skip_layers=skip, attn=attn).float()
                cur = torch.from_numpy(
                    euler(tr[-1], (unc + args.guidance * (cond - unc)).cpu().numpy(), i)).to(dev)
                tr.append(cur.cpu().numpy())
        runs[tag] = tr
        print(f'[g] run {tag} {time.time() - t0:.1f}s std={tr[-1].std():.4f}', flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    from cxrt import BF16
    from models.mossimage.dit import Dit
    from models.mossimage.rt import Eng

    eng = Eng(0)
    dit = Dit(eng, MODEL / 'transformer', verbose=True)
    ctx_d = eng.to_dev(ctx, BF16)
    nctx_d = eng.to_dev(nctx, BF16)
    tr = [lat0]
    t0 = time.time()
    for i, t in enumerate(ts):
        cond = dit.forward(tr[-1], float(t), ctx_d)
        unc = dit.forward(tr[-1], float(t), nctx_d,
                          skip_layers=(args.skip_layer,) if args.skip_layer >= 0 else ())
        tr.append(euler(tr[-1], unc + np.float32(args.guidance) * (cond - unc), i))
    print(f'[x] 28 steps {time.time() - t0:.1f}s', flush=True)

    print(f'{"step":>4} {"ours~A":>9} {"B~A":>9} {"ours~B":>9}', flush=True)
    for i in list(step.astype(int))[::4] + [args.steps]:
        print(f'{i:4d} {cos_of(tr[i], runs["A"][i]):9.5f} {cos_of(runs["B"][i], runs["A"][i]):9.5f} '
              f'{cos_of(tr[i], runs["B"][i]):9.5f}', flush=True)
    final_a, final_b = runs['A'][-1], runs['B'][-1]
    print(f'[final] ours~A={cos_of(tr[-1], final_a):.5f} B~A={cos_of(final_b, final_a):.5f}',
          flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
