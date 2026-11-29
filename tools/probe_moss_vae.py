"""VAE 对拍：纯 cxrt ``Vae`` vs torch 基准 ``vae.py``（同一 latent）。

Module: ``coffin/tools``。

两边都是 fp32，差异只来自累加顺序（cuDNN 的卷积 vs 本仓的逐输出点直卷积）和
SiLU/GroupNorm 的舍入点，所以这一层应当能到 ``rel_l2 < 1%``。超了就说明卷积的
padding/通道顺序或 mid 的 ``resnet → attention → resnet`` 顺序错了——那种错不报错，
只是图糊。

用法（卡上）：``python -m tools.probe_moss_vae [--size 64]``。
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np

MODEL = Path('/data/home/2024240384035/coffin-work/models/MOSS-Image-SFT')


def rel(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """全局余弦、相对 L2 误差、rms 比。

    Args:
        a: 设备结果。
        b: 基准结果。

    Returns:
        ``(cos, rel_l2, rms_ratio)``。
    """
    fa, fb = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    cos = float((fa @ fb) / (np.linalg.norm(fa) * np.linalg.norm(fb) + 1e-12))
    return cos, float(np.linalg.norm(fa - fb) / (np.linalg.norm(fb) + 1e-12)), \
        float(np.linalg.norm(fa) / np.linalg.norm(fb))


def main(argv: list[str] | None = None) -> int:
    """跑一次解码对拍。

    Args:
        argv: 命令行参数。

    Returns:
        0 通过；1 有偏差。
    """
    ap = argparse.ArgumentParser()
    ap.add_argument('--size', type=int, default=64, help='unpatch 之后的 latent 边长')
    ap.add_argument('--seed', type=int, default=11)
    args = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'golden'))

    import torch

    rng = np.random.default_rng(args.seed)
    z = rng.standard_normal((1, 32, args.size, args.size), dtype=np.float32)
    print(f'[cfg] z={z.shape} std={z.std():.4f}', flush=True)

    from vae import load_decoder

    dev = torch.device('cuda')
    t0 = time.time()
    dec = load_decoder(MODEL / 'vae', dev)
    print(f'[golden] loaded in {time.time() - t0:.1f}s', flush=True)
    t0 = time.time()
    with torch.no_grad():
        ref = dec(torch.from_numpy(z).to(dev)).float().cpu().numpy()
    print(f'[golden] decode {time.time() - t0:.2f}s out={ref.shape} '
          f'min={ref.min():.3f} max={ref.max():.3f}', flush=True)
    del dec
    gc.collect()
    torch.cuda.empty_cache()

    from models.mossimage.rt import Eng
    from models.mossimage.vae import Vae

    eng = Eng(0)
    print(f'[cxrt] {eng.stats()}', flush=True)
    t0 = time.time()
    vae = Vae(eng, MODEL / 'vae', verbose=True)
    print(f'[cxrt] loaded in {time.time() - t0:.1f}s', flush=True)
    t0 = time.time()
    got = vae.decode(z, verbose=True)
    print(f'[cxrt] decode {time.time() - t0:.2f}s', flush=True)

    c, r, br = rel(got, ref)
    ok = c > 0.99 and r < 1e-2
    print(f'  {"ok  " if ok else "FAIL"} vae: cos={c:.6f} rel_l2={r:.4e} rms_ratio={br:.4f} '
          f'got[min/max]={got.min():.3f}/{got.max():.3f} ref[min/max]={ref.min():.3f}/'
          f'{ref.max():.3f}', flush=True)
    print(f'[result] ok={ok}', flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
