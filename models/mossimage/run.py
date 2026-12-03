"""MOSS-Image 文生图入口（纯 cxrt，**不 import torch**）。

Module: ``coffin/models/mossimage``。

文本塔 → DiT 采样（CFG）→ FLUX.2 VAE 解码 → PNG。三块模型用完即卸，权重常驻设备、
激活 bf16（VAE 全 fp32）。三块其实装得下（合计 24976 MiB，见
``docs/COREX-NO-TORCH.md`` §8.8.1），这条一次性路径仍然按顺序装卸，理由是峰值最小：
文本塔 15139 MiB、DiT 9695 MiB、VAE 132 MiB。

Constraints:
    * 一次性的这条路径必须按顺序装卸：先文本塔（拿到条件），卸掉再装 DiT，采样完
      卸掉再装 VAE。要"全常驻"就起服务（``python3 -m entrypoints.cli.images``），
      它只在装得下时才这么干。
    * 初始噪声用 ``numpy`` 的 PCG64。**它不是 torch 的 Philox**，同 seed 不会复现
      基准的图；要对拍就 ``--latent-npy`` 直接喂基准导出的那份噪声。
    * DiT 的 uncond 分支跳过第 ``--skip-layer`` 层（官方 22），否则 CFG 两端会共模。
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from models.mossimage.pipeline import DEFAULT_MODEL, Pipeline, assert_torch_absent
from models.mossimage.rt import Eng, to_bf16


def log(msg: str) -> None:
    """带时间戳的一行日志。

    Args:
        msg: 内容。
    """
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def to_png(arr: np.ndarray, out: Path) -> np.ndarray:
    """``[-1, 1]`` fp32 ``[3, H, W]`` → 8 位 PNG。

    Args:
        arr: 解码器输出（未裁剪）。
        out: 目标路径。

    Returns:
        ``[H, W, 3]`` uint8。
    """
    from PIL import Image

    img = np.clip(arr, -1.0, 1.0)
    px = np.clip(np.round((img.transpose(1, 2, 0) + 1.0) * 127.5), 0, 255).astype(np.uint8)
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(px).save(out)
    return px


def main(argv: list[str] | None = None) -> int:
    """跑一次文生图。

    Args:
        argv: 命令行参数。

    Returns:
        进程退出码。
    """
    ap = argparse.ArgumentParser()
    ap.add_argument('--prompt', required=True)
    ap.add_argument('--negative', default='')
    ap.add_argument('--height', type=int, default=512)
    ap.add_argument('--width', type=int, default=512)
    ap.add_argument('--steps', type=int, default=20,
                    help='采样步数；默认 20 走二阶多步（比 Euler 28 步更准、更快，'
                         '见 docs/COREX-NO-TORCH.md §8.9）')
    ap.add_argument('--solver', default='multistep2', choices=('euler', 'multistep2'),
                    help='euler=官方的一阶格式；multistep2=二阶多步（默认）')
    ap.add_argument('--guidance', type=float, default=3.0)
    ap.add_argument('--skip-layer', type=int, default=22)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--out', default='out.png')
    ap.add_argument('--model', default=DEFAULT_MODEL)
    ap.add_argument('--device', type=int, default=0)
    ap.add_argument('--latent-npy', default='', help='固定的初始噪声（对拍基准用）')
    ap.add_argument('--dump-latent', default='', help='把最终 latent 存成 .npy')
    ap.add_argument('--no-vae', action='store_true', help='只采样，不解码')
    ap.add_argument('--verbose', action='store_true', help='每层/每步打印耗时')
    ap.add_argument('--fake-text', action='store_true', help='跳过文本塔（随机条件）')
    args = ap.parse_args(argv)

    from cxrt import BF16

    root = Path(args.model)
    eng = Eng(args.device)
    log(f'device: {eng.stats()}')
    assert_torch_absent('start')
    t_all = time.time()

    pipe = Pipeline(eng, root, keep=(), verbose=args.verbose)
    pos_ids = pipe.ids(args.prompt)
    neg_ids = pipe.ids(args.negative)
    log(f'prompt tokens={len(pos_ids)} neg={len(neg_ids)} '
        f'head={pipe.tok.decode(pos_ids[:20])!r}')

    if args.fake_text:
        rng = np.random.default_rng(args.seed)
        ctx = eng.to_dev(to_bf16(rng.standard_normal((len(pos_ids), 4096)) * 0.05), BF16)
        nctx = eng.to_dev(to_bf16(rng.standard_normal((len(neg_ids), 4096)) * 0.05), BF16)
        log('fake-text: 用随机条件代替文本塔')
    else:
        ctx, nctx = pipe.encode(args.prompt, args.negative)
    del pos_ids, neg_ids

    latent = None
    if args.latent_npy:
        latent = np.load(args.latent_npy).astype(np.float32)
        log(f'latent from {args.latent_npy}: {latent.shape}')

    def step(i, total, sigma, secs, lat):
        log(f'step {i + 1}/{total} sigma={sigma:.1f} {secs:.2f}s '
            f'std={lat.std():.3f} absmax={float(np.abs(lat).max()):.3f}')

    latents = pipe.sample(ctx, nctx, height=args.height, width=args.width,
                          steps=args.steps, guidance=args.guidance, seed=args.seed,
                          latent=latent, skip_layer=args.skip_layer, on_step=step,
                          solver=args.solver)
    del ctx, nctx
    if args.dump_latent:
        np.save(args.dump_latent, latents)
        log(f'latent saved to {args.dump_latent}')
    if args.no_vae:
        log(f'total {time.time() - t_all:.1f}s')
        return 0

    t0 = time.time()
    img = pipe.decode(latents)
    log(f'vae decoded {img.shape} in {time.time() - t0:.1f}s')
    px = to_png(img, Path(args.out))
    log(f'saved {args.out} ({px.shape[1]}x{px.shape[0]})')
    pipe.close()
    assert_torch_absent('end')
    log(f'total {time.time() - t_all:.1f}s')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
