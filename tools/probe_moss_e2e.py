"""端到端对拍：torch 基准 vs 纯 cxrt 引擎，同一条初始噪声、同一条 prompt。

Module: ``coffin/tools``。

分两段跑在同一个进程里（不是同一条流，而是同一块卡先后）：

1. **基准**（``golden/`` 下的 ``textenc`` / ``dit`` / ``sched`` / ``vae``）：文本塔出条件、
   用 **CUDA 生成**的固定种子噪声跑 28 步 CFG、VAE 解码出 PNG；把初始噪声、条件位模式、
   最终 latent 全存成 ``.npy``。
2. **cxrt**：用同一份条件与同一份初始噪声，走本仓的文本塔／DiT／VAE/采样器。

这样比较链是「初始噪声 → latent → 像素」逐级对齐的，任何一级错了都能看出来。两边
不共用随机数生成器（torch 是 Philox、我们是 PCG64），所以初始噪声必须由基准导出。

用法（卡上）：``python -m tools.probe_moss_e2e``。
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np

MODEL = Path('/data/home/2024240384035/coffin-work/models/MOSS-Image-SFT')


def encode_text(tok, text: str) -> np.ndarray:
    """官方 chat 拼法。

    Args:
        tok: tokenizer。
        text: 用户 prompt。

    Returns:
        ``[S]`` int32。
    """
    s = '<|im_start|>user\n' + text + '<|im_end|>\n<|im_start|>assistant\n<think>\n'
    return np.asarray(tok.encode(s).ids, dtype=np.int32)


def rel(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """全局余弦与相对 L2 误差。

    Args:
        a: 结果。
        b: 基准。

    Returns:
        ``(cos, rel_l2)``。
    """
    fa, fb = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    cos = float((fa @ fb) / (np.linalg.norm(fa) * np.linalg.norm(fb) + 1e-12))
    return cos, float(np.linalg.norm(fa - fb) / (np.linalg.norm(fb) + 1e-12))


def to_px(img: np.ndarray) -> np.ndarray:
    """``[-1, 1]`` fp32 ``[3,H,W]`` → uint8。

    Args:
        img: 解码器输出。

    Returns:
        ``[H, W, 3]`` uint8。
    """
    return np.clip(np.round((np.clip(img, -1, 1).transpose(1, 2, 0) + 1) * 127.5), 0,
                   255).astype(np.uint8)


def save_png(px: np.ndarray, path: Path) -> None:
    """写 PNG。

    Args:
        px: ``[H, W, 3]`` uint8。
        path: 目标路径。
    """
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(px).save(path)


def main(argv: list[str] | None = None) -> int:
    """跑完整对拍。

    Args:
        argv: 命令行参数。

    Returns:
        0 通过；1 有偏差。
    """
    ap = argparse.ArgumentParser()
    ap.add_argument('--prompt', default='a photo of a corgi puppy sitting on a sandy beach '
                                        'at sunset, warm light')
    ap.add_argument('--negative', default='')
    ap.add_argument('--size', type=int, default=512)
    ap.add_argument('--steps', type=int, default=28)
    ap.add_argument('--guidance', type=float, default=3.0)
    ap.add_argument('--skip-layer', type=int, default=22)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--work', default='.')
    args = ap.parse_args(argv)

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'golden'))

    import torch

    from tokenizers import Tokenizer

    work = Path(args.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    hw = args.size // 16
    tok = Tokenizer.from_file(str(MODEL / 'tokenizer' / 'tokenizer.json'))
    pos_ids, neg_ids = encode_text(tok, args.prompt), encode_text(tok, args.negative)
    print(f'[ids] pos={len(pos_ids)} neg={len(neg_ids)} work={work}', flush=True)

    # ---------------------------------------------------------------- 基准
    from dit import AttentionFn, load_transformer
    from sched import Scheduler as GSched
    from textenc import load_text_encoder
    from vae import load_decoder

    dev = torch.device('cuda')
    t0 = time.time()
    enc = load_text_encoder(MODEL / 'text_encoder', dev)
    print(f'[g] text loaded {time.time() - t0:.1f}s', flush=True)
    with torch.no_grad():
        ctx = enc(torch.tensor(pos_ids, device=dev)).to(torch.bfloat16)
        nctx = enc(torch.tensor(neg_ids, device=dev)).to(torch.bfloat16)
    # bf16 的 ``.numpy()`` 在 torch 里不支持，存成 fp32（bf16→fp32 是精确的，回来再
    # 舍一次就是原值）。
    np.save(work / 'ctx.npy', ctx.float().cpu().numpy())
    np.save(work / 'nctx.npy', nctx.float().cpu().numpy())
    print(f'[g] cond {tuple(ctx.shape)} rms={ctx.float().pow(2).mean().sqrt().item():.3f}',
          flush=True)
    del enc
    gc.collect()
    torch.cuda.empty_cache()

    t0 = time.time()
    dit = load_transformer(MODEL / 'transformer', dev)
    print(f'[g] dit loaded {time.time() - t0:.1f}s', flush=True)
    attn = AttentionFn('bf16')
    sched = GSched(shift=5.0)
    ts = sched.set_timesteps(args.steps, device=dev)
    g = torch.Generator(device=dev).manual_seed(args.seed)
    lat = torch.randn(1, 128, hw, hw, generator=g, device=dev, dtype=torch.float32)
    np.save(work / 'lat0.npy', lat.cpu().numpy())
    skip = (args.skip_layer,) if args.skip_layer >= 0 else None
    t0 = time.time()
    with torch.no_grad():
        for i, t in enumerate(ts):
            cond = dit(lat, t, ctx[None], None, attn=attn).float()
            unc = dit(lat, t, nctx[None], None, skip_layers=skip, attn=attn).float()
            lat = sched.step(unc + args.guidance * (cond - unc), t, lat, i)
    print(f'[g] sampled {args.steps} steps in {time.time() - t0:.1f}s '
          f'std={lat.std().item():.3f}', flush=True)
    lat_g = lat.cpu().numpy()
    np.save(work / 'lat_golden.npy', lat_g)
    del dit
    gc.collect()
    torch.cuda.empty_cache()

    dec = load_decoder(MODEL / 'vae', dev)
    with torch.no_grad():
        z = dec.unpatch(dec.denorm(lat))
        img_g = dec(z).clamp(-1, 1)[0].float().cpu().numpy()
    px_g = to_px(img_g)
    save_png(px_g, work / 'golden.png')
    print(f'[g] vae {img_g.shape} saved golden.png', flush=True)
    del dec, z
    gc.collect()
    torch.cuda.empty_cache()

    # ---------------------------------------------------------------- cxrt
    from cxrt import BF16
    from cxrt.dtypes import bf16_to_f32
    from models.mossimage.dit import Dit
    from models.mossimage.rt import Eng
    from models.mossimage.sample import Scheduler
    from models.mossimage.text import TextTower
    from models.mossimage.vae import Vae

    eng = Eng(0)
    print(f'[x] {eng.stats()}', flush=True)
    bad = 0
    t0 = time.time()
    tower = TextTower(eng, MODEL / 'text_encoder', verbose=True)
    print(f'[x] text loaded {time.time() - t0:.1f}s', flush=True)
    t0 = time.time()
    ctx_x = tower.forward(pos_ids)
    nctx_x = tower.forward(neg_ids)
    print(f'[x] encode {time.time() - t0:.2f}s', flush=True)
    xb = bf16_to_f32(ctx_x.to_numpy())
    gb = np.load(work / 'ctx.npy')          # 存的是 fp32（bf16 位模式的无损展开）
    c1, r1 = rel(xb, gb)
    bad += 0 if c1 > 0.99 else 1
    print(f'  {"ok  " if c1 > 0.99 else "FAIL"} cond cos={c1:.6f} rel_l2={r1:.3e}', flush=True)
    del tower
    gc.collect()
    eng.trim()

    t0 = time.time()
    dit_x = Dit(eng, MODEL / 'transformer', verbose=True)
    print(f'[x] dit loaded {time.time() - t0:.1f}s', flush=True)
    sched_x = Scheduler(shift=5.0)
    tsteps = sched_x.set_timesteps(args.steps)
    print(f'[x] sigmas={[round(float(s), 4) for s in sched_x.sigmas]}', flush=True)
    lat0 = np.load(work / 'lat0.npy').astype(np.float32)
    lat_x = lat0.copy()
    t0 = time.time()
    for i, t in enumerate(tsteps):
        cond = dit_x.forward(lat_x, float(t), ctx_x)
        unc = dit_x.forward(lat_x, float(t), nctx_x,
                            skip_layers=(args.skip_layer,) if args.skip_layer >= 0 else ())
        lat_x = sched_x.step(unc + np.float32(args.guidance) * (cond - unc), i, lat_x)
        if i % 5 == 4 or i == len(tsteps) - 1:
            print(f'[x] step {i + 1}/{len(tsteps)} {time.time() - t0:.1f}s '
                  f'std={lat_x.std():.3f}', flush=True)
    np.save(work / 'lat_cxrt.npy', lat_x)
    # 阈值 0.98 而不是 0.99：28 步 CFG 的末段是混沌放大，基准把初值挪 3.5e-3 相对 RMS、
    # 自己跟自己跑都有 cos=0.9822（见 probe_moss_chaos.py）。拿 0.99 卡这条等于卡掷硬币。
    c2, r2 = rel(lat_x, lat_g)
    bad += 0 if c2 > 0.98 else 1
    print(f'  {"ok  " if c2 > 0.98 else "FAIL"} latent cos={c2:.6f} rel_l2={r2:.3e} '
          f'std={lat_x.std():.3f}/{lat_g.std():.3f}', flush=True)
    del dit_x
    gc.collect()
    eng.trim()

    t0 = time.time()
    vae_x = Vae(eng, MODEL / 'vae', verbose=True)
    z_x = vae_x.unpatch(vae_x.denorm(lat_x))
    img_x = vae_x.decode(z_x, verbose=True)[0]
    print(f'[x] vae {time.time() - t0:.1f}s', flush=True)
    px_x = to_px(img_x)
    save_png(px_x, work / 'cxrt.png')
    # 图像这一级是 VAE 卷积 + 8 bit 量化，不吃混沌放大，可以按 0.995 卡。
    c3, r3 = rel(img_x, img_g)
    bad += 0 if c3 > 0.995 else 1
    print(f'  {"ok  " if c3 > 0.995 else "FAIL"} image cos={c3:.6f} rel_l2={r3:.3e}', flush=True)
    d = np.abs(px_x.astype(np.int16) - px_g.astype(np.int16))
    print(f'[px] mean|d|={d.mean():.2f} p99={np.percentile(d, 99):.0f} '
          f'max={d.max()} frac>2={float((d > 2).mean()):.4f}', flush=True)
    print(f'[result] bad={bad}', flush=True)
    return 0 if bad == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
