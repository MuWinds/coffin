"""文本塔对拍：纯 cxrt ``TextTower`` vs torch 基准 ``textenc.py``。

Module: ``coffin/tools``。

基准（``golden/textenc.py``，``--put`` 进来的那份 torch 实现，已与官方
``Qwen3_5Model`` 逐位对拍过）先跑一遍、把输出留成宿主 fp32 再整个卸掉，然后换
cxrt 版本跑同一批 token —— 15.9 GiB 的权重装不下两份。

用法（卡上）：``python -m tools.probe_moss_text``。
"""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import numpy as np

MODEL = Path('/data/home/2024240384035/coffin-work/models/MOSS-Image-SFT')

PROMPTS = (
    'a photo of a corgi puppy sitting on a sandy beach at sunset, warm light',
    '',
    'red apple',
)


def encode_text(tok, text: str) -> np.ndarray:
    """官方 chat 拼法（与 ``apply_chat_template(..., add_generation_prompt=True)`` 同）。

    Args:
        tok: tokenizer。
        text: 用户 prompt。

    Returns:
        ``[S]`` int32。
    """
    s = '<|im_start|>user\n' + text + '<|im_end|>\n<|im_start|>assistant\n<think>\n'
    return np.asarray(tok.encode(s).ids, dtype=np.int32)


def cos_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """逐行余弦相似度。

    Args:
        a: ``[S, H]``。
        b: ``[S, H]``。

    Returns:
        ``[S]``。
    """
    na = np.linalg.norm(a, axis=1) + 1e-12
    nb = np.linalg.norm(b, axis=1) + 1e-12
    return (a * b).sum(1) / (na * nb)


def main() -> int:
    """跑三组 prompt 的对拍。

    Returns:
        0 全部 cos >= 0.99；否则 1。
    """
    import torch

    from tokenizers import Tokenizer

    from cxrt import BF16
    from cxrt.dtypes import bf16_to_f32
    from models.mossimage.rt import Eng
    from models.mossimage.text import TextTower

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'golden'))

    tok = Tokenizer.from_file(str(MODEL / 'tokenizer' / 'tokenizer.json'))
    ids_all = [encode_text(tok, p) for p in PROMPTS]
    for p, ids in zip(PROMPTS, ids_all):
        print(f'[ids] {len(ids):3d} {p[:40]!r}', flush=True)

    print('[golden] loading torch text encoder', flush=True)
    from textenc import load_text_encoder

    dev = torch.device('cuda')
    t0 = time.time()
    enc = load_text_encoder(MODEL / 'text_encoder', dev)
    print(f'[golden] loaded in {time.time() - t0:.1f}s', flush=True)
    refs = []
    with torch.no_grad():
        for ids in ids_all:
            t0 = time.time()
            out = enc(torch.tensor(ids, device=dev)).float().cpu().numpy()
            refs.append(out)
            print(f'[golden] {len(ids)} tokens in {time.time() - t0:.2f}s '
                  f'rms={np.sqrt((out ** 2).mean()):.3f}', flush=True)
    del enc
    gc.collect()
    torch.cuda.empty_cache()
    print(f'[golden] released, torch reserved={torch.cuda.memory_reserved() / 2 ** 30:.1f} GiB',
          flush=True)

    eng = Eng(0)
    print(f'[cxrt] {eng.stats()}', flush=True)
    t0 = time.time()
    tower = TextTower(eng, MODEL / 'text_encoder', verbose=True)
    print(f'[cxrt] loaded in {time.time() - t0:.1f}s', flush=True)
    worst = 1.0
    for p, ids, ref in zip(PROMPTS, ids_all, refs):
        t0 = time.time()
        out = tower.forward(ids)
        got = bf16_to_f32(out.to_numpy()).astype(np.float64)
        want = ref.astype(np.float64)
        cs = cos_rows(got, want)
        err = float(np.abs(got - want).max())
        rms_g, rms_w = np.sqrt((got ** 2).mean()), np.sqrt((want ** 2).mean())
        worst = min(worst, float(cs.min()))
        print(f'[cmp] {len(ids):3d} tok {time.time() - t0:5.2f}s cos_min={cs.min():.6f} '
              f'cos_mean={cs.mean():.6f} max_err={err:.3e} rms={rms_g:.4f}/{rms_w:.4f} '
              f'{p[:30]!r}', flush=True)
        if cs.min() < 0.99:
            bad = np.argsort(cs)[:4]
            for b in bad:
                print(f'    tok {b:3d} cos={cs[b]:.4f} rms={np.linalg.norm(got[b]):.3f}/'
                      f'{np.linalg.norm(want[b]):.3f}', flush=True)
    print(f'[result] cos_min={worst:.6f}', flush=True)
    return 0 if worst >= 0.99 else 1


if __name__ == '__main__':
    sys.exit(main())
