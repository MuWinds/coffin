"""真 torch（CPU）跑同一份预量化 checkpoint，给出"参考文本"。

存在的理由：``cxrt.run_qwen35`` 永远装 ``cxrt.install`` 的壳，所以它开不出"真 torch"
这条路。验证壳的数值时需要一条**独立实现**的对照，而 cluster 上有 torch 2.1（CPU 足够，
40 层 MoE 一跑就是几秒）。这里刻意不装壳、用 ``quantized_load`` 把 int8 折成 bf16 稠密栈，
把同一段 prompt 跑一遍，作为壳输出的 oracle。

判据是"文本 + ids 逐 token 相同"，而不是浮点近似：两边权重来自同一次反量化的口径
（单次 f32 舍入），所以差异只可能出在算术实现上。

用法::

    PYTHONPATH=coffin COFFIN_BACKEND=reference \\
        python tools/probe_occamy_torch_ref.py --model <ckpt> -n 4
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch  # noqa: E402  （这里要的是真 torch，不是壳）

import quantized_load  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """命令行入口。

    Args:
        argv: 参数列表；``None`` 取 ``sys.argv[1:]``。

    Returns:
        ``0``。
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--raw", default="The capital of France is")
    ap.add_argument("-n", "--max-new", type=int, default=4)
    ap.add_argument("--max-seq", type=int, default=256)
    args = ap.parse_args(argv)

    root = Path(args.model)
    dev = torch.device("cpu")
    t0 = time.time()
    sd = quantized_load.load(root, device=dev, quant=False)
    print(f"[ref] tensors={len(sd)} in {time.time() - t0:.1f}s", flush=True)

    from models.qwen35 import Qwen35  # noqa: E402  （延后：它绑算子表 + 设备）

    t1 = time.time()
    model = Qwen35(root, max_seq=args.max_seq, bench=False, weights=sd)
    print(f"[ref] built in {time.time() - t1:.1f}s layers={len(model.layers)}", flush=True)

    from tokenizers import Tokenizer  # noqa: E402

    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    prompt = tok.encode(args.raw).ids
    print(f"[ref] prompt ids={prompt}", flush=True)

    model.reset()
    t2 = time.time()
    logits = model.prefill(prompt)
    print(f"[ref] prefill in {time.time() - t2:.1f}s", flush=True)
    top = torch.topk(logits.reshape(-1).float(), 5)
    print(f"[ref] first-token top5 ids={top.indices.tolist()} "
          f"vals={[round(v, 3) for v in top.values.tolist()]}", flush=True)

    out: list[int] = []
    for _ in range(args.max_new):
        nxt = int(logits.argmax().item())
        out.append(nxt)
        logits = model.logits(nxt)
    print(f"[text] {tok.decode(out, skip_special_tokens=False)!r}", flush=True)
    print(f"[ids] {out}", flush=True)
    return 0


if __name__ == "__main__":                                  # pragma: no cover - 入口
    raise SystemExit(main())
