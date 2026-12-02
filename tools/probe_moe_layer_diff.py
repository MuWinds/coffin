"""一层 SparseMoE 的逐站差分：真 torch（CPU）对 ``cxrt.install`` 壳。

存在的理由：``occamy-1.0-W8A8-nk``（40 层、256 专家、top-8）在壳下跑完整模型时吐的是
乱码，而同一份 checkpoint 用真 torch 跑是 ``' Paris, a city'``。整模型比不出来是哪一站
坏掉，所以把**一层**拎出来，比较 route 权重 / route 下标 / 共享专家 / 专家输出 /
最终输出这五站——哪一站先分叉就定位到哪。

用法::

    # 壳（无 torch 进程，走 cxrt/xt 宿主路径）
    PYTHONPATH=coffin python tools/probe_moe_layer_diff.py --model <ckpt> --mode shim

    # 真 torch（同一份权重、同一份输入，做 oracle）
    PYTHONPATH=coffin python tools/probe_moe_layer_diff.py --model <ckpt> --mode ref

两边的权重来源不同（壳走 ``dense_weights.load_dense`` 的融合反量化，ref 走
``quantized_load`` 的 torch 反量化），逐位一致是设计口径；若不一致，先怀疑权重。

历史上这条探测抓到的真问题：``load_dense`` 只折二维 int8，三维专家栈 ``[E, N, K]``
被原样当成 bf16 权重喂进 ``_experts_dense``，专家输出直接炸到 1e7 量级。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))


def _dump(tag: str, value) -> None:
    """把张量的形状、绝对值均值、前 8 个值打成一行 JSON。"""
    vals = [float(v) for v in value.reshape(-1).tolist()]
    print("DIFF", json.dumps({
        "tag": tag,
        "shape": list(value.shape),
        "abs_mean": round(sum(abs(v) for v in vals) / max(len(vals), 1), 6),
        "head": [round(v, 5) for v in vals[:8]],
    }), flush=True)


def main(argv: list[str] | None = None) -> int:
    """命令行入口。

    Args:
        argv: 参数列表；``None`` 取 ``sys.argv[1:]``。

    Returns:
        ``0``。
    """
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=("ref", "shim"), required=True)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--kind", default="batch")
    args = ap.parse_args(argv)

    if args.mode == "shim":
        import cxrt.install as inst

        inst.install()

    import torch

    root = Path(args.model)
    if args.mode == "ref":
        import quantized_load

        sd = quantized_load.load(root, device=torch.device("cpu"), quant=False)
    else:
        from cxrt import dense_weights

        sd = dense_weights.load_dense(root, verbose=False)

    cfg = json.loads((root / "config.json").read_text())["text_config"]
    from models.qwen35.moe import SparseMoE

    mlp = f"model.language_model.layers.{args.layer}.mlp"
    layer = SparseMoE(sd, mlp, cfg, bench=False)
    print("INFO", json.dumps({"mode": args.mode, "experts": layer.num_experts,
                              "top_k": layer.top_k, "inter": layer.inter}), flush=True)

    rows, hidden = args.rows, int(cfg["hidden_size"])
    # 固定输入：确定性图案，两边都从 float64 舍入到 bf16，字节完全相同。
    pattern = [((i * 7 + j * 13) % 97 - 48) / 64.0
               for i in range(rows) for j in range(hidden)]
    x = torch.tensor(pattern, dtype=torch.float64).reshape(rows, hidden).to(torch.bfloat16)
    _dump("x", x)

    with torch.no_grad():
        w, idx, _ = layer._route(x, args.kind)
        _dump("route.w", w)
        _dump("route.idx", idx)
        shared = layer._shared(x, args.kind)
        _dump("shared", shared)
        exp = layer._experts(x, idx, w)
        _dump("experts", exp)
        _dump("out", exp + shared)
    return 0


if __name__ == "__main__":                                  # pragma: no cover - 入口
    raise SystemExit(main())
