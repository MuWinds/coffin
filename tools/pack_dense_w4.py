#!/usr/bin/env python3
"""Pack Qwen4-35B-A3B dense projections directly from BF16 -> W4G128 (eliminates BF16->INT8->W4 double-quant).

Writes <dst>/dense_w4.bin + <dst>/dense_w4_manifest.json alongside existing q4pack files.

量化策略（与 CoreX runner 默认值对齐）：
  - 路由专家（experts_w4.bin）始终 W4G128，本脚本不处理。
  - router / shared_expert_gate / embedding / PLE / MTP 草稿头永不 W4，保留 F32/F16/INT8。
  - lm_head 默认保留 INT8 per-row（来自 dense.bin）；仅在显式传 ``--w4-lmhead`` 时打包 W4。
  - 其余稠密辅助投影（terminal/hyper/shared/qkv/o_proj 等）在此打包 W4，且仅当 runner
    以 ``COFFIN_CX_Q4_W4_DENSE=1`` 开启稠密 W4 解码时才会被使用。
"""
import argparse
import json
import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack_qwen4_biv100 import ALIGN, ShardReader, align_up, quant_w4_g128, quant_w4_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--w4-lmhead", action="store_true",
                    help="把 lm_head 也打成 W4（默认关闭：lm_head 保留 INT8 per-row）")
    args = ap.parse_args()

    t0 = time.time()
    cfg_raw = json.load(open(os.path.join(args.src, "config.json")))
    tc = cfg_raw.get("text_config", cfg_raw)
    L = tc["num_hidden_layers"]
    layer_types = tc["layer_types"]
    reader = ShardReader(args.src)

    out_path = os.path.join(args.dst, "dense_w4.bin")
    f = open(out_path, "wb")
    off = 0
    manifest = {"format": "coffin-qwen4-dense-w4-v1", "tensors": {}}

    def write_w4(name: str, w: np.ndarray, report: bool = False):
        nonlocal off
        pw, gs = quant_w4_g128(w)
        if report:
            _, rel = quant_w4_metrics(w[:min(64, w.shape[0])], pw[:min(64, w.shape[0])], gs[:min(64, w.shape[0])])
            print(f"  {name:24s} shape={list(w.shape)} direct_w4_rel_rmse={rel:.4f}", flush=True)
        for suf, arr, dt in [(".w4", pw, "U32"), (".gs", gs, "F16")]:
            data = arr.tobytes()
            pad = align_up(off) - off
            if pad:
                f.write(b"\x00" * pad)
                off += pad
            f.write(data)
            manifest["tensors"][name + suf] = {
                "file": "dense_w4.bin",
                "offset": off,
                "bytes": len(data),
                "dtype": dt,
                "shape": list(arr.shape),
            }
            off += len(data)

    print(f"[dense_w4] Packing direct BF16->W4G128 for {L} layers...", flush=True)
    if args.w4_lmhead:
        write_w4("lm_head", reader.read_f32("lm_head.weight"), report=True)
    else:
        print("  lm_head: skip W4 (kept INT8 per-row from dense.bin; pass --w4-lmhead to override)", flush=True)
    p_term = "model.language_model.hyper_connection_mixer."
    write_w4("terminal.down", reader.read_f32(p_term + "input_mix_weight_down.weight"))
    write_w4("terminal.up", reader.read_f32(p_term + "input_mix_weight_up.weight"))

    for li in range(L):
        p = f"model.language_model.layers.{li}."
        rep = (li == 0 or li == L - 1)
        for tag in ("attn_hyper_connection", "mlp_hyper_connection"):
            hp = p + tag + "."
            op = f"l{li}.{'ahc' if tag[0] == 'a' else 'mhc'}."
            write_w4(op + "down", reader.read_f32(hp + "input_mix_weight_down.weight"), report=rep and tag[0] == 'a')
            write_w4(op + "up", reader.read_f32(hp + "input_mix_weight_up.weight"), report=rep and tag[0] == 'a')

        sg = reader.read_f32(p + "mlp.shared_expert.gate_proj.weight")
        su = reader.read_f32(p + "mlp.shared_expert.up_proj.weight")
        write_w4(f"l{li}.shared_gu", np.concatenate([sg, su], axis=0), report=rep)
        write_w4(f"l{li}.shared_down", reader.read_f32(p + "mlp.shared_expert.down_proj.weight"), report=rep)

        if layer_types[li] == "linear_attention":
            gp = p + "linear_attn."
            qkv = reader.read_f32(gp + "in_proj_qkv.weight")
            z = reader.read_f32(gp + "in_proj_z.weight")
            b = reader.read_f32(gp + "in_proj_b.weight")
            a = reader.read_f32(gp + "in_proj_a.weight")
            write_w4(f"l{li}.qkvzb_a", np.concatenate([qkv, z, b, a], axis=0), report=rep)
            write_w4(f"l{li}.lin_out", reader.read_f32(gp + "out_proj.weight"), report=rep)
        else:
            ap2 = p + "self_attn."
            qp = reader.read_f32(ap2 + "q_proj.weight")
            kp = reader.read_f32(ap2 + "k_proj.weight")
            vp = reader.read_f32(ap2 + "v_proj.weight")
            write_w4(f"l{li}.qkv", np.concatenate([qp, kp, vp], axis=0), report=(li == 3))
            write_w4(f"l{li}.o_proj", reader.read_f32(ap2 + "o_proj.weight"), report=(li == 3))

    f.close()
    with open(os.path.join(args.dst, "dense_w4_manifest.json"), "w") as mf:
        json.dump(manifest, mf)
    print(f"DONE in {time.time() - t0:.1f}s -> {out_path} ({off / 1e9:.3f} GB)", flush=True)


if __name__ == "__main__":
    main()
