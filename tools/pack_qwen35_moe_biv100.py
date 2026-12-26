#!/usr/bin/env python3
"""Pack a Qwen3.5-MoE checkpoint (e.g. Qwen3.6-35B-A3B, model_type=qwen3_5_moe) for coffin.cpp CoreX BI-V100.

Outputs into <dst>:
  manifest.json     -- format "coffin-qwen35-moe-pack-v1" + tensor table
  experts_w4.bin    -- routed experts (main layers + MTP) in ATG W4 group-128 (u32 + fp16 scale)
  dense.bin         -- INT8 per-row dense projections (q + scale), FP32 router/norms/conv, INT8 embed
  dense_w4.bin      -- optional direct BF16 -> W4G128 dense weights for decode
  config.json, tokenizer files
"""
import argparse
import concurrent.futures
import json
import os
import shutil
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pack_qwen4_biv100 import (
    ALIGN,
    ShardReader,
    align_up,
    pack_one_layer_experts,
    quant_i8_per_row,
    quant_w4_g128,
    quant_w4_metrics,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--no-dense-w4", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.dst, exist_ok=True)
    cfg_raw = json.load(open(os.path.join(args.src, "config.json")))
    tc = cfg_raw.get("text_config", cfg_raw)
    L = tc["num_hidden_layers"]
    layer_types = tc["layer_types"]
    reader = ShardReader(args.src)

    for name in (
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "generation_config.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
    ):
        sp = os.path.join(args.src, name)
        if os.path.isfile(sp):
            shutil.copyfile(sp, os.path.join(args.dst, name))

    manifest = {
        "format": "coffin-qwen35-moe-pack-v1",
        "src_dir": os.path.abspath(args.src),
        "num_layers": L,
        "has_mtp": reader.has("mtp.fc.weight"),
        "tensors": {},
    }

    dense_path = os.path.join(args.dst, "dense.bin")
    df = open(dense_path, "wb")
    d_off = 0

    def write_dense(name: str, data: bytes, dtype: str, shape, file="dense.bin"):
        nonlocal d_off
        pad = align_up(d_off) - d_off
        if pad:
            df.write(b"\x00" * pad)
            d_off += pad
        df.write(data)
        manifest["tensors"][name] = {
            "file": file,
            "offset": d_off,
            "bytes": len(data),
            "dtype": dtype,
            "shape": list(shape),
        }
        d_off += len(data)

    def write_i8(name: str, w: np.ndarray):
        q, s = quant_i8_per_row(w)
        write_dense(name + ".q", q.tobytes(), "I8", q.shape)
        write_dense(name + ".s", s.tobytes(), "F32", s.shape)

    def write_f32(name: str, w: np.ndarray):
        a = np.ascontiguousarray(w, dtype=np.float32)
        write_dense(name, a.tobytes(), "F32", a.shape)

    print(f"[1/3] Packing dense tensors for {L} layers...", flush=True)
    write_i8("embed_tokens", reader.read_f32("model.language_model.embed_tokens.weight"))
    write_i8("lm_head", reader.read_f32("lm_head.weight"))
    write_f32("final_norm", 1.0 + reader.read_f32("model.language_model.norm.weight"))

    def pack_moe_dense(prefix: str, tag: str):
        write_f32(f"{tag}.router", reader.read_f32(prefix + "gate.weight"))
        sg = reader.read_f32(prefix + "shared_expert.gate_proj.weight")
        su = reader.read_f32(prefix + "shared_expert.up_proj.weight")
        write_i8(f"{tag}.shared_gu", np.concatenate([sg, su], axis=0))
        write_i8(f"{tag}.shared_down", reader.read_f32(prefix + "shared_expert.down_proj.weight"))
        write_f32(f"{tag}.shared_gate", reader.read_f32(prefix + "shared_expert_gate.weight").reshape(-1))

    for li in range(L):
        p = f"model.language_model.layers.{li}."
        tag = f"l{li}"
        write_f32(f"{tag}.in_ln", 1.0 + reader.read_f32(p + "input_layernorm.weight"))
        write_f32(f"{tag}.post_ln", 1.0 + reader.read_f32(p + "post_attention_layernorm.weight"))
        pack_moe_dense(p + "mlp.", tag)
        if layer_types[li] == "linear_attention":
            gp = p + "linear_attn."
            qkv = reader.read_f32(gp + "in_proj_qkv.weight")
            z = reader.read_f32(gp + "in_proj_z.weight")
            b = reader.read_f32(gp + "in_proj_b.weight")
            a = reader.read_f32(gp + "in_proj_a.weight")
            write_i8(f"{tag}.qkvzb_a", np.concatenate([qkv, z, b, a], axis=0))
            write_i8(f"{tag}.lin_out", reader.read_f32(gp + "out_proj.weight"))
            write_f32(f"{tag}.lin_norm", reader.read_f32(gp + "norm.weight"))
            conv = reader.read_f32(gp + "conv1d.weight")
            write_f32(f"{tag}.conv_w", conv.reshape(conv.shape[0], -1))
            A_log = reader.read_f32(gp + "A_log")
            write_f32(f"{tag}.neg_expA", -np.exp(A_log))
            write_f32(f"{tag}.dt_bias", reader.read_f32(gp + "dt_bias"))
        else:
            ap2 = p + "self_attn."
            qp = reader.read_f32(ap2 + "q_proj.weight")
            kp = reader.read_f32(ap2 + "k_proj.weight")
            vp = reader.read_f32(ap2 + "v_proj.weight")
            write_i8(f"{tag}.qkv", np.concatenate([qp, kp, vp], axis=0))
            write_i8(f"{tag}.o_proj", reader.read_f32(ap2 + "o_proj.weight"))
            write_f32(f"{tag}.q_norm", 1.0 + reader.read_f32(ap2 + "q_norm.weight"))
            write_f32(f"{tag}.k_norm", 1.0 + reader.read_f32(ap2 + "k_norm.weight"))

    if manifest["has_mtp"]:
        mp = "mtp."
        tag = "mtp"
        write_f32("mtp.pre_emb", 1.0 + reader.read_f32(mp + "pre_fc_norm_embedding.weight"))
        write_f32("mtp.pre_hid", 1.0 + reader.read_f32(mp + "pre_fc_norm_hidden.weight"))
        write_i8("mtp.fc", reader.read_f32(mp + "fc.weight"))
        write_f32("mtp.in_ln", 1.0 + reader.read_f32(mp + "layers.0.input_layernorm.weight"))
        write_f32("mtp.post_ln", 1.0 + reader.read_f32(mp + "layers.0.post_attention_layernorm.weight"))
        ap2 = mp + "layers.0.self_attn."
        qp = reader.read_f32(ap2 + "q_proj.weight")
        kp = reader.read_f32(ap2 + "k_proj.weight")
        vp = reader.read_f32(ap2 + "v_proj.weight")
        write_i8("mtp.qkv", np.concatenate([qp, kp, vp], axis=0))
        write_i8("mtp.o_proj", reader.read_f32(ap2 + "o_proj.weight"))
        write_f32("mtp.q_norm", 1.0 + reader.read_f32(ap2 + "q_norm.weight"))
        write_f32("mtp.k_norm", 1.0 + reader.read_f32(ap2 + "k_norm.weight"))
        write_f32("mtp.norm", 1.0 + reader.read_f32(mp + "norm.weight"))
        pack_moe_dense(mp + "layers.0.mlp.", tag)

    df.close()
    print(f"  dense.bin size = {d_off / 1e9:.3f} GB ({time.time() - t0:.1f}s)", flush=True)

    if not args.no_dense_w4:
        w4_path = os.path.join(args.dst, "dense_w4.bin")
        wf = open(w4_path, "wb")
        w_off = 0
        wt_manifest = {}

        def write_w4(name: str, w: np.ndarray):
            nonlocal w_off
            # Chunk rows to bound peak RAM (e.g. lm_head [248320, 2048] -> <1 GB per chunk).
            step = 8192
            pws, gss = [], []
            for r0 in range(0, w.shape[0], step):
                pw_c, gs_c = quant_w4_g128(w[r0:r0 + step])
                pws.append(pw_c)
                gss.append(gs_c)
            pw = np.concatenate(pws, axis=0)
            gs = np.concatenate(gss, axis=0)
            for suf, arr, dt in [(".w4", pw, "U32"), (".gs", gs, "F16")]:
                data = arr.tobytes()
                pad = align_up(w_off) - w_off
                if pad:
                    wf.write(b"\x00" * pad)
                    w_off += pad
                wf.write(data)
                wt_manifest[name + suf] = {
                    "file": "dense_w4.bin",
                    "offset": w_off,
                    "bytes": len(data),
                    "dtype": dt,
                    "shape": list(arr.shape),
                }
                w_off += len(data)

        print("[2a/3] Packing direct BF16->W4G128 dense weights...", flush=True)
        write_w4("lm_head", reader.read_f32("lm_head.weight"))
        for li in range(L):
            p = f"model.language_model.layers.{li}."
            if layer_types[li] == "linear_attention":
                gp = p + "linear_attn."
                qkv = reader.read_f32(gp + "in_proj_qkv.weight")
                z = reader.read_f32(gp + "in_proj_z.weight")
                b = reader.read_f32(gp + "in_proj_b.weight")
                a = reader.read_f32(gp + "in_proj_a.weight")
                write_w4(f"l{li}.qkvzb_a", np.concatenate([qkv, z, b, a], axis=0))
                write_w4(f"l{li}.lin_out", reader.read_f32(gp + "out_proj.weight"))
            else:
                ap2 = p + "self_attn."
                qp = reader.read_f32(ap2 + "q_proj.weight")
                kp = reader.read_f32(ap2 + "k_proj.weight")
                vp = reader.read_f32(ap2 + "v_proj.weight")
                write_w4(f"l{li}.qkv", np.concatenate([qp, kp, vp], axis=0))
                write_w4(f"l{li}.o_proj", reader.read_f32(ap2 + "o_proj.weight"))
            sg = reader.read_f32(p + "mlp.shared_expert.gate_proj.weight")
            su = reader.read_f32(p + "mlp.shared_expert.up_proj.weight")
            write_w4(f"l{li}.shared_gu", np.concatenate([sg, su], axis=0))
            write_w4(f"l{li}.shared_down", reader.read_f32(p + "mlp.shared_expert.down_proj.weight"))

        if manifest["has_mtp"]:
            write_w4("mtp.fc", reader.read_f32("mtp.fc.weight"))
            ap2 = "mtp.layers.0.self_attn."
            qp = reader.read_f32(ap2 + "q_proj.weight")
            kp = reader.read_f32(ap2 + "k_proj.weight")
            vp = reader.read_f32(ap2 + "v_proj.weight")
            write_w4("mtp.qkv", np.concatenate([qp, kp, vp], axis=0))
            write_w4("mtp.o_proj", reader.read_f32(ap2 + "o_proj.weight"))
            sg = reader.read_f32("mtp.layers.0.mlp.shared_expert.gate_proj.weight")
            su = reader.read_f32("mtp.layers.0.mlp.shared_expert.up_proj.weight")
            write_w4("mtp.shared_gu", np.concatenate([sg, su], axis=0))
            write_w4("mtp.shared_down", reader.read_f32("mtp.layers.0.mlp.shared_expert.down_proj.weight"))

        wf.close()
        with open(os.path.join(args.dst, "dense_w4_manifest.json"), "w") as mf:
            json.dump({"format": "coffin-qwen35-dense-w4-v1", "tensors": wt_manifest}, mf)
        print(f"  dense_w4.bin size = {w_off / 1e9:.3f} GB ({time.time() - t0:.1f}s)", flush=True)

    print(f"[2/3] Packing routed experts to W4G128 ({args.workers} workers)...", flush=True)
    t1 = time.time()
    exp_path = os.path.join(args.dst, "experts_w4.bin")
    ef = open(exp_path, "wb")
    e_off = 0

    def write_exp(name: str, data: bytes, dtype: str, shape):
        nonlocal e_off
        pad = align_up(e_off) - e_off
        if pad:
            ef.write(b"\x00" * pad)
            e_off += pad
        ef.write(data)
        manifest["tensors"][name] = {
            "file": "experts_w4.bin",
            "offset": e_off,
            "bytes": len(data),
            "dtype": dtype,
            "shape": list(shape),
        }
        e_off += len(data)

    tasks = []
    for li in range(L):
        p = f"model.language_model.layers.{li}.mlp.experts."
        tasks.append((args.src, li, reader.meta(p + "gate_up_proj"), reader.meta(p + "down_proj")))
    mtp_task_idx = None
    if manifest["has_mtp"]:
        mp = "mtp.layers.0.mlp.experts."
        mtp_task_idx = len(tasks)
        tasks.append((args.src, -1, reader.meta(mp + "gate_up_proj"), reader.meta(mp + "down_proj")))

    wave = max(1, min(args.workers, 8))
    with concurrent.futures.ProcessPoolExecutor(max_workers=wave) as ex:
        for i0 in range(0, len(tasks), wave):
            chunk = tasks[i0:i0 + wave]
            results = list(ex.map(pack_one_layer_experts, chunk))
            for key, gu_w4, gu_gs, dn_w4, dn_gs, metrics in results:
                if key == -1:
                    pref = "mtp.exp."
                    N_gu, K_gu = 2 * tc["moe_intermediate_size"], tc["hidden_size"]
                    N_dn, K_dn = tc["hidden_size"], tc["moe_intermediate_size"]
                    E = tc["num_experts"]
                else:
                    pref = f"l{key}.exp."
                    E, N_gu, K_gu = tasks[key][2][4]
                    _, N_dn, K_dn = tasks[key][3][4]
                write_exp(pref + "gu_w4", gu_w4, "U32", [E, N_gu, K_gu // 8])
                write_exp(pref + "gu_gs", gu_gs, "F16", [E, N_gu, K_gu // 128])
                write_exp(pref + "dn_w4", dn_w4, "U32", [E, N_dn, K_dn // 8])
                write_exp(pref + "dn_gs", dn_gs, "F16", [E, N_dn, K_dn // 128])
                if metrics is not None:
                    print(f"  layer 0 W4G128 rel_rmse: gu={metrics[0]:.4f}, dn={metrics[1]:.4f}", flush=True)
            print(f"  packed batch {i0}..{i0 + len(chunk) - 1} ({time.time() - t1:.1f}s)", flush=True)

    ef.close()
    manifest["experts_w4_bytes"] = e_off
    with open(os.path.join(args.dst, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    print(f"DONE in {time.time() - t0:.1f}s -> {args.dst} (experts {e_off / 1e9:.3f} GB)", flush=True)


if __name__ == "__main__":
    main()
