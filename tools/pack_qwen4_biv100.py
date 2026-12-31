#!/usr/bin/env python3
"""Fast parallel converter: Qwen4-35B-A3B BF16 safetensors -> BI-V100 q4pack format.

Outputs into <out_dir>:
  manifest.json     -- tensor table, geometry, PLE shard metadata
  experts_w4.bin    -- 40 layers of routed experts packed as ATG W4 group-128 (u32 + fp16 scale)
  dense.bin         -- fused dense weights (INT8 per-row + F32 scale, BF16 embed, F32 norms/router/conv)
  config.json, tokenizer.json, tokenizer_config.json (symlinks)

量化策略（与 CoreX runner 默认值对齐）：
  - W4G128 只用于路由专家；lm_head 为 INT8 per-row，router / shared_expert_gate /
    embedding / PLE / MTP 草稿头均不做 W4（router/shared_gate 保留 F32）。
  - 稠密层的可选 W4 由 tools/pack_dense_w4.py 单独生成 dense_w4.bin，且需
    COFFIN_CX_Q4_W4_DENSE=1 才在设备侧启用；本脚本不打包稠密 W4。
"""
import argparse
import concurrent.futures
import json
import os
import struct
import sys
import time
import numpy as np

ALIGN = 4096


def align_up(x, a=ALIGN):
    return (x + a - 1) & ~(a - 1)


def bf16_bytes_to_f32(raw: bytes, shape) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(shape)


def quant_i8_per_row(w: np.ndarray):
    """Symmetric per-row INT8 quantization (chunked for tiny peak RAM)."""
    N, K = w.shape
    q_out = np.empty((N, K), dtype=np.int8)
    s_out = np.empty((N,), dtype=np.float32)
    step = 8192
    for r0 in range(0, N, step):
        r1 = min(r0 + step, N)
        blk = np.ascontiguousarray(w[r0:r1], dtype=np.float32)
        amax = np.max(np.abs(blk), axis=1)
        scale = np.where(amax > 1e-8, amax / 127.0, 1.0).astype(np.float32)
        q = np.rint(blk / scale[:, None])
        np.clip(q, -127.0, 127.0, out=q)
        q_out[r0:r1] = q.astype(np.int8)
        s_out[r0:r1] = np.where(amax > 1e-8, scale, 0.0).astype(np.float32)
    return q_out, s_out


def quant_w4_g128(w: np.ndarray):
    """Symmetric group-128 ATG 4-bit packing matching gemv_i4_g128_h2_kernel.
    w: [..., K] float32 where K % 128 == 0.
    Returns (packed_u32[..., K//8] uint32, gs_f16[..., K//128] float16, rmse, rel_err).
    """
    orig_shape = w.shape
    K = orig_shape[-1]
    assert K % 128 == 0, f"K={K} must be multiple of 128"
    w2 = np.ascontiguousarray(w, dtype=np.float32).reshape(-1, K // 128, 128)
    amax = np.max(np.abs(w2), axis=2)  # [rows, ng]
    gs = np.where(amax > 0.0, amax / 7.0, 0.0).astype(np.float16)
    gs_f32 = gs.astype(np.float32)
    inv_gs = np.where(gs_f32 > 0.0, 1.0 / gs_f32, 0.0)
    q = np.rint(w2 * inv_gs[:, :, None])
    q = np.clip(q, -8.0, 7.0).astype(np.int32)
    # Check accuracy on caller demand via returned metrics (computed only if small or sampled)
    nib = (q + 8).astype(np.uint32).reshape(-1, K // 8, 8)
    packed = (
        nib[:, :, 0]
        | (nib[:, :, 1] << 4)
        | (nib[:, :, 2] << 8)
        | (nib[:, :, 3] << 12)
        | (nib[:, :, 4] << 16)
        | (nib[:, :, 5] << 20)
        | (nib[:, :, 6] << 24)
        | (nib[:, :, 7] << 28)
    ).astype(np.uint32)
    packed = packed.reshape(orig_shape[:-1] + (K // 8,))
    gs_out = gs.reshape(orig_shape[:-1] + (K // 128,))
    return packed, gs_out


def quant_w4_metrics(w: np.ndarray, packed: np.ndarray, gs: np.ndarray):
    K = w.shape[-1]
    w2 = w.astype(np.float32).reshape(-1, K // 128, 128)
    pk = packed.reshape(-1, K // 8, 1)
    shifts = np.arange(8, dtype=np.uint32) * 4
    nib = ((pk >> shifts) & 0xF).astype(np.int32) - 8
    dq = nib.reshape(-1, K // 128, 128).astype(np.float32) * gs.reshape(-1, K // 128, 1).astype(np.float32)
    diff = w2 - dq
    rmse = float(np.sqrt(np.mean(diff * diff)))
    norm = float(np.sqrt(np.mean(w2 * w2)))
    return rmse, rmse / max(norm, 1e-12)


class ShardReader:
    def __init__(self, model_dir: str):
        self.model_dir = model_dir
        idx = json.load(open(os.path.join(model_dir, "model.safetensors.index.json")))
        self.weight_map = idx["weight_map"]
        self.headers = {}
        self.data_offsets = {}
        for s in sorted(set(self.weight_map.values())):
            p = os.path.join(model_dir, s)
            with open(p, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(n))
            self.headers[s] = hdr
            self.data_offsets[s] = 8 + n

    def has(self, key: str) -> bool:
        return key in self.weight_map

    def meta(self, key: str):
        s = self.weight_map[key]
        e = self.headers[s][key]
        return s, self.data_offsets[s] + e["data_offsets"][0], e["data_offsets"][1] - e["data_offsets"][0], e["dtype"], e["shape"]

    def read_raw(self, key: str):
        s, off, nbytes, dtype, shape = self.meta(key)
        p = os.path.join(self.model_dir, s)
        with open(p, "rb") as f:
            f.seek(off)
            raw = f.read(nbytes)
        assert len(raw) == nbytes, f"short read for {key}"
        return raw, dtype, shape

    def read_f32(self, key: str) -> np.ndarray:
        raw, dtype, shape = self.read_raw(key)
        if dtype == "BF16":
            return bf16_bytes_to_f32(raw, shape)
        if dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        if dtype == "F16":
            return np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
        raise ValueError(f"unsupported dtype {dtype} for {key}")

    def read_i64(self, key: str):
        raw, dtype, shape = self.read_raw(key)
        assert dtype == "I64", f"expected I64 for {key}, got {dtype}"
        return np.frombuffer(raw, dtype=np.int64).reshape(shape).tolist()


def pack_one_layer_experts(args):
    model_dir, li, gu_meta, dn_meta = args
    def read_bf16_u16(meta):
        s, off, nbytes, dtype, shape = meta
        p = os.path.join(model_dir, s)
        with open(p, "rb") as f:
            f.seek(off)
            raw = f.read(nbytes)
        assert dtype == "BF16", f"expected BF16 got {dtype}"
        return np.frombuffer(raw, dtype=np.uint16).reshape(shape)

    def u16_to_f32(u16):
        return (u16.astype(np.uint32) << 16).view(np.float32)

    gu_u16 = read_bf16_u16(gu_meta)
    dn_u16 = read_bf16_u16(dn_meta)
    E = gu_u16.shape[0]
    gu_w4_list, gu_gs_list = [], []
    dn_w4_list, dn_gs_list = [], []
    for e0 in range(0, E, 16):
        e1 = min(e0 + 16, E)
        pw, gs = quant_w4_g128(u16_to_f32(gu_u16[e0:e1]))
        gu_w4_list.append(pw)
        gu_gs_list.append(gs)
        pw, gs = quant_w4_g128(u16_to_f32(dn_u16[e0:e1]))
        dn_w4_list.append(pw)
        dn_gs_list.append(gs)
    gu_w4 = np.concatenate(gu_w4_list, axis=0)
    gu_gs = np.concatenate(gu_gs_list, axis=0)
    dn_w4 = np.concatenate(dn_w4_list, axis=0)
    dn_gs = np.concatenate(dn_gs_list, axis=0)
    metrics = None
    if li == 0:
        _, gu_rel = quant_w4_metrics(u16_to_f32(gu_u16[:4]), gu_w4[:4], gu_gs[:4])
        _, dn_rel = quant_w4_metrics(u16_to_f32(dn_u16[:4]), dn_w4[:4], dn_gs[:4])
        metrics = (gu_rel, dn_rel)
    return li, gu_w4.tobytes(), gu_gs.tobytes(), dn_w4.tobytes(), dn_gs.tobytes(), metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.dst, exist_ok=True)
    cfg_raw = json.load(open(os.path.join(args.src, "config.json")))
    tc = cfg_raw.get("text_config", cfg_raw)
    L = tc["num_hidden_layers"]
    layer_types = tc["layer_types"]
    reader = ShardReader(args.src)

    # Link config + tokenizer files
    for name, src_rel in [
        ("config.json", "config.json"),
        ("tokenizer.json", "tokenizer-compat/tokenizer.json"),
        ("tokenizer_config.json", "tokenizer-compat/tokenizer_config.json"),
    ]:
        sp = os.path.join(args.src, src_rel)
        dp = os.path.join(args.dst, name)
        if os.path.exists(sp):
            if os.path.lexists(dp):
                os.unlink(dp)
            os.symlink(sp, dp)

    manifest = {
        "format": "coffin-qwen4-q4pack-v1",
        "src_dir": os.path.abspath(args.src),
        "num_layers": L,
        "tensors": {},
        "ple": {},
    }

    dense_path = os.path.join(args.dst, "dense.bin")
    df = open(dense_path, "wb")
    d_off = 0

    def write_dense(name: str, data: bytes, dtype: str, shape):
        nonlocal d_off
        pad = align_up(d_off) - d_off
        if pad:
            df.write(b"\x00" * pad)
            d_off += pad
        df.write(data)
        manifest["tensors"][name] = {
            "file": "dense.bin",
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
    # Embedding (BF16 raw copy)
    emb_raw, emb_dt, emb_sh = reader.read_raw("model.language_model.embed_tokens.weight")
    assert emb_dt == "BF16"
    write_dense("embed_tokens", emb_raw, "BF16", emb_sh)
    # LM head (INT8)
    write_i8("lm_head", reader.read_f32("lm_head.weight"))
    # Terminal HC mixer (no write gate)
    p_term = "model.language_model.hyper_connection_mixer."
    write_f32("terminal.gain", 1.0 + reader.read_f32(p_term + "hc_norm.weight"))
    write_i8("terminal.down", reader.read_f32(p_term + "input_mix_weight_down.weight"))
    write_i8("terminal.up", reader.read_f32(p_term + "input_mix_weight_up.weight"))

    for li in range(L):
        p = f"model.language_model.layers.{li}."
        # Hyper connections
        for tag in ("attn_hyper_connection", "mlp_hyper_connection"):
            hp = p + tag + "."
            op = f"l{li}.{'ahc' if tag[0]=='a' else 'mhc'}."
            write_f32(op + "gain", 1.0 + reader.read_f32(hp + "hc_norm.weight"))
            write_i8(op + "down", reader.read_f32(hp + "input_mix_weight_down.weight"))
            write_i8(op + "up", reader.read_f32(hp + "input_mix_weight_up.weight"))
            write_f32(op + "write", reader.read_f32(hp + "block_inject_weight.weight"))

        # MoE dense parts (router + shared expert)
        write_f32(f"l{li}.router", reader.read_f32(p + "mlp.gate.weight"))
        sg = reader.read_f32(p + "mlp.shared_expert.gate_proj.weight")
        su = reader.read_f32(p + "mlp.shared_expert.up_proj.weight")
        write_i8(f"l{li}.shared_gu", np.concatenate([sg, su], axis=0))
        write_i8(f"l{li}.shared_down", reader.read_f32(p + "mlp.shared_expert.down_proj.weight"))
        write_f32(f"l{li}.shared_gate", reader.read_f32(p + "mlp.shared_expert_gate.weight").reshape(-1))

        # Mixer
        if layer_types[li] == "linear_attention":
            gp = p + "linear_attn."
            qkv = reader.read_f32(gp + "in_proj_qkv.weight")
            z = reader.read_f32(gp + "in_proj_z.weight")
            b = reader.read_f32(gp + "in_proj_b.weight")
            a = reader.read_f32(gp + "in_proj_a.weight")
            write_i8(f"l{li}.qkvzb_a", np.concatenate([qkv, z, b, a], axis=0))
            write_i8(f"l{li}.lin_out", reader.read_f32(gp + "out_proj.weight"))
            write_f32(f"l{li}.lin_norm", reader.read_f32(gp + "norm.weight"))  # plain gain!
            conv = reader.read_f32(gp + "conv1d.weight")
            write_f32(f"l{li}.conv_w", conv.reshape(conv.shape[0], -1))
            A_log = reader.read_f32(gp + "A_log")
            write_f32(f"l{li}.neg_expA", -np.exp(A_log))
            write_f32(f"l{li}.dt_bias", reader.read_f32(gp + "dt_bias"))
        else:
            ap2 = p + "self_attn."
            qp = reader.read_f32(ap2 + "q_proj.weight")
            kp = reader.read_f32(ap2 + "k_proj.weight")
            vp = reader.read_f32(ap2 + "v_proj.weight")
            write_i8(f"l{li}.qkv", np.concatenate([qp, kp, vp], axis=0))
            write_i8(f"l{li}.o_proj", reader.read_f32(ap2 + "o_proj.weight"))
            write_f32(f"l{li}.q_norm", 1.0 + reader.read_f32(ap2 + "q_norm.weight"))
            write_f32(f"l{li}.k_norm", 1.0 + reader.read_f32(ap2 + "k_norm.weight"))

        # PLE layer (e.g., layer 1)
        ple_key_prefix = p + "ple."
        if reader.has(ple_key_prefix + "key_proj.weight"):
            print(f"  packing PLE dense weights for layer {li}", flush=True)
            write_i8(f"l{li}.ple.key_proj", reader.read_f32(ple_key_prefix + "key_proj.weight"))
            write_i8(f"l{li}.ple.value_proj", reader.read_f32(ple_key_prefix + "value_proj.weight"))
            write_f32(f"l{li}.ple.norm_key", 1.0 + reader.read_f32(ple_key_prefix + "norm_key.weight"))
            write_f32(f"l{li}.ple.norm_query", 1.0 + reader.read_f32(ple_key_prefix + "norm_query.weight"))
            write_f32(f"l{li}.ple.norm_conv", 1.0 + reader.read_f32(ple_key_prefix + "norm_conv.weight"))
            pcv = reader.read_f32(ple_key_prefix + "conv1d.weight")
            write_f32(f"l{li}.ple.conv_w", pcv.reshape(pcv.shape[0], -1))

            ep = ple_key_prefix + "ple_embedding."
            mults = reader.read_i64(ep + "layer_multipliers")
            offsets = reader.read_i64(ep + "ngram_heads_offsets")
            vsizes = reader.read_i64(ep + "ngram_heads_vocab_sizes")
            shards = []
            row_cur = 0
            si = 0
            while reader.has(f"{ep}ngram_embedding.shard_{si}.weight"):
                sk = f"{ep}ngram_embedding.shard_{si}.weight"
                sf, soff, snb, sdt, ssh = reader.meta(sk)
                assert sdt == "BF16" and len(ssh) == 2
                shards.append({
                    "file": os.path.join(os.path.abspath(args.src), sf),
                    "offset": soff,
                    "bytes": snb,
                    "rows": ssh[0],
                    "dim": ssh[1],
                    "row_start": row_cur,
                })
                row_cur += ssh[0]
                si += 1
            manifest["ple"] = {
                "layer_idx": li,
                "eos_token_id": tc["eos_token_id"] if isinstance(tc["eos_token_id"], int) else tc["eos_token_id"][0],
                "ngram_size": tc["ngram_size"],
                "heads_per_ngram": tc["heads_per_ngram"],
                "ple_embed_dim": tc["ple_embed_dim"],
                "conv_kernel_size": tc["ple_conv_kernel_size"],
                "conv_dilation": tc["ngram_size"],
                "layer_multipliers": mults,
                "head_offsets": offsets,
                "head_vocab_sizes": vsizes,
                "total_rows": row_cur,
                "dim": shards[0]["dim"] if shards else 0,
                "shards": shards,
            }
            print(f"  PLE shards={len(shards)}, total_rows={row_cur}, dim={shards[0]['dim']}", flush=True)

    # Vision tower (model.visual.* -> visual.* F32). Packed only when the
    # checkpoint has both vision_config and visual weights.
    vc_cfg = cfg_raw.get("vision_config")
    if not isinstance(vc_cfg, dict):
        vc_cfg = tc.get("vision_config")
    vis_prefix = None
    for cand in ("model.visual.", "model.language_model.visual.", "visual."):
        if reader.has(cand + "patch_embed.proj.weight"):
            vis_prefix = cand
            break
    if isinstance(vc_cfg, dict) and vis_prefix is not None:
        depth = int(vc_cfg.get("depth", 0))
        print(f"[vision] packing {depth} ViT blocks (prefix={vis_prefix})...", flush=True)
        pw = reader.read_f32(vis_prefix + "patch_embed.proj.weight")
        write_f32("visual.patch_w", pw.reshape(pw.shape[0], -1))
        write_f32("visual.patch_b", reader.read_f32(vis_prefix + "patch_embed.proj.bias"))
        write_f32("visual.pos_embed", reader.read_f32(vis_prefix + "pos_embed.weight"))
        for bi in range(depth):
            vp = vis_prefix + f"blocks.{bi}."
            op = f"visual.l{bi}."
            write_f32(op + "n1w", reader.read_f32(vp + "norm1.weight"))
            write_f32(op + "n1b", reader.read_f32(vp + "norm1.bias"))
            write_f32(op + "n2w", reader.read_f32(vp + "norm2.weight"))
            write_f32(op + "n2b", reader.read_f32(vp + "norm2.bias"))
            write_f32(op + "qkv_w", reader.read_f32(vp + "attn.qkv.weight"))
            write_f32(op + "qkv_b", reader.read_f32(vp + "attn.qkv.bias"))
            write_f32(op + "proj_w", reader.read_f32(vp + "attn.proj.weight"))
            write_f32(op + "proj_b", reader.read_f32(vp + "attn.proj.bias"))
            write_f32(op + "fc1_w", reader.read_f32(vp + "mlp.linear_fc1.weight"))
            write_f32(op + "fc1_b", reader.read_f32(vp + "mlp.linear_fc1.bias"))
            write_f32(op + "fc2_w", reader.read_f32(vp + "mlp.linear_fc2.weight"))
            write_f32(op + "fc2_b", reader.read_f32(vp + "mlp.linear_fc2.bias"))
        write_f32("visual.mnorm_w", reader.read_f32(vis_prefix + "merger.norm.weight"))
        write_f32("visual.mnorm_b", reader.read_f32(vis_prefix + "merger.norm.bias"))
        write_f32("visual.mfc1_w", reader.read_f32(vis_prefix + "merger.linear_fc1.weight"))
        write_f32("visual.mfc1_b", reader.read_f32(vis_prefix + "merger.linear_fc1.bias"))
        write_f32("visual.mfc2_w", reader.read_f32(vis_prefix + "merger.linear_fc2.weight"))
        write_f32("visual.mfc2_b", reader.read_f32(vis_prefix + "merger.linear_fc2.bias"))
        manifest["vision"] = {
            "depth": depth,
            "hidden_size": int(vc_cfg.get("hidden_size", 0)),
            "out_hidden_size": int(vc_cfg.get("out_hidden_size", 0)),
        }

    df.close()
    print(f"  dense.bin size = {d_off/1e9:.3f} GB ({time.time()-t0:.1f}s)", flush=True)

    print(f"[2/3] Packing 40 layers of routed experts to W4G128 ({args.workers} workers)...", flush=True)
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

    # Process in waves to bound memory and write sequentially in layer order.
    wave = max(1, min(args.workers, 8))
    with concurrent.futures.ProcessPoolExecutor(max_workers=wave) as ex:
        for i0 in range(0, L, wave):
            chunk = tasks[i0:i0 + wave]
            results = list(ex.map(pack_one_layer_experts, chunk))
            for li, gu_w4, gu_gs, dn_w4, dn_gs, metrics in results:
                E, N_gu, K_gu = tasks[li][2][4]
                _, N_dn, K_dn = tasks[li][3][4]
                write_exp(f"l{li}.exp.gu_w4", gu_w4, "U32", [E, N_gu, K_gu // 8])
                write_exp(f"l{li}.exp.gu_gs", gu_gs, "F16", [E, N_gu, K_gu // 128])
                write_exp(f"l{li}.exp.dn_w4", dn_w4, "U32", [E, N_dn, K_dn // 8])
                write_exp(f"l{li}.exp.dn_gs", dn_gs, "F16", [E, N_dn, K_dn // 128])
                if metrics is not None:
                    print(f"  layer 0 W4G128 rel_rmse: gate_up={metrics[0]:.4f}, down={metrics[1]:.4f}", flush=True)
            print(f"  packed layers {i0}..{i0+len(chunk)-1} ({time.time()-t1:.1f}s)", flush=True)

    ef.close()
    print(f"  experts_w4.bin size = {e_off/1e9:.3f} GB ({time.time()-t1:.1f}s)", flush=True)

    print("[3/3] Writing manifest.json...", flush=True)
    with open(os.path.join(args.dst, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    print(f"DONE in {time.time()-t0:.1f}s -> {args.dst}", flush=True)


if __name__ == "__main__":
    main()
