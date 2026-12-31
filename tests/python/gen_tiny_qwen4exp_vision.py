#!/usr/bin/env python3
"""Regenerate the tiny Qwen4-Exp vision golden embeddings.

The reference mirrors ``models/qwen4exp/vision.py`` (fp32, CPU torch) with the
one fix the original generator missed: after per-segment attention the tensor
is ``[1, num_heads, N, head_dim]`` and must be transposed back to
``[N, num_heads * head_dim]`` before the output projection.  Without that
transpose the golden disagrees with the real tower by ~0.056.
"""
import argparse
import json
import os
import struct
import sys

import torch
import torch.nn.functional as F


def load_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        data = f.read()
    tensors = {}
    for key, meta in header.items():
        if key == "__metadata__":
            continue
        lo, hi = meta["data_offsets"]
        raw = data[lo:hi]
        dtype = meta["dtype"]
        shape = meta["shape"]
        if dtype == "F32":
            t = torch.frombuffer(bytearray(raw), dtype=torch.float32)
        elif dtype == "BF16":
            u16 = torch.frombuffer(bytearray(raw), dtype=torch.uint16).to(torch.int32) << 16
            t = u16.view(torch.float32)
        elif dtype == "F16":
            t = torch.frombuffer(bytearray(raw), dtype=torch.float16).to(torch.float32)
        else:
            raise ValueError(f"unsupported dtype {dtype} for {key}")
        tensors[key] = t.reshape(shape).to(torch.float32)
    return tensors


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def merge_order(height, width, merge):
    return (
        torch.arange(height * width)
        .view(height // merge, merge, width // merge, merge)
        .permute(0, 2, 1, 3)
        .reshape(-1)
    )


def vision_position_ids(grid_thw, merge):
    rows, cols = [], []
    for frames, height, width in grid_thw:
        gh = torch.arange(height).repeat_interleave(width)
        gw = torch.arange(width).repeat(height)
        order = merge_order(height, width, merge)
        fh = gh.index_select(0, order)
        fw = gw.index_select(0, order)
        if frames > 1:
            fh = fh.repeat(frames)
            fw = fw.repeat(frames)
        rows.append(fh)
        cols.append(fw)
    return torch.stack([torch.cat(rows), torch.cat(cols)], dim=-1)


def interp_indices_weights(grid_thw, side, merge):
    all_idx, all_w = [], []
    for frames, height, width in grid_thw:
        hs = torch.linspace(0, side - 1, height, dtype=torch.float32)
        ws = torch.linspace(0, side - 1, width, dtype=torch.float32)
        h0 = hs.to(torch.int64)
        w0 = ws.to(torch.int64)
        h1 = (h0 + 1).clamp(max=side - 1)
        w1 = (w0 + 1).clamp(max=side - 1)
        dh = hs - h0.to(torch.float32)
        dw = ws - w0.to(torch.float32)
        idx = torch.stack(
            [
                h0[:, None] * side + w0[None, :],
                h0[:, None] * side + w1[None, :],
                h1[:, None] * side + w0[None, :],
                h1[:, None] * side + w1[None, :],
            ],
            dim=-1,
        ).reshape(-1, 4)
        w = torch.stack(
            [
                (1 - dh)[:, None] * (1 - dw)[None, :],
                (1 - dh)[:, None] * dw[None, :],
                dh[:, None] * (1 - dw)[None, :],
                dh[:, None] * dw[None, :],
            ],
            dim=-1,
        ).reshape(-1, 4)
        order = merge_order(height, width, merge)
        idx = idx.index_select(0, order)
        w = w.index_select(0, order)
        if frames > 1:
            idx = idx.repeat(frames, 1)
            w = w.repeat(frames, 1)
        all_idx.append(idx)
        all_w.append(w)
    return torch.cat(all_idx, dim=0), torch.cat(all_w, dim=0)


def vision_forward(tensors, cfg, pixel_values, grid_thw):
    hidden = cfg["hidden_size"]
    depth = cfg["depth"]
    heads = cfg["num_heads"]
    head_dim = hidden // heads
    merge = cfg["spatial_merge_size"]
    merge_unit = merge * merge
    inter = cfg["intermediate_size"]
    out_hidden = cfg["out_hidden_size"]
    side = int(round(cfg["num_position_embeddings"] ** 0.5))
    eps = float(cfg.get("layer_norm_eps", 1e-6))
    rope_cfg = cfg.get("rope_parameters") or cfg.get("rope_scaling") or cfg
    rope_theta = float(rope_cfg.get("rope_theta", 10000.0))

    def g(name):
        return tensors["model.visual." + name]

    def ln(x, w, b):
        mean = x.mean(dim=-1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
        return (x - mean) / torch.sqrt(var + eps) * w + b

    n_patches = sum(t * h * w for t, h, w in grid_thw)
    x = pixel_values @ g("patch_embed.proj.weight").T + g("patch_embed.proj.bias")
    idx, wt = interp_indices_weights(grid_thw, side, merge)
    pos = (g("pos_embed.weight")[idx] * wt[:, :, None]).sum(1)
    x = x + pos

    # Axial 2D RoPE, [N, 2] (h, w) coords, [ch | cw | ch | cw] layout.
    position_ids = vision_position_ids(grid_thw, merge)
    quarter = head_dim // 4
    inv_freq = 1.0 / (
        rope_theta ** (torch.arange(0, head_dim // 2, 2, dtype=torch.float32) / (head_dim // 2))
    )
    freqs = position_ids[..., None].float() * inv_freq
    freq_h, freq_w = freqs[:, 0], freqs[:, 1]
    freq_hw = torch.cat([freq_h, freq_w], dim=-1)
    cos = torch.cat([freq_hw, freq_hw], dim=-1).cos()
    sin = torch.cat([freq_hw, freq_hw], dim=-1).sin()

    lengths = []
    for t, h, w in grid_thw:
        lengths.extend([h * w] * t)

    for li in range(depth):
        p = f"blocks.{li}."
        h_in = ln(x, g(p + "norm1.weight"), g(p + "norm1.bias"))
        qkv = h_in @ g(p + "attn.qkv.weight").T + g(p + "attn.qkv.bias")
        q, k, v = (
            qkv.reshape(n_patches, 3, heads, head_dim).permute(1, 0, 2, 3).unbind(0)
        )
        q = q * cos[:, None, :] + rotate_half(q) * sin[:, None, :]
        k = k * cos[:, None, :] + rotate_half(k) * sin[:, None, :]
        q = q.transpose(0, 1).unsqueeze(0)
        k = k.transpose(0, 1).unsqueeze(0)
        v = v.transpose(0, 1).unsqueeze(0)
        q_parts = torch.split(q, lengths, dim=2)
        k_parts = torch.split(k, lengths, dim=2)
        v_parts = torch.split(v, lengths, dim=2)
        outs = []
        for qp, kp, vp in zip(q_parts, k_parts, v_parts):
            scores = torch.matmul(qp, kp.transpose(2, 3)) * (head_dim ** -0.5)
            weights = F.softmax(scores, dim=-1, dtype=torch.float32)
            outs.append(torch.matmul(weights, vp))
        attn = torch.cat(outs, dim=2)
        # FIX: [1, heads, N, head_dim] -> [N, heads * head_dim]
        attn = attn.squeeze(0).transpose(0, 1).reshape(n_patches, hidden)
        x = x + (attn @ g(p + "attn.proj.weight").T + g(p + "attn.proj.bias"))

        h2 = ln(x, g(p + "norm2.weight"), g(p + "norm2.bias"))
        h2 = h2 @ g(p + "mlp.linear_fc1.weight").T + g(p + "mlp.linear_fc1.bias")
        h2 = F.gelu(h2, approximate="tanh")
        h2 = h2 @ g(p + "mlp.linear_fc2.weight").T + g(p + "mlp.linear_fc2.bias")
        x = x + h2

    m = ln(x, g("merger.norm.weight"), g("merger.norm.bias"))
    m = m.reshape(-1, hidden * merge_unit)
    m = m @ g("merger.linear_fc1.weight").T + g("merger.linear_fc1.bias")
    m = F.gelu(m, approximate="none")
    m = m @ g("merger.linear_fc2.weight").T + g("merger.linear_fc2.bias")
    return m


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixture", default=os.path.join(root, "fixtures", "tiny_qwen4exp_vision"))
    ap.add_argument(
        "--golden", default=os.path.join(root, "golden", "tiny_qwen4exp_vision_golden.json")
    )
    args = ap.parse_args()

    with open(os.path.join(args.fixture, "config.json")) as f:
        cfg = json.load(f)["vision_config"]
    with open(args.golden) as f:
        golden = json.load(f)
    tensors = load_safetensors(os.path.join(args.fixture, "model.safetensors"))
    pv = torch.tensor(golden["pixel_values"], dtype=torch.float32)
    grid = [golden["grid_thw"][i : i + 3] for i in range(0, len(golden["grid_thw"]), 3)]
    emb = vision_forward(tensors, cfg, pv, grid)
    golden["embeddings"] = emb.tolist()
    golden["note"] = (
        "Regenerated by tests/python/gen_tiny_qwen4exp_vision.py (fp32 torch reference "
        "with attention head->token transpose fix)."
    )
    with open(args.golden, "w") as f:
        json.dump(golden, f)
    print(f"wrote {golden['embeddings'][0][:4]} -> {args.golden}")


if __name__ == "__main__":
    main()
