#!/usr/bin/env python3
"""Generate tiny fixture weights + golden reference outputs for the Qwen-Image
C++17 port.

The reference formulas mirror the C++ implementation (which itself follows
coffin/models/qwenimage/*.py). Run with the repo's Python 3.12 + torch:

    C:\\Users\\MuWinds\\AppData\\Local\\Programs\\Python\\Python312\\python.exe \\
        tests/python/gen_qwenimage_golden.py

Writes:
    tests/fixtures/qwenimage_tiny/{vae,transformer,text_encoder,scheduler}/
    tests/golden/qwenimage_tiny_golden.json
"""

import json
import math
import os

import numpy as np
import torch
from safetensors.torch import save_file

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FIX = os.path.join(ROOT, "tests", "fixtures", "qwenimage_tiny")
GOLD_DIR = os.path.join(ROOT, "tests", "golden")
GOLD = os.path.join(GOLD_DIR, "qwenimage_tiny_golden.json")

torch.manual_seed(0)
np.random.seed(0)

# Tiny model configs

VAE_CFG = {
    "base_dim": 4,
    "decoder_base_dim": 4,
    "dim_mult": [1, 1, 1, 1, 1],
    "num_res_blocks": 1,
    "temperal_downsample": [0, 1, 1, 1],
    "z_dim": 4,
    "latents_mean": [0.0, 0.0, 0.0, 0.0],
    "latents_std": [1.0, 1.0, 1.0, 1.0],
}

DIT_CFG = {
    "num_attention_heads": 2,
    "attention_head_dim": 8,
    "num_layers": 1,
    "in_channels": 4,
    "context_in_dim": 8,
    "norm_eps": 1e-6,
    "rope_theta": 10000.0,
}

TEXT_CFG = {
    "hidden_size": 8,
    "num_attention_heads": 2,
    "num_key_value_heads": 1,
    "head_dim": 4,
    "num_hidden_layers": 1,
    "rope_theta": 10000.0,
    "rms_norm_eps": 1e-6,
    # Must match the row count of tests/fixtures/qwenimage_tiny/tokenizer.json
    # (tiny_tokenizer 274 + 4 个图像专用特殊 token，ids 274..277)。
    "vocab_size": 278,
    "intermediate_size": 12,
}

# 视觉塔迷你配置：2x2 patch 网格、merge 2，输出 1 个图像 token。
VISION_CFG = {
    "depth": 2,
    "hidden_size": 8,
    "intermediate_size": 12,
    "num_heads": 2,
    "in_channels": 3,
    "patch_size": 2,
    "temporal_patch_size": 1,
    "spatial_merge_size": 2,
    "num_position_embeddings": 16,
    "out_hidden_size": 8,
    "rope_theta": 10000.0,
    "layer_norm_eps": 1e-6,
    "deepstack_visual_indexes": [0],
    "_grid": (1, 2, 2),
    "_side": 4,
}

# 预处理器参数（与 tests/fixtures/qwenimage_tiny/preprocessor_config.json 对齐）。
PREPROC_CFG = {
    "patch_size": 2,
    "merge_size": 2,
    "temporal_patch_size": 1,
    "in_channels": 3,
    "image_mean": [0.5, 0.5, 0.5],
    "image_std": [0.5, 0.5, 0.5],
    "size": {"shortest_edge": 64, "longest_edge": 4096 * 4096},
}

IMAGE_TOKEN_ID = 151655

SCHED_CFG = {
    "num_train_timesteps": 1000,
    "shift_terminal": 0.02,
    "base_image_seq_len": 256,
    "max_image_seq_len": 8192,
    "base_shift": 0.5,
    "max_shift": 0.9,
}

def w_rand(*shape):
    return (torch.randn(shape) * 0.05).contiguous()

def w_bias(*shape):
    return torch.zeros(shape).contiguous()

# Scheduler reference (numpy, fp64 then cast f32)

def calculate_shift(seq_len, base=256.0, max_seq=4096.0, base_shift=0.5, max_shift=1.15):
    m = (max_shift - base_shift) / (max_seq - base)
    b = base_shift - m * base
    return seq_len * m + b

def scheduler_timesteps(steps, seq_len, cfg=SCHED_CFG):
    raw = np.linspace(1.0, 1.0 / steps, steps)
    mu = calculate_shift(seq_len, cfg["base_image_seq_len"], cfg["max_image_seq_len"],
                         cfg["base_shift"], cfg["max_shift"])
    emu = math.exp(mu)
    shifted = emu / (emu + (1.0 / raw - 1.0))
    scale = (1.0 - shifted[-1]) / (1.0 - cfg["shift_terminal"])
    z = 1.0 - (1.0 - shifted) / scale
    z = z.astype(np.float32)
    timesteps = (z * cfg["num_train_timesteps"]).astype(np.float32)
    sigmas = np.concatenate([z, np.array([0.0], dtype=np.float32)])
    return timesteps.tolist(), sigmas.tolist()

# VAE reference (layout [C, H, W], mirrors vae.py / C++ port)

EPS = 1e-12

def rms(x, gain, eps=EPS):
    # RMS over the last (feature) dim.
    sq = (x * x).mean(dim=-1, keepdim=True)
    inv = 1.0 / torch.sqrt(sq + eps)
    return x * inv * gain

def rms_vae(x, gain, eps=EPS):
    # VAE: channel RMS per spatial position, layout [C,H,W], gain [C].
    sq = (x * x).mean(dim=0, keepdim=True)
    inv = 1.0 / torch.sqrt(sq + eps)
    return x * inv * gain

def silu(x):
    return x * torch.sigmoid(x)

def conv3(x, w, b):
    # x [C,H,W], w [Co,Ci,1,3,3] (5-D causal kernel, T squeezed)
    ci, h, wd = x.shape
    co = w.shape[0]
    w = w.reshape(co, ci, 3, 3)
    out = torch.zeros(co, h, wd)
    for o in range(co):
        for i in range(h):
            for j in range(wd):
                acc = float(b[o]) if b is not None else 0.0
                for c in range(ci):
                    for di in (-1, 0, 1):
                        pi = i + di
                        if pi < 0 or pi >= h:
                            continue
                        for dj in (-1, 0, 1):
                            pj = j + dj
                            if pj < 0 or pj >= wd:
                                continue
                            acc += float(x[c, pi, pj]) * float(w[o, c, di + 1, dj + 1])
                out[o, i, j] = acc
    return out

def conv1(x, w, b):
    ci, h, wd = x.shape
    co = w.shape[0]
    w = w.reshape(co, ci)
    out = torch.zeros(co, h, wd)
    for o in range(co):
        acc = float(b[o]) if b is not None else 0.0
        out[o] = acc + (w[o, :, None, None] * x).sum(dim=0)
    return out

def resnet(x, n1g, n2g, c1, c2, short):
    h = conv1(x, short["w"], short["b"]) if short else x
    n1 = rms_vae(x, n1g[:, None, None])
    c1o = conv3(silu(n1), c1["w"], c1["b"])
    n2 = rms_vae(c1o, n2g[:, None, None])
    c2o = conv3(silu(n2), c2["w"], c2["b"])
    return h + c2o

def spatial_attn(x, normg, qkv, proj):
    c, h, w = x.shape
    n = h * w
    nrm = rms_vae(x, normg[:, None, None])
    xn = nrm.reshape(c, n).t()  # [N, C]
    qkv_w = qkv["w"]
    q = xn @ qkv_w[:c].t()
    k = xn @ qkv_w[c:2 * c].t()
    v = xn @ qkv_w[2 * c:].t()
    s = 1.0 / math.sqrt(c)
    q = q * s
    scores = torch.softmax(q @ k.t(), dim=-1)
    o = scores @ v  # [N, C]
    oc = o.t().reshape(c, h, w)
    res = conv1(oc, proj["w"], proj["b"])
    return x + res

def avgdown(x, co, ft, fs, group):
    ci, h, w = x.shape
    gcin = group // (ft * fs * fs)
    oh, ow = h // fs, w // fs
    out = torch.zeros(co, oh, ow)
    for o in range(co):
        for i in range(oh):
            for j in range(ow):
                acc = 0.0
                for ch in range(o * gcin, (o + 1) * gcin):
                    pool = x[ch, i * fs:i * fs + fs, j * fs:j * fs + fs].mean()
                    acc += pool / gcin
                out[o, i, j] = acc / ft
    return out

def dupup(x, co, ft, fs):
    ci, h, w = x.shape
    repeats = co * ft * fs * fs // ci
    oh, ow = h * fs, w * fs
    out = torch.zeros(co, oh, ow)
    for o in range(co):
        ch = o // repeats
        for i in range(h):
            for j in range(w):
                out[o, i * fs:i * fs + fs, j * fs:j * fs + fs] = x[ch, i, j]
    return out

def run_resnet(W, prefix, x):
    n1g = W[prefix + ".norm1.gamma"]
    n2g = W[prefix + ".norm2.gamma"]
    c1 = {"w": W[prefix + ".conv1.weight"], "b": W[prefix + ".conv1.bias"]}
    c2 = {"w": W[prefix + ".conv2.weight"], "b": W[prefix + ".conv2.bias"]}
    short = None
    sk = prefix + ".conv_shortcut.weight"
    if sk in W:
        short = {"w": W[sk], "b": W.get(prefix + ".conv_shortcut.bias", w_bias(x.shape[0]))}
    return resnet(x, n1g, n2g, c1, c2, short)

def run_attn(W, prefix, x):
    return spatial_attn(x, W[prefix + ".norm.gamma"],
                         {"w": W[prefix + ".to_qkv.weight"], "b": W[prefix + ".to_qkv.bias"]},
                         {"w": W[prefix + ".proj.weight"], "b": W[prefix + ".proj.bias"]})

def vae_plan(dims, td, last):
    plan = []
    for i in range(len(dims) - 1):
        flag = i != last
        ft = 2 if flag and i < len(td) and td[i] else 1
        fs = 2 if flag else 1
        plan.append((dims[i], dims[i + 1], ft, fs, 1 if flag else 0))
    return plan

def vae_encode(W, pixels, cfg):
    base = cfg["base_dim"]
    mult = cfg["dim_mult"]
    nrb = cfg["num_res_blocks"]
    td = cfg["temperal_downsample"]
    dims_e = [base] + [base * u for u in mult]
    n = len(mult)
    x = conv3(pixels, W["encoder.conv_in.weight"], W["encoder.conv_in.bias"])
    plan = vae_plan(dims_e, td, n - 1)
    for b, (ci, co, ft, fs, flag) in enumerate(plan):
        group = ci * ft * fs * fs // co
        short = avgdown(x, co, ft, fs, group)
        for r in range(nrb):
            x = run_resnet(W, f"encoder.down_blocks.{b}.resnets.{r}", x)
        if flag:
            x = stride2(x, {"w": W[f"encoder.down_blocks.{b}.downsampler.resample.1.weight"],
                            "b": W[f"encoder.down_blocks.{b}.downsampler.resample.1.bias"]})
        x = x + short
    x = run_resnet(W, "encoder.mid_block.resnets.0", x)
    x = run_attn(W, "encoder.mid_block.attentions.0", x)
    x = run_resnet(W, "encoder.mid_block.resnets.1", x)
    n = rms_vae(x, W["encoder.norm_out.gamma"][:, None, None], EPS)
    x = conv3(silu(n), W["encoder.conv_out.weight"], W["encoder.conv_out.bias"])
    x = conv1(x, W["quant_conv.weight"], W["quant_conv.bias"])
    z = x[: cfg["z_dim"]]
    mean = torch.tensor(cfg["latents_mean"])[:, None, None]
    std = torch.tensor(cfg["latents_std"])[:, None, None]
    return (z - mean) / std

def vae_decode(W, lat, cfg):
    base = cfg["base_dim"]
    mult = cfg["dim_mult"]
    nrb = cfg["num_res_blocks"]
    dims_d = [base * mult[-1]] + [base * u for u in mult[::-1]]
    n = len(mult)
    mean = torch.tensor(cfg["latents_mean"])[:, None, None]
    std = torch.tensor(cfg["latents_std"])[:, None, None]
    raw = lat * std + mean
    x = conv1(raw, W["post_quant_conv.weight"], W["post_quant_conv.bias"])
    x = conv3(x, W["decoder.conv_in.weight"], W["decoder.conv_in.bias"])
    x = run_resnet(W, "decoder.mid_block.resnets.0", x)
    x = run_attn(W, "decoder.mid_block.attentions.0", x)
    x = run_resnet(W, "decoder.mid_block.resnets.1", x)
    plan = vae_plan(dims_d, [], n - 1)
    for b, (ci, co, ft, fs, flag) in enumerate(plan):
        short = dupup(x, co, ft, fs) if flag else None
        for r in range(nrb + 1):
            x = run_resnet(W, f"decoder.up_blocks.{b}.resnets.{r}", x)
        if flag:
            up = upsample2x(x)
            x = conv3(up, W[f"decoder.up_blocks.{b}.upsampler.resample.1.weight"],
                      W[f"decoder.up_blocks.{b}.upsampler.resample.1.bias"])
        if short is not None:
            x = x + short
    n = rms_vae(x, W["decoder.norm_out.gamma"][:, None, None], EPS)
    x = conv3(silu(n), W["decoder.conv_out.weight"], W["decoder.conv_out.bias"])
    return x.clamp(-1, 1)

def upsample2x(x):
    return x.repeat_interleave(2, dim=1).repeat_interleave(2, dim=2)

def stride2(x, s):
    ci, h, w = x.shape
    co = s["w"].shape[0]
    sw = s["w"].reshape(co, ci, 3, 3)
    oh, ow = (h + 1 - 3) // 2 + 1, (w + 1 - 3) // 2 + 1
    out = torch.zeros(co, oh, ow)
    for o in range(co):
        for i in range(oh):
            for j in range(ow):
                acc = s["b"][o].clone()
                for c in range(ci):
                    for di in (-1, 0, 1):
                        pi = 2 * i + di
                        if pi < 0 or pi >= h:
                            continue
                        for dj in (-1, 0, 1):
                            pj = 2 * j + dj
                            if pj < 0 or pj >= w:
                                continue
                            acc += x[c, pi, pj] * sw[o, c, di + 1, dj + 1]
                out[o, i, j] = acc
    return out

# DiT reference

def dit_plan(shapes, mask, s_vlm, theta=10000.0):
    lens = [h * w for _, h, w in shapes]
    n = sum(lens)
    n_tgt = lens[-1]
    slots = [l // 4 for l in lens]
    block_of_slot = []
    for b, k in enumerate(slots):
        block_of_slot += [b] * k

    idx, ids = [], []
    packed = 0
    for r in range(s_vlm + n_tgt // 4):
        is_img = bool(mask[r]) if r < s_vlm else True
        if is_img:
            for _ in range(4):
                idx.append(s_vlm + packed)
                ids.append(block_of_slot[packed // 4])
                packed += 1
        else:
            idx.append(r)
            ids.append(-1)

    seq = len(idx)
    prefix = seq - n_tgt
    bound = [seq] * seq
    qcausal = [0] * seq

    # runs over prefix
    start = 0
    for i in range(1, prefix + 1):
        if i == prefix or ids[i] != ids[start]:
            is_text = ids[start] < 0
            for t in range(start, i):
                bound[t] = i
                qcausal[t] = 1 if is_text else 0
            start = i

    halfs = [8, 28, 28]
    inv = [[1.0 / theta ** (f / halfs[a]) for f in range(halfs[a])] for a in range(3)]
    is_img = [idx[j] >= s_vlm for j in range(seq)]

    frame, hh, ww = [], [], []
    cursor = position = 0
    for _, height, width in shapes:
        st = cursor
        while st < seq and not is_img[st]:
            st += 1
        frame += list(range(position, position + st - cursor))
        position += st - cursor
        cursor = st + height * width
        frame += [position] * (height * width)
        position += max(height, width)
        hh += [h for h in range(-(height - height // 2), height // 2) for _ in range(width)]
        ww += [w for _ in range(height) for w in range(-(width - width // 2), width // 2)]
    if cursor < seq:
        frame += list(range(position, position + seq - cursor))
    ii = 0
    hi, wi = [], []
    for j in range(seq):
        if is_img[j]:
            hi.append(hh[ii])
            wi.append(ww[ii])
            ii += 1
        else:
            hi.append(frame[j])
            wi.append(frame[j])

    cos, sin = [], []
    for j in range(seq):
        phases = [frame[j], hi[j], wi[j]]
        row_c, row_s = [], []
        off = 0
        for a in range(3):
            for f in range(halfs[a]):
                ph = phases[a] * inv[a][f]
                row_c.append(math.cos(ph))
                row_s.append(math.sin(ph))
        cos.append(row_c)
        sin.append(row_s)

    return {"idx": idx, "bound": bound, "qcausal": qcausal, "cos": cos, "sin": sin,
            "seq": seq, "prefix": prefix, "n": n, "n_tgt": n_tgt, "s_vlm": s_vlm}

def rope_int(q, k, plan, nh, hd):
    J = plan["seq"]
    half = hd // 2
    cos = torch.tensor(plan["cos"])
    sin = torch.tensor(plan["sin"])
    q = q.reshape(J, nh, hd)
    k = k.reshape(J, nh, hd)
    for j in range(J):
        for h in range(nh):
            for f in range(half):
                c, s = cos[j, f], sin[j, f]
                for t in (q, k):
                    x0, x1 = t[j, h, 2 * f], t[j, h, 2 * f + 1]
                    t[j, h, 2 * f] = x0 * c - x1 * s
                    t[j, h, 2 * f + 1] = x0 * s + x1 * c
    return q.reshape(J, nh * hd), k.reshape(J, nh * hd)

def dit_forward(W, x, ctx, t, plan):
    cfg = DIT_CFG
    dim = cfg["num_attention_heads"] * cfg["attention_head_dim"]
    nh = cfg["num_attention_heads"]
    hd = cfg["attention_head_dim"]
    ch = cfg["in_channels"]
    ctx_dim = cfg["context_in_dim"]
    J = plan["seq"]
    eps = cfg["norm_eps"]

    img = x @ W["img_in.weight"].t()
    ctx_rms = rms(ctx, 1 + W["txt_in.text_norm.weight"], eps)
    txt = torch.nn.functional.gelu(ctx_rms @ W["txt_in.in_layer.weight"].t(), approximate="tanh")
    txt = txt @ W["txt_in.out_layer.weight"].t()  # [S, dim]

    table = torch.cat([txt, img], dim=0)
    joint = table[plan["idx"]]

    half = 128
    freq = np.exp(-np.log(10000.0) * np.arange(half) / half)
    ph = 1000.0 * t * freq
    emb = torch.tensor(np.concatenate([np.cos(ph), np.sin(ph)]).astype(np.float32))
    emb0 = torch.cat([torch.ones(half), torch.zeros(half)])
    rows = torch.stack([emb, emb0])
    h1 = torch.nn.functional.silu(rows @ W["time_text_embed.timestep_embedder.linear_1.weight"].t())
    temb = h1 @ W["time_text_embed.timestep_embedder.linear_2.weight"].t()
    m = (torch.nn.functional.silu(temb) @ W["modulation.1.weight"].t()).reshape(2, 4, dim).reshape(8, dim)  # noqa

    scale = [m[0], m[4], m[2], m[6]]
    gate = [torch.tanh(m[5]), torch.tanh(m[1]) - torch.tanh(m[5]),
            torch.tanh(m[7]), torch.tanh(m[3]) - torch.tanh(m[7])]
    head = (torch.nn.functional.silu(temb) @ W["norm_out.linear.weight"].t())[0]

    xj = joint
    for li in range(cfg["num_layers"]):
        b = f"transformer_blocks.{li}."
        n1 = torch.nn.functional.layer_norm(xj, [dim])
        sc = torch.stack([scale[1] if j < plan["prefix"] else scale[0] for j in range(J)])
        a = n1 * (1 + sc)
        q = a @ W[b + "attn.to_q.weight"].t()
        k = a @ W[b + "attn.to_k.weight"].t()
        v = a @ W[b + "attn.to_v.weight"].t()
        q = q.reshape(J, nh, hd)
        k = k.reshape(J, nh, hd)
        v = v.reshape(J, nh, hd)
        q = rms(q.reshape(J * nh, hd), W[b + "attn.norm_q.weight"][None, :], eps).reshape(J, nh, hd)
        k = rms(k.reshape(J * nh, hd), W[b + "attn.norm_k.weight"][None, :], eps).reshape(J, nh, hd)
        q, k = rope_int(q, k, plan, nh, hd)
        q = q.reshape(J, nh, hd)
        k = k.reshape(J, nh, hd)
        v = v.reshape(J, nh, hd)

        out_att = torch.zeros(J, nh, hd)
        for h in range(nh):
            scores = (q[:, h, :] @ k[:, h, :].t()) / math.sqrt(hd)
            for i in range(J):
                for j in range(J):
                    if j >= plan["bound"][i] or (plan["qcausal"][i] and j > i):
                        scores[i, j] = -float("inf")
            scores = torch.softmax(scores, dim=-1)
            out_att[:, h, :] = scores @ v[:, h, :]
        oproj = out_att.reshape(J, dim) @ W[b + "attn.to_out.0.weight"].t()
        # 对齐 dit.py 481-482：全序列先叠基础门 gate[0]，目标段再叠 delta 门
        # gate[1]；prefix 段为 gate[0]，target 段为 gate[0]+gate[1]。
        g = torch.stack([gate[0] if j < plan["prefix"] else gate[0] + gate[1]
                         for j in range(J)])
        xj = xj + oproj * g

        n2 = torch.nn.functional.layer_norm(xj, [dim])
        sc2 = torch.stack([scale[3] if j < plan["prefix"] else scale[2] for j in range(J)])
        bb = n2 * (1 + sc2)
        gg = torch.nn.functional.silu(bb @ W[b + "img_mlp.gate_layer.weight"].t())
        up = bb @ W[b + "img_mlp.proj.weight"].t()
        act = gg * up
        ymlp = act @ W[b + "img_mlp.out.weight"].t()
        # 对齐 dit.py 492-493：prefix 段 gate[2]，target 段 gate[2]+gate[3]。
        g2 = torch.stack([gate[2] if j < plan["prefix"] else gate[2] + gate[3]
                          for j in range(J)])
        xj = xj + ymlp * g2

    yn = torch.nn.functional.layer_norm(xj, [dim]) * head
    yt = yn[plan["prefix"]:]
    out = yt @ W["proj_out.weight"].t()
    return out

# Text reference (plain LLM tower)

def text_forward(W, ids, cfg):
    hidden = cfg["hidden_size"]
    nh = cfg["num_attention_heads"]
    nkv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    inter = cfg["intermediate_size"]
    eps = cfg["rms_norm_eps"]
    S = len(ids)
    x = W["model.language_model.embed_tokens.weight"][ids]

    for li in range(cfg["num_hidden_layers"]):
        b = f"model.language_model.layers.{li}."
        n1 = rms(x, W[b + "input_layernorm.weight"][None, :], eps)
        q = (n1 @ W[b + "self_attn.q_proj.weight"].t()).reshape(S, nh, hd)
        k = (n1 @ W[b + "self_attn.k_proj.weight"].t()).reshape(S, nkv, hd)
        v = (n1 @ W[b + "self_attn.v_proj.weight"].t()).reshape(S, nkv, hd)
        q = rms(q.reshape(S * nh, hd), W[b + "self_attn.q_norm.weight"][None, :], eps).reshape(S, nh, hd)
        k = rms(k.reshape(S * nkv, hd), W[b + "self_attn.k_norm.weight"][None, :], eps).reshape(S, nkv, hd)

        # half-split rope (q over nh heads, k over nkv heads)
        for pos in range(S):
            for h in range(nh):
                for f in range(hd // 2):
                    freq = 1.0 / cfg["rope_theta"] ** (2 * f / hd)
                    ph = pos * freq
                    c, s = math.cos(ph), math.sin(ph)
                    x0, x1 = q[pos, h, f], q[pos, h, f + hd // 2]
                    q[pos, h, f] = x0 * c - x1 * s
                    q[pos, h, f + hd // 2] = x0 * s + x1 * c
            for h in range(nkv):
                for f in range(hd // 2):
                    freq = 1.0 / cfg["rope_theta"] ** (2 * f / hd)
                    ph = pos * freq
                    c, s = math.cos(ph), math.sin(ph)
                    x0, x1 = k[pos, h, f], k[pos, h, f + hd // 2]
                    k[pos, h, f] = x0 * c - x1 * s
                    k[pos, h, f + hd // 2] = x0 * s + x1 * c

        att = torch.zeros(S, nh, hd)
        for head in range(nh):
            kv = head * nkv // nh
            scores = (q[:, head, :] @ k[:, kv, :].t()) / math.sqrt(hd)
            mask = torch.tril(torch.ones(S, S, dtype=torch.bool))
            scores = scores.masked_fill(~mask, -float("inf"))
            scores = torch.softmax(scores, dim=-1)
            att[:, head, :] = scores @ v[:, kv, :]
        o = att.reshape(S, hidden) @ W[b + "self_attn.o_proj.weight"].t()
        x = x + o

        n2 = rms(x, W[b + "post_attention_layernorm.weight"][None, :], eps)
        g = torch.nn.functional.silu(n2 @ W[b + "mlp.gate_proj.weight"].t())
        u = n2 @ W[b + "mlp.up_proj.weight"].t()
        x = x + (g * u) @ W[b + "mlp.down_proj.weight"].t()
    return x


# Vision tower reference (mirrors C++ qwenimage_vision.cpp, fp32).

def ln_t(x, w, b, eps=1e-6):
    mean = x.mean(-1, keepdim=True)
    var = x.var(-1, keepdim=True, unbiased=False)
    return (x - mean) / torch.sqrt(var + eps) * w + b


def _raster(k, gh, gw, m):
    gwm = gw // m
    br = k // (gwm * m * m)
    rem = k % (gwm * m * m)
    bc = rem // (m * m)
    intra = rem % (m * m)
    return (br * m + intra // m, bc * m + intra % m)


def _merger_forward(M, x, n, H, m, out_dim, post, eps=1e-6):
    wide = m * m * H
    n_out = n // (m * m)
    if post:
        z = ln_t(x.reshape(n_out, wide), M["norm.weight"], M["norm.bias"], eps)
    else:
        z = ln_t(x, M["norm.weight"], M["norm.bias"], eps).reshape(n_out, wide)
    h1 = z @ M["linear_fc1.weight"].t() + M["linear_fc1.bias"]
    h1 = 0.5 * h1 * (1 + torch.erf(h1 / math.sqrt(2.0)))
    return h1 @ M["linear_fc2.weight"].t() + M["linear_fc2.bias"]


def vision_forward(W, patches, vcfg):
    H = vcfg["hidden_size"]
    heads = vcfg["num_heads"]
    hd = H // heads
    m = vcfg["spatial_merge_size"]
    _, gh, gw = vcfg["_grid"]
    n = gh * gw
    inter = vcfg["intermediate_size"]
    side = vcfg["_side"]
    theta = vcfg["rope_theta"]

    x = patches @ W["model.visual.patch_embed.proj.weight"].t() + \
        W["model.visual.patch_embed.proj.bias"]

    table = W["model.visual.pos_embed.weight"]
    pe = torch.zeros(n, H)
    for tok in range(n):
        row, col = _raster(tok, gh, gw, m)
        ys = row * (side - 1) / max(gh - 1, 1)
        xs = col * (side - 1) / max(gw - 1, 1)
        y0, x0 = int(math.floor(ys)), int(math.floor(xs))
        y1, x1 = min(y0 + 1, side - 1), min(x0 + 1, side - 1)
        wy, wx = ys - y0, xs - x0
        wt = [(1 - wy) * (1 - wx), (1 - wy) * wx, wy * (1 - wx), wy * wx]
        idx = [y0 * side + x0, y0 * side + x1, y1 * side + x0, y1 * side + x1]
        pe[tok] = sum(wt[k] * table[idx[k]] for k in range(4))
    x = x + pe

    half = hd // 2
    quarter = hd // 4
    inv = [1.0 / theta ** (2 * j / half) for j in range(quarter)]
    cos = torch.zeros(n, hd)
    sin = torch.zeros(n, hd)
    for tok in range(n):
        row, col = _raster(tok, gh, gw, m)
        ah = [row * f for f in inv]
        aw = [col * f for f in inv]
        ang = ah + aw + ah + aw
        cos[tok] = torch.cos(torch.tensor(ang))
        sin[tok] = torch.sin(torch.tensor(ang))

    def rope(q, k):
        for tok in range(n):
            for h in range(heads):
                for f in range(half):
                    c, s = cos[tok, f], sin[tok, f]
                    for t in (q, k):
                        a = t[tok, h, f]
                        b = t[tok, h, half + f]
                        t[tok, h, f] = a * c - b * s
                        t[tok, h, half + f] = a * s + b * c

    deep_x = []
    for li in range(vcfg["depth"]):
        b = f"model.visual.blocks.{li}."
        ln1 = ln_t(x, W[b + "norm1.weight"], W[b + "norm1.bias"])
        qkv = ln1 @ W[b + "attn.qkv.weight"].t() + W[b + "attn.qkv.bias"]
        q = qkv[:, :H].reshape(n, heads, hd)
        k = qkv[:, H:2 * H].reshape(n, heads, hd)
        v = qkv[:, 2 * H:].reshape(n, heads, hd)
        rope(q, k)
        scores = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(hd), dim=-1)
        o = (scores @ v).reshape(n, H)
        x = x + (o @ W[b + "attn.proj.weight"].t() + W[b + "attn.proj.bias"])

        ln2 = ln_t(x, W[b + "norm2.weight"], W[b + "norm2.bias"])
        h1 = ln2 @ W[b + "mlp.linear_fc1.weight"].t() + W[b + "mlp.linear_fc1.bias"]
        h1 = torch.nn.functional.gelu(h1, approximate="tanh")
        x = x + (h1 @ W[b + "mlp.linear_fc2.weight"].t() +
                 W[b + "mlp.linear_fc2.bias"])
        if li in vcfg["deepstack_visual_indexes"]:
            deep_x.append(x.clone())

    def merger(prefix, post, xs):
        M = {k.split(prefix)[1]: v for k, v in W.items() if k.startswith(prefix)}
        return _merger_forward(M, xs, n, H, m, vcfg["out_hidden_size"], post)

    merged = merger("model.visual.merger.", False, x)
    deep = [merger(f"model.visual.deepstack_merger_list.{j}.", True, deep_x[j])
            for j in range(len(vcfg["deepstack_visual_indexes"]))]
    return merged, deep


def text_forward_mm(W, ids, images, cfg, vcfg):
    """带图像段的编码器前向；images 为 [(grid, patches)]，顺序对齐占位段。"""
    hidden = cfg["hidden_size"]
    nh = cfg["num_attention_heads"]
    nkv = cfg["num_key_value_heads"]
    hd = cfg["head_dim"]
    inter = cfg["intermediate_size"]
    eps = cfg["rms_norm_eps"]
    theta = cfg["rope_theta"]
    S = len(ids)

    runs = []
    i = 0
    while i < S:
        if ids[i] != IMAGE_TOKEN_ID:
            i += 1
            continue
        j = i
        while j < S and ids[j] == IMAGE_TOKEN_ID:
            j += 1
        runs.append((i, j))
        i = j

    pos = torch.zeros(3, S, dtype=torch.int64)
    for s in range(S):
        pos[:, s] = s
    for gi, (a, b) in enumerate(runs):
        _, gh, gw = images[gi][0]
        mh = gh // vcfg["spatial_merge_size"]
        mw = gw // vcfg["spatial_merge_size"]
        for r in range(b - a):
            pos[0, a + r] = a
            pos[1, a + r] = a + r // mw
            pos[2, a + r] = a + r % mw

    half = hd // 2
    inv = [1.0 / theta ** (2 * f / hd) for f in range(half)]
    msec = [24, 20, 20]
    axis = [0] * half
    for dim in (1, 2):
        for f in range(dim, min(msec[dim] * 3, half), 3):
            axis[f] = dim
    phase = pos[axis, :].t().double() * torch.tensor(inv).double()
    cos = torch.cat([torch.cos(phase), torch.cos(phase)], -1).float()
    sin = torch.cat([torch.sin(phase), torch.sin(phase)], -1).float()

    x = torch.zeros(S, hidden)
    for i, tok in enumerate(ids):
        if tok != IMAGE_TOKEN_ID:
            x[i] = W["model.language_model.embed_tokens.weight"][tok]
    vis = [vision_forward(W, patches, vcfg) for _, patches in images]
    for gi, (a, b) in enumerate(runs):
        x[a:b] = vis[gi][0]

    for li in range(cfg["num_hidden_layers"]):
        b = f"model.language_model.layers.{li}."
        n1 = rms(x, W[b + "input_layernorm.weight"][None, :], eps)
        q = (n1 @ W[b + "self_attn.q_proj.weight"].t()).reshape(S, nh, hd)
        k = (n1 @ W[b + "self_attn.k_proj.weight"].t()).reshape(S, nkv, hd)
        v = (n1 @ W[b + "self_attn.v_proj.weight"].t()).reshape(S, nkv, hd)
        q = rms(q.reshape(S * nh, hd), W[b + "self_attn.q_norm.weight"][None, :],
                eps).reshape(S, nh, hd)
        k = rms(k.reshape(S * nkv, hd), W[b + "self_attn.k_norm.weight"][None, :],
                eps).reshape(S, nkv, hd)

        for tok in range(S):
            for h in range(nh):
                for f in range(half):
                    c, s = cos[tok, f], sin[tok, f]
                    x0, x1 = q[tok, h, f], q[tok, h, f + half]
                    q[tok, h, f] = x0 * c - x1 * s
                    q[tok, h, f + half] = x0 * s + x1 * c
            for h in range(nkv):
                for f in range(half):
                    c, s = cos[tok, f], sin[tok, f]
                    x0, x1 = k[tok, h, f], k[tok, h, f + half]
                    k[tok, h, f] = x0 * c - x1 * s
                    k[tok, h, f + half] = x0 * s + x1 * c

        att = torch.zeros(S, nh, hd)
        for head in range(nh):
            kv = head * nkv // nh
            scores = (q[:, head, :] @ k[:, kv, :].t()) / math.sqrt(hd)
            mask = torch.tril(torch.ones(S, S, dtype=torch.bool))
            scores = scores.masked_fill(~mask, -float("inf"))
            scores = torch.softmax(scores, dim=-1)
            att[:, head, :] = scores @ v[:, kv, :]
        o = att.reshape(S, hidden) @ W[b + "self_attn.o_proj.weight"].t()
        x = x + o

        n2 = rms(x, W[b + "post_attention_layernorm.weight"][None, :], eps)
        g = torch.nn.functional.silu(n2 @ W[b + "mlp.gate_proj.weight"].t())
        u = n2 @ W[b + "mlp.up_proj.weight"].t()
        x = x + (g * u) @ W[b + "mlp.down_proj.weight"].t()

        if li < len(vis[0][1]):
            for gi, (a, b) in enumerate(runs):
                x[a:b] = x[a:b] + vis[gi][1][li]
    return x

# Build fixture weights

def make_vae_weights():
    W = {}
    cfg = VAE_CFG
    base = cfg["base_dim"]
    mult = cfg["dim_mult"]
    nrb = cfg["num_res_blocks"]
    td = cfg["temperal_downsample"]
    dims_e = [base] + [base * u for u in mult]
    dims_d = [base * mult[-1]] + [base * u for u in mult[::-1]]

    def resnet(prefix, cin, cout):
        W[prefix + ".norm1.gamma"] = w_rand(cout)
        W[prefix + ".norm2.gamma"] = w_rand(cout)
        W[prefix + ".conv1.weight"] = w_rand(cout, cin, 1, 3, 3)
        W[prefix + ".conv1.bias"] = w_bias(cout)
        W[prefix + ".conv2.weight"] = w_rand(cout, cout, 1, 3, 3)
        W[prefix + ".conv2.bias"] = w_bias(cout)
        if cin != cout:
            W[prefix + ".conv_shortcut.weight"] = w_rand(cout, cin, 1, 1, 1)

    def attn(prefix, c):
        W[prefix + ".norm.gamma"] = w_rand(c)
        W[prefix + ".to_qkv.weight"] = w_rand(3 * c, c)
        W[prefix + ".to_qkv.bias"] = w_bias(3 * c)
        W[prefix + ".proj.weight"] = w_rand(c, c, 1, 1, 1)
        W[prefix + ".proj.bias"] = w_bias(c)

    # decoder
    W["post_quant_conv.weight"] = w_rand(dims_d[0], cfg["z_dim"], 1, 1, 1)
    W["post_quant_conv.bias"] = w_bias(dims_d[0])
    W["decoder.conv_in.weight"] = w_rand(dims_d[0], dims_d[0], 1, 3, 3)
    W["decoder.conv_in.bias"] = w_bias(dims_d[0])
    resnet("decoder.mid_block.resnets.0", dims_d[0], dims_d[0])
    resnet("decoder.mid_block.resnets.1", dims_d[0], dims_d[0])
    attn("decoder.mid_block.attentions.0", dims_d[0])
    W["decoder.norm_out.gamma"] = w_rand(dims_d[0])
    W["decoder.conv_out.weight"] = w_rand(4, dims_d[0], 1, 3, 3)
    W["decoder.conv_out.bias"] = w_bias(4)
    for b in range(len(dims_d) - 1):
        for r in range(nrb + 1):
            resnet(f"decoder.up_blocks.{b}.resnets.{r}", dims_d[b], dims_d[b + 1] if r == 0 else dims_d[b + 1])
        W[f"decoder.up_blocks.{b}.upsampler.resample.1.weight"] = w_rand(dims_d[b + 1], dims_d[b + 1], 1, 3, 3)
        W[f"decoder.up_blocks.{b}.upsampler.resample.1.bias"] = w_bias(dims_d[b + 1])

    # encoder
    W["encoder.conv_in.weight"] = w_rand(dims_e[0], 4, 1, 3, 3)
    W["encoder.conv_in.bias"] = w_bias(dims_e[0])
    for b in range(len(dims_e) - 1):
        for r in range(nrb):
            resnet(f"encoder.down_blocks.{b}.resnets.{r}", dims_e[b], dims_e[b + 1] if r == 0 else dims_e[b])
        W[f"encoder.down_blocks.{b}.downsampler.resample.1.weight"] = w_rand(dims_e[b + 1], dims_e[b + 1], 1, 3, 3)
        W[f"encoder.down_blocks.{b}.downsampler.resample.1.bias"] = w_bias(dims_e[b + 1])
    resnet("encoder.mid_block.resnets.0", dims_e[-1], dims_e[-1])
    resnet("encoder.mid_block.resnets.1", dims_e[-1], dims_e[-1])
    attn("encoder.mid_block.attentions.0", dims_e[-1])
    W["encoder.norm_out.gamma"] = w_rand(dims_e[-1])
    W["encoder.conv_out.weight"] = w_rand(dims_e[-1], dims_e[-1], 1, 3, 3)
    W["encoder.conv_out.bias"] = w_bias(dims_e[-1])
    W["quant_conv.weight"] = w_rand(cfg["z_dim"], dims_e[-1], 1, 1, 1)
    W["quant_conv.bias"] = w_bias(cfg["z_dim"])
    return W

def make_dit_weights():
    cfg = DIT_CFG
    dim = cfg["num_attention_heads"] * cfg["attention_head_dim"]
    W = {}
    W["img_in.weight"] = w_rand(dim, cfg["in_channels"])
    W["txt_in.text_norm.weight"] = w_rand(cfg["context_in_dim"])
    W["txt_in.in_layer.weight"] = w_rand(dim, cfg["context_in_dim"])
    W["txt_in.out_layer.weight"] = w_rand(dim, dim)
    W["time_text_embed.timestep_embedder.linear_1.weight"] = w_rand(dim, 256)
    W["time_text_embed.timestep_embedder.linear_2.weight"] = w_rand(dim, dim)
    W["modulation.1.weight"] = w_rand(4 * dim, dim)
    W["norm_out.linear.weight"] = w_rand(dim, dim)
    W["proj_out.weight"] = w_rand(cfg["in_channels"], dim)
    for li in range(cfg["num_layers"]):
        b = f"transformer_blocks.{li}."
        W[b + "attn.to_q.weight"] = w_rand(dim, dim)
        W[b + "attn.to_k.weight"] = w_rand(dim, dim)
        W[b + "attn.to_v.weight"] = w_rand(dim, dim)
        W[b + "attn.to_out.0.weight"] = w_rand(dim, dim)
        W[b + "attn.norm_q.weight"] = w_rand(cfg["attention_head_dim"])
        W[b + "attn.norm_k.weight"] = w_rand(cfg["attention_head_dim"])
        W[b + "img_mlp.proj.weight"] = w_rand(12, dim)
        W[b + "img_mlp.gate_layer.weight"] = w_rand(12, dim)
        W[b + "img_mlp.out.weight"] = w_rand(dim, 12)
    return W

def make_vision_weights(vcfg):
    H = vcfg["hidden_size"]
    heads = vcfg["num_heads"]
    hd = H // heads
    m = vcfg["spatial_merge_size"]
    inter = vcfg["intermediate_size"]
    merger_h = 16
    wide = m * m * H
    patch_dim = vcfg["in_channels"] * vcfg["temporal_patch_size"] * \
        vcfg["patch_size"] ** 2
    W = {}
    W["model.visual.patch_embed.proj.weight"] = w_rand(H, patch_dim)
    W["model.visual.patch_embed.proj.bias"] = w_bias(H)
    W["model.visual.pos_embed.weight"] = w_rand(vcfg["_side"] ** 2, H)
    for li in range(vcfg["depth"]):
        b = f"model.visual.blocks.{li}."
        W[b + "norm1.weight"] = w_rand(H)
        W[b + "norm1.bias"] = w_rand(H)
        W[b + "norm2.weight"] = w_rand(H)
        W[b + "norm2.bias"] = w_rand(H)
        W[b + "attn.qkv.weight"] = w_rand(3 * H, H)
        W[b + "attn.qkv.bias"] = w_bias(3 * H)
        W[b + "attn.proj.weight"] = w_rand(H, H)
        W[b + "attn.proj.bias"] = w_bias(H)
        W[b + "mlp.linear_fc1.weight"] = w_rand(inter, H)
        W[b + "mlp.linear_fc1.bias"] = w_bias(inter)
        W[b + "mlp.linear_fc2.weight"] = w_rand(H, inter)
        W[b + "mlp.linear_fc2.bias"] = w_bias(H)

    def merger(prefix, post):
        nsize = wide if post else H
        W[prefix + "norm.weight"] = w_rand(nsize)
        W[prefix + "norm.bias"] = w_rand(nsize)
        W[prefix + "linear_fc1.weight"] = w_rand(merger_h, wide)
        W[prefix + "linear_fc1.bias"] = w_bias(merger_h)
        W[prefix + "linear_fc2.weight"] = w_rand(H, merger_h)
        W[prefix + "linear_fc2.bias"] = w_bias(H)

    merger("model.visual.merger.", False)
    for j in range(len(vcfg["deepstack_visual_indexes"])):
        merger(f"model.visual.deepstack_merger_list.{j}.", True)
    return W


def make_text_weights():
    cfg = TEXT_CFG
    h = cfg["hidden_size"]
    W = {}
    W["model.language_model.embed_tokens.weight"] = w_rand(cfg["vocab_size"], h)
    for li in range(cfg["num_hidden_layers"]):
        b = f"model.language_model.layers.{li}."
        W[b + "input_layernorm.weight"] = w_rand(h)
        W[b + "post_attention_layernorm.weight"] = w_rand(h)
        W[b + "self_attn.q_proj.weight"] = w_rand(cfg["num_attention_heads"] * cfg["head_dim"], h)
        W[b + "self_attn.k_proj.weight"] = w_rand(cfg["num_key_value_heads"] * cfg["head_dim"], h)
        W[b + "self_attn.v_proj.weight"] = w_rand(cfg["num_key_value_heads"] * cfg["head_dim"], h)
        W[b + "self_attn.o_proj.weight"] = w_rand(h, h)
        W[b + "self_attn.q_norm.weight"] = w_rand(cfg["head_dim"])
        W[b + "self_attn.k_norm.weight"] = w_rand(cfg["head_dim"])
        W[b + "mlp.gate_proj.weight"] = w_rand(cfg["intermediate_size"], h)
        W[b + "mlp.up_proj.weight"] = w_rand(cfg["intermediate_size"], h)
        W[b + "mlp.down_proj.weight"] = w_rand(h, cfg["intermediate_size"])
    W.update(make_vision_weights(VISION_CFG))
    return W

def save_dir(sub, cfg, weights):
    d = os.path.join(FIX, sub)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    save_file(weights, os.path.join(d, "model.safetensors"))

def flat(t):
    return t.reshape(-1).tolist()

def augment_tokenizer():
    """把图像专用特殊 token 注入 tiny tokenizer（vocab 274 -> 278）。"""
    src = os.path.join(ROOT, "tests", "fixtures", "tiny_tokenizer", "tokenizer.json")
    with open(src) as f:
        tok = json.load(f)
    extra = [
        # `<|image_pad|>` 用真实模型的占位 id（文本塔按此 id 识别图像行）。
        ("<|image_pad|>", 151655),
        ("<|vision_start|>", 275),
        ("<|vision_end|>", 276),
        ("<image1>", 277),
    ]
    for content, id_ in extra:
        tok["model"]["vocab"][content] = id_
        tok["added_tokens"].append({
            "id": id_, "content": content, "special": True,
            "rstrip": False, "lstrip": False, "normalized": False,
            "single_word": False,
        })
    dst = os.path.join(FIX, "tokenizer.json")
    with open(dst, "w") as f:
        json.dump(tok, f, indent=2)


def main():
    os.makedirs(FIX, exist_ok=True)
    os.makedirs(GOLD_DIR, exist_ok=True)
    augment_tokenizer()

    # scheduler golden
    ts, sigmas = scheduler_timesteps(3, 16)

    # VAE fixture + golden
    vae_w = make_vae_weights()
    save_dir("vae", VAE_CFG, vae_w)

    pixels = (torch.rand(4, 32, 32) * 2 - 1)
    lat_ref = vae_encode(vae_w, pixels, VAE_CFG)
    dec_ref = vae_decode(vae_w, lat_ref, VAE_CFG)

    # DiT fixture + golden
    dit_w = make_dit_weights()
    save_dir("transformer", DIT_CFG, dit_w)

    x = torch.randn(4, DIT_CFG["in_channels"])
    ctx = torch.randn(4, DIT_CFG["context_in_dim"])
    plan = dit_plan([(1, 2, 2)], [0, 0, 0, 0], 4, DIT_CFG["rope_theta"])
    dit_out = dit_forward(dit_w, x, ctx, 0.3, plan)

    # Text fixture + golden
    text_w = make_text_weights()
    vcfg_out = {k: v for k, v in VISION_CFG.items() if not k.startswith("_")}
    save_dir("text_encoder", {"text_config": TEXT_CFG, "vision_config": vcfg_out},
             text_w)
    with open(os.path.join(FIX, "text_encoder", "preprocessor_config.json"), "w") as f:
        json.dump(PREPROC_CFG, f, indent=2)
    ids = [1, 3, 5, 7, 9, 11]
    text_out = text_forward(text_w, ids, TEXT_CFG)

    # 视觉塔 + 图像条件编码 golden
    vpatches = torch.randn(4, 12)
    vmerged, vdeep = vision_forward(text_w, vpatches, VISION_CFG)
    mm_ids = [1, IMAGE_TOKEN_ID, 3, 5]
    mm_out = text_forward_mm(text_w, mm_ids,
                             [((1, 2, 2), vpatches)], TEXT_CFG, VISION_CFG)

    # Scheduler fixture
    os.makedirs(os.path.join(FIX, "scheduler"), exist_ok=True)
    with open(os.path.join(FIX, "scheduler", "scheduler_config.json"), "w") as f:
        json.dump(SCHED_CFG, f, indent=2)

    golden = {
        "scheduler": {"steps": 3, "seq_len": 16, "timesteps": ts, "sigmas": sigmas},
        "vae": {
            "pixels": flat(pixels),
            "latents": flat(lat_ref),
            "decoded": flat(dec_ref),
            "lat_shape": list(lat_ref.shape),
            "dec_shape": list(dec_ref.shape),
        },
        "dit": {
            "x": flat(x),
            "ctx": flat(ctx),
            "t": 0.3,
            "shapes": [[1, 2, 2]],
            "mask": [0, 0, 0, 0],
            "s_vlm": 4,
            "out": flat(dit_out),
            "out_shape": list(dit_out.shape),
        },
        "text": {"ids": ids, "out": flat(text_out), "out_shape": list(text_out.shape)},
        "vision": {
            "patches": flat(vpatches),
            "grid": list(VISION_CFG["_grid"]),
            "merged": flat(vmerged),
            "deepstack": [flat(d) for d in vdeep],
        },
        "text_image": {
            "ids": mm_ids,
            "grid": list(VISION_CFG["_grid"]),
            "patches": flat(vpatches),
            "out": flat(mm_out),
            "out_shape": list(mm_out.shape),
        },
        "e2e": {"height": 32, "width": 32, "steps": 2, "seed": 7,
                "ctx": flat(ctx), "mask": [0, 0, 0, 0]},
    }

    with open(GOLD, "w") as f:
        json.dump(golden, f, indent=2)

    print("wrote", FIX)
    print("wrote", GOLD)

if __name__ == "__main__":
    main()
