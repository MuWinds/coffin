"""Generate tiny MOSS-Image fixtures and golden outputs for the C++ test suite.

This script is a *standalone* torch reference: it does not import the coffin
Python package. It mirrors the C++ port's formulas (same layer order, same
zero-centred norm convention, same RoPE / delta-rule / GroupNorm math) and
writes:

  tests/fixtures/mossimage_tiny/{text_encoder,transformer,vae}/config.json + *.safetensors
  tests/golden/mossimage_tiny_golden.json

Re-run with:  python gen_mossimage_golden.py
"""

import json
import os
import struct
import zlib

import numpy as np
import torch

SEED = 20240520
HERE = os.path.dirname(os.path.abspath(__file__))
CPP_ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
FIX_ROOT = os.path.join(CPP_ROOT, "tests", "fixtures", "mossimage_tiny")
GOLDEN_DIR = os.path.join(CPP_ROOT, "tests", "golden")

# Pure-torch reference backend: the authoritative spec the C++ port follows. The
# text tower reference below delegates to these ops instead of hand-rolling the
# delta-rule / RMSNorm / RoPE arithmetic, so the golden matches the reference
# backend (and the C++ port) rather than a duplicated hand formula.
import sys as _sys
_sys.path.insert(0, os.path.abspath(os.path.join(CPP_ROOT, "..")))
import backends.reference as _ref

# ---- tiny dimensions ---------------------------------------------------------
TEXT = dict(
    hidden=16, nh=2, nkv=2, hd=8, nk=2, nv=2, dk=8, dv=8, inter=32,
    partial=0.5, theta=10000.0, eps=1e-6,
    kinds=["linear_attention", "linear_attention", "full_attention", "full_attention"],
    vocab=16,
)
DIT = dict(
    dim=16, ffn=32, heads=2, layers=2, text_dim=16, freq_dim=16,
    ch=16, base=10000.0, H=2, W=2,
)
VAE = dict(groups=4, z_ch=16, mid=16, out_ch=3)

rng = torch.Generator().manual_seed(SEED)


def randn(shape, scale=0.05):
    return (torch.randn(shape, generator=rng) * scale).to(torch.float32)


def save_safetensors(path, weights):
    """weights: {name: (torch tensor, dtype)}. Dtype f32 or u8."""
    dtype_label = {"f32": "F32", "u8": "U8"}
    headers = {}
    data = bytearray()
    for name, (tensor, dtype) in weights.items():
        shape = list(tensor.shape)
        if dtype == "f32":
            raw = tensor.detach().to(torch.float32).numpy().astype("<f4").tobytes()
        elif dtype == "u8":
            raw = tensor.detach().to(torch.uint8).numpy().tobytes()
        else:
            raise ValueError(dtype)
        headers[name] = {"dtype": dtype_label[dtype], "shape": shape,
                         "data_offsets": [len(data), len(data) + len(raw)]}
        data += raw
    header_bytes = json.dumps(headers).encode("utf-8")
    out = struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(data)
    with open(path, "wb") as f:
        f.write(out)


# ---- reference ops ----------------------------------------------------------

def rms(x, gain, eps=1e-6):
    var = x.pow(2).mean(-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * gain


def situ(gate, up):
    """Native MOSS ``situ`` (moss.cu): a(g)=4*tanh(g/4)*σ(g), b(u)=25*tanh(u/25)."""
    a = 4.0 * torch.tanh(gate * 0.25) * torch.sigmoid(gate)
    b = 25.0 * torch.tanh(up * 0.04)
    return a * b


def groupnorm(x, gamma, beta, groups, eps=1e-6, silu=False):
    C, H, W = x.shape
    g = C // groups
    xr = x.reshape(groups, g, H, W)
    mean = xr.mean(dim=(1, 2, 3), keepdim=True)
    var = xr.var(dim=(1, 2, 3), keepdim=True, unbiased=False)
    y = (xr - mean) / torch.sqrt(var + eps) * gamma.reshape(groups, g, 1, 1) + \
        beta.reshape(groups, g, 1, 1)
    y = y.reshape(C, H, W)
    if silu:
        y = y * torch.sigmoid(y)
    return y


def conv2d(x, w, b, stride=1, pad=1):
    # x [C,H,W], w [cout,C,kh,kw]
    x4 = x.unsqueeze(0)
    y = torch.nn.functional.conv2d(x4, w, bias=b, stride=stride, padding=pad)
    return y.squeeze(0)


def upsample2x(x):
    return torch.nn.functional.interpolate(x.unsqueeze(0), scale_factor=2.0, mode="nearest").squeeze(0)


# ---- text tower reference ---------------------------------------------------

def text_reference(ids, weights, cfg):
    S = len(ids)
    nh, nkv, hd = cfg["nh"], cfg["nkv"], cfg["hd"]
    nk, nv, dk, dv = cfg["nk"], cfg["nv"], cfg["dk"], cfg["dv"]
    rep = nv // nk
    rot = int(hd * cfg["partial"])
    qscale = 1.0 / np.sqrt(dk)

    x = weights["embed"][torch.tensor(ids)].clone()

    # 零中心归一化权重存的是原始 w（量级 0.05），真增益为 1 + w，
    # 与 C++ RmsGain::zero_centered / models/mossimage/text.py 的 gain_of 对齐。
    def zc(t):
        return 1.0 + t

    half = rot // 2
    inv = 1.0 / torch.pow(cfg["theta"], torch.arange(half).float() / half)
    phase = torch.arange(S).float().unsqueeze(1) * inv.unsqueeze(0)
    cos_t = torch.cat([torch.cos(phase), torch.cos(phase)], dim=1)
    sin_t = torch.cat([torch.sin(phase), torch.sin(phase)], dim=1)

    for li, kind in enumerate(cfg["kinds"]):
        L = weights["layers"][li]
        n = _ref._rms_norm(x, zc(L["ln1"]), 0, cfg["eps"])

        if kind.startswith("linear"):
            qkv = _ref._linear(L["qkv"], n, torch.float32)
            z = _ref._linear(L["z"], n, torch.float32)
            b = _ref._linear(L["b"], n, torch.float32)
            a = _ref._linear(L["a"], n, torch.float32)
            act = _ref._conv1d_silu_seq(
                L["taps"], qkv, torch.zeros(L["taps"].shape[0], 3))
            q = act[:, :nk * dk].reshape(S, nk, dk)
            k = act[:, nk * dk:2 * nk * dk].reshape(S, nk, dk)
            v = act[:, 2 * nk * dk:].reshape(S, nv, dv)
            q = q.repeat_interleave(rep, dim=1)
            k = k.repeat_interleave(rep, dim=1)
            qn, kn, beta, gg = _ref._head_prep(
                q, k, b, a, -torch.exp(L["A_log"]), L["dt_bias"], qscale, rep)

            st = torch.zeros(nv, dk, dv)
            out_seq = torch.zeros(S, nv, dv)
            for t in range(S):
                _ref._delta_step(qn[t], kn[t], v[t], beta[t], gg[t], st, out_seq[t])
            y = _ref._rms_norm_gated(
                out_seq.reshape(S * nv, dv), L["gnorm"],
                z.reshape(S * nv, dv), cfg["eps"])
            h = _ref._linear(L["out_proj"], y.reshape(S, nv * dv), torch.float32)
        else:
            q = _ref._linear(L["q"], n, torch.float32).reshape(S, nh, hd)
            gate = _ref._linear(L["gate"], n, torch.float32).reshape(S, nh, hd)
            k = _ref._linear(L["k"], n, torch.float32).reshape(S, nkv, hd)
            v = _ref._linear(L["v"], n, torch.float32).reshape(S, nkv, hd)
            qn = torch.stack([_ref._rms_norm(q[:, h, :], zc(L["qnorm"]), 0, cfg["eps"])
                              for h in range(nh)], dim=1)
            kn = torch.stack([_ref._rms_norm(k[:, h, :], zc(L["knorm"]), 0, cfg["eps"])
                              for h in range(nkv)], dim=1)
            qr = torch.zeros_like(qn)
            kr = torch.zeros_like(kn)
            _ref._rope_apply(qn, kn, cos_t, sin_t, qr, kr, rot)

            repf = cfg["nh"] // cfg["nkv"]
            attn = torch.zeros(S, nh, hd)
            scale = 1.0 / np.sqrt(hd)
            for i in range(S):
                for hh in range(nh):
                    kh = hh // repf
                    scores = (qr[i, hh] @ kr[:, kh].T) * scale
                    scores[torch.arange(S) > i] = -float("inf")
                    p = torch.softmax(scores, dim=-1)
                    attn[i, hh] = p @ v[:, kh]
            og = attn.reshape(S, nh * hd) * torch.sigmoid(gate.reshape(S, nh * hd))
            h = _ref._linear(L["o"], og, torch.float32)

        x = x + h
        n2 = _ref._rms_norm(x, zc(L["ln2"]), 0, cfg["eps"])
        g = _ref._linear(L["mg"], n2, torch.float32)
        u = _ref._linear(L["mu"], n2, torch.float32)
        act = torch.zeros_like(g)
        _ref._silu_mul(g, u, act)
        x = x + _ref._linear(L["md"], act, torch.float32)

    return _ref._rms_norm(x, zc(weights["final"]), 0, cfg["eps"])


# ---- DiT reference ----------------------------------------------------------

def dit_reference(latent, sigma, ctx, weights, cfg):
    dim, ffn = cfg["dim"], cfg["ffn"]
    heads, hd = cfg["heads"], cfg["dim"] // cfg["heads"]
    ch, H, W = cfg["ch"], cfg["H"], cfg["W"]
    hw, S = H * W, ctx.shape[0]

    xv = latent.reshape(ch, hw).T @ weights["video_w"].T + weights["video_b"]
    text = ctx @ weights["tp"].T + weights["tpb"]

    # rope tables
    bands = hd // 8
    freqs = torch.pow(cfg["base"], -torch.arange(bands).float() / bands)

    def rope_coords(n):
        if n < hw:
            h, w = divmod(n, W)
            return [0.0, float(S), h - (H - 1) / 2.0, w - (W - 1) / 2.0]
        return [0.0, float(n - hw), 0.0, 0.0]

    N = hw + S
    half = hd // 2
    cos_t = torch.zeros(N, hd); sin_t = torch.zeros(N, hd)
    for n in range(N):
        coord = rope_coords(n)
        for d in range(4):
            phase = torch.tensor(coord[d]) * freqs
            s0 = d * bands
            cos_t[n, s0:s0 + bands] = torch.cos(phase)
            sin_t[n, s0:s0 + bands] = torch.sin(phase)
        cos_t[n, half:] = cos_t[n, :half]
        sin_t[n, half:] = sin_t[n, :half]

    def tblock(tb, text):
        n = rms(text, tb["norm1"])
        q = (n @ tb["q"].T).reshape(S, heads, hd) + tb["qb"].reshape(heads, hd)
        k = (n @ tb["k"].T).reshape(S, heads, hd) + tb["kb"].reshape(heads, hd)
        v = (n @ tb["v"].T).reshape(S, heads, hd) + tb["vb"].reshape(heads, hd)
        qn = torch.stack([rms(q[:, h, :], tb["q_norm"]) for h in range(heads)], 1)
        kn = torch.stack([rms(k[:, h, :], tb["k_norm"]) for h in range(heads)], 1)

        def rop(q_, k_, rows, off):
            half = hd // 2
            qr = q_.clone(); kr = k_.clone()
            for hh in range(heads):
                a = q_[:, hh, :half]; b = q_[:, hh, half:]
                qr[:, hh, :half] = a * cos_t[off:off + rows, :half] - b * sin_t[off:off + rows, :half]
                qr[:, hh, half:] = b * cos_t[off:off + rows, :half] + a * sin_t[off:off + rows, :half]
                a = k_[:, hh, :half]; b = k_[:, hh, half:]
                kr[:, hh, :half] = a * cos_t[off:off + rows, :half] - b * sin_t[off:off + rows, :half]
                kr[:, hh, half:] = b * cos_t[off:off + rows, :half] + a * sin_t[off:off + rows, :half]
            return qr, kr

        qr, kr = rop(qn, kn, S, hw)
        attn = torch.zeros(S, heads, hd)
        scale = 1.0 / np.sqrt(hd)
        for i in range(S):
            for hh in range(heads):
                scores = (qr[i, hh] @ kr[:, hh].T) * scale
                attn[i, hh] = torch.softmax(scores, -1) @ v[:, hh]
        o = attn.reshape(S, dim) @ tb["proj"].T + tb["projb"]
        text = text + o
        n2 = rms(text, tb["norm2"])
        g = n2 @ tb["ffn_gate"].T
        u = n2 @ tb["ffn_up"].T
        a = situ(g, u)
        text = text + (a @ tb["ffn_down"].T)
        return text

    for tb in weights["tblocks"]:
        text = tblock(tb, text)

    # time embedding
    half = cfg["freq_dim"] // 2
    freq = torch.pow(10000.0, -torch.arange(half).float() / half)
    emb = torch.cat([torch.cos(sigma * freq), torch.sin(sigma * freq)])
    t = torch.nn.functional.silu(emb @ weights["t0w"].T + weights["t0b"])
    t = t @ weights["t2w"].T + weights["t2b"]
    all8 = t @ weights["mod_all_w"].T + weights["mod_all_b"]
    all8 = all8.reshape(8, dim)

    x = torch.cat([xv, text], dim=0)
    s = hw + S

    for L in weights["layers"]:
        y = rms(x, L["norm1"]) * (1.0 + all8[1]) + all8[0]
        q = (y @ L["q"].T).reshape(s, heads, hd)
        k = (y @ L["k"].T).reshape(s, heads, hd)
        v = (y @ L["v"].T).reshape(s, heads, hd)
        qn = torch.stack([rms(q[:, h, :], L["q_norm"]) for h in range(heads)], 1)
        kn = torch.stack([rms(k[:, h, :], L["k_norm"]) for h in range(heads)], 1)
        half = hd // 2
        qr = qn.clone(); kr = kn.clone()
        for hh in range(heads):
            a = qn[:, hh, :half]; b = qn[:, hh, half:]
            qr[:, hh, :half] = a * cos_t[:, :half] - b * sin_t[:, :half]
            qr[:, hh, half:] = b * cos_t[:, :half] + a * sin_t[:, :half]
            a = kn[:, hh, :half]; b = kn[:, hh, half:]
            kr[:, hh, :half] = a * cos_t[:, :half] - b * sin_t[:, :half]
            kr[:, hh, half:] = b * cos_t[:, :half] + a * sin_t[:, :half]
        attn = torch.zeros(s, heads, hd)
        scale = 1.0 / np.sqrt(hd)
        for i in range(s):
            for hh in range(heads):
                scores = (qr[i, hh] @ kr[:, hh].T) * scale
                attn[i, hh] = torch.softmax(scores, -1) @ v[:, hh]
        o = attn.reshape(s, dim) @ L["o"].T
        # gate_a / gate_f are modulation MLP outputs (flat rows 2 and 5), matching
        # models/mossimage/dit.py `mod = (shift_a, scale_a, gate_a, shift_f, scale_f, gate_f)`.
        x = x + all8[2] * o
        y = rms(x, L["norm2"]) * (1.0 + all8[4]) + all8[3]
        ug = y @ L["ffn_ug"].T
        up = ug[:, :ffn]; gate = ug[:, ffn:]
        act = situ(gate, up)
        ffn_out = act @ L["ffn_down"].T
        x = x + all8[5] * ffn_out

    x_img = x[:hw]
    yh = rms(x_img, weights["fn"]) * (1.0 + all8[7]) + all8[6]
    vel = yh @ weights["fl"].T
    return vel.T.reshape(ch, H, W)


# ---- VAE reference ------------------------------------------------------------

def vae_reference(z, weights, cfg):
    # pipeline.decode denorms the latent (BN running mean/var) BEFORE unpatch,
    # matching models/mossimage/vae.py `denorm` / pipeline.py `decode`.
    mean = weights["bn_mean"]
    var = weights["bn_var"]
    scale = torch.sqrt(var + 1e-4)
    z = z * scale.reshape(1, -1, 1, 1) + mean.reshape(1, -1, 1, 1)
    # unpatch: [1, 4C, H, W] -> [1, C, 2H, 2W]
    B, C4, H, W = z.shape
    C = C4 // 4
    z = z.reshape(B, C, 2, 2, H, W).permute(0, 1, 4, 2, 5, 3).reshape(B, C, 2 * H, 2 * W)
    H, W = z.shape[2], z.shape[3]
    x = conv2d(z.squeeze(0), weights["pq"]["w"], weights["pq"]["b"], pad=0)
    x = conv2d(x, weights["in"]["w"], weights["in"]["b"], pad=1)

    def resnet(r, x):
        g1 = groupnorm(x, r["n1"]["gamma"], r["n1"]["beta"], cfg["groups"], silu=True)
        h1 = conv2d(g1, r["c1"]["w"], r["c1"]["b"], pad=1)
        g2 = groupnorm(h1, r["n2"]["gamma"], r["n2"]["beta"], cfg["groups"], silu=True)
        h2 = conv2d(g2, r["c2"]["w"], r["c2"]["b"], pad=1)
        return x + h2

    def attn(a, x):
        Cc, Hh, Ww = x.shape
        n = Hh * Ww
        xn = groupnorm(x, a["norm"]["gamma"], a["norm"]["beta"], cfg["groups"], silu=False)
        xnt = xn.reshape(Cc, n).T
        qw = a["q"]["w"].reshape(Cc, Cc)
        kw = a["k"]["w"].reshape(Cc, Cc)
        vw = a["v"]["w"].reshape(Cc, Cc)
        ow = a["o"]["w"].reshape(Cc, Cc)
        q = xnt @ qw.T + a["q"]["b"]
        k = xnt @ kw.T + a["k"]["b"]
        v = xnt @ vw.T + a["v"]["b"]
        q = q * (1.0 / np.sqrt(Cc))
        probs = torch.softmax(q.T @ k, dim=1)
        vo = v @ probs
        og = vo @ ow.T + a["o"]["b"]
        return x + og.T.reshape(Cc, Hh, Ww)

    x = resnet(weights["mid0"], x)
    x = attn(weights["attn"], x)
    x = resnet(weights["mid1"], x)

    for ub in weights["up"]:
        for r in ub["resnets"]:
            x = resnet(r, x)
        x = upsample2x(x)
        x = conv2d(x, ub["up"]["w"], ub["up"]["b"], pad=1)

    gn = groupnorm(x, weights["no"]["gamma"], weights["no"]["beta"], cfg["groups"], silu=True)
    out = conv2d(gn, weights["out"]["w"], weights["out"]["b"], pad=1)
    return out.unsqueeze(0)


# ---- fixture builders ---------------------------------------------------------

def build_text_fixture():
    layers = []
    weights = {"layers": layers}
    weights["embed"] = randn((TEXT["vocab"], TEXT["hidden"]))
    # 零中心归一化：fixture 存原始 w，装载侧（C++ zero_centered / gain_of）再加 1。
    weights["final"] = randn((TEXT["hidden"],))

    for kind in TEXT["kinds"]:
        L = {}
        L["ln1"] = randn((TEXT["hidden"],))
        L["ln2"] = randn((TEXT["hidden"],))
        L["mg"] = randn((TEXT["inter"], TEXT["hidden"]))
        L["mu"] = randn((TEXT["inter"], TEXT["hidden"]))
        L["md"] = randn((TEXT["hidden"], TEXT["inter"]))
        if kind.startswith("linear"):
            kdim = TEXT["nk"] * TEXT["dk"]
            vdim = TEXT["nv"] * TEXT["dv"]
            L["qkv"] = randn((2 * kdim + vdim, TEXT["hidden"]))
            L["z"] = randn((vdim, TEXT["hidden"]))
            L["b"] = randn((TEXT["nv"], TEXT["hidden"]))
            L["a"] = randn((TEXT["nv"], TEXT["hidden"]))
            L["taps"] = randn((2 * kdim + vdim, 4))
            L["A_log"] = randn((TEXT["nv"],))
            L["dt_bias"] = randn((TEXT["nv"],))
            L["gnorm"] = 1.0 + randn((TEXT["dv"],))
            L["out_proj"] = randn((TEXT["hidden"], vdim))
        else:
            L["q"] = randn((TEXT["nh"] * TEXT["hd"], TEXT["hidden"]))
            L["gate"] = randn((TEXT["nh"] * TEXT["hd"], TEXT["hidden"]))
            L["k"] = randn((TEXT["nkv"] * TEXT["hd"], TEXT["hidden"]))
            L["v"] = randn((TEXT["nkv"] * TEXT["hd"], TEXT["hidden"]))
            L["o"] = randn((TEXT["hidden"], TEXT["nh"] * TEXT["hd"]))
            L["qnorm"] = randn((TEXT["hd"],))
            L["knorm"] = randn((TEXT["hd"],))
        layers.append(L)

    # write safetensors
    sd = {}
    def put(name, t, dtype="f32"):
        sd[name] = (t, dtype)
    put("language_model.embed_tokens.weight", weights["embed"])
    put("language_model.norm.weight", weights["final"])
    for li, L in enumerate(layers):
        p = f"language_model.layers.{li}."
        put(p + "input_layernorm.weight", L["ln1"])
        put(p + "post_attention_layernorm.weight", L["ln2"])
        put(p + "mlp.gate_proj.weight", L["mg"])
        put(p + "mlp.up_proj.weight", L["mu"])
        put(p + "mlp.down_proj.weight", L["md"])
        if "qkv" in L:
            q = p + "linear_attn."
            put(q + "in_proj_qkv.weight", L["qkv"])
            put(q + "in_proj_z.weight", L["z"])
            put(q + "in_proj_b.weight", L["b"])
            put(q + "in_proj_a.weight", L["a"])
            put(q + "conv1d.weight", L["taps"])
            put(q + "A_log", L["A_log"])
            put(q + "dt_bias", L["dt_bias"])
            put(q + "norm.weight", L["gnorm"])
            put(q + "out_proj.weight", L["out_proj"])
        else:
            q = p + "self_attn."
            # Real checkpoint interleaves q[hd] | gate[hd] per head in q_proj.
            rows = []
            for h in range(TEXT["nh"]):
                rows.append(L["q"][h * TEXT["hd"]:(h + 1) * TEXT["hd"]])
                rows.append(L["gate"][h * TEXT["hd"]:(h + 1) * TEXT["hd"]])
            qraw = torch.cat(rows, dim=0)
            put(q + "q_proj.weight", qraw)
            put(q + "k_proj.weight", L["k"])
            put(q + "v_proj.weight", L["v"])
            put(q + "o_proj.weight", L["o"])
            put(q + "q_norm.weight", L["qnorm"])
            put(q + "k_norm.weight", L["knorm"])

    os.makedirs(os.path.join(FIX_ROOT, "text_encoder"), exist_ok=True)
    save_safetensors(os.path.join(FIX_ROOT, "text_encoder", "model.safetensors"), sd)
    cfg = {
        "text_config": {
            "hidden_size": TEXT["hidden"],
            "num_attention_heads": TEXT["nh"],
            "num_key_value_heads": TEXT["nkv"],
            "head_dim": TEXT["hd"],
            "linear_num_key_heads": TEXT["nk"],
            "linear_num_value_heads": TEXT["nv"],
            "linear_key_head_dim": TEXT["dk"],
            "linear_value_head_dim": TEXT["dv"],
            "intermediate_size": TEXT["inter"],
            "rope_parameters": {"rope_theta": TEXT["theta"], "partial_rotary_factor": TEXT["partial"]},
            "rms_norm_eps": TEXT["eps"],
            "layer_types": TEXT["kinds"],
        }
    }
    with open(os.path.join(FIX_ROOT, "text_encoder", "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    return weights


def build_dit_fixture():
    W = {}
    W["video_w"] = randn((DIT["dim"], DIT["ch"]))
    W["video_b"] = randn((DIT["dim"],))
    W["tp"] = randn((DIT["dim"], DIT["text_dim"]))
    W["tpb"] = randn((DIT["dim"],))
    W["t0w"] = randn((DIT["dim"], DIT["freq_dim"]))
    W["t0b"] = randn((DIT["dim"],))
    W["t2w"] = randn((DIT["dim"], DIT["dim"]))
    W["t2b"] = randn((DIT["dim"],))

    sw = randn((6 * DIT["dim"], DIT["dim"]))
    hw = randn((2 * DIT["dim"], DIT["dim"]))
    W["mod_all_w"] = torch.cat([sw, hw], dim=0)
    W["mod_all_b"] = torch.cat([randn((6 * DIT["dim"],)), randn((2 * DIT["dim"],))])

    tblocks = []
    for _ in range(2):
        tb = {}
        qkv = randn((3 * DIT["dim"], DIT["dim"]))
        tb["q"] = qkv[:DIT["dim"]]
        tb["k"] = qkv[DIT["dim"]:2 * DIT["dim"]]
        tb["v"] = qkv[2 * DIT["dim"]:]
        qkvb = randn((3 * DIT["dim"],))
        tb["qb"] = qkvb[:DIT["dim"]]
        tb["kb"] = qkvb[DIT["dim"]:2 * DIT["dim"]]
        tb["vb"] = qkvb[2 * DIT["dim"]:]
        tb["norm1"] = 1.0 + randn((DIT["dim"],))
        tb["norm2"] = 1.0 + randn((DIT["dim"],))
        tb["q_norm"] = 1.0 + randn((DIT["dim"] // DIT["heads"],))
        tb["k_norm"] = 1.0 + randn((DIT["dim"] // DIT["heads"],))
        tb["proj"] = randn((DIT["dim"], DIT["dim"]))
        tb["projb"] = randn((DIT["dim"],))
        tb["ffn_gate"] = randn((DIT["ffn"], DIT["dim"]))
        tb["ffn_up"] = randn((DIT["ffn"], DIT["dim"]))
        tb["ffn_down"] = randn((DIT["dim"], DIT["ffn"]))
        tblocks.append(tb)
    W["tblocks"] = tblocks

    layers = []
    for _ in range(DIT["layers"]):
        L = {}
        L["q"] = randn((DIT["dim"], DIT["dim"]))
        L["k"] = randn((DIT["dim"], DIT["dim"]))
        L["v"] = randn((DIT["dim"], DIT["dim"]))
        L["o"] = randn((DIT["dim"], DIT["dim"]))
        L["ffn_ug"] = randn((2 * DIT["ffn"], DIT["dim"]))
        L["ffn_down"] = randn((DIT["dim"], DIT["ffn"]))
        L["norm1"] = 1.0 + randn((DIT["dim"],))
        L["norm2"] = 1.0 + randn((DIT["dim"],))
        L["q_norm"] = 1.0 + randn((DIT["dim"] // DIT["heads"],))
        L["k_norm"] = 1.0 + randn((DIT["dim"] // DIT["heads"],))
        L["gate_a"] = 1.0 + randn((DIT["dim"],))
        L["gate_f"] = 1.0 + randn((DIT["dim"],))
        layers.append(L)
    W["layers"] = layers
    W["fn"] = 1.0 + randn((DIT["dim"],))
    W["fl"] = randn((DIT["ch"], DIT["dim"]))

    sd = {}
    def put(name, t):
        sd[name] = (t, "f32")
    put("video_embedder.weight", W["video_w"]); put("video_embedder.bias", W["video_b"])
    put("text_embedder.proj.weight", W["tp"]); put("text_embedder.proj.bias", W["tpb"])
    put("time_embedding.0.weight", W["t0w"]); put("time_embedding.0.bias", W["t0b"])
    put("time_embedding.2.weight", W["t2w"]); put("time_embedding.2.bias", W["t2b"])
    put("shared_block_modulation.weight", sw)
    put("shared_block_modulation.bias", W["mod_all_b"][:6 * DIT["dim"]])
    put("video_head_modulation.weight", hw)
    put("video_head_modulation.bias", W["mod_all_b"][6 * DIT["dim"]:])
    for ti, tb in enumerate(tblocks):
        p = f"text_embedder.blocks.{ti}."
        qkv = torch.cat([tb["q"], tb["k"], tb["v"]], dim=0)
        put(p + "qkv.weight", qkv)
        put(p + "qkv.bias", torch.cat([tb["qb"], tb["kb"], tb["vb"]]))
        put(p + "norm1.weight", tb["norm1"]); put(p + "norm2.weight", tb["norm2"])
        put(p + "q_norm.weight", tb["q_norm"]); put(p + "k_norm.weight", tb["k_norm"])
        put(p + "proj.weight", tb["proj"]); put(p + "proj.bias", tb["projb"])
        put(p + "ffn_gate.weight", tb["ffn_gate"]); put(p + "ffn_up.weight", tb["ffn_up"])
        put(p + "ffn_down.weight", tb["ffn_down"])
    for li, L in enumerate(layers):
        p = f"layers.{li}."
        put(p + "proj.q.weight", L["q"]); put(p + "proj.k.weight", L["k"])
        put(p + "proj.v.weight", L["v"]); put(p + "proj.o.weight", L["o"])
        put(p + "proj.ffn_up_gate.weight", L["ffn_ug"])
        put(p + "proj.ffn_down.weight", L["ffn_down"])
        put(p + "norm1.weight", L["norm1"]); put(p + "norm2.weight", L["norm2"])
        put(p + "q_norm.weight", L["q_norm"]); put(p + "k_norm.weight", L["k_norm"])
    put("final_norm_video.weight", W["fn"])
    put("final_linear_video.weight", W["fl"])

    os.makedirs(os.path.join(FIX_ROOT, "transformer"), exist_ok=True)
    save_safetensors(os.path.join(FIX_ROOT, "transformer", "model.safetensors"), sd)
    cfg = {
        "dim": DIT["dim"], "ffn_dim": DIT["ffn"], "num_heads": DIT["heads"],
        "num_layers": DIT["layers"], "text_dim": DIT["text_dim"],
        "freq_dim": DIT["freq_dim"], "latent_channels": DIT["ch"], "rope_base": DIT["base"],
    }
    with open(os.path.join(FIX_ROOT, "transformer", "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    return W


def convpair(cin, cout, k=3):
    return dict(w=randn((cout, cin, k, k)), b=randn((cout,)))


def build_vae_fixture():
    W = {}
    W["pq"] = convpair(VAE["z_ch"] // 4, VAE["z_ch"] // 4, 1)
    W["in"] = convpair(VAE["z_ch"] // 4, VAE["mid"], 3)

    def resnet(cin):
        return dict(
            n1=dict(gamma=1.0 + randn((cin,)), beta=randn((cin,))),
                    n2=dict(gamma=1.0 + randn((cin,)), beta=randn((cin,))),
                    c1=convpair(cin, cin), c2=convpair(cin, cin))

    def attn(cin):
        return dict(
            norm=dict(gamma=1.0 + randn((cin,)), beta=randn((cin,))),
            q=convpair(cin, cin, 1), k=convpair(cin, cin, 1),
            v=convpair(cin, cin, 1), o=convpair(cin, cin, 1))

    W["mid0"] = resnet(VAE["mid"]); W["mid1"] = resnet(VAE["mid"])
    W["attn"] = attn(VAE["mid"])
    up = []
    for _ in range(4):
        ub = dict(resnets=[resnet(VAE["mid"]) for _ in range(3)], up=convpair(VAE["mid"], VAE["mid"]))
        up.append(ub)
    W["up"] = up
    W["no"] = dict(gamma=1.0 + randn((VAE["mid"],)), beta=randn((VAE["mid"],)))
    W["out"] = convpair(VAE["mid"], VAE["out_ch"], 3)
    W["bn_mean"] = randn((VAE["z_ch"],))
    W["bn_var"] = torch.nn.functional.softplus(randn((VAE["z_ch"],))) + 0.5

    sd = {}
    def put(name, t):
        sd[name] = (t, "f32")
    put("post_quant_conv.weight", W["pq"]["w"]); put("post_quant_conv.bias", W["pq"]["b"])
    put("decoder.conv_in.weight", W["in"]["w"]); put("decoder.conv_in.bias", W["in"]["b"])

    def put_resnet(prefix, r):
        put(prefix + ".norm1.weight", r["n1"]["gamma"]); put(prefix + ".norm1.bias", r["n1"]["beta"])
        put(prefix + ".norm2.weight", r["n2"]["gamma"]); put(prefix + ".norm2.bias", r["n2"]["beta"])
        put(prefix + ".conv1.weight", r["c1"]["w"]); put(prefix + ".conv1.bias", r["c1"]["b"])
        put(prefix + ".conv2.weight", r["c2"]["w"]); put(prefix + ".conv2.bias", r["c2"]["b"])

    put_resnet("decoder.mid_block.resnets.0", W["mid0"])
    put_resnet("decoder.mid_block.resnets.1", W["mid1"])
    a = W["attn"]
    put("decoder.mid_block.attentions.0.group_norm.weight", a["norm"]["gamma"])
    put("decoder.mid_block.attentions.0.group_norm.bias", a["norm"]["beta"])
    for qk in ["q", "k", "v"]:
        put(f"decoder.mid_block.attentions.0.to_{qk}.weight", a[qk]["w"])
        put(f"decoder.mid_block.attentions.0.to_{qk}.bias", a[qk]["b"])
    put("decoder.mid_block.attentions.0.to_out.0.weight", a["o"]["w"])
    put("decoder.mid_block.attentions.0.to_out.0.bias", a["o"]["b"])

    for bi, ub in enumerate(up):
        for ri, r in enumerate(ub["resnets"]):
            put_resnet(f"decoder.up_blocks.{bi}.resnets.{ri}", r)
        put(f"decoder.up_blocks.{bi}.upsamplers.0.conv.weight", ub["up"]["w"])
        put(f"decoder.up_blocks.{bi}.upsamplers.0.conv.bias", ub["up"]["b"])

    put("decoder.conv_norm_out.weight", W["no"]["gamma"])
    put("decoder.conv_norm_out.bias", W["no"]["beta"])
    put("decoder.conv_out.weight", W["out"]["w"]); put("decoder.conv_out.bias", W["out"]["b"])
    put("bn.running_mean", W["bn_mean"]); put("bn.running_var", W["bn_var"])

    os.makedirs(os.path.join(FIX_ROOT, "vae"), exist_ok=True)
    save_safetensors(os.path.join(FIX_ROOT, "vae", "model.safetensors"), sd)
    cfg = {"norm_num_groups": VAE["groups"], "patch_size": [2, 2]}
    with open(os.path.join(FIX_ROOT, "vae", "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    return W


# ---- main --------------------------------------------------------------------

def build_schedule(count, total=1000, shift=5.0, training_shift=1.0):
    """Nearest-grid FlowMatch sigmas, mirroring models/mossimage/sample.py Scheduler.

    The inference sigma grid has ``count`` points (= inference steps), adsorbed to
    the training grid; the pipeline schedule is derived from ``steps`` just like the
    reference model, instead of reusing a fixed unit-test fixture.
    """
    lower = shift / (total + shift - 1)
    v = np.linspace(1.0, lower, count)
    sig = shift * v / (1 + (shift - 1) * v)
    tv = np.linspace(1.0, training_shift / (total + training_shift - 1), total)
    train = (training_shift * tv / (1 + (training_shift - 1) * tv))[::-1]
    upper = np.clip(np.searchsorted(train, sig, side="left"), 0, total - 1)
    lower_i = np.clip(upper - 1, 0, None)
    nearest = np.where(np.abs(sig - train[lower_i]) <= np.abs(train[upper] - sig),
                       lower_i, upper)
    picked = train[nearest]
    keep = np.ones(len(picked), dtype=bool)
    keep[1:] = picked[1:] != picked[:-1]
    sigmas = np.concatenate((picked[keep], np.zeros(1))).astype(np.float32)
    timesteps = (sigmas[:-1] * np.float32(total)).astype(np.float32)
    return sigmas.tolist(), timesteps.tolist()


def main():
    tw = build_text_fixture()
    dw = build_dit_fixture()
    vw = build_vae_fixture()

    golden = {}

    # scheduler golden: fixed 8-point grid for the grid/timestep unit test.
    sigmas, timesteps = build_schedule(8)
    golden["scheduler"] = {"sigmas": [float(x) for x in sigmas],
                           "timesteps": [float(x) for x in timesteps]}

    # text golden
    ids = [1, 2, 3, 4]
    text_out = text_reference(ids, tw, TEXT)
    golden["text"] = {"ids": ids, "shape": list(text_out.shape),
                      "out": [float(x) for x in text_out.reshape(-1)]}

    # dit golden
    latent = torch.randn((DIT["ch"], DIT["H"], DIT["W"]), generator=rng) * 0.3
    sigma = float(timesteps[2])
    dit_out = dit_reference(latent, sigma, text_out, dw, DIT)
    golden["dit"] = {"latent": [float(x) for x in latent.reshape(-1)],
                     "sigma": sigma, "ctx": [float(x) for x in text_out.reshape(-1)],
                     "shape": list(dit_out.shape),
                     "out": [float(x) for x in dit_out.reshape(-1)]}

    # vae golden
    z = torch.randn((1, VAE["z_ch"], DIT["H"], DIT["W"]), generator=rng) * 0.3
    vae_out = vae_reference(z, vw, VAE)
    golden["vae"] = {"z": [float(x) for x in z.reshape(-1)],
                     "shape": list(vae_out.shape),
                     "out": [float(x) for x in vae_out.reshape(-1)]}

    # pipeline golden: fixed latent through the CFG Euler loop, then VAE decode.
    # The schedule is derived from `steps` (count = steps), matching the reference
    # model's Scheduler.set_timesteps(steps) and the C++ port.
    latent0 = torch.randn((DIT["ch"], DIT["H"], DIT["W"]), generator=rng) * 0.3
    steps = 4
    guidance = 3.0
    sched_sig, sched_t = build_schedule(steps)
    lat = latent0.clone()
    for i in range(steps):
        # DiT conditions on the scaled timestep (sigma * num_train_timesteps),
        # matching the reference model and the C++ port; the Euler step size h
        # still uses the raw sigma gap.
        vc = dit_reference(lat, sched_t[i], text_out, dw, DIT)
        vu = dit_reference(lat, sched_t[i], text_out, dw, DIT)
        v = vu + guidance * (vc - vu)
        h = sched_sig[i + 1] - sched_sig[i]
        lat = lat + h * v
    img = vae_reference(lat.unsqueeze(0), vw, VAE)
    # Match models/mossimage/run.py: round to nearest, transpose to HWC before
    # flattening (the C++ export path `image_to_uint8_hwc` is HWC as well).
    img_chw = torch.clamp((img.squeeze(0) + 1.0) * 127.5, 0, 255)
    img_u8 = img_chw.permute(1, 2, 0).round().to(torch.uint8)
    golden["pipeline"] = {
        "height": 32, "width": 32, "steps": steps, "guidance": guidance,
        "latent": [float(x) for x in latent0.reshape(-1)],
        "latent_out": [float(x) for x in lat.reshape(-1)],
        "image_shape": list(img.squeeze(0).shape),  # [3,H,W] (dims only)
        "image_u8": [int(x) for x in img_u8.reshape(-1)],  # HWC flat
    }

    os.makedirs(GOLDEN_DIR, exist_ok=True)
    with open(os.path.join(GOLDEN_DIR, "mossimage_tiny_golden.json"), "w") as f:
        json.dump(golden, f)
    print("wrote", os.path.join(GOLDEN_DIR, "mossimage_tiny_golden.json"))


if __name__ == "__main__":
    main()
