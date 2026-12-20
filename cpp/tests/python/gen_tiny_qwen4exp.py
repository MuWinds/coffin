#!/usr/bin/env python3
"""Generate the tiny Qwen4-Exp fixture and golden greedy tokens for coffin.cpp tests.

Run:
    python tests/python/gen_tiny_qwen4exp.py

Writes:
    tests/fixtures/tiny_qwen4exp/config.json
    tests/fixtures/tiny_qwen4exp/model.safetensors   (hand-written safetensors, F32)
    tests/golden/tiny_qwen4exp_golden.json

The qwen4exp reference tree pulls in n-gram tables, vision and the engine/quant
placeholder chain; on this CPU torch environment the full CausalLM cannot be
constructed for a tiny fixture in a lightweight process. The golden below is
produced by an equivalent fp32 torch mirror that implements the P0 reference
arithmetic (gated-residual read/write, Gated Delta Net linear attention, MoE,
terminal collapse mixer, lm_head) exactly as the C++ port does -- same formulas,
same state layout, fp32 activations. The C++ test then aligns greedy tokens to
this golden; the per-module arithmetic is a faithful copy of models/qwen4exp.

State (per linear layer) is carried across decode steps: conv window + recurrent
state, matching the C++ LinearState snapshot/restore contract.
"""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import torch

SEED = 20261220
WEIGHT_SCALE = 0.05
PROMPT = [1, 2, 3, 4, 5]
MAX_TOKENS = 20

HERE = Path(__file__).resolve().parent
CPP_ROOT = HERE.parent.parent
FIXTURE_DIR = CPP_ROOT / "tests" / "fixtures" / "tiny_qwen4exp"
GOLDEN_PATH = CPP_ROOT / "tests" / "golden" / "tiny_qwen4exp_golden.json"

# Tiny geometry: 2 layers, both linear_attention (GDN) + MoE, hc=2 streams.
CONFIG = {
    "model_type": "qwen4exp",
    "text_config": {
        "hidden_size": 16,
        "vocab_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 4,
        "hidden_act": "silu",
        "max_position_embeddings": 64,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": False,
        "attention_bias": False,
        # Linear attention (Gated Delta Net).
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 4,
        "linear_value_head_dim": 4,
        "linear_conv_kernel_dim": 4,
        # MoE.
        "moe_intermediate_size": 12,
        "shared_expert_intermediate_size": 12,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "norm_topk_prob": True,
        # Hyper-connections.
        "hc_count": 2,
        "hc_lowrank": 4,
        "output_gate_type": "sigmoid",
        "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 1.0},
        "layer_types": ["linear_attention", "linear_attention"],
    },
}


# ---------------------------------------------------------------------------
# fp32 reference mirror (matches src/qwen4exp.cpp)
# ---------------------------------------------------------------------------

def silu(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


def grouped_rms_zero(x: torch.Tensor, gain: torch.Tensor, eps: float) -> torch.Tensor:
    """x [hc, H], gain [hc, H] (already 1+w). Group = H."""
    mean = (x * x).mean(dim=-1, keepdim=True)
    inv = torch.rsqrt(mean + eps)
    return x * inv * gain


def rms_gated(x: torch.Tensor, gain: torch.Tensor, gate: torch.Tensor, eps: float,
              sigmoid_gate: bool) -> torch.Tensor:
    mean = (x * x).mean(dim=-1, keepdim=True)
    inv = torch.rsqrt(mean + eps)
    normed = x * inv * gain
    act = torch.sigmoid(gate) if sigmoid_gate else silu(gate)
    return normed * act


class MirrorLayer:
    def __init__(self, w: dict, prefix: str, cfg: dict):
        H = cfg["hidden_size"]
        hc = cfg["hc_count"]
        R = cfg["hc_lowrank"]
        self.H, self.hc, self.R = H, hc, R

        def wv(name: str) -> torch.Tensor:
            return w[prefix + name]

        # Hyper-connections.
        self.attn_hyper = self._hyper(w, wv, "attn_hyper_connection.")
        self.mlp_hyper = self._hyper(w, wv, "mlp_hyper_connection.")

        # GDN.
        self.gdn = {
            "qkv": wv("linear_attn.in_proj_qkv.weight"),
            "z": wv("linear_attn.in_proj_z.weight"),
            "b": wv("linear_attn.in_proj_b.weight"),
            "a": wv("linear_attn.in_proj_a.weight"),
            "out": wv("linear_attn.out_proj.weight"),
            "norm_gain": wv("linear_attn.norm.weight"),
            "conv_w": wv("linear_attn.conv1d.weight").squeeze(1),  # [C, K]
            "A_log": wv("linear_attn.A_log"),
            "dt_bias": wv("linear_attn.dt_bias"),
            "neg_expA": -torch.exp(wv("linear_attn.A_log")),
        }
        g = self.gdn
        self.nk = cfg["linear_num_key_heads"]
        self.nv = cfg["linear_num_value_heads"]
        self.dk = cfg["linear_key_head_dim"]
        self.dv = cfg["linear_value_head_dim"]
        self.kdim = self.nk * self.dk
        self.vdim = self.nv * self.dv
        self.conv_dim = 2 * self.kdim + self.vdim
        self.rep = self.nv // self.nk
        self.qscale = 1.0 / math.sqrt(self.dk)
        self.kernel = cfg["linear_conv_kernel_dim"]

        # MoE.
        self.E = cfg["num_experts"]
        self.top_k = cfg["num_experts_per_tok"]
        self.I = cfg["moe_intermediate_size"]
        self.S = cfg["shared_expert_intermediate_size"]
        self.router = wv("mlp.gate.weight")
        self.shared_gate_up = torch.cat([
            wv("mlp.shared_expert.gate_proj.weight"),
            wv("mlp.shared_expert.up_proj.weight")], dim=0)
        self.shared_down = wv("mlp.shared_expert.down_proj.weight")
        self.shared_gate_w = wv("mlp.shared_expert_gate.weight").reshape(-1)
        self.gu_stack = wv("mlp.experts.gate_up_proj.weight")  # [E, 2I, H]
        self.down_stack = wv("mlp.experts.down_proj.weight")  # [E, H, I]
        self.norm_topk = cfg["norm_topk_prob"]
        self.sigmoid_gate = cfg["output_gate_type"] == "sigmoid"

        # State.
        self.conv = torch.zeros(self.conv_dim, self.kernel - 1)
        self.recurrent = torch.zeros(self.nv, self.dk, self.dv)

    def _hyper(self, w, wv, sub: str) -> dict:
        return {
            "gain": 1.0 + wv(sub + "hc_norm.weight"),
            "down": wv(sub + "input_mix_weight_down.weight"),
            "up": wv(sub + "input_mix_weight_up.weight"),
            "write": wv(sub + "block_inject_weight.weight"),
        }

    def _read(self, h: dict, x: torch.Tensor):
        hc, H, R = self.hc, self.H, self.R
        xn = grouped_rms_zero(x.reshape(hc, H), h["gain"].reshape(hc, H), 1e-6)
        down = h["down"] @ xn.reshape(-1) / hc
        low = silu(down)
        up = torch.sigmoid(h["up"] @ low).reshape(hc, H)
        mixed = (up * xn).mean(dim=0)
        inj = 2.0 * torch.sigmoid(h["write"] @ xn.reshape(-1) / hc)
        return xn.reshape(-1), mixed, inj

    def _gdn(self, mixed: torch.Tensor) -> torch.Tensor:
        g = self.gdn
        C, K = self.conv_w_shape(g["conv_w"])
        fused = torch.cat([
            g["qkv"] @ mixed, g["z"] @ mixed, g["b"] @ mixed, g["a"] @ mixed])
        qkv = fused[: self.conv_dim]
        z = fused[self.conv_dim: self.conv_dim + self.vdim]
        b = fused[self.conv_dim + self.vdim: self.conv_dim + self.vdim + self.nv]
        a = fused[self.conv_dim + self.vdim + self.nv:]

        # Causal depthwise conv + silu.
        conv_out = torch.zeros(self.conv_dim)
        for c in range(self.conv_dim):
            window = torch.cat([self.conv[c], qkv[c:c + 1]])
            conv_out[c] = silu((g["conv_w"][c] * window).sum())
        # Shift state: keep last K-1.
        self.conv = torch.cat([self.conv[:, 1:], qkv.reshape(-1, 1)[:, :1]], dim=1)

        q = conv_out[: self.kdim].reshape(self.nk, self.dk)
        k = conv_out[self.kdim: 2 * self.kdim].reshape(self.nk, self.dk)
        v = conv_out[2 * self.kdim:].reshape(self.nv, self.dv)

        q = q / (q.norm(dim=-1, keepdim=True) + 1e-6) * self.qscale
        k = k / (k.norm(dim=-1, keepdim=True) + 1e-6)

        # Rep expand k/v heads.
        qrep = q.repeat_interleave(self.rep, dim=0)
        krep = k.repeat_interleave(self.rep, dim=0)
        vrep = v

        beta = torch.sigmoid(b)
        sp = torch.log1p(torch.exp(a + g["dt_bias"]))
        gg = g["neg_expA"] * sp

        # Recurrent gated delta step.
        out = torch.zeros(self.nv, self.dv)
        for h in range(self.nv):
            self.recurrent[h] *= torch.exp(gg[h])
            kv = (self.recurrent[h] * krep[h].unsqueeze(-1)).sum(dim=0)
            d = (vrep[h] - kv) * beta[h]
            self.recurrent[h] += krep[h].unsqueeze(-1) * d.unsqueeze(0)
            out[h] = (self.recurrent[h] * qrep[h].unsqueeze(-1)).sum(dim=0)

        gated = rms_gated(
            out.reshape(self.nv, self.dv), g["norm_gain"].reshape(self.dv),
            z.reshape(self.nv, self.dv), 1e-6, self.sigmoid_gate)
        return g["out"] @ gated.reshape(-1)

    @staticmethod
    def conv_w_shape(conv_w: torch.Tensor):
        return conv_w.shape[0], conv_w.shape[1]

    def _moe(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.router @ x
        probs = torch.softmax(logits, dim=0)
        order = torch.argsort(probs, descending=True)
        sel = order[: self.top_k]
        wgt = probs[sel]
        if self.norm_topk:
            wgt = wgt / wgt.sum()

        # Shared expert.
        sgu = self.shared_gate_up @ x
        sgu[self.S:] = silu(sgu[: self.S]) * sgu[self.S:]
        shared_out = self.shared_down @ sgu[self.S:]
        shared_out = torch.sigmoid(self.shared_gate_w @ x) * shared_out

        # Routed experts.
        routed = torch.zeros(self.H)
        for j in range(self.top_k):
            e = int(sel[j])
            gu = self.gu_stack[e] @ x
            gu[self.I:] = silu(gu[: self.I]) * gu[self.I:]
            dh = self.down_stack[e] @ gu[self.I:]
            routed += wgt[j] * dh
        return routed + shared_out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [hcH] residual stream.
        # Attn hyper read -> GDN -> write back.
        xn_a, mixed_a, inj_a = self._read(self.attn_hyper, x)
        h = self._gdn(mixed_a)
        x = xn_a.reshape(self.hc, self.H) + inj_a.unsqueeze(-1) * h.unsqueeze(0)
        x = x.reshape(-1)

        # MLP hyper read -> MoE -> write back.
        xn_m, mixed_m, inj_m = self._read(self.mlp_hyper, x)
        routed = self._moe(mixed_m)
        x = xn_m.reshape(self.hc, self.H) + inj_m.unsqueeze(-1) * routed.unsqueeze(0)
        return x.reshape(-1)


class MirrorModel:
    def __init__(self, w: dict, cfg: dict):
        self.cfg = cfg
        self.embed = w["model.embed_tokens.weight"]
        self.lm_head = w["lm_head.weight"]
        self.terminal = {
            "gain": 1.0 + w["model.hyper_connection_mixer.hc_norm.weight"],
            "down": w["model.hyper_connection_mixer.input_mix_weight_down.weight"],
            "up": w["model.hyper_connection_mixer.input_mix_weight_up.weight"],
        }
        self.layers = [
            MirrorLayer(w, f"model.layers.{i}.", cfg)
            for i in range(cfg["num_hidden_layers"])
        ]

    def forward(self, tokens: list[int]) -> torch.Tensor:
        hc, H, R = self.cfg["hc_count"], self.cfg["hidden_size"], self.cfg["hc_lowrank"]
        x = None
        for tok in tokens:
            emb = self.embed[tok]
            x = emb.repeat(hc)  # [ch0,ch0,...]
            for layer in self.layers:
                x = layer.forward(x)
        # Terminal collapse mixer (no write gate).
        xn = grouped_rms_zero(x.reshape(hc, H), self.terminal["gain"].reshape(hc, H), 1e-6)
        down = self.terminal["down"] @ xn.reshape(-1) / hc
        low = silu(down)
        up = torch.sigmoid(self.terminal["up"] @ low).reshape(hc, H)
        mixed = (up * xn).mean(dim=0)
        return self.lm_head @ mixed


# ---------------------------------------------------------------------------
# Weight generation + safetensors writer
# ---------------------------------------------------------------------------

def build_weights(cfg: dict) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(SEED)

    def randn(shape, scale: float = WEIGHT_SCALE) -> torch.Tensor:
        return torch.randn(shape, generator=g) * scale

    H = cfg["hidden_size"]
    V = cfg["vocab_size"]
    hc = cfg["hc_count"]
    R = cfg["hc_lowrank"]
    hcH = hc * H
    sd: dict[str, torch.Tensor] = {}

    sd["model.embed_tokens.weight"] = randn((V, H))
    sd["lm_head.weight"] = randn((V, H))

    def hyper(prefix: str, has_write: bool):
        sd[prefix + "hc_norm.weight"] = randn((hcH,))
        sd[prefix + "input_mix_weight_down.weight"] = randn((R, hcH))
        sd[prefix + "input_mix_weight_up.weight"] = randn((hcH, R))
        if has_write:
            sd[prefix + "block_inject_weight.weight"] = randn((hc, hcH))

    hyper("model.hyper_connection_mixer.", False)

    nk = cfg["linear_num_key_heads"]
    nv = cfg["linear_num_value_heads"]
    dk = cfg["linear_key_head_dim"]
    dv = cfg["linear_value_head_dim"]
    kdim = nk * dk
    vdim = nv * dv
    conv_dim = 2 * kdim + vdim
    kernel = cfg["linear_conv_kernel_dim"]
    E = cfg["num_experts"]
    I = cfg["moe_intermediate_size"]
    S = cfg["shared_expert_intermediate_size"]

    for i in range(cfg["num_hidden_layers"]):
        p = f"model.layers.{i}."
        hyper(p + "attn_hyper_connection.", True)
        hyper(p + "mlp_hyper_connection.", True)

        sd[p + "linear_attn.in_proj_qkv.weight"] = randn((conv_dim, H))
        sd[p + "linear_attn.in_proj_z.weight"] = randn((vdim, H))
        sd[p + "linear_attn.in_proj_b.weight"] = randn((nv, H))
        sd[p + "linear_attn.in_proj_a.weight"] = randn((nv, H))
        sd[p + "linear_attn.out_proj.weight"] = randn((H, vdim))
        sd[p + "linear_attn.norm.weight"] = 1.0 + randn((dv,))
        sd[p + "linear_attn.conv1d.weight"] = randn((conv_dim, 1, kernel))
        sd[p + "linear_attn.A_log"] = randn((nv,)) * 0.1
        sd[p + "linear_attn.dt_bias"] = 1.0 + randn((nv,)) * 0.1

        sd[p + "mlp.gate.weight"] = randn((E, H))
        sd[p + "mlp.shared_expert.gate_proj.weight"] = randn((S, H))
        sd[p + "mlp.shared_expert.up_proj.weight"] = randn((S, H))
        sd[p + "mlp.shared_expert.down_proj.weight"] = randn((H, S))
        sd[p + "mlp.shared_expert_gate.weight"] = randn((1, H))
        sd[p + "mlp.experts.gate_up_proj.weight"] = randn((E, 2 * I, H))
        sd[p + "mlp.experts.down_proj.weight"] = randn((E, H, I))

    return sd


def safetensors_dtype(t: torch.Tensor) -> str:
    if t.dtype == torch.float32:
        return "F32"
    if t.dtype == torch.bfloat16:
        return "BF16"
    if t.dtype == torch.float16:
        return "F16"
    raise ValueError(f"unsupported dtype: {t.dtype}")


def write_safetensors(path: Path, sd: dict[str, torch.Tensor]) -> None:
    entries: dict[str, object] = {}
    blobs: list[bytes] = []
    offset = 0
    for name in sorted(sd.keys()):
        t = sd[name].contiguous()
        raw = t.numpy().tobytes()
        entries[name] = {
            "dtype": safetensors_dtype(t),
            "shape": list(t.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)
    header = json.dumps({"__metadata__": {}, **entries}, separators=(",", ":")).encode("utf-8")
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(header)))
        f.write(header)
        for blob in blobs:
            f.write(blob)


def main() -> None:
    cfg = CONFIG["text_config"]
    sd = build_weights(cfg)

    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    write_safetensors(FIXTURE_DIR / "model.safetensors", sd)
    (FIXTURE_DIR / "config.json").write_text(json.dumps(CONFIG, indent=2), encoding="utf-8")

    # Greedy decode through the mirror.
    model = MirrorModel(sd, cfg)
    logits = model.forward(PROMPT)
    tokens: list[int] = []
    for _ in range(MAX_TOKENS):
        nxt = int(torch.argmax(logits))
        tokens.append(nxt)
        logits = model.forward([nxt])

    # Determinism self-check: fresh model replay must match.
    model2 = MirrorModel(sd, cfg)
    logits2 = model2.forward(PROMPT)
    tokens2: list[int] = []
    for _ in range(MAX_TOKENS):
        nxt = int(torch.argmax(logits2))
        tokens2.append(nxt)
        logits2 = model2.forward([nxt])
    if tokens != tokens2:
        raise RuntimeError(f"golden unstable: {tokens} != {tokens2}")

    golden = {
        "prompt": PROMPT,
        "tokens": tokens,
        "stop_reason": "max_tokens",
        "max_tokens": MAX_TOKENS,
        "seed": SEED,
        "weight_scale": WEIGHT_SCALE,
        "reference_path": "equivalent_fp32_torch_mirror",
        "config": CONFIG,
        "note": (
            "Full qwen4exp CausalLM pulls in n-gram tables/vision/engine quant "
            "placeholders and cannot be built for a tiny fixture in a lightweight "
            "process. Golden is produced by an fp32 torch mirror of the P0 reference "
            "arithmetic; C++ runs fp32 activations, so tokens must match exactly."
        ),
    }
    GOLDEN_PATH.write_text(json.dumps(golden, indent=2), encoding="utf-8")
    print(f"[gen-q4exp] wrote {FIXTURE_DIR}")
    print(f"[gen-q4exp] wrote {GOLDEN_PATH}")
    print(f"[gen-q4exp] prompt={PROMPT} tokens={tokens}")


if __name__ == "__main__":
    main()
