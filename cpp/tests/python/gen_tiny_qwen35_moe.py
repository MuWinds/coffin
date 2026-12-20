#!/usr/bin/env python3
"""Generate the tiny Qwen3.5-MoE fixture and golden greedy tokens for coffin.cpp tests.

Run from anywhere:
    python tests/python/gen_tiny_qwen35_moe.py

Writes:
    tests/fixtures/tiny_qwen35_moe/config.json
    tests/fixtures/tiny_qwen35_moe/model.safetensors   (hand-written safetensors)
    tests/golden/tiny_qwen35_moe_golden.json

The reference engine runs bf16 activations while the C++ build runs fp32; the tiny
random checkpoint is picked so greedy argmax is stable across that precision gap.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

import gen_tiny_qwen35 as gen

SEED = 4321
WEIGHT_SCALE = 0.05
PROMPT = [1, 2, 3, 4, 5]
MAX_TOKENS = 30

HERE = Path(__file__).resolve().parent
CPP_ROOT = HERE.parent.parent
REPO_ROOT = CPP_ROOT.parent
FIXTURE_DIR = CPP_ROOT / "tests" / "fixtures" / "tiny_qwen35_moe"
GOLDEN_PATH = CPP_ROOT / "tests" / "golden" / "tiny_qwen35_moe_golden.json"

CONFIG = {
    "model_type": "qwen3_5",
    "text_config": {
        "hidden_size": 32,
        "vocab_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "intermediate_size": 48,
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 8,
        "linear_value_head_dim": 8,
        "linear_conv_kernel_dim": 4,
        "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.5},
        "layer_types": ["linear_attention", "full_attention"],
        "tie_word_embeddings": True,
        # MoE geometry.
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 24,
        "shared_expert_intermediate_size": 24,
    },
}


def build_weights(cfg: dict) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(SEED)

    def randn(shape, scale: float = WEIGHT_SCALE) -> torch.Tensor:
        return torch.randn(shape, generator=g) * scale

    hidden = cfg["hidden_size"]
    vocab = cfg["vocab_size"]
    n_exp = cfg["num_experts"]
    inter = cfg["moe_intermediate_size"]
    shared = cfg["shared_expert_intermediate_size"]
    sd: dict[str, torch.Tensor] = {}

    sd["model.language_model.embed_tokens.weight"] = randn((vocab, hidden)).to(torch.bfloat16)
    sd["model.language_model.norm.weight"] = randn((hidden,)).to(torch.bfloat16)

    for i, layer_type in enumerate(cfg["layer_types"]):
        p = f"model.language_model.layers.{i}."
        sd[p + "input_layernorm.weight"] = randn((hidden,)).to(torch.bfloat16)
        sd[p + "post_attention_layernorm.weight"] = randn((hidden,)).to(torch.bfloat16)

        # Router [E, H], shared expert, shared gate.
        sd[p + "mlp.gate.weight"] = randn((n_exp, hidden)).to(torch.bfloat16)
        sd[p + "mlp.shared_expert.gate_proj.weight"] = randn((shared, hidden)).to(torch.bfloat16)
        sd[p + "mlp.shared_expert.up_proj.weight"] = randn((shared, hidden)).to(torch.bfloat16)
        sd[p + "mlp.shared_expert.down_proj.weight"] = randn((hidden, shared)).to(torch.bfloat16)
        sd[p + "mlp.shared_expert_gate.weight"] = randn((1, hidden)).to(torch.bfloat16)

        for e in range(n_exp):
            ep = f"{p}mlp.experts.{e}."
            sd[ep + "gate_proj.weight"] = randn((inter, hidden)).to(torch.bfloat16)
            sd[ep + "up_proj.weight"] = randn((inter, hidden)).to(torch.bfloat16)
            sd[ep + "down_proj.weight"] = randn((hidden, inter)).to(torch.bfloat16)

        if layer_type == "linear_attention":
            nk = cfg["linear_num_key_heads"]
            nv = cfg["linear_num_value_heads"]
            dk = cfg["linear_key_head_dim"]
            dv = cfg["linear_value_head_dim"]
            kdim = nk * dk
            vdim = nv * dv
            conv_dim = 2 * kdim + vdim
            kernel = cfg["linear_conv_kernel_dim"]

            sd[p + "linear_attn.in_proj_qkv.weight"] = randn((conv_dim, hidden)).to(torch.bfloat16)
            sd[p + "linear_attn.in_proj_z.weight"] = randn((vdim, hidden)).to(torch.bfloat16)
            sd[p + "linear_attn.in_proj_b.weight"] = randn((nv, hidden)).to(torch.bfloat16)
            sd[p + "linear_attn.in_proj_a.weight"] = randn((nv, hidden)).to(torch.bfloat16)
            sd[p + "linear_attn.out_proj.weight"] = randn((hidden, vdim)).to(torch.bfloat16)
            sd[p + "linear_attn.norm.weight"] = (1.0 + randn((dv,))).to(torch.bfloat16)
            sd[p + "linear_attn.conv1d.weight"] = randn((conv_dim, 1, kernel)).to(torch.bfloat16)
            sd[p + "linear_attn.A_log"] = randn((nv,))
            sd[p + "linear_attn.dt_bias"] = randn((nv,))
        else:
            nh = cfg["num_attention_heads"]
            nkv = cfg["num_key_value_heads"]
            hd = cfg["head_dim"]
            sd[p + "self_attn.q_proj.weight"] = randn((nh * 2 * hd, hidden)).to(torch.bfloat16)
            sd[p + "self_attn.k_proj.weight"] = randn((nkv * hd, hidden)).to(torch.bfloat16)
            sd[p + "self_attn.v_proj.weight"] = randn((nkv * hd, hidden)).to(torch.bfloat16)
            sd[p + "self_attn.o_proj.weight"] = randn((hidden, nh * hd)).to(torch.bfloat16)
            sd[p + "self_attn.q_norm.weight"] = randn((hd,)).to(torch.bfloat16)
            sd[p + "self_attn.k_norm.weight"] = randn((hd,)).to(torch.bfloat16)

    return sd


def run_reference(sd: dict[str, torch.Tensor]) -> tuple[list[int], str, str]:
    from engine.config import EngineConfig
    from engine.llm_engine import LLMEngine
    from engine.sequence import SamplingParams
    from models.qwen35.model import Qwen35

    cfg = EngineConfig(
        model_dir=str(FIXTURE_DIR),
        max_seq=64,
        bench=False,
        quant=False,
        prefix_cache=True,
        block_size=8,
        num_blocks=16,
        snapshots=4,
        snapshot_interval=16,
        chunk=8,
        prefill_quantum=8,
        max_num_seqs=1,
        graph=False,
        vision=False,
    )
    model = Qwen35(FIXTURE_DIR, max_seq=64, bench=False, weights=sd,
                   paged=True, quant=False)

    try:
        engine = LLMEngine(cfg, model)
        engine.build()
        result = engine.generate(PROMPT, SamplingParams(max_tokens=MAX_TOKENS, temperature=0.0))
        return list(result["tokens"]), str(result["stop_reason"]), "llm_engine"
    except Exception as exc:  # noqa: BLE001 - recorded in the golden note
        print(f"[gen-moe] LLMEngine path unavailable ({exc!r}); using direct prefill/logits",
              flush=True)
        model.reset()
        logits = model.prefill(PROMPT)
        out: list[int] = []
        for _ in range(MAX_TOKENS):
            nxt = int(logits.argmax())
            out.append(nxt)
            logits = model.logits(nxt)
        return out, "max_tokens", "direct"


def main() -> None:
    os.environ.setdefault("COFFIN_BACKEND", "reference")
    sys.path.insert(0, str(REPO_ROOT))

    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)

    text_cfg = CONFIG["text_config"]
    sd = build_weights(text_cfg)

    gen.write_safetensors(FIXTURE_DIR / "model.safetensors", sd)
    (FIXTURE_DIR / "config.json").write_text(json.dumps(CONFIG, indent=2), encoding="utf-8")

    tokens, stop_reason, path_used = run_reference(sd)

    # Determinism self-check: the reference run must be reproducible. SparseMoE drops
    # its per-expert entries after fusing them, so rebuild a fresh weight dict.
    sd2 = build_weights(text_cfg)
    tokens2, _, _ = run_reference(sd2)
    if tokens != tokens2:
        raise RuntimeError(
            f"golden tokens unstable between runs: {tokens} != {tokens2}")

    golden = {
        "prompt": PROMPT,
        "tokens": tokens,
        "stop_reason": stop_reason,
        "max_tokens": MAX_TOKENS,
        "seed": SEED,
        "weight_scale": WEIGHT_SCALE,
        "reference_path": path_used,
        "config": CONFIG,
        "note": (
            "Python reference runs bf16 activations; the C++ build runs fp32. Tiny random "
            "MoE checkpoint chosen so greedy argmax is stable across that precision gap."
        ),
    }
    GOLDEN_PATH.write_text(json.dumps(golden, indent=2), encoding="utf-8")
    print(f"[gen-moe] wrote {FIXTURE_DIR}")
    print(f"[gen-moe] wrote {GOLDEN_PATH}")
    print(f"[gen-moe] prompt={PROMPT} tokens={tokens} stop={stop_reason} path={path_used}")


if __name__ == "__main__":
    main()
