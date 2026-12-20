#!/usr/bin/env python3
"""Generate the tiny Qwen3.5 MTP-head fixture and one-step golden logits.

Run:
    python tests/python/gen_tiny_qwen35_mtp.py

Writes:
    tests/fixtures/tiny_qwen35_mtp/config.json
    tests/fixtures/tiny_qwen35_mtp/model.safetensors
    tests/golden/tiny_qwen35_mtp_golden.json

The C++ MTP head runs fp32; the Python reference model runs fp32 CPU for this
one-step comparison.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch

import gen_tiny_qwen35 as gen

SEED = 2468
WEIGHT_SCALE = 0.05
DUMMY_TOK = 3

HERE = Path(__file__).resolve().parent
CPP_ROOT = HERE.parent.parent
REPO_ROOT = CPP_ROOT.parent
FIXTURE_DIR = CPP_ROOT / "tests" / "fixtures" / "tiny_qwen35_mtp"
GOLDEN_PATH = CPP_ROOT / "tests" / "golden" / "tiny_qwen35_mtp_golden.json"

TEXT_CONFIG = gen.CONFIG["text_config"]


def build_mtp_weights(g: torch.Generator, hidden: int, nh: int, nkv: int, hd: int,
                     inter: int) -> dict[str, torch.Tensor]:
    def randn(shape, scale: float = WEIGHT_SCALE) -> torch.Tensor:
        return torch.randn(shape, generator=g) * scale

    sd: dict[str, torch.Tensor] = {}
    pre = "mtp."
    sd[pre + "pre_fc_norm_embedding.weight"] = (1.0 + randn(hidden)).to(torch.bfloat16)
    sd[pre + "pre_fc_norm_hidden.weight"] = (1.0 + randn(hidden)).to(torch.bfloat16)
    sd[pre + "fc.weight"] = randn((hidden, 2 * hidden)).to(torch.bfloat16)
    sd[pre + "layers.0.input_layernorm.weight"] = (1.0 + randn(hidden)).to(torch.bfloat16)
    sd[pre + "layers.0.post_attention_layernorm.weight"] = (1.0 + randn(hidden)).to(torch.bfloat16)
    sd[pre + "layers.0.self_attn.q_proj.weight"] = randn((nh * 2 * hd, hidden)).to(torch.bfloat16)
    sd[pre + "layers.0.self_attn.k_proj.weight"] = randn((nkv * hd, hidden)).to(torch.bfloat16)
    sd[pre + "layers.0.self_attn.v_proj.weight"] = randn((nkv * hd, hidden)).to(torch.bfloat16)
    sd[pre + "layers.0.self_attn.o_proj.weight"] = randn((hidden, nh * hd)).to(torch.bfloat16)
    sd[pre + "layers.0.self_attn.q_norm.weight"] = randn(hd).to(torch.bfloat16)
    sd[pre + "layers.0.self_attn.k_norm.weight"] = randn(hd).to(torch.bfloat16)
    sd[pre + "layers.0.mlp.gate_proj.weight"] = randn((inter, hidden)).to(torch.bfloat16)
    sd[pre + "layers.0.mlp.up_proj.weight"] = randn((inter, hidden)).to(torch.bfloat16)
    sd[pre + "layers.0.mlp.down_proj.weight"] = randn((hidden, inter)).to(torch.bfloat16)
    sd[pre + "norm.weight"] = (1.0 + randn(hidden)).to(torch.bfloat16)
    return sd


def main() -> None:
    os.environ.setdefault("COFFIN_BACKEND", "reference")
    sys.path.insert(0, str(REPO_ROOT))

    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)

    sd = gen.build_weights(TEXT_CONFIG)

    g = torch.Generator().manual_seed(SEED)
    hidden = TEXT_CONFIG["hidden_size"]
    nh = TEXT_CONFIG["num_attention_heads"]
    nkv = TEXT_CONFIG["num_key_value_heads"]
    hd = TEXT_CONFIG["head_dim"]
    inter = TEXT_CONFIG["intermediate_size"]
    sd.update(build_mtp_weights(g, hidden, nh, nkv, hd, inter))

    gen.write_safetensors(FIXTURE_DIR / "model.safetensors", sd)
    (FIXTURE_DIR / "config.json").write_text(
        json.dumps(gen.CONFIG, indent=2), encoding="utf-8")

    from models.qwen35.model import Qwen35

    model = Qwen35(FIXTURE_DIR, max_seq=64, bench=False, weights=sd,
                   paged=False, quant=False)
    model.reset()

    h_prev = torch.randn((hidden,), generator=g) * WEIGHT_SCALE
    tok = DUMMY_TOK
    ctx = (model.cos_tbl, model.sin_tbl, model.mask_idx)
    h, logits = model.mtp.step(h_prev, torch.tensor([tok]), ctx)

    golden = {
        "h_prev": h_prev.float().tolist(),
        "tok": tok,
        "pos": 0,
        "logits": logits.float().tolist(),
        "hidden": h.float().tolist(),
        "seed": SEED,
        "weight_scale": WEIGHT_SCALE,
        "note": "One MTP draft step from a dummy h_prev/token. C++ mtp_step must match logits.",
    }
    GOLDEN_PATH.write_text(json.dumps(golden, indent=2), encoding="utf-8")
    print(f"[gen-mtp] wrote {FIXTURE_DIR}")
    print(f"[gen-mtp] wrote {GOLDEN_PATH} logits {tuple(logits.shape)}")


if __name__ == "__main__":
    main()
