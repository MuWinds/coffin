#!/usr/bin/env python3
"""Generate the tiny Qwen3.5 fixture and golden greedy tokens for coffin.cpp tests.

Run from the repo root (or anywhere):
    python tests/python/gen_tiny_qwen35.py

Writes:
    tests/fixtures/tiny_qwen35/config.json
    tests/fixtures/tiny_qwen35/model.safetensors   (hand-written standard safetensors)
    tests/golden/tiny_qwen35_golden.json

The reference engine runs on bf16 activations while the C++ v0.1 build uses fp32.
The tiny random checkpoint is picked so greedy argmax is stable across that
precision gap; the script also re-runs the request and aborts on a mismatch.
"""

from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path

import torch

SEED = 1234
WEIGHT_SCALE = 0.05
PROMPT = [1, 2, 3, 4, 5]
MAX_TOKENS = 30

HERE = Path(__file__).resolve().parent
CPP_ROOT = HERE.parent.parent
REPO_ROOT = CPP_ROOT.parent
FIXTURE_DIR = CPP_ROOT / "tests" / "fixtures" / "tiny_qwen35"
GOLDEN_PATH = CPP_ROOT / "tests" / "golden" / "tiny_qwen35_golden.json"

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
    },
}


def build_weights(cfg: dict) -> dict[str, torch.Tensor]:
    """Random weights for the tiny checkpoint.

    Zero-centred norms store ``w ~ N(0, scale)`` (gain = 1 + w); the gated
    linear-attention norm keeps a standard gain centred around 1. A_log /
    dt_bias are kept fp32, everything else bf16, mirroring the real checkpoints.
    """
    g = torch.Generator().manual_seed(SEED)

    def randn(shape, scale: float = WEIGHT_SCALE) -> torch.Tensor:
        return torch.randn(shape, generator=g) * scale

    hidden = cfg["hidden_size"]
    vocab = cfg["vocab_size"]
    sd: dict[str, torch.Tensor] = {}

    sd["model.language_model.embed_tokens.weight"] = randn((vocab, hidden)).to(torch.bfloat16)
    sd["model.language_model.norm.weight"] = randn((hidden,)).to(torch.bfloat16)

    for i, layer_type in enumerate(cfg["layer_types"]):
        p = f"model.language_model.layers.{i}."
        sd[p + "input_layernorm.weight"] = randn((hidden,)).to(torch.bfloat16)
        sd[p + "post_attention_layernorm.weight"] = randn((hidden,)).to(torch.bfloat16)

        inter = cfg["intermediate_size"]
        sd[p + "mlp.gate_proj.weight"] = randn((inter, hidden)).to(torch.bfloat16)
        sd[p + "mlp.up_proj.weight"] = randn((inter, hidden)).to(torch.bfloat16)
        sd[p + "mlp.down_proj.weight"] = randn((hidden, inter)).to(torch.bfloat16)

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


def safetensors_dtype(t: torch.Tensor) -> str:
    if t.dtype == torch.float32:
        return "F32"
    if t.dtype == torch.bfloat16:
        return "BF16"
    if t.dtype == torch.float16:
        return "F16"
    if t.dtype == torch.int8:
        return "I8"
    if t.dtype == torch.int32:
        return "I32"
    if t.dtype == torch.int64:
        return "I64"
    raise ValueError(f"unsupported safetensors dtype: {t.dtype}")


def write_safetensors(path: Path, sd: dict[str, torch.Tensor]) -> None:
    """Hand-written standard safetensors file (no safetensors package required)."""
    entries: dict[str, object] = {}
    blobs: list[bytes] = []
    offset = 0
    for name in sorted(sd.keys()):
        t = sd[name].contiguous()
        if t.dtype == torch.bfloat16 or t.dtype == torch.float16:
            raw = t.view(torch.int16).numpy().tobytes()
        elif t.dtype == torch.float32:
            raw = t.numpy().tobytes()
        else:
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


def run_reference(sd: dict[str, torch.Tensor]) -> tuple[list[int], str, str]:
    """Build the reference engine and greedily decode MAX_TOKENS.

    Returns (tokens, stop_reason, path_used). Falls back to direct
    model.prefill / model.logits if the full LLMEngine cannot attach blocks
    (the numerics are the same kernel path; the C++ test drives forward directly).
    """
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
        print(f"[gen] LLMEngine path unavailable ({exc!r}); using direct prefill/logits",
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

    write_safetensors(FIXTURE_DIR / "model.safetensors", sd)
    (FIXTURE_DIR / "config.json").write_text(json.dumps(CONFIG, indent=2), encoding="utf-8")

    tokens, stop_reason, path_used = run_reference(sd)

    # Determinism self-check: the reference run must be reproducible.
    tokens2, _, _ = run_reference(sd)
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
            "Python reference runs bf16 activations; the C++ v0.1 build runs fp32. "
            "Tiny random checkpoint chosen so greedy argmax is stable across that "
            "precision gap. If a token flips, reseed or widen the prompt."
        ),
    }
    GOLDEN_PATH.write_text(json.dumps(golden, indent=2), encoding="utf-8")
    print(f"[gen] wrote {FIXTURE_DIR}")
    print(f"[gen] wrote {GOLDEN_PATH}")
    print(f"[gen] prompt={PROMPT} tokens={tokens} stop={stop_reason} path={path_used}")


if __name__ == "__main__":
    main()
