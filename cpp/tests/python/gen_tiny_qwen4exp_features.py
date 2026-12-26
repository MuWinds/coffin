#!/usr/bin/env python3
"""Generate the Qwen4-Exp feature fixture and goldens for coffin.cpp tests.

Run:
    python tests/python/gen_tiny_qwen4exp_features.py

Writes:
    tests/fixtures/tiny_qwen4exp_features/config.json
    tests/fixtures/tiny_qwen4exp_features/model.safetensors
    tests/golden/tiny_qwen4exp_features_golden.json   (main-tower greedy tokens)
    tests/golden/tiny_qwen4exp_mtp_golden.json        (one-step draft logits)

Unlike the P0 mirror generator, this one drives the real ``models.qwen4exp``
reference model on CPU (fp32). The fixture exercises:
  * PLE n-gram injection on a linear_attention layer,
  * QSA indexer + indexed attention on an indexed_attention layer,
  * one-layer MTP draft head.
The real 95 GiB n-gram table is replaced by a tiny dense random table carried in
the checkpoint; the C++ CPU path looks it up the same way.
"""

from __future__ import annotations

import json
import os
import struct
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
CPP_ROOT = HERE.parent.parent
REPO_ROOT = CPP_ROOT.parent
FIXTURE_DIR = CPP_ROOT / "tests" / "fixtures" / "tiny_qwen4exp_features"
MAIN_GOLDEN = CPP_ROOT / "tests" / "golden" / "tiny_qwen4exp_features_golden.json"
MTP_GOLDEN = CPP_ROOT / "tests" / "golden" / "tiny_qwen4exp_mtp_golden.json"

SEED = 20261226
TABLE_SEED = 20261227
MTP_HIDDEN_SEED = 20261228
PROMPT = [1, 2, 3, 4, 5]
MAX_TOKENS = 12
MTP_TOK = 3

# 小几何：3 层，第 1 层线性+PLE，第 2 层索引注意力，第 3 层线性；带一层 MTP。
TEXT_CONFIG = {
    "hidden_size": 16,
    "vocab_size": 32,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 4,
    "hidden_act": "silu",
    "max_position_embeddings": 64,
    "rms_norm_eps": 1e-6,
    "tie_word_embeddings": False,
    "attention_bias": False,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 4,
    "linear_value_head_dim": 4,
    "linear_conv_kernel_dim": 4,
    "moe_intermediate_size": 12,
    "shared_expert_intermediate_size": 12,
    "num_experts": 4,
    "num_experts_per_tok": 2,
    "norm_topk_prob": True,
    "hc_count": 2,
    "hc_lowrank": 4,
    "output_gate_type": "sigmoid",
    "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 1.0},
    "layer_types": ["linear_attention", "indexed_attention", "linear_attention"],
    # PLE / n-gram。
    "ple_layer_ids": [1],
    "ple_embed_dim": 8,
    "ple_conv_kernel_size": 4,
    "ngram_size": 3,
    "heads_per_ngram": 2,
    "ngram_vocab_size_base": 5,
    "make_ngram_vocab_size_divisible_by": 128,
    "seed": 1234,
    "eos_token_id": 0,
    # QSA 索引器。
    "indexer_n_heads": 2,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 4,
    "indexer_budget": 4,
    "indexer_compress_ratio": 2,
    # MTP。
    "mtp_num_hidden_layers": 1,
    "mtp_use_dedicated_embeddings": False,
    "mtp": {"num_hidden_layers": 1, "layer_types": ["indexed_attention"]},
    "mrope_section": [0, 0, 0],
}

CONFIG = {"model_type": "qwen4exp", "text_config": TEXT_CONFIG}

# 这些是纯 buffer（哈希乘子/质数表），C++ 按配置重算，不进 checkpoint。
_DROP_SUFFIXES = (
    "layer_multipliers",
    "ngram_heads_vocab_sizes",
    "ngram_heads_offsets",
)


def build_config():
    from models.qwen4exp.config import TextConfig

    return TextConfig(
        vocab_size=TEXT_CONFIG["vocab_size"],
        hidden_size=TEXT_CONFIG["hidden_size"],
        num_hidden_layers=TEXT_CONFIG["num_hidden_layers"],
        num_attention_heads=TEXT_CONFIG["num_attention_heads"],
        num_key_value_heads=TEXT_CONFIG["num_key_value_heads"],
        head_dim=TEXT_CONFIG["head_dim"],
        linear_num_key_heads=TEXT_CONFIG["linear_num_key_heads"],
        linear_num_value_heads=TEXT_CONFIG["linear_num_value_heads"],
        linear_key_head_dim=TEXT_CONFIG["linear_key_head_dim"],
        linear_value_head_dim=TEXT_CONFIG["linear_value_head_dim"],
        moe_intermediate_size=TEXT_CONFIG["moe_intermediate_size"],
        shared_expert_intermediate_size=TEXT_CONFIG["shared_expert_intermediate_size"],
        num_experts=TEXT_CONFIG["num_experts"],
        num_experts_per_tok=TEXT_CONFIG["num_experts_per_tok"],
        hc_count=TEXT_CONFIG["hc_count"],
        hc_lowrank=TEXT_CONFIG["hc_lowrank"],
        mtp_num_hidden_layers=TEXT_CONFIG["mtp_num_hidden_layers"],
        layer_types=TEXT_CONFIG["layer_types"],
        indexer_n_heads=TEXT_CONFIG["indexer_n_heads"],
        indexer_kv_heads=TEXT_CONFIG["indexer_kv_heads"],
        indexer_head_dim=TEXT_CONFIG["indexer_head_dim"],
        indexer_budget=TEXT_CONFIG["indexer_budget"],
        indexer_compress_ratio=TEXT_CONFIG["indexer_compress_ratio"],
        ple_layer_ids=TEXT_CONFIG["ple_layer_ids"],
        ple_embed_dim=TEXT_CONFIG["ple_embed_dim"],
        ngram_size=TEXT_CONFIG["ngram_size"],
        heads_per_ngram=TEXT_CONFIG["heads_per_ngram"],
        ngram_vocab_size_base=TEXT_CONFIG["ngram_vocab_size_base"],
        eos_token_id=TEXT_CONFIG["eos_token_id"],
        mrope_section=TEXT_CONFIG["mrope_section"],
    )


def dump_weights(model, table: torch.Tensor) -> dict[str, torch.Tensor]:
    sd: dict[str, torch.Tensor] = {}
    for key, t in model.state_dict().items():
        if any(key.endswith(s) for s in _DROP_SUFFIXES):
            continue
        sd[key] = t.detach().float().contiguous().clone()
    # 稠密随机 n-gram 表（流式模式下真实模型不分配）。
    sd["model.layers.0.ple.ple_embedding.ngram_embedding.weight"] = table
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
    os.environ.setdefault("COFFIN_BACKEND", "reference")
    sys.path.insert(0, str(REPO_ROOT))

    from models.qwen4exp.model import CausalLM, causal_mask

    torch.manual_seed(SEED)
    cfg = build_config()
    model = CausalLM(cfg, quantized=False, stream_ngram=True, with_mtp=True).eval()

    emb = model.model.layers[0].ple.ple_embedding
    g_table = torch.Generator().manual_seed(TABLE_SEED)
    table = (torch.randn(emb.padded_vocab_size, emb.head_dim_per_ngram,
                          generator=g_table) * 0.05)
    ple_tables = {0: table}

    # 主塔贪心解码：状态跨步线程。
    prompt_ids = torch.tensor([PROMPT], dtype=torch.long)
    logits, states = model.forward(
        input_ids=prompt_ids, attention_mask=causal_mask(1, len(PROMPT), 0),
        ple_tables=ple_tables)
    prefill_logits = logits[0, -1, :].detach().float().tolist()
    tokens: list[int] = []
    past = len(PROMPT)
    for _ in range(MAX_TOKENS):
        nxt = int(logits[0, -1].argmax())
        tokens.append(nxt)
        logits, states = model.forward(
            input_ids=torch.tensor([[nxt]]),
            attention_mask=causal_mask(1, 1, past),
            states=states, ple_tables=ple_tables)
        past += 1

    # MTP 单步黄金：独立 dummy h_prev / token，pos=0，草稿池从空起步。
    g_h = torch.Generator().manual_seed(MTP_HIDDEN_SEED)
    hcH = TEXT_CONFIG["hc_count"] * TEXT_CONFIG["hidden_size"]
    h_prev = torch.randn(hcH, generator=g_h) * 0.05
    token_embed = model.model.embed_tokens(torch.tensor([[MTP_TOK]]))
    sample, multi, _cache = model.mtp.run(
        token_embed, h_prev.unsqueeze(0).unsqueeze(0),
        model._pos_emb(1, 0), causal_mask(1, 1, 0),
        cache=None, step=0, add_embedding=True)
    draft_logits = model.lm_head(sample)[0, -1, :]

    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    MAIN_GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    write_safetensors(FIXTURE_DIR / "model.safetensors", dump_weights(model, table))
    (FIXTURE_DIR / "config.json").write_text(
        json.dumps(CONFIG, indent=2), encoding="utf-8")

    main_golden = {
        "prompt": PROMPT,
        "tokens": tokens,
        "prefill_logits": prefill_logits,
        "max_tokens": MAX_TOKENS,
        "seed": SEED,
        "reference_path": "real_models.qwen4exp_CausalLM_cpu_fp32",
        "note": "Main tower (PLE + QSA + MoE) greedy tokens against the real reference model.",
        "config": CONFIG,
    }
    MAIN_GOLDEN.write_text(json.dumps(main_golden, indent=2), encoding="utf-8")

    mtp_golden = {
        "h_prev": h_prev.float().tolist(),
        "tok": MTP_TOK,
        "pos": 0,
        "logits": draft_logits.float().tolist(),
        "multi": multi[0, -1, :].detach().float().tolist(),
        "seed": MTP_HIDDEN_SEED,
        "note": "One standalone MTP draft step at pos=0. C++ mtp_step second vector must match logits.",
    }
    MTP_GOLDEN.write_text(json.dumps(mtp_golden, indent=2), encoding="utf-8")

    print(f"[gen-q4exp-feat] wrote {FIXTURE_DIR}")
    print(f"[gen-q4exp-feat] wrote {MAIN_GOLDEN} tokens={tokens}")
    print(f"[gen-q4exp-feat] wrote {MTP_GOLDEN} draft_argmax={int(draft_logits.argmax())}")


if __name__ == "__main__":
    main()
