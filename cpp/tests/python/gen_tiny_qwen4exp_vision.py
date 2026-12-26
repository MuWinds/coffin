#!/usr/bin/env python3
"""Generate the tiny Qwen4-Exp vision-tower fixture and golden image embeddings.

Run:
    python tests/python/gen_tiny_qwen4exp_vision.py

Writes:
    tests/fixtures/tiny_qwen4exp_vision/config.json
    tests/fixtures/tiny_qwen4exp_vision/model.safetensors
    tests/golden/tiny_qwen4exp_vision_golden.json

The Python reference tower runs fp32 activations (CPU reference); the C++ build
is also fp32, so embedding-level agreement should be ~1e-3.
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
FIXTURE_DIR = CPP_ROOT / "tests" / "fixtures" / "tiny_qwen4exp_vision"
GOLDEN_PATH = CPP_ROOT / "tests" / "golden" / "tiny_qwen4exp_vision_golden.json"

SEED = 20261229
WEIGHT_SCALE = 0.05
GRID = [1, 4, 4]  # (t, h, w) patch counts

VISION_CONFIG = {
    "depth": 2,
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_heads": 2,
    "in_channels": 3,
    "patch_size": 4,
    "spatial_merge_size": 2,
    "temporal_patch_size": 1,
    "num_position_embeddings": 16,
    "out_hidden_size": 16,
    "rope_type": "axial",
    "rope_theta": 10000.0,
}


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


def build_weights(cfg: dict) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(SEED)
    hidden = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    heads = cfg["num_heads"]
    channels = cfg["in_channels"]
    tps = cfg["temporal_patch_size"]
    ps = cfg["patch_size"]
    patch_dim = channels * tps * ps * ps
    merge_unit = cfg["spatial_merge_size"] ** 2
    merge_dim = hidden * merge_unit
    out_hidden = cfg["out_hidden_size"]

    def randn(shape, scale: float = WEIGHT_SCALE) -> torch.Tensor:
        return torch.randn(shape, generator=g) * scale

    sd: dict[str, torch.Tensor] = {}
    pre = "model.visual."

    sd[pre + "patch_embed.proj.weight"] = randn((hidden, patch_dim))
    sd[pre + "patch_embed.proj.bias"] = torch.zeros(hidden)
    sd[pre + "pos_embed.weight"] = randn((cfg["num_position_embeddings"], hidden))

    for i in range(cfg["depth"]):
        p = f"{pre}blocks.{i}."
        sd[p + "norm1.weight"] = 1.0 + randn(hidden)
        sd[p + "norm1.bias"] = torch.zeros(hidden)
        sd[p + "norm2.weight"] = 1.0 + randn(hidden)
        sd[p + "norm2.bias"] = torch.zeros(hidden)
        sd[p + "attn.qkv.weight"] = randn((3 * hidden, hidden))
        sd[p + "attn.qkv.bias"] = torch.zeros(3 * hidden)
        sd[p + "attn.proj.weight"] = randn((hidden, hidden))
        sd[p + "attn.proj.bias"] = torch.zeros(hidden)
        sd[p + "mlp.linear_fc1.weight"] = randn((inter, hidden))
        sd[p + "mlp.linear_fc1.bias"] = torch.zeros(inter)
        sd[p + "mlp.linear_fc2.weight"] = randn((hidden, inter))
        sd[p + "mlp.linear_fc2.bias"] = torch.zeros(hidden)

    sd[pre + "merger.norm.weight"] = 1.0 + randn(hidden)
    sd[pre + "merger.norm.bias"] = torch.zeros(hidden)
    sd[pre + "merger.linear_fc1.weight"] = randn((merge_dim, merge_dim))
    sd[pre + "merger.linear_fc1.bias"] = torch.zeros(merge_dim)
    sd[pre + "merger.linear_fc2.weight"] = randn((out_hidden, merge_dim))
    sd[pre + "merger.linear_fc2.bias"] = torch.zeros(out_hidden)
    return sd


def main() -> None:
    os.environ.setdefault("COFFIN_BACKEND", "reference")
    sys.path.insert(0, str(REPO_ROOT))

    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)

    sd = build_weights(VISION_CONFIG)
    write_safetensors(FIXTURE_DIR / "model.safetensors", sd)
    (FIXTURE_DIR / "config.json").write_text(
        json.dumps({"vision_config": VISION_CONFIG}, indent=2), encoding="utf-8")

    from models.qwen4exp.config import VisionConfig
    from models.qwen4exp.vision import VisionModel

    config = VisionConfig.from_dict(VISION_CONFIG)
    tower = VisionModel(config)

    # Conv3d 权重在 fixture 里存成 2D（与 C++ GEMV 对齐），载入 nn.Module 时还原 5D。
    state = {k[len("model.visual."):]: v for k, v in sd.items()}
    hidden = VISION_CONFIG["hidden_size"]
    channels = VISION_CONFIG["in_channels"]
    tps = VISION_CONFIG["temporal_patch_size"]
    ps = VISION_CONFIG["patch_size"]
    conv2d = state["patch_embed.proj.weight"]
    state["patch_embed.proj.weight"] = conv2d.view(hidden, channels, tps, ps, ps)
    tower.load_state_dict(state)
    tower.eval()

    patch_dim = (VISION_CONFIG["in_channels"]
                 * VISION_CONFIG["temporal_patch_size"]
                 * VISION_CONFIG["patch_size"] ** 2)
    n_patches = GRID[1] * GRID[2]
    g2 = torch.Generator().manual_seed(SEED + 1)
    pixel_values = torch.randn((n_patches, patch_dim), generator=g2) * WEIGHT_SCALE

    with torch.no_grad():
        _, emb = tower(pixel_values, torch.as_tensor([GRID], dtype=torch.long))

    golden = {
        "grid_thw": GRID,
        "pixel_values": pixel_values.tolist(),
        "embeddings": emb.float().tolist(),
        "shape": list(emb.shape),
        "seed": SEED,
        "weight_scale": WEIGHT_SCALE,
        "note": "Python reference runs fp32 CPU; C++ VisionTower runs fp32. Compare embedding rows.",
    }
    GOLDEN_PATH.write_text(json.dumps(golden, indent=2), encoding="utf-8")
    print(f"[gen-vision] wrote {FIXTURE_DIR}")
    print(f"[gen-vision] wrote {GOLDEN_PATH} embeddings {tuple(emb.shape)}")


if __name__ == "__main__":
    main()
