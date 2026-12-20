// Coffin.cpp -- MOSS-Image (文生图扩散管线) independent C++17 public API.
//
// Blocks:
//   * MossImageScheduler  -- V2 nearest-grid FlowMatch Euler
//   * MossImageTextTower  -- Qwen3.5 text tower (24 gated-delta + 8 GQA)
//   * MossImageDit        -- adaLN DiT, joint attention
//   * MossImageVae        -- FLUX.2 decoder (fp32)
//   * MossImagePipeline   -- prompt -> condition -> noise -> denoise -> VAE -> RGB
//
// Zero third-party dependencies; weights are read from safetensors through the
// shared WeightStore. Sub-headers live next to this file.
#pragma once

#include "coffin/mossimage_dit.hpp"
#include "coffin/mossimage_imageio.hpp"
#include "coffin/mossimage_pipeline.hpp"
#include "coffin/mossimage_scheduler.hpp"
#include "coffin/mossimage_text.hpp"
#include "coffin/mossimage_vae.hpp"
