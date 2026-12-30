// Coffin.cpp -- FLUX.2 VAE decoder (fp32 CPU port of models/mossimage/vae.py).
//
// Structure (order fixed, mirrors the checkpoint):
//   post_quant_conv (1x1) -> decoder.conv_in (3x3)
//   mid: ResnetBlock -> AttentionBlock (channel-wise single head) -> ResnetBlock
//   4 up_blocks: 3 ResnetBlocks each; nearest 2x upsample + 3x3 conv when the
//   upsampler conv exists in the checkpoint
//   conv_norm_out (GroupNorm + SiLU) -> conv_out (3x3, 3 channels)
//
// Constraints: fp32 throughout; weights are read from safetensors and decoded to
// f32 by the shared WeightStore. Real checkpoints are 0.23B; the tiny fixtures
// use reduced channel counts but the same layer order.
#pragma once

#include "coffin/tensor.hpp"

#include <memory>
#include <string>
#include <vector>

namespace coffin {

class MossImageVae {
 public:
  // Load config.json + *.safetensors from the VAE directory.
  explicit MossImageVae(const std::string& model_dir);
  ~MossImageVae();

  // Undo the latent BatchNorm whitening: z * sqrt(var + eps) + mean (per channel).
  // Input/output [1, C, H, W] fp32.
  Tensor denorm(const Tensor& z) const;

  // 2x2 patch unfold: [1, 4C, H, W] -> [1, C, 2H, 2W].
  static Tensor unpatch(const Tensor& z);

  // Decode an already denormed/unpatched latent z [1, C, H, W] to an image
  // [1, 3, 4H, 4W] fp32 (approx [-1, 1], not clipped).
  Tensor decode(const Tensor& z) const;

  int groups() const { return groups_; }

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::string model_dir_;
  int groups_ = 32;
};

}  // namespace coffin
