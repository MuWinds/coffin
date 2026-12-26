// Qwen-Image-2.1 VAE encoder/decoder (pure convolution + spatial attention).
//
// Ported from coffin/models/qwenimage/vae.py. The C++ port runs fp32 throughout
// (the reference keeps the VAE fp32 as well).
#pragma once

#include "coffin/models/qwenimage/common.hpp"

#include <memory>
#include <string>
#include <vector>

namespace coffin {
namespace qwenimage {

class Vae {
 public:
  // `vae_dir` holds config.json + *.safetensors shards.
  explicit Vae(const std::string& vae_dir, bool verbose = false);
  ~Vae();

  int z_dim() const { return z_; }
  const std::vector<float>& lat_mean() const { return mean_; }
  const std::vector<float>& lat_std() const { return std_; }

  // Encode pixels: [4,H,W] fp32 [-1,1] (alpha channel = 1) -> [z,H/16,W/16]
  // normalized latents.
  TensorF encode(const TensorF& pixels);

  // Decode latents: [z,h,w] (normalized unless `denorm=false`) -> [4,16h,16w]
  // fp32 [-1,1].
  TensorF decode(const TensorF& z, bool denorm = true);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;

  int z_ = 64;
  std::vector<float> mean_, std_;
};

}  // namespace qwenimage
}  // namespace coffin
