// Coffin.cpp -- MOSS-Image adaLN DiT (port of models/mossimage/dit.py).
//
// Pipeline: image patch embed + 2 text refinement blocks -> one joint sequence
// [image | text] -> N adaLN blocks (joint self-attention + SwiGLU variant) ->
// image segment final norm / head modulation / projection back to latent.
//
// This CPU port runs fp32 activations (the reference engine uses bf16 flash
// attention); the layer order, modulation and RoPE formulas match the Python
// reference. Weight layout follows the checkpoint names in dit.py.
#pragma once

#include "coffin/tensor.hpp"

#include <memory>
#include <string>
#include <vector>

namespace coffin {

struct MossImageDitConfig {
  int dim = 0;
  int ffn_dim = 0;
  int num_heads = 0;
  int num_layers = 0;
  int text_dim = 0;
  int freq_dim = 0;
  int latent_channels = 0;
  double rope_base = 10000.0;

  int head_dim() const { return dim / num_heads; }
};

class MossImageDit {
 public:
  explicit MossImageDit(const std::string& model_dir);
  ~MossImageDit();

  const MossImageDitConfig& config() const { return cfg_; }
  int latent_channels() const { return cfg_.latent_channels; }

  // Single-branch forward.
  //   latent: [1, ch, H, W] fp32 packed latent
  //   sigma:  current continuous timestep (DiT consumes sigma, not a step index)
  //   ctx:    [S, text_dim] fp32 refined text condition
  //   skip_layers: 0-based DiT block indices to skip (MOSS CFG bypass: the
  //     uncond branch skips the block indexed by ``skip_layer``; the cond
  //     branch passes an empty set). Empty means run every block.
  // Returns velocity field v [1, ch, H, W] fp32.
  Tensor forward(const Tensor& latent, float sigma, const Tensor& ctx,
                 const std::vector<int>& skip_layers = {}) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  MossImageDitConfig cfg_;
  std::string model_dir_;
};

}  // namespace coffin
