// Coffin.cpp -- Qwen3.5 vision tower (ViT) standalone port.
//
// Ports models/qwen35/vision.py (CPU reference, fp32 activations). The tower is
// exposed as a standalone class: the text ForwardRequest carries tokens only, so
// image embeddings are produced here and spliced into the prompt by the caller
// (engine multi-modal scheduling is not wired in this build).
#pragma once

#include "coffin/json.hpp"
#include "coffin/weights.hpp"

#include <memory>
#include <vector>

namespace coffin {

// Normalized vision_config (mirrors models/qwen35/vision.py _VisionConfig).
struct VisionConfig {
  int depth = 2;
  int hidden_size = 0;
  int intermediate_size = 0;
  int num_heads = 0;
  int in_channels = 3;
  int patch_size = 16;
  int spatial_merge_size = 2;
  int temporal_patch_size = 2;
  int num_position_embeddings = 0;
  int out_hidden_size = 0;

  int head_dim = 0;
  int num_grid_per_side = 0;
  int merge_unit = 0;
  int patch_dim = 0;
  float layer_norm_eps = 1e-6f;
  float rope_theta = 10000.0f;

  static VisionConfig from_json(const Json& vision_config);
};

class VisionTower {
 public:
  // Build from an in-memory weight store. Weight keys keep the "model.visual."
  // prefix (or may omit it); lookup is attempted both ways.
  VisionTower(const VisionConfig& cfg, WeightStore weights);
  ~VisionTower();

  // pixel_values: [N, patch_dim] row-major, in processor patch order.
  // grid_thw: flattened [n_img, 3] rows of (t, h, w) patch counts.
  // Returns flattened [N / merge_unit, out_hidden_size] row-major image embeddings.
  std::vector<float> forward(const std::vector<float>& pixel_values,
                             const std::vector<int>& grid_thw) const;

  int out_tokens(int n_patches) const;
  int out_hidden() const { return cfg_.out_hidden_size; }
  const VisionConfig& config() const { return cfg_; }

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  VisionConfig cfg_;
};

}  // namespace coffin
