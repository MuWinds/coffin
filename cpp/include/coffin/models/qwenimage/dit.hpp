// Qwen-Image-2.1 single-stream DiT (joint text+image sequence, block-causal
// attention, shared modulation, 3-axis RoPE).
//
// Ported from coffin/models/qwenimage/dit.py.
#pragma once

#include "coffin/models/qwenimage/common.hpp"

#include <memory>
#include <string>
#include <tuple>
#include <vector>

namespace coffin {
namespace qwenimage {

// Static layout of the joint sequence (mirrors Python ``Plan``).
struct DitPlan {
  std::vector<int64_t> idx;      // joint row <- concat(ctx, img) row
  std::vector<int32_t> bound;   // exclusive upper key bound per row
  std::vector<int32_t> qcausal; // row: segment-internal causal flag
  std::vector<float> cos;       // [seq, 64]
  std::vector<float> sin;        // [seq, 64]
  int seq = 0;
  int prefix = 0;  // target segment start
  int n = 0;       // packed latent rows (condition + target)
  int n_tgt = 0;
  int s_vlm = 0;

  // shapes: one `(1, h_lat, w_lat)` per image, condition first, target last.
  // mask: [s_vlm] bool, image-slot positions.
  DitPlan(const std::vector<std::tuple<int, int, int>>& shapes,
          const std::vector<char>& mask, int s_vlm, float theta = 10000.0f);
};

class Dit {
 public:
  explicit Dit(const std::string& transformer_dir, bool verbose = false);
  ~Dit();

  // One sampling step.
  //   joint: [plan.n, in_channels] packed latent (condition rows first, target
  //          last; condition rows omitted for T2I).
  //   ctx:  [s_vlm, context_in_dim] text encoder output
  //   t:    timestep in [0, 1]
  //   plan: static joint-sequence layout
  // Returns [n_tgt, in_channels] fp32 velocity field.
  TensorF forward(const TensorF& joint, const TensorF& ctx, float t, const DitPlan& plan);

  int dim() const { return dim_; }
  int heads() const { return heads_; }
  int hd() const { return hd_; }
  int ch() const { return ch_; }
  int context_dim() const { return ctx_; }

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  int heads_ = 0, hd_ = 0, dim_ = 0, ch_ = 0, ctx_ = 0;
};

}  // namespace qwenimage
}  // namespace coffin
