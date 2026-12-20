// Coffin.cpp -- Qwen3.5-9B text tower (port of models/mossimage/text.py).
//
// 32 layers: layer_types cycles [linear, linear, linear, full] -- 24 gated
// delta-rule layers and 8 GQA full-attention layers -- plus a final RMSNorm.
//
// Notes carried over from the Python reference:
//   * checkpoint input/post-attention norms are zero-centred: stored w is applied
//     as (1 + w); the linear-attn internal norm.weight is an ordinary gain.
//   * the q_proj output interleaves q[hd] | gate[hd] per head; this port splits
//     them at load time, like the reference.
//   * the gated delta recurrence runs token by token.
#pragma once

#include "coffin/tensor.hpp"

#include <memory>
#include <string>
#include <vector>

namespace coffin {

struct MossImageTextConfig {
  int hidden_size = 0;
  int num_attention_heads = 0;
  int num_key_value_heads = 0;
  int head_dim = 0;
  int linear_num_key_heads = 0;
  int linear_num_value_heads = 0;
  int linear_key_head_dim = 0;
  int linear_value_head_dim = 0;
  int intermediate_size = 0;
  int rotary_dim = 0;
  double rope_theta = 10000.0;
  float rms_norm_eps = 1e-6f;
  std::vector<std::string> layer_types;  // "linear" | "full"
};

class MossImageTextTower {
 public:
  explicit MossImageTextTower(const std::string& model_dir);
  ~MossImageTextTower();

  const MossImageTextConfig& config() const { return cfg_; }
  int hidden_size() const { return cfg_.hidden_size; }

  // Forward a token id sequence. Returns [S, hidden] fp32 (post final norm).
  Tensor forward(const std::vector<int>& ids) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  MossImageTextConfig cfg_;
  std::string model_dir_;
};

}  // namespace coffin
