// Coffin.cpp -- int8-nk weight format (symmetric per-output-row int8 + fp32 scale).
#pragma once

#include "coffin/tensor.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace coffin {

// Quantised linear weight: wq [N, K] int8, scale [N] fp32.
//   dequant(w)[n, k] = float(wq[n, k]) * scale[n]
//   scale[n] = clamp(max_k |w[n, k]|, 1e-8) / 127
// This is the on-disk / in-memory layout of coffin's "coffin-int8-nk-v1".
struct QWeight {
  Tensor wq;                 // int8 [N, K]
  std::vector<float> scale;  // [N]
  int64_t n = 0;
  int64_t k = 0;

  QWeight() = default;
  QWeight(Tensor wq_, std::vector<float> scale_);  // validates shapes

  // Quantise row-major dense w [n, k] (float32).
  static QWeight quantize(const float* w, int64_t n, int64_t k);
  static QWeight quantize(const Tensor& w);

  // Dequantise into out [n*k] (row-major).
  void dequantize(float* out) const;
  void dequantize(std::vector<float>& out) const;
  Tensor dequantize_tensor() const;  // F32 [N, K]
  std::vector<float> row_f32(int64_t row) const;  // [K]
  size_t nbytes() const;
};

// Fused MoE expert stack: packed [E, N, K] int8, scale [E, N] fp32.
struct QWeightMoE {
  Tensor packed;  // int8 [E, N, K]
  Tensor scale;   // F32 [E, N]
  int64_t e = 0, n = 0, k = 0;

  QWeightMoE() = default;
  QWeightMoE(Tensor packed_, Tensor scale_, int64_t k_);
  int64_t num_experts() const { return e; }
  void dequantize_expert(int64_t expert, float* out) const;  // out [N, K]
  size_t nbytes() const;
};

// True when a raw checkpoint tensor named `key` with this shape should be
// quantised to int8-nk by load_weights(): floating 2-D matrices except norms,
// biases, embeddings, lm_head, conv1d/visual tensors etc.  See PORTING.md.
bool should_quantize_tensor(const std::string& key, const std::vector<int64_t>& shape, DType dtype);

}  // namespace coffin