// Coffin.cpp -- high-level weights / ops helpers (dense or int8-nk).
#pragma once

#include "coffin/quant.hpp"
#include "coffin/tensor.hpp"
#include "coffin/weights.hpp"

#include <memory>
#include <string>
#include <vector>

namespace coffin {

class Backend;

// A linear projection weight [N, K] (out = x @ W^T), either dense F32 or int8-nk.
struct LinearWeight {
  bool quantized = false;
  QWeight q;
  Tensor dense;  // F32 [N, K]
  int64_t n = 0;
  int64_t k = 0;

  LinearWeight() = default;

  static LinearWeight from_dense(Tensor w);                  // F32 [N, K]
  static LinearWeight from_quant(QWeight w);
  static LinearWeight from_tensor(Tensor w, bool quantize);  // quantize -> QWeight
  // Picks the quantised or dense entry named `name` from `store`.
  static LinearWeight from_store(const WeightStore& store, const std::string& name);
  // Fuses several weights along the output (N) axis; all must share K and format.
  // Used for GEMVGroup-style fused projections (qkv / gate+up / q+k+v).
  static LinearWeight concat(const std::vector<LinearWeight>& parts);

  // out[m, N] = x[m, :] @ W^T for m rows.
  void project(const float* x, int64_t m, float* out) const;
  void project(const std::vector<float>& x, std::vector<float>& out) const;  // m = 1
  void add_project(const float* x, int64_t m, float* out) const;  // out += x @ W^T

  // Raw pointers for fused/grouped kernels.
  const float* dense_ptr() const { return dense.f32(); }
  const int8_t* q_ptr() const { return q.wq.i8(); }
  const float* scale_ptr() const { return q.scale.data(); }

  size_t nbytes() const;
  void release();  // free storage (after concat / for load-time peak reduction)
};

// RMSNorm. Qwen3.5 norms are zero-centred: weight w is applied as (1 + w).
struct RMSNorm {
  std::vector<float> gain;  // [width], already 1 + w for zero-centred norms
  int64_t width = 0;

  static RMSNorm from_zero_centered(const Tensor& w);  // gain = 1 + w
  static RMSNorm from_gain(const Tensor& w);           // gain = w
  void apply(const float* x, int64_t rows, float* out) const;  // out[r, :] = rms(x[r,:]) * gain
};

// Per-head gated RMSNorm used by linear attention (norm.weight is zero-centred too).
struct RMSNormGated {
  std::vector<float> gain;  // [width]
  int64_t width = 0;

  static RMSNormGated from_zero_centered(const Tensor& w);
  void apply(const float* x, const float* gate, int64_t rows, float* out) const;
};

// Token embedding lookup + output head projection.
struct TiedEmbedding {
  LinearWeight w;  // [vocab, hidden]
  int64_t vocab = 0;
  int64_t hidden = 0;

  static TiedEmbedding from_weight(LinearWeight w);
  static TiedEmbedding from_store(const WeightStore& store, const std::string& name);
  void lookup(int token, float* out) const;  // out [hidden]
  void project(const float* x, int64_t m, float* out) const;  // logits [m, vocab]
};

// LinearWeight::concat helper (free function mirroring the Python helper).
LinearWeight gemv_group(const std::vector<LinearWeight>& parts);

}  // namespace coffin