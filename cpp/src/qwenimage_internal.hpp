// Internal helpers for the Qwen-Image-2.1 C++17 port (not part of the public API).
#pragma once

#include "coffin/json.hpp"
#include "coffin/qwenimage/common.hpp"
#include "coffin/tensor.hpp"
#include "coffin/weights.hpp"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace coffin {
namespace qwenimage {

// Public tensor alias (TensorF lives in common.hpp).
using FTensor = TensorF;

// Load every safetensors shard under `dir` into a WeightStore (F32 dense).
WeightStore load_qwen_weights(const std::string& dir);

// Fetch a dense tensor by checkpoint name; throws with a readable message.
const Tensor& qwen_dense(const WeightStore& ws, const std::string& name);

// Copy a checkpoint tensor into an FTensor (F32).
FTensor to_ftensor(const Tensor& t);

// Read a config.json from a directory.
Json read_json_file(const std::string& path);

// ---------------------------------------------------------------------------
// Core kernels (all fp32, row-major).
// ---------------------------------------------------------------------------

// out = x @ W^T: x [M,K], W [N,K], out [M,N].
void gemm_nt(const float* x, const float* w, float* out, int64_t m, int64_t n, int64_t k);
// C = A @ B: A [M,K], B [K,N], C [M,N].
void gemm_nn(const float* a, const float* b, float* c, int64_t m, int64_t n, int64_t k);

// out[r,:] = rms(x[r,:]) * gain; gain nullptr -> 1.
void rmsnorm(const float* x, const float* gain, int64_t rows, int64_t width, float eps,
             float* out);
// Affine-free LayerNorm over the last axis.
void layernorm(const float* x, const float* gain, const float* bias, int64_t rows,
               int64_t width, float eps, float* out);

// 残差门控叠加（对齐 dit.py 481-482 / 492-493）：前缀段 x += base*y，目标段
// 再叠加 delta 门，净效果 x += (base+delta)*y；基础门 base 不可在目标段漏掉。
void residual_gate_add(float* x, const float* y, const float* base,
                       const float* delta, int64_t rows, int64_t dim,
                       int64_t prefix);

inline float silu_f(float x) { return x / (1.0f + std::exp(-x)); }
inline float gelu_tanh_f(float x) {
  const float k = 0.7978845608028654f;  // sqrt(2/pi)
  return 0.5f * x *
         (1.0f + std::tanh(k * (x + 0.044715f * x * x * x)));
}
inline float sigmoid_f(float x) { return 1.0f / (1.0f + std::exp(-x)); }

void silu_inplace(float* x, int64_t n);
void gelu_tanh_inplace(float* x, int64_t n);

// Row softmax in place.
void softmax_rows(float* x, int64_t rows, int64_t cols);

// 3x3 symmetric-pad convolution. x [Cin,H,W], w [Cout,Cin,3,3], b [Cout].
// out [Cout,H,W].
void conv3x3(const FTensor& x, const FTensor& w, const FTensor& b, FTensor& out);
// 1x1 convolution: x [Cin,H,W], w [Cout,Cin], b [Cout] -> out [Cout,H,W].
void conv1x1(const FTensor& x, const FTensor& w, const FTensor& b, FTensor& out);

// Deterministic normal RNG (std::mt19937 + Box-Muller).
struct NormalRng {
  explicit NormalRng(uint64_t seed) : gen_(static_cast<uint32_t>(seed)) {}
  float next();
  std::vector<float> next(int64_t n);

 private:
  std::mt19937 gen_;
};

// Read a whole file into bytes (for image decoding).
std::vector<unsigned char> read_file(const std::string& path);

}  // namespace qwenimage
}  // namespace coffin
