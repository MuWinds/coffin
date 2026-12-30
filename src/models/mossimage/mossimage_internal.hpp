// Internal shared operators / weight structures for the MOSS-Image C++ port.
//
// This header is internal to the mossimage_* sources (not part of the public
// API surface). It reuses the repo's Tensor / WeightStore / LinearWeight and
// implements the small fp32 kernels the image models need: RMSNorm, GroupNorm,
// 1x1 / 3x3 convolution, scaled dot-product attention and a PCG32 RNG.
//
// Constraints: C++17, zero third-party dependencies, no qwenimage_* reuse.
#pragma once

#include "coffin/ops.hpp"
#include "coffin/tensor.hpp"
#include "coffin/weights.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace coffin {
namespace mossimage {

// A 2-D convolution weight: w [cout, cin, kh, kw] fp32, b [cout].
struct Conv2d {
  Tensor w;
  Tensor b;
  int64_t cout = 0;
  int64_t cin = 0;
  int64_t kh = 0;
  int64_t kw = 0;
};

// Load ``<prefix>.weight`` / ``<prefix>.bias`` from the store.
Conv2d load_conv(const WeightStore& ws, const std::string& prefix);

// RMSNorm gain. For zero-centred checkpoint norms the stored value w is applied
// as (1 + w); use zero_centered() for those, plain() for ordinary gains.
struct RmsGain {
  std::vector<float> gain;
  int64_t width = 0;

  static RmsGain zero_centered(const Tensor& t);
  static RmsGain plain(const Tensor& t);
  void apply(const float* x, int64_t rows, float* out) const;
};

// out[m, n] = x[m, k] @ W^T (W is LinearWeight dense/int8).
void gemm_nk(const LinearWeight& w, const float* x, int64_t m, float* out);
// out = x @ W^T + bias[n] (bias may be null).
void gemm_bias(const LinearWeight& w, const float* bias, const float* x, int64_t m,
               float* out);

// Row-wise RMSNorm: out[r,:] = rms(x[r,:]) * gain[:].
void rms_norm(const float* x, const float* gain, int64_t rows, int64_t cols, float eps,
              float* out);

// GroupNorm over a [C, H, W] contiguous fp32 tensor; optional SiLU after affine.
void groupnorm(const float* x, const float* gamma, const float* beta, int64_t C, int64_t H,
               int64_t W, int groups, float eps, bool silu, float* out);

// 2-D convolution, stride 1, symmetric padding kh/2 x kw/2. x/out are [C,H,W].
// Supports 1x1 and 3x3 kernels.
void conv2d(const Conv2d& conv, const float* x, int64_t C, int64_t H, int64_t W, float* out);

// Undo latent BN whitening: out[c, i] = z[c, i] * sqrt(var[c % m] + eps) + mean[c % m].
// The BN parameters are per base-channel; a 4C latent broadcasts them by modulo so
// the channel index never walks past the parameter array length.
void denorm_bn(const float* z, int64_t C, int64_t HW, const std::vector<float>& mean,
               const std::vector<float>& var, float* out);

// Scaled dot-product self-attention. q/k/v are [s, heads*hd] fp32; out matches q.
// When causal is true the upper triangular mask is applied (decoder style).
void self_attention(const float* q, const float* k, const float* v, int64_t s, int64_t heads,
                    int64_t hd, float scale, bool causal, float* out);

// PCG32 (Low Quality Pass) RNG; normal samples use Box-Muller. Seeded determinism
// matches the Python reference's numpy default_rng layout closely enough for smoke
// tests; the golden fixtures always pin the initial latent explicitly.
struct Rng {
  explicit Rng(uint64_t seed);
  uint32_t next_u32();
  float next_normal();

 private:
  uint64_t state_ = 0;
  uint64_t inc_ = 1;
};

// Read and parse a JSON file; throws std::runtime_error on failure.
Json read_json_file(const std::string& path);

// Safe directory join (the repo layouts are flat forward-slash paths).
std::string join_path(const std::string& a, const std::string& b);

}  // namespace mossimage
}  // namespace coffin
