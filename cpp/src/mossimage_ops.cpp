// Internal shared operators for the MOSS-Image C++ port.
// See mossimage_internal.hpp for the contract.
#include "mossimage_internal.hpp"

#include "coffin/backend.hpp"
#include "coffin/json.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace coffin {
namespace mossimage {

namespace {
constexpr float kRmsEps = 1e-6f;
}

// ---- weight helpers --------------------------------------------------------

Conv2d load_conv(const WeightStore& ws, const std::string& prefix) {
  Conv2d c;
  if (!ws.has(prefix + ".weight"))
    throw std::runtime_error("mossimage: missing weight " + prefix + ".weight");
  c.w = ws.dense(prefix + ".weight");
  if (ws.has(prefix + ".bias")) c.b = ws.dense(prefix + ".bias");
  const auto& s = c.w.shape();
  if (s.size() == 4) {
    c.cout = s[0];
    c.cin = s[1];
    c.kh = s[2];
    c.kw = s[3];
  } else if (s.size() == 2) {
    c.cout = s[0];
    c.cin = s[1];
    c.kh = 1;
    c.kw = 1;
  } else {
    throw std::runtime_error("mossimage: conv weight must be 2-D or 4-D, got " +
                             std::to_string(s.size()) + "-D");
  }
  return c;
}

// ---- RMSNorm ---------------------------------------------------------------

RmsGain RmsGain::zero_centered(const Tensor& t) {
  RmsGain g;
  g.gain = t.to_f32_vec();
  for (auto& v : g.gain) v = 1.0f + v;
  g.width = static_cast<int64_t>(g.gain.size());
  return g;
}

RmsGain RmsGain::plain(const Tensor& t) {
  RmsGain g;
  g.gain = t.to_f32_vec();
  g.width = static_cast<int64_t>(g.gain.size());
  return g;
}

void RmsGain::apply(const float* x, int64_t rows, float* out) const {
  rms_norm(x, gain.data(), rows, width, kRmsEps, out);
}

void rms_norm(const float* x, const float* gain, int64_t rows, int64_t cols, float eps,
              float* out) {
  for (int64_t r = 0; r < rows; ++r) {
    const float* xr = x + r * cols;
    float* orow = out + r * cols;
    float s = 0.0f;
    for (int64_t c = 0; c < cols; ++c) s += xr[c] * xr[c];
    const float inv = 1.0f / std::sqrt(s / static_cast<float>(cols) + eps);
    for (int64_t c = 0; c < cols; ++c) orow[c] = xr[c] * inv * gain[c];
  }
}

// ---- GEMM ------------------------------------------------------------------

void gemm_nk(const LinearWeight& w, const float* x, int64_t m, float* out) {
  backend().linear(w, x, m, out);
}

void gemm_bias(const LinearWeight& w, const float* bias, const float* x, int64_t m,
               float* out) {
  backend().linear(w, x, m, out);
  if (bias != nullptr) {
    const int64_t n = w.n;
    for (int64_t r = 0; r < m; ++r) {
      float* orow = out + r * n;
      for (int64_t c = 0; c < n; ++c) orow[c] += bias[c];
    }
  }
}

// ---- GroupNorm -------------------------------------------------------------

void groupnorm(const float* x, const float* gamma, const float* beta, int64_t C, int64_t H,
               int64_t W, int groups, float eps, bool silu, float* out) {
  const int64_t hw = H * W;
  if (groups <= 0) groups = 1;
  const int64_t per = C / groups;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int g = 0; g < groups; ++g) {
    const int64_t c0 = g * per;
    const int64_t c1 = std::min(c0 + per, C);
    const int64_t cnt = (c1 - c0) * hw;
    double mean = 0.0;
    for (int64_t c = c0; c < c1; ++c) {
      const float* xr = x + c * hw;
      for (int64_t i = 0; i < hw; ++i) mean += xr[i];
    }
    mean /= static_cast<double>(cnt);
    double var = 0.0;
    for (int64_t c = c0; c < c1; ++c) {
      const float* xr = x + c * hw;
      for (int64_t i = 0; i < hw; ++i) {
        const double d = xr[i] - mean;
        var += d * d;
      }
    }
    var /= static_cast<double>(cnt);
    const double inv = 1.0 / std::sqrt(var + eps);
    for (int64_t c = c0; c < c1; ++c) {
      const float* xr = x + c * hw;
      float* orow = out + c * hw;
      const float gc = gamma[c];
      const float bc = beta[c];
      for (int64_t i = 0; i < hw; ++i) {
        float v = (xr[i] - mean) * inv * gc + bc;
        if (silu) v = v / (1.0f + std::exp(-v));  // SiLU = x*sigmoid(x)
        orow[i] = v;
      }
    }
  }
}

// ---- Convolution ------------------------------------------------------------

void conv2d(const Conv2d& conv, const float* x, int64_t C, int64_t H, int64_t W, float* out) {
  const int64_t hw = H * W;
  const float* b = conv.b.defined() ? conv.b.f32() : nullptr;

  if (conv.kh == 1 && conv.kw == 1) {
    // out[co, hw] = b[co] + sum_ci w[co,ci] * x[ci,hw]
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t co = 0; co < conv.cout; ++co) {
      const float* wr = conv.w.f32() + co * conv.cin;
      float* orow = out + co * hw;
      const double bias = b ? static_cast<double>(b[co]) : 0.0;
      for (int64_t i = 0; i < hw; ++i) {
        double acc = bias;
        for (int64_t ci = 0; ci < conv.cin; ++ci) acc += static_cast<double>(wr[ci]) * x[ci * hw + i];
        orow[i] = static_cast<float>(acc);
      }
    }
    return;
  }

  const int ph = conv.kh / 2;
  const int pw = conv.kw / 2;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t co = 0; co < conv.cout; ++co) {
    const float* wco = conv.w.f32() + co * conv.cin * conv.kh * conv.kw;
    float* orow = out + co * hw;
    const float bias = b ? b[co] : 0.0f;
    for (int64_t oh = 0; oh < H; ++oh) {
      for (int64_t ow = 0; ow < W; ++ow) {
        double acc = static_cast<double>(bias);
        for (int64_t ci = 0; ci < conv.cin; ++ci) {
          const float* xc = x + ci * hw;
          for (int kh = 0; kh < conv.kh; ++kh) {
            const int ih = static_cast<int>(oh) + kh - ph;
            if (ih < 0 || ih >= static_cast<int>(H)) continue;
            for (int kw = 0; kw < conv.kw; ++kw) {
              const int iw = static_cast<int>(ow) + kw - pw;
              if (iw < 0 || iw >= static_cast<int>(W)) continue;
              const int64_t wi = ((ci * conv.kh + kh) * conv.kw + kw);
              acc += wco[wi] * xc[ih * W + iw];
            }
          }
        }
        orow[oh * W + ow] = static_cast<float>(acc);
      }
    }
  }
}

// ---- BN 反白化 ---------------------------------------------------------------

void denorm_bn(const float* z, int64_t C, int64_t HW, const std::vector<float>& mean,
               const std::vector<float>& var, float* out) {
  const int64_t m = static_cast<int64_t>(mean.size());
  const int64_t v = static_cast<int64_t>(var.size());
  for (int64_t c = 0; c < C; ++c) {
    const float mm = m == 0 ? 0.0f : mean[c % m];
    const float scale = std::sqrt((v == 0 ? 1.0f : var[c % v]) + 1e-4f);
    for (int64_t i = 0; i < HW; ++i) out[c * HW + i] = z[c * HW + i] * scale + mm;
  }
}

// ---- Attention --------------------------------------------------------------

void self_attention(const float* q, const float* k, const float* v, int64_t s, int64_t heads,
                    int64_t hd, float scale, bool causal, float* out) {
  const int64_t hdim = heads * hd;
#if defined(_OPENMP)
  // One independent score buffer per head; parallelizing heads is the main
  // CPU speedup for 42-layer real-weight MOSS DiT forwards.
  #pragma omp parallel for schedule(static)
#endif
  for (int64_t h = 0; h < heads; ++h) {
    std::vector<float> scores(static_cast<size_t>(s));
    float* oh = out + h * hd;
    for (int64_t i = 0; i < s; ++i) {
      const float* qi = q + i * hdim + h * hd;
      for (int64_t j = 0; j < s; ++j) {
        if (causal && j > i) {
          scores[j] = -std::numeric_limits<float>::infinity();
          continue;
        }
        const float* kj = k + j * hdim + h * hd;
        float d = 0.0f;
        for (int64_t ddim = 0; ddim < hd; ++ddim) d += qi[ddim] * kj[ddim];
        scores[j] = d * scale;
      }
      float mx = -std::numeric_limits<float>::infinity();
      for (int64_t j = 0; j < s; ++j) mx = std::max(mx, scores[j]);
      float denom = 0.0f;
      for (int64_t j = 0; j < s; ++j) {
        scores[j] = std::exp(scores[j] - mx);
        denom += scores[j];
      }
      for (int64_t ddim = 0; ddim < hd; ++ddim) {
        float acc = 0.0f;
        for (int64_t j = 0; j < s; ++j) {
          if (std::isinf(scores[j])) continue;
          acc += scores[j] * v[j * hdim + h * hd + ddim];
        }
        oh[i * hdim + ddim] = denom > 0.0f ? acc / denom : 0.0f;
      }
    }
  }
}

// ---- RNG --------------------------------------------------------------------

Rng::Rng(uint64_t seed) {
  state_ = 0;
  inc_ = (seed << 1) | 1u;
  next_u32();
  state_ += seed;
  next_u32();
}

uint32_t Rng::next_u32() {
  state_ = state_ * 6364136223846793005ULL + inc_;
  uint32_t x = static_cast<uint32_t>(((state_ >> 18) ^ state_) >> 27);
  const uint32_t rot = static_cast<uint32_t>(state_ >> 59);
  return (x >> rot) | (x << ((~rot + 1u) & 31));
}

float Rng::next_normal() {
  // Box-Muller; uniforms in (0, 1).
  float u1 = 1.0f - static_cast<float>(next_u32()) / 4294967296.0f;
  float u2 = 1.0f - static_cast<float>(next_u32()) / 4294967296.0f;
  return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307179586f * u2);
}

// ---- misc -------------------------------------------------------------------

Json read_json_file(const std::string& path) { return Json::parse_file(path); }

std::string join_path(const std::string& a, const std::string& b) { return a + "/" + b; }

}  // namespace mossimage
}  // namespace coffin
