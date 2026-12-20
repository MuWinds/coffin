// @file backend_cpu.cpp
// @brief 内置单线程 CPU 参考后端，数学口径与 backends/reference 逐行对齐。
//
// Module: coffin/engine。模型层与引擎只通过 backend() 调算子，本文件是默认实现；
// 后续加速器后端继承 Backend 即可替换。
//
// Constraints:
//   * 全程 fp32 累加（reference 在 bf16 激活上计算，这里是有意的更宽精度，算子级
//     误差目标 1e-5~1e-4）。
//   * 不分配调用方缓冲区；输出由调用方持有，本文件只写 out/state/record。
//   * 不引入第三方依赖，只用 C++17 标准库。

#include "coffin/backend.hpp"
#include "coffin/ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace coffin {

namespace {

constexpr float kRmsEps = 1e-6f;
constexpr float kNormFloor = 1e-6f;

// softplus(x) = log(1 + exp(x))，大正数直接取 x 避免 exp 溢出。
inline float softplus_f32(float x) {
  if (x > 20.0f) return x;
  return std::log1p(std::exp(x));
}

// 旋转一对 (i, i+half)，与 reference _rope_apply 的 rotate_half 配对一致：
//   dst[i]     = a*c[i] - b*s[i]
//   dst[i+half] = b*c[i] + a*s[i]
inline void rotate_pair(const float* src, float* dst, const float* c, const float* s,
                        int64_t half, int64_t hd) {
  for (int64_t i = 0; i < half; ++i) {
    const float a = src[i];
    const float b = src[i + half];
    dst[i] = a * c[i] - b * s[i];
    dst[i + half] = b * c[i] + a * s[i];
  }
  for (int64_t i = half * 2; i < hd; ++i) dst[i] = src[i];
}

}  // namespace

// 全局后端访问器：未设置时返回内置 CPU 后端；set_backend(nullptr) 恢复它。
static CpuBackend g_cpu_backend;
static Backend* g_backend = nullptr;

Backend& backend() { return g_backend != nullptr ? *g_backend : g_cpu_backend; }

void set_backend(Backend* b) { g_backend = b; }

// ---- projection -----------------------------------------------------------

void CpuBackend::linear(const LinearWeight& w, const float* x, int64_t m, float* out) {
  if (w.n <= 0 || w.k <= 0) return;
  // 按输出通道分块并行：一个块的 W 子块留在 L2 内被所有 token 行复用，
  // 避免每个线程把整块 W 重读一遍；块内仍是逐行、逐输出做 k 顺序内积，
  // 累加顺序与单线程实现一致，数值结果不变。
  constexpr int64_t kBlock = 64;
  if (!w.quantized) {
    const float* wt = w.dense.f32();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t jb = 0; jb < w.n; jb += kBlock) {
      const int64_t jend = std::min(jb + kBlock, w.n);
      for (int64_t row = 0; row < m; ++row) {
        const float* xr = x + row * w.k;
        float* orow = out + row * w.n;
        for (int64_t o = jb; o < jend; ++o) {
          const float* wr = wt + o * w.k;
          if (w.k >= 16) {
            // Independent accumulators hide FMA latency on real hidden sizes;
            // small shapes retain the original order.
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            int64_t kk = 0;
            for (; kk + 3 < w.k; kk += 4) {
              a0 += xr[kk] * wr[kk];
              a1 += xr[kk + 1] * wr[kk + 1];
              a2 += xr[kk + 2] * wr[kk + 2];
              a3 += xr[kk + 3] * wr[kk + 3];
            }
            for (; kk < w.k; ++kk) a0 += xr[kk] * wr[kk];
            orow[o] = (a0 + a1) + (a2 + a3);
          } else {
            float acc = 0.0f;
            for (int64_t kk = 0; kk < w.k; ++kk) acc += xr[kk] * wr[kk];
            orow[o] = acc;
          }
        }
      }
    }
  } else {
    const int8_t* q = w.q.wq.i8();
    const float* sp = w.q.scale.data();
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int64_t jb = 0; jb < w.n; jb += kBlock) {
      const int64_t jend = std::min(jb + kBlock, w.n);
      for (int64_t row = 0; row < m; ++row) {
        const float* xr = x + row * w.k;
        float* orow = out + row * w.n;
        for (int64_t o = jb; o < jend; ++o) {
          const int8_t* qr = q + o * w.k;
          float acc = 0.0f;
          for (int64_t kk = 0; kk < w.k; ++kk) acc += xr[kk] * static_cast<float>(qr[kk]);
          orow[o] = acc * sp[o];
        }
      }
    }
  }
}

// ---- norms ----------------------------------------------------------------

void CpuBackend::rms_norm(const float* x, const float* gain, int64_t rows, int64_t cols,
                           float eps, float* out) {
  for (int64_t r = 0; r < rows; ++r) {
    const float* xr = x + r * cols;
    float* orow = out + r * cols;
    float s = 0.0f;
    for (int64_t c = 0; c < cols; ++c) s += xr[c] * xr[c];
    const float inv = 1.0f / std::sqrt(s / static_cast<float>(cols) + eps);
    for (int64_t c = 0; c < cols; ++c) orow[c] = xr[c] * inv * gain[c];
  }
}

void CpuBackend::add_rms_norm(float* x, const float* add, const float* gain, int64_t rows,
                               int64_t cols, float eps, float* out) {
  // 残差先就地累加进 x，再对和做归一化；out 不许与 x 别名（见 backend.hpp 注释）。
  for (int64_t r = 0; r < rows; ++r) {
    float* xr = x + r * cols;
    const float* ar = add + r * cols;
    for (int64_t c = 0; c < cols; ++c) xr[c] += ar[c];
  }
  rms_norm(x, gain, rows, cols, eps, out);
}

void CpuBackend::rms_norm_gated(const float* x, const float* gain, const float* gate,
                                int64_t rows, int64_t dv, float eps, float* out) {
  for (int64_t r = 0; r < rows; ++r) {
    const float* xr = x + r * dv;
    const float* gr = gate + r * dv;
    float* orow = out + r * dv;
    float s = 0.0f;
    for (int64_t c = 0; c < dv; ++c) s += xr[c] * xr[c];
    const float inv = 1.0f / std::sqrt(s / static_cast<float>(dv) + eps);
    for (int64_t c = 0; c < dv; ++c) {
      orow[c] = xr[c] * inv * gain[c] * silu_f32(gr[c]);
    }
  }
}

void CpuBackend::silu_mul(const float* gate, const float* up, int64_t n, float* out) {
  for (int64_t i = 0; i < n; ++i) out[i] = silu_f32(gate[i]) * up[i];
}

// ---- RoPE -----------------------------------------------------------------

void CpuBackend::rope_apply(const float* q, const float* k, const float* cos,
                            const float* sin, int64_t rows, int64_t nh, int64_t nkv,
                            int64_t hd, int64_t rotary_dim, float* q_out, float* k_out) {
  const int64_t half = rotary_dim / 2;
  for (int64_t r = 0; r < rows; ++r) {
    const float* c = cos + r * rotary_dim;
    const float* s = sin + r * rotary_dim;
    const float* qr = q + r * nh * hd;
    float* qor = q_out + r * nh * hd;
    for (int64_t h = 0; h < nh; ++h) rotate_pair(qr + h * hd, qor + h * hd, c, s, half, hd);
    const float* kr = k + r * nkv * hd;
    float* kor = k_out + r * nkv * hd;
    for (int64_t h = 0; h < nkv; ++h) rotate_pair(kr + h * hd, kor + h * hd, c, s, half, hd);
  }
}

void CpuBackend::mrope_apply(const float* q, const float* k, const float* cos,
                             const float* sin, int64_t rows, int64_t nh, int64_t nkv,
                             int64_t hd, int64_t rotary_dim,
                             const std::vector<int64_t>& sections, float* q_out, float* k_out) {
  const int64_t half = rotary_dim / 2;
  // sections 按轴拆分频率段：轴 d 占 [lo, hi) 个频率，配到第一半的 j 与第二半的 j+half。
  auto rotate_mrope = [&](const float* src, float* dst, const float* row_c, const float* row_s) {
    for (int64_t i = 0; i < hd; ++i) dst[i] = src[i];
    int64_t lo = 0;
    for (int64_t d = 0; d < 3; ++d) {
      const int64_t hi = lo + (d < static_cast<int64_t>(sections.size()) ? sections[d] : 0);
      const float* cd = row_c + d * rotary_dim;
      const float* sd = row_s + d * rotary_dim;
      for (int64_t j = lo; j < hi; ++j) {
        const float a = src[j];
        const float b = src[j + half];
        dst[j] = a * cd[j] - b * sd[j];
        dst[j + half] = b * cd[j] + a * sd[j];
      }
      lo = hi;
    }
  };
  for (int64_t r = 0; r < rows; ++r) {
    const float* qr = q + r * nh * hd;
    float* qor = q_out + r * nh * hd;
    const float* rc = cos + r * 3 * rotary_dim;
    const float* rs = sin + r * 3 * rotary_dim;
    for (int64_t h = 0; h < nh; ++h) rotate_mrope(qr + h * hd, qor + h * hd, rc, rs);
    const float* kr = k + r * nkv * hd;
    float* kor = k_out + r * nkv * hd;
    for (int64_t h = 0; h < nkv; ++h) rotate_mrope(kr + h * hd, kor + h * hd, rc, rs);
  }
}

// ---- KV cache quantisation ------------------------------------------------

void CpuBackend::kv_quant(const float* x, int64_t rows, int64_t cols, int8_t* out_q,
                          float* out_s) {
  for (int64_t r = 0; r < rows; ++r) {
    const float* xr = x + r * cols;
    int8_t* qr = out_q + r * cols;
    float amax = 0.0f;
    for (int64_t c = 0; c < cols; ++c) amax = std::max(amax, std::fabs(xr[c]));
    // 与 reference _kv_quant 一致：下限 1e-5，除数 127，截断到 [-127, 127]。
    const float scale = std::max(amax, 1e-5f) / 127.0f;
    out_s[r] = scale;
    for (int64_t c = 0; c < cols; ++c) {
      float v = std::nearbyintf(xr[c] / scale);
      if (v > 127.0f) v = 127.0f;
      if (v < -127.0f) v = -127.0f;
      qr[c] = static_cast<int8_t>(v);
    }
  }
}

// ---- paged attention ------------------------------------------------------

void CpuBackend::attn_paged(const float* q, const float* gate, const int8_t* kpool,
                            const int8_t* vpool, const float* kscale, const float* vscale,
                            const int64_t* slots, int64_t n, int64_t nh, int64_t nkv,
                            int64_t hd, float scale, float* out) {
  const int64_t rep = nh / nkv;
  for (int64_t h = 0; h < nh; ++h) {
    const int64_t kh = h / rep;
    const float* qh = q + h * hd;
    float* oh = out + h * hd;

    // 分数先在 fp32 上算：score_j = scale * sum_d q[h,d] * dequant(k[slot_j,kh,d])。
    std::vector<float> scores(static_cast<size_t>(n));
    float max_score = -std::numeric_limits<float>::infinity();
    for (int64_t j = 0; j < n; ++j) {
      const int64_t slot = slots[j];
      const int8_t* krow = kpool + (slot * nkv + kh) * hd;
      const float ks = kscale[slot * nkv + kh];
      float dot = 0.0f;
      for (int64_t d = 0; d < hd; ++d) dot += qh[d] * static_cast<float>(krow[d]) * ks;
      scores[static_cast<size_t>(j)] = dot * scale;
      max_score = std::max(max_score, scores[static_cast<size_t>(j)]);
    }
    float denom = 0.0f;
    for (int64_t j = 0; j < n; ++j) {
      scores[static_cast<size_t>(j)] = std::exp(scores[static_cast<size_t>(j)] - max_score);
      denom += scores[static_cast<size_t>(j)];
    }
    for (int64_t d = 0; d < hd; ++d) {
      float acc = 0.0f;
      for (int64_t j = 0; j < n; ++j) {
        const int64_t slot = slots[j];
        const int8_t* vrow = vpool + (slot * nkv + kh) * hd;
        const float vs = vscale[slot * nkv + kh];
        acc += scores[static_cast<size_t>(j)] * static_cast<float>(vrow[d]) * vs;
      }
      oh[d] = (denom > 0.0f ? acc / denom : 0.0f) * sigmoid_f32(gate[h * hd + d]);
    }
  }
}

// ---- depthwise causal conv1d + SiLU ---------------------------------------

void CpuBackend::conv1d_silu(const float* conv_w, const float* x, float* conv_state,
                             int64_t C, int64_t K, float* out) {
  for (int64_t c = 0; c < C; ++c) {
    const float* wr = conv_w + c * K;
    float* st = conv_state + c * (K - 1);
    float acc = 0.0f;
    for (int64_t j = 0; j < K - 1; ++j) acc += wr[j] * st[j];
    acc += wr[K - 1] * x[c];
    // 状态左移，把当前 token 追加到窗口末尾。
    for (int64_t j = 0; j < K - 2; ++j) st[j] = st[j + 1];
    st[K - 2] = x[c];
    out[c] = silu_f32(acc);
  }
}

void CpuBackend::conv1d_silu_seq(const float* conv_w, const float* x, int64_t T, int64_t C,
                                 int64_t K, float* conv_state, float* out) {
  // 虚拟序列 seq = 旧状态（K-1 行）拼 x（T 行），共 T+K-1 行；窗口沿 seq 展开。
  auto seq_at = [&](int64_t r, int64_t c) -> float {
    if (r < K - 1) return conv_state[c * (K - 1) + r];
    return x[(r - (K - 1)) * C + c];
  };
  for (int64_t t = 0; t < T; ++t) {
    for (int64_t c = 0; c < C; ++c) {
      const float* wr = conv_w + c * K;
      float acc = 0.0f;
      for (int64_t j = 0; j < K; ++j) acc += wr[j] * seq_at(t + j, c);
      out[t * C + c] = silu_f32(acc);
    }
  }
  // 状态更新为 seq 的最后 K-1 行（跨 chunk 延续窗口，与 reference _conv1d_silu_seq 对齐）。
  for (int64_t j = 0; j < K - 1; ++j) {
    for (int64_t c = 0; c < C; ++c) conv_state[c * (K - 1) + j] = seq_at(T + j, c);
  }
}

// ---- gated delta rule -----------------------------------------------------

void CpuBackend::delta_prologue(const float* q, const float* k, const float* v,
                                const float* b, const float* a, const float* neg_expA,
                                const float* dt_bias, float* q_out, float* k_out,
                                float* v_out, float* beta, float* g, int64_t num_v,
                                int64_t dk, int64_t dv, int64_t rep, float qscale) {
  for (int64_t h = 0; h < num_v; ++h) {
    const int64_t kh = h / rep;  // repeat_interleave：值头 h 对应键头 kh。
    const float* qh = q + kh * dk;
    const float* khp = k + kh * dk;
    float qs = 0.0f;
    float ks = 0.0f;
    for (int64_t d = 0; d < dk; ++d) {
      qs += qh[d] * qh[d];
      ks += khp[d] * khp[d];
    }
    const float qinv = 1.0f / std::sqrt(qs + kNormFloor);
    const float kinv = 1.0f / std::sqrt(ks + kNormFloor);
    float* qoh = q_out + h * dk;
    float* koh = k_out + h * dk;
    for (int64_t d = 0; d < dk; ++d) {
      qoh[d] = qh[d] * qinv * qscale;
      koh[d] = khp[d] * kinv;
    }
    float* voh = v_out + h * dv;
    for (int64_t d = 0; d < dv; ++d) voh[d] = v[h * dv + d];
    beta[h] = sigmoid_f32(b[h]);
    g[h] = neg_expA[h] * softplus_f32(a[h] + dt_bias[h]);
  }
}

void CpuBackend::delta_step(const float* q, const float* k, const float* v,
                             const float* beta, const float* g, float* state,
                             int64_t num_v, int64_t dk, int64_t dv, float* out) {
  for (int64_t h = 0; h < num_v; ++h) {
    float* sh = state + h * dk * dv;
    const float* qh = q + h * dk;
    const float* khp = k + h * dk;
    const float* vh = v + h * dv;
    const float alpha = std::exp(g[h]);
    for (int64_t i = 0; i < dk; ++i)
      for (int64_t j = 0; j < dv; ++j) sh[i * dv + j] *= alpha;

    for (int64_t j = 0; j < dv; ++j) {
      float kv = 0.0f;
      for (int64_t i = 0; i < dk; ++i) kv += sh[i * dv + j] * khp[i];
      const float d = (vh[j] - kv) * beta[h];
      for (int64_t i = 0; i < dk; ++i) sh[i * dv + j] += khp[i] * d;
    }
    float* oh = out + h * dv;
    for (int64_t j = 0; j < dv; ++j) {
      float acc = 0.0f;
      for (int64_t i = 0; i < dk; ++i) acc += sh[i * dv + j] * qh[i];
      oh[j] = acc;
    }
  }
}

void CpuBackend::delta_step_record(const float* q, const float* k, const float* v,
                                   const float* beta, const float* g, float* state,
                                   int64_t num_v, int64_t dk, int64_t dv, float* out,
                                   float* record, int64_t slot) {
  const int64_t rec_stride = dk + dv + 1;
  for (int64_t h = 0; h < num_v; ++h) {
    float* sh = state + h * dk * dv;
    const float* qh = q + h * dk;
    const float* khp = k + h * dk;
    const float* vh = v + h * dv;
    const float alpha = std::exp(g[h]);
    for (int64_t i = 0; i < dk; ++i)
      for (int64_t j = 0; j < dv; ++j) sh[i * dv + j] *= alpha;

    float* rec = record + (slot * num_v + h) * rec_stride;
    for (int64_t i = 0; i < dk; ++i) rec[i] = khp[i];

    for (int64_t j = 0; j < dv; ++j) {
      float kv = 0.0f;
      for (int64_t i = 0; i < dk; ++i) kv += sh[i * dv + j] * khp[i];
      const float d = (vh[j] - kv) * beta[h];
      rec[dk + j] = d;
      for (int64_t i = 0; i < dk; ++i) sh[i * dv + j] += khp[i] * d;
    }
    rec[dk + dv] = alpha;

    float* oh = out + h * dv;
    for (int64_t j = 0; j < dv; ++j) {
      float acc = 0.0f;
      for (int64_t i = 0; i < dk; ++i) acc += sh[i * dv + j] * qh[i];
      oh[j] = acc;
    }
  }
}

void CpuBackend::delta_commit(const float* base, const float* record, int64_t steps,
                              int64_t num_v, int64_t dk, int64_t dv, float* state) {
  const int64_t rec_stride = dk + dv + 1;
  const int64_t state_size = num_v * dk * dv;
  std::memcpy(state, base, static_cast<size_t>(state_size) * sizeof(float));
  for (int64_t t = 0; t < steps; ++t) {
    for (int64_t h = 0; h < num_v; ++h) {
      const float* rec = record + (t * num_v + h) * rec_stride;
      float* sh = state + h * dk * dv;
      const float alpha = rec[dk + dv];
      for (int64_t i = 0; i < dk; ++i)
        for (int64_t j = 0; j < dv; ++j) sh[i * dv + j] *= alpha;
      for (int64_t i = 0; i < dk; ++i) {
        const float ki = rec[i];
        for (int64_t j = 0; j < dv; ++j) sh[i * dv + j] += ki * rec[dk + j];
      }
    }
  }
}

}  // namespace coffin
