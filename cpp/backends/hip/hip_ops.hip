// Coffin.cpp -- HIP kernels for the coffin backend.
//
// Module: coffin/backends/hip。由 hipcc（或带 HIP 语言支持的 CMake）编译；
// 数值口径与 src/backend_cpu.cpp 对齐。正确性优先：小 M/N 下每线程做归约，
// 后续再按 shape 切分块/共享内存。
//
// Constraints:
//   * 只依赖 HIP SDK 运行时，无第三方库。
//   * 启动器只接受 device 指针；host 拷贝见 src/backend_hip.cpp。
//   * 本文件在未安装 HIP SDK 的机器上不参与默认 g++ 构建。

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

#include "hip_ops.h"

namespace coffin {
namespace hipops {

namespace {

constexpr int kBlock = 256;

__device__ inline float sigmoid_d(float x) { return 1.0f / (1.0f + expf(-x)); }

__device__ inline float silu_d(float x) { return x * sigmoid_d(x); }

__device__ inline float softplus_d(float x) {
  // 与 CPU 侧一致：x > 20 时直接取 x，避免 exp 上溢。
  return x > 20.0f ? x : log1pf(expf(x));
}

__device__ inline float clamp127(float v) {
  if (v > 127.0f) v = 127.0f;
  if (v < -127.0f) v = -127.0f;
  return v;
}

// ---- projection kernels ----------------------------------------------------

__global__ void k_linear_dense(const float* W, const float* x, int64_t m, int64_t n,
                               int64_t k, float* out) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= m * n) return;
  const int64_t r = idx / n;
  const int64_t o = idx % n;
  const float* xr = x + r * k;
  const float* wr = W + o * k;
  float acc = 0.0f;
  for (int64_t kk = 0; kk < k; ++kk) acc += xr[kk] * wr[kk];
  out[idx] = acc;
}

__global__ void k_linear_i8(const int8_t* q, const float* scale, const float* x, int64_t m,
                            int64_t n, int64_t k, float* out) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= m * n) return;
  const int64_t r = idx / n;
  const int64_t o = idx % n;
  const float* xr = x + r * k;
  const int8_t* qr = q + o * k;
  float acc = 0.0f;
  for (int64_t kk = 0; kk < k; ++kk) acc += xr[kk] * static_cast<float>(qr[kk]);
  out[idx] = acc * scale[o];
}

// ---- norm kernels -----------------------------------------------------------

__global__ void k_rms_norm(const float* x, const float* gain, int64_t rows, int64_t cols,
                           float eps, float* out) {
  const int64_t r = blockIdx.x;
  if (r >= rows) return;
  const float* xr = x + r * cols;
  float* orow = out + r * cols;
  float s = 0.0f;
  for (int64_t c = 0; c < cols; ++c) s += xr[c] * xr[c];
  const float inv = 1.0f / sqrtf(s / static_cast<float>(cols) + eps);
  for (int64_t c = 0; c < cols; ++c) orow[c] = xr[c] * inv * gain[c];
}

__global__ void k_add_rms_norm(float* x, const float* add, const float* gain, int64_t rows,
                               int64_t cols, float eps, float* out) {
  const int64_t r = blockIdx.x;
  if (r >= rows) return;
  float* xr = x + r * cols;
  const float* ar = add + r * cols;
  float* orow = out + r * cols;
  float s = 0.0f;
  for (int64_t c = 0; c < cols; ++c) {
    const float v = xr[c] + ar[c];
    s += v * v;
  }
  const float inv = 1.0f / sqrtf(s / static_cast<float>(cols) + eps);
  for (int64_t c = 0; c < cols; ++c) {
    const float v = xr[c] + ar[c];
    xr[c] = v;
    orow[c] = v * inv * gain[c];
  }
}

__global__ void k_rms_norm_gated(const float* x, const float* gain, const float* gate,
                                 int64_t rows, int64_t dv, float eps, float* out) {
  const int64_t r = blockIdx.x;
  if (r >= rows) return;
  const float* xr = x + r * dv;
  const float* gr = gate + r * dv;
  float* orow = out + r * dv;
  float s = 0.0f;
  for (int64_t c = 0; c < dv; ++c) s += xr[c] * xr[c];
  const float inv = 1.0f / sqrtf(s / static_cast<float>(dv) + eps);
  for (int64_t c = 0; c < dv; ++c) {
    orow[c] = xr[c] * inv * gain[c] * silu_d(gr[c]);
  }
}

__global__ void k_silu_mul(const float* gate, const float* up, int64_t n, float* out) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  out[idx] = silu_d(gate[idx]) * up[idx];
}

// ---- RoPE kernels ------------------------------------------------------------

__global__ void k_rope(const float* src, const float* cos, const float* sin, int64_t rows,
                       int64_t heads, int64_t hd, int64_t rot, float* dst) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * heads) return;
  const int64_t r = idx / heads;
  const float* c = cos + r * rot;
  const float* s = sin + r * rot;
  const float* sr = src + idx * hd;
  float* dr = dst + idx * hd;
  const int64_t half = rot / 2;
  for (int64_t i = 0; i < half; ++i) {
    const float a = sr[i];
    const float b = sr[i + half];
    dr[i] = a * c[i] - b * s[i];
    dr[i + half] = b * c[i] + a * s[i];
  }
  for (int64_t i = half * 2; i < hd; ++i) dr[i] = sr[i];
}

__global__ void k_mrope(const float* src, const float* cos, const float* sin, int64_t rows,
                        int64_t heads, int64_t hd, int64_t rot, const int64_t* sections,
                        float* dst) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= rows * heads) return;
  const int64_t r = idx / heads;
  const float* sr = src + idx * hd;
  float* dr = dst + idx * hd;
  const int64_t half = rot / 2;
  for (int64_t i = 0; i < hd; ++i) dr[i] = sr[i];
  int64_t lo = 0;
  for (int64_t d = 0; d < 3; ++d) {
    const int64_t hi = lo + sections[d];
    const float* cd = cos + (r * 3 + d) * rot;
    const float* sd = sin + (r * 3 + d) * rot;
    for (int64_t j = lo; j < hi; ++j) {
      const float a = sr[j];
      const float b = sr[j + half];
      dr[j] = a * cd[j] - b * sd[j];
      dr[j + half] = b * cd[j] + a * sd[j];
    }
    lo = hi;
  }
}

// ---- KV quantisation -----------------------------------------------------------

__global__ void k_kv_quant(const float* x, int64_t rows, int64_t cols, int8_t* out_q,
                           float* out_s) {
  const int64_t r = blockIdx.x;
  if (r >= rows) return;
  const float* xr = x + r * cols;
  int8_t* qr = out_q + r * cols;
  float amax = 0.0f;
  for (int64_t c = 0; c < cols; ++c) amax = fmaxf(amax, fabsf(xr[c]));
  // 与 reference _kv_quant 一致：下限 1e-5，除数 127，截断到 [-127, 127]。
  const float scale = fmaxf(amax, 1e-5f) / 127.0f;
  out_s[r] = scale;
  for (int64_t c = 0; c < cols; ++c) {
    // rintf 就近偶数舍入，对齐 CPU 侧 std::nearbyintf。
    const float v = clamp127(rintf(xr[c] / scale));
    qr[c] = static_cast<int8_t>(v);
  }
}

// ---- paged attention -------------------------------------------------------------

__global__ void k_attn_paged(const float* q, const float* gate, const int8_t* kc,
                             const int8_t* vc, const float* ksc, const float* vsc, int64_t n,
                             int64_t nh, int64_t nkv, int64_t hd, float scale, float* out) {
  const int64_t h = blockIdx.x;
  if (h >= nh) return;
  const int64_t rep = nh / nkv;
  const int64_t kh = h / rep;
  const float* qh = q + h * hd;

  extern __shared__ float scores[];
  for (int64_t j = threadIdx.x; j < n; j += blockDim.x) {
    const int8_t* krow = kc + (j * nkv + kh) * hd;
    const float ks = ksc[j * nkv + kh];
    float dot = 0.0f;
    for (int64_t d = 0; d < hd; ++d) dot += qh[d] * static_cast<float>(krow[d]) * ks;
    scores[j] = dot * scale;
  }
  __syncthreads();

  // 小块：单线程做 max / softmax 归约，避免跨线程同步。
  if (threadIdx.x == 0) {
    float mx = -INFINITY;
    for (int64_t j = 0; j < n; ++j) mx = fmaxf(mx, scores[j]);
    float denom = 0.0f;
    for (int64_t j = 0; j < n; ++j) {
      scores[j] = expf(scores[j] - mx);
      denom += scores[j];
    }
    scores[n] = denom;  // 共享内存尾部存 denom（n 槽分数 + 1 槽标量）。
  }
  __syncthreads();
  const float denom = scores[n];

  for (int64_t d = threadIdx.x; d < hd; d += blockDim.x) {
    float acc = 0.0f;
    for (int64_t j = 0; j < n; ++j) {
      const int8_t* vrow = vc + (j * nkv + kh) * hd;
      const float vs = vsc[j * nkv + kh];
      acc += scores[j] * static_cast<float>(vrow[d]) * vs;
    }
    out[h * hd + d] = (denom > 0.0f ? acc / denom : 0.0f) * sigmoid_d(gate[h * hd + d]);
  }
}

// 多 token 因果 prefill：每个 (query 行 t, 头 h) 一个 block，只 attend 历史 0..t。
// kc/vc/ksc/vsc 为按 slots[] 紧凑后的池数据，j 对应紧凑下标。
__global__ void k_attn_prefill(const float* q, const float* gate, const int8_t* kc,
                               const int8_t* vc, const float* ksc, const float* vsc,
                               const int64_t* slots, int64_t q_rows, int64_t nh,
                               int64_t nkv, int64_t hd, float scale, float* out) {
  const int64_t h = blockIdx.x;
  const int64_t t = blockIdx.y;
  if (h >= nh) return;
  const int64_t rep = nh / nkv;
  const int64_t kh = h / rep;
  const int64_t n = t + 1;
  const float* qh = q + (t * nh + h) * hd;

  extern __shared__ float scores[];
  for (int64_t j = threadIdx.x; j < n; j += blockDim.x) {
    const int8_t* krow = kc + (j * nkv + kh) * hd;
    const float ks = ksc[j * nkv + kh];
    float dot = 0.0f;
    for (int64_t d = 0; d < hd; ++d) dot += qh[d] * static_cast<float>(krow[d]) * ks;
    scores[j] = dot * scale;
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    float mx = -INFINITY;
    for (int64_t j = 0; j < n; ++j) mx = fmaxf(mx, scores[j]);
    float denom = 0.0f;
    for (int64_t j = 0; j < n; ++j) {
      scores[j] = expf(scores[j] - mx);
      denom += scores[j];
    }
    scores[q_rows] = denom;  // 共享内存尾部存 denom（q_rows 槽分数 + 1 槽标量）
  }
  __syncthreads();
  const float denom = scores[q_rows];

  for (int64_t d = threadIdx.x; d < hd; d += blockDim.x) {
    float acc = 0.0f;
    for (int64_t j = 0; j < n; ++j) {
      const int8_t* vrow = vc + (j * nkv + kh) * hd;
      const float vs = vsc[j * nkv + kh];
      acc += scores[j] * static_cast<float>(vrow[d]) * vs;
    }
    out[(t * nh + h) * hd + d] =
        (denom > 0.0f ? acc / denom : 0.0f) * sigmoid_d(gate[(t * nh + h) * hd + d]);
  }
}

// ---- depthwise causal conv1d + SiLU ---------------------------------------------

__global__ void k_conv1d_silu(const float* conv_w, const float* x, float* conv_state,
                              int64_t C, int64_t K, float* out) {
  const int64_t c = blockIdx.x;
  if (c >= C) return;
  const float* wr = conv_w + c * K;
  float* st = conv_state + c * (K - 1);
  float acc = 0.0f;
  for (int64_t j = 0; j < K - 1; ++j) acc += wr[j] * st[j];
  acc += wr[K - 1] * x[c];
  if (K > 1) {
    for (int64_t j = 0; j < K - 2; ++j) st[j] = st[j + 1];
    st[K - 2] = x[c];
  }
  out[c] = silu_d(acc);
}

__global__ void k_conv_seq_out(const float* conv_w, const float* x, int64_t T, int64_t C,
                               int64_t K, const float* conv_state, float* out) {
  const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= T * C) return;
  const int64_t t = idx / C;
  const int64_t c = idx % C;
  const float* wr = conv_w + c * K;
  float acc = 0.0f;
  for (int64_t j = 0; j < K; ++j) {
    const int64_t r = t + j;  // 虚拟序列行号：前 K-1 行是旧状态。
    const float win = r < K - 1 ? conv_state[c * (K - 1) + r] : x[(r - (K - 1)) * C + c];
    acc += wr[j] * win;
  }
  out[idx] = silu_d(acc);
}

__global__ void k_conv_seq_state(float* conv_state, const float* x, int64_t T, int64_t C,
                                 int64_t K) {
  const int64_t c = blockIdx.x;
  if (c >= C) return;
  for (int64_t j = 0; j < K - 1; ++j) {
    const int64_t r = T + j;
    conv_state[c * (K - 1) + j] =
        r < K - 1 ? conv_state[c * (K - 1) + r] : x[(r - (K - 1)) * C + c];
  }
}

// ---- gated delta rule -------------------------------------------------------------

__global__ void k_delta_prologue(const float* q, const float* k, const float* v,
                                 const float* b, const float* a, const float* neg_expA,
                                 const float* dt_bias, float* q_out, float* k_out,
                                 float* v_out, float* beta, float* g, int64_t num_v,
                                 int64_t dk, int64_t dv, int64_t rep, float qscale) {
  const int64_t h = blockIdx.x;
  if (h >= num_v) return;
  const int64_t kh = h / rep;
  const float* qh = q + kh * dk;
  const float* kp = k + kh * dk;
  float qs = 0.0f;
  float ks = 0.0f;
  for (int64_t d = 0; d < dk; ++d) {
    qs += qh[d] * qh[d];
    ks += kp[d] * kp[d];
  }
  const float qinv = 1.0f / sqrtf(qs + 1e-6f);
  const float kinv = 1.0f / sqrtf(ks + 1e-6f);
  for (int64_t d = 0; d < dk; ++d) {
    q_out[h * dk + d] = qh[d] * qinv * qscale;
    k_out[h * dk + d] = kp[d] * kinv;
  }
  for (int64_t d = 0; d < dv; ++d) v_out[h * dv + d] = v[h * dv + d];
  beta[h] = sigmoid_d(b[h]);
  g[h] = neg_expA[h] * softplus_d(a[h] + dt_bias[h]);
}

__global__ void k_delta_step(const float* q, const float* k, const float* v,
                            const float* beta, const float* g, float* state, int64_t num_v,
                            int64_t dk, int64_t dv, float* out) {
  const int64_t h = blockIdx.x;
  if (h >= num_v) return;
  float* sh = state + h * dk * dv;
  const float* qh = q + h * dk;
  const float* kp = k + h * dk;
  const float* vh = v + h * dv;
  const float alpha = expf(g[h]);
  for (int64_t i = 0; i < dk; ++i)
    for (int64_t j = 0; j < dv; ++j) sh[i * dv + j] *= alpha;

  for (int64_t j = 0; j < dv; ++j) {
    float kv = 0.0f;
    for (int64_t i = 0; i < dk; ++i) kv += sh[i * dv + j] * kp[i];
    const float d = (vh[j] - kv) * beta[h];
    for (int64_t i = 0; i < dk; ++i) sh[i * dv + j] += kp[i] * d;
  }
  for (int64_t j = 0; j < dv; ++j) {
    float acc = 0.0f;
    for (int64_t i = 0; i < dk; ++i) acc += sh[i * dv + j] * qh[i];
    out[h * dv + j] = acc;
  }
}

__global__ void k_delta_record(const float* q, const float* k, const float* v,
                              const float* beta, const float* g, float* state, int64_t num_v,
                              int64_t dk, int64_t dv, float* out, float* record,
                              int64_t slot) {
  const int64_t h = blockIdx.x;
  if (h >= num_v) return;
  float* sh = state + h * dk * dv;
  const float* qh = q + h * dk;
  const float* kp = k + h * dk;
  const float* vh = v + h * dv;
  const int64_t stride = dk + dv + 1;
  float* rec = record + (slot * num_v + h) * stride;
  const float alpha = expf(g[h]);

  for (int64_t i = 0; i < dk; ++i)
    for (int64_t j = 0; j < dv; ++j) sh[i * dv + j] *= alpha;

  for (int64_t i = 0; i < dk; ++i) rec[i] = kp[i];

  for (int64_t j = 0; j < dv; ++j) {
    float kv = 0.0f;
    for (int64_t i = 0; i < dk; ++i) kv += sh[i * dv + j] * kp[i];
    const float d = (vh[j] - kv) * beta[h];
    rec[dk + j] = d;
    for (int64_t i = 0; i < dk; ++i) sh[i * dv + j] += kp[i] * d;
  }
  rec[dk + dv] = alpha;

  for (int64_t j = 0; j < dv; ++j) {
    float acc = 0.0f;
    for (int64_t i = 0; i < dk; ++i) acc += sh[i * dv + j] * qh[i];
    out[h * dv + j] = acc;
  }
}

__global__ void k_delta_commit(const float* base, const float* record, int64_t steps,
                              int64_t num_v, int64_t dk, int64_t dv, float* state) {
  const int64_t h = blockIdx.x;
  if (h >= num_v) return;
  float* sh = state + h * dk * dv;
  const float* bh = base + h * dk * dv;
  for (int64_t i = 0; i < dk * dv; ++i) sh[i] = bh[i];
  const int64_t stride = dk + dv + 1;
  for (int64_t t = 0; t < steps; ++t) {
    const float* rec = record + (t * num_v + h) * stride;
    const float alpha = rec[dk + dv];
    for (int64_t i = 0; i < dk; ++i)
      for (int64_t j = 0; j < dv; ++j) sh[i * dv + j] *= alpha;
    for (int64_t i = 0; i < dk; ++i) {
      const float ki = rec[i];
      for (int64_t j = 0; j < dv; ++j) sh[i * dv + j] += ki * rec[dk + j];
    }
  }
}

// ---- launchers ------------------------------------------------------------------

void hip_linear_dense(const float* W, const float* x, int64_t m, int64_t n, int64_t k,
                      float* out) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  const int64_t total = m * n;
  const dim3 grid(static_cast<unsigned int>((total + kBlock - 1) / kBlock));
  k_linear_dense<<<grid, kBlock>>>(W, x, m, n, k, out);
}

void hip_linear_i8(const int8_t* q, const float* scale, const float* x, int64_t m,
                   int64_t n, int64_t k, float* out) {
  if (m <= 0 || n <= 0 || k <= 0) return;
  const int64_t total = m * n;
  const dim3 grid(static_cast<unsigned int>((total + kBlock - 1) / kBlock));
  k_linear_i8<<<grid, kBlock>>>(q, scale, x, m, n, k, out);
}

void hip_rms_norm(const float* x, const float* gain, int64_t rows, int64_t cols, float eps,
                  float* out) {
  if (rows <= 0 || cols <= 0) return;
  k_rms_norm<<<rows, 1>>>(x, gain, rows, cols, eps, out);
}

void hip_add_rms_norm(float* x, const float* add, const float* gain, int64_t rows,
                      int64_t cols, float eps, float* out) {
  if (rows <= 0 || cols <= 0) return;
  k_add_rms_norm<<<rows, 1>>>(x, add, gain, rows, cols, eps, out);
}

void hip_rms_norm_gated(const float* x, const float* gain, const float* gate, int64_t rows,
                        int64_t dv, float eps, float* out) {
  if (rows <= 0 || dv <= 0) return;
  k_rms_norm_gated<<<rows, 1>>>(x, gain, gate, rows, dv, eps, out);
}

void hip_silu_mul(const float* gate, const float* up, int64_t n, float* out) {
  if (n <= 0) return;
  const dim3 grid(static_cast<unsigned int>((n + kBlock - 1) / kBlock));
  k_silu_mul<<<grid, kBlock>>>(gate, up, n, out);
}

void hip_rope(const float* q, const float* k, const float* cos, const float* sin,
              int64_t rows, int64_t nh, int64_t nkv, int64_t hd, int64_t rot,
              float* q_out, float* k_out) {
  if (rows <= 0) return;
  const dim3 gq(static_cast<unsigned int>((rows * nh + kBlock - 1) / kBlock));
  const dim3 gk(static_cast<unsigned int>((rows * nkv + kBlock - 1) / kBlock));
  k_rope<<<gq, kBlock>>>(q, cos, sin, rows, nh, hd, rot, q_out);
  k_rope<<<gk, kBlock>>>(k, cos, sin, rows, nkv, hd, rot, k_out);
}

void hip_mrope(const float* q, const float* k, const float* cos, const float* sin,
               int64_t rows, int64_t nh, int64_t nkv, int64_t hd, int64_t rot,
               const int64_t* sections, float* q_out, float* k_out) {
  if (rows <= 0) return;
  const dim3 gq(static_cast<unsigned int>((rows * nh + kBlock - 1) / kBlock));
  const dim3 gk(static_cast<unsigned int>((rows * nkv + kBlock - 1) / kBlock));
  k_mrope<<<gq, kBlock>>>(q, cos, sin, rows, nh, hd, rot, sections, q_out);
  k_mrope<<<gk, kBlock>>>(k, cos, sin, rows, nkv, hd, rot, sections, k_out);
}

void hip_kv_quant(const float* x, int64_t rows, int64_t cols, int8_t* out_q, float* out_s) {
  if (rows <= 0 || cols <= 0) return;
  k_kv_quant<<<rows, 1>>>(x, rows, cols, out_q, out_s);
}

void hip_attn_paged(const float* q, const float* gate, const int8_t* kc, const int8_t* vc,
                    const float* ksc, const float* vsc, int64_t n, int64_t nh, int64_t nkv,
                    int64_t hd, float scale, float* out) {
  if (nh <= 0 || n <= 0) return;
  // 共享内存：n 槽分数 + 1 槽 denom。
  const size_t smem = static_cast<size_t>(n + 1) * sizeof(float);
  k_attn_paged<<<nh, kBlock, smem>>>(q, gate, kc, vc, ksc, vsc, n, nh, nkv, hd, scale, out);
}

void hip_attn_prefill(const float* q, const float* gate, const int8_t* kc, const int8_t* vc,
                      const float* ksc, const float* vsc, const int64_t* slots,
                      int64_t q_rows, int64_t nh, int64_t nkv, int64_t hd, float scale,
                      float* out) {
  if (nh <= 0 || q_rows <= 0) return;
  // 共享内存：q_rows 槽分数 + 1 槽 denom（每个 block 前缀长度 ≤ q_rows）。
  const size_t smem = static_cast<size_t>(q_rows + 1) * sizeof(float);
  k_attn_prefill<<<dim3(static_cast<unsigned int>(nh),
                        static_cast<unsigned int>(q_rows)),
                   kBlock, smem>>>(q, gate, kc, vc, ksc, vsc, slots, q_rows, nh, nkv, hd,
                                   scale, out);
}

void hip_conv1d_silu(const float* conv_w, const float* x, float* conv_state, int64_t C,
                     int64_t K, float* out) {
  if (C <= 0) return;
  k_conv1d_silu<<<C, 1>>>(conv_w, x, conv_state, C, K, out);
}

void hip_conv1d_silu_seq(const float* conv_w, const float* x, int64_t T, int64_t C, int64_t K,
                         float* conv_state, float* out) {
  if (T <= 0 || C <= 0) return;
  const dim3 grid(static_cast<unsigned int>((T * C + kBlock - 1) / kBlock));
  k_conv_seq_out<<<grid, kBlock>>>(conv_w, x, T, C, K, conv_state, out);
  k_conv_seq_state<<<C, 1>>>(conv_state, x, T, C, K);
}

void hip_delta_prologue(const float* q, const float* k, const float* v, const float* b,
                        const float* a, const float* neg_expA, const float* dt_bias,
                        float* q_out, float* k_out, float* v_out, float* beta, float* g,
                        int64_t num_v, int64_t dk, int64_t dv, int64_t rep, float qscale) {
  if (num_v <= 0) return;
  k_delta_prologue<<<num_v, 1>>>(q, k, v, b, a, neg_expA, dt_bias, q_out, k_out, v_out,
                                 beta, g, num_v, dk, dv, rep, qscale);
}

void hip_delta_step(const float* q, const float* k, const float* v, const float* beta,
                    const float* g, float* state, int64_t num_v, int64_t dk, int64_t dv,
                    float* out) {
  if (num_v <= 0) return;
  k_delta_step<<<num_v, 1>>>(q, k, v, beta, g, state, num_v, dk, dv, out);
}

void hip_delta_step_record(const float* q, const float* k, const float* v, const float* beta,
                           const float* g, float* state, int64_t num_v, int64_t dk, int64_t dv,
                           float* out, float* record, int64_t slot) {
  if (num_v <= 0) return;
  k_delta_record<<<num_v, 1>>>(q, k, v, beta, g, state, num_v, dk, dv, out, record, slot);
}

void hip_delta_commit(const float* base, const float* record, int64_t steps, int64_t num_v,
                      int64_t dk, int64_t dv, float* state) {
  if (num_v <= 0) return;
  k_delta_commit<<<num_v, 1>>>(base, record, steps, num_v, dk, dv, state);
}

}  // namespace hipops
}  // namespace coffin
