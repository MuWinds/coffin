// @file delta_prologue.cuh
// @brief gated delta 每头预处理核：pow2 线程数 + 任意 dv/dk 跨步拷贝 + warp shuffle。

#pragma once

#include "corex_scalar.h"

#include <cstdint>

constexpr float CX_L2_EPS = 1e-6f;
constexpr float CX_SOFTPLUS_LINEAR = 20.f;

__device__ __forceinline__ float softplus_cx(float v) {
  return v > CX_SOFTPLUS_LINEAR ? v : __logf(1.f + __expf(v));
}

__device__ __forceinline__ void block_sum2(float a, float b, float* red,
                                           float* sum_a, float* sum_b) {
  const int t = static_cast<int>(threadIdx.x);
  const int nt = static_cast<int>(blockDim.x);
  const int lane = t & 31;
  const int wid = t >> 5;
  const int nwarps = (nt + 31) >> 5;

  for (int off = 16; off > 0; off >>= 1) {
    a += __shfl_down_sync(0xffffffffu, a, off);
    b += __shfl_down_sync(0xffffffffu, b, off);
  }
  if (nwarps == 1) {
    *sum_a = __shfl_sync(0xffffffffu, a, 0);
    *sum_b = __shfl_sync(0xffffffffu, b, 0);
    return;
  }
  if (lane == 0) {
    red[wid] = a;
    red[nwarps + wid] = b;
  }
  __syncthreads();
  if (wid == 0) {
    float sa = (lane < nwarps) ? red[lane] : 0.f;
    float sb = (lane < nwarps) ? red[nwarps + lane] : 0.f;
    for (int off = 16; off > 0; off >>= 1) {
      sa += __shfl_down_sync(0xffffffffu, sa, off);
      sb += __shfl_down_sync(0xffffffffu, sb, off);
    }
    if (lane == 0) {
      red[0] = sa;
      red[nwarps] = sb;
    }
  }
  __syncthreads();
  *sum_a = red[0];
  *sum_b = red[nwarps];
  __syncthreads();
}

__global__ void prologue_kernel(const float* __restrict__ q_raw,
                                const float* __restrict__ k_raw,
                                const float* __restrict__ v_raw,
                                const float* __restrict__ b,
                                const float* __restrict__ a,
                                const float* __restrict__ neg_expA,
                                const float* __restrict__ dt_bias,
                                float* __restrict__ q_out, float* __restrict__ k_out,
                                float* __restrict__ v_out, float* __restrict__ beta,
                                float* __restrict__ g, float qscale, int dk, int dv,
                                int rep) {
  const int vh = blockIdx.x;
  const int t = threadIdx.x;
  const int kh = vh / rep;
  const float* qr = q_raw + static_cast<size_t>(kh) * dk;
  const float* kr = k_raw + static_cast<size_t>(kh) * dk;

  float ssq = 0.f;
  float ssk = 0.f;
  for (int d = t; d < dk; d += blockDim.x) {
    const float qv = qr[d];
    const float kv = kr[d];
    ssq = fmaf(qv, qv, ssq);
    ssk = fmaf(kv, kv, ssk);
  }
  extern __shared__ float sh[];
  float sum_q = 0.f;
  float sum_k = 0.f;
  block_sum2(ssq, ssk, sh, &sum_q, &sum_k);

  const float qinv = rsqrtf(sum_q + CX_L2_EPS) * qscale;
  const float kinv = rsqrtf(sum_k + CX_L2_EPS);
  for (int d = t; d < dk; d += blockDim.x) {
    q_out[static_cast<size_t>(vh) * dk + d] = qr[d] * qinv;
    k_out[static_cast<size_t>(vh) * dk + d] = kr[d] * kinv;
  }
  for (int d = t; d < dv; d += blockDim.x) {
    v_out[static_cast<size_t>(vh) * dv + d] = v_raw[static_cast<size_t>(vh) * dv + d];
  }
  if (t == 0) {
    beta[vh] = 1.f / (1.f + __expf(-b[vh]));
    const float av = a[vh] + dt_bias[vh];
    g[vh] = neg_expA[vh] * softplus_cx(av);
  }
}

// 批量版 prologue：网格 (num_v, rows)，预填充 T 行一次启动。
__global__ void prologue_seq_kernel(const float* __restrict__ qkv,
                                    const float* __restrict__ b,
                                    const float* __restrict__ a,
                                    const float* __restrict__ neg_expA,
                                    const float* __restrict__ dt_bias,
                                    float* __restrict__ q_out,
                                    float* __restrict__ k_out,
                                    float* __restrict__ v_out,
                                    float* __restrict__ beta,
                                    float* __restrict__ g,
                                    float qscale, int rep, int nv,
                                    int dk, int dv, int kdim, int conv_dim) {
  const int vh = blockIdx.x;
  const int row = blockIdx.y;
  const int t = threadIdx.x;
  const int kh = vh / rep;
  const float* qr = qkv + static_cast<size_t>(row) * conv_dim + static_cast<size_t>(kh) * dk;
  const float* kr = qkv + static_cast<size_t>(row) * conv_dim + kdim + static_cast<size_t>(kh) * dk;
  const float* vr = qkv + static_cast<size_t>(row) * conv_dim + 2 * kdim + static_cast<size_t>(vh) * dv;

  float ssq = 0.f;
  float ssk = 0.f;
  for (int d = t; d < dk; d += blockDim.x) {
    const float qv = qr[d];
    const float kv = kr[d];
    ssq = fmaf(qv, qv, ssq);
    ssk = fmaf(kv, kv, ssk);
  }
  extern __shared__ float sh[];
  float sum_q = 0.f;
  float sum_k = 0.f;
  block_sum2(ssq, ssk, sh, &sum_q, &sum_k);

  const float qinv = rsqrtf(sum_q + CX_L2_EPS) * qscale;
  const float kinv = rsqrtf(sum_k + CX_L2_EPS);
  const size_t qbase = (static_cast<size_t>(row) * nv + vh) * dk;
  const size_t vbase = (static_cast<size_t>(row) * nv + vh) * dv;
  for (int d = t; d < dk; d += blockDim.x) {
    q_out[qbase + d] = qr[d] * qinv;
    k_out[qbase + d] = kr[d] * kinv;
  }
  for (int d = t; d < dv; d += blockDim.x) {
    v_out[vbase + d] = vr[d];
  }
  if (t == 0) {
    const size_t ob = static_cast<size_t>(row) * nv + vh;
    beta[ob] = 1.f / (1.f + __expf(-b[ob]));
    const float av = a[ob] + dt_bias[vh];
    g[ob] = neg_expA[vh] * softplus_cx(av);
  }
}

// 跨步版 prologue_seq：直接从 fused_d 读取 b/a，跳过 split_qkvzba_f32 拷贝。
__global__ void prologue_seq_strided_kernel(const float* __restrict__ qkv,
                                            const float* __restrict__ b,
                                            const float* __restrict__ a,
                                            const float* __restrict__ neg_expA,
                                            const float* __restrict__ dt_bias,
                                            float* __restrict__ q_out,
                                            float* __restrict__ k_out,
                                            float* __restrict__ v_out,
                                            float* __restrict__ beta,
                                            float* __restrict__ g,
                                            float qscale, int rep, int nv,
                                            int dk, int dv, int kdim,
                                            int conv_dim, int ba_stride) {
  const int vh = blockIdx.x;
  const int row = blockIdx.y;
  const int t = threadIdx.x;
  const int kh = vh / rep;
  const float* qr = qkv + static_cast<size_t>(row) * conv_dim + static_cast<size_t>(kh) * dk;
  const float* kr = qkv + static_cast<size_t>(row) * conv_dim + kdim + static_cast<size_t>(kh) * dk;
  const float* vr = qkv + static_cast<size_t>(row) * conv_dim + 2 * kdim + static_cast<size_t>(vh) * dv;

  float ssq = 0.f;
  float ssk = 0.f;
  for (int d = t; d < dk; d += blockDim.x) {
    const float qv = qr[d];
    const float kv = kr[d];
    ssq = fmaf(qv, qv, ssq);
    ssk = fmaf(kv, kv, ssk);
  }
  extern __shared__ float sh[];
  float sum_q = 0.f;
  float sum_k = 0.f;
  block_sum2(ssq, ssk, sh, &sum_q, &sum_k);

  const float qinv = rsqrtf(sum_q + CX_L2_EPS) * qscale;
  const float kinv = rsqrtf(sum_k + CX_L2_EPS);
  const size_t qbase = (static_cast<size_t>(row) * nv + vh) * dk;
  const size_t vbase = (static_cast<size_t>(row) * nv + vh) * dv;
  for (int d = t; d < dk; d += blockDim.x) {
    q_out[qbase + d] = qr[d] * qinv;
    k_out[qbase + d] = kr[d] * kinv;
  }
  for (int d = t; d < dv; d += blockDim.x) {
    v_out[vbase + d] = vr[d];
  }
  if (t == 0) {
    const size_t ob = static_cast<size_t>(row) * nv + vh;
    const size_t ib = static_cast<size_t>(row) * ba_stride + vh;
    beta[ob] = 1.f / (1.f + __expf(-b[ib]));
    const float av = a[ib] + dt_bias[vh];
    g[ob] = neg_expA[vh] * softplus_cx(av);
  }
}

__host__ inline int head_threads(int dk) {
  int t = 64;
  while (t < dk && t < 512) t <<= 1;
  return t;
}
