// Coffin.cpp -- gated delta per-token head preparation (port of delta_prologue.cuh).
//
// Per value head: L2-normalise q/k (q additionally scaled by qscale), copy v,
// write beta = sigmoid(b) and g = neg_expA * softplus(a + dt_bias).
// The C++ engine holds fp32 activations; b/a are fp32 here (the Python backend
// keeps them bf16 on device; the arithmetic order matches the CPU reference).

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
  const int t = threadIdx.x;
  red[t] = a;
  red[blockDim.x + t] = b;
  __syncthreads();
  for (int step = blockDim.x >> 1; step > 0; step >>= 1) {
    if (t < step) {
      red[t] += red[t + step];
      red[blockDim.x + t] += red[blockDim.x + t + step];
    }
    __syncthreads();
  }
  *sum_a = red[0];
  *sum_b = red[blockDim.x];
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
  const float* qr = q_raw + (size_t)kh * dk;
  const float* kr = k_raw + (size_t)kh * dk;

  const float qv = t < dk ? qr[t] : 0.f;
  const float kv = t < dk ? kr[t] : 0.f;
  extern __shared__ float sh[];
  float* red = sh;
  float ssq = 0.f;
  float ssk = 0.f;
  block_sum2(qv * qv, kv * kv, red, &ssq, &ssk);

  if (t < dk) {
    q_out[(size_t)vh * dk + t] = qv * rsqrtf(ssq + CX_L2_EPS) * qscale;
    k_out[(size_t)vh * dk + t] = kv * rsqrtf(ssk + CX_L2_EPS);
  }
  if (t < dv) v_out[(size_t)vh * dv + t] = v_raw[(size_t)vh * dv + t];
  if (t == 0) {
    beta[vh] = 1.f / (1.f + __expf(-b[vh]));
    const float av = a[vh] + dt_bias[vh];
    g[vh] = neg_expA[vh] * softplus_cx(av);
  }
}

__host__ inline int head_threads(int dk) {
  int t = dk > 128 ? dk : 128;
  t = ((t + 63) / 64) * 64;
  return t > 512 ? 512 : t;
}
