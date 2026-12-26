// Coffin.cpp -- depthwise causal conv1d + SiLU kernels (port of conv.cuh).
//
// 4-tap causal depthwise convolution. One thread owns one channel and its
// three-element history ring, so the read-then-write on state needs no sync.

#pragma once

#include "corex_scalar.h"

#include <cstdint>

constexpr int CONV_K = 4;
constexpr int CONV_STATE = CONV_K - 1;
constexpr int CONV_NSEG = 8;

// Single token: one thread per channel.
template <typename T>
__global__ void conv1d_silu_kernel(const float* __restrict__ w, const T* __restrict__ x,
                                   float* __restrict__ state, float* __restrict__ out,
                                   int C, int ldx, int lds, int ldo) {
  const int row = blockIdx.y;
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  float* s = state + (size_t)row * lds + (size_t)c * CONV_STATE;
  const float* wc = w + (size_t)c * CONV_K;
  const float x3 = CxScalar<T>::to_float(x[(size_t)row * ldx + c]);
  const float acc = fmaf(s[0], wc[0], fmaf(s[1], wc[1], fmaf(s[2], wc[2], x3 * wc[3])));
  const float y = acc / (1.f + __expf(-acc));  // SiLU
  out[(size_t)row * ldo + c] = y;
  s[0] = s[1];
  s[1] = s[2];
  s[2] = x3;
}

// Sequence chunk: thread keeps the ring in registers; only the last segment
// writes the final state back.
template <typename Tx>
__global__ void conv1d_silu_seq_kernel(const float* __restrict__ w,
                                       const Tx* __restrict__ x,
                                       float* __restrict__ state,
                                       float* __restrict__ out, int C, int T,
                                       int ldx, int seg) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const int t0 = blockIdx.y * seg;
  if (t0 >= T) return;
  const int t1 = min(t0 + seg, T);
  const float* wc = w + (size_t)c * CONV_K;
  const float w0 = wc[0];
  const float w1 = wc[1];
  const float w2 = wc[2];
  const float w3 = wc[3];
  float* s = state + (size_t)c * CONV_STATE;
  const Tx* xp = x + c;
  float* o = out + c;
  float s0, s1, s2;
  if (blockIdx.y == 0) {
    s0 = s[0];
    s1 = s[1];
    s2 = s[2];
  } else {
    s0 = 0.f;
    s1 = 0.f;
    s2 = 0.f;
    for (int t = max(0, t0 - CONV_STATE); t < t0; ++t) {
      const float x3 = CxScalar<Tx>::to_float(xp[(size_t)t * ldx]);
      s0 = s1;
      s1 = s2;
      s2 = x3;
    }
  }
  for (int t = t0; t < t1; ++t) {
    const float x3 = CxScalar<Tx>::to_float(xp[(size_t)t * ldx]);
    const float acc = fmaf(w0, s0, fmaf(w1, s1, fmaf(w2, s2, w3 * x3)));
    o[(size_t)t * C] = acc / (1.f + __expf(-acc));
    s0 = s1;
    s1 = s2;
    s2 = x3;
  }
  if (t1 == T) {
    s[0] = s0;
    s[1] = s1;
    s[2] = s2;
  }
}

__host__ inline int conv_seg_len(int T, int& nseg) {
  nseg = T < CONV_NSEG ? T : CONV_NSEG;
  return (T + nseg - 1) / nseg;
}
