// Coffin.cpp -- small elementwise/rope/quant kernels (port of attn.cuh).
//
// One block/thread per element where the op is elementwise. Reduction goes
// through the shared-memory block tree in attn_reduce.cuh. The C++ engine
// holds fp32 activations; kernels are instantiated on float.

#pragma once

#include "corex_scalar.h"
#include "attn_reduce.cuh"

#include <cstdint>

// out = silu(gate) * up, with row pitches.
template <typename T>
__global__ void silu_mul_kernel(const T* __restrict__ gate, const T* __restrict__ up,
                               T* __restrict__ out, int width, long g_pitch,
                               long u_pitch, long o_pitch) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= width) return;
  const long r = blockIdx.y;
  const long gi = r * g_pitch + c;
  const long ui = r * u_pitch + c;
  const float g = CxScalar<T>::to_float(gate[gi]);
  const T s = CxScalar<T>::from_float(g / (1.f + __expf(-g)));
  out[r * o_pitch + c] = CxScalar<T>::from_float(
      CxScalar<T>::to_float(s) * CxScalar<T>::to_float(up[ui]));
}

// Rotate the first `rot` channels of every q/k head. Pairs (i, i+rot/2),
// matching ops/rope.py rotate_half.
template <typename T>
__global__ void rope_apply_kernel(const T* __restrict__ q, const T* __restrict__ k,
                                 const float* __restrict__ cos,
                                 const float* __restrict__ sin,
                                 T* __restrict__ q_out, T* __restrict__ k_out,
                                 int nh, int nkv, int hd, int rot) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= hd) return;
  const int m = blockIdx.y;
  const bool is_k = blockIdx.z != 0;
  const T* src = is_k ? k : q;
  T* dst = is_k ? k_out : q_out;
  const int heads = is_k ? nkv : nh;
  const int rot_half = rot >> 1;

  const bool rotated = c < rot;
  const int pair = c < rot_half ? c + rot_half : c - rot_half;
  const float sign = (pair >= rot_half) ? -1.f : 1.f;
  const T cv = CxScalar<T>::from_float(rotated ? cos[(size_t)m * rot + c] : 0.f);
  const T sv = CxScalar<T>::from_float(rotated ? sin[(size_t)m * rot + c] : 0.f);

  for (int h = 0; h < heads; ++h) {
    const size_t base = ((size_t)m * heads + h) * (size_t)hd;
    if (!rotated) {
      dst[base + c] = src[base + c];
      continue;
    }
    const float x = CxScalar<T>::to_float(src[base + c]);
    const float xr = sign * CxScalar<T>::to_float(src[base + pair]);
    const T a = CxScalar<T>::from_float(x * CxScalar<T>::to_float(cv));
    const T b = CxScalar<T>::from_float(xr * CxScalar<T>::to_float(sv));
    dst[base + c] = CxScalar<T>::from_float(CxScalar<T>::to_float(a) +
                                            CxScalar<T>::to_float(b));
  }
}

// Per-row symmetric int8 quantisation: amax clamp 1e-5, scale = amax/127,
// round-to-nearest-even, clamp [-127, 127].
template <typename T>
__global__ void kv_quant_kernel(const T* __restrict__ x, int8_t* __restrict__ out_q,
                               float* __restrict__ out_s, int N, long pitch) {
  extern __shared__ float red[];
  const int row = blockIdx.x;
  const int t = threadIdx.x;
  const T* xr = x + (size_t)row * pitch;

  float amax = 0.f;
  for (int i = t; i < N; i += blockDim.x) {
    const float v = fabsf(CxScalar<T>::to_float(xr[i]));
    if (v > amax) amax = v;
  }
  amax = block_reduce(amax, red, true);

  const float s = fmaxf(amax, 1e-5f) / 127.0f;
  const float inv = 1.0f / s;
  int8_t* qr = out_q + (size_t)row * N;
  for (int i = t; i < N; i += blockDim.x) {
    int v = __float2int_rn(CxScalar<T>::to_float(xr[i]) * inv);
    if (v > 127) v = 127;
    if (v < -127) v = -127;
    qr[i] = (int8_t)v;
  }
  if (t == 0) out_s[row] = s;
}

__host__ inline int kv_quant_threads(int N) {
  int t = 64;
  while (t < N && t < 1024) t <<= 1;
  return t;
}

// 三轴 mRoPE：sections 为 device 上的 3 段频率拆分，配对 (j, j+rot/2)。
// 轴 d 占 [lo, hi) 个频率，cos/sin 按 [row, 3, rotary_dim] 取轴切片；与 CPU
// 参考 rope.py apply_mrope 的分段与配对一致。
template <typename T>
__global__ void mrope_apply_kernel(const T* __restrict__ q, const T* __restrict__ k,
                                   const float* __restrict__ cos, const float* __restrict__ sin,
                                   T* __restrict__ q_out, T* __restrict__ k_out,
                                   int nh, int nkv, int hd, int rot,
                                   const int64_t* __restrict__ sections) {
  const int h = blockIdx.x;
  const int r = blockIdx.y;
  const bool is_k = blockIdx.z != 0;
  const T* src = is_k ? k : q;
  T* dst = is_k ? k_out : q_out;
  const int heads = is_k ? nkv : nh;
  const int half = rot >> 1;
  const size_t base = ((size_t)r * heads + h) * hd;

  for (int i = threadIdx.x; i < hd; i += blockDim.x) dst[base + i] = src[base + i];

  int64_t lo = 0;
  for (int d = 0; d < 3; ++d) {
    const int64_t hi = lo + sections[d];
    const float* cd = cos + ((size_t)r * 3 + d) * rot;
    const float* sd = sin + ((size_t)r * 3 + d) * rot;
    for (int j = lo + threadIdx.x; j < hi; j += blockDim.x) {
      const float a = CxScalar<T>::to_float(src[base + j]);
      const float b = CxScalar<T>::to_float(src[base + j + half]);
      dst[base + j] = CxScalar<T>::from_float(a * cd[j] - b * sd[j]);
      dst[base + j + half] = CxScalar<T>::from_float(b * cd[j] + a * sd[j]);
    }
    lo = hi;
  }
}
