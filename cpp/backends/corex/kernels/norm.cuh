// Coffin.cpp -- RMSNorm family device kernels (port of norm.cuh).
//
// One block per row. Reduction goes through a shared-memory tree (not warp
// shuffles: this wavefront is 64 lanes). Squares and rsqrt run in fp32.
// The C++ engine stores fp32 activations; kernels are instantiated on float.

#pragma once

#include "corex_scalar.h"

#include <cstdint>

constexpr int CX_WAVEFRONT = 64;
constexpr int CX_MAX_THREADS = 1024;

__device__ __forceinline__ float block_sum(float v, float* red) {
  red[threadIdx.x] = v;
  __syncthreads();
  for (int step = blockDim.x >> 1; step > 0; step >>= 1) {
    if ((int)threadIdx.x < step) red[threadIdx.x] += red[threadIdx.x + step];
    __syncthreads();
  }
  const float total = red[0];
  __syncthreads();
  return total;
}

__host__ inline int rms_threads(int N) {
  int t = N < CX_WAVEFRONT ? CX_WAVEFRONT : N;
  t = ((t + CX_WAVEFRONT - 1) / CX_WAVEFRONT) * CX_WAVEFRONT;
  return t > CX_MAX_THREADS ? CX_MAX_THREADS : t;
}

// y = x * rsqrt(mean(x^2) + eps) * w, one block per row.
template <typename T>
__global__ void rms_norm_kernel(const T* __restrict__ x, const T* __restrict__ w,
                                T* __restrict__ y, int N, long stride, float eps) {
  extern __shared__ float red[];
  const int row = blockIdx.x;
  const int t = threadIdx.x;
  const T* xr = x + (size_t)row * stride;
  float ss = 0.f;
  for (int i = t; i < N; i += blockDim.x) {
    const float v = CxScalar<T>::to_float(xr[i]);
    ss += v * v;
  }
  const float inv = rsqrtf(block_sum(ss, red) / (float)N + eps);
  T* yr = y + (size_t)row * N;
  for (int i = t; i < N; i += blockDim.x) {
    yr[i] = CxScalar<T>::from_float(CxScalar<T>::to_float(xr[i]) * inv *
                                    CxScalar<T>::to_float(w[i]));
  }
}

// x += add (in place), then y = rms(x) * w, one block per row.
template <typename T>
__global__ void add_rms_norm_kernel(const T* add, T* x, const T* __restrict__ w, T* y,
                                    int N, long stride, float eps) {
  extern __shared__ float red[];
  const int row = blockIdx.x;
  const int t = threadIdx.x;
  const T* ar = add + (size_t)row * stride;
  T* xr = x + (size_t)row * stride;
  float ss = 0.f;
  for (int i = t; i < N; i += blockDim.x) {
    const float s = CxScalar<T>::to_float(xr[i]) + CxScalar<T>::to_float(ar[i]);
    const T sum = CxScalar<T>::from_float(s);
    xr[i] = sum;
    const float v = CxScalar<T>::to_float(sum);
    ss += v * v;
  }
  const float inv = rsqrtf(block_sum(ss, red) / (float)N + eps);
  T* yr = y + (size_t)row * N;
  for (int i = t; i < N; i += blockDim.x) {
    yr[i] = CxScalar<T>::from_float(CxScalar<T>::to_float(xr[i]) * inv *
                                    CxScalar<T>::to_float(w[i]));
  }
}

// y = rms(x) * w * silu(gate), one block per row.
template <typename T>
__global__ void rms_norm_gated_kernel(const T* __restrict__ x, const T* __restrict__ w,
                                      const T* __restrict__ gate, T* __restrict__ y,
                                      int N, float eps) {
  extern __shared__ float red[];
  const int row = blockIdx.x;
  const int t = threadIdx.x;
  const T* xr = x + (size_t)row * N;
  float ss = 0.f;
  for (int i = t; i < N; i += blockDim.x) {
    const float v = CxScalar<T>::to_float(xr[i]);
    ss += v * v;
  }
  const float inv = rsqrtf(block_sum(ss, red) / (float)N + eps);
  T* yr = y + (size_t)row * N;
  const T* gr = gate + (size_t)row * N;
  for (int i = t; i < N; i += blockDim.x) {
    const float gv = CxScalar<T>::to_float(gr[i]);
    const float silu = gv / (1.f + __expf(-gv));
    yr[i] = CxScalar<T>::from_float(CxScalar<T>::to_float(xr[i]) * inv *
                                    CxScalar<T>::to_float(w[i]) * silu);
  }
}
