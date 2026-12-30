// @file norm.cuh
// @brief RMSNorm 系列设备核：pow2 线程数 + warp shuffle 归约。
//
// Constraints:
//   * rms_threads 向上取 2 的幂（旧实现按 64 取整，N=192/384 等非 2 的幂尺寸会让
//     二分归约漏元素算错）。
//   * C++ 引擎全程 fp32 激活，所有核按 float 实例化。

#pragma once

#include "corex_scalar.h"

#include <cstdint>

constexpr int CX_MIN_NORM_THREADS = 64;
constexpr int CX_MAX_THREADS = 1024;

__device__ __forceinline__ float block_sum(float v, float* red) {
  const int t = static_cast<int>(threadIdx.x);
  const int nt = static_cast<int>(blockDim.x);
  const int lane = t & 31;
  const int wid = t >> 5;
  const int nwarps = (nt + 31) >> 5;

  for (int off = 16; off > 0; off >>= 1) {
    v += __shfl_down_sync(0xffffffffu, v, off);
  }
  if (nwarps == 1) {
    return __shfl_sync(0xffffffffu, v, 0);
  }
  if (lane == 0) red[wid] = v;
  __syncthreads();
  if (wid == 0) {
    float s = (lane < nwarps) ? red[lane] : 0.f;
    for (int off = 16; off > 0; off >>= 1) {
      s += __shfl_down_sync(0xffffffffu, s, off);
    }
    if (lane == 0) red[0] = s;
  }
  __syncthreads();
  const float total = red[0];
  __syncthreads();
  return total;
}

__host__ inline int rms_threads(int N) {
  int t = CX_MIN_NORM_THREADS;
  while (t < N && t < CX_MAX_THREADS) t <<= 1;
  return t;
}

// y = x * rsqrt(mean(x^2) + eps) * w, one block per row.
template <typename T>
__global__ void rms_norm_kernel(const T* __restrict__ x, const T* __restrict__ w,
                                T* __restrict__ y, int N, long stride, float eps) {
  extern __shared__ float red[];
  const int row = blockIdx.x;
  const int t = threadIdx.x;
  const T* xr = x + static_cast<size_t>(row) * stride;
  float ss = 0.f;
  for (int i = t; i < N; i += blockDim.x) {
    const float v = CxScalar<T>::to_float(xr[i]);
    ss = fmaf(v, v, ss);
  }
  const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(N) + eps);
  T* yr = y + static_cast<size_t>(row) * N;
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
  const T* ar = add + static_cast<size_t>(row) * stride;
  T* xr = x + static_cast<size_t>(row) * stride;
  float ss = 0.f;
  for (int i = t; i < N; i += blockDim.x) {
    const float s = CxScalar<T>::to_float(xr[i]) + CxScalar<T>::to_float(ar[i]);
    const T sum = CxScalar<T>::from_float(s);
    xr[i] = sum;
    const float v = CxScalar<T>::to_float(sum);
    ss = fmaf(v, v, ss);
  }
  const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(N) + eps);
  T* yr = y + static_cast<size_t>(row) * N;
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
  const T* xr = x + static_cast<size_t>(row) * N;
  float ss = 0.f;
  for (int i = t; i < N; i += blockDim.x) {
    const float v = CxScalar<T>::to_float(xr[i]);
    ss = fmaf(v, v, ss);
  }
  const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(N) + eps);
  T* yr = y + static_cast<size_t>(row) * N;
  const T* gr = gate + static_cast<size_t>(row) * N;
  for (int i = t; i < N; i += blockDim.x) {
    const float gv = CxScalar<T>::to_float(gr[i]);
    const float silu = gv / (1.f + __expf(-gv));
    yr[i] = CxScalar<T>::from_float(CxScalar<T>::to_float(xr[i]) * inv *
                                    CxScalar<T>::to_float(w[i]) * silu);
  }
}
