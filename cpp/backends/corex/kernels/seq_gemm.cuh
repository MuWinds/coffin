// Coffin.cpp -- 整批 GEMM 内核（多 token prefill 路径）。
//
// 与 gemv.cuh 同一数值口径：fp32 累加、int8-nk 逐行 scale。区别是网格覆盖
// M×N 个输出元素，一次启动算完整批 token，避免 decode 风格的逐行 GEMV 启动开销。
// 权重布局 [N, K] 行主序，与 LinearWeight 的 QWeight / dense 一致。

#pragma once

#include "corex_scalar.h"
#include "corex_i8.h"

#include <cstdint>

// y[M, N] = x[M, K] @ W^T，int8 权重，逐行 fp32 scale。
template <typename T>
__global__ void gemm_seq_i8_kernel(const int8_t* __restrict__ w, const T* __restrict__ x,
                                   const float* __restrict__ scale, float* __restrict__ y,
                                   int M, int N, int K) {
  const int64_t idx = blockIdx.x;
  if (idx >= static_cast<int64_t>(M) * N) return;
  const int r = static_cast<int>(idx / N);
  const int o = static_cast<int>(idx % N);
  const int8_t* wr = w + static_cast<size_t>(o) * K;
  const T* xr = x + static_cast<size_t>(r) * K;

  float acc = 0.f;
  for (int k = threadIdx.x; k < K; k += blockDim.x) {
    acc += CxScalar<T>::to_float(xr[k]) * static_cast<float>(wr[k]);
  }

  __shared__ float red[256];
  red[threadIdx.x] = acc;
  __syncthreads();
  for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
    if (threadIdx.x < off) red[threadIdx.x] += red[threadIdx.x + off];
    __syncthreads();
  }
  if (threadIdx.x == 0) y[static_cast<size_t>(r) * N + o] = red[0] * scale[o];
}

// y[M, N] = x[M, K] @ W^T，dense fp32 权重。
template <typename T>
__global__ void gemm_seq_dense_kernel(const T* __restrict__ w, const T* __restrict__ x,
                                      float* __restrict__ y, int M, int N, int K) {
  const int64_t idx = blockIdx.x;
  if (idx >= static_cast<int64_t>(M) * N) return;
  const int r = static_cast<int>(idx / N);
  const int o = static_cast<int>(idx % N);
  const T* wr = w + static_cast<size_t>(o) * K;
  const T* xr = x + static_cast<size_t>(r) * K;

  float acc = 0.f;
  for (int k = threadIdx.x; k < K; k += blockDim.x) {
    acc += CxScalar<T>::to_float(xr[k]) * CxScalar<T>::to_float(wr[k]);
  }

  __shared__ float red[256];
  red[threadIdx.x] = acc;
  __syncthreads();
  for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
    if (threadIdx.x < off) red[threadIdx.x] += red[threadIdx.x + off];
    __syncthreads();
  }
  if (threadIdx.x == 0) y[static_cast<size_t>(r) * N + o] = red[0];
}
