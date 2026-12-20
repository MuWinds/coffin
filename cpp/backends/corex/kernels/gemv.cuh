// Coffin.cpp -- nk GEMV kernels (port of gemv.cuh).
//
// W8A16 int8-nk and dense fp32 projections. Weight layout [N, K] row-major,
// matching the C++ LinearWeight QWeight / dense layouts. Accumulation fp32.

#pragma once

#include "corex_scalar.h"
#include "corex_i8.h"

#include <cstdint>

// out[n] = (sum_k x[k] * q[n, k]) * scale[n], int8 weights.
template <typename T>
__global__ void gemv_nk_i8_kernel(const int8_t* __restrict__ w, const T* __restrict__ x,
                                  const float* __restrict__ scale, float* __restrict__ y,
                                  int N, int K) {
  const int n = blockIdx.x;
  const int8_t* wr = w + (size_t)n * K;
  float acc = 0.f;
  for (int k = threadIdx.x; k < K; k += blockDim.x) {
    acc += CxScalar<T>::to_float(x[k]) * (float)wr[k];
  }
  // reduce across threads of the block (one row per block)
  __shared__ float red[256];
  red[threadIdx.x] = acc;
  __syncthreads();
  for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
    if (threadIdx.x < off) red[threadIdx.x] += red[threadIdx.x + off];
    __syncthreads();
  }
  if (threadIdx.x == 0) y[n] = red[0] * scale[n];
}

// out[n] = sum_k x[k] * w[n, k], dense fp32 weights.
template <typename T>
__global__ void gemv_nk_dense_kernel(const T* __restrict__ w, const T* __restrict__ x,
                                     float* __restrict__ y, int N, int K) {
  const int n = blockIdx.x;
  const T* wr = w + (size_t)n * K;
  float acc = 0.f;
  for (int k = threadIdx.x; k < K; k += blockDim.x) {
    acc += CxScalar<T>::to_float(x[k]) * CxScalar<T>::to_float(wr[k]);
  }
  __shared__ float red[256];
  red[threadIdx.x] = acc;
  __syncthreads();
  for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
    if (threadIdx.x < off) red[threadIdx.x] += red[threadIdx.x + off];
    __syncthreads();
  }
  if (threadIdx.x == 0) y[n] = red[0];
}
