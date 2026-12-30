// @file seq_gemm.cuh
// @brief 批量 GEMM 回退核：每 warp 覆盖 (BM=8, BN=4) 分块，4 字节合并读 + warp shuffle。
//
// 大 M 且 K 满足 libcublas 32 对齐时由 backend_corex.cpp 直接走 libcublas TN (W8A8
// 39.5 TOPS / f32 12.6 TF)；本核用于小 M (<=8 委托 gemv_nk_i8_fast_kernel) 或非对齐
// 形状回退，相比旧版「每输出标量一个 128 线程块」减少百倍块数与 8x 权重带宽。

#pragma once

#include "corex_scalar.h"
#include "gemv.cuh"

#include <cstdint>

template <int BM, int BN>
__global__ void gemm_seq_i8_tiled_kernel(const int8_t* __restrict__ w,
                                         const float* __restrict__ x,
                                         const float* __restrict__ scale,
                                         float* __restrict__ y,
                                         int M, int N, int K, int aligned4) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int warps_per_block = static_cast<int>(blockDim.x) >> 5;
  const int n0 = (static_cast<int>(blockIdx.x) * warps_per_block + warp) * BN;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  if (n0 >= N || m0 >= M) return;

  const int8_t* wr[BN];
#pragma unroll
  for (int j = 0; j < BN; ++j) {
    const int nn = n0 + j;
    wr[j] = w + static_cast<size_t>(nn < N ? nn : 0) * K;
  }

  float acc[BM][BN];
#pragma unroll
  for (int i = 0; i < BM; ++i) {
#pragma unroll
    for (int j = 0; j < BN; ++j) acc[i][j] = 0.f;
  }

  if (aligned4) {
    constexpr int step = 32 * 4;
    const int steps = K / step;
    for (int s = 0; s < steps; ++s) {
      const int off = s * step + lane * 4;
      alignas(4) int8_t w4[BN][4];
#pragma unroll
      for (int j = 0; j < BN; ++j) {
        *reinterpret_cast<int*>(w4[j]) = *reinterpret_cast<const int*>(wr[j] + off);
      }
#pragma unroll
      for (int i = 0; i < BM; ++i) {
        const int mm = m0 + i;
        const float* xr = x + static_cast<size_t>(mm < M ? mm : 0) * K + off;
        const float x0 = xr[0], x1 = xr[1], x2 = xr[2], x3 = xr[3];
#pragma unroll
        for (int j = 0; j < BN; ++j) {
          acc[i][j] = fmaf(static_cast<float>(w4[j][0]), x0, acc[i][j]);
          acc[i][j] = fmaf(static_cast<float>(w4[j][1]), x1, acc[i][j]);
          acc[i][j] = fmaf(static_cast<float>(w4[j][2]), x2, acc[i][j]);
          acc[i][j] = fmaf(static_cast<float>(w4[j][3]), x3, acc[i][j]);
        }
      }
    }
    for (int k = steps * step + lane; k < K; k += 32) {
#pragma unroll
      for (int i = 0; i < BM; ++i) {
        const int mm = m0 + i;
        const float xv = x[static_cast<size_t>(mm < M ? mm : 0) * K + k];
#pragma unroll
        for (int j = 0; j < BN; ++j) {
          acc[i][j] = fmaf(static_cast<float>(wr[j][k]), xv, acc[i][j]);
        }
      }
    }
  } else {
    for (int k = lane; k < K; k += 32) {
#pragma unroll
      for (int i = 0; i < BM; ++i) {
        const int mm = m0 + i;
        const float xv = x[static_cast<size_t>(mm < M ? mm : 0) * K + k];
#pragma unroll
        for (int j = 0; j < BN; ++j) {
          acc[i][j] = fmaf(static_cast<float>(wr[j][k]), xv, acc[i][j]);
        }
      }
    }
  }

#pragma unroll
  for (int i = 0; i < BM; ++i) {
    const int mm = m0 + i;
#pragma unroll
    for (int j = 0; j < BN; ++j) {
      float v = acc[i][j];
      for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
      const int nn = n0 + j;
      if (lane == 0 && mm < M && nn < N) {
        y[static_cast<size_t>(mm) * N + nn] = v * scale[nn];
      }
    }
  }
}

template <int BM, int BN>
__global__ void gemm_seq_dense_tiled_kernel(const float* __restrict__ w,
                                            const float* __restrict__ x,
                                            float* __restrict__ y,
                                            int M, int N, int K) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int warp = static_cast<int>(threadIdx.x) >> 5;
  const int warps_per_block = static_cast<int>(blockDim.x) >> 5;
  const int n0 = (static_cast<int>(blockIdx.x) * warps_per_block + warp) * BN;
  const int m0 = static_cast<int>(blockIdx.y) * BM;
  if (n0 >= N || m0 >= M) return;

  const float* wr[BN];
#pragma unroll
  for (int j = 0; j < BN; ++j) {
    const int nn = n0 + j;
    wr[j] = w + static_cast<size_t>(nn < N ? nn : 0) * K;
  }

  float acc[BM][BN];
#pragma unroll
  for (int i = 0; i < BM; ++i) {
#pragma unroll
    for (int j = 0; j < BN; ++j) acc[i][j] = 0.f;
  }

  for (int k = lane; k < K; k += 32) {
#pragma unroll
    for (int i = 0; i < BM; ++i) {
      const int mm = m0 + i;
      const float xv = x[static_cast<size_t>(mm < M ? mm : 0) * K + k];
#pragma unroll
      for (int j = 0; j < BN; ++j) {
        acc[i][j] = fmaf(wr[j][k], xv, acc[i][j]);
      }
    }
  }

#pragma unroll
  for (int i = 0; i < BM; ++i) {
    const int mm = m0 + i;
#pragma unroll
    for (int j = 0; j < BN; ++j) {
      float v = acc[i][j];
      for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
      const int nn = n0 + j;
      if (lane == 0 && mm < M && nn < N) {
        y[static_cast<size_t>(mm) * N + nn] = v;
      }
    }
  }
}
