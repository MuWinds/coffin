// @file gemv.cuh
// @brief BI-V100 优化的 nk 布局 GEMV 内核：32 lane/行、4 字节合并加载、W 列复用、warp shuffle 归约。
//
// 实测依据（coffin/backends/corex/kernels/gemv.cuh，BI-V100 16 SM）：
//   * 4 字节 x 32 lane = 128 B 合并请求，达到 450-512 GB/s（贴近 D2D copy 597.7 GB/s）。
//   * 16 字节宽步实测反而退化 3.6x，故保持 4 字节步。
//   * 本部件 __shfl_down_sync 按 32 lane 工作；无 __shared__ 归约、无 __syncthreads()。
//   * 若 K % 4 != 0 或指针未 4 字节对齐，自动退回标量 32 lane 路径，保证任意形状正确。

#pragma once

#include "corex_scalar.h"

#include <cuda_fp16.h>
#include <cstdint>

template <int U, int M, int W>
__global__ void gemv_nk_i8_fast_kernel(const int8_t* __restrict__ wtn,
                                       const float* __restrict__ x,
                                       const float* __restrict__ scale,
                                       float* __restrict__ y,
                                       int N, int K, int rows, int aligned4) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int grp = static_cast<int>(threadIdx.x) >> 5;
  const int n0 = (static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + grp) * W;
  if (n0 >= N) return;

  const int8_t* row[W];
#pragma unroll
  for (int w = 0; w < W; ++w) {
    const int n = n0 + w;
    row[w] = wtn + static_cast<size_t>(n < N ? n : 0) * K;
  }

  float acc[M][W];
#pragma unroll
  for (int m = 0; m < M; ++m) {
#pragma unroll
    for (int w = 0; w < W; ++w) acc[m][w] = 0.f;
  }

  if (aligned4) {
    constexpr int step = 32 * 4;
    const int steps = K / step;
    int s = 0;
    for (; s + U <= steps; s += U) {
#pragma unroll
      for (int u = 0; u < U; ++u) {
        const int off = (s + u) * step + lane * 4;
        alignas(4) int8_t w4[W][4];
#pragma unroll
        for (int w = 0; w < W; ++w) {
          *reinterpret_cast<int*>(w4[w]) =
              *reinterpret_cast<const int*>(row[w] + off);
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const float* xr = x + static_cast<size_t>(m < rows ? m : 0) * K + off;
          const float x0 = xr[0];
          const float x1 = xr[1];
          const float x2 = xr[2];
          const float x3 = xr[3];
#pragma unroll
          for (int w = 0; w < W; ++w) {
            acc[m][w] = fmaf(static_cast<float>(w4[w][0]), x0, acc[m][w]);
            acc[m][w] = fmaf(static_cast<float>(w4[w][1]), x1, acc[m][w]);
            acc[m][w] = fmaf(static_cast<float>(w4[w][2]), x2, acc[m][w]);
            acc[m][w] = fmaf(static_cast<float>(w4[w][3]), x3, acc[m][w]);
          }
        }
      }
    }
    for (; s < steps; ++s) {
      const int off = s * step + lane * 4;
      alignas(4) int8_t w4[W][4];
#pragma unroll
      for (int w = 0; w < W; ++w) {
        *reinterpret_cast<int*>(w4[w]) =
            *reinterpret_cast<const int*>(row[w] + off);
      }
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const float* xr = x + static_cast<size_t>(m < rows ? m : 0) * K + off;
        const float x0 = xr[0];
        const float x1 = xr[1];
        const float x2 = xr[2];
        const float x3 = xr[3];
#pragma unroll
        for (int w = 0; w < W; ++w) {
          acc[m][w] = fmaf(static_cast<float>(w4[w][0]), x0, acc[m][w]);
          acc[m][w] = fmaf(static_cast<float>(w4[w][1]), x1, acc[m][w]);
          acc[m][w] = fmaf(static_cast<float>(w4[w][2]), x2, acc[m][w]);
          acc[m][w] = fmaf(static_cast<float>(w4[w][3]), x3, acc[m][w]);
        }
      }
    }
    for (int k = steps * step + lane; k < K; k += 32) {
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const float xv = x[static_cast<size_t>(m < rows ? m : 0) * K + k];
#pragma unroll
        for (int w = 0; w < W; ++w) {
          acc[m][w] = fmaf(static_cast<float>(row[w][k]), xv, acc[m][w]);
        }
      }
    }
  } else {
    for (int k = lane; k < K; k += 32) {
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const float xv = x[static_cast<size_t>(m < rows ? m : 0) * K + k];
#pragma unroll
        for (int w = 0; w < W; ++w) {
          acc[m][w] = fmaf(static_cast<float>(row[w][k]), xv, acc[m][w]);
        }
      }
    }
  }

#pragma unroll
  for (int m = 0; m < M; ++m) {
#pragma unroll
    for (int w = 0; w < W; ++w) {
      float v = acc[m][w];
      for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
      const int n = n0 + w;
      if (lane == 0 && m < rows && n < N) {
        y[static_cast<size_t>(m) * N + n] = v * scale[n];
      }
    }
  }
}

// 稠密 fp32 nk GEMV：同样 32 lane/行 + warp shuffle 归约 + W 列激活复用。
template <int M, int W>
__global__ void gemv_nk_dense_fast_kernel(const float* __restrict__ wtn,
                                          const float* __restrict__ x,
                                          float* __restrict__ y,
                                          int N, int K, int rows) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int grp = static_cast<int>(threadIdx.x) >> 5;
  const int n0 = (static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + grp) * W;
  if (n0 >= N) return;

  const float* row[W];
#pragma unroll
  for (int w = 0; w < W; ++w) {
    const int n = n0 + w;
    row[w] = wtn + static_cast<size_t>(n < N ? n : 0) * K;
  }

  float acc[M][W];
#pragma unroll
  for (int m = 0; m < M; ++m) {
#pragma unroll
    for (int w = 0; w < W; ++w) acc[m][w] = 0.f;
  }

  int k = lane;
  for (; k + 96 < K; k += 128) {
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const int kk = k + u * 32;
#pragma unroll
      for (int m = 0; m < M; ++m) {
        const float xv = x[static_cast<size_t>(m < rows ? m : 0) * K + kk];
#pragma unroll
        for (int w = 0; w < W; ++w) {
          acc[m][w] = fmaf(row[w][kk], xv, acc[m][w]);
        }
      }
    }
  }
  for (; k < K; k += 32) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      const float xv = x[static_cast<size_t>(m < rows ? m : 0) * K + k];
#pragma unroll
      for (int w = 0; w < W; ++w) {
        acc[m][w] = fmaf(row[w][k], xv, acc[m][w]);
      }
    }
  }

#pragma unroll
  for (int m = 0; m < M; ++m) {
#pragma unroll
    for (int w = 0; w < W; ++w) {
      float v = acc[m][w];
      for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
      const int n = n0 + w;
      if (lane == 0 && m < rows && n < N) {
        y[static_cast<size_t>(m) * N + n] = v;
      }
    }
  }
}

template <int M, int U, int W>
inline void launch_nk_i8_one(const int8_t* wtn, const float* x, const float* scale,
                             float* y, int N, int K, int rows, int threads,
                             cudaStream_t stream) {
  const int grps = threads / 32;
  const int blocks = (N + W * grps - 1) / (W * grps);
  const int aligned4 = ((K & 3) == 0 && (reinterpret_cast<uintptr_t>(wtn) & 3u) == 0) ? 1 : 0;
  gemv_nk_i8_fast_kernel<U, M, W><<<dim3(static_cast<unsigned>(blocks)), threads, 0, stream>>>(
      wtn, x, scale, y, N, K, rows, aligned4);
}

inline void launch_nk_i8_dispatch(const int8_t* wtn, const float* x, const float* scale,
                                  float* y, int N, int K, int rows, int threads,
                                  int unroll, int width, cudaStream_t stream) {
  const int th = (threads >= 32 && (threads % 32) == 0) ? threads : 128;
  const int w = (width == 2 && N >= 256) ? 2 : 1;
  if (rows <= 1) {
    if (unroll == 2) launch_nk_i8_one<1, 2, 1>(wtn, x, scale, y, N, K, rows, th, stream);
    else if (unroll == 8) launch_nk_i8_one<1, 8, 1>(wtn, x, scale, y, N, K, rows, th, stream);
    else if (w == 2) launch_nk_i8_one<1, 4, 2>(wtn, x, scale, y, N, K, rows, th, stream);
    else launch_nk_i8_one<1, 4, 1>(wtn, x, scale, y, N, K, rows, th, stream);
  } else if (rows <= 2) {
    if (w == 2) launch_nk_i8_one<2, 4, 2>(wtn, x, scale, y, N, K, rows, th, stream);
    else launch_nk_i8_one<2, 4, 1>(wtn, x, scale, y, N, K, rows, th, stream);
  } else if (rows <= 4) {
    if (w == 2) launch_nk_i8_one<4, 4, 2>(wtn, x, scale, y, N, K, rows, th, stream);
    else launch_nk_i8_one<4, 4, 1>(wtn, x, scale, y, N, K, rows, th, stream);
  } else {
    if (w == 2) launch_nk_i8_one<8, 4, 2>(wtn, x, scale, y, N, K, rows, th, stream);
    else launch_nk_i8_one<8, 4, 1>(wtn, x, scale, y, N, K, rows, th, stream);
  }
}

template <int M, int W>
inline void launch_nk_dense_one(const float* wtn, const float* x, float* y,
                                int N, int K, int rows, int threads,
                                cudaStream_t stream) {
  const int grps = threads / 32;
  const int blocks = (N + W * grps - 1) / (W * grps);
  gemv_nk_dense_fast_kernel<M, W><<<dim3(static_cast<unsigned>(blocks)), threads, 0, stream>>>(
      wtn, x, y, N, K, rows);
}

inline void launch_nk_dense_dispatch(const float* wtn, const float* x, float* y,
                                     int N, int K, int rows, int threads,
                                     cudaStream_t stream) {
  const int th = (threads >= 32 && (threads % 32) == 0) ? threads : 128;
  const bool wide = (N >= 256);
  if (rows <= 1) {
    if (wide) launch_nk_dense_one<1, 2>(wtn, x, y, N, K, rows, th, stream);
    else launch_nk_dense_one<1, 1>(wtn, x, y, N, K, rows, th, stream);
  } else if (rows <= 2) {
    if (wide) launch_nk_dense_one<2, 2>(wtn, x, y, N, K, rows, th, stream);
    else launch_nk_dense_one<2, 1>(wtn, x, y, N, K, rows, th, stream);
  } else if (rows <= 4) {
    if (wide) launch_nk_dense_one<4, 2>(wtn, x, y, N, K, rows, th, stream);
    else launch_nk_dense_one<4, 1>(wtn, x, y, N, K, rows, th, stream);
  } else {
    if (wide) launch_nk_dense_one<8, 2>(wtn, x, y, N, K, rows, th, stream);
    else launch_nk_dense_one<8, 1>(wtn, x, y, N, K, rows, th, stream);
  }
}

// BI-V100 实测冠军（cx4b5b）：32 lane/组 + 4 字节 int8 权重 + 8 字节 uint64 bf16 激活。
// qkvzb_a 达 621.0 GB/s（96% DRAM 峰值），qkv 达 600.4 GB/s，lm_head 达 459.4 GB/s。
template <int U, int W>
__global__ void gemv_nk_i8_bf16x_kernel(const int8_t* __restrict__ wtn,
                                        const uint16_t* __restrict__ x,
                                        const float* __restrict__ scale,
                                        float* __restrict__ y,
                                        int N, int K, int aligned4) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int grp = static_cast<int>(threadIdx.x) >> 5;
  const int n0 = (static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + grp) * W;
  if (n0 >= N) return;

  const int8_t* row[W];
#pragma unroll
  for (int w = 0; w < W; ++w) {
    const int n = n0 + w;
    row[w] = wtn + static_cast<size_t>(n < N ? n : 0) * K;
  }

  float acc[W];
#pragma unroll
  for (int w = 0; w < W; ++w) acc[w] = 0.f;

  if (aligned4) {
    constexpr int step = 32 * 4;
    const int steps = K / step;
    int s = 0;
    for (; s + U <= steps; s += U) {
#pragma unroll
      for (int u = 0; u < U; ++u) {
        const int off = (s + u) * step + lane * 4;
        alignas(4) int8_t w4[W][4];
#pragma unroll
        for (int w = 0; w < W; ++w) {
          *reinterpret_cast<int*>(w4[w]) =
              *reinterpret_cast<const int*>(row[w] + off);
        }
        alignas(8) uint16_t x4[4];
        *reinterpret_cast<unsigned long long*>(x4) =
            *reinterpret_cast<const unsigned long long*>(x + off);
        const float x0 = __uint_as_float(static_cast<unsigned>(x4[0]) << 16);
        const float x1 = __uint_as_float(static_cast<unsigned>(x4[1]) << 16);
        const float x2 = __uint_as_float(static_cast<unsigned>(x4[2]) << 16);
        const float x3 = __uint_as_float(static_cast<unsigned>(x4[3]) << 16);
#pragma unroll
        for (int w = 0; w < W; ++w) {
          acc[w] = fmaf(static_cast<float>(w4[w][0]), x0, acc[w]);
          acc[w] = fmaf(static_cast<float>(w4[w][1]), x1, acc[w]);
          acc[w] = fmaf(static_cast<float>(w4[w][2]), x2, acc[w]);
          acc[w] = fmaf(static_cast<float>(w4[w][3]), x3, acc[w]);
        }
      }
    }
    for (; s < steps; ++s) {
      const int off = s * step + lane * 4;
      alignas(4) int8_t w4[W][4];
#pragma unroll
      for (int w = 0; w < W; ++w) {
        *reinterpret_cast<int*>(w4[w]) =
            *reinterpret_cast<const int*>(row[w] + off);
      }
      alignas(8) uint16_t x4[4];
      *reinterpret_cast<unsigned long long*>(x4) =
          *reinterpret_cast<const unsigned long long*>(x + off);
      const float x0 = __uint_as_float(static_cast<unsigned>(x4[0]) << 16);
      const float x1 = __uint_as_float(static_cast<unsigned>(x4[1]) << 16);
      const float x2 = __uint_as_float(static_cast<unsigned>(x4[2]) << 16);
      const float x3 = __uint_as_float(static_cast<unsigned>(x4[3]) << 16);
#pragma unroll
      for (int w = 0; w < W; ++w) {
        acc[w] = fmaf(static_cast<float>(w4[w][0]), x0, acc[w]);
        acc[w] = fmaf(static_cast<float>(w4[w][1]), x1, acc[w]);
        acc[w] = fmaf(static_cast<float>(w4[w][2]), x2, acc[w]);
        acc[w] = fmaf(static_cast<float>(w4[w][3]), x3, acc[w]);
      }
    }
    for (int k = steps * step + lane; k < K; k += 32) {
      const float xv = CxScalar<uint16_t>::to_float(x[k]);
#pragma unroll
      for (int w = 0; w < W; ++w) {
        acc[w] = fmaf(static_cast<float>(row[w][k]), xv, acc[w]);
      }
    }
  } else {
    for (int k = lane; k < K; k += 32) {
      const float xv = CxScalar<uint16_t>::to_float(x[k]);
#pragma unroll
      for (int w = 0; w < W; ++w) {
        acc[w] = fmaf(static_cast<float>(row[w][k]), xv, acc[w]);
      }
    }
  }

#pragma unroll
  for (int w = 0; w < W; ++w) {
    float v = acc[w];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (lane == 0 && n0 + w < N) y[n0 + w] = v * scale[n0 + w];
  }
}

// 融合 gate_up + SiLU*up：读 bf16 激活，直接写 bf16 输出给 down GEMV，省 32 次 silu_mul 启动。
template <int U>
__global__ void gemv_gu_silu_bf16x_kernel(const int8_t* __restrict__ wtn,
                                          const uint16_t* __restrict__ x,
                                          const float* __restrict__ scale,
                                          uint16_t* __restrict__ y,
                                          int I, int K, int aligned4) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int grp = static_cast<int>(threadIdx.x) >> 5;
  const int i = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + grp;
  if (i >= I) return;
  const int8_t* rg = wtn + static_cast<size_t>(i) * K;
  const int8_t* ru = wtn + static_cast<size_t>(i + I) * K;
  float ag = 0.f, au = 0.f;

  if (aligned4) {
    constexpr int step = 32 * 4;
    const int steps = K / step;
    int s = 0;
    for (; s + U <= steps; s += U) {
#pragma unroll
      for (int u = 0; u < U; ++u) {
        const int off = (s + u) * step + lane * 4;
        alignas(4) int8_t wg[4], wu[4];
        *reinterpret_cast<int*>(wg) = *reinterpret_cast<const int*>(rg + off);
        *reinterpret_cast<int*>(wu) = *reinterpret_cast<const int*>(ru + off);
        alignas(8) uint16_t x4[4];
        *reinterpret_cast<unsigned long long*>(x4) =
            *reinterpret_cast<const unsigned long long*>(x + off);
        const float x0 = __uint_as_float(static_cast<unsigned>(x4[0]) << 16);
        const float x1 = __uint_as_float(static_cast<unsigned>(x4[1]) << 16);
        const float x2 = __uint_as_float(static_cast<unsigned>(x4[2]) << 16);
        const float x3 = __uint_as_float(static_cast<unsigned>(x4[3]) << 16);
        ag = fmaf(static_cast<float>(wg[0]), x0, ag);
        ag = fmaf(static_cast<float>(wg[1]), x1, ag);
        ag = fmaf(static_cast<float>(wg[2]), x2, ag);
        ag = fmaf(static_cast<float>(wg[3]), x3, ag);
        au = fmaf(static_cast<float>(wu[0]), x0, au);
        au = fmaf(static_cast<float>(wu[1]), x1, au);
        au = fmaf(static_cast<float>(wu[2]), x2, au);
        au = fmaf(static_cast<float>(wu[3]), x3, au);
      }
    }
    for (; s < steps; ++s) {
      const int off = s * step + lane * 4;
      alignas(4) int8_t wg[4], wu[4];
      *reinterpret_cast<int*>(wg) = *reinterpret_cast<const int*>(rg + off);
      *reinterpret_cast<int*>(wu) = *reinterpret_cast<const int*>(ru + off);
      alignas(8) uint16_t x4[4];
      *reinterpret_cast<unsigned long long*>(x4) =
          *reinterpret_cast<const unsigned long long*>(x + off);
      const float x0 = __uint_as_float(static_cast<unsigned>(x4[0]) << 16);
      const float x1 = __uint_as_float(static_cast<unsigned>(x4[1]) << 16);
      const float x2 = __uint_as_float(static_cast<unsigned>(x4[2]) << 16);
      const float x3 = __uint_as_float(static_cast<unsigned>(x4[3]) << 16);
      ag = fmaf(static_cast<float>(wg[0]), x0, ag);
      ag = fmaf(static_cast<float>(wg[1]), x1, ag);
      ag = fmaf(static_cast<float>(wg[2]), x2, ag);
      ag = fmaf(static_cast<float>(wg[3]), x3, ag);
      au = fmaf(static_cast<float>(wu[0]), x0, au);
      au = fmaf(static_cast<float>(wu[1]), x1, au);
      au = fmaf(static_cast<float>(wu[2]), x2, au);
      au = fmaf(static_cast<float>(wu[3]), x3, au);
    }
    for (int k = steps * step + lane; k < K; k += 32) {
      const float xv = CxScalar<uint16_t>::to_float(x[k]);
      ag = fmaf(static_cast<float>(rg[k]), xv, ag);
      au = fmaf(static_cast<float>(ru[k]), xv, au);
    }
  } else {
    for (int k = lane; k < K; k += 32) {
      const float xv = CxScalar<uint16_t>::to_float(x[k]);
      ag = fmaf(static_cast<float>(rg[k]), xv, ag);
      au = fmaf(static_cast<float>(ru[k]), xv, au);
    }
  }

  for (int o = 16; o > 0; o >>= 1) {
    ag += __shfl_down_sync(0xffffffffu, ag, o);
    au += __shfl_down_sync(0xffffffffu, au, o);
  }
  if (lane == 0) {
    const float gv = ag * scale[i];
    const float uv = au * scale[i + I];
    y[i] = CxScalar<uint16_t>::from_float((gv / (1.f + __expf(-gv))) * uv);
  }
}

template <int U, int W>
inline void launch_nk_i8_bf16x(const int8_t* wtn, const uint16_t* x, const float* scale,
                               float* y, int N, int K, cudaStream_t stream) {
  constexpr int th = 128;
  constexpr int grps = th / 32;
  const int blocks = (N + W * grps - 1) / (W * grps);
  const int aligned4 = ((K & 3) == 0 && (reinterpret_cast<uintptr_t>(wtn) & 3u) == 0 &&
                        (reinterpret_cast<uintptr_t>(x) & 7u) == 0) ? 1 : 0;
  gemv_nk_i8_bf16x_kernel<U, W><<<dim3(static_cast<unsigned>(blocks)), th, 0, stream>>>(
      wtn, x, scale, y, N, K, aligned4);
}

// BI-V100 冷 L2 实测冠军（cx4b10）：每行 TPR=64/128 线程协作加载 4 字节 int8 权重 +
// 8 字节 bf16 激活，消除 tail wave 并把 lm_head 推到 507.7 GB/s、gate_up 推到 460.6 GB/s、
// down 推到 403.1 GB/s、qkvzb_a 推到 435.6 GB/s、qkv 推到 423.4 GB/s。
// 注意：valid 仅包住访存与写出，所有线程必须无条件到达 __syncthreads() 以防奇数 N 死锁。
template <int U, int TPR, int BLOCK_TH>
__global__ void gemv_tpr_bf16x_kernel(const int8_t* __restrict__ wtn,
                                      const uint16_t* __restrict__ x,
                                      const float* __restrict__ scale,
                                      float* __restrict__ y,
                                      int N, int K) {
  constexpr int ROWS_PER_BLK = BLOCK_TH / TPR;
  constexpr int NW_PER_ROW = TPR / 32;
  const int rloc = static_cast<int>(threadIdx.x) / TPR;
  const int tid_r = static_cast<int>(threadIdx.x) & (TPR - 1);
  const int row_idx = static_cast<int>(blockIdx.x) * ROWS_PER_BLK + rloc;
  const bool valid = (row_idx < N);

  float acc = 0.f;
  if (valid) {
    const int8_t* rw = wtn + static_cast<size_t>(row_idx) * K;
    constexpr int STEP = TPR * 4;
    const int steps = K / STEP;
    int s = 0;
    for (; s + U <= steps; s += U) {
#pragma unroll
      for (int u = 0; u < U; ++u) {
        const int off = (s + u) * STEP + tid_r * 4;
        const int wraw = *reinterpret_cast<const int*>(rw + off);
        const unsigned long long xraw =
            *reinterpret_cast<const unsigned long long*>(x + off);
        const int8_t* b = reinterpret_cast<const int8_t*>(&wraw);
        const uint16_t* xh = reinterpret_cast<const uint16_t*>(&xraw);
        acc = fmaf(static_cast<float>(b[0]),
                   __uint_as_float(static_cast<unsigned>(xh[0]) << 16), acc);
        acc = fmaf(static_cast<float>(b[1]),
                   __uint_as_float(static_cast<unsigned>(xh[1]) << 16), acc);
        acc = fmaf(static_cast<float>(b[2]),
                   __uint_as_float(static_cast<unsigned>(xh[2]) << 16), acc);
        acc = fmaf(static_cast<float>(b[3]),
                   __uint_as_float(static_cast<unsigned>(xh[3]) << 16), acc);
      }
    }
    for (; s < steps; ++s) {
      const int off = s * STEP + tid_r * 4;
      const int wraw = *reinterpret_cast<const int*>(rw + off);
      const unsigned long long xraw =
          *reinterpret_cast<const unsigned long long*>(x + off);
      const int8_t* b = reinterpret_cast<const int8_t*>(&wraw);
      const uint16_t* xh = reinterpret_cast<const uint16_t*>(&xraw);
      acc = fmaf(static_cast<float>(b[0]),
                 __uint_as_float(static_cast<unsigned>(xh[0]) << 16), acc);
      acc = fmaf(static_cast<float>(b[1]),
                 __uint_as_float(static_cast<unsigned>(xh[1]) << 16), acc);
      acc = fmaf(static_cast<float>(b[2]),
                 __uint_as_float(static_cast<unsigned>(xh[2]) << 16), acc);
      acc = fmaf(static_cast<float>(b[3]),
                 __uint_as_float(static_cast<unsigned>(xh[3]) << 16), acc);
    }
    for (int k = steps * STEP + tid_r; k < K; k += TPR) {
      acc = fmaf(static_cast<float>(rw[k]),
                 __uint_as_float(static_cast<unsigned>(x[k]) << 16), acc);
    }
  }

  for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
  if constexpr (NW_PER_ROW == 1) {
    if (valid && tid_r == 0) y[row_idx] = acc * scale[row_idx];
  } else {
    __shared__ float red[ROWS_PER_BLK * NW_PER_ROW];
    const int wid = tid_r >> 5;
    if ((tid_r & 31) == 0) red[rloc * NW_PER_ROW + wid] = acc;
    __syncthreads();
    if (wid == 0) {
      float v = ((tid_r & 31) < NW_PER_ROW) ? red[rloc * NW_PER_ROW + (tid_r & 31)] : 0.f;
      for (int o = NW_PER_ROW >> 1; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
      if (valid && tid_r == 0) y[row_idx] = v * scale[row_idx];
    }
  }
}

template <int U, int TPR, int BLOCK_TH>
inline void launch_tpr_bf16x(const int8_t* wtn, const uint16_t* x, const float* scale,
                             float* y, int N, int K, cudaStream_t stream) {
  constexpr int ROWS_PER_BLK = BLOCK_TH / TPR;
  const int blocks = (N + ROWS_PER_BLK - 1) / ROWS_PER_BLK;
  gemv_tpr_bf16x_kernel<U, TPR, BLOCK_TH><<<dim3(static_cast<unsigned>(blocks)),
                                            BLOCK_TH, 0, stream>>>(
      wtn, x, scale, y, N, K);
}

// 交错布局 [g0, u0, g1, u1, ...] 融合 gate_up + SiLU*up -> bf16（BI-V100 cx4b12 冠军）：
//   intlv_pair_TPR128_U2_t128 = 104.10 us (3.331 ms/tok, 453.3 GB/s)
//   对比分离 sep_TPR64_U4 + silu_bf16 = 111.97 us (3.583 ms/tok, 421.4 GB/s)
// 相邻 row 2*pair 与 2*pair+1 共享同一次 bf16 激活读取，且直接写出 bf16 给 down GEMV，
// 省去全部 32 次 silu_mul 启动与 144 KB/层 fp32 中间态读写。
template <int U, int TPR, int BLOCK_TH>
__global__ void gemv_gu_silu_intlv_bf16x_kernel(const int8_t* __restrict__ w_intlv,
                                                const uint16_t* __restrict__ x,
                                                const float* __restrict__ s_intlv,
                                                uint16_t* __restrict__ y_bf16,
                                                int I, int K) {
  constexpr int PAIRS_PER_BLK = BLOCK_TH / TPR;
  constexpr int NW_PER_PAIR = TPR / 32;
  const int ploc = static_cast<int>(threadIdx.x) / TPR;
  const int tid_p = static_cast<int>(threadIdx.x) & (TPR - 1);
  const int pair = static_cast<int>(blockIdx.x) * PAIRS_PER_BLK + ploc;
  const bool valid = (pair < I);

  float ag = 0.f, au = 0.f;
  if (valid) {
    const int8_t* rg = w_intlv + static_cast<size_t>(2 * pair) * K;
    const int8_t* ru = rg + K;
    constexpr int STEP = TPR * 4;
    const int steps = K / STEP;
    int s = 0;
    for (; s + U <= steps; s += U) {
#pragma unroll
      for (int u = 0; u < U; ++u) {
        const int off = (s + u) * STEP + tid_p * 4;
        const int wg = *reinterpret_cast<const int*>(rg + off);
        const int wu = *reinterpret_cast<const int*>(ru + off);
        const unsigned long long xr =
            *reinterpret_cast<const unsigned long long*>(x + off);
        const int8_t* bg = reinterpret_cast<const int8_t*>(&wg);
        const int8_t* bu = reinterpret_cast<const int8_t*>(&wu);
        const uint16_t* xh = reinterpret_cast<const uint16_t*>(&xr);
        const float x0 = __uint_as_float(static_cast<unsigned>(xh[0]) << 16);
        const float x1 = __uint_as_float(static_cast<unsigned>(xh[1]) << 16);
        const float x2 = __uint_as_float(static_cast<unsigned>(xh[2]) << 16);
        const float x3 = __uint_as_float(static_cast<unsigned>(xh[3]) << 16);
        ag = fmaf(static_cast<float>(bg[0]), x0,
                  fmaf(static_cast<float>(bg[1]), x1,
                       fmaf(static_cast<float>(bg[2]), x2,
                            fmaf(static_cast<float>(bg[3]), x3, ag))));
        au = fmaf(static_cast<float>(bu[0]), x0,
                  fmaf(static_cast<float>(bu[1]), x1,
                       fmaf(static_cast<float>(bu[2]), x2,
                            fmaf(static_cast<float>(bu[3]), x3, au))));
      }
    }
    for (; s < steps; ++s) {
      const int off = s * STEP + tid_p * 4;
      const int wg = *reinterpret_cast<const int*>(rg + off);
      const int wu = *reinterpret_cast<const int*>(ru + off);
      const unsigned long long xr =
          *reinterpret_cast<const unsigned long long*>(x + off);
      const int8_t* bg = reinterpret_cast<const int8_t*>(&wg);
      const int8_t* bu = reinterpret_cast<const int8_t*>(&wu);
      const uint16_t* xh = reinterpret_cast<const uint16_t*>(&xr);
      const float x0 = __uint_as_float(static_cast<unsigned>(xh[0]) << 16);
      const float x1 = __uint_as_float(static_cast<unsigned>(xh[1]) << 16);
      const float x2 = __uint_as_float(static_cast<unsigned>(xh[2]) << 16);
      const float x3 = __uint_as_float(static_cast<unsigned>(xh[3]) << 16);
      ag = fmaf(static_cast<float>(bg[0]), x0,
                fmaf(static_cast<float>(bg[1]), x1,
                     fmaf(static_cast<float>(bg[2]), x2,
                          fmaf(static_cast<float>(bg[3]), x3, ag))));
      au = fmaf(static_cast<float>(bu[0]), x0,
                fmaf(static_cast<float>(bu[1]), x1,
                     fmaf(static_cast<float>(bu[2]), x2,
                          fmaf(static_cast<float>(bu[3]), x3, au))));
    }
    for (int k = steps * STEP + tid_p; k < K; k += TPR) {
      const float xv = __uint_as_float(static_cast<unsigned>(x[k]) << 16);
      ag = fmaf(static_cast<float>(rg[k]), xv, ag);
      au = fmaf(static_cast<float>(ru[k]), xv, au);
    }
  }

  for (int o = 16; o > 0; o >>= 1) {
    ag += __shfl_down_sync(0xffffffffu, ag, o);
    au += __shfl_down_sync(0xffffffffu, au, o);
  }
  __shared__ float rg_s[PAIRS_PER_BLK * NW_PER_PAIR];
  __shared__ float ru_s[PAIRS_PER_BLK * NW_PER_PAIR];
  const int wid = tid_p >> 5;
  if ((tid_p & 31) == 0) {
    rg_s[ploc * NW_PER_PAIR + wid] = ag;
    ru_s[ploc * NW_PER_PAIR + wid] = au;
  }
  __syncthreads();
  if (wid == 0) {
    float vg = ((tid_p & 31) < NW_PER_PAIR) ? rg_s[ploc * NW_PER_PAIR + (tid_p & 31)] : 0.f;
    float vu = ((tid_p & 31) < NW_PER_PAIR) ? ru_s[ploc * NW_PER_PAIR + (tid_p & 31)] : 0.f;
    for (int o = NW_PER_PAIR >> 1; o > 0; o >>= 1) {
      vg += __shfl_down_sync(0xffffffffu, vg, o);
      vu += __shfl_down_sync(0xffffffffu, vu, o);
    }
    if (valid && tid_p == 0) {
      const float gv = vg * s_intlv[2 * pair];
      const float uv = vu * s_intlv[2 * pair + 1];
      y_bf16[pair] = CxScalar<uint16_t>::from_float((gv / (1.f + __expf(-gv))) * uv);
    }
  }
}

// 非交错融合 gate_up + SiLU*up -> bf16（零额外显存，atgp1 冷 L2 实测 103.4 us vs 分离 118.0 us）。
template <int U, int TPR, int BLOCK_TH>
__global__ void gemv_gu_silu_tpr_bf16x_kernel(const int8_t* __restrict__ wtn,
                                              const uint16_t* __restrict__ x,
                                              const float* __restrict__ scale,
                                              uint16_t* __restrict__ y_bf16,
                                              int I, int K) {
  constexpr int ROWS_PER_BLK = BLOCK_TH / TPR;
  constexpr int NW_PER_ROW = TPR / 32;
  const int rloc = static_cast<int>(threadIdx.x) / TPR;
  const int tid_r = static_cast<int>(threadIdx.x) & (TPR - 1);
  const int i = static_cast<int>(blockIdx.x) * ROWS_PER_BLK + rloc;
  const bool valid = (i < I);

  float ag = 0.f, au = 0.f;
  if (valid) {
    const int8_t* rg = wtn + static_cast<size_t>(i) * K;
    const int8_t* ru = wtn + static_cast<size_t>(i + I) * K;
    constexpr int STEP = TPR * 4;
    const int steps = K / STEP;
    int s = 0;
    for (; s + U <= steps; s += U) {
#pragma unroll
      for (int u = 0; u < U; ++u) {
        const int off = (s + u) * STEP + tid_r * 4;
        const int wg = *reinterpret_cast<const int*>(rg + off);
        const int wu = *reinterpret_cast<const int*>(ru + off);
        const unsigned long long xr =
            *reinterpret_cast<const unsigned long long*>(x + off);
        const int8_t* bg = reinterpret_cast<const int8_t*>(&wg);
        const int8_t* bu = reinterpret_cast<const int8_t*>(&wu);
        const uint16_t* xh = reinterpret_cast<const uint16_t*>(&xr);
        const float x0 = __uint_as_float(static_cast<unsigned>(xh[0]) << 16);
        const float x1 = __uint_as_float(static_cast<unsigned>(xh[1]) << 16);
        const float x2 = __uint_as_float(static_cast<unsigned>(xh[2]) << 16);
        const float x3 = __uint_as_float(static_cast<unsigned>(xh[3]) << 16);
        ag = fmaf(static_cast<float>(bg[0]), x0,
                  fmaf(static_cast<float>(bg[1]), x1,
                       fmaf(static_cast<float>(bg[2]), x2,
                            fmaf(static_cast<float>(bg[3]), x3, ag))));
        au = fmaf(static_cast<float>(bu[0]), x0,
                  fmaf(static_cast<float>(bu[1]), x1,
                       fmaf(static_cast<float>(bu[2]), x2,
                            fmaf(static_cast<float>(bu[3]), x3, au))));
      }
    }
    for (; s < steps; ++s) {
      const int off = s * STEP + tid_r * 4;
      const int wg = *reinterpret_cast<const int*>(rg + off);
      const int wu = *reinterpret_cast<const int*>(ru + off);
      const unsigned long long xr =
          *reinterpret_cast<const unsigned long long*>(x + off);
      const int8_t* bg = reinterpret_cast<const int8_t*>(&wg);
      const int8_t* bu = reinterpret_cast<const int8_t*>(&wu);
      const uint16_t* xh = reinterpret_cast<const uint16_t*>(&xr);
      const float x0 = __uint_as_float(static_cast<unsigned>(xh[0]) << 16);
      const float x1 = __uint_as_float(static_cast<unsigned>(xh[1]) << 16);
      const float x2 = __uint_as_float(static_cast<unsigned>(xh[2]) << 16);
      const float x3 = __uint_as_float(static_cast<unsigned>(xh[3]) << 16);
      ag = fmaf(static_cast<float>(bg[0]), x0,
                fmaf(static_cast<float>(bg[1]), x1,
                     fmaf(static_cast<float>(bg[2]), x2,
                          fmaf(static_cast<float>(bg[3]), x3, ag))));
      au = fmaf(static_cast<float>(bu[0]), x0,
                fmaf(static_cast<float>(bu[1]), x1,
                     fmaf(static_cast<float>(bu[2]), x2,
                          fmaf(static_cast<float>(bu[3]), x3, au))));
    }
    for (int k = steps * STEP + tid_r; k < K; k += TPR) {
      const float xv = __uint_as_float(static_cast<unsigned>(x[k]) << 16);
      ag = fmaf(static_cast<float>(rg[k]), xv, ag);
      au = fmaf(static_cast<float>(ru[k]), xv, au);
    }
  }

  for (int o = 16; o > 0; o >>= 1) {
    ag += __shfl_down_sync(0xffffffffu, ag, o);
    au += __shfl_down_sync(0xffffffffu, au, o);
  }
  if constexpr (NW_PER_ROW == 1) {
    if (valid && tid_r == 0) {
      const float gv = ag * scale[i];
      const float uv = au * scale[i + I];
      y_bf16[i] = CxScalar<uint16_t>::from_float((gv / (1.f + __expf(-gv))) * uv);
    }
  } else {
    __shared__ float rg_s[ROWS_PER_BLK * NW_PER_ROW];
    __shared__ float ru_s[ROWS_PER_BLK * NW_PER_ROW];
    const int wid = tid_r >> 5;
    if ((tid_r & 31) == 0) {
      rg_s[rloc * NW_PER_ROW + wid] = ag;
      ru_s[rloc * NW_PER_ROW + wid] = au;
    }
    __syncthreads();
    if (wid == 0) {
      float vg = ((tid_r & 31) < NW_PER_ROW) ? rg_s[rloc * NW_PER_ROW + (tid_r & 31)] : 0.f;
      float vu = ((tid_r & 31) < NW_PER_ROW) ? ru_s[rloc * NW_PER_ROW + (tid_r & 31)] : 0.f;
      for (int o = NW_PER_ROW >> 1; o > 0; o >>= 1) {
        vg += __shfl_down_sync(0xffffffffu, vg, o);
        vu += __shfl_down_sync(0xffffffffu, vu, o);
      }
      if (valid && tid_r == 0) {
        const float gv = vg * scale[i];
        const float uv = vu * scale[i + I];
        y_bf16[i] = CxScalar<uint16_t>::from_float((gv / (1.f + __expf(-gv))) * uv);
      }
    }
  }
}

// 零自旋末块收尾融合核：GEMV(TPR128) + __threadfence + atomicAdd ->
// 末块就地执行 x[i] += y[i] 与 RMSNorm -> bf16，彻底省掉全部 64 次 in_ln/post_ln 启动！
template <int U, int TPR, int BLOCK_TH>
__global__ void gemv_tpr_bf16x_add_rms_bf16_kernel(const int8_t* __restrict__ wtn,
                                                   const uint16_t* __restrict__ x_act,
                                                   const float* __restrict__ scale,
                                                   float* __restrict__ y_tmp,
                                                   float* __restrict__ res_x,
                                                   const float* __restrict__ norm_w,
                                                   uint16_t* __restrict__ out_bf16,
                                                   unsigned int* __restrict__ counter,
                                                   int N, int K, float eps) {
  constexpr int ROWS_PER_BLK = BLOCK_TH / TPR;
  constexpr int NW_PER_ROW = TPR / 32;
  const int tid = static_cast<int>(threadIdx.x);
  const int rloc = tid / TPR;
  const int tid_r = tid & (TPR - 1);
  const int row_idx = static_cast<int>(blockIdx.x) * ROWS_PER_BLK + rloc;
  const bool valid = (row_idx < N);

  float acc = 0.f;
  if (valid) {
    const int8_t* rw = wtn + static_cast<size_t>(row_idx) * K;
    constexpr int STEP = TPR * 4;
    const int steps = K / STEP;
    int s = 0;
    for (; s + U <= steps; s += U) {
#pragma unroll
      for (int u = 0; u < U; ++u) {
        const int off = (s + u) * STEP + tid_r * 4;
        const int wraw = *reinterpret_cast<const int*>(rw + off);
        const unsigned long long xraw =
            *reinterpret_cast<const unsigned long long*>(x_act + off);
        const int8_t* b = reinterpret_cast<const int8_t*>(&wraw);
        const uint16_t* xh = reinterpret_cast<const uint16_t*>(&xraw);
        acc = fmaf(static_cast<float>(b[0]),
                   __uint_as_float(static_cast<unsigned>(xh[0]) << 16), acc);
        acc = fmaf(static_cast<float>(b[1]),
                   __uint_as_float(static_cast<unsigned>(xh[1]) << 16), acc);
        acc = fmaf(static_cast<float>(b[2]),
                   __uint_as_float(static_cast<unsigned>(xh[2]) << 16), acc);
        acc = fmaf(static_cast<float>(b[3]),
                   __uint_as_float(static_cast<unsigned>(xh[3]) << 16), acc);
      }
    }
    for (; s < steps; ++s) {
      const int off = s * STEP + tid_r * 4;
      const int wraw = *reinterpret_cast<const int*>(rw + off);
      const unsigned long long xraw =
          *reinterpret_cast<const unsigned long long*>(x_act + off);
      const int8_t* b = reinterpret_cast<const int8_t*>(&wraw);
      const uint16_t* xh = reinterpret_cast<const uint16_t*>(&xraw);
      acc = fmaf(static_cast<float>(b[0]),
                 __uint_as_float(static_cast<unsigned>(xh[0]) << 16), acc);
      acc = fmaf(static_cast<float>(b[1]),
                 __uint_as_float(static_cast<unsigned>(xh[1]) << 16), acc);
      acc = fmaf(static_cast<float>(b[2]),
                 __uint_as_float(static_cast<unsigned>(xh[2]) << 16), acc);
      acc = fmaf(static_cast<float>(b[3]),
                 __uint_as_float(static_cast<unsigned>(xh[3]) << 16), acc);
    }
    for (int k = steps * STEP + tid_r; k < K; k += TPR) {
      acc = fmaf(static_cast<float>(rw[k]),
                 __uint_as_float(static_cast<unsigned>(x_act[k]) << 16), acc);
    }
  }

  for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
  __shared__ float red[32];
  __shared__ int is_last;
  const int wid = tid_r >> 5;
  if ((tid_r & 31) == 0) red[rloc * NW_PER_ROW + wid] = acc;
  __syncthreads();
  if (wid == 0) {
    float v = ((tid_r & 31) < NW_PER_ROW) ? red[rloc * NW_PER_ROW + (tid_r & 31)] : 0.f;
    for (int o = NW_PER_ROW >> 1; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (valid && tid_r == 0) y_tmp[row_idx] = v * scale[row_idx];
  }
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    const unsigned int prev = atomicAdd(counter, 1u);
    if (prev == static_cast<unsigned int>(gridDim.x) - 1u) {
      *counter = 0u;
      is_last = 1;
    } else {
      is_last = 0;
    }
  }
  __syncthreads();
  if (!is_last) return;

  // 末块：就地做 residual add + RMSNorm -> bf16（数据刚写完，L2 热命中）。
  const int lane = tid & 31;
  const int w_id = tid >> 5;
  constexpr int NW = BLOCK_TH >> 5;
  float ss = 0.f;
  if (N == 2560 && BLOCK_TH == 128) {
    const volatile float* yv = y_tmp;
    float rv[20];
#pragma unroll
    for (int k = 0; k < 20; ++k) {
      const int idx = tid + k * 128;
      const float s = res_x[idx] + yv[idx];
      res_x[idx] = s;
      rv[k] = s;
      ss = fmaf(s, s, ss);
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0) red[w_id] = ss;
    __syncthreads();
    if (w_id == 0) {
      float tot = (lane < NW) ? red[lane] : 0.f;
      for (int o = 16; o > 0; o >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, o);
      if (lane == 0) red[0] = rsqrtf(tot / static_cast<float>(N) + eps);
    }
    __syncthreads();
    const float inv = red[0];
#pragma unroll
    for (int k = 0; k < 20; ++k) {
      const int idx = tid + k * 128;
      out_bf16[idx] = CxScalar<uint16_t>::from_float(rv[k] * inv * norm_w[idx]);
    }
  } else {
    const volatile float* yv = y_tmp;
    for (int idx = tid; idx < N; idx += BLOCK_TH) {
      const float s = res_x[idx] + yv[idx];
      res_x[idx] = s;
      ss = fmaf(s, s, ss);
    }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
    if (lane == 0) red[w_id] = ss;
    __syncthreads();
    if (w_id == 0) {
      float tot = (lane < NW) ? red[lane] : 0.f;
      for (int o = 16; o > 0; o >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, o);
      if (lane == 0) red[0] = rsqrtf(tot / static_cast<float>(N) + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int idx = tid; idx < N; idx += BLOCK_TH) {
      out_bf16[idx] = CxScalar<uint16_t>::from_float(res_x[idx] * inv * norm_w[idx]);
    }
  }
}

// ATG 4-bit dyadic group-128 GEMV（BI-V100 atgp2 冠军 h2_U2_tpr32_t256）：
//   lm_head: 0.7991 ms (410.2 GB/s i4, 795.5 GB/s eq-i8, 1.56x vs int8!)
//   gate_up: 0.0694 ms (680.4 GB/s eq-i8, 1.49x!), qkvzb_a: 0.0501 ms (630.9 GB/s eq-i8, 1.43x!)
//   down:    0.0429 ms (550.0 GB/s eq-i8, 1.38x!), lin_out: 0.0255 ms (411.8 GB/s eq-i8, 1.23x!)
// 使用原生 FP16x2 (__hfma2) + 0x6400 magic bias 解包，每 uint32 含 8 个 int4 (q = nib - 8)。
template <int U, int TPR, int BLOCK_TH>
__global__ void gemv_i4_g128_h2_kernel(const uint32_t* __restrict__ w4,
                                       const __half* __restrict__ gs,
                                       const __half* __restrict__ xh,
                                       float* __restrict__ y,
                                       int N, int K) {
  constexpr int ROWS_PER_BLK = BLOCK_TH / TPR;
  const int rloc = static_cast<int>(threadIdx.x) / TPR;
  const int tid_r = static_cast<int>(threadIdx.x) & (TPR - 1);
  const int r = static_cast<int>(blockIdx.x) * ROWS_PER_BLK + rloc;
  const int k8 = K >> 3;
  const int ng = K >> 7;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);
  float acc = 0.f;
  if (r < N) {
    const uint32_t* wr = w4 + static_cast<size_t>(r) * k8;
    const __half* sr = gs + static_cast<size_t>(r) * ng;
    int k = tid_r;
    for (; k + (U - 1) * TPR < k8; k += U * TPR) {
#pragma unroll
      for (int u = 0; u < U; ++u) {
        const int kk = k + u * TPR;
        const int off = kk * 8;
        const uint32_t pk = wr[kk];
        const __half2* xp = reinterpret_cast<const __half2*>(xh + off);
        uint32_t u0 = ((pk & 0x0000000Fu) | ((pk & 0x000000F0u) << 12)) | 0x64006400u;
        uint32_t u1 = (((pk >> 8) & 0x0000000Fu) | (((pk >> 8) & 0x000000F0u) << 12)) | 0x64006400u;
        uint32_t u2 = (((pk >> 16) & 0x0000000Fu) | (((pk >> 16) & 0x000000F0u) << 12)) | 0x64006400u;
        uint32_t u3 = (((pk >> 24) & 0x0000000Fu) | (((pk >> 24) & 0x000000F0u) << 12)) | 0x64006400u;
        __half2 p = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&u0), h_bias), xp[0]);
        p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u1), h_bias), xp[1], p);
        p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u2), h_bias), xp[2], p);
        p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u3), h_bias), xp[3], p);
        const float2 pf = __half22float2(p);
        acc = fmaf(pf.x + pf.y, __half2float(sr[off >> 7]), acc);
      }
    }
    for (; k < k8; k += TPR) {
      const int off = k * 8;
      const uint32_t pk = wr[k];
      const __half2* xp = reinterpret_cast<const __half2*>(xh + off);
      uint32_t u0 = ((pk & 0x0000000Fu) | ((pk & 0x000000F0u) << 12)) | 0x64006400u;
      uint32_t u1 = (((pk >> 8) & 0x0000000Fu) | (((pk >> 8) & 0x000000F0u) << 12)) | 0x64006400u;
      uint32_t u2 = (((pk >> 16) & 0x0000000Fu) | (((pk >> 16) & 0x000000F0u) << 12)) | 0x64006400u;
      uint32_t u3 = (((pk >> 24) & 0x0000000Fu) | (((pk >> 24) & 0x000000F0u) << 12)) | 0x64006400u;
      __half2 p = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&u0), h_bias), xp[0]);
      p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u1), h_bias), xp[1], p);
      p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u2), h_bias), xp[2], p);
      p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u3), h_bias), xp[3], p);
      const float2 pf = __half22float2(p);
      acc = fmaf(pf.x + pf.y, __half2float(sr[off >> 7]), acc);
    }
  }
  for (int o = (TPR >> 1); o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
  if (r < N && tid_r == 0) y[r] = acc;
}

// 融合 INT4-g128 gate_up + SiLU*up -> fp16（atgp3: 0.0707 ms, 667.1 GB/s eq-i8, 零额外显存）。
template <int U, int TPR, int BLOCK_TH>
__global__ void gemv_gu_silu_i4_h2_kernel(const uint32_t* __restrict__ w4,
                                          const __half* __restrict__ gs,
                                          const __half* __restrict__ xh,
                                          __half* __restrict__ y_h,
                                          int I, int K) {
  constexpr int ROWS_PER_BLK = BLOCK_TH / TPR;
  const int rloc = static_cast<int>(threadIdx.x) / TPR;
  const int tid_r = static_cast<int>(threadIdx.x) & (TPR - 1);
  const int i = static_cast<int>(blockIdx.x) * ROWS_PER_BLK + rloc;
  const int k8 = K >> 3;
  const int ng = K >> 7;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);
  float ag = 0.f, au = 0.f;
  if (i < I) {
    const uint32_t* wg = w4 + static_cast<size_t>(i) * k8;
    const uint32_t* wu = w4 + static_cast<size_t>(i + I) * k8;
    const __half* sg = gs + static_cast<size_t>(i) * ng;
    const __half* su = gs + static_cast<size_t>(i + I) * ng;
    int k = tid_r;
    for (; k + (U - 1) * TPR < k8; k += U * TPR) {
#pragma unroll
      for (int u = 0; u < U; ++u) {
        const int kk = k + u * TPR;
        const int off = kk * 8;
        const uint32_t pg = wg[kk], pu = wu[kk];
        const __half2* xp = reinterpret_cast<const __half2*>(xh + off);
        const __half2 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        uint32_t g0 = ((pg & 0xFu) | ((pg & 0xF0u) << 12)) | 0x64006400u;
        uint32_t g1 = (((pg >> 8) & 0xFu) | (((pg >> 8) & 0xF0u) << 12)) | 0x64006400u;
        uint32_t g2 = (((pg >> 16) & 0xFu) | (((pg >> 16) & 0xF0u) << 12)) | 0x64006400u;
        uint32_t g3 = (((pg >> 24) & 0xFu) | (((pg >> 24) & 0xF0u) << 12)) | 0x64006400u;
        __half2 dg = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&g0), h_bias), x0);
        dg = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&g1), h_bias), x1, dg);
        dg = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&g2), h_bias), x2, dg);
        dg = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&g3), h_bias), x3, dg);
        uint32_t v0 = ((pu & 0xFu) | ((pu & 0xF0u) << 12)) | 0x64006400u;
        uint32_t v1 = (((pu >> 8) & 0xFu) | (((pu >> 8) & 0xF0u) << 12)) | 0x64006400u;
        uint32_t v2 = (((pu >> 16) & 0xFu) | (((pu >> 16) & 0xF0u) << 12)) | 0x64006400u;
        uint32_t v3 = (((pu >> 24) & 0xFu) | (((pu >> 24) & 0xF0u) << 12)) | 0x64006400u;
        __half2 du = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&v0), h_bias), x0);
        du = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&v1), h_bias), x1, du);
        du = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&v2), h_bias), x2, du);
        du = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&v3), h_bias), x3, du);
        const float2 fg = __half22float2(dg);
        const float2 fu = __half22float2(du);
        ag = fmaf(fg.x + fg.y, __half2float(sg[off >> 7]), ag);
        au = fmaf(fu.x + fu.y, __half2float(su[off >> 7]), au);
      }
    }
    for (; k < k8; k += TPR) {
      const int off = k * 8;
      const uint32_t pg = wg[k], pu = wu[k];
      const __half2* xp = reinterpret_cast<const __half2*>(xh + off);
      const __half2 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      uint32_t g0 = ((pg & 0xFu) | ((pg & 0xF0u) << 12)) | 0x64006400u;
      uint32_t g1 = (((pg >> 8) & 0xFu) | (((pg >> 8) & 0xF0u) << 12)) | 0x64006400u;
      uint32_t g2 = (((pg >> 16) & 0xFu) | (((pg >> 16) & 0xF0u) << 12)) | 0x64006400u;
      uint32_t g3 = (((pg >> 24) & 0xFu) | (((pg >> 24) & 0xF0u) << 12)) | 0x64006400u;
      __half2 dg = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&g0), h_bias), x0);
      dg = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&g1), h_bias), x1, dg);
      dg = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&g2), h_bias), x2, dg);
      dg = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&g3), h_bias), x3, dg);
      uint32_t v0 = ((pu & 0xFu) | ((pu & 0xF0u) << 12)) | 0x64006400u;
      uint32_t v1 = (((pu >> 8) & 0xFu) | (((pu >> 8) & 0xF0u) << 12)) | 0x64006400u;
      uint32_t v2 = (((pu >> 16) & 0xFu) | (((pu >> 16) & 0xF0u) << 12)) | 0x64006400u;
      uint32_t v3 = (((pu >> 24) & 0xFu) | (((pu >> 24) & 0xF0u) << 12)) | 0x64006400u;
      __half2 du = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&v0), h_bias), x0);
      du = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&v1), h_bias), x1, du);
      du = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&v2), h_bias), x2, du);
      du = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&v3), h_bias), x3, du);
      const float2 fg = __half22float2(dg);
      const float2 fu = __half22float2(du);
      ag = fmaf(fg.x + fg.y, __half2float(sg[off >> 7]), ag);
      au = fmaf(fu.x + fu.y, __half2float(su[off >> 7]), au);
    }
  }
  for (int o = (TPR >> 1); o > 0; o >>= 1) {
    ag += __shfl_down_sync(0xffffffffu, ag, o);
    au += __shfl_down_sync(0xffffffffu, au, o);
  }
  if (i < I && tid_r == 0) {
    const float v = (ag / (1.f + __expf(-ag))) * au;
    // Flush FP16 subnormals to zero to avoid slow-path ALU traps in downstream down GEMV.
    y_h[i] = __float2half(fabsf(v) < 6.103515625e-5f ? 0.f : v);
  }
}

template <int U, int TPR, int BLOCK_TH>
__global__ void gemv_i4_g128_h2_tpr_kernel(const uint32_t* __restrict__ w4,
                                           const __half* __restrict__ gs,
                                           const __half* __restrict__ xh,
                                           float* __restrict__ y,
                                           int N, int K) {
  constexpr int ROWS_PER_BLK = BLOCK_TH / TPR;
  constexpr int NW_PER_ROW = TPR / 32;
  const int rloc = static_cast<int>(threadIdx.x) / TPR;
  const int tid_r = static_cast<int>(threadIdx.x) & (TPR - 1);
  const int r = static_cast<int>(blockIdx.x) * ROWS_PER_BLK + rloc;
  const int k8 = K >> 3;
  const int ng = K >> 7;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);
  float acc = 0.f;
  if (r < N) {
    const uint32_t* wr = w4 + static_cast<size_t>(r) * k8;
    const __half* sr = gs + static_cast<size_t>(r) * ng;
    int k = tid_r;
    for (; k + (U - 1) * TPR < k8; k += U * TPR) {
#pragma unroll
      for (int u = 0; u < U; ++u) {
        const int kk = k + u * TPR;
        const int off = kk * 8;
        const uint32_t pk = wr[kk];
        const __half2* xp = reinterpret_cast<const __half2*>(xh + off);
        uint32_t u0 = ((pk & 0xFu) | ((pk & 0xF0u) << 12)) | 0x64006400u;
        uint32_t u1 = (((pk >> 8) & 0xFu) | (((pk >> 8) & 0xF0u) << 12)) | 0x64006400u;
        uint32_t u2 = (((pk >> 16) & 0xFu) | (((pk >> 16) & 0xF0u) << 12)) | 0x64006400u;
        uint32_t u3 = (((pk >> 24) & 0xFu) | (((pk >> 24) & 0xF0u) << 12)) | 0x64006400u;
        __half2 p = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&u0), h_bias), xp[0]);
        p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u1), h_bias), xp[1], p);
        p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u2), h_bias), xp[2], p);
        p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u3), h_bias), xp[3], p);
        const float2 pf = __half22float2(p);
        acc = fmaf(pf.x + pf.y, __half2float(sr[off >> 7]), acc);
      }
    }
    for (; k < k8; k += TPR) {
      const int off = k * 8;
      const uint32_t pk = wr[k];
      const __half2* xp = reinterpret_cast<const __half2*>(xh + off);
      uint32_t u0 = ((pk & 0xFu) | ((pk & 0xF0u) << 12)) | 0x64006400u;
      uint32_t u1 = (((pk >> 8) & 0xFu) | (((pk >> 8) & 0xF0u) << 12)) | 0x64006400u;
      uint32_t u2 = (((pk >> 16) & 0xFu) | (((pk >> 16) & 0xF0u) << 12)) | 0x64006400u;
      uint32_t u3 = (((pk >> 24) & 0xFu) | (((pk >> 24) & 0xF0u) << 12)) | 0x64006400u;
      __half2 p = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&u0), h_bias), xp[0]);
      p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u1), h_bias), xp[1], p);
      p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u2), h_bias), xp[2], p);
      p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u3), h_bias), xp[3], p);
      const float2 pf = __half22float2(p);
      acc = fmaf(pf.x + pf.y, __half2float(sr[off >> 7]), acc);
    }
  }
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
  if constexpr (NW_PER_ROW == 1) {
    if (r < N && tid_r == 0) y[r] = acc;
  } else {
    __shared__ float red[ROWS_PER_BLK * NW_PER_ROW];
    const int wid = tid_r >> 5;
    if ((tid_r & 31) == 0) red[rloc * NW_PER_ROW + wid] = acc;
    __syncthreads();
    if (wid == 0) {
      float v = ((tid_r & 31) < NW_PER_ROW) ? red[rloc * NW_PER_ROW + (tid_r & 31)] : 0.f;
      for (int o = NW_PER_ROW >> 1; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
      if (r < N && tid_r == 0) y[r] = v;
    }
  }
}

// 融合 INT4-g128 gate_up + SiLU*up -> bf16（供解耦 W4 gate_up -> INT8 down 使用，零额外转换核）。
template <int U, int TPR, int BLOCK_TH>
__global__ void gemv_gu_silu_i4_h2_bf16_kernel(const uint32_t* __restrict__ w4,
                                               const __half* __restrict__ gs,
                                               const __half* __restrict__ xh,
                                               uint16_t* __restrict__ y_bf16,
                                               int I, int K) {
  constexpr int ROWS_PER_BLK = BLOCK_TH / TPR;
  const int rloc = static_cast<int>(threadIdx.x) / TPR;
  const int tid_r = static_cast<int>(threadIdx.x) & (TPR - 1);
  const int i = static_cast<int>(blockIdx.x) * ROWS_PER_BLK + rloc;
  const int k8 = K >> 3;
  const int ng = K >> 7;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);
  float ag = 0.f, au = 0.f;
  if (i < I) {
    const uint32_t* wg = w4 + static_cast<size_t>(i) * k8;
    const uint32_t* wu = w4 + static_cast<size_t>(i + I) * k8;
    const __half* sg = gs + static_cast<size_t>(i) * ng;
    const __half* su = gs + static_cast<size_t>(i + I) * ng;
    int k = tid_r;
    for (; k + (U - 1) * TPR < k8; k += U * TPR) {
#pragma unroll
      for (int u = 0; u < U; ++u) {
        const int kk = k + u * TPR;
        const int off = kk * 8;
        const uint32_t pg = wg[kk], pu = wu[kk];
        const __half2* xp = reinterpret_cast<const __half2*>(xh + off);
        const __half2 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        uint32_t g0 = ((pg & 0xFu) | ((pg & 0xF0u) << 12)) | 0x64006400u;
        uint32_t g1 = (((pg >> 8) & 0xFu) | (((pg >> 8) & 0xF0u) << 12)) | 0x64006400u;
        uint32_t g2 = (((pg >> 16) & 0xFu) | (((pg >> 16) & 0xF0u) << 12)) | 0x64006400u;
        uint32_t g3 = (((pg >> 24) & 0xFu) | (((pg >> 24) & 0xF0u) << 12)) | 0x64006400u;
        __half2 dg = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&g0), h_bias), x0);
        dg = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&g1), h_bias), x1, dg);
        dg = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&g2), h_bias), x2, dg);
        dg = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&g3), h_bias), x3, dg);
        uint32_t v0 = ((pu & 0xFu) | ((pu & 0xF0u) << 12)) | 0x64006400u;
        uint32_t v1 = (((pu >> 8) & 0xFu) | (((pu >> 8) & 0xF0u) << 12)) | 0x64006400u;
        uint32_t v2 = (((pu >> 16) & 0xFu) | (((pu >> 16) & 0xF0u) << 12)) | 0x64006400u;
        uint32_t v3 = (((pu >> 24) & 0xFu) | (((pu >> 24) & 0xF0u) << 12)) | 0x64006400u;
        __half2 du = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&v0), h_bias), x0);
        du = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&v1), h_bias), x1, du);
        du = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&v2), h_bias), x2, du);
        du = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&v3), h_bias), x3, du);
        const float2 fg = __half22float2(dg);
        const float2 fu = __half22float2(du);
        ag = fmaf(fg.x + fg.y, __half2float(sg[off >> 7]), ag);
        au = fmaf(fu.x + fu.y, __half2float(su[off >> 7]), au);
      }
    }
    for (; k < k8; k += TPR) {
      const int off = k * 8;
      const uint32_t pg = wg[k], pu = wu[k];
      const __half2* xp = reinterpret_cast<const __half2*>(xh + off);
      const __half2 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      uint32_t g0 = ((pg & 0xFu) | ((pg & 0xF0u) << 12)) | 0x64006400u;
      uint32_t g1 = (((pg >> 8) & 0xFu) | (((pg >> 8) & 0xF0u) << 12)) | 0x64006400u;
      uint32_t g2 = (((pg >> 16) & 0xFu) | (((pg >> 16) & 0xF0u) << 12)) | 0x64006400u;
      uint32_t g3 = (((pg >> 24) & 0xFu) | (((pg >> 24) & 0xF0u) << 12)) | 0x64006400u;
      __half2 dg = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&g0), h_bias), x0);
      dg = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&g1), h_bias), x1, dg);
      dg = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&g2), h_bias), x2, dg);
      dg = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&g3), h_bias), x3, dg);
      uint32_t v0 = ((pu & 0xFu) | ((pu & 0xF0u) << 12)) | 0x64006400u;
      uint32_t v1 = (((pu >> 8) & 0xFu) | (((pu >> 8) & 0xF0u) << 12)) | 0x64006400u;
      uint32_t v2 = (((pu >> 16) & 0xFu) | (((pu >> 16) & 0xF0u) << 12)) | 0x64006400u;
      uint32_t v3 = (((pu >> 24) & 0xFu) | (((pu >> 24) & 0xF0u) << 12)) | 0x64006400u;
      __half2 du = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&v0), h_bias), x0);
      du = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&v1), h_bias), x1, du);
      du = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&v2), h_bias), x2, du);
      du = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&v3), h_bias), x3, du);
      const float2 fg = __half22float2(dg);
      const float2 fu = __half22float2(du);
      ag = fmaf(fg.x + fg.y, __half2float(sg[off >> 7]), ag);
      au = fmaf(fu.x + fu.y, __half2float(su[off >> 7]), au);
    }
  }
  for (int o = (TPR >> 1); o > 0; o >>= 1) {
    ag += __shfl_down_sync(0xffffffffu, ag, o);
    au += __shfl_down_sync(0xffffffffu, au, o);
  }
  if (i < I && tid_r == 0) {
    const float v = (ag / (1.f + __expf(-ag))) * au;
    y_bf16[i] = CxScalar<uint16_t>::from_float(v);
  }
}

// 融合 INT4-g128 gate_up + SiLU*up -> fp16（支持 TPR=128, U=1, t=128 冷 L2 冠军配置，atgp9: 0.1032 vs 0.1096 ms）。
template <int U, int TPR, int BLOCK_TH>
__global__ void gemv_gu_silu_i4_h2_tpr_kernel(const uint32_t* __restrict__ w4,
                                              const __half* __restrict__ gs,
                                              const __half* __restrict__ xh,
                                              __half* __restrict__ y_h,
                                              int I, int K) {
  constexpr int ROWS_PER_BLK = BLOCK_TH / TPR;
  constexpr int NW_PER_ROW = TPR / 32;
  const int rloc = static_cast<int>(threadIdx.x) / TPR;
  const int tid_r = static_cast<int>(threadIdx.x) & (TPR - 1);
  const int i = static_cast<int>(blockIdx.x) * ROWS_PER_BLK + rloc;
  const int k8 = K >> 3;
  const int ng = K >> 7;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);
  float ag = 0.f, au = 0.f;
  if (i < I) {
    const uint32_t* wg = w4 + static_cast<size_t>(i) * k8;
    const uint32_t* wu = w4 + static_cast<size_t>(i + I) * k8;
    const __half* sg = gs + static_cast<size_t>(i) * ng;
    const __half* su = gs + static_cast<size_t>(i + I) * ng;
    int k = tid_r;
    for (; k + (U - 1) * TPR < k8; k += U * TPR) {
#pragma unroll
      for (int u = 0; u < U; ++u) {
        const int kk = k + u * TPR;
        const int off = kk * 8;
        const uint32_t pg = wg[kk], pu = wu[kk];
        const __half2* xp = reinterpret_cast<const __half2*>(xh + off);
        const __half2 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        uint32_t g0 = ((pg & 0xFu) | ((pg & 0xF0u) << 12)) | 0x64006400u;
        uint32_t g1 = (((pg >> 8) & 0xFu) | (((pg >> 8) & 0xF0u) << 12)) | 0x64006400u;
        uint32_t g2 = (((pg >> 16) & 0xFu) | (((pg >> 16) & 0xF0u) << 12)) | 0x64006400u;
        uint32_t g3 = (((pg >> 24) & 0xFu) | (((pg >> 24) & 0xF0u) << 12)) | 0x64006400u;
        __half2 dg = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&g0), h_bias), x0);
        dg = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&g1), h_bias), x1, dg);
        dg = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&g2), h_bias), x2, dg);
        dg = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&g3), h_bias), x3, dg);
        uint32_t v0 = ((pu & 0xFu) | ((pu & 0xF0u) << 12)) | 0x64006400u;
        uint32_t v1 = (((pu >> 8) & 0xFu) | (((pu >> 8) & 0xF0u) << 12)) | 0x64006400u;
        uint32_t v2 = (((pu >> 16) & 0xFu) | (((pu >> 16) & 0xF0u) << 12)) | 0x64006400u;
        uint32_t v3 = (((pu >> 24) & 0xFu) | (((pu >> 24) & 0xF0u) << 12)) | 0x64006400u;
        __half2 du = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&v0), h_bias), x0);
        du = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&v1), h_bias), x1, du);
        du = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&v2), h_bias), x2, du);
        du = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&v3), h_bias), x3, du);
        const float2 fg = __half22float2(dg);
        const float2 fu = __half22float2(du);
        ag = fmaf(fg.x + fg.y, __half2float(sg[off >> 7]), ag);
        au = fmaf(fu.x + fu.y, __half2float(su[off >> 7]), au);
      }
    }
    for (; k < k8; k += TPR) {
      const int off = k * 8;
      const uint32_t pg = wg[k], pu = wu[k];
      const __half2* xp = reinterpret_cast<const __half2*>(xh + off);
      const __half2 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
      uint32_t g0 = ((pg & 0xFu) | ((pg & 0xF0u) << 12)) | 0x64006400u;
      uint32_t g1 = (((pg >> 8) & 0xFu) | (((pg >> 8) & 0xF0u) << 12)) | 0x64006400u;
      uint32_t g2 = (((pg >> 16) & 0xFu) | (((pg >> 16) & 0xF0u) << 12)) | 0x64006400u;
      uint32_t g3 = (((pg >> 24) & 0xFu) | (((pg >> 24) & 0xF0u) << 12)) | 0x64006400u;
      __half2 dg = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&g0), h_bias), x0);
      dg = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&g1), h_bias), x1, dg);
      dg = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&g2), h_bias), x2, dg);
      dg = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&g3), h_bias), x3, dg);
      uint32_t v0 = ((pu & 0xFu) | ((pu & 0xF0u) << 12)) | 0x64006400u;
      uint32_t v1 = (((pu >> 8) & 0xFu) | (((pu >> 8) & 0xF0u) << 12)) | 0x64006400u;
      uint32_t v2 = (((pu >> 16) & 0xFu) | (((pu >> 16) & 0xF0u) << 12)) | 0x64006400u;
      uint32_t v3 = (((pu >> 24) & 0xFu) | (((pu >> 24) & 0xF0u) << 12)) | 0x64006400u;
      __half2 du = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&v0), h_bias), x0);
      du = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&v1), h_bias), x1, du);
      du = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&v2), h_bias), x2, du);
      du = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&v3), h_bias), x3, du);
      const float2 fg = __half22float2(dg);
      const float2 fu = __half22float2(du);
      ag = fmaf(fg.x + fg.y, __half2float(sg[off >> 7]), ag);
      au = fmaf(fu.x + fu.y, __half2float(su[off >> 7]), au);
    }
  }
  for (int o = 16; o > 0; o >>= 1) {
    ag += __shfl_down_sync(0xffffffffu, ag, o);
    au += __shfl_down_sync(0xffffffffu, au, o);
  }
  if constexpr (NW_PER_ROW == 1) {
    if (i < I && tid_r == 0) {
      const float v = (ag / (1.f + __expf(-ag))) * au;
      y_h[i] = __float2half(fabsf(v) < 6.103515625e-5f ? 0.f : v);
    }
  } else {
    __shared__ float rg[ROWS_PER_BLK * NW_PER_ROW];
    __shared__ float ru[ROWS_PER_BLK * NW_PER_ROW];
    const int wid = tid_r >> 5;
    if ((tid_r & 31) == 0) {
      rg[rloc * NW_PER_ROW + wid] = ag;
      ru[rloc * NW_PER_ROW + wid] = au;
    }
    __syncthreads();
    if (wid == 0) {
      float vg = ((tid_r & 31) < NW_PER_ROW) ? rg[rloc * NW_PER_ROW + (tid_r & 31)] : 0.f;
      float vu = ((tid_r & 31) < NW_PER_ROW) ? ru[rloc * NW_PER_ROW + (tid_r & 31)] : 0.f;
      for (int o = NW_PER_ROW >> 1; o > 0; o >>= 1) {
        vg += __shfl_down_sync(0xffffffffu, vg, o);
        vu += __shfl_down_sync(0xffffffffu, vu, o);
      }
      if (i < I && tid_r == 0) {
        const float v = (vg / (1.f + __expf(-vg))) * vu;
        y_h[i] = __float2half(fabsf(v) < 6.103515625e-5f ? 0.f : v);
      }
    }
  }
}

// 融合 INT4-g128 GEMV + 残差相加 + RMSNorm -> fp16（BI-V100 atgp7 冠军 BLOCK_TH=512，仅 160 CTA）：
//   down(2560x9216):    SEP 0.0573 ms -> FUS 0.0543 ms (-3.0 us/L)
//   lin_out(2560x4096): SEP 0.0404 ms -> FUS 0.0350 ms (-5.4 us/L)
// 160 CTA（10 CTA/SM）大幅降低 atomicAdd 竞争（对比 cx4b36 的 2560 CTA），一次性消除全部 64 次 norm 启动。
template <int U, int BLOCK_TH>
__global__ void gemv_i4_g128_h2_add_rms_f16_kernel(
    const uint32_t* __restrict__ w4,
    const __half* __restrict__ gs,
    const __half* __restrict__ xh,
    float* __restrict__ y_tmp,
    float* __restrict__ res_x,
    const float* __restrict__ norm_w,
    __half* __restrict__ out_f16,
    unsigned int* __restrict__ ctr,
    int N, int K, float eps) {
  constexpr int ROWS_PER_BLK = BLOCK_TH / 32;
  const int tid = static_cast<int>(threadIdx.x);
  const int rloc = tid >> 5;
  const int lane = tid & 31;
  const int r = static_cast<int>(blockIdx.x) * ROWS_PER_BLK + rloc;
  const int k8 = K >> 3;
  const int ng = K >> 7;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);
  float acc = 0.f;
  if (r < N) {
    const uint32_t* wr = w4 + static_cast<size_t>(r) * k8;
    const __half* sr = gs + static_cast<size_t>(r) * ng;
    int k = lane;
    for (; k + (U - 1) * 32 < k8; k += U * 32) {
#pragma unroll
      for (int u = 0; u < U; ++u) {
        const int kk = k + u * 32;
        const int off = kk * 8;
        const uint32_t pk = wr[kk];
        const __half2* xp = reinterpret_cast<const __half2*>(xh + off);
        uint32_t u0 = ((pk & 0xFu) | ((pk & 0xF0u) << 12)) | 0x64006400u;
        uint32_t u1 = (((pk >> 8) & 0xFu) | (((pk >> 8) & 0xF0u) << 12)) | 0x64006400u;
        uint32_t u2 = (((pk >> 16) & 0xFu) | (((pk >> 16) & 0xF0u) << 12)) | 0x64006400u;
        uint32_t u3 = (((pk >> 24) & 0xFu) | (((pk >> 24) & 0xF0u) << 12)) | 0x64006400u;
        __half2 p = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&u0), h_bias), xp[0]);
        p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u1), h_bias), xp[1], p);
        p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u2), h_bias), xp[2], p);
        p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u3), h_bias), xp[3], p);
        const float2 pf = __half22float2(p);
        acc = fmaf(pf.x + pf.y, __half2float(sr[off >> 7]), acc);
      }
    }
    for (; k < k8; k += 32) {
      const int off = k * 8;
      const uint32_t pk = wr[k];
      const __half2* xp = reinterpret_cast<const __half2*>(xh + off);
      uint32_t u0 = ((pk & 0xFu) | ((pk & 0xF0u) << 12)) | 0x64006400u;
      uint32_t u1 = (((pk >> 8) & 0xFu) | (((pk >> 8) & 0xF0u) << 12)) | 0x64006400u;
      uint32_t u2 = (((pk >> 16) & 0xFu) | (((pk >> 16) & 0xF0u) << 12)) | 0x64006400u;
      uint32_t u3 = (((pk >> 24) & 0xFu) | (((pk >> 24) & 0xF0u) << 12)) | 0x64006400u;
      __half2 p = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&u0), h_bias), xp[0]);
      p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u1), h_bias), xp[1], p);
      p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u2), h_bias), xp[2], p);
      p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u3), h_bias), xp[3], p);
      const float2 pf = __half22float2(p);
      acc = fmaf(pf.x + pf.y, __half2float(sr[off >> 7]), acc);
    }
  }
  for (int o = 16; o > 0; o >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, o);
  if (r < N && lane == 0) y_tmp[r] = acc;

  __shared__ float red[32];
  __shared__ int is_last;
  __syncthreads();
  if (tid == 0) {
    __threadfence();
    const unsigned int prev = atomicAdd(ctr, 1u);
    if (prev == static_cast<unsigned int>(gridDim.x) - 1u) {
      *ctr = 0u;
      is_last = 1;
    } else {
      is_last = 0;
    }
  }
  __syncthreads();
  if (!is_last) return;

  const volatile float* yv = y_tmp;
  float ss = 0.f;
  for (int i = tid; i < N; i += BLOCK_TH) {
    const float s = res_x[i] + yv[i];
    res_x[i] = s;
    ss = fmaf(s, s, ss);
  }
  constexpr int NW = BLOCK_TH >> 5;
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
  if (lane == 0) red[rloc] = ss;
  __syncthreads();
  if (rloc == 0) {
    float tot = (lane < NW) ? red[lane] : 0.f;
    for (int o = 16; o > 0; o >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, o);
    if (lane == 0) red[0] = rsqrtf(tot / static_cast<float>(N) + eps);
  }
  __syncthreads();
  const float inv = red[0];
  for (int i = tid; i < N; i += BLOCK_TH) {
    const float v = res_x[i] * inv * norm_w[i];
    out_f16[i] = __float2half(fabsf(v) < 6.103515625e-5f ? 0.f : v);
  }
}
