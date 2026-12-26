// @file attn_reduce.cuh
// @brief 注意力与量化共用的 block 归约：warp 内 shuffle + 跨 warp 共享内存树。
//
// Constraints:
//   * blockDim.x 必须为 2 的幂且 <= 1024；所有调用方通过 pow2 helper 取线程数。
//   * 本部件实测 __shfl_down_sync 按 32 通道工作（见 gemv.cuh）。

#ifndef COFFIN_ATTN_REDUCE_DEVICE_INC
#define COFFIN_ATTN_REDUCE_DEVICE_INC

#include <cuda_runtime.h>

__device__ __forceinline__ float warp_reduce_op(float val, bool is_max) {
  for (int off = 16; off > 0; off >>= 1) {
    const float other = __shfl_down_sync(0xffffffffu, val, off);
    val = is_max ? fmaxf(val, other) : (val + other);
  }
  return val;
}

__device__ __forceinline__ float block_reduce(float val, float* red, bool is_max) {
  const int t = static_cast<int>(threadIdx.x);
  const int nt = static_cast<int>(blockDim.x);
  const int lane = t & 31;
  const int wid = t >> 5;
  const int nwarps = (nt + 31) >> 5;

  val = warp_reduce_op(val, is_max);
  if (nwarps == 1) {
    // 单 warp：把 lane 0 结果广播给全块，零 __syncthreads()。
    return __shfl_sync(0xffffffffu, val, 0);
  }
  if (lane == 0) red[wid] = val;
  __syncthreads();
  if (wid == 0) {
    float v = (lane < nwarps) ? red[lane] : (is_max ? -1e30f : 0.f);
    v = warp_reduce_op(v, is_max);
    if (lane == 0) red[0] = v;
  }
  __syncthreads();
  const float total = red[0];
  __syncthreads();
  return total;
}

#endif  // COFFIN_ATTN_REDUCE_DEVICE_INC
