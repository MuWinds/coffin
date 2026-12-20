// Coffin.cpp -- block reduction shared by attn / attn_slice kernels (port of
// attn_reduce.cuh). Block size must be a power of two.

#ifndef COFFIN_ATTN_REDUCE_DEVICE_INC
#define COFFIN_ATTN_REDUCE_DEVICE_INC

#include <cuda_runtime.h>

__device__ __forceinline__ float block_reduce(float val, float* red, bool is_max) {
  const int t = (int)threadIdx.x;
  const int n = (int)blockDim.x;
  red[t] = val;
  __syncthreads();
  for (int off = n >> 1; off > 0; off >>= 1) {
    if (t < off) {
      red[t] = is_max ? fmaxf(red[t], red[t + off]) : (red[t] + red[t + off]);
    }
    __syncthreads();
  }
  return red[0];
}

#endif  // COFFIN_ATTN_REDUCE_DEVICE_INC
