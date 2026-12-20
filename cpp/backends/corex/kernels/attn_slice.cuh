// Coffin.cpp -- decode single-token paged attention kernel (port of the
// decode path in attn_slice.cuh / attn_slice.cuh).
//
// Pool layout matches the C++ Backend::attn_paged contract:
//   kc/vc : [num_slots, nkv, hd] int8; ks/vs : [num_slots, nkv] fp32;
//   slots : [n] physical pool slots for positions 0..n-1.
// GQA: query head h maps to KV head kh = h / rep. Softmax over the paged
// history, then output weighted by V and gated by sigmoid(gate), matching
// backends/reference full_attn.py `_attend_gated`.

#pragma once

#include "corex_scalar.h"
#include "attn_reduce.cuh"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

__global__ void attn_decode_kernel(const float* __restrict__ q,
                                  const float* __restrict__ gate,
                                  const int8_t* __restrict__ kc,
                                  const int8_t* __restrict__ vc,
                                  const float* __restrict__ ks,
                                  const float* __restrict__ vs,
                                  float* __restrict__ out,
                                  const int64_t* __restrict__ slots,
                                  int n, int nh, int nkv, int hd, int rep,
                                  float scale) {
  const int h = blockIdx.x;
  const int kh = h / rep;
  const float* qh = q + (size_t)h * hd;
  float* oh = out + (size_t)h * hd;

  extern __shared__ float red[];
  float* scores = red;  // [n]
  float* part = scores + n;  // [blockDim.x] reduction scratch

  // Phase 1: score each cached K slot against this query head.
  for (int j = threadIdx.x; j < n; j += blockDim.x) {
    const int64_t slot = slots[j];
    const int8_t* krow = kc + ((size_t)slot * nkv + kh) * hd;
    const float kscale = ks[slot * nkv + kh];
    float dot = 0.f;
    for (int d = 0; d < hd; ++d) {
      dot += qh[d] * (float)krow[d] * kscale;
    }
    scores[j] = dot * scale;
  }
  __syncthreads();

  // Phase 2: online softmax via block max then exp/denominator.
  float mx = -INFINITY;
  for (int j = threadIdx.x; j < n; j += blockDim.x) mx = fmaxf(mx, scores[j]);
  mx = block_reduce(mx, part, true);
  float denom = 0.f;
  for (int j = threadIdx.x; j < n; j += blockDim.x) {
    scores[j] = __expf(scores[j] - mx);
    denom += scores[j];
  }
  denom = block_reduce(denom, part, false);
  const float inv_denom = denom > 0.f ? 1.f / denom : 0.f;

  // Phase 3: weighted V, gate by sigmoid.
  for (int d = threadIdx.x; d < hd; d += blockDim.x) {
    float acc = 0.f;
    for (int j = 0; j < n; ++j) {
      const int64_t slot = slots[j];
      const int8_t* vrow = vc + ((size_t)slot * nkv + kh) * hd;
      const float vscale = vs[slot * nkv + kh];
      acc += scores[j] * (float)vrow[d] * vscale;
    }
    const float gated = 1.f / (1.f + __expf(-gate[h * hd + d]));
    oh[d] = (acc * inv_denom) * gated;
  }
}

// 多 token 因果 prefill：每个 (query 行 t, 头 h) 一个 block，只 attend 历史 0..t。
// 池布局 / GQA 分组 / int8 反量化 / sigmoid 门控与 decode 路径一致，区别是网格
// 覆盖 Q 行，前缀长度按 t+1 取因果掩码。
__global__ void attn_prefill_kernel(const float* __restrict__ q,
                                    const float* __restrict__ gate,
                                    const int8_t* __restrict__ kc,
                                    const int8_t* __restrict__ vc,
                                    const float* __restrict__ ks,
                                    const float* __restrict__ vs,
                                    float* __restrict__ out,
                                    const int64_t* __restrict__ slots,
                                    int q_rows, int nh, int nkv, int hd, int rep,
                                    float scale) {
  const int h = blockIdx.x;
  const int t = blockIdx.y;
  const int kh = h / rep;
  const float* qh = q + ((size_t)t * nh + h) * hd;
  float* oh = out + ((size_t)t * nh + h) * hd;
  const int n = t + 1;  // 因果前缀：位置 t 可见 0..t

  extern __shared__ float red[];
  float* scores = red;
  float* part = scores + q_rows;

  for (int j = threadIdx.x; j < n; j += blockDim.x) {
    const int64_t slot = slots[j];
    const int8_t* krow = kc + ((size_t)slot * nkv + kh) * hd;
    const float kscale = ks[slot * nkv + kh];
    float dot = 0.f;
    for (int d = 0; d < hd; ++d) dot += qh[d] * (float)krow[d] * kscale;
    scores[j] = dot * scale;
  }
  __syncthreads();

  float mx = -INFINITY;
  for (int j = threadIdx.x; j < n; j += blockDim.x) mx = fmaxf(mx, scores[j]);
  mx = block_reduce(mx, part, true);
  float denom = 0.f;
  for (int j = threadIdx.x; j < n; j += blockDim.x) {
    scores[j] = __expf(scores[j] - mx);
    denom += scores[j];
  }
  denom = block_reduce(denom, part, false);
  const float inv_denom = denom > 0.f ? 1.f / denom : 0.f;

  for (int d = threadIdx.x; d < hd; d += blockDim.x) {
    float acc = 0.f;
    for (int j = 0; j < n; ++j) {
      const int64_t slot = slots[j];
      const int8_t* vrow = vc + ((size_t)slot * nkv + kh) * hd;
      const float vscale = vs[slot * nkv + kh];
      acc += scores[j] * (float)vrow[d] * vscale;
    }
    const float gated = 1.f / (1.f + __expf(-gate[((size_t)t * nh + h) * hd + d]));
    oh[d] = (acc * inv_denom) * gated;
  }
}
