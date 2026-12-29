// @file attn_slice.cuh
// @brief BI-V100 流式分页注意力核：KEY_BLOCK 在线 softmax、int4 16 字节 K 加载、split-K。
//
// 依据 coffin/backends/corex/kernels/attn_slice.cuh（BI-V100 实测）：
//   * 逐字节读 K 在 seq=65536 上只有 17 GB/s；int4 16 字节读把 sector 浪费降 16x。
//   * 固定 KEY_BLOCK=1024 / PREFILL_KEY_BLOCK=256 共享内存常量预算，彻底消除长上下文
//     下 smem 超过 64 KB 导致的启动失败。
//   * split-K 把长上下文切给多块并行，喂满 16 SM；NO_MAX=-1e30f 避免 -inf 重缩放 NaN。

#pragma once

#include "attn_reduce.cuh"
#include "corex_scalar.h"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

constexpr int CX_KEY_BLOCK = 1024;
constexpr int CX_PREFILL_KEY_BLOCK = 256;
constexpr float CX_NO_MAX = -1e30f;

__host__ inline int attn_threads(int hd) {
  int t = 64;
  while (t < hd && t < 256) t <<= 1;
  return t;
}

__device__ __forceinline__ float dot_k_i8(const float* __restrict__ qs,
                                          const int8_t* __restrict__ krow,
                                          int hd, int aligned16) {
  float dot = 0.f;
  if (aligned16) {
    for (int d = 0; d < hd; d += 16) {
      const int4 raw = *reinterpret_cast<const int4*>(krow + d);
      const int8_t* b = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
      for (int j = 0; j < 16; ++j) {
        dot = fmaf(qs[d + j], static_cast<float>(b[j]), dot);
      }
    }
  } else {
    for (int d = 0; d < hd; ++d) {
      dot = fmaf(qs[d], static_cast<float>(krow[d]), dot);
    }
  }
  return dot;
}

// 流式在线 softmax decode 分片核：网格 (nh, split)。
// 输出 part_acc [nh, split, hd] 与 part_ml [nh, split, 2]。
__global__ void attn_slice_split_kernel(const float* __restrict__ q,
                                        const int8_t* __restrict__ kc,
                                        const int8_t* __restrict__ vc,
                                        const float* __restrict__ ks,
                                        const float* __restrict__ vs,
                                        const int64_t* __restrict__ slots,
                                        float* __restrict__ part_acc,
                                        float* __restrict__ part_ml,
                                        int n, int nh, int nkv, int hd, int rep,
                                        int split, float scale, int aligned16) {
  const int h = blockIdx.x;
  const int s = blockIdx.y;
  const int kh = h / rep;
  const int t = threadIdx.x;
  const int nt = blockDim.x;

  extern __shared__ float sh[];
  float* w = sh;                                  // [CX_KEY_BLOCK]
  int* rows = reinterpret_cast<int*>(w + CX_KEY_BLOCK);  // [CX_KEY_BLOCK]
  float* qs = sh + 2 * CX_KEY_BLOCK;              // [hd]
  float* red = qs + hd;                           // [nt]

  const float* qrow = q + static_cast<size_t>(h) * hd;
  for (int d = t; d < hd; d += nt) qs[d] = qrow[d];

  const int per = split > 1 ? (n + split - 1) / split : n;
  const int kfrom = s * per;
  const int kto = (kfrom + per < n) ? (kfrom + per) : n;

  float m = CX_NO_MAX;
  float l = 0.f;
  float acc = 0.f;

  // 若 hd <= nt，每线程持有一个输出维 d；若 hd > nt（如大 hd），按 stride 循环暂存
  // 到寄存器小数组。Qwen3.5-4B hd=256 == nt=256，走单寄存器快路径。
  const bool single_d = (hd <= nt);
  float acc_vec[4] = {0.f, 0.f, 0.f, 0.f};

  __syncthreads();
  for (int base = kfrom; base < kto; base += CX_KEY_BLOCK) {
    const int nb = (kto - base < CX_KEY_BLOCK) ? (kto - base) : CX_KEY_BLOCK;
    for (int i = t; i < nb; i += nt) {
      rows[i] = static_cast<int>(slots[base + i]) * nkv + kh;
    }
    __syncthreads();

    float lmax = CX_NO_MAX;
    for (int i = t; i < nb; i += nt) {
      const int row_id = rows[i];
      const int8_t* kr = kc + static_cast<size_t>(row_id) * hd;
      const float sc = dot_k_i8(qs, kr, hd, aligned16) * ks[row_id] * scale;
      w[i] = sc;
      lmax = fmaxf(lmax, sc);
    }
    const float bmax = block_reduce(lmax, red, true);
    const float mnew = fmaxf(m, bmax);
    const float alpha = __expf(m - mnew);

    float lsum = 0.f;
    for (int i = t; i < nb; i += nt) {
      const float e = __expf(w[i] - mnew);
      w[i] = e;
      lsum += e;
    }
    l = l * alpha + block_reduce(lsum, red, false);
    if (single_d) {
      acc *= alpha;
    } else {
      for (int u = 0; u < 4; ++u) acc_vec[u] *= alpha;
    }
    m = mnew;

    if (single_d) {
      if (t < hd) {
        float a = 0.f;
        for (int i = 0; i < nb; ++i) {
          const int row_id = rows[i];
          a = fmaf(w[i] * vs[row_id],
                   static_cast<float>(vc[static_cast<size_t>(row_id) * hd + t]), a);
        }
        acc += a;
      }
    } else {
      for (int u = 0; u < 4; ++u) {
        const int d = t + u * nt;
        if (d >= hd) break;
        float a = 0.f;
        for (int i = 0; i < nb; ++i) {
          const int row_id = rows[i];
          a = fmaf(w[i] * vs[row_id],
                   static_cast<float>(vc[static_cast<size_t>(row_id) * hd + d]), a);
        }
        acc_vec[u] += a;
      }
    }
    __syncthreads();
  }

  const size_t at = static_cast<size_t>(h) * split + s;
  if (t == 0) {
    part_ml[at * 2 + 0] = m;
    part_ml[at * 2 + 1] = l;
  }
  if (single_d) {
    if (t < hd) part_acc[at * hd + t] = acc;
  } else {
    for (int u = 0; u < 4; ++u) {
      const int d = t + u * nt;
      if (d < hd) part_acc[at * hd + d] = acc_vec[u];
    }
  }
}

// 合并 split-K 分片并施加 sigmoid(gate)。
__global__ void attn_combine_kernel(const float* __restrict__ part_acc,
                                    const float* __restrict__ part_ml,
                                    const float* __restrict__ gate,
                                    float* __restrict__ out,
                                    int nh, int hd, int split) {
  const int h = blockIdx.x;
  const int t = threadIdx.x;
  const size_t at = static_cast<size_t>(h) * split;
  float m = CX_NO_MAX;
  for (int s = 0; s < split; ++s) {
    m = fmaxf(m, part_ml[(at + s) * 2 + 0]);
  }
  float l = 0.f;
  for (int s = 0; s < split; ++s) {
    const float ms = part_ml[(at + s) * 2 + 0];
    const float ls = part_ml[(at + s) * 2 + 1];
    if (ls > 0.f) l += ls * __expf(ms - m);
  }
  const float inv_l = l > 0.f ? 1.f / l : 0.f;
  for (int d = t; d < hd; d += blockDim.x) {
    float num = 0.f;
    for (int s = 0; s < split; ++s) {
      const float ms = part_ml[(at + s) * 2 + 0];
      const float ls = part_ml[(at + s) * 2 + 1];
      if (ls > 0.f) {
        num = fmaf(part_acc[(at + s) * hd + d], __expf(ms - m), num);
      }
    }
    const float g = 1.f / (1.f + __expf(-gate[static_cast<size_t>(h) * hd + d]));
    out[static_cast<size_t>(h) * hd + d] = (num * inv_l) * g;
  }
}

// 流式在线 softmax 多 token 因果 prefill 核：固定共享内存，不随 q_rows 膨胀。
__global__ void attn_prefill_kernel(const float* __restrict__ q,
                                    const float* __restrict__ gate,
                                    const int8_t* __restrict__ kc,
                                    const int8_t* __restrict__ vc,
                                    const float* __restrict__ ks,
                                    const float* __restrict__ vs,
                                    float* __restrict__ out,
                                    const int64_t* __restrict__ slots,
                                    int ctx_len, int nh, int nkv, int hd, int rep,
                                    float scale, int aligned16, int q_off, int causal) {
  const int h = blockIdx.x;
  const int row = blockIdx.y;
  const int kh = h / rep;
  const int t = threadIdx.x;
  const int nt = blockDim.x;
  // q_off = query row's position offset in the sequence (start_pos for chunked prefill);
  // `slots` always covers positions [0, q_off + rows) and causal row r attends [0, q_off + r].
  const int n = causal ? (q_off + row + 1) : ctx_len;

  extern __shared__ float sh[];
  float* w = sh;                                          // [CX_PREFILL_KEY_BLOCK]
  int* rows = reinterpret_cast<int*>(w + CX_PREFILL_KEY_BLOCK);  // [CX_PREFILL_KEY_BLOCK]
  float* qs = sh + 2 * CX_PREFILL_KEY_BLOCK;              // [hd]
  float* red = qs + hd;                                   // [nt]

  const float* qh = q + (static_cast<size_t>(row) * nh + h) * hd;
  float* oh = out + (static_cast<size_t>(row) * nh + h) * hd;
  const float* gh = gate + (static_cast<size_t>(row) * nh + h) * hd;
  for (int d = t; d < hd; d += nt) qs[d] = qh[d];

  float m = CX_NO_MAX;
  float l = 0.f;
  float acc_vec[4] = {0.f, 0.f, 0.f, 0.f};
  const bool single_d = (hd <= nt);

  __syncthreads();
  for (int base = 0; base < n; base += CX_PREFILL_KEY_BLOCK) {
    const int nb = (n - base < CX_PREFILL_KEY_BLOCK) ? (n - base) : CX_PREFILL_KEY_BLOCK;
    for (int i = t; i < nb; i += nt) {
      rows[i] = static_cast<int>(slots[base + i]) * nkv + kh;
    }
    __syncthreads();

    float lmax = CX_NO_MAX;
    for (int i = t; i < nb; i += nt) {
      const int row_id = rows[i];
      const int8_t* kr = kc + static_cast<size_t>(row_id) * hd;
      const float sc = dot_k_i8(qs, kr, hd, aligned16) * ks[row_id] * scale;
      w[i] = sc;
      lmax = fmaxf(lmax, sc);
    }
    const float bmax = block_reduce(lmax, red, true);
    const float mnew = fmaxf(m, bmax);
    const float alpha = __expf(m - mnew);

    float lsum = 0.f;
    for (int i = t; i < nb; i += nt) {
      const float e = __expf(w[i] - mnew);
      w[i] = e;
      lsum += e;
    }
    l = l * alpha + block_reduce(lsum, red, false);
    if (single_d) {
      acc_vec[0] *= alpha;
    } else {
      for (int u = 0; u < 4; ++u) acc_vec[u] *= alpha;
    }
    m = mnew;

    if (single_d) {
      if (t < hd) {
        float a = 0.f;
        for (int i = 0; i < nb; ++i) {
          const int row_id = rows[i];
          a = fmaf(w[i] * vs[row_id],
                   static_cast<float>(vc[static_cast<size_t>(row_id) * hd + t]), a);
        }
        acc_vec[0] += a;
      }
    } else {
      for (int u = 0; u < 4; ++u) {
        const int d = t + u * nt;
        if (d >= hd) break;
        float a = 0.f;
        for (int i = 0; i < nb; ++i) {
          const int row_id = rows[i];
          a = fmaf(w[i] * vs[row_id],
                   static_cast<float>(vc[static_cast<size_t>(row_id) * hd + d]), a);
        }
        acc_vec[u] += a;
      }
    }
    __syncthreads();
  }

  const float inv_l = l > 0.f ? 1.f / l : 0.f;
  if (single_d) {
    if (t < hd) {
      const float gated = 1.f / (1.f + __expf(-gh[t]));
      oh[t] = (acc_vec[0] * inv_l) * gated;
    }
  } else {
    for (int u = 0; u < 4; ++u) {
      const int d = t + u * nt;
      if (d < hd) {
        const float gated = 1.f / (1.f + __expf(-gh[d]));
        oh[d] = (acc_vec[u] * inv_l) * gated;
      }
    }
  }
}
