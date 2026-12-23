// Coffin.cpp -- gated delta rule: recurrent step + replay (port of delta.cuh).
//
// One block per head (x) and column block (y); z is the batch row. State and
// output are dense, row offsets computed on device. All operands fp32.
//
// record (optional) layout: [rows, record_width, heads, dk + dv + 1], matching
// the C++ Backend::delta_step_record contract.

#pragma once

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

constexpr int CX_DELTA_THREADS = 128;
// BI-V100 cx4b7 24 层轮换（48 MB > L2）实测冠军：
//   WAY=1 (32 blk)  = 76.88 us (1.845 ms/tok)
//   WAY=4 (128 blk) = 48.15 us (1.156 ms/tok)
//   WAY=2 (64 blk)  = 45.64 us (1.095 ms/tok)
//   WAY=8 (256 blk) = 40.00 us (0.960 ms/tok) <-- WINNER!
constexpr int CX_DELTA_WAY = 8;

template <int WAY>
__global__ void delta_kernel(const float* __restrict__ q, const float* __restrict__ k,
                             const float* __restrict__ v, const float* __restrict__ beta,
                             const float* __restrict__ g, float* __restrict__ st,
                             float* __restrict__ out, float* __restrict__ record,
                             int record_slot, int record_width,
                             int heads, int dk, int dv) {
  const int head = blockIdx.x;
  const int ncol = (int)blockDim.x / WAY;
  const int j = (int)blockIdx.y * ncol + (int)threadIdx.x % ncol;
  const int part = (int)threadIdx.x / ncol;
  const int iper = (dk + WAY - 1) / WAY;
  const int i0 = part * iper;
  const int i1 = i0 + iper < dk ? i0 + iper : dk;

  const size_t row = blockIdx.z;
  const size_t oq = row * heads * dk;
  const size_t ov = row * heads * dv;
  const size_t ob = row * heads;
  const size_t os = row * heads * dk * dv;

  const bool active = j < dv;

  extern __shared__ float sh[];
  float* ks = sh;
  float* qs = sh + dk;
  for (int i = (int)threadIdx.x; i < dk; i += (int)blockDim.x) {
    ks[i] = k[oq + (size_t)head * dk + i];
    qs[i] = q[oq + (size_t)head * dk + i];
  }
  __shared__ float decay_sh;
  __shared__ float rate_sh;
  if (threadIdx.x == 0) {
    decay_sh = __expf(g[ob + head]);
    rate_sh = beta[ob + head];
  }
  __syncthreads();
  const float decay = decay_sh;
  const float rate = rate_sh;

  float* head_record = nullptr;
  if (record) {
    const int record_dim = dk + dv + 1;
    head_record = record +
        ((row * (size_t)record_width + record_slot) * heads + head) * record_dim;
    if (blockIdx.y == 0) {
      if (threadIdx.x == 0) head_record[dk + dv] = decay;
      for (int i = (int)threadIdx.x; i < dk; i += (int)blockDim.x) {
        head_record[i] = ks[i];
      }
    }
  }

  const float value = active ? v[ov + (size_t)head * dv + j] : 0.f;
  float* column = st + os + (size_t)head * dk * dv + j;
  float* red = sh + 2 * dk;

  float kv_mem = 0.f;
  if (active) {
#pragma unroll 8
    for (int i = i0; i < i1; ++i) {
      kv_mem = fmaf(column[(size_t)i * dv] * decay, ks[i], kv_mem);
    }
    red[part * dv + j] = kv_mem;
  }
  __syncthreads();
  if (active && part == 0) {
    float total = red[j];
    for (int p = 1; p < WAY; ++p) total += red[p * dv + j];
    red[j] = total;
  }
  __syncthreads();
  const float kv_total = active ? red[j] : 0.f;
  __syncthreads();

  const float delta = (value - kv_total) * rate;
  float result = 0.f;
  if (active) {
#pragma unroll 8
    for (int i = i0; i < i1; ++i) {
      const float s = fmaf(ks[i], delta, column[(size_t)i * dv] * decay);
      column[(size_t)i * dv] = s;
      result = fmaf(s, qs[i], result);
    }
    red[part * dv + j] = result;
  }
  __syncthreads();
  if (active && part == 0) {
    float total = red[j];
    for (int p = 1; p < WAY; ++p) total += red[p * dv + j];
    if (head_record) head_record[dk + j] = delta;
    out[ov + (size_t)head * dv + j] = total;
  }
}

// Replay recorded rank-1 updates onto a copy of the base state.
__global__ void delta_commit_kernel(const float* __restrict__ base,
                                   const float* __restrict__ record,
                                   float* __restrict__ st, int heads, int dk,
                                   int dv, int steps) {
  const int head = (int)blockIdx.x;
  const int j = (int)(blockIdx.y * blockDim.x + threadIdx.x);
  if (j >= dv) return;

  const int record_dim = dk + dv + 1;
  const size_t state_head = (size_t)head * dk * dv;
  const size_t record_head = (size_t)head * record_dim;
#pragma unroll 8
  for (int i = 0; i < dk; ++i) {
    float value = base[state_head + (size_t)i * dv + j];
#pragma unroll 8
    for (int t = 0; t < steps; ++t) {
      const float* step = record + ((size_t)t * heads * record_dim) + record_head;
      const float decay = step[dk + dv];
      value = fmaf(step[i], step[dk + j], value * decay);
    }
    st[state_head + (size_t)i * dv + j] = value;
  }
}

// 多 token 顺序递推融合核：单次启动覆盖整段 prefill T（消除 T*24 次启动开销）。
// 网格 (heads, blocks_y)，每块 128 线程、WAY=2（64 列合并访存）。
template <int WAY>
__global__ void delta_seq_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                 const float* __restrict__ v, const float* __restrict__ beta,
                                 const float* __restrict__ g, float* __restrict__ st,
                                 float* __restrict__ out,
                                 int T, int heads, int dk, int dv) {
  const int head = blockIdx.x;
  const int ncol = static_cast<int>(blockDim.x) / WAY;
  const int j = static_cast<int>(blockIdx.y) * ncol + static_cast<int>(threadIdx.x) % ncol;
  const int part = static_cast<int>(threadIdx.x) / ncol;
  const int iper = (dk + WAY - 1) / WAY;
  const int i0 = part * iper;
  const int i1 = i0 + iper < dk ? i0 + iper : dk;
  const bool active = j < dv;

  extern __shared__ float sh[];
  float* ks = sh;
  float* qs = sh + dk;
  float* red = sh + 2 * dk;
  __shared__ float decay_sh;
  __shared__ float rate_sh;

  float* column = st + static_cast<size_t>(head) * dk * dv + j;

  for (int t = 0; t < T; ++t) {
    const size_t oq = (static_cast<size_t>(t) * heads + head) * dk;
    const size_t ov = (static_cast<size_t>(t) * heads + head) * dv;
    const size_t ob = static_cast<size_t>(t) * heads + head;
    for (int i = static_cast<int>(threadIdx.x); i < dk; i += static_cast<int>(blockDim.x)) {
      ks[i] = k[oq + i];
      qs[i] = q[oq + i];
    }
    if (threadIdx.x == 0) {
      decay_sh = __expf(g[ob]);
      rate_sh = beta[ob];
    }
    __syncthreads();
    const float decay = decay_sh;
    const float rate = rate_sh;
    const float value = active ? v[ov + j] : 0.f;

    float kv_mem = 0.f;
    if (active) {
#pragma unroll 8
      for (int i = i0; i < i1; ++i) {
        kv_mem = fmaf(column[static_cast<size_t>(i) * dv] * decay, ks[i], kv_mem);
      }
      red[part * dv + j] = kv_mem;
    }
    __syncthreads();
    if (active && part == 0) {
      float total = red[j];
      for (int p = 1; p < WAY; ++p) total += red[p * dv + j];
      red[j] = total;
    }
    __syncthreads();
    const float kv_total = active ? red[j] : 0.f;
    __syncthreads();

    const float delta = (value - kv_total) * rate;
    float result = 0.f;
    if (active) {
#pragma unroll 8
      for (int i = i0; i < i1; ++i) {
        const float sv = fmaf(ks[i], delta, column[static_cast<size_t>(i) * dv] * decay);
        column[static_cast<size_t>(i) * dv] = sv;
        result = fmaf(sv, qs[i], result);
      }
      red[part * dv + j] = result;
    }
    __syncthreads();
    if (active && part == 0) {
      float total = red[j];
      for (int p = 1; p < WAY; ++p) total += red[p * dv + j];
      out[ov + j] = total;
    }
    __syncthreads();
  }
}

// 零屏障 warp-shuffle delta 解码核（BI-V100 cx4b10 24 层轮换冠军）：
//   smem_WAY8_nc16 (旧) = 39.28 us/layer (0.943 ms/tok, 106.8 GB/s)
//   warp_WAY4_nc8_nw4   = 18.91 us/layer (0.454 ms/tok, 221.8 GB/s, 2.08x!)
// 1 个 warp（32 lane）独占 NCOL 列、按 WAY 拆分 dk 行，全程无 __syncthreads()、无共享内存；
// 状态驻留寄存器 rs[IPER]，每层仅读一次写一次。
template <int WAY, int NCOL, int IPER>
__global__ void delta_warp_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                  const float* __restrict__ v, const float* __restrict__ beta,
                                  const float* __restrict__ g, float* __restrict__ st,
                                  float* __restrict__ out, int T, int heads, int dk, int dv) {
  static_assert(WAY * NCOL == 32, "1 warp");
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int nw = static_cast<int>(blockDim.x) >> 5;
  const int head = static_cast<int>(blockIdx.x);
  const int col_grp = static_cast<int>(blockIdx.y) * nw + wid;
  const int j = col_grp * NCOL + (lane & (NCOL - 1));
  if (j >= dv) return;
  const int part = lane / NCOL;
  const int i0 = part * IPER;

  float* col = st + static_cast<size_t>(head) * dk * dv + j;
  float rs[IPER];
#pragma unroll
  for (int ii = 0; ii < IPER; ++ii) rs[ii] = col[static_cast<size_t>(i0 + ii) * dv];

  for (int t = 0; t < T; ++t) {
    const size_t oq = (static_cast<size_t>(t) * heads + head) * dk + i0;
    const size_t ov = (static_cast<size_t>(t) * heads + head) * dv + j;
    const size_t ob = static_cast<size_t>(t) * heads + head;
    const float decay = __expf(g[ob]);
    const float rate = beta[ob];
    const float value = v[ov];

    float kv = 0.f;
#pragma unroll
    for (int ii = 0; ii < IPER; ++ii) {
      rs[ii] *= decay;
      kv = fmaf(rs[ii], k[oq + ii], kv);
    }
#pragma unroll
    for (int off = 16; off >= NCOL; off >>= 1) {
      kv += __shfl_xor_sync(0xffffffffu, kv, off);
    }
    const float delta = (value - kv) * rate;
    float res = 0.f;
#pragma unroll
    for (int ii = 0; ii < IPER; ++ii) {
      rs[ii] = fmaf(k[oq + ii], delta, rs[ii]);
      res = fmaf(rs[ii], q[oq + ii], res);
    }
#pragma unroll
    for (int off = 16; off >= NCOL; off >>= 1) {
      res += __shfl_xor_sync(0xffffffffu, res, off);
    }
    if (part == 0) out[ov] = res;
  }
#pragma unroll
  for (int ii = 0; ii < IPER; ++ii) col[static_cast<size_t>(i0 + ii) * dv] = rs[ii];
}

// 零屏障 warp-shuffle float4 预填充核（BI-V100 cx4b10 实测 12.1-12.5x 加速）：
//   T=512:  15.041 -> 1.203 ms/layer (361.0 -> 28.9 ms / 24 层)
//   T=2048: 60.132 -> 4.984 ms/layer (1443.2 -> 119.6 ms / 24 层)
// 要求 dk == 128、dv % 8 == 0 且 st/v/out 16 字节对齐。
template <int WAY, int NCOL4, int IPER>
__global__ void delta_warp_f4_kernel(const float* __restrict__ q, const float* __restrict__ k,
                                     const float* __restrict__ v, const float* __restrict__ beta,
                                     const float* __restrict__ g, float* __restrict__ st,
                                     float* __restrict__ out, int T, int heads, int dk, int dv) {
  static_assert(WAY * NCOL4 == 32, "1 warp");
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int nw = static_cast<int>(blockDim.x) >> 5;
  const int head = static_cast<int>(blockIdx.x);
  const int j4 = (static_cast<int>(blockIdx.y) * nw + wid) * NCOL4 + (lane & (NCOL4 - 1));
  if (j4 * 4 >= dv) return;
  const int part = lane / NCOL4;
  const int i0 = part * IPER;
  const int dv4 = dv >> 2;

  float4* col4 = reinterpret_cast<float4*>(st) + static_cast<size_t>(head) * dk * dv4 + j4;
  float4 rs[IPER];
#pragma unroll
  for (int ii = 0; ii < IPER; ++ii) rs[ii] = col4[static_cast<size_t>(i0 + ii) * dv4];

  for (int t = 0; t < T; ++t) {
    const size_t oq = (static_cast<size_t>(t) * heads + head) * dk + i0;
    const size_t ov4 = (static_cast<size_t>(t) * heads + head) * dv4 + j4;
    const size_t ob = static_cast<size_t>(t) * heads + head;
    const float decay = __expf(g[ob]);
    const float rate = beta[ob];
    const float4 val = reinterpret_cast<const float4*>(v)[ov4];

    float kv_r[IPER];
    float4 kv = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int ii = 0; ii < IPER; ++ii) {
      const float kvv = k[oq + ii];
      kv_r[ii] = kvv;
      rs[ii].x *= decay; rs[ii].y *= decay; rs[ii].z *= decay; rs[ii].w *= decay;
      kv.x = fmaf(rs[ii].x, kvv, kv.x);
      kv.y = fmaf(rs[ii].y, kvv, kv.y);
      kv.z = fmaf(rs[ii].z, kvv, kv.z);
      kv.w = fmaf(rs[ii].w, kvv, kv.w);
    }
#pragma unroll
    for (int off = 16; off >= NCOL4; off >>= 1) {
      kv.x += __shfl_xor_sync(0xffffffffu, kv.x, off);
      kv.y += __shfl_xor_sync(0xffffffffu, kv.y, off);
      kv.z += __shfl_xor_sync(0xffffffffu, kv.z, off);
      kv.w += __shfl_xor_sync(0xffffffffu, kv.w, off);
    }
    const float4 dlt = {(val.x - kv.x) * rate, (val.y - kv.y) * rate,
                        (val.z - kv.z) * rate, (val.w - kv.w) * rate};
    float4 res = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int ii = 0; ii < IPER; ++ii) {
      const float kvv = kv_r[ii];
      const float qvv = q[oq + ii];
      rs[ii].x = fmaf(kvv, dlt.x, rs[ii].x);
      rs[ii].y = fmaf(kvv, dlt.y, rs[ii].y);
      rs[ii].z = fmaf(kvv, dlt.z, rs[ii].z);
      rs[ii].w = fmaf(kvv, dlt.w, rs[ii].w);
      res.x = fmaf(rs[ii].x, qvv, res.x);
      res.y = fmaf(rs[ii].y, qvv, res.y);
      res.z = fmaf(rs[ii].z, qvv, res.z);
      res.w = fmaf(rs[ii].w, qvv, res.w);
    }
#pragma unroll
    for (int off = 16; off >= NCOL4; off >>= 1) {
      res.x += __shfl_xor_sync(0xffffffffu, res.x, off);
      res.y += __shfl_xor_sync(0xffffffffu, res.y, off);
      res.z += __shfl_xor_sync(0xffffffffu, res.z, off);
      res.w += __shfl_xor_sync(0xffffffffu, res.w, off);
    }
    if (part == 0) reinterpret_cast<float4*>(out)[ov4] = res;
  }
#pragma unroll
  for (int ii = 0; ii < IPER; ++ii) col4[static_cast<size_t>(i0 + ii) * dv4] = rs[ii];
}

// Launcher for the recurrent step.
inline void launch_delta(const float* q, const float* k, const float* v,
                         const float* beta, const float* g, float* st, float* out,
                         float* record, int record_slot, int record_width, int rows,
                         int heads, int dk, int dv, cudaStream_t stream) {
  if (record == nullptr && rows == 1 && dk == 128 && (dv % 8) == 0 && dv >= 8) {
    // BI-V100 cx4b10 冠军：4 warps/block，每 warp 处理 8 列 x 4 段（无屏障、无 smem）。
    constexpr int nw = 4;
    const int blocks_y = dv / (8 * nw) > 0 ? (dv + 8 * nw - 1) / (8 * nw) : 1;
    delta_warp_kernel<4, 8, 32><<<dim3(static_cast<unsigned>(heads),
                                       static_cast<unsigned>(blocks_y)),
                                  nw * 32, 0, stream>>>(
        q, k, v, beta, g, st, out, 1, heads, dk, dv);
    return;
  }
  int ncol = dv < CX_DELTA_THREADS / CX_DELTA_WAY ? dv : CX_DELTA_THREADS / CX_DELTA_WAY;
  int blocks_y = (dv + ncol - 1) / ncol;
  while ((int64_t)heads * blocks_y * rows < 64 && ncol >= 16 && (ncol % 2 == 0)) {
    ncol /= 2;
    blocks_y = (dv + ncol - 1) / ncol;
  }
  const int threads = ncol * CX_DELTA_WAY;
  const size_t smem = (size_t)(2 * dk + CX_DELTA_WAY * dv) * sizeof(float);
  delta_kernel<CX_DELTA_WAY><<<dim3(heads, blocks_y, rows), threads, smem, stream>>>(
      q, k, v, beta, g, st, out, record, record_slot, record_width, heads, dk, dv);
}

// 融合 delta 解码 + per-head RMSNorm + SiLU(z) 门控 -> bf16（BI-V100 cx4b12 冠军）：
//   sep_warp4 + rms_gated = 27.87 us/layer (0.669 ms/tok)
//   fused_WAY4_nc8_nw16_t512 = 21.10 us/layer (0.506 ms/tok)
// 1 block/head（512 线程 = 16 warps）覆盖整个 dv=128，零 d_out 落盘、省 24 次启动。
template <int WAY, int NCOL, int IPER, int NW, bool SIGMOID_GATE = false>
__global__ void delta_rms_gated_bf16_kernel(const float* __restrict__ q,
                                            const float* __restrict__ k,
                                            const float* __restrict__ v,
                                            const float* __restrict__ beta,
                                            const float* __restrict__ g,
                                            float* __restrict__ st,
                                            const float* __restrict__ norm_w,
                                            const float* __restrict__ z,
                                            uint16_t* __restrict__ out_bf16,
                                            int heads, int dk, int dv, float eps) {
  static_assert(WAY * NCOL == 32, "1 warp");
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int head = static_cast<int>(blockIdx.x);
  const int part = lane / NCOL;
  const int i0 = part * IPER;
  const float decay = __expf(g[head]);
  const float rate = beta[head];

  __shared__ float out_sh[128];
  __shared__ float red[32];

  for (int base_c = wid * NCOL; base_c < dv; base_c += NW * NCOL) {
    const int j = base_c + (lane & (NCOL - 1));
    float* col = st + static_cast<size_t>(head) * dk * dv + j;
    const float value = v[static_cast<size_t>(head) * dv + j];
    float rs[IPER];
    float kv = 0.f;
#pragma unroll
    for (int ii = 0; ii < IPER; ++ii) {
      const float sv = col[static_cast<size_t>(i0 + ii) * dv] * decay;
      rs[ii] = sv;
      kv = fmaf(sv, k[static_cast<size_t>(head) * dk + i0 + ii], kv);
    }
#pragma unroll
    for (int off = 16; off >= NCOL; off >>= 1) {
      kv += __shfl_xor_sync(0xffffffffu, kv, off);
    }
    const float delta = (value - kv) * rate;
    float res = 0.f;
#pragma unroll
    for (int ii = 0; ii < IPER; ++ii) {
      const float sv = fmaf(k[static_cast<size_t>(head) * dk + i0 + ii], delta, rs[ii]);
      col[static_cast<size_t>(i0 + ii) * dv] = sv;
      res = fmaf(sv, q[static_cast<size_t>(head) * dk + i0 + ii], res);
    }
#pragma unroll
    for (int off = 16; off >= NCOL; off >>= 1) {
      res += __shfl_xor_sync(0xffffffffu, res, off);
    }
    if (part == 0) out_sh[j] = res;
  }
  __syncthreads();

  float ss = 0.f;
  for (int d = static_cast<int>(threadIdx.x); d < dv; d += static_cast<int>(blockDim.x)) {
    const float val = out_sh[d];
    ss = fmaf(val, val, ss);
  }
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
  if (lane == 0) red[wid] = ss;
  __syncthreads();
  if (wid == 0) {
    float s = lane < NW ? red[lane] : 0.f;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) red[0] = rsqrtf(s / static_cast<float>(dv) + eps);
  }
  __syncthreads();
  const float inv = red[0];
  for (int d = static_cast<int>(threadIdx.x); d < dv; d += static_cast<int>(blockDim.x)) {
    const float gv = z[static_cast<size_t>(head) * dv + d];
    const float sig = 1.f / (1.f + __expf(-gv));
    const float gate_v = SIGMOID_GATE ? sig : (gv * sig);
    const float yv = out_sh[d] * inv * norm_w[d] * gate_v;
    const uint32_t u = __float_as_uint(yv);
    out_bf16[static_cast<size_t>(head) * dv + d] =
        static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
  }
}

// Direct FP16 (with subnormal FTZ) variant for ATG INT4-g128 __hfma2 lin_out:
// eliminates all 24 bf16_to_f16 kernel launches (~0.29 ms/tok saved!).
template <int WAY, int NCOL, int IPER, int NW, bool SIGMOID_GATE = false>
__global__ void delta_rms_gated_f16_kernel(const float* __restrict__ q,
                                           const float* __restrict__ k,
                                           const float* __restrict__ v,
                                           const float* __restrict__ beta,
                                           const float* __restrict__ g,
                                           float* __restrict__ st,
                                           const float* __restrict__ norm_w,
                                           const float* __restrict__ z,
                                           __half* __restrict__ out_f16,
                                           int heads, int dk, int dv, float eps) {
  static_assert(WAY * NCOL == 32, "1 warp");
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int head = static_cast<int>(blockIdx.x);
  const int part = lane / NCOL;
  const int i0 = part * IPER;
  const float decay = __expf(g[head]);
  const float rate = beta[head];

  __shared__ float out_sh[128];
  __shared__ float red[32];

  for (int base_c = wid * NCOL; base_c < dv; base_c += NW * NCOL) {
    const int j = base_c + (lane & (NCOL - 1));
    float* col = st + static_cast<size_t>(head) * dk * dv + j;
    const float value = v[static_cast<size_t>(head) * dv + j];
    float rs[IPER];
    float kv = 0.f;
#pragma unroll
    for (int ii = 0; ii < IPER; ++ii) {
      const float sv = col[static_cast<size_t>(i0 + ii) * dv] * decay;
      rs[ii] = sv;
      kv = fmaf(sv, k[static_cast<size_t>(head) * dk + i0 + ii], kv);
    }
#pragma unroll
    for (int off = 16; off >= NCOL; off >>= 1) {
      kv += __shfl_xor_sync(0xffffffffu, kv, off);
    }
    const float delta = (value - kv) * rate;
    float res = 0.f;
#pragma unroll
    for (int ii = 0; ii < IPER; ++ii) {
      const float sv = fmaf(k[static_cast<size_t>(head) * dk + i0 + ii], delta, rs[ii]);
      col[static_cast<size_t>(i0 + ii) * dv] = sv;
      res = fmaf(sv, q[static_cast<size_t>(head) * dk + i0 + ii], res);
    }
#pragma unroll
    for (int off = 16; off >= NCOL; off >>= 1) {
      res += __shfl_xor_sync(0xffffffffu, res, off);
    }
    if (part == 0) out_sh[j] = res;
  }
  __syncthreads();

  float ss = 0.f;
  for (int d = static_cast<int>(threadIdx.x); d < dv; d += static_cast<int>(blockDim.x)) {
    const float val = out_sh[d];
    ss = fmaf(val, val, ss);
  }
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
  if (lane == 0) red[wid] = ss;
  __syncthreads();
  if (wid == 0) {
    float s = lane < NW ? red[lane] : 0.f;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) red[0] = rsqrtf(s / static_cast<float>(dv) + eps);
  }
  __syncthreads();
  const float inv = red[0];
  for (int d = static_cast<int>(threadIdx.x); d < dv; d += static_cast<int>(blockDim.x)) {
    const float gv = z[static_cast<size_t>(head) * dv + d];
    const float sig = 1.f / (1.f + __expf(-gv));
    const float gate_v = SIGMOID_GATE ? sig : (gv * sig);
    const float yv = out_sh[d] * inv * norm_w[d] * gate_v;
    out_f16[static_cast<size_t>(head) * dv + d] =
        __float2half(fabsf(yv) < 6.103515625e-5f ? 0.f : yv);
  }
}
