// @file qwen4_ops.cu
// @brief CoreX (BI-V100 / ivcore10) fused kernels for Qwen4-Exp / Qwen4-35B-A3B.
//
// Strictly follows BI-V100 hardware constraints:
//   - No CUDA graphs, no cp.async, no fp64.
//   - Coalesced 4B/lane loads for GEMV, __hfma2 + 0x6400 magic bias for W4G128.
//   - Prefill uses a host plan for the batched path. Decode routes on device.
//   - FP16 subnormal FTZ on intermediate outputs feeding __hfma2 kernels.

#include "corex_tensor.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

namespace coffin {
namespace corex {

namespace {

__device__ __forceinline__ float q4_sig(float x) {
  return 1.f / (1.f + __expf(-x));
}

__device__ __forceinline__ float q4_silu(float x) {
  return x / (1.f + __expf(-x));
}

__device__ __forceinline__ float q4_bf16_to_f32(uint16_t b) {
  return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t q4_f32_to_bf16(float x) {
  const uint32_t u = __float_as_uint(x);
  return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

__device__ __forceinline__ __half q4_f32_to_f16_ftz(float x) {
  return __float2half(fabsf(x) < 6.103515625e-5f ? 0.f : x);
}

// Compute dot(w4[8*k8], xh[8*k8]) for a single packed uint32 (8 nibbles, q = nib - 8).
__device__ __forceinline__ float q4_dot8_h2(uint32_t pk, const __half2* __restrict__ xp,
                                            __half2 h_bias) {
  uint32_t u0 = ((pk & 0x0000000Fu) | ((pk & 0x000000F0u) << 12)) | 0x64006400u;
  uint32_t u1 = (((pk >> 8) & 0x0000000Fu) | (((pk >> 8) & 0x000000F0u) << 12)) | 0x64006400u;
  uint32_t u2 = (((pk >> 16) & 0x0000000Fu) | (((pk >> 16) & 0x000000F0u) << 12)) | 0x64006400u;
  uint32_t u3 = (((pk >> 24) & 0x0000000Fu) | (((pk >> 24) & 0x000000F0u) << 12)) | 0x64006400u;
  __half2 p = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&u0), h_bias), xp[0]);
  p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u1), h_bias), xp[1], p);
  p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u2), h_bias), xp[2], p);
  p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u3), h_bias), xp[3], p);
  const float2 pf = __half22float2(p);
  return pf.x + pf.y;
}

__device__ __forceinline__ float q4_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float q4_warp_max(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
  return v;
}

__device__ __forceinline__ float q4_block_sum(float v, float* red) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int nw = static_cast<int>(blockDim.x) >> 5;
  v = q4_warp_sum(v);
  if (lane == 0) red[wid] = v;
  __syncthreads();
  float tot = 0.f;
  if (wid == 0) {
    tot = (lane < nw) ? red[lane] : 0.f;
    tot = q4_warp_sum(tot);
    if (lane == 0) red[0] = tot;
  }
  __syncthreads();
  return red[0];
}

__device__ __forceinline__ float q4_block_max(float v, float* red) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int nw = static_cast<int>(blockDim.x) >> 5;
  v = q4_warp_max(v);
  if (lane == 0) red[wid] = v;
  __syncthreads();
  float tot = 0.f;
  if (wid == 0) {
    tot = (lane < nw) ? red[lane] : 0.f;
    tot = q4_warp_max(tot);
    if (lane == 0) red[0] = tot;
  }
  __syncthreads();
  return red[0];
}

// 1. Sigmoid-gated GDN prefill epilogues (Qwen4 output_gate_type = sigmoid)

__global__ void rms_norm_gated_oh_f16_sig_quant_i8_kernel(
    const __half* __restrict__ Oh,
    const float* __restrict__ w,
    const float* __restrict__ gate,
    int8_t* __restrict__ out_q,
    float* __restrict__ out_s,
    int T, int H, int NC, int C, int D, long long gate_stride, float eps) {
  extern __shared__ float smem[];
  const int row = static_cast<int>(blockIdx.x);
  if (row >= T) return;
  const int total_d = H * D;
  float* buf = smem;
  float* red = smem + total_d;
  const int cid = row / C;
  const int ci = row - cid * C;
  const int t = static_cast<int>(threadIdx.x);
  const int lane = t & 31;
  const int wid = t >> 5;
  const int nw = static_cast<int>(blockDim.x) >> 5;
  const float* gr = gate + static_cast<size_t>(row) * gate_stride;

  float amax = 0.f;
  for (int h = wid; h < H; h += nw) {
    const __half* xr = Oh + ((static_cast<size_t>(h) * NC + cid) * C + ci) * D;
    const float* gh = gr + static_cast<size_t>(h) * D;
    float* bh = buf + static_cast<size_t>(h) * D;
    if (D == 128) {
      float xv[4];
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float v = __half2float(xr[lane + k * 32]);
        xv[k] = v;
        ss = fmaf(v, v, ss);
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int d = lane + k * 32;
        const float y = xv[k] * inv * w[d] * q4_sig(gh[d]);
        bh[d] = y;
        amax = fmaxf(amax, fabsf(y));
      }
    } else {
      float ss = 0.f;
      for (int d = lane; d < D; d += 32) {
        const float v = __half2float(xr[d]);
        ss = fmaf(v, v, ss);
      }
      for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
      const float inv = rsqrtf(ss / static_cast<float>(D) + eps);
      for (int d = lane; d < D; d += 32) {
        const float y = __half2float(xr[d]) * inv * w[d] * q4_sig(gh[d]);
        bh[d] = y;
        amax = fmaxf(amax, fabsf(y));
      }
    }
  }
  const float mx = q4_block_max(amax, red);
  const float sc = fmaxf(mx, 1e-5f) / 127.0f;
  const float inv_sc = 1.0f / sc;
  if (t == 0) out_s[row] = sc;
  int8_t* qr = out_q + static_cast<size_t>(row) * total_d;
  for (int i = t; i < total_d; i += static_cast<int>(blockDim.x)) {
    int q = __float2int_rn(buf[i] * inv_sc);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    qr[i] = static_cast<int8_t>(q);
  }
}

__global__ void rms_norm_gated_sig_strided_kernel(
    const float* __restrict__ xp,
    const float* __restrict__ wp,
    const float* __restrict__ gatep,
    float* __restrict__ yp,
    int tokens, int num_v, int dv, long long gate_stride, float eps) {
  const int row = static_cast<int>(blockIdx.x);
  const int tok = row / num_v;
  const int h = row - tok * num_v;
  if (tok >= tokens) return;
  const float* xr = xp + static_cast<size_t>(row) * dv;
  const float* gr = gatep + static_cast<size_t>(tok) * gate_stride + static_cast<size_t>(h) * dv;
  float* yr = yp + static_cast<size_t>(row) * dv;
  __shared__ float red[32];
  float ss = 0.f;
  for (int d = static_cast<int>(threadIdx.x); d < dv; d += static_cast<int>(blockDim.x)) {
    const float v = xr[d];
    ss = fmaf(v, v, ss);
  }
  const float tot = q4_block_sum(ss, red);
  const float inv = rsqrtf(tot / static_cast<float>(dv) + eps);
  for (int d = static_cast<int>(threadIdx.x); d < dv; d += static_cast<int>(blockDim.x)) {
    yr[d] = xr[d] * inv * wp[d] * q4_sig(gr[d]);
  }
}

// 2. Conversions & Embedding lookup (BF16 -> F32 repeated across hc streams)

__global__ void embed_lookup_bf16_repeat_kernel(
    const uint16_t* __restrict__ table,
    const int32_t* __restrict__ ids,
    float* __restrict__ out,
    int T, int H, int hc) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  const int32_t tid = ids[t];
  const uint16_t* src = table + static_cast<size_t>(tid) * H;
  float* dst = out + static_cast<size_t>(t) * hc * H;
  for (int d = static_cast<int>(threadIdx.x); d < H; d += static_cast<int>(blockDim.x)) {
    const float v = q4_bf16_to_f32(src[d]);
    for (int c = 0; c < hc; ++c) {
      dst[static_cast<size_t>(c) * H + d] = v;
    }
  }
}

__global__ void bf16_to_f32_kernel(const uint16_t* __restrict__ in,
                                   float* __restrict__ out, long long n) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = q4_bf16_to_f32(in[i]);
}

__global__ void f16_to_f32_kernel(const __half* __restrict__ in,
                                  float* __restrict__ out, long long n) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) out[i] = __half2float(in[i]);
}

__global__ void quant_act_i8_from_f16_kernel(const __half* __restrict__ x,
                                             int8_t* __restrict__ q_out,
                                             float* __restrict__ s_out,
                                             int T, int K) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= T) return;
  const __half* xr = x + static_cast<size_t>(row) * K;
  __shared__ float red[32];
  float amax = 0.f;
  for (int k = static_cast<int>(threadIdx.x); k < K; k += static_cast<int>(blockDim.x)) {
    amax = fmaxf(amax, fabsf(__half2float(xr[k])));
  }
  const float mx = q4_block_max(amax, red);
  const float sc = fmaxf(mx, 1e-5f) / 127.0f;
  const float inv = 1.0f / sc;
  if (threadIdx.x == 0) s_out[row] = sc;
  int8_t* qr = q_out + static_cast<size_t>(row) * K;
  for (int k = static_cast<int>(threadIdx.x); k < K; k += static_cast<int>(blockDim.x)) {
    int q = __float2int_rn(__half2float(xr[k]) * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    qr[k] = static_cast<int8_t>(q);
  }
}

// 3. Hyper-connections: grouped zero-centered RMSNorm & fused read/inject
// Processes [T, hc, H] with optional outputs (f32 / f16 / bf16 / i8).
// When do_inject=true, fuses: x_out[t,c,d] = prev_xn[t,c,d] + inject[t,c] * h[t,d].
template <bool DO_INJECT>
__global__ void grouped_rms_zero_multi_kernel(
    const float* __restrict__ x_or_h,
    const float* __restrict__ prev_xn,
    const float* __restrict__ inject,
    const float* __restrict__ gain,
    float* __restrict__ x_out,
    float* __restrict__ xn_f32,
    __half* __restrict__ xn_f16,
    uint16_t* __restrict__ xn_bf16,
    int8_t* __restrict__ xn_q,
    float* __restrict__ xn_s,
    int T, int hc, int H, float eps) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  const int hcH = hc * H;
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int nw = static_cast<int>(blockDim.x) >> 5;
  __shared__ float red[32];
  __shared__ float group_inv[16];
  __shared__ float amax_sh;

  float row_amax = 0.f;
  // Compute each stream c independently (exact grouped RMSNorm).
  for (int c = 0; c < hc; ++c) {
    float ss = 0.f;
    const size_t base = static_cast<size_t>(t) * hcH + static_cast<size_t>(c) * H;
    const float ic = DO_INJECT ? inject[static_cast<size_t>(t) * hc + c] : 0.f;
    const float* hr = DO_INJECT ? (x_or_h + static_cast<size_t>(t) * H) : nullptr;
    for (int d = tid; d < H; d += static_cast<int>(blockDim.x)) {
      float xv;
      if (DO_INJECT) {
        xv = prev_xn[base + d] + ic * hr[d];
        if (x_out) x_out[base + d] = xv;
      } else {
        xv = x_or_h[base + d];
      }
      ss = fmaf(xv, xv, ss);
    }
    const float tot = q4_block_sum(ss, red);
    const float inv = rsqrtf(tot / static_cast<float>(H) + eps);
    if (tid == 0) group_inv[c] = inv;
    for (int d = tid; d < H; d += static_cast<int>(blockDim.x)) {
      float xv;
      if (DO_INJECT) {
        xv = x_out ? x_out[base + d] : (prev_xn[base + d] + ic * hr[d]);
      } else {
        xv = x_or_h[base + d];
      }
      const float y = xv * inv * gain[static_cast<size_t>(c) * H + d];
      if (xn_f32) xn_f32[base + d] = y;
      if (xn_f16) xn_f16[base + d] = q4_f32_to_f16_ftz(y);
      if (xn_bf16) xn_bf16[base + d] = q4_f32_to_bf16(y);
      row_amax = fmaxf(row_amax, fabsf(y));
    }
    __syncthreads();
  }
  if (xn_q && xn_s) {
    // Reduce amax across entire hcH row.
    float am = q4_warp_max(row_amax);
    if (lane == 0) red[wid] = am;
    __syncthreads();
    if (wid == 0) {
      float s = (lane < nw) ? red[lane] : 0.f;
      s = q4_warp_max(s);
      if (lane == 0) amax_sh = fmaxf(s, 1e-5f) / 127.0f;
    }
    __syncthreads();
    const float sc = amax_sh;
    const float inv_sc = 1.0f / sc;
    if (tid == 0) xn_s[t] = sc;
    int8_t* qr = xn_q + static_cast<size_t>(t) * hcH;
    for (int c = 0; c < hc; ++c) {
      const float inv = group_inv[c];
      const size_t base = static_cast<size_t>(t) * hcH + static_cast<size_t>(c) * H;
      const float ic = DO_INJECT ? inject[static_cast<size_t>(t) * hc + c] : 0.f;
      const float* hr = DO_INJECT ? (x_or_h + static_cast<size_t>(t) * H) : nullptr;
      for (int d = tid; d < H; d += static_cast<int>(blockDim.x)) {
        float y;
        if (xn_f32) {
          y = xn_f32[base + d];
        } else {
          float xv = DO_INJECT ? (x_out ? x_out[base + d] : (prev_xn[base + d] + ic * hr[d]))
                               : x_or_h[base + d];
          y = xv * inv * gain[static_cast<size_t>(c) * H + d];
        }
        int q = __float2int_rn(y * inv_sc);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        qr[static_cast<size_t>(c) * H + d] = static_cast<int8_t>(q);
      }
    }
  }
}

// Prefill has one quantization scale per token across all four streams.
// Eight warps per stream preserve the reduction tree of the generic kernel.
// Keep both the residual and the normalized vector in registers.
__global__ void hc_inject_rms_quant_kernel(
    const float* __restrict__ h, const float* prev, const float* __restrict__ inject,
    const float* __restrict__ gain, float* out, float* __restrict__ xn,
    int8_t* __restrict__ q, float* __restrict__ scale, float eps) {
  const int t = blockIdx.x, tid = threadIdx.x, c = tid / 256, d = tid % 256;
  const int base = t * 8192 + c * 2048 + d;
  const float g = inject[t * 4 + c];
  float x[8], ss = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    x[j] = prev[base + j * 256] + g * h[t * 2048 + d + j * 256];
    out[base + j * 256] = x[j];
    ss = fmaf(x[j], x[j], ss);
  }
  __shared__ float red[32];
  __shared__ float inv[4];
  ss = q4_warp_sum(ss);
  if ((tid & 31) == 0) red[tid >> 5] = ss;
  __syncthreads();
  if (d < 32) {
    float tot = q4_warp_sum(d < 8 ? red[c * 8 + d] : 0.f);
    if (d == 0) inv[c] = rsqrtf(tot / 2048.f + eps);
  }
  __syncthreads();
  float am = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    x[j] = x[j] * inv[c] * gain[c * 2048 + d + j * 256];
    xn[base + j * 256] = x[j];
    am = fmaxf(am, fabsf(x[j]));
  }
  const float sc = fmaxf(q4_block_max(am, red), 1e-5f) / 127.f;
  if (tid == 0) scale[t] = sc;
  const float inv_sc = 1.f / sc;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    q[base + j * 256] = static_cast<int8_t>(min(127, max(-127, __float2int_rn(x[j] * inv_sc))));
}

// 4-block parallel hc=4 RMSNorm: grid=(4, T), 1 block per stream!
// For H=2048, 256 threads -> only 8 floats/thread (ZERO reg spills, 4 SMs in parallel, 0 cross-stream sync!).
template <bool DO_INJECT>
__global__ void grouped_rms_zero_hc4_4blk_kernel(
    const float* __restrict__ x_or_h,
    const float* __restrict__ prev_xn,
    const float* __restrict__ inject,
    const float* __restrict__ gain,
    float* __restrict__ x_out,
    float* __restrict__ xn_f32,
    __half* __restrict__ xn_f16,
    uint16_t* __restrict__ xn_bf16,
    int T, int H, float eps) {
  const int c = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(blockIdx.y);
  if (c >= 4 || t >= T) return;
  const int tid = static_cast<int>(threadIdx.x);  // 256 threads = 8 warps
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int hcH = 4 * H;
  const size_t base = static_cast<size_t>(t) * hcH + static_cast<size_t>(c) * H;
  const float ic = DO_INJECT ? inject[static_cast<size_t>(t) * 4 + c] : 0.f;
  const float* hr = DO_INJECT ? (x_or_h + static_cast<size_t>(t) * H) : nullptr;
  __shared__ float s_red[8];

  if (H == 2048) {
    float xv[8];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d = tid + i * 256;
      const float v = DO_INJECT ? (prev_xn[base + d] + ic * hr[d]) : x_or_h[base + d];
      xv[i] = v;
      if (DO_INJECT && x_out) x_out[base + d] = v;
      ss = fmaf(v, v, ss);
    }
    ss = q4_warp_sum(ss);
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    const float tot = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) +
                      ((s_red[4] + s_red[5]) + (s_red[6] + s_red[7]));
    const float inv = rsqrtf(tot * (1.0f / 2048.0f) + eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int d = tid + i * 256;
      const float y = xv[i] * inv * gain[static_cast<size_t>(c) * 2048 + d];
      if (xn_f32) xn_f32[base + d] = y;
      if (xn_f16) xn_f16[base + d] = q4_f32_to_f16_ftz(y);
      if (xn_bf16) xn_bf16[base + d] = q4_f32_to_bf16(y);
    }
  }
}

// 512-thread (128 threads/stream) hc=4 RMSNorm: only 16 floats/thread for H=2048 -> zero reg spills!
template <bool DO_INJECT>
__global__ void grouped_rms_zero_hc4_t512_kernel(
    const float* __restrict__ x_or_h,
    const float* __restrict__ prev_xn,
    const float* __restrict__ inject,
    const float* __restrict__ gain,
    float* __restrict__ x_out,
    float* __restrict__ xn_f32,
    __half* __restrict__ xn_f16,
    uint16_t* __restrict__ xn_bf16,
    int T, int H, float eps) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  const int tid = static_cast<int>(threadIdx.x);  // 512 threads = 4 streams * 128 threads (4 warps)
  const int c = tid >> 7;         // 0..3
  const int tc = tid & 127;       // 0..127
  const int sw = tc >> 5;         // 0..3
  const int lane = tc & 31;       // 0..31
  const int hcH = 4 * H;
  const size_t base = static_cast<size_t>(t) * hcH + static_cast<size_t>(c) * H;
  const float ic = DO_INJECT ? inject[static_cast<size_t>(t) * 4 + c] : 0.f;
  const float* hr = DO_INJECT ? (x_or_h + static_cast<size_t>(t) * H) : nullptr;
  __shared__ float s_red[4][4];

  if (H == 2048) {
    float xv[16];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int d = tc + i * 128;
      const float v = DO_INJECT ? (prev_xn[base + d] + ic * hr[d]) : x_or_h[base + d];
      xv[i] = v;
      if (DO_INJECT && x_out) x_out[base + d] = v;
      ss = fmaf(v, v, ss);
    }
    ss = q4_warp_sum(ss);
    if (lane == 0) s_red[c][sw] = ss;
    __syncthreads();
    const float tot = (s_red[c][0] + s_red[c][1]) + (s_red[c][2] + s_red[c][3]);
    const float inv = rsqrtf(tot * (1.0f / 2048.0f) + eps);
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const int d = tc + i * 128;
      const float y = xv[i] * inv * gain[static_cast<size_t>(c) * 2048 + d];
      if (xn_f32) xn_f32[base + d] = y;
      if (xn_f16) xn_f16[base + d] = q4_f32_to_f16_ftz(y);
      if (xn_bf16) xn_bf16[base + d] = q4_f32_to_bf16(y);
    }
  }
}

// Parallel 4-stream grouped RMSNorm (hc=4): 2 warps (64 threads) per stream!
// ALL 4 streams normalize simultaneously with ZERO inter-stream barriers and
// register-cached xv (H=2048 -> 32 floats/thread) eliminating 2 HBM passes!
template <bool DO_INJECT>
__global__ void grouped_rms_zero_hc4_fast_kernel(
    const float* __restrict__ x_or_h,
    const float* __restrict__ prev_xn,
    const float* __restrict__ inject,
    const float* __restrict__ gain,
    float* __restrict__ x_out,
    float* __restrict__ xn_f32,
    __half* __restrict__ xn_f16,
    uint16_t* __restrict__ xn_bf16,
    int T, int H, float eps) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  const int tid = static_cast<int>(threadIdx.x);  // 256 threads = 4 streams * 64 threads
  const int c = tid >> 6;         // 0..3
  const int tc = tid & 63;        // 0..63
  const int sw = tc >> 5;         // 0 or 1 (sub-warp within stream)
  const int lane = tc & 31;       // 0..31
  const int hcH = 4 * H;
  const size_t base = static_cast<size_t>(t) * hcH + static_cast<size_t>(c) * H;
  const float ic = DO_INJECT ? inject[static_cast<size_t>(t) * 4 + c] : 0.f;
  const float* hr = DO_INJECT ? (x_or_h + static_cast<size_t>(t) * H) : nullptr;
  __shared__ float s_red[4][2];

  if (H == 2048) {
    float xv[32];
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int d = tc + i * 64;
      const float v = DO_INJECT ? (prev_xn[base + d] + ic * hr[d]) : x_or_h[base + d];
      xv[i] = v;
      if (DO_INJECT && x_out) x_out[base + d] = v;
      ss = fmaf(v, v, ss);
    }
    ss = q4_warp_sum(ss);
    if (lane == 0) s_red[c][sw] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_red[c][0] + s_red[c][1]) * (1.0f / 2048.0f) + eps);
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int d = tc + i * 64;
      const float y = xv[i] * inv * gain[static_cast<size_t>(c) * 2048 + d];
      if (xn_f32) xn_f32[base + d] = y;
      if (xn_f16) xn_f16[base + d] = q4_f32_to_f16_ftz(y);
      if (xn_bf16) xn_bf16[base + d] = q4_f32_to_bf16(y);
    }
  } else if (H == 2048) {
    // Fallback unreachable; placeholder removed
  }
}

// Decode HC read step 1:
//   blocks 0..R-1:         low_f16[r] = silu(dot_w4(down[r], xn_f16) / hc)
//   blocks 0..hc-1 (piggyback): inject[c] = 2 * sigmoid(dot_f32(write[c], xn_f32) / hc)
// Optimized: 32-bit coalesced float loads on write (float4 collapses on BI-V100!)
//            + zero tail wave (256 blocks = exact multiple of 16 SMs!).
__global__ void hc_down_write_i4_decode_kernel(
    const uint32_t* __restrict__ down_w4,
    const __half* __restrict__ down_gs,
    const float* __restrict__ write_f32,
    const __half* __restrict__ xn_f16,
    const float* __restrict__ xn_f32,
    __half* __restrict__ low_f16,
    float* __restrict__ inject_f32,
    int R, int hc, int hcH) {
  const int b = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  __shared__ float red[32];
  const float inv_hc = 1.0f / static_cast<float>(hc);

  if (b < R) {
    const int k8 = hcH >> 3;
    const int ng = hcH >> 7;
    const uint32_t* wr = down_w4 + static_cast<size_t>(b) * k8;
    const __half* sr = down_gs + static_cast<size_t>(b) * ng;
    const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);
    float acc = 0.f;
    if (k8 == 1024 && blockDim.x == 256) {
      // H=2048, hc=4 -> hcH=8192 -> k8=1024 (exact 4 loads/thread, issue all upfront for MLP!)
      const uint32_t p0 = wr[tid];
      const uint32_t p1 = wr[tid + 256];
      const uint32_t p2 = wr[tid + 512];
      const uint32_t p3 = wr[tid + 768];
      const float s0 = __half2float(sr[(tid * 8) >> 7]);
      const float s1 = __half2float(sr[((tid + 256) * 8) >> 7]);
      const float s2 = __half2float(sr[((tid + 512) * 8) >> 7]);
      const float s3 = __half2float(sr[((tid + 768) * 8) >> 7]);
      acc = fmaf(q4_dot8_h2(p0, reinterpret_cast<const __half2*>(xn_f16 + tid * 8), h_bias), s0, acc);
      acc = fmaf(q4_dot8_h2(p1, reinterpret_cast<const __half2*>(xn_f16 + (tid + 256) * 8), h_bias), s1, acc);
      acc = fmaf(q4_dot8_h2(p2, reinterpret_cast<const __half2*>(xn_f16 + (tid + 512) * 8), h_bias), s2, acc);
      acc = fmaf(q4_dot8_h2(p3, reinterpret_cast<const __half2*>(xn_f16 + (tid + 768) * 8), h_bias), s3, acc);
    } else {
      for (int k = tid; k < k8; k += static_cast<int>(blockDim.x)) {
        const int off = k * 8;
        const float d = q4_dot8_h2(wr[k], reinterpret_cast<const __half2*>(xn_f16 + off), h_bias);
        acc = fmaf(d, __half2float(sr[off >> 7]), acc);
      }
    }
    const float tot = q4_block_sum(acc, red);
    if (tid == 0) {
      low_f16[b] = q4_f32_to_f16_ftz(q4_silu(tot * inv_hc));
    }
  }
  // Piggyback write gate on blocks 0..hc-1 (eliminates 4-block tail wave on 16 SMs!).
  const int wc = (b < hc) ? b : -1;
  if (wc >= 0 && write_f32 && inject_f32) {
    const float* wr = write_f32 + static_cast<size_t>(wc) * hcH;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    int k = tid;
    for (; k + 3 * static_cast<int>(blockDim.x) < hcH; k += 4 * static_cast<int>(blockDim.x)) {
      const int s1 = static_cast<int>(blockDim.x);
      acc0 = fmaf(wr[k], xn_f32[k], acc0);
      acc1 = fmaf(wr[k + s1], xn_f32[k + s1], acc1);
      acc2 = fmaf(wr[k + 2 * s1], xn_f32[k + 2 * s1], acc2);
      acc3 = fmaf(wr[k + 3 * s1], xn_f32[k + 3 * s1], acc3);
    }
    for (; k < hcH; k += static_cast<int>(blockDim.x)) {
      acc0 = fmaf(wr[k], xn_f32[k], acc0);
    }
    const float tot = q4_block_sum((acc0 + acc1) + (acc2 + acc3), red);
    if (tid == 0) {
      inject_f32[wc] = 2.0f * q4_sig(tot * inv_hc);
    }
  }
}

// Decode HC read step 2 (ZERO smem, ZERO barriers, 100% register activation reuse!):
//   For R=256 (k8=32), every lane loads its 8 __half activation values ONCE into registers
//   and reuses them across all hc=4 streams!
__global__ void hc_up_mix_i4_decode_kernel(
    const uint32_t* __restrict__ up_w4,
    const __half* __restrict__ up_gs,
    const __half* __restrict__ low_f16,
    const float* __restrict__ xn_f32,
    __half* __restrict__ mixed_f16,
    uint16_t* __restrict__ mixed_bf16,
    float* __restrict__ mixed_f32,
    int hc, int H, int R) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int wpb = static_cast<int>(blockDim.x) >> 5;
  const int d = static_cast<int>(blockIdx.x) * wpb + wid;
  if (d >= H) return;

  const int k8 = R >> 3;
  const int ng = R >> 7;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);
  float mix = 0.f;
  if (k8 == 32 && hc == 4) {
    const int off = lane * 8;
    const __half2* xp = reinterpret_cast<const __half2*>(low_f16 + off);
    const __half2 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    const int g_idx = off >> 7;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const size_t row = static_cast<size_t>(c) * H + d;
      const uint32_t pk = up_w4[row * 32 + lane];
      const float sv = __half2float(up_gs[row * ng + g_idx]);
      uint32_t u0 = ((pk & 0xFu) | ((pk & 0xF0u) << 12)) | 0x64006400u;
      uint32_t u1 = (((pk >> 8) & 0xFu) | (((pk >> 8) & 0xF0u) << 12)) | 0x64006400u;
      uint32_t u2 = (((pk >> 16) & 0xFu) | (((pk >> 16) & 0xF0u) << 12)) | 0x64006400u;
      uint32_t u3 = (((pk >> 24) & 0xFu) | (((pk >> 24) & 0xF0u) << 12)) | 0x64006400u;
      __half2 p = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&u0), h_bias), x0);
      p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u1), h_bias), x1, p);
      p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u2), h_bias), x2, p);
      p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u3), h_bias), x3, p);
      const float2 pf = __half22float2(p);
      float acc = q4_warp_sum((pf.x + pf.y) * sv);
      if (lane == 0) mix = fmaf(q4_sig(acc), xn_f32[row], mix);
    }
  } else {
    for (int c = 0; c < hc; ++c) {
      const size_t row = static_cast<size_t>(c) * H + d;
      const uint32_t* wr = up_w4 + row * k8;
      const __half* sr = up_gs + row * ng;
      float acc = 0.f;
      for (int k = lane; k < k8; k += 32) {
        const int off = k * 8;
        const float dp = q4_dot8_h2(wr[k], reinterpret_cast<const __half2*>(low_f16 + off), h_bias);
        acc = fmaf(dp, __half2float(sr[off >> 7]), acc);
      }
      acc = q4_warp_sum(acc);
      if (lane == 0) mix = fmaf(q4_sig(acc), xn_f32[row], mix);
    }
  }
  if (lane == 0) {
    const float v = mix / static_cast<float>(hc);
    if (mixed_f32) mixed_f32[d] = v;
    if (mixed_f16) mixed_f16[d] = q4_f32_to_f16_ftz(v);
    if (mixed_bf16) mixed_bf16[d] = q4_f32_to_bf16(v);
  }
}

__global__ void silu_scale_quant_i8_kernel(const float* __restrict__ in, float scale,
                                           int8_t* __restrict__ out_q,
                                           float* __restrict__ out_s,
                                           int T, int R) {
  const int row = static_cast<int>(blockIdx.x);
  if (row >= T) return;
  const float* ir = in + static_cast<size_t>(row) * R;
  __shared__ float red[32];
  extern __shared__ float buf[];
  float amax = 0.f;
  for (int j = static_cast<int>(threadIdx.x); j < R; j += static_cast<int>(blockDim.x)) {
    const float y = q4_silu(ir[j] * scale);
    buf[j] = y;
    amax = fmaxf(amax, fabsf(y));
  }
  const float mx = q4_block_max(amax, red);
  const float sc = fmaxf(mx, 1e-5f) / 127.0f;
  const float inv = 1.0f / sc;
  if (threadIdx.x == 0) out_s[row] = sc;
  int8_t* qr = out_q + static_cast<size_t>(row) * R;
  for (int j = static_cast<int>(threadIdx.x); j < R; j += static_cast<int>(blockDim.x)) {
    int q = __float2int_rn(buf[j] * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    qr[j] = static_cast<int8_t>(q);
  }
}

__global__ void hc_write_gate_f32_kernel(const float* __restrict__ write_w,
                                         const float* __restrict__ xn,
                                         float* __restrict__ inject,
                                         int T, int hc, int hcH) {
  const int t = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x);
  if (t >= T || c >= hc) return;
  const float* wr = write_w + static_cast<size_t>(c) * hcH;
  const float* xr = xn + static_cast<size_t>(t) * hcH;
  __shared__ float red[32];
  float acc = 0.f;
  for (int k = static_cast<int>(threadIdx.x); k < hcH; k += static_cast<int>(blockDim.x)) {
    acc = fmaf(wr[k], xr[k], acc);
  }
  const float tot = q4_block_sum(acc, red);
  if (threadIdx.x == 0) {
    inject[static_cast<size_t>(t) * hc + c] = 2.0f * q4_sig(tot / static_cast<float>(hc));
  }
}

// Preserve the W8A8 scale order and the four-stream FMA chain. A row stays
// in registers through quantization, so the [T,8192] fp32 up buffer is unused.
__global__ void hc_mix_i32_kernel(const int32_t* __restrict__ up, int ldc,
                                   const float* __restrict__ xs, const float* __restrict__ ws,
                                   const float* __restrict__ xn, float* __restrict__ mixed,
                                   __half* __restrict__ mixed_f16, int8_t* __restrict__ q,
                                   float* __restrict__ scales) {
  const int t = blockIdx.x, tid = threadIdx.x;
  const float sx = xs[t];
  const int32_t* u = up + static_cast<size_t>(t) * ldc;
  const float* x = xn + static_cast<size_t>(t) * 8192;
  const size_t off = static_cast<size_t>(t) * 2048 + tid;
  float v[8], amax = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    float sum = 0.f;
    // CoreX clang changes rounding in this FMA chain if it is unrolled.
#pragma unroll 1
    for (int c = 0; c < 4; ++c) {
      const int j = c * 2048 + i * 256 + tid;
      const float gate = static_cast<float>(u[j]) * sx * ws[j];
      sum = fmaf(q4_sig(gate), x[j], sum);
    }
    v[i] = sum * 0.25f;
    mixed[off + i * 256] = v[i];
    mixed_f16[off + i * 256] = q4_f32_to_f16_ftz(v[i]);
    amax = fmaxf(amax, fabsf(v[i]));
  }
  {
    __shared__ float red[8];
    const float sc = fmaxf(q4_block_max(amax, red), 1e-5f) / 127.f;
    if (tid == 0) scales[t] = sc;
    const float inv = 1.f / sc;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int val = __float2int_rn(v[i] * inv);
      q[off + i * 256] = static_cast<int8_t>(max(-127, min(127, val)));
    }
  }
}

__global__ void hc_up_mix_prefill_kernel(const float* __restrict__ up,
                                         const float* __restrict__ xn,
                                         float* __restrict__ mixed_f32,
                                         __half* __restrict__ mixed_f16,
                                         int8_t* __restrict__ mixed_q,
                                         float* __restrict__ mixed_s,
                                         int T, int hc, int H) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  const int hcH = hc * H;
  const float inv_hc = 1.0f / static_cast<float>(hc);
  const float* ur = up + static_cast<size_t>(t) * hcH;
  const float* xr = xn + static_cast<size_t>(t) * hcH;
  extern __shared__ float buf[];
  __shared__ float red[32];
  float amax = 0.f;
  for (int d = static_cast<int>(threadIdx.x); d < H; d += static_cast<int>(blockDim.x)) {
    float s = 0.f;
    for (int c = 0; c < hc; ++c) {
      const size_t idx = static_cast<size_t>(c) * H + d;
      s = fmaf(q4_sig(ur[idx]), xr[idx], s);
    }
    const float v = s * inv_hc;
    if (mixed_f32) mixed_f32[static_cast<size_t>(t) * H + d] = v;
    if (mixed_f16) mixed_f16[static_cast<size_t>(t) * H + d] = q4_f32_to_f16_ftz(v);
    if (mixed_q) {
      buf[d] = v;
      amax = fmaxf(amax, fabsf(v));
    }
  }
  if (mixed_q && mixed_s) {
    const float mx = q4_block_max(amax, red);
    const float sc = fmaxf(mx, 1e-5f) / 127.0f;
    const float inv = 1.0f / sc;
    if (threadIdx.x == 0) mixed_s[t] = sc;
    int8_t* qr = mixed_q + static_cast<size_t>(t) * H;
    for (int d = static_cast<int>(threadIdx.x); d < H; d += static_cast<int>(blockDim.x)) {
      int q = __float2int_rn(buf[d] * inv);
      if (q > 127) q = 127;
      if (q < -127) q = -127;
      qr[d] = static_cast<int8_t>(q);
    }
  }
}

__global__ void hc_inject_f32_kernel(const float* __restrict__ h,
                                     const float* __restrict__ prev_xn,
                                     const float* __restrict__ inject,
                                     float* __restrict__ x_out,
                                     int T, int hc, int H) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  const int hcH = hc * H;
  const float* hr = h + static_cast<size_t>(t) * H;
  const float* px = prev_xn + static_cast<size_t>(t) * hcH;
  float* xo = x_out + static_cast<size_t>(t) * hcH;
  for (int c = 0; c < hc; ++c) {
    const float ic = inject[static_cast<size_t>(t) * hc + c];
    for (int d = static_cast<int>(threadIdx.x); d < H; d += static_cast<int>(blockDim.x)) {
      xo[static_cast<size_t>(c) * H + d] = px[static_cast<size_t>(c) * H + d] + ic * hr[d];
    }
  }
}

// 4. MoE Router + Shared Expert

__global__ void silu_scale_f32_inplace_kernel(float* __restrict__ buf, float scale, long long n) {
  const long long i = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) buf[i] = q4_silu(buf[i] * scale);
}

// Quantize F32 matrix [rows, K] -> INT8 per-row + F32 scale (for compact router!).
__global__ void quant_f32_to_i8_per_row_kernel(const float* __restrict__ in,
                                                 int8_t* __restrict__ out_q,
                                                 float* __restrict__ out_s,
                                                 long long rows, long long K) {
  const long long r = static_cast<long long>(blockIdx.x);
  if (r >= rows) return;
  const float* ir = in + r * K;
  __shared__ float red[32];
  float amax = 0.f;
  for (long long k = threadIdx.x; k < K; k += blockDim.x) {
    amax = fmaxf(amax, fabsf(ir[k]));
  }
  const float mx = q4_block_max(amax, red);
  const float sc = fmaxf(mx, 1e-8f) / 127.0f;
  const float inv = 1.0f / sc;
  if (threadIdx.x == 0) out_s[r] = sc;
  int8_t* qr = out_q + r * K;
  for (long long k = threadIdx.x; k < K; k += blockDim.x) {
    int q = __float2int_rn(ir[k] * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    qr[k] = static_cast<int8_t>(q);
  }
}

// Fast INT8 per-row router logits kernel (21 MB total vs 84 MB F32 -> 4x less HBM!).
// Zero shared memory, zero barriers: L1/L2 caches 8 KB x[H], coalesced uint32_t (4 int8/lane).
__global__ void moe_router_logits_i8_nosmem_kernel(const int8_t* __restrict__ router_w,
                                                   const float* __restrict__ router_s,
                                                   const float* __restrict__ x,
                                                   float* __restrict__ logits,
                                                   int T, int E, int H) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int wpb = static_cast<int>(blockDim.x) >> 5;
  const int e = static_cast<int>(blockIdx.x) * wpb + wid;
  const int t = static_cast<int>(blockIdx.y);
  if (t >= T || e >= E) return;
  const float* xr = x + static_cast<size_t>(t) * H;
  const int k4 = H >> 2;
  const uint32_t* w4 = reinterpret_cast<const uint32_t*>(router_w + static_cast<size_t>(e) * H);
  float acc0 = 0.f, acc1 = 0.f;
  for (int k = lane; k < k4; k += 32) {
    const uint32_t pk = w4[k];
    const int off = k << 2;
    acc0 = fmaf(static_cast<float>(static_cast<int8_t>(pk & 0xFFu)), xr[off],
                fmaf(static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu)), xr[off + 1], acc0));
    acc1 = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu)), xr[off + 2],
                fmaf(static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu)), xr[off + 3], acc1));
  }
  const float acc = q4_warp_sum(acc0 + acc1);
  if (lane == 0) logits[static_cast<size_t>(t) * E + e] = acc * router_s[e];
}

// Fast INT8 per-row router logits kernel (21 MB total vs 84 MB F32 -> 4x less HBM!).
// Loads x[H] into shared memory once per block, then reads packed uint32_t (4 int8/lane coalesced).
__global__ void moe_router_logits_i8_kernel(const int8_t* __restrict__ router_w,
                                            const float* __restrict__ router_s,
                                            const float* __restrict__ x,
                                            float* __restrict__ logits,
                                            int T, int E, int H) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int wpb = static_cast<int>(blockDim.x) >> 5;
  const int e = static_cast<int>(blockIdx.x) * wpb + wid;
  const int t = static_cast<int>(blockIdx.y);
  if (t >= T) return;
  extern __shared__ float sx[];
  const float* xr = x + static_cast<size_t>(t) * H;
  for (int i = tid; i < H; i += static_cast<int>(blockDim.x)) sx[i] = xr[i];
  __syncthreads();
  if (e >= E) return;

  const int k4 = H >> 2;
  const uint32_t* w4 = reinterpret_cast<const uint32_t*>(router_w + static_cast<size_t>(e) * H);
  float acc0 = 0.f, acc1 = 0.f;
  for (int k = lane; k < k4; k += 32) {
    const uint32_t pk = w4[k];
    const int off = k << 2;
    const float w0 = static_cast<float>(static_cast<int8_t>(pk & 0xFFu));
    const float w1 = static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu));
    const float w2 = static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu));
    const float w3 = static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu));
    acc0 = fmaf(w0, sx[off], fmaf(w1, sx[off + 1], acc0));
    acc1 = fmaf(w2, sx[off + 2], fmaf(w3, sx[off + 3], acc1));
  }
  const float acc = q4_warp_sum(acc0 + acc1);
  if (lane == 0) logits[static_cast<size_t>(t) * E + e] = acc * router_s[e];
}

// Fast standalone W4G128 TPR=64 GEMV (for K=512 shared_down -> 1 uint32/thread, 512 blocks!).
template <int BLOCK_TH>
__global__ void gemv_i4_g128_h2_tpr64_kernel(const uint32_t* __restrict__ w4,
                                             const __half* __restrict__ gs,
                                             const __half* __restrict__ x_f16,
                                             float* __restrict__ y_f32,
                                             int N, int K) {
  constexpr int RPB = BLOCK_TH / 64;
  const int rloc = static_cast<int>(threadIdx.x) >> 6;
  const int tid_r = static_cast<int>(threadIdx.x) & 63;
  const int sw = tid_r >> 5;
  const int lane = tid_r & 31;
  const int row = static_cast<int>(blockIdx.x) * RPB + rloc;
  const int k8 = K >> 3;
  const int ng = K >> 7;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);
  __shared__ float s_red[RPB][2];
  float acc = 0.f;
  if (row < N) {
    const uint32_t* wr = w4 + static_cast<size_t>(row) * k8;
    const __half* sr = gs + static_cast<size_t>(row) * ng;
    for (int k = tid_r; k < k8; k += 64) {
      const int off = k * 8;
      const float dp = q4_dot8_h2(wr[k], reinterpret_cast<const __half2*>(x_f16 + off), h_bias);
      acc = fmaf(dp, __half2float(sr[off >> 7]), acc);
    }
  }
  acc = q4_warp_sum(acc);
  if (lane == 0) s_red[rloc][sw] = acc;
  __syncthreads();
  if (row < N && tid_r == 0) y_f32[row] = s_red[rloc][0] + s_red[rloc][1];
}

// Fast tiled hc_write_gate_f32 (avoids re-reading write_f32 T times in prefill!).
// grid = (ceil(T / 32), hc), block = 256 (1 thread/token for 32 tokens? No, 8 warps = 8 tokens/block!)
// Wait: better 1 block handles BT=64 tokens, loads write[c, k] ONCE per k-chunk and multiplies all BT tokens!
__global__ void hc_write_gate_f32_tiled_kernel(const float* __restrict__ write_w,
                                               const float* __restrict__ xn,
                                               float* __restrict__ inject,
                                               int T, int hc, int hcH) {
  constexpr int BT = 16;
  const int t0 = static_cast<int>(blockIdx.x) * BT;
  const int c = static_cast<int>(blockIdx.y);
  if (c >= hc || t0 >= T) return;
  const int tcnt = min(BT, T - t0);
  const int tid = static_cast<int>(threadIdx.x);  // 256 threads
  const float* wr = write_w + static_cast<size_t>(c) * hcH;
  float acc[BT];
#pragma unroll
  for (int m = 0; m < BT; ++m) acc[m] = 0.f;
  for (int k = tid; k < hcH; k += static_cast<int>(blockDim.x)) {
    const float wv = wr[k];
#pragma unroll
    for (int m = 0; m < BT; ++m) {
      if (m < tcnt) acc[m] = fmaf(wv, xn[static_cast<size_t>(t0 + m) * hcH + k], acc[m]);
    }
  }
  __shared__ float red[32];
  const float inv_hc = 1.0f / static_cast<float>(hc);
  for (int m = 0; m < tcnt; ++m) {
    const float tot = q4_block_sum(acc[m], red);
    if (tid == 0) inject[static_cast<size_t>(t0 + m) * hc + c] = 2.0f * q4_sig(tot * inv_hc);
  }
}

// Fast FUSED routed + shared gate_up + silu decode!
// blockIdx.y = 0..top_k-1 -> routed expert sel[j] -> inter_f16[j, i]
// blockIdx.y = top_k      -> shared expert        -> sh_inter_f16[i]
// Saves 40 kernel launches/token!
template <int BLOCK_TH>
__global__ void moe_w4g128_gu_silu_fused_decode_kernel(
    const uint32_t* __restrict__ gu_w4,
    const __half* __restrict__ gu_gs,
    const uint32_t* __restrict__ sh_gu_w4,
    const __half* __restrict__ sh_gu_gs,
    const __half* __restrict__ x_f16,
    const int32_t* __restrict__ sel,
    __half* __restrict__ inter_f16,
    __half* __restrict__ sh_inter_f16,
    int top_k, int I, int H) {
  constexpr int RPB = BLOCK_TH / 64;
  const int j = static_cast<int>(blockIdx.y);
  const bool is_shared = (j == top_k);
  if (j > top_k) return;
  const int rloc = static_cast<int>(threadIdx.x) >> 6;
  const int tid_r = static_cast<int>(threadIdx.x) & 63;
  const int sw = tid_r >> 5;
  const int lane = tid_r & 31;
  const int i = static_cast<int>(blockIdx.x) * RPB + rloc;
  const int k8 = H >> 3;
  const int ng = H >> 7;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);
  __shared__ float sg_red[RPB][2];
  __shared__ float su_red[RPB][2];

  float ag = 0.f, au = 0.f;
  if (i < I) {
    const uint32_t* base_w = is_shared ? sh_gu_w4 : (gu_w4 + static_cast<size_t>(sel[j]) * (2 * I) * k8);
    const __half* base_s = is_shared ? sh_gu_gs : (gu_gs + static_cast<size_t>(sel[j]) * (2 * I) * ng);
    const uint32_t* wg = base_w + static_cast<size_t>(i) * k8;
    const uint32_t* wu = base_w + static_cast<size_t>(i + I) * k8;
    const __half* sg = base_s + static_cast<size_t>(i) * ng;
    const __half* su = base_s + static_cast<size_t>(i + I) * ng;
    if (k8 == 256) {
      const uint32_t g0 = wg[tid_r], g1 = wg[tid_r + 64], g2 = wg[tid_r + 128], g3 = wg[tid_r + 192];
      const uint32_t u0 = wu[tid_r], u1 = wu[tid_r + 64], u2 = wu[tid_r + 128], u3 = wu[tid_r + 192];
      const int gb = (tid_r * 8) >> 7;
      const float sg0 = __half2float(sg[gb]), sg1 = __half2float(sg[gb + 4]);
      const float sg2 = __half2float(sg[gb + 8]), sg3 = __half2float(sg[gb + 12]);
      const float su0 = __half2float(su[gb]), su1 = __half2float(su[gb + 4]);
      const float su2 = __half2float(su[gb + 8]), su3 = __half2float(su[gb + 12]);
      const __half2* xp0 = reinterpret_cast<const __half2*>(x_f16 + tid_r * 8);
      const __half2* xp1 = reinterpret_cast<const __half2*>(x_f16 + (tid_r + 64) * 8);
      const __half2* xp2 = reinterpret_cast<const __half2*>(x_f16 + (tid_r + 128) * 8);
      const __half2* xp3 = reinterpret_cast<const __half2*>(x_f16 + (tid_r + 192) * 8);
      ag = fmaf(q4_dot8_h2(g0, xp0, h_bias), sg0, ag);
      au = fmaf(q4_dot8_h2(u0, xp0, h_bias), su0, au);
      ag = fmaf(q4_dot8_h2(g1, xp1, h_bias), sg1, ag);
      au = fmaf(q4_dot8_h2(u1, xp1, h_bias), su1, au);
      ag = fmaf(q4_dot8_h2(g2, xp2, h_bias), sg2, ag);
      au = fmaf(q4_dot8_h2(u2, xp2, h_bias), su2, au);
      ag = fmaf(q4_dot8_h2(g3, xp3, h_bias), sg3, ag);
      au = fmaf(q4_dot8_h2(u3, xp3, h_bias), su3, au);
    } else {
      for (int k = tid_r; k < k8; k += 64) {
        const int off = k * 8;
        const __half2* xp = reinterpret_cast<const __half2*>(x_f16 + off);
        ag = fmaf(q4_dot8_h2(wg[k], xp, h_bias), __half2float(sg[off >> 7]), ag);
        au = fmaf(q4_dot8_h2(wu[k], xp, h_bias), __half2float(su[off >> 7]), au);
      }
    }
  }
  ag = q4_warp_sum(ag);
  au = q4_warp_sum(au);
  if (lane == 0) { sg_red[rloc][sw] = ag; su_red[rloc][sw] = au; }
  __syncthreads();
  if (i < I && tid_r == 0) {
    const __half out_v = q4_f32_to_f16_ftz(q4_silu(sg_red[rloc][0] + sg_red[rloc][1]) *
                                           (su_red[rloc][0] + su_red[rloc][1]));
    if (is_shared) sh_inter_f16[i] = out_v;
    else inter_f16[static_cast<size_t>(j) * I + i] = out_v;
  }
}

// Fast FUSED routed + shared down + shared_gate_add decode (TPR=32, 8 rows/block)!
// Saves 80 kernel launches/token (eliminates shared_down + shared_gate_add)!
template <int BLOCK_TH>
__global__ void moe_w4g128_down_fused_decode_tpr32_kernel(
    const uint32_t* __restrict__ dn_w4,
    const __half* __restrict__ dn_gs,
    const uint32_t* __restrict__ sh_dn_w4,
    const __half* __restrict__ sh_dn_gs,
    const __half* __restrict__ inter_f16,
    const __half* __restrict__ sh_inter_f16,
    const int32_t* __restrict__ sel,
    const float* __restrict__ wgt,
    const float* __restrict__ x_f32,
    const float* __restrict__ sh_gate_w_f32,
    float* __restrict__ out_f32,
    int top_k, int H, int I) {
  constexpr int RPB = BLOCK_TH / 32;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int d = static_cast<int>(blockIdx.x) * RPB + wid;
  const int k8 = I >> 3;
  const int ng = I >> 7;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);

  // Compute shared_gate scalar gs = sigmoid(dot(x_f32, sh_gate_w_f32)) once per block (L2-hot 8 KB!)
  __shared__ float s_red[32];
  __shared__ float s_gs;
  float gdot = 0.f;
  for (int k = tid; k < H; k += BLOCK_TH) {
    gdot = fmaf(x_f32[k], sh_gate_w_f32[k], gdot);
  }
  gdot = q4_warp_sum(gdot);
  if (lane == 0) s_red[wid] = gdot;
  __syncthreads();
  if (wid == 0) {
    float tot = (lane < RPB) ? s_red[lane] : 0.f;
    tot = q4_warp_sum(tot);
    if (lane == 0) s_gs = q4_sig(tot);
  }
  __syncthreads();

  float total = 0.f;
  if (d < H) {
    // 1. Shared expert contribution (always warm!)
    {
      const uint32_t* wd = sh_dn_w4 + static_cast<size_t>(d) * k8;
      const __half* sd = sh_dn_gs + static_cast<size_t>(d) * ng;
      float acc = 0.f;
      for (int k = lane; k < k8; k += 32) {
        const int off = k * 8;
        acc = fmaf(q4_dot8_h2(wd[k], reinterpret_cast<const __half2*>(sh_inter_f16 + off), h_bias),
                   __half2float(sd[off >> 7]), acc);
      }
      total = fmaf(s_gs, acc, total);
    }
    // 2. Routed experts j=0..top_k-1
    for (int j = 0; j < top_k; ++j) {
      const int e = sel[j];
      const uint32_t* wd = dn_w4 + (static_cast<size_t>(e) * H + d) * k8;
      const __half* sd = dn_gs + (static_cast<size_t>(e) * H + d) * ng;
      const __half* xj = inter_f16 + static_cast<size_t>(j) * I;
      float acc = 0.f;
      for (int k = lane; k < k8; k += 32) {
        const int off = k * 8;
        acc = fmaf(q4_dot8_h2(wd[k], reinterpret_cast<const __half2*>(xj + off), h_bias),
                   __half2float(sd[off >> 7]), acc);
      }
      total = fmaf(wgt[j], acc, total);
    }
  }
  total = q4_warp_sum(total);
  if (d < H && lane == 0) out_f32[d] = total;
}

// Fast TPR=16 specialization for I=128 (TP4: k8=16, ng=1 -> 100% lane utilization, 2x fewer warps!).
template <int BLOCK_TH>
__global__ void moe_w4g128_down_fused_decode_tpr16_kernel(
    const uint32_t* __restrict__ dn_w4,
    const __half* __restrict__ dn_gs,
    const uint32_t* __restrict__ sh_dn_w4,
    const __half* __restrict__ sh_dn_gs,
    const __half* __restrict__ inter_f16,
    const __half* __restrict__ sh_inter_f16,
    const int32_t* __restrict__ sel,
    const float* __restrict__ wgt,
    const float* __restrict__ x_f32,
    const float* __restrict__ sh_gate_w_f32,
    float* __restrict__ out_f32,
    int top_k, int H) {
  constexpr int RPB = BLOCK_TH / 16;
  constexpr int k8 = 16;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int k = lane & 15;
  const int d = static_cast<int>(blockIdx.x) * RPB + (tid >> 4);
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);

  __shared__ float s_red[32];
  __shared__ float s_gs;
  float gdot = 0.f;
  for (int kk = tid; kk < H; kk += BLOCK_TH) {
    gdot = fmaf(x_f32[kk], sh_gate_w_f32[kk], gdot);
  }
  gdot = q4_warp_sum(gdot);
  if (lane == 0) s_red[wid] = gdot;
  __syncthreads();
  if (wid == 0) {
    float tot = (lane < (BLOCK_TH >> 5)) ? s_red[lane] : 0.f;
    tot = q4_warp_sum(tot);
    if (lane == 0) s_gs = q4_sig(tot);
  }
  __syncthreads();

  float total = 0.f;
  if (d < H) {
    const int off = k * 8;
    const float sh_d = q4_dot8_h2(
        sh_dn_w4[static_cast<size_t>(d) * k8 + k],
        reinterpret_cast<const __half2*>(sh_inter_f16 + off), h_bias);
    total = fmaf(s_gs * __half2float(sh_dn_gs[d]), sh_d, total);
    for (int j = 0; j < top_k; ++j) {
      const int e = sel[j];
      const size_t row = static_cast<size_t>(e) * H + d;
      const float rd = q4_dot8_h2(
          dn_w4[row * k8 + k],
          reinterpret_cast<const __half2*>(inter_f16 + static_cast<size_t>(j) * 128 + off), h_bias);
      total = fmaf(wgt[j] * __half2float(dn_gs[row]), rd, total);
    }
  }
#pragma unroll
  for (int o = 8; o > 0; o >>= 1) total += __shfl_xor_sync(0xffffffffu, total, o);
  if (d < H && (lane & 15) == 0) out_f32[d] = total;
}

__global__ void hc_write_sigmoid_inplace_kernel(float* __restrict__ inj, int n, float inv_hc) {
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (i < n) inj[i] = 2.0f * q4_sig(inj[i] * inv_hc);
}

__global__ void moe_shared_gate_silu_f16_from_f16_kernel(const __half* __restrict__ gu,
                                                         __half* __restrict__ inter,
                                                         int T, int S) {
  const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int total = T * S;
  if (idx >= total) return;
  const int t = idx / S;
  const int i = idx - t * S;
  const float g = __half2float(gu[static_cast<size_t>(t) * 2 * S + i]);
  const float u = __half2float(gu[static_cast<size_t>(t) * 2 * S + S + i]);
  inter[idx] = q4_f32_to_f16_ftz(q4_silu(g) * u);
}

template <int BLOCK_TH>
__global__ void moe_w4g128_gu_silu_fused_decode_tpr32_kernel(
    const uint32_t* __restrict__ gu_w4,
    const __half* __restrict__ gu_gs,
    const uint32_t* __restrict__ sh_gu_w4,
    const __half* __restrict__ sh_gu_gs,
    const __half* __restrict__ x_f16,
    const int32_t* __restrict__ sel,
    __half* __restrict__ inter_f16,
    __half* __restrict__ sh_inter_f16,
    int top_k, int I, int H) {
  constexpr int RPB = BLOCK_TH / 32;
  const int j = static_cast<int>(blockIdx.y);
  const bool is_shared = (j == top_k);
  if (j > top_k) return;
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int i = static_cast<int>(blockIdx.x) * RPB + wid;
  const int k8 = H >> 3;
  const int ng = H >> 7;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);
  float ag = 0.f, au = 0.f;
  if (i < I) {
    const uint32_t* base_w = is_shared ? sh_gu_w4 : (gu_w4 + static_cast<size_t>(sel[j]) * (2 * I) * k8);
    const __half* base_s = is_shared ? sh_gu_gs : (gu_gs + static_cast<size_t>(sel[j]) * (2 * I) * ng);
    const uint32_t* wg = base_w + static_cast<size_t>(i) * k8;
    const uint32_t* wu = base_w + static_cast<size_t>(i + I) * k8;
    const __half* sg = base_s + static_cast<size_t>(i) * ng;
    const __half* su = base_s + static_cast<size_t>(i + I) * ng;
    for (int k = lane; k < k8; k += 32) {
      const int off = k * 8;
      const __half2* xp = reinterpret_cast<const __half2*>(x_f16 + off);
      ag = fmaf(q4_dot8_h2(wg[k], xp, h_bias), __half2float(sg[off >> 7]), ag);
      au = fmaf(q4_dot8_h2(wu[k], xp, h_bias), __half2float(su[off >> 7]), au);
    }
  }
  ag = q4_warp_sum(ag);
  au = q4_warp_sum(au);
  if (i < I && lane == 0) {
    const __half out_v = q4_f32_to_f16_ftz(q4_silu(ag) * au);
    if (is_shared) sh_inter_f16[i] = out_v;
    else inter_f16[static_cast<size_t>(j) * I + i] = out_v;
  }
}

// Single-expert range W4G128 kernels for tiny cnt (<32) experts in prefill (BM=4 weight reuse!).
template <bool TILED>
__global__ void moe_w4g128_gu_silu_one_range_kernel(
    const uint32_t* __restrict__ gu_w4,
    const __half* __restrict__ gu_gs,
    const __half* __restrict__ x_sorted,
    __half* __restrict__ inter_sorted,
    int p0, int cnt, int I, int H, const int32_t* tiles) {
  constexpr int BM = 4;
  if (TILED) {
    const int32_t* tile = tiles + blockIdx.y * 3;
    const size_t row = static_cast<size_t>(tile[0]) * (2 * I);
    gu_w4 += row * (H >> 3);
    gu_gs += row * (H >> 7);
    p0 = tile[1];
    cnt = tile[2];
  }
  const int rloc = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int i = static_cast<int>(blockIdx.x) * 8 + rloc;
  const int m0 = TILED ? 0 : static_cast<int>(blockIdx.y) * BM;
  if (i >= I || m0 >= cnt) return;
  const int mcnt = min(BM, cnt - m0);
  const int k8 = H >> 3;
  const int ng = H >> 7;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);
  const uint32_t* wg = gu_w4 + static_cast<size_t>(i) * k8;
  const uint32_t* wu = gu_w4 + static_cast<size_t>(i + I) * k8;
  const __half* sg = gu_gs + static_cast<size_t>(i) * ng;
  const __half* su = gu_gs + static_cast<size_t>(i + I) * ng;
  float ag[BM] = {0.f, 0.f, 0.f, 0.f};
  float au[BM] = {0.f, 0.f, 0.f, 0.f};
  for (int k = lane; k < k8; k += 32) {
    const int off = k * 8;
    const uint32_t pkg = wg[k];
    const uint32_t pku = wu[k];
    const float sgv = __half2float(sg[off >> 7]);
    const float suv = __half2float(su[off >> 7]);
    uint32_t g0 = ((pkg & 0xFu) | ((pkg & 0xF0u) << 12)) | 0x64006400u;
    uint32_t g1 = (((pkg >> 8) & 0xFu) | (((pkg >> 8) & 0xF0u) << 12)) | 0x64006400u;
    uint32_t g2 = (((pkg >> 16) & 0xFu) | (((pkg >> 16) & 0xF0u) << 12)) | 0x64006400u;
    uint32_t g3 = (((pkg >> 24) & 0xFu) | (((pkg >> 24) & 0xF0u) << 12)) | 0x64006400u;
    const __half2 hg0 = __hadd2(*reinterpret_cast<__half2*>(&g0), h_bias);
    const __half2 hg1 = __hadd2(*reinterpret_cast<__half2*>(&g1), h_bias);
    const __half2 hg2 = __hadd2(*reinterpret_cast<__half2*>(&g2), h_bias);
    const __half2 hg3 = __hadd2(*reinterpret_cast<__half2*>(&g3), h_bias);
    uint32_t u0 = ((pku & 0xFu) | ((pku & 0xF0u) << 12)) | 0x64006400u;
    uint32_t u1 = (((pku >> 8) & 0xFu) | (((pku >> 8) & 0xF0u) << 12)) | 0x64006400u;
    uint32_t u2 = (((pku >> 16) & 0xFu) | (((pku >> 16) & 0xF0u) << 12)) | 0x64006400u;
    uint32_t u3 = (((pku >> 24) & 0xFu) | (((pku >> 24) & 0xF0u) << 12)) | 0x64006400u;
    const __half2 hu0 = __hadd2(*reinterpret_cast<__half2*>(&u0), h_bias);
    const __half2 hu1 = __hadd2(*reinterpret_cast<__half2*>(&u1), h_bias);
    const __half2 hu2 = __hadd2(*reinterpret_cast<__half2*>(&u2), h_bias);
    const __half2 hu3 = __hadd2(*reinterpret_cast<__half2*>(&u3), h_bias);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < mcnt) {
        const __half2* xp = reinterpret_cast<const __half2*>(
            x_sorted + static_cast<size_t>(p0 + m0 + m) * H + off);
        const __half2 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
        __half2 dg = __hmul2(hg0, x0); dg = __hfma2(hg1, x1, dg);
        dg = __hfma2(hg2, x2, dg); dg = __hfma2(hg3, x3, dg);
        __half2 du = __hmul2(hu0, x0); du = __hfma2(hu1, x1, du);
        du = __hfma2(hu2, x2, du); du = __hfma2(hu3, x3, du);
        const float2 fg = __half22float2(dg), fu = __half22float2(du);
        ag[m] = fmaf(fg.x + fg.y, sgv, ag[m]);
        au[m] = fmaf(fu.x + fu.y, suv, au[m]);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < BM; ++m) {
    if (m < mcnt) {
      const float g = q4_warp_sum(ag[m]), u = q4_warp_sum(au[m]);
      if (lane == 0) {
        inter_sorted[static_cast<size_t>(p0 + m0 + m) * I + i] =
            q4_f32_to_f16_ftz(q4_silu(g) * u);
      }
    }
  }
}

template <bool TILED>
__global__ void moe_w4g128_down_one_range_kernel(
    const uint32_t* __restrict__ dn_w4,
    const __half* __restrict__ dn_gs,
    const __half* __restrict__ inter_sorted,
    float* __restrict__ out_sorted,
    int p0, int cnt, int H, int I, const int32_t* tiles) {
  constexpr int BM = 4;
  if (TILED) {
    const int32_t* tile = tiles + blockIdx.y * 3;
    const size_t row = static_cast<size_t>(tile[0]) * H;
    dn_w4 += row * (I >> 3);
    dn_gs += row * (I >> 7);
    p0 = tile[1];
    cnt = tile[2];
  }
  const int rloc = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int d = static_cast<int>(blockIdx.x) * 8 + rloc;
  const int m0 = TILED ? 0 : static_cast<int>(blockIdx.y) * BM;
  if (d >= H || m0 >= cnt) return;
  const int mcnt = min(BM, cnt - m0);
  const int k8 = I >> 3;
  const int ng = I >> 7;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);
  const uint32_t* wd = dn_w4 + static_cast<size_t>(d) * k8;
  const __half* sd = dn_gs + static_cast<size_t>(d) * ng;
  float acc[BM] = {0.f, 0.f, 0.f, 0.f};
  for (int k = lane; k < k8; k += 32) {
    const int off = k * 8;
    const uint32_t pk = wd[k];
    const float sv = __half2float(sd[off >> 7]);
    uint32_t u0 = ((pk & 0xFu) | ((pk & 0xF0u) << 12)) | 0x64006400u;
    uint32_t u1 = (((pk >> 8) & 0xFu) | (((pk >> 8) & 0xF0u) << 12)) | 0x64006400u;
    uint32_t u2 = (((pk >> 16) & 0xFu) | (((pk >> 16) & 0xF0u) << 12)) | 0x64006400u;
    uint32_t u3 = (((pk >> 24) & 0xFu) | (((pk >> 24) & 0xF0u) << 12)) | 0x64006400u;
    const __half2 h0 = __hadd2(*reinterpret_cast<__half2*>(&u0), h_bias);
    const __half2 h1 = __hadd2(*reinterpret_cast<__half2*>(&u1), h_bias);
    const __half2 h2 = __hadd2(*reinterpret_cast<__half2*>(&u2), h_bias);
    const __half2 h3 = __hadd2(*reinterpret_cast<__half2*>(&u3), h_bias);
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < mcnt) {
        const __half2* xp = reinterpret_cast<const __half2*>(
            inter_sorted + static_cast<size_t>(p0 + m0 + m) * I + off);
        __half2 dp = __hmul2(h0, xp[0]); dp = __hfma2(h1, xp[1], dp);
        dp = __hfma2(h2, xp[2], dp); dp = __hfma2(h3, xp[3], dp);
        const float2 df = __half22float2(dp);
        acc[m] = fmaf(df.x + df.y, sv, acc[m]);
      }
    }
  }
#pragma unroll
  for (int m = 0; m < BM; ++m) {
    if (m < mcnt) {
      const float v = q4_warp_sum(acc[m]);
      if (lane == 0) out_sorted[static_cast<size_t>(p0 + m0 + m) * H + d] = v;
    }
  }
}

// Batched multi-expert W4G128 -> FP16 dequant (1 launch for B experts, zero 64-bit div!).
__global__ void dequant_w4g128_batch_to_f16_kernel(
    const uint32_t* __restrict__ w4_base,
    const __half* __restrict__ gs_base,
    const int32_t* __restrict__ exp_ids,
    __half* __restrict__ out_f16,
    int rows, int K) {
  // Flatten each expert: K=512 used only 64 of 256 threads per block.
  const int bi = blockIdx.y;
  const size_t words = static_cast<size_t>(rows) * (K >> 3);
  const size_t c = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= words) return;
  const size_t u = exp_ids[bi] * words + c;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);
  const __half2 g2 = __half2half2(gs_base[u >> 4]);
  const uint32_t pk = w4_base[u];
  uint32_t u0 = ((pk & 0xFu) | ((pk & 0xF0u) << 12)) | 0x64006400u;
  uint32_t u1 = (((pk >> 8) & 0xFu) | (((pk >> 8) & 0xF0u) << 12)) | 0x64006400u;
  uint32_t u2 = (((pk >> 16) & 0xFu) | (((pk >> 16) & 0xF0u) << 12)) | 0x64006400u;
  uint32_t u3 = (((pk >> 24) & 0xFu) | (((pk >> 24) & 0xF0u) << 12)) | 0x64006400u;
  __half2* dst = reinterpret_cast<__half2*>(out_f16 + (bi * words + c) * 8);
  dst[0] = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&u0), h_bias), g2);
  dst[1] = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&u1), h_bias), g2);
  dst[2] = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&u2), h_bias), g2);
  dst[3] = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&u3), h_bias), g2);
}

// Keep the original four FMA chains and the order of the 32-lane sum.
// One block per expert. Each warp runs one chain over 16 strides of 128.
template <typename W>
__global__ void router_logits_decode_kernel(const W* __restrict__ w,
                                            const float* __restrict__ x,
                                            float* __restrict__ y) {
  const int i = threadIdx.x;
  const int e = blockIdx.x;
  __shared__ float s[128];
  float a = 0.f;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const int k = j * 128 + i;
    const W weight = w[e * 2048 + k];
    const float f = sizeof(W) == 2 ? q4_bf16_to_f32(weight) : static_cast<float>(weight);
    a = fmaf(f, x[k], a);
  }
  s[i] = a;
  __syncthreads();
  if (i < 32) {
    float v = q4_warp_sum((a + s[i + 32]) + (s[i + 64] + s[i + 96]));
    if (i == 0) y[e] = v;
  }
}

// A single warp owns all 256 probabilities. Preserve the two-stage softmax
// reduction tree, including the original warp-sum order 0,4,2,6,1,5,3,7.
__global__ void router_top8_decode_kernel(const float* __restrict__ logits,
                                          int32_t* __restrict__ sel,
                                          float* __restrict__ wgt, int norm_topk) {
  const int lane = threadIdx.x;
  float v[8];
  float mx = -1e30f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] = logits[lane + 32 * i];
    mx = fmaxf(mx, v[i]);
  }
  mx = __shfl_sync(0xffffffffu, q4_warp_max(mx), 0);
  float s[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] = __expf(v[i] - mx);
    s[i] = q4_warp_sum(v[i]);
  }
  float sum = ((s[0] + s[4]) + (s[2] + s[6])) + ((s[1] + s[5]) + (s[3] + s[7]));
  sum = __shfl_sync(0xffffffffu, sum, 0);
  const float inv = sum > 0.f ? 1.f / sum : 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] *= inv;
  float weights[8], wsum = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const float m0 = fmaxf(fmaxf(v[0], v[1]), fmaxf(v[2], v[3]));
    const float m1 = fmaxf(fmaxf(v[4], v[5]), fmaxf(v[6], v[7]));
    const float best = __shfl_sync(0xffffffffu, q4_warp_max(fmaxf(m0, m1)), 0);
    // Resolve equal probabilities by smallest expert ID, including underflow.
    int id = 256;
#pragma unroll
    for (int i = 7; i >= 0; --i)
      if (v[i] == best) id = lane + i * 32;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) id = min(id, __shfl_xor_sync(0xffffffffu, id, o));
#pragma unroll
    for (int i = 0; i < 8; ++i)
      if (lane + 32 * i == id) v[i] = -2.f;
    if (lane == 0) sel[j] = id;
    weights[j] = best;
    wsum += best;
  }
  if (lane == 0) {
    const float iw = norm_topk && wsum > 0.f ? 1.f / wsum : 1.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) wgt[j] = weights[j] * iw;
  }
}

// Step 1: compute router logits [T, E] = x[T, H] @ router_w[E, H]^T
// BI-V100 fast path: 32-bit coalesced float loads (4B/lane -> 420+ GB/s; float4 collapses on BI-V100!)
// + U=4 unroll + 1 warp per (t, e), 4 warps/block -> 64 blocks on 16 SMs!
__global__ void moe_router_logits_f32_kernel(const float* __restrict__ router_w,
                                             const float* __restrict__ x,
                                             float* __restrict__ logits,
                                             int T, int E, int H) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int wpb = static_cast<int>(blockDim.x) >> 5;
  const int e = static_cast<int>(blockIdx.x) * wpb + wid;
  const int t = static_cast<int>(blockIdx.y);
  if (e >= E || t >= T) return;
  const float* wr = router_w + static_cast<size_t>(e) * H;
  const float* xr = x + static_cast<size_t>(t) * H;
  float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
  int k = lane;
  for (; k + 96 < H; k += 128) {
    acc0 = fmaf(wr[k], xr[k], acc0);
    acc1 = fmaf(wr[k + 32], xr[k + 32], acc1);
    acc2 = fmaf(wr[k + 64], xr[k + 64], acc2);
    acc3 = fmaf(wr[k + 96], xr[k + 96], acc3);
  }
  for (; k < H; k += 32) acc0 = fmaf(wr[k], xr[k], acc0);
  float acc = q4_warp_sum((acc0 + acc1) + (acc2 + acc3));
  if (lane == 0) logits[static_cast<size_t>(t) * E + e] = acc;
}

// Fast 256-thread (8-warp) router top-k softmax for E <= 256 (ONLY 3 cross-warp barriers!).
// Step 1: 1 block-wide max + sum. Step 2: each warp extracts its local top-8 in registers
// (zero cross-warp sync!), writes to s_cand[64], then warp 0 selects final top-8!
__global__ void moe_router_topk_softmax_256_fast_kernel(const float* __restrict__ logits,
                                                        int32_t* __restrict__ sel,
                                                        float* __restrict__ wgt,
                                                        int T, int E, int top_k, int norm_topk) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  const int tid = static_cast<int>(threadIdx.x);  // 256 threads = 8 warps, 1 expert/thread
  const int lane = tid & 31;
  const int wid = tid >> 5;
  __shared__ float s_val[8];
  __shared__ float s_cand_v[64];
  __shared__ int s_cand_i[64];
  __shared__ float s_f;

  const float* lr = logits + static_cast<size_t>(t) * E;
  float v = (tid < E) ? lr[tid] : -1e30f;

  // Max across 256 (1 barrier)
  float mx = q4_warp_max(v);
  if (lane == 0) s_val[wid] = mx;
  __syncthreads();
  if (wid == 0) {
    float b = (lane < 8) ? s_val[lane] : -1e30f;
    b = q4_warp_max(b);
    if (lane == 0) s_f = b;
  }
  __syncthreads();
  float p = (tid < E) ? __expf(v - s_f) : 0.f;

  // Sum across 256 (1 barrier)
  float sm = q4_warp_sum(p);
  if (lane == 0) s_val[wid] = sm;
  __syncthreads();
  if (wid == 0) {
    float b = (lane < 8) ? s_val[lane] : 0.f;
    b = q4_warp_sum(b);
    if (lane == 0) s_f = (b > 0.f) ? (1.0f / b) : 0.f;
  }
  __syncthreads();
  p *= s_f;

  // Each warp independently extracts its top-k (no block barriers!).
  float wp = p;
  int wi = tid;
  for (int j = 0; j < top_k; ++j) {
    float bp = wp;
    int be = wi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float op = __shfl_xor_sync(0xffffffffu, bp, o);
      const int oe = __shfl_xor_sync(0xffffffffu, be, o);
      if (op > bp || (op == bp && oe < be)) { bp = op; be = oe; }
    }
    if (lane == 0) {
      s_cand_v[wid * 8 + j] = bp;
      s_cand_i[wid * 8 + j] = be;
    }
    if (tid == be) wp = -2.f;
  }
  __syncthreads();

  // Warp 0 reduces 64 candidates (2 per lane) in registers with ZERO barriers!
  if (wid == 0) {
    const int i0 = lane;
    const int i1 = lane + 32;
    float v0 = s_cand_v[i0], v1 = s_cand_v[i1];
    int e0 = s_cand_i[i0], e1 = s_cand_i[i1];
    float wsum = 0.f;
    for (int j = 0; j < top_k; ++j) {
      float bp = (v0 > v1 || (v0 == v1 && e0 < e1)) ? v0 : v1;
      int be = (v0 > v1 || (v0 == v1 && e0 < e1)) ? e0 : e1;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float op = __shfl_xor_sync(0xffffffffu, bp, o);
        const int oe = __shfl_xor_sync(0xffffffffu, be, o);
        if (op > bp || (op == bp && oe < be)) { bp = op; be = oe; }
      }
      if (lane == 0) {
        sel[static_cast<size_t>(t) * top_k + j] = be;
        wgt[static_cast<size_t>(t) * top_k + j] = bp;
      }
      wsum += bp;
      if (e0 == be) v0 = -2.f;
      if (e1 == be) v1 = -2.f;
    }
    if (norm_topk && lane == 0 && wsum > 0.f) {
      const float iw = 1.0f / wsum;
      for (int j = 0; j < top_k; ++j) wgt[static_cast<size_t>(t) * top_k + j] *= iw;
    }
  }
}

// Fast parallel 256-thread (8-warp) router top-k softmax for E <= 256.
// Eliminates the 8-elem serial lane loop in the 1-warp kernel (19.3 us -> ~7-9 us)!
__global__ void moe_router_topk_softmax_256_kernel(const float* __restrict__ logits,
                                                   int32_t* __restrict__ sel,
                                                   float* __restrict__ wgt,
                                                   int T, int E, int top_k, int norm_topk) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  const int tid = static_cast<int>(threadIdx.x);  // 256 threads = 1 expert/thread
  const int lane = tid & 31;
  const int wid = tid >> 5;
  __shared__ float s_val[8];
  __shared__ int s_idx[8];
  __shared__ float s_f;

  const float* lr = logits + static_cast<size_t>(t) * E;
  float v = (tid < E) ? lr[tid] : -1e30f;

  // Max across 256
  float mx = q4_warp_max(v);
  if (lane == 0) s_val[wid] = mx;
  __syncthreads();
  if (wid == 0) {
    float b = (lane < 8) ? s_val[lane] : -1e30f;
    b = q4_warp_max(b);
    if (lane == 0) s_f = b;
  }
  __syncthreads();
  float p = (tid < E) ? __expf(v - s_f) : 0.f;

  // Sum across 256
  float sm = q4_warp_sum(p);
  if (lane == 0) s_val[wid] = sm;
  __syncthreads();
  if (wid == 0) {
    float b = (lane < 8) ? s_val[lane] : 0.f;
    b = q4_warp_sum(b);
    if (lane == 0) s_f = (b > 0.f) ? (1.0f / b) : 0.f;
  }
  __syncthreads();
  p *= s_f;

  float wsum = 0.f;
  for (int j = 0; j < top_k; ++j) {
    float bp = p;
    int be = tid;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float op = __shfl_xor_sync(0xffffffffu, bp, o);
      const int oe = __shfl_xor_sync(0xffffffffu, be, o);
      if (op > bp || (op == bp && oe < be)) { bp = op; be = oe; }
    }
    if (lane == 0) { s_val[wid] = bp; s_idx[wid] = be; }
    __syncthreads();
    if (wid == 0) {
      float b = (lane < 8) ? s_val[lane] : -1.f;
      int bi = (lane < 8) ? s_idx[lane] : 1000000;
#pragma unroll
      for (int o = 4; o > 0; o >>= 1) {
        const float op = __shfl_xor_sync(0xffffffffu, b, o);
        const int oe = __shfl_xor_sync(0xffffffffu, bi, o);
        if (op > b || (op == b && oe < bi)) { b = op; bi = oe; }
      }
      if (lane == 0) {
        s_val[0] = b;
        s_idx[0] = bi;
        sel[static_cast<size_t>(t) * top_k + j] = bi;
        wgt[static_cast<size_t>(t) * top_k + j] = b;
      }
    }
    __syncthreads();
    wsum += s_val[0];
    if (tid == s_idx[0]) p = -2.f;
  }
  if (norm_topk && tid == 0 && wsum > 0.f) {
    const float iw = 1.0f / wsum;
    for (int j = 0; j < top_k; ++j) wgt[static_cast<size_t>(t) * top_k + j] *= iw;
  }
}

// Step 2: per-token softmax -> top-k -> optional renormalize.
// FAST 1-warp parallel register kernel (E <= 256, 8 elems/lane in registers, zero shared memory!).
// Replaces serial thread-0 loop that stalled for 5.5 ms/step on BI-V100!
__global__ void moe_router_topk_softmax_warp_kernel(const float* __restrict__ logits,
                                                    int32_t* __restrict__ sel,
                                                    float* __restrict__ wgt,
                                                    int T, int E, int top_k, int norm_topk) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  const int lane = static_cast<int>(threadIdx.x);  // 32 lanes
  const float* lr = logits + static_cast<size_t>(t) * E;
  float v[8];
  float mx = -1e30f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int e = lane + i * 32;
    const float val = (e < E) ? lr[e] : -1e30f;
    v[i] = val;
    mx = fmaxf(mx, val);
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int e = lane + i * 32;
    const float p = (e < E) ? __expf(v[i] - mx) : 0.f;
    v[i] = p;
    sum += p;
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
  const float inv_sum = (sum > 0.f) ? (1.0f / sum) : 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) v[i] *= inv_sum;

  float wsum = 0.f;
  for (int j = 0; j < top_k; ++j) {
    // Each lane finds its local best (max prob, tie-break smallest e).
    float bp = -1.f;
    int be = 1000000;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const int e = lane + i * 32;
      if (e < E && (v[i] > bp || (v[i] == bp && e < be))) {
        bp = v[i];
        be = e;
      }
    }
    // Warp-reduce (bp, be) deterministically.
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float op = __shfl_xor_sync(0xffffffffu, bp, o);
      const int oe = __shfl_xor_sync(0xffffffffu, be, o);
      if (op > bp || (op == bp && oe < be)) { bp = op; be = oe; }
    }
    if (lane == 0) {
      sel[static_cast<size_t>(t) * top_k + j] = be;
      wgt[static_cast<size_t>(t) * top_k + j] = bp;
    }
    wsum += bp;
    // Mask out winner in owning lane's register.
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (lane + i * 32 == be) v[i] = -2.f;
    }
  }
  if (norm_topk && lane == 0 && wsum > 0.f) {
    const float iw = 1.0f / wsum;
    for (int j = 0; j < top_k; ++j) wgt[static_cast<size_t>(t) * top_k + j] *= iw;
  }
}

// Step 2 fallback for E > 256 (E <= 512).
__global__ void moe_router_topk_softmax_kernel(const float* __restrict__ logits,
                                               int32_t* __restrict__ sel,
                                               float* __restrict__ wgt,
                                               int T, int E, int top_k, int norm_topk) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  __shared__ float probs[512];
  __shared__ float red[32];
  const int tid = static_cast<int>(threadIdx.x);
  const float* lr = logits + static_cast<size_t>(t) * E;
  float mx = -1e30f;
  for (int e = tid; e < E; e += static_cast<int>(blockDim.x)) mx = fmaxf(mx, lr[e]);
  mx = q4_block_max(mx, red);
  float sum = 0.f;
  for (int e = tid; e < E; e += static_cast<int>(blockDim.x)) {
    const float p = __expf(lr[e] - mx);
    probs[e] = p;
    sum += p;
  }
  sum = q4_block_sum(sum, red);
  const float inv_sum = 1.0f / sum;
  for (int e = tid; e < E; e += static_cast<int>(blockDim.x)) probs[e] *= inv_sum;
  __syncthreads();
  // Top-k selection on thread 0 (deterministic tie-break: smaller expert index wins).
  if (tid == 0) {
    float wsum = 0.f;
    for (int j = 0; j < top_k; ++j) {
      int best_e = -1;
      float best_p = -1.f;
      for (int e = 0; e < E; ++e) {
        const float p = probs[e];
        if (p > best_p) {
          best_p = p;
          best_e = e;
        }
      }
      sel[static_cast<size_t>(t) * top_k + j] = best_e;
      wgt[static_cast<size_t>(t) * top_k + j] = best_p;
      wsum += best_p;
      if (best_e >= 0) probs[best_e] = -2.f;
    }
    if (norm_topk && wsum > 0.f) {
      const float iw = 1.0f / wsum;
      for (int j = 0; j < top_k; ++j) wgt[static_cast<size_t>(t) * top_k + j] *= iw;
    }
  }
}

__global__ void moe_shared_gate_silu_f16_kernel(const float* __restrict__ gu,
                                                __half* __restrict__ inter,
                                                int T, int S) {
  const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int total = T * S;
  if (idx >= total) return;
  const int t = idx / S;
  const int i = idx - t * S;
  const float g = gu[static_cast<size_t>(t) * 2 * S + i];
  const float u = gu[static_cast<size_t>(t) * 2 * S + S + i];
  inter[idx] = q4_f32_to_f16_ftz(q4_silu(g) * u);
}

__global__ void moe_shared_gate_add_f32_kernel(const float* __restrict__ x,
                                               const float* __restrict__ gate_w,
                                               const float* __restrict__ shared_out,
                                               float* __restrict__ routed,
                                               int T, int H) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  const float* xr = x + static_cast<size_t>(t) * H;
  __shared__ float red[32];
  float dot = 0.f;
  for (int d = static_cast<int>(threadIdx.x); d < H; d += static_cast<int>(blockDim.x)) {
    dot = fmaf(xr[d], gate_w[d], dot);
  }
  const float gs = q4_sig(q4_block_sum(dot, red));
  const float* so = shared_out + static_cast<size_t>(t) * H;
  float* ro = routed + static_cast<size_t>(t) * H;
  for (int d = static_cast<int>(threadIdx.x); d < H; d += static_cast<int>(blockDim.x)) {
    ro[d] = fmaf(gs, so[d], ro[d]);
  }
}

// 5. MoE W4G128 Routed Experts -- DECODE (M=1, zero host sync)

// grid = (ceil(I / RPB), top_k), block = 256 (8 warps, 1 warp/row, TPR=32)
// For Qwen4-35B-A3B: I=512, H=2048 (k8=256, ng=16), top_k=8 -> 64*8 = 512 blocks!
template <int BLOCK_TH, int TPR>
__global__ void moe_w4g128_gu_silu_decode_kernel(
    const uint32_t* __restrict__ gu_w4,
    const __half* __restrict__ gu_gs,
    const __half* __restrict__ x_f16,
    const int32_t* __restrict__ sel,
    __half* __restrict__ inter_f16,
    int top_k, int I, int H) {
  constexpr int RPB = BLOCK_TH / TPR;
  const int j = static_cast<int>(blockIdx.y);
  if (j >= top_k) return;
  const int e = sel[j];
  const int rloc = static_cast<int>(threadIdx.x) / TPR;
  const int tid_r = static_cast<int>(threadIdx.x) & (TPR - 1);
  const int i = static_cast<int>(blockIdx.x) * RPB + rloc;
  const int k8 = H >> 3;
  const int ng = H >> 7;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);

  float ag = 0.f, au = 0.f;
  if (i < I) {
    const size_t e_off_w = static_cast<size_t>(e) * (2 * I) * k8;
    const size_t e_off_s = static_cast<size_t>(e) * (2 * I) * ng;
    const uint32_t* wg = gu_w4 + e_off_w + static_cast<size_t>(i) * k8;
    const uint32_t* wu = gu_w4 + e_off_w + static_cast<size_t>(i + I) * k8;
    const __half* sg = gu_gs + e_off_s + static_cast<size_t>(i) * ng;
    const __half* su = gu_gs + e_off_s + static_cast<size_t>(i + I) * ng;
    for (int k = tid_r; k < k8; k += TPR) {
      const int off = k * 8;
      const __half2* xp = reinterpret_cast<const __half2*>(x_f16 + off);
      const float dg = q4_dot8_h2(wg[k], xp, h_bias);
      const float du = q4_dot8_h2(wu[k], xp, h_bias);
      ag = fmaf(dg, __half2float(sg[off >> 7]), ag);
      au = fmaf(du, __half2float(su[off >> 7]), au);
    }
  }
  for (int o = (TPR >> 1); o > 0; o >>= 1) {
    ag += __shfl_down_sync(0xffffffffu, ag, o);
    au += __shfl_down_sync(0xffffffffu, au, o);
  }
  if (i < I && tid_r == 0) {
    inter_f16[static_cast<size_t>(j) * I + i] = q4_f32_to_f16_ftz(q4_silu(ag) * au);
  }
}

// TPR=64 version for BI-V100 MoE decode: 2 warps per row, 4 rows/block -> 2x more blocks
// and 256B coalesced transactions across 64 lanes!
template <int BLOCK_TH>
__global__ void moe_w4g128_gu_silu_decode_tpr64_kernel(
    const uint32_t* __restrict__ gu_w4,
    const __half* __restrict__ gu_gs,
    const __half* __restrict__ x_f16,
    const int32_t* __restrict__ sel,
    __half* __restrict__ inter_f16,
    int top_k, int I, int H) {
  constexpr int RPB = BLOCK_TH / 64;
  const int j = static_cast<int>(blockIdx.y);
  if (j >= top_k) return;
  const int e = sel[j];
  const int rloc = static_cast<int>(threadIdx.x) >> 6;
  const int tid_r = static_cast<int>(threadIdx.x) & 63;
  const int sw = tid_r >> 5;
  const int lane = tid_r & 31;
  const int i = static_cast<int>(blockIdx.x) * RPB + rloc;
  const int k8 = H >> 3;
  const int ng = H >> 7;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);
  __shared__ float sg_red[RPB][2];
  __shared__ float su_red[RPB][2];

  float ag = 0.f, au = 0.f;
  if (i < I) {
    const size_t e_off_w = static_cast<size_t>(e) * (2 * I) * k8;
    const size_t e_off_s = static_cast<size_t>(e) * (2 * I) * ng;
    const uint32_t* wg = gu_w4 + e_off_w + static_cast<size_t>(i) * k8;
    const uint32_t* wu = gu_w4 + e_off_w + static_cast<size_t>(i + I) * k8;
    const __half* sg = gu_gs + e_off_s + static_cast<size_t>(i) * ng;
    const __half* su = gu_gs + e_off_s + static_cast<size_t>(i + I) * ng;
    if (k8 == 256) {
      // H=2048 -> k8=256 -> exact 4 loads/thread! Issue all 8 uint32 loads upfront for 4x MLP!
      const uint32_t g0 = wg[tid_r], g1 = wg[tid_r + 64], g2 = wg[tid_r + 128], g3 = wg[tid_r + 192];
      const uint32_t u0 = wu[tid_r], u1 = wu[tid_r + 64], u2 = wu[tid_r + 128], u3 = wu[tid_r + 192];
      const int g_base = (tid_r * 8) >> 7;
      const float sg0 = __half2float(sg[g_base]), sg1 = __half2float(sg[g_base + 4]);
      const float sg2 = __half2float(sg[g_base + 8]), sg3 = __half2float(sg[g_base + 12]);
      const float su0 = __half2float(su[g_base]), su1 = __half2float(su[g_base + 4]);
      const float su2 = __half2float(su[g_base + 8]), su3 = __half2float(su[g_base + 12]);
      const __half2* xp0 = reinterpret_cast<const __half2*>(x_f16 + tid_r * 8);
      const __half2* xp1 = reinterpret_cast<const __half2*>(x_f16 + (tid_r + 64) * 8);
      const __half2* xp2 = reinterpret_cast<const __half2*>(x_f16 + (tid_r + 128) * 8);
      const __half2* xp3 = reinterpret_cast<const __half2*>(x_f16 + (tid_r + 192) * 8);
      ag = fmaf(q4_dot8_h2(g0, xp0, h_bias), sg0, ag);
      au = fmaf(q4_dot8_h2(u0, xp0, h_bias), su0, au);
      ag = fmaf(q4_dot8_h2(g1, xp1, h_bias), sg1, ag);
      au = fmaf(q4_dot8_h2(u1, xp1, h_bias), su1, au);
      ag = fmaf(q4_dot8_h2(g2, xp2, h_bias), sg2, ag);
      au = fmaf(q4_dot8_h2(u2, xp2, h_bias), su2, au);
      ag = fmaf(q4_dot8_h2(g3, xp3, h_bias), sg3, ag);
      au = fmaf(q4_dot8_h2(u3, xp3, h_bias), su3, au);
    } else {
      for (int k = tid_r; k < k8; k += 64) {
        const int off = k * 8;
        const __half2* xp = reinterpret_cast<const __half2*>(x_f16 + off);
        const float dg = q4_dot8_h2(wg[k], xp, h_bias);
        const float du = q4_dot8_h2(wu[k], xp, h_bias);
        ag = fmaf(dg, __half2float(sg[off >> 7]), ag);
        au = fmaf(du, __half2float(su[off >> 7]), au);
      }
    }
  }
  ag = q4_warp_sum(ag);
  au = q4_warp_sum(au);
  if (lane == 0) { sg_red[rloc][sw] = ag; su_red[rloc][sw] = au; }
  __syncthreads();
  if (i < I && tid_r == 0) {
    const float fg = sg_red[rloc][0] + sg_red[rloc][1];
    const float fu = su_red[rloc][0] + su_red[rloc][1];
    inter_f16[static_cast<size_t>(j) * I + i] = q4_f32_to_f16_ftz(q4_silu(fg) * fu);
  }
}

// TPR=64 down loop: for I=512 (k8=64), EVERY thread loads EXACTLY 1 uint32 per expert!
template <int BLOCK_TH>
__global__ void moe_w4g128_down_decode_loop_tpr64_kernel(
    const uint32_t* __restrict__ dn_w4,
    const __half* __restrict__ dn_gs,
    const __half* __restrict__ inter_f16,
    const int32_t* __restrict__ sel,
    const float* __restrict__ wgt,
    float* __restrict__ out_f32,
    int top_k, int H, int I) {
  constexpr int RPB = BLOCK_TH / 64;
  const int rloc = static_cast<int>(threadIdx.x) >> 6;
  const int tid_r = static_cast<int>(threadIdx.x) & 63;
  const int sw = tid_r >> 5;
  const int lane = tid_r & 31;
  const int d = static_cast<int>(blockIdx.x) * RPB + rloc;
  const int k8 = I >> 3;
  const int ng = I >> 7;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);
  __shared__ float s_red[RPB][2];
  float total = 0.f;
  if (d < H) {
    if (k8 == 64 && top_k == 8) {
      // I=512 -> k8=64 (exact 1 uint32/thread/expert!), top_k=8 -> issue 4 expert loads upfront!
      const int g_idx = (tid_r * 8) >> 7;
      const size_t s_row_e = static_cast<size_t>(H) * 64;
      const size_t s_sc_e = static_cast<size_t>(H) * ng;
      const int e0 = sel[0], e1 = sel[1], e2 = sel[2], e3 = sel[3];
      const int e4 = sel[4], e5 = sel[5], e6 = sel[6], e7 = sel[7];
      const float w0 = wgt[0], w1 = wgt[1], w2 = wgt[2], w3 = wgt[3];
      const float w4 = wgt[4], w5 = wgt[5], w6 = wgt[6], w7 = wgt[7];
      const size_t d64 = static_cast<size_t>(d) * 64 + tid_r;
      const size_t dsc = static_cast<size_t>(d) * ng + g_idx;
      const uint32_t p0 = dn_w4[static_cast<size_t>(e0) * s_row_e + d64];
      const uint32_t p1 = dn_w4[static_cast<size_t>(e1) * s_row_e + d64];
      const uint32_t p2 = dn_w4[static_cast<size_t>(e2) * s_row_e + d64];
      const uint32_t p3 = dn_w4[static_cast<size_t>(e3) * s_row_e + d64];
      const float s0 = __half2float(dn_gs[static_cast<size_t>(e0) * s_sc_e + dsc]) * w0;
      const float s1 = __half2float(dn_gs[static_cast<size_t>(e1) * s_sc_e + dsc]) * w1;
      const float s2 = __half2float(dn_gs[static_cast<size_t>(e2) * s_sc_e + dsc]) * w2;
      const float s3 = __half2float(dn_gs[static_cast<size_t>(e3) * s_sc_e + dsc]) * w3;
      const uint32_t p4 = dn_w4[static_cast<size_t>(e4) * s_row_e + d64];
      const uint32_t p5 = dn_w4[static_cast<size_t>(e5) * s_row_e + d64];
      const uint32_t p6 = dn_w4[static_cast<size_t>(e6) * s_row_e + d64];
      const uint32_t p7 = dn_w4[static_cast<size_t>(e7) * s_row_e + d64];
      const float s4 = __half2float(dn_gs[static_cast<size_t>(e4) * s_sc_e + dsc]) * w4;
      const float s5 = __half2float(dn_gs[static_cast<size_t>(e5) * s_sc_e + dsc]) * w5;
      const float s6 = __half2float(dn_gs[static_cast<size_t>(e6) * s_sc_e + dsc]) * w6;
      const float s7 = __half2float(dn_gs[static_cast<size_t>(e7) * s_sc_e + dsc]) * w7;
      const int off = tid_r * 8;
      total = fmaf(q4_dot8_h2(p0, reinterpret_cast<const __half2*>(inter_f16 + 0 * I + off), h_bias), s0, total);
      total = fmaf(q4_dot8_h2(p1, reinterpret_cast<const __half2*>(inter_f16 + 1 * I + off), h_bias), s1, total);
      total = fmaf(q4_dot8_h2(p2, reinterpret_cast<const __half2*>(inter_f16 + 2 * I + off), h_bias), s2, total);
      total = fmaf(q4_dot8_h2(p3, reinterpret_cast<const __half2*>(inter_f16 + 3 * I + off), h_bias), s3, total);
      total = fmaf(q4_dot8_h2(p4, reinterpret_cast<const __half2*>(inter_f16 + 4 * I + off), h_bias), s4, total);
      total = fmaf(q4_dot8_h2(p5, reinterpret_cast<const __half2*>(inter_f16 + 5 * I + off), h_bias), s5, total);
      total = fmaf(q4_dot8_h2(p6, reinterpret_cast<const __half2*>(inter_f16 + 6 * I + off), h_bias), s6, total);
      total = fmaf(q4_dot8_h2(p7, reinterpret_cast<const __half2*>(inter_f16 + 7 * I + off), h_bias), s7, total);
    } else {
      for (int j = 0; j < top_k; ++j) {
        const int e = sel[j];
        const uint32_t* wd = dn_w4 + (static_cast<size_t>(e) * H + d) * k8;
        const __half* sd = dn_gs + (static_cast<size_t>(e) * H + d) * ng;
        const __half* xj = inter_f16 + static_cast<size_t>(j) * I;
        float acc = 0.f;
        for (int k = tid_r; k < k8; k += 64) {
          const int off = k * 8;
          const float dp = q4_dot8_h2(wd[k], reinterpret_cast<const __half2*>(xj + off), h_bias);
          acc = fmaf(dp, __half2float(sd[off >> 7]), acc);
        }
        total = fmaf(wgt[j], acc, total);
      }
    }
  }
  total = q4_warp_sum(total);
  if (lane == 0) s_red[rloc][sw] = total;
  __syncthreads();
  if (d < H && tid_r == 0) out_f32[d] = s_red[rloc][0] + s_red[rloc][1];
}

// Mode 0: single-launch deterministic loop over j=0..top_k-1 (zero atomics, zero part buf).
template <int BLOCK_TH, int TPR>
__global__ void moe_w4g128_down_decode_loop_kernel(
    const uint32_t* __restrict__ dn_w4,
    const __half* __restrict__ dn_gs,
    const __half* __restrict__ inter_f16,
    const int32_t* __restrict__ sel,
    const float* __restrict__ wgt,
    float* __restrict__ out_f32,
    int top_k, int H, int I) {
  constexpr int RPB = BLOCK_TH / TPR;
  const int rloc = static_cast<int>(threadIdx.x) / TPR;
  const int tid_r = static_cast<int>(threadIdx.x) & (TPR - 1);
  const int d = static_cast<int>(blockIdx.x) * RPB + rloc;
  const int k8 = I >> 3;
  const int ng = I >> 7;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);
  float total = 0.f;
  if (d < H) {
    for (int j = 0; j < top_k; ++j) {
      const int e = sel[j];
      const uint32_t* wd = dn_w4 + (static_cast<size_t>(e) * H + d) * k8;
      const __half* sd = dn_gs + (static_cast<size_t>(e) * H + d) * ng;
      const __half* xj = inter_f16 + static_cast<size_t>(j) * I;
      float acc = 0.f;
      for (int k = tid_r; k < k8; k += TPR) {
        const int off = k * 8;
        const float dp = q4_dot8_h2(wd[k], reinterpret_cast<const __half2*>(xj + off), h_bias);
        acc = fmaf(dp, __half2float(sd[off >> 7]), acc);
      }
      total = fmaf(wgt[j], acc, total);
    }
  }
  for (int o = (TPR >> 1); o > 0; o >>= 1) {
    total += __shfl_down_sync(0xffffffffu, total, o);
  }
  if (d < H && tid_r == 0) out_f32[d] = total;
}

// Mode 1: split across blockIdx.y = top_k (8x more parallelism across 16 SMs!) + deterministic sum.
template <int BLOCK_TH, int TPR>
__global__ void moe_w4g128_down_decode_part_kernel(
    const uint32_t* __restrict__ dn_w4,
    const __half* __restrict__ dn_gs,
    const __half* __restrict__ inter_f16,
    const int32_t* __restrict__ sel,
    const float* __restrict__ wgt,
    float* __restrict__ part_f32,
    int top_k, int H, int I) {
  constexpr int RPB = BLOCK_TH / TPR;
  const int j = static_cast<int>(blockIdx.y);
  if (j >= top_k) return;
  const int e = sel[j];
  const int rloc = static_cast<int>(threadIdx.x) / TPR;
  const int tid_r = static_cast<int>(threadIdx.x) & (TPR - 1);
  const int d = static_cast<int>(blockIdx.x) * RPB + rloc;
  const int k8 = I >> 3;
  const int ng = I >> 7;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);
  float acc = 0.f;
  if (d < H) {
    const uint32_t* wd = dn_w4 + (static_cast<size_t>(e) * H + d) * k8;
    const __half* sd = dn_gs + (static_cast<size_t>(e) * H + d) * ng;
    const __half* xj = inter_f16 + static_cast<size_t>(j) * I;
    for (int k = tid_r; k < k8; k += TPR) {
      const int off = k * 8;
      const float dp = q4_dot8_h2(wd[k], reinterpret_cast<const __half2*>(xj + off), h_bias);
      acc = fmaf(dp, __half2float(sd[off >> 7]), acc);
    }
  }
  for (int o = (TPR >> 1); o > 0; o >>= 1) {
    acc += __shfl_down_sync(0xffffffffu, acc, o);
  }
  if (d < H && tid_r == 0) {
    part_f32[static_cast<size_t>(j) * H + d] = wgt[j] * acc;
  }
}

__global__ void moe_reduce_part_f32_kernel(const float* __restrict__ part,
                                           float* __restrict__ out,
                                           int top_k, int H) {
  const int d = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (d >= H) return;
  float s = 0.f;
  for (int j = 0; j < top_k; ++j) s += part[static_cast<size_t>(j) * H + d];
  out[d] = s;
}

// 6. MoE W4G128 Routed Experts -- PREFILL (M>1, GPU-only counting sort + grouped)

__global__ void moe_count_kernel(const int32_t* __restrict__ sel,
                                 int32_t* __restrict__ counts, int N) {
  const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < N) atomicAdd(counts + sel[i], 1);
}

__global__ void moe_prefix_sum_kernel(const int32_t* __restrict__ counts,
                                      int32_t* __restrict__ offsets,
                                      int32_t* __restrict__ cursor,
                                      int E) {
  if (threadIdx.x != 0 || blockIdx.x != 0) return;
  int s = 0;
  for (int e = 0; e < E; ++e) {
    offsets[e] = s;
    cursor[e] = s;
    s += counts[e];
  }
  offsets[E] = s;
}

__global__ void moe_scatter_assign_kernel(const int32_t* __restrict__ sel,
                                          const float* __restrict__ wgt,
                                          int32_t* __restrict__ cursor,
                                          int32_t* __restrict__ pos_of,
                                          float* __restrict__ wgt_sorted,
                                          int T, int top_k) {
  const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  const int N = T * top_k;
  if (idx >= N) return;
  const int e = sel[idx];
  const int pos = atomicAdd(cursor + e, 1);
  pos_of[idx] = pos;
  if (wgt_sorted) wgt_sorted[pos] = wgt[idx];
}

__global__ void moe_gather_x_f16_kernel(const int32_t* __restrict__ pos_of,
                                        const __half* __restrict__ x_f16,
                                        const float* __restrict__ x_f32,
                                        __half* __restrict__ x_sorted_f16,
                                        int T, int top_k, int H) {
  const int idx = static_cast<int>(blockIdx.x);
  if (idx >= T * top_k) return;
  const int t = idx / top_k;
  const int pos = pos_of[idx];
  __half* dst = x_sorted_f16 + static_cast<size_t>(pos) * H;
  if (x_f16 && H == 2048) {
    const auto* src = reinterpret_cast<const __half2*>(x_f16) + t * 1024;
    auto* row = reinterpret_cast<__half2*>(dst);
    for (int d = threadIdx.x; d < 1024; d += blockDim.x) row[d] = src[d];
  } else if (x_f16) {
    const __half* src = x_f16 + static_cast<size_t>(t) * H;
    for (int d = static_cast<int>(threadIdx.x); d < H; d += static_cast<int>(blockDim.x)) {
      dst[d] = src[d];
    }
  } else {
    const float* src = x_f32 + static_cast<size_t>(t) * H;
    for (int d = static_cast<int>(threadIdx.x); d < H; d += static_cast<int>(blockDim.x)) {
      dst[d] = q4_f32_to_f16_ftz(src[d]);
    }
  }
}

// Single-launch grouped multi-token W4G128 gate_up + silu -> inter_sorted_f16.
// Loads each W4 weight & group scale ONCE per BM-token tile and multiplies all BM tokens!
template <int BLOCK_TH, int TPR, int BM>
__global__ void moe_w4g128_gu_silu_prefill_kernel(
    const uint32_t* __restrict__ gu_w4,
    const __half* __restrict__ gu_gs,
    const __half* __restrict__ x_sorted,
    const int32_t* __restrict__ offsets,
    __half* __restrict__ inter_sorted,
    int E, int I, int H) {
  constexpr int RPB = BLOCK_TH / TPR;
  const int e = static_cast<int>(blockIdx.y);
  if (e >= E) return;
  const int p0 = offsets[e];
  const int p1 = offsets[e + 1];
  if (p0 >= p1) return;  // Skip empty expert instantly!

  const int rloc = static_cast<int>(threadIdx.x) / TPR;
  const int tid_r = static_cast<int>(threadIdx.x) & (TPR - 1);
  const int i = static_cast<int>(blockIdx.x) * RPB + rloc;
  if (i >= I) return;

  const int k8 = H >> 3;
  const int ng = H >> 7;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);
  const size_t e_off_w = static_cast<size_t>(e) * (2 * I) * k8;
  const size_t e_off_s = static_cast<size_t>(e) * (2 * I) * ng;
  const uint32_t* wg = gu_w4 + e_off_w + static_cast<size_t>(i) * k8;
  const uint32_t* wu = gu_w4 + e_off_w + static_cast<size_t>(i + I) * k8;
  const __half* sg = gu_gs + e_off_s + static_cast<size_t>(i) * ng;
  const __half* su = gu_gs + e_off_s + static_cast<size_t>(i + I) * ng;

  for (int m0 = p0; m0 < p1; m0 += BM) {
    const int mcnt = min(BM, p1 - m0);
    float ag[BM], au[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) { ag[m] = 0.f; au[m] = 0.f; }
    for (int k = tid_r; k < k8; k += TPR) {
      const int off = k * 8;
      const uint32_t pkg = wg[k];
      const uint32_t pku = wu[k];
      const float sgv = __half2float(sg[off >> 7]);
      const float suv = __half2float(su[off >> 7]);
      // Unpack gate & up nibbles ONCE for all BM tokens!
      uint32_t g0 = ((pkg & 0xFu) | ((pkg & 0xF0u) << 12)) | 0x64006400u;
      uint32_t g1 = (((pkg >> 8) & 0xFu) | (((pkg >> 8) & 0xF0u) << 12)) | 0x64006400u;
      uint32_t g2 = (((pkg >> 16) & 0xFu) | (((pkg >> 16) & 0xF0u) << 12)) | 0x64006400u;
      uint32_t g3 = (((pkg >> 24) & 0xFu) | (((pkg >> 24) & 0xF0u) << 12)) | 0x64006400u;
      const __half2 hg0 = __hadd2(*reinterpret_cast<__half2*>(&g0), h_bias);
      const __half2 hg1 = __hadd2(*reinterpret_cast<__half2*>(&g1), h_bias);
      const __half2 hg2 = __hadd2(*reinterpret_cast<__half2*>(&g2), h_bias);
      const __half2 hg3 = __hadd2(*reinterpret_cast<__half2*>(&g3), h_bias);
      uint32_t u0 = ((pku & 0xFu) | ((pku & 0xF0u) << 12)) | 0x64006400u;
      uint32_t u1 = (((pku >> 8) & 0xFu) | (((pku >> 8) & 0xF0u) << 12)) | 0x64006400u;
      uint32_t u2 = (((pku >> 16) & 0xFu) | (((pku >> 16) & 0xF0u) << 12)) | 0x64006400u;
      uint32_t u3 = (((pku >> 24) & 0xFu) | (((pku >> 24) & 0xF0u) << 12)) | 0x64006400u;
      const __half2 hu0 = __hadd2(*reinterpret_cast<__half2*>(&u0), h_bias);
      const __half2 hu1 = __hadd2(*reinterpret_cast<__half2*>(&u1), h_bias);
      const __half2 hu2 = __hadd2(*reinterpret_cast<__half2*>(&u2), h_bias);
      const __half2 hu3 = __hadd2(*reinterpret_cast<__half2*>(&u3), h_bias);

#pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < mcnt) {
          const __half2* xp = reinterpret_cast<const __half2*>(
              x_sorted + static_cast<size_t>(m0 + m) * H + off);
          const __half2 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
          __half2 dg = __hmul2(hg0, x0);
          dg = __hfma2(hg1, x1, dg);
          dg = __hfma2(hg2, x2, dg);
          dg = __hfma2(hg3, x3, dg);
          __half2 du = __hmul2(hu0, x0);
          du = __hfma2(hu1, x1, du);
          du = __hfma2(hu2, x2, du);
          du = __hfma2(hu3, x3, du);
          const float2 fg = __half22float2(dg);
          const float2 fu = __half22float2(du);
          ag[m] = fmaf(fg.x + fg.y, sgv, ag[m]);
          au[m] = fmaf(fu.x + fu.y, suv, au[m]);
        }
      }
    }
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < mcnt) {
        float g = ag[m], u = au[m];
        for (int o = (TPR >> 1); o > 0; o >>= 1) {
          g += __shfl_down_sync(0xffffffffu, g, o);
          u += __shfl_down_sync(0xffffffffu, u, o);
        }
        if (tid_r == 0) {
          inter_sorted[static_cast<size_t>(m0 + m) * I + i] =
              q4_f32_to_f16_ftz(q4_silu(g) * u);
        }
      }
    }
  }
}

template <int BLOCK_TH, int TPR, int BM>
__global__ void moe_w4g128_down_prefill_kernel(
    const uint32_t* __restrict__ dn_w4,
    const __half* __restrict__ dn_gs,
    const __half* __restrict__ inter_sorted,
    const int32_t* __restrict__ offsets,
    float* __restrict__ out_sorted,
    int E, int H, int I) {
  constexpr int RPB = BLOCK_TH / TPR;
  const int e = static_cast<int>(blockIdx.y);
  if (e >= E) return;
  const int p0 = offsets[e];
  const int p1 = offsets[e + 1];
  if (p0 >= p1) return;

  const int rloc = static_cast<int>(threadIdx.x) / TPR;
  const int tid_r = static_cast<int>(threadIdx.x) & (TPR - 1);
  const int d = static_cast<int>(blockIdx.x) * RPB + rloc;
  if (d >= H) return;

  const int k8 = I >> 3;
  const int ng = I >> 7;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);
  const uint32_t* wd = dn_w4 + (static_cast<size_t>(e) * H + d) * k8;
  const __half* sd = dn_gs + (static_cast<size_t>(e) * H + d) * ng;

  for (int m0 = p0; m0 < p1; m0 += BM) {
    const int mcnt = min(BM, p1 - m0);
    float acc[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.f;
    for (int k = tid_r; k < k8; k += TPR) {
      const int off = k * 8;
      const uint32_t pk = wd[k];
      const float sv = __half2float(sd[off >> 7]);
      uint32_t u0 = ((pk & 0xFu) | ((pk & 0xF0u) << 12)) | 0x64006400u;
      uint32_t u1 = (((pk >> 8) & 0xFu) | (((pk >> 8) & 0xF0u) << 12)) | 0x64006400u;
      uint32_t u2 = (((pk >> 16) & 0xFu) | (((pk >> 16) & 0xF0u) << 12)) | 0x64006400u;
      uint32_t u3 = (((pk >> 24) & 0xFu) | (((pk >> 24) & 0xF0u) << 12)) | 0x64006400u;
      const __half2 h0 = __hadd2(*reinterpret_cast<__half2*>(&u0), h_bias);
      const __half2 h1 = __hadd2(*reinterpret_cast<__half2*>(&u1), h_bias);
      const __half2 h2 = __hadd2(*reinterpret_cast<__half2*>(&u2), h_bias);
      const __half2 h3 = __hadd2(*reinterpret_cast<__half2*>(&u3), h_bias);
#pragma unroll
      for (int m = 0; m < BM; ++m) {
        if (m < mcnt) {
          const __half2* xp = reinterpret_cast<const __half2*>(
              inter_sorted + static_cast<size_t>(m0 + m) * I + off);
          __half2 dp = __hmul2(h0, xp[0]);
          dp = __hfma2(h1, xp[1], dp);
          dp = __hfma2(h2, xp[2], dp);
          dp = __hfma2(h3, xp[3], dp);
          const float2 df = __half22float2(dp);
          acc[m] = fmaf(df.x + df.y, sv, acc[m]);
        }
      }
    }
#pragma unroll
    for (int m = 0; m < BM; ++m) {
      if (m < mcnt) {
        float v = acc[m];
        for (int o = (TPR >> 1); o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
        if (tid_r == 0) out_sorted[static_cast<size_t>(m0 + m) * H + d] = v;
      }
    }
  }
}

__global__ void moe_scatter_reduce_f32_kernel(
    const float* __restrict__ out_sorted,
    const int32_t* __restrict__ pos_of,
    const float* __restrict__ wgt,
    const float* __restrict__ x,
    const float* __restrict__ shared_gate_w,
    const float* __restrict__ shared_out,
    float* __restrict__ out,
    int T, int top_k, int H) {
  const int t = static_cast<int>(blockIdx.x);
  if (t >= T) return;
  __shared__ float red[32];
  float gs = 0.f;
  if (shared_gate_w && shared_out) {
    const float* xr = x + static_cast<size_t>(t) * H;
    float dot = 0.f;
    for (int d = static_cast<int>(threadIdx.x); d < H; d += static_cast<int>(blockDim.x)) {
      dot = fmaf(xr[d], shared_gate_w[d], dot);
    }
    gs = q4_sig(q4_block_sum(dot, red));
  }
  const int32_t* pt = pos_of + static_cast<size_t>(t) * top_k;
  const float* wt = wgt + static_cast<size_t>(t) * top_k;
  const float* so = shared_out ? (shared_out + static_cast<size_t>(t) * H) : nullptr;
  float* dst = out + static_cast<size_t>(t) * H;
  for (int d = static_cast<int>(threadIdx.x); d < H; d += static_cast<int>(blockDim.x)) {
    float acc = so ? (gs * so[d]) : 0.f;
    for (int j = 0; j < top_k; ++j) {
      acc = fmaf(wt[j], out_sorted[static_cast<size_t>(pt[j]) * H + d], acc);
    }
    dst[d] = acc;
  }
}

// Fast W4G128 -> FP16 dequantization (2D grid: zero 64-bit integer divisions!)
__global__ void dequant_w4g128_to_f16_kernel(const uint32_t* __restrict__ w4,
                                             const __half* __restrict__ gs,
                                             __half* __restrict__ out_f16,
                                             int rows, int K) {
  const int k8 = K >> 3;
  const int ng = K >> 7;
  const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  const int r = static_cast<int>(blockIdx.y);
  if (r >= rows || c >= k8) return;
  const long long idx = static_cast<long long>(r) * k8 + c;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);
  const __half g = gs[static_cast<long long>(r) * ng + (c >> 4)];
  const __half2 g2 = __half2half2(g);
  const uint32_t pk = w4[idx];
  uint32_t u0 = ((pk & 0xFu) | ((pk & 0xF0u) << 12)) | 0x64006400u;
  uint32_t u1 = (((pk >> 8) & 0xFu) | (((pk >> 8) & 0xF0u) << 12)) | 0x64006400u;
  uint32_t u2 = (((pk >> 16) & 0xFu) | (((pk >> 16) & 0xF0u) << 12)) | 0x64006400u;
  uint32_t u3 = (((pk >> 24) & 0xFu) | (((pk >> 24) & 0xF0u) << 12)) | 0x64006400u;
  __half2* dst = reinterpret_cast<__half2*>(out_f16 + idx * 8);
  dst[0] = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&u0), h_bias), g2);
  dst[1] = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&u1), h_bias), g2);
  dst[2] = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&u2), h_bias), g2);
  dst[3] = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&u3), h_bias), g2);
}

// Fast W4G128 -> per-row INT8 + F32 scale (for BI-V100 55 TOPS INT8 Tensor Core GEMM!)
__global__ void dequant_w4g128_to_i8_per_row_kernel(
    const uint32_t* __restrict__ w4,
    const __half* __restrict__ gs,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_scale,
    long long rows, long long K) {
  const long long r = static_cast<long long>(blockIdx.x);
  if (r >= rows) return;
  const int k8 = static_cast<int>(K >> 3);
  const int ng = static_cast<int>(K >> 7);
  const __half* sr = gs + r * ng;
  __shared__ float red[32];
  float gmax = 0.f;
  for (int g = static_cast<int>(threadIdx.x); g < ng; g += static_cast<int>(blockDim.x)) {
    gmax = fmaxf(gmax, fabsf(__half2float(sr[g])));
  }
  const float mx = q4_block_max(gmax, red);
  // max |q| <= 8, scale = (mx * 8) / 127
  const float rsc = (mx > 0.f) ? (mx * (8.0f / 127.0f)) : 0.f;
  const float inv = (rsc > 0.f) ? (1.0f / rsc) : 0.f;
  if (threadIdx.x == 0) out_scale[r] = rsc;
  const uint32_t* wr = w4 + r * k8;
  int8_t* qr = out_i8 + r * K;
  for (int c = static_cast<int>(threadIdx.x); c < k8; c += static_cast<int>(blockDim.x)) {
    const uint32_t pk = wr[c];
    const float g = __half2float(sr[c >> 4]) * inv;
    int8_t out8[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int q4 = static_cast<int>((pk >> (j * 4)) & 0xFu) - 8;
      int qi = __float2int_rn(static_cast<float>(q4) * g);
      if (qi > 127) qi = 127;
      if (qi < -127) qi = -127;
      out8[j] = static_cast<int8_t>(qi);
    }
    *reinterpret_cast<uint64_t*>(qr + c * 8) = *reinterpret_cast<uint64_t*>(out8);
  }
}

// 7. GQA-8 Decode Attention (1 CTA loads K/V once, serves all rep=8 Q heads!)
__global__ void attn_decode_gqa8_split_kernel(
    const float* __restrict__ q,
    const int8_t* __restrict__ kc,
    const int8_t* __restrict__ vc,
    const float* __restrict__ ks,
    const float* __restrict__ vs,
    const int64_t* __restrict__ slots,
    float* __restrict__ part_acc,
    float* __restrict__ part_ml,
    int n, int nh, int nkv, int hd, int split, float scale) {
  const int h = static_cast<int>(blockIdx.x) * 2 + (threadIdx.x >> 5);
  const int kvh = h / 8;
  const int sp = static_cast<int>(blockIdx.y);
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int chunk = (n + split - 1) / split;
  const int t0 = sp * chunk;
  const int t1 = min(n, t0 + chunk);

  // Each lane holds hd/32 = 8 elements of Q and acc (for hd=256).
  if (hd != 256) return;
  float qv[8];
  float acc[8];
  const float* qh = q + static_cast<size_t>(h) * 256;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    qv[i] = qh[lane * 8 + i];
    acc[i] = 0.f;
  }
  float m = -1e30f;
  float l = 0.f;

  // Two heads per block. Independent L2 reads let each warp advance
  // without synchronizing the whole KV group twice per cached token.
  for (int t = t0; t < t1; ++t) {
    const size_t row = static_cast<size_t>(slots[t]) * nkv + kvh;
    const int2 kb = reinterpret_cast<const int2*>(kc + row * 256)[lane];
    const int2 vb8 = reinterpret_cast<const int2*>(vc + row * 256)[lane];
    const float s_ks = ks[row], s_vs = vs[row];
    float dot = 0.f;
    const int8_t* kp = reinterpret_cast<const int8_t*>(&kb);
#pragma unroll
    for (int i = 0; i < 8; ++i) dot = fmaf(qv[i], static_cast<float>(kp[i]), dot);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    const float sc = dot * s_ks * scale;
    const float m_new = fmaxf(m, sc);
    const float alpha = __expf(m - m_new);
    const float beta = __expf(sc - m_new);
    l = l * alpha + beta;
    const float vb = beta * s_vs;
    const int8_t* vp = reinterpret_cast<const int8_t*>(&vb8);
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = fmaf(vb, static_cast<float>(vp[i]), acc[i] * alpha);
    m = m_new;
  }
  float* ao = part_acc + (static_cast<size_t>(h) * split + sp) * 256;
#pragma unroll
  for (int i = 0; i < 8; ++i) ao[lane * 8 + i] = acc[i];
  if (lane == 0) {
    float* ml = part_ml + (static_cast<size_t>(h) * split + sp) * 2;
    ml[0] = m;
    ml[1] = l;
  }
}

template <int REP>
__global__ void attn_decode_short_gqa_f16_kernel(
    const float* __restrict__ q,
    const float* __restrict__ gate,
    const int8_t* __restrict__ kc,
    const int8_t* __restrict__ vc,
    const float* __restrict__ ks,
    const float* __restrict__ vs,
    const int64_t* __restrict__ slots,
    __half* __restrict__ out_f16,
    int n, int nh, int nkv, int hd, float scale) {
  const int kvh = static_cast<int>(blockIdx.x);
  if (kvh >= nkv || hd != 256) return;
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  if (wid >= REP) return;
  const int h = kvh * REP + wid;
  float qv[8], acc[8];
  const float* qh = q + static_cast<size_t>(h) * 256;
#pragma unroll
  for (int i = 0; i < 8; ++i) { qv[i] = qh[lane * 8 + i]; acc[i] = 0.f; }
  float m = -1e30f, l = 0.f;
  const size_t kv_stride = static_cast<size_t>(nkv) * 256;
  __shared__ int8_t s_k[256], s_v[256];
  __shared__ float s_ks, s_vs;

  for (int t = 0; t < n; ++t) {
    const int64_t sl = slots[t];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 16) {
      reinterpret_cast<int4*>(s_k)[tid] =
          reinterpret_cast<const int4*>(kc + static_cast<size_t>(sl) * kv_stride + static_cast<size_t>(kvh) * 256)[tid];
      reinterpret_cast<int4*>(s_v)[tid] =
          reinterpret_cast<const int4*>(vc + static_cast<size_t>(sl) * kv_stride + static_cast<size_t>(kvh) * 256)[tid];
    }
    if (tid == 0) {
      s_ks = ks[static_cast<size_t>(sl) * nkv + kvh];
      s_vs = vs[static_cast<size_t>(sl) * nkv + kvh];
    }
    __syncthreads();
    float dot = 0.f;
    const int8_t* kp = s_k + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) dot = fmaf(qv[i], static_cast<float>(kp[i]), dot);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
    const float sc = dot * s_ks * scale;
    const float m_new = fmaxf(m, sc);
    const float alpha = __expf(m - m_new);
    const float beta = __expf(sc - m_new);
    l = l * alpha + beta;
    const float vb = beta * s_vs;
    const int8_t* vp = s_v + lane * 8;
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = fmaf(vb, static_cast<float>(vp[i]), acc[i] * alpha);
    m = m_new;
    __syncthreads();
  }
  const float inv_l = (l > 0.f) ? (1.0f / l) : 0.f;
  const float* gh = gate + static_cast<size_t>(h) * 256;
  __half* oh = out_f16 + static_cast<size_t>(h) * 256;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const int d = lane * 8 + i;
    oh[d] = q4_f32_to_f16_ftz(acc[i] * inv_l * q4_sig(gh[d]));
  }
}

// 8. Exact PLE Layer (dilation = 3, kernel = 4, signed-sqrt gate + residual)

// Step A: compute gated_value & norm_conv(gated_value) per token (in-place / temp buffer).
__global__ void ple_gate_norm_kernel(const float* __restrict__ key_in,
                                     const float* __restrict__ val_in,
                                     const float* __restrict__ x_in,
                                     const float* __restrict__ norm_key,
                                     const float* __restrict__ norm_query,
                                     const float* __restrict__ norm_conv,
                                     float* __restrict__ gated_out,
                                     float* __restrict__ gnorm_out,
                                     int T, int hc, int H, float eps) {
  // 1 block per (t, c)
  const int t = static_cast<int>(blockIdx.y);
  const int c = static_cast<int>(blockIdx.x);
  if (t >= T || c >= hc) return;
  const int hcH = hc * H;
  const size_t base = static_cast<size_t>(t) * hcH + static_cast<size_t>(c) * H;
  const float* kr = key_in + base;
  const float* qr = x_in + base;
  const float* nk = norm_key + static_cast<size_t>(c) * H;
  const float* nq = norm_query + static_cast<size_t>(c) * H;
  const float* nc = norm_conv + static_cast<size_t>(c) * H;
  const float* vr = val_in + static_cast<size_t>(t) * H;
  // Each 256-thread reduction needs eight warp sums. A faster warp can
  // enter the next reduction before every warp has read the previous sum.
  __shared__ float red[4][8];

  float sk = 0.f, sq = 0.f;
  for (int d = static_cast<int>(threadIdx.x); d < H; d += static_cast<int>(blockDim.x)) {
    const float kv = kr[d], qv = qr[d];
    sk = fmaf(kv, kv, sk);
    sq = fmaf(qv, qv, sq);
  }
  const float inv_k = rsqrtf(q4_block_sum(sk, red[0]) / static_cast<float>(H) + eps);
  const float inv_q = rsqrtf(q4_block_sum(sq, red[1]) / static_cast<float>(H) + eps);

  float dot = 0.f;
  for (int d = static_cast<int>(threadIdx.x); d < H; d += static_cast<int>(blockDim.x)) {
    const float kn = kr[d] * inv_k * nk[d];
    const float qn = qr[d] * inv_q * nq[d];
    dot = fmaf(kn, qn, dot);
  }
  float g = q4_block_sum(dot, red[2]) * rsqrtf(static_cast<float>(H));
  const float sign = (g > 0.f) ? 1.f : ((g < 0.f) ? -1.f : 0.f);
  g = sign * sqrtf(fmaxf(fabsf(g), 1e-6f));
  const float sg = q4_sig(g);

  float sv = 0.f;
  for (int d = static_cast<int>(threadIdx.x); d < H; d += static_cast<int>(blockDim.x)) {
    const float gv = sg * vr[d];
    gated_out[base + d] = gv;
    sv = fmaf(gv, gv, sv);
  }
  const float inv_v = rsqrtf(q4_block_sum(sv, red[3]) / static_cast<float>(H) + eps);
  for (int d = static_cast<int>(threadIdx.x); d < H; d += static_cast<int>(blockDim.x)) {
    gnorm_out[base + d] = gated_out[base + d] * inv_v * nc[d];
  }
}

// Step B: causal dilated depthwise conv1d + SiLU + add (gated + conv) to x.
// Channels are completely independent -> 1 thread per channel, processes t=0..T-1!
__global__ void ple_dilated_conv_add_kernel(const float* __restrict__ gated,
                                            const float* __restrict__ gnorm,
                                            const float* __restrict__ conv_w,
                                            const float* __restrict__ state_in,
                                            float* __restrict__ state_out,
                                            float* __restrict__ x_f32,
                                            int T, int C, int K, int D) {
  const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (c >= C) return;
  const int state_len = (K - 1) * D;
  const float* w = conv_w + static_cast<size_t>(c) * K;
  const float* si = state_in + static_cast<size_t>(c) * state_len;
  float* so = state_out + static_cast<size_t>(c) * state_len;

  // Keep ring buffer in registers (state_len = 9 for K=4, D=3).
  float ring[16];
  for (int j = 0; j < state_len; ++j) ring[j] = si[j];

  for (int t = 0; t < T; ++t) {
    const size_t idx = static_cast<size_t>(t) * C + c;
    const float xt = gnorm[idx];
    // Dilated causal taps: t-(K-1)*D, ..., t-D, t
    float acc = 0.f;
    for (int j = 0; j < K - 1; ++j) {
      acc = fmaf(ring[j * D], w[j], acc);
    }
    acc = fmaf(xt, w[K - 1], acc);
    x_f32[idx] += gated[idx] + q4_silu(acc);
    // Shift ring left by 1 and push xt at end.
    for (int j = 0; j < state_len - 1; ++j) ring[j] = ring[j + 1];
    if (state_len > 0) ring[state_len - 1] = xt;
  }
  for (int j = 0; j < state_len; ++j) so[j] = ring[j];
}

// 9. ATG Pillar 1: Persistent 16-SM Convex-Hull Fused HC (+ Optional Router)
// On BI-V100 (16 SMs, 32 MB L2, 1 HW queue, cc 7.0 non-coherent L1):
//   - grid=16, block=256 (__launch_bounds__(256, 1)) -> guaranteed 1 block/SM co-residency!
//   - Modular wrap-safe atomic barrier across 4 distinct global counters (no reset ever needed).
//   - All cross-SM reads of shared activations (xn_f16, xn_f32, low_f16, mix_f32, logits)
//     go through volatile/L2 so L1 staleness is impossible.
// Collapses:
//   - attn_hc: hc_inj + down_write + up_mix (3 kernels -> 1!)
//   - mlp_hc:  hc_inj + down_write + up_mix + router_logits + router_topk (5 kernels -> 1!)

// 10. Fused Qwen4 GDN Decode: conv1d+silu + L2norm + beta/g + delta + rms_gated_sig
// Eliminates conv_delta_prologue_decode launch (30 launches/tok), caches q/k/v in shared memory
// (eliminates 32x redundant global reads of q/k inside the delta loop!).
// Race-free for rep>=1 via double-buffered conv_state_in/out (owner vh%rep==0 writes q/k rows).
template <bool BF16>
__global__ void conv_delta_rms_gated_sig_decode_kernel(
    const float* __restrict__ conv_w,
    const float* __restrict__ qkv,
    const float* __restrict__ b,
    const float* __restrict__ a,
    const float* __restrict__ neg_expA,
    const float* __restrict__ dt_bias,
    const float* __restrict__ conv_state_in,
    float* __restrict__ conv_state_out,
    float* __restrict__ st,
    const float* __restrict__ norm_w,
    const float* __restrict__ z,
    void* __restrict__ out,
    float qscale, int rep, int nv, int kdim, float eps) {
  constexpr int dk = 128;
  constexpr int dv = 128;
  constexpr int WAY = 4;
  constexpr int NCOL = 8;
  constexpr int IPER = 32;
  constexpr int NW = 16;  // 512 threads

  const int vh = static_cast<int>(blockIdx.x);
  const int kh = vh / rep;
  const bool owner = ((vh % rep) == 0);
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;

  __shared__ float s_q[128];
  __shared__ float s_k[128];
  __shared__ float s_v[128];
  __shared__ float s_out[128];
  __shared__ float red[32];
  __shared__ float s_invq, s_invk, s_decay, s_beta;

  // Step 1: conv1d + silu for q, k, v (128 elems each, 512 threads -> only tid < 128 active!)
  if (tid < 128) {
    const int d = tid;
    const int cq = kh * dk + d;
    const float* sq_in = conv_state_in + static_cast<size_t>(cq) * 3;
    const float* wq = conv_w + static_cast<size_t>(cq) * 4;
    const float xq = qkv[cq];
    const float sq0 = sq_in[0], sq1 = sq_in[1], sq2 = sq_in[2];
    const float yq = q4_silu(fmaf(sq0, wq[0], fmaf(sq1, wq[1], fmaf(sq2, wq[2], xq * wq[3]))));
    if (owner) {
      float* sq_out = conv_state_out + static_cast<size_t>(cq) * 3;
      sq_out[0] = sq1; sq_out[1] = sq2; sq_out[2] = xq;
    }
    s_q[d] = yq;

    const int ck = kdim + kh * dk + d;
    const float* sk_in = conv_state_in + static_cast<size_t>(ck) * 3;
    const float* wk = conv_w + static_cast<size_t>(ck) * 4;
    const float xk = qkv[ck];
    const float sk0 = sk_in[0], sk1 = sk_in[1], sk2 = sk_in[2];
    const float yk = q4_silu(fmaf(sk0, wk[0], fmaf(sk1, wk[1], fmaf(sk2, wk[2], xk * wk[3]))));
    if (owner) {
      float* sk_out = conv_state_out + static_cast<size_t>(ck) * 3;
      sk_out[0] = sk1; sk_out[1] = sk2; sk_out[2] = xk;
    }
    s_k[d] = yk;

    const int cv = 2 * kdim + vh * dv + d;
    const float* sv_in = conv_state_in + static_cast<size_t>(cv) * 3;
    const float* wv = conv_w + static_cast<size_t>(cv) * 4;
    const float xv = qkv[cv];
    const float sv0 = sv_in[0], sv1 = sv_in[1], sv2 = sv_in[2];
    const float yv = q4_silu(fmaf(sv0, wv[0], fmaf(sv1, wv[1], fmaf(sv2, wv[2], xv * wv[3]))));
    float* sv_out = conv_state_out + static_cast<size_t>(cv) * 3;
    sv_out[0] = sv1; sv_out[1] = sv2; sv_out[2] = xv;
    s_v[d] = yv;

    // L2 sums inside warps 0..3
    float qq = q4_warp_sum(yq * yq);
    float kk = q4_warp_sum(yk * yk);
    if (lane == 0) {
      red[wid] = qq;
      red[4 + wid] = kk;
    }
  }
  if (tid == 0) {
    s_beta = q4_sig(b[vh]);
    const float av = a[vh] + dt_bias[vh];
    const float sp = (av > 20.f) ? av : __logf(1.f + __expf(av));
    s_decay = __expf(neg_expA[vh] * sp);
  }
  __syncthreads();
  if (tid == 0) {
    // Match the unfused BF16 prologue's shuffle reduction (stride 2 then 1).
    const int a1 = BF16 ? 2 : 1, a2 = BF16 ? 1 : 2;
    const float totq = (red[0] + red[a1]) + (red[a2] + red[3]);
    const float totk = (red[4] + red[4 + a1]) + (red[4 + a2] + red[7]);
    s_invq = rsqrtf(totq + 1e-6f) * qscale;
    s_invk = rsqrtf(totk + 1e-6f);
  }
  __syncthreads();
  if (tid < 128) {
    s_q[tid] *= s_invq;
    s_k[tid] *= s_invk;
  }
  __syncthreads();

  // Step 2: Delta recurrent step (512 threads = 16 warps, shared s_q/s_k/s_v!)
  const float decay = s_decay;
  const float rate = s_beta;
  const int part = lane / NCOL;
  const int i0 = part * IPER;
  for (int base_c = wid * NCOL; base_c < dv; base_c += NW * NCOL) {
    const int j = base_c + (lane & (NCOL - 1));
    float* col = st + static_cast<size_t>(vh) * dk * dv + j;
    const float value = s_v[j];
    float rs[IPER];
    float kv = 0.f;
#pragma unroll
    for (int ii = 0; ii < IPER; ++ii) {
      const float sv = col[static_cast<size_t>(i0 + ii) * dv] * decay;
      rs[ii] = sv;
      kv = fmaf(sv, s_k[i0 + ii], kv);
    }
#pragma unroll
    for (int off = 16; off >= NCOL; off >>= 1) kv += __shfl_xor_sync(0xffffffffu, kv, off);
    const float delta = (value - kv) * rate;
    float res = 0.f;
#pragma unroll
    for (int ii = 0; ii < IPER; ++ii) {
      const float sv = fmaf(s_k[i0 + ii], delta, rs[ii]);
      col[static_cast<size_t>(i0 + ii) * dv] = sv;
      res = fmaf(sv, s_q[i0 + ii], res);
    }
#pragma unroll
    for (int off = 16; off >= NCOL; off >>= 1) res += __shfl_xor_sync(0xffffffffu, res, off);
    if (part == 0) s_out[j] = res;
  }
  __syncthreads();

  // Step 3: Sigmoid-gated RMSNorm, matching the output projection dtype.
  if (tid < 128) {
    const float ov = s_out[tid];
    float ss = q4_warp_sum(ov * ov);
    if (lane == 0) red[wid] = ss;
  }
  __syncthreads();
  if (tid == 0) {
    const float tot = BF16 ? (red[0] + red[2]) + (red[1] + red[3])
                           : (red[0] + red[1]) + (red[2] + red[3]);
    red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
  }
  __syncthreads();
  if (tid < 128) {
    const float gv = z[static_cast<size_t>(vh) * dv + tid];
    const float yv = s_out[tid] * red[0] * norm_w[tid] * q4_sig(gv);
    const size_t idx = static_cast<size_t>(vh) * dv + tid;
    if (BF16) static_cast<uint16_t*>(out)[idx] = q4_f32_to_bf16(yv);
    else static_cast<__half*>(out)[idx] = q4_f32_to_f16_ftz(yv);
  }
}

__device__ __forceinline__ void q4_grid_bar_n(uint32_t* ctr, uint32_t target) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    atomicAdd(ctr, 1u);
    volatile uint32_t* vc = ctr;
    while (static_cast<int>(*vc - target) < 0) {}
    __threadfence();
  }
  __syncthreads();
}

// High-occupancy 64-block (4 blocks/SM = 32 warps/SM on 16-SM BI-V100!) persistent HC (+router).
// Uses tiny smem (1.5 KB/block -> 6 KB/SM!) so all 64 blocks stay strictly co-resident with 4x HBM MLP!
__global__ __launch_bounds__(256, 4) void hc_inj_read_64blk_decode_kernel(
    int do_inject, int do_rms, int do_router, int has_write,
    const float* __restrict__ h_f32,
    float* __restrict__ x_f32,
    const float* __restrict__ inj_in_f32,
    const float* __restrict__ gain_f32,
    float* __restrict__ xn_f32,
    __half* __restrict__ xn_f16,
    const uint32_t* __restrict__ down_w4,
    const __half* __restrict__ down_gs,
    const float* __restrict__ write_f32,
    __half* __restrict__ low_f16,
    float* __restrict__ inj_out_f32,
    const uint32_t* __restrict__ up_w4,
    const __half* __restrict__ up_gs,
    __half* __restrict__ mix_f16,
    float* __restrict__ mix_f32,
    const int8_t* __restrict__ router_w_i8,
    const float* __restrict__ router_s_f32,
    float* __restrict__ logits_f32,
    int32_t* __restrict__ sel_i32,
    float* __restrict__ wgt_f32,
    uint32_t* __restrict__ bar_ctrs,
    uint32_t bar_target,
    int hc, int H, int R, int E, int top_k, int norm_topk, float eps) {
  const int bid = static_cast<int>(blockIdx.x);   // 0..63
  const int tid = static_cast<int>(threadIdx.x);  // 0..255
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);
  const float inv_hc = 0.25f;

  __shared__ float s_red[32];
  __shared__ uint16_t s_low_u16[256];

  // Phase 1: Optional Inject + RMS (blocks 0..3 own streams 0..3)
  if (do_rms) {
    if (bid < 4) {
      const size_t base = static_cast<size_t>(bid) * 2048;
      const float ic = do_inject ? inj_in_f32[bid] : 0.f;
      float xv[8];
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        const float v = do_inject ? (x_f32[base + d] + ic * h_f32[d]) : x_f32[base + d];
        xv[i] = v;
        if (do_inject) x_f32[base + d] = v;
        ss = fmaf(v, v, ss);
      }
      ss = q4_warp_sum(ss);
      if (lane == 0) s_red[wid] = ss;
      __syncthreads();
      const float tot = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) +
                        ((s_red[4] + s_red[5]) + (s_red[6] + s_red[7]));
      const float inv = rsqrtf(tot * (1.0f / 2048.0f) + eps);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        const float y = xv[i] * inv * gain_f32[base + d];
        xn_f32[base + d] = y;
        xn_f16[base + d] = q4_f32_to_f16_ftz(y);
      }
    }
    q4_grid_bar_n(bar_ctrs + 0, bar_target);
  }

  // Phase 2: Down (256 rows -> 4 rows/block!) + Write (blocks 0..3 piggyback!)
  {
    const volatile uint32_t* xh_u32 = reinterpret_cast<const volatile uint32_t*>(xn_f16);
    __half2 xr[4][4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int k4 = (tid + t * 256) * 4;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint32_t raw = xh_u32[k4 + q];
        xr[t][q] = *reinterpret_cast<const __half2*>(&raw);
      }
    }
    const int r0 = bid * 4;
#pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
      const int r = r0 + rr;
      const uint32_t* wr = down_w4 + static_cast<size_t>(r) * 1024;
      const __half* sr = down_gs + static_cast<size_t>(r) * 64;
      const uint32_t p0 = wr[tid];
      const uint32_t p1 = wr[tid + 256];
      const uint32_t p2 = wr[tid + 512];
      const uint32_t p3 = wr[tid + 768];
      const float s0 = __half2float(sr[(tid * 8) >> 7]);
      const float s1 = __half2float(sr[((tid + 256) * 8) >> 7]);
      const float s2 = __half2float(sr[((tid + 512) * 8) >> 7]);
      const float s3 = __half2float(sr[((tid + 768) * 8) >> 7]);
      float acc = fmaf(q4_dot8_h2(p0, xr[0], h_bias), s0, 0.f);
      acc = fmaf(q4_dot8_h2(p1, xr[1], h_bias), s1, acc);
      acc = fmaf(q4_dot8_h2(p2, xr[2], h_bias), s2, acc);
      acc = fmaf(q4_dot8_h2(p3, xr[3], h_bias), s3, acc);
      const float tot = q4_block_sum(acc, s_red);
      if (tid == 0) low_f16[r] = q4_f32_to_f16_ftz(q4_silu(tot * inv_hc));
    }
    if (has_write && bid < 4) {
      const float* wr = write_f32 + static_cast<size_t>(bid) * 8192;
      const volatile float* xnv = xn_f32;
      float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
      for (int k = tid; k < 8192; k += 1024) {
        acc0 = fmaf(wr[k], xnv[k], acc0);
        acc1 = fmaf(wr[k + 256], xnv[k + 256], acc1);
        acc2 = fmaf(wr[k + 512], xnv[k + 512], acc2);
        acc3 = fmaf(wr[k + 768], xnv[k + 768], acc3);
      }
      const float tot = q4_block_sum((acc0 + acc1) + (acc2 + acc3), s_red);
      if (tid == 0) inj_out_f32[bid] = 2.0f * q4_sig(tot * inv_hc);
    }
    q4_grid_bar_n(bar_ctrs + 1, bar_target);
  }

  // Phase 3: Up + Mix (2048 dims -> 32 dims/block = 4 dims/warp!)
  {
    const volatile uint16_t* lv = reinterpret_cast<const volatile uint16_t*>(low_f16);
    s_low_u16[tid] = lv[tid];
    __syncthreads();
    const __half2* xp = reinterpret_cast<const __half2*>(reinterpret_cast<const __half*>(s_low_u16) + lane * 8);
    const __half2 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    const int g_idx = (lane * 8) >> 7;
    const volatile float* xnv = xn_f32;
    const int d_base = bid * 32;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int d = d_base + it * 8 + wid;
      float mix = 0.f;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const size_t row = static_cast<size_t>(c) * 2048 + d;
        const uint32_t pk = up_w4[row * 32 + lane];
        const float sv = __half2float(up_gs[row * 2 + g_idx]);
        uint32_t u0 = ((pk & 0xFu) | ((pk & 0xF0u) << 12)) | 0x64006400u;
        uint32_t u1 = (((pk >> 8) & 0xFu) | (((pk >> 8) & 0xF0u) << 12)) | 0x64006400u;
        uint32_t u2 = (((pk >> 16) & 0xFu) | (((pk >> 16) & 0xF0u) << 12)) | 0x64006400u;
        uint32_t u3 = (((pk >> 24) & 0xFu) | (((pk >> 24) & 0xF0u) << 12)) | 0x64006400u;
        __half2 p = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&u0), h_bias), x0);
        p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u1), h_bias), x1, p);
        p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u2), h_bias), x2, p);
        p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u3), h_bias), x3, p);
        const float2 pf = __half22float2(p);
        const float acc = q4_warp_sum((pf.x + pf.y) * sv);
        if (lane == 0) mix = fmaf(q4_sig(acc), xnv[row], mix);
      }
      if (lane == 0) {
        const float v = mix * inv_hc;
        mix_f32[d] = v;
        mix_f16[d] = q4_f32_to_f16_ftz(v);
      }
    }
  }

  if (!do_router) return;

  // Phase 4: Router Logits INT8 (256 experts / 64 blocks = 4 experts/block, 1 warp/expert on wid<4!)
  q4_grid_bar_n(bar_ctrs + 2, bar_target);
  if (wid < 4) {
    const int e = bid * 4 + wid;
    const volatile float* mv = mix_f32;
    const uint32_t* w4 = reinterpret_cast<const uint32_t*>(router_w_i8 + static_cast<size_t>(e) * 2048);
    float acc0 = 0.f, acc1 = 0.f;
    for (int k = lane; k < 512; k += 32) {
      const uint32_t pk = w4[k];
      const int off = k << 2;
      acc0 = fmaf(static_cast<float>(static_cast<int8_t>(pk & 0xFFu)), mv[off],
                  fmaf(static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu)), mv[off + 1], acc0));
      acc1 = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu)), mv[off + 2],
                  fmaf(static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu)), mv[off + 3], acc1));
    }
    const float acc = q4_warp_sum(acc0 + acc1);
    if (lane == 0) logits_f32[e] = acc * router_s_f32[e];
  }
  q4_grid_bar_n(bar_ctrs + 3, bar_target);

  if (bid == 0) {
    __shared__ float s_cand_v[64];
    __shared__ int s_cand_i[64];
    __shared__ float s_f;
    const volatile float* lv = logits_f32;
    float v = lv[tid];
    float mx = q4_warp_max(v);
    if (lane == 0) s_red[wid] = mx;
    __syncthreads();
    if (wid == 0) {
      float b = (lane < 8) ? s_red[lane] : -1e30f;
      b = q4_warp_max(b);
      if (lane == 0) s_f = b;
    }
    __syncthreads();
    float p = __expf(v - s_f);
    float sm = q4_warp_sum(p);
    if (lane == 0) s_red[wid] = sm;
    __syncthreads();
    if (wid == 0) {
      float b = (lane < 8) ? s_red[lane] : 0.f;
      b = q4_warp_sum(b);
      if (lane == 0) s_f = (b > 0.f) ? (1.0f / b) : 0.f;
    }
    __syncthreads();
    p *= s_f;
    float wp = p;
    int wi = tid;
    for (int j = 0; j < top_k; ++j) {
      float bp = wp;
      int be = wi;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float op = __shfl_xor_sync(0xffffffffu, bp, o);
        const int oe = __shfl_xor_sync(0xffffffffu, be, o);
        if (op > bp || (op == bp && oe < be)) { bp = op; be = oe; }
      }
      if (lane == 0) { s_cand_v[wid * 8 + j] = bp; s_cand_i[wid * 8 + j] = be; }
      if (tid == be) wp = -2.f;
    }
    __syncthreads();
    if (wid == 0) {
      float v0 = s_cand_v[lane], v1 = s_cand_v[lane + 32];
      int e0 = s_cand_i[lane], e1 = s_cand_i[lane + 32];
      float wsum = 0.f;
      for (int j = 0; j < top_k; ++j) {
        float bp = (v0 > v1 || (v0 == v1 && e0 < e1)) ? v0 : v1;
        int be = (v0 > v1 || (v0 == v1 && e0 < e1)) ? e0 : e1;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          const float op = __shfl_xor_sync(0xffffffffu, bp, o);
          const int oe = __shfl_xor_sync(0xffffffffu, be, o);
          if (op > bp || (op == bp && oe < be)) { bp = op; be = oe; }
        }
        if (lane == 0) { sel_i32[j] = be; wgt_f32[j] = bp; }
        wsum += bp;
        if (e0 == be) v0 = -2.f;
        if (e1 == be) v1 = -2.f;
      }
      if (norm_topk && lane == 0 && wsum > 0.f) {
        const float iw = 1.0f / wsum;
        for (int j = 0; j < top_k; ++j) wgt_f32[j] *= iw;
      }
    }
  }
}

// Standalone 64-block fused INT8 router logits + 3-barrier top-8 (saves 40 launches/tok!).
__global__ __launch_bounds__(256, 4) void moe_router_i8_fused_64blk_kernel(
    const int8_t* __restrict__ router_w_i8,
    const float* __restrict__ router_s_f32,
    const float* __restrict__ x_f32,
    float* __restrict__ logits_f32,
    int32_t* __restrict__ sel_i32,
    float* __restrict__ wgt_f32,
    uint32_t* __restrict__ bar_ctr,
    uint32_t bar_target,
    int E, int H, int top_k, int norm_topk) {
  const int bid = static_cast<int>(blockIdx.x);   // 0..63
  const int tid = static_cast<int>(threadIdx.x);  // 0..255
  const int lane = tid & 31;
  const int wid = tid >> 5;
  if (wid < 4) {
    const int e = bid * 4 + wid;
    if (e < E) {
      const int k4 = H >> 2;
      const uint32_t* w4 = reinterpret_cast<const uint32_t*>(router_w_i8 + static_cast<size_t>(e) * H);
      float acc0 = 0.f, acc1 = 0.f;
      for (int k = lane; k < k4; k += 32) {
        const uint32_t pk = w4[k];
        const int off = k << 2;
        acc0 = fmaf(static_cast<float>(static_cast<int8_t>(pk & 0xFFu)), x_f32[off],
                    fmaf(static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu)), x_f32[off + 1], acc0));
        acc1 = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu)), x_f32[off + 2],
                    fmaf(static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu)), x_f32[off + 3], acc1));
      }
      const float acc = q4_warp_sum(acc0 + acc1);
      if (lane == 0) logits_f32[e] = acc * router_s_f32[e];
    }
  }
  q4_grid_bar_n(bar_ctr, bar_target);
  if (bid != 0) return;

  __shared__ float s_val[8];
  __shared__ float s_cand_v[64];
  __shared__ int s_cand_i[64];
  __shared__ float s_f;
  const volatile float* lv = logits_f32;
  float v = (tid < E) ? lv[tid] : -1e30f;
  float mx = q4_warp_max(v);
  if (lane == 0) s_val[wid] = mx;
  __syncthreads();
  if (wid == 0) {
    float b = (lane < 8) ? s_val[lane] : -1e30f;
    b = q4_warp_max(b);
    if (lane == 0) s_f = b;
  }
  __syncthreads();
  float p = (tid < E) ? __expf(v - s_f) : 0.f;
  float sm = q4_warp_sum(p);
  if (lane == 0) s_val[wid] = sm;
  __syncthreads();
  if (wid == 0) {
    float b = (lane < 8) ? s_val[lane] : 0.f;
    b = q4_warp_sum(b);
    if (lane == 0) s_f = (b > 0.f) ? (1.0f / b) : 0.f;
  }
  __syncthreads();
  p *= s_f;
  float wp = p;
  int wi = tid;
  for (int j = 0; j < top_k; ++j) {
    float bp = wp;
    int be = wi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float op = __shfl_xor_sync(0xffffffffu, bp, o);
      const int oe = __shfl_xor_sync(0xffffffffu, be, o);
      if (op > bp || (op == bp && oe < be)) { bp = op; be = oe; }
    }
    if (lane == 0) { s_cand_v[wid * 8 + j] = bp; s_cand_i[wid * 8 + j] = be; }
    if (tid == be) wp = -2.f;
  }
  __syncthreads();
  if (wid == 0) {
    float v0 = s_cand_v[lane], v1 = s_cand_v[lane + 32];
    int e0 = s_cand_i[lane], e1 = s_cand_i[lane + 32];
    float wsum = 0.f;
    for (int j = 0; j < top_k; ++j) {
      float bp = (v0 > v1 || (v0 == v1 && e0 < e1)) ? v0 : v1;
      int be = (v0 > v1 || (v0 == v1 && e0 < e1)) ? e0 : e1;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float op = __shfl_xor_sync(0xffffffffu, bp, o);
        const int oe = __shfl_xor_sync(0xffffffffu, be, o);
        if (op > bp || (op == bp && oe < be)) { bp = op; be = oe; }
      }
      if (lane == 0) { sel_i32[j] = be; wgt_f32[j] = bp; }
      wsum += bp;
      if (e0 == be) v0 = -2.f;
      if (e1 == be) v1 = -2.f;
    }
    if (norm_topk && lane == 0 && wsum > 0.f) {
      const float iw = 1.0f / wsum;
      for (int j = 0; j < top_k; ++j) wgt_f32[j] *= iw;
    }
  }
}

// Step 1: fast per-row scale kernel for batched W4G128 -> INT8 [K, N] (1 warp per row).
__global__ void dequant_w4g128_batch_scale_kernel(
    const __half* __restrict__ gs_base,
    const int32_t* __restrict__ exp_ids,
    float* __restrict__ out_scale,
    int N, int K) {
  const int r = static_cast<int>(blockIdx.x);
  const int bi = static_cast<int>(blockIdx.y);
  if (r >= N) return;
  const int e = exp_ids[bi];
  const int ng = K >> 7;
  const int lane = static_cast<int>(threadIdx.x);
  const __half* sr = gs_base + (static_cast<size_t>(e) * N + r) * ng;
  float mx = 0.f;
  for (int g = lane; g < ng; g += 32) mx = fmaxf(mx, fabsf(__half2float(sr[g])));
  mx = q4_warp_max(mx);
  if (lane == 0) out_scale[static_cast<size_t>(bi) * N + r] = (mx > 0.f) ? (mx * (8.0f / 127.0f)) : 0.f;
}

// Step 2: 32x32 shared-memory coalesced W4G128 -> transposed INT8 [K, N]!
// grid = (N/32, K/32, B), block = 128 threads (exact 1 uint32 load/thread!).
// Replaces 1-byte stride-N scatter (~550 ms -> ~25 ms, ~20x faster!).
__global__ void dequant_w4g128_batch_to_i8_kn_tiled_kernel(
    const uint32_t* __restrict__ w4_base,
    const __half* __restrict__ gs_base,
    const int32_t* __restrict__ exp_ids,
    const float* __restrict__ out_scale,
    int8_t* __restrict__ out_w_kn,
    int N, int K) {
  __shared__ int8_t sm[32][33];  // +1 pad eliminates shared-mem bank conflict on transpose!
  const int n0 = static_cast<int>(blockIdx.x) * 32;
  const int k0 = static_cast<int>(blockIdx.y) * 32;
  const int bi = static_cast<int>(blockIdx.z);
  const int e = exp_ids[bi];
  const int tid = static_cast<int>(threadIdx.x);  // 0..127
  const int k8_tot = K >> 3;
  const int ng = K >> 7;

  // Coalesced W4 read: n_loc = tid/4 (0..31), k8_loc = tid%4 (0..3) -> 4 consecutive uint32/row!
  const int n_loc = tid >> 2;
  const int k8_loc = tid & 3;
  const int r = n0 + n_loc;
  const uint32_t pk = w4_base[(static_cast<size_t>(e) * N + r) * k8_tot + (k0 >> 3) + k8_loc];
  const float rsc = out_scale[static_cast<size_t>(bi) * N + r];
  const float g = (rsc > 0.f) ? (__half2float(gs_base[(static_cast<size_t>(e) * N + r) * ng + (k0 >> 7)]) / rsc) : 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int q4 = static_cast<int>((pk >> (j * 4)) & 0xFu) - 8;
    int qi = __float2int_rn(static_cast<float>(q4) * g);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    sm[k8_loc * 8 + j][n_loc] = static_cast<int8_t>(qi);
  }
  __syncthreads();

  // Coalesced [K, N] write: 32 lanes write 32 contiguous bytes along N (1 exact 32B sector!).
  const int wn = tid & 31;
  const int wk_base = (tid >> 5) * 8;
  int8_t* dst_base = out_w_kn + static_cast<size_t>(bi) * K * N + (n0 + wn);
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int kl = wk_base + j;
    dst_base[static_cast<size_t>(k0 + kl) * N] = sm[kl][wn];
  }
}

// Batched W4G128 -> transposed INT8 [K, N] + per-row scale (for ATG chord-routed INT8 NN MoE prefill!).
__global__ void dequant_w4g128_batch_to_i8_kn_kernel(
    const uint32_t* __restrict__ w4_base,
    const __half* __restrict__ gs_base,
    const int32_t* __restrict__ exp_ids,
    int8_t* __restrict__ out_w_kn,
    float* __restrict__ out_scale,
    int N, int K) {
  const int r = static_cast<int>(blockIdx.x);
  const int bi = static_cast<int>(blockIdx.y);
  if (r >= N) return;
  const int e = exp_ids[bi];
  const int k8 = K >> 3;
  const int ng = K >> 7;
  const __half* sr = gs_base + (static_cast<size_t>(e) * N + r) * ng;
  __shared__ float red[32];
  float gmax = 0.f;
  for (int g = static_cast<int>(threadIdx.x); g < ng; g += static_cast<int>(blockDim.x)) {
    gmax = fmaxf(gmax, fabsf(__half2float(sr[g])));
  }
  const float mx = q4_block_max(gmax, red);
  const float rsc = (mx > 0.f) ? (mx * (8.0f / 127.0f)) : 0.f;
  const float inv = (rsc > 0.f) ? (1.0f / rsc) : 0.f;
  if (threadIdx.x == 0) out_scale[static_cast<size_t>(bi) * N + r] = rsc;

  const uint32_t* wr = w4_base + (static_cast<size_t>(e) * N + r) * k8;
  int8_t* dst_kn = out_w_kn + static_cast<size_t>(bi) * K * N + r;
  for (int c = static_cast<int>(threadIdx.x); c < k8; c += static_cast<int>(blockDim.x)) {
    const uint32_t pk = wr[c];
    const float g = __half2float(sr[c >> 4]) * inv;
    const int k0 = c << 3;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int q4 = static_cast<int>((pk >> (j * 4)) & 0xFu) - 8;
      int qi = __float2int_rn(static_cast<float>(q4) * g);
      if (qi > 127) qi = 127;
      if (qi < -127) qi = -127;
      dst_kn[static_cast<size_t>(k0 + j) * N] = static_cast<int8_t>(qi);
    }
  }
}

// Chord-strided (ldc) w8a8 gate_up + silu -> INT8 per-row activation quant for MoE prefill.
__global__ void w8a8_gu_silu_quant_i8_ldc_kernel(
    const int32_t* __restrict__ c_i32,
    const float* __restrict__ x_s,
    const float* __restrict__ w_s,
    int8_t* __restrict__ out_q,
    float* __restrict__ out_s,
    int p0, int cnt, int I, int ldc) {
  const int m = static_cast<int>(blockIdx.x);
  if (m >= cnt) return;
  const int tid = static_cast<int>(threadIdx.x);
  const int row = p0 + m;
  const int32_t* cr = c_i32 + static_cast<size_t>(m) * ldc;
  const float xs = x_s[row];
  extern __shared__ float buf[];
  __shared__ float red[32];
  float amax = 0.f;
  for (int i = tid; i < I; i += static_cast<int>(blockDim.x)) {
    const float g = static_cast<float>(cr[i]) * xs * w_s[i];
    const float u = static_cast<float>(cr[i + I]) * xs * w_s[i + I];
    const float y = q4_silu(g) * u;
    buf[i] = y;
    amax = fmaxf(amax, fabsf(y));
  }
  const float mx = q4_block_max(amax, red);
  const float sc = fmaxf(mx, 1e-5f) / 127.0f;
  const float inv = 1.0f / sc;
  if (tid == 0) out_s[row] = sc;
  int8_t* qr = out_q + static_cast<size_t>(row) * I;
  for (int i = tid; i < I; i += static_cast<int>(blockDim.x)) {
    int q = __float2int_rn(buf[i] * inv);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    qr[i] = static_cast<int8_t>(q);
  }
}

__device__ __forceinline__ void q4_grid_bar16(uint32_t* ctr, uint32_t target) {
  __syncthreads();
  if (threadIdx.x == 0) {
    __threadfence();
    atomicAdd(ctr, 1u);
    volatile uint32_t* vc = ctr;
    while (static_cast<int>(*vc - target) < 0) {}
    __threadfence();
  }
  __syncthreads();
}

__global__ __launch_bounds__(256, 1) void hc_inj_read_16sm_decode_kernel(
    int do_inject, int do_rms, int do_router, int has_write,
    const float* __restrict__ h_f32,
    float* __restrict__ x_f32,
    const float* __restrict__ inj_in_f32,
    const float* __restrict__ gain_f32,
    float* __restrict__ xn_f32,
    __half* __restrict__ xn_f16,
    const uint32_t* __restrict__ down_w4,
    const __half* __restrict__ down_gs,
    const float* __restrict__ write_f32,
    __half* __restrict__ low_f16,
    float* __restrict__ inj_out_f32,
    const uint32_t* __restrict__ up_w4,
    const __half* __restrict__ up_gs,
    __half* __restrict__ mix_f16,
    float* __restrict__ mix_f32,
    const int8_t* __restrict__ router_w_i8,
    const float* __restrict__ router_s_f32,
    float* __restrict__ logits_f32,
    int32_t* __restrict__ sel_i32,
    float* __restrict__ wgt_f32,
    uint32_t* __restrict__ bar_ctrs,
    uint32_t bar_target,
    int hc, int H, int R, int E, int top_k, int norm_topk, float eps) {
  const int bid = static_cast<int>(blockIdx.x);   // 0..15
  const int tid = static_cast<int>(threadIdx.x);  // 0..255
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);
  const float inv_hc = 0.25f;  // hc == 4

  __shared__ float s_red[32];
  __shared__ uint16_t s_low_u16[256];
  __shared__ float s_act[2048];

  // Phase 1: Optional Inject + Grouped Zero-Centered RMSNorm (blocks 0..3 own streams 0..3)
  if (do_rms) {
    if (bid < 4) {
      const size_t base = static_cast<size_t>(bid) * 2048;
      const float ic = do_inject ? inj_in_f32[bid] : 0.f;
      float xv[8];
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        const float v = do_inject ? (x_f32[base + d] + ic * h_f32[d]) : x_f32[base + d];
        xv[i] = v;
        if (do_inject) x_f32[base + d] = v;
        ss = fmaf(v, v, ss);
      }
      ss = q4_warp_sum(ss);
      if (lane == 0) s_red[wid] = ss;
      __syncthreads();
      const float tot = ((s_red[0] + s_red[1]) + (s_red[2] + s_red[3])) +
                        ((s_red[4] + s_red[5]) + (s_red[6] + s_red[7]));
      const float inv = rsqrtf(tot * (1.0f / 2048.0f) + eps);
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int d = tid + i * 256;
        const float y = xv[i] * inv * gain_f32[base + d];
        xn_f32[base + d] = y;
        xn_f16[base + d] = q4_f32_to_f16_ftz(y);
      }
    }
    q4_grid_bar16(bar_ctrs + 0, bar_target);
  }

  // Phase 2: Down (256 rows -> 16 rows/block) + Write (blocks 0..3 piggyback!)
  // Each thread caches its 32 own halfs (16 __half2) ONCE in registers via volatile/L2 reads
  // and reuses them across ALL 16 down rows!
  {
    const volatile uint32_t* xh_u32 = reinterpret_cast<const volatile uint32_t*>(xn_f16);
    __half2 xr[4][4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
      const int k4 = (tid + t * 256) * 4;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        const uint32_t raw = xh_u32[k4 + q];
        xr[t][q] = *reinterpret_cast<const __half2*>(&raw);
      }
    }
    const int r0 = bid * 16;
#pragma unroll
    for (int rr = 0; rr < 16; ++rr) {
      const int r = r0 + rr;
      const uint32_t* wr = down_w4 + static_cast<size_t>(r) * 1024;
      const __half* sr = down_gs + static_cast<size_t>(r) * 64;
      const uint32_t p0 = wr[tid];
      const uint32_t p1 = wr[tid + 256];
      const uint32_t p2 = wr[tid + 512];
      const uint32_t p3 = wr[tid + 768];
      const float s0 = __half2float(sr[(tid * 8) >> 7]);
      const float s1 = __half2float(sr[((tid + 256) * 8) >> 7]);
      const float s2 = __half2float(sr[((tid + 512) * 8) >> 7]);
      const float s3 = __half2float(sr[((tid + 768) * 8) >> 7]);
      float acc = fmaf(q4_dot8_h2(p0, xr[0], h_bias), s0, 0.f);
      acc = fmaf(q4_dot8_h2(p1, xr[1], h_bias), s1, acc);
      acc = fmaf(q4_dot8_h2(p2, xr[2], h_bias), s2, acc);
      acc = fmaf(q4_dot8_h2(p3, xr[3], h_bias), s3, acc);
      const float tot = q4_block_sum(acc, s_red);
      if (tid == 0) {
        low_f16[r] = q4_f32_to_f16_ftz(q4_silu(tot * inv_hc));
      }
    }
    if (has_write && bid < 4) {
      const float* wr = write_f32 + static_cast<size_t>(bid) * 8192;
      const volatile float* xnv = xn_f32;
      float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
      for (int k = tid; k < 8192; k += 1024) {
        acc0 = fmaf(wr[k], xnv[k], acc0);
        acc1 = fmaf(wr[k + 256], xnv[k + 256], acc1);
        acc2 = fmaf(wr[k + 512], xnv[k + 512], acc2);
        acc3 = fmaf(wr[k + 768], xnv[k + 768], acc3);
      }
      const float tot = q4_block_sum((acc0 + acc1) + (acc2 + acc3), s_red);
      if (tid == 0) inj_out_f32[bid] = 2.0f * q4_sig(tot * inv_hc);
    }
    q4_grid_bar16(bar_ctrs + 1, bar_target);
  }

  // Phase 3: Up + Mix (2048 dims -> 128 dims/block; 16x register reuse of low_f16!)
  {
    const volatile uint16_t* lv = reinterpret_cast<const volatile uint16_t*>(low_f16);
    s_low_u16[tid] = lv[tid];
    __syncthreads();
    const __half2* xp = reinterpret_cast<const __half2*>(reinterpret_cast<const __half*>(s_low_u16) + lane * 8);
    const __half2 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
    const int g_idx = (lane * 8) >> 7;
    const volatile float* xnv = xn_f32;
    const int d_base = bid * 128;

    for (int it = 0; it < 16; ++it) {
      const int d = d_base + it * 8 + wid;
      float mix = 0.f;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const size_t row = static_cast<size_t>(c) * 2048 + d;
        const uint32_t pk = up_w4[row * 32 + lane];
        const float sv = __half2float(up_gs[row * 2 + g_idx]);
        uint32_t u0 = ((pk & 0xFu) | ((pk & 0xF0u) << 12)) | 0x64006400u;
        uint32_t u1 = (((pk >> 8) & 0xFu) | (((pk >> 8) & 0xF0u) << 12)) | 0x64006400u;
        uint32_t u2 = (((pk >> 16) & 0xFu) | (((pk >> 16) & 0xF0u) << 12)) | 0x64006400u;
        uint32_t u3 = (((pk >> 24) & 0xFu) | (((pk >> 24) & 0xF0u) << 12)) | 0x64006400u;
        __half2 p = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&u0), h_bias), x0);
        p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u1), h_bias), x1, p);
        p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u2), h_bias), x2, p);
        p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u3), h_bias), x3, p);
        const float2 pf = __half22float2(p);
        const float acc = q4_warp_sum((pf.x + pf.y) * sv);
        if (lane == 0) mix = fmaf(q4_sig(acc), xnv[row], mix);
      }
      if (lane == 0) {
        const float v = mix * inv_hc;
        mix_f32[d] = v;
        mix_f16[d] = q4_f32_to_f16_ftz(v);
      }
    }
  }

  if (!do_router) return;

  // Phase 4: Router Logits INT8 (16 experts/block) + Parallel Top-8 (Block 0)
  q4_grid_bar16(bar_ctrs + 2, bar_target);
  {
    const volatile float* mv = mix_f32;
    for (int i = tid; i < 2048; i += 256) s_act[i] = mv[i];
    __syncthreads();
    const int e0 = bid * 16;
    for (int pass = 0; pass < 2; ++pass) {
      const int e = e0 + pass * 8 + wid;
      const uint32_t* w4 = reinterpret_cast<const uint32_t*>(router_w_i8 + static_cast<size_t>(e) * 2048);
      float acc0 = 0.f, acc1 = 0.f;
      for (int k = lane; k < 512; k += 32) {
        const uint32_t pk = w4[k];
        const int off = k << 2;
        acc0 = fmaf(static_cast<float>(static_cast<int8_t>(pk & 0xFFu)), s_act[off],
                    fmaf(static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu)), s_act[off + 1], acc0));
        acc1 = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu)), s_act[off + 2],
                    fmaf(static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu)), s_act[off + 3], acc1));
      }
      const float acc = q4_warp_sum(acc0 + acc1);
      if (lane == 0) logits_f32[e] = acc * router_s_f32[e];
    }
    q4_grid_bar16(bar_ctrs + 3, bar_target);
  }

  if (bid == 0) {
    __shared__ float s_val[8];
    __shared__ float s_cand_v[64];
    __shared__ int s_cand_i[64];
    __shared__ float s_f;
    const volatile float* lv = logits_f32;
    float v = lv[tid];
    float mx = q4_warp_max(v);
    if (lane == 0) s_val[wid] = mx;
    __syncthreads();
    if (wid == 0) {
      float b = (lane < 8) ? s_val[lane] : -1e30f;
      b = q4_warp_max(b);
      if (lane == 0) s_f = b;
    }
    __syncthreads();
    float p = __expf(v - s_f);
    float sm = q4_warp_sum(p);
    if (lane == 0) s_val[wid] = sm;
    __syncthreads();
    if (wid == 0) {
      float b = (lane < 8) ? s_val[lane] : 0.f;
      b = q4_warp_sum(b);
      if (lane == 0) s_f = (b > 0.f) ? (1.0f / b) : 0.f;
    }
    __syncthreads();
    p *= s_f;

    float wp = p;
    int wi = tid;
    for (int j = 0; j < top_k; ++j) {
      float bp = wp;
      int be = wi;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float op = __shfl_xor_sync(0xffffffffu, bp, o);
        const int oe = __shfl_xor_sync(0xffffffffu, be, o);
        if (op > bp || (op == bp && oe < be)) { bp = op; be = oe; }
      }
      if (lane == 0) { s_cand_v[wid * 8 + j] = bp; s_cand_i[wid * 8 + j] = be; }
      if (tid == be) wp = -2.f;
    }
    __syncthreads();
    if (wid == 0) {
      float v0 = s_cand_v[lane], v1 = s_cand_v[lane + 32];
      int e0 = s_cand_i[lane], e1 = s_cand_i[lane + 32];
      float wsum = 0.f;
      for (int j = 0; j < top_k; ++j) {
        float bp = (v0 > v1 || (v0 == v1 && e0 < e1)) ? v0 : v1;
        int be = (v0 > v1 || (v0 == v1 && e0 < e1)) ? e0 : e1;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
          const float op = __shfl_xor_sync(0xffffffffu, bp, o);
          const int oe = __shfl_xor_sync(0xffffffffu, be, o);
          if (op > bp || (op == bp && oe < be)) { bp = op; be = oe; }
        }
        if (lane == 0) { sel_i32[j] = be; wgt_f32[j] = bp; }
        wsum += bp;
        if (e0 == be) v0 = -2.f;
        if (e1 == be) v1 = -2.f;
      }
      if (norm_topk && lane == 0 && wsum > 0.f) {
        const float iw = 1.0f / wsum;
        for (int j = 0; j < top_k; ++j) wgt_f32[j] *= iw;
      }
    }
  }
}

}  // namespace

// C ABI Exports

extern "C" int coffin_rms_norm_gated_oh_f16_sig_quant_i8(
    const void* Oh, const void* wp, const void* gate_strided,
    void* out_q, void* out_s,
    int T, int H, int NC, int C, int D, long long gate_stride, float eps,
    void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!Oh || !wp || !gate_strided || !out_q || !out_s) {
    return cx::fail(e, "rms_norm_gated_oh_f16_sig_quant_i8 needs non-null pointers");
  }
  if (T <= 0 || H <= 0 || D <= 0 || NC <= 0 || C <= 0) {
    return cx::fail(e, "rms_norm_gated_oh_f16_sig_quant_i8 bad dims");
  }
  const size_t smem = (static_cast<size_t>(H) * D + 32) * sizeof(float);
  rms_norm_gated_oh_f16_sig_quant_i8_kernel<<<dim3(static_cast<unsigned>(T)), 256, smem,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const __half*>(Oh), static_cast<const float*>(wp),
      static_cast<const float*>(gate_strided), static_cast<int8_t*>(out_q),
      static_cast<float*>(out_s), T, H, NC, C, D, gate_stride, eps);
  return cx::finish(e);
}

extern "C" int coffin_rms_norm_gated_sig_strided(
    const void* xp, const void* wp, const void* gatep, void* yp,
    int tokens, int num_v, int dv, long long gate_stride, float eps,
    void* stream, char* errbuf, int errlen) {
  cx::Err e{errbuf, errlen};
  if (errbuf && errlen > 0) errbuf[0] = 0;
  if (!xp || !wp || !gatep || !yp) {
    return cx::fail(e, "rms_norm_gated_sig_strided needs non-null pointers");
  }
  const int rows = tokens * num_v;
  if (rows <= 0 || dv <= 0) return cx::fail(e, "rms_norm_gated_sig_strided bad dims");
  rms_norm_gated_sig_strided_kernel<<<dim3(static_cast<unsigned>(rows)), 128, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(xp), static_cast<const float*>(wp),
      static_cast<const float*>(gatep), static_cast<float*>(yp),
      tokens, num_v, dv, gate_stride, eps);
  return cx::finish(e);
}

extern "C" int coffin_embed_lookup_bf16_repeat(
    const void* table_bf16, const void* token_ids_i32, void* out_f32,
    int T, int H, int hc, void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!table_bf16 || !token_ids_i32 || !out_f32 || T <= 0 || H <= 0 || hc <= 0) {
    return cx::fail(e, "embed_lookup_bf16_repeat bad args");
  }
  embed_lookup_bf16_repeat_kernel<<<dim3(static_cast<unsigned>(T)), 256, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(table_bf16), static_cast<const int32_t*>(token_ids_i32),
      static_cast<float*>(out_f32), T, H, hc);
  return cx::finish(e);
}

extern "C" int coffin_bf16_to_f32(const void* in_bf16, void* out_f32, long long n,
                                  void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (n <= 0) return 0;
  const int blocks = static_cast<int>((n + 255) / 256);
  bf16_to_f32_kernel<<<dim3(static_cast<unsigned>(blocks)), 256, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(in_bf16), static_cast<float*>(out_f32), n);
  return cx::finish(e);
}

extern "C" int coffin_f16_to_f32(const void* in_f16, void* out_f32, long long n,
                                 void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (n <= 0) return 0;
  const int blocks = static_cast<int>((n + 255) / 256);
  f16_to_f32_kernel<<<dim3(static_cast<unsigned>(blocks)), 256, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const __half*>(in_f16), static_cast<float*>(out_f32), n);
  return cx::finish(e);
}

extern "C" int coffin_quant_act_i8_from_f16(const void* x_f16, void* out_q, void* out_s,
                                            int T, int K, void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (T <= 0 || K <= 0) return cx::fail(e, "quant_act_i8_from_f16 bad dims");
  quant_act_i8_from_f16_kernel<<<dim3(static_cast<unsigned>(T)), 256, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const __half*>(x_f16), static_cast<int8_t*>(out_q),
      static_cast<float*>(out_s), T, K);
  return cx::finish(e);
}

static int q4_hc_rms_mode() {
  static const int m = []() {
    const char* v = std::getenv("COFFIN_CX_Q4_HC_RMS_MODE");
    return (v && *v) ? std::atoi(v) : 2;  // 0=t256, 1=t512, 2=4blk (default fastest!)
  }();
  return m;
}

extern "C" int coffin_grouped_rms_zero_multi(
    const void* x_f32, const void* gain_f32,
    void* xn_f32, void* xn_f16, void* xn_bf16, void* xn_q, void* xn_s,
    int T, int hc, int H, float eps, void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!x_f32 || !gain_f32 || T <= 0 || hc <= 0 || H <= 0 || hc > 16) {
    return cx::fail(e, "grouped_rms_zero_multi bad args");
  }
  if (hc == 4 && H == 2048 && !xn_q) {
    const int mode = q4_hc_rms_mode();
    auto cs = reinterpret_cast<cudaStream_t>(stream);
    if (mode == 2) {
      grouped_rms_zero_hc4_4blk_kernel<false><<<dim3(4, static_cast<unsigned>(T)), 256, 0, cs>>>(
          static_cast<const float*>(x_f32), nullptr, nullptr,
          static_cast<const float*>(gain_f32), nullptr,
          static_cast<float*>(xn_f32), static_cast<__half*>(xn_f16),
          static_cast<uint16_t*>(xn_bf16), T, H, eps);
    } else if (mode == 1) {
      grouped_rms_zero_hc4_t512_kernel<false><<<dim3(static_cast<unsigned>(T)), 512, 0, cs>>>(
          static_cast<const float*>(x_f32), nullptr, nullptr,
          static_cast<const float*>(gain_f32), nullptr,
          static_cast<float*>(xn_f32), static_cast<__half*>(xn_f16),
          static_cast<uint16_t*>(xn_bf16), T, H, eps);
    } else {
      grouped_rms_zero_hc4_fast_kernel<false><<<dim3(static_cast<unsigned>(T)), 256, 0, cs>>>(
          static_cast<const float*>(x_f32), nullptr, nullptr,
          static_cast<const float*>(gain_f32), nullptr,
          static_cast<float*>(xn_f32), static_cast<__half*>(xn_f16),
          static_cast<uint16_t*>(xn_bf16), T, H, eps);
    }
    return cx::finish(e);
  }
  grouped_rms_zero_multi_kernel<false><<<dim3(static_cast<unsigned>(T)), 256, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(x_f32), nullptr, nullptr,
      static_cast<const float*>(gain_f32), nullptr,
      static_cast<float*>(xn_f32), static_cast<__half*>(xn_f16),
      static_cast<uint16_t*>(xn_bf16), static_cast<int8_t*>(xn_q),
      static_cast<float*>(xn_s), T, hc, H, eps);
  return cx::finish(e);
}

extern "C" int coffin_hc_inject_grouped_rms_multi(
    const void* h_f32, const void* prev_xn_f32, const void* inject_f32,
    const void* gain_f32, void* x_out_f32, void* xn_f32,
    void* xn_f16, void* xn_bf16, void* xn_q, void* xn_s,
    int T, int hc, int H, float eps, void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!h_f32 || !prev_xn_f32 || !inject_f32 || !gain_f32 || T <= 0 || hc <= 0 || H <= 0 || hc > 16) {
    return cx::fail(e, "hc_inject_grouped_rms_multi bad args");
  }
  if (hc == 4 && H == 2048 && !xn_q) {
    const int mode = q4_hc_rms_mode();
    auto cs = reinterpret_cast<cudaStream_t>(stream);
    if (mode == 2) {
      grouped_rms_zero_hc4_4blk_kernel<true><<<dim3(4, static_cast<unsigned>(T)), 256, 0, cs>>>(
          static_cast<const float*>(h_f32), static_cast<const float*>(prev_xn_f32),
          static_cast<const float*>(inject_f32), static_cast<const float*>(gain_f32),
          static_cast<float*>(x_out_f32), static_cast<float*>(xn_f32),
          static_cast<__half*>(xn_f16), static_cast<uint16_t*>(xn_bf16), T, H, eps);
    } else if (mode == 1) {
      grouped_rms_zero_hc4_t512_kernel<true><<<dim3(static_cast<unsigned>(T)), 512, 0, cs>>>(
          static_cast<const float*>(h_f32), static_cast<const float*>(prev_xn_f32),
          static_cast<const float*>(inject_f32), static_cast<const float*>(gain_f32),
          static_cast<float*>(x_out_f32), static_cast<float*>(xn_f32),
          static_cast<__half*>(xn_f16), static_cast<uint16_t*>(xn_bf16), T, H, eps);
    } else {
      grouped_rms_zero_hc4_fast_kernel<true><<<dim3(static_cast<unsigned>(T)), 256, 0, cs>>>(
          static_cast<const float*>(h_f32), static_cast<const float*>(prev_xn_f32),
          static_cast<const float*>(inject_f32), static_cast<const float*>(gain_f32),
          static_cast<float*>(x_out_f32), static_cast<float*>(xn_f32),
          static_cast<__half*>(xn_f16), static_cast<uint16_t*>(xn_bf16), T, H, eps);
    }
    return cx::finish(e);
  }
  if (hc == 4 && H == 2048 && xn_q && xn_s && xn_f32 && x_out_f32 && !xn_f16 && !xn_bf16) {
    hc_inject_rms_quant_kernel<<<T, 1024, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(h_f32), static_cast<const float*>(prev_xn_f32),
        static_cast<const float*>(inject_f32), static_cast<const float*>(gain_f32),
        static_cast<float*>(x_out_f32), static_cast<float*>(xn_f32),
        static_cast<int8_t*>(xn_q), static_cast<float*>(xn_s), eps);
    return cx::finish(e);
  }
  grouped_rms_zero_multi_kernel<true><<<dim3(static_cast<unsigned>(T)), 256, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(h_f32), static_cast<const float*>(prev_xn_f32),
      static_cast<const float*>(inject_f32), static_cast<const float*>(gain_f32),
      static_cast<float*>(x_out_f32), static_cast<float*>(xn_f32),
      static_cast<__half*>(xn_f16), static_cast<uint16_t*>(xn_bf16),
      static_cast<int8_t*>(xn_q), static_cast<float*>(xn_s), T, hc, H, eps);
  return cx::finish(e);
}

extern "C" int coffin_hc_down_write_i4_decode(
    const void* down_w4, const void* down_gs, const void* write_f32,
    const void* xn_f16, const void* xn_f32,
    void* low_f16, void* inject_f32,
    int R, int hc, int hcH, void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!down_w4 || !down_gs || !xn_f16 || !low_f16 || R <= 0 || hc <= 0 || (hcH & 127) != 0) {
    return cx::fail(e, "hc_down_write_i4_decode bad args");
  }
  const int blocks = (hc <= R) ? R : (R + hc);
  hc_down_write_i4_decode_kernel<<<dim3(static_cast<unsigned>(blocks)), 256, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint32_t*>(down_w4), static_cast<const __half*>(down_gs),
      static_cast<const float*>(write_f32), static_cast<const __half*>(xn_f16),
      static_cast<const float*>(xn_f32), static_cast<__half*>(low_f16),
      static_cast<float*>(inject_f32), R, hc, hcH);
  return cx::finish(e);
}

extern "C" int coffin_hc_up_mix_i4_decode(
    const void* up_w4, const void* up_gs, const void* low_f16,
    const void* xn_f32, void* mixed_f16, void* mixed_bf16, void* mixed_f32,
    int hc, int H, int R, void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!up_w4 || !up_gs || !low_f16 || !xn_f32 || H <= 0 || R <= 0 || (R & 127) != 0) {
    return cx::fail(e, "hc_up_mix_i4_decode bad args");
  }
  // 256 threads = 8 warps = 8 output dims per block (zero shared memory, zero barriers!).
  const int blocks = (H + 7) / 8;
  hc_up_mix_i4_decode_kernel<<<dim3(static_cast<unsigned>(blocks)), 256, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint32_t*>(up_w4), static_cast<const __half*>(up_gs),
      static_cast<const __half*>(low_f16), static_cast<const float*>(xn_f32),
      static_cast<__half*>(mixed_f16), static_cast<uint16_t*>(mixed_bf16),
      static_cast<float*>(mixed_f32), hc, H, R);
  return cx::finish(e);
}

extern "C" int coffin_silu_scale_quant_i8(
    const void* in_f32, float scale, void* out_q, void* out_s,
    int T, int R, void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!in_f32 || !out_q || !out_s || T <= 0 || R <= 0) {
    return cx::fail(e, "silu_scale_quant_i8 bad args");
  }
  const size_t smem = static_cast<size_t>(R) * sizeof(float);
  silu_scale_quant_i8_kernel<<<dim3(static_cast<unsigned>(T)), 256, smem,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(in_f32), scale,
      static_cast<int8_t*>(out_q), static_cast<float*>(out_s), T, R);
  return cx::finish(e);
}

extern "C" int coffin_silu_scale_f32_inplace(void* buf_f32, float scale, long long n,
                                             void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!buf_f32 || n <= 0) return 0;
  const int blocks = static_cast<int>((n + 255) / 256);
  silu_scale_f32_inplace_kernel<<<dim3(static_cast<unsigned>(blocks)), 256, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<float*>(buf_f32), scale, n);
  return cx::finish(e);
}

extern "C" int coffin_hc_write_gate_f32(
    const void* write_w_f32, const void* xn_f32, void* inject_f32,
    int T, int hc, int hcH, void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!write_w_f32 || !xn_f32 || !inject_f32 || T <= 0 || hc <= 0 || hcH <= 0) {
    return cx::fail(e, "hc_write_gate_f32 bad args");
  }
  hc_write_gate_f32_kernel<<<dim3(static_cast<unsigned>(hc), static_cast<unsigned>(T)), 256, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(write_w_f32), static_cast<const float*>(xn_f32),
      static_cast<float*>(inject_f32), T, hc, hcH);
  return cx::finish(e);
}

extern "C" int coffin_q4_hc_mix_i32(const void* up_i32, int ldc, const void* xs, const void* ws,
                         const void* xn, void* mixed, void* mixed_f16, void* mixed_q,
                         void* mixed_s, int T, void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (!up_i32 || !xs || !ws || !xn || !mixed || !mixed_f16 || ldc < 8192 || T <= 0 ||
      !mixed_q || !mixed_s) return cx::fail(e, "q4_hc_mix_i32 bad args");
  hc_mix_i32_kernel<<<T, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const int32_t*>(up_i32), ldc, static_cast<const float*>(xs),
      static_cast<const float*>(ws), static_cast<const float*>(xn), static_cast<float*>(mixed),
      static_cast<__half*>(mixed_f16), static_cast<int8_t*>(mixed_q), static_cast<float*>(mixed_s));
  return cx::finish(e);
}

extern "C" int coffin_hc_up_mix_prefill(
    const void* up_f32, const void* xn_f32,
    void* mixed_f32, void* mixed_f16, void* mixed_q, void* mixed_s,
    int T, int hc, int H, void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!up_f32 || !xn_f32 || T <= 0 || hc <= 0 || H <= 0) {
    return cx::fail(e, "hc_up_mix_prefill bad args");
  }
  const size_t smem = mixed_q ? static_cast<size_t>(H) * sizeof(float) : 0;
  hc_up_mix_prefill_kernel<<<dim3(static_cast<unsigned>(T)), 256, smem,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(up_f32), static_cast<const float*>(xn_f32),
      static_cast<float*>(mixed_f32), static_cast<__half*>(mixed_f16),
      static_cast<int8_t*>(mixed_q), static_cast<float*>(mixed_s), T, hc, H);
  return cx::finish(e);
}

extern "C" int coffin_hc_inject_f32(
    const void* h_f32, const void* prev_xn_f32, const void* inject_f32,
    void* x_out_f32, int T, int hc, int H, void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!h_f32 || !prev_xn_f32 || !inject_f32 || !x_out_f32 || T <= 0 || hc <= 0 || H <= 0) {
    return cx::fail(e, "hc_inject_f32 bad args");
  }
  hc_inject_f32_kernel<<<dim3(static_cast<unsigned>(T)), 256, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(h_f32), static_cast<const float*>(prev_xn_f32),
      static_cast<const float*>(inject_f32), static_cast<float*>(x_out_f32), T, hc, H);
  return cx::finish(e);
}

extern "C" int coffin_quant_f32_to_i8_per_row(
    const void* in_f32, void* out_i8, void* out_scale,
    long long rows, long long K, void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!in_f32 || !out_i8 || !out_scale || rows <= 0 || K <= 0) {
    return cx::fail(e, "quant_f32_to_i8_per_row bad args");
  }
  quant_f32_to_i8_per_row_kernel<<<dim3(static_cast<unsigned>(rows)), 256, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(in_f32), static_cast<int8_t*>(out_i8),
      static_cast<float*>(out_scale), rows, K);
  return cx::finish(e);
}

extern "C" int coffin_moe_router_topk_i8(
    const void* router_w_i8, const void* router_s_f32, const void* x_f32,
    void* logits_f32, void* sel_i32, void* wgt_f32,
    int T, int E, int H, int top_k, int norm_topk,
    void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!router_w_i8 || !router_s_f32 || !x_f32 || !logits_f32 || !sel_i32 || !wgt_f32 ||
      E <= 0 || E > 512 || (H & 3) != 0) {
    return cx::fail(e, "moe_router_topk_i8 bad args");
  }
  auto cs = reinterpret_cast<cudaStream_t>(stream);
  const int wpb = 4;  // 128 threads = 4 experts/block -> 64 blocks on 16 SMs
  const int e_blocks = (E + wpb - 1) / wpb;
  moe_router_logits_i8_nosmem_kernel<<<dim3(static_cast<unsigned>(e_blocks), static_cast<unsigned>(T)),
      128, 0, cs>>>(
      static_cast<const int8_t*>(router_w_i8), static_cast<const float*>(router_s_f32),
      static_cast<const float*>(x_f32), static_cast<float*>(logits_f32), T, E, H);
  if (E <= 256 && top_k <= 8) {
    moe_router_topk_softmax_256_fast_kernel<<<dim3(static_cast<unsigned>(T)), 256, 0, cs>>>(
        static_cast<const float*>(logits_f32), static_cast<int32_t*>(sel_i32),
        static_cast<float*>(wgt_f32), T, E, top_k, norm_topk);
  } else if (E <= 256) {
    moe_router_topk_softmax_256_kernel<<<dim3(static_cast<unsigned>(T)), 256, 0, cs>>>(
        static_cast<const float*>(logits_f32), static_cast<int32_t*>(sel_i32),
        static_cast<float*>(wgt_f32), T, E, top_k, norm_topk);
  } else {
    moe_router_topk_softmax_kernel<<<dim3(static_cast<unsigned>(T)), 256, 0, cs>>>(
        static_cast<const float*>(logits_f32), static_cast<int32_t*>(sel_i32),
        static_cast<float*>(wgt_f32), T, E, top_k, norm_topk);
  }
  return cx::finish(e);
}

extern "C" int coffin_gemv_i4_g128_h2_tpr64(
    const void* w4, const void* gs_f16, const void* x_f16,
    long long N, long long K, void* y_f32, void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!w4 || !gs_f16 || !x_f16 || !y_f32 || N <= 0 || K <= 0 || (K & 127) != 0) {
    return cx::fail(e, "gemv_i4_g128_h2_tpr64 bad args");
  }
  const int blocks = static_cast<int>((N + 3) / 4);
  gemv_i4_g128_h2_tpr64_kernel<256><<<dim3(static_cast<unsigned>(blocks)), 256, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint32_t*>(w4), static_cast<const __half*>(gs_f16),
      static_cast<const __half*>(x_f16), static_cast<float*>(y_f32),
      static_cast<int>(N), static_cast<int>(K));
  return cx::finish(e);
}

extern "C" int coffin_q4_router_top8_decode(
    const void* router_w, int weights_bf16, const void* x_f32, void* logits_f32,
    void* sel_i32, void* wgt_f32, int norm_topk, void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!router_w || !x_f32 || !logits_f32 || !sel_i32 || !wgt_f32)
    return cx::fail(e, "q4_router_top8_decode bad args");
  auto cs = reinterpret_cast<cudaStream_t>(stream);
  auto* logits = static_cast<float*>(logits_f32);
  const auto* x = static_cast<const float*>(x_f32);
  if (weights_bf16) {
    router_logits_decode_kernel<<<256, 128, 0, cs>>>(
        static_cast<const uint16_t*>(router_w), x, logits);
  } else {
    router_logits_decode_kernel<<<256, 128, 0, cs>>>(
        static_cast<const float*>(router_w), x, logits);
  }
  router_top8_decode_kernel<<<1, 32, 0, cs>>>(
      logits, static_cast<int32_t*>(sel_i32), static_cast<float*>(wgt_f32), norm_topk);
  return cx::finish(e);
}

extern "C" int coffin_moe_router_topk_f32(
    const void* router_w_f32, const void* x_f32, void* logits_f32,
    void* sel_i32, void* wgt_f32, int T, int E, int H, int top_k, int norm_topk,
    void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!x_f32 || !logits_f32 || !sel_i32 || !wgt_f32 || E <= 0 || E > 512) {
    return cx::fail(e, "moe_router_topk_f32 bad args");
  }
  auto cs = reinterpret_cast<cudaStream_t>(stream);
  // Pass router_w_f32 == nullptr when caller already computed logits_f32 via libcublas GEMM!
  if (router_w_f32 != nullptr) {
    const int wpb = 4;  // 128 threads = 4 experts/block -> 64 blocks on 16 SMs (4x SM!)
    const int e_blocks = (E + wpb - 1) / wpb;
    moe_router_logits_f32_kernel<<<dim3(static_cast<unsigned>(e_blocks), static_cast<unsigned>(T)),
        128, 0, cs>>>(
        static_cast<const float*>(router_w_f32), static_cast<const float*>(x_f32),
        static_cast<float*>(logits_f32), T, E, H);
  }
  if (E <= 256 && top_k <= 8) {
    moe_router_topk_softmax_256_fast_kernel<<<dim3(static_cast<unsigned>(T)), 256, 0, cs>>>(
        static_cast<const float*>(logits_f32), static_cast<int32_t*>(sel_i32),
        static_cast<float*>(wgt_f32), T, E, top_k, norm_topk);
  } else if (E <= 256) {
    moe_router_topk_softmax_256_kernel<<<dim3(static_cast<unsigned>(T)), 256, 0, cs>>>(
        static_cast<const float*>(logits_f32), static_cast<int32_t*>(sel_i32),
        static_cast<float*>(wgt_f32), T, E, top_k, norm_topk);
  } else {
    moe_router_topk_softmax_kernel<<<dim3(static_cast<unsigned>(T)), 256, 0, cs>>>(
        static_cast<const float*>(logits_f32), static_cast<int32_t*>(sel_i32),
        static_cast<float*>(wgt_f32), T, E, top_k, norm_topk);
  }
  return cx::finish(e);
}

extern "C" int coffin_moe_shared_gate_silu_f16(
    const void* gu_f32, void* inter_f16, int T, int S,
    void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  const int total = T * S;
  if (total <= 0) return 0;
  moe_shared_gate_silu_f16_kernel<<<dim3(static_cast<unsigned>((total + 255) / 256)), 256, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(gu_f32), static_cast<__half*>(inter_f16), T, S);
  return cx::finish(e);
}

extern "C" int coffin_moe_shared_gate_add_f32(
    const void* x_f32, const void* gate_w_f32, const void* shared_out_f32,
    void* routed_f32, int T, int H, void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (T <= 0 || H <= 0) return cx::fail(e, "moe_shared_gate_add_f32 bad dims");
  moe_shared_gate_add_f32_kernel<<<dim3(static_cast<unsigned>(T)), 256, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(x_f32), static_cast<const float*>(gate_w_f32),
      static_cast<const float*>(shared_out_f32), static_cast<float*>(routed_f32), T, H);
  return cx::finish(e);
}

extern "C" int coffin_moe_w4g128_gu_silu_decode(
    const void* gu_w4, const void* gu_gs, const void* x_f16,
    const void* sel_i32, void* inter_f16, int top_k, int I, int H,
    void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!gu_w4 || !gu_gs || !x_f16 || !sel_i32 || !inter_f16 || (H & 127) != 0) {
    return cx::fail(e, "moe_w4g128_gu_silu_decode bad args");
  }
  if ((H & 511) == 0) {
    const int blocks = (I + 3) / 4;  // 256 threads / 64 TPR = 4 rows/block -> 1024 blocks!
    moe_w4g128_gu_silu_decode_tpr64_kernel<256><<<dim3(static_cast<unsigned>(blocks),
        static_cast<unsigned>(top_k)), 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint32_t*>(gu_w4), static_cast<const __half*>(gu_gs),
        static_cast<const __half*>(x_f16), static_cast<const int32_t*>(sel_i32),
        static_cast<__half*>(inter_f16), top_k, I, H);
    return cx::finish(e);
  }
  const int blocks = (I + 7) / 8;  // 256 threads / 32 TPR = 8 rows/block
  moe_w4g128_gu_silu_decode_kernel<256, 32><<<dim3(static_cast<unsigned>(blocks),
      static_cast<unsigned>(top_k)), 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint32_t*>(gu_w4), static_cast<const __half*>(gu_gs),
      static_cast<const __half*>(x_f16), static_cast<const int32_t*>(sel_i32),
      static_cast<__half*>(inter_f16), top_k, I, H);
  return cx::finish(e);
}

extern "C" int coffin_moe_w4g128_down_decode(
    const void* dn_w4, const void* dn_gs, const void* inter_f16,
    const void* sel_i32, const void* wgt_f32, void* part_f32, void* out_f32,
    int top_k, int H, int I, int mode, void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!dn_w4 || !dn_gs || !inter_f16 || !sel_i32 || !wgt_f32 || !out_f32 || (I & 127) != 0) {
    return cx::fail(e, "moe_w4g128_down_decode bad args");
  }
  auto cs = reinterpret_cast<cudaStream_t>(stream);
  if (mode == 1 && part_f32 != nullptr) {
    const int blocks = (H + 7) / 8;
    moe_w4g128_down_decode_part_kernel<256, 32><<<dim3(static_cast<unsigned>(blocks),
        static_cast<unsigned>(top_k)), 256, 0, cs>>>(
        static_cast<const uint32_t*>(dn_w4), static_cast<const __half*>(dn_gs),
        static_cast<const __half*>(inter_f16), static_cast<const int32_t*>(sel_i32),
        static_cast<const float*>(wgt_f32), static_cast<float*>(part_f32), top_k, H, I);
    moe_reduce_part_f32_kernel<<<dim3(static_cast<unsigned>((H + 255) / 256)), 256, 0, cs>>>(
        static_cast<const float*>(part_f32), static_cast<float*>(out_f32), top_k, H);
  } else if (mode == 2) {
    const int blocks = (H + 7) / 8;
    moe_w4g128_down_decode_loop_kernel<256, 32><<<dim3(static_cast<unsigned>(blocks)), 256, 0, cs>>>(
        static_cast<const uint32_t*>(dn_w4), static_cast<const __half*>(dn_gs),
        static_cast<const __half*>(inter_f16), static_cast<const int32_t*>(sel_i32),
        static_cast<const float*>(wgt_f32), static_cast<float*>(out_f32), top_k, H, I);
  } else {
    const int blocks = (H + 3) / 4;  // 256 threads / 64 TPR = 4 rows/block -> 512 blocks!
    moe_w4g128_down_decode_loop_tpr64_kernel<256><<<dim3(static_cast<unsigned>(blocks)), 256, 0, cs>>>(
        static_cast<const uint32_t*>(dn_w4), static_cast<const __half*>(dn_gs),
        static_cast<const __half*>(inter_f16), static_cast<const int32_t*>(sel_i32),
        static_cast<const float*>(wgt_f32), static_cast<float*>(out_f32), top_k, H, I);
  }
  return cx::finish(e);
}

extern "C" int coffin_moe_w4g128_gu_silu_fused_decode(
    const void* gu_w4, const void* gu_gs, const void* sh_gu_w4, const void* sh_gu_gs,
    const void* x_f16, const void* sel_i32, void* inter_f16, void* sh_inter_f16,
    int top_k, int I, int H, void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!gu_w4 || !gu_gs || !sh_gu_w4 || !sh_gu_gs || !x_f16 || !sel_i32 || !inter_f16 || !sh_inter_f16) {
    return cx::fail(e, "moe_w4g128_gu_silu_fused_decode bad args");
  }
  const int blocks = (I + 3) / 4;
  moe_w4g128_gu_silu_fused_decode_kernel<256><<<dim3(static_cast<unsigned>(blocks),
      static_cast<unsigned>(top_k + 1)), 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint32_t*>(gu_w4), static_cast<const __half*>(gu_gs),
      static_cast<const uint32_t*>(sh_gu_w4), static_cast<const __half*>(sh_gu_gs),
      static_cast<const __half*>(x_f16), static_cast<const int32_t*>(sel_i32),
      static_cast<__half*>(inter_f16), static_cast<__half*>(sh_inter_f16), top_k, I, H);
  return cx::finish(e);
}

extern "C" int coffin_moe_w4g128_down_fused_decode(
    const void* dn_w4, const void* dn_gs, const void* sh_dn_w4, const void* sh_dn_gs,
    const void* inter_f16, const void* sh_inter_f16, const void* sel_i32,
    const void* wgt_f32, const void* x_f32, const void* sh_gate_w_f32,
    void* out_f32, int top_k, int H, int I, void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!dn_w4 || !dn_gs || !sh_dn_w4 || !sh_dn_gs || !inter_f16 || !sh_inter_f16 ||
      !sel_i32 || !wgt_f32 || !x_f32 || !sh_gate_w_f32 || !out_f32) {
    return cx::fail(e, "moe_w4g128_down_fused_decode bad args");
  }
  if (I == 128) {
    const int blocks16 = (H + 15) / 16;
    moe_w4g128_down_fused_decode_tpr16_kernel<256><<<dim3(static_cast<unsigned>(blocks16)), 256, 0,
        reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint32_t*>(dn_w4), static_cast<const __half*>(dn_gs),
        static_cast<const uint32_t*>(sh_dn_w4), static_cast<const __half*>(sh_dn_gs),
        static_cast<const __half*>(inter_f16), static_cast<const __half*>(sh_inter_f16),
        static_cast<const int32_t*>(sel_i32), static_cast<const float*>(wgt_f32),
        static_cast<const float*>(x_f32), static_cast<const float*>(sh_gate_w_f32),
        static_cast<float*>(out_f32), top_k, H);
    return cx::finish(e);
  }
  const int blocks = (H + 7) / 8;
  moe_w4g128_down_fused_decode_tpr32_kernel<256><<<dim3(static_cast<unsigned>(blocks)), 256, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint32_t*>(dn_w4), static_cast<const __half*>(dn_gs),
      static_cast<const uint32_t*>(sh_dn_w4), static_cast<const __half*>(sh_dn_gs),
      static_cast<const __half*>(inter_f16), static_cast<const __half*>(sh_inter_f16),
      static_cast<const int32_t*>(sel_i32), static_cast<const float*>(wgt_f32),
      static_cast<const float*>(x_f32), static_cast<const float*>(sh_gate_w_f32),
      static_cast<float*>(out_f32), top_k, H, I);
  return cx::finish(e);
}

extern "C" int coffin_q4_moe_small_tiles(const void* w4, const void* gs, const void* x, void* out,
                              const int32_t* tiles, int tile_count, int down, int I, int H,
                              void* stream, char* err, int errlen) {
  cx::Err er{err, errlen};
  if (tile_count == 0) return 0;
  if (!w4 || !gs || !x || !out || !tiles || tile_count < 0 || I <= 0 || H <= 0 ||
      (I & 127) || (H & 127)) return cx::fail(er, "q4_moe_small_tiles bad args");
  const auto cs = reinterpret_cast<cudaStream_t>(stream);
  const auto* weights = static_cast<const uint32_t*>(w4);
  const auto* scales = static_cast<const __half*>(gs);
  const auto* input = static_cast<const __half*>(x);
  for (int i = 0; i < tile_count; i += 1024) {
    const int n = tile_count - i < 1024 ? tile_count - i : 1024;
    if (down) {
      moe_w4g128_down_one_range_kernel<true><<<dim3(H / 8, n), 256, 0, cs>>>(
          weights, scales, input, static_cast<float*>(out), 0, 0, H, I, tiles + i * 3);
    } else {
      moe_w4g128_gu_silu_one_range_kernel<true><<<dim3(I / 8, n), 256, 0, cs>>>(
          weights, scales, input, static_cast<__half*>(out), 0, 0, I, H, tiles + i * 3);
    }
  }
  return cx::finish(er);
}

extern "C" int coffin_moe_w4g128_gu_silu_one_range(
    const void* gu_w4, const void* gu_gs, const void* x_sorted_f16, void* inter_sorted_f16,
    int e, int p0, int cnt, int I, int H, void* stream, char* err, int errlen) {
  cx::Err er{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (cnt <= 0) return 0;
  const int k8 = H >> 3, ng = H >> 7;
  const int blocks = (I + 7) / 8;
  const int mblk = (cnt + 3) / 4;
  moe_w4g128_gu_silu_one_range_kernel<false><<<dim3(static_cast<unsigned>(blocks), static_cast<unsigned>(mblk)),
      256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint32_t*>(gu_w4) + static_cast<size_t>(e) * (2 * I) * k8,
      static_cast<const __half*>(gu_gs) + static_cast<size_t>(e) * (2 * I) * ng,
      static_cast<const __half*>(x_sorted_f16), static_cast<__half*>(inter_sorted_f16),
      p0, cnt, I, H, nullptr);
  return cx::finish(er);
}

extern "C" int coffin_moe_w4g128_down_one_range(
    const void* dn_w4, const void* dn_gs, const void* inter_sorted_f16, void* out_sorted_f32,
    int e, int p0, int cnt, int H, int I, void* stream, char* err, int errlen) {
  cx::Err er{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (cnt <= 0) return 0;
  const int k8 = I >> 3, ng = I >> 7;
  const int blocks = (H + 7) / 8;
  const int mblk = (cnt + 3) / 4;
  moe_w4g128_down_one_range_kernel<false><<<dim3(static_cast<unsigned>(blocks), static_cast<unsigned>(mblk)),
      256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint32_t*>(dn_w4) + static_cast<size_t>(e) * H * k8,
      static_cast<const __half*>(dn_gs) + static_cast<size_t>(e) * H * ng,
      static_cast<const __half*>(inter_sorted_f16), static_cast<float*>(out_sorted_f32),
      p0, cnt, H, I, nullptr);
  return cx::finish(er);
}

extern "C" int coffin_hc_write_sigmoid_inplace(void* inject_f32, int n, float inv_hc,
                                               void* stream, char* err, int errlen) {
  cx::Err er{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (n <= 0) return 0;
  hc_write_sigmoid_inplace_kernel<<<dim3(static_cast<unsigned>((n + 255) / 256)), 256, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<float*>(inject_f32), n, inv_hc);
  return cx::finish(er);
}

extern "C" int coffin_moe_shared_gate_silu_f16_from_f16(
    const void* gu_f16, void* inter_f16, int T, int S,
    void* stream, char* err, int errlen) {
  cx::Err er{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  const int total = T * S;
  if (total <= 0) return 0;
  moe_shared_gate_silu_f16_from_f16_kernel<<<dim3(static_cast<unsigned>((total + 255) / 256)), 256, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const __half*>(gu_f16), static_cast<__half*>(inter_f16), T, S);
  return cx::finish(er);
}

extern "C" int coffin_moe_w4g128_gu_silu_fused_decode_tpr32(
    const void* gu_w4, const void* gu_gs, const void* sh_gu_w4, const void* sh_gu_gs,
    const void* x_f16, const void* sel_i32, void* inter_f16, void* sh_inter_f16,
    int top_k, int I, int H, void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  const int blocks = (I + 7) / 8;
  moe_w4g128_gu_silu_fused_decode_tpr32_kernel<256><<<dim3(static_cast<unsigned>(blocks),
      static_cast<unsigned>(top_k + 1)), 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint32_t*>(gu_w4), static_cast<const __half*>(gu_gs),
      static_cast<const uint32_t*>(sh_gu_w4), static_cast<const __half*>(sh_gu_gs),
      static_cast<const __half*>(x_f16), static_cast<const int32_t*>(sel_i32),
      static_cast<__half*>(inter_f16), static_cast<__half*>(sh_inter_f16), top_k, I, H);
  return cx::finish(e);
}

extern "C" int coffin_hc_write_gate_f32_tiled(
    const void* write_w_f32, const void* xn_f32, void* inject_f32,
    int T, int hc, int hcH, void* stream, char* err, int errlen) {
  cx::Err er{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!write_w_f32 || !xn_f32 || !inject_f32 || T <= 0 || hc <= 0 || hcH <= 0) {
    return cx::fail(er, "hc_write_gate_f32_tiled bad args");
  }
  const int bx = (T + 15) / 16;
  hc_write_gate_f32_tiled_kernel<<<dim3(static_cast<unsigned>(bx), static_cast<unsigned>(hc)),
      256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(write_w_f32), static_cast<const float*>(xn_f32),
      static_cast<float*>(inject_f32), T, hc, hcH);
  return cx::finish(er);
}

extern "C" int coffin_dequant_w4g128_batch_to_f16(
    const void* w4_base, const void* gs_base, const int32_t* exp_ids, int B,
    void* out_f16, int rows, int K, void* stream, char* err, int errlen) {
  cx::Err er{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (B <= 0) return 0;
  if (rows <= 0 || K <= 0 || (K & 127)) return cx::fail(er, "bad W4G128 batch shape");
  const size_t bx = (static_cast<size_t>(rows) * (K >> 3) + 255) / 256;
  dequant_w4g128_batch_to_f16_kernel<<<dim3(static_cast<unsigned>(bx), static_cast<unsigned>(B)),
      256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint32_t*>(w4_base), static_cast<const __half*>(gs_base),
      exp_ids, static_cast<__half*>(out_f16), rows, K);
  return cx::finish(er);
}

extern "C" int coffin_q4_moe_counts(const void* sel, void* counts, int n, int E,
                         void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  auto cs = reinterpret_cast<cudaStream_t>(stream);
  if (cudaMemsetAsync(counts, 0, static_cast<size_t>(E) * sizeof(int32_t), cs) != cudaSuccess)
    return cx::fail(e, "failed to zero expert counts");
  moe_count_kernel<<<(n + 255) / 256, 256, 0, cs>>>(
      static_cast<const int32_t*>(sel), static_cast<int32_t*>(counts), n);
  return cx::finish(e);
}

extern "C" int coffin_q4_moe_gather(const void* sel, const void* x_f16, void* cursor,
                         void* pos, void* sorted, int T, int top_k, int H,
                         void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  auto cs = reinterpret_cast<cudaStream_t>(stream);
  const int n = T * top_k;
  moe_scatter_assign_kernel<<<(n + 255) / 256, 256, 0, cs>>>(
      static_cast<const int32_t*>(sel), nullptr, static_cast<int32_t*>(cursor),
      static_cast<int32_t*>(pos), nullptr, T, top_k);
  moe_gather_x_f16_kernel<<<n, 256, 0, cs>>>(
      static_cast<const int32_t*>(pos), static_cast<const __half*>(x_f16), nullptr,
      static_cast<__half*>(sorted), T, top_k, H);
  return cx::finish(e);
}

extern "C" int coffin_moe_build_groups(
    const void* sel_i32, const void* wgt_f32, const void* x_f16, const void* x_f32,
    void* counts_i32, void* offsets_i32, void* cursor_i32,
    void* pos_of_i32, void* x_sorted_f16, void* wgt_sorted_f32,
    int T, int E, int top_k, int H, void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  auto cs = reinterpret_cast<cudaStream_t>(stream);
  const int N = T * top_k;
  cudaMemsetAsync(counts_i32, 0, static_cast<size_t>(E) * sizeof(int32_t), cs);
  moe_count_kernel<<<dim3(static_cast<unsigned>((N + 255) / 256)), 256, 0, cs>>>(
      static_cast<const int32_t*>(sel_i32), static_cast<int32_t*>(counts_i32), N);
  moe_prefix_sum_kernel<<<1, 1, 0, cs>>>(
      static_cast<const int32_t*>(counts_i32), static_cast<int32_t*>(offsets_i32),
      static_cast<int32_t*>(cursor_i32), E);
  moe_scatter_assign_kernel<<<dim3(static_cast<unsigned>((N + 255) / 256)), 256, 0, cs>>>(
      static_cast<const int32_t*>(sel_i32), static_cast<const float*>(wgt_f32),
      static_cast<int32_t*>(cursor_i32), static_cast<int32_t*>(pos_of_i32),
      static_cast<float*>(wgt_sorted_f32), T, top_k);
  moe_gather_x_f16_kernel<<<dim3(static_cast<unsigned>(N)), 256, 0, cs>>>(
      static_cast<const int32_t*>(pos_of_i32), static_cast<const __half*>(x_f16),
      static_cast<const float*>(x_f32), static_cast<__half*>(x_sorted_f16), T, top_k, H);
  return cx::finish(e);
}

extern "C" int coffin_moe_w4g128_gu_silu_prefill(
    const void* gu_w4, const void* gu_gs, const void* x_sorted_f16,
    const void* offsets_i32, void* inter_sorted_f16,
    int E, int I, int H, void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  const int blocks = (I + 7) / 8;
  moe_w4g128_gu_silu_prefill_kernel<256, 32, 4><<<dim3(static_cast<unsigned>(blocks),
      static_cast<unsigned>(E)), 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint32_t*>(gu_w4), static_cast<const __half*>(gu_gs),
      static_cast<const __half*>(x_sorted_f16), static_cast<const int32_t*>(offsets_i32),
      static_cast<__half*>(inter_sorted_f16), E, I, H);
  return cx::finish(e);
}

extern "C" int coffin_moe_w4g128_down_prefill(
    const void* dn_w4, const void* dn_gs, const void* inter_sorted_f16,
    const void* offsets_i32, void* out_sorted_f32,
    int E, int H, int I, void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  const int blocks = (H + 7) / 8;
  moe_w4g128_down_prefill_kernel<256, 32, 4><<<dim3(static_cast<unsigned>(blocks),
      static_cast<unsigned>(E)), 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint32_t*>(dn_w4), static_cast<const __half*>(dn_gs),
      static_cast<const __half*>(inter_sorted_f16), static_cast<const int32_t*>(offsets_i32),
      static_cast<float*>(out_sorted_f32), E, H, I);
  return cx::finish(e);
}

extern "C" int coffin_moe_scatter_reduce_f32(
    const void* out_sorted_f32, const void* pos_of_i32, const void* wgt_f32,
    const void* x_f32, const void* shared_gate_w, const void* shared_out_f32,
    void* out_f32, int T, int top_k, int H, void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  moe_scatter_reduce_f32_kernel<<<dim3(static_cast<unsigned>(T)), 256, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(out_sorted_f32), static_cast<const int32_t*>(pos_of_i32),
      static_cast<const float*>(wgt_f32), static_cast<const float*>(x_f32),
      static_cast<const float*>(shared_gate_w), static_cast<const float*>(shared_out_f32),
      static_cast<float*>(out_f32), T, top_k, H);
  return cx::finish(e);
}

extern "C" int coffin_dequant_w4g128_to_f16(
    const void* w4, const void* gs_f16, void* out_f16,
    long long rows, long long K, void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (rows <= 0 || K <= 0 || (K & 127) != 0) return cx::fail(e, "dequant_w4g128_to_f16 bad dims");
  const int k8 = static_cast<int>(K >> 3);
  const int bx = (k8 + 255) / 256;
  dequant_w4g128_to_f16_kernel<<<dim3(static_cast<unsigned>(bx), static_cast<unsigned>(rows)), 256, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint32_t*>(w4), static_cast<const __half*>(gs_f16),
      static_cast<__half*>(out_f16), static_cast<int>(rows), static_cast<int>(K));
  return cx::finish(e);
}

extern "C" int coffin_dequant_w4g128_to_i8_per_row(
    const void* w4, const void* gs_f16, void* out_i8, void* out_scale,
    long long rows, long long K, void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (rows <= 0 || K <= 0 || (K & 127) != 0) {
    return cx::fail(e, "dequant_w4g128_to_i8_per_row bad dims");
  }
  dequant_w4g128_to_i8_per_row_kernel<<<dim3(static_cast<unsigned>(rows)), 128, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint32_t*>(w4), static_cast<const __half*>(gs_f16),
      static_cast<int8_t*>(out_i8), static_cast<float*>(out_scale), rows, K);
  return cx::finish(e);
}

extern "C" int coffin_attn_decode_gqa8_split(
    const void* q, const void* kc, const void* vc, const void* ks, const void* vs,
    const void* slots, void* part_acc, void* part_ml,
    int n, int nh, int nkv, int hd, int split, float scale,
    void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (hd != 256 || nh != nkv * 8) return cx::fail(e, "attn_decode_gqa8_split requires hd=256 rep=8");
  attn_decode_gqa8_split_kernel<<<dim3(static_cast<unsigned>(nh / 2), static_cast<unsigned>(split)),
      64, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(q), static_cast<const int8_t*>(kc),
      static_cast<const int8_t*>(vc), static_cast<const float*>(ks),
      static_cast<const float*>(vs), static_cast<const int64_t*>(slots),
      static_cast<float*>(part_acc), static_cast<float*>(part_ml),
      n, nh, nkv, hd, split, scale);
  return cx::finish(e);
}

extern "C" int coffin_attn_decode_short_gqa8_f16(
    const void* q, const void* gate, const void* kc, const void* vc,
    const void* ks, const void* vs, const void* slots, void* out_f16,
    int n, int nh, int nkv, int hd, float scale,
    void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  auto cs = reinterpret_cast<cudaStream_t>(stream);
  if (hd == 256 && nh == nkv * 8) {
    attn_decode_short_gqa_f16_kernel<8><<<dim3(static_cast<unsigned>(nkv)), 256, 0, cs>>>(
        static_cast<const float*>(q), static_cast<const float*>(gate),
        static_cast<const int8_t*>(kc), static_cast<const int8_t*>(vc),
        static_cast<const float*>(ks), static_cast<const float*>(vs),
        static_cast<const int64_t*>(slots), static_cast<__half*>(out_f16),
        n, nh, nkv, hd, scale);
    return cx::finish(e);
  }
  if (hd == 256 && nh == nkv * 4) {
    attn_decode_short_gqa_f16_kernel<4><<<dim3(static_cast<unsigned>(nkv)), 128, 0, cs>>>(
        static_cast<const float*>(q), static_cast<const float*>(gate),
        static_cast<const int8_t*>(kc), static_cast<const int8_t*>(vc),
        static_cast<const float*>(ks), static_cast<const float*>(vs),
        static_cast<const int64_t*>(slots), static_cast<__half*>(out_f16),
        n, nh, nkv, hd, scale);
    return cx::finish(e);
  }
  return cx::fail(e, "attn_decode_short_gqa8_f16 requires hd=256 and rep in {4,8}");
}

template <int NSRC>
__global__ void tp_add_f32_kernel(const float* __restrict__ s0,
                                  const float* __restrict__ s1,
                                  const float* __restrict__ s2,
                                  const float* __restrict__ s3,
                                  float* __restrict__ out, int n) {
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (i >= n) return;
  if constexpr (NSRC == 2) {
    out[i] = s0[i] + s1[i];
  } else {
    out[i] = (s0[i] + s1[i]) + (s2[i] + s3[i]);
  }
}

extern "C" int coffin_tp_add_f32(const void* s0, const void* s1, const void* s2, const void* s3,
                                 void* out, int n, int n_src,
                                 void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (n <= 0 || !s0 || !s1 || !out) return cx::fail(e, "tp_add_f32 bad args");
  const int blocks = (n + 255) / 256;
  auto cs = reinterpret_cast<cudaStream_t>(stream);
  if (n_src == 2) {
    tp_add_f32_kernel<2><<<blocks, 256, 0, cs>>>(
        static_cast<const float*>(s0), static_cast<const float*>(s1),
        nullptr, nullptr, static_cast<float*>(out), n);
    return cx::finish(e);
  }
  if (n_src == 4 && s2 && s3) {
    tp_add_f32_kernel<4><<<blocks, 256, 0, cs>>>(
        static_cast<const float*>(s0), static_cast<const float*>(s1),
        static_cast<const float*>(s2), static_cast<const float*>(s3),
        static_cast<float*>(out), n);
    return cx::finish(e);
  }
  return cx::fail(e, "tp_add_f32 requires n_src in {2,4}");
}

__global__ void tp_f32_to_bf16_kernel(const float* __restrict__ in,
                                      uint16_t* __restrict__ out, int n) {
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (i >= n) return;
  uint32_t u = __float_as_uint(in[i]);
  u += 0x7FFFu + ((u >> 16) & 1u);  // RNE rounding
  out[i] = static_cast<uint16_t>(u >> 16);
}

template <int NSRC>
__global__ void tp_add_bf16_to_f32_kernel(const uint16_t* __restrict__ s0,
                                          const uint16_t* __restrict__ s1,
                                          const uint16_t* __restrict__ s2,
                                          const uint16_t* __restrict__ s3,
                                          float* __restrict__ out, int n) {
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (i >= n) return;
  float v = q4_bf16_to_f32(s0[i]) + q4_bf16_to_f32(s1[i]);
  if constexpr (NSRC == 4) {
    v += q4_bf16_to_f32(s2[i]) + q4_bf16_to_f32(s3[i]);
  }
  out[i] = v;
}

extern "C" int coffin_tp_f32_to_bf16(const void* in_f32, void* out_bf16, int n,
                                     void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (n <= 0 || !in_f32 || !out_bf16) return cx::fail(e, "tp_f32_to_bf16 bad args");
  tp_f32_to_bf16_kernel<<<(n + 255) / 256, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(in_f32), static_cast<uint16_t*>(out_bf16), n);
  return cx::finish(e);
}

extern "C" int coffin_tp_add_bf16_to_f32(const void* s0, const void* s1, const void* s2, const void* s3,
                                         void* out_f32, int n, int n_src,
                                         void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (n <= 0 || !s0 || !s1 || !out_f32) return cx::fail(e, "tp_add_bf16_to_f32 bad args");
  const int blocks = (n + 255) / 256;
  auto cs = reinterpret_cast<cudaStream_t>(stream);
  if (n_src == 2) {
    tp_add_bf16_to_f32_kernel<2><<<blocks, 256, 0, cs>>>(
        static_cast<const uint16_t*>(s0), static_cast<const uint16_t*>(s1),
        nullptr, nullptr, static_cast<float*>(out_f32), n);
    return cx::finish(e);
  }
  if (n_src == 4 && s2 && s3) {
    tp_add_bf16_to_f32_kernel<4><<<blocks, 256, 0, cs>>>(
        static_cast<const uint16_t*>(s0), static_cast<const uint16_t*>(s1),
        static_cast<const uint16_t*>(s2), static_cast<const uint16_t*>(s3),
        static_cast<float*>(out_f32), n);
    return cx::finish(e);
  }
  return cx::fail(e, "tp_add_bf16_to_f32 requires n_src in {2,4}");
}

__global__ void tp_add_bf16_inplace_kernel(uint16_t* __restrict__ dst,
                                           const uint16_t* __restrict__ src, int n) {
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (i >= n) return;
  const float sum = q4_bf16_to_f32(dst[i]) + q4_bf16_to_f32(src[i]);
  uint32_t u = __float_as_uint(sum);
  u += 0x7FFFu + ((u >> 16) & 1u);
  dst[i] = static_cast<uint16_t>(u >> 16);
}

__global__ void tp_bf16_to_f32_kernel(const uint16_t* __restrict__ in,
                                      float* __restrict__ out, int n) {
  const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
  if (i >= n) return;
  out[i] = q4_bf16_to_f32(in[i]);
}

extern "C" int coffin_tp_add_bf16_inplace(void* dst_bf16, const void* src_bf16, int n,
                                          void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (n <= 0 || !dst_bf16 || !src_bf16) return cx::fail(e, "tp_add_bf16_inplace bad args");
  tp_add_bf16_inplace_kernel<<<(n + 255) / 256, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<uint16_t*>(dst_bf16), static_cast<const uint16_t*>(src_bf16), n);
  return cx::finish(e);
}

extern "C" int coffin_tp_bf16_to_f32(const void* in_bf16, void* out_f32, int n,
                                     void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (n <= 0 || !in_bf16 || !out_f32) return cx::fail(e, "tp_bf16_to_f32 bad args");
  tp_bf16_to_f32_kernel<<<(n + 255) / 256, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(in_bf16), static_cast<float*>(out_f32), n);
  return cx::finish(e);
}

extern "C" int coffin_ple_gate_conv_add(
    const void* key_f32, const void* val_f32,
    const void* norm_key_f32, const void* norm_query_f32,
    const void* norm_conv_f32, const void* conv_w_f32,
    const void* conv_state_in, void* conv_state_out,
    void* gated_tmp, void* gnorm_tmp,
    void* x_f32, int T, int hc, int H, int conv_kernel, int conv_dilation, float eps,
    void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if ((conv_kernel - 1) * conv_dilation > 16) {
    return cx::fail(e, "ple_gate_conv_add state_len > 16");
  }
  if (!gated_tmp || !gnorm_tmp) {
    return cx::fail(e, "ple_gate_conv_add needs caller scratch buffers");
  }
  auto cs = reinterpret_cast<cudaStream_t>(stream);
  const int C = hc * H;
  ple_gate_norm_kernel<<<dim3(static_cast<unsigned>(hc), static_cast<unsigned>(T)), 256, 0, cs>>>(
      static_cast<const float*>(key_f32), static_cast<const float*>(val_f32),
      static_cast<const float*>(x_f32), static_cast<const float*>(norm_key_f32),
      static_cast<const float*>(norm_query_f32), static_cast<const float*>(norm_conv_f32),
      static_cast<float*>(gated_tmp), static_cast<float*>(gnorm_tmp), T, hc, H, eps);
  ple_dilated_conv_add_kernel<<<dim3(static_cast<unsigned>((C + 255) / 256)), 256, 0, cs>>>(
      static_cast<const float*>(gated_tmp), static_cast<const float*>(gnorm_tmp),
      static_cast<const float*>(conv_w_f32), static_cast<const float*>(conv_state_in),
      static_cast<float*>(conv_state_out), static_cast<float*>(x_f32),
      T, C, conv_kernel, conv_dilation);
  return cx::finish(e);
}

extern "C" int coffin_hc_inj_read_16sm_decode(
    int do_inject, int do_rms, int do_router, int has_write,
    const void* h_f32, float* x_f32, const float* inj_in_f32,
    const float* gain_f32, float* xn_f32, void* xn_f16,
    const void* down_w4, const void* down_gs, const float* write_f32,
    void* low_f16, float* inj_out_f32,
    const void* up_w4, const void* up_gs,
    void* mix_f16, float* mix_f32,
    const void* router_w_i8, const float* router_s_f32,
    float* logits_f32, int32_t* sel_i32, float* wgt_f32,
    uint32_t* bar_ctrs, uint32_t bar_target,
    int hc, int H, int R, int E, int top_k, int norm_topk, float eps,
    void* stream, char* err, int errlen) {
  cx::Err er{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (hc != 4 || H != 2048 || R != 256 || (do_router && (E != 256 || top_k > 8))) {
    return cx::fail(er, "hc_inj_read_16sm_decode requires hc=4 H=2048 R=256 E=256 top_k<=8");
  }
  hc_inj_read_16sm_decode_kernel<<<16, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      do_inject, do_rms, do_router, has_write,
      static_cast<const float*>(h_f32), x_f32, inj_in_f32,
      gain_f32, xn_f32, static_cast<__half*>(xn_f16),
      static_cast<const uint32_t*>(down_w4), static_cast<const __half*>(down_gs), write_f32,
      static_cast<__half*>(low_f16), inj_out_f32,
      static_cast<const uint32_t*>(up_w4), static_cast<const __half*>(up_gs),
      static_cast<__half*>(mix_f16), mix_f32,
      static_cast<const int8_t*>(router_w_i8), router_s_f32,
      logits_f32, sel_i32, wgt_f32, bar_ctrs, bar_target,
      hc, H, R, E, top_k, norm_topk, eps);
  return cx::finish(er);
}

extern "C" int coffin_hc_inj_read_64blk_decode(
    int do_inject, int do_rms, int do_router, int has_write,
    const void* h_f32, float* x_f32, const float* inj_in_f32,
    const float* gain_f32, float* xn_f32, void* xn_f16,
    const void* down_w4, const void* down_gs, const float* write_f32,
    void* low_f16, float* inj_out_f32,
    const void* up_w4, const void* up_gs,
    void* mix_f16, float* mix_f32,
    const void* router_w_i8, const float* router_s_f32,
    float* logits_f32, int32_t* sel_i32, float* wgt_f32,
    uint32_t* bar_ctrs, uint32_t bar_target,
    int hc, int H, int R, int E, int top_k, int norm_topk, float eps,
    void* stream, char* err, int errlen) {
  cx::Err er{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (hc != 4 || H != 2048 || R != 256 || (do_router && (E != 256 || top_k > 8))) {
    return cx::fail(er, "hc_inj_read_64blk_decode requires hc=4 H=2048 R=256 E=256 top_k<=8");
  }
  hc_inj_read_64blk_decode_kernel<<<64, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      do_inject, do_rms, do_router, has_write,
      static_cast<const float*>(h_f32), x_f32, inj_in_f32,
      gain_f32, xn_f32, static_cast<__half*>(xn_f16),
      static_cast<const uint32_t*>(down_w4), static_cast<const __half*>(down_gs), write_f32,
      static_cast<__half*>(low_f16), inj_out_f32,
      static_cast<const uint32_t*>(up_w4), static_cast<const __half*>(up_gs),
      static_cast<__half*>(mix_f16), mix_f32,
      static_cast<const int8_t*>(router_w_i8), router_s_f32,
      logits_f32, sel_i32, wgt_f32, bar_ctrs, bar_target,
      hc, H, R, E, top_k, norm_topk, eps);
  return cx::finish(er);
}

extern "C" int coffin_moe_router_i8_fused_64blk(
    const void* router_w_i8, const float* router_s_f32, const float* x_f32,
    float* logits_f32, int32_t* sel_i32, float* wgt_f32,
    uint32_t* bar_ctr, uint32_t bar_target,
    int E, int H, int top_k, int norm_topk,
    void* stream, char* err, int errlen) {
  cx::Err er{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!router_w_i8 || !router_s_f32 || !x_f32 || !logits_f32 || !sel_i32 || !wgt_f32 ||
      E > 256 || top_k > 8) {
    return cx::fail(er, "moe_router_i8_fused_64blk bad args");
  }
  moe_router_i8_fused_64blk_kernel<<<64, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const int8_t*>(router_w_i8), router_s_f32, x_f32,
      logits_f32, sel_i32, wgt_f32, bar_ctr, bar_target, E, H, top_k, norm_topk);
  return cx::finish(er);
}

extern "C" int coffin_dequant_w4g128_batch_to_i8_kn(
    const void* w4_base, const void* gs_base, const int32_t* exp_ids, int B,
    void* out_w_kn, void* out_scale, int N, int K,
    void* stream, char* err, int errlen) {
  cx::Err er{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (B <= 0 || N <= 0 || K <= 0 || (K & 127) != 0) {
    return cx::fail(er, "dequant_w4g128_batch_to_i8_kn bad args");
  }
  auto cs = reinterpret_cast<cudaStream_t>(stream);
  if ((N & 31) == 0 && (K & 31) == 0) {
    dequant_w4g128_batch_scale_kernel<<<dim3(static_cast<unsigned>(N), static_cast<unsigned>(B)),
        32, 0, cs>>>(static_cast<const __half*>(gs_base), exp_ids,
                     static_cast<float*>(out_scale), N, K);
    dequant_w4g128_batch_to_i8_kn_tiled_kernel<<<
        dim3(static_cast<unsigned>(N >> 5), static_cast<unsigned>(K >> 5), static_cast<unsigned>(B)),
        128, 0, cs>>>(static_cast<const uint32_t*>(w4_base), static_cast<const __half*>(gs_base),
                      exp_ids, static_cast<const float*>(out_scale),
                      static_cast<int8_t*>(out_w_kn), N, K);
    return cx::finish(er);
  }
  dequant_w4g128_batch_to_i8_kn_kernel<<<dim3(static_cast<unsigned>(N), static_cast<unsigned>(B)),
      128, 0, cs>>>(
      static_cast<const uint32_t*>(w4_base), static_cast<const __half*>(gs_base),
      exp_ids, static_cast<int8_t*>(out_w_kn), static_cast<float*>(out_scale), N, K);
  return cx::finish(er);
}

extern "C" int coffin_w8a8_gu_silu_quant_i8_range_ldc(
    const void* c_i32, const float* x_s, const float* w_s,
    int8_t* out_q, float* out_s, int p0, int cnt, int I, int ldc,
    void* stream, char* err, int errlen) {
  cx::Err er{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (cnt <= 0 || I <= 0) return 0;
  const size_t smem = static_cast<size_t>(I) * sizeof(float);
  w8a8_gu_silu_quant_i8_ldc_kernel<<<dim3(static_cast<unsigned>(cnt)), 256, smem,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const int32_t*>(c_i32), x_s, w_s, out_q, out_s, p0, cnt, I, ldc);
  return cx::finish(er);
}

extern "C" int coffin_conv_delta_rms_gated_sig_f16_decode(
    const void* conv_w, const void* qkv, const void* b, const void* a,
    const void* neg_expA, const void* dt_bias,
    const void* conv_state_in, void* conv_state_out,
    void* rec_state, const void* norm_w, const void* z,
    void* out_f16, float qscale, int rep, int nv, int dk, int dv,
    int kdim, float eps, void* stream, char* err, int errlen) {
  cx::Err er{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (dk != 128 || dv != 128 || nv <= 0 || rep <= 0) {
    return cx::fail(er, "conv_delta_rms_gated_sig_f16_decode requires dk=dv=128");
  }
  conv_delta_rms_gated_sig_decode_kernel<false><<<dim3(static_cast<unsigned>(nv)), 512, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(conv_w), static_cast<const float*>(qkv),
      static_cast<const float*>(b), static_cast<const float*>(a),
      static_cast<const float*>(neg_expA), static_cast<const float*>(dt_bias),
      static_cast<const float*>(conv_state_in), static_cast<float*>(conv_state_out),
      static_cast<float*>(rec_state), static_cast<const float*>(norm_w),
      static_cast<const float*>(z), static_cast<__half*>(out_f16),
      qscale, rep, nv, kdim, eps);
  return cx::finish(er);
}

extern "C" int coffin_conv_delta_rms_gated_sig_bf16_decode(
    const void* conv_w, const void* qkv, const void* b, const void* a,
    const void* neg_expA, const void* dt_bias,
    const void* conv_state_in, void* conv_state_out,
    void* rec_state, const void* norm_w, const void* z,
    void* out_bf16, float qscale, int rep, int nv, int dk, int dv,
    int kdim, float eps, void* stream, char* err, int errlen) {
  cx::Err er{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!conv_w || !qkv || !b || !a || !neg_expA || !dt_bias || !conv_state_in ||
      !conv_state_out || conv_state_in == conv_state_out || !rec_state || !norm_w || !z || !out_bf16)
    return cx::fail(er, "conv_delta_rms_gated_sig_bf16_decode invalid buffers");
  if (dk != 128 || dv != 128 || nv <= 0 || rep <= 0) {
    return cx::fail(er, "conv_delta_rms_gated_sig_bf16_decode requires dk=dv=128");
  }
  conv_delta_rms_gated_sig_decode_kernel<true><<<dim3(static_cast<unsigned>(nv)), 512, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(conv_w), static_cast<const float*>(qkv),
      static_cast<const float*>(b), static_cast<const float*>(a),
      static_cast<const float*>(neg_expA), static_cast<const float*>(dt_bias),
      static_cast<const float*>(conv_state_in), static_cast<float*>(conv_state_out),
      static_cast<float*>(rec_state), static_cast<const float*>(norm_w),
      static_cast<const float*>(z), out_bf16,
      qscale, rep, nv, kdim, eps);
  return cx::finish(er);
}

// ---------------------------------------------------------------------------
// INT8 Hyper-Connection Decode Kernels (zero precision loss vs W4_DENSE=0!)
// ---------------------------------------------------------------------------
// Step 1:
//   blocks 0..R-1:             low_f32[b] = silu(dot_i8(down[b], xn_f32) * down_s[b] / hc)
//   blocks R..R+hc-1:           inject[c] = 2 * sigmoid(dot_f32(write[c], xn_f32) / hc)
// Coalesced 4B int8 loads on down[b] + 4x unrolled coalesced float loads on write[c].
__global__ void hc_down_write_i8_decode_kernel(
    const int8_t* __restrict__ down_i8,
    const float* __restrict__ down_s,
    const float* __restrict__ write_f32,
    const float* __restrict__ xn_f32,
    float* __restrict__ low_f32,
    float* __restrict__ inject_f32,
    int R, int hc, int hcH) {
  const int b = static_cast<int>(blockIdx.x);
  const int tid = static_cast<int>(threadIdx.x);
  __shared__ float red[32];
  const float inv_hc = 1.0f / static_cast<float>(hc);

  if (b < R) {
    const int k4 = hcH >> 2;
    const uint32_t* wr = reinterpret_cast<const uint32_t*>(down_i8 + static_cast<size_t>(b) * hcH);
    const float4* x4 = reinterpret_cast<const float4*>(xn_f32);
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    for (int k = tid; k < k4; k += static_cast<int>(blockDim.x)) {
      const uint32_t pk = wr[k];
      const float4 xv = x4[k];
      const float w0 = static_cast<float>(static_cast<int8_t>(pk & 0xFFu));
      const float w1 = static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu));
      const float w2 = static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu));
      const float w3 = static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu));
      acc0 = fmaf(w0, xv.x, acc0);
      acc1 = fmaf(w1, xv.y, acc1);
      acc2 = fmaf(w2, xv.z, acc2);
      acc3 = fmaf(w3, xv.w, acc3);
    }
    const float tot = q4_block_sum((acc0 + acc1) + (acc2 + acc3), red);
    if (tid == 0) {
      low_f32[b] = q4_silu(tot * down_s[b] * inv_hc);
    }
  }
  const int wc = b - R;
  if (wc >= 0 && write_f32 && inject_f32) {
    const float* wr = write_f32 + static_cast<size_t>(wc) * hcH;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    int k = tid;
    const int s1 = static_cast<int>(blockDim.x);
    for (; k + 3 * s1 < hcH; k += 4 * s1) {
      acc0 = fmaf(wr[k], xn_f32[k], acc0);
      acc1 = fmaf(wr[k + s1], xn_f32[k + s1], acc1);
      acc2 = fmaf(wr[k + 2 * s1], xn_f32[k + 2 * s1], acc2);
      acc3 = fmaf(wr[k + 3 * s1], xn_f32[k + 3 * s1], acc3);
    }
    for (; k < hcH; k += s1) {
      acc0 = fmaf(wr[k], xn_f32[k], acc0);
    }
    const float tot = q4_block_sum((acc0 + acc1) + (acc2 + acc3), red);
    if (tid == 0) {
      inject_f32[wc] = 2.0f * q4_sig(tot * inv_hc);
    }
  }
}

// Step 2 (ZERO smem, ZERO barriers, 100% register activation reuse across hc=4!):
//   For R=256 (k4=64), 32 lanes each load 2x float4 (8 floats) once and reuse across 4 streams.
//   Writes mixed_f32 AND mixed_f16 (FTZ) so downstream W4G128 MoE can consume mixed_f16 directly!
__global__ void hc_up_mix_i8_decode_kernel(
    const int8_t* __restrict__ up_i8,
    const float* __restrict__ up_s,
    const float* __restrict__ low_f32,
    const float* __restrict__ xn_f32,
    __half* __restrict__ mixed_f16,
    float* __restrict__ mixed_f32,
    int hc, int H, int R) {
  const int tid = static_cast<int>(threadIdx.x);
  const int lane = tid & 31;
  const int wid = tid >> 5;
  const int wpb = static_cast<int>(blockDim.x) >> 5;
  const int d = static_cast<int>(blockIdx.x) * wpb + wid;
  if (d >= H) return;

  const int k4 = R >> 2;
  float mix = 0.f;
  if (k4 == 64 && hc == 4) {
    const float4* l4 = reinterpret_cast<const float4*>(low_f32);
    const float4 x0 = l4[lane];
    const float4 x1 = l4[lane + 32];
#pragma unroll
    for (int c = 0; c < 4; ++c) {
      const size_t row = static_cast<size_t>(c) * H + d;
      const uint32_t* wr = reinterpret_cast<const uint32_t*>(up_i8 + row * R);
      const uint32_t p0 = wr[lane];
      const uint32_t p1 = wr[lane + 32];
      float acc = fmaf(static_cast<float>(static_cast<int8_t>(p0 & 0xFFu)), x0.x, 0.f);
      acc = fmaf(static_cast<float>(static_cast<int8_t>((p0 >> 8) & 0xFFu)), x0.y, acc);
      acc = fmaf(static_cast<float>(static_cast<int8_t>((p0 >> 16) & 0xFFu)), x0.z, acc);
      acc = fmaf(static_cast<float>(static_cast<int8_t>((p0 >> 24) & 0xFFu)), x0.w, acc);
      acc = fmaf(static_cast<float>(static_cast<int8_t>(p1 & 0xFFu)), x1.x, acc);
      acc = fmaf(static_cast<float>(static_cast<int8_t>((p1 >> 8) & 0xFFu)), x1.y, acc);
      acc = fmaf(static_cast<float>(static_cast<int8_t>((p1 >> 16) & 0xFFu)), x1.z, acc);
      acc = fmaf(static_cast<float>(static_cast<int8_t>((p1 >> 24) & 0xFFu)), x1.w, acc);
      acc = q4_warp_sum(acc);
      if (lane == 0) mix = fmaf(q4_sig(acc * up_s[row]), xn_f32[row], mix);
    }
  } else {
    const float4* l4 = reinterpret_cast<const float4*>(low_f32);
    for (int c = 0; c < hc; ++c) {
      const size_t row = static_cast<size_t>(c) * H + d;
      const uint32_t* wr = reinterpret_cast<const uint32_t*>(up_i8 + row * R);
      float acc = 0.f;
      for (int k = lane; k < k4; k += 32) {
        const uint32_t pk = wr[k];
        const float4 xv = l4[k];
        acc = fmaf(static_cast<float>(static_cast<int8_t>(pk & 0xFFu)), xv.x, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu)), xv.y, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu)), xv.z, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu)), xv.w, acc);
      }
      acc = q4_warp_sum(acc);
      if (lane == 0) mix = fmaf(q4_sig(acc * up_s[row]), xn_f32[row], mix);
    }
  }
  if (lane == 0) {
    const float v = mix / static_cast<float>(hc);
    if (mixed_f32) mixed_f32[d] = v;
    if (mixed_f16) mixed_f16[d] = q4_f32_to_f16_ftz(v);
  }
}

// ---------------------------------------------------------------------------
// Mixed-Precision Fused MoE Decode Kernels:
//   Routed experts = W4G128 (unchanged), Shared expert = INT8 per-row (full precision!)
// Eliminates separate shared_gu + shared_down + shared_gate_add launches (120 launches/tok!).
// ---------------------------------------------------------------------------
template <int WIDTH>
__global__ void moe_w4g128_gu_silu_fused_sh_i8_decode_tpr32_kernel(
    const uint32_t* __restrict__ gu_w4,
    const __half* __restrict__ gu_gs,
    const int8_t* __restrict__ sh_gu_i8,
    const float* __restrict__ sh_gu_s,
    const __half* __restrict__ x_f16,
    const float* __restrict__ x_f32,
    const int32_t* __restrict__ sel,
    __half* __restrict__ inter_f16,
    float* __restrict__ sh_inter_f32,
    const float* __restrict__ sh_gate_w_f32, int routes, int width, int hidden) {
  constexpr int RPB = 8;
  const int I = WIDTH ? WIDTH : width;
  const int H = WIDTH ? 2048 : hidden;
  const int top_k = WIDTH ? 8 : routes;
  // Block zero computes the shared gate once, with the original 256-thread
  // reduction order. The following projection reads it from the last slot.
  if (blockIdx.x == 0) {
    __shared__ float red[8];
    float dot = 0.f;
    for (int k = threadIdx.x; k < H; k += 256)
      dot = fmaf(x_f32[k], sh_gate_w_f32[k], dot);
    const float total = q4_block_sum(dot, red);
    if (threadIdx.x == 0) sh_inter_f32[I] = q4_sig(total);
    return;
  }
  const int blocks = (I + RPB - 1) / RPB;
  const int j = (blockIdx.x - 1) / blocks;
  const bool is_shared = (j == top_k);
  if (j > top_k) return;
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int i = ((blockIdx.x - 1) % blocks) * RPB + wid;
  float ag = 0.f, au = 0.f;
  if (i < I) {
    if (is_shared) {
      const int k4 = H >> 2;
      const uint32_t* wg = reinterpret_cast<const uint32_t*>(sh_gu_i8 + static_cast<size_t>(i) * H);
      const uint32_t* wu = reinterpret_cast<const uint32_t*>(sh_gu_i8 + static_cast<size_t>(i + I) * H);
      const float4* x4 = reinterpret_cast<const float4*>(x_f32);
      for (int k = lane; k < k4; k += 32) {
        const uint32_t pg = wg[k];
        const uint32_t pu = wu[k];
        const float4 xv = x4[k];
        ag = fmaf(static_cast<float>(static_cast<int8_t>(pg & 0xFFu)), xv.x, ag);
        ag = fmaf(static_cast<float>(static_cast<int8_t>((pg >> 8) & 0xFFu)), xv.y, ag);
        ag = fmaf(static_cast<float>(static_cast<int8_t>((pg >> 16) & 0xFFu)), xv.z, ag);
        ag = fmaf(static_cast<float>(static_cast<int8_t>((pg >> 24) & 0xFFu)), xv.w, ag);
        au = fmaf(static_cast<float>(static_cast<int8_t>(pu & 0xFFu)), xv.x, au);
        au = fmaf(static_cast<float>(static_cast<int8_t>((pu >> 8) & 0xFFu)), xv.y, au);
        au = fmaf(static_cast<float>(static_cast<int8_t>((pu >> 16) & 0xFFu)), xv.z, au);
        au = fmaf(static_cast<float>(static_cast<int8_t>((pu >> 24) & 0xFFu)), xv.w, au);
      }
    } else {
      const int k8 = H >> 3;
      const int ng = H >> 7;
      const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);
      const uint32_t* base_w = gu_w4 + static_cast<size_t>(sel[j]) * (2 * I) * k8;
      const __half* base_s = gu_gs + static_cast<size_t>(sel[j]) * (2 * I) * ng;
      const uint32_t* wg = base_w + static_cast<size_t>(i) * k8;
      const uint32_t* wu = base_w + static_cast<size_t>(i + I) * k8;
      const __half* sg = base_s + static_cast<size_t>(i) * ng;
      const __half* su = base_s + static_cast<size_t>(i + I) * ng;
      for (int k = lane; k < k8; k += 32) {
        const int off = k * 8;
        const __half2* xp = reinterpret_cast<const __half2*>(x_f16 + off);
        ag = fmaf(q4_dot8_h2(wg[k], xp, h_bias), __half2float(sg[off >> 7]), ag);
        au = fmaf(q4_dot8_h2(wu[k], xp, h_bias), __half2float(su[off >> 7]), au);
      }
    }
  }
  ag = q4_warp_sum(ag);
  au = q4_warp_sum(au);
  if (i < I && lane == 0) {
    if (is_shared) {
      sh_inter_f32[i] = q4_silu(ag * sh_gu_s[i]) * (au * sh_gu_s[i + I]);
    } else {
      inter_f16[static_cast<size_t>(j) * I + i] = q4_f32_to_f16_ftz(q4_silu(ag) * au);
    }
  }
}

template <int WIDTH>
__global__ void moe_w4g128_down_fused_sh_i8_decode_tpr32_kernel(
    const uint32_t* __restrict__ dn_w4,
    const __half* __restrict__ dn_gs,
    const int8_t* __restrict__ sh_dn_i8,
    const float* __restrict__ sh_dn_s,
    const __half* __restrict__ inter_f16,
    const float* __restrict__ sh_inter_f32,
    const int32_t* __restrict__ sel,
    const float* __restrict__ wgt,
    float* __restrict__ out_f32,
    int routes, int hidden, int width) {
  constexpr int RPB = 8;
  const int I = WIDTH ? WIDTH : width;
  const int H = WIDTH ? 2048 : hidden;
  const int top_k = WIDTH ? 8 : routes;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int d = static_cast<int>(blockIdx.x) * RPB + wid;
  const int k8 = I >> 3;
  const int ng = I >> 7;
  const int k4 = I >> 2;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);

  const float s_gs = sh_inter_f32[I];
  float total = 0.f;
  if (d < H) {
    // 1. Shared expert (INT8 per-row, full precision)
    {
      const uint32_t* wd = reinterpret_cast<const uint32_t*>(sh_dn_i8 + static_cast<size_t>(d) * I);
      const float4* s4 = reinterpret_cast<const float4*>(sh_inter_f32);
      float acc = 0.f;
      for (int k = lane; k < k4; k += 32) {
        const uint32_t pk = wd[k];
        const float4 sv = s4[k];
        acc = fmaf(static_cast<float>(static_cast<int8_t>(pk & 0xFFu)), sv.x, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xFFu)), sv.y, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xFFu)), sv.z, acc);
        acc = fmaf(static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xFFu)), sv.w, acc);
      }
      total = fmaf(s_gs * sh_dn_s[d], acc, total);
    }
    // 2. Routed experts j=0..top_k-1 (W4G128)
#pragma unroll 2
    for (int j = 0; j < top_k; ++j) {
      const int e = sel[j];
      const uint32_t* wd = dn_w4 + (static_cast<size_t>(e) * H + d) * k8;
      const __half* sd = dn_gs + (static_cast<size_t>(e) * H + d) * ng;
      const __half* xj = inter_f16 + static_cast<size_t>(j) * I;
      float acc = 0.f;
      for (int k = lane; k < k8; k += 32) {
        const int off = k * 8;
        acc = fmaf(q4_dot8_h2(wd[k], reinterpret_cast<const __half2*>(xj + off), h_bias),
                   __half2float(sd[off >> 7]), acc);
      }
      total = fmaf(wgt[j], acc, total);
    }
  }
  total = q4_warp_sum(total);
  if (d < H && lane == 0) out_f32[d] = total;
}

extern "C" int coffin_hc_down_write_i8_decode(
    const void* down_i8, const void* down_s, const void* write_f32,
    const void* xn_f32, void* low_f32, void* inject_f32,
    int R, int hc, int hcH, void* stream, char* err, int errlen) {
  cx::Err er{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!down_i8 || !down_s || !xn_f32 || !low_f32 || R <= 0 || hc <= 0 || (hcH & 3) != 0) {
    return cx::fail(er, "hc_down_write_i8_decode bad args");
  }
  const int blocks = R + (write_f32 && inject_f32 ? hc : 0);
  hc_down_write_i8_decode_kernel<<<dim3(static_cast<unsigned>(blocks)), 256, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const int8_t*>(down_i8), static_cast<const float*>(down_s),
      static_cast<const float*>(write_f32), static_cast<const float*>(xn_f32),
      static_cast<float*>(low_f32), static_cast<float*>(inject_f32), R, hc, hcH);
  return cx::finish(er);
}

extern "C" int coffin_hc_up_mix_i8_decode(
    const void* up_i8, const void* up_s, const void* low_f32,
    const void* xn_f32, void* mixed_f16, void* mixed_f32,
    int hc, int H, int R, void* stream, char* err, int errlen) {
  cx::Err er{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!up_i8 || !up_s || !low_f32 || !xn_f32 || H <= 0 || R <= 0 || (R & 3) != 0) {
    return cx::fail(er, "hc_up_mix_i8_decode bad args");
  }
  const int blocks = (H + 7) / 8;
  hc_up_mix_i8_decode_kernel<<<dim3(static_cast<unsigned>(blocks)), 256, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const int8_t*>(up_i8), static_cast<const float*>(up_s),
      static_cast<const float*>(low_f32), static_cast<const float*>(xn_f32),
      static_cast<__half*>(mixed_f16), static_cast<float*>(mixed_f32),
      hc, H, R);
  return cx::finish(er);
}

extern "C" int coffin_q4_moe_gu_gate_decode(
    const void* gu_w4, const void* gu_gs, const void* sh_gu_i8, const void* sh_gu_s,
    const void* x_f16, const void* x_f32, const void* sel_i32,
    void* inter_f16, void* sh_inter_f32, const void* sh_gate_w_f32,
    int top_k, int I, int H, void* stream, char* err, int errlen) {
  cx::Err er{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!gu_w4 || !gu_gs || !sh_gu_i8 || !sh_gu_s || !x_f16 || !x_f32 || !sel_i32 || !inter_f16 || !sh_inter_f32 || !sh_gate_w_f32 || I <= 0) {
    return cx::fail(er, "q4_moe_gu_gate_decode bad args");
  }
  const int blocks = 1 + ((I + 7) / 8) * (top_k + 1);
  auto launch = [&](auto width) {
    moe_w4g128_gu_silu_fused_sh_i8_decode_tpr32_kernel<decltype(width)::value>
        <<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
          static_cast<const uint32_t*>(gu_w4), static_cast<const __half*>(gu_gs),
          static_cast<const int8_t*>(sh_gu_i8), static_cast<const float*>(sh_gu_s),
          static_cast<const __half*>(x_f16), static_cast<const float*>(x_f32),
          static_cast<const int32_t*>(sel_i32), static_cast<__half*>(inter_f16),
          static_cast<float*>(sh_inter_f32), static_cast<const float*>(sh_gate_w_f32), top_k, I, H);
  };
  if (H == 2048 && top_k == 8 && I == 512) launch(std::integral_constant<int, 512>{});
  else if (H == 2048 && top_k == 8 && I == 256) launch(std::integral_constant<int, 256>{});
  else if (H == 2048 && top_k == 8 && I == 128) launch(std::integral_constant<int, 128>{});
  else launch(std::integral_constant<int, 0>{});
  return cx::finish(er);
}

extern "C" int coffin_q4_moe_down_decode(
    const void* dn_w4, const void* dn_gs, const void* sh_dn_i8, const void* sh_dn_s,
    const void* inter_f16, const void* sh_inter_f32, const void* sel_i32,
    const void* wgt_f32,
    void* out_f32, int top_k, int H, int I, void* stream, char* err, int errlen) {
  cx::Err er{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!dn_w4 || !dn_gs || !sh_dn_i8 || !sh_dn_s || !inter_f16 || !sh_inter_f32 ||
      !sel_i32 || !wgt_f32 || !out_f32) {
    return cx::fail(er, "q4_moe_down_decode bad args");
  }
  const int blocks = (H + 7) / 8;
  auto launch = [&](auto width) {
    moe_w4g128_down_fused_sh_i8_decode_tpr32_kernel<decltype(width)::value>
        <<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
          static_cast<const uint32_t*>(dn_w4), static_cast<const __half*>(dn_gs),
          static_cast<const int8_t*>(sh_dn_i8), static_cast<const float*>(sh_dn_s),
          static_cast<const __half*>(inter_f16), static_cast<const float*>(sh_inter_f32),
          static_cast<const int32_t*>(sel_i32), static_cast<const float*>(wgt_f32),
          static_cast<float*>(out_f32), top_k, H, I);
  };
  if (H == 2048 && top_k == 8 && I == 512) launch(std::integral_constant<int, 512>{});
  else if (H == 2048 && top_k == 8 && I == 256) launch(std::integral_constant<int, 256>{});
  else if (H == 2048 && top_k == 8 && I == 128) launch(std::integral_constant<int, 128>{});
  else launch(std::integral_constant<int, 0>{});
  return cx::finish(er);
}

}  // namespace corex
}  // namespace coffin
