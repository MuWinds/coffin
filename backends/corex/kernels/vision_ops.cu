// @file vision_ops.cu
// @brief CoreX (BI-V100) f32 kernels for the Qwen4-Exp vision tower.
//
// The vision tower runs fp32 end-to-end on CoreX: cublas f32 GEMMs handle all
// linear projections, and this file supplies the small elementwise/layout
// kernels (LayerNorm, GELU, qkv split + axial RoPE, head->token layout, image
// embedding scatter). No fp64 is used (BI-V100 silently returns 0 for fp64).

#include "corex_tensor.h"

#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float v_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  return v;
}

__device__ __forceinline__ float v_block_sum(float v, float* red, int nth) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int nw = (nth + 31) >> 5;
  v = v_warp_sum(v);
  if (lane == 0) red[wid] = v;
  __syncthreads();
  float tot = 0.f;
  if (wid == 0) {
    tot = (lane < nw) ? red[lane] : 0.f;
    tot = v_warp_sum(tot);
    if (lane == 0) red[0] = tot;
  }
  __syncthreads();
  const float r = red[0];
  __syncthreads();
  return r;
}

// Standard LayerNorm with biased variance, fp32.
__global__ void vision_layernorm_f32_kernel(const float* __restrict__ x,
                                            const float* __restrict__ w,
                                            const float* __restrict__ b,
                                            float* __restrict__ y, int rows, int cols,
                                            float eps) {
  __shared__ float red[32];
  const int row = static_cast<int>(blockIdx.x);
  if (row >= rows) return;
  const float* xr = x + static_cast<int64_t>(row) * cols;
  float* yr = y + static_cast<int64_t>(row) * cols;
  const int nth = static_cast<int>(blockDim.x);
  float sum = 0.f;
  for (int c = static_cast<int>(threadIdx.x); c < cols; c += nth) sum += xr[c];
  const float mean = v_block_sum(sum, red, nth) / static_cast<float>(cols);
  float var = 0.f;
  for (int c = static_cast<int>(threadIdx.x); c < cols; c += nth) {
    const float d = xr[c] - mean;
    var += d * d;
  }
  const float inv = rsqrtf(v_block_sum(var, red, nth) / static_cast<float>(cols) + eps);
  for (int c = static_cast<int>(threadIdx.x); c < cols; c += nth) {
    yr[c] = (xr[c] - mean) * inv * w[c] + b[c];
  }
}

__device__ __forceinline__ float v_tanh_fast(float x) {
  const float ax = fabsf(x);
  const float e = exp2f(-2.0f * ax * 1.4426950408889634f);
  const float t = (1.0f - e) / (1.0f + e);
  return x >= 0.f ? t : -t;
}

// mode 0: gelu_pytorch_tanh; mode 1: exact erf GELU (nn.GELU).
__global__ void vision_gelu_f32_kernel(const float* __restrict__ in,
                                       float* __restrict__ out, int64_t n, int mode) {
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const float x = in[i];
    if (mode == 0) {
      const float inner = 0.7978845608028654f * (x + 0.044715f * x * x * x);
      out[i] = 0.5f * x * (1.0f + v_tanh_fast(inner));
    } else {
      out[i] = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
    }
  }
}

// Split fused qkv [rows, 3*nh*hd] into q/k/v [nh, rows, hd], applying axial
// RoPE to q/k (HF half-swap pairing) and folding attn scale into q.
__global__ void vision_qkv_rope_f32_kernel(const float* __restrict__ qkv,
                                           const float* __restrict__ cos_t,
                                           const float* __restrict__ sin_t,
                                           float* __restrict__ q_out,
                                           float* __restrict__ k_out,
                                           float* __restrict__ v_out, int rows, int nh,
                                           int hd, float qscale) {
  const int64_t total = static_cast<int64_t>(rows) * nh;
  for (int64_t idx = static_cast<int64_t>(blockIdx.x); idx < total;
       idx += static_cast<int64_t>(gridDim.x)) {
    const int row = static_cast<int>(idx / nh);
    const int head = static_cast<int>(idx % nh);
    const int H = nh * hd;
    const float* base = qkv + static_cast<int64_t>(row) * 3 * H;
    const float* qi = base + static_cast<int64_t>(head) * hd;
    const float* ki = base + H + static_cast<int64_t>(head) * hd;
    const float* vi = base + 2 * H + static_cast<int64_t>(head) * hd;
    float* qo = q_out + (static_cast<int64_t>(head) * rows + row) * hd;
    float* ko = k_out + (static_cast<int64_t>(head) * rows + row) * hd;
    float* vo = v_out + (static_cast<int64_t>(head) * rows + row) * hd;
    const float* cs = cos_t + static_cast<int64_t>(row) * hd;
    const float* ss = sin_t + static_cast<int64_t>(row) * hd;
    const int half = hd / 2;
    for (int d = static_cast<int>(threadIdx.x); d < half; d += static_cast<int>(blockDim.x)) {
      const float qa = qi[d], qb = qi[d + half];
      const float ka = ki[d], kb = ki[d + half];
      qo[d] = (qa * cs[d] - qb * ss[d]) * qscale;
      qo[d + half] = (qb * cs[half + d] + qa * ss[half + d]) * qscale;
      ko[d] = ka * cs[d] - kb * ss[d];
      ko[d + half] = kb * cs[half + d] + ka * ss[half + d];
      vo[d] = vi[d];
      vo[d + half] = vi[d + half];
    }
  }
}

// [nh, N, hd] -> [N, nh*hd]
__global__ void vision_heads_to_tokens_f32_kernel(const float* __restrict__ src,
                                                  float* __restrict__ dst, int N, int nh,
                                                  int hd) {
  const int64_t total = static_cast<int64_t>(N) * nh * hd;
  const int H = nh * hd;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int64_t row = i / H;
    const int rem = static_cast<int>(i - row * H);
    const int h = rem / hd;
    const int d = rem - h * hd;
    dst[i] = src[(static_cast<int64_t>(h) * N + row) * hd + d];
  }
}

// Overwrite token rows [local_start, local_start+count) of x [T, hc, H] with
// embeds rows [embed_row_start, embed_row_start+count), repeated across hc streams.
__global__ void vision_overwrite_embed_f32_kernel(float* __restrict__ x,
                                                  const float* __restrict__ embeds,
                                                  int local_start, int count,
                                                  int embed_row_start, int H, int hc) {
  const int64_t total = static_cast<int64_t>(count) * H;
  for (int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
       i += static_cast<int64_t>(gridDim.x) * blockDim.x) {
    const int r = static_cast<int>(i / H);
    const int d = static_cast<int>(i - static_cast<int64_t>(r) * H);
    const float v = embeds[(static_cast<int64_t>(embed_row_start) + r) * H + d];
    float* dst = x + static_cast<int64_t>(local_start + r) * hc * H + d;
    for (int c = 0; c < hc; ++c) dst[static_cast<int64_t>(c) * H] = v;
  }
}

int v_blocks(int64_t total) {
  const int64_t b = (total + 255) / 256;
  return static_cast<int>(b > 4096 ? 4096 : (b < 1 ? 1 : b));
}

}  // namespace

extern "C" int coffin_vision_layernorm_f32(const void* x, const void* w, const void* b,
                                           void* y, int rows, int cols, float eps,
                                           void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!x || !w || !b || !y) return cx::fail(e, "layernorm: null pointer");
  if (rows <= 0 || cols <= 0) return cx::fail(e, "layernorm: bad shape %dx%d", rows, cols);
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  vision_layernorm_f32_kernel<<<static_cast<unsigned>(rows), 256, 0, s>>>(
      static_cast<const float*>(x), static_cast<const float*>(w),
      static_cast<const float*>(b), static_cast<float*>(y), rows, cols, eps);
  return cx::finish(e);
}

extern "C" int coffin_vision_gelu_f32(const void* x, void* y, long long n, int mode,
                                      void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!x || !y) return cx::fail(e, "gelu: null pointer");
  if (n <= 0) return 0;
  if (mode != 0 && mode != 1) return cx::fail(e, "gelu: bad mode %d", mode);
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  vision_gelu_f32_kernel<<<v_blocks(n), 256, 0, s>>>(
      static_cast<const float*>(x), static_cast<float*>(y), static_cast<int64_t>(n), mode);
  return cx::finish(e);
}

extern "C" int coffin_vision_qkv_rope_f32(const void* qkv, const void* cos_t,
                                          const void* sin_t, void* q_out, void* k_out,
                                          void* v_out, int rows, int nh, int hd,
                                          float qscale, void* stream, char* err,
                                          int errlen) {
  const cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!qkv || !cos_t || !sin_t || !q_out || !k_out || !v_out) {
    return cx::fail(e, "qkv_rope: null pointer");
  }
  if (rows <= 0 || nh <= 0 || hd <= 0 || (hd & 1) != 0) {
    return cx::fail(e, "qkv_rope: bad shape rows=%d nh=%d hd=%d", rows, nh, hd);
  }
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  const int64_t total = static_cast<int64_t>(rows) * nh;
  const unsigned grid = static_cast<unsigned>(total > 65535 ? 65535 : total);
  vision_qkv_rope_f32_kernel<<<grid, 128, 0, s>>>(
      static_cast<const float*>(qkv), static_cast<const float*>(cos_t),
      static_cast<const float*>(sin_t), static_cast<float*>(q_out),
      static_cast<float*>(k_out), static_cast<float*>(v_out), rows, nh, hd, qscale);
  return cx::finish(e);
}

extern "C" int coffin_vision_heads_to_tokens_f32(const void* src, void* dst, int N, int nh,
                                                 int hd, void* stream, char* err,
                                                 int errlen) {
  const cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!src || !dst) return cx::fail(e, "heads_to_tokens: null pointer");
  if (N <= 0 || nh <= 0 || hd <= 0) {
    return cx::fail(e, "heads_to_tokens: bad shape N=%d nh=%d hd=%d", N, nh, hd);
  }
  const int64_t total = static_cast<int64_t>(N) * nh * hd;
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  vision_heads_to_tokens_f32_kernel<<<v_blocks(total), 256, 0, s>>>(
      static_cast<const float*>(src), static_cast<float*>(dst), N, nh, hd);
  return cx::finish(e);
}

extern "C" int coffin_vision_overwrite_embed_f32(void* x, const void* embeds,
                                                 int local_start, int count,
                                                 int embed_row_start, int H, int hc,
                                                 void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!x || !embeds) return cx::fail(e, "overwrite_embed: null pointer");
  if (local_start < 0 || count <= 0 || embed_row_start < 0 || H <= 0 || hc <= 0) {
    return cx::fail(e, "overwrite_embed: bad args");
  }
  const int64_t total = static_cast<int64_t>(count) * H;
  const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
  vision_overwrite_embed_f32_kernel<<<v_blocks(total), 256, 0, s>>>(
      static_cast<float*>(x), static_cast<const float*>(embeds), local_start, count,
      embed_row_start, H, hc);
  return cx::finish(e);
}
