// @file qwen35_ops.cu
// @brief Qwen3.5 设备常驻前向所需的胶水算子：embedding 查表、残差相加、融合 QKV 拆分、
//        分页 KV 散射写入。全部在单一非默认流上异步串联，零 host 同步。

#include <cuda_runtime.h>
#include <cstdlib>
#include <cuda_fp16.h>
#include <cstdint>

#include "corex_tensor.h"
#include "attn_reduce.cuh"
#include "norm.cuh"

namespace {

constexpr int CX_GLUE_THREADS = 256;

__global__ void embed_lookup_f32_kernel(const float* __restrict__ table,
                                        const int32_t* __restrict__ ids,
                                        float* __restrict__ out,
                                        int count, int hidden, int vocab) {
  const int row = blockIdx.y;
  if (row >= count) return;
  const int tok = ids[row];
  if (tok < 0 || tok >= vocab) return;
  const float* src = table + static_cast<size_t>(tok) * hidden;
  float* dst = out + static_cast<size_t>(row) * hidden;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hidden;
       i += gridDim.x * blockDim.x) {
    dst[i] = src[i];
  }
}

__global__ void embed_lookup_i8_kernel(const int8_t* __restrict__ wq,
                                       const float* __restrict__ scale,
                                       const int32_t* __restrict__ ids,
                                       float* __restrict__ out,
                                       int count, int hidden, int vocab) {
  const int row = blockIdx.y;
  if (row >= count) return;
  const int tok = ids[row];
  if (tok < 0 || tok >= vocab) return;
  const int8_t* src = wq + static_cast<size_t>(tok) * hidden;
  const float s = scale[tok];
  float* dst = out + static_cast<size_t>(row) * hidden;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < hidden;
       i += gridDim.x * blockDim.x) {
    dst[i] = static_cast<float>(src[i]) * s;
  }
}

__global__ void add_inplace_f32_kernel(float* __restrict__ dst,
                                       const float* __restrict__ src,
                                       long long n) {
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) dst[idx] += src[idx];
}

__global__ void split_qg_f32_kernel(const float* __restrict__ qkv,
                                    float* __restrict__ q_out,
                                    float* __restrict__ gate_out,
                                    float* __restrict__ k_out,
                                    float* __restrict__ v_out,
                                    int rows, int nh, int nkv, int hd) {
  const int row = blockIdx.y;
  if (row >= rows) return;
  const int qg_n = nh * 2 * hd;
  const int kv_n = nkv * hd;
  const int total_in = qg_n + 2 * kv_n;
  const float* in_row = qkv + static_cast<size_t>(row) * total_in;
  const int q_n = nh * hd;
  const int total_out = 2 * q_n + 2 * kv_n;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total_out;
       i += gridDim.x * blockDim.x) {
    if (i < q_n) {
      const int h = i / hd;
      const int d = i % hd;
      q_out[static_cast<size_t>(row) * q_n + i] = in_row[h * 2 * hd + d];
    } else if (i < 2 * q_n) {
      const int j = i - q_n;
      const int h = j / hd;
      const int d = j % hd;
      gate_out[static_cast<size_t>(row) * q_n + j] = in_row[h * 2 * hd + hd + d];
    } else if (i < 2 * q_n + kv_n) {
      const int j = i - 2 * q_n;
      k_out[static_cast<size_t>(row) * kv_n + j] = in_row[qg_n + j];
    } else {
      const int j = i - 2 * q_n - kv_n;
      v_out[static_cast<size_t>(row) * kv_n + j] = in_row[qg_n + kv_n + j];
    }
  }
}

__global__ void split_qkvzba_f32_kernel(const float* __restrict__ fused,
                                        float* __restrict__ qkv_out,
                                        float* __restrict__ z_out,
                                        float* __restrict__ b_out,
                                        float* __restrict__ a_out,
                                        int rows, int conv_dim, int vdim, int num_v) {
  const int row = blockIdx.y;
  if (row >= rows) return;
  const int total = conv_dim + vdim + 2 * num_v;
  const float* src = fused + static_cast<size_t>(row) * total;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += gridDim.x * blockDim.x) {
    if (i < conv_dim) {
      qkv_out[static_cast<size_t>(row) * conv_dim + i] = src[i];
    } else if (i < conv_dim + vdim) {
      z_out[static_cast<size_t>(row) * vdim + (i - conv_dim)] = src[i];
    } else if (i < conv_dim + vdim + num_v) {
      b_out[static_cast<size_t>(row) * num_v + (i - conv_dim - vdim)] = src[i];
    } else {
      a_out[static_cast<size_t>(row) * num_v + (i - conv_dim - vdim - num_v)] = src[i];
    }
  }
}

__global__ void kv_write_paged_kernel(int8_t* __restrict__ kc,
                                      int8_t* __restrict__ vc,
                                      float* __restrict__ ks,
                                      float* __restrict__ vs,
                                      const int8_t* __restrict__ k_i8,
                                      const float* __restrict__ k_s,
                                      const int8_t* __restrict__ v_i8,
                                      const float* __restrict__ v_s,
                                      const int64_t* __restrict__ slots,
                                      int rows, int nkv, int hd) {
  const int row = blockIdx.y;
  if (row >= rows) return;
  const int64_t slot = slots[row];
  const int kvhd = nkv * hd;
  const size_t dst_base = static_cast<size_t>(slot) * kvhd;
  const size_t src_base = static_cast<size_t>(row) * kvhd;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < kvhd;
       i += gridDim.x * blockDim.x) {
    kc[dst_base + i] = k_i8[src_base + i];
    vc[dst_base + i] = v_i8[src_base + i];
  }
  for (int h = blockIdx.x * blockDim.x + threadIdx.x; h < nkv;
       h += gridDim.x * blockDim.x) {
    ks[static_cast<size_t>(slot) * nkv + h] = k_s[static_cast<size_t>(row) * nkv + h];
    vs[static_cast<size_t>(slot) * nkv + h] = v_s[static_cast<size_t>(row) * nkv + h];
  }
}

__global__ void slice_rows_bytes_kernel(const uint8_t* __restrict__ src,
                                        uint8_t* __restrict__ dst,
                                        long long rows, long long cols,
                                        long long src_stride) {
  const long long row = blockIdx.y;
  if (row >= rows) return;
  const uint8_t* sr = src + row * src_stride;
  uint8_t* dr = dst + row * cols;
  for (long long c = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
       c < cols; c += static_cast<long long>(gridDim.x) * blockDim.x) {
    dr[c] = sr[c];
  }
}

}  // namespace

extern "C" int coffin_embed_lookup_f32(const void* table, const void* token_ids,
                                       void* out, int count, int hidden, int vocab,
                                       void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (table == nullptr || token_ids == nullptr || out == nullptr) {
    return cx::fail(e, "embed_lookup_f32 needs non-null pointers");
  }
  if (count <= 0 || hidden <= 0 || vocab <= 0) return 0;
  const dim3 grid(static_cast<unsigned>((hidden + CX_GLUE_THREADS - 1) / CX_GLUE_THREADS),
                  static_cast<unsigned>(count));
  embed_lookup_f32_kernel<<<grid, CX_GLUE_THREADS, 0,
                            reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(table), static_cast<const int32_t*>(token_ids),
      static_cast<float*>(out), count, hidden, vocab);
  return cx::finish(e);
}

extern "C" int coffin_embed_lookup_i8(const void* wq, const void* scale,
                                      const void* token_ids, void* out, int count,
                                      int hidden, int vocab, void* stream,
                                      char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (wq == nullptr || scale == nullptr || token_ids == nullptr || out == nullptr) {
    return cx::fail(e, "embed_lookup_i8 needs non-null pointers");
  }
  if (count <= 0 || hidden <= 0 || vocab <= 0) return 0;
  const dim3 grid(static_cast<unsigned>((hidden + CX_GLUE_THREADS - 1) / CX_GLUE_THREADS),
                  static_cast<unsigned>(count));
  embed_lookup_i8_kernel<<<grid, CX_GLUE_THREADS, 0,
                           reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const int8_t*>(wq), static_cast<const float*>(scale),
      static_cast<const int32_t*>(token_ids), static_cast<float*>(out),
      count, hidden, vocab);
  return cx::finish(e);
}

extern "C" int coffin_add_inplace_f32(void* dst, const void* src, long long n,
                                      void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (dst == nullptr || src == nullptr) {
    return cx::fail(e, "add_inplace_f32 needs non-null pointers");
  }
  if (n <= 0) return 0;
  const int blocks = static_cast<int>((n + CX_GLUE_THREADS - 1) / CX_GLUE_THREADS);
  add_inplace_f32_kernel<<<dim3(static_cast<unsigned>(blocks)), CX_GLUE_THREADS, 0,
                           reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<float*>(dst), static_cast<const float*>(src), n);
  return cx::finish(e);
}

extern "C" int coffin_split_qg_f32(const void* qkv, void* q_out, void* gate_out,
                                   void* k_out, void* v_out, int rows, int nh,
                                   int nkv, int hd, void* stream, char* err,
                                   int errlen) {
  const cx::Err e{err, errlen};
  if (!qkv || !q_out || !gate_out || !k_out || !v_out) {
    return cx::fail(e, "split_qg_f32 needs non-null pointers");
  }
  if (rows <= 0 || nh <= 0 || nkv <= 0 || hd <= 0) return 0;
  const int total_out = 2 * nh * hd + 2 * nkv * hd;
  const dim3 grid(static_cast<unsigned>((total_out + CX_GLUE_THREADS - 1) / CX_GLUE_THREADS),
                  static_cast<unsigned>(rows));
  split_qg_f32_kernel<<<grid, CX_GLUE_THREADS, 0,
                        reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(qkv), static_cast<float*>(q_out),
      static_cast<float*>(gate_out), static_cast<float*>(k_out),
      static_cast<float*>(v_out), rows, nh, nkv, hd);
  return cx::finish(e);
}

extern "C" int coffin_split_qkvzba_f32(const void* fused, void* qkv_out, void* z_out,
                                       void* b_out, void* a_out, int rows,
                                       int conv_dim, int vdim, int num_v,
                                       void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!fused || !qkv_out || !z_out || !b_out || !a_out) {
    return cx::fail(e, "split_qkvzba_f32 needs non-null pointers");
  }
  if (rows <= 0 || conv_dim <= 0 || vdim <= 0 || num_v <= 0) return 0;
  const int total = conv_dim + vdim + 2 * num_v;
  const dim3 grid(static_cast<unsigned>((total + CX_GLUE_THREADS - 1) / CX_GLUE_THREADS),
                  static_cast<unsigned>(rows));
  split_qkvzba_f32_kernel<<<grid, CX_GLUE_THREADS, 0,
                            reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(fused), static_cast<float*>(qkv_out),
      static_cast<float*>(z_out), static_cast<float*>(b_out),
      static_cast<float*>(a_out), rows, conv_dim, vdim, num_v);
  return cx::finish(e);
}

extern "C" int coffin_kv_write_paged(void* kc, void* vc, void* ks, void* vs,
                                     const void* k_i8, const void* k_s,
                                     const void* v_i8, const void* v_s,
                                     const void* slots, int rows, int nkv, int hd,
                                     void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!kc || !vc || !ks || !vs || !k_i8 || !k_s || !v_i8 || !v_s || !slots) {
    return cx::fail(e, "kv_write_paged needs non-null pointers");
  }
  if (rows <= 0 || nkv <= 0 || hd <= 0) return 0;
  const int kvhd = nkv * hd;
  const dim3 grid(static_cast<unsigned>((kvhd + CX_GLUE_THREADS - 1) / CX_GLUE_THREADS),
                  static_cast<unsigned>(rows));
  kv_write_paged_kernel<<<grid, CX_GLUE_THREADS, 0,
                          reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<int8_t*>(kc), static_cast<int8_t*>(vc),
      static_cast<float*>(ks), static_cast<float*>(vs),
      static_cast<const int8_t*>(k_i8), static_cast<const float*>(k_s),
      static_cast<const int8_t*>(v_i8), static_cast<const float*>(v_s),
      static_cast<const int64_t*>(slots), rows, nkv, hd);
  return cx::finish(e);
}

extern "C" int coffin_qweight_slice_rows(const void* src, void* dst, long long rows,
                                         long long cols, long long src_stride,
                                         void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!src || !dst) return cx::fail(e, "qweight_slice_rows needs non-null pointers");
  if (rows <= 0 || cols <= 0 || src_stride < cols) return 0;
  const dim3 grid(static_cast<unsigned>((cols + CX_GLUE_THREADS - 1) / CX_GLUE_THREADS),
                  static_cast<unsigned>(rows));
  slice_rows_bytes_kernel<<<grid, CX_GLUE_THREADS, 0,
                            reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint8_t*>(src), static_cast<uint8_t*>(dst),
      rows, cols, src_stride);
  return cx::finish(e);
}

// Fused full-attention decode prep: split_qg + qk_norm + partial RoPE +
// kv_quant(k/v) + kv_write_paged (7 launches -> 1 launch).
__global__ void full_attn_prep_decode_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ cos_row,
    const float* __restrict__ sin_row,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    int8_t* __restrict__ kc,
    int8_t* __restrict__ vc,
    float* __restrict__ ks,
    float* __restrict__ vs,
    int64_t slot, int nh, int nkv, int hd, int rot, float eps) {
  const int b = blockIdx.x;
  const int t = threadIdx.x;
  const int nt = blockDim.x;
  const int qg_n = nh * 2 * hd;
  const int kv_n = nkv * hd;
  const int rot_half = rot >> 1;

  extern __shared__ float smem[];
  float* buf = smem;       // [hd]
  float* red = smem + hd;  // [nt]

  if (b < nh) {
    // Query head + gate copy.
    const float* q_src = qkv + static_cast<size_t>(b) * 2 * hd;
    const float* g_src = q_src + hd;
    float* g_dst = gate_out + static_cast<size_t>(b) * hd;
    float ss = 0.f;
    for (int d = t; d < hd; d += nt) {
      const float v = q_src[d];
      buf[d] = v;
      ss = fmaf(v, v, ss);
      g_dst[d] = g_src[d];
    }
    const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(hd) + eps);
    for (int d = t; d < hd; d += nt) buf[d] = buf[d] * inv * q_norm[d];
    __syncthreads();
    float* q_dst = q_out + static_cast<size_t>(b) * hd;
    for (int d = t; d < hd; d += nt) {
      if (d < rot) {
        const int pair = d < rot_half ? d + rot_half : d - rot_half;
        const float sign = (pair >= rot_half) ? -1.f : 1.f;
        q_dst[d] = buf[d] * cos_row[d] + sign * buf[pair] * sin_row[d];
      } else {
        q_dst[d] = buf[d];
      }
    }
  } else if (b < nh + nkv) {
    // Key head: RMSNorm + partial RoPE + symmetric int8 quant + paged store.
    const int kh = b - nh;
    const float* k_src = qkv + qg_n + static_cast<size_t>(kh) * hd;
    float ss = 0.f;
    for (int d = t; d < hd; d += nt) {
      const float v = k_src[d];
      buf[d] = v;
      ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(hd) + eps);
    for (int d = t; d < hd; d += nt) buf[d] = buf[d] * inv * k_norm[d];
    __syncthreads();
    float amax = 0.f;
    for (int d = t; d < hd; d += nt) {
      float rv;
      if (d < rot) {
        const int pair = d < rot_half ? d + rot_half : d - rot_half;
        const float sign = (pair >= rot_half) ? -1.f : 1.f;
        rv = buf[d] * cos_row[d] + sign * buf[pair] * sin_row[d];
      } else {
        rv = buf[d];
      }
      // Write rotated value to red[d] temporarily (red has size nt >= hd when hd<=256;
      // use a second sync below). For general hd, re-read safe via smem layout [2*hd + nt].
      (smem + hd + nt)[d] = rv;
      amax = fmaxf(amax, fabsf(rv));
    }
    amax = block_reduce(amax, red, true);
    const float sc = fmaxf(amax, 1e-5f) / 127.0f;
    const float inv_sc = 1.0f / sc;
    const size_t row_id = static_cast<size_t>(slot) * nkv + kh;
    int8_t* dst = kc + row_id * hd;
    for (int d = t; d < hd; d += nt) {
      int q = __float2int_rn((smem + hd + nt)[d] * inv_sc);
      if (q > 127) q = 127;
      if (q < -127) q = -127;
      dst[d] = static_cast<int8_t>(q);
    }
    if (t == 0) ks[row_id] = sc;
  } else {
    // Value head: symmetric int8 quant + paged store.
    const int kh = b - nh - nkv;
    const float* v_src = qkv + qg_n + kv_n + static_cast<size_t>(kh) * hd;
    float amax = 0.f;
    for (int d = t; d < hd; d += nt) {
      const float v = v_src[d];
      buf[d] = v;
      amax = fmaxf(amax, fabsf(v));
    }
    amax = block_reduce(amax, red, true);
    const float sc = fmaxf(amax, 1e-5f) / 127.0f;
    const float inv_sc = 1.0f / sc;
    const size_t row_id = static_cast<size_t>(slot) * nkv + kh;
    int8_t* dst = vc + row_id * hd;
    for (int d = t; d < hd; d += nt) {
      int q = __float2int_rn(buf[d] * inv_sc);
      if (q > 127) q = 127;
      if (q < -127) q = -127;
      dst[d] = static_cast<int8_t>(q);
    }
    if (t == 0) vs[row_id] = sc;
  }
}

extern "C" int coffin_full_attn_prep_decode(
    const void* qkv, const void* q_norm, const void* k_norm,
    const void* cos_row, const void* sin_row,
    void* q_out, void* gate_out,
    void* kc, void* vc, void* ks, void* vs,
    int64_t slot, int nh, int nkv, int hd, int rot,
    float eps, void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!qkv || !q_norm || !k_norm || !cos_row || !sin_row || !q_out || !gate_out ||
      !kc || !vc || !ks || !vs) {
    return cx::fail(e, "full_attn_prep_decode needs non-null pointers");
  }
  if (nh <= 0 || nkv <= 0 || hd <= 0 || rot <= 0 || rot > hd || (rot & 1) != 0) {
    return cx::fail(e, "full_attn_prep_decode bad dims");
  }
  const int threads = rms_threads(hd);
  const size_t smem = static_cast<size_t>(2 * hd + threads) * sizeof(float);
  full_attn_prep_decode_kernel<<<dim3(static_cast<unsigned>(nh + 2 * nkv)),
                                 threads, smem, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(qkv), static_cast<const float*>(q_norm),
      static_cast<const float*>(k_norm), static_cast<const float*>(cos_row),
      static_cast<const float*>(sin_row), static_cast<float*>(q_out),
      static_cast<float*>(gate_out), static_cast<int8_t*>(kc),
      static_cast<int8_t*>(vc), static_cast<float*>(ks), static_cast<float*>(vs),
      slot, nh, nkv, hd, rot, eps);
  return cx::finish(e);
}

// Fused linear-attention decode prep: 4-tap conv1d_silu + delta_prologue
// (2 launches -> 1 launch). Only vh % rep == 0 writes back Q/K conv rings.
__device__ __forceinline__ float cx_silu(float x) {
  return x / (1.f + __expf(-x));
}

__device__ __forceinline__ float cx_softplus(float v) {
  return v > 20.f ? v : __logf(1.f + __expf(v));
}

__global__ void conv_delta_prologue_decode_kernel(
    const float* __restrict__ conv_w,
    const float* __restrict__ qkv,
    const float* __restrict__ b,
    const float* __restrict__ a,
    const float* __restrict__ neg_expA,
    const float* __restrict__ dt_bias,
    const float* __restrict__ conv_state_in,
    float* __restrict__ conv_state_out,
    float* __restrict__ q_out,
    float* __restrict__ k_out,
    float* __restrict__ v_out,
    float* __restrict__ beta,
    float* __restrict__ g,
    float qscale, int rep, int nv, int dk, int dv, int kdim, int conv_dim) {
  const int vh = blockIdx.x;
  const int kh = vh / rep;
  const bool owner = ((vh % rep) == 0);
  const int t = threadIdx.x;
  const int nt = blockDim.x;
  (void)conv_dim;

  extern __shared__ float sh[];
  float* red = sh;                   // [nt * 2]
  float* qc = sh + 2 * nt;           // [dk]
  float* kc_s = qc + dk;             // [dk]

  float ssq = 0.f;
  float ssk = 0.f;
  for (int d = t; d < dk; d += nt) {
    const int cq = kh * dk + d;
    const float* sq_in = conv_state_in + static_cast<size_t>(cq) * 3;
    const float* wq = conv_w + static_cast<size_t>(cq) * 4;
    const float xq = qkv[cq];
    const float sq0 = sq_in[0], sq1 = sq_in[1], sq2 = sq_in[2];
    const float yq = cx_silu(fmaf(sq0, wq[0], fmaf(sq1, wq[1], fmaf(sq2, wq[2], xq * wq[3]))));
    if (owner) {
      float* sq_out = conv_state_out + static_cast<size_t>(cq) * 3;
      sq_out[0] = sq1; sq_out[1] = sq2; sq_out[2] = xq;
    }
    qc[d] = yq;
    ssq = fmaf(yq, yq, ssq);

    const int ck = kdim + kh * dk + d;
    const float* sk_in = conv_state_in + static_cast<size_t>(ck) * 3;
    const float* wk = conv_w + static_cast<size_t>(ck) * 4;
    const float xk = qkv[ck];
    const float sk0 = sk_in[0], sk1 = sk_in[1], sk2 = sk_in[2];
    const float yk = cx_silu(fmaf(sk0, wk[0], fmaf(sk1, wk[1], fmaf(sk2, wk[2], xk * wk[3]))));
    if (owner) {
      float* sk_out = conv_state_out + static_cast<size_t>(ck) * 3;
      sk_out[0] = sk1; sk_out[1] = sk2; sk_out[2] = xk;
    }
    kc_s[d] = yk;
    ssk = fmaf(yk, yk, ssk);
  }

  // Dual warp-shuffle block sum for q and k norms.
  const int lane = t & 31;
  const int wid = t >> 5;
  const int nwarps = (nt + 31) >> 5;
  for (int off = 16; off > 0; off >>= 1) {
    ssq += __shfl_down_sync(0xffffffffu, ssq, off);
    ssk += __shfl_down_sync(0xffffffffu, ssk, off);
  }
  if (nwarps == 1) {
    ssq = __shfl_sync(0xffffffffu, ssq, 0);
    ssk = __shfl_sync(0xffffffffu, ssk, 0);
  } else {
    if (lane == 0) { red[wid] = ssq; red[nwarps + wid] = ssk; }
    __syncthreads();
    if (wid == 0) {
      float aq = lane < nwarps ? red[lane] : 0.f;
      float ak = lane < nwarps ? red[nwarps + lane] : 0.f;
      for (int off = 16; off > 0; off >>= 1) {
        aq += __shfl_down_sync(0xffffffffu, aq, off);
        ak += __shfl_down_sync(0xffffffffu, ak, off);
      }
      if (lane == 0) { red[0] = aq; red[nwarps] = ak; }
    }
    __syncthreads();
    ssq = red[0];
    ssk = red[nwarps];
    __syncthreads();
  }

  const float qinv = rsqrtf(ssq + 1e-6f) * qscale;
  const float kinv = rsqrtf(ssk + 1e-6f);
  for (int d = t; d < dk; d += nt) {
    q_out[static_cast<size_t>(vh) * dk + d] = qc[d] * qinv;
    k_out[static_cast<size_t>(vh) * dk + d] = kc_s[d] * kinv;
  }

  // Value channel: unique per block vh, write updated ring to conv_state_out.
  for (int d = t; d < dv; d += nt) {
    const int cv = 2 * kdim + vh * dv + d;
    const float* sv_in = conv_state_in + static_cast<size_t>(cv) * 3;
    float* sv_out = conv_state_out + static_cast<size_t>(cv) * 3;
    const float* wv = conv_w + static_cast<size_t>(cv) * 4;
    const float xv = qkv[cv];
    const float sv0 = sv_in[0], sv1 = sv_in[1], sv2 = sv_in[2];
    const float yv = cx_silu(fmaf(sv0, wv[0], fmaf(sv1, wv[1], fmaf(sv2, wv[2], xv * wv[3]))));
    sv_out[0] = sv1; sv_out[1] = sv2; sv_out[2] = xv;
    v_out[static_cast<size_t>(vh) * dv + d] = yv;
  }

  if (t == 0) {
    beta[vh] = 1.f / (1.f + __expf(-b[vh]));
    g[vh] = neg_expA[vh] * cx_softplus(a[vh] + dt_bias[vh]);
  }
}

extern "C" int coffin_conv_delta_prologue_decode(
    const void* conv_w, const void* qkv, const void* b, const void* a,
    const void* neg_expA, const void* dt_bias,
    const void* conv_state_in, void* conv_state_out,
    void* q_out, void* k_out, void* v_out, void* beta, void* g,
    double qscale, int rep, int nv, int dk, int dv, int kdim, int conv_dim,
    void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!conv_w || !qkv || !b || !a || !neg_expA || !dt_bias ||
      !conv_state_in || !conv_state_out ||
      !q_out || !k_out || !v_out || !beta || !g) {
    return cx::fail(e, "conv_delta_prologue_decode needs non-null pointers");
  }
  if (conv_state_in == conv_state_out) {
    return cx::fail(e, "conv_delta_prologue_decode requires distinct in/out conv_state buffers");
  }
  if (nv <= 0 || dk <= 0 || dv <= 0 || rep <= 0) {
    return cx::fail(e, "conv_delta_prologue_decode bad dims");
  }
  const int threads = rms_threads(dk > dv ? dk : dv);
  const size_t smem = static_cast<size_t>(2 * threads + 2 * dk) * sizeof(float);
  conv_delta_prologue_decode_kernel<<<dim3(static_cast<unsigned>(nv)),
                                      threads, smem,
                                      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(conv_w), static_cast<const float*>(qkv),
      static_cast<const float*>(b), static_cast<const float*>(a),
      static_cast<const float*>(neg_expA), static_cast<const float*>(dt_bias),
      static_cast<const float*>(conv_state_in), static_cast<float*>(conv_state_out),
      static_cast<float*>(q_out), static_cast<float*>(k_out),
      static_cast<float*>(v_out), static_cast<float*>(beta),
      static_cast<float*>(g), static_cast<float>(qscale), rep, nv, dk, dv,
      kdim, conv_dim);
  return cx::finish(e);
}

// 轻量 bf16 转换核：配合 TPR64/128 bf16x GEMV 让 down 与 o_proj 也走快路径。
__global__ void silu_mul_to_bf16_kernel(const float* __restrict__ gate,
                                        const float* __restrict__ up,
                                        uint16_t* __restrict__ out,
                                        long long n) {
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    const float gv = gate[idx];
    const float v = (gv / (1.f + __expf(-gv))) * up[idx];
    out[idx] = CxScalar<uint16_t>::from_float(v);
  }
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ in,
                                   uint16_t* __restrict__ out,
                                   long long n) {
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = CxScalar<uint16_t>::from_float(in[idx]);
}

extern "C" int coffin_silu_mul_to_bf16(const void* gate_f32, const void* up_f32,
                                       void* out_bf16, long long n,
                                       void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!gate_f32 || !up_f32 || !out_bf16) {
    return cx::fail(e, "silu_mul_to_bf16 needs non-null pointers");
  }
  if (n <= 0) return 0;
  const int blocks = static_cast<int>((n + CX_GLUE_THREADS - 1) / CX_GLUE_THREADS);
  silu_mul_to_bf16_kernel<<<dim3(static_cast<unsigned>(blocks)), CX_GLUE_THREADS, 0,
                            reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(gate_f32), static_cast<const float*>(up_f32),
      static_cast<uint16_t*>(out_bf16), n);
  return cx::finish(e);
}

extern "C" int coffin_f32_to_bf16(const void* in_f32, void* out_bf16, long long n,
                                  void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!in_f32 || !out_bf16) {
    return cx::fail(e, "f32_to_bf16 needs non-null pointers");
  }
  if (n <= 0) return 0;
  const int blocks = static_cast<int>((n + CX_GLUE_THREADS - 1) / CX_GLUE_THREADS);
  f32_to_bf16_kernel<<<dim3(static_cast<unsigned>(blocks)), CX_GLUE_THREADS, 0,
                       reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(in_f32), static_cast<uint16_t*>(out_bf16), n);
  return cx::finish(e);
}

__global__ void bf16_to_f16_kernel(const uint16_t* __restrict__ in,
                                   __half* __restrict__ out,
                                   long long n) {
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) {
    out[idx] = __float2half(__uint_as_float(static_cast<unsigned>(in[idx]) << 16));
  }
}

__global__ void f32_to_f16_kernel(const float* __restrict__ in,
                                  __half* __restrict__ out,
                                  long long n) {
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < n) out[idx] = __float2half(fabsf(in[idx]) < 6.103515625e-5f ? 0.f : in[idx]);
}

extern "C" int coffin_bf16_to_f16(const void* in_bf16, void* out_f16, long long n,
                                  void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!in_bf16 || !out_f16) return cx::fail(e, "bf16_to_f16 needs non-null pointers");
  if (n <= 0) return 0;
  const int blocks = static_cast<int>((n + CX_GLUE_THREADS - 1) / CX_GLUE_THREADS);
  bf16_to_f16_kernel<<<dim3(static_cast<unsigned>(blocks)), CX_GLUE_THREADS, 0,
                       reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint16_t*>(in_bf16), static_cast<__half*>(out_f16), n);
  return cx::finish(e);
}

extern "C" int coffin_f32_to_f16(const void* in_f32, void* out_f16, long long n,
                                 void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!in_f32 || !out_f16) return cx::fail(e, "f32_to_f16 needs non-null pointers");
  if (n <= 0) return 0;
  const int blocks = static_cast<int>((n + CX_GLUE_THREADS - 1) / CX_GLUE_THREADS);
  f32_to_f16_kernel<<<dim3(static_cast<unsigned>(blocks)), CX_GLUE_THREADS, 0,
                      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(in_f32), static_cast<__half*>(out_f16), n);
  return cx::finish(e);
}

__global__ void rms_norm_to_f16_kernel(const float* __restrict__ x,
                                       const float* __restrict__ w,
                                       __half* __restrict__ y,
                                       int N, long stride, float eps) {
  extern __shared__ float red[];
  const int row = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(threadIdx.x);
  const float* xr = x + static_cast<size_t>(row) * stride;
  float ss = 0.f;
  for (int i = t; i < N; i += static_cast<int>(blockDim.x)) {
    const float v = xr[i];
    ss = fmaf(v, v, ss);
  }
  const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(N) + eps);
  __half* yr = y + static_cast<size_t>(row) * N;
  for (int i = t; i < N; i += static_cast<int>(blockDim.x)) {
    const float v = xr[i] * inv * w[i];
    yr[i] = __float2half(fabsf(v) < 6.103515625e-5f ? 0.f : v);
  }
}

__global__ void add_rms_norm_to_f16_kernel(const float* __restrict__ add,
                                           float* __restrict__ x,
                                           const float* __restrict__ w,
                                           __half* __restrict__ y,
                                           int N, long stride, float eps) {
  extern __shared__ float red[];
  const int row = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(threadIdx.x);
  const float* ar = add + static_cast<size_t>(row) * stride;
  float* xr = x + static_cast<size_t>(row) * stride;
  float ss = 0.f;
  for (int i = t; i < N; i += static_cast<int>(blockDim.x)) {
    const float sum = xr[i] + ar[i];
    xr[i] = sum;
    ss = fmaf(sum, sum, ss);
  }
  const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(N) + eps);
  __half* yr = y + static_cast<size_t>(row) * N;
  for (int i = t; i < N; i += static_cast<int>(blockDim.x)) {
    const float v = xr[i] * inv * w[i];
    yr[i] = __float2half(fabsf(v) < 6.103515625e-5f ? 0.f : v);
  }
}

extern "C" int coffin_rms_norm_to_f16(const void* xp, const void* wp, void* y_f16,
                                      int m, int n, long long pitch, float eps,
                                      void* stream, char* errbuf, int errlen) {
  const cx::Err e{errbuf, errlen};
  if (!xp || !wp || !y_f16) return cx::fail(e, "rms_norm_to_f16 needs non-null pointers");
  if (m <= 0 || n <= 0) return cx::fail(e, "rms_norm_to_f16 bad dims m=%d n=%d", m, n);
  const int threads = rms_threads(n);
  rms_norm_to_f16_kernel<<<dim3(static_cast<unsigned>(m)), threads,
                           static_cast<size_t>(threads) * sizeof(float),
                           reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(xp), static_cast<const float*>(wp),
      static_cast<__half*>(y_f16), n, static_cast<long>(pitch), eps);
  return cx::finish(e);
}

extern "C" int coffin_add_rms_norm_to_f16(const void* addp, void* xp, const void* wp,
                                          void* y_f16, int m, int n, long long pitch,
                                          float eps, void* stream, char* errbuf, int errlen) {
  const cx::Err e{errbuf, errlen};
  if (!addp || !xp || !wp || !y_f16) {
    return cx::fail(e, "add_rms_norm_to_f16 needs non-null pointers");
  }
  if (m <= 0 || n <= 0) return cx::fail(e, "add_rms_norm_to_f16 bad dims m=%d n=%d", m, n);
  const int threads = rms_threads(n);
  add_rms_norm_to_f16_kernel<<<dim3(static_cast<unsigned>(m)), threads,
                               static_cast<size_t>(threads) * sizeof(float),
                               reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(addp), static_cast<float*>(xp),
      static_cast<const float*>(wp), static_cast<__half*>(y_f16),
      n, static_cast<long>(pitch), eps);
  return cx::finish(e);
}

// 初始化时将 gate_up [gate(I,K); up(I,K)] 重排为交错布局 [g0, u0, g1, u1, ...]（仅跑一次）。
__global__ void interleave_gu_i8_kernel(const int8_t* __restrict__ w_src,
                                        const float* __restrict__ s_src,
                                        int8_t* __restrict__ w_dst,
                                        float* __restrict__ s_dst,
                                        long long I, long long K) {
  const long long pair = static_cast<long long>(blockIdx.x);
  if (pair >= I) return;
  const int8_t* gs = w_src + pair * K;
  const int8_t* us = w_src + (pair + I) * K;
  int8_t* gd = w_dst + (2 * pair) * K;
  int8_t* ud = gd + K;
  const long long k4 = K >> 2;
  if ((K & 3) == 0 && (reinterpret_cast<uintptr_t>(w_src) & 3u) == 0 &&
      (reinterpret_cast<uintptr_t>(w_dst) & 3u) == 0) {
    const int* gs4 = reinterpret_cast<const int*>(gs);
    const int* us4 = reinterpret_cast<const int*>(us);
    int* gd4 = reinterpret_cast<int*>(gd);
    int* ud4 = reinterpret_cast<int*>(ud);
    for (long long c = threadIdx.x; c < k4; c += blockDim.x) {
      gd4[c] = gs4[c];
      ud4[c] = us4[c];
    }
  } else {
    for (long long c = threadIdx.x; c < K; c += blockDim.x) {
      gd[c] = gs[c];
      ud[c] = us[c];
    }
  }
  if (threadIdx.x == 0) {
    s_dst[2 * pair] = s_src[pair];
    s_dst[2 * pair + 1] = s_src[pair + I];
  }
}

extern "C" int coffin_interleave_gu_i8(const void* w_src, const void* s_src,
                                       void* w_dst, void* s_dst,
                                       long long I, long long K,
                                       void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!w_src || !s_src || !w_dst || !s_dst) {
    return cx::fail(e, "interleave_gu_i8 needs non-null pointers");
  }
  if (I <= 0 || K <= 0) return 0;
  interleave_gu_i8_kernel<<<dim3(static_cast<unsigned>(I)), CX_GLUE_THREADS, 0,
                            reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const int8_t*>(w_src), static_cast<const float*>(s_src),
      static_cast<int8_t*>(w_dst), static_cast<float*>(s_dst), I, K);
  return cx::finish(e);
}

// libcublas FP16 StridedBatched prefill 注意力辅助核（BI-V100 cx4b17 实测 10.7x）：
//   * T=521:  37.9 -> 5.1 ms / 8 层
//   * T=2041: 507.0 -> 47.6 ms / 8 层
__global__ void attn_prefill_pack_f16_kernel(
    const float* __restrict__ q_f32,
    const int8_t* __restrict__ kc_i8,
    const int8_t* __restrict__ vc_i8,
    const float* __restrict__ ks_f32,
    const float* __restrict__ vs_f32,
    const int64_t* __restrict__ slots,
    __half* __restrict__ q_f16,
    __half* __restrict__ k_f16,
    __half* __restrict__ v_f16,
    int T, int nh, int nkv, int hd) {
  const int b = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  if (row >= T) return;
  const int t = static_cast<int>(threadIdx.x);
  const int nt = static_cast<int>(blockDim.x);
  if (b < nh) {
    const float* src = q_f32 + (static_cast<size_t>(row) * nh + b) * hd;
    __half* dst = q_f16 + (static_cast<size_t>(b) * T + row) * hd;
    for (int d = t; d < hd; d += nt) dst[d] = __float2half(src[d]);
  } else if (b < nh + nkv) {
    const int kh = b - nh;
    const size_t rid = static_cast<size_t>(slots[row]) * nkv + kh;
    const float sc = ks_f32[rid];
    const int8_t* src = kc_i8 + rid * hd;
    __half* dst = k_f16 + (static_cast<size_t>(kh) * T + row) * hd;
    for (int d = t; d < hd; d += nt) dst[d] = __float2half(static_cast<float>(src[d]) * sc);
  } else if (b < nh + 2 * nkv) {
    const int kh = b - nh - nkv;
    const size_t rid = static_cast<size_t>(slots[row]) * nkv + kh;
    const float sc = vs_f32[rid];
    const int8_t* src = vc_i8 + rid * hd;
    __half* dst = v_f16 + (static_cast<size_t>(kh) * T + row) * hd;
    for (int d = t; d < hd; d += nt) dst[d] = __float2half(static_cast<float>(src[d]) * sc);
  }
}

// QK^T 已在 libcublas 中乘过 alpha = scale，此处直接因果 softmax 避免 FP16 溢出。
__global__ void softmax_causal_f16_kernel(__half* __restrict__ sc, int T, int q_off) {
  const int b = static_cast<int>(blockIdx.y);
  const int r = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(threadIdx.x);
  const int qpos = q_off + r;
  __half* row = sc + (static_cast<size_t>(b) * static_cast<size_t>(gridDim.x) + r) * T;
  __shared__ float red[32];
  const int lane = t & 31;
  const int wid = t >> 5;
  const int nw = static_cast<int>(blockDim.x) >> 5;
  const int lim = (qpos + 1 < T) ? (qpos + 1) : T;

  float lmax = -1e30f;
  for (int c = t; c < lim; c += static_cast<int>(blockDim.x)) {
    lmax = fmaxf(lmax, __half2float(row[c]));
  }
  for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_down_sync(0xffffffffu, lmax, o));
  if (lane == 0) red[wid] = lmax;
  __syncthreads();
  if (wid == 0) {
    float v = lane < nw ? red[lane] : -1e30f;
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    if (lane == 0) red[0] = v;
  }
  __syncthreads();
  const float mx = red[0];

  float lsum = 0.f;
  for (int c = t; c < T; c += static_cast<int>(blockDim.x)) {
    if (c < lim) {
      const float e = __expf(__half2float(row[c]) - mx);
      row[c] = __float2half(e);
      lsum += e;
    } else {
      row[c] = __float2half(0.f);
    }
  }
  for (int o = 16; o > 0; o >>= 1) lsum += __shfl_down_sync(0xffffffffu, lsum, o);
  if (lane == 0) red[wid] = lsum;
  __syncthreads();
  if (wid == 0) {
    float v = lane < nw ? red[lane] : 0.f;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (lane == 0) red[0] = v > 0.f ? 1.f / v : 0.f;
  }
  __syncthreads();
  const float inv = red[0];
  for (int c = t; c < lim; c += static_cast<int>(blockDim.x)) {
    row[c] = __float2half(__half2float(row[c]) * inv);
  }
}

__global__ void attn_prefill_unpack_gate_f16_kernel(
    const __half* __restrict__ o_f16,
    const float* __restrict__ gate_f32,
    float* __restrict__ out_f32,
    int T, int nh, int hd) {
  const int h = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  if (row >= T) return;
  const __half* src = o_f16 + (static_cast<size_t>(h) * T + row) * hd;
  const float* gp = gate_f32 + (static_cast<size_t>(row) * nh + h) * hd;
  float* dst = out_f32 + (static_cast<size_t>(row) * nh + h) * hd;
  for (int d = static_cast<int>(threadIdx.x); d < hd; d += static_cast<int>(blockDim.x)) {
    const float gv = gp[d];
    dst[d] = __half2float(src[d]) * (1.f / (1.f + __expf(-gv)));
  }
}

extern "C" int coffin_attn_prefill_pack_f16(const void* q_f32, const void* kc_i8,
                                            const void* vc_i8, const void* ks_f32,
                                            const void* vs_f32, const void* slots_i64,
                                            void* q_f16, void* k_f16, void* v_f16,
                                            int T, int nh, int nkv, int hd,
                                            void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!q_f32 || !kc_i8 || !vc_i8 || !ks_f32 || !vs_f32 || !slots_i64 ||
      !q_f16 || !k_f16 || !v_f16) {
    return cx::fail(e, "attn_prefill_pack_f16 needs non-null pointers");
  }
  if (T <= 0 || nh <= 0 || nkv <= 0 || hd <= 0) return 0;
  const int threads = rms_threads(hd);
  const dim3 grid(static_cast<unsigned>(nh + 2 * nkv), static_cast<unsigned>(T));
  attn_prefill_pack_f16_kernel<<<grid, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(q_f32), static_cast<const int8_t*>(kc_i8),
      static_cast<const int8_t*>(vc_i8), static_cast<const float*>(ks_f32),
      static_cast<const float*>(vs_f32), static_cast<const int64_t*>(slots_i64),
      static_cast<__half*>(q_f16), static_cast<__half*>(k_f16),
      static_cast<__half*>(v_f16), T, nh, nkv, hd);
  return cx::finish(e);
}

extern "C" int coffin_softmax_causal_f16(void* sc_f16, int batch, int T, int q_off,
                                         void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!sc_f16) return cx::fail(e, "softmax_causal_f16 needs non-null sc_f16");
  if (batch <= 0 || T <= 0) return 0;
  const dim3 grid(static_cast<unsigned>(T), static_cast<unsigned>(batch));
  softmax_causal_f16_kernel<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__half*>(sc_f16), T, q_off);
  return cx::finish(e);
}

extern "C" int coffin_attn_prefill_unpack_gate_f16(const void* o_f16,
                                                   const void* gate_f32,
                                                   void* out_f32,
                                                   int T, int nh, int hd,
                                                   void* stream, char* err,
                                                   int errlen) {
  const cx::Err e{err, errlen};
  if (!o_f16 || !gate_f32 || !out_f32) {
    return cx::fail(e, "attn_prefill_unpack_gate_f16 needs non-null pointers");
  }
  if (T <= 0 || nh <= 0 || hd <= 0) return 0;
  const int threads = rms_threads(hd);
  const dim3 grid(static_cast<unsigned>(nh), static_cast<unsigned>(T));
  attn_prefill_unpack_gate_f16_kernel<<<grid, threads, 0,
                                        reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const __half*>(o_f16), static_cast<const float*>(gate_f32),
      static_cast<float*>(out_f32), T, nh, hd);
  return cx::finish(e);
}

// Fused full-attention prefill prep (7 launches -> 1 launch):
//   split_qg + qk_norm + partial RoPE + kv_quant(k/v) + kv_write_paged + pack_f16.
//   与分步路径逐比特对齐：k_f16/v_f16 写入反量化后的 int8 值，确保和 decode 池一致。
__global__ void full_attn_prep_prefill_f16_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    float* __restrict__ gate_out,
    __half* __restrict__ q_f16,
    __half* __restrict__ k_f16,
    __half* __restrict__ v_f16,
    int8_t* __restrict__ kc,
    int8_t* __restrict__ vc,
    float* __restrict__ ks,
    float* __restrict__ vs,
    const int64_t* __restrict__ slots,
    int T, int nh, int nkv, int hd, int rot, float eps) {
  const int b = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  if (row >= T) return;
  const int t = static_cast<int>(threadIdx.x);
  const int nt = static_cast<int>(blockDim.x);
  const int qg_n = nh * 2 * hd;
  const int kv_n = nkv * hd;
  const int total_in = qg_n + 2 * kv_n;
  const int rot_half = rot >> 1;
  const float* qkv_r = qkv + static_cast<size_t>(row) * total_in;
  const float* cos_r = cos_tbl + static_cast<size_t>(row) * rot;
  const float* sin_r = sin_tbl + static_cast<size_t>(row) * rot;

  extern __shared__ float smem[];
  float* buf = smem;       // [hd]
  float* red = smem + hd;  // [nt]

  if (b < nh) {
    const float* q_src = qkv_r + static_cast<size_t>(b) * 2 * hd;
    const float* g_src = q_src + hd;
    float* g_dst = gate_out + (static_cast<size_t>(row) * nh + b) * hd;
    float ss = 0.f;
    for (int d = t; d < hd; d += nt) {
      const float v = q_src[d];
      buf[d] = v;
      ss = fmaf(v, v, ss);
      g_dst[d] = g_src[d];
    }
    const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(hd) + eps);
    for (int d = t; d < hd; d += nt) buf[d] = buf[d] * inv * q_norm[d];
    __syncthreads();
    __half* q_dst = q_f16 + (static_cast<size_t>(b) * T + row) * hd;
    for (int d = t; d < hd; d += nt) {
      float rv;
      if (d < rot) {
        const int pair = d < rot_half ? d + rot_half : d - rot_half;
        const float sign = (pair >= rot_half) ? -1.f : 1.f;
        rv = buf[d] * cos_r[d] + sign * buf[pair] * sin_r[d];
      } else {
        rv = buf[d];
      }
      q_dst[d] = __float2half(rv);
    }
  } else if (b < nh + nkv) {
    const int kh = b - nh;
    const float* k_src = qkv_r + qg_n + static_cast<size_t>(kh) * hd;
    float ss = 0.f;
    for (int d = t; d < hd; d += nt) {
      const float v = k_src[d];
      buf[d] = v;
      ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(hd) + eps);
    for (int d = t; d < hd; d += nt) buf[d] = buf[d] * inv * k_norm[d];
    __syncthreads();
    float* rot_buf = smem + hd + nt;  // [hd]
    float amax = 0.f;
    for (int d = t; d < hd; d += nt) {
      float rv;
      if (d < rot) {
        const int pair = d < rot_half ? d + rot_half : d - rot_half;
        const float sign = (pair >= rot_half) ? -1.f : 1.f;
        rv = buf[d] * cos_r[d] + sign * buf[pair] * sin_r[d];
      } else {
        rv = buf[d];
      }
      rot_buf[d] = rv;
      amax = fmaxf(amax, fabsf(rv));
    }
    amax = block_reduce(amax, red, true);
    const float sc = fmaxf(amax, 1e-5f) / 127.0f;
    const float inv_sc = 1.0f / sc;
    const size_t rid = static_cast<size_t>(slots[row]) * nkv + kh;
    int8_t* dst_i8 = kc + rid * hd;
    __half* dst_h = k_f16 + (static_cast<size_t>(kh) * T + row) * hd;
    for (int d = t; d < hd; d += nt) {
      int q = __float2int_rn(rot_buf[d] * inv_sc);
      if (q > 127) q = 127;
      if (q < -127) q = -127;
      dst_i8[d] = static_cast<int8_t>(q);
      dst_h[d] = __float2half(static_cast<float>(q) * sc);
    }
    if (t == 0) ks[rid] = sc;
  } else if (b < nh + 2 * nkv) {
    const int kh = b - nh - nkv;
    const float* v_src = qkv_r + qg_n + kv_n + static_cast<size_t>(kh) * hd;
    float amax = 0.f;
    for (int d = t; d < hd; d += nt) {
      const float v = v_src[d];
      buf[d] = v;
      amax = fmaxf(amax, fabsf(v));
    }
    amax = block_reduce(amax, red, true);
    const float sc = fmaxf(amax, 1e-5f) / 127.0f;
    const float inv_sc = 1.0f / sc;
    const size_t rid = static_cast<size_t>(slots[row]) * nkv + kh;
    int8_t* dst_i8 = vc + rid * hd;
    __half* dst_h = v_f16 + (static_cast<size_t>(kh) * T + row) * hd;
    for (int d = t; d < hd; d += nt) {
      int q = __float2int_rn(buf[d] * inv_sc);
      if (q > 127) q = 127;
      if (q < -127) q = -127;
      dst_i8[d] = static_cast<int8_t>(q);
      dst_h[d] = __float2half(static_cast<float>(q) * sc);
    }
    if (t == 0) vs[rid] = sc;
  }
}

extern "C" int coffin_full_attn_prep_prefill_f16(
    const void* qkv, const void* q_norm, const void* k_norm,
    const void* cos_tbl, const void* sin_tbl,
    void* gate_out, void* q_f16, void* k_f16, void* v_f16,
    void* kc, void* vc, void* ks, void* vs,
    const void* slots_i64, int T, int nh, int nkv, int hd, int rot,
    float eps, void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!qkv || !q_norm || !k_norm || !cos_tbl || !sin_tbl || !gate_out ||
      !q_f16 || !k_f16 || !v_f16 || !kc || !vc || !ks || !vs || !slots_i64) {
    return cx::fail(e, "full_attn_prep_prefill_f16 needs non-null pointers");
  }
  if (T <= 0 || nh <= 0 || nkv <= 0 || hd <= 0 || rot <= 0 || rot > hd || (rot & 1) != 0) {
    return cx::fail(e, "full_attn_prep_prefill_f16 bad dims");
  }
  const int threads = rms_threads(hd);
  const size_t smem = static_cast<size_t>(2 * hd + threads) * sizeof(float);
  const dim3 grid(static_cast<unsigned>(nh + 2 * nkv), static_cast<unsigned>(T));
  full_attn_prep_prefill_f16_kernel<<<grid, threads, smem,
                                      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(qkv), static_cast<const float*>(q_norm),
      static_cast<const float*>(k_norm), static_cast<const float*>(cos_tbl),
      static_cast<const float*>(sin_tbl), static_cast<float*>(gate_out),
      static_cast<__half*>(q_f16), static_cast<__half*>(k_f16),
      static_cast<__half*>(v_f16), static_cast<int8_t*>(kc),
      static_cast<int8_t*>(vc), static_cast<float*>(ks),
      static_cast<float*>(vs), static_cast<const int64_t*>(slots_i64),
      T, nh, nkv, hd, rot, eps);
  return cx::finish(e);
}

// C=128 Block-Schur Tensor Core WY GDN 预填充核（BI-V100 atgp4c 实测）：
//   * 相对 C=64，纯 libcublas GEMM 48.25 -> 43.07 ms/24L（-5.18 ms）
//   * 串行扫描迭代减半 (NC: 32 -> 16)，S_all 读写流量减半 (805 -> 402 MB)
//   * mask_inv16 短路 diff < -17.f（FP16 下恒为 0），跳过 >80% __expf 计算
//   * 保留 fast_exp 保护 (Gs[clen-1] > -40)，避免强衰减下 exp(-G) FP32 溢出
namespace {

constexpr int WY_C = 128;
constexpr int WY_D = 128;

__global__ void gdn_wy_prologue_pack_f16_kernel(
    const float* __restrict__ conv_out,
    const float* __restrict__ b_in,
    const float* __restrict__ a_in,
    const float* __restrict__ neg_expA,
    const float* __restrict__ dt_bias,
    __half* __restrict__ Qh,
    __half* __restrict__ Kh,
    __half* __restrict__ Vb,
    __half* __restrict__ QGh,
    float* __restrict__ G_out,
    float* __restrict__ gl_out,
    float* __restrict__ egl_out,
    float* __restrict__ beta_out,
    float* __restrict__ beg_out,
    float qscale, int T, int rep, int H, int kdim, int conv_dim, int ba_stride, int NC) {
  const int h = static_cast<int>(blockIdx.x);
  const int cid = static_cast<int>(blockIdx.y);
  const int t0 = cid * WY_C;
  const int kh = h / rep;
  const int clen = min(WY_C, T - t0);
  const int tid = static_cast<int>(threadIdx.x);
  const float neA = neg_expA[h];
  const float dtb = dt_bias[h];

  __shared__ float Gs[WY_C], eg_s[WY_C], Bs[WY_C];
  if (tid < WY_C) {
    float gv = 0.f, bv = 0.f;
    if (tid < clen) {
      const size_t ib = static_cast<size_t>(t0 + tid) * ba_stride + h;
      bv = 1.f / (1.f + __expf(-b_in[ib]));
      gv = neA * cx_softplus(a_in[ib] + dtb);
    }
    Bs[tid] = bv;
    Gs[tid] = gv;
  }
  __syncthreads();
  // Fast 4-warp inclusive scan over WY_C=128 (2 syncs!).
  if (tid < WY_C) {
    const int l = tid & 31;
    const int w = tid >> 5;
    float v = Gs[tid];
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
      const float n = __shfl_up_sync(0xffffffffu, v, off);
      if (l >= off) v += n;
    }
    Gs[tid] = v;
    if (l == 31) eg_s[w] = v;
  }
  __syncthreads();
  if (tid < WY_C) {
    const int w = tid >> 5;
    if (w > 0) {
      float pref = 0.f;
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        if (q < w) pref += eg_s[q];
      }
      Gs[tid] += pref;
    }
  }
  __syncthreads();
  const float Gl = Gs[clen - 1];
  if (tid < WY_C) {
    const float gi = Gs[tid];
    const size_t goff = (static_cast<size_t>(h) * NC + cid) * WY_C + tid;
    const float eg = __expf(gi);
    G_out[goff] = gi;
    eg_s[tid] = eg;
    egl_out[goff] = (tid < clen) ? __expf(Gl - gi) : 0.f;
    beta_out[goff] = Bs[tid];
    beg_out[goff] = Bs[tid] * eg;
    if (tid == 0) gl_out[static_cast<size_t>(h) * NC + cid] = __expf(Gl);
  }
  __syncthreads();

  constexpr int RPT = WY_D / 32;
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int nw = static_cast<int>(blockDim.x) >> 5;
  const size_t base = (static_cast<size_t>(h) * NC + cid) * WY_C * WY_D;
  for (int i = wid; i < WY_C; i += nw) {
    const size_t dst = base + static_cast<size_t>(i) * WY_D;
    if (i < clen) {
      const float* row = conv_out + static_cast<size_t>(t0 + i) * conv_dim;
      const float* qr = row + kh * WY_D;
      const float* kr = row + kdim + kh * WY_D;
      const float* vr = row + 2 * kdim + h * WY_D;
      float qv[RPT], kv[RPT], vv[RPT];
      float ssq = 0.f, ssk = 0.f;
#pragma unroll
      for (int r = 0; r < RPT; ++r) {
        const int d = lane + r * 32;
        qv[r] = qr[d]; kv[r] = kr[d]; vv[r] = vr[d];
        ssq = fmaf(qv[r], qv[r], ssq);
        ssk = fmaf(kv[r], kv[r], ssk);
      }
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        ssq += __shfl_xor_sync(0xffffffffu, ssq, o);
        ssk += __shfl_xor_sync(0xffffffffu, ssk, o);
      }
      const float qinv = rsqrtf(ssq + 1e-6f) * qscale;
      const float kinv = rsqrtf(ssk + 1e-6f);
      const float bv = Bs[i];
      const float qg = qinv * eg_s[i];
#pragma unroll
      for (int r = 0; r < RPT; ++r) {
        const int d = lane + r * 32;
        Qh[dst + d] = __float2half(qv[r] * qinv);
        QGh[dst + d] = __float2half(qv[r] * qg);
        Kh[dst + d] = __float2half(kv[r] * kinv);
        Vb[dst + d] = __float2half(vv[r] * bv);
      }
    } else {
      const __half z = __float2half(0.f);
#pragma unroll
      for (int r = 0; r < RPT; ++r) {
        const int d = lane + r * 32;
        Qh[dst + d] = z; QGh[dst + d] = z; Kh[dst + d] = z; Vb[dst + d] = z;
      }
    }
  }
}

__global__ void gdn_wy_mask_inv16_f16_kernel(__half* __restrict__ KK_A,
                                             __half* __restrict__ QK,
                                             const float* __restrict__ beta_c,
                                             const float* __restrict__ G_in,
                                             int T, int H, int NC) {
  constexpr int NB16 = WY_C / 16;
  const int h = static_cast<int>(blockIdx.x);
  const int cid = static_cast<int>(blockIdx.y);
  const int t0 = cid * WY_C;
  const int clen = min(WY_C, T - t0);
  const int tid = static_cast<int>(threadIdx.x);
  const int nt = static_cast<int>(blockDim.x);
  __shared__ float Gs[WY_C], Bs[WY_C], Eg[WY_C], InvEg[WY_C];
  if (tid < WY_C) {
    const size_t goff = (static_cast<size_t>(h) * NC + cid) * WY_C + tid;
    const float gi = G_in[goff];
    Gs[tid] = gi;
    Bs[tid] = beta_c[goff];
    Eg[tid] = __expf(gi);
    InvEg[tid] = __expf(-gi);
  }
  __syncthreads();
  const bool fast_exp = (clen > 0 && Gs[clen - 1] > -40.f && Gs[0] < 40.f);
  const size_t off = (static_cast<size_t>(h) * NC + cid) * WY_C * WY_C;
  for (int idx = tid; idx < WY_C * WY_C; idx += nt) {
    const int i = idx / WY_C;
    const int j = idx & (WY_C - 1);
    if (j <= i && i < clen) {
      const float diff = Gs[i] - Gs[j];
      // exp(-17) < 5.96e-8 (smallest FP16 subnormal): exact 0.0 in FP16!
      if (diff < -17.f) {
        KK_A[off + idx] = __float2half(0.f);
        QK[off + idx] = __float2half(0.f);
      } else {
        // exp(G[i] - G[j]) = exp(G[i]) * exp(-G[j]) when bounded (no overflow).
        const float gam = fast_exp ? (Eg[i] * InvEg[j]) : __expf(diff);
        KK_A[off + idx] = __float2half((j < i) ? (Bs[i] * gam * __half2float(KK_A[off + idx])) : 1.f);
        QK[off + idx] = __float2half(gam * __half2float(QK[off + idx]));
      }
    } else {
      KK_A[off + idx] = __float2half((i == j) ? 1.f : 0.f);
      QK[off + idx] = __float2half(0.f);
    }
  }
  __syncthreads();
  const int wid = tid >> 5;
  const int lane = tid & 31;
  __shared__ float D16[NB16 * 256];
  for (int b = wid; b < NB16; b += (nt >> 5)) {
    float* blk = D16 + b * 256;
    const int r0 = b * 16;
    for (int idx = lane; idx < 256; idx += 32) {
      const int li = idx >> 4;
      const int lj = idx & 15;
      blk[idx] = __half2float(KK_A[off + (r0 + li) * WY_C + (r0 + lj)]);
    }
    __syncwarp();
    if (lane < 16) {
      const int j = lane;
      for (int i = 1; i < 16; ++i) {
        if (j < i) {
          float sum = blk[i * 16 + j];
          for (int p = j + 1; p < i; ++p) sum = fmaf(blk[i * 16 + p], blk[p * 16 + j], sum);
          blk[i * 16 + j] = -sum;
        }
        __syncwarp();
      }
    } else {
      for (int i = 1; i < 16; ++i) __syncwarp();
    }
    for (int idx = lane; idx < 256; idx += 32) {
      const int li = idx >> 4;
      const int lj = idx & 15;
      if (lj < li) KK_A[off + (r0 + li) * WY_C + (r0 + lj)] = __float2half(blk[idx]);
    }
  }
}

__global__ void gdn_wy_merge16_f16_kernel(__half* __restrict__ A, int H, int NC) {
  constexpr int K = 16;
  constexpr int NB = WY_C / (2 * K);
  const int h = static_cast<int>(blockIdx.x);
  const int cid = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int nt = static_cast<int>(blockDim.x);
  const size_t off = (static_cast<size_t>(h) * NC + cid) * WY_C * WY_C;
  __shared__ float sh[NB * K * K];
  for (int idx = tid; idx < NB * K * K; idx += nt) {
    const int b = idx / (K * K);
    const int rem = idx - b * (K * K);
    const int li = rem / K;
    const int lj = rem - li * K;
    const int r0 = b * (2 * K) + K;
    const int c0 = b * (2 * K);
    float s = 0.f;
    for (int p = 0; p <= li; ++p) {
      s = fmaf(__half2float(A[off + (r0 + li) * WY_C + (r0 + p)]),
               __half2float(A[off + (r0 + p) * WY_C + (c0 + lj)]), s);
    }
    sh[idx] = -s;
  }
  __syncthreads();
  for (int idx = tid; idx < NB * K * K; idx += nt) {
    const int b = idx / (K * K);
    const int rem = idx - b * (K * K);
    const int li = rem / K;
    const int lj = rem - li * K;
    const int r0 = b * (2 * K) + K;
    const int c0 = b * (2 * K);
    float s = 0.f;
    for (int p = lj; p < K; ++p) {
      s = fmaf(sh[b * (K * K) + li * K + p],
               __half2float(A[off + (c0 + p) * WY_C + (c0 + lj)]), s);
    }
    A[off + (r0 + li) * WY_C + (c0 + lj)] = __float2half(s);
  }
}

__global__ void gdn_wy_scale_a_cols_f16_kernel(const __half* __restrict__ A,
                                               __half* __restrict__ Aw,
                                               const float* __restrict__ beg,
                                               int H, int NC) {
  const int h = static_cast<int>(blockIdx.x);
  const int cid = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(threadIdx.x);
  const int nt = static_cast<int>(blockDim.x);
  __shared__ float begs[WY_C];
  if (tid < WY_C) begs[tid] = beg[(static_cast<size_t>(h) * NC + cid) * WY_C + tid];
  __syncthreads();
  const size_t off = (static_cast<size_t>(h) * NC + cid) * WY_C * WY_C;
  const __half2* A2 = reinterpret_cast<const __half2*>(A + off);
  __half2* Aw2 = reinterpret_cast<__half2*>(Aw + off);
  for (int idx = tid; idx < (WY_C * WY_C) / 2; idx += nt) {
    const float2 av = __half22float2(A2[idx]);
    const int j0 = (idx << 1) & (WY_C - 1);
    Aw2[idx] = __floats2half2_rn(av.x * begs[j0], av.y * begs[j0 + 1]);
  }
}

__global__ void gdn_wy_scan_prep_f16_kernel(const __half* __restrict__ Uh,
                                            __half* __restrict__ Us,
                                            __half* __restrict__ S,
                                            __half* __restrict__ S_all,
                                            const float* __restrict__ gl,
                                            const float* __restrict__ egl,
                                            int cid, int H, int NC) {
  const int h = static_cast<int>(blockIdx.y);
  const int tid = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  const int nthreads = static_cast<int>(gridDim.x * blockDim.x);
  const float d = gl[static_cast<size_t>(h) * NC + cid];
  const float* egl_r = egl + (static_cast<size_t>(h) * NC + cid) * WY_C;
  const __half2* u_src = reinterpret_cast<const __half2*>(
      Uh + (static_cast<size_t>(h) * NC + cid) * WY_C * WY_D);
  __half2* u_dst = reinterpret_cast<__half2*>(
      Us + static_cast<size_t>(h) * WY_C * WY_D);
  for (int idx = tid; idx < (WY_C * WY_D) / 2; idx += nthreads) {
    const float2 uv = __half22float2(u_src[idx]);
    const float eg = egl_r[idx / (WY_D / 2)];
    u_dst[idx] = __floats2half2_rn(uv.x * eg, uv.y * eg);
  }
  __half2* s_ptr = reinterpret_cast<__half2*>(S + static_cast<size_t>(h) * WY_D * WY_D);
  __half2* sa_ptr = reinterpret_cast<__half2*>(
      S_all + (static_cast<size_t>(h) * NC + cid) * WY_D * WY_D);
  for (int idx = tid; idx < (WY_D * WY_D) / 2; idx += nthreads) {
    const __half2 v = s_ptr[idx];
    sa_ptr[idx] = v;
    const float2 fv = __half22float2(v);
    s_ptr[idx] = __floats2half2_rn(fv.x * d, fv.y * d);
  }
}

__global__ void gdn_wy_load_st_f16_kernel(const float* __restrict__ st,
                                          __half* __restrict__ Sh, int n) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) Sh[i] = __float2half(st[i]);
}

__global__ void gdn_wy_store_st_f16_kernel(const __half* __restrict__ Sh,
                                           float* __restrict__ st, int n) {
  const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
  if (i < n) st[i] = __half2float(Sh[i]);
}

// 预填充融合 RMSNorm + int8 激活量化（消除 nxd/mid/gt_d 中间 fp32 写回与重读）。
__global__ void rms_norm_quant_i8_kernel(const float* __restrict__ x,
                                         const float* __restrict__ w,
                                         int8_t* __restrict__ out_q,
                                         float* __restrict__ out_s,
                                         int n, long long pitch, float eps) {
  extern __shared__ float smem[];
  float* buf = smem;       // [n]
  float* red = smem + n;   // [32]
  const int row = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(threadIdx.x);
  const int nt = static_cast<int>(blockDim.x);
  const int lane = t & 31;
  const int wid = t >> 5;
  const int nw = nt >> 5;
  const float* xr = x + static_cast<size_t>(row) * pitch;

  float ss = 0.f;
  for (int i = t; i < n; i += nt) {
    const float v = xr[i];
    buf[i] = v;
    ss = fmaf(v, v, ss);
  }
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
  if (lane == 0) red[wid] = ss;
  __syncthreads();
  if (wid == 0) {
    float s = lane < nw ? red[lane] : 0.f;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) red[0] = rsqrtf(s / static_cast<float>(n) + eps);
  }
  __syncthreads();
  const float inv = red[0];

  float amax = 0.f;
  for (int i = t; i < n; i += nt) {
    const float y = buf[i] * inv * w[i];
    buf[i] = y;
    amax = fmaxf(amax, fabsf(y));
  }
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
  if (lane == 0) red[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float s = lane < nw ? red[lane] : 0.f;
    for (int o = 16; o > 0; o >>= 1) s = fmaxf(s, __shfl_down_sync(0xffffffffu, s, o));
    if (lane == 0) red[0] = fmaxf(s, 1e-5f) / 127.0f;
  }
  __syncthreads();
  const float sc = red[0];
  const float inv_sc = 1.0f / sc;
  if (t == 0) out_s[row] = sc;
  int8_t* qr = out_q + static_cast<size_t>(row) * n;
  for (int i = t; i < n; i += nt) {
    int q = __float2int_rn(buf[i] * inv_sc);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    qr[i] = static_cast<int8_t>(q);
  }
}

__global__ void add_rms_norm_quant_i8_kernel(const float* __restrict__ add,
                                             float* __restrict__ x,
                                             const float* __restrict__ w,
                                             int8_t* __restrict__ out_q,
                                             float* __restrict__ out_s,
                                             int n, long long pitch, float eps) {
  extern __shared__ float smem[];
  float* buf = smem;       // [n]
  float* red = smem + n;   // [32]
  const int row = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(threadIdx.x);
  const int nt = static_cast<int>(blockDim.x);
  const int lane = t & 31;
  const int wid = t >> 5;
  const int nw = nt >> 5;
  const float* ar = add + static_cast<size_t>(row) * pitch;
  float* xr = x + static_cast<size_t>(row) * pitch;

  float ss = 0.f;
  for (int i = t; i < n; i += nt) {
    const float sum = xr[i] + ar[i];
    xr[i] = sum;
    buf[i] = sum;
    ss = fmaf(sum, sum, ss);
  }
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_down_sync(0xffffffffu, ss, o);
  if (lane == 0) red[wid] = ss;
  __syncthreads();
  if (wid == 0) {
    float s = lane < nw ? red[lane] : 0.f;
    for (int o = 16; o > 0; o >>= 1) s += __shfl_down_sync(0xffffffffu, s, o);
    if (lane == 0) red[0] = rsqrtf(s / static_cast<float>(n) + eps);
  }
  __syncthreads();
  const float inv = red[0];

  float amax = 0.f;
  for (int i = t; i < n; i += nt) {
    const float y = buf[i] * inv * w[i];
    buf[i] = y;
    amax = fmaxf(amax, fabsf(y));
  }
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
  if (lane == 0) red[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float s = lane < nw ? red[lane] : 0.f;
    for (int o = 16; o > 0; o >>= 1) s = fmaxf(s, __shfl_down_sync(0xffffffffu, s, o));
    if (lane == 0) red[0] = fmaxf(s, 1e-5f) / 127.0f;
  }
  __syncthreads();
  const float sc = red[0];
  const float inv_sc = 1.0f / sc;
  if (t == 0) out_s[row] = sc;
  int8_t* qr = out_q + static_cast<size_t>(row) * n;
  for (int i = t; i < n; i += nt) {
    int q = __float2int_rn(buf[i] * inv_sc);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    qr[i] = static_cast<int8_t>(q);
  }
}

// 融合 WY 输出 Oh[h, cid, i, d] (fp16) -> 逐头 RMSNorm * silu(z_strided) -> int8 量化。
// 一块负责一行 token（全部 H 个头），同时完成跨头 amax 归约，彻底省去 d_out 和 gt_d！
__global__ void rms_norm_gated_oh_f16_quant_i8_kernel(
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
  float* buf = smem;            // [H * D]
  float* red = smem + total_d;  // [32]
  const int cid = row / C;
  const int ci = row - cid * C;
  const int t = static_cast<int>(threadIdx.x);
  const int lane = t & 31;
  const int wid = t >> 5;
  const int nw = static_cast<int>(blockDim.x) >> 5;
  const float* gr = gate + static_cast<size_t>(row) * gate_stride;

  // 每个 warp 负责若干个 head（若 D=128，1 warp = 32 线程，4 元素/线程）。
  // 寄存器缓存 xr，避免在 RMS 归一化与门控阶段重复读取 fp16 Oh。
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
        const float gv = gh[d];
        const float y = xv[k] * inv * w[d] * (gv / (1.f + __expf(-gv)));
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
        const float gv = gh[d];
        const float y = __half2float(xr[d]) * inv * w[d] * (gv / (1.f + __expf(-gv)));
        bh[d] = y;
        amax = fmaxf(amax, fabsf(y));
      }
    }
  }
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_down_sync(0xffffffffu, amax, o));
  if (lane == 0) red[wid] = amax;
  __syncthreads();
  if (wid == 0) {
    float s = lane < nw ? red[lane] : 0.f;
    for (int o = 16; o > 0; o >>= 1) s = fmaxf(s, __shfl_down_sync(0xffffffffu, s, o));
    if (lane == 0) red[0] = fmaxf(s, 1e-5f) / 127.0f;
  }
  __syncthreads();
  const float sc = red[0];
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

__global__ void rms_norm_gated_oh_f16_kernel(
    const __half* __restrict__ Oh,
    const float* __restrict__ w,
    const float* __restrict__ gate,
    float* __restrict__ y,
    int T, int H, int NC, int C, int D, long long gate_stride, float eps) {
  const int h = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  if (row >= T) return;
  const int cid = row / C;
  const int ci = row - cid * C;
  const __half* xr = Oh + ((static_cast<size_t>(h) * NC + cid) * C + ci) * D;
  const int t = static_cast<int>(threadIdx.x);
  float ss = 0.f;
  for (int d = t; d < D; d += static_cast<int>(blockDim.x)) {
    const float v = __half2float(xr[d]);
    ss = fmaf(v, v, ss);
  }
  for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
  __shared__ float red[32];
  const int lane = t & 31;
  const int wid = t >> 5;
  const int nw = static_cast<int>(blockDim.x) >> 5;
  if (lane == 0) red[wid] = ss;
  __syncthreads();
  if (wid == 0) {
    float v = lane < nw ? red[lane] : 0.f;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    if (lane == 0) red[0] = rsqrtf(v / static_cast<float>(D) + eps);
  }
  __syncthreads();
  const float inv = red[0];
  const float* gr = gate + static_cast<size_t>(row) * gate_stride + static_cast<size_t>(h) * D;
  float* yr = y + (static_cast<size_t>(row) * H + h) * D;
  for (int d = t; d < D; d += static_cast<int>(blockDim.x)) {
    const float gv = gr[d];
    yr[d] = __half2float(xr[d]) * inv * w[d] * (gv / (1.f + __expf(-gv)));
  }
}

}  // namespace

extern "C" int coffin_gdn_wy_prologue_pack_f16(
    const void* conv_out, const void* b_in, const void* a_in,
    const void* neg_expA, const void* dt_bias,
    void* Qh, void* Kh, void* Vb, void* QGh,
    void* G_out, void* gl_out, void* egl_out, void* beta_out, void* beg_out,
    double qscale, int T, int rep, int H, int kdim, int conv_dim,
    int ba_stride, int NC, void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!conv_out || !b_in || !a_in || !neg_expA || !dt_bias || !Qh || !Kh || !Vb ||
      !QGh || !G_out || !gl_out || !egl_out || !beta_out || !beg_out) {
    return cx::fail(e, "gdn_wy_prologue_pack_f16 needs non-null pointers");
  }
  if (T <= 0 || H <= 0 || NC <= 0 || rep <= 0) return 0;
  gdn_wy_prologue_pack_f16_kernel<<<dim3(static_cast<unsigned>(H), static_cast<unsigned>(NC)),
                                    256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(conv_out), static_cast<const float*>(b_in),
      static_cast<const float*>(a_in), static_cast<const float*>(neg_expA),
      static_cast<const float*>(dt_bias), static_cast<__half*>(Qh),
      static_cast<__half*>(Kh), static_cast<__half*>(Vb),
      static_cast<__half*>(QGh), static_cast<float*>(G_out),
      static_cast<float*>(gl_out), static_cast<float*>(egl_out),
      static_cast<float*>(beta_out), static_cast<float*>(beg_out),
      static_cast<float>(qscale), T, rep, H, kdim, conv_dim, ba_stride, NC);
  return cx::finish(e);
}

extern "C" int coffin_gdn_wy_mask_inv16_f16(
    void* KK_A, void* QK, const void* beta_c, const void* G_in,
    int T, int H, int NC, void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!KK_A || !QK || !beta_c || !G_in) {
    return cx::fail(e, "gdn_wy_mask_inv16_f16 needs non-null pointers");
  }
  if (T <= 0 || H <= 0 || NC <= 0) return 0;
  gdn_wy_mask_inv16_f16_kernel<<<dim3(static_cast<unsigned>(H), static_cast<unsigned>(NC)),
                                 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__half*>(KK_A), static_cast<__half*>(QK),
      static_cast<const float*>(beta_c), static_cast<const float*>(G_in), T, H, NC);
  return cx::finish(e);
}

extern "C" int coffin_gdn_wy_merge16_f16(
    void* A, int H, int NC, void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!A) return cx::fail(e, "gdn_wy_merge16_f16 needs non-null A");
  if (H <= 0 || NC <= 0) return 0;
  gdn_wy_merge16_f16_kernel<<<dim3(static_cast<unsigned>(H), static_cast<unsigned>(NC)),
                              256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__half*>(A), H, NC);
  return cx::finish(e);
}

extern "C" int coffin_gdn_wy_scale_a_cols_f16(
    const void* A, void* Aw, const void* beg,
    int H, int NC, void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!A || !Aw || !beg) return cx::fail(e, "gdn_wy_scale_a_cols_f16 needs non-null pointers");
  if (H <= 0 || NC <= 0) return 0;
  gdn_wy_scale_a_cols_f16_kernel<<<dim3(static_cast<unsigned>(H), static_cast<unsigned>(NC)),
                                   256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const __half*>(A), static_cast<__half*>(Aw),
      static_cast<const float*>(beg), H, NC);
  return cx::finish(e);
}

extern "C" int coffin_gdn_wy_scan_prep_f16(
    const void* Uh, void* Us, void* S, void* S_all,
    const void* gl, const void* egl, int cid, int H, int NC,
    void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!Uh || !Us || !S || !S_all || !gl || !egl) {
    return cx::fail(e, "gdn_wy_scan_prep_f16 needs non-null pointers");
  }
  if (H <= 0 || NC <= 0) return 0;
  const dim3 grid(static_cast<unsigned>(((WY_D * WY_D) / 2 + 255) / 256), static_cast<unsigned>(H));
  gdn_wy_scan_prep_f16_kernel<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const __half*>(Uh), static_cast<__half*>(Us),
      static_cast<__half*>(S), static_cast<__half*>(S_all),
      static_cast<const float*>(gl), static_cast<const float*>(egl), cid, H, NC);
  return cx::finish(e);
}

extern "C" int coffin_gdn_wy_load_st_f16(const void* st, void* Sh, int n,
                                         void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!st || !Sh) return cx::fail(e, "gdn_wy_load_st_f16 needs non-null pointers");
  if (n <= 0) return 0;
  gdn_wy_load_st_f16_kernel<<<dim3(static_cast<unsigned>((n + 255) / 256)), 256, 0,
                              reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(st), static_cast<__half*>(Sh), n);
  return cx::finish(e);
}

extern "C" int coffin_gdn_wy_store_st_f16(const void* Sh, void* st, int n,
                                          void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!Sh || !st) return cx::fail(e, "gdn_wy_store_st_f16 needs non-null pointers");
  if (n <= 0) return 0;
  gdn_wy_store_st_f16_kernel<<<dim3(static_cast<unsigned>((n + 255) / 256)), 256, 0,
                               reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const __half*>(Sh), static_cast<float*>(st), n);
  return cx::finish(e);
}

extern "C" int coffin_rms_norm_quant_i8(const void* xp, const void* wp,
                                        void* out_q, void* out_s,
                                        int m, int n, long long pitch, float eps,
                                        void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!xp || !wp || !out_q || !out_s) {
    return cx::fail(e, "rms_norm_quant_i8 needs non-null pointers");
  }
  if (m <= 0 || n <= 0 || static_cast<size_t>(n + 32) * sizeof(float) > 48 * 1024) {
    return cx::fail(e, "rms_norm_quant_i8 bad dims m=%d n=%d", m, n);
  }
  const int threads = rms_threads(n);
  const size_t smem = static_cast<size_t>(n + 32) * sizeof(float);
  rms_norm_quant_i8_kernel<<<dim3(static_cast<unsigned>(m)), threads, smem,
                             reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(xp), static_cast<const float*>(wp),
      static_cast<int8_t*>(out_q), static_cast<float*>(out_s), n, pitch, eps);
  return cx::finish(e);
}

extern "C" int coffin_add_rms_norm_quant_i8(const void* addp, void* xp,
                                            const void* wp,
                                            void* out_q, void* out_s,
                                            int m, int n, long long pitch, float eps,
                                            void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!addp || !xp || !wp || !out_q || !out_s) {
    return cx::fail(e, "add_rms_norm_quant_i8 needs non-null pointers");
  }
  if (m <= 0 || n <= 0 || static_cast<size_t>(n + 32) * sizeof(float) > 48 * 1024) {
    return cx::fail(e, "add_rms_norm_quant_i8 bad dims m=%d n=%d", m, n);
  }
  const int threads = rms_threads(n);
  const size_t smem = static_cast<size_t>(n + 32) * sizeof(float);
  add_rms_norm_quant_i8_kernel<<<dim3(static_cast<unsigned>(m)), threads, smem,
                                 reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(addp), static_cast<float*>(xp),
      static_cast<const float*>(wp), static_cast<int8_t*>(out_q),
      static_cast<float*>(out_s), n, pitch, eps);
  return cx::finish(e);
}

extern "C" int coffin_rms_norm_gated_oh_f16_quant_i8(
    const void* Oh, const void* wp, const void* gate_strided,
    void* out_q, void* out_s,
    int T, int H, int NC, int C, int D, long long gate_stride, float eps,
    void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!Oh || !wp || !gate_strided || !out_q || !out_s) {
    return cx::fail(e, "rms_norm_gated_oh_f16_quant_i8 needs non-null pointers");
  }
  if (T <= 0 || H <= 0 || NC <= 0 || C <= 0 || D <= 0 ||
      static_cast<size_t>(H * D + 32) * sizeof(float) > 48 * 1024) {
    return cx::fail(e, "rms_norm_gated_oh_f16_quant_i8 bad dims");
  }
  const size_t smem = static_cast<size_t>(H * D + 32) * sizeof(float);
  rms_norm_gated_oh_f16_quant_i8_kernel<<<dim3(static_cast<unsigned>(T)), 256, smem,
                                          reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const __half*>(Oh), static_cast<const float*>(wp),
      static_cast<const float*>(gate_strided), static_cast<int8_t*>(out_q),
      static_cast<float*>(out_s), T, H, NC, C, D, gate_stride, eps);
  return cx::finish(e);
}

extern "C" int coffin_rms_norm_gated_oh_f16(
    const void* Oh, const void* wp, const void* gate_strided, void* y_f32,
    int T, int H, int NC, int C, int D, long long gate_stride, float eps,
    void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!Oh || !wp || !gate_strided || !y_f32) {
    return cx::fail(e, "rms_norm_gated_oh_f16 needs non-null pointers");
  }
  if (T <= 0 || H <= 0 || NC <= 0 || C <= 0 || D <= 0) return 0;
  const int threads = rms_threads(D);
  const dim3 grid(static_cast<unsigned>(H), static_cast<unsigned>(T));
  rms_norm_gated_oh_f16_kernel<<<grid, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const __half*>(Oh), static_cast<const float*>(wp),
      static_cast<const float*>(gate_strided), static_cast<float*>(y_f32),
      T, H, NC, C, D, gate_stride, eps);
  return cx::finish(e);
}

// Chunked prefill (start_pos > 0) FP16 注意力辅助核：
//   避免 >2048 token 时第 2 块退化到逐 token coffin_attn_slice 循环（实测 23.6s -> ~0.1s）
namespace {

__global__ void attn_prefill_pack_kv_f16_kernel(
    const int8_t* __restrict__ kc_i8,
    const int8_t* __restrict__ vc_i8,
    const float* __restrict__ ks_f32,
    const float* __restrict__ vs_f32,
    const int64_t* __restrict__ slots,
    __half* __restrict__ k_f16,
    __half* __restrict__ v_f16,
    int k_len, int nkv, int hd) {
  const int b = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  if (row >= k_len) return;
  const int t = static_cast<int>(threadIdx.x);
  const int nt = static_cast<int>(blockDim.x);
  if (b < nkv) {
    const size_t rid = static_cast<size_t>(slots[row]) * nkv + b;
    const float sc = ks_f32[rid];
    const int8_t* src = kc_i8 + rid * hd;
    __half* dst = k_f16 + (static_cast<size_t>(b) * k_len + row) * hd;
    for (int d = t; d < hd; d += nt) dst[d] = __float2half(static_cast<float>(src[d]) * sc);
  } else if (b < 2 * nkv) {
    const int kh = b - nkv;
    const size_t rid = static_cast<size_t>(slots[row]) * nkv + kh;
    const float sc = vs_f32[rid];
    const int8_t* src = vc_i8 + rid * hd;
    __half* dst = v_f16 + (static_cast<size_t>(kh) * k_len + row) * hd;
    for (int d = t; d < hd; d += nt) dst[d] = __float2half(static_cast<float>(src[d]) * sc);
  }
}

}  // namespace

extern "C" int coffin_softmax_causal_f16_rect(void* sc_f16, int batch, int q_rows,
                                              int k_len, int q_off,
                                              void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!sc_f16) return cx::fail(e, "softmax_causal_f16_rect needs non-null sc_f16");
  if (batch <= 0 || q_rows <= 0 || k_len <= 0) return 0;
  const dim3 grid(static_cast<unsigned>(q_rows), static_cast<unsigned>(batch));
  softmax_causal_f16_kernel<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__half*>(sc_f16), k_len, q_off);
  return cx::finish(e);
}

extern "C" int coffin_attn_prefill_pack_kv_f16(const void* kc_i8, const void* vc_i8,
                                               const void* ks_f32, const void* vs_f32,
                                               const void* slots_i64,
                                               void* k_f16, void* v_f16,
                                               int k_len, int nkv, int hd,
                                               void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!kc_i8 || !vc_i8 || !ks_f32 || !vs_f32 || !slots_i64 || !k_f16 || !v_f16) {
    return cx::fail(e, "attn_prefill_pack_kv_f16 needs non-null pointers");
  }
  if (k_len <= 0 || nkv <= 0 || hd <= 0) return 0;
  const int threads = rms_threads(hd);
  const dim3 grid(static_cast<unsigned>(2 * nkv), static_cast<unsigned>(k_len));
  attn_prefill_pack_kv_f16_kernel<<<grid, threads, 0,
                                    reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const int8_t*>(kc_i8), static_cast<const int8_t*>(vc_i8),
      static_cast<const float*>(ks_f32), static_cast<const float*>(vs_f32),
      static_cast<const int64_t*>(slots_i64),
      static_cast<__half*>(k_f16), static_cast<__half*>(v_f16),
      k_len, nkv, hd);
  return cx::finish(e);
}

// 8-对齐 padding 版 FP16 注意力辅助核（避开 BI-V100 libcublas FP16 2.4-4.1x 奇数回退）
namespace {

__global__ void full_attn_prep_prefill_f16_pad_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    float* __restrict__ gate_out,
    __half* __restrict__ q_f16,
    __half* __restrict__ k_f16,
    __half* __restrict__ v_f16,
    int8_t* __restrict__ kc,
    int8_t* __restrict__ vc,
    float* __restrict__ ks,
    float* __restrict__ vs,
    const int64_t* __restrict__ slots,
    int T, int q_pad, int nh, int nkv, int hd, int rot, float eps) {
  const int b = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  if (row >= q_pad) return;
  const int t = static_cast<int>(threadIdx.x);
  const int nt = static_cast<int>(blockDim.x);
  if (row >= T) {
    const __half z = __float2half(0.f);
    if (b < nh) {
      __half* q_dst = q_f16 + (static_cast<size_t>(b) * q_pad + row) * hd;
      for (int d = t; d < hd; d += nt) q_dst[d] = z;
    } else if (b < nh + nkv) {
      const int kh = b - nh;
      __half* dst_h = k_f16 + (static_cast<size_t>(kh) * q_pad + row) * hd;
      for (int d = t; d < hd; d += nt) dst_h[d] = z;
    } else if (b < nh + 2 * nkv) {
      const int kh = b - nh - nkv;
      __half* dst_h = v_f16 + (static_cast<size_t>(kh) * q_pad + row) * hd;
      for (int d = t; d < hd; d += nt) dst_h[d] = z;
    }
    return;
  }
  const int qg_n = nh * 2 * hd;
  const int kv_n = nkv * hd;
  const int total_in = qg_n + 2 * kv_n;
  const int rot_half = rot >> 1;
  const float* qkv_r = qkv + static_cast<size_t>(row) * total_in;
  const float* cos_r = cos_tbl + static_cast<size_t>(row) * rot;
  const float* sin_r = sin_tbl + static_cast<size_t>(row) * rot;

  extern __shared__ float smem[];
  float* buf = smem;       // [hd]
  float* red = smem + hd;  // [nt]

  if (b < nh) {
    const float* q_src = qkv_r + static_cast<size_t>(b) * 2 * hd;
    const float* g_src = q_src + hd;
    float* g_dst = gate_out + (static_cast<size_t>(row) * nh + b) * hd;
    float ss = 0.f;
    for (int d = t; d < hd; d += nt) {
      const float v = q_src[d];
      buf[d] = v;
      ss = fmaf(v, v, ss);
      g_dst[d] = g_src[d];
    }
    const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(hd) + eps);
    for (int d = t; d < hd; d += nt) buf[d] = buf[d] * inv * q_norm[d];
    __syncthreads();
    __half* q_dst = q_f16 + (static_cast<size_t>(b) * q_pad + row) * hd;
    for (int d = t; d < hd; d += nt) {
      float rv;
      if (d < rot) {
        const int pair = d < rot_half ? d + rot_half : d - rot_half;
        const float sign = (pair >= rot_half) ? -1.f : 1.f;
        rv = buf[d] * cos_r[d] + sign * buf[pair] * sin_r[d];
      } else {
        rv = buf[d];
      }
      q_dst[d] = __float2half(rv);
    }
  } else if (b < nh + nkv) {
    const int kh = b - nh;
    const float* k_src = qkv_r + qg_n + static_cast<size_t>(kh) * hd;
    float ss = 0.f;
    for (int d = t; d < hd; d += nt) {
      const float v = k_src[d];
      buf[d] = v;
      ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(hd) + eps);
    for (int d = t; d < hd; d += nt) buf[d] = buf[d] * inv * k_norm[d];
    __syncthreads();
    float* rot_buf = smem + hd + nt;
    float amax = 0.f;
    for (int d = t; d < hd; d += nt) {
      float rv;
      if (d < rot) {
        const int pair = d < rot_half ? d + rot_half : d - rot_half;
        const float sign = (pair >= rot_half) ? -1.f : 1.f;
        rv = buf[d] * cos_r[d] + sign * buf[pair] * sin_r[d];
      } else {
        rv = buf[d];
      }
      rot_buf[d] = rv;
      amax = fmaxf(amax, fabsf(rv));
    }
    amax = block_reduce(amax, red, true);
    const float sc = fmaxf(amax, 1e-5f) / 127.0f;
    const float inv_sc = 1.0f / sc;
    const size_t rid = static_cast<size_t>(slots[row]) * nkv + kh;
    int8_t* dst_i8 = kc + rid * hd;
    __half* dst_h = k_f16 + (static_cast<size_t>(kh) * q_pad + row) * hd;
    for (int d = t; d < hd; d += nt) {
      int q = __float2int_rn(rot_buf[d] * inv_sc);
      if (q > 127) q = 127;
      if (q < -127) q = -127;
      dst_i8[d] = static_cast<int8_t>(q);
      dst_h[d] = __float2half(static_cast<float>(q) * sc);
    }
    if (t == 0) ks[rid] = sc;
  } else if (b < nh + 2 * nkv) {
    const int kh = b - nh - nkv;
    const float* v_src = qkv_r + qg_n + kv_n + static_cast<size_t>(kh) * hd;
    float amax = 0.f;
    for (int d = t; d < hd; d += nt) {
      const float v = v_src[d];
      buf[d] = v;
      amax = fmaxf(amax, fabsf(v));
    }
    amax = block_reduce(amax, red, true);
    const float sc = fmaxf(amax, 1e-5f) / 127.0f;
    const float inv_sc = 1.0f / sc;
    const size_t rid = static_cast<size_t>(slots[row]) * nkv + kh;
    int8_t* dst_i8 = vc + rid * hd;
    __half* dst_h = v_f16 + (static_cast<size_t>(kh) * q_pad + row) * hd;
    for (int d = t; d < hd; d += nt) {
      int q = __float2int_rn(buf[d] * inv_sc);
      if (q > 127) q = 127;
      if (q < -127) q = -127;
      dst_i8[d] = static_cast<int8_t>(q);
      dst_h[d] = __float2half(static_cast<float>(q) * sc);
    }
    if (t == 0) vs[rid] = sc;
  }
}

__global__ void attn_prefill_pack_kv_f16_pad_kernel(
    const int8_t* __restrict__ kc_i8,
    const int8_t* __restrict__ vc_i8,
    const float* __restrict__ ks_f32,
    const float* __restrict__ vs_f32,
    const int64_t* __restrict__ slots,
    __half* __restrict__ k_f16,
    __half* __restrict__ v_f16,
    int k_len, int k_pad, int nkv, int hd) {
  const int b = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  if (row >= k_pad) return;
  const int t = static_cast<int>(threadIdx.x);
  const int nt = static_cast<int>(blockDim.x);
  if (row >= k_len) {
    const __half z = __float2half(0.f);
    if (b < nkv) {
      __half* dst = k_f16 + (static_cast<size_t>(b) * k_pad + row) * hd;
      for (int d = t; d < hd; d += nt) dst[d] = z;
    } else if (b < 2 * nkv) {
      const int kh = b - nkv;
      __half* dst = v_f16 + (static_cast<size_t>(kh) * k_pad + row) * hd;
      for (int d = t; d < hd; d += nt) dst[d] = z;
    }
    return;
  }
  if (b < nkv) {
    const size_t rid = static_cast<size_t>(slots[row]) * nkv + b;
    const float sc = ks_f32[rid];
    const int8_t* src = kc_i8 + rid * hd;
    __half* dst = k_f16 + (static_cast<size_t>(b) * k_pad + row) * hd;
    for (int d = t; d < hd; d += nt) dst[d] = __float2half(static_cast<float>(src[d]) * sc);
  } else if (b < 2 * nkv) {
    const int kh = b - nkv;
    const size_t rid = static_cast<size_t>(slots[row]) * nkv + kh;
    const float sc = vs_f32[rid];
    const int8_t* src = vc_i8 + rid * hd;
    __half* dst = v_f16 + (static_cast<size_t>(kh) * k_pad + row) * hd;
    for (int d = t; d < hd; d += nt) dst[d] = __float2half(static_cast<float>(src[d]) * sc);
  }
}

__global__ void softmax_causal_f16_rect_pad_kernel(__half* __restrict__ sc,
                                                   int q_pad, int k_len, int k_pad,
                                                   int q_off) {
  const int b = static_cast<int>(blockIdx.y);
  const int r = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(threadIdx.x);
  const int qpos = q_off + r;
  __half* row = sc + (static_cast<size_t>(b) * q_pad + r) * k_pad;
  __shared__ float red[32];
  // Warp 0 can publish its partial sum before another warp has read
  // the maximum. Keep that broadcast separate from the sum scratch.
  __shared__ float row_max;
  const int lane = t & 31;
  const int wid = t >> 5;
  const int nw = static_cast<int>(blockDim.x) >> 5;
  const int lim = (qpos + 1 < k_len) ? (qpos + 1) : k_len;

  float lmax = -1e30f;
  for (int c = t; c < lim; c += static_cast<int>(blockDim.x)) {
    lmax = fmaxf(lmax, __half2float(row[c]));
  }
  for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_down_sync(0xffffffffu, lmax, o));
  if (lane == 0) red[wid] = lmax;
  __syncthreads();
  if (wid == 0) {
    float v = lane < nw ? red[lane] : -1e30f;
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    if (lane == 0) row_max = v;
  }
  __syncthreads();
  const float mx = row_max;

  float lsum = 0.f;
  for (int c = t; c < k_pad; c += static_cast<int>(blockDim.x)) {
    if (c < lim) {
      const float e = __expf(__half2float(row[c]) - mx);
      row[c] = __float2half(e);
      lsum += e;
    } else {
      row[c] = __float2half(0.f);
    }
  }
  for (int o = 16; o > 0; o >>= 1) lsum += __shfl_down_sync(0xffffffffu, lsum, o);
  if (lane == 0) red[wid] = lsum;
  __syncthreads();
  if (wid == 0) {
    float v = lane < nw ? red[lane] : 0.f;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (lane == 0) red[0] = v > 0.f ? 1.f / v : 0.f;
  }
  __syncthreads();
  const float inv = red[0];
  for (int c = t; c < lim; c += static_cast<int>(blockDim.x)) {
    row[c] = __float2half(__half2float(row[c]) * inv);
  }
}

__global__ void attn_prefill_unpack_gate_f16_pad_kernel(
    const __half* __restrict__ o_f16,
    const float* __restrict__ gate_f32,
    float* __restrict__ out_f32,
    int T, int q_pad, int nh, int hd) {
  const int h = static_cast<int>(blockIdx.x);
  const int row = static_cast<int>(blockIdx.y);
  if (row >= T) return;
  const __half* src = o_f16 + (static_cast<size_t>(h) * q_pad + row) * hd;
  const float* gp = gate_f32 + (static_cast<size_t>(row) * nh + h) * hd;
  float* dst = out_f32 + (static_cast<size_t>(row) * nh + h) * hd;
  for (int d = static_cast<int>(threadIdx.x); d < hd; d += static_cast<int>(blockDim.x)) {
    const float gv = gp[d];
    dst[d] = __half2float(src[d]) * (1.f / (1.f + __expf(-gv)));
  }
}

}  // namespace

extern "C" int coffin_full_attn_prep_prefill_f16_pad(
    const void* qkv, const void* q_norm, const void* k_norm,
    const void* cos_tbl, const void* sin_tbl,
    void* gate_out, void* q_f16, void* k_f16, void* v_f16,
    void* kc, void* vc, void* ks, void* vs,
    const void* slots_i64, int T, int q_pad, int nh, int nkv, int hd, int rot,
    float eps, void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!qkv || !q_norm || !k_norm || !cos_tbl || !sin_tbl || !gate_out ||
      !q_f16 || !k_f16 || !v_f16 || !kc || !vc || !ks || !vs || !slots_i64) {
    return cx::fail(e, "full_attn_prep_prefill_f16_pad needs non-null pointers");
  }
  if (T <= 0 || q_pad < T || nh <= 0 || nkv <= 0 || hd <= 0 || rot <= 0 || rot > hd || (rot & 1) != 0) {
    return cx::fail(e, "full_attn_prep_prefill_f16_pad bad dims");
  }
  const int threads = rms_threads(hd);
  const size_t smem = static_cast<size_t>(2 * hd + threads) * sizeof(float);
  const dim3 grid(static_cast<unsigned>(nh + 2 * nkv), static_cast<unsigned>(q_pad));
  full_attn_prep_prefill_f16_pad_kernel<<<grid, threads, smem,
                                          reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(qkv), static_cast<const float*>(q_norm),
      static_cast<const float*>(k_norm), static_cast<const float*>(cos_tbl),
      static_cast<const float*>(sin_tbl), static_cast<float*>(gate_out),
      static_cast<__half*>(q_f16), static_cast<__half*>(k_f16),
      static_cast<__half*>(v_f16), static_cast<int8_t*>(kc),
      static_cast<int8_t*>(vc), static_cast<float*>(ks),
      static_cast<float*>(vs), static_cast<const int64_t*>(slots_i64),
      T, q_pad, nh, nkv, hd, rot, eps);
  return cx::finish(e);
}

extern "C" int coffin_attn_prefill_pack_kv_f16_pad(const void* kc_i8, const void* vc_i8,
                                                   const void* ks_f32, const void* vs_f32,
                                                   const void* slots_i64,
                                                   void* k_f16, void* v_f16,
                                                   int k_len, int k_pad, int nkv, int hd,
                                                   void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!kc_i8 || !vc_i8 || !ks_f32 || !vs_f32 || !slots_i64 || !k_f16 || !v_f16) {
    return cx::fail(e, "attn_prefill_pack_kv_f16_pad needs non-null pointers");
  }
  if (k_len <= 0 || k_pad < k_len || nkv <= 0 || hd <= 0) return 0;
  const int threads = rms_threads(hd);
  const dim3 grid(static_cast<unsigned>(2 * nkv), static_cast<unsigned>(k_pad));
  attn_prefill_pack_kv_f16_pad_kernel<<<grid, threads, 0,
                                        reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const int8_t*>(kc_i8), static_cast<const int8_t*>(vc_i8),
      static_cast<const float*>(ks_f32), static_cast<const float*>(vs_f32),
      static_cast<const int64_t*>(slots_i64),
      static_cast<__half*>(k_f16), static_cast<__half*>(v_f16),
      k_len, k_pad, nkv, hd);
  return cx::finish(e);
}

__global__ void softmax_causal_f16_rect_pad_reg512_kernel(__half* __restrict__ sc,
                                                          int q_pad, int k_len, int k_pad,
                                                          int q_off) {
  const int b = static_cast<int>(blockIdx.y);
  const int r = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(threadIdx.x);
  const int qpos = q_off + r;
  __half* row = sc + (static_cast<size_t>(b) * q_pad + r) * k_pad;
  __shared__ float red[32];
  // Warp 0 can publish its partial sum before another warp has read
  // the maximum. Keep that broadcast separate from the sum scratch.
  __shared__ float row_max;
  const int lane = t & 31;
  const int wid = t >> 5;
  constexpr int NT = 512;
  constexpr int NW = NT >> 5;
  const int lim = (qpos + 1 < k_len) ? (qpos + 1) : k_len;

  float lmax = -1e30f;
  for (int c = t; c < lim; c += NT) {
    lmax = fmaxf(lmax, __half2float(row[c]));
  }
  for (int o = 16; o > 0; o >>= 1) lmax = fmaxf(lmax, __shfl_down_sync(0xffffffffu, lmax, o));
  if (lane == 0) red[wid] = lmax;
  __syncthreads();
  if (wid == 0) {
    float v = lane < NW ? red[lane] : -1e30f;
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, o));
    if (lane == 0) row_max = v;
  }
  __syncthreads();
  const float mx = row_max;

  float eb[8];
  float lsum = 0.f;
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int c = t + k * NT;
    if (c < lim) {
      const float d = __half2float(row[c]) - mx;
      const float e = (d < -17.f) ? 0.f : __expf(d);
      eb[k] = e;
      lsum += e;
    } else {
      eb[k] = 0.f;
    }
  }
  for (int o = 16; o > 0; o >>= 1) lsum += __shfl_down_sync(0xffffffffu, lsum, o);
  if (lane == 0) red[wid] = lsum;
  __syncthreads();
  if (wid == 0) {
    float v = lane < NW ? red[lane] : 0.f;
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if (lane == 0) red[0] = v > 0.f ? 1.f / v : 0.f;
  }
  __syncthreads();
  const float inv = red[0];
  // Pass 3 writes from registers + zeros padded tail (ZERO global reads!).
#pragma unroll
  for (int k = 0; k < 8; ++k) {
    const int c = t + k * NT;
    if (c < k_pad) row[c] = __float2half(eb[k] * inv);
  }
}

extern "C" int coffin_softmax_causal_f16_rect_pad(void* sc_f16, int batch, int q_rows,
                                                  int q_pad, int k_len, int k_pad,
                                                  int q_off, void* stream, char* err,
                                                  int errlen) {
  const cx::Err e{err, errlen};
  if (!sc_f16) return cx::fail(e, "softmax_causal_f16_rect_pad needs non-null sc_f16");
  if (batch <= 0 || q_rows <= 0 || q_pad < q_rows || k_len <= 0 || k_pad < k_len) return 0;
  const dim3 grid(static_cast<unsigned>(q_rows), static_cast<unsigned>(batch));
  if (k_pad <= 4096) {
    softmax_causal_f16_rect_pad_reg512_kernel<<<grid, 512, 0,
                                                reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<__half*>(sc_f16), q_pad, k_len, k_pad, q_off);
    return cx::finish(e);
  }
  softmax_causal_f16_rect_pad_kernel<<<grid, 256, 0,
                                       reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<__half*>(sc_f16), q_pad, k_len, k_pad, q_off);
  return cx::finish(e);
}

extern "C" int coffin_attn_prefill_unpack_gate_f16_pad(const void* o_f16,
                                                       const void* gate_f32,
                                                       void* out_f32,
                                                       int T, int q_pad, int nh, int hd,
                                                       void* stream, char* err,
                                                       int errlen) {
  const cx::Err e{err, errlen};
  if (!o_f16 || !gate_f32 || !out_f32) {
    return cx::fail(e, "attn_prefill_unpack_gate_f16_pad needs non-null pointers");
  }
  if (T <= 0 || q_pad < T || nh <= 0 || hd <= 0) return 0;
  const int threads = rms_threads(hd);
  const dim3 grid(static_cast<unsigned>(nh), static_cast<unsigned>(T));
  attn_prefill_unpack_gate_f16_pad_kernel<<<grid, threads, 0,
                                            reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const __half*>(o_f16), static_cast<const float*>(gate_f32),
      static_cast<float*>(out_f32), T, q_pad, nh, hd);
  return cx::finish(e);
}

namespace {

// Multi-step sequential gated delta for small verify widths (2 <= T <= 32).
// Emits out[T, heads, dv] and per-step rank-1 updates record[T, heads, dk + dv + 1]
// (layout consumed by coffin_delta_commit), leaving st at step T-1.
template <int WAY>
__global__ void delta_seq_record_kernel(const float* __restrict__ q,
                                        const float* __restrict__ k,
                                        const float* __restrict__ v,
                                        const float* __restrict__ beta,
                                        const float* __restrict__ g,
                                        float* __restrict__ st,
                                        float* __restrict__ out,
                                        float* __restrict__ record,
                                        int T, int heads, int dk, int dv) {
  const int head = static_cast<int>(blockIdx.x);
  const int ncol = static_cast<int>(blockDim.x) / WAY;
  const int j = static_cast<int>(blockIdx.y) * ncol + static_cast<int>(threadIdx.x) % ncol;
  const int part = static_cast<int>(threadIdx.x) / ncol;
  const int iper = (dk + WAY - 1) / WAY;
  const int i0 = part * iper;
  const int i1 = (i0 + iper < dk) ? (i0 + iper) : dk;
  const bool active = j < dv;
  const int rdim = dk + dv + 1;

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
    float* rec = record + (static_cast<size_t>(t) * heads + head) * rdim;
    if (blockIdx.y == 0) {
      for (int i = static_cast<int>(threadIdx.x); i < dk; i += static_cast<int>(blockDim.x)) {
        rec[i] = ks[i];
      }
      if (threadIdx.x == 0) rec[dk + dv] = decay;
    }
    if (active && part == 0) {
      float total = red[j];
      for (int p = 1; p < WAY; ++p) total += red[p * dv + j];
      out[ov + j] = total;
      rec[dk + j] = delta;
    }
    __syncthreads();
  }
}

__global__ void conv_ckpt_strided_kernel(const float* __restrict__ base_state,
                                        const float* __restrict__ qkv,
                                        float* __restrict__ ckpt,
                                        int C, int T, long long ldx) {
  const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                static_cast<int>(threadIdx.x);
  if (c >= C) return;
  float h0 = base_state[c * 3 + 0];
  float h1 = base_state[c * 3 + 1];
  float h2 = base_state[c * 3 + 2];
  for (int t = 0; t < T; ++t) {
    const float x3 = qkv[static_cast<size_t>(t) * ldx + c];
    h0 = h1;
    h1 = h2;
    h2 = x3;
    float* dst = ckpt + (static_cast<size_t>(t) * C + c) * 3;
    dst[0] = h0;
    dst[1] = h1;
    dst[2] = h2;
  }
}

__global__ void argmax_f32_1blk_kernel(const float* __restrict__ x, int N,
                                      int32_t* __restrict__ out_idx) {
  __shared__ float sv[1024];
  __shared__ int si[1024];
  const int tid = static_cast<int>(threadIdx.x);
  float bv = -__int_as_float(0x7f800000);  // -inf
  int bi = 0x7fffffff;
  for (int i = tid; i < N; i += 1024) {
    const float v = x[i];
    if (v > bv || (v == bv && i < bi)) {
      bv = v;
      bi = i;
    }
  }
  sv[tid] = bv;
  si[tid] = bi;
  __syncthreads();
  for (int s = 512; s > 0; s >>= 1) {
    if (tid < s) {
      const float v2 = sv[tid + s];
      const int i2 = si[tid + s];
      const float v1 = sv[tid];
      const int i1 = si[tid];
      if (v2 > v1 || (v2 == v1 && i2 < i1)) {
        sv[tid] = v2;
        si[tid] = i2;
      }
    }
    __syncthreads();
  }
  if (tid == 0) out_idx[0] = si[0];
}

}  // namespace

namespace {

// Fast GDN delta sequence + record for dk == 128: 8-way dk split per 32 columns,
// 4 independent accumulators per thread to break serial FMA chains, fewer barriers.
// Record layout identical to delta_seq_record_kernel: [k(dk) | delta(dv) | decay(1)].
__global__ __launch_bounds__(256) void delta_seq_record_dk128_kernel(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ beta,
    const float* __restrict__ g, float* __restrict__ st, float* __restrict__ out,
    float* __restrict__ record, int T, int heads, int dk, int dv) {
  constexpr int NCOL = 32, WAY = 8, DK = 128;
  const int head = static_cast<int>(blockIdx.x);
  const int col = static_cast<int>(threadIdx.x) & (NCOL - 1);
  const int part = static_cast<int>(threadIdx.x) >> 5;
  const int j = static_cast<int>(blockIdx.y) * NCOL + col;
  const int tid = static_cast<int>(threadIdx.x);
  const bool active = j < dv;
  const int rdim = dk + dv + 1;

  __shared__ float ks[DK], qs[DK];
  __shared__ float red[WAY * NCOL], red2[WAY * NCOL];
  __shared__ float kv_sh[NCOL];
  __shared__ float decay_sh, rate_sh;

  float* colp = st + static_cast<size_t>(head) * dk * dv + j;
  const int i0 = part * 16;
  float sreg[16];
  if (active) {
#pragma unroll
    for (int r = 0; r < 16; ++r) sreg[r] = colp[(size_t)(i0 + r) * dv];
  }

  for (int t = 0; t < T; ++t) {
    const size_t oq = (static_cast<size_t>(t) * heads + head) * dk;
    const size_t ov = (static_cast<size_t>(t) * heads + head) * dv;
    const size_t ob = static_cast<size_t>(t) * heads + head;
    if (tid < DK) { ks[tid] = k[oq + tid]; qs[tid] = q[oq + tid]; }
    if (tid == 0) { decay_sh = __expf(g[ob]); rate_sh = beta[ob]; }
    __syncthreads();
    const float decay = decay_sh;
    const float rate = rate_sh;

    float m0 = 0.f, m1 = 0.f, m2 = 0.f, m3 = 0.f;
    if (active) {
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        m0 = fmaf(sreg[u * 4 + 0] * decay, ks[i0 + u * 4 + 0], m0);
        m1 = fmaf(sreg[u * 4 + 1] * decay, ks[i0 + u * 4 + 1], m1);
        m2 = fmaf(sreg[u * 4 + 2] * decay, ks[i0 + u * 4 + 2], m2);
        m3 = fmaf(sreg[u * 4 + 3] * decay, ks[i0 + u * 4 + 3], m3);
      }
    }
    red[part * NCOL + col] = (m0 + m1) + (m2 + m3);
    __syncthreads();
    if (part == 0) {
      float tot = 0.f;
#pragma unroll
      for (int p = 0; p < WAY; ++p) tot += red[p * NCOL + col];
      kv_sh[col] = tot;
    }
    __syncthreads();

    const float delta = active ? (v[ov + j] - kv_sh[col]) * rate : 0.f;
    float r0 = 0.f, r1 = 0.f, r2 = 0.f, r3 = 0.f;
    if (active) {
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        float v0 = fmaf(ks[i0 + u * 4 + 0], delta, sreg[u * 4 + 0] * decay);
        float v1 = fmaf(ks[i0 + u * 4 + 1], delta, sreg[u * 4 + 1] * decay);
        float v2 = fmaf(ks[i0 + u * 4 + 2], delta, sreg[u * 4 + 2] * decay);
        float v3 = fmaf(ks[i0 + u * 4 + 3], delta, sreg[u * 4 + 3] * decay);
        sreg[u * 4 + 0] = v0; sreg[u * 4 + 1] = v1;
        sreg[u * 4 + 2] = v2; sreg[u * 4 + 3] = v3;
        r0 = fmaf(v0, qs[i0 + u * 4 + 0], r0);
        r1 = fmaf(v1, qs[i0 + u * 4 + 1], r1);
        r2 = fmaf(v2, qs[i0 + u * 4 + 2], r2);
        r3 = fmaf(v3, qs[i0 + u * 4 + 3], r3);
      }
    }
    float* rec = record + (static_cast<size_t>(t) * heads + head) * rdim;
    if (blockIdx.y == 0) {
      if (tid >= NCOL && tid < NCOL + DK) rec[tid - NCOL] = ks[tid - NCOL];
      if (tid == NCOL + DK) rec[dk + dv] = decay;
    }
    red2[part * NCOL + col] = (r0 + r1) + (r2 + r3);
    __syncthreads();
    if (part == 0 && active) {
      float tot = 0.f;
#pragma unroll
      for (int p = 0; p < WAY; ++p) tot += red2[p * NCOL + col];
      out[ov + j] = tot;
      rec[dk + j] = delta;
    }
  }

  if (active) {
#pragma unroll
    for (int r = 0; r < 16; ++r) colp[(size_t)(i0 + r) * dv] = sreg[r];
  }
}

}  // namespace

extern "C" int coffin_delta_seq_record(const void* q, const void* k, const void* v,
                                        const void* beta, const void* g, void* st,
                                        void* out, void* record, int T, int heads,
                                        int dk, int dv, void* stream, char* err,
                                        int errlen) {
  const cx::Err e{err, errlen};
  if (!q || !k || !v || !beta || !g || !st || !out || !record) {
    return cx::fail(e, "delta_seq_record needs non-null pointers");
  }
  if (T <= 0 || T > 64 || heads <= 0 || dk <= 0 || dv <= 0) {
    return cx::fail(e, "delta_seq_record bad dims T=%d heads=%d dk=%d dv=%d", T, heads, dk, dv);
  }
  if (dk == 128 && (dv & 31) == 0) {
    delta_seq_record_dk128_kernel<<<dim3(static_cast<unsigned>(heads),
                                        static_cast<unsigned>(dv >> 5)),
                                    256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(q), static_cast<const float*>(k),
        static_cast<const float*>(v), static_cast<const float*>(beta),
        static_cast<const float*>(g), static_cast<float*>(st),
        static_cast<float*>(out), static_cast<float*>(record), T, heads, dk, dv);
    return cx::finish(e);
  }
  constexpr int WAY = 2;
  constexpr int threads = 128;  // ncol = 64
  const int ncol = threads / WAY;
  const int blocks_y = (dv + ncol - 1) / ncol;
  const size_t smem = static_cast<size_t>(2 * dk + WAY * dv) * sizeof(float);
  delta_seq_record_kernel<WAY><<<dim3(static_cast<unsigned>(heads),
                                      static_cast<unsigned>(blocks_y)),
                                  threads, smem, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(q), static_cast<const float*>(k),
      static_cast<const float*>(v), static_cast<const float*>(beta),
      static_cast<const float*>(g), static_cast<float*>(st),
      static_cast<float*>(out), static_cast<float*>(record), T, heads, dk, dv);
  return cx::finish(e);
}

extern "C" int coffin_conv_ckpt_strided(const void* base_state, const void* qkv,
                                        void* ckpt, int C, int T, long long ldx,
                                        void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!base_state || !qkv || !ckpt || C <= 0 || T <= 0 || ldx < C) {
    return cx::fail(e, "conv_ckpt_strided bad args");
  }
  const int blocks = (C + 255) / 256;
  conv_ckpt_strided_kernel<<<dim3(static_cast<unsigned>(blocks)), 256, 0,
                              reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(base_state), static_cast<const float*>(qkv),
      static_cast<float*>(ckpt), C, T, ldx);
  return cx::finish(e);
}

extern "C" int coffin_argmax_f32(const void* logits, int N, void* out_idx,
                                 void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!logits || !out_idx || N <= 0) return cx::fail(e, "argmax_f32 bad args");
  argmax_f32_1blk_kernel<<<1, 1024, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(logits), N, static_cast<int32_t*>(out_idx));
  return cx::finish(e);
}

namespace {
__global__ void pack_cat2_f32_kernel(const float* __restrict__ a,
                                     const float* __restrict__ b,
                                     float* __restrict__ out, int rows, int H) {
  const long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
  const long long total = static_cast<long long>(rows) * 2 * H;
  if (idx >= total) return;
  const int r = static_cast<int>(idx / (2 * H));
  const int c = static_cast<int>(idx % (2 * H));
  out[idx] = (c < H) ? a[static_cast<size_t>(r) * H + c]
                     : b[static_cast<size_t>(r) * H + (c - H)];
}
}  // namespace

extern "C" int coffin_pack_cat2_f32(const void* a, const void* b, void* out,
                                    int rows, int H, void* stream, char* err,
                                    int errlen) {
  const cx::Err e{err, errlen};
  if (!a || !b || !out || rows <= 0 || H <= 0) return cx::fail(e, "pack_cat2 bad args");
  const long long total = static_cast<long long>(rows) * 2 * H;
  const int blocks = static_cast<int>((total + 255) / 256);
  pack_cat2_f32_kernel<<<dim3(static_cast<unsigned>(blocks)), 256, 0,
                          reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(a), static_cast<const float*>(b),
      static_cast<float*>(out), rows, H);
  return cx::finish(e);
}

namespace {
// Race-free small-T causal depthwise conv1d + SiLU: one thread per channel keeps
// the 3-tap ring in registers across t=0..T-1 and emits per-step checkpoints.
__global__ void conv_seq_ckpt_kernel(const float* __restrict__ w,
                                     const float* __restrict__ x,
                                     float* __restrict__ state,
                                     float* __restrict__ out,
                                     float* __restrict__ ckpt,
                                     int C, int T, long long ldx) {
  const int c = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) +
                static_cast<int>(threadIdx.x);
  if (c >= C) return;
  const float w0 = w[c * 4 + 0], w1 = w[c * 4 + 1];
  const float w2 = w[c * 4 + 2], w3 = w[c * 4 + 3];
  float s0 = state[c * 3 + 0], s1 = state[c * 3 + 1], s2 = state[c * 3 + 2];
  for (int t = 0; t < T; ++t) {
    const float x3 = x[static_cast<size_t>(t) * ldx + c];
    const float acc = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x3 * w3)));
    out[static_cast<size_t>(t) * C + c] = acc / (1.f + __expf(-acc));
    s0 = s1; s1 = s2; s2 = x3;
    float* dst = ckpt + (static_cast<size_t>(t) * C + c) * 3;
    dst[0] = s0; dst[1] = s1; dst[2] = s2;
  }
  state[c * 3 + 0] = s0;
  state[c * 3 + 1] = s1;
  state[c * 3 + 2] = s2;
}
}  // namespace

extern "C" int coffin_conv_seq_ckpt(const void* w, const void* x, void* state,
                                    void* out, void* ckpt, int C, int T,
                                    long long ldx, void* stream, char* err,
                                    int errlen) {
  const cx::Err e{err, errlen};
  if (!w || !x || !state || !out || !ckpt || C <= 0 || T <= 0 || ldx < C) {
    return cx::fail(e, "conv_seq_ckpt bad args");
  }
  const int blocks = (C + 255) / 256;
  conv_seq_ckpt_kernel<<<dim3(static_cast<unsigned>(blocks)), 256, 0,
                          reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(w), static_cast<const float*>(x),
      static_cast<float*>(state), static_cast<float*>(out),
      static_cast<float*>(ckpt), C, T, ldx);
  return cx::finish(e);
}

namespace {

__device__ __forceinline__ float q35_w4_dot8(uint32_t pk, const __half2* xp, __half2 h_bias) {
  uint32_t u0 = ((pk & 0xFu) | ((pk & 0xF0u) << 12)) | 0x64006400u;
  uint32_t u1 = (((pk >> 8) & 0xFu) | (((pk >> 8) & 0xF0u) << 12)) | 0x64006400u;
  uint32_t u2 = (((pk >> 16) & 0xFu) | (((pk >> 16) & 0xF0u) << 12)) | 0x64006400u;
  uint32_t u3 = (((pk >> 24) & 0xFu) | (((pk >> 24) & 0xF0u) << 12)) | 0x64006400u;
  __half2 p = __hmul2(__hadd2(*reinterpret_cast<__half2*>(&u0), h_bias), xp[0]);
  p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u1), h_bias), xp[1], p);
  p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u2), h_bias), xp[2], p);
  p = __hfma2(__hadd2(*reinterpret_cast<__half2*>(&u3), h_bias), xp[3], p);
  const float2 pf = __half22float2(p);
  return pf.x + pf.y;
}

__device__ __forceinline__ float q35_warp_sum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
  return v;
}

// Small-batch (2 <= T <= 32) MoE gate_up+silu for both routed and shared experts.
// inter_all layout: [T, top_k + 1, I] fp16; j == top_k is the shared expert.
__global__ void moe_w4_smallm_gu_kernel(
    const uint32_t* __restrict__ gu_w4, const __half* __restrict__ gu_gs,
    const uint32_t* __restrict__ sh_gu_w4, const __half* __restrict__ sh_gu_gs,
    const __half* __restrict__ x_f16, const int32_t* __restrict__ sel,
    __half* __restrict__ inter_all, int top_k, int I, int H) {
  const int wid = static_cast<int>(threadIdx.x) >> 5;
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int slot = static_cast<int>(blockIdx.y);
  const int t = slot / (top_k + 1);
  const int j = slot % (top_k + 1);
  const int i = static_cast<int>(blockIdx.x) * 8 + wid;
  const int k8 = H >> 3;
  const int ng = H >> 7;
  const bool is_sh = (j == top_k);
  const size_t e = is_sh ? 0 : static_cast<size_t>(sel[t * top_k + j]);
  const size_t row = static_cast<size_t>(i < I ? i : 0);
  const uint32_t* wg = (is_sh ? sh_gu_w4 : gu_w4 + e * (2 * I) * k8) + row * k8;
  const uint32_t* wu = wg + static_cast<size_t>(I) * k8;
  const __half* sg = (is_sh ? sh_gu_gs : gu_gs + e * (2 * I) * ng) + row * ng;
  const __half* su = sg + static_cast<size_t>(I) * ng;
  const __half* xt = x_f16 + static_cast<size_t>(t) * H;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);
  float ag = 0.f, au = 0.f;
  for (int k = lane; k < k8; k += 32) {
    const int off = k * 8;
    const __half2* xp = reinterpret_cast<const __half2*>(xt + off);
    ag = fmaf(q35_w4_dot8(wg[k], xp, h_bias), __half2float(sg[off >> 7]), ag);
    au = fmaf(q35_w4_dot8(wu[k], xp, h_bias), __half2float(su[off >> 7]), au);
  }
  ag = q35_warp_sum(ag);
  au = q35_warp_sum(au);
  if (i < I && lane == 0) {
    const float a = ag / (1.f + __expf(-ag));
    inter_all[slot * I + i] = __float2half_rn(a * au);
  }
}

// Small-batch fused down + shared expert gate + weighted sum -> out_f32 [T, H].
__global__ void moe_w4_smallm_dn_kernel(
    const uint32_t* __restrict__ dn_w4, const __half* __restrict__ dn_gs,
    const uint32_t* __restrict__ sh_dn_w4, const __half* __restrict__ sh_dn_gs,
    const __half* __restrict__ inter_all, const int32_t* __restrict__ sel,
    const float* __restrict__ wgt, const float* __restrict__ x_f32,
    const float* __restrict__ sh_gate_w, float* __restrict__ out_f32,
    int top_k, int H, int I) {
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int t = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(blockIdx.x) * 8 + wid;
  const int k8 = I >> 3;
  const int ng = I >> 7;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);

  __shared__ float red[8];
  __shared__ float s_gs;
  float gdot = 0.f;
  const float* xr = x_f32 + static_cast<size_t>(t) * H;
  for (int k = tid; k < H; k += 256) gdot = fmaf(xr[k], sh_gate_w[k], gdot);
  gdot = q35_warp_sum(gdot);
  if (lane == 0) red[wid] = gdot;
  __syncthreads();
  if (wid == 0) {
    float tot = (lane < 8) ? red[lane] : 0.f;
    tot = q35_warp_sum(tot);
    if (lane == 0) s_gs = 1.f / (1.f + __expf(-tot));
  }
  __syncthreads();

  const size_t base_slot = static_cast<size_t>(t) * (top_k + 1);
  const float gs = s_gs;
  // Distributive property: sum_j w_j * sum_lanes(p_j) == sum_lanes(sum_j w_j * p_j)
  // -> a single warp reduction per output element instead of top_k + 1 reductions.
  float lane_total = 0.f;
  if (d < H) {
    const size_t rd = static_cast<size_t>(d);
    {
      const uint32_t* wd = sh_dn_w4 + rd * k8;
      const __half* sd = sh_dn_gs + rd * ng;
      const __half* xh = inter_all + (base_slot + top_k) * I;
      float acc = 0.f;
      for (int k = lane; k < k8; k += 32) {
        const int off = k * 8;
        acc = fmaf(q35_w4_dot8(wd[k], reinterpret_cast<const __half2*>(xh + off), h_bias),
                   __half2float(sd[off >> 7]), acc);
      }
      lane_total = fmaf(gs, acc, lane_total);
    }
    for (int j = 0; j < top_k; ++j) {
      const int e = sel[t * top_k + j];
      const uint32_t* wd = dn_w4 + (static_cast<size_t>(e) * H + rd) * k8;
      const __half* sd = dn_gs + (static_cast<size_t>(e) * H + rd) * ng;
      const __half* xj = inter_all + (base_slot + j) * I;
      const float wj = wgt[t * top_k + j];
      float acc = 0.f;
      for (int k = lane; k < k8; k += 32) {
        const int off = k * 8;
        acc = fmaf(q35_w4_dot8(wd[k], reinterpret_cast<const __half2*>(xj + off), h_bias),
                   __half2float(sd[off >> 7]), acc);
      }
      lane_total = fmaf(wj, acc, lane_total);
    }
  }
  lane_total = q35_warp_sum(lane_total);
  if (d < H && lane == 0) out_f32[static_cast<size_t>(t) * H + d] = lane_total;
}

// Small-batch fused down + shared expert gate + weighted sum -> out_f32 [T, H].

// Qwen3.6 top_k=8, I=512 fast path: preload all 9 experts' weights into registers first
// so all 18 loads per lane are in flight simultaneously, then one warp reduction per d.
__global__ __launch_bounds__(256) void moe_w4_smallm_dn8_pre_kernel(
    const uint32_t* __restrict__ dn_w4, const __half* __restrict__ dn_gs,
    const uint32_t* __restrict__ sh_dn_w4, const __half* __restrict__ sh_dn_gs,
    const __half* __restrict__ inter_all, const int32_t* __restrict__ sel,
    const float* __restrict__ wgt, const float* __restrict__ x_f32,
    const float* __restrict__ sh_gate_w, float* __restrict__ out_f32, int H) {
  constexpr int I = 512;
  const int tid = static_cast<int>(threadIdx.x);
  const int wid = tid >> 5;
  const int lane = tid & 31;
  const int t = static_cast<int>(blockIdx.y);
  const int d = static_cast<int>(blockIdx.x) * 8 + wid;
  const size_t row0 = static_cast<size_t>(d);
  uint32_t pw[9][2];
  float sv[9][2];
  float wj[9];
#pragma unroll
  for (int j = 0; j < 9; ++j) {
    const bool is_sh = (j == 8);
    const size_t e = is_sh ? 0 : static_cast<size_t>(sel[t * 8 + j]);
    const size_t row = is_sh ? row0 : e * H + row0;
    const uint32_t* wd = is_sh ? sh_dn_w4 : dn_w4;
    const __half* sd = is_sh ? sh_dn_gs : dn_gs;
    const uint32_t* wr = wd + row * 64;
    pw[j][0] = wr[lane];
    pw[j][1] = wr[lane + 32];
    const __half* sr = sd + row * 4 + (lane >> 4);
    sv[j][0] = __half2float(sr[0]);
    sv[j][1] = __half2float(sr[2]);
    wj[j] = is_sh ? 0.f : wgt[t * 8 + j];
  }

  __shared__ float red[8];
  __shared__ float s_gs;
  float gdot = 0.f;
  const float* xr = x_f32 + static_cast<size_t>(t) * H;
  for (int k = tid; k < H; k += 256) gdot = fmaf(xr[k], sh_gate_w[k], gdot);
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) gdot += __shfl_down_sync(0xffffffffu, gdot, o);
  if (lane == 0) red[wid] = gdot;
  __syncthreads();
  if (wid == 0) {
    float tot = (lane < 8) ? red[lane] : 0.f;
    tot = q35_warp_sum(tot);
    if (lane == 0) s_gs = 1.f / (1.f + __expf(-tot));
  }
  __syncthreads();
  wj[8] = s_gs;

  float total = 0.f;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);
  const size_t base_slot = static_cast<size_t>(t) * 9;
  if (d < H) {
#pragma unroll
    for (int j = 0; j < 9; ++j) {
      const __half* xh = inter_all + (base_slot + j) * I;
      float p0 = q35_w4_dot8(pw[j][0], reinterpret_cast<const __half2*>(xh + lane * 8), h_bias);
      float p1 = q35_w4_dot8(pw[j][1], reinterpret_cast<const __half2*>(xh + (lane + 32) * 8), h_bias);
      float pj = fmaf(p0, sv[j][0], p1 * sv[j][1]);
      total = fmaf(wj[j], pj, total);
    }
  }
  total = q35_warp_sum(total);
  if (d < H && lane == 0) out_f32[static_cast<size_t>(t) * H + d] = total;
}

}  // namespace

extern "C" int coffin_moe_smallm_gu_silu(
    const void* gu_w4, const void* gu_gs, const void* sh_gu_w4, const void* sh_gu_gs,
    const void* x_f16, const void* sel_i32, void* inter_all,
    int T, int top_k, int I, int H, void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!gu_w4 || !gu_gs || !sh_gu_w4 || !sh_gu_gs || !x_f16 || !sel_i32 || !inter_all ||
      T <= 0 || top_k <= 0 || I <= 0 || H <= 0) {
    return cx::fail(e, "moe_smallm_gu_silu bad args");
  }
  const dim3 grid(static_cast<unsigned>((I + 7) / 8),
                  static_cast<unsigned>(T * (top_k + 1)));
  moe_w4_smallm_gu_kernel<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint32_t*>(gu_w4), static_cast<const __half*>(gu_gs),
      static_cast<const uint32_t*>(sh_gu_w4), static_cast<const __half*>(sh_gu_gs),
      static_cast<const __half*>(x_f16), static_cast<const int32_t*>(sel_i32),
      static_cast<__half*>(inter_all), top_k, I, H);
  return cx::finish(e);
}

extern "C" int coffin_moe_smallm_down(
    const void* dn_w4, const void* dn_gs, const void* sh_dn_w4, const void* sh_dn_gs,
    const void* inter_all, const void* sel_i32, const void* wgt_f32,
    const void* x_f32, const void* sh_gate_w, void* out_f32,
    int T, int top_k, int H, int I, void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!dn_w4 || !dn_gs || !sh_dn_w4 || !sh_dn_gs || !inter_all || !sel_i32 || !wgt_f32 ||
      !x_f32 || !sh_gate_w || !out_f32 || T <= 0 || top_k <= 0 || H <= 0 || I <= 0) {
    return cx::fail(e, "moe_smallm_down bad args");
  }
  const dim3 grid(static_cast<unsigned>((H + 7) / 8), static_cast<unsigned>(T));
  if (top_k == 8 && I == 512) {
    moe_w4_smallm_dn8_pre_kernel<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const uint32_t*>(dn_w4), static_cast<const __half*>(dn_gs),
        static_cast<const uint32_t*>(sh_dn_w4), static_cast<const __half*>(sh_dn_gs),
        static_cast<const __half*>(inter_all), static_cast<const int32_t*>(sel_i32),
        static_cast<const float*>(wgt_f32), static_cast<const float*>(x_f32),
        static_cast<const float*>(sh_gate_w), static_cast<float*>(out_f32), H);
    return cx::finish(e);
  }
  moe_w4_smallm_dn_kernel<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint32_t*>(dn_w4), static_cast<const __half*>(dn_gs),
      static_cast<const uint32_t*>(sh_dn_w4), static_cast<const __half*>(sh_dn_gs),
      static_cast<const __half*>(inter_all), static_cast<const int32_t*>(sel_i32),
      static_cast<const float*>(wgt_f32), static_cast<const float*>(x_f32),
      static_cast<const float*>(sh_gate_w), static_cast<float*>(out_f32), top_k, H, I);
  return cx::finish(e);
}

namespace {

// Multi-row W4G128 GEMV for 2 <= rows <= 8: 2 weight rows per 32-lane group, 32-bit aligned
// weight/scale loads and __hfma2 unpack so each weight word is fetched once for all M rows.
template <int M>
__global__ __launch_bounds__(256) void gemv_w4_mrow_kernel(const uint32_t* __restrict__ w4,
                                                          const __half* __restrict__ gs,
                                                          const __half* __restrict__ xh,
                                                          float* __restrict__ y, int N, int K) {
  constexpr int TPR = 32, WT = 2, U = 2;
  constexpr int RPB = (256 / TPR) * WT;
  const int tid = static_cast<int>(threadIdx.x);
  const int rloc = tid / TPR;
  const int tid_r = tid & (TPR - 1);
  const int r = blockIdx.x * RPB + rloc * WT;
  const int k8 = K >> 3;
  const int ng = K >> 7;
  const __half2 h_bias = __floats2half2_rn(-1032.f, -1032.f);
  float acc[WT][M];
#pragma unroll
  for (int w = 0; w < WT; ++w)
#pragma unroll
    for (int m = 0; m < M; ++m) acc[w][m] = 0.f;

  for (int k = tid_r; k < k8; k += U * TPR) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      int kk = k + u * TPR;
      if (kk < k8) {
        // CoreX clang miscompiles IV strength reduction of (kk >> 4) when a lane's kk
        // stride exceeds 16; opaque kk keeps gs indexing exact (zero instructions).
        asm volatile("" : "+r"(kk));
        const int off = kk * 8;
        __half2 wv[WT][4];
        float sv[WT];
#pragma unroll
        for (int w = 0; w < WT; ++w) {
          const bool ok = (r + w) < N;
          const size_t rr = ok ? static_cast<size_t>(r + w) : 0;
          const uint32_t pk = w4[rr * k8 + kk];
          const size_t gi = rr * ng + (kk >> 4);
          const uint32_t gv = reinterpret_cast<const uint32_t*>(gs)[gi >> 1];
          const uint16_t hv = (gi & 1) ? static_cast<uint16_t>(gv >> 16)
                                       : static_cast<uint16_t>(gv & 0xFFFFu);
          sv[w] = ok ? __half2float(*reinterpret_cast<const __half*>(&hv)) : 0.f;
          const uint32_t q0 = ((pk & 0xFu) | ((pk & 0xF0u) << 12)) | 0x64006400u;
          const uint32_t q1 = (((pk >> 8) & 0xFu) | (((pk >> 8) & 0xF0u) << 12)) | 0x64006400u;
          const uint32_t q2 = (((pk >> 16) & 0xFu) | (((pk >> 16) & 0xF0u) << 12)) | 0x64006400u;
          const uint32_t q3 = (((pk >> 24) & 0xFu) | (((pk >> 24) & 0xF0u) << 12)) | 0x64006400u;
          wv[w][0] = __hadd2(*reinterpret_cast<const __half2*>(&q0), h_bias);
          wv[w][1] = __hadd2(*reinterpret_cast<const __half2*>(&q1), h_bias);
          wv[w][2] = __hadd2(*reinterpret_cast<const __half2*>(&q2), h_bias);
          wv[w][3] = __hadd2(*reinterpret_cast<const __half2*>(&q3), h_bias);
        }
#pragma unroll
        for (int m = 0; m < M; ++m) {
          const __half2* xp = reinterpret_cast<const __half2*>(xh + static_cast<size_t>(m) * K + off);
          const __half2 x0 = xp[0], x1 = xp[1], x2 = xp[2], x3 = xp[3];
#pragma unroll
          for (int w = 0; w < WT; ++w) {
            __half2 p = __hmul2(wv[w][0], x0);
            p = __hfma2(wv[w][1], x1, p);
            p = __hfma2(wv[w][2], x2, p);
            p = __hfma2(wv[w][3], x3, p);
            const float2 pf = __half22float2(p);
            acc[w][m] = fmaf(pf.x + pf.y, sv[w], acc[w][m]);
          }
        }
      }
    }
  }

#pragma unroll
  for (int w = 0; w < WT; ++w) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
#pragma unroll
      for (int o = (TPR >> 1); o > 0; o >>= 1) {
        acc[w][m] += __shfl_down_sync(0xffffffffu, acc[w][m], o);
      }
      if (r + w < N && tid_r == 0) y[static_cast<size_t>(m) * N + (r + w)] = acc[w][m];
    }
  }
}

template <int M>
void launch_w4_mrow(const void* w4, const void* gs, const void* xh, void* y,
                    long long N, long long K, void* stream) {
  constexpr int RPB = 16;  // (256 / 32) * 2
  const int blocks = static_cast<int>((N + RPB - 1) / RPB);
  gemv_w4_mrow_kernel<M><<<dim3(static_cast<unsigned>(blocks), 1), 256, 0,
                           reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const uint32_t*>(w4), static_cast<const __half*>(gs),
      static_cast<const __half*>(xh), static_cast<float*>(y),
      static_cast<int>(N), static_cast<int>(K));
}

}  // namespace

extern "C" int coffin_gemv_w4_mrow(const void* w4, const void* gs, const void* xh,
                                   void* y, long long N, long long K, int rows,
                                   void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!w4 || !gs || !xh || !y || N <= 0 || K <= 0 || (K & 127) || rows <= 0 || rows > 8 ||
      (reinterpret_cast<uintptr_t>(gs) & 3u) != 0 ||
      (reinterpret_cast<uintptr_t>(xh) & 3u) != 0) {
    return cx::fail(e, "gemv_w4_mrow bad args");
  }
  switch (rows) {
    case 1: launch_w4_mrow<1>(w4, gs, xh, y, N, K, stream); break;
    case 2: launch_w4_mrow<2>(w4, gs, xh, y, N, K, stream); break;
    case 3: launch_w4_mrow<3>(w4, gs, xh, y, N, K, stream); break;
    case 4: launch_w4_mrow<4>(w4, gs, xh, y, N, K, stream); break;
    case 5: launch_w4_mrow<5>(w4, gs, xh, y, N, K, stream); break;
    case 6: launch_w4_mrow<6>(w4, gs, xh, y, N, K, stream); break;
    case 7: launch_w4_mrow<7>(w4, gs, xh, y, N, K, stream); break;
    default: launch_w4_mrow<8>(w4, gs, xh, y, N, K, stream); break;
  }
  return cx::finish(e);
}

namespace {

template <int M, int U, int W>
__global__ void gemm_i8_bf16x_multi_kernel(const int8_t* __restrict__ wtn,
                                          const uint16_t* __restrict__ x,
                                          const float* __restrict__ scale,
                                          float* __restrict__ y,
                                          int N, int K) {
  const int lane = static_cast<int>(threadIdx.x) & 31;
  const int grp = static_cast<int>(threadIdx.x) >> 5;
  const int n0 = (static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) + grp) * W;
  if (n0 >= N) return;

  const int8_t* row[W];
#pragma unroll
  for (int w = 0; w < W; ++w) row[w] = wtn + static_cast<size_t>(n0 + w) * K;

  float acc[M][W];
#pragma unroll
  for (int m = 0; m < M; ++m)
#pragma unroll
    for (int w = 0; w < W; ++w) acc[m][w] = 0.f;

  const int step = 32 * 4;
  const int steps = K / step;
  for (int s = 0; s < steps; s += U) {
#pragma unroll
    for (int u = 0; u < U; ++u) {
      const int ss = s + u;
      const int s_safe = (ss < steps) ? ss : (steps - 1);
      const int off = s_safe * step + lane * 4;
      int w4i[W][4];
      int x4i[M][4];
#pragma unroll
      for (int w = 0; w < W; ++w) {
        const uint32_t u32 = *reinterpret_cast<const uint32_t*>(row[w] + off);
        w4i[w][0] = static_cast<int8_t>(u32 & 0xFF);
        w4i[w][1] = static_cast<int8_t>((u32 >> 8) & 0xFF);
        w4i[w][2] = static_cast<int8_t>((u32 >> 16) & 0xFF);
        w4i[w][3] = static_cast<int8_t>((u32 >> 24) & 0xFF);
      }
#pragma unroll
      for (int m = 0; m < M; ++m) {
        uint16_t xv[4];
        *reinterpret_cast<unsigned long long*>(xv) =
            *reinterpret_cast<const unsigned long long*>(x + static_cast<size_t>(m) * K + off);
        x4i[m][0] = static_cast<int>(xv[0]) << 16;
        x4i[m][1] = static_cast<int>(xv[1]) << 16;
        x4i[m][2] = static_cast<int>(xv[2]) << 16;
        x4i[m][3] = static_cast<int>(xv[3]) << 16;
      }
#pragma unroll
      for (int m = 0; m < M; ++m) {
#pragma unroll
        for (int w = 0; w < W; ++w) {
          acc[m][w] = fmaf(static_cast<float>(w4i[w][0]), __uint_as_float(static_cast<uint32_t>(x4i[m][0])), acc[m][w]);
          acc[m][w] = fmaf(static_cast<float>(w4i[w][1]), __uint_as_float(static_cast<uint32_t>(x4i[m][1])), acc[m][w]);
          acc[m][w] = fmaf(static_cast<float>(w4i[w][2]), __uint_as_float(static_cast<uint32_t>(x4i[m][2])), acc[m][w]);
          acc[m][w] = fmaf(static_cast<float>(w4i[w][3]), __uint_as_float(static_cast<uint32_t>(x4i[m][3])), acc[m][w]);
        }
      }
    }
  }

#pragma unroll
  for (int w = 0; w < W; ++w) {
#pragma unroll
    for (int m = 0; m < M; ++m) {
      float v = acc[m][w];
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
      if (lane == 0 && n0 + w < N) y[static_cast<size_t>(m) * N + (n0 + w)] = v * scale[n0 + w];
    }
  }
}

template <int M>
void launch_i8_mrow(const int8_t* w, const uint16_t* x, const float* s, float* y,
                    int N, int K, cudaStream_t st) {
  const int grps = 8;  // 256 threads = 8 warps
  const int W = (N >= 256) ? 2 : 1;
  if (W == 2) {
    const int blocks = (N + 2 * grps - 1) / (2 * grps);
    gemm_i8_bf16x_multi_kernel<M, 4, 2><<<dim3((unsigned)blocks), 256, 0, st>>>(w, x, s, y, N, K);
  } else {
    const int blocks = (N + grps - 1) / grps;
    gemm_i8_bf16x_multi_kernel<M, 4, 1><<<dim3((unsigned)blocks), 256, 0, st>>>(w, x, s, y, N, K);
  }
}

}  // namespace

extern "C" int coffin_gemm_i8_bf16x_m(const void* wtn, const void* x_bf16, const void* scale,
                                      void* y_f32, long long N, long long K, int rows,
                                      void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!wtn || !x_bf16 || !scale || !y_f32 || N <= 0 || K <= 0 || (K & 127) || rows <= 0 || rows > 8) {
    return cx::fail(e, "gemm_i8_bf16x_m bad args");
  }
  const int8_t* w = static_cast<const int8_t*>(wtn);
  const uint16_t* x = static_cast<const uint16_t*>(x_bf16);
  const float* s = static_cast<const float*>(scale);
  float* y = static_cast<float*>(y_f32);
  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  switch (rows) {
    case 1: launch_i8_mrow<1>(w, x, s, y, (int)N, (int)K, cs); break;
    case 2: launch_i8_mrow<2>(w, x, s, y, (int)N, (int)K, cs); break;
    case 3: launch_i8_mrow<3>(w, x, s, y, (int)N, (int)K, cs); break;
    case 4: launch_i8_mrow<4>(w, x, s, y, (int)N, (int)K, cs); break;
    case 5: launch_i8_mrow<5>(w, x, s, y, (int)N, (int)K, cs); break;
    case 6: launch_i8_mrow<6>(w, x, s, y, (int)N, (int)K, cs); break;
    case 7: launch_i8_mrow<7>(w, x, s, y, (int)N, (int)K, cs); break;
    default: launch_i8_mrow<8>(w, x, s, y, (int)N, (int)K, cs); break;
  }
  return cx::finish(e);
}
