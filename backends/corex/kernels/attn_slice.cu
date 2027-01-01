// @file attn_slice.cu
// @brief 流式分页注意力 C ABI 包装（decode split-K + combine + prefill）。

#include <cuda_runtime.h>
#include <cstdint>

#include "attn_slice.cuh"
#include "corex_tensor.h"

extern "C" int coffin_attn_slice_split(const void* q, const void* kc, const void* vc,
                                       const void* ks, const void* vs,
                                       const void* slots, void* part_acc,
                                       void* part_ml, int n, int nh, int nkv, int hd,
                                       int rep, int split, float scale, void* stream,
                                       char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (q == nullptr || kc == nullptr || vc == nullptr || ks == nullptr || vs == nullptr ||
      slots == nullptr || part_acc == nullptr || part_ml == nullptr) {
    return cx::fail(e, "attn_slice_split needs non-null pointers");
  }
  if (n <= 0 || nh <= 0 || nkv <= 0 || hd <= 0 || rep <= 0 || split <= 0) {
    return cx::fail(e, "attn_slice_split bad dims n=%d nh=%d nkv=%d hd=%d rep=%d split=%d",
                    n, nh, nkv, hd, rep, split);
  }
  if (nh != nkv * rep) {
    return cx::fail(e, "nh=%d is not nkv=%d times rep=%d", nh, nkv, rep);
  }
  if (hd > 4 * 256) {
    return cx::fail(e, "attn_slice_split hd=%d exceeds 1024", hd);
  }
  const int threads = attn_threads(hd);
  const size_t shmem = static_cast<size_t>(2 * CX_KEY_BLOCK + hd + threads) * sizeof(float);
  const int aligned16 = ((hd & 15) == 0 && (reinterpret_cast<uintptr_t>(kc) & 15u) == 0) ? 1 : 0;
  attn_slice_split_kernel<<<dim3(static_cast<unsigned>(nh), static_cast<unsigned>(split)),
                            threads, shmem, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(q), static_cast<const int8_t*>(kc),
      static_cast<const int8_t*>(vc), static_cast<const float*>(ks),
      static_cast<const float*>(vs), static_cast<const int64_t*>(slots),
      static_cast<float*>(part_acc), static_cast<float*>(part_ml), n, nh, nkv, hd,
      rep, split, scale, aligned16);
  return cx::finish(e);
}

// A warp obtains all split statistics at once. Accumulate in the original
// split order so the only parallel reduction here is the exact maximum.
__global__ void attn_combine_256_kernel(const float* __restrict__ part_acc,
                                       const float* __restrict__ part_ml,
                                       const float* __restrict__ gate,
                                       float* __restrict__ out, int split) {
  const int h = blockIdx.x;
  const int d = blockIdx.y * 64 + threadIdx.x;
  const int lane = threadIdx.x & 31;
  const int at = h * split;
  const float ms = lane < split ? part_ml[(at + lane) * 2] : CX_NO_MAX;
  const float ls = lane < split ? part_ml[(at + lane) * 2 + 1] : 0.f;
  float m = ms;
#pragma unroll
  for (int i = 16; i > 0; i >>= 1)
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, i));
  const float w = ls > 0.f ? __expf(ms - m) : 0.f;
  float l = 0.f, num = 0.f;
#pragma unroll 8
  for (int i = 0; i < split; ++i) {
    const float wi = __shfl_sync(0xffffffffu, w, i);
    const float li = __shfl_sync(0xffffffffu, ls, i);
    if (li > 0.f) {
      l += li * wi;
      num = fmaf(part_acc[(at + i) * 256 + d], wi, num);
    }
  }
  const float inv_l = l > 0.f ? 1.f / l : 0.f;
  const float g = 1.f / (1.f + __expf(-gate[h * 256 + d]));
  out[h * 256 + d] = (num * inv_l) * g;
}

extern "C" int coffin_attn_combine(const void* part_acc, const void* part_ml,
                                   const void* gate, void* out, int nh, int hd,
                                   int split, void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (part_acc == nullptr || part_ml == nullptr || gate == nullptr || out == nullptr) {
    return cx::fail(e, "attn_combine needs non-null pointers");
  }
  if (nh <= 0 || hd <= 0 || split <= 0) {
    return cx::fail(e, "attn_combine bad dims nh=%d hd=%d split=%d", nh, hd, split);
  }
  const int threads = attn_threads(hd);
  if (hd == 256 && split <= 32) {
    attn_combine_256_kernel<<<dim3(nh, 4), 64, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(part_acc), static_cast<const float*>(part_ml),
        static_cast<const float*>(gate), static_cast<float*>(out), split);
    return cx::finish(e);
  }
  attn_combine_kernel<<<dim3(static_cast<unsigned>(nh)), threads, 0,
                        reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(part_acc), static_cast<const float*>(part_ml),
      static_cast<const float*>(gate), static_cast<float*>(out), nh, hd, split);
  return cx::finish(e);
}

extern "C" int coffin_attn_slice(const void* q, const void* gate, const void* kc,
                                 const void* vc, const void* ks, const void* vs,
                                 void* out, const void* slots, int n, int nh, int nkv,
                                 int hd, int rep, float scale, void* stream,
                                 char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (q == nullptr || gate == nullptr || kc == nullptr || vc == nullptr ||
      ks == nullptr || vs == nullptr || out == nullptr) {
    return cx::fail(e, "attn_slice needs non-null q/gate/k/v/ks/vs/out");
  }
  if (n < 0 || nh <= 0 || nkv <= 0 || hd <= 0 || rep <= 0) {
    return cx::fail(e, "attn_slice got n=%d nh=%d nkv=%d hd=%d rep=%d", n, nh, nkv, hd,
                    rep);
  }
  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  if (n == 0) {
    // 修复旧实现直接解引用设备指针导致的段错误：走异步设备清零。
    cudaMemsetAsync(out, 0, static_cast<size_t>(nh) * hd * sizeof(float), cs);
    return cx::finish(e);
  }
  if (slots == nullptr) return cx::fail(e, "attn_slice needs a slots mapping");
  if (nh != nkv * rep) {
    return cx::fail(e, "nh=%d is not nkv=%d times rep=%d", nh, nkv, rep);
  }
  // 兼容旧单核入口：causal=0，单行 attend 全部 n 个历史槽位，常量 smem 不爆 64 KB。
  const int threads = attn_threads(hd);
  const size_t shmem = static_cast<size_t>(2 * CX_PREFILL_KEY_BLOCK + hd + threads) * sizeof(float);
  const int aligned16 = ((hd & 15) == 0 && (reinterpret_cast<uintptr_t>(kc) & 15u) == 0) ? 1 : 0;
  attn_prefill_kernel<<<dim3(static_cast<unsigned>(nh), 1u), threads, shmem, cs>>>(
      static_cast<const float*>(q), static_cast<const float*>(gate),
      static_cast<const int8_t*>(kc), static_cast<const int8_t*>(vc),
      static_cast<const float*>(ks), static_cast<const float*>(vs),
      static_cast<float*>(out), static_cast<const int64_t*>(slots), n, nh, nkv, hd,
      rep, scale, aligned16, 0, 0);
  return cx::finish(e);
}

extern "C" int coffin_attn_prefill(const void* q, const void* gate, const void* kc,
                                   const void* vc, const void* ks, const void* vs,
                                   void* out, const void* slots, int q_rows, int nh,
                                   int nkv, int hd, int rep, int q_off, float scale,
                                   void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (q == nullptr || gate == nullptr || kc == nullptr || vc == nullptr || ks == nullptr ||
      vs == nullptr || out == nullptr || slots == nullptr) {
    return cx::fail(e, "attn_prefill needs non-null q/gate/kc/vc/ks/vs/out/slots");
  }
  if (q_rows <= 0 || nh <= 0 || nkv <= 0 || hd <= 0) {
    return cx::fail(e, "attn_prefill got q_rows=%d nh=%d nkv=%d hd=%d", q_rows, nh, nkv, hd);
  }
  if (rep <= 0 || rep > nh) return cx::fail(e, "attn_prefill rep=%d invalid", rep);
  if (nh != nkv * rep) {
    return cx::fail(e, "nh=%d is not nkv=%d times rep=%d", nh, nkv, rep);
  }
  if (hd > 4 * 256) {
    return cx::fail(e, "attn_prefill hd=%d exceeds 1024", hd);
  }
  const int threads = attn_threads(hd);
  const size_t smem = static_cast<size_t>(2 * CX_PREFILL_KEY_BLOCK + hd + threads) * sizeof(float);
  const int aligned16 = ((hd & 15) == 0 && (reinterpret_cast<uintptr_t>(kc) & 15u) == 0) ? 1 : 0;
  attn_prefill_kernel<<<dim3(static_cast<unsigned>(nh), static_cast<unsigned>(q_rows)),
                        threads, smem, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(q), static_cast<const float*>(gate),
      static_cast<const int8_t*>(kc), static_cast<const int8_t*>(vc),
      static_cast<const float*>(ks), static_cast<const float*>(vs),
      static_cast<float*>(out), static_cast<const int64_t*>(slots), q_rows, nh, nkv,
      hd, rep, scale, aligned16, q_off, 1);
  return cx::finish(e);
}

// 短上下文单 token decode 核（n <= 256）：无 KEY_BLOCK 循环、单趟在线 softmax。
__global__ void attn_decode_short_kernel(const float* __restrict__ q,
                                         const float* __restrict__ gate,
                                         const int8_t* __restrict__ kc,
                                         const int8_t* __restrict__ vc,
                                         const float* __restrict__ ks,
                                         const float* __restrict__ vs,
                                         const int64_t* __restrict__ slots,
                                         float* __restrict__ out,
                                         int n, int nh, int nkv, int hd, int rep,
                                         float scale, int aligned16) {
  const int h = blockIdx.x;
  const int kh = h / rep;
  const int t = threadIdx.x;
  const int nt = blockDim.x;
  extern __shared__ float sh[];
  float* scores = sh;                  // [n] (n <= 256)
  float* qs = sh + n;                  // [hd]
  float* red = qs + hd;                // [nt]

  const float* qh = q + static_cast<size_t>(h) * hd;
  for (int d = t; d < hd; d += nt) qs[d] = qh[d];
  __syncthreads();

  float lmax = CX_NO_MAX;
  for (int j = t; j < n; j += nt) {
    const int row_id = static_cast<int>(slots[j]) * nkv + kh;
    const int8_t* kr = kc + static_cast<size_t>(row_id) * hd;
    const float sc = dot_k_i8(qs, kr, hd, aligned16) * ks[row_id] * scale;
    scores[j] = sc;
    lmax = fmaxf(lmax, sc);
  }
  const float mx = block_reduce(lmax, red, true);
  float lsum = 0.f;
  for (int j = t; j < n; j += nt) {
    const float e = __expf(scores[j] - mx);
    scores[j] = e;
    lsum += e;
  }
  const float denom = block_reduce(lsum, red, false);
  const float inv = denom > 0.f ? 1.f / denom : 0.f;

  for (int d = t; d < hd; d += nt) {
    float acc = 0.f;
    for (int j = 0; j < n; ++j) {
      const int row_id = static_cast<int>(slots[j]) * nkv + kh;
      acc = fmaf(scores[j] * vs[row_id],
                 static_cast<float>(vc[static_cast<size_t>(row_id) * hd + d]), acc);
    }
    const float g = 1.f / (1.f + __expf(-gate[static_cast<size_t>(h) * hd + d]));
    out[static_cast<size_t>(h) * hd + d] = (acc * inv) * g;
  }
}

extern "C" int coffin_attn_decode_short(const void* q, const void* gate,
                                        const void* kc, const void* vc,
                                        const void* ks, const void* vs,
                                        const void* slots, void* out,
                                        int n, int nh, int nkv, int hd, int rep,
                                        float scale, void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!q || !gate || !kc || !vc || !ks || !vs || !slots || !out) {
    return cx::fail(e, "attn_decode_short needs non-null pointers");
  }
  if (n <= 0 || n > 256 || nh <= 0 || nkv <= 0 || hd <= 0 || rep <= 0) {
    return cx::fail(e, "attn_decode_short bad dims n=%d nh=%d nkv=%d hd=%d", n, nh, nkv, hd);
  }
  const int threads = attn_threads(hd);
  const size_t shmem = static_cast<size_t>(n + hd + threads) * sizeof(float);
  const int aligned16 = ((hd & 15) == 0 && (reinterpret_cast<uintptr_t>(kc) & 15u) == 0) ? 1 : 0;
  attn_decode_short_kernel<<<dim3(static_cast<unsigned>(nh)), threads, shmem,
                             reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(q), static_cast<const float*>(gate),
      static_cast<const int8_t*>(kc), static_cast<const int8_t*>(vc),
      static_cast<const float*>(ks), static_cast<const float*>(vs),
      static_cast<const int64_t*>(slots), static_cast<float*>(out),
      n, nh, nkv, hd, rep, scale, aligned16);
  return cx::finish(e);
}

// 短上下文单 token decode 核（n <= 256）直接写 bf16 给 o_proj bf16x GEMV，
// 并将 rows[j] 与 vs[row_id] 缓存在共享内存中，消除内层重复间接寻址和 f32_to_bf16 启动。
__global__ void attn_decode_short_bf16_kernel(const float* __restrict__ q,
                                              const float* __restrict__ gate,
                                              const int8_t* __restrict__ kc,
                                              const int8_t* __restrict__ vc,
                                              const float* __restrict__ ks,
                                              const float* __restrict__ vs,
                                              const int64_t* __restrict__ slots,
                                              uint16_t* __restrict__ out_bf16,
                                              int n, int nh, int nkv, int hd, int rep,
                                              float scale, int aligned16) {
  const int h = blockIdx.x;
  const int kh = h / rep;
  const int t = threadIdx.x;
  const int nt = blockDim.x;
  extern __shared__ float sh[];
  float* scores = sh;                          // [n]
  int* rows = reinterpret_cast<int*>(sh + n);  // [n]
  float* qs = sh + 2 * n;                      // [hd]
  float* red = qs + hd;                        // [nt]

  const float* qh = q + static_cast<size_t>(h) * hd;
  for (int d = t; d < hd; d += nt) qs[d] = qh[d];
  for (int j = t; j < n; j += nt) {
    rows[j] = static_cast<int>(slots[j]) * nkv + kh;
  }
  __syncthreads();

  float lmax = CX_NO_MAX;
  for (int j = t; j < n; j += nt) {
    const int row_id = rows[j];
    const int8_t* kr = kc + static_cast<size_t>(row_id) * hd;
    const float sc = dot_k_i8(qs, kr, hd, aligned16) * ks[row_id] * scale;
    scores[j] = sc;
    lmax = fmaxf(lmax, sc);
  }
  const float mx = block_reduce(lmax, red, true);
  float lsum = 0.f;
  for (int j = t; j < n; j += nt) {
    const float e = __expf(scores[j] - mx);
    scores[j] = e;
    lsum += e;
  }
  const float denom = block_reduce(lsum, red, false);
  const float inv = denom > 0.f ? 1.f / denom : 0.f;
  // 预乘 vs[row_id] 与 inv 到 scores[j]，内层只剩一次乘加。
  for (int j = t; j < n; j += nt) {
    scores[j] *= vs[rows[j]] * inv;
  }
  __syncthreads();

  for (int d = t; d < hd; d += nt) {
    float acc = 0.f;
    for (int j = 0; j < n; ++j) {
      acc = fmaf(scores[j],
                 static_cast<float>(vc[static_cast<size_t>(rows[j]) * hd + d]), acc);
    }
    const float g = 1.f / (1.f + __expf(-gate[static_cast<size_t>(h) * hd + d]));
    out_bf16[static_cast<size_t>(h) * hd + d] = CxScalar<uint16_t>::from_float(acc * g);
  }
}

extern "C" int coffin_attn_decode_short_bf16(const void* q, const void* gate,
                                             const void* kc, const void* vc,
                                             const void* ks, const void* vs,
                                             const void* slots, void* out_bf16,
                                             int n, int nh, int nkv, int hd, int rep,
                                             float scale, void* stream, char* err,
                                             int errlen) {
  const cx::Err e{err, errlen};
  if (!q || !gate || !kc || !vc || !ks || !vs || !slots || !out_bf16) {
    return cx::fail(e, "attn_decode_short_bf16 needs non-null pointers");
  }
  if (n <= 0 || n > 256 || nh <= 0 || nkv <= 0 || hd <= 0 || rep <= 0) {
    return cx::fail(e, "attn_decode_short_bf16 bad dims n=%d nh=%d nkv=%d hd=%d",
                    n, nh, nkv, hd);
  }
  const int threads = attn_threads(hd);
  const size_t shmem = static_cast<size_t>(2 * n + hd + threads) * sizeof(float);
  const int aligned16 = ((hd & 15) == 0 && (reinterpret_cast<uintptr_t>(kc) & 15u) == 0) ? 1 : 0;
  attn_decode_short_bf16_kernel<<<dim3(static_cast<unsigned>(nh)), threads, shmem,
                                  reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(q), static_cast<const float*>(gate),
      static_cast<const int8_t*>(kc), static_cast<const int8_t*>(vc),
      static_cast<const float*>(ks), static_cast<const float*>(vs),
      static_cast<const int64_t*>(slots), static_cast<uint16_t*>(out_bf16),
      n, nh, nkv, hd, rep, scale, aligned16);
  return cx::finish(e);
}

// GQA-4 共享 K/V 预填充与长上下文 split-K 解码（BI-V100 cx4b15 实测）：
//   * prefill T=2041: 115.48 -> 63.37 ms/layer (923.9 -> 507.0 ms / 8 层, 1.82x!)
//   * decode  ctx=2041 split=32: 409.88 -> 166.68 us/layer (3.279 -> 1.333 ms, 2.46x!)
// 每块一次性加载 K/V int4，同时服务同组 rep=4 个 query head，减少 4x HBM 与寻址。
template <int REP, int KB>
__global__ void attn_prefill_gqa_kernel(const float* __restrict__ q,
                                        const float* __restrict__ gate,
                                        const int8_t* __restrict__ kc,
                                        const int8_t* __restrict__ vc,
                                        const float* __restrict__ ks,
                                        const float* __restrict__ vs,
                                        float* __restrict__ out,
                                        const int64_t* __restrict__ slots,
                                        int T, int nh, int nkv, int hd,
                                        float scale, int aligned16, int q_off) {
  const int kh = blockIdx.x;
  const int row = blockIdx.y;
  const int t = threadIdx.x;
  const int nt = blockDim.x;
  // `slots` covers positions [0, q_off + T); query row r attends [0, q_off + r].
  const int n = q_off + row + 1;

  extern __shared__ float sh[];
  float* qs = sh;                                  // [REP * hd]
  float* w = qs + REP * hd;                        // [REP * KB]
  int* rows = reinterpret_cast<int*>(w + REP * KB); // [KB]
  float* red = w + REP * KB + KB;                  // [nt]

  for (int r = 0; r < REP; ++r) {
    const int h = kh * REP + r;
    const float* qh = q + (static_cast<size_t>(row) * nh + h) * hd;
    for (int d = t; d < hd; d += nt) qs[r * hd + d] = qh[d];
  }
  float m[REP], l[REP], acc[REP];
#pragma unroll
  for (int r = 0; r < REP; ++r) { m[r] = CX_NO_MAX; l[r] = 0.f; acc[r] = 0.f; }
  __syncthreads();

  for (int base = 0; base < n; base += KB) {
    const int nb = (n - base < KB) ? (n - base) : KB;
    for (int i = t; i < nb; i += nt) {
      rows[i] = static_cast<int>(slots[base + i]) * nkv + kh;
    }
    __syncthreads();

    for (int i = t; i < nb; i += nt) {
      const int rid = rows[i];
      const int8_t* kr = kc + static_cast<size_t>(rid) * hd;
      const float ksc = ks[rid] * scale;
      float dots[REP];
#pragma unroll
      for (int r = 0; r < REP; ++r) dots[r] = 0.f;
      if (aligned16) {
        for (int d = 0; d < hd; d += 16) {
          const int4 raw = *reinterpret_cast<const int4*>(kr + d);
          const int8_t* b = reinterpret_cast<const int8_t*>(&raw);
          float kf[16];
#pragma unroll
          for (int j = 0; j < 16; ++j) kf[j] = static_cast<float>(b[j]);
#pragma unroll
          for (int r = 0; r < REP; ++r) {
            const float* qp = qs + r * hd + d;
#pragma unroll
            for (int j = 0; j < 16; ++j) dots[r] = fmaf(qp[j], kf[j], dots[r]);
          }
        }
      } else {
        for (int d = 0; d < hd; ++d) {
          const float kf = static_cast<float>(kr[d]);
#pragma unroll
          for (int r = 0; r < REP; ++r) dots[r] = fmaf(qs[r * hd + d], kf, dots[r]);
        }
      }
#pragma unroll
      for (int r = 0; r < REP; ++r) w[r * KB + i] = dots[r] * ksc;
    }
    __syncthreads();

#pragma unroll
    for (int r = 0; r < REP; ++r) {
      float lmax = CX_NO_MAX;
      for (int i = t; i < nb; i += nt) lmax = fmaxf(lmax, w[r * KB + i]);
      const float mnew = fmaxf(m[r], block_reduce(lmax, red, true));
      const float alpha = __expf(m[r] - mnew);
      float lsum = 0.f;
      for (int i = t; i < nb; i += nt) {
        const float e = __expf(w[r * KB + i] - mnew);
        w[r * KB + i] = e;
        lsum += e;
      }
      l[r] = l[r] * alpha + block_reduce(lsum, red, false);
      acc[r] *= alpha;
      m[r] = mnew;
    }
    for (int i = t; i < nb; i += nt) {
      const float vsc = vs[rows[i]];
#pragma unroll
      for (int r = 0; r < REP; ++r) w[r * KB + i] *= vsc;
    }
    __syncthreads();

    if (t < hd) {
      for (int i = 0; i < nb; ++i) {
        const float vv = static_cast<float>(vc[static_cast<size_t>(rows[i]) * hd + t]);
#pragma unroll
        for (int r = 0; r < REP; ++r) acc[r] = fmaf(w[r * KB + i], vv, acc[r]);
      }
    }
    __syncthreads();
  }

  if (t < hd) {
#pragma unroll
    for (int r = 0; r < REP; ++r) {
      const int h = kh * REP + r;
      const float inv_l = l[r] > 0.f ? 1.f / l[r] : 0.f;
      const float g = 1.f / (1.f + __expf(-gate[(static_cast<size_t>(row) * nh + h) * hd + t]));
      out[(static_cast<size_t>(row) * nh + h) * hd + t] = (acc[r] * inv_l) * g;
    }
  }
}

template <int REP, int KB, int GROUPS = 1>
__global__ void attn_decode_gqa_split_kernel(const float* __restrict__ q,
                                             const int8_t* __restrict__ kc,
                                             const int8_t* __restrict__ vc,
                                             const float* __restrict__ ks,
                                             const float* __restrict__ vs,
                                             const int64_t* __restrict__ slots,
                                             float* __restrict__ part_acc,
                                             float* __restrict__ part_ml,
                                             int n, int nh, int nkv, int hd,
                                             int split, float scale, int aligned16) {
  const int kh = blockIdx.x / GROUPS;
  const int s = blockIdx.y;
  const int t = threadIdx.x;
  const int nt = blockDim.x;
  const int per = (n + split - 1) / split;
  const int kfrom = s * per;
  const int kto = (kfrom + per < n) ? (kfrom + per) : n;

  extern __shared__ float sh[];
  float* qs = sh;                                  // [REP * hd]
  float* w = qs + REP * hd;                        // [REP * KB]
  int* rows = reinterpret_cast<int*>(w + REP * KB); // [KB]
  float* red = w + REP * KB + KB;                  // [nt]

  for (int r = 0; r < REP; ++r) {
    for (int d = t; d < hd; d += nt) {
      qs[r * hd + d] = q[static_cast<size_t>(blockIdx.x * REP + r) * hd + d];
    }
  }
  float m[REP], l[REP], acc[REP];
#pragma unroll
  for (int r = 0; r < REP; ++r) { m[r] = CX_NO_MAX; l[r] = 0.f; acc[r] = 0.f; }
  __syncthreads();

  for (int base = kfrom; base < kto; base += KB) {
    const int nb = (kto - base < KB) ? (kto - base) : KB;
    for (int i = t; i < nb; i += nt) {
      rows[i] = static_cast<int>(slots[base + i]) * nkv + kh;
    }
    __syncthreads();

    for (int i = t; i < nb; i += nt) {
      const int rid = rows[i];
      const int8_t* kr = kc + static_cast<size_t>(rid) * hd;
      const float ksc = ks[rid] * scale;
      float dots[REP];
#pragma unroll
      for (int r = 0; r < REP; ++r) dots[r] = 0.f;
      if (aligned16) {
        for (int d = 0; d < hd; d += 16) {
          const int4 raw = *reinterpret_cast<const int4*>(kr + d);
          const int8_t* b = reinterpret_cast<const int8_t*>(&raw);
          float kf[16];
#pragma unroll
          for (int j = 0; j < 16; ++j) kf[j] = static_cast<float>(b[j]);
#pragma unroll
          for (int r = 0; r < REP; ++r) {
            const float* qp = qs + r * hd + d;
#pragma unroll
            for (int j = 0; j < 16; ++j) dots[r] = fmaf(qp[j], kf[j], dots[r]);
          }
        }
      } else {
        for (int d = 0; d < hd; ++d) {
          const float kf = static_cast<float>(kr[d]);
#pragma unroll
          for (int r = 0; r < REP; ++r) dots[r] = fmaf(qs[r * hd + d], kf, dots[r]);
        }
      }
#pragma unroll
      for (int r = 0; r < REP; ++r) w[r * KB + i] = dots[r] * ksc;
    }
    __syncthreads();

#pragma unroll
    for (int r = 0; r < REP; ++r) {
      float lmax = CX_NO_MAX;
      for (int i = t; i < nb; i += nt) lmax = fmaxf(lmax, w[r * KB + i]);
      const float mnew = fmaxf(m[r], block_reduce(lmax, red, true));
      const float alpha = __expf(m[r] - mnew);
      float lsum = 0.f;
      for (int i = t; i < nb; i += nt) {
        const float e = __expf(w[r * KB + i] - mnew);
        w[r * KB + i] = e;
        lsum += e;
      }
      l[r] = l[r] * alpha + block_reduce(lsum, red, false);
      acc[r] *= alpha;
      m[r] = mnew;
    }
    for (int i = t; i < nb; i += nt) {
      const float vsc = vs[rows[i]];
#pragma unroll
      for (int r = 0; r < REP; ++r) w[r * KB + i] *= vsc;
    }
    __syncthreads();

    if (t < hd) {
      for (int i = 0; i < nb; ++i) {
        const float vv = static_cast<float>(vc[static_cast<size_t>(rows[i]) * hd + t]);
#pragma unroll
        for (int r = 0; r < REP; ++r) acc[r] = fmaf(w[r * KB + i], vv, acc[r]);
      }
    }
    __syncthreads();
  }

#pragma unroll
  for (int r = 0; r < REP; ++r) {
    const int h = blockIdx.x * REP + r;
    const size_t at = static_cast<size_t>(h) * split + s;
    if (t == 0) {
      part_ml[at * 2 + 0] = m[r];
      part_ml[at * 2 + 1] = l[r];
    }
    if (t < hd) part_acc[at * hd + t] = acc[r];
  }
}

extern "C" int coffin_attn_prefill_gqa4(const void* q, const void* gate,
                                        const void* kc, const void* vc,
                                        const void* ks, const void* vs,
                                        void* out, const void* slots,
                                        int q_rows, int nh, int nkv, int hd,
                                        int q_off, float scale, void* stream, char* err,
                                        int errlen) {
  const cx::Err e{err, errlen};
  if (!q || !gate || !kc || !vc || !ks || !vs || !out || !slots) {
    return cx::fail(e, "attn_prefill_gqa4 needs non-null pointers");
  }
  if (q_rows <= 0 || nkv <= 0 || nh != nkv * 4 || hd <= 0 || hd > 256) {
    return cx::fail(e, "attn_prefill_gqa4 requires nh=4*nkv and hd<=256");
  }
  constexpr int KB = 128;
  const int threads = attn_threads(hd);
  const size_t smem = static_cast<size_t>(4 * hd + 4 * KB + KB + threads) * sizeof(float);
  const int aligned16 = ((hd & 15) == 0 && (reinterpret_cast<uintptr_t>(kc) & 15u) == 0) ? 1 : 0;
  attn_prefill_gqa_kernel<4, KB><<<dim3(static_cast<unsigned>(nkv), static_cast<unsigned>(q_rows)),
                                   threads, smem, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(q), static_cast<const float*>(gate),
      static_cast<const int8_t*>(kc), static_cast<const int8_t*>(vc),
      static_cast<const float*>(ks), static_cast<const float*>(vs),
      static_cast<float*>(out), static_cast<const int64_t*>(slots),
      q_rows, nh, nkv, hd, scale, aligned16, q_off);
  return cx::finish(e);
}

extern "C" int coffin_attn_decode_gqa4_split(const void* q, const void* kc,
                                             const void* vc, const void* ks,
                                             const void* vs, const void* slots,
                                             void* part_acc, void* part_ml,
                                             int n, int nh, int nkv, int hd,
                                             int split, float scale, void* stream,
                                             char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!q || !kc || !vc || !ks || !vs || !slots || !part_acc || !part_ml) {
    return cx::fail(e, "attn_decode_gqa4_split needs non-null pointers");
  }
  if (n <= 0 || nkv <= 0 || nh != nkv * 4 || hd <= 0 || hd > 256 || split <= 0) {
    return cx::fail(e, "attn_decode_gqa4_split bad dims");
  }
  constexpr int KB = 256;
  const int threads = attn_threads(hd);
  const size_t smem = static_cast<size_t>(4 * hd + 4 * KB + KB + threads) * sizeof(float);
  const int aligned16 = ((hd & 15) == 0 && (reinterpret_cast<uintptr_t>(kc) & 15u) == 0) ? 1 : 0;
  // TP4 on Qwen4 has just one KV head. Give each query head its own
  // block while retaining the same dot products and softmax reductions.
  if (nkv == 1 && hd == 256) {
    attn_decode_gqa_split_kernel<1, KB, 4><<<dim3(static_cast<unsigned>(nh), static_cast<unsigned>(split)),
        threads, (hd + 2 * KB + threads) * sizeof(float), reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(q), static_cast<const int8_t*>(kc),
      static_cast<const int8_t*>(vc), static_cast<const float*>(ks),
      static_cast<const float*>(vs), static_cast<const int64_t*>(slots),
      static_cast<float*>(part_acc), static_cast<float*>(part_ml),
      n, nh, nkv, hd, split, scale, aligned16);
  } else {
    attn_decode_gqa_split_kernel<4, KB><<<dim3(static_cast<unsigned>(nkv), static_cast<unsigned>(split)),
        threads, smem, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(q), static_cast<const int8_t*>(kc),
      static_cast<const int8_t*>(vc), static_cast<const float*>(ks),
      static_cast<const float*>(vs), static_cast<const int64_t*>(slots),
      static_cast<float*>(part_acc), static_cast<float*>(part_ml),
      n, nh, nkv, hd, split, scale, aligned16);
  }
  return cx::finish(e);
}
