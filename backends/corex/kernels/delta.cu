// Coffin.cpp -- gated delta step / commit C ABI wrappers (port of delta.cu).
//
// Device compilation unit: built by the CoreX clang toolchain. Host-facing
// declarations: include/coffin/corex/corex_abi.h.

#include <cuda_runtime.h>
#include <cstdint>

#include "corex_tensor.h"
#include "delta.cuh"

extern "C" int coffin_delta(const void* q, const void* k, const void* v,
                           const void* beta, const void* g, void* st, void* out,
                           void* record, int record_slot, int record_width, int rows,
                           int heads, int dk, int dv, void* stream, char* err,
                           int errlen) {
  const cx::Err e{err, errlen};
  if (q == nullptr || k == nullptr || v == nullptr || beta == nullptr || g == nullptr ||
      st == nullptr || out == nullptr) {
    return cx::fail(e, "q, k, v, beta, g, state and destination must be non-null");
  }
  if (rows <= 0 || heads <= 0 || dk <= 0 || dv <= 0) {
    return cx::fail(e, "rows/heads/dk/dv must be positive, got %d/%d/%d/%d", rows, heads,
                    dk, dv);
  }
  if (record != nullptr && (record_slot < 0 || record_slot >= record_width)) {
    return cx::fail(e, "record slot %d is outside the window of %d", record_slot,
                    record_width);
  }
  launch_delta(static_cast<const float*>(q), static_cast<const float*>(k),
               static_cast<const float*>(v), static_cast<const float*>(beta),
               static_cast<const float*>(g), static_cast<float*>(st),
               static_cast<float*>(out),
               record == nullptr ? nullptr : static_cast<float*>(record), record_slot,
               record_width, rows, heads, dk, dv,
               reinterpret_cast<cudaStream_t>(stream));
  return cx::finish(e);
}

namespace {

// Fast commit for dk == 128: keep the state tile in registers while replaying steps.
__global__ __launch_bounds__(256) void delta_commit_reg_kernel(
    const float* __restrict__ base, const float* __restrict__ record,
    float* __restrict__ st, int heads, int dk, int dv, int steps) {
  constexpr int NCOL = 32, DK = 128;
  const int head = static_cast<int>(blockIdx.x);
  const int col = static_cast<int>(threadIdx.x) & (NCOL - 1);
  const int part = static_cast<int>(threadIdx.x) >> 5;
  const int j = static_cast<int>(blockIdx.y) * NCOL + col;
  const int tid = static_cast<int>(threadIdx.x);
  const bool active = j < dv;
  const int i0 = part * 16;
  const int rdim = dk + dv + 1;

  __shared__ float sk[2][DK];
  __shared__ float sd[2][NCOL];
  __shared__ float dec_s[2];

  float vreg[16];
  const float* bp = base + (static_cast<size_t>(head) * dk + i0) * dv + j;
  if (active) {
#pragma unroll
    for (int r = 0; r < 16; ++r) vreg[r] = bp[r * dv];
  }

  for (int t = 0; t < steps; ++t) {
    const float* step = record + (static_cast<size_t>(t) * heads + head) * rdim;
    if (tid < DK) sk[t & 1][tid] = step[tid];
    if (part == 0 && active) sd[t & 1][col] = step[dk + j];
    if (tid == 0) dec_s[t & 1] = step[dk + dv];
    __syncthreads();
    if (active) {
      const float dec = dec_s[t & 1];
      const float* krow = sk[t & 1];
#pragma unroll
      for (int r = 0; r < 16; ++r) {
        vreg[r] = fmaf(krow[i0 + r], sd[t & 1][col], vreg[r] * dec);
      }
    }
  }

  if (active) {
    float* sp = st + (static_cast<size_t>(head) * dk + i0) * dv + j;
#pragma unroll
    for (int r = 0; r < 16; ++r) sp[r * dv] = vreg[r];
  }
}

}  // namespace

extern "C" int coffin_delta_commit(const void* base, const void* record, void* st,
                                   int heads, int dk, int dv, int steps, void* stream,
                                   char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (base == nullptr || record == nullptr || st == nullptr) {
    return cx::fail(e, "base, record and destination must be non-null");
  }
  if (heads <= 0 || dk <= 0 || dv <= 0 || steps < 0) {
    return cx::fail(e, "heads/dk/dv must be positive and steps >= 0, got %d/%d/%d/%d",
                    heads, dk, dv, steps);
  }
  if (dk == 128 && (dv & 31) == 0) {
    const dim3 fgrid((unsigned)heads, (unsigned)(dv >> 5));
    delta_commit_reg_kernel<<<fgrid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(base), static_cast<const float*>(record),
        static_cast<float*>(st), heads, dk, dv, steps);
    return cx::finish(e);
  }
  const int threads = dv < CX_DELTA_THREADS ? dv : CX_DELTA_THREADS;
  const dim3 grid((unsigned)heads, (unsigned)((dv + threads - 1) / threads));
  delta_commit_kernel<<<grid, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(base), static_cast<const float*>(record),
      static_cast<float*>(st), heads, dk, dv, steps);
  return cx::finish(e);
}

extern "C" int coffin_delta_seq(const void* q, const void* k, const void* v,
                                const void* beta, const void* g, void* st, void* out,
                                int T, int heads, int dk, int dv, void* stream,
                                char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!q || !k || !v || !beta || !g || !st || !out) {
    return cx::fail(e, "delta_seq needs non-null pointers");
  }
  if (T <= 0 || heads <= 0 || dk <= 0 || dv <= 0) {
    return cx::fail(e, "delta_seq bad dims T=%d heads=%d dk=%d dv=%d", T, heads, dk, dv);
  }
  if (dk == 128 && (dv % 8) == 0 && dv >= 8 &&
      (reinterpret_cast<uintptr_t>(st) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(v) & 15u) == 0 &&
      (reinterpret_cast<uintptr_t>(out) & 15u) == 0) {
    // BI-V100 cx4b10 预填充冠军：零屏障 float4 寄存器常驻（T=512/2048 快 12.1-12.5x）。
    constexpr int nw = 4;
    const int blocks_y = (dv + 8 * nw - 1) / (8 * nw);
    delta_warp_f4_kernel<16, 2, 8><<<dim3(static_cast<unsigned>(heads),
                                          static_cast<unsigned>(blocks_y)),
                                     nw * 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const float*>(q), static_cast<const float*>(k),
        static_cast<const float*>(v), static_cast<const float*>(beta),
        static_cast<const float*>(g), static_cast<float*>(st),
        static_cast<float*>(out), T, heads, dk, dv);
    return cx::finish(e);
  }
  int ncol = dv < CX_DELTA_THREADS / CX_DELTA_WAY ? dv : CX_DELTA_THREADS / CX_DELTA_WAY;
  int blocks_y = (dv + ncol - 1) / ncol;
  const int threads = ncol * CX_DELTA_WAY;
  const size_t smem = static_cast<size_t>(2 * dk + CX_DELTA_WAY * dv) * sizeof(float);
  delta_seq_kernel<CX_DELTA_WAY><<<dim3(static_cast<unsigned>(heads),
                                        static_cast<unsigned>(blocks_y)),
                                   threads, smem, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(q), static_cast<const float*>(k),
      static_cast<const float*>(v), static_cast<const float*>(beta),
      static_cast<const float*>(g), static_cast<float*>(st),
      static_cast<float*>(out), T, heads, dk, dv);
  return cx::finish(e);
}

extern "C" int coffin_delta_rms_gated_bf16(const void* q, const void* k, const void* v,
                                           const void* beta, const void* g, void* st,
                                           const void* norm_w, const void* z,
                                           void* out_bf16, int heads, int dk, int dv,
                                           float eps, void* stream, char* err,
                                           int errlen) {
  const cx::Err e{err, errlen};
  if (!q || !k || !v || !beta || !g || !st || !norm_w || !z || !out_bf16) {
    return cx::fail(e, "delta_rms_gated_bf16 needs non-null pointers");
  }
  if (heads <= 0 || dk != 128 || dv != 128) {
    return cx::fail(e, "delta_rms_gated_bf16 requires dk=dv=128, got %d/%d", dk, dv);
  }
  delta_rms_gated_bf16_kernel<4, 8, 32, 16><<<dim3(static_cast<unsigned>(heads)),
                                              512, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(q), static_cast<const float*>(k),
      static_cast<const float*>(v), static_cast<const float*>(beta),
      static_cast<const float*>(g), static_cast<float*>(st),
      static_cast<const float*>(norm_w), static_cast<const float*>(z),
      static_cast<uint16_t*>(out_bf16), heads, dk, dv, eps);
  return cx::finish(e);
}

extern "C" int coffin_delta_rms_gated_f16(const void* q, const void* k, const void* v,
                                          const void* beta, const void* g, void* st,
                                          const void* norm_w, const void* z,
                                          void* out_f16, int heads, int dk, int dv,
                                          float eps, void* stream, char* err,
                                          int errlen) {
  const cx::Err e{err, errlen};
  if (!q || !k || !v || !beta || !g || !st || !norm_w || !z || !out_f16) {
    return cx::fail(e, "delta_rms_gated_f16 needs non-null pointers");
  }
  if (heads <= 0 || dk != 128 || dv != 128) {
    return cx::fail(e, "delta_rms_gated_f16 requires dk=dv=128, got %d/%d", dk, dv);
  }
  delta_rms_gated_f16_kernel<4, 8, 32, 16><<<dim3(static_cast<unsigned>(heads)),
                                             512, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(q), static_cast<const float*>(k),
      static_cast<const float*>(v), static_cast<const float*>(beta),
      static_cast<const float*>(g), static_cast<float*>(st),
      static_cast<const float*>(norm_w), static_cast<const float*>(z),
      static_cast<__half*>(out_f16), heads, dk, dv, eps);
  return cx::finish(e);
}

extern "C" int coffin_delta_rms_gated_sig_bf16(const void* q, const void* k, const void* v,
                                               const void* beta, const void* g, void* st,
                                               const void* norm_w, const void* z,
                                               void* out_bf16, int heads, int dk, int dv,
                                               float eps, void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!q || !k || !v || !beta || !g || !st || !norm_w || !z || !out_bf16) {
    return cx::fail(e, "delta_rms_gated_sig_bf16 needs non-null pointers");
  }
  if (dk != 128 || dv != 128 || heads <= 0) {
    return cx::fail(e, "delta_rms_gated_sig_bf16 requires dk=128 dv=128 heads>0");
  }
  auto cs = reinterpret_cast<cudaStream_t>(stream);
  delta_rms_gated_bf16_kernel<4, 8, 32, 8, true><<<dim3(static_cast<unsigned>(heads)), 256, 0, cs>>>(
      static_cast<const float*>(q), static_cast<const float*>(k),
      static_cast<const float*>(v), static_cast<const float*>(beta),
      static_cast<const float*>(g), static_cast<float*>(st),
      static_cast<const float*>(norm_w), static_cast<const float*>(z),
      static_cast<uint16_t*>(out_bf16), heads, dk, dv, eps);
  return cx::finish(e);
}

extern "C" int coffin_delta_rms_gated_sig_f16(const void* q, const void* k, const void* v,
                                              const void* beta, const void* g, void* st,
                                              const void* norm_w, const void* z,
                                              void* out_f16, int heads, int dk, int dv,
                                              float eps, void* stream, char* err, int errlen) {
  cx::Err e{err, errlen};
  if (err && errlen > 0) err[0] = 0;
  if (!q || !k || !v || !beta || !g || !st || !norm_w || !z || !out_f16) {
    return cx::fail(e, "delta_rms_gated_sig_f16 needs non-null pointers");
  }
  if (dk != 128 || dv != 128 || heads <= 0) {
    return cx::fail(e, "delta_rms_gated_sig_f16 requires dk=128 dv=128 heads>0");
  }
  auto cs = reinterpret_cast<cudaStream_t>(stream);
  // Match BI-V100-tuned bf16 kernel (NW=16, 512 threads) for higher state BW occupancy!
  delta_rms_gated_f16_kernel<4, 8, 32, 16, true><<<dim3(static_cast<unsigned>(heads)), 512, 0, cs>>>(
      static_cast<const float*>(q), static_cast<const float*>(k),
      static_cast<const float*>(v), static_cast<const float*>(beta),
      static_cast<const float*>(g), static_cast<float*>(st),
      static_cast<const float*>(norm_w), static_cast<const float*>(z),
      static_cast<__half*>(out_f16), heads, dk, dv, eps);
  return cx::finish(e);
}
