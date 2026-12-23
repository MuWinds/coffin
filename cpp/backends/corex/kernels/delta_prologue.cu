// Coffin.cpp -- gated delta prologue C ABI wrapper (port of delta_prologue.cu).
//
// Device compilation unit: built by the CoreX clang toolchain. Host-facing
// declarations: include/coffin/corex/corex_abi.h.

#include <cuda_runtime.h>
#include <cstdint>

#include "corex_tensor.h"
#include "delta_prologue.cuh"

extern "C" int coffin_delta_prologue(const void* q, const void* k, const void* v,
                                      const void* b, const void* a, const void* neg_expA,
                                      const void* dt_bias, void* q_out, void* k_out,
                                      void* v_out, void* beta, void* g, double qscale,
                                      int rep, int nv, int dk, int dv, void* stream,
                                      char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (q == nullptr || k == nullptr || v == nullptr || b == nullptr || a == nullptr ||
      neg_expA == nullptr || dt_bias == nullptr || q_out == nullptr || k_out == nullptr ||
      v_out == nullptr || beta == nullptr || g == nullptr) {
    return cx::fail(e, "all prologue operands must be non-null");
  }
  if (nv <= 0 || dk <= 0 || dv <= 0 || rep <= 0) {
    return cx::fail(e, "nv/dk/dv/rep must be positive, got %d/%d/%d/%d", nv, dk, dv, rep);
  }
  const int threads = head_threads(dk);
  const size_t smem = (size_t)2 * threads * sizeof(float);
  prologue_kernel<<<dim3((unsigned)nv), threads, smem,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(q), static_cast<const float*>(k),
      static_cast<const float*>(v), static_cast<const float*>(b),
      static_cast<const float*>(a), static_cast<const float*>(neg_expA),
      static_cast<const float*>(dt_bias), static_cast<float*>(q_out),
      static_cast<float*>(k_out), static_cast<float*>(v_out),
      static_cast<float*>(beta), static_cast<float*>(g), (float)qscale, dk, dv, rep);
  return cx::finish(e);
}

extern "C" int coffin_delta_prologue_seq(const void* qkv, const void* b, const void* a,
                                         const void* neg_expA, const void* dt_bias,
                                         void* q_out, void* k_out, void* v_out,
                                         void* beta, void* g, double qscale,
                                         int rows, int rep, int nv, int dk, int dv,
                                         int kdim, int conv_dim, void* stream,
                                         char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (qkv == nullptr || b == nullptr || a == nullptr || neg_expA == nullptr ||
      dt_bias == nullptr || q_out == nullptr || k_out == nullptr || v_out == nullptr ||
      beta == nullptr || g == nullptr) {
    return cx::fail(e, "all prologue_seq operands must be non-null");
  }
  if (rows <= 0 || nv <= 0 || dk <= 0 || dv <= 0 || rep <= 0) {
    return cx::fail(e, "invalid prologue_seq dims rows=%d nv=%d dk=%d dv=%d rep=%d",
                    rows, nv, dk, dv, rep);
  }
  const int threads = head_threads(dk);
  const size_t smem = static_cast<size_t>(2 * threads) * sizeof(float);
  prologue_seq_kernel<<<dim3(static_cast<unsigned>(nv), static_cast<unsigned>(rows)),
                        threads, smem, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(qkv), static_cast<const float*>(b),
      static_cast<const float*>(a), static_cast<const float*>(neg_expA),
      static_cast<const float*>(dt_bias), static_cast<float*>(q_out),
      static_cast<float*>(k_out), static_cast<float*>(v_out),
      static_cast<float*>(beta), static_cast<float*>(g), static_cast<float>(qscale),
      rep, nv, dk, dv, kdim, conv_dim);
  return cx::finish(e);
}

extern "C" int coffin_delta_prologue_seq_strided(
    const void* qkv, const void* b, const void* a,
    const void* neg_expA, const void* dt_bias,
    void* q_out, void* k_out, void* v_out,
    void* beta, void* g, double qscale,
    int rows, int rep, int nv, int dk, int dv,
    int kdim, int conv_dim, int ba_stride,
    void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!qkv || !b || !a || !neg_expA || !dt_bias || !q_out || !k_out || !v_out ||
      !beta || !g) {
    return cx::fail(e, "all prologue_seq_strided operands must be non-null");
  }
  if (rows <= 0 || nv <= 0 || dk <= 0 || dv <= 0 || rep <= 0 || ba_stride < nv) {
    return cx::fail(e, "invalid prologue_seq_strided dims");
  }
  const int threads = head_threads(dk);
  const size_t smem = static_cast<size_t>(2 * threads) * sizeof(float);
  prologue_seq_strided_kernel<<<dim3(static_cast<unsigned>(nv),
                                     static_cast<unsigned>(rows)),
                                threads, smem, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(qkv), static_cast<const float*>(b),
      static_cast<const float*>(a), static_cast<const float*>(neg_expA),
      static_cast<const float*>(dt_bias), static_cast<float*>(q_out),
      static_cast<float*>(k_out), static_cast<float*>(v_out),
      static_cast<float*>(beta), static_cast<float*>(g), static_cast<float>(qscale),
      rep, nv, dk, dv, kdim, conv_dim, ba_stride);
  return cx::finish(e);
}
