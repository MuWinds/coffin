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
