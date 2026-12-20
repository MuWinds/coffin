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
  const int threads = dv < CX_DELTA_THREADS ? dv : CX_DELTA_THREADS;
  const dim3 grid((unsigned)heads, (unsigned)((dv + threads - 1) / threads));
  delta_commit_kernel<<<grid, threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(base), static_cast<const float*>(record),
      static_cast<float*>(st), heads, dk, dv, steps);
  return cx::finish(e);
}
