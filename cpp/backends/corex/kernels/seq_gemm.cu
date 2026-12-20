// Coffin.cpp -- 整批 GEMM C ABI 包装（多 token prefill）。
//
// Device compilation unit: built by the CoreX clang toolchain. Host-facing
// declarations: include/coffin/corex/corex_abi.h.

#include <cuda_runtime.h>
#include <cstdint>

#include "corex_tensor.h"
#include "seq_gemm.cuh"

namespace {

constexpr int CX_SEQ_GEMM_THREADS = 128;

}  // namespace

extern "C" int coffin_gemm_seq_i8(const void* wtn, const void* x, int x_code,
                                  const void* scale, long long M, long long N, long long K,
                                  void* y, int threads, int width, void* stream, char* err,
                                  int errlen) {
  const cx::Err e{err, errlen};
  if (wtn == nullptr || x == nullptr || y == nullptr || scale == nullptr) {
    return cx::fail(e, "gemm_seq_i8 needs non-null w/x/scale/y");
  }
  if (M <= 0 || N <= 0 || K <= 0) return cx::fail(e, "gemm_seq_i8 got M=%lld N=%lld K=%lld",
                                                   M, N, K);
  (void)width;
  const int th = threads > 0 ? threads : CX_SEQ_GEMM_THREADS;
  const dim3 grid(static_cast<unsigned>(M * N));
  gemm_seq_i8_kernel<float><<<grid, th, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const int8_t*>(wtn), static_cast<const float*>(x),
      static_cast<const float*>(scale), static_cast<float*>(y), static_cast<int>(M),
      static_cast<int>(N), static_cast<int>(K));
  return cx::finish(e);
}

extern "C" int coffin_gemm_seq_dense(const void* wtn, const void* x, int x_code,
                                     long long M, long long N, long long K, void* y,
                                     int threads, void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (wtn == nullptr || x == nullptr || y == nullptr) {
    return cx::fail(e, "gemm_seq_dense needs non-null w/x/y");
  }
  if (M <= 0 || N <= 0 || K <= 0) return cx::fail(e, "gemm_seq_dense got M=%lld N=%lld K=%lld",
                                                   M, N, K);
  const int th = threads > 0 ? threads : CX_SEQ_GEMM_THREADS;
  const dim3 grid(static_cast<unsigned>(M * N));
  gemm_seq_dense_kernel<float><<<grid, th, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(wtn), static_cast<const float*>(x),
      static_cast<float*>(y), static_cast<int>(M), static_cast<int>(N),
      static_cast<int>(K));
  return cx::finish(e);
}
