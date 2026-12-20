// Coffin.cpp -- nk GEMV C ABI wrappers (port of gemv.cu).
//
// Device compilation unit: built by the CoreX clang toolchain. Host-facing
// declarations: include/coffin/corex/corex_abi.h.

#include <cuda_runtime.h>
#include <cstdint>

#include "corex_tensor.h"
#include "gemv.cuh"

extern "C" int coffin_gemv_nk_i8(const void* wtn, const void* x, int x_code,
                                 const void* scale, long long N, long long K, void* y,
                                 int threads, int unroll, int width, void* stream,
                                 char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (wtn == nullptr || x == nullptr || y == nullptr || scale == nullptr) {
    return cx::fail(e, "gemv_nk_i8 needs non-null w/x/scale/y");
  }
  if (N <= 0 || K <= 0) return cx::fail(e, "gemv_nk_i8 got N=%lld K=%lld", N, K);
  const int th = threads > 0 ? threads : 128;
  gemv_nk_i8_kernel<float><<<dim3((unsigned)N), th, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const int8_t*>(wtn), static_cast<const float*>(x),
      static_cast<const float*>(scale), static_cast<float*>(y), (int)N, (int)K);
  return cx::finish(e);
}

extern "C" int coffin_gemv_nk_dense(const void* wtn, const void* x, int x_code,
                                   long long N, long long K, void* y, int threads,
                                   void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (wtn == nullptr || x == nullptr || y == nullptr) {
    return cx::fail(e, "gemv_nk_dense needs non-null w/x/y");
  }
  if (N <= 0 || K <= 0) return cx::fail(e, "gemv_nk_dense got N=%lld K=%lld", N, K);
  const int th = threads > 0 ? threads : 128;
  gemv_nk_dense_kernel<float><<<dim3((unsigned)N), th, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(wtn), static_cast<const float*>(x),
      static_cast<float*>(y), (int)N, (int)K);
  return cx::finish(e);
}
