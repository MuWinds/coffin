// @file seq_gemm.cu
// @brief 批量 GEMM C ABI 包装：M<=8 分派高速 GEMV，M>8 走分块 warp-shuffle GEMM。

#include <cuda_runtime.h>
#include <cstdint>

#include "corex_tensor.h"
#include "seq_gemm.cuh"

namespace {

constexpr int CX_SEQ_GEMM_THREADS = 128;
constexpr int CX_SEQ_BM = 8;
constexpr int CX_SEQ_BN = 4;

}  // namespace

extern "C" int coffin_gemm_seq_i8(const void* wtn, const void* x, int x_code,
                                  const void* scale, long long M, long long N, long long K,
                                  void* y, int threads, int width, void* stream, char* err,
                                  int errlen) {
  const cx::Err e{err, errlen};
  (void)x_code;
  if (wtn == nullptr || x == nullptr || y == nullptr || scale == nullptr) {
    return cx::fail(e, "gemm_seq_i8 needs non-null w/x/scale/y");
  }
  if (M <= 0 || N <= 0 || K <= 0) {
    return cx::fail(e, "gemm_seq_i8 got M=%lld N=%lld K=%lld", M, N, K);
  }
  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  const int th = (threads >= 32 && (threads % 32) == 0) ? threads : CX_SEQ_GEMM_THREADS;
  if (M <= 8) {
    launch_nk_i8_dispatch(static_cast<const int8_t*>(wtn), static_cast<const float*>(x),
                          static_cast<const float*>(scale), static_cast<float*>(y),
                          static_cast<int>(N), static_cast<int>(K), static_cast<int>(M),
                          th, 4, width > 0 ? width : 2, cs);
    return cx::finish(e);
  }
  const int warps = th / 32;
  const int gx = static_cast<int>((N + static_cast<long long>(warps) * CX_SEQ_BN - 1) /
                                  (static_cast<long long>(warps) * CX_SEQ_BN));
  const int gy = static_cast<int>((M + CX_SEQ_BM - 1) / CX_SEQ_BM);
  const int aligned4 = ((K & 3) == 0 && (reinterpret_cast<uintptr_t>(wtn) & 3u) == 0) ? 1 : 0;
  gemm_seq_i8_tiled_kernel<CX_SEQ_BM, CX_SEQ_BN>
      <<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), th, 0, cs>>>(
          static_cast<const int8_t*>(wtn), static_cast<const float*>(x),
          static_cast<const float*>(scale), static_cast<float*>(y), static_cast<int>(M),
          static_cast<int>(N), static_cast<int>(K), aligned4);
  return cx::finish(e);
}

extern "C" int coffin_gemm_seq_dense(const void* wtn, const void* x, int x_code,
                                     long long M, long long N, long long K, void* y,
                                     int threads, void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  (void)x_code;
  if (wtn == nullptr || x == nullptr || y == nullptr) {
    return cx::fail(e, "gemm_seq_dense needs non-null w/x/y");
  }
  if (M <= 0 || N <= 0 || K <= 0) {
    return cx::fail(e, "gemm_seq_dense got M=%lld N=%lld K=%lld", M, N, K);
  }
  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  const int th = (threads >= 32 && (threads % 32) == 0) ? threads : CX_SEQ_GEMM_THREADS;
  if (M <= 8) {
    launch_nk_dense_dispatch(static_cast<const float*>(wtn), static_cast<const float*>(x),
                             static_cast<float*>(y), static_cast<int>(N),
                             static_cast<int>(K), static_cast<int>(M), th, cs);
    return cx::finish(e);
  }
  const int warps = th / 32;
  const int gx = static_cast<int>((N + static_cast<long long>(warps) * CX_SEQ_BN - 1) /
                                  (static_cast<long long>(warps) * CX_SEQ_BN));
  const int gy = static_cast<int>((M + CX_SEQ_BM - 1) / CX_SEQ_BM);
  gemm_seq_dense_tiled_kernel<CX_SEQ_BM, CX_SEQ_BN>
      <<<dim3(static_cast<unsigned>(gx), static_cast<unsigned>(gy)), th, 0, cs>>>(
          static_cast<const float*>(wtn), static_cast<const float*>(x),
          static_cast<float*>(y), static_cast<int>(M), static_cast<int>(N),
          static_cast<int>(K));
  return cx::finish(e);
}
