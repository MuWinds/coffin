// @file gemv.cu
// @brief BI-V100 nk GEMV C ABI 包装。

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>

#include "corex_tensor.h"
#include "gemv.cuh"

extern "C" int coffin_gemv_nk_i8(const void* wtn, const void* x, int x_code,
                                 const void* scale, long long N, long long K, void* y,
                                 int threads, int unroll, int width, void* stream,
                                 char* err, int errlen) {
  const cx::Err e{err, errlen};
  (void)x_code;
  if (wtn == nullptr || x == nullptr || y == nullptr || scale == nullptr) {
    return cx::fail(e, "gemv_nk_i8 needs non-null w/x/scale/y");
  }
  if (N <= 0 || K <= 0) return cx::fail(e, "gemv_nk_i8 got N=%lld K=%lld", N, K);
  const int th = threads > 0 ? threads : 128;
  launch_nk_i8_dispatch(static_cast<const int8_t*>(wtn), static_cast<const float*>(x),
                        static_cast<const float*>(scale), static_cast<float*>(y),
                        static_cast<int>(N), static_cast<int>(K), 1, th, unroll,
                        width, reinterpret_cast<cudaStream_t>(stream));
  return cx::finish(e);
}

extern "C" int coffin_gemv_nk_dense(const void* wtn, const void* x, int x_code,
                                   long long N, long long K, void* y, int threads,
                                   void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  (void)x_code;
  if (wtn == nullptr || x == nullptr || y == nullptr) {
    return cx::fail(e, "gemv_nk_dense needs non-null w/x/y");
  }
  if (N <= 0 || K <= 0) return cx::fail(e, "gemv_nk_dense got N=%lld K=%lld", N, K);
  const int th = threads > 0 ? threads : 128;
  launch_nk_dense_dispatch(static_cast<const float*>(wtn), static_cast<const float*>(x),
                           static_cast<float*>(y), static_cast<int>(N),
                           static_cast<int>(K), 1, th,
                           reinterpret_cast<cudaStream_t>(stream));
  return cx::finish(e);
}

extern "C" int coffin_gemv_nk_i8_bf16x(const void* wtn, const void* x_bf16,
                                       const void* scale, long long N, long long K,
                                       void* y_f32, void* stream,
                                       char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (wtn == nullptr || x_bf16 == nullptr || scale == nullptr || y_f32 == nullptr) {
    return cx::fail(e, "gemv_nk_i8_bf16x needs non-null pointers");
  }
  if (N <= 0 || K <= 0) return cx::fail(e, "gemv_nk_i8_bf16x bad dims N=%lld K=%lld", N, K);
  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  const auto* w = static_cast<const int8_t*>(wtn);
  const auto* x = static_cast<const uint16_t*>(x_bf16);
  const auto* s = static_cast<const float*>(scale);
  auto* y = static_cast<float*>(y_f32);
  // 按 BI-V100 cx4b10 + atgp1 冷 L2 实测冠军分派 (U, TPR, BLOCK_TH)：
  //   K >= 4096 (down 2560x9216, lin_out/o_proj 2560x4096) -> TPR128_U4_t128 (398.5 / 333.7 GB/s)
  //   qkv 10240x2560 / qkvzb_a 12352x2560 / lm_head 248320x2560 -> TPR128_U2_t128 (423.4 / 440.4 / 510.9 GB/s)
  //   gate_up 18432x2560 -> TPR128_U2_t128 (462.0 GB/s)
  const bool aligned = ((K & 3) == 0 && (reinterpret_cast<uintptr_t>(w) & 3u) == 0 &&
                        (reinterpret_cast<uintptr_t>(x) & 7u) == 0);
  if (aligned && K >= 512) {
    if (K >= 4096) {
      launch_tpr_bf16x<4, 128, 128>(w, x, s, y, static_cast<int>(N), static_cast<int>(K), cs);
    } else if (N >= 10240) {
      launch_tpr_bf16x<2, 128, 128>(w, x, s, y, static_cast<int>(N), static_cast<int>(K), cs);
    } else {
      launch_tpr_bf16x<4, 64, 128>(w, x, s, y, static_cast<int>(N), static_cast<int>(K), cs);
    }
  } else {
    launch_nk_i8_bf16x<2, 1>(w, x, s, y, static_cast<int>(N), static_cast<int>(K), cs);
  }
  return cx::finish(e);
}

extern "C" int coffin_gemv_gu_silu_tpr_bf16x(const void* wtn, const void* x_bf16,
                                             const void* scale, long long I, long long K,
                                             void* y_bf16, void* stream,
                                             char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!wtn || !x_bf16 || !scale || !y_bf16) {
    return cx::fail(e, "gemv_gu_silu_tpr_bf16x needs non-null pointers");
  }
  if (I <= 0 || K <= 0 || (K & 3) != 0 ||
      (reinterpret_cast<uintptr_t>(wtn) & 3u) != 0 ||
      (reinterpret_cast<uintptr_t>(x_bf16) & 7u) != 0) {
    return cx::fail(e, "gemv_gu_silu_tpr_bf16x bad dims/alignment I=%lld K=%lld", I, K);
  }
  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  gemv_gu_silu_tpr_bf16x_kernel<2, 128, 128><<<dim3(static_cast<unsigned>(I)),
                                               128, 0, cs>>>(
      static_cast<const int8_t*>(wtn), static_cast<const uint16_t*>(x_bf16),
      static_cast<const float*>(scale), static_cast<uint16_t*>(y_bf16),
      static_cast<int>(I), static_cast<int>(K));
  return cx::finish(e);
}

extern "C" int coffin_gemv_nk_i8_bf16x_add_rms(const void* wtn, const void* x_bf16,
                                               const void* scale, long long N, long long K,
                                               void* y_tmp, void* res_x, const void* norm_w,
                                               void* out_bf16, void* counter, float eps,
                                               void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!wtn || !x_bf16 || !scale || !y_tmp || !res_x || !norm_w || !out_bf16 || !counter) {
    return cx::fail(e, "gemv_nk_i8_bf16x_add_rms needs non-null pointers");
  }
  if (N <= 0 || K <= 0 || (K & 3) != 0 ||
      (reinterpret_cast<uintptr_t>(wtn) & 3u) != 0 ||
      (reinterpret_cast<uintptr_t>(x_bf16) & 7u) != 0) {
    return cx::fail(e, "gemv_nk_i8_bf16x_add_rms bad dims/alignment N=%lld K=%lld", N, K);
  }
  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  gemv_tpr_bf16x_add_rms_bf16_kernel<4, 128, 128><<<dim3(static_cast<unsigned>(N)),
                                                    128, 0, cs>>>(
      static_cast<const int8_t*>(wtn), static_cast<const uint16_t*>(x_bf16),
      static_cast<const float*>(scale), static_cast<float*>(y_tmp),
      static_cast<float*>(res_x), static_cast<const float*>(norm_w),
      static_cast<uint16_t*>(out_bf16), static_cast<unsigned int*>(counter),
      static_cast<int>(N), static_cast<int>(K), eps);
  return cx::finish(e);
}

extern "C" int coffin_gemv_i4_g128_h2(const void* w4, const void* gs_f16,
                                      const void* x_f16, long long N, long long K,
                                      void* y_f32, void* stream,
                                      char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!w4 || !gs_f16 || !x_f16 || !y_f32) {
    return cx::fail(e, "gemv_i4_g128_h2 needs non-null pointers");
  }
  if (N <= 0 || K <= 0 || (K & 127) != 0) {
    return cx::fail(e, "gemv_i4_g128_h2 bad dims N=%lld K=%lld", N, K);
  }
  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  // BI-V100 atgp9 + cx4b42/43 冷 L2 实测分派：
  //   N <= 4096 && K >= 8192 (down 2560x9216) -> TPR128_U2_t128 (2.652 -> 2.009 ms!)
  //   其余 (lin_out/o_proj 2560x4096, qkv, qkvzb_a, lm_head) -> TPR32_U2_t256
  //     (cx4b43 实测 lin_out 0.730 vs 0.791 ms, o_proj 0.299 vs 0.320 ms)
  if (N <= 4096 && K >= 8192) {
    gemv_i4_g128_h2_tpr_kernel<2, 128, 128><<<dim3(static_cast<unsigned>(N)), 128, 0, cs>>>(
        static_cast<const uint32_t*>(w4), static_cast<const __half*>(gs_f16),
        static_cast<const __half*>(x_f16), static_cast<float*>(y_f32),
        static_cast<int>(N), static_cast<int>(K));
  } else {
    constexpr int ROWS = 256 / 32;
    const int blocks = static_cast<int>((N + ROWS - 1) / ROWS);
    gemv_i4_g128_h2_kernel<2, 32, 256><<<dim3(static_cast<unsigned>(blocks)), 256, 0, cs>>>(
        static_cast<const uint32_t*>(w4), static_cast<const __half*>(gs_f16),
        static_cast<const __half*>(x_f16), static_cast<float*>(y_f32),
        static_cast<int>(N), static_cast<int>(K));
  }
  return cx::finish(e);
}

extern "C" int coffin_gemv_gu_silu_i4_h2(const void* w4, const void* gs_f16,
                                         const void* x_f16, long long I, long long K,
                                         void* y_f16, void* stream,
                                         char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!w4 || !gs_f16 || !x_f16 || !y_f16) {
    return cx::fail(e, "gemv_gu_silu_i4_h2 needs non-null pointers");
  }
  if (I <= 0 || K <= 0 || (K & 127) != 0) {
    return cx::fail(e, "gemv_gu_silu_i4_h2 bad dims I=%lld K=%lld", I, K);
  }
  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  constexpr int ROWS = 256 / 32;
  const int blocks = static_cast<int>((I + ROWS - 1) / ROWS);
  gemv_gu_silu_i4_h2_kernel<2, 32, 256><<<dim3(static_cast<unsigned>(blocks)), 256, 0, cs>>>(
      static_cast<const uint32_t*>(w4), static_cast<const __half*>(gs_f16),
      static_cast<const __half*>(x_f16), static_cast<__half*>(y_f16),
      static_cast<int>(I), static_cast<int>(K));
  return cx::finish(e);
}

extern "C" int coffin_gemv_i4_g128_h2_tpr128(const void* w4, const void* gs_f16,
                                             const void* x_f16, long long N, long long K,
                                             void* y_f32, void* stream,
                                             char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!w4 || !gs_f16 || !x_f16 || !y_f32) {
    return cx::fail(e, "gemv_i4_g128_h2_tpr128 needs non-null pointers");
  }
  if (N <= 0 || K <= 0 || (K & 127) != 0) {
    return cx::fail(e, "gemv_i4_g128_h2_tpr128 bad dims N=%lld K=%lld", N, K);
  }
  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  gemv_i4_g128_h2_tpr_kernel<2, 128, 128><<<dim3(static_cast<unsigned>(N)), 128, 0, cs>>>(
      static_cast<const uint32_t*>(w4), static_cast<const __half*>(gs_f16),
      static_cast<const __half*>(x_f16), static_cast<float*>(y_f32),
      static_cast<int>(N), static_cast<int>(K));
  return cx::finish(e);
}

extern "C" int coffin_gemv_gu_silu_i4_h2_tpr128(const void* w4, const void* gs_f16,
                                                const void* x_f16, long long I, long long K,
                                                void* y_f16, void* stream,
                                                char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!w4 || !gs_f16 || !x_f16 || !y_f16) {
    return cx::fail(e, "gemv_gu_silu_i4_h2_tpr128 needs non-null pointers");
  }
  if (I <= 0 || K <= 0 || (K & 127) != 0) {
    return cx::fail(e, "gemv_gu_silu_i4_h2_tpr128 bad dims I=%lld K=%lld", I, K);
  }
  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  gemv_gu_silu_i4_h2_tpr_kernel<1, 128, 128><<<dim3(static_cast<unsigned>(I)), 128, 0, cs>>>(
      static_cast<const uint32_t*>(w4), static_cast<const __half*>(gs_f16),
      static_cast<const __half*>(x_f16), static_cast<__half*>(y_f16),
      static_cast<int>(I), static_cast<int>(K));
  return cx::finish(e);
}

extern "C" int coffin_gemv_gu_silu_i4_h2_bf16(const void* w4, const void* gs_f16,
                                              const void* x_f16, long long I, long long K,
                                              void* y_bf16, void* stream,
                                              char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!w4 || !gs_f16 || !x_f16 || !y_bf16) {
    return cx::fail(e, "gemv_gu_silu_i4_h2_bf16 needs non-null pointers");
  }
  if (I <= 0 || K <= 0 || (K & 127) != 0) {
    return cx::fail(e, "gemv_gu_silu_i4_h2_bf16 bad dims I=%lld K=%lld", I, K);
  }
  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  constexpr int ROWS = 256 / 32;
  const int blocks = static_cast<int>((I + ROWS - 1) / ROWS);
  gemv_gu_silu_i4_h2_bf16_kernel<2, 32, 256><<<dim3(static_cast<unsigned>(blocks)), 256, 0, cs>>>(
      static_cast<const uint32_t*>(w4), static_cast<const __half*>(gs_f16),
      static_cast<const __half*>(x_f16), static_cast<uint16_t*>(y_bf16),
      static_cast<int>(I), static_cast<int>(K));
  return cx::finish(e);
}

extern "C" int coffin_gemv_i4_g128_h2_add_rms_f16(
    const void* w4, const void* gs_f16, const void* x_f16,
    long long N, long long K, void* y_tmp, void* res_x,
    const void* norm_w, void* out_f16, void* counter, float eps,
    void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!w4 || !gs_f16 || !x_f16 || !y_tmp || !res_x || !norm_w || !out_f16 || !counter) {
    return cx::fail(e, "gemv_i4_g128_h2_add_rms_f16 needs non-null pointers");
  }
  if (N <= 0 || K <= 0 || (K & 127) != 0) {
    return cx::fail(e, "gemv_i4_g128_h2_add_rms_f16 bad dims N=%lld K=%lld", N, K);
  }
  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  constexpr int ROWS = 512 / 32;
  const int blocks = static_cast<int>((N + ROWS - 1) / ROWS);
  gemv_i4_g128_h2_add_rms_f16_kernel<2, 512><<<dim3(static_cast<unsigned>(blocks)), 512, 0, cs>>>(
      static_cast<const uint32_t*>(w4), static_cast<const __half*>(gs_f16),
      static_cast<const __half*>(x_f16), static_cast<float*>(y_tmp),
      static_cast<float*>(res_x), static_cast<const float*>(norm_w),
      static_cast<__half*>(out_f16), static_cast<unsigned int*>(counter),
      static_cast<int>(N), static_cast<int>(K), eps);
  return cx::finish(e);
}

extern "C" int coffin_gemv_gu_silu_bf16x(const void* wtn, const void* x_bf16,
                                         const void* scale, long long I, long long K,
                                         void* y_bf16, void* stream,
                                         char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (wtn == nullptr || x_bf16 == nullptr || scale == nullptr || y_bf16 == nullptr) {
    return cx::fail(e, "gemv_gu_silu_bf16x needs non-null pointers");
  }
  if (I <= 0 || K <= 0) return cx::fail(e, "gemv_gu_silu_bf16x bad dims I=%lld K=%lld", I, K);
  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  constexpr int th = 128;
  constexpr int grps = th / 32;
  const int blocks = static_cast<int>((I + grps - 1) / grps);
  const int aligned4 = ((K & 3) == 0 && (reinterpret_cast<uintptr_t>(wtn) & 3u) == 0 &&
                        (reinterpret_cast<uintptr_t>(x_bf16) & 7u) == 0) ? 1 : 0;
  gemv_gu_silu_bf16x_kernel<2><<<dim3(static_cast<unsigned>(blocks)), th, 0, cs>>>(
      static_cast<const int8_t*>(wtn), static_cast<const uint16_t*>(x_bf16),
      static_cast<const float*>(scale), static_cast<uint16_t*>(y_bf16),
      static_cast<int>(I), static_cast<int>(K), aligned4);
  return cx::finish(e);
}

extern "C" int coffin_gemv_gu_silu_intlv_bf16x(const void* w_intlv,
                                               const void* x_bf16,
                                               const void* s_intlv,
                                               long long I, long long K,
                                               void* y_bf16, void* stream,
                                               char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (!w_intlv || !x_bf16 || !s_intlv || !y_bf16) {
    return cx::fail(e, "gemv_gu_silu_intlv_bf16x needs non-null pointers");
  }
  if (I <= 0 || K <= 0 || (K & 3) != 0 ||
      (reinterpret_cast<uintptr_t>(w_intlv) & 3u) != 0 ||
      (reinterpret_cast<uintptr_t>(x_bf16) & 7u) != 0) {
    return cx::fail(e, "gemv_gu_silu_intlv_bf16x bad dims/alignment I=%lld K=%lld", I, K);
  }
  cudaStream_t cs = reinterpret_cast<cudaStream_t>(stream);
  gemv_gu_silu_intlv_bf16x_kernel<2, 128, 128><<<dim3(static_cast<unsigned>(I)),
                                                 128, 0, cs>>>(
      static_cast<const int8_t*>(w_intlv), static_cast<const uint16_t*>(x_bf16),
      static_cast<const float*>(s_intlv), static_cast<uint16_t*>(y_bf16),
      static_cast<int>(I), static_cast<int>(K));
  return cx::finish(e);
}
