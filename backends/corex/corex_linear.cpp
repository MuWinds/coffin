// @file corex_linear.cpp
// @brief Device-side linear algebra used by the model runners: cached-weight
//        GEMM dispatch (cublas TN / NN / NT, W8A8, W4 dyadic), the fused
//        gate-up-SiLU-prequant prefill path, and the GEMM profiler counters.

#include "corex_backend.hpp"

#ifdef COFFIN_HAVE_COREX

namespace coffin {
namespace corex_detail {

namespace {
struct GemmProfAcc {
  double quant_ms = 0, gemm_ms = 0, epi_ms = 0;
  double gu_quant_ms = 0, gu_gemm_ms = 0, gu_fus_ms = 0, dn_gemm_ms = 0, dn_epi_ms = 0;
  int calls = 0, gu_calls = 0;
};
GemmProfAcc g_gprof;
}  // namespace

void CorexBackend::reset_gemm_prof() { g_gprof = GemmProfAcc{}; }
void CorexBackend::dump_gemm_prof(int64_t m) {
  if (g_gprof.calls == 0 && g_gprof.gu_calls == 0) return;
  std::fprintf(stderr,
               "[prof_gemm] M=%lld lin(%d calls): quant=%.2f gemm=%.2f epi=%.2f ms | "
               "mlp(%d calls): q=%.2f gu=%.2f fus=%.2f dn=%.2f epi=%.2f ms\n",
               static_cast<long long>(m), g_gprof.calls,
               g_gprof.quant_ms, g_gprof.gemm_ms, g_gprof.epi_ms,
               g_gprof.gu_calls, g_gprof.gu_quant_ms, g_gprof.gu_gemm_ms,
               g_gprof.gu_fus_ms, g_gprof.dn_gemm_ms, g_gprof.dn_epi_ms);
  std::fflush(stderr);
}

void CorexBackend::linear_dev(const CachedWeight& cw, const void* x_dev, int64_t m,
                              void* y_dev, CxErrBuf& err) {
  void* st = device_.stream();
  const int64_t N = cw.n;
  const int64_t K = cw.k;

  if (cw.quantized) {
    // Decode / tiny batch (M <= 8): BI-V100 warp-shuffle coalesced GEMV (450-512 GB/s).
    if (m == 1) {
      const int rc = coffin_gemv_nk_i8(cw.w.ptr(), x_dev, CX_KF32, cw.s.ptr(), N, K,
                                       y_dev, 128, 4, (N >= 2560 ? 2 : 1), st,
                                       err.buf, CX_ERR_LEN);
      err.check(rc, "gemv_nk_i8");
      return;
    }
    // Prefill (M > 8, K % 128 == 0): libcublas W8A8 zero-copy TN (39.5 TOPS on BI-V100).
    if (m > 8 && cublas_.available() && (K % 128) == 0) {
      static const bool pg = env_flag_default("COFFIN_COREX_PROF_GEMM", false);
      auto ev_ms = [&](CXevent a, CXevent b) {
        detail::cudaEventSynchronize(b);
        float ms = 0.f; detail::cudaEventElapsedTime(&ms, a, b); return ms;
      };
      CXevent ea = nullptr, eb = nullptr;
      if (pg) { detail::cudaEventCreate(&ea); detail::cudaEventCreate(&eb); detail::cudaEventRecord(ea, device_.stream()); }
      const size_t xq_bytes = static_cast<size_t>(m) * K;
      const size_t xs_bytes = static_cast<size_t>(m) * sizeof(float);
      auto& xqb = xq_i8_.ensure(xq_bytes);
      auto& xsb = xs_f32_.ensure(xs_bytes);
      const int qrc = coffin_quant_act_i8(x_dev, xqb.ptr(), xsb.ptr(), m, K,
                                          CX_KF32, st, err.buf, CX_ERR_LEN);
      err.check(qrc, "quant_act_i8");
      if (pg) { detail::cudaEventRecord(eb, device_.stream()); g_gprof.quant_ms += ev_ms(ea, eb); detail::cudaEventRecord(ea, device_.stream()); }

      const W8Mode mode = get_w8_mode();
      const int8_t* w_kn = (mode != W8Mode::TN && N <= CX_LIB_MAX_N) ? ensure_w_kn(cw) : nullptr;
      const int64_t max_nb = std::min<int64_t>(N, CX_LIB_MAX_N);
      const int64_t ldc = (w_kn != nullptr) ? pick_i8_ldc(N, K) : max_nb;
      const int64_t mp = (mode == W8Mode::NT && w_kn != nullptr) ? ((m + 15) & ~15) : m;
      const int64_t ldb = mp + 32;
      auto& cb = c_i32_.ensure(static_cast<size_t>(mp) * ldc * sizeof(int32_t));
      if (mode == W8Mode::NT && w_kn != nullptr) {
        auto& xkm = xkm_i8_.ensure(static_cast<size_t>(K) * ldb);
        err.check(coffin_transpose_i8(xqb.ptr(), xkm.ptr(), m, K, K, ldb, st,
                                      err.buf, CX_ERR_LEN),
                  "transpose_i8(xkm)");
      }
      bool cublas_ok = true;
      for (int64_t n0 = 0; n0 < N; n0 += CX_LIB_MAX_N) {
        const int64_t nb = std::min<int64_t>(CX_LIB_MAX_N, N - n0);
        int grc = -1;
        if (mode == W8Mode::NT && w_kn != nullptr) {
          grc = cublas_.gemm_ex_i8_nt(w_kn, static_cast<const int8_t*>(xkm_i8_.buf.ptr()),
                                      static_cast<int32_t*>(cb.ptr()),
                                      static_cast<int>(mp), static_cast<int>(nb),
                                      static_cast<int>(K), static_cast<int>(ldb),
                                      static_cast<int>(ldc), device_.stream());
        } else if (mode == W8Mode::NN && w_kn != nullptr) {
          grc = cublas_.gemm_ex_i8_nn(w_kn, static_cast<const int8_t*>(xqb.ptr()),
                                      static_cast<int32_t*>(cb.ptr()),
                                      static_cast<int>(m), static_cast<int>(nb),
                                      static_cast<int>(K), static_cast<int>(ldc),
                                      device_.stream());
        } else {
          const int8_t* wptr = static_cast<const int8_t*>(cw.w.ptr()) +
                               static_cast<size_t>(n0) * K;
          grc = cublas_.gemm_ex_i8_tn(wptr, static_cast<const int8_t*>(xqb.ptr()),
                                      static_cast<int32_t*>(cb.ptr()),
                                      static_cast<int>(m), static_cast<int>(nb),
                                      static_cast<int>(K), device_.stream());
        }
        if (grc != 0) {
          cublas_ok = false;
          break;
        }
        if (pg) { detail::cudaEventRecord(eb, device_.stream()); g_gprof.gemm_ms += ev_ms(ea, eb); detail::cudaEventRecord(ea, device_.stream()); }
        const float* wsptr = static_cast<const float*>(cw.s.ptr()) + n0;
        float* yptr = static_cast<float*>(y_dev) + n0;
        const int64_t use_ldc = (w_kn != nullptr) ? ldc : nb;
        const int erc = coffin_w8a8_epilogue_ldc(cb.ptr(), xsb.ptr(), wsptr, yptr, m, nb,
                                                 use_ldc, N, CX_KF32, st, err.buf, CX_ERR_LEN);
        err.check(erc, "w8a8_epilogue_ldc");
        if (pg) { detail::cudaEventRecord(eb, device_.stream()); g_gprof.epi_ms += ev_ms(ea, eb); detail::cudaEventRecord(ea, device_.stream()); }
      }
      if (pg) { ++g_gprof.calls; detail::cudaEventDestroy(ea); detail::cudaEventDestroy(eb); }
      if (cublas_ok) return;
    }
    // Small-M multi-row bf16x GEMV (2..8 rows share each int8 weight load).
    if (m >= 2 && m <= 8 && (K % 128) == 0 &&
        env_flag_default("COFFIN_CX_I8_BF16X_M", true)) {
      void* xb = xb_m_.ptr(static_cast<size_t>(m) * K * sizeof(uint16_t));
      err.check(coffin_f32_to_bf16(x_dev, xb, static_cast<long long>(m) * K,
                                   st, err.buf, CX_ERR_LEN),
                "f32_to_bf16(i8 mrow)");
      err.check(coffin_gemm_i8_bf16x_m(cw.w.ptr(), xb, cw.s.ptr(), y_dev, N, K,
                                       static_cast<int>(m), st, err.buf, CX_ERR_LEN),
                "gemm_i8_bf16x_m");
      return;
    }
    // Fallback: tiled warp-shuffle kernel (handles M in 2..8 or non-aligned K).
    const int rc = coffin_gemm_seq_i8(cw.w.ptr(), x_dev, CX_KF32, cw.s.ptr(), m, N, K,
                                      y_dev, 128, (N >= 2560 ? 2 : 1), st,
                                      err.buf, CX_ERR_LEN);
    err.check(rc, "gemm_seq_i8");
    return;
  }

  // Dense F32 path.
  if (m == 1) {
    const int rc = coffin_gemv_nk_dense(cw.w.ptr(), x_dev, CX_KF32, N, K, y_dev, 128,
                                        st, err.buf, CX_ERR_LEN);
    err.check(rc, "gemv_nk_dense");
    return;
  }
  if (m > 8 && cublas_.available() && (K % 32) == 0) {
    bool cublas_ok = true;
    for (int64_t n0 = 0; n0 < N; n0 += CX_LIB_MAX_N) {
      const int64_t nb = std::min<int64_t>(CX_LIB_MAX_N, N - n0);
      const float* wptr = static_cast<const float*>(cw.w.ptr()) +
                          static_cast<size_t>(n0) * K;
      float* yptr = static_cast<float*>(y_dev) + n0;
      if (N == nb) {
        if (cublas_.gemm_ex_f32_tn(wptr, static_cast<const float*>(x_dev), yptr,
                                    static_cast<int>(m), static_cast<int>(nb),
                                    static_cast<int>(K), device_.stream()) != 0) {
          cublas_ok = false;
          break;
        }
      } else {
        // Non-contiguous ldc slice: write into scratch row-major [m, nb] then scatter.
        auto& tmp = c_i32_.ensure(static_cast<size_t>(m) * nb * sizeof(float));
        if (cublas_.gemm_ex_f32_tn(wptr, static_cast<const float*>(x_dev),
                                    static_cast<float*>(tmp.ptr()),
                                    static_cast<int>(m), static_cast<int>(nb),
                                    static_cast<int>(K), device_.stream()) != 0) {
          cublas_ok = false;
          break;
        }
        // Fallback when N > 131072 dense (rare; lm_head uses int8 by default).
        cublas_ok = false;
        break;
      }
    }
    if (cublas_ok) return;
  }
  const int rc = coffin_gemm_seq_dense(cw.w.ptr(), x_dev, CX_KF32, m, N, K, y_dev, 128,
                                       st, err.buf, CX_ERR_LEN);
  err.check(rc, "gemm_seq_dense");
}

bool CorexBackend::linear_dev_prequant(const CachedWeight& cw, const void* xq_dev,
                                       const void* xs_dev, int64_t m, void* y_dev,
                                       CxErrBuf& err) {
  const int64_t N = cw.n;
  const int64_t K = cw.k;
  if (m <= 8 || !cw.quantized || !cublas_.available() || (K % 128) != 0) {
    return false;
  }
  static const bool pg = env_flag_default("COFFIN_COREX_PROF_GEMM", false);
  auto ev_ms = [&](CXevent a, CXevent b) {
    detail::cudaEventSynchronize(b);
    float ms = 0.f; detail::cudaEventElapsedTime(&ms, a, b); return ms;
  };
  CXevent ea = nullptr, eb = nullptr;
  if (pg) { detail::cudaEventCreate(&ea); detail::cudaEventCreate(&eb); }
  void* st = device_.stream();
  const W8Mode mode = get_w8_mode();
  const int8_t* w_kn = (mode != W8Mode::TN && N <= CX_LIB_MAX_N) ? ensure_w_kn(cw) : nullptr;
  const int64_t max_nb = std::min<int64_t>(N, CX_LIB_MAX_N);
  const int64_t ldc = (w_kn != nullptr) ? pick_i8_ldc(N, K) : max_nb;
  const int64_t mp = (mode == W8Mode::NT && w_kn != nullptr) ? ((m + 15) & ~15) : m;
  const int64_t ldb = mp + 32;
  auto& cb = c_i32_.ensure(static_cast<size_t>(mp) * ldc * sizeof(int32_t));
  if (mode == W8Mode::NT && w_kn != nullptr) {
    auto& xkm = xkm_i8_.ensure(static_cast<size_t>(K) * ldb);
    err.check(coffin_transpose_i8(xq_dev, xkm.ptr(), m, K, K, ldb, st,
                                  err.buf, CX_ERR_LEN),
              "transpose_i8(xkm_pq)");
  }
  bool ok = true;
  for (int64_t n0 = 0; n0 < N; n0 += CX_LIB_MAX_N) {
    const int64_t nb = std::min<int64_t>(CX_LIB_MAX_N, N - n0);
    if (pg) detail::cudaEventRecord(ea, device_.stream());
    int grc = -1;
    if (mode == W8Mode::NT && w_kn != nullptr) {
      grc = cublas_.gemm_ex_i8_nt(w_kn, static_cast<const int8_t*>(xkm_i8_.buf.ptr()),
                                  static_cast<int32_t*>(cb.ptr()),
                                  static_cast<int>(mp), static_cast<int>(nb),
                                  static_cast<int>(K), static_cast<int>(ldb),
                                  static_cast<int>(ldc), device_.stream());
    } else if (mode == W8Mode::NN && w_kn != nullptr) {
      grc = cublas_.gemm_ex_i8_nn(w_kn, static_cast<const int8_t*>(xq_dev),
                                  static_cast<int32_t*>(cb.ptr()),
                                  static_cast<int>(m), static_cast<int>(nb),
                                  static_cast<int>(K), static_cast<int>(ldc),
                                  device_.stream());
    } else {
      const int8_t* wptr = static_cast<const int8_t*>(cw.w.ptr()) +
                           static_cast<size_t>(n0) * K;
      grc = cublas_.gemm_ex_i8_tn(wptr, static_cast<const int8_t*>(xq_dev),
                                  static_cast<int32_t*>(cb.ptr()),
                                  static_cast<int>(m), static_cast<int>(nb),
                                  static_cast<int>(K), device_.stream());
    }
    if (grc != 0) {
      ok = false;
      break;
    }
    if (pg) { detail::cudaEventRecord(eb, device_.stream()); g_gprof.gemm_ms += ev_ms(ea, eb); detail::cudaEventRecord(ea, device_.stream()); }
    const float* wsptr = static_cast<const float*>(cw.s.ptr()) + n0;
    float* yptr = static_cast<float*>(y_dev) + n0;
    const int64_t use_ldc = (w_kn != nullptr) ? ldc : nb;
    err.check(coffin_w8a8_epilogue_ldc(cb.ptr(), xs_dev, wsptr, yptr, m, nb,
                                       use_ldc, N, CX_KF32, st, err.buf, CX_ERR_LEN),
              "w8a8_epilogue_ldc(prequant)");
    if (pg) { detail::cudaEventRecord(eb, device_.stream()); g_gprof.epi_ms += ev_ms(ea, eb); }
  }
  if (pg) { if (ok) ++g_gprof.calls; detail::cudaEventDestroy(ea); detail::cudaEventDestroy(eb); }
  return ok;
}

bool CorexBackend::linear_dev_gu_down_prefill_prequant(
    const CachedWeight& gu, const CachedWeight& dn,
    const void* xq_dev, const void* xs_dev, int64_t m, void* y_dev,
    GrowBuf& down_q, GrowBuf& down_s, CxErrBuf& err) {
  const int64_t I = gu.n / 2;
  const int64_t H = gu.k;
  if (m <= 8 || !gu.quantized || !dn.quantized || !cublas_.available() ||
      (H % 128) != 0 || (I % 128) != 0 || gu.n > CX_LIB_MAX_N || dn.n > CX_LIB_MAX_N ||
      dn.k != I || static_cast<size_t>(I) * sizeof(float) > 48 * 1024) {
    return false;
  }
  static const bool pg = env_flag_default("COFFIN_COREX_PROF_GEMM", false);
  auto ev_ms = [&](CXevent a, CXevent b) {
    detail::cudaEventSynchronize(b);
    float ms = 0.f; detail::cudaEventElapsedTime(&ms, a, b); return ms;
  };
  CXevent ea = nullptr, eb = nullptr;
  if (pg) { detail::cudaEventCreate(&ea); detail::cudaEventCreate(&eb); detail::cudaEventRecord(ea, device_.stream()); }
  void* st = device_.stream();
  const W8Mode mode = get_w8_mode();
  const int8_t* gu_kn = (mode != W8Mode::TN) ? ensure_w_kn(gu) : nullptr;
  const int8_t* dn_kn = (mode != W8Mode::TN) ? ensure_w_kn(dn) : nullptr;
  const int64_t gu_ldc = (gu_kn != nullptr) ? pick_i8_ldc(gu.n, H) : gu.n;
  const int64_t dn_ldc = (dn_kn != nullptr) ? pick_i8_ldc(dn.n, I) : dn.n;
  const int64_t mp = (mode == W8Mode::NT && gu_kn != nullptr) ? ((m + 15) & ~15) : m;
  const int64_t ldb = mp + 32;
  auto& cb_gu = c_i32_.ensure(static_cast<size_t>(mp) * gu_ldc * sizeof(int32_t));
  int grc_gu = -1;
  if (mode == W8Mode::NT && gu_kn != nullptr) {
    auto& xkm = xkm_i8_.ensure(static_cast<size_t>(std::max(H, I)) * ldb);
    err.check(coffin_transpose_i8(xq_dev, xkm.ptr(), m, H, H, ldb, st,
                                  err.buf, CX_ERR_LEN),
              "transpose_i8(gu_xkm)");
    grc_gu = cublas_.gemm_ex_i8_nt(gu_kn, static_cast<const int8_t*>(xkm.ptr()),
                                   static_cast<int32_t*>(cb_gu.ptr()),
                                   static_cast<int>(mp), static_cast<int>(gu.n),
                                   static_cast<int>(H), static_cast<int>(ldb),
                                   static_cast<int>(gu_ldc), device_.stream());
  } else if (mode == W8Mode::NN && gu_kn != nullptr) {
    grc_gu = cublas_.gemm_ex_i8_nn(gu_kn, static_cast<const int8_t*>(xq_dev),
                                   static_cast<int32_t*>(cb_gu.ptr()),
                                   static_cast<int>(m), static_cast<int>(gu.n),
                                   static_cast<int>(H), static_cast<int>(gu_ldc),
                                   device_.stream());
  } else {
    grc_gu = cublas_.gemm_ex_i8_tn(static_cast<const int8_t*>(gu.w.ptr()),
                                   static_cast<const int8_t*>(xq_dev),
                                   static_cast<int32_t*>(cb_gu.ptr()),
                                   static_cast<int>(m), static_cast<int>(gu.n),
                                   static_cast<int>(H), device_.stream());
  }
  if (grc_gu != 0) {
    if (pg) { detail::cudaEventDestroy(ea); detail::cudaEventDestroy(eb); }
    return false;
  }
  if (pg) { detail::cudaEventRecord(eb, device_.stream()); g_gprof.gu_gemm_ms += ev_ms(ea, eb); detail::cudaEventRecord(ea, device_.stream()); }
  auto& dqb = down_q.ensure(static_cast<size_t>(m) * I);
  auto& dsb = down_s.ensure(static_cast<size_t>(m) * sizeof(float));
  err.check(coffin_w8a8_gu_silu_quant_i8_ldc(cb_gu.ptr(), xs_dev, gu.s.ptr(),
                                             dqb.ptr(), dsb.ptr(), m, I, gu_ldc, st,
                                             err.buf, CX_ERR_LEN),
            "w8a8_gu_silu_quant_i8_ldc(pq)");
  if (pg) { detail::cudaEventRecord(eb, device_.stream()); g_gprof.gu_fus_ms += ev_ms(ea, eb); detail::cudaEventRecord(ea, device_.stream()); }
  int grc_dn = -1;
  if (mode == W8Mode::NT && dn_kn != nullptr) {
    auto& xkm = xkm_i8_.ensure(static_cast<size_t>(std::max(H, I)) * ldb);
    err.check(coffin_transpose_i8(dqb.ptr(), xkm.ptr(), m, I, I, ldb, st,
                                  err.buf, CX_ERR_LEN),
              "transpose_i8(dn_xkm)");
    grc_dn = cublas_.gemm_ex_i8_nt(dn_kn, static_cast<const int8_t*>(xkm.ptr()),
                                   static_cast<int32_t*>(cb_gu.ptr()),
                                   static_cast<int>(mp), static_cast<int>(dn.n),
                                   static_cast<int>(I), static_cast<int>(ldb),
                                   static_cast<int>(dn_ldc), device_.stream());
  } else if (mode == W8Mode::NN && dn_kn != nullptr) {
    grc_dn = cublas_.gemm_ex_i8_nn(dn_kn, static_cast<const int8_t*>(dqb.ptr()),
                                   static_cast<int32_t*>(cb_gu.ptr()),
                                   static_cast<int>(m), static_cast<int>(dn.n),
                                   static_cast<int>(I), static_cast<int>(dn_ldc),
                                   device_.stream());
  } else {
    grc_dn = cublas_.gemm_ex_i8_tn(static_cast<const int8_t*>(dn.w.ptr()),
                                   static_cast<const int8_t*>(dqb.ptr()),
                                   static_cast<int32_t*>(cb_gu.ptr()),
                                   static_cast<int>(m), static_cast<int>(dn.n),
                                   static_cast<int>(I), device_.stream());
  }
  if (grc_dn != 0) {
    if (pg) { detail::cudaEventDestroy(ea); detail::cudaEventDestroy(eb); }
    return false;
  }
  if (pg) { detail::cudaEventRecord(eb, device_.stream()); g_gprof.dn_gemm_ms += ev_ms(ea, eb); detail::cudaEventRecord(ea, device_.stream()); }
  err.check(coffin_w8a8_epilogue_ldc(cb_gu.ptr(), dsb.ptr(), dn.s.ptr(), y_dev,
                                     m, dn.n, dn_ldc, dn.n, CX_KF32, st,
                                     err.buf, CX_ERR_LEN),
            "w8a8_epilogue_ldc(down_pq)");
  if (pg) { detail::cudaEventRecord(eb, device_.stream()); g_gprof.dn_epi_ms += ev_ms(ea, eb); ++g_gprof.gu_calls; detail::cudaEventDestroy(ea); detail::cudaEventDestroy(eb); }
  return true;
}

bool CorexBackend::linear_dev_gu_down_prefill(const CachedWeight& gu,
                                              const CachedWeight& dn,
                                              const void* x_dev, int64_t m,
                                              void* y_dev, GrowBuf& down_q,
                                              GrowBuf& down_s, CxErrBuf& err) {
  const int64_t I = gu.n / 2;
  const int64_t H = gu.k;
  if (m <= 8 || !gu.quantized || !dn.quantized || !cublas_.available() ||
      (H % 128) != 0 || (I % 128) != 0 || gu.n > CX_LIB_MAX_N || dn.n > CX_LIB_MAX_N ||
      dn.k != I || static_cast<size_t>(I) * sizeof(float) > 48 * 1024) {
    return false;
  }
  static const bool pg = env_flag_default("COFFIN_COREX_PROF_GEMM", false);
  auto ev_ms = [&](CXevent a, CXevent b) {
    detail::cudaEventSynchronize(b);
    float ms = 0.f; detail::cudaEventElapsedTime(&ms, a, b); return ms;
  };
  CXevent ea = nullptr, eb = nullptr;
  if (pg) { detail::cudaEventCreate(&ea); detail::cudaEventCreate(&eb); detail::cudaEventRecord(ea, device_.stream()); }
  void* st = device_.stream();
  auto& xqb = xq_i8_.ensure(static_cast<size_t>(m) * H);
  auto& xsb = xs_f32_.ensure(static_cast<size_t>(m) * sizeof(float));
  err.check(coffin_quant_act_i8(x_dev, xqb.ptr(), xsb.ptr(), m, H, CX_KF32, st,
                                err.buf, CX_ERR_LEN),
            "quant_act_i8(gu)");
  if (pg) { detail::cudaEventRecord(eb, device_.stream()); g_gprof.gu_quant_ms += ev_ms(ea, eb); detail::cudaEventRecord(ea, device_.stream()); }
  auto& cb_gu = c_i32_.ensure(static_cast<size_t>(m) * gu.n * sizeof(int32_t));
  if (cublas_.gemm_ex_i8_tn(static_cast<const int8_t*>(gu.w.ptr()),
                            static_cast<const int8_t*>(xqb.ptr()),
                            static_cast<int32_t*>(cb_gu.ptr()),
                            static_cast<int>(m), static_cast<int>(gu.n),
                            static_cast<int>(H), device_.stream()) != 0) {
    if (pg) { detail::cudaEventDestroy(ea); detail::cudaEventDestroy(eb); }
    return false;
  }
  if (pg) { detail::cudaEventRecord(eb, device_.stream()); g_gprof.gu_gemm_ms += ev_ms(ea, eb); detail::cudaEventRecord(ea, device_.stream()); }
  auto& dqb = down_q.ensure(static_cast<size_t>(m) * I);
  auto& dsb = down_s.ensure(static_cast<size_t>(m) * sizeof(float));
  err.check(coffin_w8a8_gu_silu_quant_i8(cb_gu.ptr(), xsb.ptr(), gu.s.ptr(),
                                         dqb.ptr(), dsb.ptr(), m, I, st,
                                         err.buf, CX_ERR_LEN),
            "w8a8_gu_silu_quant_i8");
  if (pg) { detail::cudaEventRecord(eb, device_.stream()); g_gprof.gu_fus_ms += ev_ms(ea, eb); detail::cudaEventRecord(ea, device_.stream()); }
  if (cublas_.gemm_ex_i8_tn(static_cast<const int8_t*>(dn.w.ptr()),
                            static_cast<const int8_t*>(dqb.ptr()),
                            static_cast<int32_t*>(cb_gu.ptr()),
                            static_cast<int>(m), static_cast<int>(dn.n),
                            static_cast<int>(I), device_.stream()) != 0) {
    if (pg) { detail::cudaEventDestroy(ea); detail::cudaEventDestroy(eb); }
    return false;
  }
  if (pg) { detail::cudaEventRecord(eb, device_.stream()); g_gprof.dn_gemm_ms += ev_ms(ea, eb); detail::cudaEventRecord(ea, device_.stream()); }
  err.check(coffin_w8a8_epilogue(cb_gu.ptr(), dsb.ptr(), dn.s.ptr(), y_dev,
                                 m, dn.n, dn.n, CX_KF32, st, err.buf, CX_ERR_LEN),
            "w8a8_epilogue(down)");
  if (pg) { detail::cudaEventRecord(eb, device_.stream()); g_gprof.dn_epi_ms += ev_ms(ea, eb); ++g_gprof.gu_calls; detail::cudaEventDestroy(ea); detail::cudaEventDestroy(eb); }
  return true;
}

}  // namespace corex_detail
}  // namespace coffin

#endif  // COFFIN_HAVE_COREX
