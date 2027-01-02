// @file corex_cublas.hpp
// @brief libcublas dlopen wrapper (zero-copy TN W8A8 / f32) and the int8
//        layout heuristics that pick the compute type and ldc padding.

#pragma once

#include "corex_types.hpp"

#ifdef COFFIN_HAVE_COREX

namespace coffin {
namespace corex_detail {

constexpr int CX_CUBLAS_OP_N = 0;
constexpr int CX_CUBLAS_OP_T = 1;
constexpr int CX_CUDA_R_32F = 0;
constexpr int CX_CUDA_R_16F = 2;
constexpr int CX_CUDA_R_8I = 3;  // NOT 8 (8 is CUDA_R_8U!)
constexpr int CX_CUDA_R_32I = 10;
constexpr int CX_CUBLAS_COMPUTE_32I_NEW = 0;
constexpr int CX_CUBLAS_COMPUTE_32F_NEW = 1;
constexpr int CX_CUBLAS_COMPUTE_32I_LEGACY = 10;
constexpr int CX_CUBLAS_COMPUTE_32F_LEGACY = 0;
constexpr int CX_CUBLAS_GEMM_DEFAULT = -1;

enum class W8Mode { TN, NN, NT };

inline W8Mode get_w8_mode() {
  static const W8Mode mode = []() {
    const char* v = std::getenv("COFFIN_CX_W8_MODE");
    if (v == nullptr || *v == '\0') return W8Mode::NN;
    if (std::strcmp(v, "tn") == 0 || std::strcmp(v, "TN") == 0) return W8Mode::TN;
    if (std::strcmp(v, "nt") == 0 || std::strcmp(v, "NT") == 0) return W8Mode::NT;
    return W8Mode::NN;
  }();
  return mode;
}

// BI-V100 atgp3 实测: c_i32 输出步长 ldc 按 +32 (gate_up +96) 错开 L2/HBM 银行冲突，
// 将 NT 算力从 32-39 TOPS 推升到 51-55 TOPS (down K=9216 保持 +0 = 60.1 TOPS)。
inline int64_t pick_i8_ldc(int64_t N, int64_t K) {
  if (get_w8_mode() == W8Mode::TN) return N;
  if (N == 18432 && K == 2560) return N + 96;
  if (N == 2560 && K == 9216) return N;
  // Qwen4-35B-A3B BI-V100 q4_chord_bench winners (+96 breaks power-of-2 L2/HBM bank conflicts!):
  if (N == 2048 && K == 4096) return N + 96;   // lin_out/o_proj: 47.9T -> 61.4T (+28%!)
  if (N == 2048 && K == 512)  return N + 96;   // shared_dn/moe_dn: 12.8T -> 24.4T (+90%!)
  if (N == 9216 && K == 2048) return N + 96;   // qkv: 33.6T -> 49.9T (+48%!)
  if ((N & 63) == 0) return N + 32;            // hc_up 6.1T->14.4T, qkvzb_a 33.5T->48.7T, shared_gu 33.4T->49.3T
  return N;
}

class CublasGemm {
 public:
  CublasGemm() { try_load(); }
  ~CublasGemm() {
    if (handle_ != nullptr && destroy_fn_ != nullptr) {
      destroy_fn_(handle_);
      handle_ = nullptr;
    }
    if (lib_ != nullptr) {
      dlclose(lib_);
      lib_ = nullptr;
    }
  }

  CublasGemm(const CublasGemm&) = delete;
  CublasGemm& operator=(const CublasGemm&) = delete;

  bool available() const { return ok_; }
  bool has_strided_batched() const { return ok_ && gemm_sb_ex_fn_ != nullptr; }

  // Zero-copy TN int8 GEMM: y[M,N] = xq[M,K] @ w[N,K]^T -> c_i32[M,N] (row-major).
  // Returns 0 on success, non-zero if caller should fall back to custom kernel.
  int gemm_ex_i8_tn(const int8_t* w_i8, const int8_t* xq_i8, int32_t* c_i32,
                    int M, int N, int K, CXstream stream) {
    if (!ok_) return -1;
    if (set_stream_fn_(handle_, stream) != 0) return -1;
    const int32_t alpha = 1;
    const int32_t beta = 0;
    return gemm_ex_fn_(handle_, CX_CUBLAS_OP_T, CX_CUBLAS_OP_N,
                       N, M, K, &alpha,
                       w_i8, CX_CUDA_R_8I, K,
                       xq_i8, CX_CUDA_R_8I, K,
                       &beta,
                       c_i32, CX_CUDA_R_32I, N,
                       compute_32i_, CX_CUBLAS_GEMM_DEFAULT);
  }

  // NN int8 GEMM with transposed weight W_kn [K,N] and row-major x_mk [M,K]:
  //   c_i32[M, ldc] = x_mk @ w_kn (atgp3 BI-V100: ldc=N+32 jumps 38T -> 51.5T!).
  int gemm_ex_i8_nn(const int8_t* w_kn, const int8_t* x_mk, int32_t* c_i32,
                    int M, int N, int K, int ldc, CXstream stream) {
    if (!ok_) return -1;
    if (set_stream_fn_(handle_, stream) != 0) return -1;
    const int32_t alpha = 1;
    const int32_t beta = 0;
    return gemm_ex_fn_(handle_, CX_CUBLAS_OP_N, CX_CUBLAS_OP_N,
                       N, M, K, &alpha,
                       w_kn, CX_CUDA_R_8I, N,
                       x_mk, CX_CUDA_R_8I, K,
                       &beta,
                       c_i32, CX_CUDA_R_32I, ldc,
                       compute_32i_, CX_CUBLAS_GEMM_DEFAULT);
  }

  // NT int8 GEMM with transposed weight W_kn [K,N] and transposed x_km [K,ldb]:
  //   c_i32[Mp, ldc] = x_km^T @ w_kn (atgp3 BI-V100: ldc=N+32 jumps 32T -> 53.6T!).
  int gemm_ex_i8_nt(const int8_t* w_kn, const int8_t* x_km, int32_t* c_i32,
                    int Mp, int N, int K, int ldb, int ldc, CXstream stream) {
    if (!ok_) return -1;
    if (set_stream_fn_(handle_, stream) != 0) return -1;
    const int32_t alpha = 1;
    const int32_t beta = 0;
    return gemm_ex_fn_(handle_, CX_CUBLAS_OP_N, CX_CUBLAS_OP_T,
                       N, Mp, K, &alpha,
                       w_kn, CX_CUDA_R_8I, N,
                       x_km, CX_CUDA_R_8I, ldb,
                       &beta,
                       c_i32, CX_CUDA_R_32I, ldc,
                       compute_32i_, CX_CUBLAS_GEMM_DEFAULT);
  }

  // StridedBatched FP16 GEMM (accumulate FP32 via legacy computeType on BI-V100).
  int gemm_sb_ex_f16(int opA, int opB, int m, int n, int k, float alpha,
                     const void* A, int lda, long long strideA,
                     const void* B, int ldb, long long strideB,
                     float beta, void* C, int ldc, long long strideC,
                     int batchCount, CXstream stream) {
    if (!ok_ || gemm_sb_ex_fn_ == nullptr) return -1;
    if (set_stream_fn_(handle_, stream) != 0) return -1;
    return gemm_sb_ex_fn_(handle_, opA, opB, m, n, k, &alpha,
                          A, CX_CUDA_R_16F, lda, strideA,
                          B, CX_CUDA_R_16F, ldb, strideB,
                          &beta, C, CX_CUDA_R_16F, ldc, strideC,
                          batchCount, CX_CUBLAS_COMPUTE_32F_LEGACY,
                          CX_CUBLAS_GEMM_DEFAULT);
  }

  int gemm_sb_f16_tn_f32(const void* w, const void* x, float* y, int m, int n, int k,
                         int batch, CXstream stream) {
    if (!has_strided_batched() || set_stream_fn_(handle_, stream) != 0) return -1;
    const float alpha = 1.f, beta = 0.f;
    return gemm_sb_ex_fn_(handle_, CX_CUBLAS_OP_T, CX_CUBLAS_OP_N, n, m, k, &alpha,
                          w, CX_CUDA_R_16F, k, 1LL * n * k,
                          x, CX_CUDA_R_16F, k, 1LL * m * k,
                          &beta, y, CX_CUDA_R_32F, n, 1LL * m * n, batch,
                          CX_CUBLAS_COMPUTE_32F_LEGACY, CX_CUBLAS_GEMM_DEFAULT);
  }

  // Zero-copy TN fp16->fp16 GEMM (ONLY safe when K <= 2048 on BI-V100; Hgemm K>=2049 truncates!).
  int gemm_ex_f16_tn_f16(const void* w_f16, const void* x_f16, void* y_f16,
                         int M, int N, int K, CXstream stream) {
    if (!ok_) return -1;
    if (set_stream_fn_(handle_, stream) != 0) return -1;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    return gemm_ex_fn_(handle_, CX_CUBLAS_OP_T, CX_CUBLAS_OP_N,
                       N, M, K, &alpha,
                       w_f16, CX_CUDA_R_16F, K,
                       x_f16, CX_CUDA_R_16F, K,
                       &beta,
                       y_f16, CX_CUDA_R_16F, N,
                       CX_CUBLAS_COMPUTE_32F_LEGACY, CX_CUBLAS_GEMM_DEFAULT);
  }

  // Zero-copy TN fp16->fp32 GEMM: y[M,N] = x[M,K] @ w[N,K]^T (accumulate FP32, legacy compute).
  // Uses CUDA_R_32F output to avoid BI-V100 Hgemm K>=2049 truncation bug.
  int gemm_ex_f16_tn_f32(const void* w_f16, const void* x_f16, float* y_f32,
                         int M, int N, int K, CXstream stream) {
    if (!ok_) return -1;
    if (set_stream_fn_(handle_, stream) != 0) return -1;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    return gemm_ex_fn_(handle_, CX_CUBLAS_OP_T, CX_CUBLAS_OP_N,
                       N, M, K, &alpha,
                       w_f16, CX_CUDA_R_16F, K,
                       x_f16, CX_CUDA_R_16F, K,
                       &beta,
                       y_f32, CX_CUDA_R_32F, N,
                       CX_CUBLAS_COMPUTE_32F_LEGACY, CX_CUBLAS_GEMM_DEFAULT);
  }

  // Zero-copy TN f32 GEMM: y[M,N] = x[M,K] @ w[N,K]^T.
  int gemm_ex_f32_tn(const float* w_f32, const float* x_f32, float* y_f32,
                     int M, int N, int K, CXstream stream) {
    if (!ok_) return -1;
    if (set_stream_fn_(handle_, stream) != 0) return -1;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    return gemm_ex_fn_(handle_, CX_CUBLAS_OP_T, CX_CUBLAS_OP_N,
                       N, M, K, &alpha,
                       w_f32, CX_CUDA_R_32F, K,
                       x_f32, CX_CUDA_R_32F, K,
                       &beta,
                       y_f32, CX_CUDA_R_32F, N,
                       compute_32f_, CX_CUBLAS_GEMM_DEFAULT);
  }

  // Zero-copy NN f32 GEMM: y[M,N] = x_mk[M,K] @ w_kn[K,N] (both row-major).
  int gemm_ex_f32_nn(const float* w_kn, const float* x_mk, float* y_mn,
                     int M, int N, int K, CXstream stream) {
    if (!ok_) return -1;
    if (set_stream_fn_(handle_, stream) != 0) return -1;
    const float alpha = 1.0f;
    const float beta = 0.0f;
    return gemm_ex_fn_(handle_, CX_CUBLAS_OP_N, CX_CUBLAS_OP_N,
                       N, M, K, &alpha,
                       w_kn, CX_CUDA_R_32F, N,
                       x_mk, CX_CUDA_R_32F, K,
                       &beta,
                       y_mn, CX_CUDA_R_32F, N,
                       compute_32f_, CX_CUBLAS_GEMM_DEFAULT);
  }

 private:
  using CreateFn = int (*)(void**);
  using DestroyFn = int (*)(void*);
  using SetStreamFn = int (*)(void*, void*);
  using GemmExFn = int (*)(void*, int, int, int, int, int, const void*,
                           const void*, int, int, const void*, int, int,
                           const void*, void*, int, int, int, int);
  using GemmSBExFn = int (*)(void*, int, int, int, int, int, const void*,
                             const void*, int, int, long long,
                             const void*, int, int, long long,
                             const void*, void*, int, int, long long,
                             int, int, int);

  void try_load() {
    if (!env_flag_default("COFFIN_USE_CUBLAS", true)) return;
    const char* env_comp = std::getenv("COFFIN_CUBLAS_COMPUTE");
    const bool use_new = (env_comp != nullptr && std::strcmp(env_comp, "new") == 0);
    compute_32i_ = use_new ? CX_CUBLAS_COMPUTE_32I_NEW : CX_CUBLAS_COMPUTE_32I_LEGACY;
    compute_32f_ = use_new ? CX_CUBLAS_COMPUTE_32F_NEW : CX_CUBLAS_COMPUTE_32F_LEGACY;

    std::vector<std::string> candidates;
    if (const char* p = std::getenv("COFFIN_CUBLAS"); p != nullptr && *p != '\0') {
      candidates.emplace_back(p);
    }
    candidates.emplace_back("libcublas.so.10");
    candidates.emplace_back("libcublas.so.11");
    candidates.emplace_back("libcublas.so");
    candidates.emplace_back("/usr/local/corex/lib64/libcublas.so.10");
    candidates.emplace_back("/usr/local/corex/lib64/libcublas.so");
    candidates.emplace_back("/usr/local/corex/lib/libcublas.so.10");
    candidates.emplace_back("/usr/local/corex/lib/libcublas.so");

    for (const auto& c : candidates) {
      void* h = dlopen(c.c_str(), RTLD_LAZY | RTLD_LOCAL);
      if (h == nullptr) continue;
      auto cr = reinterpret_cast<CreateFn>(dlsym(h, "cublasCreate_v2"));
      auto ds = reinterpret_cast<DestroyFn>(dlsym(h, "cublasDestroy_v2"));
      auto ss = reinterpret_cast<SetStreamFn>(dlsym(h, "cublasSetStream_v2"));
      auto gx = reinterpret_cast<GemmExFn>(dlsym(h, "cublasGemmEx"));
      auto gsb = reinterpret_cast<GemmSBExFn>(dlsym(h, "cublasGemmStridedBatchedEx"));
      if (!cr || !ds || !ss || !gx) {
        dlclose(h);
        continue;
      }
      void* handle = nullptr;
      if (cr(&handle) != 0 || handle == nullptr) {
        dlclose(h);
        continue;
      }
      lib_ = h;
      handle_ = handle;
      destroy_fn_ = ds;
      set_stream_fn_ = ss;
      gemm_ex_fn_ = gx;
      gemm_sb_ex_fn_ = gsb;
      ok_ = true;
      return;
    }
  }

  void* lib_ = nullptr;
  void* handle_ = nullptr;
  DestroyFn destroy_fn_ = nullptr;
  SetStreamFn set_stream_fn_ = nullptr;
  GemmExFn gemm_ex_fn_ = nullptr;
  GemmSBExFn gemm_sb_ex_fn_ = nullptr;
  int compute_32i_ = CX_CUBLAS_COMPUTE_32I_LEGACY;
  int compute_32f_ = CX_CUBLAS_COMPUTE_32F_LEGACY;
  bool ok_ = false;
};

}  // namespace corex_detail
}  // namespace coffin

#endif  // COFFIN_HAVE_COREX
