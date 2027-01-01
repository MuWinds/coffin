// @file backend_corex.cpp
// @brief CoreX (Iluvatar BI-V100) GPU backend:
//   * dlopen libcublas zero-copy TN path (W8A8 int8 39.5 TOPS / f32 12.6 TF)
//   * 32-lane warp-shuffle coalesced GEMV (450-512 GB/s)
//   * grow-only device scratch buffers + pinned host staging + cached weights/norms
//   * streaming split-K paged attention (KEY_BLOCK + int4 K loads)
//   * CorexQwen35Runner: full VRAM-resident single-stream Qwen3.5 forward
//
// Hard hardware constraints (platform/scow/AGENTS.md & BI-V100-card-profile.md):
//   * NO CUDA graph, NO cp.async, NO cudaMallocAsync.
//   * CUDA_R_8I = 3 (NOT 8); libcublas default computeType = legacy (10 / 0).
//   * i8 lda requires 32-byte alignment (guarded by K % 128 == 0); N > 131072 chunked.

#include "coffin/backend_accel.hpp"
#include "coffin/dtype.hpp"
#include "coffin/kv_cache.hpp"
#include "coffin/mm.hpp"
#include "coffin/models/qwen4exp/qwen4exp_vision.hpp"
#include "coffin/ops.hpp"
#include "coffin/quant.hpp"
#include "coffin/weight_cache.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#ifdef COFFIN_HAVE_COREX

#include <dlfcn.h>

#include "coffin/corex/corex_abi.h"
#include "coffin/corex/corex_runtime.h"
#include "coffin/corex/q4_expert_plan.h"

namespace coffin {
namespace {

using namespace corex;

constexpr int CX_ERR_LEN = 512;
constexpr int64_t CX_LIB_MAX_N = 131072;  // libcublas row-chunk ceiling (lm_head=248320)

// libcublas dynamic loader (matches coffin/cxrt/linalg.py)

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

bool env_flag_default(const char* name, bool def) {
  const char* v = std::getenv(name);
  if (v == nullptr || *v == '\0') return def;
  return (*v != '0' && *v != 'n' && *v != 'N' && *v != 'f' && *v != 'F');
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

struct CxErrBuf {
  char buf[CX_ERR_LEN] = {0};

  void check(int rc, const char* op) {
    if (rc != 0) {
      const std::string msg = buf[0] ? buf : std::string("unknown failure");
      throw corex::CxError(std::string("CoreX ") + op + ": " + msg);
    }
  }
};

// Grow-only device buffer slot.
struct GrowBuf {
  corex::CxDeviceBuffer buf;
  size_t cap = 0;

  corex::CxDeviceBuffer& ensure(size_t bytes) {
    if (cap >= bytes) return buf;
    buf = corex::CxDeviceBuffer(bytes);
    cap = bytes;
    return buf;
  }

  void* ptr(size_t bytes) { return ensure(bytes).ptr(); }
};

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

struct CachedWeight {
  corex::CxDeviceBuffer w;
  corex::CxDeviceBuffer s;  // empty for dense
  mutable corex::CxDeviceBuffer w_kn;   // [K, N] transposed cache for BI-V100 NT/NN prefill
  mutable corex::CxDeviceBuffer w4;     // [N, K/8] uint32 ATG 4-bit dyadic cache for decode
  mutable corex::CxDeviceBuffer w4_gs;  // [N, K/128] fp16 group scales (row scale folded)
  int64_t n = 0;
  int64_t k = 0;
  bool quantized = false;
};

inline int pick_attn_split(int64_t ctx_len, int64_t nh, int sm_count) {
  if (ctx_len < 256) return 1;
  int target_blocks = sm_count * 4;
  int split = static_cast<int>((target_blocks + nh - 1) / std::max<int64_t>(1, nh));
  if (split < 2) split = 2;
  if (split > 16) split = 16;
  const int max_by_len = static_cast<int>(std::max<int64_t>(1, ctx_len / 128));
  if (split > max_by_len) split = max_by_len;
  return std::max(1, split);
}

// CorexBackend

class CorexBackend : public Backend {
 public:
  explicit CorexBackend(int dev_id = -1) : device_(dev_id) {}

  const char* name() const override { return "corex"; }

  corex::CxDevice& device() { return device_; }
  CublasGemm& cublas() { return cublas_; }

  const CachedWeight& cache_weight(const LinearWeight& w, bool force_quant_f32 = false);
  const corex::CxDeviceBuffer& cache_f32(const float* host, int64_t n);
  const int8_t* ensure_w_kn(const CachedWeight& cw);
  bool ensure_w4(const CachedWeight& cw);

  // Device-to-device projection on the backend's stream (no host sync/copies).
  void linear_dev(const CachedWeight& cw, const void* x_dev, int64_t m, void* y_dev,
                  CxErrBuf& err);
  // Pre-quantized W8A8 projection: caller already produced (xq_i8, xs_f32).
  bool linear_dev_prequant(const CachedWeight& cw, const void* xq_dev,
                           const void* xs_dev, int64_t m, void* y_dev,
                           CxErrBuf& err);
  // Prefill fusion helper: gate_up W8A8 GEMM + fused epilogue/silu/quant_i8 + down W8A8 GEMM.
  bool linear_dev_gu_down_prefill(const CachedWeight& gu, const CachedWeight& dn,
                                  const void* x_dev, int64_t m, void* y_dev,
                                  GrowBuf& down_q, GrowBuf& down_s, CxErrBuf& err);
  bool linear_dev_gu_down_prefill_prequant(const CachedWeight& gu, const CachedWeight& dn,
                                           const void* xq_dev, const void* xs_dev,
                                           int64_t m, void* y_dev,
                                           GrowBuf& down_q, GrowBuf& down_s,
                                           CxErrBuf& err);
  static void reset_gemm_prof();
  static void dump_gemm_prof(int64_t m);

  // Backend interface (host pointers).
  void linear(const LinearWeight& w, const float* x, int64_t m, float* out) override;
  void linear_seq(const LinearWeight& w, const float* x, int64_t m, float* out) override;
  void rms_norm(const float* x, const float* gain, int64_t rows, int64_t cols,
                float eps, float* out) override;
  void add_rms_norm(float* x, const float* add, const float* gain, int64_t rows,
                    int64_t cols, float eps, float* out) override;
  void rms_norm_gated(const float* x, const float* gain, const float* gate,
                      int64_t rows, int64_t dv, float eps, float* out) override;
  void silu_mul(const float* gate, const float* up, int64_t n, float* out) override;
  void rope_apply(const float* q, const float* k, const float* cos, const float* sin,
                  int64_t rows, int64_t nh, int64_t nkv, int64_t hd, int64_t rotary_dim,
                  float* q_out, float* k_out) override;
  void mrope_apply(const float* q, const float* k, const float* cos, const float* sin,
                   int64_t rows, int64_t nh, int64_t nkv, int64_t hd, int64_t rotary_dim,
                   const std::vector<int64_t>& sections, float* q_out,
                   float* k_out) override;
  void kv_quant(const float* x, int64_t rows, int64_t cols, int8_t* out_q,
                float* out_s) override;
  void attn_paged(const float* q, const float* gate, const int8_t* kpool,
                  const int8_t* vpool, const float* kscale, const float* vscale,
                  const int64_t* slots, int64_t n, int64_t nh, int64_t nkv,
                  int64_t hd, float scale, float* out) override;
  void attn_prefill(const float* q, const float* gate, const int8_t* kpool,
                    const int8_t* vpool, const float* kscale, const float* vscale,
                    const int64_t* slots, int64_t q_rows, int64_t nh, int64_t nkv,
                    int64_t hd, float scale, float* out) override;
  void conv1d_silu(const float* conv_w, const float* x, float* conv_state, int64_t C,
                   int64_t K, float* out) override;
  void conv1d_silu_seq(const float* conv_w, const float* x, int64_t T, int64_t C,
                       int64_t K, float* conv_state, float* out) override;
  void delta_prologue(const float* q, const float* k, const float* v, const float* b,
                      const float* a, const float* neg_expA, const float* dt_bias,
                      float* q_out, float* k_out, float* v_out, float* beta, float* g,
                      int64_t num_v, int64_t dk, int64_t dv, int64_t rep,
                      float qscale) override;
  void delta_step(const float* q, const float* k, const float* v, const float* beta,
                  const float* g, float* state, int64_t num_v, int64_t dk, int64_t dv,
                  float* out) override;
  void delta_step_record(const float* q, const float* k, const float* v,
                         const float* beta, const float* g, float* state,
                         int64_t num_v, int64_t dk, int64_t dv, float* out,
                         float* record, int64_t slot) override;
  void delta_commit(const float* base, const float* record, int64_t steps, int64_t num_v,
                    int64_t dk, int64_t dv, float* state) override;

 private:
  corex::CxDevice device_;
  CublasGemm cublas_;

  // Resident caches (weights, scales, norms, conv taps, A/dt_bias).
  WeightDeviceCache<CachedWeight> weight_cache_;
  WeightDeviceCache<corex::CxDeviceBuffer> const_cache_;

  // Grow-only scratch buffers (zero cudaMalloc/cudaFree in steady state).
  GrowBuf xbuf_, ybuf_, abuf_, bbuf_, cbuf_, dbuf_, ebuf_;
  GrowBuf qbuf_, kbuf_, vbuf_, gbuf_, sbuf_, tbuf_;
  GrowBuf xq_i8_, xs_f32_, c_i32_, xkm_i8_;  // W8A8 prefill workspace (+ transposed x_km)
  GrowBuf xb_m_;                   // bf16 activation staging for small-M i8 bf16x multi GEMV
  GrowBuf part_acc_, part_ml_;      // split-K attention workspace
  GrowBuf sections_buf_;
};

const CachedWeight& CorexBackend::cache_weight(const LinearWeight& w,
                                               bool force_quant_f32) {
  const bool want_q = w.quantized || force_quant_f32;
  const void* ptr = w.quantized ? static_cast<const void*>(w.q.wq.i8())
                                : static_cast<const void*>(w.dense.f32());
  const WeightCacheKey key{ptr, w.n, w.k, want_q};
  if (const CachedWeight* hit = weight_cache_.find(key); hit != nullptr) {
    return *hit;
  }

  CachedWeight cw;
  cw.n = w.n;
  cw.k = w.k;
  cw.quantized = want_q;

  if (w.quantized) {
    const size_t wbytes = static_cast<size_t>(w.n) * w.k;
    cw.w = corex::CxDeviceBuffer(wbytes);
    cw.w.copy_host_to_device(w.q.wq.i8(), wbytes);
    const size_t sbytes = static_cast<size_t>(w.n) * sizeof(float);
    cw.s = corex::CxDeviceBuffer(sbytes);
    cw.s.copy_host_to_device(w.q.scale.data(), sbytes);
  } else if (force_quant_f32) {
    // Optional BI-V100 fast path: quantize dense lm_head [248320, 2560] to int8-nk
    // on upload (saves ~1.9 GB VRAM and ~3.8 ms/token on every decode step).
    QWeight qw = QWeight::quantize(w.dense.f32(), w.n, w.k);
    const size_t wbytes = static_cast<size_t>(w.n) * w.k;
    cw.w = corex::CxDeviceBuffer(wbytes);
    cw.w.copy_host_to_device(qw.wq.i8(), wbytes);
    const size_t sbytes = static_cast<size_t>(w.n) * sizeof(float);
    cw.s = corex::CxDeviceBuffer(sbytes);
    cw.s.copy_host_to_device(qw.scale.data(), sbytes);
  } else {
    const size_t wbytes = static_cast<size_t>(w.n) * w.k * sizeof(float);
    cw.w = corex::CxDeviceBuffer(wbytes);
    cw.w.copy_host_to_device(w.dense.f32(), wbytes);
  }
  return weight_cache_.get_or_insert(key, std::move(cw));
}

const corex::CxDeviceBuffer& CorexBackend::cache_f32(const float* host, int64_t n) {
  const WeightCacheKey key{host, n, 0, false};
  if (const corex::CxDeviceBuffer* hit = const_cache_.find(key); hit != nullptr) {
    return *hit;
  }
  const size_t bytes = static_cast<size_t>(n) * sizeof(float);
  corex::CxDeviceBuffer buf(bytes);
  buf.copy_host_to_device(host, bytes);
  return const_cache_.get_or_insert(key, std::move(buf));
}

const int8_t* CorexBackend::ensure_w_kn(const CachedWeight& cw) {
  if (!cw.quantized || cw.n <= 0 || cw.k <= 0 || cw.n > CX_LIB_MAX_N ||
      (cw.k % 128) != 0) {
    return nullptr;
  }
  if (cw.w_kn.ptr() != nullptr) return static_cast<const int8_t*>(cw.w_kn.ptr());
  const size_t bytes = static_cast<size_t>(cw.n) * cw.k;
  cw.w_kn = corex::CxDeviceBuffer(bytes);
  CxErrBuf err;
  err.check(coffin_transpose_i8(cw.w.ptr(), cw.w_kn.ptr(), cw.n, cw.k,
                                cw.k, cw.n, device_.stream(), err.buf, CX_ERR_LEN),
            "transpose_i8(w_kn)");
  return static_cast<const int8_t*>(cw.w_kn.ptr());
}

bool CorexBackend::ensure_w4(const CachedWeight& cw) {
  if (!cw.quantized || cw.n <= 0 || cw.k <= 0 || (cw.k & 127) != 0) return false;
  if (cw.w4.ptr() != nullptr) return true;
  const size_t w4_bytes = static_cast<size_t>(cw.n) * (static_cast<size_t>(cw.k) >> 3) * sizeof(uint32_t);
  const size_t gs_bytes = static_cast<size_t>(cw.n) * (static_cast<size_t>(cw.k) >> 7) * sizeof(uint16_t);
  cw.w4 = corex::CxDeviceBuffer(w4_bytes);
  cw.w4_gs = corex::CxDeviceBuffer(gs_bytes);
  CxErrBuf err;
  err.check(coffin_pack_i8_to_i4_g128(cw.w.ptr(), cw.s.ptr(), cw.w4.ptr(), cw.w4_gs.ptr(),
                                      cw.n, cw.k, device_.stream(), err.buf, CX_ERR_LEN),
            "pack_i8_to_i4_g128");
  return true;
}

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

// projection

void CorexBackend::linear(const LinearWeight& w, const float* x, int64_t m, float* out) {
  if (w.n <= 0 || w.k <= 0 || m <= 0) return;
  CxErrBuf err;
  const CachedWeight& cw = cache_weight(w);
  auto& xb = xbuf_.ensure(static_cast<size_t>(m) * w.k * sizeof(float));
  xb.copy_host_to_device_async(x, static_cast<size_t>(m) * w.k * sizeof(float),
                               device_.stream());
  auto& yb = ybuf_.ensure(static_cast<size_t>(m) * w.n * sizeof(float));
  linear_dev(cw, xb.ptr(), m, yb.ptr(), err);
  yb.copy_device_to_host_async(out, static_cast<size_t>(m) * w.n * sizeof(float),
                               device_.stream());
  device_.synchronize();
}

void CorexBackend::linear_seq(const LinearWeight& w, const float* x, int64_t m,
                              float* out) {
  linear(w, x, m, out);
}

// norms

void CorexBackend::rms_norm(const float* x, const float* gain, int64_t rows, int64_t cols,
                            float eps, float* out) {
  if (rows <= 0 || cols <= 0) return;
  CxErrBuf err;
  const size_t xbytes = static_cast<size_t>(rows) * cols * sizeof(float);
  auto& xb = xbuf_.ensure(xbytes);
  xb.copy_host_to_device_async(x, xbytes, device_.stream());
  const auto& gb = cache_f32(gain, cols);
  auto& yb = ybuf_.ensure(xbytes);
  const int rc = coffin_rms_norm(xb.ptr(), gb.ptr(), yb.ptr(), static_cast<int>(rows),
                                 static_cast<int>(cols), cols, eps, CX_KF32,
                                 device_.stream(), err.buf, CX_ERR_LEN);
  err.check(rc, "rms_norm");
  yb.copy_device_to_host_async(out, xbytes, device_.stream());
  device_.synchronize();
}

void CorexBackend::add_rms_norm(float* x, const float* add, const float* gain,
                                int64_t rows, int64_t cols, float eps, float* out) {
  if (rows <= 0 || cols <= 0) return;
  CxErrBuf err;
  const size_t xbytes = static_cast<size_t>(rows) * cols * sizeof(float);
  auto& xb = xbuf_.ensure(xbytes);
  auto& ab = abuf_.ensure(xbytes);
  xb.copy_host_to_device_async(x, xbytes, device_.stream());
  ab.copy_host_to_device_async(add, xbytes, device_.stream());
  const auto& gb = cache_f32(gain, cols);
  auto& yb = ybuf_.ensure(xbytes);
  const int rc = coffin_add_rms_norm(ab.ptr(), xb.ptr(), gb.ptr(), yb.ptr(),
                                     static_cast<int>(rows), static_cast<int>(cols),
                                     cols, eps, CX_KF32, device_.stream(),
                                     err.buf, CX_ERR_LEN);
  err.check(rc, "add_rms_norm");
  yb.copy_device_to_host_async(out, xbytes, device_.stream());
  xb.copy_device_to_host_async(x, xbytes, device_.stream());
  device_.synchronize();
}

void CorexBackend::rms_norm_gated(const float* x, const float* gain, const float* gate,
                                  int64_t rows, int64_t dv, float eps, float* out) {
  if (rows <= 0 || dv <= 0) return;
  CxErrBuf err;
  const size_t xbytes = static_cast<size_t>(rows) * dv * sizeof(float);
  auto& xb = xbuf_.ensure(xbytes);
  auto& gateb = gbuf_.ensure(xbytes);
  xb.copy_host_to_device_async(x, xbytes, device_.stream());
  gateb.copy_host_to_device_async(gate, xbytes, device_.stream());
  const auto& gb = cache_f32(gain, dv);
  auto& yb = ybuf_.ensure(xbytes);
  const int rc = coffin_rms_norm_gated(xb.ptr(), gb.ptr(), gateb.ptr(), yb.ptr(),
                                       static_cast<int>(rows), static_cast<int>(dv),
                                       eps, CX_KF32, device_.stream(),
                                       err.buf, CX_ERR_LEN);
  err.check(rc, "rms_norm_gated");
  yb.copy_device_to_host_async(out, xbytes, device_.stream());
  device_.synchronize();
}

void CorexBackend::silu_mul(const float* gate, const float* up, int64_t n, float* out) {
  if (n <= 0) return;
  CxErrBuf err;
  const size_t bytes = static_cast<size_t>(n) * sizeof(float);
  auto& gb = gbuf_.ensure(bytes);
  auto& ub = abuf_.ensure(bytes);
  auto& yb = ybuf_.ensure(bytes);
  gb.copy_host_to_device_async(gate, bytes, device_.stream());
  ub.copy_host_to_device_async(up, bytes, device_.stream());
  const int rc = coffin_silu_mul(gb.ptr(), ub.ptr(), yb.ptr(), 1, n, n, n, n, CX_KF32,
                                 device_.stream(), err.buf, CX_ERR_LEN);
  err.check(rc, "silu_mul");
  yb.copy_device_to_host_async(out, bytes, device_.stream());
  device_.synchronize();
}

// RoPE

void CorexBackend::rope_apply(const float* q, const float* k, const float* cos,
                              const float* sin, int64_t rows, int64_t nh, int64_t nkv,
                              int64_t hd, int64_t rotary_dim, float* q_out,
                              float* k_out) {
  if (rows <= 0 || nh <= 0 || nkv <= 0 || hd <= 0 || rotary_dim <= 0) return;
  CxErrBuf err;
  const size_t qb_n = static_cast<size_t>(rows) * nh * hd * sizeof(float);
  const size_t kb_n = static_cast<size_t>(rows) * nkv * hd * sizeof(float);
  const size_t cb_n = static_cast<size_t>(rows) * rotary_dim * sizeof(float);
  auto& qb = qbuf_.ensure(qb_n);
  auto& kb = kbuf_.ensure(kb_n);
  auto& cosb = cbuf_.ensure(cb_n);
  auto& sinb = dbuf_.ensure(cb_n);
  auto& qob = abuf_.ensure(qb_n);
  auto& kob = bbuf_.ensure(kb_n);
  qb.copy_host_to_device_async(q, qb_n, device_.stream());
  kb.copy_host_to_device_async(k, kb_n, device_.stream());
  cosb.copy_host_to_device_async(cos, cb_n, device_.stream());
  sinb.copy_host_to_device_async(sin, cb_n, device_.stream());
  const int rc = coffin_rope_apply(qb.ptr(), kb.ptr(), cosb.ptr(), sinb.ptr(),
                                   qob.ptr(), kob.ptr(), rows, nh, nkv, hd,
                                   rotary_dim, device_.stream(), err.buf, CX_ERR_LEN);
  err.check(rc, "rope_apply");
  qob.copy_device_to_host_async(q_out, qb_n, device_.stream());
  kob.copy_device_to_host_async(k_out, kb_n, device_.stream());
  device_.synchronize();
}

void CorexBackend::mrope_apply(const float* q, const float* k, const float* cos,
                               const float* sin, int64_t rows, int64_t nh, int64_t nkv,
                               int64_t hd, int64_t rotary_dim,
                               const std::vector<int64_t>& sections, float* q_out,
                               float* k_out) {
  if (rows <= 0 || nh <= 0 || nkv <= 0 || hd <= 0 || rotary_dim <= 0) return;
  if (sections.size() != 3) throw std::invalid_argument("mrope_apply: sections must be 3");
  CxErrBuf err;
  auto& sb = sections_buf_.ensure(3 * sizeof(int64_t));
  sb.copy_host_to_device_async(sections.data(), 3 * sizeof(int64_t), device_.stream());
  const size_t qb_n = static_cast<size_t>(rows) * nh * hd * sizeof(float);
  const size_t kb_n = static_cast<size_t>(rows) * nkv * hd * sizeof(float);
  const size_t cb_n = static_cast<size_t>(rows) * 3 * rotary_dim * sizeof(float);
  auto& qb = qbuf_.ensure(qb_n);
  auto& kb = kbuf_.ensure(kb_n);
  auto& cosb = cbuf_.ensure(cb_n);
  auto& sinb = dbuf_.ensure(cb_n);
  auto& qob = abuf_.ensure(qb_n);
  auto& kob = bbuf_.ensure(kb_n);
  qb.copy_host_to_device_async(q, qb_n, device_.stream());
  kb.copy_host_to_device_async(k, kb_n, device_.stream());
  cosb.copy_host_to_device_async(cos, cb_n, device_.stream());
  sinb.copy_host_to_device_async(sin, cb_n, device_.stream());
  const int rc = coffin_mrope_apply(qb.ptr(), kb.ptr(), cosb.ptr(), sinb.ptr(),
                                    sb.ptr(), qob.ptr(), kob.ptr(), rows, nh, nkv, hd,
                                    rotary_dim, device_.stream(), err.buf, CX_ERR_LEN);
  err.check(rc, "mrope_apply");
  qob.copy_device_to_host_async(q_out, qb_n, device_.stream());
  kob.copy_device_to_host_async(k_out, kb_n, device_.stream());
  device_.synchronize();
}

// KV cache quantisation

void CorexBackend::kv_quant(const float* x, int64_t rows, int64_t cols, int8_t* out_q,
                            float* out_s) {
  if (rows <= 0 || cols <= 0) return;
  CxErrBuf err;
  const size_t xb_n = static_cast<size_t>(rows) * cols * sizeof(float);
  const size_t qb_n = static_cast<size_t>(rows) * cols;
  const size_t sb_n = static_cast<size_t>(rows) * sizeof(float);
  auto& xb = xbuf_.ensure(xb_n);
  auto& qb = qbuf_.ensure(qb_n);
  auto& sb = sbuf_.ensure(sb_n);
  xb.copy_host_to_device_async(x, xb_n, device_.stream());
  const int rc = coffin_kv_quant(xb.ptr(), qb.ptr(), sb.ptr(), rows, cols, cols,
                                 CX_KF32, device_.stream(), err.buf, CX_ERR_LEN);
  err.check(rc, "kv_quant");
  qb.copy_device_to_host_async(out_q, qb_n, device_.stream());
  sb.copy_device_to_host_async(out_s, sb_n, device_.stream());
  device_.synchronize();
}

// paged attention

void CorexBackend::attn_paged(const float* q, const float* gate, const int8_t* kpool,
                              const int8_t* vpool, const float* kscale,
                              const float* vscale, const int64_t* slots, int64_t n,
                              int64_t nh, int64_t nkv, int64_t hd, float scale,
                              float* out) {
  if (nh <= 0 || nkv <= 0 || hd <= 0) return;
  if (n <= 0) {
    std::memset(out, 0, static_cast<size_t>(nh) * hd * sizeof(float));
    return;
  }
  const int64_t rep = nh / nkv;
  CxErrBuf err;
  int64_t max_slot = 0;
  for (int64_t j = 0; j < n; ++j) max_slot = std::max(max_slot, slots[j]);
  const int64_t nslots = max_slot + 1;

  const size_t q_n = static_cast<size_t>(nh) * hd * sizeof(float);
  const size_t kv_n = static_cast<size_t>(nslots) * nkv * hd;
  const size_t kvs_n = static_cast<size_t>(nslots) * nkv * sizeof(float);
  const size_t sl_n = static_cast<size_t>(n) * sizeof(int64_t);

  auto& qb = qbuf_.ensure(q_n);
  auto& gb = gbuf_.ensure(q_n);
  auto& kpb = kbuf_.ensure(kv_n);
  auto& vpb = vbuf_.ensure(kv_n);
  auto& ksb = cbuf_.ensure(kvs_n);
  auto& vsb = dbuf_.ensure(kvs_n);
  auto& slb = sbuf_.ensure(sl_n);
  auto& ob = ybuf_.ensure(q_n);

  qb.copy_host_to_device_async(q, q_n, device_.stream());
  gb.copy_host_to_device_async(gate, q_n, device_.stream());
  kpb.copy_host_to_device_async(kpool, kv_n, device_.stream());
  vpb.copy_host_to_device_async(vpool, kv_n, device_.stream());
  ksb.copy_host_to_device_async(kscale, kvs_n, device_.stream());
  vsb.copy_host_to_device_async(vscale, kvs_n, device_.stream());
  slb.copy_host_to_device_async(slots, sl_n, device_.stream());

  const int split = pick_attn_split(n, nh, device_.sm_count());
  if (split > 1) {
    auto& pa = part_acc_.ensure(static_cast<size_t>(nh) * split * hd * sizeof(float));
    auto& pm = part_ml_.ensure(static_cast<size_t>(nh) * split * 2 * sizeof(float));
    int rc = coffin_attn_slice_split(qb.ptr(), kpb.ptr(), vpb.ptr(), ksb.ptr(),
                                     vsb.ptr(), slb.ptr(), pa.ptr(), pm.ptr(),
                                     static_cast<int>(n), static_cast<int>(nh),
                                     static_cast<int>(nkv), static_cast<int>(hd),
                                     static_cast<int>(rep), split, scale,
                                     device_.stream(), err.buf, CX_ERR_LEN);
    err.check(rc, "attn_slice_split");
    rc = coffin_attn_combine(pa.ptr(), pm.ptr(), gb.ptr(), ob.ptr(),
                             static_cast<int>(nh), static_cast<int>(hd), split,
                             device_.stream(), err.buf, CX_ERR_LEN);
    err.check(rc, "attn_combine");
  } else {
    const int rc = coffin_attn_slice(qb.ptr(), gb.ptr(), kpb.ptr(), vpb.ptr(),
                                     ksb.ptr(), vsb.ptr(), ob.ptr(), slb.ptr(),
                                     static_cast<int>(n), static_cast<int>(nh),
                                     static_cast<int>(nkv), static_cast<int>(hd),
                                     static_cast<int>(rep), scale, device_.stream(),
                                     err.buf, CX_ERR_LEN);
    err.check(rc, "attn_paged");
  }
  ob.copy_device_to_host_async(out, q_n, device_.stream());
  device_.synchronize();
}

void CorexBackend::attn_prefill(const float* q, const float* gate, const int8_t* kpool,
                                const int8_t* vpool, const float* kscale,
                                const float* vscale, const int64_t* slots,
                                int64_t q_rows, int64_t nh, int64_t nkv, int64_t hd,
                                float scale, float* out) {
  if (q_rows <= 0 || nh <= 0 || nkv <= 0 || hd <= 0) return;
  const int64_t rep = nh / nkv;
  CxErrBuf err;
  int64_t max_slot = 0;
  for (int64_t j = 0; j < q_rows; ++j) max_slot = std::max(max_slot, slots[j]);
  const int64_t nslots = max_slot + 1;

  const size_t q_n = static_cast<size_t>(q_rows) * nh * hd * sizeof(float);
  const size_t kv_n = static_cast<size_t>(nslots) * nkv * hd;
  const size_t kvs_n = static_cast<size_t>(nslots) * nkv * sizeof(float);
  const size_t sl_n = static_cast<size_t>(q_rows) * sizeof(int64_t);

  auto& qb = qbuf_.ensure(q_n);
  auto& gb = gbuf_.ensure(q_n);
  auto& kpb = kbuf_.ensure(kv_n);
  auto& vpb = vbuf_.ensure(kv_n);
  auto& ksb = cbuf_.ensure(kvs_n);
  auto& vsb = dbuf_.ensure(kvs_n);
  auto& slb = sbuf_.ensure(sl_n);
  auto& ob = ybuf_.ensure(q_n);

  qb.copy_host_to_device_async(q, q_n, device_.stream());
  gb.copy_host_to_device_async(gate, q_n, device_.stream());
  kpb.copy_host_to_device_async(kpool, kv_n, device_.stream());
  vpb.copy_host_to_device_async(vpool, kv_n, device_.stream());
  ksb.copy_host_to_device_async(kscale, kvs_n, device_.stream());
  vsb.copy_host_to_device_async(vscale, kvs_n, device_.stream());
  slb.copy_host_to_device_async(slots, sl_n, device_.stream());

  const int rc = coffin_attn_prefill(qb.ptr(), gb.ptr(), kpb.ptr(), vpb.ptr(),
                                     ksb.ptr(), vsb.ptr(), ob.ptr(), slb.ptr(),
                                     static_cast<int>(q_rows), static_cast<int>(nh),
                                     static_cast<int>(nkv), static_cast<int>(hd),
                                     static_cast<int>(rep), 0, scale, device_.stream(),
                                     err.buf, CX_ERR_LEN);
  err.check(rc, "attn_prefill");
  ob.copy_device_to_host_async(out, q_n, device_.stream());
  device_.synchronize();
}

// depthwise causal conv1d + SiLU

void CorexBackend::conv1d_silu(const float* conv_w, const float* x, float* conv_state,
                               int64_t C, int64_t K, float* out) {
  if (C <= 0) return;
  (void)K;
  CxErrBuf err;
  const auto& wb = cache_f32(conv_w, C * 4);
  const size_t x_n = static_cast<size_t>(C) * sizeof(float);
  const size_t s_n = static_cast<size_t>(C) * 3 * sizeof(float);
  auto& xb = xbuf_.ensure(x_n);
  auto& sb = sbuf_.ensure(s_n);
  auto& ob = ybuf_.ensure(x_n);
  xb.copy_host_to_device_async(x, x_n, device_.stream());
  sb.copy_host_to_device_async(conv_state, s_n, device_.stream());
  const int rc = coffin_conv1d_silu(wb.ptr(), xb.ptr(), sb.ptr(), ob.ptr(),
                                    static_cast<int>(C), device_.stream(),
                                    err.buf, CX_ERR_LEN);
  err.check(rc, "conv1d_silu");
  ob.copy_device_to_host_async(out, x_n, device_.stream());
  sb.copy_device_to_host_async(conv_state, s_n, device_.stream());
  device_.synchronize();
}

void CorexBackend::conv1d_silu_seq(const float* conv_w, const float* x, int64_t T,
                                   int64_t C, int64_t K, float* conv_state,
                                   float* out) {
  if (T <= 0 || C <= 0) return;
  (void)K;
  CxErrBuf err;
  const auto& wb = cache_f32(conv_w, C * 4);
  const size_t x_n = static_cast<size_t>(T) * C * sizeof(float);
  const size_t s_n = static_cast<size_t>(C) * 3 * sizeof(float);
  auto& xb = xbuf_.ensure(x_n);
  auto& sb = sbuf_.ensure(s_n);
  auto& ob = ybuf_.ensure(x_n);
  xb.copy_host_to_device_async(x, x_n, device_.stream());
  sb.copy_host_to_device_async(conv_state, s_n, device_.stream());
  const int rc = coffin_conv1d_silu_seq(wb.ptr(), xb.ptr(), sb.ptr(), ob.ptr(),
                                        static_cast<int>(T), static_cast<int>(C), C,
                                        device_.stream(), err.buf, CX_ERR_LEN);
  err.check(rc, "conv1d_silu_seq");
  ob.copy_device_to_host_async(out, x_n, device_.stream());
  sb.copy_device_to_host_async(conv_state, s_n, device_.stream());
  device_.synchronize();
}

// gated delta rule

void CorexBackend::delta_prologue(const float* q, const float* k, const float* v,
                                  const float* b, const float* a,
                                  const float* neg_expA, const float* dt_bias,
                                  float* q_out, float* k_out, float* v_out,
                                  float* beta, float* g, int64_t num_v, int64_t dk,
                                  int64_t dv, int64_t rep, float qscale) {
  if (num_v <= 0 || dk <= 0 || dv <= 0 || rep <= 0) return;
  const int64_t num_k = num_v / rep;
  CxErrBuf err;
  const size_t qk_in_n = static_cast<size_t>(num_k) * dk * sizeof(float);
  const size_t qk_out_n = static_cast<size_t>(num_v) * dk * sizeof(float);
  const size_t v_n = static_cast<size_t>(num_v) * dv * sizeof(float);
  const size_t nv_n = static_cast<size_t>(num_v) * sizeof(float);

  auto& qb = qbuf_.ensure(qk_in_n);
  auto& kb = kbuf_.ensure(qk_in_n);
  auto& vb = vbuf_.ensure(v_n);
  auto& bb = bbuf_.ensure(nv_n);
  auto& ab = abuf_.ensure(nv_n);
  const auto& negb = cache_f32(neg_expA, num_v);
  const auto& dtb = cache_f32(dt_bias, num_v);
  auto& qob = cbuf_.ensure(qk_out_n);
  auto& kob = dbuf_.ensure(qk_out_n);
  auto& vob = ebuf_.ensure(v_n);
  auto& betab = sbuf_.ensure(nv_n);
  auto& gb = gbuf_.ensure(nv_n);

  qb.copy_host_to_device_async(q, qk_in_n, device_.stream());
  kb.copy_host_to_device_async(k, qk_in_n, device_.stream());
  vb.copy_host_to_device_async(v, v_n, device_.stream());
  bb.copy_host_to_device_async(b, nv_n, device_.stream());
  ab.copy_host_to_device_async(a, nv_n, device_.stream());

  const int rc = coffin_delta_prologue(qb.ptr(), kb.ptr(), vb.ptr(), bb.ptr(), ab.ptr(),
                                       negb.ptr(), dtb.ptr(), qob.ptr(), kob.ptr(),
                                       vob.ptr(), betab.ptr(), gb.ptr(),
                                       static_cast<double>(qscale),
                                       static_cast<int>(rep), static_cast<int>(num_v),
                                       static_cast<int>(dk), static_cast<int>(dv),
                                       device_.stream(), err.buf, CX_ERR_LEN);
  err.check(rc, "delta_prologue");
  qob.copy_device_to_host_async(q_out, qk_out_n, device_.stream());
  kob.copy_device_to_host_async(k_out, qk_out_n, device_.stream());
  vob.copy_device_to_host_async(v_out, v_n, device_.stream());
  betab.copy_device_to_host_async(beta, nv_n, device_.stream());
  gb.copy_device_to_host_async(g, nv_n, device_.stream());
  device_.synchronize();
}

void CorexBackend::delta_step(const float* q, const float* k, const float* v,
                              const float* beta, const float* g, float* state,
                              int64_t num_v, int64_t dk, int64_t dv, float* out) {
  if (num_v <= 0 || dk <= 0 || dv <= 0) return;
  CxErrBuf err;
  const size_t qk_n = static_cast<size_t>(num_v) * dk * sizeof(float);
  const size_t v_n = static_cast<size_t>(num_v) * dv * sizeof(float);
  const size_t nv_n = static_cast<size_t>(num_v) * sizeof(float);
  const size_t st_n = static_cast<size_t>(num_v) * dk * dv * sizeof(float);

  auto& qb = qbuf_.ensure(qk_n);
  auto& kb = kbuf_.ensure(qk_n);
  auto& vb = vbuf_.ensure(v_n);
  auto& betab = bbuf_.ensure(nv_n);
  auto& gb = gbuf_.ensure(nv_n);
  auto& stb = sbuf_.ensure(st_n);
  auto& ob = ybuf_.ensure(v_n);

  qb.copy_host_to_device_async(q, qk_n, device_.stream());
  kb.copy_host_to_device_async(k, qk_n, device_.stream());
  vb.copy_host_to_device_async(v, v_n, device_.stream());
  betab.copy_host_to_device_async(beta, nv_n, device_.stream());
  gb.copy_host_to_device_async(g, nv_n, device_.stream());
  stb.copy_host_to_device_async(state, st_n, device_.stream());

  const int rc = coffin_delta(qb.ptr(), kb.ptr(), vb.ptr(), betab.ptr(), gb.ptr(),
                              stb.ptr(), ob.ptr(), nullptr, 0, 0, 1,
                              static_cast<int>(num_v), static_cast<int>(dk),
                              static_cast<int>(dv), device_.stream(),
                              err.buf, CX_ERR_LEN);
  err.check(rc, "delta_step");
  stb.copy_device_to_host_async(state, st_n, device_.stream());
  ob.copy_device_to_host_async(out, v_n, device_.stream());
  device_.synchronize();
}

void CorexBackend::delta_step_record(const float* q, const float* k, const float* v,
                                     const float* beta, const float* g, float* state,
                                     int64_t num_v, int64_t dk, int64_t dv, float* out,
                                     float* record, int64_t slot) {
  if (num_v <= 0 || dk <= 0 || dv <= 0) return;
  const int64_t rec_stride = dk + dv + 1;
  CxErrBuf err;
  const size_t qk_n = static_cast<size_t>(num_v) * dk * sizeof(float);
  const size_t v_n = static_cast<size_t>(num_v) * dv * sizeof(float);
  const size_t nv_n = static_cast<size_t>(num_v) * sizeof(float);
  const size_t st_n = static_cast<size_t>(num_v) * dk * dv * sizeof(float);
  const size_t row_bytes = static_cast<size_t>(num_v) * rec_stride * sizeof(float);

  auto& qb = qbuf_.ensure(qk_n);
  auto& kb = kbuf_.ensure(qk_n);
  auto& vb = vbuf_.ensure(v_n);
  auto& betab = bbuf_.ensure(nv_n);
  auto& gb = gbuf_.ensure(nv_n);
  auto& stb = sbuf_.ensure(st_n);
  auto& ob = ybuf_.ensure(v_n);
  auto& recb = tbuf_.ensure(row_bytes);

  qb.copy_host_to_device_async(q, qk_n, device_.stream());
  kb.copy_host_to_device_async(k, qk_n, device_.stream());
  vb.copy_host_to_device_async(v, v_n, device_.stream());
  betab.copy_host_to_device_async(beta, nv_n, device_.stream());
  gb.copy_host_to_device_async(g, nv_n, device_.stream());
  stb.copy_host_to_device_async(state, st_n, device_.stream());
  recb.copy_host_to_device_async(record + static_cast<size_t>(slot) * num_v * rec_stride,
                                 row_bytes, device_.stream());

  const int rc = coffin_delta(qb.ptr(), kb.ptr(), vb.ptr(), betab.ptr(), gb.ptr(),
                              stb.ptr(), ob.ptr(), recb.ptr(), 0, 1, 1,
                              static_cast<int>(num_v), static_cast<int>(dk),
                              static_cast<int>(dv), device_.stream(),
                              err.buf, CX_ERR_LEN);
  err.check(rc, "delta_step_record");
  stb.copy_device_to_host_async(state, st_n, device_.stream());
  ob.copy_device_to_host_async(out, v_n, device_.stream());
  recb.copy_device_to_host_async(record + static_cast<size_t>(slot) * num_v * rec_stride,
                                 row_bytes, device_.stream());
  device_.synchronize();
}

void CorexBackend::delta_commit(const float* base, const float* record, int64_t steps,
                                int64_t num_v, int64_t dk, int64_t dv, float* state) {
  if (steps <= 0 || num_v <= 0 || dk <= 0 || dv <= 0) return;
  const int64_t rec_stride = dk + dv + 1;
  CxErrBuf err;
  const size_t st_n = static_cast<size_t>(num_v) * dk * dv * sizeof(float);
  const size_t rec_n = static_cast<size_t>(steps) * num_v * rec_stride * sizeof(float);
  auto& baseb = abuf_.ensure(st_n);
  auto& recb = tbuf_.ensure(rec_n);
  auto& stb = sbuf_.ensure(st_n);
  baseb.copy_host_to_device_async(base, st_n, device_.stream());
  recb.copy_host_to_device_async(record, rec_n, device_.stream());
  const int rc = coffin_delta_commit(baseb.ptr(), recb.ptr(), stb.ptr(),
                                     static_cast<int>(num_v), static_cast<int>(dk),
                                     static_cast<int>(dv), static_cast<int>(steps),
                                     device_.stream(), err.buf, CX_ERR_LEN);
  err.check(rc, "delta_commit");
  stb.copy_device_to_host_async(state, st_n, device_.stream());
  device_.synchronize();
}

// CorexQwen35Runner: full VRAM-resident single-stream execution

class CorexQwen35Runner : public Qwen35DeviceRunner {
 public:
  CorexQwen35Runner(CorexBackend& backend, const Qwen35DeviceSpec& spec)
      : be_(backend), spec_(spec) {
    init_weights_and_state();
  }

  VerifyResult run(const ForwardRequest& req, int keep, bool want_hidden) override;
  void reset_all() override;
  void reset_row(int row) override;
  void sync_state_to_host(int row, int state_idx, float* conv_dst,
                          float* rec_dst) override;
  void upload_state_from_host(int row, int state_idx, const float* conv_src,
                              const float* rec_src) override;
  void mark_kv_dirty() override;

  bool has_device_mtp() const override { return has_mtp_dev_; }
  void set_mtp_prefill_ok(bool ok) override { mtp_prefill_ok_ = ok; }
  std::vector<int> mtp_draft_chain_dev(const float* h_prev, int tok, int pos,
                                       int K) override;
  std::pair<std::vector<float>, std::vector<float>> mtp_step_dev(
      const float* h_prev, int tok, int pos) override;
  void commit_spec_gdn(int keep_tokens) override;

 private:
  struct W4Dev {
    corex::CxDeviceBuffer w;
    corex::CxDeviceBuffer gs;
  };

  struct MoeDev {
    bool enabled = false;
    int E = 0, top_k = 0, I = 0, S = 0;
    const corex::CxDeviceBuffer* router_f32 = nullptr;
    const corex::CxDeviceBuffer* sh_gate_f32 = nullptr;
    corex::CxDeviceBuffer router_i8, router_is;
    corex::CxDeviceBuffer gu_w4, gu_gs, dn_w4, dn_gs;
    W4Dev sh_gu_w4, sh_dn_w4;
    const CachedWeight* sh_gu_i8 = nullptr;
    const CachedWeight* sh_dn_i8 = nullptr;
  };

  struct DevLayer {
    bool is_linear = false;
    bool is_moe = false;
    MoeDev moe;
    const corex::CxDeviceBuffer* in_ln = nullptr;
    const corex::CxDeviceBuffer* post_ln = nullptr;
    const CachedWeight* gate_up = nullptr;
    corex::CxDeviceBuffer gu_intlv_w;  // 交错 [g0,u0,g1,u1,...] 副本（仅 decode 融合使用）
    corex::CxDeviceBuffer gu_intlv_s;
    const CachedWeight* down = nullptr;
    // linear_attention
    const CachedWeight* qkvzb_a = nullptr;
    const CachedWeight* lin_out_proj = nullptr;
    const corex::CxDeviceBuffer* lin_norm = nullptr;
    const corex::CxDeviceBuffer* conv_w = nullptr;
    const corex::CxDeviceBuffer* neg_expA = nullptr;
    const corex::CxDeviceBuffer* dt_bias = nullptr;
    // full_attention
    const CachedWeight* qkv = nullptr;
    const CachedWeight* o_proj = nullptr;
    const corex::CxDeviceBuffer* q_norm = nullptr;
    const corex::CxDeviceBuffer* k_norm = nullptr;
  };

  struct DevKVPool {
    corex::CxDeviceBuffer k;
    corex::CxDeviceBuffer v;
    corex::CxDeviceBuffer ks;
    corex::CxDeviceBuffer vs;
  };

  void init_weights_and_state();
  void init_moe_dev(MoeDev& dst, const Qwen35MoeHostWeights& src, int H);
  void run_moe_block(const MoeDev& m, int T, const float* mid_f32, void* out_f32,
                     CxErrBuf& err);
  void lin_smallm(const CachedWeight& cw, const float* x_f32, int m, void* y_f32,
                  CxErrBuf& err);
  void mtp_prefill_append(int T, int start_pos, const float* xd,
                          const int32_t* tok_d, CxErrBuf& err);
  void mtp_step_gpu(const float* h_in, const void* tok_i32, int mtp_pos,
                    float* h_out, int32_t* next_tok_out, CxErrBuf& err);
  void ensure_kv_prefix_resident(int row, const int32_t* slot_row, int count);

  CorexBackend& be_;
  Qwen35DeviceSpec spec_;
  bool lm_head_i8_ = true;
  bool embed_tied_ = false;
  bool w4_direct_on_ = false;
  int moe_cb_min_ = 32;
  bool moe_gu_tpr32_ = true;
  corex::CxDeviceBuffer moe_router_bar_;
  uint32_t moe_router_bar_target_ = 0;

  const CachedWeight* embed_w_ = nullptr;
  const CachedWeight* lm_head_w_ = nullptr;
  const corex::CxDeviceBuffer* final_norm_ = nullptr;
  corex::CxDeviceBuffer cos_dev_;
  corex::CxDeviceBuffer sin_dev_;

  std::vector<DevLayer> layers_;
  std::vector<DevKVPool> kv_pools_;
  std::vector<uint8_t> slot_resident_;  // length = kv->num_slots()

  // Device-resident linear states: [rows * n_linear]
  std::vector<corex::CxDeviceBuffer> conv_states_;
  std::vector<corex::CxDeviceBuffer> rec_states_;
  // 零竞态 conv_delta_prologue_decode 输出双缓冲（每层交换，仅占一份 96 KB）。
  corex::CxDeviceBuffer conv_next_;

  // Grow-only activation workspace on GPU.
  GrowBuf tok_dev_, slots_dev_;
  GrowBuf x_, norm_x_, h_, mlp_in_, mlp_out_;
  GrowBuf fused_, qkv_s_, z_s_, b_s_, a_s_, conv_out_;
  GrowBuf q_pro_, k_pro_, v_pro_, beta_d_, g_d_, delta_out_, gated_;
  GrowBuf q_raw_, gate_, qn_, kn_, q_out_, k_out_;
  GrowBuf k_i8_, v_i8_, k_s_, v_s_, attn_out_;
  GrowBuf gu_buf_, logits_dev_;
  GrowBuf part_acc_, part_ml_;

  // Pinned staging for small per-step H2D (token ids / slots) and logits D2H.
  corex::CxPinnedBuffer tok_pin_, slots_pin_, logits_pin_;
  corex::CxDeviceBuffer cta_ctr_;  // 4-byte atomic counter for zero-spin last-CTA decode fusions
  GrowBuf bf16_act_;   // bf16 normalized activation scratch for bf16x GEMVs (621 GB/s!)
  GrowBuf bf16_next_;  // separate output buffer for fused GEMV+add_rms_norm_to_bf16 (zero aliasing)
  // Prefill FP16 libcublas attention & fused gate_up->down scratch buffers.
  GrowBuf attn_qh_, attn_kh_, attn_vh_, attn_sc_, attn_oh_;
  GrowBuf attn_kall_, attn_vall_;  // chunked prefill (start_pos > 0) full [0..ctx_len] K/V
  GrowBuf pf_down_q_, pf_down_s_;
  // Prefill fused norm+quant & C=64 Block-Schur WY GDN scratch buffers.
  GrowBuf pf_act_q_, pf_act_s_;
  GrowBuf wy_qh_, wy_kh_, wy_vb_, wy_qgh_, wy_kk_a_, wy_qk_, wy_aw_, wy_t32_;
  GrowBuf wy_wh_, wy_uh_, wy_us_, wy_sh_, wy_sall_, wy_oh_;
  GrowBuf wy_g_, wy_gl_, wy_egl_, wy_beta_, wy_beg_;
  std::vector<int32_t> tok_host_;
  std::vector<int64_t> slots_host_;

  // MoE workspaces (q35pack)
  GrowBuf moe_rl_, moe_sel_, moe_wgt_, moe_mid_f16_, moe_inter_f16_;
  GrowBuf moe_sgu_f32_, moe_sinter_f16_, moe_sout_f32_, moe_si_f32_;
  GrowBuf moe_cnt_, moe_off_, moe_cur_, moe_pos_, moe_ws_, moe_xs_f16_;
  GrowBuf moe_is_f16_, moe_os_f32_, moe_dq_w_f16_, moe_dq_y_f32_, moe_dq_ids_, moe_inter_all_;
  GrowBuf sm_x_f16_;

  // Speculative GDN state records (per linear state index)
  std::vector<corex::CxDeviceBuffer> spec_base_rec_, spec_gdn_rec_, spec_conv_ckpt_;
  int last_verify_T_ = 0;
  int last_verify_row_ = 0;

  // Device-resident MTP head state & buffers
  bool has_mtp_dev_ = false;
  bool mtp_prefill_ok_ = true;
  int mtp_prefill_next_pos_ = 0;
  int mtp_pending_tail_pos_ = -1;
  const CachedWeight *mtp_fc_w_ = nullptr, *mtp_qkv_w_ = nullptr, *mtp_o_w_ = nullptr;
  const corex::CxDeviceBuffer *mtp_pre_emb_ = nullptr, *mtp_pre_hid_ = nullptr;
  const corex::CxDeviceBuffer *mtp_in_ln_ = nullptr, *mtp_post_ln_ = nullptr;
  const corex::CxDeviceBuffer *mtp_q_norm_ = nullptr, *mtp_k_norm_ = nullptr, *mtp_norm_ = nullptr;
  MoeDev mtp_moe_;
  corex::CxDeviceBuffer mtp_kc_, mtp_vc_, mtp_kcs_, mtp_vcs_;
  corex::CxDeviceBuffer mtp_slots_d_, mtp_h_tail_, mtp_draft_ids_d_, mtp_tok0_d_;
  corex::CxDeviceBuffer mtp_hbuf0_, mtp_hbuf1_;
  corex::CxPinnedBuffer mtp_h_pin_, mtp_tok_pin_, mtp_draft_pin_;
  GrowBuf mtp_e_, mtp_cat_, mtp_hb_, mtp_na_, mtp_nb_, mtp_x_, mtp_ln_, mtp_ln_f16_;
  GrowBuf mtp_fused_, mtp_qn_in_, mtp_kn_in_, mtp_qo_, mtp_gt_, mtp_ko_;
  GrowBuf mtp_ao_, mtp_op_, mtp_moe_out_, mtp_logits_;
  GrowBuf mtp_ki8_, mtp_vi8_, mtp_ks_, mtp_vs_, mtp_vr_buf_;
  GrowBuf mtp_sout_f32_, mtp_si_f32_, mtp_inter_f16_;
  GrowBuf mtp_cnt_, mtp_off_, mtp_cur_, mtp_pos_, mtp_ws_, mtp_xs_f16_;
  GrowBuf mtp_is_f16_, mtp_os_f32_;
};

void CorexQwen35Runner::init_weights_and_state() {
  w4_direct_on_ = spec_.moe_pack_mode && env_flag_default("COFFIN_CX_Q35_W4_DENSE", true);
  if (const char* v = std::getenv("COFFIN_CX_Q35_MOE_CB_MIN")) moe_cb_min_ = std::max(1, std::atoi(v));
  moe_gu_tpr32_ = env_flag_default("COFFIN_CX_Q35_MOE_GU_TPR32", true);
  // Quantize dense F32 lm_head to int8-nk by default on BI-V100 (saves 1.9 GB VRAM
  // and ~3.8 ms/token on Qwen3.5-4B). Override with COFFIN_COREX_LMHEAD_I8=0.
  lm_head_i8_ = env_flag_default("COFFIN_COREX_LMHEAD_I8", true);
  embed_tied_ = (!spec_.embed->quantized && !spec_.lm_head->quantized &&
                 spec_.embed->dense.f32() == spec_.lm_head->dense.f32());

  const bool quant_lm = lm_head_i8_ && !spec_.lm_head->quantized;
  lm_head_w_ = &be_.cache_weight(*spec_.lm_head, quant_lm);
  if (embed_tied_ && quant_lm) {
    // Share the quantized lm_head buffer for token embedding lookup too (saves 2.54 GB!).
    embed_w_ = lm_head_w_;
  } else {
    embed_w_ = &be_.cache_weight(*spec_.embed, false);
  }
  final_norm_ = &be_.cache_f32(spec_.final_norm, spec_.hidden);

  const size_t rope_bytes =
      static_cast<size_t>(spec_.max_seq) * spec_.rotary_dim * sizeof(float);
  cos_dev_ = corex::CxDeviceBuffer(rope_bytes);
  sin_dev_ = corex::CxDeviceBuffer(rope_bytes);
  cos_dev_.copy_host_to_device(spec_.cos_table, rope_bytes);
  sin_dev_.copy_host_to_device(spec_.sin_table, rope_bytes);

  layers_.resize(spec_.layers.size());
  for (size_t i = 0; i < spec_.layers.size(); ++i) {
    const Qwen35DeviceLayer& sl = spec_.layers[i];
    DevLayer& dl = layers_[i];
    dl.is_linear = sl.is_linear;
    dl.is_moe = sl.moe.enabled;
    dl.in_ln = &be_.cache_f32(sl.in_ln, spec_.hidden);
    dl.post_ln = &be_.cache_f32(sl.post_ln, spec_.hidden);
    dl.gate_up = &be_.cache_weight(*sl.gate_up);
    if (dl.gate_up->quantized && (dl.gate_up->n % 2) == 0 &&
        env_flag_default("COFFIN_CX_INTLV_GU", false)) {
      const int64_t I = dl.gate_up->n / 2;
      const int64_t K = dl.gate_up->k;
      dl.gu_intlv_w = corex::CxDeviceBuffer(static_cast<size_t>(2 * I) * K);
      dl.gu_intlv_s = corex::CxDeviceBuffer(static_cast<size_t>(2 * I) * sizeof(float));
      CxErrBuf ierr;
      ierr.check(coffin_interleave_gu_i8(dl.gate_up->w.ptr(), dl.gate_up->s.ptr(),
                                         dl.gu_intlv_w.ptr(), dl.gu_intlv_s.ptr(),
                                         I, K, be_.device().stream(), ierr.buf, CX_ERR_LEN),
                 "interleave_gu_i8");
    }
    dl.down = &be_.cache_weight(*sl.down);
    if (sl.is_linear) {
      dl.qkvzb_a = &be_.cache_weight(*sl.qkvzb_a);
      dl.lin_out_proj = &be_.cache_weight(*sl.lin_out_proj);
      dl.lin_norm = &be_.cache_f32(sl.lin_norm, sl.dv);
      dl.conv_w = &be_.cache_f32(sl.conv_w, static_cast<int64_t>(sl.conv_dim) * sl.kernel);
      dl.neg_expA = &be_.cache_f32(sl.neg_expA, sl.num_v);
      dl.dt_bias = &be_.cache_f32(sl.dt_bias, sl.num_v);
    } else {
      dl.qkv = &be_.cache_weight(*sl.qkv);
      dl.o_proj = &be_.cache_weight(*sl.o_proj);
      dl.q_norm = &be_.cache_f32(sl.q_norm, spec_.hd);
      dl.k_norm = &be_.cache_f32(sl.k_norm, spec_.hd);
    }
    if (sl.moe.enabled) init_moe_dev(dl.moe, sl.moe, spec_.hidden);
    if (w4_direct_on_) {
      auto put_w4 = [](const CachedWeight* cw, const Qwen35W4HostPair& hp) {
        if (!cw || !hp.w || !hp.gs || (cw->k % 128) != 0) return;
        cw->w4 = corex::CxDeviceBuffer(static_cast<size_t>(cw->n) * (cw->k / 8) * 4);
        cw->w4_gs = corex::CxDeviceBuffer(static_cast<size_t>(cw->n) * (cw->k / 128) * 2);
        cw->w4.copy_host_to_device(hp.w, cw->w4.bytes());
        cw->w4_gs.copy_host_to_device(hp.gs, cw->w4_gs.bytes());
      };
      if (sl.is_linear) {
        put_w4(dl.qkvzb_a, sl.qkvzb_a_w4);
        put_w4(dl.lin_out_proj, sl.lin_out_w4);
      } else {
        put_w4(dl.qkv, sl.qkv_w4);
        put_w4(dl.o_proj, sl.o_proj_w4);
      }
    }
  }

  // Allocate device-resident KV pools matching PagedKVCache layout.
  const int nslots = spec_.kv->num_slots();
  const size_t kv_bytes = static_cast<size_t>(nslots) * spec_.nkv * spec_.hd;
  const size_t kvs_bytes = static_cast<size_t>(nslots) * spec_.nkv * sizeof(float);
  kv_pools_.resize(static_cast<size_t>(spec_.n_full));
  for (int p = 0; p < spec_.n_full; ++p) {
    kv_pools_[p].k = corex::CxDeviceBuffer(kv_bytes);
    kv_pools_[p].v = corex::CxDeviceBuffer(kv_bytes);
    kv_pools_[p].ks = corex::CxDeviceBuffer(kvs_bytes);
    kv_pools_[p].vs = corex::CxDeviceBuffer(kvs_bytes);
  }
  slot_resident_.assign(static_cast<size_t>(nslots), 0);

  // Allocate device-resident linear-attention states.
  conv_states_.resize(static_cast<size_t>(spec_.rows) * spec_.n_linear);
  rec_states_.resize(static_cast<size_t>(spec_.rows) * spec_.n_linear);
  size_t max_cbytes = 0;
  for (const auto& sl : spec_.layers) {
    if (!sl.is_linear) continue;
    const size_t cbytes =
        static_cast<size_t>(sl.conv_dim) * (sl.kernel - 1) * sizeof(float);
    max_cbytes = std::max(max_cbytes, cbytes);
    const size_t rbytes =
        static_cast<size_t>(sl.num_v) * sl.dk * sl.dv * sizeof(float);
    for (int r = 0; r < spec_.rows; ++r) {
      const size_t idx = static_cast<size_t>(r) * spec_.n_linear + sl.state_idx;
      conv_states_[idx] = corex::CxDeviceBuffer(cbytes);
      rec_states_[idx] = corex::CxDeviceBuffer(rbytes);
      conv_states_[idx].zero_async(cbytes, be_.device().stream());
      rec_states_[idx].zero_async(rbytes, be_.device().stream());
    }
  }
  if (max_cbytes > 0) conv_next_ = corex::CxDeviceBuffer(max_cbytes);
  cta_ctr_ = corex::CxDeviceBuffer(sizeof(unsigned int));
  cta_ctr_.zero_async(sizeof(unsigned int), be_.device().stream());
  // Pre-build transposed [K, N] int8 caches for transformer weights on BI-V100 NT/NN prefill
  // (skips lm_head/embed so only ~3.57 GB VRAM on Qwen3.5-4B).
  if (get_w8_mode() != W8Mode::TN && be_.cublas().available()) {
    for (const auto& dl : layers_) {
      if (dl.gate_up) be_.ensure_w_kn(*dl.gate_up);
      if (dl.down) be_.ensure_w_kn(*dl.down);
      if (dl.is_linear) {
        if (dl.qkvzb_a) be_.ensure_w_kn(*dl.qkvzb_a);
        if (dl.lin_out_proj) be_.ensure_w_kn(*dl.lin_out_proj);
      } else {
        if (dl.qkv) be_.ensure_w_kn(*dl.qkv);
        if (dl.o_proj) be_.ensure_w_kn(*dl.o_proj);
      }
    }
  }
  // Pinned staging buffers for token IDs, slots & decode logits (avoids per-token page pinning).
  tok_pin_ = corex::CxPinnedBuffer(static_cast<size_t>(spec_.max_seq) * sizeof(int32_t));
  slots_pin_ = corex::CxPinnedBuffer(static_cast<size_t>(spec_.max_seq) * sizeof(int64_t));
  logits_pin_ = corex::CxPinnedBuffer(static_cast<size_t>(spec_.vocab) * sizeof(float));
  // Pre-pack ATG 4-bit dyadic group-128 decode weights when COFFIN_CX_W4_DECODE=1.
  // Selective-precision knobs (Z + G decomposition) let sensitive tensors stay INT8.
  if (env_flag_default("COFFIN_CX_W4_DECODE", false)) {
    const bool keep_lmhead = env_flag_default("COFFIN_CX_W4_KEEP_LMHEAD", false);
    const bool keep_down = env_flag_default("COFFIN_CX_W4_KEEP_DOWN", false);
    const bool keep_out = env_flag_default("COFFIN_CX_W4_KEEP_OUT", false);
    if (!keep_lmhead && lm_head_w_ != nullptr) be_.ensure_w4(*lm_head_w_);
    for (const auto& dl : layers_) {
      if (dl.gate_up) be_.ensure_w4(*dl.gate_up);
      if (!keep_down && dl.down) be_.ensure_w4(*dl.down);
      if (dl.is_linear) {
        if (dl.qkvzb_a) be_.ensure_w4(*dl.qkvzb_a);
        if (!keep_out && dl.lin_out_proj) be_.ensure_w4(*dl.lin_out_proj);
      } else {
        if (dl.qkv) be_.ensure_w4(*dl.qkv);
        if (!keep_out && dl.o_proj) be_.ensure_w4(*dl.o_proj);
      }
    }
  }
  if (w4_direct_on_ && spec_.lm_head_w4.w && spec_.lm_head_w4.gs && lm_head_w_ != nullptr &&
      (lm_head_w_->k % 128) == 0) {
    lm_head_w_->w4 = corex::CxDeviceBuffer(
        static_cast<size_t>(lm_head_w_->n) * (lm_head_w_->k / 8) * 4);
    lm_head_w_->w4_gs = corex::CxDeviceBuffer(
        static_cast<size_t>(lm_head_w_->n) * (lm_head_w_->k / 128) * 2);
    lm_head_w_->w4.copy_host_to_device(spec_.lm_head_w4.w, lm_head_w_->w4.bytes());
    lm_head_w_->w4_gs.copy_host_to_device(spec_.lm_head_w4.gs, lm_head_w_->w4_gs.bytes());
  }

  if (spec_.moe_pack_mode) {
    spec_base_rec_.resize(spec_.n_linear);
    spec_gdn_rec_.resize(spec_.n_linear);
    spec_conv_ckpt_.resize(spec_.n_linear);
    for (const auto& sl : spec_.layers) {
      if (!sl.is_linear || sl.state_idx < 0) continue;
      const size_t rb = static_cast<size_t>(sl.num_v) * sl.dk * sl.dv * sizeof(float);
      const size_t rec_one = static_cast<size_t>(sl.num_v) * (sl.dk + sl.dv + 1) * sizeof(float);
      spec_base_rec_[sl.state_idx] = corex::CxDeviceBuffer(rb);
      spec_gdn_rec_[sl.state_idx] = corex::CxDeviceBuffer(32 * rec_one);
      spec_conv_ckpt_[sl.state_idx] = corex::CxDeviceBuffer(
          32 * static_cast<size_t>(sl.conv_dim) * 3 * sizeof(float));
    }
  }

  if (spec_.moe_pack_mode && spec_.mtp.enabled) {
    const Qwen35MtpHostWeights& pm = spec_.mtp;
    const int H = spec_.hidden;
    const size_t mkv = static_cast<size_t>(spec_.max_seq) * spec_.nkv * spec_.hd;
    const size_t mks = static_cast<size_t>(spec_.max_seq) * spec_.nkv * sizeof(float);
    mtp_fc_w_ = &be_.cache_weight(*pm.fc);
    mtp_qkv_w_ = &be_.cache_weight(*pm.qkv);
    mtp_o_w_ = &be_.cache_weight(*pm.o_proj);
    mtp_pre_emb_ = &be_.cache_f32(pm.pre_emb, H);
    mtp_pre_hid_ = &be_.cache_f32(pm.pre_hid, H);
    mtp_in_ln_ = &be_.cache_f32(pm.in_ln, H);
    mtp_post_ln_ = &be_.cache_f32(pm.post_ln, H);
    mtp_q_norm_ = &be_.cache_f32(pm.q_norm, spec_.hd);
    mtp_k_norm_ = &be_.cache_f32(pm.k_norm, spec_.hd);
    mtp_norm_ = &be_.cache_f32(pm.norm, H);
    init_moe_dev(mtp_moe_, pm.moe, H);
    if (get_w8_mode() != W8Mode::TN && be_.cublas().available()) {
      be_.ensure_w_kn(*mtp_fc_w_);
      be_.ensure_w_kn(*mtp_qkv_w_);
      be_.ensure_w_kn(*mtp_o_w_);
    }
    mtp_kc_ = corex::CxDeviceBuffer(mkv);
    mtp_vc_ = corex::CxDeviceBuffer(mkv);
    mtp_kcs_ = corex::CxDeviceBuffer(mks);
    mtp_vcs_ = corex::CxDeviceBuffer(mks);
    mtp_kc_.zero_async(mkv, be_.device().stream());
    mtp_vc_.zero_async(mkv, be_.device().stream());
    std::vector<int64_t> ids(static_cast<size_t>(spec_.max_seq));
    for (int i = 0; i < spec_.max_seq; ++i) ids[i] = i;
    mtp_slots_d_ = corex::CxDeviceBuffer(ids.size() * sizeof(int64_t));
    mtp_slots_d_.copy_host_to_device(ids.data(), ids.size() * sizeof(int64_t));
    mtp_h_tail_ = corex::CxDeviceBuffer(static_cast<size_t>(H) * sizeof(float));
    mtp_draft_ids_d_ = corex::CxDeviceBuffer(64 * sizeof(int32_t));
    mtp_tok0_d_ = corex::CxDeviceBuffer(sizeof(int32_t));
    mtp_hbuf0_ = corex::CxDeviceBuffer(static_cast<size_t>(H) * sizeof(float));
    mtp_hbuf1_ = corex::CxDeviceBuffer(static_cast<size_t>(H) * sizeof(float));
    mtp_h_pin_ = corex::CxPinnedBuffer(static_cast<size_t>(H) * sizeof(float));
    mtp_tok_pin_ = corex::CxPinnedBuffer(64 * sizeof(int32_t));
    mtp_draft_pin_ = corex::CxPinnedBuffer(64 * sizeof(int32_t));
    has_mtp_dev_ = true;
  }

  be_.device().synchronize();
}

void CorexQwen35Runner::init_moe_dev(MoeDev& dst, const Qwen35MoeHostWeights& src, int H) {
  if (!src.enabled || src.E <= 0 || src.I <= 0) return;
  dst.enabled = true;
  dst.E = src.E;
  dst.top_k = src.top_k;
  dst.I = src.I;
  dst.S = src.S;
  dst.router_f32 = &be_.cache_f32(src.router, static_cast<int64_t>(src.E) * H);
  if (env_flag_default("COFFIN_CX_Q35_ROUTER_I8", true)) {
    const int E = src.E, Hr = H;
    std::vector<int8_t> wq(static_cast<size_t>(E) * Hr);
    std::vector<float> ws(static_cast<size_t>(E));
    for (int e = 0; e < E; ++e) {
      const float* wr = src.router + static_cast<size_t>(e) * Hr;
      float amax = 1e-8f;
      for (int k = 0; k < Hr; ++k) amax = std::max(amax, std::fabs(wr[k]));
      const float sc = amax / 127.0f;
      ws[e] = sc;
      for (int k = 0; k < Hr; ++k) {
        int q = static_cast<int>(std::lrintf(wr[k] / sc));
        q = std::max(-127, std::min(127, q));
        wq[static_cast<size_t>(e) * Hr + k] = static_cast<int8_t>(q);
      }
    }
    dst.router_i8 = corex::CxDeviceBuffer(wq.size());
    dst.router_i8.copy_host_to_device(wq.data(), wq.size());
    dst.router_is = corex::CxDeviceBuffer(ws.size() * sizeof(float));
    dst.router_is.copy_host_to_device(ws.data(), ws.size() * sizeof(float));
    if (!moe_router_bar_.ptr()) {
      moe_router_bar_ = corex::CxDeviceBuffer(4);
      moe_router_bar_.zero_async(4, be_.device().stream());
    }
  }
  dst.sh_gate_f32 = &be_.cache_f32(src.shared_gate, H);
  dst.sh_gu_i8 = &be_.cache_weight(*src.shared_gu);
  dst.sh_dn_i8 = &be_.cache_weight(*src.shared_down);

  const int E = src.E, I = src.I, S = src.S;
  dst.gu_w4 = corex::CxDeviceBuffer(static_cast<size_t>(E) * (2 * I) * (H / 8) * 4);
  dst.gu_gs = corex::CxDeviceBuffer(static_cast<size_t>(E) * (2 * I) * (H / 128) * 2);
  dst.dn_w4 = corex::CxDeviceBuffer(static_cast<size_t>(E) * H * (I / 8) * 4);
  dst.dn_gs = corex::CxDeviceBuffer(static_cast<size_t>(E) * H * (I / 128) * 2);
  dst.gu_w4.copy_host_to_device(src.gu_w4, dst.gu_w4.bytes());
  dst.gu_gs.copy_host_to_device(src.gu_gs, dst.gu_gs.bytes());
  dst.dn_w4.copy_host_to_device(src.dn_w4, dst.dn_w4.bytes());
  dst.dn_gs.copy_host_to_device(src.dn_gs, dst.dn_gs.bytes());

  auto load_w4 = [](W4Dev& d, const Qwen35W4HostPair& hp, int64_t n, int64_t k) {
    if (!hp.w || !hp.gs) return;
    d.w = corex::CxDeviceBuffer(static_cast<size_t>(n) * (k / 8) * 4);
    d.gs = corex::CxDeviceBuffer(static_cast<size_t>(n) * (k / 128) * 2);
    d.w.copy_host_to_device(hp.w, d.w.bytes());
    d.gs.copy_host_to_device(hp.gs, d.gs.bytes());
  };
  load_w4(dst.sh_gu_w4, src.shared_gu_w4, 2 * S, H);
  load_w4(dst.sh_dn_w4, src.shared_down_w4, H, S);
}

void CorexQwen35Runner::reset_all() {
  mtp_prefill_next_pos_ = 0;
  mtp_pending_tail_pos_ = -1;
  last_verify_T_ = 0;
  void* st = be_.device().stream();
  std::fill(slot_resident_.begin(), slot_resident_.end(), 0);
  for (size_t i = 0; i < conv_states_.size(); ++i) {
    conv_states_[i].zero_async(conv_states_[i].bytes(), static_cast<CXstream>(st));
    rec_states_[i].zero_async(rec_states_[i].bytes(), static_cast<CXstream>(st));
  }
  be_.device().synchronize();
}

void CorexQwen35Runner::reset_row(int row) {
  if (row < 0 || row >= spec_.rows) return;
  mtp_prefill_next_pos_ = 0;
  mtp_pending_tail_pos_ = -1;
  last_verify_T_ = 0;
  void* st = be_.device().stream();
  for (int j = 0; j < spec_.n_linear; ++j) {
    const size_t idx = static_cast<size_t>(row) * spec_.n_linear + j;
    conv_states_[idx].zero_async(conv_states_[idx].bytes(), static_cast<CXstream>(st));
    rec_states_[idx].zero_async(rec_states_[idx].bytes(), static_cast<CXstream>(st));
  }
  be_.device().synchronize();
}

void CorexQwen35Runner::sync_state_to_host(int row, int state_idx, float* conv_dst,
                                           float* rec_dst) {
  if (row < 0 || row >= spec_.rows || state_idx < 0 || state_idx >= spec_.n_linear) return;
  const size_t idx = static_cast<size_t>(row) * spec_.n_linear + state_idx;
  conv_states_[idx].copy_device_to_host_async(conv_dst, conv_states_[idx].bytes(),
                                              be_.device().stream());
  rec_states_[idx].copy_device_to_host_async(rec_dst, rec_states_[idx].bytes(),
                                             be_.device().stream());
  be_.device().synchronize();
}

void CorexQwen35Runner::upload_state_from_host(int row, int state_idx,
                                               const float* conv_src,
                                               const float* rec_src) {
  if (row < 0 || row >= spec_.rows || state_idx < 0 || state_idx >= spec_.n_linear) return;
  const size_t idx = static_cast<size_t>(row) * spec_.n_linear + state_idx;
  conv_states_[idx].copy_host_to_device_async(conv_src, conv_states_[idx].bytes(),
                                              be_.device().stream());
  rec_states_[idx].copy_host_to_device_async(rec_src, rec_states_[idx].bytes(),
                                             be_.device().stream());
  be_.device().synchronize();
}

void CorexQwen35Runner::mark_kv_dirty() {
  // 设备 KV 池是真值；本 runner 不回写主机 PagedKVCache，绝不能用主机未写槽位覆盖显存 KV。
}

void CorexQwen35Runner::commit_spec_gdn(int keep_tokens) {
  if (last_verify_T_ <= 0 || keep_tokens <= 0 || keep_tokens >= last_verify_T_) return;
  CXstream st = be_.device().stream();
  CxErrBuf err;
  for (const auto& sl : spec_.layers) {
    if (!sl.is_linear || sl.state_idx < 0) continue;
    const int sidx = sl.state_idx;
    const size_t idx = static_cast<size_t>(last_verify_row_) * spec_.n_linear + sidx;
    if (idx >= conv_states_.size()) continue;
    const size_t crow = static_cast<size_t>(sl.conv_dim) * 3;
    const void* csrc = static_cast<const uint8_t*>(spec_conv_ckpt_[sidx].ptr()) +
                       static_cast<size_t>(keep_tokens - 1) * crow * sizeof(float);
    detail::cudaMemcpyAsync(conv_states_[idx].ptr(), csrc, crow * sizeof(float),
                            CX_MEMCPY_DEVICE_TO_DEVICE, st);
    err.check(coffin_delta_commit(spec_base_rec_[sidx].ptr(),
                                  spec_gdn_rec_[sidx].ptr(), rec_states_[idx].ptr(),
                                  sl.num_v, sl.dk, sl.dv, keep_tokens, st,
                                  err.buf, CX_ERR_LEN),
              "delta_commit(spec)");
  }
}

void CorexQwen35Runner::ensure_kv_prefix_resident(int row, const int32_t* slot_row,
                                                  int count) {
  (void)row;
  if (count <= 0) return;
  bool any_missing = false;
  for (int p = 0; p < count; ++p) {
    const int s = slot_row[p];
    if (s >= 0 && s < static_cast<int>(slot_resident_.size()) && !slot_resident_[s]) {
      any_missing = true;
      break;
    }
  }
  if (!any_missing) return;
  // Upload only the missing slot rows from host PagedKVCache (e.g. radix cache restore).
  const size_t row_kv = static_cast<size_t>(spec_.nkv) * spec_.hd;
  const size_t row_s = static_cast<size_t>(spec_.nkv) * sizeof(float);
  for (int p = 0; p < count; ++p) {
    const int s = slot_row[p];
    if (s < 0 || s >= static_cast<int>(slot_resident_.size()) || slot_resident_[s]) continue;
    for (int l = 0; l < spec_.n_full; ++l) {
      DevKVPool& dp = kv_pools_[l];
      const size_t off_kv = static_cast<size_t>(s) * row_kv;
      const size_t off_s = static_cast<size_t>(s) * row_s;
      corex::checkCx(detail::cudaMemcpyAsync(static_cast<uint8_t*>(dp.k.ptr()) + off_kv,
                                             spec_.kv->k_data(l) + off_kv, row_kv,
                                             CX_MEMCPY_HOST_TO_DEVICE, be_.device().stream()),
                     "kv prefix K H2D");
      corex::checkCx(detail::cudaMemcpyAsync(static_cast<uint8_t*>(dp.v.ptr()) + off_kv,
                                             spec_.kv->v_data(l) + off_kv, row_kv,
                                             CX_MEMCPY_HOST_TO_DEVICE, be_.device().stream()),
                     "kv prefix V H2D");
      corex::checkCx(detail::cudaMemcpyAsync(
                         static_cast<uint8_t*>(dp.ks.ptr()) + off_s,
                         reinterpret_cast<const uint8_t*>(spec_.kv->k_scale(l)) + off_s,
                         row_s, CX_MEMCPY_HOST_TO_DEVICE, be_.device().stream()),
                     "kv prefix Ks H2D");
      corex::checkCx(detail::cudaMemcpyAsync(
                         static_cast<uint8_t*>(dp.vs.ptr()) + off_s,
                         reinterpret_cast<const uint8_t*>(spec_.kv->v_scale(l)) + off_s,
                         row_s, CX_MEMCPY_HOST_TO_DEVICE, be_.device().stream()),
                     "kv prefix Vs H2D");
    }
    slot_resident_[s] = 1;
  }
}

void CorexQwen35Runner::lin_smallm(const CachedWeight& cw, const float* x_f32, int m,
                                   void* y_f32, CxErrBuf& err) {
  void* st = be_.device().stream();
  if (w4_direct_on_ && cw.w4.ptr() != nullptr && m >= 2 && m <= 8 &&
      (cw.k % 128) == 0) {
    void* xf16 = sm_x_f16_.ptr(static_cast<size_t>(m) * cw.k * sizeof(uint16_t));
    err.check(coffin_f32_to_f16(x_f32, xf16, static_cast<long long>(m) * cw.k,
                                st, err.buf, CX_ERR_LEN),
              "f32_to_f16(lin_smallm w4)");
    err.check(coffin_gemv_w4_mrow(cw.w4.ptr(), cw.w4_gs.ptr(), xf16, y_f32, cw.n, cw.k,
                                  m, st, err.buf, CX_ERR_LEN),
              "gemv_w4_mrow");
    return;
  }
  be_.linear_dev(cw, x_f32, m, y_f32, err);
}

void CorexQwen35Runner::run_moe_block(const MoeDev& m, int T, const float* mid_f32,
                                      void* out_f32, CxErrBuf& err) {
  CXstream st = be_.device().stream();
  if (T > 1 && env_flag_default("COFFIN_CX_Q35_MOE_FORCE_LOOP", false)) {
    for (int t = 0; t < T; ++t) {
      run_moe_block(m, 1, mid_f32 + static_cast<size_t>(t) * spec_.hidden,
                    static_cast<float*>(out_f32) + static_cast<size_t>(t) * spec_.hidden, err);
    }
    return;
  }
  const int H = spec_.hidden;
  const int E = m.E, top_k = m.top_k, I = m.I, S = m.S;
  const int Ntot = T * top_k;

  void* rl_d = moe_rl_.ptr(static_cast<size_t>(T) * E * sizeof(float));
  void* sel_d = moe_sel_.ptr(static_cast<size_t>(T) * top_k * sizeof(int32_t));
  void* wgt_d = moe_wgt_.ptr(static_cast<size_t>(T) * top_k * sizeof(float));

  if (m.router_i8.ptr() != nullptr) {
    if (T == 1 && env_flag_default("COFFIN_CX_Q35_ROUTER_64BLK", false) && E <= 256 && top_k <= 8) {
      const uint32_t target = (++moe_router_bar_target_) * 64u;
      err.check(coffin_moe_router_i8_fused_64blk(
                    m.router_i8.ptr(), static_cast<const float*>(m.router_is.ptr()), mid_f32,
                    static_cast<float*>(rl_d), static_cast<int32_t*>(sel_d),
                    static_cast<float*>(wgt_d),
                    static_cast<uint32_t*>(moe_router_bar_.ptr()), target,
                    E, H, top_k, 1, st, err.buf, CX_ERR_LEN),
                "moe_router_i8_fused_64blk(q35)");
    } else {
      err.check(coffin_moe_router_topk_i8(m.router_i8.ptr(), m.router_is.ptr(),
                                          mid_f32, rl_d, sel_d, wgt_d, T, E, H, top_k,
                                          1, st, err.buf, CX_ERR_LEN),
                "moe_router_topk_i8(q35)");
    }
  } else if (T > 4 && be_.cublas().available()) {
    if (be_.cublas().gemm_ex_f32_tn(static_cast<const float*>(m.router_f32->ptr()),
                                    mid_f32, static_cast<float*>(rl_d), T, E, H,
                                    st) != 0) {
      throw corex::CxError("CorexQwen35Runner: router cublas f32 failed");
    }
    err.check(coffin_moe_router_topk_f32(nullptr, mid_f32, rl_d, sel_d, wgt_d,
                                         T, E, H, top_k, 1, st, err.buf, CX_ERR_LEN),
              "moe_router_topk_f32(cublas)");
  } else {
    err.check(coffin_moe_router_topk_f32(m.router_f32->ptr(), mid_f32, rl_d, sel_d,
                                         wgt_d, T, E, H, top_k, 1, st,
                                         err.buf, CX_ERR_LEN),
              "moe_router_topk_f32");
  }

  void* mid_f16 = moe_mid_f16_.ptr(static_cast<size_t>(T) * H * sizeof(uint16_t));
  err.check(coffin_f32_to_f16(mid_f32, mid_f16, static_cast<long long>(T) * H,
                              st, err.buf, CX_ERR_LEN),
            "f32_to_f16(moe mid)");

  // Fused W4 decode for T == 1 (shared + routed fused into two kernels).
  if (T == 1 && m.gu_w4.ptr() && m.sh_gu_w4.w.ptr() && m.sh_dn_w4.w.ptr()) {
    void* inter_d = moe_inter_f16_.ptr(static_cast<size_t>(top_k) * I * sizeof(uint16_t));
    void* sinter_d = moe_sinter_f16_.ptr(static_cast<size_t>(S) * sizeof(uint16_t));
    if (moe_gu_tpr32_) {
      err.check(coffin_moe_w4g128_gu_silu_fused_decode_tpr32(
                    m.gu_w4.ptr(), m.gu_gs.ptr(), m.sh_gu_w4.w.ptr(),
                    m.sh_gu_w4.gs.ptr(), mid_f16, sel_d, inter_d, sinter_d,
                    top_k, I, H, st, err.buf, CX_ERR_LEN),
                "moe_w4g128_gu_silu_fused_decode_tpr32");
    } else {
      err.check(coffin_moe_w4g128_gu_silu_decode(m.gu_w4.ptr(), m.gu_gs.ptr(), mid_f16,
                                                sel_d, inter_d, top_k, I, H, st,
                                                err.buf, CX_ERR_LEN),
                "moe_w4g128_gu_silu_decode");
    }
    err.check(coffin_moe_w4g128_down_fused_decode(
                  m.dn_w4.ptr(), m.dn_gs.ptr(), m.sh_dn_w4.w.ptr(), m.sh_dn_w4.gs.ptr(),
                  inter_d, sinter_d, sel_d, wgt_d, mid_f32, m.sh_gate_f32->ptr(),
                  out_f32, top_k, H, I, st, err.buf, CX_ERR_LEN),
              "moe_w4g128_down_fused_decode");
    return;
  }

  if (T >= 2 && T < 32 && m.sh_gu_w4.w.ptr() && m.sh_dn_w4.w.ptr() &&
      env_flag_default("COFFIN_CX_Q35_MOE_SMALLM", true)) {
    void* inter_all = moe_inter_all_.ptr(static_cast<size_t>(T) * (top_k + 1) * I * sizeof(uint16_t));
    err.check(coffin_moe_smallm_gu_silu(m.gu_w4.ptr(), m.gu_gs.ptr(),
                                        m.sh_gu_w4.w.ptr(), m.sh_gu_w4.gs.ptr(),
                                        mid_f16, sel_d, inter_all, T, top_k, I, H,
                                        st, err.buf, CX_ERR_LEN),
              "moe_smallm_gu_silu");
    err.check(coffin_moe_smallm_down(m.dn_w4.ptr(), m.dn_gs.ptr(),
                                     m.sh_dn_w4.w.ptr(), m.sh_dn_w4.gs.ptr(),
                                     inter_all, sel_d, wgt_d, mid_f32,
                                     m.sh_gate_f32->ptr(), out_f32, T, top_k, H, I,
                                     st, err.buf, CX_ERR_LEN),
              "moe_smallm_down");
    return;
  }

  // Shared expert for M > 1 (or non-fused fallback).
  void* sgu_d = moe_sgu_f32_.ptr(static_cast<size_t>(T) * 2 * S * sizeof(float));
  void* sinter_d = moe_sinter_f16_.ptr(static_cast<size_t>(T) * S * sizeof(uint16_t));
  void* sout_d = moe_sout_f32_.ptr(static_cast<size_t>(T) * H * sizeof(float));
  void* si_f32 = moe_si_f32_.ptr(static_cast<size_t>(T) * S * sizeof(float));
  be_.linear_dev(*m.sh_gu_i8, mid_f32, T, sgu_d, err);
  err.check(coffin_moe_shared_gate_silu_f16(sgu_d, sinter_d, T, S, st,
                                            err.buf, CX_ERR_LEN),
            "moe_shared_gate_silu_f16");
  err.check(coffin_f16_to_f32(sinter_d, si_f32, static_cast<long long>(T) * S,
                              st, err.buf, CX_ERR_LEN),
            "f16_to_f32(si)");
  be_.linear_dev(*m.sh_dn_i8, si_f32, T, sout_d, err);

  void* cnt_d = moe_cnt_.ptr(static_cast<size_t>(E) * sizeof(int32_t));
  void* off_d = moe_off_.ptr(static_cast<size_t>(E + 1) * sizeof(int32_t));
  void* cur_d = moe_cur_.ptr(static_cast<size_t>(E) * sizeof(int32_t));
  void* pos_d = moe_pos_.ptr(static_cast<size_t>(Ntot) * sizeof(int32_t));
  void* ws_d = moe_ws_.ptr(static_cast<size_t>(Ntot) * sizeof(float));
  void* xs_d = moe_xs_f16_.ptr(static_cast<size_t>(Ntot) * H * sizeof(uint16_t));
  void* is_d = moe_is_f16_.ptr(static_cast<size_t>(Ntot) * I * sizeof(uint16_t));
  void* os_d = moe_os_f32_.ptr(static_cast<size_t>(Ntot) * H * sizeof(float));

  err.check(coffin_moe_build_groups(sel_d, wgt_d, mid_f16, mid_f32, cnt_d, off_d, cur_d,
                                    pos_d, xs_d, ws_d, T, E, top_k, H, st,
                                    err.buf, CX_ERR_LEN),
            "moe_build_groups");

  if (T >= 32 && be_.cublas().available()) {
    // L2-hot active expert dequant + FP16 Tensor Core GEMM for large experts, fused W4 for small.
    std::vector<int32_t> off_h(static_cast<size_t>(E + 1));
    detail::cudaMemcpyAsync(off_h.data(), off_d, (E + 1) * sizeof(int32_t),
                            CX_MEMCPY_DEVICE_TO_HOST, st);
    be_.device().synchronize();
    struct ExpRange { int e, p0, cnt; };
    std::vector<ExpRange> big_exps, small_exps;
    for (int e = 0; e < E; ++e) {
      const int p0 = off_h[e], cnt = off_h[e + 1] - p0;
      if (cnt <= 0) continue;
      if (cnt >= moe_cb_min_) big_exps.push_back({e, p0, cnt});
      else small_exps.push_back({e, p0, cnt});
    }
    const int gu_k8 = H / 8, gu_ng = H / 128;
    const int dn_k8 = I / 8, dn_ng = I / 128;
    const int gu_stride_f16 = (2 * I) * H;
    const int dn_stride_f16 = H * I;
    const int B_GU = 4, B_DN = 8;
    void* gu_out = moe_dq_y_f32_.ptr(static_cast<size_t>(Ntot) * (2 * I) * sizeof(float));
    void* dq_w = moe_dq_w_f16_.ptr(static_cast<size_t>(std::max(B_GU * gu_stride_f16,
                                                               B_DN * dn_stride_f16)) * sizeof(uint16_t));
    void* ids_d = moe_dq_ids_.ptr(static_cast<size_t>(E) * sizeof(int32_t));
    if (!big_exps.empty()) {
      std::vector<int32_t> all_ids(big_exps.size());
      for (size_t i = 0; i < big_exps.size(); ++i) all_ids[i] = big_exps[i].e;
      detail::cudaMemcpyAsync(ids_d, all_ids.data(), all_ids.size() * sizeof(int32_t),
                              CX_MEMCPY_HOST_TO_DEVICE, st);
    }
    for (size_t i0 = 0; i0 < big_exps.size(); i0 += static_cast<size_t>(B_GU)) {
      const int B = static_cast<int>(std::min(static_cast<size_t>(B_GU), big_exps.size() - i0));
      if (B > 1) {
        err.check(coffin_dequant_w4g128_batch_to_f16(
                      m.gu_w4.ptr(), m.gu_gs.ptr(),
                      static_cast<const int32_t*>(ids_d) + i0, B, dq_w, 2 * I, H,
                      st, err.buf, CX_ERR_LEN),
                  "dequant_gu_batch_f16");
      } else {
        const int e = big_exps[i0].e;
        err.check(coffin_dequant_w4g128_to_f16(
                      static_cast<const uint32_t*>(m.gu_w4.ptr()) + static_cast<size_t>(e) * (2 * I) * gu_k8,
                      static_cast<const uint16_t*>(m.gu_gs.ptr()) + static_cast<size_t>(e) * (2 * I) * gu_ng,
                      dq_w, 2 * I, H, st, err.buf, CX_ERR_LEN),
                  "dequant_gu_f16");
      }
      for (int b = 0; b < B; ++b) {
        const auto& er = big_exps[i0 + b];
        const uint16_t* wb = static_cast<const uint16_t*>(dq_w) + static_cast<size_t>(b) * gu_stride_f16;
        if (be_.cublas().gemm_ex_f16_tn_f32(
                wb, static_cast<const uint16_t*>(xs_d) + static_cast<size_t>(er.p0) * H,
                static_cast<float*>(gu_out) + static_cast<size_t>(er.p0) * (2 * I),
                er.cnt, 2 * I, H, st) != 0) {
          throw corex::CxError("CorexQwen35Runner: moe gu f16 cublas failed");
        }
      }
    }
    if (!big_exps.empty()) {
      err.check(coffin_moe_shared_gate_silu_f16(gu_out, is_d, Ntot, I, st,
                                                err.buf, CX_ERR_LEN),
                "moe_gu_silu_f16(batched)");
    }
    for (const auto& er : small_exps) {
      err.check(coffin_moe_w4g128_gu_silu_one_range(
                    m.gu_w4.ptr(), m.gu_gs.ptr(), xs_d, is_d, er.e, er.p0, er.cnt, I, H,
                    st, err.buf, CX_ERR_LEN),
                "moe_gu_one_range");
    }
    for (size_t i0 = 0; i0 < big_exps.size(); i0 += static_cast<size_t>(B_DN)) {
      const int B = static_cast<int>(std::min(static_cast<size_t>(B_DN), big_exps.size() - i0));
      if (B > 1) {
        err.check(coffin_dequant_w4g128_batch_to_f16(
                      m.dn_w4.ptr(), m.dn_gs.ptr(),
                      static_cast<const int32_t*>(ids_d) + i0, B, dq_w, H, I,
                      st, err.buf, CX_ERR_LEN),
                  "dequant_dn_batch_f16");
      } else {
        const int e = big_exps[i0].e;
        err.check(coffin_dequant_w4g128_to_f16(
                      static_cast<const uint32_t*>(m.dn_w4.ptr()) + static_cast<size_t>(e) * H * dn_k8,
                      static_cast<const uint16_t*>(m.dn_gs.ptr()) + static_cast<size_t>(e) * H * dn_ng,
                      dq_w, H, I, st, err.buf, CX_ERR_LEN),
                  "dequant_dn_f16");
      }
      for (int b = 0; b < B; ++b) {
        const auto& er = big_exps[i0 + b];
        const uint16_t* wb = static_cast<const uint16_t*>(dq_w) + static_cast<size_t>(b) * dn_stride_f16;
        if (be_.cublas().gemm_ex_f16_tn_f32(
                wb, static_cast<const uint16_t*>(is_d) + static_cast<size_t>(er.p0) * I,
                static_cast<float*>(os_d) + static_cast<size_t>(er.p0) * H,
                er.cnt, H, I, st) != 0) {
          throw corex::CxError("CorexQwen35Runner: moe dn f16 cublas failed");
        }
      }
    }
    for (const auto& er : small_exps) {
      err.check(coffin_moe_w4g128_down_one_range(
                    m.dn_w4.ptr(), m.dn_gs.ptr(), is_d, os_d, er.e, er.p0, er.cnt, H, I,
                    st, err.buf, CX_ERR_LEN),
                "moe_dn_one_range");
    }
  } else {
    err.check(coffin_moe_w4g128_gu_silu_prefill(m.gu_w4.ptr(), m.gu_gs.ptr(), xs_d,
                                               off_d, is_d, E, I, H, st,
                                               err.buf, CX_ERR_LEN),
              "moe_w4g128_gu_silu_prefill");
    err.check(coffin_moe_w4g128_down_prefill(m.dn_w4.ptr(), m.dn_gs.ptr(), is_d,
                                            off_d, os_d, E, H, I, st,
                                            err.buf, CX_ERR_LEN),
              "moe_w4g128_down_prefill");
  }

  err.check(coffin_moe_scatter_reduce_f32(os_d, pos_d, wgt_d, mid_f32,
                                          m.sh_gate_f32->ptr(), sout_d, out_f32,
                                          T, top_k, H, st, err.buf, CX_ERR_LEN),
            "moe_scatter_reduce_f32");
}

void CorexQwen35Runner::mtp_prefill_append(int T, int start_pos, const float* xd,
                                           const int32_t* tok_d, CxErrBuf& err) {
  CXstream st = be_.device().stream();
  const int H = spec_.hidden, V = spec_.vocab, nh = spec_.nh, nkv = spec_.nkv;
  const int hd = spec_.hd, rot = spec_.rotary_dim;
  const int has_tail = (mtp_pending_tail_pos_ >= 0 &&
                        mtp_pending_tail_pos_ == start_pos - 1) ? 1 : 0;
  const int n_body = T - 1;
  const int M = n_body + has_tail;
  const int p0 = has_tail ? (start_pos - 1) : start_pos;

  if (M > 0) {
    void* eb = mtp_e_.ptr(static_cast<size_t>(M) * H * sizeof(float));
    if (has_tail) {
      err.check(coffin_embed_lookup_i8(embed_w_->w.ptr(), embed_w_->s.ptr(), tok_d, eb,
                                       1, H, V, st, err.buf, CX_ERR_LEN),
                "mtp embed tail");
    }
    if (n_body > 0) {
      err.check(coffin_embed_lookup_i8(embed_w_->w.ptr(), embed_w_->s.ptr(), tok_d + 1,
                                       static_cast<uint8_t*>(eb) + static_cast<size_t>(has_tail) * H * sizeof(float),
                                       n_body, H, V, st, err.buf, CX_ERR_LEN),
                "mtp embed body");
    }
    void* hb = mtp_hb_.ptr(static_cast<size_t>(M) * H * sizeof(float));
    if (has_tail) {
      detail::cudaMemcpyAsync(hb, mtp_h_tail_.ptr(), static_cast<size_t>(H) * sizeof(float),
                              CX_MEMCPY_DEVICE_TO_DEVICE, st);
    }
    if (n_body > 0) {
      detail::cudaMemcpyAsync(static_cast<uint8_t*>(hb) + static_cast<size_t>(has_tail) * H * sizeof(float),
                              xd, static_cast<size_t>(n_body) * H * sizeof(float),
                              CX_MEMCPY_DEVICE_TO_DEVICE, st);
    }
    void* na = mtp_na_.ptr(static_cast<size_t>(M) * H * sizeof(float));
    void* nb = mtp_nb_.ptr(static_cast<size_t>(M) * H * sizeof(float));
    err.check(coffin_rms_norm(eb, mtp_pre_emb_->ptr(), na, M, H, H, spec_.rms_eps,
                              CX_KF32, st, err.buf, CX_ERR_LEN),
              "mtp pre_emb norm");
    err.check(coffin_rms_norm(hb, mtp_pre_hid_->ptr(), nb, M, H, H, spec_.rms_eps,
                              CX_KF32, st, err.buf, CX_ERR_LEN),
              "mtp pre_hid norm");
    void* cat = mtp_cat_.ptr(static_cast<size_t>(M) * 2 * H * sizeof(float));
    err.check(coffin_pack_cat2_f32(na, nb, cat, M, H, st, err.buf, CX_ERR_LEN),
              "mtp pack_cat2");

    void* xf = mtp_x_.ptr(static_cast<size_t>(M) * H * sizeof(float));
    be_.linear_dev(*mtp_fc_w_, cat, M, xf, err);
    void* ln = mtp_ln_.ptr(static_cast<size_t>(M) * H * sizeof(float));
    err.check(coffin_rms_norm(xf, mtp_in_ln_->ptr(), ln, M, H, H, spec_.rms_eps,
                              CX_KF32, st, err.buf, CX_ERR_LEN),
              "mtp in_ln");

    const int qn_fused = nh * 2 * hd + 2 * nkv * hd;
    void* qf = mtp_fused_.ptr(static_cast<size_t>(M) * qn_fused * sizeof(float));
    be_.linear_dev(*mtp_qkv_w_, ln, M, qf, err);

    const int q_n = nh * hd, kv_n = nkv * hd;
    void* qn_in = mtp_qn_in_.ptr(static_cast<size_t>(q_n) * M * sizeof(float));
    void* gt = mtp_gt_.ptr(static_cast<size_t>(q_n) * M * sizeof(float));
    void* kn_in = mtp_kn_in_.ptr(static_cast<size_t>(kv_n) * M * sizeof(float));
    void* vr = mtp_vr_buf_.ptr(static_cast<size_t>(kv_n) * M * sizeof(float));
    err.check(coffin_split_qg_f32(qf, qn_in, gt, kn_in, vr, M, nh, nkv, hd, st,
                                  err.buf, CX_ERR_LEN),
              "mtp split_qg");
    void* qo = mtp_qo_.ptr(static_cast<size_t>(q_n) * M * sizeof(float));
    void* ko = mtp_ko_.ptr(static_cast<size_t>(kv_n) * M * sizeof(float));
    err.check(coffin_rms_norm(qn_in, mtp_q_norm_->ptr(), qo, M * nh, hd, hd,
                              spec_.rms_eps, CX_KF32, st, err.buf, CX_ERR_LEN),
              "mtp q_norm");
    err.check(coffin_rms_norm(kn_in, mtp_k_norm_->ptr(), ko, M * nkv, hd, hd,
                              spec_.rms_eps, CX_KF32, st, err.buf, CX_ERR_LEN),
              "mtp k_norm");
    const float* cos_p = static_cast<const float*>(cos_dev_.ptr()) +
                         static_cast<size_t>(p0) * rot;
    const float* sin_p = static_cast<const float*>(sin_dev_.ptr()) +
                         static_cast<size_t>(p0) * rot;
    err.check(coffin_rope_apply(qo, ko, cos_p, sin_p, qo, ko, M, nh, nkv, hd, rot,
                                st, err.buf, CX_ERR_LEN),
              "mtp rope");
    void* ki8 = mtp_ki8_.ptr(static_cast<size_t>(kv_n) * M);
    void* vi8 = mtp_vi8_.ptr(static_cast<size_t>(kv_n) * M);
    void* ks = mtp_ks_.ptr(static_cast<size_t>(nkv) * M * sizeof(float));
    void* vs = mtp_vs_.ptr(static_cast<size_t>(nkv) * M * sizeof(float));
    err.check(coffin_kv_quant(ko, ki8, ks, M * nkv, hd, hd, CX_KF32, st,
                              err.buf, CX_ERR_LEN),
              "mtp kvq k");
    err.check(coffin_kv_quant(vr, vi8, vs, M * nkv, hd, hd, CX_KF32, st,
                              err.buf, CX_ERR_LEN),
              "mtp kvq v");
    const int64_t* slot_ptr = static_cast<const int64_t*>(mtp_slots_d_.ptr()) + p0;
    err.check(coffin_kv_write_paged(mtp_kc_.ptr(), mtp_vc_.ptr(), mtp_kcs_.ptr(),
                                    mtp_vcs_.ptr(), ki8, ks, vi8, vs, slot_ptr, M,
                                    nkv, hd, st, err.buf, CX_ERR_LEN),
              "mtp kv_write");
  }

  detail::cudaMemcpyAsync(mtp_h_tail_.ptr(),
                          xd + static_cast<size_t>(T - 1) * H,
                          static_cast<size_t>(H) * sizeof(float),
                          CX_MEMCPY_DEVICE_TO_DEVICE, st);
  mtp_pending_tail_pos_ = start_pos + T - 1;
  mtp_prefill_next_pos_ = start_pos + T;
}

void CorexQwen35Runner::mtp_step_gpu(const float* h_in, const void* tok_i32, int mtp_pos,
                                     float* h_out, int32_t* next_tok_out, CxErrBuf& err) {
  CXstream st = be_.device().stream();
  const int H = spec_.hidden, V = spec_.vocab, nh = spec_.nh, nkv = spec_.nkv;
  const int hd = spec_.hd, rot = spec_.rotary_dim, rep = nh / nkv;
  const float scale = spec_.attn_scale;

  void* eb = mtp_e_.ptr(static_cast<size_t>(H) * sizeof(float));
  err.check(coffin_embed_lookup_i8(embed_w_->w.ptr(), embed_w_->s.ptr(), tok_i32, eb,
                                   1, H, V, st, err.buf, CX_ERR_LEN),
            "mtp draft embed");
  void* cat = mtp_cat_.ptr(static_cast<size_t>(2 * H) * sizeof(float));
  err.check(coffin_rms_norm(eb, mtp_pre_emb_->ptr(), cat, 1, H, H, spec_.rms_eps,
                            CX_KF32, st, err.buf, CX_ERR_LEN),
            "mtp draft pre_emb");
  err.check(coffin_rms_norm(h_in, mtp_pre_hid_->ptr(),
                            static_cast<float*>(cat) + H, 1, H, H, spec_.rms_eps,
                            CX_KF32, st, err.buf, CX_ERR_LEN),
            "mtp draft pre_hid");

  void* xf = mtp_x_.ptr(static_cast<size_t>(H) * sizeof(float));
  be_.linear_dev(*mtp_fc_w_, cat, 1, xf, err);
  void* ln = mtp_ln_.ptr(static_cast<size_t>(H) * sizeof(float));
  err.check(coffin_rms_norm(xf, mtp_in_ln_->ptr(), ln, 1, H, H, spec_.rms_eps,
                            CX_KF32, st, err.buf, CX_ERR_LEN),
            "mtp draft in_ln");

  const int qn_fused = nh * 2 * hd + 2 * nkv * hd;
  void* qf = mtp_fused_.ptr(static_cast<size_t>(qn_fused) * sizeof(float));
  be_.linear_dev(*mtp_qkv_w_, ln, 1, qf, err);

  void* qo = mtp_qo_.ptr(static_cast<size_t>(nh * hd) * sizeof(float));
  void* gt = mtp_gt_.ptr(static_cast<size_t>(nh * hd) * sizeof(float));
  const float* cos_p = static_cast<const float*>(cos_dev_.ptr()) +
                       static_cast<size_t>(mtp_pos) * rot;
  const float* sin_p = static_cast<const float*>(sin_dev_.ptr()) +
                       static_cast<size_t>(mtp_pos) * rot;
  err.check(coffin_full_attn_prep_decode(qf, mtp_q_norm_->ptr(), mtp_k_norm_->ptr(),
                                         cos_p, sin_p, qo, gt, mtp_kc_.ptr(),
                                         mtp_vc_.ptr(), mtp_kcs_.ptr(), mtp_vcs_.ptr(),
                                         static_cast<int64_t>(mtp_pos), nh, nkv, hd,
                                         rot, spec_.rms_eps, st, err.buf, CX_ERR_LEN),
            "mtp full_attn_prep_decode");

  void* ao = mtp_ao_.ptr(static_cast<size_t>(nh * hd) * sizeof(float));
  const int n_ctx = mtp_pos + 1;
  if (n_ctx <= 256) {
    err.check(coffin_attn_decode_short(qo, gt, mtp_kc_.ptr(), mtp_vc_.ptr(),
                                       mtp_kcs_.ptr(), mtp_vcs_.ptr(),
                                       mtp_slots_d_.ptr(), ao, n_ctx, nh, nkv, hd,
                                       rep, scale, st, err.buf, CX_ERR_LEN),
              "mtp attn_decode_short");
  } else {
    err.check(coffin_attn_slice(qo, gt, mtp_kc_.ptr(), mtp_vc_.ptr(),
                                mtp_kcs_.ptr(), mtp_vcs_.ptr(), ao,
                                mtp_slots_d_.ptr(), n_ctx, nh, nkv, hd, rep, scale,
                                st, err.buf, CX_ERR_LEN),
              "mtp attn_slice");
  }

  void* op = mtp_op_.ptr(static_cast<size_t>(H) * sizeof(float));
  be_.linear_dev(*mtp_o_w_, ao, 1, op, err);
  // mtp_x (xf) += op; ln = post_ln(mtp_x)
  err.check(coffin_add_rms_norm(op, xf, mtp_post_ln_->ptr(), ln, 1, H, H,
                                spec_.rms_eps, CX_KF32, st, err.buf, CX_ERR_LEN),
            "mtp post_ln");

  void* mo = mtp_moe_out_.ptr(static_cast<size_t>(H) * sizeof(float));
  run_moe_block(mtp_moe_, 1, static_cast<const float*>(ln), mo, err);

  // h_out = norm(x + mlp_out); logits = lm_head(h_out); next_tok = argmax(logits)
  err.check(coffin_add_rms_norm(mo, xf, mtp_norm_->ptr(), h_out, 1, H, H,
                                spec_.rms_eps, CX_KF32, st, err.buf, CX_ERR_LEN),
            "mtp final norm");
  void* lg = mtp_logits_.ptr(static_cast<size_t>(V) * sizeof(float));
  static const int mtp_lm_mode = []() {
    const char* v = std::getenv("COFFIN_CX_Q35_MTP_LM_MODE");
    return v ? std::atoi(v) : 2;  // 2=W4, 1=bf16x INT8, 0=linear_dev
  }();
  if (mtp_lm_mode == 2 && lm_head_w_->w4.ptr() != nullptr) {
    void* f16b = mtp_ln_f16_.ptr(static_cast<size_t>(H) * 2);
    err.check(coffin_f32_to_f16(h_out, f16b, H, st, err.buf, CX_ERR_LEN), "mtp lm f32_to_f16");
    err.check(coffin_gemv_i4_g128_h2(lm_head_w_->w4.ptr(), lm_head_w_->w4_gs.ptr(),
                                     f16b, lm_head_w_->n, lm_head_w_->k, lg, st,
                                     err.buf, CX_ERR_LEN),
              "mtp lm_head W4");
  } else if (mtp_lm_mode >= 1 && lm_head_w_->quantized) {
    void* bfb = mtp_ln_f16_.ptr(static_cast<size_t>(H) * 2);
    err.check(coffin_f32_to_bf16(h_out, bfb, H, st, err.buf, CX_ERR_LEN), "mtp lm f32_to_bf16");
    err.check(coffin_gemv_nk_i8_bf16x(lm_head_w_->w.ptr(), bfb, lm_head_w_->s.ptr(),
                                      lm_head_w_->n, lm_head_w_->k, lg, st,
                                      err.buf, CX_ERR_LEN),
              "mtp lm_head bf16x");
  } else {
    be_.linear_dev(*lm_head_w_, h_out, 1, lg, err);
  }
  err.check(coffin_argmax_f32(lg, V, next_tok_out, st, err.buf, CX_ERR_LEN),
            "mtp argmax");
}

std::vector<int> CorexQwen35Runner::mtp_draft_chain_dev(const float* h_prev, int tok,
                                                         int pos, int K) {
  if (!has_mtp_dev_ || K <= 0 || K > 64 || pos < 1) return {};
  CXstream st = be_.device().stream();
  CxErrBuf err;
  const int H = spec_.hidden;
  std::memcpy(mtp_h_pin_.ptr(), h_prev, static_cast<size_t>(H) * sizeof(float));
  mtp_hbuf0_.copy_host_to_device_async(mtp_h_pin_.ptr(),
                                       static_cast<size_t>(H) * sizeof(float), st);
  int32_t tok_in = tok;
  std::memcpy(mtp_tok_pin_.ptr(), &tok_in, sizeof(int32_t));
  mtp_tok0_d_.copy_host_to_device_async(mtp_tok_pin_.ptr(), sizeof(int32_t), st);

  int32_t* dids = static_cast<int32_t*>(mtp_draft_ids_d_.ptr());
  float* hbuf[2] = {static_cast<float*>(mtp_hbuf0_.ptr()),
                    static_cast<float*>(mtp_hbuf1_.ptr())};
  for (int i = 0; i < K; ++i) {
    const float* h_in = (i == 0) ? hbuf[0] : hbuf[i % 2];
    float* h_out = hbuf[(i + 1) % 2];
    const void* tok_ptr = (i == 0) ? static_cast<const void*>(mtp_tok0_d_.ptr())
                                   : static_cast<const void*>(dids + (i - 1));
    // Python MTP convention: KV slot & RoPE position is (main position of tok - 1).
    mtp_step_gpu(h_in, tok_ptr, pos - 1 + i, h_out, dids + i, err);
  }
  detail::cudaMemcpyAsync(mtp_draft_pin_.ptr(), dids,
                          static_cast<size_t>(K) * sizeof(int32_t),
                          CX_MEMCPY_DEVICE_TO_HOST, st);
  be_.device().synchronize();
  const int32_t* hp = static_cast<const int32_t*>(mtp_draft_pin_.ptr());
  std::vector<int> out(static_cast<size_t>(K));
  for (int i = 0; i < K; ++i) out[i] = hp[i];
  return out;
}

std::pair<std::vector<float>, std::vector<float>> CorexQwen35Runner::mtp_step_dev(
    const float* h_prev, int tok, int pos) {
  if (!has_mtp_dev_ || pos < 1) return {};
  CxErrBuf err;
  const int H = spec_.hidden, V = spec_.vocab;
  mtp_hbuf0_.copy_host_to_device(h_prev, static_cast<size_t>(H) * sizeof(float));
  int32_t tok_in = tok;
  mtp_tok0_d_.copy_host_to_device(&tok_in, sizeof(int32_t));
  int32_t* dids = static_cast<int32_t*>(mtp_draft_ids_d_.ptr());
  mtp_step_gpu(static_cast<const float*>(mtp_hbuf0_.ptr()),
               mtp_tok0_d_.ptr(), pos - 1,
               static_cast<float*>(mtp_hbuf1_.ptr()), dids, err);
  be_.device().synchronize();
  std::vector<float> h_out(static_cast<size_t>(H));
  detail::cudaMemcpy(h_out.data(), mtp_hbuf1_.ptr(), h_out.size() * sizeof(float),
                     CX_MEMCPY_DEVICE_TO_HOST);
  std::vector<float> lg(static_cast<size_t>(V));
  detail::cudaMemcpy(lg.data(), mtp_logits_.buf.ptr(), lg.size() * sizeof(float),
                     CX_MEMCPY_DEVICE_TO_HOST);
  return {std::move(h_out), std::move(lg)};
}

VerifyResult CorexQwen35Runner::run(const ForwardRequest& req, int keep,
                                    bool want_hidden) {
  const int total = static_cast<int>(req.tokens.size());
  keep = std::max(1, std::min(keep, total));
  const int row = req.row;
  const int H = spec_.hidden;
  const int V = spec_.vocab;
  const int nh = spec_.nh;
  const int nkv = spec_.nkv;
  const int hd = spec_.hd;
  const int rot = spec_.rotary_dim;
  const int rep = nh / nkv;
  const int start_pos = req.start_pos;
  const int ctx_len = start_pos + total;
  void* st = be_.device().stream();
  CxErrBuf err;

  if (start_pos > 0) {
    ensure_kv_prefix_resident(row, req.slot_row, start_pos);
  }

  static const bool prof_on = env_flag_default("COFFIN_COREX_PROF", false);
  static const bool prof_pf_on = env_flag_default("COFFIN_COREX_PROF_PF", false);
  static const bool use_bf16x = env_flag_default("COFFIN_CX_BF16X", true);
  // cx4b8 实测旧非交错 gemv_gu_silu_bf16x 退化，默认关闭；cx4b12 交错融合与
  // delta+rms_norm_gated 融合均取得大幅正收益，默认开启。
  static const bool use_fuse_gu = env_flag_default("COFFIN_CX_FUSE_GU", false);
  // cx4b13 实测 INTLV_GU=0 达 76.44 tok/s 且省 1.5 GB 显存和 96 ms 启动开销，故默认关闭。
  static const bool use_intlv_gu = env_flag_default("COFFIN_CX_INTLV_GU", false);
  static const bool use_fuse_drg = env_flag_default("COFFIN_CX_FUSE_DRG", true);
  static const bool use_fuse_fa = env_flag_default("COFFIN_CX_FUSE_FA", true);
  static const bool use_fuse_cd = env_flag_default("COFFIN_CX_FUSE_CD", true);
  static const bool use_attn_f16 = env_flag_default("COFFIN_CX_ATTN_F16", true);
  static const bool use_fuse_gu_pf = env_flag_default("COFFIN_CX_FUSE_GU_PF", true);
  static const bool use_wy_gdn = env_flag_default("COFFIN_CX_WY_GDN", true);
  static const bool use_fuse_lnq = env_flag_default("COFFIN_CX_FUSE_LNQ", true);
  static const bool use_fuse_gu_tpr = env_flag_default("COFFIN_CX_FUSE_GU_TPR", false);
  static const bool use_fuse_gemv_rms = env_flag_default("COFFIN_CX_FUSE_GEMV_RMS", false);
  static const bool use_w4_env = env_flag_default("COFFIN_CX_W4_DECODE", false);
  const bool use_w4_decode = use_w4_env || w4_direct_on_;
  static const bool use_w4_fuse_rms = env_flag_default("COFFIN_CX_W4_FUSE_RMS", false);
  static const bool use_w4_gu_tpr128 = env_flag_default("COFFIN_CX_W4_GU_TPR128", true);
  static const int prof_t_target = []() {
    const char* v = std::getenv("COFFIN_COREX_PROF_T");
    return v ? std::atoi(v) : 0;
  }();
  const bool do_prof = (prof_on && (total == 1)) || (prof_pf_on && (total > 8)) ||
                       (prof_t_target > 0 && total == prof_t_target);
  // Accumulate per-op GPU ms over decode steps when COFFIN_COREX_PROF=1.
  enum ProfIdx {
    P_EMBED = 0, P_INLN, P_QKVZBA, P_CONV, P_DPRO, P_DELTA, P_LNGATE, P_LOUT,
    P_QKV, P_SPLITQG, P_QKNORM, P_ROPE, P_KVQ, P_KVW, P_ATTN, P_OPROJ,
    P_POSTLN, P_GU, P_SILU, P_DOWN, P_FINLN, P_LMHEAD, P_MOE, P_D2H, P_COUNT
  };
  static const char* const kProfNames[P_COUNT] = {
      "embed", "in_ln", "qkvzb_a", "conv1d", "delta_pro", "delta", "rms_gated", "lin_out",
      "qkv", "split_qg", "qk_norm", "rope", "kv_quant", "kv_write", "attn", "o_proj",
      "post_ln", "gate_up", "silu_mul", "down", "final_ln", "lm_head", "moe", "d2h"
  };
  static double p_acc[P_COUNT] = {0};
  static int p_steps = 0;
  static const bool hostprof_on = env_flag_default("COFFIN_COREX_HOSTPROF", false);
  static double h_acc[P_COUNT] = {0};
  static double h_pre_sync_acc = 0.0, h_sync_wait_acc = 0.0;
  static int h_steps = 0;
  std::chrono::steady_clock::time_point h_t0, h_pre_t0;
  CXevent ev_a = nullptr, ev_b = nullptr;
  auto p_start = [&]() {
    if (hostprof_on) h_t0 = std::chrono::steady_clock::now();
    if (!do_prof) return;
    if (!ev_a) {
      detail::cudaEventCreate(&ev_a);
      detail::cudaEventCreate(&ev_b);
    }
    detail::cudaEventRecord(ev_a, be_.device().stream());
  };
  auto p_end = [&](int idx) {
    if (hostprof_on) {
      const auto now = std::chrono::steady_clock::now();
      h_acc[idx] += std::chrono::duration<double, std::milli>(now - h_t0).count();
    }
    if (!do_prof) return;
    detail::cudaEventRecord(ev_b, be_.device().stream());
    detail::cudaEventSynchronize(ev_b);
    float ms = 0.0f;
    detail::cudaEventElapsedTime(&ms, ev_a, ev_b);
    p_acc[idx] += ms;
  };

  // Stage token IDs and slot mapping in pinned host memory -> single async H2D.
  int32_t* tpin = static_cast<int32_t*>(tok_pin_.ptr());
  for (int i = 0; i < total; ++i) tpin[i] = req.tokens[i];
  auto& tok_d = tok_dev_.ensure(static_cast<size_t>(total) * sizeof(int32_t));
  tok_d.copy_host_to_device_async(tpin, static_cast<size_t>(total) * sizeof(int32_t),
                                  be_.device().stream());

  int64_t* spin = static_cast<int64_t*>(slots_pin_.ptr());
  for (int p = 0; p < ctx_len; ++p) spin[p] = req.slot_row[p];
  auto& slots_d = slots_dev_.ensure(static_cast<size_t>(ctx_len) * sizeof(int64_t));
  slots_d.copy_host_to_device_async(spin, static_cast<size_t>(ctx_len) * sizeof(int64_t),
                                    be_.device().stream());
  const int64_t* cur_slots = static_cast<const int64_t*>(slots_d.ptr()) + start_pos;

  // Allocate/reuse device activations [total, H].
  const size_t x_bytes = static_cast<size_t>(total) * H * sizeof(float);
  void* xd = x_.ptr(x_bytes);
  void* nxd = norm_x_.ptr(x_bytes);
  void* hd_buf = h_.ptr(x_bytes);
  void* mid = mlp_in_.ptr(x_bytes);
  void* mod = mlp_out_.ptr(x_bytes);


  // 1. Token embedding lookup on device (zero H2D of hidden vectors).
  p_start();
  if (embed_w_->quantized) {
    err.check(coffin_embed_lookup_i8(embed_w_->w.ptr(), embed_w_->s.ptr(), tok_d.ptr(),
                                     xd, total, H, V, st, err.buf, CX_ERR_LEN),
              "embed_lookup_i8");
  } else {
    err.check(coffin_embed_lookup_f32(embed_w_->w.ptr(), tok_d.ptr(), xd, total, H, V,
                                      st, err.buf, CX_ERR_LEN),
              "embed_lookup_f32");
  }
  p_end(P_EMBED);

  // 2. Transformer layers: single stream, ZERO host syncs across all 32 layers.
  const int n_layers = static_cast<int>(layers_.size());
  bool have_fused_in_ln = false;
  for (int li = 0; li < n_layers; ++li) {
    const Qwen35DeviceLayer& sl = spec_.layers[li];
    const DevLayer& dl = layers_[li];

    // Layer 0 runs rms_norm; layers 1..L-1 fuse previous MLP residual add + in_ln!
    // Decode path writes bf16 directly (and skips in_ln entirely when previous down fused it!).
    // Prefill path fuses in_ln + quant_act_i8 directly when downstream proj is W8A8!
    void* nxd_bf16 = bf16_act_.ptr(static_cast<size_t>(H) * sizeof(uint16_t));
    const CachedWeight* in_proj_w = dl.is_linear ? dl.qkvzb_a : dl.qkv;
    const bool in_lnq_ok =
        (total > 8 && use_fuse_lnq && in_proj_w->quantized &&
         be_.cublas().available() && (H % 128) == 0 &&
         static_cast<size_t>(H + 32) * sizeof(float) <= 48 * 1024);
    void* pf_q = nullptr;
    void* pf_s = nullptr;
    const bool in_w4_ok = (total == 1 && use_w4_decode && in_proj_w->w4.ptr() != nullptr);
    if (total == 1 && use_bf16x && have_fused_in_ln) {
      have_fused_in_ln = false;
    } else {
      p_start();
      if (in_w4_ok) {
        if (li == 0) {
          err.check(coffin_rms_norm_to_f16(xd, dl.in_ln->ptr(), nxd_bf16, 1, H, H,
                                           spec_.rms_eps, st, err.buf, CX_ERR_LEN),
                    "rms_norm_to_f16(in_ln)");
        } else {
          err.check(coffin_add_rms_norm_to_f16(mod, xd, dl.in_ln->ptr(), nxd_bf16, 1, H,
                                               H, spec_.rms_eps, st, err.buf, CX_ERR_LEN),
                    "add_rms_norm_to_f16(in_ln)");
        }
      } else if (total == 1 && use_bf16x) {
        if (li == 0) {
          err.check(coffin_rms_norm_to_bf16(xd, dl.in_ln->ptr(), nxd_bf16, 1, H, H,
                                            spec_.rms_eps, st, err.buf, CX_ERR_LEN),
                    "rms_norm_to_bf16(in_ln)");
        } else {
          err.check(coffin_add_rms_norm_to_bf16(mod, xd, dl.in_ln->ptr(), nxd_bf16, 1, H,
                                                H, spec_.rms_eps, st, err.buf, CX_ERR_LEN),
                    "add_rms_norm_to_bf16(in_ln)");
        }
      } else if (in_lnq_ok) {
        pf_q = pf_act_q_.ptr(static_cast<size_t>(total) * H);
        pf_s = pf_act_s_.ptr(static_cast<size_t>(total) * sizeof(float));
        if (li == 0) {
          err.check(coffin_rms_norm_quant_i8(xd, dl.in_ln->ptr(), pf_q, pf_s,
                                             total, H, H, spec_.rms_eps, st,
                                             err.buf, CX_ERR_LEN),
                    "rms_norm_quant_i8(in_ln)");
        } else {
          err.check(coffin_add_rms_norm_quant_i8(mod, xd, dl.in_ln->ptr(), pf_q, pf_s,
                                                 total, H, H, spec_.rms_eps, st,
                                                 err.buf, CX_ERR_LEN),
                    "add_rms_norm_quant_i8(in_ln)");
        }
      } else {
        if (li == 0) {
          err.check(coffin_rms_norm(xd, dl.in_ln->ptr(), nxd, total, H, H, spec_.rms_eps,
                                    CX_KF32, st, err.buf, CX_ERR_LEN),
                    "rms_norm(in_ln)");
        } else {
          err.check(coffin_add_rms_norm(mod, xd, dl.in_ln->ptr(), nxd, total, H, H,
                                        spec_.rms_eps, CX_KF32, st, err.buf, CX_ERR_LEN),
                    "add_rms_norm(in_ln)");
        }
      }
      p_end(P_INLN);
    }
    bool have_fused_post_ln = false;
    void* mid_bf16 = bf16_next_.ptr(static_cast<size_t>(H) * sizeof(uint16_t));

    if (dl.is_linear) {
      const int kdim = sl.kdim;
      const int vdim = sl.vdim;
      const int conv_dim = sl.conv_dim;
      const int num_v = sl.num_v;
      const int dk = sl.dk;
      const int dv = sl.dv;
      const int lrep = sl.num_v / sl.num_k;
      const int fused_dim = conv_dim + vdim + 2 * num_v;
      const size_t st_idx = static_cast<size_t>(row) * spec_.n_linear + sl.state_idx;

      void* fused_d = fused_.ptr(static_cast<size_t>(total) * fused_dim * sizeof(float));
      p_start();
      if (in_w4_ok) {
        err.check(coffin_gemv_i4_g128_h2(dl.qkvzb_a->w4.ptr(), dl.qkvzb_a->w4_gs.ptr(),
                                         nxd_bf16, dl.qkvzb_a->n, dl.qkvzb_a->k,
                                         fused_d, st, err.buf, CX_ERR_LEN),
                  "gemv_i4(qkvzb_a)");
      } else if (total == 1 && use_bf16x && dl.qkvzb_a->quantized) {
        err.check(coffin_gemv_nk_i8_bf16x(dl.qkvzb_a->w.ptr(), nxd_bf16,
                                          dl.qkvzb_a->s.ptr(), dl.qkvzb_a->n,
                                          dl.qkvzb_a->k, fused_d, st,
                                          err.buf, CX_ERR_LEN),
                  "gemv_bf16x(qkvzb_a)");
      } else if (in_lnq_ok && be_.linear_dev_prequant(*dl.qkvzb_a, pf_q, pf_s,
                                                      total, fused_d, err)) {
        // Done via fused in_ln+quant_i8!
      } else if (total >= 2 && total <= 8) {
        lin_smallm(*dl.qkvzb_a, static_cast<const float*>(nxd), total, fused_d, err);
      } else {
        be_.linear_dev(*dl.qkvzb_a, nxd, total, fused_d, err);
      }
      p_end(P_QKVZBA);

      void* conv_out_d = conv_out_.ptr(static_cast<size_t>(total) * conv_dim * sizeof(float));
      void* q_p = q_pro_.ptr(static_cast<size_t>(total) * num_v * dk * sizeof(float));
      void* k_p = k_pro_.ptr(static_cast<size_t>(total) * num_v * dk * sizeof(float));
      void* v_p = v_pro_.ptr(static_cast<size_t>(total) * num_v * dv * sizeof(float));
      void* bt_p = beta_d_.ptr(static_cast<size_t>(total) * num_v * sizeof(float));
      void* g_p = g_d_.ptr(static_cast<size_t>(total) * num_v * sizeof(float));
      void* d_out = delta_out_.ptr(static_cast<size_t>(total) * vdim * sizeof(float));
      void* gt_d = gated_.ptr(static_cast<size_t>(total) * vdim * sizeof(float));

      static const bool spec_rec_env = env_flag_default("COFFIN_CX_Q35_SPEC_REC", true);
      if (spec_.moe_pack_mode && spec_rec_env && total >= 2 && total <= 32) {
        // Speculative verify: sequential delta + record + conv ring checkpoints so
        // commit_spec_gdn can roll back to any accepted prefix without a model replay.
        last_verify_T_ = total;
        last_verify_row_ = row;
        const float* qkv_f = static_cast<const float*>(fused_d);
        const float* z_strided = qkv_f + conv_dim;
        const float* b_strided = z_strided + vdim;
        const float* a_strided = b_strided + num_v;
        const size_t rbytes = rec_states_[st_idx].bytes();
        detail::cudaMemcpyAsync(spec_base_rec_[sl.state_idx].ptr(),
                                rec_states_[st_idx].ptr(), rbytes,
                                CX_MEMCPY_DEVICE_TO_DEVICE, static_cast<CXstream>(st));
        err.check(coffin_conv_seq_ckpt(dl.conv_w->ptr(), fused_d,
                                       conv_states_[st_idx].ptr(), conv_out_d,
                                       spec_conv_ckpt_[sl.state_idx].ptr(),
                                       conv_dim, total, fused_dim, st,
                                       err.buf, CX_ERR_LEN),
                  "conv_seq_ckpt");
        err.check(coffin_delta_prologue_seq_strided(
                      conv_out_d, b_strided, a_strided, dl.neg_expA->ptr(),
                      dl.dt_bias->ptr(), q_p, k_p, v_p, bt_p, g_p, sl.qscale, total,
                      lrep, num_v, dk, dv, kdim, conv_dim, fused_dim, st,
                      err.buf, CX_ERR_LEN),
                  "delta_prologue_seq_strided(rec)");
        err.check(coffin_delta_seq_record(
                      q_p, k_p, v_p, bt_p, g_p, rec_states_[st_idx].ptr(), d_out,
                      spec_gdn_rec_[sl.state_idx].ptr(), total, num_v, dk, dv, st,
                      err.buf, CX_ERR_LEN),
                  "delta_seq_record");
        err.check(coffin_rms_norm_gated_strided(d_out, dl.lin_norm->ptr(), z_strided,
                                                gt_d, total, num_v, dv, fused_dim,
                                                spec_.rms_eps, st, err.buf, CX_ERR_LEN),
                  "rms_norm_gated_strided(rec)");
        lin_smallm(*dl.lin_out_proj, static_cast<const float*>(gt_d), total, hd_buf, err);
      } else if (total == 1) {
        const float* qkv_p = static_cast<const float*>(fused_d);
        const float* z_p = qkv_p + conv_dim;
        const float* b_p = z_p + vdim;
        const float* a_p = b_p + num_v;
        // Fused 4-tap conv1d_silu + delta_prologue (2 launches -> 1 launch).
        // 使用 conv_next_ 双缓冲并交换指针，消除同组 kh 的跨块读写竞态且零拷贝。
        if (use_fuse_cd) {
          p_start();
          err.check(coffin_conv_delta_prologue_decode(
                        dl.conv_w->ptr(), qkv_p, b_p, a_p, dl.neg_expA->ptr(),
                        dl.dt_bias->ptr(), conv_states_[st_idx].ptr(),
                        conv_next_.ptr(),
                        q_p, k_p, v_p, bt_p, g_p, sl.qscale, lrep, num_v, dk, dv,
                        kdim, conv_dim, st, err.buf, CX_ERR_LEN),
                    "conv_delta_prologue_decode");
          std::swap(conv_states_[st_idx], conv_next_);
          p_end(P_DPRO);
        } else {
          p_start();
          err.check(coffin_conv1d_silu(dl.conv_w->ptr(), qkv_p,
                                       conv_states_[st_idx].ptr(), conv_out_d,
                                       conv_dim, st, err.buf, CX_ERR_LEN),
                    "conv1d_silu");
          p_end(P_CONV);
          p_start();
          err.check(coffin_delta_prologue_seq(conv_out_d, b_p, a_p,
                                              dl.neg_expA->ptr(), dl.dt_bias->ptr(),
                                              q_p, k_p, v_p, bt_p, g_p, sl.qscale,
                                              1, lrep, num_v, dk, dv, kdim, conv_dim,
                                              st, err.buf, CX_ERR_LEN),
                    "delta_prologue_seq(1)");
          p_end(P_DPRO);
        }
        if (use_fuse_drg && use_bf16x && dl.lin_out_proj->quantized &&
            dk == 128 && dv == 128) {
          if (use_w4_decode && dl.lin_out_proj->w4.ptr() != nullptr) {
            void* gt_f16 = bf16_act_.ptr(static_cast<size_t>(vdim) * sizeof(uint16_t));
            p_start();
            err.check(coffin_delta_rms_gated_f16(q_p, k_p, v_p, bt_p, g_p,
                                                 rec_states_[st_idx].ptr(),
                                                 dl.lin_norm->ptr(), z_p, gt_f16,
                                                 num_v, dk, dv, spec_.rms_eps, st,
                                                 err.buf, CX_ERR_LEN),
                      "delta_rms_gated_f16");
            p_end(P_DELTA);
            p_start();
            const bool fus_lo = (use_w4_fuse_rms && dl.lin_out_proj->n == H &&
                                 dl.gate_up->w4.ptr() != nullptr &&
                                 dl.down->w4.ptr() != nullptr);
            if (fus_lo) {
              err.check(coffin_gemv_i4_g128_h2_add_rms_f16(
                            dl.lin_out_proj->w4.ptr(), dl.lin_out_proj->w4_gs.ptr(),
                            gt_f16, dl.lin_out_proj->n, dl.lin_out_proj->k,
                            hd_buf, xd, dl.post_ln->ptr(), mid_bf16,
                            cta_ctr_.ptr(), spec_.rms_eps, st,
                            err.buf, CX_ERR_LEN),
                        "gemv_i4_add_rms_f16(lin_out)");
              have_fused_post_ln = true;
            } else {
              err.check(coffin_gemv_i4_g128_h2(dl.lin_out_proj->w4.ptr(),
                                               dl.lin_out_proj->w4_gs.ptr(),
                                               gt_f16, dl.lin_out_proj->n,
                                               dl.lin_out_proj->k, hd_buf, st,
                                               err.buf, CX_ERR_LEN),
                        "gemv_i4(lin_out)");
            }
            p_end(P_LOUT);
          } else {
            void* gt_bf16 = bf16_act_.ptr(static_cast<size_t>(vdim) * sizeof(uint16_t));
            p_start();
            err.check(coffin_delta_rms_gated_bf16(q_p, k_p, v_p, bt_p, g_p,
                                                  rec_states_[st_idx].ptr(),
                                                  dl.lin_norm->ptr(), z_p, gt_bf16,
                                                  num_v, dk, dv, spec_.rms_eps, st,
                                                  err.buf, CX_ERR_LEN),
                      "delta_rms_gated_bf16");
            p_end(P_DELTA);
            p_start();
            if (use_fuse_gemv_rms && dl.lin_out_proj->n == H &&
                (dl.lin_out_proj->k & 3) == 0 && (H & 3) == 0) {
              err.check(coffin_gemv_nk_i8_bf16x_add_rms(
                            dl.lin_out_proj->w.ptr(), gt_bf16,
                            dl.lin_out_proj->s.ptr(), dl.lin_out_proj->n,
                            dl.lin_out_proj->k, hd_buf, xd, dl.post_ln->ptr(),
                            mid_bf16, cta_ctr_.ptr(), spec_.rms_eps, st,
                            err.buf, CX_ERR_LEN),
                        "gemv_bf16x_add_rms(lin_out)");
              have_fused_post_ln = true;
            } else {
              err.check(coffin_gemv_nk_i8_bf16x(dl.lin_out_proj->w.ptr(), gt_bf16,
                                                dl.lin_out_proj->s.ptr(), dl.lin_out_proj->n,
                                                dl.lin_out_proj->k, hd_buf, st,
                                                err.buf, CX_ERR_LEN),
                        "gemv_bf16x(lin_out)");
            }
            p_end(P_LOUT);
          }
        } else {
          p_start();
          err.check(coffin_delta(q_p, k_p, v_p, bt_p, g_p, rec_states_[st_idx].ptr(),
                                 d_out, nullptr, 0, 0, 1, num_v, dk, dv, st,
                                 err.buf, CX_ERR_LEN),
                    "delta");
          p_end(P_DELTA);
          if (use_bf16x && dl.lin_out_proj->quantized) {
            void* gt_bf16 = bf16_act_.ptr(static_cast<size_t>(vdim) * sizeof(uint16_t));
            p_start();
            err.check(coffin_rms_norm_gated_to_bf16(d_out, dl.lin_norm->ptr(), z_p, gt_bf16,
                                                    num_v, dv, spec_.rms_eps, st,
                                                    err.buf, CX_ERR_LEN),
                      "rms_norm_gated_to_bf16");
            p_end(P_LNGATE);
            p_start();
            err.check(coffin_gemv_nk_i8_bf16x(dl.lin_out_proj->w.ptr(), gt_bf16,
                                              dl.lin_out_proj->s.ptr(), dl.lin_out_proj->n,
                                              dl.lin_out_proj->k, hd_buf, st,
                                              err.buf, CX_ERR_LEN),
                      "gemv_bf16x(lin_out)");
            p_end(P_LOUT);
          } else {
            p_start();
            err.check(coffin_rms_norm_gated(d_out, dl.lin_norm->ptr(), z_p, gt_d,
                                            num_v, dv, spec_.rms_eps, CX_KF32, st,
                                            err.buf, CX_ERR_LEN),
                      "rms_norm_gated");
            p_end(P_LNGATE);
            p_start();
            be_.linear_dev(*dl.lin_out_proj, gt_d, 1, hd_buf, err);
            p_end(P_LOUT);
          }
        }
      } else {
        // 直接从 fused_d 按跨步 fused_dim 读取 qkv/z/b/a，跳过 split_qkvzba_f32（省 4.8 GB/2K prefill）。
        const float* z_strided = static_cast<const float*>(fused_d) + conv_dim;
        const float* b_strided = z_strided + vdim;
        const float* a_strided = b_strided + num_v;
        p_start();
        err.check(coffin_conv1d_silu_seq(dl.conv_w->ptr(), fused_d,
                                         conv_states_[st_idx].ptr(), conv_out_d, total,
                                         conv_dim, fused_dim, st, err.buf, CX_ERR_LEN),
                  "conv1d_silu_seq");
        p_end(P_CONV);
        const bool do_wy = (use_wy_gdn && total >= 256 && dk == 128 && dv == 128 &&
                            be_.cublas().has_strided_batched());
        if (do_wy) {
          constexpr int WY_C = 128;
          constexpr int WY_D = 128;
          const int NC = (total + WY_C - 1) / WY_C;
          const int B = num_v * NC;
          const size_t szD = static_cast<size_t>(B) * WY_C * WY_D * 2;
          const size_t szC = static_cast<size_t>(B) * WY_C * WY_C * 2;
          void* wy_qh = wy_qh_.ptr(szD);
          void* wy_kh = wy_kh_.ptr(szD);
          void* wy_vb = wy_vb_.ptr(szD);
          void* wy_qgh = wy_qgh_.ptr(szD);
          void* wy_wh = wy_wh_.ptr(szD);
          void* wy_uh = wy_uh_.ptr(szD);
          void* wy_oh = wy_oh_.ptr(szD);
          void* wy_us = wy_us_.ptr(static_cast<size_t>(num_v) * WY_C * WY_D * 2);
          void* wy_a = wy_kk_a_.ptr(szC);
          void* wy_qk = wy_qk_.ptr(szC);
          void* wy_aw = wy_aw_.ptr(szC);
          void* wy_t64 = wy_t32_.ptr(static_cast<size_t>(B) * 64 * 64 * 2);
          void* wy_sh = wy_sh_.ptr(static_cast<size_t>(num_v) * WY_D * WY_D * 2);
          void* wy_sall = wy_sall_.ptr(static_cast<size_t>(B) * WY_D * WY_D * 2);
          void* wy_g = wy_g_.ptr(static_cast<size_t>(B) * WY_C * sizeof(float));
          void* wy_gl = wy_gl_.ptr(static_cast<size_t>(B) * sizeof(float));
          void* wy_egl = wy_egl_.ptr(static_cast<size_t>(B) * WY_C * sizeof(float));
          void* wy_bt = wy_beta_.ptr(static_cast<size_t>(B) * WY_C * sizeof(float));
          void* wy_bg = wy_beg_.ptr(static_cast<size_t>(B) * WY_C * sizeof(float));
          p_start();
          err.check(coffin_gdn_wy_load_st_f16(rec_states_[st_idx].ptr(), wy_sh,
                                              num_v * WY_D * WY_D, st, err.buf, CX_ERR_LEN),
                    "gdn_wy_load_st_f16");
          err.check(coffin_gdn_wy_prologue_pack_f16(
                        conv_out_d, b_strided, a_strided,
                        dl.neg_expA->ptr(), dl.dt_bias->ptr(),
                        wy_qh, wy_kh, wy_vb, wy_qgh,
                        wy_g, wy_gl, wy_egl, wy_bt, wy_bg,
                        sl.qscale, total, lrep, num_v, kdim, conv_dim,
                        fused_dim, NC, st, err.buf, CX_ERR_LEN),
                    "gdn_wy_prologue_pack_f16");
          if (be_.cublas().gemm_sb_ex_f16(
                  CX_CUBLAS_OP_T, CX_CUBLAS_OP_N, WY_C, WY_C, WY_D, 1.f,
                  wy_kh, WY_D, WY_C * WY_D,
                  wy_kh, WY_D, WY_C * WY_D,
                  0.f, wy_a, WY_C, WY_C * WY_C, B, be_.device().stream()) != 0 ||
              be_.cublas().gemm_sb_ex_f16(
                  CX_CUBLAS_OP_T, CX_CUBLAS_OP_N, WY_C, WY_C, WY_D, 1.f,
                  wy_kh, WY_D, WY_C * WY_D,
                  wy_qh, WY_D, WY_C * WY_D,
                  0.f, wy_qk, WY_C, WY_C * WY_C, B, be_.device().stream()) != 0) {
            throw corex::CxError("CoreX gdn_wy cublas KK/QK failed");
          }
          err.check(coffin_gdn_wy_mask_inv16_f16(wy_a, wy_qk, wy_bt, wy_g,
                                                 total, num_v, NC, st, err.buf, CX_ERR_LEN),
                    "gdn_wy_mask_inv16_f16");
          err.check(coffin_gdn_wy_merge16_f16(wy_a, num_v, NC, st, err.buf, CX_ERR_LEN),
                    "gdn_wy_merge16_f16");
          const uint16_t* ah_p = static_cast<const uint16_t*>(wy_a);
          uint16_t* ah_mut = static_cast<uint16_t*>(wy_a);
          // Merge 4x 32x32 -> 2x 64x64 (two 64x64 diagonal blocks in 128x128).
          for (int q = 0; q < 2; ++q) {
            const size_t o = static_cast<size_t>(q * 64) * WY_C + static_cast<size_t>(q * 64);
            if (be_.cublas().gemm_sb_ex_f16(
                    CX_CUBLAS_OP_N, CX_CUBLAS_OP_N, 32, 32, 32, -1.f,
                    ah_p + o + 32 * WY_C, WY_C, WY_C * WY_C,
                    ah_p + o + 32 * WY_C + 32, WY_C, WY_C * WY_C,
                    0.f, wy_t64, 32, 32 * 32, B, be_.device().stream()) != 0 ||
                be_.cublas().gemm_sb_ex_f16(
                    CX_CUBLAS_OP_N, CX_CUBLAS_OP_N, 32, 32, 32, 1.f,
                    ah_p + o, WY_C, WY_C * WY_C,
                    wy_t64, 32, 32 * 32,
                    0.f, ah_mut + o + 32 * WY_C, WY_C, WY_C * WY_C, B, be_.device().stream()) != 0) {
              throw corex::CxError("CoreX gdn_wy cublas merge32 failed");
            }
          }
          // Merge 2x 64x64 -> 1x 128x128.
          if (be_.cublas().gemm_sb_ex_f16(
                  CX_CUBLAS_OP_N, CX_CUBLAS_OP_N, 64, 64, 64, -1.f,
                  ah_p + 64 * WY_C, WY_C, WY_C * WY_C,
                  ah_p + 64 * WY_C + 64, WY_C, WY_C * WY_C,
                  0.f, wy_t64, 64, 64 * 64, B, be_.device().stream()) != 0 ||
              be_.cublas().gemm_sb_ex_f16(
                  CX_CUBLAS_OP_N, CX_CUBLAS_OP_N, 64, 64, 64, 1.f,
                  ah_p, WY_C, WY_C * WY_C,
                  wy_t64, 64, 64 * 64,
                  0.f, ah_mut + 64 * WY_C, WY_C, WY_C * WY_C, B, be_.device().stream()) != 0) {
            throw corex::CxError("CoreX gdn_wy cublas merge64 failed");
          }
          err.check(coffin_gdn_wy_scale_a_cols_f16(wy_a, wy_aw, wy_bg,
                                                   num_v, NC, st, err.buf, CX_ERR_LEN),
                    "gdn_wy_scale_a_cols_f16");
          if (be_.cublas().gemm_sb_ex_f16(
                  CX_CUBLAS_OP_N, CX_CUBLAS_OP_N, WY_D, WY_C, WY_C, 1.f,
                  wy_kh, WY_D, WY_C * WY_D,
                  wy_aw, WY_C, WY_C * WY_C,
                  0.f, wy_wh, WY_D, WY_C * WY_D, B, be_.device().stream()) != 0 ||
              be_.cublas().gemm_sb_ex_f16(
                  CX_CUBLAS_OP_N, CX_CUBLAS_OP_N, WY_D, WY_C, WY_C, 1.f,
                  wy_vb, WY_D, WY_C * WY_D,
                  wy_a, WY_C, WY_C * WY_C,
                  0.f, wy_uh, WY_D, WY_C * WY_D, B, be_.device().stream()) != 0) {
            throw corex::CxError("CoreX gdn_wy cublas W/U failed");
          }
          const long long strD = static_cast<long long>(NC) * WY_C * WY_D;
          const long long strS = static_cast<long long>(WY_D) * WY_D;
          const uint16_t* kh_p = static_cast<const uint16_t*>(wy_kh);
          const uint16_t* wh_p = static_cast<const uint16_t*>(wy_wh);
          uint16_t* uh_p = static_cast<uint16_t*>(wy_uh);
          for (int c = 0; c < NC; ++c) {
            const size_t oD = static_cast<size_t>(c) * WY_C * WY_D;
            if (be_.cublas().gemm_sb_ex_f16(
                    CX_CUBLAS_OP_N, CX_CUBLAS_OP_N, WY_D, WY_C, WY_D, -1.f,
                    wy_sh, WY_D, strS,
                    wh_p + oD, WY_D, strD,
                    1.f, uh_p + oD, WY_D, strD,
                    num_v, be_.device().stream()) != 0) {
              throw corex::CxError("CoreX gdn_wy cublas scan U-=SW failed");
            }
            err.check(coffin_gdn_wy_scan_prep_f16(wy_uh, wy_us, wy_sh, wy_sall,
                                                  wy_gl, wy_egl, c, num_v, NC,
                                                  st, err.buf, CX_ERR_LEN),
                      "gdn_wy_scan_prep_f16");
            if (be_.cublas().gemm_sb_ex_f16(
                    CX_CUBLAS_OP_N, CX_CUBLAS_OP_T, WY_D, WY_D, WY_C, 1.f,
                    wy_us, WY_D, static_cast<long long>(WY_C) * WY_D,
                    kh_p + oD, WY_D, strD,
                    1.f, wy_sh, WY_D, strS,
                    num_v, be_.device().stream()) != 0) {
              throw corex::CxError("CoreX gdn_wy cublas scan S+=UK failed");
            }
          }
          err.check(coffin_gdn_wy_store_st_f16(wy_sh, rec_states_[st_idx].ptr(),
                                               num_v * WY_D * WY_D, st, err.buf, CX_ERR_LEN),
                    "gdn_wy_store_st_f16");
          if (be_.cublas().gemm_sb_ex_f16(
                  CX_CUBLAS_OP_N, CX_CUBLAS_OP_N, WY_D, WY_C, WY_D, 1.f,
                  wy_sall, WY_D, WY_D * WY_D,
                  wy_qgh, WY_D, WY_C * WY_D,
                  0.f, wy_oh, WY_D, WY_C * WY_D, B, be_.device().stream()) != 0 ||
              be_.cublas().gemm_sb_ex_f16(
                  CX_CUBLAS_OP_N, CX_CUBLAS_OP_N, WY_D, WY_C, WY_C, 1.f,
                  wy_uh, WY_D, WY_C * WY_D,
                  wy_qk, WY_C, WY_C * WY_C,
                  1.f, wy_oh, WY_D, WY_C * WY_D, B, be_.device().stream()) != 0) {
            throw corex::CxError("CoreX gdn_wy cublas O_inter/O_intra failed");
          }
          p_end(P_DELTA);
          const bool lo_lnq_ok =
              (use_fuse_lnq && dl.lin_out_proj->quantized &&
               be_.cublas().available() && (vdim % 128) == 0 &&
               static_cast<size_t>(vdim + 32) * sizeof(float) <= 48 * 1024);
          if (lo_lnq_ok) {
            void* lo_q = pf_act_q_.ptr(static_cast<size_t>(total) * vdim);
            void* lo_s = pf_act_s_.ptr(static_cast<size_t>(total) * sizeof(float));
            p_start();
            err.check(coffin_rms_norm_gated_oh_f16_quant_i8(
                          wy_oh, dl.lin_norm->ptr(), z_strided, lo_q, lo_s,
                          total, num_v, NC, WY_C, WY_D, fused_dim,
                          spec_.rms_eps, st, err.buf, CX_ERR_LEN),
                      "rms_norm_gated_oh_f16_quant_i8");
            p_end(P_LNGATE);
            p_start();
            if (!be_.linear_dev_prequant(*dl.lin_out_proj, lo_q, lo_s, total, hd_buf, err)) {
              throw corex::CxError("CoreX lin_out_proj prequant failed");
            }
            p_end(P_LOUT);
          } else {
            p_start();
            err.check(coffin_rms_norm_gated_oh_f16(
                          wy_oh, dl.lin_norm->ptr(), z_strided, gt_d,
                          total, num_v, NC, WY_C, WY_D, fused_dim,
                          spec_.rms_eps, st, err.buf, CX_ERR_LEN),
                      "rms_norm_gated_oh_f16");
            p_end(P_LNGATE);
            p_start();
            be_.linear_dev(*dl.lin_out_proj, gt_d, total, hd_buf, err);
            p_end(P_LOUT);
          }
        } else {
          p_start();
          err.check(coffin_delta_prologue_seq_strided(
                        conv_out_d, b_strided, a_strided, dl.neg_expA->ptr(),
                        dl.dt_bias->ptr(), q_p, k_p, v_p, bt_p, g_p,
                        sl.qscale, total, lrep, num_v, dk, dv, kdim,
                        conv_dim, fused_dim, st, err.buf, CX_ERR_LEN),
                    "delta_prologue_seq_strided");
          p_end(P_DPRO);
          p_start();
          // Single-launch fused multi-token delta (eliminates T * 24 kernel launches!).
          err.check(coffin_delta_seq(q_p, k_p, v_p, bt_p, g_p, rec_states_[st_idx].ptr(),
                                     d_out, total, num_v, dk, dv, st,
                                     err.buf, CX_ERR_LEN),
                    "delta_seq");
          p_end(P_DELTA);
          p_start();
          err.check(coffin_rms_norm_gated_strided(d_out, dl.lin_norm->ptr(), z_strided,
                                                  gt_d, total, num_v, dv, fused_dim,
                                                  spec_.rms_eps, st, err.buf, CX_ERR_LEN),
                    "rms_norm_gated_strided");
          p_end(P_LNGATE);
          p_start();
          be_.linear_dev(*dl.lin_out_proj, gt_d, total, hd_buf, err);
          p_end(P_LOUT);
        }
      }
    } else {
      const int qg_n = nh * 2 * hd;
      const int kv_n = nkv * hd;
      const int q_n = nh * hd;
      void* fused_d = fused_.ptr(static_cast<size_t>(total) * (qg_n + 2 * kv_n) * sizeof(float));
      p_start();
      if (in_w4_ok) {
        err.check(coffin_gemv_i4_g128_h2(dl.qkv->w4.ptr(), dl.qkv->w4_gs.ptr(),
                                         nxd_bf16, dl.qkv->n, dl.qkv->k,
                                         fused_d, st, err.buf, CX_ERR_LEN),
                  "gemv_i4(qkv)");
      } else if (total == 1 && use_bf16x && dl.qkv->quantized) {
        err.check(coffin_gemv_nk_i8_bf16x(dl.qkv->w.ptr(), nxd_bf16, dl.qkv->s.ptr(),
                                          dl.qkv->n, dl.qkv->k, fused_d, st,
                                          err.buf, CX_ERR_LEN),
                  "gemv_bf16x(qkv)");
      } else if (in_lnq_ok && be_.linear_dev_prequant(*dl.qkv, pf_q, pf_s,
                                                      total, fused_d, err)) {
        // Done via fused in_ln+quant_i8!
      } else if (total >= 2 && total <= 8) {
        lin_smallm(*dl.qkv, static_cast<const float*>(nxd), total, fused_d, err);
      } else {
        be_.linear_dev(*dl.qkv, nxd, total, fused_d, err);
      }
      p_end(P_QKV);

      void* gt_d = gate_.ptr(static_cast<size_t>(total) * q_n * sizeof(float));
      void* qo_d = q_out_.ptr(static_cast<size_t>(total) * q_n * sizeof(float));
      const float* cos_p = static_cast<const float*>(cos_dev_.ptr()) +
                           static_cast<size_t>(start_pos) * rot;
      const float* sin_p = static_cast<const float*>(sin_dev_.ptr()) +
                           static_cast<size_t>(start_pos) * rot;
      DevKVPool& pool = kv_pools_[sl.pool_idx];

      const bool do_attn_f16_pf = (total > 1 && use_attn_f16 &&
                                   total >= 64 && ctx_len <= 8192 &&
                                   be_.cublas().has_strided_batched());
      const int q_pad = (total + 7) & ~7;
      const int k_pad = (ctx_len + 7) & ~7;
      void* qh_pf = nullptr;
      void* kh_pf = nullptr;
      void* vh_pf = nullptr;
      if (do_attn_f16_pf) {
        qh_pf = attn_qh_.ptr(static_cast<size_t>(nh) * q_pad * hd * 2);
        kh_pf = attn_kh_.ptr(static_cast<size_t>(nkv) * q_pad * hd * 2);
        vh_pf = attn_vh_.ptr(static_cast<size_t>(nkv) * q_pad * hd * 2);
      }

      if (total == 1 && use_fuse_fa) {
        // Fused 7-in-1 prep: split_qg + qk_norm + rope + kv_quant(k/v) + kv_write_paged!
        p_start();
        err.check(coffin_full_attn_prep_decode(
                      fused_d, dl.q_norm->ptr(), dl.k_norm->ptr(), cos_p, sin_p,
                      qo_d, gt_d, pool.k.ptr(), pool.v.ptr(), pool.ks.ptr(),
                      pool.vs.ptr(), req.slot_row[start_pos], nh, nkv, hd, rot,
                      spec_.rms_eps, st, err.buf, CX_ERR_LEN),
                  "full_attn_prep_decode");
        p_end(P_QKNORM);
      } else if (do_attn_f16_pf && use_fuse_fa) {
        // Fused 7-in-1 prefill prep with 8-alignment padding (skips fp32 intermediates).
        p_start();
        err.check(coffin_full_attn_prep_prefill_f16_pad(
                      fused_d, dl.q_norm->ptr(), dl.k_norm->ptr(), cos_p, sin_p,
                      gt_d, qh_pf, kh_pf, vh_pf,
                      pool.k.ptr(), pool.v.ptr(), pool.ks.ptr(), pool.vs.ptr(),
                      cur_slots, total, q_pad, nh, nkv, hd, rot, spec_.rms_eps, st,
                      err.buf, CX_ERR_LEN),
                  "full_attn_prep_prefill_f16_pad");
        p_end(P_QKNORM);
      } else {
        void* qr_d = q_raw_.ptr(static_cast<size_t>(total) * q_n * sizeof(float));
        void* kr_d = k_pro_.ptr(static_cast<size_t>(total) * kv_n * sizeof(float));
        void* vr_d = v_pro_.ptr(static_cast<size_t>(total) * kv_n * sizeof(float));
        p_start();
        err.check(coffin_split_qg_f32(fused_d, qr_d, gt_d, kr_d, vr_d, total, nh, nkv, hd,
                                      st, err.buf, CX_ERR_LEN),
                  "split_qg_f32");
        p_end(P_SPLITQG);
        void* qn_d = qn_.ptr(static_cast<size_t>(total) * q_n * sizeof(float));
        void* kn_d = kn_.ptr(static_cast<size_t>(total) * kv_n * sizeof(float));
        p_start();
        err.check(coffin_rms_norm(qr_d, dl.q_norm->ptr(), qn_d, total * nh, hd, hd,
                                  spec_.rms_eps, CX_KF32, st, err.buf, CX_ERR_LEN),
                  "rms_norm(q)");
        err.check(coffin_rms_norm(kr_d, dl.k_norm->ptr(), kn_d, total * nkv, hd, hd,
                                  spec_.rms_eps, CX_KF32, st, err.buf, CX_ERR_LEN),
                  "rms_norm(k)");
        p_end(P_QKNORM);
        void* ko_d = k_out_.ptr(static_cast<size_t>(total) * kv_n * sizeof(float));
        p_start();
        err.check(coffin_rope_apply(qn_d, kn_d, cos_p, sin_p, qo_d, ko_d, total, nh, nkv,
                                    hd, rot, st, err.buf, CX_ERR_LEN),
                  "rope_apply");
        p_end(P_ROPE);
        void* ki8 = k_i8_.ptr(static_cast<size_t>(total) * kv_n);
        void* vi8 = v_i8_.ptr(static_cast<size_t>(total) * kv_n);
        void* ks = k_s_.ptr(static_cast<size_t>(total) * nkv * sizeof(float));
        void* vs = v_s_.ptr(static_cast<size_t>(total) * nkv * sizeof(float));
        p_start();
        err.check(coffin_kv_quant(ko_d, ki8, ks, total * nkv, hd, hd, CX_KF32, st,
                                  err.buf, CX_ERR_LEN),
                  "kv_quant(k)");
        err.check(coffin_kv_quant(vr_d, vi8, vs, total * nkv, hd, hd, CX_KF32, st,
                                  err.buf, CX_ERR_LEN),
                  "kv_quant(v)");
        p_end(P_KVQ);
        p_start();
        err.check(coffin_kv_write_paged(pool.k.ptr(), pool.v.ptr(), pool.ks.ptr(),
                                        pool.vs.ptr(), ki8, ks, vi8, vs, cur_slots,
                                        total, nkv, hd, st, err.buf, CX_ERR_LEN),
                  "kv_write_paged");
        p_end(P_KVW);
      }

      void* ao_d = attn_out_.ptr(static_cast<size_t>(total) * q_n * sizeof(float));
      bool ao_is_bf16 = false;
      void* ao_bf16 = bf16_act_.ptr(static_cast<size_t>(q_n) * sizeof(uint16_t));
      p_start();
      if (total == 1) {
        if (ctx_len <= 256) {
          if (use_bf16x && dl.o_proj->quantized) {
            err.check(coffin_attn_decode_short_bf16(qo_d, gt_d, pool.k.ptr(), pool.v.ptr(),
                                                    pool.ks.ptr(), pool.vs.ptr(), slots_d.ptr(),
                                                    ao_bf16, ctx_len, nh, nkv, hd, rep,
                                                    spec_.attn_scale, st, err.buf, CX_ERR_LEN),
                      "attn_decode_short_bf16");
            ao_is_bf16 = true;
          } else {
            err.check(coffin_attn_decode_short(qo_d, gt_d, pool.k.ptr(), pool.v.ptr(),
                                               pool.ks.ptr(), pool.vs.ptr(), slots_d.ptr(),
                                               ao_d, ctx_len, nh, nkv, hd, rep,
                                               spec_.attn_scale, st, err.buf, CX_ERR_LEN),
                      "attn_decode_short");
          }
        } else {
          if (rep == 4 && hd <= 256) {
            const int split = std::min(32, std::max(8, (ctx_len + 63) / 64));
            void* pa = part_acc_.ptr(static_cast<size_t>(nh) * split * hd * sizeof(float));
            void* pm = part_ml_.ptr(static_cast<size_t>(nh) * split * 2 * sizeof(float));
            err.check(coffin_attn_decode_gqa4_split(qo_d, pool.k.ptr(), pool.v.ptr(),
                                                    pool.ks.ptr(), pool.vs.ptr(), slots_d.ptr(),
                                                    pa, pm, ctx_len, nh, nkv, hd, split,
                                                    spec_.attn_scale, st, err.buf, CX_ERR_LEN),
                      "attn_decode_gqa4_split");
            err.check(coffin_attn_combine(pa, pm, gt_d, ao_d, nh, hd, split, st,
                                          err.buf, CX_ERR_LEN),
                      "attn_combine");
          } else {
            const int split = pick_attn_split(ctx_len, nh, be_.device().sm_count());
            void* pa = part_acc_.ptr(static_cast<size_t>(nh) * split * hd * sizeof(float));
            void* pm = part_ml_.ptr(static_cast<size_t>(nh) * split * 2 * sizeof(float));
            err.check(coffin_attn_slice_split(qo_d, pool.k.ptr(), pool.v.ptr(),
                                              pool.ks.ptr(), pool.vs.ptr(), slots_d.ptr(),
                                              pa, pm, ctx_len, nh, nkv, hd, rep, split,
                                              spec_.attn_scale, st, err.buf, CX_ERR_LEN),
                      "attn_slice_split");
            err.check(coffin_attn_combine(pa, pm, gt_d, ao_d, nh, hd, split, st,
                                          err.buf, CX_ERR_LEN),
                      "attn_combine");
          }
        }
      } else if (start_pos == 0) {
        if (use_attn_f16 && total >= 64 && total <= 8192 &&
            be_.cublas().has_strided_batched()) {
          // BI-V100 cx4b34 实测: T 对齐到 8 的倍数避开 libcublas FP16 2.4-4.1x 奇数回退!
          void* qh = qh_pf;
          void* kh_buf = kh_pf;
          void* vh_buf = vh_pf;
          void* sc_buf = attn_sc_.ptr(static_cast<size_t>(rep) * q_pad * q_pad * 2);
          void* oh = attn_oh_.ptr(static_cast<size_t>(nh) * q_pad * hd * 2);
          if (!use_fuse_fa) {
            err.check(coffin_attn_prefill_pack_f16(
                          qo_d, pool.k.ptr(), pool.v.ptr(), pool.ks.ptr(),
                          pool.vs.ptr(), cur_slots, qh, kh_buf, vh_buf,
                          total, nh, nkv, hd, st, err.buf, CX_ERR_LEN),
                      "attn_prefill_pack_f16");
          }
          const int m_dim = use_fuse_fa ? q_pad : total;
          const size_t kv_stride_h = static_cast<size_t>(m_dim) * hd * 2;
          const size_t q_stride_kh = static_cast<size_t>(rep) * m_dim * hd * 2;
          for (int kh = 0; kh < nkv; ++kh) {
            const void* kp = static_cast<const uint8_t*>(kh_buf) + kh * kv_stride_h;
            const void* vp = static_cast<const uint8_t*>(vh_buf) + kh * kv_stride_h;
            const void* qp = static_cast<const uint8_t*>(qh) + kh * q_stride_kh;
            void* op = static_cast<uint8_t*>(oh) + kh * q_stride_kh;
            if (be_.cublas().gemm_sb_ex_f16(
                    CX_CUBLAS_OP_T, CX_CUBLAS_OP_N,
                    m_dim, m_dim, hd, spec_.attn_scale,
                    kp, hd, 0,
                    qp, hd, static_cast<long long>(m_dim) * hd,
                    0.f, sc_buf, m_dim, static_cast<long long>(m_dim) * m_dim,
                    rep, be_.device().stream()) != 0) {
              throw corex::CxError("CoreX attn_prefill cublas QK^T failed");
            }
            if (use_fuse_fa) {
              err.check(coffin_softmax_causal_f16_rect_pad(sc_buf, rep, total, m_dim, total,
                                                           m_dim, 0, st, err.buf, CX_ERR_LEN),
                        "softmax_causal_f16_rect_pad");
            } else {
              err.check(coffin_softmax_causal_f16(sc_buf, rep, total, 0, st,
                                                  err.buf, CX_ERR_LEN),
                        "softmax_causal_f16");
            }
            if (be_.cublas().gemm_sb_ex_f16(
                    CX_CUBLAS_OP_N, CX_CUBLAS_OP_N,
                    hd, m_dim, m_dim, 1.f,
                    vp, hd, 0,
                    sc_buf, m_dim, static_cast<long long>(m_dim) * m_dim,
                    0.f, op, hd, static_cast<long long>(m_dim) * hd,
                    rep, be_.device().stream()) != 0) {
              throw corex::CxError("CoreX attn_prefill cublas PV failed");
            }
          }
          if (use_fuse_fa) {
            err.check(coffin_attn_prefill_unpack_gate_f16_pad(oh, gt_d, ao_d, total, m_dim,
                                                              nh, hd, st, err.buf, CX_ERR_LEN),
                      "attn_prefill_unpack_gate_f16_pad");
          } else {
            err.check(coffin_attn_prefill_unpack_gate_f16(oh, gt_d, ao_d, total, nh, hd,
                                                          st, err.buf, CX_ERR_LEN),
                      "attn_prefill_unpack_gate_f16");
          }
        } else if (rep == 4 && hd <= 256) {
          err.check(coffin_attn_prefill_gqa4(qo_d, gt_d, pool.k.ptr(), pool.v.ptr(),
                                             pool.ks.ptr(), pool.vs.ptr(), ao_d, cur_slots,
                                             total, nh, nkv, hd, 0, spec_.attn_scale, st,
                                             err.buf, CX_ERR_LEN),
                    "attn_prefill_gqa4");
        } else {
          err.check(coffin_attn_prefill(qo_d, gt_d, pool.k.ptr(), pool.v.ptr(),
                                        pool.ks.ptr(), pool.vs.ptr(), ao_d, cur_slots,
                                        total, nh, nkv, hd, rep, 0, spec_.attn_scale, st,
                                        err.buf, CX_ERR_LEN),
                    "attn_prefill");
        }
      } else if (do_attn_f16_pf) {
        // Chunked prefill with non-zero prefix: 8-aligned libcublas FP16 StridedBatched
        // over full [0..ctx_len-1] K/V!
        void* qh = qh_pf;
        const int mq_dim = use_fuse_fa ? q_pad : total;
        const int mk_dim = use_fuse_fa ? k_pad : ctx_len;
        void* kall = attn_kall_.ptr(static_cast<size_t>(nkv) * mk_dim * hd * 2);
        void* vall = attn_vall_.ptr(static_cast<size_t>(nkv) * mk_dim * hd * 2);
        void* sc_buf = attn_sc_.ptr(static_cast<size_t>(rep) * mq_dim * mk_dim * 2);
        void* oh = attn_oh_.ptr(static_cast<size_t>(nh) * mq_dim * hd * 2);
        if (!use_fuse_fa) {
          err.check(coffin_attn_prefill_pack_f16(
                        qo_d, pool.k.ptr(), pool.v.ptr(), pool.ks.ptr(),
                        pool.vs.ptr(), cur_slots, qh, kh_pf, vh_pf,
                        total, nh, nkv, hd, st, err.buf, CX_ERR_LEN),
                    "attn_prefill_pack_f16(chunk)");
        }
        if (use_fuse_fa) {
          err.check(coffin_attn_prefill_pack_kv_f16_pad(
                        pool.k.ptr(), pool.v.ptr(), pool.ks.ptr(), pool.vs.ptr(),
                        slots_d.ptr(), kall, vall, ctx_len, mk_dim, nkv, hd,
                        st, err.buf, CX_ERR_LEN),
                    "attn_prefill_pack_kv_f16_pad(chunk)");
        } else {
          err.check(coffin_attn_prefill_pack_kv_f16(
                        pool.k.ptr(), pool.v.ptr(), pool.ks.ptr(), pool.vs.ptr(),
                        slots_d.ptr(), kall, vall, ctx_len, nkv, hd,
                        st, err.buf, CX_ERR_LEN),
                    "attn_prefill_pack_kv_f16(chunk)");
        }
        const size_t kv_stride_h = static_cast<size_t>(mk_dim) * hd * 2;
        const size_t q_stride_kh = static_cast<size_t>(rep) * mq_dim * hd * 2;
        for (int kh = 0; kh < nkv; ++kh) {
          const void* kp = static_cast<const uint8_t*>(kall) + kh * kv_stride_h;
          const void* vp = static_cast<const uint8_t*>(vall) + kh * kv_stride_h;
          const void* qp = static_cast<const uint8_t*>(qh) + kh * q_stride_kh;
          void* op = static_cast<uint8_t*>(oh) + kh * q_stride_kh;
          if (be_.cublas().gemm_sb_ex_f16(
                  CX_CUBLAS_OP_T, CX_CUBLAS_OP_N,
                  mk_dim, mq_dim, hd, spec_.attn_scale,
                  kp, hd, 0,
                  qp, hd, static_cast<long long>(mq_dim) * hd,
                  0.f, sc_buf, mk_dim, static_cast<long long>(mq_dim) * mk_dim,
                  rep, be_.device().stream()) != 0) {
            throw corex::CxError("CoreX attn_prefill(chunk) cublas QK^T failed");
          }
          err.check(coffin_softmax_causal_f16_rect_pad(sc_buf, rep, total, mq_dim, ctx_len,
                                                       mk_dim, start_pos, st, err.buf, CX_ERR_LEN),
                    "softmax_causal_f16_rect_pad(chunk)");
          if (be_.cublas().gemm_sb_ex_f16(
                  CX_CUBLAS_OP_N, CX_CUBLAS_OP_N,
                  hd, mq_dim, mk_dim, 1.f,
                  vp, hd, 0,
                  sc_buf, mk_dim, static_cast<long long>(mq_dim) * mk_dim,
                  0.f, op, hd, static_cast<long long>(mq_dim) * hd,
                  rep, be_.device().stream()) != 0) {
            throw corex::CxError("CoreX attn_prefill(chunk) cublas PV failed");
          }
        }
        if (use_fuse_fa) {
          err.check(coffin_attn_prefill_unpack_gate_f16_pad(oh, gt_d, ao_d, total, mq_dim,
                                                            nh, hd, st, err.buf, CX_ERR_LEN),
                    "attn_prefill_unpack_gate_f16_pad(chunk)");
        } else {
          err.check(coffin_attn_prefill_unpack_gate_f16(oh, gt_d, ao_d, total, nh, hd,
                                                        st, err.buf, CX_ERR_LEN),
                    "attn_prefill_unpack_gate_f16(chunk)");
        }
      } else {
        // Chunked prefill with non-zero prefix: stream each query against [0..start_pos+ti].
        for (int ti = 0; ti < total; ++ti) {
          const float* qt = static_cast<const float*>(qo_d) + static_cast<size_t>(ti) * q_n;
          const float* gt = static_cast<const float*>(gt_d) + static_cast<size_t>(ti) * q_n;
          float* ot = static_cast<float*>(ao_d) + static_cast<size_t>(ti) * q_n;
          const int cur_len = start_pos + ti + 1;
          err.check(coffin_attn_slice(qt, gt, pool.k.ptr(), pool.v.ptr(),
                                      pool.ks.ptr(), pool.vs.ptr(), ot, slots_d.ptr(),
                                      cur_len, nh, nkv, hd, rep, spec_.attn_scale, st,
                                      err.buf, CX_ERR_LEN),
                    "attn_slice(chunk)");
        }
      }
      p_end(P_ATTN);
      p_start();
      if (total == 1 && use_w4_decode && dl.o_proj->w4.ptr() != nullptr) {
        if (ao_is_bf16) {
          err.check(coffin_bf16_to_f16(ao_bf16, mid_bf16, q_n, st, err.buf, CX_ERR_LEN),
                    "bf16_to_f16(o_proj)");
        } else {
          err.check(coffin_f32_to_f16(ao_d, mid_bf16, q_n, st, err.buf, CX_ERR_LEN),
                    "f32_to_f16(o_proj)");
        }
        const bool fus_op = (use_w4_fuse_rms && dl.o_proj->n == H &&
                             dl.gate_up->w4.ptr() != nullptr &&
                             dl.down->w4.ptr() != nullptr);
        if (fus_op) {
          void* post_f16 = bf16_act_.ptr(static_cast<size_t>(std::max(H, static_cast<int>(sl.gate_up->n / 2))) * sizeof(uint16_t));
          err.check(coffin_gemv_i4_g128_h2_add_rms_f16(
                        dl.o_proj->w4.ptr(), dl.o_proj->w4_gs.ptr(),
                        mid_bf16, dl.o_proj->n, dl.o_proj->k,
                        hd_buf, xd, dl.post_ln->ptr(), post_f16,
                        cta_ctr_.ptr(), spec_.rms_eps, st,
                        err.buf, CX_ERR_LEN),
                    "gemv_i4_add_rms_f16(o_proj)");
          mid_bf16 = post_f16;
          have_fused_post_ln = true;
        } else {
          err.check(coffin_gemv_i4_g128_h2(dl.o_proj->w4.ptr(), dl.o_proj->w4_gs.ptr(),
                                           mid_bf16, dl.o_proj->n, dl.o_proj->k,
                                           hd_buf, st, err.buf, CX_ERR_LEN),
                    "gemv_i4(o_proj)");
        }
      } else if (total == 1 && use_bf16x && dl.o_proj->quantized) {
        if (!ao_is_bf16) {
          err.check(coffin_f32_to_bf16(ao_d, ao_bf16, q_n, st, err.buf, CX_ERR_LEN),
                    "f32_to_bf16(o_proj)");
        }
        if (use_fuse_gemv_rms && dl.o_proj->n == H &&
            (dl.o_proj->k & 3) == 0 && (H & 3) == 0) {
          err.check(coffin_gemv_nk_i8_bf16x_add_rms(
                        dl.o_proj->w.ptr(), ao_bf16,
                        dl.o_proj->s.ptr(), dl.o_proj->n,
                        dl.o_proj->k, hd_buf, xd, dl.post_ln->ptr(),
                        mid_bf16, cta_ctr_.ptr(), spec_.rms_eps, st,
                        err.buf, CX_ERR_LEN),
                    "gemv_bf16x_add_rms(o_proj)");
          have_fused_post_ln = true;
        } else {
          err.check(coffin_gemv_nk_i8_bf16x(dl.o_proj->w.ptr(), ao_bf16,
                                            dl.o_proj->s.ptr(), dl.o_proj->n,
                                            dl.o_proj->k, hd_buf, st,
                                            err.buf, CX_ERR_LEN),
                    "gemv_bf16x(o_proj)");
        }
      } else if (total >= 2 && total <= 8) {
        lin_smallm(*dl.o_proj, static_cast<const float*>(ao_d), total, hd_buf, err);
      } else {
        be_.linear_dev(*dl.o_proj, ao_d, total, hd_buf, err);
      }
      p_end(P_OPROJ);
    }

    if (dl.is_moe) {
      p_start();
      err.check(coffin_add_rms_norm(hd_buf, xd, dl.post_ln->ptr(), mid, total, H, H,
                                    spec_.rms_eps, CX_KF32, st, err.buf, CX_ERR_LEN),
                "add_rms_norm(moe post_ln)");
      p_end(P_POSTLN);
      p_start();
      run_moe_block(dl.moe, total, static_cast<const float*>(mid), mod, err);
      p_end(P_MOE);
      have_fused_post_ln = false;
      have_fused_in_ln = false;
      continue;
    }

    // Fused residual add + post_attention_layernorm -> bf16 (decode) or int8 (prefill W8A8).
    const int I = static_cast<int>(sl.gate_up->n / 2);
    if (!(total == 1 && use_bf16x && have_fused_post_ln)) {
      mid_bf16 = bf16_act_.ptr(static_cast<size_t>(std::max(H, I)) * sizeof(uint16_t));
    }
    const bool post_lnq_ok =
        (total > 8 && use_fuse_lnq && use_fuse_gu_pf &&
         dl.gate_up->quantized && dl.down->quantized &&
         be_.cublas().available() && (H % 128) == 0 && (I % 128) == 0 &&
         dl.gate_up->n <= CX_LIB_MAX_N && dl.down->n <= CX_LIB_MAX_N &&
         dl.down->k == I &&
         static_cast<size_t>(std::max(H + 32, I)) * sizeof(float) <= 48 * 1024);
    const bool mlp_gu_w4_ok = (total == 1 && use_w4_decode &&
                               dl.gate_up->w4.ptr() != nullptr);
    const bool mlp_dn_w4_ok = (total == 1 && use_w4_decode &&
                               dl.down->w4.ptr() != nullptr);
    if (!(total == 1 && use_bf16x && have_fused_post_ln)) {
      p_start();
      if (mlp_gu_w4_ok) {
        err.check(coffin_add_rms_norm_to_f16(hd_buf, xd, dl.post_ln->ptr(), mid_bf16, 1, H,
                                             H, spec_.rms_eps, st, err.buf, CX_ERR_LEN),
                  "add_rms_norm_to_f16(post_ln)");
      } else if (total == 1 && use_bf16x) {
        err.check(coffin_add_rms_norm_to_bf16(hd_buf, xd, dl.post_ln->ptr(), mid_bf16, 1, H,
                                              H, spec_.rms_eps, st, err.buf, CX_ERR_LEN),
                  "add_rms_norm_to_bf16(post_ln)");
      } else if (post_lnq_ok) {
        pf_q = pf_act_q_.ptr(static_cast<size_t>(total) * H);
        pf_s = pf_act_s_.ptr(static_cast<size_t>(total) * sizeof(float));
        err.check(coffin_add_rms_norm_quant_i8(hd_buf, xd, dl.post_ln->ptr(), pf_q, pf_s,
                                               total, H, H, spec_.rms_eps, st,
                                               err.buf, CX_ERR_LEN),
                  "add_rms_norm_quant_i8(post_ln)");
      } else {
        err.check(coffin_add_rms_norm(hd_buf, xd, dl.post_ln->ptr(), mid, total, H, H,
                                      spec_.rms_eps, CX_KF32, st, err.buf, CX_ERR_LEN),
                  "add_rms_norm(post_ln)");
      }
      p_end(P_POSTLN);
    }

    // Prefill MLP 融合：gate_up W8A8 -> w8a8_gu_silu_quant_i8 -> down W8A8。
    if (post_lnq_ok) {
      p_start();
      const bool ok_pf = be_.linear_dev_gu_down_prefill_prequant(
          *dl.gate_up, *dl.down, pf_q, pf_s, total, mod, pf_down_q_, pf_down_s_, err);
      p_end(P_GU);
      if (ok_pf) continue;
      throw corex::CxError("CoreX linear_dev_gu_down_prefill_prequant failed");
    }
    if (total > 8 && use_fuse_gu_pf) {
      p_start();
      const bool ok_pf = be_.linear_dev_gu_down_prefill(
          *dl.gate_up, *dl.down, mid, total, mod, pf_down_q_, pf_down_s_, err);
      p_end(P_GU);
      if (ok_pf) continue;
    }

    // ATG 4-bit dyadic fused MLP: gate_up+silu->fp16/bf16 + down (W4 or INT8 decoupled).
    if (mlp_gu_w4_ok && mlp_dn_w4_ok) {
      void* act_f16 = qkv_s_.ptr(static_cast<size_t>(I) * sizeof(uint16_t));
      p_start();
      if (use_w4_gu_tpr128) {
        err.check(coffin_gemv_gu_silu_i4_h2_tpr128(dl.gate_up->w4.ptr(), dl.gate_up->w4_gs.ptr(),
                                                   mid_bf16, I, dl.gate_up->k, act_f16, st,
                                                   err.buf, CX_ERR_LEN),
                  "gemv_gu_silu_i4_h2_tpr128");
      } else {
        err.check(coffin_gemv_gu_silu_i4_h2(dl.gate_up->w4.ptr(), dl.gate_up->w4_gs.ptr(),
                                            mid_bf16, I, dl.gate_up->k, act_f16, st,
                                            err.buf, CX_ERR_LEN),
                  "gemv_gu_silu_i4_h2");
      }
      p_end(P_GU);
      p_start();
      const bool next_w4_ok =
          (li + 1 < n_layers)
              ? ((layers_[li + 1].is_linear ? layers_[li + 1].qkvzb_a : layers_[li + 1].qkv)->w4.ptr() != nullptr)
              : (lm_head_w_->w4.ptr() != nullptr);
      const bool fus_dn = (use_w4_fuse_rms && dl.down->n == H && next_w4_ok);
      if (fus_dn) {
        const void* next_norm = (li + 1 < n_layers) ? layers_[li + 1].in_ln->ptr()
                                                    : final_norm_->ptr();
        void* next_f16 = bf16_act_.ptr(static_cast<size_t>(H) * sizeof(uint16_t));
        err.check(coffin_gemv_i4_g128_h2_add_rms_f16(
                      dl.down->w4.ptr(), dl.down->w4_gs.ptr(),
                      act_f16, dl.down->n, dl.down->k, mod, xd, next_norm,
                      next_f16, cta_ctr_.ptr(), spec_.rms_eps, st,
                      err.buf, CX_ERR_LEN),
                  "gemv_i4_add_rms_f16(down)");
        have_fused_in_ln = true;
      } else {
        err.check(coffin_gemv_i4_g128_h2(dl.down->w4.ptr(), dl.down->w4_gs.ptr(),
                                         act_f16, dl.down->n, dl.down->k, mod, st,
                                         err.buf, CX_ERR_LEN),
                  "gemv_i4(down)");
      }
      p_end(P_DOWN);
    } else if (mlp_gu_w4_ok && dl.down->quantized) {
      // Decoupled mixed-precision: W4 gate_up+silu->bf16 -> INT8 down (zero extra kernel!).
      void* act_bf16 = qkv_s_.ptr(static_cast<size_t>(I) * sizeof(uint16_t));
      p_start();
      err.check(coffin_gemv_gu_silu_i4_h2_bf16(dl.gate_up->w4.ptr(), dl.gate_up->w4_gs.ptr(),
                                               mid_bf16, I, dl.gate_up->k, act_bf16, st,
                                               err.buf, CX_ERR_LEN),
                "gemv_gu_silu_i4_h2_bf16");
      p_end(P_GU);
      p_start();
      err.check(coffin_gemv_nk_i8_bf16x(dl.down->w.ptr(), act_bf16, dl.down->s.ptr(),
                                        dl.down->n, dl.down->k, mod, st,
                                        err.buf, CX_ERR_LEN),
                "gemv_bf16x(down_i8)");
      p_end(P_DOWN);
    } else if (total == 1 && use_bf16x && use_fuse_gu_tpr &&
        dl.gate_up->quantized && dl.down->quantized &&
        (dl.gate_up->k & 3) == 0 && (dl.down->k & 3) == 0 &&
        (reinterpret_cast<uintptr_t>(mid_bf16) & 7u) == 0) {
      void* act_bf16 = qkv_s_.ptr(static_cast<size_t>(I) * sizeof(uint16_t));
      p_start();
      err.check(coffin_gemv_gu_silu_tpr_bf16x(dl.gate_up->w.ptr(), mid_bf16,
                                              dl.gate_up->s.ptr(), I, dl.gate_up->k,
                                              act_bf16, st, err.buf, CX_ERR_LEN),
                "gemv_gu_silu_tpr_bf16x");
      p_end(P_GU);
      p_start();
      if (use_fuse_gemv_rms && dl.down->n == H &&
          (li + 1 < n_layers || lm_head_w_->quantized)) {
        const void* next_norm = (li + 1 < n_layers) ? layers_[li + 1].in_ln->ptr()
                                                    : final_norm_->ptr();
        void* next_bf16 = bf16_act_.ptr(static_cast<size_t>(H) * sizeof(uint16_t));
        err.check(coffin_gemv_nk_i8_bf16x_add_rms(
                      dl.down->w.ptr(), act_bf16, dl.down->s.ptr(),
                      dl.down->n, dl.down->k, mod, xd, next_norm,
                      next_bf16, cta_ctr_.ptr(), spec_.rms_eps, st,
                      err.buf, CX_ERR_LEN),
                  "gemv_bf16x_add_rms(down)");
        have_fused_in_ln = true;
      } else {
        err.check(coffin_gemv_nk_i8_bf16x(dl.down->w.ptr(), act_bf16, dl.down->s.ptr(),
                                          dl.down->n, dl.down->k, mod, st,
                                          err.buf, CX_ERR_LEN),
                  "gemv_bf16x(down)");
      }
      p_end(P_DOWN);
    } else if (total == 1 && use_bf16x && use_intlv_gu && dl.gu_intlv_w.ptr() != nullptr &&
               dl.down->quantized) {
      void* act_bf16 = qkv_s_.ptr(static_cast<size_t>(I) * sizeof(uint16_t));
      p_start();
      err.check(coffin_gemv_gu_silu_intlv_bf16x(dl.gu_intlv_w.ptr(), mid_bf16,
                                                dl.gu_intlv_s.ptr(), I, dl.gate_up->k,
                                                act_bf16, st, err.buf, CX_ERR_LEN),
                "gemv_gu_silu_intlv_bf16x");
      p_end(P_GU);
      p_start();
      err.check(coffin_gemv_nk_i8_bf16x(dl.down->w.ptr(), act_bf16, dl.down->s.ptr(),
                                        dl.down->n, dl.down->k, mod, st,
                                        err.buf, CX_ERR_LEN),
                "gemv_bf16x(down)");
      p_end(P_DOWN);
    } else if (total == 1 && use_bf16x && use_fuse_gu &&
               dl.gate_up->quantized && dl.down->quantized) {
      void* act_bf16 = qkv_s_.ptr(static_cast<size_t>(I) * sizeof(uint16_t));
      p_start();
      err.check(coffin_gemv_gu_silu_bf16x(dl.gate_up->w.ptr(), mid_bf16,
                                          dl.gate_up->s.ptr(), I, dl.gate_up->k,
                                          act_bf16, st, err.buf, CX_ERR_LEN),
                "gemv_gu_silu_bf16x");
      p_end(P_GU);
      p_start();
      err.check(coffin_gemv_nk_i8_bf16x(dl.down->w.ptr(), act_bf16, dl.down->s.ptr(),
                                        dl.down->n, dl.down->k, mod, st,
                                        err.buf, CX_ERR_LEN),
                "gemv_bf16x(down)");
      p_end(P_DOWN);
    } else {
      void* gu_d = gu_buf_.ptr(static_cast<size_t>(total) * 2 * I * sizeof(float));
      p_start();
      if (total == 1 && use_bf16x && dl.gate_up->quantized) {
        err.check(coffin_gemv_nk_i8_bf16x(dl.gate_up->w.ptr(), mid_bf16,
                                          dl.gate_up->s.ptr(), dl.gate_up->n,
                                          dl.gate_up->k, gu_d, st,
                                          err.buf, CX_ERR_LEN),
                  "gemv_bf16x(gate_up)");
      } else {
        be_.linear_dev(*dl.gate_up, mid, total, gu_d, err);
      }
      p_end(P_GU);
      if (total == 1) {
        float* gate_p = static_cast<float*>(gu_d);
        float* up_p = gate_p + I;
        if (use_bf16x && dl.down->quantized) {
          void* act_bf16 = qkv_s_.ptr(static_cast<size_t>(I) * sizeof(uint16_t));
          p_start();
          err.check(coffin_silu_mul_to_bf16(gate_p, up_p, act_bf16, I, st,
                                            err.buf, CX_ERR_LEN),
                    "silu_mul_to_bf16");
          p_end(P_SILU);
          p_start();
          err.check(coffin_gemv_nk_i8_bf16x(dl.down->w.ptr(), act_bf16,
                                            dl.down->s.ptr(), dl.down->n,
                                            dl.down->k, mod, st,
                                            err.buf, CX_ERR_LEN),
                    "gemv_bf16x(down)");
          p_end(P_DOWN);
        } else {
          p_start();
          err.check(coffin_silu_mul(gate_p, up_p, up_p, 1, I, I, I, I, CX_KF32, st,
                                    err.buf, CX_ERR_LEN),
                    "silu_mul");
          p_end(P_SILU);
          p_start();
          be_.linear_dev(*dl.down, up_p, 1, mod, err);
          p_end(P_DOWN);
        }
      } else {
        // Strided silu_mul across all `total` rows -> compact [total, I] in qkv_s_!
        void* act_d = qkv_s_.ptr(static_cast<size_t>(total) * I * sizeof(float));
        float* gate_p = static_cast<float*>(gu_d);
        float* up_p = gate_p + I;
        err.check(coffin_silu_mul(gate_p, up_p, act_d, total, I, 2 * I, 2 * I, I, CX_KF32,
                                  st, err.buf, CX_ERR_LEN),
                  "silu_mul(prefill)");
        be_.linear_dev(*dl.down, act_d, total, mod, err);
      }
    }
  }

  // Final residual add + final RMSNorm (skipped if last layer's down already fused it!).
  const bool lm_w4_ok = (keep == 1 && total == 1 && use_w4_decode &&
                         lm_head_w_->w4.ptr() != nullptr);
  void* fn_bf16 = bf16_act_.ptr(static_cast<size_t>(H) * sizeof(uint16_t));
  if (!(total == 1 && use_bf16x && lm_head_w_->quantized && have_fused_in_ln)) {
    p_start();
    if (lm_w4_ok) {
      err.check(coffin_add_rms_norm_to_f16(mod, xd, final_norm_->ptr(), fn_bf16, 1, H, H,
                                           spec_.rms_eps, st, err.buf, CX_ERR_LEN),
                "add_rms_norm_to_f16(final)");
    } else if (total == 1 && use_bf16x && lm_head_w_->quantized) {
      err.check(coffin_add_rms_norm_to_bf16(mod, xd, final_norm_->ptr(), fn_bf16, 1, H, H,
                                            spec_.rms_eps, st, err.buf, CX_ERR_LEN),
                "add_rms_norm_to_bf16(final)");
    } else {
      err.check(coffin_add_rms_norm(mod, xd, final_norm_->ptr(), nxd, total, H, H,
                                    spec_.rms_eps, CX_KF32, st, err.buf, CX_ERR_LEN),
                "add_rms_norm(final)");
    }
    p_end(P_FINLN);
  }

  // Mark newly written KV slots as resident on device.
  for (int i = 0; i < total; ++i) {
    const int s = req.slot_row[start_pos + i];
    if (s >= 0 && s < static_cast<int>(slot_resident_.size())) slot_resident_[s] = 1;
  }

  // lm_head ONLY on the last `keep` rows (huge savings on prefill!).
  const int off_rows = total - keep;
  const float* h_last = static_cast<const float*>(nxd) + static_cast<size_t>(off_rows) * H;
  const size_t logits_bytes = static_cast<size_t>(keep) * V * sizeof(float);
  void* ld = logits_dev_.ptr(logits_bytes);
  p_start();
  if (lm_w4_ok) {
    err.check(coffin_gemv_i4_g128_h2(lm_head_w_->w4.ptr(), lm_head_w_->w4_gs.ptr(),
                                     fn_bf16, lm_head_w_->n, lm_head_w_->k, ld, st,
                                     err.buf, CX_ERR_LEN),
              "gemv_i4(lm_head)");
  } else if (keep == 1 && total == 1 && use_bf16x && lm_head_w_->quantized) {
    err.check(coffin_gemv_nk_i8_bf16x(lm_head_w_->w.ptr(), fn_bf16, lm_head_w_->s.ptr(),
                                      lm_head_w_->n, lm_head_w_->k, ld, st,
                                      err.buf, CX_ERR_LEN),
              "gemv_bf16x(lm_head)");
  } else if (keep >= 2 && keep <= 8) {
    lin_smallm(*lm_head_w_, h_last, keep, ld, err);
  } else {
    be_.linear_dev(*lm_head_w_, h_last, keep, ld, err);
  }
  p_end(P_LMHEAD);

  VerifyResult res;
  res.logits.resize(static_cast<size_t>(keep));
  float* ldst = (keep == 1) ? static_cast<float*>(logits_pin_.ptr()) : nullptr;
  std::vector<float> logits_flat;
  if (ldst == nullptr) {
    logits_flat.resize(static_cast<size_t>(keep) * V);
    ldst = logits_flat.data();
  }
  p_start();
  detail::cudaMemcpyAsync(ldst, ld, logits_bytes,
                          CX_MEMCPY_DEVICE_TO_HOST, be_.device().stream());
  std::vector<float> hidden_flat;
  if (want_hidden) {
    hidden_flat.resize(static_cast<size_t>(total) * H);
    detail::cudaMemcpyAsync(hidden_flat.data(), xd, x_bytes,
                            CX_MEMCPY_DEVICE_TO_HOST, be_.device().stream());
  }
  if (has_mtp_dev_ && mtp_prefill_ok_ && start_pos == mtp_prefill_next_pos_ &&
      ctx_len <= spec_.max_seq) {
    mtp_prefill_append(total, start_pos, static_cast<const float*>(xd),
                       static_cast<const int32_t*>(tok_d.ptr()), err);
  }
  // SINGLE synchronization per forward step!
  if (hostprof_on) h_pre_t0 = std::chrono::steady_clock::now();
  be_.device().synchronize();
  if (hostprof_on) {
    const auto now = std::chrono::steady_clock::now();
    h_pre_sync_acc += std::chrono::duration<double, std::milli>(h_pre_t0 - h_t0).count();
    h_sync_wait_acc += std::chrono::duration<double, std::milli>(now - h_pre_t0).count();
    ++h_steps;
    if (h_steps == 16 || h_steps == 31 || (total > 1 && h_steps < 40)) {
      double tot = 0.0;
      for (int i = 0; i < P_COUNT; ++i) tot += h_acc[i];
      std::fprintf(stderr, "[hostprof] T=%d steps=%d sum_stage_host=%.2f ms pre_sync_span=%.2f ms sync_wait=%.2f ms\n",
                   total, h_steps, tot / h_steps, h_pre_sync_acc / h_steps, h_sync_wait_acc / h_steps);
      for (int i = 0; i < P_COUNT; ++i) {
        if (h_acc[i] > 0.05) std::fprintf(stderr, "  %-10s %7.3f ms\n", kProfNames[i], h_acc[i] / h_steps);
      }
      std::fflush(stderr);
      if (total > 1 || h_steps >= 31) {
        for (int i = 0; i < P_COUNT; ++i) h_acc[i] = 0.0;
        h_pre_sync_acc = 0.0; h_sync_wait_acc = 0.0; h_steps = 0;
      }
    }
  }
  p_end(P_D2H);

  if (do_prof) {
    ++p_steps;
      const bool print_now = (total > 8) || (prof_t_target > 0 && total == prof_t_target) || (p_steps == 16 || p_steps == 31);
    if (print_now) {
      double tot = 0.0;
      for (int i = 0; i < P_COUNT; ++i) tot += p_acc[i];
      std::fprintf(stderr, "\n[prof%s] T=%d steps=%d avg: total=%.3f ms (%.2f tok/s)\n",
                   (total > 8 ? "_pf" : ""), total, p_steps,
                   tot / p_steps,
                   (total > 8 ? total : 1) * p_steps * 1000.0 / tot);
      for (int i = 0; i < P_COUNT; ++i) {
        if (p_acc[i] <= 0.0) continue;
        std::fprintf(stderr, "  %-10s %7.3f ms (%5.1f%%)\n",
                     kProfNames[i], p_acc[i] / p_steps, 100.0 * p_acc[i] / tot);
      }
      if (total > 8) {
        CorexBackend::dump_gemm_prof(total);
        CorexBackend::reset_gemm_prof();
      }
      std::fflush(stderr);
    }
    if (total > 8) {
      for (int i = 0; i < P_COUNT; ++i) p_acc[i] = 0.0;
      p_steps = 0;
    }
    detail::cudaEventDestroy(ev_a);
    detail::cudaEventDestroy(ev_b);
  }

  for (int i = 0; i < keep; ++i) {
    res.logits[static_cast<size_t>(i)].assign(
        ldst + static_cast<size_t>(i) * V,
        ldst + static_cast<size_t>(i + 1) * V);
  }
  if (want_hidden) {
    res.hidden.resize(static_cast<size_t>(total));
    for (int i = 0; i < total; ++i) {
      res.hidden[static_cast<size_t>(i)].assign(
          hidden_flat.begin() + static_cast<size_t>(i) * H,
          hidden_flat.begin() + static_cast<size_t>(i + 1) * H);
    }
  }
  return res;
}

// Multi-GPU TP All-Reduce Bus (single-process peer DMA / BF16 / host)

enum class TpCommMode { Auto, PeerF32, PeerBF16, RingBF16, NcclBF16, HostPinned };

struct TpSpinBarrier {
  std::atomic<int> count{0};
  std::atomic<int> gen{0};
  void wait(int n) {
    if (n <= 1) return;
    int g = gen.load(std::memory_order_acquire);
    if (count.fetch_add(1, std::memory_order_acq_rel) == n - 1) {
      count.store(0, std::memory_order_relaxed);
      gen.store(g + 1, std::memory_order_release);
    } else {
      while (gen.load(std::memory_order_acquire) == g) {
#if defined(__x86_64__)
        __builtin_ia32_pause();
#endif
      }
    }
  }
};

struct TpAllReduceBus {
  static constexpr int MAX_W = 4;
  int world = 1;
  int devs[MAX_W] = {0, 1, 2, 3};
  TpCommMode mode = TpCommMode::PeerF32;
  bool all_p2p = false;

  // Per-rank staging buffers (allocated on each rank's device lazily, grow-only)
  void* send_ptrs[MAX_W][2] = {{nullptr}};
  corex::CxDeviceBuffer bf16_send[MAX_W][2];
  corex::CxDeviceBuffer bf16_out[MAX_W];
  corex::CxDeviceBuffer peer_recv[MAX_W][MAX_W];
  corex::CxPinnedBuffer host_in[MAX_W];
  std::vector<float> host_sum;
  corex::CxPinnedBuffer decode_sum;
  static constexpr int kDecodeWidth = 2048;
  corex::CxPinnedBuffer mapped_host[MAX_W];
  // [reading device][contributing rank], always a local mapping of host memory.
  float* mapped_device[MAX_W][MAX_W] = {};
  bool mapped_decode = false;
  int decode_vocab = 0;  // nonzero when all ranks see the same decode residual
  CXevent ev_ready[MAX_W][2] = {{nullptr}};
  CXevent ev_done[MAX_W][2] = {{nullptr}};
  uint64_t step_seq[MAX_W] = {0};
  std::mutex alloc_mu;

  // Dynamic NCCL loader (libnccl.so.2 on CoreX 3.2.1; zero hard link dependency!)
  using NcclInitAllFn = int (*)(void**, int, const int*);
  using NcclAllReduceFn = int (*)(const void*, void*, size_t, int, int, void*, void*);
  using NcclDestroyFn = int (*)(void*);
  void* nccl_lib = nullptr;
  NcclInitAllFn nccl_init_all = nullptr;
  NcclAllReduceFn nccl_all_reduce = nullptr;
  NcclDestroyFn nccl_destroy = nullptr;
  void* nccl_comms[MAX_W] = {nullptr};
  bool nccl_ok = false;
  static constexpr int CX_NCCL_BF16 = 9;
  static constexpr int CX_NCCL_SUM = 0;

  TpSpinBarrier b1, b2;

  ~TpAllReduceBus() {
    if (nccl_ok && nccl_destroy) {
      for (int r = 0; r < world; ++r) {
        corex::detail::cudaSetDevice(devs[r]);
        corex::detail::cudaDeviceSynchronize();
        if (nccl_comms[r]) { nccl_destroy(nccl_comms[r]); nccl_comms[r] = nullptr; }
      }
    }
    // Intentionally do not dlclose libnccl.so: CoreX runtime/NCCL registers process-exit hooks.
    nccl_lib = nullptr;
    for (int r = 0; r < world; ++r) {
      corex::detail::cudaSetDevice(devs[r]);
      for (int p = 0; p < 2; ++p) {
        if (ev_ready[r][p]) { corex::detail::cudaEventDestroy(ev_ready[r][p]); ev_ready[r][p] = nullptr; }
        if (ev_done[r][p]) { corex::detail::cudaEventDestroy(ev_done[r][p]); ev_done[r][p] = nullptr; }
      }
    }
  }

  void try_init_nccl() {
    const char* paths[] = {"/usr/local/corex/lib64/libnccl.so.2",
                           "/usr/local/corex/lib64/libnccl.so",
                           "libnccl.so.2", "libnccl.so", nullptr};
    for (int i = 0; paths[i]; ++i) {
      void* h = dlopen(paths[i], RTLD_LAZY | RTLD_LOCAL);
      if (!h) continue;
      auto f_init = reinterpret_cast<NcclInitAllFn>(dlsym(h, "ncclCommInitAll"));
      auto f_ar = reinterpret_cast<NcclAllReduceFn>(dlsym(h, "ncclAllReduce"));
      auto f_ds = reinterpret_cast<NcclDestroyFn>(dlsym(h, "ncclCommDestroy"));
      if (f_init && f_ar && f_ds && f_init(nccl_comms, world, devs) == 0) {
        nccl_lib = h;
        nccl_init_all = f_init;
        nccl_all_reduce = f_ar;
        nccl_destroy = f_ds;
        nccl_ok = true;
        return;
      }
      dlclose(h);
    }
  }

  static TpCommMode parse_mode(bool p2p_ok, bool has_nccl) {
    const char* env = std::getenv("COFFIN_CX_Q4_TP_COMM");
    if (env && *env) {
      if (std::strcmp(env, "nccl_bf16") == 0 || std::strcmp(env, "nccl") == 0) {
        return has_nccl ? TpCommMode::NcclBF16
               : (p2p_ok ? TpCommMode::RingBF16 : TpCommMode::HostPinned);
      }
      if (std::strcmp(env, "ring_bf16") == 0 || std::strcmp(env, "ring") == 0) {
        return p2p_ok ? TpCommMode::RingBF16 : TpCommMode::HostPinned;
      }
      if (std::strcmp(env, "peer_bf16") == 0 || std::strcmp(env, "bf16") == 0) {
        return p2p_ok ? TpCommMode::PeerBF16 : TpCommMode::HostPinned;
      }
      if (std::strcmp(env, "host") == 0) return TpCommMode::HostPinned;
      if (std::strcmp(env, "peer") == 0 || std::strcmp(env, "f32") == 0) {
        return p2p_ok ? TpCommMode::PeerF32 : TpCommMode::HostPinned;
      }
    }
    return (p2p_ok || has_nccl) ? TpCommMode::Auto : TpCommMode::HostPinned;
  }

  void init(int w, const int* dev_ids) {
    world = w;
    for (int r = 0; r < world; ++r) devs[r] = dev_ids[r];
    all_p2p = true;
    for (int i = 0; i < world; ++i) {
      for (int j = 0; j < world; ++j) {
        if (i == j) continue;
        int can = 0;
        if (corex::detail::cudaDeviceCanAccessPeer(&can, devs[i], devs[j]) != 0 || !can) {
          all_p2p = false;
        }
      }
    }
    if (all_p2p) {
      for (int i = 0; i < world; ++i) {
        corex::detail::cudaSetDevice(devs[i]);
        for (int j = 0; j < world; ++j) {
          if (i == j) continue;
          int pe = corex::detail::cudaDeviceEnablePeerAccess(devs[j], 0);
          if (pe != 0 && pe != 704) all_p2p = false;
        }
      }
    }
    for (int r = 0; r < world; ++r) {
      corex::detail::cudaSetDevice(devs[r]);
      step_seq[r] = 0;
      for (int p = 0; p < 2; ++p) {
        corex::checkCx(corex::detail::cudaEventCreateWithFlags(&ev_ready[r][p], 2u), "tp ev_ready");
        corex::checkCx(corex::detail::cudaEventCreateWithFlags(&ev_done[r][p], 2u), "tp ev_done");
      }
    }
    // Load NCCL when world >= 4 (best for large T > 1024 on shared PCIe switch!) or explicitly requested.
    const char* env_c = std::getenv("COFFIN_CX_Q4_TP_COMM");
    const bool want_nccl = (world >= 4) || (env_c && std::strstr(env_c, "nccl") != nullptr);
    if (want_nccl) try_init_nccl();
    mode = parse_mode(all_p2p, nccl_ok);
    std::fprintf(stderr, "[tp%d] init world=%d all_p2p=%d nccl=%d comm=%s\n",
                 world, world, all_p2p ? 1 : 0, nccl_ok ? 1 : 0,
                 mode == TpCommMode::Auto ? (world >= 4 ? "auto(host/ring_bf16/nccl_bf16)" : "auto(host/peer_bf16)")
                 : mode == TpCommMode::NcclBF16 ? "nccl_bf16"
                 : mode == TpCommMode::RingBF16 ? "ring_bf16"
                 : mode == TpCommMode::PeerBF16 ? "peer_bf16"
                 : mode == TpCommMode::PeerF32 ? "peer_f32" : "host");
    std::fflush(stderr);
  }

  // Expose two FP32 host rows per rank to every local device. CoreX does
  // not support passing a raw device address to a kernel on another GPU.
  void init_mapped_decode() {
    constexpr int kCanMapHostMemory = 19;  // cudaDevAttrCanMapHostMemory
    for (int r = 0; r < world; ++r) {
      int can_map = 0;
      if (corex::detail::cudaDeviceGetAttribute(&can_map, kCanMapHostMemory, devs[r]) || !can_map)
        return;
    }
    for (int r = 0; r < world; ++r) {
      corex::checkCx(corex::detail::cudaSetDevice(devs[r]), "tp map device");
      mapped_host[r] = corex::CxPinnedBuffer(2 * kDecodeWidth * sizeof(float),
          corex::CX_HOST_ALLOC_MAPPED | corex::CX_HOST_ALLOC_PORTABLE);
    }
    for (int r = 0; r < world; ++r) {
      corex::checkCx(corex::detail::cudaSetDevice(devs[r]), "tp map reader");
      for (int i = 0; i < world; ++i) {
        void* dev = nullptr;
        corex::checkCx(corex::detail::cudaHostGetDevicePointer(&dev, mapped_host[i].ptr(), 0),
                       "tp map host buffer");
        mapped_device[r][i] = static_cast<float*>(dev);
      }
    }
    mapped_decode = true;
  }

  // Use alternating slots for attention and MLP. The next phase cannot
  // finish its waits until every rank has queued its previous read. This
  // orders reuse of both the row and the event two phases later.
  void reduce_mapped(int rank, int phase, void* out, corex::CXstream st, CxErrBuf& err) {
    corex::checkCx(corex::detail::cudaEventRecord(ev_ready[rank][phase], st), "tp record partial");
    b1.wait(world);
    const float* parts[MAX_W] = {};
    for (int i = 0; i < world; ++i) {
      if (rank != i)
        corex::checkCx(corex::detail::cudaStreamWaitEvent(st, ev_ready[i][phase], 0), "tp wait partial");
      parts[i] = mapped_device[rank][i] + phase * kDecodeWidth;
    }
    err.check(coffin_tp_add_f32(parts[0], parts[1], parts[2], parts[3], out, kDecodeWidth,
                                world, st, err.buf, CX_ERR_LEN), "tp mapped sum");
  }

  void ensure_rank_bufs(int rank, size_t n_elems, TpCommMode eff) {
    corex::detail::cudaSetDevice(devs[rank]);
    if (eff == TpCommMode::PeerF32) {
      const size_t bytes = n_elems * sizeof(float);
      for (int k = 0; k < world; ++k) {
        if (k == rank) continue;
        if (peer_recv[rank][k].bytes() < bytes) peer_recv[rank][k] = corex::CxDeviceBuffer(bytes);
      }
    } else if (eff == TpCommMode::PeerBF16) {
      const size_t bytes = n_elems * sizeof(uint16_t);
      if (bf16_send[rank][0].bytes() < bytes) bf16_send[rank][0] = corex::CxDeviceBuffer(bytes);
      for (int k = 0; k < world; ++k) {
        if (k == rank) continue;
        if (peer_recv[rank][k].bytes() < bytes) peer_recv[rank][k] = corex::CxDeviceBuffer(bytes);
      }
    } else if (eff == TpCommMode::RingBF16) {
      const size_t bytes = n_elems * sizeof(uint16_t);
      if (bf16_send[rank][0].bytes() < bytes) bf16_send[rank][0] = corex::CxDeviceBuffer(bytes);
      if (bf16_out[rank].bytes() < bytes) bf16_out[rank] = corex::CxDeviceBuffer(bytes);
    } else if (eff == TpCommMode::NcclBF16) {
      const size_t bytes = n_elems * sizeof(uint16_t);
      if (bf16_send[rank][0].bytes() < bytes) bf16_send[rank][0] = corex::CxDeviceBuffer(bytes);
      if (bf16_out[rank].bytes() < bytes) bf16_out[rank] = corex::CxDeviceBuffer(bytes);
    } else {
      const size_t bytes = n_elems * sizeof(float);
      if (host_in[rank].bytes() < bytes) host_in[rank] = corex::CxPinnedBuffer(bytes);
      if (rank == 0 && n_elems == 2048 && !decode_sum.ptr())
        decode_sum = corex::CxPinnedBuffer(bytes);
      if (rank == 0 && n_elems != 2048 && host_sum.size() < n_elems) host_sum.resize(n_elems);
    }
  }

  void all_reduce_sum_f32(int rank, void* h_d, int n, corex::CXstream st, CxErrBuf& err) {
    if (world <= 1 || n <= 0) return;
    // Empirically optimal routing on BI-V100 (measured in q4tp0/q4tp2/q4tp4ar):
    //   T <= 16 (n <= 32768)  -> HostPinned parallel CPU sum (51 us @ TP4, 43 us @ TP2, bit-exact!)
    //   W == 2, T > 16        -> PeerBF16 A2A (only 2 unidirectional links, ~75 ms @ T=2041!)
    //   W == 4, 16 < T <=1024 -> RingBF16 RS+AG (76 ms @ T=521 vs 155 ms A2A vs 94 ms NCCL!)
    //   W == 4, T > 1024      -> NcclBF16 (185 ms @ T=2041 vs 213 ms Ring vs 442 ms A2A!)
    TpCommMode eff = mode;
    if (mode == TpCommMode::Auto) {
      if (n <= 32768) eff = TpCommMode::HostPinned;
      else if (world == 2) eff = TpCommMode::PeerBF16;
      else if (n <= 1024 * 2048 || !nccl_ok) eff = TpCommMode::RingBF16;
      else eff = TpCommMode::NcclBF16;
    }
    ensure_rank_bufs(rank, static_cast<size_t>(n), eff);
    const uint64_t seq = step_seq[rank]++;
    const int p = static_cast<int>(seq & 1u);

    if (eff == TpCommMode::PeerF32) {
      const size_t bytes = static_cast<size_t>(n) * sizeof(float);
      send_ptrs[rank][p] = h_d;
      corex::checkCx(corex::detail::cudaEventRecord(ev_ready[rank][p], st), "tp_f32 rec_ready");
      b1.wait(world);
      void* srcs[4] = {h_d, nullptr, nullptr, nullptr};
      int si = 1;
      for (int k = 0; k < world; ++k) {
        if (k == rank) continue;
        corex::checkCx(corex::detail::cudaStreamWaitEvent(st, ev_ready[k][p], 0), "tp_f32 wait_ready");
        corex::checkCx(corex::detail::cudaMemcpyPeerAsync(
                           peer_recv[rank][k].ptr(), devs[rank],
                           send_ptrs[k][p], devs[k], bytes, st),
                       "tp_f32 memcpyPeerAsync");
        srcs[si++] = peer_recv[rank][k].ptr();
      }
      // GPU-side barrier before overwriting h_d (ZERO host sync!).
      corex::checkCx(corex::detail::cudaEventRecord(ev_done[rank][p], st), "tp_f32 rec_done");
      b2.wait(world);
      for (int k = 0; k < world; ++k) {
        if (k == rank) continue;
        corex::checkCx(corex::detail::cudaStreamWaitEvent(st, ev_done[k][p], 0), "tp_f32 wait_done");
      }
      err.check(coffin_tp_add_f32(srcs[0], srcs[1], srcs[2], srcs[3],
                                  h_d, n, world, st, err.buf, CX_ERR_LEN),
                "tp_add_f32");
    } else if (eff == TpCommMode::PeerBF16) {
      const size_t bytes = static_cast<size_t>(n) * sizeof(uint16_t);
      err.check(coffin_tp_f32_to_bf16(h_d, bf16_send[rank][0].ptr(), n, st, err.buf, CX_ERR_LEN),
                "tp_f32_to_bf16");
      send_ptrs[rank][0] = bf16_send[rank][0].ptr();
      corex::checkCx(corex::detail::cudaStreamSynchronize(st), "tp_bf16 sync_pre");
      b1.wait(world);
      void* srcs[4] = {bf16_send[rank][0].ptr(), nullptr, nullptr, nullptr};
      int si = 1;
      for (int k = 0; k < world; ++k) {
        if (k == rank) continue;
        corex::checkCx(corex::detail::cudaMemcpyPeerAsync(
                           peer_recv[rank][k].ptr(), devs[rank],
                           send_ptrs[k][0], devs[k], bytes, st),
                       "tp_bf16 memcpyPeerAsync");
        srcs[si++] = peer_recv[rank][k].ptr();
      }
      err.check(coffin_tp_add_bf16_to_f32(srcs[0], srcs[1], srcs[2], srcs[3],
                                          h_d, n, world, st, err.buf, CX_ERR_LEN),
                "tp_add_bf16_to_f32");
      corex::checkCx(corex::detail::cudaStreamSynchronize(st), "tp_bf16 sync_post");
      b2.wait(world);
    } else if (eff == TpCommMode::RingBF16) {
      // Non-conflicting ring Reduce-Scatter + All-Gather (r -> (r+1)%world).
      const int prev = (rank + world - 1) % world;
      const int chunk = n / world;
      const int rem = n - chunk * world;
      auto chunk_off = [&](int c) { return c * chunk; };
      auto chunk_len = [&](int c) { return (c == world - 1) ? (chunk + rem) : chunk; };
      uint16_t* my_buf = static_cast<uint16_t*>(bf16_send[rank][0].ptr());
      uint16_t* my_tmp = static_cast<uint16_t*>(bf16_out[rank].ptr());
      err.check(coffin_tp_f32_to_bf16(h_d, my_buf, n, st, err.buf, CX_ERR_LEN), "tp_ring f32_to_bf16");
      send_ptrs[rank][0] = my_buf;
      corex::checkCx(corex::detail::cudaStreamSynchronize(st), "tp_ring sync_init");
      b1.wait(world);
      // Reduce-Scatter: W-1 steps
      for (int s = 0; s < world - 1; ++s) {
        const int rc = (rank - s - 1 + world) % world;
        const int off = chunk_off(rc), len = chunk_len(rc);
        const uint16_t* prev_buf = static_cast<const uint16_t*>(send_ptrs[prev][0]);
        corex::checkCx(corex::detail::cudaMemcpyPeerAsync(
                           my_tmp + off, devs[rank], prev_buf + off, devs[prev],
                           static_cast<size_t>(len) * sizeof(uint16_t), st),
                       "tp_ring rs dma");
        err.check(coffin_tp_add_bf16_inplace(my_buf + off, my_tmp + off, len, st, err.buf, CX_ERR_LEN),
                  "tp_ring rs add");
        corex::checkCx(corex::detail::cudaStreamSynchronize(st), "tp_ring rs sync");
        b2.wait(world);
      }
      // All-Gather: W-1 steps
      for (int s = 0; s < world - 1; ++s) {
        const int rc = (rank - s + world) % world;
        const int off = chunk_off(rc), len = chunk_len(rc);
        const uint16_t* prev_buf = static_cast<const uint16_t*>(send_ptrs[prev][0]);
        corex::checkCx(corex::detail::cudaMemcpyPeerAsync(
                           my_buf + off, devs[rank], prev_buf + off, devs[prev],
                           static_cast<size_t>(len) * sizeof(uint16_t), st),
                       "tp_ring ag dma");
        corex::checkCx(corex::detail::cudaStreamSynchronize(st), "tp_ring ag sync");
        b1.wait(world);
      }
      err.check(coffin_tp_bf16_to_f32(my_buf, h_d, n, st, err.buf, CX_ERR_LEN), "tp_ring bf16_to_f32");
      corex::checkCx(corex::detail::cudaStreamSynchronize(st), "tp_ring sync_end");
      b2.wait(world);
    } else if (eff == TpCommMode::NcclBF16) {
      err.check(coffin_tp_f32_to_bf16(h_d, bf16_send[rank][0].ptr(), n, st, err.buf, CX_ERR_LEN),
                "tp_nccl f32_to_bf16");
      const int nrc = nccl_all_reduce(bf16_send[rank][0].ptr(), bf16_out[rank].ptr(),
                                      static_cast<size_t>(n), CX_NCCL_BF16, CX_NCCL_SUM,
                                      nccl_comms[rank], st);
      if (nrc != 0) throw corex::CxError("CoreX ncclAllReduce(BF16) failed rc=" + std::to_string(nrc));
      err.check(coffin_tp_bf16_to_f32(bf16_out[rank].ptr(), h_d, n, st, err.buf, CX_ERR_LEN),
                "tp_nccl bf16_to_f32");
    } else {
      const size_t bytes = static_cast<size_t>(n) * sizeof(float);
      corex::checkCx(corex::detail::cudaMemcpyAsync(host_in[rank].ptr(), h_d, bytes,
                                                    corex::CX_MEMCPY_DEVICE_TO_HOST, st),
                     "tp_host D2H");
      corex::checkCx(corex::detail::cudaStreamSynchronize(st), "tp_host sync_d2h");
      b1.wait(world);
      // The pinned buffer has fixed capacity. The next D2H sync and b1 barrier
      // protect it from reuse until every rank has consumed the preceding sum.
      const bool single = n == 2048;
      auto* sum = single ? static_cast<float*>(decode_sum.ptr()) : host_sum.data();
      const int chunk = (n + world - 1) / world;
      const int i0 = rank * chunk;
      const int i1 = std::min(n, i0 + chunk);
      const float* p0 = static_cast<const float*>(host_in[0].ptr());
      const float* p1 = static_cast<const float*>(host_in[1].ptr());
      if (world == 2) {
        for (int i = i0; i < i1; ++i) sum[i] = p0[i] + p1[i];
      } else {
        const float* p2 = static_cast<const float*>(host_in[2].ptr());
        const float* p3 = static_cast<const float*>(host_in[3].ptr());
        for (int i = i0; i < i1; ++i) sum[i] = (p0[i] + p1[i]) + (p2[i] + p3[i]);
      }
      b2.wait(world);
      corex::checkCx(corex::detail::cudaMemcpyAsync(h_d, sum, bytes,
                                                    corex::CX_MEMCPY_HOST_TO_DEVICE, st),
                     "tp_host H2D");
      if (!single) {
        corex::checkCx(corex::detail::cudaStreamSynchronize(st), "tp_host sync_h2d");
        b1.wait(world);
      }
    }
  }
};

struct TpSlicedHost {
  std::vector<std::vector<int8_t>> i8;
  std::vector<std::vector<float>> f32;
  std::vector<std::vector<uint32_t>> u32;
  std::vector<std::vector<uint16_t>> u16;

  const float* slice_f32(const float* src, int64_t r0, int64_t r1, int64_t K) {
    f32.emplace_back(static_cast<size_t>(r1 - r0) * K);
    auto& d = f32.back();
    std::memcpy(d.data(), src + r0 * K, static_cast<size_t>(r1 - r0) * K * sizeof(float));
    return d.data();
  }

  const float* concat_f32_rows(const float* src, int64_t K,
                               const std::vector<std::pair<int64_t, int64_t>>& ranges) {
    int64_t tot = 0;
    for (auto& rg : ranges) tot += (rg.second - rg.first);
    f32.emplace_back(static_cast<size_t>(tot) * K);
    auto& d = f32.back();
    int64_t dst_r = 0;
    for (auto& rg : ranges) {
      const int64_t cnt = rg.second - rg.first;
      std::memcpy(d.data() + dst_r * K, src + rg.first * K,
                  static_cast<size_t>(cnt) * K * sizeof(float));
      dst_r += cnt;
    }
    return d.data();
  }

  Qwen4LinearRef slice_lin_rows(const Qwen4LinearRef& src,
                                const std::vector<std::pair<int64_t, int64_t>>& ranges) {
    Qwen4LinearRef out;
    int64_t tot = 0;
    for (auto& rg : ranges) tot += (rg.second - rg.first);
    out.n = tot;
    out.k = src.k;
    if (src.q && src.s) {
      i8.emplace_back(static_cast<size_t>(tot) * src.k);
      f32.emplace_back(static_cast<size_t>(tot));
      auto& qd = i8.back();
      auto& sd = f32.back();
      int64_t dr = 0;
      for (auto& rg : ranges) {
        const int64_t cnt = rg.second - rg.first;
        std::memcpy(qd.data() + dr * src.k, src.q + rg.first * src.k,
                    static_cast<size_t>(cnt) * src.k);
        std::memcpy(sd.data() + dr, src.s + rg.first, static_cast<size_t>(cnt) * sizeof(float));
        dr += cnt;
      }
      out.q = qd.data();
      out.s = sd.data();
    }
    if (src.w4 && src.w4_gs && (src.k & 127) == 0) {
      const int64_t k8 = src.k / 8, ng = src.k / 128;
      u32.emplace_back(static_cast<size_t>(tot) * k8);
      u16.emplace_back(static_cast<size_t>(tot) * ng);
      auto& wd = u32.back();
      auto& gd = u16.back();
      int64_t dr = 0;
      for (auto& rg : ranges) {
        const int64_t cnt = rg.second - rg.first;
        std::memcpy(wd.data() + dr * k8, src.w4 + rg.first * k8,
                    static_cast<size_t>(cnt) * k8 * sizeof(uint32_t));
        std::memcpy(gd.data() + dr * ng, src.w4_gs + rg.first * ng,
                    static_cast<size_t>(cnt) * ng * sizeof(uint16_t));
        dr += cnt;
      }
      out.w4 = wd.data();
      out.w4_gs = gd.data();
    }
    return out;
  }

  Qwen4LinearRef slice_lin_cols(const Qwen4LinearRef& src, int64_t c0, int64_t c1) {
    Qwen4LinearRef out;
    const int64_t ks = c1 - c0;
    out.n = src.n;
    out.k = ks;
    if (src.q && src.s) {
      i8.emplace_back(static_cast<size_t>(src.n) * ks);
      auto& qd = i8.back();
      for (int64_t r = 0; r < src.n; ++r) {
        std::memcpy(qd.data() + r * ks, src.q + r * src.k + c0, static_cast<size_t>(ks));
      }
      out.q = qd.data();
      out.s = src.s;  // keep full-row scale intact (zero re-quant drift!)
    }
    if (src.w4 && src.w4_gs && (src.k & 127) == 0 && (c0 & 127) == 0 && (ks & 127) == 0) {
      const int64_t k8 = src.k / 8, ks8 = ks / 8, c08 = c0 / 8;
      const int64_t ng = src.k / 128, ngs = ks / 128, c0g = c0 / 128;
      u32.emplace_back(static_cast<size_t>(src.n) * ks8);
      u16.emplace_back(static_cast<size_t>(src.n) * ngs);
      auto& wd = u32.back();
      auto& gd = u16.back();
      for (int64_t r = 0; r < src.n; ++r) {
        std::memcpy(wd.data() + r * ks8, src.w4 + r * k8 + c08,
                    static_cast<size_t>(ks8) * sizeof(uint32_t));
        std::memcpy(gd.data() + r * ngs, src.w4_gs + r * ng + c0g,
                    static_cast<size_t>(ngs) * sizeof(uint16_t));
      }
      out.w4 = wd.data();
      out.w4_gs = gd.data();
    }
    return out;
  }
};

Qwen4DeviceSpec slice_qwen4_spec_for_tp(const Qwen4DeviceSpec& full, int rank, int world,
                                        TpSlicedHost& host, int* out_kh_start) {
  if (world != 2 && world != 4) {
    throw std::runtime_error("CorexQwen4TpRunner: tp_world must be 2 or 4");
  }
  Qwen4DeviceSpec sp = full;
  sp.tp_world = world;
  if (full.nh % world != 0) {
    throw std::runtime_error("CorexQwen4TpRunner: nh not divisible by tp_world");
  }
  const int nh_s = full.nh / world;
  const int nkv_s = (full.nkv >= world) ? (full.nkv / world) : 1;
  const int kh_start = (full.nkv >= world) ? (rank * nkv_s) : (rank / (world / full.nkv));
  if (out_kh_start) *out_kh_start = kh_start;
  sp.nh = nh_s;
  sp.nkv = nkv_s;
  if (rank != 0) {
    sp.lm_head = Qwen4LinearRef{};
    sp.terminal = Qwen4HyperRef{};
  }
  for (int li = 0; li < full.num_layers; ++li) {
    const Qwen4DeviceLayer& fl = full.layers[li];
    Qwen4DeviceLayer& sl = sp.layers[li];
    if (fl.I % world != 0 || fl.S % world != 0) {
      throw std::runtime_error("CorexQwen4TpRunner: MoE I/S not divisible by tp_world");
    }
    const int I_s = fl.I / world;
    const int S_s = fl.S / world;
    if ((I_s & 127) != 0 || (S_s & 127) != 0) {
      throw std::runtime_error("CorexQwen4TpRunner: sharded MoE I_s/S_s must be multiple of 128");
    }
    sl.I = I_s;
    sl.S = S_s;
    sl.shared_gu = host.slice_lin_rows(
        fl.shared_gu, {{rank * S_s, (rank + 1) * S_s},
                       {fl.S + rank * S_s, fl.S + (rank + 1) * S_s}});
    sl.shared_down = host.slice_lin_cols(fl.shared_down, rank * S_s, (rank + 1) * S_s);
    if (fl.is_linear) {
      if (fl.num_k % world != 0 || fl.num_v % world != 0) {
        throw std::runtime_error("CorexQwen4TpRunner: GDN heads not divisible by tp_world");
      }
      const int nk_s = fl.num_k / world;
      const int nv_s = fl.num_v / world;
      const int kdim_s = nk_s * fl.dk;
      const int vdim_s = nv_s * fl.dv;
      const int cdim_s = 2 * kdim_s + vdim_s;
      sl.num_k = nk_s;
      sl.num_v = nv_s;
      sl.kdim = kdim_s;
      sl.vdim = vdim_s;
      sl.conv_dim = cdim_s;
      sl.qkvzb_a = host.slice_lin_rows(
          fl.qkvzb_a, {{rank * kdim_s, (rank + 1) * kdim_s},
                       {fl.kdim + rank * kdim_s, fl.kdim + (rank + 1) * kdim_s},
                       {2 * fl.kdim + rank * vdim_s, 2 * fl.kdim + (rank + 1) * vdim_s},
                       {fl.conv_dim + rank * vdim_s, fl.conv_dim + (rank + 1) * vdim_s},
                       {fl.conv_dim + fl.vdim + rank * nv_s, fl.conv_dim + fl.vdim + (rank + 1) * nv_s},
                       {fl.conv_dim + fl.vdim + fl.num_v + rank * nv_s,
                        fl.conv_dim + fl.vdim + fl.num_v + (rank + 1) * nv_s}});
      sl.lin_out = host.slice_lin_cols(fl.lin_out, rank * vdim_s, (rank + 1) * vdim_s);
      sl.conv_w = host.concat_f32_rows(
          fl.conv_w, fl.kernel,
          {{rank * kdim_s, (rank + 1) * kdim_s},
           {fl.kdim + rank * kdim_s, fl.kdim + (rank + 1) * kdim_s},
           {2 * fl.kdim + rank * vdim_s, 2 * fl.kdim + (rank + 1) * vdim_s}});
      sl.neg_expA = host.slice_f32(fl.neg_expA, rank * nv_s, (rank + 1) * nv_s, 1);
      sl.dt_bias = host.slice_f32(fl.dt_bias, rank * nv_s, (rank + 1) * nv_s, 1);
    } else {
      const int hd = full.hd;
      const int qg_off = 0;
      const int k_off = full.nh * 2 * hd;
      const int v_off = k_off + full.nkv * hd;
      sl.qkv = host.slice_lin_rows(
          fl.qkv, {{qg_off + rank * nh_s * 2 * hd, qg_off + (rank + 1) * nh_s * 2 * hd},
                   {k_off + kh_start * hd, k_off + (kh_start + nkv_s) * hd},
                   {v_off + kh_start * hd, v_off + (kh_start + nkv_s) * hd}});
      sl.o_proj = host.slice_lin_cols(fl.o_proj, rank * nh_s * hd, (rank + 1) * nh_s * hd);
    }
  }
  return sp;
}

// CorexVisionEngine: f32 Qwen4-Exp vision tower (ViT) on CoreX (BI-V100).
//
// All linear layers run through cublas f32 GEMM; elementwise/layout steps use
// vision_ops.cu + moss_ops.cu. Position embeddings and axial RoPE tables are
// precomputed on host (fp32) per request and uploaded once.
class CorexVisionEngine {
 public:
  CorexVisionEngine(CorexBackend& be, const Qwen4VisionSpec& spec)
      : be_(be), spec_(spec) {
    if (!spec_.enabled) throw std::runtime_error("CorexVisionEngine: vision disabled");
    if (!be_.cublas().available())
      throw std::runtime_error("CorexVisionEngine: cublas unavailable");
    if (spec_.depth <= 0 || spec_.hidden <= 0 || spec_.intermediate <= 0 ||
        spec_.num_heads <= 0 || spec_.head_dim <= 0 || spec_.patch_dim <= 0 ||
        spec_.merge_unit <= 0 || spec_.out_hidden_size <= 0) {
      throw std::runtime_error("CorexVisionEngine: bad vision geometry");
    }
    if (spec_.hidden != spec_.num_heads * spec_.head_dim) {
      throw std::runtime_error("CorexVisionEngine: hidden != num_heads * head_dim");
    }
    if (static_cast<int>(spec_.layers.size()) != spec_.depth) {
      throw std::runtime_error("CorexVisionEngine: layer weight count mismatch");
    }
    if (spec_.num_grid_per_side <= 0) {
      throw std::runtime_error("CorexVisionEngine: num_position_embeddings is not a square");
    }
    if (!spec_.pos_embed) {
      throw std::runtime_error("CorexVisionEngine: missing pos_embed");
    }
    upload_weights();
  }

  std::vector<float> forward(const std::vector<float>& pixel_values,
                             const std::vector<int>& grid_thw) {
    const Qwen4VisionSpec& c = spec_;
    const int H = c.hidden, heads = c.num_heads, hd = c.head_dim;
    const int m = c.spatial_merge_size, mu = c.merge_unit;
    const int inter = c.intermediate;
    const int out_h = c.out_hidden_size;

    int n_patches = 0;
    for (size_t i = 0; i + 2 < grid_thw.size(); i += 3) {
      const int t = grid_thw[i], hh = grid_thw[i + 1], ww = grid_thw[i + 2];
      if (t <= 0 || hh <= 0 || ww <= 0) {
        throw std::runtime_error("CorexVisionEngine: bad grid_thw");
      }
      n_patches += t * hh * ww;
    }
    if (n_patches <= 0) return {};
    if (static_cast<size_t>(n_patches) * c.patch_dim != pixel_values.size()) {
      throw std::runtime_error("CorexVisionEngine: pixel_values shape mismatch");
    }
    if (n_patches % mu != 0) {
      throw std::runtime_error("CorexVisionEngine: patch count not divisible by merge_unit");
    }

    q4exp::VisionConfig vc;
    vc.depth = c.depth;
    vc.hidden_size = H;
    vc.intermediate_size = inter;
    vc.num_heads = heads;
    vc.in_channels = c.in_channels;
    vc.patch_size = c.patch_size;
    vc.spatial_merge_size = m;
    vc.temporal_patch_size = c.temporal_patch_size;
    vc.num_position_embeddings = c.num_position_embeddings;
    vc.out_hidden_size = out_h;
    vc.head_dim = hd;
    vc.num_grid_per_side = c.num_grid_per_side;
    vc.merge_unit = mu;
    vc.patch_dim = c.patch_dim;
    vc.spatial_rotary_dim = hd / 2;
    vc.layer_norm_eps = c.layer_norm_eps;
    vc.rope_theta = c.rope_theta;

    std::vector<float> pos, cos_h, sin_h;
    q4exp::vision_position_embedding(vc, grid_thw, c.pos_embed, pos);
    q4exp::vision_rope_tables(vc, grid_thw, cos_h, sin_h);
    const std::vector<q4exp::VisionSegment> segs = q4exp::vision_segments(grid_thw);
    int max_seg = 0;
    for (const auto& sg : segs) max_seg = std::max(max_seg, sg.end - sg.start);
    if (max_seg <= 0) return {};

    const size_t NH = static_cast<size_t>(n_patches) * H;
    CXstream st = be_.device().stream();
    CxErrBuf err;

    void* pv_d = ws_pv_.ptr(static_cast<size_t>(n_patches) * c.patch_dim * sizeof(float));
    void* pos_d = ws_pos_.ptr(NH * sizeof(float));
    void* cos_d = ws_cos_.ptr(static_cast<size_t>(n_patches) * hd * sizeof(float));
    void* sin_d = ws_sin_.ptr(static_cast<size_t>(n_patches) * hd * sizeof(float));
    void* x_d = ws_x_.ptr(NH * sizeof(float));
    void* ln_d = ws_ln_.ptr(NH * sizeof(float));
    void* qkv_d = ws_qkv_.ptr(static_cast<size_t>(n_patches) * 3 * H * sizeof(float));
    void* q_d = ws_q_.ptr(NH * sizeof(float));
    void* k_d = ws_k_.ptr(NH * sizeof(float));
    void* v_d = ws_v_.ptr(NH * sizeof(float));
    void* attn_h_d = ws_attnh_.ptr(NH * sizeof(float));
    void* attn_tok_d = ws_attntok_.ptr(NH * sizeof(float));
    void* proj_d = ws_proj_.ptr(NH * sizeof(float));
    void* mlp_d = ws_mlp_.ptr(static_cast<size_t>(n_patches) * inter * sizeof(float));
    void* merge_d = ws_merge_.ptr(NH * sizeof(float));
    void* scores_d = ws_scores_.ptr(static_cast<size_t>(max_seg) * max_seg * sizeof(float));
    const int n_out = n_patches / mu;
    const size_t OUT_N = static_cast<size_t>(n_out) * out_h;
    void* out_d = ws_out_.ptr(OUT_N * sizeof(float));

    auto h2d = [&](void* dst, const void* src, size_t bytes) {
      corex::detail::cudaMemcpyAsync(dst, src, bytes, corex::CX_MEMCPY_HOST_TO_DEVICE, st);
    };
    h2d(pv_d, pixel_values.data(), static_cast<size_t>(n_patches) * c.patch_dim * sizeof(float));
    h2d(pos_d, pos.data(), NH * sizeof(float));
    h2d(cos_d, cos_h.data(), static_cast<size_t>(n_patches) * hd * sizeof(float));
    h2d(sin_d, sin_h.data(), static_cast<size_t>(n_patches) * hd * sizeof(float));

    auto gemm_tn = [&](const CxDeviceBuffer& w, const void* x, void* y, int M, int N, int K) {
      if (be_.cublas().gemm_ex_f32_tn(static_cast<const float*>(w.ptr()),
                                      static_cast<const float*>(x),
                                      static_cast<float*>(y), M, N, K, st) != 0) {
        throw corex::CxError("CorexVisionEngine: f32 TN GEMM failed");
      }
    };
    auto add_bias = [&](void* y, const CxDeviceBuffer& b, int cols, long long total,
                        const char* what) {
      err.check(coffin_moss_add_bias(y, b.ptr(), cols, total, CX_KF32, st, err.buf,
                                     CX_ERR_LEN),
                what);
    };
    auto res_add = [&](void* inout, const void* add, const char* what) {
      err.check(coffin_moss_res(inout, add, nullptr, H, static_cast<long long>(NH), CX_KF32, 1,
                                st, err.buf, CX_ERR_LEN),
                what);
    };

    // Patch embed + bias + learned position embedding.
    gemm_tn(patch_w_, pv_d, x_d, n_patches, H, c.patch_dim);
    add_bias(x_d, patch_b_, H, static_cast<long long>(NH), "vision patch bias");
    res_add(x_d, pos_d, "vision pos add");

    const float qscale = 1.0f / std::sqrt(static_cast<float>(hd));
    for (int li = 0; li < c.depth; ++li) {
      const VLayer& dl = layers_[li];
      err.check(coffin_vision_layernorm_f32(x_d, dl.n1w.ptr(), dl.n1b.ptr(), ln_d,
                                            n_patches, H, c.layer_norm_eps, st, err.buf,
                                            CX_ERR_LEN),
                "vision ln1");
      gemm_tn(dl.qkv_w, ln_d, qkv_d, n_patches, 3 * H, H);
      add_bias(qkv_d, dl.qkv_b, 3 * H, static_cast<long long>(n_patches) * 3 * H,
               "vision qkv bias");
      err.check(coffin_vision_qkv_rope_f32(qkv_d, cos_d, sin_d, q_d, k_d, v_d, n_patches,
                                           heads, hd, qscale, st, err.buf, CX_ERR_LEN),
                "vision qkv_rope");
      for (const auto& sg : segs) {
        const int s = sg.start, e = sg.end, S = e - s;
        if (S <= 0) continue;
        for (int h = 0; h < heads; ++h) {
          const float* qh = static_cast<const float*>(q_d) +
                            (static_cast<size_t>(h) * n_patches + s) * hd;
          const float* kh = static_cast<const float*>(k_d) +
                            (static_cast<size_t>(h) * n_patches + s) * hd;
          const float* vh = static_cast<const float*>(v_d) +
                            (static_cast<size_t>(h) * n_patches + s) * hd;
          float* oh = static_cast<float*>(attn_h_d) +
                      (static_cast<size_t>(h) * n_patches + s) * hd;
          if (be_.cublas().gemm_ex_f32_tn(kh, qh, static_cast<float*>(scores_d), S, S, hd,
                                          st) != 0) {
            throw corex::CxError("CorexVisionEngine: QK^T GEMM failed");
          }
          err.check(coffin_moss_softmax(scores_d, S, S, CX_KF32, st, err.buf, CX_ERR_LEN),
                    "vision softmax");
          if (be_.cublas().gemm_ex_f32_nn(vh, static_cast<const float*>(scores_d), oh, S, hd,
                                          S, st) != 0) {
            throw corex::CxError("CorexVisionEngine: PV GEMM failed");
          }
        }
      }
      err.check(coffin_vision_heads_to_tokens_f32(attn_h_d, attn_tok_d, n_patches, heads, hd,
                                                  st, err.buf, CX_ERR_LEN),
                "vision heads_to_tokens");
      gemm_tn(dl.proj_w, attn_tok_d, proj_d, n_patches, H, H);
      add_bias(proj_d, dl.proj_b, H, static_cast<long long>(NH), "vision proj bias");
      res_add(x_d, proj_d, "vision attn residual");

      err.check(coffin_vision_layernorm_f32(x_d, dl.n2w.ptr(), dl.n2b.ptr(), ln_d,
                                            n_patches, H, c.layer_norm_eps, st, err.buf,
                                            CX_ERR_LEN),
                "vision ln2");
      gemm_tn(dl.fc1_w, ln_d, mlp_d, n_patches, inter, H);
      add_bias(mlp_d, dl.fc1_b, inter, static_cast<long long>(n_patches) * inter,
               "vision fc1 bias");
      err.check(coffin_vision_gelu_f32(mlp_d, mlp_d,
                                       static_cast<long long>(n_patches) * inter, 0, st,
                                       err.buf, CX_ERR_LEN),
                "vision mlp gelu");
      gemm_tn(dl.fc2_w, mlp_d, proj_d, n_patches, H, inter);
      add_bias(proj_d, dl.fc2_b, H, static_cast<long long>(NH), "vision fc2 bias");
      res_add(x_d, proj_d, "vision mlp residual");
    }

    // Merger: LayerNorm on hidden before merge -> 2x2 concatenation (the
    // [n_patches, H] row-major layout is already [n_out, merge_unit * H]) ->
    // fc1 -> exact-erf GELU -> fc2.
    const int merge_dim = H * mu;
    err.check(coffin_vision_layernorm_f32(x_d, mnorm_w_.ptr(), mnorm_b_.ptr(), ln_d,
                                          n_patches, H, c.layer_norm_eps, st, err.buf,
                                          CX_ERR_LEN),
              "vision merger ln");
    gemm_tn(mfc1_w_, ln_d, merge_d, n_out, merge_dim, merge_dim);
    add_bias(merge_d, mfc1_b_, merge_dim, static_cast<long long>(n_out) * merge_dim,
             "vision merger fc1 bias");
    err.check(coffin_vision_gelu_f32(merge_d, merge_d,
                                     static_cast<long long>(n_out) * merge_dim, 1, st,
                                     err.buf, CX_ERR_LEN),
              "vision merger gelu");
    gemm_tn(mfc2_w_, merge_d, out_d, n_out, out_h, merge_dim);
    add_bias(out_d, mfc2_b_, out_h, static_cast<long long>(OUT_N), "vision merger fc2 bias");

    std::vector<float> out(OUT_N);
    be_.device().synchronize();
    corex::detail::cudaMemcpy(out.data(), out_d, OUT_N * sizeof(float),
                              corex::CX_MEMCPY_DEVICE_TO_HOST);
    return out;
  }

 private:
  struct VLayer {
    CxDeviceBuffer n1w, n1b, n2w, n2b;
    CxDeviceBuffer qkv_w, qkv_b, proj_w, proj_b;
    CxDeviceBuffer fc1_w, fc1_b, fc2_w, fc2_b;
  };

  static void up(const float* src, size_t n, CxDeviceBuffer& dst, const std::string& what) {
    if (!src || n == 0) throw std::runtime_error("CorexVisionEngine: missing " + what);
    dst = CxDeviceBuffer(n * sizeof(float));
    dst.copy_host_to_device(src, n * sizeof(float));
  }

  void upload_weights() {
    const Qwen4VisionSpec& c = spec_;
    const size_t H = static_cast<size_t>(c.hidden);
    const size_t I = static_cast<size_t>(c.intermediate);
    const size_t H3 = 3 * H;
    const size_t md = H * static_cast<size_t>(c.merge_unit);
    up(c.patch_w, H * static_cast<size_t>(c.patch_dim), patch_w_, "patch_w");
    up(c.patch_b, H, patch_b_, "patch_b");
    layers_.resize(c.depth);
    for (int i = 0; i < c.depth; ++i) {
      const Qwen4VisionLayerWeights& lw = c.layers[i];
      VLayer& dl = layers_[i];
      const std::string p = "layer " + std::to_string(i) + ".";
      up(lw.n1w, H, dl.n1w, p + "n1w");
      up(lw.n1b, H, dl.n1b, p + "n1b");
      up(lw.n2w, H, dl.n2w, p + "n2w");
      up(lw.n2b, H, dl.n2b, p + "n2b");
      up(lw.qkv_w, H3 * H, dl.qkv_w, p + "qkv_w");
      up(lw.qkv_b, H3, dl.qkv_b, p + "qkv_b");
      up(lw.proj_w, H * H, dl.proj_w, p + "proj_w");
      up(lw.proj_b, H, dl.proj_b, p + "proj_b");
      up(lw.fc1_w, I * H, dl.fc1_w, p + "fc1_w");
      up(lw.fc1_b, I, dl.fc1_b, p + "fc1_b");
      up(lw.fc2_w, H * I, dl.fc2_w, p + "fc2_w");
      up(lw.fc2_b, H, dl.fc2_b, p + "fc2_b");
    }
    up(c.mnorm_w, H, mnorm_w_, "mnorm_w");
    up(c.mnorm_b, H, mnorm_b_, "mnorm_b");
    up(c.mfc1_w, md * md, mfc1_w_, "mfc1_w");
    up(c.mfc1_b, md, mfc1_b_, "mfc1_b");
    up(c.mfc2_w, static_cast<size_t>(c.out_hidden_size) * md, mfc2_w_, "mfc2_w");
    up(c.mfc2_b, static_cast<size_t>(c.out_hidden_size), mfc2_b_, "mfc2_b");
  }

  CorexBackend& be_;
  Qwen4VisionSpec spec_;
  std::vector<VLayer> layers_;
  CxDeviceBuffer patch_w_, patch_b_;
  CxDeviceBuffer mnorm_w_, mnorm_b_, mfc1_w_, mfc1_b_, mfc2_w_, mfc2_b_;
  GrowBuf ws_pv_, ws_pos_, ws_cos_, ws_sin_, ws_x_, ws_ln_, ws_qkv_;
  GrowBuf ws_q_, ws_k_, ws_v_, ws_attnh_, ws_attntok_, ws_proj_, ws_mlp_;
  GrowBuf ws_merge_, ws_scores_, ws_out_;
};

// CorexQwen4Runner: VRAM-resident single/TP Qwen4-35B-A3B engine

class CorexQwen4Runner : public Qwen4DeviceRunner {
 public:
  CorexQwen4Runner(CorexBackend& backend, const Qwen4DeviceSpec& spec,
                   int tp_rank = 0, int tp_world = 1, int full_nkv = -1,
                   int kh_start = 0, TpAllReduceBus* tp_bus = nullptr)
      : be_(backend), spec_(spec), tp_rank_(tp_rank), tp_world_(tp_world),
        full_nkv_(full_nkv > 0 ? full_nkv : spec.nkv), kh_start_(kh_start),
        tp_bus_(tp_bus) {
    init_weights_and_state();
  }

  void set_layer_experts(int li, corex::CxDeviceBuffer&& gu_w4, corex::CxDeviceBuffer&& gu_gs,
                         corex::CxDeviceBuffer&& dn_w4, corex::CxDeviceBuffer&& dn_gs) {
    layers_[li].gu_w4 = std::move(gu_w4);
    layers_[li].gu_gs = std::move(gu_gs);
    layers_[li].dn_w4 = std::move(dn_w4);
    layers_[li].dn_gs = std::move(dn_gs);
  }

  VerifyResult run(const ForwardRequest& req, int keep, bool want_hidden,
                   const uint16_t* ple_emb_bf16) override;
  void reset_all() override;
  void reset_row(int row) override;
  void mark_kv_dirty() override;
  // Q4 设备路径不落地 MTP 草稿头（无独立 MTP 索引器/缓存），明确标记不支持；
  // 模型侧据此回退主机 CPU 草稿头，避免设备静默走错投机路径。
  bool has_device_mtp() const override { return false; }
  // 视觉塔（q4pack 打包了 model.visual.* 时可用）；惰性上传权重以省显存。
  bool has_device_vision() const override { return spec_.vision.enabled; }
  std::vector<float> vision_forward(const std::vector<float>& pixel_values,
                                    const std::vector<int>& grid_thw) override {
    if (!spec_.vision.enabled) {
      throw std::runtime_error("CorexQwen4Runner: vision weights were not loaded");
    }
    if (!vision_) vision_.reset(new CorexVisionEngine(be_, spec_.vision));
    return vision_->forward(pixel_values, grid_thw);
  }
  void sync_state_to_host(int row, int layer_idx, float* conv_dst, float* rec_dst) override;
  void upload_state_from_host(int row, int layer_idx, const float* conv_src,
                              const float* rec_src) override;
  void sync_ple_state_to_host(int row, float* dst) override;
  void upload_ple_state_from_host(int row, const float* src) override;
  size_t kv_block_bytes() const override;
  bool export_kv_block_to_host(int block_id, void* dst) override;
  bool import_kv_block_from_host(int block_id, const void* src) override;

 private:
  // Persistent prefix-cache helpers (canonical host block layout, TP-aware).
  bool kv_block_ok(int block_id, int* bs_out) const;
  struct OwnedLinear {
    CachedWeight cw;
    bool valid = false;
  };

  struct OwnedHyper {
    OwnedLinear down;
    OwnedLinear up;
    corex::CxDeviceBuffer write;  // [hc, hcH] f32
    corex::CxDeviceBuffer gain;   // [hcH] f32 pre-folded 1+w
    bool has_write = true;
  };

  struct DevLayer {
    bool is_linear = false;
    OwnedHyper attn_hc;
    OwnedHyper mlp_hc;
    // GDN
    OwnedLinear qkvzb_a;
    OwnedLinear lin_out;
    corex::CxDeviceBuffer lin_norm;
    corex::CxDeviceBuffer conv_w;
    corex::CxDeviceBuffer neg_expA;
    corex::CxDeviceBuffer dt_bias;
    // Full attn
    OwnedLinear qkv;
    OwnedLinear o_proj;
    corex::CxDeviceBuffer q_norm;
    corex::CxDeviceBuffer k_norm;
    // MoE
    corex::CxDeviceBuffer router;
    corex::CxDeviceBuffer router_bf16;
    corex::CxDeviceBuffer router_i8;
    corex::CxDeviceBuffer router_s;
    OwnedLinear shared_gu;
    OwnedLinear shared_down;
    corex::CxDeviceBuffer shared_gate;
    corex::CxDeviceBuffer gu_w4, gu_gs, dn_w4, dn_gs;
  };

  struct DevKVPool {
    corex::CxDeviceBuffer k, v, ks, vs;
  };

  void upload_linear(const Qwen4LinearRef& ref, OwnedLinear& dst, bool pack_w4);
  void upload_hyper(const Qwen4HyperRef& ref, OwnedHyper& dst, bool pack_w4);
  // 构建本次请求逐 token 的 cos/sin 行表（多模态走三轴 mRoPE，纯文本退回一维表），
  // 上传设备后返回设备行 0 指针；kernels 按请求内行号 i 读 cos[i*rot]。
  void prepare_request_rope(const ForwardRequest& req, int T, const float*& cos_dev_out,
                           const float*& sin_dev_out, CxErrBuf& err);
  void upload_f32(const float* src, size_t n, corex::CxDeviceBuffer& dst);
  void init_weights_and_state();
  // Prefix KV lives only in the device pools; fail loudly if a radix-adopted
  // prefix points at slots this runner never wrote.
  void verify_kv_prefix_resident(const int32_t* slot_row, int count);

  // The tile borrows pf_c_i32_ until the next GEMM on this stream.
  struct I32Tile { void* data; int ldc; };
  I32Tile gemm_i8_tile(const CachedWeight& cw, const void* xq, int64_t m, int64_t n0);
  // Run INT8 prefill GEMM from already-quantized (xq, xs) using NN+ldc32 (or TN fallback).
  void gemm_i8_preq(const CachedWeight& cw, const void* xq, const void* xs,
                    int64_t m, void* y_f32, CxErrBuf& err);
  // Run dense decode projection (W4G128 h2 if packed & enabled, else INT8 bf16x/f32).
  void lin_decode(const CachedWeight& cw, const void* x_f16, const void* x_f32,
                  void* y_f32, bool allow_w4, CxErrBuf& err);
  // Run dense prefill projection (quantize f32 -> INT8 NN+ldc32).
  void lin_prefill(const CachedWeight& cw, const void* x_f32, int64_t m,
                   void* y_f32, CxErrBuf& err);

  CorexBackend& be_;
  Qwen4DeviceSpec spec_;
  int tp_rank_ = 0;
  int tp_world_ = 1;
  int full_nkv_ = 0;
  int kh_start_ = 0;
  TpAllReduceBus* tp_bus_ = nullptr;
  bool router_i8_ = false;
  bool fuse_shared_ = true;
  int shared_tpr_ = 0;        // 0=TPR32, 1=TPR64, 2=TPR128 for shared_down
  int out_tpr_ = 0;           // 0=TPR32 (faster on BI-V100!), 1=TPR128 for lin_out/o_proj
  int moe_down_mode_ = 2;     // 0=TPR64 loop, 1=split top_k + reduce, 2=TPR32 loop (fastest!)
  int moe_prefill_mode_ = 1;  // 0=grouped W4 BM=4, 1=dequant F16+cublas, 2=dequant I8+cublas
  int moe_cb_min_ = 32;       // Smaller experts use four-row W4 tiles.
  int moe_batch_dq_ = 1;      // prefill: 1=batched multi-expert dequant (L2-hot)
  bool moe_gu_f16_ = false;   // prefill: F32 output beat F16 output by +58 ms on BI-V100!
  bool moe_gu_tpr32_ = true;  // decode: TPR32 beat TPR64 (49.15 vs 46.91 tok/s!)
  bool persist_hc_ = false;   // default off (16-blk 1blk/SM regressed); test 64-blk via mode=2!
  int persist_hc_mode_ = 0;   // 0=off, 1=16blk, 2=64blk (4 blk/SM = 32 warps/SM!)
  bool persist_router_ = false;
  bool router_64blk_ = false; // standalone 64-block fused router logits+topk
  corex::CxDeviceBuffer bar_ctrs_;
  uint32_t bar_step_a_ = 0, bar_step_m_ = 0, bar_step_t_ = 0, bar_step_r_ = 0;

  corex::CxDeviceBuffer embed_bf16_;
  OwnedLinear lm_head_;
  OwnedHyper terminal_;
  std::unique_ptr<CorexVisionEngine> vision_;
  GrowBuf mm_emb_dev_;

  // PLE (layer 1)
  bool has_ple_ = false;
  int ple_layer_idx_ = -1;
  OwnedLinear ple_key_proj_, ple_val_proj_;
  corex::CxDeviceBuffer ple_norm_k_, ple_norm_q_, ple_norm_c_, ple_conv_w_;
  std::vector<corex::CxDeviceBuffer> ple_conv_states_;
  corex::CxDeviceBuffer ple_conv_next_;

  corex::CxDeviceBuffer cos_dev_, sin_dev_;
  // Per-request mRoPE cos/sin 行表（T × rot），文本请求仍可退回一维表。
  GrowBuf req_cos_dev_, req_sin_dev_;
  std::vector<float> req_cos_host_, req_sin_host_;
  std::vector<DevLayer> layers_;
  std::vector<DevKVPool> kv_pools_;
  std::vector<uint8_t> slot_resident_;
  std::vector<corex::CxDeviceBuffer> conv_states_, rec_states_;
  corex::CxDeviceBuffer conv_next_;

  // Grow-only device workspaces
  GrowBuf tok_dev_, slots_dev_;
  GrowBuf x_, x_next_, xn_, xn_f16_, xn_bf16_, xn_q_, xn_s_;
  GrowBuf hc_low_f16_, hc_low_f32_, hc_low_q_, hc_low_s_, hc_up_f32_, hc_inject_;
  GrowBuf mixed_, mixed_f16_, mixed_bf16_, mixed_q_, mixed_s_;
  GrowBuf h_, fused_, conv_out_, q_pro_, k_pro_, v_pro_, beta_d_, g_d_;
  GrowBuf q_raw_, gate_, qn_, kn_, q_out_, k_out_, k_i8_, v_i8_, k_s_, v_s_, attn_out_, attn_f16_;
  GrowBuf part_acc_, part_ml_;
  GrowBuf attn_qh_, attn_kh_, attn_vh_, attn_kall_, attn_vall_, attn_sc_, attn_oh_;
  GrowBuf rlogits_, rsel_, rwgt_, sgu_f32_, sgu_f16_, sout_f32_;
  GrowBuf moe_inter_f16_, moe_part_f32_, moe_routed_f32_;
  GrowBuf moe_counts_, moe_offsets_, moe_cursor_, moe_pos_, moe_wgt_sorted_;
  GrowBuf moe_x_sorted_f16_, moe_inter_sorted_f16_, moe_out_sorted_f32_;
  GrowBuf moe_dq_w_f16_, moe_dq_w_i8_, moe_dq_ws_, moe_dq_x_i8_, moe_dq_xs_, moe_dq_c_i32_, moe_dq_y_f32_;
  GrowBuf moe_dq_ids_;
  GrowBuf ple_emb_bf16_, ple_emb_f32_, ple_k_, ple_v_, ple_g_, ple_gn_;
  GrowBuf logits_dev_, pf_xq_, pf_xs_, pf_c_i32_;
  GrowBuf wy_qh_, wy_kh_, wy_vb_, wy_qgh_, wy_kk_a_, wy_qk_, wy_aw_, wy_t32_;
  GrowBuf wy_wh_, wy_uh_, wy_us_, wy_sh_, wy_sall_, wy_oh_;
  GrowBuf wy_g_, wy_gl_, wy_egl_, wy_beta_, wy_beg_;

  corex::CxPinnedBuffer tok_pin_, slots_pin_, logits_pin_;
  std::vector<int32_t> tok_host_;
  std::vector<int64_t> slots_host_;
};

void CorexQwen4Runner::upload_f32(const float* src, size_t n, corex::CxDeviceBuffer& dst) {
  if (!src || n == 0) return;
  const size_t bytes = n * sizeof(float);
  dst = corex::CxDeviceBuffer(bytes);
  dst.copy_host_to_device(src, bytes);
}

void CorexQwen4Runner::upload_linear(const Qwen4LinearRef& ref, OwnedLinear& dst, bool pack_w4) {
  if (!ref.q || !ref.s || ref.n <= 0 || ref.k <= 0) return;
  const size_t wb = static_cast<size_t>(ref.n) * static_cast<size_t>(ref.k);
  const size_t sb = static_cast<size_t>(ref.n) * sizeof(float);
  dst.cw.w = corex::CxDeviceBuffer(wb);
  dst.cw.s = corex::CxDeviceBuffer(sb);
  dst.cw.w.copy_host_to_device(ref.q, wb);
  dst.cw.s.copy_host_to_device(ref.s, sb);
  dst.cw.n = ref.n;
  dst.cw.k = ref.k;
  dst.cw.quantized = true;
  dst.valid = true;
  if (pack_w4 && (ref.k & 127) == 0) {
    if (ref.w4 != nullptr && ref.w4_gs != nullptr) {
      // Direct BF16->W4G128 weights from dense_w4.bin (zero double-quantization error!).
      const size_t w4b = static_cast<size_t>(ref.n) * static_cast<size_t>(ref.k / 8) * 4;
      const size_t gsb = static_cast<size_t>(ref.n) * static_cast<size_t>(ref.k / 128) * 2;
      dst.cw.w4 = corex::CxDeviceBuffer(w4b);
      dst.cw.w4_gs = corex::CxDeviceBuffer(gsb);
      dst.cw.w4.copy_host_to_device(ref.w4, w4b);
      dst.cw.w4_gs.copy_host_to_device(ref.w4_gs, gsb);
    } else {
      be_.ensure_w4(dst.cw);
    }
  }
}

void CorexQwen4Runner::upload_hyper(const Qwen4HyperRef& ref, OwnedHyper& dst, bool pack_w4) {
  upload_linear(ref.down, dst.down, pack_w4);
  upload_linear(ref.up, dst.up, pack_w4);
  dst.has_write = ref.has_write && ref.write != nullptr;
  if (dst.has_write) {
    upload_f32(ref.write, static_cast<size_t>(spec_.hc_count) * spec_.hc_count * spec_.hidden,
               dst.write);
  }
  upload_f32(ref.gain, static_cast<size_t>(spec_.hc_count) * spec_.hidden, dst.gain);
}

void CorexQwen4Runner::prepare_request_rope(const ForwardRequest& req, int T,
                                            const float*& cos_dev_out,
                                            const float*& sin_dev_out, CxErrBuf& err) {
  const int rot = spec_.rotary_dim;
  const int half = rot / 2;
  const int start_pos = req.start_pos;
  const MMInput* mm = req.mm.get();
  const bool has_mm = mm != nullptr && mm->has_image();

  // 纯文本且无 rope 偏移：直接复用设备一维表（请求内行号即绝对位置 - start_pos）。
  if (!has_mm && req.rope_delta == 0 && spec_.cos_table != nullptr &&
      spec_.sin_table != nullptr && start_pos >= 0 && start_pos + T <= spec_.max_seq) {
    cos_dev_out = static_cast<const float*>(cos_dev_.ptr()) +
                  static_cast<size_t>(start_pos) * rot;
    sin_dev_out = static_cast<const float*>(sin_dev_.ptr()) +
                  static_cast<size_t>(start_pos) * rot;
    return;
  }

  const size_t row_bytes = static_cast<size_t>(rot) * sizeof(float);
  req_cos_host_.assign(static_cast<size_t>(T) * rot, 0.0f);
  req_sin_host_.assign(static_cast<size_t>(T) * rot, 0.0f);
  const bool mrope_ready = spec_.inv_freq != nullptr && !spec_.mrope_section.empty();

  for (int ti = 0; ti < T; ++ti) {
    const int pos = start_pos + ti;
    float* cos_row = req_cos_host_.data() + static_cast<size_t>(ti) * rot;
    float* sin_row = req_sin_host_.data() + static_cast<size_t>(ti) * rot;
    if (has_mm && mrope_ready && pos >= 0 && pos < mm->prompt_len) {
      // 三轴 mRoPE：T/H/W 位置取自 mm.positions [3, prompt_len]，频率按 section 分配，
      // 与 CPU mrope_cos_sin（mm.cpp）及 Python ops/mrope.py 对拍。
      const int t = mm->positions[static_cast<size_t>(0) * mm->prompt_len + pos];
      const int hh = mm->positions[static_cast<size_t>(1) * mm->prompt_len + pos];
      const int ww = mm->positions[static_cast<size_t>(2) * mm->prompt_len + pos];
      mrope_cos_sin(t, hh, ww, spec_.inv_freq, half, spec_.mrope_section, cos_row, sin_row);
    } else {
      const int dpos = has_mm ? pos + req.rope_delta : pos;
      if (spec_.cos_table != nullptr && spec_.sin_table != nullptr && dpos >= 0 &&
          dpos < spec_.max_seq) {
        std::memcpy(cos_row, spec_.cos_table + static_cast<size_t>(dpos) * rot, row_bytes);
        std::memcpy(sin_row, spec_.sin_table + static_cast<size_t>(dpos) * rot, row_bytes);
      }
    }
  }

  void* cos_d = req_cos_dev_.ptr(static_cast<size_t>(T) * row_bytes);
  void* sin_d = req_sin_dev_.ptr(static_cast<size_t>(T) * row_bytes);
  req_cos_dev_.buf.copy_host_to_device_async(req_cos_host_.data(),
                                             static_cast<size_t>(T) * row_bytes,
                                             be_.device().stream());
  req_sin_dev_.buf.copy_host_to_device_async(req_sin_host_.data(),
                                             static_cast<size_t>(T) * row_bytes,
                                             be_.device().stream());
  cos_dev_out = static_cast<const float*>(cos_d);
  sin_dev_out = static_cast<const float*>(sin_d);
  (void)err;
}

void CorexQwen4Runner::init_weights_and_state() {
  // 稠密层/lm_head/router 固定高精度（INT8 per-row / F32）；W4G128 仅用于路由专家 experts_w4.bin。
  router_i8_ = env_flag_default("COFFIN_CX_Q4_ROUTER_I8", false);
  fuse_shared_ = env_flag_default("COFFIN_CX_Q4_FUSE_SHARED", true);
  if (const char* v = std::getenv("COFFIN_CX_Q4_SHARED_TPR"); v && *v) {
    shared_tpr_ = std::atoi(v);
  }
  if (const char* v = std::getenv("COFFIN_CX_Q4_OUT_TPR"); v && *v) {
    out_tpr_ = std::atoi(v);
  }
  if (const char* v = std::getenv("COFFIN_CX_Q4_MOE_DOWN_MODE"); v && *v) {
    moe_down_mode_ = std::atoi(v);
  }
  if (const char* v = std::getenv("COFFIN_CX_Q4_MOE_PREFILL_MODE"); v && *v) {
    moe_prefill_mode_ = std::atoi(v);
  }
  if (const char* v = std::getenv("COFFIN_CX_Q4_MOE_CB_MIN"); v && *v) {
    moe_cb_min_ = std::max(1, std::atoi(v));
  }
  if (const char* v = std::getenv("COFFIN_CX_Q4_MOE_BATCH_DQ"); v && *v) {
    moe_batch_dq_ = std::atoi(v);
  }
  moe_gu_f16_ = env_flag_default("COFFIN_CX_Q4_MOE_GU_F16", false);
  moe_gu_tpr32_ = env_flag_default("COFFIN_CX_Q4_MOE_GU_TPR32", true);
  persist_hc_ = env_flag_default("COFFIN_CX_Q4_PERSIST_HC", false) &&
                spec_.hc_count == 4 && spec_.hidden == 2048 && spec_.hc_lowrank == 256;
  if (const char* v = std::getenv("COFFIN_CX_Q4_PERSIST_HC_MODE"); v && *v) {
    persist_hc_mode_ = std::atoi(v);
    persist_hc_ = (persist_hc_mode_ > 0) &&
                  spec_.hc_count == 4 && spec_.hidden == 2048 && spec_.hc_lowrank == 256;
  } else if (persist_hc_) {
    persist_hc_mode_ = 2;
  }
  persist_router_ = env_flag_default("COFFIN_CX_Q4_PERSIST_ROUTER", false) && persist_hc_;
  router_64blk_ = env_flag_default("COFFIN_CX_Q4_ROUTER_64BLK", false);
  if (persist_hc_ || router_64blk_) {
    bar_ctrs_ = corex::CxDeviceBuffer(16 * sizeof(uint32_t));
    corex::detail::cudaMemsetAsync(bar_ctrs_.ptr(), 0, 16 * sizeof(uint32_t), be_.device().stream());
    bar_step_a_ = bar_step_m_ = bar_step_t_ = bar_step_r_ = 0;
  }

  // Embedding (BF16)
  if (spec_.embed_bf16) {
    const size_t eb = static_cast<size_t>(spec_.vocab) * spec_.hidden * sizeof(uint16_t);
    embed_bf16_ = corex::CxDeviceBuffer(eb);
    embed_bf16_.copy_host_to_device(spec_.embed_bf16, eb);
  }
  upload_linear(spec_.lm_head, lm_head_, false);
  upload_hyper(spec_.terminal, terminal_, false);

  // RoPE tables
  const size_t rope_bytes = static_cast<size_t>(spec_.max_seq) * spec_.rotary_dim * sizeof(float);
  if (rope_bytes > 0 && spec_.cos_table && spec_.sin_table) {
    cos_dev_ = corex::CxDeviceBuffer(rope_bytes);
    sin_dev_ = corex::CxDeviceBuffer(rope_bytes);
    cos_dev_.copy_host_to_device(spec_.cos_table, rope_bytes);
    sin_dev_.copy_host_to_device(spec_.sin_table, rope_bytes);
  }

  // PLE layer
  if (spec_.ple.enabled) {
    has_ple_ = true;
    ple_layer_idx_ = spec_.ple.layer_idx;
    const int hcH = spec_.hc_count * spec_.hidden;
    upload_linear(spec_.ple.key_proj, ple_key_proj_, false);
    upload_linear(spec_.ple.value_proj, ple_val_proj_, false);
    upload_f32(spec_.ple.norm_key, hcH, ple_norm_k_);
    upload_f32(spec_.ple.norm_query, hcH, ple_norm_q_);
    upload_f32(spec_.ple.norm_conv, hcH, ple_norm_c_);
    upload_f32(spec_.ple.conv_w, static_cast<size_t>(hcH) * spec_.ple.conv_kernel, ple_conv_w_);
    const size_t pstate_bytes = static_cast<size_t>(hcH) *
                                (spec_.ple.conv_kernel - 1) * spec_.ple.conv_dilation * sizeof(float);
    ple_conv_states_.resize(spec_.rows);
    for (int r = 0; r < spec_.rows; ++r) {
      ple_conv_states_[r] = corex::CxDeviceBuffer(pstate_bytes);
    }
    ple_conv_next_ = corex::CxDeviceBuffer(pstate_bytes);
  }

  // Layers (dense weights)
  const bool use_bf16_router = !router_i8_ && env_flag_default("COFFIN_CX_Q4_ROUTER_BF16", true);
  std::vector<uint16_t> router_weights;
  layers_.resize(spec_.num_layers);
  for (int li = 0; li < spec_.num_layers; ++li) {
    const Qwen4DeviceLayer& sl = spec_.layers[li];
    DevLayer& dl = layers_[li];
    dl.is_linear = sl.is_linear;
    upload_hyper(sl.attn_hc, dl.attn_hc, false);
    upload_hyper(sl.mlp_hc, dl.mlp_hc, false);
    if (sl.is_linear) {
      upload_linear(sl.qkvzb_a, dl.qkvzb_a, false);
      upload_linear(sl.lin_out, dl.lin_out, false);
      upload_f32(sl.lin_norm, sl.dv, dl.lin_norm);
      upload_f32(sl.conv_w, static_cast<size_t>(sl.conv_dim) * sl.kernel, dl.conv_w);
      upload_f32(sl.neg_expA, sl.num_v, dl.neg_expA);
      upload_f32(sl.dt_bias, sl.num_v, dl.dt_bias);
    } else {
      upload_linear(sl.qkv, dl.qkv, false);
      upload_linear(sl.o_proj, dl.o_proj, false);
      upload_f32(sl.q_norm, spec_.hd, dl.q_norm);
      upload_f32(sl.k_norm, spec_.hd, dl.k_norm);
    }
    upload_f32(sl.router, static_cast<size_t>(sl.E) * spec_.hidden, dl.router);
    if (use_bf16_router && sl.router && sl.E == 256 && spec_.hidden == 2048) {
      // q4pack stores BF16 checkpoint values expanded to F32. Keep the F32
      // prefill matrix and only compact layers that round-trip bit for bit.
      router_weights.resize(static_cast<size_t>(sl.E) * spec_.hidden);
      bool exact = true;
      for (size_t i = 0; i < router_weights.size(); ++i) {
        uint32_t bits;
        std::memcpy(&bits, sl.router + i, sizeof(bits));
        if (bits & 0xffffu) {
          exact = false;
          break;
        }
        router_weights[i] = static_cast<uint16_t>(bits >> 16);
      }
      if (exact) {
        const size_t bytes = router_weights.size() * sizeof(uint16_t);
        dl.router_bf16 = corex::CxDeviceBuffer(bytes);
        dl.router_bf16.copy_host_to_device(router_weights.data(), bytes);
      }
    }
    if (router_i8_ && sl.E > 0 && spec_.hidden > 0 && (spec_.hidden & 3) == 0) {
      dl.router_i8 = corex::CxDeviceBuffer(static_cast<size_t>(sl.E) * spec_.hidden);
      dl.router_s = corex::CxDeviceBuffer(static_cast<size_t>(sl.E) * sizeof(float));
      CxErrBuf qerr;
      qerr.check(coffin_quant_f32_to_i8_per_row(
                     dl.router.ptr(), dl.router_i8.ptr(), dl.router_s.ptr(),
                     sl.E, spec_.hidden, be_.device().stream(), qerr.buf, CX_ERR_LEN),
                 "quant_f32_to_i8_per_row(router)");
    }
    upload_linear(sl.shared_gu, dl.shared_gu, false);
    upload_linear(sl.shared_down, dl.shared_down, false);
    upload_f32(sl.shared_gate, spec_.hidden, dl.shared_gate);
  }

  // Stream pre-packed W4G128 routed experts directly from experts_w4.bin -> GPU VRAM!
  // For TP (tp_world_ > 1), CorexQwen4TpRunner loads experts_w4.bin once & slices across ranks.
  if (tp_world_ == 1 && !spec_.experts_w4_path.empty()) {
    std::FILE* fp = std::fopen(spec_.experts_w4_path.c_str(), "rb");
    if (!fp) throw std::runtime_error("CorexQwen4Runner: cannot open " + spec_.experts_w4_path);
    constexpr size_t CHUNK = 64 * 1024 * 1024;
    corex::CxPinnedBuffer stage(CHUNK);
    auto stream_upload = [&](int64_t off, size_t bytes, corex::CxDeviceBuffer& dst) {
      dst = corex::CxDeviceBuffer(bytes);
      if (std::fseek(fp, static_cast<long>(off), SEEK_SET) != 0) {
        std::fclose(fp);
        throw std::runtime_error("CorexQwen4Runner: fseek failed on experts_w4.bin");
      }
      size_t done = 0;
      while (done < bytes) {
        const size_t take = std::min(CHUNK, bytes - done);
        if (std::fread(stage.ptr(), 1, take, fp) != take) {
          std::fclose(fp);
          throw std::runtime_error("CorexQwen4Runner: short read on experts_w4.bin");
        }
        corex::detail::cudaMemcpy(static_cast<uint8_t*>(dst.ptr()) + done, stage.ptr(), take,
                                  corex::CX_MEMCPY_HOST_TO_DEVICE);
        done += take;
      }
    };
    for (int li = 0; li < spec_.num_layers; ++li) {
      const Qwen4DeviceLayer& sl = spec_.layers[li];
      DevLayer& dl = layers_[li];
      const size_t gu_w4_b = static_cast<size_t>(sl.E) * (2 * sl.I) * (spec_.hidden / 8) * 4;
      const size_t gu_gs_b = static_cast<size_t>(sl.E) * (2 * sl.I) * (spec_.hidden / 128) * 2;
      const size_t dn_w4_b = static_cast<size_t>(sl.E) * spec_.hidden * (sl.I / 8) * 4;
      const size_t dn_gs_b = static_cast<size_t>(sl.E) * spec_.hidden * (sl.I / 128) * 2;
      stream_upload(spec_.experts_gu_w4_off[li], gu_w4_b, dl.gu_w4);
      stream_upload(spec_.experts_gu_gs_off[li], gu_gs_b, dl.gu_gs);
      stream_upload(spec_.experts_dn_w4_off[li], dn_w4_b, dl.dn_w4);
      stream_upload(spec_.experts_dn_gs_off[li], dn_gs_b, dl.dn_gs);
    }
    std::fclose(fp);
  }

  // KV pools (int8 paged)
  if (spec_.kv && spec_.n_full > 0) {
    const int64_t ns = spec_.kv->num_slots();
    const size_t kv_b = static_cast<size_t>(ns) * spec_.nkv * spec_.hd;
    const size_t ks_b = static_cast<size_t>(ns) * spec_.nkv * sizeof(float);
    kv_pools_.resize(spec_.n_full);
    for (int p = 0; p < spec_.n_full; ++p) {
      kv_pools_[p].k = corex::CxDeviceBuffer(kv_b);
      kv_pools_[p].v = corex::CxDeviceBuffer(kv_b);
      kv_pools_[p].ks = corex::CxDeviceBuffer(ks_b);
      kv_pools_[p].vs = corex::CxDeviceBuffer(ks_b);
    }
    slot_resident_.assign(static_cast<size_t>(ns), 0);
  }

  // Linear attention states
  conv_states_.resize(static_cast<size_t>(spec_.rows) * spec_.n_linear);
  rec_states_.resize(static_cast<size_t>(spec_.rows) * spec_.n_linear);
  size_t max_conv_bytes = 0;
  for (int li = 0; li < spec_.num_layers; ++li) {
    const Qwen4DeviceLayer& sl = spec_.layers[li];
    if (!sl.is_linear) continue;
    const size_t cb = static_cast<size_t>(sl.conv_dim) * (sl.kernel - 1) * sizeof(float);
    const size_t rb = static_cast<size_t>(sl.num_v) * sl.dk * sl.dv * sizeof(float);
    max_conv_bytes = std::max(max_conv_bytes, cb);
    for (int r = 0; r < spec_.rows; ++r) {
      conv_states_[r * spec_.n_linear + sl.state_idx] = corex::CxDeviceBuffer(cb);
      rec_states_[r * spec_.n_linear + sl.state_idx] = corex::CxDeviceBuffer(rb);
    }
  }
  if (max_conv_bytes > 0) conv_next_ = corex::CxDeviceBuffer(max_conv_bytes);

  tok_pin_ = corex::CxPinnedBuffer(static_cast<size_t>(spec_.max_seq) * sizeof(int32_t));
  slots_pin_ = corex::CxPinnedBuffer(static_cast<size_t>(spec_.max_seq) * sizeof(int64_t));
  logits_pin_ = corex::CxPinnedBuffer(static_cast<size_t>(spec_.vocab) * sizeof(float));
  reset_all();
}

void CorexQwen4Runner::reset_all() {
  for (auto& b : conv_states_) {
    if (b.ptr()) corex::detail::cudaMemsetAsync(b.ptr(), 0, b.bytes(), be_.device().stream());
  }
  for (auto& b : rec_states_) {
    if (b.ptr()) corex::detail::cudaMemsetAsync(b.ptr(), 0, b.bytes(), be_.device().stream());
  }
  for (auto& b : ple_conv_states_) {
    if (b.ptr()) corex::detail::cudaMemsetAsync(b.ptr(), 0, b.bytes(), be_.device().stream());
  }
  std::fill(slot_resident_.begin(), slot_resident_.end(), 0);
  be_.device().synchronize();
}

void CorexQwen4Runner::reset_row(int row) {
  for (int i = 0; i < spec_.n_linear; ++i) {
    auto& cb = conv_states_[row * spec_.n_linear + i];
    auto& rb = rec_states_[row * spec_.n_linear + i];
    if (cb.ptr()) corex::detail::cudaMemsetAsync(cb.ptr(), 0, cb.bytes(), be_.device().stream());
    if (rb.ptr()) corex::detail::cudaMemsetAsync(rb.ptr(), 0, rb.bytes(), be_.device().stream());
  }
  if (row >= 0 && row < static_cast<int>(ple_conv_states_.size()) && ple_conv_states_[row].ptr()) {
    corex::detail::cudaMemsetAsync(ple_conv_states_[row].ptr(), 0,
                                   ple_conv_states_[row].bytes(), be_.device().stream());
  }
  be_.device().synchronize();
}

void CorexQwen4Runner::mark_kv_dirty() {
  // 设备 KV 池是真值：本 runner 不回写主机 PagedKVCache。radix 树持有的块在淘汰前
  // 不会被重新分配槽位，命中块的显存 KV 一直有效，因此这里无需作废任何东西。
}

void CorexQwen4Runner::verify_kv_prefix_resident(const int32_t* slot_row, int count) {
  if (slot_resident_.empty()) return;  // no paged KV pool
  for (int p = 0; p < count; ++p) {
    const int s = slot_row[p];
    if (s < 0 || s >= static_cast<int>(slot_resident_.size()) || !slot_resident_[s]) {
      throw std::runtime_error("CorexQwen4Runner: prefix KV slot " + std::to_string(s) +
                               " (pos " + std::to_string(p) + ") is not resident on device");
    }
  }
}

void CorexQwen4Runner::sync_state_to_host(int row, int layer_idx, float* conv_dst,
                                          float* rec_dst) {
  if (row < 0 || row >= spec_.rows) return;
  if (layer_idx < 0 || layer_idx >= spec_.num_layers) return;
  const Qwen4DeviceLayer& sl = spec_.layers[layer_idx];
  if (!sl.is_linear || sl.state_idx < 0) return;
  const size_t idx = static_cast<size_t>(row) * spec_.n_linear + sl.state_idx;
  if (idx >= conv_states_.size()) return;
  CXstream st = be_.device().stream();
  const float* csrc = static_cast<const float*>(conv_states_[idx].ptr());
  const float* rsrc = static_cast<const float*>(rec_states_[idx].ptr());
  const int ke = sl.kernel - 1;
  if (tp_world_ <= 1) {
    corex::checkCx(corex::detail::cudaMemcpyAsync(conv_dst, csrc, conv_states_[idx].bytes(),
                                                  corex::CX_MEMCPY_DEVICE_TO_HOST, st),
                   "qwen4 sync_state_to_host(conv)");
    corex::checkCx(corex::detail::cudaMemcpyAsync(rec_dst, rsrc, rec_states_[idx].bytes(),
                                                  corex::CX_MEMCPY_DEVICE_TO_HOST, st),
                   "qwen4 sync_state_to_host(rec)");
  } else {
    // 全量 conv 通道布局是 [q(kdim) | k(kdim) | v(vdim)]；本 rank 持有 q/k 头切片
    // [r*kd_s, (r+1)*kd_s) 与 v 头切片 [r*vd_s, (r+1)*vd_s)，按通道优先散列回全量缓冲。
    const int kd_s = sl.kdim, vd_s = sl.vdim;
    const int kd_f = kd_s * tp_world_;
    const size_t q_bytes = static_cast<size_t>(kd_s) * ke * sizeof(float);
    const size_t v_bytes = static_cast<size_t>(vd_s) * ke * sizeof(float);
    const size_t r = static_cast<size_t>(tp_rank_);
    const float* cq_src = csrc;
    const float* ck_src = csrc + static_cast<size_t>(kd_s) * ke;
    const float* cv_src = csrc + static_cast<size_t>(2 * kd_s) * ke;
    float* cq_dst = conv_dst + (r * kd_s) * ke;
    float* ck_dst = conv_dst + (static_cast<size_t>(kd_f) + r * kd_s) * ke;
    float* cv_dst = conv_dst + (2 * static_cast<size_t>(kd_f) + r * vd_s) * ke;
    corex::checkCx(corex::detail::cudaMemcpyAsync(cq_dst, cq_src, q_bytes,
                                                  corex::CX_MEMCPY_DEVICE_TO_HOST, st),
                   "qwen4 sync_state_to_host(conv.q)");
    corex::checkCx(corex::detail::cudaMemcpyAsync(ck_dst, ck_src, q_bytes,
                                                  corex::CX_MEMCPY_DEVICE_TO_HOST, st),
                   "qwen4 sync_state_to_host(conv.k)");
    corex::checkCx(corex::detail::cudaMemcpyAsync(cv_dst, cv_src, v_bytes,
                                                  corex::CX_MEMCPY_DEVICE_TO_HOST, st),
                   "qwen4 sync_state_to_host(conv.v)");
    const size_t rec_elems = static_cast<size_t>(sl.num_v) * sl.dk * sl.dv;
    corex::checkCx(corex::detail::cudaMemcpyAsync(rec_dst + r * rec_elems, rsrc,
                                                  rec_elems * sizeof(float),
                                                  corex::CX_MEMCPY_DEVICE_TO_HOST, st),
                   "qwen4 sync_state_to_host(rec.slice)");
  }
  be_.device().synchronize();
}

void CorexQwen4Runner::upload_state_from_host(int row, int layer_idx, const float* conv_src,
                                              const float* rec_src) {
  if (row < 0 || row >= spec_.rows) return;
  if (layer_idx < 0 || layer_idx >= spec_.num_layers) return;
  const Qwen4DeviceLayer& sl = spec_.layers[layer_idx];
  if (!sl.is_linear || sl.state_idx < 0) return;
  const size_t idx = static_cast<size_t>(row) * spec_.n_linear + sl.state_idx;
  if (idx >= conv_states_.size()) return;
  CXstream st = be_.device().stream();
  float* cdst = static_cast<float*>(conv_states_[idx].ptr());
  float* rdst = static_cast<float*>(rec_states_[idx].ptr());
  const int ke = sl.kernel - 1;
  if (tp_world_ <= 1) {
    corex::checkCx(corex::detail::cudaMemcpyAsync(cdst, conv_src, conv_states_[idx].bytes(),
                                                  corex::CX_MEMCPY_HOST_TO_DEVICE, st),
                   "qwen4 upload_state_from_host(conv)");
    corex::checkCx(corex::detail::cudaMemcpyAsync(rdst, rec_src, rec_states_[idx].bytes(),
                                                  corex::CX_MEMCPY_HOST_TO_DEVICE, st),
                   "qwen4 upload_state_from_host(rec)");
  } else {
    const int kd_s = sl.kdim, vd_s = sl.vdim;
    const int kd_f = kd_s * tp_world_;
    const size_t q_bytes = static_cast<size_t>(kd_s) * ke * sizeof(float);
    const size_t v_bytes = static_cast<size_t>(vd_s) * ke * sizeof(float);
    const size_t r = static_cast<size_t>(tp_rank_);
    const float* cq_src = conv_src + (r * kd_s) * ke;
    const float* ck_src = conv_src + (static_cast<size_t>(kd_f) + r * kd_s) * ke;
    const float* cv_src = conv_src + (2 * static_cast<size_t>(kd_f) + r * vd_s) * ke;
    float* cq_dst = cdst;
    float* ck_dst = cdst + static_cast<size_t>(kd_s) * ke;
    float* cv_dst = cdst + static_cast<size_t>(2 * kd_s) * ke;
    corex::checkCx(corex::detail::cudaMemcpyAsync(cq_dst, cq_src, q_bytes,
                                                  corex::CX_MEMCPY_HOST_TO_DEVICE, st),
                   "qwen4 upload_state_from_host(conv.q)");
    corex::checkCx(corex::detail::cudaMemcpyAsync(ck_dst, ck_src, q_bytes,
                                                  corex::CX_MEMCPY_HOST_TO_DEVICE, st),
                   "qwen4 upload_state_from_host(conv.k)");
    corex::checkCx(corex::detail::cudaMemcpyAsync(cv_dst, cv_src, v_bytes,
                                                  corex::CX_MEMCPY_HOST_TO_DEVICE, st),
                   "qwen4 upload_state_from_host(conv.v)");
    const size_t rec_elems = static_cast<size_t>(sl.num_v) * sl.dk * sl.dv;
    corex::checkCx(corex::detail::cudaMemcpyAsync(rdst, rec_src + r * rec_elems,
                                                  rec_elems * sizeof(float),
                                                  corex::CX_MEMCPY_HOST_TO_DEVICE, st),
                   "qwen4 upload_state_from_host(rec.slice)");
  }
  be_.device().synchronize();
}

void CorexQwen4Runner::sync_ple_state_to_host(int row, float* dst) {
  // PLE 在 TP 下各 rank 持有完全相同的全量状态，只需 rank 0 回拷。
  if (tp_world_ > 1 && tp_rank_ != 0) return;
  if (row < 0 || row >= static_cast<int>(ple_conv_states_.size())) return;
  if (!dst || !ple_conv_states_[row].ptr()) return;
  corex::checkCx(corex::detail::cudaMemcpyAsync(dst, ple_conv_states_[row].ptr(),
                                                ple_conv_states_[row].bytes(),
                                                corex::CX_MEMCPY_DEVICE_TO_HOST,
                                                be_.device().stream()),
                 "qwen4 sync_ple_state_to_host");
  be_.device().synchronize();
}

void CorexQwen4Runner::upload_ple_state_from_host(int row, const float* src) {
  if (row < 0 || row >= static_cast<int>(ple_conv_states_.size())) return;
  if (!src || !ple_conv_states_[row].ptr()) return;
  corex::checkCx(corex::detail::cudaMemcpyAsync(ple_conv_states_[row].ptr(), src,
                                                ple_conv_states_[row].bytes(),
                                                corex::CX_MEMCPY_HOST_TO_DEVICE,
                                                be_.device().stream()),
                 "qwen4 upload_ple_state_from_host");
  be_.device().synchronize();
}

// Persistent prefix cache: canonical KV block image (host side) 
// Per layer p (full-attention layers in kv_pools_ order), per physical block b
// (slots [b*bs, (b+1)*bs)):
//   k  int8 [bs][nkv_full][hd]
//   v  int8 [bs][nkv_full][hd]
//   ks f32  [bs][nkv_full]
//   vs f32  [bs][nkv_full]
// Device pools are slot-major [num_slots][nkv_s][hd]; under TP each rank holds
// its own (kh_start_, nkv_s) head shard, so export gathers/scatters rows and
// exactly one rank per distinct kh_start_ writes the shared host image (ranks
// sharing a kv head compute identical values); import lets every rank upload
// its own shard from the same full image.
size_t CorexQwen4Runner::kv_block_bytes() const {
  if (!spec_.kv || spec_.n_full <= 0 || kv_pools_.empty()) return 0;
  const size_t bs = static_cast<size_t>(spec_.kv->block_size());
  const size_t nf = static_cast<size_t>(full_nkv_);
  const size_t hd = static_cast<size_t>(spec_.hd);
  const size_t per_layer = 2 * (bs * nf * hd + bs * nf * sizeof(float));
  return per_layer * static_cast<size_t>(spec_.n_full);
}

bool CorexQwen4Runner::kv_block_ok(int block_id, int* bs_out) const {
  if (!spec_.kv || spec_.n_full <= 0 || kv_pools_.empty()) return false;
  const int bs = spec_.kv->block_size();
  if (bs <= 0 || block_id < 0 || (block_id + 1) * bs > spec_.kv->num_slots()) return false;
  if (spec_.nkv <= 0 || kh_start_ < 0 || kh_start_ + spec_.nkv > full_nkv_) return false;
  if (bs_out) *bs_out = bs;
  return true;
}

bool CorexQwen4Runner::export_kv_block_to_host(int block_id, void* dst) {
  int bs = 0;
  if (!dst || !kv_block_ok(block_id, &bs)) return false;
  const int ns = spec_.nkv;
  const int nf = full_nkv_;
  const int hd = spec_.hd;
  const size_t slot0 = static_cast<size_t>(block_id) * bs;
  const size_t lk_full = static_cast<size_t>(bs) * nf * hd;
  const size_t lks_full = static_cast<size_t>(bs) * nf * sizeof(float);
  const size_t layer_bytes = 2 * (lk_full + lks_full);
  const size_t off_v = slot0 * static_cast<size_t>(ns) * hd;      // bytes into k/v
  const size_t off_s = slot0 * static_cast<size_t>(ns) * sizeof(float);  // bytes into ks/vs
  CXstream st = be_.device().stream();
  char* out = static_cast<char*>(dst);
  try {
    if (tp_world_ <= 1) {
      for (int p = 0; p < spec_.n_full; ++p) {
        DevKVPool& pool = kv_pools_[p];
        char* lp = out + static_cast<size_t>(p) * layer_bytes;
        corex::checkCx(corex::detail::cudaMemcpyAsync(
                           lp, static_cast<const char*>(pool.k.ptr()) + off_v, lk_full,
                           corex::CX_MEMCPY_DEVICE_TO_HOST, st),
                       "qwen4 export_kv(k)");
        corex::checkCx(corex::detail::cudaMemcpyAsync(
                           lp + lk_full, static_cast<const char*>(pool.v.ptr()) + off_v, lk_full,
                           corex::CX_MEMCPY_DEVICE_TO_HOST, st),
                       "qwen4 export_kv(v)");
        corex::checkCx(corex::detail::cudaMemcpyAsync(
                           lp + 2 * lk_full, static_cast<const char*>(pool.ks.ptr()) + off_s,
                           lks_full, corex::CX_MEMCPY_DEVICE_TO_HOST, st),
                       "qwen4 export_kv(ks)");
        corex::checkCx(corex::detail::cudaMemcpyAsync(
                           lp + 2 * lk_full + lks_full,
                           static_cast<const char*>(pool.vs.ptr()) + off_s, lks_full,
                           corex::CX_MEMCPY_DEVICE_TO_HOST, st),
                       "qwen4 export_kv(vs)");
      }
    } else {
      const int rep = (tp_world_ > nf && nf > 0) ? (tp_world_ / nf) : 1;
      const bool writer = (tp_rank_ % rep) == 0;
      if (writer) {
        const size_t sl_k = static_cast<size_t>(bs) * ns * hd;
        const size_t sl_s = static_cast<size_t>(bs) * ns;
        std::vector<uint8_t> tk(sl_k), tv(sl_k);
        std::vector<float> tks(sl_s), tvs(sl_s);
        for (int p = 0; p < spec_.n_full; ++p) {
          DevKVPool& pool = kv_pools_[p];
          char* lp = out + static_cast<size_t>(p) * layer_bytes;
          corex::checkCx(corex::detail::cudaMemcpyAsync(
                             tk.data(), static_cast<const char*>(pool.k.ptr()) + off_v, sl_k,
                             corex::CX_MEMCPY_DEVICE_TO_HOST, st),
                         "qwen4 export_kv(k,tp)");
          corex::checkCx(corex::detail::cudaMemcpyAsync(
                             tv.data(), static_cast<const char*>(pool.v.ptr()) + off_v, sl_k,
                             corex::CX_MEMCPY_DEVICE_TO_HOST, st),
                         "qwen4 export_kv(v,tp)");
          corex::checkCx(corex::detail::cudaMemcpyAsync(
                             tks.data(), static_cast<const char*>(pool.ks.ptr()) + off_s, sl_s,
                             corex::CX_MEMCPY_DEVICE_TO_HOST, st),
                         "qwen4 export_kv(ks,tp)");
          corex::checkCx(corex::detail::cudaMemcpyAsync(
                             tvs.data(), static_cast<const char*>(pool.vs.ptr()) + off_s, sl_s,
                             corex::CX_MEMCPY_DEVICE_TO_HOST, st),
                         "qwen4 export_kv(vs,tp)");
          be_.device().synchronize();
          for (int i = 0; i < bs; ++i) {
            const size_t dst_row =
                (static_cast<size_t>(i) * nf + static_cast<size_t>(kh_start_)) * hd;
            const size_t src_row = static_cast<size_t>(i) * ns * hd;
            std::memcpy(lp + dst_row, tk.data() + src_row, static_cast<size_t>(ns) * hd);
            std::memcpy(lp + lk_full + dst_row, tv.data() + src_row,
                        static_cast<size_t>(ns) * hd);
            const size_t ds = static_cast<size_t>(i) * nf + static_cast<size_t>(kh_start_);
            const size_t ss = static_cast<size_t>(i) * ns;
            std::memcpy(lp + 2 * lk_full + ds * sizeof(float), tks.data() + ss,
                        static_cast<size_t>(ns) * sizeof(float));
            std::memcpy(lp + 2 * lk_full + lks_full + ds * sizeof(float), tvs.data() + ss,
                        static_cast<size_t>(ns) * sizeof(float));
          }
        }
      }
    }
    be_.device().synchronize();
  } catch (const std::exception&) {
    return false;
  }
  for (int i = 0; i < bs; ++i) {
    const size_t s = slot0 + static_cast<size_t>(i);
    if (s < slot_resident_.size()) slot_resident_[s] = 1;
  }
  return true;
}

bool CorexQwen4Runner::import_kv_block_from_host(int block_id, const void* src) {
  int bs = 0;
  if (!src || !kv_block_ok(block_id, &bs)) return false;
  const int ns = spec_.nkv;
  const int nf = full_nkv_;
  const int hd = spec_.hd;
  const size_t slot0 = static_cast<size_t>(block_id) * bs;
  const size_t lk_full = static_cast<size_t>(bs) * nf * hd;
  const size_t lks_full = static_cast<size_t>(bs) * nf * sizeof(float);
  const size_t layer_bytes = 2 * (lk_full + lks_full);
  const size_t off_v = slot0 * static_cast<size_t>(ns) * hd;
  const size_t off_s = slot0 * static_cast<size_t>(ns) * sizeof(float);
  CXstream st = be_.device().stream();
  const char* in = static_cast<const char*>(src);
  try {
    if (tp_world_ <= 1) {
      for (int p = 0; p < spec_.n_full; ++p) {
        DevKVPool& pool = kv_pools_[p];
        const char* lp = in + static_cast<size_t>(p) * layer_bytes;
        corex::checkCx(corex::detail::cudaMemcpyAsync(
                           static_cast<char*>(pool.k.ptr()) + off_v, lp, lk_full,
                           corex::CX_MEMCPY_HOST_TO_DEVICE, st),
                       "qwen4 import_kv(k)");
        corex::checkCx(corex::detail::cudaMemcpyAsync(
                           static_cast<char*>(pool.v.ptr()) + off_v, lp + lk_full, lk_full,
                           corex::CX_MEMCPY_HOST_TO_DEVICE, st),
                       "qwen4 import_kv(v)");
        corex::checkCx(corex::detail::cudaMemcpyAsync(
                           static_cast<char*>(pool.ks.ptr()) + off_s, lp + 2 * lk_full, lks_full,
                           corex::CX_MEMCPY_HOST_TO_DEVICE, st),
                       "qwen4 import_kv(ks)");
        corex::checkCx(corex::detail::cudaMemcpyAsync(
                           static_cast<char*>(pool.vs.ptr()) + off_s, lp + 2 * lk_full + lks_full,
                           lks_full, corex::CX_MEMCPY_HOST_TO_DEVICE, st),
                       "qwen4 import_kv(vs)");
      }
      be_.device().synchronize();
    } else {
      const size_t sl_k = static_cast<size_t>(bs) * ns * hd;
      const size_t sl_s = static_cast<size_t>(bs) * ns;
      std::vector<uint8_t> tk(sl_k), tv(sl_k);
      std::vector<float> tks(sl_s), tvs(sl_s);
      for (int p = 0; p < spec_.n_full; ++p) {
        DevKVPool& pool = kv_pools_[p];
        const char* lp = in + static_cast<size_t>(p) * layer_bytes;
        for (int i = 0; i < bs; ++i) {
          const size_t src_row =
              (static_cast<size_t>(i) * nf + static_cast<size_t>(kh_start_)) * hd;
          const size_t dst_row = static_cast<size_t>(i) * ns * hd;
          std::memcpy(tk.data() + dst_row, lp + src_row, static_cast<size_t>(ns) * hd);
          std::memcpy(tv.data() + dst_row, lp + lk_full + src_row,
                      static_cast<size_t>(ns) * hd);
          const size_t ss = static_cast<size_t>(i) * nf + static_cast<size_t>(kh_start_);
          const size_t ds = static_cast<size_t>(i) * ns;
          std::memcpy(tks.data() + ds, lp + 2 * lk_full + ss * sizeof(float),
                      static_cast<size_t>(ns) * sizeof(float));
          std::memcpy(tvs.data() + ds, lp + 2 * lk_full + lks_full + ss * sizeof(float),
                      static_cast<size_t>(ns) * sizeof(float));
        }
        corex::checkCx(corex::detail::cudaMemcpyAsync(
                           static_cast<char*>(pool.k.ptr()) + off_v, tk.data(), sl_k,
                           corex::CX_MEMCPY_HOST_TO_DEVICE, st),
                       "qwen4 import_kv(k,tp)");
        corex::checkCx(corex::detail::cudaMemcpyAsync(
                           static_cast<char*>(pool.v.ptr()) + off_v, tv.data(), sl_k,
                           corex::CX_MEMCPY_HOST_TO_DEVICE, st),
                       "qwen4 import_kv(v,tp)");
        corex::checkCx(corex::detail::cudaMemcpyAsync(
                           static_cast<char*>(pool.ks.ptr()) + off_s, tks.data(), sl_s,
                           corex::CX_MEMCPY_HOST_TO_DEVICE, st),
                       "qwen4 import_kv(ks,tp)");
        corex::checkCx(corex::detail::cudaMemcpyAsync(
                           static_cast<char*>(pool.vs.ptr()) + off_s, tvs.data(), sl_s,
                           corex::CX_MEMCPY_HOST_TO_DEVICE, st),
                       "qwen4 import_kv(vs,tp)");
        be_.device().synchronize();
      }
    }
  } catch (const std::exception&) {
    return false;
  }
  for (int i = 0; i < bs; ++i) {
    const size_t s = slot0 + static_cast<size_t>(i);
    if (s < slot_resident_.size()) slot_resident_[s] = 1;
  }
  return true;
}

CorexQwen4Runner::I32Tile CorexQwen4Runner::gemm_i8_tile(
    const CachedWeight& cw, const void* xq, int64_t m, int64_t n0) {
  const int64_t N = cw.n;
  const int64_t K = cw.k;
  const W8Mode mode = get_w8_mode();
  const int8_t* w_kn = (mode != W8Mode::TN && N <= CX_LIB_MAX_N) ? be_.ensure_w_kn(cw) : nullptr;
  const int64_t nb = std::min<int64_t>(N - n0, CX_LIB_MAX_N);
  const int64_t ldc = (w_kn != nullptr) ? pick_i8_ldc(N, K) : nb;
  void* cbuf = pf_c_i32_.ptr(static_cast<size_t>(m) * ldc * sizeof(int32_t));
  int grc = -1;
  if (mode == W8Mode::NN && w_kn != nullptr) {
    grc = be_.cublas().gemm_ex_i8_nn(w_kn + n0, static_cast<const int8_t*>(xq),
                                     static_cast<int32_t*>(cbuf), static_cast<int>(m),
                                     static_cast<int>(nb), static_cast<int>(K),
                                     static_cast<int>(ldc), be_.device().stream());
  } else {
    grc = be_.cublas().gemm_ex_i8_tn(
        static_cast<const int8_t*>(cw.w.ptr()) + n0 * K,
        static_cast<const int8_t*>(xq), static_cast<int32_t*>(cbuf),
        static_cast<int>(m), static_cast<int>(nb), static_cast<int>(K),
        be_.device().stream());
  }
  if (grc != 0) throw corex::CxError("CorexQwen4Runner: cublas int8 GEMM failed");
  const int64_t cur_ldc = (mode == W8Mode::NN && w_kn != nullptr) ? ldc : nb;
  return {cbuf, static_cast<int>(cur_ldc)};
}

void CorexQwen4Runner::gemm_i8_preq(const CachedWeight& cw, const void* xq, const void* xs,
                                    int64_t m, void* y_f32, CxErrBuf& err) {
  void* st = be_.device().stream();
  const int64_t N = cw.n;
  for (int64_t n0 = 0; n0 < N; n0 += CX_LIB_MAX_N) {
    const int64_t nb = std::min<int64_t>(CX_LIB_MAX_N, N - n0);
    const auto tile = gemm_i8_tile(cw, xq, m, n0);
    err.check(coffin_w8a8_epilogue_ldc(
                  tile.data, xs, static_cast<const float*>(cw.s.ptr()) + n0,
                  static_cast<float*>(y_f32) + n0, m, nb, tile.ldc, N, CX_KF32,
                  st, err.buf, CX_ERR_LEN),
              "w8a8_epilogue_ldc");
  }
}

void CorexQwen4Runner::lin_decode(const CachedWeight& cw, const void* x_f16, const void* x_f32,
                                  void* y_f32, bool allow_w4, CxErrBuf& err) {
  void* st = be_.device().stream();
  if (allow_w4 && cw.w4.ptr() != nullptr && x_f16 != nullptr) {
    if (out_tpr_ != 0 && cw.n <= 4096 && cw.k >= 4096) {
      // BI-V100 atgp9: TPR128 eliminates tail waves for K>=4096, N<=4096 (lin_out / o_proj).
      err.check(coffin_gemv_i4_g128_h2_tpr128(cw.w4.ptr(), cw.w4_gs.ptr(), x_f16,
                                              cw.n, cw.k, y_f32, st, err.buf, CX_ERR_LEN),
                "gemv_i4_g128_h2_tpr128");
    } else {
      err.check(coffin_gemv_i4_g128_h2(cw.w4.ptr(), cw.w4_gs.ptr(), x_f16,
                                       cw.n, cw.k, y_f32, st, err.buf, CX_ERR_LEN),
                "gemv_i4_g128_h2");
    }
  } else if (x_f32 != nullptr) {
    const bool o_proj = cw.n == 2048 && cw.k == 4096;
    err.check(coffin_gemv_nk_i8(cw.w.ptr(), x_f32, CX_KF32, cw.s.ptr(),
                                cw.n, cw.k, y_f32, o_proj ? 256 : 128, 4,
                                (o_proj || cw.n >= 2560) ? 2 : 1,
                                st, err.buf, CX_ERR_LEN),
              "gemv_nk_i8");
  } else if (x_f16 != nullptr) {
    // Convert x_f16 -> temporary f32 via pf_c_i32_ scratch (always big enough)
    void* xf32 = pf_c_i32_.ptr(static_cast<size_t>(cw.k) * sizeof(float));
    err.check(coffin_f16_to_f32(x_f16, xf32, cw.k, st, err.buf, CX_ERR_LEN), "f16_to_f32(lin)");
    err.check(coffin_gemv_nk_i8(cw.w.ptr(), xf32, CX_KF32, cw.s.ptr(),
                                cw.n, cw.k, y_f32, 128, 4, (cw.n >= 2560 ? 2 : 1),
                                st, err.buf, CX_ERR_LEN),
              "gemv_nk_i8(from_f16)");
  }
}

void CorexQwen4Runner::lin_prefill(const CachedWeight& cw, const void* x_f32, int64_t m,
                                   void* y_f32, CxErrBuf& err) {
  void* st = be_.device().stream();
  if (m > 8 && be_.cublas().available() && (cw.k % 128) == 0) {
    void* xq = pf_xq_.ptr(static_cast<size_t>(m) * cw.k);
    void* xs = pf_xs_.ptr(static_cast<size_t>(m) * sizeof(float));
    err.check(coffin_quant_act_i8(x_f32, xq, xs, m, cw.k, CX_KF32, st, err.buf, CX_ERR_LEN),
              "quant_act_i8");
    gemm_i8_preq(cw, xq, xs, m, y_f32, err);
  } else {
    err.check(coffin_gemm_seq_i8(cw.w.ptr(), x_f32, CX_KF32, cw.s.ptr(), m, cw.n, cw.k,
                                 y_f32, 128, (cw.n >= 2560 ? 2 : 1), st, err.buf, CX_ERR_LEN),
              "gemm_seq_i8");
  }
}

VerifyResult CorexQwen4Runner::run(const ForwardRequest& req, int keep, bool want_hidden,
                                   const uint16_t* ple_emb_bf16) {
  CxErrBuf err;
  void* st = be_.device().stream();
  const int T = static_cast<int>(req.tokens.size());
  const int H = spec_.hidden;
  const int hc = spec_.hc_count;
  const int hcH = hc * H;
  const int R = spec_.hc_lowrank;
  const bool split_vocab = T == 1 && tp_bus_ && tp_bus_->decode_vocab;
  const int V = split_vocab ? tp_bus_->decode_vocab : spec_.vocab;
  const int nh = spec_.nh;
  const int nkv = spec_.nkv;
  const int hd = spec_.hd;
  const int rep = nh / std::max(1, nkv);
  const int rot = spec_.rotary_dim;
  const int row = req.row;
  const int start_pos = req.start_pos;
  const int ctx_len = start_pos + T;
  keep = std::max(1, std::min(keep, T));

  static const bool prof_d = env_flag_default("COFFIN_COREX_PROF", false);
  static const bool prof_pf = env_flag_default("COFFIN_COREX_PROF_PF", false);
  const bool do_prof = (tp_rank_ == 0) && ((T == 1 && prof_d) || (T > 1 && prof_pf));
  enum { P_EMB = 0, P_PLE, P_AHC, P_QKVZBA, P_DELTA, P_LOUT, P_QKV, P_ATTN, P_OPROJ,
         P_AR_A, P_MHC, P_ROUTER, P_MOE_GU, P_MOE_DN, P_SHARED, P_AR_M, P_INJ, P_TERM, P_LM, P_N };
  static double p_sum[P_N] = {0};
  static int p_steps = 0;
  static int p_last_T = 0;
  if (do_prof && T != p_last_T) { std::memset(p_sum, 0, sizeof(p_sum)); p_steps = 0; p_last_T = T; }
  std::vector<CXevent> ev_pool;
  auto p_rec = [&]() -> CXevent {
    CXevent e = nullptr;
    corex::detail::cudaEventCreate(&e);
    corex::detail::cudaEventRecord(e, be_.device().stream());
    ev_pool.push_back(e);
    return e;
  };
  struct PRange { int id; CXevent a, b; };
  std::vector<PRange> pranges;
  CXevent cur_a = nullptr;
  auto p_start = [&]() { if (do_prof) cur_a = p_rec(); };
  auto p_end = [&](int id) { if (do_prof) pranges.push_back({id, cur_a, p_rec()}); };

  verify_kv_prefix_resident(req.slot_row, start_pos);

  // Upload token IDs and slot table via pinned staging.
  tok_host_.assign(req.tokens.begin(), req.tokens.end());
  std::memcpy(tok_pin_.ptr(), tok_host_.data(), static_cast<size_t>(T) * sizeof(int32_t));
  void* tok_d = tok_dev_.ptr(static_cast<size_t>(T) * sizeof(int32_t));
  corex::detail::cudaMemcpyAsync(tok_d, tok_pin_.ptr(), static_cast<size_t>(T) * sizeof(int32_t),
                                 corex::CX_MEMCPY_HOST_TO_DEVICE, be_.device().stream());

  slots_host_.resize(ctx_len);
  for (int i = 0; i < ctx_len; ++i) slots_host_[i] = req.slot_row[i];
  std::memcpy(slots_pin_.ptr(), slots_host_.data(), static_cast<size_t>(ctx_len) * sizeof(int64_t));
  void* slots_d = slots_dev_.ptr(static_cast<size_t>(ctx_len) * sizeof(int64_t));
  corex::detail::cudaMemcpyAsync(slots_d, slots_pin_.ptr(), static_cast<size_t>(ctx_len) * sizeof(int64_t),
                                 corex::CX_MEMCPY_HOST_TO_DEVICE, be_.device().stream());
  const void* cur_slots = static_cast<const int64_t*>(slots_d) + start_pos;

  // Upload PLE n-gram rows gathered from host mmap'd shards (4 KB/tok!).
  void* ple_emb_f32_d = nullptr;
  if (has_ple_ && ple_emb_bf16 != nullptr) {
    const size_t n_el = static_cast<size_t>(T) * spec_.ple.ple_dim;
    void* pb = ple_emb_bf16_.ptr(n_el * sizeof(uint16_t));
    corex::detail::cudaMemcpyAsync(pb, ple_emb_bf16, n_el * sizeof(uint16_t),
                                   corex::CX_MEMCPY_HOST_TO_DEVICE, be_.device().stream());
    ple_emb_f32_d = ple_emb_f32_.ptr(n_el * sizeof(float));
    err.check(coffin_bf16_to_f32(pb, ple_emb_f32_d, static_cast<long long>(n_el),
                                 st, err.buf, CX_ERR_LEN),
              "bf16_to_f32(ple)");
  }

  // Allocate main workspaces
  void* x_d = x_.ptr(static_cast<size_t>(T) * hcH * sizeof(float));
  void* x_next_d = x_next_.ptr(static_cast<size_t>(T) * hcH * sizeof(float));
  void* xn_d = xn_.ptr(static_cast<size_t>(T) * hcH * sizeof(float));
  void* xn_f16_d = (T == 1) ? xn_f16_.ptr(static_cast<size_t>(hcH) * 2) : nullptr;
  void* xn_q_d = (T > 1) ? xn_q_.ptr(static_cast<size_t>(T) * hcH) : nullptr;
  void* xn_s_d = (T > 1) ? xn_s_.ptr(static_cast<size_t>(T) * sizeof(float)) : nullptr;
  void* low_f16_d = (T == 1) ? hc_low_f16_.ptr(static_cast<size_t>(R) * 2) : nullptr;
  void* low_f32_d = (T > 1) ? hc_low_f32_.ptr(static_cast<size_t>(T) * R * sizeof(float)) : nullptr;
  void* low_q_d = (T > 1) ? hc_low_q_.ptr(static_cast<size_t>(T) * R) : nullptr;
  void* low_s_d = (T > 1) ? hc_low_s_.ptr(static_cast<size_t>(T) * sizeof(float)) : nullptr;
  void* inj_d = hc_inject_.ptr(static_cast<size_t>(T) * hc * sizeof(float));
  void* mix_d = mixed_.ptr(static_cast<size_t>(T) * H * sizeof(float));
  void* mix_f16_d = mixed_f16_.ptr(static_cast<size_t>(T) * H * 2);
  void* mix_q_d = (T > 1) ? mixed_q_.ptr(static_cast<size_t>(T) * H) : nullptr;
  void* mix_s_d = (T > 1) ? mixed_s_.ptr(static_cast<size_t>(T) * sizeof(float)) : nullptr;
  const bool mapped = T == 1 && tp_bus_ && tp_bus_->mapped_decode;
  void* reduced = h_.ptr(static_cast<size_t>(T) * H * sizeof(float));
  void* h_d = mapped ? tp_bus_->mapped_device[tp_rank_][tp_rank_] : reduced;

  auto dbg_dump = [&](const char* name, const void* ptr, int n) {
    static const bool dbg = env_flag_default("COFFIN_CX_Q4_DBG", false);
    if (!dbg || tp_rank_ != 0 || !ptr || n <= 0) return;
    if (start_pos != 0 || T != 1) return;
    be_.device().synchronize();
    std::vector<float> h(n);
    corex::detail::cudaMemcpy(h.data(), ptr, static_cast<size_t>(n) * sizeof(float),
                              corex::CX_MEMCPY_DEVICE_TO_HOST);
    double sum = 0, sq = 0;
    float mx = 0;
    int nnan = 0;
    for (int i = 0; i < n; ++i) {
      if (!std::isfinite(h[i])) { ++nnan; continue; }
      sum += h[i]; sq += static_cast<double>(h[i]) * h[i];
      mx = std::max(mx, std::fabs(h[i]));
    }
    double mean = sum / std::max(1, n - nnan);
    double var = std::max(0.0, sq / std::max(1, n - nnan) - mean * mean);
    std::fprintf(stderr, "[q4dbg] %-22s n=%-6d mean=%+.5f std=%.5f max=%.5f nan=%d f4=[%.4f,%.4f,%.4f,%.4f]\n",
                 name, n, mean, std::sqrt(var), mx, nnan,
                 n > 0 ? h[0] : 0, n > 1 ? h[1] : 0, n > 2 ? h[2] : 0, n > 3 ? h[3] : 0);
    std::fflush(stderr);
  };
  auto dbg_dump_i32 = [&](const char* name, const void* ptr, int n) {
    static const bool dbg = env_flag_default("COFFIN_CX_Q4_DBG", false);
    if (!dbg || !ptr || n <= 0 || start_pos != 0 || T != 1) return;
    be_.device().synchronize();
    std::vector<int32_t> h(n);
    corex::detail::cudaMemcpy(h.data(), ptr, static_cast<size_t>(n) * sizeof(int32_t),
                              corex::CX_MEMCPY_DEVICE_TO_HOST);
    std::fprintf(stderr, "[q4dbg] %-22s [", name);
    for (int i = 0; i < n; ++i) std::fprintf(stderr, "%s%d", i ? "," : "", h[i]);
    std::fprintf(stderr, "]\n");
    std::fflush(stderr);
  };

  // Embed lookup + repeat across hc=4 streams
  p_start();
  err.check(coffin_embed_lookup_bf16_repeat(embed_bf16_.ptr(), tok_d, x_d, T, H, hc,
                                            st, err.buf, CX_ERR_LEN),
            "embed_lookup_bf16_repeat");
  // 多模态图像嵌入覆写：按 spans 与当前块 [start_pos, start_pos+T) 求交，
  // 把 mm->embeds 的重叠行上传并覆写到 4 路残差流（占位 token 文本嵌入被替换）。
  if (const MMInput* mm = req.mm.get(); mm != nullptr && mm->has_image()) {
    int embed_row_base = 0;
    for (const auto& sp : mm->spans) {
      const int span_len = sp.second - sp.first;
      const int a = std::max(sp.first, start_pos);
      const int b = std::min(sp.second, start_pos + T);
      if (b > a) {
        const int count = b - a;
        const int local_start = a - start_pos;
        const int embed_row = embed_row_base + (a - sp.first);
        const size_t rows_avail = mm->embeds.size() / static_cast<size_t>(H);
        if (static_cast<size_t>(embed_row + count) > rows_avail) {
          throw std::runtime_error("CorexQwen4Runner: mm embeds row count mismatch");
        }
        const size_t bytes = static_cast<size_t>(count) * H * sizeof(float);
        void* emb_d = mm_emb_dev_.ptr(bytes);
        corex::detail::cudaMemcpyAsync(
            emb_d, mm->embeds.data() + static_cast<size_t>(embed_row) * H, bytes,
            corex::CX_MEMCPY_HOST_TO_DEVICE, be_.device().stream());
        err.check(coffin_vision_overwrite_embed_f32(x_d, emb_d, local_start, count, 0, H, hc,
                                                    st, err.buf, CX_ERR_LEN),
                  "vision_overwrite_embed");
      }
      embed_row_base += span_len;
    }
  }
  p_end(P_EMB);
  dbg_dump("emb_x", x_d, hcH);

  // Track whether xn/xn_f16/xn_q for the NEXT hyper-connection was already computed by a fused inject+rms!
  bool xn_ready = false;

  auto run_hc_read = [&](const OwnedHyper& hc_w, bool want_mix_q) {
    if (T == 1 && (hcH & 3) == 0 && (R & 3) == 0 &&
        hc_w.down.cw.w.ptr() && hc_w.up.cw.w.ptr()) {
      // Full-precision INT8 hyper-connection decode: 2 fused kernels (down+write, up+mix->f32+f16),
      // replacing 5 kernels (rms, gemv_down, silu, gemv_up, write_gate, up_mix).
      if (!xn_ready) {
        err.check(coffin_grouped_rms_zero_multi(x_d, hc_w.gain.ptr(), xn_d, nullptr,
                                                nullptr, nullptr, nullptr, T, hc, H,
                                                spec_.rms_eps, st, err.buf, CX_ERR_LEN),
                  "grouped_rms_zero_multi(dec_i8)");
      }
      void* lf = hc_low_f32_.ptr(static_cast<size_t>(R) * sizeof(float));
      err.check(coffin_hc_down_write_i8_decode(
                    hc_w.down.cw.w.ptr(), hc_w.down.cw.s.ptr(),
                    hc_w.has_write ? hc_w.write.ptr() : nullptr,
                    xn_d, lf, hc_w.has_write ? inj_d : nullptr,
                    R, hc, hcH, st, err.buf, CX_ERR_LEN),
                "hc_down_write_i8_decode");
      err.check(coffin_hc_up_mix_i8_decode(
                    hc_w.up.cw.w.ptr(), hc_w.up.cw.s.ptr(),
                    lf, xn_d, mix_f16_d, mix_d, hc, H, R, st, err.buf, CX_ERR_LEN),
                "hc_up_mix_i8_decode");
    } else if (T > 1 && be_.cublas().available() && (hcH % 128) == 0 && (R % 128) == 0) {
      if (!xn_ready) {
        err.check(coffin_grouped_rms_zero_multi(x_d, hc_w.gain.ptr(), xn_d, nullptr,
                                                nullptr, xn_q_d, xn_s_d, T, hc, H,
                                                spec_.rms_eps, st, err.buf, CX_ERR_LEN),
                  "grouped_rms_zero_multi(pf)");
      }
      gemm_i8_preq(hc_w.down.cw, xn_q_d, xn_s_d, T, low_f32_d, err);
      err.check(coffin_silu_scale_quant_i8(low_f32_d, 1.0f / static_cast<float>(hc),
                                           low_q_d, low_s_d, T, R, st, err.buf, CX_ERR_LEN),
                "silu_scale_quant_i8");
      // Keep the original FP32 epilogue for short sequences and the terminal mixer.
      const bool fuse_up = want_mix_q && hc == 4 && H == 2048;
      void* up_f32_d = nullptr;
      if (fuse_up) {
        const auto up = gemm_i8_tile(hc_w.up.cw, low_q_d, T, 0);
        err.check(coffin_q4_hc_mix_i32(up.data, up.ldc, low_s_d, hc_w.up.cw.s.ptr(), xn_d,
                                       mix_d, mix_f16_d, mix_q_d, mix_s_d, T, st, err.buf, CX_ERR_LEN),
                  "q4_hc_mix_i32");
      } else {
        up_f32_d = hc_up_f32_.ptr(static_cast<size_t>(T) * hcH * sizeof(float));
        gemm_i8_preq(hc_w.up.cw, low_q_d, low_s_d, T, up_f32_d, err);
      }
      if (hc_w.has_write) {
        if (be_.cublas().gemm_ex_f32_tn(static_cast<const float*>(hc_w.write.ptr()),
                                        static_cast<const float*>(xn_d),
                                        static_cast<float*>(inj_d),
                                        T, hc, hcH, be_.device().stream()) != 0) {
          throw corex::CxError("CorexQwen4Runner: hc_write cublas f32 failed");
        }
        err.check(coffin_hc_write_sigmoid_inplace(inj_d, T * hc, 1.0f / static_cast<float>(hc),
                                                  st, err.buf, CX_ERR_LEN),
                  "hc_write_sigmoid_inplace");
      }
      if (!fuse_up) {
        err.check(coffin_hc_up_mix_prefill(up_f32_d, xn_d, mix_d, mix_f16_d,
                                         want_mix_q ? mix_q_d : nullptr,
                                         want_mix_q ? mix_s_d : nullptr,
                                         T, hc, H, st, err.buf, CX_ERR_LEN),
                  "hc_up_mix_prefill");
      }
    } else {
      if (!xn_ready) {
        err.check(coffin_grouped_rms_zero_multi(x_d, hc_w.gain.ptr(), xn_d, xn_f16_d,
                                                nullptr, nullptr, nullptr, T, hc, H,
                                                spec_.rms_eps, st, err.buf, CX_ERR_LEN),
                  "grouped_rms_zero_multi(fb)");
      }
      void* lf = hc_low_f32_.ptr(static_cast<size_t>(T) * R * sizeof(float));
      void* uf = hc_up_f32_.ptr(static_cast<size_t>(T) * hcH * sizeof(float));
      if (T == 1) {
        lin_decode(hc_w.down.cw, xn_f16_d, xn_d, lf, false, err);
      } else {
        lin_prefill(hc_w.down.cw, xn_d, T, lf, err);
      }
      err.check(coffin_silu_scale_f32_inplace(lf, 1.0f / static_cast<float>(hc),
                                              static_cast<long long>(T) * R,
                                              st, err.buf, CX_ERR_LEN),
                "silu_scale_f32_inplace(fb)");
      if (T == 1) {
        err.check(coffin_gemv_nk_i8(hc_w.up.cw.w.ptr(), lf, CX_KF32, hc_w.up.cw.s.ptr(),
                                    hcH, R, uf, 128, 4, 2, st, err.buf, CX_ERR_LEN),
                  "gemv_up(fb)");
      } else {
        lin_prefill(hc_w.up.cw, lf, T, uf, err);
      }
      if (hc_w.has_write) {
        err.check(coffin_hc_write_gate_f32(hc_w.write.ptr(), xn_d, inj_d, T, hc, hcH,
                                           st, err.buf, CX_ERR_LEN),
                  "hc_write_gate_f32(fb)");
      }
      err.check(coffin_hc_up_mix_prefill(uf, xn_d, mix_d, mix_f16_d,
                                         want_mix_q ? mix_q_d : nullptr,
                                         want_mix_q ? mix_s_d : nullptr,
                                         T, hc, H, st, err.buf, CX_ERR_LEN),
                "hc_up_mix_prefill(fb)");
    }
    xn_ready = false;
  };

  auto fuse_inject_next_rms = [&](const OwnedHyper& next_hc) {
    // Residual write-back MUST use the UN-NORMALIZED stream `x_d` (NOT `xn_d`!),
    // matching models/qwen4exp/gated_residual.py: return mixed_input, hyper_input, injection_weights.
    // For T==1 we update x_d in-place (each block/stream owns disjoint addresses).
    void* xo = (T == 1) ? x_d : x_next_d;
    p_start();
    err.check(coffin_hc_inject_grouped_rms_multi(
                  reduced, x_d, inj_d, next_hc.gain.ptr(), xo, xn_d,
                  nullptr, nullptr,  // INT8 hyper-connections only read xn_d.
                  (T > 1) ? xn_q_d : nullptr, (T > 1) ? xn_s_d : nullptr,
                  T, hc, H, spec_.rms_eps, st, err.buf, CX_ERR_LEN),
              "hc_inject_grouped_rms_multi");
    p_end(P_INJ);
    if (T != 1) std::swap(x_d, x_next_d);
    xn_ready = true;
  };

  // WY 近似预填充：BI-V100 真机 T=1984 实测 TP1 delta 163.7->126.6ms，TP2 delta 131.9->80.8ms (-39%)；
  // 可用 COFFIN_CX_WY_GDN=0 关闭。
  const bool use_wy_gdn = env_flag_default("COFFIN_CX_WY_GDN", true);
  const bool use_attn_f16 = env_flag_default("COFFIN_CX_ATTN_F16", true);
  const bool skip_ple = env_flag_default("COFFIN_CX_Q4_SKIP_PLE", false);
  const bool use_persist = false;
  bool pending_inject = false;

  for (int li = 0; li < spec_.num_layers; ++li) {
    const Qwen4DeviceLayer& sl = spec_.layers[li];
    DevLayer& dl = layers_[li];

    // Optional PLE injection BEFORE attn_hyper_connection
    if (has_ple_ && !skip_ple && li == ple_layer_idx_ && ple_emb_f32_d != nullptr) {
      p_start();
      void* pk = ple_k_.ptr(static_cast<size_t>(T) * hcH * sizeof(float));
      void* pv = ple_v_.ptr(static_cast<size_t>(T) * H * sizeof(float));
      void* pg = ple_g_.ptr(static_cast<size_t>(T) * hcH * sizeof(float));
      void* pgn = ple_gn_.ptr(static_cast<size_t>(T) * hcH * sizeof(float));
      if (T == 1) {
        lin_decode(ple_key_proj_.cw, nullptr, ple_emb_f32_d, pk, false, err);
        lin_decode(ple_val_proj_.cw, nullptr, ple_emb_f32_d, pv, false, err);
      } else {
        lin_prefill(ple_key_proj_.cw, ple_emb_f32_d, T, pk, err);
        lin_prefill(ple_val_proj_.cw, ple_emb_f32_d, T, pv, err);
      }
      err.check(coffin_ple_gate_conv_add(
                    pk, pv, ple_norm_k_.ptr(), ple_norm_q_.ptr(), ple_norm_c_.ptr(),
                    ple_conv_w_.ptr(), ple_conv_states_[row].ptr(), ple_conv_next_.ptr(),
                    pg, pgn, x_d, T, hc, H, spec_.ple.conv_kernel,
                    spec_.ple.conv_dilation, spec_.rms_eps, st, err.buf, CX_ERR_LEN),
                "ple_gate_conv_add");
      std::swap(ple_conv_states_[row], ple_conv_next_);
      xn_ready = false;  // x_d changed!
      p_end(P_PLE);
    }

    // Attention hyper-connection read (persistent 16/64-blk fuses prev inject+RMS+down+write+up!)
    p_start();
    if (use_persist && dl.attn_hc.down.cw.w4.ptr() && dl.attn_hc.up.cw.w4.ptr()) {
      const uint32_t inc = (persist_hc_mode_ == 2) ? 64u : 16u;
      const uint32_t target = (++bar_step_a_) * inc;
      auto fn = (persist_hc_mode_ == 2) ? coffin_hc_inj_read_64blk_decode : coffin_hc_inj_read_16sm_decode;
      err.check(fn(pending_inject ? 1 : 0, 1, 0, dl.attn_hc.has_write ? 1 : 0,
                   h_d, static_cast<float*>(x_d), static_cast<const float*>(inj_d),
                   static_cast<const float*>(dl.attn_hc.gain.ptr()),
                   static_cast<float*>(xn_d), xn_f16_d,
                   dl.attn_hc.down.cw.w4.ptr(), dl.attn_hc.down.cw.w4_gs.ptr(),
                   static_cast<const float*>(dl.attn_hc.write.ptr()),
                   low_f16_d, static_cast<float*>(inj_d),
                   dl.attn_hc.up.cw.w4.ptr(), dl.attn_hc.up.cw.w4_gs.ptr(),
                   mix_f16_d, static_cast<float*>(mix_d),
                   nullptr, nullptr, nullptr, nullptr, nullptr,
                   static_cast<uint32_t*>(bar_ctrs_.ptr()), target,
                   hc, H, R, 0, 0, 0, spec_.rms_eps, st, err.buf, CX_ERR_LEN),
                "hc_inj_read_persist(attn)");
      pending_inject = false;
      xn_ready = false;
    } else {
      run_hc_read(dl.attn_hc, T > 8);
    }
    p_end(P_AHC);
    if (li <= 4 || li == 10 || li == 20 || li == 39) {
      char bn[32];
      std::snprintf(bn, sizeof(bn), "l%d.ahc.mix", li); dbg_dump(bn, mix_d, H);
    }

    if (sl.is_linear) {
      const int kdim = sl.kdim, vdim = sl.vdim, conv_dim = sl.conv_dim;
      const int num_v = sl.num_v, dk = sl.dk, dv = sl.dv;
      const int lrep = num_v / std::max(1, sl.num_k);
      const int fused_dim = conv_dim + vdim + 2 * num_v;
      const int st_idx = row * spec_.n_linear + sl.state_idx;

      void* fused_d = fused_.ptr(static_cast<size_t>(T) * fused_dim * sizeof(float));
      p_start();
      if (T == 1) {
        lin_decode(dl.qkvzb_a.cw, mix_f16_d, mix_d, fused_d, false, err);
      } else if (T > 8 && be_.cublas().available()) {
        gemm_i8_preq(dl.qkvzb_a.cw, mix_q_d, mix_s_d, T, fused_d, err);
      } else {
        lin_prefill(dl.qkvzb_a.cw, mix_d, T, fused_d, err);
      }
      p_end(P_QKVZBA);
      if (li == 0) {
        dbg_dump("l0.gdn.qkv", fused_d, conv_dim);
        dbg_dump("l0.gdn.z", static_cast<const float*>(fused_d) + conv_dim, vdim);
        dbg_dump("l0.gdn.b", static_cast<const float*>(fused_d) + conv_dim + vdim, num_v);
        dbg_dump("l0.gdn.a", static_cast<const float*>(fused_d) + conv_dim + vdim + num_v, num_v);
      }

      const void* z_strided = static_cast<const float*>(fused_d) + conv_dim;
      const void* b_strided = static_cast<const float*>(fused_d) + conv_dim + vdim;
      const void* a_strided = static_cast<const float*>(fused_d) + conv_dim + vdim + num_v;

      if (T == 1) {
        static const bool fuse_cd_drg = env_flag_default("COFFIN_CX_Q4_FUSE_CD_DRG", true);
        void* lo_in_bf16 = mixed_bf16_.ptr(static_cast<size_t>(vdim) * sizeof(uint16_t));
        p_start();
        if (fuse_cd_drg && sl.kernel == 4 && dk == 128 && dv == 128) {
          err.check(coffin_conv_delta_rms_gated_sig_bf16_decode(
                        dl.conv_w.ptr(), fused_d, b_strided, a_strided,
                        dl.neg_expA.ptr(), dl.dt_bias.ptr(),
                        conv_states_[st_idx].ptr(), conv_next_.ptr(),
                        rec_states_[st_idx].ptr(), dl.lin_norm.ptr(), z_strided,
                        lo_in_bf16, sl.qscale, lrep, num_v, dk, dv, kdim,
                        spec_.rms_eps, st, err.buf, CX_ERR_LEN),
                    "conv_delta_rms_gated_sig_bf16_decode");
        } else {
          void* qp = q_pro_.ptr(static_cast<size_t>(num_v) * dk * sizeof(float));
          void* kp = k_pro_.ptr(static_cast<size_t>(num_v) * dk * sizeof(float));
          void* vp = v_pro_.ptr(static_cast<size_t>(num_v) * dv * sizeof(float));
          void* bp = beta_d_.ptr(static_cast<size_t>(num_v) * sizeof(float));
          void* gp = g_d_.ptr(static_cast<size_t>(num_v) * sizeof(float));
          err.check(coffin_conv_delta_prologue_decode(
                        dl.conv_w.ptr(), fused_d, b_strided, a_strided,
                        dl.neg_expA.ptr(), dl.dt_bias.ptr(),
                        conv_states_[st_idx].ptr(), conv_next_.ptr(),
                        qp, kp, vp, bp, gp, sl.qscale, lrep, num_v, dk, dv, kdim, conv_dim,
                        st, err.buf, CX_ERR_LEN),
                    "conv_delta_prologue_decode");
          err.check(coffin_delta_rms_gated_sig_bf16(
                        qp, kp, vp, bp, gp, rec_states_[st_idx].ptr(),
                        dl.lin_norm.ptr(), z_strided, lo_in_bf16,
                        num_v, dk, dv, spec_.rms_eps, st, err.buf, CX_ERR_LEN),
                    "delta_rms_gated_sig_bf16");
        }
        std::swap(conv_states_[st_idx], conv_next_);
        p_end(P_DELTA);
        p_start();
        err.check(coffin_gemv_nk_i8_bf16x(dl.lin_out.cw.w.ptr(), lo_in_bf16,
                                          dl.lin_out.cw.s.ptr(), H, vdim, h_d,
                                          st, err.buf, CX_ERR_LEN),
                  "gemv_lin_out_bf16x");
        p_end(P_LOUT);
      } else {
        void* conv_out_d = conv_out_.ptr(static_cast<size_t>(T) * conv_dim * sizeof(float));
        p_start();
        err.check(coffin_conv1d_silu_seq(dl.conv_w.ptr(), fused_d,
                                         conv_states_[st_idx].ptr(), conv_out_d, T,
                                         conv_dim, fused_dim, st, err.buf, CX_ERR_LEN),
                  "conv1d_silu_seq");
        const bool do_wy = (use_wy_gdn && T >= 256 && dk == 128 && dv == 128 &&
                            be_.cublas().has_strided_batched());
        if (do_wy) {
          constexpr int WY_C = 128;
          constexpr int WY_D = 128;
          const int NC = (T + WY_C - 1) / WY_C;
          const int B = num_v * NC;
          const size_t szD = static_cast<size_t>(B) * WY_C * WY_D * 2;
          const size_t szC = static_cast<size_t>(B) * WY_C * WY_C * 2;
          void* wy_qh = wy_qh_.ptr(szD);
          void* wy_kh = wy_kh_.ptr(szD);
          void* wy_vb = wy_vb_.ptr(szD);
          void* wy_qgh = wy_qgh_.ptr(szD);
          void* wy_wh = wy_wh_.ptr(szD);
          void* wy_uh = wy_uh_.ptr(szD);
          void* wy_oh = wy_oh_.ptr(szD);
          void* wy_us = wy_us_.ptr(static_cast<size_t>(num_v) * WY_C * WY_D * 2);
          void* wy_a = wy_kk_a_.ptr(szC);
          void* wy_qk = wy_qk_.ptr(szC);
          void* wy_aw = wy_aw_.ptr(szC);
          void* wy_t64 = wy_t32_.ptr(static_cast<size_t>(B) * 64 * 64 * 2);
          void* wy_sh = wy_sh_.ptr(static_cast<size_t>(num_v) * WY_D * WY_D * 2);
          void* wy_sall = wy_sall_.ptr(static_cast<size_t>(B) * WY_D * WY_D * 2);
          void* wy_g = wy_g_.ptr(static_cast<size_t>(B) * WY_C * sizeof(float));
          void* wy_gl = wy_gl_.ptr(static_cast<size_t>(B) * sizeof(float));
          void* wy_egl = wy_egl_.ptr(static_cast<size_t>(B) * WY_C * sizeof(float));
          void* wy_bt = wy_beta_.ptr(static_cast<size_t>(B) * WY_C * sizeof(float));
          void* wy_bg = wy_beg_.ptr(static_cast<size_t>(B) * WY_C * sizeof(float));
          err.check(coffin_gdn_wy_load_st_f16(rec_states_[st_idx].ptr(), wy_sh,
                                              num_v * WY_D * WY_D, st, err.buf, CX_ERR_LEN),
                    "gdn_wy_load_st_f16");
          err.check(coffin_gdn_wy_prologue_pack_f16(
                        conv_out_d, b_strided, a_strided, dl.neg_expA.ptr(), dl.dt_bias.ptr(),
                        wy_qh, wy_kh, wy_vb, wy_qgh, wy_g, wy_gl, wy_egl, wy_bt, wy_bg,
                        sl.qscale, T, lrep, num_v, kdim, conv_dim, fused_dim, NC,
                        st, err.buf, CX_ERR_LEN),
                    "gdn_wy_prologue_pack_f16");
          if (be_.cublas().gemm_sb_ex_f16(CX_CUBLAS_OP_T, CX_CUBLAS_OP_N, WY_C, WY_C, WY_D, 1.f,
                  wy_kh, WY_D, WY_C * WY_D, wy_kh, WY_D, WY_C * WY_D,
                  0.f, wy_a, WY_C, WY_C * WY_C, B, be_.device().stream()) != 0 ||
              be_.cublas().gemm_sb_ex_f16(CX_CUBLAS_OP_T, CX_CUBLAS_OP_N, WY_C, WY_C, WY_D, 1.f,
                  wy_kh, WY_D, WY_C * WY_D, wy_qh, WY_D, WY_C * WY_D,
                  0.f, wy_qk, WY_C, WY_C * WY_C, B, be_.device().stream()) != 0) {
            throw corex::CxError("CorexQwen4Runner: gdn_wy cublas KK/QK failed");
          }
          err.check(coffin_gdn_wy_mask_inv16_f16(wy_a, wy_qk, wy_bt, wy_g, T, num_v, NC,
                                                 st, err.buf, CX_ERR_LEN),
                    "gdn_wy_mask_inv16_f16");
          err.check(coffin_gdn_wy_merge16_f16(wy_a, num_v, NC, st, err.buf, CX_ERR_LEN),
                    "gdn_wy_merge16_f16");
          const uint16_t* ah_p = static_cast<const uint16_t*>(wy_a);
          uint16_t* ah_mut = static_cast<uint16_t*>(wy_a);
          for (int q = 0; q < 2; ++q) {
            const size_t o = static_cast<size_t>(q * 64) * WY_C + static_cast<size_t>(q * 64);
            if (be_.cublas().gemm_sb_ex_f16(CX_CUBLAS_OP_N, CX_CUBLAS_OP_N, 32, 32, 32, -1.f,
                    ah_p + o + 32 * WY_C, WY_C, WY_C * WY_C,
                    ah_p + o + 32 * WY_C + 32, WY_C, WY_C * WY_C,
                    0.f, wy_t64, 32, 32 * 32, B, be_.device().stream()) != 0 ||
                be_.cublas().gemm_sb_ex_f16(CX_CUBLAS_OP_N, CX_CUBLAS_OP_N, 32, 32, 32, 1.f,
                    ah_p + o, WY_C, WY_C * WY_C, wy_t64, 32, 32 * 32,
                    0.f, ah_mut + o + 32 * WY_C, WY_C, WY_C * WY_C, B, be_.device().stream()) != 0) {
              throw corex::CxError("CorexQwen4Runner: gdn_wy merge32 failed");
            }
          }
          if (be_.cublas().gemm_sb_ex_f16(CX_CUBLAS_OP_N, CX_CUBLAS_OP_N, 64, 64, 64, -1.f,
                  ah_p + 64 * WY_C, WY_C, WY_C * WY_C,
                  ah_p + 64 * WY_C + 64, WY_C, WY_C * WY_C,
                  0.f, wy_t64, 64, 64 * 64, B, be_.device().stream()) != 0 ||
              be_.cublas().gemm_sb_ex_f16(CX_CUBLAS_OP_N, CX_CUBLAS_OP_N, 64, 64, 64, 1.f,
                  ah_p, WY_C, WY_C * WY_C, wy_t64, 64, 64 * 64,
                  0.f, ah_mut + 64 * WY_C, WY_C, WY_C * WY_C, B, be_.device().stream()) != 0) {
            throw corex::CxError("CorexQwen4Runner: gdn_wy merge64 failed");
          }
          err.check(coffin_gdn_wy_scale_a_cols_f16(wy_a, wy_aw, wy_bg, num_v, NC,
                                                   st, err.buf, CX_ERR_LEN),
                    "gdn_wy_scale_a_cols_f16");
          if (be_.cublas().gemm_sb_ex_f16(CX_CUBLAS_OP_N, CX_CUBLAS_OP_N, WY_D, WY_C, WY_C, 1.f,
                  wy_kh, WY_D, WY_C * WY_D, wy_aw, WY_C, WY_C * WY_C,
                  0.f, wy_wh, WY_D, WY_C * WY_D, B, be_.device().stream()) != 0 ||
              be_.cublas().gemm_sb_ex_f16(CX_CUBLAS_OP_N, CX_CUBLAS_OP_N, WY_D, WY_C, WY_C, 1.f,
                  wy_vb, WY_D, WY_C * WY_D, wy_a, WY_C, WY_C * WY_C,
                  0.f, wy_uh, WY_D, WY_C * WY_D, B, be_.device().stream()) != 0) {
            throw corex::CxError("CorexQwen4Runner: gdn_wy W/U failed");
          }
          const long long strD = static_cast<long long>(NC) * WY_C * WY_D;
          const long long strS = static_cast<long long>(WY_D) * WY_D;
          for (int c = 0; c < NC; ++c) {
            const size_t oD = static_cast<size_t>(c) * WY_C * WY_D;
            if (be_.cublas().gemm_sb_ex_f16(CX_CUBLAS_OP_N, CX_CUBLAS_OP_N, WY_D, WY_C, WY_D, -1.f,
                    wy_sh, WY_D, strS, static_cast<const uint16_t*>(wy_wh) + oD, WY_D, strD,
                    1.f, static_cast<uint16_t*>(wy_uh) + oD, WY_D, strD,
                    num_v, be_.device().stream()) != 0) {
              throw corex::CxError("CorexQwen4Runner: gdn_wy U-=SW failed");
            }
            err.check(coffin_gdn_wy_scan_prep_f16(wy_uh, wy_us, wy_sh, wy_sall, wy_gl, wy_egl,
                                                  c, num_v, NC, st, err.buf, CX_ERR_LEN),
                      "gdn_wy_scan_prep_f16");
            if (be_.cublas().gemm_sb_ex_f16(CX_CUBLAS_OP_N, CX_CUBLAS_OP_T, WY_D, WY_D, WY_C, 1.f,
                    wy_us, WY_D, static_cast<long long>(WY_C) * WY_D,
                    static_cast<const uint16_t*>(wy_kh) + oD, WY_D, strD,
                    1.f, wy_sh, WY_D, strS, num_v, be_.device().stream()) != 0) {
              throw corex::CxError("CorexQwen4Runner: gdn_wy S+=UK failed");
            }
          }
          err.check(coffin_gdn_wy_store_st_f16(wy_sh, rec_states_[st_idx].ptr(),
                                               num_v * WY_D * WY_D, st, err.buf, CX_ERR_LEN),
                    "gdn_wy_store_st_f16");
          if (be_.cublas().gemm_sb_ex_f16(CX_CUBLAS_OP_N, CX_CUBLAS_OP_N, WY_D, WY_C, WY_D, 1.f,
                  wy_sall, WY_D, WY_D * WY_D, wy_qgh, WY_D, WY_C * WY_D,
                  0.f, wy_oh, WY_D, WY_C * WY_D, B, be_.device().stream()) != 0 ||
              be_.cublas().gemm_sb_ex_f16(CX_CUBLAS_OP_N, CX_CUBLAS_OP_N, WY_D, WY_C, WY_C, 1.f,
                  wy_uh, WY_D, WY_C * WY_D, wy_qk, WY_C, WY_C * WY_C,
                  1.f, wy_oh, WY_D, WY_C * WY_D, B, be_.device().stream()) != 0) {
            throw corex::CxError("CorexQwen4Runner: gdn_wy O failed");
          }
          p_end(P_DELTA);
          p_start();
          void* lq = pf_xq_.ptr(static_cast<size_t>(T) * vdim);
          void* ls = pf_xs_.ptr(static_cast<size_t>(T) * sizeof(float));
          err.check(coffin_rms_norm_gated_oh_f16_sig_quant_i8(
                        wy_oh, dl.lin_norm.ptr(), z_strided, lq, ls,
                        T, num_v, NC, WY_C, WY_D, fused_dim, spec_.rms_eps,
                        st, err.buf, CX_ERR_LEN),
                    "rms_norm_gated_oh_f16_sig_quant_i8");
          gemm_i8_preq(dl.lin_out.cw, lq, ls, T, h_d, err);
          p_end(P_LOUT);
        } else {
          void* qp = q_pro_.ptr(static_cast<size_t>(T) * num_v * dk * sizeof(float));
          void* kp = k_pro_.ptr(static_cast<size_t>(T) * num_v * dk * sizeof(float));
          void* vp = v_pro_.ptr(static_cast<size_t>(T) * num_v * dv * sizeof(float));
          void* bp = beta_d_.ptr(static_cast<size_t>(T) * num_v * sizeof(float));
          void* gp = g_d_.ptr(static_cast<size_t>(T) * num_v * sizeof(float));
          void* dd = attn_out_.ptr(static_cast<size_t>(T) * vdim * sizeof(float));
          void* gd = q_raw_.ptr(static_cast<size_t>(T) * vdim * sizeof(float));
          err.check(coffin_delta_prologue_seq_strided(
                        conv_out_d, b_strided, a_strided, dl.neg_expA.ptr(), dl.dt_bias.ptr(),
                        qp, kp, vp, bp, gp, sl.qscale, T, lrep, num_v, dk, dv, kdim,
                        conv_dim, fused_dim, st, err.buf, CX_ERR_LEN),
                    "delta_prologue_seq_strided");
          err.check(coffin_delta_seq(qp, kp, vp, bp, gp, rec_states_[st_idx].ptr(), dd,
                                     T, num_v, dk, dv, st, err.buf, CX_ERR_LEN),
                    "delta_seq");
          p_end(P_DELTA);
          p_start();
          err.check(coffin_rms_norm_gated_sig_strided(dd, dl.lin_norm.ptr(), z_strided, gd,
                                                      T, num_v, dv, fused_dim, spec_.rms_eps,
                                                      st, err.buf, CX_ERR_LEN),
                    "rms_norm_gated_sig_strided");
          lin_prefill(dl.lin_out.cw, gd, T, h_d, err);
          p_end(P_LOUT);
        }
      }
    } else {
      // Full Attention (GQA-8: nh=16, nkv=2, hd=256, rot=64)
      const int q_n = nh * hd;
      const int kv_n = nkv * hd;
      const int qkv_n = nh * 2 * hd + 2 * kv_n;
      DevKVPool& pool = kv_pools_[sl.pool_idx];
      void* fused_d = fused_.ptr(static_cast<size_t>(T) * qkv_n * sizeof(float));
      p_start();
      if (T == 1) {
        lin_decode(dl.qkv.cw, mix_f16_d, mix_d, fused_d, false, err);
      } else if (T > 8 && be_.cublas().available()) {
        gemm_i8_preq(dl.qkv.cw, mix_q_d, mix_s_d, T, fused_d, err);
      } else {
        lin_prefill(dl.qkv.cw, mix_d, T, fused_d, err);
      }
      p_end(P_QKV);

      const float* cos_p = nullptr;
      const float* sin_p = nullptr;
      prepare_request_rope(req, T, cos_p, sin_p, err);
      void* qo_d = q_out_.ptr(static_cast<size_t>(T) * q_n * sizeof(float));
      void* gt_d = gate_.ptr(static_cast<size_t>(T) * q_n * sizeof(float));
      const bool do_attn_f16 = (T > 1 && use_attn_f16 && T >= 64 && ctx_len <= 8192 &&
                                be_.cublas().has_strided_batched());
      const int q_pad = (T + 7) & ~7;
      const int k_pad = (ctx_len + 7) & ~7;
      void* qh_pf = do_attn_f16 ? attn_qh_.ptr(static_cast<size_t>(nh) * q_pad * hd * 2) : nullptr;
      void* kh_pf = do_attn_f16 ? attn_kh_.ptr(static_cast<size_t>(nkv) * q_pad * hd * 2) : nullptr;
      void* vh_pf = do_attn_f16 ? attn_vh_.ptr(static_cast<size_t>(nkv) * q_pad * hd * 2) : nullptr;

      p_start();
      if (T == 1) {
        err.check(coffin_full_attn_prep_decode(
                      fused_d, dl.q_norm.ptr(), dl.k_norm.ptr(), cos_p, sin_p,
                      qo_d, gt_d, pool.k.ptr(), pool.v.ptr(), pool.ks.ptr(), pool.vs.ptr(),
                      req.slot_row[start_pos], nh, nkv, hd, rot, spec_.rms_eps,
                      st, err.buf, CX_ERR_LEN),
                  "full_attn_prep_decode");
        void* ao_d = attn_out_.ptr(static_cast<size_t>(q_n) * sizeof(float));
        void* ao_f16 = attn_f16_.ptr(static_cast<size_t>(q_n) * 2);
        bool used_f16 = false;
        if (ctx_len <= 256 && (rep == 8 || rep == 4) && hd == 256 && dl.o_proj.cw.w4.ptr()) {
          err.check(coffin_attn_decode_short_gqa8_f16(
                        qo_d, gt_d, pool.k.ptr(), pool.v.ptr(), pool.ks.ptr(), pool.vs.ptr(),
                        slots_d, ao_f16, ctx_len, nh, nkv, hd, spec_.attn_scale,
                        st, err.buf, CX_ERR_LEN),
                    "attn_decode_short_gqa8_f16");
          used_f16 = true;
        } else if (rep == 8 && hd == 256) {
          const int split = std::min(32, std::max(8, (ctx_len + 63) / 64));
          void* pa = part_acc_.ptr(static_cast<size_t>(nh) * split * hd * sizeof(float));
          void* pm = part_ml_.ptr(static_cast<size_t>(nh) * split * 2 * sizeof(float));
          err.check(coffin_attn_decode_gqa8_split(
                        qo_d, pool.k.ptr(), pool.v.ptr(), pool.ks.ptr(), pool.vs.ptr(),
                        slots_d, pa, pm, ctx_len, nh, nkv, hd, split, spec_.attn_scale,
                        st, err.buf, CX_ERR_LEN),
                    "attn_decode_gqa8_split");
          err.check(coffin_attn_combine(pa, pm, gt_d, ao_d, nh, hd, split,
                                        st, err.buf, CX_ERR_LEN),
                    "attn_combine");
        } else if (rep == 4 && hd == 256) {
          const int split = std::min(32, std::max(8, (ctx_len + 63) / 64));
          void* pa = part_acc_.ptr(static_cast<size_t>(nh) * split * hd * sizeof(float));
          void* pm = part_ml_.ptr(static_cast<size_t>(nh) * split * 2 * sizeof(float));
          err.check(coffin_attn_decode_gqa4_split(
                        qo_d, pool.k.ptr(), pool.v.ptr(), pool.ks.ptr(), pool.vs.ptr(),
                        slots_d, pa, pm, ctx_len, nh, nkv, hd, split, spec_.attn_scale,
                        st, err.buf, CX_ERR_LEN),
                    "attn_decode_gqa4_split");
          err.check(coffin_attn_combine(pa, pm, gt_d, ao_d, nh, hd, split,
                                        st, err.buf, CX_ERR_LEN),
                    "attn_combine");
        } else {
          const int split = pick_attn_split(ctx_len, nh, be_.device().sm_count());
          void* pa = part_acc_.ptr(static_cast<size_t>(nh) * split * hd * sizeof(float));
          void* pm = part_ml_.ptr(static_cast<size_t>(nh) * split * 2 * sizeof(float));
          err.check(coffin_attn_slice_split(qo_d, pool.k.ptr(), pool.v.ptr(),
                                            pool.ks.ptr(), pool.vs.ptr(), slots_d,
                                            pa, pm, ctx_len, nh, nkv, hd, rep, split,
                                            spec_.attn_scale, st, err.buf, CX_ERR_LEN),
                    "attn_slice_split");
          err.check(coffin_attn_combine(pa, pm, gt_d, ao_d, nh, hd, split,
                                        st, err.buf, CX_ERR_LEN),
                    "attn_combine");
        }
        p_end(P_ATTN);
        p_start();
        if (!used_f16 && dl.o_proj.cw.w4.ptr()) {
          err.check(coffin_f32_to_f16(ao_d, ao_f16, q_n, st, err.buf, CX_ERR_LEN), "f32_to_f16(ao)");
          used_f16 = true;
        }
        lin_decode(dl.o_proj.cw, used_f16 ? ao_f16 : nullptr, ao_d, h_d, true, err);
        p_end(P_OPROJ);
      } else {
        void* ao_d = attn_out_.ptr(static_cast<size_t>(T) * q_n * sizeof(float));
        if (do_attn_f16) {
          err.check(coffin_full_attn_prep_prefill_f16_pad(
                        fused_d, dl.q_norm.ptr(), dl.k_norm.ptr(), cos_p, sin_p,
                        gt_d, qh_pf, kh_pf, vh_pf, pool.k.ptr(), pool.v.ptr(),
                        pool.ks.ptr(), pool.vs.ptr(), cur_slots, T, q_pad,
                        nh, nkv, hd, rot, spec_.rms_eps, st, err.buf, CX_ERR_LEN),
                    "full_attn_prep_prefill_f16_pad");
          const int mq = q_pad;
          const int mk = (start_pos == 0) ? q_pad : k_pad;
          void* ksrc = kh_pf;
          void* vsrc = vh_pf;
          if (start_pos > 0) {
            ksrc = attn_kall_.ptr(static_cast<size_t>(nkv) * mk * hd * 2);
            vsrc = attn_vall_.ptr(static_cast<size_t>(nkv) * mk * hd * 2);
            err.check(coffin_attn_prefill_pack_kv_f16_pad(
                          pool.k.ptr(), pool.v.ptr(), pool.ks.ptr(), pool.vs.ptr(),
                          slots_d, ksrc, vsrc, ctx_len, mk, nkv, hd,
                          st, err.buf, CX_ERR_LEN),
                      "attn_prefill_pack_kv_f16_pad");
          }
          void* sc_buf = attn_sc_.ptr(static_cast<size_t>(rep) * mq * mk * 2);
          void* oh = attn_oh_.ptr(static_cast<size_t>(nh) * mq * hd * 2);
          const size_t kv_stride_h = static_cast<size_t>(mk) * hd * 2;
          const size_t q_stride_kh = static_cast<size_t>(rep) * mq * hd * 2;
          for (int kh = 0; kh < nkv; ++kh) {
            if (be_.cublas().gemm_sb_ex_f16(CX_CUBLAS_OP_T, CX_CUBLAS_OP_N, mk, mq, hd,
                    spec_.attn_scale,
                    static_cast<const uint8_t*>(ksrc) + kh * kv_stride_h, hd, 0,
                    static_cast<const uint8_t*>(qh_pf) + kh * q_stride_kh, hd,
                    static_cast<long long>(mq) * hd,
                    0.f, sc_buf, mk, static_cast<long long>(mq) * mk, rep,
                    be_.device().stream()) != 0) {
              throw corex::CxError("CorexQwen4Runner: attn QK^T failed");
            }
            err.check(coffin_softmax_causal_f16_rect_pad(sc_buf, rep, T, mq, ctx_len, mk,
                                                         start_pos, st, err.buf, CX_ERR_LEN),
                      "softmax_causal_f16_rect_pad");
            if (be_.cublas().gemm_sb_ex_f16(CX_CUBLAS_OP_N, CX_CUBLAS_OP_N, hd, mq, mk, 1.f,
                    static_cast<const uint8_t*>(vsrc) + kh * kv_stride_h, hd, 0,
                    sc_buf, mk, static_cast<long long>(mq) * mk,
                    0.f, static_cast<uint8_t*>(oh) + kh * q_stride_kh, hd,
                    static_cast<long long>(mq) * hd, rep, be_.device().stream()) != 0) {
              throw corex::CxError("CorexQwen4Runner: attn PV failed");
            }
          }
          err.check(coffin_attn_prefill_unpack_gate_f16_pad(oh, gt_d, ao_d, T, mq, nh, hd,
                                                            st, err.buf, CX_ERR_LEN),
                    "attn_prefill_unpack_gate_f16_pad");
        } else {
          void* qr_d = q_raw_.ptr(static_cast<size_t>(T) * q_n * sizeof(float));
          void* kr_d = k_pro_.ptr(static_cast<size_t>(T) * kv_n * sizeof(float));
          void* vr_d = v_pro_.ptr(static_cast<size_t>(T) * kv_n * sizeof(float));
          void* qn_d = qn_.ptr(static_cast<size_t>(T) * q_n * sizeof(float));
          void* kn_d = kn_.ptr(static_cast<size_t>(T) * kv_n * sizeof(float));
          void* ko_d = k_out_.ptr(static_cast<size_t>(T) * kv_n * sizeof(float));
          void* ki8 = k_i8_.ptr(static_cast<size_t>(T) * kv_n);
          void* vi8 = v_i8_.ptr(static_cast<size_t>(T) * kv_n);
          void* ks = k_s_.ptr(static_cast<size_t>(T) * nkv * sizeof(float));
          void* vs = v_s_.ptr(static_cast<size_t>(T) * nkv * sizeof(float));
          err.check(coffin_split_qg_f32(fused_d, qr_d, gt_d, kr_d, vr_d, T, nh, nkv, hd, st, err.buf, CX_ERR_LEN), "split_qg");
          err.check(coffin_rms_norm(qr_d, dl.q_norm.ptr(), qn_d, T * nh, hd, hd, spec_.rms_eps, CX_KF32, st, err.buf, CX_ERR_LEN), "q_norm");
          err.check(coffin_rms_norm(kr_d, dl.k_norm.ptr(), kn_d, T * nkv, hd, hd, spec_.rms_eps, CX_KF32, st, err.buf, CX_ERR_LEN), "k_norm");
          err.check(coffin_rope_apply(qn_d, kn_d, cos_p, sin_p, qo_d, ko_d, T, nh, nkv, hd, rot, st, err.buf, CX_ERR_LEN), "rope");
          err.check(coffin_kv_quant(ko_d, ki8, ks, T * nkv, hd, hd, CX_KF32, st, err.buf, CX_ERR_LEN), "kvq_k");
          err.check(coffin_kv_quant(vr_d, vi8, vs, T * nkv, hd, hd, CX_KF32, st, err.buf, CX_ERR_LEN), "kvq_v");
          err.check(coffin_kv_write_paged(pool.k.ptr(), pool.v.ptr(), pool.ks.ptr(), pool.vs.ptr(), ki8, ks, vi8, vs, cur_slots, T, nkv, hd, st, err.buf, CX_ERR_LEN), "kvw");
          // float fallback (T<64 or ctx>8192): attend the FULL prefix [0, start_pos+row],
          // so pass slots_d (positions 0..ctx_len-1) plus q_off=start_pos. (Passing the
          // sliced cur_slots made chunk 2+ attend only its own chunk -> prefix lost.)
          err.check(coffin_attn_prefill(qo_d, gt_d, pool.k.ptr(), pool.v.ptr(), pool.ks.ptr(), pool.vs.ptr(), ao_d, slots_d, T, nh, nkv, hd, rep, start_pos, spec_.attn_scale, st, err.buf, CX_ERR_LEN), "attn_prefill");
        }
        p_end(P_ATTN);
        p_start();
        lin_prefill(dl.o_proj.cw, ao_d, T, h_d, err);
        p_end(P_OPROJ);
      }
    }

    // TP all-reduce after mixer (lin_out / o_proj)
    if (tp_world_ > 1 && tp_bus_ != nullptr) {
      p_start();
      if (mapped) {
        tp_bus_->reduce_mapped(tp_rank_, 0, reduced, be_.device().stream(), err);
        h_d = tp_bus_->mapped_device[tp_rank_][tp_rank_] + H;
      } else {
        tp_bus_->all_reduce_sum_f32(tp_rank_, h_d, T * H, be_.device().stream(), err);
      }
      p_end(P_AR_A);
    }

    // MLP hyper-connection read (+ fused router in persistent 16-SM mode!)
    const int E = sl.E, top_k = sl.top_k, I = sl.I, S = sl.S;
    void* rl_d = rlogits_.ptr(static_cast<size_t>(T) * E * sizeof(float));
    void* sel_d = rsel_.ptr(static_cast<size_t>(T) * top_k * sizeof(int32_t));
    void* wgt_d = rwgt_.ptr(static_cast<size_t>(T) * top_k * sizeof(float));
    bool router_done = false;

    if (use_persist && dl.mlp_hc.down.cw.w4.ptr() && dl.mlp_hc.up.cw.w4.ptr()) {
      const bool fuse_rt = (persist_router_ && router_i8_ && dl.router_i8.ptr() != nullptr &&
                            E == 256 && top_k <= 8);
      p_start();
      const uint32_t inc = (persist_hc_mode_ == 2) ? 64u : 16u;
      const uint32_t target = (++bar_step_m_) * inc;
      auto fn = (persist_hc_mode_ == 2) ? coffin_hc_inj_read_64blk_decode : coffin_hc_inj_read_16sm_decode;
      err.check(fn(1, 1, fuse_rt ? 1 : 0, dl.mlp_hc.has_write ? 1 : 0,
                   h_d, static_cast<float*>(x_d), static_cast<const float*>(inj_d),
                   static_cast<const float*>(dl.mlp_hc.gain.ptr()),
                   static_cast<float*>(xn_d), xn_f16_d,
                   dl.mlp_hc.down.cw.w4.ptr(), dl.mlp_hc.down.cw.w4_gs.ptr(),
                   static_cast<const float*>(dl.mlp_hc.write.ptr()),
                   low_f16_d, static_cast<float*>(inj_d),
                   dl.mlp_hc.up.cw.w4.ptr(), dl.mlp_hc.up.cw.w4_gs.ptr(),
                   mix_f16_d, static_cast<float*>(mix_d),
                   fuse_rt ? dl.router_i8.ptr() : nullptr,
                   fuse_rt ? static_cast<const float*>(dl.router_s.ptr()) : nullptr,
                   fuse_rt ? static_cast<float*>(rl_d) : nullptr,
                   fuse_rt ? static_cast<int32_t*>(sel_d) : nullptr,
                   fuse_rt ? static_cast<float*>(wgt_d) : nullptr,
                   static_cast<uint32_t*>(bar_ctrs_.ptr()) + 4, target,
                   hc, H, R, E, top_k, sl.norm_topk_prob ? 1 : 0, spec_.rms_eps,
                   st, err.buf, CX_ERR_LEN),
                "hc_inj_read_persist(mlp)");
      p_end(P_MHC);
      router_done = fuse_rt;
      xn_ready = false;
    } else {
      // Fused attn write-back + MLP grouped RMSNorm!
      fuse_inject_next_rms(dl.mlp_hc);
      p_start();
      run_hc_read(dl.mlp_hc, T > 8);
      p_end(P_MHC);
    }

    // MoE: Router (if not fused into persistent 16-SM MLP kernel)
    if (!router_done) {
      p_start();
      if (T > 4 && be_.cublas().available()) {
        // Prefill: libcublas FP32 TN GEMM is ~115x faster than custom warp GEMV on T=2041 (785 ms -> ~7 ms)!
        if (be_.cublas().gemm_ex_f32_tn(static_cast<const float*>(dl.router.ptr()),
                                        static_cast<const float*>(mix_d),
                                        static_cast<float*>(rl_d),
                                        T, E, H, be_.device().stream()) != 0) {
          throw corex::CxError("CorexQwen4Runner: router cublas f32 failed");
        }
        err.check(coffin_moe_router_topk_f32(nullptr, mix_d, rl_d, sel_d, wgt_d,
                                             T, E, H, top_k, sl.norm_topk_prob ? 1 : 0,
                                             st, err.buf, CX_ERR_LEN),
                  "moe_router_topk_f32(cublas)");
      } else if (T == 1 && router_64blk_ && router_i8_ && dl.router_i8.ptr() != nullptr && E <= 256 && top_k <= 8) {
        const uint32_t target = (++bar_step_r_) * 64u;
        err.check(coffin_moe_router_i8_fused_64blk(
                      dl.router_i8.ptr(), static_cast<const float*>(dl.router_s.ptr()),
                      static_cast<const float*>(mix_d), static_cast<float*>(rl_d),
                      static_cast<int32_t*>(sel_d), static_cast<float*>(wgt_d),
                      static_cast<uint32_t*>(bar_ctrs_.ptr()) + 12, target,
                      E, H, top_k, sl.norm_topk_prob ? 1 : 0, st, err.buf, CX_ERR_LEN),
                  "moe_router_i8_fused_64blk");
      } else if (router_i8_ && dl.router_i8.ptr() != nullptr) {
        err.check(coffin_moe_router_topk_i8(dl.router_i8.ptr(), dl.router_s.ptr(), mix_d, rl_d,
                                            sel_d, wgt_d, T, E, H, top_k,
                                            sl.norm_topk_prob ? 1 : 0, st, err.buf, CX_ERR_LEN),
                  "moe_router_topk_i8");
      } else if (T == 1 && E == 256 && H == 2048 && top_k == 8) {
        const void* bf16 = dl.router_bf16.ptr();
        err.check(coffin_q4_router_top8_decode(
                      bf16 ? bf16 : dl.router.ptr(), bf16 != nullptr, mix_d, rl_d,
                      sel_d, wgt_d, sl.norm_topk_prob ? 1 : 0, st, err.buf, CX_ERR_LEN),
                  "q4_router_top8_decode");
      } else {
        err.check(coffin_moe_router_topk_f32(dl.router.ptr(), mix_d, rl_d, sel_d, wgt_d,
                                             T, E, H, top_k, sl.norm_topk_prob ? 1 : 0,
                                             st, err.buf, CX_ERR_LEN),
                  "moe_router_topk_f32");
      }
      p_end(P_ROUTER);
    }

    // Shared + Routed experts
    void* sgu_d = sgu_f32_.ptr(static_cast<size_t>(T) * 2 * S * sizeof(float));
    void* sinter_d = sgu_f16_.ptr(static_cast<size_t>(T) * S * 2);
    void* sout_d = sout_f32_.ptr(static_cast<size_t>(T) * H * sizeof(float));
    const bool did_fuse_shared = false;
    const bool did_fuse_shared_i8 =
        (T == 1 && fuse_shared_ && S == I &&
         (H & 3) == 0 && (I & 3) == 0 &&
         dl.shared_gu.cw.w.ptr() && dl.shared_down.cw.w.ptr());

    if (!did_fuse_shared_i8) {
      p_start();
      if (T == 1) {
        lin_decode(dl.shared_gu.cw, mix_f16_d, mix_d, sgu_d, false, err);
        err.check(coffin_moe_shared_gate_silu_f16(sgu_d, sinter_d, T, S, st, err.buf, CX_ERR_LEN),
                  "moe_shared_gate_silu_f16");
        lin_decode(dl.shared_down.cw, sinter_d, nullptr, sout_d, false, err);
      } else {
        lin_prefill(dl.shared_gu.cw, mix_d, T, sgu_d, err);
        err.check(coffin_moe_shared_gate_silu_f16(sgu_d, sinter_d, T, S, st, err.buf, CX_ERR_LEN),
                  "moe_shared_gate_silu_f16");
        void* si_f32 = moe_dq_y_f32_.ptr(static_cast<size_t>(T) * S * sizeof(float));
        err.check(coffin_f16_to_f32(sinter_d, si_f32, static_cast<long long>(T) * S, st, err.buf, CX_ERR_LEN), "f16_to_f32(si)");
        lin_prefill(dl.shared_down.cw, si_f32, T, sout_d, err);
      }
      p_end(P_SHARED);
    }

    // Routed experts (W4G128)
    if (T == 1) {
      void* inter_d = moe_inter_f16_.ptr(static_cast<size_t>(top_k) * I * 2);
      if (did_fuse_shared) {
        p_start();
        if (moe_gu_tpr32_) {
          err.check(coffin_moe_w4g128_gu_silu_fused_decode_tpr32(
                        dl.gu_w4.ptr(), dl.gu_gs.ptr(),
                        dl.shared_gu.cw.w4.ptr(), dl.shared_gu.cw.w4_gs.ptr(),
                        mix_f16_d, sel_d, inter_d, sinter_d, top_k, I, H,
                        st, err.buf, CX_ERR_LEN),
                    "moe_w4g128_gu_silu_fused_decode_tpr32");
        } else {
          err.check(coffin_moe_w4g128_gu_silu_fused_decode(
                        dl.gu_w4.ptr(), dl.gu_gs.ptr(),
                        dl.shared_gu.cw.w4.ptr(), dl.shared_gu.cw.w4_gs.ptr(),
                        mix_f16_d, sel_d, inter_d, sinter_d, top_k, I, H,
                        st, err.buf, CX_ERR_LEN),
                    "moe_w4g128_gu_silu_fused_decode");
        }
        p_end(P_MOE_GU);
        p_start();
        err.check(coffin_moe_w4g128_down_fused_decode(
                      dl.dn_w4.ptr(), dl.dn_gs.ptr(),
                      dl.shared_down.cw.w4.ptr(), dl.shared_down.cw.w4_gs.ptr(),
                      inter_d, sinter_d, sel_d, wgt_d, mix_d, dl.shared_gate.ptr(),
                      h_d, top_k, H, I, st, err.buf, CX_ERR_LEN),
                  "moe_w4g128_down_fused_decode");
        p_end(P_MOE_DN);
      } else if (did_fuse_shared_i8) {
        // Mixed-precision fused MoE: routed experts W4G128 + shared expert INT8 per-row (full precision!)
        void* sinter_f32_d = sgu_f32_.ptr(static_cast<size_t>(I + 1) * sizeof(float));
        p_start();
        err.check(coffin_q4_moe_gu_gate_decode(
                      dl.gu_w4.ptr(), dl.gu_gs.ptr(),
                      dl.shared_gu.cw.w.ptr(), dl.shared_gu.cw.s.ptr(),
                      mix_f16_d, mix_d, sel_d, inter_d, sinter_f32_d, dl.shared_gate.ptr(),
                      top_k, I, H, st, err.buf, CX_ERR_LEN),
                  "q4_moe_gu_gate_decode");
        p_end(P_MOE_GU);
        p_start();
        err.check(coffin_q4_moe_down_decode(
                      dl.dn_w4.ptr(), dl.dn_gs.ptr(),
                      dl.shared_down.cw.w.ptr(), dl.shared_down.cw.s.ptr(),
                      inter_d, sinter_f32_d, sel_d, wgt_d,
                      h_d, top_k, H, I, st, err.buf, CX_ERR_LEN),
                  "q4_moe_down_decode");
        p_end(P_MOE_DN);
      } else {
        void* part_d = (moe_down_mode_ == 1)
                           ? moe_part_f32_.ptr(static_cast<size_t>(top_k) * H * sizeof(float))
                           : nullptr;
        p_start();
        err.check(coffin_moe_w4g128_gu_silu_decode(dl.gu_w4.ptr(), dl.gu_gs.ptr(), mix_f16_d,
                                                   sel_d, inter_d, top_k, I, H,
                                                   st, err.buf, CX_ERR_LEN),
                  "moe_w4g128_gu_silu_decode");
        p_end(P_MOE_GU);
        p_start();
        err.check(coffin_moe_w4g128_down_decode(dl.dn_w4.ptr(), dl.dn_gs.ptr(), inter_d,
                                                sel_d, wgt_d, part_d, h_d,
                                                top_k, H, I, moe_down_mode_,
                                                st, err.buf, CX_ERR_LEN),
                  "moe_w4g128_down_decode");
        err.check(coffin_moe_shared_gate_add_f32(mix_d, dl.shared_gate.ptr(), sout_d, h_d,
                                                 1, H, st, err.buf, CX_ERR_LEN),
                  "moe_shared_gate_add_f32");
        p_end(P_MOE_DN);
      }
      if (li == 0 || li == 39) {
        char bn[32];
        std::snprintf(bn, sizeof(bn), "l%d.router.sel", li); dbg_dump_i32(bn, sel_d, top_k);
        std::snprintf(bn, sizeof(bn), "l%d.router.wgt", li); dbg_dump(bn, wgt_d, top_k);
        std::snprintf(bn, sizeof(bn), "l%d.shared_out", li); dbg_dump(bn, sout_d, H);
        std::snprintf(bn, sizeof(bn), "l%d.moe_h", li); dbg_dump(bn, h_d, H);
      }
    } else {
      const int Ntot = T * top_k;
      void* cnt_d = moe_counts_.ptr(static_cast<size_t>(E) * sizeof(int32_t));
      void* off_d = moe_offsets_.ptr(static_cast<size_t>(E + 1) * sizeof(int32_t));
      void* cur_d = moe_cursor_.ptr(static_cast<size_t>(E) * sizeof(int32_t));
      void* pos_d = moe_pos_.ptr(static_cast<size_t>(Ntot) * sizeof(int32_t));
      const bool mixed = T >= 32 && moe_prefill_mode_ == 1 && be_.cublas().available();
      void* xs_d = nullptr;
      void* is_d = nullptr;
      void* os_d = nullptr;
      p_start();
      if (mixed) {
        err.check(coffin_q4_moe_counts(sel_d, cnt_d, Ntot, E, st, err.buf, CX_ERR_LEN),
                  "q4_moe_counts");
        std::vector<int32_t> counts(E);
        if (corex::detail::cudaMemcpyAsync(counts.data(), cnt_d, E * sizeof(int32_t),
                                          corex::CX_MEMCPY_DEVICE_TO_HOST, be_.device().stream()) != 0)
          throw corex::CxError("CorexQwen4Runner: failed to read expert counts");
        be_.device().synchronize();

        const bool use_gu_f16 = moe_gu_f16_ && H <= 2048;
        const int limit = moe_batch_dq_ ? 4 * tp_world_ : 1;
        const bool strided = !use_gu_f16 && be_.cublas().has_strided_batched() &&
                             env_flag_default("COFFIN_CX_Q4_MOE_STRIDED", true);
        const corex::Q4ExpertPlan plan(counts, moe_cb_min_, limit, strided);
        const size_t bytes = plan.data.size() * sizeof(int32_t);
        auto* cursor = static_cast<int32_t*>(moe_dq_ids_.ptr(bytes));
        if (corex::detail::cudaMemcpy(cursor, plan.data.data(), bytes,
                                      corex::CX_MEMCPY_HOST_TO_DEVICE) != 0)
          throw corex::CxError("CorexQwen4Runner: failed to upload expert plan");
        const int32_t* ids = cursor + E;
        const int32_t* tiles = ids + plan.hot;
        const size_t rows = plan.rows;
        const bool grew = rows * H * 2 > moe_x_sorted_f16_.cap;
        xs_d = moe_x_sorted_f16_.ptr(rows * H * 2);
        is_d = moe_inter_sorted_f16_.ptr(rows * I * 2);
        os_d = moe_out_sorted_f32_.ptr(rows * H * sizeof(float));
        // All real rows are overwritten. Padding is never scattered back,
        // so initialize it only on allocation, not once for every layer.
        if (grew && plan.rows > Ntot)
          moe_x_sorted_f16_.buf.zero_async(rows * H * 2, be_.device().stream());
        err.check(coffin_q4_moe_gather(sel_d, mix_f16_d, cursor, pos_d, xs_d, T, top_k, H,
                                       st, err.buf, CX_ERR_LEN), "q4_moe_gather");
        auto* dq = static_cast<uint16_t*>(moe_dq_w_f16_.ptr(static_cast<size_t>(limit) * 2 * I * H * 2));
        void* gu_out = moe_dq_y_f32_.ptr(static_cast<size_t>(plan.hot_rows) * 2 * I * (use_gu_f16 ? 2 : 4));

        auto project = [&](bool down) {
          const int n = down ? H : 2 * I, k = down ? I : H;
          const void* w4 = down ? dl.dn_w4.ptr() : dl.gu_w4.ptr();
          const void* gs = down ? dl.dn_gs.ptr() : dl.gu_gs.ptr();
          const auto* x = static_cast<const uint16_t*>(down ? is_d : xs_d);
          void* out = down ? os_d : gu_out;
          for (const auto& batch : plan.batches) {
            err.check(coffin_dequant_w4g128_batch_to_f16(w4, gs, ids + batch.first,
                                                         batch.count, dq, n, k, st, err.buf, CX_ERR_LEN),
                      "q4_dequant_batch");
            if (batch.rows) {
              const auto start = static_cast<size_t>(batch.start);
              if (be_.cublas().gemm_sb_f16_tn_f32(dq, x + start * k, static_cast<float*>(out) + start * n,
                                                  batch.rows, n, k, batch.count, be_.device().stream()) != 0)
                throw corex::CxError("CorexQwen4Runner: batched expert GEMM failed");
            } else {
              for (int j = 0; j < batch.count; ++j) {
                const int e = plan.data[E + batch.first + j];
                const auto start = static_cast<size_t>(plan.data[e]);
                const auto* w = dq + static_cast<size_t>(j) * n * k;
                const int rc = !down && use_gu_f16
                    ? be_.cublas().gemm_ex_f16_tn_f16(w, x + start * k, static_cast<uint16_t*>(out) + start * n,
                                                      counts[e], n, k, be_.device().stream())
                    : be_.cublas().gemm_ex_f16_tn_f32(w, x + start * k, static_cast<float*>(out) + start * n,
                                                      counts[e], n, k, be_.device().stream());
                if (rc) throw corex::CxError("CorexQwen4Runner: expert GEMM failed");
              }
            }
          }
          if (!down && plan.hot_rows) {
            auto silu = use_gu_f16 ? coffin_moe_shared_gate_silu_f16_from_f16 : coffin_moe_shared_gate_silu_f16;
            err.check(silu(gu_out, is_d, plan.hot_rows, I, st, err.buf, CX_ERR_LEN), "q4_expert_silu");
          }
          if (plan.tiles())
            err.check(coffin_q4_moe_small_tiles(w4, gs, x, down ? os_d : is_d, tiles, plan.tiles(),
                                                 down, I, H, st, err.buf, CX_ERR_LEN), "q4_moe_small_tiles");
        };
        project(false);
        p_end(P_MOE_GU);
        p_start();
        project(true);
      } else {
        void* ws_d = moe_wgt_sorted_.ptr(static_cast<size_t>(Ntot) * sizeof(float));
        xs_d = moe_x_sorted_f16_.ptr(static_cast<size_t>(Ntot) * H * 2);
        is_d = moe_inter_sorted_f16_.ptr(static_cast<size_t>(Ntot) * I * 2);
        os_d = moe_out_sorted_f32_.ptr(static_cast<size_t>(Ntot) * H * sizeof(float));
        err.check(coffin_moe_build_groups(sel_d, wgt_d, mix_f16_d, mix_d,
                                          cnt_d, off_d, cur_d, pos_d, xs_d, ws_d,
                                          T, E, top_k, H, st, err.buf, CX_ERR_LEN),
                  "moe_build_groups");
      }
      if (!mixed && T >= 32 && (moe_prefill_mode_ == 2 || moe_prefill_mode_ == 3) && be_.cublas().available()) {
        std::vector<int32_t> off_h(E + 1);
        corex::detail::cudaMemcpyAsync(off_h.data(), off_d, (E + 1) * sizeof(int32_t),
                                       corex::CX_MEMCPY_DEVICE_TO_HOST, be_.device().stream());
        be_.device().synchronize();
        const int max_cnt = [&]() {
          int m = 1;
          for (int e = 0; e < E; ++e) m = std::max(m, off_h[e + 1] - off_h[e]);
          return m;
        }();
        const int gu_k8 = H / 8, gu_ng = H / 128;
        const int dn_k8 = I / 8, dn_ng = I / 128;
        if (moe_prefill_mode_ == 3) {
          // ATG Mode 3: Batched W4->INT8 [K, N] transposed (L2-hot!) + chord-routed libcublas INT8 NN!
          // Proven in q4_chord_bench: moe_gu_128: 0.100ms FP16 -> 0.058ms INT8+32 (+72%!),
          //                           moe_dn_128: 0.033ms FP16 -> 0.027ms INT8+96 (+22%!).
          struct ExpRange { int e, p0, cnt; };
          std::vector<ExpRange> big_exps, small_exps;
          big_exps.reserve(E); small_exps.reserve(E);
          for (int e = 0; e < E; ++e) {
            const int p0 = off_h[e], cnt = off_h[e + 1] - p0;
            if (cnt <= 0) continue;
            if (cnt >= moe_cb_min_) big_exps.push_back({e, p0, cnt});
            else small_exps.push_back({e, p0, cnt});
          }
          const int B_GU = (moe_batch_dq_ != 0) ? (8 * tp_world_) : 1;  // 16 MB L2-hot across TP1/2/4!
          const int B_DN = (moe_batch_dq_ != 0) ? (8 * tp_world_) : 1;  // 8 MB L2-hot across TP1/2/4!
          const int gu_N = 2 * I;
          const int ldc_gu = gu_N + 32;
          const int ldc_dn = H + 96;
          void* x_q = moe_dq_x_i8_.ptr(static_cast<size_t>(Ntot) * std::max(H, I));
          void* x_s = moe_dq_xs_.ptr(static_cast<size_t>(Ntot) * sizeof(float));
          err.check(coffin_quant_act_i8_from_f16(xs_d, x_q, x_s, Ntot, H, st, err.buf, CX_ERR_LEN),
                    "quant_xs_i8(m3)");
          void* dq_w = moe_dq_w_i8_.ptr(static_cast<size_t>(B_GU) * gu_N * H);
          void* dq_s = moe_dq_ws_.ptr(static_cast<size_t>(B_GU) * gu_N * sizeof(float));
          void* c_i32 = moe_dq_c_i32_.ptr(static_cast<size_t>(max_cnt) * std::max(ldc_gu, ldc_dn) * sizeof(int32_t));
          void* ids_d = moe_dq_ids_.ptr(static_cast<size_t>(E) * sizeof(int32_t));
          if (!big_exps.empty()) {
            std::vector<int32_t> all_ids(big_exps.size());
            for (size_t i = 0; i < big_exps.size(); ++i) all_ids[i] = big_exps[i].e;
            corex::detail::cudaMemcpy(ids_d, all_ids.data(), all_ids.size() * sizeof(int32_t),
                                      corex::CX_MEMCPY_HOST_TO_DEVICE);
          }
          // Reuse is_d as [Ntot, I] int8 intermediate (half the size of f16!).
          int8_t* i_q = static_cast<int8_t*>(is_d);
          float* i_s = static_cast<float*>(moe_dq_y_f32_.ptr(static_cast<size_t>(Ntot) * sizeof(float)));
          for (size_t i0 = 0; i0 < big_exps.size(); i0 += static_cast<size_t>(B_GU)) {
            const int B = static_cast<int>(std::min(static_cast<size_t>(B_GU), big_exps.size() - i0));
            err.check(coffin_dequant_w4g128_batch_to_i8_kn(
                          dl.gu_w4.ptr(), dl.gu_gs.ptr(), static_cast<const int32_t*>(ids_d) + i0,
                          B, dq_w, dq_s, gu_N, H, st, err.buf, CX_ERR_LEN),
                      "dq_gu_i8_kn");
            for (int b = 0; b < B; ++b) {
              const auto& er = big_exps[i0 + b];
              const int8_t* wb = static_cast<const int8_t*>(dq_w) + static_cast<size_t>(b) * gu_N * H;
              const float* ws = static_cast<const float*>(dq_s) + static_cast<size_t>(b) * gu_N;
              if (be_.cublas().gemm_ex_i8_nn(
                      wb, static_cast<const int8_t*>(x_q) + static_cast<size_t>(er.p0) * H,
                      static_cast<int32_t*>(c_i32), er.cnt, gu_N, H, ldc_gu,
                      be_.device().stream()) != 0) {
                throw corex::CxError("CorexQwen4Runner: moe gu i8 nn cublas failed");
              }
              err.check(coffin_w8a8_gu_silu_quant_i8_range_ldc(
                            c_i32, static_cast<const float*>(x_s), ws,
                            i_q, i_s, er.p0, er.cnt, I, ldc_gu, st, err.buf, CX_ERR_LEN),
                        "w8a8_gu_silu_range_ldc");
            }
          }
          // Small experts: run W4->f16 one_range into temp then quant? Better: put small experts into f16
          // tail of moe_dq_w_f16_ and quantize their slice into (i_q, i_s)!
          if (!small_exps.empty()) {
            void* sm_f16 = moe_dq_w_f16_.ptr(static_cast<size_t>(Ntot) * I * 2);
            for (const auto& er : small_exps) {
              err.check(coffin_moe_w4g128_gu_silu_one_range(
                            dl.gu_w4.ptr(), dl.gu_gs.ptr(), xs_d, sm_f16,
                            er.e, er.p0, er.cnt, I, H, st, err.buf, CX_ERR_LEN),
                        "moe_gu_one_range(m3)");
              err.check(coffin_quant_act_i8_from_f16(
                            static_cast<uint16_t*>(sm_f16) + static_cast<size_t>(er.p0) * I,
                            i_q + static_cast<size_t>(er.p0) * I,
                            i_s + er.p0, er.cnt, I, st, err.buf, CX_ERR_LEN),
                        "quant_sm_i8(m3)");
            }
          }
          p_end(P_MOE_GU);
          p_start();
          void* dq_dn = moe_dq_w_i8_.ptr(static_cast<size_t>(B_DN) * H * I);
          void* dq_dns = moe_dq_ws_.ptr(static_cast<size_t>(B_DN) * H * sizeof(float));
          for (size_t i0 = 0; i0 < big_exps.size(); i0 += static_cast<size_t>(B_DN)) {
            const int B = static_cast<int>(std::min(static_cast<size_t>(B_DN), big_exps.size() - i0));
            err.check(coffin_dequant_w4g128_batch_to_i8_kn(
                          dl.dn_w4.ptr(), dl.dn_gs.ptr(), static_cast<const int32_t*>(ids_d) + i0,
                          B, dq_dn, dq_dns, H, I, st, err.buf, CX_ERR_LEN),
                      "dq_dn_i8_kn");
            for (int b = 0; b < B; ++b) {
              const auto& er = big_exps[i0 + b];
              const int8_t* wb = static_cast<const int8_t*>(dq_dn) + static_cast<size_t>(b) * H * I;
              const float* ws = static_cast<const float*>(dq_dns) + static_cast<size_t>(b) * H;
              if (be_.cublas().gemm_ex_i8_nn(
                      wb, i_q + static_cast<size_t>(er.p0) * I,
                      static_cast<int32_t*>(c_i32), er.cnt, H, I, ldc_dn,
                      be_.device().stream()) != 0) {
                throw corex::CxError("CorexQwen4Runner: moe dn i8 nn cublas failed");
              }
              err.check(coffin_w8a8_epilogue_ldc(
                            c_i32, i_s + er.p0, ws,
                            static_cast<float*>(os_d) + static_cast<size_t>(er.p0) * H,
                            er.cnt, H, ldc_dn, H, CX_KF32, st, err.buf, CX_ERR_LEN),
                        "w8a8_epi_ldc(m3)");
            }
          }
          if (!small_exps.empty()) {
            void* sm_f16 = moe_dq_w_f16_.ptr(static_cast<size_t>(Ntot) * I * 2);
            for (const auto& er : small_exps) {
              err.check(coffin_moe_w4g128_down_one_range(
                            dl.dn_w4.ptr(), dl.dn_gs.ptr(), sm_f16, os_d,
                            er.e, er.p0, er.cnt, H, I, st, err.buf, CX_ERR_LEN),
                        "moe_dn_one_range(m3)");
            }
          }
        } else {
          // Mode 2: W4->INT8 per-row + quant_act_i8_from_f16 + libcublas INT8 TN (55 TOPS!)
          void* x_q = moe_dq_x_i8_.ptr(static_cast<size_t>(Ntot) * H);
          void* x_s = moe_dq_xs_.ptr(static_cast<size_t>(Ntot) * sizeof(float));
          err.check(coffin_quant_act_i8_from_f16(xs_d, x_q, x_s, Ntot, H, st, err.buf, CX_ERR_LEN),
                    "quant_xs_i8");
          void* dq_w = moe_dq_w_i8_.ptr(static_cast<size_t>(2 * I) * H);
          void* dq_s = moe_dq_ws_.ptr(static_cast<size_t>(2 * I) * sizeof(float));
          void* c_i32 = moe_dq_c_i32_.ptr(static_cast<size_t>(max_cnt) * 2 * I * sizeof(int32_t));
          for (int e = 0; e < E; ++e) {
            const int p0 = off_h[e], cnt = off_h[e + 1] - p0;
            if (cnt <= 0) continue;
            err.check(coffin_dequant_w4g128_to_i8_per_row(
                          static_cast<const uint32_t*>(dl.gu_w4.ptr()) + static_cast<size_t>(e) * (2 * I) * gu_k8,
                          static_cast<const uint16_t*>(dl.gu_gs.ptr()) + static_cast<size_t>(e) * (2 * I) * gu_ng,
                          dq_w, dq_s, 2 * I, H, st, err.buf, CX_ERR_LEN),
                      "dequant_gu_i8");
            if (be_.cublas().gemm_ex_i8_tn(
                    static_cast<const int8_t*>(dq_w),
                    static_cast<const int8_t*>(x_q) + static_cast<size_t>(p0) * H,
                    static_cast<int32_t*>(c_i32), cnt, 2 * I, H, be_.device().stream()) != 0) {
              throw corex::CxError("CorexQwen4Runner: moe gu i8 cublas failed");
            }
            err.check(coffin_w8a8_gu_silu_quant_i8(
                          c_i32, static_cast<const float*>(x_s) + p0, dq_s,
                          static_cast<int8_t*>(moe_inter_sorted_f16_.ptr(static_cast<size_t>(Ntot) * I)) + static_cast<size_t>(p0) * I,
                          static_cast<float*>(moe_wgt_sorted_.ptr(static_cast<size_t>(Ntot) * sizeof(float))) + p0,
                          cnt, I, st, err.buf, CX_ERR_LEN),
                      "w8a8_gu_silu_quant_i8(moe)");
          }
          p_end(P_MOE_GU);
          p_start();
          void* i_q = moe_inter_sorted_f16_.ptr(static_cast<size_t>(Ntot) * I);
          void* i_s = moe_wgt_sorted_.ptr(static_cast<size_t>(Ntot) * sizeof(float));
          void* dq_dn = moe_dq_w_i8_.ptr(static_cast<size_t>(H) * I);
          void* dq_dns = moe_dq_ws_.ptr(static_cast<size_t>(H) * sizeof(float));
          void* c_dn = moe_dq_c_i32_.ptr(static_cast<size_t>(max_cnt) * H * sizeof(int32_t));
          for (int e = 0; e < E; ++e) {
            const int p0 = off_h[e], cnt = off_h[e + 1] - p0;
            if (cnt <= 0) continue;
            err.check(coffin_dequant_w4g128_to_i8_per_row(
                          static_cast<const uint32_t*>(dl.dn_w4.ptr()) + static_cast<size_t>(e) * H * dn_k8,
                          static_cast<const uint16_t*>(dl.dn_gs.ptr()) + static_cast<size_t>(e) * H * dn_ng,
                          dq_dn, dq_dns, H, I, st, err.buf, CX_ERR_LEN),
                      "dequant_dn_i8");
            if (be_.cublas().gemm_ex_i8_tn(
                    static_cast<const int8_t*>(dq_dn),
                    static_cast<const int8_t*>(i_q) + static_cast<size_t>(p0) * I,
                    static_cast<int32_t*>(c_dn), cnt, H, I, be_.device().stream()) != 0) {
              throw corex::CxError("CorexQwen4Runner: moe dn i8 cublas failed");
            }
            err.check(coffin_w8a8_epilogue_ldc(
                          c_dn, static_cast<const float*>(i_s) + p0, dq_dns,
                          static_cast<float*>(os_d) + static_cast<size_t>(p0) * H,
                          cnt, H, H, H, CX_KF32, st, err.buf, CX_ERR_LEN),
                      "w8a8_epi(moe)");
          }
        }
      } else if (!mixed) {
        err.check(coffin_moe_w4g128_gu_silu_prefill(dl.gu_w4.ptr(), dl.gu_gs.ptr(), xs_d,
                                                    off_d, is_d, E, I, H,
                                                    st, err.buf, CX_ERR_LEN),
                  "moe_w4g128_gu_silu_prefill");
        p_end(P_MOE_GU);
        p_start();
        err.check(coffin_moe_w4g128_down_prefill(dl.dn_w4.ptr(), dl.dn_gs.ptr(), is_d,
                                                 off_d, os_d, E, H, I,
                                                 st, err.buf, CX_ERR_LEN),
                  "moe_w4g128_down_prefill");
      }
      err.check(coffin_moe_scatter_reduce_f32(os_d, pos_d, wgt_d, mix_d,
                                              dl.shared_gate.ptr(), sout_d, h_d,
                                              T, top_k, H, st, err.buf, CX_ERR_LEN),
                "moe_scatter_reduce_f32");
      p_end(P_MOE_DN);
    }

    // TP all-reduce after MoE (shared + routed)
    if (tp_world_ > 1 && tp_bus_ != nullptr) {
      p_start();
      if (mapped) {
        tp_bus_->reduce_mapped(tp_rank_, 1, reduced, be_.device().stream(), err);
        h_d = tp_bus_->mapped_device[tp_rank_][tp_rank_];
      } else {
        tp_bus_->all_reduce_sum_f32(tp_rank_, h_d, T * H, be_.device().stream(), err);
      }
      p_end(P_AR_M);
    }

    // Fused MLP write-back + NEXT layer's attn grouped RMSNorm (or terminal mixer!).
    const bool skip_last_inj = (!split_vocab && tp_rank_ != 0 && li + 1 == spec_.num_layers);
    const OwnedHyper& next_hc = (li + 1 < spec_.num_layers) ? layers_[li + 1].attn_hc : terminal_;
    if (skip_last_inj) {
      // Only rank zero computes logits when the vocabulary is not split.
    } else if (li + 1 < spec_.num_layers && has_ple_ && !skip_ple && (li + 1) == ple_layer_idx_ && ple_emb_f32_d != nullptr) {
      // PLE mutates x_d before layer 1's attn_hc, so inject into un-normalized x_d.
      err.check(coffin_hc_inject_f32(reduced, x_d, inj_d, x_next_d, T, hc, H,
                                     st, err.buf, CX_ERR_LEN),
                "hc_inject_f32");
      std::swap(x_d, x_next_d);
      xn_ready = false;
      pending_inject = false;
    } else if (use_persist) {
      // Deferred into next layer's persistent 16-SM attn_hc / term_hc kernel!
      pending_inject = true;
    } else {
      fuse_inject_next_rms(next_hc);
    }
  }

  // 本步写入的 KV 槽位已在设备池落盘：标记驻留（设备池即真值，无主机回写）。
  for (int i = 0; i < T; ++i) {
    const int s = req.slot_row[start_pos + i];
    if (s >= 0 && s < static_cast<int>(slot_resident_.size())) slot_resident_[s] = 1;
  }

  VerifyResult res;
  if (!split_vocab && tp_rank_ != 0) return res;
  if (want_hidden && tp_rank_ == 0) {
    res.hidden.resize(T);
    std::vector<float> h_host(static_cast<size_t>(T) * hcH);
    corex::detail::cudaMemcpyAsync(h_host.data(), x_d, h_host.size() * sizeof(float),
                                   corex::CX_MEMCPY_DEVICE_TO_HOST, be_.device().stream());
    be_.device().synchronize();
    for (int t = 0; t < T; ++t) {
      res.hidden[t].assign(h_host.data() + t * hcH, h_host.data() + (t + 1) * hcH);
    }
  }

  // Terminal collapse mixer -> lm_head (only last `keep` rows!)
  p_start();
  if (use_persist && terminal_.down.cw.w4.ptr() && terminal_.up.cw.w4.ptr()) {
    const uint32_t inc = (persist_hc_mode_ == 2) ? 64u : 16u;
    const uint32_t target = (++bar_step_t_) * inc;
    auto fn = (persist_hc_mode_ == 2) ? coffin_hc_inj_read_64blk_decode : coffin_hc_inj_read_16sm_decode;
    err.check(fn(pending_inject ? 1 : 0, 1, 0, 0,
                 h_d, static_cast<float*>(x_d), static_cast<const float*>(inj_d),
                 static_cast<const float*>(terminal_.gain.ptr()),
                 static_cast<float*>(xn_d), xn_f16_d,
                 terminal_.down.cw.w4.ptr(), terminal_.down.cw.w4_gs.ptr(), nullptr,
                 low_f16_d, nullptr,
                 terminal_.up.cw.w4.ptr(), terminal_.up.cw.w4_gs.ptr(),
                 mix_f16_d, static_cast<float*>(mix_d),
                 nullptr, nullptr, nullptr, nullptr, nullptr,
                 static_cast<uint32_t*>(bar_ctrs_.ptr()) + 8, target,
                 hc, H, R, 0, 0, 0, spec_.rms_eps, st, err.buf, CX_ERR_LEN),
              "hc_inj_read_persist(term)");
  } else {
    run_hc_read(terminal_, keep > 8);
  }
  p_end(P_TERM);

  void* logits_d = logits_dev_.ptr(static_cast<size_t>(keep) * V * sizeof(float));
  const int l_off = T - keep;
  p_start();
  if (keep == 1) {
    const void* mf16 = static_cast<const uint16_t*>(mix_f16_d) + static_cast<size_t>(l_off) * H;
    const void* mf32 = static_cast<const float*>(mix_d) + static_cast<size_t>(l_off) * H;
    if (split_vocab) {
      // Rank zero keeps the full matrix for prefill. Its decode slice starts at row 0.
      err.check(coffin_gemv_nk_i8(lm_head_.cw.w.ptr(), mf32, CX_KF32, lm_head_.cw.s.ptr(),
                                  V, H, logits_d, 128, 4, 2, st, err.buf, CX_ERR_LEN),
                "q4_lm_shard");
    } else {
      lin_decode(lm_head_.cw, mf16, mf32, logits_d, false, err);
    }
  } else {
    const void* mf32 = static_cast<const float*>(mix_d) + static_cast<size_t>(l_off) * H;
    lin_prefill(lm_head_.cw, mf32, keep, logits_d, err);
  }
  p_end(P_LM);

  res.logits.resize(keep);
  if (keep == 1) {
    corex::detail::cudaMemcpyAsync(logits_pin_.ptr(), logits_d, static_cast<size_t>(V) * sizeof(float),
                                   corex::CX_MEMCPY_DEVICE_TO_HOST, be_.device().stream());
    be_.device().synchronize();
    res.logits[0].assign(static_cast<const float*>(logits_pin_.ptr()),
                         static_cast<const float*>(logits_pin_.ptr()) + V);
  } else {
    std::vector<float> l_host(static_cast<size_t>(keep) * V);
    corex::detail::cudaMemcpyAsync(l_host.data(), logits_d, l_host.size() * sizeof(float),
                                   corex::CX_MEMCPY_DEVICE_TO_HOST, be_.device().stream());
    be_.device().synchronize();
    for (int i = 0; i < keep; ++i) {
      res.logits[i].assign(l_host.data() + static_cast<size_t>(i) * V,
                           l_host.data() + static_cast<size_t>(i + 1) * V);
    }
  }

  if (do_prof) {
    for (const auto& pr : pranges) {
      float ms = 0.f;
      corex::detail::cudaEventElapsedTime(&ms, pr.a, pr.b);
      p_sum[pr.id] += ms;
    }
    for (CXevent e : ev_pool) corex::detail::cudaEventDestroy(e);
    ++p_steps;
    if ((T == 1 && (p_steps == 16 || p_steps == 32 || p_steps == 64)) || T > 1) {
      static const char* names[P_N] = {
          "embed", "ple", "attn_hc", "qkvzb_a", "delta", "lin_out", "qkv", "attn",
          "o_proj", "ar_attn", "mlp_hc", "router", "moe_gu", "moe_dn", "shared",
          "ar_mlp", "hc_inj", "term_hc", "lm_head"};
      double tot = 0;
      for (int i = 0; i < P_N; ++i) tot += p_sum[i] / p_steps;
      std::fprintf(stderr, "[prof%s] T=%d steps=%d avg: total=%.3f ms (%.2f tok/s)\n",
                   T > 1 ? "_pf" : "", T, p_steps, tot, (tot > 0 ? (T * 1000.0 / tot) : 0.0));
      for (int i = 0; i < P_N; ++i) {
        const double v = p_sum[i] / p_steps;
        if (v >= 0.005) {
          std::fprintf(stderr, "  %-10s %8.3f ms (%5.1f%%)\n",
                       names[i], v, tot > 0 ? 100.0 * v / tot : 0.0);
        }
      }
      std::fflush(stderr);
    }
  }
  return res;
}

// CorexQwen4TpRunner: single-process multi-GPU TP2/TP4 runner

class CorexQwen4TpRunner : public Qwen4DeviceRunner {
 public:
  explicit CorexQwen4TpRunner(const Qwen4DeviceSpec& full_spec) : world_(full_spec.tp_world) {
    if (world_ != 2 && world_ != 4) {
      throw std::runtime_error("CorexQwen4TpRunner: tp_world must be 2 or 4");
    }
    int avail = 0;
    corex::checkCx(corex::detail::cudaGetDeviceCount(&avail), "cudaGetDeviceCount(TP)");
    if (avail < world_) {
      throw std::runtime_error("CorexQwen4TpRunner: need " + std::to_string(world_) +
                               " visible CoreX GPUs, got " + std::to_string(avail));
    }
    int dev_ids[4] = {0, 1, 2, 3};
    if (const char* env_d = std::getenv("COFFIN_CX_Q4_TP_DEVS"); env_d && *env_d) {
      int parsed = 0;
      const char* p = env_d;
      while (*p && parsed < world_) {
        dev_ids[parsed++] = std::atoi(p);
        while (*p && *p != ',') ++p;
        if (*p == ',') ++p;
      }
    }
    bus_.init(world_, dev_ids);
    const bool ordered_decode = full_spec.hidden == TpAllReduceBus::kDecodeWidth &&
        (bus_.mode == TpCommMode::Auto || bus_.mode == TpCommMode::HostPinned);
    if (bus_.mode == TpCommMode::Auto && ordered_decode && bus_.all_p2p &&
        env_flag_default("COFFIN_CX_Q4_TP_MAPPED", true)) {
      try {
        bus_.init_mapped_decode();
      } catch (const corex::CxError& e) {
        std::fprintf(stderr, "[tp%d] using host reduction after mapping failed (%s)\n",
                     world_, e.what());
      }
    }
    // Auto uses an identical FP32 sum on every rank for T=1. Other
    // reductions may accumulate operands in different orders across ranks.
    if (ordered_decode && full_spec.lm_head.n == full_spec.vocab &&
        full_spec.vocab % world_ == 0 && full_spec.lm_head.q && full_spec.lm_head.s &&
        env_flag_default("COFFIN_CX_Q4_TP_LM_HEAD", true)) {
      bus_.decode_vocab = full_spec.vocab / world_;
    }

    std::fprintf(stderr, "[tp%d] decode mapped=%d vocab_per_rank=%d\n",
                 world_, bus_.mapped_decode ? 1 : 0, bus_.decode_vocab);
    // 1. Construct per-rank CorexBackend + sharded CorexQwen4Runner
    backends_.resize(world_);
    runners_.resize(world_);
    std::vector<int> kh_starts(world_, 0);
    for (int r = 0; r < world_; ++r) {
      corex::checkCx(corex::detail::cudaSetDevice(dev_ids[r]), "cudaSetDevice(TP init)");
      backends_[r] = std::make_unique<CorexBackend>(dev_ids[r]);
      TpSlicedHost host;
      int kh0 = 0;
      Qwen4DeviceSpec sp = slice_qwen4_spec_for_tp(full_spec, r, world_, host, &kh0);
      if (r && bus_.decode_vocab) {
        const int n = bus_.decode_vocab;
        sp.lm_head = host.slice_lin_rows(full_spec.lm_head, {{r * n, (r + 1) * n}});
        sp.terminal = full_spec.terminal;
      }
      kh_starts[r] = kh0;
      runners_[r] = std::make_unique<CorexQwen4Runner>(
          *backends_[r], sp, r, world_, full_spec.nkv, kh0, &bus_);
    }

    // 2. Single-pass read of experts_w4.bin -> slice & upload to all ranks (zero 4x disk read!)
    if (!full_spec.experts_w4_path.empty()) {
      std::FILE* fp = std::fopen(full_spec.experts_w4_path.c_str(), "rb");
      if (!fp) throw std::runtime_error("CorexQwen4TpRunner: cannot open " + full_spec.experts_w4_path);
      const int H = full_spec.hidden;
      auto read_exact = [&](int64_t off, void* dst, size_t bytes) {
        if (std::fseek(fp, static_cast<long>(off), SEEK_SET) != 0) {
          std::fclose(fp);
          throw std::runtime_error("CorexQwen4TpRunner: fseek failed");
        }
        if (std::fread(dst, 1, bytes, fp) != bytes) {
          std::fclose(fp);
          throw std::runtime_error("CorexQwen4TpRunner: short read on experts_w4.bin");
        }
      };
      std::vector<uint8_t> raw_gu_w4, raw_gu_gs, raw_dn_w4, raw_dn_gs;
      std::vector<uint8_t> sh_gu_w4, sh_gu_gs, sh_dn_w4, sh_dn_gs;
      for (int li = 0; li < full_spec.num_layers; ++li) {
        const Qwen4DeviceLayer& fl = full_spec.layers[li];
        const int E = fl.E, I = fl.I, I_s = I / world_;
        const size_t gu_w4_b = static_cast<size_t>(E) * (2 * I) * (H / 8) * 4;
        const size_t gu_gs_b = static_cast<size_t>(E) * (2 * I) * (H / 128) * 2;
        const size_t dn_w4_b = static_cast<size_t>(E) * H * (I / 8) * 4;
        const size_t dn_gs_b = static_cast<size_t>(E) * H * (I / 128) * 2;
        raw_gu_w4.resize(gu_w4_b); raw_gu_gs.resize(gu_gs_b);
        raw_dn_w4.resize(dn_w4_b); raw_dn_gs.resize(dn_gs_b);
        read_exact(full_spec.experts_gu_w4_off[li], raw_gu_w4.data(), gu_w4_b);
        read_exact(full_spec.experts_gu_gs_off[li], raw_gu_gs.data(), gu_gs_b);
        read_exact(full_spec.experts_dn_w4_off[li], raw_dn_w4.data(), dn_w4_b);
        read_exact(full_spec.experts_dn_gs_off[li], raw_dn_gs.data(), dn_gs_b);

        const size_t s_gu_w4_b = gu_w4_b / world_;
        const size_t s_gu_gs_b = gu_gs_b / world_;
        const size_t s_dn_w4_b = dn_w4_b / world_;
        const size_t s_dn_gs_b = dn_gs_b / world_;
        sh_gu_w4.resize(s_gu_w4_b); sh_gu_gs.resize(s_gu_gs_b);
        sh_dn_w4.resize(s_dn_w4_b); sh_dn_gs.resize(s_dn_gs_b);

        const size_t gu_rb = static_cast<size_t>(H / 8) * 4;
        const size_t gs_rb = static_cast<size_t>(H / 128) * 2;
        const size_t dn_full_w = static_cast<size_t>(I / 8) * 4;
        const size_t dn_sh_w = static_cast<size_t>(I_s / 8) * 4;
        const size_t dn_full_s = static_cast<size_t>(I / 128) * 2;
        const size_t dn_sh_s = static_cast<size_t>(I_s / 128) * 2;

        for (int r = 0; r < world_; ++r) {
          for (int e = 0; e < E; ++e) {
            const uint8_t* sg = raw_gu_w4.data() + static_cast<size_t>(e) * 2 * I * gu_rb;
            uint8_t* dg = sh_gu_w4.data() + static_cast<size_t>(e) * 2 * I_s * gu_rb;
            std::memcpy(dg, sg + static_cast<size_t>(r * I_s) * gu_rb, I_s * gu_rb);
            std::memcpy(dg + I_s * gu_rb, sg + static_cast<size_t>(I + r * I_s) * gu_rb, I_s * gu_rb);

            const uint8_t* sgs = raw_gu_gs.data() + static_cast<size_t>(e) * 2 * I * gs_rb;
            uint8_t* dgs = sh_gu_gs.data() + static_cast<size_t>(e) * 2 * I_s * gs_rb;
            std::memcpy(dgs, sgs + static_cast<size_t>(r * I_s) * gs_rb, I_s * gs_rb);
            std::memcpy(dgs + I_s * gs_rb, sgs + static_cast<size_t>(I + r * I_s) * gs_rb, I_s * gs_rb);

            const uint8_t* sd = raw_dn_w4.data() + static_cast<size_t>(e) * H * dn_full_w;
            uint8_t* dd = sh_dn_w4.data() + static_cast<size_t>(e) * H * dn_sh_w;
            const uint8_t* sds = raw_dn_gs.data() + static_cast<size_t>(e) * H * dn_full_s;
            uint8_t* dds = sh_dn_gs.data() + static_cast<size_t>(e) * H * dn_sh_s;
            for (int d = 0; d < H; ++d) {
              std::memcpy(dd + d * dn_sh_w, sd + d * dn_full_w + r * dn_sh_w, dn_sh_w);
              std::memcpy(dds + d * dn_sh_s, sds + d * dn_full_s + r * dn_sh_s, dn_sh_s);
            }
          }
          corex::checkCx(corex::detail::cudaSetDevice(dev_ids[r]), "cudaSetDevice(TP upload)");
          corex::CxDeviceBuffer b_gw(s_gu_w4_b), b_gg(s_gu_gs_b), b_dw(s_dn_w4_b), b_dg(s_dn_gs_b);
          b_gw.copy_host_to_device(sh_gu_w4.data(), s_gu_w4_b);
          b_gg.copy_host_to_device(sh_gu_gs.data(), s_gu_gs_b);
          b_dw.copy_host_to_device(sh_dn_w4.data(), s_dn_w4_b);
          b_dg.copy_host_to_device(sh_dn_gs.data(), s_dn_gs_b);
          runners_[r]->set_layer_experts(li, std::move(b_gw), std::move(b_gg),
                                         std::move(b_dw), std::move(b_dg));
        }
      }
      std::fclose(fp);
    }

    // 3. Log exact per-card VRAM usage via cudaMemGetInfo
    for (int r = 0; r < world_; ++r) {
      corex::detail::cudaSetDevice(dev_ids[r]);
      size_t free_b = 0, total_b = 0;
      if (corex::detail::cudaMemGetInfo(&free_b, &total_b) == 0) {
        std::fprintf(stderr, "[tp%d] dev%d vram used=%.2f GiB / %.2f GiB (free=%.2f GiB)\n",
                     world_, dev_ids[r],
                     (total_b - free_b) / (1024.0 * 1024.0 * 1024.0),
                     total_b / (1024.0 * 1024.0 * 1024.0),
                     free_b / (1024.0 * 1024.0 * 1024.0));
      }
    }
    std::fflush(stderr);

    // 4. Start persistent worker threads for ranks 1..world_-1
    for (int r = 1; r < world_; ++r) {
      workers_.emplace_back([this, r]() { worker_loop(r); });
    }
    corex::detail::cudaSetDevice(dev_ids[0]);
  }

  ~CorexQwen4TpRunner() override {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
      ++cmd_gen_;
    }
    cv_cmd_.notify_all();
    for (auto& th : workers_) {
      if (th.joinable()) th.join();
    }
  }

  VerifyResult run(const ForwardRequest& req, int keep, bool want_hidden,
                   const uint16_t* ple_emb_bf16) override {
    cur_req_ = &req;
    cur_keep_ = keep;
    cur_want_hidden_ = want_hidden;
    cur_ple_ = ple_emb_bf16;
    cur_op_ = Op::Run;
    cur_err_.clear();
    {
      std::lock_guard<std::mutex> lk(mu_);
      done_cnt_ = 0;
      ++cmd_gen_;
    }
    cv_cmd_.notify_all();

    corex::detail::cudaSetDevice(bus_.devs[0]);
    VerifyResult res;
    try {
      res = runners_[0]->run(req, keep, want_hidden, ple_emb_bf16);
    } catch (const std::exception& e) {
      std::lock_guard<std::mutex> lk(mu_);
      if (cur_err_.empty()) cur_err_ = e.what();
    }
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_done_.wait(lk, [&]() { return done_cnt_ == world_ - 1; });
    }
    if (!cur_err_.empty()) throw std::runtime_error(cur_err_);
    if (req.tokens.size() == 1 && bus_.decode_vocab) {
      auto& out = res.logits.front();
      out.reserve(bus_.decode_vocab * world_);
      for (int r = 1; r < world_; ++r) {
        const auto& part = worker_logits_[r];
        out.insert(out.end(), part.begin(), part.end());
      }
    }
    return res;
  }

  void reset_all() override { dispatch(Op::ResetAll, 0, 0); }
  // 视觉塔只在 rank 0 上持有权重/执行（其余 rank 不占视觉权重显存）。
  bool has_device_vision() const override { return runners_[0]->has_device_vision(); }
  std::vector<float> vision_forward(const std::vector<float>& pixel_values,
                                    const std::vector<int>& grid_thw) override {
    corex::detail::cudaSetDevice(bus_.devs[0]);
    return runners_[0]->vision_forward(pixel_values, grid_thw);
  }
  void reset_row(int row) override { dispatch(Op::ResetRow, row, 0); }
  void mark_kv_dirty() override { dispatch(Op::MarkDirty, 0, 0); }
  void sync_state_to_host(int row, int layer_idx, float* conv_dst, float* rec_dst) override {
    dispatch(Op::SyncState, row, layer_idx, nullptr, nullptr, conv_dst, rec_dst);
  }
  void upload_state_from_host(int row, int layer_idx, const float* conv_src,
                              const float* rec_src) override {
    dispatch(Op::UploadState, row, layer_idx, conv_src, rec_src, nullptr, nullptr);
  }
  void sync_ple_state_to_host(int row, float* dst) override {
    dispatch(Op::SyncPle, row, 0, nullptr, nullptr, dst, nullptr);
  }
  void upload_ple_state_from_host(int row, const float* src) override {
    dispatch(Op::UploadPle, row, 0, src, nullptr, nullptr, nullptr);
  }
  size_t kv_block_bytes() const override { return runners_[0]->kv_block_bytes(); }
  bool export_kv_block_to_host(int block_id, void* dst) override {
    dispatch(Op::ExportKv, block_id, 0, nullptr, nullptr, static_cast<float*>(dst), nullptr);
    return true;
  }
  bool import_kv_block_from_host(int block_id, const void* src) override {
    dispatch(Op::ImportKv, block_id, 0, static_cast<const float*>(src), nullptr, nullptr,
             nullptr);
    return true;
  }

 private:
  enum class Op { Run, ResetAll, ResetRow, MarkDirty, SyncState, UploadState, SyncPle, UploadPle,
                  ExportKv, ImportKv };

  // Executes the current op on rank r's runner. Called on the owner thread of
  // device r (rank 0 on the caller thread, ranks 1.. on their workers).
  void exec_op(int r) {
    CorexQwen4Runner& rn = *runners_[r];
    switch (cur_op_) {
      case Op::Run: {
        auto result = rn.run(*cur_req_, cur_keep_, cur_want_hidden_, cur_ple_);
        if (cur_req_->tokens.size() == 1 && bus_.decode_vocab)
          worker_logits_[r] = std::move(result.logits.front());
        break;
      }
      case Op::ResetAll: rn.reset_all(); break;
      case Op::ResetRow: rn.reset_row(cur_arg_); break;
      case Op::MarkDirty: rn.mark_kv_dirty(); break;
      case Op::SyncState: rn.sync_state_to_host(cur_arg_, cur_arg2_, cur_dst1_, cur_dst2_); break;
      case Op::UploadState: rn.upload_state_from_host(cur_arg_, cur_arg2_, cur_src1_, cur_src2_); break;
      case Op::SyncPle: rn.sync_ple_state_to_host(cur_arg_, cur_dst1_); break;
      case Op::UploadPle: rn.upload_ple_state_from_host(cur_arg_, cur_src1_); break;
      case Op::ExportKv: rn.export_kv_block_to_host(cur_arg_, cur_dst1_); break;
      case Op::ImportKv: rn.import_kv_block_from_host(cur_arg_, cur_src1_); break;
    }
  }

  void dispatch(Op op, int arg, int arg2, const float* src1 = nullptr,
                const float* src2 = nullptr, float* dst1 = nullptr,
                float* dst2 = nullptr) {
    cur_op_ = op;
    cur_arg_ = arg;
    cur_arg2_ = arg2;
    cur_src1_ = src1;
    cur_src2_ = src2;
    cur_dst1_ = dst1;
    cur_dst2_ = dst2;
    cur_err_.clear();
    {
      std::lock_guard<std::mutex> lk(mu_);
      done_cnt_ = 0;
      ++cmd_gen_;
    }
    cv_cmd_.notify_all();
    corex::detail::cudaSetDevice(bus_.devs[0]);
    try {
      exec_op(0);
    } catch (const std::exception& e) {
      std::lock_guard<std::mutex> lk(mu_);
      if (cur_err_.empty()) cur_err_ = e.what();
    }
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&]() { return done_cnt_ == world_ - 1; });
    if (!cur_err_.empty()) throw std::runtime_error(cur_err_);
  }

  void worker_loop(int r) {
    corex::detail::cudaSetDevice(bus_.devs[r]);
    uint64_t seen = 0;
    for (;;) {
      std::unique_lock<std::mutex> lk(mu_);
      cv_cmd_.wait(lk, [&]() { return cmd_gen_ != seen; });
      seen = cmd_gen_;
      if (stop_) return;
      lk.unlock();
      try {
        exec_op(r);
      } catch (const std::exception& e) {
        std::lock_guard<std::mutex> elk(mu_);
        if (cur_err_.empty()) cur_err_ = e.what();
      }
      {
        std::lock_guard<std::mutex> dlk(mu_);
        ++done_cnt_;
      }
      cv_done_.notify_one();
    }
  }

  int world_ = 1;
  TpAllReduceBus bus_;
  std::vector<float> worker_logits_[TpAllReduceBus::MAX_W];
  std::vector<std::unique_ptr<CorexBackend>> backends_;
  std::vector<std::unique_ptr<CorexQwen4Runner>> runners_;
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_cmd_, cv_done_;
  uint64_t cmd_gen_ = 0;
  int done_cnt_ = 0;
  bool stop_ = false;
  Op cur_op_ = Op::Run;
  int cur_arg_ = 0;
  int cur_arg2_ = 0;
  const float* cur_src1_ = nullptr;
  const float* cur_src2_ = nullptr;
  float* cur_dst1_ = nullptr;
  float* cur_dst2_ = nullptr;
  const ForwardRequest* cur_req_ = nullptr;
  int cur_keep_ = 1;
  bool cur_want_hidden_ = false;
  const uint16_t* cur_ple_ = nullptr;
  std::string cur_err_;
};

}  // namespace

std::unique_ptr<Backend> create_corex_backend(std::string* err) {
  try {
    return std::unique_ptr<Backend>(new CorexBackend());
  } catch (const std::exception& e) {
    if (err != nullptr) *err = std::string("CoreX backend open failed: ") + e.what();
    return nullptr;
  }
}

std::vector<float> corex_vision_forward(Backend& b, const Qwen4VisionSpec& spec,
                                        const std::vector<float>& pixel_values,
                                        const std::vector<int>& grid_thw) {
  auto* cx = dynamic_cast<CorexBackend*>(&b);
  if (cx == nullptr) throw std::runtime_error("corex_vision_forward: not a CoreX backend");
  CorexVisionEngine engine(*cx, spec);
  return engine.forward(pixel_values, grid_thw);
}

std::unique_ptr<Qwen35DeviceRunner> create_corex_qwen35_runner(
    Backend& b, const Qwen35DeviceSpec& spec, std::string* err) {
  auto* cx = dynamic_cast<CorexBackend*>(&b);
  if (cx == nullptr) return nullptr;
  try {
    return std::unique_ptr<Qwen35DeviceRunner>(new CorexQwen35Runner(*cx, spec));
  } catch (const std::exception& e) {
    if (err != nullptr) *err = std::string("CoreX Qwen35 runner init failed: ") + e.what();
    return nullptr;
  }
}

std::unique_ptr<Qwen4DeviceRunner> create_corex_qwen4_runner(
    Backend& b, const Qwen4DeviceSpec& spec, std::string* err) {
  auto* cx = dynamic_cast<CorexBackend*>(&b);
  if (cx == nullptr) return nullptr;
  try {
    if (spec.tp_world > 1) {
      return std::unique_ptr<Qwen4DeviceRunner>(new CorexQwen4TpRunner(spec));
    }
    return std::unique_ptr<Qwen4DeviceRunner>(new CorexQwen4Runner(*cx, spec));
  } catch (const std::exception& e) {
    if (err != nullptr) *err = std::string("CoreX Qwen4 runner init failed: ") + e.what();
    return nullptr;
  }
}

}  // namespace coffin

#else  // !COFFIN_HAVE_COREX

namespace coffin {

std::unique_ptr<Backend> create_corex_backend(std::string* err) {
  if (err != nullptr) {
    *err = "CoreX backend not compiled in (configure with -DCOFFIN_ENABLE_COREX=ON "
           "and the CoreX SDK)";
  }
  return nullptr;
}

std::unique_ptr<Qwen35DeviceRunner> create_corex_qwen35_runner(
    Backend& b, const Qwen35DeviceSpec& spec, std::string* err) {
  (void)b;
  (void)spec;
  if (err != nullptr) *err = "CoreX backend not compiled in";
  return nullptr;
}

std::unique_ptr<Qwen4DeviceRunner> create_corex_qwen4_runner(
    Backend& b, const Qwen4DeviceSpec& spec, std::string* err) {
  (void)b;
  (void)spec;
  if (err != nullptr) *err = "CoreX backend not compiled in";
  return nullptr;
}

std::vector<float> corex_vision_forward(Backend& b, const Qwen4VisionSpec& spec,
                                        const std::vector<float>& pixel_values,
                                        const std::vector<int>& grid_thw) {
  (void)b;
  (void)spec;
  (void)pixel_values;
  (void)grid_thw;
  throw std::runtime_error("CoreX backend not compiled in");
}

}  // namespace coffin

#endif  // COFFIN_HAVE_COREX
