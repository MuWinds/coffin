// @file corex_backend.hpp
// @brief `CorexBackend : Backend` declaration: the generic 16-op CoreX
//        implementation plus the internal API the model runners drive
//        (cached weights, device linear, profiling counters).

#pragma once

#include "corex_cublas.hpp"

#ifdef COFFIN_HAVE_COREX

namespace coffin {
namespace corex_detail {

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

}  // namespace corex_detail
}  // namespace coffin

#endif  // COFFIN_HAVE_COREX
