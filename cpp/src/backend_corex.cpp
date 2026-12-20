// @file backend_corex.cpp
// @brief CoreX GPU backend.
//
// Module: coffin/engine. Selected through backend_registry.cpp by name "corex".
//
// Build split:
//   * When COFFIN_HAVE_COREX is defined (cmake/corex.cmake, COFFIN_ENABLE_COREX=ON)
//     the file compiles the real CorexBackend: 设备权重驻留缓存 + 复用激活缓冲，
//     kernel entries from backends/corex/kernels through the C ABI in
//     backends/corex/include/coffin/corex/corex_abi.h.
//   * When the CoreX SDK was not compiled in, this TU contains no CoreX/private
//     headers at all: create_corex_backend() returns nullptr and reports that the
//     backend was not compiled in. The default CPU-only g++ build is unaffected.
//
// Reference semantics are aligned against src/backend_cpu.cpp (same guard
// conditions, gate order, rounding). The C++ engine holds fp32 activations;
// device kernels are instantiated on fp32.

#include "coffin/backend_accel.hpp"
#include "coffin/ops.hpp"
#include "coffin/dtype.hpp"
#include "coffin/weight_cache.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef COFFIN_HAVE_COREX

#include "coffin/corex/corex_abi.h"
#include "coffin/corex/corex_runtime.h"

namespace coffin {
namespace {

using namespace corex;

constexpr int CX_ERR_LEN = 512;

//: Per-operation host context: owns the error buffer and exposes RAII device
//: buffer helpers. Device buffers are released automatically on scope exit.
class CxOpContext {
 public:
  explicit CxOpContext(corex::CxDevice& dev) : dev_(dev) {}

  CxOpContext(const CxOpContext&) = delete;
  CxOpContext& operator=(const CxOpContext&) = delete;

  corex::CxDeviceBuffer upload(const void* host, size_t bytes) {
    corex::CxDeviceBuffer buf(bytes);
    if (bytes > 0) buf.copy_host_to_device(host, bytes);
    return buf;
  }

  corex::CxDeviceBuffer alloc(size_t bytes) { return corex::CxDeviceBuffer(bytes); }

  void finish() { dev_.synchronize(); }

  void check(int rc, const char* op) {
    if (rc != 0) {
      const std::string msg = errbuf_[0] ? errbuf_ : std::string("unknown failure");
      throw corex::CxError(std::string("CoreX ") + op + ": " + msg);
    }
  }

  char* errbuf() { return errbuf_; }
  int errlen() const { return CX_ERR_LEN; }
  void* stream() { return dev_.stream(); }

 private:
  corex::CxDevice& dev_;
  char errbuf_[CX_ERR_LEN] = {0};
};

//: CoreX backend. One device handle and one non-default stream per instance.
//: 权重按 host 标识驻留设备缓存，激活缓冲按需扩容复用，避免每算子重复上传权重、
//: 重复 malloc/free 激活。
class CorexBackend : public Backend {
 public:
  CorexBackend() = default;

  const char* name() const override { return "corex"; }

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
  // 设备权重驻留缓存：同一 LinearWeight 只上传一次；后端析构时一并释放。
  WeightDeviceCache<corex::CxDeviceBuffer> weight_cache_;
  WeightDeviceCache<corex::CxDeviceBuffer> scale_cache_;
  // 复用激活缓冲（按需扩容），避免每算子 malloc/free。
  corex::CxDeviceBuffer xbuf_;
  size_t xbuf_bytes_ = 0;
  corex::CxDeviceBuffer ybuf_;
  size_t ybuf_bytes_ = 0;
  // mRoPE sections 小缓冲复用。
  corex::CxDeviceBuffer sections_buf_;
  size_t sections_bytes_ = 0;

  // 缓冲按需扩容：已够大则直接复用，否则重新分配并更新容量。
  corex::CxDeviceBuffer& ensure(corex::CxDeviceBuffer& buf, size_t bytes, size_t& cap);
};

corex::CxDeviceBuffer& CorexBackend::ensure(corex::CxDeviceBuffer& buf, size_t bytes,
                                            size_t& cap) {
  if (cap >= bytes) return buf;
  buf = corex::CxDeviceBuffer(bytes);
  cap = bytes;
  return buf;
}

// ---- projection -----------------------------------------------------------

void CorexBackend::linear(const LinearWeight& w, const float* x, int64_t m, float* out) {
  if (w.n <= 0 || w.k <= 0) return;
  CxOpContext op(device_);

  // 权重驻留：按 host 指针 + 形状 + 格式缓存设备缓冲，同一投影只上传一次。
  WeightCacheKey key;
  const corex::CxDeviceBuffer* wb;
  const corex::CxDeviceBuffer* sb = nullptr;
  if (w.quantized) {
    key = WeightCacheKey{w.q.wq.i8(), w.n, w.k, true};
    wb = weight_cache_.find(key);
    if (wb == nullptr) {
      corex::CxDeviceBuffer tmp(static_cast<size_t>(w.n) * w.k);
      tmp.copy_host_to_device(w.q.wq.i8(), static_cast<size_t>(w.n) * w.k);
      wb = &weight_cache_.get_or_insert(key, std::move(tmp));
    }
    const WeightCacheKey skey{w.q.scale.data(), w.n, 0, true};
    sb = scale_cache_.find(skey);
    if (sb == nullptr) {
      corex::CxDeviceBuffer tmp(static_cast<size_t>(w.n) * sizeof(float));
      tmp.copy_host_to_device(w.q.scale.data(), static_cast<size_t>(w.n) * sizeof(float));
      sb = &scale_cache_.get_or_insert(skey, std::move(tmp));
    }
  } else {
    key = WeightCacheKey{w.dense.f32(), w.n, w.k, false};
    wb = weight_cache_.find(key);
    if (wb == nullptr) {
      corex::CxDeviceBuffer tmp(static_cast<size_t>(w.n) * w.k * sizeof(float));
      tmp.copy_host_to_device(w.dense.f32(), static_cast<size_t>(w.n) * w.k * sizeof(float));
      wb = &weight_cache_.get_or_insert(key, std::move(tmp));
    }
  }

  // 整批激活一次上传，复用 x/y 缓冲。
  auto& xb = ensure(xbuf_, static_cast<size_t>(m) * w.k * sizeof(float), xbuf_bytes_);
  xb.copy_host_to_device(x, static_cast<size_t>(m) * w.k * sizeof(float));
  auto& yb = ensure(ybuf_, static_cast<size_t>(m) * w.n * sizeof(float), ybuf_bytes_);

  int rc;
  if (!w.quantized) {
    rc = coffin_gemm_seq_dense(wb->ptr(), xb.ptr(), CX_KF32, m, w.n, w.k, yb.ptr(), 128,
                               op.stream(), op.errbuf(), op.errlen());
  } else {
    rc = coffin_gemm_seq_i8(wb->ptr(), xb.ptr(), CX_KF32, sb->ptr(), m, w.n, w.k, yb.ptr(),
                             128, 4, op.stream(), op.errbuf(), op.errlen());
  }
  op.check(rc, "linear");
  yb.copy_device_to_host(out, static_cast<size_t>(m) * w.n * sizeof(float));
  op.finish();
}

void CorexBackend::linear_seq(const LinearWeight& w, const float* x, int64_t m, float* out) {
  // 整批 GEMM 已在 linear 内实现，这里显式对齐批量接口语义。
  linear(w, x, m, out);
}

// ---- norms ----------------------------------------------------------------

void CorexBackend::rms_norm(const float* x, const float* gain, int64_t rows, int64_t cols,
                             float eps, float* out) {
  if (rows <= 0 || cols <= 0) return;
  CxOpContext op(device_);
  auto xb = op.upload(x, (size_t)rows * cols * sizeof(float));
  auto gb = op.upload(gain, (size_t)cols * sizeof(float));
  auto yb = op.alloc((size_t)rows * cols * sizeof(float));
  int rc = coffin_rms_norm(xb.ptr(), gb.ptr(), yb.ptr(), (int)rows, (int)cols, cols,
                           eps, CX_KF32, op.stream(), op.errbuf(), op.errlen());
  op.check(rc, "rms_norm");
  yb.copy_device_to_host(out, (size_t)rows * cols * sizeof(float));
  op.finish();
}

void CorexBackend::add_rms_norm(float* x, const float* add, const float* gain,
                                int64_t rows, int64_t cols, float eps, float* out) {
  if (rows <= 0 || cols <= 0) return;
  CxOpContext op(device_);
  auto xb = op.upload(x, (size_t)rows * cols * sizeof(float));
  auto ab = op.upload(add, (size_t)rows * cols * sizeof(float));
  auto gb = op.upload(gain, (size_t)cols * sizeof(float));
  auto yb = op.alloc((size_t)rows * cols * sizeof(float));
  int rc = coffin_add_rms_norm(ab.ptr(), xb.ptr(), gb.ptr(), yb.ptr(), (int)rows,
                               (int)cols, cols, eps, CX_KF32, op.stream(), op.errbuf(),
                               op.errlen());
  op.check(rc, "add_rms_norm");
  yb.copy_device_to_host(out, (size_t)rows * cols * sizeof(float));
  // x is updated in place by the residual add.
  xb.copy_device_to_host(x, (size_t)rows * cols * sizeof(float));
  op.finish();
}

void CorexBackend::rms_norm_gated(const float* x, const float* gain, const float* gate,
                                  int64_t rows, int64_t dv, float eps, float* out) {
  if (rows <= 0 || dv <= 0) return;
  CxOpContext op(device_);
  auto xb = op.upload(x, (size_t)rows * dv * sizeof(float));
  auto gb = op.upload(gain, (size_t)dv * sizeof(float));
  auto gateb = op.upload(gate, (size_t)rows * dv * sizeof(float));
  auto yb = op.alloc((size_t)rows * dv * sizeof(float));
  int rc = coffin_rms_norm_gated(xb.ptr(), gb.ptr(), gateb.ptr(), yb.ptr(), (int)rows,
                                 (int)dv, eps, CX_KF32, op.stream(), op.errbuf(),
                                 op.errlen());
  op.check(rc, "rms_norm_gated");
  yb.copy_device_to_host(out, (size_t)rows * dv * sizeof(float));
  op.finish();
}

void CorexBackend::silu_mul(const float* gate, const float* up, int64_t n, float* out) {
  if (n <= 0) return;
  CxOpContext op(device_);
  auto gateb = op.upload(gate, (size_t)n * sizeof(float));
  auto upb = op.upload(up, (size_t)n * sizeof(float));
  auto yb = op.alloc((size_t)n * sizeof(float));
  int rc = coffin_silu_mul(gateb.ptr(), upb.ptr(), yb.ptr(), 1, n, n, n, n, CX_KF32,
                           op.stream(), op.errbuf(), op.errlen());
  op.check(rc, "silu_mul");
  yb.copy_device_to_host(out, (size_t)n * sizeof(float));
  op.finish();
}

// ---- RoPE -----------------------------------------------------------------

void CorexBackend::rope_apply(const float* q, const float* k, const float* cos,
                             const float* sin, int64_t rows, int64_t nh, int64_t nkv,
                             int64_t hd, int64_t rotary_dim, float* q_out, float* k_out) {
  if (rows <= 0 || nh <= 0 || nkv <= 0 || hd <= 0 || rotary_dim <= 0) return;
  CxOpContext op(device_);
  auto qb = op.upload(q, (size_t)rows * nh * hd * sizeof(float));
  auto kb = op.upload(k, (size_t)rows * nkv * hd * sizeof(float));
  auto cosb = op.upload(cos, (size_t)rows * rotary_dim * sizeof(float));
  auto sinb = op.upload(sin, (size_t)rows * rotary_dim * sizeof(float));
  auto qoutb = op.alloc((size_t)rows * nh * hd * sizeof(float));
  auto koutb = op.alloc((size_t)rows * nkv * hd * sizeof(float));
  int rc = coffin_rope_apply(qb.ptr(), kb.ptr(), cosb.ptr(), sinb.ptr(), qoutb.ptr(),
                             koutb.ptr(), rows, nh, nkv, hd, rotary_dim, op.stream(),
                             op.errbuf(), op.errlen());
  op.check(rc, "rope_apply");
  qoutb.copy_device_to_host(q_out, (size_t)rows * nh * hd * sizeof(float));
  koutb.copy_device_to_host(k_out, (size_t)rows * nkv * hd * sizeof(float));
  op.finish();
}

// 三轴 mRoPE 设备内核：sections 上传到复用小缓冲，配对与轴分段与 CPU 参考一致。
void CorexBackend::mrope_apply(const float* q, const float* k, const float* cos,
                               const float* sin, int64_t rows, int64_t nh, int64_t nkv,
                               int64_t hd, int64_t rotary_dim,
                               const std::vector<int64_t>& sections, float* q_out,
                               float* k_out) {
  if (rows <= 0 || nh <= 0 || nkv <= 0 || hd <= 0 || rotary_dim <= 0) return;
  if (sections.size() != 3) throw std::invalid_argument("mrope_apply: sections must be 3");
  CxOpContext op(device_);

  auto& sb = ensure(sections_buf_, sections.size() * sizeof(int64_t), sections_bytes_);
  sb.copy_host_to_device(sections.data(), sections.size() * sizeof(int64_t));

  auto qb = op.upload(q, (size_t)rows * nh * hd * sizeof(float));
  auto kb = op.upload(k, (size_t)rows * nkv * hd * sizeof(float));
  auto cosb = op.upload(cos, (size_t)rows * 3 * rotary_dim * sizeof(float));
  auto sinb = op.upload(sin, (size_t)rows * 3 * rotary_dim * sizeof(float));
  auto qoutb = op.alloc((size_t)rows * nh * hd * sizeof(float));
  auto koutb = op.alloc((size_t)rows * nkv * hd * sizeof(float));
  int rc = coffin_mrope_apply(qb.ptr(), kb.ptr(), cosb.ptr(), sinb.ptr(), sb.ptr(),
                              qoutb.ptr(), koutb.ptr(), rows, nh, nkv, hd, rotary_dim,
                              op.stream(), op.errbuf(), op.errlen());
  op.check(rc, "mrope_apply");
  qoutb.copy_device_to_host(q_out, (size_t)rows * nh * hd * sizeof(float));
  koutb.copy_device_to_host(k_out, (size_t)rows * nkv * hd * sizeof(float));
  op.finish();
}

// ---- KV cache quantisation ------------------------------------------------

void CorexBackend::kv_quant(const float* x, int64_t rows, int64_t cols, int8_t* out_q,
                            float* out_s) {
  if (rows <= 0 || cols <= 0) return;
  CxOpContext op(device_);
  auto xb = op.upload(x, (size_t)rows * cols * sizeof(float));
  auto qb = op.alloc((size_t)rows * cols * sizeof(int8_t));
  auto sb = op.alloc((size_t)rows * sizeof(float));
  int rc = coffin_kv_quant(xb.ptr(), qb.ptr(), sb.ptr(), rows, cols, cols, CX_KF32,
                           op.stream(), op.errbuf(), op.errlen());
  op.check(rc, "kv_quant");
  qb.copy_device_to_host(out_q, (size_t)rows * cols * sizeof(int8_t));
  sb.copy_device_to_host(out_s, (size_t)rows * sizeof(float));
  op.finish();
}

// ---- paged attention ------------------------------------------------------

void CorexBackend::attn_paged(const float* q, const float* gate, const int8_t* kpool,
                              const int8_t* vpool, const float* kscale,
                              const float* vscale, const int64_t* slots, int64_t n,
                              int64_t nh, int64_t nkv, int64_t hd, float scale,
                              float* out) {
  if (nh <= 0 || nkv <= 0 || hd <= 0) return;
  if (n <= 0) {
    std::memset(out, 0, (size_t)nh * hd * sizeof(float));
    return;
  }
  const int64_t rep = nh / nkv;
  CxOpContext op(device_);
  // The interface does not carry the pool row count; slots hold physical pool
  // indices, so the reachable extent is max(slots) + 1 rows. Upload that many.
  int64_t max_slot = 0;
  for (int64_t j = 0; j < n; ++j) max_slot = std::max(max_slot, slots[j]);
  const int64_t nslots = max_slot + 1;
  auto qb = op.upload(q, (size_t)nh * hd * sizeof(float));
  auto gateb = op.upload(gate, (size_t)nh * hd * sizeof(float));
  auto kpb = op.upload(kpool, (size_t)nslots * nkv * hd * sizeof(int8_t));
  auto vpb = op.upload(vpool, (size_t)nslots * nkv * hd * sizeof(int8_t));
  auto ksb = op.upload(kscale, (size_t)nslots * nkv * sizeof(float));
  auto vsb = op.upload(vscale, (size_t)nslots * nkv * sizeof(float));
  auto slotsb = op.upload(slots, (size_t)n * sizeof(int64_t));
  auto ob = op.alloc((size_t)nh * hd * sizeof(float));
  int rc = coffin_attn_slice(qb.ptr(), gateb.ptr(), kpb.ptr(), vpb.ptr(), ksb.ptr(),
                             vsb.ptr(), ob.ptr(), slotsb.ptr(), (int)n, (int)nh,
                             (int)nkv, (int)hd, (int)rep, scale, op.stream(),
                             op.errbuf(), op.errlen());
  op.check(rc, "attn_paged");
  ob.copy_device_to_host(out, (size_t)nh * hd * sizeof(float));
  op.finish();
}

// 多 token 因果 prefill：整批 query 一次内核，query t 只 attend 历史 0..t。
void CorexBackend::attn_prefill(const float* q, const float* gate, const int8_t* kpool,
                                const int8_t* vpool, const float* kscale,
                                const float* vscale, const int64_t* slots,
                                int64_t q_rows, int64_t nh, int64_t nkv, int64_t hd,
                                float scale, float* out) {
  if (q_rows <= 0 || nh <= 0 || nkv <= 0 || hd <= 0) return;
  const int64_t rep = nh / nkv;
  CxOpContext op(device_);
  int64_t max_slot = 0;
  for (int64_t j = 0; j < q_rows; ++j) max_slot = std::max(max_slot, slots[j]);
  const int64_t nslots = max_slot + 1;
  auto qb = op.upload(q, (size_t)q_rows * nh * hd * sizeof(float));
  auto gateb = op.upload(gate, (size_t)q_rows * nh * hd * sizeof(float));
  auto kpb = op.upload(kpool, (size_t)nslots * nkv * hd * sizeof(int8_t));
  auto vpb = op.upload(vpool, (size_t)nslots * nkv * hd * sizeof(int8_t));
  auto ksb = op.upload(kscale, (size_t)nslots * nkv * sizeof(float));
  auto vsb = op.upload(vscale, (size_t)nslots * nkv * sizeof(float));
  auto slotsb = op.upload(slots, (size_t)q_rows * sizeof(int64_t));
  auto ob = op.alloc((size_t)q_rows * nh * hd * sizeof(float));
  int rc = coffin_attn_prefill(qb.ptr(), gateb.ptr(), kpb.ptr(), vpb.ptr(), ksb.ptr(),
                               vsb.ptr(), ob.ptr(), slotsb.ptr(), (int)q_rows, (int)nh,
                               (int)nkv, (int)hd, (int)rep, scale, op.stream(),
                               op.errbuf(), op.errlen());
  op.check(rc, "attn_prefill");
  ob.copy_device_to_host(out, (size_t)q_rows * nh * hd * sizeof(float));
  op.finish();
}

// ---- depthwise causal conv1d + SiLU --------------------------------------

void CorexBackend::conv1d_silu(const float* conv_w, const float* x, float* conv_state,
                                int64_t C, int64_t K, float* out) {
  if (C <= 0) return;
  (void)K;  // kernel is the 4-tap depthwise conv; see README.
  CxOpContext op(device_);
  auto wb = op.upload(conv_w, (size_t)C * 4 * sizeof(float));
  auto xb = op.upload(x, (size_t)C * sizeof(float));
  auto sb = op.upload(conv_state, (size_t)C * 3 * sizeof(float));
  auto ob = op.alloc((size_t)C * sizeof(float));
  int rc = coffin_conv1d_silu(wb.ptr(), xb.ptr(), sb.ptr(), ob.ptr(), (int)C,
                              op.stream(), op.errbuf(), op.errlen());
  op.check(rc, "conv1d_silu");
  ob.copy_device_to_host(out, (size_t)C * sizeof(float));
  sb.copy_device_to_host(conv_state, (size_t)C * 3 * sizeof(float));
  op.finish();
}

void CorexBackend::conv1d_silu_seq(const float* conv_w, const float* x, int64_t T,
                                   int64_t C, int64_t K, float* conv_state, float* out) {
  if (T <= 0 || C <= 0) return;
  (void)K;
  CxOpContext op(device_);
  auto wb = op.upload(conv_w, (size_t)C * 4 * sizeof(float));
  auto xb = op.upload(x, (size_t)T * C * sizeof(float));
  auto sb = op.upload(conv_state, (size_t)C * 3 * sizeof(float));
  auto ob = op.alloc((size_t)T * C * sizeof(float));
  int rc = coffin_conv1d_silu_seq(wb.ptr(), xb.ptr(), sb.ptr(), ob.ptr(), (int)T,
                                  (int)C, C, op.stream(), op.errbuf(), op.errlen());
  op.check(rc, "conv1d_silu_seq");
  ob.copy_device_to_host(out, (size_t)T * C * sizeof(float));
  sb.copy_device_to_host(conv_state, (size_t)C * 3 * sizeof(float));
  op.finish();
}

// ---- gated delta rule -----------------------------------------------------

void CorexBackend::delta_prologue(const float* q, const float* k, const float* v,
                                  const float* b, const float* a,
                                  const float* neg_expA, const float* dt_bias,
                                  float* q_out, float* k_out, float* v_out, float* beta,
                                  float* g, int64_t num_v, int64_t dk, int64_t dv,
                                  int64_t rep, float qscale) {
  if (num_v <= 0 || dk <= 0 || dv <= 0 || rep <= 0) return;
  const int64_t num_k = num_v / rep;
  CxOpContext op(device_);
  auto qb = op.upload(q, (size_t)num_k * dk * sizeof(float));
  auto kb = op.upload(k, (size_t)num_k * dk * sizeof(float));
  auto vb = op.upload(v, (size_t)num_v * dv * sizeof(float));
  auto bb = op.upload(b, (size_t)num_v * sizeof(float));
  auto ab = op.upload(a, (size_t)num_v * sizeof(float));
  auto negb = op.upload(neg_expA, (size_t)num_v * sizeof(float));
  auto dtb = op.upload(dt_bias, (size_t)num_v * sizeof(float));
  auto qoutb = op.alloc((size_t)num_v * dk * sizeof(float));
  auto koutb = op.alloc((size_t)num_v * dk * sizeof(float));
  auto voutb = op.alloc((size_t)num_v * dv * sizeof(float));
  auto betab = op.alloc((size_t)num_v * sizeof(float));
  auto gb = op.alloc((size_t)num_v * sizeof(float));
  int rc = coffin_delta_prologue(qb.ptr(), kb.ptr(), vb.ptr(), bb.ptr(), ab.ptr(),
                                 negb.ptr(), dtb.ptr(), qoutb.ptr(), koutb.ptr(),
                                 voutb.ptr(), betab.ptr(), gb.ptr(), (double)qscale,
                                 (int)rep, (int)num_v, (int)dk, (int)dv, op.stream(),
                                 op.errbuf(), op.errlen());
  op.check(rc, "delta_prologue");
  qoutb.copy_device_to_host(q_out, (size_t)num_v * dk * sizeof(float));
  koutb.copy_device_to_host(k_out, (size_t)num_v * dk * sizeof(float));
  voutb.copy_device_to_host(v_out, (size_t)num_v * dv * sizeof(float));
  betab.copy_device_to_host(beta, (size_t)num_v * sizeof(float));
  gb.copy_device_to_host(g, (size_t)num_v * sizeof(float));
  op.finish();
}

void CorexBackend::delta_step(const float* q, const float* k, const float* v,
                             const float* beta, const float* g, float* state,
                             int64_t num_v, int64_t dk, int64_t dv, float* out) {
  if (num_v <= 0 || dk <= 0 || dv <= 0) return;
  CxOpContext op(device_);
  auto qb = op.upload(q, (size_t)num_v * dk * sizeof(float));
  auto kb = op.upload(k, (size_t)num_v * dk * sizeof(float));
  auto vb = op.upload(v, (size_t)num_v * dv * sizeof(float));
  auto betab = op.upload(beta, (size_t)num_v * sizeof(float));
  auto gb = op.upload(g, (size_t)num_v * sizeof(float));
  auto stateb = op.upload(state, (size_t)num_v * dk * dv * sizeof(float));
  auto outb = op.alloc((size_t)num_v * dv * sizeof(float));
  int rc = coffin_delta(qb.ptr(), kb.ptr(), vb.ptr(), betab.ptr(), gb.ptr(), stateb.ptr(),
                        outb.ptr(), nullptr, 0, 0, 1, (int)num_v, (int)dk, (int)dv,
                        op.stream(), op.errbuf(), op.errlen());
  op.check(rc, "delta_step");
  stateb.copy_device_to_host(state, (size_t)num_v * dk * dv * sizeof(float));
  outb.copy_device_to_host(out, (size_t)num_v * dv * sizeof(float));
  op.finish();
}

void CorexBackend::delta_step_record(const float* q, const float* k, const float* v,
                                    const float* beta, const float* g, float* state,
                                    int64_t num_v, int64_t dk, int64_t dv, float* out,
                                    float* record, int64_t slot) {
  if (num_v <= 0 || dk <= 0 || dv <= 0) return;
  const int64_t rec_stride = dk + dv + 1;
  CxOpContext op(device_);
  auto qb = op.upload(q, (size_t)num_v * dk * sizeof(float));
  auto kb = op.upload(k, (size_t)num_v * dk * sizeof(float));
  auto vb = op.upload(v, (size_t)num_v * dv * sizeof(float));
  auto betab = op.upload(beta, (size_t)num_v * sizeof(float));
  auto gb = op.upload(g, (size_t)num_v * sizeof(float));
  auto stateb = op.upload(state, (size_t)num_v * dk * dv * sizeof(float));
  auto outb = op.alloc((size_t)num_v * dv * sizeof(float));
  // 接口不带总槽位数；只传输当前 slot 这一行，设备缓冲为单行 scratch，内核按
  // row=0、slot=0 写入，避免把整段 record 前缀反复上传下载。
  const size_t row_bytes = static_cast<size_t>(num_v) * rec_stride * sizeof(float);
  auto recordb = op.alloc(row_bytes);
  std::vector<float> row(recordb.bytes() / sizeof(float));
  std::memcpy(row.data(), record + static_cast<size_t>(slot) * num_v * rec_stride,
              row_bytes);
  recordb.copy_host_to_device(row.data(), row_bytes);
  int rc = coffin_delta(qb.ptr(), kb.ptr(), vb.ptr(), betab.ptr(), gb.ptr(), stateb.ptr(),
                        outb.ptr(), recordb.ptr(), 0, 1, 1, (int)num_v, (int)dk, (int)dv,
                        op.stream(), op.errbuf(), op.errlen());
  op.check(rc, "delta_step_record");
  stateb.copy_device_to_host(state, (size_t)num_v * dk * dv * sizeof(float));
  outb.copy_device_to_host(out, (size_t)num_v * dv * sizeof(float));
  recordb.copy_device_to_host(row.data(), row_bytes);
  std::memcpy(record + static_cast<size_t>(slot) * num_v * rec_stride, row.data(),
              row_bytes);
  op.finish();
}

void CorexBackend::delta_commit(const float* base, const float* record, int64_t steps,
                               int64_t num_v, int64_t dk, int64_t dv, float* state) {
  if (steps <= 0 || num_v <= 0 || dk <= 0 || dv <= 0) return;
  const int64_t rec_stride = dk + dv + 1;
  CxOpContext op(device_);
  auto baseb = op.upload(base, (size_t)num_v * dk * dv * sizeof(float));
  auto recordb = op.upload(record, (size_t)steps * num_v * rec_stride * sizeof(float));
  auto stateb = op.alloc((size_t)num_v * dk * dv * sizeof(float));
  int rc = coffin_delta_commit(baseb.ptr(), recordb.ptr(), stateb.ptr(), (int)num_v,
                               (int)dk, (int)dv, (int)steps, op.stream(), op.errbuf(),
                               op.errlen());
  op.check(rc, "delta_commit");
  stateb.copy_device_to_host(state, (size_t)num_v * dk * dv * sizeof(float));
  op.finish();
}

}  // namespace

std::unique_ptr<Backend> create_corex_backend(std::string* err) {
  try {
    return std::unique_ptr<Backend>(new CorexBackend());
  } catch (const std::exception& e) {
    if (err != nullptr) *err = std::string("CoreX backend open failed: ") + e.what();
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

}  // namespace coffin

#endif  // COFFIN_HAVE_COREX
