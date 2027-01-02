// @file corex_backend.cpp
// @brief Weight residency (cache + i8->i4 packing) and the 16 generic Backend
//        ops of `CorexBackend`.

#include "corex_backend.hpp"

#ifdef COFFIN_HAVE_COREX

namespace coffin {
namespace corex_detail {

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

}  // namespace corex_detail
}  // namespace coffin

#endif  // COFFIN_HAVE_COREX
