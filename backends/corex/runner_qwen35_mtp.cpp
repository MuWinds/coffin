// @file runner_qwen35_mtp.cpp
// @brief Qwen3.5 device-side MTP (EAGLE-style draft head) on CoreX: prefill
//        append, speculative step, and the draft-chain builder.

#include "runner_qwen35.hpp"

#ifdef COFFIN_HAVE_COREX

namespace coffin {
namespace corex_detail {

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

}  // namespace corex_detail
}  // namespace coffin

#endif  // COFFIN_HAVE_COREX
