// @file runner_qwen35.cpp
// @brief Qwen3.5 resident runner: weight upload, GDN/KV state management,
//        MoE block, and the prefill/decode forward (`run`).

#include "runner_qwen35.hpp"

#ifdef COFFIN_HAVE_COREX

namespace coffin {
namespace corex_detail {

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

}  // namespace corex_detail
}  // namespace coffin

#endif  // COFFIN_HAVE_COREX
