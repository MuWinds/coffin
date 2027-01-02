// @file runner_qwen4.cpp
// @brief Qwen4-35B-A3B resident runner: weight/rope upload, KV + PLE state
//        management (incl. persistent-prefix block export/import), and the
//        prefill/decode forward (`run`).

#include "runner_qwen4.hpp"

#ifdef COFFIN_HAVE_COREX

namespace coffin {
namespace corex_detail {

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

}  // namespace corex_detail
}  // namespace coffin

#endif  // COFFIN_HAVE_COREX
