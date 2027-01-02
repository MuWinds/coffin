// @file runner_qwen35.hpp
// @brief `CorexQwen35Runner`: full-VRAM-resident single-stream Qwen3.5 runner.

#pragma once

#include "corex_backend.hpp"

#ifdef COFFIN_HAVE_COREX

namespace coffin {
namespace corex_detail {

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

}  // namespace corex_detail
}  // namespace coffin

#endif  // COFFIN_HAVE_COREX
