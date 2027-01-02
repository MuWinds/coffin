// @file runner_qwen4.hpp
// @brief `CorexQwen4Runner`: VRAM-resident Qwen4-35B-A3B (MoE) runner, single
//        GPU or one shard of a TP group.

#pragma once

#include "corex_tp_comm.hpp"
#include "runner_qwen4_vision.hpp"

#ifdef COFFIN_HAVE_COREX

namespace coffin {
namespace corex_detail {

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

}  // namespace corex_detail
}  // namespace coffin

#endif  // COFFIN_HAVE_COREX
