// Coffin.cpp -- Qwen4-Exp family (ports models/qwen4exp/{config,model,blocks,gated_residual,
// gdn,moe,qsa,norm,rope,proj}.py). Independent C++17 implementation, fp32 activations,
// zero third-party dependencies.
//
// P0 (text decoding mainline): config -> weights -> embedding -> gated-residual block
// stack (GatedResidual read/write + GDN linear attention / MoE) -> terminal collapse
// mixer -> lm_head -> greedy decoding.
// P1: QSA indexer sparse selection, n-gram / MTP, vision, KV-prefix reuse. Placeholders
// are marked with clear runtime errors in the source.

#pragma once

#include "coffin/json.hpp"
#include "coffin/model.hpp"
#include "coffin/weights.hpp"

#include <memory>
#include <string>
#include <vector>

namespace coffin {

// Parsed text_config of a Qwen4-Exp checkpoint (top-level config.json may wrap it in
// "text_config").
struct Qwen4ExpConfig {
  // Basic geometry.
  int vocab_size = 0;
  int hidden_size = 0;
  int num_hidden_layers = 0;
  int num_attention_heads = 0;
  int num_key_value_heads = 0;
  int head_dim = 0;  // default hidden_size / num_attention_heads
  std::string hidden_act = "silu";
  int max_position_embeddings = 32768;
  float rms_norm_eps = 1e-6f;
  bool tie_word_embeddings = false;
  bool attention_bias = false;

  // Linear attention (Gated Delta Net).
  int linear_num_key_heads = 0;
  int linear_num_value_heads = 0;
  int linear_key_head_dim = 0;
  int linear_value_head_dim = 0;
  int linear_conv_kernel_dim = 4;

  // MoE.
  int moe_intermediate_size = 0;
  int shared_expert_intermediate_size = 0;
  int num_experts_per_tok = 0;
  int num_experts = 0;
  bool norm_topk_prob = true;

  // Hyper-connections (gated residual).
  int hc_count = 4;
  int hc_lowrank = 0;

  // Output gate activation for the GDN gated norm; None -> hidden_act.
  std::string output_gate_type;

  // RoPE.
  double rope_theta = 10000.0;
  double partial_rotary_factor = 1.0;
  int rotary_dim = 0;

  // Per-layer mixer types: "linear_attention" | "indexed_attention".
  std::vector<std::string> layer_types;
  int full_attention_interval = 4;

  // MTP draft head: 0 表示 checkpoint 没有 mtp.* 权重；1 表示带一层草稿器。
  int mtp_num_hidden_layers = 0;

  // ---- Derived geometry (computed in from_json) ----
  int hc_hidden_size = 0;  // hc_count * hidden_size
  int q_dim = 0;
  int kv_dim = 0;
  int key_dim = 0;        // linear_num_key_heads * linear_key_head_dim
  int value_dim = 0;      // linear_num_value_heads * linear_value_head_dim
  int conv_dim = 0;       // 2 * key_dim + value_dim
  int head_rep = 0;       // linear_num_value_heads / linear_num_key_heads

  static Qwen4ExpConfig from_json(const Json& text_config);
};

// Qwen4-Exp text model. Drives Model::forward (prefill chunk or one decode token);
// the engine / test layer supplies the slot table and greedy decoding.
class Qwen4Exp : public Model {
 public:
  // Load from a checkpoint directory (raw or pre-quantised).
  Qwen4Exp(const std::string& model_dir, int max_seq, bool quant = true, int rows = 1,
           int tp_world = 1);
  // Build from an in-memory weight store (tests / custom loaders).
  Qwen4Exp(const Qwen4ExpConfig& cfg, WeightStore weights, const std::string& model_dir,
           int max_seq, int rows = 1);

  ~Qwen4Exp() override;

  std::string architecture() const override { return "qwen4exp"; }
  int vocab_size() const override;
  int max_seq() const override;
  int num_layers() const override;
  std::string model_dir() const override;

  void enable_paging(int num_blocks, int block_size, int rows) override;
  PagedKVCache* paged_kv() override;
  void reset() override;
  void reset_row(int row) override;

  // Single-sequence paged forward (prefill chunk or one decode token). Returns the
  // last token's logits [vocab_size].
  std::vector<float> forward(const ForwardRequest& req) override;

  // MTP 草稿头：``h_prev`` 是主模型未塌缩的 4 路残差流 hidden（hc*H），
  // ``tok`` 是链上当前 token，``pos`` 是绝对位置；返回 (sample[H], multi[hc*H])。
  bool has_mtp() const override;
  bool supports_speculative() const override;
  VerifyResult verify_forward(const ForwardRequest& req, int keep,
                              bool want_hidden) override;
  std::pair<std::vector<float>, std::vector<float>> mtp_step(
      const std::vector<float>& h_prev, int tok, int pos) override;
  // Qwen4-Exp 草稿步：链首步把投影后的嵌入以单位权重并入 4 路残差流，
  // 后续步不再并入（对应 Python MTP.run 的 add_embedding）。
  std::pair<std::vector<float>, std::vector<float>> mtp_step_with_embed(
      const std::vector<float>& h_prev, int tok, int pos,
      bool add_embedding) override;

  LinearStateSnapshot snapshot_linear_state(int row) override;
  void restore_linear_state(int row, const LinearStateSnapshot& snapshot) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  static void build(Impl& im, const Qwen4ExpConfig& cfg, WeightStore weights,
                    const std::string& model_dir, int max_seq, int rows);
  // 普通前向与投机校验前向共用的层间算术；保留最后 keep 个位置的 logits，
  // want_hidden 为真时同时收未塌缩的 4 路残差流 hidden。
  VerifyResult run_forward(const ForwardRequest& req, int keep, bool want_hidden);
};

}  // namespace coffin
