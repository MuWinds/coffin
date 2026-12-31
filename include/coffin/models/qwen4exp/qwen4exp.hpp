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
#include "coffin/models/qwen4exp/qwen4exp_vision.hpp"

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
  std::vector<int64_t> mrope_section;
  bool mrope_interleaved = false;
  std::string rope_type = "default";

  // Per-layer mixer types: "linear_attention" | "indexed_attention".
  std::vector<std::string> layer_types;
  int full_attention_interval = 4;

  // MTP draft head: 0 表示 checkpoint 没有 mtp.* 权重；1 表示带一层草稿器。
  int mtp_num_hidden_layers = 0;
  bool mtp_use_dedicated_embeddings = false;
  // MTP 草稿层 mixer 类型（来自 config 的 mtp.layer_types）。
  std::vector<std::string> mtp_layer_types;

  // PLE / n-gram 注入（字段名与 Python TextConfig 对齐）。
  std::vector<int> ple_layer_ids;  // 一基层号，去重有序
  int ple_embed_dim = 0;
  int ple_conv_kernel_size = 4;
  int ngram_size = 3;
  int heads_per_ngram = 8;
  int ngram_vocab_size_base = 10000000;
  int make_ngram_vocab_size_divisible_by = 512;
  int seed = 1234;
  int split_ngram_parts = 128;
  int64_t eos_token_id = -1;

  // QSA 稀疏索引器；五个字段全给才启用，全缺则回退稠密注意力。
  int indexer_n_heads = 0;
  int indexer_kv_heads = 0;
  int indexer_head_dim = 0;
  int indexer_budget = 0;
  int indexer_compress_ratio = 0;
  int indexer_block_topk = 0;

  // 视觉塔几何（只解析文本侧注入所需字段；embeddings 由调用方经 MMInput 提供）。
  struct VisionCfg {
    int depth = 0;
    int hidden_size = 0;
    int intermediate_size = 0;
    int num_heads = 0;
    int in_channels = 3;
    int patch_size = 16;
    int spatial_merge_size = 2;
    int temporal_patch_size = 2;
    int out_hidden_size = 0;
    int num_position_embeddings = 0;
    float layer_norm_eps = 1e-6f;
    double rope_theta = 10000.0;
    std::string rope_type = "axial";
    bool present = false;
  };
  VisionCfg vision;
  int image_token_id = 248056;
  int video_token_id = 248057;
  int vision_start_token_id = 248053;
  int vision_end_token_id = 248054;

  // Derived geometry (computed in from_json)
  int hc_hidden_size = 0;  // hc_count * hidden_size
  int q_dim = 0;
  int kv_dim = 0;
  int key_dim = 0;        // linear_num_key_heads * linear_key_head_dim
  int value_dim = 0;      // linear_num_value_heads * linear_value_head_dim
  int conv_dim = 0;       // 2 * key_dim + value_dim
  int head_rep = 0;       // linear_num_value_heads / linear_num_key_heads
  int ngram_heads = 0;
  int ngram_head_dim = 0;
  int ple_conv_dilation = 0;
  int ple_conv_state_len = 0;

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
  // ``tok`` 是链上当前 token，``pos`` 是绝对位置；返回 (multi[hc*H] 链状态, logits[vocab])。
  bool has_mtp() const override;
  bool supports_speculative() const override;
  VerifyResult verify_forward(const ForwardRequest& req, int keep,
                              bool want_hidden) override;
  std::pair<std::vector<float>, std::vector<float>> mtp_step(
      const std::vector<float>& h_prev, int tok, int pos) override;
  // Qwen4-Exp 草稿步：链首步把投影后的嵌入以单位权重并入 4 路残差流，
  // 后续步不再并入（对应 Python MTP.run 的 add_embedding）。返回 (multi, logits)。
  std::pair<std::vector<float>, std::vector<float>> mtp_step_with_embed(
      const std::vector<float>& h_prev, int tok, int pos,
      bool add_embedding) override;

  LinearStateSnapshot snapshot_linear_state(int row) override;
  void restore_linear_state(int row, const LinearStateSnapshot& snapshot) override;
  // 持久化前缀缓存：q4pack(CoreX) 路径下 KV 常驻设备池，经 dev_runner 导出一块
  // KV 的规范主机镜像（全量 head 布局）；非 q4pack 路径返回 0（不支持）。
  std::size_t kv_block_bytes() const override;
  bool export_kv_blocks(const std::vector<int>& blocks, void* dst) override;
  bool import_kv_blocks(const std::vector<int>& blocks, const void* src) override;

  // 视觉塔是否随 checkpoint 一起加载（config 含 vision_config 且有视觉权重）。
  bool has_vision() const;
  // 视觉配置（无视觉时为默认值）。
  const q4exp::VisionConfig& vision_config() const;
  // 惰性接上视觉塔：纯文本请求不会付塔的构建成本。无 vision_config 或视觉权重时抛错。
  void enable_vision(bool quant = false);
  // 把一批图像 patch 张量编码成 LLM token 嵌入 ``[Σtokens, hidden]``，顺序与 prompt
  // 里占位符一致。塔未接时抛错；其余语义对齐 Python ``model.image_embeds``。
  std::vector<float> image_embeds(const std::vector<float>& pixel_values,
                                  const std::vector<int>& grid_thw);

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
