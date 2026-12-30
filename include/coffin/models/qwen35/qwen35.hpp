// Coffin.cpp -- Qwen3.5 family (ports models/qwen35/{model,blocks,linear_attn,full_attn}.py).
#pragma once

#include "coffin/json.hpp"
#include "coffin/model.hpp"
#include "coffin/parallel.hpp"
#include "coffin/models/qwen35/qwen35_vision.hpp"
#include "coffin/weights.hpp"

#include <memory>
#include <string>
#include <vector>

namespace coffin {

// Parsed text_config of a Qwen3.5 checkpoint (top-level config.json wraps it in
// "text_config").
struct Qwen35Config {
  int hidden_size = 0;
  int vocab_size = 0;
  int num_hidden_layers = 0;
  int num_attention_heads = 0;
  int num_key_value_heads = 0;
  int head_dim = 0;  // usually 256 in Qwen3.5; defaults to hidden_size / num_attention_heads
  int intermediate_size = 0;

  int linear_num_key_heads = 0;
  int linear_num_value_heads = 0;
  int linear_key_head_dim = 0;
  int linear_value_head_dim = 0;
  int linear_conv_kernel_dim = 4;

  double rope_theta = 10000000.0;
  double partial_rotary_factor = 0.25;
  int rotary_dim = 0;  // int(head_dim * partial_rotary_factor)

  bool tie_word_embeddings = true;
  bool has_lm_head = false;

  std::vector<std::string> layer_types;  // "linear_attention" | "full_attention"

  // Optional MoE (qwen3.5 MoE checkpoints); 0 means dense MLP layers.
  int num_experts = 0;
  int num_experts_per_tok = 0;
  int moe_intermediate_size = 0;
  int shared_expert_intermediate_size = 0;

  bool has_vision = false;
  bool has_mtp = false;

  static Qwen35Config from_json(const Json& text_config);
};

// True when any layer is "linear_attention" (gated delta rule + depthwise conv).
class Qwen35 : public Model {
 public:
  // Load from a checkpoint directory (raw or pre-quantised).
  Qwen35(const std::string& model_dir, int max_seq, bool quant = true, int rows = 1);
  // Load with an explicit parallel topology (TP / EP / PP); 环境变量在缺省路径读取。
  Qwen35(const std::string& model_dir, int max_seq, bool quant, int rows,
         const ParallelConfig& pc);
  // Build from an in-memory weight store (tests / custom loaders).
  Qwen35(const Qwen35Config& cfg, WeightStore weights, const std::string& model_dir,
         int max_seq, int rows = 1);
  // Build from an in-memory weight store with an explicit parallel topology.
  Qwen35(const Qwen35Config& cfg, WeightStore weights, const std::string& model_dir,
         int max_seq, int rows, const ParallelConfig& pc);

  ~Qwen35() override;

  std::string architecture() const override { return "qwen3_5"; }
  int vocab_size() const override;
  int max_seq() const override;
  int num_layers() const override;
  std::string model_dir() const override;

  void enable_paging(int num_blocks, int block_size, int rows) override;
  PagedKVCache* paged_kv() override;
  void reset() override;
  void reset_row(int row) override;

  // Model-side MTP (multi-token prediction) head. Speculative decoding / draft
  // scheduling is driven by the engine; this only exposes the draft step.
  bool has_mtp() const override;
  bool supports_speculative() const override;
  // One draft step: given the main model's hidden state `h_prev` for the current
  // accepted token and the token id `tok`, return (hidden, logits) for the next
  // token and advance the MTP KV at absolute position `pos`.
  std::pair<std::vector<float>, std::vector<float>> mtp_step(
      const std::vector<float>& h_prev, int tok, int pos);
  std::vector<int> mtp_draft_chain(const std::vector<float>& h_prev, int tok,
                                   int pos, int K) override;

  // 视觉塔是否随 checkpoint 一起加载（config 含 vision_config 且有视觉权重）。
  bool has_vision() const;
  // 视觉配置（无视觉时为默认值）。
  const VisionConfig& vision_config() const;
  // 惰性接上视觉塔：纯文本请求不会付塔的构建成本。无 vision_config 或视觉权重时抛错。
  void enable_vision(bool quant = false);
  // 把一批图像 patch 张量编码成 LLM token 嵌入 ``[Σtokens, hidden]``，顺序与 prompt
  // 里占位符一致。塔未接时抛错；其余语义对齐 Python ``model.image_embeds``。
  std::vector<float> image_embeds(const std::vector<float>& pixel_values,
                                  const std::vector<int>& grid_thw);

  // 校验前向：一次穿过各层处理 ``req.tokens``，保留最后 ``keep`` 个位置的
  // logits；``want_hidden`` 为真时同时回填残差流 hidden（草稿链种子用）。
  VerifyResult verify_forward(const ForwardRequest& req, int keep,
                              bool want_hidden) override;

  // Single-sequence paged forward (prefill chunk or one decode token).
  std::vector<float> forward(const ForwardRequest& req) override;

  LinearStateSnapshot snapshot_linear_state(int row) override;
  void restore_linear_state(int row, const LinearStateSnapshot& snapshot) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  static void build(Impl& im, const Qwen35Config& cfg, WeightStore weights,
                    const std::string& model_dir, int max_seq, int rows,
                    const ParallelConfig& pc, const Json& vision_config);
  bool load_q35pack(const std::string& model_dir, const Qwen35Config& cfg);
  // 普通前向与投机校验前向共用的层间算术；保留最后 keep 个位置的 logits，
  // want_hidden 为真时同时收残差流 hidden。
  VerifyResult run_forward(const ForwardRequest& req, int keep, bool want_hidden);
};

}  // namespace coffin