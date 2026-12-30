// Coffin.cpp -- model interface and model registry.
#pragma once

#include "coffin/json.hpp"
#include "coffin/kv_cache.hpp"
#include "coffin/model_types.hpp"
#include "coffin/parallel.hpp"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace coffin {

// Every model family (qwen35, future qwen4exp, ...) implements this interface.
// The engine drives models only through it; all numeric work goes through backend().
class Model {
 public:
  virtual ~Model() = default;

  virtual std::string architecture() const = 0;
  virtual int vocab_size() const = 0;
  virtual int max_seq() const = 0;
  virtual int num_layers() const = 0;
  virtual std::string model_dir() const { return std::string(); }

  // Hybrid linear-attention models need linear-state snapshots for prefix reuse.
  virtual bool supports_linear_states() const { return true; }

  // Create / return the paged KV pool. Must be called before reset()/forward().
  // `rows` is the number of independent sequence rows (>= 1) the model keeps
  // linear-attention state for.
  virtual void enable_paging(int num_blocks, int block_size, int rows) = 0;
  virtual PagedKVCache* paged_kv() = 0;

  // Reset all rows (engine build / clear_prefix_cache) or a single row.
  virtual void reset() = 0;
  virtual void reset_row(int row) = 0;

  // Run `req.tokens` starting at absolute position `req.start_pos` for sequence
  // row `req.row`. Full-attention layers write K/V into the paged pool using
  // req.slot_row[start_pos + i]; linear-attention layers update their recurrent
  // state for `req.row`. Returns the last token's logits [vocab_size].
  virtual std::vector<float> forward(const ForwardRequest& req) = 0;

  // Multi-token prefill with verification (used by speculative decoding in the
  // Python engine); CPU backend can leave this as the single-token result.
  virtual bool graph_ready() const { return false; }
  virtual void capture(int /*warmup*/ = 3) {}
  virtual bool has_mtp() const { return false; }

  // 投机解码能力：模型是否自带可驱动的 MTP 草稿头。支持草稿链/校验的族返回真。
  virtual bool supports_speculative() const { return false; }

  // 校验前向：处理 ``req.tokens``，保留最后 ``keep`` 个位置的 logits；
  // ``want_hidden`` 为真时同时回填对应残差流 hidden。默认实现退化为单 token
  // 前向，只给末位 logits；支持投机的族覆写本方法以一次前向产出多份校验 logits。
  virtual VerifyResult verify_forward(const ForwardRequest& req, int keep,
                                      bool want_hidden);

  // MTP 草稿单步：``h_prev`` 是主模型在最后接受 token 处的残差流 hidden，
  // ``tok`` 是链上当前 token，``pos`` 是绝对位置；草稿头在 ``pos`` 写自己的
  // 草稿 KV，返回 ``(hidden, logits)``。无 MTP 头时默认抛 RuntimeError。
  virtual std::pair<std::vector<float>, std::vector<float>> mtp_step(
      const std::vector<float>& h_prev, int tok, int pos);

  // 带「嵌入残差是否并入残差流」开关的草稿单步（Qwen4-Exp MTP：仅链首步
  // add_embedding=True，后续步为 False）。默认实现忽略该开关、直接走 3 参
  // mtp_step；Qwen3.5 的 fc 本身拼接嵌入与 hidden，不需要这个区分。
  virtual std::pair<std::vector<float>, std::vector<float>> mtp_step_with_embed(
      const std::vector<float>& h_prev, int tok, int pos, bool add_embedding);

  // 连续产出 K 份草稿 token（pos 为链首在主模型中的绝对位置）。
  // 默认实现循环调用 mtp_step_with_embed；支持设备端草稿链的模型可覆写以减少同步。
  virtual std::vector<int> mtp_draft_chain(const std::vector<float>& h_prev, int tok,
                                           int pos, int K);

  // Linear-attention state snapshot / restore for one row.
  virtual LinearStateSnapshot snapshot_linear_state(int row) = 0;
  virtual void restore_linear_state(int row, const LinearStateSnapshot& snapshot) = 0;

  // Persistent prefix cache: canonical host-side KV image of one physical KV
  // block (device-resident KV backends only). Block i of a batch lives at
  // dst/src + i * kv_block_bytes(). kv_block_bytes() == 0 => unsupported.
  virtual std::size_t kv_block_bytes() const { return 0; }
  virtual bool export_kv_blocks(const std::vector<int>& /*blocks*/, void* /*dst*/) {
    return false;
  }
  virtual bool import_kv_blocks(const std::vector<int>& /*blocks*/, const void* /*src*/) {
    return false;
  }
};

// A loaded model plus its metadata (what `coffin-cli --info` prints).
struct ModelInfo {
  std::string model_path;
  std::string architecture;
  std::string family;
  int vocab_size = 0;
  int max_seq = 0;
  int num_layers = 0;
  bool quantized = false;
  bool has_mtp = false;
};

// Detect the model family from config.json ("qwen3_5" / "qwen4exp" / ...).
std::string detect_architecture(const Json& config);
std::vector<std::string> registered_architectures();

// Load the checkpoint at `model_dir` and return the model ready for enable_paging().
// `architecture` overrides auto-detection when non-empty. Throws std::runtime_error
// with an actionable message for families that are not ported yet.
std::unique_ptr<Model> create_model(const std::string& model_dir, int max_seq,
                                    bool quant = true, int rows = 1,
                                    const std::string& architecture = "");
// 带显式并行拓扑的工厂重载；pc 为默认单卡配置时行为与上一重载一致。
std::unique_ptr<Model> create_model(const std::string& model_dir, int max_seq,
                                    bool quant, int rows,
                                    const std::string& architecture,
                                    const ParallelConfig& pc);
ModelInfo describe_model(const std::string& model_dir, const std::string& architecture = "");

}  // namespace coffin