// Coffin.cpp -- model interface and model registry.
#pragma once

#include "coffin/json.hpp"
#include "coffin/kv_cache.hpp"
#include "coffin/model_types.hpp"

#include <memory>
#include <string>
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

  // Linear-attention state snapshot / restore for one row.
  virtual LinearStateSnapshot snapshot_linear_state(int row) = 0;
  virtual void restore_linear_state(int row, const LinearStateSnapshot& snapshot) = 0;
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
ModelInfo describe_model(const std::string& model_dir, const std::string& architecture = "");

}  // namespace coffin