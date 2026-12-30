// Coffin.cpp -- checkpoint weight store + raw / pre-quantised directory loading.
#pragma once

#include "coffin/json.hpp"
#include "coffin/quant.hpp"
#include "coffin/tensor.hpp"

#include <map>
#include <string>
#include <vector>

namespace coffin {

// Index of a pre-quantised directory (quant_index.json, format "coffin-int8-nk-v1").
struct QuantIndexEntry {
  std::string key;
  std::string kind = "q8";  // "q8" | "q8-moe" | "dense"
  std::string shard;
  std::string layout = "nk";
  std::vector<int64_t> shape;
  int64_t n = 0, k = 0;
  std::string scale_key;
  std::vector<int64_t> scale_shape;
};

struct QuantIndex {
  std::string format;
  std::string weight_layout;
  std::string weight_dtype;
  std::string source;
  std::string source_config_sha256;
  bool vision = false;
  std::map<std::string, QuantIndexEntry> tensors;
  std::vector<std::string> files;
  Json raw;
};

bool is_quantized_dir(const std::string& model_dir);  // has quant_index.json
QuantIndex read_quant_index(const std::string& model_dir);  // validates format/layout

// All loaded weights of a checkpoint, by checkpoint tensor name.
class WeightStore {
 public:
  bool has(const std::string& name) const;
  bool is_quantized(const std::string& name) const;

  const Tensor* find_dense(const std::string& name) const;
  // Alias-tolerant dense lookup: tries the literal name, then common checkpoint
  // prefix variants (``model.`` prefixed / stripped). Returns nullptr when none
  // match. Used by the image model ports so real HF checkpoints that wrap every
  // tensor under a top-level ``model.`` scope still resolve.
  const Tensor* find_dense_alias(const std::string& name) const;
  const Tensor& dense(const std::string& name) const;  // throws if missing/quantized
  const QWeight* find_quant(const std::string& name) const;

  // Dense value for `name`; quantised weights are dequantised once and cached.
  const Tensor& tensor(const std::string& name) const;

  void put_dense(std::string name, Tensor t);
  void put_quant(std::string name, QWeight w);
  // Move a dense tensor out of the store (model loading can release memory per layer).
  Tensor take_dense(const std::string& name);
  void erase_prefix(const std::string& prefix);

  std::vector<std::string> keys() const;
  size_t size() const;
  const std::map<std::string, Tensor>& dense_map() const { return dense_; }
  const std::map<std::string, QWeight>& quant_map() const { return quant_; }

 private:
  std::map<std::string, Tensor> dense_;
  std::map<std::string, QWeight> quant_;
  mutable std::map<std::string, Tensor> deq_cache_;
};

// Loads `model_dir`:
//   * pre-quantised directory (quant_index.json): returns QWeights for q8 entries
//     when quantize==true, otherwise dequantised F32 dense tensors.
//   * raw safetensors directory: decodes BF16/F16/F32 to F32; if quantize==true
//     quantises eligible 2-D matrices (should_quantize_tensor) to QWeight.
// `keep_prefixes`, when non-empty, filters to keys starting with one of them plus
// "lm_head." and "mtp." (mirrors quantized_load.load). Empty means load everything.
WeightStore load_weights(const std::string& model_dir, bool quantize = true,
                         const std::vector<std::string>& keep_prefixes = {});

// Writes a pre-quantised directory from `src_dir` into `out_dir`:
//   quant_index.json + quant-000NN-of-000MM.safetensors shards named after the
//   source shards; also copies config.json. Returns the number of quantised tensors.
// `layout` must be "nk" (the only supported layout); `weight_dtype` is recorded
// for diagnostics ("bfloat16" / "float16" / "float32" from the source shards).
int quantize_checkpoint_dir(const std::string& src_dir, const std::string& out_dir,
                            bool include_vision = false, int shard_bytes = 2 * 1024 * 1024 * 1000);

}  // namespace coffin