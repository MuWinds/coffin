// Coffin.cpp -- model registry: architecture detection, factory and metadata.
// Ports the dispatch half of models/qwen35/model.py (see PORTING.md).

#include "coffin/model.hpp"
#include "coffin/models/qwen35/qwen35.hpp"
#include "coffin/models/qwen4exp/qwen4exp.hpp"
#include "coffin/weights.hpp"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace coffin {

// Model 默认实现（投机相关）

VerifyResult Model::verify_forward(const ForwardRequest& req, int keep,
                                   bool want_hidden) {
  VerifyResult out;
  (void)keep;
  (void)want_hidden;
  out.logits.push_back(forward(req));
  return out;
}

std::pair<std::vector<float>, std::vector<float>> Model::mtp_step(
    const std::vector<float>& /*h_prev*/, int /*tok*/, int /*pos*/) {
  throw std::runtime_error("Model::mtp_step: this checkpoint has no MTP head");
}

std::pair<std::vector<float>, std::vector<float>> Model::mtp_step_with_embed(
    const std::vector<float>& h_prev, int tok, int pos, bool /*add_embedding*/) {
  return mtp_step(h_prev, tok, pos);
}

std::vector<int> Model::mtp_draft_chain(const std::vector<float>& h_prev, int tok,
                                        int pos, int K) {
  std::vector<int> drafts;
  drafts.reserve(K);
  std::vector<float> h = h_prev;
  int seed = tok;
  for (int i = 0; i < K; ++i) {
    auto [hs, lg] = mtp_step_with_embed(h, seed, pos + i, i == 0);
    int best = 0;
    float bv = lg[0];
    for (size_t j = 1; j < lg.size(); ++j) {
      if (lg[j] > bv) {
        bv = lg[j];
        best = static_cast<int>(j);
      }
    }
    drafts.push_back(best);
    h = std::move(hs);
    seed = best;
  }
  return drafts;
}

namespace {

std::string to_lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

// Collect the architecture clues from a config: top-level and nested
// "text_config" sections, each contributing model_type and every architectures
// entry (mirrors engine_api._arch_strings).
std::vector<std::string> arch_strings(const Json& config) {
  std::vector<std::string> out;
  const Json* sections[2] = {&config, nullptr};
  if (config.contains("text_config") && config["text_config"].is_object()) {
    sections[1] = &config["text_config"];
  }
  for (const Json* sec : sections) {
    if (sec == nullptr || !sec->is_object()) continue;
    if (sec->contains("model_type") && (*sec)["model_type"].is_string()) {
      out.push_back(to_lower((*sec)["model_type"].as_string()));
    }
    if (sec->contains("architectures") && (*sec)["architectures"].is_array()) {
      for (const Json& a : (*sec)["architectures"].items()) {
        if (a.is_string()) out.push_back(to_lower(a.as_string()));
      }
    }
  }
  return out;
}

// Registered family keys, in matching order.
const std::vector<std::string>& registered_keys() {
  static const std::vector<std::string> keys = {"qwen3_5", "qwen4exp"};
  return keys;
}

}  // namespace

std::string detect_architecture(const Json& config) {
  const auto clues = arch_strings(config);
  std::string text;
  for (const std::string& s : clues) {
    if (!text.empty()) text += " ";
    text += s;
  }

  // Qwen4 MoE multimodal checkpoints: model_type qwen4_moe / qwen4_moe_text or the
  // architecture class Qwen4MoeForConditionalGeneration all map onto the qwen4exp family.
  if (text.find("qwen4_moe") != std::string::npos ||
      text.find("qwen4moe") != std::string::npos) {
    return "qwen4exp";
  }

  for (const std::string& key : registered_keys()) {
    if (text.find(key) != std::string::npos) return key;
  }

  const Json* text_cfg = config.contains("text_config") && config["text_config"].is_object()
                             ? &config["text_config"]
                             : &config;
  // Qwen4-Exp's multi-stream residual (hc_count) is unique to that family.
  if (text_cfg->contains("hc_count")) return "qwen4exp";
  // Geometric fallback: multimodal checkpoints may hide the text model behind a
  // wrapper; Qwen3.5's linear-attention head layout is distinctive enough to use.
  if (text_cfg->contains("linear_num_value_heads")) return "qwen3_5";

  if (!clues.empty()) return clues.front();
  return "unknown";
}

std::vector<std::string> registered_architectures() { return registered_keys(); }

std::unique_ptr<Model> create_model(const std::string& model_dir, int max_seq,
                                    bool quant, int rows,
                                    const std::string& architecture) {
  return create_model(model_dir, max_seq, quant, rows, architecture, ParallelConfig{});
}

std::unique_ptr<Model> create_model(const std::string& model_dir, int max_seq,
                                    bool quant, int rows,
                                    const std::string& architecture,
                                    const ParallelConfig& pc) {
  pc.validate();
  Json config;
  try {
    config = Json::parse_file(model_dir + "/config.json");
  } catch (const std::exception& e) {
    throw std::runtime_error("cannot read config.json in " + model_dir + ": " + e.what());
  }

  std::string arch = architecture;
  if (arch.empty()) arch = detect_architecture(config);

  if (arch == "qwen3_5") {
    return std::unique_ptr<Model>(new Qwen35(model_dir, max_seq, quant, rows, pc));
  }
  if (arch == "qwen4exp") {
    if (!pc.single() && !(pc.tp > 1 && pc.ep == 1 && pc.pp == 1 && pc.rank == 0)) {
      throw std::runtime_error(
          "qwen4exp: 仅支持单卡（world=1）或单进程 TP（tp>1, ep=1, pp=1, rank=0）");
    }
    return std::unique_ptr<Model>(new Qwen4Exp(model_dir, max_seq, quant, rows, pc.tp));
  }

  throw std::runtime_error("model family '" + arch + "' is not ported yet "
                            "(not ported; ported: qwen3_5, qwen4exp). model_dir=" + model_dir);
}

ModelInfo describe_model(const std::string& model_dir, const std::string& architecture) {
  ModelInfo info;
  info.model_path = model_dir;
  try {
    Json config = Json::parse_file(model_dir + "/config.json");
    const std::string arch = architecture.empty() ? detect_architecture(config)
                                                   : architecture;
    info.architecture = arch;
    info.family = arch;

    const Json* text_cfg = config.contains("text_config") && config["text_config"].is_object()
                               ? &config["text_config"]
                               : &config;
    info.vocab_size = text_cfg->get_int("vocab_size", 0);
    info.num_layers = text_cfg->get_int("num_hidden_layers", 0);
    info.max_seq = text_cfg->get_int("max_position_embeddings", 0);
    if (info.max_seq == 0) info.max_seq = config.get_int("max_position_embeddings", 0);
    info.has_mtp = config.contains("mtp") || text_cfg->contains("mtp");
    try {
      info.quantized = is_quantized_dir(model_dir);
    } catch (const std::exception&) {
      info.quantized = false;
    }
  } catch (const std::exception&) {
    // Keep the info graceful: path is recorded, architecture stays empty.
    info.architecture.clear();
    info.family.clear();
  }
  return info;
}

}  // namespace coffin
