// Coffin.cpp -- Qwen4-Exp tiny fixture end-to-end test.
//
// Drives Model::forward directly. Fixture + golden are produced by
// tests/python/gen_tiny_qwen4exp.py (fp32 torch mirror of the P0 reference
// arithmetic). Greedy tokens must match the golden exactly; both sides run
// fp32 activations.

#include "test_util.hpp"

#include "coffin/json.hpp"
#include "coffin/model.hpp"
#include "coffin/models/qwen4exp/qwen4exp.hpp"

#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace coffin {
namespace {

std::string fixture_dir(const std::string& sub) {
#ifdef COFFIN_TEST_DIR
  return std::string(COFFIN_TEST_DIR) + "/fixtures/" + sub;
#else
  return "../tests/fixtures/" + sub;
#endif
}

std::string golden_path(const std::string& name) {
#ifdef COFFIN_TEST_DIR
  return std::string(COFFIN_TEST_DIR) + "/golden/" + name;
#else
  return "../tests/golden/" + name;
#endif
}

int argmax(const std::vector<float>& v) {
  int best = 0;
  for (size_t i = 1; i < v.size(); ++i) {
    if (v[i] > v[best]) best = static_cast<int>(i);
  }
  return best;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
  float d = 0.0f;
  for (size_t i = 0; i < a.size() && i < b.size(); ++i) {
    d = std::max(d, std::fabs(a[i] - b[i]));
  }
  return d;
}

struct Runner {
  std::unique_ptr<Qwen4Exp> model;
  std::vector<int32_t> slots;

  Runner(const std::string& dir, int max_seq) {
    model.reset(new Qwen4Exp(dir, max_seq, false, 1));
    model->enable_paging(16, 8, 1);
    slots.assign(max_seq, 0);
    for (int i = 0; i < max_seq; ++i) slots[i] = i;
  }

  std::vector<float> forward(const std::vector<int>& tokens, int start_pos) {
    ForwardRequest req;
    req.tokens = tokens;
    req.start_pos = start_pos;
    req.row = 0;
    req.slot_row = slots.data();
    return model->forward(req);
  }

  std::vector<float> prefill(const std::vector<int>& prompt, int chunk) {
    int pos = 0;
    std::vector<float> logits;
    while (pos < static_cast<int>(prompt.size())) {
      int n = std::min(chunk, static_cast<int>(prompt.size()) - pos);
      std::vector<int> tok(prompt.begin() + pos, prompt.begin() + pos + n);
      logits = forward(tok, pos);
      pos += n;
    }
    return logits;
  }

  std::vector<int> decode(std::vector<float>& logits, int prompt_len, int steps) {
    std::vector<int> out;
    for (int s = 0; s < steps; ++s) {
      int t = argmax(logits);
      out.push_back(t);
      logits = forward({t}, prompt_len + s);
    }
    return out;
  }
};

Json load_golden(const std::string& path) { return Json::parse_file(path); }

std::vector<int> int_array(const Json& j) {
  std::vector<int> out;
  for (const Json& t : j.items()) out.push_back(t.as_int());
  return out;
}

}  // namespace

TEST(qwen4exp_greedy_matches_golden) {
  Json g = load_golden(golden_path("tiny_qwen4exp_golden.json"));
  std::vector<int> prompt = int_array(g["prompt"]);
  std::vector<int> golden = int_array(g["tokens"]);

  Runner r(fixture_dir("tiny_qwen4exp"), 64);
  std::vector<float> logits = r.prefill(prompt, 3);
  std::vector<int> out = r.decode(logits, static_cast<int>(prompt.size()),
                                 static_cast<int>(golden.size()));

  CHECK_EQ(out.size(), golden.size());
  for (size_t i = 0; i < golden.size(); ++i) {
    CHECK_EQ(out[i], golden[i]);
  }
}

TEST(qwen4exp_chunked_vs_whole_prefill) {
  Json g = load_golden(golden_path("tiny_qwen4exp_golden.json"));
  std::vector<int> prompt = int_array(g["prompt"]);

  Runner whole(fixture_dir("tiny_qwen4exp"), 64);
  Runner chunked(fixture_dir("tiny_qwen4exp"), 64);

  std::vector<float> lw = whole.prefill(prompt, 1000);
  std::vector<float> lc = chunked.prefill(prompt, 3);

  CHECK_EQ(lw.size(), lc.size());
  CHECK_NEAR(max_abs_diff(lw, lc), 0.0f, 1e-4f);

  std::vector<int> ow = whole.decode(lw, static_cast<int>(prompt.size()), 10);
  std::vector<int> oc = chunked.decode(lc, static_cast<int>(prompt.size()), 10);
  CHECK_EQ(ow.size(), oc.size());
  for (size_t i = 0; i < ow.size(); ++i) CHECK_EQ(ow[i], oc[i]);
}

TEST(qwen4exp_snapshot_restore_consistent) {
  Json g = load_golden(golden_path("tiny_qwen4exp_golden.json"));
  std::vector<int> prompt = int_array(g["prompt"]);

  Runner r(fixture_dir("tiny_qwen4exp"), 64);
  std::vector<float> logits = r.prefill(prompt, 3);
  const std::vector<float> prefill_logits = logits;
  LinearStateSnapshot snap = r.model->snapshot_linear_state(0);

  const int steps = 5;
  std::vector<int> first;
  std::vector<float> final_logits;
  for (int s = 0; s < steps; ++s) {
    int t = argmax(logits);
    first.push_back(t);
    logits = r.forward({t}, static_cast<int>(prompt.size()) + s);
    final_logits = logits;
  }

  // Roll the linear state back to the prefill endpoint and replay the decode.
  r.model->restore_linear_state(0, snap);
  logits = prefill_logits;
  std::vector<int> second;
  for (int s = 0; s < steps; ++s) {
    int t = argmax(logits);
    second.push_back(t);
    logits = r.forward({t}, static_cast<int>(prompt.size()) + s);
  }

  CHECK_EQ(first.size(), second.size());
  for (size_t i = 0; i < first.size(); ++i) CHECK_EQ(first[i], second[i]);
  CHECK_NEAR(max_abs_diff(final_logits, logits), 0.0f, 1e-4f);
}

TEST(qwen4exp_registry_detects_moe_aliases) {
  // Qwen4 MoE multimodal wrappers map onto the qwen4exp family, ahead of the
  // hc_count / linear-attention geometric fallbacks.
  Json arch = Json::parse(
      R"({"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"]})");
  CHECK_EQ(detect_architecture(arch), std::string("qwen4exp"));

  Json mt = Json::parse(R"({"model_type": "qwen4_moe_text"})");
  CHECK_EQ(detect_architecture(mt), std::string("qwen4exp"));

  Json legacy = Json::parse(R"({"model_type": "qwen4exp"})");
  CHECK_EQ(detect_architecture(legacy), std::string("qwen4exp"));

  bool found = false;
  for (const std::string& s : registered_architectures()) {
    if (s == "qwen4exp") found = true;
  }
  CHECK(found);
}

// Minimal valid text_config for Qwen4ExpConfig::from_json (no vision / PLE / MTP).
Json minimal_text_config() {
  return Json::parse(
      R"({
        "hidden_size": 16, "vocab_size": 32, "num_hidden_layers": 2,
        "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 4,
        "linear_num_key_heads": 2, "linear_num_value_heads": 4,
        "linear_key_head_dim": 4, "linear_value_head_dim": 4,
        "moe_intermediate_size": 12, "shared_expert_intermediate_size": 12,
        "num_experts": 4, "num_experts_per_tok": 2,
        "layer_types": ["linear_attention", "linear_attention"]
      })");
}

TEST(qwen4exp_config_defaults) {
  Qwen4ExpConfig c = Qwen4ExpConfig::from_json(minimal_text_config());
  // n-gram defaults aligned with the real Qwen4 checkpoint.
  CHECK_EQ(c.ngram_vocab_size_base, 10000000);
  CHECK_EQ(c.make_ngram_vocab_size_divisible_by, 512);
  CHECK_EQ(c.split_ngram_parts, 128);
  // Top-k routing keeps the official vLLM/SGLang default: renormalize on.
  CHECK(c.norm_topk_prob);
}

TEST(qwen4exp_config_qsa_all_or_nothing) {
  // All five absent -> indexer off.
  Qwen4ExpConfig off = Qwen4ExpConfig::from_json(minimal_text_config());
  CHECK_EQ(off.indexer_n_heads, 0);
  CHECK_EQ(off.indexer_budget, 0);
  CHECK_EQ(off.indexer_block_topk, 0);

  // Five fields all present and consistent -> indexer on, topk = budget / ratio.
  Json full = minimal_text_config();
  full["indexer_n_heads"] = 2;
  full["indexer_kv_heads"] = 1;
  full["indexer_head_dim"] = 4;
  full["indexer_budget"] = 4;
  full["indexer_compress_ratio"] = 2;
  Qwen4ExpConfig on = Qwen4ExpConfig::from_json(full);
  CHECK_EQ(on.indexer_n_heads, 2);
  CHECK_EQ(on.indexer_block_topk, 2);

  // Partially given -> hard error (no half-open indexer).
  Json partial = minimal_text_config();
  partial["indexer_n_heads"] = 2;
  partial["indexer_head_dim"] = 4;
  bool threw = false;
  try {
    (void)Qwen4ExpConfig::from_json(partial);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);
}

}  // namespace coffin
