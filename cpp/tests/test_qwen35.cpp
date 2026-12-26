// Coffin.cpp -- Qwen3.5 dense model end-to-end tests.
//
// Drives Model::forward directly (no LLMEngine / scheduler), so the numeric
// contract exercised here is the pure model path. Fixture + golden are produced
// by tests/python/gen_tiny_qwen35.py.

#include "test_util.hpp"

#include "coffin/json.hpp"
#include "coffin/kv_cache.hpp"
#include "coffin/model.hpp"
#include "coffin/models/qwen35/qwen35.hpp"

#include <cmath>
#include <memory>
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

std::string dense_fixture() { return fixture_dir("tiny_qwen35"); }
std::string dense_golden() { return golden_path("tiny_qwen35_golden.json"); }
std::string moe_fixture() { return fixture_dir("tiny_qwen35_moe"); }
std::string moe_golden() { return golden_path("tiny_qwen35_moe_golden.json"); }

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
  std::unique_ptr<Model> model;
  std::vector<int32_t> slots;

  Runner(const std::string& dir, int max_seq) {
    model = create_model(dir, max_seq, false, 1);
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

  // Prefill the prompt in chunks of `chunk` tokens; returns the last logits.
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

  // Greedy decode `steps` tokens from `logits`, starting after `prompt_len`.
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

TEST(qwen35_greedy_matches_golden) {
  Json g = load_golden(dense_golden());
  std::vector<int> prompt = int_array(g["prompt"]);
  std::vector<int> golden = int_array(g["tokens"]);

  Runner r(dense_fixture(), 64);
  std::vector<float> logits = r.prefill(prompt, 3);
  std::vector<int> out = r.decode(logits, static_cast<int>(prompt.size()),
                                  static_cast<int>(golden.size()));

  CHECK_EQ(out.size(), golden.size());
  for (size_t i = 0; i < golden.size(); ++i) {
    CHECK_EQ(out[i], golden[i]);
  }
}

TEST(qwen35_chunked_vs_whole_prefill) {
  Json g = load_golden(dense_golden());
  std::vector<int> prompt = int_array(g["prompt"]);

  Runner whole(dense_fixture(), 64);
  Runner chunked(dense_fixture(), 64);

  std::vector<float> lw = whole.prefill(prompt, 1000);
  std::vector<float> lc = chunked.prefill(prompt, 3);

  CHECK_EQ(lw.size(), lc.size());
  CHECK_NEAR(max_abs_diff(lw, lc), 0.0f, 1e-4f);

  // Decode greedily on both paths; tokens must agree.
  std::vector<int> ow = whole.decode(lw, static_cast<int>(prompt.size()), 30);
  std::vector<int> oc = chunked.decode(lc, static_cast<int>(prompt.size()), 30);
  CHECK_EQ(ow.size(), oc.size());
  for (size_t i = 0; i < ow.size(); ++i) CHECK_EQ(ow[i], oc[i]);
}

TEST(qwen35_snapshot_restore_consistent) {
  Json g = load_golden(dense_golden());
  std::vector<int> prompt = int_array(g["prompt"]);

  Runner r(dense_fixture(), 64);
  std::vector<float> logits = r.prefill(prompt, 3);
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

TEST(qwen35_prefix_reuse_consistent) {
  Json g = load_golden(dense_golden());
  std::vector<int> prompt = int_array(g["prompt"]);

  Runner a(dense_fixture(), 64);
  Runner b(dense_fixture(), 64);

  std::vector<float> la = a.prefill(prompt, 3);

  // Replay the prefix on the same row after a full row reset.
  a.model->reset_row(0);
  std::vector<float> la2 = a.prefill(prompt, 3);

  std::vector<float> lb = b.prefill(prompt, 3);

  CHECK_NEAR(max_abs_diff(la, la2), 0.0f, 1e-4f);
  CHECK_NEAR(max_abs_diff(la, lb), 0.0f, 1e-4f);
}

TEST(qwen35_registry_detection_and_guard) {
  auto reg = registered_architectures();
  bool found = false;
  for (const std::string& s : reg) if (s == "qwen3_5") found = true;
  CHECK(found);

  ModelInfo info = describe_model(dense_fixture());
  CHECK_EQ(info.architecture, std::string("qwen3_5"));
  CHECK_EQ(info.vocab_size, 64);
  CHECK_EQ(info.num_layers, 2);

  // An unported family must throw an actionable message.
  bool threw = false;
  try {
    (void)create_model(dense_fixture(), 64, false, 1, "qwenimage");
  } catch (const std::runtime_error& e) {
    threw = true;
    std::string msg = e.what();
    CHECK(msg.find("not ported") != std::string::npos || msg.find("未移植") != std::string::npos);
    CHECK(msg.find("qwen3_5") != std::string::npos);
  }
  CHECK(threw);
}

TEST(qwen35_moe_greedy_matches_golden) {
  Json g = load_golden(moe_golden());
  std::vector<int> prompt = int_array(g["prompt"]);
  std::vector<int> golden = int_array(g["tokens"]);

  Runner r(moe_fixture(), 64);
  std::vector<float> logits = r.prefill(prompt, 3);
  std::vector<int> out = r.decode(logits, static_cast<int>(prompt.size()),
                                  static_cast<int>(golden.size()));

  CHECK_EQ(out.size(), golden.size());
  for (size_t i = 0; i < golden.size(); ++i) {
    CHECK_EQ(out[i], golden[i]);
  }
}

TEST(qwen35_moe_chunked_vs_whole_prefill) {
  Json g = load_golden(moe_golden());
  std::vector<int> prompt = int_array(g["prompt"]);

  Runner whole(moe_fixture(), 64);
  Runner chunked(moe_fixture(), 64);

  std::vector<float> lw = whole.prefill(prompt, 1000);
  std::vector<float> lc = chunked.prefill(prompt, 3);

  CHECK_NEAR(max_abs_diff(lw, lc), 0.0f, 1e-4f);

  std::vector<int> ow = whole.decode(lw, static_cast<int>(prompt.size()), 30);
  std::vector<int> oc = chunked.decode(lc, static_cast<int>(prompt.size()), 30);
  CHECK_EQ(ow.size(), oc.size());
  for (size_t i = 0; i < ow.size(); ++i) CHECK_EQ(ow[i], oc[i]);
}

}  // namespace coffin
