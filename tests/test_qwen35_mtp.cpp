// Coffin.cpp -- Qwen3.5 MTP draft head model-side tests.
//
// Drives Qwen35::mtp_step directly (no engine / speculative scheduler),
// comparing the one-step draft logits against the Python reference golden.

#include "test_util.hpp"

#include "coffin/json.hpp"
#include "coffin/models/qwen35/qwen35.hpp"

#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace coffin {
namespace {

std::string mtp_fixture() {
#ifdef COFFIN_TEST_DIR
  return std::string(COFFIN_TEST_DIR) + "/fixtures/tiny_qwen35_mtp";
#else
  return "../tests/fixtures/tiny_qwen35_mtp";
#endif
}

std::string mtp_golden() {
#ifdef COFFIN_TEST_DIR
  return std::string(COFFIN_TEST_DIR) + "/golden/tiny_qwen35_mtp_golden.json";
#else
  return "../tests/golden/tiny_qwen35_mtp_golden.json";
#endif
}

std::string dense_fixture() {
#ifdef COFFIN_TEST_DIR
  return std::string(COFFIN_TEST_DIR) + "/fixtures/tiny_qwen35";
#else
  return "../tests/fixtures/tiny_qwen35";
#endif
}

TEST(qwen35_mtp_step_matches_golden) {
  Qwen35 model(mtp_fixture(), 64, false, 1);
  CHECK(model.has_mtp());
  model.enable_paging(16, 8, 1);

  Json g = Json::parse_file(mtp_golden());
  std::vector<float> h_prev;
  for (const Json& v : g["h_prev"].items()) h_prev.push_back(v.as_float());
  const int tok = g["tok"].as_int();
  const int pos = g["pos"].as_int();

  auto [h, logits] = model.mtp_step(h_prev, tok, pos);

  Json golden = g["logits"];
  CHECK_EQ(logits.size(), golden.items().size());
  float max_diff = 0.0f;
  int argmax_cxx = 0, argmax_py = 0;
  for (size_t j = 0; j < logits.size(); ++j) {
    max_diff = std::max(max_diff, std::fabs(logits[j] - golden[j].as_float()));
    if (logits[j] > logits[argmax_cxx]) argmax_cxx = static_cast<int>(j);
    if (golden[j].as_float() > golden[argmax_py].as_float()) argmax_py = static_cast<int>(j);
  }
  CHECK_EQ(argmax_cxx, argmax_py);
  CHECK_NEAR(max_diff, 0.0f, 1.5e-2f);
}

TEST(qwen35_dense_checkpoint_has_no_mtp) {
  Qwen35 model(dense_fixture(), 64, false, 1);
  CHECK(!model.has_mtp());
}

}  // namespace
}  // namespace coffin
