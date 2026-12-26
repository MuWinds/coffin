// Coffin.cpp -- Qwen3.5 vision tower standalone tests.
//
// Drives the VisionTower directly (no engine / scheduler), comparing the C++
// fp32 forward against the Python reference embeddings produced by
// tests/python/gen_tiny_qwen35_vision.py.

#include "test_util.hpp"

#include "coffin/json.hpp"
#include "coffin/models/qwen35/qwen35_vision.hpp"
#include "coffin/weights.hpp"

#include <cmath>
#include <string>
#include <vector>

namespace coffin {
namespace {

std::string vision_fixture() {
#ifdef COFFIN_TEST_DIR
  return std::string(COFFIN_TEST_DIR) + "/fixtures/tiny_qwen35_vision";
#else
  return "../tests/fixtures/tiny_qwen35_vision";
#endif
}

std::string vision_golden() {
#ifdef COFFIN_TEST_DIR
  return std::string(COFFIN_TEST_DIR) + "/golden/tiny_qwen35_vision_golden.json";
#else
  return "../tests/golden/tiny_qwen35_vision_golden.json";
#endif
}

TEST(qwen35_vision_embeddings_match_golden) {
  Json g = Json::parse_file(vision_golden());
  Json cfg_doc = Json::parse_file(vision_fixture() + "/config.json");
  VisionConfig vc = VisionConfig::from_json(cfg_doc["vision_config"]);

  WeightStore store = load_weights(vision_fixture(), false, {"model.visual."});
  VisionTower tower(vc, store);

  std::vector<float> pixel_values;
  for (const Json& row : g["pixel_values"].items()) {
    for (const Json& v : row.items()) pixel_values.push_back(v.as_float());
  }
  std::vector<int> grid_thw;
  for (const Json& v : g["grid_thw"].items()) grid_thw.push_back(v.as_int());

  std::vector<float> emb = tower.forward(pixel_values, grid_thw);

  Json golden = g["embeddings"];
  const int n_rows = static_cast<int>(golden.items().size());
  CHECK_EQ(emb.size(), static_cast<size_t>(n_rows * vc.out_hidden_size));

  float max_diff = 0.0f;
  for (int r = 0; r < n_rows; ++r) {
    Json row = golden[r];
    for (int j = 0; j < vc.out_hidden_size; ++j) {
      max_diff = std::max(max_diff,
                          std::fabs(emb[r * vc.out_hidden_size + j] - row[j].as_float()));
    }
  }
  // Python reference runs fp32 CPU; the C++ tower is fp32. Tolerance is loose.
  CHECK_NEAR(max_diff, 0.0f, 2e-3f);
}

}  // namespace
}  // namespace coffin
