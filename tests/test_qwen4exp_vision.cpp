// Coffin.cpp -- Qwen4-Exp vision tower standalone tests.
//
// Drives the VisionTower directly (no engine / scheduler), comparing the C++
// fp32 forward against the Python reference embeddings produced by
// tests/python/gen_tiny_qwen4exp_vision.py.

#include "test_util.hpp"

#include "coffin/json.hpp"
#include "coffin/models/qwen4exp/qwen4exp_vision.hpp"
#include "coffin/weights.hpp"

#include <cmath>
#include <string>
#include <vector>

namespace coffin {
namespace {

std::string vision_fixture() {
#ifdef COFFIN_TEST_DIR
  return std::string(COFFIN_TEST_DIR) + "/fixtures/tiny_qwen4exp_vision";
#else
  return "../tests/fixtures/tiny_qwen4exp_vision";
#endif
}

std::string vision_golden() {
#ifdef COFFIN_TEST_DIR
  return std::string(COFFIN_TEST_DIR) + "/golden/tiny_qwen4exp_vision_golden.json";
#else
  return "../tests/golden/tiny_qwen4exp_vision_golden.json";
#endif
}

TEST(qwen4exp_vision_embeddings_match_golden) {
  Json g = Json::parse_file(vision_golden());
  Json cfg_doc = Json::parse_file(vision_fixture() + "/config.json");
  q4exp::VisionConfig vc = q4exp::VisionConfig::from_json(cfg_doc["vision_config"]);

  WeightStore store = load_weights(vision_fixture(), false, {"model.visual."});
  q4exp::VisionTower tower(vc, store);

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
  // 形状先保证；嵌入数值与修正后的 Python 参考对齐（fp32 误差量级 1e-7）。
  CHECK_NEAR(max_diff, 0.0f, 1e-4f);
}

TEST(qwen4exp_vision_segments_and_geometry) {
  Json cfg_doc = Json::parse_file(vision_fixture() + "/config.json");
  q4exp::VisionConfig vc = q4exp::VisionConfig::from_json(cfg_doc["vision_config"]);

  // One attention segment per image frame.
  const std::vector<q4exp::VisionSegment> segs =
      q4exp::vision_segments({2, 4, 4, 1, 2, 4});
  CHECK_EQ(segs.size(), size_t(3));
  CHECK_EQ(segs[0].start, 0);
  CHECK_EQ(segs[0].end, 16);
  CHECK_EQ(segs[1].start, 16);
  CHECK_EQ(segs[1].end, 32);
  CHECK_EQ(segs[2].start, 32);
  CHECK_EQ(segs[2].end, 40);

  WeightStore store = load_weights(vision_fixture(), false, {"model.visual."});
  const Tensor& pe_t = store.tensor("model.visual.pos_embed.weight");
  const float* pe = pe_t.f32();
  const int H = vc.hidden_size;

  // 4x4 patch grid over a 4x4 position table: align_corners resampling is the
  // identity, so tokens must read the table in merge-block order.
  std::vector<float> pos;
  q4exp::vision_position_embedding(vc, {1, 4, 4}, pe, pos);
  CHECK_EQ(pos.size(), static_cast<size_t>(16 * H));
  for (int tok = 0; tok < 16; ++tok) {
    const int br = tok / 8, rem = tok % 8;
    const int bc = rem / 4, intra = rem % 4;
    const int row = br * 2 + intra / 2;
    const int col = bc * 2 + intra % 2;
    for (int j = 0; j < H; ++j) {
      CHECK_NEAR(pos[tok * H + j], pe[(row * 4 + col) * H + j], 1e-6f);
    }
  }

  // Axial RoPE layout [ch | cw | ch | cw], quarter = head_dim / 4.
  std::vector<float> cos_t, sin_t;
  q4exp::vision_rope_tables(vc, {1, 4, 4}, cos_t, sin_t);
  CHECK_EQ(cos_t.size(), static_cast<size_t>(16 * vc.head_dim));
  CHECK_EQ(sin_t.size(), static_cast<size_t>(16 * vc.head_dim));
  const int hd = vc.head_dim;
  const int q = hd / 4;
  // Token 2 in merge-block order is patch (row=1, col=0).
  const int base = 2 * hd;
  for (int j = 0; j < q; ++j) {
    const float inv = static_cast<float>(1.0 / std::pow(10000.0, static_cast<double>(j) / q));
    const float ch = std::cos(1.0f * inv);
    const float sh = std::sin(1.0f * inv);
    CHECK_NEAR(cos_t[base + j], ch, 1e-5f);
    CHECK_NEAR(sin_t[base + j], sh, 1e-5f);
    CHECK_NEAR(cos_t[base + q + j], 1.0f, 1e-5f);
    CHECK_NEAR(sin_t[base + q + j], 0.0f, 1e-5f);
    CHECK_NEAR(cos_t[base + 2 * q + j], ch, 1e-5f);
    CHECK_NEAR(sin_t[base + 2 * q + j], sh, 1e-5f);
    CHECK_NEAR(cos_t[base + 3 * q + j], 1.0f, 1e-5f);
    CHECK_NEAR(sin_t[base + 3 * q + j], 0.0f, 1e-5f);
  }
}

TEST(qwen4exp_vision_flattens_5d_patch_weight) {
  Json cfg_doc = Json::parse_file(vision_fixture() + "/config.json");
  q4exp::VisionConfig vc = q4exp::VisionConfig::from_json(cfg_doc["vision_config"]);
  WeightStore src = load_weights(vision_fixture(), false, {"model.visual."});
  q4exp::VisionTower ref(vc, src);

  // Real HF checkpoints store the patch Conv3d weight as [out, C, T, P, P];
  // VisionTower must flatten it to [out, C*T*P*P] like the q4pack loader.
  WeightStore flat;
  for (const std::string& k : src.keys()) {
    const Tensor& t = src.tensor(k);
    if (k == "model.visual.patch_embed.proj.weight")
      flat.put_dense(k, t.view({t.shape()[0], 3, 1, 4, 4}));
    else
      flat.put_dense(k, t);
  }
  q4exp::VisionTower tower(vc, std::move(flat));

  std::vector<float> pv(16 * vc.patch_dim);
  for (size_t i = 0; i < pv.size(); ++i)
    pv[i] = static_cast<float>((static_cast<int>(i) % 11) - 5) * 0.03f;
  const std::vector<int> grid = {1, 4, 4};
  const std::vector<float> a = ref.forward(pv, grid);
  const std::vector<float> b = tower.forward(pv, grid);
  CHECK_EQ(a.size(), b.size());
  for (size_t i = 0; i < a.size(); ++i) CHECK_NEAR(b[i], a[i], 1e-6f);
}

TEST(qwen4exp_vision_geometry_and_determinism) {
  Json cfg_doc = Json::parse_file(vision_fixture() + "/config.json");
  q4exp::VisionConfig vc = q4exp::VisionConfig::from_json(cfg_doc["vision_config"]);

  CHECK_EQ(vc.head_dim, vc.hidden_size / vc.num_heads);
  CHECK_EQ(vc.merge_unit, vc.spatial_merge_size * vc.spatial_merge_size);
  CHECK_EQ(vc.spatial_rotary_dim, vc.head_dim / 2);
  CHECK_EQ(vc.patch_dim,
           vc.in_channels * vc.temporal_patch_size * vc.patch_size * vc.patch_size);

  WeightStore store = load_weights(vision_fixture(), false, {"model.visual."});
  q4exp::VisionTower tower(vc, store);

  std::vector<float> pixel_values;
  for (int i = 0; i < 16 * vc.patch_dim; ++i)
    pixel_values.push_back(static_cast<float>((i % 7) - 3) * 0.01f);
  const std::vector<int> grid_thw = {1, 4, 4};

  const std::vector<float> a = tower.forward(pixel_values, grid_thw);
  const std::vector<float> b = tower.forward(pixel_values, grid_thw);

  // 16 patches / merge_unit(4) -> 4 output tokens, width out_hidden_size.
  CHECK_EQ(a.size(), static_cast<size_t>(4 * vc.out_hidden_size));
  CHECK_EQ(a.size(), b.size());
  for (size_t i = 0; i < a.size(); ++i) CHECK_NEAR(a[i], b[i], 1e-6f);
}

}  // namespace
}  // namespace coffin
