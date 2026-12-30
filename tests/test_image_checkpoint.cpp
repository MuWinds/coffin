// Coffin.cpp -- image-model checkpoint loading + sampler / skip-layer tests.
//
// Unlike test_qwenimage.cpp / test_mossimage.cpp these tests do not rely on a
// committed golden vector. They cover:
//   * HF-style multi-shard safetensors discovery via ``model.safetensors.index.json``;
//   * loose multi-shard glob fallback;
//   * ``model.``-prefix alias resolution;
//   * MOSS DiT skip-layer actually bypassing a block;
//   * the ``multistep2`` second-order ODE step formula;
//   * Qwen-Image negative-prompt / CFG sampler path.

#include "test_util.hpp"

#include "coffin/json.hpp"
#include "coffin/models/mossimage/mossimage.hpp"
#include "coffin/models/qwenimage/qwenimage.hpp"
#include "coffin/safetensors.hpp"
#include "coffin/weights.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace coffin {
namespace {

namespace fs = std::filesystem;

std::string fixture_dir(const std::string& sub) {
#ifdef COFFIN_TEST_DIR
  return std::string(COFFIN_TEST_DIR) + "/fixtures/" + sub;
#else
  return "../tests/fixtures/" + sub;
#endif
}

std::string moss_golden_path() {
#ifdef COFFIN_TEST_DIR
  return std::string(COFFIN_TEST_DIR) + "/golden/mossimage_tiny_golden.json";
#else
  return "../tests/golden/mossimage_tiny_golden.json";
#endif
}

std::vector<float> f32_vec(const Json& j) {
  std::vector<float> out;
  out.reserve(j.size());
  for (const auto& v : j.items()) out.push_back(v.as_float(0.0f));
  return out;
}

// Write a synthetic shard holding the named f32 tensors.
void write_shard(const fs::path& path,
                 const std::vector<std::pair<std::string, std::vector<float>>>& tensors) {
  SafeTensorsWriter writer;
  for (const auto& [name, data] : tensors) {
    Tensor t = Tensor::from_f32(data, {static_cast<int64_t>(data.size())});
    writer.add(name, t);
  }
  writer.write(path.string());
}

void write_index(const fs::path& dir, const Json& weight_map) {
  Json root = Json::object();
  root["weight_map"] = weight_map;
  std::ofstream out((dir / "model.safetensors.index.json").string());
  out << root.dump(-1);
}

TEST(image_checkpoint_index_json_finds_all_shards) {
  const fs::path dir = test::test_tmp_path("img-idx");
  write_shard(dir / "model-00001-of-00002.safetensors",
              {{"alpha.weight", {1.0f, 2.0f, 3.0f, 4.0f}},
               {"alpha.bias", {0.5f, -0.5f}}});
  write_shard(dir / "model-00002-of-00002.safetensors",
              {{"beta.weight", {5.0f, 6.0f, 7.0f}}});

  Json wmap = Json::object();
  wmap["alpha.weight"] = "model-00001-of-00002.safetensors";
  wmap["alpha.bias"] = "model-00001-of-00002.safetensors";
  wmap["beta.weight"] = "model-00002-of-00002.safetensors";
  write_index(dir, wmap);

  // The index alone must be enough to enumerate the shards (glob is a fallback).
  const std::vector<std::string> shards = list_safetensors(dir.string());
  CHECK_EQ(shards.size(), static_cast<size_t>(2));

  WeightStore ws = load_weights(dir.string(), false);
  CHECK(ws.has("alpha.weight"));
  CHECK(ws.has("alpha.bias"));
  CHECK(ws.has("beta.weight"));

  const Tensor& a = ws.dense("alpha.weight");
  CHECK_EQ(a.numel(), static_cast<int64_t>(4));
  CHECK_NEAR(a.f32()[0], 1.0f, 1e-6f);
  CHECK_NEAR(a.f32()[3], 4.0f, 1e-6f);
  const Tensor& b = ws.dense("beta.weight");
  CHECK_NEAR(b.f32()[2], 7.0f, 1e-6f);
}

TEST(image_checkpoint_loose_two_shards_glob) {
  const fs::path dir = test::test_tmp_path("img-loose");
  write_shard(dir / "model-00001-of-00002.safetensors",
              {{"left.weight", {1.0f, 2.0f}}});
  write_shard(dir / "model-00002-of-00002.safetensors",
              {{"right.weight", {3.0f, 4.0f}}});

  // No index.json: the loose-glob path must still merge both shards.
  WeightStore ws = load_weights(dir.string(), false);
  CHECK(ws.has("left.weight"));
  CHECK(ws.has("right.weight"));
  CHECK_NEAR(ws.dense("left.weight").f32()[1], 2.0f, 1e-6f);
  CHECK_NEAR(ws.dense("right.weight").f32()[0], 3.0f, 1e-6f);
}

TEST(image_checkpoint_real_fixture_split_into_shards) {
  // 把既有 MOSS transformer tiny 权重拆成两个分片 + index.json，验证加载侧
  // 合并分片后键集合与逐元素数值和单分片一致。
  WeightStore src = load_weights(fixture_dir("mossimage_tiny/transformer"), false);
  const std::vector<std::string> keys = src.keys();
  CHECK(!keys.empty());

  const fs::path dir = test::test_tmp_path("img-split");
  SafeTensorsWriter w1, w2;
  Json wmap = Json::object();
  for (size_t i = 0; i < keys.size(); ++i) {
    const Tensor& t = src.dense(keys[i]);
    const bool first = i % 2 == 0;
    (first ? w1 : w2).add(keys[i], t);
    wmap[keys[i]] = first ? "model-00001-of-00002.safetensors"
                           : "model-00002-of-00002.safetensors";
  }
  w1.write((dir / "model-00001-of-00002.safetensors").string());
  w2.write((dir / "model-00002-of-00002.safetensors").string());
  write_index(dir, wmap);

  WeightStore dst = load_weights(dir.string(), false);
  CHECK_EQ(dst.keys().size(), keys.size());
  for (const std::string& k : keys) {
    CHECK(dst.has(k));
    const Tensor& a = src.dense(k);
    const Tensor& b = dst.dense(k);
    CHECK_EQ(a.numel(), b.numel());
    for (int64_t e = 0; e < a.numel(); ++e)
      CHECK_NEAR(a.f32()[e], b.f32()[e], 1e-6f);
  }
}

TEST(image_checkpoint_model_prefix_alias) {
  const fs::path dir = test::test_tmp_path("img-alias");
  write_shard(dir / "model.safetensors",
              {{"model.encoder.q.weight", {0.25f, -0.25f}}});

  WeightStore ws = load_weights(dir.string(), false);
  CHECK(!ws.has("encoder.q.weight"));  // literal name absent
  const Tensor* d = ws.find_dense_alias("encoder.q.weight");
  CHECK(d != nullptr);
  CHECK_NEAR(d->f32()[0], 0.25f, 1e-6f);
  // The direct dense() lookup goes through the same alias resolver.
  CHECK_NEAR(ws.dense("encoder.q.weight").f32()[1], -0.25f, 1e-6f);
}

TEST(mossimage_skip_layer_bypasses_block) {
  const Json g = Json::parse_file(moss_golden_path());
  const Json& d = g["dit"];

  MossImageDit dit(fixture_dir("mossimage_tiny/transformer"));
  const Tensor latent = Tensor::from_f32(f32_vec(d["latent"]), {1, 16, 2, 2});
  const Tensor ctx = Tensor::from_f32(f32_vec(d["ctx"]), {4, 16});
  const float sigma = d["sigma"].as_float();

  const Tensor full = dit.forward(latent, sigma, ctx, {});
  const Tensor skip0 = dit.forward(latent, sigma, ctx, {0});

  // Skipping the first block must change the velocity field: a no-op skip would
  // reproduce the full forward to within fp32 noise.
  double max_diff = 0.0;
  const std::vector<float>& fa = full.to_f32_vec();
  const std::vector<float>& sa = skip0.to_f32_vec();
  CHECK_EQ(fa.size(), sa.size());
  for (size_t i = 0; i < fa.size(); ++i)
    max_diff = std::max(max_diff, static_cast<double>(std::fabs(fa[i] - sa[i])));
  CHECK(max_diff > 1e-5);

  // An empty skip list reproduces the full forward deterministically.
  const Tensor full2 = dit.forward(latent, sigma, ctx, {});
  CHECK_VEC_NEAR(full2.to_f32_vec(), fa, 1e-6f);
}

TEST(mossimage_multistep2_second_order_step) {
  MossImageScheduler sch(1000, 5.0, 1.0, "multistep2");
  sch.set_timesteps(4);
  const std::vector<float>& sigmas = sch.sigmas();

  const std::vector<float> x = {1.0f, 2.0f, 3.0f};
  const std::vector<float> v1 = {0.1f, -0.1f, 0.2f};
  const std::vector<float> v0 = {0.2f, -0.2f, 0.1f};

  // First step has no previous velocity -> Euler fallback.
  const std::vector<float> first = sch.step(v1, 0, x, nullptr);
  const float h0 = sigmas[1] - sigmas[0];
  CHECK_NEAR(first[0], x[0] + h0 * v1[0], 1e-6f);

  // Second step: second-order extrapolation of the velocity over two steps.
  const std::vector<float> next = sch.step(v1, 1, x, &v0);
  const float h = sigmas[2] - sigmas[1];
  const float hp = sigmas[1] - sigmas[0];
  const float coef = (h * h) / (2.0f * hp);
  for (size_t i = 0; i < x.size(); ++i) {
    const float expected = x[i] + h * v1[i] + coef * (v1[i] - v0[i]);
    CHECK_NEAR(next[i], expected, 1e-6f);
  }

  // Euler would ignore v0; the multistep2 correction must move the result.
  MossImageScheduler euler(1000, 5.0, 1.0, "euler");
  euler.set_timesteps(4);
  const std::vector<float> eul = euler.step(v1, 1, x, &v0);
  double diff = 0.0;
  for (size_t i = 0; i < x.size(); ++i)
    diff = std::max(diff, static_cast<double>(std::fabs(next[i] - eul[i])));
  CHECK(diff > 1e-6);
}

TEST(qwenimage_cfg_negative_prompt_runs) {
  using namespace coffin::qwenimage;

  Pipeline pipe(fixture_dir("qwenimage_tiny"));

  PipelineParams plain;
  plain.height = 32;
  plain.width = 32;
  plain.steps = 2;
  plain.seed = 7;
  plain.guidance = 1.0f;

  PipelineParams guided = plain;
  guided.guidance = 3.0f;
  guided.negative_prompt = "blurry, low quality";

  const ImageData a = pipe.t2i("a cat sitting", plain);
  const ImageData b = pipe.t2i("a cat sitting", guided);

  CHECK_EQ(a.width, plain.width);
  CHECK_EQ(a.height, plain.height);
  CHECK_EQ(b.width, guided.width);
  CHECK_EQ(b.height, guided.height);

  // Both branches produce a non-flat image; CFG changes the sampled output.
  int nonzero_a = 0, nonzero_b = 0;
  for (uint8_t p : a.pixels) if (p != 0) ++nonzero_a;
  for (uint8_t p : b.pixels) if (p != 0) ++nonzero_b;
  CHECK(nonzero_a > static_cast<int>(a.pixels.size() / 4));
  CHECK(nonzero_b > static_cast<int>(b.pixels.size() / 4));

  // Determinism: two guided runs with the same seed reproduce exactly.
  const ImageData b2 = pipe.t2i("a cat sitting", guided);
  CHECK_VEC_NEAR(b.pixels, b2.pixels, 0.0f);
}

}  // namespace
}  // namespace coffin
