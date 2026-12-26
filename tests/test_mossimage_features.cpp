// Coffin.cpp -- MOSS-Image CLI/API 对齐回归：fake-text 确定性、
// cfg-reuse 默认值与 CPU 语义、no-vae 产物形状。
//
// 权重仍走 tiny fixture；这些用例不跑 tokenizer（fixture 不带 tokenizer.json），
// 文本条件直接由 encode() 或 fake_condition() 给出。

#include "test_util.hpp"

#include "../src/models/mossimage/mossimage_internal.hpp"

#include "coffin/json.hpp"
#include "coffin/models/mossimage/mossimage.hpp"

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

std::string golden_path() {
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

TEST(MossImageFakeCondition_Deterministic) {
  MossImagePipeline pipe(fixture_dir("mossimage_tiny"));

  const Tensor c1 = pipe.fake_condition(4, 16, 7);
  const Tensor c2 = pipe.fake_condition(4, 16, 7);
  CHECK_EQ(c1.shape().size(), static_cast<size_t>(2));
  CHECK_EQ(c1.shape()[0], 4);
  CHECK_EQ(c1.shape()[1], 16);
  // 同种子逐元素一致。
  CHECK_VEC_NEAR(c1.to_f32_vec(), c2.to_f32_vec(), 1e-6f);

  const Tensor c3 = pipe.fake_condition(4, 16, 99);
  bool differ = false;
  for (int64_t i = 0; i < c1.numel(); ++i) {
    if (std::fabs(c1.f32()[i] - c3.f32()[i]) > 1e-6f) { differ = true; break; }
  }
  CHECK(differ);

  // 正态 * 0.05 的样本不该出现离谱值。
  for (int64_t i = 0; i < c1.numel(); ++i) CHECK(std::fabs(c1.f32()[i]) < 0.5f);
}

TEST(MossImageCfgReuse_DefaultParity) {
  // Python 默认开启后段 CFG 复用；C++ Options 默认值必须对齐。
  MossImagePipelineOptions opt;
  CHECK_EQ(opt.cfg_reuse, true);

  const Json g = Json::parse_file(golden_path());
  const Json& p = g["pipeline"];
  MossImagePipeline pipe(fixture_dir("mossimage_tiny"));
  const std::vector<int> ids = {1, 2, 3, 4};
  const auto [ctx, nctx] = pipe.encode(ids, ids);
  const Tensor latent = Tensor::from_f32(f32_vec(p["latent"]), {1, 16, 2, 2});

  // CPU 端口不实现复用循环：开关只做 API 对齐，两种取值结果必须一致。
  const Tensor a = pipe.sample(ctx, nctx, 32, 32, 4, 3.0f, 22, 7, &latent, "euler", true, false);
  const Tensor b = pipe.sample(ctx, nctx, 32, 32, 4, 3.0f, 22, 7, &latent, "euler", false, false);
  CHECK_VEC_NEAR(a.to_f32_vec(), b.to_f32_vec(), 1e-6f);
}

TEST(MossImageNoVae_ReturnsLatentShape) {
  const Json g = Json::parse_file(golden_path());
  const Json& p = g["pipeline"];

  MossImagePipeline pipe(fixture_dir("mossimage_tiny"));
  const std::vector<int> ids = {1, 2, 3, 4};
  const auto [ctx, nctx] = pipe.encode(ids, ids);
  const Tensor latent = Tensor::from_f32(f32_vec(p["latent"]), {1, 16, 2, 2});

  // --no-vae 的产物是 latent（[1, ch, h, w]），不是解码图；decode() 仍是独立路径。
  const Tensor lat = pipe.sample(ctx, nctx, 32, 32, 4, 3.0f, 22, 7, &latent);
  CHECK_EQ(lat.shape().size(), static_cast<size_t>(4));
  CHECK_EQ(lat.shape()[0], 1);
  CHECK_EQ(lat.shape()[1], 16);

  const Tensor img = pipe.decode(lat);
  CHECK_EQ(img.shape()[0], 3);
}

}  // namespace
}  // namespace coffin
