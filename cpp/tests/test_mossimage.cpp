// Coffin.cpp -- MOSS-Image tiny-fixture tests.
//
// Fixtures + golden are produced by tests/python/gen_mossimage_golden.py:
//   tests/fixtures/mossimage_tiny/{text_encoder,transformer,vae}/
//   tests/golden/mossimage_tiny_golden.json
//
// Coverage:
//   * Scheduler: V2 nearest-grid sigmas / timesteps against the reference.
//   * TextTower / DiT / VAE: tiny random-config forward, output vector match.
//   * Pipeline: tiny end-to-end smoke (shape / range / determinism / PNG
//     round-trip decode).

#include "test_util.hpp"

#include "../src/models/mossimage/mossimage_internal.hpp"

#include "coffin/json.hpp"
#include "coffin/models/mossimage/mossimage.hpp"

#include <cmath>
#include <cstdio>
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

std::vector<int> i32_vec(const Json& j) {
  std::vector<int> out;
  out.reserve(j.size());
  for (const auto& v : j.items()) out.push_back(v.as_int(0));
  return out;
}

TEST(MossImageScheduler_GridAndTimesteps) {
  const Json g = Json::parse_file(golden_path());
  const Json& s = g["scheduler"];

  MossImageScheduler sch(1000, 5.0, 1.0, "euler");
  const std::vector<float>& timesteps = sch.set_timesteps(8);

  CHECK_VEC_NEAR(sch.sigmas(), f32_vec(s["sigmas"]), 1e-5f);
  CHECK_VEC_NEAR(timesteps, f32_vec(s["timesteps"]), 1e-3f);

  // Euler step: x + h*v on a known vector.
  std::vector<float> x = {1.0f, 2.0f, 3.0f};
  std::vector<float> v = {0.5f, -0.5f, 1.0f};
  const std::vector<float> next = sch.step(v, 0, x, nullptr);
  const float h = sch.sigmas()[1] - sch.sigmas()[0];
  CHECK_NEAR(next[0], x[0] + h * v[0], 1e-6f);
  CHECK_NEAR(next[1], x[1] + h * v[1], 1e-6f);
  CHECK_NEAR(next[2], x[2] + h * v[2], 1e-6f);
}

TEST(MossImageTextTower_TinyForward) {
  const Json g = Json::parse_file(golden_path());
  const Json& t = g["text"];

  MossImageTextTower tower(fixture_dir("mossimage_tiny/text_encoder"));
  const std::vector<int> ids = i32_vec(t["ids"]);
  const Tensor out = tower.forward(ids);

  CHECK_EQ(out.shape()[0], static_cast<int64_t>(ids.size()));
  CHECK_VEC_NEAR(out.to_f32_vec(), f32_vec(t["out"]), 2e-3f);
}

TEST(MossImageDit_TinyForward) {
  const Json g = Json::parse_file(golden_path());
  const Json& d = g["dit"];

  MossImageDit dit(fixture_dir("mossimage_tiny/transformer"));
  const Tensor latent = Tensor::from_f32(f32_vec(d["latent"]), {1, 16, 2, 2});
  const Tensor ctx = Tensor::from_f32(f32_vec(d["ctx"]), {4, 16});
  const float sigma = d["sigma"].as_float();

  const Tensor out = dit.forward(latent, sigma, ctx);
  CHECK_EQ(out.shape()[1], 16);
  CHECK_VEC_NEAR(out.to_f32_vec(), f32_vec(d["out"]), 2e-3f);
}

TEST(MossImageVae_TinyDecode) {
  const Json g = Json::parse_file(golden_path());
  const Json& v = g["vae"];

  MossImageVae vae(fixture_dir("mossimage_tiny/vae"));
  const Tensor z = Tensor::from_f32(f32_vec(v["z"]), {1, 16, 2, 2});
  const Tensor denormed = vae.denorm(z);
  const Tensor unp = MossImageVae::unpatch(denormed);
  const Tensor out = vae.decode(unp);

  CHECK_EQ(out.shape()[1], 3);
  CHECK_VEC_NEAR(out.to_f32_vec(), f32_vec(v["out"]), 2e-3f);
}

TEST(MossImagePipeline_TinyEndToEnd) {
  const Json g = Json::parse_file(golden_path());
  const Json& p = g["pipeline"];

  MossImagePipeline pipe(fixture_dir("mossimage_tiny"));
  const std::vector<int> ids = {1, 2, 3, 4};
  const auto [ctx, nctx] = pipe.encode(ids, ids);

  const int height = p["height"].as_int();
  const int width = p["width"].as_int();
  const int steps = p["steps"].as_int();
  const float guidance = p["guidance"].as_float();

  const Tensor latent = Tensor::from_f32(f32_vec(p["latent"]), {1, 16, 2, 2});
  const Tensor lat = pipe.sample(ctx, nctx, height, width, steps, guidance, 22, 7, &latent);
  CHECK_EQ(lat.shape()[1], 16);
  CHECK_VEC_NEAR(lat.to_f32_vec(), f32_vec(p["latent_out"]), 2e-3f);

  // Determinism: same fixed latent -> identical result.
  const Tensor lat2 = pipe.sample(ctx, nctx, height, width, steps, guidance, 22, 7, &latent);
  CHECK_VEC_NEAR(lat2.to_f32_vec(), lat.to_f32_vec(), 1e-6f);

  const Tensor img = pipe.decode(lat);
  CHECK_EQ(img.shape()[0], 3);
  CHECK_EQ(img.shape()[1], static_cast<int64_t>(p["image_shape"][1].as_int()));
  CHECK_EQ(img.shape()[2], static_cast<int64_t>(p["image_shape"][2].as_int()));
  for (int64_t i = 0; i < img.numel(); ++i) {
    CHECK(img.f32()[i] >= -2.0f && img.f32()[i] <= 2.0f);
  }

  const Tensor hwc = image_to_uint8_hwc(img);
  const std::vector<int> expected = i32_vec(p["image_u8"]);
  CHECK_EQ(hwc.numel(), static_cast<int64_t>(expected.size()));
  for (int64_t i = 0; i < hwc.numel(); ++i) {
    CHECK_EQ(static_cast<int>(hwc.u8()[i]), expected[static_cast<size_t>(i)]);
  }

  // PNG round-trip: encode, read back, pixels match.
  const std::string png_path = (test::test_tmp_path("mossimage") / "smoke.png").string();
  CHECK(write_png(png_path, hwc));
  const Tensor back = read_png(png_path);
  CHECK_EQ(back.numel(), hwc.numel());
  for (int64_t i = 0; i < back.numel(); ++i) {
    CHECK_EQ(static_cast<int>(back.u8()[i]), static_cast<int>(hwc.u8()[i]));
  }
  std::remove(png_path.c_str());

  pipe.close();
}

TEST(MossImageText_ZeroCenteredGain) {
  // 零中心归一化：装载的原始 w 要按 1 + w 乘；plain 分支则直接乘 w，两者不能混用。
  const int64_t cols = 4;
  const std::vector<float> x = {0.5f, -1.0f, 0.25f, 2.0f};
  const std::vector<float> w = {0.1f, -0.2f, 0.05f, 0.0f};
  double s = 0.0;
  for (const float v : x) s += v * v;
  const float inv = 1.0f / std::sqrt(static_cast<float>(s) / static_cast<float>(cols) + 1e-6f);

  Tensor wt = Tensor::from_f32(w, {cols});
  mossimage::RmsGain gain = mossimage::RmsGain::zero_centered(wt);
  std::vector<float> out(cols);
  gain.apply(x.data(), 1, out.data());
  for (int64_t i = 0; i < cols; ++i)
    CHECK_NEAR(out[i], x[i] * inv * (1.0f + w[i]), 1e-5f);

  Tensor wt2 = Tensor::from_f32(w, {cols});
  mossimage::RmsGain plain = mossimage::RmsGain::plain(wt2);
  std::vector<float> plain_out(cols);
  plain.apply(x.data(), 1, plain_out.data());
  for (int64_t i = 0; i < cols; ++i)
    CHECK_NEAR(plain_out[i], x[i] * inv * w[i], 1e-5f);
}

TEST(MossImageVae_DenormBroadcast) {
  // 4C 通道的 latent 反白化时，BN 参数按基通道长度广播：通道 c 复用 c % C' 的 mean/var。
  const int64_t cp = 2;
  const int64_t C = 4 * cp;
  const int64_t HW = 3;
  const std::vector<float> mean = {0.5f, -0.25f};
  const std::vector<float> var = {1.0f, 0.25f};
  std::vector<float> z(static_cast<size_t>(C) * HW);
  for (size_t i = 0; i < z.size(); ++i) z[i] = static_cast<float>(i % 5) - 2.0f;
  std::vector<float> out(static_cast<size_t>(C) * HW);
  mossimage::denorm_bn(z.data(), C, HW, mean, var, out.data());
  for (int64_t c = 0; c < C; ++c) {
    const int64_t b = c % cp;
    const float scale = std::sqrt(var[b] + 1e-4f);
    for (int64_t i = 0; i < HW; ++i)
      CHECK_NEAR(out[c * HW + i], z[c * HW + i] * scale + mean[b], 1e-5f);
  }
}

}  // namespace
}  // namespace coffin
