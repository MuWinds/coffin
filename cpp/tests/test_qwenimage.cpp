// Qwen-Image-2.1 port tests: scheduler / VAE / DiT / text encoder / pipeline smoke.
//
// Fixture weights + golden are produced by tests/python/gen_qwenimage_golden.py.

#include "test_util.hpp"

#include "coffin/json.hpp"
#include "coffin/models/qwenimage/qwenimage.hpp"

#include "../src/models/qwenimage/qwenimage_internal.hpp"

#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

namespace coffin {
namespace {

using namespace coffin::qwenimage;

std::string fixture_dir(const std::string& sub) {
#ifdef COFFIN_TEST_DIR
  return std::string(COFFIN_TEST_DIR) + "/fixtures/" + sub;
#else
  return "../tests/fixtures/" + sub;
#endif
}

std::string golden_path() {
#ifdef COFFIN_TEST_DIR
  return std::string(COFFIN_TEST_DIR) + "/golden/qwenimage_tiny_golden.json";
#else
  return "../tests/golden/qwenimage_tiny_golden.json";
#endif
}

std::vector<float> float_array(const Json& j) {
  std::vector<float> out;
  for (const Json& v : j.items()) out.push_back(static_cast<float>(v.as_number()));
  return out;
}

std::vector<int32_t> int_array(const Json& j) {
  std::vector<int32_t> out;
  for (const Json& v : j.items()) out.push_back(static_cast<int32_t>(v.as_int()));
  return out;
}

Json load_golden() { return Json::parse_file(golden_path()); }

TensorF make_tensor(const std::vector<float>& data, std::vector<int64_t> shape) {
  TensorF t;
  t.shape = std::move(shape);
  t.data = data;
  return t;
}

TEST(qwenimage_scheduler_matches_golden) {
  Json g = load_golden();
  Json s = g["scheduler"];
  Scheduler sched(1000, 0.02f, 256.0f, 8192.0f, 0.5f, 0.9f);
  sched.set_timesteps(s.get_int("steps", 3), s.get_int("seq_len", 16));

  CHECK_VEC_NEAR(sched.timesteps(), float_array(s["timesteps"]), 1e-3f);
  CHECK_VEC_NEAR(sched.sigmas(), float_array(s["sigmas"]), 1e-3f);
}

TEST(qwenimage_vae_matches_golden) {
  Json g = load_golden();
  Json v = g["vae"];
  Vae vae(fixture_dir("qwenimage_tiny") + "/vae");

  TensorF pixels = make_tensor(float_array(v["pixels"]), {4, 32, 32});
  TensorF lat = vae.encode(pixels);
  CHECK_VEC_NEAR(lat.data, float_array(v["latents"]), 1e-3f);

  TensorF dec = vae.decode(lat, true);
  CHECK_VEC_NEAR(dec.data, float_array(v["decoded"]), 1e-3f);
}

TEST(qwenimage_dit_matches_golden) {
  Json g = load_golden();
  Json d = g["dit"];
  Dit dit(fixture_dir("qwenimage_tiny") + "/transformer");

  TensorF x = make_tensor(float_array(d["x"]), {4, 4});
  TensorF ctx = make_tensor(float_array(d["ctx"]), {4, 8});
  std::vector<char> mask = {0, 0, 0, 0};
  DitPlan plan({{1, 2, 2}}, mask, 4, 10000.0f);

  TensorF out = dit.forward(x, ctx, static_cast<float>(d["t"].as_number()), plan);
  CHECK_VEC_NEAR(out.data, float_array(d["out"]), 1e-3f);
}

TEST(qwenimage_dit_plan_packs_target_when_s_vlm_small) {
  // Text-only prompts have s_vlm far smaller than n_tgt. Rows appended past
  // s_vlm must expand into the packed target slots (4 per row), otherwise
  // prefix = seq - n_tgt goes negative and corrupts bound/qcausal.
  std::vector<char> mask = {0, 0};
  DitPlan plan({{1, 4, 4}}, mask, 2, 10000.0f);
  CHECK_EQ(plan.n, 16);
  CHECK_EQ(plan.n_tgt, 16);
  CHECK_EQ(plan.seq, 18);
  CHECK_EQ(plan.prefix, 2);
  CHECK_EQ(plan.idx.size(), size_t(18));
  CHECK_EQ(plan.idx[0], 0);
  CHECK_EQ(plan.idx[1], 1);
  CHECK_EQ(plan.idx[2], 2);
  CHECK_EQ(plan.idx[17], 17);
  CHECK_EQ(plan.bound[0], 2);
  CHECK_EQ(plan.bound[1], 2);
  for (int i = 2; i < plan.seq; ++i) {
    CHECK_EQ(plan.bound[i], plan.seq);
    CHECK_EQ(plan.qcausal[i], 0);
  }
}

TEST(qwenimage_gemm_tiled_matches_serial_reference) {
  // 守的不变量：分块 OpenMP 路径（未开 OpenMP 时为串行回退）每个输出的 k
  // 累加顺序与串行参考一致，不允许跨线程归约重排引入数值差。
  const int64_t m = 5, n = 6, k = 7;
  std::vector<float> a(m * k), w(n * k), b(k * n);
  for (int64_t i = 0; i < m; ++i)
    for (int64_t p = 0; p < k; ++p)
      a[i * k + p] = static_cast<float>(((i * 13 + p * 7) % 11) - 5) * 0.1f;
  for (int64_t j = 0; j < n; ++j)
    for (int64_t p = 0; p < k; ++p)
      w[j * k + p] = static_cast<float>(((j * 11 + p * 5) % 13) - 6) * 0.1f;
  for (int64_t p = 0; p < k; ++p)
    for (int64_t j = 0; j < n; ++j)
      b[p * n + j] = static_cast<float>(((p * 17 + j * 3) % 10) - 5) * 0.1f;

  std::vector<float> nt(m * n), nn(m * n);
  gemm_nt(a.data(), w.data(), nt.data(), m, n, k);
  gemm_nn(a.data(), b.data(), nn.data(), m, n, k);

  for (int64_t i = 0; i < m; ++i) {
    for (int64_t j = 0; j < n; ++j) {
      float ref_nt = 0.0f, ref_nn = 0.0f;
      for (int64_t p = 0; p < k; ++p) {
        ref_nt += a[i * k + p] * w[j * k + p];
        ref_nn += a[i * k + p] * b[p * n + j];
      }
      CHECK_NEAR(nt[i * n + j], ref_nt, 1e-6f);
      CHECK_NEAR(nn[i * n + j], ref_nn, 1e-6f);
    }
  }
}

TEST(qwenimage_dit_residual_gate_target_keeps_base) {
  // 守的不变量：目标段残差必须在基础门之上再叠 delta 门；回退成只叠 delta
  // 门（旧实现）时，下面的期望值对不上。
  const int64_t rows = 3, dim = 2, prefix = 1;
  std::vector<float> x = {1, 2, 3, 4, 5, 6};
  const std::vector<float> y = {0.5f, 1.0f, 1.0f, 0.5f, 0.2f, 0.4f};
  const std::vector<float> base = {0.3f, 0.7f};
  const std::vector<float> delta = {0.2f, -0.1f};

  residual_gate_add(x.data(), y.data(), base.data(), delta.data(), rows, dim, prefix);

  // 前缀段：x + base*y。
  CHECK_NEAR(x[0], 1.0f + 0.3f * 0.5f, 1e-6f);
  CHECK_NEAR(x[1], 2.0f + 0.7f * 1.0f, 1e-6f);
  // 目标段：x + (base+delta)*y。
  CHECK_NEAR(x[2], 3.0f + (0.3f + 0.2f) * 1.0f, 1e-6f);
  CHECK_NEAR(x[3], 4.0f + (0.7f - 0.1f) * 0.5f, 1e-6f);
  CHECK_NEAR(x[4], 5.0f + (0.3f + 0.2f) * 0.2f, 1e-6f);
  CHECK_NEAR(x[5], 6.0f + (0.7f - 0.1f) * 0.4f, 1e-6f);
}

TEST(qwenimage_dit_target_segment_keeps_base_gate) {
  // 守的不变量：目标段残差必须带基础门（gate[0]+gate[1]、gate[2]+gate[3]），
  // 不能只叠 delta 门。golden 由修正后的参考公式生成；一旦回退成旧实现
  // （目标段漏基础门），目标行输出就会偏离这里的参考值。
  Json g = load_golden();
  Json d = g["dit"];
  Dit dit(fixture_dir("qwenimage_tiny") + "/transformer");

  TensorF x = make_tensor(float_array(d["x"]), {4, 4});
  TensorF ctx = make_tensor(float_array(d["ctx"]), {4, 8});
  std::vector<char> mask = {0, 0, 0, 0};
  DitPlan plan({{1, 2, 2}}, mask, 4, 10000.0f);

  TensorF out = dit.forward(x, ctx, static_cast<float>(d["t"].as_number()), plan);
  CHECK_VEC_NEAR(out.data, float_array(d["out"]), 1e-3f);

  // 确定性：同输入两次前向一致，排除并行调度引入的非确定性。
  TensorF again = dit.forward(x, ctx, static_cast<float>(d["t"].as_number()), plan);
  CHECK_VEC_NEAR(out.data, again.data, 0.0f);
}

TEST(qwenimage_text_matches_golden) {
  Json g = load_golden();
  Json t = g["text"];
  TextEncoder text(fixture_dir("qwenimage_tiny") + "/text_encoder");

  TensorF out = text.encode(int_array(t["ids"]));
  CHECK_VEC_NEAR(out.data, float_array(t["out"]), 1e-3f);
}

TEST(qwenimage_pipeline_smoke) {
  Json g = load_golden();
  Json e = g["e2e"];

  Pipeline pipe(fixture_dir("qwenimage_tiny"));
  TensorF ctx = make_tensor(float_array(e["ctx"]), {4, 8});
  std::vector<char> mask = {0, 0, 0, 0};

  PipelineParams opt;
  opt.height = static_cast<int>(e.get_int("height", 32));
  opt.width = static_cast<int>(e.get_int("width", 32));
  opt.steps = static_cast<int>(e.get_int("steps", 2));
  opt.seed = static_cast<uint64_t>(e.get_int("seed", 7));

  ImageData img = pipe.t2i_with_embeds(ctx, mask, opt);
  CHECK_EQ(img.width, opt.width);
  CHECK_EQ(img.height, opt.height);
  CHECK_EQ(img.pixels.size(), static_cast<size_t>(opt.width * opt.height * 3));
  for (uint8_t p : img.pixels) CHECK(p <= 255);

  // Determinism: a second run with the same seed must match.
  ImageData img2 = pipe.t2i_with_embeds(ctx, mask, opt);
  CHECK_VEC_NEAR(img.pixels, img2.pixels, 0.0f);

  // PNG round-trip: encode, decode, pixels must match.
  namespace fs = std::filesystem;
  fs::path tmp = test::test_tmp_root() / "qwenimage_smoke.png";
  write_png(tmp.string(), img);
  ImageData back = read_image(tmp.string());
  CHECK_EQ(back.width, img.width);
  CHECK_EQ(back.height, img.height);
  CHECK_VEC_NEAR(back.pixels, img.pixels, 0.0f);
  std::error_code ec;
  fs::remove(tmp, ec);
}

TEST(qwenimage_t2i_end_to_end) {
  Pipeline pipe(fixture_dir("qwenimage_tiny"));
  PipelineParams opt;
  opt.height = 32;
  opt.width = 32;
  opt.steps = 2;
  opt.seed = 7;

  ImageData img = pipe.t2i("a cat sitting", opt);
  CHECK_EQ(img.width, opt.width);
  CHECK_EQ(img.height, opt.height);
  CHECK_EQ(img.pixels.size(), static_cast<size_t>(opt.width * opt.height * 3));

  // Non-all-zero: the sampled latent decoded through the fixture weights must
  // vary rather than collapse to a flat image.
  int nonzero = 0;
  for (uint8_t p : img.pixels)
    if (p != 0) ++nonzero;
  CHECK(nonzero > static_cast<int>(img.pixels.size() / 2));

  // Determinism: same seed must reproduce exactly.
  ImageData again = pipe.t2i("a cat sitting", opt);
  CHECK_VEC_NEAR(img.pixels, again.pixels, 0.0f);

  // PNG round-trip: encode, decode, pixels match exactly.
  namespace fs = std::filesystem;
  fs::path tmp = test::test_tmp_root() / "qwenimage_t2i.png";
  write_png(tmp.string(), img);
  ImageData back = read_image(tmp.string());
  CHECK_EQ(back.width, img.width);
  CHECK_EQ(back.height, img.height);
  CHECK_VEC_NEAR(back.pixels, img.pixels, 0.0f);
  std::error_code ec;
  fs::remove(tmp, ec);
}

TEST(qwenimage_i2i_smoke) {
  Pipeline pipe(fixture_dir("qwenimage_tiny"));
  PipelineParams opt;
  opt.height = 32;
  opt.width = 32;
  opt.steps = 2;
  opt.seed = 7;

  // Build a synthetic 8x8 condition image, persist it, then read it back.
  ImageData cond;
  cond.width = 8;
  cond.height = 8;
  cond.channels = 3;
  cond.pixels.resize(8 * 8 * 3);
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 8; ++j) {
      cond.pixels[(i * 8 + j) * 3 + 0] = static_cast<uint8_t>((i * 7) & 0xff);
      cond.pixels[(i * 8 + j) * 3 + 1] = static_cast<uint8_t>((j * 13) & 0xff);
      cond.pixels[(i * 8 + j) * 3 + 2] = static_cast<uint8_t>(((i + j) * 3) & 0xff);
    }
  namespace fs = std::filesystem;
  fs::path tmp = test::test_tmp_root() / "qwenimage_i2i_cond.png";
  write_png(tmp.string(), cond);

  ImageData img = pipe.i2i("make it brighter", tmp.string(), opt);
  CHECK_EQ(img.width, opt.width);
  CHECK_EQ(img.height, opt.height);
  CHECK_EQ(img.pixels.size(), static_cast<size_t>(opt.width * opt.height * 3));

  ImageData again = pipe.i2i("make it brighter", tmp.string(), opt);
  CHECK_VEC_NEAR(img.pixels, again.pixels, 0.0f);

  fs::path out = test::test_tmp_root() / "qwenimage_i2i.png";
  write_png(out.string(), img);
  ImageData back = read_image(out.string());
  CHECK_VEC_NEAR(back.pixels, img.pixels, 0.0f);
  std::error_code ec;
  fs::remove(tmp, ec);
  fs::remove(out, ec);
}

TEST(qwenimage_vision_matches_golden) {
  Json g = load_golden();
  Json v = g["vision"];
  const std::string dir = fixture_dir("qwenimage_tiny") + "/text_encoder";
  Json root = Json::parse_file(dir + "/config.json");
  VisionConfig vc = VisionConfig::from_json(root["vision_config"]);
  WeightStore ws = load_qwen_weights(dir);
  VisionTower tower(vc, ws);

  std::vector<float> patches = float_array(v["patches"]);
  VisionOutput out = tower.forward(1, 2, 2, patches);
  CHECK_VEC_NEAR(out.merged.data, float_array(v["merged"]), 1e-3f);
  CHECK_EQ(out.deepstack.size(), size_t(1));
  CHECK_VEC_NEAR(out.deepstack[0].data, float_array(v["deepstack"][0]), 1e-3f);
}

TEST(qwenimage_text_image_matches_golden) {
  Json g = load_golden();
  Json t = g["text_image"];
  TextEncoder text(fixture_dir("qwenimage_tiny") + "/text_encoder");

  VisionInput vi;
  vi.t = 1;
  vi.gh = 2;
  vi.gw = 2;
  vi.patches = make_tensor(float_array(t["patches"]), {4, 12});
  TensorF out = text.encode(int_array(t["ids"]), {vi});
  CHECK_VEC_NEAR(out.data, float_array(t["out"]), 1e-3f);
}

TEST(qwenimage_prompt_image_expands) {
  Prompter pr(fixture_dir("qwenimage_tiny"));

  ImageData img;
  img.width = 8;
  img.height = 8;
  img.channels = 3;
  img.pixels.resize(8 * 8 * 3);
  for (int i = 0; i < 8; ++i)
    for (int j = 0; j < 8; ++j) {
      img.pixels[(i * 8 + j) * 3 + 0] = static_cast<uint8_t>((i * 7) & 0xff);
      img.pixels[(i * 8 + j) * 3 + 1] = static_cast<uint8_t>((j * 13) & 0xff);
      img.pixels[(i * 8 + j) * 3 + 2] = static_cast<uint8_t>(((i + j) * 3) & 0xff);
    }

  EncodedImage enc = pr.encode_image("describe", {img});
  CHECK_EQ(enc.grids.size(), size_t(1));
  const auto [t, gh, gw] = enc.grids[0];
  CHECK_EQ(gh, 4);
  CHECK_EQ(gw, 4);
  CHECK_EQ(enc.patches.shape[0], int64_t(gh * gw));
  CHECK_EQ(enc.patches.shape[1], int64_t(pr.patch_dim()));

  int img_tokens = 0;
  for (int32_t id : enc.ids)
    if (id == pr.image_token_id()) ++img_tokens;
  CHECK_EQ(img_tokens, gh * gw / (pr.merge_size() * pr.merge_size()));
}

TEST(qwenimage_encode_text_stays_text_only) {
  Prompter pr(fixture_dir("qwenimage_tiny"));
  std::vector<int32_t> ids = pr.encode_text("a cat sitting");
  for (int32_t id : ids) CHECK(id != kImageTokenId);
}

}  // namespace
}  // namespace coffin
