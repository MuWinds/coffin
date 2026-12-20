// Qwen-Image-2.1 port tests: scheduler / VAE / DiT / text encoder / pipeline smoke.
//
// Fixture weights + golden are produced by tests/python/gen_qwenimage_golden.py.

#include "test_util.hpp"

#include "coffin/json.hpp"
#include "coffin/qwenimage.hpp"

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
  fs::path tmp = fs::temp_directory_path() / "qwenimage_smoke.png";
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
  fs::path tmp = fs::temp_directory_path() / "qwenimage_t2i.png";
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

  // Build a synthetic 32x32 condition image, persist it, then read it back.
  ImageData cond;
  cond.width = 32;
  cond.height = 32;
  cond.channels = 3;
  cond.pixels.resize(32 * 32 * 3);
  for (int i = 0; i < 32; ++i)
    for (int j = 0; j < 32; ++j) {
      cond.pixels[(i * 32 + j) * 3 + 0] = static_cast<uint8_t>((i * 7) & 0xff);
      cond.pixels[(i * 32 + j) * 3 + 1] = static_cast<uint8_t>((j * 13) & 0xff);
      cond.pixels[(i * 32 + j) * 3 + 2] = static_cast<uint8_t>(((i + j) * 3) & 0xff);
    }
  namespace fs = std::filesystem;
  fs::path tmp = fs::temp_directory_path() / "qwenimage_i2i_cond.png";
  write_png(tmp.string(), cond);

  ImageData img = pipe.i2i("make it brighter", tmp.string(), opt);
  CHECK_EQ(img.width, opt.width);
  CHECK_EQ(img.height, opt.height);
  CHECK_EQ(img.pixels.size(), static_cast<size_t>(opt.width * opt.height * 3));

  ImageData again = pipe.i2i("make it brighter", tmp.string(), opt);
  CHECK_VEC_NEAR(img.pixels, again.pixels, 0.0f);

  fs::path out = fs::temp_directory_path() / "qwenimage_i2i.png";
  write_png(out.string(), img);
  ImageData back = read_image(out.string());
  CHECK_VEC_NEAR(back.pixels, img.pixels, 0.0f);
  std::error_code ec;
  fs::remove(tmp, ec);
  fs::remove(out, ec);
}

TEST(qwenimage_unimplemented_gap_throws) {
  Pipeline pipe(fixture_dir("qwenimage_tiny"));
  // The vision-tower image path is still a P1 gap: feeding image features to
  // the plain text tower must raise a clear exception rather than misbehave.
  std::vector<int32_t> ids = {1, 3, 5};
  CHECK_THROWS(pipe.text().encode(ids, {"condition-image"}));
}

}  // namespace
}  // namespace coffin
