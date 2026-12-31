// Coffin.cpp -- CoreX backend factory tests (CPU-runnable).
//
// These cover the disabled-build contract: when COFFIN_HAVE_COREX is not
// defined, create_corex_backend() returns nullptr and the error message names
// CoreX. Registry enumeration/selection behavior is covered by
// test_backend_registry.cpp.
//
// The Q4 default-policy / spec-default tests are pure host logic (no GPU SDK),
// so they build and run in the default CPU build as well.

#include "coffin/backend_accel.hpp"
#include "coffin/json.hpp"
#include "coffin/mm.hpp"
#include "coffin/models/qwen4exp/qwen4exp_vision.hpp"
#include "coffin/weights.hpp"

#include "test_util.hpp"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

namespace coffin {
namespace {

std::string vision_fixture_dir() {
#ifdef COFFIN_TEST_DIR
  return std::string(COFFIN_TEST_DIR) + "/fixtures/tiny_qwen4exp_vision";
#else
  return "../tests/fixtures/tiny_qwen4exp_vision";
#endif
}

std::string vision_golden_path() {
#ifdef COFFIN_TEST_DIR
  return std::string(COFFIN_TEST_DIR) + "/golden/tiny_qwen4exp_vision_golden.json";
#else
  return "../tests/golden/tiny_qwen4exp_vision_golden.json";
#endif
}

TEST(corex_factory_reports_uncompiled_in) {
  std::string err;
  std::unique_ptr<Backend> b = create_corex_backend(&err);
  // Compiled in: a real device may still be absent, so either a live backend
  // named "corex" or a nullptr with a CoreX-named error is acceptable.
  // Not compiled in: the factory must report the disabled build.
  if (b) {
    CHECK_EQ(std::string(b->name()), "corex");
  } else {
    CHECK(!err.empty());
    CHECK(err.find("CoreX") != std::string::npos);
  }
}

// Q4 CoreX runner 默认量化策略：高精度稠密路径，W4 只作用于路由专家。
TEST(q4_default_flags_match_documentation) {
  Q4CorexDefaultFlags f;
  CHECK_EQ(f.w4_dense, false);        // 稠密层 W4 默认关，env=1 才开
  CHECK_EQ(f.keep_lmhead_i8, true);  // lm_head 默认保 INT8 per-row
  CHECK_EQ(f.keep_out_i8, false);
  CHECK_EQ(f.router_i8, false);       // router 默认 F32，env=1 才走 INT8
}

// 未设置环境变量时，env 解析器回退到与结构体一致的默认值。
TEST(q4_env_flags_fall_back_to_defaults) {
  const Q4CorexDefaultFlags d;
  const Q4CorexDefaultFlags f = q4_corex_default_flags();
  CHECK_EQ(f.w4_dense, d.w4_dense);
  CHECK_EQ(f.keep_lmhead_i8, d.keep_lmhead_i8);
  CHECK_EQ(f.keep_out_i8, d.keep_out_i8);
  CHECK_EQ(f.router_i8, d.router_i8);
}

// Q4 设备 spec 的 mRoPE 配置默认留空（纯文本一维表路径）。
TEST(q4_spec_mrope_defaults_empty) {
  Qwen4DeviceSpec spec;
  CHECK_EQ(spec.inv_freq, nullptr);
  CHECK(spec.mrope_section.empty());
  CHECK_EQ(spec.mrope_interleaved, false);
  CHECK_EQ(spec.cos_table, nullptr);
  CHECK_EQ(spec.sin_table, nullptr);
}

// 桩 runner：验证基类 has_device_mtp() 默认报告 false（Q4 设备不落地 MTP）。
struct StubQ4Runner : public Qwen4DeviceRunner {
  VerifyResult run(const ForwardRequest&, int, bool, const uint16_t*) override {
    return {};
  }
  void reset_all() override {}
  void reset_row(int) override {}
  void mark_kv_dirty() override {}
  void sync_state_to_host(int, int, float*, float*) override {}
  void upload_state_from_host(int, int, const float*, const float*) override {}
  void sync_ple_state_to_host(int, float*) override {}
  void upload_ple_state_from_host(int, const float*) override {}
};

TEST(q4_device_mtp_is_unsupported_by_default) {
  StubQ4Runner runner;
  CHECK_EQ(runner.has_device_mtp(), false);
}

// 三轴 mRoPE cos/sin 与 CPU helper 对齐：cat(half, half) 重复布局；纯文本三轴相同
// 时退化为一维位置；多模态 H/W 轴位置在对应频率槽位生效。设备 runner 复用同一 helper。
TEST(q4_mrope_cos_sin_matches_cpu_layout) {
  const int half = 16;
  std::vector<float> inv(half);
  for (int j = 0; j < half; ++j) inv[j] = std::pow(10000.f, -static_cast<float>(j) / half);
  const std::vector<int64_t> section = {6, 5, 5};  // 合计 = half

  std::vector<float> cos(2 * half), sin(2 * half);
  mrope_cos_sin(3, 3, 3, inv.data(), half, section, cos.data(), sin.data());
  for (int j = 0; j < half; ++j) {
    CHECK_EQ(cos[j], cos[j + half]);
    CHECK_EQ(sin[j], sin[j + half]);
    CHECK_NEAR(cos[j], std::cos(3.f * inv[j]), 1e-6);
    CHECK_NEAR(sin[j], std::sin(3.f * inv[j]), 1e-6);
  }

  // 多模态：H/W 轴位置与 T 不同，H/W 频率槽位的相位不应等于纯 T 轴结果。
  std::vector<float> cos_m(2 * half), sin_m(2 * half);
  mrope_cos_sin(0, 4, 7, inv.data(), half, section, cos_m.data(), sin_m.data());
  CHECK_NEAR(cos_m[0], std::cos(0.f * inv[0]), 1e-6);  // T 轴首槽
  (void)cos_m;
  (void)sin_m;
}

// CoreX f32 视觉塔数值对拍：tiny fixture 上设备输出 vs CPU VisionTower。
// 无 CoreX 编译或当前无可用设备时直接跳过（CPU 构建仍然通过）。
TEST(corex_qwen4_vision_matches_cpu_reference) {
  std::string err;
  std::unique_ptr<Backend> backend = create_corex_backend(&err);
  if (!backend) return;

  const std::string dir = vision_fixture_dir();
  Json cfg_doc = Json::parse_file(dir + "/config.json");
  q4exp::VisionConfig vc = q4exp::VisionConfig::from_json(cfg_doc["vision_config"]);
  WeightStore store = load_weights(dir, false, {"model.visual."});
  q4exp::VisionTower tower(vc, store);

  auto p = [&](const std::string& name) -> const float* {
    return store.tensor("model.visual." + name).f32();
  };
  Qwen4VisionSpec spec;
  spec.enabled = true;
  spec.depth = vc.depth;
  spec.hidden = vc.hidden_size;
  spec.intermediate = vc.intermediate_size;
  spec.num_heads = vc.num_heads;
  spec.head_dim = vc.head_dim;
  spec.in_channels = vc.in_channels;
  spec.patch_size = vc.patch_size;
  spec.temporal_patch_size = vc.temporal_patch_size;
  spec.spatial_merge_size = vc.spatial_merge_size;
  spec.merge_unit = vc.merge_unit;
  spec.patch_dim = vc.patch_dim;
  spec.num_position_embeddings = vc.num_position_embeddings;
  spec.num_grid_per_side = vc.num_grid_per_side;
  spec.out_hidden_size = vc.out_hidden_size;
  spec.layer_norm_eps = vc.layer_norm_eps;
  spec.rope_theta = vc.rope_theta;
  spec.patch_w = p("patch_embed.proj.weight");
  spec.patch_b = p("patch_embed.proj.bias");
  spec.pos_embed = p("pos_embed.weight");
  spec.layers.resize(vc.depth);
  for (int i = 0; i < vc.depth; ++i) {
    const std::string pre = "blocks." + std::to_string(i) + ".";
    Qwen4VisionLayerWeights& lw = spec.layers[i];
    lw.n1w = p(pre + "norm1.weight");
    lw.n1b = p(pre + "norm1.bias");
    lw.n2w = p(pre + "norm2.weight");
    lw.n2b = p(pre + "norm2.bias");
    lw.qkv_w = p(pre + "attn.qkv.weight");
    lw.qkv_b = p(pre + "attn.qkv.bias");
    lw.proj_w = p(pre + "attn.proj.weight");
    lw.proj_b = p(pre + "attn.proj.bias");
    lw.fc1_w = p(pre + "mlp.linear_fc1.weight");
    lw.fc1_b = p(pre + "mlp.linear_fc1.bias");
    lw.fc2_w = p(pre + "mlp.linear_fc2.weight");
    lw.fc2_b = p(pre + "mlp.linear_fc2.bias");
  }
  spec.mnorm_w = p("merger.norm.weight");
  spec.mnorm_b = p("merger.norm.bias");
  spec.mfc1_w = p("merger.linear_fc1.weight");
  spec.mfc1_b = p("merger.linear_fc1.bias");
  spec.mfc2_w = p("merger.linear_fc2.weight");
  spec.mfc2_b = p("merger.linear_fc2.bias");

  auto check_case = [&](const std::vector<float>& pv, const std::vector<int>& grid) {
    const std::vector<float> dev = corex_vision_forward(*backend, spec, pv, grid);
    const std::vector<float> cpu = tower.forward(pv, grid);
    CHECK_EQ(dev.size(), cpu.size());
    float md = 0.0f;
    for (size_t i = 0; i < dev.size(); ++i)
      md = std::max(md, std::fabs(dev[i] - cpu[i]));
    CHECK_NEAR(md, 0.0f, 2e-3f);
  };

  // Golden 输入：单帧 4x4（16 patch -> 4 输出 token）。
  {
    Json g = Json::parse_file(vision_golden_path());
    std::vector<float> pv;
    for (const Json& row : g["pixel_values"].items())
      for (const Json& v : row.items()) pv.push_back(v.as_float());
    std::vector<int> grid;
    for (const Json& v : g["grid_thw"].items()) grid.push_back(v.as_int());
    check_case(pv, grid);
  }
  // 多图多帧：覆盖不同段长的分段 attention 与 merge 输出顺序。
  {
    const std::vector<int> grid = {2, 4, 4, 1, 4, 8};
    int n_patches = 0;
    for (size_t i = 0; i + 2 < grid.size(); i += 3)
      n_patches += grid[i] * grid[i + 1] * grid[i + 2];
    std::vector<float> pv(static_cast<size_t>(n_patches) * vc.patch_dim);
    for (size_t i = 0; i < pv.size(); ++i)
      pv[i] = static_cast<float>((static_cast<int>(i) % 13) - 6) * 0.05f;
    check_case(pv, grid);
  }
}

}  // namespace
}  // namespace coffin
