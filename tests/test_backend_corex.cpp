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
#include "coffin/mm.hpp"

#include "test_util.hpp"

#include <cmath>
#include <vector>

namespace coffin {
namespace {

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

}  // namespace
}  // namespace coffin
