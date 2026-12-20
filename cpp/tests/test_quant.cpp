// Coffin.cpp -- safetensors dtype roundtrip + int8-nk quantisation policy/error bounds.

#include "test_util.hpp"

#include "coffin/dtype.hpp"
#include "coffin/quant.hpp"
#include "coffin/safetensors.hpp"
#include "coffin/tensor.hpp"

#include <cmath>
#include <filesystem>
#include <random>

using namespace coffin;

namespace {

std::string tmp_dir(const std::string& name) {
  auto dir = std::filesystem::temp_directory_path() / "coffin-cpp-test" / name;
  std::filesystem::create_directories(dir);
  return dir.string();
}

void cleanup_dir(const std::string& dir) {
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  if (ec) std::filesystem::remove_all(dir, ec);  // retry after a transient lock
}

Tensor make_f32(const std::vector<float>& data, std::vector<int64_t> shape) {
  return Tensor::from_f32(data, std::move(shape));
}

}  // namespace

TEST(safetensors_dtype_roundtrip) {
  const std::string dir = tmp_dir("st-roundtrip");
  const std::string path = dir + "/round.safetensors";

  Tensor f32 = make_f32({1.5f, -2.25f, 3.0f, -0.5f, 4.75f, -9.0f}, {2, 3});

  Tensor f16({2, 2}, DType::F16);
  f16.set_from_f32(0, 1.0f);
  f16.set_from_f32(1, -2.5f);
  f16.set_from_f32(2, 0.3333f);
  f16.set_from_f32(3, -65504.0f);

  Tensor bf16({2, 2}, DType::BF16);
  bf16.set_from_f32(0, 1.0f);
  bf16.set_from_f32(1, -3.25f);
  bf16.set_from_f32(2, 3.1415926f);
  bf16.set_from_f32(3, -100.0f);

  Tensor i8({4}, DType::I8);
  i8.set_from_f32(0, -1);
  i8.set_from_f32(1, 0);
  i8.set_from_f32(2, 127);
  i8.set_from_f32(3, -127);

  Tensor i32({3}, DType::I32);
  i32.set_from_f32(0, -100000);
  i32.set_from_f32(1, 0);
  i32.set_from_f32(2, 999999);

  Tensor i64({2}, DType::I64);
  i64.set_from_f32(0, -4000000000LL);
  i64.set_from_f32(1, 4000000000LL);

  Tensor u8({3}, DType::U8);
  u8.set_from_f32(0, 0);
  u8.set_from_f32(1, 200);
  u8.set_from_f32(2, 255);

  SafeTensorsWriter writer;
  writer.add("f32", f32);
  writer.add("f16", f16);
  writer.add("bf16", bf16);
  writer.add("i8", i8);
  writer.add("i32", i32);
  writer.add("i64", i64);
  writer.add("u8", u8);
  writer.write(path);

  SafeTensorsFile f = SafeTensorsFile::open(path);
  CHECK_EQ(f.keys().size(), size_t(7));
  CHECK(f.has("f32") && f.has("bf16") && f.has("i64"));

  Tensor back_f32 = f.get("f32");
  CHECK_EQ(back_f32.dtype(), DType::F32);
  CHECK_VEC_NEAR(back_f32.to_f32_vec(), f32.to_f32_vec(), 0.0f);

  Tensor back_f16 = f.get("f16");
  CHECK_EQ(back_f16.dtype(), DType::F32);
  CHECK_NEAR(back_f16.get_f32(0), 1.0f, 0.0f);
  CHECK_NEAR(back_f16.get_f32(1), -2.5f, 0.0f);
  CHECK_NEAR(back_f16.get_f32(2), 0.3333f, 2e-4);
  CHECK_NEAR(back_f16.get_f32(3), -65504.0f, 0.0f);

  Tensor back_bf16 = f.get("bf16");
  CHECK_NEAR(back_bf16.get_f32(0), 1.0f, 0.0f);
  CHECK_NEAR(back_bf16.get_f32(1), -3.25f, 0.0f);
  CHECK_NEAR(back_bf16.get_f32(2), 3.1415926f, 1e-2);
  CHECK_NEAR(back_bf16.get_f32(3), -100.0f, 0.0f);

  CHECK_EQ(f.get("i8").i8()[0], int8_t(-1));
  CHECK_EQ(f.get("i8").i8()[2], int8_t(127));
  CHECK_EQ(f.get("i32").i32()[0], -100000);
  CHECK_EQ(f.get("i64").i64()[1], int64_t(4000000000LL));
  CHECK_EQ(f.get("u8").u8()[1], uint8_t(200));

  // Raw payload roundtrip matches byte-for-byte.
  CHECK_EQ(f.get_raw("i32").size(), size_t(12));
  cleanup_dir(dir);
}

TEST(qweight_quantize_dequantize_error) {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
  const int64_t n = 8, k = 16;
  Tensor w({n, k}, DType::F32);
  for (int64_t i = 0; i < n * k; ++i) w.f32()[i] = dist(rng);

  QWeight q = QWeight::quantize(w);
  CHECK_EQ(q.n, n);
  CHECK_EQ(q.k, k);
  CHECK_EQ(q.wq.dtype(), DType::I8);
  CHECK_EQ(q.scale.size(), size_t(n));

  for (int64_t r = 0; r < n; ++r) {
    for (int64_t c = 0; c < k; ++c) {
      int8_t v = q.wq.i8()[r * k + c];
      CHECK(v >= -127 && v <= 127);
    }
  }

  Tensor deq = q.dequantize_tensor();
  for (int64_t r = 0; r < n; ++r) {
    // Per-row absmax scale; rounding error is at most half a row scale.
    const float tol = 0.5f * q.scale[static_cast<size_t>(r)] + 1e-6f;
    for (int64_t c = 0; c < k; ++c) {
      CHECK_NEAR(deq.f32()[r * k + c], w.f32()[r * k + c], tol);
    }
  }

  // Row gather matches the dequantised row.
  std::vector<float> row = q.row_f32(3);
  CHECK_EQ(row.size(), size_t(k));
  for (int64_t c = 0; c < k; ++c) CHECK_NEAR(row[c], deq.f32()[3 * k + c], 1e-6f);
}

TEST(should_quantize_policy) {
  const std::vector<int64_t> mat2 = {4, 6};
  const std::vector<int64_t> vec1 = {6};

  CHECK(should_quantize_tensor("model.language_model.layers.0.self_attn.q_proj.weight", mat2,
                              DType::F32));
  CHECK(should_quantize_tensor("model.language_model.layers.0.mlp.gate_proj.weight", mat2,
                              DType::BF16));
  CHECK(should_quantize_tensor("mtp.layers.0.next.projector.weight", mat2, DType::F16));

  // 1-D norms / biases stay dense.
  CHECK(!should_quantize_tensor("model.language_model.layers.0.input_layernorm.weight", vec1,
                                DType::F32));
  CHECK(!should_quantize_tensor("model.language_model.final_norm.weight", vec1, DType::F32));
  CHECK(!should_quantize_tensor("model.language_model.layers.0.self_attn.o_proj.bias", vec1,
                               DType::F32));

  // Embedding tables, lm_head, conv1d, vision, router gates stay dense.
  CHECK(!should_quantize_tensor("model.language_model.embed_tokens.weight", mat2, DType::F32));
  CHECK(!should_quantize_tensor("lm_head.weight", mat2, DType::F32));
  CHECK(!should_quantize_tensor("model.language_model.layers.0.conv1d.weight", mat2, DType::F32));
  CHECK(!should_quantize_tensor("model.visual.attn.qkv.weight", mat2, DType::F32));
  CHECK(!should_quantize_tensor("model.language_model.layers.0.mlp.gate.weight", mat2, DType::F32));
  CHECK(!should_quantize_tensor("model.language_model.layers.0.mlp.shared_expert_gate.weight",
                                mat2, DType::F32));

  // Integer tensors are never quantised.
  CHECK(!should_quantize_tensor("some.index.weight", mat2, DType::I32));
}
