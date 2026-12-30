#include "test_util.hpp"

#include "coffin/dtype.hpp"
#include "coffin/json.hpp"
#include "coffin/tensor.hpp"

#include <cmath>
#include <cstring>

using namespace coffin;

TEST(json_parse_roundtrip) {
  const std::string text =
      R"({"a": 1, "b": [true, false, null, "x\n\u4f60\u597d"], "c": {"n": -2.5e2}, "d": "q\"\\"})";
  Json j = Json::parse(text);
  CHECK(j.is_object());
  CHECK_EQ(j["a"].as_int(), 1);
  CHECK_EQ(j["b"].size(), size_t(4));
  CHECK(j["b"][0].as_bool());
  CHECK(!j["b"][1].as_bool());
  CHECK(j["b"][2].is_null());
  CHECK_EQ(j["b"][3].as_string(), std::string("x\n你好"));
  CHECK_NEAR(j["c"]["n"].as_number(), -250.0, 1e-12);
  CHECK_EQ(j["d"].as_string(), std::string("q\"\\"));
  CHECK_EQ(j.get_int("missing", 7), 7);
  CHECK_EQ(j.get_string("a", "d"), std::string("d"));

  Json back = Json::parse(j.dump());
  CHECK_EQ(back.dump(), j.dump());
  CHECK(back["b"].is_array());
}

TEST(json_parse_errors) {
  CHECK_THROWS(Json::parse("{"));
  CHECK_THROWS(Json::parse("[1,]"));
  CHECK_THROWS(Json::parse("{\"a\": }"));
  CHECK_THROWS(Json::parse("1 2"));
  CHECK_THROWS(Json::parse("nul"));
}

TEST(json_builders) {
  Json o = Json::object();
  o["name"] = "coffin";
  o["n"] = 3;
  Json a = Json::array();
  a.push_back(1);
  a.push_back(2.5);
  o["arr"] = a;
  Json back = Json::parse(o.dump(2));
  CHECK_EQ(back["name"].as_string(), std::string("coffin"));
  CHECK_EQ(back["n"].as_int(), 3);
  CHECK_EQ(back["arr"].size(), size_t(2));
  CHECK_NEAR(back["arr"][1].as_number(), 2.5, 0);
  CHECK_THROWS(back.at("nope"));
}

TEST(dtype_conversions) {
  CHECK_NEAR(bf16_to_f32(f32_to_bf16(1.0f)), 1.0f, 0);
  CHECK_NEAR(bf16_to_f32(f32_to_bf16(-3.25f)), -3.25f, 0);
  CHECK_NEAR(bf16_to_f32(f32_to_bf16(3.1415926f)), 3.140625f, 1e-2);
  CHECK_NEAR(f16_to_f32(f32_to_f16(1.0f)), 1.0f, 0);
  CHECK_NEAR(f16_to_f32(f32_to_f16(-2.5f)), -2.5f, 0);
  CHECK_NEAR(f16_to_f32(f32_to_f16(0.3333f)), 0.33325195f, 2e-4);
  CHECK_NEAR(f16_to_f32(f32_to_f16(65504.0f)), 65504.0f, 0);
  CHECK(std::isinf(f16_to_f32(f32_to_f16(1e9f))));
  CHECK(std::isinf(bf16_to_f32(f32_to_bf16(INFINITY))));
  CHECK_EQ(dtype_from_name("bfloat16"), DType::BF16);
  CHECK_EQ(dtype_from_name("int8"), DType::I8);
  CHECK_EQ(dtype_from_name("F32"), DType::F32);
  CHECK_THROWS(dtype_from_name("fp8"));
  CHECK_EQ(dtype_size(DType::BF16), size_t(2));
}

TEST(tensor_basic) {
  Tensor t({2, 3}, DType::F32);
  CHECK_EQ(t.dim(), int64_t(2));
  CHECK_EQ(t.numel(), int64_t(6));
  CHECK_EQ(t.nbytes(), size_t(24));
  float* p = t.f32();
  for (int i = 0; i < 6; ++i) p[i] = static_cast<float>(i);

  Tensor r = t.row(1);
  CHECK_EQ(r.dim(), int64_t(1));
  CHECK_EQ(r.shape()[0], int64_t(3));
  CHECK_NEAR(r.f32()[0], 3.0f, 0);
  r.f32()[1] = 42.0f;
  CHECK_NEAR(t.f32()[4], 42.0f, 0);

  Tensor s = t.slice0(1, 2);
  CHECK_EQ(s.numel(), int64_t(3));
  CHECK_EQ(s.view({3}).numel(), int64_t(3));
  CHECK_THROWS(s.view({2, 2}));
  CHECK_THROWS(t.row(2));

  Tensor bf({2}, DType::BF16);
  bf.set_from_f32(0, 1.5f);
  CHECK_NEAR(bf.get_f32(0), 1.5f, 0);

  Tensor f2 = t.row(0);
  CHECK_EQ(f2.to_f32_vec().size(), size_t(3));
  CHECK_NEAR(f2.to_f32_vec()[2], 2.0f, 0);
  Tensor f3 = Tensor::from_f32({1, 2, 3}, {3});
  CHECK_EQ(f3.numel(), int64_t(3));
  std::vector<float> two = {1, 2};
  std::vector<int64_t> bad_shape = {3};
  CHECK_THROWS(Tensor::from_f32(two, bad_shape));
}