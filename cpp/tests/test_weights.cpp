// Coffin.cpp -- raw / pre-quantised directory loading, index validation and
// WeightStore behaviour.

#include "test_util.hpp"

#include "coffin/json.hpp"
#include "coffin/quant.hpp"
#include "coffin/safetensors.hpp"
#include "coffin/weights.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>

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

void write_config(const std::string& dir) {
  std::ofstream(dir + "/config.json") << "{\"model_type\":\"qwen35\"}";
}

// Tiny raw checkpoint: one eligible 2-D projection (bf16) plus norms, embeddings,
// router gate, lm_head, conv1d taps and a vision tensor that must stay dense
// (or be skipped by default).
void build_raw_checkpoint(const std::string& dir) {
  std::filesystem::create_directories(dir);
  write_config(dir);

  SafeTensorsWriter w;

  Tensor q({4, 6}, DType::BF16);
  for (int i = 0; i < 24; ++i) q.set_from_f32(i, std::sin(float(i) * 0.7f));
  w.add("model.language_model.layers.0.self_attn.q_proj.weight", q);

  Tensor norm({6}, DType::F32);
  for (int i = 0; i < 6; ++i) norm.f32()[i] = 1.0f;
  w.add("model.language_model.layers.0.input_layernorm.weight", norm);

  Tensor emb({8, 6}, DType::F32);
  for (int i = 0; i < 48; ++i) emb.f32()[i] = float(i) * 0.01f;
  w.add("model.language_model.embed_tokens.weight", emb);

  Tensor gate({3, 4}, DType::F32);
  for (int i = 0; i < 12; ++i) gate.f32()[i] = float(i) * 0.1f;
  w.add("model.language_model.layers.0.mlp.gate.weight", gate);

  Tensor head({8, 6}, DType::F32);
  for (int i = 0; i < 48; ++i) head.f32()[i] = float(i) * -0.01f;
  w.add("lm_head.weight", head);

  Tensor conv({6, 4}, DType::F32);
  for (int i = 0; i < 24; ++i) conv.f32()[i] = float(i) * 0.05f;
  w.add("model.language_model.layers.0.conv1d.weight", conv);

  Tensor vis({2, 3, 4}, DType::F32);
  for (int i = 0; i < 24; ++i) vis.f32()[i] = float(i) * 0.02f;
  w.add("model.visual.patch_embed.proj.weight", vis);

  w.write(dir + "/model.safetensors");
}

}  // namespace

TEST(weights_quant_dir_full_chain) {
  const std::string src = tmp_dir("w-src");
  const std::string dst = tmp_dir("w-dst");
  build_raw_checkpoint(src);

  const int nq = quantize_checkpoint_dir(src, dst, false, 1 << 30);
  CHECK_EQ(nq, 1);

  QuantIndex idx = read_quant_index(dst);
  CHECK_EQ(idx.format, std::string("coffin-int8-nk-v1"));
  CHECK_EQ(idx.weight_layout, std::string("nk"));
  // q_proj + norm + embed + router gate + lm_head + conv taps; vision skipped.
  CHECK_EQ(idx.tensors.size(), size_t(6));

  const std::string qkey = "model.language_model.layers.0.self_attn.q_proj.weight";
  auto it = idx.tensors.find(qkey);
  CHECK(it != idx.tensors.end());
  CHECK_EQ(it->second.kind, std::string("q8"));
  CHECK_EQ(it->second.n, int64_t(4));
  CHECK_EQ(it->second.k, int64_t(6));
  CHECK(!it->second.scale_key.empty());

  CHECK(idx.tensors.count("model.language_model.layers.0.input_layernorm.weight"));
  CHECK(idx.tensors.count("model.language_model.embed_tokens.weight"));
  CHECK(idx.tensors.count("lm_head.weight"));
  CHECK(!idx.tensors.count("model.visual.patch_embed.proj.weight"));

  WeightStore qs = load_weights(dst, true);
  CHECK_EQ(qs.size(), size_t(6));
  CHECK(qs.is_quantized(qkey));
  CHECK(qs.find_dense("model.language_model.layers.0.input_layernorm.weight"));
  CHECK(qs.find_dense("model.language_model.embed_tokens.weight"));
  CHECK(qs.find_dense("lm_head.weight"));

  // Dequantised load: everything dense, int8 projection back to F32.
  WeightStore ds = load_weights(dst, false);
  CHECK(!ds.is_quantized(qkey));
  const Tensor& dq = ds.dense(qkey);

  WeightStore raw = load_weights(src, false);
  const Tensor& orig = raw.dense(qkey);
  CHECK_EQ(dq.shape(), orig.shape());
  for (int i = 0; i < 24; ++i) CHECK_NEAR(dq.get_f32(i), orig.get_f32(i), 0.05);

  // Raw directory load, quantise on demand.
  WeightStore rq = load_weights(src, true);
  CHECK(rq.is_quantized(qkey));
  WeightStore rd = load_weights(src, false);
  const Tensor& rdq = rd.dense(qkey);
  for (int i = 0; i < 24; ++i) CHECK_NEAR(rdq.get_f32(i), orig.get_f32(i), 0.0f);

  cleanup_dir(src);
  cleanup_dir(dst);
}

TEST(weights_index_error_paths) {
  const std::string src = tmp_dir("e-src");
  const std::string dst = tmp_dir("e-dst");
  build_raw_checkpoint(src);
  quantize_checkpoint_dir(src, dst, false, 1 << 30);

  // Unsupported format.
  {
    const std::string bad = tmp_dir("e-bad");
    std::filesystem::create_directories(bad);
    std::ofstream(bad + "/quant_index.json")
        << "{\"format\":\"nope\",\"tensors\":{}}";
    CHECK_THROWS(read_quant_index(bad));
  }

  // Index names a shard that does not exist.
  {
    const std::string miss = tmp_dir("e-miss");
    std::filesystem::create_directories(miss);
    std::ofstream(miss + "/quant_index.json") <<
        R"({"format":"coffin-int8-nk-v1","weight_layout":"nk","tensors":{"x.weight":{"kind":"q8","layout":"nk","shard":"quant-00001-of-00001.safetensors","shape":[2,3],"n":2,"k":3,"scale_key":"x.weight#scale"}}})";
    CHECK_THROWS(load_weights(miss, true));
  }

  // Missing scale tensor: index points at a scale key absent from the shard.
  {
    Json idx = Json::parse_file(dst + "/quant_index.json");
    Json& e = idx["tensors"]["model.language_model.layers.0.self_attn.q_proj.weight"];
    e["scale_key"] = "missing#scale";
    idx.write_file(dst + "/quant_index.json", 1);
    CHECK_THROWS(load_weights(dst, true));
  }

  // Shape mismatch between index and shard payload.
  {
    Json idx = Json::parse_file(dst + "/quant_index.json");
    Json& e = idx["tensors"]["model.language_model.layers.0.self_attn.q_proj.weight"];
    Json shape = Json::array();
    shape.push_back(4);
    shape.push_back(5);
    e["shape"] = std::move(shape);
    e["n"] = 4;
    e["k"] = 5;
    idx.write_file(dst + "/quant_index.json", 1);
    CHECK_THROWS(load_weights(dst, true));
  }

  cleanup_dir(src);
  cleanup_dir(dst);
}

TEST(weights_moe_not_migrated) {
  const std::string dir = tmp_dir("e-moe");
  std::filesystem::create_directories(dir);

  SafeTensorsWriter w;
  Tensor packed({2, 3, 4}, DType::I8);
  for (int i = 0; i < 24; ++i) packed.i8()[i] = int8_t((i % 5) - 2);
  Tensor scale({2, 3}, DType::F32);
  for (int i = 0; i < 6; ++i) scale.f32()[i] = 0.01f * (i + 1);
  w.add("experts.gate_up_stack", packed);
  w.add("experts.gate_up_stack#scale", scale);
  w.write(dir + "/quant-00001-of-00001.safetensors");

  std::ofstream(dir + "/quant_index.json") <<
      R"({"format":"coffin-int8-nk-v1","weight_layout":"nk","tensors":{"experts.gate_up_stack":{"kind":"q8-moe","layout":"nk","shard":"quant-00001-of-00001.safetensors","shape":[2,3,4],"n":3,"k":4,"scale_key":"experts.gate_up_stack#scale","scale_shape":[2,3]}}})";

  CHECK_THROWS(load_weights(dir, true));
  WeightStore ds = load_weights(dir, false);
  const Tensor& d = ds.dense("experts.gate_up_stack");
  CHECK_EQ(d.shape(), std::vector<int64_t>({2, 3, 4}));

  cleanup_dir(dir);
}

TEST(weight_store_cache_take_erase) {
  WeightStore store;
  Tensor a = Tensor::from_f32({1, 2, 3, 4}, {2, 2});
  store.put_dense("dense.a", a);
  CHECK(store.has("dense.a"));
  CHECK(store.find_dense("dense.a"));

  Tensor w({2, 2}, DType::F32);
  w.f32()[0] = 1.0f;
  w.f32()[1] = -2.0f;
  w.f32()[2] = 3.0f;
  w.f32()[3] = -4.0f;
  QWeight q = QWeight::quantize(w);
  store.put_quant("proj.w", q);
  CHECK(store.is_quantized("proj.w"));
  CHECK_THROWS(store.dense("proj.w"));

  // Dequantised view is computed once and cached.
  const Tensor& t1 = store.tensor("proj.w");
  const Tensor& t2 = store.tensor("proj.w");
  CHECK(&t1 == &t2);
  CHECK_NEAR(t1.get_f32(0), w.f32()[0], 0.01f);

  Tensor taken = store.take_dense("dense.a");
  CHECK_EQ(taken.numel(), int64_t(4));
  CHECK(!store.has("dense.a"));

  store.erase_prefix("proj.");
  CHECK(!store.has("proj.w"));
  CHECK_EQ(store.size(), size_t(0));
}
