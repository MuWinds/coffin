// Coffin.cpp -- 多模态（图像）输入接入测试。
//
// 覆盖：
//   * mm 叶子辅助函数：占位区间、三维 mRoPE 位置、rope_delta、digest 稳定性、
//     媒体 id 隔离、嵌入切片、输入校验报错。
//   * 引擎端到端：视觉塔输出注入 prefill 并生成 token；分块 prefill 与整段
//     prefill 结果一致；不同 digest 前缀缓存不串；重复请求结果一致；纯文本回归。
//
// 视觉塔与文本模型使用现有 tiny fixture；fixture 之间隐藏维度不一致（16 vs 32），
// 这里用一个确定性桥接把 16 宽嵌入复制到 32 宽，仅用于调度/路由正确性验证；
// 塔本身的数值对齐由 test_qwen35_vision.cpp 的 golden 测试覆盖。

#include "test_util.hpp"

#include "coffin/engine.hpp"
#include "coffin/json.hpp"
#include "coffin/kv_cache.hpp"
#include "coffin/mm.hpp"
#include "coffin/model.hpp"
#include "coffin/models/qwen35/qwen35.hpp"
#include "coffin/models/qwen35/qwen35_vision.hpp"
#include "coffin/radix_cache.hpp"
#include "coffin/weights.hpp"

#include <cmath>
#include <memory>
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

std::string golden_path(const std::string& name) {
#ifdef COFFIN_TEST_DIR
  return std::string(COFFIN_TEST_DIR) + "/golden/" + name;
#else
  return "../tests/golden/" + name;
#endif
}

constexpr int kLocalImageId = 1;
constexpr int kTextHidden = 32;

// 视觉塔输出（16 宽）确定性桥接到文本模型隐藏维度（32 宽）：前半 + 后半各复制一次。
std::vector<float> bridge_to_text_hidden(const std::vector<float>& emb16) {
  const int rows = static_cast<int>(emb16.size()) / 16;
  std::vector<float> out(static_cast<size_t>(rows) * kTextHidden, 0.0f);
  for (int r = 0; r < rows; ++r) {
    for (int j = 0; j < 16; ++j) {
      out[r * kTextHidden + j] = emb16[r * 16 + j];
      out[r * kTextHidden + 16 + j] = emb16[r * 16 + j];
    }
  }
  return out;
}

// 从视觉塔 fixture 读出 patch 像素与网格，跑塔前向，返回桥接到文本隐藏维度的嵌入。
std::vector<float> vision_embeddings_for_test() {
  Json g = Json::parse_file(golden_path("tiny_qwen35_vision_golden.json"));
  Json cfg_doc = Json::parse_file(fixture_dir("tiny_qwen35_vision") + "/config.json");
  VisionConfig vc = VisionConfig::from_json(cfg_doc["vision_config"]);

  WeightStore store = load_weights(fixture_dir("tiny_qwen35_vision"), false, {"model.visual."});
  VisionTower tower(vc, store);

  std::vector<float> pixel_values;
  for (const Json& row : g["pixel_values"].items()) {
    for (const Json& v : row.items()) pixel_values.push_back(v.as_float());
  }
  std::vector<int> grid_thw;
  for (const Json& v : g["grid_thw"].items()) grid_thw.push_back(v.as_int());

  return bridge_to_text_hidden(tower.forward(pixel_values, grid_thw));
}

// 带 4 个占位符的提示词：[text, text, IMG, IMG, IMG, IMG, text]。
std::vector<int> mm_prompt() { return {10, 20, kLocalImageId, kLocalImageId,
                                        kLocalImageId, kLocalImageId, 30}; }

EngineConfig mm_engine_cfg(int prefill_quantum) {
  EngineConfig cfg;
  cfg.max_seq = 128;
  cfg.block_size = 8;
  cfg.num_blocks = 16;
  cfg.prefix_cache = true;
  cfg.prefill_quantum = prefill_quantum;
  cfg.max_num_batched_tokens = 64;
  cfg.snapshots = 8;
  cfg.snapshot_interval = 8;
  return cfg;
}

SamplingParams greedy(int max_tokens) {
  SamplingParams p;
  p.temperature = 0.0;
  p.max_tokens = max_tokens;
  return p;
}

}  // namespace

// 叶子辅助函数

TEST(mm_expand_image_tokens) {
  std::vector<int> tokens = {10, kLocalImageId, 20};
  std::vector<int> grid = {1, 4, 4};  // 16 patch / 4 merge = 4 个图像 token
  std::vector<int> out = expand_image_tokens(tokens, grid, kLocalImageId, 2);
  CHECK_EQ(out.size(), size_t(6));
  CHECK_EQ(out[0], 10);
  CHECK_EQ(out[5], 20);
  int pads = 0;
  for (size_t i = 1; i + 1 < out.size(); ++i) {
    if (out[i] == kLocalImageId) ++pads;
  }
  CHECK_EQ(pads, 4);
}

TEST(mm_find_image_spans) {
  std::vector<int> tok = {5, kLocalImageId, kLocalImageId, 7, kLocalImageId, 9};
  std::vector<ImageSpan> spans = find_image_spans(tok, kLocalImageId);
  CHECK_EQ(spans.size(), size_t(2));
  CHECK_EQ(spans[0].first, 1);
  CHECK_EQ(spans[0].second, 3);
  CHECK_EQ(spans[1].first, 4);
  CHECK_EQ(spans[1].second, 5);
  CHECK(find_image_spans(tok, 99).empty());
}

TEST(mm_positions_and_delta) {
  std::vector<int> tokens = mm_prompt();
  std::vector<int> grid = {1, 4, 4};
  auto [positions, delta] = mrope_positions({{2, 6}}, grid,
                                            static_cast<int>(tokens.size()), 2);
  CHECK_EQ(positions.size(), size_t(3 * tokens.size()));

  // 前导文本：三轴同游标。
  CHECK_EQ(positions[0 * tokens.size() + 0], 0);
  CHECK_EQ(positions[1 * tokens.size() + 0], 0);
  CHECK_EQ(positions[2 * tokens.size() + 0], 0);
  CHECK_EQ(positions[0 * tokens.size() + 1], 1);

  // 图像段：T 停在游标 2；H/W 沿 4x4 合并网格（2x2）走（行主序）。
  CHECK_EQ(positions[0 * tokens.size() + 2], 2);
  CHECK_EQ(positions[1 * tokens.size() + 2], 2);   // (r=0,c=0) -> h=2
  CHECK_EQ(positions[2 * tokens.size() + 2], 2);
  CHECK_EQ(positions[1 * tokens.size() + 3], 2);   // (r=0,c=1)
  CHECK_EQ(positions[2 * tokens.size() + 3], 3);
  CHECK_EQ(positions[1 * tokens.size() + 4], 3);   // (r=1,c=0)
  CHECK_EQ(positions[2 * tokens.size() + 4], 2);

  // 尾部文本：游标前进到 max(h,w)+1 = 4。
  CHECK_EQ(positions[0 * tokens.size() + 6], 4);
  // 1x4x4 合并为 2x2，未超出文本长度太多；max=4，delta=4+1-7=-2（与 Python 同式）。
  CHECK_EQ(delta, -2);
}

TEST(mm_positions_grid_mismatch_throws) {
  std::vector<int> grid = {1, 4, 4};  // 合并后 4x4 -> 4 token，但占位段只有 2 个
  CHECK_THROWS(mrope_positions({{0, 2}}, grid, 6, 2));
}

TEST(mm_digest_stable_and_distinct) {
  std::vector<unsigned char> a = {1, 2, 3, 4};
  std::vector<unsigned char> b = {1, 2, 3, 5};
  CHECK_EQ(image_digest({a}), image_digest({a}));
  CHECK(image_digest({a}) != image_digest({b}));
  CHECK(image_digest({}).empty());
}

TEST(mm_media_ids_differ_by_digest) {
  MMInput mm;
  mm.prompt_len = 7;
  mm.spans = {{2, 6}};
  mm.digest = "digest-A";
  mm.embeds.assign(4 * kTextHidden, 0.0f);
  mm.grid_thw = {1, 4, 4};
  mm.positions.assign(3 * 7, 0);
  mm.validate();

  std::vector<int64_t> ids = media_ids(mm);
  CHECK_EQ(ids.size(), size_t(7));
  CHECK_EQ(ids[0], 0);
  CHECK_EQ(ids[6], 0);
  for (int p = 2; p < 6; ++p) {
    CHECK(ids[p] != 0);
    CHECK(ids[p] == ids[2]);
  }

  const int64_t idA = ids[2];
  const int64_t idB = media_id_for("digest-B", 0);
  CHECK(idA != idB);
}

TEST(mm_slice_embeds) {
  MMInput mm;
  mm.prompt_len = 8;
  mm.spans = {{2, 4}, {6, 8}};
  // 两张图各 2 行，行内填可辨识的常数；每行 2 宽。
  mm.embeds = {1.f, 1.f, 2.f, 2.f, 3.f, 3.f, 4.f, 4.f};
  mm.positions.assign(3 * 8, 0);

  auto chunk = slice_embeds(mm, 3, 7);  // 跨两张图：第 1 张第 2 行 + 第 2 张第 1 行
  CHECK_EQ(chunk.size(), size_t(2 * 2));
  CHECK_NEAR(chunk[0], 2.f, 1e-6);  // 第一张图第 2 行
  CHECK_NEAR(chunk[2], 3.f, 1e-6);  // 第二张图第 1 行
}

TEST(mm_validate_rejects_bad_geometry) {
  MMInput mm;
  mm.prompt_len = 5;
  mm.spans = {{1, 3}};
  mm.digest = "x";
  mm.grid_thw = {1, 2, 2};
  mm.positions.assign(3 * 5, 0);
  // 嵌入 5 个标量、占位 2 个 token -> 行数不整除。
  mm.embeds = {0.f, 0.f, 0.f, 0.f, 0.f};
  CHECK_THROWS(mm.validate());

  MMInput mm2;
  mm2.prompt_len = 5;
  mm2.spans = {{1, 3}};
  mm2.digest = "";  // 有区间但 digest 空
  CHECK_THROWS(mm2.validate());
}

// 引擎端到端

TEST(engine_mm_generate_nonempty) {
  std::vector<float> emb32 = vision_embeddings_for_test();
  std::vector<int> prompt = mm_prompt();

  auto mm = std::make_shared<MMInput>(
      make_mm(prompt, emb32, std::vector<int>{1, 4, 4}, kLocalImageId, 2, "tiny-fixture"));

  EngineConfig cfg = mm_engine_cfg(64);
  LLMEngine engine(cfg, create_model(fixture_dir("tiny_qwen35"), 128, false, 1));
  engine.build();

  std::string reason;
  auto mm_out = engine.generate(prompt, greedy(6), mm, &reason);
  CHECK(!mm_out.empty());
}

TEST(engine_mm_logits_differ_from_text) {
  // 注入图像嵌入后，最后一个 prompt token 的 logits 必须与纯文本路径可区分；
  // tiny 随机权重下 greedy argmax 可能恰好相同，这里按 logit 向量差值判定。
  std::vector<float> emb32 = vision_embeddings_for_test();
  std::vector<int> prompt = mm_prompt();
  auto mm = std::make_shared<MMInput>(
      make_mm(prompt, emb32, std::vector<int>{1, 4, 4}, kLocalImageId, 2, "tiny-fixture"));

  auto model = create_model(fixture_dir("tiny_qwen35"), 128, false, 1);
  model->enable_paging(16, 8, 1);
  std::vector<int32_t> slots(128);
  for (int i = 0; i < 128; ++i) slots[i] = i;

  ForwardRequest rt;
  rt.tokens = prompt; rt.start_pos = 0; rt.row = 0; rt.slot_row = slots.data();
  const std::vector<float> text_l = model->forward(rt);

  model->reset_row(0);
  ForwardRequest rm;
  rm.tokens = prompt; rm.start_pos = 0; rm.row = 0; rm.slot_row = slots.data();
  rm.mm = mm;
  const std::vector<float> mm_l = model->forward(rm);

  float maxd = 0.f;
  for (size_t i = 0; i < text_l.size(); ++i) {
    maxd = std::max(maxd, std::fabs(text_l[i] - mm_l[i]));
  }
  CHECK(maxd > 1e-3f);
}

TEST(engine_mm_chunked_matches_atomic) {
  std::vector<float> emb32 = vision_embeddings_for_test();
  std::vector<int> prompt = mm_prompt();

  auto mm = std::make_shared<MMInput>(
      make_mm(prompt, emb32, std::vector<int>{1, 4, 4}, kLocalImageId, 2, "tiny-fixture"));

  // 分块：量子很小，prefill 跨多步。
  LLMEngine engine_chunk(mm_engine_cfg(2),
                          create_model(fixture_dir("tiny_qwen35"), 128, false, 1));
  engine_chunk.build();
  auto chunk_out = engine_chunk.generate(prompt, greedy(6), mm);

  // 整段：量子覆盖整个提示词。
  LLMEngine engine_atomic(mm_engine_cfg(64),
                           create_model(fixture_dir("tiny_qwen35"), 128, false, 1));
  engine_atomic.build();
  auto atomic_out = engine_atomic.generate(prompt, greedy(6), mm);

  CHECK_VEC_NEAR(chunk_out, atomic_out, 0.0f);
  CHECK_EQ(chunk_out.size(), atomic_out.size());
}

TEST(engine_mm_repeat_request_consistent) {
  std::vector<float> emb32 = vision_embeddings_for_test();
  std::vector<int> prompt = mm_prompt();
  auto mm = std::make_shared<MMInput>(
      make_mm(prompt, emb32, std::vector<int>{1, 4, 4}, kLocalImageId, 2, "tiny-fixture"));

  LLMEngine engine(mm_engine_cfg(64),
                    create_model(fixture_dir("tiny_qwen35"), 128, false, 1));
  engine.build();

  auto out1 = engine.generate(prompt, greedy(6), mm);
  auto out2 = engine.generate(prompt, greedy(6), mm);
  CHECK_VEC_NEAR(out1, out2, 0.0f);
}

TEST(radix_mm_digest_does_not_share_prefix) {
  PagedKVCache pool(1, 1, 2, 16, 8, 32, 1);
  RadixCache radix(pool, 16);

  std::vector<int64_t> tok = {1, 2, 3, 4, 5, 6, 7, 8};
  // 占位 token 在第 1..4 位；A/B 用不同 digest 派生媒体 id。
  const int64_t midA = media_id_for("image-A", 0);
  const int64_t midB = media_id_for("image-B", 0);
  std::vector<int64_t> mediaA = {0, midA, midA, midA, midA, 0, 0, 0};
  std::vector<int64_t> mediaB = {0, midB, midB, midB, midB, 0, 0, 0};

  int b0 = pool.alloc();
  int b1 = pool.alloc();
  radix.insert(tok, {b0, b1}, {}, &mediaA);
  pool.free_blocks({b0, b1});

  // 相同占位 token、不同 digest：图像所在块不能命中（前缀文本块允许命中）。
  MatchResult miss = radix.match_prefix(tok, false, &mediaB);
  CHECK_EQ(miss.matched_len, 0);
  CHECK(miss.blocks.empty());
  pool.free_blocks(miss.blocks);

  // 同 digest 复现：完整命中。
  MatchResult hit = radix.match_prefix(tok, false, &mediaA);
  CHECK_EQ(hit.matched_len, 8);
  pool.free_blocks(hit.blocks);
}

TEST(engine_mm_preempt_retains_payload) {
  // 极小池：两条带图请求竞争，触发抢占；被抢占的序列重新准入时 mm 载荷必须保留。
  std::vector<float> emb32 = vision_embeddings_for_test();
  std::vector<int> prompt = mm_prompt();
  auto mm = std::make_shared<MMInput>(
      make_mm(prompt, emb32, std::vector<int>{1, 4, 4}, kLocalImageId, 2, "tiny-fixture"));

  EngineConfig cfg = mm_engine_cfg(2);
  cfg.block_size = 4;
  cfg.num_blocks = 2;
  LLMEngine engine(cfg, create_model(fixture_dir("tiny_qwen35"), 128, false, 1));
  engine.build();

  Sequence* s1 = engine.add_request(prompt, greedy(6), mm);
  Sequence* s2 = engine.add_request(prompt, greedy(6), mm);

  bool threw = false;
  try {
    while (!s1->finished() || !s2->finished()) engine.step();
  } catch (const std::exception& e) {
    threw = true;  // 池过小的显式报错是允许的退路；不得静默算错或死锁。
    CHECK(std::string(e.what()).find("pool too small") != std::string::npos);
  }
  if (!threw) {
    CHECK(!s1->token_ids.empty());
    CHECK(!s2->token_ids.empty());
    // 两条序列都保留了同一份 mm 载荷。
    CHECK(s1->mm == mm);
    CHECK(s2->mm == mm);
  }
}

TEST(engine_text_only_regression) {
  LLMEngine engine(mm_engine_cfg(64),
                    create_model(fixture_dir("tiny_qwen35"), 128, false, 1));
  engine.build();
  std::vector<int> prompt = {10, 20, 30, 40};
  auto out1 = engine.generate(prompt, greedy(6));

  LLMEngine engine2(mm_engine_cfg(64),
                     create_model(fixture_dir("tiny_qwen35"), 128, false, 1));
  engine2.build();
  auto out2 = engine2.generate(prompt, greedy(6));
  CHECK_VEC_NEAR(out1, out2, 0.0f);
}

}  // namespace coffin
