// Coffin.cpp -- engine-level speculative decoding tests.
//
// 用自带 MTP 头的 tiny Qwen3.5 夹具跑投机调度，逐 token 对比投机与非投机贪心
// 输出；覆盖 spec_k=1/2/3、EOS / max_tokens 边界、前缀复用与多请求隔离，以及
// 缺 MTP 头 / 多序列时的清晰报错。测试不依赖大权重，夹具随仓库提交。

#include "test_util.hpp"

#include "coffin/engine.hpp"
#include "coffin/model.hpp"

#include <memory>
#include <set>
#include <string>
#include <vector>

using namespace coffin;

namespace {

std::string mtp_fixture() {
#ifdef COFFIN_TEST_DIR
  return std::string(COFFIN_TEST_DIR) + "/fixtures/tiny_qwen35_mtp";
#else
  return "../tests/fixtures/tiny_qwen35_mtp";
#endif
}

std::string dense_fixture() {
#ifdef COFFIN_TEST_DIR
  return std::string(COFFIN_TEST_DIR) + "/fixtures/tiny_qwen35";
#else
  return "../tests/fixtures/tiny_qwen35";
#endif
}

std::string q4exp_fixture() {
#ifdef COFFIN_TEST_DIR
  return std::string(COFFIN_TEST_DIR) + "/fixtures/tiny_qwen4exp";
#else
  return "../tests/fixtures/tiny_qwen4exp";
#endif
}

EngineConfig make_cfg(int spec_k, int max_num_seqs = 1) {
  EngineConfig cfg;
  cfg.max_seq = 64;
  cfg.block_size = 8;
  cfg.num_blocks = 16;
  cfg.prefix_cache = true;
  cfg.prefill_quantum = 64;
  cfg.max_num_batched_tokens = 64;
  cfg.max_num_seqs = max_num_seqs;
  cfg.spec_k = spec_k;
  return cfg;
}

// 跑一条请求；eos 为空时不设 EOS（跑到 max_tokens 为止）。
std::vector<int> run(const std::string& dir, int spec_k,
                     const std::vector<int>& prompt, int max_tokens,
                     std::string* reason = nullptr, const std::set<int>* eos = nullptr) {
  auto model = create_model(dir, 64, false, 1);
  LLMEngine engine(make_cfg(spec_k), std::move(model));
  engine.build();

  SamplingParams p;
  p.temperature = 0.0;  // 贪心
  p.max_tokens = max_tokens;
  if (eos) p.eos = *eos;
  return engine.generate(prompt, p, reason);
}

const std::vector<int> kPrompt = {1, 5, 9, 3, 7};

void expect_same_stream(const std::vector<int>& a, const std::vector<int>& b) {
  CHECK_EQ(a.size(), b.size());
  for (size_t i = 0; i < a.size(); ++i) CHECK_EQ(a[i], b[i]);
}

}  // namespace

// 投机贪心输出必须与同 prompt 非投机贪心输出逐 token 完全一致。
TEST(spec_matches_greedy_k1) {
  std::string r0, r1;
  auto plain = run(mtp_fixture(), 0, kPrompt, 12, &r0);
  auto spec = run(mtp_fixture(), 1, kPrompt, 12, &r1);
  expect_same_stream(plain, spec);
  CHECK_EQ(r0, r1);
}

TEST(spec_matches_greedy_k2) {
  auto plain = run(mtp_fixture(), 0, kPrompt, 12);
  auto spec = run(mtp_fixture(), 2, kPrompt, 12);
  expect_same_stream(plain, spec);
}

TEST(spec_matches_greedy_k3) {
  auto plain = run(mtp_fixture(), 0, kPrompt, 12);
  auto spec = run(mtp_fixture(), 3, kPrompt, 12);
  expect_same_stream(plain, spec);
}

// 投机统计可读：轮数、草稿份数、接受份数自洽。
TEST(spec_stats_recorded) {
  auto model = create_model(mtp_fixture(), 64, false, 1);
  LLMEngine engine(make_cfg(2), std::move(model));
  engine.build();

  SamplingParams p;
  p.temperature = 0.0;
  p.max_tokens = 10;
  engine.generate(kPrompt, p);

  LLMEngine::Stats st = engine.stats();
  CHECK(st.spec_steps > 0);
  CHECK_EQ(st.spec_drafted, st.spec_steps * 2);
  CHECK(st.spec_accepted >= 0);
  CHECK(st.spec_accepted <= st.spec_drafted);
}

// max_tokens 边界：投机与非投机都在同一长度截断，停因一致。
TEST(spec_max_tokens_boundary) {
  std::string r0, r2;
  auto plain = run(mtp_fixture(), 0, kPrompt, 4, &r0);
  auto spec = run(mtp_fixture(), 2, kPrompt, 4, &r2);
  expect_same_stream(plain, spec);
  CHECK_EQ(plain.size(), size_t(4));
  CHECK_EQ(r0, r2);
}

// EOS 边界：同一 EOS 集合下，投机与非投机停在同一个 token、同一个停因。
TEST(spec_eos_boundary) {
  const std::set<int> eos = {0, 20, 40};
  std::string r0, r1;
  auto plain = run(mtp_fixture(), 0, kPrompt, 12, &r0, &eos);
  auto spec = run(mtp_fixture(), 1, kPrompt, 12, &r1, &eos);
  expect_same_stream(plain, spec);
  CHECK_EQ(r0, r1);
}

// 同一引擎里两条顺序请求：前缀缓存命中 + 投机路径不串状态，输出各自与冷启动一致。
TEST(spec_two_requests_no_cross_state) {
  auto model = create_model(mtp_fixture(), 64, false, 1);
  LLMEngine engine(make_cfg(2), std::move(model));
  engine.build();

  SamplingParams p;
  p.temperature = 0.0;
  p.max_tokens = 8;

  auto* s1 = engine.add_request(kPrompt, p);
  while (!s1->finished()) engine.step();
  std::vector<int> out1(s1->token_ids.begin() + s1->num_prompt_tokens,
                        s1->token_ids.end());

  auto* s2 = engine.add_request(kPrompt, p);
  while (!s2->finished()) engine.step();
  std::vector<int> out2(s2->token_ids.begin() + s2->num_prompt_tokens,
                        s2->token_ids.end());

  expect_same_stream(out1, out2);

  // 冷启动对照：同 prompt 另起引擎，结果一致。
  auto cold = run(mtp_fixture(), 2, kPrompt, 8);
  expect_same_stream(out2, cold);
}

// 缺 MTP 权重的 Qwen3.5 checkpoint 开投机要清晰报错，不能静默跑普通路径。
TEST(spec_dense_qwen35_no_mtp_errors) {
  auto model = create_model(dense_fixture(), 64, false, 1);
  LLMEngine engine(make_cfg(1), std::move(model));
  CHECK_THROWS_AS(engine.build(), std::runtime_error);
}

// Qwen4-Exp 夹具没有 mtp.* 权重：开投机时构建阶段清晰报错。
TEST(spec_qwen4exp_no_mtp_errors) {
  auto model = create_model(q4exp_fixture(), 64, false, 1);
  LLMEngine engine(make_cfg(1), std::move(model));
  bool threw = false;
  try {
    engine.build();
  } catch (const std::runtime_error& e) {
    threw = true;
    CHECK(std::string(e.what()).find("MTP head") != std::string::npos);
  }
  CHECK(threw);
}

// 本端口投机只支持单流：max_num_seqs>1 时明确拒绝，不批量串状态。
TEST(spec_multi_seq_rejected) {
  auto model = create_model(mtp_fixture(), 64, false, 1);
  LLMEngine engine(make_cfg(1, /*max_num_seqs=*/2), std::move(model));
  CHECK_THROWS_AS(engine.build(), std::runtime_error);
}

namespace {

// 确定性白盒模型：主模型与草稿头都预测 ``(token + 1) % vocab``。草稿链与主模型
// 预测逐位一致，于是每轮草稿被全部接受，专门覆盖「接受草稿 + 前缀重放」这条
// 分支（真实随机权重夹具可能整轮拒绝，验收不到接受路径）。
class DeterministicSpecModel : public Model {
 public:
  explicit DeterministicSpecModel(int vocab = 16, int max_seq = 64)
      : vocab_(vocab), max_seq_(max_seq) {}

  std::string architecture() const override { return "deterministic-spec"; }
  int vocab_size() const override { return vocab_; }
  int max_seq() const override { return max_seq_; }
  int num_layers() const override { return 1; }
  bool supports_linear_states() const override { return true; }
  bool has_mtp() const override { return true; }
  bool supports_speculative() const override { return true; }

  void enable_paging(int num_blocks, int block_size, int rows) override {
    pool_ = std::make_unique<PagedKVCache>(1, 1, 4, num_blocks, block_size,
                                           max_seq_, rows);
  }
  PagedKVCache* paged_kv() override { return pool_.get(); }
  void reset() override { if (pool_) pool_->reset_row_table(0); }
  void reset_row(int row) override { if (pool_) pool_->reset_row_table(row); }

  std::vector<float> logits_for(int tok) const {
    std::vector<float> l(vocab_, -1e9f);
    l[(tok + 1) % vocab_] = 1.0f;
    return l;
  }

  std::vector<float> forward(const ForwardRequest& req) override {
    return logits_for(req.tokens.back());
  }

  VerifyResult verify_forward(const ForwardRequest& req, int keep,
                               bool /*want_hidden*/) override {
    VerifyResult vr;
    const int total = static_cast<int>(req.tokens.size());
    keep = std::max(1, std::min(keep, total));
    vr.logits.resize(keep);
    for (int j = 0; j < keep; ++j) {
      vr.logits[j] = logits_for(req.tokens[total - keep + j]);
    }
    return vr;
  }

  std::pair<std::vector<float>, std::vector<float>> mtp_step(
      const std::vector<float>& /*h_prev*/, int tok, int /*pos*/) override {
    return {std::vector<float>(hidden_, 0.0f), logits_for(tok)};
  }

  LinearStateSnapshot snapshot_linear_state(int /*row*/) override {
    return LinearStateSnapshot{};
  }
  void restore_linear_state(int /*row*/, const LinearStateSnapshot&) override {}

 private:
  int vocab_;
  int max_seq_;
  int hidden_ = 8;
  std::unique_ptr<PagedKVCache> pool_;
};

}  // namespace

// 全接受场景：投机输出仍是连续 +1 序列，与非投机贪心逐 token 一致，且接受数
// 等于草稿份数。
TEST(spec_full_acceptance_matches_greedy) {
  EngineConfig cfg = make_cfg(2);
  LLMEngine engine(cfg, std::make_unique<DeterministicSpecModel>());
  engine.build();

  SamplingParams p;
  p.temperature = 0.0;
  p.max_tokens = 8;
  auto spec = engine.generate({3}, p);

  LLMEngine::Stats st = engine.stats();
  CHECK(st.spec_steps > 0);
  CHECK_EQ(st.spec_accepted, st.spec_drafted);  // 草稿全部被接受

  std::vector<int> expected = {4, 5, 6, 7, 8, 9, 10, 11};
  CHECK_VEC_NEAR(spec, expected, 0.0f);

  // 非投机对照。
  EngineConfig cfg0 = make_cfg(0);
  LLMEngine engine0(cfg0, std::make_unique<DeterministicSpecModel>());
  engine0.build();
  auto plain = engine0.generate({3}, p);
  expect_same_stream(plain, spec);
}
