// Coffin.cpp -- engine parity tests: per-sequence row isolation, sampling seed,
// spec-decode temperature guard, streaming callback and penalty window.
#include "test_util.hpp"

#include "coffin/engine.hpp"
#include "coffin/kv_cache.hpp"
#include "coffin/model.hpp"

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

using namespace coffin;

namespace {

EngineConfig parity_cfg(int max_num_seqs, int num_blocks = 16) {
  EngineConfig cfg;
  cfg.max_seq = 256;
  cfg.block_size = 4;
  cfg.num_blocks = num_blocks;
  cfg.prefix_cache = false;  // 关掉 radix，隔离验证行级状态互不覆盖
  cfg.prefill_quantum = 64;
  cfg.max_num_batched_tokens = 64;
  cfg.snapshots = 8;
  cfg.snapshot_interval = 4;
  cfg.max_num_seqs = max_num_seqs;
  return cfg;
}

// 按行记账的假模型：每行保留自己喂过的 token，前向只读本行状态。
class ParityFake : public Model {
 public:
  explicit ParityFake(int vocab = 16, int max_seq = 256, int layers = 2)
      : vocab_(vocab), max_seq_(max_seq), layers_(layers) {}

  std::string architecture() const override { return "parity-fake"; }
  int vocab_size() const override { return vocab_; }
  int max_seq() const override { return max_seq_; }
  int num_layers() const override { return layers_; }
  bool supports_speculative() const override { return true; }
  bool has_mtp() const override { return true; }

  void enable_paging(int num_blocks, int block_size, int rows) override {
    rows_ = rows;
    row_tokens_.assign(rows, {});
    pool_ = std::make_unique<PagedKVCache>(layers_, 1, 4, num_blocks, block_size,
                                           max_seq_, rows);
  }
  PagedKVCache* paged_kv() override { return pool_.get(); }

  void reset() override {
    for (int r = 0; r < rows_; ++r) {
      row_tokens_[r].clear();
      if (pool_) pool_->reset_row_table(r);
    }
  }
  void reset_row(int row) override {
    if (row >= 0 && row < rows_) {
      row_tokens_[row].clear();
      if (pool_) pool_->reset_row_table(row);
    }
  }

  std::vector<float> forward(const ForwardRequest& req) override {
    if (req.row >= 0 && req.row < rows_) {
      row_tokens_[req.row].insert(row_tokens_[req.row].end(),
                                  req.tokens.begin(), req.tokens.end());
    }
    row_forward_rows.push_back(req.row);
    std::vector<float> logits(vocab_, -1e9f);
    int last = 0;
    if (req.row >= 0 && req.row < rows_ && !row_tokens_[req.row].empty()) {
      last = row_tokens_[req.row].back();
    }
    logits[(last + 1) % vocab_] = 1.0f;
    return logits;
  }

  VerifyResult verify_forward(const ForwardRequest& req, int keep,
                              bool want_hidden) override {
    last_keep = keep;
    verify_rows.push_back(req.row);
    return Model::verify_forward(req, keep, want_hidden);
  }

  std::pair<std::vector<float>, std::vector<float>> mtp_step_with_embed(
      const std::vector<float>&, int tok, int, bool) override {
    std::vector<float> hidden(4, 0.5f);
    std::vector<float> logits(vocab_, -1e9f);
    logits[(tok + 1) % vocab_] = 1.0f;
    return {hidden, logits};
  }

  LinearStateSnapshot snapshot_linear_state(int row) override {
    snapshot_rows_.push_back(row);
    LinearStateSnapshot snap;
    LinearLayerState ls;
    ls.layer = 0;
    ls.conv = {1.0f, 2.0f};
    ls.recurrent = {3.0f};
    snap.layers[0] = ls;
    return snap;
  }
  void restore_linear_state(int row, const LinearStateSnapshot&) override {
    restore_rows_.push_back(row);
  }

  int vocab_;
  int max_seq_;
  int layers_;
  int rows_ = 1;
  std::unique_ptr<PagedKVCache> pool_;
  std::vector<std::vector<int>> row_tokens_;
  std::vector<int> row_forward_rows;
  std::vector<int> verify_rows;
  std::vector<int> snapshot_rows_;
  std::vector<int> restore_rows_;
  int last_keep = 1;
};

bool row_belongs_to_seq(const std::vector<int>& row, const Sequence& s) {
  for (int t : row) {
    bool in = false;
    for (int x : s.token_ids) {
      if (x == t) { in = true; break; }
    }
    if (!in) return false;
  }
  return true;
}

// 0/1 等概率的平衡 logits：采样 RNG 真正参与选号，可复现性才有意义。
class BalancedFake : public Model {
 public:
  explicit BalancedFake(int vocab = 16) : vocab_(vocab) {}
  std::string architecture() const override { return "balanced-fake"; }
  int vocab_size() const override { return vocab_; }
  int max_seq() const override { return 256; }
  int num_layers() const override { return 1; }

  void enable_paging(int num_blocks, int block_size, int rows) override {
    pool_ = std::make_unique<PagedKVCache>(1, 1, 4, num_blocks, block_size, 256, rows);
  }
  PagedKVCache* paged_kv() override { return pool_.get(); }
  void reset() override { if (pool_) pool_->reset_row_table(0); }
  void reset_row(int row) override { if (pool_) pool_->reset_row_table(row); }

  std::vector<float> forward(const ForwardRequest&) override {
    std::vector<float> logits(vocab_, -1e9f);
    logits[0] = 1.0f;
    logits[1] = 1.0f;
    return logits;
  }
  LinearStateSnapshot snapshot_linear_state(int) override { return {}; }
  void restore_linear_state(int, const LinearStateSnapshot&) override {}

  int vocab_;
  std::unique_ptr<PagedKVCache> pool_;
};

}  // namespace

// 两条并发请求必须各占一行，行内状态互不覆盖；结束后行可被回收复用。
TEST(engine_row_isolation_two_concurrent) {
  EngineConfig cfg = parity_cfg(2, 16);
  auto fake = std::make_unique<ParityFake>();
  ParityFake* f = fake.get();
  LLMEngine engine(cfg, std::move(fake));
  engine.build();

  SamplingParams p;
  p.temperature = 0.0;
  p.max_tokens = 4;
  auto* a = engine.add_request({1, 2, 3}, p);
  auto* b = engine.add_request({10, 11, 12}, p);

  // 两条请求按预算先后准入；等两条都认领到行（结束后行才归还，故须在活跃期检查）。
  int steps = 0;
  while ((a->row < 0 || b->row < 0) && steps < 20) {
    engine.step();
    ++steps;
  }

  const int ra = a->row;
  const int rb = b->row;
  CHECK(ra >= 0 && ra < 2);
  CHECK(rb >= 0 && rb < 2);
  CHECK(ra != rb);

  // 每行只喂进自己序列的 token，另一序列的 prompt 不得串进本行记账。
  CHECK(row_belongs_to_seq(f->row_tokens_[ra], *a));
  CHECK(row_belongs_to_seq(f->row_tokens_[rb], *b));
  for (int t : f->row_tokens_[ra]) CHECK(t != 10 && t != 11 && t != 12);

  while (!a->finished() || !b->finished()) engine.step();

  // 结束后行被归还：新请求活跃期拿到 0/1 中的一个空闲行，无异常。
  auto* c = engine.add_request({4, 5}, p);
  while (c->row < 0) engine.step();
  CHECK(c->row == 0 || c->row == 1);
  while (!c->finished()) engine.step();
}

// 同一 seed 在两个独立引擎上必须复现相同采样流。
TEST(engine_seed_determinism) {
  auto run_with_seed = [](uint64_t seed) {
    EngineConfig cfg = parity_cfg(1, 8);
    LLMEngine engine(cfg, std::make_unique<BalancedFake>());
    engine.build();
    SamplingParams p;
    p.temperature = 1.0;
    p.top_p = 1.0;
    p.max_tokens = 8;
    p.seed = seed;
    return engine.generate({5, 7, 2}, p);
  };

  const auto o1 = run_with_seed(7);
  const auto o2 = run_with_seed(7);
  CHECK_EQ(o1.size(), o2.size());
  for (size_t i = 0; i < o1.size(); ++i) CHECK_EQ(o1[i], o2[i]);
}

// 温度 > 0 退回普通解码（校验宽度 1）；只有贪心（温度 <= 0）才走投机（宽度 K+1）。
TEST(engine_spec_temp_guard) {
  EngineConfig cfg_hot = parity_cfg(1, 16);
  cfg_hot.spec_k = 1;
  auto f_hot = std::make_unique<ParityFake>();
  ParityFake* hot = f_hot.get();
  LLMEngine e_hot(cfg_hot, std::move(f_hot));
  e_hot.build();
  SamplingParams hot_p;
  hot_p.temperature = 1.0;
  hot_p.max_tokens = 4;
  auto* s_hot = e_hot.add_request({1, 2, 3}, hot_p);
  while (!s_hot->finished()) e_hot.step();
  CHECK_EQ(hot->last_keep, 1);

  EngineConfig cfg_cold = parity_cfg(1, 16);
  cfg_cold.spec_k = 1;
  auto f_cold = std::make_unique<ParityFake>();
  ParityFake* cold = f_cold.get();
  LLMEngine e_cold(cfg_cold, std::move(f_cold));
  e_cold.build();
  SamplingParams cold_p;
  cold_p.temperature = 0.0;
  cold_p.max_tokens = 4;
  auto* s_cold = e_cold.add_request({1, 2, 3}, cold_p);
  while (!s_cold->finished()) e_cold.step();
  CHECK_EQ(cold->last_keep, 2);
}

// 带回调的 generate：回调收到的 token 与返回流逐 token 一致。
TEST(engine_stream_callback_collects_tokens) {
  EngineConfig cfg = parity_cfg(1, 8);
  LLMEngine engine(cfg, std::make_unique<ParityFake>());
  engine.build();

  SamplingParams p;
  p.temperature = 0.0;
  p.max_tokens = 5;
  std::vector<int> cb;
  const auto out = engine.generate({5, 7, 2}, p, [&](int t) { cb.push_back(t); });
  CHECK_EQ(out.size(), cb.size());
  for (size_t i = 0; i < out.size(); ++i) CHECK_EQ(out[i], cb[i]);
}

// stream(Sequence*) 驱动到结束，只回调该序列自己的 token。
TEST(engine_stream_sequence) {
  EngineConfig cfg = parity_cfg(1, 8);
  LLMEngine engine(cfg, std::make_unique<ParityFake>());
  engine.build();

  SamplingParams p;
  p.temperature = 0.0;
  p.max_tokens = 5;
  auto* s = engine.add_request({5, 7, 2}, p);
  std::vector<int> cb;
  engine.stream(s, [&](int t) { cb.push_back(t); });
  CHECK(s->finished());
  CHECK_EQ(cb.size(), static_cast<size_t>(s->num_generated()));
}

// 惩罚窗口只取最近 1024 个 token（对齐 Python Sequence.penalty_ids）。
TEST(engine_penalty_window_last_1024) {
  Sequence s;
  for (int i = 1; i <= 1030; ++i) s.token_ids.push_back(i);
  const auto w = penalty_window_ids(s);
  CHECK_EQ(w.size(), size_t(1024));
  CHECK_EQ(w.front(), 7);
  CHECK_EQ(w.back(), 1030);

  Sequence short_s;
  short_s.token_ids = {1, 2, 3};
  const auto w2 = penalty_window_ids(short_s);
  CHECK_EQ(w2.size(), size_t(3));
}
