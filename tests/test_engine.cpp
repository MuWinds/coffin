// Coffin.cpp -- engine tests with a self-contained FakeModel (no Qwen35 dependency).
#include "test_util.hpp"

#include "coffin/engine.hpp"
#include "coffin/kv_cache.hpp"
#include "coffin/model.hpp"

#include <chrono>
#include <memory>
#include <string>
#include <vector>

using namespace coffin;

namespace {

// Tiny deterministic model: argmax next token = (last token + 1) mod vocab.
// Logits depend only on the token stream, so a prefix-reused second run must
// produce identical output without re-running the shared prefix.
class FakeModel : public Model {
 public:
  explicit FakeModel(int vocab = 16, int max_seq = 256, int layers = 2)
      : vocab_(vocab), max_seq_(max_seq), layers_(layers) {}

  std::string architecture() const override { return "fake"; }
  int vocab_size() const override { return vocab_; }
  int max_seq() const override { return max_seq_; }
  int num_layers() const override { return layers_; }
  bool supports_linear_states() const override { return true; }

  void enable_paging(int num_blocks, int block_size, int rows) override {
    pool_ = std::make_unique<PagedKVCache>(layers_, 1, 4, num_blocks, block_size,
                                           max_seq_, rows);
  }
  PagedKVCache* paged_kv() override { return pool_.get(); }

  void reset() override {
    if (pool_) pool_->reset_row_table(0);
  }
  void reset_row(int row) override {
    if (pool_) pool_->reset_row_table(row);
  }

  std::vector<float> forward(const ForwardRequest& req) override {
    ++forward_calls;
    forward_tokens += static_cast<int>(req.tokens.size());
    history_.insert(history_.end(), req.tokens.begin(), req.tokens.end());
    std::vector<float> logits(vocab_, -1e9f);
    const int last = history_.back();
    logits[(last + 1) % vocab_] = 1.0f;
    return logits;
  }

  LinearStateSnapshot snapshot_linear_state(int /*row*/) override {
    ++snapshot_calls;
    LinearStateSnapshot snap;
    LinearLayerState ls;
    ls.layer = 0;
    ls.conv = {1.0f, 2.0f};
    ls.recurrent = {3.0f};
    snap.layers[0] = ls;
    last_snap_ = snap;
    return snap;
  }

  void restore_linear_state(int /*row*/, const LinearStateSnapshot& s) override {
    ++restore_calls;
    last_snap_ = s;
  }

  int forward_calls = 0;
  int forward_tokens = 0;
  int snapshot_calls = 0;
  int restore_calls = 0;

 private:
  int vocab_;
  int max_seq_;
  int layers_;
  std::unique_ptr<PagedKVCache> pool_;
  std::vector<int> history_;
  LinearStateSnapshot last_snap_;
};

EngineConfig make_cfg(int block_size = 4, int num_blocks = 8,
                      bool prefix_cache = true, int prefill_quantum = 64) {
  EngineConfig cfg;
  cfg.max_seq = 256;
  cfg.block_size = block_size;
  cfg.num_blocks = num_blocks;
  cfg.prefix_cache = prefix_cache;
  cfg.prefill_quantum = prefill_quantum;
  cfg.max_num_batched_tokens = 64;
  cfg.snapshots = 8;
  cfg.snapshot_interval = 4;  // small interval so the 4-token prefix is snapshotted
  return cfg;
}

SamplingParams greedy_params(int max_tokens) {
  SamplingParams p;
  p.temperature = 0.0;
  p.max_tokens = max_tokens;
  return p;
}

}  // namespace

TEST(greedy_deterministic) {
  EngineConfig cfg = make_cfg();
  LLMEngine engine(cfg, std::make_unique<FakeModel>());
  engine.build();

  auto out1 = engine.generate({5, 7, 2}, greedy_params(6));
  std::vector<int> expected = {3, 4, 5, 6, 7, 8};
  CHECK_EQ(out1.size(), expected.size());
  CHECK_VEC_NEAR(out1, expected, 0.0f);

  // A fresh engine with the same model must produce the same greedy stream.
  EngineConfig cfg2 = make_cfg();
  LLMEngine engine2(cfg2, std::make_unique<FakeModel>());
  engine2.build();
  auto out2 = engine2.generate({5, 7, 2}, greedy_params(6));
  CHECK_VEC_NEAR(out2, expected, 0.0f);
}

TEST(max_tokens_limit) {
  EngineConfig cfg = make_cfg();
  LLMEngine engine(cfg, std::make_unique<FakeModel>());
  engine.build();

  std::string reason;
  auto out = engine.generate({5, 7, 2}, greedy_params(3), &reason);
  CHECK_EQ(out.size(), size_t(3));
  CHECK_EQ(out[0], 3);
  CHECK_EQ(out[1], 4);
  CHECK_EQ(out[2], 5);
  CHECK_EQ(reason, std::string("length"));
}

TEST(eos_stop) {
  EngineConfig cfg = make_cfg();
  LLMEngine engine(cfg, std::make_unique<FakeModel>());
  engine.build();

  SamplingParams p = greedy_params(10);
  p.eos = {4};  // sequence goes 3 -> 4, so eos hits on the second token
  std::string reason;
  auto out = engine.generate({5, 7, 2}, p, &reason);
  CHECK_EQ(out.size(), size_t(1));
  CHECK_EQ(out[0], 3);
  CHECK_EQ(reason, std::string("eos"));
}

TEST(greedy_handles_ties_and_partial_vectors) {
  class TiedLogits : public FakeModel {
   public:
    TiedLogits() : FakeModel(19) {}
    std::vector<float> forward(const ForwardRequest& req) override {
      std::vector<float> v(19, -4.f);
      if (req.tokens.back() == 1) v[7] = v[8] = v[18] = 2.f;
      else v[18] = 3.f;
      return v;
    }
  };
  LLMEngine engine(make_cfg(4, 8, false), std::make_unique<TiedLogits>());
  engine.build();
  const auto out = engine.generate({1}, greedy_params(2));
  CHECK(out == std::vector<int>({7, 18}));
}

TEST(uncached_prefill_only_splits_at_budget) {
  for (int quantum : {4, 64}) {
    LLMEngine engine(make_cfg(4, 8, false, quantum), std::make_unique<FakeModel>());
    engine.build();
    auto* model = static_cast<FakeModel*>(engine.model());
    auto result = engine.generate({1, 2, 3, 4, 5, 6, 7, 8, 9}, greedy_params(1));
    CHECK_EQ(result.front(), 10);
    CHECK_EQ(model->forward_tokens, 9);
    CHECK_EQ(model->forward_calls, quantum == 4 ? 3 : 1);
    CHECK_EQ(model->snapshot_calls, 0);
  }
}

TEST(chunked_prefill_matches_atomic) {
  // Small quantum: prefill is split across multiple steps.
  EngineConfig cfg_chunk = make_cfg(4, 8, true, 2);
  LLMEngine engine_chunk(cfg_chunk, std::make_unique<FakeModel>());
  engine_chunk.build();

  auto* fake_chunk = static_cast<FakeModel*>(engine_chunk.model());
  const std::vector<int> prompt = {1, 2, 3, 4, 5, 6, 7, 8};
  auto out_chunk = engine_chunk.generate(prompt, greedy_params(4));

  // Atomic quantum: one prefill forward for the whole prompt. Checkpoint spacing
// is raised to the quantum as well: fine-grained checkpoints intentionally end
// a forward on every grid block, which would split the prompt again.
  EngineConfig cfg_atomic = make_cfg(4, 8, true, 64);
  cfg_atomic.snapshot_interval = 64;
  LLMEngine engine_atomic(cfg_atomic, std::make_unique<FakeModel>());
  engine_atomic.build();
  auto* fake_atomic = static_cast<FakeModel*>(engine_atomic.model());
  auto out_atomic = engine_atomic.generate(prompt, greedy_params(4));

  // Same logits at the last prompt token -> same generated stream.
  CHECK_VEC_NEAR(out_chunk, out_atomic, 0.0f);
  CHECK(out_chunk.size() == out_atomic.size());
  // Chunked path issues more forwards to cover the same prompt.
  CHECK(fake_chunk->forward_calls > fake_atomic->forward_calls);
}

TEST(prefix_reuse) {
  EngineConfig cfg = make_cfg(4, 8, true, 64);
  auto fake = std::make_unique<FakeModel>();
  FakeModel* fake_ptr = fake.get();
  LLMEngine engine(cfg, std::move(fake));
  engine.build();

  const std::vector<int> prompt = {9, 3, 1, 7, 5, 2};

  // Cold run: nothing cached yet.
  auto out1 = engine.generate(prompt, greedy_params(4));
  const int first_tokens = fake_ptr->forward_tokens;
  CHECK(first_tokens >= 1);

  // Warm run: the block-aligned prefix should be matched and restored.
  auto* seq2 = engine.add_request(prompt, greedy_params(4));
  while (!seq2->finished()) engine.step();

  CHECK(seq2->matched > 0);
  CHECK(fake_ptr->restore_calls > 0);
  CHECK(fake_ptr->snapshot_calls > 0);

  std::vector<int> out2(seq2->token_ids.begin() + seq2->num_prompt_tokens,
                        seq2->token_ids.end());
  CHECK_VEC_NEAR(out2, out1, 0.0f);

  // Warm run reuses the prefix, so it feeds fewer tokens to the model.
  CHECK(fake_ptr->forward_tokens - first_tokens < first_tokens);
}

TEST(prefix_reuse_last_block_checkpoint) {
  // Checkpoints land on the snapshot grid (8, 16) and on the prompt's last full
  // block boundary (20): a follow-up that extends the prompt must reuse all 20
  // tokens, not just the last grid point.
  EngineConfig cfg = make_cfg(4, 16, true, 64);
  cfg.snapshot_interval = 8;
  LLMEngine engine(cfg, std::make_unique<FakeModel>());
  engine.build();

  std::vector<int> prompt;
  for (int i = 0; i < 20; ++i) prompt.push_back((i % 7) + 1);
  engine.generate(prompt, greedy_params(3));

  std::vector<int> follow = prompt;
  follow.push_back(2);
  follow.push_back(3);
  follow.push_back(4);
  auto* seq = engine.add_request(follow, greedy_params(3));
  while (!seq->finished()) engine.step();
  CHECK_EQ(seq->matched, 20);
}

TEST(blocks_released_after_finish) {
  EngineConfig cfg = make_cfg(4, 8, true, 64);
  LLMEngine engine(cfg, std::make_unique<FakeModel>());
  engine.build();

  auto out = engine.generate({9, 3, 1, 7, 5, 2}, greedy_params(4));
  (void)out;

  // Finished sequence released its own blocks; cached prefix blocks remain.
  LLMEngine::Stats st = engine.stats();
  CHECK(st.cached_blocks > 0);
  CHECK_EQ(st.blocks_used, st.cached_blocks);

  engine.clear_prefix_cache();
  st = engine.stats();
  CHECK_EQ(st.cached_blocks, 0);
  CHECK_EQ(st.blocks_used, 0);
}

TEST(timeout_stop) {
  EngineConfig cfg = make_cfg();
  LLMEngine engine(cfg, std::make_unique<FakeModel>());
  engine.build();

  SamplingParams p = greedy_params(10);
  // Deadline already in the past -> retired on the first step.
  p.deadline = std::chrono::duration<double>(
                   std::chrono::steady_clock::now().time_since_epoch())
                   .count() - 1.0;

  std::string reason;
  auto out = engine.generate({5, 7, 2}, p, &reason);
  CHECK(out.empty());
  CHECK_EQ(reason, std::string("timeout"));
  CHECK_EQ(engine.num_unfinished(), size_t(0));
}

TEST(preempt_or_explicit_pool_error) {
  // Tiny pool: one block cannot hold the prompt. The engine must not hang: it
  // either finishes the over-capacity prompts with stop_reason "length" or
  // fails with an explicit "pool too small" error. Hanging/deadlocking without
  // reporting is what we must not do.
  EngineConfig cfg = make_cfg(4, 1, true, 64);
  LLMEngine engine(cfg, std::make_unique<FakeModel>());
  engine.build();

  SamplingParams p = greedy_params(10);
  auto* s1 = engine.add_request({1, 2, 3, 4, 5, 6}, p);
  auto* s2 = engine.add_request({7, 8, 9, 10, 11, 12}, p);

  bool threw = false;
  try {
    int guard = 0;
    while (!s1->finished() || !s2->finished()) {
      engine.step();
      CHECK(++guard < 1000);
    }
  } catch (const std::exception& e) {
    threw = true;
    // The explicit error message must identify the pool-size problem.
    CHECK(std::string(e.what()).find("pool too small") != std::string::npos);
  }
  if (!threw) {
    CHECK(s1->finished());
    CHECK(s2->finished());
    CHECK_EQ(s1->stop_reason, std::string("length"));
    CHECK_EQ(s2->stop_reason, std::string("length"));
    CHECK_EQ(engine.num_unfinished(), size_t(0));
  }
}

TEST(spec_k_rejected) {
  EngineConfig cfg = make_cfg();
  cfg.spec_k = 1;
  LLMEngine engine(cfg, std::make_unique<FakeModel>());
  CHECK_THROWS(engine.build());
}

TEST(engine_accessors) {
  EngineConfig cfg = make_cfg();
  LLMEngine engine(cfg, std::make_unique<FakeModel>());
  engine.build();

  CHECK_EQ(engine.config().block_size, 4);
  CHECK(engine.model() != nullptr);
  CHECK_EQ(engine.eos().size(), size_t(0));
  engine.set_eos({3, 5});
  CHECK_EQ(engine.eos().count(3), size_t(1));
  CHECK_EQ(engine.eos().count(5), size_t(1));
  CHECK_EQ(engine.num_unfinished(), size_t(0));
}
