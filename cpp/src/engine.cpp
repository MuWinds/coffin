// Coffin.cpp -- request-driven inference engine (ports engine/{config,sequence,
// scheduler,llm_engine,model_runner,prefix_engine}.py).
//
// The engine drives the model only through the Model interface in model.hpp:
// forward(ForwardRequest) -> last-token logits, reset/reset_row,
// snapshot_linear_state/restore_linear_state, enable_paging/paged_kv.

#include "coffin/engine.hpp"

#include "coffin/mm.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_set>

namespace coffin {

// ---------------------------------------------------------------------------
// EngineConfig
// ---------------------------------------------------------------------------

void EngineConfig::finalize() {
  if (block_size <= 0) throw std::runtime_error("EngineConfig: block_size must be > 0");
  if (chunk <= 0) throw std::runtime_error("EngineConfig: chunk must be > 0");
  if (prefill_quantum <= 0) throw std::runtime_error("EngineConfig: prefill_quantum must be > 0");
  if (max_num_batched_tokens <= 0) {
    throw std::runtime_error("EngineConfig: max_num_batched_tokens must be > 0");
  }
  if (max_seq <= 0) throw std::runtime_error("EngineConfig: max_seq must be > 0");
  if (max_num_seqs < 1) max_num_seqs = 1;

  // A quantum is never smaller than one block (mirrors Scheduler).
  prefill_quantum = std::max(prefill_quantum, block_size);

  if (num_blocks < 0) {
    num_blocks = (max_seq + block_size - 1) / block_size;
  }
}

// ---------------------------------------------------------------------------
// LLMEngine::Impl
// ---------------------------------------------------------------------------

struct LLMEngine::Impl {
  EngineConfig cfg;
  std::unique_ptr<Model> model;
  std::unique_ptr<BlockManager> bm;
  std::deque<Sequence> seqs;
  std::set<int> eos;

  int next_id = 1;
  bool built = false;

  int n_requests = 0;
  int n_prompt_tokens = 0;
  int n_generated = 0;
  int n_preempted = 0;
  int last_matched = 0;
  int stalled_steps = 0;

  std::unordered_set<Sequence*> preempted_step;
  // Per-sequence linear-state snapshots at block boundaries, keyed by seq id.
  std::map<int, std::map<int, std::shared_ptr<const LinearStateSnapshot>>> states_by_seq;

  std::mt19937_64 rng{std::random_device{}()};

  static constexpr int kNoProgressLimit = 200;

  // ---- internal helpers (methods on Impl, so the public header stays frozen) ----
  void finish_seq(Sequence& s, const std::string& reason);
  void release_seq(Sequence& s);
  bool has_radix() const { return bm && bm->has_radix(); }

  void begin_prefill(Sequence& s);
  void insert_prefix(Sequence& s);
  void preempt(Sequence& v);
  bool ensure_capacity(Sequence& s, int num_tokens);
  void record_snapshot(Sequence& s, int done);

  int sample(const std::vector<float>& logits, const Sequence& s);
  void commit_token(Sequence& s, int tok, std::vector<EngineEvent>& events);
  void run_decode(Sequence& s, std::vector<EngineEvent>& events);
  void run_prefill(Sequence& s, int budget, std::vector<EngineEvent>& events);
};

// ---------------------------------------------------------------------------
// Impl helper definitions
// ---------------------------------------------------------------------------

void LLMEngine::Impl::finish_seq(Sequence& s, const std::string& reason) {
  s.status = SequenceStatus::FINISHED;
  s.stop_reason = reason;
  s.has_stop_reason = true;
}

void LLMEngine::Impl::release_seq(Sequence& s) {
  if (bm) bm->release(s.block_table);
  model->reset_row(0);
}

namespace {

// 为前缀 ``[0, len)`` 生成媒体 id 键；纯文本全 0。不同图片的相同占位 token 会被
// 不同 digest 派生的 id 隔开，避免错误命中共享前缀。
std::vector<std::int64_t> media_key_for(const Sequence& s, int len) {
  std::vector<std::int64_t> ids(len, 0);
  if (!s.mm || !s.mm->has_image()) return ids;
  const std::vector<std::int64_t> full = media_ids(*s.mm);
  for (int i = 0; i < len && i < static_cast<int>(full.size()); ++i) ids[i] = full[i];
  return ids;
}

}  // namespace

void LLMEngine::Impl::begin_prefill(Sequence& s) {
  model->reset_row(0);
  // Release any blocks held from a previous (preempted) admission before the
  // prefix match adopts shared blocks.
  if (!s.block_table.empty()) bm->release(s.block_table);

  if (has_radix()) {
    // Match on prompt minus the last token (the one whose logits we sample).
    std::vector<std::int64_t> key;
    key.reserve(s.token_ids.size() > 1 ? s.token_ids.size() - 1 : 0);
    for (size_t i = 0; i + 1 < s.token_ids.size(); ++i) {
      key.push_back(s.token_ids[i]);
    }
    const std::vector<std::int64_t> media = media_key_for(s, static_cast<int>(key.size()));
    const bool require_states = model->supports_linear_states();
    MatchResult m = bm->match_prefix(key, require_states, &media);

    // A match without a state snapshot is not adoptable for a hybrid model:
    // the KV blocks belong to a prefix whose recurrent state we cannot
    // restore. Treat it as a miss.
    const bool adopt =
        !m.blocks.empty() && (!require_states || static_cast<bool>(m.states));
    if (adopt) {
      s.block_table = m.blocks;
      s.matched = m.matched_len;
      if (m.states) model->restore_linear_state(0, *m.states);
    } else {
      s.block_table.clear();
      s.matched = 0;
    }
  } else {
    s.block_table.clear();
    s.matched = 0;
  }

  s.prefill_cursor = s.matched;
  s.num_cached_tokens = s.matched;
  s.prefill_started = true;
  last_matched = s.matched;
}

void LLMEngine::Impl::insert_prefix(Sequence& s) {
  if (!has_radix()) return;
  const int bs = cfg.block_size;
  const int full = std::min(s.prefill_cursor, (s.num_tokens() / bs) * bs);
  if (full <= 0) return;

  std::vector<std::int64_t> key;
  key.reserve(full);
  for (int i = 0; i < full; ++i) key.push_back(s.token_ids[i]);

  std::vector<int> blocks;
  blocks.reserve(full / bs);
  for (int i = 0; i < full / bs; ++i) blocks.push_back(s.block_table[i]);

  auto it = states_by_seq.find(s.id);
  const auto& states =
      it == states_by_seq.end()
          ? std::map<int, std::shared_ptr<const LinearStateSnapshot>>{}
          : it->second;
  const std::vector<std::int64_t> media = media_key_for(s, full);
  bm->insert(key, blocks, states, &media);
}

void LLMEngine::Impl::preempt(Sequence& v) {
  // Cache whatever prefix has already been computed before releasing blocks.
  insert_prefix(v);
  bm->release(v.block_table);
  model->reset_row(0);

  v.status = SequenceStatus::WAITING;
  v.prefill_cursor = 0;
  v.prefill_started = false;
  v.num_cached_tokens = 0;
  v.matched = 0;
  states_by_seq.erase(v.id);

  preempted_step.insert(&v);
  n_preempted++;
}

bool LLMEngine::Impl::ensure_capacity(Sequence& s, int num_tokens) {
  BlockManager& b = *bm;
  const int bs = b.block_size();
  const int held = static_cast<int>(s.block_table.size()) * bs;
  const int need = std::max(0, (num_tokens - held + bs - 1) / bs);
  if (need <= 0) return true;

  b.reserve(need);  // evict cached prefixes first
  for (int round = 0; round <= static_cast<int>(seqs.size()); ++round) {
    if (b.num_free() >= need) break;
    Sequence* victim = nullptr;
    int best_blocks = -1;
    for (auto& v : seqs) {
      if (v.finished()) continue;
      if (&v == &s) continue;
      if (preempted_step.count(&v)) continue;
      if (v.block_table.empty()) continue;
      const bool prefilling = v.status == SequenceStatus::PREFILLING;
      int score = static_cast<int>(v.block_table.size()) * 4 + (prefilling ? 1000 : 0);
      if (score > best_blocks) {
        best_blocks = score;
        victim = &v;
      }
    }
    if (!victim) return false;
    preempt(*victim);
    b.reserve(need);
  }
  if (b.num_free() < need) return false;
  b.ensure_blocks(s.block_table, num_tokens);
  return true;
}

void LLMEngine::Impl::record_snapshot(Sequence& s, int done) {
  if (done <= 0) return;
  const int bs = cfg.block_size;
  if (done % bs != 0) return;
  if (done > s.num_prompt_tokens) return;

  auto snap = std::make_shared<LinearStateSnapshot>(model->snapshot_linear_state(0));
  auto& states = states_by_seq[s.id];
  states[done] = snap;

  // Trim to the snapshot budget; the matched endpoint snapshot is kept.
  while (static_cast<int>(states.size()) > cfg.snapshots) {
    auto it = states.begin();
    if (it->first == s.matched) ++it;
    if (it == states.end()) break;
    states.erase(it);
  }
}

int LLMEngine::Impl::sample(const std::vector<float>& logits, const Sequence& s) {
  const SamplingParams& p = s.params;
  std::vector<float> x = logits;

  if (p.presence_penalty > 0.0) {
    std::set<int> history(s.token_ids.begin(), s.token_ids.end());
    for (int id : history) {
      if (id >= 0 && id < static_cast<int>(x.size())) {
        x[id] -= static_cast<float>(p.presence_penalty);
      }
    }
  }

  auto argmax = [&]() {
    int best = 0;
    float bv = x[0];
    for (int i = 1; i < static_cast<int>(x.size()); ++i) {
      if (x[i] > bv) {
        bv = x[i];
        best = i;
      }
    }
    return best;
  };

  if (p.temperature <= 0.0) return argmax();

  for (auto& v : x) v = static_cast<float>(v / p.temperature);

  const int vocab = static_cast<int>(x.size());
  std::vector<int> idx(vocab);
  std::iota(idx.begin(), idx.end(), 0);
  if (p.top_k > 0 && p.top_k < vocab) {
    std::partial_sort(idx.begin(), idx.begin() + p.top_k, idx.end(),
                      [&](int a, int b) { return x[a] > x[b]; });
    idx.resize(p.top_k);
  } else {
    std::sort(idx.begin(), idx.end(), [&](int a, int b) { return x[a] > x[b]; });
  }

  // Softmax over the kept candidates.
  float mx = -std::numeric_limits<float>::infinity();
  for (int i : idx) mx = std::max(mx, x[i]);
  double sum = 0.0;
  std::vector<std::pair<float, int>> cand;
  cand.reserve(idx.size());
  for (int i : idx) {
    float e = std::exp(x[i] - mx);
    cand.push_back({e, i});
    sum += e;
  }
  for (auto& c : cand) c.first = static_cast<float>(c.first / sum);

  // Top-p nucleus (probabilities already in descending order).
  std::vector<int> keep;
  std::vector<float> keep_p;
  double cum = 0.0;
  for (const auto& c : cand) {
    const bool inside = (p.top_p >= 1.0) || keep.empty() || (cum < p.top_p);
    if (inside) {
      keep.push_back(c.second);
      keep_p.push_back(c.first);
    }
    cum += c.first;
  }
  if (keep.empty()) return argmax();

  double ksum = 0.0;
  for (float pr : keep_p) ksum += pr;
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  const double u = u01(rng);
  double acc = 0.0;
  for (size_t i = 0; i < keep.size(); ++i) {
    acc += keep_p[i] / ksum;
    if (u <= acc) return keep[i];
  }
  return keep.back();
}

void LLMEngine::Impl::commit_token(Sequence& s, int tok,
                                   std::vector<EngineEvent>& events) {
  const SamplingParams& p = s.params;
  if (!p.ignore_eos && p.eos.count(tok)) {
    finish_seq(s, "eos");
    release_seq(s);
    events.push_back(EngineEvent{&s, -1, false, true});
    return;
  }
  s.token_ids.push_back(tok);
  n_generated++;
  if (s.num_generated() >= p.max_tokens) {
    finish_seq(s, "length");
    release_seq(s);
    events.push_back(EngineEvent{&s, tok, true, true});
    return;
  }
  events.push_back(EngineEvent{&s, tok, true, false});
}

void LLMEngine::Impl::run_decode(Sequence& s, std::vector<EngineEvent>& events) {
  if (!ensure_capacity(s, s.num_cached_tokens + 1)) return;
  bm->assign(s.block_table, 0);

  ForwardRequest req;
  req.tokens.push_back(s.token_ids[s.num_cached_tokens]);
  req.start_pos = s.num_cached_tokens;
  req.row = 0;
  req.slot_row = bm->pool().slot_row(0);
  req.mm = s.mm;
  req.rope_delta = s.mm ? s.mm->rope_delta : 0;
  std::vector<float> logits = model->forward(req);

  const int tok = sample(logits, s);
  commit_token(s, tok, events);
  ++s.num_cached_tokens;
}

void LLMEngine::Impl::run_prefill(Sequence& s, int budget,
                                  std::vector<EngineEvent>& events) {
  if (!s.prefill_started) begin_prefill(s);
  if (s.finished()) return;
  if (s.status == SequenceStatus::WAITING) s.status = SequenceStatus::PREFILLING;

  const int total = s.num_tokens();
  const int remaining = total - s.prefill_cursor;
  if (remaining <= 0) return;

  const int chunk = std::min({cfg.prefill_quantum, remaining, budget});
  if (chunk <= 0) return;
  const int start_cursor = s.prefill_cursor;
  const int end = std::min(total, start_cursor + chunk);
  if (!ensure_capacity(s, end)) return;  // leave for a later step
  bm->assign(s.block_table, 0);

  ForwardRequest req;
  req.tokens.reserve(end - start_cursor);
  for (int i = start_cursor; i < end; ++i) {
    req.tokens.push_back(s.token_ids[i]);
  }
  req.start_pos = start_cursor;
  req.row = 0;
  req.slot_row = bm->pool().slot_row(0);
  req.mm = s.mm;
  req.rope_delta = s.mm ? s.mm->rope_delta : 0;
  std::vector<float> logits = model->forward(req);

  s.prefill_cursor = end;
  s.num_cached_tokens = end;
  // Snapshot at block-aligned boundaries crossed by this chunk; the interval
  // is rounded up to whole blocks (mirrors the Python prefix runner).
  const int bs = cfg.block_size;
  const int snap_step = std::max(bs, (cfg.snapshot_interval / bs) * bs);
  for (int b = ((start_cursor / bs) + 1) * bs; b <= end; b += snap_step) {
    record_snapshot(s, b);
  }

  if (end < total) return;  // prompt not finished: no event this step

  insert_prefix(s);
  s.status = SequenceStatus::RUNNING;
  s.num_cached_tokens = total;
  const int tok = sample(logits, s);
  commit_token(s, tok, events);
}

// ---------------------------------------------------------------------------
// Construction / build
// ---------------------------------------------------------------------------

LLMEngine::LLMEngine(const EngineConfig& cfg, std::unique_ptr<Model> model)
    : impl_(std::make_unique<Impl>()) {
  impl_->cfg = cfg;
  impl_->cfg.finalize();
  impl_->model = std::move(model);
}

LLMEngine::~LLMEngine() = default;

void LLMEngine::build() {
  if (impl_->built) return;  // idempotent: do not re-enable paging twice
  if (impl_->cfg.spec_k > 0) {
    throw std::runtime_error(
        "speculative decoding not migrated: spec_k must be 0 in v0.1");
  }
  // Always build the paged pool (forward writes K/V through the slot table),
  // attaching the radix prefix tree only when prefix caching is enabled.
  impl_->bm = std::make_unique<BlockManager>(
      BlockManager::attach(*impl_->model, impl_->cfg.num_blocks,
                           impl_->cfg.block_size, impl_->cfg.snapshots,
                           impl_->cfg.prefix_cache));
  impl_->model->reset();
  impl_->built = true;
}

// ---------------------------------------------------------------------------
// Request admission
// ---------------------------------------------------------------------------

Sequence* LLMEngine::add_request(const std::vector<int>& token_ids,
                                 const SamplingParams& params) {
  return add_request(token_ids, params, nullptr);
}

Sequence* LLMEngine::add_request(const std::vector<int>& token_ids,
                                 const SamplingParams& params,
                                 std::shared_ptr<const MMInput> mm) {
  if (token_ids.empty()) throw std::runtime_error("add_request: empty token ids");
  if (mm && mm->has_image()) {
    // 几何与 digest 校验；不合法的多模态载荷直接报错，不进入调度。
    mm->validate();
    if (mm->prompt_len != static_cast<int>(token_ids.size())) {
      throw std::runtime_error("add_request: mm prompt_len (" +
                                std::to_string(mm->prompt_len) + ") 与 token 数 (" +
                                std::to_string(token_ids.size()) + ") 不一致");
    }
  } else {
    mm.reset();  // 空占位统一按纯文本处理
  }
  Sequence s;
  s.token_ids = token_ids;
  s.num_prompt_tokens = static_cast<int>(token_ids.size());
  s.params = params;
  if (s.params.eos.empty()) s.params.eos = impl_->eos;
  s.id = impl_->next_id++;
  s.status = SequenceStatus::WAITING;
  s.row = 0;
  s.mm = std::move(mm);
  impl_->seqs.push_back(std::move(s));
  Sequence* p = &impl_->seqs.back();
  impl_->n_requests++;
  impl_->n_prompt_tokens += p->num_prompt_tokens;
  return p;
}

// ---------------------------------------------------------------------------
// Step
// ---------------------------------------------------------------------------

std::vector<EngineEvent> LLMEngine::step() {
  Impl& d = *impl_;
  std::vector<EngineEvent> events;
  d.preempted_step.clear();

  const double now = std::chrono::duration<double>(
                         std::chrono::steady_clock::now().time_since_epoch())
                         .count();

  // Timeout retirement (absolute steady-clock deadline).
  for (auto& s : d.seqs) {
    if (s.finished()) continue;
    if (s.params.deadline > 0.0 && now >= s.params.deadline) {
      d.finish_seq(s, "timeout");
      d.release_seq(s);
      events.push_back(EngineEvent{&s, -1, false, true});
    }
  }

  std::vector<Sequence*> decode;
  std::vector<Sequence*> chunks;
  for (auto& s : d.seqs) {
    if (s.finished()) continue;
    if (s.status == SequenceStatus::RUNNING) {
      decode.push_back(&s);
    } else if (s.status == SequenceStatus::WAITING ||
               s.status == SequenceStatus::PREFILLING) {
      chunks.push_back(&s);
    }
  }

  // Decode ahead of prefill: an already-producing request must not be blocked
  // by a freshly arrived prompt.
  for (Sequence* s : decode) {
    if (!s->finished()) d.run_decode(*s, events);
  }

  int budget = d.cfg.max_num_batched_tokens;
  for (Sequence* s : chunks) {
    if (s->finished()) continue;
    d.run_prefill(*s, budget, events);
    // Budget accounting is approximate: one quantum per admitted sequence per
    // step.
    budget -= d.cfg.prefill_quantum;
    if (budget < d.cfg.block_size) budget = 0;
  }

  if (events.empty()) {
    ++d.stalled_steps;
    if (d.stalled_steps >= Impl::kNoProgressLimit) {
      throw std::runtime_error(
          "KV pool too small: no progress for 200 steps; raise num_blocks or "
          "lower max_num_seqs");
    }
  } else {
    d.stalled_steps = 0;
  }
  return events;
}

// ---------------------------------------------------------------------------
// Convenience generate
// ---------------------------------------------------------------------------

std::vector<int> LLMEngine::generate(const std::vector<int>& prompt_tokens,
                                    const SamplingParams& params,
                                    std::string* stop_reason) {
  return generate(prompt_tokens, params, nullptr, stop_reason);
}

std::vector<int> LLMEngine::generate(const std::vector<int>& prompt_tokens,
                                    const SamplingParams& params,
                                    std::shared_ptr<const MMInput> mm,
                                    std::string* stop_reason) {
  Sequence* s = add_request(prompt_tokens, params, std::move(mm));
  while (!s->finished()) {
    (void)step();
  }
  if (stop_reason) *stop_reason = s->stop_reason;
  return std::vector<int>(s->token_ids.begin() + s->num_prompt_tokens,
                          s->token_ids.end());
}

// ---------------------------------------------------------------------------
// Accessors
// ---------------------------------------------------------------------------

void LLMEngine::clear_prefix_cache() {
  if (num_unfinished() > 0) {
    throw std::runtime_error("clear_prefix_cache() needs an idle engine");
  }
  if (impl_->bm) impl_->bm->clear_prefix_cache();
}

void LLMEngine::set_eos(const std::set<int>& eos) { impl_->eos = eos; }

const std::set<int>& LLMEngine::eos() const { return impl_->eos; }

size_t LLMEngine::num_unfinished() const {
  size_t n = 0;
  for (const auto& s : impl_->seqs) {
    if (!s.finished()) ++n;
  }
  return n;
}

const EngineConfig& LLMEngine::config() const { return impl_->cfg; }

Model* LLMEngine::model() const { return impl_->model.get(); }

Model& LLMEngine::model_ref() { return *impl_->model; }

LLMEngine::Stats LLMEngine::stats() const {
  Stats st;
  st.n_requests = impl_->n_requests;
  st.n_prompt_tokens = impl_->n_prompt_tokens;
  st.n_generated = impl_->n_generated;
  st.n_preempted = impl_->n_preempted;
  st.last_matched = impl_->last_matched;
  if (impl_->bm) {
    BlockManager::Stats bs = impl_->bm->stats();
    st.blocks_used = bs.blocks_used;
    st.blocks_total = bs.blocks_total;
    st.cached_blocks = bs.cached_blocks;
    st.snapshots = bs.snapshots;
    st.evicted_blocks = bs.evicted_blocks;
    st.snapshot_mib = bs.snapshot_mib;
  }
  return st;
}

}  // namespace coffin
