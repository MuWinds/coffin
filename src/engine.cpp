// Coffin.cpp -- request-driven inference engine (ports engine/{config,sequence,
// scheduler,llm_engine,model_runner,prefix_engine}.py).
//
// The engine drives the model only through the Model interface in model.hpp:
// forward(ForwardRequest) -> last-token logits, reset/reset_row,
// snapshot_linear_state/restore_linear_state, enable_paging/paged_kv.

#include "coffin/engine.hpp"

#include "coffin/disk_cache.hpp"
#include "coffin/mm.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace coffin {

// 采样惩罚回看窗口：最近 1024 个 token（对齐 Python Sequence.penalty_ids）。
std::vector<int> penalty_window_ids(const Sequence& s) {
  std::vector<int> out;
  const int total = s.num_tokens();
  const int win = std::min(1024, total);
  out.reserve(win);
  for (int i = total - win; i < total; ++i) out.push_back(s.token_ids[i]);
  return out;
}

// EngineConfig

void EngineConfig::finalize() {
  if (block_size <= 0) throw std::runtime_error("EngineConfig: block_size must be > 0");
  if (chunk <= 0) throw std::runtime_error("EngineConfig: chunk must be > 0");
  if (prefill_quantum <= 0) throw std::runtime_error("EngineConfig: prefill_quantum must be > 0");
  if (max_num_batched_tokens <= 0) {
    throw std::runtime_error("EngineConfig: max_num_batched_tokens must be > 0");
  }
  if (max_seq <= 0) throw std::runtime_error("EngineConfig: max_seq must be > 0");
  if (spec_k < 0) throw std::runtime_error("EngineConfig: spec_k must be >= 0");
  if (spec_min_ctx < 0) throw std::runtime_error("EngineConfig: spec_min_ctx must be >= 0");
  if (max_num_seqs < 1) max_num_seqs = 1;

  // A quantum is never smaller than one block (mirrors Scheduler).
  prefill_quantum = std::max(prefill_quantum, block_size);

  if (num_blocks < 0) {
    num_blocks = (max_seq + block_size - 1) / block_size;
  }
}

// LLMEngine::Impl

struct LLMEngine::Impl {
  EngineConfig cfg;
  std::unique_ptr<Model> model;
  std::unique_ptr<BlockManager> bm;
  std::deque<Sequence> seqs;
  std::set<int> eos;

  int next_id = 1;
  bool built = false;

  // 投机解码：spec_active 为真时解码轮走草稿链 + 主模型校验；last_hidden 是主
  // 模型在最后接受 token 处的残差流 hidden，作为下一轮草稿链种子。单流引擎，
  // 这些状态不需要按请求隔离。
  bool spec_active = false;
  std::vector<float> last_hidden;
  int spec_steps = 0;
  int spec_drafted = 0;
  int spec_accepted = 0;

  int n_requests = 0;
  int n_prompt_tokens = 0;
  int n_generated = 0;
  int n_preempted = 0;
  int last_matched = 0;
  // Set when any sequence did real work this step even though no token event
  // was emitted yet (e.g. a chunked prefill step). Reset at the top of step().
  bool made_progress = false;

  int stalled_steps = 0;
  // 单调步计数器，供抢占评分与准入冷却读最近调度/抢占时间。
  int step_idx = 0;

  std::unordered_set<Sequence*> preempted_step;
  // Per-sequence linear-state snapshots at block boundaries, keyed by seq id.
  std::map<int, std::map<int, std::shared_ptr<const LinearStateSnapshot>>> states_by_seq;

  // 行号 -> 占用该解码行的序列 id；行在序列存活期间稳定，结束/抢占后归还。
  std::map<int, int> row_owner;
  // 每条序列自己的 RNG；按 params.seed 播种，seed=0 时从引擎级随机源取种子。
  std::map<int, std::mt19937_64> seq_rng;

  std::mt19937_64 rng{std::random_device{}()};

  // 持久化前缀缓存（disk_cache_dir 非空且模型支持 KV 块导出时启用）。
  std::unique_ptr<DiskCache> disk;
  double last_disk_maintain = 0.0;
  static constexpr double kDiskMaintainIntervalS = 600.0;

  static constexpr int kNoProgressLimit = 200;
  // 被抢占的序列本步不再准入，避免刚让出块又占回去造成淘汰乒乓（对齐 PREEMPT_COOLDOWN）。
  static constexpr int kPreemptCooldown = 1;

  // internal helpers (methods on Impl, so the public header stays frozen)
  void finish_seq(Sequence& s, const std::string& reason);
  void release_seq(Sequence& s);
  bool has_radix() const { return bm && bm->has_radix(); }

  int claim_row(Sequence& s);
  void release_row(Sequence& s);
  std::mt19937_64& rng_for(const Sequence& s);

  void begin_prefill(Sequence& s);
  void insert_prefix(Sequence& s);
  void preempt(Sequence& v);
  bool ensure_capacity(Sequence& s, int num_tokens);
  void record_snapshot(Sequence& s, int done);
  // Persistent prefix cache (disk).
  void load_disk_cache();
  void persist_prefix(Sequence& s, int full, const std::vector<int64_t>& key,
                      const std::vector<int>& blocks,
                      const std::map<int, std::shared_ptr<const LinearStateSnapshot>>& states);
  void maybe_disk_maintain(bool force);

  int sample(const std::vector<float>& logits, const Sequence& s);
  void commit_token(Sequence& s, int tok, std::vector<EngineEvent>& events);
  void run_decode(Sequence& s, std::vector<EngineEvent>& events);
  void run_spec_decode(Sequence& s, std::vector<EngineEvent>& events);
  void run_prefill(Sequence& s, int budget, std::vector<EngineEvent>& events);
};

// Impl helper definitions

void LLMEngine::Impl::finish_seq(Sequence& s, const std::string& reason) {
  s.status = SequenceStatus::FINISHED;
  s.stop_reason = reason;
  s.has_stop_reason = true;
}

void LLMEngine::Impl::release_row(Sequence& s) {
  if (s.row < 0) return;
  row_owner.erase(s.row);
  if (model) model->reset_row(s.row);
  s.row = -1;
}

void LLMEngine::Impl::release_seq(Sequence& s) {
  if (bm) bm->release(s.block_table);
  release_row(s);
  seq_rng.erase(s.id);
}

int LLMEngine::Impl::claim_row(Sequence& s) {
  if (s.row >= 0) return s.row;
  const int rows = std::max(1, cfg.max_num_seqs);
  for (int r = 0; r < rows; ++r) {
    if (!row_owner.count(r)) {
      row_owner[r] = s.id;
      s.row = r;
      return r;
    }
  }
  throw std::runtime_error("no free decode row: all " + std::to_string(rows) +
                           " rows are occupied (raise max_num_seqs)");
}

std::mt19937_64& LLMEngine::Impl::rng_for(const Sequence& s) {
  auto it = seq_rng.find(s.id);
  if (it == seq_rng.end()) {
    const uint64_t seed = s.params.seed != 0 ? s.params.seed : rng();
    it = seq_rng.emplace(s.id, std::mt19937_64(seed)).first;
  }
  return it->second;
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
  claim_row(s);
  model->reset_row(s.row);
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
      if (m.states) model->restore_linear_state(s.row, *m.states);
      if (const char* v = std::getenv("COFFIN_Q4_STATE_DEBUG"); v && *v && *v != '0') {
        std::fprintf(stderr, "[adopt] seq=%d matched=%d blocks=%zu snap=%p\n", s.id,
                     s.matched, s.block_table.size(),
                     static_cast<const void*>(m.states.get()));
      }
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
  // 纯文本请求同时落盘（多模态键含图片 digest，本持久化格式只存 token 序列）。
  if (disk && (!s.mm || !s.mm->has_image())) {
    try {
      persist_prefix(s, full, key, blocks, states);
    } catch (const std::exception& e) {
      std::fprintf(stderr, "[diskcache] persist failed: %s\n", e.what());
    }
  }
}

// ---- Persistent prefix cache (disk) ----------------------------------------

void LLMEngine::Impl::maybe_disk_maintain(bool force) {
  if (!disk) return;
  const double now = std::chrono::duration<double>(
                         std::chrono::steady_clock::now().time_since_epoch())
                         .count();
  if (!force && now - last_disk_maintain < kDiskMaintainIntervalS) return;
  last_disk_maintain = now;
  try {
    disk->maintain();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "[diskcache] maintain failed: %s\n", e.what());
  }
}

void LLMEngine::Impl::persist_prefix(
    Sequence& s, int full, const std::vector<int64_t>& key, const std::vector<int>& blocks,
    const std::map<int, std::shared_ptr<const LinearStateSnapshot>>& states) {
  if (!disk || !model || blocks.empty()) return;
  const size_t kvb = model->kv_block_bytes();
  if (kvb == 0) return;
  const int bs = cfg.block_size;
  // Deepest linear-state checkpoint at a block boundary inside [0, full].
  int P = 0;
  std::shared_ptr<const LinearStateSnapshot> snap;
  for (const auto& kv : states) {
    if (kv.second && kv.first <= full && kv.first > P && kv.first % bs == 0) {
      P = kv.first;
      snap = kv.second;
    }
  }
  if (P <= 0 || !snap || P > static_cast<int>(key.size())) return;
  const int n_blocks = P / bs;
  if (n_blocks > static_cast<int>(blocks.size())) return;

  // Also keep the deepest checkpoint at least one block below P: an exact repeat
  // of this prompt matches "prompt minus last token", so the checkpoint at P
  // itself is outside the matched range.
  int P2 = 0;
  std::shared_ptr<const LinearStateSnapshot> snap2;
  for (const auto& kv : states) {
    if (kv.second && kv.first <= P - bs && kv.first > P2 && kv.first % bs == 0) {
      P2 = kv.first;
      snap2 = kv.second;
    }
  }

  std::vector<uint64_t> bh(static_cast<size_t>(n_blocks));
  for (int k = 0; k < n_blocks; ++k) {
    bh[k] = disk->hash_tokens_scoped(key.data() + static_cast<size_t>(k) * bs, bs);
  }
  const uint64_t ch = disk->hash_tokens_scoped(key.data(), static_cast<size_t>(P));
  const uint64_t ch2 =
      P2 > 0 ? disk->hash_tokens_scoped(key.data(), static_cast<size_t>(P2)) : 0;

  // 1) Export missing KV block images (batched; canonical image = blocks*per-block bytes).
  std::vector<int> todo_blocks, todo_idx;
  for (int k = 0; k < n_blocks; ++k) {
    if (!disk->has_block(bh[k])) {
      todo_blocks.push_back(blocks[k]);
      todo_idx.push_back(k);
    }
  }
  const size_t batch = 16;
  size_t newly = 0;
  for (size_t off = 0; off < todo_blocks.size(); off += batch) {
    const size_t n = std::min(batch, todo_blocks.size() - off);
    std::vector<int> bb(todo_blocks.begin() + off, todo_blocks.begin() + off + n);
    std::vector<uint8_t> buf(n * kvb);
    if (!model->export_kv_blocks(bb, buf.data())) {
      std::fprintf(stderr, "[diskcache] export_kv_blocks failed (P=%d, blocks=%zu) — skip\n", P,
                   n);
      return;
    }
    for (size_t j = 0; j < n; ++j) {
      disk->write_block(bh[todo_idx[off + j]], buf.data() + j * kvb, kvb);
    }
    newly += n;
  }
  // Earlier checkpoints for this manifest: deepest one below P found in this
// run's states, plus any previously persisted for the same prefix (a repeat
// request that started from the previous checkpoint only produces the deepest
// state this time, and must not erase the earlier one).
  std::vector<std::pair<int, uint64_t>> earlier;
  if (P2 > 0 && snap2) earlier.push_back({P2, ch2});
  {
    disk->flush();
    DiskCache::Entry prev;
    if (disk->read_entry(ch, &prev)) {
      for (const auto& c : prev.earlier_checkpoints) {
        if (c.first <= 0 || c.first >= P || c.first > P - bs || c.first % bs != 0) continue;
        bool dup = false;
        for (const auto& x : earlier) {
          if (x.first == c.first) {
            dup = true;
            break;
          }
        }
        if (!dup && disk->has_checkpoint(c.second)) earlier.push_back(c);
      }
    }
  }
  std::sort(earlier.begin(), earlier.end());

  // 2) Linear-state checkpoint(s): deepest + one block below it.
  if (!disk->has_checkpoint(ch)) disk->write_checkpoint(ch, *snap);
  if (P2 > 0 && snap2 && !disk->has_checkpoint(ch2)) disk->write_checkpoint(ch2, *snap2);
  // 3) Manifest — enqueued after its blocks/checkpoint (writer FIFO).
  DiskCache::Entry e;
  e.tokens.assign(key.begin(), key.begin() + P);
  e.checkpoint_pos = P;
  e.checkpoint_hash = ch;
  e.block_hashes = bh;
  e.earlier_checkpoints = earlier;
  e.saved_unix = static_cast<int64_t>(
      std::chrono::duration_cast<std::chrono::seconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count());
  disk->write_entry(e);
  std::fprintf(stderr, "[diskcache] saved seq=%d P=%d (prev=%d) blocks=%d new=%zu chk=%016llx\n",
               s.id, P, P2, n_blocks, newly, static_cast<unsigned long long>(ch));
  maybe_disk_maintain(false);
}

void LLMEngine::Impl::load_disk_cache() {
  if (!disk) return;
  const size_t kvb = model ? model->kv_block_bytes() : 0;
  if (!bm || !bm->has_radix() || kvb == 0) {
    std::fprintf(stderr, "[diskcache] disabled: model has no exportable KV blocks\n");
    disk.reset();
    return;
  }
  const int bs = cfg.block_size;
  const auto entries = disk->scan_entries();
  int loaded = 0, loaded_blocks = 0, loaded_states = 0, skipped = 0;
  for (const auto& e : entries) {
    const int P = e.checkpoint_pos;
    if (P <= 0 || P % bs != 0) {
      ++skipped;
      continue;
    }
    const int n_blocks = P / bs;
    if (static_cast<int>(e.block_hashes.size()) != n_blocks || n_blocks > cfg.num_blocks) {
      ++skipped;
      continue;
    }
    // Fingerprint check: recompute the entry / block fingerprints from the stored
    // tokens; reject manifests whose hashes drifted (corruption or a foreign
    // checkpoint reusing this directory).
    const std::vector<int64_t> key(e.tokens.begin(), e.tokens.end());
    bool fingerprint_ok = disk->hash_tokens_scoped(key.data(), P) == e.checkpoint_hash;
    for (int k = 0; fingerprint_ok && k < n_blocks; ++k) {
      if (disk->hash_tokens_scoped(key.data() + static_cast<size_t>(k) * bs, bs) !=
          e.block_hashes[k]) {
        fingerprint_ok = false;
      }
    }
    if (!fingerprint_ok) {
      ++skipped;
      continue;
    }
    LinearStateSnapshot snap_cpu;
    if (!disk->read_checkpoint(e.checkpoint_hash, &snap_cpu)) {
      ++skipped;
      continue;
    }
    auto snap = std::make_shared<const LinearStateSnapshot>(std::move(snap_cpu));

    // States attached to this entry: deepest checkpoint + any earlier ones kept
    // with it (needed when the match key stops short of checkpoint_pos).
    std::map<int, std::shared_ptr<const LinearStateSnapshot>> st;
    st[P] = snap;
    for (const auto& c : e.earlier_checkpoints) {
      if (c.first <= 0 || c.first >= P || c.first % bs != 0) continue;
      auto s2 = std::make_shared<LinearStateSnapshot>();
      if (disk->read_checkpoint(c.second, s2.get())) st[c.first] = s2;
    }

    // Blocks already resident in the radix tree can be reused (match_prefix
    // hands back +1 refs); the rest are allocated + filled from disk.
    MatchResult m = bm->match_prefix(key, false, nullptr);
    const int have = static_cast<int>(m.blocks.size());
    if (have > n_blocks) {
      bm->free(m.blocks);  // cannot happen (walk is bounded by key length); be safe
      ++skipped;
      continue;
    }
    if (have == n_blocks) {
      // Whole prefix already cached in memory: only attach the state snapshot.
      bm->insert(key, m.blocks, st, nullptr);
      bm->free(m.blocks);
      ++loaded;
      ++loaded_states;
      continue;
    }
    const int need = n_blocks - have;
    std::vector<int> extra;
    try {
      bm->reserve(need);
      for (int k = 0; k < need; ++k) extra.push_back(bm->pool().alloc());
    } catch (const std::exception& ex) {
      std::fprintf(stderr, "[diskcache] load skipped (blocks unavailable): %s\n", ex.what());
      for (int b : extra) bm->pool().decref(b);
      bm->free(m.blocks);
      ++skipped;
      continue;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(need) * kvb);
    bool ok = true;
    for (int k = 0; k < need && ok; ++k) {
      const uint64_t h = e.block_hashes[have + k];
      if (!disk->read_block(h, buf.data() + static_cast<size_t>(k) * kvb, kvb)) {
        std::fprintf(stderr, "[diskcache] block %016llx unreadable/size mismatch — entry skipped\n",
                     static_cast<unsigned long long>(h));
        ok = false;
      }
    }
    if (ok) ok = model->import_kv_blocks(extra, buf.data());
    if (!ok) {
      for (int b : extra) bm->pool().decref(b);
      bm->free(m.blocks);
      ++skipped;
      continue;
    }
    std::vector<int> all = m.blocks;
    all.insert(all.end(), extra.begin(), extra.end());
    bm->insert(key, all, st, nullptr);
    // Drop our holds: radix tree now owns its own refs on every block.
    bm->free(all);
    ++loaded;
    ++loaded_states;
    loaded_blocks += need;
  }
  std::fprintf(stderr,
               "[diskcache] dir=%s entries=%zu loaded=%d (new_blocks=%d states=%d skipped=%d)\n",
               cfg.disk_cache_dir.c_str(), entries.size(), loaded, loaded_blocks, loaded_states,
               skipped);
  maybe_disk_maintain(true);
}

void LLMEngine::Impl::preempt(Sequence& v) {
  // Cache whatever prefix has already been computed before releasing blocks.
  insert_prefix(v);
  bm->release(v.block_table);
  release_row(v);

  v.status = SequenceStatus::WAITING;
  v.prefill_cursor = 0;
  v.prefill_started = false;
  v.num_cached_tokens = 0;
  v.matched = 0;
  states_by_seq.erase(v.id);

  v.preempt_count++;
  v.preempted_step = step_idx;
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
    bool victim_prefilling = false;
    int victim_score = 0;
    int victim_id = 0;
    for (auto& v : seqs) {
      if (v.finished()) continue;
      if (&v == &s) continue;
      if (preempted_step.count(&v)) continue;
      if (v.block_table.empty()) continue;
      // 抢占评分对齐 Python：预填充中的优先（还没产出 token，重来不必复现输出）；
      // 其次块数多的、饿得久的、被淘汰次数少的。
      const bool prefilling = v.status == SequenceStatus::PREFILLING;
      const int score = static_cast<int>(v.block_table.size()) * 4
                        + (step_idx - v.last_scheduled_step) - v.preempt_count * 8;
      const bool better = !victim || prefilling > victim_prefilling ||
                          (prefilling == victim_prefilling && score > victim_score) ||
                          (prefilling == victim_prefilling && score == victim_score &&
                           v.id < victim_id);
      if (better) {
        victim = &v;
        victim_prefilling = prefilling;
        victim_score = score;
        victim_id = v.id;
      }
    }
    if (!victim) {
      std::fprintf(stderr,
                   "[kvdbg] ensure_capacity(no-victim) seq=%d status=%d need_tokens=%d "
                   "held=%d need_blocks=%d free=%d blocks=%d bt=%zu\n",
                   s.id, static_cast<int>(s.status), num_tokens, held, need,
                   b.num_free(), b.num_blocks(), s.block_table.size());
      return false;
    }
    preempt(*victim);
    b.reserve(need);
  }
  if (b.num_free() < need) {
    std::fprintf(stderr,
                 "[kvdbg] ensure_capacity(free) seq=%d status=%d need_tokens=%d held=%d "
                 "need_blocks=%d free=%d blocks=%d bt=%zu\n",
                 s.id, static_cast<int>(s.status), num_tokens, held, need,
                 b.num_free(), b.num_blocks(), s.block_table.size());
    return false;
  }
  b.ensure_blocks(s.block_table, num_tokens);
  return true;
}

void LLMEngine::Impl::record_snapshot(Sequence& s, int done) {
  if (done <= 0) return;
  const int bs = cfg.block_size;
  if (done % bs != 0) return;
  if (done > s.num_prompt_tokens) return;

  auto snap = std::make_shared<LinearStateSnapshot>(model->snapshot_linear_state(s.row));
  auto& states = states_by_seq[s.id];
  states[done] = snap;
  if (const char* v = std::getenv("COFFIN_Q4_STATE_DEBUG"); v && *v && *v != '0') {
    std::fprintf(stderr, "[snaprec] seq=%d done=%d snap=%p\n", s.id, done,
                 static_cast<const void*>(snap.get()));
  }

  // Trim to the snapshot budget; the matched endpoint snapshot is kept.
  while (static_cast<int>(states.size()) > cfg.snapshots) {
    auto it = states.begin();
    if (it->first == s.matched) ++it;
    if (it == states.end()) break;
    states.erase(it);
  }
}

namespace {
// Keep independent maxima so the compiler can vectorize the vocabulary scan.
// Start every lane with v[0] to retain the scalar scan's NaN semantics.
int argmax_token(const std::vector<float>& v) {
  constexpr int width = 8;
  float maxima[width];
  int ids[width] = {};
  std::fill_n(maxima, width, v.front());
  const int n = static_cast<int>(v.size());
  int i = 0;
  for (; i <= n - width; i += width) {
    for (int k = 0; k < width; ++k) {
      const float x = v[i + k];
      if (x > maxima[k]) {
        maxima[k] = x;
        ids[k] = i + k;
      }
    }
  }
  int best = ids[0];
  for (int k = 1; k < width; ++k) {
    if (maxima[k] > v[best] || (maxima[k] == v[best] && ids[k] < best)) best = ids[k];
  }
  for (; i < n; ++i)
    if (v[i] > v[best]) best = i;
  return best;
}
}  // namespace

int LLMEngine::Impl::sample(const std::vector<float>& logits, const Sequence& s) {
  const SamplingParams& p = s.params;
  if (p.temperature <= 0.0 && p.presence_penalty == 0.0 && p.frequency_penalty == 0.0 &&
      p.repetition_penalty == 1.0 && p.no_repeat_ngram_size <= 1) {
    return argmax_token(logits);
  }
  std::vector<float> x = logits;

  // 重复惩罚只回看最近 1024 个 token（对齐 Sequence.penalty_ids）：循环几乎只由
  // 最近几十 token 造成，整段历史每步重建集合在长上下文下是纯开销。
  //   presence_penalty   : 出现过一次就减 p（OpenAI / vLLM）
  //   frequency_penalty  : 每出现一次减 p（OpenAI / vLLM）
  //   repetition_penalty : 乘性惩罚，logit>0 除以 rp、logit<0 乘以 rp（llama.cpp / vLLM）
  //   no_repeat_ngram    : 禁止生成会复现已出现 n-gram 的 token（llama.cpp）
  if (p.presence_penalty != 0.0 || p.frequency_penalty != 0.0 || p.repetition_penalty != 1.0) {
    std::unordered_map<int, int> counts;
    for (int id : penalty_window_ids(s)) counts[id]++;
    for (const auto& kv : counts) {
      const int id = kv.first;
      if (id < 0 || id >= static_cast<int>(x.size())) continue;
      float& v = x[id];
      if (p.presence_penalty != 0.0) v -= static_cast<float>(p.presence_penalty);
      if (p.frequency_penalty != 0.0) {
        v -= static_cast<float>(p.frequency_penalty) * static_cast<float>(kv.second);
      }
      if (p.repetition_penalty != 1.0) {
        const float rp = static_cast<float>(p.repetition_penalty);
        v = (v > 0.0f) ? (v / rp) : (v * rp);
      }
    }
  }
  if (p.no_repeat_ngram_size > 1) {
    // Ban the token that would extend the current (n-1)-token suffix into an n-gram
    // that already occurred earlier in the (windowed) history (llama.cpp style).
    const int n = p.no_repeat_ngram_size;
    const int L = s.num_tokens();
    const auto& t = s.token_ids;
    if (L >= n) {
      const int suf = L - (n - 1);  // start of the trailing (n-1)-token suffix
      const int win = std::min(L, 4096);
      for (int j = L - win; j + n <= L; ++j) {
        bool match = true;
        for (int k = 0; k < n - 1; ++k) {
          if (t[j + k] != t[suf + k]) {
            match = false;
            break;
          }
        }
        if (match) {
          const int banned = t[j + n - 1];
          if (banned >= 0 && banned < static_cast<int>(x.size())) {
            x[banned] = -std::numeric_limits<float>::infinity();
          }
        }
      }
    }
  }

  if (p.temperature <= 0.0) return argmax_token(x);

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

  // Min-p nucleus: drop candidates whose probability is below min_p * p(max).
  // Candidates are already in descending order, so the front entry is the max.
  if (p.min_p > 0.0 && p.min_p < 1.0 && !cand.empty()) {
    const float pmax = cand.front().first;
    const float thr = static_cast<float>(p.min_p) * pmax;
    std::vector<std::pair<float, int>> filtered;
    double fsum = 0.0;
    for (const auto& c : cand) {
      if (c.first >= thr) {
        filtered.push_back(c);
        fsum += c.first;
      }
    }
    if (!filtered.empty() && fsum > 0.0) {
      for (auto& c : filtered) c.first = static_cast<float>(c.first / fsum);
      cand.swap(filtered);
    }
  }

  // Top-p nucleus (probabilities already in descending order).
  const bool nucleus = p.top_p > 0.0 && p.top_p < 1.0;
  std::vector<int> keep;
  std::vector<float> keep_p;
  double cum = 0.0;
  for (const auto& c : cand) {
    const bool inside = !nucleus || keep.empty() || (cum < p.top_p);
    if (inside) {
      keep.push_back(c.second);
      keep_p.push_back(c.first);
    }
    cum += c.first;
  }
  if (keep.empty()) return argmax_token(x);

  double ksum = 0.0;
  for (float pr : keep_p) ksum += pr;
  std::uniform_real_distribution<double> u01(0.0, 1.0);
  const double u = u01(rng_for(s));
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
  // 上下文窗口 / KV 池已到顶：正常按 length 收尾。否则 ensure_capacity 永远
  // 抢不到块、序列空转，最后 200 步无进展把整个引擎抛异常拖垮。
  const int cap_total = std::min(cfg.max_seq, cfg.num_blocks * cfg.block_size);
  if (s.num_cached_tokens + 1 > cap_total) {
    finish_seq(s, "length");
    release_seq(s);
    events.push_back(EngineEvent{&s, -1, false, true});
    return;
  }
  if (!ensure_capacity(s, s.num_cached_tokens + 1)) return;
  bm->assign(s.block_table, s.row);

  ForwardRequest req;
  req.tokens.push_back(s.token_ids[s.num_cached_tokens]);
  req.start_pos = s.num_cached_tokens;
  req.row = s.row;
  req.slot_row = bm->pool().slot_row(s.row);
  req.mm = s.mm;
  req.rope_delta = s.mm ? s.mm->rope_delta : 0;
  // 走校验前向而不是裸 forward：投机被容量/上下文条件挡回普通解码时，顺带把
  // 末位 hidden 刷新成最新，下一轮投机草稿链才有正确种子。
  VerifyResult vr = model->verify_forward(req, 1, spec_active);
  const std::vector<float>& logits = vr.logits.front();
  if (spec_active && !vr.hidden.empty()) last_hidden = vr.hidden.front();

  const int tok = sample(logits, s);
  commit_token(s, tok, events);
  ++s.num_cached_tokens;
}

void LLMEngine::Impl::run_spec_decode(Sequence& s, std::vector<EngineEvent>& events) {
  const int K = cfg.spec_k;
  const int ctx = s.num_cached_tokens;

  // 多模态请求的占位位置/三维 mRoPE 由主前向单独处理，草稿头没有等价路径，退回普通解码。
  if (s.mm && s.mm->has_image()) { run_decode(s, events); return; }
  // 上下文 / 容量护栏：超界或抢不到块时退回普通单 token 解码，不静默算错。
  if (ctx + K + 1 > cfg.max_seq) { run_decode(s, events); return; }
  if (!ensure_capacity(s, ctx + K + 1)) { run_decode(s, events); return; }
  bm->assign(s.block_table, s.row);

  // 1) 草稿链：种子 t0 是上一轮已提交的待定 token；主模型末位 hidden 作种子。
  const int t0 = s.token_ids[ctx];
  std::vector<int> drafts = model->mtp_draft_chain(last_hidden, t0, ctx, K);

  // 2) 主模型一次前向校验 K+1 个 token：[t0, d0, ..., dK-1]。
  ForwardRequest req;
  req.tokens.reserve(K + 1);
  req.tokens.push_back(t0);
  for (int d : drafts) req.tokens.push_back(d);
  req.start_pos = ctx;
  req.row = s.row;
  req.slot_row = bm->pool().slot_row(s.row);

  LinearStateSnapshot snap = model->snapshot_linear_state(s.row);
  VerifyResult vr = model->verify_forward(req, K + 1, true);

  // 3) 逐条接受：verify_logits[j] 预测 tokens[j+1]，与草稿 d[j] 比对。
  int accepted = 0;
  for (int j = 0; j < K; ++j) {
    if (argmax_token(vr.logits[j]) == drafts[j]) ++accepted; else break;
  }
  const int next_seed = sample(vr.logits[accepted], s);

  // 4) 回滚线性状态到校验前，再把已接受前缀（含种子 t0）重放一遍，重建递推
  //    状态；KV 只推进到 accepted+1，草稿区间之后的旧槽位下一轮覆写，不会被读。
  model->restore_linear_state(s.row, snap);
  ForwardRequest replay;
  replay.tokens.reserve(accepted + 1);
  replay.tokens.push_back(t0);
  for (int j = 0; j < accepted; ++j) replay.tokens.push_back(drafts[j]);
  replay.start_pos = ctx;
  replay.row = s.row;
  replay.slot_row = bm->pool().slot_row(s.row);
  model->forward(replay);

  s.num_cached_tokens = ctx + accepted + 1;
  if (!vr.hidden.empty()) last_hidden = vr.hidden[accepted];

  // 5) 提交已接受草稿（t0 已在 token_ids 中），逐段处理 EOS / max_tokens。
  for (int j = 0; j < accepted; ++j) {
    const int d = drafts[j];
    if (!s.params.ignore_eos && s.params.eos.count(d)) {
      finish_seq(s, "eos");
      release_seq(s);
      events.push_back(EngineEvent{&s, -1, false, true});
      return;
    }
    s.token_ids.push_back(d);
    ++n_generated;
    if (s.num_generated() >= s.params.max_tokens) {
      finish_seq(s, "length");
      release_seq(s);
      events.push_back(EngineEvent{&s, d, true, true});
      return;
    }
    events.push_back(EngineEvent{&s, d, true, false});
  }

  ++spec_steps;
  spec_drafted += K;
  spec_accepted += accepted;

  // 6) 主模型在接受端点给出的下一个种子，按普通提交处理。
  commit_token(s, next_seed, events);
}

void LLMEngine::Impl::run_prefill(Sequence& s, int budget,
                                  std::vector<EngineEvent>& events) {
  if (!s.prefill_started) begin_prefill(s);
  if (s.finished()) return;
  if (s.status == SequenceStatus::WAITING) s.status = SequenceStatus::PREFILLING;

  const int total = s.num_tokens();
  const int remaining = total - s.prefill_cursor;
  if (remaining <= 0) return;
  // prompt 本身就超过上下文窗口 / KV 池容量：按 length 收尾而不是一直分不到块。
  const int cap_total = std::min(cfg.max_seq, cfg.num_blocks * cfg.block_size);
  if (total > cap_total) {
    finish_seq(s, "length");
    release_seq(s);
    events.push_back(EngineEvent{&s, -1, false, true});
    return;
  }

  // Chunk endpoints are steered onto snapshot grid points (hi-mamba style
  // checkpointing) and onto the last full-block boundary of the prompt: the
  // recurrent/GDN state is only valid at the position where a forward ended,
  // so a checkpoint at b must be taken right after processing exactly [0, b).
  const int bs = cfg.block_size;
  const int snap_step = std::max(bs, (cfg.snapshot_interval / bs) * bs);
  const int last_full = (total / bs) * bs;
  const int start_cursor = s.prefill_cursor;
  int target;
  // Without a prefix tree no checkpoint can be reused. Keep the tail in
  // the same forward when it fits the existing scheduler budget.
  if (has_radix() && start_cursor < last_full) {
    const int next_grid = ((start_cursor / snap_step) + 1) * snap_step;
    target = next_grid <= last_full ? next_grid : last_full;
  } else {
    target = total;
  }
  const int cap = std::max(1, std::min(cfg.prefill_quantum, budget));
  const int end = std::min(target, start_cursor + cap);
  if (!ensure_capacity(s, end)) return;  // leave for a later step
  bm->assign(s.block_table, s.row);

  ForwardRequest req;
  req.tokens.reserve(end - start_cursor);
  for (int i = start_cursor; i < end; ++i) {
    req.tokens.push_back(s.token_ids[i]);
  }
  req.start_pos = start_cursor;
  req.row = s.row;
  req.slot_row = bm->pool().slot_row(s.row);
  req.mm = s.mm;
  req.rope_delta = s.mm ? s.mm->rope_delta : 0;
  // 投机开启时最后一个分块走校验前向，顺带取末位 hidden 作为草稿链种子；
  // 非投机模型的 verify_forward 默认退化为单 token 前向，行为不变。
  VerifyResult vr = model->verify_forward(req, 1, spec_active);
  const std::vector<float>& logits = vr.logits.front();

  s.prefill_cursor = end;
  s.num_cached_tokens = end;
  made_progress = true;
  // The linear state now sits exactly at `end`; checkpoint it whenever `end`
  // is a block boundary (chunk ends are steered there above).
  if (has_radix() && end % bs == 0) record_snapshot(s, end);

  if (end < total) return;  // prompt not finished: no event this step

  insert_prefix(s);
  s.status = SequenceStatus::RUNNING;
  s.num_cached_tokens = total;
  if (spec_active && !vr.hidden.empty()) last_hidden = vr.hidden.back();
  const int tok = sample(logits, s);
  commit_token(s, tok, events);
}

// Construction / build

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
    // 本端口投机解码只支持单流：批量投机（spec_step_batch）尚未移植，多序列
    // 同跑时草稿链 / 校验状态无法隔离，明确拒绝而不是静默串状态。
    if (impl_->cfg.max_num_seqs > 1) {
      throw std::runtime_error(
          "speculative decoding currently supports a single sequence: set "
          "max_num_seqs=1 (batch speculative decoding is not migrated)");
    }
    if (!impl_->model->supports_speculative() || !impl_->model->has_mtp()) {
      throw std::runtime_error(
          "checkpoint has no MTP head (missing mtp.* weights): spec_k requires "
          "a model with speculative decoding support");
    }
    if (impl_->cfg.spec_k + 1 > impl_->model->max_seq()) {
      throw std::runtime_error(
          "spec_k exceeds the model context: K+1 verification width does not "
          "fit max_seq");
    }
    impl_->spec_active = true;
  }

  // Always build the paged pool (forward writes K/V through the slot table),
  // attaching the radix prefix tree only when prefix caching is enabled.
  impl_->bm = std::make_unique<BlockManager>(
      BlockManager::attach(*impl_->model, impl_->cfg.num_blocks,
                           impl_->cfg.block_size, impl_->cfg.snapshots,
                           impl_->cfg.prefix_cache, impl_->cfg.max_num_seqs,
                           impl_->cfg.max_state_snapshots));
  impl_->model->reset();

  // Persistent prefix cache: open the disk store, reload entries (KV blocks are
  // imported into the device pools after reset()) and run TTL/size GC.
  if (!impl_->cfg.disk_cache_dir.empty() && impl_->cfg.prefix_cache) {
    DiskCacheConfig dc;
    dc.dir = impl_->cfg.disk_cache_dir;
    dc.ttl_hours = impl_->cfg.disk_cache_ttl_hours;
    dc.max_gb = impl_->cfg.disk_cache_max_gb;
    // Scope every disk-cache key to model identity + quantization + KV/state
    // layout ABI (plus config.json content when readable), so sharing a cache
    // directory across models/quants/ABI revisions is always a clean miss.
    const Model& m = *impl_->model;
    std::string cfg_hex = "none";
    const std::string mdir = m.model_dir();
    if (!mdir.empty()) {
      std::ifstream cf(mdir + "/config.json", std::ios::binary);
      if (cf) {
        std::string bytes((std::istreambuf_iterator<char>(cf)),
                          std::istreambuf_iterator<char>());
        if (!bytes.empty()) {
          char hex[32];
          std::snprintf(hex, sizeof(hex), "%016llx",
                        static_cast<unsigned long long>(
                            DiskCache::hash_bytes(bytes.data(), bytes.size())));
          cfg_hex = hex;
        }
      }
    }
    char meta[512];
    std::snprintf(meta, sizeof(meta),
                  "|arch=%s|vocab=%d|layers=%d|max_seq=%d|kv_block_bytes=%zu"
                  "|quant=%d|block_size=%d|config=%s",
                  m.architecture().c_str(), m.vocab_size(), m.num_layers(), m.max_seq(),
                  m.kv_block_bytes(), impl_->cfg.quant ? 1 : 0, impl_->cfg.block_size,
                  cfg_hex.c_str());
    dc.fingerprint = std::string("coffin-diskcache-v2|kv-layout=1|state-layout=1|model_dir=") +
                     mdir + meta;
    impl_->disk = std::make_unique<DiskCache>(dc);
    impl_->load_disk_cache();
  }
  impl_->built = true;
}

// Request admission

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
  s.mm = std::move(mm);
  impl_->seqs.push_back(std::move(s));
  Sequence* p = &impl_->seqs.back();
  impl_->n_requests++;
  impl_->n_prompt_tokens += p->num_prompt_tokens;
  return p;
}

// Step

std::vector<EngineEvent> LLMEngine::step() {
  Impl& d = *impl_;
  std::vector<EngineEvent> events;
  d.preempted_step.clear();
  d.made_progress = false;
  ++d.step_idx;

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
  std::vector<Sequence*> waiting;
  std::vector<Sequence*> prefilling;
  for (auto& s : d.seqs) {
    if (s.finished()) continue;
    if (s.status == SequenceStatus::RUNNING) {
      decode.push_back(&s);
    } else if (s.status == SequenceStatus::WAITING) {
      // 准入冷却：本步刚被抢占的序列不重新入批，避免让出的块立刻又被占回去。
      if (d.step_idx - s.preempted_step > Impl::kPreemptCooldown) waiting.push_back(&s);
    } else if (s.status == SequenceStatus::PREFILLING) {
      prefilling.push_back(&s);
    }
  }

  // 解码先于预填充：已经在吐 token 的请求不该被新到的 prompt 堵在后面。
  for (Sequence* s : decode) {
    if (s->finished()) continue;
    s->last_scheduled_step = d.step_idx;
    // 投机只服务贪心：随机采样无法用 argmax 校验草稿（对齐 Python 温度闸门）；
    // 上下文未达 spec_min_ctx 时贪心步更便宜，同样退回普通解码。
    const bool use_spec = d.spec_active && s->params.temperature <= 0.0 &&
                          s->num_cached_tokens >= d.cfg.spec_min_ctx;
    if (use_spec) d.run_spec_decode(*s, events);
    else d.run_decode(*s, events);
  }

  // 预填充轮转：等得最久的预填充中请求先走，避免最早准入的那条一直霸占每一步。
  std::sort(prefilling.begin(), prefilling.end(), [](Sequence* a, Sequence* b) {
    if (a->last_scheduled_step != b->last_scheduled_step)
      return a->last_scheduled_step < b->last_scheduled_step;
    return a->id < b->id;
  });

  // 准入受并发容量限制：每条活跃序列（解码/预填充）各占一行，等容量腾出再放行新请求。
  int active = static_cast<int>(decode.size()) + static_cast<int>(prefilling.size());
  std::vector<Sequence*> chunks;
  for (Sequence* w : waiting) {
    if (active >= d.cfg.max_num_seqs) break;
    chunks.push_back(w);
    ++active;
  }
  chunks.insert(chunks.end(), prefilling.begin(), prefilling.end());

  // 预算先扣解码位（每路解码一个 token），剩余额度才分给预填充分块。
  int budget = d.cfg.max_num_batched_tokens - static_cast<int>(decode.size());
  for (Sequence* s : chunks) {
    if (s->finished()) continue;
    if (budget < d.cfg.block_size) break;
    d.run_prefill(*s, budget, events);
    s->last_scheduled_step = d.step_idx;
    budget -= d.cfg.prefill_quantum;
  }

  if (events.empty() && !d.made_progress) {
    ++d.stalled_steps;
    if (d.stalled_steps >= Impl::kNoProgressLimit) {
      for (auto& s : d.seqs) {
        if (s.finished()) continue;
        std::fprintf(stderr,
                     "[kvdbg] stalled seq=%d status=%d num_cached=%d num_tokens=%d "
                     "bt=%zu free=%d blocks=%d\n",
                     s.id, static_cast<int>(s.status), s.num_cached_tokens,
                     s.num_tokens(), s.block_table.size(), d.bm->num_free(),
                     d.bm->num_blocks());
      }
      throw std::runtime_error(
          "KV pool too small: no progress for 200 steps; raise num_blocks or "
          "lower max_num_seqs");
    }
  } else {
    d.stalled_steps = 0;
  }
  return events;
}

// Convenience generate

std::vector<int> LLMEngine::generate(const std::vector<int>& prompt_tokens,
                                    const SamplingParams& params,
                                    std::string* stop_reason) {
  return generate(prompt_tokens, params, std::shared_ptr<const MMInput>(),
                  std::function<void(int)>(), stop_reason);
}

std::vector<int> LLMEngine::generate(const std::vector<int>& prompt_tokens,
                                    const SamplingParams& params,
                                    std::shared_ptr<const MMInput> mm,
                                    std::string* stop_reason) {
  return generate(prompt_tokens, params, std::move(mm),
                  std::function<void(int)>(), stop_reason);
}

std::vector<int> LLMEngine::generate(const std::vector<int>& prompt_tokens,
                                    const SamplingParams& params,
                                    std::function<void(int)> on_token,
                                    std::string* stop_reason) {
  return generate(prompt_tokens, params, std::shared_ptr<const MMInput>(),
                  std::move(on_token), stop_reason);
}

std::vector<int> LLMEngine::generate(const std::vector<int>& prompt_tokens,
                                    const SamplingParams& params,
                                    std::shared_ptr<const MMInput> mm,
                                    std::function<void(int)> on_token,
                                    std::string* stop_reason) {
  Sequence* s = add_request(prompt_tokens, params, std::move(mm));
  while (!s->finished()) {
    for (const EngineEvent& e : step()) {
      if (e.seq == s && e.has_token && on_token) on_token(e.token);
    }
  }
  if (stop_reason) *stop_reason = s->stop_reason;
  return std::vector<int>(s->token_ids.begin() + s->num_prompt_tokens,
                          s->token_ids.end());
}

void LLMEngine::stream(Sequence* seq, std::function<void(int)> on_token) {
  while (!seq->finished()) {
    for (const EngineEvent& e : step()) {
      if (e.seq == seq && e.has_token && on_token) on_token(e.token);
    }
    if (num_unfinished() == 0) break;
  }
}

void LLMEngine::abort(Sequence* seq) {
  if (seq == nullptr || seq->finished()) return;
  // 中止前把已经算过的整块前缀插进 radix cache（与抢占同一套逻辑），这样客户端
  // 重试同一个 30k 上下文时仍然能命中 prefix cache。
  impl_->insert_prefix(*seq);
  impl_->finish_seq(*seq, "abort");
  impl_->release_seq(*seq);
}

// Accessors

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
  st.spec_steps = impl_->spec_steps;
  st.spec_drafted = impl_->spec_drafted;
  st.spec_accepted = impl_->spec_accepted;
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
