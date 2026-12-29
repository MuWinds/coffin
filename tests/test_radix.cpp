#include "test_util.hpp"

#include "coffin/block_manager.hpp"
#include "coffin/radix_cache.hpp"

#include <memory>
#include <vector>

using namespace coffin;

namespace {

PagedKVCache make_pool(int blocks, int bs) {
  return PagedKVCache(1, 1, 2, blocks, bs, 32, 1);
}

std::shared_ptr<LinearStateSnapshot> make_snapshot(int tag) {
  auto s = std::make_shared<LinearStateSnapshot>();
  LinearLayerState st;
  st.layer = 0;
  st.recurrent = {static_cast<float>(tag), 2.0f, 3.0f, 4.0f};
  s->layers[0] = st;
  return s;
}

using SnapshotMap = std::map<int, std::shared_ptr<const LinearStateSnapshot>>;

}  // namespace

TEST(radix_insert_full_hit) {
  PagedKVCache pool = make_pool(8, 4);
  RadixCache radix(pool, 8);

  std::vector<int64_t> tok = {1, 2, 3, 4, 5, 6, 7, 8};
  int b0 = pool.alloc();
  int b1 = pool.alloc();
  radix.insert(tok, {b0, b1});
  // Caller drops its own reference; the tree keeps the only remaining one.
  pool.free_blocks({b0, b1});

  CHECK_EQ(radix.num_cached_blocks(), 2);
  CHECK_EQ(pool.num_free(), 6);
  CHECK_EQ(pool.refcount(b0), 1);
  CHECK_EQ(pool.refcount(b1), 1);

  MatchResult r = radix.match_prefix(tok);
  CHECK_EQ(r.matched_len, 8);
  CHECK_EQ(static_cast<int>(r.blocks.size()), 2);
  CHECK_EQ(pool.refcount(b0), 2);

  // Caller drops its references; the tree's reference keeps the blocks alive.
  pool.free_blocks(r.blocks);
  CHECK_EQ(pool.refcount(b0), 1);
  CHECK_EQ(pool.num_free(), 6);
}

TEST(radix_partial_hit_splits_edge) {
  PagedKVCache pool = make_pool(8, 4);
  RadixCache radix(pool, 8);

  std::vector<int64_t> tokA = {1, 2, 3, 4, 5, 6, 7, 8};
  int a0 = pool.alloc();
  int a1 = pool.alloc();
  radix.insert(tokA, {a0, a1});
  pool.free_blocks({a0, a1});

  std::vector<int64_t> tokB = {1, 2, 3, 4, 9, 10, 11, 12};
  int b2 = pool.alloc();
  int b3 = pool.alloc();
  radix.insert(tokB, {b2, b3});
  pool.free_blocks({b2, b3});

  // A third prompt shares only the first block with both stored prefixes.
  std::vector<int64_t> tokC = {1, 2, 3, 4, 7, 7, 7, 7};
  MatchResult r = radix.match_prefix(tokC);
  CHECK_EQ(r.matched_len, 4);
  CHECK_EQ(static_cast<int>(r.blocks.size()), 1);
  CHECK_EQ(r.blocks[0], a0);
  pool.free_blocks(r.blocks);

  // Shared head a0, A tail a1, B tail b3.
  CHECK_EQ(radix.num_cached_blocks(), 3);
}

TEST(radix_repeated_insert_no_double_ref) {
  PagedKVCache pool = make_pool(8, 4);
  RadixCache radix(pool, 8);

  std::vector<int64_t> tok = {1, 2, 3, 4, 5, 6, 7, 8};
  int b0 = pool.alloc();
  int b1 = pool.alloc();
  radix.insert(tok, {b0, b1});
  radix.insert(tok, {b0, b1});
  pool.free_blocks({b0, b1});

  CHECK_EQ(radix.num_cached_blocks(), 2);
  CHECK_EQ(pool.refcount(b0), 1);
  CHECK_EQ(pool.refcount(b1), 1);
}

TEST(radix_require_states_hit_and_miss) {
  PagedKVCache pool = make_pool(8, 4);
  RadixCache radix(pool, 8);

  std::vector<int64_t> tok = {1, 2, 3, 4, 5, 6, 7, 8};
  int b0 = pool.alloc();
  int b1 = pool.alloc();
  SnapshotMap states;
  states[4] = make_snapshot(7);
  radix.insert(tok, {b0, b1}, states);
  pool.free_blocks({b0, b1});

  // Snapshot sits at the first block boundary, so the match truncates there.
  MatchResult hit = radix.match_prefix(tok, true);
  CHECK_EQ(hit.matched_len, 4);
  CHECK_EQ(static_cast<int>(hit.blocks.size()), 1);
  CHECK(static_cast<bool>(hit.states));
  pool.free_blocks(hit.blocks);

  // A prefix without any snapshot cannot serve a require_states match.
  PagedKVCache pool2 = make_pool(8, 4);
  RadixCache radix2(pool2, 8);
  std::vector<int64_t> tok2 = {9, 9, 9, 9, 8, 8, 8, 8};
  int c0 = pool2.alloc();
  int c1 = pool2.alloc();
  radix2.insert(tok2, {c0, c1});
  pool2.free_blocks({c0, c1});
  MatchResult miss = radix2.match_prefix(tok2, true);
  CHECK_EQ(miss.matched_len, 0);
  CHECK(miss.blocks.empty());
  CHECK(!miss.states);
}

TEST(radix_snapshot_per_path_cap_keeps_deepest) {
  PagedKVCache pool = make_pool(8, 4);
  RadixCache radix(pool, /*max_states_per_path=*/1, /*max_state_snapshots=*/8);

  // One 8-token prompt with checkpoints at 4 and 8: the per-path cap keeps the
  // deepest (tail) checkpoint and drops the shallow interior one.
  std::vector<int64_t> tokA = {1, 2, 3, 4, 5, 6, 7, 8};
  int a0 = pool.alloc();
  int a1 = pool.alloc();
  SnapshotMap sa;
  sa[4] = make_snapshot(1);
  sa[8] = make_snapshot(2);
  radix.insert(tokA, {a0, a1}, sa);
  pool.free_blocks({a0, a1});
  CHECK_EQ(radix.num_snapshots(), 1);
  MatchResult hit = radix.match_prefix(tokA, true);
  CHECK_EQ(hit.matched_len, 8);
  pool.free_blocks(hit.blocks);

  // An unrelated prompt keeps its own tail checkpoint: caps are per path.
  std::vector<int64_t> tokB = {9, 9, 9, 9, 8, 8, 8, 8};
  int b0 = pool.alloc();
  int b1 = pool.alloc();
  SnapshotMap sb;
  sb[4] = make_snapshot(3);
  radix.insert(tokB, {b0, b1}, sb);
  pool.free_blocks({b0, b1});
  CHECK_EQ(radix.num_snapshots(), 2);
}

TEST(radix_snapshot_global_budget_trims_lru) {
  PagedKVCache pool = make_pool(16, 4);
  RadixCache radix(pool, /*max_states_per_path=*/-1, /*max_state_snapshots=*/2);

  std::vector<int64_t> tok;
  for (int i = 0; i < 40; ++i) tok.push_back(i + 1);
  std::vector<int> blocks;
  for (int k = 0; k < 10; ++k) blocks.push_back(pool.alloc());
  SnapshotMap st;
  st[4] = make_snapshot(1);
  st[8] = make_snapshot(2);
  st[12] = make_snapshot(3);
  st[16] = make_snapshot(4);
  radix.insert(tok, blocks, st);
  pool.free_blocks(blocks);

  // Global cap 2: the protected tail (16) plus one older checkpoint survive.
  CHECK_EQ(radix.num_snapshots(), 2);
  MatchResult hit = radix.match_prefix(tok, true);
  CHECK_EQ(hit.matched_len, 16);
  pool.free_blocks(hit.blocks);
}

TEST(radix_lru_eviction_order) {
  PagedKVCache pool = make_pool(4, 4);
  RadixCache radix(pool, 8);

  int a0 = pool.alloc();
  radix.insert({1, 2, 3, 4}, {a0});
  pool.free_blocks({a0});
  int b0 = pool.alloc();
  radix.insert({5, 6, 7, 8}, {b0});
  pool.free_blocks({b0});
  int c0 = pool.alloc();
  radix.insert({9, 10, 11, 12}, {c0});
  pool.free_blocks({c0});
  CHECK_EQ(pool.num_free(), 1);

  // Refresh A so it is the most-recently-used leaf.
  MatchResult ra = radix.match_prefix({1, 2, 3, 4});
  pool.free_blocks(ra.blocks);

  // B and C are the oldest leaves and go first.
  radix.reserve(3);
  CHECK_EQ(pool.num_free(), 3);
  CHECK_EQ(radix.num_evicted_blocks(), 2);
}

TEST(radix_reserve_evicts_until_enough) {
  PagedKVCache pool = make_pool(4, 4);
  RadixCache radix(pool, 8);

  int a0 = pool.alloc();
  radix.insert({1, 2, 3, 4}, {a0});
  pool.free_blocks({a0});
  int b0 = pool.alloc();
  radix.insert({5, 6, 7, 8}, {b0});
  pool.free_blocks({b0});
  CHECK_EQ(pool.num_free(), 2);

  int freed = radix.reserve(4);
  CHECK(freed >= 2);
  CHECK_EQ(pool.num_free(), 4);
}

TEST(radix_clear_releases_tree_refs) {
  PagedKVCache pool = make_pool(8, 4);
  RadixCache radix(pool, 8);

  int b0 = pool.alloc();
  int b1 = pool.alloc();
  radix.insert({1, 2, 3, 4, 5, 6, 7, 8}, {b0, b1});
  pool.free_blocks({b0, b1});
  CHECK_EQ(pool.num_free(), 6);

  radix.clear();
  CHECK_EQ(pool.num_free(), 8);
  CHECK_EQ(radix.num_cached_blocks(), 0);
}

TEST(radix_evict_skips_sequence_held_blocks) {
  PagedKVCache pool = make_pool(4, 4);
  RadixCache radix(pool, 8);

  int a0 = pool.alloc();
  radix.insert({1, 2, 3, 4}, {a0});
  pool.free_blocks({a0});
  int b0 = pool.alloc();
  radix.insert({5, 6, 7, 8}, {b0});
  pool.free_blocks({b0});

  // A sequence still holds a0: its leaf must not be evictable.
  pool.incref(a0);
  radix.reserve(4);

  CHECK_EQ(pool.refcount(a0), 2);
  CHECK_EQ(pool.refcount(b0), 0);
  CHECK_EQ(pool.num_free(), 3);
  CHECK_EQ(radix.num_evicted_blocks(), 1);

  pool.decref(a0);
}

TEST(radix_stats_fields) {
  PagedKVCache pool = make_pool(8, 4);
  RadixCache radix(pool, 8);

  std::vector<int64_t> tok = {1, 2, 3, 4, 5, 6, 7, 8};
  int b0 = pool.alloc();
  int b1 = pool.alloc();
  SnapshotMap states;
  states[4] = make_snapshot(3);
  radix.insert(tok, {b0, b1}, states);
  pool.free_blocks({b0, b1});

  MatchResult r = radix.match_prefix(tok);
  pool.free_blocks(r.blocks);

  CHECK_EQ(radix.num_cached_blocks(), 2);
  CHECK_EQ(radix.num_snapshots(), 1);
  CHECK_EQ(radix.depth(), 1);
  CHECK_NEAR(radix.hit_rate(), 1.0, 1e-12);
  CHECK(radix.snapshot_bytes() > 0);
}

TEST(block_manager_delegation) {
  PagedKVCache pool = make_pool(8, 4);
  std::unique_ptr<RadixCache> rx(new RadixCache(pool, 8));
  BlockManager bm(pool, std::move(rx), 4);

  std::vector<int> table;
  bm.ensure_blocks(table, 8);
  CHECK_EQ(static_cast<int>(table.size()), 2);

  std::vector<int64_t> tok = {1, 2, 3, 4, 5, 6, 7, 8};
  bm.insert(tok, table);
  CHECK_EQ(bm.radix()->num_cached_blocks(), 2);

  MatchResult r = bm.match_prefix(tok);
  CHECK_EQ(r.matched_len, 8);
  bm.free(r.blocks);

  bm.assign(table, 0);
  CHECK_EQ(pool.slot_for(0, 0), static_cast<int64_t>(table[0] * 4));

  BlockManager::Stats s = bm.stats();
  CHECK_EQ(s.blocks_total, 8);
  CHECK_EQ(s.cached_blocks, 2);
  CHECK_EQ(s.snapshots, 0);

  bm.release(table);
  bm.clear_prefix_cache();
  CHECK_EQ(bm.radix()->num_cached_blocks(), 0);
}
