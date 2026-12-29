// Coffin.cpp -- block ownership bookkeeping (ports engine/block_manager.py).
#include "coffin/block_manager.hpp"

#include "coffin/model.hpp"

#include <cmath>

namespace coffin {

BlockManager::BlockManager(PagedKVCache& pool, std::unique_ptr<RadixCache> radix,
                           int block_size)
    : pool_(&pool), radix_(std::move(radix)), block_size_(block_size) {}

BlockManager BlockManager::attach(Model& model, int num_blocks, int block_size,
                                  int snapshots, bool with_radix, int rows,
                                  int max_state_snapshots) {
  // enable_paging is called at most once: the model owns the pool afterwards.
  if (model.paged_kv() == nullptr) {
    // rows 按并发序列数开：每条活跃序列占一行递推态，互不覆盖。
    model.enable_paging(num_blocks, block_size, std::max(1, rows));
  }
  PagedKVCache* pool = model.paged_kv();
  std::unique_ptr<RadixCache> radix;
  if (with_radix) radix.reset(new RadixCache(*pool, snapshots, max_state_snapshots));
  return BlockManager(*pool, std::move(radix), block_size);
}

void BlockManager::ensure_blocks(std::vector<int>& block_table, int num_tokens) {
  const int need = (num_tokens + block_size_ - 1) / block_size_;
  while (static_cast<int>(block_table.size()) < need) {
    block_table.push_back(pool_->alloc());
  }
}

void BlockManager::release(std::vector<int>& block_table) {
  free(block_table);
  block_table.clear();
}

void BlockManager::reserve(int blocks_needed) {
  if (radix_) radix_->reserve(blocks_needed);
}

MatchResult BlockManager::match_prefix(const std::vector<int64_t>& tokens,
                                       bool require_states,
                                       const std::vector<int64_t>* media_sigs) {
  if (!radix_) return MatchResult{};
  return radix_->match_prefix(tokens, require_states, media_sigs);
}

void BlockManager::insert(
    const std::vector<int64_t>& tokens, const std::vector<int>& blocks,
    const std::map<int, std::shared_ptr<const LinearStateSnapshot>>& states_at,
    const std::vector<int64_t>* media_sigs) {
  if (radix_) radix_->insert(tokens, blocks, states_at, media_sigs);
}

void BlockManager::assign(const std::vector<int>& blocks, int row) {
  pool_->assign_table(blocks, 0, row);
}

void BlockManager::free(const std::vector<int>& blocks) {
  pool_->free_blocks(blocks);
}

void BlockManager::clear_prefix_cache() {
  if (radix_) radix_->clear();
}

int BlockManager::num_blocks() const { return pool_->num_blocks(); }
int BlockManager::num_used() const { return pool_->num_used(); }
int BlockManager::num_free() const { return pool_->num_free(); }

BlockManager::Stats BlockManager::stats() const {
  Stats s;
  s.blocks_used = pool_->num_used();
  s.blocks_total = pool_->num_blocks();
  if (radix_) {
    s.cached_blocks = radix_->num_cached_blocks();
    s.snapshots = radix_->num_snapshots();
    s.evicted_blocks = radix_->num_evicted_blocks();
    const double mib = static_cast<double>(radix_->snapshot_bytes()) / 1048576.0;
    s.snapshot_mib = std::round(mib * 10.0) / 10.0;
  }
  return s;
}

}  // namespace coffin
