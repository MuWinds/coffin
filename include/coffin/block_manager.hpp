// Coffin.cpp -- block ownership bookkeeping (ports engine/block_manager.py).
#pragma once

#include "coffin/kv_cache.hpp"
#include "coffin/model_types.hpp"
#include "coffin/radix_cache.hpp"

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace coffin {

class Model;

constexpr int DEFAULT_BLOCK_SIZE = 64;

// Pairs the paged pool with (optional) radix prefix cache and reference counts.
class BlockManager {
 public:
  // Enables paging on `model` (model owns the pool), wraps it with a radix tree
  // when `with_radix`, and returns the manager. `rows` is the number of independent
  // sequence state rows the model keeps (one per active sequence).
  static BlockManager attach(Model& model, int num_blocks, int block_size = DEFAULT_BLOCK_SIZE,
                             int snapshots = 8, bool with_radix = true, int rows = 1,
                             int max_state_snapshots = 32);

  BlockManager(PagedKVCache& pool, std::unique_ptr<RadixCache> radix, int block_size);
  BlockManager(BlockManager&&) noexcept = default;
  BlockManager& operator=(BlockManager&&) noexcept = default;

  // Extends `block_table` until it can hold `num_tokens` positions (only grows).
  // Throws OutOfBlocks when the pool is empty.
  void ensure_blocks(std::vector<int>& block_table, int num_tokens);
  // Drop every reference held by this sequence's block table and clear it.
  void release(std::vector<int>& block_table);
  void reserve(int blocks_needed);

  MatchResult match_prefix(const std::vector<int64_t>& tokens, bool require_states = false,
                           const std::vector<int64_t>* media_sigs = nullptr);
  void insert(const std::vector<int64_t>& tokens, const std::vector<int>& blocks,
              const std::map<int, std::shared_ptr<const LinearStateSnapshot>>& states_at = {},
              const std::vector<int64_t>* media_sigs = nullptr);

  // Point the pool's slot table for `row` at `blocks` (caller must hold refs).
  void assign(const std::vector<int>& blocks, int row = 0);
  void free(const std::vector<int>& blocks);
  void clear_prefix_cache();

  int block_size() const { return block_size_; }
  int num_blocks() const;
  int num_used() const;
  int num_free() const;
  bool has_radix() const { return static_cast<bool>(radix_); }
  PagedKVCache& pool() { return *pool_; }
  const PagedKVCache& pool() const { return *pool_; }
  RadixCache* radix() { return radix_.get(); }
  const RadixCache* radix() const { return radix_.get(); }

  struct Stats {
    int blocks_used = 0, blocks_total = 0;
    int cached_blocks = 0, snapshots = 0, evicted_blocks = 0;
    double snapshot_mib = 0.0;
  };
  Stats stats() const;

 private:
  PagedKVCache* pool_;
  std::unique_ptr<RadixCache> radix_;
  int block_size_;
};

}  // namespace coffin