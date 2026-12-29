// Coffin.cpp -- radix (prefix) cache over the paged KV pool (ports cache/radix_cache.py).
#pragma once

#include "coffin/kv_cache.hpp"
#include "coffin/model_types.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <vector>

namespace coffin {

// Key material for one block: `block_size` token ids plus (optionally) media
// signature values that salt the key so prompts with different images never share.
using RadixKey = std::vector<int64_t>;

struct RadixNode {
  RadixNode* parent = nullptr;
  std::map<RadixKey, std::unique_ptr<RadixNode>> children;
  RadixKey key;  // edge label owned by this node
  std::vector<int> blocks;  // physical blocks covered by this edge
  // One entry per block: snapshot of the linear-attention state at the END of that
  // block, or nullptr when none was recorded.
  std::vector<std::shared_ptr<const LinearStateSnapshot>> block_states;
  // Per-block media signatures; empty means an unsalted edge (Python None): the
  // plain token key is used and only image-free blocks may be reused.
  std::vector<RadixKey> sigs;
  bool is_terminal = false;
  uint64_t last_access = 0;
  int depth = 0;  // token depth of this node's end in the tree

  int num_blocks() const { return static_cast<int>(blocks.size()); }
};

struct MatchResult {
  std::vector<int> blocks;
  int matched_len = 0;  // tokens matched (multiple of block_size)
  std::shared_ptr<const LinearStateSnapshot> states;  // snapshot at matched_len, or null
};

// A radix tree of block-aligned KV prefixes. The tree owns one reference on every
// block it caches; eviction releases those references when the pool is short.
//
// Eviction policy (matches Python): pick unreferenced leaf nodes (every cached
// block held only by the tree, refcount == 1), least-recently-used first, and drop
// the whole leaf subtree. `reserve(n)` evicts until `n` blocks are free.
class RadixCache {
 public:
  // max_states_per_path: soft cap on linear-state checkpoints kept on any
  // root->leaf path (SGLang mamba_max_states_per_path; the deepest/tail and fork
  // checkpoints are always kept). max_state_snapshots: global LRU cap of all
  // checkpoints held by the tree (soft: never drops protected checkpoints).
  RadixCache(PagedKVCache& pool, int max_states_per_path = 8, int max_state_snapshots = 32);

  // Longest block-aligned prefix of `tokens` cached in the tree. `require_states`
  // asks for the snapshot at the match endpoint to exist (hybrid models).
  // `media_sigs`, when non-null, salts the block keys (MMInput.digest/spans).
  MatchResult match_prefix(const std::vector<int64_t>& tokens, bool require_states = false,
                           const std::vector<int64_t>* media_sigs = nullptr);

  // Insert a block-aligned prefix. `blocks.size()` must equal
  // tokens.size() / block_size. `states_at` maps an end-of-block token position to
  // its linear-attention snapshot. The tree increfs every block it keeps; blocks
  // already in the tree are not referenced twice.
  void insert(const std::vector<int64_t>& tokens, const std::vector<int>& blocks,
              const std::map<int, std::shared_ptr<const LinearStateSnapshot>>& states_at = {},
              const std::vector<int64_t>* media_sigs = nullptr);

  // Drop least-recently-used unreferenced leaves until `blocks_needed` free blocks
  // exist or nothing else can be evicted. Returns the number of blocks freed.
  int reserve(int blocks_needed);
  // Same eviction routine without a loop: evict up to `blocks_needed` blocks.
  int evict(int blocks_needed);
  void clear();

  int num_cached_blocks() const;
  int num_snapshots() const;
  size_t snapshot_bytes() const;
  int depth() const;
  int num_evicted_blocks() const { return num_evicted_blocks_; }
  double hit_rate() const;
  uint64_t last_access() const { return last_access_; }
  RadixNode* root() { return &root_; }
  const RadixNode* root() const { return &root_; }
  PagedKVCache& pool() { return *pool_; }
  int block_size() const;

 private:
  RadixNode* find_or_create_child(RadixNode* parent, const RadixKey& key);
  void split_node(RadixNode* node, size_t key_pos);
  RadixNode* touch(uint64_t counter, RadixNode* node, int depth);
  void drop_subtree_blocks(RadixNode* node);
  void release_node(RadixNode* node);
  bool subtree_evictable(const RadixNode* node) const;

  using SnapshotMap = std::map<int, std::shared_ptr<const LinearStateSnapshot>>;
  RadixNode* new_leaf(RadixNode* parent, const RadixKey& key,
                      const std::vector<int>& blocks, int start_block,
                      const SnapshotMap& states_at, const std::vector<int64_t>* media,
                      int start_token);
  void adopt_states(RadixNode* node, int i, int nb, const SnapshotMap& states_at);
  std::vector<RadixKey> signatures(const std::vector<int64_t>* media, int start_token,
                                   int n_blocks);
  void trim_states();
  RadixNode* evictable_leaf();
  RadixKey make_edge_key(const RadixNode& node) const;

  PagedKVCache* pool_;
  int max_states_per_path_;
  int max_state_snapshots_;
  uint64_t last_access_ = 0;
  int num_cached_blocks_ = 0;
  int num_snapshots_ = 0;
  int num_evicted_blocks_ = 0;
  uint64_t match_tokens_ = 0;
  uint64_t query_tokens_ = 0;
  RadixNode root_;
};

}  // namespace coffin