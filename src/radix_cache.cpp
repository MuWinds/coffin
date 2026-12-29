// Coffin.cpp -- radix prefix cache over the paged KV pool (ports cache/radix_cache.py).
#include "coffin/radix_cache.hpp"

#include <algorithm>
#include <set>
#include <utility>

namespace coffin {

namespace {

constexpr int64_t TEXT_MEDIA_ID = 0;
// Mirrors utils/mm_input.py:IMAGE_TOKEN_ID.
constexpr int64_t IMAGE_TOKEN_ID = 248056;

RadixKey block_signature(const std::vector<int64_t>* media, int start, int bs) {
  if (media == nullptr) return RadixKey{TEXT_MEDIA_ID};
  const int end = std::min(start + bs, static_cast<int>(media->size()));
  std::set<int64_t> ids;
  for (int p = start; p < end; ++p) ids.insert((*media)[p]);
  RadixKey sig(ids.begin(), ids.end());
  return sig.empty() ? RadixKey{TEXT_MEDIA_ID} : sig;
}

RadixKey make_child_key(const std::vector<int64_t>& tokens,
                        const std::vector<int64_t>* media, int start, int bs) {
  RadixKey key(tokens.begin() + start, tokens.begin() + start + bs);
  if (media == nullptr) return key;
  RadixKey sig = block_signature(media, start, bs);
  if (sig == RadixKey{TEXT_MEDIA_ID}) return key;
  key.insert(key.end(), sig.begin(), sig.end());
  return key;
}

bool signature_ok(const RadixNode& node, int k, const RadixKey& seg,
                  const RadixKey& qsig) {
  if (node.sigs.empty()) {
    if (qsig != RadixKey{TEXT_MEDIA_ID}) return false;
    for (int64_t t : seg) {
      if (t == IMAGE_TOKEN_ID) return false;
    }
    return true;
  }
  return qsig == node.sigs[k];
}

}  // namespace

RadixCache::RadixCache(PagedKVCache& pool, int max_states_per_path, int max_state_snapshots)
    : pool_(&pool), max_states_per_path_(max_states_per_path),
      max_state_snapshots_(max_state_snapshots) {
  root_.parent = nullptr;
}

int RadixCache::block_size() const { return pool_->block_size(); }

RadixKey RadixCache::make_edge_key(const RadixNode& node) const {
  const int bs = block_size();
  RadixKey key(node.key.begin(), node.key.begin() + bs);
  if (!node.sigs.empty() && node.sigs[0] != RadixKey{TEXT_MEDIA_ID}) {
    key.insert(key.end(), node.sigs[0].begin(), node.sigs[0].end());
  }
  return key;
}

RadixNode* RadixCache::find_or_create_child(RadixNode* parent, const RadixKey& key) {
  auto it = parent->children.find(key);
  if (it != parent->children.end()) return it->second.get();
  auto node = std::unique_ptr<RadixNode>(new RadixNode);
  node->parent = parent;
  node->key = key;
  RadixNode* raw = node.get();
  parent->children[key] = std::move(node);
  return raw;
}

RadixNode* RadixCache::touch(uint64_t counter, RadixNode* node, int depth) {
  node->last_access = counter;
  node->depth = depth;
  return node;
}

bool RadixCache::subtree_evictable(const RadixNode* node) const {
  for (int b : node->blocks) {
    if (pool_->refcount(b) != 1) return false;
  }
  for (const auto& kv : node->children) {
    if (!subtree_evictable(kv.second.get())) return false;
  }
  return true;
}

void RadixCache::drop_subtree_blocks(RadixNode* node) {
  for (int b : node->blocks) pool_->decref(b);
  for (const auto& kv : node->children) drop_subtree_blocks(kv.second.get());
}

void RadixCache::release_node(RadixNode* node) {
  for (const auto& kv : node->children) drop_subtree_blocks(kv.second.get());
  node->children.clear();
}

// matching

MatchResult RadixCache::match_prefix(const std::vector<int64_t>& tokens,
                                     bool require_states,
                                     const std::vector<int64_t>* media) {
  query_tokens_ += tokens.size();
  const int bs = block_size();
  RadixNode* node = &root_;
  std::vector<int> out;
  int i = 0;
  const uint64_t now = ++last_access_;
  int cp_len = 0, cp_n = 0;
  std::shared_ptr<const LinearStateSnapshot> cp_states;

  while (i + bs <= static_cast<int>(tokens.size())) {
    RadixKey ckey = make_child_key(tokens, media, i, bs);
    auto it = node->children.find(ckey);
    if (it == node->children.end()) break;
    RadixNode* child = it->second.get();
    const int m = static_cast<int>(child->blocks.size());
    int nb = 0;
    while (nb < m && (i + (nb + 1) * bs) <= static_cast<int>(tokens.size())) {
      RadixKey seg(tokens.begin() + i + nb * bs, tokens.begin() + i + (nb + 1) * bs);
      RadixKey ref(child->key.begin() + nb * bs, child->key.begin() + (nb + 1) * bs);
      if (seg != ref) break;
      if (media != nullptr) {
        RadixKey qsig = block_signature(media, i + nb * bs, bs);
        if (!signature_ok(*child, nb, seg, qsig)) break;
      }
      ++nb;
    }
    for (int k = 0; k < nb; ++k) {
      pool_->incref(child->blocks[k]);
      out.push_back(child->blocks[k]);
    }
    if (require_states && nb > 0) {
      for (int k = nb - 1; k >= 0; --k) {
        if (child->block_states[k]) {
          cp_len = i + (k + 1) * bs;
          cp_n = static_cast<int>(out.size()) - (nb - (k + 1));
          cp_states = child->block_states[k];
          break;
        }
      }
    }
    i += nb * bs;
    if (nb < m) break;  // partial edge: divergence inside this edge
    touch(now, child, node->depth + 1);
    node = child;
  }

  if (require_states && cp_n < static_cast<int>(out.size())) {
    for (int k = cp_n; k < static_cast<int>(out.size()); ++k) {
      pool_->decref(out[k]);
    }
    out.resize(cp_n);
    i = cp_len;
  }

  match_tokens_ += i;
  return MatchResult{out, i, cp_states};
}

// insertion

std::vector<RadixKey> RadixCache::signatures(const std::vector<int64_t>* media,
                                              int start_token, int n_blocks) {
  std::vector<RadixKey> sigs;
  if (media == nullptr) return sigs;
  const int bs = block_size();
  for (int k = 0; k < n_blocks; ++k) {
    sigs.push_back(block_signature(media, start_token + k * bs, bs));
  }
  bool all_text = true;
  for (const RadixKey& s : sigs) {
    if (s != RadixKey{TEXT_MEDIA_ID}) {
      all_text = false;
      break;
    }
  }
  if (all_text) sigs.clear();
  return sigs;
}

RadixNode* RadixCache::new_leaf(RadixNode* parent, const RadixKey& key,
                                const std::vector<int>& blocks, int start_block,
                                const SnapshotMap& states_at,
                                const std::vector<int64_t>* media, int start_token) {
  auto node = std::unique_ptr<RadixNode>(new RadixNode);
  node->parent = parent;
  node->key = key;
  node->blocks = blocks;
  for (int b : node->blocks) pool_->incref(b);
  node->block_states.resize(node->blocks.size());
  for (int k = 0; k < static_cast<int>(node->blocks.size()); ++k) {
    int pos = (start_block + k + 1) * block_size();
    auto st = states_at.find(pos);
    if (st != states_at.end()) node->block_states[k] = st->second;
  }
  node->sigs = signatures(media, start_token, static_cast<int>(node->blocks.size()));
  node->is_terminal = true;
  // A fresh node is the most recently used one: without this its checkpoints
  // would carry last_access == 0 and be the first trimmed.
  node->last_access = ++last_access_;
  RadixNode* raw = node.get();
  parent->children[make_edge_key(*raw)] = std::move(node);
  trim_states();
  return raw;
}

void RadixCache::adopt_states(RadixNode* node, int i, int nb,
                              const SnapshotMap& states_at) {
  for (int k = 0; k < nb; ++k) {
    int pos = i + (k + 1) * block_size();
    if (node->block_states[k] == nullptr) {
      auto st = states_at.find(pos);
      if (st != states_at.end()) {
        node->block_states[k] = st->second;
        trim_states();
      }
    }
  }
}

void RadixCache::split_node(RadixNode* child, size_t key_pos) {
  const int bs = block_size();
  const int nb = static_cast<int>(key_pos / bs);
  RadixNode* gp = child->parent;

  std::unique_ptr<RadixNode> owned;
  for (auto it = gp->children.begin(); it != gp->children.end(); ++it) {
    if (it->second.get() == child) {
      owned = std::move(it->second);
      gp->children.erase(it);
      break;
    }
  }

  auto mid = std::unique_ptr<RadixNode>(new RadixNode);
  mid->parent = gp;
  const size_t cut_tok = static_cast<size_t>(nb) * bs;
  mid->key.assign(child->key.begin(), child->key.begin() + cut_tok);
  mid->blocks.assign(child->blocks.begin(), child->blocks.begin() + nb);
  mid->block_states.assign(child->block_states.begin(),
                           child->block_states.begin() + nb);
  mid->last_access = child->last_access;
  if (!child->sigs.empty()) {
    mid->sigs.assign(child->sigs.begin(), child->sigs.begin() + nb);
  }

  child->key.erase(child->key.begin(), child->key.begin() + cut_tok);
  child->blocks.erase(child->blocks.begin(), child->blocks.begin() + nb);
  child->block_states.erase(child->block_states.begin(),
                           child->block_states.begin() + nb);
  if (!child->sigs.empty()) {
    child->sigs.erase(child->sigs.begin(), child->sigs.begin() + nb);
    bool all_text = true;
    for (const RadixKey& s : child->sigs) {
      if (s != RadixKey{TEXT_MEDIA_ID}) {
        all_text = false;
        break;
      }
    }
    if (all_text) child->sigs.clear();
  }

  child->parent = mid.get();
  mid->children[make_edge_key(*child)] = std::move(owned);
  gp->children[make_edge_key(*mid)] = std::move(mid);
}

void RadixCache::insert(const std::vector<int64_t>& tokens,
                       const std::vector<int>& blocks, const SnapshotMap& states_at,
                       const std::vector<int64_t>* media) {
  const int bs = block_size();
  const int n_full = static_cast<int>(tokens.size() / bs) * bs;
  if (n_full == 0) return;

  std::vector<int64_t> toks(tokens.begin(), tokens.begin() + n_full);
  std::vector<int> blks(blocks.begin(),
                       blocks.begin() + std::min(static_cast<int>(blocks.size()),
                                                 n_full / bs));

  RadixNode* node = &root_;
  int i = 0;
  while (i < static_cast<int>(toks.size())) {
    RadixKey ckey = make_child_key(toks, media, i, bs);
    auto it = node->children.find(ckey);
    if (it == node->children.end()) {
      std::vector<int> rest_blocks(blks.begin() + i / bs, blks.end());
      new_leaf(node, RadixKey(toks.begin() + i, toks.end()), rest_blocks, i / bs,
               states_at, media, i);
      return;
    }
    RadixNode* child = it->second.get();
    const int m = static_cast<int>(child->blocks.size());
    int nb = 0;
    while (nb < m && (i + (nb + 1) * bs) <= static_cast<int>(toks.size())) {
      RadixKey seg(toks.begin() + i + nb * bs, toks.begin() + i + (nb + 1) * bs);
      RadixKey ref(child->key.begin() + nb * bs, child->key.begin() + (nb + 1) * bs);
      if (seg != ref) break;
      if (media != nullptr) {
        RadixKey qsig = block_signature(media, i + nb * bs, bs);
        if (!signature_ok(*child, nb, seg, qsig)) break;
      }
      ++nb;
    }
    if (nb == m && (i + m * bs) < static_cast<int>(toks.size())) {
      i += m * bs;
      node = child;
      continue;
    }
    if (nb == m) {
      adopt_states(child, i, nb, states_at);
      return;
    }
    split_node(child, static_cast<size_t>(nb) * bs);
    RadixNode* mid = child->parent;
    std::vector<int64_t> rest_tok(toks.begin() + i + nb * bs, toks.end());
    std::vector<int> rest_blk(blks.begin() + i / bs + nb, blks.end());
    if (!rest_tok.empty()) {
      new_leaf(mid, rest_tok, rest_blk, (i + nb * bs) / bs, states_at, media,
               i + nb * bs);
    }
    return;
  }
}

// eviction

RadixNode* RadixCache::evictable_leaf() {
  RadixNode* best = nullptr;
  uint64_t best_t = ~static_cast<uint64_t>(0);
  std::vector<RadixNode*> stack{&root_};
  while (!stack.empty()) {
    RadixNode* n = stack.back();
    stack.pop_back();
    for (const auto& kv : n->children) {
      RadixNode* c = kv.second.get();
      if (c->children.empty() && subtree_evictable(c)) {
        if (c->last_access < best_t) {
          best = c;
          best_t = c->last_access;
        }
      } else if (!c->children.empty()) {
        stack.push_back(c);
      }
    }
  }
  return best;
}

int RadixCache::evict(int blocks_needed) {
  int freed = 0;
  while (pool_->num_free() < blocks_needed) {
    RadixNode* leaf = evictable_leaf();
    if (leaf == nullptr) break;
    for (int b : leaf->blocks) pool_->decref(b);
    freed += static_cast<int>(leaf->blocks.size());
    num_evicted_blocks_ += static_cast<int>(leaf->blocks.size());
    RadixNode* gp = leaf->parent;
    for (auto it = gp->children.begin(); it != gp->children.end(); ++it) {
      if (it->second.get() == leaf) {
        gp->children.erase(it);
        break;
      }
    }
  }
  return freed;
}

int RadixCache::reserve(int blocks_needed) {
  if (pool_->num_free() < blocks_needed) return evict(blocks_needed);
  return 0;
}

void RadixCache::clear() {
  std::vector<RadixNode*> stack{&root_};
  while (!stack.empty()) {
    RadixNode* n = stack.back();
    stack.pop_back();
    for (int b : n->blocks) pool_->decref(b);
    for (const auto& kv : n->children) stack.push_back(kv.second.get());
  }
  root_ = RadixNode();
}

// statistics

int RadixCache::num_cached_blocks() const {
  int n = 0;
  std::vector<const RadixNode*> stack{&root_};
  while (!stack.empty()) {
    const RadixNode* node = stack.back();
    stack.pop_back();
    n += static_cast<int>(node->blocks.size());
    for (const auto& kv : node->children) stack.push_back(kv.second.get());
  }
  return n;
}

int RadixCache::num_snapshots() const {
  int n = 0;
  std::vector<const RadixNode*> stack{&root_};
  while (!stack.empty()) {
    const RadixNode* node = stack.back();
    stack.pop_back();
    for (const auto& s : node->block_states) {
      if (s) ++n;
    }
    for (const auto& kv : node->children) stack.push_back(kv.second.get());
  }
  return n;
}

size_t RadixCache::snapshot_bytes() const {
  // Mirrors Python: 24 layers x ([32,128,128] fp32 recurrent + 8192x3 fp32 conv).
  return static_cast<size_t>(num_snapshots()) * 24 *
         (32 * 128 * 128 * 4 + 8192 * 3 * 4);
}

int RadixCache::depth() const {
  int best = 0;
  std::vector<std::pair<const RadixNode*, int>> stack{{&root_, 0}};
  while (!stack.empty()) {
    auto [node, d] = stack.back();
    stack.pop_back();
    best = std::max(best, d);
    for (const auto& kv : node->children) {
      stack.push_back({kv.second.get(), d + 1});
    }
  }
  return best;
}

double RadixCache::hit_rate() const {
  if (query_tokens_ == 0) return 0.0;
  return static_cast<double>(match_tokens_) / static_cast<double>(query_tokens_);
}

void RadixCache::trim_states() {
  if (max_state_snapshots_ <= 0 && max_states_per_path_ <= 0) return;
  if (root_.children.empty()) return;
  const int bs = block_size();

  struct Holder {
    RadixNode* node = nullptr;
    int k = -1;
    int pos = 0;   // token position of the checkpoint along its root->leaf path
    uint64_t at = 0;
    bool keep = false;
  };
  std::vector<Holder> hs;
  auto node_base = [&](const RadixNode* n) {
    int base = 0;
    for (const RadixNode* p = n->parent; p != nullptr; p = p->parent) {
      base += static_cast<int>(p->blocks.size()) * bs;
    }
    return base;
  };
  std::vector<RadixNode*> leaves;
  std::vector<RadixNode*> forks;
  std::vector<RadixNode*> stack{&root_};
  while (!stack.empty()) {
    RadixNode* n = stack.back();
    stack.pop_back();
    if (n->children.empty()) leaves.push_back(n);
    else if (n->children.size() > 1) forks.push_back(n);
    const int base = node_base(n);
    for (int k = 0; k < static_cast<int>(n->block_states.size()); ++k) {
      if (n->block_states[k]) hs.push_back({n, k, base + (k + 1) * bs, n->last_access, false});
    }
    for (const auto& kv : n->children) stack.push_back(kv.second.get());
  }
  if (hs.empty()) return;

  // Checkpoints on the root->tail path, shallowest first.
  auto path_of = [&](RadixNode* tail) {
    std::vector<int> out;
    for (RadixNode* n = tail; n != nullptr; n = n->parent) {
      for (int i = 0; i < static_cast<int>(hs.size()); ++i) {
        if (hs[i].node == n) out.push_back(i);
      }
    }
    std::sort(out.begin(), out.end(), [&](int a, int b) { return hs[a].pos < hs[b].pos; });
    return out;
  };

  // Protected: the deepest checkpoint of every tail path and of every fork
  // (SGLang keeps tail / fork checkpoints; only shallow interior ones go).
  auto protect_deepest = [&](RadixNode* end) {
    auto path = path_of(end);
    for (int i = static_cast<int>(path.size()) - 1; i >= 0; --i) {
      if (hs[path[i]].node != nullptr) {
        hs[path[i]].keep = true;
        return;
      }
    }
  };
  for (RadixNode* n : leaves) protect_deepest(n);
  for (RadixNode* n : forks) protect_deepest(n);

  // Per-path soft cap: drop the shallowest unprotected checkpoints beyond it.
  if (max_states_per_path_ > 0) {
    for (RadixNode* leaf : leaves) {
      auto path = path_of(leaf);
      int live = 0;
      for (int idx : path) if (hs[idx].node != nullptr) ++live;
      for (int idx : path) {
        if (live <= max_states_per_path_) break;
        if (hs[idx].keep || hs[idx].node == nullptr) continue;
        hs[idx].node->block_states[hs[idx].k].reset();
        hs[idx].node = nullptr;
        --live;
      }
    }
  }
  // Global soft cap: LRU over the remaining unprotected checkpoints.
  if (max_state_snapshots_ > 0) {
    int live = 0;
    std::vector<int> cand;
    for (int i = 0; i < static_cast<int>(hs.size()); ++i) {
      if (hs[i].node == nullptr) continue;
      ++live;
      if (!hs[i].keep) cand.push_back(i);
    }
    if (live > max_state_snapshots_) {
      std::sort(cand.begin(), cand.end(), [&](int a, int b) { return hs[a].at < hs[b].at; });
      for (int idx : cand) {
        if (live <= max_state_snapshots_) break;
        hs[idx].node->block_states[hs[idx].k].reset();
        hs[idx].node = nullptr;
        --live;
      }
    }
  }
}

}  // namespace coffin
