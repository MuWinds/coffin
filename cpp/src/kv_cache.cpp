// Coffin.cpp -- paged int8 KV pool implementation (ports cache/paged_cache.py).
#include "coffin/kv_cache.hpp"

#include <algorithm>
#include <cstring>

namespace coffin {

PagedKVCache::PagedKVCache(int n_layers, int nkv, int hd, int num_blocks,
                           int block_size, int max_seq, int rows)
    : n_layers_(n_layers),
      nkv_(nkv),
      hd_(hd),
      num_blocks_(num_blocks),
      block_size_(block_size),
      max_seq_(max_seq),
      rows_(rows < 1 ? 1 : rows),
      num_slots_(num_blocks * block_size) {
  const int64_t data_per_layer = static_cast<int64_t>(num_slots_) * nkv_ * hd_;
  const int64_t scale_per_layer = static_cast<int64_t>(num_slots_) * nkv_;
  k_.assign(static_cast<size_t>(n_layers_) * data_per_layer, 0);
  v_.assign(k_.size(), 0);
  kscale_.assign(static_cast<size_t>(n_layers_) * scale_per_layer, 1.0f);
  vscale_.assign(kscale_.size(), 1.0f);
  pos2slot_.assign(static_cast<size_t>(rows_) * max_seq_, -1);
  refcount_.assign(num_blocks_, 0);
  free_.reserve(num_blocks_);
  // Python: free = list(range(num_blocks - 1, -1, -1)), pop() returns block 0 first.
  for (int b = num_blocks_ - 1; b >= 0; --b) free_.push_back(b);
}

// ---- block bookkeeping ----

int PagedKVCache::alloc() {
  if (free_.empty()) throw OutOfBlocks();
  int b = free_.back();
  free_.pop_back();
  refcount_[b] = 1;
  return b;
}

void PagedKVCache::incref(int block) { refcount_[block] += 1; }

void PagedKVCache::decref(int block) {
  refcount_[block] -= 1;
  if (refcount_[block] == 0) free_.push_back(block);
}

int PagedKVCache::refcount(int block) const { return refcount_[block]; }

void PagedKVCache::free_blocks(const std::vector<int>& blocks) {
  for (int b : blocks) decref(b);
}

void PagedKVCache::copy_block(int src, int dst) {
  const int bs = block_size_;
  const int64_t slot_data = static_cast<int64_t>(bs) * nkv_ * hd_;
  const int64_t slot_scale = static_cast<int64_t>(bs) * nkv_;
  const int64_t layer_data = static_cast<int64_t>(num_slots_) * nkv_ * hd_;
  const int64_t layer_scale = static_cast<int64_t>(num_slots_) * nkv_;
  const int64_t src_slot = static_cast<int64_t>(src) * bs;
  const int64_t dst_slot = static_cast<int64_t>(dst) * bs;
  for (int l = 0; l < n_layers_; ++l) {
    std::memcpy(k_.data() + l * layer_data + dst_slot * nkv_ * hd_,
                k_.data() + l * layer_data + src_slot * nkv_ * hd_,
                static_cast<size_t>(slot_data));
    std::memcpy(v_.data() + l * layer_data + dst_slot * nkv_ * hd_,
                v_.data() + l * layer_data + src_slot * nkv_ * hd_,
                static_cast<size_t>(slot_data));
    std::memcpy(kscale_.data() + l * layer_scale + dst_slot * nkv_,
                kscale_.data() + l * layer_scale + src_slot * nkv_,
                static_cast<size_t>(slot_scale) * sizeof(float));
    std::memcpy(vscale_.data() + l * layer_scale + dst_slot * nkv_,
                vscale_.data() + l * layer_scale + src_slot * nkv_,
                static_cast<size_t>(slot_scale) * sizeof(float));
  }
}

void PagedKVCache::init_block(int block) {
  const int bs = block_size_;
  const int64_t slot_data = static_cast<int64_t>(bs) * nkv_ * hd_;
  const int64_t layer_data = static_cast<int64_t>(num_slots_) * nkv_ * hd_;
  const int64_t layer_scale = static_cast<int64_t>(num_slots_) * nkv_;
  const int64_t slot = static_cast<int64_t>(block) * bs;
  for (int l = 0; l < n_layers_; ++l) {
    std::memset(k_.data() + l * layer_data + slot * nkv_ * hd_, 0,
                static_cast<size_t>(slot_data));
    std::memset(v_.data() + l * layer_data + slot * nkv_ * hd_, 0,
                static_cast<size_t>(slot_data));
    std::fill(kscale_.begin() + l * layer_scale + slot * nkv_,
              kscale_.begin() + l * layer_scale + (slot + bs) * nkv_, 1.0f);
    std::fill(vscale_.begin() + l * layer_scale + slot * nkv_,
              vscale_.begin() + l * layer_scale + (slot + bs) * nkv_, 1.0f);
  }
}

// ---- per-sequence slot table ----

int32_t* PagedKVCache::slot_row(int row) {
  return const_cast<int32_t*>(const_cast<const PagedKVCache*>(this)->slot_row(row));
}

const int32_t* PagedKVCache::slot_row(int row) const {
  if (row < 0 || row >= rows_) return nullptr;
  return pos2slot_.data() + static_cast<size_t>(row) * max_seq_;
}

void PagedKVCache::reset_row_table(int row) {
  if (row < 0 || row >= rows_) return;
  std::fill(pos2slot_.begin() + static_cast<size_t>(row) * max_seq_,
            pos2slot_.begin() + static_cast<size_t>(row + 1) * max_seq_, -1);
}

void PagedKVCache::assign_table(const std::vector<int>& blocks, int start_pos,
                                int row) {
  for (size_t i = 0; i < blocks.size(); ++i) {
    assign(blocks[i], start_pos + static_cast<int>(i) * block_size_, row);
  }
}

void PagedKVCache::assign(int block, int start, int row) {
  if (row < 0 || row >= rows_) return;
  const int lo = start;
  const int hi = std::min(start + block_size_, max_seq_);
  if (hi <= lo) return;
  int32_t* row_table = pos2slot_.data() + static_cast<size_t>(row) * max_seq_;
  const int64_t base = static_cast<int64_t>(block) * block_size_;
  for (int pos = lo; pos < hi; ++pos) {
    row_table[pos] = static_cast<int32_t>(base + (pos - lo));
  }
}

int64_t PagedKVCache::slot_for(int row, int pos) const {
  if (row < 0 || row >= rows_ || pos < 0 || pos >= max_seq_) return -1;
  return pos2slot_[static_cast<size_t>(row) * max_seq_ + pos];
}

// ---- data access ----

int8_t* PagedKVCache::k_data(int layer) {
  return const_cast<int8_t*>(const_cast<const PagedKVCache*>(this)->k_data(layer));
}

const int8_t* PagedKVCache::k_data(int layer) const {
  return k_.data() + static_cast<size_t>(layer) * num_slots_ * nkv_ * hd_;
}

int8_t* PagedKVCache::v_data(int layer) {
  return const_cast<int8_t*>(const_cast<const PagedKVCache*>(this)->v_data(layer));
}

const int8_t* PagedKVCache::v_data(int layer) const {
  return v_.data() + static_cast<size_t>(layer) * num_slots_ * nkv_ * hd_;
}

float* PagedKVCache::k_scale(int layer) {
  return const_cast<float*>(const_cast<const PagedKVCache*>(this)->k_scale(layer));
}

const float* PagedKVCache::k_scale(int layer) const {
  return kscale_.data() + static_cast<size_t>(layer) * num_slots_ * nkv_;
}

float* PagedKVCache::v_scale(int layer) {
  return const_cast<float*>(const_cast<const PagedKVCache*>(this)->v_scale(layer));
}

const float* PagedKVCache::v_scale(int layer) const {
  return vscale_.data() + static_cast<size_t>(layer) * num_slots_ * nkv_;
}

int8_t* PagedKVCache::k_head_ptr(int layer, int64_t slot, int head) {
  return k_.data() + static_cast<size_t>(layer) * num_slots_ * nkv_ * hd_ +
         static_cast<size_t>(slot) * nkv_ * hd_ + static_cast<size_t>(head) * hd_;
}

int8_t* PagedKVCache::v_head_ptr(int layer, int64_t slot, int head) {
  return v_.data() + static_cast<size_t>(layer) * num_slots_ * nkv_ * hd_ +
         static_cast<size_t>(slot) * nkv_ * hd_ + static_cast<size_t>(head) * hd_;
}

float* PagedKVCache::k_scale_ptr(int layer, int64_t slot, int head) {
  return kscale_.data() + static_cast<size_t>(layer) * num_slots_ * nkv_ +
         static_cast<size_t>(slot) * nkv_ + head;
}

float* PagedKVCache::v_scale_ptr(int layer, int64_t slot, int head) {
  return vscale_.data() + static_cast<size_t>(layer) * num_slots_ * nkv_ +
         static_cast<size_t>(slot) * nkv_ + head;
}

void PagedKVCache::write_token(int layer, int64_t slot, const int8_t* kq,
                               const float* ks, const int8_t* vq, const float* vs) {
  for (int h = 0; h < nkv_; ++h) {
    std::memcpy(k_head_ptr(layer, slot, h), kq + h * hd_, static_cast<size_t>(hd_));
    std::memcpy(v_head_ptr(layer, slot, h), vq + h * hd_, static_cast<size_t>(hd_));
    *k_scale_ptr(layer, slot, h) = ks[h];
    *v_scale_ptr(layer, slot, h) = vs[h];
  }
}

void PagedKVCache::write_tokens(int layer, const int64_t* slots, int64_t n,
                                const int8_t* kq, const float* ks, const int8_t* vq,
                                const float* vs) {
  const int kvhd = nkv_ * hd_;
  for (int64_t t = 0; t < n; ++t) {
    write_token(layer, slots[t], kq + t * kvhd, ks + t * nkv_, vq + t * kvhd,
                vs + t * nkv_);
  }
}

size_t PagedKVCache::nbytes() const {
  return (k_.size() + v_.size()) * sizeof(int8_t) +
         (kscale_.size() + vscale_.size()) * sizeof(float);
}

}  // namespace coffin
