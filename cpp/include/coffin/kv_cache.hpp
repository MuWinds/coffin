// Coffin.cpp -- paged int8 KV pool (ports cache/paged_cache.py).
#pragma once

#include <cstdint>
#include <stdexcept>
#include <vector>

namespace coffin {

class OutOfBlocks : public std::runtime_error {
 public:
  OutOfBlocks() : std::runtime_error("KV pool exhausted: no free blocks") {}
};

// Physical pool shared by every sequence.
//   k/v:      [n_layers, num_slots, nkv, hd] int8, slot-major (head_major=false)
//   kscale/v: [n_layers, num_slots, nkv] fp32
//   pos2slot: [rows, max_seq] int32 (slot id per position row, -1 = unassigned)
// Blocks are allocated with alloc() (refcount 1) and released with decref(); when a
// block's refcount hits 0 it returns to the free list. Slots of block b are
// [b*block_size, (b+1)*block_size).
class PagedKVCache {
 public:
  PagedKVCache(int n_layers, int nkv, int hd, int num_blocks, int block_size,
               int max_seq, int rows = 1);

  int n_layers() const { return n_layers_; }
  int nkv() const { return nkv_; }
  int hd() const { return hd_; }
  int num_blocks() const { return num_blocks_; }
  int block_size() const { return block_size_; }
  int max_seq() const { return max_seq_; }
  int num_slots() const { return num_slots_; }
  int rows() const { return rows_; }
  bool head_major() const { return false; }
  int num_free() const { return static_cast<int>(free_.size()); }
  int num_used() const { return num_blocks_ - num_free(); }

  // ---- block bookkeeping ----
  int alloc();                             // throws OutOfBlocks
  void incref(int block);
  void decref(int block);                  // frees at refcount 0
  int refcount(int block) const;
  void free_blocks(const std::vector<int>& blocks);
  void copy_block(int src, int dst);       // deep copy KV + scales for one block
  void init_block(int block);              // zero data + scales = 1.0 (optional helper)

  // ---- per-sequence slot table ----
  int32_t* slot_row(int row);               // [max_seq]
  const int32_t* slot_row(int row) const;
  void reset_row_table(int row);            // fill with -1
  void assign_table(const std::vector<int>& blocks, int start_pos, int row = 0);
  // Maps positions [start_pos, start_pos + block_size) to block `block`'s slots.
  void assign(int block, int start_pos, int row = 0);
  int64_t slot_for(int row, int pos) const;  // -1 if unassigned

  // ---- data access ----
  int8_t* k_data(int layer);
  const int8_t* k_data(int layer) const;
  int8_t* v_data(int layer);
  const int8_t* v_data(int layer) const;
  float* k_scale(int layer);
  const float* k_scale(int layer) const;
  float* v_scale(int layer);
  const float* v_scale(int layer) const;

  // Raw pointer for one layer / slot / head (contiguous hd int8 values).
  int8_t* k_head_ptr(int layer, int64_t slot, int head);
  int8_t* v_head_ptr(int layer, int64_t slot, int head);
  float* k_scale_ptr(int layer, int64_t slot, int head);
  float* v_scale_ptr(int layer, int64_t slot, int head);

  // Write one token's KV for one full-attention layer (all heads):
  // kq/vq: [nkv, hd] int8, ks/vs: [nkv] fp32.
  void write_token(int layer, int64_t slot, const int8_t* kq, const float* ks,
                   const int8_t* vq, const float* vs);

  // Batch write `n` tokens (layout [n, nkv, hd] int8 and [n, nkv] fp32).
  void write_tokens(int layer, const int64_t* slots, int64_t n, const int8_t* kq,
                    const float* ks, const int8_t* vq, const float* vs);

  // Snapshot/serialize helper (tests).
  size_t nbytes() const;

 private:
  int n_layers_ = 0, nkv_ = 0, hd_ = 0;
  int num_blocks_ = 0, block_size_ = 0, max_seq_ = 0, rows_ = 0, num_slots_ = 0;
  std::vector<int8_t> k_, v_;
  std::vector<float> kscale_, vscale_;
  std::vector<int32_t> pos2slot_;
  std::vector<int> refcount_;
  std::vector<int> free_;
};

}  // namespace coffin