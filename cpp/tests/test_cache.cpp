#include "test_util.hpp"

#include "coffin/kv_cache.hpp"

#include <cstring>
#include <vector>

using namespace coffin;

namespace {

PagedKVCache make_pool(int num_blocks, int block_size, int rows = 1) {
  return PagedKVCache(1, 2, 4, num_blocks, block_size, 32, rows);
}

}  // namespace

TEST(kv_alloc_refcount_free) {
  PagedKVCache pool = make_pool(4, 8);
  CHECK_EQ(pool.num_free(), 4);

  int b0 = pool.alloc();
  int b1 = pool.alloc();
  CHECK_EQ(pool.refcount(b0), 1);
  CHECK_EQ(pool.refcount(b1), 1);
  CHECK_EQ(pool.num_free(), 2);

  pool.incref(b0);
  CHECK_EQ(pool.refcount(b0), 2);
  pool.decref(b0);
  CHECK_EQ(pool.refcount(b0), 1);

  pool.decref(b0);
  pool.decref(b1);
  CHECK_EQ(pool.num_free(), 4);

  // Drain the pool, then the next allocation must raise OutOfBlocks.
  std::vector<int> held;
  for (int i = 0; i < 4; ++i) held.push_back(pool.alloc());
  CHECK_EQ(pool.num_free(), 0);
  CHECK_THROWS_AS(pool.alloc(), OutOfBlocks);

  pool.free_blocks(held);
  CHECK_EQ(pool.num_free(), 4);
}

TEST(kv_assign_table_and_slot_for) {
  PagedKVCache pool = make_pool(4, 8);
  int b0 = pool.alloc();
  int b1 = pool.alloc();
  pool.assign_table({b0, b1}, 0, 0);

  CHECK_EQ(pool.slot_for(0, 0), static_cast<int64_t>(b0 * 8));
  CHECK_EQ(pool.slot_for(0, 7), static_cast<int64_t>(b0 * 8 + 7));
  CHECK_EQ(pool.slot_for(0, 8), static_cast<int64_t>(b1 * 8));
  CHECK_EQ(pool.slot_for(0, 15), static_cast<int64_t>(b1 * 8 + 7));
  // Position 16 was never assigned.
  CHECK_EQ(pool.slot_for(0, 16), -1);

  pool.free_blocks({b0, b1});
}

TEST(kv_write_token_roundtrip) {
  PagedKVCache pool = make_pool(4, 8);
  int b0 = pool.alloc();
  pool.assign_table({b0}, 0, 0);
  const int64_t slot = 3;

  const int8_t kq[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const float ks[] = {0.5f, 0.25f};
  const int8_t vq[] = {10, 20, 30, 40, 50, 60, 70, 80};
  const float vs[] = {0.75f, 0.125f};
  pool.write_token(0, slot, kq, ks, vq, vs);

  const int8_t* k0 = pool.k_head_ptr(0, slot, 0);
  const int8_t* k1 = pool.k_head_ptr(0, slot, 1);
  CHECK_EQ(k0[0], 1);
  CHECK_EQ(k0[3], 4);
  CHECK_EQ(k1[0], 5);
  CHECK_EQ(k1[3], 8);
  CHECK_NEAR(*pool.k_scale_ptr(0, slot, 0), 0.5f, 1e-7);
  CHECK_NEAR(*pool.k_scale_ptr(0, slot, 1), 0.25f, 1e-7);

  const int8_t* v0 = pool.v_head_ptr(0, slot, 0);
  CHECK_EQ(v0[0], 10);
  CHECK_EQ(v0[3], 40);
  CHECK_NEAR(*pool.v_scale_ptr(0, slot, 0), 0.75f, 1e-7);
  CHECK_NEAR(*pool.v_scale_ptr(0, slot, 1), 0.125f, 1e-7);

  pool.free_blocks({b0});
}

TEST(kv_write_tokens_batch) {
  PagedKVCache pool = make_pool(4, 8);
  int b0 = pool.alloc();
  pool.assign_table({b0}, 0, 0);

  const int64_t slots[] = {3, 4};
  // [n=2, nkv=2, hd=4]
  const int8_t kq[] = {1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4};
  const float ks[] = {0.5f, 0.5f, 0.6f, 0.6f};
  const int8_t vq[] = {9, 9, 9, 9, 8, 8, 8, 8, 7, 7, 7, 7, 6, 6, 6, 6};
  const float vs[] = {0.4f, 0.4f, 0.3f, 0.3f};
  pool.write_tokens(0, slots, 2, kq, ks, vq, vs);

  CHECK_EQ(pool.k_head_ptr(0, 3, 0)[0], 1);
  CHECK_EQ(pool.k_head_ptr(0, 3, 1)[0], 2);
  CHECK_EQ(pool.k_head_ptr(0, 4, 0)[0], 3);
  CHECK_EQ(pool.k_head_ptr(0, 4, 1)[0], 4);
  CHECK_NEAR(*pool.k_scale_ptr(0, 4, 1), 0.6f, 1e-7);
  CHECK_EQ(pool.v_head_ptr(0, 3, 0)[0], 9);
  CHECK_EQ(pool.v_head_ptr(0, 4, 1)[0], 6);

  pool.free_blocks({b0});
}

TEST(kv_copy_block) {
  PagedKVCache pool = make_pool(4, 8);
  int src = pool.alloc();
  int dst = pool.alloc();

  const int8_t kq[] = {1, 2, 3, 4, 5, 6, 7, 8};
  const float ks[] = {0.5f, 0.25f};
  const int8_t vq[] = {10, 20, 30, 40, 50, 60, 70, 80};
  const float vs[] = {0.75f, 0.125f};
  pool.write_token(0, 0, kq, ks, vq, vs);
  pool.write_token(0, 1, kq, ks, vq, vs);

  pool.copy_block(src, dst);

  for (int s = 0; s < 2; ++s) {
    for (int h = 0; h < 2; ++h) {
      const int8_t* ks_dst = pool.k_head_ptr(0, dst * 8 + s, h);
      const int8_t* ks_src = pool.k_head_ptr(0, src * 8 + s, h);
      CHECK_EQ(std::memcmp(ks_dst, ks_src, 4), 0);
    }
  }
  CHECK_NEAR(*pool.k_scale_ptr(0, dst * 8, 0), 0.5f, 1e-7);

  // Mutating the source after the copy must not leak into the destination.
  const int8_t kq2[] = {9, 9, 9, 9, 9, 9, 9, 9};
  const float ks2[] = {0.1f, 0.1f};
  const int8_t vq2[] = {7, 7, 7, 7, 7, 7, 7, 7};
  const float vs2[] = {0.1f, 0.1f};
  pool.write_token(0, 0, kq2, ks2, vq2, vs2);
  CHECK_EQ(pool.k_head_ptr(0, dst * 8, 0)[0], 1);

  pool.free_blocks({src, dst});
}

TEST(kv_reset_row_table) {
  PagedKVCache pool = make_pool(4, 8);
  int b0 = pool.alloc();
  pool.assign_table({b0}, 0, 0);
  CHECK_EQ(pool.slot_for(0, 0), static_cast<int64_t>(b0 * 8));

  pool.reset_row_table(0);
  for (int p = 0; p < 32; ++p) CHECK_EQ(pool.slot_for(0, p), -1);

  pool.free_blocks({b0});
}

TEST(kv_multi_row_independent) {
  PagedKVCache pool = make_pool(4, 8, 2);
  CHECK_EQ(pool.rows(), 2);
  int b0 = pool.alloc();

  pool.assign_table({b0}, 0, 0);
  // Row 1 starts untouched.
  CHECK_EQ(pool.slot_for(1, 0), -1);
  CHECK_EQ(pool.slot_for(0, 0), static_cast<int64_t>(b0 * 8));

  pool.assign_table({b0}, 0, 1);
  CHECK_EQ(pool.slot_for(1, 0), static_cast<int64_t>(b0 * 8));
  // Row 0 was not clobbered by the row 1 assignment.
  CHECK_EQ(pool.slot_for(0, 0), static_cast<int64_t>(b0 * 8));

  pool.reset_row_table(1);
  CHECK_EQ(pool.slot_for(1, 0), -1);
  CHECK_EQ(pool.slot_for(0, 0), static_cast<int64_t>(b0 * 8));

  pool.free_blocks({b0});
}
