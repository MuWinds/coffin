// @file test_backend_cache.cpp
// @brief 设备权重驻留缓存的 host 侧簿记测试：键相等 / 哈希 / 命中未命中 / 清空。
//
// Module: coffin/cpp/tests。缓存句柄用 int 占位（不依赖任何 GPU SDK），验证纯
// 标准库部分的正确性；CoreX/HIP 后端把 CxDeviceBuffer / HipBuf 存入同一模板。

#include "coffin/weight_cache.hpp"

#include "test_util.hpp"

#include <vector>

namespace coffin {
namespace {

TEST(weight_cache_key_equality) {
  const float a = 1.0f;
  const float b = 2.0f;
  const WeightCacheKey ka{&a, 3, 4, false};
  const WeightCacheKey same{&a, 3, 4, false};
  CHECK(ka == same);

  const WeightCacheKey diff_ptr{&b, 3, 4, false};
  const WeightCacheKey diff_n{&a, 5, 4, false};
  const WeightCacheKey diff_k{&a, 3, 6, false};
  const WeightCacheKey diff_q{&a, 3, 4, true};
  CHECK(!(ka == diff_ptr));
  CHECK(!(ka == diff_n));
  CHECK(!(ka == diff_k));
  CHECK(!(ka == diff_q));
}

TEST(weight_cache_insert_lookup) {
  const float p1 = 3.0f;
  const float p2 = 4.0f;
  WeightDeviceCache<int> cache;
  CHECK_EQ(cache.size(), static_cast<size_t>(0));

  const WeightCacheKey k1{&p1, 2, 4, true};
  CHECK(cache.find(k1) == nullptr);
  cache.get_or_insert(k1, 7);
  const int* hit1 = cache.find(k1);
  CHECK(hit1 != nullptr);
  CHECK_EQ(*hit1, 7);

  const WeightCacheKey k2{&p2, 2, 4, true};
  CHECK(cache.find(k2) == nullptr);
  cache.get_or_insert(k2, 8);
  const int* hit2 = cache.find(k2);
  CHECK(hit2 != nullptr);
  CHECK_EQ(*hit2, 8);

  // 重复插入同键不覆盖已有句柄。
  cache.get_or_insert(k1, 99);
  const int* hit1b = cache.find(k1);
  CHECK(hit1b != nullptr);
  CHECK_EQ(*hit1b, 7);
  CHECK_EQ(cache.size(), static_cast<size_t>(2));

  cache.clear();
  CHECK_EQ(cache.size(), static_cast<size_t>(0));
  CHECK(cache.find(k1) == nullptr);
}

}  // namespace
}  // namespace coffin
