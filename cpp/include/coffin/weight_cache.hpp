// Coffin.cpp -- 设备权重驻留缓存的纯 host 侧簿记。
//
// Module: coffin/engine。CoreX / HIP 后端用它把同一份 LinearWeight 的设备缓冲
// 按 host 标识缓存起来，避免每个算子重复上传权重。本头文件不包含任何 GPU SDK
// 头，默认 CPU 构建也能编译，缓存行为可被单测直接覆盖。
//
// Constraints:
//   * key 由 host 权重数据指针 + 形状 + 量化标记构成。LinearWeight 在后端实例存活
//     期间不允许被 release() / 析构；否则缓存条目指向已释放内存。后端析构时缓存
//     一并清空，不会跨对象复用设备指针。
//   * 缓存只负责查找 / 插入 / 清空，不解释存储类型 T 的内存语义；T 必须可移动。

#pragma once

#include <cstdint>
#include <unordered_map>
#include <utility>

namespace coffin {

// 权重缓存键：host 数据指针在权重生命周期内稳定，形状与格式作为二次校验。
struct WeightCacheKey {
  const void* data = nullptr;
  int64_t n = 0;
  int64_t k = 0;
  bool quantized = false;

  bool operator==(const WeightCacheKey& other) const {
    return data == other.data && n == other.n && k == other.k &&
           quantized == other.quantized;
  }
};

// 键哈希：把指针位与形状、格式混合，避免相邻张量落到同一个桶。
struct WeightCacheKeyHash {
  size_t operator()(const WeightCacheKey& key) const {
    size_t h = reinterpret_cast<size_t>(key.data);
    h ^= static_cast<size_t>(key.n) * 0x9e3779b97f4a7c15ULL;
    h ^= static_cast<size_t>(key.k) * 0xbf58476d1ce4e5b9ULL;
    h ^= static_cast<size_t>(key.quantized);
    return h;
  }
};

// 设备缓冲句柄缓存。T 为后端持有的设备缓冲类型（CoreX: CxDeviceBuffer；
// HIP: HipBuf），要求可移动、可析构释放设备内存。
template <class T>
class WeightDeviceCache {
 public:
  // 查到返回指向已存句柄的指针；未命中返回 nullptr。
  const T* find(const WeightCacheKey& key) const {
    auto it = map_.find(key);
    return it == map_.end() ? nullptr : &it->second;
  }

  // 未命中时把 value 移入缓存并返回引用；命中时忽略 value。
  T& get_or_insert(const WeightCacheKey& key, T value) {
    auto it = map_.find(key);
    if (it != map_.end()) return it->second;
    return map_.emplace(key, std::move(value)).first->second;
  }

  // 清空全部条目；设备内存由 T 的析构释放。
  void clear() { map_.clear(); }

  size_t size() const { return map_.size(); }

 private:
  std::unordered_map<WeightCacheKey, T, WeightCacheKeyHash> map_;
};

}  // namespace coffin
