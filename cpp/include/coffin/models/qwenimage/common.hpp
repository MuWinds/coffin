// Shared public types for the Qwen-Image-2.1 C++17 port.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace coffin {
namespace qwenimage {

// Dense row-major fp32 tensor used across the public qwenimage API.
struct TensorF {
  std::vector<int64_t> shape;
  std::vector<float> data;

  TensorF() = default;
  explicit TensorF(std::vector<int64_t> s) : shape(std::move(s)) {
    data.resize(numel());
  }
  TensorF(std::vector<int64_t> s, std::vector<float> d)
      : shape(std::move(s)), data(std::move(d)) {}

  int64_t numel() const {
    int64_t n = 1;
    for (int64_t d : shape) n *= d;
    return n;
  }
  int64_t size(int d) const { return shape[d]; }
  bool empty() const { return data.empty(); }
  float* f32() { return data.data(); }
  const float* f32() const { return data.data(); }
};

// RGBA/RGB decoded image.
struct ImageData {
  int width = 0;
  int height = 0;
  int channels = 3;            // 3 (RGB) or 4 (RGBA)
  std::vector<uint8_t> pixels; // HWC, length = w*h*channels
};

}  // namespace qwenimage
}  // namespace coffin
