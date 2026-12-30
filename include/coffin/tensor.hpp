// Coffin.cpp -- dense row-major tensor with shared-storage views.
#pragma once

#include "coffin/dtype.hpp"

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <vector>

namespace coffin {

class Tensor {
 public:
  Tensor();  // undefined / empty
  Tensor(std::vector<int64_t> shape, DType dtype = DType::F32);  // zero-filled

  static Tensor zeros(std::vector<int64_t> shape, DType dtype = DType::F32);
  static Tensor empty(std::vector<int64_t> shape, DType dtype = DType::F32);  // uninitialised
  static Tensor from_f32(const std::vector<float>& data, std::vector<int64_t> shape);
  static Tensor from_bytes(std::vector<int64_t> shape, DType dtype, std::vector<uint8_t> bytes);

  bool defined() const { return static_cast<bool>(storage_); }
  bool is_empty() const { return numel() == 0; }
  DType dtype() const { return dtype_; }
  const std::vector<int64_t>& shape() const { return shape_; }
  int64_t dim() const { return static_cast<int64_t>(shape_.size()); }
  int64_t size(int d) const;
  int64_t numel() const;
  size_t nbytes() const { return static_cast<size_t>(numel()) * dtype_size(dtype_); }
  int64_t row_stride() const;  // elements per unit along dim 0 (0 if dim==0)

  uint8_t* data();
  const uint8_t* data() const;
  float* f32();  // throws if dtype != F32
  const float* f32() const;
  int8_t* i8();
  const int8_t* i8() const;
  int32_t* i32();
  const int32_t* i32() const;
  int64_t* i64();
  const int64_t* i64() const;
  uint8_t* u8();
  const uint8_t* u8() const;

  void zero();
  void fill_f32(float v);  // requires F32

  // Views (share storage; writes through a view are visible through the parent).
  Tensor view(std::vector<int64_t> new_shape) const;  // same numel
  Tensor row(int64_t i) const;                         // drop dim 0, row i
  Tensor slice0(int64_t start, int64_t end) const;     // rows [start, end) along dim 0

  // Element read/write with numeric conversion.
  float get_f32(int64_t i) const;
  void set_from_f32(int64_t i, float v);

  // Copy data from `other` (same numel; converts dtype if needed).
  void copy_from(const Tensor& other);
  std::vector<float> to_f32_vec() const;

 private:
  std::shared_ptr<std::vector<uint8_t>> storage_;
  size_t offset_ = 0;  // byte offset into storage_
  std::vector<int64_t> shape_;
  DType dtype_ = DType::F32;
};

}  // namespace coffin