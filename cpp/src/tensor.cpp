#include "coffin/tensor.hpp"

#include <cstring>

namespace coffin {

Tensor::Tensor() = default;

Tensor::Tensor(std::vector<int64_t> shape, DType dtype)
    : storage_(std::make_shared<std::vector<uint8_t>>()), shape_(std::move(shape)), dtype_(dtype) {
  int64_t n = 1;
  for (int64_t d : shape_) {
    if (d < 0) throw std::invalid_argument("Tensor: negative dimension");
    n *= d;
  }
  storage_->assign(static_cast<size_t>(n) * dtype_size(dtype_), 0);
}

Tensor Tensor::zeros(std::vector<int64_t> shape, DType dtype) {
  return Tensor(std::move(shape), dtype);
}

Tensor Tensor::empty(std::vector<int64_t> shape, DType dtype) { return Tensor(std::move(shape), dtype); }

Tensor Tensor::from_f32(const std::vector<float>& data, std::vector<int64_t> shape) {
  Tensor t(std::move(shape), DType::F32);
  if (static_cast<int64_t>(data.size()) != t.numel())
    throw std::invalid_argument("Tensor::from_f32: size does not match shape");
  if (!data.empty()) std::memcpy(t.data(), data.data(), data.size() * sizeof(float));
  return t;
}

Tensor Tensor::from_bytes(std::vector<int64_t> shape, DType dtype, std::vector<uint8_t> bytes) {
  int64_t n = 1;
  for (int64_t d : shape) {
    if (d < 0) throw std::invalid_argument("Tensor: negative dimension");
    n *= d;
  }
  size_t expect = static_cast<size_t>(n) * dtype_size(dtype);
  if (bytes.size() != expect)
    throw std::invalid_argument("Tensor::from_bytes: byte size mismatch");
  Tensor t;
  t.storage_ = std::make_shared<std::vector<uint8_t>>(std::move(bytes));
  t.shape_ = std::move(shape);
  t.dtype_ = dtype;
  t.offset_ = 0;
  return t;
}

int64_t Tensor::size(int d) const {
  if (d < 0) d += dim();
  if (d < 0 || d >= dim()) throw std::out_of_range("Tensor::size dimension out of range");
  return shape_[d];
}

int64_t Tensor::numel() const {
  if (!storage_) return 0;
  int64_t n = 1;
  for (int64_t d : shape_) n *= d;
  return n;
}

int64_t Tensor::row_stride() const {
  if (shape_.empty()) return 0;
  int64_t s = 1;
  for (size_t i = 1; i < shape_.size(); ++i) s *= shape_[i];
  return s;
}

uint8_t* Tensor::data() {
  if (!storage_) throw std::runtime_error("Tensor: undefined tensor");
  return storage_->data() + offset_;
}

const uint8_t* Tensor::data() const {
  if (!storage_) throw std::runtime_error("Tensor: undefined tensor");
  return storage_->data() + offset_;
}

float* Tensor::f32() {
  if (dtype_ != DType::F32) throw std::runtime_error("Tensor: not F32");
  return reinterpret_cast<float*>(data());
}
const float* Tensor::f32() const {
  if (dtype_ != DType::F32) throw std::runtime_error("Tensor: not F32");
  return reinterpret_cast<const float*>(data());
}
int8_t* Tensor::i8() {
  if (dtype_ != DType::I8) throw std::runtime_error("Tensor: not I8");
  return reinterpret_cast<int8_t*>(data());
}
const int8_t* Tensor::i8() const {
  if (dtype_ != DType::I8) throw std::runtime_error("Tensor: not I8");
  return reinterpret_cast<const int8_t*>(data());
}
int32_t* Tensor::i32() {
  if (dtype_ != DType::I32) throw std::runtime_error("Tensor: not I32");
  return reinterpret_cast<int32_t*>(data());
}
const int32_t* Tensor::i32() const {
  if (dtype_ != DType::I32) throw std::runtime_error("Tensor: not I32");
  return reinterpret_cast<const int32_t*>(data());
}
int64_t* Tensor::i64() {
  if (dtype_ != DType::I64) throw std::runtime_error("Tensor: not I64");
  return reinterpret_cast<int64_t*>(data());
}
const int64_t* Tensor::i64() const {
  if (dtype_ != DType::I64) throw std::runtime_error("Tensor: not I64");
  return reinterpret_cast<const int64_t*>(data());
}
uint8_t* Tensor::u8() {
  if (dtype_ != DType::U8) throw std::runtime_error("Tensor: not U8");
  return data();
}
const uint8_t* Tensor::u8() const {
  if (dtype_ != DType::U8) throw std::runtime_error("Tensor: not U8");
  return data();
}

void Tensor::zero() {
  if (!storage_) return;
  std::memset(data(), 0, nbytes());
}

void Tensor::fill_f32(float v) {
  float* p = f32();
  int64_t n = numel();
  for (int64_t i = 0; i < n; ++i) p[i] = v;
}

Tensor Tensor::view(std::vector<int64_t> new_shape) const {
  int64_t n = 1;
  for (int64_t d : new_shape) {
    if (d < 0) throw std::invalid_argument("Tensor::view: negative dimension");
    n *= d;
  }
  if (n != numel()) throw std::invalid_argument("Tensor::view: numel mismatch");
  Tensor t = *this;
  t.shape_ = std::move(new_shape);
  return t;
}

Tensor Tensor::row(int64_t i) const {
  if (dim() < 1) throw std::invalid_argument("Tensor::row: scalar tensor");
  int64_t rows = shape_[0];
  if (i < 0 || i >= rows) throw std::out_of_range("Tensor::row: index out of range");
  Tensor t = *this;
  t.offset_ = offset_ + static_cast<size_t>(i) * static_cast<size_t>(row_stride()) * dtype_size(dtype_);
  t.shape_.erase(t.shape_.begin());
  return t;
}

Tensor Tensor::slice0(int64_t start, int64_t end) const {
  if (dim() < 1) throw std::invalid_argument("Tensor::slice0: scalar tensor");
  int64_t rows = shape_[0];
  if (start < 0) start = 0;
  if (end > rows) end = rows;
  if (start > end) throw std::invalid_argument("Tensor::slice0: invalid range");
  Tensor t = *this;
  t.offset_ = offset_ + static_cast<size_t>(start) * static_cast<size_t>(row_stride()) * dtype_size(dtype_);
  t.shape_[0] = end - start;
  return t;
}

float Tensor::get_f32(int64_t i) const { return coffin::to_f32(data(), dtype_, i); }
void Tensor::set_from_f32(int64_t i, float v) { coffin::from_f32(v, data(), dtype_, i); }

void Tensor::copy_from(const Tensor& other) {
  if (numel() != other.numel()) throw std::invalid_argument("Tensor::copy_from: numel mismatch");
  if (dtype_ == other.dtype_) {
    if (nbytes() > 0) std::memcpy(data(), other.data(), nbytes());
    return;
  }
  int64_t n = numel();
  for (int64_t i = 0; i < n; ++i) coffin::from_f32(other.get_f32(i), data(), dtype_, i);
}

std::vector<float> Tensor::to_f32_vec() const {
  int64_t n = numel();
  std::vector<float> out(static_cast<size_t>(n));
  if (dtype_ == DType::F32) {
    if (n > 0) std::memcpy(out.data(), data(), static_cast<size_t>(n) * sizeof(float));
  } else {
    for (int64_t i = 0; i < n; ++i) out[i] = get_f32(i);
  }
  return out;
}

}  // namespace coffin