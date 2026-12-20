// Coffin.cpp -- safetensors reader / writer (pure C++, no dependencies).
#pragma once

#include "coffin/dtype.hpp"
#include "coffin/tensor.hpp"

#include <map>
#include <string>
#include <vector>

namespace coffin {

struct SafeTensorEntry {
  std::string name;
  DType dtype = DType::F32;
  std::vector<int64_t> shape;
  size_t begin = 0;  // byte offsets into the data section
  size_t end = 0;
};

class SafeTensorsFile {
 public:
  static SafeTensorsFile open(const std::string& path);
  std::vector<std::string> keys() const;
  bool has(const std::string& name) const;
  DType dtype(const std::string& name) const;
  std::vector<int64_t> shape(const std::string& name) const;
  // Decoded tensor: returns F32 for BF16/F16/F32 data, raw dtype for integer tensors.
  Tensor get(const std::string& name) const;
  std::vector<uint8_t> get_raw(const std::string& name) const;

 private:
  std::string path_;
  size_t data_offset_ = 0;
  std::map<std::string, SafeTensorEntry> entries_;
};

class SafeTensorsWriter {
 public:
  void add(const std::string& name, const Tensor& t);
  // Raw bytes for an entry (used for pre-quantised int8 weights and fp32 scales).
  void add_raw(const std::string& name, DType dtype, std::vector<int64_t> shape,
               std::vector<uint8_t> bytes);
  void add_string(const std::string& name, const std::string& value) = delete;
  void write(const std::string& path) const;
  bool empty() const { return entries_.empty(); }
  size_t num_tensors() const { return entries_.size(); }

 private:
  struct Pending {
    std::string name;
    DType dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
  };
  std::vector<Pending> entries_;
};

// Sorted *.safetensors paths directly under `dir`.
std::vector<std::string> list_safetensors(const std::string& dir);

// dtype names used by safetensors ("F32", "BF16", "F16", "I8", "I32", "I64", "U8", ...)
DType safetensors_dtype_from_string(const std::string& s);
std::string safetensors_dtype_string(DType dt);

}  // namespace coffin