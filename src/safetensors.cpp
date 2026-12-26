// Coffin.cpp -- safetensors reader / writer (pure C++17, no dependencies).
//
// On-disk layout: 8-byte little-endian uint64 header length N, N-byte JSON
// header, then the data section. Each header entry maps a tensor name to
// {dtype, shape, data_offsets: [begin, end]} with offsets relative to the data
// section. "__metadata__" is ignored.

#include "coffin/safetensors.hpp"

#include "coffin/json.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <set>
#include <stdexcept>
#include <system_error>

namespace coffin {

namespace {

uint64_t read_le_u64(const uint8_t* p) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(p[i]) << (8 * i);
  return v;
}

void write_le_u64(uint64_t v, uint8_t* p) {
  for (int i = 0; i < 8; ++i) p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xffu);
}

}  // namespace

DType safetensors_dtype_from_string(const std::string& s) {
  if (s == "F32") return DType::F32;
  if (s == "BF16") return DType::BF16;
  if (s == "F16") return DType::F16;
  if (s == "I8") return DType::I8;
  if (s == "I32") return DType::I32;
  if (s == "I64") return DType::I64;
  if (s == "U8") return DType::U8;
  throw std::invalid_argument("safetensors: unsupported dtype: " + s);
}

std::string safetensors_dtype_string(DType dt) {
  switch (dt) {
    case DType::F32: return "F32";
    case DType::BF16: return "BF16";
    case DType::F16: return "F16";
    case DType::I8: return "I8";
    case DType::I32: return "I32";
    case DType::I64: return "I64";
    case DType::U8: return "U8";
  }
  throw std::invalid_argument("safetensors: unknown dtype");
}

SafeTensorsFile SafeTensorsFile::open(const std::string& path) {
  SafeTensorsFile f;
  f.path_ = path;

  std::ifstream in(path, std::ios::binary);
  if (!in) throw std::runtime_error("safetensors: cannot open " + path);

  uint8_t hdr[8];
  in.read(reinterpret_cast<char*>(hdr), 8);
  if (!in) throw std::runtime_error("safetensors: truncated header in " + path);
  uint64_t header_len = read_le_u64(hdr);

  std::string json;
  json.resize(static_cast<size_t>(header_len));
  if (header_len > 0) in.read(&json[0], static_cast<std::streamsize>(header_len));
  if (!in) throw std::runtime_error("safetensors: truncated JSON header in " + path);
  f.data_offset_ = 8 + static_cast<size_t>(header_len);

  Json j = Json::parse(json);
  if (!j.is_object())
    throw std::runtime_error("safetensors: header is not an object in " + path);

  for (const auto& kv : j.members()) {
    if (kv.first == "__metadata__") continue;
    const Json& e = kv.second;
    if (!e.is_object() || !e.has("data_offsets")) continue;

    DType dt = safetensors_dtype_from_string(e["dtype"].as_string());
    std::vector<int64_t> shape;
    for (const Json& s : e["shape"].items()) shape.push_back(s.as_int64());
    const Json& offs = e["data_offsets"];
    size_t begin = static_cast<size_t>(offs[0].as_int64());
    size_t end = static_cast<size_t>(offs[1].as_int64());
    f.entries_[kv.first] = SafeTensorEntry{kv.first, dt, std::move(shape), begin, end};
  }
  return f;
}

std::vector<std::string> SafeTensorsFile::keys() const {
  std::vector<std::string> out;
  out.reserve(entries_.size());
  for (const auto& kv : entries_) out.push_back(kv.first);
  return out;
}

bool SafeTensorsFile::has(const std::string& name) const {
  return entries_.count(name) > 0;
}

DType SafeTensorsFile::dtype(const std::string& name) const {
  auto it = entries_.find(name);
  if (it == entries_.end())
    throw std::out_of_range("safetensors: no tensor named " + name + " in " + path_);
  return it->second.dtype;
}

std::vector<int64_t> SafeTensorsFile::shape(const std::string& name) const {
  auto it = entries_.find(name);
  if (it == entries_.end())
    throw std::out_of_range("safetensors: no tensor named " + name + " in " + path_);
  return it->second.shape;
}

std::vector<uint8_t> SafeTensorsFile::get_raw(const std::string& name) const {
  auto it = entries_.find(name);
  if (it == entries_.end())
    throw std::out_of_range("safetensors: no tensor named " + name + " in " + path_);
  const SafeTensorEntry& e = it->second;

  std::ifstream in(path_, std::ios::binary);
  if (!in) throw std::runtime_error("safetensors: cannot reopen " + path_);
  in.seekg(static_cast<std::streamoff>(data_offset_ + e.begin));
  std::vector<uint8_t> out(e.end - e.begin);
  if (!out.empty()) in.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
  if (!in) throw std::runtime_error("safetensors: truncated payload for " + name);
  return out;
}

Tensor SafeTensorsFile::get(const std::string& name) const {
  auto it = entries_.find(name);
  if (it == entries_.end())
    throw std::out_of_range("safetensors: no tensor named " + name + " in " + path_);
  const SafeTensorEntry& e = it->second;
  std::vector<uint8_t> raw = get_raw(name);

  switch (e.dtype) {
    case DType::F32:
      return Tensor::from_bytes(e.shape, DType::F32, std::move(raw));
    case DType::I8:
      return Tensor::from_bytes(e.shape, DType::I8, std::move(raw));
    case DType::I32:
      return Tensor::from_bytes(e.shape, DType::I32, std::move(raw));
    case DType::I64:
      return Tensor::from_bytes(e.shape, DType::I64, std::move(raw));
    case DType::U8:
      return Tensor::from_bytes(e.shape, DType::U8, std::move(raw));
    case DType::BF16:
    case DType::F16: {
      Tensor out(e.shape, DType::F32);
      int64_t n = out.numel();
      for (int64_t i = 0; i < n; ++i)
        out.set_from_f32(i, to_f32(raw.data(), e.dtype, i));
      return out;
    }
  }
  throw std::runtime_error("safetensors: unsupported dtype for " + name);
}

void SafeTensorsWriter::add(const std::string& name, const Tensor& t) {
  if (t.dtype() != DType::F32 && t.dtype() != DType::BF16 && t.dtype() != DType::F16 &&
      t.dtype() != DType::I8 && t.dtype() != DType::I32 && t.dtype() != DType::I64 &&
      t.dtype() != DType::U8)
    throw std::invalid_argument("safetensors: unsupported dtype for " + name);
  Pending p;
  p.name = name;
  p.dtype = t.dtype();
  p.shape = t.shape();
  p.bytes.resize(t.nbytes());
  if (!p.bytes.empty()) std::memcpy(p.bytes.data(), t.data(), p.bytes.size());
  entries_.push_back(std::move(p));
}

void SafeTensorsWriter::add_raw(const std::string& name, DType dtype,
                                std::vector<int64_t> shape, std::vector<uint8_t> bytes) {
  Pending p;
  p.name = name;
  p.dtype = dtype;
  p.shape = std::move(shape);
  p.bytes = std::move(bytes);
  entries_.push_back(std::move(p));
}

void SafeTensorsWriter::write(const std::string& path) const {
  Json header = Json::object();

  size_t cursor = 0;
  struct Out { Pending p; size_t begin; size_t end; };
  std::vector<Out> packed;
  packed.reserve(entries_.size());

  for (const Pending& p : entries_) {
    size_t begin = cursor;
    cursor += p.bytes.size();
    size_t end = cursor;

    Json entry = Json::object();
    entry["dtype"] = safetensors_dtype_string(p.dtype);
    Json shape = Json::array();
    for (int64_t d : p.shape) shape.push_back(d);
    entry["shape"] = std::move(shape);
    Json offs = Json::array();
    offs.push_back(static_cast<int64_t>(begin));
    offs.push_back(static_cast<int64_t>(end));
    entry["data_offsets"] = std::move(offs);
    header[p.name] = std::move(entry);
    packed.push_back(Out{p, begin, end});
  }

  std::string json = header.dump(-1);
  // Pad the header with spaces so the data section starts on an 8-byte boundary.
  while (json.size() % 8 != 0) json.push_back(' ');

  std::ofstream out(path, std::ios::binary);
  if (!out) throw std::runtime_error("safetensors: cannot write " + path);

  uint8_t hdr[8];
  write_le_u64(static_cast<uint64_t>(json.size()), hdr);
  out.write(reinterpret_cast<const char*>(hdr), 8);
  out.write(json.data(), static_cast<std::streamsize>(json.size()));

  for (const Out& o : packed) {
    if (!o.p.bytes.empty())
      out.write(reinterpret_cast<const char*>(o.p.bytes.data()),
               static_cast<std::streamsize>(o.p.bytes.size()));
  }
  if (!out) throw std::runtime_error("safetensors: write failed for " + path);
}

std::vector<std::string> list_safetensors(const std::string& dir) {
  std::vector<std::string> out;
  std::set<std::string> seen;
  std::error_code ec;
  if (!std::filesystem::is_directory(dir, ec)) return out;

  // HF sharded checkpoints ship ``model.safetensors.index.json`` whose
  // ``weight_map`` names every shard each tensor lives in. Prefer that mapping
  // so we open exactly the shards the model needs, even when loose
  // ``model-0000N-of-0000M.safetensors`` files are not all present on disk.
  const std::filesystem::path root(dir);
  const std::filesystem::path index = root / "model.safetensors.index.json";
  if (std::filesystem::exists(index, ec)) {
    Json j = Json::parse_file(index.string());
    const Json* wmap = j.find("weight_map");
    if (wmap != nullptr && wmap->is_object()) {
      for (const auto& kv : wmap->members()) {
        const std::string shard = kv.second.as_string();
        if (shard.empty()) continue;
        std::filesystem::path p = root / shard;
        if (std::filesystem::is_regular_file(p, ec)) seen.insert(p.string());
      }
    }
  }

  // Fallback / supplement: glob every loose ``*.safetensors`` in the directory
  // (single-file checkpoints, fixtures and non-HF layouts).
  for (const auto& it : std::filesystem::directory_iterator(dir, ec)) {
    if (!it.is_regular_file()) continue;
    const std::string name = it.path().filename().string();
    if (name.size() >= 12 && name.compare(name.size() - 12, 12, ".safetensors") == 0)
      seen.insert(it.path().string());
  }

  out.assign(seen.begin(), seen.end());
  std::sort(out.begin(), out.end());
  return out;
}

}  // namespace coffin
