// Coffin.cpp -- checkpoint weight store + raw / pre-quantised directory loading.
//
// Mirrors coffin/quantized_load.py and coffin/tools/quant_disk.py:
//   * pre-quantised directories (quant_index.json, format "coffin-int8-nk-v1")
//     are read straight from int8 shards;
//   * raw safetensors directories are decoded to F32, with eligible 2-D
//     matrices quantised to int8-nk QWeight on demand.

#include "coffin/weights.hpp"

#include "coffin/safetensors.hpp"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <system_error>

namespace coffin {

namespace {

// ---------------------------------------------------------------------------
// Minimal SHA-256 (FIPS 180-4), used only for the config.json digest recorded
// in quant_index.json. No third-party crypto dependency.
// ---------------------------------------------------------------------------

const uint32_t SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
    0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
    0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
    0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
    0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

struct Sha256 {
  uint32_t h[8];
  uint8_t block[64];
  size_t block_len = 0;
  uint64_t total = 0;

  Sha256() {
    static const uint32_t iv[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                   0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    std::memcpy(h, iv, sizeof(iv));
  }

  void compress(const uint8_t* p) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = (uint32_t(p[i * 4]) << 24) | (uint32_t(p[i * 4 + 1]) << 16) |
             (uint32_t(p[i * 4 + 2]) << 8) | uint32_t(p[i * 4 + 3]);
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t ch = (e & f) ^ (~e & g);
      uint32_t t1 = hh + S1 + ch + SHA256_K[i] + w[i];
      uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t t2 = S0 + maj;
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }

  void update(const uint8_t* data, size_t len) {
    total += len;
    while (len > 0) {
      size_t take = std::min(len, size_t(64 - block_len));
      std::memcpy(block + block_len, data, take);
      block_len += take;
      data += take;
      len -= take;
      if (block_len == 64) {
        compress(block);
        block_len = 0;
      }
    }
  }

  std::string finish() {
    uint64_t bits = total * 8;
    uint8_t pad = 0x80;
    update(&pad, 1);
    uint8_t zero = 0;
    while (block_len != 56) update(&zero, 1);
    uint8_t lenbuf[8];
    for (int i = 0; i < 8; ++i) lenbuf[i] = uint8_t((bits >> (56 - 8 * i)) & 0xffu);
    update(lenbuf, 8);

    std::ostringstream os;
    os << std::hex << std::setfill('0');
    for (int i = 0; i < 8; ++i) os << std::setw(8) << h[i];
    return os.str();
  }
};

std::string sha256_file(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return "";
  Sha256 ctx;
  uint8_t buf[4096];
  while (in) {
    in.read(reinterpret_cast<char*>(buf), sizeof(buf));
    std::streamsize n = in.gcount();
    if (n > 0) ctx.update(buf, static_cast<size_t>(n));
  }
  return ctx.finish();
}

bool ends_with(const std::string& s, const std::string& suf) {
  return s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0;
}

bool starts_with(const std::string& s, const std::string& p) {
  return s.size() >= p.size() && s.compare(0, p.size(), p) == 0;
}

const char* INDEX_NAME = "quant_index.json";
const char* FORMAT = "coffin-int8-nk-v1";
const char* LAYOUT_NK = "nk";
const char* VISUAL_PREFIX = "model.visual.";

bool matches_any_prefix(const std::string& key, const std::vector<std::string>& prefixes) {
  for (const auto& p : prefixes)
    if (starts_with(key, p)) return true;
  return false;
}

}  // namespace

// ---------------------------------------------------------------------------
// Quantisation policy
// ---------------------------------------------------------------------------

bool should_quantize_tensor(const std::string& key, const std::vector<int64_t>& shape,
                            DType dtype) {
  if (dtype != DType::F32 && dtype != DType::BF16 && dtype != DType::F16) return false;
  if (shape.size() != 2) return false;

  // conv1d taps are consumed by the delta/conv kernel as fp32 taps, not a GEMM.
  if (ends_with(key, "conv1d.weight")) return false;
  // Vision tower stays dense (it is compute-bound; int8 buys no bandwidth there).
  if (starts_with(key, VISUAL_PREFIX) || key.find(".visual.") != std::string::npos) return false;
  // Embedding tables are gathered by row, not multiplied as a GEMM.
  if (ends_with(key, "embed_tokens.weight")) return false;
  // lm_head is kept dense per the C++ weight policy.
  if (starts_with(key, "lm_head.")) return false;
  // Biases and norm weights are 1-D / element-wise consumed by activation kernels.
  if (ends_with(key, ".bias")) return false;
  if (ends_with(key, "norm.weight") || ends_with(key, "layernorm.weight")) return false;
  // MoE router / shared-expert gate matrices stay dense (routing decisions must
  // not carry int8 noise).
  if (ends_with(key, "mlp.gate.weight") || ends_with(key, "mlp.shared_expert_gate.weight"))
    return false;
  return true;
}

// ---------------------------------------------------------------------------
// Quant index
// ---------------------------------------------------------------------------

bool is_quantized_dir(const std::string& model_dir) {
  std::error_code ec;
  return std::filesystem::is_regular_file(model_dir + "/" + INDEX_NAME, ec);
}

QuantIndex read_quant_index(const std::string& model_dir) {
  const std::string path = model_dir + "/" + INDEX_NAME;
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec))
    throw std::runtime_error("quant index not found: " + path);

  Json j = Json::parse_file(path);
  QuantIndex idx;
  idx.raw = j;
  idx.format = j.get_string("format", "");
  if (idx.format != FORMAT)
    throw std::runtime_error(path + ": unsupported quantised format '" + idx.format +
                             "'; this loader reads '" + FORMAT + "' only");

  idx.weight_layout = j.get_string("weight_layout", "");
  idx.weight_dtype = j.get_string("weight_dtype", "");
  idx.source = j.get_string("source", "");
  idx.source_config_sha256 = j.get_string("source_config_sha256", "");
  idx.vision = j.get_bool("vision", false);

  const Json* tensors = j.find("tensors");
  if (!tensors || !tensors->is_object())
    throw std::runtime_error(path + ": index has no 'tensors' object");

  for (const auto& kv : tensors->members()) {
    const Json& e = kv.second;
    QuantIndexEntry en;
    en.key = kv.first;
    en.kind = e.get_string("kind", "q8");
    en.layout = e.get_string("layout", LAYOUT_NK);
    en.shard = e.get_string("shard", "");
    if (e.find("shape"))
      for (const Json& s : e.at("shape").items()) en.shape.push_back(s.as_int64());
    en.n = e.get_int64("n", en.shape.size() > 0 ? en.shape[0] : 0);
    en.k = e.get_int64("k", en.shape.size() > 1 ? en.shape[1] : 0);
    en.scale_key = e.get_string("scale_key", "");
    if (e.find("scale_shape"))
      for (const Json& s : e.at("scale_shape").items()) en.scale_shape.push_back(s.as_int64());
    idx.tensors[kv.first] = std::move(en);
  }

  // Layout validation: nk is the only on-disk layout this loader reads.
  if (idx.weight_layout.empty()) {
    for (const auto& kv : idx.tensors) {
      if (kv.second.kind == "q8" || kv.second.kind == "q8-moe") {
        idx.weight_layout = kv.second.layout;
        break;
      }
    }
  }
  if (idx.weight_layout != LAYOUT_NK)
    throw std::runtime_error(path + ": index declares weight_layout='" + idx.weight_layout +
                             "'; this loader only reads nk");
  for (const auto& kv : idx.tensors) {
    if ((kv.second.kind == "q8" || kv.second.kind == "q8-moe") &&
        kv.second.layout != LAYOUT_NK)
      throw std::runtime_error(kv.first + ": index records layout '" + kv.second.layout +
                               "', expected 'nk'; the directory mixes layouts");
  }

  if (j.find("files")) {
    const Json& files = j.at("files");
    if (files.is_array()) {
      for (const Json& f : files.items()) idx.files.push_back(f.as_string());
    } else if (files.is_object()) {
      for (const auto& kv : files.members()) idx.files.push_back(kv.first);
    }
  }
  return idx;
}

// ---------------------------------------------------------------------------
// WeightStore
// ---------------------------------------------------------------------------

bool WeightStore::has(const std::string& name) const {
  return dense_.count(name) > 0 || quant_.count(name) > 0;
}

bool WeightStore::is_quantized(const std::string& name) const { return quant_.count(name) > 0; }

const Tensor* WeightStore::find_dense(const std::string& name) const {
  auto it = dense_.find(name);
  return it == dense_.end() ? nullptr : &it->second;
}

const Tensor* WeightStore::find_dense_alias(const std::string& name) const {
  std::vector<std::string> candidates;
  candidates.push_back(name);
  candidates.push_back("model." + name);
  if (name.rfind("model.", 0) == 0) candidates.push_back(name.substr(6));
  if (const Tensor* d = find_dense(name)) return d;
  for (size_t i = 1; i < candidates.size(); ++i) {
    if (const Tensor* d = find_dense(candidates[i])) return d;
  }
  return nullptr;
}

const Tensor& WeightStore::dense(const std::string& name) const {
  if (const Tensor* d = find_dense_alias(name)) return *d;
  if (quant_.count(name) > 0)
    throw std::runtime_error("WeightStore::dense: '" + name + "' is quantised, not dense");
  throw std::out_of_range("WeightStore::dense: '" + name + "' not found");
}

const QWeight* WeightStore::find_quant(const std::string& name) const {
  auto it = quant_.find(name);
  return it == quant_.end() ? nullptr : &it->second;
}

const Tensor& WeightStore::tensor(const std::string& name) const {
  if (const Tensor* d = find_dense_alias(name)) return *d;
  auto it = quant_.find(name);
  if (it == quant_.end()) throw std::out_of_range("WeightStore::tensor: '" + name + "' not found");
  auto cached = deq_cache_.find(name);
  if (cached == deq_cache_.end()) {
    Tensor t = it->second.dequantize_tensor();
    cached = deq_cache_.emplace(name, std::move(t)).first;
  }
  return cached->second;
}

void WeightStore::put_dense(std::string name, Tensor t) {
  dense_.insert_or_assign(std::move(name), std::move(t));
}

void WeightStore::put_quant(std::string name, QWeight w) {
  quant_.insert_or_assign(std::move(name), std::move(w));
}

Tensor WeightStore::take_dense(const std::string& name) {
  auto it = dense_.find(name);
  if (it == dense_.end()) {
    if (quant_.count(name) > 0)
      throw std::runtime_error("WeightStore::take_dense: '" + name + "' is quantised");
    throw std::out_of_range("WeightStore::take_dense: '" + name + "' not found");
  }
  Tensor t = std::move(it->second);
  dense_.erase(it);
  deq_cache_.erase(name);
  return t;
}

void WeightStore::erase_prefix(const std::string& prefix) {
  for (auto it = dense_.begin(); it != dense_.end();)
    it = starts_with(it->first, prefix) ? dense_.erase(it) : std::next(it);
  for (auto it = quant_.begin(); it != quant_.end();)
    it = starts_with(it->first, prefix) ? quant_.erase(it) : std::next(it);
  for (auto it = deq_cache_.begin(); it != deq_cache_.end();)
    it = starts_with(it->first, prefix) ? deq_cache_.erase(it) : std::next(it);
}

std::vector<std::string> WeightStore::keys() const {
  std::vector<std::string> out;
  for (const auto& kv : dense_) out.push_back(kv.first);
  for (const auto& kv : quant_) out.push_back(kv.first);
  std::sort(out.begin(), out.end());
  out.erase(std::unique(out.begin(), out.end()), out.end());
  return out;
}

size_t WeightStore::size() const { return dense_.size() + quant_.size(); }

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

namespace {

void verify_config_digest(const std::string& model_dir, const QuantIndex& idx) {
  if (idx.source_config_sha256.empty()) return;
  const std::string cfg = model_dir + "/config.json";
  std::error_code ec;
  if (!std::filesystem::is_regular_file(cfg, ec)) return;
  const std::string actual = sha256_file(cfg);
  if (actual != idx.source_config_sha256)
    throw std::runtime_error(model_dir + "/config.json does not match the pre-quantised "
                             "weights (sha256 " + actual.substr(0, 12) + " != " +
                             idx.source_config_sha256.substr(0, 12) + ")");
}

std::vector<float> f32_vec(const Tensor& t) {
  std::vector<float> out(static_cast<size_t>(t.numel()));
  if (t.dtype() == DType::F32) {
    std::memcpy(out.data(), t.f32(), out.size() * sizeof(float));
  } else {
    for (int64_t i = 0; i < t.numel(); ++i) out[i] = t.get_f32(i);
  }
  return out;
}

}  // namespace

WeightStore load_weights(const std::string& model_dir, bool quantize,
                         const std::vector<std::string>& keep_prefixes) {
  WeightStore store;

  if (is_quantized_dir(model_dir)) {
    QuantIndex idx = read_quant_index(model_dir);
    verify_config_digest(model_dir, idx);

    std::vector<std::string> prefixes = keep_prefixes;
    prefixes.push_back("lm_head.");
    prefixes.push_back("mtp.");
    const bool take_all = keep_prefixes.empty();
    auto wanted = [&](const std::string& k) {
      return take_all || matches_any_prefix(k, prefixes);
    };

    std::map<std::string, std::vector<std::string>> by_shard;
    for (const auto& kv : idx.tensors)
      if (wanted(kv.first)) by_shard[kv.second.shard].push_back(kv.first);

    for (const auto& kv : by_shard) {
      const std::string shard_path = model_dir + "/" + kv.first;
      std::error_code ec;
      if (!std::filesystem::is_regular_file(shard_path, ec))
        throw std::runtime_error(model_dir + ": index names shard '" + kv.first +
                                "', which is missing");
      SafeTensorsFile f = SafeTensorsFile::open(shard_path);

      for (const std::string& key : kv.second) {
        const QuantIndexEntry& en = idx.tensors.at(key);
        if (!f.has(key))
          throw std::runtime_error(shard_path + ": index names '" + key +
                                   "', shard does not hold it");

        if (en.kind == "q8") {
          if (en.scale_key.empty() || !f.has(en.scale_key))
            throw std::runtime_error(shard_path + ": '" + key + "' has no scale tensor '" +
                                     en.scale_key +
                                     "'; the int8 weight without its row scale dequantises "
                                     "to a different model");
          Tensor wt = f.get(key);
          Tensor sc = f.get(en.scale_key);
          if (wt.dim() != 2 || wt.dtype() != DType::I8)
            throw std::runtime_error(key + ": expected a 2-D int8 weight, got dim=" +
                                     std::to_string(wt.dim()) + " dtype=" +
                                     safetensors_dtype_string(wt.dtype()));
          if (wt.shape() != en.shape)
            throw std::runtime_error(key + ": index says shape [" +
                                     std::to_string(en.n) + "," + std::to_string(en.k) +
                                     "], shard holds " + std::to_string(wt.shape()[0]) +
                                     "x" + std::to_string(wt.shape()[1]));
          if (sc.dim() != 1 || sc.dtype() != DType::F32 || sc.numel() != en.n)
            throw std::runtime_error(key + ": scale must be fp32 [" + std::to_string(en.n) +
                                     "], got dim=" + std::to_string(sc.dim()) +
                                     " numel=" + std::to_string(sc.numel()));

          if (quantize) {
            store.put_quant(key, QWeight(wt, f32_vec(sc)));
          } else {
            QWeight q(wt, f32_vec(sc));
            store.put_dense(key, q.dequantize_tensor());
          }
        } else if (en.kind == "q8-moe") {
          if (en.scale_key.empty() || !f.has(en.scale_key))
            throw std::runtime_error(shard_path + ": '" + key + "' has no scale tensor '" +
                                     en.scale_key + "'");
          Tensor packed = f.get(key);
          Tensor sc = f.get(en.scale_key);
          if (packed.dim() != 3 || packed.dtype() != DType::I8)
            throw std::runtime_error(key + ": expected a 3-D int8 MoE stack");
          if (packed.shape() != en.shape)
            throw std::runtime_error(key + ": MoE stack shape mismatch; index says " +
                                     std::to_string(en.shape.size()) + "-D");
          if (!en.scale_shape.empty() && sc.shape() != en.scale_shape)
            throw std::runtime_error(key + ": MoE scale shape mismatch");
          if (quantize)
            throw std::runtime_error(key + ": q8-moe MoE expert stacks are not migrated to "
                                             "coffin.cpp yet (set quantize=false to load "
                                             "dequantised dense weights)");
          QWeightMoE moe(packed, sc, en.k);
          Tensor dense({moe.e, moe.n, moe.k}, DType::F32);
          for (int64_t e = 0; e < moe.e; ++e)
            moe.dequantize_expert(e, dense.f32() + e * moe.n * moe.k);
          store.put_dense(key, std::move(dense));
        } else {
          store.put_dense(key, f.get(key));
        }
      }
    }
    return store;
  }

  // Raw checkpoint: decode to F32, quantise eligible matrices on demand.
  std::vector<std::string> prefixes = keep_prefixes;
  prefixes.push_back("lm_head.");
  prefixes.push_back("mtp.");
  const bool take_all = keep_prefixes.empty();
  auto wanted = [&](const std::string& k) {
    return take_all || matches_any_prefix(k, prefixes);
  };

  std::vector<std::string> shards = list_safetensors(model_dir);
  for (const std::string& shard : shards) {
    SafeTensorsFile f = SafeTensorsFile::open(shard);
    for (const std::string& key : f.keys()) {
      if (!wanted(key)) continue;
      Tensor t = f.get(key);
      if (quantize && should_quantize_tensor(key, t.shape(), t.dtype()))
        store.put_quant(key, QWeight::quantize(t));
      else
        store.put_dense(key, std::move(t));
    }
  }
  return store;
}

// ---------------------------------------------------------------------------
// Offline pre-quantisation
// ---------------------------------------------------------------------------

int quantize_checkpoint_dir(const std::string& src_dir, const std::string& out_dir,
                            bool include_vision, int shard_bytes) {
  std::vector<std::string> shards = list_safetensors(src_dir);
  if (shards.empty())
    throw std::runtime_error("no *.safetensors shard under " + src_dir);

  std::error_code ec;
  std::filesystem::create_directories(out_dir, ec);
  if (ec) throw std::runtime_error("cannot create output directory " + out_dir);
  // Drop stale quant shards so two conversions cannot mix in one index.
  for (const auto& it : std::filesystem::directory_iterator(out_dir, ec)) {
    const std::string name = it.path().filename().string();
    if (starts_with(name, "quant-") && ends_with(name, ".safetensors"))
      std::filesystem::remove(it.path(), ec);
  }

  const std::vector<std::string> prefixes = {"model.language_model.", "mtp.", "lm_head."};

  struct OutEntry {
    std::string key;
    std::string kind;
    std::vector<int64_t> shape;
    int64_t n = 0, k = 0;
    std::string scale_key;
    std::vector<int64_t> scale_shape;
    DType wdtype = DType::F32;
    std::vector<uint8_t> wbytes;
    std::vector<uint8_t> sbytes;
    size_t bytes = 0;
  };
  std::vector<OutEntry> entries;

  Json kinds = Json::object();
  int64_t int8_bytes = 0, scale_bytes = 0, dense_bytes = 0;
  int n_quant = 0;

  for (const std::string& shard : shards) {
    SafeTensorsFile f = SafeTensorsFile::open(shard);
    for (const std::string& key : f.keys()) {
      bool vis = starts_with(key, VISUAL_PREFIX);
      if (vis) {
        if (!include_vision) continue;
      } else if (!matches_any_prefix(key, prefixes)) {
        continue;
      }

      Tensor t = f.get(key);
      if (!vis && should_quantize_tensor(key, t.shape(), t.dtype())) {
        QWeight q = QWeight::quantize(t);
        OutEntry e;
        e.key = key;
        e.kind = "q8";
        e.shape = {q.n, q.k};
        e.n = q.n;
        e.k = q.k;
        e.scale_key = key + "#scale";
        e.wdtype = DType::I8;
        e.wbytes.resize(q.wq.nbytes());
        std::memcpy(e.wbytes.data(), q.wq.data(), e.wbytes.size());
        e.sbytes.resize(q.scale.size() * sizeof(float));
        std::memcpy(e.sbytes.data(), q.scale.data(), e.sbytes.size());
        e.bytes = e.wbytes.size() + e.sbytes.size();
        int8_bytes += static_cast<int64_t>(q.wq.nbytes());
        scale_bytes += static_cast<int64_t>(e.sbytes.size());
        kinds["int8"] = kinds.get_int("int8", 0) + 1;
        ++n_quant;
        entries.push_back(std::move(e));
      } else {
        Tensor f32 = t.dtype() == DType::F32 ? t : Tensor::from_f32(t.to_f32_vec(), t.shape());
        OutEntry e;
        e.key = key;
        e.kind = "dense";
        e.shape = f32.shape();
        e.wdtype = DType::F32;
        e.wbytes.resize(f32.nbytes());
        std::memcpy(e.wbytes.data(), f32.data(), e.wbytes.size());
        e.bytes = e.wbytes.size();
        dense_bytes += static_cast<int64_t>(e.wbytes.size());
        kinds["float32"] = kinds.get_int("float32", 0) + 1;
        entries.push_back(std::move(e));
      }
    }
  }

  if (entries.empty())
    throw std::runtime_error("no tensor under " + src_dir +
                             " matched the default prefixes; refusing to write an index "
                             "that would load a zero-weight model");

  // Greedy packing into output shards by accumulated byte size.
  const size_t budget = static_cast<size_t>(shard_bytes > 0 ? shard_bytes : 2 * 1024 * 1024 * 1000);
  std::vector<size_t> shard_of(entries.size());
  std::vector<size_t> shard_bytes_vec;
  size_t cur = 0;
  size_t cur_bytes = 0;
  for (size_t i = 0; i < entries.size(); ++i) {
    if (cur_bytes > 0 && cur_bytes + entries[i].bytes > budget) {
      ++cur;
      cur_bytes = 0;
    }
    shard_of[i] = cur;
    cur_bytes += entries[i].bytes;
    if (cur >= shard_bytes_vec.size()) shard_bytes_vec.push_back(0);
    shard_bytes_vec[cur] += entries[i].bytes;
  }
  const size_t total_shards = cur + 1;

  Json files = Json::object();
  Json tensors = Json::object();

  for (size_t s = 0; s < total_shards; ++s) {
    std::ostringstream name;
    name << "quant-" << std::setw(5) << std::setfill('0') << s + 1 << "-of-"
         << std::setw(5) << std::setfill('0') << total_shards << ".safetensors";
    const std::string shard_name = name.str();

    SafeTensorsWriter writer;
    int64_t f_int8 = 0, f_scale = 0, f_dense = 0;
    int f_tensors = 0;

    for (size_t i = 0; i < entries.size(); ++i) {
      if (shard_of[i] != s) continue;
      OutEntry& e = entries[i];
      if (e.kind == "q8") {
        writer.add_raw(e.key, DType::I8, e.shape, e.wbytes);
        writer.add_raw(e.scale_key, DType::F32, {e.n}, e.sbytes);
        f_int8 += static_cast<int64_t>(e.wbytes.size());
        f_scale += static_cast<int64_t>(e.sbytes.size());
      } else {
        writer.add_raw(e.key, DType::F32, e.shape, e.wbytes);
        f_dense += static_cast<int64_t>(e.wbytes.size());
      }

      Json entry = Json::object();
      entry["kind"] = e.kind;
      entry["layout"] = LAYOUT_NK;
      entry["shard"] = shard_name;
      Json shape = Json::array();
      for (int64_t d : e.shape) shape.push_back(d);
      entry["shape"] = std::move(shape);
      if (e.kind == "q8") {
        entry["n"] = e.n;
        entry["k"] = e.k;
        entry["scale_key"] = e.scale_key;
        Json sshape = Json::array();
        sshape.push_back(e.n);
        entry["scale_shape"] = std::move(sshape);
      } else {
        entry["dtype"] = "float32";
      }
      tensors[e.key] = std::move(entry);

      ++f_tensors;
    }

    writer.write(out_dir + "/" + shard_name);

    Json per_file = Json::object();
    per_file["tensors"] = f_tensors;
    per_file["int8_bytes"] = f_int8;
    per_file["scale_bytes"] = f_scale;
    per_file["dense_bytes"] = f_dense;
    files[shard_name] = std::move(per_file);
  }

  // Copy config.json and record its digest so the loader can detect mismatched
  // source checkpoints.
  const std::string src_config = src_dir + "/config.json";
  std::string digest;
  if (std::filesystem::is_regular_file(src_config, ec)) {
    digest = sha256_file(src_config);
    std::filesystem::copy_file(src_config, out_dir + "/config.json",
                               std::filesystem::copy_options::overwrite_existing, ec);
  }

  // Sidecar metadata the runtime reads (tokenizer, generation defaults, chat
  // template). Kept in sync with the original checkpoint so the quantised
  // directory is directly loadable by coffin-cli / coffin-server.
  for (const char* sidecar : {"tokenizer.json", "tokenizer_config.json",
                              "generation_config.json", "special_tokens_map.json",
                              "chat_template.jinja", "chat_template.json",
                              "preprocessor_config.json"}) {
    const std::string src = src_dir + "/" + sidecar;
    std::error_code sec;
    if (std::filesystem::is_regular_file(src, sec)) {
      std::filesystem::copy_file(src, out_dir + "/" + sidecar,
                                 std::filesystem::copy_options::overwrite_existing, sec);
    }
  }

  Json report = Json::object();
  report["format"] = FORMAT;
  report["generated_by"] = "coffin/tools/coffin-quantize.cpp";
  report["source"] = std::filesystem::absolute(src_dir, ec).string();
  report["source_config_sha256"] = digest;
  report["weight_dtype"] = "float32";
  report["act_dtype"] = "float32";
  report["weight_layout"] = LAYOUT_NK;
  report["vision"] = include_vision;
  Json prefixes_json = Json::array();
  for (const auto& p : prefixes) prefixes_json.push_back(p);
  report["prefixes"] = std::move(prefixes_json);
  report["files"] = std::move(files);
  report["kinds"] = std::move(kinds);
  Json totals = Json::object();
  totals["int8_bytes"] = int8_bytes;
  totals["scale_bytes"] = scale_bytes;
  totals["dense_bytes"] = dense_bytes;
  report["totals"] = std::move(totals);
  report["tensors"] = std::move(tensors);

  report.write_file(out_dir + "/" + INDEX_NAME, 1);
  return n_quant;
}

}  // namespace coffin
