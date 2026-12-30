// Coffin.cpp -- persistent prefix-cache store implementation.
#include "coffin/disk_cache.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <mutex>
#include <thread>
#include <unordered_set>

namespace fs = std::filesystem;

namespace coffin {

namespace {

constexpr char kEntryMagic[8] = {'C', 'F', 'N', 'E', 'N', 'T', '0', '1'};
constexpr char kChkMagic[8] = {'C', 'F', 'N', 'C', 'H', 'K', '0', '1'};
constexpr uint32_t kFormatVersion = 1;
// Background writer backlog cap: producers wait once this much data is queued.
constexpr size_t kMaxQueuedBytes = 2ull * 1024 * 1024 * 1024;

std::string hex16(uint64_t h) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(h));
  return std::string(buf);
}

bool parse_hex16(const std::string& s, uint64_t* out) {
  if (s.size() != 16) return false;
  uint64_t v = 0;
  for (char c : s) {
    v <<= 4;
    if (c >= '0' && c <= '9') {
      v |= static_cast<uint64_t>(c - '0');
    } else if (c >= 'a' && c <= 'f') {
      v |= static_cast<uint64_t>(c - 'a' + 10);
    } else {
      return false;
    }
  }
  *out = v;
  return true;
}

void put_bytes(std::vector<uint8_t>& buf, const void* p, size_t n) {
  const uint8_t* b = static_cast<const uint8_t*>(p);
  buf.insert(buf.end(), b, b + n);
}

template <typename T>
void put_pod(std::vector<uint8_t>& buf, const T& v) {
  put_bytes(buf, &v, sizeof(T));
}

bool read_file(const fs::path& p, std::vector<uint8_t>* out) {
  std::FILE* f = std::fopen(p.string().c_str(), "rb");
  if (!f) return false;
  if (std::fseek(f, 0, SEEK_END) != 0) {
    std::fclose(f);
    return false;
  }
  const long sz = std::ftell(f);
  if (sz < 0) {
    std::fclose(f);
    return false;
  }
  std::fseek(f, 0, SEEK_SET);
  out->resize(static_cast<size_t>(sz));
  const bool ok = sz == 0 || std::fread(out->data(), 1, static_cast<size_t>(sz), f) ==
                                 static_cast<size_t>(sz);
  std::fclose(f);
  return ok;
}

bool write_file_atomic(const fs::path& dst, const void* data, size_t n) {
  std::error_code ec;
  fs::create_directories(dst.parent_path(), ec);
  fs::path tmp = dst;
  tmp += ".tmp";
  std::FILE* f = std::fopen(tmp.string().c_str(), "wb");
  if (!f) return false;
  const uint8_t* p = static_cast<const uint8_t*>(data);
  size_t left = n;
  bool ok = true;
  while (left > 0) {
    const size_t chunk = std::min<size_t>(left, 64ull * 1024 * 1024);
    if (std::fwrite(p, 1, chunk, f) != chunk) {
      ok = false;
      break;
    }
    p += chunk;
    left -= chunk;
  }
  if (std::fflush(f) != 0) ok = false;
  std::fclose(f);
  if (!ok) {
    fs::remove(tmp, ec);
    return false;
  }
#ifdef _WIN32
  // Windows rename does not replace an existing target.
  std::error_code ec_rm;
  fs::remove(dst, ec_rm);
#endif
  fs::rename(tmp, dst, ec);
  if (ec) {
    fs::remove(tmp, ec);
    return false;
  }
  return true;
}

// Age of a file in seconds (now - last_write_time).
double file_age_s(const fs::path& p) {
  std::error_code ec;
  const auto mt = fs::last_write_time(p, ec);
  if (ec) return 0.0;
  const auto age = fs::file_time_type::clock::now() - mt;
  return std::chrono::duration_cast<std::chrono::duration<double>>(age).count();
}

// ---- serialization ---------------------------------------------------------

std::vector<uint8_t> serialize_snapshot(const LinearStateSnapshot& snap) {
  std::vector<uint8_t> buf;
  put_bytes(buf, kChkMagic, 8);
  const uint32_t n_layers = static_cast<uint32_t>(snap.layers.size());
  put_pod(buf, n_layers);
  for (const auto& kv : snap.layers) {
    const int32_t key = static_cast<int32_t>(kv.first);
    const uint32_t cn = static_cast<uint32_t>(kv.second.conv.size());
    const uint32_t rn = static_cast<uint32_t>(kv.second.recurrent.size());
    put_pod(buf, key);
    put_pod(buf, cn);
    if (cn) put_bytes(buf, kv.second.conv.data(), cn * sizeof(float));
    put_pod(buf, rn);
    if (rn) put_bytes(buf, kv.second.recurrent.data(), rn * sizeof(float));
  }
  return buf;
}

bool deserialize_snapshot(const std::vector<uint8_t>& buf, LinearStateSnapshot* out) {
  size_t off = 0;
  auto take = [&](void* dst, size_t n) -> bool {
    if (off + n > buf.size()) return false;
    std::memcpy(dst, buf.data() + off, n);
    off += n;
    return true;
  };
  if (buf.size() < 12 || std::memcmp(buf.data(), kChkMagic, 8) != 0) return false;
  off = 8;
  uint32_t n_layers = 0;
  if (!take(&n_layers, sizeof(n_layers))) return false;
  if (n_layers > 100000) return false;
  LinearStateSnapshot snap;
  for (uint32_t i = 0; i < n_layers; ++i) {
    int32_t key = 0;
    uint32_t cn = 0, rn = 0;
    if (!take(&key, sizeof(key)) || !take(&cn, sizeof(cn))) return false;
    LinearLayerState ls;
    ls.layer = key;
    ls.conv.resize(cn);
    if (cn && !take(ls.conv.data(), static_cast<size_t>(cn) * sizeof(float))) return false;
    if (!take(&rn, sizeof(rn))) return false;
    ls.recurrent.resize(rn);
    if (rn && !take(ls.recurrent.data(), static_cast<size_t>(rn) * sizeof(float))) return false;
    snap.layers[key] = std::move(ls);
  }
  if (off != buf.size()) return false;
  *out = std::move(snap);
  return true;
}

std::vector<uint8_t> serialize_entry(const DiskCache::Entry& e) {
  std::vector<uint8_t> buf;
  put_bytes(buf, kEntryMagic, 8);
  put_pod(buf, kFormatVersion);
  const uint32_t nt = static_cast<uint32_t>(e.tokens.size());
  const uint32_t nb = static_cast<uint32_t>(e.block_hashes.size());
  const int32_t cp = static_cast<int32_t>(e.checkpoint_pos);
  put_pod(buf, nt);
  put_pod(buf, nb);
  put_pod(buf, cp);
  put_pod(buf, e.saved_unix);
  put_pod(buf, e.checkpoint_hash);
  for (int i = 0; i < static_cast<int>(nt); ++i) {
    const int32_t t = static_cast<int32_t>(e.tokens[i]);
    buf.insert(buf.end(), reinterpret_cast<const uint8_t*>(&t),
               reinterpret_cast<const uint8_t*>(&t) + sizeof(t));
  }
  for (uint64_t h : e.block_hashes) put_pod(buf, h);
  const uint32_t ne = static_cast<uint32_t>(e.earlier_checkpoints.size());
  put_pod(buf, ne);
  for (const auto& c : e.earlier_checkpoints) {
    const int32_t pos = static_cast<int32_t>(c.first);
    put_pod(buf, pos);
    put_pod(buf, c.second);
  }
  return buf;
}

bool parse_entry(const std::vector<uint8_t>& buf, DiskCache::Entry* out) {
  if (buf.size() < 8 + 4 + 4 + 4 + 4 + 8 + 8) return false;
  if (std::memcmp(buf.data(), kEntryMagic, 8) != 0) return false;
  size_t off = 8;
  auto take = [&](void* dst, size_t n) -> bool {
    if (off + n > buf.size()) return false;
    std::memcpy(dst, buf.data() + off, n);
    off += n;
    return true;
  };
  uint32_t ver = 0, nt = 0, nb = 0;
  int32_t cp = 0;
  DiskCache::Entry e;
  if (!take(&ver, 4) || ver != kFormatVersion) return false;
  if (!take(&nt, 4) || !take(&nb, 4) || !take(&cp, 4)) return false;
  if (!take(&e.saved_unix, 8) || !take(&e.checkpoint_hash, 8)) return false;
  if (nt > (1u << 24) || nb > (1u << 24)) return false;
  e.tokens.resize(nt);
  for (uint32_t i = 0; i < nt; ++i) {
    int32_t t = 0;
    if (!take(&t, 4)) return false;
    e.tokens[i] = t;
  }
  e.block_hashes.resize(nb);
  for (uint32_t i = 0; i < nb; ++i) {
    if (!take(&e.block_hashes[i], 8)) return false;
  }
  uint32_t ne = 0;
  if (!take(&ne, 4) || ne > 1024) return false;
  e.earlier_checkpoints.resize(ne);
  for (uint32_t i = 0; i < ne; ++i) {
    int32_t pos = 0;
    uint64_t h = 0;
    if (!take(&pos, 4) || !take(&h, 8)) return false;
    e.earlier_checkpoints[i] = {static_cast<int>(pos), h};
  }
  if (off != buf.size()) return false;
  e.checkpoint_pos = cp;
  *out = std::move(e);
  return true;
}

}  // namespace

// ---- pimpl ------------------------------------------------------------------

struct DiskCache::Impl {
  struct Job {
    fs::path dst;
    std::vector<uint8_t> data;
  };

  // Engine-thread owned (not shared with the writer thread).
  std::unordered_set<uint64_t> known_blocks;
  std::unordered_set<uint64_t> known_checkpoints;

  // Writer thread state.
  std::mutex mu;
  std::condition_variable cv_work, cv_space;
  std::deque<Job> queue;
  size_t queued_bytes = 0;
  bool stop = false;
  bool idle = true;
  std::condition_variable cv_idle;
  std::thread writer;

  fs::path dir, blocks_dir, checkpoints_dir, entries_dir;
};

DiskCache::DiskCache(const DiskCacheConfig& cfg) : cfg_(cfg), impl_(new Impl) {
  impl_->dir = fs::path(cfg.dir);
  impl_->blocks_dir = impl_->dir / "blocks";
  impl_->checkpoints_dir = impl_->dir / "checkpoints";
  impl_->entries_dir = impl_->dir / "entries";
  std::error_code ec;
  fs::create_directories(impl_->blocks_dir, ec);
  fs::create_directories(impl_->checkpoints_dir, ec);
  fs::create_directories(impl_->entries_dir, ec);

  // Seed the "already on disk" sets so existing files are not re-exported.
  auto seed = [](const fs::path& d, std::unordered_set<uint64_t>* set) {
    std::error_code ec;
    for (auto it = fs::directory_iterator(d, ec); !ec && it != fs::directory_iterator();
         it.increment(ec)) {
      if (!it->is_regular_file(ec)) continue;
      const std::string name = it->path().filename().string();
      if (it->path().extension() != ".bin") continue;
      uint64_t h = 0;
      if (parse_hex16(name.substr(0, name.size() - 4), &h)) set->insert(h);
    }
  };
  seed(impl_->blocks_dir, &impl_->known_blocks);
  seed(impl_->checkpoints_dir, &impl_->known_checkpoints);

  impl_->writer = std::thread([this]() {
    Impl& im = *impl_;
    for (;;) {
      Impl::Job job;
      {
        std::unique_lock<std::mutex> lk(im.mu);
        im.cv_work.wait(lk, [&]() { return im.stop || !im.queue.empty(); });
        if (im.queue.empty()) {
          if (im.stop) return;
          continue;
        }
        job = std::move(im.queue.front());
        im.queue.pop_front();
      }
      const size_t had = job.data.size();
      const bool ok = write_file_atomic(job.dst, job.data.data(), job.data.size());
      if (!ok) {
        std::fprintf(stderr, "[diskcache] write failed: %s\n", job.dst.string().c_str());
      }
      {
        std::lock_guard<std::mutex> lk(im.mu);
        im.queued_bytes -= std::min(im.queued_bytes, had);
        if (im.queue.empty()) {
          im.idle = true;
          im.cv_idle.notify_all();
        }
      }
      im.cv_space.notify_all();
    }
  });
}

DiskCache::~DiskCache() {
  flush();
  {
    std::lock_guard<std::mutex> lk(impl_->mu);
    impl_->stop = true;
  }
  impl_->cv_work.notify_all();
  if (impl_->writer.joinable()) impl_->writer.join();
}

uint64_t DiskCache::hash_bytes(const void* data, size_t n) {
  const uint8_t* b = static_cast<const uint8_t*>(data);
  uint64_t h = 1469598103934665603ULL;
  for (size_t i = 0; i < n; ++i) {
    h ^= b[i];
    h *= 1099511628211ULL;
  }
  return h;
}

uint64_t DiskCache::hash_tokens_salted(uint64_t salt, const int64_t* tokens, size_t n) {
  uint64_t h = 1469598103934665603ULL;
  auto mix = [&h](uint64_t v) {
    for (int b = 0; b < 8; ++b) {
      h ^= (v >> (b * 8)) & 0xffull;
      h *= 1099511628211ULL;
    }
  };
  mix(static_cast<uint64_t>(n));
  if (salt != 0) mix(salt);
  for (size_t i = 0; i < n; ++i) {
    mix(static_cast<uint32_t>(static_cast<int32_t>(tokens[i])));
  }
  return h;
}

uint64_t DiskCache::hash_tokens(const int64_t* tokens, size_t n) {
  return hash_tokens_salted(0, tokens, n);
}

uint64_t DiskCache::fingerprint_hash() const {
  if (cfg_.fingerprint.empty()) return 0;
  return hash_bytes(cfg_.fingerprint.data(), cfg_.fingerprint.size());
}

uint64_t DiskCache::hash_tokens_scoped(const int64_t* tokens, size_t n) const {
  return hash_tokens_salted(fingerprint_hash(), tokens, n);
}

bool DiskCache::has_block(uint64_t h) const {
  return impl_->known_blocks.count(h) != 0;
}

bool DiskCache::has_checkpoint(uint64_t h) const {
  return impl_->known_checkpoints.count(h) != 0;
}

void DiskCache::enqueue(const std::string& dst_path, std::vector<uint8_t>&& data) {
  Impl& im = *impl_;
  const size_t n = data.size();
  {
    std::unique_lock<std::mutex> lk(im.mu);
    im.cv_space.wait(lk, [&]() { return im.queued_bytes < kMaxQueuedBytes || im.stop; });
    im.queued_bytes += n;
    im.idle = false;
    im.queue.push_back(Impl::Job{fs::path(dst_path), std::move(data)});
  }
  im.cv_work.notify_one();
}

void DiskCache::write_block(uint64_t h, const void* data, size_t bytes) {
  if (bytes == 0 || impl_->known_blocks.count(h)) return;
  std::vector<uint8_t> buf(static_cast<const uint8_t*>(data),
                           static_cast<const uint8_t*>(data) + bytes);
  impl_->known_blocks.insert(h);
  enqueue((impl_->blocks_dir / (hex16(h) + ".bin")).string(), std::move(buf));
}

void DiskCache::write_checkpoint(uint64_t h, const LinearStateSnapshot& snap) {
  if (impl_->known_checkpoints.count(h)) return;
  std::vector<uint8_t> buf = serialize_snapshot(snap);
  impl_->known_checkpoints.insert(h);
  enqueue((impl_->checkpoints_dir / (hex16(h) + ".bin")).string(), std::move(buf));
}

void DiskCache::write_entry(const Entry& e) {
  std::vector<uint8_t> buf = serialize_entry(e);
  enqueue((impl_->entries_dir / (hex16(e.checkpoint_hash) + ".man")).string(), std::move(buf));
}

void DiskCache::flush() {
  Impl& im = *impl_;
  std::unique_lock<std::mutex> lk(im.mu);
  im.cv_idle.wait(lk, [&]() { return im.queue.empty() && im.idle; });
}

bool DiskCache::read_block(uint64_t h, void* dst, size_t bytes) const {
  const fs::path p = impl_->blocks_dir / (hex16(h) + ".bin");
  std::error_code ec;
  if (fs::file_size(p, ec) != bytes || ec) return false;
  std::FILE* f = std::fopen(p.string().c_str(), "rb");
  if (!f) return false;
  const bool ok = std::fread(dst, 1, bytes, f) == bytes;
  std::fclose(f);
  return ok;
}

bool DiskCache::read_checkpoint(uint64_t h, LinearStateSnapshot* out) const {
  const fs::path p = impl_->checkpoints_dir / (hex16(h) + ".bin");
  std::vector<uint8_t> buf;
  if (!read_file(p, &buf)) return false;
  return deserialize_snapshot(buf, out);
}

bool DiskCache::read_entry(uint64_t h, Entry* out) const {
  const fs::path p = impl_->entries_dir / (hex16(h) + ".man");
  std::vector<uint8_t> buf;
  if (!read_file(p, &buf)) return false;
  return parse_entry(buf, out);
}

std::vector<DiskCache::Entry> DiskCache::scan_entries() {
  Impl& im = *impl_;
  flush();
  struct Rec {
    Entry e;
    double age = 0.0;
  };
  std::vector<Rec> recs;
  std::error_code ec;
  for (auto it = fs::directory_iterator(im.entries_dir, ec);
       !ec && it != fs::directory_iterator(); it.increment(ec)) {
    if (!it->is_regular_file(ec)) continue;
    if (it->path().extension() != ".man") continue;
    std::vector<uint8_t> buf;
    Entry e;
    bool ok = read_file(it->path(), &buf) && parse_entry(buf, &e);
    if (ok) {
      ok = e.checkpoint_pos > 0 &&
           e.checkpoint_pos == static_cast<int>(e.tokens.size());
    }
    if (ok) {
      const double age = file_age_s(it->path());
      if (cfg_.ttl_hours > 0 && age > cfg_.ttl_hours * 3600.0) {
        ok = false;  // expired
      }
    }
    if (ok) {
      std::error_code ec2;
      for (uint64_t bh : e.block_hashes) {
        const fs::path bp = im.blocks_dir / (hex16(bh) + ".bin");
        if (!fs::exists(bp, ec2)) {
          ok = false;
          break;
        }
      }
      if (ok) {
        std::error_code ec3;
        if (!fs::exists(im.checkpoints_dir / (hex16(e.checkpoint_hash) + ".bin"), ec3)) {
          ok = false;
        }
        for (const auto& c : e.earlier_checkpoints) {
          if (!ok) break;
          std::error_code ec4;
          if (!fs::exists(im.checkpoints_dir / (hex16(c.second) + ".bin"), ec4)) ok = false;
        }
      }
    }
    if (!ok) {
      std::error_code ec_rm;
      fs::remove(it->path(), ec_rm);
      continue;
    }
    Rec r;
    r.age = file_age_s(it->path());
    r.e = std::move(e);
    recs.push_back(std::move(r));
  }
  std::sort(recs.begin(), recs.end(), [](const Rec& a, const Rec& b) {
    if (a.e.saved_unix != b.e.saved_unix) return a.e.saved_unix < b.e.saved_unix;
    return a.age > b.age;
  });
  std::vector<Entry> out;
  out.reserve(recs.size());
  for (auto& r : recs) out.push_back(std::move(r.e));
  return out;
}

void DiskCache::maintain() {
  Impl& im = *impl_;
  flush();
  std::error_code ec;

  struct Rec {
    fs::path path;
    Entry e;
    size_t man_bytes = 0;
  };
  std::vector<Rec> live;
  for (auto it = fs::directory_iterator(im.entries_dir, ec);
       !ec && it != fs::directory_iterator(); it.increment(ec)) {
    if (!it->is_regular_file(ec)) continue;
    if (it->path().extension() != ".man") continue;
    std::vector<uint8_t> buf;
    Rec r;
    r.path = it->path();
    bool ok = read_file(it->path(), &buf) && parse_entry(buf, &r.e);
    if (ok) r.man_bytes = buf.size();
    if (ok && cfg_.ttl_hours > 0 && file_age_s(it->path()) > cfg_.ttl_hours * 3600.0) ok = false;
    if (ok) {
      std::error_code ec2;
      for (uint64_t bh : r.e.block_hashes) {
        if (!fs::exists(im.blocks_dir / (hex16(bh) + ".bin"), ec2)) {
          ok = false;
          break;
        }
      }
      if (ok && !fs::exists(im.checkpoints_dir / (hex16(r.e.checkpoint_hash) + ".bin"), ec2)) {
        ok = false;
      }
      for (const auto& c : r.e.earlier_checkpoints) {
        if (!ok) break;
        std::error_code ec4;
        if (!fs::exists(im.checkpoints_dir / (hex16(c.second) + ".bin"), ec4)) ok = false;
      }
    }
    if (!ok) {
      std::error_code ec_rm;
      const bool removed = fs::remove(r.path, ec_rm);
      if (!removed || ec_rm) {
        std::fprintf(stderr, "[diskcache] remove failed: %s (%s)\n", r.path.string().c_str(),
                     ec_rm.message().c_str());
      }
      continue;
    }
    live.push_back(std::move(r));
  }

  auto footprint = [&](const std::vector<Rec>& recs, std::unordered_set<uint64_t>* ref_blocks,
                       std::unordered_set<uint64_t>* ref_chks) -> size_t {
    ref_blocks->clear();
    ref_chks->clear();
    size_t total = 0;
    for (const auto& r : recs) {
      total += r.man_bytes;
      for (uint64_t bh : r.e.block_hashes) {
        if (ref_blocks->insert(bh).second) {
          std::error_code e2;
          const auto sz = fs::file_size(im.blocks_dir / (hex16(bh) + ".bin"), e2);
          if (!e2) total += static_cast<size_t>(sz);
        }
      }
      if (ref_chks->insert(r.e.checkpoint_hash).second) {
        std::error_code e2;
        const auto sz =
            fs::file_size(im.checkpoints_dir / (hex16(r.e.checkpoint_hash) + ".bin"), e2);
        if (!e2) total += static_cast<size_t>(sz);
      }
      for (const auto& c : r.e.earlier_checkpoints) {
        if (ref_chks->insert(c.second).second) {
          std::error_code e2;
          const auto sz = fs::file_size(im.checkpoints_dir / (hex16(c.second) + ".bin"), e2);
          if (!e2) total += static_cast<size_t>(sz);
        }
      }
    }
    return total;
  };

  std::unordered_set<uint64_t> ref_blocks, ref_chks;
  if (cfg_.max_gb > 0) {
    const size_t cap = static_cast<size_t>(cfg_.max_gb * 1024.0 * 1024.0 * 1024.0);
    size_t total = footprint(live, &ref_blocks, &ref_chks);
    // Drop oldest entries until the live footprint fits the cap.
    std::sort(live.begin(), live.end(), [](const Rec& a, const Rec& b) {
      return a.e.saved_unix < b.e.saved_unix;
    });
    size_t drop = 0;
    while (total > cap && drop < live.size()) {
      std::fprintf(stderr, "[diskcache] evict entry %s (over cap: %.1f MB > %.1f MB)\n",
                   hex16(live[drop].e.checkpoint_hash).c_str(),
                   static_cast<double>(total) / (1024.0 * 1024.0),
                   static_cast<double>(cap) / (1024.0 * 1024.0));
      std::error_code ec_rm;
      fs::remove(live[drop].path, ec_rm);
      ++drop;
      std::vector<Rec> remain(live.begin() + drop, live.end());
      total = footprint(remain, &ref_blocks, &ref_chks);
    }
    if (drop > 0) live.erase(live.begin(), live.begin() + drop);
  } else {
    footprint(live, &ref_blocks, &ref_chks);
  }

  // Remove orphan blocks / checkpoints and leftover tmp files.
  auto sweep = [&](const fs::path& d, const std::unordered_set<uint64_t>& keep,
                   std::unordered_set<uint64_t>* known) {
    known->clear();
    std::error_code e2;
    for (auto it = fs::directory_iterator(d, e2); !e2 && it != fs::directory_iterator();
         it.increment(e2)) {
      if (!it->is_regular_file(e2)) continue;
      const std::string name = it->path().filename().string();
      if (it->path().extension() == ".tmp") {
        std::error_code er;
        fs::remove(it->path(), er);
        continue;
      }
      if (it->path().extension() != ".bin") continue;
      uint64_t h = 0;
      if (!parse_hex16(name.substr(0, name.size() - 4), &h)) continue;
      if (keep.count(h)) {
        known->insert(h);
      } else {
        std::error_code er;
        const bool removed = fs::remove(it->path(), er);
        if (!removed || er) {
          std::fprintf(stderr, "[diskcache] sweep remove failed: %s (%s)\n",
                       it->path().string().c_str(), er.message().c_str());
        }
      }
    }
  };
  sweep(im.blocks_dir, ref_blocks, &im.known_blocks);
  sweep(im.checkpoints_dir, ref_chks, &im.known_checkpoints);
  std::fprintf(stderr, "[diskcache] maintain: %zu live entries, %zu blocks, %zu checkpoints%s\n",
               live.size(), ref_blocks.size(), ref_chks.size(),
               cfg_.ttl_hours > 0
                   ? (" ttl=" + std::to_string(cfg_.ttl_hours) + "h").c_str()
                   : " ttl=off");
}

}  // namespace coffin