// Coffin.cpp -- persistent prefix-cache store.
//
// Layout under <dir>:
//   blocks/<h16>.bin       raw canonical KV image of one physical block
//   checkpoints/<h16>.bin  serialized LinearStateSnapshot (GDN + PLE state)
//   entries/<h16>.man      manifest: prefix tokens + block hashes + checkpoint hash
//
// All names are FNV-1a-64 hashes of token ids (block: its `bs` tokens; entry /
// checkpoint: the whole prefix [0, P)). Writes go through a background thread
// (tmp file + atomic rename, FIFO order so an entry never precedes its files).
// Entries older than ttl_hours and files not referenced by any live entry are
// reclaimed by maintain(); the live footprint is capped at max_gb (oldest
// entries evicted first).
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "coffin/model_types.hpp"

namespace coffin {

struct DiskCacheConfig {
  std::string dir;
  double ttl_hours = 72.0;  // entries older than this are deleted (<=0: no expiry)
  double max_gb = 16.0;     // live footprint cap (<=0: unlimited)
  // Model + quantization + ABI identity (see engine build).  Mixed into every
  // block/checkpoint/entry hash so a directory shared across models, quant
  // modes or an ABI change can never load or overwrite foreign state.
  std::string fingerprint;
};

class DiskCache {
 public:
  struct Entry {
    std::vector<int64_t> tokens;         // prefix tokens [0, checkpoint_pos)
    int checkpoint_pos = 0;              // == tokens.size(), a multiple of block size
    uint64_t checkpoint_hash = 0;        // deepest checkpoint
    std::vector<uint64_t> block_hashes;  // one per block of [0, checkpoint_pos)
    int64_t saved_unix = 0;
    // Earlier checkpoints kept next to the deepest one (pos, hash), ascending.
    // A repeat of the exact prompt matches "prompt minus last token", whose
    // last usable checkpoint is one block below checkpoint_pos.
    std::vector<std::pair<int, uint64_t>> earlier_checkpoints;
  };

  explicit DiskCache(const DiskCacheConfig& cfg);
  ~DiskCache();  // flushes queued writes
  DiskCache(const DiskCache&) = delete;
  DiskCache& operator=(const DiskCache&) = delete;

  const DiskCacheConfig& config() const { return cfg_; }

  // FNV-1a 64 over the int32 token ids.
  static uint64_t hash_tokens(const int64_t* tokens, size_t n);
  // Same, with an extra 64-bit salt mixed before the token ids (0 = legacy hash).
  static uint64_t hash_tokens_salted(uint64_t salt, const int64_t* tokens, size_t n);
  // FNV-1a 64 over arbitrary bytes (used for the config fingerprint string).
  static uint64_t hash_bytes(const void* data, size_t n);
  // Hash of cfg_.fingerprint; 0 when unset (keeps standalone cache tests on
  // the legacy token-only hashes).
  uint64_t fingerprint_hash() const;
  // Token hash scoped to this cache's fingerprint.
  uint64_t hash_tokens_scoped(const int64_t* tokens, size_t n) const;

  // ---- writers: queue a copy for the background thread (FIFO ordered)
  bool has_block(uint64_t h) const;
  bool has_checkpoint(uint64_t h) const;
  void write_block(uint64_t h, const void* data, size_t bytes);
  void write_checkpoint(uint64_t h, const LinearStateSnapshot& snap);
  void write_entry(const Entry& e);
  void flush();  // block until all queued writes are on disk

  // ---- readers
  bool read_block(uint64_t h, void* dst, size_t bytes) const;
  bool read_checkpoint(uint64_t h, LinearStateSnapshot* out) const;
  bool read_entry(uint64_t h, Entry* out) const;
  // Complete, unexpired manifests sorted oldest first. Incomplete manifests
  // (missing block / checkpoint file) are deleted as a side effect.
  std::vector<Entry> scan_entries();

  // TTL expiry + orphan cleanup + footprint cap (oldest entries dropped first).
  void maintain();

 private:
  void enqueue(const std::string& dst_path, std::vector<uint8_t>&& data);

  DiskCacheConfig cfg_;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace coffin