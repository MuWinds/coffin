// Coffin.cpp -- persistent prefix cache (DiskCache) + engine persistence tests.
#include "test_util.hpp"

#include "coffin/disk_cache.hpp"
#include "coffin/engine.hpp"
#include "coffin/kv_cache.hpp"
#include "coffin/model.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <memory>
#include <string>
#include <thread>
#include <vector>

using namespace coffin;
using coffin::test::test_tmp_path;

namespace {

namespace fs = std::filesystem;

LinearStateSnapshot make_snap(float seed) {
  LinearStateSnapshot s;
  LinearLayerState a;
  a.layer = 1;
  a.conv = {seed, seed + 1.0f, seed + 2.0f};
  a.recurrent = {seed * 2.0f, seed * 3.0f};
  s.layers[1] = a;
  LinearLayerState p;
  p.layer = 1000001;
  p.conv = {seed};
  p.recurrent = {seed + 9.0f};
  s.layers[1000001] = p;
  return s;
}

// Engine-level fake: deterministic next token = (last + 1) mod vocab, plus a
// trivial exportable KV block image (32 bytes, per-block pattern).
class FakeKvModel : public Model {
 public:
  FakeKvModel() = default;
  std::string architecture() const override { return "fake"; }
  int vocab_size() const override { return 16; }
  int max_seq() const override { return 256; }
  int num_layers() const override { return 2; }
  bool supports_linear_states() const override { return true; }

  void enable_paging(int num_blocks, int block_size, int rows) override {
    pool_ = std::make_unique<PagedKVCache>(2, 1, 4, num_blocks, block_size, 256, rows);
  }
  PagedKVCache* paged_kv() override { return pool_.get(); }
  void reset() override {
    if (pool_) pool_->reset_row_table(0);
  }
  void reset_row(int row) override {
    if (pool_) pool_->reset_row_table(row);
  }
  std::vector<float> forward(const ForwardRequest& req) override {
    ++forward_calls;
    forward_tokens += static_cast<int>(req.tokens.size());
    history_.insert(history_.end(), req.tokens.begin(), req.tokens.end());
    std::vector<float> logits(16, -1e9f);
    logits[(history_.back() + 1) % 16] = 1.0f;
    return logits;
  }
  LinearStateSnapshot snapshot_linear_state(int /*row*/) override {
    return make_snap(1.0f);
  }
  void restore_linear_state(int /*row*/, const LinearStateSnapshot&) override {
    ++restore_calls;
  }
  std::size_t kv_block_bytes() const override { return 32; }
  bool export_kv_blocks(const std::vector<int>& blocks, void* dst) override {
    for (size_t i = 0; i < blocks.size(); ++i) {
      uint8_t* p = static_cast<uint8_t*>(dst) + i * 32;
      for (int k = 0; k < 32; ++k) p[k] = static_cast<uint8_t>((blocks[i] * 7 + k) & 0xff);
      ++exported_blocks;
    }
    return true;
  }
  bool import_kv_blocks(const std::vector<int>& blocks, const void* src) override {
    const uint8_t* s = static_cast<const uint8_t*>(src);
    for (size_t i = 0; i < blocks.size(); ++i) {
      const uint8_t* p = s + i * 32;
      for (int k = 0; k < 32; ++k) {
        if (p[k] != static_cast<uint8_t>((p[0] + k) & 0xff)) return false;
      }
      ++imported_blocks;
    }
    return true;
  }

  int forward_calls = 0;
  int forward_tokens = 0;
  int restore_calls = 0;
  int exported_blocks = 0;
  int imported_blocks = 0;

 private:
  std::unique_ptr<PagedKVCache> pool_;
  std::vector<int> history_;
};

EngineConfig disk_cfg(const std::string& dir) {
  EngineConfig cfg;
  cfg.max_seq = 256;
  cfg.block_size = 4;
  cfg.num_blocks = 8;
  cfg.prefix_cache = true;
  cfg.prefill_quantum = 64;
  cfg.max_num_batched_tokens = 64;
  cfg.snapshots = 8;
  cfg.snapshot_interval = 4;
  cfg.disk_cache_dir = dir;
  cfg.disk_cache_ttl_hours = 72.0;
  cfg.disk_cache_max_gb = 1.0;
  return cfg;
}

void rm_tree(const fs::path& p) {
  std::error_code ec;
  std::vector<fs::path> entries;
  for (auto it = fs::recursive_directory_iterator(p, ec);
       !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
    entries.push_back(it->path());
  }
  std::sort(entries.begin(), entries.end(), [](const fs::path& a, const fs::path& b) {
    return a.string().size() > b.string().size();
  });
  for (const auto& e : entries) {
    std::error_code e2;
    fs::remove(e, e2);
  }
  std::error_code e3;
  fs::remove(p, e3);
}

size_t dir_file_count(const fs::path& p) {
  std::error_code ec;
  size_t n = 0;
  for (auto it = fs::directory_iterator(p, ec); !ec && it != fs::directory_iterator();
       it.increment(ec)) {
    ++n;
  }
  return n;
}

}  // namespace

TEST(diskcache_roundtrip_and_ttl) {
  const fs::path dir = test_tmp_path("diskcache_roundtrip");
  rm_tree(dir);
  {
    DiskCacheConfig dc;
    dc.dir = dir.string();
    dc.ttl_hours = 72.0;
    dc.max_gb = 0.0;  // unlimited
    DiskCache cache(dc);
    std::vector<uint8_t> blob(100);
    for (int i = 0; i < 100; ++i) blob[i] = static_cast<uint8_t>(i * 3 + 1);
    const uint64_t bh = 0x1234abcdULL;
    const uint64_t ch = 0xfeedfaceULL;
    cache.write_block(bh, blob.data(), blob.size());
    cache.write_checkpoint(ch, make_snap(4.0f));
    DiskCache::Entry e;
    e.tokens = {1, 2, 3, 4};
    e.checkpoint_pos = 4;
    e.checkpoint_hash = ch;
    e.block_hashes = {bh};
    e.saved_unix = 1000;
    cache.write_entry(e);
    cache.flush();
    CHECK(cache.has_block(bh));
    CHECK(cache.has_checkpoint(ch));

    auto entries = cache.scan_entries();
    CHECK_EQ(entries.size(), size_t(1));
    CHECK_EQ(entries[0].checkpoint_pos, 4);
    CHECK_EQ(entries[0].block_hashes.size(), size_t(1));
    CHECK_EQ(entries[0].block_hashes[0], bh);
    std::vector<uint8_t> out(100, 0);
    CHECK(cache.read_block(bh, out.data(), out.size()));
    CHECK(out == blob);
    CHECK(!cache.read_block(bh, out.data(), 50));  // size mismatch rejected
    LinearStateSnapshot snap;
    CHECK(cache.read_checkpoint(ch, &snap));
    CHECK_EQ(snap.layers.size(), size_t(2));
    CHECK_EQ(snap.layers.at(1).conv.size(), size_t(3));
    CHECK_NEAR(snap.layers.at(1).conv[2], 6.0f, 0.0);
    CHECK_NEAR(snap.layers.at(1000001).recurrent[0], 13.0f, 0.0);
  }
  // Reopen: entries survive the restart; simulate expiry with a tiny TTL.
  {
    DiskCacheConfig dc;
    dc.dir = dir.string();
    dc.ttl_hours = 1e-6;  // ~3.6 ms
    dc.max_gb = 0.0;
    DiskCache cache(dc);
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    CHECK(cache.scan_entries().empty());
    cache.maintain();
    CHECK_EQ(dir_file_count(dir / "entries"), size_t(0));
    CHECK_EQ(dir_file_count(dir / "blocks"), size_t(0));
    CHECK_EQ(dir_file_count(dir / "checkpoints"), size_t(0));
  }
  rm_tree(dir);
}

TEST(diskcache_size_cap_evicts_oldest) {
  const fs::path dir = test_tmp_path("diskcache_cap");
  rm_tree(dir);
  DiskCacheConfig dc;
  dc.dir = dir.string();
  dc.ttl_hours = 72.0;
  dc.max_gb = 1.0;  // 1 GiB: no eviction yet
  {
    DiskCache cache(dc);
    std::vector<uint8_t> blob(4096, 0x11);
    // entry A (older, saved_unix=100) owns block 1; entry B (newer, 200) owns block 2.
    cache.write_block(11, blob.data(), blob.size());
    cache.write_block(22, blob.data(), blob.size());
    cache.write_checkpoint(111, make_snap(1.0f));
    cache.write_checkpoint(222, make_snap(2.0f));
    for (int i = 0; i < 2; ++i) {
      DiskCache::Entry e;
      e.tokens = {1, 2, 3, 4};
      e.checkpoint_pos = 4;
      e.checkpoint_hash = i == 0 ? 111 : 222;
      e.block_hashes = {i == 0 ? 11 : 22};
      e.saved_unix = i == 0 ? 100 : 200;
      cache.write_entry(e);
    }
    cache.flush();
    CHECK_EQ(cache.scan_entries().size(), size_t(2));
  }
  // Cap that fits exactly one entry (~4.2 KB): maintain() must evict the OLDEST
  // entry (111 / block 11) and its exclusive files, keeping the newer one.
  dc.max_gb = 6000.0 / (1024.0 * 1024.0 * 1024.0);
  {
    DiskCache cache(dc);
    cache.maintain();
    auto entries = cache.scan_entries();
    CHECK_EQ(entries.size(), size_t(1));
    CHECK_EQ(entries[0].checkpoint_hash, uint64_t(222));
    CHECK(fs::exists(dir / "blocks" / "0000000000000016.bin"));  // 22
    CHECK(!fs::exists(dir / "blocks" / "000000000000000b.bin"));  // 11 evicted
    CHECK(fs::exists(dir / "checkpoints" / "00000000000000de.bin"));  // 222
    CHECK(!fs::exists(dir / "checkpoints" / "000000000000006f.bin"));  // 111 evicted
  }
  rm_tree(dir);
}

TEST(engine_disk_cache_persists_across_restart) {
  const fs::path dir = test_tmp_path("engine_disk_cache");
  rm_tree(dir);
  const std::vector<int> prompt = {5, 7, 2, 9, 4, 11, 6, 1, 8, 3, 10, 2};
  SamplingParams p;
  p.temperature = 0.0;
  p.max_tokens = 4;

  std::vector<int> out1;
  int first_tokens = 0;
  {
    auto model = std::make_unique<FakeKvModel>();
    FakeKvModel* raw = model.get();
    LLMEngine engine(disk_cfg(dir.string()), std::move(model));
    engine.build();
    out1 = engine.generate(prompt, p);
    CHECK_EQ(raw->exported_blocks, 3);  // P=12 -> 3 blocks of 4 tokens
    first_tokens = raw->forward_tokens;
    engine.clear_prefix_cache();  // memory only; disk untouched
  }
  // Fresh engine on the same dir: entries reload, KV blocks imported, prompt hits.
  {
    auto model = std::make_unique<FakeKvModel>();
    FakeKvModel* raw = model.get();
    LLMEngine engine(disk_cfg(dir.string()), std::move(model));
    engine.build();
    CHECK_EQ(raw->imported_blocks, 3);
    auto out2 = engine.generate(prompt, p);
    CHECK(out2 == out1);
    CHECK(raw->restore_calls >= 1);
    CHECK_EQ(engine.stats().last_matched, 8);  // prompt minus last token: 2 full blocks
    CHECK(raw->forward_tokens < first_tokens);
  }
  rm_tree(dir);
}

TEST(engine_disk_cache_disabled_without_export) {
  // A model with kv_block_bytes() == 0 must silently disable the disk cache.
  struct NoExportModel : FakeKvModel {
    std::size_t kv_block_bytes() const override { return 0; }
  };
  const fs::path dir = test_tmp_path("engine_disk_cache_noexport");
  rm_tree(dir);
  auto model = std::make_unique<NoExportModel>();
  LLMEngine engine(disk_cfg(dir.string()), std::move(model));
  engine.build();
  SamplingParams p;
  p.temperature = 0.0;
  p.max_tokens = 2;
  engine.generate({5, 7, 2, 9, 4, 11, 6, 1, 8, 3, 10, 2}, p);
  CHECK_EQ(dir_file_count(dir / "entries"), size_t(0));
  CHECK_EQ(dir_file_count(dir / "blocks"), size_t(0));
  CHECK_EQ(dir_file_count(dir / "checkpoints"), size_t(0));
  rm_tree(dir);
}

TEST(diskcache_fingerprint_scopes_all_hashes) {
  const int64_t tokens[] = {1, 2, 3, 4};
  DiskCacheConfig a;
  a.dir = test_tmp_path("fingerprint_scope_a").string();
  a.fingerprint = "model=A|quant=0";
  DiskCacheConfig b = a;
  b.dir = test_tmp_path("fingerprint_scope_b").string();
  b.fingerprint = "model=B|quant=0";
  DiskCacheConfig c = a;
  c.fingerprint = "model=A|quant=1";

  // Legacy static hash is unchanged when no fingerprint is set.
  CHECK_EQ(DiskCache::hash_tokens(tokens, 4),
           DiskCache::hash_tokens_salted(0, tokens, 4));
  DiskCache ca(a), cb(b), cc(c);
  CHECK(ca.fingerprint_hash() != cb.fingerprint_hash());
  CHECK(ca.hash_tokens_scoped(tokens, 4) != cb.hash_tokens_scoped(tokens, 4));
  CHECK(ca.hash_tokens_scoped(tokens, 4) != cc.hash_tokens_scoped(tokens, 4));
  CHECK(ca.hash_tokens_scoped(tokens, 4) != DiskCache::hash_tokens(tokens, 4));

  // Persisted entry written under fingerprint A is not loaded under a
  // different model architecture (same shared directory).
  struct OtherArchModel : FakeKvModel {
    std::string architecture() const override { return "fake-other"; }
  };
  auto model_a = std::make_unique<FakeKvModel>();
  LLMEngine ea(disk_cfg(a.dir), std::move(model_a));
  ea.build();
  SamplingParams p;
  p.temperature = 0.0;
  p.max_tokens = 2;
  const std::vector<int> prompt = {5, 7, 2, 9, 4, 11, 6, 1, 8, 3, 10, 2};
  ea.generate(prompt, p);

  auto model_b = std::make_unique<OtherArchModel>();
  OtherArchModel* raw_b = model_b.get();
  LLMEngine eb(disk_cfg(a.dir), std::move(model_b));
  eb.build();
  CHECK_EQ(raw_b->imported_blocks, 0);
  rm_tree(a.dir);
}