// @file mossimage_corex.cpp
// @brief MOSS-Image 天数智芯 BI-V100 CoreX GPU 全显存驻留高速推理执行器。
//
// 核心优化：
//   * 双缓冲 pinned host 内存 + 顺序 pread 流式装载原始 BF16/F32 safetensors，
//     零宿主 FP32 解压；embed_tokens 保留在宿主按 token 切片上传（省 1.9 GiB 显存）。
//   * 256 B 对齐 Slab Arena 精确分配显存，消除 2 的幂取整浪费（三块常驻 ~23.2 GiB）。
//   * DiT 主块权重合并 QKV 并按 BI-V100 实测最优间距补齐：
//     qkv/o/ug 用 ld+32 (52.2-56.9 TF)，ffn_down (K=8192) 用 ld+96 (+9.2% vs ld+32)。
//     可选 COFFIN_MOSS_DOWN_I8=1 走 INT8 NN + ldc+32 chord routing (47.0-57.5 TOPS)。
//   * 零 sP 共享内存 + 64-lane shfl 转置 bf16 FlashAttention (S=4124: 6.486 ms / 32.2 TF)。
//   * 64-lane shfl 无屏障 qkv_norm_rope、rms_modulate、res_rms_modulate、situ_fused。
//   * PreparedContext 复用 RoPE/TextBlock/时间调制，8 对齐残差流，采样循环零宿主同步。
//   * VAE 走设备侧 denorm+unpatch + im2col9 + BF16/F32 Tensor Core GEMM。
//
// 硬件硬约束：禁用 CUDA graph，禁用 cp.async，禁用 cudaMallocAsync。

#include "coffin/backend_accel.hpp"
#include "coffin/json.hpp"
#include "coffin/mossimage_scheduler.hpp"
#include "coffin/tensor.hpp"

#ifdef COFFIN_HAVE_COREX

#include "coffin/corex/corex_abi.h"
#include "coffin/corex/corex_runtime.h"

#include <dlfcn.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace coffin {
namespace {

using namespace corex;
using Clock = std::chrono::steady_clock;

inline double elapsed_s(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

inline int pad8(int n) { return (n + 7) & ~7; }
inline int pad_ld_qkv(int k) { return (k % 128 == 0) ? (k + 32) : k; }
inline int pad_ld_down(int k, int extra) { return (k % 128 == 0) ? (k + extra) : k; }

bool env_bool(const char* name, bool def) {
  const char* v = std::getenv(name);
  if (!v || !*v) return def;
  return (*v != '0' && *v != 'n' && *v != 'N' && *v != 'f' && *v != 'F');
}

int env_int(const char* name, int def) {
  const char* v = std::getenv(name);
  if (!v || !*v) return def;
  return std::atoi(v);
}

inline uint16_t f32_to_bf16_rn(float x) {
  uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  if (((u >> 23) & 0xFFu) == 0xFFu) {
    u = (u & 0x80000000u) | 0x7F800000u;
  } else {
    u += 0x7FFFu + ((u >> 16) & 1u);
  }
  return static_cast<uint16_t>(u >> 16);
}

inline float bf16_to_f32(uint16_t b) {
  uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

inline float f16_to_f32(uint16_t h) {
  uint32_t s = (h >> 15) & 1u;
  uint32_t e = (h >> 10) & 31u;
  uint32_t m = h & 1023u;
  uint32_t u = 0;
  if (e == 0) {
    if (m == 0) { u = s << 31; }
    else {
      float f = std::ldexp(static_cast<float>(m), -24);
      return s ? -f : f;
    }
  } else if (e == 31) {
    u = (s << 31) | 0x7F800000u | (m << 13);
  } else {
    u = (s << 31) | ((e + 112) << 23) | (m << 13);
  }
  float f = 0.0f;
  std::memcpy(&f, &u, 4);
  return f;
}

struct CxErr {
  char buf[512];
  void check(int rc, const char* what) {
    if (rc != 0) throw CxError(std::string(what) + ": " + buf + " (rc=" + std::to_string(rc) + ")");
  }
};

struct PinnedBuf {
  void* ptr = nullptr;
  size_t bytes = 0;
  PinnedBuf() = default;
  explicit PinnedBuf(size_t n) { ensure(n); }
  ~PinnedBuf() { release(); }
  PinnedBuf(const PinnedBuf&) = delete;
  PinnedBuf& operator=(const PinnedBuf&) = delete;
  void ensure(size_t n) {
    if (n <= bytes) return;
    release();
    size_t cap = std::max<size_t>(n, 16ull << 20);
    checkCx(detail::cudaMallocHost(&ptr, cap), "cudaMallocHost");
    bytes = cap;
  }
  void release() {
    if (ptr) { detail::cudaFreeHost(ptr); ptr = nullptr; bytes = 0; }
  }
};

// 256-byte aligned best-fit slab arena (near-zero waste across hundreds of tensors).
class DeviceArena {
 public:
  explicit DeviceArena(size_t slab_bytes = 256ull << 20) : slab_bytes_(slab_bytes) {}
  ~DeviceArena() { reset(); }
  DeviceArena(const DeviceArena&) = delete;
  DeviceArena& operator=(const DeviceArena&) = delete;

  void* alloc(size_t bytes) {
    if (bytes == 0) return nullptr;
    size_t aligned = (bytes + 255ull) & ~255ull;
    int best = -1;
    size_t best_rem = static_cast<size_t>(-1);
    for (int i = 0; i < static_cast<int>(slabs_.size()); ++i) {
      if (slabs_[i].cap - slabs_[i].off >= aligned) {
        size_t rem = slabs_[i].cap - slabs_[i].off - aligned;
        if (rem < best_rem) { best_rem = rem; best = i; }
      }
    }
    if (best < 0) {
      size_t cap = std::max(slab_bytes_, aligned);
      void* p = nullptr;
      int rc = detail::cudaMalloc(&p, cap);
      if (rc != 0 && cap > aligned) {
        // 显存紧张时退回按实际张量大小精确申请。
        cap = (aligned + (2ull << 20) - 1ull) & ~((2ull << 20) - 1ull);
        rc = detail::cudaMalloc(&p, cap);
      }
      if (rc != 0) {
        size_t free_b = 0, tot_b = 0;
        detail::cudaMemGetInfo(&free_b, &tot_b);
        throw CxError("DeviceArena cudaMalloc(" + std::to_string(cap / (1024 * 1024)) +
                      " MiB) failed, used=" + std::to_string(total_used_ / (1024 * 1024)) +
                      " alloc=" + std::to_string(alloc_bytes() / (1024 * 1024)) +
                      " free=" + std::to_string(free_b / (1024 * 1024)) +
                      " tot=" + std::to_string(tot_b / (1024 * 1024)));
      }
      slabs_.push_back({p, cap, 0});
      best = static_cast<int>(slabs_.size()) - 1;
    }
    Slab& s = slabs_[best];
    void* ret = static_cast<char*>(s.ptr) + s.off;
    s.off += aligned;
    total_used_ += aligned;
    return ret;
  }

  void* alloc_zero(size_t bytes, CXstream st) {
    void* p = alloc(bytes);
    if (p) checkCx(detail::cudaMemsetAsync(p, 0, bytes, st), "cudaMemsetAsync");
    return p;
  }

  void reset() {
    for (auto& s : slabs_) detail::cudaFree(s.ptr);
    slabs_.clear();
    total_used_ = 0;
  }

  size_t used_bytes() const { return total_used_; }
  size_t alloc_bytes() const {
    size_t sum = 0; for (auto& s : slabs_) sum += s.cap; return sum;
  }

 private:
  struct Slab { void* ptr; size_t cap; size_t off; };
  size_t slab_bytes_;
  std::vector<Slab> slabs_;
  size_t total_used_ = 0;
};

// Dynamic libcublas loader supporting BF16, F32, and INT8 NN chord routing.
class MossCublas {
 public:
  static constexpr int OP_N = 0, OP_T = 1;
  static constexpr int R_32F = 0, R_16F = 2, R_8I = 3, R_32I = 10, R_16BF = 14;
  static constexpr int COMP_32F = 0, COMP_32I = 10;
  static constexpr int ALGO_DEF = -1;

  MossCublas() { load(); }
  ~MossCublas() {
    if (h_ && ds_) ds_(h_);
    if (lib_) dlclose(lib_);
  }
  MossCublas(const MossCublas&) = delete;
  MossCublas& operator=(const MossCublas&) = delete;

  void bf16_nk(const void* x, const void* w, void* y,
               int M, int N, int K, int ldx, int ldw, int ldy,
               bool out_f32, CXstream st) {
    if (!ok_) throw CxError("MossCublas not loaded");
    if (ss_(h_, st) != 0) throw CxError("cublasSetStream failed");
    const float a = 1.0f, b = 0.0f;
    int rc = gx_(h_, OP_T, OP_N, N, M, K, &a,
                 w, R_16BF, ldw, x, R_16BF, ldx,
                 &b, y, out_f32 ? R_32F : R_16BF, ldy,
                 COMP_32F, ALGO_DEF);
    if (rc != 0) throw CxError("cublas bf16_nk failed rc=" + std::to_string(rc));
  }

  void f32_nk(const void* x, const void* w, void* y,
              int M, int N, int K, int ldx, int ldw, int ldy, CXstream st) {
    if (!ok_) throw CxError("MossCublas not loaded");
    if (ss_(h_, st) != 0) throw CxError("cublasSetStream failed");
    const float a = 1.0f, b = 0.0f;
    int rc = gx_(h_, OP_T, OP_N, N, M, K, &a,
                 w, R_32F, ldw, x, R_32F, ldx,
                 &b, y, R_32F, ldy, COMP_32F, ALGO_DEF);
    if (rc != 0) throw CxError("cublas f32_nk failed rc=" + std::to_string(rc));
  }

  // Row-major C[M, N] = A[M, K] @ B[K, N] -> col-major C^T[N, M] = B^T[N, K] @ A^T[K, M]
  void f32_nn(const void* A, const void* B, void* C,
              int M, int N, int K, int lda, int ldb, int ldc, CXstream st) {
    if (!ok_) throw CxError("MossCublas not loaded");
    if (ss_(h_, st) != 0) throw CxError("cublasSetStream failed");
    const float a = 1.0f, b = 0.0f;
    int rc = gx_(h_, OP_N, OP_N, N, M, K, &a,
                 B, R_32F, ldb, A, R_32F, lda,
                 &b, C, R_32F, ldc, COMP_32F, ALGO_DEF);
    if (rc != 0) throw CxError("cublas f32_nn failed rc=" + std::to_string(rc));
  }

  // INT8 NN chord routing: C_i32[M, ldc] = X_mk[M, K] @ W_kn[K, N]
  void i8_nn(const void* x_mk, const void* w_kn, void* c_i32,
             int M, int N, int K, int ldx, int ldc, CXstream st) {
    if (!ok_) throw CxError("MossCublas not loaded");
    if (ss_(h_, st) != 0) throw CxError("cublasSetStream failed");
    const int32_t a = 1, b = 0;
    int rc = gx_(h_, OP_N, OP_N, N, M, K, &a,
                 w_kn, R_8I, N, x_mk, R_8I, ldx,
                 &b, c_i32, R_32I, ldc, COMP_32I, ALGO_DEF);
    if (rc != 0) throw CxError("cublas i8_nn failed rc=" + std::to_string(rc));
  }

 private:
  using CrFn = int(*)(void**);
  using DsFn = int(*)(void*);
  using SsFn = int(*)(void*, void*);
  using GxFn = int(*)(void*, int, int, int, int, int, const void*,
                      const void*, int, int, const void*, int, int,
                      const void*, void*, int, int, int, int);
  void* lib_ = nullptr;
  void* h_ = nullptr;
  DsFn ds_ = nullptr;
  SsFn ss_ = nullptr;
  GxFn gx_ = nullptr;
  bool ok_ = false;

  void load() {
    std::vector<std::string> cands;
    if (const char* p = std::getenv("COFFIN_CUBLAS"); p && *p) cands.emplace_back(p);
    cands.emplace_back("libcublas.so.10");
    cands.emplace_back("/usr/local/corex/lib64/libcublas.so.10");
    cands.emplace_back("/usr/local/corex/lib/libcublas.so.10");
    cands.emplace_back("libcublas.so");
    for (const auto& c : cands) {
      void* l = dlopen(c.c_str(), RTLD_LAZY | RTLD_LOCAL);
      if (!l) continue;
      auto cr = reinterpret_cast<CrFn>(dlsym(l, "cublasCreate_v2"));
      auto ds = reinterpret_cast<DsFn>(dlsym(l, "cublasDestroy_v2"));
      auto ss = reinterpret_cast<SsFn>(dlsym(l, "cublasSetStream_v2"));
      auto gx = reinterpret_cast<GxFn>(dlsym(l, "cublasGemmEx"));
      if (!cr || !ds || !ss || !gx) { dlclose(l); continue; }
      void* handle = nullptr;
      if (cr(&handle) != 0 || !handle) { dlclose(l); continue; }
      lib_ = l; h_ = handle; ds_ = ds; ss_ = ss; gx_ = gx; ok_ = true;
      return;
    }
    throw CxError("failed to load libcublas");
  }
};

struct ShardEntry {
  int fd = -1;
  std::string path;
  uint64_t offset = 0;
  std::vector<int64_t> shape;
  std::string dtype;
  size_t nbytes = 0;
};

static size_t dt_itemsize(const std::string& dt) {
  if (dt == "BF16" || dt == "F16" || dt == "I16" || dt == "U16") return 2;
  if (dt == "F32" || dt == "I32" || dt == "U32") return 4;
  if (dt == "I64" || dt == "U64" || dt == "F64") return 8;
  return 1;
}

// Raw safetensors reader with persistent fds and POSIX pread (zero FP32 bloat).
class RawShards {
 public:
  explicit RawShards(const std::string& dir) {
    namespace fs = std::filesystem;
    std::vector<fs::path> files;
    for (const auto& e : fs::directory_iterator(dir)) {
      if (e.is_regular_file() && e.path().extension() == ".safetensors")
        files.push_back(e.path());
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) throw std::runtime_error("RawShards: no safetensors in " + dir);
    for (const auto& fp : files) {
      std::string ps = fp.string();
      int fd = ::open(ps.c_str(), O_RDONLY);
      if (fd < 0) throw std::runtime_error("RawShards: open failed " + ps);
      fds_.push_back(fd);
      uint64_t hdr_len = 0;
      if (::pread(fd, &hdr_len, 8, 0) != 8) throw std::runtime_error("RawShards: short header len");
      std::string hdr(hdr_len, '\0');
      size_t got = 0;
      while (got < hdr_len) {
        ssize_t n = ::pread(fd, hdr.data() + got, hdr_len - got, 8 + got);
        if (n <= 0) throw std::runtime_error("RawShards: short header");
        got += static_cast<size_t>(n);
      }
      Json j = Json::parse(hdr);
      uint64_t base = 8 + hdr_len;
      for (const auto& kv : j.members()) {
        if (kv.first == "__metadata__") continue;
        const Json& meta = kv.second;
        ShardEntry se;
        se.fd = fd;
        se.path = ps;
        se.dtype = meta.get_string("dtype", "");
        const auto& offs = meta["data_offsets"].items();
        uint64_t o0 = static_cast<uint64_t>(offs[0].as_int64());
        uint64_t o1 = static_cast<uint64_t>(offs[1].as_int64());
        if (o1 < o0) throw std::runtime_error("RawShards: invalid data_offsets for " + kv.first);
        se.offset = base + o0;
        se.nbytes = static_cast<size_t>(o1 - o0);
        for (const auto& d : meta["shape"].items()) se.shape.push_back(d.as_int64());
        entries_[kv.first] = std::move(se);
      }
    }
  }
  ~RawShards() {
    for (int fd : fds_) if (fd >= 0) ::close(fd);
  }
  RawShards(const RawShards&) = delete;
  RawShards& operator=(const RawShards&) = delete;

  bool has(const std::string& name) const { return entries_.count(name) != 0; }
  const ShardEntry& get(const std::string& name) const {
    auto it = entries_.find(name);
    if (it == entries_.end()) throw std::runtime_error("RawShards: missing key " + name);
    return it->second;
  }

  static void pread_exact(int fd, void* dst, size_t nbytes, uint64_t off) {
    size_t done = 0;
    char* p = static_cast<char*>(dst);
    while (done < nbytes) {
      ssize_t n = ::pread(fd, p + done, nbytes - done, static_cast<off_t>(off + done));
      if (n <= 0) throw std::runtime_error("RawShards: short pread");
      done += static_cast<size_t>(n);
    }
  }

  std::vector<uint8_t> read_raw(const std::string& name) const {
    const ShardEntry& se = get(name);
    std::vector<uint8_t> buf(se.nbytes);
    pread_exact(se.fd, buf.data(), se.nbytes, se.offset);
    return buf;
  }

  void read_into(const std::string& name, void* dst) const {
    const ShardEntry& se = get(name);
    pread_exact(se.fd, dst, se.nbytes, se.offset);
  }

  std::vector<float> read_f32(const std::string& name) const {
    const ShardEntry& se = get(name);
    std::vector<uint8_t> raw(se.nbytes);
    pread_exact(se.fd, raw.data(), se.nbytes, se.offset);
    size_t n = se.nbytes / dt_itemsize(se.dtype);
    std::vector<float> out(n);
    if (se.dtype == "F32") {
      std::memcpy(out.data(), raw.data(), n * 4);
    } else if (se.dtype == "BF16") {
      const auto* p = reinterpret_cast<const uint16_t*>(raw.data());
      for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]);
    } else if (se.dtype == "F16") {
      const auto* p = reinterpret_cast<const uint16_t*>(raw.data());
      for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32(p[i]);
    } else {
      throw std::runtime_error("RawShards: unsupported dtype " + se.dtype + " for " + name);
    }
    return out;
  }

  std::vector<uint16_t> read_bf16(const std::string& name) const {
    const ShardEntry& se = get(name);
    std::vector<uint8_t> raw(se.nbytes);
    pread_exact(se.fd, raw.data(), se.nbytes, se.offset);
    size_t n = se.nbytes / dt_itemsize(se.dtype);
    std::vector<uint16_t> out(n);
    if (se.dtype == "BF16") {
      std::memcpy(out.data(), raw.data(), n * 2);
    } else if (se.dtype == "F32") {
      const auto* p = reinterpret_cast<const float*>(raw.data());
      for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16_rn(p[i]);
    } else if (se.dtype == "F16") {
      const auto* p = reinterpret_cast<const uint16_t*>(raw.data());
      for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16_rn(f16_to_f32(p[i]));
    } else {
      throw std::runtime_error("RawShards: unsupported dtype " + se.dtype + " for " + name);
    }
    return out;
  }

  void read_embed_rows_bf16(const std::string& name, const std::vector<int>& ids,
                            int hidden, std::vector<uint16_t>& out) const {
    const ShardEntry& se = get(name);
    size_t row_bytes = static_cast<size_t>(hidden) * dt_itemsize(se.dtype);
    out.resize(ids.size() * static_cast<size_t>(hidden));
    if (se.dtype == "BF16") {
      for (size_t i = 0; i < ids.size(); ++i) {
        pread_exact(se.fd, out.data() + i * hidden, row_bytes,
                    se.offset + static_cast<uint64_t>(ids[i]) * row_bytes);
      }
    } else {
      std::vector<uint8_t> tmp(row_bytes);
      for (size_t i = 0; i < ids.size(); ++i) {
        pread_exact(se.fd, tmp.data(), row_bytes,
                    se.offset + static_cast<uint64_t>(ids[i]) * row_bytes);
        if (se.dtype == "F32") {
          const auto* p = reinterpret_cast<const float*>(tmp.data());
          for (int j = 0; j < hidden; ++j) out[i * hidden + j] = f32_to_bf16_rn(p[j]);
        } else {
          const auto* p = reinterpret_cast<const uint16_t*>(tmp.data());
          for (int j = 0; j < hidden; ++j) out[i * hidden + j] = f32_to_bf16_rn(f16_to_f32(p[j]));
        }
      }
    }
  }

 private:
  std::vector<int> fds_;
  std::unordered_map<std::string, ShardEntry> entries_;
};

static Json load_json_file(const std::string& p) { return Json::parse_file(p); }

// Helper to stream a batch of weight load tasks using double-buffered pinned host memory.
struct LoadTask {
  std::string order_path;
  uint64_t order_off = 0;
  size_t nbytes = 0;
  std::function<void(void*)> fill;
  std::function<void(void* dev_raw, size_t nbytes)> post;
  void* direct_dst = nullptr;
};

static void run_stream_tasks(std::vector<LoadTask>& tasks, CXstream st, PinnedBuf& hb0,
                             PinnedBuf& hb1, CxDeviceBuffer& dev_stage) {
  if (tasks.empty()) return;
  std::sort(tasks.begin(), tasks.end(), [](const LoadTask& a, const LoadTask& b) {
    if (a.order_path != b.order_path) return a.order_path < b.order_path;
    return a.order_off < b.order_off;
  });
  size_t max_nb = 0;
  bool need_stage = false;
  for (auto& t : tasks) {
    max_nb = std::max(max_nb, t.nbytes);
    if (t.post) need_stage = true;
  }
  hb0.ensure(std::max<size_t>(max_nb, 256));
  hb1.ensure(std::max<size_t>(max_nb, 256));
  if (need_stage && dev_stage.bytes() < max_nb) dev_stage = CxDeviceBuffer(max_nb);
  PinnedBuf* bufs[2] = {&hb0, &hb1};

  CXevent ev[2] = {nullptr, nullptr};
  bool ev_armed[2] = {false, false};
  checkCx(detail::cudaEventCreate(&ev[0]), "ev0");
  checkCx(detail::cudaEventCreate(&ev[1]), "ev1");
  std::future<void> fut = std::async(std::launch::async, [&]() {
    tasks[0].fill(bufs[0]->ptr);
  });
  for (size_t i = 0; i < tasks.size(); ++i) {
    int cur = static_cast<int>(i & 1);
    fut.get();
    if (i + 1 < tasks.size()) {
      int nxt = 1 - cur;
      // 等上一次读取 bufs[nxt] 的异步 H2D DMA 完成，避免后台线程覆盖在飞数据。
      if (ev_armed[nxt]) {
        checkCx(detail::cudaEventSynchronize(ev[nxt]), "ev sync");
        ev_armed[nxt] = false;
      }
      fut = std::async(std::launch::async, [&, i, nxt]() {
        tasks[i + 1].fill(bufs[nxt]->ptr);
      });
    }
    auto& t = tasks[i];
    if (t.post) {
      checkCx(detail::cudaMemcpyAsync(dev_stage.ptr(), bufs[cur]->ptr, t.nbytes,
                                      CX_MEMCPY_HOST_TO_DEVICE, st), "stream H2D stage");
      checkCx(detail::cudaEventRecord(ev[cur], st), "ev rec stage");
      ev_armed[cur] = true;
      t.post(dev_stage.ptr(), t.nbytes);
    } else if (t.direct_dst) {
      checkCx(detail::cudaMemcpyAsync(t.direct_dst, bufs[cur]->ptr, t.nbytes,
                                      CX_MEMCPY_HOST_TO_DEVICE, st), "stream H2D direct");
      checkCx(detail::cudaEventRecord(ev[cur], st), "ev rec direct");
      ev_armed[cur] = true;
    }
  }
  checkCx(detail::cudaStreamSynchronize(st), "stream_tasks sync");
  detail::cudaEventDestroy(ev[0]);
  detail::cudaEventDestroy(ev[1]);
}

// Helper: compute padded upload
static void* upload_vec(DeviceArena& arena, const void* src, size_t bytes, CXstream st, PinnedBuf& stage) {
  void* dst = arena.alloc(bytes);
  stage.ensure(bytes);
  std::memcpy(stage.ptr, src, bytes);
  checkCx(detail::cudaMemcpyAsync(dst, stage.ptr, bytes, CX_MEMCPY_HOST_TO_DEVICE, st), "upload_vec");
  checkCx(detail::cudaStreamSynchronize(st), "upload_vec sync");
  return dst;
}

// ---- Weight structs -------------------------------------------------------

struct TextLayerGpu {
  bool linear = false;
  void *ln1 = nullptr, *ln2 = nullptr;
  // linear
  void *qkv = nullptr, *z = nullptr, *b = nullptr, *a = nullptr, *taps = nullptr;
  void *A_log = nullptr, *dt_bias = nullptr, *gnorm = nullptr, *lin_o = nullptr;
  // full
  void *q = nullptr, *gate = nullptr, *k = nullptr, *v = nullptr, *o = nullptr;
  void *qnorm = nullptr, *knorm = nullptr;
  // mlp
  void *mg = nullptr, *mu = nullptr, *md = nullptr;
};

struct TextTowerGpu {
  int hidden = 0, nh = 0, nkv = 0, hd = 0, nk = 0, nv = 0, dk = 0, dv = 0;
  int rot = 0, inter = 0;
  double theta = 10000.0, eps = 1e-6;
  void* final_gain = nullptr;
  std::unique_ptr<RawShards> embed_sh;
  std::vector<TextLayerGpu> layers;
  DeviceArena arena;
  bool loaded = false;
  void reset() { layers.clear(); final_gain = nullptr; embed_sh.reset(); arena.reset(); loaded = false; }
};

struct DitTBlockGpu {
  void *q = nullptr, *qb = nullptr, *k = nullptr, *kb = nullptr, *v = nullptr, *vb = nullptr;
  void *norm1 = nullptr, *norm2 = nullptr, *q_norm = nullptr, *k_norm = nullptr;
  void *proj = nullptr, *projb = nullptr;
  void *fg = nullptr, *fgb = nullptr, *fu = nullptr, *fub = nullptr, *fd = nullptr, *fdb = nullptr;
};

struct DitLayerGpu {
  void *norm1 = nullptr, *norm2 = nullptr, *q_norm = nullptr, *k_norm = nullptr;
  void *qkv = nullptr, *o = nullptr, *ffn_ug = nullptr;
  void *ffn_down = nullptr;     // BF16 [dim, f_ld]
  void *ffn_down_kn = nullptr;  // optional INT8 [ffn, dim]
  void *ffn_down_s = nullptr;   // optional FP32 [dim]
};

struct DitGpu {
  int dim = 0, ffn = 0, nh = 0, nl = 0, text_dim = 0, freq = 0, ch = 0, hd = 0, bands = 0;
  int d_ld = 0, f_ld = 0, down_pad = 96;
  bool down_i8 = false;
  double base = 10000.0;
  void *video_w = nullptr, *video_b = nullptr;
  void *tp = nullptr, *tpb = nullptr;
  void *t0w = nullptr, *t0b = nullptr, *t2w = nullptr, *t2b = nullptr;
  void *mod_all_w = nullptr, *mod_all_b = nullptr;
  void *fn = nullptr, *fl = nullptr;
  std::vector<DitTBlockGpu> tblocks;
  std::vector<DitLayerGpu> layers;
  DeviceArena arena;
  bool loaded = false;
  void reset() { tblocks.clear(); layers.clear(); arena.reset(); loaded = false; }
};

struct VaeConvGpu { void* w = nullptr; void* b = nullptr; int cout = 0, cin = 0, ks = 0; void* w9_bf16 = nullptr; void* w9_f32 = nullptr; int w9_ld = 0; int w9_cout_pad = 0; };
struct VaeNormGpu { void* g = nullptr; void* b = nullptr; };
struct VaeResGpu { VaeNormGpu n1, n2; VaeConvGpu c1, c2, sc; bool has_sc = false; };
struct VaeAttnGpu { VaeNormGpu norm; VaeConvGpu q, k, v, o; };
struct VaeUpGpu { std::vector<VaeResGpu> resnets; VaeConvGpu up; bool has_up = false; };

struct VaeGpu {
  int groups = 32;
  bool use_bf16 = true;
  VaeConvGpu pq, in, out;
  VaeResGpu mid0, mid1;
  VaeAttnGpu attn;
  std::vector<VaeUpGpu> up;
  VaeNormGpu no;
  void *bn_mean = nullptr, *bn_var = nullptr;
  int bn_len = 0;
  void* gn_stats = nullptr;
  DeviceArena arena;
  bool loaded = false;
  void reset() { up.clear(); arena.reset(); loaded = false; }
};

// ---- Main runner ----------------------------------------------------------

class CorexMossImageRunner : public MossImageDeviceRunner {
 public:
  explicit CorexMossImageRunner(const std::string& model_dir)
      : root_(model_dir), dev_(env_int("COFFIN_COREX_DEV", -1)),
        st_(dev_.stream()), down_i8_(env_bool("COFFIN_MOSS_DOWN_I8", false)),
        down_pad_(env_int("COFFIN_MOSS_DOWN_PAD", 96)),
        cfg_batch_max_(env_int("COFFIN_MOSS_CFG_BATCH_MAX", 3072)),
        prof_(env_bool("COFFIN_MOSS_PROF", false)),
        vae_bf16_(env_bool("COFFIN_MOSS_VAE_BF16", true)) {}

  ~CorexMossImageRunner() override { close(); }

  void close() override {
    text_.reset();
    dit_.reset();
    vae_.reset();
    sc_ = CxDeviceBuffer();
    sc_bytes_ = 0;
    dev_stage_ = CxDeviceBuffer();
    hb0_.release();
    hb1_.release();
  }

  Tensor encode_one(const std::vector<int>& ids) override {
    ensure_text();
    CxDeviceBuffer ctx_d = run_text(ids);
    int S = static_cast<int>(ids.size());
    int H = text_.hidden;
    CxDeviceBuffer f32_d(static_cast<size_t>(S) * H * 4);
    err_.check(coffin_moss_cast(ctx_d.ptr(), f32_d.ptr(), static_cast<long long>(S) * H,
                                CX_KBF16, CX_KF32, st_, err_.buf, 512), "cast ctx");
    Tensor out({S, H}, DType::F32);
    checkCx(detail::cudaMemcpyAsync(out.f32(), f32_d.ptr(), static_cast<size_t>(S) * H * 4,
                                    CX_MEMCPY_DEVICE_TO_HOST, st_), "D2H ctx");
    dev_.synchronize();
    return out;
  }

  Tensor dit_forward(const Tensor& latent, float sigma, const Tensor& ctx,
                     const std::vector<int>& skip_layers) override {
    ensure_dit();
    const auto& ls = latent.shape();
    int H = static_cast<int>(ls[2]), W = static_cast<int>(ls[3]);
    int hw = H * W, ch = dit_.ch, S = static_cast<int>(ctx.shape()[0]);
    int m_all = hw + S, m_pad = pad8(m_all);
    // Upload latent [1, ch, H, W] -> transpose to [hw, ch] -> bf16
    CxDeviceBuffer lat_f32(static_cast<size_t>(ch) * hw * 4);
    CxDeviceBuffer lat_tok(static_cast<size_t>(hw) * ch * 4);
    CxDeviceBuffer lat_bf(static_cast<size_t>(hw) * ch * 2);
    lat_f32.copy_host_to_device_async(latent.f32(), static_cast<size_t>(ch) * hw * 4, st_);
    err_.check(coffin_moss_pack_lat(lat_f32.ptr(), lat_tok.ptr(), ch, hw, st_, err_.buf, 512), "pack_lat");
    err_.check(coffin_moss_cast(lat_tok.ptr(), lat_bf.ptr(), static_cast<long long>(hw) * ch,
                                CX_KF32, CX_KBF16, st_, err_.buf, 512), "cast lat");
    // Upload ctx [S, text_dim] f32 -> bf16
    CxDeviceBuffer ctx_f32(static_cast<size_t>(S) * dit_.text_dim * 4);
    CxDeviceBuffer ctx_bf(static_cast<size_t>(S) * dit_.text_dim * 2);
    ctx_f32.copy_host_to_device_async(ctx.f32(), static_cast<size_t>(S) * dit_.text_dim * 4, st_);
    err_.check(coffin_moss_cast(ctx_f32.ptr(), ctx_bf.ptr(), static_cast<long long>(S) * dit_.text_dim,
                                CX_KF32, CX_KBF16, st_, err_.buf, 512), "cast ctx");
    CxDeviceBuffer cos_d, sin_d;
    build_rope_dev(H, W, S, cos_d, sin_d);
    CxDeviceBuffer text_d = refine_text(ctx_bf.ptr(), S, hw, cos_d.ptr(), sin_d.ptr());
    DitScratch sc = alloc_dit_scratch(m_pad);
    CxDeviceBuffer xv(static_cast<size_t>(pad8(hw)) * dit_.dim * 2);
    if (pad8(hw) > hw) {
      err_.check(coffin_moss_zero_rows_bf16(lat_bf.ptr(), hw, hw, dit_.ch, st_, err_.buf, 512), "noop");
    }
    CxDeviceBuffer lat_pad(static_cast<size_t>(pad8(hw)) * dit_.ch * 2);
    lat_pad.zero_async(lat_pad.bytes(), st_);
    checkCx(detail::cudaMemcpyAsync(lat_pad.ptr(), lat_bf.ptr(), static_cast<size_t>(hw) * ch * 2,
                                    CX_MEMCPY_DEVICE_TO_DEVICE, st_), "lat pad");
    cublas_.bf16_nk(lat_pad.ptr(), dit_.video_w, xv.ptr(), pad8(hw), dit_.dim, dit_.ch, dit_.ch, dit_.ch, dit_.dim, false, st_);
    err_.check(coffin_moss_add_bias(xv.ptr(), dit_.video_b, dit_.dim, static_cast<long long>(hw) * dit_.dim, CX_KBF16, st_, err_.buf, 512), "video bias");
    CxDeviceBuffer all8 = compute_mod(sigma);
    checkCx(detail::cudaMemcpyAsync(sc.x, xv.ptr(), static_cast<size_t>(hw) * dit_.dim * 2, CX_MEMCPY_DEVICE_TO_DEVICE, st_), "copy xv");
    checkCx(detail::cudaMemcpyAsync(static_cast<uint16_t*>(sc.x) + static_cast<size_t>(hw) * dit_.dim, text_d.ptr(), static_cast<size_t>(S) * dit_.dim * 2, CX_MEMCPY_DEVICE_TO_DEVICE, st_), "copy txt");
    run_dit_single(sc, m_all, cos_d.ptr(), sin_d.ptr(), all8.ptr(), skip_layers);
    CxDeviceBuffer vel_bf(static_cast<size_t>(pad8(hw)) * dit_.ch * 2);
    head_out(sc.x, hw, all8.ptr(), sc.o_out, vel_bf.ptr());
    CxDeviceBuffer vel_f32(static_cast<size_t>(hw) * ch * 4);
    CxDeviceBuffer out_d(static_cast<size_t>(ch) * hw * 4);
    err_.check(coffin_moss_cast(vel_bf.ptr(), vel_f32.ptr(), static_cast<long long>(hw) * ch, CX_KBF16, CX_KF32, st_, err_.buf, 512), "cast vel");
    err_.check(coffin_moss_unpack_lat(vel_f32.ptr(), out_d.ptr(), ch, hw, st_, err_.buf, 512), "unpack_lat");
    Tensor out({1, ch, H, W}, DType::F32);
    checkCx(detail::cudaMemcpyAsync(out.f32(), out_d.ptr(), static_cast<size_t>(ch) * hw * 4, CX_MEMCPY_DEVICE_TO_HOST, st_), "D2H vel");
    dev_.synchronize();
    return out;
  }

  Tensor vae_decode(const Tensor& latent) override {
    ensure_vae();
    const auto& ls = latent.shape();
    int C4 = static_cast<int>(ls[1]), H = static_cast<int>(ls[2]), W = static_cast<int>(ls[3]);
    CxDeviceBuffer z_d(static_cast<size_t>(C4) * H * W * 4);
    z_d.copy_host_to_device_async(latent.f32(), static_cast<size_t>(C4) * H * W * 4, st_);
    return decode_latent_dev(z_d.ptr(), C4, H, W);
  }

  Tensor run(const std::vector<int>& pos_ids, const std::vector<int>& neg_ids,
             int height, int width, int steps, float guidance, int skip_layer,
             const std::string& solver, uint64_t seed,
             const Tensor* init_latent, bool cfg_reuse, bool keep_all,
             MossImageRunTiming* timing) override {
    MossImageRunTiming tm;
    auto t0 = Clock::now();
    ensure_text();
    auto t1 = Clock::now();
    tm.text_load_s = elapsed_s(t0, t1);

    CxDeviceBuffer ctx_c = run_text(pos_ids);
    CxDeviceBuffer ctx_u = run_text(neg_ids);
    dev_.synchronize();
    auto t2 = Clock::now();
    tm.encode_s = elapsed_s(t1, t2);
    if (env_bool("COFFIN_MOSS_DBG", false)) {
      std::cout << "[dbg] pos_ids(" << pos_ids.size() << "):";
      for (int id : pos_ids) std::cout << " " << id;
      std::cout << "\n[dbg] neg_ids(" << neg_ids.size() << "):";
      for (int id : neg_ids) std::cout << " " << id;
      std::cout << "\n";
      auto dump_bf = [&](const char* tag, const CxDeviceBuffer& buf, int rows, int cols) {
        std::vector<uint16_t> h(static_cast<size_t>(rows) * cols);
        buf.copy_device_to_host(h.data(), h.size() * 2);
        double sum = 0.0, sq = 0.0, am = 0.0;
        for (auto v : h) { double f = bf16_to_f32(v); sum += f; sq += f * f; am = std::max(am, std::abs(f)); }
        double m = sum / h.size(), sd = std::sqrt(std::max(0.0, sq / h.size() - m * m));
        std::cout << "[dbg] " << tag << " (" << rows << "x" << cols << ") mean=" << m << " std=" << sd << " absmax=" << am << " first8=";
        for (int j = 0; j < std::min(8, cols); ++j) std::cout << " " << bf16_to_f32(h[j]);
        std::cout << "\n";
      };
      dump_bf("ctx_c", ctx_c, static_cast<int>(pos_ids.size()), text_.hidden);
      dump_bf("ctx_u", ctx_u, static_cast<int>(neg_ids.size()), text_.hidden);
    }

    if (!keep_all) text_.reset();

    auto t3 = Clock::now();
    ensure_dit();
    auto t4 = Clock::now();
    tm.dit_load_s = elapsed_s(t3, t4);

    int h_lat = height / 16, w_lat = width / 16;
    int hw = h_lat * w_lat, ch = dit_.ch;
    int sc_tok = static_cast<int>(pos_ids.size());
    int su_tok = static_cast<int>(neg_ids.size());
    int s_c = hw + sc_tok, s_u = hw + su_tok;
    bool batched = (s_c + s_u) <= cfg_batch_max_;

    // Init latent [1, ch, h_lat, w_lat] -> pack to [hw, ch] f32 on GPU
    std::vector<float> lat_host(static_cast<size_t>(ch) * hw);
    if (init_latent) {
      std::memcpy(lat_host.data(), init_latent->f32(), lat_host.size() * 4);
    } else {
      // Simple PCG32 Box-Muller matching CPU pipeline
      uint64_t state = 0, inc = (seed << 1) | 1u;
      auto next_u32 = [&]() -> uint32_t {
        state = state * 6364136223846793005ULL + inc;
        uint32_t x = static_cast<uint32_t>(((state >> 18) ^ state) >> 27);
        uint32_t r = static_cast<uint32_t>(state >> 59);
        return (x >> r) | (x << ((~r + 1u) & 31));
      };
      next_u32(); state += seed; next_u32();
      for (auto& v : lat_host) {
        float u1 = 1.0f - static_cast<float>(next_u32()) / 4294967296.0f;
        float u2 = 1.0f - static_cast<float>(next_u32()) / 4294967296.0f;
        v = std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307179586f * u2);
      }
    }
    // Transpose host [ch, hw] -> [hw, ch] once
    std::vector<float> lat_tok_h(static_cast<size_t>(hw) * ch);
    for (int p = 0; p < hw; ++p)
      for (int c = 0; c < ch; ++c) lat_tok_h[static_cast<size_t>(p) * ch + c] = lat_host[static_cast<size_t>(c) * hw + p];

    CxDeviceBuffer lat_d(static_cast<size_t>(hw) * ch * 4);
    lat_d.copy_host_to_device_async(lat_tok_h.data(), lat_tok_h.size() * 4, st_);

    // PreparedContext: RoPE + 2 TextBlocks computed ONCE per sample!
    CxDeviceBuffer cos_c, sin_c, cos_u, sin_u;
    build_rope_dev(h_lat, w_lat, sc_tok, cos_c, sin_c);
    build_rope_dev(h_lat, w_lat, su_tok, cos_u, sin_u);
    CxDeviceBuffer txt_c = refine_text(ctx_c.ptr(), sc_tok, hw, cos_c.ptr(), sin_c.ptr());
    CxDeviceBuffer txt_u = refine_text(ctx_u.ptr(), su_tok, hw, cos_u.ptr(), sin_u.ptr());
    CxDeviceBuffer cos_both, sin_both;
    if (batched) {
      size_t row_b = static_cast<size_t>(dit_.hd) * 4;
      cos_both = CxDeviceBuffer(static_cast<size_t>(s_c + s_u) * row_b);
      sin_both = CxDeviceBuffer(static_cast<size_t>(s_c + s_u) * row_b);
      checkCx(detail::cudaMemcpyAsync(cos_both.ptr(), cos_c.ptr(), s_c * row_b, CX_MEMCPY_DEVICE_TO_DEVICE, st_), "cos_c");
      checkCx(detail::cudaMemcpyAsync(static_cast<char*>(cos_both.ptr()) + s_c * row_b, cos_u.ptr(), s_u * row_b, CX_MEMCPY_DEVICE_TO_DEVICE, st_), "cos_u");
      checkCx(detail::cudaMemcpyAsync(sin_both.ptr(), sin_c.ptr(), s_c * row_b, CX_MEMCPY_DEVICE_TO_DEVICE, st_), "sin_c");
      checkCx(detail::cudaMemcpyAsync(static_cast<char*>(sin_both.ptr()) + s_c * row_b, sin_u.ptr(), s_u * row_b, CX_MEMCPY_DEVICE_TO_DEVICE, st_), "sin_u");
    }

    int m_max = batched ? (s_c + s_u) : std::max(s_c, s_u);
    DitScratch sc = alloc_dit_scratch(pad8(m_max));
    int hw_pad = pad8(hw);
    CxDeviceBuffer lat_pad(static_cast<size_t>(hw_pad) * ch * 2);
    lat_pad.zero_async(lat_pad.bytes(), st_);
    CxDeviceBuffer xv(static_cast<size_t>(hw_pad) * dit_.dim * 2);
    CxDeviceBuffer vc_bf(static_cast<size_t>(hw_pad) * ch * 2);
    CxDeviceBuffer vu_bf(static_cast<size_t>(hw_pad) * ch * 2);
    CxDeviceBuffer v_cur(static_cast<size_t>(hw) * ch * 4);
    CxDeviceBuffer v_prev(static_cast<size_t>(hw) * ch * 4);
    CxDeviceBuffer last_delta(static_cast<size_t>(hw) * ch * 4);
    CxDeviceBuffer vc_f32(static_cast<size_t>(hw) * ch * 4);

    MossImageScheduler sched(1000, 5.0, 1.0, solver);
    const std::vector<float>& timesteps = sched.set_timesteps(steps);
    const std::vector<float>& sigmas = sched.sigmas();
    int n_steps = static_cast<int>(timesteps.size());
    bool use_cfg = guidance > 1.0001f;
    bool reuse_on = cfg_reuse && use_cfg && n_steps >= 10;
    int reuse_start = std::max(4, (n_steps * 3) / 10);
    int skip_tail = reuse_on ? 2 : 0;
    bool has_delta = false;
    bool has_prev = false;
    bool is_ms2 = (solver == "multistep2");
    std::vector<int> skip_vec;
    if (skip_layer >= 0) skip_vec.push_back(skip_layer);
    std::vector<int> no_skip;
    long long lat_n = static_cast<long long>(hw) * ch;

    // Entire sampling loop runs on a single stream with ZERO host synchronizations!
    for (int i = 0; i < n_steps; ++i) {
      float ts = timesteps[i];
      float ds = sigmas[i + 1] - sigmas[i];
      double c1 = ds, c2 = 0.0;
      if (is_ms2 && has_prev && i > 0) {
        float hp = sigmas[i] - sigmas[i - 1];
        float coef = (ds * ds) / (2.0f * hp);
        c1 = static_cast<double>(ds + coef);
        c2 = static_cast<double>(-coef);
      }
      err_.check(coffin_moss_cast(lat_d.ptr(), lat_pad.ptr(), lat_n, CX_KF32, CX_KBF16, st_, err_.buf, 512), "cast lat");
      cublas_.bf16_nk(lat_pad.ptr(), dit_.video_w, xv.ptr(), hw_pad, dit_.dim, ch, ch, ch, dit_.dim, false, st_);
      err_.check(coffin_moss_add_bias(xv.ptr(), dit_.video_b, dit_.dim, static_cast<long long>(hw) * dit_.dim, CX_KBF16, st_, err_.buf, 512), "video bias");
      CxDeviceBuffer all8 = compute_mod(ts);

      bool run_cond_only = !use_cfg || (skip_tail > 0 && i >= n_steps - skip_tail);
      bool run_reuse = reuse_on && has_delta && i >= reuse_start && ((i - reuse_start) % 2 == 0);
      if (run_cond_only || run_reuse) {
        checkCx(detail::cudaMemcpyAsync(sc.x, xv.ptr(), static_cast<size_t>(hw) * dit_.dim * 2, CX_MEMCPY_DEVICE_TO_DEVICE, st_), "xv c");
        checkCx(detail::cudaMemcpyAsync(static_cast<uint16_t*>(sc.x) + static_cast<size_t>(hw) * dit_.dim, txt_c.ptr(), static_cast<size_t>(sc_tok) * dit_.dim * 2, CX_MEMCPY_DEVICE_TO_DEVICE, st_), "txt c");
        run_dit_single(sc, s_c, cos_c.ptr(), sin_c.ptr(), all8.ptr(), no_skip);
        head_out(sc.x, hw, all8.ptr(), sc.o_out, vc_bf.ptr());
        err_.check(coffin_moss_cast(vc_bf.ptr(), v_cur.ptr(), lat_n, CX_KBF16, CX_KF32, st_, err_.buf, 512), "cast vc");
        if (run_reuse) {
          err_.check(coffin_moss_lat_step2(v_cur.ptr(), last_delta.ptr(), nullptr, 1.0, 0.0, lat_n, st_, err_.buf, 512), "add delta");
        }
      } else {
        if (batched) {
          checkCx(detail::cudaMemcpyAsync(sc.x, xv.ptr(), static_cast<size_t>(hw) * dit_.dim * 2, CX_MEMCPY_DEVICE_TO_DEVICE, st_), "xv bc");
          checkCx(detail::cudaMemcpyAsync(static_cast<uint16_t*>(sc.x) + static_cast<size_t>(hw) * dit_.dim, txt_c.ptr(), static_cast<size_t>(sc_tok) * dit_.dim * 2, CX_MEMCPY_DEVICE_TO_DEVICE, st_), "txt bc");
          checkCx(detail::cudaMemcpyAsync(static_cast<uint16_t*>(sc.x) + static_cast<size_t>(s_c) * dit_.dim, xv.ptr(), static_cast<size_t>(hw) * dit_.dim * 2, CX_MEMCPY_DEVICE_TO_DEVICE, st_), "xv bu");
          checkCx(detail::cudaMemcpyAsync(static_cast<uint16_t*>(sc.x) + static_cast<size_t>(s_c + hw) * dit_.dim, txt_u.ptr(), static_cast<size_t>(su_tok) * dit_.dim * 2, CX_MEMCPY_DEVICE_TO_DEVICE, st_), "txt bu");
          run_dit_batched(sc, s_c, s_u, cos_c.ptr(), sin_c.ptr(), cos_both.ptr(), sin_both.ptr(), all8.ptr(), skip_layer);
          head_out(sc.x, hw, all8.ptr(), sc.o_out, vc_bf.ptr());
          head_out(static_cast<uint16_t*>(sc.x) + static_cast<size_t>(s_c) * dit_.dim, hw, all8.ptr(), sc.o_out, vu_bf.ptr());
        } else {
          checkCx(detail::cudaMemcpyAsync(sc.x, xv.ptr(), static_cast<size_t>(hw) * dit_.dim * 2, CX_MEMCPY_DEVICE_TO_DEVICE, st_), "xv sc");
          checkCx(detail::cudaMemcpyAsync(static_cast<uint16_t*>(sc.x) + static_cast<size_t>(hw) * dit_.dim, txt_c.ptr(), static_cast<size_t>(sc_tok) * dit_.dim * 2, CX_MEMCPY_DEVICE_TO_DEVICE, st_), "txt sc");
          run_dit_single(sc, s_c, cos_c.ptr(), sin_c.ptr(), all8.ptr(), no_skip);
          head_out(sc.x, hw, all8.ptr(), sc.o_out, vc_bf.ptr());

          checkCx(detail::cudaMemcpyAsync(sc.x, xv.ptr(), static_cast<size_t>(hw) * dit_.dim * 2, CX_MEMCPY_DEVICE_TO_DEVICE, st_), "xv su");
          checkCx(detail::cudaMemcpyAsync(static_cast<uint16_t*>(sc.x) + static_cast<size_t>(hw) * dit_.dim, txt_u.ptr(), static_cast<size_t>(su_tok) * dit_.dim * 2, CX_MEMCPY_DEVICE_TO_DEVICE, st_), "txt su");
          run_dit_single(sc, s_u, cos_u.ptr(), sin_u.ptr(), all8.ptr(), skip_vec);
          head_out(sc.x, hw, all8.ptr(), sc.o_out, vu_bf.ptr());
        }
        err_.check(coffin_moss_cfg_combine(vc_bf.ptr(), vu_bf.ptr(), v_cur.ptr(), nullptr,
                                           guidance, 0.0, lat_n, st_, err_.buf, 512), "cfg_combine");
        if (reuse_on && i + 1 >= reuse_start) {
          err_.check(coffin_moss_cast(vc_bf.ptr(), vc_f32.ptr(), lat_n, CX_KBF16, CX_KF32, st_, err_.buf, 512), "cast vc reuse");
          checkCx(detail::cudaMemcpyAsync(last_delta.ptr(), v_cur.ptr(), lat_n * 4, CX_MEMCPY_DEVICE_TO_DEVICE, st_), "copy delta");
          err_.check(coffin_moss_lat_step2(last_delta.ptr(), vc_f32.ptr(), nullptr, -1.0, 0.0, lat_n, st_, err_.buf, 512), "sub vc");
          has_delta = true;
        }
      }
      err_.check(coffin_moss_lat_step2(lat_d.ptr(), v_cur.ptr(), has_prev ? v_prev.ptr() : nullptr,
                                       c1, c2, lat_n, st_, err_.buf, 512), "lat_step2");
      if (is_ms2) {
        std::swap(v_prev, v_cur);
        has_prev = true;
      }
    }
    dev_.synchronize();
    auto t5 = Clock::now();
    tm.sample_s = elapsed_s(t4, t5);

    if (!keep_all) dit_.reset();

    // Unpack [hw, ch] -> [ch, h_lat, w_lat] on GPU directly into VAE!
    if (env_bool("COFFIN_MOSS_DBG", false)) {
      std::vector<float> h(static_cast<size_t>(hw) * ch);
      lat_d.copy_device_to_host(h.data(), h.size() * 4);
      double sum = 0.0, sq = 0.0, am = 0.0;
      for (float f : h) { sum += f; sq += (double)f * f; am = std::max(am, (double)std::abs(f)); }
      double m = sum / h.size(), sd = std::sqrt(std::max(0.0, sq / h.size() - m * m));
      std::cout << "[dbg] lat_out mean=" << m << " std=" << sd << " absmax=" << am << " first8=";
      for (int j = 0; j < 8; ++j) std::cout << " " << h[j];
      std::cout << "\n";
    }
    CxDeviceBuffer lat_nchw(static_cast<size_t>(ch) * hw * 4);
    err_.check(coffin_moss_unpack_lat(lat_d.ptr(), lat_nchw.ptr(), ch, hw, st_, err_.buf, 512), "unpack lat");

    auto t6 = Clock::now();
    ensure_vae();
    auto t7 = Clock::now();
    tm.vae_load_s = elapsed_s(t6, t7);

    Tensor img = decode_latent_dev(lat_nchw.ptr(), ch, h_lat, w_lat);
    auto t8 = Clock::now();
    tm.decode_s = elapsed_s(t7, t8);
    if (timing) *timing = tm;
    if (!keep_all) vae_.reset();
    return img;
  }

 private:
  struct DitScratch {
    void *x = nullptr, *y_pad = nullptr, *qkv = nullptr, *attn_pad = nullptr;
    void *o_out = nullptr, *ug = nullptr, *situ_pad = nullptr, *ffn_out = nullptr;
    void *situ_q = nullptr, *situ_s = nullptr, *ffn_acc = nullptr;
    int m_pad = 0;
  };

  std::string root_;
  CxDevice dev_;
  CXstream st_ = nullptr;
  MossCublas cublas_;
  CxErr err_{};
  bool down_i8_ = false;
  int down_pad_ = 96;
  int cfg_batch_max_ = 3072;
  bool prof_ = false;
  bool vae_bf16_ = true;
  PinnedBuf hb0_, hb1_;
  CxDeviceBuffer dev_stage_;
  CxDeviceBuffer sc_;
  size_t sc_bytes_ = 0;
  TextTowerGpu text_;
  DitGpu dit_;
  VaeGpu vae_;

  void ensure_sc(size_t bytes) {
    if (bytes <= sc_bytes_) return;
    sc_ = CxDeviceBuffer(bytes);
    sc_bytes_ = bytes;
  }

  DitScratch alloc_dit_scratch(int m_pad) {
    int d = dit_.dim, f = dit_.ffn, d_ld = dit_.d_ld, f_ld = dit_.f_ld;
    size_t sz_x = (static_cast<size_t>(m_pad) * d * 2 + 255) & ~255ull;
    size_t sz_yp = (static_cast<size_t>(m_pad) * d_ld * 2 + 255) & ~255ull;
    size_t sz_qkv = (static_cast<size_t>(m_pad) * 3 * d * 2 + 255) & ~255ull;
    size_t sz_ap = (static_cast<size_t>(m_pad) * d_ld * 2 + 255) & ~255ull;
    size_t sz_o = (static_cast<size_t>(m_pad) * d * 2 + 255) & ~255ull;
    size_t sz_ug = (static_cast<size_t>(m_pad) * 2 * f * 2 + 255) & ~255ull;
    size_t sz_sp = (static_cast<size_t>(m_pad) * f_ld * 2 + 255) & ~255ull;
    size_t sz_fo = (static_cast<size_t>(m_pad) * d * 2 + 255) & ~255ull;
    size_t sz_sq = down_i8_ ? ((static_cast<size_t>(m_pad) * f + 255) & ~255ull) : 0;
    size_t sz_ss = down_i8_ ? ((static_cast<size_t>(m_pad) * 4 + 255) & ~255ull) : 0;
    size_t sz_acc = down_i8_ ? ((static_cast<size_t>(m_pad) * (d + 32) * 4 + 255) & ~255ull) : 0;
    size_t total = sz_x + sz_yp + sz_qkv + sz_ap + sz_o + sz_ug + sz_sp + sz_fo + sz_sq + sz_ss + sz_acc;
    ensure_sc(total);
    checkCx(detail::cudaMemsetAsync(sc_.ptr(), 0, total, st_), "zero scratch");
    char* p = static_cast<char*>(sc_.ptr());
    DitScratch s; s.m_pad = m_pad;
    s.x = p; p += sz_x;
    s.y_pad = p; p += sz_yp;
    s.qkv = p; p += sz_qkv;
    s.attn_pad = p; p += sz_ap;
    s.o_out = p; p += sz_o;
    s.ug = p; p += sz_ug;
    s.situ_pad = p; p += sz_sp;
    s.ffn_out = p; p += sz_fo;
    if (down_i8_) {
      s.situ_q = p; p += sz_sq;
      s.situ_s = p; p += sz_ss;
      s.ffn_acc = p; p += sz_acc;
    }
    return s;
  }

  // ---- Text Tower load & forward ------------------------------------------

  void ensure_text() {
    if (text_.loaded) return;
    std::string dir = root_ + "/text_encoder";
    Json root = load_json_file(dir + "/config.json");
    Json tc = root.contains("text_config") && root["text_config"].is_object() ? root["text_config"] : root;
    text_.hidden = tc.get_int("hidden_size", 0);
    text_.nh = tc.get_int("num_attention_heads", 0);
    text_.nkv = tc.get_int("num_key_value_heads", 0);
    text_.hd = tc.get_int("head_dim", 0);
    text_.nk = tc.get_int("linear_num_key_heads", 0);
    text_.nv = tc.get_int("linear_num_value_heads", 0);
    text_.dk = tc.get_int("linear_key_head_dim", 0);
    text_.dv = tc.get_int("linear_value_head_dim", 0);
    text_.inter = tc.get_int("intermediate_size", 0);
    Json rope = tc.contains("rope_parameters") && tc["rope_parameters"].is_object() ? tc["rope_parameters"] : tc;
    text_.theta = rope.get_number("rope_theta", 10000.0);
    text_.eps = tc.get_number("rms_norm_eps", 1e-6);
    double partial = rope.get_number("partial_rotary_factor", 0.25);
    text_.rot = static_cast<int>(text_.hd * partial);
    const auto& kinds_j = tc["layer_types"].items();
    int nl = static_cast<int>(kinds_j.size());
    text_.layers.resize(nl);
    text_.embed_sh = std::make_unique<RawShards>(dir);
    RawShards& sh = *text_.embed_sh;

    auto up_gain = [&](const std::string& name) -> void* {
      auto v = sh.read_f32(name);
      std::vector<uint16_t> b(v.size());
      for (size_t i = 0; i < v.size(); ++i) b[i] = f32_to_bf16_rn(1.0f + v[i]);
      return upload_vec(text_.arena, b.data(), b.size() * 2, st_, hb0_);
    };
    text_.final_gain = up_gain("language_model.norm.weight");

    std::vector<LoadTask> tasks;
    auto add_raw_bf16 = [&](const std::string& name, void*& dst_ptr) {
      const ShardEntry& se = sh.get(name);
      dst_ptr = text_.arena.alloc(se.nbytes);
      LoadTask t; t.order_path = se.path; t.order_off = se.offset; t.nbytes = se.nbytes;
      t.direct_dst = dst_ptr;
      t.fill = [&sh, name](void* dst) { sh.read_into(name, dst); };
      tasks.push_back(std::move(t));
    };
    auto add_f32 = [&](const std::string& name, void*& dst_ptr) {
      const ShardEntry& se = sh.get(name);
      size_t n = se.nbytes / dt_itemsize(se.dtype);
      dst_ptr = text_.arena.alloc(n * 4);
      LoadTask t; t.order_path = se.path; t.order_off = se.offset; t.nbytes = n * 4;
      t.direct_dst = dst_ptr;
      t.fill = [&sh, name](void* dst) {
        auto f = sh.read_f32(name);
        std::memcpy(dst, f.data(), f.size() * 4);
      };
      tasks.push_back(std::move(t));
    };
    auto add_gain_task = [&](const std::string& name, void*& dst_ptr) {
      const ShardEntry& se = sh.get(name);
      size_t n = se.nbytes / dt_itemsize(se.dtype);
      dst_ptr = text_.arena.alloc(n * 2);
      LoadTask t; t.order_path = se.path; t.order_off = se.offset; t.nbytes = n * 2;
      t.direct_dst = dst_ptr;
      t.fill = [&sh, name](void* dst) {
        auto f = sh.read_f32(name);
        auto* o = static_cast<uint16_t*>(dst);
        for (size_t i = 0; i < f.size(); ++i) o[i] = f32_to_bf16_rn(1.0f + f[i]);
      };
      tasks.push_back(std::move(t));
    };

    for (int i = 0; i < nl; ++i) {
      TextLayerGpu& L = text_.layers[i];
      std::string raw_k = kinds_j[i].as_string("");
      L.linear = (raw_k.rfind("linear", 0) == 0);
      std::string p = "language_model.layers." + std::to_string(i) + ".";
      add_gain_task(p + "input_layernorm.weight", L.ln1);
      add_gain_task(p + "post_attention_layernorm.weight", L.ln2);
      add_raw_bf16(p + "mlp.gate_proj.weight", L.mg);
      add_raw_bf16(p + "mlp.up_proj.weight", L.mu);
      add_raw_bf16(p + "mlp.down_proj.weight", L.md);
      if (L.linear) {
        std::string q = p + "linear_attn.";
        add_raw_bf16(q + "in_proj_qkv.weight", L.qkv);
        add_raw_bf16(q + "in_proj_z.weight", L.z);
        add_raw_bf16(q + "in_proj_b.weight", L.b);
        add_raw_bf16(q + "in_proj_a.weight", L.a);
        add_f32(q + "conv1d.weight", L.taps);
        add_f32(q + "A_log", L.A_log);
        add_f32(q + "dt_bias", L.dt_bias);
        add_raw_bf16(q + "norm.weight", L.gnorm);
        add_raw_bf16(q + "out_proj.weight", L.lin_o);
      } else {
        std::string a = p + "self_attn.";
        std::string qn = a + "q_proj.weight";
        const ShardEntry& qse = sh.get(qn);
        int nh = text_.nh, hd = text_.hd, hid = text_.hidden;
        size_t part_bytes = static_cast<size_t>(nh) * hd * hid * 2;
        L.q = text_.arena.alloc(part_bytes);
        L.gate = text_.arena.alloc(part_bytes);
        // Read interleaved q_proj once into a shared host vector for q & gate.
        auto shared_g = std::make_shared<std::vector<uint16_t>>();
        LoadTask tq; tq.order_path = qse.path; tq.order_off = qse.offset; tq.nbytes = part_bytes; tq.direct_dst = L.q;
        tq.fill = [&sh, qn, nh, hd, hid, shared_g](void* dst) {
          auto raw = sh.read_bf16(qn);
          auto* qp = static_cast<uint16_t*>(dst);
          shared_g->resize(static_cast<size_t>(nh) * hd * hid);
          for (int h = 0; h < nh; ++h) {
            std::memcpy(qp + static_cast<size_t>(h) * hd * hid,
                        raw.data() + static_cast<size_t>(h) * 2 * hd * hid, static_cast<size_t>(hd) * hid * 2);
            std::memcpy(shared_g->data() + static_cast<size_t>(h) * hd * hid,
                        raw.data() + (static_cast<size_t>(h) * 2 + 1) * hd * hid, static_cast<size_t>(hd) * hid * 2);
          }
        };
        LoadTask tg; tg.order_path = qse.path; tg.order_off = qse.offset + 1; tg.nbytes = part_bytes; tg.direct_dst = L.gate;
        tg.fill = [shared_g, part_bytes](void* dst) {
          std::memcpy(dst, shared_g->data(), part_bytes);
          shared_g->clear();
        };
        tasks.push_back(std::move(tq));
        tasks.push_back(std::move(tg));
        add_raw_bf16(a + "k_proj.weight", L.k);
        add_raw_bf16(a + "v_proj.weight", L.v);
        add_raw_bf16(a + "o_proj.weight", L.o);
        add_gain_task(a + "q_norm.weight", L.qnorm);
        add_gain_task(a + "k_norm.weight", L.knorm);
      }
    }
    run_stream_tasks(tasks, st_, hb0_, hb1_, dev_stage_);
    text_.loaded = true;
    std::cout << "[moss-corex] text loaded: " << nl << " layers, "
              << (text_.arena.used_bytes() / (1024.0 * 1024.0)) << " MiB VRAM\n";
  }

  void gemm_pad8(const void* x, const void* w, void* out, int M, int N, int K, CxDeviceBuffer& xp_tmp, CxDeviceBuffer& yp_tmp) {
    int mp = pad8(M);
    if (mp == M) {
      cublas_.bf16_nk(x, w, out, M, N, K, K, K, N, false, st_);
      return;
    }
    if (xp_tmp.bytes() < static_cast<size_t>(mp) * K * 2) xp_tmp = CxDeviceBuffer(static_cast<size_t>(mp) * K * 2);
    if (yp_tmp.bytes() < static_cast<size_t>(mp) * N * 2) yp_tmp = CxDeviceBuffer(static_cast<size_t>(mp) * N * 2);
    checkCx(detail::cudaMemsetAsync(xp_tmp.ptr(), 0, static_cast<size_t>(mp) * K * 2, st_), "pad8 zero");
    checkCx(detail::cudaMemcpyAsync(xp_tmp.ptr(), x, static_cast<size_t>(M) * K * 2, CX_MEMCPY_DEVICE_TO_DEVICE, st_), "pad8 copy");
    cublas_.bf16_nk(xp_tmp.ptr(), w, yp_tmp.ptr(), mp, N, K, K, K, N, false, st_);
    checkCx(detail::cudaMemcpyAsync(out, yp_tmp.ptr(), static_cast<size_t>(M) * N * 2, CX_MEMCPY_DEVICE_TO_DEVICE, st_), "pad8 uncopy");
  }

  CxDeviceBuffer run_text(const std::vector<int>& ids) {
    int S = static_cast<int>(ids.size());
    int H = text_.hidden, nh = text_.nh, nkv = text_.nkv, hd = text_.hd;
    int nk = text_.nk, nv = text_.nv, dk = text_.dk, dv = text_.dv;
    int rot = text_.rot, inter = text_.inter;
    int kdim = nk * dk, vdim = nv * dv, conv_dim = 2 * kdim + vdim;

    std::vector<uint16_t> emb_h;
    text_.embed_sh->read_embed_rows_bf16("language_model.embed_tokens.weight", ids, H, emb_h);
    CxDeviceBuffer x(static_cast<size_t>(S) * H * 2);
    x.copy_host_to_device_async(emb_h.data(), emb_h.size() * 2, st_);

    int half = rot / 2;
    std::vector<float> cos_h(static_cast<size_t>(S) * rot), sin_h(static_cast<size_t>(S) * rot);
    for (int t = 0; t < S; ++t) {
      for (int j = 0; j < half; ++j) {
        double ph = static_cast<double>(t) / std::pow(text_.theta, static_cast<double>(j) / half);
        float cv = static_cast<float>(std::cos(ph)), sv = static_cast<float>(std::sin(ph));
        cos_h[t * rot + j] = cv; cos_h[t * rot + half + j] = cv;
        sin_h[t * rot + j] = sv; sin_h[t * rot + half + j] = sv;
      }
    }
    CxDeviceBuffer cos_d(cos_h.size() * 4), sin_d(sin_h.size() * 4);
    cos_d.copy_host_to_device_async(cos_h.data(), cos_h.size() * 4, st_);
    sin_d.copy_host_to_device_async(sin_h.data(), sin_h.size() * 4, st_);

    CxDeviceBuffer n(static_cast<size_t>(S) * H * 2), mix(static_cast<size_t>(S) * H * 2);
    CxDeviceBuffer mg(static_cast<size_t>(S) * inter * 2), mu(static_cast<size_t>(S) * inter * 2), act(static_cast<size_t>(S) * inter * 2);
    CxDeviceBuffer xp_tmp, yp_tmp;
    // GDN buffers
    CxDeviceBuffer qkv_l(static_cast<size_t>(S) * conv_dim * 2), z_l(static_cast<size_t>(S) * vdim * 2);
    CxDeviceBuffer b_l(static_cast<size_t>(S) * nv * 2), a_l(static_cast<size_t>(S) * nv * 2);
    CxDeviceBuffer c_act(static_cast<size_t>(S) * conv_dim * 4);
    CxDeviceBuffer qg(static_cast<size_t>(S) * nv * dk * 4), kg(static_cast<size_t>(S) * nv * dk * 4), vg(static_cast<size_t>(S) * nv * dv * 4);
    CxDeviceBuffer gg(static_cast<size_t>(S) * nv * 4), betag(static_cast<size_t>(S) * nv * 4);
    CxDeviceBuffer st_rec(static_cast<size_t>(nv) * dk * dv * 4);
    CxDeviceBuffer out_f(static_cast<size_t>(S) * nv * dv * 4), out_b(static_cast<size_t>(S) * nv * dv * 2), y_g(static_cast<size_t>(S) * nv * dv * 2);
    // Full attn buffers
    CxDeviceBuffer q_f(static_cast<size_t>(S) * H * 2), gate_f(static_cast<size_t>(S) * H * 2);
    CxDeviceBuffer k_f(static_cast<size_t>(S) * nkv * hd * 2), v_f(static_cast<size_t>(S) * nkv * hd * 2);
    CxDeviceBuffer qn_f(static_cast<size_t>(S) * H * 2), kn_f(static_cast<size_t>(S) * nkv * hd * 2);
    CxDeviceBuffer qr_f(static_cast<size_t>(S) * H * 2), kr_f(static_cast<size_t>(S) * nkv * hd * 2);
    CxDeviceBuffer ao_f(static_cast<size_t>(S) * H * 2), og_f(static_cast<size_t>(S) * H * 2);

    for (const auto& L : text_.layers) {
      err_.check(coffin_moss_rms_norm_bf16(x.ptr(), L.ln1, n.ptr(), S, H, text_.eps, st_, err_.buf, 512), "txt ln1");
      if (L.linear) {
        gemm_pad8(n.ptr(), L.qkv, qkv_l.ptr(), S, conv_dim, H, xp_tmp, yp_tmp);
        gemm_pad8(n.ptr(), L.z, z_l.ptr(), S, vdim, H, xp_tmp, yp_tmp);
        gemm_pad8(n.ptr(), L.b, b_l.ptr(), S, nv, H, xp_tmp, yp_tmp);
        gemm_pad8(n.ptr(), L.a, a_l.ptr(), S, nv, H, xp_tmp, yp_tmp);
        err_.check(coffin_moss_conv1d4_silu(qkv_l.ptr(), L.taps, c_act.ptr(), S, conv_dim, CX_KBF16, st_, err_.buf, 512), "txt conv");
        err_.check(coffin_moss_gdn_split(c_act.ptr(), b_l.ptr(), a_l.ptr(), L.A_log, L.dt_bias,
                                         qg.ptr(), kg.ptr(), vg.ptr(), gg.ptr(), betag.ptr(),
                                         S, nk, nv, dk, dv, CX_KBF16, st_, err_.buf, 512), "txt gdn_split");
        st_rec.zero_async(st_rec.bytes(), st_);
        for (int t = 0; t < S; ++t) {
          err_.check(coffin_delta(
              static_cast<float*>(qg.ptr()) + static_cast<size_t>(t) * nv * dk,
              static_cast<float*>(kg.ptr()) + static_cast<size_t>(t) * nv * dk,
              static_cast<float*>(vg.ptr()) + static_cast<size_t>(t) * nv * dv,
              static_cast<float*>(betag.ptr()) + static_cast<size_t>(t) * nv,
              static_cast<float*>(gg.ptr()) + static_cast<size_t>(t) * nv,
              st_rec.ptr(),
              static_cast<float*>(out_f.ptr()) + static_cast<size_t>(t) * nv * dv,
              nullptr, 0, 0, 1, nv, dk, dv, st_, err_.buf, 512), "txt delta");
        }
        err_.check(coffin_moss_cast(out_f.ptr(), out_b.ptr(), static_cast<long long>(S) * nv * dv, CX_KF32, CX_KBF16, st_, err_.buf, 512), "txt cast o");
        err_.check(coffin_moss_rms_norm_gated_bf16(out_b.ptr(), L.gnorm, z_l.ptr(), y_g.ptr(), S * nv, dv, text_.eps, st_, err_.buf, 512), "txt gnorm");
        gemm_pad8(y_g.ptr(), L.lin_o, mix.ptr(), S, H, nv * dv, xp_tmp, yp_tmp);
      } else {
        gemm_pad8(n.ptr(), L.q, q_f.ptr(), S, nh * hd, H, xp_tmp, yp_tmp);
        gemm_pad8(n.ptr(), L.gate, gate_f.ptr(), S, nh * hd, H, xp_tmp, yp_tmp);
        gemm_pad8(n.ptr(), L.k, k_f.ptr(), S, nkv * hd, H, xp_tmp, yp_tmp);
        gemm_pad8(n.ptr(), L.v, v_f.ptr(), S, nkv * hd, H, xp_tmp, yp_tmp);
        err_.check(coffin_moss_rms_norm_bf16(q_f.ptr(), L.qnorm, qn_f.ptr(), S * nh, hd, text_.eps, st_, err_.buf, 512), "txt qn");
        err_.check(coffin_moss_rms_norm_bf16(k_f.ptr(), L.knorm, kn_f.ptr(), S * nkv, hd, text_.eps, st_, err_.buf, 512), "txt kn");
        err_.check(coffin_moss_rope_apply_bf16(qn_f.ptr(), kn_f.ptr(), cos_d.ptr(), sin_d.ptr(), qr_f.ptr(), kr_f.ptr(), S, nh, nkv, hd, rot, st_, err_.buf, 512), "txt rope");
        err_.check(coffin_moss_attn(qr_f.ptr(), kr_f.ptr(), v_f.ptr(), ao_f.ptr(), S, nh, nkv, hd, 1.0 / std::sqrt(static_cast<double>(hd)), 1, CX_KBF16, st_, err_.buf, 512), "txt attn");
        err_.check(coffin_moss_sigmoid_mul(ao_f.ptr(), gate_f.ptr(), og_f.ptr(), static_cast<long long>(S) * nh * hd, CX_KBF16, st_, err_.buf, 512), "txt sigmul");
        gemm_pad8(og_f.ptr(), L.o, mix.ptr(), S, H, nh * hd, xp_tmp, yp_tmp);
      }
      err_.check(coffin_moss_res(x.ptr(), mix.ptr(), nullptr, H, static_cast<long long>(S) * H, CX_KBF16, 1, st_, err_.buf, 512), "txt res1");
      err_.check(coffin_moss_rms_norm_bf16(x.ptr(), L.ln2, n.ptr(), S, H, text_.eps, st_, err_.buf, 512), "txt ln2");
      gemm_pad8(n.ptr(), L.mg, mg.ptr(), S, inter, H, xp_tmp, yp_tmp);
      gemm_pad8(n.ptr(), L.mu, mu.ptr(), S, inter, H, xp_tmp, yp_tmp);
      err_.check(coffin_moss_silu_mul_bf16(mg.ptr(), mu.ptr(), act.ptr(), static_cast<long long>(S) * inter, st_, err_.buf, 512), "txt silumul");
      gemm_pad8(act.ptr(), L.md, mix.ptr(), S, H, inter, xp_tmp, yp_tmp);
      err_.check(coffin_moss_res(x.ptr(), mix.ptr(), nullptr, H, static_cast<long long>(S) * H, CX_KBF16, 1, st_, err_.buf, 512), "txt res2");
    }
    CxDeviceBuffer out(static_cast<size_t>(S) * H * 2);
    err_.check(coffin_moss_rms_norm_bf16(x.ptr(), text_.final_gain, out.ptr(), S, H, text_.eps, st_, err_.buf, 512), "txt final");
    return out;
  }

  // ---- DiT load & forward -------------------------------------------------

  void ensure_dit() {
    if (dit_.loaded) return;
    std::string dir = root_ + "/transformer";
    Json cfg = load_json_file(dir + "/config.json");
    dit_.dim = cfg.get_int("dim", 0);
    dit_.ffn = cfg.get_int("ffn_dim", 0);
    dit_.nh = cfg.get_int("num_heads", 0);
    dit_.nl = cfg.get_int("num_layers", 0);
    dit_.text_dim = cfg.get_int("text_dim", 0);
    dit_.freq = cfg.get_int("freq_dim", 0);
    dit_.ch = cfg.get_int("latent_channels", 0);
    dit_.base = cfg.get_number("rope_base", 10000.0);
    dit_.hd = dit_.dim / dit_.nh;
    dit_.bands = dit_.hd / 8;
    dit_.down_i8 = down_i8_;
    dit_.down_pad = down_pad_;
    dit_.d_ld = pad_ld_qkv(dit_.dim);
    dit_.f_ld = down_i8_ ? dit_.ffn : pad_ld_down(dit_.ffn, down_pad_);

    RawShards sh(dir);
    auto up_bf16 = [&](const std::string& name) -> void* {
      auto v = sh.read_bf16(name);
      return upload_vec(dit_.arena, v.data(), v.size() * 2, st_, hb0_);
    };
    auto up_bf16_opt = [&](const std::string& name) -> void* {
      if (!sh.has(name)) return nullptr;
      return up_bf16(name);
    };
    dit_.video_w = up_bf16("video_embedder.weight");
    dit_.video_b = up_bf16("video_embedder.bias");
    dit_.tp = up_bf16("text_embedder.proj.weight");
    dit_.tpb = up_bf16("text_embedder.proj.bias");
    dit_.t0w = up_bf16("time_embedding.0.weight");
    dit_.t0b = up_bf16("time_embedding.0.bias");
    dit_.t2w = up_bf16("time_embedding.2.weight");
    dit_.t2b = up_bf16("time_embedding.2.bias");
    {
      auto sw = sh.read_bf16("shared_block_modulation.weight");
      auto hw = sh.read_bf16("video_head_modulation.weight");
      sw.insert(sw.end(), hw.begin(), hw.end());
      dit_.mod_all_w = upload_vec(dit_.arena, sw.data(), sw.size() * 2, st_, hb0_);
      auto sb = sh.read_bf16("shared_block_modulation.bias");
      auto hb = sh.read_bf16("video_head_modulation.bias");
      sb.insert(sb.end(), hb.begin(), hb.end());
      dit_.mod_all_b = upload_vec(dit_.arena, sb.data(), sb.size() * 2, st_, hb0_);
    }
    dit_.fn = up_bf16("final_norm_video.weight");
    dit_.fl = up_bf16("final_linear_video.weight");

    dit_.tblocks.resize(2);
    int d = dit_.dim, f = dit_.ffn;
    for (int i = 0; i < 2; ++i) {
      std::string p = "text_embedder.blocks." + std::to_string(i) + ".";
      DitTBlockGpu& tb = dit_.tblocks[i];
      auto qkv = sh.read_bf16(p + "qkv.weight");
      auto qkvb = sh.read_bf16(p + "qkv.bias");
      size_t dm = static_cast<size_t>(d) * d * 2;
      tb.q = upload_vec(dit_.arena, qkv.data(), dm, st_, hb0_);
      tb.k = upload_vec(dit_.arena, qkv.data() + static_cast<size_t>(d) * d, dm, st_, hb0_);
      tb.v = upload_vec(dit_.arena, qkv.data() + static_cast<size_t>(2) * d * d, dm, st_, hb0_);
      tb.qb = upload_vec(dit_.arena, qkvb.data(), d * 2, st_, hb0_);
      tb.kb = upload_vec(dit_.arena, qkvb.data() + d, d * 2, st_, hb0_);
      tb.vb = upload_vec(dit_.arena, qkvb.data() + 2 * d, d * 2, st_, hb0_);
      tb.norm1 = up_bf16(p + "norm1.weight");
      tb.norm2 = up_bf16(p + "norm2.weight");
      tb.q_norm = up_bf16(p + "q_norm.weight");
      tb.k_norm = up_bf16(p + "k_norm.weight");
      tb.proj = up_bf16(p + "proj.weight");
      tb.projb = up_bf16(p + "proj.bias");
      tb.fg = up_bf16(p + "ffn_gate.weight");
      tb.fgb = up_bf16_opt(p + "ffn_gate.bias");
      tb.fu = up_bf16(p + "ffn_up.weight");
      tb.fub = up_bf16_opt(p + "ffn_up.bias");
      tb.fd = up_bf16(p + "ffn_down.weight");
      tb.fdb = up_bf16_opt(p + "ffn_down.bias");
    }

    dit_.layers.resize(dit_.nl);
    std::vector<LoadTask> tasks;
    auto add_norm = [&](const std::string& name, void*& dst) {
      const ShardEntry& se = sh.get(name);
      dst = dit_.arena.alloc(se.nbytes);
      LoadTask t; t.order_path = se.path; t.order_off = se.offset; t.nbytes = se.nbytes;
      t.direct_dst = dst;
      t.fill = [&sh, name](void* p) { sh.read_into(name, p); };
      tasks.push_back(std::move(t));
    };
    auto add_pad_bf16 = [&](const std::string& name, int rows, int cols, int ld, void*& dst) {
      const ShardEntry& se = sh.get(name);
      dst = dit_.arena.alloc_zero(static_cast<size_t>(rows) * ld * 2, st_);
      LoadTask t; t.order_path = se.path; t.order_off = se.offset; t.nbytes = se.nbytes;
      t.fill = [&sh, name](void* p) { sh.read_into(name, p); };
      t.post = [this, dst, rows, cols, ld](void* raw, size_t) {
        err_.check(coffin_moss_copy_pad2d(raw, dst, rows, cols, ld, st_, err_.buf, 512), "copy_pad2d");
      };
      tasks.push_back(std::move(t));
    };

    for (int i = 0; i < dit_.nl; ++i) {
      DitLayerGpu& L = dit_.layers[i];
      std::string p = "layers." + std::to_string(i) + ".";
      add_norm(p + "norm1.weight", L.norm1);
      add_norm(p + "norm2.weight", L.norm2);
      add_norm(p + "q_norm.weight", L.q_norm);
      add_norm(p + "k_norm.weight", L.k_norm);
      // Fused QKV read directly into one pinned buffer -> device pad to d_ld!
      std::string qn = p + "proj.q.weight", kn = p + "proj.k.weight", vn = p + "proj.v.weight";
      const ShardEntry& qse = sh.get(qn);
      size_t nb = qse.nbytes;
      L.qkv = dit_.arena.alloc_zero(static_cast<size_t>(3 * d) * dit_.d_ld * 2, st_);
      {
        LoadTask t; t.order_path = qse.path; t.order_off = qse.offset; t.nbytes = 3 * nb;
        t.fill = [&sh, qn, kn, vn, nb](void* dst) {
          char* c = static_cast<char*>(dst);
          sh.read_into(qn, c);
          sh.read_into(kn, c + nb);
          sh.read_into(vn, c + 2 * nb);
        };
        t.post = [this, dst = L.qkv, d](void* raw, size_t) {
          err_.check(coffin_moss_copy_pad2d(raw, dst, 3 * d, d, dit_.d_ld, st_, err_.buf, 512), "qkv pad");
        };
        tasks.push_back(std::move(t));
      }
      add_pad_bf16(p + "proj.o.weight", d, d, dit_.d_ld, L.o);
      add_pad_bf16(p + "proj.ffn_up_gate.weight", 2 * f, d, dit_.d_ld, L.ffn_ug);
      std::string dn = p + "proj.ffn_down.weight";
      if (down_i8_) {
        const ShardEntry& dse = sh.get(dn);
        L.ffn_down_kn = dit_.arena.alloc(static_cast<size_t>(f) * d);
        L.ffn_down_s = dit_.arena.alloc(static_cast<size_t>(d) * 4);
        LoadTask t; t.order_path = dse.path; t.order_off = dse.offset; t.nbytes = dse.nbytes;
        t.fill = [&sh, dn](void* dst) { sh.read_into(dn, dst); };
        t.post = [this, wkn = L.ffn_down_kn, ws = L.ffn_down_s, d, f](void* raw, size_t) {
          err_.check(coffin_moss_quant_weight_i8_kn(raw, wkn, ws, d, f, st_, err_.buf, 512), "quant down kn");
        };
        tasks.push_back(std::move(t));
      } else {
        add_pad_bf16(dn, d, f, dit_.f_ld, L.ffn_down);
      }
    }
    run_stream_tasks(tasks, st_, hb0_, hb1_, dev_stage_);
    dit_.loaded = true;
    std::cout << "[moss-corex] dit loaded: " << dit_.nl << " layers, down="
              << (down_i8_ ? "i8-nn-ldc32" : ("bf16-tn-ld+" + std::to_string(down_pad_)))
              << ", " << (dit_.arena.used_bytes() / (1024.0 * 1024.0)) << " MiB VRAM\n";
  }

  void build_rope_dev(int H, int W, int S, CxDeviceBuffer& cos_d, CxDeviceBuffer& sin_d) {
    int hd = dit_.hd, bands = dit_.bands, half = hd / 2;
    int hw = H * W, N = hw + S;
    std::vector<double> freqs(bands);
    for (int j = 0; j < bands; ++j)
      freqs[j] = std::pow(dit_.base, -static_cast<double>(j) / static_cast<double>(bands));
    std::vector<float> ch(static_cast<size_t>(N) * hd, 0.0f), sh(static_cast<size_t>(N) * hd, 0.0f);
    for (int n = 0; n < N; ++n) {
      double coord[4];
      if (n < hw) {
        int h = n / W, w = n % W;
        coord[0] = 0.0; coord[1] = static_cast<double>(S);
        coord[2] = static_cast<double>(h) - (H - 1) / 2.0;
        coord[3] = static_cast<double>(w) - (W - 1) / 2.0;
      } else {
        coord[0] = 0.0; coord[1] = static_cast<double>(n - hw); coord[2] = 0.0; coord[3] = 0.0;
      }
      for (int d = 0; d < 4; ++d) {
        for (int j = 0; j < bands; ++j) {
          double ph = coord[d] * freqs[j];
          int idx = d * bands + j;
          float cv = static_cast<float>(std::cos(ph)), sv = static_cast<float>(std::sin(ph));
          ch[n * hd + idx] = cv; ch[n * hd + half + idx] = cv;
          sh[n * hd + idx] = sv; sh[n * hd + half + idx] = sv;
        }
      }
    }
    cos_d = CxDeviceBuffer(ch.size() * 4);
    sin_d = CxDeviceBuffer(sh.size() * 4);
    cos_d.copy_host_to_device_async(ch.data(), ch.size() * 4, st_);
    sin_d.copy_host_to_device_async(sh.data(), sh.size() * 4, st_);
  }

  CxDeviceBuffer refine_text(const void* ctx_bf, int S, int hw, const void* cos_d, const void* sin_d) {
    int d = dit_.dim, f = dit_.ffn, nh = dit_.nh, hd = dit_.hd;
    CxDeviceBuffer text(static_cast<size_t>(S) * d * 2);
    CxDeviceBuffer xp_tmp, yp_tmp;
    gemm_pad8(ctx_bf, dit_.tp, text.ptr(), S, d, dit_.text_dim, xp_tmp, yp_tmp);
    err_.check(coffin_moss_add_bias(text.ptr(), dit_.tpb, d, static_cast<long long>(S) * d, CX_KBF16, st_, err_.buf, 512), "tp b");

    CxDeviceBuffer n(static_cast<size_t>(S) * d * 2), q(static_cast<size_t>(S) * d * 2);
    CxDeviceBuffer k(static_cast<size_t>(S) * d * 2), v(static_cast<size_t>(S) * d * 2);
    CxDeviceBuffer qn(static_cast<size_t>(S) * d * 2), kn(static_cast<size_t>(S) * d * 2);
    CxDeviceBuffer qr(static_cast<size_t>(S) * d * 2), kr(static_cast<size_t>(S) * d * 2);
    CxDeviceBuffer ao(static_cast<size_t>(S) * d * 2), y(static_cast<size_t>(S) * d * 2);
    CxDeviceBuffer g(static_cast<size_t>(S) * f * 2), u(static_cast<size_t>(S) * f * 2), act(static_cast<size_t>(S) * f * 2);
    const float* tcos = static_cast<const float*>(cos_d) + static_cast<size_t>(hw) * hd;
    const float* tsin = static_cast<const float*>(sin_d) + static_cast<size_t>(hw) * hd;
    double scale = 1.0 / std::sqrt(static_cast<double>(hd));

    for (const auto& tb : dit_.tblocks) {
      err_.check(coffin_moss_rms_norm_bf16(text.ptr(), tb.norm1, n.ptr(), S, d, 1e-6, st_, err_.buf, 512), "tb n1");
      gemm_pad8(n.ptr(), tb.q, q.ptr(), S, d, d, xp_tmp, yp_tmp);
      err_.check(coffin_moss_add_bias(q.ptr(), tb.qb, d, static_cast<long long>(S) * d, CX_KBF16, st_, err_.buf, 512), "tb qb");
      gemm_pad8(n.ptr(), tb.k, k.ptr(), S, d, d, xp_tmp, yp_tmp);
      err_.check(coffin_moss_add_bias(k.ptr(), tb.kb, d, static_cast<long long>(S) * d, CX_KBF16, st_, err_.buf, 512), "tb kb");
      gemm_pad8(n.ptr(), tb.v, v.ptr(), S, d, d, xp_tmp, yp_tmp);
      err_.check(coffin_moss_add_bias(v.ptr(), tb.vb, d, static_cast<long long>(S) * d, CX_KBF16, st_, err_.buf, 512), "tb vb");
      err_.check(coffin_moss_rms_norm_bf16(q.ptr(), tb.q_norm, qn.ptr(), S * nh, hd, 1e-6, st_, err_.buf, 512), "tb qn");
      err_.check(coffin_moss_rms_norm_bf16(k.ptr(), tb.k_norm, kn.ptr(), S * nh, hd, 1e-6, st_, err_.buf, 512), "tb kn");
      err_.check(coffin_moss_rope_apply_bf16(qn.ptr(), kn.ptr(), tcos, tsin, qr.ptr(), kr.ptr(), S, nh, nh, hd, hd, st_, err_.buf, 512), "tb rope");
      err_.check(coffin_flash_attn_bf16(qr.ptr(), kr.ptr(), v.ptr(), ao.ptr(), 1, S, nh, d, d, d, d, scale, 0, st_, err_.buf, 512), "tb fa");
      gemm_pad8(ao.ptr(), tb.proj, y.ptr(), S, d, d, xp_tmp, yp_tmp);
      err_.check(coffin_moss_add_bias(y.ptr(), tb.projb, d, static_cast<long long>(S) * d, CX_KBF16, st_, err_.buf, 512), "tb pb");
      err_.check(coffin_moss_res(text.ptr(), y.ptr(), nullptr, d, static_cast<long long>(S) * d, CX_KBF16, 1, st_, err_.buf, 512), "tb r1");

      err_.check(coffin_moss_rms_norm_bf16(text.ptr(), tb.norm2, n.ptr(), S, d, 1e-6, st_, err_.buf, 512), "tb n2");
      gemm_pad8(n.ptr(), tb.fg, g.ptr(), S, f, d, xp_tmp, yp_tmp);
      if (tb.fgb) err_.check(coffin_moss_add_bias(g.ptr(), tb.fgb, f, static_cast<long long>(S) * f, CX_KBF16, st_, err_.buf, 512), "tb fgb");
      gemm_pad8(n.ptr(), tb.fu, u.ptr(), S, f, d, xp_tmp, yp_tmp);
      if (tb.fub) err_.check(coffin_moss_add_bias(u.ptr(), tb.fub, f, static_cast<long long>(S) * f, CX_KBF16, st_, err_.buf, 512), "tb fub");
      err_.check(coffin_moss_situ(u.ptr(), g.ptr(), act.ptr(), static_cast<long long>(S) * f, CX_KBF16, st_, err_.buf, 512), "tb situ");
      gemm_pad8(act.ptr(), tb.fd, y.ptr(), S, d, f, xp_tmp, yp_tmp);
      if (tb.fdb) err_.check(coffin_moss_add_bias(y.ptr(), tb.fdb, d, static_cast<long long>(S) * d, CX_KBF16, st_, err_.buf, 512), "tb fdb");
      err_.check(coffin_moss_res(text.ptr(), y.ptr(), nullptr, d, static_cast<long long>(S) * d, CX_KBF16, 1, st_, err_.buf, 512), "tb r2");
    }
    return text;
  }

  CxDeviceBuffer compute_mod(float sigma) {
    int half = dit_.freq / 2, d = dit_.dim;
    std::vector<uint16_t> emb(dit_.freq);
    for (int j = 0; j < half; ++j) {
      double freq = std::pow(10000.0, -static_cast<double>(j) / static_cast<double>(half));
      double ph = static_cast<double>(sigma) * freq;
      emb[j] = f32_to_bf16_rn(static_cast<float>(std::cos(ph)));
      emb[half + j] = f32_to_bf16_rn(static_cast<float>(std::sin(ph)));
    }
    CxDeviceBuffer ed(emb.size() * 2), t0(d * 2), t1(d * 2), t2(d * 2), all8(8 * d * 2);
    ed.copy_host_to_device_async(emb.data(), emb.size() * 2, st_);
    cublas_.bf16_nk(ed.ptr(), dit_.t0w, t0.ptr(), 1, d, dit_.freq, dit_.freq, dit_.freq, d, false, st_);
    err_.check(coffin_moss_add_bias(t0.ptr(), dit_.t0b, d, d, CX_KBF16, st_, err_.buf, 512), "t0b");
    err_.check(coffin_moss_silu(t0.ptr(), t1.ptr(), d, CX_KBF16, st_, err_.buf, 512), "tsilu");
    cublas_.bf16_nk(t1.ptr(), dit_.t2w, t2.ptr(), 1, d, d, d, d, d, false, st_);
    err_.check(coffin_moss_add_bias(t2.ptr(), dit_.t2b, d, d, CX_KBF16, st_, err_.buf, 512), "t2b");
    cublas_.bf16_nk(t2.ptr(), dit_.mod_all_w, all8.ptr(), 1, 8 * d, d, d, d, 8 * d, false, st_);
    err_.check(coffin_moss_add_bias(all8.ptr(), dit_.mod_all_b, 8 * d, 8 * d, CX_KBF16, st_, err_.buf, 512), "modb");
    return all8;
  }

  void run_dit_single(DitScratch& sc, int s, const void* cos_d, const void* sin_d,
                      const void* all8, const std::vector<int>& skip) {
    int d = dit_.dim, f = dit_.ffn, nh = dit_.nh, d_ld = dit_.d_ld, f_ld = dit_.f_ld;
    int m_pad = pad8(s);
    const uint16_t* m0 = static_cast<const uint16_t*>(all8);
    const uint16_t *shift_a = m0, *scale_a = m0 + d, *gate_a = m0 + 2 * d;
    const uint16_t *shift_f = m0 + 3 * d, *scale_f = m0 + 4 * d, *gate_f = m0 + 5 * d;
    double scale = 1.0 / std::sqrt(static_cast<double>(dit_.hd));

    std::vector<const DitLayerGpu*> active;
    for (int i = 0; i < dit_.nl; ++i) {
      if (std::find(skip.begin(), skip.end(), i) == skip.end()) active.push_back(&dit_.layers[i]);
    }
    if (active.empty()) return;
    err_.check(coffin_moss_rms_modulate(sc.x, active[0]->norm1, scale_a, shift_a, sc.y_pad, s, d, d_ld, 1e-6, st_, err_.buf, 512), "rms_mod0");
    for (size_t idx = 0; idx < active.size(); ++idx) {
      const DitLayerGpu& L = *active[idx];
      cublas_.bf16_nk(sc.y_pad, L.qkv, sc.qkv, m_pad, 3 * d, d, d_ld, d_ld, 3 * d, false, st_);
      err_.check(coffin_moss_qkv_norm_rope_fast(sc.qkv, L.q_norm, L.k_norm, cos_d, sin_d, s, nh, 3 * d, 1e-6, st_, err_.buf, 512), "qkv_nr");
      const uint16_t* qp = static_cast<const uint16_t*>(sc.qkv);
      err_.check(coffin_flash_attn_bf16(qp, qp + d, qp + 2 * d, sc.attn_pad, 1, s, nh, 3 * d, 3 * d, 3 * d, d_ld, scale, 0, st_, err_.buf, 512), "fa");
      cublas_.bf16_nk(sc.attn_pad, L.o, sc.o_out, m_pad, d, d, d_ld, d_ld, d, false, st_);
      err_.check(coffin_moss_res_rms_modulate(sc.x, sc.o_out, gate_a, L.norm2, scale_f, shift_f, sc.y_pad, s, d, d_ld, 1e-6, st_, err_.buf, 512), "res_rm1");
      cublas_.bf16_nk(sc.y_pad, L.ffn_ug, sc.ug, m_pad, 2 * f, d, d_ld, d_ld, 2 * f, false, st_);
      if (down_i8_) {
        err_.check(coffin_moss_situ_quant_i8(sc.ug, sc.situ_q, sc.situ_s, s, f, f, st_, err_.buf, 512), "situ_qi8");
        cublas_.i8_nn(sc.situ_q, L.ffn_down_kn, sc.ffn_acc, m_pad, d, f, f, d + 32, st_);
        if (idx + 1 < active.size()) {
          err_.check(coffin_moss_i32_strided_res_rms_mod(sc.x, sc.ffn_acc, sc.situ_s, L.ffn_down_s, gate_f,
                                                         active[idx + 1]->norm1, scale_a, shift_a, sc.y_pad,
                                                         s, d, d + 32, d_ld, 1e-6, st_, err_.buf, 512), "i32_rrm");
        } else {
          err_.check(coffin_moss_i32_strided_res_rms_mod(sc.x, sc.ffn_acc, sc.situ_s, L.ffn_down_s, gate_f,
                                                         nullptr, nullptr, nullptr, nullptr,
                                                         s, d, d + 32, d_ld, 1e-6, st_, err_.buf, 512), "i32_r");
        }
      } else {
        err_.check(coffin_moss_situ_fused(sc.ug, sc.situ_pad, s, f, f_ld, st_, err_.buf, 512), "situ");
        cublas_.bf16_nk(sc.situ_pad, L.ffn_down, sc.ffn_out, m_pad, d, f, f_ld, f_ld, d, false, st_);
        if (idx + 1 < active.size()) {
          err_.check(coffin_moss_res_rms_modulate(sc.x, sc.ffn_out, gate_f, active[idx + 1]->norm1, scale_a, shift_a, sc.y_pad, s, d, d_ld, 1e-6, st_, err_.buf, 512), "res_rm2");
        } else {
          err_.check(coffin_moss_res(sc.x, sc.ffn_out, gate_f, d, static_cast<long long>(s) * d, CX_KBF16, 1, st_, err_.buf, 512), "res_end");
        }
      }
    }
  }

  void run_dit_batched(DitScratch& sc, int s_c, int s_u,
                       const void* cos_c, const void* sin_c,
                       const void* cos_both, const void* sin_both,
                       const void* all8, int skip_layer) {
    int d = dit_.dim, f = dit_.ffn, nh = dit_.nh, d_ld = dit_.d_ld, f_ld = dit_.f_ld;
    int s_tot = s_c + s_u;
    int m_pad = pad8(s_tot);
    int mc_pad = pad8(s_c);
    const uint16_t* m0 = static_cast<const uint16_t*>(all8);
    const uint16_t *shift_a = m0, *scale_a = m0 + d, *gate_a = m0 + 2 * d;
    const uint16_t *shift_f = m0 + 3 * d, *scale_f = m0 + 4 * d, *gate_f = m0 + 5 * d;
    double scale = 1.0 / std::sqrt(static_cast<double>(dit_.hd));
    const uint16_t* qkv_u = static_cast<const uint16_t*>(sc.qkv) + static_cast<size_t>(s_c) * 3 * d;
    uint16_t* attn_u = static_cast<uint16_t*>(sc.attn_pad) + static_cast<size_t>(s_c) * d_ld;

    bool norm1_ready = false;
    for (int i = 0; i < dit_.nl; ++i) {
      const DitLayerGpu& L = dit_.layers[i];
      if (i == skip_layer) {
        err_.check(coffin_moss_rms_modulate(sc.x, L.norm1, scale_a, shift_a, sc.y_pad, s_c, d, d_ld, 1e-6, st_, err_.buf, 512), "sk rm0");
        cublas_.bf16_nk(sc.y_pad, L.qkv, sc.qkv, mc_pad, 3 * d, d, d_ld, d_ld, 3 * d, false, st_);
        err_.check(coffin_moss_qkv_norm_rope_fast(sc.qkv, L.q_norm, L.k_norm, cos_c, sin_c, s_c, nh, 3 * d, 1e-6, st_, err_.buf, 512), "sk qkvnr");
        const uint16_t* qp = static_cast<const uint16_t*>(sc.qkv);
        err_.check(coffin_flash_attn_bf16(qp, qp + d, qp + 2 * d, sc.attn_pad, 1, s_c, nh, 3 * d, 3 * d, 3 * d, d_ld, scale, 0, st_, err_.buf, 512), "sk fa");
        cublas_.bf16_nk(sc.attn_pad, L.o, sc.o_out, mc_pad, d, d, d_ld, d_ld, d, false, st_);
        err_.check(coffin_moss_res_rms_modulate(sc.x, sc.o_out, gate_a, L.norm2, scale_f, shift_f, sc.y_pad, s_c, d, d_ld, 1e-6, st_, err_.buf, 512), "sk rrm1");
        cublas_.bf16_nk(sc.y_pad, L.ffn_ug, sc.ug, mc_pad, 2 * f, d, d_ld, d_ld, 2 * f, false, st_);
        if (down_i8_) {
          err_.check(coffin_moss_situ_quant_i8(sc.ug, sc.situ_q, sc.situ_s, s_c, f, f, st_, err_.buf, 512), "sk sq");
          cublas_.i8_nn(sc.situ_q, L.ffn_down_kn, sc.ffn_acc, mc_pad, d, f, f, d + 32, st_);
          err_.check(coffin_moss_i32_strided_res_rms_mod(sc.x, sc.ffn_acc, sc.situ_s, L.ffn_down_s, gate_f, nullptr, nullptr, nullptr, nullptr, s_c, d, d + 32, d_ld, 1e-6, st_, err_.buf, 512), "sk i32r");
        } else {
          err_.check(coffin_moss_situ_fused(sc.ug, sc.situ_pad, s_c, f, f_ld, st_, err_.buf, 512), "sk situ");
          cublas_.bf16_nk(sc.situ_pad, L.ffn_down, sc.ffn_out, mc_pad, d, f, f_ld, f_ld, d, false, st_);
          err_.check(coffin_moss_res(sc.x, sc.ffn_out, gate_f, d, static_cast<long long>(s_c) * d, CX_KBF16, 1, st_, err_.buf, 512), "sk res");
        }
        norm1_ready = false;
        continue;
      }
      if (!norm1_ready) {
        err_.check(coffin_moss_rms_modulate(sc.x, L.norm1, scale_a, shift_a, sc.y_pad, s_tot, d, d_ld, 1e-6, st_, err_.buf, 512), "b rm0");
      }
      cublas_.bf16_nk(sc.y_pad, L.qkv, sc.qkv, m_pad, 3 * d, d, d_ld, d_ld, 3 * d, false, st_);
      err_.check(coffin_moss_qkv_norm_rope_fast(sc.qkv, L.q_norm, L.k_norm, cos_both, sin_both, s_tot, nh, 3 * d, 1e-6, st_, err_.buf, 512), "b qkvnr");
      const uint16_t* qp = static_cast<const uint16_t*>(sc.qkv);
      err_.check(coffin_flash_attn_bf16(qp, qp + d, qp + 2 * d, sc.attn_pad, 1, s_c, nh, 3 * d, 3 * d, 3 * d, d_ld, scale, 0, st_, err_.buf, 512), "b fac");
      err_.check(coffin_flash_attn_bf16(qkv_u, qkv_u + d, qkv_u + 2 * d, attn_u, 1, s_u, nh, 3 * d, 3 * d, 3 * d, d_ld, scale, 0, st_, err_.buf, 512), "b fau");
      cublas_.bf16_nk(sc.attn_pad, L.o, sc.o_out, m_pad, d, d, d_ld, d_ld, d, false, st_);
      err_.check(coffin_moss_res_rms_modulate(sc.x, sc.o_out, gate_a, L.norm2, scale_f, shift_f, sc.y_pad, s_tot, d, d_ld, 1e-6, st_, err_.buf, 512), "b rrm1");
      cublas_.bf16_nk(sc.y_pad, L.ffn_ug, sc.ug, m_pad, 2 * f, d, d_ld, d_ld, 2 * f, false, st_);
      bool fuse_next = (i + 1 < dit_.nl) && (i + 1 != skip_layer);
      if (down_i8_) {
        err_.check(coffin_moss_situ_quant_i8(sc.ug, sc.situ_q, sc.situ_s, s_tot, f, f, st_, err_.buf, 512), "b sq");
        cublas_.i8_nn(sc.situ_q, L.ffn_down_kn, sc.ffn_acc, m_pad, d, f, f, d + 32, st_);
        if (fuse_next) {
          err_.check(coffin_moss_i32_strided_res_rms_mod(sc.x, sc.ffn_acc, sc.situ_s, L.ffn_down_s, gate_f, dit_.layers[i + 1].norm1, scale_a, shift_a, sc.y_pad, s_tot, d, d + 32, d_ld, 1e-6, st_, err_.buf, 512), "b i32rrm");
          norm1_ready = true;
        } else {
          err_.check(coffin_moss_i32_strided_res_rms_mod(sc.x, sc.ffn_acc, sc.situ_s, L.ffn_down_s, gate_f, nullptr, nullptr, nullptr, nullptr, s_tot, d, d + 32, d_ld, 1e-6, st_, err_.buf, 512), "b i32r");
          norm1_ready = false;
        }
      } else {
        err_.check(coffin_moss_situ_fused(sc.ug, sc.situ_pad, s_tot, f, f_ld, st_, err_.buf, 512), "b situ");
        cublas_.bf16_nk(sc.situ_pad, L.ffn_down, sc.ffn_out, m_pad, d, f, f_ld, f_ld, d, false, st_);
        if (fuse_next) {
          err_.check(coffin_moss_res_rms_modulate(sc.x, sc.ffn_out, gate_f, dit_.layers[i + 1].norm1, scale_a, shift_a, sc.y_pad, s_tot, d, d_ld, 1e-6, st_, err_.buf, 512), "b rrm2");
          norm1_ready = true;
        } else {
          err_.check(coffin_moss_res(sc.x, sc.ffn_out, gate_f, d, static_cast<long long>(s_tot) * d, CX_KBF16, 1, st_, err_.buf, 512), "b res");
          norm1_ready = false;
        }
      }
    }
  }

  void head_out(const void* x_img, int hw, const void* all8, void* y_buf, void* out_bf) {
    int d = dit_.dim, ch = dit_.ch;
    const uint16_t* hshift = static_cast<const uint16_t*>(all8) + 6 * d;
    const uint16_t* hscale = static_cast<const uint16_t*>(all8) + 7 * d;
    err_.check(coffin_moss_rms_modulate(x_img, dit_.fn, hscale, hshift, y_buf, hw, d, d, 1e-6, st_, err_.buf, 512), "head rm");
    cublas_.bf16_nk(y_buf, dit_.fl, out_bf, pad8(hw), ch, d, d, d, ch, false, st_);
  }

  // ---- FLUX.2 VAE load & forward ------------------------------------------

  void ensure_vae() {
    if (vae_.loaded) return;
    std::string dir = root_ + "/vae";
    Json cfg = load_json_file(dir + "/config.json");
    vae_.groups = cfg.get_int("norm_num_groups", 32);
    vae_.use_bf16 = vae_bf16_;
    RawShards sh(dir);

    auto up_f32 = [&](const std::string& name) -> std::pair<void*, int> {
      auto v = sh.read_f32(name);
      return {upload_vec(vae_.arena, v.data(), v.size() * 4, st_, hb0_), static_cast<int>(v.size())};
    };
    auto load_norm = [&](const std::string& p) -> VaeNormGpu {
      VaeNormGpu n;
      n.g = up_f32(p + ".weight").first;
      n.b = up_f32(p + ".bias").first;
      return n;
    };
    auto load_conv = [&](const std::string& p, bool scale_q = false, bool force_f32 = false) -> VaeConvGpu {
      VaeConvGpu c;
      const ShardEntry& se = sh.get(p + ".weight");
      c.cout = static_cast<int>(se.shape[0]);
      c.cin = static_cast<int>(se.shape[1]);
      c.ks = (se.shape.size() >= 3) ? static_cast<int>(se.shape[2]) : 1;
      auto w = sh.read_f32(p + ".weight");
      auto b = sh.read_f32(p + ".bias");
      if (scale_q) {
        float sc = 1.0f / std::sqrt(static_cast<float>(c.cout));
        for (auto& x : w) x *= sc;
        for (auto& x : b) x *= sc;
      }
      c.w = upload_vec(vae_.arena, w.data(), w.size() * 4, st_, hb0_);
      c.b = upload_vec(vae_.arena, b.data(), b.size() * 4, st_, hb0_);
      if (c.ks == 3) {
        int k = 9 * c.cin;
        int ld = (k % 128 == 0) ? (k + 32) : k;
        int cpad = pad8(c.cout);
        c.w9_ld = ld; c.w9_cout_pad = cpad;
        bool use_bf = vae_.use_bf16 && !force_f32;
        if (use_bf) {
          c.w9_bf16 = vae_.arena.alloc_zero(static_cast<size_t>(cpad) * ld * 2, st_);
          err_.check(coffin_moss_w9(c.w, c.w9_bf16, c.cin, c.cout, ld, CX_KBF16, st_, err_.buf, 512), "vae w9 bf16");
        } else {
          c.w9_f32 = vae_.arena.alloc_zero(static_cast<size_t>(cpad) * ld * 4, st_);
          err_.check(coffin_moss_w9(c.w, c.w9_f32, c.cin, c.cout, ld, CX_KF32, st_, err_.buf, 512), "vae w9 f32");
        }
      }
      return c;
    };
    auto load_res = [&](const std::string& p) -> VaeResGpu {
      VaeResGpu r;
      r.n1 = load_norm(p + ".norm1"); r.n2 = load_norm(p + ".norm2");
      r.c1 = load_conv(p + ".conv1"); r.c2 = load_conv(p + ".conv2");
      if (sh.has(p + ".conv_shortcut.weight")) { r.sc = load_conv(p + ".conv_shortcut"); r.has_sc = true; }
      return r;
    };

    vae_.pq = load_conv("post_quant_conv");
    vae_.in = load_conv("decoder.conv_in");
    vae_.mid0 = load_res("decoder.mid_block.resnets.0");
    vae_.mid1 = load_res("decoder.mid_block.resnets.1");
    vae_.attn.norm = load_norm("decoder.mid_block.attentions.0.group_norm");
    vae_.attn.q = load_conv("decoder.mid_block.attentions.0.to_q", true);
    vae_.attn.k = load_conv("decoder.mid_block.attentions.0.to_k");
    vae_.attn.v = load_conv("decoder.mid_block.attentions.0.to_v");
    vae_.attn.o = load_conv("decoder.mid_block.attentions.0.to_out.0");
    for (int b = 0; b < 4; ++b) {
      VaeUpGpu ub;
      for (int r = 0; r < 3; ++r)
        ub.resnets.push_back(load_res("decoder.up_blocks." + std::to_string(b) + ".resnets." + std::to_string(r)));
      std::string uk = "decoder.up_blocks." + std::to_string(b) + ".upsamplers.0.conv";
      if (sh.has(uk + ".weight")) { ub.up = load_conv(uk); ub.has_up = true; }
      vae_.up.push_back(std::move(ub));
    }
    vae_.no = load_norm("decoder.conv_norm_out");
    vae_.out = load_conv("decoder.conv_out", false, true);
    auto bm = up_f32("bn.running_mean");
    auto bv = up_f32("bn.running_var");
    vae_.bn_mean = bm.first; vae_.bn_var = bv.first; vae_.bn_len = bm.second;
    vae_.gn_stats = vae_.arena.alloc(static_cast<size_t>(vae_.groups) * 2 * 4);
    dev_.synchronize();
    vae_.loaded = true;
    std::cout << "[moss-corex] vae loaded: prec=" << (vae_.use_bf16 ? "bf16" : "f32")
              << ", " << (vae_.arena.used_bytes() / (1024.0 * 1024.0)) << " MiB VRAM\n";
  }

  CxDeviceBuffer vae_conv(const void* x, int H, int W, const VaeConvGpu& c, bool force_f32 = false) {
    int hw = H * W;
    CxDeviceBuffer out(static_cast<size_t>(c.cout) * hw * 4);
    if (c.ks == 1) {
      cublas_.f32_nn(c.w, x, out.ptr(), c.cout, hw, c.cin, c.cin, hw, hw, st_);
      err_.check(coffin_moss_add_bias_ch(out.ptr(), c.b, c.cout, hw, st_, err_.buf, 512), "vae 1x1 b");
      return out;
    }
    bool use_bf = vae_.use_bf16 && !force_f32 && c.w9_bf16 != nullptr;
    int seg = std::min(hw, (c.cin <= 192) ? 16384 : 8192);
    int seg_pad = pad8(seg);
    int k = 9 * c.cin, ld = c.w9_ld, cpad = c.w9_cout_pad;
    size_t esz = use_bf ? 2 : 4;
    CxDeviceBuffer a_buf(static_cast<size_t>(seg_pad) * ld * esz);
    CxDeviceBuffer tmp(static_cast<size_t>(cpad) * seg_pad * esz);
    for (int off = 0; off < hw; off += seg) {
      int cur = std::min(seg, hw - off);
      int cur_pad = pad8(cur);
      err_.check(coffin_moss_im2col9(x, a_buf.ptr(), c.cin, H, W, off, cur, ld, use_bf ? CX_KBF16 : CX_KF32, st_, err_.buf, 512), "im2col9");
      // tmp[cpad, cur_pad] = w9[cpad, k] @ a_buf[cur_pad, k]^T，直接对齐 blit_cols 行主序 [Cout, cur_pad]。
      if (use_bf) {
        cublas_.bf16_nk(c.w9_bf16, a_buf.ptr(), tmp.ptr(), cpad, cur_pad, k, ld, ld, cur_pad, false, st_);
      } else {
        cublas_.f32_nk(c.w9_f32, a_buf.ptr(), tmp.ptr(), cpad, cur_pad, k, ld, ld, cur_pad, st_);
      }
      err_.check(coffin_moss_blit_cols(tmp.ptr(), c.b, out.ptr(), c.cout, cur_pad, cur, off, hw, use_bf ? CX_KBF16 : CX_KF32, st_, err_.buf, 512), "blit_cols");
    }
    return out;
  }

  CxDeviceBuffer vae_gn(const void* x, int C, int H, int W, const VaeNormGpu& n, bool silu) {
    CxDeviceBuffer out(static_cast<size_t>(C) * H * W * 4);
    err_.check(coffin_moss_groupnorm_fast(x, n.g, n.b, out.ptr(), vae_.gn_stats, C, H, W, vae_.groups, 1e-6, silu ? 1 : 0, st_, err_.buf, 512), "vae gn");
    return out;
  }

  CxDeviceBuffer vae_resnet(CxDeviceBuffer& x, int Cin, int H, int W, const VaeResGpu& r) {
    auto g1 = vae_gn(x.ptr(), Cin, H, W, r.n1, true);
    auto h1 = vae_conv(g1.ptr(), H, W, r.c1);
    auto g2 = vae_gn(h1.ptr(), r.c1.cout, H, W, r.n2, true);
    auto h2 = vae_conv(g2.ptr(), H, W, r.c2);
    CxDeviceBuffer base = r.has_sc ? vae_conv(x.ptr(), H, W, r.sc) : std::move(x);
    err_.check(coffin_moss_res(base.ptr(), h2.ptr(), nullptr, r.c2.cout, static_cast<long long>(r.c2.cout) * H * W, CX_KF32, 1, st_, err_.buf, 512), "vae res");
    return base;
  }

  CxDeviceBuffer vae_attn(CxDeviceBuffer& x, int C, int H, int W, const VaeAttnGpu& a) {
    int n = H * W;
    auto gn = vae_gn(x.ptr(), C, H, W, a.norm, false);
    CxDeviceBuffer xn(static_cast<size_t>(n) * C * 4);
    err_.check(coffin_moss_transpose(gn.ptr(), xn.ptr(), C, n, CX_KF32, st_, err_.buf, 512), "vaet1");
    CxDeviceBuffer q(static_cast<size_t>(n) * C * 4), k(static_cast<size_t>(n) * C * 4), v(static_cast<size_t>(n) * C * 4);
    int np = pad8(n);
    CxDeviceBuffer xnp(static_cast<size_t>(np) * C * 4);
    xnp.zero_async(xnp.bytes(), st_);
    checkCx(detail::cudaMemcpyAsync(xnp.ptr(), xn.ptr(), static_cast<size_t>(n) * C * 4, CX_MEMCPY_DEVICE_TO_DEVICE, st_), "vaep");
    auto lin = [&](const VaeConvGpu& cv, void* out) {
      CxDeviceBuffer tmp(static_cast<size_t>(np) * C * 4);
      cublas_.f32_nk(xnp.ptr(), cv.w, tmp.ptr(), np, C, C, C, C, C, st_);
      checkCx(detail::cudaMemcpyAsync(out, tmp.ptr(), static_cast<size_t>(n) * C * 4, CX_MEMCPY_DEVICE_TO_DEVICE, st_), "vael");
      err_.check(coffin_moss_add_bias(out, cv.b, C, static_cast<long long>(n) * C, CX_KF32, st_, err_.buf, 512), "vaeb");
    };
    lin(a.q, q.ptr()); lin(a.k, k.ptr()); lin(a.v, v.ptr());
    CxDeviceBuffer qt(static_cast<size_t>(C) * n * 4), kt(static_cast<size_t>(C) * n * 4), probs(static_cast<size_t>(C) * C * 4);
    err_.check(coffin_moss_transpose(q.ptr(), qt.ptr(), n, C, CX_KF32, st_, err_.buf, 512), "vaeqt");
    err_.check(coffin_moss_transpose(k.ptr(), kt.ptr(), n, C, CX_KF32, st_, err_.buf, 512), "vaekt");
    cublas_.f32_nk(qt.ptr(), kt.ptr(), probs.ptr(), C, C, n, n, n, C, st_);
    err_.check(coffin_moss_softmax(probs.ptr(), C, C, CX_KF32, st_, err_.buf, 512), "vaesm");
    CxDeviceBuffer vo(static_cast<size_t>(n) * C * 4), og(static_cast<size_t>(n) * C * 4), ogt(static_cast<size_t>(C) * n * 4);
    cublas_.f32_nn(v.ptr(), probs.ptr(), vo.ptr(), n, C, C, C, C, C, st_);
    CxDeviceBuffer vop(static_cast<size_t>(np) * C * 4);
    vop.zero_async(vop.bytes(), st_);
    checkCx(detail::cudaMemcpyAsync(vop.ptr(), vo.ptr(), static_cast<size_t>(n) * C * 4, CX_MEMCPY_DEVICE_TO_DEVICE, st_), "vaevop");
    CxDeviceBuffer ogp(static_cast<size_t>(np) * C * 4);
    cublas_.f32_nk(vop.ptr(), a.o.w, ogp.ptr(), np, C, C, C, C, C, st_);
    checkCx(detail::cudaMemcpyAsync(og.ptr(), ogp.ptr(), static_cast<size_t>(n) * C * 4, CX_MEMCPY_DEVICE_TO_DEVICE, st_), "vaeog");
    err_.check(coffin_moss_add_bias(og.ptr(), a.o.b, C, static_cast<long long>(n) * C, CX_KF32, st_, err_.buf, 512), "vaeob");
    err_.check(coffin_moss_transpose(og.ptr(), ogt.ptr(), n, C, CX_KF32, st_, err_.buf, 512), "vaeogt");
    err_.check(coffin_moss_res(x.ptr(), ogt.ptr(), nullptr, C, static_cast<long long>(C) * n, CX_KF32, 1, st_, err_.buf, 512), "vaeres");
    return std::move(x);
  }

  Tensor decode_latent_dev(const void* z_nchw, int C4, int H0, int W0) {
    int C = C4 / 4, H = H0 * 2, W = W0 * 2;
    CxDeviceBuffer unp(static_cast<size_t>(C) * H * W * 4);
    err_.check(coffin_moss_denorm_unpatch(z_nchw, vae_.bn_mean, vae_.bn_var, unp.ptr(), C4, H0, W0, vae_.bn_len, st_, err_.buf, 512), "denorm_unpatch");
    CxDeviceBuffer x = vae_conv(unp.ptr(), H, W, vae_.pq);
    x = vae_conv(x.ptr(), H, W, vae_.in);
    int curC = vae_.in.cout;
    x = vae_resnet(x, curC, H, W, vae_.mid0);
    x = vae_attn(x, curC, H, W, vae_.attn);
    x = vae_resnet(x, curC, H, W, vae_.mid1);
    for (const auto& ub : vae_.up) {
      for (const auto& r : ub.resnets) {
        x = vae_resnet(x, curC, H, W, r);
        curC = r.c2.cout;
      }
      if (ub.has_up) {
        CxDeviceBuffer up(static_cast<size_t>(curC) * (H * 2) * (W * 2) * 4);
        err_.check(coffin_moss_upsample2x(x.ptr(), up.ptr(), curC, H, W, CX_KF32, st_, err_.buf, 512), "upsample2x");
        H *= 2; W *= 2;
        x = vae_conv(up.ptr(), H, W, ub.up);
      }
    }
    auto gn = vae_gn(x.ptr(), curC, H, W, vae_.no, true);
    auto img_d = vae_conv(gn.ptr(), H, W, vae_.out, true);
    Tensor out({3, H, W}, DType::F32);
    checkCx(detail::cudaMemcpyAsync(out.f32(), img_d.ptr(), static_cast<size_t>(3) * H * W * 4, CX_MEMCPY_DEVICE_TO_HOST, st_), "D2H img");
    dev_.synchronize();
    return out;
  }
};

}  // namespace

std::unique_ptr<MossImageDeviceRunner> create_corex_mossimage_runner(
    const std::string& model_dir, std::string* err) {
  try {
    return std::unique_ptr<MossImageDeviceRunner>(new CorexMossImageRunner(model_dir));
  } catch (const std::exception& e) {
    if (err) *err = std::string("CoreX MOSS-Image runner init failed: ") + e.what();
    return nullptr;
  }
}

}  // namespace coffin

#else  // !COFFIN_HAVE_COREX

namespace coffin {

std::unique_ptr<MossImageDeviceRunner> create_corex_mossimage_runner(
    const std::string& model_dir, std::string* err) {
  (void)model_dir;
  if (err) *err = "CoreX backend not compiled in";
  return nullptr;
}

}  // namespace coffin

#endif  // COFFIN_HAVE_COREX