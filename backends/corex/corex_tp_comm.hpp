// @file corex_tp_comm.hpp
// @brief Single-process multi-GPU tensor-parallel all-reduce transport
//        (peer DMA / bf16 ring / NCCL bf16 / host-pinned fallbacks), the
//        spin barrier that sequences rank launches, and the host-side weight
//        sharding helpers used to build per-rank Qwen4 specs.

#pragma once

#include "corex_backend.hpp"

#ifdef COFFIN_HAVE_COREX

namespace coffin {
namespace corex_detail {

// Multi-GPU TP All-Reduce Bus (single-process peer DMA / BF16 / host)

enum class TpCommMode { Auto, PeerF32, PeerBF16, RingBF16, NcclBF16, HostPinned };

struct TpSpinBarrier {
  std::atomic<int> count{0};
  std::atomic<int> gen{0};
  void wait(int n) {
    if (n <= 1) return;
    int g = gen.load(std::memory_order_acquire);
    if (count.fetch_add(1, std::memory_order_acq_rel) == n - 1) {
      count.store(0, std::memory_order_relaxed);
      gen.store(g + 1, std::memory_order_release);
    } else {
      while (gen.load(std::memory_order_acquire) == g) {
#if defined(__x86_64__)
        __builtin_ia32_pause();
#endif
      }
    }
  }
};

struct TpAllReduceBus {
  static constexpr int MAX_W = 4;
  int world = 1;
  int devs[MAX_W] = {0, 1, 2, 3};
  TpCommMode mode = TpCommMode::PeerF32;
  bool all_p2p = false;

  // Per-rank staging buffers (allocated on each rank's device lazily, grow-only)
  void* send_ptrs[MAX_W][2] = {{nullptr}};
  corex::CxDeviceBuffer bf16_send[MAX_W][2];
  corex::CxDeviceBuffer bf16_out[MAX_W];
  corex::CxDeviceBuffer peer_recv[MAX_W][MAX_W];
  corex::CxPinnedBuffer host_in[MAX_W];
  std::vector<float> host_sum;
  corex::CxPinnedBuffer decode_sum;
  static constexpr int kDecodeWidth = 2048;
  corex::CxPinnedBuffer mapped_host[MAX_W];
  // [reading device][contributing rank], always a local mapping of host memory.
  float* mapped_device[MAX_W][MAX_W] = {};
  bool mapped_decode = false;
  int decode_vocab = 0;  // nonzero when all ranks see the same decode residual
  CXevent ev_ready[MAX_W][2] = {{nullptr}};
  CXevent ev_done[MAX_W][2] = {{nullptr}};
  uint64_t step_seq[MAX_W] = {0};
  std::mutex alloc_mu;

  // Dynamic NCCL loader (libnccl.so.2 on CoreX 3.2.1; zero hard link dependency!)
  using NcclInitAllFn = int (*)(void**, int, const int*);
  using NcclAllReduceFn = int (*)(const void*, void*, size_t, int, int, void*, void*);
  using NcclDestroyFn = int (*)(void*);
  void* nccl_lib = nullptr;
  NcclInitAllFn nccl_init_all = nullptr;
  NcclAllReduceFn nccl_all_reduce = nullptr;
  NcclDestroyFn nccl_destroy = nullptr;
  void* nccl_comms[MAX_W] = {nullptr};
  bool nccl_ok = false;
  static constexpr int CX_NCCL_BF16 = 9;
  static constexpr int CX_NCCL_SUM = 0;

  TpSpinBarrier b1, b2;

  ~TpAllReduceBus() {
    if (nccl_ok && nccl_destroy) {
      for (int r = 0; r < world; ++r) {
        corex::detail::cudaSetDevice(devs[r]);
        corex::detail::cudaDeviceSynchronize();
        if (nccl_comms[r]) { nccl_destroy(nccl_comms[r]); nccl_comms[r] = nullptr; }
      }
    }
    // Intentionally do not dlclose libnccl.so: CoreX runtime/NCCL registers process-exit hooks.
    nccl_lib = nullptr;
    for (int r = 0; r < world; ++r) {
      corex::detail::cudaSetDevice(devs[r]);
      for (int p = 0; p < 2; ++p) {
        if (ev_ready[r][p]) { corex::detail::cudaEventDestroy(ev_ready[r][p]); ev_ready[r][p] = nullptr; }
        if (ev_done[r][p]) { corex::detail::cudaEventDestroy(ev_done[r][p]); ev_done[r][p] = nullptr; }
      }
    }
  }

  void try_init_nccl() {
    const char* paths[] = {"/usr/local/corex/lib64/libnccl.so.2",
                           "/usr/local/corex/lib64/libnccl.so",
                           "libnccl.so.2", "libnccl.so", nullptr};
    for (int i = 0; paths[i]; ++i) {
      void* h = dlopen(paths[i], RTLD_LAZY | RTLD_LOCAL);
      if (!h) continue;
      auto f_init = reinterpret_cast<NcclInitAllFn>(dlsym(h, "ncclCommInitAll"));
      auto f_ar = reinterpret_cast<NcclAllReduceFn>(dlsym(h, "ncclAllReduce"));
      auto f_ds = reinterpret_cast<NcclDestroyFn>(dlsym(h, "ncclCommDestroy"));
      if (f_init && f_ar && f_ds && f_init(nccl_comms, world, devs) == 0) {
        nccl_lib = h;
        nccl_init_all = f_init;
        nccl_all_reduce = f_ar;
        nccl_destroy = f_ds;
        nccl_ok = true;
        return;
      }
      dlclose(h);
    }
  }

  static TpCommMode parse_mode(bool p2p_ok, bool has_nccl) {
    const char* env = std::getenv("COFFIN_CX_Q4_TP_COMM");
    if (env && *env) {
      if (std::strcmp(env, "nccl_bf16") == 0 || std::strcmp(env, "nccl") == 0) {
        return has_nccl ? TpCommMode::NcclBF16
               : (p2p_ok ? TpCommMode::RingBF16 : TpCommMode::HostPinned);
      }
      if (std::strcmp(env, "ring_bf16") == 0 || std::strcmp(env, "ring") == 0) {
        return p2p_ok ? TpCommMode::RingBF16 : TpCommMode::HostPinned;
      }
      if (std::strcmp(env, "peer_bf16") == 0 || std::strcmp(env, "bf16") == 0) {
        return p2p_ok ? TpCommMode::PeerBF16 : TpCommMode::HostPinned;
      }
      if (std::strcmp(env, "host") == 0) return TpCommMode::HostPinned;
      if (std::strcmp(env, "peer") == 0 || std::strcmp(env, "f32") == 0) {
        return p2p_ok ? TpCommMode::PeerF32 : TpCommMode::HostPinned;
      }
    }
    return (p2p_ok || has_nccl) ? TpCommMode::Auto : TpCommMode::HostPinned;
  }

  void init(int w, const int* dev_ids) {
    world = w;
    for (int r = 0; r < world; ++r) devs[r] = dev_ids[r];
    all_p2p = true;
    for (int i = 0; i < world; ++i) {
      for (int j = 0; j < world; ++j) {
        if (i == j) continue;
        int can = 0;
        if (corex::detail::cudaDeviceCanAccessPeer(&can, devs[i], devs[j]) != 0 || !can) {
          all_p2p = false;
        }
      }
    }
    if (all_p2p) {
      for (int i = 0; i < world; ++i) {
        corex::detail::cudaSetDevice(devs[i]);
        for (int j = 0; j < world; ++j) {
          if (i == j) continue;
          int pe = corex::detail::cudaDeviceEnablePeerAccess(devs[j], 0);
          if (pe != 0 && pe != 704) all_p2p = false;
        }
      }
    }
    for (int r = 0; r < world; ++r) {
      corex::detail::cudaSetDevice(devs[r]);
      step_seq[r] = 0;
      for (int p = 0; p < 2; ++p) {
        corex::checkCx(corex::detail::cudaEventCreateWithFlags(&ev_ready[r][p], 2u), "tp ev_ready");
        corex::checkCx(corex::detail::cudaEventCreateWithFlags(&ev_done[r][p], 2u), "tp ev_done");
      }
    }
    // Load NCCL when world >= 4 (best for large T > 1024 on shared PCIe switch!) or explicitly requested.
    const char* env_c = std::getenv("COFFIN_CX_Q4_TP_COMM");
    const bool want_nccl = (world >= 4) || (env_c && std::strstr(env_c, "nccl") != nullptr);
    if (want_nccl) try_init_nccl();
    mode = parse_mode(all_p2p, nccl_ok);
    std::fprintf(stderr, "[tp%d] init world=%d all_p2p=%d nccl=%d comm=%s\n",
                 world, world, all_p2p ? 1 : 0, nccl_ok ? 1 : 0,
                 mode == TpCommMode::Auto ? (world >= 4 ? "auto(host/ring_bf16/nccl_bf16)" : "auto(host/peer_bf16)")
                 : mode == TpCommMode::NcclBF16 ? "nccl_bf16"
                 : mode == TpCommMode::RingBF16 ? "ring_bf16"
                 : mode == TpCommMode::PeerBF16 ? "peer_bf16"
                 : mode == TpCommMode::PeerF32 ? "peer_f32" : "host");
    std::fflush(stderr);
  }

  // Expose two FP32 host rows per rank to every local device. CoreX does
  // not support passing a raw device address to a kernel on another GPU.
  void init_mapped_decode() {
    constexpr int kCanMapHostMemory = 19;  // cudaDevAttrCanMapHostMemory
    for (int r = 0; r < world; ++r) {
      int can_map = 0;
      if (corex::detail::cudaDeviceGetAttribute(&can_map, kCanMapHostMemory, devs[r]) || !can_map)
        return;
    }
    for (int r = 0; r < world; ++r) {
      corex::checkCx(corex::detail::cudaSetDevice(devs[r]), "tp map device");
      mapped_host[r] = corex::CxPinnedBuffer(2 * kDecodeWidth * sizeof(float),
          corex::CX_HOST_ALLOC_MAPPED | corex::CX_HOST_ALLOC_PORTABLE);
    }
    for (int r = 0; r < world; ++r) {
      corex::checkCx(corex::detail::cudaSetDevice(devs[r]), "tp map reader");
      for (int i = 0; i < world; ++i) {
        void* dev = nullptr;
        corex::checkCx(corex::detail::cudaHostGetDevicePointer(&dev, mapped_host[i].ptr(), 0),
                       "tp map host buffer");
        mapped_device[r][i] = static_cast<float*>(dev);
      }
    }
    mapped_decode = true;
  }

  // Use alternating slots for attention and MLP. The next phase cannot
  // finish its waits until every rank has queued its previous read. This
  // orders reuse of both the row and the event two phases later.
  void reduce_mapped(int rank, int phase, void* out, corex::CXstream st, CxErrBuf& err) {
    corex::checkCx(corex::detail::cudaEventRecord(ev_ready[rank][phase], st), "tp record partial");
    b1.wait(world);
    const float* parts[MAX_W] = {};
    for (int i = 0; i < world; ++i) {
      if (rank != i)
        corex::checkCx(corex::detail::cudaStreamWaitEvent(st, ev_ready[i][phase], 0), "tp wait partial");
      parts[i] = mapped_device[rank][i] + phase * kDecodeWidth;
    }
    err.check(coffin_tp_add_f32(parts[0], parts[1], parts[2], parts[3], out, kDecodeWidth,
                                world, st, err.buf, CX_ERR_LEN), "tp mapped sum");
  }

  void ensure_rank_bufs(int rank, size_t n_elems, TpCommMode eff) {
    corex::detail::cudaSetDevice(devs[rank]);
    if (eff == TpCommMode::PeerF32) {
      const size_t bytes = n_elems * sizeof(float);
      for (int k = 0; k < world; ++k) {
        if (k == rank) continue;
        if (peer_recv[rank][k].bytes() < bytes) peer_recv[rank][k] = corex::CxDeviceBuffer(bytes);
      }
    } else if (eff == TpCommMode::PeerBF16) {
      const size_t bytes = n_elems * sizeof(uint16_t);
      if (bf16_send[rank][0].bytes() < bytes) bf16_send[rank][0] = corex::CxDeviceBuffer(bytes);
      for (int k = 0; k < world; ++k) {
        if (k == rank) continue;
        if (peer_recv[rank][k].bytes() < bytes) peer_recv[rank][k] = corex::CxDeviceBuffer(bytes);
      }
    } else if (eff == TpCommMode::RingBF16) {
      const size_t bytes = n_elems * sizeof(uint16_t);
      if (bf16_send[rank][0].bytes() < bytes) bf16_send[rank][0] = corex::CxDeviceBuffer(bytes);
      if (bf16_out[rank].bytes() < bytes) bf16_out[rank] = corex::CxDeviceBuffer(bytes);
    } else if (eff == TpCommMode::NcclBF16) {
      const size_t bytes = n_elems * sizeof(uint16_t);
      if (bf16_send[rank][0].bytes() < bytes) bf16_send[rank][0] = corex::CxDeviceBuffer(bytes);
      if (bf16_out[rank].bytes() < bytes) bf16_out[rank] = corex::CxDeviceBuffer(bytes);
    } else {
      const size_t bytes = n_elems * sizeof(float);
      if (host_in[rank].bytes() < bytes) host_in[rank] = corex::CxPinnedBuffer(bytes);
      if (rank == 0 && n_elems == 2048 && !decode_sum.ptr())
        decode_sum = corex::CxPinnedBuffer(bytes);
      if (rank == 0 && n_elems != 2048 && host_sum.size() < n_elems) host_sum.resize(n_elems);
    }
  }

  void all_reduce_sum_f32(int rank, void* h_d, int n, corex::CXstream st, CxErrBuf& err) {
    if (world <= 1 || n <= 0) return;
    // Empirically optimal routing on BI-V100 (measured in q4tp0/q4tp2/q4tp4ar):
    //   T <= 16 (n <= 32768)  -> HostPinned parallel CPU sum (51 us @ TP4, 43 us @ TP2, bit-exact!)
    //   W == 2, T > 16        -> PeerBF16 A2A (only 2 unidirectional links, ~75 ms @ T=2041!)
    //   W == 4, 16 < T <=1024 -> RingBF16 RS+AG (76 ms @ T=521 vs 155 ms A2A vs 94 ms NCCL!)
    //   W == 4, T > 1024      -> NcclBF16 (185 ms @ T=2041 vs 213 ms Ring vs 442 ms A2A!)
    TpCommMode eff = mode;
    if (mode == TpCommMode::Auto) {
      if (n <= 32768) eff = TpCommMode::HostPinned;
      else if (world == 2) eff = TpCommMode::PeerBF16;
      else if (n <= 1024 * 2048 || !nccl_ok) eff = TpCommMode::RingBF16;
      else eff = TpCommMode::NcclBF16;
    }
    ensure_rank_bufs(rank, static_cast<size_t>(n), eff);
    const uint64_t seq = step_seq[rank]++;
    const int p = static_cast<int>(seq & 1u);

    if (eff == TpCommMode::PeerF32) {
      const size_t bytes = static_cast<size_t>(n) * sizeof(float);
      send_ptrs[rank][p] = h_d;
      corex::checkCx(corex::detail::cudaEventRecord(ev_ready[rank][p], st), "tp_f32 rec_ready");
      b1.wait(world);
      void* srcs[4] = {h_d, nullptr, nullptr, nullptr};
      int si = 1;
      for (int k = 0; k < world; ++k) {
        if (k == rank) continue;
        corex::checkCx(corex::detail::cudaStreamWaitEvent(st, ev_ready[k][p], 0), "tp_f32 wait_ready");
        corex::checkCx(corex::detail::cudaMemcpyPeerAsync(
                           peer_recv[rank][k].ptr(), devs[rank],
                           send_ptrs[k][p], devs[k], bytes, st),
                       "tp_f32 memcpyPeerAsync");
        srcs[si++] = peer_recv[rank][k].ptr();
      }
      // GPU-side barrier before overwriting h_d (ZERO host sync!).
      corex::checkCx(corex::detail::cudaEventRecord(ev_done[rank][p], st), "tp_f32 rec_done");
      b2.wait(world);
      for (int k = 0; k < world; ++k) {
        if (k == rank) continue;
        corex::checkCx(corex::detail::cudaStreamWaitEvent(st, ev_done[k][p], 0), "tp_f32 wait_done");
      }
      err.check(coffin_tp_add_f32(srcs[0], srcs[1], srcs[2], srcs[3],
                                  h_d, n, world, st, err.buf, CX_ERR_LEN),
                "tp_add_f32");
    } else if (eff == TpCommMode::PeerBF16) {
      const size_t bytes = static_cast<size_t>(n) * sizeof(uint16_t);
      err.check(coffin_tp_f32_to_bf16(h_d, bf16_send[rank][0].ptr(), n, st, err.buf, CX_ERR_LEN),
                "tp_f32_to_bf16");
      send_ptrs[rank][0] = bf16_send[rank][0].ptr();
      corex::checkCx(corex::detail::cudaStreamSynchronize(st), "tp_bf16 sync_pre");
      b1.wait(world);
      void* srcs[4] = {bf16_send[rank][0].ptr(), nullptr, nullptr, nullptr};
      int si = 1;
      for (int k = 0; k < world; ++k) {
        if (k == rank) continue;
        corex::checkCx(corex::detail::cudaMemcpyPeerAsync(
                           peer_recv[rank][k].ptr(), devs[rank],
                           send_ptrs[k][0], devs[k], bytes, st),
                       "tp_bf16 memcpyPeerAsync");
        srcs[si++] = peer_recv[rank][k].ptr();
      }
      err.check(coffin_tp_add_bf16_to_f32(srcs[0], srcs[1], srcs[2], srcs[3],
                                          h_d, n, world, st, err.buf, CX_ERR_LEN),
                "tp_add_bf16_to_f32");
      corex::checkCx(corex::detail::cudaStreamSynchronize(st), "tp_bf16 sync_post");
      b2.wait(world);
    } else if (eff == TpCommMode::RingBF16) {
      // Non-conflicting ring Reduce-Scatter + All-Gather (r -> (r+1)%world).
      const int prev = (rank + world - 1) % world;
      const int chunk = n / world;
      const int rem = n - chunk * world;
      auto chunk_off = [&](int c) { return c * chunk; };
      auto chunk_len = [&](int c) { return (c == world - 1) ? (chunk + rem) : chunk; };
      uint16_t* my_buf = static_cast<uint16_t*>(bf16_send[rank][0].ptr());
      uint16_t* my_tmp = static_cast<uint16_t*>(bf16_out[rank].ptr());
      err.check(coffin_tp_f32_to_bf16(h_d, my_buf, n, st, err.buf, CX_ERR_LEN), "tp_ring f32_to_bf16");
      send_ptrs[rank][0] = my_buf;
      corex::checkCx(corex::detail::cudaStreamSynchronize(st), "tp_ring sync_init");
      b1.wait(world);
      // Reduce-Scatter: W-1 steps
      for (int s = 0; s < world - 1; ++s) {
        const int rc = (rank - s - 1 + world) % world;
        const int off = chunk_off(rc), len = chunk_len(rc);
        const uint16_t* prev_buf = static_cast<const uint16_t*>(send_ptrs[prev][0]);
        corex::checkCx(corex::detail::cudaMemcpyPeerAsync(
                           my_tmp + off, devs[rank], prev_buf + off, devs[prev],
                           static_cast<size_t>(len) * sizeof(uint16_t), st),
                       "tp_ring rs dma");
        err.check(coffin_tp_add_bf16_inplace(my_buf + off, my_tmp + off, len, st, err.buf, CX_ERR_LEN),
                  "tp_ring rs add");
        corex::checkCx(corex::detail::cudaStreamSynchronize(st), "tp_ring rs sync");
        b2.wait(world);
      }
      // All-Gather: W-1 steps
      for (int s = 0; s < world - 1; ++s) {
        const int rc = (rank - s + world) % world;
        const int off = chunk_off(rc), len = chunk_len(rc);
        const uint16_t* prev_buf = static_cast<const uint16_t*>(send_ptrs[prev][0]);
        corex::checkCx(corex::detail::cudaMemcpyPeerAsync(
                           my_buf + off, devs[rank], prev_buf + off, devs[prev],
                           static_cast<size_t>(len) * sizeof(uint16_t), st),
                       "tp_ring ag dma");
        corex::checkCx(corex::detail::cudaStreamSynchronize(st), "tp_ring ag sync");
        b1.wait(world);
      }
      err.check(coffin_tp_bf16_to_f32(my_buf, h_d, n, st, err.buf, CX_ERR_LEN), "tp_ring bf16_to_f32");
      corex::checkCx(corex::detail::cudaStreamSynchronize(st), "tp_ring sync_end");
      b2.wait(world);
    } else if (eff == TpCommMode::NcclBF16) {
      err.check(coffin_tp_f32_to_bf16(h_d, bf16_send[rank][0].ptr(), n, st, err.buf, CX_ERR_LEN),
                "tp_nccl f32_to_bf16");
      const int nrc = nccl_all_reduce(bf16_send[rank][0].ptr(), bf16_out[rank].ptr(),
                                      static_cast<size_t>(n), CX_NCCL_BF16, CX_NCCL_SUM,
                                      nccl_comms[rank], st);
      if (nrc != 0) throw corex::CxError("CoreX ncclAllReduce(BF16) failed rc=" + std::to_string(nrc));
      err.check(coffin_tp_bf16_to_f32(bf16_out[rank].ptr(), h_d, n, st, err.buf, CX_ERR_LEN),
                "tp_nccl bf16_to_f32");
    } else {
      const size_t bytes = static_cast<size_t>(n) * sizeof(float);
      corex::checkCx(corex::detail::cudaMemcpyAsync(host_in[rank].ptr(), h_d, bytes,
                                                    corex::CX_MEMCPY_DEVICE_TO_HOST, st),
                     "tp_host D2H");
      corex::checkCx(corex::detail::cudaStreamSynchronize(st), "tp_host sync_d2h");
      b1.wait(world);
      // The pinned buffer has fixed capacity. The next D2H sync and b1 barrier
      // protect it from reuse until every rank has consumed the preceding sum.
      const bool single = n == 2048;
      auto* sum = single ? static_cast<float*>(decode_sum.ptr()) : host_sum.data();
      const int chunk = (n + world - 1) / world;
      const int i0 = rank * chunk;
      const int i1 = std::min(n, i0 + chunk);
      const float* p0 = static_cast<const float*>(host_in[0].ptr());
      const float* p1 = static_cast<const float*>(host_in[1].ptr());
      if (world == 2) {
        for (int i = i0; i < i1; ++i) sum[i] = p0[i] + p1[i];
      } else {
        const float* p2 = static_cast<const float*>(host_in[2].ptr());
        const float* p3 = static_cast<const float*>(host_in[3].ptr());
        for (int i = i0; i < i1; ++i) sum[i] = (p0[i] + p1[i]) + (p2[i] + p3[i]);
      }
      b2.wait(world);
      corex::checkCx(corex::detail::cudaMemcpyAsync(h_d, sum, bytes,
                                                    corex::CX_MEMCPY_HOST_TO_DEVICE, st),
                     "tp_host H2D");
      if (!single) {
        corex::checkCx(corex::detail::cudaStreamSynchronize(st), "tp_host sync_h2d");
        b1.wait(world);
      }
    }
  }
};

struct TpSlicedHost {
  std::vector<std::vector<int8_t>> i8;
  std::vector<std::vector<float>> f32;
  std::vector<std::vector<uint32_t>> u32;
  std::vector<std::vector<uint16_t>> u16;

  const float* slice_f32(const float* src, int64_t r0, int64_t r1, int64_t K) {
    f32.emplace_back(static_cast<size_t>(r1 - r0) * K);
    auto& d = f32.back();
    std::memcpy(d.data(), src + r0 * K, static_cast<size_t>(r1 - r0) * K * sizeof(float));
    return d.data();
  }

  const float* concat_f32_rows(const float* src, int64_t K,
                               const std::vector<std::pair<int64_t, int64_t>>& ranges) {
    int64_t tot = 0;
    for (auto& rg : ranges) tot += (rg.second - rg.first);
    f32.emplace_back(static_cast<size_t>(tot) * K);
    auto& d = f32.back();
    int64_t dst_r = 0;
    for (auto& rg : ranges) {
      const int64_t cnt = rg.second - rg.first;
      std::memcpy(d.data() + dst_r * K, src + rg.first * K,
                  static_cast<size_t>(cnt) * K * sizeof(float));
      dst_r += cnt;
    }
    return d.data();
  }

  Qwen4LinearRef slice_lin_rows(const Qwen4LinearRef& src,
                                const std::vector<std::pair<int64_t, int64_t>>& ranges) {
    Qwen4LinearRef out;
    int64_t tot = 0;
    for (auto& rg : ranges) tot += (rg.second - rg.first);
    out.n = tot;
    out.k = src.k;
    if (src.q && src.s) {
      i8.emplace_back(static_cast<size_t>(tot) * src.k);
      f32.emplace_back(static_cast<size_t>(tot));
      auto& qd = i8.back();
      auto& sd = f32.back();
      int64_t dr = 0;
      for (auto& rg : ranges) {
        const int64_t cnt = rg.second - rg.first;
        std::memcpy(qd.data() + dr * src.k, src.q + rg.first * src.k,
                    static_cast<size_t>(cnt) * src.k);
        std::memcpy(sd.data() + dr, src.s + rg.first, static_cast<size_t>(cnt) * sizeof(float));
        dr += cnt;
      }
      out.q = qd.data();
      out.s = sd.data();
    }
    if (src.w4 && src.w4_gs && (src.k & 127) == 0) {
      const int64_t k8 = src.k / 8, ng = src.k / 128;
      u32.emplace_back(static_cast<size_t>(tot) * k8);
      u16.emplace_back(static_cast<size_t>(tot) * ng);
      auto& wd = u32.back();
      auto& gd = u16.back();
      int64_t dr = 0;
      for (auto& rg : ranges) {
        const int64_t cnt = rg.second - rg.first;
        std::memcpy(wd.data() + dr * k8, src.w4 + rg.first * k8,
                    static_cast<size_t>(cnt) * k8 * sizeof(uint32_t));
        std::memcpy(gd.data() + dr * ng, src.w4_gs + rg.first * ng,
                    static_cast<size_t>(cnt) * ng * sizeof(uint16_t));
        dr += cnt;
      }
      out.w4 = wd.data();
      out.w4_gs = gd.data();
    }
    return out;
  }

  Qwen4LinearRef slice_lin_cols(const Qwen4LinearRef& src, int64_t c0, int64_t c1) {
    Qwen4LinearRef out;
    const int64_t ks = c1 - c0;
    out.n = src.n;
    out.k = ks;
    if (src.q && src.s) {
      i8.emplace_back(static_cast<size_t>(src.n) * ks);
      auto& qd = i8.back();
      for (int64_t r = 0; r < src.n; ++r) {
        std::memcpy(qd.data() + r * ks, src.q + r * src.k + c0, static_cast<size_t>(ks));
      }
      out.q = qd.data();
      out.s = src.s;  // keep full-row scale intact (zero re-quant drift!)
    }
    if (src.w4 && src.w4_gs && (src.k & 127) == 0 && (c0 & 127) == 0 && (ks & 127) == 0) {
      const int64_t k8 = src.k / 8, ks8 = ks / 8, c08 = c0 / 8;
      const int64_t ng = src.k / 128, ngs = ks / 128, c0g = c0 / 128;
      u32.emplace_back(static_cast<size_t>(src.n) * ks8);
      u16.emplace_back(static_cast<size_t>(src.n) * ngs);
      auto& wd = u32.back();
      auto& gd = u16.back();
      for (int64_t r = 0; r < src.n; ++r) {
        std::memcpy(wd.data() + r * ks8, src.w4 + r * k8 + c08,
                    static_cast<size_t>(ks8) * sizeof(uint32_t));
        std::memcpy(gd.data() + r * ngs, src.w4_gs + r * ng + c0g,
                    static_cast<size_t>(ngs) * sizeof(uint16_t));
      }
      out.w4 = wd.data();
      out.w4_gs = gd.data();
    }
    return out;
  }
};


inline Qwen4DeviceSpec slice_qwen4_spec_for_tp(const Qwen4DeviceSpec& full, int rank, int world,
                                        TpSlicedHost& host, int* out_kh_start) {
  if (world != 2 && world != 4) {
    throw std::runtime_error("CorexQwen4TpRunner: tp_world must be 2 or 4");
  }
  Qwen4DeviceSpec sp = full;
  sp.tp_world = world;
  if (full.nh % world != 0) {
    throw std::runtime_error("CorexQwen4TpRunner: nh not divisible by tp_world");
  }
  const int nh_s = full.nh / world;
  const int nkv_s = (full.nkv >= world) ? (full.nkv / world) : 1;
  const int kh_start = (full.nkv >= world) ? (rank * nkv_s) : (rank / (world / full.nkv));
  if (out_kh_start) *out_kh_start = kh_start;
  sp.nh = nh_s;
  sp.nkv = nkv_s;
  if (rank != 0) {
    sp.lm_head = Qwen4LinearRef{};
    sp.terminal = Qwen4HyperRef{};
  }
  for (int li = 0; li < full.num_layers; ++li) {
    const Qwen4DeviceLayer& fl = full.layers[li];
    Qwen4DeviceLayer& sl = sp.layers[li];
    if (fl.I % world != 0 || fl.S % world != 0) {
      throw std::runtime_error("CorexQwen4TpRunner: MoE I/S not divisible by tp_world");
    }
    const int I_s = fl.I / world;
    const int S_s = fl.S / world;
    if ((I_s & 127) != 0 || (S_s & 127) != 0) {
      throw std::runtime_error("CorexQwen4TpRunner: sharded MoE I_s/S_s must be multiple of 128");
    }
    sl.I = I_s;
    sl.S = S_s;
    sl.shared_gu = host.slice_lin_rows(
        fl.shared_gu, {{rank * S_s, (rank + 1) * S_s},
                       {fl.S + rank * S_s, fl.S + (rank + 1) * S_s}});
    sl.shared_down = host.slice_lin_cols(fl.shared_down, rank * S_s, (rank + 1) * S_s);
    if (fl.is_linear) {
      if (fl.num_k % world != 0 || fl.num_v % world != 0) {
        throw std::runtime_error("CorexQwen4TpRunner: GDN heads not divisible by tp_world");
      }
      const int nk_s = fl.num_k / world;
      const int nv_s = fl.num_v / world;
      const int kdim_s = nk_s * fl.dk;
      const int vdim_s = nv_s * fl.dv;
      const int cdim_s = 2 * kdim_s + vdim_s;
      sl.num_k = nk_s;
      sl.num_v = nv_s;
      sl.kdim = kdim_s;
      sl.vdim = vdim_s;
      sl.conv_dim = cdim_s;
      sl.qkvzb_a = host.slice_lin_rows(
          fl.qkvzb_a, {{rank * kdim_s, (rank + 1) * kdim_s},
                       {fl.kdim + rank * kdim_s, fl.kdim + (rank + 1) * kdim_s},
                       {2 * fl.kdim + rank * vdim_s, 2 * fl.kdim + (rank + 1) * vdim_s},
                       {fl.conv_dim + rank * vdim_s, fl.conv_dim + (rank + 1) * vdim_s},
                       {fl.conv_dim + fl.vdim + rank * nv_s, fl.conv_dim + fl.vdim + (rank + 1) * nv_s},
                       {fl.conv_dim + fl.vdim + fl.num_v + rank * nv_s,
                        fl.conv_dim + fl.vdim + fl.num_v + (rank + 1) * nv_s}});
      sl.lin_out = host.slice_lin_cols(fl.lin_out, rank * vdim_s, (rank + 1) * vdim_s);
      sl.conv_w = host.concat_f32_rows(
          fl.conv_w, fl.kernel,
          {{rank * kdim_s, (rank + 1) * kdim_s},
           {fl.kdim + rank * kdim_s, fl.kdim + (rank + 1) * kdim_s},
           {2 * fl.kdim + rank * vdim_s, 2 * fl.kdim + (rank + 1) * vdim_s}});
      sl.neg_expA = host.slice_f32(fl.neg_expA, rank * nv_s, (rank + 1) * nv_s, 1);
      sl.dt_bias = host.slice_f32(fl.dt_bias, rank * nv_s, (rank + 1) * nv_s, 1);
    } else {
      const int hd = full.hd;
      const int qg_off = 0;
      const int k_off = full.nh * 2 * hd;
      const int v_off = k_off + full.nkv * hd;
      sl.qkv = host.slice_lin_rows(
          fl.qkv, {{qg_off + rank * nh_s * 2 * hd, qg_off + (rank + 1) * nh_s * 2 * hd},
                   {k_off + kh_start * hd, k_off + (kh_start + nkv_s) * hd},
                   {v_off + kh_start * hd, v_off + (kh_start + nkv_s) * hd}});
      sl.o_proj = host.slice_lin_cols(fl.o_proj, rank * nh_s * hd, (rank + 1) * nh_s * hd);
    }
  }
  return sp;
}

}  // namespace corex_detail
}  // namespace coffin

#endif  // COFFIN_HAVE_COREX
