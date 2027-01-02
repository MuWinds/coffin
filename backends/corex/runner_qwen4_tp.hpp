// @file runner_qwen4_tp.hpp
// @brief `CorexQwen4TpRunner`: TP2/TP4 multi-GPU Qwen4 runner driving one
//        `CorexQwen4Runner` shard per rank from a single host thread.

#pragma once

#include "corex_tp_comm.hpp"
#include "runner_qwen4.hpp"

#ifdef COFFIN_HAVE_COREX

namespace coffin {
namespace corex_detail {

// CorexQwen4TpRunner: single-process multi-GPU TP2/TP4 runner

class CorexQwen4TpRunner : public Qwen4DeviceRunner {
 public:
  explicit CorexQwen4TpRunner(const Qwen4DeviceSpec& full_spec) : world_(full_spec.tp_world) {
    if (world_ != 2 && world_ != 4) {
      throw std::runtime_error("CorexQwen4TpRunner: tp_world must be 2 or 4");
    }
    int avail = 0;
    corex::checkCx(corex::detail::cudaGetDeviceCount(&avail), "cudaGetDeviceCount(TP)");
    if (avail < world_) {
      throw std::runtime_error("CorexQwen4TpRunner: need " + std::to_string(world_) +
                               " visible CoreX GPUs, got " + std::to_string(avail));
    }
    int dev_ids[4] = {0, 1, 2, 3};
    if (const char* env_d = std::getenv("COFFIN_CX_Q4_TP_DEVS"); env_d && *env_d) {
      int parsed = 0;
      const char* p = env_d;
      while (*p && parsed < world_) {
        dev_ids[parsed++] = std::atoi(p);
        while (*p && *p != ',') ++p;
        if (*p == ',') ++p;
      }
    }
    bus_.init(world_, dev_ids);
    const bool ordered_decode = full_spec.hidden == TpAllReduceBus::kDecodeWidth &&
        (bus_.mode == TpCommMode::Auto || bus_.mode == TpCommMode::HostPinned);
    if (bus_.mode == TpCommMode::Auto && ordered_decode && bus_.all_p2p &&
        env_flag_default("COFFIN_CX_Q4_TP_MAPPED", true)) {
      try {
        bus_.init_mapped_decode();
      } catch (const corex::CxError& e) {
        std::fprintf(stderr, "[tp%d] using host reduction after mapping failed (%s)\n",
                     world_, e.what());
      }
    }
    // Auto uses an identical FP32 sum on every rank for T=1. Other
    // reductions may accumulate operands in different orders across ranks.
    if (ordered_decode && full_spec.lm_head.n == full_spec.vocab &&
        full_spec.vocab % world_ == 0 && full_spec.lm_head.q && full_spec.lm_head.s &&
        env_flag_default("COFFIN_CX_Q4_TP_LM_HEAD", true)) {
      bus_.decode_vocab = full_spec.vocab / world_;
    }

    std::fprintf(stderr, "[tp%d] decode mapped=%d vocab_per_rank=%d\n",
                 world_, bus_.mapped_decode ? 1 : 0, bus_.decode_vocab);
    // 1. Construct per-rank CorexBackend + sharded CorexQwen4Runner
    backends_.resize(world_);
    runners_.resize(world_);
    std::vector<int> kh_starts(world_, 0);
    for (int r = 0; r < world_; ++r) {
      corex::checkCx(corex::detail::cudaSetDevice(dev_ids[r]), "cudaSetDevice(TP init)");
      backends_[r] = std::make_unique<CorexBackend>(dev_ids[r]);
      TpSlicedHost host;
      int kh0 = 0;
      Qwen4DeviceSpec sp = slice_qwen4_spec_for_tp(full_spec, r, world_, host, &kh0);
      if (r && bus_.decode_vocab) {
        const int n = bus_.decode_vocab;
        sp.lm_head = host.slice_lin_rows(full_spec.lm_head, {{r * n, (r + 1) * n}});
        sp.terminal = full_spec.terminal;
      }
      kh_starts[r] = kh0;
      runners_[r] = std::make_unique<CorexQwen4Runner>(
          *backends_[r], sp, r, world_, full_spec.nkv, kh0, &bus_);
    }

    // 2. Single-pass read of experts_w4.bin -> slice & upload to all ranks (zero 4x disk read!)
    if (!full_spec.experts_w4_path.empty()) {
      std::FILE* fp = std::fopen(full_spec.experts_w4_path.c_str(), "rb");
      if (!fp) throw std::runtime_error("CorexQwen4TpRunner: cannot open " + full_spec.experts_w4_path);
      const int H = full_spec.hidden;
      auto read_exact = [&](int64_t off, void* dst, size_t bytes) {
        if (std::fseek(fp, static_cast<long>(off), SEEK_SET) != 0) {
          std::fclose(fp);
          throw std::runtime_error("CorexQwen4TpRunner: fseek failed");
        }
        if (std::fread(dst, 1, bytes, fp) != bytes) {
          std::fclose(fp);
          throw std::runtime_error("CorexQwen4TpRunner: short read on experts_w4.bin");
        }
      };
      std::vector<uint8_t> raw_gu_w4, raw_gu_gs, raw_dn_w4, raw_dn_gs;
      std::vector<uint8_t> sh_gu_w4, sh_gu_gs, sh_dn_w4, sh_dn_gs;
      for (int li = 0; li < full_spec.num_layers; ++li) {
        const Qwen4DeviceLayer& fl = full_spec.layers[li];
        const int E = fl.E, I = fl.I, I_s = I / world_;
        const size_t gu_w4_b = static_cast<size_t>(E) * (2 * I) * (H / 8) * 4;
        const size_t gu_gs_b = static_cast<size_t>(E) * (2 * I) * (H / 128) * 2;
        const size_t dn_w4_b = static_cast<size_t>(E) * H * (I / 8) * 4;
        const size_t dn_gs_b = static_cast<size_t>(E) * H * (I / 128) * 2;
        raw_gu_w4.resize(gu_w4_b); raw_gu_gs.resize(gu_gs_b);
        raw_dn_w4.resize(dn_w4_b); raw_dn_gs.resize(dn_gs_b);
        read_exact(full_spec.experts_gu_w4_off[li], raw_gu_w4.data(), gu_w4_b);
        read_exact(full_spec.experts_gu_gs_off[li], raw_gu_gs.data(), gu_gs_b);
        read_exact(full_spec.experts_dn_w4_off[li], raw_dn_w4.data(), dn_w4_b);
        read_exact(full_spec.experts_dn_gs_off[li], raw_dn_gs.data(), dn_gs_b);

        const size_t s_gu_w4_b = gu_w4_b / world_;
        const size_t s_gu_gs_b = gu_gs_b / world_;
        const size_t s_dn_w4_b = dn_w4_b / world_;
        const size_t s_dn_gs_b = dn_gs_b / world_;
        sh_gu_w4.resize(s_gu_w4_b); sh_gu_gs.resize(s_gu_gs_b);
        sh_dn_w4.resize(s_dn_w4_b); sh_dn_gs.resize(s_dn_gs_b);

        const size_t gu_rb = static_cast<size_t>(H / 8) * 4;
        const size_t gs_rb = static_cast<size_t>(H / 128) * 2;
        const size_t dn_full_w = static_cast<size_t>(I / 8) * 4;
        const size_t dn_sh_w = static_cast<size_t>(I_s / 8) * 4;
        const size_t dn_full_s = static_cast<size_t>(I / 128) * 2;
        const size_t dn_sh_s = static_cast<size_t>(I_s / 128) * 2;

        for (int r = 0; r < world_; ++r) {
          for (int e = 0; e < E; ++e) {
            const uint8_t* sg = raw_gu_w4.data() + static_cast<size_t>(e) * 2 * I * gu_rb;
            uint8_t* dg = sh_gu_w4.data() + static_cast<size_t>(e) * 2 * I_s * gu_rb;
            std::memcpy(dg, sg + static_cast<size_t>(r * I_s) * gu_rb, I_s * gu_rb);
            std::memcpy(dg + I_s * gu_rb, sg + static_cast<size_t>(I + r * I_s) * gu_rb, I_s * gu_rb);

            const uint8_t* sgs = raw_gu_gs.data() + static_cast<size_t>(e) * 2 * I * gs_rb;
            uint8_t* dgs = sh_gu_gs.data() + static_cast<size_t>(e) * 2 * I_s * gs_rb;
            std::memcpy(dgs, sgs + static_cast<size_t>(r * I_s) * gs_rb, I_s * gs_rb);
            std::memcpy(dgs + I_s * gs_rb, sgs + static_cast<size_t>(I + r * I_s) * gs_rb, I_s * gs_rb);

            const uint8_t* sd = raw_dn_w4.data() + static_cast<size_t>(e) * H * dn_full_w;
            uint8_t* dd = sh_dn_w4.data() + static_cast<size_t>(e) * H * dn_sh_w;
            const uint8_t* sds = raw_dn_gs.data() + static_cast<size_t>(e) * H * dn_full_s;
            uint8_t* dds = sh_dn_gs.data() + static_cast<size_t>(e) * H * dn_sh_s;
            for (int d = 0; d < H; ++d) {
              std::memcpy(dd + d * dn_sh_w, sd + d * dn_full_w + r * dn_sh_w, dn_sh_w);
              std::memcpy(dds + d * dn_sh_s, sds + d * dn_full_s + r * dn_sh_s, dn_sh_s);
            }
          }
          corex::checkCx(corex::detail::cudaSetDevice(dev_ids[r]), "cudaSetDevice(TP upload)");
          corex::CxDeviceBuffer b_gw(s_gu_w4_b), b_gg(s_gu_gs_b), b_dw(s_dn_w4_b), b_dg(s_dn_gs_b);
          b_gw.copy_host_to_device(sh_gu_w4.data(), s_gu_w4_b);
          b_gg.copy_host_to_device(sh_gu_gs.data(), s_gu_gs_b);
          b_dw.copy_host_to_device(sh_dn_w4.data(), s_dn_w4_b);
          b_dg.copy_host_to_device(sh_dn_gs.data(), s_dn_gs_b);
          runners_[r]->set_layer_experts(li, std::move(b_gw), std::move(b_gg),
                                         std::move(b_dw), std::move(b_dg));
        }
      }
      std::fclose(fp);
    }

    // 3. Log exact per-card VRAM usage via cudaMemGetInfo
    for (int r = 0; r < world_; ++r) {
      corex::detail::cudaSetDevice(dev_ids[r]);
      size_t free_b = 0, total_b = 0;
      if (corex::detail::cudaMemGetInfo(&free_b, &total_b) == 0) {
        std::fprintf(stderr, "[tp%d] dev%d vram used=%.2f GiB / %.2f GiB (free=%.2f GiB)\n",
                     world_, dev_ids[r],
                     (total_b - free_b) / (1024.0 * 1024.0 * 1024.0),
                     total_b / (1024.0 * 1024.0 * 1024.0),
                     free_b / (1024.0 * 1024.0 * 1024.0));
      }
    }
    std::fflush(stderr);

    // 4. Start persistent worker threads for ranks 1..world_-1
    for (int r = 1; r < world_; ++r) {
      workers_.emplace_back([this, r]() { worker_loop(r); });
    }
    corex::detail::cudaSetDevice(dev_ids[0]);
  }

  ~CorexQwen4TpRunner() override {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
      ++cmd_gen_;
    }
    cv_cmd_.notify_all();
    for (auto& th : workers_) {
      if (th.joinable()) th.join();
    }
  }

  VerifyResult run(const ForwardRequest& req, int keep, bool want_hidden,
                   const uint16_t* ple_emb_bf16) override {
    cur_req_ = &req;
    cur_keep_ = keep;
    cur_want_hidden_ = want_hidden;
    cur_ple_ = ple_emb_bf16;
    cur_op_ = Op::Run;
    cur_err_.clear();
    {
      std::lock_guard<std::mutex> lk(mu_);
      done_cnt_ = 0;
      ++cmd_gen_;
    }
    cv_cmd_.notify_all();

    corex::detail::cudaSetDevice(bus_.devs[0]);
    VerifyResult res;
    try {
      res = runners_[0]->run(req, keep, want_hidden, ple_emb_bf16);
    } catch (const std::exception& e) {
      std::lock_guard<std::mutex> lk(mu_);
      if (cur_err_.empty()) cur_err_ = e.what();
    }
    {
      std::unique_lock<std::mutex> lk(mu_);
      cv_done_.wait(lk, [&]() { return done_cnt_ == world_ - 1; });
    }
    if (!cur_err_.empty()) throw std::runtime_error(cur_err_);
    if (req.tokens.size() == 1 && bus_.decode_vocab) {
      auto& out = res.logits.front();
      out.reserve(bus_.decode_vocab * world_);
      for (int r = 1; r < world_; ++r) {
        const auto& part = worker_logits_[r];
        out.insert(out.end(), part.begin(), part.end());
      }
    }
    return res;
  }

  void reset_all() override { dispatch(Op::ResetAll, 0, 0); }
  // 视觉塔只在 rank 0 上持有权重/执行（其余 rank 不占视觉权重显存）。
  bool has_device_vision() const override { return runners_[0]->has_device_vision(); }
  std::vector<float> vision_forward(const std::vector<float>& pixel_values,
                                    const std::vector<int>& grid_thw) override {
    corex::detail::cudaSetDevice(bus_.devs[0]);
    return runners_[0]->vision_forward(pixel_values, grid_thw);
  }
  void reset_row(int row) override { dispatch(Op::ResetRow, row, 0); }
  void mark_kv_dirty() override { dispatch(Op::MarkDirty, 0, 0); }
  void sync_state_to_host(int row, int layer_idx, float* conv_dst, float* rec_dst) override {
    dispatch(Op::SyncState, row, layer_idx, nullptr, nullptr, conv_dst, rec_dst);
  }
  void upload_state_from_host(int row, int layer_idx, const float* conv_src,
                              const float* rec_src) override {
    dispatch(Op::UploadState, row, layer_idx, conv_src, rec_src, nullptr, nullptr);
  }
  void sync_ple_state_to_host(int row, float* dst) override {
    dispatch(Op::SyncPle, row, 0, nullptr, nullptr, dst, nullptr);
  }
  void upload_ple_state_from_host(int row, const float* src) override {
    dispatch(Op::UploadPle, row, 0, src, nullptr, nullptr, nullptr);
  }
  size_t kv_block_bytes() const override { return runners_[0]->kv_block_bytes(); }
  bool export_kv_block_to_host(int block_id, void* dst) override {
    dispatch(Op::ExportKv, block_id, 0, nullptr, nullptr, static_cast<float*>(dst), nullptr);
    return true;
  }
  bool import_kv_block_from_host(int block_id, const void* src) override {
    dispatch(Op::ImportKv, block_id, 0, static_cast<const float*>(src), nullptr, nullptr,
             nullptr);
    return true;
  }

 private:
  enum class Op { Run, ResetAll, ResetRow, MarkDirty, SyncState, UploadState, SyncPle, UploadPle,
                  ExportKv, ImportKv };

  // Executes the current op on rank r's runner. Called on the owner thread of
  // device r (rank 0 on the caller thread, ranks 1.. on their workers).
  void exec_op(int r) {
    CorexQwen4Runner& rn = *runners_[r];
    switch (cur_op_) {
      case Op::Run: {
        auto result = rn.run(*cur_req_, cur_keep_, cur_want_hidden_, cur_ple_);
        if (cur_req_->tokens.size() == 1 && bus_.decode_vocab)
          worker_logits_[r] = std::move(result.logits.front());
        break;
      }
      case Op::ResetAll: rn.reset_all(); break;
      case Op::ResetRow: rn.reset_row(cur_arg_); break;
      case Op::MarkDirty: rn.mark_kv_dirty(); break;
      case Op::SyncState: rn.sync_state_to_host(cur_arg_, cur_arg2_, cur_dst1_, cur_dst2_); break;
      case Op::UploadState: rn.upload_state_from_host(cur_arg_, cur_arg2_, cur_src1_, cur_src2_); break;
      case Op::SyncPle: rn.sync_ple_state_to_host(cur_arg_, cur_dst1_); break;
      case Op::UploadPle: rn.upload_ple_state_from_host(cur_arg_, cur_src1_); break;
      case Op::ExportKv: rn.export_kv_block_to_host(cur_arg_, cur_dst1_); break;
      case Op::ImportKv: rn.import_kv_block_from_host(cur_arg_, cur_src1_); break;
    }
  }

  void dispatch(Op op, int arg, int arg2, const float* src1 = nullptr,
                const float* src2 = nullptr, float* dst1 = nullptr,
                float* dst2 = nullptr) {
    cur_op_ = op;
    cur_arg_ = arg;
    cur_arg2_ = arg2;
    cur_src1_ = src1;
    cur_src2_ = src2;
    cur_dst1_ = dst1;
    cur_dst2_ = dst2;
    cur_err_.clear();
    {
      std::lock_guard<std::mutex> lk(mu_);
      done_cnt_ = 0;
      ++cmd_gen_;
    }
    cv_cmd_.notify_all();
    corex::detail::cudaSetDevice(bus_.devs[0]);
    try {
      exec_op(0);
    } catch (const std::exception& e) {
      std::lock_guard<std::mutex> lk(mu_);
      if (cur_err_.empty()) cur_err_ = e.what();
    }
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [&]() { return done_cnt_ == world_ - 1; });
    if (!cur_err_.empty()) throw std::runtime_error(cur_err_);
  }

  void worker_loop(int r) {
    corex::detail::cudaSetDevice(bus_.devs[r]);
    uint64_t seen = 0;
    for (;;) {
      std::unique_lock<std::mutex> lk(mu_);
      cv_cmd_.wait(lk, [&]() { return cmd_gen_ != seen; });
      seen = cmd_gen_;
      if (stop_) return;
      lk.unlock();
      try {
        exec_op(r);
      } catch (const std::exception& e) {
        std::lock_guard<std::mutex> elk(mu_);
        if (cur_err_.empty()) cur_err_ = e.what();
      }
      {
        std::lock_guard<std::mutex> dlk(mu_);
        ++done_cnt_;
      }
      cv_done_.notify_one();
    }
  }

  int world_ = 1;
  TpAllReduceBus bus_;
  std::vector<float> worker_logits_[TpAllReduceBus::MAX_W];
  std::vector<std::unique_ptr<CorexBackend>> backends_;
  std::vector<std::unique_ptr<CorexQwen4Runner>> runners_;
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_cmd_, cv_done_;
  uint64_t cmd_gen_ = 0;
  int done_cnt_ = 0;
  bool stop_ = false;
  Op cur_op_ = Op::Run;
  int cur_arg_ = 0;
  int cur_arg2_ = 0;
  const float* cur_src1_ = nullptr;
  const float* cur_src2_ = nullptr;
  float* cur_dst1_ = nullptr;
  float* cur_dst2_ = nullptr;
  const ForwardRequest* cur_req_ = nullptr;
  int cur_keep_ = 1;
  bool cur_want_hidden_ = false;
  const uint16_t* cur_ple_ = nullptr;
  std::string cur_err_;
};

}  // namespace corex_detail
}  // namespace coffin

#endif  // COFFIN_HAVE_COREX
