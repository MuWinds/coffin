// @file backend_accel.hpp
// @brief 加速器后端工厂（HIP / CoreX）与可选的 Qwen3.5 设备常驻执行器接口。
//
// 本头文件不依赖任何 GPU SDK 头，默认 CPU 构建无外部依赖。当后端不支持或未编入
// 时，工厂返回 nullptr，调用方回退到通用 Backend 路径。
#pragma once

#include "coffin/backend.hpp"
#include "coffin/model.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace coffin {

class PagedKVCache;

std::unique_ptr<Backend> create_hip_backend(std::string* err);
std::unique_ptr<Backend> create_corex_backend(std::string* err);

// Qwen3.5 稠密单卡设备常驻执行器的权重与几何描述（非拥有指针，模型析构前有效）。
struct Qwen35DeviceLayer {
  bool is_linear = false;
  const float* in_ln = nullptr;
  const float* post_ln = nullptr;
  const LinearWeight* gate_up = nullptr;
  const LinearWeight* down = nullptr;
  // linear_attention
  const LinearWeight* qkvzb_a = nullptr;
  const LinearWeight* lin_out_proj = nullptr;
  const float* lin_norm = nullptr;
  const float* conv_w = nullptr;
  const float* neg_expA = nullptr;
  const float* dt_bias = nullptr;
  float qscale = 0.0f;
  int kdim = 0;
  int vdim = 0;
  int conv_dim = 0;
  int num_k = 0;
  int num_v = 0;
  int dk = 0;
  int dv = 0;
  int kernel = 0;
  int state_idx = -1;
  // full_attention
  const LinearWeight* qkv = nullptr;
  const LinearWeight* o_proj = nullptr;
  const float* q_norm = nullptr;
  const float* k_norm = nullptr;
  int pool_idx = -1;
};

struct Qwen35DeviceSpec {
  int hidden = 0;
  int vocab = 0;
  int num_layers = 0;
  int nh = 0;
  int nkv = 0;
  int hd = 0;
  int rotary_dim = 0;
  int max_seq = 0;
  int rows = 1;
  int n_linear = 0;
  int n_full = 0;
  float rms_eps = 1e-6f;
  float attn_scale = 0.0f;
  const LinearWeight* embed = nullptr;
  const LinearWeight* lm_head = nullptr;
  const float* final_norm = nullptr;
  const float* cos_table = nullptr;
  const float* sin_table = nullptr;
  PagedKVCache* kv = nullptr;
  std::vector<Qwen35DeviceLayer> layers;
};

// 设备常驻 Qwen3.5 执行器：权重/KV 池/线性状态/RoPE 表全程驻留显存，单流串联。
class Qwen35DeviceRunner {
 public:
  virtual ~Qwen35DeviceRunner() = default;
  virtual VerifyResult run(const ForwardRequest& req, int keep, bool want_hidden) = 0;
  virtual void reset_all() = 0;
  virtual void reset_row(int row) = 0;
  virtual void sync_state_to_host(int row, int state_idx, float* conv_dst,
                                  float* rec_dst) = 0;
  virtual void upload_state_from_host(int row, int state_idx, const float* conv_src,
                                      const float* rec_src) = 0;
  virtual void mark_kv_dirty() = 0;
};

// 若当前全局后端为已编入的 CoreX，返回设备常驻执行器；否则返回 nullptr。
std::unique_ptr<Qwen35DeviceRunner> create_corex_qwen35_runner(
    Backend& b, const Qwen35DeviceSpec& spec, std::string* err);

// Qwen4-Exp / Qwen4-35B-A3B 设备常驻执行器接口（支持 q4pack 零拷贝高速加载）

struct Qwen4LinearRef {
  const int8_t* q = nullptr;   // [N, K] int8 row-major
  const float* s = nullptr;    // [N] f32 per-row scale
  const uint32_t* w4 = nullptr;     // optional direct BF16->W4G128 packed weights [N, K/8]
  const uint16_t* w4_gs = nullptr;  // optional direct BF16->W4G128 fp16 group scales [N, K/128]
  int64_t n = 0;
  int64_t k = 0;
};

struct Qwen4HyperRef {
  Qwen4LinearRef down;       // [R, hcH]
  Qwen4LinearRef up;         // [hcH, R]
  const float* write = nullptr;  // [hc, hcH] f32 (optional for terminal)
  const float* gain = nullptr;   // [hcH] f32, pre-folded (1 + w)
  bool has_write = true;
};

struct Qwen4ExpertW4Ref {
  const uint32_t* gu_w4 = nullptr;  // [E, 2I, H/8]
  const uint16_t* gu_gs = nullptr;  // [E, 2I, H/128] fp16
  const uint32_t* dn_w4 = nullptr;  // [E, H, I/8]
  const uint16_t* dn_gs = nullptr;  // [E, H, I/128] fp16
  int E = 0;
  int I = 0;
  int H = 0;
};

struct Qwen4PleRef {
  bool enabled = false;
  int layer_idx = -1;
  Qwen4LinearRef key_proj;     // [hcH, ple_dim]
  Qwen4LinearRef value_proj;   // [H, ple_dim]
  const float* norm_key = nullptr;    // [hcH] pre-folded 1+w
  const float* norm_query = nullptr;  // [hcH] pre-folded 1+w
  const float* norm_conv = nullptr;   // [hcH] pre-folded 1+w
  const float* conv_w = nullptr;      // [hcH, kernel]
  int ple_dim = 0;
  int conv_kernel = 4;
  int conv_dilation = 3;
};

struct Qwen4DeviceLayer {
  bool is_linear = false;
  Qwen4HyperRef attn_hc;
  Qwen4HyperRef mlp_hc;
  // GDN linear_attention
  Qwen4LinearRef qkvzb_a;      // [conv_dim + vdim + 2*num_v, H]
  Qwen4LinearRef lin_out;      // [H, vdim]
  const float* lin_norm = nullptr;  // [dv] plain gain
  const float* conv_w = nullptr;    // [conv_dim, kernel]
  const float* neg_expA = nullptr;  // [num_v]
  const float* dt_bias = nullptr;   // [num_v]
  float qscale = 0.0f;
  int kdim = 0, vdim = 0, conv_dim = 0;
  int num_k = 0, num_v = 0, dk = 0, dv = 0;
  int kernel = 4;
  int state_idx = -1;
  bool sigmoid_gate = true;
  // Full attention (GQA)
  Qwen4LinearRef qkv;          // [nh*2*hd + 2*nkv*hd, H]
  Qwen4LinearRef o_proj;       // [H, nh*hd]
  const float* q_norm = nullptr;  // [hd] pre-folded 1+w
  const float* k_norm = nullptr;  // [hd] pre-folded 1+w
  int pool_idx = -1;
  // MoE
  const float* router = nullptr;       // [E, H] f32
  Qwen4LinearRef shared_gu;            // [2*S, H]
  Qwen4LinearRef shared_down;          // [H, S]
  const float* shared_gate = nullptr;  // [H] f32
  int E = 0, top_k = 0, I = 0, S = 0;
  bool norm_topk_prob = true;
  // Either loaded directly as pre-packed W4G128 (from q4pack file) or empty.
  Qwen4ExpertW4Ref experts_w4;
};

struct Qwen4DeviceSpec {
  int hidden = 0;
  int vocab = 0;
  int num_layers = 0;
  int hc_count = 4;
  int hc_lowrank = 256;
  int nh = 0;
  int nkv = 0;
  int hd = 0;
  int rotary_dim = 0;
  int max_seq = 0;
  int rows = 1;
  int tp_world = 1;  // 1=single-card; 2 or 4=single-process multi-GPU TP
  int n_linear = 0;
  int n_full = 0;
  float rms_eps = 1e-6f;
  float attn_scale = 0.0f;
  const uint16_t* embed_bf16 = nullptr;  // [vocab, hidden] BF16
  Qwen4LinearRef lm_head;                // [vocab, hidden] INT8
  Qwen4HyperRef terminal;                // no write gate
  Qwen4PleRef ple;
  const float* cos_table = nullptr;      // [max_seq, rotary_dim]
  const float* sin_table = nullptr;      // [max_seq, rotary_dim]
  PagedKVCache* kv = nullptr;
  // Optional direct streaming file path for experts_w4.bin (skips huge host buffer copy).
  std::string experts_w4_path;
  std::vector<int64_t> experts_gu_w4_off, experts_gu_gs_off;
  std::vector<int64_t> experts_dn_w4_off, experts_dn_gs_off;
  std::vector<Qwen4DeviceLayer> layers;
};

class Qwen4DeviceRunner {
 public:
  virtual ~Qwen4DeviceRunner() = default;
  // ple_emb_bf16: [T, ple_dim] BF16 host buffer gathered from mmap'd host ngram shards (nullable if no PLE).
  virtual VerifyResult run(const ForwardRequest& req, int keep, bool want_hidden,
                           const uint16_t* ple_emb_bf16) = 0;
  virtual void reset_all() = 0;
  virtual void reset_row(int row) = 0;
  virtual void mark_kv_dirty() = 0;
};

std::unique_ptr<Qwen4DeviceRunner> create_corex_qwen4_runner(
    Backend& b, const Qwen4DeviceSpec& spec, std::string* err);

// MOSS-Image 设备常驻执行器接口（直接流式加载原始 safetensors 到 BI-V100 显存）
struct MossImageRunTiming {
  double text_load_s = 0.0;
  double encode_s = 0.0;
  double dit_load_s = 0.0;
  double sample_s = 0.0;
  double vae_load_s = 0.0;
  double decode_s = 0.0;
};

class MossImageDeviceRunner {
 public:
  virtual ~MossImageDeviceRunner() = default;
  virtual Tensor run(const std::vector<int>& pos_ids, const std::vector<int>& neg_ids,
                     int height, int width, int steps, float guidance, int skip_layer,
                     const std::string& solver, uint64_t seed,
                     const Tensor* init_latent, bool cfg_reuse, bool keep_all,
                     MossImageRunTiming* timing = nullptr) = 0;
  virtual Tensor encode_one(const std::vector<int>& ids) = 0;
  virtual Tensor dit_forward(const Tensor& latent, float sigma, const Tensor& ctx,
                             const std::vector<int>& skip_layers) = 0;
  virtual Tensor vae_decode(const Tensor& latent) = 0;
  virtual void close() = 0;
};

std::unique_ptr<MossImageDeviceRunner> create_corex_mossimage_runner(
    const std::string& model_dir, std::string* err);

}  // namespace coffin
