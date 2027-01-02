// @file backend_accel.hpp
// @brief 加速器后端工厂（HIP / CoreX）与可选的 Qwen3.5 设备常驻执行器接口。
//
// 本头文件不依赖任何 GPU SDK 头，默认 CPU 构建无外部依赖。当后端不支持或未编入
// 时，工厂返回 nullptr，调用方回退到通用 Backend 路径。
#pragma once

#include "coffin/backend.hpp"
#include "coffin/model.hpp"

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace coffin {

class PagedKVCache;

std::unique_ptr<Backend> create_hip_backend(std::string* err);
std::unique_ptr<Backend> create_corex_backend(std::string* err);

struct Qwen35W4HostPair {
  const uint32_t* w = nullptr;      // [N, K/8] uint32 packed W4G128
  const uint16_t* gs = nullptr;     // [N, K/128] fp16 group scales
};

// Qwen3.5-MoE 路由专家 + 共享专家主机端权重引用（q35pack 常驻内存，生命周期由模型持有）。
struct Qwen35MoeHostWeights {
  bool enabled = false;
  int E = 0, top_k = 0, I = 0, S = 0;
  const float* router = nullptr;                 // [E, H] f32（不量化，避免翻转 top-k）
  const LinearWeight* shared_gu = nullptr;       // [2S, H] int8-nk LinearWeight
  const LinearWeight* shared_down = nullptr;     // [H, S] int8-nk LinearWeight
  Qwen35W4HostPair shared_gu_w4, shared_down_w4;
  const float* shared_gate = nullptr;            // [H] f32
  const void *gu_w4 = nullptr, *gu_gs = nullptr; // [E, 2I, K/8] / [E, 2I, K/128]
  const void *dn_w4 = nullptr, *dn_gs = nullptr; // [E, H, I/8] / [E, H, I/128]
};

struct Qwen35MtpHostWeights {
  bool enabled = false;
  const LinearWeight *fc = nullptr, *qkv = nullptr, *o_proj = nullptr;
  const float *pre_emb = nullptr, *pre_hid = nullptr;
  const float *in_ln = nullptr, *post_ln = nullptr;
  const float *q_norm = nullptr, *k_norm = nullptr, *norm = nullptr;
  Qwen35MoeHostWeights moe;
};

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
  // Qwen3.5-MoE (q35pack)：enabled 时本层 FFN 走 MoE 而非稠密 gate_up/down。
  Qwen35MoeHostWeights moe;
  Qwen35W4HostPair qkvzb_a_w4, lin_out_w4, qkv_w4, o_proj_w4;  // 可选直接 BF16->W4 解码权重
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
  // Qwen3.5-MoE q35pack 模式开关（MoE FFN + 直接 W4 解码 + 小批量 verify GDN 状态记录）。
  bool moe_pack_mode = false;
  Qwen35W4HostPair lm_head_w4;
  Qwen35MtpHostWeights mtp;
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

  // 可选的 MTP / 投机加速扩展（默认不支持，Qwen35 回退到通用路径）。
  virtual bool has_device_mtp() const { return false; }
  virtual void set_mtp_prefill_ok(bool ok) { (void)ok; }
  virtual std::vector<int> mtp_draft_chain_dev(const float* /*h_prev*/, int /*tok*/,
                                                int /*pos*/, int /*K*/) {
    return {};
  }
  virtual std::pair<std::vector<float>, std::vector<float>> mtp_step_dev(
      const float* /*h_prev*/, int /*tok*/, int /*pos*/) {
    return {};
  }
  // 在 delta_seq_record 记录基础上，把各 GDN 层递推/卷积状态推进到前 keep_tokens 步。
  virtual void commit_spec_gdn(int /*keep_tokens*/) {}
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

struct Qwen4VisionLayerWeights {
  const float* n1w = nullptr;
  const float* n1b = nullptr;
  const float* n2w = nullptr;
  const float* n2b = nullptr;
  const float* qkv_w = nullptr;
  const float* qkv_b = nullptr;
  const float* proj_w = nullptr;
  const float* proj_b = nullptr;
  const float* fc1_w = nullptr;
  const float* fc1_b = nullptr;
  const float* fc2_w = nullptr;
  const float* fc2_b = nullptr;
};

// Qwen4-Exp 视觉塔设备常驻执行器权重描述（f32 主机指针，生命周期由模型持有）。
struct Qwen4VisionSpec {
  bool enabled = false;
  int depth = 0;
  int hidden = 0;
  int intermediate = 0;
  int num_heads = 0;
  int head_dim = 0;
  int in_channels = 3;
  int patch_size = 16;
  int temporal_patch_size = 2;
  int spatial_merge_size = 2;
  int merge_unit = 0;
  int patch_dim = 0;
  int num_position_embeddings = 0;
  int num_grid_per_side = 0;
  int out_hidden_size = 0;
  float layer_norm_eps = 1e-6f;
  float rope_theta = 10000.0f;
  const float* patch_w = nullptr;    // [hidden, patch_dim]
  const float* patch_b = nullptr;    // [hidden]
  const float* pos_embed = nullptr;  // [num_position_embeddings, hidden]
  std::vector<Qwen4VisionLayerWeights> layers;
  const float* mnorm_w = nullptr;
  const float* mnorm_b = nullptr;
  const float* mfc1_w = nullptr;
  const float* mfc1_b = nullptr;
  const float* mfc2_w = nullptr;
  const float* mfc2_b = nullptr;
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
  // mRoPE 三轴位置配置（纯文本请求留空即可，设备路径退回一维表）。
  const float* inv_freq = nullptr;     // [half = rotary_dim/2] 共享频率轴
  std::vector<int64_t> mrope_section;  // T/H/W 各占频率数（合计 = half）
  bool mrope_interleaved = false;
  PagedKVCache* kv = nullptr;
  // Optional direct streaming file path for experts_w4.bin (skips huge host buffer copy).
  std::string experts_w4_path;
  std::vector<int64_t> experts_gu_w4_off, experts_gu_gs_off;
  std::vector<int64_t> experts_dn_w4_off, experts_dn_gs_off;
  std::vector<Qwen4DeviceLayer> layers;
  Qwen4VisionSpec vision;
};

class Qwen4DeviceRunner {
 public:
  virtual ~Qwen4DeviceRunner() = default;
  // ple_emb_bf16: [T, ple_dim] BF16 host buffer gathered from mmap'd host ngram shards (nullable if no PLE).
  virtual VerifyResult run(const ForwardRequest& req, int keep, bool want_hidden,
                           const uint16_t* ple_emb_bf16) = 0;
  // 视觉塔设备执行器（q4pack + CoreX）：把一批图像 patch 张量编码成 [Σtokens, hidden]。
  virtual bool has_device_vision() const { return false; }
  virtual std::vector<float> vision_forward(const std::vector<float>& pixel_values,
                                            const std::vector<int>& grid_thw) {
    (void)pixel_values;
    (void)grid_thw;
    throw std::runtime_error("device vision not supported by this runner");
  }
  virtual void reset_all() = 0;
  virtual void reset_row(int row) = 0;
  virtual void mark_kv_dirty() = 0;
  // 设备常驻 MTP 草稿头是否可用。Q4 设备路径当前不落地 MTP，默认返回 false；
  // 模型据此回退主机侧 CPU 草稿头，禁止设备静默走错投机路径。
  virtual bool has_device_mtp() const { return false; }
  // Linear-attention state checkpointing for prefix caching (device <-> host).
  // Host buffers use the model's canonical layout, f32: conv [conv_dim, kernel-1],
  // recurrent [num_v, dk, dv]. TP runners gather/scatter their rank shards.
  virtual void sync_state_to_host(int row, int layer_idx, float* conv_dst,
                                  float* rec_dst) = 0;
  virtual void upload_state_from_host(int row, int layer_idx, const float* conv_src,
                                      const float* rec_src) = 0;
  // PLE per-row dilated-conv window: [hc_count * hidden, (kernel-1) * dilation].
  virtual void sync_ple_state_to_host(int row, float* dst) = 0;
  virtual void upload_ple_state_from_host(int row, const float* src) = 0;
  // Prefix-cache persistence: canonical host image of one physical KV block
  // (every full-attention layer: K/V int8 [bs, nkv_full, hd] + f32 scales
  // [bs, nkv_full]). kv_block_bytes() == 0 means "not supported".
  virtual size_t kv_block_bytes() const { return 0; }
  virtual bool export_kv_block_to_host(int block_id, void* dst) {
    (void)block_id;
    (void)dst;
    return false;
  }
  virtual bool import_kv_block_from_host(int block_id, const void* src) {
    (void)block_id;
    (void)src;
    return false;
  }
};

std::unique_ptr<Qwen4DeviceRunner> create_corex_qwen4_runner(
    Backend& b, const Qwen4DeviceSpec& spec, std::string* err);

// CoreX f32 视觉塔直接执行入口（测试 / 离线视觉编码；权重由调用方持有）。
std::vector<float> corex_vision_forward(Backend& b, const Qwen4VisionSpec& spec,
                                        const std::vector<float>& pixel_values,
                                        const std::vector<int>& grid_thw);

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

// ---- Q4 CoreX runner 默认量化策略（host 可测；与 backends/corex/corex_backend.cpp 初始化保持一致）----
// 默认高精度稠密路径：稠密层保持 INT8 per-row、lm_head 保 INT8、router 保 F32；
// W4 只作用于路由专家（experts_w4.bin）。下列 env 显式 =1 才开对应低精度路径。
struct Q4CorexDefaultFlags {
  bool w4_dense = false;       // COFFIN_CX_Q4_W4_DENSE
  bool keep_lmhead_i8 = true;  // COFFIN_CX_Q4_KEEP_LMHEAD
  bool keep_out_i8 = false;    // COFFIN_CX_Q4_KEEP_OUT
  bool router_i8 = false;      // COFFIN_CX_Q4_ROUTER_I8
};

// 解析环境变量覆盖；未设置/空值时采用 Q4CorexDefaultFlags 中的默认值。
inline Q4CorexDefaultFlags q4_corex_default_flags() {
  Q4CorexDefaultFlags f;
  auto on_off = [](const char* name, bool def) {
    const char* v = std::getenv(name);
    if (v == nullptr || *v == '\0') return def;
    return (*v != '0' && *v != 'n' && *v != 'N' && *v != 'f' && *v != 'F');
  };
  f.w4_dense = on_off("COFFIN_CX_Q4_W4_DENSE", f.w4_dense);
  f.keep_lmhead_i8 = on_off("COFFIN_CX_Q4_KEEP_LMHEAD", f.keep_lmhead_i8);
  f.keep_out_i8 = on_off("COFFIN_CX_Q4_KEEP_OUT", f.keep_out_i8);
  f.router_i8 = on_off("COFFIN_CX_Q4_ROUTER_I8", f.router_i8);
  return f;
}

}  // namespace coffin
