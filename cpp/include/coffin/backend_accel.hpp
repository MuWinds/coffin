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

}  // namespace coffin
