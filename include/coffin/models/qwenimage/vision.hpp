// Qwen3-VL 视觉塔（ViT）：patch 嵌入 / 位置编码重采样 / axial 2D RoPE /
// 块注意力 + MLP / PatchMerger 与 deepstack merger。
//
// Module: coffin/models/qwenimage。被 text.hpp 的编码器调用，权重从 text_encoder
// checkpoint 的 ``model.visual.*`` 段装载；代码自包含在 qwenimage 目录内，
// 不复用 qwen35 的视觉塔实现。
//
// Constraints:
//   * CPU 参考实现，全程 fp32 激活，与 Python text.py 的 fp32 分支对齐。
//   * 注意力为非因果（整图双向），token 数与 Python 侧一致受稠密核上限约束。
#pragma once

#include "coffin/json.hpp"
#include "coffin/models/qwenimage/common.hpp"
#include "coffin/weights.hpp"

#include <memory>
#include <vector>

namespace coffin {
namespace qwenimage {

// 视觉塔配置，对应 checkpoint ``vision_config``。
struct VisionConfig {
  int depth = 0;
  int hidden_size = 0;
  int intermediate_size = 0;
  int num_heads = 0;
  int in_channels = 3;
  int patch_size = 16;
  int temporal_patch_size = 2;
  int spatial_merge_size = 2;
  int num_position_embeddings = 0;
  int out_hidden_size = 0;
  int head_dim = 0;
  int merge_unit = 0;
  int patch_dim = 0;
  int side = 0;
  float eps = 1e-6f;
  float rope_theta = 10000.0f;
  std::vector<int> deepstack_indexes;

  static VisionConfig from_json(const Json& vision_config);
};

// 一张图的视觉塔输出。
struct VisionOutput {
  TensorF merged;                    // [n_out, out_hidden_size]
  std::vector<TensorF> deepstack;    // 按 deepstack_indexes 顺序，同形
};

class VisionTower {
 public:
  // 从 vision_config 与已装载的权重库构造；权重键保留 ``model.visual.`` 前缀。
  VisionTower(const VisionConfig& cfg, WeightStore weights);
  ~VisionTower();

  // patches: [gh*gw, patch_dim]，行序为 merge 块序（与 prompt.py 一致）。
  // grid: (t, gh, gw)。返回 merger 主输出与各 deepstack 分支特征。
  VisionOutput forward(int t, int gh, int gw, const std::vector<float>& patches) const;

  int patch_dim() const { return cfg_.patch_dim; }
  int out_tokens(int n_patches) const { return n_patches / cfg_.merge_unit; }
  const VisionConfig& config() const { return cfg_; }

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  VisionConfig cfg_;
};

}  // namespace qwenimage
}  // namespace coffin
