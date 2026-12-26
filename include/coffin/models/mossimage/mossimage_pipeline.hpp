// Coffin.cpp -- MOSS-Image text-to-image pipeline (port of models/mossimage/pipeline.py).
//
// Stages: prompt -> token ids -> text tower condition -> seeded latent ->
// FlowMatch Euler de-noising loop (CFG) -> VAE decode -> uint8 RGB.
//
// The Python reference keeps one block resident at a time (text / DiT / VAE);
// this CPU port loads the blocks lazily and keeps them for the process lifetime,
// which is fine for v0. Real-weight memory/performance tuning is a P2 item.
#pragma once

#include "coffin/tensor.hpp"

#include <memory>
#include <string>
#include <vector>

namespace coffin {

struct MossImagePipelineOptions {
  int height = 512;          // pixels, multiple of 16
  int width = 512;
  int steps = 20;
  float guidance = 3.0f;     // CFG strength; <= 1.0 disables guidance
  int skip_layer = 22;        // uncond branch skipped layer, -1 disables
  std::string solver = "euler";  // "euler" | "multistep2"
  uint64_t seed = 7;
  bool use_cfg = true;
  std::string backend = "auto";  // "auto" | "cpu" | "corex"
  bool keep_all = true;          // CoreX: keep text+dit+vae resident in VRAM
  bool cfg_reuse = true;         // 与 Python 默认一致：后段 CFG 增量复用
  bool skip_vae = false;          // 只采样，不解码 VAE
  bool fake_text = false;         // 跳过文本塔，用种子派生的随机条件
  bool verbose = false;           // 每步/每层打印耗时
  int device = 0;                // Python --device 语义；CPU 后端记录并忽略
};

class MossImagePipeline {
 public:
  // model_dir holds text_encoder/ transformer/ vae/ tokenizer/ sub-directories.
  explicit MossImagePipeline(const std::string& model_dir);
  ~MossImagePipeline();

  // Full run: prompt + negative -> [3, H, W] fp32 image (approx [-1, 1]).
  // skip_vae 时返回最终 latent（[1, ch, h, w]），不做 VAE 解码。
  Tensor run(const std::string& prompt, const std::string& negative,
             const MossImagePipelineOptions& opt) const;

  // Tokenize a prompt with the bundled tokenizer (chat template prefix applied).
  std::vector<int> ids(const std::string& text) const;

  // Encode positive/negative ids into condition tensors [S, hidden].
  // Returns {ctx, nctx}.
  std::pair<Tensor, Tensor> encode(const std::vector<int>& pos, const std::vector<int>& neg) const;

  // 跳过文本塔：用种子派生确定性的正态随机条件（scale 0.05），对齐 Python
  // run.py 的 --fake-text。cols 为 DiT 期望的 text_dim。
  Tensor fake_condition(int seq_len, int cols, uint64_t seed) const;

  // CFG de-noising loop. ctx/nctx are [S, hidden] fp32. Returns final latent
  // [1, ch, H/16, W/16] fp32. When `latent` is non-null it replaces the seeded
  // initial noise (golden alignment).
  Tensor sample(const Tensor& ctx, const Tensor& nctx, int height, int width, int steps,
                float guidance, int skip_layer, uint64_t seed, const Tensor* latent = nullptr,
                const std::string& solver = "euler", bool cfg_reuse = true,
                bool verbose = false) const;

  // VAE decode: [1, ch, h, w] latent -> [3, H, W] fp32.
  Tensor decode(const Tensor& latents) const;

  // Drop lazily loaded blocks (memory release; v0 no-op accounting-wise).
  void close() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::string root_;
  // 读 transformer/config.json 的 text_dim（--fake-text 派生条件宽度用）。
  int text_dim_from_config() const;
};

}  // namespace coffin
