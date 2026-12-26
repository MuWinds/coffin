// Qwen-Image-2.1 T2I / I2I orchestration.
//
// Ported from coffin/models/qwenimage/pipeline.py. The VAE is loaded eagerly;
// the text encoder and DiT are loaded lazily on first use.
#pragma once

#include "coffin/models/qwenimage/common.hpp"
#include "coffin/models/qwenimage/dit.hpp"
#include "coffin/models/qwenimage/scheduler.hpp"
#include "coffin/models/qwenimage/text.hpp"
#include "coffin/models/qwenimage/vae.hpp"

#include <memory>
#include <string>
#include <vector>

namespace coffin {
namespace qwenimage {

class Prompter;

struct PipelineParams {
  int height = 1024;
  int width = 1024;
  int steps = 4;
  uint64_t seed = 0;
  float guidance = 1.0f;        // CFG strength; <= 1.0 runs a single cond branch
  std::string negative_prompt;   // uncond prompt used when guidance > 1.0
  bool verbose = false;
};

class Pipeline {
 public:
  explicit Pipeline(const std::string& model_dir, bool verbose = false);
  ~Pipeline();

  // Text-to-image. Full prompt path goes through the tokenizer + text encoder.
  ImageData t2i(const std::string& prompt, const PipelineParams& params);

  // Image-to-image / editing. The condition image goes through the vision tower
  // into the text-encoder image slots; its VAE latent is packed as the prefix
  // condition rows of the DiT joint sequence.
  ImageData i2i(const std::string& prompt, const std::string& image_path,
                const PipelineParams& params);

  // Sampler entry point with pre-computed prompt embeds (used by tests and by
  // callers that supply their own tokenization). `ctx` [s_vlm, context_dim],
  // `mask` [s_vlm] image-slot flags (all false for T2I).
  ImageData t2i_with_embeds(const TensorF& ctx, const std::vector<char>& mask,
                             const PipelineParams& params);

  Vae& vae();
  Scheduler& scheduler();
  Dit& dit();
  TextEncoder& text();
  Prompter& prompter();

  float theta() const { return theta_; }

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  float theta_ = 10000.0f;

  // Shared sampler: builds the joint plan, runs the flow-match Euler loop and
  // decodes the target latent. ``cond`` is the packed condition latent (null for
  // T2I); ``shapes`` lists each image grid (condition first, target last).
  // ``nctx`` is the negative-prompt condition for CFG (null disables guidance).
  ImageData sample(const TensorF& ctx, const std::vector<char>& mask,
                   const TensorF* cond,
                   const std::vector<std::tuple<int, int, int>>& shapes,
                   const PipelineParams& params, const TensorF* nctx = nullptr);
};

}  // namespace qwenimage
}  // namespace coffin
