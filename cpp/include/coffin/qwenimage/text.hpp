// Qwen3-VL text encoder (LLM tower only; vision tower is a P1 gap).
//
// The real encoder is a 27-layer vision tower + 36-layer LLM with mRoPE,
// deepstack scattering and patch merger. This port implements the plain LLM
// tower (embedding + causal GQA attention + SwiGLU) used to produce
// ``prompt_embeds``; the vision tower, deepstack and image features are not
// implemented. Encoding images raises a clear exception.
#pragma once

#include "coffin/qwenimage/common.hpp"

#include <memory>
#include <string>
#include <vector>

namespace coffin {
namespace qwenimage {

class TextEncoder {
 public:
  explicit TextEncoder(const std::string& text_dir, bool verbose = false);
  ~TextEncoder();

  // Encode token ids -> [S, hidden] last-layer output (no final RMSNorm).
  // `images` must be empty; passing image features raises std::runtime_error.
  TensorF encode(const std::vector<int32_t>& ids,
                  const std::vector<std::string>& /*images*/ = {});

  int hidden() const { return hidden_; }
  int vocab() const { return vocab_; }

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  int hidden_ = 0, vocab_ = 0;
};

}  // namespace qwenimage
}  // namespace coffin
