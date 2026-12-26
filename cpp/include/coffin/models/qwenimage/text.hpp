// Qwen3-VL 文本编码器：LLM 塔 + Qwen3-VL 视觉塔（patch merger / deepstack）。
//
// 端口 coffin/models/qwenimage/text.py。编码器输出文本塔最后一层激活（不过
// final RMSNorm）；图像段先经视觉塔得到 merger 特征，再 masked_scatter 进
// 嵌入序列，deepstack 分支在对应 LLM 层之后叠加到图像行。
#pragma once

#include "coffin/models/qwenimage/common.hpp"
#include "coffin/models/qwenimage/vision.hpp"

#include <memory>
#include <string>
#include <vector>

namespace coffin {
namespace qwenimage {

// 单张条件图送入视觉塔的输入。
struct VisionInput {
  int t = 1;
  int gh = 0;
  int gw = 0;
  TensorF patches;  // [gh*gw, patch_dim]，merge 块序
};

class TextEncoder {
 public:
  explicit TextEncoder(const std::string& text_dir, bool verbose = false);
  ~TextEncoder();

  // Encode token ids -> [S, hidden] last-layer output (no final RMSNorm).
  // `images` 与 ids 中 ``<|image_pad|>`` 段按出现顺序一一对应；空列表走纯文本路径。
  TensorF encode(const std::vector<int32_t>& ids,
                 const std::vector<VisionInput>& images = {});

  int hidden() const { return hidden_; }
  int vocab() const { return vocab_; }

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  int hidden_ = 0, vocab_ = 0;
};

}  // namespace qwenimage
}  // namespace coffin
