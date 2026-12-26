// Prompt / 图像预处理：模板、分词、图像占位展开、patch 切块。
//
// 端口 coffin/models/qwenimage/prompt.py。BPE 分词复用共享 coffin::Tokenizer；
// 本模块负责模板拼装、system 前缀丢弃、SmartResize、归一化与 patchify。
#pragma once

#include "coffin/models/qwenimage/common.hpp"
#include "coffin/tokenizer.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace coffin {
namespace qwenimage {

// Official ``smart_resize``: snap to a multiple of `factor`, clamp pixel count.
class SmartResize {
 public:
  SmartResize(int factor, int lo, int hi) : factor_(factor), lo_(lo), hi_(hi) {}

  // Returns `(h, w)` after resize; both multiples of `factor_`.
  std::pair<int, int> operator()(int height, int width) const;

  int factor() const { return factor_; }

 private:
  int round_factor(double v) const;
  int factor_, lo_, hi_;
};

// Prompt templates (mirror prompt.py; raw strings fed straight to the tokenizer,
// no chat-template application).
extern const char* const kSysPrompt;
extern const char* const kT2ITemplate;   // has one `{}` placeholder for the prompt
extern const char* const kTI2ITemplate;  // has `<image1>...` slot + `{}` prompt
extern const char* const kImgSlot;
// `<|image_pad|>` token id (text.py IMAGE_TOKEN_ID).
extern const int32_t kImageTokenId;

// 单张图的切块结果。
struct ImagePatch {
  std::tuple<int, int, int> grid;  // (t, gh, gw) patch 网格
  TensorF patches;                 // [gh*gw, patch_dim]，merge 块序
};

// 图生图预处理结果：展开后的 id 序列、每图网格与拼接后的 patch 矩阵。
struct EncodedImage {
  std::vector<int32_t> ids;
  std::vector<std::tuple<int, int, int>> grids;
  TensorF patches;  // [sum(gh*gw), patch_dim]
};

class Prompter {
 public:
  // Loads the tokenizer + preprocessor config from `dir` (searches common
  // layout variants). Computes the system-prefix drop length like prompt.py.
  explicit Prompter(const std::string& dir);

  // T2I: format the T2I template, tokenize, drop the system prefix.
  std::vector<int32_t> encode_text(const std::string& prompt) const;

  // I2I: format the TI2I template with one slot per image, tokenize, drop
  // prefix, expand each image placeholder into the vision-token count, patchify.
  EncodedImage encode_image(const std::string& prompt,
                            const std::vector<ImageData>& images) const;

  // 仅返回展开前的 id 序列（保留给旧调用方；不切块、不展开占位）。
  std::vector<int32_t> encode_image_ids(const std::string& prompt) const;

  int patch_size() const { return patch_; }
  int merge_size() const { return merge_; }
  int patch_dim() const { return in_channels_ * temporal_ * patch_ * patch_; }

  // `<|image_pad|>` 的词表 id（优先从分词器解析，兜底用真实模型常量）。
  int32_t image_token_id() const { return img_token_id_; }

  // SmartResize 后的目标 (h, w)。
  std::pair<int, int> smart_resize(int h, int w) const;
  // 双线性缩放：输出 [rh, rw, 3] RGB。
  ImageData resize_image(const ImageData& src, int rh, int rw) const;
  // 单图切块（归一化在内部完成）。
  ImagePatch patches(const ImageData& img) const;

  const Tokenizer& tokenizer() const { return tok_; }

 private:
  Tokenizer tok_;
  int drop_ = 0;
  int32_t img_token_id_ = 151655;
  int patch_ = 16, merge_ = 2, temporal_ = 2, in_channels_ = 3;
  float mean_ = 0.5f, std_ = 0.5f;
  SmartResize resize_;
};

}  // namespace qwenimage
}  // namespace coffin
