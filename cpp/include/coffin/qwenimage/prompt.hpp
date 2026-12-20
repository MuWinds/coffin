// Prompt / image preprocessing for Qwen-Image-2.1.
//
// Ported from coffin/models/qwenimage/prompt.py. The BPE tokenizer is the
// shared coffin::Tokenizer (HF tokenizer.json); this module formats the raw
// prompt templates, tokenizes, and drops the system prefix ids exactly like
// the Python reference.
#pragma once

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

class Prompter {
 public:
  // Loads the tokenizer from `dir` (looks for tokenizer.json directly, then
  // `<dir>/tokenizer.json`). Computes the system-prefix drop length the same
  // way prompt.py does: encode the bare system segment and take its length.
  explicit Prompter(const std::string& dir);

  // T2I: format the T2I template, tokenize, drop the system prefix.
  std::vector<int32_t> encode_text(const std::string& prompt) const;

  // I2I: format the TI2I template (image slot + prompt), tokenize, drop prefix.
  // NOTE: the vision-tower patch features that normally populate the image-slot
  // rows are a known P1 gap; this returns plain text ids only.
  std::vector<int32_t> encode_image_ids(const std::string& prompt) const;

  const Tokenizer& tokenizer() const { return tok_; }

 private:
  Tokenizer tok_;
  int drop_ = 0;
};

}  // namespace qwenimage
}  // namespace coffin
