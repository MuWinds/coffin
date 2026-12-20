// Prompt / preprocessing port (see include/coffin/qwenimage/prompt.hpp).

#include "coffin/qwenimage/prompt.hpp"

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <stdexcept>

namespace coffin {
namespace qwenimage {

const char* const kSysPrompt = "Comprehend and analyze the provided prompt.";
const char* const kT2ITemplate =
    "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
    "<|im_start|>user\n{}<|im_end|>\n"
    "<|im_start|>assistant\n";
const char* const kTI2ITemplate =
    "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
    "<|im_start|>user\n<image1><|vision_start|><|image_pad|><|vision_end|>{}<|im_end|>\n"
    "<|im_start|>assistant\n";
const char* const kImgSlot =
    "<image1><|vision_start|><|image_pad|><|vision_end|>";
const int32_t kImageTokenId = 151655;

namespace {

// Replace the first ``{}`` placeholder (mirror prompt.py ``.format``).
std::string fill_template(const std::string& tmpl, const std::string& arg) {
  std::string out;
  out.reserve(tmpl.size());
  bool done = false;
  for (size_t i = 0; i < tmpl.size(); ++i) {
    if (!done && tmpl[i] == '{' && i + 1 < tmpl.size() && tmpl[i + 1] == '}') {
      out += arg;
      ++i;
      done = true;
    } else {
      out.push_back(tmpl[i]);
    }
  }
  return out;
}

std::string resolve_tokenizer(const std::string& dir) {
  namespace fs = std::filesystem;
  const bool is_file =
      dir.size() >= 5 && dir.compare(dir.size() - 5, 5, ".json") == 0;
  if (is_file) return dir;
  const fs::path root(dir);
  for (const fs::path& cand :
       {root / "tokenizer.json", root / "tokenizer" / "tokenizer.json",
        root / "text_encoder" / "tokenizer.json",
        root / "processor" / "tokenizer.json"}) {
    if (fs::exists(cand)) return cand.string();
  }
  throw std::runtime_error("qwenimage: tokenizer.json not found under " + dir);
}

}  // namespace

int SmartResize::round_factor(double v) const {
  long q = std::lround(v / factor_);
  return static_cast<int>(q) * factor_;
}

std::pair<int, int> SmartResize::operator()(int height, int width) const {
  if (height < width) std::swap(height, width);
  int h_bar = std::max(factor_, round_factor(height));
  int w_bar = std::max(factor_, round_factor(width));
  if (static_cast<long long>(h_bar) * w_bar > hi_) {
    double beta = std::sqrt(static_cast<double>(height * width) / hi_);
    h_bar = std::max(factor_, round_factor(height / beta));
    w_bar = std::max(factor_, round_factor(width / beta));
  } else if (static_cast<long long>(h_bar) * w_bar < lo_) {
    double beta = std::sqrt(static_cast<double>(lo_) / (height * width));
    h_bar = round_factor(height * beta);
    w_bar = round_factor(width * beta);
  }
  return {h_bar, w_bar};
}

Prompter::Prompter(const std::string& dir) : tok_(Tokenizer::load(resolve_tokenizer(dir))) {
  // prompt.py: drop = len(tokenizer.encode(system segment).ids)
  const std::string sys_seg =
      std::string("<|im_start|>system\n") + kSysPrompt + "<|im_end|>\n";
  drop_ = static_cast<int>(tok_.encode(sys_seg, false).size());
}

std::vector<int32_t> Prompter::encode_text(const std::string& prompt) const {
  const std::string arg = prompt.empty() ? " " : prompt;
  const std::string text = fill_template(kT2ITemplate, arg);
  std::vector<int32_t> ids;
  for (int id : tok_.encode(text, false)) ids.push_back(static_cast<int32_t>(id));
  if (drop_ > 0 && static_cast<int>(ids.size()) > drop_) {
    ids.erase(ids.begin(), ids.begin() + drop_);
  }
  return ids;
}

std::vector<int32_t> Prompter::encode_image_ids(const std::string& prompt) const {
  const std::string arg = prompt.empty() ? " " : prompt;
  const std::string text = fill_template(kTI2ITemplate, arg);
  std::vector<int32_t> ids;
  for (int id : tok_.encode(text, false)) ids.push_back(static_cast<int32_t>(id));
  if (drop_ > 0 && static_cast<int>(ids.size()) > drop_) {
    ids.erase(ids.begin(), ids.begin() + drop_);
  }
  return ids;
}

}  // namespace qwenimage
}  // namespace coffin
