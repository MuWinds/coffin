// Prompt / 图像预处理实现（见 include/coffin/models/qwenimage/prompt.hpp）。

#include "coffin/models/qwenimage/prompt.hpp"

#include "qwenimage_internal.hpp"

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

// 把第一段占位槽替换成 N 个图像槽（多图按 prompt.py 的追加顺序）。
std::string expand_slots(const std::string& body, int n_images) {
  std::string slot = kImgSlot;
  for (int i = 2; i <= n_images; ++i) {
    slot += " <image" + std::to_string(i) +
            "><|vision_start|><|image_pad|><|vision_end|>";
  }
  const size_t at = body.find(kImgSlot);
  if (at == std::string::npos) return body;
  return body.substr(0, at) + slot + body.substr(at + std::string(kImgSlot).size());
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

std::string resolve_preprocessor(const std::string& dir) {
  namespace fs = std::filesystem;
  const fs::path root(dir);
  for (const fs::path& cand :
       {root / "preprocessor_config.json",
        root / "processor" / "preprocessor_config.json",
        root / "text_encoder" / "preprocessor_config.json"}) {
    if (fs::exists(cand)) return cand.string();
  }
  return "";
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

Prompter::Prompter(const std::string& dir)
    : tok_(Tokenizer::load(resolve_tokenizer(dir))),
      resize_(patch_ * merge_, 256 * 256, 4096 * 4096) {
  std::string pre = resolve_preprocessor(dir);
  if (!pre.empty()) {
    Json pc = Json::parse_file(pre);
    patch_ = pc.get_int("patch_size", patch_);
    merge_ = pc.get_int("merge_size", merge_);
    temporal_ = pc.get_int("temporal_patch_size", temporal_);
    in_channels_ = pc.get_int("in_channels", in_channels_);
    mean_ = static_cast<float>(
        pc.contains("image_mean") ? pc["image_mean"][0].as_number(0.5) : 0.5);
    std_ = static_cast<float>(
        pc.contains("image_std") ? pc["image_std"][0].as_number(0.5) : 0.5);
    if (pc.contains("size") && pc["size"].is_object()) {
      const Json& size = pc["size"];
      resize_ = SmartResize(patch_ * merge_,
                            size.get_int("shortest_edge", 256 * 256),
                            size.get_int("longest_edge", 4096 * 4096));
    }
  }
  // prompt.py: drop = len(tokenizer.encode(system segment).ids)
  const std::string sys_seg =
      std::string("<|im_start|>system\n") + kSysPrompt + "<|im_end|>\n";
  drop_ = static_cast<int>(tok_.encode(sys_seg, false).size());

  if (int id = tok_.token_to_id("<|image_pad|>"); id >= 0) img_token_id_ = id;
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

std::pair<int, int> Prompter::smart_resize(int h, int w) const {
  return resize_(h, w);
}

ImageData Prompter::resize_image(const ImageData& src, int rh, int rw) const {
  ImageData out;
  out.width = rw;
  out.height = rh;
  out.channels = 3;
  out.pixels.resize(static_cast<size_t>(rw) * rh * 3);
  const int h0 = src.height, w0 = src.width;
  for (int i = 0; i < rh; ++i) {
    const double y = h0 > 1 ? static_cast<double>(i) * (h0 - 1) / (rh - 1) : 0.0;
    const int y0 = static_cast<int>(std::floor(y));
    const int y1 = std::min(y0 + 1, h0 - 1);
    const double wy = y - y0;
    for (int j = 0; j < rw; ++j) {
      const double x = w0 > 1 ? static_cast<double>(j) * (w0 - 1) / (rw - 1) : 0.0;
      const int x0 = static_cast<int>(std::floor(x));
      const int x1 = std::min(x0 + 1, w0 - 1);
      const double wx = x - x0;
      for (int c = 0; c < 3; ++c) {
        auto at = [&](int yy, int xx) {
          return src.pixels[(yy * w0 + xx) * 3 + c] / 255.0;
        };
        const float v00 = static_cast<float>((1 - wy) * (1 - wx) * at(y0, x0) +
                                             wy * (1 - wx) * at(y1, x0) +
                                             (1 - wy) * wx * at(y0, x1) +
                                             wy * wx * at(y1, x1));
        out.pixels[(i * rw + j) * 3 + c] =
            static_cast<uint8_t>(std::round(std::max(0.0f, std::min(1.0f, v00)) * 255.0f));
      }
    }
  }
  return out;
}

ImagePatch Prompter::patches(const ImageData& img) const {
  const int h = img.height, w = img.width;
  const auto [rh, rw] = resize_(h, w);
  ImageData rs = resize_image(img, rh, rw);
  const int gh = rh / patch_, gw = rw / patch_;
  const int ph = patch_, pw = patch_;
  const int m = merge_;
  const int gwm = gw / m;
  const int patch_dim = in_channels_ * temporal_ * ph * pw;

  // 归一化到 [C, H, W] 平面数组。
  std::vector<float> arr(in_channels_ * rh * rw);
  for (int i = 0; i < rh; ++i) {
    for (int j = 0; j < rw; ++j) {
      for (int c = 0; c < in_channels_; ++c) {
        const float v = rs.pixels[(i * rw + j) * 3 + c] / 255.0f;
        arr[c * rh * rw + i * rw + j] = (v - mean_) / std_;
      }
    }
  }

  ImagePatch out;
  out.grid = {1, gh, gw};
  out.patches.shape = {gh * gw, patch_dim};
  out.patches.data.resize(static_cast<size_t>(gh * gw) * patch_dim);

  // 块序 (by, bx, dy, dx)：merge 窗口内 4 个 patch 相邻，merger 直接拼 4C。
  for (int br = 0; br < gh / m; ++br) {
    for (int bc = 0; bc < gw / m; ++bc) {
      for (int ir = 0; ir < m; ++ir) {
        for (int ic = 0; ic < m; ++ic) {
          const int token = ((br * gwm + bc) * m + ir) * m + ic;
          const int row = br * m + ir;
          const int col = bc * m + ic;
          for (int c = 0; c < in_channels_; ++c) {
            for (int t = 0; t < temporal_; ++t) {
              for (int i = 0; i < ph; ++i) {
                for (int j = 0; j < pw; ++j) {
                  const int idx = c * temporal_ * ph * pw + t * ph * pw + i * pw + j;
                  out.patches.data[token * patch_dim + idx] =
                      arr[c * rh * rw + (row * ph + i) * rw + (col * pw + j)];
                }
              }
            }
          }
        }
      }
    }
  }
  return out;
}

EncodedImage Prompter::encode_image(const std::string& prompt,
                                    const std::vector<ImageData>& images) const {
  if (images.empty())
    throw std::runtime_error("qwenimage encode_image: 至少需要一张图");
  const std::string arg = prompt.empty() ? " " : prompt;
  std::string body = fill_template(kTI2ITemplate, arg);
  body = expand_slots(body, static_cast<int>(images.size()));

  std::vector<int32_t> ids;
  for (int id : tok_.encode(body, false)) ids.push_back(static_cast<int32_t>(id));
  if (drop_ > 0 && static_cast<int>(ids.size()) > drop_) {
    ids.erase(ids.begin(), ids.begin() + drop_);
  }

  EncodedImage enc;
  int64_t total = 0;
  for (const ImageData& img : images) {
    ImagePatch p = patches(img);
    enc.grids.push_back(p.grid);
    total += p.patches.shape[0];
    enc.patches.data.insert(enc.patches.data.end(), p.patches.data.begin(),
                           p.patches.data.end());
  }
  enc.patches.shape = {total, patch_dim()};

  // 每个占位按 merger 输出 token 数展开（t*gh*gw/merge²）。
  int cursor = 0;
  for (int32_t v : ids) {
    if (v != img_token_id_) {
      enc.ids.push_back(v);
      continue;
    }
    const auto [t, gh, gw] = enc.grids[cursor++];
    const int n_out = t * gh * gw / (merge_ * merge_);
    enc.ids.insert(enc.ids.end(), n_out, img_token_id_);
  }
  if (cursor != static_cast<int>(enc.grids.size()))
    throw std::runtime_error("qwenimage encode_image: 占位与图像数不符");
  return enc;
}

}  // namespace qwenimage
}  // namespace coffin
