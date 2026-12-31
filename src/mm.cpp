// Coffin.cpp -- 多模态输入值类型与叶子辅助函数实现（对应 Python ``utils/mm_input.py``）。
//
// Module: coffin/mm。引擎调度读 spans/digest，模型前向读 embeds/positions，缓存层
// 读 media id。本文件不依赖模型或缓存模块。
//
// Constraints:
//   * 嵌入与位置都按 prompt 绝对坐标寻址，分块边界不做特判。
//   * SHA-256 为自包含最小实现，不引入第三方加密库。

#include "coffin/mm.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace coffin {

namespace {

// 最小 SHA-256（FIPS 180-4），仅用于图像内容 digest 与媒体 id。

const uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u,
    0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u,
    0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
    0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu,
    0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au,
    0x5b9cca4fu, 0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }

struct Sha256 {
  uint32_t h[8];
  uint8_t block[64];
  size_t block_len = 0;
  uint64_t total = 0;

  Sha256() {
    static const uint32_t iv[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                   0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    std::memcpy(h, iv, sizeof(iv));
  }

  void compress(const uint8_t* p) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i)
      w[i] = (uint32_t(p[i * 4]) << 24) | (uint32_t(p[i * 4 + 1]) << 16) |
             (uint32_t(p[i * 4 + 2]) << 8) | uint32_t(p[i * 4 + 3]);
    for (int i = 16; i < 64; ++i) {
      uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; ++i) {
      uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      uint32_t ch = (e & f) ^ (~e & g);
      uint32_t t1 = hh + S1 + ch + kSha256K[i] + w[i];
      uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      uint32_t t2 = S0 + maj;
      hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }

  void update(const uint8_t* data, size_t len) {
    total += len;
    while (len > 0) {
      size_t take = std::min(len, size_t(64 - block_len));
      std::memcpy(block + block_len, data, take);
      block_len += take;
      data += take;
      len -= take;
      if (block_len == 64) {
        compress(block);
        block_len = 0;
      }
    }
  }

  void finish_bytes(uint8_t out[32]) {
    uint64_t bits = total * 8;
    uint8_t pad = 0x80;
    update(&pad, 1);
    uint8_t zero = 0;
    while (block_len != 56) update(&zero, 1);
    uint8_t lenbuf[8];
    for (int i = 0; i < 8; ++i) lenbuf[i] = uint8_t((bits >> (56 - 8 * i)) & 0xffu);
    update(lenbuf, 8);
    for (int i = 0; i < 8; ++i) {
      out[i * 4 + 0] = uint8_t((h[i] >> 24) & 0xffu);
      out[i * 4 + 1] = uint8_t((h[i] >> 16) & 0xffu);
      out[i * 4 + 2] = uint8_t((h[i] >> 8) & 0xffu);
      out[i * 4 + 3] = uint8_t(h[i] & 0xffu);
    }
  }

  std::string finish() {
    uint8_t bytes[32];
    finish_bytes(bytes);
    std::ostringstream os;
    os << std::hex << std::setfill('0');
    for (int i = 0; i < 32; ++i) os << std::setw(2) << int(bytes[i]);
    return os.str();
  }
};

}  // namespace

// MMInput 几何

int MMInput::num_image_tokens() const {
  int n = 0;
  for (const auto& sp : spans) n += sp.second - sp.first;
  return n;
}

int MMInput::hidden() const {
  const int n = num_image_tokens();
  if (n <= 0) return 0;
  return static_cast<int>(embeds.size()) / n;
}

void MMInput::validate() const {
  if (prompt_len < 0) throw std::runtime_error("MMInput: prompt_len 不能为负");
  if (static_cast<int>(positions.size()) != 3 * prompt_len) {
    throw std::runtime_error("MMInput: positions 宽度不等于 prompt_len（应为 3*prompt_len）");
  }
  const int n_tok = num_image_tokens();
  if (n_tok == 0) {
    if (!embeds.empty()) throw std::runtime_error("MMInput: 纯文本请求不应携带嵌入");
    if (!digest.empty()) throw std::runtime_error("MMInput: 纯文本请求 digest 应为空");
    return;
  }
  if (digest.empty()) {
    throw std::runtime_error("MMInput: 有图像区间但 digest 为空；基数树无法给块键加盐");
  }
  if (static_cast<int>(embeds.size()) % n_tok != 0) {
    throw std::runtime_error("MMInput: 嵌入行数不能被占位 token 数整除");
  }
  if (static_cast<int>(grid_thw.size()) != 3 * num_images()) {
    throw std::runtime_error("MMInput: grid_thw 长度应为 3*num_images");
  }
  for (const auto& sp : spans) {
    if (sp.first < 0 || sp.second > prompt_len || sp.second <= sp.first) {
      throw std::runtime_error("MMInput: 图像区间越界");
    }
  }
}

// 占位区间 / mRoPE 位置

std::vector<ImageSpan> find_image_spans(const std::vector<int>& input_ids,
                                        int image_token_id) {
  std::vector<ImageSpan> spans;
  int start = -1;
  for (size_t i = 0; i < input_ids.size(); ++i) {
    if (input_ids[i] == image_token_id) {
      if (start < 0) start = static_cast<int>(i);
    } else if (start >= 0) {
      spans.emplace_back(start, static_cast<int>(i));
      start = -1;
    }
  }
  if (start >= 0) spans.emplace_back(start, static_cast<int>(input_ids.size()));
  return spans;
}

std::pair<std::vector<int>, int> mrope_positions(
    const std::vector<ImageSpan>& spans, const std::vector<int>& grid_thw,
    int prompt_len, int spatial_merge) {
  if (prompt_len < 0) throw std::runtime_error("mrope_positions: prompt_len 不能为负");
  std::vector<int> positions(3 * prompt_len, 0);
  if (spans.empty()) {
    // 纯文本：三轴退化为同一维游标，rope_delta 为 0。
    for (int i = 0; i < prompt_len; ++i) {
      for (int a = 0; a < 3; ++a) positions[a * prompt_len + i] = i;
    }
    return {positions, 0};
  }

  if (static_cast<int>(grid_thw.size()) != 3 * static_cast<int>(spans.size())) {
    throw std::runtime_error("mrope_positions: grid_thw 与图像区间数量不一致");
  }

  auto at = [&](int axis, int col) -> int& { return positions[axis * prompt_len + col]; };

  int cur_tok = 0;
  int cur_pos = 0;
  for (size_t gi = 0; gi < spans.size(); ++gi) {
    const int start = spans[gi].first;
    const int end = spans[gi].second;
    if (start > cur_tok) {
      // 前导文本段：三轴同游标，游标每 token 前进一。
      const int n = start - cur_tok;
      for (int i = 0; i < n; ++i) {
        const int v = cur_pos + i;
        at(0, cur_tok + i) = v;
        at(1, cur_tok + i) = v;
        at(2, cur_tok + i) = v;
      }
      cur_tok = start;
      cur_pos += n;
    }
    const int t = grid_thw[gi * 3 + 0];
    const int gh = grid_thw[gi * 3 + 1];
    const int gw = grid_thw[gi * 3 + 2];
    const int llm_h = gh / spatial_merge;
    const int llm_w = gw / spatial_merge;
    const int n_img = end - start;
    const int expect = llm_h * llm_w * std::max(t, 1);
    if (n_img != expect) {
      throw std::runtime_error("mrope_positions: 图像 " + std::to_string(gi) +
                               " 占位 token " + std::to_string(n_img) + " 个，但网格 " +
                               std::to_string(gh) + "x" + std::to_string(gw) + " 合并后应为 " +
                               std::to_string(expect));
    }
    for (int r = 0; r < llm_h; ++r) {
      for (int c = 0; c < llm_w; ++c) {
        const int tok = start + r * llm_w + c;
        at(0, tok) = cur_pos;                       // T 停在游标
        at(1, tok) = cur_pos + r;                   // H 沿合并网格走
        at(2, tok) = cur_pos + c;                   // W 沿合并网格走
      }
    }
    cur_tok = end;
    cur_pos = std::max(cur_pos + llm_h - 1, cur_pos + llm_w - 1) + 1;
  }
  if (cur_tok < prompt_len) {
    // 尾部文本段。
    const int n = prompt_len - cur_tok;
    for (int i = 0; i < n; ++i) {
      const int v = cur_pos + i;
      at(0, cur_tok + i) = v;
      at(1, cur_tok + i) = v;
      at(2, cur_tok + i) = v;
    }
  }

  int max_pos = 0;
  for (int v : positions) max_pos = std::max(max_pos, v);
  const int rope_delta = max_pos + 1 - prompt_len;
  return {positions, rope_delta};
}

// Digest / 媒体 id

std::string image_digest(const std::vector<std::vector<unsigned char>>& chunks) {
  if (chunks.empty()) return "";
  Sha256 ctx;
  for (const auto& chunk : chunks) {
    uint64_t len = chunk.size();
    uint8_t lenbuf[8];
    for (int i = 0; i < 8; ++i) lenbuf[i] = uint8_t((len >> (8 * i)) & 0xffu);
    ctx.update(lenbuf, 8);
    if (!chunk.empty()) ctx.update(chunk.data(), chunk.size());
  }
  return ctx.finish();
}

int64_t media_id_for(const std::string& digest, int index) {
  const std::string payload = digest + "#" + std::to_string(index);
  Sha256 ctx;
  ctx.update(reinterpret_cast<const uint8_t*>(payload.data()), payload.size());
  uint8_t bytes[32];
  ctx.finish_bytes(bytes);
  uint64_t raw = 0;
  for (int i = 0; i < 8; ++i) raw |= uint64_t(bytes[i]) << (8 * i);  // 小端
  const uint64_t masked = raw & ((uint64_t(1) << 63) - 1);
  return static_cast<int64_t>(masked | 1ULL);
}

std::vector<int64_t> media_ids(const MMInput& mm) {
  std::vector<int64_t> ids(mm.prompt_len, 0);
  if (!mm.has_image()) return ids;
  for (size_t gi = 0; gi < mm.spans.size(); ++gi) {
    const int64_t mid = media_id_for(mm.digest, static_cast<int>(gi));
    const int a = mm.spans[gi].first;
    const int b = mm.spans[gi].second;
    for (int p = a; p < b; ++p) ids[p] = mid;
  }
  return ids;
}

// 组装 / 切片

MMInput make_mm(const std::vector<int>& tokens, const std::vector<float>& embeds,
                const std::vector<int>& grid_thw, int image_token_id,
                int spatial_merge, const std::string& digest) {
  MMInput mm;
  mm.spans = find_image_spans(tokens, image_token_id);
  mm.prompt_len = static_cast<int>(tokens.size());
  mm.grid_thw = grid_thw;
  mm.embeds = embeds;
  mm.digest = digest;

  auto [positions, rope_delta] =
      mrope_positions(mm.spans, grid_thw, mm.prompt_len, spatial_merge);
  mm.positions = std::move(positions);
  mm.rope_delta = rope_delta;

  mm.validate();
  return mm;
}

std::vector<float> slice_embeds(const MMInput& mm, int start, int end) {
  std::vector<float> out;
  const int hidden = mm.hidden();
  if (hidden <= 0) return out;
  int offset = 0;
  for (const auto& sp : mm.spans) {
    const int a = std::max(sp.first, start);
    const int b = std::min(sp.second, end);
    if (a < b) {
      const int rows = b - a;
      const size_t base = static_cast<size_t>(offset + (a - sp.first)) * hidden;
      out.insert(out.end(), mm.embeds.begin() + base,
                 mm.embeds.begin() + base + static_cast<size_t>(rows) * hidden);
    }
    offset += sp.second - sp.first;
  }
  return out;
}

// mRoPE cos/sin 合成

void mrope_cos_sin(int64_t t, int64_t h, int64_t w, const float* inv_freq, int half,
                   const std::vector<int64_t>& sections, float* cos_out,
                   float* sin_out) {
  const int64_t sec_h = sections.size() > 1 ? sections[1] : 0;
  const int64_t sec_w = sections.size() > 2 ? sections[2] : 0;
  for (int j = 0; j < half; ++j) {
    int64_t pos;
    const int axis = j % 3;
    if (axis == 1 && j < 3 * sec_h) {
      pos = h;
    } else if (axis == 2 && j < 3 * sec_w) {
      pos = w;
    } else {
      pos = t;
    }
    const float freq = static_cast<float>(pos) * inv_freq[j];
    const float c = std::cos(freq);
    const float s = std::sin(freq);
    cos_out[j] = c;
    sin_out[j] = s;
    cos_out[j + half] = c;
    sin_out[j + half] = s;
  }
}

// 最小图像前端

namespace {
// Qwen 视觉标准归一化常量（与 Python processor 一致）。
constexpr float kNormMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
constexpr float kNormStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};
}  // namespace

std::vector<int> grid_from_image(int width, int height, int patch_size,
                                 int temporal_patch_size) {
  if (width <= 0 || height <= 0 || patch_size <= 0 || temporal_patch_size <= 0) {
    throw std::runtime_error("grid_from_image: 尺寸/patch 必须为正");
  }
  if (width % patch_size != 0 || height % patch_size != 0) {
    throw std::runtime_error("grid_from_image: 图像尺寸不是 patch_size 的整数倍");
  }
  return {1, height / patch_size, width / patch_size};
}

std::vector<int> expand_image_tokens(const std::vector<int>& tokens,
                                     const std::vector<int>& grid_thw,
                                     int image_token_id, int spatial_merge) {
  std::vector<ImageSpan> spans = find_image_spans(tokens, image_token_id);
  if (spans.empty()) return tokens;
  if (static_cast<int>(grid_thw.size()) != 3 * static_cast<int>(spans.size())) {
    throw std::runtime_error("expand_image_tokens: grid_thw 与图像占位段数量不一致");
  }
  const int merge_unit = spatial_merge * spatial_merge;
  std::vector<int> out;
  out.reserve(tokens.size());
  size_t gi = 0;
  for (size_t i = 0; i < tokens.size();) {
    if (gi < spans.size() && static_cast<int>(i) == spans[gi].first) {
      const int t = grid_thw[gi * 3 + 0];
      const int h = grid_thw[gi * 3 + 1];
      const int w = grid_thw[gi * 3 + 2];
      const int n = (t * h * w) / merge_unit;
      for (int k = 0; k < n; ++k) out.push_back(image_token_id);
      i = spans[gi].second;
      ++gi;
    } else {
      out.push_back(tokens[i]);
      ++i;
    }
  }
  return out;
}

std::vector<float> pixel_values_from_rgb(const unsigned char* rgb, int width, int height,
                                         int channels, int patch_size,
                                         int temporal_patch_size,
                                         int spatial_merge_size) {
  if (channels != 3) throw std::runtime_error("pixel_values_from_rgb: 仅支持 RGB 三通道");
  if (width <= 0 || height <= 0 || patch_size <= 0 || temporal_patch_size <= 0 ||
      spatial_merge_size <= 0) {
    throw std::runtime_error("pixel_values_from_rgb: 尺寸/patch/merge 必须为正");
  }
  if (width % patch_size != 0 || height % patch_size != 0) {
    throw std::runtime_error("pixel_values_from_rgb: 图像尺寸不是 patch_size 的整数倍");
  }
  const int gh = height / patch_size;
  const int gw = width / patch_size;
  const int m = spatial_merge_size;
  if (gh % m != 0 || gw % m != 0) {
    throw std::runtime_error("pixel_values_from_rgb: patch 网格不是 merge_size 的整数倍");
  }
  const int n_patches = gh * gw;
  const int patch_dim = 3 * temporal_patch_size * patch_size * patch_size;
  std::vector<float> out(static_cast<size_t>(n_patches) * patch_dim, 0.0f);
  const int gwm = gw / m;
  const int T = temporal_patch_size;

  // Row order is merge-block order: (block_row, block_col, intra_r, intra_c).
  for (int br = 0; br < gh / m; ++br) {
    for (int bc = 0; bc < gwm; ++bc) {
      for (int ir = 0; ir < m; ++ir) {
        for (int ic = 0; ic < m; ++ic) {
          const int tok = ((br * gwm + bc) * m + ir) * m + ic;
          const int row = br * m + ir;
          const int col = bc * m + ic;
          const size_t patch_base = static_cast<size_t>(tok) * patch_dim;
          for (int c = 0; c < 3; ++c) {
            for (int t = 0; t < T; ++t) {
              for (int pr = 0; pr < patch_size; ++pr) {
                for (int pc = 0; pc < patch_size; ++pc) {
                  const int y = row * patch_size + pr;
                  const int x = col * patch_size + pc;
                  const size_t src = (static_cast<size_t>(y * width) + x) * 3;
                  const float v = static_cast<float>(rgb[src + c]) / 255.0f;
                  const int idx = ((c * T + t) * patch_size + pr) * patch_size + pc;
                  out[patch_base + idx] = (v - kNormMean[c]) / kNormStd[c];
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

}  // namespace coffin
