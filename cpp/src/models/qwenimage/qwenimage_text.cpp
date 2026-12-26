// Qwen3-VL 编码器实现：LLM 塔 + 视觉塔接入（见 include/coffin/models/qwenimage/text.hpp）。

#include "coffin/models/qwenimage/text.hpp"

#include "qwenimage_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace coffin {
namespace qwenimage {

namespace {

constexpr int32_t kImageToken = 151655;

struct Layer {
  FTensor ln1, ln2;
  FTensor q, k, v, o, qn, kn;
  FTensor gate, up, down;
};

// 半分配对 RoPE：cos/sin 为 [S, hd] 表，d 与 d+half 配对。
void apply_rope(std::vector<float>& x, int S, int heads, int hd,
                const std::vector<float>& cos, const std::vector<float>& sin) {
  const int half = hd / 2;
  for (int pos = 0; pos < S; ++pos) {
    for (int h = 0; h < heads; ++h) {
      for (int f = 0; f < half; ++f) {
        const float c = cos[pos * hd + f];
        const float s = sin[pos * hd + f];
        const int d0 = h * hd + f;
        const int d1 = h * hd + half + f;
        const size_t i0 = pos * heads * hd + d0;
        const size_t i1 = pos * heads * hd + d1;
        const float x0 = x[i0], x1 = x[i1];
        x[i0] = x0 * c - x1 * s;
        x[i1] = x0 * s + x1 * c;
      }
    }
  }
}

}  // namespace

struct TextEncoder::Impl {
  WeightStore ws;
  int hidden = 0, vocab = 0, nh = 0, nkv = 0, hd = 0, layers = 0;
  float eps = 1e-6f;
  float theta = 10000.0f;
  std::vector<int> msec;
  bool interleaved = true;
  FTensor embed;
  std::vector<Layer> blocks;
  std::unique_ptr<VisionTower> vision;
};

TextEncoder::TextEncoder(const std::string& text_dir, bool /*verbose*/) {
  impl_ = std::make_unique<Impl>();
  Impl& p = *impl_;
  Json root = read_json_file(text_dir + "/config.json");
  Json cfg = root.contains("text_config") ? root["text_config"] : root;
  p.hidden = cfg.get_int("hidden_size");
  p.nh = cfg.get_int("num_attention_heads");
  p.nkv = cfg.get_int("num_key_value_heads");
  p.hd = cfg.get_int("head_dim");
  p.layers = cfg.get_int("num_hidden_layers");
  p.eps = static_cast<float>(cfg.get_number("rms_norm_eps", 1e-6));
  p.theta = static_cast<float>(cfg.get_number("rope_theta", 10000.0));

  Json rope_scaling = cfg.contains("rope_scaling") ? cfg["rope_scaling"] : Json();
  p.msec = {24, 20, 20};
  if (rope_scaling.contains("mrope_section")) {
    p.msec.clear();
    for (const Json& v : rope_scaling["mrope_section"].items())
      p.msec.push_back(v.as_int());
  }
  p.interleaved = rope_scaling.get_bool("mrope_interleaved", true);

  p.ws = load_qwen_weights(text_dir);

  auto W = [&](const std::string& n) { return to_ftensor(qwen_dense(p.ws, n)); };
  p.embed = W("model.language_model.embed_tokens.weight");
  p.vocab = p.embed.size(0);

  for (int i = 0; i < p.layers; ++i) {
    std::string b = "model.language_model.layers." + std::to_string(i) + ".";
    Layer L;
    L.ln1 = W(b + "input_layernorm.weight");
    L.ln2 = W(b + "post_attention_layernorm.weight");
    L.q = W(b + "self_attn.q_proj.weight");
    L.k = W(b + "self_attn.k_proj.weight");
    L.v = W(b + "self_attn.v_proj.weight");
    L.o = W(b + "self_attn.o_proj.weight");
    L.qn = W(b + "self_attn.q_norm.weight");
    L.kn = W(b + "self_attn.k_norm.weight");
    L.gate = W(b + "mlp.gate_proj.weight");
    L.up = W(b + "mlp.up_proj.weight");
    L.down = W(b + "mlp.down_proj.weight");
    p.blocks.push_back(std::move(L));
  }

  if (root.contains("vision_config")) {
    VisionConfig vc = VisionConfig::from_json(root["vision_config"]);
    p.vision = std::make_unique<VisionTower>(vc, p.ws);
  }

  hidden_ = p.hidden;
  vocab_ = p.vocab;
}

TextEncoder::~TextEncoder() = default;

TensorF TextEncoder::encode(const std::vector<int32_t>& ids,
                             const std::vector<VisionInput>& images) {
  Impl& p = *impl_;
  const int S = static_cast<int>(ids.size());
  const int h = p.hidden, nh = p.nh, nkv = p.nkv, hd = p.hd;
  const int inter = p.blocks[0].gate.size(0);

  // 图像段定位（与 ids 中的图像占位段按序对齐）。
  std::vector<std::pair<int, int>> runs;
  for (int i = 0; i < S; ++i) {
    if (ids[i] != kImageToken) continue;
    int j = i;
    while (j < S && ids[j] == kImageToken) ++j;
    runs.emplace_back(i, j);
    i = j - 1;
  }
  if (!images.empty() && static_cast<int>(runs.size()) != static_cast<int>(images.size()))
    throw std::runtime_error(
        "qwenimage text: 图像段数与传入图像特征数不一致");

  // mRoPE 三轴位置号：文本段三轴同号；图像段 (0, h, w) 且整段以段首起算。
  std::vector<std::vector<int64_t>> pos(3, std::vector<int64_t>(S, 0));
  if (images.empty()) {
    for (int s = 0; s < S; ++s) {
      pos[0][s] = s;
      pos[1][s] = s;
      pos[2][s] = s;
    }
  } else {
    int g = 0;
    for (int i = 0; i < S;) {
      if (ids[i] != kImageToken) {
        int j = i;
        while (j < S && ids[j] != kImageToken) ++j;
        for (int s = i; s < j; ++s) {
          pos[0][s] = s;
          pos[1][s] = s;
          pos[2][s] = s;
        }
        i = j;
        continue;
      }
      int j = i;
      while (j < S && ids[j] == kImageToken) ++j;
      const VisionInput& vi = images[g];
      const int mh = vi.gh / p.vision->config().spatial_merge_size;
      const int mw = vi.gw / p.vision->config().spatial_merge_size;
      const int n = j - i;
      if (vi.t * mh * mw != n)
        throw std::runtime_error("qwenimage text: 图像 token 数与网格不符");
      for (int r = 0; r < n; ++r) {
        pos[0][i + r] = i;
        pos[1][i + r] = i + r / mw;
        pos[2][i + r] = i + r % mw;
      }
      ++g;
      i = j;
    }
  }

  // mRoPE cos/sin 表：半数频率按 j%3 分配 t/h/w 轴，其余走 t 轴。
  const int half = hd / 2;
  std::vector<float> inv(half);
  for (int f = 0; f < half; ++f)
    inv[f] = static_cast<float>(
        1.0 / std::pow(p.theta, static_cast<double>(2 * f) / hd));
  std::vector<int> axis(half, 0);
  if (p.interleaved) {
    for (int dim = 1; dim <= 2; ++dim) {
      const int length = std::min(p.msec[dim] * 3, half);
      for (int f = dim; f < length; f += 3) axis[f] = dim;
    }
  } else {
    int at = 0;
    for (int dim = 0; dim < 3; ++dim) {
      for (int f = at; f < at + p.msec[dim] && f < half; ++f) axis[f] = dim;
      at += p.msec[dim];
    }
  }
  std::vector<float> cos(S * hd), sin(S * hd);
  for (int s = 0; s < S; ++s) {
    for (int f = 0; f < half; ++f) {
      const float phase = static_cast<float>(pos[axis[f]][s]) * inv[f];
      cos[s * hd + f] = std::cos(phase);
      sin[s * hd + f] = std::sin(phase);
      cos[s * hd + half + f] = std::cos(phase);
      sin[s * hd + half + f] = std::sin(phase);
    }
  }

  std::vector<float> x(S * h, 0.0f);
  for (int i = 0; i < S; ++i) {
    int32_t tok = ids[i];
    if (tok == kImageToken) continue;  // 图像行由视觉特征散射覆盖
    if (tok < 0 || tok >= p.vocab)
      throw std::runtime_error("qwenimage text: token id out of vocab range");
    std::copy(p.embed.data.begin() + tok * h, p.embed.data.begin() + (tok + 1) * h,
              x.begin() + i * h);
  }

  // 视觉塔特征：merged 散射进图像行，deepstack 分支留给 LLM 层后叠加。
  std::vector<VisionOutput> vis;
  if (!images.empty()) {
    for (const VisionInput& vi : images) {
      vis.push_back(
          p.vision->forward(vi.t, vi.gh, vi.gw, vi.patches.data));
    }
    for (size_t k = 0; k < runs.size(); ++k) {
      const auto [a, b] = runs[k];
      const TensorF& f = vis[k].merged;
      if (static_cast<int>(f.shape[0]) != b - a)
        throw std::runtime_error("qwenimage text: 视觉特征行数与图像段不符");
      std::copy(f.data.begin(), f.data.end(), x.begin() + a * h);
    }
  }

  for (int li = 0; li < p.layers; ++li) {
    const Layer& L = p.blocks[li];
    std::vector<float> y(S * h);
    rmsnorm(x.data(), L.ln1.f32(), S, h, p.eps, y.data());

    std::vector<float> q(S * nh * hd), k(S * nkv * hd), v(S * nkv * hd);
    {
      std::vector<float> qh(S * nh * hd), kh(S * nkv * hd);
      gemm_nt(y.data(), L.q.f32(), qh.data(), S, nh * hd, h);
      gemm_nt(y.data(), L.k.f32(), kh.data(), S, nkv * hd, h);
      gemm_nt(y.data(), L.v.f32(), v.data(), S, nkv * hd, h);
      rmsnorm(qh.data(), L.qn.f32(), S * nh, hd, p.eps, qh.data());
      rmsnorm(kh.data(), L.kn.f32(), S * nkv, hd, p.eps, kh.data());
      apply_rope(qh, S, nh, hd, cos, sin);
      apply_rope(kh, S, nkv, hd, cos, sin);
      q = std::move(qh);
      k = std::move(kh);
    }

    std::vector<float> att(S * h);
    for (int head = 0; head < nh; ++head) {
      int kv = head * nkv / nh;
      std::vector<float> scores(S * S);
      for (int i = 0; i < S; ++i) {
        for (int j = 0; j <= i; ++j) {
          float acc = 0.0f;
          for (int d = 0; d < hd; ++d) {
            acc += q[(i * nh + head) * hd + d] * k[(j * nkv + kv) * hd + d];
          }
          scores[i * S + j] = acc / std::sqrt(static_cast<float>(hd));
        }
        for (int j = i + 1; j < S; ++j) scores[i * S + j] = -std::numeric_limits<float>::infinity();
      }
      softmax_rows(scores.data(), S, S);
      for (int i = 0; i < S; ++i) {
        for (int d = 0; d < hd; ++d) {
          float acc = 0.0f;
          for (int j = 0; j <= i; ++j)
            acc += scores[i * S + j] * v[(j * nkv + kv) * hd + d];
          att[i * h + head * hd + d] = acc;
        }
      }
    }
    std::vector<float> o(S * h);
    gemm_nt(att.data(), L.o.f32(), o.data(), S, h, h);
    for (int i = 0; i < S * h; ++i) x[i] += o[i];

    std::vector<float> n2(S * h);
    rmsnorm(x.data(), L.ln2.f32(), S, h, p.eps, n2.data());
    std::vector<float> g(S * inter), u(S * inter);
    gemm_nt(n2.data(), L.gate.f32(), g.data(), S, inter, h);
    gemm_nt(n2.data(), L.up.f32(), u.data(), S, inter, h);
    silu_inplace(g.data(), g.size());
    for (int i = 0; i < S * inter; ++i) g[i] *= u[i];
    std::vector<float> mlp(S * h);
    gemm_nt(g.data(), L.down.f32(), mlp.data(), S, h, inter);
    for (int i = 0; i < S * h; ++i) x[i] += mlp[i];

    // deepstack：第 li 个 LLM 层之后，把对应分支特征加到图像行。
    if (!vis.empty() && li < static_cast<int>(vis[0].deepstack.size())) {
      for (size_t k = 0; k < runs.size(); ++k) {
        const auto [a, b] = runs[k];
        const TensorF& ds = vis[k].deepstack[li];
        for (int r = a; r < b; ++r)
          for (int d = 0; d < h; ++d) x[r * h + d] += ds.data[(r - a) * h + d];
      }
    }
  }

  TensorF out;
  out.shape = {S, h};
  out.data = std::move(x);
  return out;
}

}  // namespace qwenimage
}  // namespace coffin
