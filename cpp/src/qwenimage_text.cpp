// Plain LLM tower port (see include/coffin/qwenimage/text.hpp).

#include "coffin/qwenimage/text.hpp"

#include "qwenimage_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace coffin {
namespace qwenimage {

namespace {

struct Layer {
  FTensor ln1, ln2;
  FTensor q, k, v, o, qn, kn;
  FTensor gate, up, down;
};

std::vector<float> rope_half(const std::vector<float>& x, int S, int nh, int hd,
                             float theta) {
  std::vector<float> out(x);
  int half = hd / 2;
  for (int pos = 0; pos < S; ++pos) {
    for (int h = 0; h < nh; ++h) {
      for (int f = 0; f < half; ++f) {
        float freq = 1.0f / std::pow(theta, static_cast<float>(2 * f) / hd);
        float ph = static_cast<float>(pos) * freq;
        float c = std::cos(ph), s = std::sin(ph);
        int d0 = f, d1 = f + half;
        size_t i0 = (pos * nh + h) * hd + d0;
        size_t i1 = (pos * nh + h) * hd + d1;
        float x0 = out[i0], x1 = out[i1];
        out[i0] = x0 * c - x1 * s;
        out[i1] = x0 * s + x1 * c;
      }
    }
  }
  return out;
}

}  // namespace

struct TextEncoder::Impl {
  WeightStore ws;
  int hidden = 0, vocab = 0, nh = 0, nkv = 0, hd = 0, layers = 0;
  float eps = 1e-6f;
  float theta = 10000.0f;
  FTensor embed;
  std::vector<Layer> blocks;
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

  hidden_ = p.hidden;
  vocab_ = p.vocab;
}

TextEncoder::~TextEncoder() = default;

TensorF TextEncoder::encode(const std::vector<int32_t>& ids,
                            const std::vector<std::string>& images) {
  if (!images.empty()) {
    throw std::runtime_error(
        "qwenimage text encoder: vision tower / image features are not implemented "
        "(P1). Plain text-only encoding is supported.");
  }
  Impl& p = *impl_;
  const int S = static_cast<int>(ids.size());
  const int h = p.hidden, nh = p.nh, nkv = p.nkv, hd = p.hd, inter = p.blocks[0].gate.size(0);

  std::vector<float> x(S * h);
  for (int i = 0; i < S; ++i) {
    int32_t tok = ids[i];
    if (tok < 0 || tok >= p.vocab)
      throw std::runtime_error("qwenimage text: token id out of vocab range");
    std::copy(p.embed.data.begin() + tok * h, p.embed.data.begin() + (tok + 1) * h,
              x.begin() + i * h);
  }

  for (const Layer& L : p.blocks) {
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
      q = rope_half(qh, S, nh, hd, p.theta);
      k = rope_half(kh, S, nkv, hd, p.theta);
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
  }

  TensorF out;
  out.shape = {S, h};
  out.data = std::move(x);
  return out;
}

}  // namespace qwenimage
}  // namespace coffin
