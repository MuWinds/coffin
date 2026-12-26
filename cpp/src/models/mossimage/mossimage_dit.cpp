// MOSS-Image adaLN DiT (fp32 CPU port of models/mossimage/dit.py).
#include "coffin/models/mossimage/mossimage_dit.hpp"

#include "mossimage_internal.hpp"

#include "coffin/backend.hpp"
#include "coffin/weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace coffin {
namespace mossimage {
namespace {

struct TBlock {
  LinearWeight q, k, v, proj, ffn_gate, ffn_up, ffn_down;
  std::vector<float> qb, kb, vb, projb, fgb, fub, fdb;
  RmsGain norm1, norm2, q_norm, k_norm;
};

struct Layer {
  LinearWeight q, k, v, o, ffn_ug, ffn_down;
  RmsGain norm1, norm2, q_norm, k_norm;
};

struct DitWeights {
  LinearWeight video_w, tp, t0w, t2w, mod_all_w, fl;
  RmsGain fn;
  std::vector<float> video_b, tpb, t0b, t2b, mod_all_b;
  std::vector<TBlock> tblocks;
  std::vector<Layer> layers;
};

LinearWeight lw(const WeightStore& ws, const std::string& name) {
  return LinearWeight::from_store(ws, name);
}

// Native MOSS ``situ`` activation (moss.cu moss_situ_kernel):
//   a(g) = 4*tanh(g/4)*sigmoid(g), b(u) = 25*tanh(u/25), out = a*b.
inline float situ_gate(float g) {
  return 4.0f * std::tanh(g * 0.25f) / (1.0f + std::exp(-g));
}
inline float situ_up(float u) { return 25.0f * std::tanh(u * 0.04f); }

std::vector<float> bias(const WeightStore& ws, const std::string& name) {
  return ws.dense(name).to_f32_vec();
}

// Optional bias: FFN projections in the reference may be bias-free.
std::vector<float> bias_opt(const WeightStore& ws, const std::string& name) {
  if (!ws.has(name)) return {};
  return ws.dense(name).to_f32_vec();
}

void proj(const LinearWeight& w, const std::vector<float>& b, const float* x, int64_t m,
          float* out) {
  gemm_bias(w, b.empty() ? nullptr : b.data(), x, m, out);
}

// Four-coordinate partial RoPE tables: [N, hd] cos/sin, N = H*W + S.
void rope_tables(int64_t H, int64_t W, int64_t S, int64_t hd, double base,
                 std::vector<float>& cos_out, std::vector<float>& sin_out) {
  const int64_t bands = hd / 8;
  std::vector<double> freqs(bands);
  for (int64_t j = 0; j < bands; ++j)
    freqs[j] = std::pow(base, -static_cast<double>(j) / static_cast<double>(bands));

  const int64_t N = H * W + S;
  cos_out.assign(static_cast<size_t>(N) * hd, 0.0f);
  sin_out.assign(static_cast<size_t>(N) * hd, 0.0f);

  auto coord_at = [&](int64_t n, int d) -> double {
    if (n < H * W) {
      const int64_t h = n / W;
      const int64_t w = n % W;
      if (d == 0) return 0.0;
      if (d == 1) return static_cast<double>(S);
      if (d == 2) return static_cast<double>(h) - (H - 1) / 2.0;
      return static_cast<double>(w) - (W - 1) / 2.0;
    }
    const int64_t t = n - H * W;
    if (d == 0) return 0.0;
    if (d == 1) return static_cast<double>(t);
    return 0.0;
  };

  // 对齐 models/mossimage/dit.py: phase = coord[:, :, None] * bands[None, None, :]，
  // 展开成 [d=0..3, j=0..bands-1] 共 hd/2 维，后半段直接镜像复制以配合 rotate_half。
  const int64_t half = hd / 2;
  for (int64_t n = 0; n < N; ++n) {
    for (int d = 0; d < 4; ++d) {
      const double c = coord_at(n, d);
      for (int64_t j = 0; j < bands; ++j) {
        const double phase = c * freqs[j];
        const int64_t idx = d * bands + j;
        const float cv = static_cast<float>(std::cos(phase));
        const float sv = static_cast<float>(std::sin(phase));
        cos_out[n * hd + idx] = cv;
        sin_out[n * hd + idx] = sv;
        cos_out[n * hd + half + idx] = cv;
        sin_out[n * hd + half + idx] = sv;
      }
    }
  }
}

void rope_apply(const float* q, const float* k, const float* cos, const float* sin,
                int64_t rows, int64_t heads, int64_t hd, float* q_out, float* k_out) {
  const int64_t half = hd / 2;
  const int64_t hdim = heads * hd;
  for (int64_t r = 0; r < rows; ++r) {
    const float* c = cos + r * hd;
    const float* s = sin + r * hd;
    for (int64_t h = 0; h < heads; ++h) {
      const float* qh = q + r * hdim + h * hd;
      float* qoh = q_out + r * hdim + h * hd;
      const float* kh = k + r * hdim + h * hd;
      float* koh = k_out + r * hdim + h * hd;
      for (int64_t d = 0; d < half; ++d) {
        const float a = qh[d], b = qh[d + half];
        qoh[d] = a * c[d] - b * s[d];
        qoh[d + half] = b * c[d] + a * s[d];
        const float ka = kh[d], kb = kh[d + half];
        koh[d] = ka * c[d] - kb * s[d];
        koh[d + half] = kb * c[d] + ka * s[d];
      }
    }
  }
}

// One text refinement block (qkv, per-head q/k norm, RoPE, attention, SwiGLU).
void tblock_forward(const TBlock& tb, std::vector<float>& text, int64_t S, int64_t dim,
                    int64_t ffn, int64_t heads, int64_t hd, const float* cos,
                    const float* sin, int64_t hw) {
  const int64_t hdim = heads * hd;
  std::vector<float> n(dim * S);
  tb.norm1.apply(text.data(), S, n.data());

  std::vector<float> q(dim * S), k(dim * S), v(dim * S);
  proj(tb.q, tb.qb, n.data(), S, q.data());
  proj(tb.k, tb.kb, n.data(), S, k.data());
  proj(tb.v, tb.vb, n.data(), S, v.data());

  // Per-head RMSNorm on q/k, then RoPE on the text rows of the table.
  std::vector<float> qn(dim * S), kn(dim * S);
  for (int64_t r = 0; r < S; ++r) {
    for (int64_t h = 0; h < heads; ++h) {
      tb.q_norm.apply(q.data() + r * hdim + h * hd, 1, qn.data() + r * hdim + h * hd);
      tb.k_norm.apply(k.data() + r * hdim + h * hd, 1, kn.data() + r * hdim + h * hd);
    }
  }
  std::vector<float> qr(dim * S), kr(dim * S);
  rope_apply(qn.data(), kn.data(), cos + hw * hd, sin + hw * hd, S, heads, hd,
             qr.data(), kr.data());

  std::vector<float> attn(dim * S);
  self_attention(qr.data(), kr.data(), v.data(), S, heads, hd,
                 1.0f / std::sqrt(static_cast<float>(hd)), false, attn.data());

  std::vector<float> o(dim * S);
  proj(tb.proj, tb.projb, attn.data(), S, o.data());
  for (size_t i = 0; i < text.size(); ++i) text[i] += o[i];

  std::vector<float> n2(dim * S);
  tb.norm2.apply(text.data(), S, n2.data());
  std::vector<float> g(ffn * S), u(ffn * S);
  proj(tb.ffn_gate, tb.fgb, n2.data(), S, g.data());
  proj(tb.ffn_up, tb.fub, n2.data(), S, u.data());
  std::vector<float> a(ffn * S);
  for (int64_t d = 0; d < ffn * S; ++d) a[d] = situ_gate(g[d]) * situ_up(u[d]);
  std::vector<float> y(dim * S);
  proj(tb.ffn_down, tb.fdb, a.data(), S, y.data());
  for (size_t i = 0; i < text.size(); ++i) text[i] += y[i];
}

}  // namespace
}  // namespace mossimage

using namespace mossimage;

struct MossImageDit::Impl {
  DitWeights w;
};

MossImageDit::MossImageDit(const std::string& model_dir) : model_dir_(model_dir) {
  impl_ = std::make_unique<Impl>();
  WeightStore ws = load_weights(model_dir, false);

  Json cfg = read_json_file(join_path(model_dir, "config.json"));
  cfg_.dim = cfg.get_int("dim", 0);
  cfg_.ffn_dim = cfg.get_int("ffn_dim", 0);
  cfg_.num_heads = cfg.get_int("num_heads", 0);
  cfg_.num_layers = cfg.get_int("num_layers", 0);
  cfg_.text_dim = cfg.get_int("text_dim", 0);
  cfg_.freq_dim = cfg.get_int("freq_dim", 0);
  cfg_.latent_channels = cfg.get_int("latent_channels", 0);
  cfg_.rope_base = cfg.get_number("rope_base", 10000.0);
  if (cfg_.dim == 0 || cfg_.num_heads == 0)
    throw std::runtime_error("MossImageDit: config missing dim/num_heads");

  DitWeights& w = impl_->w;
  w.video_w = lw(ws, "video_embedder.weight");
  w.video_b = bias(ws, "video_embedder.bias");
  w.tp = lw(ws, "text_embedder.proj.weight");
  w.tpb = bias(ws, "text_embedder.proj.bias");
  w.t0w = lw(ws, "time_embedding.0.weight");
  w.t0b = bias(ws, "time_embedding.0.bias");
  w.t2w = lw(ws, "time_embedding.2.weight");
  w.t2b = bias(ws, "time_embedding.2.bias");

  // Shared block modulation (6x) + video head modulation (2x) fused along N.
  LinearWeight sw = lw(ws, "shared_block_modulation.weight");
  LinearWeight hw = lw(ws, "video_head_modulation.weight");
  w.mod_all_w = LinearWeight::concat({sw, hw});
  w.mod_all_b = [&] {
    std::vector<float> b = bias(ws, "shared_block_modulation.bias");
    std::vector<float> bh = bias(ws, "video_head_modulation.bias");
    b.insert(b.end(), bh.begin(), bh.end());
    return b;
  }();

  for (int i = 0; i < 2; ++i) {
    const std::string p = "text_embedder.blocks." + std::to_string(i) + ".";
    TBlock tb;
    LinearWeight qkv = lw(ws, p + "qkv.weight");
    std::vector<float> qkvb = bias(ws, p + "qkv.bias");
    const int64_t d = cfg_.dim;
    auto split = [&](int part) {
      Tensor t({d, d}, DType::F32);
      const float* src = qkv.dense.f32() + part * d * d;
      std::memcpy(t.f32(), src, static_cast<size_t>(d * d) * sizeof(float));
      return LinearWeight::from_dense(t);
    };
    tb.q = split(0);
    tb.k = split(1);
    tb.v = split(2);
    tb.qb.assign(qkvb.begin(), qkvb.begin() + d);
    tb.kb.assign(qkvb.begin() + d, qkvb.begin() + 2 * d);
    tb.vb.assign(qkvb.begin() + 2 * d, qkvb.end());
    tb.norm1 = RmsGain::plain(ws.dense(p + "norm1.weight"));
    tb.norm2 = RmsGain::plain(ws.dense(p + "norm2.weight"));
    tb.q_norm = RmsGain::plain(ws.dense(p + "q_norm.weight"));
    tb.k_norm = RmsGain::plain(ws.dense(p + "k_norm.weight"));
    tb.proj = lw(ws, p + "proj.weight");
    tb.projb = bias(ws, p + "proj.bias");
    tb.ffn_gate = lw(ws, p + "ffn_gate.weight");
    tb.fgb = bias_opt(ws, p + "ffn_gate.bias");
    tb.ffn_up = lw(ws, p + "ffn_up.weight");
    tb.fub = bias_opt(ws, p + "ffn_up.bias");
    tb.ffn_down = lw(ws, p + "ffn_down.weight");
    tb.fdb = bias_opt(ws, p + "ffn_down.bias");
    w.tblocks.push_back(std::move(tb));
  }

  for (int i = 0; i < cfg_.num_layers; ++i) {
    const std::string p = "layers." + std::to_string(i) + ".";
    Layer L;
    L.q = lw(ws, p + "proj.q.weight");
    L.k = lw(ws, p + "proj.k.weight");
    L.v = lw(ws, p + "proj.v.weight");
    L.o = lw(ws, p + "proj.o.weight");
    L.ffn_ug = lw(ws, p + "proj.ffn_up_gate.weight");
    L.ffn_down = lw(ws, p + "proj.ffn_down.weight");
    L.norm1 = RmsGain::plain(ws.dense(p + "norm1.weight"));
    L.norm2 = RmsGain::plain(ws.dense(p + "norm2.weight"));
    L.q_norm = RmsGain::plain(ws.dense(p + "q_norm.weight"));
    L.k_norm = RmsGain::plain(ws.dense(p + "k_norm.weight"));
    w.layers.push_back(std::move(L));
  }

  w.fn = RmsGain::plain(ws.dense("final_norm_video.weight"));
  w.fl = lw(ws, "final_linear_video.weight");
}

Tensor MossImageDit::forward(const Tensor& latent, float sigma, const Tensor& ctx,
                             const std::vector<int>& skip_layers) const {
  const DitWeights& w = impl_->w;
  const bool skipping = !skip_layers.empty();
  const int64_t dim = cfg_.dim;
  const int64_t ffn = cfg_.ffn_dim;
  const int64_t heads = cfg_.num_heads;
  const int64_t hd = cfg_.head_dim();
  const int64_t hdim = heads * hd;
  const int64_t ch = cfg_.latent_channels;

  const auto& ls = latent.shape();
  if (ls.size() != 4) throw std::runtime_error("MossImageDit::forward: latent must be 4-D");
  const int64_t H = ls[2], W = ls[3];
  const int64_t hw = H * W;
  const int64_t S = ctx.shape()[0];

  // video patch embed: [hw, ch] -> [hw, dim].
  std::vector<float> xv(hw * dim);
  {
    std::vector<float> vin(hw * ch);
    const float* lp = latent.f32();
    for (int64_t c = 0; c < ch; ++c)
      for (int64_t p = 0; p < hw; ++p) vin[p * ch + c] = lp[c * hw + p];
    proj(w.video_w, w.video_b, vin.data(), hw, xv.data());
  }

  // Text refine: [S, text_dim] -> [S, dim].
  std::vector<float> text(S * dim);
  proj(w.tp, w.tpb, ctx.f32(), S, text.data());

  std::vector<float> cos, sin;
  rope_tables(H, W, S, hd, cfg_.rope_base, cos, sin);

  for (const TBlock& tb : w.tblocks) {
    tblock_forward(tb, text, S, dim, ffn, heads, hd, cos.data(), sin.data(), hw);
  }

  // Time embedding + fused modulation.
  std::vector<float> emb(cfg_.freq_dim);
  {
    const int64_t half = cfg_.freq_dim / 2;
    for (int64_t j = 0; j < half; ++j) {
      const float freq = static_cast<float>(std::pow(10000.0, -static_cast<double>(j) /
                                                          static_cast<double>(half)));
      const float ph = sigma * freq;
      emb[j] = std::cos(ph);
      emb[half + j] = std::sin(ph);
    }
  }
  std::vector<float> t(dim);
  proj(w.t0w, w.t0b, emb.data(), 1, t.data());
  for (auto& v : t) v = v / (1.0f + std::exp(-v));  // SiLU = x*sigmoid(x)
  std::vector<float> t2(dim);
  proj(w.t2w, w.t2b, t.data(), 1, t2.data());
  t.swap(t2);

  std::vector<float> all8(8 * dim);
  proj(w.mod_all_w, w.mod_all_b, t.data(), 1, all8.data());
  auto mod_row = [&](int i) -> const float* { return all8.data() + i * dim; };

  // Joint sequence x = [xv | text].
  const int64_t s = hw + S;
  std::vector<float> x(s * dim);
  for (int64_t p = 0; p < hw; ++p)
    std::memcpy(x.data() + p * dim, xv.data() + p * dim, dim * sizeof(float));
  for (int64_t t_i = 0; t_i < S; ++t_i)
    std::memcpy(x.data() + (hw + t_i) * dim, text.data() + t_i * dim, dim * sizeof(float));

  std::vector<float> y(dim * s), q(dim * s), k(dim * s), v(dim * s), qn(dim * s),
      kn(dim * s), qr(dim * s), kr(dim * s), attn(dim * s), o(dim * s), ug(2 * ffn * s),
      act(ffn * s), ffn_out(dim * s);

  for (size_t li = 0; li < w.layers.size(); ++li) {
    // MOSS CFG bypass: skip the DiT block(s) listed for this branch.
    if (skipping &&
        std::find(skip_layers.begin(), skip_layers.end(), static_cast<int>(li)) !=
            skip_layers.end())
      continue;
    const Layer& L = w.layers[li];
    // rms_modulate (native kernel): y = rms(x, w) * (1 + scale_a) + shift_a.
    L.norm1.apply(x.data(), s, y.data());
    const float* scale_a = mod_row(1);
    const float* shift_a = mod_row(0);
    for (int64_t r = 0; r < s; ++r)
      for (int64_t d = 0; d < dim; ++d)
        y[r * dim + d] = y[r * dim + d] * (1.0f + scale_a[d]) + shift_a[d];

    proj(L.q, {}, y.data(), s, q.data());
    proj(L.k, {}, y.data(), s, k.data());
    proj(L.v, {}, y.data(), s, v.data());

    for (int64_t r = 0; r < s; ++r) {
      for (int64_t h = 0; h < heads; ++h) {
        L.q_norm.apply(q.data() + r * hdim + h * hd, 1, qn.data() + r * hdim + h * hd);
        L.k_norm.apply(k.data() + r * hdim + h * hd, 1, kn.data() + r * hdim + h * hd);
      }
    }
    rope_apply(qn.data(), kn.data(), cos.data(), sin.data(), s, heads, hd, qr.data(),
               kr.data());

    self_attention(qr.data(), kr.data(), v.data(), s, heads, hd,
                   1.0f / std::sqrt(static_cast<float>(hd)), false, attn.data());
    proj(L.o, {}, attn.data(), s, o.data());

    // res_rms_modulate: x = x + gate_a * o; y = rms(x, norm2) * scale_f + shift_f.
    const float* gate_a = mod_row(2);
    for (int64_t r = 0; r < s; ++r)
      for (int64_t d = 0; d < dim; ++d) x[r * dim + d] += gate_a[d] * o[r * dim + d];
    L.norm2.apply(x.data(), s, y.data());
    const float* scale_f = mod_row(4);
    const float* shift_f = mod_row(3);
    for (int64_t r = 0; r < s; ++r)
      for (int64_t d = 0; d < dim; ++d)
        y[r * dim + d] = y[r * dim + d] * (1.0f + scale_f[d]) + shift_f[d];

    // Native situ FFN: ug layout [up(ffn) | gate(ffn)]; act = a(gate) * b(up).
    proj(L.ffn_ug, {}, y.data(), s, ug.data());
    for (int64_t r = 0; r < s; ++r) {
      const float* up = ug.data() + r * 2 * ffn;
      const float* gate = up + ffn;
      for (int64_t d = 0; d < ffn; ++d)
        act[r * ffn + d] = situ_gate(gate[d]) * situ_up(up[d]);
    }
    proj(L.ffn_down, {}, act.data(), s, ffn_out.data());
    const float* gate_f = mod_row(5);
    for (int64_t r = 0; r < s; ++r)
      for (int64_t d = 0; d < dim; ++d) x[r * dim + d] += gate_f[d] * ffn_out[r * dim + d];
  }

  // Head output on the image segment.
  std::vector<float> yh(dim * hw);
  w.fn.apply(x.data(), hw, yh.data());
  const float* hscale = mod_row(7);
  const float* hshift = mod_row(6);
  for (int64_t p = 0; p < hw; ++p)
    for (int64_t d = 0; d < dim; ++d)
      yh[p * dim + d] = yh[p * dim + d] * (1.0f + hscale[d]) + hshift[d];

  std::vector<float> vel(hw * ch);
  proj(w.fl, {}, yh.data(), hw, vel.data());

  // 速度场 vel 为 [hw, ch]，写回 NCHW latent [1, ch, H, W] 必须做转置。
  Tensor out({1, ch, H, W}, DType::F32);
  float* op = out.f32();
  for (int64_t p = 0; p < hw; ++p)
    for (int64_t c = 0; c < ch; ++c) op[c * hw + p] = vel[p * ch + c];
  return out;
}

MossImageDit::~MossImageDit() = default;

}  // namespace coffin
