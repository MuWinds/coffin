// MOSS-Image FLUX.2 VAE decoder (fp32 CPU port of models/mossimage/vae.py).
#include "coffin/mossimage_vae.hpp"

#include "mossimage_internal.hpp"

#include "coffin/weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace coffin {
namespace mossimage {
namespace {

struct Norm1D {
  std::vector<float> gamma;
  std::vector<float> beta;
  int64_t channels = 0;
};

Norm1D load_norm(const WeightStore& ws, const std::string& prefix) {
  Norm1D n;
  n.gamma = ws.dense(prefix + ".weight").to_f32_vec();
  if (ws.has(prefix + ".bias")) n.beta = ws.dense(prefix + ".bias").to_f32_vec();
  n.channels = static_cast<int64_t>(n.gamma.size());
  if (n.beta.empty()) n.beta.assign(n.channels, 0.0f);
  return n;
}

struct Resnet {
  Norm1D n1, n2;
  Conv2d c1, c2;
  Conv2d shortc;
  bool has_short = false;
};

struct AttnBlock {
  Norm1D norm;
  Conv2d q, k, v, o;
};

struct UpBlock {
  std::vector<Resnet> resnets;
  Conv2d up;
  bool has_up = false;
};

struct VaeWeights {
  Conv2d pq, in, out;
  Resnet mid0, mid1;
  AttnBlock attn;
  std::vector<UpBlock> up;
  Norm1D no;
  std::vector<float> bn_mean, bn_var;
};

Resnet load_resnet(const WeightStore& ws, const std::string& prefix) {
  Resnet r;
  r.n1 = load_norm(ws, prefix + ".norm1");
  r.n2 = load_norm(ws, prefix + ".norm2");
  r.c1 = load_conv(ws, prefix + ".conv1");
  r.c2 = load_conv(ws, prefix + ".conv2");
  const std::string short_key = prefix + ".conv_shortcut.weight";
  if (ws.has(short_key)) {
    r.shortc = load_conv(ws, prefix + ".conv_shortcut");
    r.has_short = true;
  }
  return r;
}

// Nearest-neighbour 2x upsample over [C,H,W] flat fp32.
std::vector<float> upsample2x(const std::vector<float>& x, int64_t C, int64_t H, int64_t W) {
  std::vector<float> out(static_cast<size_t>(C) * H * 2 * W * 2);
  for (int64_t c = 0; c < C; ++c) {
    for (int64_t h = 0; h < H; ++h) {
      for (int64_t w = 0; w < W; ++w) {
        const float v = x[(c * H + h) * W + w];
        out[(c * H * 2 + h * 2) * W * 2 + w * 2] = v;
        out[(c * H * 2 + h * 2) * W * 2 + w * 2 + 1] = v;
        out[(c * H * 2 + h * 2 + 1) * W * 2 + w * 2] = v;
        out[(c * H * 2 + h * 2 + 1) * W * 2 + w * 2 + 1] = v;
      }
    }
  }
  return out;
}

void resnet_forward(const Resnet& r, const float* x, int64_t Cin, int64_t H, int64_t W,
                    int groups, float* out) {
  const int64_t C1 = r.c1.cout;
  const int64_t C2 = r.c2.cout;
  std::vector<float> g1(static_cast<size_t>(Cin) * H * W);
  groupnorm(x, r.n1.gamma.data(), r.n1.beta.data(), Cin, H, W, groups, 1e-6f, true,
            g1.data());
  std::vector<float> h1(static_cast<size_t>(C1) * H * W);
  conv2d(r.c1, g1.data(), Cin, H, W, h1.data());

  std::vector<float> g2(static_cast<size_t>(C1) * H * W);
  groupnorm(h1.data(), r.n2.gamma.data(), r.n2.beta.data(), C1, H, W, groups, 1e-6f, true,
            g2.data());
  std::vector<float> h2(static_cast<size_t>(C2) * H * W);
  conv2d(r.c2, g2.data(), C1, H, W, h2.data());

  if (r.has_short) {
    std::vector<float> base(static_cast<size_t>(C2) * H * W);
    conv2d(r.shortc, x, Cin, H, W, base.data());
    for (size_t i = 0; i < base.size(); ++i) out[i] = base[i] + h2[i];
  } else {
    for (size_t i = 0; i < h2.size(); ++i) out[i] = x[i] + h2[i];
  }
}

void attn_forward(const AttnBlock& a, const float* x, int64_t C, int64_t H, int64_t W,
                   int groups, float* out) {
  const int64_t n = H * W;
  std::vector<float> xn(static_cast<size_t>(C) * n);
  groupnorm(x, a.norm.gamma.data(), a.norm.beta.data(), C, H, W, groups, 1e-6f, false,
            xn.data());

  // Transpose xn [C, N] -> [N, C].
  std::vector<float> xnt(static_cast<size_t>(n) * C);
  for (int64_t c = 0; c < C; ++c)
    for (int64_t i = 0; i < n; ++i) xnt[i * C + c] = xn[c * n + i];

  auto proj = [&](const Conv2d& c, std::vector<float>& o) {
    o.assign(static_cast<size_t>(n) * C, 0.0f);
    Tensor w2({c.cout, c.cin}, DType::F32);
    std::memcpy(w2.f32(), c.w.f32(),
                static_cast<size_t>(c.cout) * c.cin * sizeof(float));
    const LinearWeight lw = LinearWeight::from_dense(w2);
    gemm_bias(lw, c.b.defined() ? c.b.f32() : nullptr, xnt.data(), n, o.data());
  };

  std::vector<float> q, k, v;
  const float scale = 1.0f / std::sqrt(static_cast<float>(a.q.cout));
  {
    std::vector<float> qw = a.q.w.to_f32_vec();
    for (auto& val : qw) val *= scale;
    Conv2d qq = a.q;
    qq.w = Tensor::from_f32(qw, {a.q.cout, a.q.cin});
    if (a.q.b.defined()) {
      std::vector<float> qb = a.q.b.to_f32_vec();
      for (auto& val : qb) val *= scale;
      qq.b = Tensor::from_f32(qb, {a.q.cout});
    }
    proj(qq, q);
  }
  proj(a.k, k);
  proj(a.v, v);

  // probs [C, C] = qt @ kt^T; softmax along C (rows).
  std::vector<float> probs(static_cast<size_t>(C) * C, 0.0f);
  for (int64_t co = 0; co < C; ++co) {
    for (int64_t ci = 0; ci < C; ++ci) {
      float d = 0.0f;
      for (int64_t i = 0; i < n; ++i) d += q[i * C + co] * k[i * C + ci];
      probs[co * C + ci] = d;
    }
  }
  for (int64_t co = 0; co < C; ++co) {
    float mx = -std::numeric_limits<float>::infinity();
    for (int64_t ci = 0; ci < C; ++ci) mx = std::max(mx, probs[co * C + ci]);
    float denom = 0.0f;
    for (int64_t ci = 0; ci < C; ++ci) {
      probs[co * C + ci] = std::exp(probs[co * C + ci] - mx);
      denom += probs[co * C + ci];
    }
    for (int64_t ci = 0; ci < C; ++ci) probs[co * C + ci] /= denom;
  }

  std::vector<float> vo(static_cast<size_t>(n) * C, 0.0f);
  for (int64_t i = 0; i < n; ++i) {
    for (int64_t co = 0; co < C; ++co) {
      float acc = 0.0f;
      for (int64_t ci = 0; ci < C; ++ci) acc += v[i * C + ci] * probs[ci * C + co];
      vo[i * C + co] = acc;
    }
  }
  std::vector<float> og(static_cast<size_t>(n) * C, 0.0f);
  Tensor ow2({a.o.cout, a.o.cin}, DType::F32);
  std::memcpy(ow2.f32(), a.o.w.f32(),
              static_cast<size_t>(a.o.cout) * a.o.cin * sizeof(float));
  const LinearWeight o_lin = LinearWeight::from_dense(ow2);
  gemm_bias(o_lin, a.o.b.defined() ? a.o.b.f32() : nullptr, vo.data(), n, og.data());

  for (int64_t c = 0; c < C; ++c)
    for (int64_t i = 0; i < n; ++i) out[c * n + i] = x[c * n + i] + og[i * C + c];
}

}  // namespace
}  // namespace mossimage

using namespace mossimage;

struct MossImageVae::Impl {
  VaeWeights w;
  int groups = 32;
};

MossImageVae::MossImageVae(const std::string& model_dir) : model_dir_(model_dir) {
  impl_ = std::make_unique<Impl>();
  WeightStore ws = load_weights(model_dir, false);

  Json cfg = read_json_file(join_path(model_dir, "config.json"));
  groups_ = cfg.get_int("norm_num_groups", 32);
  impl_->groups = groups_;

  VaeWeights& w = impl_->w;
  w.pq = load_conv(ws, "post_quant_conv");
  w.in = load_conv(ws, "decoder.conv_in");
  w.mid0 = load_resnet(ws, "decoder.mid_block.resnets.0");
  w.mid1 = load_resnet(ws, "decoder.mid_block.resnets.1");

  w.attn.norm = load_norm(ws, "decoder.mid_block.attentions.0.group_norm");
  w.attn.q = load_conv(ws, "decoder.mid_block.attentions.0.to_q");
  w.attn.k = load_conv(ws, "decoder.mid_block.attentions.0.to_k");
  w.attn.v = load_conv(ws, "decoder.mid_block.attentions.0.to_v");
  w.attn.o = load_conv(ws, "decoder.mid_block.attentions.0.to_out.0");

  for (int b = 0; b < 4; ++b) {
    UpBlock ub;
    for (int r = 0; r < 3; ++r) {
      ub.resnets.push_back(
          load_resnet(ws, "decoder.up_blocks." + std::to_string(b) + ".resnets." +
                              std::to_string(r)));
    }
    const std::string up_key =
        "decoder.up_blocks." + std::to_string(b) + ".upsamplers.0.conv.weight";
    if (ws.has(up_key)) {
      ub.up = load_conv(ws, "decoder.up_blocks." + std::to_string(b) +
                                ".upsamplers.0.conv");
      ub.has_up = true;
    }
    w.up.push_back(std::move(ub));
  }

  w.no = load_norm(ws, "decoder.conv_norm_out");
  w.out = load_conv(ws, "decoder.conv_out");

  if (ws.has("bn.running_mean")) w.bn_mean = ws.dense("bn.running_mean").to_f32_vec();
  if (ws.has("bn.running_var")) w.bn_var = ws.dense("bn.running_var").to_f32_vec();
}

Tensor MossImageVae::denorm(const Tensor& z) const {
  const auto& s = z.shape();
  if (s.size() != 4) throw std::runtime_error("Vae::denorm: expected 4-D [1,C,H,W]");
  const int64_t C = s[1], H = s[2], W = s[3];
  Tensor out({s[0], C, H, W}, DType::F32);
  const float* zp = z.f32();
  float* op = out.f32();
  const auto& mean = impl_->w.bn_mean;
  const auto& var = impl_->w.bn_var;
  for (int64_t c = 0; c < C; ++c) {
    const float m = mean.empty() ? 0.0f : mean[c];
    const float scale = std::sqrt((var.empty() ? 1.0f : var[c]) + 1e-4f);
    for (int64_t i = 0; i < H * W; ++i) {
      op[c * H * W + i] = zp[c * H * W + i] * scale + m;
    }
  }
  return out;
}

Tensor MossImageVae::unpatch(const Tensor& z) {
  const auto& s = z.shape();
  if (s.size() != 4) throw std::runtime_error("Vae::unpatch: expected 4-D [1,4C,H,W]");
  const int64_t B = s[0], C4 = s[1], H = s[2], W = s[3];
  const int64_t C = C4 / 4;
  Tensor out({B, C, H * 2, W * 2}, DType::F32);
  const float* zp = z.f32();
  float* op = out.f32();
  for (int64_t b = 0; b < B; ++b) {
    for (int64_t c = 0; c < C; ++c) {
      for (int64_t h = 0; h < H; ++h) {
        for (int64_t w = 0; w < W; ++w) {
          for (int ph = 0; ph < 2; ++ph) {
            for (int pw = 0; pw < 2; ++pw) {
              const int64_t zi =
                  (((b * C4 + c * 4 + ph * 2 + pw) * H + h) * W + w);
              const int64_t oi =
                  (((b * C + c) * H * 2 + h * 2 + ph) * W * 2 + w * 2 + pw);
              op[oi] = zp[zi];
            }
          }
        }
      }
    }
  }
  return out;
}

Tensor MossImageVae::decode(const Tensor& z) const {
  const auto& s = z.shape();
  if (s.size() != 4) throw std::runtime_error("Vae::decode: expected 4-D [1,C,H,W]");
  const int64_t Cin = s[1], H = s[2], W = s[3];
  const VaeWeights& w = impl_->w;

  std::vector<float> x(static_cast<size_t>(Cin) * H * W);
  std::copy(z.f32(), z.f32() + x.size(), x.begin());

  // post-quant 1x1 keeps the channel count in the tiny fixture.
  {
    std::vector<float> o(static_cast<size_t>(w.pq.cout) * H * W);
    conv2d(w.pq, x.data(), Cin, H, W, o.data());
    x.swap(o);
  }
  int64_t curC = w.pq.cout;
  {
    std::vector<float> o(static_cast<size_t>(w.in.cout) * H * W);
    conv2d(w.in, x.data(), curC, H, W, o.data());
    x.swap(o);
    curC = w.in.cout;
  }

  const int groups = impl_->groups;
  std::vector<float> tmp(x.size());
  resnet_forward(w.mid0, x.data(), curC, H, W, groups, tmp.data());
  x.swap(tmp);
  attn_forward(w.attn, x.data(), curC, H, W, groups, tmp.data());
  x.swap(tmp);
  resnet_forward(w.mid1, x.data(), curC, H, W, groups, tmp.data());
  x.swap(tmp);

  int64_t h = H, wid = W;
  for (const UpBlock& ub : w.up) {
    for (const Resnet& r : ub.resnets) {
      tmp.resize(x.size());
      resnet_forward(r, x.data(), curC, h, wid, groups, tmp.data());
      x.swap(tmp);
      curC = r.c2.cout;
    }
    if (ub.has_up) {
      x = upsample2x(x, curC, h, wid);
      h *= 2;
      wid *= 2;
      std::vector<float> o(x.size());
      conv2d(ub.up, x.data(), curC, h, wid, o.data());
      x.swap(o);
    }
  }

  std::vector<float> gn(x.size());
  groupnorm(x.data(), w.no.gamma.data(), w.no.beta.data(), curC, h, wid, groups, 1e-6f,
            true, gn.data());

  const int64_t Cout = w.out.cout;
  Tensor out({1, Cout, h, wid}, DType::F32);
  conv2d(w.out, gn.data(), curC, h, wid, out.f32());
  return out;
}

MossImageVae::~MossImageVae() = default;

}  // namespace coffin
