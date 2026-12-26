// VAE encoder/decoder port (see include/coffin/models/qwenimage/vae.hpp).

#include "coffin/models/qwenimage/vae.hpp"

#include "qwenimage_internal.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace coffin {
namespace qwenimage {

namespace {

constexpr float kEps = 1e-12f;

struct ConvWB {
  FTensor w, b;
  bool empty = true;
};
struct ResNet {
  std::vector<float> n1, n2;
  ConvWB c1, c2, skip;
};
struct Attn {
  std::vector<float> norm;
  ConvWB q, k, v, o;
};
struct BlockPlan {
  int ci = 0, co = 0, ft = 1, fs = 1, flag = 0;
};

FTensor make_t(std::vector<int64_t> shape, float fill = 0.0f) {
  FTensor t;
  t.shape = std::move(shape);
  t.data.assign(t.numel(), fill);
  return t;
}

int64_t cidx(const FTensor& t, const std::vector<int64_t>& c) {
  int64_t i = 0;
  for (size_t a = 0; a < c.size(); ++a) i = i * t.shape[a] + c[a];
  return i;
}

ConvWB load_conv(const WeightStore& ws, const std::string& prefix) {
  ConvWB c;
  std::string wname = prefix + ".weight";
  FTensor wt = to_ftensor(qwen_dense(ws, wname));
  // Squeeze the T=1 axis of a 5-D causal conv3d kernel.
  if (wt.shape.size() == 5) {
    wt.shape = {wt.size(0), wt.size(1), wt.size(3), wt.size(4)};
  }
  c.w = wt;
  std::string bname = prefix + ".bias";
  if (ws.has(bname)) c.b = to_ftensor(qwen_dense(ws, bname));
  c.empty = false;
  return c;
}

std::vector<float> squeeze_gamma(const WeightStore& ws, const std::string& name) {
  return to_ftensor(qwen_dense(ws, name)).data;
}

ResNet load_resnet(const WeightStore& ws, const std::string& p) {
  ResNet r;
  r.n1 = squeeze_gamma(ws, p + ".norm1.gamma");
  r.n2 = squeeze_gamma(ws, p + ".norm2.gamma");
  r.c1 = load_conv(ws, p + ".conv1");
  r.c2 = load_conv(ws, p + ".conv2");
  if (ws.has(p + ".conv_shortcut.weight")) r.skip = load_conv(ws, p + ".conv_shortcut");
  return r;
}

Attn load_attn(const WeightStore& ws, const std::string& p) {
  Attn a;
  a.norm = squeeze_gamma(ws, p + ".norm.gamma");
  FTensor qkv_w = to_ftensor(qwen_dense(ws, p + ".to_qkv.weight"));
  FTensor qkv_b = to_ftensor(qwen_dense(ws, p + ".to_qkv.bias"));
  int64_t c = qkv_w.size(1);
  auto split = [&](int part) -> ConvWB {
    ConvWB conv;
    conv.w.shape = {c, c};
    conv.b.shape = {c};
    conv.w.data.resize(c * c);
    conv.b.data.resize(c);
    for (int64_t o = 0; o < c; ++o) {
      for (int64_t k = 0; k < c; ++k) {
        conv.w.data[o * c + k] = qkv_w.data[(part * c + o) * c + k];
      }
      conv.b.data[o] = qkv_b.data[part * c + o];
    }
    conv.empty = false;
    return conv;
  };
  a.q = split(0);
  a.k = split(1);
  a.v = split(2);
  // Fold 1/sqrt(C) into q (scale carried by the reference weights).
  float s = 1.0f / std::sqrt(static_cast<float>(c));
  for (auto& v : a.q.w.data) v *= s;
  for (auto& v : a.q.b.data) v *= s;
  a.o = load_conv(ws, p + ".proj");
  return a;
}

// RMSNorm over channels (Wan L2 norm), layout [C,H,W].
void vae_norm(const FTensor& x, const std::vector<float>& gamma, float eps, FTensor& out) {
  int64_t c = x.size(0), h = x.size(1), w = x.size(2);
  out = make_t(x.shape);
#if defined(_OPENMP)
  // 空间位置互相独立，外层按 (i,j) 摊平并行；逐位置内部累加顺序不变。
  #pragma omp parallel for schedule(static)
#endif
  for (int64_t p = 0; p < h * w; ++p) {
    int64_t i = p / w, j = p % w;
    float sq = 0.0f;
    for (int64_t ch = 0; ch < c; ++ch) {
      float v = x.data[cidx(x, {ch, i, j})];
      sq += v * v;
    }
    float inv = 1.0f / std::sqrt(sq / static_cast<float>(c) + eps);
    for (int64_t ch = 0; ch < c; ++ch) {
      out.data[cidx(out, {ch, i, j})] =
          x.data[cidx(x, {ch, i, j})] * inv * gamma[ch];
    }
  }
}

FTensor conv_op(const FTensor& x, const ConvWB& c, int ks) {
  if (ks == 1) {
    FTensor out = make_t({c.w.size(0), x.size(1), x.size(2)});
    conv1x1(x, c.w, c.b, out);
    return out;
  }
  FTensor out = make_t({c.w.size(0), x.size(1), x.size(2)});
  conv3x3(x, c.w, c.b, out);
  return out;
}

FTensor resnet(const FTensor& x, const ResNet& r) {
  FTensor h = r.skip.empty ? x : conv_op(x, r.skip, 1);
  FTensor n1 = make_t(x.shape);
  vae_norm(x, r.n1, kEps, n1);
  silu_inplace(n1.f32(), n1.data.size());
  FTensor c1 = conv_op(n1, r.c1, 3);
  FTensor n2 = make_t(c1.shape);
  vae_norm(c1, r.n2, kEps, n2);
  silu_inplace(n2.f32(), n2.data.size());
  FTensor c2 = conv_op(n2, r.c2, 3);
  for (size_t i = 0; i < h.data.size(); ++i) h.data[i] += c2.data[i];
  return h;
}

FTensor spatial_attn(const FTensor& x, const Attn& a) {
  int64_t c = x.size(0), h = x.size(1), w = x.size(2);
  int64_t n = h * w;
  FTensor nrm = make_t(x.shape);
  vae_norm(x, a.norm, kEps, nrm);

  // xn [N, C]
  std::vector<float> xn(n * c);
#if defined(_OPENMP)
  #pragma omp parallel for schedule(static)
#endif
  for (int64_t p = 0; p < n; ++p) {
    int64_t i = p / w, j = p % w;
    for (int64_t ch = 0; ch < c; ++ch)
      xn[p * c + ch] = nrm.data[cidx(nrm, {ch, i, j})];
  }

  auto lin = [&](const ConvWB& conv) {
    std::vector<float> out(n * c);
    gemm_nt(xn.data(), conv.w.f32(), out.data(), n, c, c);
    for (int64_t p = 0; p < n; ++p)
      for (int64_t o = 0; o < c; ++o) out[p * c + o] += conv.b.data[o];
    return out;
  };
  std::vector<float> q = lin(a.q), k = lin(a.k), v = lin(a.v);

  std::vector<float> scores(n * n);
  // k is [N,C]; k^T = [C,N], so scores = q @ k^T. Rebuild k^T explicitly.
  {
    std::vector<float> kt(c * n);
    for (int64_t p = 0; p < n; ++p)
      for (int64_t ch = 0; ch < c; ++ch) kt[ch * n + p] = k[p * c + ch];
    gemm_nn(q.data(), kt.data(), scores.data(), n, n, c);
  }
  softmax_rows(scores.data(), n, n);
  std::vector<float> o(n * c);
  gemm_nn(scores.data(), v.data(), o.data(), n, c, c);

  FTensor oc = make_t({c, h, w});
#if defined(_OPENMP)
  #pragma omp parallel for schedule(static)
#endif
  for (int64_t p = 0; p < n; ++p) {
    int64_t i = p / w, j = p % w;
    for (int64_t ch = 0; ch < c; ++ch)
      oc.data[cidx(oc, {ch, i, j})] = o[p * c + ch];
  }
  FTensor res = conv_op(oc, a.o, 1);
  FTensor out = make_t(x.shape);
  for (size_t i = 0; i < out.data.size(); ++i) out.data[i] = x.data[i] + res.data[i];
  return out;
}

FTensor avgdown(const FTensor& x, int cout, int ft, int fs, int group) {
  int64_t h = x.size(1), w = x.size(2);
  int64_t gcin = group / (ft * fs * fs);
  int64_t oh = h / fs, ow = w / fs;
  FTensor out = make_t({cout, oh, ow});
#if defined(_OPENMP)
  #pragma omp parallel for schedule(static)
#endif
  for (int64_t co = 0; co < cout; ++co) {
    for (int64_t i = 0; i < oh; ++i) {
      for (int64_t j = 0; j < ow; ++j) {
        float acc = 0.0f;
        for (int64_t ch = co * gcin; ch < (co + 1) * gcin; ++ch) {
          float pool = 0.0f;
          for (int di = 0; di < fs; ++di)
            for (int dj = 0; dj < fs; ++dj)
              pool += x.data[cidx(x, {ch, i * fs + di, j * fs + dj})];
          pool /= static_cast<float>(fs * fs);
          acc += pool / static_cast<float>(gcin);
        }
        out.data[cidx(out, {co, i, j})] = acc / static_cast<float>(ft);
      }
    }
  }
  return out;
}

FTensor dupup(const FTensor& x, int cout, int ft, int fs) {
  int64_t cin = x.size(0), h = x.size(1), w = x.size(2);
  int64_t repeats = static_cast<int64_t>(cout) * ft * fs * fs / cin;
  int64_t oh = h * fs, ow = w * fs;
  FTensor out = make_t({cout, oh, ow});
#if defined(_OPENMP)
  #pragma omp parallel for schedule(static)
#endif
  for (int64_t o = 0; o < cout; ++o) {
    int64_t ch = o / repeats;
    for (int64_t i = 0; i < h; ++i)
      for (int64_t j = 0; j < w; ++j)
        for (int di = 0; di < fs; ++di)
          for (int dj = 0; dj < fs; ++dj)
            out.data[cidx(out, {o, i * fs + di, j * fs + dj})] =
                x.data[cidx(x, {ch, i, j})];
  }
  return out;
}

FTensor upsample2x(const FTensor& x) {
  int64_t c = x.size(0), h = x.size(1), w = x.size(2);
  FTensor out = make_t({c, h * 2, w * 2});
#if defined(_OPENMP)
  #pragma omp parallel for schedule(static)
#endif
  for (int64_t ch = 0; ch < c; ++ch)
    for (int64_t i = 0; i < h; ++i)
      for (int64_t j = 0; j < w; ++j)
        for (int di = 0; di < 2; ++di)
          for (int dj = 0; dj < 2; ++dj)
            out.data[cidx(out, {ch, i * 2 + di, j * 2 + dj})] =
                x.data[cidx(x, {ch, i, j})];
  return out;
}

FTensor stride2_conv(const FTensor& x, const ConvWB& s) {
  int64_t cin = x.size(0), h = x.size(1), w = x.size(2);
  int64_t cout = s.w.size(0);
  int64_t oh = (h + 1 - 3) / 2 + 1, ow = (w + 1 - 3) / 2 + 1;
  FTensor out = make_t({cout, oh, ow});
#if defined(_OPENMP)
  #pragma omp parallel for schedule(static)
#endif
  for (int64_t o = 0; o < cout; ++o) {
    for (int64_t i = 0; i < oh; ++i) {
      for (int64_t j = 0; j < ow; ++j) {
        float acc = s.b.empty() ? 0.0f : s.b.data[o];
        for (int64_t c = 0; c < cin; ++c) {
          for (int di = -1; di <= 1; ++di) {
            int64_t pi = 2 * i + di;
            if (pi < 0 || pi >= h) continue;
            for (int dj = -1; dj <= 1; ++dj) {
              int64_t pj = 2 * j + dj;
              if (pj < 0 || pj >= w) continue;
              acc += x.data[cidx(x, {c, pi, pj})] *
                     s.w.data[cidx(s.w, {o, c, di + 1, dj + 1})];
            }
          }
        }
        out.data[cidx(out, {o, i, j})] = acc;
      }
    }
  }
  return out;
}

}  // namespace

struct Vae::Impl {
  WeightStore ws;
  int z = 64;
  std::vector<float> mean, std;

  ConvWB pq, din, dout;
  ResNet dmid0, dmid1;
  Attn dattn;
  std::vector<float> dno;
  std::vector<std::vector<ResNet>> dup_blocks;
  std::vector<ConvWB> dup_sampler;
  std::vector<BlockPlan> dec_plan;

  ConvWB ein;
  std::vector<std::vector<ResNet>> ddn_blocks;
  std::vector<ConvWB> ddn_sampler;
  std::vector<BlockPlan> enc_plan;
  ResNet emid0, emid1;
  Attn eattn;
  std::vector<float> eno;
  ConvWB eout, quant;

  std::vector<ResNet> load_resnets(const std::string& prefix, int n) {
    std::vector<ResNet> out;
    for (int r = 0; r < n; ++r)
      out.push_back(load_resnet(ws, prefix + "." + std::to_string(r)));
    return out;
  }
};

Vae::Vae(const std::string& vae_dir, bool /*verbose*/) {
  Json cfg = read_json_file(vae_dir + "/config.json");
  impl_ = std::make_unique<Impl>();
  Impl& p = *impl_;
  p.ws = load_qwen_weights(vae_dir);

  p.z = cfg.get_int("z_dim", 64);
  z_ = p.z;
  if (cfg.contains("latents_mean")) {
    for (const Json& v : cfg["latents_mean"].items()) mean_.push_back(static_cast<float>(v.as_number()));
  }
  if (cfg.contains("latents_std")) {
    for (const Json& v : cfg["latents_std"].items()) std_.push_back(static_cast<float>(v.as_number()));
  }
  p.mean = mean_;
  p.std = std_;

  int base = cfg.get_int("base_dim", 96);
  int dbase = cfg.get_int("decoder_base_dim", base);
  std::vector<int> mult;
  for (const Json& v : cfg["dim_mult"].items()) mult.push_back(v.as_int());
  int nrb = cfg.get_int("num_res_blocks", 2);
  std::vector<int> td;
  if (cfg.contains("temperal_downsample"))
    for (const Json& v : cfg["temperal_downsample"].items()) td.push_back(v.as_int() != 0 ? 1 : 0);

  std::vector<int> dims_e, dims_d;
  dims_e.push_back(base);
  for (int u : mult) dims_e.push_back(base * u);
  dims_d.push_back(dbase * mult.back());
  for (auto it = mult.rbegin(); it != mult.rend(); ++it) dims_d.push_back(dbase * (*it));

  int last = static_cast<int>(mult.size()) - 1;
  for (int i = 0; i < static_cast<int>(dims_e.size()) - 1; ++i) {
    bool flag = i != last;
    int ft = (flag && i < static_cast<int>(td.size()) && td[i]) ? 2 : 1;
    p.enc_plan.push_back({dims_e[i], dims_e[i + 1], ft, flag ? 2 : 1, flag ? 1 : 0});
  }
  std::vector<int> tu(td.rbegin(), td.rend());
  for (int i = 0; i < static_cast<int>(dims_d.size()) - 1; ++i) {
    bool flag = i != last;
    int ft = (flag && i < static_cast<int>(tu.size()) && tu[i]) ? 2 : 1;
    p.dec_plan.push_back({dims_d[i], dims_d[i + 1], ft, flag ? 2 : 1, flag ? 1 : 0});
  }

  // Decoder weights
  p.pq = load_conv(p.ws, "post_quant_conv");
  p.din = load_conv(p.ws, "decoder.conv_in");
  p.dmid0 = load_resnet(p.ws, "decoder.mid_block.resnets.0");
  p.dmid1 = load_resnet(p.ws, "decoder.mid_block.resnets.1");
  p.dattn = load_attn(p.ws, "decoder.mid_block.attentions.0");
  p.dno = squeeze_gamma(p.ws, "decoder.norm_out.gamma");
  p.dout = load_conv(p.ws, "decoder.conv_out");
  for (size_t b = 0; b < p.dec_plan.size(); ++b) {
    p.dup_blocks.push_back(p.load_resnets(
        "decoder.up_blocks." + std::to_string(b) + ".resnets", nrb + 1));
    if (p.dec_plan[b].flag) {
      p.dup_sampler.push_back(load_conv(
          p.ws, "decoder.up_blocks." + std::to_string(b) + ".upsampler.resample.1"));
    } else {
      p.dup_sampler.push_back(ConvWB{});
    }
  }

  // Encoder weights
  p.ein = load_conv(p.ws, "encoder.conv_in");
  for (size_t b = 0; b < p.enc_plan.size(); ++b) {
    p.ddn_blocks.push_back(p.load_resnets(
        "encoder.down_blocks." + std::to_string(b) + ".resnets", nrb));
    if (p.enc_plan[b].flag) {
      p.ddn_sampler.push_back(load_conv(
          p.ws, "encoder.down_blocks." + std::to_string(b) + ".downsampler.resample.1"));
    } else {
      p.ddn_sampler.push_back(ConvWB{});
    }
  }
  p.emid0 = load_resnet(p.ws, "encoder.mid_block.resnets.0");
  p.emid1 = load_resnet(p.ws, "encoder.mid_block.resnets.1");
  p.eattn = load_attn(p.ws, "encoder.mid_block.attentions.0");
  p.eno = squeeze_gamma(p.ws, "encoder.norm_out.gamma");
  p.eout = load_conv(p.ws, "encoder.conv_out");
  p.quant = load_conv(p.ws, "quant_conv");
}

Vae::~Vae() = default;

TensorF Vae::encode(const TensorF& pixels) {
  Impl& p = *impl_;
  FTensor x;
  x.shape = pixels.shape;
  x.data = pixels.data;

  x = conv_op(x, p.ein, 3);
  for (size_t b = 0; b < p.enc_plan.size(); ++b) {
    const BlockPlan& pl = p.enc_plan[b];
    FTensor short_ = avgdown(x, pl.co, pl.ft, pl.fs, pl.ci * pl.ft * pl.fs * pl.fs / pl.co);
    for (const ResNet& r : p.ddn_blocks[b]) x = resnet(x, r);
    if (pl.flag) x = stride2_conv(x, p.ddn_sampler[b]);
    for (size_t i = 0; i < short_.data.size(); ++i) x.data[i] += short_.data[i];
  }
  x = resnet(x, p.emid0);
  x = spatial_attn(x, p.eattn);
  x = resnet(x, p.emid1);

  FTensor n = make_t(x.shape);
  vae_norm(x, p.eno, kEps, n);
  silu_inplace(n.f32(), n.data.size());
  x = conv_op(n, p.eout, 3);
  x = conv_op(x, p.quant, 1);

  int64_t h = x.size(1), w = x.size(2);
  TensorF lat;
  lat.shape = {p.z, h, w};
  lat.data.reserve(p.z * h * w);
  for (int64_t ch = 0; ch < p.z; ++ch) {
    for (int64_t i = 0; i < h; ++i) {
      for (int64_t j = 0; j < w; ++j) {
        float v = x.data[cidx(x, {ch, i, j})];
        v = (v - p.mean[ch]) / p.std[ch];
        lat.data.push_back(v);
      }
    }
  }
  return lat;
}

TensorF Vae::decode(const TensorF& z, bool denorm) {
  Impl& p = *impl_;
  FTensor raw;
  raw.shape = z.shape;
  raw.data = z.data;
  if (denorm) {
    int64_t hw = raw.size(1) * raw.size(2);
    for (size_t ch = 0; ch < static_cast<size_t>(p.z); ++ch) {
      for (int64_t i = 0; i < hw; ++i) {
        float& v = raw.data[ch * hw + i];
        v = v * p.std[ch] + p.mean[ch];
      }
    }
  }
  FTensor x = conv_op(raw, p.pq, 1);
  x = conv_op(x, p.din, 3);

  x = resnet(x, p.dmid0);
  x = spatial_attn(x, p.dattn);
  x = resnet(x, p.dmid1);

  for (size_t b = 0; b < p.dec_plan.size(); ++b) {
    const BlockPlan& pl = p.dec_plan[b];
    FTensor short_;
    if (pl.flag) short_ = dupup(x, pl.co, pl.ft, pl.fs);
    for (const ResNet& r : p.dup_blocks[b]) x = resnet(x, r);
    if (pl.flag) {
      FTensor up = upsample2x(x);
      x = conv_op(up, p.dup_sampler[b], 3);
    }
    if (pl.flag) {
      for (size_t i = 0; i < short_.data.size(); ++i) x.data[i] += short_.data[i];
    }
  }

  FTensor n = make_t(x.shape);
  vae_norm(x, p.dno, kEps, n);
  silu_inplace(n.f32(), n.data.size());
  x = conv_op(n, p.dout, 3);

  for (auto& v : x.data) v = std::max(-1.0f, std::min(1.0f, v));
  TensorF out;
  out.shape = {4, x.size(1), x.size(2)};
  out.data = x.data;
  return out;
}

}  // namespace qwenimage
}  // namespace coffin
