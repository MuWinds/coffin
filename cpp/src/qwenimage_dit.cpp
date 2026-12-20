// DiT port (see include/coffin/qwenimage/dit.hpp).

#include "coffin/qwenimage/dit.hpp"

#include "qwenimage_internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace coffin {
namespace qwenimage {

namespace {

constexpr int kSlot = 4;
constexpr float kRmsEps = 1e-6f;

struct Block {
  FTensor q, k, v, out, nq, nk, proj, gate, down;
};

FTensor alloc_t(std::vector<int64_t> s) {
  FTensor t(std::move(s));
  t.data.resize(t.numel());
  return t;
}

std::vector<std::tuple<int, int, bool>> runs(const std::vector<int32_t>& ids, int upto) {
  std::vector<std::tuple<int, int, bool>> out;
  int start = 0;
  for (int i = 1; i <= upto; ++i) {
    if (i == upto || ids[i] != ids[start]) {
      out.emplace_back(start, i, ids[start] < 0);
      start = i;
    }
  }
  return out;
}

}  // namespace

DitPlan::DitPlan(const std::vector<std::tuple<int, int, int>>& shapes,
                 const std::vector<char>& mask, int s_vlm, float theta)
    : s_vlm(s_vlm) {
  std::vector<int64_t> lens;
  for (auto& s : shapes) lens.push_back(std::get<1>(s) * std::get<2>(s));
  n = std::accumulate(lens.begin(), lens.end(), int64_t(0));
  n_tgt = static_cast<int>(lens.back());

  std::vector<int> block_of_slot;
  for (size_t b = 0; b < lens.size(); ++b) {
    int slots = static_cast<int>(lens[b] / kSlot);
    block_of_slot.insert(block_of_slot.end(), slots, static_cast<int>(b));
  }

  std::vector<int32_t> ids;
  int64_t packed = 0;
  int64_t rows = s_vlm + n_tgt / kSlot;
  for (int64_t r = 0; r < rows; ++r) {
    // Text rows may carry an image slot; rows appended past s_vlm are always
    // the packed target latent slots (mirrors models/qwenimage/dit.py:120).
    bool is_img = (r < s_vlm) ? (mask[static_cast<size_t>(r)] != 0) : true;
    if (is_img) {
      for (int k = 0; k < kSlot; ++k) {
        idx.push_back(s_vlm + packed);
        ids.push_back(block_of_slot[packed / kSlot]);
        ++packed;
      }
    } else {
      idx.push_back(r);
      ids.push_back(-1);
    }
  }
  seq = static_cast<int>(idx.size());
  prefix = seq - n_tgt;
  bound.assign(seq, 0);
  qcausal.assign(seq, 0);

  for (auto [start, end, is_text] : runs(ids, prefix)) {
    for (int i = start; i < end; ++i) {
      bound[i] = static_cast<int32_t>(end);
      qcausal[i] = is_text ? 1 : 0;
    }
  }
  for (int i = prefix; i < seq; ++i) bound[i] = static_cast<int32_t>(seq);

  // 3-axis RoPE table.
  const int halfs[3] = {8, 28, 28};
  std::vector<std::vector<double>> inv(3);
  for (int a = 0; a < 3; ++a) {
    inv[a].resize(halfs[a]);
    for (int f = 0; f < halfs[a]; ++f) {
      inv[a][f] = 1.0 / std::pow(theta, static_cast<double>(f) / halfs[a]);
    }
  }

  std::vector<char> is_img(seq, 0);
  for (int j = 0; j < seq; ++j) is_img[j] = idx[j] >= s_vlm;

  std::vector<double> frame, hh, ww;
  int64_t cursor = 0, position = 0;
  for (auto& s : shapes) {
    int height = std::get<1>(s), width = std::get<2>(s);
    int64_t start = cursor;
    while (start < seq && !is_img[start]) ++start;
    for (int64_t p = position; p < position + start - cursor; ++p) frame.push_back(p);
    position += static_cast<int>(start - cursor);
    cursor = start + height * width;
    frame.insert(frame.end(), height * width, static_cast<double>(position));
    position += std::max(height, width);
    for (int h = -(height - height / 2); h < height / 2; ++h)
      for (int w = 0; w < width; ++w) hh.push_back(h);
    for (int h = 0; h < height; ++h)
      for (int w = -(width - width / 2); w < width / 2; ++w) ww.push_back(w);
  }
  if (cursor < seq) {
    for (int64_t p = position; p < position + seq - cursor; ++p) frame.push_back(p);
  }

  std::vector<double> hi = frame, wi = frame;
  int64_t ii = 0;
  for (int j = 0; j < seq; ++j) {
    if (is_img[j]) {
      hi[j] = hh[ii];
      wi[j] = ww[ii];
      ++ii;
    }
  }

  cos.resize(seq * 64);
  sin.resize(seq * 64);
  for (int j = 0; j < seq; ++j) {
    double phases[3] = {frame[j], hi[j], wi[j]};
    int off = 0;
    for (int a = 0; a < 3; ++a) {
      for (int f = 0; f < halfs[a]; ++f) {
        double ph = phases[a] * inv[a][f];
        cos[j * 64 + off] = static_cast<float>(std::cos(ph));
        sin[j * 64 + off] = static_cast<float>(std::sin(ph));
        ++off;
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Dit implementation
// ---------------------------------------------------------------------------

struct Dit::Impl {
  WeightStore ws;
  int heads = 0, hd = 0, dim = 0, ch = 0, ctx = 0, layers = 0;
  float eps = kRmsEps;

  FTensor img_in, txt_gain, txt_in, txt_out, t1, t2, mod, head_w, proj_out;
  std::vector<Block> blocks;
};

namespace {

struct Mods {
  std::vector<float> scale[4];
  std::vector<float> gate[4];
  std::vector<float> head;
};

// interleaved rotary embedding (rope_int), q/k [J, nh, hd].
void rope_interleaved(std::vector<float>& q, std::vector<float>& k, int J, int nh,
                      int hd, const std::vector<float>& cos, const std::vector<float>& sin) {
  int half = hd / 2;
  for (int j = 0; j < J; ++j) {
    for (int h = 0; h < nh; ++h) {
      for (int f = 0; f < half; ++f) {
        int d0 = 2 * f, d1 = 2 * f + 1;
        float c = cos[j * 64 + f], s = sin[j * 64 + f];
        for (auto* t : {&q, &k}) {
          float* tq = t->data();
          size_t i0 = (j * nh + h) * hd + d0;
          size_t i1 = (j * nh + h) * hd + d1;
          float x0 = tq[i0], x1 = tq[i1];
          tq[i0] = x0 * c - x1 * s;
          tq[i1] = x0 * s + x1 * c;
        }
      }
    }
  }
}

}  // namespace

void residual_gate_add(float* x, const float* y, const float* base,
                       const float* delta, int64_t rows, int64_t dim,
                       int64_t prefix) {
  // 对齐 Python 两段式：先全序列叠加基础门，再对目标段叠加 delta 门。
  for (int64_t j = 0; j < rows; ++j) {
    for (int64_t k = 0; k < dim; ++k)
      x[j * dim + k] += y[j * dim + k] * base[k];
  }
  for (int64_t j = prefix; j < rows; ++j) {
    for (int64_t k = 0; k < dim; ++k)
      x[j * dim + k] += y[j * dim + k] * delta[k];
  }
}

Dit::Dit(const std::string& transformer_dir, bool /*verbose*/) {
  impl_ = std::make_unique<Impl>();
  Impl& p = *impl_;
  Json cfg = read_json_file(transformer_dir + "/config.json");
  p.heads = cfg.get_int("num_attention_heads");
  p.hd = cfg.get_int("attention_head_dim");
  p.dim = p.heads * p.hd;
  p.layers = cfg.get_int("num_layers");
  p.ch = cfg.get_int("in_channels");
  p.ctx = cfg.get_int("context_in_dim");
  p.eps = static_cast<float>(cfg.get_number("norm_eps", 1e-6));
  p.ws = load_qwen_weights(transformer_dir);

  auto W = [&](const std::string& n) { return to_ftensor(qwen_dense(p.ws, n)); };

  p.img_in = W("img_in.weight");
  {
    FTensor g = W("txt_in.text_norm.weight");
    for (auto& v : g.data) v = 1.0f + v;
    p.txt_gain = g;
  }
  p.txt_in = W("txt_in.in_layer.weight");
  p.txt_out = W("txt_in.out_layer.weight");
  p.t1 = W("time_text_embed.timestep_embedder.linear_1.weight");
  p.t2 = W("time_text_embed.timestep_embedder.linear_2.weight");
  p.mod = W("modulation.1.weight");
  p.head_w = W("norm_out.linear.weight");
  p.proj_out = W("proj_out.weight");

  for (int i = 0; i < p.layers; ++i) {
    std::string b = "transformer_blocks." + std::to_string(i) + ".";
    Block blk;
    blk.q = W(b + "attn.to_q.weight");
    blk.k = W(b + "attn.to_k.weight");
    blk.v = W(b + "attn.to_v.weight");
    blk.out = W(b + "attn.to_out.0.weight");
    blk.nq = W(b + "attn.norm_q.weight");
    blk.nk = W(b + "attn.norm_k.weight");
    blk.proj = W(b + "img_mlp.proj.weight");
    blk.gate = W(b + "img_mlp.gate_layer.weight");
    blk.down = W(b + "img_mlp.out.weight");
    p.blocks.push_back(std::move(blk));
  }

  heads_ = p.heads;
  hd_ = p.hd;
  dim_ = p.dim;
  ch_ = p.ch;
  ctx_ = p.ctx;
}

Dit::~Dit() = default;

TensorF Dit::forward(const TensorF& joint, const TensorF& ctx, float t, const DitPlan& plan) {
  Impl& p = *impl_;
  const int J = plan.seq;
  const int dim = p.dim, nh = p.heads, hd = p.hd, ch = p.ch;

  // img: [plan.n, dim] (condition rows first, target last).
  FTensor img = alloc_t({plan.n, dim});
  gemm_nt(joint.f32(), p.img_in.f32(), img.f32(), plan.n, dim, p.img_in.size(1));

  // txt: rms(ctx) @ txt_in -> gelu -> @ txt_out
  std::vector<float> ctx_rms(ctx.data.size());
  rmsnorm(ctx.f32(), p.txt_gain.f32(), ctx.size(0), p.ctx, p.eps, ctx_rms.data());
  FTensor txt_in = alloc_t({ctx.size(0), dim});
  gemm_nt(ctx_rms.data(), p.txt_in.f32(), txt_in.f32(), ctx.size(0), dim, p.ctx);
  gelu_tanh_inplace(txt_in.f32(), txt_in.data.size());
  FTensor txt = alloc_t({ctx.size(0), dim});
  gemm_nt(txt_in.f32(), p.txt_out.f32(), txt.f32(), ctx.size(0), dim, dim);

  // table [s_vlm + n, dim]; joint = table[idx].
  FTensor table = alloc_t({plan.s_vlm + plan.n, dim});
  std::copy(txt.data.begin(), txt.data.end(), table.data.begin());
  std::copy(img.data.begin(), img.data.end(),
            table.data.begin() + plan.s_vlm * dim);

  std::vector<float> joint_seq(J * dim);
  for (int j = 0; j < J; ++j) {
    int64_t src = plan.idx[j];
    std::copy(table.data.begin() + src * dim, table.data.begin() + (src + 1) * dim,
              joint_seq.begin() + j * dim);
  }

  // ---- modulation ----------------------------------------------------------
  const int half = 128;
  std::vector<double> freq(half);
  for (int f = 0; f < half; ++f)
    freq[f] = std::exp(-std::log(10000.0) * static_cast<double>(f) / half);
  std::vector<float> emb(2 * half), emb0(2 * half);
  for (int f = 0; f < half; ++f) {
    double ph = 1000.0 * static_cast<double>(t) * freq[f];
    emb[f] = static_cast<float>(std::cos(ph));
    emb[half + f] = static_cast<float>(std::sin(ph));
    emb0[f] = 1.0f;
    emb0[half + f] = 0.0f;
  }
  std::vector<float> rows(2 * 2 * half);
  std::copy(emb.begin(), emb.end(), rows.begin());
  std::copy(emb0.begin(), emb0.end(), rows.begin() + 2 * half);

  std::vector<float> temb(2 * dim);
  {
    std::vector<float> h1(2 * dim);
    gemm_nt(rows.data(), p.t1.f32(), h1.data(), 2, dim, 2 * half);
    silu_inplace(h1.data(), h1.size());
    gemm_nt(h1.data(), p.t2.f32(), temb.data(), 2, dim, dim);
  }
  std::vector<float> mfull(2 * 4 * dim);
  {
    std::vector<float> sil = temb;
    silu_inplace(sil.data(), sil.size());
    gemm_nt(sil.data(), p.mod.f32(), mfull.data(), 2, 4 * dim, dim);
  }
  // Reshape [2, 4, dim] -> [8, dim]: rows 0..3 from temb[0], 4..7 from temb[1].
  std::vector<float> m(8 * dim);
  for (int k = 0; k < 4 * dim; ++k) {
    m[k] = mfull[k];
    m[4 * dim + k] = mfull[4 * dim + k];
  }
  auto mrow = [&](int r) -> const float* { return m.data() + r * dim; };
  Mods mod;
  for (int k = 0; k < dim; ++k) {
    mod.scale[0].push_back(mrow(0)[k]);
    mod.scale[1].push_back(mrow(4)[k]);
    mod.scale[2].push_back(mrow(2)[k]);
    mod.scale[3].push_back(mrow(6)[k]);
  }
  auto tanh = [](float v) { return std::tanh(v); };
  for (int k = 0; k < dim; ++k) {
    mod.gate[0].push_back(tanh(mrow(5)[k]));
    mod.gate[1].push_back(tanh(mrow(1)[k]) - tanh(mrow(5)[k]));
    mod.gate[2].push_back(tanh(mrow(7)[k]));
    mod.gate[3].push_back(tanh(mrow(3)[k]) - tanh(mrow(7)[k]));
  }
  {
    std::vector<float> sil = temb;
    silu_inplace(sil.data(), sil.size());
    mod.head.resize(2 * dim);
    gemm_nt(sil.data(), p.head_w.f32(), mod.head.data(), 2, dim, dim);
    mod.head.erase(mod.head.begin() + dim, mod.head.end());
  }

  // ---- blocks --------------------------------------------------------------
  std::vector<float> xj = std::move(joint_seq);  // [J, dim]

  for (const auto& blk : p.blocks) {
    std::vector<float> n1(J * dim);
    layernorm(xj.data(), nullptr, nullptr, J, dim, p.eps, n1.data());

    // a = n1 * (1 + scale[1]) on prefix, scale[0] on target.
    std::vector<float> a(J * dim);
    for (int j = 0; j < J; ++j) {
      const float* sc = (j < plan.prefix ? mod.scale[1].data() : mod.scale[0].data());
      for (int k = 0; k < dim; ++k)
        a[j * dim + k] = n1[j * dim + k] * (1.0f + sc[k]);
    }

    FTensor qw = alloc_t({J, dim}), kw = alloc_t({J, dim}), vw = alloc_t({J, dim});
    gemm_nt(a.data(), blk.q.f32(), qw.f32(), J, dim, dim);
    gemm_nt(a.data(), blk.k.f32(), kw.f32(), J, dim, dim);
    gemm_nt(a.data(), blk.v.f32(), vw.f32(), J, dim, dim);

    // Per-head RMSNorm.
    std::vector<float> qh(J * nh * hd), kh(J * nh * hd);
    std::copy(qw.data.begin(), qw.data.end(), qh.begin());
    std::copy(kw.data.begin(), kw.data.end(), kh.begin());
    rmsnorm(qh.data(), blk.nq.f32(), J * nh, hd, p.eps, qh.data());
    rmsnorm(kh.data(), blk.nk.f32(), J * nh, hd, p.eps, kh.data());

    rope_interleaved(qh, kh, J, nh, hd, plan.cos, plan.sin);

    // Attention [J, nh, hd].
    std::vector<float> vv = vw.data;
    std::vector<float> out_att(J * dim);
    const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
#if defined(_OPENMP)
    // Heads are independent; parallelizing them removes the O(J^2*nh*hd)
    // attention bottleneck on real 1024-token image latents.
    #pragma omp parallel for schedule(static)
#endif
    for (int h = 0; h < nh; ++h) {
      std::vector<float> scores(static_cast<size_t>(J) * J);
      for (int i = 0; i < J; ++i) {
        for (int j = 0; j < J; ++j) {
          float acc = 0.0f;
          for (int d = 0; d < hd; ++d) {
            acc += qh[(i * nh + h) * hd + d] * kh[(j * nh + h) * hd + d];
          }
          scores[i * J + j] = acc * scale;
        }
      }
      for (int i = 0; i < J; ++i) {
        int up = plan.bound[i];
        for (int j = 0; j < J; ++j) {
          bool mask = j >= up || (plan.qcausal[i] && j > i);
          scores[i * J + j] = mask ? -std::numeric_limits<float>::infinity()
                                   : scores[i * J + j];
        }
      }
      softmax_rows(scores.data(), J, J);
      for (int i = 0; i < J; ++i) {
        for (int d = 0; d < hd; ++d) {
          float acc = 0.0f;
          for (int j = 0; j < J; ++j)
            acc += scores[i * J + j] * vv[(j * nh + h) * hd + d];
          out_att[(i * nh + h) * hd + d] = acc;
        }
      }
    }

    FTensor oproj = alloc_t({J, dim});
    gemm_nt(out_att.data(), blk.out.f32(), oproj.f32(), J, dim, dim);

    // 注意力残差：prefix 段 gate[0]，target 段 gate[0]+gate[1]。
    residual_gate_add(xj.data(), oproj.data.data(), mod.gate[0].data(),
                      mod.gate[1].data(), J, dim, plan.prefix);

    // MLP.
    std::vector<float> n2(J * dim);
    layernorm(xj.data(), nullptr, nullptr, J, dim, p.eps, n2.data());
    std::vector<float> b(J * dim);
    for (int j = 0; j < J; ++j) {
      const float* sc = (j < plan.prefix ? mod.scale[3].data() : mod.scale[2].data());
      for (int k = 0; k < dim; ++k) b[j * dim + k] = n2[j * dim + k] * (1.0f + sc[k]);
    }
    int inter = blk.gate.size(0);
    std::vector<float> gate(J * inter), up(J * inter);
    gemm_nt(b.data(), blk.gate.f32(), gate.data(), J, inter, dim);
    gemm_nt(b.data(), blk.proj.f32(), up.data(), J, inter, dim);
    silu_inplace(gate.data(), gate.size());
    for (int i = 0; i < J * inter; ++i) gate[i] *= up[i];
    FTensor ymlp = alloc_t({J, dim});
    gemm_nt(gate.data(), blk.down.f32(), ymlp.f32(), J, dim, inter);

    // MLP 残差：prefix 段 gate[2]，target 段 gate[2]+gate[3]。
    residual_gate_add(xj.data(), ymlp.data.data(), mod.gate[2].data(),
                      mod.gate[3].data(), J, dim, plan.prefix);
  }

  // Final: LN * head scale, target segment -> proj_out.
  std::vector<float> yn(J * dim);
  layernorm(xj.data(), nullptr, nullptr, J, dim, p.eps, yn.data());
  for (int j = 0; j < J; ++j)
    for (int k = 0; k < dim; ++k) yn[j * dim + k] *= mod.head[k];

  int64_t n_tgt = plan.n_tgt;
  TensorF out = alloc_t({n_tgt, ch});
  std::vector<float> yt(n_tgt * dim);
  for (int64_t j = 0; j < n_tgt; ++j) {
    std::copy(yn.begin() + (plan.prefix + j) * dim,
              yn.begin() + (plan.prefix + j + 1) * dim, yt.begin() + j * dim);
  }
  gemm_nt(yt.data(), p.proj_out.f32(), out.f32(), n_tgt, ch, dim);
  return out;
}

}  // namespace qwenimage
}  // namespace coffin
