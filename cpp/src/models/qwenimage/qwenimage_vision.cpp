// Qwen3-VL 视觉塔实现（见 include/coffin/models/qwenimage/vision.hpp）。

#include "coffin/models/qwenimage/vision.hpp"

#include "qwenimage_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace coffin {
namespace qwenimage {

namespace {

// 权重键容错：先按 ``model.visual.`` 前缀查，再退到裸键。
const Tensor& vis_dense(const WeightStore& ws, const std::string& name) {
  const std::string pre = "model.visual." + name;
  if (ws.has(pre)) return ws.tensor(pre);
  return qwen_dense(ws, name);
}

FTensor vis_weight(const WeightStore& ws, const std::string& name) {
  return to_ftensor(vis_dense(ws, name));
}

float gelu_erf_f(float x) {
  return 0.5f * x * (1.0f + std::erf(x / std::sqrt(2.0f)));
}

// merge 块序第 token 个位置对应的 raster 网格下标（(by, bx, dy, dx) 序）。
int raster_index(int token, int gh, int gw, int m) {
  const int gwm = gw / m;
  const int br = token / (gwm * m * m);
  const int rem = token % (gwm * m * m);
  const int bc = rem / (m * m);
  const int intra = rem % (m * m);
  const int ir = intra / m;
  const int ic = intra % m;
  return (br * m + ir) * gw + (bc * m + ic);
}

struct MergerWeights {
  std::vector<float> nw, nb;
  FTensor f1, f2;
  std::vector<float> f1b, f2b;
};

MergerWeights load_merger(const WeightStore& ws, const std::string& prefix) {
  MergerWeights M;
  M.nw = vis_weight(ws, prefix + "norm.weight").data;
  M.nb = vis_weight(ws, prefix + "norm.bias").data;
  M.f1 = vis_weight(ws, prefix + "linear_fc1.weight");
  M.f1b = vis_weight(ws, prefix + "linear_fc1.bias").data;
  M.f2 = vis_weight(ws, prefix + "linear_fc2.weight");
  M.f2b = vis_weight(ws, prefix + "linear_fc2.bias").data;
  return M;
}

// merger 前向：post=true 先拼 4 patch 再 LN（deepstack 变体），否则逐 patch LN。
FTensor run_merger(const MergerWeights& M, const std::vector<float>& x, int n,
                   int H, int merge_unit, int out_dim, float eps, bool post) {
  const int wide = merge_unit * H;
  const int n_out = n / merge_unit;
  std::vector<float> z(n_out * wide, 0.0f);

  if (post) {
    // 先拼成宽向量再做 LayerNorm，归一化维度是 wide。
    for (int o = 0; o < n_out; ++o) {
      for (int u = 0; u < merge_unit; ++u) {
        std::memcpy(z.data() + o * wide + u * H,
                    x.data() + (o * merge_unit + u) * H, H * sizeof(float));
      }
    }
    layernorm(z.data(), M.nw.data(), M.nb.data(), n_out, wide, eps, z.data());
  } else {
    for (int o = 0; o < n_out; ++o) {
      for (int u = 0; u < merge_unit; ++u) {
        const int src = o * merge_unit + u;
        layernorm(x.data() + src * H, M.nw.data(), M.nb.data(), 1, H, eps,
                  z.data() + o * wide + u * H);
      }
    }
  }

  const int f1_out = static_cast<int>(M.f1.shape[0]);
  std::vector<float> h1(n_out * f1_out);
  gemm_nt(z.data(), M.f1.f32(), h1.data(), n_out, f1_out, wide);
  for (int i = 0; i < static_cast<int>(h1.size()); ++i) {
    h1[i] += M.f1b[i % f1_out];
    h1[i] = gelu_erf_f(h1[i]);
  }
  FTensor out({n_out, out_dim});
  gemm_nt(h1.data(), M.f2.f32(), out.data.data(), n_out, out_dim, f1_out);
  for (int i = 0; i < n_out * out_dim; ++i) out.data[i] += M.f2b[i % out_dim];
  return out;
}

}  // namespace

VisionConfig VisionConfig::from_json(const Json& vc) {
  VisionConfig c;
  c.depth = vc.get_int("depth", vc.get_int("num_hidden_layers", 0));
  c.hidden_size = vc.get_int("hidden_size", 0);
  c.intermediate_size = vc.get_int("intermediate_size", 0);
  c.num_heads = vc.get_int("num_heads", vc.get_int("num_attention_heads", 0));
  c.in_channels = vc.get_int("in_channels", 3);
  c.patch_size = vc.get_int("patch_size", 16);
  c.temporal_patch_size = vc.get_int("temporal_patch_size", 2);
  c.spatial_merge_size = vc.get_int("spatial_merge_size", 2);
  c.num_position_embeddings = vc.get_int("num_position_embeddings", 0);
  c.out_hidden_size = vc.get_int("out_hidden_size", 0);
  c.eps = static_cast<float>(vc.get_number("layer_norm_eps", 1e-6));
  Json rope;
  if (vc.contains("rope_parameters") && vc["rope_parameters"].is_object())
    rope = vc["rope_parameters"];
  else
    rope = vc;
  c.rope_theta = static_cast<float>(rope.get_number("rope_theta", 10000.0));
  if (vc.contains("deepstack_visual_indexes")) {
    for (const Json& v : vc["deepstack_visual_indexes"].items())
      c.deepstack_indexes.push_back(v.as_int());
  }

  c.head_dim = c.num_heads > 0 ? c.hidden_size / c.num_heads : 0;
  c.merge_unit = c.spatial_merge_size * c.spatial_merge_size;
  c.patch_dim = c.in_channels * c.temporal_patch_size * c.patch_size * c.patch_size;
  for (int s = 1; s * s <= c.num_position_embeddings; ++s)
    if (s * s == c.num_position_embeddings) c.side = s;
  return c;
}

struct VisionTower::Impl {
  VisionConfig cfg;
  FTensor patch_w;
  std::vector<float> patch_b;
  std::vector<float> pos_embed;  // [side*side, H]

  struct Block {
    std::vector<float> n1w, n1b, n2w, n2b;
    FTensor q, k, v, proj, fc1, fc2;
    std::vector<float> qb, kb, vb, proj_b, fc1_b, fc2_b;
  };
  std::vector<Block> blocks;

  MergerWeights merger;
  std::vector<MergerWeights> deep;
};

VisionTower::~VisionTower() = default;

VisionTower::VisionTower(const VisionConfig& cfg, WeightStore weights) : cfg_(cfg) {
  impl_ = std::make_unique<Impl>();
  Impl& im = *impl_;
  im.cfg = cfg;
  const int H = cfg.hidden_size;

  im.patch_w = vis_weight(weights, "patch_embed.proj.weight");
  im.patch_b = vis_weight(weights, "patch_embed.proj.bias").data;
  im.pos_embed = vis_weight(weights, "pos_embed.weight").data;

  for (int i = 0; i < cfg.depth; ++i) {
    Impl::Block& b = im.blocks.emplace_back();
    const std::string p = "blocks." + std::to_string(i) + ".";
    b.n1w = vis_weight(weights, p + "norm1.weight").data;
    b.n1b = vis_weight(weights, p + "norm1.bias").data;
    b.n2w = vis_weight(weights, p + "norm2.weight").data;
    b.n2b = vis_weight(weights, p + "norm2.bias").data;

    const FTensor qkv = vis_weight(weights, p + "attn.qkv.weight");
    const FTensor qkv_b = vis_weight(weights, p + "attn.qkv.bias");
    b.q = FTensor({H, qkv.shape[1]});
    b.k = FTensor({H, qkv.shape[1]});
    b.v = FTensor({H, qkv.shape[1]});
    std::memcpy(b.q.data.data(), qkv.data.data(), H * qkv.shape[1] * sizeof(float));
    std::memcpy(b.k.data.data(), qkv.data.data() + H * qkv.shape[1],
                H * qkv.shape[1] * sizeof(float));
    std::memcpy(b.v.data.data(), qkv.data.data() + 2 * H * qkv.shape[1],
                H * qkv.shape[1] * sizeof(float));
    b.qb.assign(qkv_b.data.begin(), qkv_b.data.begin() + H);
    b.kb.assign(qkv_b.data.begin() + H, qkv_b.data.begin() + 2 * H);
    b.vb.assign(qkv_b.data.begin() + 2 * H, qkv_b.data.begin() + 3 * H);

    b.proj = vis_weight(weights, p + "attn.proj.weight");
    b.proj_b = vis_weight(weights, p + "attn.proj.bias").data;
    b.fc1 = vis_weight(weights, p + "mlp.linear_fc1.weight");
    b.fc1_b = vis_weight(weights, p + "mlp.linear_fc1.bias").data;
    b.fc2 = vis_weight(weights, p + "mlp.linear_fc2.weight");
    b.fc2_b = vis_weight(weights, p + "mlp.linear_fc2.bias").data;
  }

  im.merger = load_merger(weights, "merger.");
  for (size_t j = 0; j < cfg.deepstack_indexes.size(); ++j) {
    im.deep.push_back(load_merger(
        weights, "deepstack_merger_list." + std::to_string(j) + "."));
  }
  (void)H;
}

VisionOutput VisionTower::forward(int /*t*/, int gh, int gw,
                                 const std::vector<float>& patches) const {
  Impl& im = *impl_;
  const VisionConfig& c = cfg_;
  const int H = c.hidden_size;
  const int heads = c.num_heads;
  const int hd = c.head_dim;
  const int n = gh * gw;
  const int quarter = hd / 4;
  const int half = hd / 2;
  const int inter = c.intermediate_size;

  if (static_cast<int>(patches.size()) != n * c.patch_dim)
    throw std::runtime_error("qwenimage vision: patch 行数/宽度与网格不符");

  std::vector<float> x(n * H, 0.0f);

  // PatchEmbed：patch 序列已是 merge 交错序，卷积核退化为线性层。
  gemm_nt(patches.data(), im.patch_w.f32(), x.data(), n, H, c.patch_dim);
  for (int p = 0; p < n; ++p)
    for (int hh = 0; hh < H; ++hh) x[p * H + hh] += im.patch_b[hh];

  // pos_embed 按本图网格双线性重采样（align_corners），块序与 patch 序列一致。
  {
    const int side = c.side;
    for (int tok = 0; tok < n; ++tok) {
      const int r = raster_index(tok, gh, gw, c.spatial_merge_size);
      const int row = r / gw, col = r % gw;
      const double ys = side > 1 ? static_cast<double>(row) * (side - 1) /
                                      std::max(gh - 1, 1)
                                 : 0.0;
      const double xs = side > 1 ? static_cast<double>(col) * (side - 1) /
                                      std::max(gw - 1, 1)
                                 : 0.0;
      const int y0 = std::min(static_cast<int>(std::floor(ys)), side - 1);
      const int x0 = std::min(static_cast<int>(std::floor(xs)), side - 1);
      const int y1 = std::min(y0 + 1, side - 1);
      const int x1 = std::min(x0 + 1, side - 1);
      const double wy = ys - y0, wx = xs - x0;
      const double w00 = (1 - wy) * (1 - wx), w10 = wy * (1 - wx);
      const double w01 = (1 - wy) * wx, w11 = wy * wx;
      const int idx[4] = {y0 * side + x0, y0 * side + x1, y1 * side + x0,
                          y1 * side + x1};
      const double wt[4] = {w00, w01, w10, w11};
      for (int hh = 0; hh < H; ++hh) {
        float acc = 0.0f;
        for (int k = 0; k < 4; ++k) acc += static_cast<float>(wt[k]) *
                                            im.pos_embed[idx[k] * H + hh];
        x[tok * H + hh] += acc;
      }
    }
  }

  // axial 2D RoPE 表：频率沿 h/w 两轴各 quarter 个，布局 [h, w, h, w]。
  std::vector<float> inv(quarter);
  for (int j = 0; j < quarter; ++j)
    inv[j] = static_cast<float>(
        1.0 / std::pow(c.rope_theta, static_cast<double>(2 * j) / half));
  std::vector<float> cos_tbl(n * hd), sin_tbl(n * hd);
  for (int tok = 0; tok < n; ++tok) {
    const int r = raster_index(tok, gh, gw, c.spatial_merge_size);
    const int row = r / gw, col = r % gw;
    for (int j = 0; j < quarter; ++j) {
      const float fh = static_cast<float>(row) * inv[j];
      const float fw = static_cast<float>(col) * inv[j];
      const int base = tok * hd;
      cos_tbl[base + j] = std::cos(fh);
      sin_tbl[base + j] = std::sin(fh);
      cos_tbl[base + quarter + j] = std::cos(fw);
      sin_tbl[base + quarter + j] = std::sin(fw);
      cos_tbl[base + half + j] = std::cos(fh);
      sin_tbl[base + half + j] = std::sin(fh);
      cos_tbl[base + half + quarter + j] = std::cos(fw);
      sin_tbl[base + half + quarter + j] = std::sin(fw);
    }
  }

  const float scale_attn = 1.0f / std::sqrt(static_cast<float>(hd));

  VisionOutput out;
  size_t deep_idx = 0;
  for (size_t bi = 0; bi < im.blocks.size(); ++bi) {
    Impl::Block& b = im.blocks[bi];

    std::vector<float> q(n * heads * hd), k(n * heads * hd), v(n * heads * hd);
    for (int p = 0; p < n; ++p) {
      std::vector<float> ln(H);
      layernorm(x.data() + p * H, b.n1w.data(), b.n1b.data(), 1, H, c.eps,
                ln.data());
      std::vector<float> qh(H), kh(H), vh(H);
      gemm_nt(ln.data(), b.q.f32(), qh.data(), 1, H, H);
      gemm_nt(ln.data(), b.k.f32(), kh.data(), 1, H, H);
      gemm_nt(ln.data(), b.v.f32(), vh.data(), 1, H, H);
      for (int hh = 0; hh < H; ++hh) {
        qh[hh] += b.qb[hh];
        kh[hh] += b.kb[hh];
        vh[hh] += b.vb[hh];
      }
      for (int hh = 0; hh < heads; ++hh) {
        for (int d = 0; d < hd; ++d) {
          q[(p * heads + hh) * hd + d] = qh[hh * hd + d];
          k[(p * heads + hh) * hd + d] = kh[hh * hd + d];
          v[(p * heads + hh) * hd + d] = vh[hh * hd + d];
        }
      }
    }

    // RoPE：半分配对 (d, d+half)。
    for (int p = 0; p < n; ++p) {
      const float* cs = cos_tbl.data() + p * hd;
      const float* ss = sin_tbl.data() + p * hd;
      for (int hh = 0; hh < heads; ++hh) {
        for (int d = 0; d < half; ++d) {
          const int i0 = hh * hd + d;
          const int i1 = hh * hd + half + d;
          float qa = q[p * heads * hd + i0], qb = q[p * heads * hd + i1];
          float ka = k[p * heads * hd + i0], kb = k[p * heads * hd + i1];
          q[p * heads * hd + i0] = qa * cs[d] - qb * ss[d];
          q[p * heads * hd + i1] = qa * ss[d] + qb * cs[d];
          k[p * heads * hd + i0] = ka * cs[d] - kb * ss[d];
          k[p * heads * hd + i1] = ka * ss[d] + kb * cs[d];
        }
      }
    }

    // 非因果双向注意力。
    std::vector<float> attn(n * heads * hd, 0.0f);
    for (int hh = 0; hh < heads; ++hh) {
      for (int qp = 0; qp < n; ++qp) {
        std::vector<float> scores(n);
        float mx = -1e30f;
        for (int kp = 0; kp < n; ++kp) {
          float acc = 0.0f;
          for (int d = 0; d < hd; ++d)
            acc += q[(qp * heads + hh) * hd + d] * k[(kp * heads + hh) * hd + d];
          scores[kp] = acc * scale_attn;
          mx = std::max(mx, scores[kp]);
        }
        float sum = 0.0f;
        for (int kp = 0; kp < n; ++kp) {
          scores[kp] = std::exp(scores[kp] - mx);
          sum += scores[kp];
        }
        for (int kp = 0; kp < n; ++kp) scores[kp] /= sum;
        for (int d = 0; d < hd; ++d) {
          float acc = 0.0f;
          for (int kp = 0; kp < n; ++kp)
            acc += scores[kp] * v[(kp * heads + hh) * hd + d];
          attn[(qp * heads + hh) * hd + d] = acc;
        }
      }
    }

    std::vector<float> proj(H);
    for (int p = 0; p < n; ++p) {
      gemm_nt(attn.data() + p * heads * hd, b.proj.f32(), proj.data(), 1, H, H);
      for (int hh = 0; hh < H; ++hh)
        x[p * H + hh] += proj[hh] + b.proj_b[hh];
    }

    // MLP：LN2 -> fc1 -> tanh GELU -> fc2，残差。
    for (int p = 0; p < n; ++p) {
      std::vector<float> ln(H);
      layernorm(x.data() + p * H, b.n2w.data(), b.n2b.data(), 1, H, c.eps,
                ln.data());
      std::vector<float> h1(inter);
      gemm_nt(ln.data(), b.fc1.f32(), h1.data(), 1, inter, H);
      for (int j = 0; j < inter; ++j) {
        h1[j] += b.fc1_b[j];
        h1[j] = gelu_tanh_f(h1[j]);
      }
      std::vector<float> h2(H);
      gemm_nt(h1.data(), b.fc2.f32(), h2.data(), 1, H, inter);
      for (int hh = 0; hh < H; ++hh) x[p * H + hh] += h2[hh] + b.fc2_b[hh];
    }

    // deepstack：在对应视觉层之后取分支（特征为该层残差流，不是最终输出）。
    if (deep_idx < c.deepstack_indexes.size() &&
        c.deepstack_indexes[deep_idx] == static_cast<int>(bi)) {
      out.deepstack.push_back(
          run_merger(im.deep[deep_idx], x, n, H, c.merge_unit,
                     c.out_hidden_size, c.eps, /*post=*/true));
      ++deep_idx;
    }
  }

  out.merged = run_merger(im.merger, x, n, H, c.merge_unit, c.out_hidden_size,
                          c.eps, /*post=*/false);
  return out;
}

}  // namespace qwenimage
}  // namespace coffin
