// Coffin.cpp -- Qwen4-Exp vision tower (ViT) standalone port.
// Ports models/qwen4exp/vision.py and models/qwen4exp/rope.py (CPU reference, fp32).

#include "coffin/models/qwen4exp/qwen4exp_vision.hpp"

#include "coffin/backend.hpp"
#include "coffin/ops.hpp"
#include "coffin/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace coffin {
namespace q4exp {
namespace {

constexpr float kPi = 3.14159265358979323846f;

const Tensor& vs_tensor(const WeightStore& ws, const std::string& key) {
  if (ws.has(key)) return ws.tensor(key);
  return ws.tensor("model.visual." + key);
}

std::vector<float> ln_vec(const WeightStore& ws, const std::string& key) {
  return vs_tensor(ws, key).to_f32_vec();
}

LinearWeight vision_proj(const WeightStore& ws, const std::string& key) {
  if (ws.has(key)) return LinearWeight::from_store(ws, key);
  return LinearWeight::from_store(ws, "model.visual." + key);
}

// HF stores the Conv3d patch projection as [out, C, T, P, P]; the vision
// forward consumes it as a flattened [out, C*T*P*P] GEMM weight.
LinearWeight vision_patch_proj(const WeightStore& ws, const std::string& key) {
  const std::string full = ws.has(key) ? key : "model.visual." + key;
  const Tensor& t = ws.tensor(full);
  if (t.dim() == 2) return LinearWeight::from_dense(t);
  if (t.dim() < 2 || t.shape()[0] <= 0)
    throw std::invalid_argument("VisionTower: bad patch_embed weight shape");
  const int64_t n = t.shape()[0];
  return LinearWeight::from_dense(t.view({n, t.numel() / n}));
}

void layer_norm(const float* x, const std::vector<float>& w,
                const std::vector<float>& b, int C, float eps, float* out) {
  float mean = 0.0f;
  for (int c = 0; c < C; ++c) mean += x[c];
  mean /= C;
  float var = 0.0f;
  for (int c = 0; c < C; ++c) {
    const float d = x[c] - mean;
    var += d * d;
  }
  var /= C;
  const float inv = 1.0f / std::sqrt(var + eps);
  for (int c = 0; c < C; ++c) out[c] = (x[c] - mean) * inv * w[c] + b[c];
}

// Block-internal MLP: tanh-approximate GELU (gelu_pytorch_tanh).
float gelu_tanh(float x) {
  const float inner = std::sqrt(2.0f / kPi) * (x + 0.044715f * x * x * x);
  return 0.5f * x * (1.0f + std::tanh(inner));
}

// Merger: exact-erf GELU (nn.GELU()).
float gelu_erf(float x) { return 0.5f * x * (1.0f + std::erf(x / std::sqrt(2.0f))); }

}  // namespace

VisionConfig VisionConfig::from_json(const Json& vc) {
  VisionConfig c;
  c.depth = vc.get_int("depth", 2);
  c.hidden_size = vc.get_int("hidden_size", 0);
  c.intermediate_size = vc.get_int("intermediate_size", 0);
  c.num_heads = vc.get_int("num_heads", vc.get_int("num_attention_heads", 0));
  c.in_channels = vc.get_int("in_channels", 3);
  c.patch_size = vc.get_int("patch_size", 16);
  c.spatial_merge_size = vc.get_int("spatial_merge_size", 2);
  c.temporal_patch_size = vc.get_int("temporal_patch_size", 2);
  c.num_position_embeddings = vc.get_int("num_position_embeddings", 0);
  c.out_hidden_size = vc.get_int("out_hidden_size", 0);
  c.layer_norm_eps = static_cast<float>(vc.get_number("layer_norm_eps", 1e-6));

  Json rope;
  if (vc.contains("rope_parameters") && vc["rope_parameters"].is_object())
    rope = vc["rope_parameters"];
  else if (vc.contains("rope_scaling") && vc["rope_scaling"].is_object())
    rope = vc["rope_scaling"];
  else
    rope = vc;
  c.rope_theta = static_cast<float>(rope.get_number("rope_theta", 10000.0));

  c.head_dim = c.num_heads > 0 ? c.hidden_size / c.num_heads : 0;
  c.spatial_rotary_dim = c.head_dim / 2;
  c.merge_unit = c.spatial_merge_size * c.spatial_merge_size;
  c.patch_dim = c.in_channels * c.temporal_patch_size * c.patch_size * c.patch_size;
  int side = 0;
  for (int s = 1; s * s <= c.num_position_embeddings; ++s)
    if (s * s == c.num_position_embeddings) side = s;
  c.num_grid_per_side = side;
  return c;
}

struct VisionTower::Impl {
  VisionConfig cfg;

  LinearWeight patch_w;
  std::vector<float> patch_b;
  std::vector<float> pos_embed;  // [num_pos, H]

  struct Block {
    std::vector<float> n1w, n1b, n2w, n2b;
    LinearWeight qkv, proj, fc1, fc2;
    std::vector<float> qkv_b, proj_b, fc1_b, fc2_b;
  };
  std::vector<Block> blocks;

  std::vector<float> mnorm_w, mnorm_b;
  LinearWeight mfc1, mfc2;
  std::vector<float> mfc1_b, mfc2_b;
};

VisionTower::~VisionTower() = default;

VisionTower::VisionTower(const VisionConfig& cfg, WeightStore weights) : cfg_(cfg) {
  impl_ = std::make_unique<Impl>();
  Impl& im = *impl_;
  im.cfg = cfg;

  im.patch_w = vision_patch_proj(weights, "patch_embed.proj.weight");
  im.patch_b = ln_vec(weights, "patch_embed.proj.bias");
  im.pos_embed = ln_vec(weights, "pos_embed.weight");

  for (int i = 0; i < cfg.depth; ++i) {
    Impl::Block& b = im.blocks.emplace_back();
    const std::string p = "blocks." + std::to_string(i) + ".";
    b.n1w = ln_vec(weights, p + "norm1.weight");
    b.n1b = ln_vec(weights, p + "norm1.bias");
    b.n2w = ln_vec(weights, p + "norm2.weight");
    b.n2b = ln_vec(weights, p + "norm2.bias");
    b.qkv = vision_proj(weights, p + "attn.qkv.weight");
    b.qkv_b = ln_vec(weights, p + "attn.qkv.bias");
    b.proj = vision_proj(weights, p + "attn.proj.weight");
    b.proj_b = ln_vec(weights, p + "attn.proj.bias");
    b.fc1 = vision_proj(weights, p + "mlp.linear_fc1.weight");
    b.fc1_b = ln_vec(weights, p + "mlp.linear_fc1.bias");
    b.fc2 = vision_proj(weights, p + "mlp.linear_fc2.weight");
    b.fc2_b = ln_vec(weights, p + "mlp.linear_fc2.bias");
  }

  im.mnorm_w = ln_vec(weights, "merger.norm.weight");
  im.mnorm_b = ln_vec(weights, "merger.norm.bias");
  im.mfc1 = vision_proj(weights, "merger.linear_fc1.weight");
  im.mfc1_b = ln_vec(weights, "merger.linear_fc1.bias");
  im.mfc2 = vision_proj(weights, "merger.linear_fc2.weight");
  im.mfc2_b = ln_vec(weights, "merger.linear_fc2.bias");
}

int VisionTower::out_tokens(int n_patches) const {
  return n_patches / cfg_.merge_unit;
}

namespace {

// Bilinear taps for target grid (h, w) over the learned side x side table.
// Returns per merge-order token: (row, col) grid coordinates and 4 tap weights.
struct Tap {
  int row[4];
  int col[4];
  float wt[4];
};

std::vector<Tap> pos_taps(int h, int w, int side) {
  std::vector<float> hs(h), ws(w);
  for (int r = 0; r < h; ++r)
    hs[r] = side > 1 ? static_cast<float>(r) * (side - 1) / (h - 1) : 0.0f;
  for (int c = 0; c < w; ++c)
    ws[c] = side > 1 ? static_cast<float>(c) * (side - 1) / (w - 1) : 0.0f;

  std::vector<Tap> taps(h * w);
  for (int r = 0; r < h; ++r) {
    const int h0 = std::min(static_cast<int>(std::floor(hs[r])), side - 1);
    const int h1 = std::min(h0 + 1, side - 1);
    const float dh = hs[r] - h0;
    for (int c = 0; c < w; ++c) {
      const int w0 = std::min(static_cast<int>(std::floor(ws[c])), side - 1);
      const int w1 = std::min(w0 + 1, side - 1);
      const float dw = ws[c] - w0;
      Tap& t = taps[r * w + c];
      t.row[0] = h0; t.col[0] = w0; t.wt[0] = (1 - dh) * (1 - dw);
      t.row[1] = h0; t.col[1] = w1; t.wt[1] = (1 - dh) * dw;
      t.row[2] = h1; t.col[2] = w0; t.wt[2] = dh * (1 - dw);
      t.row[3] = h1; t.col[3] = w1; t.wt[3] = dh * dw;
    }
  }
  return taps;
}

// Merge-block order coordinates: (block_row, block_col, intra_r, intra_c).
std::pair<int, int> merge_rc(int token, int h, int w, int m) {
  const int gw = w / m;
  const int br = token / (gw * m * m);
  const int rem = token % (gw * m * m);
  const int bc = rem / (m * m);
  const int intra = rem % (m * m);
  const int ir = intra / m, ic = intra % m;
  return {br * m + ir, bc * m + ic};
}

}  // namespace

std::vector<VisionSegment> vision_segments(const std::vector<int>& grid_thw) {
  std::vector<VisionSegment> segments;
  int n_patches = 0;
  for (size_t i = 0; i + 2 < grid_thw.size(); i += 3) {
    const int t = grid_thw[i], h = grid_thw[i + 1], w = grid_thw[i + 2];
    const int n = h * w;
    for (int f = 0; f < t; ++f)
      segments.push_back({n_patches + f * n, n_patches + (f + 1) * n});
    n_patches += t * n;
  }
  return segments;
}

void vision_position_embedding(const VisionConfig& c, const std::vector<int>& grid_thw,
                               const float* pos_embed, std::vector<float>& out) {
  const int H = c.hidden_size;
  const int m = c.spatial_merge_size;
  const int side = c.num_grid_per_side;
  int n_patches = 0;
  for (size_t i = 0; i + 2 < grid_thw.size(); i += 3)
    n_patches += grid_thw[i] * grid_thw[i + 1] * grid_thw[i + 2];
  out.assign(static_cast<size_t>(n_patches) * H, 0.0f);

  int off = 0;
  for (size_t i = 0; i + 2 < grid_thw.size(); i += 3) {
    const int t = grid_thw[i], h = grid_thw[i + 1], w = grid_thw[i + 2];
    const auto taps = pos_taps(h, w, side);
    const int n = h * w;
    for (int f = 0; f < t; ++f) {
      for (int tok = 0; tok < n; ++tok) {
        const auto [row, col] = merge_rc(tok, h, w, m);
        const Tap& tap = taps[row * w + col];
        float* dst = out.data() + static_cast<size_t>(off + f * n + tok) * H;
        for (int hh = 0; hh < H; ++hh) {
          float acc = 0.0f;
          for (int k = 0; k < 4; ++k) {
            const int idx = tap.row[k] * side + tap.col[k];
            acc += tap.wt[k] * pos_embed[static_cast<size_t>(idx) * H + hh];
          }
          dst[hh] = acc;
        }
      }
    }
    off += t * n;
  }
}

void vision_rope_tables(const VisionConfig& c, const std::vector<int>& grid_thw,
                        std::vector<float>& cos_out, std::vector<float>& sin_out) {
  const int hd = c.head_dim;
  const int half = hd / 2;
  const int quarter = hd / 4;
  const int m = c.spatial_merge_size;
  int n_patches = 0;
  for (size_t i = 0; i + 2 < grid_thw.size(); i += 3)
    n_patches += grid_thw[i] * grid_thw[i + 1] * grid_thw[i + 2];
  cos_out.assign(static_cast<size_t>(n_patches) * hd, 0.0f);
  sin_out.assign(static_cast<size_t>(n_patches) * hd, 0.0f);

  std::vector<float> inv(quarter);
  for (int j = 0; j < quarter; ++j) {
    const double freq = static_cast<double>(j) / quarter;
    inv[j] = static_cast<float>(1.0 / std::pow(c.rope_theta, freq));
  }
  int off = 0;
  for (size_t i = 0; i + 2 < grid_thw.size(); i += 3) {
    const int t = grid_thw[i], h = grid_thw[i + 1], w = grid_thw[i + 2];
    const int n = h * w;
    for (int f = 0; f < t; ++f) {
      for (int tok = 0; tok < n; ++tok) {
        const auto [row, col] = merge_rc(tok, h, w, m);
        const size_t base = static_cast<size_t>(off + f * n + tok) * hd;
        for (int j = 0; j < quarter; ++j) {
          const float fh = row * inv[j];
          const float fw = col * inv[j];
          cos_out[base + j] = std::cos(fh);
          sin_out[base + j] = std::sin(fh);
          cos_out[base + quarter + j] = std::cos(fw);
          sin_out[base + quarter + j] = std::sin(fw);
          cos_out[base + half + j] = std::cos(fh);
          sin_out[base + half + j] = std::sin(fh);
          cos_out[base + half + quarter + j] = std::cos(fw);
          sin_out[base + half + quarter + j] = std::sin(fw);
        }
      }
    }
    off += t * n;
  }
}

std::vector<float> VisionTower::forward(const std::vector<float>& pixel_values,
                                        const std::vector<int>& grid_thw) const {
  Impl& im = *impl_;
  const VisionConfig& c = cfg_;
  const int H = c.hidden_size;
  const int heads = c.num_heads;
  const int hd = c.head_dim;
  const int m = c.spatial_merge_size;
  const int merge_unit = c.merge_unit;
  const int inter = c.intermediate_size;

  // Count patches and segments.
  int n_patches = 0;
  for (size_t i = 0; i + 2 < grid_thw.size(); i += 3)
    n_patches += grid_thw[i] * grid_thw[i + 1] * grid_thw[i + 2];
  const std::vector<VisionSegment> segments = vision_segments(grid_thw);
  if (static_cast<int>(pixel_values.size()) != n_patches * c.patch_dim)
    throw std::runtime_error(
        "VisionTower::forward: pixel_values row width/count mismatch");

  std::vector<float> x(n_patches * H, 0.0f);

  // Patch embed: x = patch_w @ pv + bias.
  {
    std::vector<float> pv(c.patch_dim);
    for (int p = 0; p < n_patches; ++p) {
      std::memcpy(pv.data(), pixel_values.data() + p * c.patch_dim,
                  c.patch_dim * sizeof(float));
      im.patch_w.project(pv.data(), 1, x.data() + p * H);
      for (int hh = 0; hh < H; ++hh) x[p * H + hh] += im.patch_b[hh];
    }
  }

  // Positional embedding (bilinear taps, merge-block order).
  std::vector<float> pos;
  vision_position_embedding(c, grid_thw, im.pos_embed.data(), pos);
  for (int p = 0; p < n_patches * H; ++p) x[p] += pos[p];

  // Axial RoPE cos/sin [N, hd]. Layout: [ch, cw, ch, cw] (quarters of hd),
  // paired i with i + hd/2 in the HF half-swap convention.
  const int half = hd / 2;
  std::vector<float> cos_tbl, sin_tbl;
  vision_rope_tables(c, grid_thw, cos_tbl, sin_tbl);
  const float scale_attn = 1.0f / std::sqrt(static_cast<float>(hd));

  for (Impl::Block& blk : im.blocks) {
    // Pre-norm + attention.
    std::vector<float> qkv(n_patches * 3 * H);
    for (int p = 0; p < n_patches; ++p) {
      std::vector<float> ln(H);
      layer_norm(x.data() + p * H, blk.n1w, blk.n1b, H, c.layer_norm_eps, ln.data());
      blk.qkv.project(ln.data(), 1, qkv.data() + p * 3 * H);
      for (int k = 0; k < 3 * H; ++k) qkv[p * 3 * H + k] += blk.qkv_b[k];
    }

    // q/k/v [N, heads, hd], RoPE then per-segment attention.
    std::vector<float> q(n_patches * heads * hd), k(n_patches * heads * hd),
        v(n_patches * heads * hd);
    for (int p = 0; p < n_patches; ++p) {
      for (int hh = 0; hh < heads; ++hh) {
        for (int d = 0; d < hd; ++d) {
          q[p * heads * hd + hh * hd + d] = qkv[p * 3 * H + hh * hd + d];
          k[p * heads * hd + hh * hd + d] = qkv[p * 3 * H + H + hh * hd + d];
          v[p * heads * hd + hh * hd + d] = qkv[p * 3 * H + 2 * H + hh * hd + d];
        }
      }
      // RoPE: HF half-swap pairing (i, i + hd/2), cos/sin [hd].
      const float* cs = cos_tbl.data() + p * hd;
      const float* ss = sin_tbl.data() + p * hd;
      for (int hh = 0; hh < heads; ++hh) {
        for (int d = 0; d < half; ++d) {
          const int i0 = hh * hd + d;
          const int i1 = hh * hd + half + d;
          float qa = q[p * heads * hd + i0], qb = q[p * heads * hd + i1];
          float ka = k[p * heads * hd + i0], kb = k[p * heads * hd + i1];
          q[p * heads * hd + i0] = qa * cs[d] - qb * ss[d];
          q[p * heads * hd + i1] = qb * cs[half + d] + qa * ss[half + d];
          k[p * heads * hd + i0] = ka * cs[d] - kb * ss[d];
          k[p * heads * hd + i1] = kb * cs[half + d] + ka * ss[half + d];
        }
      }
    }

    std::vector<float> attn_out(n_patches * heads * hd, 0.0f);
    for (const auto& seg : segments) {
      const int s = seg.start, e = seg.end;
      for (int hh = 0; hh < heads; ++hh) {
        for (int qp = s; qp < e; ++qp) {
          std::vector<float> scores(e - s);
          float mx = -1e30f;
          for (int kp = s; kp < e; ++kp) {
            float sc = 0.0f;
            for (int d = 0; d < hd; ++d)
              sc += q[qp * heads * hd + hh * hd + d] * k[kp * heads * hd + hh * hd + d];
            scores[kp - s] = sc * scale_attn;
            mx = std::max(mx, scores[kp - s]);
          }
          float sum = 0.0f;
          for (int kp = s; kp < e; ++kp) {
            scores[kp - s] = std::exp(scores[kp - s] - mx);
            sum += scores[kp - s];
          }
          for (int kp = s; kp < e; ++kp) scores[kp - s] /= sum;
          for (int d = 0; d < hd; ++d) {
            float acc = 0.0f;
            for (int kp = s; kp < e; ++kp)
              acc += scores[kp - s] * v[kp * heads * hd + hh * hd + d];
            attn_out[qp * heads * hd + hh * hd + d] = acc;
          }
        }
      }
    }
    // Back to [N, heads*hd], proj + residual.
    for (int p = 0; p < n_patches; ++p) {
      std::vector<float> proj_in(heads * hd);
      std::memcpy(proj_in.data(), attn_out.data() + p * heads * hd,
                  heads * hd * sizeof(float));
      std::vector<float> proj_out(H);
      blk.proj.project(proj_in.data(), 1, proj_out.data());
      for (int hh = 0; hh < H; ++hh)
        x[p * H + hh] += proj_out[hh] + blk.proj_b[hh];
    }

    // MLP: LN2 -> fc1 -> GELU(tanh) -> fc2, residual.
    for (int p = 0; p < n_patches; ++p) {
      std::vector<float> ln(H);
      layer_norm(x.data() + p * H, blk.n2w, blk.n2b, H, c.layer_norm_eps, ln.data());
      std::vector<float> h1(inter);
      blk.fc1.project(ln.data(), 1, h1.data());
      for (int j = 0; j < inter; ++j) {
        h1[j] += blk.fc1_b[j];
        h1[j] = gelu_tanh(h1[j]);
      }
      std::vector<float> h2(H);
      blk.fc2.project(h1.data(), 1, h2.data());
      for (int hh = 0; hh < H; ++hh)
        x[p * H + hh] += h2[hh] + blk.fc2_b[hh];
    }
  }

  // Merger: LN (on hidden_size, before merge) -> 4->1 reshape -> fc1 ->
  // GELU(erf) -> fc2.
  const int merge_dim = H * merge_unit;
  std::vector<float> merged(n_patches / merge_unit * merge_dim);
  for (int tok = 0; tok < n_patches / merge_unit; ++tok) {
    for (int u = 0; u < merge_unit; ++u) {
      const int src = tok * merge_unit + u;
      std::vector<float> ln(H);
      layer_norm(x.data() + src * H, im.mnorm_w, im.mnorm_b, H, c.layer_norm_eps,
                 ln.data());
      std::memcpy(merged.data() + tok * merge_dim + u * H, ln.data(), H * sizeof(float));
    }
  }

  const int n_out = n_patches / merge_unit;
  std::vector<float> out(n_out * c.out_hidden_size);
  for (int o = 0; o < n_out; ++o) {
    std::vector<float> h1(merge_dim);
    im.mfc1.project(merged.data() + o * merge_dim, 1, h1.data());
    for (int j = 0; j < merge_dim; ++j) {
      h1[j] += im.mfc1_b[j];
      h1[j] = gelu_erf(h1[j]);
    }
    im.mfc2.project(h1.data(), 1, out.data() + o * c.out_hidden_size);
    for (int j = 0; j < c.out_hidden_size; ++j)
      out[o * c.out_hidden_size + j] += im.mfc2_b[j];
  }
  return out;
}

}  // namespace q4exp
}  // namespace coffin
