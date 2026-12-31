// Coffin.cpp -- Qwen4-Exp implementation (C++17, fp32 activations, zero deps).
//
// Ports models/qwen4exp: config -> weights -> embedding -> gated-residual block stack
// (GatedResidual read/write + GDN linear attention / QSA indexed attention + MoE + PLE
// n-gram injection) -> terminal collapse mixer -> lm_head; MTP draft head and the
// vision tower (qwen4exp_vision.cpp) are wired alongside.

#include "coffin/models/qwen4exp/qwen4exp.hpp"

#include "coffin/backend.hpp"
#include "coffin/backend_accel.hpp"
#include "coffin/kv_cache.hpp"
#include "coffin/model.hpp"
#include "coffin/ops.hpp"
#include "coffin/tensor.hpp"
#include "coffin/mm.hpp"
#include "coffin/weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace coffin {

namespace {

constexpr float kRmsEps = 1e-6f;

// PLE n-gram 注入层（对应 models/qwen4exp/ngram.py）。CPU 参考路径：n-gram 哈希
// 查表 + 三路门控 + dilation 短卷积，逐 token 注入 4 路残差流。
struct Q4Ple {
  LinearWeight key_proj;      // [hcH, ple_dim]
  LinearWeight value_proj;    // [H, ple_dim]
  RMSNorm norm_key, norm_query, norm_conv;  // 按 H 分组的零中心 RMS
  Tensor conv_w;              // [hcH, kernel]，depthwise dilation=ngram_size
  Tensor ngram_table;         // [padded_vocab, head_dim] 稠密嵌入表
  int ple_dim = 0;
  int head_dim = 0;
  int context_len = 0;
  int ngram_size = 0;
  int heads_per_ngram = 0;
  int ngram_heads = 0;
  int hcH = 0;
  int conv_kernel = 0;
  int conv_state_len = 0;
  int conv_dilation = 0;
  int64_t eos_token_id = -1;
  std::vector<int64_t> multipliers;
  std::vector<int64_t> head_offsets;
  std::vector<int64_t> head_vocab_sizes;
};

// 单行 PLE 状态：n-gram 历史 + 短卷积窗口（进卷积之前的 normed 激活）。
struct Q4PleRow {
  std::vector<int64_t> context;       // [context_len]，初值 eos
  std::vector<float> conv;            // [hcH, state_len] 通道优先
};

struct Q4Attn {
  LinearWeight qkv, o_proj;
  RMSNorm q_norm, k_norm;
  // QSA 稀疏索引器；未启用时 idx_qk 为空，注意力回退稠密 GQA。
  LinearWeight idx_qk;
  RMSNorm idx_q_norm, idx_k_norm;
  int idx_n_heads = 0;
  int idx_dim = 0;
  int idx_ratio = 0;
  int idx_topk = 0;
};

float sigmoidf(float x) { return 1.0f / (1.0f + std::exp(-x)); }
float siluf(float x) { return x * sigmoidf(x); }

void silu_mul(const float* gate, const float* up, int n, float* out) {
  for (int i = 0; i < n; ++i) out[i] = siluf(gate[i]) * up[i];
}

// Per-channel grouped zero-centred RMSNorm: group = H, gain = 1 + w.
// x [hc, H] -> xn [hc, H].
void grouped_rms_zero(const float* x, int hc, int H, const float* gain, float eps,
                      float* xn) {
  for (int c = 0; c < hc; ++c) {
    const float* xc = x + c * H;
    float mean = 0.0f;
    for (int d = 0; d < H; ++d) mean += xc[d] * xc[d];
    mean /= H;
    const float inv = 1.0f / std::sqrt(mean + eps);
    float* nc = xn + c * H;
    const float* gc = gain + c * H;
    for (int d = 0; d < H; ++d) nc[d] = xc[d] * inv * gc[d];
  }
}

// Full-vector zero-centred RMSNorm: y = norm(x) * (1 + w), no grouping.
// 对应 Python MTP 的 pre_fc_norm_embedding / pre_fc_norm_hidden（group_size=None）。
void rms_zero_full(const float* x, int n, const float* gain, float eps, float* out) {
  float mean = 0.0f;
  for (int d = 0; d < n; ++d) mean += x[d] * x[d];
  mean /= n;
  const float inv = 1.0f / std::sqrt(mean + eps);
  for (int d = 0; d < n; ++d) out[d] = x[d] * inv * gain[d];
}

// Gated norm (RMSNormGated): normalize then multiply act(gate). Plain gain w.
void gated_norm(const float* x, const float* gain, const float* gate, int rows, int dv,
                float eps, bool sigmoid_gate, float* out) {
  for (int r = 0; r < rows; ++r) {
    const float* xr = x + r * dv;
    const float* gr = gate + r * dv;
    float* orr = out + r * dv;
    float mean = 0.0f;
    for (int d = 0; d < dv; ++d) mean += xr[d] * xr[d];
    mean /= dv;
    const float inv = 1.0f / std::sqrt(mean + eps);
    for (int d = 0; d < dv; ++d) {
      const float act = sigmoid_gate ? sigmoidf(gr[d]) : siluf(gr[d]);
      orr[d] = xr[d] * inv * gain[d] * act;
    }
  }
}

// Row-major [N, K] dense slice GEMV: out[n] = sum_k base[n*K+k] * x[k].
void proj_slice(const float* base, int64_t N, int64_t K, const float* x, float* out) {
  for (int64_t n = 0; n < N; ++n) {
    const float* w = base + n * K;
    float acc = 0.0f;
    for (int64_t k = 0; k < K; ++k) acc += x[k] * w[k];
    out[n] = acc;
  }
}

std::string resolve_key(const WeightStore& ws, const std::string& key) {
  if (ws.has(key)) return key;
  if (key.rfind("model.", 0) == 0) {
    const std::string alt = "model.language_model." + key.substr(6);
    if (ws.has(alt)) return alt;
  }
  throw std::runtime_error("Qwen4Exp: missing weight " + key);
}

// 文本侧解析出的视觉几何 -> 视觉塔自有配置（补齐派生字段）。
q4exp::VisionConfig vision_config_from_cfg(const Qwen4ExpConfig::VisionCfg& v) {
  q4exp::VisionConfig c;
  c.depth = v.depth;
  c.hidden_size = v.hidden_size;
  c.intermediate_size = v.intermediate_size;
  c.num_heads = v.num_heads;
  c.in_channels = v.in_channels;
  c.patch_size = v.patch_size;
  c.spatial_merge_size = v.spatial_merge_size;
  c.temporal_patch_size = v.temporal_patch_size;
  c.num_position_embeddings = v.num_position_embeddings;
  c.out_hidden_size = v.out_hidden_size;
  c.rope_theta = static_cast<float>(v.rope_theta);
  c.layer_norm_eps = v.layer_norm_eps;
  c.head_dim = v.num_heads > 0 ? v.hidden_size / v.num_heads : 0;
  c.spatial_rotary_dim = c.head_dim / 2;
  c.merge_unit = v.spatial_merge_size * v.spatial_merge_size;
  c.patch_dim = v.in_channels * v.temporal_patch_size * v.patch_size * v.patch_size;
  int side = 0;
  for (int s = 1; s * s <= v.num_position_embeddings; ++s)
    if (s * s == v.num_position_embeddings) side = s;
  c.num_grid_per_side = side;
  return c;
}

// 顶层 ``vision_config``（与 text_config 平级，Python ModelConfig.from_json 的布局）。
void apply_root_vision_config(Qwen4ExpConfig& cfg, const Json& root) {
  if (cfg.vision.present) return;  // 已在 text_config 内解析
  if (!root.contains("vision_config") || !root["vision_config"].is_object()) return;
  const Json& vc = root["vision_config"];
  cfg.vision.present = true;
  cfg.vision.depth = vc.get_int("depth", 0);
  cfg.vision.hidden_size = vc.get_int("hidden_size", 0);
  cfg.vision.intermediate_size = vc.get_int("intermediate_size", 0);
  cfg.vision.num_heads = vc.get_int("num_heads", vc.get_int("num_attention_heads", 0));
  cfg.vision.in_channels = vc.get_int("in_channels", 3);
  cfg.vision.patch_size = vc.get_int("patch_size", 16);
  cfg.vision.spatial_merge_size = vc.get_int("spatial_merge_size", 2);
  cfg.vision.temporal_patch_size = vc.get_int("temporal_patch_size", 2);
  cfg.vision.out_hidden_size = vc.get_int("out_hidden_size", 0);
  cfg.vision.num_position_embeddings = vc.get_int("num_position_embeddings", 0);
  cfg.vision.layer_norm_eps = static_cast<float>(vc.get_number("layer_norm_eps", 1e-6));
  {
    Json vr = vc;
    if (vc.contains("rope_parameters") && vc["rope_parameters"].is_object())
      vr = vc["rope_parameters"];
    else if (vc.contains("rope_scaling") && vc["rope_scaling"].is_object())
      vr = vc["rope_scaling"];
    cfg.vision.rope_theta = vr.get_number("rope_theta", 10000.0);
    cfg.vision.rope_type = vr.get_string("rope_type", "axial");
  }
  cfg.image_token_id = vc.get_int("image_token_id", cfg.image_token_id);
  cfg.video_token_id = vc.get_int("video_token_id", cfg.video_token_id);
  cfg.vision_start_token_id = vc.get_int("vision_start_token_id", cfg.vision_start_token_id);
  cfg.vision_end_token_id = vc.get_int("vision_end_token_id", cfg.vision_end_token_id);
}

LinearWeight lw(const WeightStore& ws, const std::string& key) {
  return LinearWeight::from_store(ws, resolve_key(ws, key));
}

const Tensor& wt(const WeightStore& ws, const std::string& key) {
  return ws.tensor(resolve_key(ws, key));
}

// PLE n-gram 哈希，逐位对齐 models/qwen4exp/ngram.py。
constexpr uint64_t kMask64 = ~uint64_t(0);
constexpr uint64_t kSplitmixGamma = 0x9E3779B97F4A7C15ull;
constexpr uint64_t kSplitmixM1 = 0xBF58476D1CE4E5B9ull;
constexpr uint64_t kSplitmixM2 = 0x94D049BB133111EBull;

uint64_t splitmix64(uint64_t v) {
  v = (v + kSplitmixGamma) & kMask64;
  v = ((v ^ (v >> 30)) * kSplitmixM1) & kMask64;
  v = ((v ^ (v >> 27)) * kSplitmixM2) & kMask64;
  return v ^ (v >> 31);
}

bool ple_is_prime(int64_t v) {
  if (v < 2) return false;
  if (v % 2 == 0) return v == 2;
  for (int64_t d = 3; d * d <= v; d += 2) {
    if (v % d == 0) return false;
  }
  return true;
}

int64_t ple_find_nth_prime_after(int64_t start, int count) {
  int64_t prime = start;
  for (int i = 0; i < count; ++i) {
    ++prime;
    while (!ple_is_prime(prime)) ++prime;
  }
  return prime;
}

// 按配置重算层乘子与每头词表大小/偏移（纯函数，不信 checkpoint 存值）。
void ple_build_metadata(const Qwen4ExpConfig& c, int ple_layer_index, Q4Ple& p) {
  p.ngram_size = c.ngram_size;
  p.heads_per_ngram = c.heads_per_ngram;
  p.ngram_heads = c.ngram_heads;
  p.context_len = c.ngram_size - 1;
  p.eos_token_id = c.eos_token_id;
  p.ple_dim = c.ple_embed_dim;
  p.head_dim = c.ngram_head_dim;
  p.hcH = c.hc_count * c.hidden_size;
  p.conv_kernel = c.ple_conv_kernel_size;
  p.conv_state_len = c.ple_conv_state_len;
  p.conv_dilation = c.ple_conv_dilation;

  const int64_t mult_max = INT64_MAX / std::max(c.vocab_size, 1);
  const int64_t half_bound = std::max<int64_t>(1, mult_max / 2);
  const int64_t base_seed = c.seed + 10007 * ple_layer_index;
  p.multipliers.resize(c.ngram_size);
  for (int idx = 0; idx < c.ngram_size; ++idx) {
    const uint64_t val = static_cast<uint64_t>(base_seed) +
                         kSplitmixGamma * static_cast<uint64_t>(idx + 1);
    p.multipliers[idx] =
        static_cast<int64_t>(2 * (splitmix64(val & kMask64) % static_cast<uint64_t>(half_bound)) + 1);
  }

  p.head_vocab_sizes.resize(p.ngram_heads);
  p.head_offsets.resize(p.ngram_heads);
  int64_t total = 0;
  for (int h = 0; h < p.ngram_heads; ++h) {
    const int64_t global = ple_layer_index * p.ngram_heads + h;
    p.head_vocab_sizes[h] = ple_find_nth_prime_after(c.ngram_vocab_size_base - 1, global + 1);
    p.head_offsets[h] = total;
    total += p.head_vocab_sizes[h];
  }
}

// 算单个 token 的 n-gram 表行下标；history 为 [context, tok]，out 长度 ngram_heads。
void ple_ngram_ids(const Q4Ple& p, const std::vector<int64_t>& history,
                   std::vector<int64_t>& out) {
  const int L = static_cast<int>(history.size());
  // eos 硬边界：段内位置决定右移取哪个历史 token。
  std::vector<int> seg_start(L, 0);
  int64_t last_eos = -1;
  for (int i = 0; i < L; ++i) {
    seg_start[i] = static_cast<int>(last_eos) + 1;
    if (history[i] == p.eos_token_id) last_eos = i;
  }

  out.assign(p.ngram_heads, 0);
  const int cur = L - 1;
  for (int ng = 2; ng <= p.ngram_size; ++ng) {
    int64_t shifted[8] = {0};
    for (int sh = 0; sh < ng; ++sh) {
      const int src = cur - sh;
      const int64_t pos_in_seg = cur - seg_start[cur];
      shifted[sh] = (src >= 0 && pos_in_seg >= sh) ? history[src] : p.eos_token_id;
    }
    int64_t mixed = shifted[0] * p.multipliers[0];
    for (int pos = 1; pos < ng; ++pos) mixed ^= shifted[pos] * p.multipliers[pos];
    const int head0 = (ng - 2) * p.heads_per_ngram;
    for (int k = 0; k < p.heads_per_ngram; ++k) {
      const int h = head0 + k;
      const int64_t vsize = p.head_vocab_sizes[h];
      int64_t rem = mixed % vsize;
      if (rem < 0) rem += vsize;  // Python 语义非负余数
      out[h] = rem + p.head_offsets[h];
    }
  }
}

// 单 token PLE 前向：把增量写到 out（[hcH]），并更新行内 context/卷积状态。
void ple_forward(const Q4Ple& p, Q4PleRow& row, const float* hidden, int tok,
                 int hc, int H, float eps, std::vector<float>& out) {
  const int hcH = hc * H;
  // 1) n-gram 查表。
  std::vector<int64_t> history;
  history.reserve(row.context.size() + 1);
  for (int64_t v : row.context) history.push_back(v);
  history.push_back(tok);
  std::vector<int64_t> ids;
  ple_ngram_ids(p, history, ids);

  std::vector<float> emb(p.ple_dim, 0.0f);
  const int rows = static_cast<int>(p.ngram_table.shape()[0]);
  const float* table = p.ngram_table.f32();
  for (int h = 0; h < p.ngram_heads; ++h) {
    const int64_t row_idx = ids[h];
    if (row_idx < 0 || row_idx >= rows) continue;
    const float* src = table + row_idx * p.head_dim;
    float* dst = emb.data() + h * p.head_dim;
    std::memcpy(dst, src, static_cast<size_t>(p.head_dim) * sizeof(float));
  }

  // 2) key/value/query 投影与分组归一化：key 归一化对象是投影后的 emb，query 归一化对象是 hidden。
  std::vector<float> key_raw(hcH), value(H), query(hcH);
  p.key_proj.project(emb.data(), 1, key_raw.data());
  p.value_proj.project(emb.data(), 1, value.data());
  grouped_rms_zero(key_raw.data(), hc, H, p.norm_key.gain.data(), eps, key_raw.data());
  grouped_rms_zero(hidden, hc, H, p.norm_query.gain.data(), eps, query.data());

  // 3) 带符号平方根门：4 路共用同一个 value，各路一个 sigmoid 门。
  const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
  std::vector<float> gate(hc, 0.0f);
  for (int c = 0; c < hc; ++c) {
    const float* kc = key_raw.data() + c * H;
    const float* qc = query.data() + c * H;
    float g = 0.0f;
    for (int d = 0; d < H; ++d) g += kc[d] * qc[d];
    g *= inv_sqrt_h;
    g = std::sqrt(std::fabs(g) < 1e-6f ? 1e-6f : std::fabs(g)) * (g < 0 ? -1.0f : 1.0f);
    gate[c] = g;
  }

  std::vector<float> gated(hcH);
  for (int c = 0; c < hc; ++c) {
    const float s = sigmoidf(gate[c]);
    float* gc = gated.data() + c * H;
    for (int d = 0; d < H; ++d) gc[d] = s * value[d];
  }

  std::vector<float> gated_normed(hcH);
  grouped_rms_zero(gated.data(), hc, H, p.norm_conv.gain.data(), eps, gated_normed.data());

  // 4) dilation 短卷积分支（decode 单 token，cat 路径）。
  const int K = p.conv_kernel;
  const int span = p.conv_state_len;
  const float* cw = p.conv_w.f32();
  if (row.conv.size() != static_cast<size_t>(hcH) * static_cast<size_t>(span)) {
    row.conv.assign(static_cast<size_t>(hcH) * static_cast<size_t>(span), 0.0f);
  }
  out.assign(hcH, 0.0f);
  for (int ch = 0; ch < hcH; ++ch) {
    const float* taps = cw + ch * K;
    const float* hist = row.conv.data() + ch * span;
    float conv = taps[K - 1] * gated_normed[ch];
    for (int k = 0; k < K - 1; ++k) {
      conv += taps[k] * hist[p.conv_dilation * k];
    }
    conv = siluf(conv);
    out[ch] = gated[ch] + conv;
    // 状态前移：最后一列换成本 token 的 normed 激活。
    std::memmove(const_cast<float*>(hist), hist + 1,
                 static_cast<size_t>(span - 1) * sizeof(float));
    row.conv[ch * span + span - 1] = gated_normed[ch];
  }

  // 5) 更新 n-gram 上下文（不足左填 eos 由初值保证）。
  row.context.assign(p.context_len, p.eos_token_id);
  for (int k = 0; k < p.context_len; ++k) {
    const int64_t src = static_cast<int>(history.size()) - p.context_len + k;
    row.context[k] = src >= 0 ? history[src] : p.eos_token_id;
  }
}

// 局部半对旋转：与 cos/sin 表的 cat(half,half) 布局一致，只旋前 rot 维。
void rope_half(float* v, int dim, int rot, const float* cos, const float* sin) {
  if (rot <= 0) return;
  const int half = rot / 2;
  for (int d = 0; d < half; ++d) {
    const float x0 = v[d], x1 = v[half + d];
    v[d] = x0 * cos[d] - x1 * sin[d];
    v[half + d] = x1 * cos[d] + x0 * sin[d];
  }
}

// QSA 块选择（decode 单 token，对应 select_reference）：返回选中的绝对位置下标。
void qsa_select_slots(const Q4Attn& a, const std::vector<float>& hist,
                       const float* idx_q, int kv_len, int rot,
                       const float* cos_tbl, const float* sin_tbl,
                       std::vector<int64_t>& selected) {
  selected.clear();
  if (kv_len <= 0) return;
  const int dim = a.idx_dim;
  const int ratio = a.idx_ratio;
  const int num_blocks = kv_len / ratio;
  std::vector<int> picked;
  if (num_blocks > 0) {
    std::vector<float> scores(num_blocks, 0.0f);
    std::vector<float> pooled(dim), bk(dim);
    for (int b = 0; b < num_blocks; ++b) {
      const int start = b * ratio;
      std::fill(pooled.begin(), pooled.end(), 0.0f);
      for (int t = 0; t < ratio; ++t) {
        const float* k = hist.data() + (start + t) * dim;
        for (int d = 0; d < dim; ++d) pooled[d] += k[d];
      }
      for (int d = 0; d < dim; ++d) pooled[d] /= ratio;
      a.idx_k_norm.apply(pooled.data(), 1, bk.data());
      rope_half(bk.data(), dim, rot, cos_tbl + start * rot, sin_tbl + start * rot);
      float sc = 0.0f;
      for (int h = 0; h < a.idx_n_heads; ++h) {
        const float* qh = idx_q + h * dim;
        float dot = 0.0f;
        for (int d = 0; d < dim; ++d) dot += qh[d] * bk[d];
        sc += std::max(0.0f, dot);
      }
      scores[b] = sc / std::sqrt(static_cast<float>(dim));
    }
    const int topk = std::min(a.idx_topk, num_blocks);
    std::vector<int> order(num_blocks);
    std::iota(order.begin(), order.end(), 0);
    std::partial_sort(order.begin(), order.begin() + topk, order.end(),
                      [&](int x, int y) { return scores[x] > scores[y]; });
    picked.assign(order.begin(), order.begin() + topk);
  }
  std::vector<char> kept(kv_len, 0);
  for (int b : picked) {
    for (int t = 0; t < ratio; ++t) kept[b * ratio + t] = 1;
  }
  for (int t = num_blocks * ratio; t < kv_len; ++t) kept[t] = 1;
  for (int t = 0; t < kv_len; ++t) {
    if (kept[t]) selected.push_back(t);
  }
}

}  // namespace

// File-scope weight structures (kept out of Impl so free helpers can reference them).

struct Q4Hyper {
  LinearWeight down;    // [R, hcH]
  LinearWeight up;      // [hcH, R]
  LinearWeight write;   // [hc, hcH], optional
  bool has_write = true;
  std::vector<float> gain;  // [hcH], hc_norm zero-centred 1+w
};

struct Q4Gdn {
  LinearWeight qkv, z, b, a, out;
  std::vector<float> norm_gain;  // [dv] plain gain
  bool sigmoid_gate = false;
  Tensor conv_w;  // [conv_dim, kernel]
  std::vector<float> A_log, dt_bias, neg_expA;
  int num_k = 0, num_v = 0, dk = 0, dv = 0;
  int kernel = 0, kdim = 0, vdim = 0, conv_dim = 0;
  float qscale = 0.0f;
  int state_idx = -1;
};

struct Q4Layer {
  std::string type;
  Q4Hyper attn_hyper, mlp_hyper;
  Q4Gdn gdn;
  Q4Attn attn;
  // MoE.
  LinearWeight router;
  LinearWeight shared_gate_up, shared_down;
  std::vector<float> shared_gate_w;
  int E = 0, top_k = 0, I = 0, S = 0;
  std::vector<float> gu_stack;   // [E, 2I, H]
  std::vector<float> down_stack; // [E, H, I]
  std::unique_ptr<Q4Ple> ple;
};

// MTP 草稿头（对应 models/qwen4exp/mtp.py）：一层草稿 decoder + 两条投影分支
// + 末端收口 mixer。草稿层 QSA/indexed-attention 与主干同一套索引器 + GQA 算术，
// 草稿层单独一块 KV 池和一份独立索引器 key 历史。
struct Q4Mtp {
  LinearWeight fc_embedding;  // [H, H]，投影归一化后的 token 嵌入
  LinearWeight fc_hidden;      // [H, H]，按 H 分支投影 4 路残差流
  std::vector<float> pre_emb_gain;  // [H] plain RMSNorm 增益
  std::vector<float> pre_hid_gain;   // [hcH] 按 H 分组的 plain RMSNorm 增益
  Q4Hyper terminal;  // 末端收口，use_combine=False，没有写门
  Q4Layer layer;     // 草稿 decoder 层（QSA/indexed-attention 或 MoE）
  // MTP 自己的 QSA 索引器 key 历史：独立于主干 idx_state，不回写主干状态。
  std::vector<float> idx_hist;
  std::unique_ptr<PagedKVCache> kv;
  int seq_len = 0;
};

// Config

Qwen4ExpConfig Qwen4ExpConfig::from_json(const Json& tc) {
  Qwen4ExpConfig c;
  c.hidden_size = tc.get_int("hidden_size", 0);
  c.vocab_size = tc.get_int("vocab_size", 0);
  c.num_hidden_layers = tc.get_int("num_hidden_layers", 0);
  c.num_attention_heads = tc.get_int("num_attention_heads", 0);
  c.num_key_value_heads = tc.get_int("num_key_value_heads", 0);

  c.head_dim = tc.get_int("head_dim", 0);
  if (c.head_dim <= 0 && c.num_attention_heads > 0) {
    c.head_dim = c.hidden_size / c.num_attention_heads;
  }

  c.hidden_act = tc.get_string("hidden_act", "silu");
  c.max_position_embeddings = tc.get_int("max_position_embeddings", 32768);
  c.rms_norm_eps = tc.get_number("rms_norm_eps", 1e-6);
  c.tie_word_embeddings = tc.get_bool("tie_word_embeddings", false);
  c.attention_bias = tc.get_bool("attention_bias", false);

  c.linear_num_key_heads = tc.get_int("linear_num_key_heads", 0);
  c.linear_num_value_heads = tc.get_int("linear_num_value_heads", 0);
  c.linear_key_head_dim = tc.get_int("linear_key_head_dim", 0);
  c.linear_value_head_dim = tc.get_int("linear_value_head_dim", 0);
  c.linear_conv_kernel_dim = tc.get_int("linear_conv_kernel_dim", 4);

  c.moe_intermediate_size = tc.get_int("moe_intermediate_size", 0);
  c.shared_expert_intermediate_size = tc.get_int("shared_expert_intermediate_size", 0);
  c.num_experts_per_tok = tc.get_int("num_experts_per_tok", 0);
  c.num_experts = tc.get_int("num_experts", 0);
  c.norm_topk_prob = tc.get_bool("norm_topk_prob", true);

  c.hc_count = tc.get_int("hc_count", 4);
  c.hc_lowrank = tc.get_int("hc_lowrank", 0);

  // MTP 头：config.json 可能包在 "mtp" 子键里，也可能平铺在顶层。
  c.mtp_num_hidden_layers = tc.get_int("mtp_num_hidden_layers", 0);
  if (tc.contains("mtp") && tc["mtp"].is_object()) {
    const Json& mtp = tc["mtp"];
    c.mtp_num_hidden_layers = mtp.get_int("num_hidden_layers", c.mtp_num_hidden_layers);
    c.mtp_use_dedicated_embeddings = mtp.get_bool("mtp_use_dedicated_embeddings", false);
    if (mtp.contains("layer_types") && mtp["layer_types"].is_array()) {
      for (const Json& t : mtp["layer_types"].items()) {
        std::string s = t.as_string("");
        if (s == "full_attention") s = "indexed_attention";
        if (s != "linear_attention" && s != "indexed_attention") {
          throw std::runtime_error("Qwen4ExpConfig: unknown MTP layer type '" + s + "'");
        }
        c.mtp_layer_types.push_back(s);
      }
    }
  }
  c.mtp_use_dedicated_embeddings = tc.get_bool("mtp_use_dedicated_embeddings",
                                               c.mtp_use_dedicated_embeddings);
  if (c.mtp_layer_types.empty()) c.mtp_layer_types.push_back("indexed_attention");

  // eos 分段哨兵：可能是标量也可能是列表，哈希只认第一个。
  if (tc.contains("eos_token_id")) {
    const Json& eos = tc["eos_token_id"];
    if (eos.is_array()) {
      c.eos_token_id = eos.size() > 0 ? eos[0].as_int64(-1) : -1;
    } else {
      c.eos_token_id = eos.as_int64(-1);
    }
  }

  // PLE / n-gram 几何。
  c.ple_conv_kernel_size = tc.get_int("ple_conv_kernel_size", 4);
  c.ngram_size = tc.get_int("ngram_size", 3);
  c.heads_per_ngram = tc.get_int("heads_per_ngram", 8);
  c.ngram_vocab_size_base = tc.get_int("ngram_vocab_size_base", 10000000);
  c.make_ngram_vocab_size_divisible_by = tc.get_int("make_ngram_vocab_size_divisible_by", 512);
  c.seed = tc.get_int("seed", 1234);
  c.split_ngram_parts = tc.get_int("split_ngram_parts", 128);
  if (tc.contains("ple_layer_ids") && tc["ple_layer_ids"].is_array()) {
    std::set<int> seen;
    for (const Json& v : tc["ple_layer_ids"].items()) seen.insert(v.as_int());
    c.ple_layer_ids.assign(seen.begin(), seen.end());
  }
  c.ple_embed_dim = tc.get_int("ple_embed_dim", 0);

  // QSA 索引器：五字段全 0 关闭；全 >0 开启并校验；部分给出报错（不得半开半关）。
  c.indexer_n_heads = tc.get_int("indexer_n_heads", 0);
  c.indexer_kv_heads = tc.get_int("indexer_kv_heads", 0);
  c.indexer_head_dim = tc.get_int("indexer_head_dim", 0);
  c.indexer_budget = tc.get_int("indexer_budget", 0);
  c.indexer_compress_ratio = tc.get_int("indexer_compress_ratio", 0);
  const int qsa_set = static_cast<int>(c.indexer_n_heads > 0) +
                      static_cast<int>(c.indexer_kv_heads > 0) +
                      static_cast<int>(c.indexer_head_dim > 0) +
                      static_cast<int>(c.indexer_budget > 0) +
                      static_cast<int>(c.indexer_compress_ratio > 0);
  if (qsa_set == 0) {
    c.indexer_n_heads = c.indexer_kv_heads = c.indexer_head_dim = 0;
    c.indexer_budget = c.indexer_compress_ratio = 0;
    c.indexer_block_topk = 0;
  } else if (qsa_set != 5) {
    throw std::runtime_error(
        "Qwen4ExpConfig: QSA indexer fields are partially set "
        "(indexer_n_heads/kv_heads/head_dim/budget/compress_ratio must all be present or all absent)");
  } else {
    if (c.indexer_n_heads <= 0)
      throw std::runtime_error("Qwen4ExpConfig: indexer_n_heads must be > 0");
    if (c.indexer_head_dim <= 0)
      throw std::runtime_error("Qwen4ExpConfig: indexer_head_dim must be > 0");
    if (c.indexer_budget <= 0 || c.indexer_compress_ratio <= 0)
      throw std::runtime_error("Qwen4ExpConfig: indexer_budget/compress_ratio must be > 0");
    if (c.indexer_kv_heads != 1)
      throw std::runtime_error("Qwen4ExpConfig: QSA indexer_kv_heads must be 1");
    if (c.indexer_budget % c.indexer_compress_ratio != 0)
      throw std::runtime_error("Qwen4ExpConfig: indexer_budget must be divisible by compress_ratio");
    c.indexer_block_topk = c.indexer_budget / c.indexer_compress_ratio;
  }

  c.output_gate_type = tc.get_string("output_gate_type", "");

  Json rope;
  if (tc.contains("rope_parameters") && tc["rope_parameters"].is_object()) {
    rope = tc["rope_parameters"];
  } else if (tc.contains("rope_scaling") && tc["rope_scaling"].is_object()) {
    rope = tc["rope_scaling"];
  } else {
    rope = tc;
  }
  c.rope_theta = rope.get_number("rope_theta", 10000.0);
  c.partial_rotary_factor = rope.get_number("partial_rotary_factor", 1.0);
  c.rotary_dim = static_cast<int>(static_cast<double>(c.head_dim) * c.partial_rotary_factor);
  c.rope_type = rope.get_string("rope_type", "default");
  c.mrope_interleaved = rope.get_bool("mrope_interleaved", false);
  if (rope.contains("mrope_section") && rope["mrope_section"].is_array()) {
    for (const Json& v : rope["mrope_section"].items()) {
      c.mrope_section.push_back(v.as_int64());
    }
  }
  if (tc.contains("mrope_section") && tc["mrope_section"].is_array()) {
    c.mrope_section.clear();
    for (const Json& v : tc["mrope_section"].items()) {
      c.mrope_section.push_back(v.as_int64());
    }
  }

  // 视觉塔几何（文本侧只读注入所需字段）。
  if (tc.contains("vision_config") && tc["vision_config"].is_object()) {
    const Json& vc = tc["vision_config"];
    c.vision.present = true;
    c.vision.depth = vc.get_int("depth", 0);
    c.vision.hidden_size = vc.get_int("hidden_size", 0);
    c.vision.intermediate_size = vc.get_int("intermediate_size", 0);
    c.vision.num_heads = vc.get_int("num_heads", vc.get_int("num_attention_heads", 0));
    c.vision.in_channels = vc.get_int("in_channels", 3);
    c.vision.patch_size = vc.get_int("patch_size", 16);
    c.vision.spatial_merge_size = vc.get_int("spatial_merge_size", 2);
    c.vision.temporal_patch_size = vc.get_int("temporal_patch_size", 2);
    c.vision.out_hidden_size = vc.get_int("out_hidden_size", 0);
    c.vision.num_position_embeddings = vc.get_int("num_position_embeddings", 0);
    c.vision.layer_norm_eps = static_cast<float>(vc.get_number("layer_norm_eps", 1e-6));
    {
      Json vr = vc;
      if (vc.contains("rope_parameters") && vc["rope_parameters"].is_object())
        vr = vc["rope_parameters"];
      else if (vc.contains("rope_scaling") && vc["rope_scaling"].is_object())
        vr = vc["rope_scaling"];
      c.vision.rope_theta = vr.get_number("rope_theta", 10000.0);
      c.vision.rope_type = vr.get_string("rope_type", "axial");
    }
  }
  c.image_token_id = tc.get_int("image_token_id", c.image_token_id);
  c.video_token_id = tc.get_int("video_token_id", c.video_token_id);
  c.vision_start_token_id = tc.get_int("vision_start_token_id", c.vision_start_token_id);
  c.vision_end_token_id = tc.get_int("vision_end_token_id", c.vision_end_token_id);

  // Layer types: explicit list wins; otherwise derive by interval.
  if (tc.contains("layer_types") && tc["layer_types"].is_array()) {
    for (const Json& t : tc["layer_types"].items()) {
      std::string s = t.as_string("");
      if (s == "full_attention") s = "indexed_attention";
      if (s != "linear_attention" && s != "indexed_attention") {
        throw std::runtime_error("Qwen4ExpConfig: unknown layer type '" + s + "'");
      }
      c.layer_types.push_back(s);
    }
  } else {
    c.full_attention_interval = tc.get_int("full_attention_interval", 4);
    for (int i = 0; i < c.num_hidden_layers; ++i) {
      const bool full = ((i + 1) % c.full_attention_interval) == 0;
      c.layer_types.push_back(full ? "indexed_attention" : "linear_attention");
    }
  }
  if (static_cast<int>(c.layer_types.size()) != c.num_hidden_layers) {
    throw std::runtime_error("Qwen4ExpConfig: layer_types length mismatch");
  }

  // Derived geometry.
  c.hc_hidden_size = c.hc_count * c.hidden_size;
  c.q_dim = c.num_attention_heads * c.head_dim;
  c.kv_dim = c.num_key_value_heads * c.head_dim;
  c.key_dim = c.linear_num_key_heads * c.linear_key_head_dim;
  c.value_dim = c.linear_num_value_heads * c.linear_value_head_dim;
  c.conv_dim = 2 * c.key_dim + c.value_dim;
  c.head_rep = (c.linear_num_value_heads > 0 && c.linear_num_key_heads > 0)
                   ? c.linear_num_value_heads / c.linear_num_key_heads
                   : 1;

  // PLE 派生几何。
  if (c.ple_embed_dim <= 0) c.ple_embed_dim = c.hidden_size;
  c.ngram_heads = (c.ngram_size - 1) * c.heads_per_ngram;
  c.ple_conv_dilation = c.ngram_size;
  c.ple_conv_state_len = (c.ple_conv_kernel_size - 1) * c.ple_conv_dilation;
  if (c.ngram_heads > 0) c.ngram_head_dim = c.ple_embed_dim / c.ngram_heads;

  return c;
}

// Internal state

struct Qwen4Exp::Impl {
  Qwen4ExpConfig cfg;
  std::string model_dir;
  int max_seq = 0;
  int rows = 1;

  TiedEmbedding embed;
  TiedEmbedding lm_head;
  bool head_tied = false;

  std::vector<Q4Layer> layers;
  Q4Hyper terminal;  // collapse mixer, no write gate.

  std::unique_ptr<Q4Mtp> mtp;  // MTP 草稿头；nullptr 表示 checkpoint 无 mtp.* 权重

  // 视觉塔：权重与配置在加载时保留，惰性建塔（对齐 Python ``enable_vision``）。
  bool has_vision = false;
  q4exp::VisionConfig vision_cfg;
  WeightStore vision_weights;
  std::unique_ptr<q4exp::VisionTower> tower;
  bool vision_device_enabled = false;

  struct LinearState {
    std::vector<float> conv;      // [conv_dim, kernel-1]
    std::vector<float> recurrent; // [num_v, dk, dv]
  };
  std::vector<LinearState> linear_states;
  int n_linear = 0;

  // CPU PLE 状态：[row][PLE 层序号]，与 layers 中带 ple 的层一一对应。
  std::vector<std::vector<Q4PleRow>> ple_state;

  // CPU QSA 索引器原始 key 历史：[row][索引器层序号]，未旋转、未归一化。
  std::vector<std::vector<std::vector<float>>> idx_state;

  std::unique_ptr<PagedKVCache> kv;
  std::vector<int> full_pool_of_layer;

  std::vector<float> cos_table, sin_table;  // [max_seq, rotary_dim]
  std::vector<float> inv_freq;  // [half] mRoPE 共享频率轴
  bool paging_enabled = false;

  // Fast q4pack mode (single-card BI-V100 CoreX)
  bool is_q4pack = false;
  std::vector<uint8_t> dense_blob;     // holds dense.bin (~3.3 GB)
  std::vector<uint8_t> dense_w4_blob;  // optional direct BF16->W4G128 dense_w4.bin (~1.15 GB)
  Qwen4DeviceSpec dev_spec;
  std::unique_ptr<Qwen4DeviceRunner> dev_runner;
  bool dev_runner_tried = false;

  // Host PLE n-gram table, either file-backed or fully loaded at startup.
  struct PleShard {
    std::string file;
    int64_t offset = 0;
    int64_t bytes = 0;
    int64_t rows = 0;
    int64_t dim = 0;
    int64_t row_start = 0;
    std::unique_ptr<uint16_t[]> storage;
    const uint16_t* data = nullptr;
#if defined(__linux__) || defined(__APPLE__)
    int fd = -1;
    void* map_base = nullptr;
    size_t map_len = 0;
#endif
  };
  struct PleState {
    bool enabled = false;
    int layer_idx = -1;
    int64_t eos_token_id = 0;
    int ngram_size = 3;
    int heads_per_ngram = 8;
    int ngram_heads = 16;
    int context_len = 2;
    int ple_dim = 0;
    int row_dim = 0;
    std::vector<int64_t> multipliers;
    std::vector<int64_t> head_offsets;
    std::vector<int64_t> head_vocab_sizes;
    std::vector<PleShard> shards;
    std::vector<std::vector<int64_t>> contexts;  // [rows][context_len]
    std::vector<uint16_t> gather_buf;
    bool preloaded = false;

    void preload_shards() {
      // Allocate outside OpenMP so allocation failure propagates to the loader.
      // The worker reading a shard also first-touches its pages.
      for (auto& s : shards) {
        s.storage.reset(new uint16_t[s.bytes / sizeof(uint16_t)]);
      }
#ifdef _OPENMP
#pragma omp parallel for num_threads(std::min(16, omp_get_max_threads())) schedule(dynamic)
#endif
      for (int i = 0; i < static_cast<int>(shards.size()); ++i) {
        auto& s = shards[i];
        std::ifstream file(s.file, std::ios::binary);
        if (file.seekg(s.offset) &&
            file.read(reinterpret_cast<char*>(s.storage.get()), s.bytes)) {
          s.data = s.storage.get();
        }
      }
      for (const auto& s : shards) {
        if (!s.data) throw std::runtime_error("Qwen4Exp PLE: short read on " + s.file);
      }
    }

    ~PleState() {
#if defined(__linux__) || defined(__APPLE__)
      for (auto& s : shards) {
        if (s.map_base && s.map_base != MAP_FAILED) munmap(s.map_base, s.map_len);
        if (s.fd >= 0) close(s.fd);
      }
#endif
    }

    const uint16_t* lookup_row(int64_t global_row) const {
      if (shards.empty()) return nullptr;
      auto it = std::upper_bound(
          shards.begin(), shards.end(), global_row,
          [](int64_t r, const PleShard& s) { return r < s.row_start; });
      if (it == shards.begin()) return nullptr;
      --it;
      if (global_row >= it->row_start && global_row < it->row_start + it->rows) {
        if (it->data) return it->data + (global_row - it->row_start) * it->dim;
      }
      return nullptr;
    }

    // Gather [T, ple_dim] BF16 for a token chunk, updating per-row context.
    const uint16_t* gather(int row, const std::vector<int>& tokens) {
      if (!enabled) return nullptr;
      const int T = static_cast<int>(tokens.size());
      auto& ctx = contexts[row];
      if (static_cast<int>(ctx.size()) != context_len) ctx.assign(context_len, eos_token_id);

      std::vector<int64_t> hist;
      hist.reserve(context_len + T);
      for (int64_t v : ctx) hist.push_back(v);
      for (int t : tokens) hist.push_back(static_cast<int64_t>(t));

      const int L = static_cast<int>(hist.size());
      // Exact shift_right_ignore_eos matching models/qwen4exp/ngram.py
      std::vector<int64_t> seg_start(L, 0);
      int64_t last_eos = -1;
      for (int i = 0; i < L; ++i) {
        seg_start[i] = last_eos + 1;
        if (hist[i] == eos_token_id) last_eos = i;
      }

      gather_buf.assign(static_cast<size_t>(T) * ple_dim, 0);
      // Compute addresses before touching the mapped pages. Even a single
      // decode token can generate 16 independent network reads.
      std::vector<const uint16_t*> sources(static_cast<size_t>(T) * ngram_heads);
      for (int t = 0; t < T; ++t) {
        const int i = context_len + t;
        const int64_t pos_in_seg = i - seg_start[i];
        int64_t shifted[8] = {0};
        for (int sh = 0; sh < ngram_size; ++sh) {
          shifted[sh] = (pos_in_seg >= sh && i - sh >= 0) ? hist[i - sh] : eos_token_id;
        }
        for (int ng = 2; ng <= ngram_size; ++ng) {
          int64_t mixed = shifted[0] * multipliers[0];
          for (int p = 1; p < ng; ++p) mixed ^= (shifted[p] * multipliers[p]);
          const int h0 = (ng - 2) * heads_per_ngram;
          for (int k = 0; k < heads_per_ngram; ++k) {
            const int h = h0 + k;
            const int64_t vsize = head_vocab_sizes[h];
            int64_t rem = mixed % vsize;
            if (rem < 0) rem += vsize;
            const int64_t grow = rem + head_offsets[h];
            sources[static_cast<size_t>(t) * ngram_heads + h] = lookup_row(grow);
          }
        }
      }
#ifdef _OPENMP
      const int threads = std::min(omp_get_max_threads(), T < 8 ? ngram_heads : T);
#pragma omp parallel for if ((!preloaded || T >= 8) && threads > 1) num_threads(threads) schedule(static)
#endif
      for (int i = 0; i < T * ngram_heads; ++i) {
        if (sources[i]) {
          std::memcpy(gather_buf.data() + static_cast<size_t>(i) * row_dim, sources[i],
                      static_cast<size_t>(row_dim) * sizeof(uint16_t));
        }
      }
      // Update context to last context_len tokens.
      for (int k = 0; k < context_len; ++k) {
        ctx[k] = hist[L - context_len + k];
      }
      return gather_buf.data();
    }

    void reset_row(int row) {
      if (row >= 0 && row < static_cast<int>(contexts.size())) {
        contexts[row].assign(context_len, eos_token_id);
      }
    }
  };
  PleState ple;

  void load_q4pack(const std::string& dir, const Qwen4ExpConfig& c) {
    is_q4pack = true;
    cfg = c;
    model_dir = dir;
    Json m = Json::parse_file(dir + "/manifest.json");
    if (m.get_string("format", "") != "coffin-qwen4-q4pack-v1") {
      throw std::runtime_error("Qwen4Exp: unsupported q4pack format in " + dir);
    }
    const Json& tensors = m["tensors"];

    // Load dense.bin in one sequential read (~3.3 GB).
    const std::string dense_path = dir + "/dense.bin";
    std::ifstream in(dense_path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("Qwen4Exp: cannot open " + dense_path);
    const size_t dsz = static_cast<size_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    dense_blob.resize(dsz);
    if (!in.read(reinterpret_cast<char*>(dense_blob.data()), static_cast<std::streamsize>(dsz))) {
      throw std::runtime_error("Qwen4Exp: short read on " + dense_path);
    }

    // Optional direct BF16->W4G128 dense weights (eliminates BF16->INT8->W4 double quantization!)
    bool has_direct_w4 = false;
    Json dw4_tensors;
    const std::string dw4_manifest_path = dir + "/dense_w4_manifest.json";
    const std::string dw4_bin_path = dir + "/dense_w4.bin";
    const char* dw4_env = std::getenv("COFFIN_CX_Q4_DENSE_W4_DIRECT");
    const bool want_direct_w4 = !(dw4_env && (*dw4_env == '0' || *dw4_env == 'f' || *dw4_env == 'F'));
    if (want_direct_w4 && std::filesystem::exists(dw4_manifest_path) &&
        std::filesystem::exists(dw4_bin_path)) {
      Json dm = Json::parse_file(dw4_manifest_path);
      if (dm.get_string("format", "") == "coffin-qwen4-dense-w4-v1") {
        std::ifstream win(dw4_bin_path, std::ios::binary | std::ios::ate);
        if (win) {
          const size_t wsz = static_cast<size_t>(win.tellg());
          win.seekg(0, std::ios::beg);
          dense_w4_blob.resize(wsz);
          if (win.read(reinterpret_cast<char*>(dense_w4_blob.data()), static_cast<std::streamsize>(wsz))) {
            dw4_tensors = dm["tensors"];
            has_direct_w4 = true;
          }
        }
      }
    }

    auto ptr_of = [&](const std::string& name) -> const void* {
      const Json& e = tensors[name];
      const size_t off = static_cast<size_t>(e["offset"].as_int64());
      return dense_blob.data() + off;
    };
    auto f32_of = [&](const std::string& name) -> const float* {
      return static_cast<const float*>(ptr_of(name));
    };
    auto lin_of = [&](const std::string& name) -> Qwen4LinearRef {
      Qwen4LinearRef r;
      const Json& qe = tensors[name + ".q"];
      r.q = static_cast<const int8_t*>(ptr_of(name + ".q"));
      r.s = f32_of(name + ".s");
      r.n = qe["shape"][0].as_int64();
      r.k = qe["shape"][1].as_int64();
      if (has_direct_w4 && dw4_tensors.contains(name + ".w4") && dw4_tensors.contains(name + ".gs")) {
        r.w4 = reinterpret_cast<const uint32_t*>(
            dense_w4_blob.data() + static_cast<size_t>(dw4_tensors[name + ".w4"]["offset"].as_int64()));
        r.w4_gs = reinterpret_cast<const uint16_t*>(
            dense_w4_blob.data() + static_cast<size_t>(dw4_tensors[name + ".gs"]["offset"].as_int64()));
      }
      return r;
    };
    auto hc_of = [&](const std::string& prefix, bool has_write) -> Qwen4HyperRef {
      Qwen4HyperRef h;
      h.gain = f32_of(prefix + "gain");
      h.down = lin_of(prefix + "down");
      h.up = lin_of(prefix + "up");
      h.has_write = has_write;
      if (has_write) h.write = f32_of(prefix + "write");
      return h;
    };

    dev_spec.hidden = c.hidden_size;
    dev_spec.vocab = c.vocab_size;
    dev_spec.num_layers = c.num_hidden_layers;
    dev_spec.hc_count = c.hc_count;
    dev_spec.hc_lowrank = c.hc_lowrank;
    dev_spec.nh = c.num_attention_heads;
    dev_spec.nkv = c.num_key_value_heads;
    dev_spec.hd = c.head_dim;
    dev_spec.rotary_dim = c.rotary_dim;
    dev_spec.rms_eps = c.rms_norm_eps;
    dev_spec.attn_scale = 1.0f / std::sqrt(static_cast<float>(c.head_dim));
    dev_spec.embed_bf16 = static_cast<const uint16_t*>(ptr_of("embed_tokens"));
    dev_spec.lm_head = lin_of("lm_head");
    dev_spec.terminal = hc_of("terminal.", false);
    dev_spec.experts_w4_path = dir + "/experts_w4.bin";
    dev_spec.experts_gu_w4_off.resize(c.num_hidden_layers);
    dev_spec.experts_gu_gs_off.resize(c.num_hidden_layers);
    dev_spec.experts_dn_w4_off.resize(c.num_hidden_layers);
    dev_spec.experts_dn_gs_off.resize(c.num_hidden_layers);

    int full_idx = 0, lin_idx = 0;
    full_pool_of_layer.clear();
    dev_spec.layers.resize(c.num_hidden_layers);
    for (int li = 0; li < c.num_hidden_layers; ++li) {
      const std::string p = "l" + std::to_string(li) + ".";
      Qwen4DeviceLayer& dl = dev_spec.layers[li];
      dl.is_linear = (c.layer_types[li] == "linear_attention");
      dl.attn_hc = hc_of(p + "ahc.", true);
      dl.mlp_hc = hc_of(p + "mhc.", true);
      if (dl.is_linear) {
        dl.qkvzb_a = lin_of(p + "qkvzb_a");
        dl.lin_out = lin_of(p + "lin_out");
        dl.lin_norm = f32_of(p + "lin_norm");
        dl.conv_w = f32_of(p + "conv_w");
        dl.neg_expA = f32_of(p + "neg_expA");
        dl.dt_bias = f32_of(p + "dt_bias");
        dl.num_k = c.linear_num_key_heads;
        dl.num_v = c.linear_num_value_heads;
        dl.dk = c.linear_key_head_dim;
        dl.dv = c.linear_value_head_dim;
        dl.kernel = c.linear_conv_kernel_dim;
        dl.kdim = c.key_dim;
        dl.vdim = c.value_dim;
        dl.conv_dim = c.conv_dim;
        dl.qscale = 1.0f / std::sqrt(static_cast<float>(dl.dk));
        dl.sigmoid_gate = ((c.output_gate_type.empty() ? c.hidden_act : c.output_gate_type) == "sigmoid");
        dl.state_idx = lin_idx++;
        dl.pool_idx = -1;
        full_pool_of_layer.push_back(-1);
      } else {
        dl.qkv = lin_of(p + "qkv");
        dl.o_proj = lin_of(p + "o_proj");
        dl.q_norm = f32_of(p + "q_norm");
        dl.k_norm = f32_of(p + "k_norm");
        dl.pool_idx = full_idx++;
        dl.state_idx = -1;
        full_pool_of_layer.push_back(dl.pool_idx);
      }
      dl.router = f32_of(p + "router");
      dl.shared_gu = lin_of(p + "shared_gu");
      dl.shared_down = lin_of(p + "shared_down");
      dl.shared_gate = f32_of(p + "shared_gate");
      dl.E = c.num_experts;
      dl.top_k = c.num_experts_per_tok;
      dl.I = c.moe_intermediate_size;
      dl.S = c.shared_expert_intermediate_size;
      dl.norm_topk_prob = c.norm_topk_prob;
      dev_spec.experts_gu_w4_off[li] = tensors[p + "exp.gu_w4"]["offset"].as_int64();
      dev_spec.experts_gu_gs_off[li] = tensors[p + "exp.gu_gs"]["offset"].as_int64();
      dev_spec.experts_dn_w4_off[li] = tensors[p + "exp.dn_w4"]["offset"].as_int64();
      dev_spec.experts_dn_gs_off[li] = tensors[p + "exp.dn_gs"]["offset"].as_int64();
    }
    n_linear = lin_idx;
    dev_spec.n_linear = lin_idx;
    dev_spec.n_full = full_idx;

    // PLE metadata and host shards
    if (m.contains("ple") && m["ple"].is_object() && m["ple"].contains("layer_idx")) {
      const Json& pj = m["ple"];
      const int pli = pj["layer_idx"].as_int();
      const std::string pp = "l" + std::to_string(pli) + ".ple.";
      ple.enabled = true;
      ple.layer_idx = pli;
      ple.eos_token_id = pj["eos_token_id"].as_int64();
      ple.ngram_size = pj["ngram_size"].as_int();
      ple.heads_per_ngram = pj["heads_per_ngram"].as_int();
      ple.ple_dim = pj["ple_embed_dim"].as_int();
      ple.row_dim = pj["dim"].as_int();
      for (const Json& v : pj["layer_multipliers"].items()) ple.multipliers.push_back(v.as_int64());
      for (const Json& v : pj["head_offsets"].items()) ple.head_offsets.push_back(v.as_int64());
      for (const Json& v : pj["head_vocab_sizes"].items()) ple.head_vocab_sizes.push_back(v.as_int64());
      if (ple.ngram_size < 2 || ple.ngram_size > 8 || ple.heads_per_ngram <= 0 ||
          ple.row_dim <= 0 || ple.ple_dim <= 0 || ple.ple_dim % ple.row_dim ||
          ple.ple_dim / ple.row_dim != (ple.ngram_size - 1LL) * ple.heads_per_ngram) {
        throw std::runtime_error("Qwen4Exp PLE: invalid n-gram geometry");
      }
      ple.context_len = ple.ngram_size - 1;
      ple.ngram_heads = ple.context_len * ple.heads_per_ngram;
      if (ple.multipliers.size() < static_cast<size_t>(ple.ngram_size) ||
          ple.head_offsets.size() != static_cast<size_t>(ple.ngram_heads) ||
          ple.head_vocab_sizes.size() != static_cast<size_t>(ple.ngram_heads) ||
          std::any_of(ple.head_vocab_sizes.begin(), ple.head_vocab_sizes.end(),
                      [](int64_t n) { return n <= 0; })) {
        throw std::runtime_error("Qwen4Exp PLE: invalid head metadata");
      }
      const char* preload = std::getenv("COFFIN_CX_Q4_PLE_PRELOAD");
      ple.preloaded = preload && *preload == '1';
      for (const Json& sj : pj["shards"].items()) {
        PleShard s;
        s.file = sj["file"].as_string();
        s.offset = sj["offset"].as_int64();
        s.bytes = sj["bytes"].as_int64();
        s.rows = sj["rows"].as_int64();
        s.dim = sj["dim"].as_int64();
        s.row_start = sj["row_start"].as_int64();
        if (s.dim != ple.row_dim || s.offset < 0 || s.bytes <= 0 ||
            s.bytes % (2 * s.dim) != 0 || s.bytes / (2 * s.dim) != s.rows) {
          throw std::runtime_error("Qwen4Exp PLE: invalid shard geometry in " + s.file);
        }
        if (ple.preloaded) {
          ple.shards.push_back(std::move(s));
          continue;
        }
#if defined(__linux__) || defined(__APPLE__)
        s.fd = open(s.file.c_str(), O_RDONLY);
        if (s.fd < 0) throw std::runtime_error("Qwen4Exp PLE: cannot open shard " + s.file);
        const size_t page = static_cast<size_t>(sysconf(_SC_PAGESIZE));
        const size_t map_off = (static_cast<size_t>(s.offset) / page) * page;
        const size_t delta = static_cast<size_t>(s.offset) - map_off;
        s.map_len = delta + static_cast<size_t>(s.bytes);
        s.map_base = mmap(nullptr, s.map_len, PROT_READ, MAP_SHARED, s.fd, static_cast<off_t>(map_off));
        if (s.map_base == MAP_FAILED) {
          close(s.fd);
          s.fd = -1;
          throw std::runtime_error("Qwen4Exp PLE: mmap failed for " + s.file);
        }
#ifdef __linux__
        // Hash lookups have no spatial locality. Avoid large NFS read-around.
        madvise(s.map_base, s.map_len, MADV_RANDOM);
#endif
        s.data = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(s.map_base) + delta);
#endif
        ple.shards.push_back(std::move(s));
      }
      if (ple.preloaded) ple.preload_shards();
      dev_spec.ple.enabled = true;
      dev_spec.ple.layer_idx = pli;
      dev_spec.ple.key_proj = lin_of(pp + "key_proj");
      dev_spec.ple.value_proj = lin_of(pp + "value_proj");
      dev_spec.ple.norm_key = f32_of(pp + "norm_key");
      dev_spec.ple.norm_query = f32_of(pp + "norm_query");
      dev_spec.ple.norm_conv = f32_of(pp + "norm_conv");
      dev_spec.ple.conv_w = f32_of(pp + "conv_w");
      dev_spec.ple.ple_dim = ple.ple_dim;
      dev_spec.ple.conv_kernel = pj["conv_kernel_size"].as_int();
      dev_spec.ple.conv_dilation = pj["conv_dilation"].as_int();
    }

    // 视觉塔权重（q4pack 可选打包 model.visual.* -> visual.* F32 张量）。
    if (c.vision.present && tensors.contains("visual.patch_w")) {
      vision_cfg = vision_config_from_cfg(c.vision);
      has_vision = true;
      const q4exp::VisionConfig& vc = vision_cfg;
      Qwen4VisionSpec& vs = dev_spec.vision;
      vs.enabled = true;
      vs.depth = vc.depth;
      vs.hidden = vc.hidden_size;
      vs.intermediate = vc.intermediate_size;
      vs.num_heads = vc.num_heads;
      vs.head_dim = vc.head_dim;
      vs.in_channels = vc.in_channels;
      vs.patch_size = vc.patch_size;
      vs.temporal_patch_size = vc.temporal_patch_size;
      vs.spatial_merge_size = vc.spatial_merge_size;
      vs.merge_unit = vc.merge_unit;
      vs.patch_dim = vc.patch_dim;
      vs.num_position_embeddings = vc.num_position_embeddings;
      vs.num_grid_per_side = vc.num_grid_per_side;
      vs.out_hidden_size = vc.out_hidden_size;
      vs.layer_norm_eps = vc.layer_norm_eps;
      vs.rope_theta = vc.rope_theta;
      vs.patch_w = f32_of("visual.patch_w");
      vs.patch_b = f32_of("visual.patch_b");
      vs.pos_embed = f32_of("visual.pos_embed");
      vs.layers.resize(vc.depth);
      for (int i = 0; i < vc.depth; ++i) {
        const std::string p = "visual.l" + std::to_string(i) + ".";
        Qwen4VisionLayerWeights& lw = vs.layers[i];
        lw.n1w = f32_of(p + "n1w");
        lw.n1b = f32_of(p + "n1b");
        lw.n2w = f32_of(p + "n2w");
        lw.n2b = f32_of(p + "n2b");
        lw.qkv_w = f32_of(p + "qkv_w");
        lw.qkv_b = f32_of(p + "qkv_b");
        lw.proj_w = f32_of(p + "proj_w");
        lw.proj_b = f32_of(p + "proj_b");
        lw.fc1_w = f32_of(p + "fc1_w");
        lw.fc1_b = f32_of(p + "fc1_b");
        lw.fc2_w = f32_of(p + "fc2_w");
        lw.fc2_b = f32_of(p + "fc2_b");
      }
      vs.mnorm_w = f32_of("visual.mnorm_w");
      vs.mnorm_b = f32_of("visual.mnorm_b");
      vs.mfc1_w = f32_of("visual.mfc1_w");
      vs.mfc1_b = f32_of("visual.mfc1_b");
      vs.mfc2_w = f32_of("visual.mfc2_w");
      vs.mfc2_b = f32_of("visual.mfc2_b");
    }
  }
};

namespace {

Q4Hyper build_hyper(const WeightStore& ws, const std::string& prefix, int hc, int H,
                    int R, bool has_write) {
  Q4Hyper h;
  h.has_write = has_write;
  Tensor nw = wt(ws, prefix + "hc_norm.weight");
  h.gain.resize(nw.numel());
  const float* w = nw.f32();
  for (size_t i = 0; i < h.gain.size(); ++i) h.gain[i] = 1.0f + w[i];
  h.down = lw(ws, prefix + "input_mix_weight_down.weight");
  h.up = lw(ws, prefix + "input_mix_weight_up.weight");
  if (has_write) h.write = lw(ws, prefix + "block_inject_weight.weight");
  return h;
}

// Read gate: collapse hc streams to one mixed vector.
//   x [hcH] -> mixed [H]; xn [hcH] = normed stream; hyper_base [hcH] = un-normalized
//   residual stream (x_d) used as the apply_injection write-back base; inject [hc].
void hyper_read(const Q4Hyper& h, const float* x, int hc, int H, int R,
                std::vector<float>& xn, std::vector<float>& mixed,
                std::vector<float>& inject, std::vector<float>& hyper_base) {
  xn.assign(static_cast<size_t>(hc) * H, 0.0f);
  grouped_rms_zero(x, hc, H, h.gain.data(), kRmsEps, xn.data());
  hyper_base.assign(x, x + static_cast<size_t>(hc) * H);

  std::vector<float> low(R);
  h.down.project(xn.data(), 1, low.data());
  for (int j = 0; j < R; ++j) low[j] = siluf(low[j] / static_cast<float>(hc));

  std::vector<float> up(hc * H);
  h.up.project(low.data(), 1, up.data());
  for (int i = 0; i < hc * H; ++i) up[i] = sigmoidf(up[i]);

  mixed.assign(H, 0.0f);
  for (int c = 0; c < hc; ++c) {
    const float* xc = xn.data() + c * H;
    const float* uc = up.data() + c * H;
    for (int d = 0; d < H; ++d) mixed[d] += uc[d] * xc[d];
  }
  const float inv_hc = 1.0f / static_cast<float>(hc);
  for (int d = 0; d < H; ++d) mixed[d] *= inv_hc;

  inject.assign(hc, 1.0f);
  if (h.has_write) {
    std::vector<float> w(hc);
    h.write.project(xn.data(), 1, w.data());
    for (int c = 0; c < hc; ++c) inject[c] = 2.0f * sigmoidf(w[c] / static_cast<float>(hc));
  }
}

// Write-back: out[c,d] = hyper[c,d] + inject[c] * h[d].
void apply_injection(const float* h, const float* hyper, const float* inject, int hc,
                     int H, float* out) {
  for (int c = 0; c < hc; ++c) {
    const float ic = inject[c];
    const float* hp = hyper + c * H;
    float* op = out + c * H;
    for (int d = 0; d < H; ++d) op[d] = hp[d] + ic * h[d];
  }
}

// 稀疏 MoE 前向（路由专家 + 共享专家），主干层与 MTP 草稿层共用这一段算术。
void q4_moe(const Q4Layer& l, const float* mixed, int H, bool norm_topk,
            std::vector<float>& routed) {
  routed.assign(H, 0.0f);
  std::vector<float> rlogits(l.E);
  l.router.project(mixed, 1, rlogits.data());
  const float mx = *std::max_element(rlogits.begin(), rlogits.end());
  std::vector<float> probs(l.E);
  float psum = 0.0f;
  for (int e = 0; e < l.E; ++e) {
    probs[e] = std::exp(rlogits[e] - mx);
    psum += probs[e];
  }
  for (int e = 0; e < l.E; ++e) probs[e] /= psum;

  std::vector<int> order(l.E);
  std::iota(order.begin(), order.end(), 0);
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return probs[a] > probs[b] || (probs[a] == probs[b] && a < b);
  });
  std::vector<int> sel(l.top_k);
  std::vector<float> wgt(l.top_k);
  float wsum = 0.0f;
  for (int j = 0; j < l.top_k; ++j) {
    sel[j] = order[j];
    wgt[j] = probs[order[j]];
    wsum += wgt[j];
  }
  if (norm_topk) {
    for (int j = 0; j < l.top_k; ++j) wgt[j] /= wsum;
  }

  // Shared expert.
  std::vector<float> sgu(2 * l.S);
  l.shared_gate_up.project(mixed, 1, sgu.data());
  silu_mul(sgu.data(), sgu.data() + l.S, l.S, sgu.data() + l.S);
  std::vector<float> shared_out(H);
  l.shared_down.project(sgu.data() + l.S, 1, shared_out.data());
  float gbias = 0.0f;
  for (int d = 0; d < H; ++d) gbias += mixed[d] * l.shared_gate_w[d];
  const float gate_scalar = sigmoidf(gbias);
  for (int d = 0; d < H; ++d) shared_out[d] *= gate_scalar;

  // Routed experts.
  std::vector<float> gu(2 * l.I), dh(H);
  for (int j = 0; j < l.top_k; ++j) {
    const int e = sel[j];
    const float* gu_base = l.gu_stack.data() + static_cast<size_t>(e) * 2 * l.I * H;
    proj_slice(gu_base, 2 * l.I, H, mixed, gu.data());
    silu_mul(gu.data(), gu.data() + l.I, l.I, gu.data() + l.I);
    const float* dn_base = l.down_stack.data() + static_cast<size_t>(e) * H * l.I;
    proj_slice(dn_base, H, l.I, gu.data() + l.I, dh.data());
    for (int d = 0; d < H; ++d) routed[d] += wgt[j] * dh[d];
  }
  for (int d = 0; d < H; ++d) routed[d] += shared_out[d];
}

}  // namespace

// Build

void Qwen4Exp::build(Impl& im, const Qwen4ExpConfig& cfg, WeightStore weights,
                     const std::string& model_dir, int max_seq, int rows) {
  im.cfg = cfg;
  im.model_dir = model_dir;
  im.max_seq = max_seq;
  im.rows = std::max(1, rows);

  // 保留视觉塔权重与配置；建塔推迟到第一次 ``image_embeds`` 调用。
  if (cfg.vision.present) {
    im.vision_cfg = vision_config_from_cfg(cfg.vision);
    im.has_vision = true;
    for (const std::string& k : weights.keys()) {
      if (k.rfind("model.visual.", 0) != 0) continue;
      if (weights.is_quantized(k)) {
        if (const QWeight* q = weights.find_quant(k)) im.vision_weights.put_quant(k, *q);
      } else {
        im.vision_weights.put_dense(k, weights.take_dense(k));
      }
    }
    weights.erase_prefix("model.visual.");
  }

  im.embed = TiedEmbedding::from_store(weights, resolve_key(weights, "model.embed_tokens.weight"));
  const bool has_head = weights.has("lm_head.weight");
  if (has_head && !cfg.tie_word_embeddings) {
    im.lm_head = TiedEmbedding::from_store(weights, "lm_head.weight");
    im.head_tied = false;
  } else {
    im.lm_head = im.embed;
    im.head_tied = true;
  }

  const int H = cfg.hidden_size;
  const int hc = cfg.hc_count;
  const int R = cfg.hc_lowrank;

  // Terminal collapse mixer: use_combine=False, no write gate.
  im.terminal = build_hyper(weights, "model.hyper_connection_mixer.", hc, H, R, false);

  int full_idx = 0;
  int lin_idx = 0;
  for (int i = 0; i < cfg.num_hidden_layers; ++i) {
    Q4Layer layer;
    layer.type = cfg.layer_types[i];
    const std::string p = "model.layers." + std::to_string(i) + ".";

    layer.attn_hyper = build_hyper(weights, p + "attn_hyper_connection.", hc, H, R, true);
    layer.mlp_hyper = build_hyper(weights, p + "mlp_hyper_connection.", hc, H, R, true);

    // PLE n-gram 注入层：配置清单内且带权重才装配。
    auto ple_it = std::find(cfg.ple_layer_ids.begin(), cfg.ple_layer_ids.end(), i + 1);
    if (ple_it != cfg.ple_layer_ids.end()) {
      const int ple_index = static_cast<int>(ple_it - cfg.ple_layer_ids.begin());
      auto ple = std::make_unique<Q4Ple>();
      ple_build_metadata(cfg, ple_index, *ple);
      const std::string pp = p + "ple.";
      ple->key_proj = lw(weights, pp + "key_proj.weight");
      ple->value_proj = lw(weights, pp + "value_proj.weight");
      ple->norm_key = RMSNorm::from_zero_centered(wt(weights, pp + "norm_key.weight"));
      ple->norm_query = RMSNorm::from_zero_centered(wt(weights, pp + "norm_query.weight"));
      ple->norm_conv = RMSNorm::from_zero_centered(wt(weights, pp + "norm_conv.weight"));
      Tensor conv = wt(weights, pp + "conv1d.weight");
      int64_t ple_K = conv.dim() == 3 ? conv.shape()[2] : conv.shape()[1];
      ple->conv_w = Tensor::from_f32(conv.to_f32_vec(), {conv.shape()[0], ple_K});
      ple->ngram_table = wt(weights, pp + "ple_embedding.ngram_embedding.weight");
      layer.ple = std::move(ple);
    }

    // MoE
    layer.E = cfg.num_experts;
    layer.top_k = cfg.num_experts_per_tok;
    layer.I = cfg.moe_intermediate_size;
    layer.S = cfg.shared_expert_intermediate_size;
    layer.router = lw(weights, p + "mlp.gate.weight");
    layer.shared_gate_up = LinearWeight::concat(
        {lw(weights, p + "mlp.shared_expert.gate_proj.weight"),
         lw(weights, p + "mlp.shared_expert.up_proj.weight")});
    layer.shared_down = lw(weights, p + "mlp.shared_expert.down_proj.weight");
    layer.shared_gate_w = wt(weights, p + "mlp.shared_expert_gate.weight").to_f32_vec();

    // Routed expert stacks. Prefer fused 3-D checkpoint tensors (with or without .weight suffix).
    const std::string gu3 = p + "mlp.experts.gate_up_proj.weight";
    const std::string dn3 = p + "mlp.experts.down_proj.weight";
    const std::string gu3_nw = p + "mlp.experts.gate_up_proj";
    const std::string dn3_nw = p + "mlp.experts.down_proj";
    if (weights.has(gu3) || weights.has("model.language_model." + gu3.substr(6))) {
      layer.gu_stack = wt(weights, gu3).to_f32_vec();
      layer.down_stack = wt(weights, dn3).to_f32_vec();
    } else if (weights.has(gu3_nw) || weights.has("model.language_model." + gu3_nw.substr(6))) {
      layer.gu_stack = wt(weights, gu3_nw).to_f32_vec();
      layer.down_stack = wt(weights, dn3_nw).to_f32_vec();
    } else {
      layer.gu_stack.assign(static_cast<size_t>(layer.E) * 2 * layer.I * H, 0.0f);
      layer.down_stack.assign(static_cast<size_t>(layer.E) * H * layer.I, 0.0f);
      for (int e = 0; e < layer.E; ++e) {
        const std::string ep = p + "mlp.experts." + std::to_string(e) + ".";
        std::vector<float> gate = wt(weights, ep + "gate_proj.weight").to_f32_vec();
        std::vector<float> up = wt(weights, ep + "up_proj.weight").to_f32_vec();
        std::vector<float> down = wt(weights, ep + "down_proj.weight").to_f32_vec();
        float* gu = layer.gu_stack.data() + static_cast<size_t>(e) * 2 * layer.I * H;
        std::memcpy(gu, gate.data(), static_cast<size_t>(layer.I) * H * sizeof(float));
        std::memcpy(gu + static_cast<size_t>(layer.I) * H, up.data(),
                    static_cast<size_t>(layer.I) * H * sizeof(float));
        std::memcpy(layer.down_stack.data() + static_cast<size_t>(e) * H * layer.I,
                    down.data(), static_cast<size_t>(H) * layer.I * sizeof(float));
      }
    }

    // Mixer
    if (layer.type == "linear_attention") {
      Q4Gdn& g = layer.gdn;
      g.qkv = lw(weights, p + "linear_attn.in_proj_qkv.weight");
      g.z = lw(weights, p + "linear_attn.in_proj_z.weight");
      g.b = lw(weights, p + "linear_attn.in_proj_b.weight");
      g.a = lw(weights, p + "linear_attn.in_proj_a.weight");
      g.out = lw(weights, p + "linear_attn.out_proj.weight");

      g.norm_gain = wt(weights, p + "linear_attn.norm.weight").to_f32_vec();
      const std::string gate_act = cfg.output_gate_type.empty() ? cfg.hidden_act
                                                                : cfg.output_gate_type;
      g.sigmoid_gate = (gate_act == "sigmoid");

      Tensor conv = wt(weights, p + "linear_attn.conv1d.weight");
      int64_t conv_dim = conv.shape()[0];
      int64_t kernel = cfg.linear_conv_kernel_dim;
      if (conv.dim() == 3) kernel = conv.shape()[2];
      g.conv_w = Tensor::from_f32(conv.to_f32_vec(), {conv_dim, kernel});

      g.A_log = wt(weights, p + "linear_attn.A_log").to_f32_vec();
      g.dt_bias = wt(weights, p + "linear_attn.dt_bias").to_f32_vec();
      g.neg_expA.resize(g.A_log.size());
      for (size_t j = 0; j < g.A_log.size(); ++j) {
        g.neg_expA[j] = -std::exp(g.A_log[j]);
      }

      g.num_k = cfg.linear_num_key_heads;
      g.num_v = cfg.linear_num_value_heads;
      g.dk = cfg.linear_key_head_dim;
      g.dv = cfg.linear_value_head_dim;
      g.kernel = static_cast<int>(kernel);
      g.kdim = g.num_k * g.dk;
      g.vdim = g.num_v * g.dv;
      g.conv_dim = 2 * g.kdim + g.vdim;
      g.qscale = 1.0f / std::sqrt(static_cast<float>(g.dk));
      g.state_idx = lin_idx++;
      im.full_pool_of_layer.push_back(-1);
    } else {
      Q4Attn& a = layer.attn;
      a.qkv = LinearWeight::concat(
          {lw(weights, p + "self_attn.q_proj.weight"),
           lw(weights, p + "self_attn.k_proj.weight"),
           lw(weights, p + "self_attn.v_proj.weight")});
      a.o_proj = lw(weights, p + "self_attn.o_proj.weight");
      a.q_norm = RMSNorm::from_zero_centered(wt(weights, p + "self_attn.q_norm.weight"));
      a.k_norm = RMSNorm::from_zero_centered(wt(weights, p + "self_attn.k_norm.weight"));
      // QSA 索引器：配置启用且权重存在才装配，否则保持稠密回退。
      if (cfg.indexer_n_heads > 0 &&
          weights.has(p + "self_attn.indexer.index_qk_proj.weight")) {
        const std::string ip = p + "self_attn.indexer.";
        a.idx_qk = lw(weights, ip + "index_qk_proj.weight");
        a.idx_q_norm = RMSNorm::from_zero_centered(wt(weights, ip + "q_layernorm.weight"));
        a.idx_k_norm = RMSNorm::from_zero_centered(wt(weights, ip + "k_layernorm.weight"));
        a.idx_n_heads = cfg.indexer_n_heads;
        a.idx_dim = cfg.indexer_head_dim;
        a.idx_ratio = cfg.indexer_compress_ratio;
        a.idx_topk = cfg.indexer_block_topk;
      }
      im.full_pool_of_layer.push_back(full_idx++);
    }

    im.layers.push_back(std::move(layer));
  }
  im.n_linear = lin_idx;

  // MTP 草稿头：checkpoint 带 mtp.* 权重才建；否则 has_mtp() 为假，引擎在
  // 开启投机时给出清晰报错。草稿层注意力走与主干相同的稠密 GQA 回退。
  if (weights.has("mtp.fc_embedding.weight")) {
    auto mtp = std::make_unique<Q4Mtp>();
    const int H = cfg.hidden_size;
    const int hc = cfg.hc_count;
    const int R = cfg.hc_lowrank;
    const std::string mp = "mtp.layers.0.";

    mtp->fc_embedding = lw(weights, "mtp.fc_embedding.weight");
    mtp->fc_hidden = lw(weights, "mtp.fc_hidden.weight");
    // 零中心权重：checkpoint 存相对 1 的偏移，装载时折成 1+w 增益。
    auto fold1 = [](const Tensor& t) {
      std::vector<float> g = t.to_f32_vec();
      for (auto& v : g) v += 1.0f;
      return g;
    };
    mtp->pre_emb_gain = fold1(wt(weights, "mtp.pre_fc_norm_embedding.weight"));
    mtp->pre_hid_gain = fold1(wt(weights, "mtp.pre_fc_norm_hidden.weight"));
    mtp->terminal = build_hyper(weights, "mtp.hyper_connection_mixer.", hc, H, R, false);

    Q4Layer& dl = mtp->layer;
    dl.type = cfg.mtp_layer_types.empty() ? "indexed_attention" : cfg.mtp_layer_types[0];
    dl.attn_hyper = build_hyper(weights, mp + "attn_hyper_connection.", hc, H, R, true);
    dl.mlp_hyper = build_hyper(weights, mp + "mlp_hyper_connection.", hc, H, R, true);

    dl.E = cfg.num_experts;
    dl.top_k = cfg.num_experts_per_tok;
    dl.I = cfg.moe_intermediate_size;
    dl.S = cfg.shared_expert_intermediate_size;
    dl.router = lw(weights, mp + "mlp.gate.weight");
    dl.shared_gate_up = LinearWeight::concat(
        {lw(weights, mp + "mlp.shared_expert.gate_proj.weight"),
         lw(weights, mp + "mlp.shared_expert.up_proj.weight")});
    dl.shared_down = lw(weights, mp + "mlp.shared_expert.down_proj.weight");
    dl.shared_gate_w = wt(weights, mp + "mlp.shared_expert_gate.weight").to_f32_vec();

    // Routed expert stacks: fused 3-D tensor, with or without .weight suffix.
    const std::string gu3 = mp + "mlp.experts.gate_up_proj.weight";
    const std::string dn3 = mp + "mlp.experts.down_proj.weight";
    const std::string gu3_nw = mp + "mlp.experts.gate_up_proj";
    const std::string dn3_nw = mp + "mlp.experts.down_proj";
    if (weights.has(gu3) || weights.has(gu3_nw)) {
      const std::string gu = weights.has(gu3) ? gu3 : gu3_nw;
      const std::string dn = weights.has(gu3) ? dn3 : dn3_nw;
      dl.gu_stack = wt(weights, gu).to_f32_vec();
      dl.down_stack = wt(weights, dn).to_f32_vec();
    } else {
      dl.gu_stack.assign(static_cast<size_t>(dl.E) * 2 * dl.I * H, 0.0f);
      dl.down_stack.assign(static_cast<size_t>(dl.E) * H * dl.I, 0.0f);
      for (int e = 0; e < dl.E; ++e) {
        const std::string ep = mp + "mlp.experts." + std::to_string(e) + ".";
        std::vector<float> gate = wt(weights, ep + "gate_proj.weight").to_f32_vec();
        std::vector<float> up = wt(weights, ep + "up_proj.weight").to_f32_vec();
        std::vector<float> down = wt(weights, ep + "down_proj.weight").to_f32_vec();
        float* gu = dl.gu_stack.data() + static_cast<size_t>(e) * 2 * dl.I * H;
        std::memcpy(gu, gate.data(), static_cast<size_t>(dl.I) * H * sizeof(float));
        std::memcpy(gu + static_cast<size_t>(dl.I) * H, up.data(),
                    static_cast<size_t>(dl.I) * H * sizeof(float));
        std::memcpy(dl.down_stack.data() + static_cast<size_t>(e) * H * dl.I,
                    down.data(), static_cast<size_t>(H) * dl.I * sizeof(float));
      }
    }

    dl.attn.qkv = LinearWeight::concat(
        {lw(weights, mp + "self_attn.q_proj.weight"),
         lw(weights, mp + "self_attn.k_proj.weight"),
         lw(weights, mp + "self_attn.v_proj.weight")});
    dl.attn.o_proj = lw(weights, mp + "self_attn.o_proj.weight");
    dl.attn.q_norm = RMSNorm::from_zero_centered(wt(weights, mp + "self_attn.q_norm.weight"));
    dl.attn.k_norm = RMSNorm::from_zero_centered(wt(weights, mp + "self_attn.k_norm.weight"));
    if (dl.type == "indexed_attention" && cfg.indexer_n_heads > 0 &&
        weights.has(mp + "self_attn.indexer.index_qk_proj.weight")) {
      const std::string ip = mp + "self_attn.indexer.";
      dl.attn.idx_qk = lw(weights, ip + "index_qk_proj.weight");
      dl.attn.idx_q_norm = RMSNorm::from_zero_centered(wt(weights, ip + "q_layernorm.weight"));
      dl.attn.idx_k_norm = RMSNorm::from_zero_centered(wt(weights, ip + "k_layernorm.weight"));
      dl.attn.idx_n_heads = cfg.indexer_n_heads;
      dl.attn.idx_dim = cfg.indexer_head_dim;
      dl.attn.idx_ratio = cfg.indexer_compress_ratio;
      dl.attn.idx_topk = cfg.indexer_block_topk;
    }

    im.mtp = std::move(mtp);
  }
}

// Construction

Qwen4Exp::Qwen4Exp(const std::string& model_dir, int max_seq, bool quant, int rows,
                   int tp_world) {
  impl_ = std::make_unique<Impl>();
  impl_->model_dir = model_dir;
  impl_->max_seq = max_seq;
  impl_->rows = std::max(1, rows);
  if (tp_world <= 1) {
    if (const char* env_tp = std::getenv("COFFIN_CX_Q4_TP"); env_tp && *env_tp) {
      tp_world = std::atoi(env_tp);
    }
  }
  if (tp_world < 1) tp_world = 1;

  Json root;
  try {
    root = Json::parse_file(model_dir + "/config.json");
  } catch (const std::exception& e) {
    throw std::runtime_error("Qwen4Exp: cannot read config.json in " + model_dir + ": " + e.what());
  }
  const Json& tc = root.contains("text_config") && root["text_config"].is_object()
                       ? root["text_config"]
                       : root;
  Qwen4ExpConfig cfg = Qwen4ExpConfig::from_json(tc);
  apply_root_vision_config(cfg, root);

  if (std::filesystem::exists(model_dir + "/manifest.json")) {
    impl_->load_q4pack(model_dir, cfg);
    impl_->dev_spec.tp_world = tp_world;
    return;
  }
  if (tp_world > 1) {
    throw std::runtime_error(
        "Qwen4Exp: TP" + std::to_string(tp_world) + " currently requires q4pack + CoreX backend");
  }

  WeightStore ws = load_weights(model_dir, quant, {"model.", "model.language_model."});
  build(*impl_, cfg, std::move(ws), model_dir, max_seq, rows);
}

Qwen4Exp::Qwen4Exp(const Qwen4ExpConfig& cfg, WeightStore weights,
                   const std::string& model_dir, int max_seq, int rows) {
  impl_ = std::make_unique<Impl>();
  build(*impl_, cfg, std::move(weights), model_dir, max_seq, rows);
}

Qwen4Exp::~Qwen4Exp() = default;

// Metadata

int Qwen4Exp::vocab_size() const { return impl_->cfg.vocab_size; }
int Qwen4Exp::max_seq() const { return impl_->max_seq; }
int Qwen4Exp::num_layers() const { return impl_->cfg.num_hidden_layers; }
std::string Qwen4Exp::model_dir() const { return impl_->model_dir; }

// Vision tower

bool Qwen4Exp::has_vision() const { return impl_->has_vision; }

const q4exp::VisionConfig& Qwen4Exp::vision_config() const { return impl_->vision_cfg; }

void Qwen4Exp::enable_vision(bool quant) {
  Impl& im = *impl_;
  if (!im.has_vision) {
    if (im.is_q4pack && im.cfg.vision.present) {
      throw std::runtime_error(
          "q4pack vision weights were not loaded (repack with model.visual.*)");
    }
    throw std::runtime_error("this checkpoint has no vision_config");
  }
  if (im.is_q4pack) {
    if (!im.dev_runner) {
      throw std::runtime_error("Qwen4Exp q4pack vision requires enable_paging() first");
    }
    if (!im.dev_runner->has_device_vision()) {
      throw std::runtime_error("q4pack vision weights were not loaded (repack with model.visual.*)");
    }
    im.vision_device_enabled = true;
    return;
  }
  if (!im.tower) {
    if (im.vision_weights.keys().empty()) {
      throw std::runtime_error("vision tower weights were not loaded (model.visual.*)");
    }
    im.tower.reset(new q4exp::VisionTower(im.vision_cfg, std::move(im.vision_weights)));
  }
  (void)quant;
}

std::vector<float> Qwen4Exp::image_embeds(const std::vector<float>& pixel_values,
                                         const std::vector<int>& grid_thw) {
  if (impl_->is_q4pack && impl_->vision_device_enabled) {
    if (!impl_->dev_runner) {
      throw std::runtime_error("vision tower not enabled (enable_vision())");
    }
    return impl_->dev_runner->vision_forward(pixel_values, grid_thw);
  }
  if (!impl_->tower) {
    throw std::runtime_error("vision tower not enabled (enable_vision())");
  }
  return impl_->tower->forward(pixel_values, grid_thw);
}

// Paging / state

void Qwen4Exp::enable_paging(int num_blocks, int block_size, int rows) {
  Impl& im = *impl_;
  im.rows = std::max(1, rows);

  int n_full = 0;
  for (int v : im.full_pool_of_layer) if (v >= 0) ++n_full;
  if (n_full > 0) {
    im.kv.reset(new PagedKVCache(n_full, im.cfg.num_key_value_heads, im.cfg.head_dim,
                                 num_blocks, block_size, im.max_seq, im.rows));
  }

  // MTP 草稿层单独一块 KV 池（与主干任何一层都不共享），容量对齐主干。
  if (im.mtp) {
    im.mtp->kv.reset(new PagedKVCache(1, im.cfg.num_key_value_heads, im.cfg.head_dim,
                                      num_blocks, block_size, im.max_seq, im.rows));
    im.mtp->seq_len = 0;
    im.mtp->idx_hist.clear();
  }

  if (!im.is_q4pack) {
    im.linear_states.assign(static_cast<size_t>(im.rows) * static_cast<size_t>(im.n_linear),
                            Impl::LinearState{});
    for (int li = 0; li < static_cast<int>(im.layers.size()); ++li) {
      const Q4Gdn& g = im.layers[li].gdn;
      if (im.layers[li].type != "linear_attention") continue;
      for (int r = 0; r < im.rows; ++r) {
        Impl::LinearState& st = im.linear_states[r * im.n_linear + g.state_idx];
        st.conv.assign(static_cast<size_t>(g.conv_dim) * (g.kernel - 1), 0.0f);
        st.recurrent.assign(static_cast<size_t>(g.num_v) * g.dk * g.dv, 0.0f);
      }
    }

    // CPU PLE 状态：context 初值 eos，卷积窗口首帧留空。
    int n_ple = 0;
    for (const auto& l : im.layers) if (l.ple) ++n_ple;
    im.ple_state.assign(im.rows, std::vector<Q4PleRow>(n_ple));
    int ple_order = 0;
    for (int li = 0; li < static_cast<int>(im.layers.size()); ++li) {
      if (!im.layers[li].ple) continue;
      const Q4Ple& ple = *im.layers[li].ple;
      for (int r = 0; r < im.rows; ++r) {
        Q4PleRow& row = im.ple_state[r][ple_order];
        row.context.assign(ple.context_len, ple.eos_token_id);
        row.conv.assign(static_cast<size_t>(ple.hcH) * ple.conv_state_len, 0.0f);
      }
      ++ple_order;
    }

    // CPU QSA 索引器历史：按层序号建空向量。
    int n_idx = 0;
    for (const auto& l : im.layers) if (l.attn.idx_n_heads > 0) ++n_idx;
    im.idx_state.assign(im.rows, std::vector<std::vector<float>>(n_idx));
  }

  // RoPE tables [max_seq, rotary_dim] (cat(half, half) layout, half-pair rotation).
  const int rot = im.cfg.rotary_dim;
  if (rot > 0) {
    im.cos_table.assign(static_cast<size_t>(im.max_seq) * rot, 0.0f);
    im.sin_table.assign(static_cast<size_t>(im.max_seq) * rot, 0.0f);
    const int half = rot / 2;
    std::vector<float> inv(half);
    for (int j = 0; j < half; ++j) {
      const double freq = static_cast<double>(j) / static_cast<double>(half);
      inv[j] = static_cast<float>(1.0 / std::pow(im.cfg.rope_theta, freq));
    }
    im.inv_freq = inv;
    for (int t = 0; t < im.max_seq; ++t) {
      for (int j = 0; j < half; ++j) {
        const float f = static_cast<float>(t) * inv[j];
        im.cos_table[t * rot + j] = std::cos(f);
        im.sin_table[t * rot + j] = std::sin(f);
        im.cos_table[t * rot + half + j] = im.cos_table[t * rot + j];
        im.sin_table[t * rot + half + j] = im.sin_table[t * rot + j];
      }
    }
  }

  im.paging_enabled = true;

  if (im.is_q4pack) {
    im.ple.contexts.assign(im.rows, std::vector<int64_t>(im.ple.context_len, im.ple.eos_token_id));
    im.dev_spec.max_seq = im.max_seq;
    im.dev_spec.rows = im.rows;
    im.dev_spec.cos_table = im.cos_table.data();
    im.dev_spec.sin_table = im.sin_table.data();
    im.dev_spec.kv = im.kv.get();
    // Three-axis mRoPE for multimodal CoreX requests: shared frequency axis
    // (kept alive in Impl::inv_freq for the runner's lifetime) + T/H/W section
    // split; pure-text requests keep using cos_table/sin_table.
    im.dev_spec.inv_freq = im.inv_freq.empty() ? nullptr : im.inv_freq.data();
    im.dev_spec.mrope_section = im.cfg.mrope_section;
    im.dev_spec.mrope_interleaved = im.cfg.mrope_interleaved;
    im.dev_runner.reset();
    im.dev_runner_tried = true;
    std::string err;
    im.dev_runner = create_corex_qwen4_runner(backend(), im.dev_spec, &err);
    if (!im.dev_runner) {
      throw std::runtime_error("Qwen4Exp q4pack requires CoreX backend: " + err);
    }
  }
}

PagedKVCache* Qwen4Exp::paged_kv() { return impl_->kv.get(); }

void Qwen4Exp::reset() {
  Impl& im = *impl_;
  for (int r = 0; r < im.rows; ++r) {
    if (im.kv) im.kv->reset_row_table(r);
    if (im.mtp && im.mtp->kv) im.mtp->kv->reset_row_table(r);
    im.ple.reset_row(r);
    // q4pack 路径不走 build()，QSA 历史表可能未分配。
    if (r < static_cast<int>(im.idx_state.size())) {
      for (auto& h : im.idx_state[r]) h.clear();
    }
    if (!im.is_q4pack) {
      for (int j = 0; j < im.n_linear; ++j) {
        Impl::LinearState& st = im.linear_states[r * im.n_linear + j];
        std::fill(st.conv.begin(), st.conv.end(), 0.0f);
        std::fill(st.recurrent.begin(), st.recurrent.end(), 0.0f);
      }
      for (int li = 0; li < static_cast<int>(im.layers.size()); ++li) {
        if (!im.layers[li].ple) continue;
        const Q4Ple& ple = *im.layers[li].ple;
        for (int pr = 0; pr < static_cast<int>(im.ple_state[r].size()); ++pr) {
          Q4PleRow& rowp = im.ple_state[r][pr];
          rowp.context.assign(ple.context_len, ple.eos_token_id);
          std::fill(rowp.conv.begin(), rowp.conv.end(), 0.0f);
        }
      }
    }
  }
  if (im.dev_runner) im.dev_runner->reset_all();
  if (im.mtp) { im.mtp->seq_len = 0; im.mtp->idx_hist.clear(); }
}

void Qwen4Exp::reset_row(int row) {
  Impl& im = *impl_;
  if (row < 0 || row >= im.rows) throw std::out_of_range("Qwen4Exp::reset_row: row out of range");
  if (im.kv) im.kv->reset_row_table(row);
  if (im.mtp && im.mtp->kv) im.mtp->kv->reset_row_table(row);
  im.ple.reset_row(row);
  if (row < static_cast<int>(im.idx_state.size())) {
    for (auto& h : im.idx_state[row]) h.clear();
  }
  if (!im.is_q4pack) {
    for (int j = 0; j < im.n_linear; ++j) {
      Impl::LinearState& st = im.linear_states[row * im.n_linear + j];
      std::fill(st.conv.begin(), st.conv.end(), 0.0f);
      std::fill(st.recurrent.begin(), st.recurrent.end(), 0.0f);
    }
    for (int li = 0; li < static_cast<int>(im.layers.size()); ++li) {
      if (!im.layers[li].ple) continue;
      const Q4Ple& ple = *im.layers[li].ple;
      for (int pr = 0; pr < static_cast<int>(im.ple_state[row].size()); ++pr) {
        Q4PleRow& rowp = im.ple_state[row][pr];
        rowp.context.assign(ple.context_len, ple.eos_token_id);
        std::fill(rowp.conv.begin(), rowp.conv.end(), 0.0f);
      }
    }
  }
  if (im.dev_runner) im.dev_runner->reset_row(row);
  if (im.mtp) { im.mtp->seq_len = 0; im.mtp->idx_hist.clear(); }
}

namespace {
bool q4_state_debug() {
  static const bool on = [] {
    const char* v = std::getenv("COFFIN_Q4_STATE_DEBUG");
    return v && *v && *v != '0';
  }();
  return on;
}
void q4_state_digest(const std::vector<float>& v, double* sum, double* wsum, double* sq) {
  double a = 0.0, b = 0.0, c = 0.0;
  for (size_t i = 0; i < v.size(); ++i) {
    const double x = static_cast<double>(v[i]);
    a += x;
    b += x * static_cast<double>(i & 1023);
    c += x * x;
  }
  *sum = a; *wsum = b; *sq = c;
}
}  // namespace

LinearStateSnapshot Qwen4Exp::snapshot_linear_state(int row) {
  Impl& im = *impl_;
  if (row < 0 || row >= im.rows) throw std::out_of_range("Qwen4Exp::snapshot: row out of range");
  LinearStateSnapshot snap;
  // q4pack(CoreX) 路径：GDN conv/recurrent 与 PLE 卷积窗口只存在于设备侧显存，
  // 逐层 D2H 拷回主机；TP 时由 runner 负责把各 rank 的分片拼回全量布局。
  if (im.is_q4pack) {
    if (!im.dev_runner) return snap;
    // q4pack 模式下 im.layers 为空，GDN 规格在 im.dev_spec.layers 里。
    const auto& dl_layers = im.dev_spec.layers;
    for (int li = 0; li < static_cast<int>(dl_layers.size()); ++li) {
      const Qwen4DeviceLayer& dl = dl_layers[li];
      if (!dl.is_linear || dl.state_idx < 0) continue;
      LinearLayerState ls;
      ls.layer = li;
      ls.conv.assign(static_cast<size_t>(dl.conv_dim) * (dl.kernel - 1), 0.0f);
      ls.recurrent.assign(static_cast<size_t>(dl.num_v) * dl.dk * dl.dv, 0.0f);
      im.dev_runner->sync_state_to_host(row, li, ls.conv.data(), ls.recurrent.data());
      snap.layers[li] = std::move(ls);
    }
    if (im.ple.enabled) {
      const int hcH = im.cfg.hc_count * im.cfg.hidden_size;
      const int state_len = im.dev_spec.ple.conv_kernel > 0
                                ? (im.dev_spec.ple.conv_kernel - 1) * im.dev_spec.ple.conv_dilation
                                : im.cfg.ple_conv_state_len;
      LinearLayerState ls;
      ls.layer = im.ple.layer_idx + 1000000;
      for (int64_t v : im.ple.contexts[row]) ls.conv.push_back(static_cast<float>(v));
      ls.recurrent.assign(static_cast<size_t>(hcH) * state_len, 0.0f);
      im.dev_runner->sync_ple_state_to_host(row, ls.recurrent.data());
      snap.layers[ls.layer] = std::move(ls);
    }
    if (q4_state_debug()) {
      const LinearLayerState* l0 = nullptr;
      const LinearLayerState* lp = nullptr;
      for (const auto& kv : snap.layers) {
        if (kv.first < 1000000 && !l0) l0 = &kv.second;
        if (kv.first >= 1000000) lp = &kv.second;
      }
      if (l0) {
        double a, b, c, d, e, f;
        q4_state_digest(l0->conv, &a, &b, &c);
        q4_state_digest(l0->recurrent, &d, &e, &f);
        std::fprintf(stderr,
                     "[snapchk] layers=%zu first_li layer_conv=%.7g/%.7g/%.7g rec=%.7g/%.7g/%.7g\n",
                     snap.layers.size(), a, b, c, d, e, f);
      }
      if (lp) {
        double d, e, f;
        q4_state_digest(lp->recurrent, &d, &e, &f);
        std::fprintf(stderr, "[snapchk] ple rec=%.7g/%.7g/%.7g ctxsz=%zu\n", d, e, f,
                     lp->conv.size());
      }
    }
    return snap;
  }
  for (int li = 0; li < static_cast<int>(im.layers.size()); ++li) {
    const Q4Layer& layer = im.layers[li];
    if (layer.type != "linear_attention") continue;
    const Impl::LinearState& st = im.linear_states[row * im.n_linear + layer.gdn.state_idx];
    LinearLayerState ls;
    ls.layer = li;
    ls.conv = st.conv;
    ls.recurrent = st.recurrent;
    snap.layers[li] = std::move(ls);
  }
  // PLE 状态单独打包（key 加偏移避免与 GDN 槽冲突）：conv=context 浮点化，recurrent=卷积窗口。
  int ple_order = 0;
  for (int li = 0; li < static_cast<int>(im.layers.size()); ++li) {
    if (!im.layers[li].ple) continue;
    const Q4PleRow& rowp = im.ple_state[row][ple_order++];
    LinearLayerState ls;
    ls.layer = li + 1000000;
    for (int64_t v : rowp.context) ls.conv.push_back(static_cast<float>(v));
    ls.recurrent = rowp.conv;
    snap.layers[ls.layer] = std::move(ls);
  }
  // QSA 索引器 key 历史：conv = 扁平化历史；key = 2000000 + 索引器层序号。
  int idx_order = 0;
  for (int li = 0; li < static_cast<int>(im.layers.size()); ++li) {
    if (im.layers[li].attn.idx_n_heads <= 0) continue;
    if (row < static_cast<int>(im.idx_state.size()) &&
        idx_order < static_cast<int>(im.idx_state[row].size())) {
      LinearLayerState ls;
      ls.layer = 2000000 + idx_order;
      ls.conv = im.idx_state[row][idx_order];
      snap.layers[ls.layer] = std::move(ls);
    }
    ++idx_order;
  }
  return snap;
}

void Qwen4Exp::restore_linear_state(int row, const LinearStateSnapshot& snapshot) {
  Impl& im = *impl_;
  if (row < 0 || row >= im.rows) throw std::out_of_range("Qwen4Exp::restore: row out of range");
  // q4pack(CoreX) 路径：把快照里的 GDN 状态与 PLE 状态拷回设备；KV 不需要搬运——
  // 复用的块仍在设备 KV 池里占据原槽位（radix 树持有其引用，槽位不会被重分配）。
  if (im.is_q4pack) {
    if (!im.dev_runner) return;
    for (const auto& kv : snapshot.layers) {
      const int key = kv.first;
      if (key >= 1000000) {
        if (!im.ple.enabled || key - 1000000 != im.ple.layer_idx) continue;
        const int hcH = im.cfg.hc_count * im.cfg.hidden_size;
        const int state_len = im.dev_spec.ple.conv_kernel > 0
                                  ? (im.dev_spec.ple.conv_kernel - 1) * im.dev_spec.ple.conv_dilation
                                  : im.cfg.ple_conv_state_len;
        if (kv.second.recurrent.size() != static_cast<size_t>(hcH) * state_len) continue;
        std::vector<int64_t>& ctx = im.ple.contexts[row];
        ctx.assign(kv.second.conv.size(), 0);
        for (size_t k = 0; k < kv.second.conv.size(); ++k) {
          ctx[k] = static_cast<int64_t>(kv.second.conv[k]);
        }
        im.dev_runner->upload_ple_state_from_host(row, kv.second.recurrent.data());
        continue;
      }
      if (key < 0 || key >= static_cast<int>(im.dev_spec.layers.size())) continue;
      const Qwen4DeviceLayer& dl = im.dev_spec.layers[key];
      if (!dl.is_linear || dl.state_idx < 0) continue;
      if (kv.second.conv.size() != static_cast<size_t>(dl.conv_dim) * (dl.kernel - 1)) continue;
      if (kv.second.recurrent.size() != static_cast<size_t>(dl.num_v) * dl.dk * dl.dv) continue;
      im.dev_runner->upload_state_from_host(row, key, kv.second.conv.data(),
                                            kv.second.recurrent.data());
    }
    if (q4_state_debug()) {
      static const bool verify = [] {
        const char* v = std::getenv("COFFIN_Q4_STATE_DEBUG");
        return v && v[0] == '2';
      }();
      const LinearLayerState* l0 = nullptr;
      const LinearLayerState* lp = nullptr;
      for (const auto& kv : snapshot.layers) {
        if (kv.first < 1000000 && !l0) l0 = &kv.second;
        if (kv.first >= 1000000) lp = &kv.second;
      }
      if (l0) {
        double a, b, c, d, e, f;
        q4_state_digest(l0->conv, &a, &b, &c);
        q4_state_digest(l0->recurrent, &d, &e, &f);
        std::fprintf(stderr,
                     "[restchk] layers=%zu snap_conv=%.7g/%.7g/%.7g snap_rec=%.7g/%.7g/%.7g\n",
                     snapshot.layers.size(), a, b, c, d, e, f);
      }
      if (lp) {
        double d, e, f;
        q4_state_digest(lp->recurrent, &d, &e, &f);
        std::fprintf(stderr, "[restchk] snap_ple=%.7g/%.7g/%.7g ctxsz=%zu\n", d, e, f,
                     lp->conv.size());
      }
      if (verify) {
        // Round-trip: read the GDN state back from device and diff against the snapshot.
        for (const auto& kv : snapshot.layers) {
          const int key = kv.first;
          if (key < 0 || key >= static_cast<int>(im.dev_spec.layers.size())) continue;
          const Qwen4DeviceLayer& dl = im.dev_spec.layers[key];
          if (!dl.is_linear || dl.state_idx < 0) continue;
          std::vector<float> c(kv.second.conv.size(), 0.0f);
          std::vector<float> r(kv.second.recurrent.size(), 0.0f);
          im.dev_runner->sync_state_to_host(row, key, c.data(), r.data());
          double mc = 0.0, mr = 0.0;
          size_t nc = 0, nr = 0;
          for (size_t i = 0; i < c.size(); ++i) {
            const double d = std::fabs(static_cast<double>(c[i]) - kv.second.conv[i]);
            if (d > 1e-9) ++nc;
            if (d > mc) mc = d;
          }
          for (size_t i = 0; i < r.size(); ++i) {
            const double d = std::fabs(static_cast<double>(r[i]) - kv.second.recurrent[i]);
            if (d > 1e-9) ++nr;
            if (d > mr) mr = d;
          }
          if (mc > 0.0 || mr > 0.0) {
            std::fprintf(stderr,
                         "[restchk] MISMATCH layer=%d conv_max=%.6g (%zu) rec_max=%.6g (%zu)\n",
                         key, mc, nc, mr, nr);
          }
        }
        std::fprintf(stderr, "[restchk] roundtrip done\n");
      }
    }
    return;
  }
  int ple_order = 0;
  for (int li = 0; li < static_cast<int>(im.layers.size()); ++li) {
    if (im.layers[li].ple) ++ple_order;
  }
  for (const auto& kv : snapshot.layers) {
    const int key = kv.first;
    if (key >= 2000000) {
      // QSA 索引器历史恢复（conv = 扁平化历史）。
      const int idx_order = key - 2000000;
      if (row < static_cast<int>(im.idx_state.size()) &&
          idx_order < static_cast<int>(im.idx_state[row].size())) {
        im.idx_state[row][idx_order] = kv.second.conv;
      }
      continue;
    }
    if (key >= 1000000) {
      const int li = key - 1000000;
      int order = 0;
      int target = -1;
      for (int j = 0; j < static_cast<int>(im.layers.size()); ++j) {
        if (!im.layers[j].ple) continue;
        if (j == li) { target = order; break; }
        ++order;
      }
      if (target < 0) continue;
      Q4PleRow& rowp = im.ple_state[row][target];
      rowp.context.assign(kv.second.conv.size(), 0);
      for (size_t k = 0; k < kv.second.conv.size(); ++k) {
        rowp.context[k] = static_cast<int64_t>(kv.second.conv[k]);
      }
      rowp.conv = kv.second.recurrent;
      continue;
    }
    if (key < 0 || key >= static_cast<int>(im.layers.size())) continue;
    Impl::LinearState& st = im.linear_states[row * im.n_linear + im.layers[key].gdn.state_idx];
    st.conv = kv.second.conv;
    st.recurrent = kv.second.recurrent;
  }
}

// 持久化前缀缓存：KV 常驻设备池（q4pack/CoreX），导出/导入一块 KV 的规范主机
// 镜像由 dev_runner 完成（TP 时各 rank 分片聚合/散射到全量 head 布局）。
std::size_t Qwen4Exp::kv_block_bytes() const {
  const Impl& im = *impl_;
  if (!im.is_q4pack || !im.dev_runner) return 0;
  return im.dev_runner->kv_block_bytes();
}

bool Qwen4Exp::export_kv_blocks(const std::vector<int>& blocks, void* dst) {
  Impl& im = *impl_;
  if (!im.is_q4pack || !im.dev_runner || !dst) return false;
  const size_t sz = im.dev_runner->kv_block_bytes();
  if (sz == 0) return false;
  char* out = static_cast<char*>(dst);
  for (size_t i = 0; i < blocks.size(); ++i) {
    if (!im.dev_runner->export_kv_block_to_host(blocks[i], out + i * sz)) return false;
  }
  return true;
}

bool Qwen4Exp::import_kv_blocks(const std::vector<int>& blocks, const void* src) {
  Impl& im = *impl_;
  if (!im.is_q4pack || !im.dev_runner || !src) return false;
  const size_t sz = im.dev_runner->kv_block_bytes();
  if (sz == 0) return false;
  const char* in = static_cast<const char*>(src);
  for (size_t i = 0; i < blocks.size(); ++i) {
    if (!im.dev_runner->import_kv_block_from_host(blocks[i], in + i * sz)) return false;
  }
  return true;
}

// MTP 草稿单步

std::pair<std::vector<float>, std::vector<float>> Qwen4Exp::mtp_step(
    const std::vector<float>& h_prev, int tok, int pos) {
  return mtp_step_with_embed(h_prev, tok, pos, true);
}

std::pair<std::vector<float>, std::vector<float>> Qwen4Exp::mtp_step_with_embed(
    const std::vector<float>& h_prev, int tok, int pos, bool add_embedding) {
  Impl& im = *impl_;
  if (!im.mtp) throw std::runtime_error("Qwen4Exp::mtp_step: checkpoint has no MTP head");
  Q4Mtp& m = *im.mtp;
  const Qwen4ExpConfig& c = im.cfg;
  const int H = c.hidden_size;
  const int hc = c.hc_count;
  const int hcH = c.hc_hidden_size;
  const int nh = c.num_attention_heads;
  const int nkv = c.num_key_value_heads;
  const int hd = c.head_dim;
  const int rot = c.rotary_dim;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

  if (static_cast<int>(h_prev.size()) != hcH) {
    throw std::runtime_error("Qwen4Exp::mtp_step: hidden residual-stream width mismatch");
  }

  // embed(tok) -> pre_fc_norm_embedding -> fc_embedding = block_output (H)。
  std::vector<float> embed(H);
  im.embed.lookup(tok, embed.data());
  std::vector<float> en(H);
  rms_zero_full(embed.data(), H, m.pre_emb_gain.data(), c.rms_norm_eps, en.data());
  std::vector<float> block_out(H);
  m.fc_embedding.project(en.data(), 1, block_out.data());

  // pre_fc_norm_hidden 是整条 hcH 向量做一次 RMSNorm（不按 H 分组），再经
  // fc_hidden 各分支共享投影 = projected (hcH)。
  std::vector<float> hid_n(hcH);
  rms_zero_full(h_prev.data(), hcH, m.pre_hid_gain.data(), c.rms_norm_eps, hid_n.data());
  std::vector<float> projected(hcH, 0.0f);
  for (int cc = 0; cc < hc; ++cc) {
    m.fc_hidden.project(hid_n.data() + cc * H, 1, projected.data() + cc * H);
  }

  // 仅链首步：投影后的嵌入以单位权重广播并进 4 路残差流（Python MTP.run 的
  // add_embedding）；后续步不再叠加，否则嵌入会被重复累加进残差流。
  if (add_embedding) {
    for (int cc = 0; cc < hc; ++cc) {
      for (int d = 0; d < H; ++d) projected[cc * H + d] += block_out[d];
    }
  }

  Q4Layer& dl = m.layer;

  // 注意力超连接读门。
  std::vector<float> xn, mixed_a, inject_a, hyper_a;
  hyper_read(dl.attn_hyper, projected.data(), hc, H, c.hc_lowrank, xn, mixed_a, inject_a, hyper_a);

  // 草稿层注意力：与主干 indexed_attention 同一套 QSA 索引器 + GQA 算术，草稿层单独一块 KV 池。
  std::vector<float> h_a(H);
  {
    const int qg_n = nh * 2 * hd;
    std::vector<float> fused(qg_n + nkv * hd + nkv * hd);
    dl.attn.qkv.project(mixed_a.data(), 1, fused.data());
    const float* qg = fused.data();
    const float* k_in = qg + qg_n;
    const float* v_in = k_in + nkv * hd;

    std::vector<float> q_raw(nh * hd), gate(nh * hd);
    for (int hh = 0; hh < nh; ++hh) {
      std::memcpy(q_raw.data() + hh * hd, qg + hh * 2 * hd, hd * sizeof(float));
      std::memcpy(gate.data() + hh * hd, qg + hh * 2 * hd + hd, hd * sizeof(float));
    }
    std::vector<float> qn(nh * hd), kn(nkv * hd);
    dl.attn.q_norm.apply(q_raw.data(), nh, qn.data());
    dl.attn.k_norm.apply(k_in, nkv, kn.data());

    const float* cos_row = im.cos_table.data() + pos * rot;
    const float* sin_row = im.sin_table.data() + pos * rot;

    // QSA 索引器：走 MTP 自己的 key 历史（m.idx_hist），不触碰主干 idx_state。
    std::vector<int64_t> selected;
    if (dl.attn.idx_n_heads > 0) {
      auto& hist = m.idx_hist;
      const int idim = dl.attn.idx_dim;
      std::vector<float> qk(dl.attn.idx_n_heads * idim + idim);
      dl.attn.idx_qk.project(mixed_a.data(), 1, qk.data());
      std::vector<float> iq(dl.attn.idx_n_heads * idim), ik(idim);
      std::memcpy(iq.data(), qk.data(), dl.attn.idx_n_heads * idim * sizeof(float));
      std::memcpy(ik.data(), qk.data() + dl.attn.idx_n_heads * idim, idim * sizeof(float));
      dl.attn.idx_q_norm.apply(iq.data(), dl.attn.idx_n_heads, iq.data());
      for (int hh = 0; hh < dl.attn.idx_n_heads; ++hh) {
        rope_half(iq.data() + hh * idim, idim, rot, cos_row, sin_row);
      }
      hist.insert(hist.end(), ik.begin(), ik.end());
      qsa_select_slots(dl.attn, hist, iq.data(),
                       static_cast<int>(hist.size() / idim), rot,
                       im.cos_table.data(), im.sin_table.data(), selected);
    }

    std::vector<float> q_out(nh * hd), k_out(nkv * hd);
    backend().rope_apply(qn.data(), kn.data(), cos_row, sin_row, 1, nh, nkv, hd, rot,
                         q_out.data(), k_out.data());

    std::vector<int8_t> k_i8(nkv * hd), v_i8(nkv * hd);
    std::vector<float> k_s(nkv), v_s(nkv);
    backend().kv_quant(k_out.data(), nkv, hd, k_i8.data(), k_s.data());
    backend().kv_quant(v_in, nkv, hd, v_i8.data(), v_s.data());

    const int64_t slot = m.seq_len;
    m.kv->write_token(0, slot, k_i8.data(), k_s.data(), v_i8.data(), v_s.data());

    std::vector<int64_t> slots;
    int64_t slot_n;
    if (dl.attn.idx_n_heads > 0) {
      slots.resize(selected.size());
      for (size_t j = 0; j < selected.size(); ++j) slots[j] = selected[j];
      slot_n = static_cast<int64_t>(selected.size());
    } else {
      slots.resize(m.seq_len + 1);
      for (int p = 0; p <= m.seq_len; ++p) slots[p] = p;
      slot_n = m.seq_len + 1;
    }

    std::vector<float> attn_out(nh * hd);
    backend().attn_paged(q_out.data(), gate.data(), m.kv->k_data(0), m.kv->v_data(0),
                         m.kv->k_scale(0), m.kv->v_scale(0), slots.data(),
                         slot_n, nh, nkv, hd, scale,
                         attn_out.data());
    dl.attn.o_proj.project(attn_out.data(), 1, h_a.data());
  }

  // 注意力写回：base = un-normalized residual stream (hyper_a)。
  std::vector<float> x_after_a(hcH);
  apply_injection(h_a.data(), hyper_a.data(), inject_a.data(), hc, H, x_after_a.data());

  // MLP 超连接读门 + MoE。
  std::vector<float> xn2, mixed_m, inject_m, hyper_m;
  hyper_read(dl.mlp_hyper, x_after_a.data(), hc, H, c.hc_lowrank, xn2, mixed_m, inject_m, hyper_m);
  std::vector<float> routed(H);
  q4_moe(dl, mixed_m.data(), H, c.norm_topk_prob, routed);
  std::vector<float> multi(hcH);
  apply_injection(routed.data(), hyper_m.data(), inject_m.data(), hc, H, multi.data());

  // 末端 combine_and_mix：multi 已写回，mixed = 末端读门塌缩结果。
  std::vector<float> xn_t, mixed_t, inject_t, hyper_t_unused;
  hyper_read(m.terminal, multi.data(), hc, H, c.hc_lowrank, xn_t, mixed_t, inject_t,
             hyper_t_unused);

  ++m.seq_len;
  // 草稿链状态是未塌缩的 multi（hcH），下一步 hidden_projection 吃它；logits 只由
  // 塌缩后的 mixed_t 投影得到，与 Python MTP.run 的 sample 对齐。
  std::vector<float> logits(c.vocab_size);
  im.lm_head.project(mixed_t.data(), 1, logits.data());
  return {multi, logits};
}

// Forward

VerifyResult Qwen4Exp::run_forward(const ForwardRequest& req, int keep, bool want_hidden) {
  Impl& im = *impl_;
  if (!im.paging_enabled) throw std::runtime_error("Qwen4Exp::forward: enable_paging() first");
  if (req.tokens.empty()) throw std::runtime_error("Qwen4Exp::forward: empty token batch");
  if (req.slot_row == nullptr) throw std::runtime_error("Qwen4Exp::forward: slot_row is null");

  if (im.is_q4pack && im.dev_runner) {
    static const bool skip_ple = []() {
      const char* v = std::getenv("COFFIN_CX_Q4_SKIP_PLE");
      return v && (*v == '1' || *v == 't' || *v == 'T' || *v == 'y' || *v == 'Y');
    }();
    const uint16_t* ple_emb = (im.ple.enabled && !skip_ple) ? im.ple.gather(req.row, req.tokens) : nullptr;
    return im.dev_runner->run(req, keep, want_hidden, ple_emb);
  }

  const Qwen4ExpConfig& c = im.cfg;
  const int H = c.hidden_size;
  const int V = c.vocab_size;
  const int hc = c.hc_count;
  const int hcH = c.hc_hidden_size;
  const int row = req.row;
  const int nh = c.num_attention_heads;
  const int nkv = c.num_key_value_heads;
  const int hd = c.head_dim;
  const int rot = c.rotary_dim;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const int total = static_cast<int>(req.tokens.size());
  keep = std::max(1, std::min(keep, total));

  std::vector<float> x(hcH);  // residual stream
  std::vector<float> embed(H);
  VerifyResult result;
  result.logits.resize(keep);
  if (want_hidden) result.hidden.resize(total);

  // 多模态切片：落在本块内的图像嵌入按绝对位置对齐，占位 token 文本嵌入随后被覆盖。
  const MMInput* mm = req.mm.get();
  const bool has_mm = mm && mm->has_image();
  std::vector<float> mm_embeds;
  std::vector<int> embed_row(total, -1);
  if (has_mm) {
    mm_embeds = slice_embeds(*mm, req.start_pos, req.start_pos + total);
    int local_row = 0;
    for (const auto& sp : mm->spans) {
      const int a = std::max(sp.first, req.start_pos);
      const int b = std::min(sp.second, req.start_pos + total);
      for (int p = a; p < b; ++p) embed_row[p - req.start_pos] = local_row++;
    }
  }
  std::vector<float> mrope_cos(rot), mrope_sin(rot);
  const int half_rot = rot / 2;
  for (size_t ti = 0; ti < req.tokens.size(); ++ti) {
    const int pos = req.start_pos + static_cast<int>(ti);
    im.embed.lookup(req.tokens[ti], embed.data());
    if (embed_row[ti] >= 0) {
      std::memcpy(embed.data(), mm_embeds.data() + embed_row[ti] * H,
                  H * sizeof(float));
    }
    // repeat(1,1,hc_count): [ch0,ch0,ch0,ch0], streams initially identical.
    for (int cc = 0; cc < hc; ++cc) {
      std::memcpy(x.data() + cc * H, embed.data(), H * sizeof(float));
    }

    // mRoPE：prompt 内用显式三轴位置合成 cos/sin；生成阶段退回一维表，下标叠 rope_delta。
    const float* cos_row;
    const float* sin_row;
    if (has_mm && pos < mm->prompt_len) {
      const int t = mm->positions[0 * mm->prompt_len + pos];
      const int hh = mm->positions[1 * mm->prompt_len + pos];
      const int ww = mm->positions[2 * mm->prompt_len + pos];
      mrope_cos_sin(t, hh, ww, im.inv_freq.data(), half_rot, c.mrope_section,
                    mrope_cos.data(), mrope_sin.data());
      cos_row = mrope_cos.data();
      sin_row = mrope_sin.data();
    } else {
      const int dpos = has_mm ? pos + req.rope_delta : pos;
      cos_row = im.cos_table.data() + dpos * rot;
      sin_row = im.sin_table.data() + dpos * rot;
    }

    int ple_order = 0;
    int idx_order = 0;
    for (int li = 0; li < static_cast<int>(im.layers.size()); ++li) {
      Q4Layer& layer = im.layers[li];

      // PLE n-gram 增量注入：先于该层注意力/MLP 超连接，直接加回 4 路残差流。
      if (layer.ple) {
        Q4Ple& ple = *layer.ple;
        Q4PleRow& rowp = im.ple_state[row][ple_order++];
        std::vector<float> ple_out;
        ple_forward(ple, rowp, x.data(), req.tokens[ti], hc, H,
                    static_cast<float>(c.rms_norm_eps), ple_out);
        for (int ch = 0; ch < hcH; ++ch) x[ch] += ple_out[ch];
      }

      // Attention hyper-connection read
      std::vector<float> xn, mixed, inject, hyper_attn;
      hyper_read(layer.attn_hyper, x.data(), hc, H, c.hc_lowrank, xn, mixed, inject, hyper_attn);
      // Write-back base = un-normalized residual stream (x_d), matching gated_residual.py.

      std::vector<float> h(H);

      if (layer.type == "linear_attention") {
        Q4Gdn& g = layer.gdn;
        Impl::LinearState& st = im.linear_states[row * im.n_linear + g.state_idx];
        const int kdim = g.kdim, conv_dim = g.conv_dim;
        const int num_v = g.num_v, dk = g.dk, dv = g.dv;
        const int rep = c.head_rep;

        std::vector<float> fused(conv_dim + g.vdim + num_v + num_v);
        g.qkv.project(mixed.data(), 1, fused.data());
        const float* qkv = fused.data();
        const float* z = qkv + conv_dim;
        const float* b = z + g.vdim;
        const float* a = b + num_v;

        std::vector<float> conv_out(conv_dim);
        backend().conv1d_silu(g.conv_w.f32(), qkv, st.conv.data(), conv_dim, g.kernel,
                              conv_out.data());
        const float* q = conv_out.data();
        const float* k = q + kdim;
        const float* v = conv_out.data() + 2 * kdim;

        // Per-source-head l2norm (q scaled by dk^-0.5 after norm); v is NOT l2normed.
        std::vector<float> qn(g.num_k * dk), kn(g.num_k * dk);
        for (int hh = 0; hh < g.num_k; ++hh) {
          const float* qh = q + hh * dk;
          const float* kh = k + hh * dk;
          float qn2 = 0.0f, kn2 = 0.0f;
          for (int d = 0; d < dk; ++d) {
            qn2 += qh[d] * qh[d];
            kn2 += kh[d] * kh[d];
          }
          qn2 = 1.0f / (std::sqrt(qn2) + 1e-6f);
          kn2 = 1.0f / (std::sqrt(kn2) + 1e-6f);
          for (int d = 0; d < dk; ++d) {
            qn[hh * dk + d] = qh[d] * qn2 * g.qscale;
            kn[hh * dk + d] = kh[d] * kn2;
          }
        }

        // Expand k/v heads by rep (head j uses head j/rep of q/k).
        std::vector<float> qrep(num_v * dk), krep(num_v * dk), vrep(num_v * dv);
        for (int hh = 0; hh < num_v; ++hh) {
          const int src = hh / rep;
          std::memcpy(qrep.data() + hh * dk, qn.data() + src * dk, dk * sizeof(float));
          std::memcpy(krep.data() + hh * dk, kn.data() + src * dk, dk * sizeof(float));
          std::memcpy(vrep.data() + hh * dv, v + hh * dv, dv * sizeof(float));
        }

        std::vector<float> beta(num_v), gg(num_v);
        for (int hh = 0; hh < num_v; ++hh) {
          beta[hh] = sigmoidf(b[hh]);
          const float sp = std::log1p(std::exp(a[hh] + g.dt_bias[hh]));
          gg[hh] = g.neg_expA[hh] * sp;
        }

        std::vector<float> delta_out(num_v * dv);
        backend().delta_step(qrep.data(), krep.data(), vrep.data(), beta.data(), gg.data(),
                             st.recurrent.data(), num_v, dk, dv, delta_out.data());

        std::vector<float> gated(num_v * dv);
        gated_norm(delta_out.data(), g.norm_gain.data(), z, num_v, dv, kRmsEps,
                   g.sigmoid_gate, gated.data());
        g.out.project(gated.data(), 1, h.data());
      } else {
        // Indexed-attention: QSA 索引器块选择（见下），未启用索引器时回退稠密 GQA。
        Q4Attn& a = layer.attn;
        const int qg_n = nh * 2 * hd;
        std::vector<float> fused(qg_n + nkv * hd + nkv * hd);
        a.qkv.project(mixed.data(), 1, fused.data());
        const float* qg = fused.data();
        const float* k_in = qg + qg_n;
        const float* v_in = k_in + nkv * hd;

        std::vector<float> q_raw(nh * hd), gate(nh * hd);
        for (int hh = 0; hh < nh; ++hh) {
          std::memcpy(q_raw.data() + hh * hd, qg + hh * 2 * hd, hd * sizeof(float));
          std::memcpy(gate.data() + hh * hd, qg + hh * 2 * hd + hd, hd * sizeof(float));
        }
        std::vector<float> qn(nh * hd), kn(nkv * hd);
        a.q_norm.apply(q_raw.data(), nh, qn.data());
        a.k_norm.apply(k_in, nkv, kn.data());

        // QSA 索引器：在主注意力之前投影混合流，块选择结果决定喂给注意力的槽位。
        std::vector<int64_t> selected;
        if (a.idx_n_heads > 0) {
          auto& hist = im.idx_state[row][idx_order++];
          const int idim = a.idx_dim;
          std::vector<float> qk(a.idx_n_heads * idim + idim);
          a.idx_qk.project(mixed.data(), 1, qk.data());
          std::vector<float> iq(a.idx_n_heads * idim), ik(idim);
          std::memcpy(iq.data(), qk.data(), a.idx_n_heads * idim * sizeof(float));
          std::memcpy(ik.data(), qk.data() + a.idx_n_heads * idim, idim * sizeof(float));
          a.idx_q_norm.apply(iq.data(), a.idx_n_heads, iq.data());
          for (int hh = 0; hh < a.idx_n_heads; ++hh) {
            rope_half(iq.data() + hh * idim, idim, rot, cos_row, sin_row);
          }
          hist.insert(hist.end(), ik.begin(), ik.end());
          qsa_select_slots(a, hist, iq.data(), static_cast<int>(hist.size() / idim),
                           rot, im.cos_table.data(), im.sin_table.data(), selected);
        }

        std::vector<float> q_out(nh * hd), k_out(nkv * hd);
        backend().rope_apply(qn.data(), kn.data(), cos_row, sin_row, 1, nh, nkv, hd, rot,
                             q_out.data(), k_out.data());

        std::vector<int8_t> k_i8(nkv * hd), v_i8(nkv * hd);
        std::vector<float> k_s(nkv), v_s(nkv);
        backend().kv_quant(k_out.data(), nkv, hd, k_i8.data(), k_s.data());
        backend().kv_quant(v_in, nkv, hd, v_i8.data(), v_s.data());

        const int64_t slot = req.slot_row[pos];
        const int pool_idx = im.full_pool_of_layer[li];
        im.kv->write_token(pool_idx, slot, k_i8.data(), k_s.data(), v_i8.data(), v_s.data());

        std::vector<int64_t> slots;
        int64_t slot_n;
        if (a.idx_n_heads > 0) {
          slots.resize(selected.size());
          for (size_t j = 0; j < selected.size(); ++j) slots[j] = req.slot_row[selected[j]];
          slot_n = static_cast<int64_t>(selected.size());
        } else {
          slots.resize(pos + 1);
          for (int p = 0; p <= pos; ++p) slots[p] = req.slot_row[p];
          slot_n = pos + 1;
        }

        std::vector<float> attn_out(nh * hd);
        backend().attn_paged(q_out.data(), gate.data(), im.kv->k_data(pool_idx),
                             im.kv->v_data(pool_idx), im.kv->k_scale(pool_idx),
                             im.kv->v_scale(pool_idx), slots.data(),
                             slot_n, nh, nkv, hd, scale,
                             attn_out.data());
        a.o_proj.project(attn_out.data(), 1, h.data());
      }

      // Write-back attention.
      std::vector<float> x_after(hcH);
      apply_injection(h.data(), hyper_attn.data(), inject.data(), hc, H, x_after.data());
      x.swap(x_after);

      // MLP hyper-connection read
      std::vector<float> xn2, mixed2, inject2, hyper_mlp;
      hyper_read(layer.mlp_hyper, x.data(), hc, H, c.hc_lowrank, xn2, mixed2, inject2, hyper_mlp);
      // Write-back base = un-normalized residual stream (x_d).

      // MoE.
      Q4Layer& l = layer;
      std::vector<float> routed(H, 0.0f);
      {
        // Router: fp32 softmax -> top-k -> renormalise.
        std::vector<float> rlogits(l.E);
        l.router.project(mixed2.data(), 1, rlogits.data());
        const float mx = *std::max_element(rlogits.begin(), rlogits.end());
        std::vector<float> probs(l.E);
        float psum = 0.0f;
        for (int e = 0; e < l.E; ++e) {
          probs[e] = std::exp(rlogits[e] - mx);
          psum += probs[e];
        }
        for (int e = 0; e < l.E; ++e) probs[e] /= psum;

        std::vector<int> order(l.E);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
          return probs[a] > probs[b] || (probs[a] == probs[b] && a < b);
        });
        std::vector<int> sel(l.top_k);
        std::vector<float> wgt(l.top_k);
        float wsum = 0.0f;
        for (int j = 0; j < l.top_k; ++j) {
          sel[j] = order[j];
          wgt[j] = probs[order[j]];
          wsum += wgt[j];
        }
        if (c.norm_topk_prob) {
          for (int j = 0; j < l.top_k; ++j) wgt[j] /= wsum;
        }

        // Shared expert.
        std::vector<float> sgu(2 * l.S);
        l.shared_gate_up.project(mixed2.data(), 1, sgu.data());
        silu_mul(sgu.data(), sgu.data() + l.S, l.S, sgu.data() + l.S);
        std::vector<float> shared_out(H);
        l.shared_down.project(sgu.data() + l.S, 1, shared_out.data());
        float gbias = 0.0f;
        for (int d = 0; d < H; ++d) gbias += mixed2[d] * l.shared_gate_w[d];
        const float gate_scalar = sigmoidf(gbias);
        for (int d = 0; d < H; ++d) shared_out[d] *= gate_scalar;

        // Routed experts.
        std::vector<float> gu(2 * l.I), dh(H);
        for (int j = 0; j < l.top_k; ++j) {
          const int e = sel[j];
          const float* gu_base = l.gu_stack.data() + static_cast<size_t>(e) * 2 * l.I * H;
          proj_slice(gu_base, 2 * l.I, H, mixed2.data(), gu.data());
          silu_mul(gu.data(), gu.data() + l.I, l.I, gu.data() + l.I);
          const float* dn_base = l.down_stack.data() + static_cast<size_t>(e) * H * l.I;
          proj_slice(dn_base, H, l.I, gu.data() + l.I, dh.data());
          for (int d = 0; d < H; ++d) routed[d] += wgt[j] * dh[d];
        }
        for (int d = 0; d < H; ++d) routed[d] += shared_out[d];
      }

      std::vector<float> x_after_mlp(hcH);
      apply_injection(routed.data(), hyper_mlp.data(), inject2.data(), hc, H,
                      x_after_mlp.data());
      x.swap(x_after_mlp);
    }

    // 未塌缩的 4 路残差流 x 即草稿链种子 hidden；末端 mixer 塌缩出单路过 lm_head。
    if (want_hidden) result.hidden[ti] = x;
    if (ti >= total - keep) {
      std::vector<float> xn_t, mixed_t, inject_t, hyper_t_unused;
      hyper_read(im.terminal, x.data(), hc, H, c.hc_lowrank, xn_t, mixed_t, inject_t,
                 hyper_t_unused);
      std::vector<float> logits(V);
      im.lm_head.project(mixed_t.data(), 1, logits.data());
      result.logits[ti - (total - keep)] = std::move(logits);
    }
  }

  return result;
}

std::vector<float> Qwen4Exp::forward(const ForwardRequest& req) {
  return run_forward(req, 1, false).logits.front();
}

VerifyResult Qwen4Exp::verify_forward(const ForwardRequest& req, int keep,
                                       bool want_hidden) {
  return run_forward(req, keep, want_hidden);
}

bool Qwen4Exp::has_mtp() const { return static_cast<bool>(impl_->mtp); }

bool Qwen4Exp::supports_speculative() const { return has_mtp(); }

}  // namespace coffin
