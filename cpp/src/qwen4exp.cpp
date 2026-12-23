// Coffin.cpp -- Qwen4-Exp implementation (C++17, fp32 activations, zero deps).
//
// Ports the P0 text-decoding mainline of models/qwen4exp:
//   config -> weights -> embedding -> gated-residual block stack (GatedResidual read/
//   write + GDN linear attention + MoE) -> terminal collapse mixer -> lm_head.
//
// P1 placeholders (clear runtime errors if exercised): QSA indexer sparse selection,
// n-gram / PLE, MTP, vision. The indexed-attention fallback below is a plain GQA
// dense pass over the KV pool (no block indexer).

#include "coffin/qwen4exp.hpp"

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
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace coffin {

namespace {

constexpr float kRmsEps = 1e-6f;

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

LinearWeight lw(const WeightStore& ws, const std::string& key) {
  return LinearWeight::from_store(ws, resolve_key(ws, key));
}

const Tensor& wt(const WeightStore& ws, const std::string& key) {
  return ws.tensor(resolve_key(ws, key));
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

struct Q4Attn {
  LinearWeight qkv, o_proj;
  RMSNorm q_norm, k_norm;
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
};

// MTP 草稿头（对应 models/qwen4exp/mtp.py）：一层草稿 decoder + 两条投影分支
// + 末端收口 mixer。草稿层注意力走与主干相同的稠密 GQA 回退，单独一块 KV 池。
struct Q4Mtp {
  LinearWeight fc_embedding;  // [H, H]，投影归一化后的 token 嵌入
  LinearWeight fc_hidden;      // [H, H]，按 H 分支投影 4 路残差流
  std::vector<float> pre_emb_gain;  // [H] plain RMSNorm 增益
  std::vector<float> pre_hid_gain;   // [hcH] 按 H 分组的 plain RMSNorm 增益
  Q4Hyper terminal;  // 末端收口，use_combine=False，没有写门
  Q4Layer layer;     // 草稿 decoder 层（稠密 GQA 回退 + MoE）
  std::unique_ptr<PagedKVCache> kv;
  int seq_len = 0;
};

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------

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
    c.mtp_num_hidden_layers = tc["mtp"].get_int("num_hidden_layers",
                                                c.mtp_num_hidden_layers);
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

  return c;
}

// ---------------------------------------------------------------------------
// Internal state
// ---------------------------------------------------------------------------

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

  struct LinearState {
    std::vector<float> conv;      // [conv_dim, kernel-1]
    std::vector<float> recurrent; // [num_v, dk, dv]
  };
  std::vector<LinearState> linear_states;
  int n_linear = 0;

  std::unique_ptr<PagedKVCache> kv;
  std::vector<int> full_pool_of_layer;

  std::vector<float> cos_table, sin_table;  // [max_seq, rotary_dim]
  bool paging_enabled = false;

  // ---- Fast q4pack mode (single-card BI-V100 CoreX) ----
  bool is_q4pack = false;
  std::vector<uint8_t> dense_blob;     // holds dense.bin (~3.3 GB)
  std::vector<uint8_t> dense_w4_blob;  // optional direct BF16->W4G128 dense_w4.bin (~1.15 GB)
  Qwen4DeviceSpec dev_spec;
  std::unique_ptr<Qwen4DeviceRunner> dev_runner;
  bool dev_runner_tried = false;

  // Host-mmap'd PLE n-gram table (0 VRAM, exact splitmix64/eos-segmented gather).
  struct PleShard {
    std::string file;
    int64_t offset = 0;
    int64_t bytes = 0;
    int64_t rows = 0;
    int64_t dim = 0;
    int64_t row_start = 0;
#if defined(__linux__) || defined(__APPLE__)
    int fd = -1;
    void* map_base = nullptr;
    size_t map_len = 0;
    const uint16_t* data = nullptr;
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
#if defined(__linux__) || defined(__APPLE__)
        if (it->data) return it->data + (global_row - it->row_start) * it->dim;
#endif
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
      // Parallelize random NFS shard page faults for prefill (T >= 8).
      #pragma omp parallel for if (T >= 8) schedule(static)
      for (int t = 0; t < T; ++t) {
        const int i = context_len + t;
        const int64_t pos_in_seg = i - seg_start[i];
        int64_t shifted[8] = {0};
        for (int sh = 0; sh < ngram_size; ++sh) {
          shifted[sh] = (pos_in_seg >= sh && i - sh >= 0) ? hist[i - sh] : eos_token_id;
        }
        uint16_t* dst = gather_buf.data() + static_cast<size_t>(t) * ple_dim;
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
            const uint16_t* src = lookup_row(grow);
            if (src) {
              std::memcpy(dst + static_cast<size_t>(h) * row_dim, src,
                          static_cast<size_t>(row_dim) * sizeof(uint16_t));
            }
          }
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

    // PLE metadata + mmap'd host shards
    if (m.contains("ple") && m["ple"].is_object() && m["ple"].contains("layer_idx")) {
      const Json& pj = m["ple"];
      const int pli = pj["layer_idx"].as_int();
      const std::string pp = "l" + std::to_string(pli) + ".ple.";
      ple.enabled = true;
      ple.layer_idx = pli;
      ple.eos_token_id = pj["eos_token_id"].as_int64();
      ple.ngram_size = pj["ngram_size"].as_int();
      ple.heads_per_ngram = pj["heads_per_ngram"].as_int();
      ple.ngram_heads = (ple.ngram_size - 1) * ple.heads_per_ngram;
      ple.context_len = ple.ngram_size - 1;
      ple.ple_dim = pj["ple_embed_dim"].as_int();
      ple.row_dim = pj["dim"].as_int();
      for (const Json& v : pj["layer_multipliers"].items()) ple.multipliers.push_back(v.as_int64());
      for (const Json& v : pj["head_offsets"].items()) ple.head_offsets.push_back(v.as_int64());
      for (const Json& v : pj["head_vocab_sizes"].items()) ple.head_vocab_sizes.push_back(v.as_int64());
      for (const Json& sj : pj["shards"].items()) {
        PleShard s;
        s.file = sj["file"].as_string();
        s.offset = sj["offset"].as_int64();
        s.bytes = sj["bytes"].as_int64();
        s.rows = sj["rows"].as_int64();
        s.dim = sj["dim"].as_int64();
        s.row_start = sj["row_start"].as_int64();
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
        s.data = reinterpret_cast<const uint16_t*>(static_cast<const uint8_t*>(s.map_base) + delta);
#endif
        ple.shards.push_back(std::move(s));
      }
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
//   x [hcH] -> mixed [H]; hyper_out [hcH] = normed stream; inject [hc] (optional).
void hyper_read(const Q4Hyper& h, const float* x, int hc, int H, int R,
                std::vector<float>& xn, std::vector<float>& mixed,
                std::vector<float>& inject) {
  xn.assign(static_cast<size_t>(hc) * H, 0.0f);
  grouped_rms_zero(x, hc, H, h.gain.data(), kRmsEps, xn.data());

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

// ---------------------------------------------------------------------------
// Build
// ---------------------------------------------------------------------------

void Qwen4Exp::build(Impl& im, const Qwen4ExpConfig& cfg, WeightStore weights,
                     const std::string& model_dir, int max_seq, int rows) {
  im.cfg = cfg;
  im.model_dir = model_dir;
  im.max_seq = max_seq;
  im.rows = std::max(1, rows);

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

    // ---- MoE ----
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

    // ---- Mixer ----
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
      im.full_pool_of_layer.push_back(full_idx++);
    }

    im.layers.push_back(std::move(layer));
  }
  im.n_linear = lin_idx;

  // ---- MTP 草稿头：checkpoint 带 mtp.* 权重才建；否则 has_mtp() 为假，引擎在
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
    dl.type = "indexed_attention";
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

    const std::string gu3 = mp + "mlp.experts.gate_up_proj.weight";
    const std::string dn3 = mp + "mlp.experts.down_proj.weight";
    if (weights.has(gu3)) {
      dl.gu_stack = wt(weights, gu3).to_f32_vec();
      dl.down_stack = wt(weights, dn3).to_f32_vec();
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

    im.mtp = std::move(mtp);
  }
}

// ---------------------------------------------------------------------------
// Construction
// ---------------------------------------------------------------------------

Qwen4Exp::Qwen4Exp(const std::string& model_dir, int max_seq, bool quant, int rows) {
  impl_ = std::make_unique<Impl>();
  impl_->model_dir = model_dir;
  impl_->max_seq = max_seq;
  impl_->rows = std::max(1, rows);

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

  if (std::filesystem::exists(model_dir + "/manifest.json")) {
    impl_->load_q4pack(model_dir, cfg);
    return;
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

// ---------------------------------------------------------------------------
// Metadata
// ---------------------------------------------------------------------------

int Qwen4Exp::vocab_size() const { return impl_->cfg.vocab_size; }
int Qwen4Exp::max_seq() const { return impl_->max_seq; }
int Qwen4Exp::num_layers() const { return impl_->cfg.num_hidden_layers; }
std::string Qwen4Exp::model_dir() const { return impl_->model_dir; }

// ---------------------------------------------------------------------------
// Paging / state
// ---------------------------------------------------------------------------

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
    if (!im.is_q4pack) {
      for (int j = 0; j < im.n_linear; ++j) {
        Impl::LinearState& st = im.linear_states[r * im.n_linear + j];
        std::fill(st.conv.begin(), st.conv.end(), 0.0f);
        std::fill(st.recurrent.begin(), st.recurrent.end(), 0.0f);
      }
    }
  }
  if (im.dev_runner) im.dev_runner->reset_all();
  if (im.mtp) im.mtp->seq_len = 0;
}

void Qwen4Exp::reset_row(int row) {
  Impl& im = *impl_;
  if (row < 0 || row >= im.rows) throw std::out_of_range("Qwen4Exp::reset_row: row out of range");
  if (im.kv) im.kv->reset_row_table(row);
  if (im.mtp && im.mtp->kv) im.mtp->kv->reset_row_table(row);
  im.ple.reset_row(row);
  if (!im.is_q4pack) {
    for (int j = 0; j < im.n_linear; ++j) {
      Impl::LinearState& st = im.linear_states[row * im.n_linear + j];
      std::fill(st.conv.begin(), st.conv.end(), 0.0f);
      std::fill(st.recurrent.begin(), st.recurrent.end(), 0.0f);
    }
  }
  if (im.dev_runner) im.dev_runner->reset_row(row);
  if (im.mtp) im.mtp->seq_len = 0;
}

LinearStateSnapshot Qwen4Exp::snapshot_linear_state(int row) {
  Impl& im = *impl_;
  if (row < 0 || row >= im.rows) throw std::out_of_range("Qwen4Exp::snapshot: row out of range");
  LinearStateSnapshot snap;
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
  return snap;
}

void Qwen4Exp::restore_linear_state(int row, const LinearStateSnapshot& snapshot) {
  Impl& im = *impl_;
  if (row < 0 || row >= im.rows) throw std::out_of_range("Qwen4Exp::restore: row out of range");
  for (const auto& kv : snapshot.layers) {
    const int li = kv.first;
    if (li < 0 || li >= static_cast<int>(im.layers.size())) continue;
    Impl::LinearState& st = im.linear_states[row * im.n_linear + im.layers[li].gdn.state_idx];
    st.conv = kv.second.conv;
    st.recurrent = kv.second.recurrent;
  }
}

// ---------------------------------------------------------------------------
// MTP 草稿单步（对应 models/qwen4exp/mtp.py 的 run）
// ---------------------------------------------------------------------------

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
  std::vector<float> xn, mixed_a, inject_a;
  hyper_read(dl.attn_hyper, projected.data(), hc, H, c.hc_lowrank, xn, mixed_a, inject_a);

  // 稠密 GQA 回退（与主干 full-attn 层同一套算术），草稿层单独一块 KV 池。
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
    std::vector<float> q_out(nh * hd), k_out(nkv * hd);
    backend().rope_apply(qn.data(), kn.data(), cos_row, sin_row, 1, nh, nkv, hd, rot,
                         q_out.data(), k_out.data());

    std::vector<int8_t> k_i8(nkv * hd), v_i8(nkv * hd);
    std::vector<float> k_s(nkv), v_s(nkv);
    backend().kv_quant(k_out.data(), nkv, hd, k_i8.data(), k_s.data());
    backend().kv_quant(v_in, nkv, hd, v_i8.data(), v_s.data());

    const int64_t slot = m.seq_len;
    m.kv->write_token(0, slot, k_i8.data(), k_s.data(), v_i8.data(), v_s.data());
    std::vector<int64_t> slots(m.seq_len + 1);
    for (int p = 0; p <= m.seq_len; ++p) slots[p] = p;

    std::vector<float> attn_out(nh * hd);
    backend().attn_paged(q_out.data(), gate.data(), m.kv->k_data(0), m.kv->v_data(0),
                         m.kv->k_scale(0), m.kv->v_scale(0), slots.data(),
                         static_cast<int64_t>(m.seq_len + 1), nh, nkv, hd, scale,
                         attn_out.data());
    dl.attn.o_proj.project(attn_out.data(), 1, h_a.data());
  }

  // 注意力写回。
  std::vector<float> x_after_a(hcH);
  apply_injection(h_a.data(), xn.data(), inject_a.data(), hc, H, x_after_a.data());

  // MLP 超连接读门 + MoE。
  std::vector<float> xn2, mixed_m, inject_m;
  hyper_read(dl.mlp_hyper, x_after_a.data(), hc, H, c.hc_lowrank, xn2, mixed_m, inject_m);
  std::vector<float> routed(H);
  q4_moe(dl, mixed_m.data(), H, c.norm_topk_prob, routed);
  std::vector<float> multi(hcH);
  apply_injection(routed.data(), xn2.data(), inject_m.data(), hc, H, multi.data());

  // 末端 combine_and_mix：multi 已写回，mixed = 末端读门塌缩结果。
  std::vector<float> xn_t, mixed_t, inject_t;
  hyper_read(m.terminal, multi.data(), hc, H, c.hc_lowrank, xn_t, mixed_t, inject_t);

  ++m.seq_len;
  return {mixed_t, multi};
}

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------

VerifyResult Qwen4Exp::run_forward(const ForwardRequest& req, int keep, bool want_hidden) {
  Impl& im = *impl_;
  if (!im.paging_enabled) throw std::runtime_error("Qwen4Exp::forward: enable_paging() first");
  if (req.tokens.empty()) throw std::runtime_error("Qwen4Exp::forward: empty token batch");
  if (req.slot_row == nullptr) throw std::runtime_error("Qwen4Exp::forward: slot_row is null");
  if (req.mm && req.mm->has_image()) {
    throw std::runtime_error("Qwen4Exp::forward: 多模态输入尚未移植，当前仅支持纯文本");
  }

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

  for (size_t ti = 0; ti < req.tokens.size(); ++ti) {
    const int pos = req.start_pos + static_cast<int>(ti);
    im.embed.lookup(req.tokens[ti], embed.data());
    // repeat(1,1,hc_count): [ch0,ch0,ch0,ch0], streams initially identical.
    for (int cc = 0; cc < hc; ++cc) {
      std::memcpy(x.data() + cc * H, embed.data(), H * sizeof(float));
    }

    for (int li = 0; li < static_cast<int>(im.layers.size()); ++li) {
      Q4Layer& layer = im.layers[li];

      // ---- Attention hyper-connection read ----
      std::vector<float> xn, mixed, inject;
      hyper_read(layer.attn_hyper, x.data(), hc, H, c.hc_lowrank, xn, mixed, inject);
      std::vector<float> hyper_attn(xn);  // write-back base = normed stream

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
        // Plain GQA dense fallback (QSA indexer sparse selection is P1).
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

        const float* cos_row = im.cos_table.data() + pos * rot;
        const float* sin_row = im.sin_table.data() + pos * rot;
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

        std::vector<int64_t> slots(pos + 1);
        for (int p = 0; p <= pos; ++p) slots[p] = req.slot_row[p];

        std::vector<float> attn_out(nh * hd);
        backend().attn_paged(q_out.data(), gate.data(), im.kv->k_data(pool_idx),
                             im.kv->v_data(pool_idx), im.kv->k_scale(pool_idx),
                             im.kv->v_scale(pool_idx), slots.data(),
                             static_cast<int64_t>(pos + 1), nh, nkv, hd, scale,
                             attn_out.data());
        a.o_proj.project(attn_out.data(), 1, h.data());
      }

      // Write-back attention.
      std::vector<float> x_after(hcH);
      apply_injection(h.data(), hyper_attn.data(), inject.data(), hc, H, x_after.data());
      x.swap(x_after);

      // ---- MLP hyper-connection read ----
      std::vector<float> xn2, mixed2, inject2;
      hyper_read(layer.mlp_hyper, x.data(), hc, H, c.hc_lowrank, xn2, mixed2, inject2);
      std::vector<float> hyper_mlp(xn2);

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
      std::vector<float> xn_t, mixed_t, inject_t;
      hyper_read(im.terminal, x.data(), hc, H, c.hc_lowrank, xn_t, mixed_t, inject_t);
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
