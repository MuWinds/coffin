// Coffin.cpp -- Qwen3.5 dense model family implementation.
// Ports models/qwen35/{model,blocks,linear_attn,full_attn}.py (C++17, fp32 activations).

#include "coffin/models/qwen35/qwen35.hpp"

#include "coffin/backend.hpp"
#include "coffin/backend_accel.hpp"
#include "coffin/kv_cache.hpp"
#include "coffin/mm.hpp"
#include "coffin/model.hpp"
#include "coffin/ops.hpp"
#include "coffin/parallel.hpp"
#include "coffin/tensor.hpp"
#include "coffin/weights.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace coffin {

namespace {

constexpr float kRmsEps = 1e-6f;

std::string join_path(const std::string& prefix, const std::string& suffix) {
  return prefix + suffix;
}

LinearWeight proj(const WeightStore& ws, const std::string& name) {
  return LinearWeight::from_store(ws, name);
}

// Dense f32 copy of a checkpoint tensor (dequantises int8-nk on demand).
std::vector<float> dense_f32(const WeightStore& ws, const std::string& name) {
  return ws.tensor(name).to_f32_vec();
}

std::vector<uint8_t> read_bin_bytes(const std::string& path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open binary file: " + path);
  const std::streamsize n = f.tellg();
  f.seekg(0, std::ios::beg);
  std::vector<uint8_t> out(static_cast<size_t>(n));
  if (n > 0 && !f.read(reinterpret_cast<char*>(out.data()), n)) {
    throw std::runtime_error("short read on binary file: " + path);
  }
  return out;
}

// out[n] = sum_k x[k] * W[n, k] for a row-major [N, K] dense weight slice at base.
void proj_slice(const float* base, int64_t N, int64_t K, const float* x, float* out) {
  for (int64_t n = 0; n < N; ++n) {
    const float* w = base + n * K;
    float acc = 0.0f;
    for (int64_t k = 0; k < K; ++k) acc += x[k] * w[k];
    out[n] = acc;
  }
}

// 按行区间 [begin, begin+count) 切 LinearWeight（稠密与 int8-nk 均支持）。
// 用于 TP 下融合投影（q/k/v、gate/up）需要按段而不是整块等分的场景：
// 直接 shard_column 会把 q、k、v 的边界切错位。
LinearWeight slice_weight_rows(const LinearWeight& w, int64_t begin, int64_t count) {
  if (begin < 0 || count <= 0 || begin + count > w.n) {
    throw std::out_of_range("slice_weight_rows: 行区间越界");
  }
  if (!w.quantized) {
    Tensor out({count, w.k}, DType::F32);
    const float* src = w.dense.f32();
    std::copy(src + static_cast<size_t>(begin) * w.k,
              src + static_cast<size_t>(begin + count) * w.k, out.f32());
    return LinearWeight::from_dense(std::move(out));
  }
  Tensor wq({count, w.q.k}, DType::I8);
  const int8_t* src = w.q.wq.i8();
  std::copy(src + static_cast<size_t>(begin) * w.q.k,
            src + static_cast<size_t>(begin + count) * w.q.k, wq.i8());
  std::vector<float> scale(w.q.scale.begin() + begin,
                           w.q.scale.begin() + begin + count);
  return LinearWeight::from_quant(QWeight(std::move(wq), std::move(scale)));
}

// 按行区间切稠密 2-D 张量（conv1d 权重压平后使用）。
Tensor slice_tensor_rows(const Tensor& t, int64_t begin, int64_t count) {
  if (t.dim() != 2) throw std::invalid_argument("slice_tensor_rows: 期望 2-D 张量");
  const int64_t k = t.shape()[1];
  if (begin < 0 || count <= 0 || begin + count > t.shape()[0]) {
    throw std::out_of_range("slice_tensor_rows: 行区间越界");
  }
  Tensor out({count, k}, DType::F32);
  const float* src = t.f32();
  std::copy(src + static_cast<size_t>(begin) * k,
            src + static_cast<size_t>(begin + count) * k, out.f32());
  return out;
}

}  // namespace

struct Qwen35::Impl {
  Qwen35Config cfg;
  std::string model_dir;
  int max_seq = 0;
  int rows = 1;
  ParallelConfig pc;  // 本 rank 的 TP / EP / PP 拓扑

  // PP 本地层区间 [layer_begin, layer_end)；embed / 输出头归属。
  int layer_begin = 0;
  int layer_end = 0;
  bool owns_embed = true;
  bool owns_head = true;

  TiedEmbedding embed;
  TiedEmbedding lm_head;
  bool head_tied = true;
  bool has_lm_head = false;
  RMSNorm final_norm;

  struct FullLayer {
    LinearWeight qkv;  // fused q_proj, k_proj, v_proj (N order: qg, k, v)
    LinearWeight o_proj;
    RMSNorm q_norm;
    RMSNorm k_norm;
    int local_nh = 0;   // TP 后本 rank 持有的 query 头数
    int local_nkv = 0;  // TP 后本 rank 持有的 KV 头数
  };

  struct LinearLayer {
    // fused in_proj_qkv, in_proj_z, in_proj_b, in_proj_a (N order)
    LinearWeight qkvzb_a;
    LinearWeight out_proj;
    RMSNormGated norm;
    Tensor conv_w;  // [conv_dim, kernel]
    std::vector<float> A_log;
    std::vector<float> dt_bias;
    std::vector<float> neg_expA;
    float qscale = 0.0f;
    int kdim = 0;
    int vdim = 0;
    int conv_dim = 0;
    int num_k = 0;
    int num_v = 0;
    int dk = 0;
    int dv = 0;
    int kernel = 0;
    int state_idx = -1;  // index into linear_states_ (per row)
  };

  struct Layer {
    std::string type;
    RMSNorm in_ln;
    RMSNorm post_ln;
    bool is_moe = false;
    // Dense MLP (gate + up fused, then down).
    LinearWeight gate_up;
    LinearWeight down;
    // SparseMoE block (cfg.num_experts > 0).
    LinearWeight router;          // [E, H] dense
    LinearWeight shared_gate_up;  // [2S, H] fused shared gate/up
    LinearWeight shared_down;      // [H, S]
    std::vector<float> shared_gate_w;  // [H] shared-expert gate weights
    int num_experts = 0;
    int top_k = 0;
    int inter = 0;          // routed expert intermediate I
    int shared_inter = 0;   // shared expert intermediate S
    // Dense expert stacks, row-major [E, N, K]:
    //   gate_up_stack [E, 2I, H], down_stack [E, H, I].
    // EP 下只保留本 rank 那段专家；TP 下栈内 N/K 已按 tp 切分。
    std::vector<float> gate_up_stack;
    std::vector<float> down_stack;
    int e_begin = 0;     // 本 rank 负责的全局专家号区间 [e_begin, e_end)
    int e_end = 0;
    int gu_row = 0;      // 每个专家 gate_up 元素数（TP 后 2*(I/tp)*H）
    int dn_row = 0;      // 每个专家 down 元素数（TP 后 H*(I/tp)）
    FullLayer full;
    LinearLayer lin;
  };

  std::vector<Layer> layers;

  // MTP (multi-token prediction) draft head, present when the checkpoint has
  // ``mtp.fc.weight``. Owns a second KV pool for its single full-attn layer.
  struct MTPHead {
    RMSNorm pre_emb;
    RMSNorm pre_hid;
    RMSNorm in_ln;
    RMSNorm post_ln;
    RMSNorm norm;
    LinearWeight fc;  // [H, 2H]
    FullLayer full;
    LinearWeight gate_up;
    LinearWeight down;
    int seq_len = 0;
  };
  std::unique_ptr<MTPHead> mtp;
  std::unique_ptr<PagedKVCache> mtp_kv;

  // 视觉塔：权重与配置在加载时保留，惰性建塔（对齐 Python ``enable_vision``）。
  VisionConfig vision_cfg;
  bool has_vision = false;
  WeightStore vision_weights;
  std::unique_ptr<VisionTower> tower;

  std::unique_ptr<PagedKVCache> kv;
  // Per global layer: full-attn pool layer index, -1 for linear-attention layers.
  std::vector<int> full_pool_of_layer;

  // Per-row linear-attention state.
  struct LinearState {
    std::vector<float> conv;        // [conv_dim, kernel-1]
    std::vector<float> recurrent;   // [num_v, dk, dv]
  };
  std::vector<LinearState> linear_states;  // rows * n_linear
  int n_linear = 0;

  // RoPE tables [max_seq, rotary_dim] fp32.
  std::vector<float> cos_table;
  std::vector<float> sin_table;
  // 共享频率轴 [half] 与 mRoPE T/H/W 频率数（多模态前向合成三轴 cos/sin 用）。
  std::vector<float> inv_freq;
  std::vector<int64_t> mrope_section;

  bool paging_enabled = false;

  // 可选设备常驻执行器（CoreX 稠密单卡快路径：权重/KV/线性状态全驻留显存）。
  std::unique_ptr<Qwen35DeviceRunner> dev_runner;
  bool dev_runner_tried = false;
  std::string dev_runner_backend;

  // q35pack（Qwen3.5-MoE 预打包 W4/INT8 格式）专用常驻主机缓冲与状态。
  bool pack_mode = false;
  bool pack_has_mtp_ = false;
  std::vector<uint8_t> pack_dense_bin_, pack_exp_bin_, pack_w4_bin_;
  Json pack_man_, pack_w4_man_;
  std::vector<std::unique_ptr<LinearWeight>> pack_lws_;
  std::vector<std::unique_ptr<std::vector<float>>> pack_vecs_;
  std::vector<Qwen35DeviceLayer> pack_spec_layers_;
  std::unique_ptr<LinearWeight> pack_embed_lw_, pack_lm_head_lw_;
  Qwen35MtpHostWeights pack_mtp_host_;
  Qwen35W4HostPair pack_lm_head_w4_;
  const float* pack_final_norm_ = nullptr;
  bool spec_expect_verify_ = false;
  bool spec_in_verify_ = false;
  bool spec_need_gdn_commit_ = false;

  // 可复用工作区，避免 (token, layer) 内层循环反复堆分配。
  std::vector<float> ws_fused, ws_conv_out, ws_q_pro, ws_k_pro, ws_v_pro;
  std::vector<float> ws_beta, ws_g, ws_delta_out, ws_gated;
  std::vector<float> ws_q_raw, ws_gate, ws_qn, ws_kn, ws_q_out, ws_k_out;
  std::vector<int8_t> ws_k_i8, ws_v_i8;
  std::vector<float> ws_k_s, ws_v_s, ws_attn_out, ws_gu;
  std::vector<int64_t> ws_slots;

  Qwen35DeviceRunner* maybe_dev_runner() {
    Backend& b = backend();
    const std::string bname = b.name();
    if (dev_runner && dev_runner_backend == bname) return dev_runner.get();
    if (dev_runner_tried && dev_runner_backend == bname) return nullptr;
    dev_runner.reset();
    dev_runner_tried = true;
    dev_runner_backend = bname;
    if (!paging_enabled || !pc.single() || !kv) return nullptr;
    if (pack_mode) {
      Qwen35DeviceSpec spec;
      spec.hidden = cfg.hidden_size;
      spec.vocab = cfg.vocab_size;
      spec.num_layers = cfg.num_hidden_layers;
      spec.nh = cfg.num_attention_heads;
      spec.nkv = cfg.num_key_value_heads;
      spec.hd = cfg.head_dim;
      spec.rotary_dim = cfg.rotary_dim;
      spec.max_seq = max_seq;
      spec.rows = rows;
      spec.n_linear = n_linear;
      spec.n_full = kv->n_layers();
      spec.rms_eps = kRmsEps;
      spec.attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
      spec.embed = pack_embed_lw_.get();
      spec.lm_head = pack_lm_head_lw_.get();
      spec.final_norm = pack_final_norm_;
      spec.cos_table = cos_table.data();
      spec.sin_table = sin_table.data();
      spec.kv = kv.get();
      spec.layers = pack_spec_layers_;
      spec.moe_pack_mode = true;
      spec.lm_head_w4 = pack_lm_head_w4_;
      spec.mtp = pack_mtp_host_;
      std::string err;
      dev_runner = create_corex_qwen35_runner(b, spec, &err);
      if (!dev_runner) {
        throw std::runtime_error("Qwen35 q35pack requires CoreX device runner: " + err);
      }
      return dev_runner.get();
    }
    for (const auto& l : layers) {
      if (l.is_moe || l.type.empty()) return nullptr;
    }
    Qwen35DeviceSpec spec;
    spec.hidden = cfg.hidden_size;
    spec.vocab = cfg.vocab_size;
    spec.num_layers = cfg.num_hidden_layers;
    spec.nh = cfg.num_attention_heads;
    spec.nkv = cfg.num_key_value_heads;
    spec.hd = cfg.head_dim;
    spec.rotary_dim = cfg.rotary_dim;
    spec.max_seq = max_seq;
    spec.rows = rows;
    spec.n_linear = n_linear;
    spec.n_full = kv->n_layers();
    spec.rms_eps = kRmsEps;
    spec.attn_scale = 1.0f / std::sqrt(static_cast<float>(cfg.head_dim));
    spec.embed = &embed.w;
    spec.lm_head = &lm_head.w;
    spec.final_norm = final_norm.gain.data();
    spec.cos_table = cos_table.data();
    spec.sin_table = sin_table.data();
    spec.kv = kv.get();
    spec.layers.reserve(layers.size());
    for (size_t li = 0; li < layers.size(); ++li) {
      const Layer& l = layers[li];
      Qwen35DeviceLayer dl;
      dl.is_linear = (l.type == "linear_attention");
      dl.in_ln = l.in_ln.gain.data();
      dl.post_ln = l.post_ln.gain.data();
      dl.gate_up = &l.gate_up;
      dl.down = &l.down;
      if (dl.is_linear) {
        dl.qkvzb_a = &l.lin.qkvzb_a;
        dl.lin_out_proj = &l.lin.out_proj;
        dl.lin_norm = l.lin.norm.gain.data();
        dl.conv_w = l.lin.conv_w.f32();
        dl.neg_expA = l.lin.neg_expA.data();
        dl.dt_bias = l.lin.dt_bias.data();
        dl.qscale = l.lin.qscale;
        dl.kdim = l.lin.kdim;
        dl.vdim = l.lin.vdim;
        dl.conv_dim = l.lin.conv_dim;
        dl.num_k = l.lin.num_k;
        dl.num_v = l.lin.num_v;
        dl.dk = l.lin.dk;
        dl.dv = l.lin.dv;
        dl.kernel = l.lin.kernel;
        dl.state_idx = l.lin.state_idx;
      } else {
        dl.qkv = &l.full.qkv;
        dl.o_proj = &l.full.o_proj;
        dl.q_norm = l.full.q_norm.gain.data();
        dl.k_norm = l.full.k_norm.gain.data();
        dl.pool_idx = full_pool_of_layer[li];
      }
      spec.layers.push_back(dl);
    }
    std::string err;
    dev_runner = create_corex_qwen35_runner(b, spec, &err);
    return dev_runner.get();
  }
};

// Config parsing

Qwen35Config Qwen35Config::from_json(const Json& text_config) {
  Qwen35Config c;
  c.hidden_size = text_config.get_int("hidden_size", 0);
  c.vocab_size = text_config.get_int("vocab_size", 0);
  c.num_hidden_layers = text_config.get_int("num_hidden_layers", 0);
  c.num_attention_heads = text_config.get_int("num_attention_heads", 0);
  c.num_key_value_heads = text_config.get_int("num_key_value_heads", 0);

  c.head_dim = text_config.get_int("head_dim", 0);
  if (c.head_dim <= 0) {
    if (c.num_attention_heads > 0) c.head_dim = c.hidden_size / c.num_attention_heads;
  }

  c.intermediate_size = text_config.get_int("intermediate_size", 0);

  c.linear_num_key_heads = text_config.get_int("linear_num_key_heads", 0);
  c.linear_num_value_heads = text_config.get_int("linear_num_value_heads", 0);
  c.linear_key_head_dim = text_config.get_int("linear_key_head_dim", 0);
  c.linear_value_head_dim = text_config.get_int("linear_value_head_dim", 0);
  c.linear_conv_kernel_dim = text_config.get_int("linear_conv_kernel_dim", 4);

  Json rope;
  if (text_config.contains("rope_parameters") && text_config["rope_parameters"].is_object()) {
    rope = text_config["rope_parameters"];
  } else {
    rope = text_config;
  }
  c.rope_theta = rope.get_number("rope_theta", 10000000.0);
  c.partial_rotary_factor = rope.get_number("partial_rotary_factor", 0.25);
  c.rotary_dim = static_cast<int>(static_cast<double>(c.head_dim) * c.partial_rotary_factor);

  c.tie_word_embeddings = text_config.get_bool("tie_word_embeddings", true);

  c.num_experts = text_config.get_int("num_experts", 0);
  c.num_experts_per_tok = text_config.get_int("num_experts_per_tok", 0);
  c.moe_intermediate_size = text_config.get_int("moe_intermediate_size", 0);
  c.shared_expert_intermediate_size = text_config.get_int("shared_expert_intermediate_size", 0);

  c.has_vision = text_config.contains("vision_config");
  c.has_mtp = text_config.contains("mtp") || text_config.contains("mtp.fc.weight");

  if (text_config.contains("layer_types") && text_config["layer_types"].is_array()) {
    for (const Json& t : text_config["layer_types"].items()) {
      const std::string s = t.as_string("");
      if (s != "linear_attention" && s != "full_attention") {
        throw std::runtime_error("Qwen35Config: unknown layer type '" + s + "'");
      }
      c.layer_types.push_back(s);
    }
  }
  if (static_cast<int>(c.layer_types.size()) != c.num_hidden_layers) {
    throw std::runtime_error("Qwen35Config: layer_types length (" +
                             std::to_string(c.layer_types.size()) + ") != num_hidden_layers (" +
                             std::to_string(c.num_hidden_layers) + ")");
  }

  if (c.num_experts > 0) {
    if (c.num_experts_per_tok <= 0) {
      throw std::runtime_error("Qwen35Config: MoE checkpoint needs num_experts_per_tok > 0");
    }
    if (c.moe_intermediate_size <= 0) {
      throw std::runtime_error("Qwen35Config: MoE checkpoint needs moe_intermediate_size > 0");
    }
    if (c.num_experts_per_tok > c.num_experts) {
      throw std::runtime_error("Qwen35Config: num_experts_per_tok (" +
                               std::to_string(c.num_experts_per_tok) + ") > num_experts (" +
                               std::to_string(c.num_experts) + ")");
    }
  }

  return c;
}

// Construction

void Qwen35::build(Impl& im, const Qwen35Config& cfg, WeightStore weights,
                   const std::string& model_dir, int max_seq, int rows,
                   const ParallelConfig& pc, const Json& vision_config) {
  im.cfg = cfg;
  im.model_dir = model_dir;
  im.max_seq = max_seq;
  im.rows = std::max(1, rows);
  im.pc = pc;

  // 保留视觉塔权重与配置；建塔推迟到第一次 ``image_embeds`` 调用。
  if (vision_config.is_object()) {
    im.vision_cfg = VisionConfig::from_json(vision_config);
    im.has_vision = cfg.has_vision;
    for (const std::string& k : weights.keys()) {
      if (k.rfind("model.visual.", 0) != 0) continue;
      if (weights.is_quantized(k)) {
        if (const QWeight* q = weights.find_quant(k)) im.vision_weights.put_quant(k, *q);
      } else {
        im.vision_weights.put_dense(k, weights.take_dense(k));
      }
    }
    weights.erase_prefix("model.visual.");
  } else {
    im.has_vision = false;
  }

  const int tp = pc.tp;
  const int tpr = pc.tp_rank();
  const int ep = pc.ep;
  const int epr = pc.ep_rank();
  const int pp = pc.pp;
  const int ppr = pc.pp_rank();

  // PP 层区间：层数除不尽时前面的段多拿一层（与 Python layer_range 一致）。
  {
    const int n = cfg.num_hidden_layers;
    const int size = n / pp;
    const int extra = n % pp;
    im.layer_begin = ppr * size + std::min(ppr, extra);
    im.layer_end = im.layer_begin + size + (ppr < extra ? 1 : 0);
  }
  im.owns_embed = (pp <= 1 || ppr == 0);
  im.owns_head = (pp <= 1 || ppr == pp - 1);

  const std::string base = "model.language_model.";
  if (im.owns_embed) {
    im.embed = TiedEmbedding::from_store(weights, join_path(base, "embed_tokens.weight"));
  }

  const bool has_lm_head = weights.has("lm_head.weight");
  im.has_lm_head = has_lm_head;
  im.cfg.has_lm_head = has_lm_head;
  if (im.owns_head) {
    if (has_lm_head) {
      im.lm_head = TiedEmbedding::from_store(weights, "lm_head.weight");
      im.head_tied = false;
    } else {
      // 绑定词嵌入：末段未必持有 embed（PP 下 embed 在 rank0），这里直接把
      // embed_tokens 权重复制到 lm_head，避免空头产生全零 logits。
      im.lm_head = TiedEmbedding::from_store(weights, join_path(base, "embed_tokens.weight"));
      im.head_tied = true;
    }
    im.final_norm = RMSNorm::from_zero_centered(weights.tensor(join_path(base, "norm.weight")));
  }

  int full_idx = 0;
  int lin_idx = 0;
  for (int i = 0; i < cfg.num_hidden_layers; ++i) {
    Impl::Layer layer;
    const std::string p = join_path(base, "layers." + std::to_string(i) + ".");
    layer.type = cfg.layer_types[i];

    // PP 非本段的层不读权重：层对象留空（type 清空），前向与状态初始化都会跳过。
    // 占位池索引保持与全局层号对齐，避免前向按 li 越界。
    if (i < im.layer_begin || i >= im.layer_end) {
      layer.type.clear();
      im.layers.push_back(std::move(layer));
      im.full_pool_of_layer.push_back(-1);
      continue;
    }

    layer.in_ln = RMSNorm::from_zero_centered(weights.tensor(join_path(p, "input_layernorm.weight")));
    layer.post_ln = RMSNorm::from_zero_centered(
        weights.tensor(join_path(p, "post_attention_layernorm.weight")));

    if (cfg.num_experts > 0) {
      layer.is_moe = true;
      const int H = cfg.hidden_size;
      const int E = cfg.num_experts;
      const int I = cfg.moe_intermediate_size;
      layer.num_experts = E;
      layer.top_k = cfg.num_experts_per_tok;
      layer.inter = I;
      // 路由器与共享专家在所有 rank 上各留一份：各 rank 必须选出同一批专家，
      // 否则按子集归约出来的 MoE 输出是错的。
      layer.router = proj(weights, join_path(p, "mlp.gate.weight"));
      LinearWeight shared_gate = proj(weights, join_path(p, "mlp.shared_expert.gate_proj.weight"));
      LinearWeight shared_up = proj(weights, join_path(p, "mlp.shared_expert.up_proj.weight"));
      if (tp > 1) {
        // gate / up 各自按输出维切，再拼接；不能先拼接再沿 N 切（会把 gate、up
        // 整段错配到不同 rank）。
        shared_gate = shard_column(shared_gate, tpr, tp);
        shared_up = shard_column(shared_up, tpr, tp);
      }
      layer.shared_gate_up = LinearWeight::concat({shared_gate, shared_up});
      layer.shared_down = proj(weights, join_path(p, "mlp.shared_expert.down_proj.weight"));
      if (tp > 1) layer.shared_down = shard_row(layer.shared_down, tpr, tp);
      layer.shared_gate_w = dense_f32(weights, join_path(p, "mlp.shared_expert_gate.weight"));
      layer.shared_inter = static_cast<int>(layer.shared_down.k);

      // 先把整栈读成稠密向量，再按 EP 切专家号、按 TP 切栈内 N/K。
      std::vector<float> gu_full;
      std::vector<float> dn_full;
      const std::string gu_stack = join_path(p, "mlp.experts.gate_up_stack");
      if (weights.has(gu_stack)) {
        gu_full = dense_f32(weights, gu_stack);
        dn_full = dense_f32(weights, join_path(p, "mlp.experts.down_stack"));
      } else {
        gu_full.assign(static_cast<size_t>(E) * 2 * I * H, 0.0f);
        dn_full.assign(static_cast<size_t>(E) * H * I, 0.0f);
        for (int e = 0; e < E; ++e) {
          const std::string ep_dir = join_path(p, "mlp.experts." + std::to_string(e) + ".");
          std::vector<float> gate = dense_f32(weights, join_path(ep_dir, "gate_proj.weight"));
          std::vector<float> up = dense_f32(weights, join_path(ep_dir, "up_proj.weight"));
          std::vector<float> down = dense_f32(weights, join_path(ep_dir, "down_proj.weight"));
          float* gu = gu_full.data() + static_cast<size_t>(e) * 2 * I * H;
          std::memcpy(gu, gate.data(), static_cast<size_t>(I) * H * sizeof(float));
          std::memcpy(gu + static_cast<size_t>(I) * H, up.data(),
                      static_cast<size_t>(I) * H * sizeof(float));
          std::memcpy(dn_full.data() + static_cast<size_t>(e) * H * I,
                      down.data(), static_cast<size_t>(H) * I * sizeof(float));
        }
      }

      // EP 专家区间：连续切分，本段首专家可直接按栈首轴读一段。
      const int e_local = E / ep;
      layer.e_begin = epr * e_local;
      layer.e_end = layer.e_begin + e_local;
      const int I_tp = tp > 1 ? I / tp : I;
      layer.gu_row = 2 * I_tp * H;
      layer.dn_row = H * I_tp;
      layer.gate_up_stack.assign(static_cast<size_t>(e_local) * layer.gu_row, 0.0f);
      layer.down_stack.assign(static_cast<size_t>(e_local) * layer.dn_row, 0.0f);
      for (int j = 0; j < e_local; ++j) {
        const int e = layer.e_begin + j;
        const float* gu_src = gu_full.data() + static_cast<size_t>(e) * 2 * I * H;
        float* gu_dst = layer.gate_up_stack.data() + static_cast<size_t>(j) * layer.gu_row;
        const float* dn_src = dn_full.data() + static_cast<size_t>(e) * H * I;
        float* dn_dst = layer.down_stack.data() + static_cast<size_t>(j) * layer.dn_row;
        for (int ii = 0; ii < I_tp; ++ii) {
          // gate 与 up 两段沿输出维（I 行）切：取本 rank 对应的中间通道区间
          // [tpr*I_tp, (tpr+1)*I_tp)，不能每个 rank 都拷前 I_tp 行。
          const int gi = tpr * I_tp + ii;
          std::copy(gu_src + static_cast<size_t>(gi) * H,
                    gu_src + static_cast<size_t>(gi + 1) * H,
                    gu_dst + static_cast<size_t>(ii) * H);
          std::copy(gu_src + static_cast<size_t>(I + gi) * H,
                    gu_src + static_cast<size_t>(I + gi + 1) * H,
                    gu_dst + static_cast<size_t>(I_tp + ii) * H);
        }
        // down 是行并行：沿输入维（K=I 列）切，按列拷到本地 I_tp 宽，
        // 不能按行切（否则通道错位）。
        for (int h = 0; h < H; ++h) {
          std::copy(dn_src + h * I + tpr * I_tp, dn_src + h * I + (tpr + 1) * I_tp,
                    dn_dst + h * I_tp);
        }
      }
    } else {
      LinearWeight gate = proj(weights, join_path(p, "mlp.gate_proj.weight"));
      LinearWeight up = proj(weights, join_path(p, "mlp.up_proj.weight"));
      if (tp > 1) {
        // gate / up 各自按输出维切后再拼接（同 shared expert 的处理）。
        gate = shard_column(gate, tpr, tp);
        up = shard_column(up, tpr, tp);
      }
      layer.gate_up = LinearWeight::concat({gate, up});
      layer.down = proj(weights, join_path(p, "mlp.down_proj.weight"));
      if (tp > 1) layer.down = shard_row(layer.down, tpr, tp);
    }

    if (layer.type == "linear_attention") {
      Impl::LinearLayer& lin = layer.lin;
      auto qkv = proj(weights, join_path(p, "linear_attn.in_proj_qkv.weight"));
      auto z = proj(weights, join_path(p, "linear_attn.in_proj_z.weight"));
      auto b = proj(weights, join_path(p, "linear_attn.in_proj_b.weight"));
      auto a = proj(weights, join_path(p, "linear_attn.in_proj_a.weight"));
      const int kdim_tot = cfg.linear_num_key_heads * cfg.linear_key_head_dim;
      const int vdim_tot = cfg.linear_num_value_heads * cfg.linear_value_head_dim;
      const int num_k_local = cfg.linear_num_key_heads / tp;
      const int num_v_local = cfg.linear_num_value_heads / tp;
      const int kdim_local = num_k_local * cfg.linear_key_head_dim;
      const int vdim_local = num_v_local * cfg.linear_value_head_dim;
      if (tp > 1 && (cfg.linear_num_key_heads % tp != 0 ||
                     cfg.linear_num_value_heads % tp != 0)) {
        throw std::runtime_error(
            "Qwen35: linear attention heads 不能被 tp 整除: num_k=" +
            std::to_string(cfg.linear_num_key_heads) + " num_v=" +
            std::to_string(cfg.linear_num_value_heads) + " tp=" + std::to_string(tp));
      }
      if (tp > 1) {
        // in_proj_qkv 是 q/k/v 三段融合矩阵：必须按段内的头区间切，不能整块等分。
        auto q_part = slice_weight_rows(qkv, static_cast<int64_t>(tpr) * kdim_local,
                                        kdim_local);
        auto k_part = slice_weight_rows(
            qkv, static_cast<int64_t>(kdim_tot) + tpr * kdim_local, kdim_local);
        auto v_part = slice_weight_rows(
            qkv, static_cast<int64_t>(2 * kdim_tot) + tpr * vdim_local, vdim_local);
        qkv = LinearWeight::concat({q_part, k_part, v_part});
        z = shard_column(z, tpr, tp);
        b = shard_column(b, tpr, tp);
        a = shard_column(a, tpr, tp);
      }
      lin.qkvzb_a = LinearWeight::concat({qkv, z, b, a});
      lin.out_proj = proj(weights, join_path(p, "linear_attn.out_proj.weight"));
      if (tp > 1) lin.out_proj = shard_row(lin.out_proj, tpr, tp);

      // Gated RMSNorm 权重是逐 dv 通道的，与 value 头数无关：TP 只切头，dv 段在
      // 各 rank 完整保留，不能再按 tp 切（否则归一化越界、输出错乱）。
      const Tensor& nw = weights.tensor(join_path(p, "linear_attn.norm.weight"));
      lin.norm.gain = nw.to_f32_vec();
      lin.norm.width = lin.norm.gain.size();

      const Tensor& conv = weights.tensor(join_path(p, "linear_attn.conv1d.weight"));
      int64_t kernel = cfg.linear_conv_kernel_dim;
      if (conv.dim() == 3) kernel = conv.shape()[2];
      // 先压平成 2-D [conv_dim, kernel]；TP 时 conv 通道顺序同样是 q/k/v 三段，
      // 按三段分别切再拼回本地 [conv_dim_local, kernel]。
      Tensor conv2d = Tensor::from_f32(conv.to_f32_vec(), {conv.shape()[0], kernel});
      if (tp > 1) {
        const int64_t local_conv_dim = 2 * kdim_local + vdim_local;
        Tensor local({local_conv_dim, kernel}, DType::F32);
        float* dst = local.f32();
        auto copy_rows = [&](int64_t src_begin, int64_t rows) {
          const float* src = conv2d.f32() + static_cast<size_t>(src_begin) * kernel;
          std::copy(src, src + static_cast<size_t>(rows) * kernel, dst);
          dst += static_cast<size_t>(rows) * kernel;
        };
        copy_rows(static_cast<int64_t>(tpr) * kdim_local, kdim_local);
        copy_rows(static_cast<int64_t>(kdim_tot) + tpr * kdim_local, kdim_local);
        copy_rows(static_cast<int64_t>(2 * kdim_tot) + tpr * vdim_local, vdim_local);
        lin.conv_w = std::move(local);
      } else {
        lin.conv_w = std::move(conv2d);
      }

      lin.A_log = weights.tensor(join_path(p, "linear_attn.A_log")).to_f32_vec();
      lin.dt_bias = weights.tensor(join_path(p, "linear_attn.dt_bias")).to_f32_vec();
      if (tp > 1) {
        const int nv_l = static_cast<int>(lin.A_log.size()) / tp;
        lin.A_log.assign(lin.A_log.begin() + tpr * nv_l,
                         lin.A_log.begin() + (tpr + 1) * nv_l);
        lin.dt_bias.assign(lin.dt_bias.begin() + tpr * nv_l,
                           lin.dt_bias.begin() + (tpr + 1) * nv_l);
      }
      lin.neg_expA.resize(lin.A_log.size());
      for (size_t j = 0; j < lin.A_log.size(); ++j) {
        lin.neg_expA[j] = -std::exp(lin.A_log[j]);
      }

      lin.num_k = cfg.linear_num_key_heads / tp;
      lin.num_v = cfg.linear_num_value_heads / tp;
      lin.dk = cfg.linear_key_head_dim;
      lin.dv = cfg.linear_value_head_dim;
      lin.kernel = static_cast<int>(kernel);
      lin.kdim = lin.num_k * lin.dk;
      lin.vdim = lin.num_v * lin.dv;
      lin.conv_dim = 2 * lin.kdim + lin.vdim;
      lin.qscale = 1.0f / std::sqrt(static_cast<float>(lin.dk));
      lin.state_idx = lin_idx++;
      im.full_pool_of_layer.push_back(-1);
    } else {
      Impl::FullLayer& full = layer.full;
      auto q = proj(weights, join_path(p, "self_attn.q_proj.weight"));
      auto k = proj(weights, join_path(p, "self_attn.k_proj.weight"));
      auto v = proj(weights, join_path(p, "self_attn.v_proj.weight"));
      if (tp > 1) {
        q = shard_column(q, tpr, tp);
        k = shard_column(k, tpr, tp);
        v = shard_column(v, tpr, tp);
      }
      full.qkv = LinearWeight::concat({q, k, v});
      full.o_proj = proj(weights, join_path(p, "self_attn.o_proj.weight"));
      if (tp > 1) full.o_proj = shard_row(full.o_proj, tpr, tp);
      full.q_norm = RMSNorm::from_zero_centered(
          weights.tensor(join_path(p, "self_attn.q_norm.weight")));
      full.k_norm = RMSNorm::from_zero_centered(
          weights.tensor(join_path(p, "self_attn.k_norm.weight")));
      full.local_nh = cfg.num_attention_heads / tp;
      full.local_nkv = cfg.num_key_value_heads / tp;
      im.full_pool_of_layer.push_back(full_idx++);
    }

    im.layers.push_back(std::move(layer));
  }

  im.n_linear = lin_idx;

  // MTP draft head (single full-attn layer + MLP tied to the main embedding).
  // 草稿头尚未接入 TP/PP 切分；并行拓扑下若直接加载会静默算错，明确拒绝。
  if (weights.has("mtp.fc.weight") && (tp > 1 || pp > 1)) {
    throw std::runtime_error(
        "Qwen35: MTP 草稿头尚未接入 TP/EP/PP 切分，请暂时仅在单卡下启用投机解码");
  }
  if (weights.has("mtp.fc.weight")) {
    auto m = std::make_unique<Impl::MTPHead>();
    m->pre_emb = RMSNorm::from_zero_centered(
        weights.tensor("mtp.pre_fc_norm_embedding.weight"));
    m->pre_hid = RMSNorm::from_zero_centered(
        weights.tensor("mtp.pre_fc_norm_hidden.weight"));
    m->fc = proj(weights, "mtp.fc.weight");
    m->in_ln = RMSNorm::from_zero_centered(
        weights.tensor("mtp.layers.0.input_layernorm.weight"));
    m->post_ln = RMSNorm::from_zero_centered(
        weights.tensor("mtp.layers.0.post_attention_layernorm.weight"));
    m->full.qkv = LinearWeight::concat(
        {proj(weights, "mtp.layers.0.self_attn.q_proj.weight"),
         proj(weights, "mtp.layers.0.self_attn.k_proj.weight"),
         proj(weights, "mtp.layers.0.self_attn.v_proj.weight")});
    m->full.o_proj = proj(weights, "mtp.layers.0.self_attn.o_proj.weight");
    m->full.q_norm = RMSNorm::from_zero_centered(
        weights.tensor("mtp.layers.0.self_attn.q_norm.weight"));
    m->full.k_norm = RMSNorm::from_zero_centered(
        weights.tensor("mtp.layers.0.self_attn.k_norm.weight"));
    m->gate_up = LinearWeight::concat(
        {proj(weights, "mtp.layers.0.mlp.gate_proj.weight"),
         proj(weights, "mtp.layers.0.mlp.up_proj.weight")});
    m->down = proj(weights, "mtp.layers.0.mlp.down_proj.weight");
    m->norm = RMSNorm::from_zero_centered(weights.tensor("mtp.norm.weight"));
    im.mtp = std::move(m);
  }
}

Qwen35::Qwen35(const std::string& model_dir, int max_seq, bool quant, int rows)
    : Qwen35(model_dir, max_seq, quant, rows, parallel_config_from_env()) {}

Qwen35::Qwen35(const std::string& model_dir, int max_seq, bool quant, int rows,
               const ParallelConfig& pc) {
  impl_ = std::make_unique<Impl>();
  impl_->model_dir = model_dir;
  impl_->max_seq = max_seq;
  impl_->rows = std::max(1, rows);

  Json root;
  try {
    root = Json::parse_file(model_dir + "/config.json");
  } catch (const std::exception& e) {
    throw std::runtime_error("Qwen35: cannot read config.json in " + model_dir + ": " + e.what());
  }
  const Json& tc = root.contains("text_config") && root["text_config"].is_object()
                      ? root["text_config"]
                      : root;
  Qwen35Config cfg = Qwen35Config::from_json(tc);

  // vision_config 可能在根级，也可能嵌在 text_config 内；两处都查。
  const Json& vc = root.contains("vision_config") ? root["vision_config"]
                     : (tc.contains("vision_config") ? tc["vision_config"] : Json());
  cfg.has_vision = vc.is_object();

  const std::string pack_manifest = model_dir + "/manifest.json";
  if (std::filesystem::exists(pack_manifest)) {
    Json m = Json::parse_file(pack_manifest);
    if (m.get_string("format", "") == "coffin-qwen35-moe-pack-v1") {
      impl_->pc = pc;
      if (!pc.single()) {
        throw std::runtime_error("Qwen35 q35pack currently supports single-card only");
      }
      if (!load_q35pack(model_dir, cfg)) {
        throw std::runtime_error("Qwen35: failed to load q35pack at " + model_dir);
      }
      return;
    }
  }

  WeightStore ws = load_weights(model_dir, quant,
                                 {"model.language_model.", "lm_head.", "mtp.", "model.visual."});
  build(*impl_, cfg, std::move(ws), model_dir, max_seq, rows, pc, vc);
}

Qwen35::Qwen35(const Qwen35Config& cfg, WeightStore weights,
               const std::string& model_dir, int max_seq, int rows)
    : Qwen35(cfg, std::move(weights), model_dir, max_seq, rows, parallel_config_from_env()) {}

Qwen35::Qwen35(const Qwen35Config& cfg, WeightStore weights,
               const std::string& model_dir, int max_seq, int rows,
               const ParallelConfig& pc) {
  impl_ = std::make_unique<Impl>();
  Json empty;
  build(*impl_, cfg, std::move(weights), model_dir, max_seq, rows, pc, empty);
}

Qwen35::~Qwen35() = default;

// Metadata

int Qwen35::vocab_size() const { return impl_->cfg.vocab_size; }
int Qwen35::max_seq() const { return impl_->max_seq; }
int Qwen35::num_layers() const { return impl_->cfg.num_hidden_layers; }
std::string Qwen35::model_dir() const { return impl_->model_dir; }

// Vision tower

bool Qwen35::has_vision() const { return impl_->has_vision; }

const VisionConfig& Qwen35::vision_config() const { return impl_->vision_cfg; }

void Qwen35::enable_vision(bool quant) {
  Impl& im = *impl_;
  if (!im.has_vision) {
    throw std::runtime_error("this checkpoint has no vision_config");
  }
  if (!im.tower) {
    if (im.vision_weights.keys().empty()) {
      throw std::runtime_error("vision tower weights were not loaded (model.visual.*)");
    }
    im.tower.reset(new VisionTower(im.vision_cfg, std::move(im.vision_weights)));
  }
  (void)quant;
}

std::vector<float> Qwen35::image_embeds(const std::vector<float>& pixel_values,
                                        const std::vector<int>& grid_thw) {
  if (!impl_->tower) {
    throw std::runtime_error("vision tower not enabled (enable_vision())");
  }
  return impl_->tower->forward(pixel_values, grid_thw);
}

// Paging / state

bool Qwen35::load_q35pack(const std::string& dir, const Qwen35Config& cfg_in) {
  Impl& im = *impl_;
  im.cfg = cfg_in;
  im.cfg.has_vision = false;
  im.model_dir = dir;
  im.layer_begin = 0;
  im.layer_end = im.cfg.num_hidden_layers;
  im.owns_embed = true;
  im.owns_head = true;
  im.has_vision = false;
  im.pack_mode = true;
  im.pack_man_ = Json::parse_file(dir + "/manifest.json");

  im.pack_dense_bin_ = read_bin_bytes(dir + "/dense.bin");
  im.pack_exp_bin_ = read_bin_bytes(dir + "/experts_w4.bin");
  const bool has_dw4 = std::filesystem::exists(dir + "/dense_w4_manifest.json");
  if (has_dw4) {
    im.pack_w4_man_ = Json::parse_file(dir + "/dense_w4_manifest.json");
    im.pack_w4_bin_ = read_bin_bytes(dir + "/dense_w4.bin");
  }

  const Json& dtensors = im.pack_man_["tensors"];

  auto bin_ptr = [](const std::vector<uint8_t>& bin, const Json& e, const char* tag) -> const uint8_t* {
    const int64_t off = e.get_int64("offset", -1);
    const int64_t nb = e.get_int64("bytes", -1);
    if (off < 0 || nb < 0 || static_cast<uint64_t>(off) + static_cast<uint64_t>(nb) >
                                static_cast<uint64_t>(bin.size())) {
      throw std::runtime_error(std::string("q35pack manifest entry out of bounds: ") + tag);
    }
    return bin.data() + off;
  };

  auto f32_ptr = [&](const std::string& name) -> const float* {
    const Json& e = dtensors.at(name);
    const int64_t nb = e.get_int64("bytes", 0);
    std::vector<float> v(static_cast<size_t>(nb) / sizeof(float));
    if (nb > 0) std::memcpy(v.data(), bin_ptr(im.pack_dense_bin_, e, name.c_str()), nb);
    im.pack_vecs_.push_back(std::make_unique<std::vector<float>>(std::move(v)));
    return im.pack_vecs_.back()->data();
  };

  auto lw_i8_raw = [&](const std::string& name) -> std::unique_ptr<LinearWeight> {
    const Json& eq = dtensors.at(name + ".q");
    const Json& es = dtensors.at(name + ".s");
    const auto& sh = eq["shape"];
    const int64_t N = sh[0].as_int64();
    const int64_t K = sh[1].as_int64();
    Tensor wq({N, K}, DType::I8);
    std::memcpy(wq.i8(), bin_ptr(im.pack_dense_bin_, eq, name.c_str()),
                static_cast<size_t>(N * K));
    std::vector<float> sc(static_cast<size_t>(N));
    std::memcpy(sc.data(), bin_ptr(im.pack_dense_bin_, es, (name + ".s").c_str()),
                static_cast<size_t>(N) * sizeof(float));
    LinearWeight lw = LinearWeight::from_quant(QWeight(std::move(wq), std::move(sc)));
    return std::make_unique<LinearWeight>(std::move(lw));
  };

  auto lw_i8 = [&](const std::string& name) -> const LinearWeight* {
    im.pack_lws_.push_back(lw_i8_raw(name));
    return im.pack_lws_.back().get();
  };

  auto w4_from = [&](const Json& man, const std::vector<uint8_t>& bin,
                    const std::string& name) -> Qwen35W4HostPair {
    Qwen35W4HostPair p;
    if (bin.empty() || !man.contains("tensors")) return p;
    const Json& tm = man["tensors"];
    if (!tm.contains(name + ".w4") || !tm.contains(name + ".gs")) return p;
    const Json& ew = tm[name + ".w4"];
    const Json& eg = tm[name + ".gs"];
    p.w = reinterpret_cast<const uint32_t*>(bin_ptr(bin, ew, name.c_str()));
    p.gs = reinterpret_cast<const uint16_t*>(bin_ptr(bin, eg, name.c_str()));
    return p;
  };
  auto w4_dw = [&](const std::string& name) -> Qwen35W4HostPair {
    return w4_from(im.pack_w4_man_, im.pack_w4_bin_, name);
  };

  const int H = im.cfg.hidden_size;
  const int E = im.cfg.num_experts;
  const int top_k = im.cfg.num_experts_per_tok;
  const int I = im.cfg.moe_intermediate_size;
  const int S = im.cfg.shared_expert_intermediate_size;

  auto moe_host = [&](const std::string& tag) -> Qwen35MoeHostWeights {
    Qwen35MoeHostWeights m;
    m.enabled = true;
    m.E = E;
    m.top_k = top_k;
    m.I = I;
    m.S = S;
    m.router = f32_ptr(tag + ".router");
    m.shared_gu = lw_i8(tag + ".shared_gu");
    m.shared_down = lw_i8(tag + ".shared_down");
    m.shared_gu_w4 = w4_dw(tag + ".shared_gu");
    m.shared_down_w4 = w4_dw(tag + ".shared_down");
    m.shared_gate = f32_ptr(tag + ".shared_gate");
    const std::string ep = tag + ".exp.";
    m.gu_w4 = bin_ptr(im.pack_exp_bin_, dtensors.at(ep + "gu_w4"), ep.c_str());
    m.gu_gs = bin_ptr(im.pack_exp_bin_, dtensors.at(ep + "gu_gs"), ep.c_str());
    m.dn_w4 = bin_ptr(im.pack_exp_bin_, dtensors.at(ep + "dn_w4"), ep.c_str());
    m.dn_gs = bin_ptr(im.pack_exp_bin_, dtensors.at(ep + "dn_gs"), ep.c_str());
    return m;
  };

  im.pack_embed_lw_ = lw_i8_raw("embed_tokens");
  im.pack_lm_head_lw_ = lw_i8_raw("lm_head");
  im.pack_final_norm_ = f32_ptr("final_norm");
  im.pack_lm_head_w4_ = w4_dw("lm_head");

  im.layers.resize(im.cfg.num_hidden_layers);
  im.pack_spec_layers_.resize(im.cfg.num_hidden_layers);
  im.full_pool_of_layer.assign(im.cfg.num_hidden_layers, -1);
  int full_idx = 0;
  int lin_idx = 0;
  for (int li = 0; li < im.cfg.num_hidden_layers; ++li) {
    const std::string lt = im.cfg.layer_types[li];
    const std::string tag = "l" + std::to_string(li);
    Impl::Layer& layer = im.layers[li];
    layer.type = lt;
    layer.is_moe = false;  // CPU MoE 栈不装载，MoE 由 pack runner 直接消费

    Qwen35DeviceLayer& dl = im.pack_spec_layers_[li];
    dl.is_linear = (lt == "linear_attention");
    dl.in_ln = f32_ptr(tag + ".in_ln");
    dl.post_ln = f32_ptr(tag + ".post_ln");
    dl.moe = moe_host(tag);
    dl.gate_up = dl.moe.shared_gu;   // 仅用于 runner 内 shared 尺寸兜底
    dl.down = dl.moe.shared_down;
    if (dl.is_linear) {
      layer.lin.kdim = im.cfg.linear_num_key_heads * im.cfg.linear_key_head_dim;
      layer.lin.vdim = im.cfg.linear_num_value_heads * im.cfg.linear_value_head_dim;
      layer.lin.conv_dim = 2 * layer.lin.kdim + layer.lin.vdim;
      layer.lin.num_k = im.cfg.linear_num_key_heads;
      layer.lin.num_v = im.cfg.linear_num_value_heads;
      layer.lin.dk = im.cfg.linear_key_head_dim;
      layer.lin.dv = im.cfg.linear_value_head_dim;
      layer.lin.kernel = im.cfg.linear_conv_kernel_dim;
      layer.lin.state_idx = lin_idx;
      dl.kdim = layer.lin.kdim;
      dl.vdim = layer.lin.vdim;
      dl.conv_dim = layer.lin.conv_dim;
      dl.num_k = layer.lin.num_k;
      dl.num_v = layer.lin.num_v;
      dl.dk = layer.lin.dk;
      dl.dv = layer.lin.dv;
      dl.kernel = layer.lin.kernel;
      dl.state_idx = lin_idx++;
      dl.qscale = 1.0f / std::sqrt(static_cast<float>(dl.dk));
      dl.qkvzb_a = lw_i8(tag + ".qkvzb_a");
      dl.lin_out_proj = lw_i8(tag + ".lin_out");
      dl.lin_norm = f32_ptr(tag + ".lin_norm");
      dl.conv_w = f32_ptr(tag + ".conv_w");
      dl.neg_expA = f32_ptr(tag + ".neg_expA");
      dl.dt_bias = f32_ptr(tag + ".dt_bias");
      dl.qkvzb_a_w4 = w4_dw(tag + ".qkvzb_a");
      dl.lin_out_w4 = w4_dw(tag + ".lin_out");
    } else {
      dl.qkv = lw_i8(tag + ".qkv");
      dl.o_proj = lw_i8(tag + ".o_proj");
      dl.q_norm = f32_ptr(tag + ".q_norm");
      dl.k_norm = f32_ptr(tag + ".k_norm");
      dl.pool_idx = full_idx;
      im.full_pool_of_layer[li] = full_idx++;
      dl.qkv_w4 = w4_dw(tag + ".qkv");
      dl.o_proj_w4 = w4_dw(tag + ".o_proj");
    }
  }
  im.n_linear = lin_idx;
  (void)H;

  if (im.pack_man_.get_bool("has_mtp", false)) {
    Qwen35MtpHostWeights pm;
    pm.enabled = true;
    pm.fc = lw_i8("mtp.fc");
    pm.qkv = lw_i8("mtp.qkv");
    pm.o_proj = lw_i8("mtp.o_proj");
    pm.pre_emb = f32_ptr("mtp.pre_emb");
    pm.pre_hid = f32_ptr("mtp.pre_hid");
    pm.in_ln = f32_ptr("mtp.in_ln");
    pm.post_ln = f32_ptr("mtp.post_ln");
    pm.q_norm = f32_ptr("mtp.q_norm");
    pm.k_norm = f32_ptr("mtp.k_norm");
    pm.norm = f32_ptr("mtp.norm");
    pm.moe = moe_host("mtp");
    im.pack_mtp_host_ = pm;
    im.pack_has_mtp_ = true;
  }
  return true;
}

void Qwen35::enable_paging(int num_blocks, int block_size, int rows) {
  Impl& im = *impl_;
  im.rows = std::max(1, rows);

  int n_full = 0;
  for (int v : im.full_pool_of_layer) if (v >= 0) ++n_full;
  // TP 下本 rank 只持有局部 KV 头数：KV 池必须按局部 nkv 分配，否则注意力
  // 按全局 nkv 步长寻址会读错槽位。
  const int pool_nkv = im.pc.tp > 1
                           ? im.cfg.num_key_value_heads / im.pc.tp
                           : im.cfg.num_key_value_heads;
  im.kv.reset(new PagedKVCache(n_full, pool_nkv, im.cfg.head_dim,
                               num_blocks, block_size, im.max_seq, im.rows));
  if (im.mtp) {
    im.mtp_kv.reset(new PagedKVCache(1, im.cfg.num_key_value_heads, im.cfg.head_dim,
                                     num_blocks, block_size, im.max_seq, 1));
  }

  im.linear_states.assign(static_cast<size_t>(im.rows) * static_cast<size_t>(im.n_linear),
                          Impl::LinearState{});
  for (int li = 0; li < static_cast<int>(im.layers.size()); ++li) {
    const Impl::LinearLayer& lin = im.layers[li].lin;
    if (im.layers[li].type != "linear_attention") continue;
    for (int r = 0; r < im.rows; ++r) {
      Impl::LinearState& st = im.linear_states[r * im.n_linear + lin.state_idx];
      st.conv.assign(static_cast<size_t>(lin.conv_dim) * (lin.kernel - 1), 0.0f);
      st.recurrent.assign(static_cast<size_t>(lin.num_v) * lin.dk * lin.dv, 0.0f);
    }
  }

  // Build the RoPE tables [max_seq, rotary_dim] (cat(half, half) layout).
  const int rot = im.cfg.rotary_dim;
  im.cos_table.assign(static_cast<size_t>(im.max_seq) * rot, 0.0f);
  im.sin_table.assign(static_cast<size_t>(im.max_seq) * rot, 0.0f);
  const int half = rot / 2;
  im.inv_freq.assign(half, 0.0f);
  im.mrope_section = {11, 11, 10};
  for (int j = 0; j < half; ++j) {
    // inv_freq[j] = theta^-(2j/rotary_dim) = theta^-(j/half), matching ops.rope.
    const double freq = static_cast<double>(j) / static_cast<double>(half);
    im.inv_freq[j] = static_cast<float>(1.0 / std::pow(im.cfg.rope_theta, freq));
  }
  for (int t = 0; t < im.max_seq; ++t) {
    for (int j = 0; j < half; ++j) {
      const float f = static_cast<float>(t) * im.inv_freq[j];
      im.cos_table[t * rot + j] = std::cos(f);
      im.sin_table[t * rot + j] = std::sin(f);
      im.cos_table[t * rot + half + j] = im.cos_table[t * rot + j];
      im.sin_table[t * rot + half + j] = im.sin_table[t * rot + j];
    }
  }

  im.paging_enabled = true;
  im.dev_runner.reset();
  im.dev_runner_tried = false;
}

PagedKVCache* Qwen35::paged_kv() { return impl_->kv.get(); }

void Qwen35::reset() {
  Impl& im = *impl_;
  im.spec_expect_verify_ = false;
  im.spec_in_verify_ = false;
  im.spec_need_gdn_commit_ = false;
  for (int r = 0; r < im.rows; ++r) {
    if (im.kv) im.kv->reset_row_table(r);
    for (int j = 0; j < im.n_linear; ++j) {
      Impl::LinearState& st = im.linear_states[r * im.n_linear + j];
      std::fill(st.conv.begin(), st.conv.end(), 0.0f);
      std::fill(st.recurrent.begin(), st.recurrent.end(), 0.0f);
    }
  }
  if (im.dev_runner) im.dev_runner->reset_all();
  if (im.mtp) {
    im.mtp->seq_len = 0;
    if (im.mtp_kv) im.mtp_kv->reset_row_table(0);
  }
}

void Qwen35::reset_row(int row) {
  Impl& im = *impl_;
  if (row < 0 || row >= im.rows) throw std::out_of_range("Qwen35::reset_row: row out of range");
  if (im.kv) im.kv->reset_row_table(row);
  for (int j = 0; j < im.n_linear; ++j) {
    Impl::LinearState& st = im.linear_states[row * im.n_linear + j];
    std::fill(st.conv.begin(), st.conv.end(), 0.0f);
    std::fill(st.recurrent.begin(), st.recurrent.end(), 0.0f);
  }
  if (im.dev_runner) im.dev_runner->reset_row(row);
}

LinearStateSnapshot Qwen35::snapshot_linear_state(int row) {
  Impl& im = *impl_;
  if (row < 0 || row >= im.rows) {
    throw std::out_of_range("Qwen35::snapshot_linear_state: row out of range");
  }
  // 设备端投机回滚由 runner 在 verify 开始时保存 GDN 基态与逐位 record，无需 H2D 快照。
  if (im.pack_mode && im.spec_expect_verify_ && im.dev_runner) {
    return LinearStateSnapshot{};
  }
  LinearStateSnapshot snap;
  for (int li = 0; li < static_cast<int>(im.layers.size()); ++li) {
    const Impl::Layer& layer = im.layers[li];
    if (layer.type != "linear_attention") continue;
    Impl::LinearState& st = im.linear_states[row * im.n_linear + layer.lin.state_idx];
    if (im.dev_runner) {
      im.dev_runner->sync_state_to_host(row, layer.lin.state_idx, st.conv.data(),
                                        st.recurrent.data());
    }
    LinearLayerState ls;
    ls.layer = li;
    ls.conv = st.conv;
    ls.recurrent = st.recurrent;
    snap.layers[li] = std::move(ls);
  }
  return snap;
}

void Qwen35::restore_linear_state(int row, const LinearStateSnapshot& snapshot) {
  Impl& im = *impl_;
  if (row < 0 || row >= im.rows) {
    throw std::out_of_range("Qwen35::restore_linear_state: row out of range");
  }
  if (im.pack_mode && im.spec_in_verify_ && im.dev_runner) {
    // 紧接着引擎会用已接受前缀调用 forward(replay)，由 run_forward 转为轻量 GDN commit。
    im.spec_need_gdn_commit_ = true;
    return;
  }
  for (const auto& kv : snapshot.layers) {
    const int li = kv.first;
    if (li < 0 || li >= static_cast<int>(im.layers.size())) continue;
    const int sidx = im.layers[li].lin.state_idx;
    Impl::LinearState& st = im.linear_states[row * im.n_linear + sidx];
    st.conv = kv.second.conv;
    st.recurrent = kv.second.recurrent;
    if (im.dev_runner) {
      im.dev_runner->upload_state_from_host(row, sidx, st.conv.data(),
                                            st.recurrent.data());
    }
  }
  if (im.dev_runner) im.dev_runner->mark_kv_dirty();
}

// Forward

// 穿过主模型各层处理 ``req.tokens``，保留最后 ``keep`` 个位置的 logits；
// ``want_hidden`` 为真时同时把每个位置的残差流 hidden 收进结果。
// 普通前向与投机校验前向共用这一段层间算术，不能各写一份，否则线性注意力
// 递推状态、KV 写入任一处错位就会静默算错。
VerifyResult Qwen35::run_forward(const ForwardRequest& req, int keep, bool want_hidden) {
  Impl& im = *impl_;
  if (!im.paging_enabled) {
    throw std::runtime_error("Qwen35::forward: enable_paging() must be called before forward()");
  }
  if (req.tokens.empty()) throw std::runtime_error("Qwen35::forward: empty token batch");
  if (req.slot_row == nullptr) {
    throw std::runtime_error("Qwen35::forward: slot_row is null");
  }

  const int hidden = im.cfg.hidden_size;
  const int vocab = im.cfg.vocab_size;
  const int hd = im.cfg.head_dim;
  const int rot = im.cfg.rotary_dim;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
  const int row = req.row;
const int half = rot / 2;
  const int total = static_cast<int>(req.tokens.size());
  keep = std::max(1, std::min(keep, total));
  const auto& pc = im.pc;
  auto comm = current_comm();
  // 并行拓扑需要通信上下文（测试/嵌入层通过 CommWorld 提供）。未设置时直接
  // 报错，不能让单进程 CLI 在 tp>1 下跳过归约静默算出错误结果。
  if (!pc.single() && !comm) {
    throw std::runtime_error(
        "Qwen35: 并行拓扑（tp/ep/pp > 1）需要通信上下文；请通过 CommWorld + "
        "set_current_comm 运行各 rank（跨进程 socket 传输尚未实现）");
  }
  const int n = total;

  // 多模态切片：把落在本块内的图像嵌入按绝对位置对齐，占位 token 的文本嵌入随后被覆盖。
  const MMInput* mm = req.mm.get();
  const bool has_mm = mm && mm->has_image();

  // CoreX 设备常驻快路径：稠密单卡纯文本，权重/KV 池/线性状态全程驻留显存，单流串联。
  if (!has_mm && pc.single()) {
    if (im.pack_mode && im.spec_need_gdn_commit_) {
      im.spec_need_gdn_commit_ = false;
      im.spec_in_verify_ = false;
      if (Qwen35DeviceRunner* dr = im.maybe_dev_runner()) {
        dr->commit_spec_gdn(static_cast<int>(req.tokens.size()));
      }
      VerifyResult dummy;
      dummy.logits.resize(1);  // forward() 会取 .front()，必须非空
      return dummy;
    }
    if (Qwen35DeviceRunner* dr = im.maybe_dev_runner()) {
      if (im.pack_mode) {
        const bool is_sv = im.spec_expect_verify_;
        im.spec_expect_verify_ = false;
        im.spec_in_verify_ = is_sv;
        dr->set_mtp_prefill_ok(!is_sv);
      }
      return dr->run(req, keep, want_hidden);
    }
  }
  std::vector<float> mm_embeds;
  std::vector<int> embed_row(total, -1);
  if (has_mm) {
    mm_embeds = slice_embeds(*mm, req.start_pos, req.start_pos + total);
    int local_row = 0;
    for (const auto& sp : mm->spans) {
      const int a = std::max(sp.first, req.start_pos);
      const int b = std::min(sp.second, req.start_pos + total);
      for (int p = a; p < b; ++p) {
        embed_row[p - req.start_pos] = local_row++;
      }
    }
  }
  std::vector<float> mrope_cos(rot), mrope_sin(rot);

  // 每个 token 一条隐状态；stage 0 由 embedding 填入，其余 stage 由上游 relay。
  std::vector<std::vector<float>> acts(n, std::vector<float>(hidden));
  if (pc.pp <= 1 || pc.pp_rank() == 0) {
    for (int ti = 0; ti < n; ++ti) {
      im.embed.lookup(req.tokens[ti], acts[ti].data());
      if (embed_row[ti] >= 0) {
        // 覆盖图像占位 token 的文本嵌入（视觉塔输出按绝对位置对齐）。
        std::memcpy(acts[ti].data(), mm_embeds.data() + embed_row[ti] * hidden,
                    hidden * sizeof(float));
      }
    }
  } else {
    std::vector<float> buf(static_cast<size_t>(n) * hidden);
    comm->relay_recv(buf, pc.rank - pc.tp * pc.ep);
    for (int ti = 0; ti < n; ++ti) {
      std::copy(buf.begin() + ti * hidden, buf.begin() + (ti + 1) * hidden,
                acts[ti].begin());
    }
  }

VerifyResult result;
  result.logits.resize(keep);
  if (want_hidden) result.hidden.resize(total);
  std::vector<float> res(hidden), mlp_in(hidden), h(hidden), tmp(hidden), mlp_out(hidden);

  for (int ti = 0; ti < total; ++ti) {
    const int pos = req.start_pos + ti;
    float* x = acts[ti].data();

    for (int li = 0; li < static_cast<int>(im.layers.size()); ++li) {
      Impl::Layer& layer = im.layers[li];
      // PP 非本段的层在 build 阶段留空，这里直接跳过。
      if (layer.type.empty()) continue;
      layer.in_ln.apply(x, 1, tmp.data());

      if (layer.type == "linear_attention") {
        Impl::LinearLayer& lin = layer.lin;
        const int kdim = lin.kdim;
        const int vdim = lin.vdim;
        const int conv_dim = lin.conv_dim;
        const int num_v = lin.num_v;
        const int dk = lin.dk;
        const int dv = lin.dv;
        const int rep = lin.num_v / lin.num_k;

        im.ws_fused.resize(static_cast<size_t>(conv_dim) + vdim + num_v + num_v);
        lin.qkvzb_a.project(tmp.data(), 1, im.ws_fused.data());
        const float* qkv = im.ws_fused.data();
        const float* z = qkv + conv_dim;
        const float* b = z + vdim;
        const float* a = b + num_v;

        Impl::LinearState& st = im.linear_states[row * im.n_linear + lin.state_idx];
        im.ws_conv_out.resize(static_cast<size_t>(conv_dim));
        backend().conv1d_silu(lin.conv_w.f32(), qkv, st.conv.data(), conv_dim, lin.kernel,
                              im.ws_conv_out.data());

        const float* q = im.ws_conv_out.data();
        const float* k = im.ws_conv_out.data() + kdim;
        const float* v = im.ws_conv_out.data() + 2 * kdim;

        im.ws_q_pro.resize(static_cast<size_t>(num_v) * dk);
        im.ws_k_pro.resize(static_cast<size_t>(num_v) * dk);
        im.ws_v_pro.resize(static_cast<size_t>(num_v) * dv);
        im.ws_beta.resize(static_cast<size_t>(num_v));
        im.ws_g.resize(static_cast<size_t>(num_v));
        backend().delta_prologue(q, k, v, b, a, lin.neg_expA.data(), lin.dt_bias.data(),
                                 im.ws_q_pro.data(), im.ws_k_pro.data(), im.ws_v_pro.data(),
                                 im.ws_beta.data(), im.ws_g.data(),
                                 num_v, dk, dv, rep, lin.qscale);

        im.ws_delta_out.resize(static_cast<size_t>(num_v) * dv);
        backend().delta_step(im.ws_q_pro.data(), im.ws_k_pro.data(), im.ws_v_pro.data(),
                             im.ws_beta.data(), im.ws_g.data(),
                             st.recurrent.data(), num_v, dk, dv, im.ws_delta_out.data());

        im.ws_gated.resize(static_cast<size_t>(num_v) * dv);
        lin.norm.apply(im.ws_delta_out.data(), z, num_v, im.ws_gated.data());
        lin.out_proj.project(im.ws_gated.data(), 1, h.data());
        // 行并行：本地部分和需在 TP 组内全归约。
        if (pc.tp > 1 && comm) {
          std::vector<float> partial = h;
          comm->all_reduce_tp(partial, h, pc);
        }
      } else {
        Impl::FullLayer& full = layer.full;
        const int nh = full.local_nh > 0 ? full.local_nh : im.cfg.num_attention_heads;
        const int nkv = full.local_nkv > 0 ? full.local_nkv : im.cfg.num_key_value_heads;
        const int qg_n = nh * 2 * hd;
        im.ws_fused.resize(static_cast<size_t>(qg_n) + nkv * hd + nkv * hd);
        full.qkv.project(tmp.data(), 1, im.ws_fused.data());
        const float* qg = im.ws_fused.data();
        const float* k_in = qg + qg_n;
        const float* v_in = k_in + nkv * hd;

        im.ws_q_raw.resize(static_cast<size_t>(nh) * hd);
        im.ws_gate.resize(static_cast<size_t>(nh) * hd);
        for (int hh = 0; hh < nh; ++hh) {
          std::memcpy(im.ws_q_raw.data() + hh * hd, qg + hh * 2 * hd, hd * sizeof(float));
          std::memcpy(im.ws_gate.data() + hh * hd, qg + hh * 2 * hd + hd, hd * sizeof(float));
        }

        im.ws_qn.resize(static_cast<size_t>(nh) * hd);
        im.ws_kn.resize(static_cast<size_t>(nkv) * hd);
        full.q_norm.apply(im.ws_q_raw.data(), nh, im.ws_qn.data());
        full.k_norm.apply(k_in, nkv, im.ws_kn.data());

        // mRoPE：prompt 内的 token 用显式三轴位置合成 cos/sin；生成阶段（pos >=
        // prompt_len）退回一维表，下标叠 rope_delta。纯文本路径逐位不变。
        const float* cos_row;
        const float* sin_row;
        if (has_mm && pos < mm->prompt_len) {
          const int t = mm->positions[0 * mm->prompt_len + pos];
          const int hh = mm->positions[1 * mm->prompt_len + pos];
          const int ww = mm->positions[2 * mm->prompt_len + pos];
          mrope_cos_sin(t, hh, ww, im.inv_freq.data(), half, im.mrope_section,
                        mrope_cos.data(), mrope_sin.data());
          cos_row = mrope_cos.data();
          sin_row = mrope_sin.data();
        } else {
          const int dpos = has_mm ? pos + req.rope_delta : pos;
          cos_row = im.cos_table.data() + dpos * rot;
          sin_row = im.sin_table.data() + dpos * rot;
        }
        im.ws_q_out.resize(static_cast<size_t>(nh) * hd);
        im.ws_k_out.resize(static_cast<size_t>(nkv) * hd);
        backend().rope_apply(im.ws_qn.data(), im.ws_kn.data(), cos_row, sin_row, 1, nh, nkv,
                             hd, rot, im.ws_q_out.data(), im.ws_k_out.data());

        im.ws_k_i8.resize(static_cast<size_t>(nkv) * hd);
        im.ws_v_i8.resize(static_cast<size_t>(nkv) * hd);
        im.ws_k_s.resize(static_cast<size_t>(nkv));
        im.ws_v_s.resize(static_cast<size_t>(nkv));
        backend().kv_quant(im.ws_k_out.data(), nkv, hd, im.ws_k_i8.data(), im.ws_k_s.data());
        backend().kv_quant(v_in, nkv, hd, im.ws_v_i8.data(), im.ws_v_s.data());

        const int64_t slot = req.slot_row[pos];
        const int pool_idx = im.full_pool_of_layer[li];
        im.kv->write_token(pool_idx, slot, im.ws_k_i8.data(), im.ws_k_s.data(),
                           im.ws_v_i8.data(), im.ws_v_s.data());

        im.ws_slots.resize(static_cast<size_t>(pos + 1));
        for (int p = 0; p <= pos; ++p) im.ws_slots[p] = req.slot_row[p];

        im.ws_attn_out.resize(static_cast<size_t>(nh) * hd);
        backend().attn_paged(im.ws_q_out.data(), im.ws_gate.data(), im.kv->k_data(pool_idx),
                              im.kv->v_data(pool_idx), im.kv->k_scale(pool_idx),
                              im.kv->v_scale(pool_idx), im.ws_slots.data(),
                              static_cast<int64_t>(pos + 1), nh, nkv, hd, scale,
                              im.ws_attn_out.data());
        full.o_proj.project(im.ws_attn_out.data(), 1, h.data());
        // 行并行：o_proj 本地部分和全归约到完整隐藏态。
        if (pc.tp > 1 && comm) {
          std::vector<float> partial = h;
          comm->all_reduce_tp(partial, h, pc);
        }
      }

      // Residual: res = x + h; mlp_in = post_ln(res); x = res + mlp(mlp_in).
      for (int c = 0; c < hidden; ++c) res[c] = x[c] + h[c];
      layer.post_ln.apply(res.data(), 1, mlp_in.data());

      if (!layer.is_moe) {
        // gate_up 沿输出维融合 gate+up：本地中间维由 n/2 给出（k 是隐藏维）。
        const int I_local = static_cast<int>(layer.gate_up.n / 2);
        im.ws_gu.resize(static_cast<size_t>(2) * I_local);
        layer.gate_up.project(mlp_in.data(), 1, im.ws_gu.data());
        float* gate = im.ws_gu.data();
        float* up = im.ws_gu.data() + I_local;
        backend().silu_mul(gate, up, I_local, up);
        layer.down.project(up, 1, mlp_out.data());
        if (pc.tp > 1 && comm) {
          std::vector<float> partial = mlp_out;
          comm->all_reduce_tp(partial, mlp_out, pc);
        }
      } else {
        const int E = layer.num_experts;
        // Router: dense logits -> fp32 softmax -> top-k -> renormalise。
        // 路由器在所有 rank 复制，各 rank 选出同一批专家。
        std::vector<float> rlogits(E);
        layer.router.project(mlp_in.data(), 1, rlogits.data());
        const float mx = *std::max_element(rlogits.begin(), rlogits.end());
        std::vector<float> probs(E);
        float psum = 0.0f;
        for (int e = 0; e < E; ++e) {
          probs[e] = std::exp(rlogits[e] - mx);
          psum += probs[e];
        }
        for (int e = 0; e < E; ++e) probs[e] /= psum;
        std::vector<int> order(E);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
          return probs[a] > probs[b] || (probs[a] == probs[b] && a < b);
        });
        const int top_k = layer.top_k;
        std::vector<int> sel(top_k);
        std::vector<float> wgt(top_k);
        float wsum = 0.0f;
        for (int j = 0; j < top_k; ++j) {
          sel[j] = order[j];
          wgt[j] = probs[order[j]];
          wsum += wgt[j];
        }
        for (int j = 0; j < top_k; ++j) wgt[j] /= wsum;

        // Shared expert: sigmoid(x . w_gate) * down(silu(gate) * up).
        const int S_local = static_cast<int>(layer.shared_gate_up.n / 2);
        std::vector<float> sgu(2 * S_local);
        layer.shared_gate_up.project(mlp_in.data(), 1, sgu.data());
        backend().silu_mul(sgu.data(), sgu.data() + S_local, S_local, sgu.data() + S_local);
        std::vector<float> shared_out(hidden);
        layer.shared_down.project(sgu.data() + S_local, 1, shared_out.data());
        if (pc.tp > 1 && comm) {
          std::vector<float> partial = shared_out;
          comm->all_reduce_tp(partial, shared_out, pc);
        }
        float gbias = 0.0f;
        for (int c = 0; c < hidden; ++c) gbias += mlp_in[c] * layer.shared_gate_w[c];
        const float gate_scalar = 1.0f / (1.0f + std::exp(-gbias));
        for (int c = 0; c < hidden; ++c) shared_out[c] *= gate_scalar;

        // Routed experts：只计算本 rank 拥有的专家；其余专家的贡献由对应 rank
        // 给出，EP 组内全归约合并。空选区（本 rank 一个选中专家都没有）时
        // routed 保持全零，不报错。
        const int I_local = layer.gu_row / (2 * hidden);
        std::vector<float> routed(hidden, 0.0f);
        std::vector<float> gu(2 * I_local), dh(hidden);
        for (int j = 0; j < top_k; ++j) {
          const int e = sel[j];
          if (e < layer.e_begin || e >= layer.e_end) continue;
          const int local = e - layer.e_begin;
          const float* gu_base = layer.gate_up_stack.data() +
                                 static_cast<size_t>(local) * layer.gu_row;
          proj_slice(gu_base, 2 * I_local, hidden, mlp_in.data(), gu.data());
          backend().silu_mul(gu.data(), gu.data() + I_local, I_local, gu.data() + I_local);
          const float* dn_base = layer.down_stack.data() +
                                 static_cast<size_t>(local) * layer.dn_row;
          proj_slice(dn_base, hidden, I_local, gu.data() + I_local, dh.data());
          for (int c = 0; c < hidden; ++c) routed[c] += wgt[j] * dh[c];
        }
        // TP 按中间维切专家、EP 按专家号切专家，两种情形都要在组内归约
        // 合并 routed 输出；单卡时直接使用本地结果。
        if ((pc.tp > 1 || pc.ep > 1) && comm) {
          std::vector<float> partial = routed;
          if (pc.tp > 1) {
            std::vector<float> mid;
            comm->all_reduce_tp(partial, mid, pc);
            partial.swap(mid);
          }
          if (pc.ep > 1) {
            std::vector<float> mid;
            comm->all_reduce_ep(partial, mid, pc);
            partial.swap(mid);
          }
          routed.swap(partial);
        }
        for (int c = 0; c < hidden; ++c) mlp_out[c] = routed[c] + shared_out[c];
      }
      for (int c = 0; c < hidden; ++c) x[c] = res[c] + mlp_out[c];
    }

// 层栈结束：x 是该位置的残差流 hidden。草稿链种子取这里；校验 logits
    // 只对最后 keep 个位置算，不为整段 prompt 都过 lm_head。
    if (want_hidden) result.hidden[ti] = acts[ti];
    if (pc.pp <= 1 || pc.pp_rank() == pc.pp - 1) {
      if (ti >= total - keep) {
        std::vector<float> logits(vocab);
        im.final_norm.apply(acts[ti].data(), 1, tmp.data());
        im.lm_head.project(tmp.data(), 1, logits.data());
        result.logits[ti - (total - keep)] = std::move(logits);
      }
    }
  }

  // PP：非末段把整条 chunk 的隐状态 relay 给下一段，返回空 logits。
  if (pc.pp > 1 && pc.pp_rank() < pc.pp - 1) {
    std::vector<float> buf(static_cast<size_t>(n) * hidden);
    for (int ti = 0; ti < n; ++ti) {
      std::copy(acts[ti].begin(), acts[ti].end(), buf.begin() + ti * hidden);
    }
    comm->relay_send(buf, pc.rank + pc.tp * pc.ep);
    return result;
  }
  return result;
}

std::vector<float> Qwen35::forward(const ForwardRequest& req) {
  return run_forward(req, 1, false).logits.front();
}

VerifyResult Qwen35::verify_forward(const ForwardRequest& req, int keep,
                                    bool want_hidden) {
  return run_forward(req, keep, want_hidden);
}

bool Qwen35::supports_speculative() const { return has_mtp(); }

// MTP draft head (model side only; speculative scheduling is engine's job)

bool Qwen35::has_mtp() const { return impl_->mtp != nullptr || impl_->pack_has_mtp_; }

std::vector<int> Qwen35::mtp_draft_chain(const std::vector<float>& h_prev, int tok,
                                         int pos, int K) {
  Impl& im = *impl_;
  if (im.pack_mode && im.dev_runner && im.dev_runner->has_device_mtp()) {
    std::vector<int> out = im.dev_runner->mtp_draft_chain_dev(h_prev.data(), tok, pos, K);
    if (static_cast<int>(out.size()) == K) {
      im.spec_expect_verify_ = true;
      return out;
    }
  }
  return Model::mtp_draft_chain(h_prev, tok, pos, K);
}

std::pair<std::vector<float>, std::vector<float>> Qwen35::mtp_step(
    const std::vector<float>& h_prev, int tok, int pos) {
  Impl& im = *impl_;
  if (im.pack_mode && im.dev_runner && im.dev_runner->has_device_mtp()) {
    auto out = im.dev_runner->mtp_step_dev(h_prev.data(), tok, pos);
    if (!out.second.empty()) return out;
  }
  if (!im.mtp) throw std::runtime_error("Qwen35::mtp_step: checkpoint has no MTP head");
  if (!im.paging_enabled || !im.mtp_kv) {
    throw std::runtime_error("Qwen35::mtp_step: enable_paging before the draft step");
  }
  Impl::MTPHead& m = *im.mtp;
  const Qwen35Config& c = im.cfg;
  const int H = c.hidden_size;
  const int V = c.vocab_size;
  const int nh = c.num_attention_heads;
  const int nkv = c.num_key_value_heads;
  const int hd = c.head_dim;
  const int rot = c.rotary_dim;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

  // e = embed(tok); x = fc(cat(pre_norm_emb(e), pre_norm_hid(h_prev))).
  std::vector<float> e(H);
  im.embed.lookup(tok, e.data());
  std::vector<float> pe(H), ph(H);
  m.pre_emb.apply(e.data(), 1, pe.data());
  m.pre_hid.apply(h_prev.data(), 1, ph.data());
  std::vector<float> cat(2 * H);
  std::memcpy(cat.data(), pe.data(), H * sizeof(float));
  std::memcpy(cat.data() + H, ph.data(), H * sizeof(float));
  std::vector<float> x(H);
  m.fc.project(cat.data(), 1, x.data());

  std::vector<float> ln(H);
  m.in_ln.apply(x.data(), 1, ln.data());

  // Full-attn decode against the MTP's own KV pool.
  const int qg_n = nh * 2 * hd;
  std::vector<float> fused(qg_n + 2 * nkv * hd);
  m.full.qkv.project(ln.data(), 1, fused.data());
  const float* qg = fused.data();
  const float* k_in = qg + qg_n;
  const float* v_in = k_in + nkv * hd;

  std::vector<float> q_raw(nh * hd), gate(nh * hd);
  for (int hh = 0; hh < nh; ++hh) {
    std::memcpy(q_raw.data() + hh * hd, qg + hh * 2 * hd, hd * sizeof(float));
    std::memcpy(gate.data() + hh * hd, qg + hh * 2 * hd + hd, hd * sizeof(float));
  }

  std::vector<float> qn(nh * hd), kn(nkv * hd);
  m.full.q_norm.apply(q_raw.data(), nh, qn.data());
  m.full.k_norm.apply(k_in, nkv, kn.data());

  const float* cos_row = im.cos_table.data() + pos * rot;
  const float* sin_row = im.sin_table.data() + pos * rot;
  std::vector<float> q_out(nh * hd), k_out(nkv * hd);
  backend().rope_apply(qn.data(), kn.data(), cos_row, sin_row, 1, nh, nkv, hd, rot,
                       q_out.data(), k_out.data());

  std::vector<int8_t> k_i8(nkv * hd), v_i8(nkv * hd);
  std::vector<float> k_s(nkv), v_s(nkv);
  backend().kv_quant(k_out.data(), nkv, hd, k_i8.data(), k_s.data());
  backend().kv_quant(v_in, nkv, hd, v_i8.data(), v_s.data());
  im.mtp_kv->write_token(0, pos, k_i8.data(), k_s.data(), v_i8.data(), v_s.data());

  std::vector<int64_t> slots(pos + 1);
  for (int p = 0; p <= pos; ++p) slots[p] = p;
  std::vector<float> attn_out(nh * hd);
  backend().attn_paged(q_out.data(), gate.data(), im.mtp_kv->k_data(0),
                       im.mtp_kv->v_data(0), im.mtp_kv->k_scale(0),
                       im.mtp_kv->v_scale(0), slots.data(),
                       static_cast<int64_t>(pos + 1), nh, nkv, hd, scale, attn_out.data());

  std::vector<float> attn_proj(H);
  m.full.o_proj.project(attn_out.data(), 1, attn_proj.data());

  std::vector<float> res(H);
  for (int c = 0; c < H; ++c) res[c] = x[c] + attn_proj[c];

  std::vector<float> mlp_in(H);
  m.post_ln.apply(res.data(), 1, mlp_in.data());
  std::vector<float> gu(2 * c.intermediate_size);
  m.gate_up.project(mlp_in.data(), 1, gu.data());
  backend().silu_mul(gu.data(), gu.data() + c.intermediate_size, c.intermediate_size,
                     gu.data() + c.intermediate_size);
  std::vector<float> mlp_out(H);
  m.down.project(gu.data() + c.intermediate_size, 1, mlp_out.data());

  std::vector<float> h(H);
  for (int c = 0; c < H; ++c) h[c] = res[c] + mlp_out[c];
  std::vector<float> h_norm(H);
  m.norm.apply(h.data(), 1, h_norm.data());

  std::vector<float> logits(V);
  im.lm_head.project(h_norm.data(), 1, logits.data());
  m.seq_len++;
  return {h_norm, logits};
}

}  // namespace coffin
