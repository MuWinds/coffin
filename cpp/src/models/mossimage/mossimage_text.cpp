// MOSS-Image Qwen3.5 text tower (fp32 CPU port of models/mossimage/text.py).
#include "coffin/models/mossimage/mossimage_text.hpp"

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

struct TextLayer {
  std::string kind;  // "linear" | "full"
  RmsGain ln1, ln2;

  // gated delta-rule branch
  LinearWeight qkv, z, b, a, out_proj;
  Tensor taps;  // [conv_dim, 4] fp32
  std::vector<float> A_log, dt_bias;
  RMSNormGated gnorm;  // plain gain [dv], gate applied to recurrent output

  // full GQA branch
  LinearWeight q, gate, k, v, o;
  RmsGain qnorm, knorm;  // zero-centred

  // MLP
  LinearWeight mg, mu, md;
};

LinearWeight lw(const WeightStore& ws, const std::string& name) {
  return LinearWeight::from_store(ws, name);
}

// Partial RoPE: rotate the first `rot` dims; pairs (j, j + rot/2).
void rope_partial(const float* q, const float* k, const float* cos, const float* sin,
                  int64_t rows, int64_t nh, int64_t nkv, int64_t hd, int64_t rot,
                  float* q_out, float* k_out) {
  const int64_t half = rot / 2;
  for (int64_t r = 0; r < rows; ++r) {
    const float* c = cos + r * rot;
    const float* s = sin + r * rot;
    for (int64_t h = 0; h < nh; ++h) {
      const float* qh = q + (r * nh + h) * hd;
      float* qoh = q_out + (r * nh + h) * hd;
      for (int64_t d = 0; d < hd; ++d) qoh[d] = qh[d];
      for (int64_t j = 0; j < half; ++j) {
        const float qa = qh[j], qb = qh[j + half];
        qoh[j] = qa * c[j] - qb * s[j];
        qoh[j + half] = qb * c[j] + qa * s[j];
      }
    }
    for (int64_t h = 0; h < nkv; ++h) {
      const float* kh = k + (r * nkv + h) * hd;
      float* koh = k_out + (r * nkv + h) * hd;
      for (int64_t d = 0; d < hd; ++d) koh[d] = kh[d];
      for (int64_t j = 0; j < half; ++j) {
        const float ka = kh[j], kb = kh[j + half];
        koh[j] = ka * c[j] - kb * s[j];
        koh[j + half] = kb * c[j] + ka * s[j];
      }
    }
  }
}

// GQA causal self-attention. q [s,nh*hd], k/v [s,nkv*hd], out [s,nh*hd].
void gqa_attention(const float* q, const float* k, const float* v, int64_t s, int64_t nh,
                   int64_t nkv, int64_t hd, float scale, bool causal, float* out) {
  const int64_t rep = nh / nkv;
  const int64_t qhdim = nh * hd;
  const int64_t khdim = nkv * hd;
  std::vector<float> scores(static_cast<size_t>(s));
  for (int64_t h = 0; h < nh; ++h) {
    const int64_t kh = h / rep;
    float* oh = out + h * hd;
    for (int64_t i = 0; i < s; ++i) {
      const float* qi = q + i * qhdim + h * hd;
      for (int64_t j = 0; j < s; ++j) {
        if (causal && j > i) {
          scores[j] = -std::numeric_limits<float>::infinity();
          continue;
        }
        const float* kj = k + j * khdim + kh * hd;
        float d = 0.0f;
        for (int64_t ddim = 0; ddim < hd; ++ddim) d += qi[ddim] * kj[ddim];
        scores[j] = d * scale;
      }
      float mx = -std::numeric_limits<float>::infinity();
      for (int64_t j = 0; j < s; ++j) mx = std::max(mx, scores[j]);
      float denom = 0.0f;
      for (int64_t j = 0; j < s; ++j) {
        scores[j] = std::exp(scores[j] - mx);
        denom += scores[j];
      }
      for (int64_t ddim = 0; ddim < hd; ++ddim) {
        float acc = 0.0f;
        for (int64_t j = 0; j < s; ++j) {
          if (std::isinf(scores[j])) continue;
          acc += scores[j] * v[j * khdim + kh * hd + ddim];
        }
        oh[i * qhdim + ddim] = denom > 0.0f ? acc / denom : 0.0f;
      }
    }
  }
}

struct TextWeights {
  Tensor embed;  // [vocab, hidden]
  RmsGain final_gain;
  std::vector<TextLayer> layers;
};

}  // namespace
}  // namespace mossimage

using namespace mossimage;

struct MossImageTextTower::Impl {
  TextWeights w;
};

MossImageTextTower::MossImageTextTower(const std::string& model_dir) : model_dir_(model_dir) {
  impl_ = std::make_unique<Impl>();
  WeightStore ws = load_weights(model_dir, false);

  Json root = read_json_file(join_path(model_dir, "config.json"));
  Json tc = root.contains("text_config") && root["text_config"].is_object() ? root["text_config"]
                                                                            : root;
  cfg_.hidden_size = tc.get_int("hidden_size", 0);
  cfg_.num_attention_heads = tc.get_int("num_attention_heads", 0);
  cfg_.num_key_value_heads = tc.get_int("num_key_value_heads", 0);
  cfg_.head_dim = tc.get_int("head_dim", 0);
  cfg_.linear_num_key_heads = tc.get_int("linear_num_key_heads", 0);
  cfg_.linear_num_value_heads = tc.get_int("linear_num_value_heads", 0);
  cfg_.linear_key_head_dim = tc.get_int("linear_key_head_dim", 0);
  cfg_.linear_value_head_dim = tc.get_int("linear_value_head_dim", 0);
  cfg_.intermediate_size = tc.get_int("intermediate_size", 0);
  const Json rope = tc.contains("rope_parameters") && tc["rope_parameters"].is_object()
                        ? tc["rope_parameters"]
                        : tc;
  cfg_.rope_theta = rope.get_number("rope_theta", 10000.0);
  cfg_.rms_norm_eps = static_cast<float>(tc.get_number("rms_norm_eps", 1e-6));
  double partial = rope.get_number("partial_rotary_factor", 0.25);
  if (cfg_.head_dim > 0) cfg_.rotary_dim = static_cast<int>(cfg_.head_dim * partial);

  if (tc.contains("layer_types") && tc["layer_types"].is_array()) {
    for (const Json& t : tc["layer_types"].items())
      cfg_.layer_types.push_back(t.as_string(""));
  }
  if (cfg_.hidden_size == 0 || cfg_.layer_types.empty())
    throw std::runtime_error("MossImageTextTower: config missing hidden_size/layer_types");

  TextWeights& w = impl_->w;
  w.embed = ws.dense("language_model.embed_tokens.weight");
  w.final_gain = RmsGain::zero_centered(ws.dense("language_model.norm.weight"));

  for (int i = 0; i < static_cast<int>(cfg_.layer_types.size()); ++i) {
    const std::string raw = cfg_.layer_types[i];
    const bool linear = raw.rfind("linear", 0) == 0;
    const std::string p = "language_model.layers." + std::to_string(i) + ".";
    TextLayer L;
    L.kind = linear ? "linear" : "full";
    L.ln1 = RmsGain::zero_centered(ws.dense(p + "input_layernorm.weight"));
    L.ln2 = RmsGain::zero_centered(ws.dense(p + "post_attention_layernorm.weight"));
    L.mg = lw(ws, p + "mlp.gate_proj.weight");
    L.mu = lw(ws, p + "mlp.up_proj.weight");
    L.md = lw(ws, p + "mlp.down_proj.weight");

    if (linear) {
      const std::string q = p + "linear_attn.";
      L.qkv = lw(ws, q + "in_proj_qkv.weight");
      L.z = lw(ws, q + "in_proj_z.weight");
      L.b = lw(ws, q + "in_proj_b.weight");
      L.a = lw(ws, q + "in_proj_a.weight");
      L.out_proj = lw(ws, q + "out_proj.weight");
      L.taps = ws.dense(q + "conv1d.weight");
      L.A_log = ws.dense(q + "A_log").to_f32_vec();
      L.dt_bias = ws.dense(q + "dt_bias").to_f32_vec();
      L.gnorm.gain = ws.dense(q + "norm.weight").to_f32_vec();
      L.gnorm.width = static_cast<int64_t>(L.gnorm.gain.size());
    } else {
      const std::string a = p + "self_attn.";
      Tensor qraw = ws.dense(a + "q_proj.weight");
      const int64_t nh = cfg_.num_attention_heads;
      const int64_t hd = cfg_.head_dim;
      Tensor qt({nh * hd, cfg_.hidden_size}, DType::F32);
      Tensor gt({nh * hd, cfg_.hidden_size}, DType::F32);
      for (int64_t h = 0; h < nh; ++h) {
        for (int64_t d = 0; d < hd; ++d) {
          std::memcpy(qt.f32() + (h * hd + d) * cfg_.hidden_size,
                      qraw.f32() + (h * 2 * hd + d) * cfg_.hidden_size,
                      cfg_.hidden_size * sizeof(float));
          std::memcpy(gt.f32() + (h * hd + d) * cfg_.hidden_size,
                      qraw.f32() + (h * 2 * hd + hd + d) * cfg_.hidden_size,
                      cfg_.hidden_size * sizeof(float));
        }
      }
      L.q = LinearWeight::from_dense(qt);
      L.gate = LinearWeight::from_dense(gt);
      L.k = lw(ws, a + "k_proj.weight");
      L.v = lw(ws, a + "v_proj.weight");
      L.o = lw(ws, a + "o_proj.weight");
      L.qnorm = RmsGain::zero_centered(ws.dense(a + "q_norm.weight"));
      L.knorm = RmsGain::zero_centered(ws.dense(a + "k_norm.weight"));
    }
    w.layers.push_back(std::move(L));
  }
}

Tensor MossImageTextTower::forward(const std::vector<int>& ids) const {
  const TextWeights& w = impl_->w;
  const int64_t H = cfg_.hidden_size;
  const int64_t S = static_cast<int64_t>(ids.size());
  if (S == 0) throw std::runtime_error("MossImageTextTower::forward: empty token sequence");

  std::vector<float> x(S * H);
  for (int64_t t = 0; t < S; ++t) {
    const int tok = ids[t];
    if (tok < 0 || tok >= static_cast<int>(w.embed.shape()[0]))
      throw std::runtime_error("MossImageTextTower: token id out of vocab range");
    std::memcpy(x.data() + t * H, w.embed.f32() + tok * H, H * sizeof(float));
  }

  const int64_t nh = cfg_.num_attention_heads;
  const int64_t nkv = cfg_.num_key_value_heads;
  const int64_t hd = cfg_.head_dim;
  const int64_t nk = cfg_.linear_num_key_heads;
  const int64_t nv = cfg_.linear_num_value_heads;
  const int64_t dk = cfg_.linear_key_head_dim;
  const int64_t dv = cfg_.linear_value_head_dim;
  const int64_t inter = cfg_.intermediate_size;

  const int64_t rot = cfg_.rotary_dim;
  std::vector<float> cos_t(S * rot), sin_t(S * rot);
  if (rot > 0) {
    const int64_t half = rot / 2;
    std::vector<double> inv(half);
    for (int64_t j = 0; j < half; ++j)
      inv[j] = 1.0 / std::pow(cfg_.rope_theta, static_cast<double>(j) / half);
    for (int64_t t = 0; t < S; ++t) {
      for (int64_t j = 0; j < half; ++j) {
        const double ph = static_cast<double>(t) * inv[j];
        cos_t[t * rot + j] = static_cast<float>(std::cos(ph));
        sin_t[t * rot + j] = static_cast<float>(std::sin(ph));
        cos_t[t * rot + half + j] = cos_t[t * rot + j];
        sin_t[t * rot + half + j] = sin_t[t * rot + j];
      }
    }
  }

  for (size_t li = 0; li < w.layers.size(); ++li) {
    const TextLayer& L = w.layers[li];
    std::vector<float> n(H * S);
    L.ln1.apply(x.data(), S, n.data());
    std::vector<float> h(H * S, 0.0f);

    if (L.kind == "linear") {
      const int64_t kdim = nk * dk;
      const int64_t vdim = nv * dv;
      const int64_t conv_dim = 2 * kdim + vdim;
      std::vector<float> qkv(conv_dim * S), z(vdim * S), b(nv * S), a(nv * S);
      gemm_nk(L.qkv, n.data(), S, qkv.data());
      gemm_nk(L.z, n.data(), S, z.data());
      gemm_nk(L.b, n.data(), S, b.data());
      gemm_nk(L.a, n.data(), S, a.data());

      std::vector<float> taps(conv_dim * 4);
      std::memcpy(taps.data(), L.taps.f32(), taps.size() * sizeof(float));
      std::vector<float> state(static_cast<size_t>(conv_dim) * 3, 0.0f);
      std::vector<float> act(conv_dim * S);
      backend().conv1d_silu_seq(taps.data(), qkv.data(), S, conv_dim, 4, state.data(),
                                act.data());

      std::vector<float> q_prog(nv * dk), k_prog(nv * dk), v_prog(nv * dv);
      std::vector<float> beta(nv), g(nv);
      std::vector<float> neg_expA(nv);
      for (size_t j = 0; j < L.A_log.size(); ++j) neg_expA[j] = -std::exp(L.A_log[j]);

      std::vector<float> recurrent(static_cast<size_t>(nv) * dk * dv, 0.0f);
      std::vector<float> out_seq(S * nv * dv);
      const int64_t rep = nv / nk;
      const float qscale = 1.0f / std::sqrt(static_cast<float>(dk));

      // Delta recurrence runs on the raw v. The gated RMSNorm (RMSNormGated:
      // reduce over dv, plain gain [dv], silu(z) gate) is applied to the recurrent
      // OUTPUT, after delta_step -- matching models/mossimage/text.py `_linear`.
      std::vector<float> gated(nv * dv);
      for (int64_t t = 0; t < S; ++t) {
        const float* act_t = act.data() + t * conv_dim;
        const float* qk = act_t;
        const float* kk = act_t + kdim;
        const float* vv = act_t + 2 * kdim;
        const float* z_t = z.data() + t * vdim;
        backend().delta_prologue(qk, kk, vv, b.data() + t * nv, a.data() + t * nv,
                                 neg_expA.data(), L.dt_bias.data(), q_prog.data(),
                                 k_prog.data(), v_prog.data(), beta.data(), g.data(), nv,
                                 dk, dv, rep, qscale);
        backend().delta_step(q_prog.data(), k_prog.data(), v_prog.data(), beta.data(),
                             g.data(), recurrent.data(), nv, dk, dv,
                             out_seq.data() + t * nv * dv);
        L.gnorm.apply(out_seq.data() + t * nv * dv, z_t, nv, gated.data());
        std::memcpy(out_seq.data() + t * nv * dv, gated.data(),
                    gated.size() * sizeof(float));
      }
      gemm_nk(L.out_proj, out_seq.data(), S, h.data());
    } else {
      std::vector<float> q(H * S), gate(H * S), k(nkv * hd * S), v(nkv * hd * S);
      gemm_nk(L.q, n.data(), S, q.data());
      gemm_nk(L.gate, n.data(), S, gate.data());
      gemm_nk(L.k, n.data(), S, k.data());
      gemm_nk(L.v, n.data(), S, v.data());

      std::vector<float> qn(H * S), kn(nkv * hd * S);
      for (int64_t t = 0; t < S; ++t) {
        for (int64_t hh = 0; hh < nh; ++hh)
          L.qnorm.apply(q.data() + (t * nh + hh) * hd, 1,
                        qn.data() + (t * nh + hh) * hd);
        for (int64_t hh = 0; hh < nkv; ++hh)
          L.knorm.apply(k.data() + (t * nkv + hh) * hd, 1,
                        kn.data() + (t * nkv + hh) * hd);
      }
      std::vector<float> qr(H * S), kr(nkv * hd * S);
      rope_partial(qn.data(), kn.data(), cos_t.data(), sin_t.data(), S, nh, nkv, hd, rot,
                   qr.data(), kr.data());

      std::vector<float> attn(H * S);
      gqa_attention(qr.data(), kr.data(), v.data(), S, nh, nkv, hd,
                    1.0f / std::sqrt(static_cast<float>(hd)), true, attn.data());
      for (int64_t i = 0; i < H * S; ++i)
        attn[i] = attn[i] / (1.0f + std::exp(-gate[i]));
      gemm_nk(L.o, attn.data(), S, h.data());
    }

    for (int64_t i = 0; i < H * S; ++i) x[i] += h[i];

    std::vector<float> n2(H * S);
    L.ln2.apply(x.data(), S, n2.data());
    std::vector<float> g(inter * S), u(inter * S), act(inter * S);
    gemm_nk(L.mg, n2.data(), S, g.data());
    gemm_nk(L.mu, n2.data(), S, u.data());
    backend().silu_mul(g.data(), u.data(), inter * S, act.data());
    std::vector<float> mlp(H * S);
    gemm_nk(L.md, act.data(), S, mlp.data());
    for (int64_t i = 0; i < H * S; ++i) x[i] += mlp[i];
  }

  Tensor out({S, H}, DType::F32);
  w.final_gain.apply(x.data(), S, out.f32());
  return out;
}

MossImageTextTower::~MossImageTextTower() = default;

}  // namespace coffin
