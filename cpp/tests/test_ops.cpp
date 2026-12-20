// @file test_ops.cpp
// @brief 算子级对照：CpuBackend / LinearWeight / RMSNorm / TiedEmbedding 对
//        tests/golden/ops_golden.hpp（torch + reference backend 生成）。
//
// Module: coffin/cpp/tests。运行命令见 PORTING.md 与 cpp/AGENTS.md；standalone g++。
//
// Constraints:
//   * 只 include test_util.hpp 与 golden 头；不引入第三方依赖。
//   * 容差：dense/norm/rope/conv/delta 1e-5~1e-4；int8 KV/权重路径按 3e-2 内合理值。

#include "coffin/backend.hpp"
#include "coffin/ops.hpp"
#include "coffin/quant.hpp"

#include "golden/ops_golden.hpp"
#include "test_util.hpp"

#include <cmath>
#include <cstring>
#include <vector>

namespace {

using namespace coffin;

Tensor make_f32(const std::vector<int64_t>& shape, const float* p) {
  Tensor t(shape, DType::F32);
  std::memcpy(t.f32(), p, t.nbytes());
  return t;
}

Tensor make_i8(const std::vector<int64_t>& shape, const int8_t* p) {
  Tensor t(shape, DType::I8);
  std::memcpy(t.i8(), p, t.nbytes());
  return t;
}

std::vector<float> fvec(const float* p, size_t n) { return std::vector<float>(p, p + n); }

}  // namespace

// ---- linear: dense F32 ------------------------------------------------------

TEST(linear_dense) {
  Tensor w = make_f32({G_COLS, G_COLS}, g_lin_w);
  LinearWeight lw = LinearWeight::from_dense(std::move(w));
  std::vector<float> out(static_cast<size_t>(G_ROWS * G_COLS));
  lw.project(g_lin_x, G_ROWS, out.data());
  CHECK_VEC_NEAR(out, fvec(g_lin_out, out.size()), 1e-5);

  // add_project 从 0 累加，结果应与直接 project 一致。
  std::vector<float> added(static_cast<size_t>(G_ROWS * G_COLS), 0.0f);
  lw.add_project(g_lin_x, G_ROWS, added.data());
  CHECK_VEC_NEAR(added, fvec(g_lin_out, added.size()), 1e-5);
}

// ---- linear: int8-nk 权重 ---------------------------------------------------

TEST(linear_int8) {
  Tensor wq = make_i8({G_COLS, G_COLS}, g_linq_q);
  std::vector<float> scale(g_linq_s, g_linq_s + G_COLS);
  LinearWeight lw = LinearWeight::from_quant(QWeight(std::move(wq), std::move(scale)));
  std::vector<float> out(static_cast<size_t>(G_ROWS * G_COLS));
  lw.project(g_linq_x, G_ROWS, out.data());
  CHECK_VEC_NEAR(out, fvec(g_linq_out, out.size()), 3e-2);
}

// ---- RMSNorm ----------------------------------------------------------------

TEST(rms_norm) {
  Tensor w = make_f32({G_COLS}, g_norm_gain);
  RMSNorm norm = RMSNorm::from_gain(std::move(w));
  std::vector<float> out(static_cast<size_t>(G_ROWS * G_COLS));
  norm.apply(g_norm_x, G_ROWS, out.data());
  CHECK_VEC_NEAR(out, fvec(g_norm_out, out.size()), 1e-5);
}

TEST(add_rms_norm) {
  std::vector<float> x(g_add_x0, g_add_x0 + G_ROWS * G_COLS);
  std::vector<float> out(static_cast<size_t>(G_ROWS * G_COLS));
  backend().add_rms_norm(x.data(), g_add_add, g_add_gain, G_ROWS, G_COLS, 1e-6f, out.data());
  CHECK_VEC_NEAR(out, fvec(g_add_out, out.size()), 1e-5);
  // 残差必须就地累加：x == x0 + add。
  for (size_t i = 0; i < x.size(); ++i) {
    CHECK_NEAR(x[i], g_add_x0[i] + g_add_add[i], 1e-6);
  }
}

TEST(rms_norm_gated) {
  std::vector<float> wzc(static_cast<size_t>(G_COLS));
  for (size_t i = 0; i < wzc.size(); ++i) wzc[i] = g_gated_gain[i] - 1.0f;
  Tensor w = make_f32({G_COLS}, wzc.data());
  RMSNormGated gn = RMSNormGated::from_zero_centered(std::move(w));
  std::vector<float> out(static_cast<size_t>(G_ROWS * G_COLS));
  gn.apply(g_gated_x, g_gated_gate, G_ROWS, out.data());
  CHECK_VEC_NEAR(out, fvec(g_gated_out, out.size()), 1e-5);
}

TEST(silu_mul) {
  std::vector<float> out(static_cast<size_t>(g_silu_out_n));
  backend().silu_mul(g_silu_gate, g_silu_up, static_cast<int64_t>(out.size()), out.data());
  CHECK_VEC_NEAR(out, fvec(g_silu_out, out.size()), 1e-5);
}

// ---- RoPE / mRoPE -----------------------------------------------------------

TEST(rope_apply) {
  std::vector<float> qo(static_cast<size_t>(G_ROWS * G_NH * G_HD));
  std::vector<float> ko(static_cast<size_t>(G_ROWS * G_NKV * G_HD));
  backend().rope_apply(g_rope_q, g_rope_k, g_rope_cos, g_rope_sin, G_ROWS, G_NH, G_NKV,
                       G_HD, G_ROT, qo.data(), ko.data());
  CHECK_VEC_NEAR(qo, fvec(g_rope_qout, qo.size()), 1e-5);
  CHECK_VEC_NEAR(ko, fvec(g_rope_kout, ko.size()), 1e-5);
}

TEST(mrope_apply) {
  std::vector<int64_t> sections{1, 1, 0};
  std::vector<float> qo(static_cast<size_t>(G_ROWS * G_NH * G_HD));
  std::vector<float> ko(static_cast<size_t>(G_ROWS * G_NKV * G_HD));
  backend().mrope_apply(g_mrope_q, g_mrope_k, g_mrope_cos, g_mrope_sin, G_ROWS, G_NH,
                        G_NKV, G_HD, G_ROT, sections, qo.data(), ko.data());
  CHECK_VEC_NEAR(qo, fvec(g_mrope_qout, qo.size()), 1e-5);
  CHECK_VEC_NEAR(ko, fvec(g_mrope_kout, ko.size()), 1e-5);
}

// ---- KV 量化 ----------------------------------------------------------------

TEST(kv_quant) {
  std::vector<int8_t> q(static_cast<size_t>(G_ROWS * G_HD));
  std::vector<float> s(static_cast<size_t>(G_ROWS));
  backend().kv_quant(g_kv_x, G_ROWS, G_HD, q.data(), s.data());
  CHECK_VEC_NEAR(s, fvec(g_kv_s, s.size()), 1e-6);
  for (size_t i = 0; i < q.size(); ++i) {
    CHECK_EQ(static_cast<int>(q[i]), static_cast<int>(g_kv_q[i]));
  }
}

// ---- 分页注意力（GQA + sigmoid gate） ---------------------------------------

TEST(attn_paged) {
  std::vector<float> out(static_cast<size_t>(G_NH * G_HD));
  const float scale = 1.0f / std::sqrt(static_cast<float>(G_HD));
  backend().attn_paged(g_attn_q, g_attn_gate, g_attn_k, g_attn_v, g_attn_ks, g_attn_vs,
                       g_attn_slots, G_N, G_NH, G_NKV, G_HD, scale, out.data());
  CHECK_VEC_NEAR(out, fvec(g_attn_out, out.size()), 3e-2);
}

// ---- depthwise causal conv1d + SiLU ----------------------------------------

TEST(conv1d_silu) {
  std::vector<float> state(g_conv_state0, g_conv_state0 + G_CONV_C * (G_CONV_K - 1));
  std::vector<float> out(static_cast<size_t>(G_CONV_C));
  backend().conv1d_silu(g_conv_w, g_conv_x, state.data(), G_CONV_C, G_CONV_K, out.data());
  CHECK_VEC_NEAR(out, fvec(g_conv_out, out.size()), 1e-5);
  CHECK_VEC_NEAR(state, fvec(g_conv_state1, state.size()), 1e-6);
}

TEST(conv1d_silu_seq) {
  std::vector<float> state(g_convs_state0, g_convs_state0 + G_CONV_C * (G_CONV_K - 1));
  std::vector<float> out(static_cast<size_t>(G_CONV_T * G_CONV_C));
  backend().conv1d_silu_seq(g_convs_w, g_convs_x, G_CONV_T, G_CONV_C, G_CONV_K, state.data(),
                             out.data());
  CHECK_VEC_NEAR(out, fvec(g_convs_out, out.size()), 1e-5);
  CHECK_VEC_NEAR(state, fvec(g_convs_state1, state.size()), 1e-6);
}

// ---- gated delta 规则 -------------------------------------------------------

TEST(delta_prologue) {
  std::vector<float> qo(static_cast<size_t>(G_DP_NV * G_DP_DK));
  std::vector<float> ko(static_cast<size_t>(G_DP_NV * G_DP_DK));
  std::vector<float> vo(static_cast<size_t>(G_DP_NV * G_DP_DV));
  std::vector<float> beta(static_cast<size_t>(G_DP_NV));
  std::vector<float> g(static_cast<size_t>(G_DP_NV));
  const float qscale = 1.0f / std::sqrt(static_cast<float>(G_DP_DK));
  backend().delta_prologue(g_dp_q, g_dp_k, g_dp_v, g_dp_b, g_dp_a, g_dp_negA, g_dp_dt,
                           qo.data(), ko.data(), vo.data(), beta.data(), g.data(), G_DP_NV,
                           G_DP_DK, G_DP_DV, G_DP_REP, qscale);
  CHECK_VEC_NEAR(qo, fvec(g_dp_qout, qo.size()), 1e-5);
  CHECK_VEC_NEAR(ko, fvec(g_dp_kout, ko.size()), 1e-5);
  CHECK_VEC_NEAR(vo, fvec(g_dp_vout, vo.size()), 1e-5);
  CHECK_VEC_NEAR(beta, fvec(g_dp_beta, beta.size()), 1e-5);
  CHECK_VEC_NEAR(g, fvec(g_dp_g, g.size()), 1e-5);
}

TEST(delta_step) {
  std::vector<float> state(g_ds_state0, g_ds_state0 + G_DP_NV * G_DP_DK * G_DP_DV);
  std::vector<float> out(static_cast<size_t>(G_DP_NV * G_DP_DV));
  backend().delta_step(g_ds_q, g_ds_k, g_ds_v, g_ds_beta, g_ds_g, state.data(), G_DP_NV,
                       G_DP_DK, G_DP_DV, out.data());
  CHECK_VEC_NEAR(out, fvec(g_ds_out, out.size()), 1e-4);
  CHECK_VEC_NEAR(state, fvec(g_ds_state1, state.size()), 1e-4);
}

TEST(delta_step_record) {
  std::vector<float> state(g_dr_state0, g_dr_state0 + G_DP_NV * G_DP_DK * G_DP_DV);
  std::vector<float> out(static_cast<size_t>(G_DP_NV * G_DP_DV));
  std::vector<float> record(static_cast<size_t>(G_REC_SLOTS * G_DP_NV * (G_DP_DK + G_DP_DV + 1)),
                             0.0f);
  backend().delta_step_record(g_ds_q, g_ds_k, g_ds_v, g_ds_beta, g_ds_g, state.data(),
                              G_DP_NV, G_DP_DK, G_DP_DV, out.data(), record.data(), 0);
  CHECK_VEC_NEAR(out, fvec(g_dr_out, out.size()), 1e-4);
  CHECK_VEC_NEAR(state, fvec(g_dr_state1, state.size()), 1e-4);
  CHECK_VEC_NEAR(record, fvec(g_dr_record, record.size()), 1e-4);
}

TEST(delta_commit) {
  std::vector<float> state(static_cast<size_t>(G_DP_NV * G_DP_DK * G_DP_DV));
  backend().delta_commit(g_dc_base, g_dc_record, G_COMMIT_STEPS, G_DP_NV, G_DP_DK, G_DP_DV,
                         state.data());
  CHECK_VEC_NEAR(state, fvec(g_dc_state, state.size()), 1e-4);
}

// ---- 绑定嵌入 ---------------------------------------------------------------

TEST(tied_embedding) {
  Tensor w = make_f32({G_VOCAB, G_HIDDEN}, g_emb_w);
  TiedEmbedding emb = TiedEmbedding::from_weight(LinearWeight::from_dense(std::move(w)));
  std::vector<float> row(static_cast<size_t>(G_HIDDEN));
  emb.lookup(3, row.data());
  CHECK_VEC_NEAR(row, fvec(g_emb_lookup, row.size()), 1e-5);
  std::vector<float> proj(static_cast<size_t>(G_VOCAB));
  emb.project(g_emb_x, 1, proj.data());
  CHECK_VEC_NEAR(proj, fvec(g_emb_proj, proj.size()), 1e-5);
}

// ---- concat 融合权重：dense 对齐 + int8 GEMV 与 dense 对比 -------------------

TEST(weight_concat) {
  Tensor w1 = make_f32({G_CAT_N1, G_HIDDEN}, g_cat_w1);
  Tensor w2 = make_f32({G_CAT_N2, G_HIDDEN}, g_cat_w2);
  LinearWeight p1 = LinearWeight::from_dense(std::move(w1));
  LinearWeight p2 = LinearWeight::from_dense(std::move(w2));
  LinearWeight cat = LinearWeight::concat({p1, p2});
  std::vector<float> out(static_cast<size_t>(G_CAT_N1 + G_CAT_N2));
  cat.project(g_cat_x, 1, out.data());
  CHECK_VEC_NEAR(out, fvec(g_cat_out, out.size()), 1e-5);

  // 两段 int8 融合后与 dense 参考对比（量化误差范围内）。
  Tensor q1 = make_f32({G_CAT_N1, G_HIDDEN}, g_cat_w1);
  Tensor q2 = make_f32({G_CAT_N2, G_HIDDEN}, g_cat_w2);
  LinearWeight qp1 = LinearWeight::from_tensor(std::move(q1), true);
  LinearWeight qp2 = LinearWeight::from_tensor(std::move(q2), true);
  LinearWeight qcat = LinearWeight::concat({qp1, qp2});
  std::vector<float> qout(static_cast<size_t>(G_CAT_N1 + G_CAT_N2));
  qcat.project(g_cat_x, 1, qout.data());
  CHECK_VEC_NEAR(qout, fvec(g_cat_out, qout.size()), 3e-2);
}
