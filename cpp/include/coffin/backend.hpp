// Coffin.cpp -- compute backend interface (CPU reference backend by default).
//
// The shape of this interface mirrors coffin/backends/reference/__init__.py.
// Future accelerator backends (CUDA/HIP/CoreX) subclass Backend; the model and
// engine layers only ever call through `backend()`.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace coffin {

struct LinearWeight;

class Backend {
 public:
  virtual ~Backend() = default;
  virtual const char* name() const = 0;

  // ---- projection -------------------------------------------------------
  // out[m, N] = x[m, K] @ W^T. `w` may be dense F32 or int8-nk.
  virtual void linear(const LinearWeight& w, const float* x, int64_t m, float* out) = 0;

  // ---- norms ------------------------------------------------------------
  // out[r, c] = x[r, c] / sqrt(mean(x[r,:]^2) + eps) * gain[c]
  virtual void rms_norm(const float* x, const float* gain, int64_t rows, int64_t cols,
                        float eps, float* out) = 0;
  // x += add (in place); out = rms_norm(x). `out` may alias `add` but not `x`.
  virtual void add_rms_norm(float* x, const float* add, const float* gain, int64_t rows,
                            int64_t cols, float eps, float* out) = 0;
  // Per-head zero-centred RMSNorm on x [rows, dv] followed by * silu(gate [rows, dv]).
  virtual void rms_norm_gated(const float* x, const float* gain, const float* gate,
                              int64_t rows, int64_t dv, float eps, float* out) = 0;
  // out[i] = silu(gate[i]) * up[i]
  virtual void silu_mul(const float* gate, const float* up, int64_t n, float* out) = 0;

  // ---- RoPE -------------------------------------------------------------
  // q [rows, nh, hd], k [rows, nkv, hd]; cos/sin [rows, rotary_dim].
  // Full (non-interleaved) rotation over the first `rotary_dim` dimensions:
  // pairs (i, i + rotary_dim/2), matching coffin/ops/rope.py.
  virtual void rope_apply(const float* q, const float* k, const float* cos, const float* sin,
                          int64_t rows, int64_t nh, int64_t nkv, int64_t hd,
                          int64_t rotary_dim, float* q_out, float* k_out) = 0;
  // 3-axis mRoPE variant: cos/sin [rows, 3, rotary_dim] slice* per axis (section split),
  // see coffin/ops/rope.py `apply_mrope`.
  virtual void mrope_apply(const float* q, const float* k, const float* cos, const float* sin,
                           int64_t rows, int64_t nh, int64_t nkv, int64_t hd,
                           int64_t rotary_dim, const std::vector<int64_t>& sections,
                           float* q_out, float* k_out) = 0;

  // ---- KV cache quantisation -------------------------------------------
  // Per-row symmetric int8: q[r, c] = round(x[r, c] / s[r]), s[r] = max(|row|)/127.
  virtual void kv_quant(const float* x, int64_t rows, int64_t cols, int8_t* out_q,
                        float* out_s) = 0;

  // ---- paged attention (single query token) -----------------------------
  // q, gate: [nh, hd]; kpool/vpool: [num_slots, nkv, hd] int8 (slot-major);
  // kscale/vscale: [num_slots, nkv]; slots: [n] physical slots for positions
  // 0..n-1 (token n-1 is the query itself); out: [nh, hd].
  // Softmax over (q_h . k_{j,kh}) * scale, V gathered per GQA group, output
  // multiplied by sigmoid(gate) (per element, see full_attn.py `_attend_gated`).
  virtual void attn_paged(const float* q, const float* gate,
                          const int8_t* kpool, const int8_t* vpool,
                          const float* kscale, const float* vscale,
                          const int64_t* slots, int64_t n,
                          int64_t nh, int64_t nkv, int64_t hd, float scale,
                          float* out) = 0;

  // ---- linear-attention conv1d (causal depthwise) -----------------------
  // conv_w: [C, K]; x: [C]; conv_state: [C, K-1] updated in place (shift left,
  // append x); out: [C] = silu(sum_j w[c, j] * window[j]) with window = state||x.
  virtual void conv1d_silu(const float* conv_w, const float* x, float* conv_state,
                           int64_t C, int64_t K, float* out) = 0;
  // Sequence variant: x [T, C] -> out [T, C]; state updated per channel.
  virtual void conv1d_silu_seq(const float* conv_w, const float* x, int64_t T, int64_t C,
                               int64_t K, float* conv_state, float* out) = 0;

  // ---- gated delta rule (linear attention) ------------------------------
  // Per-token head preparation (one token, T=1):
  //   q,k [num_k, dk] repeated to num_v heads; v [num_v, dv]; b,a [num_v] raw.
  //   q_out = l2norm(q) * qscale; k_out = l2norm(k); v_out = l2norm(v);
  //   beta = sigmoid(b); g = -exp(A_log) * softplus(a + dt_bias)
  //   (neg_expA = -exp(A_log), provided precomputed).
  virtual void delta_prologue(const float* q, const float* k, const float* v,
                              const float* b, const float* a,
                              const float* neg_expA, const float* dt_bias,
                              float* q_out, float* k_out, float* v_out,
                              float* beta, float* g,
                              int64_t num_v, int64_t dk, int64_t dv, int64_t rep,
                              float qscale) = 0;

  // One recurrent gated-delta step (decode):
  //   state[h] *= exp(g[h]); kv = state[h]^T k[h]; d = (v[h] - kv) * beta[h];
  //   state[h] += k[h] (x) d; out[h] = state[h]^T q[h].
  // state: [num_v, dk, dv] updated in place; out: [num_v, dv].
  virtual void delta_step(const float* q, const float* k, const float* v,
                          const float* beta, const float* g,
                          float* state, int64_t num_v, int64_t dk, int64_t dv,
                          float* out) = 0;

  // Same as delta_step but also records per (slot, head):
  //   record[slot, h, 0:dk] = k[h]; record[slot, h, dk:dk+dv] = d[h];
  //   record[slot, h, dk+dv] = exp(g[h])  (the decay alpha applied this step).
  // record layout: [num_slots, num_v, dk+dv+1].
  virtual void delta_step_record(const float* q, const float* k, const float* v,
                                 const float* beta, const float* g,
                                 float* state, int64_t num_v, int64_t dk, int64_t dv,
                                 float* out, float* record, int64_t slot) = 0;

  // Replays `steps` recorded updates onto `base` (starting state of the chunk)
  // to produce the state at the end of the chunk (see _delta_commit in
  // backends/reference/__init__.py; used for multi-token linear-attn prefill).
  // base: [num_v, dk, dv] (not modified); record: [steps, num_v, dk+dv+1];
  // state: [num_v, dk, dv] output.
  virtual void delta_commit(const float* base, const float* record, int64_t steps,
                            int64_t num_v, int64_t dk, int64_t dv, float* state) = 0;

  // ---- 批量 / 序列扩展（可选后端覆盖；默认回退到现有逐 token 路径）----
  // 多 token 线性投影：out[m,N] = x[m,K] @ W^T。默认直接委托 linear()，后端可在
  // 设备上走整批 GEMM 而不是逐行 GEMV。
  virtual void linear_seq(const LinearWeight& w, const float* x, int64_t m, float* out);

  // 多 token 因果 prefill 注意力。q/gate [q_rows, nh, hd]；slots[t] 是 prefill
  // 位置 t 的池槽位；query t 只 attend 历史 0..t（因果掩码）。默认回退：逐 token
  // 调 attn_paged，前缀取该 token 之前的全部历史。
  virtual void attn_prefill(const float* q, const float* gate,
                            const int8_t* kpool, const int8_t* vpool,
                            const float* kscale, const float* vscale,
                            const int64_t* slots, int64_t q_rows,
                            int64_t nh, int64_t nkv, int64_t hd, float scale,
                            float* out);
};

// 默认回退实现：整批线性退化为现有 linear()，语义一致。
inline void Backend::linear_seq(const LinearWeight& w, const float* x, int64_t m,
                                float* out) {
  linear(w, x, m, out);
}

// 默认回退：逐 query 行调单 token paged 注意力，前缀为因果历史 0..t。
inline void Backend::attn_prefill(const float* q, const float* gate,
                                  const int8_t* kpool, const int8_t* vpool,
                                  const float* kscale, const float* vscale,
                                  const int64_t* slots, int64_t q_rows,
                                  int64_t nh, int64_t nkv, int64_t hd, float scale,
                                  float* out) {
  for (int64_t t = 0; t < q_rows; ++t) {
    attn_paged(q + t * nh * hd, gate + t * nh * hd, kpool, vpool, kscale, vscale,
               slots, t + 1, nh, nkv, hd, scale, out + t * nh * hd);
  }
}

// Global backend accessor. Defaults to the built-in CPU backend; set_backend(nullptr)
// restores it. Not thread-safe to swap while kernels are running.
Backend& backend();
void set_backend(Backend* b);

// Built-in single-threaded reference CPU backend (implemented in backend_cpu.cpp).
class CpuBackend : public Backend {
 public:
  const char* name() const override { return "cpu"; }
  void linear(const LinearWeight& w, const float* x, int64_t m, float* out) override;
  void rms_norm(const float* x, const float* gain, int64_t rows, int64_t cols,
                float eps, float* out) override;
  void add_rms_norm(float* x, const float* add, const float* gain, int64_t rows,
                    int64_t cols, float eps, float* out) override;
  void rms_norm_gated(const float* x, const float* gain, const float* gate,
                      int64_t rows, int64_t dv, float eps, float* out) override;
  void silu_mul(const float* gate, const float* up, int64_t n, float* out) override;
  void rope_apply(const float* q, const float* k, const float* cos, const float* sin,
                  int64_t rows, int64_t nh, int64_t nkv, int64_t hd, int64_t rotary_dim,
                  float* q_out, float* k_out) override;
  void mrope_apply(const float* q, const float* k, const float* cos, const float* sin,
                   int64_t rows, int64_t nh, int64_t nkv, int64_t hd, int64_t rotary_dim,
                   const std::vector<int64_t>& sections, float* q_out, float* k_out) override;
  void kv_quant(const float* x, int64_t rows, int64_t cols, int8_t* out_q,
                float* out_s) override;
  void attn_paged(const float* q, const float* gate, const int8_t* kpool,
                  const int8_t* vpool, const float* kscale, const float* vscale,
                  const int64_t* slots, int64_t n, int64_t nh, int64_t nkv, int64_t hd,
                  float scale, float* out) override;
  void conv1d_silu(const float* conv_w, const float* x, float* conv_state, int64_t C,
                   int64_t K, float* out) override;
  void conv1d_silu_seq(const float* conv_w, const float* x, int64_t T, int64_t C,
                       int64_t K, float* conv_state, float* out) override;
  void delta_prologue(const float* q, const float* k, const float* v, const float* b,
                      const float* a, const float* neg_expA, const float* dt_bias,
                      float* q_out, float* k_out, float* v_out, float* beta, float* g,
                      int64_t num_v, int64_t dk, int64_t dv, int64_t rep,
                      float qscale) override;
  void delta_step(const float* q, const float* k, const float* v, const float* beta,
                  const float* g, float* state, int64_t num_v, int64_t dk, int64_t dv,
                  float* out) override;
  void delta_step_record(const float* q, const float* k, const float* v, const float* beta,
                         const float* g, float* state, int64_t num_v, int64_t dk,
                         int64_t dv, float* out, float* record, int64_t slot) override;
  void delta_commit(const float* base, const float* record, int64_t steps, int64_t num_v,
                    int64_t dk, int64_t dv, float* state) override;
};

}  // namespace coffin