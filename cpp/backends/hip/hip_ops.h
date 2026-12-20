// Coffin.cpp -- HIP kernel launcher declarations (host-callable).
//
// Module: coffin/backends/hip。本头文件是纯 C++17 声明，不包含任何 HIP/系统 GPU
// 头；backend_hip.cpp 在 COFFIN_HAVE_HIP 打开时包含它。
//
// 约束：
//   * 所有指针参数均为 device 指针；host 侧的临时分配 / 拷入拷出由 backend_hip.cpp
//     的 RAII 缓冲封装负责，launcher 只负责选择网格并启动内核。
//   * 数值口径与 src/backend_cpu.cpp 逐行对齐：fp32 累加、逐行 int8 scale、
//     kv_quant 就近偶数舍入、attn 门控在加权 V 之后逐元素乘 sigmoid。
//   * 无第三方依赖；仅使用 HIP SDK 运行时。
#pragma once

#include <cstdint>

namespace coffin {
namespace hipops {

// ---- projection ------------------------------------------------------------

// out[m, N] = x[m, K] @ W^T；W 为 dense F32 [N, K]。
void hip_linear_dense(const float* W, const float* x, int64_t m, int64_t n, int64_t k,
                      float* out);

// out[m, N] = (x @ q^T) * scale[o]；q 为 int8-nk [N, K]。
void hip_linear_i8(const int8_t* q, const float* scale, const float* x, int64_t m,
                   int64_t n, int64_t k, float* out);

// ---- norms -----------------------------------------------------------------

void hip_rms_norm(const float* x, const float* gain, int64_t rows, int64_t cols, float eps,
                  float* out);

// x 就地累加 add，再对和做 RMSNorm；同时把 x+add 写回 x 缓冲。
void hip_add_rms_norm(float* x, const float* add, const float* gain, int64_t rows,
                      int64_t cols, float eps, float* out);

void hip_rms_norm_gated(const float* x, const float* gain, const float* gate, int64_t rows,
                        int64_t dv, float eps, float* out);

void hip_silu_mul(const float* gate, const float* up, int64_t n, float* out);

// ---- RoPE ------------------------------------------------------------------

// q [rows, nh, hd]，k [rows, nkv, hd]；cos/sin [rows, rotary_dim]。
void hip_rope(const float* q, const float* k, const float* cos, const float* sin,
              int64_t rows, int64_t nh, int64_t nkv, int64_t hd, int64_t rotary_dim,
              float* q_out, float* k_out);

// cos/sin [rows, 3, rotary_dim]；sections 为 device 上的 3 段频率拆分。
void hip_mrope(const float* q, const float* k, const float* cos, const float* sin,
               int64_t rows, int64_t nh, int64_t nkv, int64_t hd, int64_t rotary_dim,
               const int64_t* sections, float* q_out, float* k_out);

// ---- KV quantisation --------------------------------------------------------

void hip_kv_quant(const float* x, int64_t rows, int64_t cols, int8_t* out_q, float* out_s);

// ---- paged attention ---------------------------------------------------------

// kc/vc 为按 slots[] 紧凑后的 [n, nkv, hd]；ksc/vsc 为紧凑后的 [n, nkv]。
void hip_attn_paged(const float* q, const float* gate, const int8_t* kc, const int8_t* vc,
                    const float* ksc, const float* vsc, int64_t n, int64_t nh, int64_t nkv,
                    int64_t hd, float scale, float* out);

// 多 token 因果 prefill：q/gate [q_rows, nh, hd]，slots[t] 为位置 t 的池槽位；
// query t 只 attend 历史 0..t。kc/vc/ksc/vsc 为按 slots[] 紧凑后的池数据。
void hip_attn_prefill(const float* q, const float* gate, const int8_t* kc, const int8_t* vc,
                      const float* ksc, const float* vsc, const int64_t* slots,
                      int64_t q_rows, int64_t nh, int64_t nkv, int64_t hd, float scale,
                      float* out);

// ---- depthwise causal conv1d + SiLU ----------------------------------------

void hip_conv1d_silu(const float* conv_w, const float* x, float* conv_state, int64_t C,
                     int64_t K, float* out);

void hip_conv1d_silu_seq(const float* conv_w, const float* x, int64_t T, int64_t C, int64_t K,
                         float* conv_state, float* out);

// ---- gated delta rule -------------------------------------------------------

void hip_delta_prologue(const float* q, const float* k, const float* v, const float* b,
                        const float* a, const float* neg_expA, const float* dt_bias,
                        float* q_out, float* k_out, float* v_out, float* beta, float* g,
                        int64_t num_v, int64_t dk, int64_t dv, int64_t rep, float qscale);

void hip_delta_step(const float* q, const float* k, const float* v, const float* beta,
                    const float* g, float* state, int64_t num_v, int64_t dk, int64_t dv,
                    float* out);

void hip_delta_step_record(const float* q, const float* k, const float* v, const float* beta,
                           const float* g, float* state, int64_t num_v, int64_t dk, int64_t dv,
                           float* out, float* record, int64_t slot);

void hip_delta_commit(const float* base, const float* record, int64_t steps, int64_t num_v,
                      int64_t dk, int64_t dv, float* state);

}  // namespace hipops
}  // namespace coffin
