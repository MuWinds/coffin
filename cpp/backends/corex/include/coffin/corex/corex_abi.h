// Coffin.cpp -- CoreX kernel C ABI declarations (host-side mirror of the Python
// cxrt/abi.py extraction).
//
// This header is safe to compile with the host C++ compiler (g++/clang++): it
// only carries opaque pointers, plain integer/float codes and the extern "C"
// entry points. The device-side kernels live under backends/corex/kernels and are
// compiled by the CoreX clang toolchain (see cmake/corex.cmake).
//
// ABI convention (mirrors coffin/cxrt/abi.py):
//   * every entry returns 0 on success, 1 on bad geometry / null argument,
//     2 on a kernel launch failure;
//   * the last two parameters are always `(char* err, int errlen)`: an optional
//     caller-provided error buffer;
//   * pointers cross the ABI as `void*`; pointee type has no ABI meaning.
//
// Dtype codes are part of the ABI and must stay in sync with
// backends/corex/kernels/corex_tensor.h and coffin/cxrt/dtypes.py.

#pragma once

#include <cstdint>

namespace coffin {
namespace corex {

//: Cross-language dtype codes (same table as cxrt/dtypes.py DType.code).
enum CxDType : int {
  CX_KF32 = 0,
  CX_KBF16 = 1,
  CX_KI8 = 2,
  CX_KI32 = 3,
  CX_KI64 = 4,
  CX_KU8 = 5,
  CX_KU16 = 6,
  CX_KU32 = 7,
};

#ifdef __cplusplus
extern "C" {
#endif

// ---- projection -----------------------------------------------------------

// W8A16 GEMV, int8-nk weights [N, K], fp32/bf16 activation, per-output fp32
// scale. y = x @ W^T * scale.
int coffin_gemv_nk_i8(const void* wtn, const void* x, int x_code, const void* scale,
                     long long N, long long K, void* y, int threads, int unroll,
                     int width, void* stream, char* err, int errlen);

// Dense GEMV, weights [N, K], activation dtype given by x_code.
int coffin_gemv_nk_dense(const void* wtn, const void* x, int x_code,
                         long long N, long long K, void* y, int threads,
                         void* stream, char* err, int errlen);

// ---- 批量 GEMM（多 token prefill）-----------------------------------------

// 整批 GEMM：y [M, N] = x [M, K] @ W^T，int8-nk 权重，逐行 fp32 scale。
// 与逐行 GEMV 同一数值口径，区别是一次启动覆盖 M 行，避免每 token 一次内核。
int coffin_gemm_seq_i8(const void* wtn, const void* x, int x_code, const void* scale,
                       long long M, long long N, long long K, void* y, int threads,
                       int width, void* stream, char* err, int errlen);

// 整批 GEMM：y [M, N] = x [M, K] @ W^T，dense fp32 权重。
int coffin_gemm_seq_dense(const void* wtn, const void* x, int x_code,
                          long long M, long long N, long long K, void* y, int threads,
                          void* stream, char* err, int errlen);

// ---- norms ---------------------------------------------------------------

int coffin_rms_norm(const void* xp, const void* wp, void* yp, int m, int n,
                    long long pitch, float eps, int code, void* stream,
                    char* errbuf, int errlen);

int coffin_add_rms_norm(const void* addp, void* xp, const void* wp, void* yp,
                        int m, int n, long long pitch, float eps, int code,
                        void* stream, char* errbuf, int errlen);

int coffin_rms_norm_gated(const void* xp, const void* wp, const void* gatep,
                          void* yp, int m, int n, float eps, int code,
                          void* stream, char* errbuf, int errlen);

// ---- elementwise / rope ---------------------------------------------------

int coffin_silu_mul(const void* gatep, const void* upp, void* outp, long long rows,
                    long long width, long long g_pitch, long long u_pitch,
                    long long o_pitch, int code, void* stream, char* errbuf,
                    int errlen);

int coffin_rope_apply(const void* qp, const void* kp, const void* cosp,
                     const void* sinp, void* q_outp, void* k_outp, long long m,
                     long long nh, long long nkv, long long hd, long long rot,
                     void* stream, char* errbuf, int errlen);

// 三轴 mRoPE 设备内核：cos/sin [rows, 3, rotary_dim]，sections [3] 为 device 上的
// 频率段拆分。配对与轴分段与 CPU 参考 / rope.py apply_mrope 一致。
int coffin_mrope_apply(const void* qp, const void* kp, const void* cosp,
                       const void* sinp, const void* sections, void* q_outp,
                       void* k_outp, long long m, long long nh, long long nkv,
                       long long hd, long long rot, void* stream, char* err,
                       int errlen);

int coffin_kv_quant(const void* xp, void* out_qp, void* out_sp, long long m,
                    long long n, long long pitch, int code, void* stream,
                    char* errbuf, int errlen);

// ---- paged attention (decode single token) --------------------------------

// Split-K style decode attention over an int8 K/V pool.
// Pool layout: kc/vc [num_slots, nkv, hd] int8; ks/vs [num_slots, nkv] fp32;
// slots [n] int64 physical pool slots for positions 0..n-1. The Python split-K
// split-workspace / mask variants are not carried over (see README "gaps").
int coffin_attn_slice(const void* q, const void* gate, const void* kc, const void* vc,
                      const void* ks, const void* vs, void* out,
                      const void* slots, int n, int nh, int nkv, int hd, int rep,
                      float scale, void* stream, char* err, int errlen);

// 多 token 因果 prefill 注意力：q/gate [Q, nh, hd]，slots[t] 为位置 t 的池槽位；
// query t 只 attend 历史 0..t。GQA 分组、int8 K/V 池、sigmoid 门控与 decode 路径一致。
int coffin_attn_prefill(const void* q, const void* gate, const void* kc, const void* vc,
                        const void* ks, const void* vs, void* out,
                        const void* slots, int q_rows, int nh, int nkv, int hd,
                        int rep, float scale, void* stream, char* err, int errlen);

// ---- depthwise causal conv1d + SiLU --------------------------------------

int coffin_conv1d_silu(const void* w, const void* x, void* state, void* out,
                       int C, void* stream, char* err, int errlen);

int coffin_conv1d_silu_seq(const void* w, const void* x, void* state, void* out,
                          int T, int C, long long ldx, void* stream, char* err,
                          int errlen);

// ---- gated delta rule -----------------------------------------------------

int coffin_delta_prologue(const void* q, const void* k, const void* v,
                         const void* b, const void* a, const void* neg_expA,
                         const void* dt_bias, void* q_out, void* k_out,
                         void* v_out, void* beta, void* g, double qscale, int rep,
                         int nv, int dk, int dv, void* stream, char* err,
                         int errlen);

int coffin_delta(const void* q, const void* k, const void* v, const void* beta,
                 const void* g, void* st, void* out, void* record, int record_slot,
                 int record_width, int rows, int heads, int dk, int dv, void* stream,
                 char* err, int errlen);

int coffin_delta_commit(const void* base, const void* record, void* st, int heads,
                       int dk, int dv, int steps, void* stream, char* err,
                       int errlen);

#ifdef __cplusplus
}  // extern "C"
#endif

}  // namespace corex
}  // namespace coffin
