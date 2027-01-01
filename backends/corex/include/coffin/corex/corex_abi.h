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

// projection

// W8A16 GEMV, int8-nk weights [N, K], fp32/bf16 activation, per-output fp32
// scale. y = x @ W^T * scale.
int coffin_gemv_nk_i8(const void* wtn, const void* x, int x_code, const void* scale,
                     long long N, long long K, void* y, int threads, int unroll,
                     int width, void* stream, char* err, int errlen);

// Dense GEMV, weights [N, K], activation dtype given by x_code.
int coffin_gemv_nk_dense(const void* wtn, const void* x, int x_code,
                         long long N, long long K, void* y, int threads,
                         void* stream, char* err, int errlen);

// 批量 GEMM（多 token prefill）

// 整批 GEMM：y [M, N] = x [M, K] @ W^T，int8-nk 权重，逐行 fp32 scale。
// 与逐行 GEMV 同一数值口径，区别是一次启动覆盖 M 行，避免每 token 一次内核。
int coffin_gemm_seq_i8(const void* wtn, const void* x, int x_code, const void* scale,
                       long long M, long long N, long long K, void* y, int threads,
                       int width, void* stream, char* err, int errlen);

// 整批 GEMM：y [M, N] = x [M, K] @ W^T，dense fp32 权重。
int coffin_gemm_seq_dense(const void* wtn, const void* x, int x_code,
                          long long M, long long N, long long K, void* y, int threads,
                          void* stream, char* err, int errlen);

// norms

int coffin_rms_norm(const void* xp, const void* wp, void* yp, int m, int n,
                    long long pitch, float eps, int code, void* stream,
                    char* errbuf, int errlen);

int coffin_add_rms_norm(const void* addp, void* xp, const void* wp, void* yp,
                        int m, int n, long long pitch, float eps, int code,
                        void* stream, char* errbuf, int errlen);

int coffin_rms_norm_gated(const void* xp, const void* wp, const void* gatep,
                          void* yp, int m, int n, float eps, int code,
                          void* stream, char* errbuf, int errlen);

// elementwise / rope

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

// paged attention (decode single token)

// Split-K style decode attention over an int8 K/V pool.
// Pool layout: kc/vc [num_slots, nkv, hd] int8; ks/vs [num_slots, nkv] fp32;
// slots [n] int64 physical pool slots for positions 0..n-1. The Python split-K
// split-workspace / mask variants are not carried over (see README "gaps").
int coffin_attn_slice(const void* q, const void* gate, const void* kc, const void* vc,
                      const void* ks, const void* vs, void* out,
                      const void* slots, int n, int nh, int nkv, int hd, int rep,
                      float scale, void* stream, char* err, int errlen);

// 多 token 因果 prefill 注意力：q/gate [Q, nh, hd]，slots[i] 为位置 i 的池槽位；
// query 行 r 位于序列位置 q_off + r，只 attend 历史 0..q_off+r（q_off=0 即整段预填充）。
// slots 必须覆盖 [0, q_off + q_rows)。
int coffin_attn_prefill(const void* q, const void* gate, const void* kc, const void* vc,
                        const void* ks, const void* vs, void* out,
                        const void* slots, int q_rows, int nh, int nkv, int hd,
                        int rep, int q_off, float scale, void* stream, char* err,
                        int errlen);

// depthwise causal conv1d + SiLU

int coffin_conv1d_silu(const void* w, const void* x, void* state, void* out,
                       int C, void* stream, char* err, int errlen);

int coffin_conv1d_silu_seq(const void* w, const void* x, void* state, void* out,
                          int T, int C, long long ldx, void* stream, char* err,
                          int errlen);

// gated delta rule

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

// W8A8 prefill (quant + libcublas TN + epilogue)

// Per-token symmetric int8 activation quantisation (amax floor 1e-5, rn, [-127,127]).
int coffin_quant_act_i8(const void* xp, void* out_qp, void* out_sp, long long m,
                        long long k, int code, void* stream, char* errbuf,
                        int errlen);

// Out[m, col] = (float)c[m, col] * xs[m] * ws[col] with fixed 16x8 grid blocks.
int coffin_w8a8_epilogue(const void* cp, const void* xsp, const void* wsp, void* outp,
                         long long rows, long long cols, long long stride, int code,
                         void* stream, char* errbuf, int errlen);

// split-K paged decode attention

int coffin_attn_slice_split(const void* q, const void* kc, const void* vc,
                            const void* ks, const void* vs, const void* slots,
                            void* part_acc, void* part_ml, int n, int nh, int nkv,
                            int hd, int rep, int split, float scale, void* stream,
                            char* err, int errlen);

int coffin_attn_combine(const void* part_acc, const void* part_ml, const void* gate,
                        void* out, int nh, int hd, int split, void* stream, char* err,
                        int errlen);

// Qwen3.5 device-resident glue ops

int coffin_embed_lookup_f32(const void* table, const void* token_ids, void* out,
                            int count, int hidden, int vocab, void* stream,
                            char* err, int errlen);

int coffin_embed_lookup_i8(const void* wq, const void* scale, const void* token_ids,
                           void* out, int count, int hidden, int vocab, void* stream,
                           char* err, int errlen);

int coffin_qweight_slice_rows(const void* src, void* dst, long long rows,
                              long long cols, long long src_stride, void* stream,
                              char* err, int errlen);

int coffin_add_inplace_f32(void* dst, const void* src, long long n, void* stream,
                           char* err, int errlen);

int coffin_split_qg_f32(const void* qkv, void* q_out, void* gate_out, void* k_out,
                        void* v_out, int rows, int nh, int nkv, int hd, void* stream,
                        char* err, int errlen);

int coffin_split_qkvzba_f32(const void* fused, void* qkv_out, void* z_out,
                            void* b_out, void* a_out, int rows, int conv_dim,
                            int vdim, int num_v, void* stream, char* err, int errlen);

int coffin_kv_write_paged(void* kc, void* vc, void* ks, void* vs,
                          const void* k_i8, const void* k_s,
                          const void* v_i8, const void* v_s,
                          const void* slots, int rows, int nkv, int hd,
                          void* stream, char* err, int errlen);

int coffin_delta_prologue_seq(const void* qkv, const void* b, const void* a,
                              const void* neg_expA, const void* dt_bias,
                              void* q_out, void* k_out, void* v_out,
                              void* beta, void* g, double qscale,
                              int rows, int rep, int nv, int dk, int dv,
                              int kdim, int conv_dim,
                              void* stream, char* err, int errlen);

// BI-V100 tuned bf16x GEMV & fused Qwen3.5 decode kernels

int coffin_gemv_nk_i8_bf16x(const void* wtn, const void* x_bf16, const void* scale,
                            long long N, long long K, void* y_f32, void* stream,
                            char* err, int errlen);

int coffin_gemv_gu_silu_bf16x(const void* wtn, const void* x_bf16, const void* scale,
                              long long I, long long K, void* y_bf16, void* stream,
                              char* err, int errlen);

int coffin_rms_norm_to_bf16(const void* xp, const void* wp, void* y_bf16, int m, int n,
                            long long pitch, float eps, void* stream,
                            char* errbuf, int errlen);

int coffin_add_rms_norm_to_bf16(const void* addp, void* xp, const void* wp,
                                void* y_bf16, int m, int n, long long pitch,
                                float eps, void* stream, char* errbuf, int errlen);

int coffin_rms_norm_gated_to_bf16(const void* xp, const void* wp, const void* gatep,
                                  void* y_bf16, int m, int n, float eps, void* stream,
                                  char* errbuf, int errlen);

int coffin_full_attn_prep_decode(const void* qkv, const void* q_norm, const void* k_norm,
                                 const void* cos_row, const void* sin_row,
                                 void* q_out, void* gate_out,
                                 void* kc, void* vc, void* ks, void* vs,
                                 int64_t slot, int nh, int nkv, int hd, int rot,
                                 float eps, void* stream, char* err, int errlen);

int coffin_conv_delta_prologue_decode(const void* conv_w, const void* qkv,
                                      const void* b, const void* a,
                                      const void* neg_expA, const void* dt_bias,
                                      const void* conv_state_in,
                                      void* conv_state_out,
                                      void* q_out, void* k_out, void* v_out,
                                      void* beta, void* g,
                                      double qscale, int rep, int nv,
                                      int dk, int dv, int kdim, int conv_dim,
                                      void* stream, char* err, int errlen);

int coffin_delta_seq(const void* q, const void* k, const void* v,
                     const void* beta, const void* g, void* st, void* out,
                     int T, int heads, int dk, int dv, void* stream,
                     char* err, int errlen);

int coffin_attn_decode_short(const void* q, const void* gate,
                             const void* kc, const void* vc,
                             const void* ks, const void* vs,
                             const void* slots, void* out,
                             int n, int nh, int nkv, int hd, int rep,
                             float scale, void* stream, char* err, int errlen);

int coffin_silu_mul_to_bf16(const void* gate_f32, const void* up_f32,
                            void* out_bf16, long long n,
                            void* stream, char* err, int errlen);

int coffin_f32_to_bf16(const void* in_f32, void* out_bf16, long long n,
                       void* stream, char* err, int errlen);

int coffin_interleave_gu_i8(const void* w_src, const void* s_src,
                            void* w_dst, void* s_dst,
                            long long I, long long K,
                            void* stream, char* err, int errlen);

int coffin_gemv_gu_silu_intlv_bf16x(const void* w_intlv, const void* x_bf16,
                                    const void* s_intlv, long long I, long long K,
                                    void* y_bf16, void* stream,
                                    char* err, int errlen);

int coffin_delta_rms_gated_bf16(const void* q, const void* k, const void* v,
                                const void* beta, const void* g, void* st,
                                const void* norm_w, const void* z,
                                void* out_bf16, int heads, int dk, int dv,
                                float eps, void* stream, char* err, int errlen);

int coffin_delta_rms_gated_f16(const void* q, const void* k, const void* v,
                               const void* beta, const void* g, void* st,
                               const void* norm_w, const void* z,
                               void* out_f16, int heads, int dk, int dv,
                               float eps, void* stream, char* err, int errlen);

int coffin_attn_decode_short_bf16(const void* q, const void* gate,
                                  const void* kc, const void* vc,
                                  const void* ks, const void* vs,
                                  const void* slots, void* out_bf16,
                                  int n, int nh, int nkv, int hd, int rep,
                                  float scale, void* stream, char* err, int errlen);

int coffin_attn_prefill_gqa4(const void* q, const void* gate,
                             const void* kc, const void* vc,
                             const void* ks, const void* vs,
                             void* out, const void* slots,
                             int q_rows, int nh, int nkv, int hd,
                             int q_off, float scale, void* stream, char* err, int errlen);

int coffin_attn_decode_gqa4_split(const void* q, const void* kc, const void* vc,
                                  const void* ks, const void* vs,
                                  const void* slots, void* part_acc, void* part_ml,
                                  int n, int nh, int nkv, int hd, int split,
                                  float scale, void* stream, char* err, int errlen);

// Prefill W8A8 / GDN / Flash-style libcublas FP16 helpers

int coffin_w8a8_gu_silu_quant_i8(const void* c_i32, const void* xs_f32,
                                 const void* ws_f32, void* out_q, void* out_s,
                                 long long m, long long I, void* stream,
                                 char* err, int errlen);

int coffin_delta_prologue_seq_strided(const void* qkv, const void* b, const void* a,
                                      const void* neg_expA, const void* dt_bias,
                                      void* q_out, void* k_out, void* v_out,
                                      void* beta, void* g, double qscale,
                                      int rows, int rep, int nv, int dk, int dv,
                                      int kdim, int conv_dim, int ba_stride,
                                      void* stream, char* err, int errlen);

int coffin_rms_norm_gated_strided(const void* xp, const void* wp,
                                  const void* gatep, void* yp,
                                  int tokens, int num_v, int dv,
                                  long long gate_stride, float eps,
                                  void* stream, char* errbuf, int errlen);

int coffin_attn_prefill_pack_f16(const void* q_f32, const void* kc_i8,
                                 const void* vc_i8, const void* ks_f32,
                                 const void* vs_f32, const void* slots_i64,
                                 void* q_f16, void* k_f16, void* v_f16,
                                 int T, int nh, int nkv, int hd,
                                 void* stream, char* err, int errlen);

int coffin_softmax_causal_f16(void* sc_f16, int batch, int T, int q_off,
                              void* stream, char* err, int errlen);

int coffin_attn_prefill_unpack_gate_f16(const void* o_f16, const void* gate_f32,
                                        void* out_f32, int T, int nh, int hd,
                                        void* stream, char* err, int errlen);

int coffin_full_attn_prep_prefill_f16(
    const void* qkv, const void* q_norm, const void* k_norm,
    const void* cos_tbl, const void* sin_tbl,
    void* gate_out, void* q_f16, void* k_f16, void* v_f16,
    void* kc, void* vc, void* ks, void* vs,
    const void* slots_i64, int T, int nh, int nkv, int hd, int rot,
    float eps, void* stream, char* err, int errlen);

// C=64 Block-Schur Tensor Core WY GDN prefill kernels

int coffin_gdn_wy_prologue_pack_f16(
    const void* conv_out, const void* b_in, const void* a_in,
    const void* neg_expA, const void* dt_bias,
    void* Qh, void* Kh, void* Vb, void* QGh,
    void* G_out, void* gl_out, void* egl_out, void* beta_out, void* beg_out,
    double qscale, int T, int rep, int H, int kdim, int conv_dim,
    int ba_stride, int NC, void* stream, char* err, int errlen);

int coffin_gdn_wy_mask_inv16_f16(
    void* KK_A, void* QK, const void* beta_c, const void* G_in,
    int T, int H, int NC, void* stream, char* err, int errlen);

int coffin_gdn_wy_merge16_f16(
    void* A, int H, int NC, void* stream, char* err, int errlen);

int coffin_gdn_wy_scale_a_cols_f16(
    const void* A, void* Aw, const void* beg,
    int H, int NC, void* stream, char* err, int errlen);

int coffin_gdn_wy_scan_prep_f16(
    const void* Uh, void* Us, void* S, void* S_all,
    const void* gl, const void* egl, int cid, int H, int NC,
    void* stream, char* err, int errlen);

int coffin_gdn_wy_load_st_f16(const void* st, void* Sh, int n,
                              void* stream, char* err, int errlen);

int coffin_gdn_wy_store_st_f16(const void* Sh, void* st, int n,
                               void* stream, char* err, int errlen);

// Fused prefill norm + int8 activation quantization

int coffin_rms_norm_quant_i8(const void* xp, const void* wp,
                             void* out_q, void* out_s,
                             int m, int n, long long pitch, float eps,
                             void* stream, char* err, int errlen);

int coffin_add_rms_norm_quant_i8(const void* addp, void* xp, const void* wp,
                                 void* out_q, void* out_s,
                                 int m, int n, long long pitch, float eps,
                                 void* stream, char* err, int errlen);

int coffin_rms_norm_gated_oh_f16_quant_i8(
    const void* Oh, const void* wp, const void* gate_strided,
    void* out_q, void* out_s,
    int T, int H, int NC, int C, int D, long long gate_stride, float eps,
    void* stream, char* err, int errlen);

int coffin_rms_norm_gated_oh_f16(
    const void* Oh, const void* wp, const void* gate_strided, void* y_f32,
    int T, int H, int NC, int C, int D, long long gate_stride, float eps,
    void* stream, char* err, int errlen);

// Chunked prefill (start_pos > 0) FP16 attention helpers

int coffin_softmax_causal_f16_rect(void* sc_f16, int batch, int q_rows,
                                   int k_len, int q_off,
                                   void* stream, char* err, int errlen);

int coffin_attn_prefill_pack_kv_f16(const void* kc_i8, const void* vc_i8,
                                    const void* ks_f32, const void* vs_f32,
                                    const void* slots_i64,
                                    void* k_f16, void* v_f16,
                                    int k_len, int nkv, int hd,
                                    void* stream, char* err, int errlen);

// 对齐到 8 的倍数以避开 BI-V100 libcublas FP16 奇数/非对齐回退（实测快 2.4-4.1x）。
int coffin_full_attn_prep_prefill_f16_pad(
    const void* qkv, const void* q_norm, const void* k_norm,
    const void* cos_tbl, const void* sin_tbl,
    void* gate_out, void* q_f16, void* k_f16, void* v_f16,
    void* kc, void* vc, void* ks, void* vs,
    const void* slots_i64, int T, int q_pad, int nh, int nkv, int hd, int rot,
    float eps, void* stream, char* err, int errlen);

int coffin_attn_prefill_pack_kv_f16_pad(const void* kc_i8, const void* vc_i8,
                                        const void* ks_f32, const void* vs_f32,
                                        const void* slots_i64,
                                        void* k_f16, void* v_f16,
                                        int k_len, int k_pad, int nkv, int hd,
                                        void* stream, char* err, int errlen);

int coffin_softmax_causal_f16_rect_pad(void* sc_f16, int batch, int q_rows,
                                       int q_pad, int k_len, int k_pad, int q_off,
                                       void* stream, char* err, int errlen);

int coffin_attn_prefill_unpack_gate_f16_pad(const void* o_f16,
                                            const void* gate_f32,
                                            void* out_f32,
                                            int T, int q_pad, int nh, int hd,
                                            void* stream, char* err, int errlen);

// ATG / BI-V100 NT+ldc32 prefill & zero-spin decode fusions

int coffin_transpose_i8(const void* src, void* dst,
                        long long rows, long long cols,
                        long long src_ld, long long dst_ld,
                        void* stream, char* errbuf, int errlen);

int coffin_w8a8_epilogue_ldc(const void* cp, const void* xsp, const void* wsp,
                             void* outp, long long rows, long long cols,
                             long long ldc, long long out_stride, int code,
                             void* stream, char* errbuf, int errlen);

int coffin_w8a8_gu_silu_quant_i8_ldc(const void* c_i32, const void* xs_f32,
                                     const void* ws_f32, void* out_q, void* out_s,
                                     long long m, long long I, long long ldc,
                                     void* stream, char* errbuf, int errlen);

int coffin_gemv_gu_silu_tpr_bf16x(const void* wtn, const void* x_bf16,
                                  const void* scale, long long I, long long K,
                                  void* y_bf16, void* stream,
                                  char* err, int errlen);

int coffin_gemv_nk_i8_bf16x_add_rms(const void* wtn, const void* x_bf16,
                                    const void* scale, long long N, long long K,
                                    void* y_tmp, void* res_x, const void* norm_w,
                                    void* out_bf16, void* counter, float eps,
                                    void* stream, char* err, int errlen);

// ATG 4-bit dyadic group-128 decode kernels (__hfma2 FP16x2)

int coffin_pack_i8_to_i4_g128(const void* w_i8, const void* row_scale,
                              void* out_w4, void* out_gs,
                              long long N, long long K,
                              void* stream, char* errbuf, int errlen);

int coffin_gemv_i4_g128_h2(const void* w4, const void* gs_f16,
                           const void* x_f16, long long N, long long K,
                           void* y_f32, void* stream,
                           char* err, int errlen);

int coffin_gemv_gu_silu_i4_h2(const void* w4, const void* gs_f16,
                              const void* x_f16, long long I, long long K,
                              void* y_f16, void* stream,
                              char* err, int errlen);

int coffin_gemv_i4_g128_h2_tpr128(const void* w4, const void* gs_f16,
                                  const void* x_f16, long long N, long long K,
                                  void* y_f32, void* stream,
                                  char* err, int errlen);

int coffin_gemv_gu_silu_i4_h2_tpr128(const void* w4, const void* gs_f16,
                                      const void* x_f16, long long I, long long K,
                                      void* y_f16, void* stream,
                                      char* err, int errlen);

int coffin_gemv_gu_silu_i4_h2_bf16(const void* w4, const void* gs_f16,
                                   const void* x_f16, long long I, long long K,
                                   void* y_bf16, void* stream,
                                   char* err, int errlen);

int coffin_gemv_i4_g128_h2_add_rms_f16(const void* w4, const void* gs_f16,
                                       const void* x_f16, long long N, long long K,
                                       void* y_tmp, void* res_x,
                                       const void* norm_w, void* out_f16,
                                       void* counter, float eps,
                                       void* stream, char* err, int errlen);

int coffin_bf16_to_f16(const void* in_bf16, void* out_f16, long long n,
                       void* stream, char* err, int errlen);

int coffin_f32_to_f16(const void* in_f32, void* out_f16, long long n,
                      void* stream, char* err, int errlen);

int coffin_rms_norm_to_f16(const void* xp, const void* wp, void* y_f16,
                           int m, int n, long long pitch, float eps,
                           void* stream, char* errbuf, int errlen);

int coffin_add_rms_norm_to_f16(const void* addp, void* xp, const void* wp,
                               void* y_f16, int m, int n, long long pitch,
                               float eps, void* stream, char* errbuf, int errlen);

// Qwen4-Exp / Qwen4-35B-A3B kernels (sigmoid GDN, HC, MoE, GQA8, PLE)

int coffin_delta_rms_gated_sig_bf16(const void* q, const void* k, const void* v,
                                    const void* beta, const void* g, void* st,
                                    const void* norm_w, const void* z,
                                    void* out_bf16, int heads, int dk, int dv,
                                    float eps, void* stream, char* err, int errlen);

int coffin_delta_rms_gated_sig_f16(const void* q, const void* k, const void* v,
                                   const void* beta, const void* g, void* st,
                                   const void* norm_w, const void* z,
                                   void* out_f16, int heads, int dk, int dv,
                                   float eps, void* stream, char* err, int errlen);

int coffin_rms_norm_gated_oh_f16_sig_quant_i8(
    const void* Oh, const void* wp, const void* gate_strided,
    void* out_q, void* out_s,
    int T, int H, int NC, int C, int D, long long gate_stride, float eps,
    void* stream, char* err, int errlen);

int coffin_rms_norm_gated_sig_strided(const void* xp, const void* wp,
                                      const void* gatep, void* yp,
                                      int tokens, int num_v, int dv,
                                      long long gate_stride, float eps,
                                      void* stream, char* errbuf, int errlen);

// Embedding lookup (BF16 table -> F32 repeated across hc streams)
int coffin_embed_lookup_bf16_repeat(const void* table_bf16, const void* token_ids_i32,
                                    void* out_f32, int T, int H, int hc,
                                    void* stream, char* err, int errlen);

// Hyper-connections (grouped zero-centered RMSNorm with pre-folded gain 1+w)
int coffin_grouped_rms_zero_multi(const void* x_f32, const void* gain_f32,
                                  void* xn_f32, void* xn_f16, void* xn_bf16,
                                  void* xn_q, void* xn_s,
                                  int T, int hc, int H, float eps,
                                  void* stream, char* err, int errlen);

int coffin_hc_inject_grouped_rms_multi(const void* h_f32, const void* prev_xn_f32,
                                       const void* inject_f32, const void* gain_f32,
                                       void* x_out_f32, void* xn_f32,
                                       void* xn_f16, void* xn_bf16,
                                       void* xn_q, void* xn_s,
                                       int T, int hc, int H, float eps,
                                       void* stream, char* err, int errlen);

// Fused decode HC read step 1: down(xn_f16) -> silu(v/hc) -> low_f16 + write(xn_f32) -> inject
int coffin_hc_down_write_i4_decode(const void* down_w4, const void* down_gs,
                                   const void* write_f32, const void* xn_f16,
                                   const void* xn_f32,
                                   void* low_f16, void* inject_f32,
                                   int R, int hc, int hcH,
                                   void* stream, char* err, int errlen);

// Fused decode HC read step 2: up(low_f16) -> sigmoid * xn_f32 -> mean/hc -> mixed (f16/bf16/f32)
int coffin_hc_up_mix_i4_decode(const void* up_w4, const void* up_gs,
                               const void* low_f16, const void* xn_f32,
                               void* mixed_f16, void* mixed_bf16, void* mixed_f32,
                               int hc, int H, int R,
                               void* stream, char* err, int errlen);

// Prefill HC helpers
int coffin_silu_scale_quant_i8(const void* in_f32, float scale,
                               void* out_q, void* out_s,
                               int T, int R,
                               void* stream, char* err, int errlen);

int coffin_silu_scale_f32_inplace(void* buf_f32, float scale, long long n,
                                  void* stream, char* err, int errlen);

int coffin_hc_write_gate_f32(const void* write_w_f32, const void* xn_f32,
                             void* inject_f32, int T, int hc, int hcH,
                             void* stream, char* err, int errlen);

// Qwen4 hc=4, hidden=2048. Consume the padded INT32 GEMM result directly.
int coffin_q4_hc_mix_i32(const void* up_i32, int ldc, const void* xs, const void* ws,
                         const void* xn, void* mixed, void* mixed_f16, void* mixed_q,
                         void* mixed_s, int T, void* stream, char* err, int errlen);

int coffin_hc_up_mix_prefill(const void* up_f32, const void* xn_f32,
                             void* mixed_f32, void* mixed_f16,
                             void* mixed_q, void* mixed_s,
                             int T, int hc, int H,
                             void* stream, char* err, int errlen);

int coffin_hc_inject_f32(const void* h_f32, const void* prev_xn_f32,
                         const void* inject_f32, void* x_out_f32,
                         int T, int hc, int H,
                         void* stream, char* err, int errlen);

// MoE router + shared expert
// Single-token Qwen4 router only (E=256, H=2048, K=8). Row-major BF16 or F32 weights.
int coffin_q4_router_top8_decode(
    const void* router_w, int weights_bf16, const void* x_f32, void* logits_f32,
    void* sel_i32, void* wgt_f32, int norm_topk, void* stream, char* err, int errlen);

int coffin_moe_router_topk_f32(const void* router_w_f32, const void* x_f32,
                               void* logits_f32, void* sel_i32, void* wgt_f32,
                               int T, int E, int H, int top_k, int norm_topk,
                               void* stream, char* err, int errlen);

int coffin_quant_f32_to_i8_per_row(const void* in_f32, void* out_i8, void* out_scale,
                                   long long rows, long long K,
                                   void* stream, char* err, int errlen);

int coffin_moe_router_topk_i8(const void* router_w_i8, const void* router_s_f32,
                              const void* x_f32, void* logits_f32,
                              void* sel_i32, void* wgt_f32,
                              int T, int E, int H, int top_k, int norm_topk,
                              void* stream, char* err, int errlen);

int coffin_gemv_i4_g128_h2_tpr64(const void* w4, const void* gs_f16,
                                 const void* x_f16, long long N, long long K,
                                 void* y_f32, void* stream,
                                 char* err, int errlen);

int coffin_moe_shared_gate_silu_f16(const void* gu_f32, void* inter_f16,
                                    int T, int S,
                                    void* stream, char* err, int errlen);

int coffin_moe_shared_gate_add_f32(const void* x_f32, const void* gate_w_f32,
                                   const void* shared_out_f32, void* routed_f32,
                                   int T, int H,
                                   void* stream, char* err, int errlen);

// MoE W4G128 routed experts -- DECODE (M=1, zero host sync)
int coffin_moe_w4g128_gu_silu_decode(const void* gu_w4, const void* gu_gs,
                                     const void* x_f16, const void* sel_i32,
                                     void* inter_f16, int top_k, int I, int H,
                                     void* stream, char* err, int errlen);

int coffin_moe_w4g128_down_decode(const void* dn_w4, const void* dn_gs,
                                  const void* inter_f16, const void* sel_i32,
                                  const void* wgt_f32, void* part_f32, void* out_f32,
                                  int top_k, int H, int I, int mode,
                                  void* stream, char* err, int errlen);

int coffin_hc_down_write_i8_decode(
    const void* down_i8, const void* down_s, const void* write_f32,
    const void* xn_f32, void* low_f32, void* inject_f32,
    int R, int hc, int hcH, void* stream, char* err, int errlen);

int coffin_hc_up_mix_i8_decode(
    const void* up_i8, const void* up_s, const void* low_f32,
    const void* xn_f32, void* mixed_f16, void* mixed_f32,
    int hc, int H, int R, void* stream, char* err, int errlen);

// Shared intermediate holds I activations followed by the scalar gate.
int coffin_q4_moe_gu_gate_decode(
    const void* gu_w4, const void* gu_gs, const void* sh_gu_i8, const void* sh_gu_s,
    const void* x_f16, const void* x_f32, const void* sel_i32,
    void* inter_f16, void* sh_inter_f32, const void* sh_gate_w_f32,
    int top_k, int I, int H, void* stream, char* err, int errlen);

int coffin_q4_moe_down_decode(
    const void* dn_w4, const void* dn_gs, const void* sh_dn_i8, const void* sh_dn_s,
    const void* inter_f16, const void* sh_inter_f32, const void* sel_i32,
    const void* wgt_f32,
    void* out_f32, int top_k, int H, int I, void* stream, char* err, int errlen);

// Fused MoE routed + shared expert decode (eliminates shared_gu + shared_dn + shared_gate_add launches!)
int coffin_moe_w4g128_gu_silu_fused_decode(const void* gu_w4, const void* gu_gs,
                                           const void* sh_gu_w4, const void* sh_gu_gs,
                                           const void* x_f16, const void* sel_i32,
                                           void* inter_f16, void* sh_inter_f16,
                                           int top_k, int I, int H,
                                           void* stream, char* err, int errlen);

int coffin_moe_w4g128_down_fused_decode(const void* dn_w4, const void* dn_gs,
                                        const void* sh_dn_w4, const void* sh_dn_gs,
                                        const void* inter_f16, const void* sh_inter_f16,
                                        const void* sel_i32, const void* wgt_f32,
                                        const void* x_f32, const void* sh_gate_w_f32,
                                        void* out_f32, int top_k, int H, int I,
                                        void* stream, char* err, int errlen);

// Single-expert W4G128 -> F32/F16 for tiny cnt experts in prefill
int coffin_moe_w4g128_gu_silu_one_range(const void* gu_w4, const void* gu_gs,
                                        const void* x_sorted_f16, void* inter_sorted_f16,
                                        int e, int p0, int cnt, int I, int H,
                                        void* stream, char* err, int errlen);

int coffin_moe_w4g128_down_one_range(const void* dn_w4, const void* dn_gs,
                                     const void* inter_sorted_f16, void* out_sorted_f32,
                                     int e, int p0, int cnt, int H, int I,
                                     void* stream, char* err, int errlen);

// Batched multi-expert W4G128 -> F16 dequant (for L2-hot cublas prefill)
int coffin_hc_write_gate_f32_tiled(const void* write_w_f32, const void* xn_f32,
                                   void* inject_f32, int T, int hc, int hcH,
                                   void* stream, char* err, int errlen);

int coffin_hc_write_sigmoid_inplace(void* inject_f32, int n, float inv_hc,
                                    void* stream, char* err, int errlen);

int coffin_moe_shared_gate_silu_f16_from_f16(const void* gu_f16, void* inter_f16,
                                             int T, int S,
                                             void* stream, char* err, int errlen);

int coffin_moe_w4g128_gu_silu_fused_decode_tpr32(const void* gu_w4, const void* gu_gs,
                                                 const void* sh_gu_w4, const void* sh_gu_gs,
                                                 const void* x_f16, const void* sel_i32,
                                                 void* inter_f16, void* sh_inter_f16,
                                                 int top_k, int I, int H,
                                                 void* stream, char* err, int errlen);

// ATG Pillar 1: Persistent 16-SM convex-hull fused HC inject+RMS+down+write+up_mix (+optional INT8 router+top8).
// Requires exact 16-SM BI-V100 co-residency (grid=16, block=256, 1 block/SM).
// `bar_ctrs` points to 4 uint32 device counters zero-initialized ONCE at startup;
// `bar_target` increments by 16 on EVERY launch (wrap-safe modular comparison, zero resets!).
int coffin_hc_inj_read_16sm_decode(
    int do_inject, int do_rms, int do_router, int has_write,
    const void* h_f32, float* x_f32, const float* inj_in_f32,
    const float* gain_f32, float* xn_f32, void* xn_f16,
    const void* down_w4, const void* down_gs, const float* write_f32,
    void* low_f16, float* inj_out_f32,
    const void* up_w4, const void* up_gs,
    void* mix_f16, float* mix_f32,
    const void* router_w_i8, const float* router_s_f32,
    float* logits_f32, int32_t* sel_i32, float* wgt_f32,
    uint32_t* bar_ctrs, uint32_t bar_target,
    int hc, int H, int R, int E, int top_k, int norm_topk, float eps,
    void* stream, char* err, int errlen);

// High-occupancy 64-block (4 blocks/SM = 32 warps/SM) persistent HC+router decode fusion.
int coffin_hc_inj_read_64blk_decode(
    int do_inject, int do_rms, int do_router, int has_write,
    const void* h_f32, float* x_f32, const float* inj_in_f32,
    const float* gain_f32, float* xn_f32, void* xn_f16,
    const void* down_w4, const void* down_gs, const float* write_f32,
    void* low_f16, float* inj_out_f32,
    const void* up_w4, const void* up_gs,
    void* mix_f16, float* mix_f32,
    const void* router_w_i8, const float* router_s_f32,
    float* logits_f32, int32_t* sel_i32, float* wgt_f32,
    uint32_t* bar_ctrs, uint32_t bar_target,
    int hc, int H, int R, int E, int top_k, int norm_topk, float eps,
    void* stream, char* err, int errlen);

// Single-launch 64-block fused INT8 router logits + parallel top-8 softmax (saves 40 launches/tok!).
int coffin_moe_router_i8_fused_64blk(
    const void* router_w_i8, const float* router_s_f32, const float* x_f32,
    float* logits_f32, int32_t* sel_i32, float* wgt_f32,
    uint32_t* bar_ctr, uint32_t bar_target,
    int E, int H, int top_k, int norm_topk,
    void* stream, char* err, int errlen);

// ATG chord-routing prefill helpers: batched W4G128 -> INT8 [K, N] transposed + per-row scale,
// and chord-strided (ldc) w8a8 gu_silu -> INT8 epilogue.
int coffin_dequant_w4g128_batch_to_i8_kn(
    const void* w4_base, const void* gs_base, const int32_t* exp_ids, int B,
    void* out_w_kn, void* out_scale, int N, int K,
    void* stream, char* err, int errlen);

int coffin_w8a8_gu_silu_quant_i8_range_ldc(
    const void* c_i32, const float* x_s, const float* w_s,
    int8_t* out_q, float* out_s, int p0, int cnt, int I, int ldc,
    void* stream, char* err, int errlen);

// Fused Qwen4 GDN decode: conv1d+silu + L2 norm + beta/g + delta + sigmoid RMSNorm -> f16!
// Eliminates conv_delta_prologue_decode launch (30 launches/tok) and keeps q/k/v in shared mem.
int coffin_conv_delta_rms_gated_sig_f16_decode(
    const void* conv_w, const void* qkv, const void* b, const void* a,
    const void* neg_expA, const void* dt_bias,
    const void* conv_state_in, void* conv_state_out,
    void* rec_state, const void* norm_w, const void* z,
    void* out_f16, float qscale, int rep, int nv, int dk, int dv,
    int kdim, float eps, void* stream, char* err, int errlen);

int coffin_conv_delta_rms_gated_sig_bf16_decode(
    const void* conv_w, const void* qkv, const void* b, const void* a,
    const void* neg_expA, const void* dt_bias,
    const void* conv_state_in, void* conv_state_out,
    void* rec_state, const void* norm_w, const void* z,
    void* out_bf16, float qscale, int rep, int nv, int dk, int dv,
    int kdim, float eps, void* stream, char* err, int errlen);

int coffin_dequant_w4g128_batch_to_f16(const void* w4_base, const void* gs_base,
                                       const int32_t* exp_ids, int B,
                                       void* out_f16, int rows, int K,
                                       void* stream, char* err, int errlen);

// MoE W4G128 routed experts -- PREFILL (M>1, GPU-only counting sort + grouped W4 GEMM)
int coffin_moe_build_groups(const void* sel_i32, const void* wgt_f32,
                            const void* x_f16, const void* x_f32,
                            void* counts_i32, void* offsets_i32, void* cursor_i32,
                            void* pos_of_i32, void* x_sorted_f16, void* wgt_sorted_f32,
                            int T, int E, int top_k, int H,
                            void* stream, char* err, int errlen);

int coffin_q4_moe_counts(const void* sel, void* counts, int n, int E,
                         void* stream, char* err, int errlen);
int coffin_q4_moe_gather(const void* sel, const void* x_f16, void* cursor,
                         void* pos, void* sorted, int T, int top_k, int H,
                         void* stream, char* err, int errlen);

// Each small expert tile is (expert index, first sorted row, 1..4 valid rows).
int coffin_q4_moe_small_tiles(const void* w4, const void* gs, const void* x, void* out,
                              const int32_t* tiles, int tile_count, int down, int I, int H,
                              void* stream, char* err, int errlen);

int coffin_moe_w4g128_gu_silu_prefill(const void* gu_w4, const void* gu_gs,
                                      const void* x_sorted_f16, const void* offsets_i32,
                                      void* inter_sorted_f16,
                                      int E, int I, int H,
                                      void* stream, char* err, int errlen);

int coffin_moe_w4g128_down_prefill(const void* dn_w4, const void* dn_gs,
                                   const void* inter_sorted_f16, const void* offsets_i32,
                                   void* out_sorted_f32,
                                   int E, int H, int I,
                                   void* stream, char* err, int errlen);

int coffin_moe_scatter_reduce_f32(const void* out_sorted_f32, const void* pos_of_i32,
                                  const void* wgt_f32, const void* x_f32,
                                  const void* shared_gate_w, const void* shared_out_f32,
                                  void* out_f32, int T, int top_k, int H,
                                  void* stream, char* err, int errlen);

// Fast W4G128 -> FP16 / INT8 per-row dequant for Tensor Core prefill fallback
int coffin_dequant_w4g128_to_f16(const void* w4, const void* gs_f16,
                                 void* out_f16, long long rows, long long K,
                                 void* stream, char* err, int errlen);

int coffin_dequant_w4g128_to_i8_per_row(const void* w4, const void* gs_f16,
                                        void* out_i8, void* out_scale,
                                        long long rows, long long K,
                                        void* stream, char* err, int errlen);

// Generalized GQA-8 decode (for Qwen4 nh=16, nkv=2, hd=256, rep=8)
int coffin_attn_decode_gqa8_split(const void* q, const void* kc, const void* vc,
                                  const void* ks, const void* vs,
                                  const void* slots, void* part_acc, void* part_ml,
                                  int n, int nh, int nkv, int hd, int split,
                                  float scale, void* stream, char* err, int errlen);

int coffin_attn_decode_short_gqa8_f16(const void* q, const void* gate,
                                      const void* kc, const void* vc,
                                      const void* ks, const void* vs,
                                      const void* slots, void* out_f16,
                                      int n, int nh, int nkv, int hd,
                                      float scale, void* stream, char* err, int errlen);

// PLE layer (layer 1): signed-sqrt gate + grouped norm + dilation=3 conv1d+SiLU + residual add
int coffin_ple_gate_conv_add(const void* key_f32, const void* val_f32,
                             const void* norm_key_f32, const void* norm_query_f32,
                             const void* norm_conv_f32, const void* conv_w_f32,
                             const void* conv_state_in, void* conv_state_out,
                             void* gated_tmp, void* gnorm_tmp,
                             void* x_f32, int T, int hc, int H,
                             int conv_kernel, int conv_dilation, float eps,
                             void* stream, char* err, int errlen);

// Convert BF16 tensor [n] to F32 [n] on device
int coffin_bf16_to_f32(const void* in_bf16, void* out_f32, long long n,
                       void* stream, char* err, int errlen);

// Fast half/f32 conversions
int coffin_f16_to_f32(const void* in_f16, void* out_f32, long long n,
                      void* stream, char* err, int errlen);

int coffin_silu_mul_f16_to_bf16(const void* gate_f32, const void* up_f32,
                                void* out_bf16, long long n,
                                void* stream, char* err, int errlen);

int coffin_quant_act_i8_from_f16(const void* x_f16, void* out_q, void* out_s,
                                 int T, int K,
                                 void* stream, char* err, int errlen);

// Multi-GPU TP all-reduce elementwise sum: out[i] = sum_r src_r[i] (n_src in {2, 4}).
int coffin_tp_add_f32(const void* s0, const void* s1, const void* s2, const void* s3,
                      void* out, int n, int n_src,
                      void* stream, char* err, int errlen);

int coffin_tp_f32_to_bf16(const void* in_f32, void* out_bf16, int n,
                          void* stream, char* err, int errlen);

int coffin_tp_add_bf16_to_f32(const void* s0, const void* s1, const void* s2, const void* s3,
                              void* out_f32, int n, int n_src,
                              void* stream, char* err, int errlen);

int coffin_tp_add_bf16_inplace(void* dst_bf16, const void* src_bf16, int n,
                               void* stream, char* err, int errlen);

int coffin_tp_bf16_to_f32(const void* in_bf16, void* out_f32, int n,
                          void* stream, char* err, int errlen);

// MOSS-Image CoreX dense ops + BF16 FlashAttention (moss_ops.cu + fa_bf16.cu)
int coffin_flash_attn_bf16(const void* qp, const void* kp, const void* vp, void* outp,
                           long long B, long long S, long long H,
                           long long qpitch, long long kpitch, long long vpitch,
                           long long opitch, double scale, int causal,
                           void* stream, char* errbuf, int errlen);

int coffin_moss_add_bias(void* out, const void* bias, int cols, long long total, int code, void* stream, char* err, int errlen);
int coffin_moss_res(void* inout, const void* add, const void* gate, int cols, long long total, int code, int grows, void* stream, char* err, int errlen);
int coffin_moss_modulate(const void* in, const void* scale, const void* shift, void* out, int cols, long long total, int code, int srows, void* stream, char* err, int errlen);
int coffin_moss_situ(const void* hid, const void* gate, void* out, long long total, int code, void* stream, char* err, int errlen);
int coffin_moss_silu(const void* in, void* out, long long total, int code, void* stream, char* err, int errlen);
int coffin_moss_sigmoid_mul(const void* x, const void* gate, void* out, long long total, int code, void* stream, char* err, int errlen);
int coffin_moss_cast(const void* src, void* dst, long long total, int in_code, int out_code, void* stream, char* err, int errlen);
int coffin_moss_transpose(const void* in, void* out, int rows, int cols, int code, void* stream, char* err, int errlen);
int coffin_moss_softmax(void* x, int rows, int cols, int code, void* stream, char* err, int errlen);
int coffin_moss_embed(const void* ids, const void* w, void* out, int s, int h, int code, void* stream, char* err, int errlen);
int coffin_moss_conv1d4_silu(const void* x, const void* w, void* out, int s, int C, int code, void* stream, char* err, int errlen);
int coffin_moss_gdn_split(const void* act, const void* b, const void* a, const void* A_log, const void* dt_bias, void* q, void* k, void* v, void* g, void* beta, int s, int nk, int nv, int dk, int dv, int code, void* stream, char* err, int errlen);
int coffin_moss_attn(const void* q, const void* k, const void* v, void* out, int s, int nh, int nkv, int hd, double scale, int causal, int code, void* stream, char* err, int errlen);
int coffin_moss_conv2d(const void* x, const void* w, const void* bias, void* out, int Cin, int Cout, int H, int W, int ks, int pad, int code, void* stream, char* err, int errlen);
int coffin_moss_im2col(const void* x, void* col, int Cin, int H, int W, int row0, int rows, int ks, int pad, void* stream, char* err, int errlen);
int coffin_moss_groupnorm(const void* x, const void* gamma, const void* beta, void* out, int C, int H, int W, int groups, double eps, int silu, int code, void* stream, char* err, int errlen);
int coffin_moss_upsample2x(const void* in, void* out, int C, int H, int W, int code, void* stream, char* err, int errlen);
int coffin_moss_im2col9(const void* x, void* a, int Cin, int H, int W, int off, int rows, int ld, int out_code, void* stream, char* err, int errlen);
int coffin_moss_w9(const void* w, void* w9, int Cin, int Cout, int ld, int out_code, void* stream, char* err, int errlen);
int coffin_moss_blit_cols(const void* src, const void* bias, void* dst, int Cout, int ld, int rows, int off, int HW, int src_code, void* stream, char* err, int errlen);
int coffin_moss_add_bias_ch(void* out, const void* bias, int Cout, int HW, void* stream, char* err, int errlen);
int coffin_moss_groupnorm_fast(const void* x, const void* gamma, const void* beta, void* out, void* stats, int C, int H, int W, int groups, double eps, int silu, void* stream, char* err, int errlen);
int coffin_moss_rms_modulate(const void* x, const void* w, const void* scale, const void* shift, void* out, int rows, int cols, int out_ld, double eps, void* stream, char* err, int errlen);
int coffin_moss_res_rms_modulate(void* x, const void* add, const void* gate, const void* w, const void* scale, const void* shift, void* out, int rows, int cols, int out_ld, double eps, void* stream, char* err, int errlen);
int coffin_moss_qkv_norm_rope(void* qkv, const void* qw, const void* kw, const void* cos_t, const void* sin_t, int rows, int nh, int qkv_ld, double eps, void* stream, char* err, int errlen);
int coffin_moss_situ_fused(const void* ug, void* out, int rows, int ffn, int out_ld, void* stream, char* err, int errlen);
int coffin_moss_cfg_combine(const void* cond, const void* uncond, void* v_out, void* lat_inout, double guidance, double ds, long long total, void* stream, char* err, int errlen);
int coffin_moss_lat_step2(void* lat, const void* v1, const void* v2, double c1, double c2, long long total, void* stream, char* err, int errlen);
int coffin_moss_copy_pad2d(const void* src, void* dst, int rows, int cols, int dst_ld, void* stream, char* err, int errlen);
int coffin_moss_quant_weight_i8_pad(const void* w, void* wq, void* ws, int N, int K, int dst_ld, void* stream, char* err, int errlen);
int coffin_moss_situ_quant_i8(const void* ug, void* out_q, void* out_s, int rows, int ffn, int out_ld, void* stream, char* err, int errlen);
int coffin_moss_i32_res_rms_modulate(void* x, const void* acc, const void* xs, const void* ws, const void* gate, const void* w, const void* scale, const void* shift, void* out, int rows, int cols, int out_ld, double eps, void* stream, char* err, int errlen);
int coffin_moss_i32_res(void* x, const void* acc, const void* xs, const void* ws, const void* gate, int rows, int cols, void* stream, char* err, int errlen);
int coffin_moss_pack_lat(const void* src, void* dst, int ch, int hw, void* stream, char* err, int errlen);
int coffin_moss_unpack_lat(const void* src, void* dst, int ch, int hw, void* stream, char* err, int errlen);
int coffin_moss_denorm_unpatch(const void* z, const void* mean, const void* var, void* out, int C4, int H, int W, int bn_len, void* stream, char* err, int errlen);
int coffin_moss_zero_rows_bf16(void* buf, int row0, int row1, int ld, void* stream, char* err, int errlen);
int coffin_moss_qkv_norm_rope_fast(void* qkv, const void* qw, const void* kw, const void* cos_t, const void* sin_t, int rows, int nh, int qkv_ld, double eps, void* stream, char* err, int errlen);
int coffin_moss_quant_weight_i8_kn(const void* w_nk, void* w_kn, void* ws, int N, int K, void* stream, char* err, int errlen);
int coffin_moss_i32_strided_res_rms_mod(void* x, const void* acc, const void* xs, const void* ws, const void* gate, const void* nw, const void* scale, const void* shift, void* out, int rows, int cols, int acc_ld, int out_ld, double eps, void* stream, char* err, int errlen);
int coffin_moss_rms_norm_bf16(const void* x, const void* w, void* y, int rows, int cols, double eps, void* stream, char* err, int errlen);
int coffin_moss_rms_norm_gated_bf16(const void* x, const void* w, const void* gate, void* y, int rows, int cols, double eps, void* stream, char* err, int errlen);
int coffin_moss_silu_mul_bf16(const void* gate, const void* up, void* out, long long total, void* stream, char* err, int errlen);
int coffin_moss_rope_apply_bf16(const void* q, const void* k, const void* cos_t, const void* sin_t, void* q_out, void* k_out, int rows, int nh, int nkv, int hd, int rot, void* stream, char* err, int errlen);

// Qwen3.5-MoE speculative verify record / rollback & device argmax helpers.
int coffin_delta_seq_record(const void* q, const void* k, const void* v,
                            const void* beta, const void* g, void* st,
                            void* out, void* record, int T, int heads,
                            int dk, int dv, void* stream, char* err, int errlen);
int coffin_conv_ckpt_strided(const void* base_state, const void* qkv,
                             void* ckpt, int C, int T, long long ldx,
                             void* stream, char* err, int errlen);
int coffin_argmax_f32(const void* logits, int N, void* out_idx,
                      void* stream, char* err, int errlen);
int coffin_pack_cat2_f32(const void* a, const void* b, void* out,
                         int rows, int H, void* stream, char* err, int errlen);
int coffin_conv_seq_ckpt(const void* w, const void* x, void* state,
                         void* out, void* ckpt, int C, int T,
                         long long ldx, void* stream, char* err, int errlen);

int coffin_moe_smallm_gu_silu(
    const void* gu_w4, const void* gu_gs, const void* sh_gu_w4, const void* sh_gu_gs,
    const void* x_f16, const void* sel_i32, void* inter_all,
    int T, int top_k, int I, int H, void* stream, char* err, int errlen);
int coffin_moe_smallm_down(
    const void* dn_w4, const void* dn_gs, const void* sh_dn_w4, const void* sh_dn_gs,
    const void* inter_all, const void* sel_i32, const void* wgt_f32,
    const void* x_f32, const void* sh_gate_w, void* out_f32,
    int T, int top_k, int H, int I, void* stream, char* err, int errlen);

int coffin_gemv_w4_mrow(const void* w4, const void* gs, const void* xh,
                        void* y, long long N, long long K, int rows,
                        void* stream, char* err, int errlen);

int coffin_gemm_i8_bf16x_m(const void* wtn, const void* x_bf16, const void* scale,
                            void* y_f32, long long N, long long K, int rows,
                            void* stream, char* err, int errlen);

// Qwen4-Exp vision tower (f32) kernels
int coffin_vision_layernorm_f32(const void* x, const void* w, const void* b, void* y,
                                int rows, int cols, float eps, void* stream, char* err,
                                int errlen);
int coffin_vision_gelu_f32(const void* x, void* y, long long n, int mode, void* stream,
                           char* err, int errlen);
int coffin_vision_qkv_rope_f32(const void* qkv, const void* cos_t, const void* sin_t,
                               void* q_out, void* k_out, void* v_out, int rows, int nh,
                               int hd, float qscale, void* stream, char* err,
                               int errlen);
int coffin_vision_heads_to_tokens_f32(const void* src, void* dst, int N, int nh, int hd,
                                      void* stream, char* err, int errlen);
int coffin_vision_overwrite_embed_f32(void* x, const void* embeds, int local_start,
                                      int count, int embed_row_start, int H, int hc,
                                      void* stream, char* err, int errlen);

#ifdef __cplusplus
}  // extern "C"
#endif

}  // namespace corex
}  // namespace coffin
