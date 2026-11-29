# C ABI 出口

由 `tools/abi_gen.py --doc` 从 `backends/corex/kernels/*.cu` 生成。参数顺序与 `cxrt/shim.py` 的绑定逐字一致，最后一个参数之后恒为 `char* err, int errlen`（错误缓冲，不列在表里）。


## `attn.cu`

| 出口 | 签名 |
| --- | --- |
| `coffin_kv_quant` | `int coffin_kv_quant(const void* xp, void* out_qp, void* out_sp, long long m, long long n, long long pitch, int code, void* stream, char* errbuf, int errlen)` |
| `coffin_rope_apply` | `int coffin_rope_apply(const void* qp, const void* kp, const void* cosp, const void* sinp, void* q_outp, void* k_outp, long long m, long long nh, long long nkv, long long hd, long long rot, void* stream, char* errbuf, int errlen)` |
| `coffin_silu_mul` | `int coffin_silu_mul(const void* gatep, const void* upp, void* outp, long long rows, long long width, long long g_pitch, long long u_pitch, long long o_pitch, int code, void* stream, char* errbuf, int errlen)` |
| `coffin_silu_mul_quant` | `int coffin_silu_mul_quant(const void* gatep, const void* upp, void* outp, void* out_qp, void* out_sp, long long rows, long long width, long long g_pitch, long long u_pitch, long long o_pitch, int code, void* stream, char* errbuf, int errlen)` |

## `attn_slice.cu`

| 出口 | 签名 |
| --- | --- |
| `coffin_attn_slice` | `int coffin_attn_slice(const void* q, const void* gate, const void* kc, const void* vc, const void* ks, const void* vs, void* out, void* part_acc, void* part_ml, const void* mask, const void* pos2slot, const void* ctx_lens, const void* pos, double scale, int flat, int nh, int hd, int rep, int split, int draft, int mask_block, int stride, int max_seq, int stride_head, int map_rows, int ctx_anchor, void* stream, char* err, int errlen)` |

## `attn_sparse.cu`

| 出口 | 签名 |
| --- | --- |
| `coffin_attn_sparse` | `int coffin_attn_sparse(const void* q, const void* kc, const void* vc, const void* sel_idx, const void* sel_len, const void* ctx, void* out, double scale, int rows, int nh, int nkv, int hd, int max_seq, int max_sel, void* stream, char* err, int errlen)` |

## `conv.cu`

| 出口 | 签名 |
| --- | --- |
| `coffin_conv1d_silu` | `int coffin_conv1d_silu(const void* w, const void* x, void* state, void* out, int C, void* stream, char* err, int errlen)` |
| `coffin_conv1d_silu_batch` | `int coffin_conv1d_silu_batch(const void* w, const void* x, void* state, void* out, int rows, int C, long long ldx, long long lds, long long ldo, void* stream, char* err, int errlen)` |
| `coffin_conv1d_silu_seq` | `int coffin_conv1d_silu_seq(const void* w, const void* x, void* state, void* out, int T, int C, long long ldx, void* stream, char* err, int errlen)` |

## `delta.cu`

| 出口 | 签名 |
| --- | --- |
| `coffin_delta` | `int coffin_delta(const void* q, const void* k, const void* v, const void* beta, const void* g, void* st, void* out, void* record, int record_slot, int record_width, int rows, int heads, int dk, int dv, void* stream, char* err, int errlen)` |
| `coffin_delta_commit` | `int coffin_delta_commit(const void* base, const void* record, void* st, int heads, int dk, int dv, int steps, void* stream, char* err, int errlen)` |

## `delta_prologue.cu`

| 出口 | 签名 |
| --- | --- |
| `coffin_delta_normed` | `int coffin_delta_normed(const void* q, const void* k, const void* v, const void* b, const void* a, const void* neg_expA, const void* dt_bias, const void* z, const void* nw, void* st, void* out, double qscale, int rep, int nv, int dk, int dv, int out_code, int z_code, void* record, int record_slot, int record_width, void* stream, char* err, int errlen)` |
| `coffin_delta_normed_seq` | `int coffin_delta_normed_seq(const void* q, const void* k, const void* v, const void* b, const void* a, const void* neg_expA, const void* dt_bias, const void* z, const void* nw, void* st, void* out, double qscale, int rep, int nv, int dk, int dv, int out_code, int z_code, int steps, long long stride_q, long long stride_k, long long stride_v, long long stride_b, long long stride_z, void* record, int record_slot, int record_width, void* stream, char* err, int errlen)` |
| `coffin_delta_prep_seq` | `int coffin_delta_prep_seq(const void* qkv, const void* b, const void* a, const void* neg_expA, const void* dt_bias, void* q_out, void* k_out, void* v_out, void* beta, void* g, double qscale, int rep, int T, int nv, int dk, int dv, int kdim, int qkv_cols, int b_pitch, int a_pitch, void* stream, char* err, int errlen)` |
| `coffin_delta_prologue` | `int coffin_delta_prologue(const void* q, const void* k, const void* v, const void* b, const void* a, const void* neg_expA, const void* dt_bias, void* q_out, void* k_out, void* v_out, void* beta, void* g, double qscale, int rep, int nv, int dk, int dv, void* stream, char* err, int errlen)` |
| `coffin_delta_prologue_batch` | `int coffin_delta_prologue_batch(const void* q, const void* k, const void* v, const void* b, const void* a, const void* neg_expA, const void* dt_bias, void* q_out, void* k_out, void* v_out, void* beta, void* g, double qscale, int rep, int rows, int nv, int dk, int dv, long long ldq, long long ldk, long long ldv, long long ldb, long long lda, void* stream, char* err, int errlen)` |

## `fa_bf16.cu`

| 出口 | 签名 |
| --- | --- |
| `coffin_flash_attn_bf16` | `int coffin_flash_attn_bf16(const void* qp, const void* kp, const void* vp, void* outp, long long B, long long S, long long H, long long qpitch, long long kpitch, long long vpitch, long long opitch, double scale, int causal, void* stream, char* errbuf, int errlen)` |

## `gemv.cu`

| 出口 | 签名 |
| --- | --- |
| `coffin_gemv_nk_dense` | `int coffin_gemv_nk_dense(const void* wtn, const void* x, int x_code, long long N, long long K, void* y, int threads, void* stream, char* err, int errlen)` |
| `coffin_gemv_nk_dense_m` | `int coffin_gemv_nk_dense_m(const void* wtn, const void* x, int x_code, long long N, long long K, long long M, void* y, int threads, void* stream, char* err, int errlen)` |
| `coffin_gemv_nk_i8` | `int coffin_gemv_nk_i8(const void* wtn, const void* x, int x_code, const void* scale, long long N, long long K, void* y, int threads, int unroll, int width, void* stream, char* err, int errlen)` |
| `coffin_gemv_nk_i8_m` | `int coffin_gemv_nk_i8_m(const void* wtn, const void* x, int x_code, const void* scale, long long N, long long K, long long M, void* y, int threads, int unroll, int width, void* stream, char* err, int errlen)` |

## `hyper_norm.cu`

| 出口 | 签名 |
| --- | --- |
| `coffin_hyper_norm` | `int coffin_hyper_norm(const void* x, const void* w, void* out, int rows, int hidden, int hc, double eps, int code, void* stream, char* err, int errlen)` |

## `kv_store.cu`

| 出口 | 签名 |
| --- | --- |
| `coffin_kv_pool_store` | `int coffin_kv_pool_store(const void* k, const void* v, const void* ks, const void* vs, const void* slot, void* kc, void* vc, void* ksc, void* vsc, int nkv, int hd, int nslots, int layer, int head_major, int slot64, int rows, void* stream, char* err, int errlen)` |
| `coffin_kv_store` | `int coffin_kv_store(const void* k, const void* v, const void* ks, const void* vs, const void* slot, void* kc, void* vc, void* ksc, void* vsc, int nkv, int hd, int max_seq, int slot64, void* stream, char* err, int errlen)` |

## `moe_dispatch.cu`

| 出口 | 签名 |
| --- | --- |
| `coffin_moe_dispatch` | `int coffin_moe_dispatch(const void* expert_idx, const void* local_table, void* out_offsets, void* out_slot_pos, void* out_tokens, void* out_slots, void* scratch, int slots, int local_experts, int num_experts, int top_k, int idx_code, void* stream, char* err, int errlen)` |

## `moe_epilog.cu`

| 出口 | 签名 |
| --- | --- |
| `coffin_moe_gather_sum` | `int coffin_moe_gather_sum(const void* hid, const void* slot_pos, const void* rw, void* out, int out_code, int rw_code, int tokens, int top_k, int hidden, int rows, void* stream, char* err, int errlen)` |
| `coffin_shared_gate_scale` | `int coffin_shared_gate_scale(const void* x, const void* w, const void* src, void* out, int rows, int width, long long x_pitch, long long s_pitch, long long o_pitch, int code, void* stream, char* err, int errlen)` |

## `moe_grouped_i8.cu`

| 出口 | 签名 |
| --- | --- |
| `coffin_moe_grouped_i8` | `int coffin_moe_grouped_i8(const void* a, const void* xs, const void* w, const void* ws, const void* offsets, void* out, void* part, int out_code, int tokens, int k, int n, int experts, int slices, void* stream, char* err, int errlen)` |

## `moe_grouped_i8_expert.cu`

| 出口 | 签名 |
| --- | --- |
| `coffin_moe_grouped_i8_expert` | `int coffin_moe_grouped_i8_expert(const void* a, const void* xs, const void* w, const void* ws, const void* offsets, void* out, int out_code, int tokens, int k, int cols, int experts, void* stream, char* err, int errlen)` |

## `moe_grouped_i8_merge.cu`

| 出口 | 签名 |
| --- | --- |
| `coffin_moe_grouped_i8_merge` | `int coffin_moe_grouped_i8_merge(const void* a, const void* xs, const void* w, const void* ws, const void* offsets, const void* rw, void* out, int out_code, int rows, int k, int n, int experts, int slices, void* stream, char* err, int errlen)` |
| `coffin_moe_grouped_i8_merge_tokens` | `int coffin_moe_grouped_i8_merge_tokens(const void* a, const void* xs, const void* w, const void* ws, const void* offsets, const void* rw, const void* slot_pos, const void* slot_of_pos, void* out, int out_code, int rw_code, int rows, int k, int n, int experts, int tokens, int top_k, int slices, void* stream, char* err, int errlen)` |

## `moe_i8_tcu.cu`

| 出口 | 签名 |
| --- | --- |
| `coffin_moe_grouped_i8_tcu` | `int coffin_moe_grouped_i8_tcu(const void* at, const void* xs, const void* w, const void* ws, const void* offsets, void* out, int out_code, int rows, int k, int n, int experts, void* stream, char* err, int errlen)` |
| `coffin_transpose_i8` | `int coffin_transpose_i8(const void* src, void* dst, int rows, int k, void* stream, char* err, int errlen)` |

## `moe_router.cu`

| 出口 | 签名 |
| --- | --- |
| `coffin_moe_router` | `int coffin_moe_router(const void* logits, void* out_idx, void* out_w, int tokens, int experts, int top_k, int normalize, int code, void* stream, char* err, int errlen)` |
| `coffin_moe_router_dispatch` | `int coffin_moe_router_dispatch(const void* logits, void* out_idx, void* out_w, int* layout, int experts, int top_k, int code, void* stream, char* err, int errlen)` |

## `moss.cu`

| 出口 | 签名 |
| --- | --- |
| `coffin_moss_add_bias` | `int coffin_moss_add_bias(void* out, const void* bias, int cols, long long total, int code, void* stream, char* err, int errlen)` |
| `coffin_moss_attn` | `int coffin_moss_attn(const void* q, const void* k, const void* v, void* out, int s, int nh, int nkv, int hd, double scale, int causal, int code, void* stream, char* err, int errlen)` |
| `coffin_moss_cast` | `int coffin_moss_cast(const void* src, void* dst, long long total, int in_code, int out_code, void* stream, char* err, int errlen)` |
| `coffin_moss_conv1d4_silu` | `int coffin_moss_conv1d4_silu(const void* x, const void* w, void* out, int s, int C, int code, void* stream, char* err, int errlen)` |
| `coffin_moss_conv2d` | `int coffin_moss_conv2d(const void* x, const void* w, const void* bias, void* out, int Cin, int Cout, int H, int W, int ks, int pad, int code, void* stream, char* err, int errlen)` |
| `coffin_moss_embed` | `int coffin_moss_embed(const void* ids, const void* w, void* out, int s, int h, int code, void* stream, char* err, int errlen)` |
| `coffin_moss_gdn_split` | `int coffin_moss_gdn_split(const void* act, const void* b, const void* a, const void* A_log, const void* dt_bias, void* q, void* k, void* v, void* g, void* beta, int s, int nk, int nv, int dk, int dv, int code, void* stream, char* err, int errlen)` |
| `coffin_moss_groupnorm` | `int coffin_moss_groupnorm(const void* x, const void* gamma, const void* beta, void* out, int C, int H, int W, int groups, double eps, int silu, int code, void* stream, char* err, int errlen)` |
| `coffin_moss_modulate` | `int coffin_moss_modulate(const void* in, const void* scale, const void* shift, void* out, int cols, long long total, int code, int srows, void* stream, char* err, int errlen)` |
| `coffin_moss_res` | `int coffin_moss_res(void* inout, const void* add, const void* gate, int cols, long long total, int code, int grows, void* stream, char* err, int errlen)` |
| `coffin_moss_sigmoid_mul` | `int coffin_moss_sigmoid_mul(const void* x, const void* gate, void* out, long long total, int code, void* stream, char* err, int errlen)` |
| `coffin_moss_silu` | `int coffin_moss_silu(const void* in, void* out, long long total, int code, void* stream, char* err, int errlen)` |
| `coffin_moss_situ` | `int coffin_moss_situ(const void* hid, const void* gate, void* out, long long total, int code, void* stream, char* err, int errlen)` |
| `coffin_moss_softmax` | `int coffin_moss_softmax(void* x, int rows, int cols, int code, void* stream, char* err, int errlen)` |
| `coffin_moss_transpose` | `int coffin_moss_transpose(const void* in, void* out, int rows, int cols, int code, void* stream, char* err, int errlen)` |
| `coffin_moss_upsample2x` | `int coffin_moss_upsample2x(const void* in, void* out, int C, int H, int W, int code, void* stream, char* err, int errlen)` |

## `norm.cu`

| 出口 | 签名 |
| --- | --- |
| `coffin_add_rms_norm` | `int coffin_add_rms_norm(const void* addp, void* xp, const void* wp, void* yp, int m, int n, long pitch, float eps, int code, void* stream, char* errbuf, int errlen)` |
| `coffin_add_rms_norm_i8` | `int coffin_add_rms_norm_i8(const void* addp, void* xp, const void* wp, void* qp, void* sp, int m, int n, long pitch, float eps, int threads, int code, void* stream, char* errbuf, int errlen)` |
| `coffin_rms_norm` | `int coffin_rms_norm(const void* xp, const void* wp, void* yp, int m, int n, long pitch, float eps, int code, void* stream, char* errbuf, int errlen)` |
| `coffin_rms_norm_gated` | `int coffin_rms_norm_gated(const void* xp, const void* wp, const void* gatep, void* yp, int m, int n, float eps, int code, void* stream, char* errbuf, int errlen)` |
| `coffin_rms_norm_i8` | `int coffin_rms_norm_i8(const void* xp, const void* wp, void* qp, void* sp, int m, int n, long pitch, float eps, int threads, int code, void* stream, char* errbuf, int errlen)` |

## `p2p_reduce.cu`

| 出口 | 签名 |
| --- | --- |
| `coffin_p2p_allgather_bf16` | `int coffin_p2p_allgather_bf16(const void* x, void* out, uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3, uint64_t f0, uint64_t f1, uint64_t f2, uint64_t f3, long long buf_stride, long long rows, long long local_n, int rank, long long round, int blocks, int threads, void* stream, char* err, int errlen)` |
| `coffin_p2p_alloc` | `int coffin_p2p_alloc(unsigned long long nbytes, uint64_t* out_ptr, char* err, int errlen)` |
| `coffin_p2p_close_handle` | `int coffin_p2p_close_handle(uint64_t peer_ptr, char* err, int errlen)` |
| `coffin_p2p_combine_bf16` | `int coffin_p2p_combine_bf16(const void* x, const void* add, void* out, uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3, uint64_t f0, uint64_t f1, uint64_t f2, uint64_t f3, long long buf_stride, long long total, int rank, long long round, int blocks, int threads, void* stream, char* err, int errlen)` |
| `coffin_p2p_free` | `int coffin_p2p_free(uint64_t ptr, char* err, int errlen)` |
| `coffin_p2p_get_handle` | `int coffin_p2p_get_handle(const void* dev_ptr, void* out_handle64, char* err, int errlen)` |
| `coffin_p2p_open_handle` | `int coffin_p2p_open_handle(const void* handle64, uint64_t* out_ptr, char* err, int errlen)` |
| `coffin_p2p_read_abort` | `int coffin_p2p_read_abort(uint64_t flag_ptr, long long* out_val, char* err, int errlen)` |

## `qsa_block_keys.cu`

| 出口 | 签名 |
| --- | --- |
| `coffin_qsa_block_keys` | `int coffin_qsa_block_keys(const void* flat_keys, const void* table, const void* weight, const void* flat_cos, const void* flat_sin, const void* block_row, const void* block_batch, void* out, int rows, int seq, int tokens, int max_blocks, int ratio, int head_dim, int rotary_dim, double eps, void* stream, char* err, int errlen)` |

## `qwenimg.cu`

| 出口 | 签名 |
| --- | --- |
| `coffin_qi_avgdown` | `int coffin_qi_avgdown(const void* x, void* out, int C, int T, int H, int W, int ft, int fs, int co, int group, int pad_t, int code, void* stream, char* err, int errlen)` |
| `coffin_qi_blit_cols` | `int coffin_qi_blit_cols(const void* src, const void* bias, void* dst, int Cout, int ld, int rows, int off, int HW, int code, void* stream, char* err, int errlen)` |
| `coffin_qi_blk_attn` | `int coffin_qi_blk_attn(const void* q, const void* k, const void* v, const void* bound, const void* qcausal, void* out, int J, int nh, int hd, double scale, int code, void* stream, char* err, int errlen)` |
| `coffin_qi_conv2d_ds` | `int coffin_qi_conv2d_ds(const void* x, const void* w, const void* bias, void* out, int Cin, int Cout, int H, int W, int ks, int stride, int code, void* stream, char* err, int errlen)` |
| `coffin_qi_conv3x3_tiled` | `int coffin_qi_conv3x3_tiled(const void* x, const void* w, const void* bias, void* out, int Cin, int Cout, int H, int W, int code, void* stream, char* err, int errlen)` |
| `coffin_qi_dupup` | `int coffin_qi_dupup(void* out, const void* x, int ci, int T, int H, int W, int ft, int fs, int co, int repeats, int skip, int code, void* stream, char* err, int errlen)` |
| `coffin_qi_gelu` | `int coffin_qi_gelu(const void* x, void* out, long long total, int code, void* stream, char* err, int errlen)` |
| `coffin_qi_gelu_erf` | `int coffin_qi_gelu_erf(const void* x, void* out, long long total, int code, void* stream, char* err, int errlen)` |
| `coffin_qi_im2col9` | `int coffin_qi_im2col9(const void* x, void* a, int Cin, int H, int W, int off, int rows, int code, void* stream, char* err, int errlen)` |
| `coffin_qi_l2norm` | `int coffin_qi_l2norm(const void* x, const void* gamma, void* out, int C, long long hw, double scale, double eps, int code, void* stream, char* err, int errlen)` |
| `coffin_qi_ln` | `int coffin_qi_ln(const void* x, const void* gamma, const void* beta, void* out, int rows, int cols, double eps, int code, void* stream, char* err, int errlen)` |
| `coffin_qi_mask_blk` | `int coffin_qi_mask_blk(void* sc, const void* bound, const void* qcausal, int r0, int n, int J, double scale, int code, void* stream, char* err, int errlen)` |
| `coffin_qi_merge_heads` | `int coffin_qi_merge_heads(const void* x, void* out, int J, int nh, int hd, int code, void* stream, char* err, int errlen)` |
| `coffin_qi_rope_int` | `int coffin_qi_rope_int(const void* q, const void* k, const void* cos, const void* sin, void* qo, void* ko, int nh, int nkv, int hd, int rot, int m, int code, void* stream, char* err, int errlen)` |
| `coffin_qi_scale` | `int coffin_qi_scale(const void* x, void* out, long long total, double s, int code, void* stream, char* err, int errlen)` |
| `coffin_qi_split_heads` | `int coffin_qi_split_heads(const void* x, void* out, int J, int nh, int hd, int code, void* stream, char* err, int errlen)` |
| `coffin_qi_sub` | `int coffin_qi_sub(const void* a, const void* b, void* out, long long total, int code, void* stream, char* err, int errlen)` |
| `coffin_qi_tanh` | `int coffin_qi_tanh(const void* x, void* out, long long total, int code, void* stream, char* err, int errlen)` |
| `coffin_qi_w9` | `int coffin_qi_w9(const void* w, void* w9, int Cin, int Cout, int code, void* stream, char* err, int errlen)` |

## `solve.cu`

| 出口 | 签名 |
| --- | --- |
| `coffin_triangular_solve` | `int coffin_triangular_solve(const void* lower, const void* rhs, void* out, int dtype, int bn, int L, int n, long long ldb, long long ldr, void* stream, char* err, int errlen)` |

## `tp4_decode.cu`

| 出口 | 签名 |
| --- | --- |
| `coffin_tp4_decode_layers` | `int coffin_tp4_decode_layers(int num_layers, const int* mix_kinds, const uint64_t* mix_handles, const uint64_t* moe_handles, void* x_res, void* h_buf, void* carry_buf, const void* pos, const void* ctx_lens, const void* rope_delta, int rows, int row_off, int map_rows, long long start_round, void* stream, char* err, int errlen)` |
| `coffin_tp4_free` | `int coffin_tp4_free(uint64_t handle, char* err, int errlen)` |
| `coffin_tp4_full_prepare` | `int coffin_tp4_full_prepare(const void* in_ln_w, const void* qkv_w, const void* qkv_s, const void* q_norm_w, const void* k_norm_w, const void* cos_tbl, const void* sin_tbl, const void* o_proj_w, const void* o_proj_s, void* pool_k, void* pool_v, void* pool_ks, void* pool_vs, void* pool_pos2slot, void* part_acc, void* part_ml, uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3, uint64_t f0, uint64_t f1, uint64_t f2, uint64_t f3, long long buf_stride, int rank, int hidden, int nh, int nkv, int hd, int rot, int layer_idx, int max_seq, int nslots, int head_major, int split, double scale, double eps, int gemv_unroll, int gemv_width, uint64_t* out_handle, char* err, int errlen)` |
| `coffin_tp4_full_run` | `int coffin_tp4_full_run(uint64_t handle, void* x_res, const void* carry, void* out, const void* pos, const void* ctx_lens, const void* rope_delta, int rows, int row_off, int map_rows, long long round, void* stream, char* err, int errlen)` |
| `coffin_tp4_lin_prepare` | `int coffin_tp4_lin_prepare(const void* in_ln_w, const void* qkvzba_w, const void* qkvzba_s, const void* conv_w, const void* neg_expA, const void* dt_bias, const void* norm_w, const void* out_proj_w, const void* out_proj_s, void* conv_state, void* state, uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3, uint64_t f0, uint64_t f1, uint64_t f2, uint64_t f3, long long buf_stride, int rank, int hidden, int num_k, int num_v, int dk, int dv, double qscale, double eps, int gemv_unroll, int gemv_width, uint64_t* out_handle, char* err, int errlen)` |
| `coffin_tp4_lin_run` | `int coffin_tp4_lin_run(uint64_t handle, void* x_res, const void* carry, void* out, int rows, int row_off, long long round, void* stream, char* err, int errlen)` |
| `coffin_tp4_moe_prepare` | `int coffin_tp4_moe_prepare(const void* post_ln_w, const void* router_w, const void* shared_gu_w, const void* shared_gu_s, const void* shared_dn_w, const void* shared_dn_s, const void* shared_gate_w32, const void* exp_gu_w, const void* exp_gu_s, const void* exp_dn_w, const void* exp_dn_s, uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3, uint64_t f0, uint64_t f1, uint64_t f2, uint64_t f3, long long buf_stride, int rank, int hidden, int num_experts, int top_k, int exp_inter, int shared_inter, double eps, int gemv_unroll, int gemv_width, uint64_t* out_handle, char* err, int errlen)` |
| `coffin_tp4_moe_run` | `int coffin_tp4_moe_run(uint64_t handle, void* x_res, const void* h_in, void* out, int rows, long long round, void* stream, char* err, int errlen)` |

## `w8a8.cu`

| 出口 | 签名 |
| --- | --- |
| `coffin_gather_quant_i8` | `int coffin_gather_quant_i8(const void* xp, const void* indexp, void* out_qp, void* out_sp, long long m, long long rows, long long k, int code, void* stream, char* errbuf, int errlen)` |
| `coffin_quant_act_i8` | `int coffin_quant_act_i8(const void* xp, void* out_qp, void* out_sp, long long m, long long k, int code, void* stream, char* errbuf, int errlen)` |

## `w8a8_dp4a.cu`

| 出口 | 签名 |
| --- | --- |
| `coffin_w8a8_dp4a_nk` | `int coffin_w8a8_dp4a_nk(const void* a, const void* wt, void* c, void* out, const void* xs, const void* ws, int mode, int ld_out, int rows, int k, int cols, void* stream, char* err, int errlen)` |

## `w8a8_epilog.cu`

| 出口 | 签名 |
| --- | --- |
| `coffin_w8a8_epilogue` | `int coffin_w8a8_epilogue(const void* cp, const void* xsp, const void* wsp, void* outp, long long rows, long long cols, long long stride, int code, void* stream, char* errbuf, int errlen)` |
