// @file tp4_decode_abi.cu
// @brief TP4 解码（B = 1..8）整层/整模型融合驱动的 C ABI 出口，无 torch。
//
// Module: coffin/backends/corex/kernels/abi。由 ``cxrt/tp4_decode.py`` 经 ctypes 装载。
//
// 为什么需要单翻译单元整层/整模型驱动：
//   * 在 BI-V100 TP4 下，逐算子 Python 派发每步约 900 次调用，CPU 派发占 93%，且四卡间
//     Python 抖动把 P2P 归约从 20 us 拉长到 130 us。
//   * 把 LinearAttn、FullAttn、SparseMoE 各自收成「prepare 绑常量指针 + run 单次发射」，
//     并提供 ``coffin_tp4_decode_layers`` 一次 C 调用跑完 40 层，零中间张量分配，
//     所有层共用一块 ~2 MiB 的设备暂存池。
//
// Constraints:
//   * 签名与 ``cxrt/tp4_decode.py`` 的 ``argtypes`` 必须逐字一致。
//   * 仅服务 bf16 激活 + nk int8 权重 + 四卡设备侧 P2P（``rows <= 8``）。

#include "cx_tensor.h"
#include "corex_scalar.h"

#include <cstdint>
#include <cstdlib>
#include <cuda_runtime.h>

namespace {

thread_local cudaStream_t g_tp4_stream = nullptr;
inline cudaStream_t cx_stream() { return g_tp4_stream; }

#include "../gemv_device.inc"

}  // namespace

#include "../attn_device.inc"
#include "../norm_device.inc"
#include "../conv_device.inc"
#include "../delta_prologue_device.inc"
#include "../delta_device.inc"
#include "../attn_slice_device.inc"
#include "../moe_router_device.inc"
#include "../shared_gate_device.inc"
#include "../p2p_combine_device.inc"
#include "../tp4_decode_device.inc"

namespace {

constexpr int kMaxDecodeRows = 8;

struct SharedArena {
    int device = -1;
    size_t bytes = 0;
    uint8_t* ptr = nullptr;
};

uint8_t* ensure_arena(int dev, size_t need) {
    static SharedArena cache{};
    const size_t aligned = (need + 255u) & ~size_t(255u);
    if (cache.ptr != nullptr && cache.device == dev && cache.bytes >= aligned) {
        return cache.ptr;
    }
    if (cache.ptr != nullptr) cudaFree(cache.ptr);
    void* p = nullptr;
    if (cudaMalloc(&p, aligned) != cudaSuccess) {
        cache = SharedArena{};
        return nullptr;
    }
    cache.device = dev;
    cache.bytes = aligned;
    cache.ptr = reinterpret_cast<uint8_t*>(p);
    return cache.ptr;
}

inline size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }
inline size_t align16(size_t n) { return (n + 15u) & ~size_t(15u); }

enum HandleKind {
    kHandleMoe = 1,
    kHandleLin = 2,
    kHandleFull = 3,
};

struct HandleBase {
    int kind;
    int device;
    uint16_t* slots[COFFIN_P2P_WORLD];
    long long* flags[COFFIN_P2P_WORLD];
    long long buf_stride;
    int rank;
    int gemv_unroll;
    int gemv_width;
};

struct MoeHandle : HandleBase {
    const uint16_t* post_ln_w;
    const uint16_t* router_w;
    const int8_t* shared_gu_w;
    const float* shared_gu_s;
    const int8_t* shared_dn_w;
    const float* shared_dn_s;
    const float* shared_gate_w32;
    const int8_t* exp_gu_w;
    const float* exp_gu_s;
    const int8_t* exp_dn_w;
    const float* exp_dn_s;
    int hidden;
    int num_experts;
    int top_k;
    int exp_inter;
    int shared_inter;
    float eps;
    size_t arena_bytes;
};

struct LinHandle : HandleBase {
    const uint16_t* in_ln_w;
    const int8_t* qkvzba_w;
    const float* qkvzba_s;
    const float* conv_w;
    const float* neg_expA;
    const float* dt_bias;
    const uint16_t* norm_w;
    const int8_t* out_proj_w;
    const float* out_proj_s;
    float* conv_state;
    float* state;
    int hidden;
    int num_k;
    int num_v;
    int dk;
    int dv;
    int rep;
    int kdim;
    int vdim;
    int conv_dim;
    int qkvzba_n;
    float qscale;
    float eps;
    size_t arena_bytes;
};

struct FullHandle : HandleBase {
    const uint16_t* in_ln_w;
    const int8_t* qkv_w;
    const float* qkv_s;
    const uint16_t* q_norm_w;
    const uint16_t* k_norm_w;
    const float* cos_tbl;
    const float* sin_tbl;
    const int8_t* o_proj_w;
    const float* o_proj_s;
    int8_t* pool_k;
    int8_t* pool_v;
    float* pool_ks;
    float* pool_vs;
    int64_t* pool_pos2slot;
    float* part_acc;
    float* part_ml;
    int hidden;
    int nh;
    int nkv;
    int hd;
    int rep;
    int rot;
    int qkv_n;
    int layer_idx;
    int max_seq;
    int nslots;
    int head_major;
    int split;
    float scale;
    float eps;
    size_t arena_bytes;
};

void fill_p2p(HandleBase* h, int dev,
              uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3,
              uint64_t f0, uint64_t f1, uint64_t f2, uint64_t f3,
              long long buf_stride, int rank, int gemv_unroll, int gemv_width) {
    h->device = dev;
    h->slots[0] = reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(s0));
    h->slots[1] = reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(s1));
    h->slots[2] = reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(s2));
    h->slots[3] = reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(s3));
    h->flags[0] = reinterpret_cast<long long*>(static_cast<uintptr_t>(f0));
    h->flags[1] = reinterpret_cast<long long*>(static_cast<uintptr_t>(f1));
    h->flags[2] = reinterpret_cast<long long*>(static_cast<uintptr_t>(f2));
    h->flags[3] = reinterpret_cast<long long*>(static_cast<uintptr_t>(f3));
    h->buf_stride = buf_stride;
    h->rank = rank;
    h->gemv_unroll = gemv_unroll > 0 ? gemv_unroll : 4;
    // 0 表示自动：单行用 W=1，多行（M>=2）用 W=2 以将每步激活读摊到两列上。
    h->gemv_width = (gemv_width == 1 || gemv_width == 2) ? gemv_width : 2;
}

// @brief 内部执行一层 MoE（供单层与整模型循环共用，免重复查 arena/校验）。
void run_moe_impl(const MoeHandle* m, uint8_t* base, void* x_res, const void* h_in,
                  void* out, int rows, long long round, cudaStream_t s) {
    const int H = m->hidden;
    const int E = m->num_experts;
    const int K = m->top_k;
    const int I = m->exp_inter;
    const int SI = m->shared_inter;
    const int slots = rows * K;

    size_t off = 0;
    auto take = [&](size_t bytes) -> uint8_t* {
        uint8_t* p = base + off;
        off += align256(bytes);
        return p;
    };
    uint16_t* normed = reinterpret_cast<uint16_t*>(take((size_t)rows * H * sizeof(uint16_t)));
    int8_t* xq = reinterpret_cast<int8_t*>(take((size_t)rows * H * sizeof(int8_t)));
    float* xs = reinterpret_cast<float*>(take((size_t)rows * sizeof(float)));
    float* sgate = reinterpret_cast<float*>(take((size_t)rows * sizeof(float)));
    uint16_t* rlogits = reinterpret_cast<uint16_t*>(take((size_t)rows * E * sizeof(uint16_t)));
    int64_t* eidx = reinterpret_cast<int64_t*>(take((size_t)slots * sizeof(int64_t)));
    uint16_t* ew = reinterpret_cast<uint16_t*>(take((size_t)slots * sizeof(uint16_t)));
    uint16_t* smid = reinterpret_cast<uint16_t*>(take((size_t)rows * SI * sizeof(uint16_t)));
    uint16_t* egu = reinterpret_cast<uint16_t*>(take((size_t)slots * 2 * I * sizeof(uint16_t)));
    int8_t* inter_q = reinterpret_cast<int8_t*>(take((size_t)slots * I * sizeof(int8_t)));
    float* inter_s = reinterpret_cast<float*>(take((size_t)slots * sizeof(float)));
    uint16_t* local_out = reinterpret_cast<uint16_t*>(take((size_t)rows * H * sizeof(uint16_t)));

    // 1. 残差相加接 post_ln，同时写出 bf16 归一化、int8 量化与共享专家门控标量。
    {
        const int th = i8_fused_threads(rows);
        const size_t smem = (size_t)th * sizeof(float) + (size_t)H * sizeof(uint16_t);
        coffin_tp4::tp4_add_rms_norm_bf16_i8_sgate_kernel<<<rows, th, smem, s>>>(
            reinterpret_cast<const uint16_t*>(h_in), reinterpret_cast<uint16_t*>(x_res),
            m->post_ln_w, m->shared_gate_w32, normed, xq, xs, sgate, H, m->eps);
    }

    // 2. 路由 GEMV 接融合 softmax / top-k / 归一化。
    launch_nk_dense_rows<uint16_t>(m->router_w, normed, rlogits, E, H, rows, 128);
    {
        const dim3 rblock(ROUTER_LANES * ROUTER_GROUPS);
        const dim3 rgrid((unsigned)((rows + ROUTER_GROUPS - 1) / ROUTER_GROUPS));
        if (E <= 16 * ROUTER_LANES) {
            moe_router_t<16, uint16_t><<<rgrid, rblock, 0, s>>>(rlogits, eidx, ew, rows, E, K, 1);
        } else {
            moe_router_t<32, uint16_t><<<rgrid, rblock, 0, s>>>(rlogits, eidx, ew, rows, E, K, 1);
        }
    }

    // 3. 融合共享专家 gate_up + silu_mul -> smid（B=1 用 64 线程拉满 64 块）
    {
        const int sth = rows == 1 ? 64 : 128;
        const int sw = sth >> 5;
        const dim3 sg((unsigned)((SI + sw - 1) / sw), (unsigned)rows);
        coffin_tp4::tp4_shared_gu_silu_kernel<<<sg, sth, 0, s>>>(
            m->shared_gu_w, normed, m->shared_gu_s, smid, SI, H);
    }

    // 4. 路由专家 gate_up + silu_mul_quant（统一高并发每半 warp 1 列核，保证逐位一致与满 SM 占用）
    {
        const dim3 gu_grid((unsigned)((2 * I + 7) / 8), (unsigned)slots);
        coffin_tp4::tp4_moe_gate_up_direct_kernel<<<gu_grid, 256, (size_t)H, s>>>(
            xq, xs, eidx, m->exp_gu_w, m->exp_gu_s, egu, H, 2 * I, K);
        silu_mul_quant_kernel<uint16_t><<<slots, 256, 0, s>>>(
            egu, egu + I, egu + I, inter_q, inter_s, I, 2 * I, 2 * I, 2 * I);
    }

    // 5. 三合一融合：路由专家 down + 共享专家 down/门控缩放 + 局部相加 -> local_out
    {
        const dim3 dn_grid((unsigned)((H + 15) / 16), (unsigned)rows);
        const size_t dn_smem = align16((size_t)K * (size_t)I) + (size_t)SI * sizeof(uint16_t);
        coffin_tp4::tp4_moe_down_shared_merge_kernel<<<dn_grid, 128, dn_smem, s>>>(
            inter_q, inter_s, eidx, ew, m->exp_dn_w, m->exp_dn_s,
            smid, sgate, m->shared_dn_w, m->shared_dn_s, local_out, I, SI, H, K);
    }

    // 6. P2P all-reduce：local_out 跨四卡求和写入 out
    coffin_p2p::launch_combine_bf16(
        local_out, nullptr, reinterpret_cast<uint16_t*>(out),
        m->slots, m->flags, m->buf_stride, (long long)rows * H, m->rank, round, s);
}

// @brief 内部执行一层 LinearAttn（融合 conv1d_silu + prologue）。
void run_lin_impl(const LinHandle* l, uint8_t* base, void* x_res, const void* carry,
                  void* out, int rows, int row_off, long long round, cudaStream_t s) {
    const int H = l->hidden;
    const int nv = l->num_v;
    const int dk = l->dk;
    const int dv = l->dv;
    const int vdim = l->vdim;
    const int cdim = l->conv_dim;
    const int qn = l->qkvzba_n;

    size_t off = 0;
    auto take = [&](size_t bytes) -> uint8_t* {
        uint8_t* p = base + off;
        off += align256(bytes);
        return p;
    };
    uint16_t* normed = reinterpret_cast<uint16_t*>(take((size_t)rows * H * sizeof(uint16_t)));
    uint16_t* proj = reinterpret_cast<uint16_t*>(take((size_t)rows * qn * sizeof(uint16_t)));
    float* q_pro = reinterpret_cast<float*>(take((size_t)rows * nv * dk * sizeof(float)));
    float* k_pro = reinterpret_cast<float*>(take((size_t)rows * nv * dk * sizeof(float)));
    float* v_pro = reinterpret_cast<float*>(take((size_t)rows * nv * dv * sizeof(float)));
    float* beta = reinterpret_cast<float*>(take((size_t)rows * nv * sizeof(float)));
    float* g = reinterpret_cast<float*>(take((size_t)rows * nv * sizeof(float)));
    float* dout = reinterpret_cast<float*>(take((size_t)rows * nv * dv * sizeof(float)));
    uint16_t* nout = reinterpret_cast<uint16_t*>(take((size_t)rows * vdim * sizeof(uint16_t)));
    uint16_t* opart = reinterpret_cast<uint16_t*>(take((size_t)rows * H * sizeof(uint16_t)));

    // 1. 输入归一化（含可选的跨层残差相加）。
    {
        const int th = rms_threads(H);
        const size_t smem = (size_t)th * sizeof(float);
        if (carry != nullptr) {
            add_rms_norm_kernel<uint16_t><<<rows, th, smem, s>>>(
                reinterpret_cast<const uint16_t*>(carry), reinterpret_cast<uint16_t*>(x_res),
                l->in_ln_w, normed, H, H, l->eps);
        } else {
            rms_norm_kernel<uint16_t><<<rows, th, smem, s>>>(
                reinterpret_cast<const uint16_t*>(x_res), l->in_ln_w, normed, H, H, l->eps);
        }
    }

    // 2. qkvzb_a 投影。
    const int gw = rows > 1 ? l->gemv_width : 1;
    launch_nk_i8_rows<uint16_t>(l->qkvzba_w, normed, proj, l->qkvzba_s, qn, H, rows,
                                128, l->gemv_unroll, gw);

    // 3. 融合 conv1d_silu 与 delta_prologue（q/k 块与 v 块并发，B=1 即 12 块，零 conv_out 读写）。
    float* cstate = l->conv_state + (size_t)row_off * cdim * CONV_STATE;
    {
        const int th = head_threads(dk);
        const size_t smem = (size_t)2 * th * sizeof(float);
        coffin_tp4::tp4_lin_conv_prologue_kernel<<<dim3((unsigned)(l->num_k + nv), (unsigned)rows),
                                                   th, smem, s>>>(
            l->conv_w, proj, cstate, l->neg_expA, l->dt_bias,
            q_pro, k_pro, v_pro, beta, g,
            l->qscale, l->num_k, nv, dk, dv, l->rep, qn);
    }

    // 4. delta 递推步。
    float* st = l->state + (size_t)row_off * nv * dk * dv;
    launch_rows(q_pro, k_pro, v_pro, beta, g, st, dout, nullptr, 0, 0, rows, nv, dk, dv, s);

    // 5. 门控 RMSNorm。
    {
        const int th = rms_threads(dv);
        const size_t smem = (size_t)th * sizeof(float);
        coffin_tp4::tp4_rms_norm_gated_f32_bf16_kernel<<<rows * nv, th, smem, s>>>(
            dout, l->norm_w, proj + cdim, nout, nv, dv, qn, l->eps);
    }

    // 6. out_proj 投影与四卡 P2P 归约。
    launch_nk_i8_rows<uint16_t>(l->out_proj_w, nout, opart, l->out_proj_s, H, vdim, rows,
                                128, l->gemv_unroll, gw);
    coffin_p2p::launch_combine_bf16(
        opart, nullptr, reinterpret_cast<uint16_t*>(out),
        l->slots, l->flags, l->buf_stride, (long long)rows * H, l->rank, round, s);
}

// @brief 内部执行一层 FullAttn（三合一融合 Q/K Norm + RoPE + KV 量化写池）。
void run_full_impl(const FullHandle* f, uint8_t* base, void* x_res, const void* carry,
                   void* out, const void* pos, const void* ctx_lens, const void* rope_delta,
                   int rows, int row_off, int map_rows, long long round, cudaStream_t s) {
    const int H = f->hidden;
    const int nh = f->nh;
    const int nkv = f->nkv;
    const int hd = f->hd;
    const int qn = f->qkv_n;

    size_t off = 0;
    auto take = [&](size_t bytes) -> uint8_t* {
        uint8_t* p = base + off;
        off += align256(bytes);
        return p;
    };
    uint16_t* normed = reinterpret_cast<uint16_t*>(take((size_t)rows * H * sizeof(uint16_t)));
    uint16_t* qkv = reinterpret_cast<uint16_t*>(take((size_t)rows * qn * sizeof(uint16_t)));
    uint16_t* q_rot = reinterpret_cast<uint16_t*>(take((size_t)rows * nh * hd * sizeof(uint16_t)));
    uint16_t* gate = reinterpret_cast<uint16_t*>(take((size_t)rows * nh * hd * sizeof(uint16_t)));
    uint16_t* aout = reinterpret_cast<uint16_t*>(take((size_t)rows * nh * hd * sizeof(uint16_t)));
    uint16_t* opart = reinterpret_cast<uint16_t*>(take((size_t)rows * H * sizeof(uint16_t)));

    // 1. 输入归一化（含可选的跨层残差相加）。
    {
        const int th = rms_threads(H);
        const size_t smem = (size_t)th * sizeof(float);
        if (carry != nullptr) {
            add_rms_norm_kernel<uint16_t><<<rows, th, smem, s>>>(
                reinterpret_cast<const uint16_t*>(carry), reinterpret_cast<uint16_t*>(x_res),
                f->in_ln_w, normed, H, H, f->eps);
        } else {
            rms_norm_kernel<uint16_t><<<rows, th, smem, s>>>(
                reinterpret_cast<const uint16_t*>(x_res), f->in_ln_w, normed, H, H, f->eps);
        }
    }

    // 2. qkv 投影。
    const int gw = rows > 1 ? f->gemv_width : 1;
    launch_nk_i8_rows<uint16_t>(f->qkv_w, normed, qkv, f->qkv_s, qn, H, rows,
                                128, f->gemv_unroll, gw);

    // 3. 三合一：Q/K RMSNorm + gate 打包 + RoPE + K/V 量化写入分页池。
    const int64_t* pos2slot_row = f->pool_pos2slot + (size_t)row_off * f->max_seq;
    {
        const int th = rms_threads(hd);
        const size_t smem = (size_t)th * sizeof(float) + 2u * (size_t)hd * sizeof(uint16_t);
        coffin_tp4::tp4_full_prep_kv_kernel<<<dim3((unsigned)(nh + nkv), (unsigned)rows),
                                              th, smem, s>>>(
            qkv, f->q_norm_w, f->k_norm_w, f->cos_tbl, f->sin_tbl,
            reinterpret_cast<const int64_t*>(pos),
            reinterpret_cast<const int64_t*>(rope_delta),
            pos2slot_row, q_rot, gate,
            f->pool_k, f->pool_v, f->pool_ks, f->pool_vs,
            f->layer_idx, nh, nkv, hd, f->rot, qn, f->max_seq, f->nslots, f->head_major, f->eps);
    }

    // 4. 分页 split-K 注意力、归并与输出门控。
    const size_t layer_kv_elems = (size_t)f->nslots * nkv * hd;
    const size_t layer_sc_elems = (size_t)f->nslots * nkv;
    const int8_t* kp = f->pool_k + (size_t)f->layer_idx * layer_kv_elems;
    const int8_t* vp = f->pool_v + (size_t)f->layer_idx * layer_kv_elems;
    const float* kps = f->pool_ks + (size_t)f->layer_idx * layer_sc_elems;
    const float* vps = f->pool_vs + (size_t)f->layer_idx * layer_sc_elems;
    const int stride_slot = f->head_major ? 1 : nkv;
    const int stride_head = f->head_major ? f->nslots : 1;
    const AttnLayout layout{
        pos2slot_row,
        reinterpret_cast<const int32_t*>(ctx_lens),
        ctx_lens == nullptr ? reinterpret_cast<const int64_t*>(pos) : nullptr,
        stride_slot,
        f->max_seq,
        false,
        map_rows != 0,
        stride_head,
    };
    float* pa = f->part_acc + (size_t)row_off * nh * f->split * hd;
    float* pm = f->part_ml + (size_t)row_off * nh * f->split * 2;
    launch_attn_slice(q_rot, gate, kp, vp, kps, vps, aout, pa, pm, nullptr, layout,
                      rows, nh, hd, f->rep, f->scale, f->split, 1, 0, s);

    // 5. o_proj 投影与四卡 P2P 归约。
    launch_nk_i8_rows<uint16_t>(f->o_proj_w, aout, opart, f->o_proj_s, H, nh * hd, rows,
                                128, f->gemv_unroll, gw);
    coffin_p2p::launch_combine_bf16(
        opart, nullptr, reinterpret_cast<uint16_t*>(out),
        f->slots, f->flags, f->buf_stride, (long long)rows * H, f->rank, round, s);
}

}  // namespace

extern "C" {

// @brief 准备一层 TP4 MoE 解码句柄。
int coffin_tp4_moe_prepare(const void* post_ln_w, const void* router_w,
                           const void* shared_gu_w, const void* shared_gu_s,
                           const void* shared_dn_w, const void* shared_dn_s,
                           const void* shared_gate_w32,
                           const void* exp_gu_w, const void* exp_gu_s,
                           const void* exp_dn_w, const void* exp_dn_s,
                           uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3,
                           uint64_t f0, uint64_t f1, uint64_t f2, uint64_t f3,
                           long long buf_stride, int rank,
                           int hidden, int num_experts, int top_k,
                           int exp_inter, int shared_inter,
                           double eps, int gemv_unroll, int gemv_width,
                           uint64_t* out_handle, char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (!post_ln_w || !router_w || !shared_gu_w || !shared_gu_s || !shared_dn_w ||
        !shared_dn_s || !shared_gate_w32 || !exp_gu_w || !exp_gu_s || !exp_dn_w ||
        !exp_dn_s || !out_handle) {
        return cx::fail(e, "tp4_moe_prepare: null pointer");
    }
    if (!s0 || !s1 || !s2 || !s3 || !f0 || !f1 || !f2 || !f3) {
        return cx::fail(e, "tp4_moe_prepare: null p2p pointer");
    }
    if (hidden <= 0 || (hidden % 128) != 0 || exp_inter <= 0 || (exp_inter % 128) != 0 ||
        shared_inter <= 0 || (shared_inter % 4) != 0 || top_k <= 0 || top_k > 32 ||
        num_experts <= 0 || num_experts > ROUTER_LANES * ROUTER_ELEMS) {
        return cx::fail(e, "tp4_moe_prepare: unsupported geometry H=%d E=%d K=%d I=%d SI=%d",
                        hidden, num_experts, top_k, exp_inter, shared_inter);
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return cx::fail(e, "cudaGetDevice failed");

    const size_t r = (size_t)kMaxDecodeRows;
    const size_t slots = r * (size_t)top_k;
    size_t need = 0;
    need += align256(r * hidden * sizeof(uint16_t));               // normed_bf16
    need += align256(r * hidden * sizeof(int8_t));                 // xq
    need += align256(r * sizeof(float));                           // xs
    need += align256(r * sizeof(float));                           // sgate
    need += align256(r * num_experts * sizeof(uint16_t));          // router_logits
    need += align256(slots * sizeof(int64_t));                     // expert_idx
    need += align256(slots * sizeof(uint16_t));                    // expert_w
    need += align256(r * shared_inter * sizeof(uint16_t));         // shared_mid
    need += align256(slots * 2 * exp_inter * sizeof(uint16_t));    // exp_gu_out
    need += align256(slots * exp_inter * sizeof(int8_t));          // inter_q
    need += align256(slots * sizeof(float));                       // inter_s
    need += align256(r * hidden * sizeof(uint16_t));               // local_out
    if (ensure_arena(dev, need) == nullptr) {
        return cx::fail(e, "tp4_moe_prepare: arena cudaMalloc(%zu) failed", need);
    }

    auto* h = new MoeHandle();
    h->kind = kHandleMoe;
    fill_p2p(h, dev, s0, s1, s2, s3, f0, f1, f2, f3, buf_stride, rank, gemv_unroll, gemv_width);
    h->post_ln_w = reinterpret_cast<const uint16_t*>(post_ln_w);
    h->router_w = reinterpret_cast<const uint16_t*>(router_w);
    h->shared_gu_w = reinterpret_cast<const int8_t*>(shared_gu_w);
    h->shared_gu_s = reinterpret_cast<const float*>(shared_gu_s);
    h->shared_dn_w = reinterpret_cast<const int8_t*>(shared_dn_w);
    h->shared_dn_s = reinterpret_cast<const float*>(shared_dn_s);
    h->shared_gate_w32 = reinterpret_cast<const float*>(shared_gate_w32);
    h->exp_gu_w = reinterpret_cast<const int8_t*>(exp_gu_w);
    h->exp_gu_s = reinterpret_cast<const float*>(exp_gu_s);
    h->exp_dn_w = reinterpret_cast<const int8_t*>(exp_dn_w);
    h->exp_dn_s = reinterpret_cast<const float*>(exp_dn_s);
    h->hidden = hidden;
    h->num_experts = num_experts;
    h->top_k = top_k;
    h->exp_inter = exp_inter;
    h->shared_inter = shared_inter;
    h->eps = (float)eps;
    h->arena_bytes = need;
    *out_handle = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h));
    return 0;
}

// @brief 执行一层 TP4 MoE 解码步（B = 1..8）。
int coffin_tp4_moe_run(uint64_t handle, void* x_res, const void* h_in, void* out,
                       int rows, long long round, void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    auto* m = reinterpret_cast<MoeHandle*>(static_cast<uintptr_t>(handle));
    if (!m || m->kind != kHandleMoe || !x_res || !h_in || !out) {
        return cx::fail(e, "tp4_moe_run: invalid handle or buffer");
    }
    if (rows <= 0 || rows > kMaxDecodeRows) {
        return cx::fail(e, "tp4_moe_run: rows=%d out of [1, %d]", rows, kMaxDecodeRows);
    }
    uint8_t* base = ensure_arena(m->device, m->arena_bytes);
    if (!base) return cx::fail(e, "tp4_moe_run: arena unavailable");

    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    g_tp4_stream = s;
    run_moe_impl(m, base, x_res, h_in, out, rows, round, s);
    return cx::finish(e);
}

// @brief 准备一层 TP4 LinearAttn 解码句柄。
int coffin_tp4_lin_prepare(const void* in_ln_w,
                           const void* qkvzba_w, const void* qkvzba_s,
                           const void* conv_w, const void* neg_expA, const void* dt_bias,
                           const void* norm_w,
                           const void* out_proj_w, const void* out_proj_s,
                           void* conv_state, void* state,
                           uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3,
                           uint64_t f0, uint64_t f1, uint64_t f2, uint64_t f3,
                           long long buf_stride, int rank,
                           int hidden, int num_k, int num_v, int dk, int dv,
                           double qscale, double eps, int gemv_unroll, int gemv_width,
                           uint64_t* out_handle, char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (!in_ln_w || !qkvzba_w || !qkvzba_s || !conv_w || !neg_expA || !dt_bias ||
        !norm_w || !out_proj_w || !out_proj_s || !conv_state || !state || !out_handle) {
        return cx::fail(e, "tp4_lin_prepare: null pointer");
    }
    if (!s0 || !s1 || !s2 || !s3 || !f0 || !f1 || !f2 || !f3) {
        return cx::fail(e, "tp4_lin_prepare: null p2p pointer");
    }
    if (hidden <= 0 || num_k <= 0 || num_v <= 0 || dk <= 0 || dv <= 0 || (num_v % num_k) != 0) {
        return cx::fail(e, "tp4_lin_prepare: invalid geometry");
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return cx::fail(e, "cudaGetDevice failed");

    const int kdim = num_k * dk;
    const int vdim = num_v * dv;
    const int conv_dim = 2 * kdim + vdim;
    const int qkvzba_n = conv_dim + vdim + 2 * num_v;

    const size_t r = (size_t)kMaxDecodeRows;
    size_t need = 0;
    need += align256(r * hidden * sizeof(uint16_t));           // normed
    need += align256(r * qkvzba_n * sizeof(uint16_t));         // proj_buf
    need += align256(r * num_v * dk * sizeof(float));          // q_pro
    need += align256(r * num_v * dk * sizeof(float));          // k_pro
    need += align256(r * num_v * dv * sizeof(float));          // v_pro
    need += align256(r * num_v * sizeof(float));               // beta
    need += align256(r * num_v * sizeof(float));               // g
    need += align256(r * num_v * dv * sizeof(float));          // delta_out
    need += align256(r * vdim * sizeof(uint16_t));             // norm_out
    need += align256(r * hidden * sizeof(uint16_t));           // out_partial
    if (ensure_arena(dev, need) == nullptr) {
        return cx::fail(e, "tp4_lin_prepare: arena cudaMalloc(%zu) failed", need);
    }

    auto* h = new LinHandle();
    h->kind = kHandleLin;
    fill_p2p(h, dev, s0, s1, s2, s3, f0, f1, f2, f3, buf_stride, rank, gemv_unroll, gemv_width);
    h->in_ln_w = reinterpret_cast<const uint16_t*>(in_ln_w);
    h->qkvzba_w = reinterpret_cast<const int8_t*>(qkvzba_w);
    h->qkvzba_s = reinterpret_cast<const float*>(qkvzba_s);
    h->conv_w = reinterpret_cast<const float*>(conv_w);
    h->neg_expA = reinterpret_cast<const float*>(neg_expA);
    h->dt_bias = reinterpret_cast<const float*>(dt_bias);
    h->norm_w = reinterpret_cast<const uint16_t*>(norm_w);
    h->out_proj_w = reinterpret_cast<const int8_t*>(out_proj_w);
    h->out_proj_s = reinterpret_cast<const float*>(out_proj_s);
    h->conv_state = reinterpret_cast<float*>(conv_state);
    h->state = reinterpret_cast<float*>(state);
    h->hidden = hidden;
    h->num_k = num_k;
    h->num_v = num_v;
    h->dk = dk;
    h->dv = dv;
    h->rep = num_v / num_k;
    h->kdim = kdim;
    h->vdim = vdim;
    h->conv_dim = conv_dim;
    h->qkvzba_n = qkvzba_n;
    h->qscale = (float)qscale;
    h->eps = (float)eps;
    h->arena_bytes = need;
    *out_handle = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h));
    return 0;
}

// @brief 执行一层 TP4 LinearAttn 解码步（B = 1..8）。
int coffin_tp4_lin_run(uint64_t handle, void* x_res, const void* carry, void* out,
                       int rows, int row_off, long long round, void* stream,
                       char* err, int errlen) {
    const cx::Err e{err, errlen};
    auto* l = reinterpret_cast<LinHandle*>(static_cast<uintptr_t>(handle));
    if (!l || l->kind != kHandleLin || !x_res || !out) {
        return cx::fail(e, "tp4_lin_run: invalid handle or buffer");
    }
    if (rows <= 0 || rows > kMaxDecodeRows || row_off < 0) {
        return cx::fail(e, "tp4_lin_run: invalid rows=%d row_off=%d", rows, row_off);
    }
    uint8_t* base = ensure_arena(l->device, l->arena_bytes);
    if (!base) return cx::fail(e, "tp4_lin_run: arena unavailable");

    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    g_tp4_stream = s;
    run_lin_impl(l, base, x_res, carry, out, rows, row_off, round, s);
    return cx::finish(e);
}

// @brief 准备一层 TP4 FullAttn 解码句柄。
int coffin_tp4_full_prepare(const void* in_ln_w,
                            const void* qkv_w, const void* qkv_s,
                            const void* q_norm_w, const void* k_norm_w,
                            const void* cos_tbl, const void* sin_tbl,
                            const void* o_proj_w, const void* o_proj_s,
                            void* pool_k, void* pool_v, void* pool_ks, void* pool_vs,
                            void* pool_pos2slot, void* part_acc, void* part_ml,
                            uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3,
                            uint64_t f0, uint64_t f1, uint64_t f2, uint64_t f3,
                            long long buf_stride, int rank,
                            int hidden, int nh, int nkv, int hd, int rot,
                            int layer_idx, int max_seq, int nslots, int head_major, int split,
                            double scale, double eps, int gemv_unroll, int gemv_width,
                            uint64_t* out_handle, char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (!in_ln_w || !qkv_w || !qkv_s || !q_norm_w || !k_norm_w || !cos_tbl || !sin_tbl ||
        !o_proj_w || !o_proj_s || !pool_k || !pool_v || !pool_ks || !pool_vs ||
        !pool_pos2slot || !part_acc || !part_ml || !out_handle) {
        return cx::fail(e, "tp4_full_prepare: null pointer");
    }
    if (!s0 || !s1 || !s2 || !s3 || !f0 || !f1 || !f2 || !f3) {
        return cx::fail(e, "tp4_full_prepare: null p2p pointer");
    }
    if (hidden <= 0 || nh <= 0 || nkv <= 0 || hd <= 0 || hd > 512 || (nh % nkv) != 0 ||
        rot <= 0 || rot > hd || (rot & 1) != 0 || max_seq <= 0 || nslots <= 0 || split <= 0) {
        return cx::fail(e, "tp4_full_prepare: invalid geometry");
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return cx::fail(e, "cudaGetDevice failed");

    const int qkv_n = nh * 2 * hd + 2 * nkv * hd;
    const size_t r = (size_t)kMaxDecodeRows;
    size_t need = 0;
    need += align256(r * hidden * sizeof(uint16_t));           // normed
    need += align256(r * qkv_n * sizeof(uint16_t));            // qkv_buf
    need += align256(r * nh * hd * sizeof(uint16_t));          // q_rot
    need += align256(r * nh * hd * sizeof(uint16_t));          // gate
    need += align256(r * nh * hd * sizeof(uint16_t));          // attn_out
    need += align256(r * hidden * sizeof(uint16_t));           // o_partial
    if (ensure_arena(dev, need) == nullptr) {
        return cx::fail(e, "tp4_full_prepare: arena cudaMalloc(%zu) failed", need);
    }

    auto* h = new FullHandle();
    h->kind = kHandleFull;
    fill_p2p(h, dev, s0, s1, s2, s3, f0, f1, f2, f3, buf_stride, rank, gemv_unroll, gemv_width);
    h->in_ln_w = reinterpret_cast<const uint16_t*>(in_ln_w);
    h->qkv_w = reinterpret_cast<const int8_t*>(qkv_w);
    h->qkv_s = reinterpret_cast<const float*>(qkv_s);
    h->q_norm_w = reinterpret_cast<const uint16_t*>(q_norm_w);
    h->k_norm_w = reinterpret_cast<const uint16_t*>(k_norm_w);
    h->cos_tbl = reinterpret_cast<const float*>(cos_tbl);
    h->sin_tbl = reinterpret_cast<const float*>(sin_tbl);
    h->o_proj_w = reinterpret_cast<const int8_t*>(o_proj_w);
    h->o_proj_s = reinterpret_cast<const float*>(o_proj_s);
    h->pool_k = reinterpret_cast<int8_t*>(pool_k);
    h->pool_v = reinterpret_cast<int8_t*>(pool_v);
    h->pool_ks = reinterpret_cast<float*>(pool_ks);
    h->pool_vs = reinterpret_cast<float*>(pool_vs);
    h->pool_pos2slot = reinterpret_cast<int64_t*>(pool_pos2slot);
    h->part_acc = reinterpret_cast<float*>(part_acc);
    h->part_ml = reinterpret_cast<float*>(part_ml);
    h->hidden = hidden;
    h->nh = nh;
    h->nkv = nkv;
    h->hd = hd;
    h->rep = nh / nkv;
    h->rot = rot;
    h->qkv_n = qkv_n;
    h->layer_idx = layer_idx;
    h->max_seq = max_seq;
    h->nslots = nslots;
    h->head_major = head_major ? 1 : 0;
    h->split = split;
    h->scale = (float)scale;
    h->eps = (float)eps;
    h->arena_bytes = need;
    *out_handle = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h));
    return 0;
}

// @brief 执行一层 TP4 FullAttn 解码步（B = 1..8）。
int coffin_tp4_full_run(uint64_t handle, void* x_res, const void* carry, void* out,
                        const void* pos, const void* ctx_lens, const void* rope_delta,
                        int rows, int row_off, int map_rows, long long round,
                        void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    auto* f = reinterpret_cast<FullHandle*>(static_cast<uintptr_t>(handle));
    if (!f || f->kind != kHandleFull || !x_res || !out || !pos) {
        return cx::fail(e, "tp4_full_run: invalid handle or buffer");
    }
    if (rows <= 0 || rows > kMaxDecodeRows || row_off < 0) {
        return cx::fail(e, "tp4_full_run: invalid rows=%d row_off=%d", rows, row_off);
    }
    uint8_t* base = ensure_arena(f->device, f->arena_bytes);
    if (!base) return cx::fail(e, "tp4_full_run: arena unavailable");

    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    g_tp4_stream = s;
    run_full_impl(f, base, x_res, carry, out, pos, ctx_lens, rope_delta,
                  rows, row_off, map_rows, round, s);
    return cx::finish(e);
}

// @brief 单次 C 调用连续执行全部 N 层 TP4 解码（零层间 Python 派发与 GIL 抖动）。
//
// 同流串行执行：每层 mixer 写 ``h_buf``，本层 MoE 消费 ``h_buf`` 并写 ``carry_buf``，
// 下一层 mixer 消费 ``carry_buf``（首层 ``carry = nullptr``），返回时 ``carry_buf`` 持有
// 末层 MLP 输出供最终 ``norm.add_residual`` 消费。
int coffin_tp4_decode_layers(int num_layers,
                             const int* mix_kinds,
                             const uint64_t* mix_handles,
                             const uint64_t* moe_handles,
                             void* x_res, void* h_buf, void* carry_buf,
                             const void* pos, const void* ctx_lens, const void* rope_delta,
                             int rows, int row_off, int map_rows, long long start_round,
                             void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (num_layers <= 0 || !mix_kinds || !mix_handles || !moe_handles ||
        !x_res || !h_buf || !carry_buf || !pos) {
        return cx::fail(e, "tp4_decode_layers: invalid arguments");
    }
    if (rows <= 0 || rows > kMaxDecodeRows || row_off < 0) {
        return cx::fail(e, "tp4_decode_layers: invalid rows=%d row_off=%d", rows, row_off);
    }
    auto* first_moe = reinterpret_cast<MoeHandle*>(static_cast<uintptr_t>(moe_handles[0]));
    if (!first_moe || first_moe->kind != kHandleMoe) {
        return cx::fail(e, "tp4_decode_layers: invalid moe handle[0]");
    }
    size_t max_arena = 0;
    for (int i = 0; i < num_layers; ++i) {
        auto* m = reinterpret_cast<MoeHandle*>(static_cast<uintptr_t>(moe_handles[i]));
        if (!m || m->kind != kHandleMoe) {
            return cx::fail(e, "tp4_decode_layers: invalid moe handle[%d]", i);
        }
        if (m->arena_bytes > max_arena) max_arena = m->arena_bytes;
        if (mix_kinds[i] == 0) {
            auto* l = reinterpret_cast<LinHandle*>(static_cast<uintptr_t>(mix_handles[i]));
            if (!l || l->kind != kHandleLin) {
                return cx::fail(e, "tp4_decode_layers: invalid lin handle[%d]", i);
            }
            if (l->arena_bytes > max_arena) max_arena = l->arena_bytes;
        } else {
            auto* f = reinterpret_cast<FullHandle*>(static_cast<uintptr_t>(mix_handles[i]));
            if (!f || f->kind != kHandleFull) {
                return cx::fail(e, "tp4_decode_layers: invalid full handle[%d]", i);
            }
            if (f->arena_bytes > max_arena) max_arena = f->arena_bytes;
        }
    }
    uint8_t* base = ensure_arena(first_moe->device, max_arena);
    if (!base) return cx::fail(e, "tp4_decode_layers: arena unavailable");

    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    g_tp4_stream = s;
    long long r = start_round;
    const void* carry = nullptr;
    for (int i = 0; i < num_layers; ++i) {
        r += 1;
        if (mix_kinds[i] == 0) {
            auto* l = reinterpret_cast<LinHandle*>(static_cast<uintptr_t>(mix_handles[i]));
            run_lin_impl(l, base, x_res, carry, h_buf, rows, row_off, r, s);
        } else {
            auto* f = reinterpret_cast<FullHandle*>(static_cast<uintptr_t>(mix_handles[i]));
            run_full_impl(f, base, x_res, carry, h_buf, pos, ctx_lens, rope_delta,
                          rows, row_off, map_rows, r, s);
        }
        r += 1;
        auto* m = reinterpret_cast<MoeHandle*>(static_cast<uintptr_t>(moe_handles[i]));
        run_moe_impl(m, base, x_res, h_buf, carry_buf, rows, r, s);
        carry = carry_buf;
    }
    return cx::finish(e);
}

// @brief 释放 prepare 创建的句柄。
int coffin_tp4_free(uint64_t handle, char* err, int errlen) {
    (void)err;
    (void)errlen;
    auto* base = reinterpret_cast<HandleBase*>(static_cast<uintptr_t>(handle));
    if (!base) return 0;
    if (base->kind == kHandleMoe) delete static_cast<MoeHandle*>(base);
    else if (base->kind == kHandleLin) delete static_cast<LinHandle*>(base);
    else if (base->kind == kHandleFull) delete static_cast<FullHandle*>(base);
    return 0;
}

}  // extern "C"
