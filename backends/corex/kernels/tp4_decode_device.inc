// @file tp4_decode_device.inc
// @brief TP4 解码（B = 1..8）融合层驱动专用的非模板 bf16 设备内核。
//
// Module: coffin/backends/corex/kernels。由 ``abi/tp4_decode_abi.cu`` 包含：
//   1. ``tp4_add_rms_norm_bf16_i8_sgate_kernel``：一次发射完成残差相加、RMSNorm（写 bf16）、
//      对称 int8 量化（写 int8 + scale）与共享专家门控标量 ``sigmoid(dot(normed, gate_w))``。
//   2. ``tp4_shared_gu_silu_kernel``：融合共享专家 ``gate_up`` 与 ``silu_mul``，每半 warp
//      同读一次激活算一对 ``(gate, up)``，直接写出 ``smid``。
//   3. ``tp4_moe_gate_up_direct_kernel``（B = 1）与 ``tp4_moe_gate_up_silu_quant_direct_kernel``
//      （B = 2..8）：直接按 ``expert_idx`` 读未复制的 ``xq[tok]``；B >= 2 时单块包办整个
//      ``(tok, slot)`` 的 gate_up + silu_mul + int8 量化，消除 32x 激活重读与中间缓冲。
//   4. ``tp4_moe_down_shared_merge_kernel``：单核融合路由专家 ``down`` 定序归并、共享专家
//      ``down``、门控缩放与局部求和，省去 3 次独立核发射与中间张量读写。
//   5. ``tp4_lin_conv_prologue_kernel``：融合线性注意力 ``conv1d_silu`` 与 ``delta_prologue``，
//      每块按 key 头与所属 ``rep`` 个 value 头无冲突更新状态并写出 ``q/k/v/beta/g``。
//   6. ``tp4_rms_norm_gated_f32_bf16_kernel``：fp32 ``delta_out`` 按 bf16 窄化后与带行距
//      ``z`` 视图直接做门控 RMSNorm。
//   7. ``tp4_full_prep_kv_kernel``：三合一融合全注意力 Q/K RMSNorm、gate 打包、设备侧
//      RoPE 与 K/V int8 量化写入分页池。
//
// Constraints:
//   * 全部是非模板内核，避开 clang-16/ivcore10 上「模板核 + extern __shared__」的
//     ``invalid device function`` 缺陷。
//   * 所有舍入次序与原有独立内核严格一致。

#ifndef COFFIN_TP4_DECODE_DEVICE_INC
#define COFFIN_TP4_DECODE_DEVICE_INC

#include "corex_scalar.h"
#include "norm_device.inc"
#include "attn_reduce_device.inc"
#include "delta_prologue_device.inc"

#include <cstdint>
#include <cuda_runtime.h>

namespace coffin_tp4 {

// @brief ``x += add`` 后写出 bf16 归一化、int8 量化与共享专家门控标量。
__global__ void tp4_add_rms_norm_bf16_i8_sgate_kernel(const uint16_t* __restrict__ add,
                                                      uint16_t* __restrict__ x,
                                                      const uint16_t* __restrict__ w,
                                                      const float* __restrict__ shared_gate_w32,
                                                      uint16_t* __restrict__ out_bf16,
                                                      int8_t* __restrict__ out_q,
                                                      float* __restrict__ out_s,
                                                      float* __restrict__ out_sgate,
                                                      int N, float eps) {
    extern __shared__ float red[];
    uint16_t* srow = reinterpret_cast<uint16_t*>(red + blockDim.x);
    const int row = (int)blockIdx.x;
    const int t = (int)threadIdx.x;
    const uint16_t* ar = add + (size_t)row * N;
    uint16_t* xr = x + (size_t)row * N;

    float ss = 0.f;
    for (int i = t; i < N; i += (int)blockDim.x) {
        const float s = CxScalar<uint16_t>::to_float(xr[i]) + CxScalar<uint16_t>::to_float(ar[i]);
        const uint16_t sum = CxScalar<uint16_t>::from_float(s);
        xr[i] = sum;
        srow[i] = sum;
        const float v = CxScalar<uint16_t>::to_float(sum);
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float)N + eps);

    uint16_t* yr = out_bf16 + (size_t)row * N;
    float amax = 0.f;
    float gdot = 0.f;
    for (int i = t; i < N; i += (int)blockDim.x) {
        const uint16_t y = CxScalar<uint16_t>::from_float(
            CxScalar<uint16_t>::to_float(srow[i]) * inv * CxScalar<uint16_t>::to_float(w[i]));
        yr[i] = y;
        srow[i] = y;
        const float yf = CxScalar<uint16_t>::to_float(y);
        amax = fmaxf(amax, fabsf(yf));
        gdot = fmaf(yf, shared_gate_w32[i], gdot);
    }
    const float sc = fmaxf(block_max(amax, red), 1e-5f) / 127.0f;
    const float rsc = 1.0f / sc;
    const float gsum = block_sum(gdot, red);
    if (t == 0) {
        out_s[row] = sc;
        out_sgate[row] = 1.0f / (1.0f + __expf(-gsum));
    }

    int8_t* qr = out_q + (size_t)row * N;
    for (int i = t; i < N; i += (int)blockDim.x) {
        int q = __float2int_rn(CxScalar<uint16_t>::to_float(srow[i]) * rsc);
        q = max(-127, min(127, q));
        qr[i] = (int8_t)q;
    }
}

// @brief 融合共享专家 ``gate_up`` + ``silu_mul``：每 32-lane 半 warp 算一对 ``(gate[c], up[c])``。
//
// 网格 ``dim3((SI + nwarps - 1) / nwarps, rows)``，支持 64/128 线程以在 B=1 填满 16 SM。
__global__ void tp4_shared_gu_silu_kernel(const int8_t* __restrict__ wtn,
                                          const uint16_t* __restrict__ x,
                                          const float* __restrict__ scale,
                                          uint16_t* __restrict__ out,
                                          int SI, int K) {
    const int lane = (int)threadIdx.x & 31;
    const int grp = (int)threadIdx.x >> 5;
    const int warps = (int)blockDim.x >> 5;
    const int c = (int)blockIdx.x * warps + grp;
    if (c >= SI) return;
    const int row = (int)blockIdx.y;

    const int8_t* wg = wtn + (size_t)c * (size_t)K;
    const int8_t* wu = wtn + (size_t)(c + SI) * (size_t)K;
    const uint16_t* xr = x + (size_t)row * (size_t)K;

    float ag = 0.f;
    float au = 0.f;
    const int step = 128;
    const int steps = K / step;
    int s = 0;
    for (; s + 4 <= steps; s += 4) {
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int off = (s + u) * step + lane * 4;
            alignas(4) int8_t g4[4];
            alignas(4) int8_t u4[4];
            *reinterpret_cast<int*>(g4) = *reinterpret_cast<const int*>(wg + off);
            *reinterpret_cast<int*>(u4) = *reinterpret_cast<const int*>(wu + off);
            alignas(8) uint16_t x4[4];
            *reinterpret_cast<unsigned long long*>(x4) =
                *reinterpret_cast<const unsigned long long*>(xr + off);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float xv = CxScalar<uint16_t>::to_float(x4[i]);
                ag = fmaf((float)g4[i], xv, ag);
                au = fmaf((float)u4[i], xv, au);
            }
        }
    }
    for (; s < steps; ++s) {
        const int off = s * step + lane * 4;
        alignas(4) int8_t g4[4];
        alignas(4) int8_t u4[4];
        *reinterpret_cast<int*>(g4) = *reinterpret_cast<const int*>(wg + off);
        *reinterpret_cast<int*>(u4) = *reinterpret_cast<const int*>(wu + off);
        alignas(8) uint16_t x4[4];
        *reinterpret_cast<unsigned long long*>(x4) =
            *reinterpret_cast<const unsigned long long*>(xr + off);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float xv = CxScalar<uint16_t>::to_float(x4[i]);
            ag = fmaf((float)g4[i], xv, ag);
            au = fmaf((float)u4[i], xv, au);
        }
    }
    for (int o = 16; o > 0; o >>= 1) {
        ag += __shfl_down_sync(0xffffffffu, ag, o);
        au += __shfl_down_sync(0xffffffffu, au, o);
    }
    if (lane == 0) {
        const uint16_t gb = CxScalar<uint16_t>::from_float(scale[c] * ag);
        const uint16_t ub = CxScalar<uint16_t>::from_float(scale[c + SI] * au);
        const float gf = CxScalar<uint16_t>::to_float(gb);
        const float uf = CxScalar<uint16_t>::to_float(ub);
        out[(size_t)row * (size_t)SI + c] =
            CxScalar<uint16_t>::from_float((gf / (1.f + __expf(-gf))) * uf);
    }
}

// @brief 直接索引 MoE gate_up 核：按 ``expert_idx[tok * top_k + s]`` 读 ``xq[tok]``。
//
// 网格 ``dim3((N + 7) / 8, rows * top_k)``，256 线程（8 个 32-lane 半 warp，每组 1 列）。
// 保持每半 warp 1 列 + 4 路展开以最大化 16 SM 占用率与随机专家权重延迟隐藏。
__global__ void tp4_moe_gate_up_direct_kernel(const int8_t* __restrict__ xq,
                                              const float* __restrict__ xs,
                                              const int64_t* __restrict__ expert_idx,
                                              const int8_t* __restrict__ wn,
                                              const float* __restrict__ ws,
                                              uint16_t* __restrict__ out,
                                              int K, int N, int top_k) {
    const int slot_row = (int)blockIdx.y;
    const int tok = slot_row / top_k;
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const int col = (int)blockIdx.x * 8 + warp;

    __shared__ int s_expert;
    extern __shared__ __align__(16) unsigned char s_raw[];
    int8_t* s_x = reinterpret_cast<int8_t*>(s_raw);
    if (threadIdx.x == 0) s_expert = (int)expert_idx[slot_row];
    const uint32_t* xq4 = reinterpret_cast<const uint32_t*>(xq + (size_t)tok * K);
    uint32_t* sx4 = reinterpret_cast<uint32_t*>(s_x);
    const int k4 = K >> 2;
    for (int i = (int)threadIdx.x; i < k4; i += (int)blockDim.x) {
        sx4[i] = xq4[i];
    }
    __syncthreads();

    if (col >= N) return;
    const int expert = s_expert;
    const int8_t* wrow = wn + ((size_t)expert * (size_t)N + (size_t)col) * (size_t)K;

    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int k = 0;
    for (; k + 512 <= K; k += 512) {
        const int off0 = k + lane * 4;
        const int off1 = off0 + 128;
        const int off2 = off0 + 256;
        const int off3 = off0 + 384;
        s0 = __dp4a((int)*reinterpret_cast<const unsigned*>(wrow + off0),
                    *reinterpret_cast<const int*>(s_x + off0), s0);
        s1 = __dp4a((int)*reinterpret_cast<const unsigned*>(wrow + off1),
                    *reinterpret_cast<const int*>(s_x + off1), s1);
        s2 = __dp4a((int)*reinterpret_cast<const unsigned*>(wrow + off2),
                    *reinterpret_cast<const int*>(s_x + off2), s2);
        s3 = __dp4a((int)*reinterpret_cast<const unsigned*>(wrow + off3),
                    *reinterpret_cast<const int*>(s_x + off3), s3);
    }
    int total = (s0 + s1) + (s2 + s3);
    for (; k + 128 <= K; k += 128) {
        const int off = k + lane * 4;
        total = __dp4a((int)*reinterpret_cast<const unsigned*>(wrow + off),
                       *reinterpret_cast<const int*>(s_x + off), total);
    }
    for (int o = 16; o > 0; o >>= 1) total += __shfl_down_sync(0xffffffffu, total, o);
    if (lane == 0) {
        out[(size_t)slot_row * (size_t)N + col] = CxScalar<uint16_t>::from_float(
            (float)total * xs[tok] * ws[(size_t)expert * (size_t)N + col]);
    }
}

// @brief 三合一融合 MoE down + 定序归并 + 共享专家 down/门控缩放/局部相加。
//
// 网格 ``dim3((N + 15) / 16, rows)``，128 线程（4 个 32-lane 半 warp，每组 4 列）。
// 路由专家与共享专家分别按原顺序窄化为 bf16 后再相加，与拆分路径逐位一致。
__global__ void tp4_moe_down_shared_merge_kernel(const int8_t* __restrict__ inter_q,
                                                 const float* __restrict__ inter_s,
                                                 const int64_t* __restrict__ expert_idx,
                                                 const uint16_t* __restrict__ expert_w,
                                                 const int8_t* __restrict__ wn,
                                                 const float* __restrict__ ws,
                                                 const uint16_t* __restrict__ smid,
                                                 const float* __restrict__ sgate_val,
                                                 const int8_t* __restrict__ sdn_w,
                                                 const float* __restrict__ sdn_s,
                                                 uint16_t* __restrict__ out,
                                                 int K, int SI, int N, int top_k) {
    const int tok = (int)blockIdx.y;
    const int lane = (int)threadIdx.x & 31;
    const int warp = (int)threadIdx.x >> 5;
    const int colbase = ((int)blockIdx.x * 4 + warp) * 4;

    __shared__ int s_exp[32];
    __shared__ float s_xs[32];
    __shared__ float s_rw[32];
    __shared__ float s_sgate;
    extern __shared__ __align__(16) unsigned char s_raw[];
    int8_t* s_a = reinterpret_cast<int8_t*>(s_raw);
    const size_t sa_bytes = ((size_t)top_k * (size_t)K + 15u) & ~size_t(15u);
    uint16_t* s_smid = reinterpret_cast<uint16_t*>(s_raw + sa_bytes);

    const int base_slot = tok * top_k;
    if ((int)threadIdx.x < top_k) {
        s_exp[threadIdx.x] = (int)expert_idx[base_slot + threadIdx.x];
        s_xs[threadIdx.x] = inter_s[base_slot + threadIdx.x];
        s_rw[threadIdx.x] = CxScalar<uint16_t>::to_float(expert_w[base_slot + threadIdx.x]);
    }
    if (threadIdx.x == 0) s_sgate = sgate_val[tok];

    const int total_u32 = (top_k * K) >> 2;
    const uint32_t* src4 = reinterpret_cast<const uint32_t*>(inter_q + (size_t)base_slot * K);
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(s_a);
    for (int i = (int)threadIdx.x; i < total_u32; i += (int)blockDim.x) {
        dst4[i] = src4[i];
    }
    const uint16_t* sm_src = smid + (size_t)tok * (size_t)SI;
    for (int i = (int)threadIdx.x; i < SI; i += (int)blockDim.x) {
        s_smid[i] = sm_src[i];
    }
    __syncthreads();

    if (colbase >= N) return;
    const int nc = (colbase + 4 <= N) ? 4 : (N - colbase);

    float acc_f[4] = {0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < top_k; ++s) {
        const int e = s_exp[s];
        const int8_t* a_s = s_a + (size_t)s * K;
        const int8_t* ebase = wn + (size_t)e * (size_t)N * (size_t)K;
        const float* wse = ws + (size_t)e * (size_t)N;
        const float xss = s_xs[s];
        const float rws = s_rw[s];

        int acc_i[4] = {0, 0, 0, 0};
        if (K == 128) {
            const int av = *reinterpret_cast<const int*>(a_s + lane * 4);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c >= nc) break;
                const unsigned wv = *reinterpret_cast<const unsigned*>(
                    ebase + (size_t)(colbase + c) * 128 + lane * 4);
                acc_i[c] = __dp4a((int)wv, av, 0);
            }
        } else {
            for (int k = 0; k < K; k += 128) {
                const int av = *reinterpret_cast<const int*>(a_s + k + lane * 4);
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (c >= nc) break;
                    const unsigned wv = *reinterpret_cast<const unsigned*>(
                        ebase + (size_t)(colbase + c) * (size_t)K + k + lane * 4);
                    acc_i[c] = __dp4a((int)wv, av, acc_i[c]);
                }
            }
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c >= nc) break;
            int tot = acc_i[c];
            for (int o = 16; o > 0; o >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, o);
            if (lane == 0) {
                acc_f[c] += (float)tot * xss * wse[colbase + c] * rws;
            }
        }
    }

    // 路由专家结果先窄化暂存至共享内存，再进独立作用域算共享专家 down，缩短活寄存器生命周期。
    __shared__ uint16_t s_eb[16];
    if (lane == 0) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c >= nc) break;
            s_eb[warp * 4 + c] = CxScalar<uint16_t>::from_float(acc_f[c]);
        }
    }

    float sacc[4] = {0.f, 0.f, 0.f, 0.f};
    if (SI == 128) {
        alignas(8) uint16_t x4[4];
        *reinterpret_cast<unsigned long long*>(x4) =
            *reinterpret_cast<const unsigned long long*>(s_smid + lane * 4);
        const float xf0 = CxScalar<uint16_t>::to_float(x4[0]);
        const float xf1 = CxScalar<uint16_t>::to_float(x4[1]);
        const float xf2 = CxScalar<uint16_t>::to_float(x4[2]);
        const float xf3 = CxScalar<uint16_t>::to_float(x4[3]);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c >= nc) break;
            alignas(4) int8_t w4[4];
            *reinterpret_cast<int*>(w4) = *reinterpret_cast<const int*>(
                sdn_w + (size_t)(colbase + c) * 128 + lane * 4);
            float v = fmaf((float)w4[0], xf0, 0.f);
            v = fmaf((float)w4[1], xf1, v);
            v = fmaf((float)w4[2], xf2, v);
            v = fmaf((float)w4[3], xf3, v);
            sacc[c] = v;
        }
    } else {
        for (int k = 0; k + 128 <= SI; k += 128) {
            alignas(8) uint16_t x4[4];
            *reinterpret_cast<unsigned long long*>(x4) =
                *reinterpret_cast<const unsigned long long*>(s_smid + k + lane * 4);
            const float xf0 = CxScalar<uint16_t>::to_float(x4[0]);
            const float xf1 = CxScalar<uint16_t>::to_float(x4[1]);
            const float xf2 = CxScalar<uint16_t>::to_float(x4[2]);
            const float xf3 = CxScalar<uint16_t>::to_float(x4[3]);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c >= nc) break;
                alignas(4) int8_t w4[4];
                *reinterpret_cast<int*>(w4) = *reinterpret_cast<const int*>(
                    sdn_w + (size_t)(colbase + c) * (size_t)SI + k + lane * 4);
                float v = sacc[c];
                v = fmaf((float)w4[0], xf0, v);
                v = fmaf((float)w4[1], xf1, v);
                v = fmaf((float)w4[2], xf2, v);
                v = fmaf((float)w4[3], xf3, v);
                sacc[c] = v;
            }
        }
        for (int k = (SI / 128) * 128 + lane; k < SI; k += 32) {
            const float xf = CxScalar<uint16_t>::to_float(s_smid[k]);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c >= nc) break;
                sacc[c] = fmaf((float)sdn_w[(size_t)(colbase + c) * (size_t)SI + k], xf, sacc[c]);
            }
        }
    }

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c >= nc) break;
        float sv = sacc[c];
        for (int o = 16; o > 0; o >>= 1) sv += __shfl_down_sync(0xffffffffu, sv, o);
        if (lane == 0) {
            const uint16_t eb = s_eb[warp * 4 + c];
            const uint16_t sb0 = CxScalar<uint16_t>::from_float(sdn_s[colbase + c] * sv);
            const uint16_t sb = CxScalar<uint16_t>::from_float(
                CxScalar<uint16_t>::to_float(sb0) * s_sgate);
            out[(size_t)tok * (size_t)N + colbase + c] = CxScalar<uint16_t>::from_float(
                CxScalar<uint16_t>::to_float(eb) + CxScalar<uint16_t>::to_float(sb));
        }
    }
}

// @brief 融合线性注意力 ``conv1d_silu`` 与 ``delta_prologue``（零 ``conv_out`` 中间读写）。
//
// 网格 ``dim3(num_k + num_v, rows)``：前 ``num_k`` 块处理 ``q/k`` 卷积与 L2 归一化，
// 后 ``num_v`` 块并发处理 ``v`` 卷积与 ``beta/g``；通道互不相交，零写冲突且 B=1 即达 12 块。
__global__ void tp4_lin_conv_prologue_kernel(const float* __restrict__ conv_w,
                                             const uint16_t* __restrict__ proj,
                                             float* __restrict__ conv_state,
                                             const float* __restrict__ neg_expA,
                                             const float* __restrict__ dt_bias,
                                             float* __restrict__ q_out,
                                             float* __restrict__ k_out,
                                             float* __restrict__ v_out,
                                             float* __restrict__ beta_out,
                                             float* __restrict__ g_out,
                                             float qscale, int num_k, int num_v,
                                             int dk, int dv, int rep, int qn) {
    extern __shared__ float red[];
    const int blk = (int)blockIdx.x;
    const int b = (int)blockIdx.y;
    const int t = (int)threadIdx.x;

    const int kdim = num_k * dk;
    const int vdim = num_v * dv;
    const int cdim = 2 * kdim + vdim;
    const uint16_t* prow = proj + (size_t)b * (size_t)qn;
    float* cstate_row = conv_state + (size_t)b * (size_t)cdim * CONV_STATE;

    auto conv_ch = [&](int c) -> float {
        float* s = cstate_row + (size_t)c * CONV_STATE;
        const float* wc = conv_w + (size_t)c * CONV_K;
        const float x3 = CxScalar<uint16_t>::to_float(prow[c]);
        const float acc = fmaf(s[0], wc[0],
                               fmaf(s[1], wc[1], fmaf(s[2], wc[2], x3 * wc[3])));
        s[0] = s[1];
        s[1] = s[2];
        s[2] = x3;
        return acc / (1.f + __expf(-acc));
    };

    if (blk < num_k) {
        const int kh = blk;
        float qv = 0.f;
        float kv = 0.f;
        if (t < dk) {
            qv = conv_ch(kh * dk + t);
            kv = conv_ch(kdim + kh * dk + t);
        }
        float ssq = 0.f;
        float ssk = 0.f;
        block_sum2(qv * qv, kv * kv, red, &ssq, &ssk);
        if (t < dk) {
            const float qn_val = qv * (qscale * rsqrtf(ssq + L2_EPS));
            const float kn_val = kv * rsqrtf(ssk + L2_EPS);
            for (int r = 0; r < rep; ++r) {
                const size_t vh_idx = (size_t)b * (size_t)num_v + (size_t)(kh * rep + r);
                q_out[vh_idx * (size_t)dk + t] = qn_val;
                k_out[vh_idx * (size_t)dk + t] = kn_val;
            }
        }
        return;
    }

    const int vh = blk - num_k;
    const size_t vh_idx = (size_t)b * (size_t)num_v + (size_t)vh;
    float* vr = v_out + vh_idx * (size_t)dv;
    const int vbase = 2 * kdim + vh * dv;
    for (int i = t; i < dv; i += (int)blockDim.x) {
        vr[i] = conv_ch(vbase + i);
    }
    if (t == 0) {
        const uint16_t* brow = prow + cdim + vdim;
        const uint16_t* arow = brow + num_v;
        const float bv = CxScalar<uint16_t>::to_float(brow[vh]);
        const float av = CxScalar<uint16_t>::to_float(arow[vh]);
        beta_out[vh_idx] = 1.f / (1.f + __expf(-bv));
        g_out[vh_idx] = neg_expA[vh] * softplus(av + dt_bias[vh]);
    }
}

// @brief 线性注意力门控 RMSNorm：从 fp32 ``delta_out`` 先按 bf16 窄化，再与带行距的 ``z`` 相乘。
__global__ void tp4_rms_norm_gated_f32_bf16_kernel(const float* __restrict__ delta_out,
                                                   const uint16_t* __restrict__ w,
                                                   const uint16_t* __restrict__ z_base,
                                                   uint16_t* __restrict__ out,
                                                   int num_v, int dv, long z_row_stride,
                                                   float eps) {
    extern __shared__ float red[];
    const int head_idx = (int)blockIdx.x;
    const int tok = head_idx / num_v;
    const int vh = head_idx - tok * num_v;
    const int t = (int)threadIdx.x;
    const float* xr = delta_out + (size_t)head_idx * dv;
    const uint16_t* gr = z_base + (size_t)tok * (size_t)z_row_stride + (size_t)vh * dv;
    uint16_t* yr = out + (size_t)head_idx * dv;

    float ss = 0.f;
    for (int i = t; i < dv; i += (int)blockDim.x) {
        const uint16_t xb = CxScalar<uint16_t>::from_float(xr[i]);
        const float v = CxScalar<uint16_t>::to_float(xb);
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float)dv + eps);
    for (int i = t; i < dv; i += (int)blockDim.x) {
        const uint16_t xb = CxScalar<uint16_t>::from_float(xr[i]);
        const float gv = CxScalar<uint16_t>::to_float(gr[i]);
        const float silu = gv / (1.f + __expf(-gv));
        yr[i] = CxScalar<uint16_t>::from_float(
            CxScalar<uint16_t>::to_float(xb) * inv * CxScalar<uint16_t>::to_float(w[i]) * silu);
    }
}

// @brief 全注意力三合一融合前处理：Q/K RMSNorm + gate 打包 + RoPE + K/V 量化写入分页池。
//
// 网格 ``dim3(nh + nkv, rows)``：前 ``nh`` 块做 Q 归一化/RoPE 并搬运 ``gate``；后 ``nkv``
// 块做 K 归一化/RoPE/int8 量化写池，并顺手量化对应 V 头写池。省去 2 次核发射与 3 块中间缓冲。
__global__ void tp4_full_prep_kv_kernel(const uint16_t* __restrict__ qkv_buf,
                                        const uint16_t* __restrict__ q_norm_w,
                                        const uint16_t* __restrict__ k_norm_w,
                                        const float* __restrict__ cos_tbl,
                                        const float* __restrict__ sin_tbl,
                                        const int64_t* __restrict__ pos,
                                        const int64_t* __restrict__ rope_delta,
                                        const int64_t* __restrict__ pos2slot,
                                        uint16_t* __restrict__ q_rot_out,
                                        uint16_t* __restrict__ gate_out,
                                        int8_t* __restrict__ kc,
                                        int8_t* __restrict__ vc,
                                        float* __restrict__ ksc,
                                        float* __restrict__ vsc,
                                        int layer, int nh, int nkv, int hd, int rot,
                                        int qkv_dim, int max_seq, int nslots,
                                        int head_major, float eps) {
    extern __shared__ float red[];
    uint16_t* s_head = reinterpret_cast<uint16_t*>(red + blockDim.x);
    uint16_t* s_krot = s_head + hd;
    const int b = (int)blockIdx.y;
    const int idx = (int)blockIdx.x;
    const int t = (int)threadIdx.x;
    const int rot_half = rot >> 1;
    const uint16_t* row = qkv_buf + (size_t)b * (size_t)qkv_dim;
    const int64_t p = pos[b];
    const int64_t rpos = p + (rope_delta != nullptr ? rope_delta[b] : 0LL);
    const float* cos_r = cos_tbl + (size_t)rpos * (size_t)rot;
    const float* sin_r = sin_tbl + (size_t)rpos * (size_t)rot;

    auto apply_rope = [&](int c) -> uint16_t {
        if (c >= rot) return s_head[c];
        const int pair = c < rot_half ? c + rot_half : c - rot_half;
        const float sign = (pair >= rot_half) ? -1.f : 1.f;
        const uint16_t cv = CxScalar<uint16_t>::from_float(cos_r[c]);
        const uint16_t sv = CxScalar<uint16_t>::from_float(sin_r[c]);
        const float x = CxScalar<uint16_t>::to_float(s_head[c]);
        const float xr = sign * CxScalar<uint16_t>::to_float(s_head[pair]);
        const uint16_t a = CxScalar<uint16_t>::from_float(x * CxScalar<uint16_t>::to_float(cv));
        const uint16_t bb = CxScalar<uint16_t>::from_float(xr * CxScalar<uint16_t>::to_float(sv));
        return CxScalar<uint16_t>::from_float(
            CxScalar<uint16_t>::to_float(a) + CxScalar<uint16_t>::to_float(bb));
    };

    if (idx < nh) {
        const uint16_t* q_src = row + (size_t)idx * (2 * hd);
        const uint16_t* g_src = q_src + hd;
        float ss = 0.f;
        for (int i = t; i < hd; i += (int)blockDim.x) {
            const float v = CxScalar<uint16_t>::to_float(q_src[i]);
            ss += v * v;
        }
        const float inv = rsqrtf(block_sum(ss, red) / (float)hd + eps);
        const size_t dst_off = ((size_t)b * nh + idx) * (size_t)hd;
        uint16_t* gd = gate_out + dst_off;
        for (int i = t; i < hd; i += (int)blockDim.x) {
            s_head[i] = CxScalar<uint16_t>::from_float(
                CxScalar<uint16_t>::to_float(q_src[i]) * inv *
                CxScalar<uint16_t>::to_float(q_norm_w[i]));
            gd[i] = g_src[i];
        }
        __syncthreads();
        uint16_t* qd = q_rot_out + dst_off;
        for (int i = t; i < hd; i += (int)blockDim.x) {
            qd[i] = apply_rope(i);
        }
        return;
    }

    const int kh = idx - nh;
    const uint16_t* k_src = row + (size_t)nh * (2 * hd) + (size_t)kh * hd;
    float ss = 0.f;
    for (int i = t; i < hd; i += (int)blockDim.x) {
        const float v = CxScalar<uint16_t>::to_float(k_src[i]);
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float)hd + eps);
    for (int i = t; i < hd; i += (int)blockDim.x) {
        s_head[i] = CxScalar<uint16_t>::from_float(
            CxScalar<uint16_t>::to_float(k_src[i]) * inv *
            CxScalar<uint16_t>::to_float(k_norm_w[i]));
    }
    __syncthreads();

    // 旋转结果暂存共享内存 ``s_krot``，避免局部数组动态索引在 clang-16/ivcore10 上溢出。
    float amax_k = 0.f;
    for (int i = t; i < hd; i += (int)blockDim.x) {
        const uint16_t kr = apply_rope(i);
        s_krot[i] = kr;
        const float vf = fabsf(CxScalar<uint16_t>::to_float(kr));
        if (vf > amax_k) amax_k = vf;
    }
    __syncthreads();
    amax_k = block_reduce(amax_k, red, true);
    const float sk = fmaxf(amax_k, 1e-5f) / 127.0f;

    const int slot = (int)pos2slot[(size_t)b * (size_t)max_seq + p];
    const long long cell = head_major
        ? (((long long)layer * nkv + kh) * nslots + slot)
        : (((long long)layer * nslots + slot) * nkv + kh);
    const long long dst = cell * hd;
    for (int i = t; i < hd; i += (int)blockDim.x) {
        int q = __float2int_rn(CxScalar<uint16_t>::to_float(s_krot[i]) / sk);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        kc[dst + i] = (int8_t)q;
    }
    if (t == 0) ksc[cell] = sk;

    __syncthreads();
    const uint16_t* vr = row + (size_t)nh * (2 * hd) + (size_t)(nkv + kh) * hd;
    float amax_v = 0.f;
    for (int i = t; i < hd; i += (int)blockDim.x) {
        const float v = fabsf(CxScalar<uint16_t>::to_float(vr[i]));
        if (v > amax_v) amax_v = v;
    }
    amax_v = block_reduce(amax_v, red, true);
    const float sv = fmaxf(amax_v, 1e-5f) / 127.0f;
    for (int i = t; i < hd; i += (int)blockDim.x) {
        int q = __float2int_rn(CxScalar<uint16_t>::to_float(vr[i]) / sv);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        vc[dst + i] = (int8_t)q;
    }
    if (t == 0) vsc[cell] = sv;
}

}  // namespace coffin_tp4

#endif  // COFFIN_TP4_DECODE_DEVICE_INC
