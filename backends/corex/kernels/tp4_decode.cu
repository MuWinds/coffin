// @file tp4_decode_abi.cu
// @brief TP4 解码（B = 1..8）整层/整模型融合驱动的 C ABI 出口，无 torch。
//
// Module: coffin/backends/corex/kernels。由 ``cxrt/tp4_decode.py`` 经 ctypes 装载。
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

#include "gemv.cuh"

}  // namespace

#include "attn.cuh"
#include "norm.cuh"
#include "conv.cuh"
#include "delta.cuh"
#include "delta_prologue.cuh"
#include "attn_slice.cuh"
#include "moe_router.cuh"
#include "p2p_combine.cuh"
// @file tp4_decode.cuh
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
#include "norm.cuh"
#include "attn_reduce.cuh"
#include "delta_prologue.cuh"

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
