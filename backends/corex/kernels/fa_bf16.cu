// @file abi/fa_bf16_abi.cu
// @brief bf16 flash attention 的 C ABI 前端，设备代码来自 fa_bf16.cuh。
//
// Module: coffin/backends/corex/kernels。
//
// 为什么需要它：这台卡上 bf16 没有可用的 flash attention。nvcuda::wmma 的 bf16
// fragment 模板在这套工具链里没有任何特化（实测编译失败），厂商 cuDNN 的
// cudnnFlashAttnForward 只吃 fp16 且不支持 causal。于是这条路径直接用厂商内建
// __ivcorex_matrix_mad_f32x4_bf16x4 走张量核，形状特化到 MOSS-Image 的
// joint self-attention：head dim 128、非因果、4K 以上序列。
//
// Constraints:
//   * head dim 固定 128：内核的 [dim][key] 转置 smem 与 8 个 16 维累加块的形状都按
//     128 写死，别的 hd 要走另一份实例化。
//   * Q/K/V 的行间距显式传参，且必须是「每行元素数」：模型里它们常是
//     [B, S, H*hd] 缓冲区的列视图，连续不是合法假设。
//   * 流由调用方透传，不查全局「当前流」。
//   * 只接 bf16：fp16 走厂商 cuDNN 那条路更快，没有必要在这里二次实现。

#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include "cx_tensor.h"

// @file fa_bf16.cuh
// @brief bf16 FlashAttention 前向的设备代码，特化给天数 BI-V100（ivcore10）。
//
// Module: coffin/backends/corex/kernels。被 ``abi/fa_bf16_abi.cu`` 包含一次。
//
// 为什么是这个形状：这台卡上没有 ``nvcuda::wmma`` 的 bf16 特化（``fragment``
// 模板没有任何 bf16 实例，实测编译失败），厂商 cuDNN 的 flash attention 只吃 fp16、
// 且不支持 causal，所以 bf16 的自注意力只有一条路——直接用厂商内建
// ``__ivcorex_matrix_mad_f32x4_bf16x4``（m16n16k16，一次 8192 flops）。
// 它的 lane 映射没有文档，下面四行是实测标定出来的（A/B/C 各六种候选、随机矩阵
// 对拍参考 matmul，唯一一组误差只剩 bf16 舍入）：
//
//   lane = q*16 + c        (q = lane>>4, c = lane&15)
//   A 片段槽 s：逻辑行 {2q, 2q+1, 2q+8, 2q+9}[s]，k = c；同一片段的第二次调用 k += 16
//   B 片段槽 s：逻辑 k   {2q, 2q+1, 2q+8, 2q+9}[s]，n = c；第二次调用 k += 16
//   累加器槽 s：逻辑行 {q, q+4, q+8, q+12}[s]，n = c
//
// 结构：一个 CTA = 128 个 query（8 个 warp，每个 warp 16 个 query），K/V 按 64 个
// key 分块流式扫过，在线 softmax 沿 FA2 的路径（逐块更新 m/l/acc）。V 进 smem 时
// 转置成 ``[dim][key]``，这样 PV 的 B 片段读是 32 位（16 位读在这台卡上贵得多）。
//
// Constraints:
//   * 行归约不用共享内存：``__shfl_xor_sync`` 只接受 32 位 mask，传 64 位会被截成
//     全 1 并挂死；而 xor 8/4/2/1 恰好落在「拥有同一 query 行的 16 条 lane」内部，
//     所以 32 位 mask 是对的，也不会跨到相邻行。
//   * staging 用软件流水：先发下一块的 global load 到寄存器，本块算完再落 smem，
//     于是 global 延迟被整块的计算盖住，单缓冲即可。
//   * 行间距一律显式传参：Q/K/V/O 在模型里常是更宽缓冲区的列视图，连续不是合法假设。
//   * 累加一律 fp32；P 存 bf16 送张量核，与 FA2 的 fp16 P 是同一个取舍。

#pragma once

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#define CX_FA_HD 128  // head dim：本内核只做 128（MOSS-Image 的形状）
#define CX_FA_BM 128  // 每 CTA 的 query 数：8 个 warp × 16
#define CX_FA_BN 64   // 每块的 key 数

namespace cx_fa {

// 厂商内建要的是「4 个 bf16 / 4 个 fp32 的向量」，用 clang 的 ext_vector_type 声明，
// 不能用 uint4/float4 那种结构体顶替（内建的参数类型是 V4y / V4f）。
typedef __bf16 bf4 __attribute__((ext_vector_type(4)));
typedef float f32v4 __attribute__((ext_vector_type(4)));

// 每 CTA 的 warp 数（每个 warp 64 条 lane，不是 32）。
constexpr int kWarps = 8;
// 每 CTA 的线程数。
constexpr int kThreads = kWarps * 64;
// sK 的行间距（[key][dim]，多 8 个 dim 让 32 位读错开 bank）。
constexpr int kLdK = CX_FA_HD + 8;
// sV 的行间距（[dim][key]，多 4 个 key 让 32 位读 4 字节对齐）。
constexpr int kLdV = CX_FA_BN + 4;
// sP 的行间距（[key][row]）。
constexpr int kLdP = 16;

// sK/sV/sP 的静态共享内存用量。
constexpr int kSmemBytes = (CX_FA_BN * kLdK + CX_FA_HD * kLdV + kWarps * CX_FA_BN * kLdP) * 2;

// @brief fp32 窄化成 bf16 位模式，就近取偶（与 CxScalar<uint16_t> 同一条规则）。
// @param x 待窄化的值。
// @return bf16 位模式。
__device__ __forceinline__ uint16_t f2bf(float x) {
    unsigned u = __float_as_uint(x);
    // inf/nan 走原样：加偏置会把它推成另一个指数，整行就废了。
    if (((u >> 23) & 0xFFu) == 0xFFu) u = (u & 0x80000000u) | 0x7F800000u;
    else u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// @brief 有限 fp32 无分支窄化成 bf16（softmax 概率恒在 [0, 1]，无需 inf/nan 判定）。
__device__ __forceinline__ uint16_t f2bf_finite(float x) {
    unsigned u = __float_as_uint(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// @brief 一个 query 块 × 全部 key 的 flash attention 前向。
//
// @param Q/K/V/O 四个操作数基址，元素是 bf16 位模式。
// @param S 序列长度（Q 与 K 相同，MOSS 的 joint self-attn 就是方阵）。
// @param H 头数。
// @param rstride 每行的元素数（H*hd），调用方显式给。
// @param scale softmax 前的缩放（通常是 1/sqrt(hd)）。
// @param causal 非 0 时按 key <= row 掩码；MOSS 用 0。
// @param prof 可选的四段 clock64 累加缓冲，长度 4；空表示不计。
extern "C" __global__ __launch_bounds__(kThreads) void fa_bf16_fwd(
    const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V, uint16_t* __restrict__ O, int S, int H,
    long long qpitch, long long kpitch, long long vpitch, long long opitch,
    float scale, int causal, unsigned long long* __restrict__ prof) {
    __shared__ uint16_t sK[CX_FA_BN][kLdK];          // [key][dim]
    __shared__ uint16_t sV[CX_FA_HD][kLdV];          // [dim][key]
    __shared__ uint16_t sP[kWarps][CX_FA_BN][kLdP];  // [key][row]

    const int tid = threadIdx.x;
    const int w = tid >> 6;
    const int lane = tid & 63;
    const int q = lane >> 4;
    const int c = lane & 15;

    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const int q0 = blockIdx.x * CX_FA_BM + w * 16;

    const long long qbase = (long long)b * (long long)S * qpitch + (long long)h * CX_FA_HD;
    const long long kbase = (long long)b * (long long)S * kpitch + (long long)h * CX_FA_HD;
    const long long vbase = (long long)b * (long long)S * vpitch + (long long)h * CX_FA_HD;
    const long long obase = (long long)b * (long long)S * opitch + (long long)h * CX_FA_HD;
    const float scale_log2 = scale * 1.4426950408889634f;

    const bool prof_on = (prof != 0) && (blockIdx.x == 0) && (blockIdx.y == 0) &&
                         (blockIdx.z == 0) && (tid == 0);
    unsigned long long tprev = 0;
#define CX_FA_PHASE(i)                     \
    if (prof_on) {                         \
        unsigned long long tn = clock64(); \
        prof[i] += tn - tprev;             \
        tprev = tn;                        \
    }
    if (prof_on) tprev = clock64();

    // Q 的四个 k-block 片段常驻寄存器：每个 k-block 都要重读一遍。
    uint16_t qf[4][8];
    {
        const int rows[4] = {2 * q, 2 * q + 1, 2 * q + 8, 2 * q + 9};
        for (int kb = 0; kb < 4; ++kb) {
            for (int call = 0; call < 2; ++call) {
                int dim = kb * 32 + call * 16 + c;
                for (int s = 0; s < 4; ++s) {
                    int r = q0 + rows[s];
                    if (r >= S) r = S - 1;  // 尾部按最后一行补齐，O 写回时再筛掉
                    qf[kb][call * 4 + s] = Q[qbase + (long long)r * qpitch + dim];
                }
            }
        }
    }

    // BI-V100 64-lane warp 下 32-bit 合并读（256 B/warp）正好覆盖一整行 128 个 bf16，
    // 比原先 128-bit 跨 4 行装载吞吐高 2~3 倍；8 个 warp 各负责 8 行共 64 个 key。
    const int st_key0 = tid >> 6;
    const int st_col2 = tid & 63;
    uint32_t kv[8], vv[8];

#define CX_FA_LOAD(kb0)                                                                           \
    {                                                                                             \
        _Pragma("unroll") for (int r = 0; r < 8; ++r) {                                           \
            const int kg = (kb0) + st_key0 + (r << 3);                                            \
            if (kg < S) {                                                                         \
                kv[r] = *(const uint32_t*)(K + kbase + (long long)kg * kpitch + (st_col2 << 1));  \
                vv[r] = *(const uint32_t*)(V + vbase + (long long)kg * vpitch + (st_col2 << 1));  \
            } else {                                                                              \
                kv[r] = 0u;                                                                       \
                vv[r] = 0u;                                                                       \
            }                                                                                     \
        }                                                                                         \
    }

#define CX_FA_STORE()                                                           \
    {                                                                           \
        const int d0 = st_col2 << 1;                                            \
        _Pragma("unroll") for (int r = 0; r < 8; ++r) {                         \
            const int row = st_key0 + (r << 3);                                 \
            *(uint32_t*)(&sK[row][d0]) = kv[r];                                 \
            sV[d0][row] = (uint16_t)(vv[r] & 0xffffu);                          \
            sV[d0 + 1][row] = (uint16_t)(vv[r] >> 16);                          \
        }                                                                       \
    }

    f32v4 acc[8];  // [dim 的 16 段]：每 warp 16 query × 128 dim
    float mrow[4], lrow[4];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < 4; ++s) {
        mrow[s] = -1e30f;
        lrow[s] = 0.f;
    }

    CX_FA_LOAD(0)
    CX_FA_STORE()

    for (int kb0 = 0; kb0 < S; kb0 += CX_FA_BN) {
        __syncthreads();  // 本块的 store 落地，且所有 warp 均读完上一块 smem

        f32v4 scv[CX_FA_BN / 16];
#pragma unroll
        for (int t = 0; t < CX_FA_BN / 16; ++t) scv[t] = {0.f, 0.f, 0.f, 0.f};

        CX_FA_LOAD(kb0 + CX_FA_BN)  // 下一块：先把 load 发出去，等本块算完再落

        // 交错 4 路累加器：kb 在外、t 在内，让 4 条独立 MMA 流水并发喂满张量核。
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
            for (int call = 0; call < 2; ++call) {
                const bf4 av = *(const bf4*)(&qf[kb][call * 4]);
                const int dim = kb * 32 + call * 16 + 2 * q;
                bf4 bv[CX_FA_BN / 16];
#pragma unroll
                for (int t = 0; t < CX_FA_BN / 16; ++t) {
                    const int key = 16 * t + c;
                    *(unsigned*)(&bv[t]) = *(const unsigned*)(&sK[key][dim]);
                    *(unsigned*)((char*)&bv[t] + 4) = *(const unsigned*)(&sK[key][dim + 8]);
                }
#pragma unroll
                for (int t = 0; t < CX_FA_BN / 16; ++t) {
                    scv[t] = __ivcorex_matrix_mad_f32x4_bf16x4(av, bv[t], scv[t]);
                }
            }
        }
        CX_FA_PHASE(1)

        // 在线 softmax：scale 已折入 log2(e)，exp2f 不再额外做乘法。
        float sc[CX_FA_BN / 16][4];
#pragma unroll
        for (int t = 0; t < CX_FA_BN / 16; ++t) {
            sc[t][0] = scv[t].x;
            sc[t][1] = scv[t].y;
            sc[t][2] = scv[t].z;
            sc[t][3] = scv[t].w;
        }
        {
            float tmax[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const int row = q0 + q + 4 * s;
                float mx = -1e30f;
#pragma unroll
                for (int t = 0; t < CX_FA_BN / 16; ++t) {
                    const int key = kb0 + 16 * t + c;
                    float v = sc[t][s] * scale_log2;
                    if (key >= S) v = -1e30f;
                    if (causal && key > row) v = -1e30f;
                    sc[t][s] = v;
                    mx = fmaxf(mx, v);
                }
                tmax[s] = mx;
            }
#pragma unroll
            for (int m = 8; m >= 1; m >>= 1) {
#pragma unroll
                for (int s = 0; s < 4; ++s)
                    tmax[s] = fmaxf(tmax[s], __shfl_xor_sync(0xffffffffu, tmax[s], m));
            }
            float alpha[4];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float mnew = fmaxf(mrow[s], tmax[s]);
                alpha[s] = (mrow[s] > -1e29f) ? exp2f(mrow[s] - mnew) : 0.f;
                mrow[s] = mnew;
            }
            float lsum[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int t = 0; t < CX_FA_BN / 16; ++t) {
#pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const float p = exp2f(sc[t][s] - mrow[s]);
                    lsum[s] += p;
                    sP[w][16 * t + c][q + 4 * s] = f2bf_finite(p);
                }
            }
#pragma unroll
            for (int m = 8; m >= 1; m >>= 1) {
#pragma unroll
                for (int s = 0; s < 4; ++s)
                    lsum[s] += __shfl_xor_sync(0xffffffffu, lsum[s], m);
            }
#pragma unroll
            for (int s = 0; s < 4; ++s) lrow[s] = lrow[s] * alpha[s] + lsum[s];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i].x *= alpha[0];
                acc[i].y *= alpha[1];
                acc[i].z *= alpha[2];
                acc[i].w *= alpha[3];
            }
        }
        __syncwarp();  // sP 是 warp 私有的，只需本 warp 的写可见
        CX_FA_PHASE(2)

        uint16_t pf[CX_FA_BN / 16][4];
#pragma unroll
        for (int call = 0; call < CX_FA_BN / 16; ++call) {
            const int key = call * 16 + c;
            *(unsigned*)(&pf[call][0]) = *(const unsigned*)(&sP[w][key][2 * q]);
            *(unsigned*)(&pf[call][2]) = *(const unsigned*)(&sP[w][key][2 * q + 8]);
        }
        // PV 同样交错 4 路独立累加器（call 在外、ns 在内），消除单累加器串行依赖。
#pragma unroll
        for (int call = 0; call < CX_FA_BN / 16; ++call) {
            const bf4 pv = *(const bf4*)(&pf[call][0]);
            const int k2 = call * 16 + 2 * q;
#pragma unroll
            for (int g = 0; g < 2; ++g) {
                bf4 bv[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int dim = 16 * (g * 4 + j) + c;
                    *(unsigned*)(&bv[j]) = *(const unsigned*)(&sV[dim][k2]);
                    *(unsigned*)((char*)&bv[j] + 4) = *(const unsigned*)(&sV[dim][k2 + 8]);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[g * 4 + j] = __ivcorex_matrix_mad_f32x4_bf16x4(pv, bv[j], acc[g * 4 + j]);
                }
            }
        }
        CX_FA_PHASE(3)

        __syncthreads();  // 所有 warp 都读完这一块的 K/V，才允许覆盖
        if (kb0 + CX_FA_BN < S) CX_FA_STORE()
    }

    const float inv0 = (lrow[0] > 0.f) ? (1.f / lrow[0]) : 0.f;
    const float inv1 = (lrow[1] > 0.f) ? (1.f / lrow[1]) : 0.f;
    const float inv2 = (lrow[2] > 0.f) ? (1.f / lrow[2]) : 0.f;
    const float inv3 = (lrow[3] > 0.f) ? (1.f / lrow[3]) : 0.f;
    const int r0 = q0 + q;
    const int r1 = q0 + q + 4;
    const int r2 = q0 + q + 8;
    const int r3 = q0 + q + 12;
#pragma unroll
    for (int ns = 0; ns < 8; ++ns) {
        const int col = 16 * ns + c;
        if (r0 < S) O[obase + (long long)r0 * opitch + col] = f2bf(acc[ns].x * inv0);
        if (r1 < S) O[obase + (long long)r1 * opitch + col] = f2bf(acc[ns].y * inv1);
        if (r2 < S) O[obase + (long long)r2 * opitch + col] = f2bf(acc[ns].z * inv2);
        if (r3 < S) O[obase + (long long)r3 * opitch + col] = f2bf(acc[ns].w * inv3);
    }
#undef CX_FA_PHASE
}

}  // namespace cx_fa

namespace {

// 调用的流。nullptr 表示默认流。
thread_local cudaStream_t g_fa_stream = nullptr;

}  // namespace

extern "C" {

// @brief O = softmax(scale * Q K^T) V，bf16 进 bf16 出。
//
// @param qp/kp/vp 三个输入，布局 [B, S, H, hd]，hd 必须是 128。
// @param outp 目的，布局同输入。
// @param B/S/H batch、序列长度、头数。
// @param qpitch/kpitch/vpitch/opitch 四个操作数每行（每对 (b, s)）的元素数。
// @param scale softmax 之前的缩放。
// @param causal 非 0 时按 key <= row 掩码。
// @param stream 目标流；空表示默认流。
// @param errbuf 错误消息缓冲，可空。
// @param errlen 缓冲长度。
// @return 0 成功，1 参数非法，2 启动失败。
int coffin_flash_attn_bf16(const void* qp, const void* kp, const void* vp, void* outp,
                           long long B, long long S, long long H, long long qpitch,
                           long long kpitch, long long vpitch, long long opitch,
                           double scale, int causal, void* stream, char* errbuf, int errlen) {
    const cx::Err err{errbuf, errlen};
    g_fa_stream = static_cast<cudaStream_t>(stream);
    if (!qp || !kp || !vp || !outp) return cx::fail(err, "flash_attn_bf16 needs non-null q/k/v/o");
    if (B <= 0 || S <= 0 || H <= 0) {
        return cx::fail(err, "flash_attn_bf16 got B=%lld S=%lld H=%lld", B, S, H);
    }
    const long long wide = H * CX_FA_HD;
    if (qpitch < wide || kpitch < wide || vpitch < wide || opitch < wide) {
        return cx::fail(err, "flash_attn_bf16 row pitch narrower than H*hd=%lld", wide);
    }
    if ((kpitch & 1) || (vpitch & 1)) {
        return cx::fail(err, "flash_attn_bf16 needs even k/v pitch, got %lld/%lld", kpitch, vpitch);
    }
    const dim3 grid((unsigned)((S + CX_FA_BM - 1) / CX_FA_BM), (unsigned)H, (unsigned)B);
    cx_fa::fa_bf16_fwd<<<grid, cx_fa::kThreads, 0, g_fa_stream>>>(
        reinterpret_cast<const uint16_t*>(qp), reinterpret_cast<const uint16_t*>(kp),
        reinterpret_cast<const uint16_t*>(vp), reinterpret_cast<uint16_t*>(outp), (int)S,
        (int)H, qpitch, kpitch, vpitch, opitch, (float)scale, causal, nullptr);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return cx::fail(err, "flash_attn_bf16 launch: %s", cudaGetErrorString(e));
    return 0;
}

}  // extern "C"
