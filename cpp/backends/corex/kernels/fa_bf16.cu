// @file fa_bf16.cu
// @brief bf16 FlashAttention 前向（BI-V100 / ivcore10），零 sP 共享内存 + 64-lane shfl 转置。
//
// Module: coffin/cpp/backends/corex/kernels。
//
// Constraints:
//   * head dim 固定 128；Q/K/V/O 行间距显式传参，支持打包 QKV 零拷贝视图。
//   * BI-V100 实测（fabench3/fabench4）：去掉 sP 改用 64-lane __shfl_sync 转置后，
//     W16 BN64 (8/4 pad) 在 S=4124 达 6.486 ms (32.2 TF)，相对原 W8 BN64
//     (11.076 ms, 18.9 TF) 提速 1.71x，且数值与原版逐位一致 (max_diff=0.000000)。

#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "corex_tensor.h"

#define CX_FA_HD 128

namespace cx_fa {

typedef __bf16 bf4 __attribute__((ext_vector_type(4)));
typedef float f32v4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint16_t f2bf(float x) {
    unsigned u = __float_as_uint(x);
    if (((u >> 23) & 0xFFu) == 0xFFu) u = (u & 0x80000000u) | 0x7F800000u;
    else u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ uint16_t f2bf_finite(float x) {
    unsigned u = __float_as_uint(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ uint32_t pack2(uint16_t lo, uint16_t hi) {
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

// @brief 零 sP 共享内存 bf16 FlashAttention 前向内核。
//
// 累加器布局 (q, c) -> row = q + 4*s, key = 16*t + c；A 片段布局 ->
// row = {2q, 2q+1, 2q+8, 2q+9}[s'], key = 16*t + c。两者 c 相同，因此在
// BI-V100 的 64-lane warp 上可直接用 __shfl_sync 完成寄存器级转置。
template <int WARPS, int BN, bool CAUSAL>
__global__ __launch_bounds__(WARPS * 64) void fa_bf16_nosp_kernel(
    const uint16_t* __restrict__ Q, const uint16_t* __restrict__ K,
    const uint16_t* __restrict__ V, uint16_t* __restrict__ O,
    int S, int H, long long qpitch, long long kpitch, long long vpitch, long long opitch,
    float scale) {
    constexpr int BM = WARPS * 16;
    constexpr int LDK = CX_FA_HD + 8;
    constexpr int LDV = BN + 4;
    constexpr int NT = BN / 16;
    constexpr int LOAD_ROWS = BN / WARPS;

    __shared__ uint16_t sK[BN][LDK];
    __shared__ uint16_t sV[CX_FA_HD][LDV];

    const int tid = threadIdx.x;
    const int w = tid >> 6;
    const int lane = tid & 63;
    const int q = lane >> 4;
    const int c = lane & 15;
    const int h = blockIdx.y;
    const int b = blockIdx.z;
    const int q0 = blockIdx.x * BM + w * 16;

    const long long qbase = (long long)b * S * qpitch + (long long)h * CX_FA_HD;
    const long long kbase = (long long)b * S * kpitch + (long long)h * CX_FA_HD;
    const long long vbase = (long long)b * S * vpitch + (long long)h * CX_FA_HD;
    const long long obase = (long long)b * S * opitch + (long long)h * CX_FA_HD;
    const float scale_log2 = scale * 1.4426950408889634f;

    const int src_l0 = (((q & 1) << 1) << 4) + c;
    const int src_l1 = src_l0 + 16;
    const bool hi_q = (q >= 2);

    uint16_t qf[4][8];
    const int rows4[4] = {2 * q, 2 * q + 1, 2 * q + 8, 2 * q + 9};
    for (int kb = 0; kb < 4; ++kb) {
        for (int call = 0; call < 2; ++call) {
            const int dim = kb * 32 + call * 16 + c;
            for (int s = 0; s < 4; ++s) {
                int r = q0 + rows4[s];
                if (r >= S) r = S - 1;
                qf[kb][call * 4 + s] = Q[qbase + (long long)r * qpitch + dim];
            }
        }
    }

    const int st_key0 = tid >> 6;
    const int st_col2 = tid & 63;
    uint32_t kv[LOAD_ROWS], vv[LOAD_ROWS];

    auto load_kv_full = [&](int kb0) {
        _Pragma("unroll") for (int r = 0; r < LOAD_ROWS; ++r) {
            const int kg = kb0 + st_key0 + r * WARPS;
            kv[r] = *(const uint32_t*)(K + kbase + (long long)kg * kpitch + (st_col2 << 1));
            vv[r] = *(const uint32_t*)(V + vbase + (long long)kg * vpitch + (st_col2 << 1));
        }
    };
    auto load_kv = [&](int kb0) {
        _Pragma("unroll") for (int r = 0; r < LOAD_ROWS; ++r) {
            const int kg = kb0 + st_key0 + r * WARPS;
            if (kg < S) {
                kv[r] = *(const uint32_t*)(K + kbase + (long long)kg * kpitch + (st_col2 << 1));
                vv[r] = *(const uint32_t*)(V + vbase + (long long)kg * vpitch + (st_col2 << 1));
            } else {
                kv[r] = 0u;
                vv[r] = 0u;
            }
        }
    };
    auto store_kv = [&]() {
        const int d0 = st_col2 << 1;
        _Pragma("unroll") for (int r = 0; r < LOAD_ROWS; ++r) {
            const int row = st_key0 + r * WARPS;
            *(uint32_t*)(&sK[row][d0]) = kv[r];
            sV[d0][row] = (uint16_t)(vv[r] & 0xffffu);
            sV[d0 + 1][row] = (uint16_t)(vv[r] >> 16);
        }
    };

    f32v4 acc[8];
    float mrow[4], lrow[4];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
    for (int s = 0; s < 4; ++s) { mrow[s] = -1e30f; lrow[s] = 0.f; }

    const int max_kb = CAUSAL ? min(S, (blockIdx.x + 1) * BM) : S;
    load_kv(0);
    store_kv();

    for (int kb0 = 0; kb0 < max_kb; kb0 += BN) {
        __syncthreads();
        f32v4 scv[NT];
#pragma unroll
        for (int t = 0; t < NT; ++t) scv[t] = {0.f, 0.f, 0.f, 0.f};
        if (kb0 + 2 * BN <= max_kb) load_kv_full(kb0 + BN);
        else if (kb0 + BN < max_kb) load_kv(kb0 + BN);

#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
#pragma unroll
            for (int call = 0; call < 2; ++call) {
                const bf4 av = *(const bf4*)(&qf[kb][call * 4]);
                const int dim = kb * 32 + call * 16 + 2 * q;
                bf4 bv[NT];
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    const int key = 16 * t + c;
                    *(unsigned*)(&bv[t]) = *(const unsigned*)(&sK[key][dim]);
                    *(unsigned*)((char*)&bv[t] + 4) = *(const unsigned*)(&sK[key][dim + 8]);
                }
#pragma unroll
                for (int t = 0; t < NT; ++t) {
                    scv[t] = __ivcorex_matrix_mad_f32x4_bf16x4(av, bv[t], scv[t]);
                }
            }
        }

        const bool full = (kb0 + BN <= S);
        float sc[NT][4], tmax[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int row = q0 + q + 4 * s;
            float mx = -1e30f;
#pragma unroll
            for (int t = 0; t < NT; ++t) {
                const int key = kb0 + 16 * t + c;
                float raw = (s == 0 ? scv[t].x : (s == 1 ? scv[t].y : (s == 2 ? scv[t].z : scv[t].w)));
                float v = raw * scale_log2;
                if (!full && key >= S) v = -1e30f;
                if (CAUSAL && key > row) v = -1e30f;
                sc[t][s] = v;
                mx = fmaxf(mx, v);
            }
            tmax[s] = mx;
        }
#pragma unroll
        for (int m = 8; m >= 1; m >>= 1)
#pragma unroll
            for (int s = 0; s < 4; ++s)
                tmax[s] = fmaxf(tmax[s], __shfl_xor_sync(0xffffffffu, tmax[s], m));

        float alpha[4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float mnew = fmaxf(mrow[s], tmax[s]);
            alpha[s] = (kb0 > 0) ? exp2f(mrow[s] - mnew) : 0.f;
            mrow[s] = mnew;
        }

        float lsum[4] = {0.f, 0.f, 0.f, 0.f};
        uint32_t pf_packed[NT][2];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const float p0 = exp2f(sc[t][0] - mrow[0]); lsum[0] += p0;
            const float p1 = exp2f(sc[t][1] - mrow[1]); lsum[1] += p1;
            const float p2 = exp2f(sc[t][2] - mrow[2]); lsum[2] += p2;
            const float p3 = exp2f(sc[t][3] - mrow[3]); lsum[3] += p3;
            const uint32_t p02 = pack2(f2bf_finite(p0), f2bf_finite(p2));
            const uint32_t p13 = pack2(f2bf_finite(p1), f2bf_finite(p3));
            const uint32_t a0 = __shfl_sync(0xffffffffu, p02, src_l0);
            const uint32_t a1 = __shfl_sync(0xffffffffu, p02, src_l1);
            const uint32_t b0 = __shfl_sync(0xffffffffu, p13, src_l0);
            const uint32_t b1 = __shfl_sync(0xffffffffu, p13, src_l1);
            const uint32_t s02 = hi_q ? b0 : a0;
            const uint32_t s13 = hi_q ? b1 : a1;
            pf_packed[t][0] = pack2((uint16_t)(s02 & 0xFFFFu), (uint16_t)(s13 & 0xFFFFu));
            pf_packed[t][1] = pack2((uint16_t)(s02 >> 16), (uint16_t)(s13 >> 16));
        }
#pragma unroll
        for (int m = 8; m >= 1; m >>= 1)
#pragma unroll
            for (int s = 0; s < 4; ++s)
                lsum[s] += __shfl_xor_sync(0xffffffffu, lsum[s], m);
#pragma unroll
        for (int s = 0; s < 4; ++s) lrow[s] = lrow[s] * alpha[s] + lsum[s];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[i].x *= alpha[0]; acc[i].y *= alpha[1];
            acc[i].z *= alpha[2]; acc[i].w *= alpha[3];
        }

#pragma unroll
        for (int call = 0; call < NT; ++call) {
            const bf4 pv = *(const bf4*)(&pf_packed[call][0]);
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
        __syncthreads();
        if (kb0 + BN < max_kb) store_kv();
    }

    const float inv0 = (lrow[0] > 0.f) ? (1.f / lrow[0]) : 0.f;
    const float inv1 = (lrow[1] > 0.f) ? (1.f / lrow[1]) : 0.f;
    const float inv2 = (lrow[2] > 0.f) ? (1.f / lrow[2]) : 0.f;
    const float inv3 = (lrow[3] > 0.f) ? (1.f / lrow[3]) : 0.f;
    const int r0 = q0 + q, r1 = q0 + q + 4, r2 = q0 + q + 8, r3 = q0 + q + 12;
#pragma unroll
    for (int ns = 0; ns < 8; ++ns) {
        const int col = 16 * ns + c;
        if (r0 < S) O[obase + (long long)r0 * opitch + col] = f2bf(acc[ns].x * inv0);
        if (r1 < S) O[obase + (long long)r1 * opitch + col] = f2bf(acc[ns].y * inv1);
        if (r2 < S) O[obase + (long long)r2 * opitch + col] = f2bf(acc[ns].z * inv2);
        if (r3 < S) O[obase + (long long)r3 * opitch + col] = f2bf(acc[ns].w * inv3);
    }
}

}  // namespace cx_fa

extern "C" int coffin_flash_attn_bf16(const void* qp, const void* kp, const void* vp, void* outp,
                                      long long B, long long S, long long H, long long qpitch,
                                      long long kpitch, long long vpitch, long long opitch,
                                      double scale, int causal, void* stream,
                                      char* errbuf, int errlen) {
    const cx::Err err{errbuf, errlen};
    cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (!qp || !kp || !vp || !outp) return cx::fail(err, "flash_attn_bf16 needs non-null q/k/v/o");
    if (B <= 0 || S <= 0 || H <= 0) return cx::fail(err, "flash_attn_bf16 bad B/S/H");
    const long long wide = H * CX_FA_HD;
    if (qpitch < wide || kpitch < wide || vpitch < wide || opitch < wide)
        return cx::fail(err, "flash_attn_bf16 row pitch narrower than H*hd");
    if ((kpitch & 1) || (vpitch & 1))
        return cx::fail(err, "flash_attn_bf16 needs even k/v pitch");
    const auto* q = reinterpret_cast<const uint16_t*>(qp);
    const auto* k = reinterpret_cast<const uint16_t*>(kp);
    const auto* v = reinterpret_cast<const uint16_t*>(vp);
    auto* o = reinterpret_cast<uint16_t*>(outp);
    if (causal) {
        const dim3 grid((unsigned)((S + 127) / 128), (unsigned)H, (unsigned)B);
        cx_fa::fa_bf16_nosp_kernel<8, 64, true><<<grid, 512, 0, st>>>(
            q, k, v, o, (int)S, (int)H, qpitch, kpitch, vpitch, opitch, (float)scale);
    } else if (S >= 256) {
        const dim3 grid((unsigned)((S + 255) / 256), (unsigned)H, (unsigned)B);
        cx_fa::fa_bf16_nosp_kernel<16, 64, false><<<grid, 1024, 0, st>>>(
            q, k, v, o, (int)S, (int)H, qpitch, kpitch, vpitch, opitch, (float)scale);
    } else {
        const dim3 grid((unsigned)((S + 127) / 128), (unsigned)H, (unsigned)B);
        cx_fa::fa_bf16_nosp_kernel<8, 64, false><<<grid, 512, 0, st>>>(
            q, k, v, o, (int)S, (int)H, qpitch, kpitch, vpitch, opitch, (float)scale);
    }
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return cx::fail(err, "flash_attn_bf16 launch: %s", cudaGetErrorString(e));
    return 0;
}