// @file abi/w8a8_abi.cu
// @brief W8A8 族激活量化的 C ABI 前端：``quant_act_i8`` / ``gather_quant_i8``，
//        不链接 torch。
//
// Module: coffin/backends/corex/kernels。设备代码来自 ``w8a8.cuh``——
// 与 ``w8a8.cu`` 是同一份，所以两条前端的量化口径逐位相同。
//
// Constraints:
//   * 这里只搬了两条量化。``w8a8_gemm`` / ``w8a8_gemm_tcu`` / ``w8a8_epilogue`` /
//     ``w8a8_dp4a_nk`` / ``moe_grouped_*`` 要么经库 GEMM（``cublas``），要么带 MoE
//     分组偏移，属于另一档；先打通预填充的写方。
//   * 激活必须**连续**：与包装层一致（它先做 ``x.contiguous()``，而调用点给的本来就是
//     投影输出的稠密片）。带间距的版本没有需求，不做。
//   * ``gather_quant_i8`` 的行索引是设备 int32，一行一个块，整行先进共享内存再量化，
//     所以共享内存是 ``K * sizeof(T)``，调用方不需要自己算。
//   * 流由调用方透传，不查任何全局「当前流」。

#pragma once

#include <cstdint>

#include <cuda_runtime.h>

#include "cx_tensor.h"
#include "corex_scalar.h"

namespace {

//: 调用方透传的流。``nullptr`` 表示默认流；每次入口进来先写它，退出前不动。
thread_local cudaStream_t g_cx_stream = nullptr;

// @brief 设备侧代码问“用哪条流”。
// @return 本次入口透传进来的句柄。
cudaStream_t cx_stream() { return g_cx_stream; }

// 两条量化内核与 ``QUANT_THREADS``：与 ``w8a8.cu`` 共用同一份。
// @file w8a8.cuh
// @brief W8A8 族的激活量化设备代码：``quant_act_i8`` / ``gather_quant_i8``。
//
// Module: coffin/backends/corex/kernels。``w8a8.cu``（torch 前端）与
// ``abi/w8a8_abi.cu``（C 前端）各包含一次，两条前端的量化口径因此逐位相同。
//
// 两条内核的算术是 W8A8 的写方契约（读方是 epilogue 与 GEMM）：一行一个块，
// ``amax`` 只在 K 上归约、下限 ``1e-5``、``__float2int_rn`` 后夹到 ``[-127, 127]``。
// 换归约顺序或换平局规则都不会让形状检查失败，只会让整条预填充的 scale 偏移。
//
// 依赖：``corex_scalar.h`` 的 ``CxScalar``（须在包含本文件之前引入）。

//: 激活量化时每块线程数。一行一个块，归约只在 K 上做，所以这个数只影响单行的带宽。
constexpr int QUANT_THREADS = 256;

// @brief 按行（per-token）对称 int8 量化，一块一行，一次启动。
//
// 一行 = 一个 token，所以 amax 只在 K 上归约，不需要跨块通信。``1e-5`` 下限让全零
// 行量化成零而不是 inf。
//
// @param x [M, K] 激活。
// @param out_q [M, K] int8 目的地。
// @param out_s [M] 每行 fp32 scale 目的地。
// @param K 行宽。
template <typename XT>
__global__ void quant_act_i8_kernel(const XT* __restrict__ x, int8_t* __restrict__ out_q,
                                    float* __restrict__ out_s, int K) {
    const int row = blockIdx.x;
    const XT* xr = x + (size_t)row * K;
    int8_t* qr = out_q + (size_t)row * K;

    // 静态分配 256 个 float，对上 QUANT_THREADS；归约用这一块。
    __shared__ float smax[QUANT_THREADS];

    float amax = 0.f;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        amax = fmaxf(amax, fabsf(CxScalar<XT>::to_float(xr[i])));
    }
    smax[threadIdx.x] = amax;
    __syncthreads();
    // 关闭屏障不可省：下一次归约（这里没有）或同一块里再进这个函数时，
    // ``smax[0] = v`` 的写必须晚于别人对它的读。
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            smax[threadIdx.x] = fmaxf(smax[threadIdx.x], smax[threadIdx.x + s]);
        }
        __syncthreads();
    }
    const float sc = fmaxf(smax[0], 1e-5f) / 127.0f;
    const float inv = 1.0f / sc;
    if (threadIdx.x == 0) out_s[row] = sc;
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        int q = __float2int_rn(CxScalar<XT>::to_float(xr[i]) * inv);
        q = max(-127, min(127, q));
        qr[i] = (int8_t)q;
    }
}

// @brief 按索引表搬一行、顺手量化：``index_select`` + ``quant_act_i8`` 合成一次启动。
//
// MoE 分派之后，收拢进分组投影的那些行来自 ``token_of_pos`` 指向的原行。原来那是两次
// 启动：先 ``index_select`` 把行搬进 ``[slots, K]`` 的 bf16 缓冲，再 ``quant_act_i8``
// 把它整条读一遍写成 int8 与 scale。两个内核搬的是同一批字节，而中间那份 bf16 缓冲
// 除了喂给量化没有第二个读者——一步 decode 里 40 层各一次，每次 8 行 x 4 KiB。
//
// 量化口径与 ``quant_act_i8`` **逐位相同**：amax 只在 K 上归约、下限 ``1e-5``、
// ``__float2int_rn`` 后截断到 ``[-127, 127]``。差别只有源行按索引表取，以及那一行进
// 共享内存——一行只有 ``K * sizeof(XT)`` 字节，第二趟（量化）因此不必回全局读。
//
// @param x [M, K] 源激活，bf16 或 fp32。
// @param index [rows] int32 行号表（分派写出的 ``token_of_pos``）。
// @param out_q [rows, K] int8 目的地。
// @param out_s [rows] 每行 fp32 scale 目的地。
// @param K 行宽。
template <typename XT>
__global__ void gather_quant_i8_kernel(const XT* __restrict__ x,
                                       const int* __restrict__ index,
                                       int8_t* __restrict__ out_q,
                                       float* __restrict__ out_s, int K) {
    const int row = blockIdx.x;
    const XT* src = x + (size_t)index[row] * K;
    int8_t* qr = out_q + (size_t)row * K;

    __shared__ float smax[QUANT_THREADS];
    extern __shared__ int8_t sraw[];
    XT* srow = reinterpret_cast<XT*>(sraw);
    for (int i = (int)threadIdx.x; i < K; i += (int)blockDim.x) srow[i] = src[i];
    __syncthreads();

    float amax = 0.f;
    for (int i = (int)threadIdx.x; i < K; i += (int)blockDim.x) {
        amax = fmaxf(amax, fabsf(CxScalar<XT>::to_float(srow[i])));
    }
    smax[threadIdx.x] = amax;
    __syncthreads();
    // 关闭屏障不可省：下一次归约或同一块里再进同一个内核时，``smax[0] = v`` 的写
    // 必须晚于别人对它的读。
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            smax[threadIdx.x] = fmaxf(smax[threadIdx.x], smax[threadIdx.x + s]);
        }
        __syncthreads();
    }
    const float sc = fmaxf(smax[0], 1e-5f) / 127.0f;
    const float inv = 1.0f / sc;
    if (threadIdx.x == 0) out_s[row] = sc;
    for (int i = (int)threadIdx.x; i < K; i += (int)blockDim.x) {
        int q = __float2int_rn(CxScalar<XT>::to_float(srow[i]) * inv);
        q = max(-127, min(127, q));
        qr[i] = (int8_t)q;
    }
}

// @brief ``[M, K]`` 输入与 ``[M]`` scale 的公共校验。
//
// @param e 错误缓冲。
// @param xp 激活起点，用于空指针检查。
// @param out_qp int8 目的地。
// @param out_sp 每行 scale 目的地。
// @param rows 行数。
// @param k 行宽。
// @param code dtype 码。
// @return ``0`` 通过，否则为 ``cx::fail`` 的返回码。
int check_quant_args(const cx::Err& e, const void* xp, const void* out_qp, const void* out_sp,
                     long long rows, long long k, int code) {
    if (!xp || !out_qp || !out_sp) return cx::fail(e, "quant needs non-null x/out_q/out_s");
    if (rows <= 0 || k <= 0) return cx::fail(e, "quant got rows=%lld K=%lld", rows, k);
    if (code != cx::kBF16 && code != cx::kF32) {
        return cx::fail(e, "activation must be bf16 or fp32, code %d", code);
    }
    return 0;
}

}  // namespace

extern "C" {

// @brief 按行（per-token）对称 int8 量化，一行一个块，一次启动。
//
// 一行 = 一个 token，``amax`` 只在 K 上归约，不需要跨块通信；``1e-5`` 下限让全零行
// 量化成零而不是 inf。这是预填充 W8A8 的写方，读方是 ``w8a8_gemm`` 与 epilogue。
//
// @param xp 激活，稠密 ``[m, k]``。
// @param out_qp int8 目的地，稠密 ``[m, k]``。
// @param out_sp 每行 fp32 scale，``[m]``。
// @param m 行数。
// @param k 行宽。
// @param code dtype 码（bf16 或 fp32）。
// @param stream 目标流；空表示默认流。
// @param errbuf 错误消息缓冲，可为空。
// @param errlen 缓冲长度。
// @return ``0`` 成功，``1`` 参数非法，``2`` 启动失败。
int coffin_quant_act_i8(const void* xp, void* out_qp, void* out_sp, long long m, long long k,
                        int code, void* stream, char* errbuf, int errlen) {
    const cx::Err err{errbuf, errlen};
    g_cx_stream = static_cast<cudaStream_t>(stream);
    const int rc = check_quant_args(err, xp, out_qp, out_sp, m, k, code);
    if (rc != 0) return rc;
    int8_t* qp = static_cast<int8_t*>(out_qp);
    float* sp = static_cast<float*>(out_sp);
    const dim3 grid((unsigned)m);
    switch (code) {
        case cx::kBF16:
            quant_act_i8_kernel<uint16_t><<<grid, QUANT_THREADS, 0, g_cx_stream>>>(
                reinterpret_cast<const uint16_t*>(xp), qp, sp, (int)k);
            break;
        case cx::kF32:
            quant_act_i8_kernel<float><<<grid, QUANT_THREADS, 0, g_cx_stream>>>(
                static_cast<const float*>(xp), qp, sp, (int)k);
            break;
        default:
            return cx::fail(err, "unsupported dtype code %d", code);
    }
    return cx::finish(err);
}

// @brief 按索引表搬行并量化：``index_select`` + ``quant_act_i8`` 合成一次启动。
//
// MoE 分派之后收拢进分组投影的那些行来自 ``index`` 指向的原行。两个内核搬的是同一批
// 字节，而中间那份 bf16 缓冲除喂量化外没有第二个读者，所以这里整行先进共享内存。
//
// @param xp 源激活，稠密 ``[m, k]``；``m`` 是源行数。
// @param indexp 设备 int32 行号表，``[rows]``。
// @param out_qp int8 目的地，稠密 ``[rows, k]``。
// @param out_sp 每行 fp32 scale，``[rows]``。
// @param m 源行数（只用于越界说明，不做逐元素检查）。
// @param rows 索引表长度，也是网格宽度。
// @param k 行宽。
// @param code dtype 码。
// @param stream 目标流。
// @param errbuf 错误缓冲。
// @param errlen 缓冲长度。
// @return ``0`` 成功，``1`` 参数非法，``2`` 启动失败。
int coffin_gather_quant_i8(const void* xp, const void* indexp, void* out_qp, void* out_sp,
                           long long m, long long rows, long long k, int code, void* stream,
                           char* errbuf, int errlen) {
    const cx::Err err{errbuf, errlen};
    g_cx_stream = static_cast<cudaStream_t>(stream);
    if (!indexp) return cx::fail(err, "gather_quant_i8 needs a row index");
    const int rc = check_quant_args(err, xp, out_qp, out_sp, rows, k, code);
    if (rc != 0) return rc;
    if (m <= 0) return cx::fail(err, "gather_quant_i8 got source rows=%lld", m);
    const size_t smem = (size_t)k * (code == cx::kBF16 ? sizeof(uint16_t) : sizeof(float));
    const dim3 grid((unsigned)rows);
    int8_t* qp = static_cast<int8_t*>(out_qp);
    float* sp = static_cast<float*>(out_sp);
    const int* ip = static_cast<const int*>(indexp);
    switch (code) {
        case cx::kBF16:
            gather_quant_i8_kernel<uint16_t><<<grid, QUANT_THREADS, smem, g_cx_stream>>>(
                reinterpret_cast<const uint16_t*>(xp), ip, qp, sp, (int)k);
            break;
        case cx::kF32:
            gather_quant_i8_kernel<float><<<grid, QUANT_THREADS, smem, g_cx_stream>>>(
                static_cast<const float*>(xp), ip, qp, sp, (int)k);
            break;
        default:
            return cx::fail(err, "unsupported dtype code %d", code);
    }
    return cx::finish(err);
}

}  // extern "C"

