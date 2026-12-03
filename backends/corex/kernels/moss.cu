// @file moss_abi.cu
// @brief MOSS-Image 推理引擎的稠密算子 C ABI 出口（无 torch、无 pybind）。
//
// Module: coffin/backends/corex/kernels。设备代码来自 ``moss.cuh``。
//
// 为什么单独编一条 shim：这些算子只服务 ``models/mossimage``（DiT / FLUX.2 解码器 /
// Qwen3.5 文本塔头前处理），跟 qwen35 的 paged 解码路径没有交集。混进 ``attn_abi``
// 会把「布局知识」带进那条只服务稀疏注意力的前端，而且每次改一个逐元素算子都要重编
// 整个注意力族。
//
// Constraints:
//   * 每个出口的 ``argtypes`` 必须与 ``cxrt/moss.py`` 逐字一致：``ctypes`` 少写一个
//     参数不会报错，只会把后面所有参数错位一格，症状是内核读到垃圾。
//   * 元素总数一律 ``long long`` 传：DiT 4100x3072、VAE 96x512x512 都超过 int32 的
//     舒适区。
//   * ``double`` 只用于标量参数（scale / eps），内核内部一律 fp32。

#include "cx_tensor.h"
#include "corex_scalar.h"

#include <cstdint>

// @file moss.cuh
// @brief MOSS-Image 推理引擎的稠密小算子：逐元素、搬运、稠密注意力、卷积、分组归一。
//
// Module: coffin/backends/corex/kernels。被 ``abi/moss_abi.cu`` 包含，那一边带
// ``cx_tensor.h`` + ``corex_scalar.h``；本文件只写 ``__global__`` 模板。
//
// 为什么这些算子要新写：MOSS-Image 的 DiT / VAE 是「GEMM + 一堆逐元素 + 卷积」的
// 结构，``coffin/backends/corex/kernels`` 里现有的族（gemm/gemv/norm/attn/delta/
// conv1d/solve）只覆盖了 GEMM、RMSNorm、线性注意力和 4 抽头 depthwise conv1d。
// 缺的都在这里补齐，全部 ctypes 直调、**不 import torch**。
//
// Constraints:
//   * 累加一律 fp32。本设备的 fp64 是「有限支持」并静默返回 0，绝不能当累加器。
//   * bf16 走 ``uint16_t`` 位容器 + ``CxScalar``，窄化按就近取偶。逐元素算子对 bf16
//     的舍入点与 torch 的算子链尽量对齐（见每个内核注释），否则 42 层 DiT 会把这个
//     偏差当信号放大。
//   * 所有内核的索引都用 ``int64_t`` 折算总元素数：DiT 在 1024 图上是 4100 x 3072，
//     VAE 在 512 上是 96 x 512 x 512 = 25M，int32 在个别中间量上会溢出。

#pragma once

#include <cstdint>

// 归约

// @brief 块内求和。
//
// @param v 本线程的部分和。
// @param sh 调用方给的共享区，长度 >= 块线程数。
// @param nth 块线程数（必须是 2 的幂）。
// @return 全块的和；只有 threadIdx.x == 0 拿到有效值。
__device__ __forceinline__ float moss_block_sum(float v, float* sh, int nth) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int off = nth >> 1; off > 0; off >>= 1) {
        if (threadIdx.x < off) sh[threadIdx.x] += sh[threadIdx.x + off];
        __syncthreads();
    }
    return sh[0];
}

// @brief 块内最大值。
//
// @param v 本线程的部分最大值。
// @param sh 共享区，长度 >= 块线程数。
// @param nth 块线程数（2 的幂）。
// @return 全块最大值；只有 threadIdx.x == 0 拿到有效值。
__device__ __forceinline__ float moss_block_max(float v, float* sh, int nth) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int off = nth >> 1; off > 0; off >>= 1) {
        if (threadIdx.x < off) sh[threadIdx.x] = fmaxf(sh[threadIdx.x], sh[threadIdx.x + off]);
        __syncthreads();
    }
    return sh[0];
}

// 逐元素

// @brief ``out[r, c] += bias[c]``：GEMM 之后补线性层偏置。
//
// cublas 的 ``beta`` 在本仓一律是 0（``cxrt/linalg.py`` 不收累加），所以偏置只能
// 另起一趟。逐元素加，bf16 上的舍入与 torch 的 ``add`` 一致。
//
// @param out 目的地（也读）。
// @param bias ``[cols]`` 偏置，dtype 同 ``out``。
// @param cols 行宽。
// @param total ``rows * cols``。
template <typename T>
__global__ void moss_add_bias_kernel(T* out, const T* bias, int cols, int64_t total) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int c = (int)(i % cols);
    out[i] = CxScalar<T>::from_float(CxScalar<T>::to_float(out[i])
                                     + CxScalar<T>::to_float(bias[c]));
}

// @brief ``inout += add * gate[r]``：残差累加，``gate`` 为空指针表示纯残差。
//
// DiT 的 ``x = x + o(attn) * gate_a`` 与 VAE 的 ``x + h`` 是同一条。门乘与加法都
// 在 fp32 上做，再窄化回去（torch 那边是 bf16 乘 + bf16 加，差值在 1 ulp 量级）。
//
// @param inout 累加目标（也读）。
// @param add ``[rows, cols]`` 加数，dtype 同 ``inout``。
// @param gate 可空，``[grows, cols]`` 的逐通道门（**按列**给，不是每行一个标量）。
// @param cols 行宽。
// @param total ``rows * cols``。
// @param grows ``gate`` 的行数；``1`` 表示整块共用一行（batch=1 的调制）。
template <typename T>
__global__ void moss_res_kernel(T* inout, const T* add, const T* gate, int cols,
                                int64_t total, int grows) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t c = i % cols;
    const int64_t r = grows == 1 ? 0 : i / cols;
    const float g = gate ? CxScalar<T>::to_float(gate[r * cols + c]) : 1.f;
    inout[i] = CxScalar<T>::from_float(CxScalar<T>::to_float(inout[i])
                                       + CxScalar<T>::to_float(add[i]) * g);
}

// @brief ``out = in * (1 + scale[r]) + shift[r]``：adaLN 的调制归一。
//
// DiT 的调制是**逐通道**的（``modulation.unbind(1)`` 得到 ``[batch, dim]``，再
// ``[:, None]`` 广播到序列上），所以 ``scale``/``shift`` 按列给；只有 batch=1 时
// 退化成单行广播（``srows == 1``）。
//
// @param in ``[rows, cols]`` 源。
// @param scale ``[srows, cols]`` 逐通道系数。
// @param shift ``[srows, cols]`` 逐通道偏置。
// @param out 目的地，形状 dtype 同 ``in``。
// @param cols 行宽。
// @param total ``rows * cols``。
// @param srows ``scale``/``shift`` 的行数；``1`` 表示整块共用一行（batch=1）。
template <typename T>
__global__ void moss_modulate_kernel(const T* in, const T* scale, const T* shift, T* out,
                                     int cols, int64_t total, int srows) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t c = i % cols;
    const int64_t r = srows == 1 ? 0 : i / cols;
    const float a = CxScalar<T>::to_float(in[i]);
    const float s = CxScalar<T>::to_float(scale[r * cols + c]);
    const float b = CxScalar<T>::to_float(shift[r * cols + c]);
    out[i] = CxScalar<T>::from_float(a * (1.f + s) + b);
}

// @brief MOSS 的 SwiGLU 变体：``(4 tanh(g/4) sigmoid(g)) * (25 tanh(h/25))``。
//
// 两个 tanh 是钳位用的，不是激活函数本身——丢掉任一都会让 FFN 输出幅度翻倍。
//
// @param hid ``[n]`` 上半（hidden）。
// @param gate ``[n]`` 下半（gate）。
// @param out 目的地，dtype 同输入。
// @param total 元素数。
template <typename T>
__global__ void moss_situ_kernel(const T* hid, const T* gate, T* out, int64_t total) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float h = CxScalar<T>::to_float(hid[i]);
    const float g = CxScalar<T>::to_float(gate[i]);
    const float a = 4.f * tanhf(g * 0.25f) * (1.f / (1.f + __expf(-g)));
    const float b = 25.f * tanhf(h * 0.04f);
    out[i] = CxScalar<T>::from_float(a * b);
}

// @brief ``out = x * sigmoid(x)``。
//
// @param in ``[n]`` 源。
// @param out 目的地。
// @param total 元素数。
template <typename T>
__global__ void moss_silu_kernel(const T* in, T* out, int64_t total) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float x = CxScalar<T>::to_float(in[i]);
    out[i] = CxScalar<T>::from_float(x * (1.f / (1.f + __expf(-x))));
}

// @brief ``out = x * sigmoid(gate)``：Qwen 全注意力的输出门。
//
// @param x ``[n]`` 注意力输出。
// @param gate ``[n]`` 门投影（与 x 同形，来自 ``q_proj`` 的后半）。
// @param out 目的地。
// @param total 元素数。
template <typename T>
__global__ void moss_sigmoid_mul_kernel(const T* x, const T* gate, T* out, int64_t total) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float g = CxScalar<T>::to_float(gate[i]);
    out[i] = CxScalar<T>::from_float(CxScalar<T>::to_float(x[i])
                                     * (1.f / (1.f + __expf(-g))));
}

// @brief dtype 转换 / 逐元素拷贝（同一块连续布局）。
//
// @param src 源。
// @param dst 目的地。
// @param total 元素数。
template <typename Tin, typename Tout>
__global__ void moss_cast_kernel(const Tin* src, Tout* dst, int64_t total) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    dst[i] = CxScalar<Tout>::from_float(CxScalar<Tin>::to_float(src[i]));
}

/// 转置网格单维的瓦片数上限。1024 个瓦片覆盖 32768 行/列，够任何一次调用；再大就
/// 交给块内循环。取这个数是因为本卡 ``gridDim.y`` 的上限远小于 x（见内核注释）。
constexpr int kTransposeGridMax = 1024;

// @brief 二维转置 ``out[c, r] = in[r, c]``。
//
// VAE 的注意力要把 ``[C, H*W]`` 的空间序列翻成 ``[H*W, C]`` 才能用 nk GEMM 做
// ``q k^T``（权重在 nk 布局，激活必须是行=token）；im2col 卷积的 GEMM 输出是
// ``[H*W, Cout]``，也要翻回 ``[Cout, H*W]``。32x32 瓦片走共享内存，避免每次读都跨一行。
//
// 网格按瓦片铺，但**两个维度都封顶**，每个块在自己的瓦片上循环：这块卡的 ``gridDim.y``
// 上限远小于 x——实测 2048 个行瓦片（65536 行）直接 ``invalid argument``，512 个正常。
// 循环边界只依赖块号，同一个块里的线程走的是同一串瓦片，所以 ``__syncthreads`` 不会
// 落在分叉上。
//
// @param in ``[rows, cols]`` 源，稠密。
// @param out ``[cols, rows]`` 目的地，稠密。
// @param rows 源行数。
// @param cols 源列数。
template <typename T>
__global__ void moss_transpose_kernel(const T* in, T* out, int rows, int cols) {
    __shared__ T tile[32][33];
    const int ntx = (cols + 31) / 32, nty = (rows + 31) / 32;
    for (int ty = blockIdx.y; ty < nty; ty += gridDim.y) {
        for (int tx = blockIdx.x; tx < ntx; tx += gridDim.x) {
            const int r0 = ty * 32, c0 = tx * 32;
            const int r = r0 + threadIdx.y, c = c0 + threadIdx.x;
            if (r < rows && c < cols) tile[threadIdx.y][threadIdx.x] = in[(int64_t)r * cols + c];
            __syncthreads();
            const int r2 = r0 + threadIdx.x, c2 = c0 + threadIdx.y;
            if (r2 < rows && c2 < cols) out[(int64_t)c2 * rows + r2] = tile[threadIdx.x][threadIdx.y];
            __syncthreads();
        }
    }
}

// @brief 逐行 softmax（fp32，就地）。
//
// @param x ``[rows, cols]`` fp32。
// @param rows 行数。
// @param cols 行宽。
template <typename T>
__global__ void moss_softmax_kernel(T* x, int rows, int cols) {
    __shared__ float sh[256];
    const int r = blockIdx.x;
    T* row = x + (int64_t)r * cols;
    const int step = blockDim.x;
    float mx = -INFINITY;
    for (int c = threadIdx.x; c < cols; c += step) mx = fmaxf(mx, CxScalar<T>::to_float(row[c]));
    mx = moss_block_max(mx, sh, blockDim.x);
    float sum = 0.f;
    for (int c = threadIdx.x; c < cols; c += step) {
        const float e = __expf(CxScalar<T>::to_float(row[c]) - mx);
        row[c] = CxScalar<T>::from_float(e);
        sum += e;
    }
    sum = moss_block_sum(sum, sh, blockDim.x);
    const float inv = 1.f / sum;
    for (int c = threadIdx.x; c < cols; c += step) {
        const float e = CxScalar<T>::to_float(row[c]) * inv;
        row[c] = CxScalar<T>::from_float(e);
    }
}

// @brief 词表查表：``out[s, :] = w[ids[s], :]``。
//
// @param ids ``[s]`` int32 token id。
// @param w ``[V, h]`` 词嵌入。
// @param out ``[s, h]`` 目的地。
// @param s token 数。
// @param h 宽度。
template <typename T>
__global__ void moss_embed_kernel(const int32_t* ids, const T* w, T* out, int s, int h) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)s * h;
    if (i >= total) return;
    const int row = (int)(i / h);
    const int col = (int)(i % h);
    out[i] = w[(int64_t)ids[row] * h + col];
}

// GDN 的头前处理

// @brief 4 抽头因果 depthwise conv1d + SiLU，输出 fp32。
//
// Qwen3.5 的线性注意力在 ``in_proj_qkv`` 之后先过一次 kernel=4 的深度卷积。
// 因果体现在「越界的历史按 0 处理」，也就是左 pad 3、只保留与 token 对齐的那列。
// 系数按 ``[C, 4]`` 给出（checkpoint 的 ``conv1d.weight`` 是 ``[C, 1, 4]``）。
//
// @param x ``[s, C]`` bf16 激活。
// @param w ``[C, 4]`` fp32 抽头。
// @param out ``[s, C]`` fp32 目的地。
// @param s token 数。
// @param C 通道数。
template <typename T>
__global__ void moss_conv1d4_silu_kernel(const T* x, const float* w, float* out, int s,
                                        int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    for (int row = 0; row < s; ++row) {
        float acc = 0.f;
        for (int k = 0; k < 4; ++k) {
            const int r = row - 3 + k;
            if (r < 0) continue;
            acc += w[(int64_t)c * 4 + k] * CxScalar<T>::to_float(x[(int64_t)r * C + c]);
        }
        out[(int64_t)row * C + c] = acc * (1.f / (1.f + __expf(-acc)));
    }
}

// @brief 把 conv 输出拆成 q/k/v 并算出 ``g`` / ``beta``。
//
// 一块对应一个 (token, value 头)。头数不是 1:1 时（``nk < nv``）按官方
// ``repeat_interleave`` 的语义，value 头 ``hv`` 读 key 头 ``hv * nk / nv``。
//
// 归一化与缩放与 golden 逐项对齐：``q`` 先做 L2 归一化再乘 ``dk^-0.5``，``k`` 只做
// L2；``beta = sigmoid(b)``，``g = -exp(A_log) * softplus(a + dt_bias)``。
//
// @param act ``[s, conv_dim]`` fp32 conv 输出（q|k|v 三段拼接）。
// @param b ``[s, nv]`` 写入门投影。
// @param a ``[s, nv]`` 衰减投影。
// @param A_log ``[nv]`` fp32 对数衰减（checkpoint 原值，未取负）。
// @param dt_bias ``[nv]`` fp32。
// @param q ``[s, nv, dk]`` fp32 目的地（已归一化并缩放）。
// @param k ``[s, nv, dk]`` fp32 目的地（已归一化）。
// @param v ``[s, nv, dv]`` fp32 目的地。
// @param g ``[s, nv]`` fp32 目的地。
// @param beta ``[s, nv]`` fp32 目的地。
// @param s token 数。
// @param nk key 头数。
// @param nv value 头数。
// @param dk key 维。
// @param dv value 维。
template <typename T>
__global__ void moss_gdn_split_kernel(const float* act, const T* b, const T* a,
                                      const float* A_log, const float* dt_bias, float* q,
                                      float* k, float* v, float* g, float* beta, int s,
                                      int nk, int nv, int dk, int dv) {
    __shared__ float sh[256];
    const int hv = blockIdx.x;
    const int row = blockIdx.y;
    const int rep = nv / nk;
    const int hk = hv / rep;
    const int conv_dim = 2 * nk * dk + nv * dv;
    const float* src = act + (int64_t)row * conv_dim;
    const int nth = blockDim.x;

    // v 段直通
    for (int c = threadIdx.x; c < dv; c += nth) {
        v[((int64_t)row * nv + hv) * dv + c] = src[2 * nk * dk + hv * dv + c];
    }
    // q 段：L2 归一化 + dk^-0.5
    const float qscale = 1.f / sqrtf((float)dk);
    float acc = 0.f;
    for (int c = threadIdx.x; c < dk; c += nth) {
        const float x = src[hk * dk + c];
        acc += x * x;
    }
    const float nq = moss_block_sum(acc, sh, nth);
    __syncthreads();
    const float invq = qscale / fmaxf(sqrtf(nq), 1e-6f);
    for (int c = threadIdx.x; c < dk; c += nth) {
        q[((int64_t)row * nv + hv) * dk + c] = src[hk * dk + c] * invq;
    }
    // k 段：只做 L2 归一化
    __syncthreads();
    acc = 0.f;
    for (int c = threadIdx.x; c < dk; c += nth) {
        const float x = src[nk * dk + hk * dk + c];
        acc += x * x;
    }
    const float nk2 = moss_block_sum(acc, sh, nth);
    __syncthreads();
    const float invk = 1.f / fmaxf(sqrtf(nk2), 1e-6f);
    for (int c = threadIdx.x; c < dk; c += nth) {
        k[((int64_t)row * nv + hv) * dk + c] = src[nk * dk + hk * dk + c] * invk;
    }
    if (threadIdx.x == 0) {
        const int64_t idx = (int64_t)row * nv + hv;
        beta[idx] = 1.f / (1.f + __expf(-CxScalar<T>::to_float(b[idx])));
        const float z = CxScalar<T>::to_float(a[idx]) + dt_bias[hv];
        // softplus(z)：z > 20 时用 z 本身，避免 exp 溢出
        const float sp = z > 20.f ? z : log1pf(__expf(z));
        g[idx] = -__expf(A_log[hv]) * sp;
    }
}

// ---------------------------------------------------------------------------
// 稠密注意力（hd 任意，GQA，因果可选）
// ---------------------------------------------------------------------------

// @brief ``out[m, h] = softmax(scale * q[m,h,:] k[:,:]) v[:,:]``，bf16 入出、fp32 中间。
//
// 存在的理由：``coffin_flash_attn_bf16`` 只认 head_dim=128 且非因果，而 Qwen3.5 文本塔
// 是 head_dim=256、必须因果、序列只有几十个 token（分块那条在线 softmax 的路径在这么
// 短的序列上收益为负）。一块对应一行输出，分数留在共享内存里，softmax 精确（不是
// 在线累积），因此与 golden 的 fp32 注意力同阶。
//
// GQA 不展开：头 ``h`` 读的 kv 头是 ``h / (nh / nkv)``，省掉一次 repeat_interleave。
//
// @param q ``[s, nh, hd]`` 稠密 bf16。
// @param k ``[s, nkv, hd]`` 稠密 bf16。
// @param v ``[s, nkv, hd]`` 稠密 bf16。
// @param out ``[s, nh, hd]`` 稠密 bf16。
// @param s 序列长度。
// @param nh 查询头数。
// @param nkv kv 头数。
// @param hd 头维。
// @param scale softmax 前的缩放。
// @param causal 非零表示只允许 ``key <= row``。
template <typename T>
__global__ void moss_attn_kernel(const T* q, const T* k, const T* v, T* out, int s, int nh,
                                 int nkv, int hd, float scale, int causal) {
    __shared__ float sqs[512];
    __shared__ float scs[2048];
    __shared__ float red[256];
    const int h = blockIdx.y;
    const int m = blockIdx.x;
    const int nth = blockDim.x;
    const int hkv = h * nkv / nh;
    const int64_t qstride = (int64_t)nh * hd;
    const int64_t kstride = (int64_t)nkv * hd;
    const T* qrow = q + (int64_t)m * qstride + (int64_t)h * hd;
    for (int c = threadIdx.x; c < hd; c += nth) sqs[c] = CxScalar<T>::to_float(qrow[c]);
    __syncthreads();

    // 分数
    for (int j = threadIdx.x; j < s; j += nth) {
        if (causal && j > m) {
            scs[j] = -INFINITY;
            continue;
        }
        const T* krow = k + (int64_t)j * kstride + (int64_t)hkv * hd;
        float acc = 0.f;
        for (int c = 0; c < hd; ++c) acc += sqs[c] * CxScalar<T>::to_float(krow[c]);
        scs[j] = acc * scale;
    }
    __syncthreads();
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < s; j += nth) mx = fmaxf(mx, scs[j]);
    mx = moss_block_max(mx, red, nth);
    __syncthreads();
    float sum = 0.f;
    for (int j = threadIdx.x; j < s; j += nth) {
        scs[j] = __expf(scs[j] - mx);
        sum += scs[j];
    }
    sum = moss_block_sum(sum, red, nth);
    __syncthreads();

    // 加权求和
    const float inv = 1.f / sum;
    T* orow = out + (int64_t)m * qstride + (int64_t)h * hd;
    for (int c = threadIdx.x; c < hd; c += nth) {
        float acc = 0.f;
        for (int j = 0; j < s; ++j) {
            acc += scs[j] * CxScalar<T>::to_float(
                v[(int64_t)j * kstride + (int64_t)hkv * hd + (int64_t)c]);
        }
        orow[c] = CxScalar<T>::from_float(acc * inv);
    }
}

// ---------------------------------------------------------------------------
// VAE：卷积 / 分组归一化 / 上采样
// ---------------------------------------------------------------------------

// @brief 稠密 2D 卷积，步长 1、对称 padding，核大小 1 或 3。
//
// FLUX.2 的解码器只有这两种核：主体是 3x3 pad1，``post_quant_conv`` 与
// ``conv_shortcut`` 是 1x1。一块对应 (输出行 y, 输出通道 co)，线程沿 W 铺开：
// 权重在同一块里被 W 个线程重复读，靠 L2 命中，比先 im2col 省掉一份 9 倍激活。
//
// 权重按 checkpoint 的 ``[Cout, Cin, ks, ks]`` 原样喂进来，一次转置都不做。
//
// @param x ``[Cin, H, W]`` 源（batch 恒为 1）。
// @param w ``[Cout, Cin, ks, ks]``。
// @param bias 可空，``[Cout]``。
// @param out ``[Cout, H, W]`` 目的地。
// @param Cin 输入通道。
// @param Cout 输出通道。
// @param H 高。
// @param W 宽。
// @param ks 核大小（1 或 3）。
// @param pad 单边 padding。
template <typename T>
__global__ void moss_conv2d_kernel(const T* x, const T* w, const T* bias, T* out, int Cin,
                                   int Cout, int H, int W, int ks, int pad) {
    const int co = blockIdx.y;
    const int y = blockIdx.x;
    const int64_t plane = (int64_t)H * W;
    for (int xx = threadIdx.x; xx < W; xx += blockDim.x) {
        float acc = bias ? CxScalar<T>::to_float(bias[co]) : 0.f;
        for (int ci = 0; ci < Cin; ++ci) {
            const T* src = x + (int64_t)ci * plane;
            const T* ker = w + ((int64_t)co * Cin + ci) * ks * ks;
            for (int ky = 0; ky < ks; ++ky) {
                const int yy = y + ky - pad;
                if (yy < 0 || yy >= H) continue;
                for (int kx = 0; kx < ks; ++kx) {
                    const int x2 = xx + kx - pad;
                    if (x2 < 0 || x2 >= W) continue;
                    acc += CxScalar<T>::to_float(src[(int64_t)yy * W + x2])
                           * CxScalar<T>::to_float(ker[ky * ks + kx]);
                }
            }
        }
        out[(int64_t)co * plane + (int64_t)y * W + xx] = CxScalar<T>::from_float(acc);
    }
}

// @brief 把卷积窗口摊成行主序矩阵（im2col），fp32。
//
// 为什么单独写一条：VAE 的 3x3 卷积在 512 图上占解码的 97%（up3 的三个 Resnet 吃掉
// 3.0 s / 3.1 s），而逐输出点的直卷积在这台卡上只有 0.09 TFLOP/s。摊成矩阵之后同一个
// 卷积是一次 cublas f32 GEMM，厂商库 7.2、ixblas 18.9 TFLOP/s。
//
// 只摊一段输出行（``row0`` 起的 ``rows`` 行），调用方按显存预算分带：1024 图上整幅
// 摊开是 3.6 GiB，分带之后 ``col`` 有上界。列的顺序与权重 ``[Cout, Cin, ks, ks]``
// 摊平后的下标一致，所以 GEMM 那一侧不需要任何重排。
//
// @param x ``[Cin, H, W]`` 源。
// @param col ``[rows*W, Cin*ks*ks]`` 目的地。
// @param Cin 输入通道。
// @param H 高。
// @param W 宽。
// @param row0 这一段的第一条输出行。
// @param rows 这一段的输出行数。
// @param ks 核大小（1 或 3）。
// @param pad 单边 padding。
__global__ void moss_im2col_kernel(const float* x, float* col, int Cin, int H, int W,
                                   int row0, int rows, int ks, int pad) {
    const int K = Cin * ks * ks;
    const int64_t total = (int64_t)rows * W * K;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (int64_t)blockDim.x * gridDim.x) {
        const int kk = (int)(idx % K);
        const int64_t p = idx / K;
        const int c = (int)(p % W);
        const int r = (int)(p / W);
        const int ci = kk / (ks * ks);
        const int rem = kk % (ks * ks);
        const int ky = rem / ks;
        const int kx = rem % ks;
        const int ih = row0 + r + ky - pad;
        const int iw = c + kx - pad;
        float v = 0.f;
        if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
            v = x[((int64_t)ci * H + ih) * W + iw];
        }
        col[idx] = v;
    }
}

// @brief 分组归一化（可选后接 SiLU），无 batch 维。
//
// 每块处理一个组：先求组内 (C/groups) * H * W 个元素的均值与方差，再写回。
// ``Affine`` 参数是一维逐通道的，缩放发生在归一化之后、SiLU 之前——顺序反了
// 会把增益也过一遍 SiLU，图像整体偏暗，但不报错。
//
// @param x ``[C, H, W]`` 源。
// @param gamma ``[C]`` 缩放。
// @param beta ``[C]`` 偏移。
// @param out ``[C, H, W]`` 目的地。
// @param C 通道数。
// @param H 高。
// @param W 宽。
// @param groups 组数。
// @param eps 方差下限。
// @param silu 非零表示归一化后再过 SiLU。
template <typename T>
__global__ void moss_groupnorm_kernel(const T* x, const T* gamma, const T* beta, T* out,
                                      int C, int H, int W, int groups, float eps, int silu) {
    __shared__ float sh[256];
    const int g = blockIdx.x;
    const int per = C / groups;
    const int64_t plane = (int64_t)H * W;
    const int64_t base = (int64_t)g * per * plane;
    const int64_t count = (int64_t)per * plane;
    const int nth = blockDim.x;
    float s1 = 0.f, s2 = 0.f;
    for (int64_t i = threadIdx.x; i < count; i += nth) {
        const float v = CxScalar<T>::to_float(x[base + i]);
        s1 += v;
        s2 += v * v;
    }
    const float sum = moss_block_sum(s1, sh, nth);
    __syncthreads();
    const float sq = moss_block_sum(s2, sh, nth);
    __syncthreads();
    const float mean = sum / (float)count;
    const float var = sq / (float)count - mean * mean;
    const float inv = rsqrtf(var + eps);
    for (int64_t i = threadIdx.x; i < count; i += nth) {
        const int64_t idx = base + i;
        const int c = (int)(idx / plane);
        float v = (CxScalar<T>::to_float(x[idx]) - mean) * inv
                  * CxScalar<T>::to_float(gamma[c]) + CxScalar<T>::to_float(beta[c]);
        if (silu) v = v * (1.f / (1.f + __expf(-v)));
        out[idx] = CxScalar<T>::from_float(v);
    }
}

// @brief 最近邻 2 倍上采样。
//
// @param in ``[C, H, W]`` 源。
// @param out ``[C, 2H, 2W]`` 目的地。
// @param C 通道数。
// @param H 高。
// @param W 宽。
template <typename T>
__global__ void moss_upsample2x_kernel(const T* in, T* out, int C, int H, int W) {
    const int64_t total = (int64_t)C * 4 * H * W;
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t plane_in = (int64_t)H * W;
    const int64_t c = i / (4 * plane_in);
    const int64_t rest = i - c * 4 * plane_in;
    const int y = (int)(rest / (2 * W));
    const int x2 = (int)(rest % (2 * W));
    out[i] = in[c * plane_in + (int64_t)(y >> 1) * W + (x2 >> 1)];
}

namespace {

// @brief 逐元素类内核的公共启动参数：256 线程、按元素数铺块。
//
// @param total 元素数。
// @return 块数。
int blocks_of(int64_t total) { return (int)((total + 255) / 256); }

// @brief 检查一块连续一维数据。
//
// @param p 指针。
// @param total 元素数。
// @param what 角色名。
// @param err 错误缓冲。
// @return 合法为 0。
int need(const void* p, int64_t total, const char* what, const cx::Err& err) {
    if (!p) return cx::fail(err, "%s must be non-null", what);
    if (total <= 0) return cx::fail(err, "%s must be non-empty", what);
    return 0;
}

// @brief 把 dtype 码折成两个合法值。
//
// @param code dtype 码。
// @param what 角色名。
// @param err 错误缓冲。
// @return 合法为 0。
int need_float_code(int code, const char* what, const cx::Err& err) {
    if (code != cx::kBF16 && code != cx::kF32) {
        return cx::fail(err, "%s dtype code %d is not bf16/fp32", what, code);
    }
    return 0;
}

}  // namespace

// @brief ``out[r, c] += bias[c]``。
// @param out [rows, cols]，bf16/fp32。
// @param bias [cols]，dtype 同 out。
// @param cols 行宽。
// @param total rows * cols。
// @param code out 的 dtype 码。
extern "C" int coffin_moss_add_bias(void* out, const void* bias, int cols, long long total,
                                    int code, void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (int rc = need(out, total, "destination", e)) return rc;
    if (int rc = need(bias, cols, "bias", e)) return rc;
    if (int rc = need_float_code(code, "destination", e)) return rc;
    if (cols <= 0) return cx::fail(e, "cols must be positive");
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (code == cx::kBF16) {
        moss_add_bias_kernel<uint16_t><<<blocks_of(total), 256, 0, s>>>(
            reinterpret_cast<uint16_t*>(out), reinterpret_cast<const uint16_t*>(bias), cols,
            total);
    } else {
        moss_add_bias_kernel<float><<<blocks_of(total), 256, 0, s>>>(
            reinterpret_cast<float*>(out), reinterpret_cast<const float*>(bias), cols, total);
    }
    return cx::finish(e);
}

// @brief ``inout += add * gate[r]``；``gate`` 为空表示纯残差。
// @param inout [rows, cols]。
// @param add [rows, cols]，dtype 同 inout。
// @param gate 可空，[grows, cols] 的逐通道门。
// @param cols 行宽。
// @param total rows * cols。
// @param code inout 的 dtype 码。
// @param grows gate 的行数；1 表示整块共用一行。
extern "C" int coffin_moss_res(void* inout, const void* add, const void* gate, int cols,
                               long long total, int code, int grows, void* stream, char* err,
                               int errlen) {
    const cx::Err e{err, errlen};
    if (int rc = need(inout, total, "destination", e)) return rc;
    if (int rc = need(add, total, "addend", e)) return rc;
    if (int rc = need_float_code(code, "destination", e)) return rc;
    if (cols <= 0) return cx::fail(e, "cols must be positive");
    if (grows <= 0) return cx::fail(e, "grows must be positive, got %d", grows);
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (code == cx::kBF16) {
        moss_res_kernel<uint16_t><<<blocks_of(total), 256, 0, s>>>(
            reinterpret_cast<uint16_t*>(inout), reinterpret_cast<const uint16_t*>(add),
            reinterpret_cast<const uint16_t*>(gate), cols, total, grows);
    } else {
        moss_res_kernel<float><<<blocks_of(total), 256, 0, s>>>(
            reinterpret_cast<float*>(inout), reinterpret_cast<const float*>(add),
            reinterpret_cast<const float*>(gate), cols, total, grows);
    }
    return cx::finish(e);
}

// @brief ``out = in * (1 + scale[r]) + shift[r]``。
// @param in [rows, cols]。
// @param scale [srows, cols]，逐通道系数。
// @param shift [srows, cols]，逐通道偏置。
// @param out [rows, cols]。
// @param cols 行宽。
// @param total rows * cols。
// @param code 三者共用的 dtype 码。
// @param srows scale/shift 的行数；1 表示整块共用一行。
extern "C" int coffin_moss_modulate(const void* in, const void* scale, const void* shift,
                                    void* out, int cols, long long total, int code, int srows,
                                    void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (int rc = need(in, total, "source", e)) return rc;
    if (int rc = need(scale, cols, "scale", e)) return rc;
    if (int rc = need(shift, cols, "shift", e)) return rc;
    if (int rc = need(out, total, "destination", e)) return rc;
    if (int rc = need_float_code(code, "activation", e)) return rc;
    if (cols <= 0) return cx::fail(e, "cols must be positive");
    if (srows <= 0) return cx::fail(e, "srows must be positive, got %d", srows);
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (code == cx::kBF16) {
        moss_modulate_kernel<uint16_t><<<blocks_of(total), 256, 0, s>>>(
            reinterpret_cast<const uint16_t*>(in), reinterpret_cast<const uint16_t*>(scale),
            reinterpret_cast<const uint16_t*>(shift), reinterpret_cast<uint16_t*>(out), cols,
            total, srows);
    } else {
        moss_modulate_kernel<float><<<blocks_of(total), 256, 0, s>>>(
            reinterpret_cast<const float*>(in), reinterpret_cast<const float*>(scale),
            reinterpret_cast<const float*>(shift), reinterpret_cast<float*>(out), cols, total,
            srows);
    }
    return cx::finish(e);
}

// @brief ``out = (4 tanh(g/4) sigmoid(g)) * (25 tanh(h/25))``。
// @param hid [n] 上半。
// @param gate [n] 下半。
// @param out [n]。
// @param total 元素数。
// @param code 三者共用的 dtype 码。
extern "C" int coffin_moss_situ(const void* hid, const void* gate, void* out, long long total,
                                int code, void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (int rc = need(hid, total, "hidden", e)) return rc;
    if (int rc = need(gate, total, "gate", e)) return rc;
    if (int rc = need(out, total, "destination", e)) return rc;
    if (int rc = need_float_code(code, "activation", e)) return rc;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (code == cx::kBF16) {
        moss_situ_kernel<uint16_t><<<blocks_of(total), 256, 0, s>>>(
            reinterpret_cast<const uint16_t*>(hid), reinterpret_cast<const uint16_t*>(gate),
            reinterpret_cast<uint16_t*>(out), total);
    } else {
        moss_situ_kernel<float><<<blocks_of(total), 256, 0, s>>>(
            reinterpret_cast<const float*>(hid), reinterpret_cast<const float*>(gate),
            reinterpret_cast<float*>(out), total);
    }
    return cx::finish(e);
}

// @brief ``out = x sigmoid(x)``。
// @param in [n]。
// @param out [n]。
// @param total 元素数。
// @param code dtype 码。
extern "C" int coffin_moss_silu(const void* in, void* out, long long total, int code,
                                void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (int rc = need(in, total, "source", e)) return rc;
    if (int rc = need(out, total, "destination", e)) return rc;
    if (int rc = need_float_code(code, "activation", e)) return rc;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (code == cx::kBF16) {
        moss_silu_kernel<uint16_t><<<blocks_of(total), 256, 0, s>>>(
            reinterpret_cast<const uint16_t*>(in), reinterpret_cast<uint16_t*>(out), total);
    } else {
        moss_silu_kernel<float><<<blocks_of(total), 256, 0, s>>>(
            reinterpret_cast<const float*>(in), reinterpret_cast<float*>(out), total);
    }
    return cx::finish(e);
}

// @brief ``out = x sigmoid(gate)``。
// @param x [n]。
// @param gate [n]。
// @param out [n]。
// @param total 元素数。
// @param code dtype 码。
extern "C" int coffin_moss_sigmoid_mul(const void* x, const void* gate, void* out,
                                       long long total, int code, void* stream, char* err,
                                       int errlen) {
    const cx::Err e{err, errlen};
    if (int rc = need(x, total, "source", e)) return rc;
    if (int rc = need(gate, total, "gate", e)) return rc;
    if (int rc = need(out, total, "destination", e)) return rc;
    if (int rc = need_float_code(code, "activation", e)) return rc;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (code == cx::kBF16) {
        moss_sigmoid_mul_kernel<uint16_t><<<blocks_of(total), 256, 0, s>>>(
            reinterpret_cast<const uint16_t*>(x), reinterpret_cast<const uint16_t*>(gate),
            reinterpret_cast<uint16_t*>(out), total);
    } else {
        moss_sigmoid_mul_kernel<float><<<blocks_of(total), 256, 0, s>>>(
            reinterpret_cast<const float*>(x), reinterpret_cast<const float*>(gate),
            reinterpret_cast<float*>(out), total);
    }
    return cx::finish(e);
}

// @brief dtype 转换 / 连续拷贝。
// @param src [n]。
// @param dst [n]。
// @param total 元素数。
// @param in_code 源 dtype 码。
// @param out_code 目的地 dtype 码。
extern "C" int coffin_moss_cast(const void* src, void* dst, long long total, int in_code,
                                int out_code, void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (int rc = need(src, total, "source", e)) return rc;
    if (int rc = need(dst, total, "destination", e)) return rc;
    if (int rc = need_float_code(in_code, "source", e)) return rc;
    if (int rc = need_float_code(out_code, "destination", e)) return rc;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const int blocks = blocks_of(total);
    if (in_code == cx::kBF16 && out_code == cx::kBF16) {
        moss_cast_kernel<uint16_t, uint16_t><<<blocks, 256, 0, s>>>(
            reinterpret_cast<const uint16_t*>(src), reinterpret_cast<uint16_t*>(dst), total);
    } else if (in_code == cx::kBF16) {
        moss_cast_kernel<uint16_t, float><<<blocks, 256, 0, s>>>(
            reinterpret_cast<const uint16_t*>(src), reinterpret_cast<float*>(dst), total);
    } else if (out_code == cx::kBF16) {
        moss_cast_kernel<float, uint16_t><<<blocks, 256, 0, s>>>(
            reinterpret_cast<const float*>(src), reinterpret_cast<uint16_t*>(dst), total);
    } else {
        moss_cast_kernel<float, float><<<blocks, 256, 0, s>>>(
            reinterpret_cast<const float*>(src), reinterpret_cast<float*>(dst), total);
    }
    return cx::finish(e);
}

// @brief 二维转置：``out[cols, rows] = in[rows, cols]^T``。
// @param in [rows, cols]。
// @param out [cols, rows]。
// @param rows 源行数。
// @param cols 源列数。
// @param code dtype 码。
extern "C" int coffin_moss_transpose(const void* in, void* out, int rows, int cols, int code,
                                     void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (int rc = need(in, (long long)rows * cols, "source", e)) return rc;
    if (int rc = need(out, (long long)rows * cols, "destination", e)) return rc;
    if (int rc = need_float_code(code, "activation", e)) return rc;
    if (rows <= 0 || cols <= 0) return cx::fail(e, "rows/cols must be positive");
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const int ntx = (cols + 31) / 32, nty = (rows + 31) / 32;
    const dim3 grid((unsigned)(ntx < kTransposeGridMax ? ntx : kTransposeGridMax),
                    (unsigned)(nty < kTransposeGridMax ? nty : kTransposeGridMax));
    const dim3 block(32, 32);
    if (code == cx::kBF16) {
        moss_transpose_kernel<uint16_t><<<grid, block, 0, s>>>(
            reinterpret_cast<const uint16_t*>(in), reinterpret_cast<uint16_t*>(out), rows,
            cols);
    } else {
        moss_transpose_kernel<float><<<grid, block, 0, s>>>(
            reinterpret_cast<const float*>(in), reinterpret_cast<float*>(out), rows, cols);
    }
    return cx::finish(e);
}

// @brief 逐行 softmax（就地）。
// @param x [rows, cols]。
// @param rows 行数。
// @param cols 行宽。
// @param code dtype 码。
extern "C" int coffin_moss_softmax(void* x, int rows, int cols, int code, void* stream,
                                   char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (int rc = need(x, (long long)rows * cols, "activation", e)) return rc;
    if (int rc = need_float_code(code, "activation", e)) return rc;
    if (rows <= 0 || cols <= 0) return cx::fail(e, "rows/cols must be positive");
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (code == cx::kBF16) {
        moss_softmax_kernel<uint16_t><<<rows, 256, 0, s>>>(reinterpret_cast<uint16_t*>(x), rows,
                                                           cols);
    } else {
        moss_softmax_kernel<float><<<rows, 256, 0, s>>>(reinterpret_cast<float*>(x), rows, cols);
    }
    return cx::finish(e);
}

// @brief 词表查表。
// @param ids [s] int32。
// @param w [V, h]。
// @param out [s, h]。
// @param s token 数。
// @param h 宽度。
// @param code w/out 的 dtype 码。
extern "C" int coffin_moss_embed(const void* ids, const void* w, void* out, int s, int h,
                                 int code, void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    const int64_t total = (int64_t)s * h;
    if (int rc = need(ids, s, "token ids", e)) return rc;
    if (int rc = need(w, total, "embedding table", e)) return rc;
    if (int rc = need(out, total, "destination", e)) return rc;
    if (int rc = need_float_code(code, "embedding", e)) return rc;
    if (s <= 0 || h <= 0) return cx::fail(e, "s/h must be positive");
    const cudaStream_t s_ = reinterpret_cast<cudaStream_t>(stream);
    if (code == cx::kBF16) {
        moss_embed_kernel<uint16_t><<<blocks_of(total), 256, 0, s_>>>(
            reinterpret_cast<const int32_t*>(ids), reinterpret_cast<const uint16_t*>(w),
            reinterpret_cast<uint16_t*>(out), s, h);
    } else {
        moss_embed_kernel<float><<<blocks_of(total), 256, 0, s_>>>(
            reinterpret_cast<const int32_t*>(ids), reinterpret_cast<const float*>(w),
            reinterpret_cast<float*>(out), s, h);
    }
    return cx::finish(e);
}

// @brief 4 抽头因果 depthwise conv1d + SiLU，输出 fp32。
// @param x [s, C] bf16。
// @param w [C, 4] fp32。
// @param out [s, C] fp32。
// @param s token 数。
// @param C 通道数。
// @param code x 的 dtype 码。
extern "C" int coffin_moss_conv1d4_silu(const void* x, const void* w, void* out, int s, int C,
                                        int code, void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (int rc = need(x, (long long)s * C, "activation", e)) return rc;
    if (int rc = need(w, (long long)C * 4, "taps", e)) return rc;
    if (int rc = need(out, (long long)s * C, "destination", e)) return rc;
    if (code != cx::kBF16 && code != cx::kF32) {
        return cx::fail(e, "activation dtype code %d is not bf16/fp32", code);
    }
    if (s <= 0 || C <= 0) return cx::fail(e, "s/C must be positive");
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (code == cx::kBF16) {
        moss_conv1d4_silu_kernel<uint16_t><<<(C + 127) / 128, 128, 0, st>>>(
            reinterpret_cast<const uint16_t*>(x), reinterpret_cast<const float*>(w),
            reinterpret_cast<float*>(out), s, C);
    } else {
        moss_conv1d4_silu_kernel<float><<<(C + 127) / 128, 128, 0, st>>>(
            reinterpret_cast<const float*>(x), reinterpret_cast<const float*>(w),
            reinterpret_cast<float*>(out), s, C);
    }
    return cx::finish(e);
}

// @brief GDN 的 q/k/v 拆分与 g/beta 计算。
// @param act [s, conv_dim] fp32 conv 输出。
// @param b [s, nv]。
// @param a [s, nv]。
// @param A_log [nv] fp32。
// @param dt_bias [nv] fp32。
// @param q [s, nv, dk] fp32 目的地。
// @param k [s, nv, dk] fp32 目的地。
// @param v [s, nv, dv] fp32 目的地。
// @param g [s, nv] fp32 目的地。
// @param beta [s, nv] fp32 目的地。
// @param s token 数。
// @param nk key 头数。
// @param nv value 头数。
// @param dk key 维。
// @param dv value 维。
// @param code b/a 的 dtype 码。
extern "C" int coffin_moss_gdn_split(const void* act, const void* b, const void* a,
                                     const void* A_log, const void* dt_bias, void* q, void* k,
                                     void* v, void* g, void* beta, int s, int nk, int nv,
                                     int dk, int dv, int code, void* stream, char* err,
                                     int errlen) {
    const cx::Err e{err, errlen};
    const int conv_dim = 2 * nk * dk + nv * dv;
    if (int rc = need(act, (long long)s * conv_dim, "conv activation", e)) return rc;
    if (int rc = need(b, (long long)s * nv, "write gate", e)) return rc;
    if (int rc = need(a, (long long)s * nv, "decay gate", e)) return rc;
    if (int rc = need(A_log, nv, "A_log", e)) return rc;
    if (int rc = need(dt_bias, nv, "dt_bias", e)) return rc;
    if (int rc = need(q, (long long)s * nv * dk, "q", e)) return rc;
    if (int rc = need(k, (long long)s * nv * dk, "k", e)) return rc;
    if (int rc = need(v, (long long)s * nv * dv, "v", e)) return rc;
    if (int rc = need(g, (long long)s * nv, "g", e)) return rc;
    if (int rc = need(beta, (long long)s * nv, "beta", e)) return rc;
    if (code != cx::kBF16 && code != cx::kF32) {
        return cx::fail(e, "gate dtype code %d is not bf16/fp32", code);
    }
    if (s <= 0 || nk <= 0 || nv % nk || dk <= 0 || dv <= 0) {
        return cx::fail(e, "bad geometry s=%d nk=%d nv=%d dk=%d dv=%d", s, nk, nv, dk, dv);
    }
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const dim3 grid((unsigned)nv, (unsigned)s);
    if (code == cx::kBF16) {
        moss_gdn_split_kernel<uint16_t><<<grid, 128, 0, st>>>(
            reinterpret_cast<const float*>(act), reinterpret_cast<const uint16_t*>(b),
            reinterpret_cast<const uint16_t*>(a), reinterpret_cast<const float*>(A_log),
            reinterpret_cast<const float*>(dt_bias), reinterpret_cast<float*>(q),
            reinterpret_cast<float*>(k), reinterpret_cast<float*>(v),
            reinterpret_cast<float*>(g), reinterpret_cast<float*>(beta), s, nk, nv, dk, dv);
    } else {
        moss_gdn_split_kernel<float><<<grid, 128, 0, st>>>(
            reinterpret_cast<const float*>(act), reinterpret_cast<const float*>(b),
            reinterpret_cast<const float*>(a), reinterpret_cast<const float*>(A_log),
            reinterpret_cast<const float*>(dt_bias), reinterpret_cast<float*>(q),
            reinterpret_cast<float*>(k), reinterpret_cast<float*>(v),
            reinterpret_cast<float*>(g), reinterpret_cast<float*>(beta), s, nk, nv, dk, dv);
    }
    return cx::finish(e);
}

// @brief 稠密注意力（GQA / 因果 / head_dim 任意）。
// @param q [s, nh, hd]。
// @param k [s, nkv, hd]。
// @param v [s, nkv, hd]。
// @param out [s, nh, hd]。
// @param s 序列长。
// @param nh 查询头数。
// @param nkv kv 头数。
// @param hd 头维（<=512）。
// @param scale softmax 缩放。
// @param causal 非零表示因果。
// @param code q/k/v/out 的 dtype 码（bf16）。
extern "C" int coffin_moss_attn(const void* q, const void* k, const void* v, void* out, int s,
                                int nh, int nkv, int hd, double scale, int causal, int code,
                                void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    const int64_t qn = (int64_t)s * nh * hd;
    const int64_t kn = (int64_t)s * nkv * hd;
    if (int rc = need(q, qn, "q", e)) return rc;
    if (int rc = need(k, kn, "k", e)) return rc;
    if (int rc = need(v, kn, "v", e)) return rc;
    if (int rc = need(out, qn, "destination", e)) return rc;
    if (code != cx::kBF16) return cx::fail(e, "attention is bf16 only, got code %d", code);
    if (s <= 0 || s > 2048) return cx::fail(e, "sequence %d outside 1..2048", s);
    if (hd <= 0 || hd > 512) return cx::fail(e, "head dim %d outside 1..512", hd);
    if (nh <= 0 || nkv <= 0 || nh % nkv) {
        return cx::fail(e, "bad heads nh=%d nkv=%d", nh, nkv);
    }
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const dim3 grid((unsigned)s, (unsigned)nh);
    moss_attn_kernel<uint16_t><<<grid, 128, 0, st>>>(
        reinterpret_cast<const uint16_t*>(q), reinterpret_cast<const uint16_t*>(k),
        reinterpret_cast<const uint16_t*>(v), reinterpret_cast<uint16_t*>(out), s, nh, nkv, hd,
        (float)scale, causal);
    return cx::finish(e);
}

// @brief 稠密 2D 卷积（步长 1、核 1 或 3）。
// @param x [Cin, H, W]。
// @param w [Cout, Cin, ks, ks]。
// @param bias 可空，[Cout]。
// @param out [Cout, H, W]。
// @param Cin 输入通道。
// @param Cout 输出通道。
// @param H 高。
// @param W 宽。
// @param ks 核大小。
// @param pad 单边 padding。
// @param code dtype 码。
extern "C" int coffin_moss_conv2d(const void* x, const void* w, const void* bias, void* out,
                                  int Cin, int Cout, int H, int W, int ks, int pad, int code,
                                  void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (int rc = need(x, (long long)Cin * H * W, "activation", e)) return rc;
    if (int rc = need(w, (long long)Cout * Cin * ks * ks, "weight", e)) return rc;
    if (int rc = need(out, (long long)Cout * H * W, "destination", e)) return rc;
    if (int rc = need_float_code(code, "activation", e)) return rc;
    if (bias != nullptr && Cout <= 0) return cx::fail(e, "Cout must be positive");
    if (Cin <= 0 || Cout <= 0 || H <= 0 || W <= 0) {
        return cx::fail(e, "bad shape %d/%d/%d/%d", Cin, Cout, H, W);
    }
    if (ks != 1 && ks != 3) return cx::fail(e, "kernel size %d is not 1 or 3", ks);
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const dim3 grid((unsigned)H, (unsigned)Cout);
    const int threads = W < 128 ? W : 128;
    if (code == cx::kBF16) {
        moss_conv2d_kernel<uint16_t><<<grid, threads, 0, st>>>(
            reinterpret_cast<const uint16_t*>(x), reinterpret_cast<const uint16_t*>(w),
            reinterpret_cast<const uint16_t*>(bias), reinterpret_cast<uint16_t*>(out), Cin,
            Cout, H, W, ks, pad);
    } else {
        moss_conv2d_kernel<float><<<grid, threads, 0, st>>>(
            reinterpret_cast<const float*>(x), reinterpret_cast<const float*>(w),
            reinterpret_cast<const float*>(bias), reinterpret_cast<float*>(out), Cin, Cout, H,
            W, ks, pad);
    }
    return cx::finish(e);
}

// @brief 卷积窗口摊成矩阵（im2col），fp32。
// @param x [Cin, H, W]。
// @param col [rows*W, Cin*ks*ks]。
// @param Cin 输入通道。
// @param H 高。
// @param W 宽。
// @param row0 这一段的第一条输出行。
// @param rows 这一段的输出行数。
// @param ks 核大小。
// @param pad 单边 padding。
extern "C" int coffin_moss_im2col(const void* x, void* col, int Cin, int H, int W, int row0,
                                  int rows, int ks, int pad, void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (int rc = need(x, (long long)Cin * H * W, "activation", e)) return rc;
    if (int rc = need(col, (long long)rows * W * Cin * ks * ks, "destination", e)) return rc;
    if (Cin <= 0 || H <= 0 || W <= 0 || rows <= 0 || row0 < 0 || row0 + rows > H) {
        return cx::fail(e, "bad geometry Cin=%d H=%d W=%d row0=%d rows=%d", Cin, H, W, row0,
                        rows);
    }
    if (ks != 1 && ks != 3) return cx::fail(e, "kernel size %d is not 1 or 3", ks);
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const int64_t total = (int64_t)rows * W * Cin * ks * ks;
    moss_im2col_kernel<<<blocks_of(total), 256, 0, st>>>(
        reinterpret_cast<const float*>(x), reinterpret_cast<float*>(col), Cin, H, W, row0,
        rows, ks, pad);
    return cx::finish(e);
}

// @brief 分组归一化（可选 SiLU），无 batch 维。
// @param x [C, H, W]。
// @param gamma [C]。
// @param beta [C]。
// @param out [C, H, W]。
// @param C 通道数。
// @param H 高。
// @param W 宽。
// @param groups 组数。
// @param eps 方差下限。
// @param silu 非零表示归一化后接 SiLU。
// @param code dtype 码。
extern "C" int coffin_moss_groupnorm(const void* x, const void* gamma, const void* beta,
                                     void* out, int C, int H, int W, int groups, double eps,
                                     int silu, int code, void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    const int64_t total = (int64_t)C * H * W;
    if (int rc = need(x, total, "activation", e)) return rc;
    if (int rc = need(gamma, C, "gamma", e)) return rc;
    if (int rc = need(beta, C, "beta", e)) return rc;
    if (int rc = need(out, total, "destination", e)) return rc;
    if (int rc = need_float_code(code, "activation", e)) return rc;
    if (C <= 0 || H <= 0 || W <= 0 || groups <= 0 || C % groups) {
        return cx::fail(e, "bad geometry C=%d H=%d W=%d groups=%d", C, H, W, groups);
    }
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (code == cx::kBF16) {
        moss_groupnorm_kernel<uint16_t><<<groups, 256, 0, st>>>(
            reinterpret_cast<const uint16_t*>(x), reinterpret_cast<const uint16_t*>(gamma),
            reinterpret_cast<const uint16_t*>(beta), reinterpret_cast<uint16_t*>(out), C, H, W,
            groups, (float)eps, silu);
    } else {
        moss_groupnorm_kernel<float><<<groups, 256, 0, st>>>(
            reinterpret_cast<const float*>(x), reinterpret_cast<const float*>(gamma),
            reinterpret_cast<const float*>(beta), reinterpret_cast<float*>(out), C, H, W,
            groups, (float)eps, silu);
    }
    return cx::finish(e);
}

// @brief 最近邻 2 倍上采样。
// @param in [C, H, W]。
// @param out [C, 2H, 2W]。
// @param C 通道数。
// @param H 高。
// @param W 宽。
// @param code dtype 码。
extern "C" int coffin_moss_upsample2x(const void* in, void* out, int C, int H, int W, int code,
                                      void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    const int64_t total = (int64_t)C * 4 * H * W;
    if (int rc = need(in, (long long)C * H * W, "activation", e)) return rc;
    if (int rc = need(out, total, "destination", e)) return rc;
    if (int rc = need_float_code(code, "activation", e)) return rc;
    if (C <= 0 || H <= 0 || W <= 0) return cx::fail(e, "bad geometry");
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (code == cx::kBF16) {
        moss_upsample2x_kernel<uint16_t><<<blocks_of(total), 256, 0, st>>>(
            reinterpret_cast<const uint16_t*>(in), reinterpret_cast<uint16_t*>(out), C, H, W);
    } else {
        moss_upsample2x_kernel<float><<<blocks_of(total), 256, 0, st>>>(
            reinterpret_cast<const float*>(in), reinterpret_cast<float*>(out), C, H, W);
    }
    return cx::finish(e);
}
