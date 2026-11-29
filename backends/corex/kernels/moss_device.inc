// @file moss_device.inc
// @brief MOSS-Image 推理引擎的稠密小算子：逐元素、搬运、稠密注意力、卷积、分组归一。
//
// Module: coffin/backends/corex/kernels。被 ``abi/moss_abi.cu`` 包含，那一边带
// ``cx_tensor.h`` + ``corex_scalar.h``；本文件只写 ``__global__`` 模板。
//
// 为什么这些算子要新写：MOSS-Image 的 DiT / VAE 是「GEMM + 一堆逐元素 + 卷积」的
// 结构，``coffin/backends/corex/kernels/abi`` 里现有的族（gemm/gemv/norm/attn/delta/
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

// ---------------------------------------------------------------------------
// 归约
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// 逐元素
// ---------------------------------------------------------------------------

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

// @brief 二维转置 ``out[c, r] = in[r, c]``。
//
// VAE 的注意力要把 ``[C, H*W]`` 的空间序列翻成 ``[H*W, C]`` 才能用 nk GEMM 做
// ``q k^T``（权重在 nk 布局，激活必须是行=token）。32x32 瓦片走共享内存，避免
// 每次读都跨一行。
//
// @param in ``[rows, cols]`` 源，稠密。
// @param out ``[cols, rows]`` 目的地，稠密。
// @param rows 源行数。
// @param cols 源列数。
template <typename T>
__global__ void moss_transpose_kernel(const T* in, T* out, int rows, int cols) {
    __shared__ T tile[32][33];
    const int r0 = blockIdx.y * 32, c0 = blockIdx.x * 32;
    const int r = r0 + threadIdx.y, c = c0 + threadIdx.x;
    if (r < rows && c < cols) tile[threadIdx.y][threadIdx.x] = in[(int64_t)r * cols + c];
    __syncthreads();
    const int r2 = r0 + threadIdx.x, c2 = c0 + threadIdx.y;
    if (r2 < rows && c2 < cols) out[(int64_t)c2 * rows + r2] = tile[threadIdx.x][threadIdx.y];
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

// ---------------------------------------------------------------------------
// GDN 的头前处理
// ---------------------------------------------------------------------------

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
