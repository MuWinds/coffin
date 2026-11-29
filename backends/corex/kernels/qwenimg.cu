// @file qwenimg_abi.cu
// @brief Qwen-Image-2.1 引擎专用稠密算子的 C ABI 出口（无 torch、无 pybind）。
//
// Module: coffin/backends/corex/kernels。设备代码来自 ``qwenimg.cuh``。
//
// 与 ``moss_abi.cu`` 分开编的理由：这些算子只服务 ``models/qwenimage``，而且 VAE 那几条
// （``l2norm`` / ``avgdown`` / ``dupup`` / stride-2 conv）是 Wan 起家的 3D 卷积堆专用的，
// 混进 moss 那条会让 MOSS 的验证基线跟着重编一遍。
//
// Constraints:
//   * 每个出口的 ``argtypes`` 必须与 ``cxrt/qwenimg.py`` 逐字一致；``ctypes`` 少写一个
//     参数不会报错，只会把后面所有参数错位一格。
//   * 元素总数一律 ``long long``；``double`` 只用于标量（scale / eps），内核内部一律 fp32。
//   * 可空指针（``gamma``/``beta``/``bias``）在出口处显式说明，别靠调用方纪律。

#include "cx_tensor.h"
#include "corex_scalar.h"

#include <cstdint>

// @file qwenimg.cuh
// @brief Qwen-Image-2.1 引擎需要的、MOSS 那套没有的稠密算子（BI-V100，ivcore10）。
//
// Module: coffin/backends/corex/kernels。被 ``abi/qwenimg_abi.cu`` 包含一次。
//
// 为什么单独一条 shim：这些算子只服务 ``models/qwenimage``（DiT 的行归一/门/交错 RoPE、
// VAE 的跨通道归一/avgdown/dupup/stride-2 卷积）。混进 ``moss_abi`` 会让 MOSS 的验证
// 基线跟着重编，而且两边的舍入契约不同（见下）。
//
// Constraints:
//   * **舍入点照抄 torch 的算子链**：``bf16`` 用 ``uint16_t`` 位容器 + ``CxScalar``，
//     每个内核注释里写明「哪一步落盘」。Qwen 的 VAE 里 ``RMS_norm`` 是
//     ``normalize → 落 bf16 → × scale → 落 bf16 → × gamma``，三层舍入都算契约的一部分；
//     少一层不会报错，只会让解码出来的图整体偏色。
//   * ``qi_ln`` 的方差用「平方和 - 均值平方」在 fp32 上算，与 torch 的 Welford 不是同一
//     条路径；对 DiT 的 4096 宽激活（均值 ~0、方差 ~1）差值在 1e-6 量级，比 bf16 舍入
//     小两个数量级，可以接受。**不要**把它用到数值范围极端的张量上。
//   * VAE 侧一律按「T=1 单帧」写：``qi_avgdown``/``qi_dupup`` 的 ``t`` 维仍按公式算，
//     但调用方只会传 ``T=1``（图片特化，``CausalConv3d`` 已经把时间维折没了）。
//   * 总元素数用 ``int64_t``：VAE 在 512 上是 96 x 512 x 512。

#pragma once

#include <cstdint>

// 与 ``moss.cuh`` 同一约定：本文件只是 kernel 体，CUDA 头与 ``CxScalar`` 由
// 包含它的 ``abi/qwenimg_abi.cu`` 先引进来（``CxScalar`` 不是 CUDA 的 bf16 类型，
// 伊瓦瓦工具链的 ``cuda_bf16.h`` 也不保证在）。

namespace cx_qi {

// @brief 快速 ``exp``：整数位重构 2^n、5 阶多项式拟 2^f。
//
// 为什么不直接 ``expf``：伊瓦瓦的工具链把它编译成软件模拟，实测单次约 1000 个周期
// （softmax 一进这个函数，整条注意力就被它支配 —— 1024² 下单层 2.2 s 里九成是它）。
// 这里只用几条浮点乘加加一次整数移位，误差约 1e-7 相对，对 bf16 输出来说完全够。
//
// @param x 指数，用于 softmax 时恒 <= 0。
// @return ``e^x``。
__device__ __forceinline__ float fexp(float x) {
    if (x < -87.f) return 0.f;                         // -inf（掩码位）与深度负值一律 0
    const float z = x * 1.442695041f;                  // 换成以 2 为底
    const int n = (int)(z + (z >= 0.f ? 0.5f : -0.5f));
    const float f = z - (float)n;                      // f ∈ [-0.5, 0.5]
    float p = 1.3333132e-3f;
    p = 9.6181732e-3f + f * p;
    p = 5.5504520e-2f + f * p;
    p = 2.4022651e-1f + f * p;
    p = 6.9314718e-1f + f * p;
    p = 1.f + f * p;                                   // 2^f
    int e = n + 127;
    if (e < 1) e = 1;                                  // 钳到非正规区外
    if (e > 254) e = 254;
    return p * __int_as_float(e << 23);                // 2^n 直接由指数位拼出来
}

// @brief fp32 窄化成 bf16 位模式，就近取偶。
// @param x 待窄化的值。
// @return bf16 位模式。
__device__ __forceinline__ uint16_t f2bf(float x) {
    unsigned u = __float_as_uint(x);
    if (((u >> 23) & 0xFFu) == 0xFFu) u = (u & 0x80000000u) | 0x7F800000u;
    else u += 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
}

// @brief 块内求和。
//
// @param v 本线程的部分和。
// @param sh 共享区，长度 >= 块线程数。
// @param nth 块线程数（必须是 2 的幂）。
// @return 全块的和；只有 threadIdx.x == 0 拿到有效值。
__device__ __forceinline__ float blk_sum(float v, float* sh, int nth) {
    sh[threadIdx.x] = v;
    __syncthreads();
    for (int off = nth >> 1; off > 0; off >>= 1) {
        if (threadIdx.x < off) sh[threadIdx.x] += sh[threadIdx.x + off];
        __syncthreads();
    }
    return sh[0];
}

// 逐元素

// @brief ``out = tanh(x)``，fp32 内算、落一次。
//
// torch 的 ``tanh`` 在 bf16 张量上也是 fp32 内算再落回，所以这里同样只落一次。
//
// @param x [n]。
// @param out [n]。
// @param total 元素数。
template <typename T>
__global__ void qi_tanh_kernel(const T* __restrict__ x, T* __restrict__ out, int64_t total) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    out[i] = CxScalar<T>::from_float(tanhf(CxScalar<T>::to_float(x[i])));
}

// @brief ``out = a - b``。
//
// DiT 的「尾部门差」用它：``tanh(gate_t) - tanh(gate_0)``。
//
// @param a [n]。
// @param b [n]。
// @param out [n]。
// @param total 元素数。
template <typename T>
__global__ void qi_sub_kernel(const T* __restrict__ a, const T* __restrict__ b,
                              T* __restrict__ out, int64_t total) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    out[i] = CxScalar<T>::from_float(CxScalar<T>::to_float(a[i]) - CxScalar<T>::to_float(b[i]));
}

// @brief ``out = gelu_tanh(x)``：``0.5 x (1 + tanh(sqrt(2/pi)(x + 0.044715 x^3)))``。
//
// 系数照 ``nn.GELU(approximate="tanh")``：0.7978845608028654 / 0.044715。
// 多项式在 fp32 上按「先 x^3 再 +x」的从左到右顺序算，与 torch 的融合内核一致到
// 最后一个 bt。
//
// @param x [n]。
// @param out [n]。
// @param total 元素数。
template <typename T>
__global__ void qi_gelu_kernel(const T* __restrict__ x, T* __restrict__ out, int64_t total) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float v = CxScalar<T>::to_float(x[i]);
    const float u = 0.7978845608028654f * (v + 0.044715f * v * v * v);
    out[i] = CxScalar<T>::from_float(0.5f * v * (1.f + tanhf(u)));
}

// @brief ``out = gelu_erf(x)``：``0.5 x (1 + erf(x / sqrt 2))``。
//
// Qwen3-VL 的 vision merger 用的是 ``nn.GELU()``（默认精确 erf 版），不是
// ``approximate="tanh"``。两者在 |x|<2 内差到 1e-2 量级，换错条会把视觉条件整体
// 偏一点，且不报错——所以两条都留，按调用方选。
//
// @param x [n]。
// @param out [n]。
// @param total 元素数。
template <typename T>
__global__ void qi_gelu_erf_kernel(const T* __restrict__ x, T* __restrict__ out, int64_t total) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const float v = CxScalar<T>::to_float(x[i]);
    out[i] = CxScalar<T>::from_float(0.5f * v * (1.f + erff(v * 0.7071067811865476f)));
}

// @brief ``out = x * s``。
//
// @param x [n]。
// @param out [n]；可与 ``x`` 重合。
// @param total 元素数。
// @param s fp32 标量。
template <typename T>
__global__ void qi_scale_kernel(const T* __restrict__ x, T* __restrict__ out, int64_t total,
                                float s) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    out[i] = CxScalar<T>::from_float(s * CxScalar<T>::to_float(x[i]));
}

// 行归一（DiT 的 LayerNorm，无仿射；VAE 的图像 merger 用带仿射那种）

// @brief 逐行 LayerNorm：``out[r, c] = (x[r, c] - mean) * rsqrt(var + eps) * g[c] + b[c]``。
//
// 一个 CTA 治一行，两遍扫：先求 ``sum``/``sumsq``，再写回。``gamma``/``beta`` 可为
// 空指针（DiT 的 ``nn.LayerNorm(elementwise_affine=False)``）。
//
// @param x [rows, cols]。
// @param gamma 可空，[cols]。
// @param beta 可空，[cols]。
// @param out [rows, cols]。
// @param rows 行数。
// @param cols 行宽。
// @param eps 方差下限。
template <typename T>
__global__ void qi_ln_kernel(const T* __restrict__ x, const T* __restrict__ gamma,
                             const T* __restrict__ beta, T* __restrict__ out, int rows,
                             int cols, float eps) {
    __shared__ float sh[256];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int nth = blockDim.x;
    const int64_t base = (int64_t)r * cols;
    float s1 = 0.f, s2 = 0.f;
    for (int c = threadIdx.x; c < cols; c += nth) {
        const float v = CxScalar<T>::to_float(x[base + c]);
        s1 += v;
        s2 += v * v;
    }
    const float sum = blk_sum(s1, sh, nth);
    __syncthreads();
    const float sq = blk_sum(s2, sh, nth);
    __syncthreads();
    const float inv_n = 1.f / (float)cols;
    const float mean = sum * inv_n;
    const float var = sq * inv_n - mean * mean;
    const float inv = rsqrtf(var + eps);
    for (int c = threadIdx.x; c < cols; c += nth) {
        float v = (CxScalar<T>::to_float(x[base + c]) - mean) * inv;
        if (gamma) v *= CxScalar<T>::to_float(gamma[c]);
        if (beta) v += CxScalar<T>::to_float(beta[c]);
        out[base + c] = CxScalar<T>::from_float(v);
    }
}

// VAE：跨通道 L2 归一（Wan 的 RMS_norm）

// @brief ``out[c, p] = ((x[c, p] / ‖x[:, p]‖) * sqrt(C)) * gamma[c]``，每个 ``p`` 一列。
//
// 舍入点照 ``WanRMS_norm``：
// ``normalized = F.normalize(x.float(), dim=1).to(dtype)`` → 落一次；
// 然后 ``normalized * scale * gamma`` 在 bf16 上两次乘、各自落一次。
// ``F.normalize`` 的分母是 ``max(‖x‖, 1e-12)``。
//
// @param x [C, HW]（``[C, H, W]`` 的稠密视图）。
// @param gamma [C]。
// @param out [C, HW]。
// @param C 通道数。
// @param hw 空间元素数。
// @param scale ``sqrt(C)``。
// @param eps 分母下限（1e-12）。
// 调用方另接 SiLU（``moss.silu``），本内核只管归一化那一段——SiLU 在模块里是单独的
// 一次算子，合进来会少一层 bf16 舍入。
template <typename T>
__global__ void qi_l2norm_kernel(const T* __restrict__ x, const T* __restrict__ gamma,
                                 T* __restrict__ out, int C, int64_t hw, float scale,
                                 float eps) {
    const int64_t p = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= hw) return;
    float s = 0.f;
    for (int c = 0; c < C; ++c) {
        const float v = CxScalar<T>::to_float(x[(int64_t)c * hw + p]);
        s += v * v;
    }
    const float nrm = fmaxf(sqrtf(s), eps);
    for (int c = 0; c < C; ++c) {
        const float v = CxScalar<T>::to_float(x[(int64_t)c * hw + p]);
        const T n = CxScalar<T>::from_float(v / nrm);
        const T t1 = CxScalar<T>::from_float(CxScalar<T>::to_float(n) * scale);
        out[(int64_t)c * hw + p] =
            CxScalar<T>::from_float(CxScalar<T>::to_float(t1) * CxScalar<T>::to_float(gamma[c]));
    }
}

// VAE：AvgDown3D / DupUp3D（图片特化，T 维按公式算但调用方只给 1 帧）

// @brief AvgDown3D：前补零帧 → pixel-unshuffle → 按 ``group_size`` 求均值。
//
// 通道顺序严格照参考实现：``view(C, T/ft, ft, H/fs, fs, W/fs, fs)`` 之后
// ``permute`` 成 ``(C, ft, fs, fs, ...)`` 再摊平，所以扁平通道号是
// ``c * factor + ((t_i * fs + h_i) * fs + w_i)``，分组是**这个扁平序**上的连续
// ``group_size`` 个——会跨 ``c``，别按「通道连续」去凑。
//
// @param x [C, T, H, W]。
// @param out [C_out, T_out, H/fs, W/fs]。
// @param C 输入通道。
// @param T 输入帧数。
// @param H 输入高。
// @param W 输入宽。
// @param ft 时间因子。
// @param fs 空间因子。
// @param co 输出通道（``C*ft*fs*fs/group``）。
// @param group ``group_size``。
// @param pad_t 前补的零帧数（``(ft - T % ft) % ft``）。
template <typename T>
__global__ void qi_avgdown_kernel(const T* __restrict__ x, T* __restrict__ out, int C, int nt,
                                  int H, int W, int ft, int fs, int co, int group, int pad_t) {
    const int factor = ft * fs * fs;
    const int H2 = H / fs;
    const int W2 = W / fs;
    const int T2 = (nt + pad_t) / ft;
    const int64_t total = (int64_t)co * T2 * H2 * W2;
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t pl = (int64_t)H2 * W2;
    const int oc = (int)(i / ((int64_t)T2 * pl));
    const int64_t rest = i - (int64_t)oc * T2 * pl;
    const int t2 = (int)(rest / pl);
    const int y = (int)((rest % pl) / W2);
    const int xx = (int)((rest % pl) % W2);
    const int64_t ipl = (int64_t)H * W;

    float acc = 0.f;
    for (int k = 0; k < group; ++k) {
        const int64_t f = (int64_t)oc * group + k;
        const int wi = (int)(f % fs);
        const int hi = (int)((f / fs) % fs);
        const int ti = (int)((f / (fs * fs)) % ft);
        const int c = (int)(f / factor);
        const int ts = t2 * ft + ti - pad_t;
        if (c >= C || ts < 0 || ts >= nt) continue;  // 补出来的零帧按「加 0」处理
        const int ys = y * fs + hi;
        const int xs = xx * fs + wi;
        acc += CxScalar<T>::to_float(x[(int64_t)c * nt * ipl + (int64_t)ts * ipl
                                      + (int64_t)ys * W + xs]);
    }
    out[i] = CxScalar<T>::from_float(acc / (float)group);
}

// @brief DupUp3D：``repeat_interleave`` → pixel-shuffle；``first_chunk`` 只留后 ``ft-1`` 帧。
//
// 与 AvgDown3D 互逆的通道序：扩张后的扁平通道号 ``e = c_in * repeats + r``，
// 再按 ``(C_out, ft, fs, fs)`` 分解。
//
// @param x [C_in, T, H, W]。
// @param out [C_out, T*ft - skip, H*fs, W*fs]。
// @param ci 输入通道。
// @param T 输入帧数。
// @param H 输入高。
// @param W 输入宽。
// @param ft 时间因子。
// @param fs 空间因子。
// @param co 输出通道。
// @param repeats ``out*factor/in``。
// @param skip 跳过开头几帧（``first_chunk`` 时是 ``ft-1``，否则 0）。
template <typename T>
__global__ void qi_dupup_kernel(T* __restrict__ out, const T* __restrict__ x, int ci, int nt,
                                int H, int W, int ft, int fs, int co, int repeats, int skip) {
    const int factor = ft * fs * fs;
    const int Ho = H * fs;
    const int Wo = W * fs;
    const int To = nt * ft - skip;
    const int64_t total = (int64_t)co * To * Ho * Wo;
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t pl = (int64_t)Ho * Wo;
    const int oc = (int)(i / ((int64_t)To * pl));
    const int64_t rest = i - (int64_t)oc * To * pl;
    const int to = (int)(rest / pl);
    const int y = (int)((rest % pl) / Wo);
    const int xx = (int)((rest % pl) % Wo);
    const int tg = to + skip;          // 在 T*ft 帧里的全局帧号
    const int ys = y / fs;
    const int xs = xx / fs;
    const int yi = y - ys * fs;
    const int xi = xx - xs * fs;
    const int ti = tg % ft;
    const int ts = tg / ft;
    // out 通道 oc ← 扁平通道 e = oc*factor + ti*fs*fs + yi*fs + xi → 反推输入通道。
    const int e = oc * factor + (ti * fs + yi) * fs + xi;
    const int cin = e / repeats;
    const int64_t ipl = (int64_t)H * W;
    out[i] = (cin < ci && ts < nt) ? x[(int64_t)cin * nt * ipl + (int64_t)ts * ipl
                                     + (int64_t)ys * W + xs]
                                 : CxScalar<T>::from_float(0.f);
}

// VAE：stride-2 / 非对称 padding 的 3x3 卷积（downsample 专用）

// @brief ``ZeroPad2d((0,1,0,1))`` + ``Conv2d(ks, stride)``：只补右/下，无 bias 也可。
//
// 与 ``moss_conv2d`` 的差别只有三点：stride、右/下各多补一行的边界判定、输出尺寸
// ``(H + 1 - ks) / stride + 1``。padding 不是对称的，所以不能拿 ``pad`` 参数糊过去。
//
// @param x [Cin, H, W]。
// @param w [Cout, Cin, ks, ks]。
// @param bias 可空，[Cout]。
// @param out [Cout, Ho, Wo]。
// @param Cin 输入通道。
// @param Cout 输出通道。
// @param H 输入高。
// @param W 输入宽。
// @param ks 核大小（3）。
// @param stride 步长（2）。
template <typename T>
__global__ void qi_conv2d_ds_kernel(const T* __restrict__ x, const T* __restrict__ w,
                                    const T* __restrict__ bias, T* __restrict__ out, int Cin,
                                    int Cout, int H, int W, int ks, int stride) {
    const int Ho = (H + 1 - ks) / stride + 1;
    const int Wo = (W + 1 - ks) / stride + 1;
    const int y = blockIdx.x;
    const int oc = blockIdx.y;
    const int64_t ipl = (int64_t)H * W;
    for (int xx = threadIdx.x; xx < Wo; xx += blockDim.x) {
        float acc = bias ? CxScalar<T>::to_float(bias[oc]) : 0.f;
        for (int ic = 0; ic < Cin; ++ic) {
            for (int ky = 0; ky < ks; ++ky) {
                const int ys = y * stride + ky;
                if (ys >= H) continue;
                for (int kx = 0; kx < ks; ++kx) {
                    const int xs = xx * stride + kx;
                    if (xs >= W) continue;
                    acc += CxScalar<T>::to_float(x[(int64_t)ic * ipl + (int64_t)ys * W + xs])
                           * CxScalar<T>::to_float(w[((int64_t)oc * Cin + ic) * ks * ks
                                                     + ky * ks + kx]);
                }
            }
        }
        out[(int64_t)oc * (int64_t)Ho * Wo + (int64_t)y * Wo + xx] =
            CxScalar<T>::from_float(acc);
    }
}

// @brief 3x3 pad1 的分块卷积：输入行/权重进共享内存，一块算 8 输出通道 × 128 列。
//
// ``moss_conv2d`` 是「一块 = 一行 × 一个输出通道，线程沿 W」，每做一次 FMA 都要从
// 显存读一个 x、从 L2 读一个 w，实测只有 ~1 TFLOP/s，而 VAE 解码的 37.5 s 里九成
// 是这种 3x3 卷积。这里改成：一块管 8 个输出通道和 128 个输出列，输入 3 行×16 通道
// 和 8×16×9 个权重先载进共享区，一个 x 值被 8 个累加器复用，权重复用 128 次。
//
// 累加全在 fp32 上（和参考实现的 conv 精度一致，不动 bf16），只是把访存搬到了片上。
//
// @param x ``[Cin, H, W]``。
// @param w ``[Cout, Cin, 3, 3]``。
// @param bias 可空，``[Cout]``。
// @param out ``[Cout, H, W]``。
// @param Cin 输入通道。
// @param Cout 输出通道。
// @param H 高。
// @param W 宽。
template <typename T>
__global__ void qi_conv3x3_tiled_kernel(const T* __restrict__ x, const T* __restrict__ w,
                                        const T* __restrict__ bias, T* __restrict__ out,
                                        int Cin, int Cout, int H, int W) {
    const int COB = 8;      // 一块的输出通道数
    const int COLB = 128;   // 一块的输出列数
    const int KT = 16;      // 一次载入的输入通道数
    __shared__ float xs[KT * 3][COLB + 2];
    __shared__ float ws[COB * KT * 9];
    const int col0 = blockIdx.x * COLB;
    const int y = blockIdx.y;
    const int co0 = blockIdx.z * COB;
    const int tid = threadIdx.x;
    const int64_t plane = (int64_t)H * W;
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;
    float acc4 = 0.f, acc5 = 0.f, acc6 = 0.f, acc7 = 0.f;
    for (int c0 = 0; c0 < Cin; c0 += KT) {
        const int kn = Cin - c0 < KT ? Cin - c0 : KT;
        const int nxs = kn * 3 * (COLB + 2);
        for (int idx = tid; idx < nxs; idx += blockDim.x) {
            const int dx = idx % (COLB + 2);
            const int r = idx / (COLB + 2);
            const int ky = r - (r / 3) * 3;
            const int ci = r / 3;
            const int yy = y + ky - 1;
            const int xx = col0 + dx - 1;
            float v = 0.f;
            if (yy >= 0 && yy < H && xx >= 0 && xx < W) {
                v = CxScalar<T>::to_float(
                    x[(int64_t)(c0 + ci) * plane + (int64_t)yy * W + xx]);
            }
            xs[r][dx] = v;
        }
        const int nws = COB * kn * 9;
        for (int idx = tid; idx < nws; idx += blockDim.x) {
            const int k = idx - (idx / 9) * 9;
            const int r = idx / 9;
            const int ci = r - (r / kn) * kn;   // 末块 kn < KT，这里必须按 kn 分解
            const int co = r / kn;
            const int g = co0 + co;
            float v = 0.f;
            if (g < Cout) {
                v = CxScalar<T>::to_float(w[((int64_t)g * Cin + (c0 + ci)) * 9 + k]);
            }
            ws[(co * kn + ci) * 9 + k] = v;
        }
        __syncthreads();
        for (int ci = 0; ci < kn; ++ci) {
            for (int ky = 0; ky < 3; ++ky) {
                const float x0 = xs[ci * 3 + ky][tid];
                const float x1 = xs[ci * 3 + ky][tid + 1];
                const float x2 = xs[ci * 3 + ky][tid + 2];
                const int wb = (ci * 3 + ky) * 3;
                acc0 += x0 * ws[wb] + x1 * ws[wb + 1] + x2 * ws[wb + 2];
                acc1 += x0 * ws[kn * 9 + wb] + x1 * ws[kn * 9 + wb + 1] + x2 * ws[kn * 9 + wb + 2];
                acc2 += x0 * ws[2 * kn * 9 + wb] + x1 * ws[2 * kn * 9 + wb + 1] + x2 * ws[2 * kn * 9 + wb + 2];
                acc3 += x0 * ws[3 * kn * 9 + wb] + x1 * ws[3 * kn * 9 + wb + 1] + x2 * ws[3 * kn * 9 + wb + 2];
                acc4 += x0 * ws[4 * kn * 9 + wb] + x1 * ws[4 * kn * 9 + wb + 1] + x2 * ws[4 * kn * 9 + wb + 2];
                acc5 += x0 * ws[5 * kn * 9 + wb] + x1 * ws[5 * kn * 9 + wb + 1] + x2 * ws[5 * kn * 9 + wb + 2];
                acc6 += x0 * ws[6 * kn * 9 + wb] + x1 * ws[6 * kn * 9 + wb + 1] + x2 * ws[6 * kn * 9 + wb + 2];
                acc7 += x0 * ws[7 * kn * 9 + wb] + x1 * ws[7 * kn * 9 + wb + 1] + x2 * ws[7 * kn * 9 + wb + 2];
            }
        }
        __syncthreads();
    }
    const int xx = col0 + tid;
    if (xx >= W) return;
    float a[8] = {acc0, acc1, acc2, acc3, acc4, acc5, acc6, acc7};
    for (int co = 0; co < COB; ++co) {
        const int g = co0 + co;
        if (g >= Cout) break;
        const float b = bias ? CxScalar<T>::to_float(bias[g]) : 0.f;
        out[(int64_t)g * plane + (int64_t)y * W + xx] = CxScalar<T>::from_float(a[co] + b);
    }
}

// @brief im2col（转置式）：把 x 第 ``k=ky*3+kx`` 个偏移版本写进 ``A`` 的第 k 个列块。
//
// ``A[t, k*Cin + ci] = x[ci, off+t 的 (ky,kx) 邻居]``，出界补 0。读沿 t 合并
// （x 行内连续），写沿 ci 合并（列块内连续），中间用 32×33 共享块转置一次。
// 出 K = 9*Cin 的 ``[rows, K]`` 之后，3×3 卷积就退化成一次 GEMM。
//
// @param x ``[Cin, H, W]``。
// @param a ``[rows, 9*Cin]`` 目的地。
// @param Cin 输入通道。
// @param H 高。
// @param W 宽。
// @param off 本段第一个 token 的全局下标。
// @param rows 本段 token 数。
template <typename T>
__global__ void qi_im2col9_kernel(const T* __restrict__ x, T* __restrict__ a, int Cin, int H,
                                  int W, int off, int rows) {
    __shared__ float st[32][33];
    const int k = blockIdx.z;
    const int ky = k / 3;
    const int kx = k - ky * 3;
    const int t0 = blockIdx.x * 32;
    const int c0 = blockIdx.y * 32;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int64_t plane = (int64_t)H * W;
    for (int j = 0; j < 4; ++j) {
        const int ci = c0 + ty + j * 8;
        const int t = t0 + tx;
        float v = 0.f;
        if (ci < Cin && t < rows) {
            const int idx = off + t;
            const int yy = idx / W;
            const int xx = idx - yy * W;
            const int sy = yy + ky - 1;
            const int sx = xx + kx - 1;
            if (idx < H * W && sy >= 0 && sy < H && sx >= 0 && sx < W) {
                v = CxScalar<T>::to_float(x[(int64_t)ci * plane + (int64_t)sy * W + sx]);
            }
        }
        st[ty + j * 8][tx] = v;
    }
    __syncthreads();
    for (int j = 0; j < 4; ++j) {
        const int ci = c0 + tx;
        const int t = t0 + ty + j * 8;
        if (ci < Cin && t < rows) {
            a[(int64_t)t * (9 * Cin) + (int64_t)k * Cin + ci] =
                CxScalar<T>::from_float(st[tx][ty + j * 8]);
        }
    }
}

// @brief 3×3 权重重排：``[Cout, Cin, 3, 3]`` → ``[Cout, 9*Cin]``（``w9[co, k*Cin+ci]``）。
//
// 只做一次（首次用到时），之后每个 conv 就是 ``w9 @ A^T``。
template <typename T>
__global__ void qi_w9_kernel(const T* __restrict__ w, T* __restrict__ w9, int Cin, int Cout) {
    const int64_t n = (int64_t)Cout * Cin * 9;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
        const int k = (int)(i - (i / 9) * 9);
        const int64_t r = i / 9;
        const int ci = (int)(r - (r / Cin) * Cin);
        const int co = (int)(r / Cin);
        w9[(int64_t)co * 9 * Cin + (int64_t)k * Cin + ci] = w[i];
    }
}

// @brief 把 ``[Cout, rows]`` 的 GEMM 结果连同 bias 写进 ``[Cout, HW]`` 的第 ``off`` 列。
//
// GEMM 的输出天然是「每行一段连续」，而 ``out`` 的每行跨 ``HW``，所以要显式按
// 行拷进去——顺手在这里加 bias，省一次 kernel。
template <typename T>
__global__ void qi_blit_cols_kernel(const T* __restrict__ src, const T* __restrict__ bias,
                                    T* __restrict__ dst, int Cout, int ld, int rows, int off,
                                    int HW) {
    const int64_t n = (int64_t)Cout * rows;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
        const int co = (int)(i / rows);
        const int t = (int)(i - (int64_t)co * rows);
        float v = CxScalar<T>::to_float(src[(int64_t)co * ld + t]);
        if (bias) v += CxScalar<T>::to_float(bias[co]);
        dst[(int64_t)co * HW + off + t] = CxScalar<T>::from_float(v);
    }
}

// DiT：交错配对 RoPE

// @brief 交错配对 RoPE：``(x[2p], x[2p+1])`` 按角度 ``θ_p`` 旋转，复数乘法在 fp32 上做。
//
// Qwen-Image-2.1 的 DiT 走 ``apply_rotary_emb_qwen(use_real=False)``，也就是
// ``view_as_complex(x.float().reshape(..., -1, 2))`` 的**交错**配对；本仓
// ``attn.rope_apply`` 是 ``rotate_half`` 的**半分配对**，两者差一个通道置换，
// 所以这里单独一条。fp32 内算、落一次（参考实现也是 ``x_out.type_as(x)`` 一次）。
//
// @param q [M, nh, hd]。
// @param k [M, nkv, hd]。
// @param cos [M, rot/2] fp32。
// @param sin [M, rot/2] fp32。
// @param qo [M, nh, hd]。
// @param ko [M, nkv, hd]。
// @param nh 查询头数。
// @param nkv kv 头数。
// @param hd 头维。
// @param rot 旋转通道数（hd）。
template <typename T>
__global__ void qi_rope_int_kernel(const T* __restrict__ q, const T* __restrict__ k,
                                   const float* __restrict__ cos, const float* __restrict__ sin,
                                   T* __restrict__ qo, T* __restrict__ ko, int nh, int nkv,
                                   int hd, int rot) {
    const int half = rot >> 1;
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= half) return;
    const int m = blockIdx.y;
    const bool is_k = blockIdx.z != 0;
    const T* src = is_k ? k : q;
    T* dst = is_k ? ko : qo;
    const int heads = is_k ? nkv : nh;
    const float c = cos[(int64_t)m * half + p];
    const float s = sin[(int64_t)m * half + p];
    for (int h = 0; h < heads; ++h) {
        const int64_t base = ((int64_t)m * heads + h) * hd + 2 * (int64_t)p;
        const float x0 = CxScalar<T>::to_float(src[base]);
        const float x1 = CxScalar<T>::to_float(src[base + 1]);
        dst[base] = CxScalar<T>::from_float(x0 * c - x1 * s);
        dst[base + 1] = CxScalar<T>::from_float(x1 * c + x0 * s);
    }
}

// @brief 分块 flash 版本：一个 CTA = 一个头 + ``WARPS`` 个连续 query 行（每 warp 一行）。
//
// 朴素版（下面那个 kernel）一个 CTA 只治一行，K 的每个元素都要为每一行重新从全局读一次，
// 而且读法不合并：lane ``j`` 连续读 K[j][0..hd) —— 相邻 lane 的地址差 ``nh*hd*2`` 字节，
// 每 32B 扇区只用到 2B，带宽掉到理论值的 1/16。1024² 时 J≈4200，实测单层 5.8 s。
//
// 这里把 K/V 按 32 键一块合并载入共享区，**一块被 CTA 里全部 ``WARPS`` 行复用**；
// 算分与 ``P·V`` 都从共享区读；行内归约走共享区而不用 ``__shfl_*``（Iluvatar 上不保证有）。
// 复用倍数是这条 kernel 的全部意义：每块只读一次全局，算术强度 ∝ ``WARPS``。
//
// 每 warp 的寄存器：``acc[DPL]``（本 lane 负责的 ``HD/32`` 维）与 ``m``/``l``（online softmax，
// 放共享区 ``red``）。
//
// @param q [J, nh, hd]。
// @param k [J, nh, hd]。
// @param v [J, nh, hd]。
// @param bound [J]、qcausal [J] 同朴素版。
// @param out [J, nh, hd]。
template <typename T, int WARPS, int HD>
__global__ void qi_blk_attn_flash_kernel(const T* __restrict__ q, const T* __restrict__ k,
                                         const T* __restrict__ v, const int* __restrict__ bound,
                                         const int* __restrict__ qcausal, T* __restrict__ out,
                                         int J, int nh, int hd, float scale) {
    constexpr int KT = 32;                      // 一块 32 个键 = 一个 warp 的 lane 数
    constexpr int DPL = HD / 32;                // 每 lane 负责的维数
    constexpr int P = HD + 1;                   // 共享区行跨距多一格，避开同 bank
    const int h = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int i = blockIdx.y * WARPS + warp;

    extern __shared__ unsigned char smb[];
    T* kt = reinterpret_cast<T*>(smb);          // [KT][P]，存原 dtype（省一半共享区）
    T* vt = kt + KT * P;                        // [KT][P]
    float* qs = reinterpret_cast<float*>(vt + KT * P);   // [WARPS][HD]
    float* pj = qs + WARPS * HD;                // [WARPS][KT] 概率
    float* red = pj + WARPS * KT;               // [WARPS][4]：m, l, corr

    // 本行 q 落共享区（行外的 warp 填 0，仍参与后面的 CTA 级同步）。
    for (int d = threadIdx.x; d < WARPS * HD; d += blockDim.x) qs[d] = 0.f;
    if (lane == 0) {
        red[warp * 4 + 0] = -INFINITY;          // m
        red[warp * 4 + 1] = 0.f;                // l
        red[warp * 4 + 2] = 0.f;                // corr
    }
    __syncthreads();
    if (i < J) {
        const int64_t qb = ((int64_t)i * nh + h) * HD;
        for (int d = 0; d < DPL; ++d)
            qs[warp * HD + lane * DPL + d] = CxScalar<T>::to_float(q[qb + lane * DPL + d]);
    }
    __syncthreads();

    int lim = J;
    if (i < J) {
        lim = bound[i];
        if (qcausal[i] && i + 1 < lim) lim = i + 1;
        if (lim > J) lim = J;
    } else {
        lim = 0;
    }

    float acc[DPL];
    for (int d = 0; d < DPL; ++d) acc[d] = 0.f;

    // 注意：分块的循环上界必须**整块一致**——同一 CTA 的 WARPS 行 lim 各不相同，如果各自
    // 按 lim 截断，`__syncthreads()` 的次数就会不一样，直接挂死。所以统一走到 J，
    // 超出本行 lim 的那些块只做同步不做计算（`act=false`）。
    for (int j0 = 0; j0 < J; j0 += KT) {
        const bool act = (j0 < lim);
        const int nk = act ? ((lim - j0 < KT) ? (lim - j0) : KT) : 0;
        // 载入也必须**整块一致**（除最后一块按 J 截断）：K/V 的一块由全体线程按元素
        // 平摊（块内 ``j0+jj`` 是共享的，不是每行各自一份），消费端再用各自的 nk 屏蔽。
        const int nl = (J - j0 < KT) ? (J - j0) : KT;
        for (int idx = threadIdx.x; idx < nl * HD; idx += blockDim.x) {
            const int jj = idx / HD;
            const int d = idx - jj * HD;
            const int64_t kb = ((int64_t)(j0 + jj) * nh + h) * HD;
            kt[jj * P + d] = k[kb + d];
            vt[jj * P + d] = v[kb + d];
        }
        __syncthreads();

        // 分数：lane 自己拿一个键，沿 d 串（共享区里 q 是广播读，不冲突）。四条累加链
        // 打断串行依赖（单链 128 次 FMA 的延迟会把这一段的吞吐压到峰值的几分之几）。
        float s = -INFINITY;
        if (act && lane < nk) {
            const float* qr = qs + warp * HD;
            const T* kr = kt + lane * P;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            for (int d = 0; d < HD; d += 4) {
                a0 += qr[d] * CxScalar<T>::to_float(kr[d]);
                a1 += qr[d + 1] * CxScalar<T>::to_float(kr[d + 1]);
                a2 += qr[d + 2] * CxScalar<T>::to_float(kr[d + 2]);
                a3 += qr[d + 3] * CxScalar<T>::to_float(kr[d + 3]);
            }
            s = ((a0 + a1) + (a2 + a3)) * scale;
        }
        pj[warp * KT + lane] = s;
        __syncwarp();

        if (lane == 0 && act) {
            float tmax = -INFINITY;
            for (int jj = 0; jj < KT; ++jj) tmax = fmaxf(tmax, pj[warp * KT + jj]);
            float m_old = red[warp * 4 + 0];
            float m_new = fmaxf(m_old, tmax);
            float corr = (m_old == -INFINITY) ? 0.f : fexp(m_old - m_new);
            float sum = 0.f;
            for (int jj = 0; jj < KT; ++jj) {
                const float e = fexp(pj[warp * KT + jj] - m_new);
                pj[warp * KT + jj] = e;
                sum += e;
            }
            red[warp * 4 + 0] = m_new;
            red[warp * 4 + 1] = red[warp * 4 + 1] * corr + sum;
            red[warp * 4 + 2] = corr;
        }
        __syncwarp();

        if (act) {
            const float corr = red[warp * 4 + 2];
            for (int d = 0; d < DPL; ++d) acc[d] *= corr;
            for (int jj = 0; jj < KT; ++jj) {
                const float p = pj[warp * KT + jj];
                if (p == 0.f) continue;
                const T* vr = vt + jj * P + lane * DPL;
                for (int d = 0; d < DPL; ++d)
                    acc[d] += p * CxScalar<T>::to_float(vr[d]);
            }
        }
        __syncthreads();
    }

    if (i < J) {
        const int64_t qb = ((int64_t)i * nh + h) * HD;
        const float l = red[warp * 4 + 1];
        const float inv = (l > 0.f) ? (1.f / l) : 0.f;
        for (int d = 0; d < DPL; ++d)
            out[qb + lane * DPL + d] = CxScalar<T>::from_float(acc[d] * inv);
    }
}

// DiT：段内因果 + 块上界的稠密注意力

// @brief 每行一个 ``bound``、一个 ``causal`` 的注意力：一个 CTA 治 (行, 头)。
//
// 可见性：
//   * ``j < bound[i]``——文本行只看自己那一段，条件图行只看「本段之前的文本 + 自己这块」，
//     目标行看全序列（plan 里直接给 ``seq``）。
//   * ``qcausal[i]`` 非零时再夹到 ``j <= i``——只有文本 token 段内是因果的；条件图块内
//     双向（块内互看是 Qwen-Image 的既有语义），目标段整段双向。
//
// 数值路径照 torch SDPA（bf16 输入）：``Q·K`` 在 fp32 上累加、softmax 在 fp32 上做、
// ``P·V`` 也在 fp32 累加，只在写回时落一次 bf16。``-inf`` 掩码靠「大于等于 lim 直接记
// -INFINITY」表达，与加性掩码等价。
//
// 一个 CTA 只做一行一头是朴素做法（``J <= 400`` 量级时够用）：先算整行的分数落共享区，
// 再单线程求 max/sumexp，最后按输出维并行累加。等 bench 有数字再谈分块。
//
// @param q [J, nh, hd]。
// @param k [J, nh, hd]。
// @param v [J, nh, hd]。
// @param bound [J] int32，每行可见的 key 上界（不含）。
// @param qcausal [J] int32，非零表示该行段内因果。
// @param out [J, nh, hd]。
// @param J 序列长度。
// @param nh 头数。
// @param hd 头维。
// @param scale 分数缩放（``hd ** -0.5``）。
template <typename T>
__global__ void qi_blk_attn_kernel(const T* __restrict__ q, const T* __restrict__ k,
                                   const T* __restrict__ v, const int* __restrict__ bound,
                                   const int* __restrict__ qcausal, T* __restrict__ out, int J,
                                   int nh, int hd, float scale) {
    const int h = blockIdx.x;
    const int i = blockIdx.y;
    const int t = threadIdx.x;
    const int nth = blockDim.x;

    // 共享区布局：q 行 [hd] | 分数 [J] | 1/sum [1]。
    extern __shared__ float sm[];
    float* qs = sm;
    float* sc = sm + hd;
    float* pinv = sm + hd + J;

    const int64_t qb = ((int64_t)i * nh + h) * hd;
    for (int d = t; d < hd; d += nth) qs[d] = CxScalar<T>::to_float(q[qb + d]);
    __syncthreads();

    int lim = bound[i];
    if (qcausal[i] && i + 1 < lim) lim = i + 1;
    if (lim > J) lim = J;

    for (int j = t; j < J; j += nth) {
        float s = -INFINITY;
        if (j < lim) {
            const int64_t kb = ((int64_t)j * nh + h) * hd;
            float acc = 0.f;
            for (int d = 0; d < hd; ++d) acc += qs[d] * CxScalar<T>::to_float(k[kb + d]);
            s = acc * scale;
        }
        sc[j] = s;
    }
    __syncthreads();

    if (t == 0) {
        float mx = -INFINITY;
        for (int j = 0; j < lim; ++j) mx = fmaxf(mx, sc[j]);
        float sum = 0.f;
        for (int j = 0; j < lim; ++j) {
            const float e = fexp(sc[j] - mx);
            sc[j] = e;
            sum += e;
        }
        *pinv = (sum > 0.f) ? (1.f / sum) : 0.f;
    }
    __syncthreads();

    const float inv = *pinv;
    for (int d = t; d < hd; d += nth) {
        float acc = 0.f;
        for (int j = 0; j < lim; ++j) {
            acc += sc[j] * CxScalar<T>::to_float(v[((int64_t)j * nh + h) * hd + d]);
        }
        out[qb + d] = CxScalar<T>::from_float(acc * inv);
    }
}

// DiT：注意力改成 GEMM 分块时用的头重排 / 掩码

// @brief 头重排：``[J, nh, hd] → [nh, J, hd]``。
//
// 为什么需要：分块 GEMM 版的注意力要按头取整行（``[J, hd]`` 连续），而 DiT 的张量是
// token 主序；先重排一次，后面每个头都是一块连续行，GEMM 直接吃。
//
// @param x [J, nh, hd]。
// @param out [nh, J, hd]。
// @param J 序列长度。
// @param nh 头数。
// @param hd 头维。
template <typename T>
__global__ void qi_split_heads_kernel(const T* __restrict__ x, T* __restrict__ out, int J,
                                      int nh, int hd) {
    const int64_t total = (int64_t)J * nh * hd;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        const int d = (int)(i % hd);
        const int h = (int)((i / hd) % nh);
        const int64_t j = i / ((int64_t)hd * nh);
        out[(h * (int64_t)J + j) * hd + d] = x[i];
    }
}

// @brief 头重排的逆：``[nh, J, hd] → [J, nh, hd]``。
//
// @param x [nh, J, hd]。
// @param out [J, nh, hd]。
// @param J 序列长度。
// @param nh 头数。
// @param hd 头维。
template <typename T>
__global__ void qi_merge_heads_kernel(const T* __restrict__ x, T* __restrict__ out, int J,
                                      int nh, int hd) {
    const int64_t total = (int64_t)J * nh * hd;
    const int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
        const int d = (int)(i % hd);
        const int h = (int)((i / hd) % nh);
        const int64_t j = i / ((int64_t)hd * nh);
        out[i] = x[(h * (int64_t)J + j) * hd + d];
    }
}

// @brief 分数掩码 + 缩放：``j < lim`` 保留并乘 ``scale``，否则写 ``-inf``。
//
// 语义与 ``qi_blk_attn_*`` 完全一致（``lim = min(bound[i], i + 1)`` 里那段因果），
// 只是搬到了 GEMM 之后的一道独立 pass 上。一行一个 CTA。
//
// @param sc [n, J] 分数（就地改）。
// @param bound [J] int32，按**全局**行号索引。
// @param qcausal [J] int32。
// @param r0 本块第一行的全局行号。
// @param n 本块行数。
// @param J 键数（行宽）。
// @param scale 分数缩放。
template <typename T>
__global__ void qi_mask_blk_kernel(T* __restrict__ sc, const int* __restrict__ bound,
                                   const int* __restrict__ qcausal, int r0, int n, int J,
                                   float scale) {
    const int r = blockIdx.x;
    if (r >= n) return;
    const int i = r0 + r;
    int lim = bound[i];
    if (qcausal[i] && i + 1 < lim) lim = i + 1;
    if (lim > J) lim = J;
    if (lim < 0) lim = 0;
    T* row = sc + (int64_t)r * J;
    for (int j = threadIdx.x; j < J; j += blockDim.x) {
        row[j] = (j < lim) ? CxScalar<T>::from_float(CxScalar<T>::to_float(row[j]) * scale)
                           : CxScalar<T>::from_float(-INFINITY);
    }
}

}  // namespace cx_qi

// ``qwenimg.cuh`` 的内核都在 ``cx_qi`` 里（moss 那份是全局名，所以它的 abi 直接
// 裸写名字）。这里把命名空间展开，后面按内核名直接启动。
using namespace cx_qi;

namespace {

// @brief 逐元素类内核的公共启动参数：256 线程、按元素数铺块。
//
// @param total 元素数。
// @return 块数。
int qi_blocks(int64_t total) { return (int)((total + 255) / 256); }

// @brief 检查一块连续数据。
//
// @param p 指针。
// @param total 元素数。
// @param what 角色名。
// @param err 错误缓冲。
// @return 合法为 0。
int qi_need(const void* p, int64_t total, const char* what, const cx::Err& err) {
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
int qi_code(int code, const char* what, const cx::Err& err) {
    if (code != cx::kBF16 && code != cx::kF32) {
        return cx::fail(err, "%s dtype code %d is not bf16/fp32", what, code);
    }
    return 0;
}

// @brief 一元逐元素内核的 dtype 双分支启动。
//
// 不用「模板模板参数」转发：``__global__`` 的**函数模板**接不进
// ``template <typename> class K``（C++17 的放宽只覆盖类模板），clang 会报
// "invalid explicitly-specified argument for template parameter 'K'"。
// 跟着 ``moss_abi.cu`` 的既有写法，每个出口内联两条显式实例化。
//
// @param NAME 内核名（不带模板参数）。
// @param x/out/total/code/s 同出口参数。
#define QI_UNARY(NAME, x, out, total, code, s)                                                  \
    do {                                                                                        \
        if ((code) == cx::kBF16) {                                                              \
            NAME<uint16_t><<<qi_blocks(total), 256, 0, (s)>>>(                                  \
                reinterpret_cast<const uint16_t*>(x), reinterpret_cast<uint16_t*>(out), (total)); \
        } else {                                                                                \
            NAME<float><<<qi_blocks(total), 256, 0, (s)>>>(                                     \
                reinterpret_cast<const float*>(x), reinterpret_cast<float*>(out), (total));      \
        }                                                                                       \
    } while (0)

}  // namespace

// @brief ``out = tanh(x)``。
// @param x [total]。
// @param out [total]，dtype 同 x。
// @param total 元素数。
// @param code dtype 码。
extern "C" int coffin_qi_tanh(const void* x, void* out, long long total, int code, void* stream,
                              char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (int rc = qi_need(x, total, "source", e)) return rc;
    if (int rc = qi_need(out, total, "destination", e)) return rc;
    if (int rc = qi_code(code, "destination", e)) return rc;
    QI_UNARY(qi_tanh_kernel, x, out, total, code, reinterpret_cast<cudaStream_t>(stream));
    return cx::finish(e);
}

// @brief ``out = a - b``。
// @param a [total]。
// @param b [total]，dtype 同 a。
// @param out [total]。
// @param total 元素数。
// @param code dtype 码。
extern "C" int coffin_qi_sub(const void* a, const void* b, void* out, long long total, int code,
                             void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (int rc = qi_need(a, total, "minuend", e)) return rc;
    if (int rc = qi_need(b, total, "subtrahend", e)) return rc;
    if (int rc = qi_need(out, total, "destination", e)) return rc;
    if (int rc = qi_code(code, "destination", e)) return rc;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (code == cx::kBF16) {
        qi_sub_kernel<uint16_t><<<qi_blocks(total), 256, 0, s>>>(
            reinterpret_cast<const uint16_t*>(a), reinterpret_cast<const uint16_t*>(b),
            reinterpret_cast<uint16_t*>(out), total);
    } else {
        qi_sub_kernel<float><<<qi_blocks(total), 256, 0, s>>>(reinterpret_cast<const float*>(a),
                                                              reinterpret_cast<const float*>(b),
                                                              reinterpret_cast<float*>(out),
                                                              total);
    }
    return cx::finish(e);
}

// @brief ``out = gelu_tanh(x)``。
// @param x [total]。
// @param out [total]，dtype 同 x。
// @param total 元素数。
// @param code dtype 码。
extern "C" int coffin_qi_gelu(const void* x, void* out, long long total, int code, void* stream,
                              char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (int rc = qi_need(x, total, "source", e)) return rc;
    if (int rc = qi_need(out, total, "destination", e)) return rc;
    if (int rc = qi_code(code, "destination", e)) return rc;
    QI_UNARY(qi_gelu_kernel, x, out, total, code, reinterpret_cast<cudaStream_t>(stream));
    return cx::finish(e);
}

// @brief ``out = gelu_erf(x)``（精确 erf 版，vision merger 用）。
// @param x [total]。
// @param out [total]，dtype 同 x。
// @param total 元素数。
// @param code dtype 码。
extern "C" int coffin_qi_gelu_erf(const void* x, void* out, long long total, int code,
                                  void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (int rc = qi_need(x, total, "source", e)) return rc;
    if (int rc = qi_need(out, total, "destination", e)) return rc;
    if (int rc = qi_code(code, "destination", e)) return rc;
    QI_UNARY(qi_gelu_erf_kernel, x, out, total, code, reinterpret_cast<cudaStream_t>(stream));
    return cx::finish(e);
}

// @brief ``out = x * s``；``out`` 可与 ``x`` 重合。
// @param x [total]。
// @param out [total]，dtype 同 x。
// @param total 元素数。
// @param s fp32 标量系数。
// @param code dtype 码。
extern "C" int coffin_qi_scale(const void* x, void* out, long long total, double s, int code,
                               void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (int rc = qi_need(x, total, "source", e)) return rc;
    if (int rc = qi_need(out, total, "destination", e)) return rc;
    if (int rc = qi_code(code, "destination", e)) return rc;
    const float sf = (float)s;
    const cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    if (code == cx::kBF16) {
        qi_scale_kernel<uint16_t><<<qi_blocks(total), 256, 0, st>>>(
            reinterpret_cast<const uint16_t*>(x), reinterpret_cast<uint16_t*>(out), total, sf);
    } else {
        qi_scale_kernel<float><<<qi_blocks(total), 256, 0, st>>>(
            reinterpret_cast<const float*>(x), reinterpret_cast<float*>(out), total, sf);
    }
    return cx::finish(e);
}

// @brief 逐行 LayerNorm：``out = (x - mean) * rsqrt(var + eps) * g + b``。
// @param x [rows, cols]。
// @param gamma 可空，[cols]。
// @param beta 可空，[cols]。
// @param out [rows, cols]，dtype 同 x。
// @param rows 行数。
// @param cols 行宽。
// @param eps 方差下限。
// @param code dtype 码。
extern "C" int coffin_qi_ln(const void* x, const void* gamma, const void* beta, void* out,
                            int rows, int cols, double eps, int code, void* stream, char* err,
                            int errlen) {
    const cx::Err e{err, errlen};
    if (int rc = qi_need(x, (int64_t)rows * cols, "source", e)) return rc;
    if (int rc = qi_need(out, (int64_t)rows * cols, "destination", e)) return rc;
    if (int rc = qi_code(code, "destination", e)) return rc;
    if (cols <= 0 || cols > 16384) return cx::fail(e, "cols %d out of range", cols);
    const float ef = (float)eps;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (code == cx::kBF16) {
        qi_ln_kernel<uint16_t><<<rows, 256, 0, s>>>(
            reinterpret_cast<const uint16_t*>(x), reinterpret_cast<const uint16_t*>(gamma),
            reinterpret_cast<const uint16_t*>(beta), reinterpret_cast<uint16_t*>(out), rows, cols,
            ef);
    } else {
        qi_ln_kernel<float><<<rows, 256, 0, s>>>(
            reinterpret_cast<const float*>(x), reinterpret_cast<const float*>(gamma),
            reinterpret_cast<const float*>(beta), reinterpret_cast<float*>(out), rows, cols, ef);
    }
    return cx::finish(e);
}

// @brief VAE 的跨通道 L2 归一（Wan ``RMS_norm`` 的 ``images=False`` 形式）。
// @param x [C, hw]。
// @param gamma [C]。
// @param out [C, hw]，dtype 同 x。
// @param C 通道数。
// @param hw 每通道元素数。
// @param scale ``sqrt(C)``。
// @param eps 分母下限。
// @param code dtype 码。
extern "C" int coffin_qi_l2norm(const void* x, const void* gamma, void* out, int C, long long hw,
                                double scale, double eps, int code, void* stream, char* err,
                                int errlen) {
    const cx::Err e{err, errlen};
    if (int rc = qi_need(x, (int64_t)C * hw, "source", e)) return rc;
    if (int rc = qi_need(gamma, C, "gamma", e)) return rc;
    if (int rc = qi_need(out, (int64_t)C * hw, "destination", e)) return rc;
    if (int rc = qi_code(code, "destination", e)) return rc;
    const float sc = (float)scale;
    const float ef = (float)eps;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (code == cx::kBF16) {
        qi_l2norm_kernel<uint16_t><<<qi_blocks(hw), 256, 0, s>>>(
            reinterpret_cast<const uint16_t*>(x), reinterpret_cast<const uint16_t*>(gamma),
            reinterpret_cast<uint16_t*>(out), C, hw, sc, ef);
    } else {
        qi_l2norm_kernel<float><<<qi_blocks(hw), 256, 0, s>>>(
            reinterpret_cast<const float*>(x), reinterpret_cast<const float*>(gamma),
            reinterpret_cast<float*>(out), C, hw, sc, ef);
    }
    return cx::finish(e);
}

// @brief VAE 的 ``AvgDown3D``：前补零帧 → pixel-unshuffle → 分组求均值。
// @param x [C, T, H, W]。
// @param out [co, T2, H/fs, W/fs]，dtype 同 x。
// @param C 输入通道。
// @param T 输入帧数。
// @param H 输入高。
// @param W 输入宽。
// @param ft 时间因子。
// @param fs 空间因子。
// @param co 输出通道。
// @param group ``group_size``。
// @param pad_t 前补零帧数。
// @param code dtype 码。
extern "C" int coffin_qi_avgdown(const void* x, void* out, int C, int T, int H, int W, int ft,
                                 int fs, int co, int group, int pad_t, int code, void* stream,
                                 char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (int rc = qi_need(x, (int64_t)C * T * H * W, "source", e)) return rc;
    if (int rc = qi_need(out, (int64_t)co * ((T + pad_t) / ft) * (H / fs) * (W / fs),
                         "destination", e)) {
        return rc;
    }
    if (int rc = qi_code(code, "destination", e)) return rc;
    if (ft <= 0 || fs <= 0 || H % fs || W % fs) {
        return cx::fail(e, "bad geometry C=%d T=%d H=%d W=%d ft=%d fs=%d", C, T, H, W, ft, fs);
    }
    const int64_t total = (int64_t)co * ((T + pad_t) / ft) * (H / fs) * (W / fs);
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (code == cx::kBF16) {
        qi_avgdown_kernel<uint16_t><<<qi_blocks(total), 256, 0, s>>>(
            reinterpret_cast<const uint16_t*>(x), reinterpret_cast<uint16_t*>(out), C, T, H, W, ft,
            fs, co, group, pad_t);
    } else {
        qi_avgdown_kernel<float><<<qi_blocks(total), 256, 0, s>>>(
            reinterpret_cast<const float*>(x), reinterpret_cast<float*>(out), C, T, H, W, ft, fs,
            co, group, pad_t);
    }
    return cx::finish(e);
}

// @brief VAE 的 ``DupUp3D``：``repeat_interleave`` → pixel-shuffle（可跳前帧）。
// @param out [co, T*ft - skip, H*fs, W*fs]。
// @param x [ci, T, H, W]，dtype 同 out。
// @param ci 输入通道。
// @param T 输入帧数。
// @param H 输入高。
// @param W 输入宽。
// @param ft 时间因子。
// @param fs 空间因子。
// @param co 输出通道。
// @param repeats ``co*ft*fs*fs/ci``。
// @param skip 跳过开头几帧。
// @param code dtype 码。
extern "C" int coffin_qi_dupup(void* out, const void* x, int ci, int T, int H, int W, int ft,
                               int fs, int co, int repeats, int skip, int code, void* stream,
                               char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (skip < 0 || skip >= T * ft) return cx::fail(e, "skip %d out of [0, %d)", skip, T * ft);
    const int64_t total = (int64_t)co * ((int64_t)T * ft - skip) * (H * fs) * (W * fs);
    if (int rc = qi_need(x, (int64_t)ci * T * H * W, "source", e)) return rc;
    if (int rc = qi_need(out, total, "destination", e)) return rc;
    if (int rc = qi_code(code, "destination", e)) return rc;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (code == cx::kBF16) {
        qi_dupup_kernel<uint16_t><<<qi_blocks(total), 256, 0, s>>>(
            reinterpret_cast<uint16_t*>(out), reinterpret_cast<const uint16_t*>(x), ci, T, H, W, ft,
            fs, co, repeats, skip);
    } else {
        qi_dupup_kernel<float><<<qi_blocks(total), 256, 0, s>>>(
            reinterpret_cast<float*>(out), reinterpret_cast<const float*>(x), ci, T, H, W, ft, fs,
            co, repeats, skip);
    }
    return cx::finish(e);
}

// @brief ``ZeroPad2d((0,1,0,1))`` + ``Conv2d(ks, stride)``；``bias`` 可空。
// @param x [Cin, H, W]。
// @param w [Cout, Cin, ks, ks]，dtype 同 x。
// @param bias 可空，[Cout]。
// @param out [Cout, Ho, Wo]。
// @param Cin 输入通道。
// @param Cout 输出通道。
// @param H 输入高。
// @param W 输入宽。
// @param ks 核大小。
// @param stride 步长。
// @param code dtype 码。
extern "C" int coffin_qi_conv2d_ds(const void* x, const void* w, const void* bias, void* out,
                                   int Cin, int Cout, int H, int W, int ks, int stride, int code,
                                   void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    const int Ho = (H + 1 - ks) / stride + 1;
    const int Wo = (W + 1 - ks) / stride + 1;
    if (int rc = qi_need(x, (int64_t)Cin * H * W, "source", e)) return rc;
    if (int rc = qi_need(w, (int64_t)Cout * Cin * ks * ks, "weight", e)) return rc;
    if (int rc = qi_need(out, (int64_t)Cout * Ho * Wo, "destination", e)) return rc;
    if (int rc = qi_code(code, "destination", e)) return rc;
    if (Ho <= 0 || Wo <= 0) return cx::fail(e, "empty output %d x %d", Ho, Wo);
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const dim3 grid(Ho, Cout);
    if (code == cx::kBF16) {
        qi_conv2d_ds_kernel<uint16_t><<<grid, 128, 0, s>>>(
            reinterpret_cast<const uint16_t*>(x), reinterpret_cast<const uint16_t*>(w),
            reinterpret_cast<const uint16_t*>(bias), reinterpret_cast<uint16_t*>(out), Cin, Cout,
            H, W, ks, stride);
    } else {
        qi_conv2d_ds_kernel<float><<<grid, 128, 0, s>>>(
            reinterpret_cast<const float*>(x), reinterpret_cast<const float*>(w),
            reinterpret_cast<const float*>(bias), reinterpret_cast<float*>(out), Cin, Cout, H, W,
            ks, stride);
    }
    return cx::finish(e);
}

// @brief 3x3 pad1 分块卷积（共享内存复用），VAE 解码主路径。
// @param x [Cin, H, W]。
// @param w [Cout, Cin, 3, 3]，dtype 同 x。
// @param bias 可空，[Cout]。
// @param out [Cout, H, W]。
// @param Cin 输入通道。
// @param Cout 输出通道。
// @param H 高。
// @param W 宽。
// @param code dtype 码。
extern "C" int coffin_qi_conv3x3_tiled(const void* x, const void* w, const void* bias, void* out,
                                       int Cin, int Cout, int H, int W, int code, void* stream,
                                       char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (int rc = qi_need(x, (int64_t)Cin * H * W, "source", e)) return rc;
    if (int rc = qi_need(w, (int64_t)Cout * Cin * 9, "weight", e)) return rc;
    if (int rc = qi_need(out, (int64_t)Cout * H * W, "destination", e)) return rc;
    if (int rc = qi_code(code, "destination", e)) return rc;
    if (H <= 0 || W <= 0) return cx::fail(e, "empty output %d x %d", H, W);
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const int cob = 8, colb = 128;
    const dim3 grid((W + colb - 1) / colb, H, (Cout + cob - 1) / cob);
    if (code == cx::kBF16) {
        qi_conv3x3_tiled_kernel<uint16_t><<<grid, colb, 0, s>>>(
            reinterpret_cast<const uint16_t*>(x), reinterpret_cast<const uint16_t*>(w),
            reinterpret_cast<const uint16_t*>(bias), reinterpret_cast<uint16_t*>(out), Cin, Cout,
            H, W);
    } else {
        qi_conv3x3_tiled_kernel<float><<<grid, colb, 0, s>>>(
            reinterpret_cast<const float*>(x), reinterpret_cast<const float*>(w),
            reinterpret_cast<const float*>(bias), reinterpret_cast<float*>(out), Cin, Cout, H, W);
    }
    return cx::finish(e);
}

// @brief im2col（转置式）：``A[t, k*Cin+ci] = x[ci, off+t 的 (ky,kx) 邻居]``。
// @param x [Cin, H, W]。
// @param a [rows, 9*Cin]。
// @param Cin 输入通道。
// @param H 高。
// @param W 宽。
// @param off 本段第一个 token 的全局下标。
// @param rows 本段 token 数。
// @param code dtype 码。
extern "C" int coffin_qi_im2col9(const void* x, void* a, int Cin, int H, int W, int off, int rows,
                                 int code, void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (int rc = qi_need(x, (int64_t)Cin * H * W, "source", e)) return rc;
    if (int rc = qi_need(a, (int64_t)rows * 9 * Cin, "im2col", e)) return rc;
    if (int rc = qi_code(code, "im2col", e)) return rc;
    if (rows <= 0) return cx::fail(e, "empty segment %d", rows);
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const dim3 grid((rows + 31) / 32, (Cin + 31) / 32, 9);
    const dim3 blk(32, 8);
    if (code == cx::kBF16) {
        qi_im2col9_kernel<uint16_t><<<grid, blk, 0, s>>>(
            reinterpret_cast<const uint16_t*>(x), reinterpret_cast<uint16_t*>(a), Cin, H, W, off,
            rows);
    } else {
        qi_im2col9_kernel<float><<<grid, blk, 0, s>>>(reinterpret_cast<const float*>(x),
                                                      reinterpret_cast<float*>(a), Cin, H, W, off,
                                                      rows);
    }
    return cx::finish(e);
}

// @brief 3×3 权重重排：``[Cout, Cin, 3, 3]`` → ``[Cout, 9*Cin]``。
// @param w [Cout, Cin, 3, 3]。
// @param w9 [Cout, 9*Cin]。
// @param Cin 输入通道。
// @param Cout 输出通道。
// @param code dtype 码。
extern "C" int coffin_qi_w9(const void* w, void* w9, int Cin, int Cout, int code, void* stream,
                            char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (int rc = qi_need(w, (int64_t)Cout * Cin * 9, "weight", e)) return rc;
    if (int rc = qi_need(w9, (int64_t)Cout * Cin * 9, "packed", e)) return rc;
    if (int rc = qi_code(code, "packed", e)) return rc;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const int64_t n = (int64_t)Cout * Cin * 9;
    const int blk = 256;
    const int grid = (int)((n + blk - 1) / blk) > 65535 ? 65535 : (int)((n + blk - 1) / blk);
    if (code == cx::kBF16) {
        qi_w9_kernel<uint16_t><<<grid, blk, 0, s>>>(reinterpret_cast<const uint16_t*>(w),
                                                    reinterpret_cast<uint16_t*>(w9), Cin, Cout);
    } else {
        qi_w9_kernel<float><<<grid, blk, 0, s>>>(reinterpret_cast<const float*>(w),
                                                 reinterpret_cast<float*>(w9), Cin, Cout);
    }
    return cx::finish(e);
}

// @brief 把 ``[Cout, rows]`` 结果 + bias 写进 ``[Cout, HW]`` 的第 off 列。
// @param src [Cout, ld]（行跨度为 ld，可以比 rows 长）。
// @param bias 可空，[Cout]。
// @param dst [Cout, HW]。
// @param Cout 输出通道。
// @param ld src 的行跨度。
// @param rows 要拷的行数。
// @param off 本段起始列。
// @param HW 每行的总长度。
// @param code dtype 码。
extern "C" int coffin_qi_blit_cols(const void* src, const void* bias, void* dst, int Cout, int ld,
                                   int rows, int off, int HW, int code, void* stream, char* err,
                                   int errlen) {
    const cx::Err e{err, errlen};
    if (int rc = qi_need(src, (int64_t)Cout * ld, "segment", e)) return rc;
    if (int rc = qi_need(dst, (int64_t)Cout * HW, "destination", e)) return rc;
    if (int rc = qi_code(code, "destination", e)) return rc;
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const int64_t n = (int64_t)Cout * rows;
    const int blk = 256;
    const int grid = (int)((n + blk - 1) / blk) > 65535 ? 65535 : (int)((n + blk - 1) / blk);
    if (code == cx::kBF16) {
        qi_blit_cols_kernel<uint16_t><<<grid, blk, 0, s>>>(
            reinterpret_cast<const uint16_t*>(src), reinterpret_cast<const uint16_t*>(bias),
            reinterpret_cast<uint16_t*>(dst), Cout, ld, rows, off, HW);
    } else {
        qi_blit_cols_kernel<float><<<grid, blk, 0, s>>>(
            reinterpret_cast<const float*>(src), reinterpret_cast<const float*>(bias),
            reinterpret_cast<float*>(dst), Cout, ld, rows, off, HW);
    }
    return cx::finish(e);
}

// @brief 交错配对 RoPE：``(x[2p], x[2p+1])`` 旋转 ``θ_p``。
// @param q [M, nh, hd]。
// @param k [M, nkv, hd]。
// @param cos [M, rot/2] fp32。
// @param sin [M, rot/2] fp32。
// @param qo [M, nh, hd]。
// @param ko [M, nkv, hd]。
// @param nh 查询头数。
// @param nkv kv 头数。
// @param hd 头维。
// @param rot 旋转通道数（``hd``）。
// @param m 序列长度。
// @param code q/k 的 dtype 码。
extern "C" int coffin_qi_rope_int(const void* q, const void* k, const void* cos, const void* sin,
                                  void* qo, void* ko, int nh, int nkv, int hd, int rot, int m,
                                  int code, void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (int rc = qi_need(q, (int64_t)m * nh * hd, "query", e)) return rc;
    if (int rc = qi_need(k, (int64_t)m * nkv * hd, "key", e)) return rc;
    if (int rc = qi_need(cos, (int64_t)m * (rot / 2), "cos", e)) return rc;
    if (int rc = qi_need(sin, (int64_t)m * (rot / 2), "sin", e)) return rc;
    if (int rc = qi_need(qo, (int64_t)m * nh * hd, "query out", e)) return rc;
    if (int rc = qi_need(ko, (int64_t)m * nkv * hd, "key out", e)) return rc;
    if (int rc = qi_code(code, "query", e)) return rc;
    if (rot <= 0 || rot > hd || (rot & 1)) return cx::fail(e, "bad rot %d for hd %d", rot, hd);
    const dim3 grid((rot / 2 + 127) / 128, m, 2);
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (code == cx::kBF16) {
        qi_rope_int_kernel<uint16_t><<<grid, 128, 0, s>>>(
            reinterpret_cast<const uint16_t*>(q), reinterpret_cast<const uint16_t*>(k),
            reinterpret_cast<const float*>(cos), reinterpret_cast<const float*>(sin),
            reinterpret_cast<uint16_t*>(qo), reinterpret_cast<uint16_t*>(ko), nh, nkv, hd, rot);
    } else {
        qi_rope_int_kernel<float><<<grid, 128, 0, s>>>(
            reinterpret_cast<const float*>(q), reinterpret_cast<const float*>(k),
            reinterpret_cast<const float*>(cos), reinterpret_cast<const float*>(sin),
            reinterpret_cast<float*>(qo), reinterpret_cast<float*>(ko), nh, nkv, hd, rot);
    }
    return cx::finish(e);
}

// @brief 每行一个上界、段内因果的稠密注意力。
// @param q [J, nh, hd]。
// @param k [J, nh, hd]。
// @param v [J, nh, hd]。
// @param bound [J] int32。
// @param qcausal [J] int32。
// @param out [J, nh, hd]。
// @param J 序列长度。
// @param nh 头数。
// @param hd 头维。
// @param scale 分数缩放。
// @param code dtype 码（三张量同 dtype）。
extern "C" int coffin_qi_blk_attn(const void* q, const void* k, const void* v, const void* bound,
                                  const void* qcausal, void* out, int J, int nh, int hd,
                                  double scale, int code, void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    const int64_t total = (int64_t)J * nh * hd;
    if (int rc = qi_need(q, total, "query", e)) return rc;
    if (int rc = qi_need(k, total, "key", e)) return rc;
    if (int rc = qi_need(v, total, "value", e)) return rc;
    if (int rc = qi_need(out, total, "destination", e)) return rc;
    if (int rc = qi_need(bound, J, "bound", e)) return rc;
    if (int rc = qi_need(qcausal, J, "qcausal", e)) return rc;
    if (int rc = qi_code(code, "query", e)) return rc;
    if (hd <= 0 || nh <= 0) return cx::fail(e, "bad shape J=%d nh=%d hd=%d", J, nh, hd);
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const int* bp = reinterpret_cast<const int*>(bound);
    const int* cp = reinterpret_cast<const int*>(qcausal);

    // 快路径：hd=128（每 lane 4 维），一个 CTA 16 行共用一份 K/V 块。
    if (hd == 128) {
        const int warps = 16;
        const int kt = 32;
        const int p = hd + 1;
        const int ew = (code == cx::kBF16) ? 2 : 4;   // K/V 按原 dtype 落共享区
        const size_t sh = (size_t)(2 * kt * p * ew) + (size_t)(warps * hd + warps * kt + warps * 4) * 4;
        const dim3 grid(nh, (J + warps - 1) / warps);
        if (code == cx::kBF16) {
            qi_blk_attn_flash_kernel<uint16_t, 16, 128><<<grid, warps * 32, sh, s>>>(
                reinterpret_cast<const uint16_t*>(q), reinterpret_cast<const uint16_t*>(k),
                reinterpret_cast<const uint16_t*>(v), bp, cp, reinterpret_cast<uint16_t*>(out), J,
                nh, hd, (float)scale);
        } else {
            qi_blk_attn_flash_kernel<float, 16, 128><<<grid, warps * 32, sh, s>>>(
                reinterpret_cast<const float*>(q), reinterpret_cast<const float*>(k),
                reinterpret_cast<const float*>(v), bp, cp, reinterpret_cast<float*>(out), J, nh,
                hd, (float)scale);
        }
        return cx::finish(e);
    }

    // 慢路径：共享区 = q 行 + 整行分数 + 1 个 1/sum；一个 CTA 只治 (行, 头)。
    const int shf = hd + J + 1;
    if (shf > 12288) return cx::fail(e, "shared %d floats exceeds 48KB", shf);
    const dim3 grid(nh, J);
    const size_t sh = (size_t)shf * sizeof(float);
    if (code == cx::kBF16) {
        qi_blk_attn_kernel<uint16_t><<<grid, 128, sh, s>>>(
            reinterpret_cast<const uint16_t*>(q), reinterpret_cast<const uint16_t*>(k),
            reinterpret_cast<const uint16_t*>(v), bp, cp, reinterpret_cast<uint16_t*>(out), J, nh,
            hd, (float)scale);
    } else {
        qi_blk_attn_kernel<float><<<grid, 128, sh, s>>>(
            reinterpret_cast<const float*>(q), reinterpret_cast<const float*>(k),
            reinterpret_cast<const float*>(v), bp, cp, reinterpret_cast<float*>(out), J, nh, hd,
            (float)scale);
    }
    return cx::finish(e);
}

// @brief 头重排：``[J, nh, hd] → [nh, J, hd]``。
// @param x [J, nh, hd]。
// @param out [nh, J, hd]。
// @param J 序列长度。
// @param nh 头数。
// @param hd 头维。
// @param code dtype 码。
extern "C" int coffin_qi_split_heads(const void* x, void* out, int J, int nh, int hd, int code,
                                     void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    const int64_t total = (int64_t)J * nh * hd;
    if (int rc = qi_need(x, total, "source", e)) return rc;
    if (int rc = qi_need(out, total, "destination", e)) return rc;
    if (int rc = qi_code(code, "source", e)) return rc;
    if (J <= 0 || nh <= 0 || hd <= 0) return cx::fail(e, "bad shape J=%d nh=%d hd=%d", J, nh, hd);
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (code == cx::kBF16) {
        qi_split_heads_kernel<uint16_t><<<qi_blocks(total), 256, 0, s>>>(
            reinterpret_cast<const uint16_t*>(x), reinterpret_cast<uint16_t*>(out), J, nh, hd);
    } else {
        qi_split_heads_kernel<float><<<qi_blocks(total), 256, 0, s>>>(
            reinterpret_cast<const float*>(x), reinterpret_cast<float*>(out), J, nh, hd);
    }
    return cx::finish(e);
}

// @brief 头重排的逆：``[nh, J, hd] → [J, nh, hd]``。
// @param x [nh, J, hd]。
// @param out [J, nh, hd]。
// @param J 序列长度。
// @param nh 头数。
// @param hd 头维。
// @param code dtype 码。
extern "C" int coffin_qi_merge_heads(const void* x, void* out, int J, int nh, int hd, int code,
                                     void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    const int64_t total = (int64_t)J * nh * hd;
    if (int rc = qi_need(x, total, "source", e)) return rc;
    if (int rc = qi_need(out, total, "destination", e)) return rc;
    if (int rc = qi_code(code, "source", e)) return rc;
    if (J <= 0 || nh <= 0 || hd <= 0) return cx::fail(e, "bad shape J=%d nh=%d hd=%d", J, nh, hd);
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (code == cx::kBF16) {
        qi_merge_heads_kernel<uint16_t><<<qi_blocks(total), 256, 0, s>>>(
            reinterpret_cast<const uint16_t*>(x), reinterpret_cast<uint16_t*>(out), J, nh, hd);
    } else {
        qi_merge_heads_kernel<float><<<qi_blocks(total), 256, 0, s>>>(
            reinterpret_cast<const float*>(x), reinterpret_cast<float*>(out), J, nh, hd);
    }
    return cx::finish(e);
}

// @brief 分数掩码 + 缩放（就地）：``j < lim`` 保留并乘 ``scale``，否则写 ``-inf``。
// @param sc [n, J] 分数（就地改）。
// @param bound [J] int32（按全局行号索引）。
// @param qcausal [J] int32。
// @param r0 本块首行的全局行号。
// @param n 本块行数。
// @param J 键数。
// @param scale 分数缩放。
// @param code dtype 码。
extern "C" int coffin_qi_mask_blk(void* sc, const void* bound, const void* qcausal, int r0, int n,
                                  int J, double scale, int code, void* stream, char* err,
                                  int errlen) {
    const cx::Err e{err, errlen};
    if (int rc = qi_need(sc, (int64_t)n * J, "scores", e)) return rc;
    if (int rc = qi_need(bound, r0 + n, "bound", e)) return rc;
    if (int rc = qi_need(qcausal, r0 + n, "qcausal", e)) return rc;
    if (int rc = qi_code(code, "scores", e)) return rc;
    if (n <= 0 || J <= 0) return cx::fail(e, "bad shape n=%d J=%d", n, J);
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const int* bp = reinterpret_cast<const int*>(bound);
    const int* cp = reinterpret_cast<const int*>(qcausal);
    const int nb = J < 1024 ? 128 : 256;
    if (code == cx::kBF16) {
        qi_mask_blk_kernel<uint16_t><<<n, nb, 0, s>>>(reinterpret_cast<uint16_t*>(sc), bp, cp, r0,
                                                     n, J, (float)scale);
    } else {
        qi_mask_blk_kernel<float><<<n, nb, 0, s>>>(reinterpret_cast<float*>(sc), bp, cp, r0, n, J,
                                                   (float)scale);
    }
    return cx::finish(e);
}
