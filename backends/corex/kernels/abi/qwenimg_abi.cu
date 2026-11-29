// @file qwenimg_abi.cu
// @brief Qwen-Image-2.1 引擎专用稠密算子的 C ABI 出口（无 torch、无 pybind）。
//
// Module: coffin/backends/corex/kernels/abi。设备代码来自 ``../qwenimg_device.inc``。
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

#include "../qwenimg_device.inc"

// ``qwenimg_device.inc`` 的内核都在 ``cx_qi`` 里（moss 那份是全局名，所以它的 abi 直接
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
