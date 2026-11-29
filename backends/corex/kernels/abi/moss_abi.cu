// @file moss_abi.cu
// @brief MOSS-Image 推理引擎的稠密算子 C ABI 出口（无 torch、无 pybind）。
//
// Module: coffin/backends/corex/kernels/abi。设备代码来自 ``../moss_device.inc``。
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

#include "../moss_device.inc"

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
    const dim3 grid((unsigned)((cols + 31) / 32), (unsigned)((rows + 31) / 32));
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
