// @file abi/fa_bf16_abi.cu
// @brief bf16 flash attention 的 C ABI 前端，设备代码来自 fa_bf16_device.inc。
//
// Module: coffin/backends/corex/kernels/abi。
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

#include "../fa_bf16_device.inc"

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
    const dim3 grid((unsigned)((S + CX_FA_BM - 1) / CX_FA_BM), (unsigned)H, (unsigned)B);
    cx_fa::fa_bf16_fwd<<<grid, cx_fa::kThreads, 0, g_fa_stream>>>(
        reinterpret_cast<const uint16_t*>(qp), reinterpret_cast<const uint16_t*>(kp),
        reinterpret_cast<const uint16_t*>(vp), reinterpret_cast<uint16_t*>(outp), (int)S,
        (int)H, wide, (float)scale, causal, nullptr);
    cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) return cx::fail(err, "flash_attn_bf16 launch: %s", cudaGetErrorString(e));
    return 0;
}

}  // extern "C"
