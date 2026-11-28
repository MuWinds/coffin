// @file moe_i8_tcu_abi.cu
// @brief 分组 int8 张量核的 C ABI 出口，外加它专用的 k-主序转置前置核；无 torch。
//
// Module: coffin/backends/corex/kernels/abi。设备代码来自 ``../moe_i8_tcu_device.inc``。
// 使用设备侧 ``(expert, mt0)`` 分片任务表消除热门专家单块串行长尾，并在大批量下自动切到
// ``128x256`` 几何以翻倍权重复用率与 SM 并发度。

#include "cx_tensor.h"

#include <cstdint>
#include <cuda_runtime.h>

#include "../moe_i8_tcu_device.inc"

namespace {

struct TileScratch {
    int device = -1;
    int cap_tasks = 0;
    int2* tasks = nullptr;
    int* num_tasks = nullptr;
};

// @brief 按需分配或扩容设备侧 ``(expert, mt0)`` 任务表缓冲（仅数 KB，40 层共用）。
bool ensure_tile_scratch(int dev, int need_tasks, int2** out_tasks, int** out_num) {
    static TileScratch cache{};
    if (cache.device == dev && cache.tasks != nullptr && cache.num_tasks != nullptr &&
        cache.cap_tasks >= need_tasks) {
        *out_tasks = cache.tasks;
        *out_num = cache.num_tasks;
        return true;
    }
    if (cache.tasks) cudaFree(cache.tasks);
    if (cache.num_tasks) cudaFree(cache.num_tasks);
    cache = TileScratch{};
    const int cap = need_tasks < 1024 ? 1024 : ((need_tasks + 255) & ~255);
    int2* tptr = nullptr;
    int* nptr = nullptr;
    if (cudaMalloc(&tptr, (size_t)cap * sizeof(int2)) != cudaSuccess ||
        cudaMalloc(&nptr, sizeof(int)) != cudaSuccess) {
        if (tptr) cudaFree(tptr);
        if (nptr) cudaFree(nptr);
        return false;
    }
    cache.device = dev;
    cache.cap_tasks = cap;
    cache.tasks = tptr;
    cache.num_tasks = nptr;
    *out_tasks = tptr;
    *out_num = nptr;
    return true;
}

}  // namespace

// @brief ``[rows, K]`` int8 -> ``[K, rows]``，64x64 分块走共享内存。
extern "C" int coffin_transpose_i8(const void* src, void* dst, int rows, int k, void* stream,
                                   char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (!src || !dst) return cx::fail(e, "src and dst must be non-null");
    if (rows <= 0 || k <= 0) return cx::fail(e, "rows/k must be positive, got %d/%d", rows, k);

    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const dim3 grid((unsigned)((rows + 63) / 64), (unsigned)((k + 63) / 64));
    transpose_i8_kernel<<<grid, 256, 0, s>>>(reinterpret_cast<const int8_t*>(src),
                                             reinterpret_cast<int8_t*>(dst), rows, k);
    return cx::finish(e);
}

// @brief 分组 W8A8 张量核：``out[r, n] = xs[r] * ws[e, n] * sum_k at[k, r] * w[e, n, k]``。
extern "C" int coffin_moe_grouped_i8_tcu(const void* at, const void* xs, const void* w,
                                         const void* ws, const void* offsets, void* out,
                                         int out_code, int rows, int k, int n, int experts,
                                         void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (!at || !xs || !w || !ws || !offsets || !out) {
        return cx::fail(e, "at, xs, w, ws, offsets and out must be non-null");
    }
    if (out_code != cx::kF32 && out_code != cx::kBF16) {
        return cx::fail(e, "out dtype code %d is neither fp32 nor bf16", out_code);
    }
    if (rows <= 0 || k <= 0 || n <= 0 || experts <= 0) {
        return cx::fail(e, "rows/k/n/experts must be positive, got %d/%d/%d/%d", rows, k, n,
                        experts);
    }
    if (k % MI8_BK != 0) {
        return cx::fail(e, "K must be a multiple of %d, got %d", MI8_BK, k);
    }

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return cx::fail(e, "cudaGetDevice failed");

    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const int8_t* atp = reinterpret_cast<const int8_t*>(at);
    const float* xsp = reinterpret_cast<const float*>(xs);
    const int8_t* wp = reinterpret_cast<const int8_t*>(w);
    const float* wsp = reinterpret_cast<const float*>(ws);
    const int* off = reinterpret_cast<const int*>(offsets);

    // 每专家平均行数达到 48 时启用 128x256（8 warp、24 KB smem、权重复用翻倍且每 SM 2 块）。
    const bool use_bm128 = (rows >= experts * 48);
    const int tbm = use_bm128 ? 128 : 64;
    const int max_tiles = (rows + tbm - 1) / tbm + experts;
    int2* d_tasks = nullptr;
    int* d_num = nullptr;
    if (!ensure_tile_scratch(dev, max_tiles, &d_tasks, &d_num)) {
        return cx::fail(e, "moe_grouped_i8_tcu: tile scratch allocation failed");
    }
    build_moe_tcu_tiles_kernel<<<1, 256, 0, s>>>(off, rows, experts, tbm, d_tasks, d_num);

    auto launch = [&](auto tag) {
        using XT = decltype(tag);
        if (use_bm128) {
            constexpr int TBM = 128;
            constexpr int TBN = 256;
            constexpr int NTH = (TBM / 64) * (TBN / 64) * 64;
            constexpr size_t kShmem = 2 * (size_t)((TBM / 64) * (MI8_BK / 16) * 1024
                                                   + (TBN / 64) * (MI8_BK / 16) * 1024);
            const dim3 grid((unsigned)((n + TBN - 1) / TBN), (unsigned)max_tiles);
            moe_grouped_i8_tcu_tiled_kernel<XT, TBM, TBN><<<grid, NTH, kShmem, s>>>(
                atp, rows, wp, reinterpret_cast<XT*>(out), xsp, wsp, off, d_tasks, d_num, k, n);
        } else if (n <= 256) {
            constexpr int TBM = 64;
            constexpr int TBN = 256;
            constexpr int NTH = (TBM / 64) * (TBN / 64) * 64;
            constexpr size_t kShmem = 2 * (size_t)((TBM / 64) * (MI8_BK / 16) * 1024
                                                   + (TBN / 64) * (MI8_BK / 16) * 1024);
            const dim3 grid((unsigned)((n + TBN - 1) / TBN), (unsigned)max_tiles);
            moe_grouped_i8_tcu_tiled_kernel<XT, TBM, TBN><<<grid, NTH, kShmem, s>>>(
                atp, rows, wp, reinterpret_cast<XT*>(out), xsp, wsp, off, d_tasks, d_num, k, n);
        } else {
            constexpr int TBM = 64;
            constexpr int TBN = MI8_BN;
            constexpr int NTH = (TBM / 64) * (TBN / 64) * 64;
            constexpr size_t kShmem = 2 * (size_t)((TBM / 64) * (MI8_BK / 16) * 1024
                                                   + (TBN / 64) * (MI8_BK / 16) * 1024);
            const dim3 grid((unsigned)((n + TBN - 1) / TBN), (unsigned)max_tiles);
            moe_grouped_i8_tcu_tiled_kernel<XT, TBM, TBN><<<grid, NTH, kShmem, s>>>(
                atp, rows, wp, reinterpret_cast<XT*>(out), xsp, wsp, off, d_tasks, d_num, k, n);
        }
    };
    if (out_code == cx::kBF16) launch(uint16_t{});
    else launch(float{});
    return cx::finish(e);
}
