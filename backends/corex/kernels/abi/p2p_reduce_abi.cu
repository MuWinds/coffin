// @file p2p_reduce_abi.cu
// @brief 四卡设备内存 P2P 归约与 All-Gather 的 C ABI 出口，无 torch。
//
// Module: coffin/backends/corex/kernels/abi。由 ``cxrt/p2p.py`` 经 ctypes 装载，供
// TP4 与 EP4 共用；设备内核由 ``../p2p_combine_device.inc`` 提供，与 ``tp4_decode_abi.cu``
// 共用同一份实现。
//
// Constraints:
//   * 固定 4 卡（``COFFIN_P2P_WORLD == 4``），且 ``blocks <= 16`` 保证全网格常驻。
//   * 签名与 ``cxrt/p2p.py`` 的 ``argtypes`` 必须逐字一致。

#include "cx_tensor.h"
#include "../p2p_combine_device.inc"

#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>

// @brief 直接用 ``cudaMalloc`` 分配并清零一块独立设备缓冲，保证指针位于分配段基址。
//
// 为什么不借 PyTorch 张量：PyTorch 缓存分配器会把小张量（如 64 B 的 ``flags``）切在
// 2 MB 段的非零偏移处；``cudaIpcGetMemHandle``/``OpenMemHandle`` 在本卡驱动上打开的是
// 段基址而不是子偏移，对端写 flag 会落进别的权重内存，导致首轮会合永远等不到。
extern "C" int coffin_p2p_alloc(unsigned long long nbytes, uint64_t* out_ptr,
                                char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (!out_ptr || nbytes == 0) {
        return cx::fail(e, "out_ptr must be non-null and nbytes > 0");
    }
    void* p = nullptr;
    cudaError_t rc = cudaMalloc(&p, static_cast<size_t>(nbytes));
    if (rc != cudaSuccess) {
        return cx::fail(e, "cudaMalloc(%llu) failed: %s (%d)",
                        nbytes, cudaGetErrorString(rc), (int)rc);
    }
    rc = cudaMemset(p, 0, static_cast<size_t>(nbytes));
    if (rc != cudaSuccess) {
        cudaFree(p);
        return cx::fail(e, "cudaMemset failed: %s (%d)",
                        cudaGetErrorString(rc), (int)rc);
    }
    rc = cudaDeviceSynchronize();
    if (rc != cudaSuccess) {
        cudaFree(p);
        return cx::fail(e, "cudaDeviceSynchronize failed: %s (%d)",
                        cudaGetErrorString(rc), (int)rc);
    }
    *out_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
    return 0;
}

// @brief 释放 :func:`coffin_p2p_alloc` 分配的独立设备缓冲。
extern "C" int coffin_p2p_free(uint64_t ptr, char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (!ptr) return 0;
    const cudaError_t rc = cudaFree(reinterpret_cast<void*>(static_cast<uintptr_t>(ptr)));
    if (rc != cudaSuccess) {
        return cx::fail(e, "cudaFree failed: %s (%d)",
                        cudaGetErrorString(rc), (int)rc);
    }
    return 0;
}

// @brief 读回本卡 ``flags[COFFIN_P2P_ABORT_SLOT]`` 中止锁存值。
extern "C" int coffin_p2p_read_abort(uint64_t flag_ptr, long long* out_val,
                                     char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (!flag_ptr || !out_val) {
        return cx::fail(e, "flag_ptr and out_val must be non-null");
    }
    const long long* dev = reinterpret_cast<const long long*>(static_cast<uintptr_t>(flag_ptr)) +
                           COFFIN_P2P_ABORT_SLOT;
    long long val = 0;
    const cudaError_t rc = cudaMemcpy(&val, dev, sizeof(val), cudaMemcpyDeviceToHost);
    if (rc != cudaSuccess) {
        return cx::fail(e, "cudaMemcpy abort slot failed: %s (%d)",
                        cudaGetErrorString(rc), (int)rc);
    }
    *out_val = val;
    return 0;
}

// @brief 取一块设备缓冲的 64 字节 IPC 句柄。
extern "C" int coffin_p2p_get_handle(const void* dev_ptr, void* out_handle64,
                                     char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (!dev_ptr || !out_handle64) {
        return cx::fail(e, "dev_ptr and out_handle64 must be non-null");
    }
    cudaIpcMemHandle_t handle;
    const cudaError_t rc = cudaIpcGetMemHandle(&handle, const_cast<void*>(dev_ptr));
    if (rc != cudaSuccess) {
        return cx::fail(e, "cudaIpcGetMemHandle failed: %s (%d)",
                        cudaGetErrorString(rc), (int)rc);
    }
    std::memcpy(out_handle64, &handle, sizeof(handle));
    return 0;
}

// @brief 打开对端 IPC 句柄，返回本进程可寻址的设备指针。
extern "C" int coffin_p2p_open_handle(const void* handle64, uint64_t* out_ptr,
                                      char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (!handle64 || !out_ptr) {
        return cx::fail(e, "handle64 and out_ptr must be non-null");
    }
    cudaIpcMemHandle_t handle;
    std::memcpy(&handle, handle64, sizeof(handle));
    void* peer = nullptr;
    const cudaError_t rc = cudaIpcOpenMemHandle(&peer, handle, cudaIpcMemLazyEnablePeerAccess);
    if (rc != cudaSuccess) {
        return cx::fail(e, "cudaIpcOpenMemHandle failed: %s (%d)",
                        cudaGetErrorString(rc), (int)rc);
    }
    *out_ptr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(peer));
    return 0;
}

// @brief 关闭已打开的对端 IPC 指针。
extern "C" int coffin_p2p_close_handle(uint64_t peer_ptr, char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (!peer_ptr) return 0;
    const cudaError_t rc = cudaIpcCloseMemHandle(
        reinterpret_cast<void*>(static_cast<uintptr_t>(peer_ptr)));
    if (rc != cudaSuccess) {
        return cx::fail(e, "cudaIpcCloseMemHandle failed: %s (%d)",
                        cudaGetErrorString(rc), (int)rc);
    }
    return 0;
}

// @brief 发射四卡 bf16 归约核（可选加 ``add``，奇偶双缓冲，fp32 累加、直接写 bf16）。
extern "C" int coffin_p2p_combine_bf16(const void* x, const void* add, void* out,
                                       uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3,
                                       uint64_t f0, uint64_t f1, uint64_t f2, uint64_t f3,
                                       long long buf_stride, long long total,
                                       int rank, long long round, int blocks, int threads,
                                       void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (!x || !out) return cx::fail(e, "x and out must be non-null");
    if (!s0 || !s1 || !s2 || !s3 || !f0 || !f1 || !f2 || !f3) {
        return cx::fail(e, "slot and flag pointers must be non-null");
    }
    if (rank < 0 || rank >= COFFIN_P2P_WORLD) {
        return cx::fail(e, "rank %d out of [0, %d)", rank, COFFIN_P2P_WORLD);
    }
    if (round < 1 || total <= 0 || buf_stride < COFFIN_P2P_WORLD * total) {
        return cx::fail(e, "invalid round=%lld total=%lld buf_stride=%lld",
                        round, total, buf_stride);
    }
    if (blocks <= 0 || blocks > COFFIN_P2P_MAX_BLOCKS || threads <= 0 || threads > 1024) {
        return cx::fail(e, "grid (%d x %d) out of resident limit", blocks, threads);
    }
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    coffin_p2p::p2p_combine_bf16_kernel<<<blocks, threads, 0, s>>>(
        reinterpret_cast<const uint16_t*>(x),
        reinterpret_cast<const uint16_t*>(add),
        reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(s0)),
        reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(s1)),
        reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(s2)),
        reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(s3)),
        reinterpret_cast<long long*>(static_cast<uintptr_t>(f0)),
        reinterpret_cast<long long*>(static_cast<uintptr_t>(f1)),
        reinterpret_cast<long long*>(static_cast<uintptr_t>(f2)),
        reinterpret_cast<long long*>(static_cast<uintptr_t>(f3)),
        reinterpret_cast<uint16_t*>(out),
        buf_stride, total, rank, round);
    return cx::finish(e);
}

// @brief 发射四卡 bf16 列拼接 All-Gather 核（``[rows, local_n]`` -> ``[rows, 4 * local_n]``）。
extern "C" int coffin_p2p_allgather_bf16(const void* x, void* out,
                                         uint64_t s0, uint64_t s1, uint64_t s2, uint64_t s3,
                                         uint64_t f0, uint64_t f1, uint64_t f2, uint64_t f3,
                                         long long buf_stride, long long rows, long long local_n,
                                         int rank, long long round, int blocks, int threads,
                                         void* stream, char* err, int errlen) {
    const cx::Err e{err, errlen};
    if (!x || !out) return cx::fail(e, "x and out must be non-null");
    if (!s0 || !s1 || !s2 || !s3 || !f0 || !f1 || !f2 || !f3) {
        return cx::fail(e, "slot and flag pointers must be non-null");
    }
    if (rank < 0 || rank >= COFFIN_P2P_WORLD) {
        return cx::fail(e, "rank %d out of [0, %d)", rank, COFFIN_P2P_WORLD);
    }
    const long long local_total = rows * local_n;
    if (round < 1 || rows <= 0 || local_n <= 0 || buf_stride < COFFIN_P2P_WORLD * local_total) {
        return cx::fail(e, "invalid round=%lld rows=%lld local_n=%lld buf_stride=%lld",
                        round, rows, local_n, buf_stride);
    }
    if (blocks <= 0 || blocks > COFFIN_P2P_MAX_BLOCKS || threads <= 0 || threads > 1024) {
        return cx::fail(e, "grid (%d x %d) out of resident limit", blocks, threads);
    }
    const cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    coffin_p2p::p2p_allgather_bf16_kernel<<<blocks, threads, 0, s>>>(
        reinterpret_cast<const uint16_t*>(x),
        reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(s0)),
        reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(s1)),
        reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(s2)),
        reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(s3)),
        reinterpret_cast<long long*>(static_cast<uintptr_t>(f0)),
        reinterpret_cast<long long*>(static_cast<uintptr_t>(f1)),
        reinterpret_cast<long long*>(static_cast<uintptr_t>(f2)),
        reinterpret_cast<long long*>(static_cast<uintptr_t>(f3)),
        reinterpret_cast<uint16_t*>(out),
        buf_stride, rows, local_n, rank, round);
    return cx::finish(e);
}
