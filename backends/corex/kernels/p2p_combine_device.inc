// @file p2p_combine_device.inc
// @brief 四卡设备内存 P2P 归约与 All-Gather 的设备内核，供 ``p2p_reduce_abi.cu`` 与
//        ``tp4_decode_abi.cu`` 共用。
//
// Module: coffin/backends/corex/kernels。
//
// 四处核心设计：
//   1. 奇偶双缓冲槽区（``buf = round & 1``）与单调标签（``tag = round * 2`` /
//      ``round * 2 + 1``）：单阶段归约、两阶段 RS+AG 与 All-Gather 共用严格递增标签。
//   2. 环序无自拷贝写入（``p = (rank + step) & 3, step = 1..3``）：跳过本地自拷贝，
//      按对端连续突发写入，消除入站冲突与交错写穿碎片。
//   3. 大载荷自动切换两阶段 Reduce-Scatter + All-Gather（``total >= 65536`` 且 8 元素
//      对齐）：总 PCIe 流量减半为 ``1.5 * total``，复用半区内不相交的两段，零额外显存。
//   4. 固定 rank 顺序（0..3）fp32 累加后一次窄化写 bf16，两阶段与单阶段逐位一致。
//
// Constraints:
//   * 只允许设备作用域栅栏 ``__threadfence()``（``__threadfence_system()`` 在当前
//     clang-16/ivcore10 上会触发 llc 崩溃），跨卡保序靠对端尾字 volatile 回读刷新 PCIe。
//   * 固定 4 卡（``COFFIN_P2P_WORLD == 4``），``blocks <= 16`` 保证 BI-V100 全网格常驻。

#ifndef COFFIN_P2P_COMBINE_DEVICE_INC
#define COFFIN_P2P_COMBINE_DEVICE_INC

#include "corex_scalar.h"

#include <cstdint>
#include <cuda_runtime.h>

#define COFFIN_P2P_WORLD 4
#define COFFIN_P2P_MAX_BLOCKS 16
#define COFFIN_P2P_SPIN_LIMIT 100000000LL
#define COFFIN_P2P_ABORT_SLOT COFFIN_P2P_WORLD
#define COFFIN_P2P_BLK_SLOT (COFFIN_P2P_WORLD + 1)
#define COFFIN_P2P_BLK_SLOT2 (COFFIN_P2P_WORLD + 2)
#define COFFIN_P2P_RSAG_MIN_ELEMS 65536LL

namespace coffin_p2p {

// @brief 一对打包 bf16（uint32_t）在 fp32 中相加后窄化回 bf16。
__device__ __forceinline__ uint32_t bf16_add_pair(uint32_t a, uint32_t b) {
    const uint16_t o0 = CxScalar<uint16_t>::from_float(
        CxScalar<uint16_t>::to_float((uint16_t)(a & 0xffffu)) +
        CxScalar<uint16_t>::to_float((uint16_t)(b & 0xffffu)));
    const uint16_t o1 = CxScalar<uint16_t>::from_float(
        CxScalar<uint16_t>::to_float((uint16_t)(a >> 16)) +
        CxScalar<uint16_t>::to_float((uint16_t)(b >> 16)));
    return (uint32_t)o0 | ((uint32_t)o1 << 16);
}

// @brief 四份打包 bf16 按固定 rank 序 0..3 在 fp32 中求和并一次窄化回 bf16。
__device__ __forceinline__ uint32_t bf16_sum4_pair(uint32_t v0, uint32_t v1,
                                                   uint32_t v2, uint32_t v3) {
    const float sum0 = CxScalar<uint16_t>::to_float((uint16_t)(v0 & 0xffffu)) +
                       CxScalar<uint16_t>::to_float((uint16_t)(v1 & 0xffffu)) +
                       CxScalar<uint16_t>::to_float((uint16_t)(v2 & 0xffffu)) +
                       CxScalar<uint16_t>::to_float((uint16_t)(v3 & 0xffffu));
    const float sum1 = CxScalar<uint16_t>::to_float((uint16_t)(v0 >> 16)) +
                       CxScalar<uint16_t>::to_float((uint16_t)(v1 >> 16)) +
                       CxScalar<uint16_t>::to_float((uint16_t)(v2 >> 16)) +
                       CxScalar<uint16_t>::to_float((uint16_t)(v3 >> 16));
    const uint16_t r0 = CxScalar<uint16_t>::from_float(sum0);
    const uint16_t r1 = CxScalar<uint16_t>::from_float(sum1);
    return (uint32_t)r0 | ((uint32_t)r1 << 16);
}

// @brief 多块安全发布到达标签并自旋等四卡到齐。
__device__ __forceinline__ bool publish_and_wait(
        uint16_t* const base[COFFIN_P2P_WORLD],
        long long* const flg[COFFIN_P2P_WORLD],
        long long tail_offset, int blk_slot, int buf,
        int rank, long long round, long long tag) {
    __threadfence();
    __syncthreads();

    __shared__ int do_pub;
    if (gridDim.x == 1) {
        if (threadIdx.x == 0) do_pub = 1;
    } else {
        if (threadIdx.x == 0) {
            unsigned int* bcnt =
                reinterpret_cast<unsigned int*>(&flg[rank][blk_slot]) + buf;
            const unsigned int done = atomicAdd(bcnt, 1u) + 1u;
            if (done == (unsigned int)gridDim.x) {
                *bcnt = 0u;
                do_pub = 1;
            } else {
                do_pub = 0;
            }
        }
    }
    __syncthreads();

    if (do_pub) {
        if (threadIdx.x < COFFIN_P2P_WORLD) {
            const int p = (int)threadIdx.x;
            long long pub = tag;
            if (p != rank) {
                const volatile uint16_t* tail =
                    reinterpret_cast<const volatile uint16_t*>(base[p] + tail_offset);
                const uint16_t ack = *tail;
                if (ack == 0xffffu && round < 0) pub = -1;
            }
            volatile long long* dst_flg = flg[p];
            dst_flg[rank] = pub;
        }
        __threadfence();
    }

    __shared__ int failed;
    if (threadIdx.x == 0) {
        volatile long long* mine = flg[rank];
        long long spins = 0;
        int bad = 0;
        for (int r = 0; r < COFFIN_P2P_WORLD; ++r) {
            while (mine[r] < tag) {
                if (mine[COFFIN_P2P_ABORT_SLOT] != 0) {
                    bad = 1;
                    break;
                }
                __threadfence();
                if (++spins > COFFIN_P2P_SPIN_LIMIT) {
                    bad = 1;
                    break;
                }
            }
            if (bad) break;
        }
        if (bad) {
            for (int p = 0; p < COFFIN_P2P_WORLD; ++p) {
                volatile long long* dst_flg = flg[p];
                dst_flg[COFFIN_P2P_ABORT_SLOT] = round;
            }
            failed = 1;
        } else {
            failed = 0;
        }
    }
    __threadfence();
    __syncthreads();
    return failed == 0;
}

// @brief 四卡 bf16 归约核（小载荷单阶段环序 all-to-all，大载荷两阶段 RS+AG）。
__global__ void p2p_combine_bf16_kernel(const uint16_t* __restrict__ x,
                                        const uint16_t* __restrict__ add,
                                        uint16_t* slots0, uint16_t* slots1,
                                        uint16_t* slots2, uint16_t* slots3,
                                        long long* flags0, long long* flags1,
                                        long long* flags2, long long* flags3,
                                        uint16_t* __restrict__ out,
                                        long long buf_stride, long long total,
                                        int rank, long long round) {
    uint16_t* base[COFFIN_P2P_WORLD] = {slots0, slots1, slots2, slots3};
    long long* flg[COFFIN_P2P_WORLD] = {flags0, flags1, flags2, flags3};
    const int buf = (int)(round & 1LL);
    const long long boff = (long long)buf * buf_stride;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;
    const long long start = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;

    __shared__ int aborted;
    if (threadIdx.x == 0) {
        aborted = (flg[rank][COFFIN_P2P_ABORT_SLOT] != 0) ? 1 : 0;
    }
    __syncthreads();
    if (aborted) {
        for (long long i = start; i < total; i += stride) out[i] = 0u;
        return;
    }

    const bool pair = ((total & 1LL) == 0LL) &&
                      ((reinterpret_cast<uintptr_t>(x) & 3u) == 0u) &&
                      (add == nullptr || (reinterpret_cast<uintptr_t>(add) & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(out) & 3u) == 0u);
    const long long tag_p1 = round * 2LL;
    const long long tag_p2 = tag_p1 + 1LL;

    if (pair && total >= COFFIN_P2P_RSAG_MIN_ELEMS && (total & 7LL) == 0LL) {
        const long long chunk = total >> 2;
        const long long chunk_pairs = chunk >> 1;
        const uint32_t* xv = reinterpret_cast<const uint32_t*>(x);
        const uint32_t* av = reinterpret_cast<const uint32_t*>(add);
        uint32_t* ov = reinterpret_cast<uint32_t*>(out);

        for (int step = 1; step < COFFIN_P2P_WORLD; ++step) {
            const int p = (rank + step) & 3;
            const long long src_base = (long long)p * chunk_pairs;
            volatile uint32_t* dst = reinterpret_cast<volatile uint32_t*>(
                base[p] + boff + (long long)rank * chunk);
            if (av != nullptr) {
                for (long long i = start; i < chunk_pairs; i += stride) {
                    dst[i] = bf16_add_pair(xv[src_base + i], av[src_base + i]);
                }
            } else {
                for (long long i = start; i < chunk_pairs; i += stride) {
                    dst[i] = xv[src_base + i];
                }
            }
        }

        if (!publish_and_wait(base, flg, boff + (long long)rank * chunk + (chunk - 1),
                              COFFIN_P2P_BLK_SLOT, buf, rank, round, tag_p1)) {
            for (long long i = start; i < total; i += stride) out[i] = 0u;
            return;
        }

        const uint16_t* my_p1 = base[rank] + boff;
        const volatile uint32_t* s0 = reinterpret_cast<const volatile uint32_t*>(my_p1);
        const volatile uint32_t* s1 = reinterpret_cast<const volatile uint32_t*>(my_p1 + chunk);
        const volatile uint32_t* s2 =
            reinterpret_cast<const volatile uint32_t*>(my_p1 + 2 * chunk);
        const volatile uint32_t* s3 =
            reinterpret_cast<const volatile uint32_t*>(my_p1 + 3 * chunk);
        const long long own_base = (long long)rank * chunk_pairs;
        for (long long i = start; i < chunk_pairs; i += stride) {
            uint32_t loc = xv[own_base + i];
            if (av != nullptr) loc = bf16_add_pair(loc, av[own_base + i]);
            const uint32_t v0 = (rank == 0) ? loc : s0[i];
            const uint32_t v1 = (rank == 1) ? loc : s1[i];
            const uint32_t v2 = (rank == 2) ? loc : s2[i];
            const uint32_t v3 = (rank == 3) ? loc : s3[i];
            ov[own_base + i] = bf16_sum4_pair(v0, v1, v2, v3);
        }

        for (int step = 1; step < COFFIN_P2P_WORLD; ++step) {
            const int p = (rank + step) & 3;
            volatile uint32_t* dst = reinterpret_cast<volatile uint32_t*>(
                base[p] + boff + total + (long long)rank * chunk);
            for (long long i = start; i < chunk_pairs; i += stride) {
                dst[i] = ov[own_base + i];
            }
        }

        if (!publish_and_wait(base, flg, boff + total + (long long)rank * chunk + (chunk - 1),
                              COFFIN_P2P_BLK_SLOT2, buf, rank, round, tag_p2)) {
            for (long long i = start; i < total; i += stride) out[i] = 0u;
            return;
        }

        const uint16_t* my_p2 = base[rank] + boff + total;
        for (int step = 1; step < COFFIN_P2P_WORLD; ++step) {
            const int r = (rank + step) & 3;
            const volatile uint32_t* src =
                reinterpret_cast<const volatile uint32_t*>(my_p2 + (long long)r * chunk);
            const long long dst_base = (long long)r * chunk_pairs;
            for (long long i = start; i < chunk_pairs; i += stride) {
                ov[dst_base + i] = src[i];
            }
        }
        return;
    }

    if (pair) {
        const long long pairs = total >> 1;
        const uint32_t* xv = reinterpret_cast<const uint32_t*>(x);
        const uint32_t* av = reinterpret_cast<const uint32_t*>(add);
        uint32_t* ov = reinterpret_cast<uint32_t*>(out);
        if (av != nullptr) {
            for (long long i = start; i < pairs; i += stride) {
                ov[i] = bf16_add_pair(xv[i], av[i]);
            }
            for (int step = 1; step < COFFIN_P2P_WORLD; ++step) {
                const int p = (rank + step) & 3;
                volatile uint32_t* dst = reinterpret_cast<volatile uint32_t*>(
                    base[p] + boff + (long long)rank * total);
                for (long long i = start; i < pairs; i += stride) {
                    dst[i] = ov[i];
                }
            }
        } else {
            for (int step = 1; step < COFFIN_P2P_WORLD; ++step) {
                const int p = (rank + step) & 3;
                volatile uint32_t* dst = reinterpret_cast<volatile uint32_t*>(
                    base[p] + boff + (long long)rank * total);
                for (long long i = start; i < pairs; i += stride) {
                    dst[i] = xv[i];
                }
            }
        }

        if (!publish_and_wait(base, flg, boff + (long long)rank * total + (total - 1),
                              COFFIN_P2P_BLK_SLOT, buf, rank, round, tag_p2)) {
            for (long long i = start; i < total; i += stride) out[i] = 0u;
            return;
        }

        const uint16_t* my = base[rank] + boff;
        const volatile uint32_t* s0 = reinterpret_cast<const volatile uint32_t*>(my);
        const volatile uint32_t* s1 = reinterpret_cast<const volatile uint32_t*>(my + total);
        const volatile uint32_t* s2 = reinterpret_cast<const volatile uint32_t*>(my + 2 * total);
        const volatile uint32_t* s3 = reinterpret_cast<const volatile uint32_t*>(my + 3 * total);
        const uint32_t* loc_src = (av != nullptr) ? ov : xv;
        for (long long i = start; i < pairs; i += stride) {
            const uint32_t loc = loc_src[i];
            const uint32_t v0 = (rank == 0) ? loc : s0[i];
            const uint32_t v1 = (rank == 1) ? loc : s1[i];
            const uint32_t v2 = (rank == 2) ? loc : s2[i];
            const uint32_t v3 = (rank == 3) ? loc : s3[i];
            ov[i] = bf16_sum4_pair(v0, v1, v2, v3);
        }
    } else {
        for (int step = 1; step < COFFIN_P2P_WORLD; ++step) {
            const int p = (rank + step) & 3;
            volatile uint16_t* dst = reinterpret_cast<volatile uint16_t*>(
                base[p] + boff + (long long)rank * total);
            for (long long i = start; i < total; i += stride) {
                uint16_t val = x[i];
                if (add != nullptr) {
                    val = CxScalar<uint16_t>::from_float(
                        CxScalar<uint16_t>::to_float(val) +
                        CxScalar<uint16_t>::to_float(add[i]));
                }
                dst[i] = val;
            }
        }

        if (!publish_and_wait(base, flg, boff + (long long)rank * total + (total - 1),
                              COFFIN_P2P_BLK_SLOT, buf, rank, round, tag_p2)) {
            for (long long i = start; i < total; i += stride) out[i] = 0u;
            return;
        }

        const volatile uint16_t* myv = reinterpret_cast<const volatile uint16_t*>(base[rank] + boff);
        for (long long i = start; i < total; i += stride) {
            uint16_t loc = x[i];
            if (add != nullptr) {
                loc = CxScalar<uint16_t>::from_float(
                    CxScalar<uint16_t>::to_float(loc) +
                    CxScalar<uint16_t>::to_float(add[i]));
            }
            float acc = 0.f;
#pragma unroll
            for (int r = 0; r < COFFIN_P2P_WORLD; ++r) {
                const uint16_t v = (r == rank) ? loc : myv[(long long)r * total + i];
                acc += CxScalar<uint16_t>::to_float(v);
            }
            out[i] = CxScalar<uint16_t>::from_float(acc);
        }
    }
}

// @brief 四卡 bf16 列拼接 All-Gather 核：``[rows, local_n]`` -> ``[rows, 4 * local_n]``。
__global__ void p2p_allgather_bf16_kernel(const uint16_t* __restrict__ x,
                                          uint16_t* slots0, uint16_t* slots1,
                                          uint16_t* slots2, uint16_t* slots3,
                                          long long* flags0, long long* flags1,
                                          long long* flags2, long long* flags3,
                                          uint16_t* __restrict__ out,
                                          long long buf_stride, long long rows,
                                          long long local_n, int rank, long long round) {
    uint16_t* base[COFFIN_P2P_WORLD] = {slots0, slots1, slots2, slots3};
    long long* flg[COFFIN_P2P_WORLD] = {flags0, flags1, flags2, flags3};
    const int buf = (int)(round & 1LL);
    const long long boff = (long long)buf * buf_stride;
    const long long local_total = rows * local_n;
    const long long full_total = local_total * COFFIN_P2P_WORLD;
    const long long stride = (long long)gridDim.x * (long long)blockDim.x;
    const long long start = (long long)blockIdx.x * (long long)blockDim.x + (long long)threadIdx.x;

    __shared__ int aborted;
    if (threadIdx.x == 0) {
        aborted = (flg[rank][COFFIN_P2P_ABORT_SLOT] != 0) ? 1 : 0;
    }
    __syncthreads();
    if (aborted) {
        for (long long i = start; i < full_total; i += stride) out[i] = 0u;
        return;
    }

    const bool pair = ((local_n & 1LL) == 0LL) &&
                      ((reinterpret_cast<uintptr_t>(x) & 3u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(out) & 3u) == 0u);
    const long long tag = round * 2LL + 1LL;

    if (pair) {
        const long long ln_pairs = local_n >> 1;
        const long long tot_pairs = rows * ln_pairs;
        const uint32_t* xv = reinterpret_cast<const uint32_t*>(x);
        uint32_t* ov = reinterpret_cast<uint32_t*>(out);

        for (int step = 1; step < COFFIN_P2P_WORLD; ++step) {
            const int p = (rank + step) & 3;
            volatile uint32_t* dst = reinterpret_cast<volatile uint32_t*>(
                base[p] + boff + (long long)rank * local_total);
            for (long long i = start; i < tot_pairs; i += stride) {
                dst[i] = xv[i];
            }
        }
        if (rows == 1) {
            const long long off = (long long)rank * ln_pairs;
            for (long long i = start; i < ln_pairs; i += stride) {
                ov[off + i] = xv[i];
            }
        } else {
            for (long long i = start; i < tot_pairs; i += stride) {
                const long long b = i / ln_pairs;
                const long long c = i - b * ln_pairs;
                ov[(b * COFFIN_P2P_WORLD + rank) * ln_pairs + c] = xv[i];
            }
        }

        if (!publish_and_wait(base, flg, boff + (long long)rank * local_total + (local_total - 1),
                              COFFIN_P2P_BLK_SLOT, buf, rank, round, tag)) {
            for (long long i = start; i < full_total; i += stride) out[i] = 0u;
            return;
        }

        const uint16_t* my = base[rank] + boff;
        for (int step = 1; step < COFFIN_P2P_WORLD; ++step) {
            const int r = (rank + step) & 3;
            const volatile uint32_t* src = reinterpret_cast<const volatile uint32_t*>(
                my + (long long)r * local_total);
            if (rows == 1) {
                const long long off = (long long)r * ln_pairs;
                for (long long i = start; i < ln_pairs; i += stride) {
                    ov[off + i] = src[i];
                }
            } else {
                for (long long i = start; i < tot_pairs; i += stride) {
                    const long long b = i / ln_pairs;
                    const long long c = i - b * ln_pairs;
                    ov[(b * COFFIN_P2P_WORLD + r) * ln_pairs + c] = src[i];
                }
            }
        }
    } else {
        for (int step = 1; step < COFFIN_P2P_WORLD; ++step) {
            const int p = (rank + step) & 3;
            volatile uint16_t* dst = reinterpret_cast<volatile uint16_t*>(
                base[p] + boff + (long long)rank * local_total);
            for (long long i = start; i < local_total; i += stride) {
                dst[i] = x[i];
            }
        }
        for (long long i = start; i < local_total; i += stride) {
            const long long b = i / local_n;
            const long long c = i - b * local_n;
            out[(b * COFFIN_P2P_WORLD + rank) * local_n + c] = x[i];
        }

        if (!publish_and_wait(base, flg, boff + (long long)rank * local_total + (local_total - 1),
                              COFFIN_P2P_BLK_SLOT, buf, rank, round, tag)) {
            for (long long i = start; i < full_total; i += stride) out[i] = 0u;
            return;
        }

        const uint16_t* my = base[rank] + boff;
        for (int step = 1; step < COFFIN_P2P_WORLD; ++step) {
            const int r = (rank + step) & 3;
            const volatile uint16_t* src = reinterpret_cast<const volatile uint16_t*>(
                my + (long long)r * local_total);
            for (long long i = start; i < local_total; i += stride) {
                const long long b = i / local_n;
                const long long c = i - b * local_n;
                out[(b * COFFIN_P2P_WORLD + r) * local_n + c] = src[i];
            }
        }
    }
}

// @brief 按载荷自动选常驻网格并发射四卡 P2P 归约核。
inline void launch_combine_bf16(const uint16_t* x, const uint16_t* add, uint16_t* out,
                                uint16_t* const slots[COFFIN_P2P_WORLD],
                                long long* const flags[COFFIN_P2P_WORLD],
                                long long buf_stride, long long total,
                                int rank, long long round, cudaStream_t stream) {
    constexpr int kThreads = 256;
    int blocks = 1;
    // B=4（total = 8192）用多块实测比单块快 1.1 ms/步；仅 B=1..2 用单块免跨块原子开销。
    if (total > 2048LL * 2LL) {
        blocks = (int)((total + kThreads * 8LL - 1LL) / (kThreads * 8LL));
        if (blocks < 1) blocks = 1;
        if (blocks > COFFIN_P2P_MAX_BLOCKS) blocks = COFFIN_P2P_MAX_BLOCKS;
    }
    p2p_combine_bf16_kernel<<<blocks, kThreads, 0, stream>>>(
        x, add, slots[0], slots[1], slots[2], slots[3],
        flags[0], flags[1], flags[2], flags[3],
        out, buf_stride, total, rank, round);
}

}  // namespace coffin_p2p

#endif  // COFFIN_P2P_COMBINE_DEVICE_INC
