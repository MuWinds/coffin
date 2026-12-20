// Coffin.cpp -- decode paged attention C ABI wrapper (port of the decode path in
// attn_slice.cu).
//
// Device compilation unit: built by the CoreX clang toolchain. Host-facing
// declarations: include/coffin/corex/corex_abi.h.

#include <cuda_runtime.h>
#include <cstdint>

#include "corex_tensor.h"
#include "attn_slice.cuh"

namespace {

constexpr int CX_ATTN_THREADS = 256;

}  // namespace

extern "C" int coffin_attn_slice(const void* q, const void* gate, const void* kc,
                                 const void* vc, const void* ks, const void* vs,
                                 void* out, const void* slots, int n, int nh, int nkv,
                                 int hd, int rep, float scale, void* stream,
                                 char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (q == nullptr || gate == nullptr || kc == nullptr || vc == nullptr ||
      ks == nullptr || vs == nullptr || out == nullptr) {
    return cx::fail(e, "attn_slice needs non-null q/gate/k/v/ks/vs/out");
  }
  if (n < 0 || nh <= 0 || nkv <= 0 || hd <= 0 || rep <= 0) {
    return cx::fail(e, "attn_slice got n=%d nh=%d nkv=%d hd=%d rep=%d", n, nh, nkv, hd,
                    rep);
  }
  if (n == 0) {
    // Empty history: zero the gated output so the caller sees a defined tensor.
    for (int h = 0; h < nh; ++h)
      for (int d = 0; d < hd; ++d)
        static_cast<float*>(out)[h * hd + d] = 0.f;
    return 0;
  }
  if (slots == nullptr) return cx::fail(e, "attn_slice needs a slots mapping");
  if (nh != nkv * rep) {
    return cx::fail(e, "nh=%d is not nkv=%d times rep=%d", nh, nkv, rep);
  }
  const int threads = hd < CX_ATTN_THREADS ? hd : CX_ATTN_THREADS;
  // scores[n] + reduction scratch[threads]
  const size_t shmem = (size_t)(n + threads) * sizeof(float);
  attn_decode_kernel<<<dim3((unsigned)nh), threads, shmem,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(q), static_cast<const float*>(gate),
      static_cast<const int8_t*>(kc), static_cast<const int8_t*>(vc),
      static_cast<const float*>(ks), static_cast<const float*>(vs),
      static_cast<float*>(out), static_cast<const int64_t*>(slots), n, nh, nkv, hd, rep,
      scale);
  return cx::finish(e);
}

extern "C" int coffin_attn_prefill(const void* q, const void* gate, const void* kc,
                                   const void* vc, const void* ks, const void* vs,
                                   void* out, const void* slots, int q_rows, int nh,
                                   int nkv, int hd, int rep, float scale, void* stream,
                                   char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (q == nullptr || gate == nullptr || kc == nullptr || vc == nullptr || ks == nullptr ||
      vs == nullptr || out == nullptr || slots == nullptr) {
    return cx::fail(e, "attn_prefill needs non-null q/gate/kc/vc/ks/vs/out/slots");
  }
  if (q_rows <= 0 || nh <= 0 || nkv <= 0 || hd <= 0) {
    return cx::fail(e, "attn_prefill got q_rows=%d nh=%d nkv=%d hd=%d", q_rows, nh, nkv, hd);
  }
  if (rep <= 0 || rep > nh) return cx::fail(e, "attn_prefill rep=%d invalid", rep);
  if (nh != nkv * rep) {
    return cx::fail(e, "nh=%d is not nkv=%d times rep=%d", nh, nkv, rep);
  }
  const int threads = hd < CX_ATTN_THREADS ? hd : CX_ATTN_THREADS;
  // scores[q_rows] + reduction scratch[threads]（每个 block 前缀长度 ≤ q_rows）
  const size_t smem = (size_t)(q_rows + threads) * sizeof(float);
  attn_prefill_kernel<<<dim3((unsigned)nh, (unsigned)q_rows), threads, smem,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(q), static_cast<const float*>(gate),
      static_cast<const int8_t*>(kc), static_cast<const int8_t*>(vc),
      static_cast<const float*>(ks), static_cast<const float*>(vs),
      static_cast<float*>(out), static_cast<const int64_t*>(slots), q_rows, nh, nkv, hd, rep,
      scale);
  return cx::finish(e);
}
