// Coffin.cpp -- elementwise / rope / kv-quant C ABI wrappers (port of attn.cu).
//
// Device compilation unit: built by the CoreX clang toolchain. Host-facing
// declarations: include/coffin/corex/corex_abi.h.

#include <cuda_runtime.h>
#include <cstdint>

#include "corex_tensor.h"
#include "attn.cuh"

namespace {

constexpr int CX_SILU_THREADS = 256;

}  // namespace

extern "C" int coffin_silu_mul(const void* gatep, const void* upp, void* outp,
                               long long rows, long long width, long long g_pitch,
                               long long u_pitch, long long o_pitch, int code,
                               void* stream, char* errbuf, int errlen) {
  const cx::Err err{errbuf, errlen};
  if (gatep == nullptr || upp == nullptr || outp == nullptr) {
    return cx::fail(err, "silu_mul needs non-null gate/up/out");
  }
  if (rows <= 0 || width <= 0) return cx::fail(err, "silu_mul got rows=%lld width=%lld",
                                              rows, width);
  const dim3 grid((unsigned)((width + CX_SILU_THREADS - 1) / CX_SILU_THREADS),
                  (unsigned)rows);
  silu_mul_kernel<float><<<grid, CX_SILU_THREADS, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(gatep), static_cast<const float*>(upp),
      static_cast<float*>(outp), (int)width, g_pitch, u_pitch, o_pitch);
  return cx::finish(err);
}

extern "C" int coffin_rope_apply(const void* qp, const void* kp, const void* cosp,
                                 const void* sinp, void* q_outp, void* k_outp,
                                 long long m, long long nh, long long nkv,
                                 long long hd, long long rot, void* stream,
                                 char* errbuf, int errlen) {
  const cx::Err err{errbuf, errlen};
  if (qp == nullptr || kp == nullptr || cosp == nullptr || sinp == nullptr ||
      q_outp == nullptr || k_outp == nullptr) {
    return cx::fail(err, "rope_apply needs non-null q/k/cos/sin/q_out/k_out");
  }
  if (m <= 0 || nh <= 0 || nkv <= 0 || hd <= 0) {
    return cx::fail(err, "rope_apply got m=%lld nh=%lld nkv=%lld hd=%lld", m, nh, nkv, hd);
  }
  if (rot <= 0 || rot > hd || (rot & 1) != 0) {
    return cx::fail(err, "rotary_dim must be even and no wider than a head, got %lld", rot);
  }
  const int threads = hd < 64 ? 64 : (hd > 512 ? 512 : (int)hd);
  const dim3 grid((unsigned)((hd + threads - 1) / threads), (unsigned)m, 2u);
  rope_apply_kernel<float><<<grid, threads, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(qp), static_cast<const float*>(kp),
      static_cast<const float*>(cosp), static_cast<const float*>(sinp),
      static_cast<float*>(q_outp), static_cast<float*>(k_outp), (int)nh, (int)nkv,
      (int)hd, (int)rot);
  return cx::finish(err);
}

extern "C" int coffin_mrope_apply(const void* qp, const void* kp, const void* cosp,
                                 const void* sinp, const void* sections, void* q_outp,
                                 void* k_outp, long long m, long long nh, long long nkv,
                                 long long hd, long long rot, void* stream, char* err,
                                 int errlen) {
  const cx::Err e{err, errlen};
  if (qp == nullptr || kp == nullptr || cosp == nullptr || sinp == nullptr ||
      sections == nullptr || q_outp == nullptr || k_outp == nullptr) {
    return cx::fail(e, "mrope_apply needs non-null q/k/cos/sin/sections/q_out/k_out");
  }
  if (m <= 0 || nh <= 0 || nkv <= 0 || hd <= 0) {
    return cx::fail(e, "mrope_apply got m=%lld nh=%lld nkv=%lld hd=%lld", m, nh, nkv, hd);
  }
  if (rot <= 0 || rot > hd || (rot & 1) != 0) {
    return cx::fail(e, "rotary_dim must be even and no wider than a head, got %lld", rot);
  }
  const int threads = hd < 64 ? 64 : (hd > 512 ? 512 : (int)hd);
  const int heads = nh > nkv ? nh : nkv;
  const dim3 grid((unsigned)heads, (unsigned)m, 2u);
  mrope_apply_kernel<float><<<grid, threads, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(qp), static_cast<const float*>(kp),
      static_cast<const float*>(cosp), static_cast<const float*>(sinp),
      static_cast<float*>(q_outp), static_cast<float*>(k_outp), (int)nh, (int)nkv,
      (int)hd, (int)rot, static_cast<const int64_t*>(sections));
  return cx::finish(e);
}

extern "C" int coffin_kv_quant(const void* xp, void* out_qp, void* out_sp, long long m,
                               long long n, long long pitch, int code, void* stream,
                               char* errbuf, int errlen) {
  const cx::Err err{errbuf, errlen};
  if (xp == nullptr || out_qp == nullptr || out_sp == nullptr) {
    return cx::fail(err, "kv_quant needs non-null x/q/s");
  }
  if (m <= 0 || n <= 0) return cx::fail(err, "kv_quant got M=%lld N=%lld", m, n);
  const long p = pitch > 0 ? pitch : n;
  if (p < n) return cx::fail(err, "row pitch %ld is narrower than the row %lld", p, n);
  const int threads = kv_quant_threads((int)n);
  const size_t shmem = (size_t)threads * sizeof(float);
  kv_quant_kernel<float><<<dim3((unsigned)m), threads, shmem,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(xp), static_cast<int8_t*>(out_qp),
      static_cast<float*>(out_sp), (int)n, p);
  return cx::finish(err);
}
