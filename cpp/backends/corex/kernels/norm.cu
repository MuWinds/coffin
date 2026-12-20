// Coffin.cpp -- RMSNorm family C ABI wrappers (port of norm.cu).
//
// Device compilation unit: built by the CoreX clang toolchain. The host-facing
// declarations live in include/coffin/corex/corex_abi.h.

#include <cuda_runtime.h>
#include <cstdint>

#include "corex_tensor.h"
#include "norm.cuh"

namespace {

constexpr int CX_MAX_THREADS = 1024;

}  // namespace

extern "C" int coffin_rms_norm(const void* xp, const void* wp, void* yp, int m, int n,
                               long long pitch, float eps, int code, void* stream,
                               char* errbuf, int errlen) {
  const cx::Err err{errbuf, errlen};
  if (xp == nullptr || wp == nullptr || yp == nullptr) {
    return cx::fail(err, "rms_norm needs non-null x/w/y");
  }
  if (m <= 0 || n <= 0) return cx::fail(err, "rms_norm got m=%d n=%d", m, n);
  const int threads = rms_threads(n);
  const size_t shmem = (size_t)threads * sizeof(float);
  rms_norm_kernel<float><<<dim3((unsigned)m), threads, shmem,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(xp), static_cast<const float*>(wp),
      static_cast<float*>(yp), n, pitch, eps);
  return cx::finish(err);
}

extern "C" int coffin_add_rms_norm(const void* addp, void* xp, const void* wp, void* yp,
                                   int m, int n, long long pitch, float eps, int code,
                                   void* stream, char* errbuf, int errlen) {
  const cx::Err err{errbuf, errlen};
  if (addp == nullptr || xp == nullptr || wp == nullptr || yp == nullptr) {
    return cx::fail(err, "add_rms_norm needs non-null add/x/w/y");
  }
  if (m <= 0 || n <= 0) return cx::fail(err, "add_rms_norm got m=%d n=%d", m, n);
  const int threads = rms_threads(n);
  const size_t shmem = (size_t)threads * sizeof(float);
  add_rms_norm_kernel<float><<<dim3((unsigned)m), threads, shmem,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(addp), static_cast<float*>(xp),
      static_cast<const float*>(wp), static_cast<float*>(yp), n, pitch, eps);
  return cx::finish(err);
}

extern "C" int coffin_rms_norm_gated(const void* xp, const void* wp, const void* gatep,
                                     void* yp, int m, int n, float eps, int code,
                                     void* stream, char* errbuf, int errlen) {
  const cx::Err err{errbuf, errlen};
  if (xp == nullptr || wp == nullptr || gatep == nullptr || yp == nullptr) {
    return cx::fail(err, "rms_norm_gated needs non-null x/w/gate/y");
  }
  if (m <= 0 || n <= 0) return cx::fail(err, "rms_norm_gated got m=%d n=%d", m, n);
  const int threads = rms_threads(n);
  const size_t shmem = (size_t)threads * sizeof(float);
  rms_norm_gated_kernel<float><<<dim3((unsigned)m), threads, shmem,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(xp), static_cast<const float*>(wp),
      static_cast<const float*>(gatep), static_cast<float*>(yp), n, eps);
  return cx::finish(err);
}
