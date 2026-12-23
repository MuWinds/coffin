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

// fp32 计算与残差累加，直接写出 bf16 给下游 bf16x GEMV（零额外 cast 内核）。
__global__ void rms_norm_to_bf16_kernel(const float* __restrict__ x,
                                        const float* __restrict__ w,
                                        uint16_t* __restrict__ y,
                                        int N, long stride, float eps) {
  extern __shared__ float red[];
  const int row = blockIdx.x;
  const int t = threadIdx.x;
  const float* xr = x + static_cast<size_t>(row) * stride;
  float ss = 0.f;
  for (int i = t; i < N; i += blockDim.x) {
    const float v = xr[i];
    ss = fmaf(v, v, ss);
  }
  const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(N) + eps);
  uint16_t* yr = y + static_cast<size_t>(row) * N;
  for (int i = t; i < N; i += blockDim.x) {
    yr[i] = CxScalar<uint16_t>::from_float(xr[i] * inv * w[i]);
  }
}

__global__ void add_rms_norm_to_bf16_kernel(const float* __restrict__ add,
                                            float* __restrict__ x,
                                            const float* __restrict__ w,
                                            uint16_t* __restrict__ y,
                                            int N, long stride, float eps) {
  extern __shared__ float red[];
  const int row = blockIdx.x;
  const int t = threadIdx.x;
  const float* ar = add + static_cast<size_t>(row) * stride;
  float* xr = x + static_cast<size_t>(row) * stride;
  float ss = 0.f;
  for (int i = t; i < N; i += blockDim.x) {
    const float sum = xr[i] + ar[i];
    xr[i] = sum;
    ss = fmaf(sum, sum, ss);
  }
  const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(N) + eps);
  uint16_t* yr = y + static_cast<size_t>(row) * N;
  for (int i = t; i < N; i += blockDim.x) {
    yr[i] = CxScalar<uint16_t>::from_float(xr[i] * inv * w[i]);
  }
}

__global__ void rms_norm_gated_to_bf16_kernel(const float* __restrict__ x,
                                              const float* __restrict__ w,
                                              const float* __restrict__ gate,
                                              uint16_t* __restrict__ y,
                                              int N, float eps) {
  extern __shared__ float red[];
  const int row = blockIdx.x;
  const int t = threadIdx.x;
  const float* xr = x + static_cast<size_t>(row) * N;
  float ss = 0.f;
  for (int i = t; i < N; i += blockDim.x) {
    const float v = xr[i];
    ss = fmaf(v, v, ss);
  }
  const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(N) + eps);
  uint16_t* yr = y + static_cast<size_t>(row) * N;
  const float* gr = gate + static_cast<size_t>(row) * N;
  for (int i = t; i < N; i += blockDim.x) {
    const float gv = gr[i];
    const float silu = gv / (1.f + __expf(-gv));
    yr[i] = CxScalar<uint16_t>::from_float(xr[i] * inv * w[i] * silu);
  }
}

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

extern "C" int coffin_rms_norm_to_bf16(const void* xp, const void* wp, void* y_bf16,
                                       int m, int n, long long pitch, float eps,
                                       void* stream, char* errbuf, int errlen) {
  const cx::Err err{errbuf, errlen};
  if (xp == nullptr || wp == nullptr || y_bf16 == nullptr) {
    return cx::fail(err, "rms_norm_to_bf16 needs non-null x/w/y");
  }
  if (m <= 0 || n <= 0) return cx::fail(err, "rms_norm_to_bf16 got m=%d n=%d", m, n);
  const int threads = rms_threads(n);
  const size_t shmem = static_cast<size_t>(threads) * sizeof(float);
  rms_norm_to_bf16_kernel<<<dim3(static_cast<unsigned>(m)), threads, shmem,
                            reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(xp), static_cast<const float*>(wp),
      static_cast<uint16_t*>(y_bf16), n, pitch, eps);
  return cx::finish(err);
}

extern "C" int coffin_add_rms_norm_to_bf16(const void* addp, void* xp, const void* wp,
                                           void* y_bf16, int m, int n,
                                           long long pitch, float eps, void* stream,
                                           char* errbuf, int errlen) {
  const cx::Err err{errbuf, errlen};
  if (addp == nullptr || xp == nullptr || wp == nullptr || y_bf16 == nullptr) {
    return cx::fail(err, "add_rms_norm_to_bf16 needs non-null add/x/w/y");
  }
  if (m <= 0 || n <= 0) return cx::fail(err, "add_rms_norm_to_bf16 got m=%d n=%d", m, n);
  const int threads = rms_threads(n);
  const size_t shmem = static_cast<size_t>(threads) * sizeof(float);
  add_rms_norm_to_bf16_kernel<<<dim3(static_cast<unsigned>(m)), threads, shmem,
                                reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(addp), static_cast<float*>(xp),
      static_cast<const float*>(wp), static_cast<uint16_t*>(y_bf16), n, pitch, eps);
  return cx::finish(err);
}

extern "C" int coffin_rms_norm_gated_to_bf16(const void* xp, const void* wp,
                                             const void* gatep, void* y_bf16, int m,
                                             int n, float eps, void* stream,
                                             char* errbuf, int errlen) {
  const cx::Err err{errbuf, errlen};
  if (xp == nullptr || wp == nullptr || gatep == nullptr || y_bf16 == nullptr) {
    return cx::fail(err, "rms_norm_gated_to_bf16 needs non-null x/w/gate/y");
  }
  if (m <= 0 || n <= 0) return cx::fail(err, "rms_norm_gated_to_bf16 got m=%d n=%d", m, n);
  const int threads = rms_threads(n);
  const size_t shmem = static_cast<size_t>(threads) * sizeof(float);
  rms_norm_gated_to_bf16_kernel<<<dim3(static_cast<unsigned>(m)), threads, shmem,
                                  reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(xp), static_cast<const float*>(wp),
      static_cast<const float*>(gatep), static_cast<uint16_t*>(y_bf16), n, eps);
  return cx::finish(err);
}

namespace {

// 跨步 gate 版 rms_norm_gated：直接从 fused_d 读 z（跳过 split_qkvzba_f32）。
// 按 (num_v, T) 二维或行内计算 gate_row = (row / num_v) * gate_stride + (row % num_v) * n。
__global__ void rms_norm_gated_strided_kernel(const float* __restrict__ x,
                                              const float* __restrict__ w,
                                              const float* __restrict__ gate,
                                              float* __restrict__ y,
                                              int n, int num_v, long long gate_stride,
                                              float eps) {
  extern __shared__ float red[];
  const int row = static_cast<int>(blockIdx.x);
  const int t = static_cast<int>(threadIdx.x);
  const int tok = row / num_v;
  const int vh = row - tok * num_v;
  const float* xr = x + static_cast<size_t>(row) * n;
  float ss = 0.f;
  for (int i = t; i < n; i += static_cast<int>(blockDim.x)) {
    const float v = xr[i];
    ss = fmaf(v, v, ss);
  }
  const float inv = rsqrtf(block_sum(ss, red) / static_cast<float>(n) + eps);
  float* yr = y + static_cast<size_t>(row) * n;
  const float* gr = gate + static_cast<size_t>(tok) * gate_stride + static_cast<size_t>(vh) * n;
  for (int i = t; i < n; i += static_cast<int>(blockDim.x)) {
    const float gv = gr[i];
    yr[i] = xr[i] * inv * w[i] * (gv / (1.f + __expf(-gv)));
  }
}

}  // namespace

extern "C" int coffin_rms_norm_gated_strided(const void* xp, const void* wp,
                                             const void* gatep, void* yp,
                                             int tokens, int num_v, int dv,
                                             long long gate_stride, float eps,
                                             void* stream, char* errbuf, int errlen) {
  const cx::Err err{errbuf, errlen};
  if (!xp || !wp || !gatep || !yp) {
    return cx::fail(err, "rms_norm_gated_strided needs non-null pointers");
  }
  if (tokens <= 0 || num_v <= 0 || dv <= 0 || gate_stride < static_cast<long long>(num_v) * dv) {
    return cx::fail(err, "rms_norm_gated_strided bad dims");
  }
  const int threads = rms_threads(dv);
  const size_t shmem = static_cast<size_t>(threads) * sizeof(float);
  rms_norm_gated_strided_kernel<<<dim3(static_cast<unsigned>(tokens * num_v)),
                                  threads, shmem, reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(xp), static_cast<const float*>(wp),
      static_cast<const float*>(gatep), static_cast<float*>(yp),
      dv, num_v, gate_stride, eps);
  return cx::finish(err);
}
