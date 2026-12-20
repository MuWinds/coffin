// Coffin.cpp -- depthwise causal conv1d + SiLU C ABI wrappers (port of conv.cu).
//
// Device compilation unit: built by the CoreX clang toolchain. Host-facing
// declarations: include/coffin/corex/corex_abi.h.

#include <cuda_runtime.h>
#include <cstdint>

#include "corex_tensor.h"
#include "conv.cuh"

namespace {

constexpr int CX_CONV_THREADS = 256;

}  // namespace

extern "C" int coffin_conv1d_silu(const void* w, const void* x, void* state, void* out,
                                  int C, void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (w == nullptr || x == nullptr || state == nullptr || out == nullptr) {
    return cx::fail(e, "conv1d_silu needs non-null w/x/state/out");
  }
  if (C <= 0) return cx::fail(e, "conv1d_silu got C=%d", C);
  const dim3 grid((unsigned)((C + CX_CONV_THREADS - 1) / CX_CONV_THREADS), 1u);
  conv1d_silu_kernel<float><<<grid, CX_CONV_THREADS, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(w), static_cast<const float*>(x),
      static_cast<float*>(state), static_cast<float*>(out), C, C, C * CONV_STATE, C);
  return cx::finish(e);
}

extern "C" int coffin_conv1d_silu_seq(const void* w, const void* x, void* state,
                                      void* out, int T, int C, long long ldx,
                                      void* stream, char* err, int errlen) {
  const cx::Err e{err, errlen};
  if (w == nullptr || x == nullptr || state == nullptr || out == nullptr) {
    return cx::fail(e, "conv1d_silu_seq needs non-null w/x/state/out");
  }
  if (T <= 0 || C <= 0) return cx::fail(e, "conv1d_silu_seq got T=%d C=%d", T, C);
  if (ldx < C) return cx::fail(e, "activation row pitch %lld is narrower than %d", ldx, C);
  int nseg = 0;
  const int seg = conv_seg_len(T, nseg);
  const dim3 grid((unsigned)((C + CX_CONV_THREADS - 1) / CX_CONV_THREADS),
                  (unsigned)nseg);
  conv1d_silu_seq_kernel<float><<<grid, CX_CONV_THREADS, 0,
      reinterpret_cast<cudaStream_t>(stream)>>>(
      static_cast<const float*>(w), static_cast<const float*>(x),
      static_cast<float*>(state), static_cast<float*>(out), C, T, (int)ldx, seg);
  return cx::finish(e);
}
