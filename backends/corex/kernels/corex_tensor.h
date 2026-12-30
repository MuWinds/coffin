// Coffin.cpp -- CoreX device-side shared view / error ABI.
//
// Ported from coffin/backends/corex/kernels/cx_tensor.h and coffin/cxrt/dtypes.py.
// Included only by device compilation units (.cu / .cuh), which pull in
// <cuda_runtime.h> first. The host-side ABI declarations live in
// include/coffin/corex/corex_abi.h.
//
// ABI convention: every extern "C" entry returns 0 on success, 1 on bad
// geometry, 2 on launch failure; the last two parameters are (char* err,
// int errlen). Pointers cross as void*; pointee type has no ABI meaning.

#pragma once

#include <cstdarg>
#include <cstdint>
#include <cstdio>

namespace cx {

//: Cross-language dtype codes (must match coffin/cxrt/dtypes.py and the host
//: corex_abi.h CxDType enum).
enum DType : int {
  kF32 = 0,
  kBF16 = 1,
  kI8 = 2,
  kI32 = 3,
  kI64 = 4,
  kU8 = 5,
  kU16 = 6,
  kU32 = 7,
};

//: Caller-provided error buffer.
struct Err {
  char* buf;
  int len;

  bool writable() const { return buf != nullptr && len > 0; }
};

//: Write a message into the error buffer and return the failure code 1.
inline int fail(const Err& err, const char* fmt, ...) {
  if (err.writable()) {
    va_list args;
    va_start(args, fmt);
    vsnprintf(err.buf, (size_t)err.len, fmt, args);
    va_end(args);
  }
  return 1;
}

//: Check whether the last kernel launch failed; bring the driver message back.
inline int finish(const Err& err) {
  const cudaError_t code = cudaGetLastError();
  if (code == cudaSuccess) return 0;
  if (err.writable()) {
    snprintf(err.buf, (size_t)err.len, "kernel launch failed: %s (%d)",
             cudaGetErrorString(code), (int)code);
  }
  cudaGetLastError();  // clear sticky error so the next entry is not misreported
  return 2;
}

//: Non-owning two-dimensional view: pointer + shape + pitch + dtype.
struct Tensor {
  void* data;
  int64_t rows;
  int64_t cols;
  int64_t pitch;  // row pitch in elements; >= cols
  DType dtype;

  static Tensor matrix(void* data_, int64_t rows_, int64_t cols_, int64_t pitch_,
                       DType dtype_) {
    return Tensor{data_, rows_, cols_, pitch_ > 0 ? pitch_ : cols_, dtype_};
  }

  int64_t itemsize() const {
    switch (dtype) {
      case kF32: case kI32: case kU32: return 4;
      case kBF16: case kU16: return 2;
      case kI8: case kU8: return 1;
      case kI64: return 8;
    }
    return 0;
  }
};

}  // namespace cx
