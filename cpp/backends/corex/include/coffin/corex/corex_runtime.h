// Coffin.cpp -- CoreX host runtime: minimal RAII wrapper over the cudart-compatible
// ABI (CoreX ships a CUDA-runtime-compatible libcudart; see coffin/cxrt/driver.py).
//
// This header is compiled by the host C++ compiler when COFFIN_HAVE_COREX is on.
// It deliberately does NOT include <cuda_runtime.h>: the entry points are plain
// extern "C" declarations matching the runtime ABI, mirroring how cxrt/driver.py
// binds the same symbols through ctypes. The actual device kernels live under
// backends/corex/kernels and are built by the CoreX toolchain.
//
// Constraints:
//   * every device allocation is RAII-owned; copies/syncs are explicit;
//   * the host layer never touches device memory outside the owned buffers;
//   * null/empty inputs are rejected before any allocation.

#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>

namespace coffin {
namespace corex {

//: Opaque stream handle (mirrors CUDA's cudaStream_t).
typedef struct CXstream_st* CXstream;

//: cudaMemcpyKind values, copied from the CUDA runtime ABI that CoreX keeps.
enum CxMemcpyKind {
  CX_MEMCPY_HOST_TO_DEVICE = 1,
  CX_MEMCPY_DEVICE_TO_HOST = 2,
  CX_MEMCPY_DEVICE_TO_DEVICE = 3,
};

namespace detail {

#ifdef __cplusplus
extern "C" {
#endif

int cudaMalloc(void** ptr, size_t bytes);
int cudaFree(void* ptr);
int cudaMemcpy(void* dst, const void* src, size_t bytes, int kind);
int cudaStreamCreate(CXstream* stream);
int cudaStreamDestroy(CXstream stream);
int cudaStreamSynchronize(CXstream stream);
int cudaDeviceSynchronize();
int cudaGetDeviceCount(int* count);
const char* cudaGetErrorString(int rc);

#ifdef __cplusplus
}
#endif

}  // namespace detail

//: Thrown when the runtime cannot allocate, copy, or the kernel reports an error.
class CxError : public std::runtime_error {
 public:
  explicit CxError(const std::string& msg) : std::runtime_error(msg) {}
};

//: Resolve the driver return code into a message; throw CxError when non-zero.
inline void checkCx(int rc, const char* what) {
  if (rc != 0) {
    const char* msg = detail::cudaGetErrorString(rc);
    throw CxError(std::string(what) + " -> " + (msg ? msg : "unknown error") +
                  " (code " + std::to_string(rc) + ")");
  }
}

//: One CoreX device handle. Owns a non-default stream used by every kernel
//: launched through this backend. Construction probes the driver; opening the
//: device is deferred to the constructor (probe does not touch device state at
//: import time, matching cxrt/driver.py).
class CxDevice {
 public:
  CxDevice() {
    int count = 0;
    checkCx(detail::cudaGetDeviceCount(&count), "cudaGetDeviceCount");
    if (count <= 0) throw CxError("no CoreX device visible");
    count_ = count;
    checkCx(detail::cudaStreamCreate(&stream_), "cudaStreamCreate");
  }

  ~CxDevice() {
    if (stream_ != nullptr) {
      detail::cudaStreamDestroy(stream_);
      stream_ = nullptr;
    }
  }

  CxDevice(const CxDevice&) = delete;
  CxDevice& operator=(const CxDevice&) = delete;

  //: Stream handle passed to kernel entries; nullptr would mean the default
  //: stream, but this device owns an explicit non-default stream.
  CXstream stream() const { return stream_; }
  int device_count() const { return count_; }

  //: Block until all work on the owned stream has completed.
  void synchronize() { checkCx(detail::cudaStreamSynchronize(stream_), "cudaStreamSynchronize"); }

 private:
  int count_ = 0;
  CXstream stream_ = nullptr;
};

//: RAII-owned device allocation. Movable, non-copyable.
class CxDeviceBuffer {
 public:
  CxDeviceBuffer() = default;

  //: Allocate `bytes` on the device. Throws CxError on failure.
  explicit CxDeviceBuffer(size_t bytes) : bytes_(bytes) {
    if (bytes == 0) return;
    checkCx(detail::cudaMalloc(&ptr_, bytes_), "cudaMalloc");
  }

  ~CxDeviceBuffer() { release(); }

  CxDeviceBuffer(const CxDeviceBuffer&) = delete;
  CxDeviceBuffer& operator=(const CxDeviceBuffer&) = delete;

  CxDeviceBuffer(CxDeviceBuffer&& other) noexcept
      : ptr_(other.ptr_), bytes_(other.bytes_) {
    other.ptr_ = nullptr;
    other.bytes_ = 0;
  }

  CxDeviceBuffer& operator=(CxDeviceBuffer&& other) noexcept {
    if (this != &other) {
      release();
      ptr_ = other.ptr_;
      bytes_ = other.bytes_;
      other.ptr_ = nullptr;
      other.bytes_ = 0;
    }
    return *this;
  }

  //: Device pointer, or nullptr for an empty buffer.
  void* ptr() const { return ptr_; }
  size_t bytes() const { return bytes_; }

  void copy_host_to_device(const void* host, size_t bytes) {
    if (bytes == 0) return;
    if (ptr_ == nullptr) throw CxError("copy into empty device buffer");
    checkCx(detail::cudaMemcpy(ptr_, host, bytes, CX_MEMCPY_HOST_TO_DEVICE),
            "cudaMemcpy HostToDevice");
  }

  void copy_device_to_host(void* host, size_t bytes) const {
    if (bytes == 0) return;
    if (ptr_ == nullptr) throw CxError("copy from empty device buffer");
    checkCx(detail::cudaMemcpy(host, ptr_, bytes, CX_MEMCPY_DEVICE_TO_HOST),
            "cudaMemcpy DeviceToHost");
  }

 private:
  void release() {
    if (ptr_ != nullptr) {
      detail::cudaFree(ptr_);
      ptr_ = nullptr;
      bytes_ = 0;
    }
  }

  void* ptr_ = nullptr;
  size_t bytes_ = 0;
};

}  // namespace corex
}  // namespace coffin
