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

//: Opaque stream / event handles (mirrors CUDA's cudaStream_t / cudaEvent_t).
typedef struct CXstream_st* CXstream;
typedef struct CXevent_st* CXevent;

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
int cudaMallocHost(void** ptr, size_t bytes);
int cudaFreeHost(void* ptr);
int cudaMemcpy(void* dst, const void* src, size_t bytes, int kind);
int cudaMemcpyAsync(void* dst, const void* src, size_t bytes, int kind, CXstream stream);
int cudaMemcpyPeerAsync(void* dst, int dstDevice, const void* src, int srcDevice,
                        size_t bytes, CXstream stream);
int cudaMemsetAsync(void* dst, int value, size_t bytes, CXstream stream);
int cudaStreamCreate(CXstream* stream);
int cudaStreamDestroy(CXstream stream);
int cudaStreamSynchronize(CXstream stream);
int cudaEventCreate(CXevent* event);
int cudaEventCreateWithFlags(CXevent* event, unsigned int flags);
int cudaEventDestroy(CXevent event);
int cudaEventRecord(CXevent event, CXstream stream);
int cudaEventSynchronize(CXevent event);
int cudaEventElapsedTime(float* ms, CXevent start, CXevent end);
int cudaDeviceSynchronize();
int cudaMemGetInfo(size_t* free_bytes, size_t* total_bytes);
int cudaGetDeviceCount(int* count);
int cudaGetDevice(int* device);
int cudaSetDevice(int device);
int cudaDeviceCanAccessPeer(int* canAccessPeer, int device, int peerDevice);
int cudaDeviceEnablePeerAccess(int peerDevice, unsigned int flags);
int cudaHostAlloc(void** pHost, size_t size, unsigned int flags);
int cudaHostGetDevicePointer(void** pDevice, void* pHost, unsigned int flags);
int cudaStreamWaitEvent(CXstream stream, CXevent event, unsigned int flags);
int cudaDeviceGetAttribute(int* value, int attr, int device);
const char* cudaGetErrorString(int rc);

#ifdef __cplusplus
}
#endif

}  // namespace detail

//: cudaDevAttrMultiProcessorCount in CUDA runtime ABI (BI-V100 reports 16).
constexpr int CX_DEV_ATTR_SM_COUNT = 16;
constexpr unsigned int CX_HOST_ALLOC_PORTABLE = 0x01;
constexpr unsigned int CX_HOST_ALLOC_MAPPED = 0x02;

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
  explicit CxDevice(int dev_id = -1) {
    int count = 0;
    checkCx(detail::cudaGetDeviceCount(&count), "cudaGetDeviceCount");
    if (count <= 0) throw CxError("no CoreX device visible");
    count_ = count;
    if (dev_id >= 0) {
      checkCx(detail::cudaSetDevice(dev_id), "cudaSetDevice");
      dev_id_ = dev_id;
    } else {
      int cur = 0;
      if (detail::cudaGetDevice(&cur) == 0) dev_id_ = cur;
    }
    checkCx(detail::cudaStreamCreate(&stream_), "cudaStreamCreate");
    int sms = 0;
    if (detail::cudaDeviceGetAttribute(&sms, CX_DEV_ATTR_SM_COUNT, dev_id_) == 0 && sms > 0) {
      sm_count_ = sms;
    }
  }

  ~CxDevice() {
    if (stream_ != nullptr) {
      detail::cudaSetDevice(dev_id_);
      detail::cudaStreamDestroy(stream_);
      stream_ = nullptr;
    }
  }

  CxDevice(const CxDevice&) = delete;
  CxDevice& operator=(const CxDevice&) = delete;

  //: Stream handle passed to kernel entries; nullptr would mean the default
  //: stream, but this device owns an explicit non-default stream.
  CXstream stream() const { return stream_; }
  int device_id() const { return dev_id_; }
  int device_count() const { return count_; }
  int sm_count() const { return sm_count_; }

  //: Block until all work on the owned stream has completed.
  void synchronize() {
    detail::cudaSetDevice(dev_id_);
    checkCx(detail::cudaStreamSynchronize(stream_), "cudaStreamSynchronize");
  }

 private:
  int dev_id_ = 0;
  int count_ = 0;
  int sm_count_ = 16;  // BI-V100 default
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

  void copy_host_to_device_async(const void* host, size_t bytes, CXstream stream) {
    if (bytes == 0) return;
    if (ptr_ == nullptr) throw CxError("copy into empty device buffer");
    checkCx(detail::cudaMemcpyAsync(ptr_, host, bytes, CX_MEMCPY_HOST_TO_DEVICE, stream),
            "cudaMemcpyAsync HostToDevice");
  }

  void copy_device_to_host_async(void* host, size_t bytes, CXstream stream) const {
    if (bytes == 0) return;
    if (ptr_ == nullptr) throw CxError("copy from empty device buffer");
    checkCx(detail::cudaMemcpyAsync(host, ptr_, bytes, CX_MEMCPY_DEVICE_TO_HOST, stream),
            "cudaMemcpyAsync DeviceToHost");
  }

  void copy_device_to_device_async(const void* src, size_t bytes, CXstream stream) {
    if (bytes == 0) return;
    if (ptr_ == nullptr) throw CxError("copy into empty device buffer");
    checkCx(detail::cudaMemcpyAsync(ptr_, src, bytes, CX_MEMCPY_DEVICE_TO_DEVICE, stream),
            "cudaMemcpyAsync DeviceToDevice");
  }

  void zero_async(size_t bytes, CXstream stream) {
    if (bytes == 0) return;
    if (ptr_ == nullptr) throw CxError("memset empty device buffer");
    checkCx(detail::cudaMemsetAsync(ptr_, 0, bytes, stream), "cudaMemsetAsync");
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

//: RAII pinned host allocation to avoid per-copy page pinning overhead.
class CxPinnedBuffer {
 public:
  CxPinnedBuffer() = default;
  explicit CxPinnedBuffer(size_t bytes, unsigned flags = 0) : bytes_(bytes) {
    if (bytes == 0) return;
    if (flags)
      checkCx(detail::cudaHostAlloc(&ptr_, bytes_, flags), "cudaHostAlloc");
    else
      checkCx(detail::cudaMallocHost(&ptr_, bytes_), "cudaMallocHost");
  }
  ~CxPinnedBuffer() { release(); }

  CxPinnedBuffer(const CxPinnedBuffer&) = delete;
  CxPinnedBuffer& operator=(const CxPinnedBuffer&) = delete;
  CxPinnedBuffer(CxPinnedBuffer&& other) noexcept
      : ptr_(other.ptr_), bytes_(other.bytes_) {
    other.ptr_ = nullptr;
    other.bytes_ = 0;
  }
  CxPinnedBuffer& operator=(CxPinnedBuffer&& other) noexcept {
    if (this != &other) {
      release();
      ptr_ = other.ptr_;
      bytes_ = other.bytes_;
      other.ptr_ = nullptr;
      other.bytes_ = 0;
    }
    return *this;
  }

  void* ptr() const { return ptr_; }
  size_t bytes() const { return bytes_; }

 private:
  void release() {
    if (ptr_ != nullptr) {
      detail::cudaFreeHost(ptr_);
      ptr_ = nullptr;
      bytes_ = 0;
    }
  }

  void* ptr_ = nullptr;
  size_t bytes_ = 0;
};

}  // namespace corex
}  // namespace coffin
