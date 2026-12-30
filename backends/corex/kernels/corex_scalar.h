// Coffin.cpp -- CoreX device scalar conversions (port of corex_scalar.h).
//
// bf16 is carried in a uint16_t bit container; conversion goes through bit
// shifts, no bf16 header. Accumulation is fp32. The C++ engine holds fp32
// activations, so the float instantiation is the one used on the hot path;
// the int8 instantiation mirrors the W8A16 weight reading.

#pragma once

#include <cstdint>

// @brief Conversion between a storage type and fp32.
template <typename T>
struct CxScalar;

template <>
struct CxScalar<uint16_t> {
  static __device__ __forceinline__ float to_float(uint16_t v) {
    return __uint_as_float(((unsigned)v) << 16);
  }

  static __device__ __forceinline__ uint16_t from_float(float v) {
    unsigned u = __float_as_uint(v);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(u >> 16);
  }
};

template <>
struct CxScalar<float> {
  static __device__ __forceinline__ float to_float(float v) { return v; }
  static __device__ __forceinline__ float from_float(float v) { return v; }
};

template <>
struct CxScalar<int8_t> {
  static __device__ __forceinline__ float to_float(int8_t v) { return (float)v; }
  static __device__ __forceinline__ int8_t from_float(float v) { return (int8_t)v; }
};
