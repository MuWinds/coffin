// Coffin.cpp -- data types and bf16/fp16 <-> fp32 conversion helpers.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>

namespace coffin {

enum class DType : uint8_t { F32, BF16, F16, I8, I32, I64, U8 };

size_t dtype_size(DType dt);
const char* dtype_name(DType dt);
DType dtype_from_name(const std::string& name);  // throws std::invalid_argument

// IEEE-754 binary32 <-> bfloat16 (round to nearest even).
uint16_t f32_to_bf16(float v);
float bf16_to_f32(uint16_t v);
// IEEE-754 binary32 <-> binary16 (round to nearest even).
uint16_t f32_to_f16(float v);
float f16_to_f32(uint16_t v);

// Element access on a raw typed buffer.
float to_f32(const void* data, DType dt, int64_t i);
void from_f32(float v, void* data, DType dt, int64_t i);

// Numerically stable silu / sigmoid helpers shared by the kernel implementations.
inline float sigmoid_f32(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float silu_f32(float x) { return x * sigmoid_f32(x); }

}  // namespace coffin