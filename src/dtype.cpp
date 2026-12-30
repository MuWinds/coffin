#include "coffin/dtype.hpp"

#include <cstring>
#include <stdexcept>

namespace coffin {

size_t dtype_size(DType dt) {
  switch (dt) {
    case DType::F32: return 4;
    case DType::BF16: return 2;
    case DType::F16: return 2;
    case DType::I8: return 1;
    case DType::I32: return 4;
    case DType::I64: return 8;
    case DType::U8: return 1;
  }
  throw std::runtime_error("unknown dtype");
}

const char* dtype_name(DType dt) {
  switch (dt) {
    case DType::F32: return "f32";
    case DType::BF16: return "bf16";
    case DType::F16: return "f16";
    case DType::I8: return "i8";
    case DType::I32: return "i32";
    case DType::I64: return "i64";
    case DType::U8: return "u8";
  }
  return "?";
}

DType dtype_from_name(const std::string& name) {
  if (name == "f32" || name == "float32" || name == "F32" || name == "torch.float32") return DType::F32;
  if (name == "bf16" || name == "bfloat16" || name == "BF16" || name == "torch.bfloat16") return DType::BF16;
  if (name == "f16" || name == "float16" || name == "F16" || name == "torch.float16") return DType::F16;
  if (name == "i8" || name == "int8" || name == "I8" || name == "torch.int8") return DType::I8;
  if (name == "i32" || name == "int32" || name == "I32" || name == "torch.int32") return DType::I32;
  if (name == "i64" || name == "int64" || name == "I64" || name == "torch.int64") return DType::I64;
  if (name == "u8" || name == "uint8" || name == "U8" || name == "torch.uint8") return DType::U8;
  if (name == "bool" || name == "BOOL" || name == "torch.bool") return DType::U8;
  throw std::invalid_argument("unknown dtype name: " + name);
}

uint16_t f32_to_bf16(float v) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  if ((u & 0x7f800000u) == 0x7f800000u) {
    // Inf / NaN: keep top 16 bits (set quiet bit for NaN payloads).
    if (u & 0x007fffffu) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    return static_cast<uint16_t>(u >> 16);
  }
  uint32_t rounding_bias = 0x00007fffu + ((u >> 16) & 1u);
  u += rounding_bias;
  return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t v) {
  uint32_t u = static_cast<uint32_t>(v) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

float f16_to_f32(uint16_t h) {
  uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t u;
  if (exp == 0) {
    if (mant == 0) {
      u = sign;
    } else {
      // subnormal: normalise
      int e = -1;
      do {
        ++e;
        mant <<= 1;
      } while ((mant & 0x400u) == 0);
      mant &= 0x3FFu;
      u = sign | (static_cast<uint32_t>(127 - 15 - e) << 23) | (mant << 13);
    }
  } else if (exp == 0x1F) {
    u = sign | 0x7f800000u | (mant << 13);
  } else {
    u = sign | ((exp + 127 - 15) << 23) | (mant << 13);
  }
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

uint16_t f32_to_f16(float v) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  uint32_t sign = (u >> 16) & 0x8000u;
  uint32_t abs = u & 0x7fffffffu;
  if (abs >= 0x7f800000u) {  // Inf / NaN
    if (abs > 0x7f800000u) return static_cast<uint16_t>(sign | 0x7e00u | ((abs >> 13) & 0x3ffu));
    return static_cast<uint16_t>(sign | 0x7c00u);
  }
  if (abs >= 0x477ff000u) {  // overflow -> Inf (also covers rounding to Inf)
    return static_cast<uint16_t>(sign | 0x7c00u);
  }
  if (abs < 0x38800000u) {  // subnormal range
    if (abs < 0x33000000u) return static_cast<uint16_t>(sign);  // underflow
    uint32_t exp = abs >> 23;
    uint32_t mant = (abs & 0x7fffffu) | 0x800000u;
    uint32_t shift = 126 - exp;  // 126 - (140 - 14)
    uint32_t half = 1u << (shift - 1);
    uint32_t rounded = (mant + half + ((mant >> shift) & 1u) - 1u) >> shift;
    if (rounded >= 0x400u) return static_cast<uint16_t>(sign | 0x0400u);
    return static_cast<uint16_t>(sign | rounded);
  }
  uint32_t exp = (abs >> 23) - 127 + 15;
  uint32_t mant = abs & 0x7fffffu;
  uint32_t half = 0x1000u;
  uint32_t rounded = mant + half - 1u + ((mant >> 13) & 1u);
  uint32_t h = (rounded >> 13) & 0x3ffu;
  if (rounded >= 0x800000u) {
    ++exp;
    h = 0;
  }
  if (exp >= 0x1f) return static_cast<uint16_t>(sign | 0x7c00u);
  return static_cast<uint16_t>(sign | (exp << 10) | h);
}

float to_f32(const void* data, DType dt, int64_t i) {
  switch (dt) {
    case DType::F32: return reinterpret_cast<const float*>(data)[i];
    case DType::BF16: return bf16_to_f32(reinterpret_cast<const uint16_t*>(data)[i]);
    case DType::F16: return f16_to_f32(reinterpret_cast<const uint16_t*>(data)[i]);
    case DType::I8: return static_cast<float>(reinterpret_cast<const int8_t*>(data)[i]);
    case DType::I32: return static_cast<float>(reinterpret_cast<const int32_t*>(data)[i]);
    case DType::I64: return static_cast<float>(reinterpret_cast<const int64_t*>(data)[i]);
    case DType::U8: return static_cast<float>(reinterpret_cast<const uint8_t*>(data)[i]);
  }
  return 0.0f;
}

void from_f32(float v, void* data, DType dt, int64_t i) {
  switch (dt) {
    case DType::F32: reinterpret_cast<float*>(data)[i] = v; break;
    case DType::BF16: reinterpret_cast<uint16_t*>(data)[i] = f32_to_bf16(v); break;
    case DType::F16: reinterpret_cast<uint16_t*>(data)[i] = f32_to_f16(v); break;
    case DType::I8: reinterpret_cast<int8_t*>(data)[i] = static_cast<int8_t>(v); break;
    case DType::I32: reinterpret_cast<int32_t*>(data)[i] = static_cast<int32_t>(v); break;
    case DType::I64: reinterpret_cast<int64_t*>(data)[i] = static_cast<int64_t>(v); break;
    case DType::U8: reinterpret_cast<uint8_t*>(data)[i] = static_cast<uint8_t>(v); break;
  }
}

}  // namespace coffin