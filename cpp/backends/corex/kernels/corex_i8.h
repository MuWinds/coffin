// Coffin.cpp -- int8 weight wide-load primitive (port of corex_i8.h).
//
// W is the number of adjacent columns held by a thread; widths 1/2/4/8/16 are
// supported. Words are unsigned: arithmetic right shift on a signed word would
// sign-extend the high byte into the next.

#pragma once

#include <cstdint>

template <int W>
struct CxWideWord;

template <>
struct CxWideWord<1> {
  using type = uint8_t;
  static constexpr int kLoads = 1;
};
template <>
struct CxWideWord<2> {
  using type = uint16_t;
  static constexpr int kLoads = 1;
};
template <>
struct CxWideWord<4> {
  using type = uint32_t;
  static constexpr int kLoads = 1;
};
template <>
struct CxWideWord<8> {
  using type = uint64_t;
  static constexpr int kLoads = 1;
};
template <>
struct CxWideWord<16> {
  using type = uint64_t;
  static constexpr int kLoads = 2;
};

// @brief Read W adjacent signed int8 bytes from `p` (W-aligned).
template <int W>
__device__ __forceinline__ void cx_load_i8_row(const int8_t* __restrict__ p,
                                               int8_t (&out)[W]) {
  using LT = typename CxWideWord<W>::type;
  constexpr int kLoads = CxWideWord<W>::kLoads;
  constexpr int kPer = (int)sizeof(LT);
#pragma unroll
  for (int i = 0; i < kLoads; ++i) {
    const LT word = *reinterpret_cast<const LT*>(p + i * kPer);
#pragma unroll
    for (int b = 0; b < kPer; ++b) {
      out[i * kPer + b] = (int8_t)((word >> (8 * b)) & 0xff);
    }
  }
}
