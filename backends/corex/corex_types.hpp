// @file corex_types.hpp
// @brief Device buffers / cached weights / small shape heuristics shared by
//        every CoreX translation unit.

#pragma once

#include "corex_common.hpp"

#ifdef COFFIN_HAVE_COREX

namespace coffin {
namespace corex_detail {

using namespace corex;

constexpr int CX_ERR_LEN = 512;
constexpr int64_t CX_LIB_MAX_N = 131072;  // libcublas row-chunk ceiling (lm_head=248320)

inline bool env_flag_default(const char* name, bool def) {
  const char* v = std::getenv(name);
  if (v == nullptr || *v == '\0') return def;
  return (*v != '0' && *v != 'n' && *v != 'N' && *v != 'f' && *v != 'F');
}

struct CxErrBuf {
  char buf[CX_ERR_LEN] = {0};

  void check(int rc, const char* op) {
    if (rc != 0) {
      const std::string msg = buf[0] ? buf : std::string("unknown failure");
      throw corex::CxError(std::string("CoreX ") + op + ": " + msg);
    }
  }
};

// Grow-only device buffer slot.
struct GrowBuf {
  corex::CxDeviceBuffer buf;
  size_t cap = 0;

  corex::CxDeviceBuffer& ensure(size_t bytes) {
    if (cap >= bytes) return buf;
    buf = corex::CxDeviceBuffer(bytes);
    cap = bytes;
    return buf;
  }

  void* ptr(size_t bytes) { return ensure(bytes).ptr(); }
};

struct CachedWeight {
  corex::CxDeviceBuffer w;
  corex::CxDeviceBuffer s;  // empty for dense
  mutable corex::CxDeviceBuffer w_kn;   // [K, N] transposed cache for BI-V100 NT/NN prefill
  mutable corex::CxDeviceBuffer w4;     // [N, K/8] uint32 ATG 4-bit dyadic cache for decode
  mutable corex::CxDeviceBuffer w4_gs;  // [N, K/128] fp16 group scales (row scale folded)
  int64_t n = 0;
  int64_t k = 0;
  bool quantized = false;
};

inline int pick_attn_split(int64_t ctx_len, int64_t nh, int sm_count) {
  if (ctx_len < 256) return 1;
  int target_blocks = sm_count * 4;
  int split = static_cast<int>((target_blocks + nh - 1) / std::max<int64_t>(1, nh));
  if (split < 2) split = 2;
  if (split > 16) split = 16;
  const int max_by_len = static_cast<int>(std::max<int64_t>(1, ctx_len / 128));
  if (split > max_by_len) split = max_by_len;
  return std::max(1, split);
}

}  // namespace corex_detail
}  // namespace coffin

#endif  // COFFIN_HAVE_COREX
