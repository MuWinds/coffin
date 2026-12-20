// Coffin.cpp -- HIP backend factory + host wrapper.
//
// Module: coffin/engine。Backend 接口吃的是 host 指针；本文件在 COFFIN_HAVE_HIP
// 打开时，按 host 标识把权重常驻设备缓存，激活缓冲按需扩容复用，再启动 kernel、
// 拷出输出。
//
// Constraints:
//   * COFFIN_HAVE_HIP 关闭时，本 TU 不包含任何 HIP 头，工厂返回 nullptr 并给出
//     可操作的诊断；默认 g++ 构建不依赖 HIP SDK。
//   * C++17、零第三方依赖；异常安全：RAII 缓冲在抛出时释放 device 内存。
//   * 数值口径与 src/backend_cpu.cpp 对齐。

#include "coffin/backend_accel.hpp"
#include "coffin/ops.hpp"
#include "coffin/weight_cache.hpp"

#ifdef COFFIN_HAVE_HIP

#include <hip/hip_runtime.h>

#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#include "hip_ops.h"

namespace coffin {
namespace {

// RAII device 缓冲：移动语义，析构释放；拷贝禁用。
struct HipBuf {
  void* ptr = nullptr;
  size_t bytes = 0;

  HipBuf() = default;
  explicit HipBuf(size_t b) : bytes(b) {
    if (bytes > 0) {
      hipError_t e = hipMalloc(&ptr, bytes);
      if (e != hipSuccess) {
        ptr = nullptr;
        throw std::runtime_error("hipMalloc failed: " + std::string(hipGetErrorString(e)));
      }
    }
  }
  HipBuf(const HipBuf&) = delete;
  HipBuf& operator=(const HipBuf&) = delete;
  HipBuf(HipBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) { o.ptr = nullptr; }
  HipBuf& operator=(HipBuf&& o) noexcept {
    if (this != &o) {
      if (ptr) hipFree(ptr);
      ptr = o.ptr;
      bytes = o.bytes;
      o.ptr = nullptr;
    }
    return *this;
  }
  ~HipBuf() {
    if (ptr) hipFree(ptr);
  }

  template <class T>
  void upload(const T* h, size_t n) {
    if (ptr != nullptr && n > 0)
      hipMemcpy(ptr, h, n * sizeof(T), hipMemcpyHostToDevice);
  }
  template <class T>
  void download(T* h) const {
    if (ptr != nullptr && bytes > 0)
      hipMemcpy(h, ptr, bytes, hipMemcpyDeviceToHost);
  }
};

template <class T>
HipBuf dev_copy(const T* h, size_t n) {
  HipBuf b(n * sizeof(T));
  b.upload(h, n);
  return b;
}

void check_hip(const char* what) {
  hipError_t e = hipGetLastError();
  if (e != hipSuccess)
    throw std::runtime_error(std::string(what) + ": " + hipGetErrorString(e));
}

class HipBackend : public Backend {
 public:
  const char* name() const override { return "hip"; }

  void linear(const LinearWeight& w, const float* x, int64_t m, float* out) override;
  void linear_seq(const LinearWeight& w, const float* x, int64_t m, float* out) override;
  void rms_norm(const float* x, const float* gain, int64_t rows, int64_t cols, float eps,
                float* out) override;
  void add_rms_norm(float* x, const float* add, const float* gain, int64_t rows, int64_t cols,
                    float eps, float* out) override;
  void rms_norm_gated(const float* x, const float* gain, const float* gate, int64_t rows,
                      int64_t dv, float eps, float* out) override;
  void silu_mul(const float* gate, const float* up, int64_t n, float* out) override;
  void rope_apply(const float* q, const float* k, const float* cos, const float* sin,
                  int64_t rows, int64_t nh, int64_t nkv, int64_t hd, int64_t rotary_dim,
                  float* q_out, float* k_out) override;
  void mrope_apply(const float* q, const float* k, const float* cos, const float* sin,
                   int64_t rows, int64_t nh, int64_t nkv, int64_t hd, int64_t rotary_dim,
                   const std::vector<int64_t>& sections, float* q_out, float* k_out) override;
  void kv_quant(const float* x, int64_t rows, int64_t cols, int8_t* out_q, float* out_s) override;
  void attn_paged(const float* q, const float* gate, const int8_t* kpool, const int8_t* vpool,
                  const float* kscale, const float* vscale, const int64_t* slots, int64_t n,
                  int64_t nh, int64_t nkv, int64_t hd, float scale, float* out) override;
  void attn_prefill(const float* q, const float* gate, const int8_t* kpool,
                    const int8_t* vpool, const float* kscale, const float* vscale,
                    const int64_t* slots, int64_t q_rows, int64_t nh, int64_t nkv,
                    int64_t hd, float scale, float* out) override;
  void conv1d_silu(const float* conv_w, const float* x, float* conv_state, int64_t C, int64_t K,
                   float* out) override;
  void conv1d_silu_seq(const float* conv_w, const float* x, int64_t T, int64_t C, int64_t K,
                       float* conv_state, float* out) override;
  void delta_prologue(const float* q, const float* k, const float* v, const float* b,
                      const float* a, const float* neg_expA, const float* dt_bias,
                      float* q_out, float* k_out, float* v_out, float* beta, float* g,
                      int64_t num_v, int64_t dk, int64_t dv, int64_t rep, float qscale) override;
  void delta_step(const float* q, const float* k, const float* v, const float* beta,
                  const float* g, float* state, int64_t num_v, int64_t dk, int64_t dv,
                  float* out) override;
  void delta_step_record(const float* q, const float* k, const float* v, const float* beta,
                         const float* g, float* state, int64_t num_v, int64_t dk, int64_t dv,
                         float* out, float* record, int64_t slot) override;
  void delta_commit(const float* base, const float* record, int64_t steps, int64_t num_v,
                    int64_t dk, int64_t dv, float* state) override;

 private:
  // 设备权重驻留缓存：同一 LinearWeight 只上传一次；后端析构时一并释放。
  WeightDeviceCache<HipBuf> weight_cache_;
  WeightDeviceCache<HipBuf> scale_cache_;
  // 复用激活缓冲（按需扩容），避免每算子 malloc/free。
  HipBuf xbuf_;
  size_t xbuf_bytes_ = 0;
  HipBuf ybuf_;
  size_t ybuf_bytes_ = 0;

  HipBuf& ensure(HipBuf& buf, size_t bytes, size_t& cap);
};

HipBuf& HipBackend::ensure(HipBuf& buf, size_t bytes, size_t& cap) {
  if (cap >= bytes) return buf;
  buf = HipBuf(bytes);
  cap = bytes;
  return buf;
}

// ---- projection -------------------------------------------------------------

void HipBackend::linear(const LinearWeight& w, const float* x, int64_t m, float* out) {
  if (w.n <= 0 || w.k <= 0) return;
  const HipBuf* W;
  const HipBuf* S = nullptr;

  if (!w.quantized) {
    const WeightCacheKey key{w.dense_ptr(), w.n, w.k, false};
    W = weight_cache_.find(key);
    if (W == nullptr) {
      HipBuf tmp(static_cast<size_t>(w.n) * w.k * sizeof(float));
      tmp.upload(w.dense_ptr(), static_cast<size_t>(w.n) * w.k);
      W = &weight_cache_.get_or_insert(key, std::move(tmp));
    }
  } else {
    const WeightCacheKey key{w.q_ptr(), w.n, w.k, true};
    W = weight_cache_.find(key);
    if (W == nullptr) {
      HipBuf tmp(static_cast<size_t>(w.n) * w.k);
      tmp.upload(w.q_ptr(), static_cast<size_t>(w.n) * w.k);
      W = &weight_cache_.get_or_insert(key, std::move(tmp));
    }
    const WeightCacheKey skey{w.scale_ptr(), w.n, 0, true};
    S = scale_cache_.find(skey);
    if (S == nullptr) {
      HipBuf tmp(static_cast<size_t>(w.n) * sizeof(float));
      tmp.upload(w.scale_ptr(), static_cast<size_t>(w.n));
      S = &scale_cache_.get_or_insert(skey, std::move(tmp));
    }
  }

  auto& X = ensure(xbuf_, static_cast<size_t>(m) * w.k * sizeof(float), xbuf_bytes_);
  X.upload(x, static_cast<size_t>(m) * w.k);
  auto& O = ensure(ybuf_, static_cast<size_t>(m) * w.n * sizeof(float), ybuf_bytes_);

  if (!w.quantized) {
    hipops::hip_linear_dense(static_cast<const float*>(W->ptr), static_cast<const float*>(X.ptr),
                             m, w.n, w.k, static_cast<float*>(O.ptr));
  } else {
    hipops::hip_linear_i8(static_cast<const int8_t*>(W->ptr), static_cast<const float*>(S->ptr),
                           static_cast<const float*>(X.ptr), m, w.n, w.k,
                           static_cast<float*>(O.ptr));
  }
  check_hip("linear");
  O.download(out);
}

void HipBackend::linear_seq(const LinearWeight& w, const float* x, int64_t m, float* out) {
  // 整批 GEMM 已在 linear 内实现，这里显式对齐批量接口语义。
  linear(w, x, m, out);
}

// ---- norms ------------------------------------------------------------------

void HipBackend::rms_norm(const float* x, const float* gain, int64_t rows, int64_t cols,
                          float eps, float* out) {
  if (rows <= 0 || cols <= 0) return;
  HipBuf X = dev_copy(x, static_cast<size_t>(rows * cols));
  HipBuf G = dev_copy(gain, static_cast<size_t>(cols));
  HipBuf O(static_cast<size_t>(rows * cols) * sizeof(float));
  hipops::hip_rms_norm(static_cast<const float*>(X.ptr), static_cast<const float*>(G.ptr), rows,
                       cols, eps, static_cast<float*>(O.ptr));
  check_hip("rms_norm");
  O.download(out);
}

void HipBackend::add_rms_norm(float* x, const float* add, const float* gain, int64_t rows,
                              int64_t cols, float eps, float* out) {
  if (rows <= 0 || cols <= 0) return;
  HipBuf X = dev_copy(x, static_cast<size_t>(rows * cols));
  HipBuf A = dev_copy(add, static_cast<size_t>(rows * cols));
  HipBuf G = dev_copy(gain, static_cast<size_t>(cols));
  HipBuf O(static_cast<size_t>(rows * cols) * sizeof(float));
  hipops::hip_add_rms_norm(static_cast<float*>(X.ptr), static_cast<const float*>(A.ptr),
                           static_cast<const float*>(G.ptr), rows, cols, eps,
                           static_cast<float*>(O.ptr));
  check_hip("add_rms_norm");
  O.download(out);
  X.download(x);  // 残差就地累加回 host 缓冲。
}

void HipBackend::rms_norm_gated(const float* x, const float* gain, const float* gate,
                                 int64_t rows, int64_t dv, float eps, float* out) {
  if (rows <= 0 || dv <= 0) return;
  HipBuf X = dev_copy(x, static_cast<size_t>(rows * dv));
  HipBuf G = dev_copy(gain, static_cast<size_t>(dv));
  HipBuf GT = dev_copy(gate, static_cast<size_t>(rows * dv));
  HipBuf O(static_cast<size_t>(rows * dv) * sizeof(float));
  hipops::hip_rms_norm_gated(static_cast<const float*>(X.ptr), static_cast<const float*>(G.ptr),
                             static_cast<const float*>(GT.ptr), rows, dv, eps,
                             static_cast<float*>(O.ptr));
  check_hip("rms_norm_gated");
  O.download(out);
}

void HipBackend::silu_mul(const float* gate, const float* up, int64_t n, float* out) {
  if (n <= 0) return;
  HipBuf G = dev_copy(gate, static_cast<size_t>(n));
  HipBuf U = dev_copy(up, static_cast<size_t>(n));
  HipBuf O(static_cast<size_t>(n) * sizeof(float));
  hipops::hip_silu_mul(static_cast<const float*>(G.ptr), static_cast<const float*>(U.ptr), n,
                       static_cast<float*>(O.ptr));
  check_hip("silu_mul");
  O.download(out);
}

// ---- RoPE -------------------------------------------------------------------

void HipBackend::rope_apply(const float* q, const float* k, const float* cos, const float* sin,
                            int64_t rows, int64_t nh, int64_t nkv, int64_t hd,
                            int64_t rotary_dim, float* q_out, float* k_out) {
  if (rows <= 0) return;
  HipBuf Q = dev_copy(q, static_cast<size_t>(rows * nh * hd));
  HipBuf K = dev_copy(k, static_cast<size_t>(rows * nkv * hd));
  HipBuf C = dev_copy(cos, static_cast<size_t>(rows * rotary_dim));
  HipBuf S = dev_copy(sin, static_cast<size_t>(rows * rotary_dim));
  HipBuf QO(static_cast<size_t>(rows * nh * hd) * sizeof(float));
  HipBuf KO(static_cast<size_t>(rows * nkv * hd) * sizeof(float));
  hipops::hip_rope(static_cast<const float*>(Q.ptr), static_cast<const float*>(K.ptr),
                   static_cast<const float*>(C.ptr), static_cast<const float*>(S.ptr), rows, nh,
                   nkv, hd, rotary_dim, static_cast<float*>(QO.ptr),
                   static_cast<float*>(KO.ptr));
  check_hip("rope_apply");
  QO.download(q_out);
  KO.download(k_out);
}

void HipBackend::mrope_apply(const float* q, const float* k, const float* cos, const float* sin,
                              int64_t rows, int64_t nh, int64_t nkv, int64_t hd,
                              int64_t rotary_dim, const std::vector<int64_t>& sections,
                              float* q_out, float* k_out) {
  if (rows <= 0) return;
  HipBuf Q = dev_copy(q, static_cast<size_t>(rows * nh * hd));
  HipBuf K = dev_copy(k, static_cast<size_t>(rows * nkv * hd));
  HipBuf C = dev_copy(cos, static_cast<size_t>(rows * 3 * rotary_dim));
  HipBuf S = dev_copy(sin, static_cast<size_t>(rows * 3 * rotary_dim));
  HipBuf SEC = dev_copy(sections.data(), sections.size());
  HipBuf QO(static_cast<size_t>(rows * nh * hd) * sizeof(float));
  HipBuf KO(static_cast<size_t>(rows * nkv * hd) * sizeof(float));
  hipops::hip_mrope(static_cast<const float*>(Q.ptr), static_cast<const float*>(K.ptr),
                    static_cast<const float*>(C.ptr), static_cast<const float*>(S.ptr), rows, nh,
                    nkv, hd, rotary_dim, static_cast<const int64_t*>(SEC.ptr),
                    static_cast<float*>(QO.ptr), static_cast<float*>(KO.ptr));
  check_hip("mrope_apply");
  QO.download(q_out);
  KO.download(k_out);
}

// ---- KV quantisation ---------------------------------------------------------

void HipBackend::kv_quant(const float* x, int64_t rows, int64_t cols, int8_t* out_q,
                          float* out_s) {
  if (rows <= 0 || cols <= 0) return;
  HipBuf X = dev_copy(x, static_cast<size_t>(rows * cols));
  HipBuf Q(static_cast<size_t>(rows * cols) * sizeof(int8_t));
  HipBuf S(static_cast<size_t>(rows) * sizeof(float));
  hipops::hip_kv_quant(static_cast<const float*>(X.ptr), rows, cols,
                       static_cast<int8_t*>(Q.ptr), static_cast<float*>(S.ptr));
  check_hip("kv_quant");
  Q.download(out_q);
  S.download(out_s);
}

// ---- paged attention ----------------------------------------------------------

void HipBackend::attn_paged(const float* q, const float* gate, const int8_t* kpool,
                            const int8_t* vpool, const float* kscale, const float* vscale,
                            const int64_t* slots, int64_t n, int64_t nh, int64_t nkv, int64_t hd,
                            float scale, float* out) {
  if (nh <= 0 || n <= 0) return;
  // 接口未传池总槽位数；只把 slots[] 引用到的行紧凑上传，kernel 按紧凑行号寻址。
  const size_t row_kv = static_cast<size_t>(nkv) * static_cast<size_t>(hd);
  const size_t row_s = static_cast<size_t>(nkv);
  HipBuf Q = dev_copy(q, static_cast<size_t>(nh * hd));
  HipBuf G = dev_copy(gate, static_cast<size_t>(nh * hd));
  HipBuf KP(static_cast<size_t>(n) * row_kv * sizeof(int8_t));
  HipBuf VP(static_cast<size_t>(n) * row_kv * sizeof(int8_t));
  HipBuf KS(static_cast<size_t>(n) * row_s * sizeof(float));
  HipBuf VS(static_cast<size_t>(n) * row_s * sizeof(float));
  for (int64_t j = 0; j < n; ++j) {
    const int64_t slot = slots[j];
    hipMemcpy(static_cast<int8_t*>(KP.ptr) + j * row_kv, kpool + slot * row_kv,
              row_kv * sizeof(int8_t), hipMemcpyHostToDevice);
    hipMemcpy(static_cast<int8_t*>(VP.ptr) + j * row_kv, vpool + slot * row_kv,
              row_kv * sizeof(int8_t), hipMemcpyHostToDevice);
    hipMemcpy(static_cast<float*>(KS.ptr) + j * row_s, kscale + slot * row_s,
              row_s * sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(static_cast<float*>(VS.ptr) + j * row_s, vscale + slot * row_s,
              row_s * sizeof(float), hipMemcpyHostToDevice);
  }
  HipBuf O(static_cast<size_t>(nh * hd) * sizeof(float));
  hipops::hip_attn_paged(static_cast<const float*>(Q.ptr), static_cast<const float*>(G.ptr),
                         static_cast<const int8_t*>(KP.ptr), static_cast<const int8_t*>(VP.ptr),
                         static_cast<const float*>(KS.ptr), static_cast<const float*>(VS.ptr), n,
                         nh, nkv, hd, scale, static_cast<float*>(O.ptr));
  check_hip("attn_paged");
  O.download(out);
}

// 多 token 因果 prefill：紧凑上传 slots[0..q_rows-1] 引用的池行，整批一次内核。
void HipBackend::attn_prefill(const float* q, const float* gate, const int8_t* kpool,
                               const int8_t* vpool, const float* kscale, const float* vscale,
                               const int64_t* slots, int64_t q_rows, int64_t nh, int64_t nkv,
                               int64_t hd, float scale, float* out) {
  if (q_rows <= 0 || nh <= 0 || nkv <= 0 || hd <= 0) return;
  const size_t row_kv = static_cast<size_t>(nkv) * static_cast<size_t>(hd);
  const size_t row_s = static_cast<size_t>(nkv);
  HipBuf Q = dev_copy(q, static_cast<size_t>(q_rows * nh * hd));
  HipBuf G = dev_copy(gate, static_cast<size_t>(q_rows * nh * hd));
  HipBuf KP(static_cast<size_t>(q_rows) * row_kv * sizeof(int8_t));
  HipBuf VP(static_cast<size_t>(q_rows) * row_kv * sizeof(int8_t));
  HipBuf KS(static_cast<size_t>(q_rows) * row_s * sizeof(float));
  HipBuf VS(static_cast<size_t>(q_rows) * row_s * sizeof(float));
  for (int64_t j = 0; j < q_rows; ++j) {
    const int64_t slot = slots[j];
    hipMemcpy(static_cast<int8_t*>(KP.ptr) + j * row_kv, kpool + slot * row_kv,
              row_kv * sizeof(int8_t), hipMemcpyHostToDevice);
    hipMemcpy(static_cast<int8_t*>(VP.ptr) + j * row_kv, vpool + slot * row_kv,
              row_kv * sizeof(int8_t), hipMemcpyHostToDevice);
    hipMemcpy(static_cast<float*>(KS.ptr) + j * row_s, kscale + slot * row_s,
              row_s * sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(static_cast<float*>(VS.ptr) + j * row_s, vscale + slot * row_s,
              row_s * sizeof(float), hipMemcpyHostToDevice);
  }
  HipBuf SL = dev_copy(slots, static_cast<size_t>(q_rows));
  HipBuf O(static_cast<size_t>(q_rows * nh * hd) * sizeof(float));
  hipops::hip_attn_prefill(static_cast<const float*>(Q.ptr), static_cast<const float*>(G.ptr),
                           static_cast<const int8_t*>(KP.ptr), static_cast<const int8_t*>(VP.ptr),
                           static_cast<const float*>(KS.ptr), static_cast<const float*>(VS.ptr),
                           static_cast<const int64_t*>(SL.ptr), q_rows, nh, nkv, hd, scale,
                           static_cast<float*>(O.ptr));
  check_hip("attn_prefill");
  O.download(out);
}

// ---- depthwise causal conv1d + SiLU -------------------------------------------

void HipBackend::conv1d_silu(const float* conv_w, const float* x, float* conv_state, int64_t C,
                             int64_t K, float* out) {
  if (C <= 0) return;
  HipBuf W = dev_copy(conv_w, static_cast<size_t>(C * K));
  HipBuf X = dev_copy(x, static_cast<size_t>(C));
  HipBuf ST = dev_copy(conv_state, static_cast<size_t>(C * (K - 1)));
  HipBuf O(static_cast<size_t>(C) * sizeof(float));
  hipops::hip_conv1d_silu(static_cast<const float*>(W.ptr), static_cast<const float*>(X.ptr),
                          static_cast<float*>(ST.ptr), C, K, static_cast<float*>(O.ptr));
  check_hip("conv1d_silu");
  ST.download(conv_state);
  O.download(out);
}

void HipBackend::conv1d_silu_seq(const float* conv_w, const float* x, int64_t T, int64_t C,
                                  int64_t K, float* conv_state, float* out) {
  if (T <= 0 || C <= 0) return;
  HipBuf W = dev_copy(conv_w, static_cast<size_t>(C * K));
  HipBuf X = dev_copy(x, static_cast<size_t>(T * C));
  HipBuf ST = dev_copy(conv_state, static_cast<size_t>(C * (K - 1)));
  HipBuf O(static_cast<size_t>(T * C) * sizeof(float));
  hipops::hip_conv1d_silu_seq(static_cast<const float*>(W.ptr), static_cast<const float*>(X.ptr),
                              T, C, K, static_cast<float*>(ST.ptr), static_cast<float*>(O.ptr));
  check_hip("conv1d_silu_seq");
  ST.download(conv_state);
  O.download(out);
}

// ---- gated delta rule ------------------------------------------------------------

void HipBackend::delta_prologue(const float* q, const float* k, const float* v, const float* b,
                                const float* a, const float* neg_expA, const float* dt_bias,
                                float* q_out, float* k_out, float* v_out, float* beta, float* g,
                                int64_t num_v, int64_t dk, int64_t dv, int64_t rep,
                                float qscale) {
  if (num_v <= 0) return;
  HipBuf Q = dev_copy(q, static_cast<size_t>(num_v / rep * dk));
  HipBuf K = dev_copy(k, static_cast<size_t>(num_v / rep * dk));
  HipBuf V = dev_copy(v, static_cast<size_t>(num_v * dv));
  HipBuf B = dev_copy(b, static_cast<size_t>(num_v));
  HipBuf A = dev_copy(a, static_cast<size_t>(num_v));
  HipBuf NA = dev_copy(neg_expA, static_cast<size_t>(num_v));
  HipBuf DT = dev_copy(dt_bias, static_cast<size_t>(num_v));
  HipBuf QO(static_cast<size_t>(num_v * dk) * sizeof(float));
  HipBuf KO(static_cast<size_t>(num_v * dk) * sizeof(float));
  HipBuf VO(static_cast<size_t>(num_v * dv) * sizeof(float));
  HipBuf BE(static_cast<size_t>(num_v) * sizeof(float));
  HipBuf GG(static_cast<size_t>(num_v) * sizeof(float));
  hipops::hip_delta_prologue(
      static_cast<const float*>(Q.ptr), static_cast<const float*>(K.ptr),
      static_cast<const float*>(V.ptr), static_cast<const float*>(B.ptr),
      static_cast<const float*>(A.ptr), static_cast<const float*>(NA.ptr),
      static_cast<const float*>(DT.ptr), static_cast<float*>(QO.ptr),
      static_cast<float*>(KO.ptr), static_cast<float*>(VO.ptr), static_cast<float*>(BE.ptr),
      static_cast<float*>(GG.ptr), num_v, dk, dv, rep, qscale);
  check_hip("delta_prologue");
  QO.download(q_out);
  KO.download(k_out);
  VO.download(v_out);
  BE.download(beta);
  GG.download(g);
}

void HipBackend::delta_step(const float* q, const float* k, const float* v, const float* beta,
                            const float* g, float* state, int64_t num_v, int64_t dk, int64_t dv,
                            float* out) {
  if (num_v <= 0) return;
  HipBuf Q = dev_copy(q, static_cast<size_t>(num_v * dk));
  HipBuf K = dev_copy(k, static_cast<size_t>(num_v * dk));
  HipBuf V = dev_copy(v, static_cast<size_t>(num_v * dv));
  HipBuf BE = dev_copy(beta, static_cast<size_t>(num_v));
  HipBuf GG = dev_copy(g, static_cast<size_t>(num_v));
  HipBuf ST = dev_copy(state, static_cast<size_t>(num_v * dk * dv));
  HipBuf O(static_cast<size_t>(num_v * dv) * sizeof(float));
  hipops::hip_delta_step(static_cast<const float*>(Q.ptr), static_cast<const float*>(K.ptr),
                         static_cast<const float*>(V.ptr), static_cast<const float*>(BE.ptr),
                         static_cast<const float*>(GG.ptr), static_cast<float*>(ST.ptr), num_v,
                         dk, dv, static_cast<float*>(O.ptr));
  check_hip("delta_step");
  ST.download(state);
  O.download(out);
}

void HipBackend::delta_step_record(const float* q, const float* k, const float* v,
                                   const float* beta, const float* g, float* state,
                                   int64_t num_v, int64_t dk, int64_t dv, float* out,
                                   float* record, int64_t slot) {
  if (num_v <= 0) return;
  HipBuf Q = dev_copy(q, static_cast<size_t>(num_v * dk));
  HipBuf K = dev_copy(k, static_cast<size_t>(num_v * dk));
  HipBuf V = dev_copy(v, static_cast<size_t>(num_v * dv));
  HipBuf BE = dev_copy(beta, static_cast<size_t>(num_v));
  HipBuf GG = dev_copy(g, static_cast<size_t>(num_v));
  HipBuf ST = dev_copy(state, static_cast<size_t>(num_v * dk * dv));
  HipBuf O(static_cast<size_t>(num_v * dv) * sizeof(float));
  // 接口不带总槽位数；只传输当前 slot 这一行，设备缓冲为单行 scratch，内核按
  // row=0、slot=0 写入，避免把整段 record 前缀反复上传下载。
  const int64_t rec_stride = dk + dv + 1;
  const size_t row_bytes = static_cast<size_t>(num_v) * rec_stride * sizeof(float);
  HipBuf RC(row_bytes);
  std::vector<float> row(static_cast<size_t>(num_v) * rec_stride);
  std::memcpy(row.data(), record + static_cast<size_t>(slot) * num_v * rec_stride, row_bytes);
  RC.upload(row.data(), row.size());
  hipops::hip_delta_step_record(static_cast<const float*>(Q.ptr), static_cast<const float*>(K.ptr),
                           static_cast<const float*>(V.ptr), static_cast<const float*>(BE.ptr),
                           static_cast<const float*>(GG.ptr), static_cast<float*>(ST.ptr), num_v,
                           dk, dv, static_cast<float*>(O.ptr), static_cast<float*>(RC.ptr), 0);
  check_hip("delta_step_record");
  ST.download(state);
  RC.download(row.data());
  std::memcpy(record + static_cast<size_t>(slot) * num_v * rec_stride, row.data(), row_bytes);
  O.download(out);
}

void HipBackend::delta_commit(const float* base, const float* record, int64_t steps, int64_t num_v,
                              int64_t dk, int64_t dv, float* state) {
  if (num_v <= 0) return;
  HipBuf B = dev_copy(base, static_cast<size_t>(num_v * dk * dv));
  HipBuf RC = dev_copy(record, static_cast<size_t>(steps * num_v * (dk + dv + 1)));
  HipBuf ST(static_cast<size_t>(num_v * dk * dv) * sizeof(float));
  hipops::hip_delta_commit(static_cast<const float*>(B.ptr), static_cast<const float*>(RC.ptr),
                           steps, num_v, dk, dv, static_cast<float*>(ST.ptr));
  check_hip("delta_commit");
  ST.download(state);
}

}  // namespace

std::unique_ptr<Backend> create_hip_backend(std::string* err) {
  int dev_count = 0;
  hipError_t e = hipGetDeviceCount(&dev_count);
  if (e != hipSuccess || dev_count <= 0) {
    if (err != nullptr)
      *err = std::string("HIP backend: no GPU device detected (") + hipGetErrorString(e) + ")";
    return nullptr;
  }
  return std::unique_ptr<Backend>(new HipBackend());
}

}  // namespace coffin

#else  // !COFFIN_HAVE_HIP

namespace coffin {

std::unique_ptr<Backend> create_hip_backend(std::string* err) {
  if (err != nullptr)
    *err = "HIP backend not compiled in (configure with -DCOFFIN_ENABLE_HIP=ON and a HIP toolchain)";
  return nullptr;
}

}  // namespace coffin

#endif  // COFFIN_HAVE_HIP
