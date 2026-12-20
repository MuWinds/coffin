// @file ops.cpp
// @brief 权重与高层算子封装：LinearWeight / RMSNorm / RMSNormGated / TiedEmbedding。
//
// Module: coffin/engine。投影与归一化都通过 backend() 落到 CPU 参考后端；权重持有
// dense F32 或 int8-nk 两种存储，模型层只面对本文件的抽象。
//
// Constraints:
//   * 不改 include/coffin 下已有签名；本文件只实现 ops.hpp 声明的接口。
//   * 零中心化 norm 的 gain 在构造时折成 1 + w，热路径只剩一次乘法。
//   * 不引入第三方依赖。

#include "coffin/backend.hpp"
#include "coffin/ops.hpp"

#include <cstring>
#include <stdexcept>

namespace coffin {

namespace {
constexpr float kRmsEps = 1e-6f;
}

// ---- LinearWeight ---------------------------------------------------------

LinearWeight LinearWeight::from_dense(Tensor w) {
  LinearWeight lw;
  if (w.dim() != 2) throw std::invalid_argument("LinearWeight::from_dense: expected 2-D tensor");
  lw.dense = w.dtype() == DType::F32 ? w : [&] {
    Tensor t(w.shape(), DType::F32);
    t.copy_from(w);
    return t;
  }();
  lw.quantized = false;
  lw.n = lw.dense.shape()[0];
  lw.k = lw.dense.shape()[1];
  return lw;
}

LinearWeight LinearWeight::from_quant(QWeight w) {
  LinearWeight lw;
  lw.q = std::move(w);
  lw.quantized = true;
  lw.n = lw.q.n;
  lw.k = lw.q.k;
  return lw;
}

LinearWeight LinearWeight::from_tensor(Tensor w, bool quantize) {
  LinearWeight lw;
  if (quantize) {
    lw.q = QWeight::quantize(w);
    lw.quantized = true;
    lw.n = lw.q.n;
    lw.k = lw.q.k;
  } else {
    lw.dense = w.dtype() == DType::F32 ? w : [&] {
      Tensor t(w.shape(), DType::F32);
      t.copy_from(w);
      return t;
    }();
    lw.quantized = false;
    lw.n = lw.dense.shape()[0];
    lw.k = lw.dense.shape()[1];
  }
  return lw;
}

LinearWeight LinearWeight::from_store(const WeightStore& store, const std::string& name) {
  // Alias-tolerant: real checkpoints may wrap tensors under a top-level
  // ``model.`` scope; the alias resolver tries both layouts before failing.
  if (const Tensor* d = store.find_dense_alias(name)) return from_dense(*d);
  if (const QWeight* q = store.find_quant(name)) return from_quant(*q);
  throw std::invalid_argument("LinearWeight::from_store: missing weight '" + name + "'");
}

LinearWeight LinearWeight::concat(const std::vector<LinearWeight>& parts) {
  if (parts.empty()) throw std::invalid_argument("LinearWeight::concat: empty parts");
  const bool quant = parts[0].quantized;
  const int64_t k = parts[0].k;
  int64_t total = 0;
  for (const LinearWeight& p : parts) {
    if (p.quantized != quant) throw std::invalid_argument("LinearWeight::concat: mixed formats");
    if (p.k != k) throw std::invalid_argument("LinearWeight::concat: K mismatch");
    total += p.n;
  }
  LinearWeight out;
  out.quantized = quant;
  out.k = k;
  out.n = total;
  if (!quant) {
    Tensor d({total, k}, DType::F32);
    float* dp = d.f32();
    int64_t row = 0;
    for (const LinearWeight& p : parts) {
      std::memcpy(dp + row * k, p.dense.f32(), static_cast<size_t>(p.n * k) * sizeof(float));
      row += p.n;
    }
    out.dense = std::move(d);
  } else {
    Tensor wq({total, k}, DType::I8);
    int8_t* wp = wq.i8();
    std::vector<float> scale(static_cast<size_t>(total));
    int64_t row = 0;
    for (const LinearWeight& p : parts) {
      std::memcpy(wp + row * k, p.q.wq.i8(), static_cast<size_t>(p.n * k) * sizeof(int8_t));
      std::memcpy(scale.data() + row, p.q.scale.data(), static_cast<size_t>(p.n) * sizeof(float));
      row += p.n;
    }
    out.q = QWeight(std::move(wq), std::move(scale));
  }
  return out;
}

void LinearWeight::project(const float* x, int64_t m, float* out) const {
  backend().linear(*this, x, m, out);
}

void LinearWeight::project(const std::vector<float>& x, std::vector<float>& out) const {
  out.resize(static_cast<size_t>(n));
  backend().linear(*this, x.data(), 1, out.data());
}

void LinearWeight::add_project(const float* x, int64_t m, float* out) const {
  // 逐行走 backend().linear，结果累加到 out；临时缓冲按行复用，避免每行分配。
  std::vector<float> tmp(static_cast<size_t>(n));
  for (int64_t r = 0; r < m; ++r) {
    backend().linear(*this, x + r * k, 1, tmp.data());
    float* orow = out + r * n;
    for (int64_t o = 0; o < n; ++o) orow[o] += tmp[static_cast<size_t>(o)];
  }
}

size_t LinearWeight::nbytes() const {
  return quantized ? q.nbytes() : dense.nbytes();
}

void LinearWeight::release() {
  dense = Tensor();
  q = QWeight();
  n = 0;
  k = 0;
  quantized = false;
}

LinearWeight gemv_group(const std::vector<LinearWeight>& parts) {
  return LinearWeight::concat(parts);
}

// ---- RMSNorm --------------------------------------------------------------

RMSNorm RMSNorm::from_zero_centered(const Tensor& w) {
  RMSNorm r;
  std::vector<float> vals = w.to_f32_vec();
  r.width = static_cast<int64_t>(vals.size());
  r.gain.resize(vals.size());
  for (size_t i = 0; i < vals.size(); ++i) r.gain[i] = 1.0f + vals[i];
  return r;
}

RMSNorm RMSNorm::from_gain(const Tensor& w) {
  RMSNorm r;
  r.gain = w.to_f32_vec();
  r.width = static_cast<int64_t>(r.gain.size());
  return r;
}

void RMSNorm::apply(const float* x, int64_t rows, float* out) const {
  backend().rms_norm(x, gain.data(), rows, width, kRmsEps, out);
}

// ---- RMSNormGated ---------------------------------------------------------

RMSNormGated RMSNormGated::from_zero_centered(const Tensor& w) {
  RMSNormGated r;
  std::vector<float> vals = w.to_f32_vec();
  r.width = static_cast<int64_t>(vals.size());
  r.gain.resize(vals.size());
  for (size_t i = 0; i < vals.size(); ++i) r.gain[i] = 1.0f + vals[i];
  return r;
}

void RMSNormGated::apply(const float* x, const float* gate, int64_t rows, float* out) const {
  backend().rms_norm_gated(x, gain.data(), gate, rows, width, kRmsEps, out);
}

// ---- TiedEmbedding --------------------------------------------------------

TiedEmbedding TiedEmbedding::from_weight(LinearWeight w) {
  TiedEmbedding t;
  t.w = std::move(w);
  t.vocab = t.w.n;
  t.hidden = t.w.k;
  return t;
}

TiedEmbedding TiedEmbedding::from_store(const WeightStore& store, const std::string& name) {
  return from_weight(LinearWeight::from_store(store, name));
}

void TiedEmbedding::lookup(int token, float* out) const {
  if (token < 0 || token >= vocab) throw std::out_of_range("TiedEmbedding::lookup: token out of range");
  if (w.quantized) {
    std::vector<float> row = w.q.row_f32(token);
    std::memcpy(out, row.data(), static_cast<size_t>(hidden) * sizeof(float));
  } else {
    std::memcpy(out, w.dense.f32() + token * hidden, static_cast<size_t>(hidden) * sizeof(float));
  }
}

void TiedEmbedding::project(const float* x, int64_t m, float* out) const {
  w.project(x, m, out);
}

}  // namespace coffin
