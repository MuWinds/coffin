#include "coffin/quant.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace coffin {

QWeight::QWeight(Tensor wq_, std::vector<float> scale_) : wq(std::move(wq_)), scale(std::move(scale_)) {
  if (wq.dim() != 2 || wq.dtype() != DType::I8)
    throw std::invalid_argument("QWeight: wq must be a 2-D int8 tensor");
  n = wq.shape()[0];
  k = wq.shape()[1];
  if (static_cast<int64_t>(scale.size()) != n)
    throw std::invalid_argument("QWeight: scale must have one fp32 value per output row");
}

QWeight QWeight::quantize(const float* w, int64_t n, int64_t k) {
  if (n <= 0 || k <= 0) throw std::invalid_argument("QWeight::quantize: empty weight");
  Tensor q({n, k}, DType::I8);
  int8_t* qp = q.i8();
  std::vector<float> scale(static_cast<size_t>(n));
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t r = 0; r < n; ++r) {
    const float* row = w + r * k;
    float amax = 0.0f;
    for (int64_t c = 0; c < k; ++c) amax = std::max(amax, std::fabs(row[c]));
    float s = std::max(amax, 1e-8f) / 127.0f;
    const float inv = 1.0f / s;
    scale[static_cast<size_t>(r)] = s;
    int8_t* qrow = qp + r * k;
    for (int64_t c = 0; c < k; ++c) {
      float v = std::nearbyint(row[c] * inv);
      if (v > 127.0f) v = 127.0f;
      if (v < -127.0f) v = -127.0f;
      qrow[c] = static_cast<int8_t>(v);
    }
  }
  return QWeight(std::move(q), std::move(scale));
}

QWeight QWeight::quantize(const Tensor& w) {
  if (w.dim() != 2) throw std::invalid_argument("QWeight::quantize: expected 2-D tensor");
  Tensor f = w.dtype() == DType::F32 ? w : [&] {
    Tensor t(w.shape(), DType::F32);
    t.copy_from(w);
    return t;
  }();
  return quantize(f.f32(), f.shape()[0], f.shape()[1]);
}

void QWeight::dequantize(float* out) const {
  const int8_t* qp = wq.i8();
  for (int64_t r = 0; r < n; ++r) {
    const float s = scale[static_cast<size_t>(r)];
    const int8_t* qrow = qp + r * k;
    float* orow = out + r * k;
    for (int64_t c = 0; c < k; ++c) orow[c] = static_cast<float>(qrow[c]) * s;
  }
}

void QWeight::dequantize(std::vector<float>& out) const {
  out.resize(static_cast<size_t>(n * k));
  dequantize(out.data());
}

Tensor QWeight::dequantize_tensor() const {
  Tensor t({n, k}, DType::F32);
  dequantize(t.f32());
  return t;
}

std::vector<float> QWeight::row_f32(int64_t row) const {
  if (row < 0 || row >= n) throw std::out_of_range("QWeight::row_f32: row out of range");
  std::vector<float> out(static_cast<size_t>(k));
  const int8_t* qrow = wq.i8() + row * k;
  const float s = scale[static_cast<size_t>(row)];
  for (int64_t c = 0; c < k; ++c) out[static_cast<size_t>(c)] = static_cast<float>(qrow[c]) * s;
  return out;
}

size_t QWeight::nbytes() const {
  return wq.nbytes() + scale.size() * sizeof(float);
}

QWeightMoE::QWeightMoE(Tensor packed_, Tensor scale_, int64_t k_) : packed(std::move(packed_)), scale(std::move(scale_)), k(k_) {
  if (packed.dim() != 3 || packed.dtype() != DType::I8)
    throw std::invalid_argument("QWeightMoE: packed must be int8 [E, N, K]");
  if (scale.dim() != 2 || scale.dtype() != DType::F32)
    throw std::invalid_argument("QWeightMoE: scale must be fp32 [E, N]");
  e = packed.shape()[0];
  n = packed.shape()[1];
  if (packed.shape()[2] != k) throw std::invalid_argument("QWeightMoE: K mismatch");
  if (scale.shape()[0] != e || scale.shape()[1] != n)
    throw std::invalid_argument("QWeightMoE: scale shape mismatch");
}

void QWeightMoE::dequantize_expert(int64_t expert, float* out) const {
  if (expert < 0 || expert >= e) throw std::out_of_range("QWeightMoE: expert out of range");
  const int8_t* qp = packed.i8() + expert * n * k;
  const float* sp = scale.f32() + expert * n;
  for (int64_t r = 0; r < n; ++r) {
    const float s = sp[r];
    for (int64_t c = 0; c < k; ++c) out[r * k + c] = static_cast<float>(qp[r * k + c]) * s;
  }
}

size_t QWeightMoE::nbytes() const { return packed.nbytes() + scale.nbytes(); }

}  // namespace coffin