// Internal kernels + tensor helpers for the Qwen-Image-2.1 port.

#include "qwenimage_internal.hpp"

#include "coffin/safetensors.hpp"

#include <algorithm>
#include <fstream>
#include <numeric>
#include <stdexcept>

#if defined(_OPENMP)
#include <omp.h>
#endif

namespace coffin {
namespace qwenimage {

// ---------------------------------------------------------------------------
// Weight loading
// ---------------------------------------------------------------------------

WeightStore load_qwen_weights(const std::string& dir) {
  if (!std::filesystem::is_directory(dir)) {
    throw std::runtime_error("qwenimage: weight directory not found: " + dir);
  }
  auto shards = list_safetensors(dir);
  if (shards.empty()) {
    throw std::runtime_error("qwenimage: no *.safetensors shard under " + dir);
  }
  WeightStore store;
  for (const std::string& shard : shards) {
    SafeTensorsFile f = SafeTensorsFile::open(shard);
    for (const std::string& key : f.keys()) {
      store.put_dense(key, f.get(key));
    }
  }
  return store;
}

const Tensor& qwen_dense(const WeightStore& ws, const std::string& name) {
  if (const Tensor* d = ws.find_dense_alias(name)) return *d;
  throw std::runtime_error("qwenimage: missing weight '" + name + "'");
}

FTensor to_ftensor(const Tensor& t) {
  FTensor out;
  out.shape = t.shape();
  out.data = t.to_f32_vec();
  return out;
}

Json read_json_file(const std::string& path) { return Json::parse_file(path); }

// ---------------------------------------------------------------------------
// GEMM
// ---------------------------------------------------------------------------

// 输出列分块宽度：W 子块常驻 L2，被全部 m 行复用，避免多线程重复扫描整块权重。
constexpr int64_t kGemmTileN = 64;

void gemm_nt(const float* x, const float* w, float* out, int64_t m, int64_t n, int64_t k) {
#if defined(_OPENMP)
  // 按输出列 j 分块并行：块内 W 子块驻留 L2 被所有 token 复用，x 行沿 k 连续读；
  // 每个输出的 k 累加顺序与串行版一致，数值等价。未开 OpenMP 时走下方串行实现。
  const int64_t nb = (n + kGemmTileN - 1) / kGemmTileN;
  #pragma omp parallel for schedule(static)
  for (int64_t bb = 0; bb < nb; ++bb) {
    const int64_t j0 = bb * kGemmTileN;
    const int64_t j1 = std::min(n, j0 + kGemmTileN);
    for (int64_t i = 0; i < m; ++i) {
      const float* xr = x + i * k;
      float* or_ = out + i * n;
      for (int64_t j = j0; j < j1; ++j) {
        const float* wr = w + j * k;
        if (k >= 16) {
          // Four independent accumulators hide FMA latency on real dims (k=4096);
          // tiny shapes keep the original single-accumulator order for exact tests.
          float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
          int64_t p = 0;
          for (; p + 3 < k; p += 4) {
            a0 += xr[p] * wr[p];
            a1 += xr[p + 1] * wr[p + 1];
            a2 += xr[p + 2] * wr[p + 2];
            a3 += xr[p + 3] * wr[p + 3];
          }
          for (; p < k; ++p) a0 += xr[p] * wr[p];
          or_[j] = (a0 + a1) + (a2 + a3);
        } else {
          float acc = 0.0f;
          for (int64_t p = 0; p < k; ++p) acc += xr[p] * wr[p];
          or_[j] = acc;
        }
      }
    }
  }
#else
  for (int64_t i = 0; i < m; ++i) {
    for (int64_t j = 0; j < n; ++j) {
      float acc = 0.0f;
      const float* xr = x + i * k;
      const float* wr = w + j * k;
      for (int64_t p = 0; p < k; ++p) acc += xr[p] * wr[p];
      out[i * n + j] = acc;
    }
  }
#endif
}

void gemm_nn(const float* a, const float* b, float* c, int64_t m, int64_t n, int64_t k) {
#if defined(_OPENMP)
  // 同样按输出列 j 分块并行：B 行主序，子块内沿 p 连续访问；累加顺序不变。
  const int64_t nb = (n + kGemmTileN - 1) / kGemmTileN;
  #pragma omp parallel for schedule(static)
  for (int64_t bb = 0; bb < nb; ++bb) {
    const int64_t j0 = bb * kGemmTileN;
    const int64_t j1 = std::min(n, j0 + kGemmTileN);
    for (int64_t i = 0; i < m; ++i) {
      const float* ar = a + i * k;
      float* cr = c + i * n;
      for (int64_t j = j0; j < j1; ++j) {
        float acc = 0.0f;
        if (k >= 16) {
          float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
          int64_t p = 0;
          for (; p + 3 < k; p += 4) {
            a0 += ar[p] * b[p * n + j];
            a1 += ar[p + 1] * b[(p + 1) * n + j];
            a2 += ar[p + 2] * b[(p + 2) * n + j];
            a3 += ar[p + 3] * b[(p + 3) * n + j];
          }
          for (; p < k; ++p) a0 += ar[p] * b[p * n + j];
          acc = (a0 + a1) + (a2 + a3);
        } else {
          for (int64_t p = 0; p < k; ++p) acc += ar[p] * b[p * n + j];
        }
        cr[j] = acc;
      }
    }
  }
#else
  for (int64_t i = 0; i < m; ++i) {
    for (int64_t j = 0; j < n; ++j) {
      float acc = 0.0f;
      for (int64_t p = 0; p < k; ++p) acc += a[i * k + p] * b[p * n + j];
      c[i * n + j] = acc;
    }
  }
#endif
}

// ---------------------------------------------------------------------------
// Norms
// ---------------------------------------------------------------------------

void rmsnorm(const float* x, const float* gain, int64_t rows, int64_t width, float eps,
             float* out) {
  for (int64_t r = 0; r < rows; ++r) {
    const float* xr = x + r * width;
    float* or_ = out + r * width;
    float sq = 0.0f;
    for (int64_t c = 0; c < width; ++c) sq += xr[c] * xr[c];
    float inv = 1.0f / std::sqrt(sq / static_cast<float>(width) + eps);
    for (int64_t c = 0; c < width; ++c) {
      float g = gain ? gain[c] : 1.0f;
      or_[c] = xr[c] * inv * g;
    }
  }
}

void layernorm(const float* x, const float* gain, const float* bias, int64_t rows,
               int64_t width, float eps, float* out) {
  for (int64_t r = 0; r < rows; ++r) {
    const float* xr = x + r * width;
    float* or_ = out + r * width;
    float mean = 0.0f;
    for (int64_t c = 0; c < width; ++c) mean += xr[c];
    mean /= static_cast<float>(width);
    float var = 0.0f;
    for (int64_t c = 0; c < width; ++c) {
      float d = xr[c] - mean;
      var += d * d;
    }
    var /= static_cast<float>(width);
    float inv = 1.0f / std::sqrt(var + eps);
    for (int64_t c = 0; c < width; ++c) {
      float g = gain ? gain[c] : 1.0f;
      float b = bias ? bias[c] : 0.0f;
      or_[c] = (xr[c] - mean) * inv * g + b;
    }
  }
}

// ---------------------------------------------------------------------------
// Activations
// ---------------------------------------------------------------------------

void silu_inplace(float* x, int64_t n) {
  for (int64_t i = 0; i < n; ++i) x[i] = x[i] * sigmoid_f(x[i]);
}

void gelu_tanh_inplace(float* x, int64_t n) {
  for (int64_t i = 0; i < n; ++i) x[i] = gelu_tanh_f(x[i]);
}

void softmax_rows(float* x, int64_t rows, int64_t cols) {
  for (int64_t r = 0; r < rows; ++r) {
    float* xr = x + r * cols;
    float mx = *std::max_element(xr, xr + cols);
    float sum = 0.0f;
    for (int64_t c = 0; c < cols; ++c) {
      xr[c] = std::exp(xr[c] - mx);
      sum += xr[c];
    }
    float inv = 1.0f / sum;
    for (int64_t c = 0; c < cols; ++c) xr[c] *= inv;
  }
}

// ---------------------------------------------------------------------------
// Convolutions
// ---------------------------------------------------------------------------

namespace {
int64_t coord_index(const std::vector<int64_t>& shape, const std::vector<int64_t>& coord) {
  int64_t i = 0;
  for (size_t a = 0; a < coord.size(); ++a) i = i * shape[a] + coord[a];
  return i;
}
}  // namespace

void conv3x3(const FTensor& x, const FTensor& w, const FTensor& b, FTensor& out) {
  int64_t cin = x.size(0), h = x.size(1), wd = x.size(2);
  int64_t cout = w.size(0);
#if defined(_OPENMP)
  // 输出通道互相独立，外层按 o 切分；各单元内部累加顺序不变。
  #pragma omp parallel for schedule(static)
#endif
  for (int64_t o = 0; o < cout; ++o) {
    float bias = b.empty() ? 0.0f : b.data[o];
    for (int64_t i = 0; i < h; ++i) {
      for (int64_t j = 0; j < wd; ++j) {
        float acc = bias;
        for (int64_t c = 0; c < cin; ++c) {
          for (int di = -1; di <= 1; ++di) {
            int64_t pi = i + di;
            if (pi < 0 || pi >= h) continue;
            for (int dj = -1; dj <= 1; ++dj) {
              int64_t pj = j + dj;
              if (pj < 0 || pj >= wd) continue;
              float xv = x.data[coord_index(x.shape, {c, pi, pj})];
              float wv = w.data[coord_index(w.shape, {o, c, di + 1, dj + 1})];
              acc += xv * wv;
            }
          }
        }
        out.data[coord_index(out.shape, {o, i, j})] = acc;
      }
    }
  }
}

void conv1x1(const FTensor& x, const FTensor& w, const FTensor& b, FTensor& out) {
  int64_t cin = x.size(0), h = x.size(1), wd = x.size(2);
  int64_t cout = w.size(0);
  int64_t n = h * wd;
#if defined(_OPENMP)
  #pragma omp parallel for schedule(static)
#endif
  for (int64_t o = 0; o < cout; ++o) {
    float bias = b.empty() ? 0.0f : b.data[o];
    for (int64_t p = 0; p < n; ++p) {
      int64_t i = p / wd, j = p % wd;
      float acc = bias;
      for (int64_t c = 0; c < cin; ++c)
        acc += x.data[coord_index(x.shape, {c, i, j})] * w.data[coord_index(w.shape, {o, c})];
      out.data[coord_index(out.shape, {o, i, j})] = acc;
    }
  }
}

// ---------------------------------------------------------------------------
// RNG
// ---------------------------------------------------------------------------

float NormalRng::next() {
  std::normal_distribution<float> d(0.0f, 1.0f);
  return d(gen_);
}

std::vector<float> NormalRng::next(int64_t n) {
  std::vector<float> v(n);
  for (int64_t i = 0; i < n; ++i) v[i] = next();
  return v;
}

std::vector<unsigned char> read_file(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot open file: " + path);
  return std::vector<unsigned char>(std::istreambuf_iterator<char>(f),
                                    std::istreambuf_iterator<char>());
}

}  // namespace qwenimage
}  // namespace coffin
