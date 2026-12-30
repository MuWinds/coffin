// Coffin.cpp -- 后端性能探针。
//
// 测量 linear（dense / int8-nk）与注意力（decode paged / 多 token prefill）在当前
// 编译进后端上的耗时，用于量化权重驻留缓存与批量 GEMM/注意力路径的收益。
//
// 用法：
//   coffin-bench-backend [iters]
//   默认 20 次迭代；CPU 参考后端总是可用，CoreX/HIP 仅在对应 SDK 打开编译时纳入。
//
// 读数口径：
//   * linear 每次迭代复用同一份权重与激活；GPU 后端权重已驻留设备缓存，计时主要
//     反映 kernel + 激活拷贝，不含每算子重复上传权重的 host 传输。
//   * 对比“优化前”基线时，需在旧后端（权重随每算子上传）上跑同一探针，差值即
//     权重 host 传输收益；批量路径对比 decode 逐 token 与 prefill 整批的耗时。
//   * 本工具不做精度判定；数值正确性由 tests/test_backend_ext.cpp 等对照覆盖。

#include "coffin/backend.hpp"
#include "coffin/backend_registry.hpp"
#include "coffin/ops.hpp"
#include "coffin/quant.hpp"

#include <chrono>
#include <cstring>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace coffin;

namespace {

using clock = std::chrono::steady_clock;

struct Shape {
  int64_t m;   // 序列行数（prefill 时为 token 数，decode 为 1）
  int64_t k;   // 投影输入维
  int64_t n;   // 投影输出维
  int64_t nh;  // query 头数
  int64_t nkv; // KV 头数
  int64_t hd;  // 头维
};

Tensor dense_tensor(const std::vector<float>& vals, const std::vector<int64_t>& shape) {
  Tensor t(shape, DType::F32);
  std::memcpy(t.f32(), vals.data(), vals.size() * sizeof(float));
  return t;
}

void fill_random(std::vector<float>& v, std::mt19937& rng) {
  std::uniform_real_distribution<float> d(-1.0f, 1.0f);
  for (auto& x : v) x = d(rng);
}

void bench_linear(Backend& backend, const Shape& s, bool quantized, int iters) {
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> d(-1.0f, 1.0f);
  LinearWeight lw;
  std::vector<float> wvals(static_cast<size_t>(s.n * s.k));
  for (auto& x : wvals) x = d(rng) * 0.1f;
  if (quantized) {
    Tensor wt = dense_tensor(wvals, {s.n, s.k});
    lw = LinearWeight::from_tensor(wt, true);
  } else {
    lw = LinearWeight::from_dense(dense_tensor(wvals, {s.n, s.k}));
  }

  std::vector<float> x(static_cast<size_t>(s.m * s.k));
  fill_random(x, rng);
  std::vector<float> out(static_cast<size_t>(s.m * s.n));

  // Warmup (ensures weights are resident on device and cublas/JIT initialized).
  for (int i = 0; i < 3; ++i) backend.linear(lw, x.data(), s.m, out.data());

  const auto t0 = clock::now();
  for (int i = 0; i < iters; ++i) backend.linear(lw, x.data(), s.m, out.data());
  const auto t1 = clock::now();
  const double ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(iters);
  const double sec = ms * 1e-3;
  const double flops = 2.0 * static_cast<double>(s.m) * s.n * s.k;
  const double bytes = static_cast<double>(s.n) * s.k * (quantized ? 1.0 : 4.0) +
                       static_cast<double>(s.m) * (s.k + s.n) * 4.0;
  std::cout << "  linear " << (quantized ? "int8" : "dense")
            << " m=" << s.m << " k=" << s.k << " n=" << s.n
            << " | ms/iter=" << ms
            << " | GB/s=" << (bytes / sec / 1e9)
            << " | TOPS=" << (flops / sec / 1e12) << "\n";
}

void bench_attn(Backend& backend, const Shape& s, int iters) {
  const int64_t rep = s.nh / s.nkv;
  const float scale = 1.0f / std::sqrt(static_cast<float>(s.hd));
  std::mt19937 rng(7);

  std::vector<float> q(static_cast<size_t>(s.m * s.nh * s.hd));
  std::vector<float> gate(static_cast<size_t>(s.m * s.nh * s.hd));
  fill_random(q, rng);
  for (auto& x : gate) x = 0.0f;

  // 池按 slots[] 引用；这里用 s.m 个槽位，decode 前缀 n=1，prefill 前缀 0..t。
  const int64_t pool = s.m;
  std::vector<int8_t> kpool(static_cast<size_t>(pool * s.nkv * s.hd), 1);
  std::vector<int8_t> vpool(static_cast<size_t>(pool * s.nkv * s.hd), 1);
  std::vector<float> kscale(static_cast<size_t>(pool * s.nkv), 1.0f);
  std::vector<float> vscale(static_cast<size_t>(pool * s.nkv), 1.0f);
  std::vector<int64_t> slots(static_cast<size_t>(pool));
  for (int64_t j = 0; j < pool; ++j) slots[j] = j;

  std::vector<float> out(static_cast<size_t>(s.m * s.nh * s.hd));

  // Decode 路径：逐 token 单 token paged 注意力。
  {
    const auto t0 = clock::now();
    for (int i = 0; i < iters; ++i) {
      for (int64_t t = 0; t < s.m; ++t) {
        backend.attn_paged(q.data() + t * s.nh * s.hd, gate.data() + t * s.nh * s.hd,
                           kpool.data(), vpool.data(), kscale.data(), vscale.data(),
                           slots.data(), t + 1, s.nh, s.nkv, s.hd, scale,
                           out.data() + t * s.nh * s.hd);
      }
    }
    const auto t1 = clock::now();
    const double ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(iters);
    std::cout << "  attn decode  m=" << s.m << " nh=" << s.nh << " nkv=" << s.nkv
              << " hd=" << s.hd << " | ms/iter=" << ms << "\n";
  }

  // Prefill 路径：整批因果注意力。
  {
    const auto t0 = clock::now();
    for (int i = 0; i < iters; ++i) {
      backend.attn_prefill(q.data(), gate.data(), kpool.data(), vpool.data(), kscale.data(),
                            vscale.data(), slots.data(), s.m, s.nh, s.nkv, s.hd, scale,
                            out.data());
    }
    const auto t1 = clock::now();
    const double ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count() / static_cast<double>(iters);
    std::cout << "  attn prefill m=" << s.m << " nh=" << s.nh << " nkv=" << s.nkv
              << " hd=" << s.hd << " | ms/iter=" << ms << "\n";
  }
  (void)rep;
}

}  // namespace

int main(int argc, char** argv) {
  int iters = 20;
  bool qwen35_4b = false;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--qwen35-4b") {
      qwen35_4b = true;
    } else {
      try {
        iters = std::stoi(arg);
      } catch (const std::exception&) {
      }
    }
  }

  const std::vector<std::string> backends = available_backends();
  std::cout << "coffin backend probe | iters=" << iters
            << (qwen35_4b ? " | preset=qwen35-4b" : "") << "\n";
  std::cout << "compiled-in backends: ";
  for (const auto& b : backends) std::cout << b << " ";
  std::cout << "\n";

  const Shape decode{1, 1024, 1024, 8, 1, 128};
  const Shape prefill{32, 1024, 1024, 8, 1, 128};

  for (const auto& name : backends) {
    std::string err;
    std::unique_ptr<Backend> backend = create_backend(name, &err);
    if (backend == nullptr) {
      std::cout << "[" << name << "] unavailable: " << err << "\n";
      continue;
    }
    std::cout << "[" << name << "]\n";
    if (qwen35_4b) {
      // Exact Qwen3.5-4B shapes from config.json (H=2560, I=9216, nh=16, nkv=4, hd=256).
      bench_linear(*backend, Shape{1, 2560, 12352, 16, 4, 256}, true, iters);
      bench_linear(*backend, Shape{1, 4096, 2560, 16, 4, 256}, true, iters);
      bench_linear(*backend, Shape{1, 2560, 10240, 16, 4, 256}, true, iters);
      bench_linear(*backend, Shape{1, 2560, 18432, 16, 4, 256}, true, iters);
      bench_linear(*backend, Shape{1, 9216, 2560, 16, 4, 256}, true, iters);
      bench_linear(*backend, Shape{1, 2560, 248320, 16, 4, 256}, true, std::max(5, iters / 2));
      bench_linear(*backend, Shape{512, 2560, 18432, 16, 4, 256}, true, std::max(3, iters / 4));
      bench_linear(*backend, Shape{512, 9216, 2560, 16, 4, 256}, true, std::max(3, iters / 4));
      bench_linear(*backend, Shape{2048, 2560, 18432, 16, 4, 256}, true, std::max(3, iters / 4));
      bench_attn(*backend, Shape{256, 2560, 2560, 16, 4, 256}, std::max(2, iters / 4));
    } else {
      bench_linear(*backend, decode, false, iters);
      bench_linear(*backend, decode, true, iters);
      bench_attn(*backend, prefill, iters);
    }
  }
  return 0;
}
