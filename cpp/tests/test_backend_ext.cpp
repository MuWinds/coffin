// @file test_backend_ext.cpp
// @brief 批量 / 序列扩展接口的 CPU 参考路径对照：linear_seq、attn_prefill。
//
// Module: coffin/cpp/tests。默认后端是 CPU；新接口在 CPU 上走回退实现，这里用
// 手工线性投影与逐行 paged 注意力做参照，验证批量路径语义与参考一致。CoreX/HIP
// 设备内核在有 GPU 的环境上另测（见 backends/*/README.md 的验证范围）。

#include "coffin/backend.hpp"
#include "coffin/ops.hpp"

#include "test_util.hpp"

#include <cmath>
#include <cstring>
#include <vector>

namespace coffin {
namespace {

TEST(linear_seq_matches_reference) {
  const int64_t M = 2, K = 4, N = 3;
  // 权重 [N, K] 行主序：单位映射，便于手算参照。
  const std::vector<float> wvals = {
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
  };
  const std::vector<float> x = {
      1, 2, 3, 4,
      5, 6, 7, 8,
  };

  Tensor w({N, K}, DType::F32);
  std::memcpy(w.f32(), wvals.data(), wvals.size() * sizeof(float));
  LinearWeight lw = LinearWeight::from_dense(std::move(w));

  std::vector<float> out(static_cast<size_t>(M * N));
  backend().linear_seq(lw, x.data(), M, out.data());

  std::vector<float> ref(static_cast<size_t>(M * N), 0.0f);
  for (int64_t r = 0; r < M; ++r) {
    for (int64_t o = 0; o < N; ++o) {
      float acc = 0.0f;
      for (int64_t k = 0; k < K; ++k) acc += x[r * K + k] * wvals[o * K + k];
      ref[r * N + o] = acc;
    }
  }
  CHECK_VEC_NEAR(out, ref, 1e-5);
}

TEST(attn_prefill_matches_reference) {
  const int64_t q_rows = 2, nh = 2, nkv = 1, hd = 3;
  const float scale = 1.0f / std::sqrt(static_cast<float>(hd));

  std::vector<float> q(static_cast<size_t>(q_rows * nh * hd), 0.1f);
  std::vector<float> gate(static_cast<size_t>(q_rows * nh * hd), 0.0f);
  // 池 [2, nkv, hd]：slot0 全 1，slot1 全 2；v 全 1。
  std::vector<int8_t> kpool(static_cast<size_t>(2 * nkv * hd), 1);
  for (int d = 0; d < hd; ++d) kpool[nkv * hd + d] = 2;
  std::vector<int8_t> vpool(static_cast<size_t>(2 * nkv * hd), 1);
  std::vector<float> kscale(static_cast<size_t>(2 * nkv), 1.0f);
  std::vector<float> vscale(static_cast<size_t>(2 * nkv), 1.0f);
  const std::vector<int64_t> slots{0, 1};

  // 参照：逐 query 行调单 token paged 注意力，前缀取因果历史 0..t。
  std::vector<float> ref(static_cast<size_t>(q_rows * nh * hd), 0.0f);
  for (int64_t t = 0; t < q_rows; ++t) {
    backend().attn_paged(q.data() + t * nh * hd, gate.data() + t * nh * hd, kpool.data(),
                         vpool.data(), kscale.data(), vscale.data(), slots.data(), t + 1, nh,
                         nkv, hd, scale, ref.data() + t * nh * hd);
  }

  std::vector<float> out(static_cast<size_t>(q_rows * nh * hd), 0.0f);
  backend().attn_prefill(q.data(), gate.data(), kpool.data(), vpool.data(), kscale.data(),
                         vscale.data(), slots.data(), q_rows, nh, nkv, hd, scale, out.data());

  CHECK_VEC_NEAR(out, ref, 1e-5);
}

}  // namespace
}  // namespace coffin
