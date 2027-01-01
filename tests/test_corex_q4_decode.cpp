#ifdef COFFIN_HAVE_COREX
#include "coffin/corex/corex_abi.h"
#include "coffin/corex/corex_runtime.h"
#include "coffin/corex/q4_expert_plan.h"
#include "coffin/dtype.hpp"
#include "test_util.hpp"

#include <random>

namespace coffin {
namespace {

TEST(corex_q4_expert_plan_covers_each_assignment_once) {
  for (const std::vector<int32_t>& counts : {
           std::vector<int32_t>{3, 0, 64, 5, 32, 15, 33, 31, 300, 65},
           std::vector<int32_t>{0, 1, 3, 6}, std::vector<int32_t>{32, 32, 32}}) {
    for (bool strided : {false, true}) {
      corex::Q4ExpertPlan p(counts, 32, 4, strided);
      std::vector<int> seen(counts.size());
      int rows = 0, hot = 0;
      for (auto batch : p.batches) {
        CHECK_EQ(batch.start, rows);
        CHECK_EQ(batch.first, hot);
        CHECK(batch.count > 0 && batch.count <= 4);
        CHECK_EQ(batch.rows % 64, 0);
        if (!strided || batch.count == 1) CHECK_EQ(batch.rows, 0);
        for (int j = 0; j < batch.count; ++j) {
          int e = p.data.at(p.experts + hot++);
          CHECK(counts.at(e) >= 32);
          CHECK_EQ(p.data.at(e), rows);
          if (batch.rows) CHECK(batch.rows >= counts[e]);
          rows += batch.rows ? batch.rows : counts[e];
          seen[e] += counts[e];
        }
      }
      CHECK_EQ(hot, p.hot);
      CHECK_EQ(rows, p.hot_rows);
      for (int i = 0; i < p.tiles(); ++i) {
        const auto off = p.experts + p.hot + 3 * i;
        const int e = p.data.at(off), n = p.data.at(off + 2);
        CHECK(n >= 1 && n <= 4 && counts.at(e) < 32);
        CHECK_EQ(p.data.at(off + 1), rows);
        CHECK_EQ(p.data.at(e) + seen[e], rows);
        seen[e] += n;
        rows += n;
      }
      CHECK(seen == counts);
      CHECK_EQ(rows, p.rows);
    }
  }
}

template <class T>
static corex::CxDeviceBuffer upload(const std::vector<T>& src) {
  corex::CxDeviceBuffer buf(src.size() * sizeof(T));
  buf.copy_host_to_device(src.data(), src.size() * sizeof(T));
  return buf;
}

template <class T>
static std::vector<T> download(corex::CxDeviceBuffer& buf, size_t n) {
  std::vector<T> dst(n);
  buf.copy_device_to_host(dst.data(), n * sizeof(T));
  return dst;
}

TEST(corex_q4_small_expert_tiles_match_individual_launches) {
  using namespace corex;
  int count = 0;
  if (corex::detail::cudaGetDeviceCount(&count) != 0 || count == 0) return;
  CxDevice device;
  const std::vector<int32_t> counts{0, 3, 4, 5, 9};
  Q4ExpertPlan plan(counts, 32, 4, true);
  auto data = upload(plan.data);
  const auto* tiles = static_cast<const int32_t*>(data.ptr()) + plan.experts;
  std::mt19937 rng(18);
  constexpr int h = 2048;
  char err[256];
  auto st = device.stream();
  for (int width : {128, 256, 512}) {
    std::vector<uint32_t> w(plan.experts * 2 * width * h / 8);
    for (auto& v : w) v = rng();
    auto weights = upload(w);
    auto scales = upload(std::vector<uint16_t>(plan.experts * 2 * width * h / 128, 0x2000));
    std::vector<uint16_t> input(plan.rows * h);
    for (auto& v : input) v = 0x2c00 + rng() % 1024;
    auto x = upload(input);
    CxDeviceBuffer mid(plan.rows * width * 2), out(plan.rows * h * 4);
    std::vector<uint16_t> gu[2];
    std::vector<float> dn[2];
    for (int batched : {0, 1}) {
      mid.zero_async(plan.rows * width * 2, st);
      out.zero_async(plan.rows * h * 4, st);
      if (batched) {
        CHECK_EQ(coffin_q4_moe_small_tiles(weights.ptr(), scales.ptr(), x.ptr(), mid.ptr(),
            tiles, plan.tiles(), 0, width, h, st, err, sizeof(err)), 0);
        CHECK_EQ(coffin_q4_moe_small_tiles(weights.ptr(), scales.ptr(), mid.ptr(), out.ptr(),
            tiles, plan.tiles(), 1, width, h, st, err, sizeof(err)), 0);
      } else {
        for (int e = 0; e < plan.experts; ++e) {
          CHECK_EQ(coffin_moe_w4g128_gu_silu_one_range(weights.ptr(), scales.ptr(), x.ptr(),
              mid.ptr(), e, plan.data[e], counts[e], width, h, st, err, sizeof(err)), 0);
          CHECK_EQ(coffin_moe_w4g128_down_one_range(weights.ptr(), scales.ptr(), mid.ptr(),
              out.ptr(), e, plan.data[e], counts[e], h, width, st, err, sizeof(err)), 0);
        }
      }
      device.synchronize();
      gu[batched] = download<uint16_t>(mid, plan.rows * width);
      dn[batched] = download<float>(out, plan.rows * h);
    }
    CHECK(gu[0] == gu[1]);
    CHECK(dn[0] == dn[1]);
  }
}

TEST(corex_q4_ple_gate_keeps_key_and_query_reductions_separate) {
  using namespace corex;
  int count = 0;
  if (corex::detail::cudaGetDeviceCount(&count) != 0 || count == 0) return;
  CxDevice device;
  constexpr int t = 257, h = 2048, c = 4 * h, n = t * c;
  // Constant inputs of different magnitudes make the four sums distinct.
  auto key = upload(std::vector<float>(n, 2.f)), value = upload(std::vector<float>(t * h, 1.f));
  auto norm = upload(std::vector<float>(c, 0.125f)), conv = upload(std::vector<float>(c * 4, 0.f));
  auto state = upload(std::vector<float>(c * 9, 0.f));
  CxDeviceBuffer next(c * 9 * 4), g(n * 4), gn(n * 4);
  char err[256];
  const float expected = 1.f / (1.f + std::exp(-std::sqrt(std::sqrt(float(h)) / 64.f)));
  for (int run = 0; run < 3; ++run) {
    auto x = upload(std::vector<float>(n, 0.5f));
    CHECK_EQ(coffin_ple_gate_conv_add(key.ptr(), value.ptr(), norm.ptr(), norm.ptr(), norm.ptr(),
        conv.ptr(), state.ptr(), next.ptr(), g.ptr(), gn.ptr(), x.ptr(), t, 4, h, 4, 3,
        1e-6f, device.stream(), err, sizeof(err)), 0);
    device.synchronize();
    const auto output = download<float>(x, n);
    for (float v : output) CHECK(std::fabs(v - 0.5f - expected) < 1e-5f);
  }
}

TEST(corex_q4_hc_prefill_matches_unfused) {
  using namespace corex;
  int count = 0;
  if (corex::detail::cudaGetDeviceCount(&count) != 0 || count == 0) return;
  CxDevice device;
  std::mt19937 rng(1234);
  auto input = [&](int n, float lo, float hi) {
    std::vector<float> v(n);
    for (float& f : v) f = std::uniform_real_distribution<float>(lo, hi)(rng);
    return upload(v);
  };
  constexpr int t = 37, h = 2048, k = h * 4, ld = k + 32;
  std::vector<int32_t> acc(t * ld);
  for (auto& v : acc) v = static_cast<int>(rng() % 300001) - 150000;
  auto c = upload(acc), a = input(t, 0.f, 0.01f), b = input(k, 0.f, 0.006f);
  auto x = input(t * k, -1.f, 1.f), dh = input(t * h, -0.2f, 0.2f);
  auto gain = input(k, 0.1f, 1.1f), gate = input(t * 4, 0.f, 2.f);
  char err[256];
  auto st = device.stream();
  CxDeviceBuffer up(t * k * 4), out(t * k * 4), xn(t * k * 4);
  CxDeviceBuffer f16(t * k * 2), q(t * k), scale(t * 4), f(t * h * 4);
  std::vector<float> residual[2], norm[2], mix[2], ns[2], ms[2];
  std::vector<uint16_t> half[2];
  std::vector<int8_t> nq[2], mq[2];
  for (int fused : {0, 1}) {
    // Requesting the extra FP16 output forces the generic injection kernel.
    CHECK_EQ(coffin_hc_inject_grouped_rms_multi(dh.ptr(), x.ptr(), gate.ptr(), gain.ptr(),
        out.ptr(), xn.ptr(), fused ? nullptr : f16.ptr(), nullptr, q.ptr(), scale.ptr(),
        t, 4, h, 1e-6f, st, err, sizeof(err)), 0);
    device.synchronize();
    residual[fused] = download<float>(out, t * k);
    norm[fused] = download<float>(xn, t * k);
    nq[fused] = download<int8_t>(q, t * k);
    ns[fused] = download<float>(scale, t);
    if (fused) {
      CHECK_EQ(coffin_q4_hc_mix_i32(c.ptr(), ld, a.ptr(), b.ptr(), x.ptr(), f.ptr(),
          f16.ptr(), q.ptr(), scale.ptr(), t, st, err, sizeof(err)), 0);
    } else {
      CHECK_EQ(coffin_w8a8_epilogue_ldc(c.ptr(), a.ptr(), b.ptr(), up.ptr(),
          t, k, ld, k, 0, st, err, sizeof(err)), 0);
      CHECK_EQ(coffin_hc_up_mix_prefill(up.ptr(), x.ptr(), f.ptr(), f16.ptr(),
          q.ptr(), scale.ptr(), t, 4, h, st, err, sizeof(err)), 0);
    }
    device.synchronize();
    mix[fused] = download<float>(f, t * h);
    half[fused] = download<uint16_t>(f16, t * h);
    mq[fused] = download<int8_t>(q, t * h);
    ms[fused] = download<float>(scale, t);
  }
  CHECK(residual[0] == residual[1]);
  CHECK(norm[0] == norm[1]);
  CHECK(nq[0] == nq[1]);
  CHECK(ns[0] == ns[1]);
  CHECK(mix[0] == mix[1]);
  CHECK(half[0] == half[1]);
  CHECK(mq[0] == mq[1]);
  CHECK(ms[0] == ms[1]);
}

TEST(corex_q4_decode_router_matches_f32) {
  using namespace corex;
  int count = 0;
  if (corex::detail::cudaGetDeviceCount(&count) != 0 || count == 0) return;
  CxDevice device;
  constexpr int E = 256, H = 2048, K = 8;
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-0.3f, 0.3f);
  std::vector<float> x(H), w(E * H);
  std::vector<uint16_t> bf(E * H);
  for (float& v : x) v = dist(rng);
  CxDeviceBuffer dx(H * 4), dw(E * H * 4), db(E * H * 2);
  CxDeviceBuffer logits(E * 4), ids(K * 4), weights(K * 4);
  dx.copy_host_to_device(x.data(), H * 4);
  char err[256];
  for (int sample = 0; sample < 3; ++sample) {
    for (int i = 0; i < E * H; ++i) {
      // Random, all tied, then a single winner and 255 underflowed probabilities.
      float v = sample == 0 ? dist(rng) : 0.f;
      if (sample == 2 && i / H == 127) v = x[i % H] * 16.f;
      bf[i] = f32_to_bf16(v);
      w[i] = bf16_to_f32(bf[i]);
    }
    dw.copy_host_to_device(w.data(), E * H * 4);
    db.copy_host_to_device(bf.data(), E * H * 2);
    for (int norm : {0, 1}) {
      std::vector<float> ref_logits(E), ref_weights(K), values(E), probs(K);
      std::vector<int32_t> ref_ids(K), selected(K);
      CHECK_EQ(coffin_moe_router_topk_f32(dw.ptr(), dx.ptr(), logits.ptr(), ids.ptr(),
          weights.ptr(), 1, E, H, K, norm, device.stream(), err, sizeof(err)), 0);
      device.synchronize();
      logits.copy_device_to_host(ref_logits.data(), E * 4);
      ids.copy_device_to_host(ref_ids.data(), K * 4);
      weights.copy_device_to_host(ref_weights.data(), K * 4);
      for (int use_bf16 : {0, 1}) {
        CHECK_EQ(coffin_q4_router_top8_decode(use_bf16 ? db.ptr() : dw.ptr(), use_bf16,
            dx.ptr(), logits.ptr(), ids.ptr(), weights.ptr(), norm, device.stream(),
            err, sizeof(err)), 0);
        device.synchronize();
        logits.copy_device_to_host(values.data(), E * 4);
        ids.copy_device_to_host(selected.data(), K * 4);
        weights.copy_device_to_host(probs.data(), K * 4);
        CHECK_VEC_NEAR(ref_logits, values, 0);
        CHECK(ref_ids == selected);
        CHECK_VEC_NEAR(ref_weights, probs, 0);
      }
    }
  }
}

TEST(corex_q4_fused_bf16_decode_matches_state_and_output) {
  using namespace corex;
  int count = 0;
  if (corex::detail::cudaGetDeviceCount(&count) != 0 || count == 0) return;
  CxDevice device;
  std::mt19937 rng(17);
  auto input = [&](int n) {
    std::vector<float> host(n);
    for (auto& v : host) v = std::uniform_real_distribution<float>(-0.5f, 0.5f)(rng);
    CxDeviceBuffer buf(n * sizeof(float));
    buf.copy_host_to_device(host.data(), n * sizeof(float));
    return buf;
  };
  constexpr int d = 128, nv = 32, rep = 2, vd = nv * d, kd = vd / rep;
  constexpr int channels = 2 * kd + vd;
  auto w = input(channels * 4), x = input(channels), b = input(nv), a = input(nv);
  auto decay = input(nv), bias = input(nv), history = input(channels * 3);
  auto norm = input(d), z = input(vd);
  CxDeviceBuffer q(vd * 4), k(vd * 4), v(vd * 4), beta(nv * 4), g(nv * 4);
  std::vector<float> init(vd * d);
  for (auto& f : init) f = std::uniform_real_distribution<float>(-0.1f, 0.1f)(rng);
  std::vector<float> ring[2], state[2];
  std::vector<uint16_t> output[2];
  char err[256];
  auto stream = device.stream();
  for (int fused : {0, 1}) {
    CxDeviceBuffer next(channels * 3 * 4), rec(vd * d * 4), y(vd * 2);
    rec.copy_host_to_device(init.data(), vd * d * 4);
    if (fused) {
      CHECK_EQ(coffin_conv_delta_rms_gated_sig_bf16_decode(
          w.ptr(), x.ptr(), b.ptr(), a.ptr(), decay.ptr(), bias.ptr(), history.ptr(),
          next.ptr(), rec.ptr(), norm.ptr(), z.ptr(), y.ptr(), 0.08838835f, rep, nv,
          d, d, kd, 1e-6f, stream, err, sizeof(err)), 0);
    } else {
      CHECK_EQ(coffin_conv_delta_prologue_decode(
          w.ptr(), x.ptr(), b.ptr(), a.ptr(), decay.ptr(), bias.ptr(), history.ptr(),
          next.ptr(), q.ptr(), k.ptr(), v.ptr(), beta.ptr(), g.ptr(), 0.08838835f,
          rep, nv, d, d, kd, channels, stream, err, sizeof(err)), 0);
      CHECK_EQ(coffin_delta_rms_gated_sig_bf16(q.ptr(), k.ptr(), v.ptr(), beta.ptr(),
          g.ptr(), rec.ptr(), norm.ptr(), z.ptr(), y.ptr(), nv, d, d, 1e-6f,
          stream, err, sizeof(err)), 0);
    }
    device.synchronize();
    ring[fused].resize(channels * 3);
    state[fused].resize(vd * d);
    output[fused].resize(vd);
    next.copy_device_to_host(ring[fused].data(), channels * 3 * 4);
    rec.copy_device_to_host(state[fused].data(), vd * d * 4);
    y.copy_device_to_host(output[fused].data(), vd * 2);
  }
  CHECK_VEC_NEAR(ring[0], ring[1], 0);
  CHECK_VEC_NEAR(state[0], state[1], 0);
  CHECK(output[0] == output[1]);
}

}  // namespace
}  // namespace coffin
#endif
