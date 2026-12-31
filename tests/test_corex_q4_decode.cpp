#ifdef COFFIN_HAVE_COREX
#include "coffin/corex/corex_abi.h"
#include "coffin/corex/corex_runtime.h"
#include "coffin/dtype.hpp"
#include "test_util.hpp"

#include <random>

namespace coffin {
namespace {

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
