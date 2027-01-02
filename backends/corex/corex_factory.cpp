// @file corex_factory.cpp
// @brief Factories that turn a `Backend` handle into CoreX backends and device
//        runners. Always compiled: when the CoreX SDK is not enabled
//        (`COFFIN_HAVE_COREX` undefined) the same symbols return an explicit
//        "not compiled in" error instead of failing at link time.

#include "coffin/backend_accel.hpp"
#include "corex_common.hpp"

#ifdef COFFIN_HAVE_COREX

#include "runner_qwen35.hpp"
#include "runner_qwen4.hpp"
#include "runner_qwen4_tp.hpp"
#include "runner_qwen4_vision.hpp"

namespace coffin {

std::unique_ptr<Backend> create_corex_backend(std::string* err) {
  try {
    return std::unique_ptr<Backend>(new corex_detail::CorexBackend());
  } catch (const std::exception& e) {
    if (err != nullptr) *err = std::string("CoreX backend open failed: ") + e.what();
    return nullptr;
  }
}

std::vector<float> corex_vision_forward(Backend& b, const Qwen4VisionSpec& spec,
                                        const std::vector<float>& pixel_values,
                                        const std::vector<int>& grid_thw) {
  auto* cx = dynamic_cast<corex_detail::CorexBackend*>(&b);
  if (cx == nullptr) throw std::runtime_error("corex_vision_forward: not a CoreX backend");
  corex_detail::CorexVisionEngine engine(*cx, spec);
  return engine.forward(pixel_values, grid_thw);
}

std::unique_ptr<Qwen35DeviceRunner> create_corex_qwen35_runner(
    Backend& b, const Qwen35DeviceSpec& spec, std::string* err) {
  auto* cx = dynamic_cast<corex_detail::CorexBackend*>(&b);
  if (cx == nullptr) return nullptr;
  try {
    return std::unique_ptr<Qwen35DeviceRunner>(new corex_detail::CorexQwen35Runner(*cx, spec));
  } catch (const std::exception& e) {
    if (err != nullptr) *err = std::string("CoreX Qwen35 runner init failed: ") + e.what();
    return nullptr;
  }
}

std::unique_ptr<Qwen4DeviceRunner> create_corex_qwen4_runner(
    Backend& b, const Qwen4DeviceSpec& spec, std::string* err) {
  auto* cx = dynamic_cast<corex_detail::CorexBackend*>(&b);
  if (cx == nullptr) return nullptr;
  try {
    if (spec.tp_world > 1) {
      return std::unique_ptr<Qwen4DeviceRunner>(new corex_detail::CorexQwen4TpRunner(spec));
    }
    return std::unique_ptr<Qwen4DeviceRunner>(new corex_detail::CorexQwen4Runner(*cx, spec));
  } catch (const std::exception& e) {
    if (err != nullptr) *err = std::string("CoreX Qwen4 runner init failed: ") + e.what();
    return nullptr;
  }
}

}  // namespace coffin

#else  // !COFFIN_HAVE_COREX

namespace coffin {

std::unique_ptr<Backend> create_corex_backend(std::string* err) {
  if (err != nullptr) {
    *err = "CoreX backend not compiled in (configure with -DCOFFIN_ENABLE_COREX=ON "
           "and the CoreX SDK)";
  }
  return nullptr;
}

std::unique_ptr<Qwen35DeviceRunner> create_corex_qwen35_runner(
    Backend& b, const Qwen35DeviceSpec& spec, std::string* err) {
  (void)b;
  (void)spec;
  if (err != nullptr) *err = "CoreX backend not compiled in";
  return nullptr;
}

std::unique_ptr<Qwen4DeviceRunner> create_corex_qwen4_runner(
    Backend& b, const Qwen4DeviceSpec& spec, std::string* err) {
  (void)b;
  (void)spec;
  if (err != nullptr) *err = "CoreX backend not compiled in";
  return nullptr;
}

std::vector<float> corex_vision_forward(Backend& b, const Qwen4VisionSpec& spec,
                                        const std::vector<float>& pixel_values,
                                        const std::vector<int>& grid_thw) {
  (void)b;
  (void)spec;
  (void)pixel_values;
  (void)grid_thw;
  throw std::runtime_error("CoreX backend not compiled in");
}

}  // namespace coffin

#endif  // COFFIN_HAVE_COREX
