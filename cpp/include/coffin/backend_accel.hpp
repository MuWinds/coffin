// Coffin.cpp -- accelerator backend factories (HIP / CoreX).
//
// Each factory is implemented in its own translation unit:
//   * create_hip_backend()    -> src/backend_hip.cpp
//   * create_corex_backend()  -> src/backend_corex.cpp
// The symbols always exist so the default CPU-only build links. When the
// corresponding SDK was not compiled in, the factory returns nullptr and sets
// `*err` to an actionable explanation.
#pragma once

#include "coffin/backend.hpp"

#include <memory>
#include <string>

namespace coffin {

std::unique_ptr<Backend> create_hip_backend(std::string* err);
std::unique_ptr<Backend> create_corex_backend(std::string* err);

}  // namespace coffin