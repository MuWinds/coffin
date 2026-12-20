// Coffin.cpp -- backend selection (cpu / hip / corex).
//
// `backend()` in backend.hpp is the process-wide compute backend used by the
// ops and model layers. This module lets callers enumerate the backends this
// build can instantiate and install one of them.
#pragma once

#include "coffin/backend.hpp"

#include <memory>
#include <string>
#include <vector>

namespace coffin {

// Names this build can try to instantiate: always "cpu"; "hip" and "corex" are
// listed when the corresponding SDK was compiled in.
std::vector<std::string> available_backends();

// True when `name` names a backend this build was compiled with.
bool backend_available(const std::string& name);

// Instantiate a backend ("cpu", "hip", "corex"). Returns nullptr and fills
// `*err` (when non-null) if the name is unknown or the build lacks that SDK.
std::unique_ptr<Backend> create_backend(const std::string& name, std::string* err = nullptr);

// Install a backend as the process-wide backend() (nullptr restores the
// built-in CPU backend). Returns false and fills `*err` when the backend is
// unknown/unavailable; the current backend is left untouched on failure.
bool select_backend(const std::string& name, std::string* err = nullptr);

// Reads COFFIN_BACKEND from the environment; defaults to "cpu".
std::string default_backend_name();

}  // namespace coffin