// Coffin.cpp -- backend selection (cpu / hip / corex).

#include "coffin/backend_registry.hpp"
#include "coffin/backend_accel.hpp"

#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace coffin {

namespace {

bool env_truthy(const char* v) {
  if (v == nullptr || *v == '\0') return false;
  const std::string s(v);
  return s != "0" && s != "off" && s != "false" && s != "OFF" && s != "FALSE";
}

// Probe factories for compiled-in SDKs. Probe errors are cached so repeated
// calls do not allocate device contexts just to test availability.
struct ProbeState {
  bool hip_checked = false;
  bool hip_ok = false;
  std::string hip_err;
  bool corex_checked = false;
  bool corex_ok = false;
  std::string corex_err;
};

ProbeState& probe() {
  static ProbeState p;
  return p;
}

}  // namespace

std::vector<std::string> available_backends() {
  std::vector<std::string> names;
  names.push_back("cpu");
  ProbeState& p = probe();
  if (!p.hip_checked) {
    p.hip_checked = true;
    std::string err;
    std::unique_ptr<Backend> b = create_hip_backend(&err);
    p.hip_ok = (b != nullptr);
    if (!p.hip_ok) p.hip_err = err;
  }
  if (!p.corex_checked) {
    p.corex_checked = true;
    std::string err;
    std::unique_ptr<Backend> b = create_corex_backend(&err);
    p.corex_ok = (b != nullptr);
    if (!p.corex_ok) p.corex_err = err;
  }
  if (p.hip_ok) names.push_back("hip");
  if (p.corex_ok) names.push_back("corex");
  return names;
}

bool backend_available(const std::string& name) {
  if (name == "cpu") return true;
  const std::vector<std::string> names = available_backends();
  for (const std::string& n : names) {
    if (n == name) return true;
  }
  return false;
}

std::unique_ptr<Backend> create_backend(const std::string& name, std::string* err) {
  if (name == "cpu") {
    return std::unique_ptr<Backend>(new CpuBackend());
  }
  if (name == "hip") {
    std::string e;
    std::unique_ptr<Backend> b = create_hip_backend(&e);
    if (b == nullptr && err != nullptr) *err = e.empty() ? "HIP backend unavailable" : e;
    return b;
  }
  if (name == "corex") {
    std::string e;
    std::unique_ptr<Backend> b = create_corex_backend(&e);
    if (b == nullptr && err != nullptr) *err = e.empty() ? "CoreX backend unavailable" : e;
    return b;
  }
  if (err != nullptr) {
    std::string avail = "cpu";
    for (const std::string& n : available_backends()) {
      if (n != "cpu") avail += ", " + n;
    }
    *err = "unknown or unavailable backend '" + name + "' (available: " + avail + ")";
  }
  return nullptr;
}

bool select_backend(const std::string& name, std::string* err) {
  if (name.empty() || name == "cpu") {
    set_backend(nullptr);
    return true;
  }
  std::string e;
  std::unique_ptr<Backend> b = create_backend(name, &e);
  if (b == nullptr) {
    if (err != nullptr) *err = e;
    return false;
  }
  // Keep the installed instance alive for the rest of the process.
  static std::vector<std::unique_ptr<Backend>> installed;
  Backend* raw = b.get();
  installed.push_back(std::move(b));
  set_backend(raw);
  return true;
}

std::string default_backend_name() {
  const char* env = std::getenv("COFFIN_BACKEND");
  if (env_truthy(env)) return std::string(env);
  return "cpu";
}

}  // namespace coffin