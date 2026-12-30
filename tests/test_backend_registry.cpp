// Coffin.cpp -- backend registry selection tests.
//
// Covers enumeration, factory install, failure isolation and the
// COFFIN_BACKEND default. hip/corex availability depends on the build; these
// tests never assert either direction for those two backends.

#include "test_util.hpp"

#include "coffin/backend.hpp"
#include "coffin/backend_registry.hpp"

#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace {

#ifdef _WIN32
void set_env(const char* name, const char* value) {
  _putenv_s(name, value ? value : "");
}
void unset_env(const char* name) {
  _putenv_s(name, "");
}
#else
void set_env(const char* name, const char* value) {
  setenv(name, value, 1);
}
void unset_env(const char* name) {
  unsetenv(name);
}
#endif

// Restores the prior environment value on scope exit.
struct EnvGuard {
  std::string name;
  std::string old_value;
  bool had_old;

  EnvGuard(const char* n, const char* v) : name(n) {
    const char* cur = std::getenv(n);
    had_old = (cur != nullptr);
    old_value = cur ? std::string(cur) : std::string();
    if (v != nullptr) set_env(name.c_str(), v);
    else unset_env(name.c_str());
  }

  ~EnvGuard() {
    if (had_old) set_env(name.c_str(), old_value.c_str());
    else unset_env(name.c_str());
  }
};

bool contains(const std::vector<std::string>& names, const std::string& target) {
  for (const std::string& n : names) {
    if (n == target) return true;
  }
  return false;
}

}  // namespace

TEST(registry_lists_cpu) {
  const std::vector<std::string> avail = coffin::available_backends();
  CHECK(contains(avail, "cpu"));
}

TEST(registry_create_cpu) {
  std::string err;
  std::unique_ptr<coffin::Backend> b = coffin::create_backend("cpu", &err);
  CHECK(b != nullptr);
  CHECK_EQ(std::string(b->name()), std::string("cpu"));
  CHECK(err.empty());
}

TEST(registry_create_unknown_null) {
  std::string err;
  std::unique_ptr<coffin::Backend> b = coffin::create_backend("nope", &err);
  CHECK(b == nullptr);
  CHECK(!err.empty());
  CHECK(err.find("nope") != std::string::npos);
}

TEST(registry_select_cpu_installs) {
  std::string err;
  CHECK(coffin::select_backend("cpu", &err));
  CHECK_EQ(std::string(coffin::backend().name()), std::string("cpu"));
  CHECK(err.empty());
}

TEST(registry_select_unknown_keeps_current) {
  const std::string before = coffin::backend().name();
  std::string err;
  CHECK(!coffin::select_backend("nope", &err));
  CHECK(!err.empty());
  CHECK_EQ(std::string(coffin::backend().name()), before);
}

TEST(registry_default_is_cpu) {
  EnvGuard guard("COFFIN_BACKEND", nullptr);
  CHECK_EQ(coffin::default_backend_name(), std::string("cpu"));
}

TEST(registry_default_reads_env) {
  EnvGuard guard("COFFIN_BACKEND", "hip");
  CHECK_EQ(coffin::default_backend_name(), std::string("hip"));
}
