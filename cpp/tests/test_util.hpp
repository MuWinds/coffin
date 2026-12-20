// Tiny self-contained test harness shared by all coffin-tests translation units.
#pragma once

#include <cmath>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <iostream>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace coffin {
namespace test {

struct Failure : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct Case {
  const char* name;
  void (*fn)();
};

inline std::vector<Case>& registry() {
  static std::vector<Case> r;
  return r;
}

struct Registrar {
  Registrar(const char* name, void (*fn)()) { registry().push_back({name, fn}); }
};

int run_all(int argc, char** argv);

template <typename T, typename = void>
struct is_streamable : std::false_type {};
template <typename T>
struct is_streamable<T, std::void_t<decltype(std::declval<std::ostream&>() << std::declval<const T&>())>>
    : std::true_type {};

template <typename T>
std::string to_str(const T& v) {
  if constexpr (std::is_enum<T>::value) {
    return std::to_string(static_cast<long long>(v));
  } else if constexpr (is_streamable<T>::value) {
    std::ostringstream os;
    os << v;
    return os.str();
  } else {
    return "?";
  }
}

template <typename A, typename B>
std::string fmt_pair(const A& a, const B& b) {
  return to_str(a) + " vs " + to_str(b);
}

[[noreturn]] inline void fail(const std::string& msg) { throw Failure(msg); }

inline std::string loc(const char* file, int line) {
  std::string s = file;
  s += ":";
  s += std::to_string(line);
  return s;
}

// Root for scratch files the tests create. Honours ``COFFIN_TEST_TMP`` so a
// restricted sandbox (where the OS temp dir is not writable for child processes)
// can redirect scratch to a project-local writable folder; otherwise it falls
// back to the system temp directory, matching the historical behaviour.
inline std::filesystem::path test_tmp_root() {
  if (const char* e = std::getenv("COFFIN_TEST_TMP"); e != nullptr && *e != '\0')
    return std::filesystem::path(e);
  return std::filesystem::temp_directory_path() / "coffin-cpp-test";
}

// Ensure ``root/name`` exists and return it as a path.
inline std::filesystem::path test_tmp_path(const std::string& name) {
  std::filesystem::path d = test_tmp_root() / name;
  std::error_code ec;
  std::filesystem::create_directories(d, ec);
  return d;
}

}  // namespace test
}  // namespace coffin

#define TEST(name)                                                              \
  static void coffin_test_##name();                                             \
  static ::coffin::test::Registrar coffin_reg_##name(#name, coffin_test_##name); \
  static void coffin_test_##name()

#define CHECK(cond)                                                             \
  do {                                                                          \
    if (!(cond)) {                                                              \
      std::string _m = "CHECK failed: ";                                        \
      _m += #cond;                                                              \
      _m += " at ";                                                             \
      _m += ::coffin::test::loc(__FILE__, __LINE__);                            \
      ::coffin::test::fail(_m);                                                 \
    }                                                                           \
  } while (0)

#define CHECK_EQ(a, b)                                                          \
  do {                                                                          \
    auto _va = (a);                                                             \
    auto _vb = (b);                                                             \
    if (!(_va == _vb)) {                                                        \
      std::string _m = "CHECK_EQ failed: ";                                      \
      _m += #a;                                                                 \
      _m += " == ";                                                             \
      _m += #b;                                                                 \
      _m += " (";                                                               \
      _m += ::coffin::test::fmt_pair(_va, _vb);                                 \
      _m += ") at ";                                                            \
      _m += ::coffin::test::loc(__FILE__, __LINE__);                            \
      ::coffin::test::fail(_m);                                                 \
    }                                                                           \
  } while (0)

#define CHECK_NEAR(a, b, tol)                                                   \
  do {                                                                          \
    double _va = static_cast<double>(a);                                        \
    double _vb = static_cast<double>(b);                                        \
    if (!(std::fabs(_va - _vb) <= static_cast<double>(tol))) {                  \
      std::string _m = "CHECK_NEAR failed: ";                                   \
      _m += #a;                                                                 \
      _m += " ~ ";                                                              \
      _m += #b;                                                                 \
      _m += " (";                                                               \
      _m += std::to_string(_va);                                                \
      _m += " vs ";                                                             \
      _m += std::to_string(_vb);                                                \
      _m += ", tol ";                                                           \
      _m += std::to_string(static_cast<double>(tol));                           \
      _m += ") at ";                                                            \
      _m += ::coffin::test::loc(__FILE__, __LINE__);                            \
      ::coffin::test::fail(_m);                                                 \
    }                                                                           \
  } while (0)

#define CHECK_THROWS(expr)                                                      \
  do {                                                                          \
    bool _threw = false;                                                        \
    try {                                                                       \
      (void)(expr);                                                             \
    } catch (const std::exception&) {                                           \
      _threw = true;                                                            \
    }                                                                           \
    if (!_threw) {                                                              \
      std::string _m = "CHECK_THROWS failed: ";                                 \
      _m += #expr;                                                              \
      _m += " at ";                                                             \
      _m += ::coffin::test::loc(__FILE__, __LINE__);                            \
      ::coffin::test::fail(_m);                                                 \
    }                                                                           \
  } while (0)

#define CHECK_THROWS_AS(expr, ExType)                                           \
  do {                                                                          \
    bool _threw = false;                                                        \
    try {                                                                       \
      (void)(expr);                                                             \
    } catch (const ExType&) {                                                   \
      _threw = true;                                                            \
    } catch (const std::exception& _e) {                                        \
      std::string _m = "CHECK_THROWS_AS(";                                      \
      _m += #expr;                                                              \
      _m += ", ";                                                               \
      _m += #ExType;                                                            \
      _m += ") threw wrong type: ";                                             \
      _m += _e.what();                                                          \
      _m += " at ";                                                             \
      _m += ::coffin::test::loc(__FILE__, __LINE__);                            \
      ::coffin::test::fail(_m);                                                 \
    }                                                                           \
    if (!_threw) {                                                              \
      std::string _m = "CHECK_THROWS_AS failed: ";                              \
      _m += #expr;                                                              \
      _m += " at ";                                                             \
      _m += ::coffin::test::loc(__FILE__, __LINE__);                            \
      ::coffin::test::fail(_m);                                                 \
    }                                                                           \
  } while (0)

#define CHECK_VEC_NEAR(a, b, tol)                                               \
  do {                                                                          \
    const auto& _a = (a);                                                       \
    const auto& _b = (b);                                                       \
    if (_a.size() != _b.size()) {                                               \
      std::string _m = "CHECK_VEC_NEAR size: ";                                 \
      _m += std::to_string(_a.size());                                          \
      _m += " vs ";                                                             \
      _m += std::to_string(_b.size());                                          \
      _m += " at ";                                                             \
      _m += ::coffin::test::loc(__FILE__, __LINE__);                            \
      ::coffin::test::fail(_m);                                                 \
    }                                                                           \
    for (size_t _i = 0; _i < _a.size(); ++_i) {                                 \
      if (!(std::fabs(static_cast<double>(_a[_i]) - static_cast<double>(_b[_i])) <= \
            static_cast<double>(tol))) {                                        \
        std::string _m = "CHECK_VEC_NEAR mismatch at index ";                   \
        _m += std::to_string(_i);                                               \
        _m += ": ";                                                             \
        _m += std::to_string(static_cast<double>(_a[_i]));                      \
        _m += " vs ";                                                           \
        _m += std::to_string(static_cast<double>(_b[_i]));                      \
        _m += " at ";                                                           \
        _m += ::coffin::test::loc(__FILE__, __LINE__);                          \
        ::coffin::test::fail(_m);                                               \
      }                                                                         \
    }                                                                           \
  } while (0)
