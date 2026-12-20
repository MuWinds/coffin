// Coffin.cpp -- CoreX backend factory tests (CPU-runnable).
//
// These cover the disabled-build contract: when COFFIN_HAVE_COREX is not
// defined, create_corex_backend() returns nullptr and the error message names
// CoreX. Registry enumeration/selection behavior is covered by
// test_backend_registry.cpp.

#include "coffin/backend_accel.hpp"

#include "test_util.hpp"

namespace coffin {
namespace {

TEST(corex_factory_reports_uncompiled_in) {
  std::string err;
  std::unique_ptr<Backend> b = create_corex_backend(&err);
#ifdef COFFIN_HAVE_COREX
  // Compiled in: a real device may still be absent, so either a live backend
  // named "corex" or a nullptr with a CoreX-named error is acceptable.
  if (b) {
    CHECK_EQ(std::string(b->name()), "corex");
  } else {
    CHECK(!err.empty());
    CHECK(err.find("CoreX") != std::string::npos);
  }
#else
  CHECK(b == nullptr);
  CHECK(!err.empty());
  CHECK(err.find("CoreX") != std::string::npos);
#endif
}

}  // namespace
}  // namespace coffin
