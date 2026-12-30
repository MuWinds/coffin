#include "test_util.hpp"

#include <cstring>
#include <iostream>

namespace coffin {
namespace test {

int run_all(int argc, char** argv) {
  const char* filter = argc > 1 ? argv[1] : nullptr;
  int passed = 0, failed = 0, skipped = 0;
  for (const Case& c : registry()) {
    if (filter && *filter && std::strstr(c.name, filter) == nullptr) {
      ++skipped;
      continue;
    }
    try {
      c.fn();
      std::cout << "[  OK  ] " << c.name << "\n";
      ++passed;
    } catch (const std::exception& e) {
      std::cout << "[ FAIL ] " << c.name << ": " << e.what() << "\n";
      ++failed;
    } catch (...) {
      std::cout << "[ FAIL ] " << c.name << ": unknown exception\n";
      ++failed;
    }
  }
  std::cout << "\n" << passed << " passed, " << failed << " failed";
  if (skipped) std::cout << ", " << skipped << " filtered out";
  std::cout << "\n";
  return failed == 0 ? 0 : 1;
}

}  // namespace test
}  // namespace coffin

int main(int argc, char** argv) { return coffin::test::run_all(argc, argv); }