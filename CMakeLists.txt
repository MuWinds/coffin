cmake_minimum_required(VERSION 3.16)
project(coffin_cpp VERSION 0.1.0 LANGUAGES CXX)

# coffin.cpp -- a llama.cpp-style C++17 inference engine for Coffin checkpoints
#
#   cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
#   cmake --build build
#   ctest --test-dir build --output-on-failure

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

option(COFFIN_BUILD_TESTS "Build the coffin-tests binary" ON)
option(COFFIN_BUILD_TOOLS "Build coffin-cli / coffin-server / coffin-quantize" ON)
option(COFFIN_NATIVE "Compile with -march=native" OFF)

find_package(Threads REQUIRED)

# Optional OpenMP: when found it backs the #ifdef _OPENMP parallel pragmas in the
# image-model pipelines. Missing OpenMP is non-fatal; the build keeps threads only.
find_package(OpenMP)

# Engine core lives in src/, accelerator backends live in backends/<name>/.
# Every backend TU is internally guarded (COFFIN_HAVE_<NAME>) so the default
# CPU-only build compiles the factory stubs and nothing else from them.
file(GLOB COFFIN_LIB_SOURCES CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/models/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/models/*/*.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/backends/*/*.cpp")
file(GLOB COFFIN_LIB_HEADERS CONFIGURE_DEPENDS
  "${CMAKE_CURRENT_SOURCE_DIR}/include/coffin/*.hpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/include/coffin/models/*/*.hpp")

add_library(coffin STATIC ${COFFIN_LIB_SOURCES} ${COFFIN_LIB_HEADERS})
target_include_directories(coffin PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(coffin PUBLIC Threads::Threads)
# Keep the dependency-free reader available on systems without zlib.
find_package(ZLIB QUIET)
if(ZLIB_FOUND)
  target_link_libraries(coffin PRIVATE ZLIB::ZLIB)
  set_property(SOURCE src/image_io.cpp tests/test_image_io.cpp
    APPEND PROPERTY COMPILE_DEFINITIONS COFFIN_HAVE_ZLIB=1)
  message(STATUS "PNG input: system zlib")
else()
  message(STATUS "PNG input: uncompressed blocks only (zlib not found)")
endif()
if(OpenMP_CXX_FOUND)
  target_link_libraries(coffin PUBLIC OpenMP::OpenMP_CXX)
endif()
if(WIN32)
  target_link_libraries(coffin PUBLIC ws2_32)
endif()
if(MSVC)
  target_compile_options(coffin PRIVATE /W3 /utf-8)
else()
  target_compile_options(coffin PRIVATE -Wall -Wextra -Wno-unused-parameter
    -Wno-missing-field-initializers -Wno-sign-compare)
endif()
if(COFFIN_NATIVE)
  target_compile_options(coffin PUBLIC $<$<NOT:$<CXX_COMPILER_ID:MSVC>>:-march=native>)
endif()

# Optional accelerator backends. Each cmake/<name>.cmake snippet owns its own
# option (COFFIN_ENABLE_<NAME>, default OFF) and adds the kernel sources /
# compile definitions to the `coffin` target. The host-side factory
# (backends/<name>/) always compiles and returns a clear error when the SDK was
# not enabled.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/hip.cmake")
  include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/hip.cmake")
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/cmake/corex.cmake")
  include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/corex.cmake")
endif()

if(COFFIN_BUILD_TOOLS)
  file(GLOB COFFIN_TOOL_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/tools/*.cpp")
  foreach(tool_src ${COFFIN_TOOL_SOURCES})
    get_filename_component(tool_name "${tool_src}" NAME_WE)
    add_executable(${tool_name} "${tool_src}")
    target_link_libraries(${tool_name} PRIVATE coffin)
    if(NOT MSVC)
      target_compile_options(${tool_name} PRIVATE -Wall -Wextra -Wno-unused-parameter)
    endif()
    # Keep every platform's executables under ${BUILD_DIR}/bin, matching the layout
    # the cluster scripts look for (Linux included).
    set_target_properties(${tool_name} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
  endforeach()
endif()

if(COFFIN_BUILD_TESTS)
  file(GLOB COFFIN_TEST_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_*.cpp")
  if(COFFIN_TEST_SOURCES)
    add_executable(coffin-tests ${COFFIN_TEST_SOURCES})
    target_include_directories(coffin-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
    target_link_libraries(coffin-tests PRIVATE coffin)
    if(COFFIN_ENABLE_COREX)
      target_compile_definitions(coffin-tests PRIVATE COFFIN_HAVE_COREX=1)
      target_include_directories(coffin-tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/backends/corex/include")
    endif()
    target_compile_definitions(coffin-tests PRIVATE
      COFFIN_TEST_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests")
    if(NOT MSVC)
      target_compile_options(coffin-tests PRIVATE -Wall -Wextra -Wno-unused-parameter)
    endif()
    set_target_properties(coffin-tests PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
    enable_testing()
    add_test(NAME coffin-tests COMMAND coffin-tests)
  endif()
endif()
