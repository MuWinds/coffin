# Coffin.cpp -- optional HIP (AMD ROCm) backend hook.
#
# Included from CMakeLists.txt after the `coffin` static target exists. This
# snippet owns its own option (COFFIN_ENABLE_HIP, default OFF). When OFF it must
# not touch the default g++/MSVC build: no sources, no definitions, no include
# dirs, no linked libraries.
#
# Environment:
#   ROCM_PATH / HIP_PATH  -- ROCm install prefix (auto-detected by find_package(hip)
#                            on standard paths; set it explicitly when ROCm is in a
#                            non-standard location).
#
# Configure:
#   cmake -S cpp -B cpp/build -DCOFFIN_ENABLE_HIP=ON \
#         -DCMAKE_PREFIX_PATH=/opt/rocm
# Build:
#   cmake --build cpp/build

option(COFFIN_ENABLE_HIP "Build the HIP (AMD ROCm) GPU backend" OFF)

if(COFFIN_ENABLE_HIP)
  # Route kernel TU through the HIP compiler. Enable the HIP CMake language; on a
  # ROCm installation hipcc is picked up automatically. If no HIP toolchain can
  # be found, fail configure with an explicit message rather than silently
  # falling back to the host C++ compiler (which cannot parse <<<>>> launches).
  if(NOT CMAKE_HIP_COMPILER)
    enable_language(HIP)
  endif()

  find_package(hip REQUIRED)

  set(COFFIN_HIP_SOURCES
    "${CMAKE_CURRENT_SOURCE_DIR}/backends/hip/hip_ops.hip")

  target_sources(coffin PRIVATE ${COFFIN_HIP_SOURCES})
  target_compile_definitions(coffin PRIVATE COFFIN_HAVE_HIP=1)
  target_include_directories(coffin PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/backends/hip")
  target_link_libraries(coffin PUBLIC hip::host)

  # Keep the kernel TU on the HIP compiler regardless of the host language.
  set_source_files_properties(${COFFIN_HIP_SOURCES} PROPERTIES LANGUAGE HIP)

  message(STATUS "coffin: HIP backend enabled (hip::host, ${CMAKE_HIP_COMPILER})")
endif()
