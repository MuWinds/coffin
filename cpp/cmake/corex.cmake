# Optional CoreX backend (default OFF). Included from the top-level
# CMakeLists.txt after the `coffin` target has been defined.
#
# OFF: the default CPU-only host build is untouched; no CoreX header, source or
#      runtime is referenced.
# ON : locate the CoreX SDK / toolchain, compile the device kernels under
#      backends/corex/kernels, define COFFIN_HAVE_COREX=1, and link the CoreX
#      runtime. Mirrors coffin/cxrt/build.py and the Python corex backend.

option(COFFIN_ENABLE_COREX "Build the CoreX GPU backend (requires the CoreX SDK)" OFF)

if(COFFIN_ENABLE_COREX)
  # Resolve the SDK prefix: -DCOREX_ROOT=... > COREX_ROOT env > default install.
  if(NOT DEFINED COREX_ROOT)
    if(DEFINED ENV{COREX_ROOT})
      set(COREX_ROOT "$ENV{COREX_ROOT}" CACHE PATH "CoreX SDK install prefix")
    else()
      set(COREX_ROOT "/usr/local/corex" CACHE PATH "CoreX SDK install prefix")
    endif()
  endif()

  find_path(COREX_SDK_INCLUDE_DIR
    NAMES cuda_runtime.h
    PATHS "${COREX_ROOT}/include" "${COREX_ROOT}/cuda/include"
    NO_DEFAULT_PATH)
  find_library(COREX_RUNTIME_LIBRARY
    NAMES cudart libcudart
    PATHS "${COREX_ROOT}/lib" "${COREX_ROOT}/lib64"
    NO_DEFAULT_PATH)
  find_program(COREX_CLANGXX
    NAMES clang++
    PATHS "${COREX_ROOT}/bin"
    NO_DEFAULT_PATH)

  if(NOT COREX_SDK_INCLUDE_DIR)
    message(FATAL_ERROR
      "CoreX SDK headers not found under ${COREX_ROOT}; set COREX_ROOT to the SDK "
      "prefix (expect cuda_runtime.h under include/).")
  endif()
  if(NOT COREX_RUNTIME_LIBRARY)
    message(FATAL_ERROR
      "CoreX runtime (libcudart) not found under ${COREX_ROOT}; check COREX_ROOT.")
  endif()
  if(NOT COREX_CLANGXX)
    message(FATAL_ERROR
      "CoreX clang++ not found under ${COREX_ROOT}/bin; check COREX_ROOT.")
  endif()

  set(COREX_KERNEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/backends/corex/kernels")
  set(COREX_KERNEL_SOURCES
    "${COREX_KERNEL_DIR}/gemv.cu"
    "${COREX_KERNEL_DIR}/seq_gemm.cu"
    "${COREX_KERNEL_DIR}/norm.cu"
    "${COREX_KERNEL_DIR}/attn.cu"
    "${COREX_KERNEL_DIR}/attn_slice.cu"
    "${COREX_KERNEL_DIR}/conv.cu"
    "${COREX_KERNEL_DIR}/delta.cu"
    "${COREX_KERNEL_DIR}/delta_prologue.cu")

  target_compile_definitions(coffin PRIVATE COFFIN_HAVE_COREX=1)
  target_include_directories(coffin PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/backends/corex/include"
    "${COREX_SDK_INCLUDE_DIR}")

  # Device kernels use the CoreX clang CUDA dialect, mirroring
  # coffin/cxrt/build.py:
  #   clang++ -x cuda --cuda-path=$COREX_ROOT --cuda-gpu-arch=ivcore10
  # The ON build expects the toolchain configured as the host compiler on the
  # CoreX cluster (see backends/corex/README.md, "Build").
  foreach(kernel_src ${COREX_KERNEL_SOURCES})
    set_source_files_properties("${kernel_src}" PROPERTIES
      LANGUAGE CXX
      COMPILE_FLAGS "-x cuda --cuda-path=${COREX_ROOT} --cuda-gpu-arch=ivcore10")
  endforeach()
  target_sources(coffin PRIVATE ${COREX_KERNEL_SOURCES})
  target_link_libraries(coffin PRIVATE "${COREX_RUNTIME_LIBRARY}")

  message(STATUS "CoreX backend enabled (SDK: ${COREX_ROOT}, arch: ivcore10)")
endif()
