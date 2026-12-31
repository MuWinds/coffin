# Optional CoreX (Iluvatar BI-V100) backend (default OFF).
# Included from the top-level CMakeLists.txt after the `coffin` target is defined.
#
# OFF: default CPU-only build is untouched; no CoreX header, source, or runtime
#      is referenced.
# ON : locate the CoreX SDK, compile all .cu kernels explicitly with CoreX
#      clang++ (works even when the host compiler is g++), define
#      COFFIN_HAVE_COREX=1, and link libcudart + libdl (for dlopen libcublas).

option(COFFIN_ENABLE_COREX "Build the CoreX GPU backend (requires the CoreX SDK)" OFF)

if(COFFIN_ENABLE_COREX)
  if(NOT DEFINED COREX_ROOT)
    if(DEFINED ENV{COREX_ROOT})
      set(COREX_ROOT "$ENV{COREX_ROOT}" CACHE PATH "CoreX SDK install prefix")
    else()
      set(COREX_ROOT "/usr/local/corex" CACHE PATH "CoreX SDK install prefix")
    endif()
  endif()

  if(NOT DEFINED COREX_GPU_ARCH)
    set(COREX_GPU_ARCH "ivcore10" CACHE STRING "CoreX GPU target arch (ivcore10/11/20)")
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
  set(COREX_KERNEL_HEADERS
    "${COREX_KERNEL_DIR}/corex_tensor.h"
    "${COREX_KERNEL_DIR}/corex_scalar.h"
    "${COREX_KERNEL_DIR}/corex_i8.h"
    "${COREX_KERNEL_DIR}/attn_reduce.cuh"
    "${COREX_KERNEL_DIR}/gemv.cuh"
    "${COREX_KERNEL_DIR}/seq_gemm.cuh"
    "${COREX_KERNEL_DIR}/norm.cuh"
    "${COREX_KERNEL_DIR}/attn.cuh"
    "${COREX_KERNEL_DIR}/attn_slice.cuh"
    "${COREX_KERNEL_DIR}/conv.cuh"
    "${COREX_KERNEL_DIR}/delta.cuh"
    "${COREX_KERNEL_DIR}/delta_prologue.cuh")

  set(COREX_KERNEL_SOURCES
    "${COREX_KERNEL_DIR}/gemv.cu"
    "${COREX_KERNEL_DIR}/seq_gemm.cu"
    "${COREX_KERNEL_DIR}/w8a8.cu"
    "${COREX_KERNEL_DIR}/norm.cu"
    "${COREX_KERNEL_DIR}/attn.cu"
    "${COREX_KERNEL_DIR}/attn_slice.cu"
    "${COREX_KERNEL_DIR}/conv.cu"
    "${COREX_KERNEL_DIR}/delta.cu"
    "${COREX_KERNEL_DIR}/delta_prologue.cu"
    "${COREX_KERNEL_DIR}/qwen35_ops.cu"
    "${COREX_KERNEL_DIR}/qwen4_ops.cu"
    "${COREX_KERNEL_DIR}/moss_ops.cu"
    "${COREX_KERNEL_DIR}/fa_bf16.cu"
    "${COREX_KERNEL_DIR}/vision_ops.cu")

  set(COREX_OBJ_DIR "${CMAKE_CURRENT_BINARY_DIR}/corex_kernels")
  file(MAKE_DIRECTORY "${COREX_OBJ_DIR}")

  set(COREX_KERNEL_OBJECTS "")
  foreach(kernel_src ${COREX_KERNEL_SOURCES})
    get_filename_component(kernel_name "${kernel_src}" NAME_WE)
    set(kernel_obj "${COREX_OBJ_DIR}/${kernel_name}.o")
    add_custom_command(
      OUTPUT "${kernel_obj}"
      COMMAND "${COREX_CLANGXX}"
        -x cuda
        "--cuda-path=${COREX_ROOT}"
        "--cuda-gpu-arch=${COREX_GPU_ARCH}"
        -std=c++17
        -O3
        -fPIC
        "-I${COREX_KERNEL_DIR}"
        "-I${COREX_SDK_INCLUDE_DIR}"
        -c "${kernel_src}"
        -o "${kernel_obj}"
      DEPENDS "${kernel_src}" ${COREX_KERNEL_HEADERS}
      COMMENT "Building CoreX kernel ${kernel_name}.cu (${COREX_GPU_ARCH})"
      VERBATIM)
    list(APPEND COREX_KERNEL_OBJECTS "${kernel_obj}")
  endforeach()

  add_custom_target(coffin_corex_kernels DEPENDS ${COREX_KERNEL_OBJECTS})
  add_dependencies(coffin coffin_corex_kernels)

  target_compile_definitions(coffin PRIVATE COFFIN_HAVE_COREX=1)
  target_include_directories(coffin PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/backends/corex/include"
    "${COREX_SDK_INCLUDE_DIR}")
  target_sources(coffin PRIVATE ${COREX_KERNEL_OBJECTS})
  set_source_files_properties(${COREX_KERNEL_OBJECTS} PROPERTIES
    EXTERNAL_OBJECT TRUE
    GENERATED TRUE)
  target_link_libraries(coffin PUBLIC "${COREX_RUNTIME_LIBRARY}" ${CMAKE_DL_LIBS})

  # Ensure runtime library dir is embedded when COREX_ROOT is non-standard.
  get_filename_component(COREX_RUNTIME_DIR "${COREX_RUNTIME_LIBRARY}" DIRECTORY)
  target_link_options(coffin PUBLIC "-Wl,-rpath,${COREX_RUNTIME_DIR}")

  message(STATUS "CoreX backend enabled (SDK: ${COREX_ROOT}, arch: ${COREX_GPU_ARCH}, compiler: ${COREX_CLANGXX})")
endif()
