# Accelerator backends (`coffin.cpp`)

One directory per compute backend. The engine talks to a backend only through
the `Backend` pure-virtual interface (`include/coffin/backend.hpp`) and, for
device-resident model runners, through the `create_<name>_*` factories declared
in `include/coffin/backend_accel.hpp`. Selection happens at runtime in
`src/backend_registry.cpp` (`--backend cpu|hip|corex`, `COFFIN_BACKEND`).

```
backends/
├── cpu/                     # built-in single-threaded fp32 reference backend
│   └── backend_cpu.cpp
├── hip/                     # AMD ROCm/HIP: host layer + .hip kernels
│   ├── backend_hip.cpp
│   ├── hip_ops.h / hip_ops.hip
│   └── README.md
└── corex/                   # CoreX (Iluvatar BI-V100): host layer + .cu kernels
    ├── corex_common.hpp     # shared include prelude
    ├── corex_types.hpp      # CxErrBuf / GrowBuf / CachedWeight / shape heuristics
    ├── corex_cublas.hpp     # libcublas dlopen wrapper
    ├── corex_backend.hpp/.cpp, corex_linear.cpp
    ├── runner_qwen35.hpp/.cpp, runner_qwen35_mtp.cpp
    ├── runner_qwen4.hpp/.cpp, runner_qwen4_vision.hpp
    ├── corex_tp_comm.hpp, runner_qwen4_tp.hpp
    ├── corex_factory.cpp
    ├── include/coffin/corex/  # ABI + host runtime headers
    ├── kernels/              # device code
    └── README.md             # kernel↔op mapping, tuning knobs, measured numbers
```

## Rules

1. **A backend never includes another backend.** Shared code is either in
   `include/coffin/*.hpp` (engine-side contract) or duplicated deliberately so
   each backend's numerics can be read on its own.
2. **The host layer of each backend splits by concern, not by line count.** The
   CoreX host layer is the worked example: kernel ABI → `corex_backend.*`,
   weight residency/GEMM dispatch → `corex_linear.cpp`, one file per model
   runner, transport → `corex_tp_comm.hpp`, entry points → `corex_factory.cpp`.
   `backends/corex/README.md` states the allowed include direction; lower layers
   never include upper ones.
3. **`<backend>_factory` must always compile.** Without the vendor SDK the same
   symbols return a `"<name> backend not compiled in"` diagnostic
   (`COFFIN_HAVE_<NAME>` undefined), so the default build links the whole engine
   with a clear runtime error instead of a missing symbol.
4. **Backend-internal headers stay out of `include/coffin/`.** Anything a model
   or the engine legitimately needs belongs in a public header; everything else
   (e.g. `coffin::corex_detail`) is private to the backend directory and is
   resolved by quote-include from the neighbouring source file.
5. **Device kernels own their own entry-point header** (`corex_abi.h`,
   `hip_ops.h`): plain `extern "C"` declarations with no vendor header, so the
   host translation unit never needs the CUDA/HIP include path.

## Verify

The default build compiles every backend's factory stub with g++ and needs no
vendor SDK:

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Syntax-only checks of a device host layer (CoreX example, needs no GPU) are done
per translation unit:

```sh
g++ -std=c++17 -fsyntax-only -DCOFFIN_HAVE_COREX=1 \
    -Iinclude -Ibackends/corex/include backends/corex/runner_qwen4.cpp
```
