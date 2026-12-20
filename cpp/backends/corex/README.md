# CoreX backend (coffin.cpp)

C++17 CoreX GPU backend for the coffin.cpp engine. Selected through
`backend_registry.cpp` by name `"corex"`. It is the C++ counterpart of the
Python `coffin/backends/corex/` backend, ported kernel-by-kernel.

## Status

- **Default build: OFF and unaffected.** The backend compiles only when
  `-DCOFFIN_ENABLE_COREX=ON` plus a CoreX SDK/toolchain are present. In the
  default g++ build the factory `create_corex_backend()` returns `nullptr` and
  reports a "CoreX backend not compiled in" message; no CoreX header, source or
  runtime is referenced by the default build.
- **Device kernels have not been compiled or run against a real CoreX device.**
  The host wrapper layer (device allocation / copy / sync, RAII, empty-input
  guards, error propagation) is the correctness focus of this port. The `.cu`
  kernels are faithful ports of the Python reference but are syntactically and
  numerically unverified until built on the CoreX cluster. See
  [Gaps and follow-up verification](#gaps-and-follow-up-verification).

## Layout

```
cpp/
├── src/backend_corex.cpp                 # CorexBackend : Backend + factory
├── cmake/corex.cmake                      # option(COFFIN_ENABLE_COREX OFF)
└── backends/corex/
    ├── include/coffin/corex/
    │   ├── corex_abi.h                    # extern "C" kernel entry declarations
    │   └── corex_runtime.h                # host RAII device/stream/buffer runtime
    └── kernels/                           # device code (CoreX clang / CUDA dialect)
        ├── corex_tensor.h                 # dtype codes, Err, Tensor view, finish()
        ├── corex_scalar.h                 # fp32 / bf16 / int8 scalar conversions
        ├── corex_i8.h                     # int8 wide-load primitive
        ├── attn_reduce.cuh                 # block max/sum reduction
        ├── norm.cuh / norm.cu              # RMSNorm / add-rms / gated RMSNorm
        ├── gemv.cuh / gemv.cu             # int8-nk GEMV + dense GEMV
        ├── attn.cuh / attn.cu             # silu_mul, rope_apply, kv_quant
        ├── attn_slice.cuh / attn_slice.cu  # decode paged attention
        ├── conv.cuh / conv.cu              # causal depthwise conv1d + SiLU
        ├── delta.cuh / delta.cu           # gated delta step + replay commit
        └── delta_prologue.cuh / delta_prologue.cu
```

## Build

Default CPU-only build (no CoreX involvement):

```sh
cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build
```

Enable the CoreX backend on the CoreX cluster:

```sh
cmake -S cpp -B cpp/build -G Ninja \
  -DCOFFIN_ENABLE_COREX=ON \
  -DCOREX_ROOT=/path/to/corex-sdk
cmake --build cpp/build
```

- `COFFIN_ENABLE_COREX` (default `OFF`): enables the backend. `OFF` leaves the
  default build untouched.
- `COREX_ROOT`: SDK install prefix; looked up as `-DCOREX_ROOT`, `$COREX_ROOT`,
  then `/usr/local/corex`. The snippet expects `include/cuda_runtime.h`,
  `lib*/libcudart`, and `bin/clang++` under it (mirrors `coffin/cxrt/build.py`).
- Device kernels are compiled with the CoreX clang CUDA dialect:
  `clang++ -x cuda --cuda-path=$COREX_ROOT --cuda-gpu-arch=ivcore10`. The ON
  build expects the toolchain configured as the host compiler on the CoreX
  cluster; if the default host compiler is g++, the per-source CUDA flags in
  `cmake/corex.cmake` must be wired to the CoreX clang explicitly.
- On success the target defines `COFFIN_HAVE_COREX=1` and links the CoreX
  runtime; `backend_corex.cpp` then compiles the real `CorexBackend`.

## Kernel ↔ Backend method mapping

All arithmetic matches `src/backend_cpu.cpp` (guard conditions, gate order,
rounding). The C++ engine holds fp32 activations; device kernels are
instantiated on fp32.

| Backend method (`Backend`) | Kernel entry | Notes |
| --- | --- | --- |
| `linear` (dense F32) | `coffin_gemv_nk_dense` | one block per output row; fp32 W `[N,K]` |
| `linear` (int8-nk) | `coffin_gemv_nk_i8` | W `[N,K]` int8, per-row fp32 scale; `y = x·Wᵀ·scale` |
| `rms_norm` | `coffin_rms_norm` | one block/row; tree reduction, fp32 |
| `add_rms_norm` | `coffin_add_rms_norm` | residual added in place on device; x downloaded back |
| `rms_norm_gated` | `coffin_rms_norm_gated` | `y = rms(x)·gain·silu(gate)` |
| `silu_mul` | `coffin_silu_mul` | `out = silu(gate)·up`, row pitches passed |
| `rope_apply` | `coffin_rope_apply` | pairs `(i, i+rot/2)`; non-rotated tail copied |
| `mrope_apply` | host scalar fallback | no dedicated CoreX kernel in Python; reference math kept |
| `kv_quant` | `coffin_kv_quant` | per-row symmetric int8; amax floor 1e-5, `/127`, round-even, clamp ±127 |
| `attn_paged` | `coffin_attn_slice` | decode single token, GQA, int8 K/V pool, sigmoid gate |
| `conv1d_silu` | `coffin_conv1d_silu` | 4-tap causal depthwise; state ring `[C, 3]` shifted in place |
| `conv1d_silu_seq` | `coffin_conv1d_silu_seq` | chunk sequence; ring kept in registers; state written at chunk end |
| `delta_prologue` | `coffin_delta_prologue` | L2-norm q/k, `q·qscale`, v copied; `beta=σ(b)`, `g=neg_expA·softplus(a+dt_bias)` |
| `delta_step` | `coffin_delta` | recurrent step, state updated in place; `record=nullptr` |
| `delta_step_record` | `coffin_delta` | writes `record[slot,h,0:dk]=k`, `[dk:dk+dv]=d`, `[dk+dv]=exp(g)` |
| `delta_commit` | `coffin_delta_commit` | replay `steps` recorded rank-1 updates onto base state |

## ABI assumptions

- C ABI entries return `0` on success, `1` on bad geometry, `2` on launch
  failure; the last two parameters are always `(char* err, int errlen)`. Pointers
  cross as `void*`; pointee type has no ABI meaning (mirrors
  `coffin/cxrt/abi.py`).
- Dtype codes (`CX_KF32=0`, `CX_KBF16=1`, `CX_KI8=2`, …) match
  `coffin/cxrt/dtypes.py`. The C++ backend always passes `CX_KF32`.
- Runtime follows the cudart-compatible ABI: `cudaMalloc/cudaFree/cudaMemcpy/
  cudaStreamCreate/cudaStreamDestroy/cudaStreamSynchronize/cudaGetDeviceCount/
  cudaGetErrorString`. Host header declares these as plain `extern "C"` so the
  host TU does not depend on `<cuda_runtime.h>`.
- Per-op device transfer: inputs uploaded to temporary RAII buffers, kernel
  launched on the backend's non-default stream, outputs downloaded, stream
  synchronised before returning. Stateful in-place tensors (`conv_state`,
  `state`, `record`, residual `x`) are uploaded before the call and downloaded
  back after it.
- `attn_paged` pool extent is derived from `max(slots)+1` (the interface does
  not carry the pool row count); K/V pool and scales are uploaded over that
  reachable extent.
- Conv kernels assume the 4-tap depthwise window (`CONV_K=4`, ring `K-1=3`),
  matching the Python `conv.cuh` and the reference `conv1d_silu` contract.

## Gaps and follow-up verification

- **No real-device compile run.** The `.cu`/`.cuh` sources have not been built
  with the CoreX clang or executed. Follow-up on the cluster:
  1. Configure with `-DCOFFIN_ENABLE_COREX=ON -DCOREX_ROOT=...` and fix any
     device-dialect syntax reported by the compiler.
  2. Run `coffin-tests`; add CoreX numerical parity tests against the CPU
     reference (tolerance 1e-5…1e-4 per the engine's op-level target).
  3. Compare decode attention / delta step outputs head-by-head against the
     CPU backend before enabling in a real model run.
- **Simplified attention ABI.** The Python split-K paged attention ABI
  (`part_acc`/`part_ml` workspaces, mask variants, draft/paged layouts) is not
  carried over; only the decode single-token paged path is implemented.
  Prefill/paged-attn split-K and masked attention remain gaps.
- **Per-op host transfer weights.** Weights are re-uploaded per op for
  correctness-first simplicity; a production path should keep weights resident
  on device and reuse the pool buffers.
- **mRoPE** runs on the host scalar reference; no device kernel was ported.
- **bf16 activation path** from the Python backend is not carried over; the
  C++ backend keeps fp32 end to end.
- `delta_step_record`'s record width is inferred as `slot+1` (the interface does
  not pass the total slot count); verify this matches the caller's record layout
  once a CoreX integration lands.
