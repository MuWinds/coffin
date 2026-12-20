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
        ├── gemv.cuh / gemv.cu             # int8-nk GEMV + dense GEMV（decode 单行）
        ├── seq_gemm.cuh / seq_gemm.cu     # 整批 GEMM（多 token prefill）
        ├── attn.cuh / attn.cu             # silu_mul, rope/mRoPE, kv_quant
        ├── attn_slice.cuh / attn_slice.cu  # decode paged + 多 token prefill 注意力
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
| `linear` / `linear_seq` (dense F32) | `coffin_gemm_seq_dense` | 整批 GEMM `[M,N]=x[M,K]·Wᵀ`；权重驻留设备缓存 |
| `linear` / `linear_seq` (int8-nk) | `coffin_gemm_seq_i8` | W `[N,K]` int8, per-row fp32 scale；`y = x·Wᵀ·scale` |
| `rms_norm` | `coffin_rms_norm` | one block/row; tree reduction, fp32 |
| `add_rms_norm` | `coffin_add_rms_norm` | residual added in place on device; x downloaded back |
| `rms_norm_gated` | `coffin_rms_norm_gated` | `y = rms(x)·gain·silu(gate)` |
| `silu_mul` | `coffin_silu_mul` | `out = silu(gate)·up`, row pitches passed |
| `rope_apply` | `coffin_rope_apply` | pairs `(i, i+rot/2)`; non-rotated tail copied |
| `mrope_apply` | `coffin_mrope_apply` | 设备三轴 mRoPE 内核；sections 上传复用小缓冲，分段/配对对齐 CPU 参考 |
| `kv_quant` | `coffin_kv_quant` | per-row symmetric int8; amax floor 1e-5, `/127`, round-even, clamp ±127 |
| `attn_paged` | `coffin_attn_slice` | decode single token, GQA, int8 K/V pool, sigmoid gate |
| `attn_prefill` | `coffin_attn_prefill` | 多 token 因果 prefill；每 (query 行, 头) 一 block，前缀 0..t |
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
- Per-op device transfer: 权重按 host 标识（数据指针 + 形状 + 量化标记）驻留设备
  缓存，同一投影只上传一次；激活输入/输出缓冲按需扩容复用，避免每算子重复
  malloc/free。kernel 启动在后端独占的非默认 stream，返回前同步。有状态的就地
  张量（`conv_state`、`state`、`record`、残差 `x`）仍按调用上传/拷回。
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
  3. Compare decode attention / prefill attention / delta step outputs head-by-head
     against the CPU backend before enabling in a real model run.
- **Simplified attention ABI.** The Python split-K paged attention ABI
  (`part_acc`/`part_ml` workspaces, draft/paged layouts) is not carried over;
  当前实现 decode 单 token 路径 + 多 token 因果 prefill。split-K 分块、masked
  变体、投机 multi-q 仍属缺口。
- **权重驻留与缓冲复用（已落地）。** 权重按 host 标识缓存设备缓冲，激活 x/y 与
  mRoPE sections 小缓冲复用；K/V 池与状态张量仍按算子上传（池常驻为后续优化）。
- **mRoPE 设备内核（已落地）。** 不再走 host 标量回退；分段/配对口径对齐 CPU
  参考，设备数值待真机对拍。
- **bf16 activation path** from the Python backend is not carried over; the
  C++ backend keeps fp32 end to end.
- `delta_step_record` 接口仍不带总槽位数：后端只传输当前 slot 这一行（单行
  scratch，内核按 row=0/slot=0 写），不再按 `slot+1` 整段上传下载；若后续接口
  补上总槽位数，可把 record 整体常驻设备缓冲。

## 性能设计

- **权重一次上传**：缓存键 = host 数据指针 + `(n, k)` + 量化标记；后端实例存活
  期间权重不释放，析构时缓存一并释放，不复用跨对象的设备指针。
- **整批 GEMM**：`linear`/`linear_seq` 一次启动覆盖 M 行，替代旧的逐行 GEMV；
  int8 权重逐行 fp32 scale 口径不变。
- **批量注意力**：`attn_prefill` 网格覆盖 `(nh, q_rows)`，每个 block 做因果
  前缀 0..t 的在线 softmax；decode 仍走 `attn_paged`。
- **未使用** CUDA graph / cp.async（遵守 `platform/scow/AGENTS.md` 硬件约束）。

## 本机验证范围

- 默认 CPU 构建（无 SDK）通过；`coffin-tests` 全绿（含新增缓存簿记与批量接口
  CPU 回退对照测试）。
- CoreX/HIP 主机后端在无 SDK 环境下用 g++ `-fsyntax-only` 做了主机侧解析检查；
  设备 `.cu`/`.hip` 内核未在本机编译执行，数值正确性待真机对拍（见上）。
- 探针工具 `tools/bench_backend.cpp`：列出编译进的后端，计时 dense/int8 linear
  与 decode/prefill 注意力；在真机上对比“权重随算子上传”基线即可量化传输收益。
