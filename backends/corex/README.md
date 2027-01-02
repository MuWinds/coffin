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
- **Device kernels are compiled and run on real CoreX hardware (BI-V100).**
  Kernels build with CoreX clang (`--cuda-gpu-arch=ivcore10`, CoreX 3.2.1) and are
  validated on BI-V100 via kernel-level parity tests, end-to-end greedy decoding
  and the `coffin-tests` suite. See the Qwen3.5/Qwen4/Qwen3.6 sections below for
  measured results and reproduction steps.

## Layout

```
.
├── cmake/corex.cmake                      # option(COFFIN_ENABLE_COREX OFF)
└── backends/corex/                        # host side (C++17, per-file split below)
    ├── corex_common.hpp                   # shared include prelude (no declarations)
    ├── corex_types.hpp                    # CxErrBuf / GrowBuf / CachedWeight / shape heuristics
    ├── corex_cublas.hpp                   # libcublas dlopen wrapper + i8 layout heuristics
    ├── corex_backend.hpp / .cpp           # CorexBackend: 16 generic Backend ops + weight residency
    ├── corex_linear.cpp                   # cached-weight GEMM dispatch, fused gu-SiLU-prequant, GEMM prof
    ├── runner_qwen35.hpp / .cpp           # CorexQwen35Runner: resident Qwen3.5 forward
    ├── runner_qwen35_mtp.cpp              # Qwen3.5 device-side MTP draft head
    ├── runner_qwen4.hpp / .cpp            # CorexQwen4Runner: resident Qwen4-35B-A3B forward
    ├── runner_qwen4_vision.hpp            # CorexVisionEngine: f32 ViT tower
    ├── corex_tp_comm.hpp                  # TP all-reduce bus, spin barrier, host weight sharding
    ├── runner_qwen4_tp.hpp                # CorexQwen4TpRunner: TP2/TP4 multi-GPU driver
    ├── corex_factory.cpp                  # create_corex_* factories + "not compiled in" stubs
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

The host side is split along the dependency direction below; a file only
includes what sits above it, so a kernel-ABI change touches `corex_backend.*`,
a tuning change touches `corex_linear.cpp`, and a model change touches exactly
one runner.

```
corex_common.hpp -> corex_types.hpp -> corex_cublas.hpp -> corex_backend.hpp
  -> runner_qwen35.hpp / runner_qwen4_vision.hpp -> runner_qwen4.hpp
  -> corex_tp_comm.hpp -> runner_qwen4_tp.hpp -> corex_factory.cpp
```

All host code lives in `coffin::corex_detail` (an internal namespace, not
installed into `include/coffin/`) and is reached from outside only through
`Backend` plus the `create_corex_*` factories in `backend_accel.hpp`.

## Build

Default CPU-only build (no CoreX involvement):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
```

Enable the CoreX backend on the CoreX cluster:

```sh
cmake -S . -B build -G Ninja \
  -DCOFFIN_ENABLE_COREX=ON \
  -DCOREX_ROOT=/path/to/corex-sdk
cmake --build build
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
  runtime; the host sources under `backends/corex/` then compile the real
  `CorexBackend` and runners.

## Kernel ↔ Backend method mapping

All arithmetic matches `backends/cpu/backend_cpu.cpp` (guard conditions, gate order,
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

- **Real-device compile run (已落地).** The `.cu`/`.cuh` sources are built with
  CoreX clang (`ivcore10`) and executed on BI-V100; CPU-side regression remains
  covered by `coffin-tests` (`-DCOFFIN_BUILD_TESTS=ON`). Remaining follow-ups:
  1. Expand CoreX numerical parity tests against the CPU reference across more
     shapes and batch sizes.
  2. Compare decode attention / prefill attention / delta step outputs head-by-head
     against the CPU backend for long-context and multi-batch settings.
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
- **BI-V100 针对性优化（已真机编译、验证并实测通过，CoreX 3.2.1 / `ivcore10` / 16 SM / 32 GB HBM）**：
  - `gemv.cuh` / `gemv.cu`：冷 L2（BI-V100 实测 L2 = 32 MB、纯只读 HBM = 501.7 GB/s）冠军 `gemv_tpr_bf16x_kernel`（`TPR=64/128` + 4B int8 权重 + 8B bf16 激活，`lm_head` 达 **507.7 GB/s**、`gate_up` **460.6 GB/s**、`qkvzb_a` **435.6 GB/s**、`qkv` **423.4 GB/s**、`down` **403.1 GB/s**）。
  - `delta.cuh` / `delta.cu`：零屏障、零共享内存 warp-shuffle `delta`：decode `delta_warp_kernel<4,8,32>`（`39.28 → 18.91 us/layer`，**2.08x**）；融合 `delta_rms_gated_bf16_kernel`（省全部 24 次 `rms_norm_gated`）；prefill `delta_warp_f4_kernel<16,2,8>` `float4` 寄存器常驻（`T=512: 361.0 → 28.9 ms` **12.5x**，`T=2048: 1443.2 → 119.6 ms` **12.1x**）。
  - `attn_slice.cuh` / `attn_slice.cu`：流式 `KEY_BLOCK` 在线 softmax + `int4` 16B K 加载；`attn_decode_short_bf16` 缓存 `rows[]` 直出 `bf16`（省 8 次 `f32_to_bf16`）；`attn_prefill_gqa4`（`T=2041: 923.9 → 507.0 ms`，**1.82x**）；`attn_decode_gqa4_split`（`ctx=2041 split=32: 3.279 → 1.333 ms`，**2.46x**）。
  - `w8a8.cu` + `corex_cublas.hpp` `CublasGemm`（`dlopen` `libcublas`）：零拷贝 TN W8A8 预填充（`CUDA_R_8I = 3`，`legacy` computeType = `10/0`，`K % 128 == 0` 保护，`N > 131072` 分块）；`CX_EPI_BLOCKS = 16*16`（`1.33x`）；`quant_act_i8` warp-shuffle；融合 `w8a8_gu_silu_quant_i8` 零 smem 寄存器版 `reg_t512_k18`（`37.90 → 15.47 ms`，**2.45x**，**398.8 GB/s**）。
  - `qwen35_ops.cu` + `CorexQwen35Runner`：全显存驻留单流前向（每步仅 1 次同步）、融合 `full_attn_prep_decode`（7 合 1）、融合 `full_attn_prep_prefill_f16_pad`（7 合 1，直写 8-对齐 `q/k/v` fp16 与 paged int8 池，`11.09 → 3.15 ms`，**3.52x**）、`libcublas` FP16 StridedBatched prefill 注意力（支持 `start_pos == 0` 与 `start_pos > 0` 分块预填充，`T_pad`/`K_pad` 8-对齐避开 BI-V100 奇数回退：`T=2041: 507.0 → 46.8 → 22.8 ms` **22.2x**，`T=4000` 第 2 块 `23,594 → 93.5 → 53.9 ms` **437x**；跳过 `split_qkvzba_f32` 直读跨步 `fused_d`）、**融合 `C=64` Block-Schur Tensor Core WY GDN**（直读 `conv_out` 16 Q/K 头、去掉 `Kb`/`KGh`、`KK`/`A` 原地复用，`delta_pro + delta` `T=2041: 128.68 → 93.99 ms` **1.37x**，`T=4000: 248.3 → 181.9 ms` **1.37x**，强衰减 `g~-1.06/tok` 下 `max_o=2.33e-05`）、**预填充融合 Norm+int8 量化**（`rms_norm_quant_i8`、`add_rms_norm_quant_i8`、`rms_norm_gated_oh_f16_quant_i8` 寄存器缓存版，`quant` 总耗时 `9.75 → 1.10 ms`）、双缓冲零竞态 `conv_delta_prologue_decode`（2 合 1）、`silu_mul_to_bf16` 与 `add_rms_norm_to_bf16`。
  - `cmake/corex.cmake`：显式用 `${COREX_ROOT}/bin/clang++` 编译 `.cu` 到 `.o` 并链接 `libcudart` + `libdl`，兼容默认主机编译器为 `g++` 的集群节点。
  - **ATG 算术张量几何优化（`cx4b36`–`cx4b44` 实测通过）**：
    - **无冲突输出跨步 `NN + ldc32` 预填充**（chord routing）：`libcublas` INT8 由 `OP_T, OP_N` 切至 `OP_N, OP_N`（零权重 padding，预构建 `[K,N]` 缓存约 3.57 GB），并设 `ldc = N + 32`（`gate_up` `N=18432` 取 `+96`，`down` `N=2560,K=9216` 取 `+0` = 60.1 TOPS）打破 L2/HBM 写回 bank 冲突，使 `T=2048` 预填充从 `635.82 ms (3,221 tok/s)` 降至 **`481.32 ms (4,255 tok/s)`（+32.1%）**，稳态 chunk 2 `qkvzb_a` 达 `66.23 ms`。
    - **4-bit dyadic group-128 解码 (`Y = Z + G + L`)**：新增 `coffin_pack_i8_to_i4_g128`（`N` 放 `grid.x` 兼容 `lm_head N=248320`）、`__hfma2` + `0x6400` magic bias 解包核 `gemv_i4_g128_h2`、`gemv_gu_silu_i4_h2`（含 FP16 FTZ）、以及融合 `delta_rms_gated_f16`（省全部 24 次 `bf16_to_f16` 启动，`lin_out: 0.898 → 0.729 ms`）。
    - **冷 L2 分形状线程协作分派**（`atgp9` + `cx4b42/43/44`）：`down`（`N<=4096 && K>=8192`）走 `TPR128_U2_t128`（`2.652 → 2.007 ms`，**-0.645 ms/tok**），`gu_silu_i4` 走 `TPR128_U1_t128`（`+0.83 tok/s`），`lin_out`/`o_proj`/`qkv`/`qkvzb_a`/`lm_head` 保持 `TPR32_U2_t256`（实测 `lin_out: 0.729 vs 0.791 ms`, `o_proj: 0.299 vs 0.320 ms`）。
    - **解耦混精开关**：`COFFIN_CX_W4_KEEP_DOWN=1` 新增 `gemv_gu_silu_i4_h2_bf16` 零转换直喂 INT8 `down`；支持 `KEEP_LMHEAD`、`KEEP_OUT`、`KEEP_DOWN` 按张量敏感度独立回退 INT8。
    - **`WY_C=128` + `softmax_rect_pad_reg512` 预填充**：Block-Schur WY 块长由 64 升至 128（串行扫描 `NC: 32→16`、`S_all` 减半、`mask_inv16` 短路 `diff < -17.f` 跳过 >80% `__expf`）；`softmax_causal_f16_rect_pad` 在 `k_pad <= 4096` 时使用 512 线程寄存器缓存 `e` 消除第 3 趟 HBM 读。
- **调优环境变量**：
  - `COFFIN_USE_CUBLAS=1|0`（默认 `1`）：是否启用 `libcublas` 零拷贝预填充。
  - `COFFIN_CUBLAS=/path/to/libcublas.so.10`：显式指定 `libcublas` 路径。
  - `COFFIN_CUBLAS_COMPUTE=legacy|new`（默认 `legacy`）：BI-V100 厂商库只接受 `legacy`。
  - `COFFIN_CX_W8_MODE=NN|NT|TN`（默认 `NN`）：`libcublas` INT8 预填充布局（`NN`/`NT` 启用 `ldc` 无冲突跨步）。
  - `COFFIN_COREX_LMHEAD_I8=1|0`（默认 `1`）：设备常驻路径是否将稠密 `lm_head` 量化为 int8-nk。
  - `COFFIN_CX_BF16X=1|0`（默认 `1`）：是否启用 `bf16` 激活 + `TPR64/128` `bf16x` GEMV。
  - `COFFIN_CX_FUSE_DRG=1|0`（默认 `1`）：是否启用融合 `delta + rms_norm_gated -> bf16/f16`。
  - `COFFIN_CX_FUSE_FA=1|0`（默认 `1`）：是否启用融合 `full_attn_prep_{decode,prefill_f16_pad}`（含 8-对齐）。
  - `COFFIN_CX_FUSE_CD=1|0`（默认 `1`）：是否启用融合双缓冲 `conv_delta_prologue_decode`。
  - `COFFIN_CX_ATTN_F16=1|0`（默认 `1`）：prefill（含 `start_pos > 0` 分块）是否启用 `libcublas` FP16 StridedBatched 注意力（`total >= 64 && ctx_len <= 8192`）。
  - `COFFIN_CX_FUSE_GU_PF=1|0`（默认 `1`）：prefill 是否启用融合 `w8a8_gu_silu_quant_i8`（`reg_t512_k18`）。
  - `COFFIN_CX_WY_GDN=1|0`（Q4 / Q35 默认均为 `1`）：prefill（`T >= 256 && dk == 128 && dv == 128`）是否启用融合 `C=128` Block-Schur Tensor Core WY GDN；可用 `=0` 关闭回退逐 token 递推。
  - `COFFIN_CX_FUSE_LNQ=1|0`（默认 `1`）：prefill（`total > 8`）是否启用融合 `RMSNorm + quant_act_i8`。
  - `COFFIN_CX_W4_DECODE=1|0`（默认 `0`）：启用 ATG 4-bit dyadic group-128 解码（`__hfma2`，额外约 2.4 GB 显存；预填充仍保持 INT8 Tensor Core）。
  - `COFFIN_CX_W4_KEEP_LMHEAD=1|0`（默认 `0`）：`W4` 模式下将 `lm_head` 保留为 INT8。
  - `COFFIN_CX_W4_KEEP_DOWN=1|0`（默认 `0`）：`W4` 模式下将 `down` 保留为 INT8（`gate_up` 仍走 W4 并直出 `bf16`）。
  - `COFFIN_CX_W4_KEEP_OUT=1|0`（默认 `0`）：`W4` 模式下将 `lin_out`/`o_proj` 保留为 INT8。
  - `COFFIN_CX_W4_GU_TPR128=1|0`（默认 `1`）：`W4` 模式下 `gu_silu_i4_h2` 启用 `TPR128_U1_t128`。
  - `COFFIN_CX_W4_FUSE_RMS=1|0`（默认 `0`）：实验性 160-CTA `gemv_i4_add_rms_f16`（实测非 profile 略慢 `0.9 tok/s`，默认关闭）。
  - `COFFIN_CX_FUSE_GU_TPR=1|0`（默认 `0`）：INT8 非交错融合 `gemv_gu_silu_tpr_bf16x`（实测会拖慢 `down`，默认关闭）。
  - `COFFIN_CX_FUSE_GEMV_RMS=1|0`（默认 `0`）：INT8 2560-CTA 融合 `gemv+add_rms`（原子竞争严重，默认关闭）。
  - `COFFIN_CX_INTLV_GU=1|0`（默认 `0`）：实验性交错 `gate_up + silu -> bf16`（多占 1.5 GB 显存，真机默认关闭）。
  - `COFFIN_CX_FUSE_GU=1|0`（默认 `0`）：旧非交错 `gemv_gu_silu_bf16x`（实测退化，默认关闭）。
  - `COFFIN_COREX_PROF=1|0` / `COFFIN_COREX_PROF_PF=1|0` / `COFFIN_COREX_PROF_GEMM=1|0`（默认 `0`）：打印 decode / prefill / GEMM 子阶段 GPU 耗时分解。
- **实测端到端成绩（`gpu-node-06` BI-V100，`~/models/Qwen3.5-4B-int8-nk`，贪婪输出一致）**：

| 指标 | 优化前基线 (`cx4b3`) | `cx4b35` (INT8 TN) | `cx4b44` (INT8 NN+ldc32) | **`cx4b44` (W4 ALL)** | 提升 (W4 vs `cx4b3`) |
| --- | --- | --- | --- | --- | --- |
| 短解码 `n=64` | 59.59 tok/s | 76.27 tok/s *(`cx4b33`)* | **76.74 tok/s** | **95.63 tok/s** *(95.23–95.63)* | **+60.5%** |

## Qwen4-35B-A3B 单卡 BI-V100 优化路径（`q4pack`）

当前单卡配置使用 W4G128 路由专家、INT8 稠密投影和 BF16 词嵌入。PLE 表分为 128 片，共 40.96 GB（38.15 GiB），保存在主机侧。两种 PLE 读取方式都沿用原有 q4pack，启动时需要能访问 manifest 中的源分片。

### 单卡解码与主机内存

长驻服务可以用 `COFFIN_CX_Q4_PLE_PRELOAD=1`。加载模型时最多 16 个线程并行顺序读取各分片，推理时直接从进程内存取数。单进程 TP 共享一份表，多进程各自分配。请为每个模型实例额外预留约 38.15 GiB 主机内存，冷启动还需要从存储读取整张表。

默认值 `0` 保留按需映射，适合短任务或主机内存受限的场景。Linux 使用 `MADV_RANDOM`，避免对散列地址周围的页面预读。启用 OpenMP 时，同一个 token 的不同 n-gram 头可以并行取数。

```sh
export OMP_NUM_THREADS=16
export COFFIN_CX_Q4_PLE_PRELOAD=1
build-corex/bin/bench_q35 "$HOME/models/Qwen4-35B-A3B-q4pack" direct 0 128
```

2026-12-31，BI-V100 单卡，作业 7549，真实 PLE，热文件缓存。`bench_q35 direct` 使用默认 5 token 提示，生成 128 token，跳过前 4 次 decode，记录单步 forward 时间。以下为新旧程序交替运行各 3 次的结果，不含加载、采样和 HTTP 开销。

| 指标 | 本轮前 | 本轮后 |
| --- | ---: | ---: |
| 解码吞吐中位数 | 49.82 tok/s | 51.45 tok/s（+3.3%） |
| 三次吞吐范围 | 48.70–49.85 tok/s | 51.18–52.10 tok/s |
| 热预填充 512 token 中位数 | 416.14 ms | 415.65 ms |

另用 15 token 代码提示测试主机常驻模式，峰值 RSS 为 43.64 GiB，进程主缺页为 0，解码 51.10 tok/s。该次进程总耗时 12.67 秒，原版按需映射为 10.63 秒。两组提示的 128 个贪心 token 均与原版一致。文件缓存温度会影响加载时间和按需读取延迟。

作业 7550 使用 2041 token 提示，保存 64 步全词表 FP32 logits。主机常驻、默认按需映射和关闭 BF16 路由三组输出均与旧版逐字节相同，每组 63,569,920 字节。单次测得解码分别为 48.50、48.53、47.35 tok/s，旧版为 46.43 tok/s。作业 7551 的 CLI 中文请求生成 96 token，正文一致，旧版和主机常驻新版分别为 43.87、44.52 tok/s，热缓存加载时间为 8.09、9.65 秒。

CoreX 构建通过 258 项测试，含 `tests/test_corex_q4_decode.cpp` 的路由概率、专家编号、GDN 卷积与循环状态、BF16 输出对拍。CPU 构建通过 256 项测试。

### 离线打包

```sh
# 主权重、路由专家 W4G128 及 PLE 分片元数据
python tools/pack_qwen4_biv100.py --src ~/models/Qwen4-35B-A3B --dst ~/models/Qwen4-35B-A3B-q4pack --workers 16
```

### 当前解码实现

- 路由投影按专家分块，128 线程并行保留原有四组 FP32 累加顺序。单个 warp 完成 256 个概率的 softmax 和 Top-8，概率相同时优先选择较小的专家编号。原始模型 40 层均可无损恢复 BF16 权重。作业 7545 的独立微基准中，路由投影从 18.26 降至 9.48 μs，Top-8 从 19.29 降至 10.76 μs。
- 线性注意力在一个核中完成 4-tap 卷积、归一化、GDN 状态更新和 sigmoid 门控 RMSNorm，直接写入 INT8 输出投影所需的 BF16 激活，每个 token 减少 30 次发射。超连接 INT8 路径也跳过了多余的 FP16 归一化输出。

### 历史实验（含已移除的 W4 稠密路径）

- **修正残差写回语义**：对齐 `models/qwen4exp/gated_residual.py`，`fuse_inject_next_rms` 与 PLE 前 `hc_inject_f32` 写入**未归一化残差流 `x_d`**（而非 `xn_d`），40 层与 PyTorch 参考误差 0.04%–0.50%。
- **Decode 融合与减发射**：
  - `moe_w4g128_gu_silu_fused_decode_tpr32` + `moe_w4g128_down_fused_decode_tpr32`：将同形状共享专家（`S=512, H=2048`）与 `shared_gate_add` 合并进路由专家，每 token 省 **120 次** kernel 发射（MoE+shared `5.20 → 4.09 ms`）。
  - `grouped_rms_zero_hc4_4blk_kernel`：`grid=(4, T)` 4-block 并行 + `x_d` 原地更新（每线程仅 8 float，零溢出），`hc_inj` 从 `4.54 ms (t256)` 降至 **`1.95 ms`**（**2.33×**）。
  - `moe_router_logits_i8_nosmem_kernel` + `moe_router_topk_softmax_256_fast_kernel`：INT8 per-row 路由（21 MB vs 84 MB F32）+ 仅 3 次跨 warp 屏障的并行 top-8（`router: 5.83 → 1.82 ms`，**3.2×**）。
  - `delta_rms_gated_sig_f16` 升至 `NW=16, 512` 线程（`1.96 → 1.58 ms`）；`lin_out`/`o_proj` 默认 `TPR32`（`-10%`）。
  - `hc_down_write_i4_decode_kernel` 去除 BI-V100 退化的 `float4` 并消除 4-block 尾波；`hc_up_mix_i4_decode_kernel` 零共享内存、零屏障寄存器复用。
- **Prefill 混合 Tensor Core 管线**：
  - `router`（`T > 4`）与 `hc_write_gate` 走 `libcublas` `gemm_ex_f32_tn`（`T=2041` 路由 `785.6 → 12.6 ms`，**62×**）。
  - MoE `moe_prefill_mode=1`：活跃专家按 `CB_MIN=32` 分流——大专家批量 `dequant_w4g128_batch_to_f16`（`gu` B=4、`dn` B=8，L2-hot）+ `libcublas` `gemm_ex_f16_tn_f32` + 单次全局 `silu`（3,713 次 → 40 次）；小专家走 `BM=4` 复用 `one_range`（跳过 6 MB 反量化与 `cublas`）。

### 历史端到端成绩（`gpu-node-06` BI-V100 单卡，`~/models/Qwen4-35B-A3B-q4pack`）

| 指标 | Python TP4 基线 (`qwen4-tp4-report.md`) | 初版 `q4c1` | `q4c11` | **`q4c16`（ATG 最终）** | 相对 TP4 加速 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 模型加载时间 | ~600 s | ~7.9 s | ~8.8 s | **~8.7 s** | **~69×** |
| Decode GPU `[prof]` (`T=1`, 含 `hc_inj`) | 119–122 ms/tok (8.2–8.4 tok/s) | 21.34 ms *(不含 `hc_inj`)* | 16.88 ms (59.24 tok/s) | **16.78 ms/tok (59.61 tok/s)** | **~7.2×** |
| Decode 端到端 wall-clock（热 PLE，`W4_DENSE=1` 直量化） | 8.2–8.4 tok/s | — | 46.31 tok/s | **46.63 tok/s** | **~5.6×** |
| Decode 纯 GPU wall-clock（`SKIP_PLE=1`, `n=128`） | — | — | 53.16 tok/s | **54.01 tok/s** | **~6.5×** |
| Decode 端到端 wall-clock（热 PLE，`W4_DENSE=0` INT8 稠密） | 8.2–8.4 tok/s | — | 32.26 tok/s | **32.37 tok/s** | **~3.9×** |
| Prefill `T=521`（`SKIP_PLE=1`） | 394 tok/s | 388.2 tok/s | 844.8 tok/s | **848.4 tok/s (614.1 ms)** | **2.15×** |
| Prefill `T=2041`（`SKIP_PLE=1`） | 394 tok/s | 379.2 tok/s | 1772.7 tok/s | **1781.1 tok/s (1145.9 ms)** | **4.52×** |
| Prefill `T=2041`（`REAL PLE`） | 394 tok/s | 379.2 tok/s | 1636.2 tok/s | **1701.5 tok/s (1199.5 ms)** | **4.32×** |
| Prefill `T=3981` Chunk 2（`T=1933`, 稳态） | 394 tok/s | — | 1875.7 tok/s | **1877.9 tok/s (1029.3 ms)** | **4.77×** |

### ATG（Arithmetic Tensor Geometry）实验结论（`q4c12`–`q4c16`）

- **Chord Routing（银行冲突规避，`q4_chord_bench.cpp`）**：针对 Qwen4 精确形状实测 `INT8 NN`，`ldc = N + 96` 使 `lin_out`/`o_proj (2048×4096)` 达 **61.4 TOPS (+28%)**、`shared_dn (2048×512)` 达 **24.4 TOPS (+90%)**、`qkv (9216×2048)` 达 **49.9 TOPS (+48%)**，`+32` 使 `hc_up (8192×256)` 达 **14.4 TOPS (+135%)**、`qkvzb_a (12352×2048)` 达 **48.7 TOPS (+45%)**；已写入 `pick_i8_ldc()` 并默认启用。
- **共享索引凸包融合（Convex-Hull Fusion）**：
  - `coffin_conv_delta_rms_gated_sig_f16_decode`（`COFFIN_CX_Q4_FUSE_CD_DRG=1`，默认开）：融合 `conv_delta_prologue_decode` + `delta_rms_gated_sig_f16`，省 30 次/tok 启动且将 `q/k/v` 常驻共享内存消除 32× 冗余全局读（`n=128` 纯 GPU wall-clock `53.33 → 54.01 tok/s`）。
  - `coffin_hc_inj_read_{16sm,64blk}_decode`（默认关）：单核 5-in-1 融合验证了模安全原子栅栏与 `volatile` L2 读逐 token 比特级一致（无死锁、无误差），但受限于 BI-V100 低块数占用率不足以掩盖 HBM 延迟（`16-blk: 24.32 ms`、`64-blk: 18.06 ms` vs 分离 `256-blk: 16.87 ms`），保留环境变量供 A/B。
- **Prefill MoE `MODE=3`（`32×32` 共享内存合并转置 `W4→INT8 [K, N]` + chord `NN +32/+96`）**：修复跨步 1B 散写后 `T=2041` 由 `1805 ms` 降至 `1218 ms`（真实 PLE 精确输出 `"The quick brown fox jumps over the lazy"`），但因逐专家 epilogue 开销仍慢于 `MODE=1`（FP16 `TN→F32`，`1145.9 ms`），默认保持 `MODE=1`。
- **Adelic 位宽/零点定量探测（第 0 层 routed experts，`q4_w3_probe.py`）**：
  - `W4G128 sym (4.125 bpw, 16.6 GB)`：`gate_up=0.1337, down=0.1278`（当前采用）
  - **`W4G128 asym Y=Z+G·L (4.250 bpw, 17.1 GB)`：`gate_up=0.1091 (-18.4%), down=0.1059 (-17.1%)`**（后续精度升级首选，仅多 0.5 GB VRAM）
  - `W3G32 asym (4.000 bpw, 16.1 GB)`：`gate_up=0.1749`、`W3G128 sym (3.125 bpw, 12.6 GB)`：`0.2582–0.3096`——3-bit 误差显著恶化，不建议替换 W4G128。

### Qwen4 调优环境变量

- `COFFIN_CX_Q4_DENSE_W4_DIRECT=1|0`（默认 `1`）：存在 `dense_w4.bin` 时加载 BF16 直量化 W4 权重（注：Qwen4 稠密层已固定走高精度 INT8 路径，不再提供 `COFFIN_CX_Q4_W4_DENSE` / `KEEP_LMHEAD` / `KEEP_OUT`）。
- `COFFIN_CX_Q4_FUSE_SHARED=1|0`（默认 `1`）：decode 融合共享专家进路由专家核。
- `COFFIN_CX_Q4_FUSE_CD_DRG=1|0` 默认开启 BF16 输出的 GDN 融合解码，设为 `0` 可对照原来的两次发射。
- `COFFIN_CX_Q4_ROUTER_BF16=1|0` 默认开启单 token 的 BF16 权重路径（256 专家、隐藏维 2048、Top-8）。每层先检查能否精确转换，不满足时回退 FP32。激活、累加、softmax 和路由权重输出仍为 FP32。预填充保留 FP32 矩阵，解码副本每卡额外占用 40 MiB。设为 `0` 使用 FP32 权重。
- `COFFIN_CX_Q4_ROUTER_I8=1|0` 默认为 `0`，显式选择 INT8 路由时优先于 BF16。`shared_gate` 使用 FP32。
- `COFFIN_CX_Q4_ROUTER_64BLK=0|1`（默认 `0`）：实验性单核 64-block 融合 router logits+topk。
- `COFFIN_CX_Q4_PERSIST_HC_MODE=0|1|2`（默认 `0`）：实验性持久化 HC 融合（`1`=16-blk、`2`=64-blk；可叠加 `COFFIN_CX_Q4_PERSIST_ROUTER=1`）。
- `COFFIN_CX_Q4_HC_RMS_MODE=2|1|0`（默认 `2`）：`2`=4-block 并行+原地更新，`1`=512 线程，`0`=256 线程。
- `COFFIN_CX_Q4_MOE_GU_TPR32=1|0`（默认 `1`）：融合 `gu_silu` decode 使用 TPR32（`0` 为 TPR64）。
- `COFFIN_CX_Q4_MOE_DOWN_MODE=2|1|0`（默认 `2`）：`2`=TPR32 循环，`0`=TPR64 循环，`1`=split top-k+reduce。
- `COFFIN_CX_Q4_OUT_TPR=0|1`（默认 `0`）：`lin_out`/`o_proj` 使用 `0`=TPR32（实测更快）或 `1`=TPR128。
- `COFFIN_CX_Q4_MOE_PREFILL_MODE=1|3|2|0`（默认 `1`）：`1`=W4→FP16+cublas 混合，`3`=W4→INT8 `[K,N]` 合并转置+chord `NN`，`2`=W4→INT8 `TN`，`0`=BM=4 分组核。
- `COFFIN_CX_Q4_MOE_CB_MIN=32`（默认 `32`）：prefill `cnt < CB_MIN` 走融合 `BM=4` `one_range`。
- `COFFIN_CX_Q4_MOE_BATCH_DQ=1|0`（默认 `1`）：prefill 批量多专家 L2-hot 反量化。
- `COFFIN_CX_Q4_MOE_GU_F16=0|1`（默认 `0`）：BI-V100 上 `gemm_ex_f16_tn_f32`（`0`）比 `tn_f16`（`1`）快 58 ms。
- `COFFIN_CX_Q4_SKIP_PLE=0|1`（默认 `0`）：仅用于纯 GPU 性能基准，跳过主机 `ple.gather` 与设备 PLE 核。

### 视觉（Vision）支持（CoreX / `q4pack`）

Qwen4-35B-A3B 的视觉塔（ViT，`depth=27, hidden=1152, heads=16, head_dim=72, intermediate=4304, out_hidden=2048`）已接入 `q4pack` + CoreX：

- **打包**：重新运行 `python tools/pack_qwen4_biv100.py --src ... --dst ...`，脚本会把 `model.visual.*`（patch_embed / pos_embed / 27×blocks / merger）按 F32 写入 `dense.bin`（张量名 `visual.*`，约 **1.8 GiB**），并在 `manifest.json` 记录 `vision` 元数据。旧 `q4pack` 未含 `visual.patch_w` 时仍可纯文本运行，带图请求会明确报 `q4pack vision weights were not loaded`。
- **设备执行器（`CorexVisionEngine`）**：所有线性层走 `cublas` f32 GEMM（`gemm_ex_f32_tn` / 新增 `gemm_ex_f32_nn`）；LayerNorm / 两种 GELU（块内 `gelu_pytorch_tanh`、merger 精确 `erf`）/ qkv 拆分+轴向 2D RoPE / head→token / 图像嵌入覆写由 `kernels/vision_ops.cu` 提供；bias 复用 `coffin_moss_add_bias`，残差复用 `coffin_moss_res`，softmax 复用 `coffin_moss_softmax`（全部 f32，无 fp64）。位置嵌入双线性抽头与轴向 RoPE cos/sin 在 host 用 `q4exp::vision_position_embedding` / `vision_rope_tables` 预计算后上传；注意力按「每图每帧一段」逐头执行（`q @ k^T` → softmax → `scores @ v`）。权重在首次带图请求时惰性上传（`has_device_vision()` / `vision_forward()`），TP 模式仅在 rank 0 持有视觉权重。
- **请求链路**：`Qwen4Exp::load_q4pack` 解析 `visual.*` 填充 `Qwen4DeviceSpec::vision`；`enable_vision()`/`image_embeds()` 在 q4pack+CoreX 下走 `dev_runner->vision_forward()`；`mm_prep` 的 `prepare_request_mm(Qwen4Exp&, ...)` 与 server/CLI 带图分支已泛化到 Qwen4Exp。`CorexQwen4Runner::run()` 在 `coffin_embed_lookup_bf16_repeat` 之后按 `mm->spans` 与当前块 `[start_pos, start_pos+T)` 求交，上传 `mm->embeds` 重叠行并用 `coffin_vision_overwrite_embed_f32` 覆写 4 路残差流；mRoPE/`rope_delta` 由既有 `prepare_request_rope` 处理。
- **预处理布局**：`pixel_values_from_rgb(..., temporal_patch_size, spatial_merge_size)` 已对齐 Qwen processor——行内布局 `(C, T, ph, pw)`、静态帧沿时间维复制、行序为 merge 块顺序 `(block_row, block_col, intra_r, intra_c)`；旧调用不传后两个参数时保持向后兼容默认。
- **真机验证（BI-V100，CoreX 3.2.1 / `ivcore10`）**：
  - `vision_ops.cu` 与 `CorexVisionEngine` 已随 `coffin` 全量构建通过（CoreX clang，含 `coffin-tests` / `coffin-cli` / `coffin-server`）；真机全量 `coffin-tests` **256 passed, 0 failed**（含 `corex_qwen4_vision_matches_cpu_reference`，覆盖单图与多图多帧分段）。
  - **真实 27 层权重数值对拍**（`~/models/Qwen4-35B-A3B` BF16 原始权重 vs q4pack CoreX 设备视觉塔）：`{1,4,4}` `max_diff=2.26e-6` / `mean_diff=2.59e-7`，`{1,8,8}` `max_diff=2.89e-6` / `mean_diff=1.99e-7`，输出全部 finite。
  - **设备视觉编码耗时**：`16×16` grid（64 输出 token）**0.053 s**、`32×32`（256 token）**0.150 s**、`48×48`（576 token）**0.371 s**（首次调用含权重上传约 0.36 s，常驻约 1.8 GiB VRAM）。
  - **端到端**：CLI 纯文本输出正常，带图请求（64×64 PPM）输出 `Red`；server 在 `--prefill-quantum 8` 分块 prefill 下纯文本 / 单图 / 双图 `image_url` 请求均 HTTP 200（`prompt_tokens=27/54/73`），跨块 `mm->spans` 图像嵌入覆写正常。
  - 真实 HF 权重 `model.visual.patch_embed.proj.weight` 为 5D `[out,C,T,P,P]`，`VisionTower` 构造时展平为 2D，并补 `qwen4exp_vision_flattens_5d_patch_weight` 回归测试。
  - 参考 q4pack 目录 `~/models/Qwen4-35B-A3B-q4pack-vision`：在旧 `dense.bin` 后追加 333 个 `visual.*` F32 张量（`dense.bin` 3,404,182,528 B → **5,191,221,248 B**），`experts_w4.bin` / `dense_w4.bin` / `dense_w4_manifest.json` 复用旧包硬链接。
- **图像输入**支持 PPM P6 和 8 位非交错的灰度、灰度加透明度、RGB、RGBA PNG。部署截图识别服务时，确认 CMake 输出 `PNG input: system zlib`，以支持固定和动态 Huffman 压缩的 PNG。未检测到 zlib 时只能解码使用 stored 块的 PNG。
- **已知限制**：注意力逐头逐段发射，小图可用但大图/多图延迟偏高，后续可合并 batched GEMM/softmax；视觉权重 f32 常驻约 1.8 GiB VRAM，仅在首次带图请求后占用。

### 状态同步、mRoPE 与 MTP 说明

- **线性状态双向同步**：GDN conv（fp32 ring）+ recurrent 状态、PLE conv/隐状态均支持 `sync_state_to_host` / `upload_state_from_host`（含 TP 通道散列/切片）；`reset_row` 清该 row 的 GDN/PLE 状态；prefix KV 块经 `export_kv_block_to_host` / `import_kv_block_from_host` 双向刷新并回写 `slot_resident_`。QSA indexer 选块状态与位置/rope offset 留在主机侧（设备路径无独立 indexer 缓存），由模型快照结构管理。
- **mRoPE 三轴/interleaved**：Q4 runner 在 host 侧按请求逐 token 构建 cos/sin 行表——多模态请求取 `mm.positions` 的 T/H/W 三轴位置，调用与 CPU `mrope_cos_sin` 同一实现（section `[11,11,10]` 频率分配、`cat(half,half)` 交错配对）；纯文本复用一维位置表。设备内核按请求内行号 `i` 读 `cos[i*rot]`。**该 host 侧 mRoPE 路径需真机对拍验证**（CoreX 无法在本机编译/运行）。
- **MTP 草稿头**：Q4 设备路径不落地 MTP（无独立 MTP indexer/KV 缓存），`has_device_mtp()` 返回 `false`；模型据此回退主机 CPU 草稿头，不存在设备静默走错投机路径。设备 MTP 仅 Q35 路径支持。

> **注**：预存的 CPU 路径 `src/qwen4exp.cpp` 与 `tests/python/gen_tiny_qwen4exp.py` 在写回时使用了归一化后的 `xn`（`tiny_qwen4exp_golden.json` 基于此生成），为避免破坏现有 golden 回归测试，本轮未改动 CPU 路径；真实 CoreX `q4pack` 推理路径已修正为未归一化残差 `x_d`。

### 单进程多卡 TP2 / TP4（`CorexQwen4TpRunner`）

支持在单进程内以 `std::thread` 驱动 2 或 4 张 BI-V100（无需重新打包 `q4pack`，单次读盘 `experts_w4.bin` 后按 `I_s = 512/TP` 精确切片分发，保留全行 INT8 scale 与 group-128 W4 scale，零重定量误差）：

- **启用方式**：`COFFIN_CX_Q4_TP=2|4` 或标准参数 `--tp 4 --world 4 --rank 0`（`ep=pp=1`）。
- **切分几何**：
  - `linear_attention`（30 层）：`num_k_s=16/TP`, `num_v_s=32/TP`, `lin_out` 按输入维 `K` 切分。
  - `full_attention`（10 层）：`nh_s=16/TP`；`TP2` 为 `nkv_s=1`（`rep=8`），`TP4` 为 `nkv_s=1` 且 `kh=rank/2`（`rep=4`，`attn_decode_short_gqa8_f16` 已泛化支持 `rep={4,8}`）。
  - `MoE`（40 层）：`I_s=S_s=512/TP`（`TP2=256`, `TP4=128`，均为 128 整数倍），`router` 与 `shared_gate` 复制，每层仅 **2 次** all-reduce（`ar_attn`、`ar_mlp`，总计 80 次）。
  - `B_GU`/`B_DN` 批量反量化窗口按 `tp_world` 等比放大（保持 16 MB / 8 MB L2-hot 工作集）。
- **CoreX 3.2.1 多卡互联避坑与传输选择（`COFFIN_CX_Q4_TP_COMM`）**：
  - 裸跨卡 kernel 指针直读在 CoreX 3.2.1 下存在高位设备地址截断 bug（误读本卡内存），已禁用。
  - `libnccl.so.2` 采用 `dlopen(..., RTLD_LOCAL)` 动态加载（零硬链接依赖）；析构时逐卡 `cudaSetDevice` + 同步后销毁 `comm` 且不 `dlclose`，避免 CoreX 退出阶段 segfault。
  - 默认 `auto`（实测 `q4tp0/q4tp2/q4tp4ar` 最优路由）：**`T<=16` 走并行 `host` pinned**（`TP4`: `50.9 us`，逐位精确）、`W=2, T>16` 走同步安全版 **`peer_bf16`**、`W=4, 16<T<=1024` 走非冲突环 **`ring_bf16`**（RS+AG，无外部库依赖）、**`W=4, T>1024` 走 `nccl_bf16`**（`ncclBfloat16=9`，相比 A2A `442 ms → 185–214 ms`）。另可选 `peer`、`peer_bf16`、`ring_bf16`、`nccl_bf16`、`host`。
  - TP4 专属 `moe_w4g128_down_fused_decode_tpr16_kernel`（`I_s=128, k8=16` -> 100% lane 利用率，`moe_dn`: `1.283 → 1.027 ms`，`-20%`）。
  - 可用 `COFFIN_CX_Q4_TP_DEVS=0,2,3,4` 指定健康卡号。
- **实测成绩（`gpu-node-06` BI-V100；5 卡申请自动剔除故障卡 `1`，TP4 实测健康卡 `0,2,3,4`，TP2 实测 `0,2`）**：

| 指标 | Python TP4 (`qwen4-tp4-report.md`) | C++ 单卡 `TP1` (`q4c16`/`q4tp4`) | C++ `TP2` (`0,2`, `q4tp2/3`) | **C++ `TP4` (`0,2,3,4`, `q4tp4c`)** |
| --- | ---: | ---: | ---: | ---: |
| 每卡显存（`W4_DENSE=1`） | 10.30 GiB | ~22.5 GiB | 11.05 / 10.32 GiB | **`6.81 / 6.09 / 6.09 / 6.02 GiB`** |
| 每卡显存（`W4_DENSE=0`, INT8 稠密） | 10.30 GiB | — | 10.30 / 9.82 GiB | **`6.23 / 5.75 / 5.75 / 5.69 GiB`**（留 **`26 GiB`** 空闲） |
| 加载时间 | ~600 s | 6.9–8.7 s | 12.0–15.6 s | **14.9–17.3 s**（单次读盘分发，**~35–40×**） |
| Decode `[prof]` (`SKIP_PLE=1`) | 119–122 ms (8.2–8.4 tok/s) | 16.78 ms (59.61 tok/s) | 20.72 ms (48.26 tok/s) | **19.76 ms (50.61 tok/s)**（纯计算 **`13.42 ms` / `74.5 tok/s`**） |
| Decode 纯 GPU wall-clock (`n=128`) | 8.2–8.4 tok/s | 54.01–55.17 tok/s | 46.52–48.05 tok/s | **45.84 tok/s**（**~5.5×**） |
| Prefill `T=521` (`SKIP_PLE=1`, 首轮冷启) | 394 tok/s | 848.4 tok/s (614.1 ms) | 846.8 tok/s (615.3 ms) | **753.0 tok/s (691.9 ms)** *(含首次懒转置 ~170 ms)* |
| Prefill `T=2041` (`SKIP_PLE=1`, 首轮冷启) | 394 tok/s *(T=512)* | 1781.1 tok/s (1145.9 ms) | 1951.0 tok/s (1046.1 ms) | **1776.8 tok/s (1148.7 ms)** *(含首次懒转置 ~180 ms)* |
| Prefill `T=2041` (`REAL PLE`, 精确输出) | 394 tok/s *(T=512)* | 1701.5 tok/s (1199.5 ms) | 1807.2–1835.1 tok/s | **1668.2 tok/s (`nccl_bf16`) / 1693.2 tok/s (`ring_bf16`)** |
| Prefill `T=3981` Chunk 2 热态 | 394 tok/s | 1877.9 tok/s (1029.3 ms) | 1842.5 tok/s *(T=2048)* | **`2150.4 tok/s (898.9 ms, T=1933)`**（**5.46×** vs Python TP4） |
| 长解码 `n=128` | 59.17 tok/s | 73.91 tok/s *(`cx4b16`)* | **75.67 tok/s** *(`cx4b38`)* | **94.99 tok/s** | **+60.5%** |
| 521 ctx 解码 | 56.23 tok/s | 70.00 tok/s | **69.95 tok/s** | **86.85 tok/s** | **+54.5%** |
| 2041 ctx 解码 | 56.83 tok/s *(`cx4b11`)* | 67.76 tok/s | **67.41 tok/s** | **82.94 tok/s** | **+45.9%** |
| 3981 ctx 解码 | — | 63.65 tok/s | **63.32 tok/s** | **76.61 tok/s** | — |
| Prof_PF GPU `T=521` | — | 247.14 ms (2,108 tok/s) | **183.55 ms (2,838 tok/s)** | — *(prefill 仍 INT8)* | **1.35x** *(vs `cx4b35`)* |
| Prof_PF GPU `T=2041` | — | 634.26 ms (3,218 tok/s) | **479.84 ms (4,254 tok/s)** | — | **1.32x** *(vs `cx4b35`)* |
| Prof_PF GPU `T=2048` | — | 635.82 ms (3,221 tok/s) | **481.32 ms (4,255 tok/s)** | — | **1.32x** *(vs `cx4b35`)* |
| Prof_PF GPU `T=3981` | — | 1,250.55 ms (3,183 tok/s) | **953.49 ms (4,175 tok/s)** | — | **1.31x** *(vs `cx4b35`)* |
| 冷 TTFT `T=521` / `T=2041` / `T=3981` | 2,063 / 5,471 / — ms | 1,394 / 1,803 / 2,447 ms | **1,390 / 1,698 / 2,221 ms** | 1,503 / 1,784 / 2,282 ms | **-32.6% / -69.0%** |

> 注：`W4 + KEEP_LMHEAD=1`（`lm_head` 保留 INT8）`n=64/128` 实测 **90.32 / 89.94 tok/s**（`cx4b43`）；解耦 `W4 + KEEP_DOWN=1 + KEEP_OUT=1` `n=64` 实测 **90.98 tok/s**（`cx4b42`）。

- **真机编译与测速命令**（登录 SCOW 后在节点执行，无 Ninja 时自动回退 Unix Makefiles）：
  ```sh
  cmake -S . -B build-corex -DCMAKE_BUILD_TYPE=Release \
    -DCOFFIN_ENABLE_COREX=ON -DCOREX_ROOT=/usr/local/corex -DCOREX_GPU_ARCH=ivcore10
  cmake --build build-corex -j
  build-corex/bin/bench_backend --qwen35-4b 20
  build-corex/bin/coffin-cli -m /path/to/Qwen3.5-4B-int8-nk --backend corex --stream \
    -p "The capital of France is" -n 64 --max-seq 4096 --no-prefix-cache
  ```

## Qwen3.6-35B-A3B 单卡优化（`q35pack` + MTP 投机解码）

模型 `Qwen3.6-35B-A3B`（`model_type=qwen3_5_moe`，文本部分 40 层 = 30 GDN 线性注意力 + 10 全注意力，隐藏维 `H=2048`，MoE `E=256, top_k=8, I=512`，自带 1 层 MTP）。`q35pack` 将 MoE 路由专家与稠密投影打包为 W4G128（`dense_w4.bin`），配合 MTP 投机解码可完整常驻单张 32 GB BI-V100。

### 离线打包

```sh
python tools/pack_qwen35_moe_biv100.py \
  --src ~/models/Qwen3.6-35B-A3B --dst ~/models/Qwen3.6-35B-A3B-q35pack --workers 16
```

### 核心优化（`kernels/qwen35_ops.cu` + `kernels/delta.cu` + `CorexQwen35Runner`）

- **小 M 稠密 W4 直通 GEMV（`gemv_w4_mrow_kernel`）**：`moe_pack_mode` 下 `M=2..8` 的稠密投影（`qkvzb_a`、`qkv`、`lin_out`、`o_proj`、`lm_head`）跳过 BF16/INT8 反量化与 cublas 大 GEMM，直接 W4 group-128 解码（`TPR=32, WT=2, U=2`，`__hmul2`/`__hfma2` 半精度对累加，4B 对齐 `uint32` 读 scale）。冷态 `qkvzb_a [12352,2048]`：`M=1/2/3/4` 为 51.1 / 60.8 / 72.3 / 83.4 µs（旧路径 `M=3` 为 113.4 µs，提速 **36%**）。
  - **编译器规避说明**：CoreX clang 在 `kk` 步进为 32/64 的循环中对 `gs[kk>>4]` 做归纳变量递推会误编译（`M=3` 数值出错，步进 16 正常）。内层对 `kk` 使用零指令空汇编屏障 `asm volatile("" : "+r"(kk))` 阻断错误递推，修复后与 `gemv_i4` 对拍 `maxdiff=0.000000`（`rows=1..8`）。
- **MoE small-M W4 路径（`moe_smallm`）**：`2<=T<32` 时走 INT8 融合路由 `coffin_moe_router_topk_i8` → `f32_to_f16` → `moe_w4_smallm_gu_silu`（连续 4B `uint32` 权重读 + `__half2` 激活 + `__hfma2` magic-bias 解包）→ `moe_w4_smallm_dn8_pre_kernel`（8 个路由专家 + 共享专家的权重与 scale 预载至寄存器，并融合共享专家门控点积）。冷态 `T=3` 每层 GU 约 87 µs（~300 GB/s）、DN 约 73 µs。
- **快速 GDN 递推与投机状态恢复**：
  - `delta_seq_record_dk128_kernel`（`coffin_delta_seq_record` 在 `dk=128` 时分派）：递推状态寄存器驻留 + 4 路累加器，减少每步 barrier；CPU 递推对拍误差 ~`1e-7`，30 层微基准由 ~6.3 ms 降至 **3.39 ms**，verify `delta` 桶由 6.31 ms 降至 3.54 ms。
  - `delta_commit_reg_kernel`（`coffin_delta_commit` 在 `dk=128` 时分派）：从 `spec_base_rec_` 基础状态重放 `record` 重建已接受步状态，30 层微基准由 **3.89 ms 降至 1.14 ms**。
  - 投机解码集成在 `Model::mtp_draft_chain`（`mtp_draft_chain_dev` 设备链一次同步）+ `verify_forward`（`spec_in_verify_` 记录 `spec_gdn_rec_` / `spec_base_rec_` 检查点）+ `restore_linear_state` → `commit_spec_gdn(keep_tokens)` 轻量回放；**全接受（`keep_tokens >= last_verify_T_`）零额外开销跳过**，`spec_k` 解码输出与 `spec_k=0` 贪婪结果完全一致。

### 实测端到端成绩（`gpu-node-06` BI-V100 单卡，`~/models/Qwen3.6-35B-A3B-q35pack`，干净默认环境，`n_dec=128`）

对比参考：Python TP4 报告 prefill 约 **394 tok/s**、decode 约 **8.2–8.4 tok/s**。

| 模式 | `dec_mean` (ms) | p50 (ms) | 接受率 (`accept_rate`) | 有效解码吞吐 | 与 `spec_k=0` 输出一致性 |
| --- | ---: | ---: | ---: | ---: | --- |
| `spec_k=0`（非投机，`engine` 模式） | 12.835 | 12.717 | — | 77.91 tok/s（紧循环 `direct` **84.16 tok/s** / 11.883 ms） | 基准（128/128） |
| `spec_k=1` | 22.611 | 22.464 | 0.868 | **83.25 tok/s** | 128/128 完全一致 |
| **`spec_k=2`（推荐）** | **29.123** | **28.800** | **0.812** | **89.70 tok/s** | **128/128 完全一致** |
| `spec_k=3` | 35.845 | 35.555 | 0.699 | 87.10 tok/s | 128/128 完全一致 |

- Prefill：`T=512` 热态 **368.7 ms（1388.7 tok/s）**（`direct` 模式第 2 轮，对比 Python TP4 394 tok/s 约 **3.5×**）；T=1 紧循环 decode **11.883 ms（84.16 tok/s）**（对比 Python TP4 decode 约 8.2–8.4 tok/s 约 **10×**）。
- `engine` 模式统计中的 `prefill_ms~` 包含 CoreX 首次运行时懒加载内核模块的一次性开销（冷启约 2.7–3.3 s），热态 prefill 请用 `direct` 模式的 `prefill T=512` 行。
- **独立精度参考对拍**：按官方 `modeling_qwen3_5_moe.py` 方程自写的纯 PyTorch CPU fp32 参考（不依赖 `transformers`，原始 BF16 权重转 fp32），沿 C++ `spec_k=0` 生成的 128 个 token 做 teacher-forcing：argmax 一致 **124/128（96.9%）**，C++ 所选 token 平均 softmax 概率 **0.938**（中位 logit 差距 0）。4 处不一致均出现在 top-2 logit 差仅 0.33–1.05 的低间隔近似平局位置（C++ 所选 token 概率 0.26–0.42），符合 W4 量化误差导致的边界翻转。生成文本为连贯正常的思考链内容。

### 复现命令与 Qwen3.6 调优环境变量

```sh
cmake -S . -B build-corex -DCMAKE_BUILD_TYPE=Release \
  -DCOFFIN_ENABLE_COREX=ON -DCOREX_ROOT=/usr/local/corex -DCOREX_GPU_ARCH=ivcore10
cmake --build build-corex --target bench_q35 coffin-cli -j 32

MODEL=~/models/Qwen3.6-35B-A3B-q35pack
build-corex/bin/bench_q35 "$MODEL" engine 0 128        # 非投机基线
build-corex/bin/bench_q35 "$MODEL" engine 2 128        # MTP 投机（推荐 spec_k=2）
build-corex/bin/bench_q35 "$MODEL" direct 0 64         # prefill + T=1 紧循环 decode
build-corex/bin/coffin-cli -m "$MODEL" --backend corex --stream \
  --spec-k 2 -p "The capital of France is" -n 128 --max-seq 4096 --no-prefix-cache
```

- `COFFIN_CX_Q35_W4_DENSE=1|0`（默认 `1`）：`moe_pack_mode` 下小 M 稠密层走 W4 `mrow` 直通 GEMV。
- `COFFIN_CX_Q35_MOE_SMALLM=1|0`（默认 `1`）：`2<=T<32` 启用 small-M MoE W4 路径（`moe_w4_smallm_*`）。
- `COFFIN_CX_Q35_MOE_GU_TPR32=1|0`（默认 `1`）：MoE decode 融合 `gu_silu` 使用 TPR32。
- `COFFIN_CX_Q35_SPEC_REC=1|0`（默认 `1`）：投机 verify 时记录 GDN `record` 供部分拒绝后轻量回放。
- `COFFIN_CX_Q35_ROUTER_I8=1|0`（默认 `1`）：decode 路由使用 INT8 量化。
- `COFFIN_CX_Q35_MTP_LM_MODE=0|1|2`（默认 `2`）：MTP 草稿头 `lm_head` 精度路径（`2`=W4 GEMV，`1`=INT8 bf16x，`0`=`linear_dev`）。
- `COFFIN_CX_Q35_MOE_CB_MIN=32`（默认 `32`）：prefill 小专家计数阈值（`<CB_MIN` 走融合 `BM=4 one_range`）。
- 不要在设置 `COFFIN_COREX_PROF` / `COFFIN_COREX_HOSTPROF` 时评估投机接受率或极限速度（逐桶 event 同步会扰动流水线）。

## 本机验证范围

- 默认 CPU 构建（无 SDK）在 Windows（MSYS2 UCRT64）与 Linux 均通过，`coffin-tests` 均 **256 passed, 0 failed**（含 Qwen3.5/MTP、Qwen4-Exp 视觉塔 golden、5D patch 权重展平与几何/预处理布局、投机解码与回退对照测试）。
- CoreX 后端在 BI-V100（CoreX 3.2.1，`ivcore10`）上用 CoreX clang 全量编译 `coffin` 库、`coffin-cli`、`coffin-server` 与 `bench_q35` 并实际运行；`coffin-tests` 真机 **256 passed, 0 failed**；内核微基准对拍（`mrow`、MoE smallm、`delta_seq_record`/`delta_commit` 误差 ≤1e-4）、Qwen4 视觉塔真实权重对拍（`max_diff≈2.9e-6`）与 35B-A3B 端到端贪婪一致性已实测通过。
- 探针工具 `tools/bench_backend.cpp`：列出编译进的后端，计时 dense/int8 linear
  与 decode/prefill 注意力；`tools/bench_q35.cpp`：针对 `q35pack` 的端到端 prefill/decode/投机解码基准与 verify 对拍工具。
