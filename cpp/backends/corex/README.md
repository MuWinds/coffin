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
- **BI-V100 针对性优化（已真机编译、验证并实测通过，CoreX 3.2.1 / `ivcore10` / 16 SM / 32 GB HBM）**：
  - `gemv.cuh` / `gemv.cu`：冷 L2（BI-V100 实测 L2 = 32 MB、纯只读 HBM = 501.7 GB/s）冠军 `gemv_tpr_bf16x_kernel`（`TPR=64/128` + 4B int8 权重 + 8B bf16 激活，`lm_head` 达 **507.7 GB/s**、`gate_up` **460.6 GB/s**、`qkvzb_a` **435.6 GB/s**、`qkv` **423.4 GB/s**、`down` **403.1 GB/s**）。
  - `delta.cuh` / `delta.cu`：零屏障、零共享内存 warp-shuffle `delta`：decode `delta_warp_kernel<4,8,32>`（`39.28 → 18.91 us/layer`，**2.08x**）；融合 `delta_rms_gated_bf16_kernel`（省全部 24 次 `rms_norm_gated`）；prefill `delta_warp_f4_kernel<16,2,8>` `float4` 寄存器常驻（`T=512: 361.0 → 28.9 ms` **12.5x**，`T=2048: 1443.2 → 119.6 ms` **12.1x**）。
  - `attn_slice.cuh` / `attn_slice.cu`：流式 `KEY_BLOCK` 在线 softmax + `int4` 16B K 加载；`attn_decode_short_bf16` 缓存 `rows[]` 直出 `bf16`（省 8 次 `f32_to_bf16`）；`attn_prefill_gqa4`（`T=2041: 923.9 → 507.0 ms`，**1.82x**）；`attn_decode_gqa4_split`（`ctx=2041 split=32: 3.279 → 1.333 ms`，**2.46x**）。
  - `w8a8.cu` + `backend_corex.cpp` `CublasGemm`（`dlopen` `libcublas`）：零拷贝 TN W8A8 预填充（`CUDA_R_8I = 3`，`legacy` computeType = `10/0`，`K % 128 == 0` 保护，`N > 131072` 分块）；`CX_EPI_BLOCKS = 16*16`（`1.33x`）；`quant_act_i8` warp-shuffle；融合 `w8a8_gu_silu_quant_i8` 零 smem 寄存器版 `reg_t512_k18`（`37.90 → 15.47 ms`，**2.45x**，**398.8 GB/s**）。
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
  - `COFFIN_CX_WY_GDN=1|0`（默认 `1`）：prefill（`total >= 256 && dk == 128 && dv == 128`）是否启用融合 `C=128` Block-Schur Tensor Core WY GDN。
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
  cmake -S cpp -B cpp/build-corex -DCMAKE_BUILD_TYPE=Release \
    -DCOFFIN_ENABLE_COREX=ON -DCOREX_ROOT=/usr/local/corex -DCOREX_GPU_ARCH=ivcore10
  cmake --build cpp/build-corex -j
  cpp/build-corex/bin/bench_backend --qwen35-4b 20
  cpp/build-corex/bin/coffin-cli -m /path/to/Qwen3.5-4B-int8-nk --backend corex --stream \
    -p "The capital of France is" -n 64 --max-seq 4096 --no-prefix-cache
  ```

## 本机验证范围

- 默认 CPU 构建（无 SDK）通过；`coffin-tests` 全绿（含新增缓存簿记与批量接口
  CPU 回退对照测试）。
- CoreX/HIP 主机后端在无 SDK 环境下用 g++ `-fsyntax-only` 做了主机侧解析检查；
  设备 `.cu`/`.hip` 内核未在本机编译执行，数值正确性待真机对拍（见上）。
- 探针工具 `tools/bench_backend.cpp`：列出编译进的后端，计时 dense/int8 linear
  与 decode/prefill 注意力；在真机上对比“权重随算子上传”基线即可量化传输收益。
