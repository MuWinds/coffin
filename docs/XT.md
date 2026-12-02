# `cxrt/xt`：宿主侧张量层

`cxrt.tt` / `cxrt.ttnn` 是"用 torch 的形状写、但底下没有 torch"的一层薄壳。壳下的存储
与算术原来交给 numpy：`ndarray` 当存储、numpy 的广播与 ufunc 当算术、bf16 靠搬位手工装。
`cxrt/xt` 就是把那块换成自研实现——**进程里一行 `import numpy` 都没有**，数值与 numpy 版
逐位相同。

为什么不是"numpy 换成另一个库"：bf16 要真字节（numpy 没有 bf16）、写入要严格 RNE、
`einsum`/高级索引要按 torch 的语义而不是 numpy 的、还要保证"多线程与单线程逐位一致"。
这几条凑一起，自研一套反而比适配一套省事。

境界说明：换的是**宿主后端**。`torch.zeros(..., device=_device)` 在壳下 `device` 只是标签，
分配的是 host 内存；把 `cxrt.tt` 变成设备后端是另一件事（见 `docs/COREX-NO-TORCH.md` 的层③）。

## 三层

| 层 | 文件 | 管什么 |
| --- | --- | --- |
| 描述层 | `dtype.py` | 12 个 dtype 的码表、提升规则、`HType.kind`（`f`/`i`/`u`/`b`）、bf16 的 RNE 位运算与 65536 项解码表 |
| | `storage.py` | 宿主内存（`ctypes` 数组）、`wrap` 借用外部 buffer（mmap 的 safetensors 分片）、`borrow` 借用裸指针 |
| | `array.py` | 零拷贝视图（`strides` 按元素）、`view_dtype` 按字节重解释、numpy 式基本/高级索引、`from_bytes`/`from_buffer` |
| 内核层 | `core.c` | 10 个 `xt_*` 导出；GEMM 的 pthread 行/列切分、融合反量化、memcpy 快路径都在这里 |
| | `kernel.py` | 编译缓存 + `ctypes` 绑定 + **每个算子一条纯 Python 回退**（语义参考，逐位对得上） |
| 语义层 | `ops.py` | `einsum` / `matmul` / `bmm` / `softmax` / `rms_norm` / `topk` / `sort` / `pad` / `dequant_rows` / `index_*` / `solve_triangular` 等 49 个函数 |

三层的分工是"越往下越不知道 torch 的规矩"：`ops.py` 懂 `einsum` 的批维该按标签对齐，
`array.py` 只懂步长，`core.c` 只懂一段连续的 float。

## dtype 码表

与设备 ABI 的前 8 个码相同（见 `docs/ABI.md` 的码表），所以 int8 权重从设备侧搬过来不用
换算：

| 码 | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| xt | f32 | bf16 | i8 | i32 | i64 | u8 | u16 | u32 |

xt 另有 4 个宿主专有码：`8 f16`、`9 f64`、`10 bool`、`11 int16`（`Tensor.view(torch.int16)`
那种"按字节重解释"要用）。

## 内核出口（`core.c`）

`xt_eltwise` / `xt_unary_op` / `xt_copy_cast` / `xt_reduce_op` / `xt_cumsum_op` /
`xt_mm_op` / `xt_mm_nk_op` / `xt_fill_op` / `xt_select_op` / `xt_dequant_op`（另有
`xt_itemsize` 这种纯查询）。约定统一为"描述结构体 + 目标描述结构体 + 操作码"，目标是
`Array` 视图，所以 `dst = a + b` 可以直接写进一块非连续的、带广播的目标。

`xt_mm_nk_op` 是与 `xt_mm_op` 并列的第二条 GEMM：`b` 是 nk 布局（`[n, k]`、K 连续），
`C[i][j] = (sum_p A[i][p] * B[j][p]) * scale[j]`。它存在的理由是 nk 是 checkpoint 的原生
排布——`x @ W.t()` 那条路径里 B 的末维不连续，只能落回通用路径（每元素一次 `xt_load`）。
nk 下两侧都连续，内层是一次 SIMD 点积；`b` 是 int8 时 `scale`（f32 `[n]`）在点积之后只
乘一次，W8A16 的权重因此完全不必实体化成 bf16。

`xt` **不接设备 ABI**：它自己用宿主编译器编 `core.c`。但沿用了 ABI 的"单一签名真相源"
思路——导出声明、`argtypes`、Python 回退三处同名同参；这条纪律一破就是"一调就崩"
（`xt_cumsum_op` 曾经错拿 `xt_reduce_op` 的 `argtypes`，多带了个 `op`）。

## 数值纪律

1. **double 进出，写回舍一次**：元素级、归约、反量化一律在 double 里走，只在写回时舍入
   一次。C 内核与 Python 回退因此逐位相同。
2. **bf16 写入 RNE**，用位运算做；不经过任何第三方 `astype`。
3. **融合反量化**：`dequant_rows` 在 double 里乘完先舍到 f32，再交 `xt_store` 做
   f32→bf16，等价于"先 `astype(F32)`、再乘、再窄化"。三维专家栈 `[E, N, K]` 走同一条
   路径（前导维折平成 `[E*N, K]`，`docs/COREX-NO-TORCH.md` §9.6 记着不折的后果）。
4. **GEMM 是唯一的例外：f32 累加**。常见布局（B、C 最后一维连续、两者是 bf16/f32）走
   `xt_mm_try_fast`：把内层翻成 `for p: for j: crow[j] += arow[p] * b[p][j]`，累加器留在
   L1 里、-O3 向量化。它按 f32 累加，所以**与 Python 回退（double）不再逐位相同**，只按
   相对误差比（`xt_selftest` 的 `mm`/`bmm`、`xt_parity` 的容差分支）。其它布局仍回
   double 的通用路径。
5. **多线程不改累加顺序**：GEMM 按 `m >= 2` 切行、`m == 1` 切列，每个输出元素仍由单线程
   按 `p = 0..k-1` 累加，所以 `XT_THREADS=1` 与 `16` 的裸字节相同（快路径也一样）。
6. **指令集档不改数值**：AVX2 那份加 `-ffp-contract=off`，不许把 `crow[j] += a * b` 收成
   FMA（那会少舍入一次、和 SSE2 档差最后一位）。宽度变了、每个 `j` 的累加顺序没变，所以
   两档的裸字节相同——本地 5×37 的 mm 摘要一致，集群上两档跑出的 4B/occamy 文本也一致。
   **`xt_mm_nk_op` 是这条纪律的例外**：它的点积归约顺序随宽度走（AVX2 八路、SSE2 四路、
   两者的尾部标量补齐），两档末位可以不同；同一档位内仍是「每个输出元素由单线程从头算」
   加固定的成对归约，所以线程数不影响结果（`xt_threads_check` 仍然过）。
7. **反量化有向量化快路径，但输出逐位不变**：`xt_dequant_op` 在「q 是 int8、目标是
   bf16/f32、两侧行连续」时按 8 个一组算，bf16 的 RNE 在整数域里做（与 `xt_f32_to_bf16`
   同一公式），NaN 通道回落到逐元素以保住载荷；实测 3.28 G 元素/s（逐元素约 2 G）。
8. **融合 GEMM 不是逐位不变的**：`ops.matmul_nk` 在 f32 里乘加、标尺最后乘一次，写回时
   才舍到 bf16。老路径是「权重先舍成 bf16、再 bf16 GEMM」，两条路在末位上有差（相对误差
   约 5e-3，正是 bf16 的权重舍入），新路径其实更接近真权重。这一条与第 4 条同属 GEMM
   例外，用例按相对误差比（`test_matmul_nk_matches_dequant_then_matmul`）。
9. **对比口径**：`NaN` 与 `NaN` 视为相等；`sqrt`/`rsqrt` 容差 1e-6（旧实现在 f32 里算
   `1/sqrt`，末位差 3e-8）。

## 环境变量

| 变量 | 默认 | 作用 |
| --- | --- | --- |
| `XT_CACHE` | `~/.cache/cxrt-xt` | 编译产物目录；文件名 `xt-<源码 sha1 前 12>-<平台>-<cc>-<指令集档>` |
| `XT_CC` | 自动探测（`gcc`/`cc`/`clang`/`cl`） | 指定编译器；MSVC 走 `/O2 /LD`，其余走 `-shared -O3 -fPIC -lm -pthread` |
| `XT_ISA` | 按 `/proc/cpuinfo` 自动选 `avx2`/`sse2` | 指令集档；Windows 缺省 `sse2`。档位进缓存键，两档库并存互不误用 |
| `XT_NATIVE` | `1` | `0` 强制纯 Python 回退（没有编译器时也会自动回退，原因记在 `last_error()`） |
| `XT_THREADS` | `16`（上限取核数） | GEMM 线程数 |
| `XT_MM_SPLIT_BYTES` | `262144` | 每个线程至少摊到多少字节的 B 才开线程；`0` 表示永不设门槛（老行为） |
| `XT_DEBUG` | 关 | 把回退原因打到 stderr |

编译缓存要落在与暂存目录同一个文件系统上（`os.replace` 跨挂载点会 `EXDEV`），这一点在
集群上真踩过：`/tmp` 与 `$HOME` 两块盘，编出来的库"一直不存在"。

## 工具与用例

| 入口 | 干什么 |
| --- | --- |
| `tools/xt_selftest.py` | 三层各挑几个代表算子过一遍（22 例，末尾打 `native=native`）；**有编译器却编不出来时直接判失败**（否则会静默落到 Python 回退，慢几十倍） |
| `tools/xt_parity.py --old <旧 tt>` | 与 numpy 版 `cxrt.tt` 逐算子对拍（58 例，native 与 Python 回退各跑一遍） |
| `tools/xt_threads_check.py` | 两个子进程用 `XT_THREADS=1` / `16` 算同一批 matmul，比裸字节 |
| `tools/numpy_ban.py <module>` | 装 `sys.meta_path` 阻断器（任何 `numpy*` 的 `find_spec` 直接抛），再 runpy 目标模块 |
| `tests/test_cxrt_tt.py` | 壳的语义用例（37 例，含反量化快路径、nk 点积 GEMM、`fill` 快路径、指令集档进缓存键） |
| `tests/test_cxrt_numpyfree.py` | 守门：整条壳的导入面不许出现 numpy |

`numpy_ban.py` 是"运行路径零 numpy"的判据本体——不是 grep 出来的，是跑出来的：4B 稠密
8 token 与 MoE checkpoint 都在它的阻断器下出完了 token。

## 已知欠账

- **指令集只分两档（SSE2 / AVX2）**：AVX-512 不在目标里（有那代 CPU 的机器太少），所以
  不按 `-march=native` 编；要再加一档就得再进一个缓存键分支并保证与另外两档逐位相同。
- **GEMM 仍是 GEMV 结构**：nk 点积内核已经是「权重读一遍、算一遍乘加」，但内层没有寄存器
  分块，`m >= 4` 的 prefill 每读一次 B 只用一次；多行时按 `j` 切列已经能加线程，再快得对
  `m` 做分块（同一段 B 复用多次）。decode 的 `m == 1` 没有这条空间，它只剩「标尺乘在点积
  之后」这一层——已经做了。
- **元素级算子仍逐元素**：`fill` 只优化了尾部连续段（常数 0 直接 `memset`，f32/bf16 定长
  循环），`unary`/`eltwise` 的通用内层还是逐元素 `xt_load`/`xt_store`。现在的 profile 里
  它们已经排到第一（`kernel.binary` 6.7 s / 3 token，压着 GEMM 的 4.7 s），下一步该动的
  是「一条算式一次过」的融合（`silu(g) * u`、`x + b`）和每次调用的 Python 开销
  （`Array.empty` 每个算子一次分配）。
- **MoE 的专家缓存默认关**：整数专家现在给的是零拷贝的 `QWeight`（不折 bf16），缓存只剩
  「整栈按序列取」这一条路在用，所以默认 `0` 更没异议（`COFFIN_MOE_EXPERT_CACHE_MB`）。
- **dev-only 模块仍用 numpy**：`cxrt/mock.py`、`cxrt/selftest.py`、`cxrt/refs.py`、
  `cxrt/diag_norm.py` 是 oracle，不在运行路径上。
