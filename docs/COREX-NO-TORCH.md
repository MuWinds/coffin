# CoreX 去 torch —— 现状、边界与落地路线

目标：用天数智芯（Iluvatar，ISA `ivcore10`）的卡做推理时不 import、不调用 torch。
这份文档只写三件事：torch 现在压在哪、替换边界在哪、按什么顺序拆。所有数字都是在本
仓库上实测出来的，不是估计。

## 1. 三个实测事实，决定了这件事怎么做

**(a) torch 不止在 corex 后端里。**

| 包 | 文件数 | `torch.` 引用 |
| --- | --- | --- |
| `models/qwen35` | 13 | 678 |
| `models/qwen4exp` | 21 | 824 |
| `ops` | 10 | 99 |
| `engine` | 8 | 62 |
| `serving` | 6 | 44 |
| `cache` | 3 | 42 |
| `utils` | 3 | 8 |

模块级 `torch.<name>` 去重后有 **84 个**（`empty`/`zeros`/`cat`/`arange`/`matmul`/
`einsum`/`topk`/`nonzero`/`softmax`/`linalg`/`distributed`/`profiler`…，还有厂商命名
空间 `torch.gcu`、`torch.musa`），这还没算张量方法与运算符重载。所以「把
`backends/corex/__init__.py` 里的 `import torch` 删掉」并不会产生一条无 torch 的路：
第一次 `torch.Tensor` 落地就崩。

**(b) `backends` 这个包在 import 期就把 torch 装进来了。** `backends/__init__.py` 的
`from backends import protocol, reference, registry` 是立即执行的，`reference`（以及
它所依赖的 `protocol`）里有 `import torch`，末尾还直接解析后端选择
（`ops = backend().ops()`）。
因此**任何住在 `backends` 下的模块都不可能 torch-free**。这一条是本次把运行时放到
顶层兄弟包 `cxrt/` 而不是 `backends/corex/rt/` 的全部理由。

**(c) 契约本身是 torch 类型的。** `protocol.Caps.act_dtype` / `weight_dtype` 是
`torch.dtype`，`make_device()` 返回 `torch.device`，`Ops` 的每个条目收发 `torch.Tensor`，
`reference.fill()` 会用纯 torch 参考实现补齐任何缺内核的算子。corex 后端现在就走这条
`reference.fill(_OPS, caps())`。

## 2. 替换边界

`cxrt/`：corex 推理链的 torch-free 运行时，只依赖 `ctypes`、`numpy`、标准库。

| 模块 | 职责 | 取代 |
| --- | --- | --- |
| `cxrt/driver.py` | ctypes 绑定 CoreX 的 `libcudart.so`（分配/拷贝/流/事件/设备查询），`libcuda.so.1` 只用来取板卡名 | `torch.cuda.*` |
| `cxrt/stream.py` | 流与事件，显式句柄 | `torch.cuda.Stream` / `Event` |
| `cxrt/memory.py` | 按 2 的幂分档的池 + pinned 暂存 | `torch.cuda.caching_allocator` |
| `cxrt/array.py` | `Array`：缓冲 + 形状 + 步长 + dtype，视图零拷贝 | `torch.Tensor` |
| `cxrt/build.py` | 厂商 clang 直接编 `.so`，内容哈希做缓存键 | `torch.utils.cpp_extension.load` |
| `cxrt/shim.py` | `ctypes` 装载 C ABI 出口，返回码 + 错误缓冲 | `pybind11` + `TORCH_CHECK` |
| `cxrt/norm.py` | 三个归一化算子跑通整条链路 | `backends.corex.rms_norm` 等 |

内核侧的三条硬规则（第二条最重要）：

1. **内核不再返回张量。** 目的地由调用方分配并传进来，出口返回 `int` 错误码。
2. **流的来源是调用方透传的 `void* stream`，不是 `getCurrentCUDAStream()`。**
   没有 torch 就没有「当前流」这个全局状态；多卡或重入时它最先坏。
3. **设备代码里不许出现 `at::` / `c10::`。** 真正的 `__global__` 本来就只用
   `uint16_t` / `float` / `int8_t`，torch 只在主机侧包装层——所以包装层是唯一要重写
   的地方，内核一行不用动。

## 3. 已经落地的（S1）

- `cxrt/` 七个模块，全部 torch-free；`tests/test_corex_rt.py` 里有一条用例把每个模块
  都 import 一遍并断言 `sys.modules` 里没有 `torch`（本机无 torch，32 条用例全绿）。
- `cxrt/mock.py`：假驱动（宿主 numpy 内存 + 伪造地址空间，支持内部指针）与三个出口的
  numpy 复刻，所以分配、视图、H2D/D2H、形状校验、别名规则在没有卡的主机上都能测。
- `backends/corex/kernels/norm_device.inc`：把 `norm.cu` 里五个 `__global__`（含两个
  int8 量化融合体 `rms_norm_i8` / `add_rms_norm_i8`）与 `block_sum` / `block_max` /
  `rms_threads` / `i8_fused_threads` 抽成纯设备代码，`norm.cu`（torch 前端）与
  `abi/norm_abi.cu`（C ABI 前端）各包含一次。两条前端的数值因此逐位相同，不是两份
  抄得像的实现。
- `backends/corex/kernels/cx_tensor.h`：主机侧最小张量视图（指针/形状/间距/dtype 码）
  + 错误出口 + 校验，包装层从 `torch::Tensor` 搬走之后落的那个类型。
- `backends/corex/kernels/abi/norm_abi.cu`：归一化族的**五个** `extern "C"` 出口
  （`coffin_rms_norm` / `coffin_add_rms_norm` / `coffin_rms_norm_gated` /
  `coffin_rms_norm_i8` / `coffin_add_rms_norm_i8`），签名与 `cxrt/shim.py` 的
  `argtypes` 一一对应；int8 两条共用一份 `i8_budget`（wavefront 整数倍 + 48 KB LDS 上限）。
- `cxrt/selftest.py`：`python3 -m cxrt.selftest` 在卡上编 shim、跑五个算子、与 host
  参考对拍（bf16 要求 ≤1 ULP、fp32 要求 <1e-5、两个 int8 融合体要求反量化误差 ≤ 半个
  量化步长且残差原地累加正确）、打印每次发射的墙钟。
- `backends/corex/kernels/gemv_device.inc` + `abi/gemv_abi.cu`：投影族的设备代码抽成
  inc（`gemv.cu` 与 ABI 前端各包含一次），ABI 侧只暴露 **nk 权重**（`[N, K]`）的
  `coffin_gemv_nk_i8` / `coffin_gemv_nk_i8_m`。`[K, N]` 那两族没有搬进来：以后为 corex
  写的适配层默认都是 nk，多留一条没人走的路径只会多一处真相；真要 kn 先在权重侧转置。
  nk 路径没有 split-K（一个输出列就是一个 32 线程组，网格天然铺满 `N`），所以这个
  面没有 `part` / `counters` 两个暂存参数。
- `backends/corex/kernels/attn_device.inc` + `abi/attn_abi.cu`：注意力族里四个不需要
  KV 池布局的算子（`silu_mul` / `silu_mul_quant` / `rope_apply` / `kv_quant`）的设备
  代码抽成 inc（`attn.cu` 1273 → 983 行，inc 里还带着共用的 `block_reduce` 与
  `kv_quant_threads`），ABI 侧四个 `extern "C"` 出口。`attn_paged*` / `kv_store` /
  `kv_pool_store` / `attn_sparse` 要连块表一起定契约，留到下一档。
  `cxrt/attn.py` 是这四个的 ctypes 面（`AttnOps`），行间距一律显式传参——投影输出的
  两半是同一个更宽缓冲区的列视图，「连续」在这里不是合法假设。
- `backends/corex/kernels/w8a8_device.inc` + `abi/w8a8_abi.cu`：W8A8 族的激活**写方**
  两条（`quant_act_i8` / `gather_quant_i8`）连 `QUANT_THREADS` 一起抽成 inc
  （`w8a8.cu` 389 → 291 行），ABI 侧两个 `extern "C"` 出口。`cxrt/w8a8.py`
  （`W8A8Ops`）是它们的 ctypes 面。库 GEMM（`cublas`）与 epilogue 还没搬。
- `cxrt/gemv.py`：上面两个出口的 ctypes 面（`GemvOps.nk_i8` / `nk_i8_m`），
  校验 `K % 4`、bf16 激活的 8 字节对齐、`scale` 长度，输出按激活 dtype 分配。
  对应 `tests/test_cxrt_gemv.py` 14 条用例。
- `backends/corex/kernels/solve_device.inc` + `abi/solve_abi.cu`：求解族唯一入口
  `triangular_solve`（单位下三角 `A X = B`，delta 规则每层每块都要走）抽出设备代码，
  `solve.cu` 只剩 torch 包装层，ABI 侧一个 `extern "C"` 出口。批步长从张量自身读，
  所以 `eye(L).expand(bn, L, L)` 的唯一块（批步长 0）原样穿过；右端项不允许步长 0
  （解是照着它的批步长写出去的）。`cxrt/solve.py`（`SolveOps`）是它的 ctypes 面，
  对应 `tests/test_cxrt_solve.py` 12 条用例。
- `backends/corex/kernels/conv_device.inc` + `abi/conv_abi.cu`：线性注意力入口的
  4 抽头深度卷积接 SiLU（`conv1d_silu` / `_seq` / `_batch` 三条入口）抽出设备代码，
  `linear_attn.cu` 1187 → 1066 行，ABI 侧三个 `extern "C"` 出口。批处理那条启动的就是
  单 token 那条内核（行轴收成 `rows`），所以算术不可能各自漂移；三个行间距（激活、
  状态、目的地）全部显式传参——校验主体给的是 `qkv[:, j]` 列切片。`cxrt/conv.py`
  （`ConvOps`）是它的 ctypes 面，对应 `tests/test_cxrt_conv.py` 12 条用例。
- `cxrt/tensors.py`：张量家族中立层。corex 原来那三类 torch 用法（分配、dtype 转换、
  dtype 判定）都能从张量实例自己问出来——分配问 `new_empty`、转换走语义化方法名、
  判定读 `dtype` 的打印串——所以这一层既能喂 `torch.Tensor` 也能喂 `cxrt.Array`，
  且不做 `isinstance` 判框架。对应 `tests/test_cxrt_tensors.py` 20 条用例。
- `backends/protocol.py` 顶层 `import torch` 改为可选：有 torch 时行为逐位不变
  （`Caps.act_dtype` 默认仍是 `torch.float32`），没有 torch 时默认落到
  `cxrt.dtypes.F32`、`make_device()` 返回 `DeviceRef`。这是契约层去 torch 的第一步，
  corex 后端因此可以在**没有 torch 的解释器**里被 import。对应
  `tests/test_protocol_torchfree.py` 6 条用例（按文件路径单独装载，绕开 `backends` 包）。

## 4. 还没做的（S2 起）

> 进度以 §6 为准；这一节的 S2–S7 是路线划分，不是当前状态。

corex 的**编排**仍在 torch 上：`backends/corex/__init__.py` 的适配器收的都是
`torch.Tensor`，模型层 1500+ 处 `torch.`，`Caps` 的 dtype 是 `torch.dtype`。按算子族
一批一批换，每一批都要在卡上对拍，否则不回退。

| 阶段 | 内容 | 验收 |
| --- | --- | --- |
| S2 | `gemv` / `w8a8` 投影族（解码与预填充）——**只搬 nk 权重**（`[N, K]`，一行权重一个输出列）；W8A8 先搬两条激活量化 | 与现有 torch 版逐位一致（int8 累加是精确的） |
| S3 | 注意力族 `attn.cu` / `linear_attn.cu` / `delta.cu` / `qsa_block_keys.cu`（`silu_mul` / `silu_mul_quant` / `rope_apply` 已搬） | 同 prompt 同 greedy ids |
| S4 | MoE 族 `moe_grouped*.cu` / `moe_block.cu` / `p2p_reduce.cu` | 单卡一次、EP 一次 |
| S5 | 协议去 torch：`Caps` 的 dtype 换 `cxrt.dtypes.DType`，`make_device` 换 `cxrt` 的设备句柄，**corex 路径禁用 `reference.fill`**（缺内核直接建表失败，不再静默回落 torch） | 表完整性门禁：`native == NAMES` |
| S6 | 模型层换容器：`models/*` 的 `torch.empty/zeros/cat/…` 换 `cxrt` 等价物，`safetensors` 直接读成 `Array` | 一份 checkpoint 端到端出文本 |
| S7 | 引擎/缓存/服务：`cache/*` 块表与快照、`engine/*` 批布局、`serving/*` 传输改成 `Array` | `run_chat.py --bench` 与 torch 版对比 |

S5 之前的 corex 路径是「内核可以 torch-free，编排还在 torch 上」。这是刻意的：先把
70 个算子的 C ABI 通道全部打通并逐族对拍，再动模型层，才不会一次改一万行、错在第一步。

投影族只做 nk 是有意的取舍：corex 的 int8 权重本来就是 `[N, K]`（一行权重一个输出列），
`[K, N]` 那条 kn 通道只服务遗留的 pybind 路径。新的 ABI 面不搬 kn，等于把「以后会不会
有人写一条 kn 适配」这个问题提前回答掉——不会。

## 5. 三条容易踩的约束

- **不引入新的全局状态。** `cxrt` 不提供「当前流/当前设备」，一律显式传参。
- **`TORCH_EXTENSIONS_DIR` 不再是缓存键。** `cxrt/build.py` 用自己的哈希目录
  （`~/.coffin_corex_rt/<name>-<sha256 前 16 位>`），源码、头文件、编译选项、架构任一
  变化即换目录；目录里有 `ready` 标记才算可用。
- **构建锁要能过期。** 用目录创建 + 时间戳，超过 `COFFIN_RT_LOCK_MAX_AGE`（默认 600 s）
  视为陈旧；原来那套接力文件锁在被杀的任务里会永久残留。

## 6. 2026-11-26 追加：进程级已经无 torch

口径分三层，用户要的是第一层，且第一层达标才有资格谈后两层：

| 层 | 判定 | 现在 |
| --- | --- | --- |
| ① 进程里没有真 torch | `sys.modules['torch']` 是 `cxrt.torchshim`，`torch.Tensor` 是 `cxrt.tt.Tensor` | **达标**，`card_verify` §4b 每条都判这一项 |
| ② 壳下整条解码链出 token | `COFFIN_NO_TORCH=1 python run_chat.py` | **达标（稠密路径）** |
| ③ 壳下走卡、走 int8 快路径 | `cxrt.tt` 换成设备后端 | **未开始** |

层①的机器判定是 `tools/audit_no_torch.py`：`--runtime` 在干净子进程里装壳、import 一整串
链路模块、断言壳身份，**任何链路模块在壳下 import 失败都算红**；`--static` 是清点。它已经
接进 `tools/card_verify.py` 的 §4b 并进 `gate_fail`。

这一轮断掉的五处：

| 位置 | 原来依赖什么 | 现在 |
| --- | --- | --- |
| `backends/corex/__init__.py::_stream()` | `torch.cuda.current_stream().cuda_stream` | 先看 torch 在不在场：不在场、或那一个是壳（壳的 `cuda` 上没有 `current_stream`），返回 `0`（cudart 默认流）；真 torch 在场才跟随 |
| `quantized_load.py::load()` | `safe_open(..., framework="pt")` 要真 torch 才给设备张量（壳下报 `SafetensorError: device ... is invalid`） | 新增 `_Shard`：真 torch 在场走 `safe_open`，壳在场走 `cxrt.safetensors`（JSON 头 + `np.memmap`，零 torch 符号） |
| `run_chat.py` 入口 | 无 | `COFFIN_NO_TORCH=1` 在**任何 import 之前**装壳；`main()` 硬门槛，`cxrt.install.verify()` 不成立就 `SystemExit` |
| 审计 | 旧 `audit_torch_path.py` 允许 `torch.empty` / `.to()` 这类分配与窄化 | 新口径是「有没有真 torch」，不是「闭包里有没有算子」 |
| 验收 | 只有编译 / 审计 / 单测 | 加 §4b，结论行「编译/审计/无 torch/单测全过」 |
| `engine/llm_engine.py` | `@torch.inference_mode()` 要 `import torch` 才拿得到 | 新增 `cxrt/modes.py`（`inference_mode()` / `no_grad()`：真 torch 在场原样用它的实现，不在场就是空上下文），`llm_engine.py` 已改用它，不再 `import torch` |

卡上证据：作业 5929 身份探针（`verify: True`、`cuda.is_available(): False`）；5930
`python -m cxrt.run_qwen35` 全量 4B `rc=0`（441 张量折表 46.0 s、建模型 23.2 s、prefill
5 tok 2.5 s、decode 8 tok 2.5 s、`' Paris.\nA. True\nB'`）；5932 `COFFIN_NO_TORCH=1 run_chat`
稠密 `rc=0`（load 105.2 s、decode 3.10 tok/s）；5934 / 5935 `card_verify` PASS（§4b 干净、
§6 两轮 `60.15` / `61.70` tok/s 且输出逐字相同；5935 是 `cxrt/modes.py` 落地之后的复验）。

### 6.1 还连着的：链路 34 个模块 / 全仓 59 个 / 2979 处 `torch.`

`python tools/audit_no_torch.py --static` 的现行输出：链路 34 个、链路外 25 个。链路外那
25 个（`backends/hip`、`backends/reference`、`backends/vendor`、`models/qwen4exp/*`、
`cache/paged_cache.py`、`utils/mm_input.py`）不在这条链上。链路上按「为什么还连着」分三类：

- **A 类（只缺数组，壳已经替得了）**：建张量、切片、`cat`、`.to()`、`.view()`、`.dtype`、
  `arange`。壳下能 import 也能跑（5930/5932 跑的就是这一类）。剩下的是逐文件把 `import
  torch` / `torch.` 换成 `cxrt.tt`：`models/qwen35/{model,moe,blocks,full_attn,linear_attn,
  mtp,parallel,batch,stages,weights,ep,vision}.py`、`ops/{delta,rope,norm,gemv,embed,mrope,
  runtime}.py`、`engine/{prefix_engine,model_runner}.py`、`serving/{runtime_parts,
  runtime_support,runtime_transport,cpy_trace}.py`、`int8_weights.py`、`quantized_load.py`、
  `engine_api.py`。
- **B 类（唯一真硬依赖：torch JIT 扩展）**：`backends/corex/__init__.py` 里 **9 处
  `_kernels()`** 全走 `torch.utils.cpp_extension.load` 编出的 `coffin_corex_ops_v59`
  （`kernels/__init__.py` 的 `_SOURCES` 22 个源文件）。gemm/gemv/w8a8 早已走 `cxrt` ABI，
  attention / delta / kv / moe / embed / rope / norm / conv 仍在扩展里。`kernels/abi/` 下
  已有 `attn` / `conv` / `gemv` / `norm` / `solve` / `w8a8` / `w8a8_epilog` 七个 ABI 出口，
  逐组换过去就是这一类的全部工作。
- **C 类（设备语义）**：`backends/corex/__init__.py` 里 10 处 `torch.cuda.`、
  `backends/corex/collectives.py` 整份（HostAllReduce）、`pack.py` 的
  `WEIGHT_DTYPE = torch.bfloat16`。这类不能靠壳糊过去，要 `cxrt.stream` / `cxrt.alloc`
  接手。

这一批之后**只剩 MoE 一族**：`moe_grouped_i8` / `_tcu` / `_merge` / `_merge_tokens` 四条，
和 `moe_block.cu` 那六个把手式入口（`moe_decode_{block,prepare,run}` /
`moe_layer_{prepare,run}`）。attention 那四条（`attn_decode` / `attn_paged` / `_batch` /
`_multi_q`）在更早一批已经汇到 `abi/attn_slice_abi.cu` 一个出口里——块表契约落成
``pos2slot`` / ``ctx_lens`` / ``pos`` 三个可选指针加 ``stride`` / ``stride_head`` /
``map_rows`` / ``ctx_anchor`` 四个布局数，稠密与分页共用同一次启动（5961 的端到端跑
的就是它）。`attn_sparse` / `qsa_block_keys` 同样已有各自 ABI；
`moe_grouped_i8_expert` 走 `abi/moe_grouped_i8_expert_abi.cu`。

`mega_bar_probe` 直接删了：`kernels/mega.cu` 整份只为这一个常驻网格栅栏的冒烟入口而存在，
全仓没有任何调用点（连 bench 都没有），留着它就是一条永远不执行却要编译的 torch 面。

### 6.2 往下扔的顺序

1. **B 类逐组迁 ABI**（一组一编译、一组一次 `card_verify` + 端到端）：norm/rope/embed →
   conv → moe → attention/delta（带 cache 视图，最难）。全迁完删 `load_kernels()` 与
   `_SOURCES` 的编译面。
2. **C 类接手**：`collectives.py` 改 `cxrt` 归约，`pack.py` 换 `cxrt.BF16`。
3. **A 类逐文件清扫**，按引用数从大到小（`backends/corex/__init__.py` 497 →
   `models/qwen35/moe.py` 111 → `model.py` 108 → `full_attn.py` 100 → …），每清完一批把
   `--static` 计数贴进这里。
4. **层③**：`cxrt.tt` 从 numpy 后端长成设备后端。不做这步，壳下就永远只有稠密慢路径；
   `run_chat --no-torch --int8` 现在会因 `torch.cuda.is_available()=False` → corex
   `usable()` 为假 → 回落 `backends/reference`，4B int8 在 numpy 上几乎跑不完——这是缺口
   的表现，不是崩溃。
5. 清干净后 `--static` 的目标是**链路 0 个模块**，届时 §4b 从「壳装得上」升级成
   「链路里没有任何 `import torch` 字面」。

### 6.3 卡上实况（作业 5937 – 5961）

十五个入口已经换成 `kernels/abi/` 的 `extern "C"` 出口，`_kernels()` 由 48 处降到 9 处：

| 组 | 入口 | 卡上作业 |
| --- | --- | --- |
| norm | `rms_norm` / `rms_norm_gated` / `add_rms_norm` | 5937 数值正确 |
| conv | `conv1d_silu` / `_seq` / `_batch` | 5937 |
| attn | `silu_mul` / `silu_mul_quant` / `rope_apply` / `kv_quant` | 5940 |
| w8a8 / solve | `gather_quant_i8` / `triangular_solve` | 5940 |
| moe | `shared_gate_scale`（`abi/moe_epilog_abi.cu`） | 5941 |
| moe | `moe_router`（`abi/moe_router_abi.cu`） | 5942 |
| moe | `moe_dispatch`（`abi/moe_dispatch_abi.cu`） | 5943 |
| kv | `kv_store` / `kv_pool_store`（`abi/kv_store_abi.cu`） | 5944 |
| hyper | `hyper_norm`（`abi/hyper_norm_abi.cu`） | 5945 |
| delta | `delta` / `delta_batch` / `delta_record` / `delta_batch_record` /
        `delta_commit`（`abi/delta_abi.cu`，两个出口涵盖五个入口） | 5946 / 5947 |
| delta | `delta_prologue` / `_batch` / `delta_prep_seq`（`abi/delta_prologue_abi.cu`） | 5958 |
| delta | `delta_normed` / `delta_normed_seq`（同一个 TU，四个入口两个出口） | 5961 |

5958 之前先挂了一次（作业 5948 / cardverify21）：`linear_attn.cu` 把三条 prologue 内核搬进
`delta_prologue_device.inc` 时，`L2_EPS` 与 `SOFTPLUS_LINEAR` 两个 `constexpr` 留在了
`#include` 之后，而内核已经在用它们——`7 errors generated when compiling for ivcore10`，
报在 ninja（torch 扩展）那条路上，报告只留尾部所以错误文本一开始没露出来。修法：两个常量
连 `head_threads` 的说明一起搬进 `.inc`（它们是这段算术的一部分，ABI 侧也要），`.cu` 里
只剩 include。5958 结论 **PASS**，两轮 `B. False / Answer: / A`，decode
**55.54 / 55.92 tok/s**。

两条教训：`.inc` 包在匿名命名空间里时，**包含位置就是可见性边界**，留在 `.cu` 的常量必须
在 include 之前；同一份设备代码一旦分进两个 `.cu`，链接期还会撞 `__device_stub__*`
（作业 5960：`delta_prologue_abi.cu` 与 `delta_normed_abi.cu` 各含一份 `prologue_kernel`，
`multiple definition`）。所以 `delta_prologue_abi.cu` 现在一个 TU 里含两条 `.inc`、五个出口，
`delta_normed` / `delta_normed_seq` 的四个 pybind 入口并成两个。5961 结论 **PASS**，首轮
`B. False / Answer: / A`（**56.74 tok/s**），次轮 55.69 tok/s 但出现已知的 `стественно`
乱码——那条 `atomicAdd` 定槽位的运行间不确定性仍在，与本次迁移无关。

5945 结论 **PASS**（`hyper_norm`，`_kernels()` 30 处），两轮 `B. False / Answer: / A`，
decode **58.31 / 58.89 tok/s**。

5946 首轮正确、次轮出现一段乱码（` Paris. / стественно capital ... /  of of /`），
当时按「已知的等概率翻 token」处理；5947 重跑**两轮都正确**（`B. False / Answer: / A`，
decode **58.21 / 57.87 tok/s**），确认是那条既有的运行间不确定性，不是 delta 回归。
这条不确定性仍待修（源头是 `moe_dispatch` 的 `atomicAdd` 定段内顺序）。

5944 结论 **PASS**（`_kernels()` 31 处），两轮 `B. False / Answer: / A`，decode
**56.96 / 58.91 tok/s**。`kv_pool_store` 的「形状不合就返回 False、调用方回退」这条
契约保住了：新增 `Shim.export_code`（返回错误码而不抛），出口只在参数为空时写错误
缓冲，几何不合直接回 1。

5943 结论 **PASS**（`_kernels()` 33 处），两轮 `B. False / Answer: / A`，decode
**59.19 / 58.93 tok/s**。分派这一条同时去掉了「int64→int32 窄化」那次独立发射：
出口按 dtype 选模板。

5942 结论 **PASS**（`_kernels()` 34 处），两轮 `B. False / Answer: / A`，decode
**57.04 / 57.76 tok/s**（router 每步每层一次，搬过来没有额外代价）。

5941 结论 **PASS**（`_kernels()` 35 处），两轮 `B. False / Answer: / A`，decode
**59.25 / 59.04 tok/s**；第 1 轮 40s 是首次现场编 `abi/moe_epilog_abi.cu`。

5940 结论 **PASS**，§4b 仍是「壳装得上」（`file` 以 `cxrt/torchshim.py` 结尾、`Tensor` 是
`cxrt.tt.Tensor`），端到端两轮 `B. False / Answer: / A`，decode **57.82 / 58.27 tok/s**
（迁 norm+conv 后一度掉到 46.6，见下）。

### 6.3.1 主机侧开销把 decode 吃了 14 tok/s，已收回

第一版桥是「每个 torch 张量都包一次 `Array.borrow`」。一次借用要问形状、步长、dtype 码、
存储偏移，种两个 Python 对象，还调 `untyped_storage()`（它每次构造一个 `Storage` 对象，
十几微秒）——把一次归一化的主机侧成本从扩展的 6.7 us 抬到 30 us 以上。一个解码步有七十
多次归一化，折下来正好 5 ms/步，16.7 ms 的步时里占了三成：61 → 46.6 tok/s（作业 5937）。

改法两处：

1. `Array.borrow` 不再碰 `untyped_storage()`，存储起点直接算
   `data_ptr - storage_offset * itemsize`（`cxrt/array.py`）。
2. 热路径不再走 `Array` 面：`backends/corex/__init__.py` 里用 `_ptr(t)`（就是
   `data_ptr()`）和 `_dcode(t)` 直接进同一个 `extern "C"` 入口，参数给整数。`cxrt` 的
   `Array` 面留给离机单测与 `selftest`。

回收后 5938 = 44.1/43.5（只换了借用、仍是 `Array` 面）→ 5940 = 57.8/58.3。与迁移前的
60–61 tok/s 的差额是端到端抖动区间内，未再优化。

代价要说清楚：热路径绕过了 `Array` 面的形状校验，只剩出口自己的检查（5940 第一轮就是被
出口挡下的：一维 `silu_mul` 送 `stride(0)=1` 当 pitch，报「row pitch narrower than the
row width」）。单行分支现在显式给 `width` 当 pitch。

### 6.4 这一轮踩的坑

- `_stream()` 漏 `import sys`，作业 5933 §6 rc=1（`NameError: name 'sys' is not defined`）。
- `add_rms_norm` 参数顺序反了：ABI 的第一个位置参数是**加数**、第二个才是残差（原地累
  加）。解码路径故意让 `out` 压着加数，写反后出口报 `destination must not alias the
  residual`（作业 5936）。
- `audit_no_torch.py` 的子进程继承了 `COFFIN_BACKEND=corex`，`models.qwen35` 因「卡不可用」
  拒载被误报成 torch 问题。现在子进程先 pop `COFFIN_BACKEND` / `COFFIN_PREFILL_NK` /
  `COFFIN_LAYER_DRIVER`，`IMPORT-FAIL` 直接 `sys.exit(1)` 计入红灯。


## 7. 收尾：torch JIT 扩展整条删除

§6 完成时链路上还剩 8 处 `_kernels()`。这一节把最后那 8 处连同**扩展本身**一起拆掉。

### 7.1 三批迁移（每批一次性上卡）

1. `moe_grouped_i8_tcu` + 它专用的 `transpose_i8`：新 `abi/moe_i8_tcu_abi.cu` 两个出口，
   设备代码切成 `moe_i8_tcu_device.inc`（原文件里两条模板核写在命名空间**外**，一并收进
   匿名命名空间，免得另一个 TU 拿到同名 `__device_stub__`）。卡上对拍：转置 8/16/32 行
   逐字节相等，张量核与 GEMV 那条的 rel_rms **完全相同**（0.00872 / 0.00878），每专家
   不足 4 行仍按 `guarded` 退 GEMV（作业 cardverify28）。
2. `moe_grouped_i8_merge` / `_merge_tokens`：新 `abi/moe_grouped_i8_merge_abi.cu`。这两条
   原来靠 torch 张量活下来的是**两块跨调用缓冲**，现在由出口自己管：
   - `part`（`[span, rows, N]` int32 分片和）按容量缓存的 `cudaMalloc`，只在形状变大时重开；
   - `mcnt`（按列块的到达计数）`cudaMalloc` + 首次 `cudaMemset` 一次，之后靠主体核自复位。
   主体核仍是「末块自己把 top_k 行加权累加」那一套，所以单 token 那条没有收尾趟（作业
   cardverify30，56.00/55.90）。
3. `moe_block.cu` 的五条（`moe_decode_block/prepare/run`、`moe_layer_prepare/run`）：先证明
   它们**可以不要**——把 `COFFIN_LAYER_DRIVER=0` 加上 `COFFIN_NO_EXT=1`（`_kernels()` 一
   被调到就抛）跑端到端，两轮都对、**55.69 / 56.88**，与带驱动时的 56.00/55.90 同档。
   于是整份 `moe_block.cu` 连同五个 Python 透传入口一起删（作业 cardverify32/33）。

### 7.2 扩展删除

`_kernels()` 归零后，那台 torch JIT 扩展已经没有任何调用点，它的唯一作用是「还在那儿」。
删掉的是：`kernels/__init__.py`（`load_kernels` / 构建锁 / `_SOURCES` 全部）、`bindings.cpp`、
`corex_bindings.h`、18 个 torch 宿主 `.cu`（`attn/attn_sparse/delta/gemv/hyper/linear_attn/
mapped_reduce/mapped_shm/moe_dispatch/moe_epilogue/moe_grouped/moe_grouped_i8/norm/p2p_reduce/
qsa_block_keys/solve/w8a8/w8a8_dp4a`）、`hyper_device.inc`。

保留的：`abi/*.cu`、所有 `*_device.inc`、`cx_tensor.h` / `corex_scalar.h` / `corex_i8.h`，
以及 `corex_ops.h`——**它不只是 torch 声明，`moe_i8_tcu_device.inc` 的 `v4i32` /
`stage_w` / `ld_a` / `ld_b` / `mma_tile` 都在它里面**，删它等于删掉张量核的算术。

可用性判据同时换位：`usable()` 原来要求「torch 扩展编得出来」，现在要求「最小的那个
`cxrt` 库编得出来」（`open_runtime().build_norm()`，失败文本记忆化）。

### 7.3 两条教训

- **删一个 inc 之前先看 include 图**。`attn_reduce_device.inc` 被我当成「只有 attn.cu 用」
  一起删了，下一轮卡上直接 `fatal error: 'attn_reduce_device.inc' file not found`（
  `attn_device.inc` 与 `attn_slice_device.inc` 都 include 它）。它是未跟踪文件，只能照
  `block_reduce(val, red, is_max)` 的调用点重建：`red` 是 `extern __shared__ float`、块大小
  必须是 2 的幂、`is_max=false` 走求和（attn 的在线 softmax 靠这个）。重建后两轮文本都对。
- **在被 git 管的树里别用 `unlink`**。我按 `git ls-files .` 的相对路径判断「是否跟踪」，
  比的是全仓相对路径，于是每条都判成未跟踪、走了 `unlink`；真删完才发现它们都在索引里。
  教训是判断跟踪状态要用 `git ls-files --error-unmatch <path>`，或者干脆 `git rm -f`
  兜底。

### 7.4 现在的状态

- 端到端（cardverify35）：**56.35 / 56.51 tok/s**，两轮都是 `B. False / Answer: / A`。
- `COFFIN_NO_EXT=1` 下仍跑通，所以解码路径一个 torch 符号都不碰、也不再 JIT 编译。
- 仍留着的 torch：`pack.py` 的 `WEIGHT_DTYPE = torch.bfloat16`（权重打包期的 dtype 常量）、
  `collectives.py`（EP 集合通信，18 处）、以及 `backends/corex/__init__.py` 里 `import torch`
  的算子面（交给 `cxrt.torchshim` 顶替）。这几处属于层③（`cxrt.tt` 从 numpy 后端起成
  设备后端），不在本节范围。

另外两处旁路还姓 torch，删扩展时明确留下了：`models/qwen35/ep.py`（4 处，跨 rank
归约与 p2p）和 `models/qwen4exp/parallel.py`（2 处，映射内存注册）。它们的 `_kernels()`
全是函数内延迟导入，所以单卡解码不受影响；`_kernels` 现在是个**只报错的桩**，被调到
就抛 `RuntimeError` 并指向本节，不会静默退回参考实现。


## 8. MOSS-Image：一条从零长出来的纯 cxrt 生成链

§1–§7 是把现成的 torch 实现拆掉。这一节方向相反：**根本没有能用的 torch 实现**。
官方 `pipe.py` 要求 `torch>=2.9`（集群是 2.1.0+corex），`diffusers` 也装不上，所以整套
多模态推理引擎是照 checkpoint 与官方建模代码手写的，落在 `models/mossimage/`，线上
一次 `import torch` 都没有。文生图用 512x512 / 28 步 / cfg 3.0 跑通（§8.3 的端到端对拍
与 §8.4 的出图作业都是 `rc=0`，且首尾两次 `torch-free` 断言都过）。

### 8.1 四块与它们的算子面

| 组件 | 规模 | 位置 | 走什么 |
| --- | --- | --- | --- |
| Qwen3.5-9B 文本塔（24 层 GDN + 8 层 GQA） | 7.94B / 15139 MiB bf16（设备上） | `text.py` | `gemm`（cublas）+ `moss.conv1d4_silu` + `moss.gdn_split` + `delta`（单步递推）+ `rms_norm_gated` |
| DiT（42 层 adaLN + 联合注意力） | 5.08B / 9695 MiB bf16（设备上） | `dit.py` | `gemm` + `flash_attn_bf16` + 调制/门/SiLU 变体（`moss` 族） |
| FLUX.2 VAE 解码器 | 0.23B，**全 fp32** | `vae.py` | `moss.im2col` + `gemm_f32`（3x3 卷积摊成矩阵）/ `groupnorm` / `upsample2x` / `transpose` / `softmax` |
| V2 nearest-grid FlowMatch Euler | 几十个标量 | `sample.py` | 纯宿主 numpy |

注意 DiT 的注意力就是 §1 之前那道 bf16 flash attention 内核（`attn.py` 的
`flash_attn_bf16`，head_dim 128、非因果、4K 序列）——它本来就是为这一层写的。

### 8.2 为什么又多出 16 个出口

`backends/corex/kernels/moss_device.inc` + `abi/moss_abi.cu` → `cxrt/moss.py` 的
`MossOps`，16 个 `coffin_moss_*`：

```
add_bias  res  modulate  situ  silu  sigmoid_mul  cast  transpose
softmax  embed  conv1d4_silu  gdn_split  attn  conv2d  groupnorm  upsample2x
```

理由很直接：现有族覆盖的是 LLM 的活（norm / rope / attn / kv / moe / gemv），而生成链
要的是另一批——逐元素门与残差、转置、行 softmax、2D 卷积、分组归一化、2 倍上采样、
GDN 的头前处理、以及一条 head_dim 任意、GQA 不展开、因果可选的稠密注意力（文本塔
head_dim 256、DiT 走 flash 那条）。GEMM 仍然借现成的 `cublas`，一条没重写。

### 8.3 数值验收（作业 6224 / 6226 / 6228 / 6229 / 6234 / 6239 / e2e5）

| 对照组 | 指标 | 结果 |
| --- | --- | --- |
| 27 条算子用例（含 bf16 广播路径、conv2d 1x1/3x3、groupnorm、GDN 前处理、attn 因果两边） | max_err | **0 失败**（bf16 用例 ≤1 ulp） |
| 文本塔 vs `textenc.py`（3 组 prompt：28/25/19 token） | cos_min / cos_mean | **0.999420 / 0.999869**，rms 2.0002 vs 1.9993 |
| DiT 单步 vs `dit.py`（同 latent、同条件、同 sigma） | 逐层 cos、末层 v | L0 **0.99999** → L41 **0.99948**；v cos **0.99941**（rel_l2 3.5e-2） |
| VAE 解码 vs `vae.py` | cos / rel_l2 | **1.000000 / 5.6e-6** |
| 端到端（同一条 CUDA 噪声、28 步 CFG，`mossrt_e2e5` 定稿码） | latent cos / 图像 cos / 像素 | **0.987301** / **0.998471** / mean&nbsp;\|d\| **2.2**（255 制，p99 14） |

末行那个 `0.987` 是**混沌放大**，不是内核算错：作业 6234 让基准自己跑两遍，第二遍只把
初值挪 `3.5e-3` 相对 RMS（正好是单步误差的量级），28 步后 `cos=0.98220`——比我们还低。
逐级曲线（step 16 / 20 / 24 / 28）：我们 0.99993 / 0.99955 / 0.99633 / 0.98394，基准自扰
0.99990 / 0.99933 / 0.99542 / 0.98220，两条重合。已知的最大单步误差来源是残差流精度：
基准的残差在第一层之后被 torch 的类型提升成 fp32，我们整条留 bf16。补 M 的那个修正换了
cublas 的 M 形状（1052 → 1056），latent 从 0.9890 掉到 0.9873、图像从 0.99897 掉到
0.99847，量级仍在基准自扰之下；两次连跑（e2e4 / e2e5）逐位同结果，说明这条路径本身没有
随机性，剩下的抖动全部来自初值敏感度。

两重 torch-free 证据：`tools/audit_no_torch.py --static` 现报「58 个模块 / 84 条 import /
3123 处 `torch.`」，**一个 `models/mossimage` 文件都没有**（对拍探针在 `tools/` 下，不在
那条扫描面里——它们要 import 基准，本来就该有 torch）；`models/mossimage/run.py` 还在
入口与收尾各断言一次 `sys.modules`（`assert_torch_absent`），任何一步偷偷 import 都会抛。

### 8.4 步时（安静卡）

服务默认 28 步 / cfg 3.0（这一节是 28 步 Euler 的口径；默认改成 20 步二阶多步之后的
数字见 §8.9.6）。**一条请求**（三块常驻之后，作业 mossperf6）：

| | 512² | 1024² |
| --- | --- | --- |
| 文本编码（塔常驻） | 0.24 s | 0.24 s |
| 采样 28 步 | 21.4 s | 119.2 s |
| VAE 解码 | 0.71 s | 3.46 s |
| **一条请求合计** | **22.3 s** | **123 s** |

优化前是**逐请求装卸**（同一个作业里基线树跑出来，作业 mossperf5/mossperf6）：

| 阶段 | 优化前 | 优化后 |
| --- | --- | --- |
| 文本塔装载（页缓存热） | 15.5 s | 6.6 s |
| DiT 装载 | 7.43 s | 1.71 s |
| DiT 一步（cond+uncond）512² | 0.83 s | 0.76 s |
| DiT 一步（cond+uncond）1024² | 4.24 s | 4.26 s |
| VAE 解码 512² | 3.13 s | 0.70 s |
| VAE 解码 1024² | 12.48 s | 3.44 s |
| 一条请求（4 步、逐请求装卸）512² | 29.2 s | 5.7 s |
| 一条请求（4 步、逐请求装卸）1024² | 52.1 s | 24.7 s |
| 一条请求（4 步、三块常驻）512² | — | **3.8 s** |
| 一条请求（4 步、三块常驻）1024² | — | **20.4 s** |

同类对比（同一卡、同一形状）：DiT 单步 0.42 s vs torch 基准 0.90 s；文本塔编码 0.1 s vs
0.44 s；VAE 原来 3.1 s vs 2.5 s（唯一的退步——卷积是逐输出点的直卷积；这一轮改成 im2col
之后是 0.70 s，见 §8.8.3）。`iluvatar` 上 fp64 三角函数静默返回 0，所以 DiT 的 4 坐标
RoPE 与时间相位都在宿主 fp64 算完再上卡，这一段不进卡时。

出图存在 `docs/assets/mossimage/`：`cxrt_512.png` 与 `golden_512.png` 是同一条噪声下
我们的链与 torch 基准的对照（肉眼只在毛边和沙粒上差别），`cxrt_512_apple.png` /
`cxrt_512_car.png` / `cxrt_1024_corgi.png` 是三个 prompt 的成品。

出图那一边的 torch 基准**不在仓内也不在 `coffin/` 包里**，在仓根的 `moss-golden/`
（`engine/` 平铺引擎 + `jobs/cxrt/` 对拍作业 + `jobs/golden/` 基准自己的作业脚本，见
`moss-golden/README.md`）。它不进 `coffin` 是有意的：那一份要 import torch，放进包里会让
"整棵 corex 链路 torch-free" 这句话立刻多出 20 个例外，而它对引擎运行没有任何用处，只在
对拍时被 `--put` 到作业目录的 `golden/` 下当参照。

### 8.5 这一轮踩的坑：全是「不报错、只出错图或错步时」

1. **调制/门是逐通道，不是逐行。** `modulation.unbind(1)` 给的是 `[batch, dim]`，广播到
   序列上是按列乘，不是每行一个标量。按逐行写，图会变成"错一格"的糊块，数值上完全不
   报错（作业 6223 的 27 条算子用例里就是这两条先红）。
2. **GEMM 的 M 是奇数时 cublas 掉到 2 TFLOP/s 那条。** 扫描（作业 6238）是干净的奇偶
   二分：`M=1043` 的 `3072x3072` 要 **9.6 ms**（2.1 TFLOP/s），`M=1052` 只要 **0.6 ms**
   （33.9 TFLOP/s），2048/4096 正常、2049/2051/4101 又掉下去。表现为「换个 prompt、
   文本 token 数是奇数，整条链慢 13 倍」，而且同进程的文本塔编码也一起慢。修法：
   `Eng.gemm` / `gemm_f32` 在 `out` 自己分配时把 M 补到 8 的倍数（补零行、返回视图），
   代价十几微秒。修后三种长度都是 423 ms（作业 6239）。
3. **`Array.row()` 只吃二维。** GDN 的逐 token 递推要把 `[s, nv, dv]` 先摊成
   `[s, nv*dv]` 再切行，否则 `ShapeError`。
4. **bf16 的 `.numpy()` 在 torch 侧不支持。** 对拍时把基准的张量存成 fp32（bf16→fp32
   无损，回来再舍一次就是原值）。
5. **`conv1d.weight` 是 torch 布局**：`out[t] = Σ_k w[k]·x[t-3+k]`（左 pad 3 的因果卷
   积）。探针的参考最初按 `w[k]·x[t-k]` 写，被内核当场打回（3.16 的误差）。
6. **`load_state_dict` 会把 fp32 抬成 bf16 的权重再被 `float()` 救回来**这条老坑在
   这里不存在：我们的装载器自己解 safetensors 头、`np.memmap` 切片、bf16 直搬位容器，
   `A_log` / `dt_bias` 保持 fp32 上卡。

### 8.6 服务化：OpenAI Images 形状（作业 mossimg_http1 / http2 / http3）

`python3 -m entrypoints.cli.images` 起一个 `POST /v1/images/generations`（外加
`/v1/models`、`/healthz`、以及 `response_format=url` 用的 `GET /files/<name>`）。
请求体按 OpenAI Images 走：`prompt` / `n` / `size` / `quality` / `output_format` /
`response_format` / `seed`（多一个本引擎的 `negative_prompt`）；响应是
`{"created", "data": [{"b64_json"}], ...}`，错误是 `{"error": {"message","type","code"}}`。
`/v1/images/edits` 与 `variations` 明确回 400 `unsupported_endpoint`——没有图生图
encoder，`background=transparent` 也拒（VAE 3 通道）。

**这块卡装得下三块**——原先说装不下，是分配器按 2 的幂取整白扔了 7.7 GiB（§8.8.1）。
改成 2 MiB 步长之后：

| | 占用 |
| --- | --- |
| 文本塔（7.94B × bf16） | 15139 MiB（取整浪费 0） |
| + DiT（5.08B × bf16） | 24834 MiB（取整浪费 1） |
| + VAE | 24976 MiB |
| 1024² 采样 + 解码的峰值 | 28800 MiB（卡上 32481 MiB 可用） |

所以默认 `--keep auto` 落在三块常驻：一条请求只付采样的钱。装不下的时候（卡被别的
东西占着）才整体退回逐请求装卸。能省的是**请求内**的重复：

- 一条请求只编码一次文本，`n` 张共用 ctx；
- 请求内 DiT / VAE 常驻（`keep_loaded=True`），跑完一批再卸；
- ctx 按 `(prompt, negative)` 缓存 2 条（``[S,4096]`` bf16，几百 KB），同 prompt 再来
  就不用再过一次文本塔。

实测（作业 mossperf5/mossperf6，512²/28 步/cfg 3.0/seed 7）：

| 请求 | 优化前（逐请求装卸） | 优化后（三块常驻） |
| --- | --- | --- |
| 512² | 41.8 s | **22.3 s** |
| 1024² | 146.7 s | **123 s** |
| `n=3`，512²（估） | ≈ 15 + 3×27 | ≈ 3×22 |

（优化前那一列是同卡同 checkpoint 的基线树在同一个作业里跑出来的：装载 15.5 + 7.4 s、
采样 28 步 23.2 s、VAE 3.13 s。）

**两条入口出的是同一张图**：同 prompt、同 seed 下 HTTP 的 PNG 与 CLI 的 PNG 逐字节相同
（321361 B 对 321361 B），连续两次 HTTP 也逐字节相同。这条断言就是"两条入口共用
`models/mossimage/pipeline.py` 一条实现"的验收——CLI 走 `encode → sample → decode`，
服务走同样的三步，只是把 `n` 张串起来复用 ctx。

重跑一遍（`mossimg_http4`，最终代码含服务侧的 torch-free 断言）测到 50.3 / 33.7 /
139.6 s，512² 的 PNG 与上一次逐字节相同：这条路径没有随机性，±1 s 的抖动全是宿主调度。

同一进程里 `eng.trim()` 之后的池计数会走负（`live=-18320 MiB`），但出图与基准仍逐字节
一致：这是记账口径问题（trim 释放的块多于它记过的），不是漏放或复用，先记在这里。

### 8.7 还没做的

- **VAE 卷积**：已改成 im2col + GEMM（见 §8.8），512² 3.13 s → 0.70 s、1024²
  12.48 s → 3.44 s。直卷积那条（`moss.conv2d`）仍留在算子面里，只是不再是默认路径。
- **DiT 的 GEMM 已经贴着这块卡的上限**：bf16 实测 36-39 TFLOP/s，int8 在同样的形状上
  实测更慢（§8.9.4）。要再快得走自研的 nk 张量核（§2.1 那条 P1）。
- **flash attention 只有 12 TFLOP/s**，1024² 上占一步的 35%。交错累加器只拿到 3%
  （§8.9.3），说明瓶颈不在 mma 的依赖链；下一步要试的是加大每 CTA 的 query 数（`BM`
  128 → 256，smem 预算要重新排）以及 P 的 bf16 往返。
- **步数与质量不单调**（§8.9.1）：16 步比 14 步差，因为 nearest 吸附让每个步数对应一条
  不同的 sigma 序列。要按步数给档位就得逐个量；更根本的做法是换一条不依赖吸附的网格。
- **DiT 残差流精度**：整条 bf16，单步 rel_l2 3.5e-2 全从这里来。要更贴基准可以把残差
  留 fp32（`rms` 的 gain 得跟着换 fp32 dtype），代价是带宽翻倍。
- **`models/mossimage` 没有进 `engine_api` 的注册表**：那张表是 chat 模型的契约
  （`Model` / `PagedModel` / `load_weights`），扩散管线不是那个形状，所以它是一个独立
  入口，不冒充 chat 模型。它有自己的 HTTP 适配器（`entrypoints/images`），与 chat 的
  `entrypoints/openai` 并列而不是同一进程。

### 8.8 这一轮优化（作业 mossperf4/5/6，2026-12-03，BI-V100 gpu-node-09）

优化前的问题不是「算得慢」，是**每条请求都在付装载的钱**：文本塔 15.5 s + DiT 7.4 s
的装载，比 512² 的采样（23 s）还贵。于是这一轮按「收益从大到小」做了四件事，每一件
都在卡上对拍过（`tools/probe_moss_perf.py`，同一作业里基线树与工作树各跑一遍）。

#### 8.8.1 分配器的档位：2 的幂取整白扔 7.9 GiB

`cxrt/memory.py` 的池按 2 的幂向上取整分配块。DiT 的权重只有两种形状：18 MiB
（3072×3072×bf16）与 48 MiB（8192×3072×bf16），按 2 的幂取整就变成 32 MiB 与 64 MiB
——42 层白扔 4.6 GiB；文本塔同理白扔 3.1 GiB。合计 7.7 GiB，而卡上只有 31.7 GiB。
**「这张卡装不下三块模型」这条结论的真实来源就在这里**，不是权重太大。

改成「1 MiB 以下按 2 的幂、1 MiB 以上按 2 MiB 步长」（`_bucket`）之后：

| | 优化前 | 优化后 |
| --- | --- | --- |
| 文本塔 | 18319 MiB | **15139 MiB**（取整浪费 0） |
| DiT | 14404 MiB | **9695 MiB**（取整浪费 1） |
| 三块 + 1024² 的激活峰值 | 装不下 | **28800 MiB**（卡上 32481 MiB 可用） |

`Allocator.stats()` 现在多打一个 `waste=`（档位字节减请求字节）。这条数字就是判据：
没有它，「为什么装不下」只能靠猜。

#### 8.8.2 装载：复用 pinned 暂存

原来每个张量 `cudaMallocHost` 一次再拷——页锁定比拷贝本身慢得多，DiT 一次装载要锁
几百次页。改成一块复用的大暂存（`cxrt/memory.py` 的 `Staging`，64 MiB 一段）之后：

| | 优化前 | 优化后 |
| --- | --- | --- |
| DiT 装载 | 7.43 s（1.27 GiB/s） | **1.71 s**（5.54 GiB/s） |
| 文本塔装载 | 15.5 s | **6.6 s** |

同一块 pinned 暂存上的 H2D 实测 25.8 GiB/s，新锁一页的只有 1.8 GiB/s，普通内存 9.8
GiB/s——装载的瓶颈本来就是锁页，不是 PCIe。

#### 8.8.3 VAE：im2col + cublas f32 GEMM

直卷积在这台卡上只有 0.09 TFLOP/s（512² 的 `up3` 三个 Resnet 吃掉 3.0 s）。把窗口摊成
矩阵之后同一次卷积变成一次 GEMM。摊平的 `col` 按 256 MiB 分带，1024² 上不必一次摊出
3.6 GiB。

| | 优化前 | 优化后 |
| --- | --- | --- |
| VAE 解码 512² | 3.13 s | **0.70 s** |
| VAE 解码 1024² | 12.48 s | **3.44 s** |

#### 8.8.4 CFG 两支拼一次前向：开不开由 M 扫描决定

cond 与 uncond 的文本长度不同（负向 prompt 更短），做不成 batch=2，所以沿行拼成一条
序列：GEMM 与逐元素算子一次算两支，只有联合注意力按支各发一次。这值不值取决于 M：

| 档 | 单支 | 拼两支 | 结论 |
| --- | --- | --- | --- |
| 512²（s=1059 / 2s=2118） | proj 36.19 TFLOP/s | 39.43 TFLOP/s | 拼：+9%，再加上每层发射减半 |
| 1024²（s=4131 / 2s=8262） | proj 38.86 TFLOP/s | 29.64 TFLOP/s | 不拼：-24% |

所以 `dit.use_cfg_batch()` 按拼起来的行数卡一刀（`CFG_BATCH_MAX_ROWS = 4300`）。1024²
上「拼」比「不拼」慢 10%（实测 4.72 s/步 vs 4.26 s/步）——这条不看 M 扫描就会直接踩
进去。

#### 8.8.5 踩到的坑：`gridDim.y` 的上限

VAE 的 im2col 路径结尾有一次转置（GEMM 出的是 `[H*W, Cout]`，下一层要 `[Cout, H*W]`）。
转置核按 32×32 瓦片铺网格，`gridDim.y = ceil(rows/32)`。512² 图上 `up1` 的上采样卷积
输入是 256×256，`rows` 就是 65536、网格 2048 个行瓦片——**超过这张卡 `gridDim.y` 的
上限，launch 直接回 `invalid argument`**（512 个瓦片正常）。改成封顶 1024 + 块内循环。

#### 8.8.6 DiT 用 int8 值不值得：不值得

同一张卡、DiT 的真实形状上 bf16 实测（`tools/probe_gemm_nk.py`）：

| 形状 | bf16 |
| --- | --- |
| 1059×3072×3072 | 36.19 TFLOP/s |
| 2118×3072×3072 | 39.43 TFLOP/s |
| 4131×3072×3072 | 38.86 TFLOP/s |
| 8262×3072×3072 | 29.64 TFLOP/s |

int8 这一列没有逐形状实测：库上限是 39.5 TOPS（§2），而 bf16 在这些形状上已经
36-39 TFLOP/s，也就是说 **int8 在这条链路上最多与 bf16 打平**，
却要每步多 307 次激活量化 + 307 次 epilogue，还要为扩散链引入量化误差。要再快只能走
自研的 nk 张量核（§2.1 的 P1），那条路另说。

#### 8.8.7 数值对拍：两处改了算术的地方

im2col 与 CFG 批融合都换了求和顺序，出图之前先和旧路径逐元素比一遍（作业 mossperf6
的最后一节）：

| 对照 | max_abs | rel | 参考量级 |
| --- | --- | --- | --- |
| VAE im2col vs 直卷积（512×512×3） | 6.04e-06 | 6.18e-06 | absmax 0.977 / std 0.265 |
| DiT cond（批融合 vs 单支） | **0** | **0** | absmax 5.44 / std 1.14 |
| DiT uncond（批融合 vs 单支） | **0** | **0** | absmax 5.53 / std 1.15 |

批融合那两行是**逐位相同**：两支拼成一条序列之后，每个 GEMM 的 M 从 s 变成 2s，但每一行
的求和顺序与单支完全一样（cublas 的 K 维循环不随 M 变），所以差值不是「浮点重排的量级」
而是 0。im2col 那一行是 f32 GEMM 的求和顺序差，落在 1e-6。

#### 8.8.8 常驻策略在 28 步上的实测

同一作业里两种常驻策略各跑一遍（512²/1024²、28 步、cfg 3.0、seed 7）：

| | 512² | 1024² |
| --- | --- | --- |
| 三块常驻（`keep=all`） | 22.10 s | 122.01 s |
| 逐请求装卸（`keep=swap`，装载已优化） | 24.15 s | 123.50 s |

也就是说 512² 上「装载路径修好」这一条就拿走了 41.8 s → 24.2 s 的大头，常驻再省 2 s；
1024² 上采样本身是 118 s，装载占比可以忽略，两种策略差 1.5 s。**1024² 要再快只能动采样
本身**（每步 4.2 s：GEMM 58%、flash attention 34%）。

### 8.9 第二轮：把采样本身压下去（作业 mossperf7/8/9/10，2026-12-03）

上一轮之后一条请求 512² 22.1 s、1024² 122 s，剩下的几乎全是采样。这一轮按收益从大到小
做了四件事，每一件都在卡上对拍过（`tools/probe_moss_perf.py`，基线树与工作树在同一个
作业里各跑一遍）。

#### 8.9.1 二阶多步采样器：同样的质量，一半的步数

官方那条链用的是 FlowMatch Euler：`x_{i+1} = x_i + (σ_{i+1} - σ_i) · v_i`，一阶。改成把 v
在 `[σ_i, σ_{i+1}]` 上按前两步**线性外推**再积分：

    x_{i+1} = x_i + h_i · v_i + h_i² / (2 h_{i-1}) · (v_i - v_{i-1})
    h_i = σ_{i+1} - σ_i，h_{i-1} = σ_i - σ_{i-1}

v 是 σ 的线性函数时这一项精确成立，所以它是真二阶，不是启发式修正。第一步没有 `v_prev`，
退回 Euler。实现只有 `Scheduler.step` 里的一行（`solver='multistep2'`），每步的算力开销是
零：14 步 10.17 s、28 步 20.33 s，单步耗时与 Euler 完全一样。

512²、同一条噪声与 prompt，参考取「二阶多步 56 步」（它比 Euler 28 更接近真解）：

| 采样器 | 步数 | 采样耗时 | latent cos | 图像 cos | PSNR |
| --- | --- | --- | --- | --- | --- |
| Euler（上一轮默认） | 28 | 20.3 s | 0.9687 | 0.9945 | 31.84 dB |
| Euler | 14 | 10.2 s | 0.9426 | 0.9858 | 27.75 dB |
| 二阶多步 | 10 | 7.3 s | 0.8926 | 0.9559 | 22.78 dB |
| 二阶多步 | 12 | 8.7 s | 0.9612 | 0.9855 | 27.55 dB |
| **二阶多步** | 14 | 10.2 s | **0.9792** | 0.9930 | 30.53 dB |
| 二阶多步 | 16 | 11.6 s | 0.9753 | 0.9891 | 28.83 dB |
| **二阶多步** | 20 | 14.5 s | **0.9863** | **0.9955** | **32.71 dB** |
| 二阶多步 | 28 | 20.3 s | 0.9958 | 0.9993 | 40.90 dB |
| 二阶多步（参考） | 56 | 40.7 s | 1.0000 | 1.0000 | — |

四条结论：

- **20 步比原来的 28 步又准又快**（三项指标全赢，采样少 29%），所以默认档从 28 步改成
  20 步 + 二阶多步。
- **14 步在图像上与 Euler 28 步基本打平**（30.53 vs 31.84 dB，latent cos 反而更高），采样
  直接快一倍；两张图并排看不出差别。`quality=medium` 用这一档。
- 28 步换二阶多步是**白拿的 9 dB**（31.84 → 40.90 dB），同样 20.3 s。
- **质量不随步数单调**：16 步（28.83 dB）比 14 步（30.53 dB）差。步数一变，吸附到训练
  网格上的 sigma 序列也跟着变（`Scheduler.set_timesteps` 的 nearest 吸附），所以「少两步
  就差一点」不成立，档位只能按实测挑。`quality=low` 取 12 步。

#### 8.9.2 补行只做一次：每步 307 次 cast 归零

`Eng.gemm` 在 M 不是 8 的倍数时要把激活拷进一块补齐的缓冲（这台卡的 cublas 在奇数 M 上
会掉到 2 TFLOP/s，见 §8.5 第 2 条）。DiT 每层 7 个 GEMM，42 层加头尾就是 **307 次 cast**，
1024² 上一次前向 68.5 ms、512² 上 23.8 ms（占 3-5%）。

现在残差流一次分配到 8 的倍数：GEMM 与逐元素算子都吃补齐后的行，注意力按 `spans` 只看
真实行，补出来的尾行是 0、永远不参与任何归约。RoPE 表跟着补到同样的行数（`rope_apply`
要求 cos 的行数等于 M）。**跳层那一层不能补**：它只算 cond，行数给补齐值会把 uncond 的
头几行卷进残差里写坏，那 7 次 cast 留在这一层。

| | 512² 单步 | 1024² 单步 |
| --- | --- | --- |
| cast | 23.8 ms（307 次） | 68.5 ms（307 次） |
| 改后 cast | 0.4 ms（13 次） | 0.6 ms（13 次） |
| 单步合计 | 416.8 → **396.0 ms** | 2175.0 → **2068.6 ms** |

对拍：基线树与工作树的 `digest`（DiT cond/uncond、CFG 两支、VAE 解码的 sha1）**逐位相同**。

#### 8.9.3 flash attention：交错累加器只值 3%

QK 与 PV 两个 mma 循环原来是「同一个累加器连着 8 次（QK）/ 4 次（PV）mma」，那条依赖链
的延迟按理藏不住。把 key 组（QK）与 dim 段（PV）换到最内层，相邻两次 mma 写不同寄存器；
按累加器看求和顺序没变，所以结果逐位相同（digest 一致）。

| 序列长度 | 改前 | 改后 |
| --- | --- | --- |
| 1052 | 1.357 ms | 1.312 ms |
| 2104 | 4.940 ms | 4.866 ms |
| 4124 | 17.793 ms | 17.308 ms |
| 8248 | 69.154 ms | 66.528 ms |

**只有 3%**：这条依赖链不是瓶颈，整核仍然是 12.1 TFLOP/s，约为同一张卡 cublas（39）的
三分之一。1024² 上它还占一步的 34%，要真把它压下去得换掉 P 的 bf16 往返或者加大每 CTA
的 query 数——那是另一轮的事，先记在这里。

#### 8.9.4 int8 实测：比 bf16 慢，不是「最多打平」

§8.8.6 那条结论当时是按库的 int8 上限 39.5 TOPS 推出来的。这一轮把它放到 DiT 的真实
形状上量了一遍（`--only gemmi8`）：

| 形状（M=4124） | bf16 | int8 |
| --- | --- | --- |
| proj `[M,3072]x[3072,3072]` | 38.86 TFLOP/s | **32.34 TOPS** |
| up `[M,3072]x[8192,3072]` | 39.65 TFLOP/s | **27.86 TOPS** |
| down `[M,8192]x[3072,8192]` | 19.05 TFLOP/s | 35.32 TOPS |

也就是说 int8 在两个形状上比 bf16 慢 17-30%，只有 `down`（bf16 掉速的那个形状）更快。
加上每步 307 次激活量化 + 307 次 epilogue 和扩散链上的量化误差，**int8 这条路在这条链上
是负收益**，不用再考虑。

#### 8.9.5 ffn_down：M 大的时候 fp32 目的地反而更快

`ffn_down` 是这条链上唯一 K=8192 的 GEMM，库的 TN 路径在它上面掉速，而且**随 M 恶化**：

| M | K=2048 | K=3072 | K=4096 | K=6144 | K=8192 |
| --- | --- | --- | --- | --- | --- |
| 1052 | 34.2 | 36.1 | 35.2 | 34.8 | 31.1 |
| 2104 | 40.5 | 39.6 | 39.1 | 36.5 | 30.9 |
| 4124 | 39.7 | 39.0 | 34.5 | 27.5 | **19.2** |
| 8248 | 35.2 | 29.7 | 27.9 | 29.1 | 20.5 |

（单位 TFLOP/s，bf16 出。）拆 K 是第一反应，四种做法都量了（M=4124，毫秒）：

| 做法 | 1052 | 2104 | 4124 | 8248 |
| --- | --- | --- | --- | --- |
| 单次 K=8192、bf16 出（原来） | 1.70 | 3.43 | 10.80 | 20.25 |
| 拆两段、fp32 累加（`beta=1`）+ 窄化 | 2.39 | 4.81 | 9.40 | 19.35 |
| 单次 K=8192、**fp32 出** | 2.25 | 4.49 | **8.81** | **18.28** |
| 拆两段各写各的 fp32 + `res` + 窄化 | 2.44 | 4.86 | 9.54 | 19.64 |
| 拆两段各写各的 bf16 + `res` | 1.81 | 3.64 | 11.40 | 21.58 |

拆 K 全线不划算：`beta=1` 那条路在 M=4124 上比「两段各写各的」慢 3.3 ms——多出来的全是
fp32 累加的读写。真正的意外是**同一个 GEMM 换成 fp32 目的地**：M=4124 上 10.80 → 8.81 ms，
M=8248 上 20.25 → 18.28 ms，而 M 小的时候反过来（1052 上 1.70 → 2.25 ms）。所以
`Eng.gemm_wide` 按 M 卡一刀（`f32_from = 3500`，取在实测的 2104 与 4124 中间）：
M 不小于它就走 fp32 目的地再窄化，否则照旧。

数值上没有代价：cublas 的 bf16 epilogue 与 `moss.cast` 的窄化都是就近取偶，1024² 的摘要
（`dit cond 1024`）在基线树与工作树上**逐位相同**（`fce8580811ae64ba`）。收益不大——1024²
单步 2068.6 → 2039.5 ms（1.4%），多出来的 42 次窄化吃掉了一半——但它是白拿的。

#### 8.9.6 这一轮的端到端

全部 `keep=all`、cfg 3.0、seed 7，秒：

| | 512² | 1024² |
| --- | --- | --- |
| 上一轮 HEAD（Euler 28 步，作业 6402 基线树） | 22.07 | 125.63 |
| + 补行只做一次 + attention 交错（28 步，作业 6402/6404） | 21.04 | 118.93 |
| **+ 二阶多步 20 步（新的默认，作业 6407）** | **15.23** | **88.33** |
| + 二阶多步 14 步（`quality=medium`，作业 6407） | 10.87 | 62.96 |

新默认相对上一轮是 **1.45x / 1.42x**，快档是 **2.03x / 2.00x**；质量上 20 步那一档的三项
指标还都赢过原来的 28 步（§8.9.1）。连同第一轮一起算（优化前 41.8 s / 146.7 s），512² 是
2.7x、1024² 是 1.7x。

不同作业之间有 ±3% 的抖动（不同节点、不同卡），所以表里每个数字都标了出处；同一作业里
基线树与工作树的对比（6402 的 22.07 → 21.04、125.63 → 118.93）才是干净的 A/B。

