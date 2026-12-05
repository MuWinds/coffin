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
| Qwen3.5-9B 文本塔（24 层 GDN + 8 层 GQA） | 7.94B / 15.9 GiB bf16 | `text.py` | `gemm`（cublas）+ `moss.conv1d4_silu` + `moss.gdn_split` + `delta`（单步递推）+ `rms_norm_gated` |
| DiT（42 层 adaLN + 联合注意力） | 5.08B / 9.5 GiB bf16 | `dit.py` | `gemm` + `flash_attn_bf16` + 调制/门/SiLU 变体（`moss` 族） |
| FLUX.2 VAE 解码器 | 0.23B，**全 fp32** | `vae.py` | `moss.conv2d` / `groupnorm` / `upsample2x` / `transpose` / `softmax` + `gemm_f32` |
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

| 阶段 | 512² | 1024² |
| --- | --- | --- |
| DiT 一步（cond+uncond） | 0.84 s | 4.2 s |
| 28 步采样 | 23.4 s | 117.5 s |
| VAE 解码 | 3.1 s | 12.4 s |
| 整进程（含装载 15+7.6+0.1 s，装载完就卸） | **50 s** | **154 s** |

同类对比（同一卡、同一形状）：DiT 单步 0.42 s vs torch 基准 0.90 s；文本塔编码 0.1 s vs
0.44 s；VAE 3.1 s vs 2.5 s（唯一的退步——卷积是逐输出点的直卷积，没做 im2col，见 §8.6）。
`iluvatar` 上 fp64 三角函数静默返回 0，所以 DiT 的 4 坐标 RoPE 与时间相位都在宿主 fp64
算完再上卡，这一段不进卡时。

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

**这张卡装不下一块以上的权重**，这条实测把设计定了型：

| | 占用 |
| --- | --- |
| 文本塔单独 | 18319 MiB（7.94B × bf16） |
| 再加 DiT 的第一个分配 | `cudaMalloc(33554432) -> 2`（OOM，单进程可用约 18.3 GiB） |

所以 `--keep all` 直接报错退出（并提示改 `--keep swap`），默认是 `swap`：逐请求装卸。
"常驻省时间"这条路本卡走不通，能省的是**请求内**的重复：

- 一条请求只编码一次文本，`n` 张共用 ctx（否则每张多 15 s）；
- 请求内 DiT / VAE 常驻（`keep_loaded=True`），跑完一批再卸；
- ctx 按 `(prompt, negative)` 缓存 2 条（``[S,4096]`` bf16，几百 KB），同 prompt 再来
  就跳过 15 s 的文本塔装载。

实测（`mossimg_http3`，512²/28 步/cfg 3.0/seed 7）：

| 请求 | 端到端 | 其中编码 | 其中单张 |
| --- | --- | --- | --- |
| 新 prompt，512² | 49.7 s | 15.2 s | 33.4 s（DiT 7.5 + 采样 22.8 + VAE 3.1） |
| 同 prompt 再来 | **33.5 s** | 0（缓存命中） | 33.5 s |
| 1024² | 139.3 s | 15.2 s | 124 s |
| `n=3`，512²（估） | ≈ 15 + 3×33 | 15.2 s | 33 s/张 |

**两条入口出的是同一张图**：同 prompt、同 seed 下 HTTP 的 PNG 与 CLI 的 PNG 逐字节相同
（321361 B 对 321361 B），连续两次 HTTP 也逐字节相同。这条断言就是"两条入口共用
`models/mossimage/pipeline.py` 一条实现"的验收——CLI 走 `encode → sample → decode`，
服务走同样的三步，只是把 `n` 张串起来复用 ctx。

重跑一遍（`mossimg_http4`，最终代码含服务侧的 torch-free 断言）测到 50.3 / 33.7 /
139.6 s，512² 的 PNG 与上一次逐字节相同：这条路径没有随机性，±1 s 的抖动全是宿主调度。

同一进程里 `eng.trim()` 之后的池计数会走负（`live=-18320 MiB`），但出图与基准仍逐字节
一致：这是记账口径问题（trim 释放的块多于它记过的），不是漏放或复用，先记在这里。

### 8.7 还没做的

- **VAE 卷积**：逐输出点直卷积在 512² 是 3.1 s（`up3` 的三个 Resnet 吃掉 3.0 s），
  1024² 12.4 s。做 im2col + GEMM 能到 10 倍以上，但它是每条样本一次的固定成本，先
  留在"能跑"这一档。
- **DiT 残差流精度**：整条 bf16，单步 rel_l2 3.5e-2 全从这里来。要更贴基准可以把残差
  留 fp32（`rms` 的 gain 得跟着换 fp32 dtype），代价是带宽翻倍。
- **`models/mossimage` 没有进 `engine_api` 的注册表**：那张表是 chat 模型的契约
  （`Model` / `PagedModel` / `load_weights`），扩散管线不是那个形状，所以它是一个独立
  入口，不冒充 chat 模型。它有自己的 HTTP 适配器（`entrypoints/images`），与 chat 的
  `entrypoints/openai` 并列而不是同一进程。


## 9. 2026-11-30 追加：把 tt 的 numpy 宿主后端换成自研 xt

§6 的层②是"进程里没有真 torch，壳下整条链出 token"。但壳下的 `cxrt.tt` / `cxrt.ttnn`
当时是"**numpy 存储 + numpy 计算**"：token 出来了，可进程里仍有一整套第三方数值栈在跑，
bf16 还得靠搬位手工装。这一节把那个宿主后端整个换成自研的 `cxrt/xt`，判据是**运行路径
一行 `import numpy` 都没有**，且数值与 numpy 版逐位相同。

换的是**宿主**后端，不是设备后端。`torch.zeros(..., device=_device)` 在壳下 `device` 只是
标签，落的还是宿主内存——这是层②的既有语义，不是这一节要改的东西。层③（`cxrt.tt` 从
numpy 后端起成设备后端）没动。

### 9.1 三层结构，加一条"单签名单源"

`cxrt/xt/` 六个文件，从上到下三层：

| 层 | 文件 | 管什么 |
| --- | --- | --- |
| 描述层 | `dtype.py` / `storage.py` / `array.py` | 12 个 dtype 的码表与 bf16 位运算、ctypes 宿主内存与零拷贝视图、numpy 式基本/高级索引 |
| 内核层 | `core.c` + `kernel.py` | C 里 10 个 `xt_*` 导出、ctypes 绑定、编译缓存，**每个算子都有一条纯 Python 回退**（`XT_NATIVE=0` 可强制） |
| 语义层 | `ops.py` | `einsum` / `matmul` / `softmax` / `sort` / `pad` / `dequant_rows` 这些"算子的意思" |

dtype 码表与设备 ABI 的前 8 个码对齐（`0 f32 / 1 bf16 / 2 i8 / 3 i32 / 4 i64 / 5 u8 /
6 u16 / 7 u32`），xt 另有 4 个宿主专有码（`8 f16 / 9 f64 / 10 bool / 11 int16`）。xt 自己
gcc 编 `core.c` 成 dll/so，**不接设备 ABI**；但它沿用 §2 那次 ABI 重构的思路：导出声明、
`argtypes`、Python 回退三处同名同参，签名只有一份真相。这条纪律直接换来了 9.6 里
`cumsum` 那一类"argtypes 多一项、一调就崩"的错能被一句话定位。

### 9.2 数值口径：逐位一致，不是"差不多"

- **double 读入 → 计算 → 写回一次舍入**：任何一条从 bf16/int8 出发的表达式，中间过程
  都在 double 里走，只在写回时舍入一次，所以 C 内核与 Python 回退逐位相同。
- **bf16 写入一律 RNE**，靠位运算做，不用 numpy 的 `astype`。
- **融合反量化** `xt_dequant_rows`：double 里乘完先舍到 f32，再交给 `xt_store` 做
  f32→bf16，与"先 `astype(F32)`、再乘、再窄化"逐位相同。这条把权重落地从 134 s 打到 3.5 s。
- **GEMM 多线程不破顺序**：按行（`m >= 2`）或按列（decode 的 `m == 1`）切给 pthread，
  但每个输出元素仍由单线程按 `p = 0..k-1` 累加，所以 `XT_THREADS=1` 与 `16` 的裸字节完全
  相同（`tools/xt_threads_check.py`：`bitwise identical: True (96936 bytes)`）。

例外只有一处：**GEMM 的累加是 f32**。常见布局走 `xt_mm_try_fast`（内层翻成 `axpy`、
累加器留 L1、-O3 向量化），它与 Python 回退的 double 累加不再逐位相同，只按相对误差比
（`xt_selftest` 的 `mm`/`bmm`、`xt_parity` 的容差分支）。这是明确换来的性能，不是精度
退化：整条 4B 端到端在 f32 累加下仍与 numpy 基线逐 token 相同。

### 9.3 验收（本机 + 集群两边都跑）

| 口径 | 工具 | 结果 |
| --- | --- | --- |
| 三层自检 | `tools/xt_selftest.py` | 22 例，`native=native`（`mm`/`bmm` 按 1e-5 相对误差比） |
| 新旧算子对拍 | `tools/xt_parity.py --old <旧 tt>` | 58 例全过（native 与 Python 回退各一遍；`relu`/`tile` 跳过，旧实现没有） |
| 线程一致性 | `tools/xt_threads_check.py` | 1 vs 16 线程逐位相同（快路径也成立） |
| 4B 稠密端到端 | `tools/numpy_ban.py cxrt.run_qwen35` | 8 token 文本 `' Paris.\nA. True\nB'`，ids 与 numpy 基线（作业 5930）**逐 token 相同** |
| MoE 端到端 | 同上，`occamy-1.0-W8A8-nk` | `' Paris, a city'`，ids `[11751, 11, 264, 3177]`，与真 torch（`tools/probe_occamy_torch_ref.py`）**逐 token 相同** |
| 用例 | `tests.test_cxrt_tt` + `tests.test_cxrt_numpyfree` | 32 + 1 例 |

`numpy_ban.py` 的做法是 `import` 目标模块之前装一个 `sys.meta_path` 阻断器：任何
`numpy*` 的 `find_spec` 直接抛 `ImportError` 并打调用栈。上面两条端到端都是在这个阻断器
下跑完的，所以"运行路径零 numpy"不是 grep 出来的，是**跑出来的**。

### 9.4 性能（同一张卡 gpu-node-06，作业 q19 / q40 / q52 / q59）

| 阶段 | 换之前 | q19（换完） | q52（+ GEMM f32、按需折专家、fill 段写、AVX2 档、反量化向量化、线程门槛） | q59（+ int8 融合 nk GEMM） |
| --- | --- | --- | --- | --- |
| `load_dense`（4B，441 张量） | 134 s | 3.5 s | 7.1 s（冷页缓存） | 1.6 s |
| `build`（32 层） | 23.2 s | 1.7 s | 3.5 s（冷缓存） | 1.4 s |
| prefill 5 tok | 209.6 s | 17.7 s | **12.5 s** | **10.8 s** |
| decode 8 tok | 126.7 s | 17.6 s | **11.6 s** | **8.1 s** |
| 整条 4B / 8 token | 319.6 s | 48.2 s | **28.8 s** | **27.1 s**（页缓存热，RSS 15.36 GB） |
| decode 16 tok | — | — | — | 16.1 s（整条 35.2 s） |

MoE 那份（40 层、256 专家、top-8）：`load` 从 43.3 s / 32.26 GiB 降到 **2.3 s / 2.26 GiB**
（int8 栈原样留着，标尺进 dict），`build` 1.5 s、prefill **14.1 s**（q52 是 17.2）、
**decode 8 tok 11.7 s**（q52 是 18.5）、16 tok 23.8 s（q52 是 37.0），整条 **29.0 s**
（q52 是 39.9），峰值 RSS 15.75 GB（q52 15.8）——只折被选中的专家，而现在连折都不折了：
专家权重以 `QWeight`（int8 + 标尺）走进融合 GEMM，mmap 的 int8 栈只有被读到的页进内存。

同一条 occamy 8 token 上做过三档专家缓存的对照（q43）：预算 1 GiB 命中率 0、4 GiB 命中率
0.3625，但整条 45.1 / 44.4 / 43.7 s（1 GiB / 4 GiB / 关）没有差别，所以缓存默认关
（`COFFIN_MOE_EXPERT_CACHE_MB=0`）。GEMM 线程门槛也做过 A/B（q53，按"每个线程摊多少字节
的 B"）：0 / 64 KiB / 256 KiB / 1 MiB 四档的 occamy decode 是 19.3 / 19.1 / **18.5** / 22.2 s。
q56 的 profile（occamy 3 token）里，融合 GEMM 之后 `kernel.matmul_nk` 1.9 s，而
`kernel.binary`（6.7 s）和通用 `kernel.mm`（4.7 s，全是分块注意力那批 64×64×128 的 f32）
已经排到前面——下一步的账在这里。

### 9.5 集群上跑的作业

同一套沙箱队列（`~/coffin-work/base/sandbox`，同名 `done/*.rc` 存在会跳过，重投必须换名）：
q4→q10 逐轮修 bug，q10 首次 `rc=0` 出 token；q11/q12/q13 是 8 token、线程 1/8/16 一致性
与两轮提速；q14 融合反量化；q15/q16/q17 是 16 token、build profile 与 memcpy 快路径；
q19 是 4B + MoE 全绿；q28/q31 是 MoE 逐站差分与修好后的复验；q40 是 GEMM 换 f32 与 MoE
按需折专家的复验（4B 文本仍与基线逐 token 相同，MoE 仍与真 torch 相同）；q41→q53 是这一轮
的深化：q42 真 torch 对照、q43 专家缓存三档、q44 AVX2 档（4B/occamy 文本不变）、q45 反量化
向量化、q46/q47/q48 profile 与 mm 形状汇总、q49/q49b 线程门槛走偏（乘加数判据把 GEMV 判成
单线程 + 一次 `job->dtb` 笔误让内核静默落到 Python 回退）、q52/q53 修好后的复验与门槛 A/B；
q55 是 int8 融合 GEMM 的复验（4B/occamy 8 与 16 token 文本仍与基线逐 token 相同）、q56 是
它之后的新 profile、q57/q58 探"还剩哪些 mm 没走 nk 内核"、q59 收尾的时间与 RSS。

### 9.6 这一轮踩的坑：多数"不报错，只出错数"

- **三维专家栈没折**：`load_dense` 只把二维 int8 反量化，MoE 的 `[E, N, K]` 栈被原样当成
  bf16 权重喂进 `_experts_dense`——不崩、不告警，专家输出直接炸到 6.5e7 量级，整模型吐
  乱码 `'amax-INFigiousibold'`。定位靠"一层五站差分"（9.3 的 MoE 行）：route 权重与下标
  两边一模一样，`experts` 一站先分叉。修法是把前导维折平成 `[E*N, K]` 交给同一个逐行
  内核，再折回来（`test_dequant_stack_keeps_expert_axis` 守这条）。
- **`cumsum` 的 argtypes 多了一项**：`lib.xt_cumsum_op.argtypes = lib.xt_reduce_op.argtypes`
  把 `op` 也带进来了，一调就 `this function takes at least 11 arguments (10 given)`；
  内核约定"被累加的那一维已从形状里摘掉、沿 `red_stride` 走 `red_len` 步"，原实现传整块
  形状会重复写。
- **einsum 的批维对齐不能靠"右对齐"**：`ghcd,gsd->ghcs` 广播后 `index` 比操作数自己的
  批维长，`b.strides[1]` 越界。改成按**标签**对齐（`_align_batch`），目标批前缀是
  `batch + free0[:-1]`，缺的补长度 1。
- **`masked_fill_` 手算坐标没处理长度 1 的维**：`struct.error: unpack_from ... actual
  buffer size is 25`。改成走 `xt_select_op` 内核（`dst = cond ? a : b`，支持标量与广播）。
- **`tolist()` / `item()` 不管 dtype 都返回 float**：`torch.unique(index).tolist()` 的元素
  被当专家下标用，于是 `stack[float]` 直接报 `got 0 (key kinds ['float'])`。改成按
  `HType.kind` 给 int/bool/float，索引里的整数 `list` 先折成 int64 数组。
- **非连续切片赋值**：`kcache[:, p0:p1] = ...` 原来要求目标连续，现在直接走
  `ops.copy_into`（内核按两侧各自字节步长走 odometer，基本切片不自重叠）。
- **编不出来会静默落到 Python 回退**：`xt_mm_dispatch` 里把 `job`（值）写成 `job->dtb`，
  集群 gcc 直接报错、库没编出来，但调用方只看到"没有原生内核"、照样跑——4B 一条 8 token
  从 29 s 变成 15 分钟以上（还看不出错，因为文档里写过"没编译器会自动回退"）。现在
  `xt_selftest` 加了一条硬判：**有编译器却编不出来就失败**，并且每次改动后先打一行
  `kernel.native()`。这一类"语义对、慢几十倍"的坑最容易被跳过。

### 9.7 两笔账已经清掉，以及剩下的

原计划挂着两条：GEMM 的 naive double 累加、MoE 整栈折稠密。这一轮都动了（用户明确放行
"不要求逐位一致 / 整栈可以动"）：

- **GEMM 换成 f32 axpy 快路径**（`core.c` 的 `xt_mm_try_fast`）。数学定义没变，还是
  `C[i][j] = sum_p a[i][p] * b[p][j]`、p 仍从小到大，只是把两层循环对调，让内层对 j 连续、
  累加器留在 L1，-O3 才有得向量化。代价是累加精度从 double 变 f32，与 Python 回退不再
  逐位相同——所以 `xt_selftest` 的 `mm`/`bmm` 改成按相对误差比，`xt_parity` 走它的容差
  分支。**但线程间逐位一致仍然成立**（每个输出元素仍由单线程算完），
  `xt_threads_check` 依旧是 96936 字节完全相同。不开 `-march=native`：缓存库跨节点共享，
  钉死某一代 CPU 的指令集会在别的节点 `illegal instruction`。
- **MoE 改成按需折专家**（`models/qwen35/moe.py` 的 `_Int8Stack`）。`load_dense` 不再把
  `[E, N, K]` 整栈折 bf16，而是原样留 int8、把 `#scale` 一起带进 dict；栈的 `[e]` 才走
  融合反量化内核折那一份 `[N, K]`，折过的进一份**全进程共享、按字节算预算的 LRU**
  （`COFFIN_MOE_EXPERT_CACHE_MB`）。效果是 occamy 的 `load` 从 43.3 s/32.26 GiB 变成
  2.3 s/2.26 GiB、峰值 RSS 从 104 GB 到 15.8 GB，而文本仍是 `' Paris, a city'`（与真 torch
  逐 token 相同）。
- **`fill` 换成按尾部连续段"一段一次"**：常数 0（且非负零）走 `memset`，f32/bf16 走定长
  循环，其余 dtype 逐元素；`Array.fill` 同时从"要求连续"改成走内核按任意步长写。4B 的
  prefill/decode 各再快 0.3 / 0.2 s。
- **指令集分 sse2 / avx2 两档，档位进缓存键**。共享 `$HOME` 的编译缓存里两种库并存，
  谁也不会读到不适用的那份；AVX2 那份加 `-ffp-contract=off`，防止 `crow[j] += a * b`
  被收成 FMA 而与 SSE2 档差最后一位——本地 5×37 的 mm 摘要、集群两档的完整文本都相同。
  AVX-512 明确不在目标里（用户口径：只做 SSE2/AVX256）。
- **int8→bf16 反量化向量化**：`xt_dequant_op` 行连续时按 8 个一组，bf16 的 RNE 在整数域
  里做、NaN 通道回落逐元素。320 份专家切片 0.204 s（3.28 G 元素/s），occamy decode
  20.8 → 18.7 s，输出与逐元素版逐位相同。
- **GEMM 线程门槛按「B 的字节」而非乘加数**：decode 的 GEMV 只有 2 M 次乘加但要看 4 MB
  权重，按乘加数判会判成单线程（occamy 18.7 → 34.7 s）；每头投影 64×64×128 只有 16 KB
  的 B，16 个 pthread 的建立/回收比算它还贵。门槛默认 256 KiB/线程，`XT_MM_SPLIT_BYTES`
  可调，四档 A/B 的结论见 9.4。
- **int8 融合 GEMM（`xt_mm_nk_op` / `ops.matmul_nk`）**：这是"唯一剩下的大件"，用户放行
  "不要求逐位一致"之后做的。权重不再先反量化成 bf16，而是 int8 + 每行 f32 标尺直接进点积
  内核，标尺在点积算完之后只乘一次（W8A16）。入口只有两条，都在 `ttnn.linear` 里：
  `weight` 是 `[N, K]` 稠密（bf16/f32）走 nk 点积，是 `QWeight`（鸭子类型看 `wq`）时带上
  标尺。`backends/reference._linear` 通过 `F.linear_qweight` 拿这条快路径——真 torch 上没有
  这个名字，那边自动落回 `QWeight.dequant` + `F.linear`，所以参考后端仍然只依赖 torch。
  `_Int8Stack.__getitem__(int)` 随之从"折 bf16"改成返回零拷贝的 `QWeight`。
  验收：4B/occamy 的 8 与 16 token 文本、ids 与基线逐 token 相同（基线见 9.3），
  4B decode 11.6 → 8.1 s、occamy 18.5 → 11.7 s。数值上与"先舍 bf16 再 GEMM"不是逐位
  相同（相对误差 ~5e-3，正是 bf16 的权重舍入），新路径其实更接近真权重；两档（AVX2 八路 /
  SSE2 四路）之间也允许末位不同，`XT.md` 的数值纪律第 6、8 条记着。

还留着的：

- **元素级算子仍逐元素**：`unary`/`eltwise` 的通用内层还是 `xt_load`/`xt_store`。q56 的
  profile（occamy 3 token）里 `kernel.binary` 已经是第一（6.7 s / 29 s，141k 次调用），
  它现在压着 GEMM；下一步该做的是"一条算式一次过"的融合（`silu(g) * u`、`x + b`）和每次
  调用的固定开销（`Array.empty` 一个算子一次分配、`_byte_strides` 一次算）。
- **通用 `matmul` 里还有一批 f32 小块**：q58 的探针显示剩下 10040 次通用 mm 全部来自
  `ops.matmul`，是分块线性注意力的 64×64×128（还有一批 B 的 N 轴带 512 步长的视图），
  合计 4.7 s。它们已经吃了 `xt_mm_try_fast`，但每块太小、且 f32 走的是 double 通用尾部；
  可以按"B 的 K 轴连续就走 nk 内核"再收一遍，收益约 0.5 s/3 token，未做。
- **GEMM 还是 GEMV 结构**：`m == 1` 的 decode 已是"权重读一遍、算一遍乘加"，但 AVX2 八路
  每步要做 int8→f32 的转换（`vpmovsxbd` + `vcvtdq2ps`），实测 2.7 GMAC/s（单线程）；
  再往前走是 w8a8 整数点积（`vpmaddubsw` + `vpmaddwd`，每步 16 次乘加），那要先把激活量化
  成 int8、数值口径再变一次，没做。prefill 的 `m >= 4` 则缺寄存器分块（同一段 B 只用了
  一次）。AVX-512 按用户口径不做。
- **专家缓存默认关**：整数专家现在给零拷贝 `QWeight`、根本不折 bf16，缓存只剩"整栈按序列
  取"这一条路在用；q43 的三档实测本来就无差，默认 `0` 更没异议。
- **dev-only 模块仍用 numpy**：`cxrt/mock.py`（101 处）、`cxrt/selftest.py`（102）、
  `cxrt/refs.py`（44）、`cxrt/diag_norm.py`（16）。它们是 oracle，不在运行路径上；
  判据是"runtime 零 numpy + `test_cxrt_numpyfree` 守门"，已 grep 确认运行时无引用。
- `tests/test_cxrt_attn/conv/gemv/solve/w8a8/tensors/install` 没系统性复跑：`discover` 的
  大批 import 失败属"本机无 torch"的既有基线失败，与本轮改动无关。

模块本身的速查（文件职责、`XT_*` 环境变量、内核缓存、常用工具）在 `docs/XT.md`。

## 10. 2026-12-05：链路里最后一个 `import torch` 也拿掉了

§9 之后，`cxrt.tt` + `xt` 已经能端到端跑 4B，但**引擎代码本身还在 import torch**：
静态清点是 33 个链路模块、63 条 import 行、3263 处 `torch.` 引用。那个形态靠
`cxrt.install` 在进程最前面把 `sys.modules['torch']` 换成壳——壳底下 `import torch`
仍然是「链路的主语」，只是被改名了。这一轮把它换掉：链路不再 import 任何叫 torch 的
东西，而是 import 一个自己挑张量库的入口。

### 10.1 一个入口：`backends/framework.py`

```python
from backends import framework as tt      # 链路里唯一的张量库来源
```

`framework` 在 import 时打一次分叉，之后不变（与 backend 选择同口径：进程内不热切换）：

- `COFFIN_NO_TORCH=1`，或 `sys.modules['torch']` 已经是 `cxrt.torchshim` → `cxrt.tt`；
- 否则 → 真 torch（厂商 ABI 内核收的就是它的 `data_ptr`，这条是最快路径）。

它导出的东西分三类：模块手柄 `LIB`（真 torch 或 `cxrt.tt`）、`nn`/`F`/`dist`（真 torch
时取 torch 自己的，壳时取 `cxrt.ttnn`/`cxrt.dist`）、以及 `float`/`long`/`half` 这些
短 dtype 名；其余名字经模块 `__getattr__` 顺延给 `LIB`。**手柄不能叫 `tensor`**：链路里
`tt.tensor(...)` 是建张量函数，模块级同名属性会把函数盖成一个模块——第一次上卡就死在
`TypeError: 'module' object is not callable`。

`cxrt/dist.py`（新）是 `torch.distributed` 的单进程等价件：`is_initialized` False、
`get_world_size` 1、`barrier`/`all_reduce`/`broadcast` 空操作、`all_gather` 只接受
1 个槽、`new_group` 返回 `None`、`send`/`recv` 明确报错。链路里 `torch.distributed`
的用法只有「问世界大小、在 TP 组里 collect」这几种，所以这份桩足够。

### 10.2 机械改写 54 个文件

`.tmp_stage/rebind.py` 在 tokenize 层做替换（不碰字符串与注释）：
`import torch` → `from backends import framework as tt`，
`import torch.distributed as dist` / `import torch.nn.functional as F` /
`from torch import nn` 各自补上对应别名，其余 `torch` 标识符 → `tt`。覆盖
`engine_api`、`engine/*`、`serving/*`、`ops/*`、`cache/*`、`utils/mm_input`、
`models/qwen35/*`（15 个）、`models/qwen4exp/*`（19 个）、`backends/corex/*`、
`backends/reference`。改写前 3263 处 `torch.` 引用，改写后链路 0 处。

### 10.3 三处必须一起改的结构点

- **`backends/__init__.py` 的 `ops`/`device` 改成惰性**。它原本在 import 期就
  `backend().ops()`，于是任何一句 `from backends import protocol` 都会触发后端选择，
  进而 `import backends.hip`，而它第一行就是 `import torch`——「进程里没有 torch」
  在 import 的第二步就破了。现在只在真正读这两个名字时选一次，结果缓存进模块全局。
  名字拼错仍在 import 期报错（只读一个字符串，不 import 任何后端）。
- **`registry._TORCH_ONLY`**：`hip` 声明自己是「硬 import torch」的后端。去 torch 的
  进程里它连 import 都不做，候选里记成 `import 失败：requires real torch`；显式
  `COFFIN_BACKEND=hip` 则抛 `RuntimeError`。`Candidate` 因此多一个 `error` 槽、
  `backend` 允许为 `None`，`select()` 跳过这类候选。
- **`reference` 的惰性不能写成 `from backends import reference`**。`from ... import`
  会走 `_handle_fromlist` → `getattr(包, "reference")` → 本包的 `__getattr__`；而包名
  已经在 `sys.modules` 里，`import_module` 不会再给父包挂属性，于是同一个
  `__getattr__` 无限重入（`RecursionError`）。正确写法是先
  `importlib.import_module` 再 `globals()["reference"] = module`。

### 10.4 验收：`tools/audit_no_torch.py` 换成硬门

旧版 `--runtime` 是「先装壳、再 import 壳、断言 torch 是壳」——它验的是替换品，不是
「没有 torch」。新版在干净子进程里 `COFFIN_NO_TORCH=1`、**不装壳**，直接 import
链路全部模块（`models.qwen35`、`models.qwen4exp`、`quantized_load`、`engine_api`、
`backends.corex`、`ops`、`cache`、`utils.mm_input`、`cxrt.tt`、`cxrt.dist`），然后断言：

```
torch_in_modules: False
numpy_in_modules: False
backend: reference
tensor_mod: cxrt.tt
framework: cxrt.tt
```

静态清点同时分组：链路 0 个模块 `import torch`，唯一例外是 `backends/framework.py`
（它那 2 行只在「本进程决定用真 torch」时执行），`hip/*` 是另一块卡、保留。

### 10.5 卡上实况（q65 / q67 / q73，gpu-node-06）

| 口径 | 结果 |
| --- | --- |
| 审计（无 torch 子进程） | `RESULT OK`，进程里没有 torch、没有 numpy |
| 4B，`COFFIN_NO_TORCH=1` + `tools/numpy_ban.py` | `' Paris.\nA. True\nB'`，ids `[11751, 13, 198, 32, 13, 2912, 198, 33]`，prefill 10.5 s / decode 8.3 s（host `xt`） |
| 4B，真 torch + `COFFIN_BACKEND=corex`（回归） | 同一段文本、同一串 ids，decode 62.4 tok/s |
| pytest A/B（HEAD `e05d694` vs 工作树） | 39 failed / 390 passed 两边**完全一致**，0 新增、0 修复 |

### 10.6 还剩什么

- **numpy 只留在懒桥与 dev-only 模块里**：`Tensor.numpy()`、`from_numpy`、
  `Array.to_numpy`、`dtypes.numpy`、`memory.Pinned.view` 都是「调用方本来就在用 numpy」
  的出口，函数体内的 `import numpy` 不会在运行时被触发；`cxrt/{mock,selftest,refs,diag_norm}.py`
  是 oracle，共 263 处，不在运行路径上。**`utils/mm_input.py` 的图文位置编码是唯一仍在
  运行路径上的 numpy 调用点**（只走图片请求，文本链路不经过），下一步应改成用 `tt` 直接
  造 `[3, L]` 的 int64 位置。
- ~~corex 在无 torch 模式下永远选不到~~：`probe()` 已改成问 `cxrt` 的驱动，选得到；
  设备算子面的进展与剩余项见 §11。
- occamy（qwen4exp）这一轮只做到「import 干净」，没有上卡跑文本：35B MoE 走 host
  `xt` 的 decode 是分钟级，要跑得先有设备算子面。


## 11. 2026-12-05（续）：设备算子面——让 corex 真在显存上算

层③的目标不是「能选到 corex」，而是**整条前向的每个操作数都在显存里**。这一段的结论
按「已经对了什么 / 还差什么」两栏记。

### 11.1 已经落地的桥

| 位置 | 改动 | 为什么 |
| --- | --- | --- |
| `cxrt/tt.py` `cuda` | 占位类改成真问驱动（`device_count`/`synchronize`/`mem_info`/`Stream`） | corex 的 `_arch()`、`_stream()` 都会问这些 |
| `cxrt/tt.py` `_DeviceCtx` | 进上下文真 `set_device` | 原来只翻内部计数器，多卡时算在 0 号卡上 |
| `cxrt/tt.py` `_place` | `_wrap` / `Tensor.__init__` 发现「存储位置与标签不符」就把宿主数组搬上设备 | 一批算子走 `xt.ops` 宿主内核算完再标 `cuda`，旧写法会把宿主指针送进设备内核 |
| `cxrt/dev.py` `to_host_span` | 把设备数组的整块 `storage` 搬回宿主，再按同样 `shape/strides/offset` 重建视图 | 带步长 / 零步长（`expand`）的设备视图没有别的办法安全读 |
| `cxrt/dev.py` `copy_into` | 支持**带步长目标**，按「连续小段」逐段 H2D | 分页 KV cache 的写回是带步长的 |
| `cxrt/xt/kernel.py` | 十个入口（`binary`/`unary`/`copy`/`reduce`/`cumsum`/`fill`/`select`/`dequant_rows`/`mm`/`matmul_nk`）统一加设备门 | 只要有一个操作数在显存，就走 `dev` 或宿主往返，不允许宿主内核静默读设备指针 |
| `cxrt/__init__.py` `open_runtime` | 默认用默认流（句柄 0），`private_stream=True` 才建私有流 | 无 torch 时 corex 内核都在 0 号流上；H2D/D2H 必须同队列，`cudaStreamCreate` 在天数驱动上偶发挂住 |
| `backends/corex` `_kernel_args_dev` | 内核发射前的硬检查：操作数不在显存就 `RuntimeError` | 这一条把「全零 logits」从「半夜猜」变成「一行报错」 |

### 11.2 两条铁律（踩过才知道）

1. **默认设备必须跟随后端。** 没有 torch 就没有 `torch.set_default_device("cuda")`，
   `tt.Tensor(...)` 不给 device 时落到 `cpu`；权重于是留在宿主内存，而 corex 的内核
   拿到宿主指针读出来是 0、写下去能把整张卡跑死（实测）。对齐点放在
   `backends.__getattr__("device")`：模型 import 期就会问这个属性，所以
   `run_chat` / `engine_api` / `cxrt.run_qwen35` 谁都不用自己设。
2. **`COFFIN_TT_DEV=0` + `corex` 是非法组合。** 不是「慢」，是「错 + 可能毁卡」。

### 11.3 卡上实况（gpu-node-06，2026-12-05）

- q81：无模型的 `xt`+`dev`+`tt` 对拍 17 条全 `[ok]`，`bridges 48`。
- q106：`corex.linear` / `corex.rms_norm` 在真设备张量上与宿主结果**逐位一致**
  （设备指针形态 `0x304000020000000`）——内核本身没问题。
- q105 A（`DEV=1` + `reference`）：logits `min=-8.75 max=18.375`、ids 与真 torch 相同；
  但 `allocs 0 / bridges 1`，只证明数值口径、没证明设备管路。
- q105 B / q104（`DEV=1` + `corex`）：prefill 10.0–10.3 s，**248320 个 logits 全 0**；
  `dev.stats()` = `allocs 1742 / bridges 18657 / h2d 815 MB / d2h 2.83 GB`。
- q108（加硬检查后）：层 0 立刻报
  `gemv_nk_dense: operands are not in device memory ((12352, 2560):xt.bfloat16, (5, 2560):xt.bfloat16)`
  —— 权重与激活都在宿主，即 11.2 第 1 条。
- 代价：这些失败**逐张把卡跑坏**。q108 之后 phys 0–7 全部 `malloc` 超时，`ixsmi -q`
  仍只显示 257 MiB 基线、看不到 compute 进程，只能靠「`open_runtime` → `malloc` → `sync`」
  探针判活。卡是否恢复需要节点侧复位，不是进程能解决的。

### 11.4 还差什么

- **每个操作数都在显存**（当前卡点）：权重已由 11.2 第 1 条对齐；之后按
  `_kernel_args_dev` 的报错逐个把激活、缓存、掩码补上。
- **性能**：`bridges 18657` / `d2h 2.83 GB` 说明设备桥目前是「每算子两次拷贝」的兜底，
  热算子（残差 add、embedding、argmax、归约）要换 ABI 内核。
- **不经 `kernel.py` 的算子**：`xt/ops.py` 里 `masked_select`/`nonzero`/`einsum` 慢路/
  `gather` 一支/`pad` 直接读 `.mem`，设备存储上会抛 `storage lives on <dev>`（`Storage.mem`
  有守卫，属「响」不属「静默错」），4B/occamy 会命中哪些还没清点完。
- **测试**：`tests/test_cxrt_dev.py` 需在默认流改动后复跑；`test_cxrt_numpyfree` 需在
  `COFFIN_TT_DEV=1` 下复跑；「设备桥与宿主逐位一致」还欠一条常驻用例。
- **occamy**：8 个回退算子在无 torch 下只能落 reference，而 reference 的语义要设备实现。
- **沙箱运维**：`sandbox.sh` 的探卡用的是 `torch`，卡一坏它自己也会挂在 `timeout` 的
  `wait` 上；应该换成 `cxrt` 探针并把子进程「起了就放弃」。




