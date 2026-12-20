# coffin.cpp — 移植说明（Python `coffin/` → C++17）

`cpp/` 是 coffin 引擎的 C++17 重写，参照 llama.cpp 的工程形态：一个自包含的静态库
`libcoffin` + 若干个可执行文件，零第三方依赖（只用 C++17 标准库；网络用系统 socket）。

```
cpp/
├── CMakeLists.txt          # 源码 glob：src/*.cpp, tools/*.cpp, tests/test_*.cpp
├── cmake/{hip,corex}.cmake # 可选加速后端构建片段（默认 OFF，不影响 CPU 构建）
├── include/coffin/*.hpp    # 公共接口（冻结；实现方不要改签名）
├── src/*.cpp               # 引擎实现
├── backends/hip/**         # HIP 内核（COFFIN_ENABLE_HIP=ON 时编译）
├── backends/corex/**       # CoreX 内核与 ABI 声明（COFFIN_ENABLE_COREX=ON 时编译）
├── tools/                  # coffin-cli / coffin-server / coffin-quantize / coffin-qwenimage / coffin-mossimage
├── tests/                  # coffin-tests（自带极简测试框架 test_util.hpp）
└── build/                  # 构建目录（不入库）
```

## 构建 / 测试（Windows + MSYS2 UCRT64 g++ 15）

```powershell
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++
cmake --build cpp/build
cpp/build/bin/coffin-tests.exe            # 可传子串过滤，例如 test_ops
```

单个模块写完后先做语法检查（不依赖其它模块是否就绪）：

```powershell
g++ -std=c++17 -Icpp/include -Icpp/tests -fsyntax-only cpp/src/<file>.cpp
```

独立跑自己的测试（不经过 CMake，需要哪些依赖 .cpp 就列哪些）：

```powershell
g++ -std=c++17 -O2 -Icpp/include -Icpp/tests cpp/tests/test_main.cpp cpp/tests/test_ops.cpp `
    cpp/src/json.cpp cpp/src/dtype.cpp cpp/src/tensor.cpp cpp/src/quant.cpp `
    cpp/src/backend_cpu.cpp cpp/src/ops.cpp -o $env:TEMP/test_ops.exe
& $env:TEMP/test_ops.exe
```

注意：
* 不要修改 `include/coffin/*.hpp` 中已有声明（其它并行任务按它编译）。确实需要新增东西时，
  新增头文件或新增声明可以，但**不能改已有函数签名/语义**；请把偏差写进最终汇报。
* 只写自己负责的文件（见下方 ownership），不要动别的任务的源码/测试。
* 临时文件不要留在仓库里；测试 fixture 放 `cpp/tests/fixtures/`，golden 数据放
  `cpp/tests/golden/`，Python 生成脚本放 `cpp/tests/python/`。
* 代码必须 Windows(MinGW/MSVC) 与 Linux 都能编译：socket 用 `#ifdef _WIN32` 区分，
  include 路径用 `/`，中文注释用 UTF-8。

## 分层与模块映射

| Python | C++ | 说明 |
|---|---|---|
| `coffin/ops/{dtypes,gemv,norm,rope,mrope,embed,delta,conv,attn}.py` + `backends/reference/__init__.py` | `backend.hpp`, `backend_cpu.cpp`, `ops.hpp`, `ops.cpp` | 算子与 CPU 参考后端 |
| `coffin/int8_weights.py`, `tools/quant_disk.py`, `quantized_load.py`, `models/qwen35/weights.py` | `quant.hpp/cpp`, `safetensors.hpp/cpp`, `weights.hpp`, `weights.cpp`, `tools/coffin-quantize.cpp` | int8-nk 权重、safetensors、加载/量化 |
| `coffin/cache/paged_cache.py`, `cache/radix_cache.py`, `engine/block_manager.py` | `kv_cache.hpp/cpp`, `radix_cache.hpp/cpp`, `block_manager.hpp/cpp` | 分页 KV 池、基数前缀树、块引用计数 |
| `coffin/engine/{config,sequence,scheduler,llm_engine,model_runner,prefix_engine}.py` | `engine.hpp`, `engine.cpp` | 调度、采样、预填充/解码循环、前缀复用 |
| `coffin/models/qwen35/*` | `qwen35.hpp`, `qwen35.cpp`, `qwen35_vision.hpp/cpp`, `model.hpp`, `model.cpp` | Qwen3.5 模型族（稠密/MoE/MTP 模型侧/Vision 塔）+ 模型注册表 |
| `coffin/models/qwen4exp/*` | `qwen4exp.hpp`, `qwen4exp.cpp` | Qwen4-Exp（GatedResidual 多流残差 + GDN + MoE；QSA 稠密回退） |
| `coffin/models/qwenimage/*` | `qwenimage.hpp`, `qwenimage/*.hpp`, `src/qwenimage_*.cpp`, `tools/coffin-qwenimage.cpp` | Qwen-Image-2.1 扩散管线（调度器/文本塔/DiT/VAE/Pipeline/图像 IO） |
| `coffin/models/mossimage/*` | `mossimage*.hpp`, `src/mossimage_*.cpp`, `tools/coffin-mossimage.cpp` | MOSS-Image 扩散管线（Scheduler/TextTower/DiT/VAE/Pipeline/图像 IO） |
| `coffin/backends/{corex,hip}/*` | `backend.hpp`, `backend_cpu.cpp`, `backend_hip.cpp` + `backends/hip/**`, `backend_corex.cpp` + `backends/corex/**`, `backend_registry.hpp/cpp` | CPU / HIP / CoreX 三后端与运行时选择 |
| `tokenizer`（HF `tokenizer.json`）+ `utils/chat_protocol.py` | `tokenizer.hpp/cpp`, `protocol.hpp/cpp` | 字节级 BPE、ChatML 模板、think/tool 解析、OpenAI JSON |
| `coffin/entrypoints/{cli,openai}/*`, `serving/*` | `server.hpp/cpp`, `tools/coffin-cli.cpp`, `tools/coffin-server.cpp` | OpenAI 兼容 HTTP/SSE 服务、CLI |

C++ 实现是独立成体系的：不依赖 Python 运行时、不提供 Python 绑定/兼容包装。

## 数值口径

* **激活 / 计算精度**：C++ v0.1 全部使用 fp32 计算（Python reference 用 bf16 激活）。
  这是有意的偏差：结果在合理误差内一致（端到端误差容忍约 1e-2，算子级约 1e-5~1e-4），
  且实现简单；后续 GPU 后端可再引入 bf16 内核。
* **权重**：原始 checkpoint（safetensors，BF16/F16/F32）加载为 fp32；可量化 2-D 投影量化成
  `QWeight`（int8-nk：`wq [N,K] int8` + `scale [N] fp32`，`scale = max(|row|,1e-8)/127`，
  `q = round(w/scale)` 截断到 `[-127,127]`）。预量化目录由 `quant_index.json`
  （`format: "coffin-int8-nk-v1"`，`weight_layout: "nk"`）描述，读取规则见 `coffin/quantized_load.py`。
* **KV cache**：全注意力层 K/V 以 per-(slot,head) int8 + fp32 scale 存池，布局
  `[layer, slot, nkv, hd]`（slot-major）；量化公式见 `backends/reference/__init__.py::kv_quant`。
* **线性注意力状态**：每行每层保存 conv state `[conv_dim, K-1]` 与 recurrent state
  `[num_v, dk, dv]`；快照/恢复用于前缀复用。
* **采样**：temperature=0 贪心；否则 temperature → top-k → top-p → 多项式采样；
  presence_penalty 作用于已生成 token。

## 移植状态矩阵（v0.2）

| 能力 | Python | C++ v0.2 |
|---|---|---|
| CPU 参考后端（全部算子） | ✅ | ✅ 单线程 fp32，算子级/pipeline golden 对齐 |
| HIP 后端 | ✅ | ✅ 代码完成（`Backend` 16 方法 + 批量扩展接口，`backends/hip/*.hip` 内核 + `cmake/hip.cmake`；权重驻留缓存、激活缓冲复用、整批 GEMM、多 token prefill 注意力）；本机无 HIP SDK，**未编译/未在 GPU 上验证**，见 `backends/hip/README.md` |
| CoreX 后端 | ✅ | ✅ 代码完成（16 方法 + 批量扩展接口，整批 GEMM、设备 mRoPE、decode/prefill 注意力；`backends/corex/**` + `cmake/corex.cmake`）；本机无 CoreX 工具链，**未编译/未在设备上验证**，见 `backends/corex/README.md` |
| 后端运行时选择 | ✅ | ✅ `--backend cpu\|hip\|corex`、`COFFIN_BACKEND` 环境变量、`backend_registry.hpp`（`available_backends/create_backend/select_backend`） |
| safetensors / int8-nk 预量化读写（含 q8-moe 索引） | ✅ | ✅（dense 写 f32；量化策略比 Python 更保守：不量化 embed/lm_head/norm/conv1d/visual/路由门） |
| PagedKVCache / RadixCache / BlockManager | ✅ | ✅ |
| LLMEngine（分块预填充、分页、前缀复用、采样、超时） | ✅ | ✅（单流为主；`max_num_seqs>1` 依次调度；仅 presence penalty） |
| Qwen3.5 稠密模型（GDN 线性注意力 + GQA 全注意力） | ✅ | ✅ golden 对齐（argmax 31/31，最大 logit 差 ~1e-2） |
| Qwen3.5 MoE（SparseMoE） | ✅ | ✅ router softmax/top-k/renorm、shared expert（sigmoid 门）、routed experts 加权求和；dense / int8-nk / q8-moe 三维栈；golden 对齐 |
| Qwen3.5 Vision tower | ✅ | ✅ 独立 `VisionTower`（patch/pos embed 双线性重采样、2D RoPE、ViT 块、merger）fp32 精确对齐；**多模态调度已接入**：`MMInput`（嵌入/三维 mRoPE 位置/rope_delta/digest/spans）随 `Sequence` 调度，占位位置注入嵌入、全注意力按三轴 mRoPE 旋转，前缀缓存按 digest 媒体 id 加盐；文本模型暂不自带 ViT 权重加载，调用方先跑塔再传入嵌入；无 resize/补边/多帧预处理 |
| Qwen3.5 MTP / 投机解码 | ✅ | 🟡 模型侧 `has_mtp()`/`mtp_step()`（独立草稿 KV 池）+ 引擎单流投机闭环：草稿链、主模型一次前向校验 K+1、贪心接受/拒绝、部分接受回滚线性状态与 KV 游标、EOS/max_tokens 截断、草稿/接受/轮数统计；`--spec-k` 开关。多模态请求自动退回普通解码。**批量投机（`spec_step_batch`）、图捕获未移植；`max_num_seqs>1` 明确拒绝** |
| Qwen4-Exp 模型族 | ✅ | 🟡 P0 文本主链路完成并注册（`qwen4exp`）：config、GatedResidual 多流残差、分组零中心 RMSNorm、GDN、稠密 GQA 回退、MoE、RoPE、PagedKVCache、snapshot/restore；tiny golden 20/20 token 一致（参考为同公式 torch 镜像）。MTP 草稿头按 `mtp.py` 规格装载（两条投影分支 + 一层草稿 decoder + 末端 mixer，注意力走稠密 GQA 回退），缺 `mtp.*` 权重时清晰报错；**QSA 稀疏 indexer、ngram/PLE、vision 未实现；MTP 草稿步无夹具数值对拍，attention 层为稠密回退** |
| Qwen-Image 扩散管线 | ✅ | 🟡 调度器 / VAE / DiT / Text（纯文本塔）对齐 tiny golden；`Pipeline::t2i` 端到端出图（`coffin-qwenimage`，复用 `coffin::Tokenizer`）；**已实现**：多分片 safetensors（`index.json` + glob）、`model.` 前缀别名、tokenizer 多路径回退、负向提示/CFG 双分支；`i2i` 为简化路径（VAE latent 条件）。**未实现**：Qwen3-VL 视觉塔/patch merger/图像槽位；真实大权重未在本机/集群联调（见 `docs/IMAGE-REAL-BENCH.md`） |
| MOSS-Image 扩散管线 | ✅ | 🟡 Scheduler / TextTower / DiT / VAE / Pipeline 对齐 tiny golden；`coffin-mossimage` CLI。**已实现**：多分片加载（`index.json` + glob）、`model.` 前缀别名、`skip_layer` 真跳过（uncond 分支跳块）、`multistep2` 二阶采样器接入管线/CLI、tokenizer 多路径回退；真实大权重未在本机/集群联调（见 `docs/IMAGE-REAL-BENCH.md`） |
| TP / EP / PP 分布式并行、运行时 socket 分层 | ✅ | 🟡 Qwen3.5 已接入 TP/EP/PP 与组合拓扑（进程内多 rank 线程总线、all-reduce/all-gather/all-to-all/relay、权重切分；CPU tiny 夹具 1e-4 数值对齐）。CLI/server 支持 `--tp/--ep/--pp/--rank/--world` 与 `COFFIN_*` 环境变量；**跨进程 socket 传输、多 microbatch 流水、Qwen4-Exp 并行、MTP 并行未实现**（不支持的组合会明确报错） |
| 分桶图捕获、GPU 性能优化 | ✅ | 🟡 CoreX/HIP 已做权重/scale 设备驻留缓存、激活缓冲复用、整批 GEMM、设备 mRoPE、多 token prefill 注意力与 record 单行修正（`weight_cache.hpp` + CPU 回退测试 + `bench_backend` 探针）；**未在真机 GPU/SDK 上编译验证，图捕获（`capture/graph_ready`）仍为空实现，模型层 chunk 批量前向未接线** |

测试基线：`coffin-tests` 共 178 条用例全部通过（CPU 默认构建，含多模态、投机解码、TP/EP/PP 单维与组合、缓存簿记与批量接口 CPU 回退对照）。
HIP/CoreX 的 GPU 路径与真实大权重推理属于未验证区域，已在各自 README、`docs/IMAGE-REAL-BENCH.md` 与上表标注。

## 头文件速览（实现前先读）

* `dtype.hpp / tensor.hpp / json.hpp`：已实现（`src/{dtype,tensor,json}.cpp`）。
* `quant.hpp / safetensors.hpp / weights.hpp`：int8 权重与 checkpoint IO。
* `ops.hpp / backend.hpp`：`LinearWeight`、`RMSNorm`、`TiedEmbedding` 与 `Backend` 纯虚接口
  （`CpuBackend` 为默认实现，`backend()` 返回全局实例）。
* `kv_cache.hpp / radix_cache.hpp / block_manager.hpp`：分页池、前缀树、块管理。
* `model_types.hpp / model.hpp / qwen35.hpp / qwen35_vision.hpp / qwen4exp.hpp`：模型接口、Qwen3.5（含 MoE/MTP 模型侧）、Vision 塔、Qwen4-Exp。
* `backend.hpp / backend_accel.hpp / backend_registry.hpp`：`Backend` 纯虚接口、`create_hip_backend/create_corex_backend`、后端选择。
* `qwenimage.hpp` + `qwenimage/*.hpp`、`mossimage*.hpp`：两个扩散模型管线（公共 API 与 `coffin-qwenimage` / `coffin-mossimage` 工具）。
* `engine.hpp`：`EngineConfig`、`SamplingParams`、`Sequence`、`LLMEngine`。
* `tokenizer.hpp / protocol.hpp / server.hpp`：分词、对话协议、HTTP 服务。

## 任务分工（文件 ownership）

* **A 算子/CPU 后端**：`src/backend_cpu.cpp`, `src/ops.cpp`, `tests/test_ops.cpp`, `tests/python/gen_ops_golden.py`, `tests/golden/ops_*.json`
* **B 权重/量化**：`src/safetensors.cpp`, `src/weights.cpp`, `tools/coffin-quantize.cpp`, `tests/test_quant.cpp`, `tests/test_weights.cpp`
* **C 缓存**：`src/kv_cache.cpp`, `src/radix_cache.cpp`, `src/block_manager.cpp`, `tests/test_cache.cpp`, `tests/test_radix.cpp`
* **D 引擎**：`src/engine.cpp`, `tests/test_engine.cpp`
* **E Qwen3.5 模型**：`src/qwen35.cpp`, `src/model.cpp`, `tests/test_qwen35.cpp`, `tests/fixtures/tiny_qwen35/`, `tests/python/gen_tiny_qwen35.py`
* **F 分词/协议**：`src/tokenizer.cpp`, `src/protocol.cpp`, `tests/test_tokenizer.cpp`, `tests/test_protocol.cpp`, `tests/fixtures/tiny_tokenizer/`
* **G 服务/CLI**：`src/server.cpp`, `tools/coffin-cli.cpp`, `tools/coffin-server.cpp`, `tests/test_server.cpp`

## 集成约定

* `coffin/cpp/CMakeLists.txt` 用 `GLOB CONFIGURE_DEPENDS` 自动收集源码，无需改 CMake。
* 每个测试文件用 `#include "test_util.hpp"` + `TEST(name) { CHECK...; }`，不要自己写 `main`。
* 涉及模型/引擎的测试尽量使用小尺寸（hidden 32、2 层、vocab 64、seq 64），单测总时长控制在秒级。
* 如果发现公共头文件有误，先在最终汇报里说明，不要单方面改签名。