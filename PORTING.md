# coffin.cpp — 移植说明（Python `coffin/` → C++17）

根目录是 coffin 引擎的 C++17 重写，参照 llama.cpp 的工程形态：一个自包含的静态库
`libcoffin` + 若干个可执行文件。基础构建只需 C++17 标准库与系统 socket，系统 zlib 可选。

```
.
├── CMakeLists.txt          # 源码 glob：src/*.cpp, src/models/*.cpp, src/models/*/*.cpp, tools/*.cpp, tests/test_*.cpp
├── cmake/{hip,corex}.cmake # 可选加速后端构建片段（默认 OFF，不影响 CPU 构建）
├── include/coffin/*.hpp    # 引擎核心公共接口（冻结；实现方不要改签名）
├── include/coffin/models/<family>/ # 各模型族公共头（与 src/models/<family>/ 一一对应）
├── src/*.cpp               # 引擎核心实现（与具体模型族无关）
├── src/models/registry.cpp # 模型注册表（按 config.json 的 model_type 分发）
├── src/models/qwen35/      # Qwen3.5 模型族实现（稠密/MoE/MTP/Vision）
├── src/models/qwen4exp/    # Qwen4-Exp 模型族实现
├── src/models/qwenimage/   # Qwen-Image 扩散管线实现
├── src/models/mossimage/   # MOSS-Image 扩散管线实现
├── backends/hip/**         # HIP 内核（COFFIN_ENABLE_HIP=ON 时编译）
├── backends/corex/**       # CoreX 内核与 ABI 声明（COFFIN_ENABLE_COREX=ON 时编译）
├── tools/                  # coffin-cli / coffin-server / coffin-quantize / coffin-qwenimage / coffin-mossimage
├── tests/                  # coffin-tests（自带极简测试框架 test_util.hpp）
└── build/                  # 构建目录（不入库）
```

模型族代码统一放在 `src/models/<family>/` 下，对应公共头统一放在 `include/coffin/models/<family>/` 下，
可独立调整和适配；引擎核心、缓存、算子与后端代码保持在 `src/` 顶层，其公共头保留在 `include/coffin/` 顶层，
不反向依赖具体模型族。

## 构建 / 测试（Windows + MSYS2 UCRT64 g++ 15）

```powershell
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++
cmake --build build
build/bin/coffin-tests.exe            # 可传子串过滤，例如 test_ops
```

单个模块写完后先做语法检查（不依赖其它模块是否就绪）：

```powershell
g++ -std=c++17 -Iinclude -Itests -fsyntax-only src/<file>.cpp
```

独立跑自己的测试（不经过 CMake，需要哪些依赖 .cpp 就列哪些）：

```powershell
g++ -std=c++17 -O2 -Iinclude -Itests tests/test_main.cpp tests/test_ops.cpp `
    src/json.cpp src/dtype.cpp src/tensor.cpp src/quant.cpp `
    backends/cpu/backend_cpu.cpp src/ops.cpp -o $env:TEMP/test_ops.exe
& $env:TEMP/test_ops.exe
```

注意：
* 不要修改 `include/coffin/**/*.hpp` 中已有声明（其它并行任务按它编译）。确实需要新增东西时，
  新增头文件或新增声明可以，但**不能改已有函数签名/语义**；请把偏差写进最终汇报。
* 只写自己负责的文件（见下方 ownership），不要动别的任务的源码/测试。
* 临时文件不要留在仓库里；测试 fixture 放 `tests/fixtures/`，golden 数据放
  `tests/golden/`，
* 代码必须 Windows(MinGW/MSVC) 与 Linux 都能编译：socket 用 `#ifdef _WIN32` 区分，
  include 路径用 `/`，中文注释用 UTF-8。

## 分层与模块映射

| Python | C++ | 说明 |
|---|---|---|
| `coffin/ops/{dtypes,gemv,norm,rope,mrope,embed,delta,conv,attn}.py` + `backends/reference/__init__.py` | `backend.hpp`, `backends/cpu/backend_cpu.cpp`, `ops.hpp`, `ops.cpp` | 算子与 CPU 参考后端 |
| `coffin/int8_weights.py`, `tools/quant_disk.py`, `quantized_load.py`, `models/qwen35/weights.py` | `quant.hpp/cpp`, `safetensors.hpp/cpp`, `weights.hpp`, `weights.cpp`, `tools/coffin-quantize.cpp` | int8-nk 权重、safetensors、加载/量化 |
| `coffin/cache/paged_cache.py`, `cache/radix_cache.py`, `engine/block_manager.py` | `kv_cache.hpp/cpp`, `radix_cache.hpp/cpp`, `block_manager.hpp/cpp` | 分页 KV 池、基数前缀树、块引用计数 |
| `coffin/engine/{config,sequence,scheduler,llm_engine,model_runner,prefix_engine}.py` | `engine.hpp`, `engine.cpp` | 调度、采样、预填充/解码循环、前缀复用 |
| `coffin/models/qwen35/*` | `include/coffin/models/qwen35/{qwen35,qwen35_vision}.hpp`, `src/models/qwen35/*.cpp`, `src/models/registry.cpp` | Qwen3.5 模型族（稠密/MoE/MTP 模型侧/Vision 塔）+ 模型注册表 |
| `coffin/models/qwen4exp/*` | `include/coffin/models/qwen4exp/{qwen4exp,qwen4exp_vision}.hpp`, `src/models/qwen4exp/*.cpp` | Qwen4-Exp 模型族 |
| `coffin/models/qwenimage/*` | `include/coffin/models/qwenimage/*.hpp`, `src/models/qwenimage/*.cpp`, `tools/coffin-qwenimage.cpp` | Qwen-Image-2.1 扩散管线（调度器/文本塔/DiT/VAE/Pipeline/图像 IO） |
| `coffin/models/mossimage/*` | `include/coffin/models/mossimage/mossimage*.hpp`, `src/models/mossimage/*.cpp`, `tools/coffin-mossimage.cpp` | MOSS-Image 扩散管线（Scheduler/TextTower/DiT/VAE/Pipeline/图像 IO） |
| `coffin/backends/{corex,hip}/*` | `backend.hpp`, `backends/cpu/backend_cpu.cpp`, `backends/hip/backend_hip.cpp` + `backends/hip/**`, `backends/corex/**`（host 侧按层拆分，见 `backends/corex/README.md`）, `backend_registry.hpp/cpp` | CPU / HIP / CoreX 三后端与运行时选择 |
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
| CoreX 后端 | ✅ | ✅ 代码完成（16 方法 + 批量扩展接口，整批 GEMM、设备 mRoPE、decode/prefill 注意力；`backends/corex/**` + `cmake/corex.cmake`）；已在 BI-V100 真机（CoreX 3.2.1 / `ivcore10`）编译并运行验证，见 `backends/corex/README.md` |
| 后端运行时选择 | ✅ | ✅ `--backend cpu\|hip\|corex`、`COFFIN_BACKEND` 环境变量、`backend_registry.hpp`（`available_backends/create_backend/select_backend`） |
| safetensors / int8-nk 预量化读写（含 q8-moe 索引） | ✅ | ✅（dense 写 f32；量化策略比 Python 更保守：不量化 embed/lm_head/norm/conv1d/visual/路由门） |
| PagedKVCache / RadixCache / BlockManager | ✅ | ✅ |
| LLMEngine（分块预填充、分页、前缀复用、采样、超时） | ✅ | ✅ 单流/多流行隔离（`max_num_seqs>1` 时 `Sequence.row` + `BlockManager::attach(rows)`，按序列独立状态行；调度仍逐序列前向）；采样对齐 Python（最近 1024 token presence penalty 窗口、`SamplingParams.seed` 确定性、top-k/top-p/贪心语义），投机仅在 temp<=0 时启用；调度器对齐轮转公平性、预填充 token 预算、抢占打分与冷却；新增 `generate(..., on_token)` / `stream(Sequence*)` 回调接口 |
| Qwen3.5 稠密模型（GDN 线性注意力 + GQA 全注意力） | ✅ | ✅ golden 对齐（argmax 31/31，最大 logit 差 ~1e-2） |
| Qwen3.5 MoE（SparseMoE） | ✅ | ✅ router softmax/top-k/renorm、shared expert（sigmoid 门）、routed experts 加权求和；dense / int8-nk / q8-moe 三维栈；golden 对齐 |
| Qwen3.5 Vision tower | ✅ | ✅ 独立 `VisionTower` + 模型内集成（懒加载 `model.visual.*` / vision_config，`has_vision()/enable_vision()/image_embeds()`）；`MMInput`（嵌入/三维 mRoPE 位置/rope_delta/digest/spans）随 `Sequence` 调度，前缀缓存按 digest 媒体 id 加盐；`image_io`/`mm_prep` 提供 data URL/base64、PNG/PPM 解码、min/max pixels 缩放补边、归一化与 `<|image_pad|>` 占位展开；CLI `--image` 与 server `image_url` 接入。**剩余**：支持 8 位非交错 PNG 和 PPM，压缩 PNG 需 zlib，暂不支持 JPEG/WebP，缩放为双线性（Python 为 PIL BICUBIC） |
| Qwen3.5 MTP / 投机解码 | ✅ | 🟡 模型侧 `has_mtp()`/`mtp_step()`（独立草稿 KV 池）+ 引擎单流投机闭环：草稿链、主模型一次前向校验 K+1、贪心接受/拒绝、部分接受回滚线性状态与 KV 游标、EOS/max_tokens 截断、草稿/接受/轮数统计；`--spec-k` 开关；仅 temperature<=0 启用（与 Python 一致）、支持 `spec_min_ctx`；多模态请求自动退回普通解码。**剩余**：批量投机（`spec_step_batch`）、图捕获、MTP 与 TP/EP/PP 叠加未移植 |
| Qwen4-Exp 模型族 | ✅ | 🟡 文本主链路（GatedResidual、分组零中心 RMSNorm、GDN、MoE、RoPE、PagedKVCache、snapshot/restore）tiny golden 20/20 对齐；已补 **PLE/n-gram 注入（CPU 稠密表 + splitmix64 哈希 + 短卷积 + 状态快照）**、**QSA 稀疏 indexer/索引注意力（CPU 参考路径，未启用时回退稠密 GQA）**、MM 文本侧占位注入 + 三维 mRoPE、MTP 草稿层对齐（`mtp.layer_types`、索引器装载）、**独立视觉塔**（`qwen4exp_vision.hpp/cpp`：PatchEmbed/双线性位置插值/轴向 VisionRoPE/双向 ViT 块/2×2 merger，支持 `vision.*` + `model.visual.*` 权重，`has_vision()/enable_vision()/image_embeds()`；golden 已用修正 `transpose(0,1)` 的参考重生成并对齐到 `1e-4`）；**CoreX q4pack 视觉**：`pack_qwen4_biv100.py` 打包 `model.visual.*`（F32 `visual.*`），`CorexVisionEngine`（cublas f32 GEMM + `vision_ops.cu` + moss f32 算子，逐图逐帧段注意力，惰性上传权重，TP 仅 rank 0）、`CorexQwen4Runner::run()` 按 `mm->spans` 覆写图像嵌入、`mm_prep`/server/CLI 泛化到 Qwen4Exp；`pixel_values_from_rgb` 布局修正为 `(C,T,ph,pw)` + merge 块序 + 时间复制；视觉设备路径已在真机 BI-V100 编译并验证（真实权重对拍 `max_diff≈2.9e-6`、CLI/server 带图端到端通过、`coffin-tests` 真机 256 passed）。**剩余**：注意力逐头逐段发射（大图延迟待优化）；QSA 历史未纳入前缀快照；MTP 草稿步仍走稠密 GQA；流式分片 ngram 大表（95GB）未支持 |
| Qwen-Image 扩散管线 | ✅ | 🟡 调度器 / VAE / DiT / Text（纯文本塔）对齐 tiny golden；`Pipeline::t2i` 端到端出图（`coffin-qwenimage`，复用 `coffin::Tokenizer`）；**已补**：Qwen3-VL 视觉塔（patch embed/pos_embed 双线性重采样/轴向 2D RoPE/双向 ViT 块/PatchMerger/deepstack 合并器）、SmartResize+归一化+patchify 与图像占位槽展开、mRoPE 三轴位置与 deepstack 注入、真实视觉特征条件的 i2i 联合序列。**剩余**：双线性缩放 vs PIL BICUBIC；i2i 需显式 16 倍数尺寸；真实大权重未联调 |
| MOSS-Image 扩散管线 | ✅ | 🟡 Scheduler / TextTower / DiT / VAE / Pipeline 对齐 tiny golden；`coffin-mossimage` CLI。**已补**：`--no-cfg-cache`/默认 CFG cache 对齐 Python 语义、`--no-vae`、`--fake-text`（确定性随机条件）、`--verbose`、`--device`；保留 `skip_layer`/`multistep2`/多分片加载/`model.` 别名；**剩余**：CoreX 路径的 fake-text/skip-vae 仍回退 CPU，种子 RNG 为 PCG32（Python 为 PCG64），真实大权重未联调 |
| TP / EP / PP 分布式并行、运行时 socket 分层 | ✅ | 🟡 Qwen3.5 已接入 TP/EP/PP 与组合拓扑（进程内多 rank 线程总线、all-reduce/all-gather/all-to-all/relay、权重切分；CPU tiny 夹具 1e-4 数值对齐）。CLI/server 支持 `--tp/--ep/--pp/--rank/--world` 与 `COFFIN_*` 环境变量；**跨进程 socket 传输、多 microbatch 流水、Qwen4-Exp 并行、MTP 并行未实现**（不支持的组合会明确报错） |
| 分桶图捕获、GPU 性能优化 | ✅ | 🟡 CoreX/HIP 已做权重/scale 设备驻留缓存、激活缓冲复用、整批 GEMM、设备 mRoPE、多 token prefill 注意力与 record 单行修正（`weight_cache.hpp` + CPU 回退测试 + `bench_backend` 探针）；**未在真机 GPU/SDK 上编译验证，图捕获（`capture/graph_ready`）仍为空实现，模型层 chunk 批量前向未接线** |

测试基线：`coffin-tests` 共 256 条用例全部通过（CPU 默认构建与真机 CoreX 构建，含多模态/图像 IO、投机解码与引擎多行隔离、Qwen4-Exp PLE/QSA/视觉塔 golden、5D patch 权重展平与几何/预处理布局、Qwen-Image 视觉塔/I2I、MOSS-Image 新特性、TP/EP/PP 单维与组合、缓存簿记与批量接口 CPU 回退对照、CoreX 视觉塔设备对拍）。
HIP/CoreX 的 GPU 路径与真实大权重推理属于未验证区域，已在各自 README、`docs/IMAGE-REAL-BENCH.md` 与上表标注。

## 头文件速览（实现前先读）

* `dtype.hpp / tensor.hpp / json.hpp`：已实现（`src/{dtype,tensor,json}.cpp`）。
* `quant.hpp / safetensors.hpp / weights.hpp`：int8 权重与 checkpoint IO。
* `ops.hpp / backend.hpp`：`LinearWeight`、`RMSNorm`、`TiedEmbedding` 与 `Backend` 纯虚接口
  （`CpuBackend` 为默认实现，`backend()` 返回全局实例）。
* `kv_cache.hpp / radix_cache.hpp / block_manager.hpp`：分页池、前缀树、块管理。
* `model_types.hpp / model.hpp`：模型接口与注册表。模型族公共头在 `models/<family>/`：
  `models/qwen35/{qwen35,qwen35_vision}.hpp`、`models/qwen4exp/{qwen4exp,qwen4exp_vision}.hpp`。
* `image_io.hpp / mm_prep.hpp / mm.hpp`：PNG/PPM/base64/data URL 解码、图像缩放补边、占位展开与 MMInput。
* `backend.hpp / backend_accel.hpp / backend_registry.hpp`：`Backend` 纯虚接口、`create_hip_backend/create_corex_backend`、后端选择。
* `models/qwenimage/*.hpp`（含 `qwenimage.hpp` / `vision.hpp`）、`models/mossimage/mossimage*.hpp`：两个扩散模型管线（公共 API 与 `coffin-qwenimage` / `coffin-mossimage` 工具）。
* `engine.hpp`：`EngineConfig`、`SamplingParams`、`Sequence`、`LLMEngine`。
* `tokenizer.hpp / protocol.hpp / server.hpp`：分词、对话协议、HTTP 服务。

## 任务分工（文件 ownership）

* **A 算子/CPU 后端**：`backends/cpu/backend_cpu.cpp`, `src/ops.cpp`, `tests/test_ops.cpp`, `tests/golden/ops_*.json`
* **B 权重/量化**：`src/safetensors.cpp`, `src/weights.cpp`, `tools/coffin-quantize.cpp`, `tests/test_quant.cpp`, `tests/test_weights.cpp`
* **C 缓存**：`src/kv_cache.cpp`, `src/radix_cache.cpp`, `src/block_manager.cpp`, `tests/test_cache.cpp`, `tests/test_radix.cpp`
* **D 引擎**：`src/engine.cpp`, `tests/test_engine.cpp`
* **E Qwen3.5 模型**：`src/models/qwen35/`, `src/models/registry.cpp`, `tests/test_qwen35.cpp`, `tests/fixtures/tiny_qwen35/`
* **F 分词/协议**：`src/tokenizer.cpp`, `src/protocol.cpp`, `tests/test_tokenizer.cpp`, `tests/test_protocol.cpp`, `tests/fixtures/tiny_tokenizer/`
* **G 服务/CLI**：`src/server.cpp`, `tools/coffin-cli.cpp`, `tools/coffin-server.cpp`, `tests/test_server.cpp`

## 集成约定

* `coffin/CMakeLists.txt` 用 `GLOB CONFIGURE_DEPENDS` 自动收集源码，无需改 CMake。
* 每个测试文件用 `#include "test_util.hpp"` + `TEST(name) { CHECK...; }`，不要自己写 `main`。
* 涉及模型/引擎的测试尽量使用小尺寸（hidden 32、2 层、vocab 64、seq 64），单测总时长控制在秒级。
* 如果发现公共头文件有误，先在最终汇报里说明，不要单方面改签名。
