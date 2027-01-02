# coffin.cpp

coffin 推理引擎的 C++17 重写，参照 llama.cpp 的工程形态：一个自包含的静态库
`libcoffin` + 若干命令行工具。基础构建只需 C++17 标准库与系统 socket，压缩 PNG 输入可选用系统 zlib。
C++ 实现独立成体系，不依赖 Python 运行时，也不提供 Python 绑定/兼容层。

```powershell
build/bin/coffin-cli        -m <model_dir> -p "你好" -n 128     # 文本生成 / 对话 / 查看模型信息
build/bin/coffin-server     -m <model_dir> --port 8080          # OpenAI 兼容 HTTP/SSE 服务
build/bin/coffin-quantize   --input <raw_ckpt> --output <dir>   # 离线 int8-nk 权重预量化
build/bin/coffin-qwenimage  -m <model_dir> --prompt "..." --out x.png   # Qwen-Image 文生图/图生图
build/bin/coffin-mossimage  -m <model_dir> --prompt "..." --out x.png   # MOSS-Image 文生图
build/bin/coffin-tests                                          # 单元测试（178 条，golden 对齐参考实现）
build/bin/bench_backend                                         # 后端性能探针：计时 linear / decode / prefill 注意力
```

## 特性

* **完整的主机侧引擎**：分页 KV 池（int8 per-head KV + fp32 scale）、基数前缀树（RadixCache，
  带线性注意力状态快照）、块引用计数、分块预填充、抢占、贪心/温度/top-k/top-p/presence-penalty 采样、
  请求超时、OpenAI 兼容 HTTP/SSE 服务、字节级 BPE 分词与 ChatML / think / tool_call 解析。
* **分布式并行（TP / EP / PP）**：`include/coffin/parallel.hpp` 提供 `ParallelConfig{tp,ep,pp,rank,world}`、
  进程内多 rank 通信总线（all-reduce / all-gather / all-to-all / broadcast / relay / barrier）与权重切分；
  Qwen3.5 已按 TP 切注意力头与 MLP 中间维、按 EP 切 routed experts、按 PP 切 decoder 层并接力激活，
  支持纯 TP / 纯 EP / 纯 PP 及 TP×EP、TP×PP、EP×PP、TP×EP×PP 组合（tiny 夹具上 fp32 误差 1e-4 内对齐单卡）。
  CLI/server 通过 `--tp/--ep/--pp/--rank/--world` 或 `COFFIN_TP/COFFIN_EP/COFFIN_PP/COFFIN_RANK/COFFIN_WORLD` 配置。
  当前传输为进程内线程总线（跨机 socket 传输、多 microbatch 流水、Qwen4-Exp 并行、MTP 与并行叠加尚未实现）。
* **三种计算后端**（`include/coffin/backend.hpp` 的 `Backend` 纯虚接口 + 运行时选择，
  宿主实现各自放在 `backends/<name>/` 下）：
  * `cpu`：内置单线程 fp32 参考后端（默认，已完整验证），`backends/cpu/backend_cpu.cpp`。
  * `hip`：AMD HIP 后端，`backends/hip/backend_hip.cpp` + `backends/hip/*.hip` 内核，覆盖全部 16 个算子；
    权重按 host 标识驻留设备缓存、激活缓冲复用，含整批 GEMM 与多 token 因果 prefill 注意力。
    需 `-DCOFFIN_ENABLE_HIP=ON` 且本机有 HIP 工具链才会编入；**代码已完成，尚未在 GPU 上编译/验证**。
  * `corex`：CoreX 设备后端，`backends/corex/**`（`corex_backend.*` 通用算子 + `corex_linear.cpp`
    权重驻留 GEMM + `runner_qwen35*` / `runner_qwen4*` 常驻前向 + `corex_tp_comm.hpp` TP 通信，
    整批 GEMM、设备 mRoPE、decode/prefill 注意力）；需 `-DCOFFIN_ENABLE_COREX=ON` 与 CoreX SDK；
    依赖方向见 `backends/corex/README.md`。
  * 选择方式：CLI/server 的 `--backend cpu|hip|corex`，或环境变量 `COFFIN_BACKEND`（默认 `cpu`）。
    未编入的加速后端会返回清晰报错并列出可用后端。
* **模型族**（`coffin/models/` 全部四族均已移植到 C++）：
  * **Qwen3.5**（`include/coffin/models/qwen35/qwen35.hpp` / `src/models/qwen35/qwen35.cpp`）：GDN 线性注意力 + GQA 全注意力 + partial RoPE + output gate；
    稠密与 **MoE**（router top-k、shared expert、routed experts）前向、tied/untied `lm_head`；
    模型侧 **MTP**（`has_mtp()` / `mtp_step()` / 校验多 token logits 与 hidden）+ 引擎单流
    **投机解码**闭环（`--spec-k`）与独立 **VisionTower**（`include/coffin/models/qwen35/qwen35_vision.hpp`）。
  * **Qwen4-Exp**（`include/coffin/models/qwen4exp/qwen4exp.hpp` / `src/models/qwen4exp/qwen4exp.cpp`，架构键 `qwen4exp`）：config、GatedResidual 多流残差、
    分组零中心 RMSNorm、GDN、全注意力、MoE、RoPE、PagedKVCache、线性状态 snapshot/restore；已注册到
    `create_model()`。现状：主链路完成并通过 tiny golden；带 MTP 草稿头装载（稠密 GQA 回退，缺权重清晰报错）；
    QSA 稀疏 indexer、ngram/PLE、vision 未实现（注意力走稠密 GQA 回退）。
  * **Qwen-Image-2.1**（`include/coffin/models/qwenimage/qwenimage.hpp` + 同目录 `*.hpp`）：FlowMatch 调度器、文本塔（纯文本）、
    32 层 single-stream DiT、VAE 编解码、`Pipeline::t2i()` 端到端（含内置 BPE 分词）、`i2i` 简化路径、
    最小 PNG/PPM 图像 IO；`coffin-qwenimage` CLI。已支持多分片 safetensors（`index.json` + glob）、
    `model.` 前缀别名、tokenizer 多路径回退、负向提示/CFG 双分支。缺口：Qwen3-VL 视觉塔/patch merger/图像槽位。
  * **MOSS-Image**（`include/coffin/models/mossimage/mossimage*.hpp`）：FlowMatch V2 调度器、TextTower、adaLN DiT、FLUX.2 VAE 解码器、
    `Pipeline` 出图与 PNG/PPM 图像 IO；`coffin-mossimage` CLI。已支持多分片加载、`model.` 前缀别名、
    `skip_layer` 真跳过（uncond 分支跳块）、`multistep2` 二阶采样器、tokenizer 多路径回退。
* **权重**：直接读 BF16/F16/F32 safetensors；`int8-nk`（每输出行一个 fp32 scale 的对称 int8）
  内存权重或磁盘预量化目录（`quant_index.json`，格式 `coffin-int8-nk-v1`，与 Python 版 `quant_disk.py` 兼容）。

各模型/后端详细的完成度、数值口径与未迁移清单见 [`PORTING.md`](PORTING.md) 以及
`backends/hip/README.md`、`backends/corex/README.md`。

## 构建

要求：CMake ≥ 3.16，支持 C++17 的编译器（GCC 9+ / Clang 10+ / MSVC 2019+），Ninja 可选。

```powershell
# Windows (MSYS2 UCRT64 g++)
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++
cmake --build build
ctest --test-dir build --output-on-failure
```

```bash
# Linux / macOS
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

构建产物：`build/libcoffin.a`、`build/bin/{coffin-cli,coffin-server,coffin-quantize,coffin-qwenimage,coffin-mossimage,coffin-tests,bench_backend}`。

CMake 选项：

| 选项 | 默认 | 说明 |
|---|---|---|
| `COFFIN_BUILD_TOOLS` | ON | 构建命令行工具 |
| `COFFIN_BUILD_TESTS` | ON | 构建 `coffin-tests` |
| `COFFIN_NATIVE` | OFF | `-march=native` |
| `COFFIN_ENABLE_HIP` | OFF | 编入 HIP 后端（需 HIP 工具链，见 `backends/hip/README.md`） |
| `COFFIN_ENABLE_COREX` | OFF | 编入 CoreX 后端（需 CoreX SDK，见 `backends/corex/README.md`） |

## 用法

### coffin-cli

```text
-m, --model <dir>          模型目录（config.json + safetensors / 预量化目录 / tokenizer.json）
-p, --prompt <text>        单次生成提示词（缺省从 stdin 读一行）
-n, --n-predict <N>        生成 token 上限（默认 64）
    --temp <f>             采样温度（默认 0 = 贪心）
    --top-p <f> / --top-k <N>
    --presence-penalty <f> presence penalty
    --max-seq <N>          上下文长度（默认 4096）
    --quant / --no-quant   原始 checkpoint 是否在内存量化成 int8-nk（默认开启）
    --prefix-cache / --no-prefix-cache   基数前缀缓存（默认开启）
    --num-blocks <N>       分页 KV 池块数（默认 ceil(max_seq/block_size)）
    --block-size <N>       每块 token 数（默认 64）
    --max-num-seqs <N>     并发序列上限
    --spec-k <N>           投机解码草稿宽度（默认 0 = 关闭；需模型带 MTP 头，单流）
    --tp/--ep/--pp <N>     张量/专家/流水线并行度（默认 1，见下方“分布式并行”）
    --rank <i> / --world <N>  当前 rank 与总 rank 数（world = tp*ep*pp）
    --system <text>        --chat 的系统提示
    --chat                 多轮对话（读 stdin 逐行）
    --stream               流式打印
    --info                 打印模型信息（架构/词表/层数/量化状态/当前后端）后退出
    --arch <name>          覆盖架构自动识别（qwen3_5 / qwen4exp）
    --backend <name>       cpu | hip | corex（默认读 COFFIN_BACKEND，否则 cpu）
    --seed <N>             预留（当前采样器未使用）
```

### coffin-server（OpenAI 兼容）

```powershell
build/bin/coffin-server -m C:\models\qwen3.5-4b --host 127.0.0.1 --port 8080 --max-seq 8192 --backend cpu
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" -d `
  '{"model":"qwen","messages":[{"role":"user","content":"你好"}],"stream":true}'
```

路由：`GET /health`、`GET /v1/models`、`POST /v1/chat/completions`（`stream: true` 走 SSE，
支持 `image_url` data URL 多模态输入、tool_calls 流式增量、`stream_options.include_usage`、
`tool_choice`、legacy `functions`、思考段分离与 reasoning_tokens 统计）。
其它参数：`--backend`、`--quant/--no-quant`、`--prefix-cache/--no-prefix-cache`、`--num-blocks`、
`--block-size`、`--max-num-seqs`、`--spec-k`、`--tp/--ep/--pp/--rank/--world`、
`--default-max-tokens`、`--enable-thinking`、`--verbose`、`--no-vision`、`--vision-int8`、
`--max-images`、`--max-image-bytes`、`--max-image-total-bytes`、`--max-decode-pixels`、
`--image-min-pixels`、`--image-max-pixels`、`--max-seconds`。

### coffin-quantize

```powershell
build/bin/coffin-quantize --input .\Qwen3.5-4B --output .\Qwen3.5-4B-int8 [--include-vision] [--shard-bytes N]
```

输出目录含 `quant_index.json` + `quant-000NN-of-000MM.safetensors`（可量化的 2-D 投影写成
`<key>` int8 `[N, K]` 与 `<key>#scale` fp32 `[N]`，不可量化张量以 fp32 原样写入），并复制
`config.json` 以及存在的 `tokenizer.json / tokenizer_config.json / generation_config.json` 等附属文件，
使输出目录可直接被 `coffin-cli` / `coffin-server` 加载。

### coffin-qwenimage / coffin-mossimage

```powershell
build/bin/coffin-qwenimage -m .\Qwen-Image-2.1 --prompt "a red fox in snow" `
    --size 1024x1024 --steps 4 --seed 7 --out fox.png [--image src.png] `
    [--negative "blurry"] [--guidance 3.0]
build/bin/coffin-mossimage -m .\MOSS-Image --prompt "a cat" `
    --height 512 --width 512 --steps 20 --seed 7 --guidance 3.0 `
    [--solver euler|multistep2] [--skip-layer 22] [--no-cfg-cache] `
    [--no-vae] [--fake-text] `
    [--verbose] [--device cpu] --out cat.png
```

输出格式按 `--out` 扩展名选择 `.png`（内置 zlib stored 块 + CRC32/Adler32）或 `.ppm`。
两者均有 `tests/fixtures/*_tiny` 小夹具可供冒烟（`coffin-qwenimage` 支持 tiny 端到端出图；
`coffin-mossimage` 需要模型目录内带 `tokenizer/tokenizer.json`）。

## 作为 C++ 库嵌入

```cpp
#include "coffin/engine.hpp"
#include "coffin/model.hpp"
#include "coffin/tokenizer.hpp"
#include "coffin/backend_registry.hpp"

coffin::select_backend("cpu");          // 或 "hip" / "corex"

coffin::EngineConfig cfg;
cfg.model_dir = "path/to/model";
cfg.max_seq = 4096;
cfg.prefix_cache = true;
cfg.finalize();

auto model = coffin::create_model(cfg.model_dir, cfg.max_seq, /*quant=*/true);
coffin::LLMEngine engine(cfg, std::move(model));
engine.build();

auto tok = coffin::Tokenizer::load(cfg.model_dir);
auto prompt = tok.encode("你好", /*add_special=*/false);

coffin::SamplingParams sp;
sp.max_tokens = 128;
sp.temperature = 0.0;  // greedy
auto out = engine.generate(prompt, sp);
std::string text = tok.decode(out, /*skip_special=*/true);
```

更底层地，`coffin::Qwen35` / `coffin::Qwen4Exp` 实现 `coffin::Model`：
`enable_paging()` → `forward(ForwardRequest{tokens, start_pos, row, slot_row})` → last-token logits，
以及 `snapshot_linear_state()/restore_linear_state()`。

### 多模态（图像）接入

C++ 侧的图像输入值类型在 `include/coffin/mm.hpp` / `include/coffin/mm_prep.hpp` / `include/coffin/image_io.hpp`
（实现 `src/mm.cpp` / `src/mm_prep.cpp` / `src/image_io.cpp`），与 Python `utils/mm_input.py` 对齐。一个带图请求由以下部分描述：

* `MMInput::embeds`：`[n_image_tokens, hidden]` 视觉塔嵌入（行主序），按 prompt 绝对位置排列；
* `MMInput::positions`：`[3, prompt_len]` 三维 mRoPE 位置（T/H/W 三轴）；
* `MMInput::rope_delta`：`max(pos)+1-prompt_len`，解码阶段旋转表下标叠加该偏移；
* `MMInput::digest` / `MMInput::spans`：内容 digest 与每张图的绝对占位区间；
* 辅助函数：`find_image_spans`、`mrope_positions`、`image_digest`、`media_id_for`、
  `media_ids`、`make_mm`、`slice_embeds`、`mrope_cos_sin`、`expand_image_tokens`；
  `pixel_values_from_rgb` / `grid_from_image` 与 `mm_prep` 请求级编排（data URL/Png/PPM 解码、
  min/max pixels 缩放补边、归一化、Qwen35 视觉塔权重懒加载 → `MMInput`）。

`coffin-cli --image <path|data-url>`（可重复）与 `coffin-server` 的 OpenAI `image_url` data URL
（数量/字节/像素限额校验，无视觉塔模型返回 503）均走同一预处理链路。

调度语义：

* `LLMEngine::add_request(token_ids, params, mm)` 准入带图请求；旧的两参重载行为不变
  （等价于 `mm=nullptr` 的纯文本请求）。`Sequence` 持有一份不可变的 `MMInput`，抢占/恢复时随序列保留。
* `ForwardRequest` 携带 `mm` 与 `rope_delta`；分块 prefill 时按绝对 prompt 位置切片嵌入与位置，
  跨块边界的图像 token 注入、mRoPE 位置、rope_delta 与线性状态快照保持一致。
* 前缀缓存键用 digest 派生的媒体 id 给块键加盐：两张占位 token 相同但内容不同的图片不会命中同一前缀。
* `Qwen35` 前向在占位位置覆盖文本嵌入，全注意力层按三轴 mRoPE 旋转；无 mm 时走原一维 RoPE 路径，
  逐位/数值不变。模型自带 `has_vision()` / `enable_vision()` / `image_embeds()`，可从 checkpoint 懒加载
  `model.visual.*` 权重。`Qwen4Exp` 已接通 MM 文本侧占位注入、三维 mRoPE 与图像嵌入；视觉塔前向见
  `Qwen4Exp` 的视觉塔接口。
* 引擎支持 `max_num_seqs>1` 的按序列行隔离（`BlockManager::attach(..., rows)` + `Sequence.row`），
  采样支持 `SamplingParams.seed`（0 为随机）与最近 1024 token 的 presence penalty 窗口；
  投机解码仅在贪心采样（temperature<=0）且上下文长度满足阈值时启用。
* 投机解码（`spec_k>0`）需要单流与带 `mtp.*` 的 checkpoint；带图请求在投机开启时自动退回普通解码。
  批量投机、MTP 与 TP/EP/PP 叠加、多 microbatch 流水暂未实现。

### 分布式并行（TP / EP / PP）

`ParallelConfig` 中 `world == tp * ep * pp`，rank 分解为 `tp_rank = rank % tp`、
`ep_rank = (rank / tp) % ep`、`pp_rank = rank / (tp * ep)`。模型构建按拓扑切分权重：
TP 切线性层输出/输入维与注意力头、EP 按专家号切 routed experts（shared expert 全复制）、
PP 按层区间切 stage 并在前向用 `relay_send/relay_recv` 接力激活。

* 库内测试可使用 `CommWorld` 起每个 rank 一个线程，线程内 `set_current_comm(&world.context(r))` 后
  构建/前向 `Qwen35(dir, max_seq, quant, rows, cfgs[r])`；集合通信默认进程内线程总线，带 30s 超时与错误传播。
* 单维与组合拓扑（纯 TP/EP/PP、TP×EP、TP×PP、EP×PP、TP×EP×PP）在 CPU tiny 夹具上与单卡数值对齐（1e-4）。
* 已知限制：仅 Qwen3.5 接入并行（Qwen4-Exp 会明确报错）；通信层尚无跨进程 socket 实现，
  CLI/server 的并行参数用于配置/校验，多 rank 实际运行需嵌入 `CommWorld` 提供线程通信上下文
  （单进程直接以 world>1 前向会明确报错）；PP 为单 chunk 顺序接力，无多 microbatch 流水；
  MTP 草稿头在 TP/PP 下会明确拒绝而非静默算错。

已知限制：

* CLI 和服务端支持 PPM P6 及 8 位非交错 PNG（灰度、灰度加透明度、RGB、RGBA）。
  CMake 检测到 zlib 时会显示 `PNG input: system zlib`，支持常规压缩截图。可用
  `-DZLIB_ROOT=<安装目录>` 指定搜索位置。未找到 zlib 时仅支持未压缩的 PNG 数据块。
  暂不解码 WebP/JPEG/BMP。图像缩放在 C++ 侧用双线性（Python 参考用 PIL BICUBIC）。
* mRoPE 频率分段取配置值或默认 `(11,11,10)`；checkpoint 的自定义 `mrope_section` 会被模型读取。

## 与 Python 实现的数值口径差异

* C++ 全部使用 **fp32 激活**计算；Python 参考后端用 bf16 激活。算子级误差约 1e-5~1e-4，
  端到端 logits 误差约 1e-2 量级；tiny golden 测试逐 token/逐元素对齐参考实现。
* KV cache 的 int8 量化、int8-nk 权重、采样与调度语义与 Python 保持一致。
* `coffin-quantize` 的量化策略比 Python 更保守（embed_tokens / lm_head / norm / conv1d / visual /
  路由门保持稠密），dense 张量在预量化目录里以 f32 存储。
* 扩散模型的 tiny golden 由等价参考脚本生成并逐元素对拍（1e-3~1e-5 容差）；真实大权重联调现状与
  集群复现脚本见 [`docs/IMAGE-REAL-BENCH.md`](docs/IMAGE-REAL-BENCH.md)。

## 测试

`build/bin/coffin-tests`（可传子串过滤，如 `coffin-tests MossImage`）当前包含 **225** 条用例：
核心/JSON/dtype/tensor、全部 CPU 算子（对照 Python golden）、safetensors/int8 量化/权重加载（含多分片
`index.json` 与前缀别名）、分页 KV 缓存/基数树/块管理、LLMEngine 调度与采样（含多行隔离、seed、1024 惩罚窗口、
调度公平性/抢占）、Qwen3.5 稠密/MoE/Vision（独立塔 + 模型内集成）/MTP（golden）、
多模态输入辅助函数与图像 IO/预处理/占位展开、引擎端到端（注入区分、分块/整段一致、digest 前缀隔离、重复一致、纯文本回归）、
投机解码校验闭环（Qwen3.5/Qwen4-Exp 调度，贪心一致性、温度守卫）、TP/EP/PP 配置/集合通信/单维与组合数值等价、
Qwen4-Exp（golden + PLE/QSA/视觉塔冒烟）、Qwen-Image（视觉塔/i2i/文本/VAE/DiT golden）与 MOSS-Image
（golden + 端到端小图 + 层跳过/二阶采样/CFG 路径 + fake-text/no-vae 等新特性）、
分词/对话协议/OpenAI 路由（流式分片/工具调用/多模态）、后端选择。

## 许可证

本项目以 [MIT License](LICENSE) 开源，Copyright (c) 2026 MuWinds。
