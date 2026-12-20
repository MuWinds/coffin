# Qwen-Image / MOSS-Image 真实大权重集群实测报告

> 更新：2026-12-20（UTC+8）
> 分支：`cpp-port`，HEAD：`0578ca2`
> 范围：在远端 SCOW / BI-V100 集群（`buu_tszx`，`TRAIN` 分区）用真实 checkpoint
> （Qwen-Image-2.1 31 GB、MOSS-Image-SFT 26 GB）跑通 C++ 扩散管线，记录
> 正确性修复、性能指标、构建/运行命令与残余缺口。

## 1. 结论摘要

| 项 | 状态 | 说明 |
| --- | --- | --- |
| 集群登录与权重 | ✅ 可用 | `python -m scow verify` 正常；真实权重位于 `$HOME/coffin-work/models/{Qwen-Image-2.1,MOSS-Image-SFT}` |
| 真实 checkpoint 加载 | ✅ 跑通 | 两套模型均可读取真实分片、配置、tokenizer、safetensors 权重并进入采样 |
| MOSS-Image 端到端出图 | ✅ 出图 / ⚠️ 画质未达标 | 512×512、4 步 `multistep2` 生成 PNG（769 KB，sha256 `26e33f8d…`），但目视为噪声状，见 §5 |
| Qwen-Image 端到端出图 | ✅ 出图 / ⚠️ 画质未达标 | 512×512、4 步 `euler` 生成 PNG（769 KB，sha256 `2cc692f8…`），耗时 1:05:17、MaxRSS 123,511,824 KB；目视为紫/绿色块状抽象图，非语义内容，见 §5 |
| 实测暴露的真实权重专属问题 | ✅ 已修复 6 类 | tokenizer merges 数组、MOSS zero-centered 增益、Qwen DiT gate、Qwen plan 越界、VAE denorm 广播防护、多头注意力并行/点积向量化 |
| 本地全量回归 | ✅ 185 passed, 0 failed | HEAD `0578ca2`，MSYS2 ucrt64 GCC 15.2.0，OpenMP 启用 |
| 测试脚本与作业入口 | ✅ 已入库 | `cpp/docs/cluster_real_run.sh`、`cluster_image_bench.sh`、`cluster_image_job.sh` |

## 2. 远端环境与模型

- 入口：SCOW webportal（`python -m scow`，Python 3.12 环境；登录节点 `10.11.9.14`，home `/data/home/2024240384035`）。
- 作业参数：`qjob.py <tag> --gpus 8 -c 96`，实际资源为单节点 96 核（`nproc=96` cgroup）与 8 卡；
  C++ 管线当前只使用 CPU，GPU 仅随作业分配未参与计算。
- 实测节点：Intel Xeon Gold 6330 @ 2.00 GHz，2×28 核 56 线程（在线 CPU 112，配额 96），
  AVX-512（含 VNNI/BF16 等），L2 70 MiB / L3 84 MiB，NUMA 2 节点；快照见 `cpp/docs/real-bench/host_info.txt`。
- 登录节点工具链：g++ 10.3.1、cmake 3.26.4、ninja 1.10.2、OpenMP `-fopenmp` 可用；
  计算节点作业内构建使用 g++ 10.x + Release + `-DCOFFIN_NATIVE=ON`。
- 模型目录（注意不是 `~/models`）：
  - Qwen-Image-2.1：`/data/home/2024240384035/coffin-work/models/Qwen-Image-2.1`（约 31 GB；
    DiT 32 层、heads 32×head_dim 128、dim 4096、in/out ch 64、patch_size=1、context_in_dim 4096、
    axes_dims_rope `[16,56,56]`；text encoder Qwen3VL 36 层 hidden 4096 heads 32 kv 8 hd 128
    intermediate 12288；VAE AutoencoderKLQwenImage21 base 96 decoder_base_dim 144 dim_mult `[1,2,4,8,8]`
    z_dim 64 latents_mean/std 64 维）。
  - MOSS-Image-SFT：`/data/home/2024240384035/coffin-work/models/MOSS-Image-SFT`（约 26 GB；
    DiT 42 层 dim 3072 ffn 8192 freq 256 latent_channels 128 heads 24 text_dim 4096；
    text 32 层 hidden 4096 heads 16 kv 4 head_dim 256、24 linear_attn + 8 full-attn、intermediate 12288；
    VAE AutoencoderKLFlux2 32-channel latent、bn stats length 128）。
- 模型加载 RSS 实测：MOSS 峰值 52,031,704 KB（约 49.6 GiB），Qwen 失败前峰值 66,589,472 KB（约 63.5 GiB）。

## 3. 真实权重实测暴露并修复的问题

| # | 问题 | 修复 | 提交 |
| --- | --- | --- | --- |
| 1 | 真实 `tokenizer.json` 的 `model.merges` 是成对数组 `[["Ġ","Ġ"], …]`，旧 C++ 只接受 `"a b"`，两条路径首次加载即抛 `JSON value is not a string` | `tokenizer.cpp` 同时支持两种 merges 格式，并加 `tokenizer_bpe_merges_pair_arrays` 单测 | `56b3861` |
| 2 | MOSS 文本塔 5 处 RMSNorm 增益（`final_gain`、`ln1`、`ln2`、`qnorm`、`knorm`）应为 `RmsGain::zero_centered`（1+w），旧代码用 `plain`；真实权重抽样 q/k norm 均值约 0.33/0.34 吻合 zero-centered | `mossimage_text.cpp` 改为 zero-centered；VAE `denorm_bn` 加取模广播防护；加测试 | `c27c597` |
| 3 | Qwen DiT 残差门控目标段漏基础门：Python `dit.py:481-482,492-493` 先全序列叠 `gate[0]/gate[2]`，目标段再叠 `gate[1]/gate[3]`；旧 C++ 目标段只叠 delta | `qwenimage_dit.cpp` 拆 `residual_gate_add` 两段式；修正 golden 生成器与数值；加门控算术单测与目标段回归 | `ea4a62f` |
| 4 | Qwen 纯文本提示下 `DitPlan` 把 `r>=s_vlm` 的目标槽没有展开 4 份，`s_vlm` 仅几十而 `n_tgt=1024` 时 `prefix=seq-1024<0`，`bound[prefix:]=seq` 越界写 heap，gdb 确认 `Dit::forward` 中 `free(): invalid size` / SIGABRT | 改为 `is_img = (r < s_vlm) ? (mask[r]!=0) : true`；同步修 golden 生成器并重生成；加 `qwenimage_dit_plan_packs_target_when_s_vlm_small` 单测 | `72642a7` |
| 5 | 真实 latent 1024 token 下 Qwen/MOSS 多头注意力单线程极慢（MOSS 4 步旧实现 1:49:30） | 多头注意力 `#pragma omp parallel for`（每 head 独立 scores）；Qwen/MOSS GEMM 按输出列 64 分块并行，VAE/conv/groupnorm 外层并行；CMake 可选链接 OpenMP | `a8a2f48`、`c27c597`、`b37981d` |
| 6 | 线性层内积标量单累加链受 FMA 延迟限制；MOSS 4 步 26:23 → 进一步向量化 | 四路独立累加（`62b05f7`）；随后改用 `#pragma omp simd reduction` 点积向量化（`0578ca2`），小 shape 保留原顺序保证精确单测 | `62b05f7`、`0578ca2` |
| 7 | 实测脚本与作业入口缺失/传参错误 | 新增 `cluster_image_bench.sh` 单作业双模型 runner 与 `cluster_image_job.sh` qjob 入口；修复 `cluster_real_run.sh` MOSS 参数；做题阶段 `[timing] load_s/generate_s/save_s/total_s` 日志 | `a8a2f48`、`5057f44`、`23985b6` |

其他核对（未改动或已确认）：
- MOSS DiT 真实输出投影键名是 `proj.o.weight`（`proj.out.weight` 不存在），C++ 读 `proj.o` 正确。
- MOSS VAE `bn.running_mean/var` 形状为 `[128]`（不是 `[32]`），`denorm` 对 C=128 不越界；管线先 `denorm` 再 `unpatch` 到 32 通道。
- Qwen tokenizer `post_processor` 是 ByteLevel、无 TemplateProcessing，`bos_token=null`、`add_bos_token=false`、`eos_token=<|im_end|>`；C++ `encode(text,false)` 与 Python 默认一致。
- 真实 MOSS/Qwen 的 `[timing] load_s` 显示近 0，是因为管线构造时只保存路径、权重在 `generate` 首次前向/编码时懒加载；总耗时以 `/usr/bin/time -v` 的 `Elapsed` 为准。

## 4. 真机实测结果（512×512，prompt=`a red fox in snow`，seed=7，4 步）

### 4.1 MOSS-Image（`multistep2`，4 步）——已成功出图

| 作业/代码版本 | 作业 ID | 状态 | Elapsed | User time | System time | MaxRSS (KB) | 输出/校验 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 旧版（无注意力并行/无点积向量化）`imgbench20261220b` | 6477 | PASS | **1:49:30** | 71785.74 s | 282.32 s | 52,031,548 | 512×512 PNG，769 KB，sha256 `26e33f8d29f85e69632b8b06646f4cf8de32b644195b24fe67a0d8fdc1d376aa` |
| 注意力并行+分块 GEMM（无四路累加/无 SIMD）`mossopt1` | 6482 | PASS | **26:23.12** | 72754.02 s | 187.75 s | 52,029,772 | 同版本数值：与旧版字节级同 sha256 `26e33f8d…` |
| 四路累加+注意力并行 `mossfast1` | 6484 | PASS | **17:54.72** | 35090.51 s | 313.85 s | 52,031,704 | 512×512 PNG，769 KB，sha256 `77d373213e75c715fe8cc4812c694b9255ef1fad4d80cf23b2f28052deeb27d0`（浮点归约顺序不同，像素统计与旧版一致到小数点后 1 位） |

- 提速：注意力并行相对旧版约 **4.15×**（1:49:30 → 26:23）；四路累加再约 **1.47×**（→ 17:55）；总相对旧版约 **6.1×**。
- 产物：`cpp/docs/real-bench/moss_512x512_4step.png`、`moss_512x512_4step.time`、`mossfast_512x512_4step.png`、`mossfast_512x512_4step.time`。
- 备注：`mossopt1` 与旧版 sha256 完全一致，说明“按 head 并行/按输出列分块”未改变数值结果；`mossfast1` 因累加顺序变化单纯哈希改变，像素统计一致（mean≈[124.8,119.7,107.3]，std≈[75.7,74.6,74.3]）。

### 4.2 Qwen-Image（`euler`，4 步）——已成功出图

| 作业 | 作业 ID | 结果 | 说明 |
| --- | --- | --- | --- |
| `imgbench20261220a` | 6476 | 失败 | tokenizer `model.merges` 为成对数组，抛 `JSON value is not a string`（已由 `56b3861` 修复） |
| `imgbench20261220b` Qwen 阶段 | 6477 | FAILED | 2:03.12 后 `free(): invalid size` / SIGABRT，MaxRSS 66,589,472 KB；根因为纯文本 plan 负前缀越界（`72642a7`） |
| `qwenfix1` | 6480 | TIMEOUT | 修复 plan 后单线程注意力超过 30 分钟限制；证明需并行注意力 |
| `imgopta1` | 6481 | TIMEOUT（1:00:01） | 含 plan 修复 + 注意力并行但无点积向量化，未在作业窗口内完成 |
| `qwenfast1`（四路累加 + 注意力并行） | 6483 | **PASS** | **Elapsed 1:05:17，User 280280.21 s，System 61.65 s，MaxRSS 123,511,824 KB（约 117.8 GiB）**；输出 `qwenimage.png` 512×512 RGB PNG，787,072 字节，sha256 `2cc692f858cc976c4877322911b61aaf24d958e085e74ac53777cf88d26d63e9` |
| `qwenfast2`（OpenMP SIMD reduction） | 6485 | CANCELLED | 已在 `qwenfast1` 拿到 512×512 4 步完整结果后取消，释放节点以便清理；SIMD 优化保留在 HEAD `0578ca2` 且本地 185 测试通过 |

- `[timing]`：`generate_s=3915.1`、`save_s=0.0096`、`total_s=3917.17`（`load_s=2.06e-06` 为懒加载计时口径，权重实际加载计入 generate）。
- 产物：`cpp/docs/real-bench/qwen_512x512_4step.png`、`qwen_512x512_4step.time`。
- 性能结论：Qwen-Image-2.1 在 96 线程 Xeon Gold 6330 上 512×512 4 步约 65 分钟，推算有效算力约数十 GFLOPS 级；
  MaxRSS 约 117.8 GiB（真实权重按 fp32 解压入内存），需大内存节点；`imgopta1` 超时说明未向量化版本对 60 分钟级窗口不可靠。

## 5. 真实出图质量审计（重要）

- MOSS 两个独立版本（`mossopt1` 与 `mossfast1`）都生成合法 512×512 8-bit RGB PNG（PIL 可读，769 KB）：
  - 像素均值约 `[124.8, 119.7, 107.3]`（0–255），RGB 标准差约 `[75.7, 74.6, 74.3]`；
  - 水平相邻像素平均绝对差约 `18.3/255`（偏高，典型自然图像通常个位数），目视为高频彩色噪声，**不能辨认出 “a red fox in snow” 语义内容**。
- 因 `mossopt1` 与旧版输出字节级相同、`mossfast1` 仅数值归约顺序不同且统计一致，可排除“OpenMP 并行/累加顺序导致画质问题”；这是移植链路中尚未对齐的语义/数值问题（优先怀疑：MOSS VAE 解码/反白化通道口径、DiT 文本条件/调制或采样 sigma 口径、4 步 `multistep2` 与真实模型训练步数/CFG 设定不匹配；`skip_layer` 默认是否 22 也需与 Python 参考确认）。
- Qwen-Image 输出同样为合法 512×512 8-bit RGB PNG（787,072 字节，sha256 `2cc692f8…`），但目视为大面积紫色/绿色块状抽象图：
  - 像素均值约 `[149.1, 91.4, 164.9]`，RGB 标准差约 `[21.0, 43.7, 53.6]`，水平相邻平均绝对差仅 `1.9/255`（低高频细节、以低频色块为主），unique colors 51,081；
  - 同样无法辨认 “a red fox in snow” 语义内容。`qwenfast1` 为确定性单分支（guidance=1.0，无 CFG），噪声/色块不是随机种子不确定或并行竞争导致（管线本身确定性、回归测试覆盖两次前向一致）。
- 结论：**两套模型均已跑通真实 checkpoint 加载 → tokenizer → 文本塔 → DiT 采样 → VAE 解码 → 512×512 PNG 落盘的完整工程链路，并产出非退化、可复现的 PNG；但语义画质均未达标（MOSS 噪声状、Qwen 紫绿块状），属于剩余移植对齐缺口，不能当作“正确出图”宣传。** 后续应优先拿 Python 参考对同一 seed 分阶段导出 text ctx / DiT 输入输出 / VAE latent 逐张量对拍（尤其两模型各自 VAE 解码口与 DiT 条件注入路径）。

## 6. 可复现命令

### 6.1 集群作业（单模型快速复现）

```bash
# 在 platform/scow/tools 下用 Python312：
python qjob.py qwenfast2 --script <stage>/run.sh \
  --tree <stage>/coffin:coffin --local-dir <stage>/qjob \
  --gpus 8 -c 96 -t 120 --no-wait

# run.sh 核心：
export MODEL_DIR=$HOME/coffin-work/models/Qwen-Image-2.1
export OUT=$JOB_DIR/bench_out/qwenimage.png
export PROMPT="a red fox in snow" SIZE=512x512 STEPS=4 SOLVER=euler SEED=7
export JOBS=96 OMP_NUM_THREADS=96 EXTRA_ARGS="-DCOFFIN_NATIVE=ON"
bash $JOB_DIR/coffin/cpp/docs/cluster_real_run.sh qwenimage

# MOSS 将 MODEL_DIR 换成 $HOME/coffin-work/models/MOSS-Image-SFT，
# SOLVER=multistep2，并调用 cluster_real_run.sh mossimage。
```

### 6.2 双模型单作业 runner

`cpp/docs/cluster_image_job.sh` 作为 qjob `run.sh`，通过 `cluster_image_bench.sh` 依次跑 Qwen + MOSS，
输出 `qwen.png`、`moss.png`、`*.time`、`*.record`、`host_info.txt`、`summary.txt`。
实测 `imgopta1` 在 1:00:01 被 TIMEOUT（该次作业实际只获得约 60 分钟窗口）；`qwenfast1` 以 `-t 120` 运行 1:05:17 成功。长耗时模型建议拆成单模型作业并确认 `-t 120` 生效。

### 6.3 本地构建与全量回归

```powershell
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++
cmake --build cpp/build
$env:COFFIN_TEST_TMP = "$env:TEMP\coffin-test-run"
cpp/build/bin/coffin-tests.exe
```

实测：`185 passed, 0 failed`（tokenizer 14、qwenimage 13 含 plan/gate/tiled GEMM 回归全部通过）。

## 7. 未实现 / 明确报错的缺口（保留）

1. Qwen3-VL 视觉塔、patch merger、图像槽位与真实 i2i：纯文本路径可用；视觉入口显式抛错，不静默降级。
2. 多余视觉塔权重（Qwen text 352 个视觉/lm_head 键、MOSS text 333 个 visual 键）未加载，不影响 t2i。
3. 当前图像推理为纯 CPU；集群作业分配了 BI-V100 GPU 但 C++ 图像管线尚未接 GPU kernel，512×512 4 步耗时在分钟到小时级。
4. 真实权重数值逐阶段对拍（text → dit → vae 与 Python 参考）：已完成形状/配置/patch 级核对与若干阻塞 bug 修复，但 MOSS 输出画质噪声问题表明仍需逐阶段张量对拍。
5. 权重整体入内存（MOSS 约 50 GiB / Qwen 约 64 GiB RSS），尚未做逐层 mmap/按需加载；内存较小机器需注意 OOM。