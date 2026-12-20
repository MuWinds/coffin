# Qwen-Image / MOSS-Image 真实大权重联调报告

> 分支：`wt/image`（独立 worktree，未改动主工作树）
> 范围：C++ 扩散管线（`cpp/src/qwenimage_*`、`cpp/src/mossimage_*`、`cpp/tools/coffin-{qwenimage,mossimage}.cpp`）的真实 checkpoint 加载路径、可落地功能缺口、单测与集群实测。
> 参考实现（只读）：主工作树 `coffin/models/qwenimage/**`、`coffin/models/mossimage/**`。

## 1. 结论摘要

| 项 | 状态 | 说明 |
| --- | --- | --- |
| 多分片 safetensors 自动发现 | ✅ 已实现 | 支持 `model.safetensors.index.json`（HF 分片映射）+ 目录松散 `*.safetensors` glob 兜底，去重排序 |
| 权重键名前缀 / 布局兼容 | ✅ 已实现 | `model.` 前缀/剥除别名解析；稠密权重回退到别名；Qwen 文本塔键前缀保持与夹具一致 |
| 配置字段兼容 | ✅ 基本兼容 | 文本塔支持 `text_config` 嵌套；缺字段走默认值；DiT/VAE 字段对齐 Python 参考 |
| Tokenizer 路径 | ✅ 已补齐 | 根目录 / `tokenizer/` / `text_encoder/` / `processor/` 多路径回退（Qwen、MOSS） |
| MOSS `skip_layer` 实际跳过 | ✅ 已实现 | 条件分支跑全部块，无条件分支跳过指定块；新增层跳过量产测试 |
| MOSS `multistep2` 采样器 | ✅ 已接入 | 二阶外推步公式落库；管线/CLI 可选 `euler` / `multistep2`，维护上一步速度 |
| Qwen-Image 负向提示 / CFG | ✅ 已实现 | `PipelineParams.negative_prompt` + `guidance`；负向条件按行对齐后双分支合成；CLI `--negative` / `--guidance` |
| Qwen3-VL 视觉塔 / patch merger / 图像槽位 | ❌ 未实现 | 文本塔纯文本路径可用；图像特征入口显式抛错，不静默出垃圾（见 §6） |
| 真实大权重端到端出图 | ⛔ 阻塞 | 本机无权重、无 GPU；远端集群会话 401 过期（§4）。已产出可直接在集群执行的脚本（§5） |
| 单测 | ✅ 134 通过 | 基线 127 + 新增 7（分片加载、分片 fixture 拆分、别名、层跳过、multistep2、CFG 路径） |

## 2. 模型结构 / 权重清单核对

### 2.1 目录布局（与 Python 参考、夹具一致）

```
<model_dir>/
├── transformer/            # adaLN DiT
│   ├── config.json
│   └── model.safetensors    # 或 model-00001-of-0000N.safetensors (+ index.json)
├── text_encoder/            # 文本塔
│   ├── config.json          # 可嵌套 text_config
│   └── model.safetensors
├── vae/
│   ├── config.json
│   └── model.safetensors
├── scheduler/scheduler_config.json   # Qwen 调度器配置
└── tokenizer.json           # 或 tokenizer/ tokenizer.json
```

### 2.2 已核对的权重键名（夹具键即真实命名）

**Qwen-Image DiT**（`transformer/model.safetensors`，扁平无前缀）：
`img_in.weight`、`txt_in.in_layer.weight`、`txt_in.out_layer.weight`、
`txt_in.text_norm.weight`、`time_text_embed.timestep_embedder.linear_{1,2}.weight`、
`modulation.1.weight`、`norm_out.linear.weight`、`proj_out.weight`、
`transformer_blocks.{i}.attn.{to_q,to_k,to_v,to_out.0,norm_q,norm_k}.weight`、
`transformer_blocks.{i}.img_mlp.{proj,gate_layer,out}.weight`。

**Qwen-Image 文本塔**（`text_encoder/model.safetensors`）：
`model.language_model.embed_tokens.weight`、
`model.language_model.layers.{i}.input_layernorm.weight`、
`...self_attn.{q,k,v,o}_proj.weight`、`...self_attn.{q,k}_norm.weight`、
`...mlp.{gate,up,down}_proj.weight`、`...post_attention_layernorm.weight`。

**MOSS-Image DiT**（`transformer/model.safetensors`）：
`final_linear_video.weight`、`final_norm_video.weight`、
`layers.{i}.{norm1,norm2}.weight`、`layers.{i}.proj.{k,out,ffn_up_gate,ffn_down}.weight`、
`layers.{i}.k_norm.weight`。

**MOSS-Image 文本塔**（`text_encoder/model.safetensors`）：
`language_model.embed_tokens.weight`、`language_model.norm.weight`、
`language_model.layers.{i}.{input_layernorm,post_attention_layernorm}.weight`、
`...mlp.{gate,up,down}_proj.weight`、
线性注意力块 `...linear_attn.{in_proj_qkv,in_proj_z,in_proj_b,in_proj_a,out_proj,conv1d,A_log,dt_bias,norm}`，
全注意力块 `...self_attn.{q,k,v,o}_proj.weight`、`...self_attn.{q,k}_norm.weight`。

### 2.3 配置字段兼容

| 塔 | 读取字段（缺省回退） | 嵌套兼容 |
| --- | --- | --- |
| Qwen 文本塔 | `hidden_size`、`num_attention_heads`、`num_key_value_heads`、`head_dim`、`num_hidden_layers`、`rms_norm_eps=1e-6`、`rope_theta=10000` | `text_config` 子对象优先，否则根对象 |
| MOSS 文本塔 | `hidden_size`、`num_attention_heads`、`num_key_value_heads`、`head_dim`、`linear_num_key/value_heads`、`linear_key/value_head_dim`、`intermediate_size`、`rope_parameters.rope_theta`、`rms_norm_eps`、`layer_types`、`partial_rotary_factor=0.25` | `text_config` 子对象优先；`rope_parameters` 子对象优先 |
| Qwen DiT | `num_attention_heads`、`attention_head_dim`、`num_layers`、`in_channels`、`context_in_dim`、`norm_eps=1e-6`、`rope_theta=10000` | 顶层 |
| MOSS DiT | `dim`、`ffn_dim`、`num_heads`、`num_layers`、`text_dim`、`freq_dim`、`latent_channels`、`rope_base=10000` | 顶层 |

> 说明：真实 Qwen-Image 文本塔若整体套一层 `model.` 命名空间，别名解析会把请求键映射到实际存储键（见 §3.2）。尚未在真实 checkpoint 上逐键对拍；这是上集群后的首要核对项。

## 3. 本次已实现 / 修复

### 3.1 多分片 safetensors 发现（`src/safetensors.cpp`）

- 新增 `model.safetensors.index.json` 解析：读取 `weight_map`，收集去重后的分片文件名，分片必须在目录内存在才纳入。
- 保留松散 `*.safetensors` glob 作为兜底；两类来源合并、去重、排序。
- 真实分片命名（`model-00001-of-0000N.safetensors`）与单文件 `model.safetensors` 都覆盖。

### 3.2 权重别名解析（`src/weights.cpp`、`src/ops.cpp`）

- `WeightStore::find_dense_alias(name)`：依次尝试 `name`、`model.`+`name`、剥除前导 `model.`。
- `WeightStore::dense / tensor` 与 `LinearWeight::from_store` 统一走别名回退；找不到时给出明确缺失键报错，不返回空张量。
- Qwen 文本塔/DiT 加载经 `qwen_dense` 复用同一别名面。

### 3.3 MOSS `skip_layer` 真跳过（`src/mossimage_dit.cpp`、`src/mossimage_pipeline.cpp`）

- `MossImageDit::forward(latent, sigma, ctx, skip_layers={})` 新增跳过集合；层循环按 0 基索引跳过指定块。
- 管线 `sample`：条件分支传空集合；无条件分支（uncond）传 `{skip_layer}`（`skip_layer < 0` 关闭）。与 Python `forward_pair_dev` 语义一致——cond 跑全部块，uncond 跳块。

### 3.4 MOSS `multistep2` 采样器接入（`src/mossimage_scheduler.cpp`、`src/mossimage_pipeline.cpp`）

- 二阶外推步：`x_{t+1} = x_t + h·v_t + coef·(v_t - v_{t-1})`，`coef = h²/(2·h_prev)`；首步无上一步速度时退化为 Euler。
- 管线维护 `v_prev` 并传入调度器；`MossImagePipelineOptions.solver` 与 CLI `--solver {euler,multistep2}` 暴露选择。

### 3.5 Qwen-Image 负向提示 / CFG（`src/qwenimage_pipeline.cpp`、工具）

- `PipelineParams` 新增 `guidance`（默认 1.0，关闭引导）与 `negative_prompt`。
- `t2i` 编码负向条件；按条件序列行数对齐（不足补零、超出截断），避免 DiT 计划越界。
- 采样循环双分支：`v = v_uncond + guidance·(v_cond - v_uncond)`；引导 ≤1 或负向为空时保持单分支，与 Python t2i 路径一致。
- CLI `coffin-qwenimage` 新增 `--negative <text>`、`--guidance <f>`。

### 3.6 Tokenizer 路径回退（Qwen `src/qwenimage_prompt.cpp`、MOSS `src/mossimage_pipeline.cpp`）

- Qwen 依次查找：`tokenizer.json`、`tokenizer/tokenizer.json`、`text_encoder/tokenizer.json`、`processor/tokenizer.json`。
- MOSS 依次查找：`tokenizer/tokenizer.json`、`tokenizer.json`、`text_encoder/tokenizer.json`、`processor/tokenizer.json`；全找不到时抛明确错误。

### 3.7 测试临时目录可重定向（`tests/test_util.hpp`）

- 新增 `test_tmp_root() / test_tmp_path()`，读取环境变量 `COFFIN_TEST_TMP`；未设置时回退系统临时目录，行为与历史一致。用于在受限沙箱里把临时产物落到项目内可写目录（见 §5.1）。

## 4. 阻塞证据（本机 / 集群）

### 4.1 本机环境

- CPU：4 核；内存：约 16 GB；**无 GPU**（本地无 CUDA / BI-V100 驱动）。
- 权重：在用户目录、`C:\models`、仓库内递归检索，**未发现** `Qwen-Image*` / `MOSS-Image*` 真实 checkpoint；仓库内 `.safetensors` 仅为 `tests/fixtures/*_tiny` 与既有离线量化临时产物。

### 4.2 远端集群（BI-V100，SCOW）

按 `platform/scow/USAGE.md` 在 `platform` 目录下用 anaconda Python 调用：

```text
$ python -m scow verify
cookies : EXPIRED / not accepted
hint    : run `python -m scow login` to refresh them

$ python -m scow ls ~
error: [401 HTTP_ERROR]
```

- 会话 cookie 已过期，文件列表接口返回 **401 HTTP_ERROR**；`verify` 报 **EXPIRED / not accepted**。
- 按任务约束未走扫码登录、未反复重试无效认证；因此**未能在集群编译并用真实大权重出图**。
- 集群规格（来自 `platform/scow/README.md` §1，未在本次会话复核）：单节点 110 核 / 480 GB / 8 卡 BI-V100（32 GB 标称）；登录节点无 GPU 驱动，算卡作业必须提交到 `TRAIN` 分区。

### 4.3 阻塞结论

| 缺口 | 是否可在本机闭环 | 原因 |
| --- | --- | --- |
| 真实权重加载/分片对拍 | 否 | 本机无 checkpoint；集群鉴权 401 |
| 真实分辨率出图、显存/时延实测 | 否 | 无 GPU、无权重；集群不可达 |
| 视觉塔/patch merger/图像槽位 | 否 | 依赖真实图像特征与权重，需集群+样例图 |

## 5. 可复现命令

### 5.1 本地 CPU 构建与全量测试（Windows MinGW g++）

```powershell
$env:PATH = "C:\msys64\ucrt64\bin;$env:PATH"
cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++
cmake --build cpp/build
# 受限沙箱把测试临时目录重定向到项目内可写目录（普通机器可省略该变量）
$env:COFFIN_TEST_TMP = "$PWD\cpp\build\tmp"
cpp/build/bin/coffin-tests.exe
```

实测结果：**134 passed, 0 failed**（基线 127 + 新增 7）。

### 5.2 集群真实权重冒烟（脚本：`cpp/docs/cluster_real_run.sh`）

前置：先通过 `python -m scow login` 刷新会话（当前 401），再把本 worktree 的 `cpp/` 同步到集群（`platform/scow/tools/sync.py` 或 `qjob.py` 的 tar 载荷）。

```bash
# Qwen-Image 最小分辨率
MODEL_DIR=/data/home/<学号>/models/Qwen-Image-2.1 \
PROMPT="a red fox in snow" NEGATIVE="blurry" SIZE=512x512 STEPS=4 \
SOLVER=euler SEED=7 OUT=$HOME/coffin-work/qwen_out.png \
bash cpp/docs/cluster_real_run.sh qwenimage

# MOSS-Image，multistep2
MODEL_DIR=/data/home/<学号>/models/MOSS-Image \
PROMPT="a cat" SIZE=512x512 STEPS=20 SOLVER=multistep2 \
SEED=7 OUT=$HOME/coffin-work/moss_out.png \
bash cpp/docs/cluster_real_run.sh mossimage
```

脚本会：缺二进制时先 Release 构建 → 运行对应工具 → 记录 `/usr/bin/time -v` 的 Elapsed / Maximum resident / User / System time → 输出 PNG 的 `sha256sum` 与 `file` 校验。

> 提交到集群作业时，按 `platform/scow/README.md` §3：作业 `command` 只能是一行 `bash /绝对路径/run.sh`；脚本走 tar 载荷上传，避免网关把含 `/bin/bash` 字面量的文件存成 0 字节。

### 5.3 单测过滤（`coffin-tests` 接受子串）

```powershell
coffin-tests.exe image_checkpoint   # 分片 index.json / 松散 glob / 别名
coffin-tests.exe mossimage          # 层跳过 + multistep2
coffin-tests.exe qwenimage          # 含 CFG 负向路径
```

## 6. 未实现 / 明确报错的缺口

1. **Qwen3-VL 视觉塔、patch merger、图像槽位**：文本塔纯文本编码可用；传入图像特征时 `TextEncoder::encode` 抛 `vision tower / image features are not implemented (P1)`。
2. **Qwen i2i 条件**：当前为简化路径（VAE latent 条件），图像槽位掩码全假；缺少视觉塔产出的 patch 特征。真实 i2i 需补 §1 视觉塔链路。
3. **视觉塔 / 图像槽位不做静默降级**：相关入口在未实现时显式抛错，不会输出无依据的图像。
4. **真实权重逐键对拍未做**：别名、分片、配置兼容已落到代码与夹具单测，但需在集群拿到真实 checkpoint 后，按 §2.2 键名清单逐张量核对形状/数值（参考 Python `models/qwenimage/check.py` 的阶段对拍）。
5. **权重仍整体入内存**：当前加载路径把命中分片的张量全部解码进 `WeightStore`；MOSS `skip_layer` 只省计算不省显存。逐层/按需加载、跳块权重不驻留仍是 P2 优化项。

## 7. 新增单测清单（`cpp/tests/test_image_checkpoint.cpp`）

| 用例 | 覆盖点 |
| --- | --- |
| `image_checkpoint_index_json_finds_all_shards` | index.json `weight_map` 枚举多分片；张量数值回读正确 |
| `image_checkpoint_loose_two_shards_glob` | 无 index 时松散 glob 合并两个分片 |
| `image_checkpoint_real_fixture_split_into_shards` | 既有 MOSS tiny 权重拆两分片 + index.json，重载后键集合与逐元素数值一致 |
| `image_checkpoint_model_prefix_alias` | `model.` 包裹键经别名解析命中，数值一致 |
| `mossimage_skip_layer_bypasses_block` | 跳过第 0 块改变速度场；空跳过集合与全前向确定性一致 |
| `mossimage_multistep2_second_order_step` | 首步 Euler；二阶外推系数/公式与手算一致；与 Euler 结果有别 |
| `qwenimage_cfg_negative_prompt_runs` | 负向编码 + CFG 双分支可出图；同种子结果确定性；非平直输出 |

## 8. 后续步骤（上集群后按序执行）

1. `python -m scow login` 刷新会话，`verify` 通过后 `ls ~` 确认可达。
2. 同步 `cpp/` 到集群，按 §5.2 跑 Qwen-Image / MOSS-Image 最小分辨率冒烟，记录时延、RSS、输出校验和。
3. 用真实 checkpoint 逐键核对 §2.2 清单：形状、dtype、前缀/转置；补别名未覆盖的真实命名。
4. 对齐调度器 sigma 网格与 VAE 归一化口径；与 Python 参考分阶段对拍（text → dit → vae）。
5. 再评估视觉塔 / patch merger / 图像槽位移植（Qwen i2i 与多模态条件的前置）。
