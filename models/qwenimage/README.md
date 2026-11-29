# Qwen-Image-2.1（纯 cxrt 推理）

文生图（T2I）与图生图（I2I / 指令编辑），**推理全程不碰 torch**：GEMM 走 `cxrt` 的
张量核心算子面，其余（归一、RoPE、注意力、VAE 卷积与重采样）走本目录自带的
`qwenimg` 内核（`backends/corex/kernels/qwenimg_device.inc` + `abi/qwenimg_abi.cu`）。

## 模块

| 文件 | 职责 |
| --- | --- |
| `text.py` | 文本塔（Qwen3-VL 8B，27 层 + 视觉塔），`Prompt.encode` 出 prompt 嵌入 |
| `dit.py` | 32 层 single-stream DiT：联合序列拼接、块内因果注意力、调制、FFN |
| `vae.py` | Qwen-Image VAE 编码器 + 解码器（3× 上采样链，纯卷积） |
| `sched.py` | 流匹配调度器（`max_image_seq_len=8192` / `max_shift=0.9`，动态位移） |
| `prompt.py` | 分词、图像预处理（SmartResize 到 32 的倍数）、patch 化 |
| `pipeline.py` | `Pipeline.t2i` / `Pipeline.i2i`，惰性装载与释放 |
| `run.py` | 命令行入口 |
| `check.py` | 与 golden 对拍的分段校验 |

## 显存策略

三块权重加起来远超单卡：VAE 1.8 G、DiT 16 G、文本塔 16 G（BI-V100 32 G 只有 31.7 G 可用）。
所以 `Pipeline` **不一次性装全部**：构造时只装 VAE / 分词器 / 调度器，
`text` 与 `dit` 是惰性属性，用完调 `unload_text()` / `unload_dit()`
（内部释放引用后 `eng.trim()` 还池给驱动）。`t2i` / `i2i` 在文本塔编码完立刻卸文本塔。

## 用法

```bash
python -m models.qwenimage.run --model /path/Qwen-Image-2.1 \
    --prompt "a red fox in snow" --size 1024x1024 --steps 4 --out fox.png
python -m models.qwenimage.run --model /path/Qwen-Image-2.1 \
    --prompt "make it winter" --image src.png --out edit.png
```

## 对拍

`check.py` 按段对拍 golden 的中间张量，段可以单独跑：

```bash
python -m models.qwenimage.check --model <root> --dumps <golden out> \
    --stage sched|vae|text|vis|dit|e2e --dev 3 [--full]
```

* `dit`：第 0 步前 8 层逐层、以及最终速度场（rel_rms 3.6e-3 ~ 1.1e-2，bf16 本底）。
* `e2e`：**吃 golden 的初始噪声与 sigmas**，跑完 T2I / I2I 的 4 步采样再比图
  （T2I 平均像素差 1.5/255，I2I 3.3/255）。`--full` 再加跑真实 `Pipeline` 链路（256² 与 1024²）。

`e2e` 依赖 golden 里的 `e2e_probe_*`、`e2e_i2i_*_v2` 逐步 dump；重新生成用
`qwenimg-golden/golden/dump_e2e_probe.py`（探针用 CPU fp32 重跑同一组噪声与 sigmas）。

## 性能（BI-V100 32G，单卡）

| 场景 | 4 步全链 |
| --- | --- |
| 256² T2I（J≈282） | 25.9 s（首步 11.5 s 含 DiT 装载，之后 0.7 s/步，VAE 0.3 s） |
| 256² I2I（同上尺寸） | 30.0 s（多一段条件图的编码） |
| 1024² T2I（J≈4122） | 45.4 s（首步 14.2 s 含装载，之后 4.1 s/步；VAE 解码 3.8 s） |

1024² 的注意力一开始是纯 fp32 CUDA core 的 flash 核，只有 **0.1 TFLOP/s**（2.2 s/层，
4 步要 400 s），而同一张卡 `eng.gemm` 有 **27~30 TFLOP/s**。现在 DiT 注意力改走
分块 GEMM（`attn.py:attn_gemm`：头重排 → 512 行块算 QKᵀ → 掩码+缩放 → 行 softmax
→ P·V），全链 400 s → 77 s，4 步的图与 golden 的像素差反而从 2.6 收到 1.5/255。

剩下的瓶颈是 VAE 解码（37.5 s）——`moss_conv2d` 是「一块一行一通道、每个 FMA 都要
摸显存」的标量卷积，实测只有 ~1 TFLOP/s。改成 **im2col + fp32 GEMM**
（`vae.py:_conv3x3_gemm`：把 9 个偏移版本摊成 K = 9Cin 的 `[rows, K]`，一次
`gemm_f32` 出 `[Cout, rows]`，再带着 bias 写回），解码 37.5 s → **3.8 s**，而数值
仍是 fp32（对拍 rel 5e-6，与原来同量级）。全链因此落到 45.4 s。

`QWENIMG_ATTN=kernel` / `QWENIMG_CONV=old|tiled` 可切回旧实现做对照
（`tiled` 那个分块共享内存的卷积版本实测只有 0.22 TFLOP/s，比标量版还慢，留作反例）。

4 步的 1024² 出图会偏软（模型在 4 步、高分辨率下的固有行为，不是数值问题）：
同一提示词换成 16 步要 **97.7 s**（16 步采样 + 装载 + VAE），细节（毛、沙粒、远景）都出来了。

**这时候装的已经不是算力，而是权重 IO**：45.4 s 里有 ~24 s 是把 31 G 权重从共享存储
搬上卡（文本塔 13.5 s + DiT 10.5 s，约 1.5 GB/s），真正的采样只有 16.4 s。装载按层用
后台线程预读下一层、主线程只做 H2D（`dit._fetch_block` / `text._fetch_layer`），
但这台机器的瓶颈在存储带宽本身。要再快只能把权重放节点本地盘，或让文本塔与 DiT
的权重常驻 host 内存（32 G）——后者能省掉重复读盘，只留 H2D。

## 已知限制

* 视觉塔的稠密注意力上限 2048 token（条件图 ≲720²）；更大的条件图需要换分块实现。
* 注意力核要求 `hd == 128`（Qwen-Image-2.1 的 DiT 就是 32 头 × 128 维），
  其它头维回落朴素核。
