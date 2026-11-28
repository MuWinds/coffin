# TP4 上的批解码与视觉

Occamy-1.0（Qwen3.5 架构的 MoE，W8A8，四卡张量并行）此前只能一条一条地跑、也看不了
图：`tools/launch_occamy_tp4.sh` 明确写着 `--max-num-seqs 1 --no-vision`。这份文档记录
「为什么以前不行」以及补上这两条之后引擎遵守的契约。

## 1. 批解码

### 以前为什么串行

TP 的每层归约原来走 CPU Gloo。多个生成线程同时收请求时，一条请求的归约和另一条的
会被交错进同一个集合序列，四个 rank 自己都分不清哪次 `all_reduce` 对应哪一步——所以
服务层用 `_concurrent_parallel()` 把 TP 判成「不许并发」，广播循环等整条生成跑完才收
下一条。`--max-num-seqs` 因此形同虚设：调度器里永远只有一条 `running`。

最近一次改动把四卡归约搬进了设备内存（`models/qwen35/ep.py:P2pReduce`，
`parallel.init_p2p`）：每层一次 `~20 us` 的核内 all-to-all，主机不参与，轮次由核自己
按 `round` 计数。生成期于是完全不碰 Gloo——判据变了，结论也要跟着变。

### 现在怎么并发

* `serving/runtime_transport.py:_concurrent_parallel()`：`tp` 只有在
  `parallel._p2p is not None` 时才算并发。`COFFIN_TP_COLLECTIVE=gloo`、world 不是 4、
  或启动自检失败退回 CPU 归约时，行为与以前完全一样（串行）。
* `_tp_worker()`：非 0 rank 收到广播后把生成丢进线程，但**先等这条请求真的进了本地
  调度器**（`handle` / `stream_chat` 的 `on_submitted` 回调）再回去收下一条广播。这条
  提交门是批组成一致的前提：没有它，两条请求的提交线程谁先拿到引擎锁全看运气，四张
  卡上「这一批里有哪几行」就会分叉，而 P2P 归约一轮只认一个载荷形状。
* 提交本身发生在引擎锁内（`_submit` 与 `step()` 共用一把锁），所以准入天然落在步
  边界上；同一刻到达的几条请求会被 `_schedule_chunked._admit` 一起准入，
  `prefill_group` 一次前向跑完它们，之后 `_decode_batch` 按桶宽度一起解码。

### 契约（改这块代码前先读）

1. **批组成必须逐行一致**。归约的载荷是 `[rows, hidden]`，四张卡的行数、行内容都得
   一样；P2P 核按 `round` 自旋等对端，错位不是报错而是死等或读错槽位。
2. **静态批与非批逐位一致**。`models/qwen35/batch.py` 的模块约束：`linear_m` 的第 `r`
   行必须等于单条解码对 `x[r]` 的结果。批和非批给出不同 token 就是 bug，不是「近似」。
3. **输出头只能是 `lm_head`**。`prefill_group` 在 `n in (2, 4, 8)` 时走一次批处理
   GEMV；occamy 的输出头是独立的（`head_is_tied=False`），拿 `embed` 矩阵算出来的
   logits 形状正确、内容却是另一份权重。这个错只在两条以上请求被分组预填充时出现，
   单条路径走的是 `logits()`，测不出来。
4. **`COFFIN_TP_ROWS`（默认 2048）是单次归约的行上限**。批解码的行数远小于它；
   分组预填充的 `Σ tokens` 受 `--max-num-batched-tokens`（默认 2048）约束，正好卡在
   同一个数上。调大预填充预算时要把这个上限一起调，否则那一步会退回 Gloo。

### 代价

MoE 的分组核在 `rows < 64` 时按「一行一读权重」的方式跑：4 条并发 = 32 个专家槽位，
同一专家的权重会被按行重读，所以**专家那部分字节没有被摊薄**。批的收益主要来自
注意力/dense 投影、共享专家、路由和跨卡归约这些「一步一次」的部分，以及多个请求被
交错推进。单条基线是 19.5 ms/步（`fff2682` 的读数）；4 条并发的步时不会是 1/4，聚合
吞吐以 `tools/probe_occamy_concur.py` 的 `agg_tok_s` / `speedup` 为准，不要用理论值
代替读数。`--max-num-seqs 8` 让专家槽位达到 64、切到按专家扫行的内核，但显存要付
双份 KV 池；先按 4 上，量过再决定。

## 2. 视觉

以前起不来的直接原因是**产物里没有视觉张量**：`occamy-1.0-W8A8-nk/quant_index.json`
里 `"vision": false`、`skipped_vision_tensors: 333`，`quant_disk.py` 不带
`--include-vision` 时只写文本参数。现在：

```sh
python3 tools/quant_disk.py --checkpoint $HOME/models/occamy-1.0 \
        --out $HOME/models/occamy-1.0-W8A8-nk --layout nk --include-vision
```

`--include-vision` 把 `model.visual.*` 按 **bf16 dense** 写进产物（不是 int8）。
TP 加载器只切文本参数（`parallel.shard_weight` 对 `model.visual.` 直接原样返回），
每个 rank 因此拿到一座完整的塔，自己编码图像、自己算嵌入——视觉侧没有任何跨卡归约，
四份嵌入逐位相同，预填充行才对得上。

* 显存：这座塔（27 层、hidden 1152、inter 4304）约 **0.87 GiB/rank**，四卡各一份，
  文本权重 9.29 GiB/rank，KV 池按时长另算。
* `--vision-int8` 与 TP 互斥：产物里的视觉权重是 dense 的，硬开只会在加载时被
  `models/qwen35/weights.py` 拒绝，报错里写了改法。
* 启动脚本先查 `quant_index.json` 的 `vision` 字段，缺了直接 `exit 67` 并打印
  re-quantise 命令，比起完四个 rank、读完 9 GiB 再崩便宜得多。
* `--no-vision` 依然可用：把 `OCCAMY_VISION=0` 传给脚本，图片请求回 503。

## 3. 跑与验证

```sh
bash tools/launch_occamy_tp4.sh                    # 批 4 + 视觉，跑完冒烟/并发/视觉探针
OCCAMY_BATCH=8 bash tools/launch_occamy_tp4.sh     # 8 行批（KV 池随之翻倍）
OCCAMY_BATCH=1 OCCAMY_VISION=0 bash tools/launch_occamy_tp4.sh   # 回到旧的串行纯文本
```

判读只看三样：

| 读数 | 在哪 | 期望 |
| --- | --- | --- |
| `p2p combine ready: world=4 rows=...` | rank0 启动日志 | 在，才谈得上并发；退回 gloo 时服务自动串行，不会算错 |
| `batch=4` / `decode_capacity=4` | `ping` | 与 `--max-num-seqs` 一致 |
| `identical=true` + `speedup>1` | `probe_occamy_concur.py` | 贪心输出逐 token 相同；speedup 是实测，不承诺具体倍数 |

2026-11-27 在 `gpu-node-06` 的 3/4/5/6 四张 BI-V100 上跑通的读数（产物
`occamy-1.0-W8A8-nk-vision`，`OCCAMY_BATCH=4 OCCAMY_VISION=1`）：

- 启动：每卡 `weights 70.3s`、`gpu_after_load=10.45 GiB`、`vision=fp16 (max 1048576 px, 4 imgs)`，
  rank0 有 `[tp] p2p combine ready: world=4 rows=2048 hidden=2048 (self-test ok)`
- `ping`：`batch=true`、`decode_capacity=4`、`vision=true`、`vision_int8=false`
- 并发：4 条 16 token，墙钟 1.13 s、`agg_tok_s=56.6`（单条基线 42.5）、`speedup=1.33`、`identical=true`
- 视觉：一张 512×512 PNG → `n_images=1`、`image_tokens=256`、`prefill_ms=244`、`vision_roundtrip=true`

**1.33× 不是配置没生效**：decode 一步只有 `B*top_k`（4×8=32）行，远小于 `4*experts`，
MoE 仍按行重读权重，摊薄的只有注意力/dense/共享专家/路由和四次归约。想让倍数上去得动
MoE 那条按行路径，不是调 `--max-num-seqs`。

## 4. 排障

| 症状 | 先看什么 |
| --- | --- |
| 四路并发总墙钟正好是单条的 4 倍 | 启动日志有没有 `p2p combine ready`；`COFFIN_TP_COLLECTIVE` 是否被设成 `gloo` |
| 并发后输出开始「越写越不像话」 | 视觉权重有没有被误切（`shard_weight` 的 `model.visual.` 分支）；`head_is_tied` 对应的输出头 |
| `checkpoint has no vision tensors` | 产物没带 `--include-vision`；重跑 `quant_disk.py` |
| 卡在 `[serve] ... was not admitted within ...` | 某条请求没进调度器（渲染/图像解码失败），服务会主动停，避免 rank 错位；上限由 `COFFIN_SUBMIT_GATE_S`（默认 120 s）控制 |
| 吞吐随 `--max-num-seqs` 增大反而下降 | 行数超过 64 后 MoE 走另一条内核；对比 `agg_tok_s`，别混着调 KV 池 |
| 日志停在 `--- quantise ---` / `--- warm ---`，一行不涨，`ixsmi` 里 GPU util 100% 但没有任何进程在算 | 那张卡的驱动卡死在 `cudaStreamCreate` 里（进程在 nanosleep 空转，`ps` 的 wchan 是 `hrtimer_nanosleep`）。同机箱里坏的可能不止一张：脚本已逐卡建流实测、只挑健康的，日志里的 `DEAD_CARD=<i>` 就是坏的那些。掉到这种卡上时 `import backends`、`ping` 客户端也会一起卡，所以可见卡必须钉成 `CARDS[0]` |
| 启动日志 `ENGINE=.../coffin-work`（少了 `<tag>/coffin`） | 经 `qjob.py` 投递时脚本落在载荷根、引擎树在它旁边的 `coffin/`；`launch_occamy_tp4.sh` 按 `$HERE/coffin/tools` 是否存在判布局，其余脚本照同样的写法 |
