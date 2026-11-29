# bf16 flash attention（BI-V100 / ivcore10）

面向 MOSS-Image 的 joint self-attention：`head dim = 128`、非因果、4K–8K 序列、
24 头、42 层。这份文档记录为什么必须自己写、内核算术上依赖的硬件事实、以及
现在的性能位置。

代码：

- `coffin/backends/corex/kernels/fa_bf16_device.inc` — 设备代码（内核本体）
- `coffin/backends/corex/kernels/abi/fa_bf16_abi.cu` — C ABI 出口
   `coffin_flash_attn_bf16`
- `coffin/cxrt/attn.py` — Python 侧 `AttnOps.flash_attn_bf16`

## 为什么不能用现成的

三个都试过，都不行：

| 路径 | 结果 |
| --- | --- |
| `nvcuda::wmma` 的 bf16 `fragment` | 这套工具链里没有任何 bf16 特化，`fragment<..., __bf16, ...>` 编译失败 |
| 厂商 `cudnnFlashAttnForward` | 只支持 fp16（报 `only support fp16 datatype`），且不支持 causal |
| fp16 FA2 移植（`corex-torch/.../flash_attn`） | 其 SM80 mma atom 在 ivcore 上不可用 |

所以 bf16 自注意力只剩一条路：厂商内建张量核指令
`__ivcorex_matrix_mad_f32x4_bf16x4`（`BuiltinsIluvatar.def` 里
`"V4fV4yV4yV4f"`），一条 = m16n16k16、8192 flops，与 fp16 的
`__ivcorex_matrix_mad_f32x4_f16x4` 同构。

## 内核算术依赖的硬件事实

### lane 布局（实测标定，不是文档）

`lane = q*16 + c`，`q = lane>>4`（0..3），`c = lane&15`（0..15）：

- A 片段第 s 槽（s=0..3）：逻辑行 `{2q, 2q+1, 2q+8, 2q+9}[s]`，`k = c`；
  同一片段的第二次调用 `k += 16`
- B 片段第 s 槽：逻辑 `k = {2q, 2q+1, 2q+8, 2q+9}[s]`，`n = c`；第二次调用 `k += 16`
- 累加器第 s 槽：逻辑行 `{q, q+4, q+8, q+12}[s]`，`n = c`
- 一个片段 8 个 bf16（两次调用覆盖 32 个 k）

标定方式：A/B/C 各枚举六种候选映射 × 随机矩阵，对拍参考 matmul，唯一一组
误差只剩 bf16 舍入（err ≈ 0.11）。形如 `{q,q+4,q+8,q+12}` 的行分组、以及把 C
也套成 `{2q..}` / `{4q..}`，误差都在 20 以上——是结构问题，不是 dtype 问题。

### 归约不能用 64 位 mask

这台卡的 warp 是 **64 lane**（不是 32）。`__shfl_xor_sync` 只接受 32 位 mask，
传 64 位会被截成 `0xFFFFFFFF`，直接挂死（实测）。

但行归约仍然可以走 shuffle：xor `8/4/2/1` 恰好落在「拥有同一 query 行的 16 条
lane」内部（行 k 属于 lane `q*16 + c`，`q` 固定而 `c` 是 16 个 key 位），
所以 32 位 mask 是对的，也不会跨到相邻行。这比「写共享内存 + 再读回来」快一个
数量级——早期版本 softmax 段 130k cycles/k-block 里有 128 次 LDS 全花在这上面。

### 其它坑

- `__bf16` 不能用 C 强转构造，要 `__builtin_bit_cast` / 位模式移位
- fp16 向量类型要 `__fp16 __attribute__((ext_vector_type(4)))`，bf16 同理用 `__bf16`
- `<mma.h>` 在本工具链上要先 `#include <cassert>` 才能编译（厂商头 bug）
- 把 fp32 压到 128 寄存器（`__launch_bounds__(256, 2)`）会带来 144B local
  spill，反而更慢；寄存器预算不要硬压

## 内核结构

一个 CTA = 128 个 query（8 个 warp × 16 query），K/V 按 64 个 key 分块流式扫过：

1. **Q 常驻寄存器**：四个 k-block 片段（每块 32 个 k）× 8 个槽，16 寄存器/warp/lane。
2. **scores**：`Q K^T`，4 个 16-key tile × 4 个 k-block × 2 次调用 = 32 条 mma；
   B 片段直接从 `sK[key][dim]` 取两个 32 位片段（行间距 136 让 bank 错开）。
3. **在线 softmax**（FA2 的路径）：逐块更新 `m` / `l` / `acc`。
   - 行内 max 与行和都用 `shfl_xor` 4 步
   - 指数走 `exp2f(x * log2e)`，省一次换底
   - P 存 bf16 进 `sP`（warp 私有，`__syncwarp()` 即可）
4. **PV**：`P V`，V 在进 smem 时就转置成 `[dim][key]`，所以 B 片段读也是 32 位
   （16 位读在这台卡上贵得多：同一段 PV 从 30k 降到 2k cycles/k-block）。
5. **staging 软件流水**：下一块的 global load 在本块 scores 之前就发到寄存器，
   等本块算完（pv 之后）再落 smem。于是 global 延迟被整块计算盖住，单缓冲即可
   （smem 51.2KB，1 CTA/SM）。

## 性能（实测）

形状 `B=1, S=4096, H=24, hd=128`，单卡 BI-V100：

| 版本 | 时间 | 吞吐 | 说明 |
| --- | --- | --- | --- |
| v1 | 136 ms | 1.5 TFLOP/s | 4 warp CTA、BN=64、smem 归约、16 位 V 读 |
| v3 | 29 ms | 7.1 TFLOP/s | V 转置 + exp2 |
| v4 | 29 ms | 7.1 TFLOP/s | `shfl_xor` 归约（softmax 42k → 3.7k cycles/k-block） |
| v5 | 32 ms | 6.3 TFLOP/s | BN=32 + 2 CTA（固定开销翻倍，净亏） |
| v6 | 16.5 ms | 12.5 TFLOP/s | **当前**：BM=128 / 8 warp CTA / 软件流水 staging |
| 厂商 fp16 SDPA | 5.4 ms | 37.8 TFLOP/s | 参照上限（fp16、cuDNN） |

数值验收（对拍 fp32 参考）：`S=256` max_err 4e-4、`S=300`（非 64 对齐）
4e-4、`B=2 S=257` 且 causal 下 4.3e-3，三种余弦相似度都是 1.0000。

## 已知差距与下一步

16.5 ms 与厂商 5.4 ms 还差约 3 倍。按每 k-block 的指令周期拆开看，剩下的空间在：

1. **每 mma 的非 mma 指令**：每条 B 片段要两次 LDS.32（没有 `ldmatrix`），
   粗算每 mma 约 16 周期 vs 理想 4 周期。想再压缩只能把 K/V 的 smem 布局改成
   让一次 64 位读凑齐 A/B 各两个槽（`LDS.64`），或者改用 `[k][n]` 排布 + 广播。
2. **softmax 与 mma 的重叠**：现在两段串行。要做 warp 级双缓冲（算 P(t+1) 的
   scores 时同时跑 PV(t)），需要把 `sc`/`pf` 拆成两份寄存器。
3. **2 CTA/SM**：smem 51.2KB 卡住了。若把 sP 也去掉（用 `shfl` 把 P 直接换进
   累加器槽位）能省 8KB，配合 BN=48 的排布有机会挤进 2 CTA。

## 用法

Python（`cxrt`）：

```python
ops = rt.attn()                     # 见 cxrt/__init__.py build_attn
o = ops.flash_attn_bf16(q, k, v, scale=None, causal=False)   # [B, S, H, 128] bf16
if o is None:                       # 几何不合（hd≠128 / dtype≠bf16）
    ...                             # 退回 QK^T → softmax → PV 三算子链
```

C ABI：

```c
int coffin_flash_attn_bf16(const void* q, const void* k, const void* v, void* o,
                           long long B, long long S, long long H,
                           long long qpitch, long long kpitch,
                           long long vpitch, long long opitch,
                           double scale, int causal, void* stream,
                           char* errbuf, int errlen);
```

`*pitch` 是「每行元素数」（即 `H*hd`），因为模型里 Q/K/V 常是更宽缓冲区的列视图。
返回 `0` 成功、`1` 参数非法、`2` 启动失败。
