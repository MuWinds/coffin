"""Qwen-Image-2.1 的 DiT（32 层 single-stream + 块因果联合注意力），纯 cxrt 实现。

Module: ``coffin/models/qwenimage``。**不 import torch**。

结构照 ``.tmp_stage/qwenimg/ref/transformer_qwenimage21.py``（diffusers 主线那份）：

1. 文本侧 ``txt_in``：零中心 RMSNorm → Linear → GELU(tanh) → Linear；
2. 图像侧 ``img_in``：Linear(64 → 4096)；
3. 按 ``img_mask`` 把视觉序列的图像槽展开 4 倍、把 packed latent 灌进去，尾部再挂目标
   图的一段——得到**一条**联合序列；
4. 时间嵌入（正弦 256 → Linear/SiLU/Linear）→ 一次**全模型共享**的 ``modulation``
   （16384 列），切成 ``mod1``/``mod2``，每块各取 ``(scale, gate)``；文本与条件图 token
   读 ``t=0`` 那一行，目标 token 读真实 timestep 那一行；
5. 32 个块：LN → 调制 → QKV → per-head RMSNorm → 3 轴 RoPE → **块因果**注意力 →
   输出投影 → 带 ``tanh(gate)`` 的残差；再 LN → 调制 → SwiGLU → 残差；
6. ``norm_out``：LN 后**只乘 scale**（这一版没有 shift），末尾 ``proj_out`` 投回 64 通道。

Constraints:
    * **注意力是块因果**：文本段严格因果，每个图像块内部双向，且都能看到全部前缀。
      现有 ``flash_attn_bf16`` 只能表达方阵 + 全局 causal，所以走新增的
      ``QwenOps.blk_attn``（每行一个 ``bound``、一个 ``causal``）。
    * **RoPE 是交错配对**（``use_real=False`` 走复数乘），与 ``attn.rope_apply`` 的
      ``rotate_half`` 半分配对不同——用 ``QwenOps.rope_int``，表宽 ``rot/2``。
    * 目标段永远在联合序列**尾部**，所以「按行选调制」只需在尾部补一遍，
      不必为每行摊一份调制：``x += y*g(t)`` 拆成「全序列用 ``g(0)``」+「尾部加上
      ``g(t)-g(0)``」。两次 ``res``，bf16 上只是多一次舍入。
    * 调制是**块间共享**的：每步只算一次，32 个块读同一份切片。
"""

from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

import os

from cxrt import Array, BF16, F32, I32
from models.qwenimage.attn import attn_gemm
from models.qwenimage.rt import Eng, Shards, gain_of

#: 注意力实现：``kernel``（qwenimg 里的 flash 核，纯 fp32 CUDA core）或
#: ``gemm``（分块 GEMM 走张量核心，见 ``attn.py``）。实测后者快一个数量级。
_ATTN = os.environ.get('QWENIMG_ATTN', 'gemm')

#: 每个视觉槽对应的 latent token 数（2×2 merge）。
SLOT = 4


def _runs(ids: np.ndarray) -> list[tuple[int, int, bool]]:
    """把 ``image_ids`` 前缀切成「同 id 的连续段」。

    Args:
        ids: ``[P]`` int32，文本处为 ``-1``。

    Returns:
        ``(start, end, is_text)`` 列表。
    """
    out = []
    start = 0
    p = len(ids)
    for i in range(1, p + 1):
        if i == p or ids[i] != ids[start]:
            out.append((start, i, bool(ids[start] < 0)))
            start = i
    return out


class Plan:
    """联合序列的静态布局：行来源、掩码边界、RoPE 表。

    一次运行内不变（只取决于视觉槽与 latent 形状），所以只建一次。

    Attributes:
        idx: ``[J]`` int32，联合行 ← ``concat(ctx, img)`` 的行号。
        bound: ``[J]`` int32，每行可见的 key 上界。
        qcausal: ``[J]`` int32，每行在自己段内是否还要因果。
        cos: ``[J, 64]`` fp32。
        sin: ``[J, 64]`` fp32。
        seq: 联合序列长 ``J``。
        prefix: 目标段起点（前 ``prefix`` 行的 K/V 与步无关）。
        n: packed latent 行数（条件图在前、目标图最后）。
        n_tgt: 目标 latent token 数。
    """

    def __init__(self, shapes: list[tuple[int, int, int]], mask: np.ndarray, s_vlm: int,
                 theta: float = 10000.0) -> None:
        """按图像格与视觉槽掩码铺出联合序列。

        Args:
            shapes: 每张图 ``(frame, h_lat, w_lat)``，条件图在前、目标图最后。
            mask: ``[s_vlm]`` bool，视觉序列里哪些位置是图像槽。
            s_vlm: 视觉序列长度。
            theta: RoPE 底数。

        Raises:
            ValueError: 视觉槽数与图像格对不上。
        """
        self.shapes = list(shapes)
        self.s_vlm = int(s_vlm)
        lens = [int(np.prod(s)) for s in shapes]
        slots = [n // SLOT for n in lens]
        self.n = sum(lens)
        self.n_tgt = lens[-1]

        # 视觉槽 → 图像块号：两块条件图即使相邻也必须算两块，否则它们会互看。
        block_of_slot: list[int] = []
        for b, k in enumerate(slots):
            block_of_slot.extend([b] * k)

        idx: list[int] = []
        ids: list[int] = []
        packed = 0
        for r in range(self.s_vlm + self.n_tgt // SLOT):
            is_img = bool(mask[r]) if r < self.s_vlm else True
            if is_img:
                for _ in range(SLOT):
                    idx.append(self.s_vlm + packed)
                    ids.append(block_of_slot[packed // SLOT])
                    packed += 1
            else:
                idx.append(r)
                ids.append(-1)
        if packed != self.n:
            raise ValueError(f'plan accounts for {packed} latent rows, but shapes say {self.n}')
        self.idx = np.asarray(idx, dtype=np.int32)
        self.seq = len(idx)
        self.prefix = self.seq - self.n_tgt

        image_ids = np.asarray(ids, dtype=np.int32)
        bound = np.zeros(self.seq, dtype=np.int32)
        qcausal = np.zeros(self.seq, dtype=np.int32)
        for start, end, is_text in _runs(image_ids[:self.prefix]):
            bound[start:end] = end
            qcausal[start:end] = 1 if is_text else 0
        bound[self.prefix:] = self.seq
        self.bound = bound
        self.qcausal = qcausal

        cos, sin = self._rope(theta)
        self.cos = cos
        self.sin = sin

    def _rope(self, theta: float) -> tuple[np.ndarray, np.ndarray]:
        """3 轴 (frame, height, width) 相位表，交错配对，宽 ``64``。

        文本 token 三轴共用同一个递增位置；每个图像块把 frame 轴冻在前一段文本走到的
        位置上，自身在 height/width 网格上以 0 为中心铺开（所以块的空间位置与它在序列
        里的位置无关）。

        Args:
            theta: RoPE 底数。

        Returns:
            ``(cos, sin)``，各 ``[J, 64]`` fp32。
        """
        axes = [16, 56, 56]
        inv = [1.0 / (theta ** (np.arange(d // 2, dtype=np.float64) / (d // 2))) for d in axes]
        is_img = self.idx >= self.s_vlm
        frame, hh, ww = [], [], []
        cursor, position = 0, 0
        for _, height, width in self.shapes:
            start = cursor
            while start < self.seq and not is_img[start]:
                start += 1
            frame.extend(range(position, position + start - cursor))
            position += start - cursor
            cursor = start + height * width
            frame.extend([position] * (height * width))
            position += max(height, width)
            hh.extend([h for h in range(-(height - height // 2), height // 2) for _ in range(width)])
            ww.extend([w for _ in range(height) for w in range(-(width - width // 2), width // 2)])
        if cursor < self.seq:
            frame.extend(range(position, position + self.seq - cursor))
        if len(frame) != self.seq:
            raise ValueError(f'rope frame index {len(frame)} != seq {self.seq}')

        f = np.asarray(frame, dtype=np.float64)
        hi = f.copy()
        wi = f.copy()
        hi[is_img] = np.asarray(hh, dtype=np.float64)
        wi[is_img] = np.asarray(ww, dtype=np.float64)
        phase = np.concatenate([f[:, None] * inv[0], hi[:, None] * inv[1], wi[:, None] * inv[2]],
                               axis=1)
        return np.cos(phase).astype(np.float32), np.sin(phase).astype(np.float32)


def _to_np(eng: Eng, arr: Array) -> np.ndarray:
    """设备张量 → fp32 numpy。

    Args:
        eng: 算子面。
        arr: 张量。

    Returns:
        ``[..., ]`` fp32。
    """
    return eng.moss.cast(arr, F32).to_numpy()


def _dbg(eng: Eng, arr: Array, name: str) -> None:
    """打印一个中间张量的统计（``QWENIMG_DEBUG=1`` 时才调）。

    Args:
        eng: 算子面。
        arr: 待看张量。
        name: 标签。
    """
    v = eng.moss.cast(arr, F32).to_numpy()
    print(f'  [dbg] {name} absmax {np.abs(v).max():.4g} rms {np.sqrt((v**2).mean()):.4g} '
          f'mean {v.mean():.4g} inf {int(np.isinf(v).sum())} nan {int(np.isnan(v).sum())}',
          flush=True)


class Dit:
    """Qwen-Image-2.1 的 DiT。

    Attributes:
        dim: 隐宽（4096）。
        heads: 头数（32）。
        hd: 头维（128）。
        layers: 层数（32）。
        ch: latent 通道（64）。
    """

    def __init__(self, eng: Eng, path: str | Path, verbose: bool = True) -> None:
        """装载全部权重。

        Args:
            eng: 算子面。
            path: ``transformer`` 目录。
            verbose: 打印摘要。
        """
        self.eng = eng
        cfg = json.loads((Path(path) / 'config.json').read_text())
        self.cfg = cfg
        self.heads = int(cfg['num_attention_heads'])
        self.hd = int(cfg['attention_head_dim'])
        self.dim = self.heads * self.hd
        self.layers = int(cfg['num_layers'])
        self.ch = int(cfg['in_channels'])
        self.ctx = int(cfg['context_in_dim'])
        self.eps = float(cfg.get('norm_eps') or 1e-6)
        self.tdim = 256
        self.dbg = bool(os.environ.get('QWENIMG_DEBUG'))
        self._dbg1 = False
        self.trace: list[np.ndarray] | None = None
        if self.dbg:
            print(f'  [dbg] Dit 装载完成，调试输出打开 (env={os.environ.get("QWENIMG_DEBUG")!r})',
                  flush=True)

        sh = Shards(path)
        t0 = time.time()
        self.W = self._load(sh)
        if verbose:
            n = sum(a.numel for a in _walk(self.W) if isinstance(a, Array))
            print(f'[qwen dit] {self.layers} layers, {n / 1e9:.2f}B 权重, '
                  f'{time.time() - t0:.1f}s', flush=True)

    def _load(self, sh: Shards) -> dict[str, Any]:
        """把权重搬上设备。

        Args:
            sh: 权重索引。

        Returns:
            嵌套字典。
        """
        eng, W = self.eng, {}
        W['img_in'] = eng.to_dev(sh.raw('img_in.weight'), BF16)
        W['txt_gain'] = eng.to_dev(gain_of(sh.raw('txt_in.text_norm.weight')), BF16)
        W['txt_in'] = eng.to_dev(sh.raw('txt_in.in_layer.weight'), BF16)
        W['txt_out'] = eng.to_dev(sh.raw('txt_in.out_layer.weight'), BF16)
        W['t1'] = eng.to_dev(sh.raw('time_text_embed.timestep_embedder.linear_1.weight'), BF16)
        W['t2'] = eng.to_dev(sh.raw('time_text_embed.timestep_embedder.linear_2.weight'), BF16)
        W['mod'] = eng.to_dev(sh.raw('modulation.1.weight'), BF16)
        W['head'] = eng.to_dev(sh.raw('norm_out.linear.weight'), BF16)
        W['out'] = eng.to_dev(sh.raw('proj_out.weight'), BF16)
        # 32 层串行搬：磁盘读（~1 GB/s 的共享存储）其实可以和上一层的 H2D 重叠，
        # 所以让后台线程先把下一层的 host 内存读好，主线程只做上传。
        W['blocks'] = []
        with ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(self._fetch_block, sh, 0)
            for i in range(self.layers):
                parts = fut.result()
                nxt = i + 1
                fut = ex.submit(self._fetch_block, sh, nxt) if nxt < self.layers else None
                W['blocks'].append(self._block_from_host(parts))
        return W

    #: 每个 block 在 checkpoint 里的九个权重（顺序即 ``_block_from_host`` 的入参）。
    _BLOCK_TAGS = ('attn.to_q.weight', 'attn.to_k.weight', 'attn.to_v.weight',
                   'attn.to_out.0.weight', 'attn.norm_q.weight', 'attn.norm_k.weight',
                   'img_mlp.proj.weight', 'img_mlp.gate_layer.weight', 'img_mlp.out.weight')

    def _fetch_block(self, sh: Shards, i: int) -> list[np.ndarray]:
        """后台线程用：把第 ``i`` 块的九个权重读成宿主内存（脱离 memmap 的惰性页）。"""
        p = f'transformer_blocks.{i}.'
        return [np.array(sh.raw(p + t)) for t in self._BLOCK_TAGS]

    def _block_from_host(self, parts: list[np.ndarray]) -> dict[str, Any]:
        """把宿主内存的九个权重搬上设备。"""
        eng = self.eng
        w: dict[str, Any] = {}
        for tag, v in zip(('to_q', 'to_k', 'to_v'), parts[:3]):
            w[tag] = eng.to_dev(v, BF16)
        w['out'] = eng.to_dev(parts[3], BF16)
        w['nq'] = eng.to_dev(parts[4], BF16)
        w['nk'] = eng.to_dev(parts[5], BF16)
        w['proj'] = eng.to_dev(parts[6], BF16)
        w['gate'] = eng.to_dev(parts[7], BF16)
        w['down'] = eng.to_dev(parts[8], BF16)
        return w

    # 前向

    def mods(self, t: float) -> dict[str, Array]:
        """一步的时间嵌入与逐行调制。

        Args:
            t: timestep，**已缩放到 [0, 1]**（内部再乘 1000，与 ``time_factor`` 对齐）。

        Returns:
            ``{'scale': [s1_t, s1_0, s2_t, s2_0], 'gate': [g1_0, dg1, g2_0, dg2],
            'head': [scale_t]}``：``_t`` 是真实 timestep 那一行（只给目标段），
            ``_0`` 是 ``t=0`` 那一行（全序列用），``dg`` 是两者之差（尾部补账用）。
            门都已过 ``tanh``——残差核不再做。
        """
        eng = self.eng
        half = self.tdim // 2
        freq = np.exp(-math.log(10000.0) * np.arange(half, dtype=np.float64) / half)
        phase = 1000.0 * np.float64(np.float32(t)) * freq
        emb = np.concatenate((np.cos(phase), np.sin(phase))).astype(np.float32)
        # 参考实现一次算两行：row0 = 真实 timestep，row1 = t=0（文本/条件图那一路用）。
        # t=0 的那行是 cos(0)/sin(0) 拼出来的 [1…1, 0…0]，不是全零——写成零会让 temb 整行为 0。
        emb0 = np.concatenate((np.ones(half), np.zeros(half))).astype(np.float32)
        rows = np.stack((emb, emb0)).astype(np.float32)

        x = eng.gemm(eng.to_dev(rows, BF16), self.W['t1'])
        x = eng.moss.silu(x)
        temb = eng.gemm(x, self.W['t2'])
        # modulation = Sequential(SiLU(), Linear(4096 -> 16384))，这份 SiLU 不能漏。
        m = eng.gemm(eng.moss.silu(temb), self.W['mod']).view((8, self.dim))
        self._d(eng, m, 'mod8')

        def r(i: int) -> Array:
            """第 ``i`` 行，撑成 ``[1, dim]``。

            ``Array.row()`` 给的是 **1-D** ``[dim]``；``moss.modulate`` 按 2-D 的 ``[rows, cols]``
            解广播，拿到 1-D 会读错列（实测同一份数据当 ``[1,4096]`` 用时对得上、当 ``[4096]``
            用时差 3900 倍）。所以这里统一撑成一行。
            """
            return m.row(i).view((1, self.dim))

        scale, gate = [], []
        for k in range(2):
            g_t = eng.qwen.tanh(r(2 * k + 1))
            g_0 = eng.qwen.tanh(r(4 + 2 * k + 1))
            scale.extend([r(2 * k), r(4 + 2 * k)])
            gate.extend([g_0, eng.qwen.sub(g_t, g_0)])
        head = eng.gemm(eng.moss.silu(temb), self.W['head']).row(0).view((1, self.dim))
        return {'scale': scale, 'gate': gate, 'head': [head]}

    def forward(self, x: Array | np.ndarray, ctx: Array, t: float, plan: Plan) -> np.ndarray:
        """一个采样步。

        Args:
            x: ``[n_tgt, 64]`` 目标 latent（bf16 位容器或设备数组）。
            ctx: ``[s_vlm, 4096]`` 文本塔输出（bf16）。
            t: timestep，``[0, 1]`` 标量。
            plan: :class:`Plan`。

        Returns:
            ``[n_tgt, 64]`` fp32 速度场。
        """
        eng = self.eng
        t0 = time.time()
        if not isinstance(x, Array):
            x = eng.to_dev(np.ascontiguousarray(x, dtype=np.uint16), BF16)

        img = eng.gemm(x, self.W['img_in'])
        txt = eng.gemm(eng.rms(ctx, self.W['txt_gain'], eps=self.eps), self.W['txt_in'])
        txt = eng.qwen.gelu(txt)
        txt = eng.gemm(txt, self.W['txt_out'])
        self._d(eng, img, 'img')
        self._d(eng, txt, 'txt')

        table = eng.zeros((plan.s_vlm + plan.n, self.dim), BF16)
        eng.moss.cast(txt, BF16, out=table.rows(0, plan.s_vlm))
        eng.moss.cast(img, BF16, out=table.rows(plan.s_vlm, plan.s_vlm + plan.n))
        joint = eng.moss.embed(eng.to_dev(plan.idx, I32), table)

        m = self.mods(t)
        if self.dbg:
            _dbg(eng, joint, 'joint')
        cos = eng.to_dev(plan.cos, F32)
        sin = eng.to_dev(plan.sin, F32)
        bound = eng.to_dev(plan.bound, I32)
        qcause = eng.to_dev(plan.qcausal, I32)
        if time.time() - t0 > 2.0:
            print(f'  [dit] embed {1000 * (time.time() - t0):.1f} ms', flush=True)

        for i, blk in enumerate(self.W['blocks']):
            t1 = time.time()
            self._block(blk, joint, m, cos, sin, bound, qcause, plan.prefix)
            if self.trace is not None and i < 8:
                self.trace.append(eng.moss.cast(joint, F32).to_numpy())
            if time.time() - t1 > 2.0:
                print(f'  [dit] L{i:02d} {1000 * (time.time() - t1):.1f} ms', flush=True)

        y = eng.moss.modulate(eng.qwen.ln(joint, None, None, eps=self.eps), m['head'][0],
                              _zero(eng, self.dim), out=None)
        out = eng.gemm(y.rows(plan.prefix, plan.seq), self.W['out'])
        return eng.moss.cast(out, F32).to_numpy()

    def _d(self, eng: Eng, arr: Array, name: str) -> None:
        """只在第一块、且 ``QWENIMG_DEBUG`` 打开时打一行统计。

        Args:
            eng: 算子面。
            arr: 张量。
            name: 标签。
        """
        if self.dbg and not self._dbg1:
            _dbg(eng, arr, name)

    def _block(self, blk: dict, x: Array, m: dict, cos: Array, sin: Array, bound: Array,
               qcause: Array, prefix: int) -> None:
        """一个 single-stream 块，就地更新残差流。

        Args:
            blk: 块权重。
            x: ``[J, dim]`` 联合序列。
            m: :meth:`mods` 的输出。
            cos/sin: ``[J, 64]`` 相位表。
            bound: ``[J]`` 每行可见的 key 上界。
            qcause: ``[J]`` 每行段内因果标志。
            prefix: 目标段起点。
        """
        eng = self.eng
        j, d, nh, hd = int(x.shape[0]), self.dim, self.heads, self.hd
        zero = _zero(eng, d)

        n1 = eng.qwen.ln(x, None, None, eps=self.eps)
        self._d(eng, x, 'x_in')
        self._d(eng, n1, 'n1')
        a = eng.moss.modulate(n1, m['scale'][1], zero)
        self._d(eng, m['scale'][1], 'scale_t0')
        self._d(eng, m['scale'][0], 'scale_t')
        self._d(eng, zero, 'zero')
        self._d(eng, a, 'a1')
        if self.dbg and not self._dbg1:
            exp = _to_np(eng, n1) * (1.0 + _to_np(eng, m['scale'][1]))
            got = _to_np(eng, a)
            print(f'  [dbg] a1 vs n1*(1+scale): absmax {np.abs(got - exp).max():.4g} '
                  f'ratio {np.abs(got).max() / max(1e-9, float(np.abs(exp).max())):.4g}', flush=True)
        eng.moss.modulate(n1.rows(prefix, j), m['scale'][0], zero, out=a.rows(prefix, j))
        q = eng.gemm(a, blk['to_q'])
        self._d(eng, a, 'a')
        k = eng.gemm(a, blk['to_k'])
        v = eng.gemm(a, blk['to_v'])
        qn = eng.rms(q.view((j * nh, hd)), blk['nq'], eps=self.eps)
        kn = eng.rms(k.view((j * nh, hd)), blk['nk'], eps=self.eps)
        qr = eng.empty((j, nh, hd), BF16)
        kr = eng.empty((j, nh, hd), BF16)
        eng.qwen.rope_int(qn.view((j, nh, hd)), kn.view((j, nh, hd)), cos, sin, qr, kr, hd=hd)
        self._d(eng, qr, 'qr')
        if _ATTN == 'gemm':
            o = attn_gemm(eng, qr, kr, v.view((j, nh, hd)), bound, qcause, scale=hd ** -0.5)
        else:
            o = eng.qwen.blk_attn(qr, kr, v.view((j, nh, hd)), bound, qcause,
                                  scale=hd ** -0.5)
        self._d(eng, o, 'attn')
        y = eng.gemm(o.view((j, d)), blk['out'])
        self._d(eng, y, 'y_attn')
        eng.moss.res(x, y, m['gate'][0])
        eng.moss.res(x.rows(prefix, j), y.rows(prefix, j), m['gate'][1])

        n2 = eng.qwen.ln(x, None, None, eps=self.eps)
        self._d(eng, x, 'res1')
        b = eng.moss.modulate(n2, m['scale'][3], zero)
        eng.moss.modulate(n2.rows(prefix, j), m['scale'][2], zero, out=b.rows(prefix, j))
        act = eng.attn.silu_mul(eng.gemm(b, blk['gate']), eng.gemm(b, blk['proj']))
        self._d(eng, b, 'b')
        self._d(eng, act, 'act')
        y = eng.gemm(act, blk['down'])
        eng.moss.res(x, y, m['gate'][2])
        eng.moss.res(x.rows(prefix, j), y.rows(prefix, j), m['gate'][3])
        self._d(eng, y, 'y_mlp')
        self._d(eng, x, 'res2')
        self._dbg1 = True


_ZERO: dict[int, Array] = {}


def _zero(eng: Eng, dim: int) -> Array:
    """一行零 shift（``modulate`` 的占位，按宽度缓存）。

    Args:
        eng: 算子面。
        dim: 宽度。

    Returns:
        ``[1, dim]`` bf16 全零。
    """
    key = id(eng), dim
    if key not in _ZERO:
        _ZERO[key] = eng.zeros((1, dim), BF16)
    return _ZERO[key]


def _walk(obj: Any):
    """递归遍历嵌套字典里的叶子。

    Args:
        obj: 字典 / 列表 / 叶子。

    Yields:
        叶子对象。
    """
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _walk(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk(v)
    else:
        yield obj
