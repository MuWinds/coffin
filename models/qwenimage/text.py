"""Qwen3-VL（8B）编码器：视觉塔 27 层 + LLM 36 层，全程 cxrt，不碰 torch。

它给 Qwen-Image-2.1 的 DiT 造 ``prompt_embeds``（文本塔最后一层输出，**不过
final RMSNorm**）。几条容易踩的约定：

* 视觉塔只吃一张图：``prompt.py`` 给出的 patch 已经是 merge 交错序
  ``(gh/2, 2, gw/2, 2)`` 且每行是 ``(C, T, ph, pw)``，正好等于 ``PatchEmbed`` 的
  ``view(-1, in_channels, T, ph, pw)``，所以 ``PatchEmbed`` 就是一个 1536→1152 的
  线性层。
* ``pos_embed`` 是 48×48 的学习表，要按**本图 merge 后的网格**做双线性重采样
  （``align_corners=True``），再把每个 merge 单元的向量复制给它那 4 个 patch。
* 视觉注意力 head dim = 72，``flash_attn_bf16`` 只吃 128，所以走 ``moss.attn``
  （逐行稠密核，token 上限 2048，约 720² 的条件图）。
* 视觉塔 hidden_act 是 ``gelu_pytorch_tanh``（tanh 近似），但 merger 里的
  ``act_fn = nn.GELU()`` 是**精确 erf** 版——同一个模型里两种 GELU，各用各的。
* 视觉 RoPE 是 axial 2D（h/w 两轴各 18 个频率拼成 36，再重复一遍成 72），
  半分配对；文本 RoPE 是 ``mrope_interleaved=True`` 的 mRoPE：64 个频率里
  ``i % 3`` 决定用 t/h/w 哪一轴的相位，同样半分配对。
* deepstack 在第 8/16/24 层各出一份，LLM 在**第 0/1/2 层之后**把它们加到
  ``<|image_pad|>`` 那几行上；图像特征本身是 ``masked_scatter`` 进 embedding。

Constraints:
    * 权重从 safetensors 直接读成 numpy（``Shards``），算子全走 cxrt。
    * 视觉塔 token 数 ≤ 2048（``moss.attn`` 的稠密上限）；更大条件图要换分块实现。
"""

from __future__ import annotations
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from cxrt import Array, BF16, F32, I32

from models.qwenimage.rt import Eng, Shards, to_bf16, to_f32

IMAGE_TOKEN_ID = 151655


def bits_to_f32(a: np.ndarray) -> np.ndarray:
    """把 ``Shards.raw`` 的 bf16 位模式还原成真正的 fp32 数值。

    ``Shards.raw`` 对 bf16 张量返回的是 ``uint16`` **位模式**（``eng.to_dev`` 系
    的 BF16 分支就是要这份位模式）。视觉塔走 fp32 时要的是数值，必须先把位模式
    左移 16 位重解释，否则读到的是一堆 1e7 量级的垃圾。

    Args:
        a: ``raw()`` 的返回值。

    Returns:
        ``float32`` 数组；本来就是 fp32/fp16 数值的原样返回。
    """
    a = np.asarray(a)
    if a.dtype == np.float32:
        return a
    if a.dtype in (np.uint16, np.int16):
        return (a.astype(np.uint32) << 16).view(np.float32)
    return a.astype(np.float32)


def _perm_patches(gh: int, gw: int, merge: int = 2, order: str = 'block') -> np.ndarray:
    """patch 序列的**行序**：``[gh*gw]`` 里第 k 个 token 是 raster 网格里的哪个下标。

    ``'block'`` 是模型的内部序 ``(by, bx, dy, dx)``——merge 窗口里 4 个 patch 必须相邻
    （merger 直接 ``view(-1, 4C)``），``prompt.py`` 出的 patch、``pos_embed``、视觉 RoPE
    全都按这个序；``'pv'`` 是逐行扫描 ``(by, dy, bx, dx)``，只在实验里用。

    Args:
        gh: patch 网格高。
        gw: patch 网格宽。
        merge: merge 边长。
        order: ``'block'`` 或 ``'pv'``。

    Returns:
        ``[gh*gw]`` 的 raster 下标序列。
    """
    flat = np.arange(gh * gw).reshape(gh, gw)
    if order == 'pv':
        return np.ascontiguousarray(flat).reshape(-1)
    mb, nb = gh // merge, gw // merge
    # (by, dy, bx, dx) -> (by, bx, dy, dx)：必须真换轴，光 reshape 是恒等映射。
    perm = flat.reshape(mb, merge, nb, merge).transpose(0, 2, 1, 3)
    return np.ascontiguousarray(perm).reshape(-1)


def _interp_pos(table: np.ndarray, grid: tuple[int, int, int], merge: int = 2,
                return_idx: bool = False, order: str = 'block'):
    """把 48×48 的 ``pos_embed`` 重采样到 patch 网格。

    参考实现走 ``torch.linspace(0, side-1, n)``（``align_corners=True``）后双线性插值，
    逐 patch 取四个角（golden 的 ``vis_interp_indices`` 可逐元素核对，p1→2、p23→47）。

    **两套行序要分清**：
    * ``'block'``（默认，也就是模型的内部序）：``(by, bx, dy, dx)``——``prompt.py`` 出的
      patch 序列就是这个序（merge 窗口里 4 个 patch 相邻，merger 直接 ``view(-1, 4C)``），
      视觉塔里 ``hidden + pos`` 必须用它；golden 的 ``vis_pos_embeds`` 也是这个序。
    * ``'pv'``：``(by, dy, bx, dx)``（逐行扫描），只用于需要 raster 序的实验。

    Args:
        table: ``[side*side, hidden]`` fp32 学习表。
        grid: ``(t, gh, gw)``，patch 网格（不是 merge 后）。
        merge: merge 边长。
        return_idx: 是否一并返回 ``(idx, wts)``。
        order: ``'pv'`` 或 ``'block'``。

    Returns:
        ``[gh*gw, hidden]`` fp32；``return_idx`` 时为 ``(pe, idx, wts)``。
    """
    side = int(round(table.shape[0] ** 0.5))
    gh, gw = grid[1], grid[2]
    perm = _perm_patches(gh, gw, merge, order)
    ry = (perm // gw).astype(np.float64)
    rx = (perm % gw).astype(np.float64)
    ys = ry * (side - 1.0) / max(gh - 1, 1)
    xs = rx * (side - 1.0) / max(gw - 1, 1)
    y0 = np.floor(ys).astype(np.int64)
    x0 = np.floor(xs).astype(np.int64)
    y1 = np.minimum(y0 + 1, side - 1)
    x1 = np.minimum(x0 + 1, side - 1)
    wy = ys - y0
    wx = xs - x0
    idx = np.stack([
        y0 * side + x0,
        y0 * side + x1,
        y1 * side + x0,
        y1 * side + x1,
    ], axis=-1)
    wts = np.stack([
        (1.0 - wy) * (1.0 - wx),
        (1.0 - wy) * wx,
        wy * (1.0 - wx),
        wy * wx,
    ], axis=-1).astype(np.float32)
    pe = (table[idx] * wts[..., None]).sum(1)
    if return_idx:
        return pe.astype(np.float32), idx, wts
    return pe.astype(np.float32)


class Text:
    """Qwen3-VL 编码器（视觉塔 + LLM）。

    Attributes:
        hidden: LLM 宽度（4096）。
        nh/nkv/hd: 文本注意力 32/8/128。
        vdepth/vhid/vnh/vhd: 视觉塔 27/1152/16/72。
        eps: RMSNorm/LayerNorm 的 eps（都是 1e-6）。
    """

    def __init__(self, eng: Eng, path: str | Path, verbose: bool = True) -> None:
        """读 ``text_encoder`` 分片，全部权重上设备。

        Args:
            eng: 算子面。
            path: ``text_encoder`` 目录（含 ``config.json`` 与 4 个分片）。
            verbose: 打印装载摘要。
        """
        self.eng = eng
        root = Path(path)
        full = json.loads((root / 'config.json').read_text())
        cfg = full['text_config']
        vcfg = full['vision_config']
        self.cfg, self.vcfg = cfg, vcfg
        self.hidden = int(cfg['hidden_size'])
        self.nh = int(cfg['num_attention_heads'])
        self.nkv = int(cfg['num_key_value_heads'])
        self.hd = int(cfg['head_dim'])
        self.nlayers = int(cfg['num_hidden_layers'])
        self.eps = float(cfg.get('rms_norm_eps', 1e-6))
        self.theta = float(cfg['rope_theta'])
        sec = cfg.get('rope_scaling', {}).get('mrope_section', [24, 20, 20])
        self.msec = [int(x) for x in sec]
        self.interleaved = bool(cfg.get('rope_scaling', {}).get('mrope_interleaved', True))
        self.vhid = int(vcfg['hidden_size'])
        self.vnh = int(vcfg['num_heads'])
        self.vhd = self.vhid // self.vnh
        self.vdepth = int(vcfg['depth'])
        self.vmerge = int(vcfg['spatial_merge_size'])
        self.vpatch = int(vcfg['patch_size'])
        self.vtemp = int(vcfg['temporal_patch_size'])
        self.vinter = int(vcfg['intermediate_size'])
        self.vout = int(vcfg['out_hidden_size'])
        self.vside = int(round(int(vcfg['num_position_embeddings']) ** 0.5))
        self.vtheta = float(vcfg.get('rope_parameters', {}).get('rope_theta', 10000.0))
        self.deepstack = [int(x) for x in vcfg['deepstack_visual_indexes']]
        self.vtrace = None          # 设成 {} 即开启逐层抓取（对拍用）
        self.vtrace_pts = (0, 13, 26)
        # golden 的视觉塔是 float32 跑的；bf16 逐层残余误差会一层层放大（block13 3.8e-1、
        # block26 6.9e-1），所以这条分支整塔走 fp32——它只有 27×1152，占显存可以忽略。
        self.vf32 = bool(getattr(eng, 'qwen_vis_f32', True))
        self.vdt = F32 if self.vf32 else BF16

        sh = Shards(root)
        t0 = time.time()
        self.embed = self._dev(sh.raw('model.language_model.embed_tokens.weight'), BF16)
        self.layers = []
        # 27 层串行搬 16G：磁盘读（共享存储 ~1 GB/s）与上一层的 H2D 可以让后台线程重叠，
        # 否则装载时间基本就是磁盘时间。
        with ThreadPoolExecutor(max_workers=1) as ex:
            fut = ex.submit(self._fetch_layer, sh, 0)
            for i in range(self.nlayers):
                parts = fut.result()
                fut = ex.submit(self._fetch_layer, sh, i + 1) if i + 1 < self.nlayers else None
                self.layers.append(self._layer_from_host(parts))
        self.vpatch_w = self._dev(sh.raw('model.visual.patch_embed.proj.weight').reshape(
            self.vhid, -1), self.vdt)
        self.vpatch_b = self._dev(sh.raw('model.visual.patch_embed.proj.bias'), self.vdt)
        # pos_embed 留宿主 fp32：每张图要按自己的网格重采样，换算量只有 n×1152。
        # 注意必须按 bf16 的位模式转（``to_f32`` 不做 bf16→f32），否则拿到的是 1e4 量级的垃圾。
        raw_pos = sh.raw('model.visual.pos_embed.weight').view(np.uint16).astype(np.uint32)
        self.vpos = (raw_pos << 16).view(np.float32).astype(np.float32)
        self.vblocks = [self._load_vblock(sh, i) for i in range(self.vdepth)]
        self.vmerger = self._load_vmerger(sh, 'model.visual.merger.')
        self.vdeep = [self._load_vmerger(sh, f'model.visual.deepstack_merger_list.{j}.')
                      for j in range(len(self.deepstack))]
        if verbose:
            n = sum(a.numel for L in self.layers for a in L.values() if isinstance(a, Array))
            n += sum(a.numel for B in self.vblocks for a in B.values() if isinstance(a, Array))
            print(f'[text] LLM {self.nlayers} 层 + 视觉 {self.vdepth} 层, {n / 1e9:.2f}B 权重, '
                  f'{time.time() - t0:.1f}s', flush=True)

    # 装载

    def _dev(self, raw: np.ndarray, dt: Any = None) -> Array:
        """把 ``raw()`` 的张量送上卡：``self.vdt`` 是 fp32 时先做位模式还原。

        Args:
            raw: ``Shards.raw`` 的返回值（bf16 是 uint16 位模式）。
            dt: 目标 dtype，默认 ``self.vdt``。

        Returns:
            设备数组。
        """
        dt = self.vdt if dt is None else dt
        return self.eng.to_dev(bits_to_f32(raw) if dt is F32 else raw, dt)

    #: 一层在 checkpoint 里的十一个权重（顺序即 ``_layer_from_host`` 的入参）。
    _LAYER_TAGS = ('input_layernorm.weight', 'post_attention_layernorm.weight',
                   'self_attn.q_proj.weight', 'self_attn.k_proj.weight',
                   'self_attn.v_proj.weight', 'self_attn.o_proj.weight',
                   'self_attn.q_norm.weight', 'self_attn.k_norm.weight',
                   'mlp.gate_proj.weight', 'mlp.up_proj.weight', 'mlp.down_proj.weight')

    #: 对应的字典键。
    _LAYER_KEYS = ('ln1', 'ln2', 'q', 'k', 'v', 'o', 'qn', 'kn', 'mg', 'mu', 'md')

    def _fetch_layer(self, sh: Shards, i: int) -> list[np.ndarray]:
        """后台线程用：把第 ``i`` 层的权重读成宿主内存。"""
        p = f'model.language_model.layers.{i}.'
        return [np.array(sh.raw(p + t)) for t in self._LAYER_TAGS]

    def _layer_from_host(self, parts: list[np.ndarray]) -> dict[str, Any]:
        """把宿主内存的权重搬上设备（bf16 权重位模式直搬）。"""
        return {k: self._dev(v, BF16) for k, v in zip(self._LAYER_KEYS, parts)}

    def _load_layer(self, sh: Shards, i: int) -> dict[str, Any]:
        """LLM 一层：q/k/v/o + q/k norm + SwiGLU。

        Args:
            sh: 权重索引。
            i: 层号。

        Returns:
            ``name -> Array``。注意 Qwen3-VL 的 norm 都是**普通权重**（不是 (w+1)）。
        """
        return self._layer_from_host(self._fetch_layer(sh, i))

    def _load_vblock(self, sh: Shards, i: int, dt: Any = None) -> dict[str, Any]:
        """视觉塔一层。``qkv`` 是融合权重，按 (q|k|v) 三段切开各做一次 gemm。

        Args:
            sh: 权重索引。
            i: 层号。
            dt: 权重精度，默认用 ``self.vdt``（fp32 时整层都跑 fp32）。

        Returns:
            ``name -> Array``，q/k/v 已按 1152 列切开。
        """
        eng = self.eng
        dt = self.vdt if dt is None else dt
        p = f'model.visual.blocks.{i}.'
        qkv = sh.raw(p + 'attn.qkv.weight')
        d = self.vhid
        wq = self._dev(qkv[0:d], dt)
        wk = self._dev(qkv[d:2 * d], dt)
        wv = self._dev(qkv[2 * d:3 * d], dt)
        bqkv = sh.raw(p + 'attn.qkv.bias')
        return {
            'n1w': self._dev(sh.raw(p + 'norm1.weight'), dt),
            'n1b': self._dev(sh.raw(p + 'norm1.bias'), dt),
            'n2w': self._dev(sh.raw(p + 'norm2.weight'), dt),
            'n2b': self._dev(sh.raw(p + 'norm2.bias'), dt),
            'q': wq,
            'k': wk,
            'v': wv,
            'qb': self._dev(bqkv[0:d], dt),
            'kb': self._dev(bqkv[d:2 * d], dt),
            'vb': self._dev(bqkv[2 * d:3 * d], dt),
            'o': self._dev(sh.raw(p + 'attn.proj.weight'), dt),
            'ob': self._dev(sh.raw(p + 'attn.proj.bias'), dt),
            'f1': self._dev(sh.raw(p + 'mlp.linear_fc1.weight'), dt),
            'f1b': self._dev(sh.raw(p + 'mlp.linear_fc1.bias'), dt),
            'f2': self._dev(sh.raw(p + 'mlp.linear_fc2.weight'), dt),
            'f2b': self._dev(sh.raw(p + 'mlp.linear_fc2.bias'), dt),
        }

    def _load_vmerger(self, sh: Shards, p: str, dt: Any = None) -> dict[str, Any]:
        """PatchMerger：norm → fc1(4608) → GELU(erf) → fc2(4096)。

        Args:
            sh: 权重索引。
            p: 键前缀。
            dt: 权重精度，默认 ``self.vdt``。

        Returns:
            ``name -> Array``。
        """
        eng = self.eng
        dt = self.vdt if dt is None else dt
        return {
            'nw': self._dev(sh.raw(p + 'norm.weight'), dt),
            'nb': self._dev(sh.raw(p + 'norm.bias'), dt),
            'f1': self._dev(sh.raw(p + 'linear_fc1.weight'), dt),
            'f1b': self._dev(sh.raw(p + 'linear_fc1.bias'), dt),
            'f2': self._dev(sh.raw(p + 'linear_fc2.weight'), dt),
            'f2b': self._dev(sh.raw(p + 'linear_fc2.bias'), dt),
        }

    # ---------------------------------------------------------------- 位置编码

    def vision_rope(self, grid: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
        """视觉塔的 axial 2D RoPE 表，``[gh*gw, vhd]`` fp32。

        每轴 ``vhd/4`` 个频率（``arange(0, vhd//2, 2) / (vhd//2)``），cos 按
        ``cat(h, w, h, w)`` 铺满整头——正好对应 ``rotate_half`` 的半分配对。

        Args:
            grid: ``(t, gh, gw)``。

        Returns:
            ``(cos, sin)``。
        """
        half = self.vhd // 2
        inv = 1.0 / (self.vtheta ** (np.arange(0, half, 2, dtype=np.float64) / half))
        gh, gw = grid[1], grid[2]
        # 行序必须跟 patch 序列一致（block 序），否则 token 拿到的相位是别的位置的。
        perm = _perm_patches(gh, gw, self.vmerge)
        ang_h = (perm // gw)[:, None].astype(np.float64) * inv[None]
        ang_w = (perm % gw)[:, None].astype(np.float64) * inv[None]
        ang = np.concatenate((ang_h, ang_w), -1)
        ang = np.concatenate((ang, ang), -1)
        return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)

    def rope_index(self, ids: np.ndarray, grids: list[tuple[int, int, int]]) -> np.ndarray:
        """mRoPE 的 3 轴位置号，``[3, S]`` int64。

        文本 run 三轴同号；图像 run 用 ``(0, h, w)`` 且整段以当前 ``st`` 起算，之后
        ``st += max(t, h, w)``。与 ``Qwen3VLModel.get_rope_index`` 同构。

        Args:
            ids: ``[S]`` token id。
            grids: 每张图的 ``(t, gh, gw)``（patch 网格）。

        Returns:
            ``[3, S]``。
        """
        s = int(ids.shape[0])
        pos = np.zeros((3, s), dtype=np.int64)
        img = ids == IMAGE_TOKEN_ID
        i, g = 0, 0
        while i < s:
            if not img[i]:
                j = i
                while j < s and not img[j]:
                    j += 1
                pos[:, i:j] = np.arange(i, j, dtype=np.int64)[None]
                i = j
                continue
            j = i
            while j < s and img[j]:
                j += 1
            if g >= len(grids):
                raise ValueError(f'图像 token 比 grids 多：{int(img.sum())} 个 token, {len(grids)} 张图')
            t, gh, gw = grids[g]
            g += 1
            h, w = gh // self.vmerge, gw // self.vmerge
            n = j - i
            if t * h * w != n:
                raise ValueError(f'第 {g - 1} 张图 {t}x{h}x{w} 与 {n} 个图像 token 对不上')
            pos[0, i:j] = i
            pos[1, i:j] = i + np.repeat(np.arange(h, dtype=np.int64), w)
            pos[2, i:j] = i + np.tile(np.arange(w, dtype=np.int64), h)
            i = j
        return pos

    def text_rope(self, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """mRoPE 的 cos/sin 表，``[S, hd]`` fp32。

        ``mrope_interleaved=True`` 时，半数频率里第 ``j`` 个 freq 取哪一轴由
        ``j % 3`` 决定（``slice(axis, msec[axis]*3, 3)``），其余是 t 轴；再把
        ``[64, 64]`` 拼两遍铺满 128（对应 ``rotate_half``）。

        Args:
            pos: ``[3, S]`` 位置号。

        Returns:
            ``(cos, sin)``。
        """
        half = self.hd // 2
        # 频率数是 head_dim/2（128 → 64），不是 half 步进——写成 arange(0, half, 2) 只有 32 个。
        inv = 1.0 / (self.theta ** (np.arange(0, self.hd, 2, dtype=np.float64) / self.hd))
        axis = np.zeros(half, dtype=np.int64)
        if self.interleaved:
            for dim in (1, 2):
                length = min(self.msec[dim] * 3, half)
                axis[dim:length:3] = dim
        else:
            at = 0
            for dim, cnt in enumerate(self.msec):
                axis[at:at + cnt] = dim
                at += cnt
        phase = pos[axis, :].T.astype(np.float64) * inv[None]          # [S, half]
        cos = np.concatenate((np.cos(phase), np.cos(phase)), -1).astype(np.float32)
        sin = np.concatenate((np.sin(phase), np.sin(phase)), -1).astype(np.float32)
        return cos, sin

    # ---------------------------------------------------------------- 视觉塔

    def image_features(self, grid: tuple[int, int, int], patches: np.ndarray,
                       verbose: bool = False) -> tuple[Array, list[Array]]:
        """一张图 → merger 输出与三份 deepstack 特征。

        Args:
            grid: ``(1, gh, gw)``。
            patches: ``[gh*gw, 1536]`` fp32（``prompt.py`` 的产物）。
            verbose: 打印分段耗时。

        Returns:
            ``(merged [gh*gw/4, 4096] bf16, [ds0, ds1, ds2] 同形)``。
        """
        eng = self.eng
        n = int(patches.shape[0])
        if n > 2048:
            raise ValueError(f'视觉塔 token {n} > 2048（moss.attn 稠密核上限）')
        t0 = time.time()
        x = patches if self.vf32 else to_bf16(patches)
        x = eng.to_dev(np.ascontiguousarray(x, dtype=np.float32) if self.vf32 else x, self.vdt)
        h = self._lg(x, self.vpatch_w)
        eng.moss.add_bias(h, self.vpatch_b)
        # res 是原地加法，先留一份 PatchEmbed 原始输出给对拍用。
        self.h_dbg = h.to_numpy().copy()
        pe = _interp_pos(self.vpos, grid, self.vmerge)
        eng.moss.res(h, eng.to_dev(pe if self.vf32 else to_bf16(pe), self.vdt))
        cos, sin = self.vision_rope(grid)
        cosd = eng.to_dev(cos, F32)
        sind = eng.to_dev(sin, F32)
        ds: list[Array] = []
        for i, B in enumerate(self.vblocks):
            h = self._vblock(B, h, n, cosd, sind)
            if self.vtrace is not None and i in self.vtrace_pts:
                self.vtrace[i] = h.to_numpy().copy()
            if i in self.deepstack:
                ds.append(self._vmerger(self.vdeep[len(ds)], h, n, post=True))
        merged = self._vmerger(self.vmerger, h, n, post=False)
        if verbose:
            print(f'  [vis] {n} patch → {n // (self.vmerge ** 2)} token, '
                  f'{1000 * (time.time() - t0):.0f} ms', flush=True)
        return merged, ds

    def _lg(self, x: Array, w: Array) -> Array:
        """视觉塔的线性层：fp32 走 :meth:`gemm_f32`，bf16 走 :meth:`gemm`。"""
        return self.eng.gemm_f32(x, w) if self.vf32 else self.eng.gemm(x, w)

    def _vblock(self, B: dict, x: Array, n: int, cos: Array, sin: Array) -> Array:
        """视觉塔一层：LN → 全注意力（axial RoPE）→ 残差 → LN → MLP(tanh GELU) → 残差。

        Args:
            B: 该层权重。
            x: ``[n, 1152]`` 残差流。
            n: token 数。
            cos/sin: ``[n, 72]`` fp32 表。

        Returns:
            ``x``（原地更新后返回）。
        """
        eng, qi = self.eng, self.eng.qwen
        nh, hd = self.vnh, self.vhd
        y = qi.ln(x, B['n1w'], B['n1b'], eps=self.eps)
        q = self._lg(y, B['q'])
        k = self._lg(y, B['k'])
        v = self._lg(y, B['v'])
        eng.moss.add_bias(q, B['qb'])
        eng.moss.add_bias(k, B['kb'])
        eng.moss.add_bias(v, B['vb'])
        q = q.view((n, nh, hd))
        k = k.view((n, nh, hd))
        v = v.view((n, nh, hd))
        if self.vf32:
            # rope_apply / moss.attn 只有 bf16 内核；fp32 塔把这一步退成 bf16，
            # 之后立刻转回 fp32——残差流和 MLP 仍全精度，误差就不会逐层放大。
            q = eng.moss.cast(q, BF16)
            k = eng.moss.cast(k, BF16)
            v = eng.moss.cast(v, BF16)
        qr, kr = eng.attn.rope_apply(q, k, cos, sin, rotary_dim=hd)
        o = eng.moss.attn(qr, kr, v, scale=hd ** -0.5, causal=False)
        if o is None:
            raise RuntimeError('moss.attn 拒绝了视觉塔的形状')
        if self.vf32:
            o = eng.moss.cast(o, F32)
        y = self._lg(o.view((n, self.vhid)), B['o'])
        eng.moss.add_bias(y, B['ob'])
        eng.moss.res(x, y)
        y = qi.ln(x, B['n2w'], B['n2b'], eps=self.eps)
        g = self._lg(y, B['f1'])
        eng.moss.add_bias(g, B['f1b'])
        g = qi.gelu(g)
        d = self._lg(g, B['f2'])
        eng.moss.add_bias(d, B['f2b'])
        eng.moss.res(x, d)
        return x

    def _vmerger(self, M: dict, x: Array, n: int, post: bool) -> Array:
        """PatchMerger：``use_postshuffle_norm`` 决定 LN 在 1152 上还是 4608 上。

        Args:
            M: merger 权重。
            x: ``[n, 1152]`` bf16。
            n: patch 数（必须被 4 整除）。
            post: ``True`` 走 deepstack 变体（先拼 4 个 patch 再做 LN）。

        Returns:
            ``[n/4, 4096]`` bf16。
        """
        eng, qi = self.eng, self.eng.qwen
        m = self.vmerge ** 2
        wide = m * self.vhid
        if post:
            z = qi.ln(x.view((n // m, wide)), M['nw'], M['nb'], eps=self.eps)
        else:
            z = qi.ln(x, M['nw'], M['nb'], eps=self.eps).view((n // m, wide))
        z = self._lg(z, M['f1'])
        eng.moss.add_bias(z, M['f1b'])
        z = qi.gelu_erf(z)
        z = self._lg(z, M['f2'])
        eng.moss.add_bias(z, M['f2b'])
        return z

    # ---------------------------------------------------------------- LLM

    def encode(self, ids: np.ndarray, images: list[tuple[tuple[int, int, int], np.ndarray]] | None = None,
               verbose: bool = False) -> Array:
        """跑一遍整条编码器。

        Args:
            ids: ``[S]`` int32 token id（chat 模板已拼好、system 前缀也在里面）。
            images: ``[(grid, patches)]``，顺序与 ``ids`` 里的 ``<|image_pad|>`` 段一致。
            verbose: 打印分层耗时。

        Returns:
            ``[S, 4096]`` bf16（最后一层输出，**未过 final RMSNorm**）；行数与 ``ids`` 相同，
            上层按 ``drop`` 裁掉 system 前缀即可。
        """
        eng = self.eng
        s = int(ids.shape[0])
        grids = [g for g, _ in images] if images else []
        pos = self.rope_index(ids, grids) if images else np.tile(
            np.arange(s, dtype=np.int64), (3, 1))
        cos, sin = self.text_rope(pos)
        cosd = eng.to_dev(cos, F32)
        sind = eng.to_dev(sin, F32)
        x = eng.moss.embed(eng.to_dev(np.ascontiguousarray(ids, dtype=np.int32), I32), self.embed)
        # 图像特征 masked_scatter：<|image_pad|> 段被 merger 输出替换。
        merged = []
        ds: list[list[Array]] = []
        for grid, patches in (images or []):
            f, d = self.image_features(grid, patches, verbose)
            merged.append(f)
            ds.append(d)
        img = np.flatnonzero(ids == IMAGE_TOKEN_ID)
        if images:
            runs: list[tuple[int, int]] = []
            i = 0
            while i < len(img):
                j = i
                while j + 1 < len(img) and img[j + 1] == img[j] + 1:
                    j += 1
                runs.append((int(img[i]), int(img[j]) + 1))
                i = j + 1
            if len(runs) != len(merged):
                raise ValueError(f'图像段 {len(runs)} 个，特征 {len(merged)} 份')
            for (a, b), f in zip(runs, merged):
                # merger 输出是**设备数组**（bf16）；copy_from 只吃宿主 bf16 位容器
                # （``to_numpy()`` 会先解成 float32，喂回去会报 dtype 不符），所以走
                # 设备内 cast（同 dtype 时就是逐元素拷贝）。
                dst = x.rows(a, b)
                if isinstance(f, Array):
                    eng.moss.cast(f, BF16, out=dst)
                else:
                    dst.copy_from(f)
        for i, L in enumerate(self.layers):
            t0 = time.time()
            x = self._llm_layer(L, x, s, cosd, sind)
            # deepstack：第 0/1/2 层之后，把对应特征加到图像那几行
            if images and i < len(self.deepstack):
                for k, (a, b) in enumerate(runs):
                    eng.moss.res(x.rows(a, b), ds[k][i])
            if verbose:
                print(f'  [llm] L{i:02d} {1000 * (time.time() - t0):.1f} ms', flush=True)
        return x

    def _llm_layer(self, L: dict, x: Array, s: int, cos: Array, sin: Array) -> Array:
        """LLM 一层：RMSNorm → GQA（q/k 各自 RMSNorm + mRoPE）→ 残差 → RMSNorm → SwiGLU → 残差。

        Args:
            L: 该层权重。
            x: ``[s, 4096]`` bf16 残差流。
            s: token 数。
            cos/sin: ``[s, 128]`` fp32。

        Returns:
            ``x``。
        """
        eng = self.eng
        nh, nkv, hd = self.nh, self.nkv, self.hd
        y = eng.rms(x, L['ln1'], eps=self.eps)
        q = eng.gemm(y, L['q']).view((s * nh, hd))
        q = eng.rms(q, L['qn'], eps=self.eps).view((s, nh, hd))
        k = eng.gemm(y, L['k']).view((s * nkv, hd))
        k = eng.rms(k, L['kn'], eps=self.eps).view((s, nkv, hd))
        v = eng.gemm(y, L['v']).view((s, nkv, hd))
        qr, kr = eng.attn.rope_apply(q, k, cos, sin, rotary_dim=hd)
        o = eng.moss.attn(qr, kr, v, scale=hd ** -0.5, causal=True)
        if o is None:
            raise RuntimeError('moss.attn 拒绝了文本塔的形状')
        eng.moss.res(x, eng.gemm(o.view((s, nh * hd)), L['o']))
        y = eng.rms(x, L['ln2'], eps=self.eps)
        g = eng.gemm(y, L['mg'])
        u = eng.gemm(y, L['mu'])
        eng.moss.res(x, eng.gemm(eng.attn.silu_mul(g, u), L['md']))
        return x
