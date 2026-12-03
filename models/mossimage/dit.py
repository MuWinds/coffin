"""MOSS-Image 的 DiT（42 层 adaLN + 联合注意力），纯 cxrt 实现。

Module: ``coffin/models/mossimage``。

结构照 ``moss-golden/engine/dit.py``（已与官方 ``pipe.py`` 逐位对拍过的那份
torch 基准）：图像 patch 嵌入 + 文本精炼（2 个 ``TextBlock``）→ 拼成
``[image | text]`` 一条序列 → 42 个 ``Block``（共享调制 + 联合自注意力 + SwiGLU）
→ 取图像那一段做 final norm、头调制、投影回 latent。

Constraints:
    * **注意力走本仓的 bf16 flash attention 内核**（``AttnShuffle.flash_attn_bf16``，head
      dim 128、非因果、4K 序列）——它就是为这层写的。别退回 fp16 SDPA：那在本机只有
      128 维头 + 非 64 对齐序列上会把 logits 冲进 fp16 上界，直接 NaN。
    * DiT 的 RMSNorm 是**普通**权重（量级 1），与文本塔的零中心权重不是一回事。
    * 时间嵌入的正弦必须在宿主 fp64 上算完再上卡：这台设备的 fp64 三角函数静默返回
      0，那样 adaLN 就不随 t 变，任何 prompt 都只会出同一张噪声图。
    * ``shared_block_modulation`` 一次出 18432 列（6 组 shift/scale/gate）。这里按
      3072 列一行拆成 6 次 GEMM，而不是在 GEMM 上收个带偏移的输出——
      ``cxrt/linalg.py`` 有意不吃 ``ldc``。同理 ``ffn_up_gate`` 拆成上下两份。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from cxrt import Array, BF16, F32
from models.mossimage.rt import Eng, Shards

#: CFG 批融合的序列长度上限（两支拼起来之后的行数）。
#:
#: 批融合把 GEMM 的 M 从 s 抬到 2s，值不值得取决于 M 扫描（作业 mossperf4/5，
#: BI-V100）：512² 上 ``s=1059``、``2s=2118``，proj 从 36.1 抬到 39.4 TFLOP/s，省下的还有
#: 每层一半的发射；1024² 上 ``s=4131``、``2s=8262``，proj 从 38.95 掉到 29.51 TFLOP/s，
#: 批融合反而更慢。所以按行数卡一刀，而不是全开或全关。
CFG_BATCH_MAX_ROWS = 4300


def _pad8(n: int) -> int:
    """向上取到 8 的倍数。

    Args:
        n: 行数。

    Returns:
        不小于 ``n`` 的最小 8 的倍数。
    """
    return -(-n // 8) * 8


def _pad_rows(table: np.ndarray, rows: int) -> np.ndarray:
    """把表补到 ``rows`` 行，多出来的行填 0。

    补出来的行只给 GEMM 凑 M 用（cublas 在奇数 M 上会掉到 2 TFLOP/s），注意力按
    ``spans`` 只看真实行，所以这些行里的 0 永远不参与任何归约。

    Args:
        table: ``[n, hd]`` 的表。
        rows: 目标行数，不小于 ``n``。

    Returns:
        ``[rows, hd]``。
    """
    if table.shape[0] == rows:
        return table
    out = np.zeros((rows, table.shape[1]), dtype=table.dtype)
    out[:table.shape[0]] = table
    return out


class Dit:
    """MOSS-Image 的 DiT。

    Attributes:
        cfg: ``transformer/config.json``。
        dim: 隐宽。
        heads: 头数。
        layers: 层数。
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
        self.dim = int(cfg['dim'])
        self.ffn = int(cfg['ffn_dim'])
        self.heads = int(cfg['num_heads'])
        self.num_layers = int(cfg['num_layers'])
        self.text_dim = int(cfg['text_dim'])
        self.freq = int(cfg['freq_dim'])
        self.ch = int(cfg['latent_channels'])
        self.base = float(cfg.get('rope_base', 10000.0))
        self.hd = self.dim // self.heads
        self.bands = int(self.hd // 8)

        sh = self.eng.shards(path)
        self._rope_cache: dict[tuple[int, int, int], tuple[Array, Array]] = {}
        self._cfg_rope_cache: dict[tuple[int, int, int, int], tuple[Array, Array]] = {}
        self._text_cache: dict[tuple[int, int, int], tuple[Array, Array]] = {}
        #: 采样循环是否**允许**用 :meth:`forward_cfg` 把 cond/uncond 合成一次前向；
        #: 这一档分辨率到底用不用由 :meth:`use_cfg_batch` 按行数再判一次。
        self.cfg_batch = True
        t0 = time.time()
        W = self._load(sh)
        self.W = W
        if verbose:
            n = sum(a.numel for a in _walk(W) if isinstance(a, Array))
            print(f'[dit] {self.num_layers} layers, {n / 1e9:.2f}B 权重, '
                  f'{time.time() - t0:.1f}s', flush=True)

    # 装载

    def _load(self, sh: Shards) -> dict[str, Any]:
        """把权重全部搬上设备；``rope.bands`` 跳过（表在宿主上重算）。

        Args:
            sh: 权重索引。

        Returns:
            嵌套字典；``layers[i]`` 下是这一层的权重。
        """
        eng, W = self.eng, {}
        W['video_w'] = eng.to_dev(sh.raw('video_embedder.weight'), BF16)
        W['video_b'] = eng.to_dev(sh.raw('video_embedder.bias'), BF16)
        W['tp'] = eng.to_dev(sh.raw('text_embedder.proj.weight'), BF16)
        W['tpb'] = eng.to_dev(sh.raw('text_embedder.proj.bias'), BF16)
        W['tblocks'] = [self._load_tblock(sh, i) for i in (0, 1)]
        W['t0w'] = eng.to_dev(sh.raw('time_embedding.0.weight'), BF16)
        W['t0b'] = eng.to_dev(sh.raw('time_embedding.0.bias'), BF16)
        W['t2w'] = eng.to_dev(sh.raw('time_embedding.2.weight'), BF16)
        W['t2b'] = eng.to_dev(sh.raw('time_embedding.2.bias'), BF16)
        d = self.dim
        sw = sh.raw('shared_block_modulation.weight')
        sb = sh.raw('shared_block_modulation.bias')
        W['mod'] = [(eng.to_dev(sw[i * d:(i + 1) * d], BF16),
                     eng.to_dev(sb[i * d:(i + 1) * d], BF16)) for i in range(6)]
        hsw = sh.raw('video_head_modulation.weight')
        hsb = sh.raw('video_head_modulation.bias')
        W['head'] = [(eng.to_dev(hsw[i * d:(i + 1) * d], BF16),
                      eng.to_dev(hsb[i * d:(i + 1) * d], BF16)) for i in range(2)]
        W['layers'] = [self._load_block(sh, i) for i in range(self.num_layers)]
        W['fn'] = eng.to_dev(sh.raw('final_norm_video.weight'), BF16)
        W['fl'] = eng.to_dev(sh.raw('final_linear_video.weight'), BF16)
        return W

    def _load_tblock(self, sh: Shards, i: int) -> dict[str, Array]:
        """文本精炼块的权重（``qkv`` 融合，带偏置）。

        Args:
            sh: 权重索引。
            i: 块号。

        Returns:
            参数字典。
        """
        eng = self.eng
        p = f'text_embedder.blocks.{i}.'
        qkv = sh.raw(p + 'qkv.weight')
        qkvb = sh.raw(p + 'qkv.bias')
        d = self.dim
        w = {}
        for j, tag in enumerate(('q', 'k', 'v')):
            w[tag] = eng.to_dev(qkv[j * d:(j + 1) * d], BF16)
            w[tag + 'b'] = eng.to_dev(qkvb[j * d:(j + 1) * d], BF16)
        for tag in ('norm1', 'norm2', 'q_norm', 'k_norm'):
            w[tag] = eng.to_dev(sh.raw(p + tag + '.weight'), BF16)
        for tag in ('proj', 'ffn_gate', 'ffn_up', 'ffn_down'):
            w[tag] = eng.to_dev(sh.raw(p + tag + '.weight'), BF16)
            w[tag + 'b'] = eng.to_dev(sh.raw(p + tag + '.bias'), BF16)
        return w

    def _load_block(self, sh: Shards, i: int) -> dict[str, Array]:
        """主块权重（``proj`` 无偏置；``ffn_up_gate`` 拆成上下两份）。

        Args:
            sh: 权重索引。
            i: 块号。

        Returns:
            参数字典。
        """
        eng = self.eng
        p = f'layers.{i}.'
        w = {}
        for tag in ('norm1', 'norm2', 'q_norm', 'k_norm'):
            w[tag] = eng.to_dev(sh.raw(p + tag + '.weight'), BF16)
        for tag in ('q', 'k', 'v', 'o', 'ffn_down'):
            w[tag] = eng.to_dev(sh.raw(p + f'proj.{tag}.weight'), BF16)
        ug = sh.raw(p + 'proj.ffn_up_gate.weight')
        f = self.ffn
        w['ffn_hid'] = eng.to_dev(ug[:f], BF16)
        w['ffn_gate'] = eng.to_dev(ug[f:2 * f], BF16)
        return w

    # 前向

    def _rope(self, height: int, width: int, text: int) -> tuple[np.ndarray, np.ndarray]:
        """四坐标 (r, f, h, w) 的 partial RoPE 表：``[height*width + text, hd]``。

        图像 token 的四坐标是 ``(0, text_length, h-(H-1)/2, w-(W-1)/2)``，文本 token
        是 ``(0, index, 0, 0)``；每个坐标 16 个频率（``hd/8``），四坐标拼成
        ``hd/2 = 64`` 个相位，再按 ``rotate_half`` 的约定拼两遍到 ``hd``。

        Args:
            height: latent 高。
            width: latent 宽。
            text: 文本 token 数。

        Returns:
            ``(cos, sin)``，各 ``[S, hd]`` fp32。
        """
        bands = (1.0 / (self.base ** (np.arange(self.bands, dtype=np.float64) / self.bands)))
        yy, xx = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')
        image = np.stack((np.zeros_like(yy), np.full_like(yy, text),
                          yy - (height - 1) / 2.0, xx - (width - 1) / 2.0), -1)
        image = image.reshape(-1, 4).astype(np.float64)
        txt = np.zeros((text, 4), dtype=np.float64)
        txt[:, 1] = np.arange(text)
        coord = np.concatenate((image, txt), 0)
        phase = coord[:, :, None] * bands[None, None, :]
        sin = np.sin(phase).reshape(len(coord), -1)
        cos = np.cos(phase).reshape(len(coord), -1)
        return (np.concatenate((cos, cos), -1).astype(np.float32),
                np.concatenate((sin, sin), -1).astype(np.float32))

    def _text_refine(self, ctx: Array, sx: int, hw: int, cos: Array, sin: Array) -> Array:
        """文本精炼（embedder 投影 + 2 个 ``TextBlock``），按 ``(ctx, 形状)`` 缓存。

        这两块的输入只有 ctx 与 RoPE 表，都不随 sigma 或 latent 变，而一次采样要跑
        28 步 × CFG 两支 = 56 次前向，原来每次都重算一遍。缓存里留着 ctx 的引用，
        命中与否按对象身份判（不是按地址，地址会被下一个同形状的张量复用）。

        Args:
            ctx: ``[sx, 4096]`` bf16 文本塔输出。
            sx: 文本 token 数。
            hw: 图像 token 数（RoPE 表里文本段的偏移）。
            cos/sin: 全序列的设备 RoPE 表。

        Returns:
            ``[sx, dim]`` 精炼后的文本条件；调用方只读它。
        """
        key = (int(ctx.ptr), sx, hw)
        hit = self._text_cache.get(key)
        if hit is not None and hit[0] is ctx:
            return hit[1]
        eng = self.eng
        text = eng.gemm(ctx, self.W['tp'])
        eng.bias(text, self.W['tpb'])
        for tb in self.W['tblocks']:
            text = self._tblock(tb, text, sx, cos, sin, hw)
        if len(self._text_cache) >= 8:
            self._text_cache.pop(next(iter(self._text_cache)))
        self._text_cache[key] = (ctx, text)
        return text

    def _rope_tables(self, height: int, width: int, text: int) -> tuple[Array, Array]:
        """按 ``(高, 宽, 文本 token 数)`` 缓存的设备 RoPE 表。

        表本身不随 sigma 变，而一次采样要跑 28 步 × CFG 两支 = 56 次前向。原来每次
        都在宿主 fp64 上重算一遍 sin/cos 再上卡，56 次下来是几百毫秒的纯宿主时间。

        Args:
            height: latent 高。
            width: latent 宽。
            text: 文本 token 数。

        Returns:
            ``(cos, sin)``，各 ``[pad8(height*width + text), hd]`` 的设备 fp32。
        """
        key = (height, width, text)
        hit = self._rope_cache.get(key)
        if hit is None:
            cos, sin = self._rope(height, width, text)
            rows = _pad8(len(cos))
            hit = (self.eng.to_dev(_pad_rows(cos, rows), F32),
                   self.eng.to_dev(_pad_rows(sin, rows), F32))
            self._rope_cache[key] = hit
        return hit

    def forward(self, latent: np.ndarray, sigma: float, ctx: Array, *,
                skip_layers: tuple[int, ...] = (), verbose: bool = False) -> np.ndarray:
        """一个采样步：吃 packed latent 与文本条件，吐 ``v``（同形状，fp32）。

        Args:
            latent: ``[1, 128, H, W]`` fp32 packed latent（未反白化，DiT 吃的就是它）。
            sigma: 当前 sigma（timestep 的连续值，与 ``Scheduler.timesteps`` 同量级）。
            ctx: ``[text, 4096]`` bf16 文本塔输出。
            skip_layers: 要跳过的层号（CFG 的 uncond 分支跳最后一层）。
            verbose: 打每层耗时。

        Returns:
            ``[1, 128, H, W]`` fp32。
        """
        eng = self.eng
        b, ch, h, wd = latent.shape
        hw = h * wd
        sx = int(ctx.shape[0])
        s = hw + sx
        t0 = time.time()

        video_in = np.ascontiguousarray(latent[0].reshape(ch, hw).T)  # [hw, ch] fp32
        xv = eng.gemm(eng.to_dev(video_in, BF16), self.W['video_w'])
        eng.bias(xv, self.W['video_b'])

        cos_d, sin_d = self._rope_tables(h, wd, sx)
        text = self._text_refine(ctx, sx, hw, cos_d, sin_d)

        rows = _pad8(s)
        x = eng.zeros((rows, self.dim), BF16)
        eng.moss.cast(xv, BF16, out=x.rows(0, hw))
        eng.moss.cast(text, BF16, out=x.rows(hw, s))
        if verbose:
            print(f'  [dit] embed {1000 * (time.time() - t0):.1f} ms', flush=True)

        mod = self._modulation(sigma)
        skip = set(skip_layers)
        for i, L in enumerate(self.W['layers']):
            if i in skip:
                continue
            t1 = time.time()
            self._block(L, x, mod, rows, cos_d, sin_d, ((0, s),))
            if verbose:
                print(f'  [dit] L{i:02d} {1000 * (time.time() - t1):.1f} ms', flush=True)

        y = eng.rms(x.rows(0, hw), self.W['fn'])
        y = eng.moss.modulate(y, self._head[1], self._head[0])
        out = eng.gemm(y, self.W['fl'])
        v = eng.moss.cast(out, F32).to_numpy()
        return np.ascontiguousarray(v.T.reshape(1, ch, h, wd))

    def _rope_tables_cfg(self, height: int, width: int, sx_c: int,
                         sx_n: int) -> tuple[Array, Array]:
        """两支拼成一条序列之后的 RoPE 表，按 ``(高, 宽, 两支文本长度)`` 缓存。

        Args:
            height: latent 高。
            width: latent 宽。
            sx_c: 正向条件的文本 token 数。
            sx_n: 负向条件的文本 token 数。

        Returns:
            ``(cos, sin)``，各 ``[pad8(两支拼起来的行数), hd]`` fp32。
        """
        key = (height, width, sx_c, sx_n)
        hit = self._cfg_rope_cache.get(key)
        if hit is None:
            cos_c, sin_c = self._rope(height, width, sx_c)
            cos_n, sin_n = self._rope(height, width, sx_n)
            cos = np.concatenate((cos_c, cos_n), 0)
            sin = np.concatenate((sin_c, sin_n), 0)
            rows = _pad8(len(cos))
            hit = (self.eng.to_dev(_pad_rows(cos, rows), F32),
                   self.eng.to_dev(_pad_rows(sin, rows), F32))
            self._cfg_rope_cache[key] = hit
        return hit

    def forward_cfg(self, latent: np.ndarray, sigma: float, ctx: Array, nctx: Array, *,
                    skip_layers: tuple[int, ...] = (), verbose: bool = False
                    ) -> tuple[np.ndarray, np.ndarray]:
        """一个采样步里同时算 cond 与 uncond 两支。

        两支的文本长度不同（负向 prompt 更短），所以做不成 batch=2。这里把它们沿行拼成
        一条序列——``[cond 的 image+text | uncond 的 image+text]``：GEMM 与逐元素算子
        一次算完两支（行之间本来就独立），只有联合注意力按支各发一次。于是每层的发射数
        从 26 次降到 13 次，GEMM 的 M 从 s 抬到 2s；两支共用同一份时间调制，所以
        ``modulate`` / ``res`` 的门也是同一份。

        Args:
            latent: ``[1, 128, H, W]`` fp32 packed latent。
            sigma: 当前 sigma。
            ctx: 正向条件 ``[sx_c, 4096]`` bf16。
            nctx: 负向条件 ``[sx_n, 4096]`` bf16。
            skip_layers: uncond 分支跳过的层号；这些层只算 cond 那几行。
            verbose: 打每层耗时。

        Returns:
            ``(v_cond, v_uncond)``，各 ``[1, 128, H, W]`` fp32。
        """
        eng = self.eng
        b, ch, h, wd = latent.shape
        hw = h * wd
        sx_c = int(ctx.shape[0])
        sx_n = int(nctx.shape[0])
        s_c = hw + sx_c
        total = s_c + hw + sx_n
        t0 = time.time()

        video_in = np.ascontiguousarray(latent[0].reshape(ch, hw).T)  # [hw, ch] fp32
        xv = eng.gemm(eng.to_dev(video_in, BF16), self.W['video_w'])
        eng.bias(xv, self.W['video_b'])

        cos_d, sin_d = self._rope_tables_cfg(h, wd, sx_c, sx_n)
        cos_c, sin_c = self._rope_tables(h, wd, sx_c)
        cos_n, sin_n = self._rope_tables(h, wd, sx_n)
        text_c = self._text_refine(ctx, sx_c, hw, cos_c, sin_c)
        text_n = self._text_refine(nctx, sx_n, hw, cos_n, sin_n)

        rows = _pad8(total)
        x = eng.zeros((rows, self.dim), BF16)
        eng.moss.cast(xv, BF16, out=x.rows(0, hw))
        eng.moss.cast(text_c, BF16, out=x.rows(hw, s_c))
        eng.moss.cast(xv, BF16, out=x.rows(s_c, s_c + hw))
        eng.moss.cast(text_n, BF16, out=x.rows(s_c + hw, total))
        if verbose:
            print(f'  [dit] embed {1000 * (time.time() - t0):.1f} ms', flush=True)

        mod = self._modulation(sigma)
        skip = set(skip_layers)
        for i, L in enumerate(self.W['layers']):
            t1 = time.time()
            if i in skip:
                # 跳过的这一层只算 cond：行数给 s_c（不补齐），否则 xs 会把 uncond 的头几行
                # 一起卷进残差里写坏。补行的 7 次 cast 就留在这一层。
                self._block(L, x, mod, s_c, cos_d.rows(0, s_c), sin_d.rows(0, s_c),
                            ((0, s_c),))
            else:
                self._block(L, x, mod, rows, cos_d, sin_d, ((0, s_c), (s_c, total)))
            if verbose:
                print(f'  [dit] L{i:02d} {1000 * (time.time() - t1):.1f} ms', flush=True)

        outs = []
        for start in (0, s_c):
            y = eng.rms(x.rows(start, start + hw), self.W['fn'])
            y = eng.moss.modulate(y, self._head[1], self._head[0])
            out = eng.gemm(y, self.W['fl'])
            v = eng.moss.cast(out, F32).to_numpy()
            outs.append(np.ascontiguousarray(v.T.reshape(1, ch, h, wd)))
        return outs[0], outs[1]

    def use_cfg_batch(self, hw: int, sx_c: int, sx_n: int) -> bool:
        """这一档分辨率该不该把 cond/uncond 拼成一次前向。

        Args:
            hw: 图像 token 数（``latent`` 的 ``H*W``）。
            sx_c: 正向条件的文本 token 数。
            sx_n: 负向条件的文本 token 数。

        Returns:
            允许批融合且拼起来的行数不超过 :data:`CFG_BATCH_MAX_ROWS` 时为 ``True``。
        """
        return self.cfg_batch and 2 * hw + sx_c + sx_n <= CFG_BATCH_MAX_ROWS

    def _modulation(self, sigma: float) -> tuple[Array, ...]:
        """算时间嵌入与 6 组调制（batch=1，全部是 ``[1, dim]``）。

        Args:
            sigma: 当前 sigma。

        Returns:
            ``(shift_a, scale_a, gate_a, shift_f, scale_f, gate_f)`` 与头调制存在
            ``self._head``。
        """
        eng = self.eng
        half = self.freq // 2
        freq = 10000.0 ** (-np.arange(half, dtype=np.float64) / half)
        phase = np.float64(np.float32(sigma)) * freq
        emb = np.concatenate((np.cos(phase), np.sin(phase))).astype(np.float32)[None]
        t = eng.gemm(eng.to_dev(emb, BF16), self.W['t0w'])
        eng.bias(t, self.W['t0b'])
        t = eng.moss.silu(t)
        t = eng.gemm(t, self.W['t2w'])
        eng.bias(t, self.W['t2b'])
        mod = []
        for wgt, bs in self.W['mod']:
            c = eng.gemm(t, wgt)
            mod.append(eng.bias(c, bs))
        hd = []
        for wgt, bs in self.W['head']:
            c = eng.gemm(t, wgt)
            hd.append(eng.bias(c, bs))
        self._head = hd
        return tuple(mod)

    def _tblock(self, tb: dict, text: Array, s: int, cos: Array, sin: Array,
                hw: int) -> Array:
        """文本精炼块（qkv 融合、per-head q/k norm、SwiGLU 变体）。

        Args:
            tb: 块权重。
            text: ``[s, dim]`` 激活。
            s: token 数。
            cos/sin: 全序列的 RoPE 表（本块只用文本那段，由调用方切好）。
            hw: 图像 token 数（表里文本段的偏移）。

        Returns:
            ``[s, dim]``。
        """
        eng, d, nh, hd = self.eng, self.dim, self.heads, self.hd
        n = eng.rms(text, tb['norm1'])
        q = eng.gemm(n, tb['q'])
        eng.bias(q, tb['qb'])
        k = eng.gemm(n, tb['k'])
        eng.bias(k, tb['kb'])
        v = eng.gemm(n, tb['v'])
        eng.bias(v, tb['vb'])
        qn = eng.rms(q.view((s * nh, hd)), tb['q_norm']).view((s, nh, hd))
        kn = eng.rms(k.view((s * nh, hd)), tb['k_norm']).view((s, nh, hd))
        tcos = _rows(cos, hw, hw + s)
        tsin = _rows(sin, hw, hw + s)
        qr, kr = eng.attn.rope_apply(qn, kn, tcos, tsin, rotary_dim=hd)
        o = eng.attn.flash_attn_bf16(qr.view((1, s, nh, hd)), kr.view((1, s, nh, hd)),
                                    v.view((1, s, nh, hd)))
        if o is None:
            raise RuntimeError('flash_attn_bf16 refused the shape')
        y = eng.gemm(o.view((s, d)), tb['proj'])
        eng.bias(y, tb['projb'])
        eng.moss.res(text, y)

        n = eng.rms(text, tb['norm2'])
        g = eng.gemm(n, tb['ffn_gate'])
        eng.bias(g, tb['ffn_gateb'])
        u = eng.gemm(n, tb['ffn_up'])
        eng.bias(u, tb['ffn_upb'])
        a = eng.moss.situ(u, g)
        y = eng.gemm(a, tb['ffn_down'])
        eng.bias(y, tb['ffn_downb'])
        return eng.moss.res(text, y)

    def _block(self, L: dict, x: Array, mod: tuple[Array, ...], rows: int, cos: Array,
               sin: Array, spans: tuple[tuple[int, int], ...]) -> None:
        """一个主块：调制 → 联合注意力 → 调制 → FFN，两处残差都带门。

        Args:
            L: 块权重。
            x: 残差流，只动前 ``rows`` 行（就地）。
            mod: 6 组调制。
            rows: 这一层的 GEMM 与逐元素算子算多少行。调用方给的是补到 8 的倍数的行数
                （cublas 在奇数 M 上会掉到 2 TFLOP/s），补出来的尾行是 0、只参与
                GEMM，不进注意力。
            cos/sin: 前 ``rows`` 行的 RoPE 表。
            spans: 注意力分段，每段是一次独立的联合自注意力，落在真实行之内。单支时是
                ``((0, s),)``；CFG 批融合时两支各占一段，因为联合注意力不能跨支。

        Raises:
            RuntimeError: flash attention 拒绝这个形状（head dim 不是 128）。
        """
        eng, d, nh, hd = self.eng, self.dim, self.heads, self.hd
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod
        xs = x.rows(0, rows)
        y = eng.moss.modulate(eng.rms(xs, L['norm1']), scale_a, shift_a)
        q = eng.gemm(y, L['q'])
        k = eng.gemm(y, L['k'])
        v = eng.gemm(y, L['v'])
        qn = eng.rms(q.view((rows * nh, hd)), L['q_norm']).view((rows, nh, hd))
        kn = eng.rms(k.view((rows * nh, hd)), L['k_norm']).view((rows, nh, hd))
        qr, kr = eng.attn.rope_apply(qn, kn, cos, sin, rotary_dim=hd)
        wide = nh * hd
        o = eng.empty((rows, nh, hd), BF16)
        for start, stop in spans:
            n = stop - start
            part = eng.attn.flash_attn_bf16(
                qr.view((rows, wide)).rows(start, stop).view((1, n, nh, hd)),
                kr.view((rows, wide)).rows(start, stop).view((1, n, nh, hd)),
                v.rows(start, stop).view((1, n, nh, hd)),
                out=o.view((rows, wide)).rows(start, stop).view((1, n, nh, hd)))
            if part is None:
                raise RuntimeError('flash_attn_bf16 refused the shape')
        y = eng.gemm(o.view((rows, d)), L['o'])
        eng.moss.res(xs, y, gate_a)

        y = eng.moss.modulate(eng.rms(xs, L['norm2']), scale_f, shift_f)
        hid = eng.gemm(y, L['ffn_hid'])
        gate = eng.gemm(y, L['ffn_gate'])
        a = eng.moss.situ(hid, gate)
        y = eng.gemm_wide(a, L['ffn_down'])
        eng.moss.res(xs, y, gate_f)


def _rows(a: Array, start: int, stop: int) -> Array:
    """按行切一段连续视图。

    Args:
        a: 二维数组。
        start: 起始行（含）。
        stop: 结束行（不含）。

    Returns:
        ``[stop - start, cols]`` 的视图。
    """
    return a.rows(start, stop)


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
