"""Qwen-Image-2.1 的 VAE（Wan 起家的 3D 卷积堆），纯 cxrt、全程 fp32。

Module: ``coffin/models/qwenimage``。不 import torch。

结构（键名与 ``modules.txt`` 逐一对上）：

* encoder：``conv_in 4→96`` → 5 个 ``ResidualDownBlock``（96→96 / 96→192 /
  192→384 / 384→768 / 768→768，前四个各带 stride-2 卷积与 ``AvgDown3D`` 捷径）
  → mid(768) → ``RMS_norm`` + SiLU → ``conv_out 768→128`` → ``quant_conv`` 1×1
* decoder：``post_quant_conv`` 1×1 → ``conv_in 64→1152`` → mid(1152) →
  5 个 ``ResidualUpBlock``（1152 / 1152 / 576 / 288 / 144，前四个各带
  nearest-2× 卷积与 ``DupUp3D`` 捷径）→ ``RMS_norm`` + SiLU → ``conv_out 144→4``

Constraints:
    * **按单帧写**：视频那条时间轴（``time_conv``、``feat_cache``）在 T=1 且
      cache 全 ``None`` 时是恒等，所以这里直接把它拆掉——但 ``AvgDown3D``/``DupUp3D``
      的 ``factor_t`` 仍按公式（补零帧 / 切前帧）算，因为它在 T=1 下**不是**恒等。
    * **encoder 最后一个 block 会翻倍残差**：``AvgDown3D(C, C, 1, 1)`` 的
      ``group_size`` 是 1，即恒等映射，参考实现的 ``forward`` 照样 ``x + shortcut(x)``。
      去掉这一加，最后一层的量级差 2 倍，解码图不会崩但 golden 对不上。
    * 权重是全 ``float32``：不转 bf16。VAE 只跑一次，而 bf16 的 ``l2norm`` 会在
      ``normalize`` 上落一次额外的舍入（参考实现里 fp32 张量走的是
      ``needs_fp32_normalize=False`` 那条无 cast 路径）。
    * mid 注意力是**空间维**单头（``q[C,HW]@k[C,HW]^T`` 之后 softmax 沿 HW），
      与 MOSS 的 ``AttentionBlock``（沿通道）方向相反，不能照抄。``1/sqrt(C)`` 折进
      ``to_q`` 载荷里，省一个标量乘法。按行分块算，块内 softmax 覆盖整行。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from cxrt import Array, F32
from models.qwenimage.rt import Eng, Shards, dev_f32, squeeze_gamma, to_f32

#: ``F.normalize`` 的分母下限（torch 默认）。
EPS = 1e-12

#: 3×3 卷积实现：``gemm``（im2col + fp32 GEMM，默认）/ ``tiled``（分块共享内存）/
#: ``old``（``moss.conv2d`` 标量版）。
_CONV = os.environ.get('QWENIMG_CONV', 'gemm')

#: im2col 一次摊开的 token 行数：``A`` 要占 ``rows × 9 × Cin × 4`` 字节。
_SEG = 4096

#: mid 注意力的查询分块行数：4096 token 时一行 score 是 16 KB，块内再乘一次。
CHUNK = 1024


class Vae:
    """编码器 + 解码器。

    Attributes:
        cfg: ``vae/config.json``。
        mean: ``(z_dim,)`` latent 均值（fp32）。
        std: ``(z_dim,)`` latent 标准差（fp32）。
    """

    def __init__(self, eng: Eng, path: str | Path, verbose: bool = True) -> None:
        """装载全部权重。

        Args:
            eng: 算子面。
            path: ``vae`` 目录。
            verbose: 打印摘要。
        """
        self.eng = eng
        self.etrace = None          # 设成 {} 即开启逐块抓取（对拍用）
        self._w9c: dict[tuple[int, int, int], Array] = {}   # 3×3 权重的 GEMM 版重排缓存
        self._bufs: dict[Any, Array] = {}                   # im2col / GEMM 的复用缓冲
        cfg = json.loads((Path(path) / 'config.json').read_text())
        self.cfg = cfg
        self.z = int(cfg.get('z_dim', 64))
        self.mean = to_f32(cfg['latents_mean'])
        self.std = to_f32(cfg['latents_std'])
        self._plan(cfg)
        sh = Shards(path)
        t0 = time.time()
        self.W = self._load(sh)
        self.n = sum(1 for k in sh.keys() if k.endswith('.weight') or k.endswith('.gamma'))
        if verbose:
            print(f'[vae] {self.n} 个权重块, {time.time() - t0:.1f}s', flush=True)

    # 形状规划

    def _plan(self, cfg: dict[str, Any]) -> None:
        """按参考实现的规则算出逐 block 的通道与因子。

        Args:
            cfg: ``vae/config.json``。

        Raises:
            ValueError: ``dim_mult`` 与 ``num_res_blocks`` 组合不合期望。
        """
        self.base = int(cfg.get('base_dim', 96))
        self.dbase = int(cfg.get('decoder_base_dim') or self.base)
        self.mult = [int(u) for u in cfg.get('dim_mult', [1, 2, 4, 8, 8])]
        self.nrb = int(cfg.get('num_res_blocks', 2))
        self.td = [bool(v) for v in cfg.get('temperal_downsample', [False, True, True, True])]
        dims_e = [self.base * u for u in [1] + self.mult]
        dims_d = [self.dbase * u for u in [self.mult[-1]] + self.mult[::-1]]
        last = len(self.mult) - 1
        if len(self.td) < last:
            raise ValueError(f'temperal_downsample 只有 {len(self.td)} 项, 需要 {last}')
        # (cin, cout, ft, fs, 是否降采样 / 上采样)
        self.enc = []
        for i, (ci, co) in enumerate(zip(dims_e[:-1], dims_e[1:])):
            flag = i != last
            self.enc.append((ci, co, 2 if (flag and self.td[i]) else 1, 2 if flag else 1, flag))
        self.dec = []
        tu = self.td[::-1]
        for i, (ci, co) in enumerate(zip(dims_d[:-1], dims_d[1:])):
            flag = i != last
            self.dec.append((ci, co, 2 if (flag and tu[i]) else 1, 2 if flag else 1, flag))

    # 装载

    def _load(self, sh: Shards) -> dict[str, Any]:
        """把权重搬上设备。

        Args:
            sh: 权重索引。

        Returns:
            嵌套字典，键见 :meth:`decode` 的推导顺序。
        """
        W: dict[str, Any] = {}
        W['pq'] = self._wb(sh, 'post_quant_conv')
        W['in'] = self._wb(sh, 'decoder.conv_in')
        W['dmid'] = [self._resnet(sh, f'decoder.mid_block.resnets.{i}') for i in range(2)]
        W['dattn'] = self._attn(sh, 'decoder.mid_block.attentions.0')
        W['dno'] = dev_f32(self.eng, squeeze_gamma(sh.raw('decoder.norm_out.gamma')))
        W['dout'] = self._wb(sh, 'decoder.conv_out')
        up = []
        for b, (_, _, _, _, flag) in enumerate(self.dec):
            blocks = [self._resnet(sh, f'decoder.up_blocks.{b}.resnets.{r}')
                      for r in range(self.nrb + 1)]
            sampler = self._wb(sh, f'decoder.up_blocks.{b}.upsampler.resample.1') if flag else None
            up.append((blocks, sampler))
        W['up'] = up

        W['ein'] = self._wb(sh, 'encoder.conv_in')
        dn = []
        for b, (_, _, _, _, flag) in enumerate(self.enc):
            blocks = [self._resnet(sh, f'encoder.down_blocks.{b}.resnets.{r}')
                      for r in range(self.nrb)]
            sampler = self._wb(sh, f'encoder.down_blocks.{b}.downsampler.resample.1') if flag else None
            dn.append((blocks, sampler))
        W['dn'] = dn
        W['emid'] = [self._resnet(sh, f'encoder.mid_block.resnets.{i}') for i in range(2)]
        W['eattn'] = self._attn(sh, 'encoder.mid_block.attentions.0')
        W['eno'] = dev_f32(self.eng, squeeze_gamma(sh.raw('encoder.norm_out.gamma')))
        W['eout'] = self._wb(sh, 'encoder.conv_out')
        W['quant'] = self._wb(sh, 'quant_conv')
        return W

    def _wb(self, sh: Shards, prefix: str) -> tuple[Array, Array]:
        """一个 ``Conv2d``/``Conv3d`` 的 ``(weight, bias)``。

        Args:
            sh: 权重索引。
            prefix: 键前缀（``.weight`` / ``.bias`` 自动补）。

        Returns:
            ``weight`` 形状 ``[Cout, Cin, ks, ks]``（3D 卷积的 ``ks_t=1`` 已折掉），
            ``bias`` 形状 ``[Cout]``。
        """
        w = sh.raw(prefix + '.weight')
        if w.ndim == 5:
            # CausalConv3d 的核是 (1, ks, ks)；T=1 单帧时它就是 2D 卷积。
            if w.shape[2] != 1:
                raise ValueError(f'{prefix}: 时间核 {w.shape[2]} != 1，本路径只支持单帧')
            w = w[:, :, 0]
        return dev_f32(self.eng, w), dev_f32(self.eng, sh.raw(prefix + '.bias'))

    def _resnet(self, sh: Shards, prefix: str) -> dict[str, Any]:
        """一个 ``QwenImage21ResidualBlock``。

        Args:
            sh: 权重索引。
            prefix: 该 block 的键前缀。

        Returns:
            ``{'n1','n2','c1','c2','short'}``；``short`` 为 ``None`` 表示通道未变。
        """
        d = {'n1': dev_f32(self.eng, squeeze_gamma(sh.raw(prefix + '.norm1.gamma'))),
             'n2': dev_f32(self.eng, squeeze_gamma(sh.raw(prefix + '.norm2.gamma'))),
             'c1': self._wb(sh, prefix + '.conv1'),
             'c2': self._wb(sh, prefix + '.conv2')}
        key = prefix + '.conv_shortcut.weight'
        d['short'] = self._wb(sh, prefix + '.conv_shortcut') if key in sh else None
        return d

    def _attn(self, sh: Shards, prefix: str) -> dict[str, Any]:
        """``AttentionBlock``：``to_qkv`` 拆三份，``1/sqrt(C)`` 折进 ``q``。

        Args:
            sh: 权重索引。
            prefix: 键前缀。

        Returns:
            ``{'norm','q','k','v','o'}``，其中 ``q``/``k``/``v``/``o`` 是
            ``(weight [C,C,1,1], bias [C])``。
        """
        w = to_f32(sh.raw(prefix + '.to_qkv.weight'))
        b = to_f32(sh.raw(prefix + '.to_qkv.bias'))
        c = w.shape[1]
        s = float(c) ** -0.5
        parts = []
        for i in range(3):
            wi = w[i * c:(i + 1) * c]
            bi = b[i * c:(i + 1) * c]
            if i == 0:  # q: 预先缩放，等价于 SDPA 的 scale
                wi = wi * s
                bi = bi * s
            parts.append((dev_f32(self.eng, wi), dev_f32(self.eng, bi)))
        return {'norm': dev_f32(self.eng, squeeze_gamma(sh.raw(prefix + '.norm.gamma'))),
                'q': parts[0], 'k': parts[1], 'v': parts[2],
                'o': self._wb(sh, prefix + '.proj')}

    # 基础算子

    def _conv(self, x: Array, wb: tuple[Array, Array], ks: int,
              out: Array | None = None) -> Array:
        """对称 padding 的稠密卷积。

        3×3 走 ``qwen.conv3x3``（共享内存分块，一块 8 通道 × 128 列），1×1 仍走
        ``moss.conv2d``：后者一块一行一通道、每个 FMA 都要摸显存，实测 ~1 TFLOP/s，
        1024² 解码的 37.5 s 里九成耗在这里。``QWENIMG_CONV=old`` 可切回旧路径对照。

        Args:
            x: ``[Cin, H, W]`` fp32。
            wb: ``(weight, bias)``。
            ks: 核大小（1 或 3）。
            out: 目的地；``None`` 时分配。

        Returns:
            ``[Cout, H, W]``。
        """
        if ks == 3 and _CONV == 'gemm':
            return self._conv3x3_gemm(x, wb, out)
        if ks == 3 and _CONV == 'tiled':
            c_out = int(wb[0].shape[0])
            if out is None:
                out = self.eng.empty((c_out, int(x.shape[1]), int(x.shape[2])), F32)
            return self.eng.qwen.conv3x3(x, wb[0], wb[1], out)
        return self.eng.moss.conv2d(x, wb[0], wb[1], out, ks=ks, pad=ks // 2)

    def _packed_w9(self, w: Array, cout: int, cin: int) -> Array:
        """``[Cout, Cin, 3, 3]`` 的重排版 ``[Cout, 9*Cin]``（首次用到时做一次并缓存）。

        权重常驻（``self.W`` 一直持有），所以按 ``ptr`` 缓存不会碰到「地址复用」。
        """
        key = (w.ptr, cout, cin)
        got = self._w9c.get(key)
        if got is None:
            got = self.eng.empty((cout, 9 * cin), F32)
            self.eng.qwen.w9(w, got)
            self._w9c[key] = got
        return got

    def _conv3x3_gemm(self, x: Array, wb: tuple[Array, Array], out: Array | None) -> Array:
        """3×3 卷积＝im2col 摊成 ``K = 9*Cin`` 之后一次 fp32 GEMM。

        按 ``_SEG`` 个 token 一段：``A [rows, 9Cin]`` 由 ``im2col9`` 转置式摊开，
        ``gemm_f32(w9 [Cout, 9Cin], A)`` 得 ``[Cout, rows]``，``blit_cols`` 带着 bias
        写进 ``out`` 的对应列。fp32 全程不变（只换了访存和乘加的组织方式）。

        末段可能不满 ``_SEG``：``im2col9`` 对越界 token 写 0、GEMM 照满算，
        ``blit_cols`` 只拷有效列，省掉「每段一个新缓冲」的开销。
        """
        eng = self.eng
        cin, h, wd = (int(v) for v in x.shape)
        cout = int(wb[0].shape[0])
        hw = h * wd
        if out is None:
            out = eng.empty((cout, h, wd), F32)
        flat = out.view((cout, hw))
        w9 = self._packed_w9(wb[0], cout, cin)
        a = self._bufs.get(('a', cin))
        if a is None:
            a = eng.empty((_SEG, 9 * cin), F32)
            self._bufs[('a', cin)] = a
        tmp = self._bufs.get(('t', cout))
        if tmp is None:
            tmp = eng.empty((cout, _SEG), F32)
            self._bufs[('t', cout)] = tmp
        for off in range(0, hw, _SEG):
            eng.qwen.im2col9(x, a, off, _SEG)
            eng.gemm_f32(w9, a, tmp)
            eng.qwen.blit_cols(tmp, wb[1], flat, off, hw, rows=min(_SEG, hw - off))
        return out

    def _lin(self, x: Array, wb: tuple[Array, Array]) -> Array:
        """1×1 卷积＝GEMM：``x [n, Cin] @ w [Cout, Cin]^T + b``。

        ``to_qkv``/``quant_conv``/``proj`` 都是 1×1，把空间维摊成 token 行更省事，
        也免得给 ``conv2d`` 造一个假的 ``[Cin, 1, n]`` 形状。

        Args:
            x: ``[n, Cin]`` fp32。
            wb: ``(weight [Cout, Cin, 1, 1], bias [Cout])``。

        Returns:
            ``[n, Cout]``。
        """
        w = wb[0].view((int(wb[0].shape[0]), int(wb[0].shape[1])))
        return self.eng.bias(self.eng.gemm_f32(x, w), wb[1])

    def _norm(self, x: Array, gamma: Array) -> Array:
        """Wan 的 ``RMS_norm(images=False)``：跨通道 L2 归一 + ``sqrt(C)`` + 增益。"""
        return self.eng.qwen.l2norm(x, gamma, eps=EPS)

    def _silu(self, x: Array) -> Array:
        """``x * sigmoid(x)``（新开一块，避免原地改残差流）。"""
        return self.eng.moss.silu(x)

    def _resnetblock(self, x: Array, d: dict[str, Any]) -> Array:
        """``h = shortcut(x); x = conv2(silu(norm2(conv1(silu(norm1(x)))))); x + h``。

        Args:
            x: ``[C, H, W]`` fp32；**会被就地改写**（通道不变时残差加在它身上）。
            d: 该 block 的权重。

        Returns:
            残差流。
        """
        h = x if d['short'] is None else self._conv(x, d['short'], 1)
        x = self._conv(self._silu(self._norm(x, d['n1'])), d['c1'], 3)
        x = self._conv(self._silu(self._norm(x, d['n2'])), d['c2'], 3)
        return self.eng.moss.res(h, x)

    def _attention(self, x: Array, d: dict[str, Any]) -> Array:
        """空间维单头注意力 + 残差。

        Args:
            x: ``[C, H, W]`` fp32。
            d: 该 block 的权重（``q`` 已含 ``1/sqrt(C)``）。

        Returns:
            ``x + proj(attn)``。
        """
        eng = self.eng
        c, h, w = (int(v) for v in x.shape)
        n = h * w
        xn = eng.moss.transpose(self._norm(x, d['norm']).view((c, n)))
        q = self._lin(xn, d['q'])
        k = self._lin(xn, d['k'])
        v = self._lin(xn, d['v'])
        kt = eng.moss.transpose(k)
        vt = eng.moss.transpose(v)
        out = eng.empty((n, c), F32)
        for s in range(0, n, CHUNK):
            e = min(s + CHUNK, n)
            qs = q.rows(s, e)
            probs = eng.gemm_f32(qs, k)          # [e-s, n] = qs @ k^T
            eng.moss.softmax(probs)              # 整行归一，分块不影响结果
            eng.gemm_f32(probs, vt, out.rows(s, e))
        out = eng.moss.transpose(out).view((c, h, w))
        res = self._conv(out, d['o'], 1)
        return eng.moss.res(x, res)

    def _mid(self, x: Array, resnets: list[dict[str, Any]], attn: dict[str, Any]) -> Array:
        """``MidBlock``：resnet → attention → resnet。"""
        x = self._resnetblock(x, resnets[0])
        x = self._attention(x, attn)
        return self._resnetblock(x, resnets[1])

    # ------------------------------------------------------------- 解码

    def decode(self, z: np.ndarray, verbose: bool = False, denorm: bool = True) -> np.ndarray:
        """解一对 latent → 像素（4 通道，含 alpha 前的占位通道）。

        Args:
            z: ``[64, H, W]`` 或 ``[1, 64, H, W]``。
            verbose: 打每段耗时。
            denorm: ``True`` 时按流水线约定先把 ``z`` 反归一化（``z*std+mean``）；
                ``False`` 表示 ``z`` 已是 VAE 的原始 latent（对拍 golden 时用，
                因为 golden 里那次 ``vae.decode`` 直接吃的是归一化值）。

        Returns:
            ``[1, 4, 16H, 16W]`` fp32，clamp 到 ``[-1, 1]``。
        """
        eng = self.eng
        t0 = time.time()
        z = np.asarray(z, dtype=np.float32)
        # 参考实现的 latent 是 5-D ``[B, C, T=1, H, W]``，引擎整条按 2-D 走：
        if z.ndim == 5:
            z = z[0, :, 0]
        elif z.ndim == 4:
            z = z[0]
        raw = z * self.std.reshape(-1, 1, 1) + self.mean.reshape(-1, 1, 1) if denorm else z
        x = dev_f32(eng, raw)
        x = self._conv(x, self.W['pq'], 1)
        x = self._conv(x, self.W['in'], 3)
        if self.etrace is not None:
            self.etrace['d_in'] = x.to_numpy().copy()
        if verbose:
            print(f'  [vae] in {1000 * (time.time() - t0):.0f} ms', flush=True)
        x = self._mid(x, self.W['dmid'], self.W['dattn'])
        if self.etrace is not None:
            self.etrace['d_mid'] = x.to_numpy().copy()
        if verbose:
            print(f'  [vae] mid {1000 * (time.time() - t0):.0f} ms', flush=True)
        for i, (blocks, sampler) in enumerate(self.W['up']):
            x = self._up(x, blocks, sampler, self.dec[i])
            if self.etrace is not None:
                self.etrace[f'd_up{i}'] = x.to_numpy().copy()
            if verbose:
                print(f'  [vae] up{i} {int(x.shape[0])}ch {int(x.shape[1])}px '
                      f'{1000 * (time.time() - t0):.0f} ms', flush=True)
        x = self._conv(self._silu(self._norm(x, self.W['dno'])), self.W['dout'], 3)
        out = x.to_numpy()[None]
        np.clip(out, -1.0, 1.0, out=out)
        if verbose:
            print(f'  [vae] done {time.time() - t0:.1f}s', flush=True)
        return out

    def _up(self, x: Array, blocks: list[dict[str, Any]], sampler: tuple[Array, Array] | None,
            plan: tuple[int, int, int, int, bool]) -> Array:
        """一个 ``ResidualUpBlock``：捷径先算（要原样输入），再走主路。

        Args:
            x: ``[Cin, H, W]``。
            blocks: ``num_res_blocks + 1`` 个 residual block。
            sampler: ``(weight, bias)`` 或 ``None``（最后一个 block 不上采样）。
            plan: ``(cin, cout, ft, fs, up_flag)``。

        Returns:
            主路输出 + 上采样后的捷径。
        """
        cin, cout, ft, fs, up_flag = plan
        short = None
        if up_flag:
            oh = int(x.shape[1]) * fs
            ow = int(x.shape[2]) * fs
            # 单帧解码（first_chunk=True）只留最后 ft-1 帧，所以 T 维恒为 1。
            short = self.eng.empty((cout, 1, oh, ow), F32)
            self.eng.qwen.dupup(x, short, ft=ft, fs=fs, repeats=cout * ft * fs * fs // cin,
                                skip=ft - 1)
        for d in blocks:
            x = self._resnetblock(x, d)
        if up_flag:
            x = self._conv(self.eng.moss.upsample2x(x), sampler, 3)
            # dupup 只留了最后一帧，形状已经和主路一致。
            return self.eng.moss.res(x, short)
        return x

    # ------------------------------------------------------------- 编码

    def encode(self, pixels: np.ndarray, verbose: bool = False) -> np.ndarray:
        """像素 → 归一化 latent（取高斯分布的均值）。

        Args:
            pixels: ``[4, H, W]`` 或 ``[1, 4, H, W]`` fp32，范围 ``[-1, 1]``，
                第 4 通道是 alpha（参考实现填 1）。
            verbose: 打每段耗时。

        Returns:
            ``[64, H/16, W/16]`` fp32，**已归一化**。
        """
        eng = self.eng
        t0 = time.time()
        p = np.asarray(pixels, dtype=np.float32)
        if p.ndim == 4:
            p = p[0]
        x = dev_f32(eng, p)
        x = self._conv(x, self.W['ein'], 3)
        if self.etrace is not None:
            self.etrace['in'] = x.to_numpy().copy()
        for i, (blocks, sampler) in enumerate(self.W['dn']):
            x = self._down(x, blocks, sampler, self.enc[i])
            if self.etrace is not None:
                self.etrace[f'down{i}'] = x.to_numpy().copy()
            if verbose:
                print(f'  [vae] down{i} {int(x.shape[0])}ch {int(x.shape[1])}px '
                      f'{1000 * (time.time() - t0):.0f} ms', flush=True)
        x = self._mid(x, self.W['emid'], self.W['eattn'])
        if self.etrace is not None:
            self.etrace['e_mid'] = x.to_numpy().copy()
        n = self._norm(x, self.W['eno'])
        if self.etrace is not None:
            self.etrace['e_norm'] = n.to_numpy().copy()
        x = self._conv(self._silu(n), self.W['eout'], 3)
        if self.etrace is not None:
            self.etrace['e_out'] = x.to_numpy().copy()
        x = self._conv(x, self.W['quant'], 1)
        if self.etrace is not None:
            self.etrace['quant'] = x.to_numpy().copy()
        # quant_conv 出 2*z_dim，前一半是均值（DiagonalGaussianDistribution 约定）。
        mean = x.view((2 * self.z, int(x.shape[1]) * int(x.shape[2]))).rows(0, self.z)
        lat = mean.to_numpy().reshape(self.z, int(x.shape[1]), int(x.shape[2]))
        if self.etrace is not None:
            self.etrace['e_mean'] = lat.copy()
        lat = (lat - self.mean.reshape(-1, 1, 1)) / self.std.reshape(-1, 1, 1)
        if verbose:
            print(f'  [vae] encode done {time.time() - t0:.1f}s', flush=True)
        return lat

    def _down(self, x: Array, blocks: list[dict[str, Any]],
              sampler: tuple[Array, Array] | None, plan: tuple[int, int, int, int, bool]) -> Array:
        """一个 ``ResidualDownBlock``：捷径先算，再 resnet → stride-2，最后相加。

        Args:
            x: ``[Cin, H, W]``。
            blocks: ``num_res_blocks`` 个 residual block。
            sampler: ``(weight, bias)`` 或 ``None``。
            plan: ``(cin, cout, ft, fs, down_flag)``。

        Returns:
            主路输出 + 降采样后的捷径。
        """
        cin, cout, ft, fs, down_flag = plan
        # 捷径：avgdown 的 group_size = cin*ft*fs*fs/cout（跨通道扁平序）。
        group = cin * ft * fs * fs // cout
        pad_t = (ft - 1) % ft        # T=1 时前补 ft-1 帧
        oh = int(x.shape[1]) // fs
        ow = int(x.shape[2]) // fs
        short = self.eng.empty((cout, oh, ow), F32)
        self.eng.qwen.avgdown(x, short, ft=ft, fs=fs, group=group, pad_t=pad_t)
        for d in blocks:
            x = self._resnetblock(x, d)
        if down_flag:
            out = self.eng.empty((cout, (int(x.shape[1]) + 1 - 3) // 2 + 1,
                                  (int(x.shape[2]) + 1 - 3) // 2 + 1), F32)
            x = self.eng.qwen.conv2d_ds(x, sampler[0], sampler[1], out)
        return self.eng.moss.res(x, short)

    def _ds_out(self, x: Array, sampler: tuple[Array, Array]) -> Array:
        """给 stride-2 卷积分配输出（``H_o = (H + 1 - 3)/2 + 1 = H/2``）。

        已由 :meth:`_down` 内联，保留此函数仅为被外部脚本复用时一致。
        """
        cin, h, w = (int(v) for v in x.shape)
        cout = int(sampler[0].shape[0])
        return self.eng.empty((cout, (h + 1 - 3) // 2 + 1, (w + 1 - 3) // 2 + 1), F32)
