"""FLUX.2 VAE 解码器，纯 cxrt 实现（全程 fp32）。

Module: ``coffin/models/mossimage``。

按 checkpoint 键位手写的解码器，结构照 ``moss-golden/engine/vae.py``：

* ``post_quant_conv``（1x1，32→32）→ ``conv_in``（3x3，32→384）
* mid：[Resnet, AttentionBlock, Resnet]（**顺序不能改**：attention 在中间那一段）
* 4 个 up_block，每个 3 个 Resnet，前若干个带 2x 最近邻上采样 + 3x3 conv
* ``conv_norm_out``（GroupNorm+SiLU）→ ``conv_out``（3x3，96→3）

Constraints:
    * 全程 fp32：VAE 只跑一次，稳定比快重要，而且 checkpoint 的权重本来就是 fp32。
    * 卷积走 im2col + cublas f32 GEMM（步长 1、对称 padding、核 1 或 3），权重按
      ``[Cout, Cin, ks, ks]`` 摊平成 ``[Cout, Cin*ks*ks]`` 直接当 GEMM 的右操作数，
      一次转置都不做。逐输出点的直卷积内核（``moss.conv2d``）留在算子面里，只是不再
      是这条路径的默认。
    * AttentionBlock 是**沿通道**的单头注意力（``probs = q[C,N] @ k[C,N]^T``，
      softmax 沿 C），不是沿空间。``1/sqrt(C)`` 的缩放折进 ``to_q`` 的权重里——省掉
      一个标量乘法内核，而 q 只用来算 probs，折进去是等价的。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from cxrt import Array, F32
from models.mossimage.rt import Eng, Shards

#: GroupNorm 的组数与 eps（``AutoencoderKLFlux2`` 的 decoder 固定值）。
GROUPS = 32
EPS = 1e-6

#: im2col 分带的显存上限。1024 图上整幅摊开是 3.6 GiB，而三块常驻之后卡上只剩
#: 4 GiB 出头，所以按这个上限分带。
_COL_BYTES = 256 << 20


class Vae:
    """FLUX.2 解码器。

    Attributes:
        cfg: ``vae/config.json``。
    """

    def __init__(self, eng: Eng, path: str | Path, verbose: bool = True) -> None:
        """装载全部解码器权重。

        Args:
            eng: 算子面。
            path: ``vae`` 目录。
            verbose: 打印摘要。
        """
        self.eng = eng
        cfg = json.loads((Path(path) / 'config.json').read_text())
        self.cfg = cfg
        self.groups = int(cfg.get('norm_num_groups', GROUPS))
        self.patch = cfg.get('patch_size', [2, 2])
        sh = self.eng.shards(path)
        t0 = time.time()
        self.W = self._load(sh)
        if verbose:
            print(f'[vae] {len(list(sh.keys()))} 张量, {time.time() - t0:.1f}s', flush=True)

    def _load(self, sh: Shards) -> dict[str, Any]:
        """把权重搬上设备。

        Args:
            sh: 权重索引。

        Returns:
            ``{'pq': (w,b), 'in': ..., 'mid': [resnet...], 'attn': {...}, 'up': [...],
            'out': ..., 'bn': (mean, var)}``。
        """
        eng, W = self.eng, {}
        W['pq'] = self._lin(sh, 'post_quant_conv')
        W['in'] = self._lin(sh, 'decoder.conv_in')
        W['mid'] = [self._load_resnet(sh, f'decoder.mid_block.resnets.{i}') for i in (0, 1)]
        W['attn'] = self._load_attn(sh, 'decoder.mid_block.attentions.0')
        up = []
        for b in range(4):
            blocks = [self._load_resnet(sh, f'decoder.up_blocks.{b}.resnets.{r}')
                      for r in range(3)]
            key = f'decoder.up_blocks.{b}.upsamplers.0.conv.weight'
            blocks_up = (self._lin(sh, f'decoder.up_blocks.{b}.upsamplers.0.conv')
                         if key in sh else None)
            up.append((blocks, blocks_up))
        W['up'] = up
        W['no'] = self._lin(sh, 'decoder.conv_norm_out')
        W['out'] = self._lin(sh, 'decoder.conv_out')
        W['bn'] = (self._dev(sh.raw('bn.running_mean')),
                   self._dev(sh.raw('bn.running_var')))
        return W

    def _dev(self, raw: np.ndarray, dtype: Any = F32) -> Array:
        """宿主数组 → 设备（保证 C 连续）。

        Args:
            raw: 宿主数组。
            dtype: 目标 dtype。

        Returns:
            设备数组。
        """
        return self.eng.to_dev(np.ascontiguousarray(raw, dtype=np.float32), dtype)

    def _lin(self, sh: Shards, prefix: str) -> tuple[Array, Array]:
        """一个 ``Conv2d`` 的权重与偏置。

        Args:
            sh: 权重索引。
            prefix: 键前缀（``.weight`` / ``.bias`` 自动补）。

        Returns:
            ``(weight, bias)``，weight 形状 ``[Cout, Cin, ks, ks]``。
        """
        return self._dev(sh.raw(prefix + '.weight')), self._dev(sh.raw(prefix + '.bias'))

    def _load_resnet(self, sh: Shards, prefix: str) -> dict[str, Any]:
        """一个 ``ResnetBlock2D``。

        Args:
            sh: 权重索引。
            prefix: 键前缀。

        Returns:
            ``{'n1','n2','c1','c2','short'}``；``short`` 为 ``None`` 表示通道没变。
        """
        d = {'n1': self._lin(sh, prefix + '.norm1'), 'n2': self._lin(sh, prefix + '.norm2'),
             'c1': self._lin(sh, prefix + '.conv1'), 'c2': self._lin(sh, prefix + '.conv2')}
        key = prefix + '.conv_shortcut.weight'
        d['short'] = self._lin(sh, prefix + '.conv_shortcut') if key in sh else None
        return d

    def _load_attn(self, sh: Shards, prefix: str) -> dict[str, Any]:
        """``AttentionBlock`` 的权重；``1/sqrt(C)`` 已折进 ``to_q``。

        Args:
            sh: 权重索引。
            prefix: 键前缀。

        Returns:
            ``{'norm','q','k','v','o'}``。
        """
        q = sh.raw(prefix + '.to_q.weight')
        qb = sh.raw(prefix + '.to_q.bias')
        scale = float(q.shape[0]) ** -0.5
        return {'norm': self._lin(sh, prefix + '.group_norm'),
                'q': (self._dev(q * scale), self._dev(qb * scale)),
                'k': self._lin(sh, prefix + '.to_k'),
                'v': self._lin(sh, prefix + '.to_v'),
                'o': self._lin(sh, prefix + '.to_out.0')}

    # 前向

    def _conv(self, x: Array, wb: tuple[Array, Array], ks: int) -> Array:
        """卷积，padding 取 ``ks // 2``。

        走 im2col + cublas f32 GEMM，不再用逐输出点的直卷积：后者在这台卡上只有
        0.09 TFLOP/s，512 图上 up3 的三个 Resnet 就吃掉 3.0 s。摊成矩阵之后同一个卷积
        是一次 GEMM。输出按行分带算，``col`` 因此有上界（:data:`_COL_BYTES`），1024 图
        上不必一次摊出 3.6 GiB；代价是结尾多一次转置，在 512 图上是毫秒级。

        Args:
            x: ``[Cin, H, W]`` fp32。
            wb: ``(weight [Cout,Cin,ks,ks], bias [Cout])``。
            ks: 核大小（1 或 3）。

        Returns:
            ``[Cout, H, W]`` fp32。
        """
        eng = self.eng
        cin, h, w = x.shape
        cout = int(wb[0].shape[0])
        k = cin * ks * ks
        w2d = wb[0].view((cout, k))
        band = max(1, _COL_BYTES // (w * k * 4))
        col = eng.empty((min(band, h) * w, k), F32)
        outt = eng.empty((h * w, cout), F32)
        for row0 in range(0, h, band):
            rows = min(band, h - row0)
            patch = col.rows(0, rows * w)
            eng.moss.im2col(x, patch, row0=row0, rows=rows, ks=ks, pad=ks // 2)
            dst = outt.rows(row0 * w, (row0 + rows) * w)
            eng.gemm_f32(patch, w2d, out=dst)
            eng.bias(dst, wb[1])
        return eng.moss.transpose(outt).view((cout, h, w))

    def _gn(self, x: Array, norm: tuple[Array, Array], silu: bool) -> Array:
        """GroupNorm（可选 SiLU），原地不可用，返回新块。

        Args:
            x: ``[C, H, W]`` fp32。
            norm: ``(gamma, beta)``。
            silu: 归一化后是否接 SiLU。

        Returns:
            ``[C, H, W]`` fp32。
        """
        return self.eng.moss.groupnorm(x, norm[0], norm[1], groups=self.groups, eps=EPS,
                                       silu=silu)

    def _resnet_block(self, x: Array, d: dict[str, Any]) -> Array:
        """norm→silu→conv1；norm→silu→conv2；残差（必要时 1x1 投影）。**就地**改 ``x``。

        Args:
            x: ``[C, H, W]`` fp32。
            d: 该 Resnet 的权重。

        Returns:
            ``x``（已加残差）。
        """
        h = self._conv(self._gn(x, d['n1'], True), d['c1'], 3)
        h = self._conv(self._gn(h, d['n2'], True), d['c2'], 3)
        base = x if d['short'] is None else self._conv(x, d['short'], 1)
        return self.eng.moss.res(base, h)

    def _attn_block(self, x: Array, d: dict[str, Any]) -> Array:
        """通道维单头注意力 + 残差（就地改 ``x``）。

        Args:
            x: ``[C, H, W]`` fp32。
            d: 该 AttentionBlock 的权重。

        Returns:
            ``x``。
        """
        eng = self.eng
        c, h, w = x.shape
        n = h * w
        xn = eng.moss.transpose(self._gn(x, d['norm'], False).view((c, n)))
        q = eng.bias(eng.gemm_f32(xn, d['q'][0]), d['q'][1])
        k = eng.bias(eng.gemm_f32(xn, d['k'][0]), d['k'][1])
        v = eng.bias(eng.gemm_f32(xn, d['v'][0]), d['v'][1])
        qt = eng.moss.transpose(q)
        kt = eng.moss.transpose(k)
        probs = eng.gemm_f32(qt, kt)
        eng.moss.softmax(probs)
        out = eng.gemm_f32(v, probs)
        out = eng.bias(eng.gemm_f32(out, d['o'][0]), d['o'][1])
        out = eng.moss.transpose(out).view((c, h, w))
        return eng.moss.res(x, out)

    def decode(self, z: np.ndarray, verbose: bool = False) -> np.ndarray:
        """解一张 latent → 图像。

        Args:
            z: ``[1, 32, H, W]`` fp32，**已经**反白化（``denorm``）并 ``unpatch`` 过。
            verbose: 打每段耗时。

        Returns:
            ``[1, 3, 4H, 4W]`` fp32（未归一化，范围近似 ``[-1, 1]``）。
        """
        eng = self.eng
        t0 = time.time()
        x = eng.to_dev(np.ascontiguousarray(z[0], dtype=np.float32), F32)
        x = self._conv(x, self.W['pq'], 1)
        x = self._conv(x, self.W['in'], 3)
        if verbose:
            print(f'  [vae] in {1000 * (time.time() - t0):.0f} ms', flush=True)
        x = self._resnet_block(x, self.W['mid'][0])
        x = self._attn_block(x, self.W['attn'])
        x = self._resnet_block(x, self.W['mid'][1])
        if verbose:
            print(f'  [vae] mid {1000 * (time.time() - t0):.0f} ms', flush=True)
        for i, (blocks, up) in enumerate(self.W['up']):
            for block in blocks:
                x = self._resnet_block(x, block)
            if up is not None:
                x = self._conv(eng.moss.upsample2x(x), up, 3)
            if verbose:
                print(f'  [vae] up{i} {1000 * (time.time() - t0):.0f} ms', flush=True)
        x = self._gn(x, self.W['no'], True)
        x = self._conv(x, self.W['out'], 3)
        out = x.to_numpy()
        if verbose:
            print(f'  [vae] done {time.time() - t0:.1f}s', flush=True)
        return out[None]

    # 宿主侧

    def denorm(self, z: np.ndarray) -> np.ndarray:
        """latent 的 ``bn`` 反白化：``z * sqrt(var + eps) + mean``（逐通道）。

        Args:
            z: ``[1, C, H, W]`` fp32。

        Returns:
            同形状 fp32。
        """
        mean = bf16_free(self.W['bn'][0])
        var = bf16_free(self.W['bn'][1])
        scale = np.sqrt((var + 1e-4).astype(np.float32)).reshape(1, -1, 1, 1)
        return z * scale + mean.reshape(1, -1, 1, 1)

    @staticmethod
    def unpatch(z: np.ndarray) -> np.ndarray:
        """2x2 patch → 通道 ÷4、空间 ×2（有效步长 16）。

        Args:
            z: ``[1, 4C, H, W]``。

        Returns:
            ``[1, C, 2H, 2W]``。
        """
        b, c, h, w = z.shape
        return z.reshape(b, c // 4, 2, 2, h, w).transpose(0, 1, 4, 2, 5, 3) \
                .reshape(b, c // 4, 2 * h, 2 * w)


def bf16_free(a: Array) -> np.ndarray:
    """把一维设备数组拉回宿主 fp32（``bn`` 参数是 fp32，直接拷）。

    Args:
        a: 一维数组。

    Returns:
        fp32 ``numpy`` 数组。
    """
    return a.to_numpy().reshape(-1).astype(np.float32)
