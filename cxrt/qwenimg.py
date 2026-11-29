"""Qwen-Image-2.1 引擎专用算子面：``ctypes`` 直调 ``abi/qwenimg_abi.cu``，不 import torch。

Module: ``coffin/cxrt``。只 import ``ctypes`` 与 ``cxrt.*``。

这一族是 ``models/qwenimage`` 缺的那几块：DiT 的行 LayerNorm、门差分、交错配对 RoPE，
以及 VAE 的跨通道 L2 归一、``AvgDown3D`` / ``DupUp3D``、右/下补零的 stride-2 卷积。
RMSNorm/GEMM/注意力不在这里重复，走 :class:`cxrt.norm.RMSNormOps`、
:class:`cxrt.linalg.GemmOps`、:class:`cxrt.attn.AttnOps`。

Constraints:
    * 每个出口的 ``argtypes`` 必须与 ``kernels/abi/qwenimg_abi.cu`` 逐字对齐；``ctypes``
      少写一个参数不会报错，只会把后面整体错位一格。
    * ``avgdown``/``dupup`` 的输出形状由调用方给（MOSS 那边是内核自己算，这里两边都
      有 ``factor`` 参与，让调用方显式算反而少一类猜错的机会）。
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

from cxrt import array as A
from cxrt.errors import ShapeError
from cxrt.shim import Shim

_P = ctypes.c_void_p
_I = ctypes.c_int
_LL = ctypes.c_longlong
_D = ctypes.c_double


class QwenImgShim:
    """``qwenimg_abi.cu`` 的薄转发层。"""

    def __init__(self, shim: Shim) -> None:
        """绑定出口。

        Args:
            shim: 已装载的共享库。
        """
        self.tanh = shim.export("coffin_qi_tanh", [_P, _P, _LL, _I, _P])
        self.sub = shim.export("coffin_qi_sub", [_P, _P, _P, _LL, _I, _P])
        self.gelu = shim.export("coffin_qi_gelu", [_P, _P, _LL, _I, _P])
        self.gelu_erf = shim.export("coffin_qi_gelu_erf", [_P, _P, _LL, _I, _P])
        self.scale = shim.export("coffin_qi_scale", [_P, _P, _LL, _D, _I, _P])
        self.ln = shim.export("coffin_qi_ln", [_P] * 4 + [_I, _I, _D, _I, _P])
        self.l2norm = shim.export("coffin_qi_l2norm", [_P, _P, _P, _I, _LL, _D, _D, _I, _P])
        self.avgdown = shim.export("coffin_qi_avgdown",
                                   [_P, _P, _I, _I, _I, _I, _I, _I, _I, _I, _I, _I, _P])
        self.dupup = shim.export("coffin_qi_dupup",
                                 [_P, _P, _I, _I, _I, _I, _I, _I, _I, _I, _I, _I, _P])
        self.conv2d_ds = shim.export("coffin_qi_conv2d_ds",
                                     [_P] * 4 + [_I] * 6 + [_I, _P])
        self.conv3x3 = shim.export("coffin_qi_conv3x3_tiled",
                                   [_P] * 4 + [_I] * 4 + [_I, _P])
        self.im2col9 = shim.export("coffin_qi_im2col9", [_P, _P] + [_I] * 6 + [_P])
        self.w9 = shim.export("coffin_qi_w9", [_P, _P, _I, _I, _I, _P])
        self.blit_cols = shim.export("coffin_qi_blit_cols", [_P] * 3 + [_I] * 6 + [_P])
        self.rope_int = shim.export("coffin_qi_rope_int",
                                    [_P] * 6 + [_I] * 5 + [_I, _P])
        self.blk_attn = shim.export("coffin_qi_blk_attn",
                                    [_P] * 6 + [_I] * 3 + [_D, _I, _P])
        self.split_heads = shim.export("coffin_qi_split_heads",
                                       [_P, _P, _I, _I, _I, _I, _P])
        self.merge_heads = shim.export("coffin_qi_merge_heads",
                                       [_P, _P, _I, _I, _I, _I, _P])
        self.mask_blk = shim.export("coffin_qi_mask_blk",
                                    [_P] * 3 + [_I, _I, _I, _D, _I, _P])
        self.path = shim.path


def load_qwenimg_shim(lib_path: str | Path) -> QwenImgShim:
    """装载 qwenimg shim。

    Args:
        lib_path: ``cxrt.build`` 产出的 ``.so`` 路径。

    Returns:
        绑好出口的 :class:`QwenImgShim`。
    """
    return QwenImgShim(Shim(lib_path))


class QwenImgOps:
    """上面那族算子的可调用面。

    Attributes:
        shim: :class:`QwenImgShim`。
    """

    def __init__(self, shim: QwenImgShim, rt: Any, alloc: Any) -> None:
        """绑定运行时。"""
        self.shim = shim
        self.cudart = rt
        self.alloc = alloc

    def _like(self, x: A.Array, out: A.Array | None, shape: tuple[int, ...] | None = None) -> A.Array:
        """按 ``x`` 的形状/dtype 分配输出。

        Args:
            x: 参考张量。
            out: 调用方给的输出；``None`` 时新分配。
            shape: 覆盖的形状。

        Returns:
            输出张量。
        """
        if out is not None:
            return out
        return A.Array.empty(self.cudart, self.alloc, shape or x.shape, x.dtype)

    # 逐元素

    def tanh(self, x: A.Array, out: A.Array | None = None, *,
             stream: int | None = None) -> A.Array:
        """``out = tanh(x)``，fp32 内算、落一次。

        Args:
            x: ``[n]``。
            out: 目的地；``None`` 时新分配。
            stream: 流句柄。

        Returns:
            ``out``。
        """
        out = self._like(x, out)
        self.shim.tanh(x.ptr, out.ptr, x.numel, x.dtype.code, _s(stream))
        return out

    def sub(self, a: A.Array, b: A.Array, out: A.Array | None = None, *,
            stream: int | None = None) -> A.Array:
        """``out = a - b``。

        Args:
            a: ``[n]``。
            b: ``[n]``。
            out: 目的地；``None`` 时按 ``a`` 分配。
            stream: 流句柄。

        Returns:
            ``out``。
        """
        out = self._like(a, out)
        self.shim.sub(a.ptr, b.ptr, out.ptr, a.numel, a.dtype.code, _s(stream))
        return out

    def gelu(self, x: A.Array, out: A.Array | None = None, *,
             stream: int | None = None) -> A.Array:
        """``out = gelu_tanh(x)``（``nn.GELU(approximate="tanh")``）。

        Args:
            x: ``[n]``。
            out: 目的地；``None`` 时新分配。
            stream: 流句柄。

        Returns:
            ``out``。
        """
        out = self._like(x, out)
        self.shim.gelu(x.ptr, out.ptr, x.numel, x.dtype.code, _s(stream))
        return out

    def gelu_erf(self, x: A.Array, out: A.Array | None = None, *,
                 stream: int | None = None) -> A.Array:
        """``out = gelu_erf(x)``（精确 erf 版；Qwen3-VL 的 vision merger 用它）。

        Args:
            x: ``[n]``。
            out: 目的地；``None`` 时新分配。
            stream: 流句柄。

        Returns:
            ``out``。
        """
        out = self._like(x, out)
        self.shim.gelu_erf(x.ptr, out.ptr, x.numel, x.dtype.code, _s(stream))
        return out

    def scale(self, x: A.Array, s: float, out: A.Array | None = None, *,              stream: int | None = None) -> A.Array:
        """``out = x * s``。

        Args:
            x: ``[n]``。
            s: fp32 标量。
            out: 目的地；``None`` 时原地。
            stream: 流句柄。

        Returns:
            ``out``。
        """
        out = out if out is not None else x
        self.shim.scale(x.ptr, out.ptr, x.numel, float(s), x.dtype.code, _s(stream))
        return out

    # 归一化

    def ln(self, x: A.Array, gamma: A.Array | None = None, beta: A.Array | None = None,
           out: A.Array | None = None, *, eps: float = 1e-6,
           stream: int | None = None) -> A.Array:
        """逐行 LayerNorm：``(x - mean) * rsqrt(var + eps) * g + b``。

        Args:
            x: ``[rows, cols]``（行 = token，列 = 通道）。
            gamma: 可空，``[cols]``。
            beta: 可空，``[cols]``。
            out: 目的地；``None`` 时新分配。
            eps: 方差下限。
            stream: 流句柄。

        Returns:
            ``out``。
        """
        if x.ndim != 2:
            raise ShapeError(f"ln wants [rows, cols], got {x.shape}")
        out = self._like(x, out)
        self.shim.ln(x.ptr, None if gamma is None else gamma.ptr,
                     None if beta is None else beta.ptr, out.ptr, x.shape[0], x.shape[1],
                     float(eps), x.dtype.code, _s(stream))
        return out

    def l2norm(self, x: A.Array, gamma: A.Array, out: A.Array | None = None, *,
               eps: float = 1e-12, stream: int | None = None) -> A.Array:
        """Wan ``RMS_norm``：``normalize(x, dim=C) * sqrt(C) * gamma``。

        Args:
            x: ``[C, H, W]`` 或 ``[C, hw]``（通道在最外）。
            gamma: ``[C]``。
            out: 目的地；``None`` 时新分配。
            eps: 分母下限。
            stream: 流句柄。

        Returns:
            ``out``。
        """
        c = int(x.shape[0])
        hw = int(x.numel) // c
        out = self._like(x, out)
        self.shim.l2norm(x.ptr, gamma.ptr, out.ptr, c, hw, float(c) ** 0.5, float(eps),
                         x.dtype.code, _s(stream))
        return out

    # VAE 的通道重排

    def avgdown(self, x: A.Array, out: A.Array, *, ft: int, fs: int, group: int,
                pad_t: int, stream: int | None = None) -> A.Array:
        """``AvgDown3D``：前补零帧 → pixel-unshuffle → 分组求均值。

        Args:
            x: ``[C, T, H, W]``。
            out: ``[C*factor/group, (T+pad_t)/ft, H/fs, W/fs]``。
            ft: 时间因子。
            fs: 空间因子。
            group: ``group_size``。
            pad_t: 前补零帧数。
            stream: 流句柄。

        Returns:
            ``out``。
        """
        # 单帧（T=1）时 VAE 整条按 2D 写，传进来的是 ``[C, H, W]``；内核按 4-D 走，
        # 这里补一个长为 1 的 T 维（``view`` 与内存同址，写回原数组）。
        orig = out
        if x.ndim == 3:
            x = x.view((x.shape[0], 1, x.shape[1], x.shape[2]))
        if out.ndim == 3:
            out = out.view((out.shape[0], 1, out.shape[1], out.shape[2]))
        c, t, h, w = (int(v) for v in x.shape)
        self.shim.avgdown(x.ptr, out.ptr, c, t, h, w, ft, fs, int(out.shape[0]), group, pad_t,
                          x.dtype.code, _s(stream))
        return orig

    def dupup(self, x: A.Array, out: A.Array, *, ft: int, fs: int, repeats: int, skip: int,
              stream: int | None = None) -> A.Array:
        """``DupUp3D``：``repeat_interleave`` → pixel-shuffle（可跳前帧）。

        Args:
            x: ``[C_in, T, H, W]``。
            out: ``[C*factor/repeats... 见调用方, T*ft - skip, H*fs, W*fs]``。
            ft: 时间因子。
            fs: 空间因子。
            repeats: ``out*factor/in``。
            skip: 跳过开头几帧。
            stream: 流句柄。

        Returns:
            ``out``。
        """
        # 同 avgdown：T=1 时进出都是 3-D，补/去一个 T 维。
        orig = out
        if x.ndim == 3:
            x = x.view((x.shape[0], 1, x.shape[1], x.shape[2]))
        if out.ndim == 3:
            out = out.view((out.shape[0], 1, out.shape[1], out.shape[2]))
        ci, t, h, w = (int(v) for v in x.shape)
        self.shim.dupup(out.ptr, x.ptr, ci, t, h, w, ft, fs, int(out.shape[0]), repeats, skip,
                        x.dtype.code, _s(stream))
        return orig

    # 卷积

    def conv2d_ds(self, x: A.Array, wgt: A.Array, bias: A.Array | None, out: A.Array, *,
                  ks: int = 3, stride: int = 2, stream: int | None = None) -> A.Array:
        """``ZeroPad2d((0,1,0,1))`` + ``Conv2d(ks, stride)``。

        Args:
            x: ``[Cin, H, W]``。
            wgt: ``[Cout, Cin, ks, ks]``。
            bias: 可空，``[Cout]``。
            out: ``[Cout, Ho, Wo]``，``Ho = (H + 1 - ks)/stride + 1``。
            ks: 核大小。
            stride: 步长。
            stream: 流句柄。

        Returns:
            ``out``。
        """
        c_in, h, w = (int(v) for v in x.shape)
        self.shim.conv2d_ds(x.ptr, wgt.ptr, None if bias is None else bias.ptr, out.ptr, c_in,
                            int(out.shape[0]), h, w, ks, stride, x.dtype.code, _s(stream))
        return out

    def conv3x3(self, x: A.Array, wgt: A.Array, bias: A.Array | None, out: A.Array, *,
                stream: int | None = None) -> A.Array:
        """3x3 pad1 分块卷积（共享内存复用，fp32 累加）。

        Args:
            x: ``[Cin, H, W]``。
            wgt: ``[Cout, Cin, 3, 3]``。
            bias: 可空，``[Cout]``。
            out: ``[Cout, H, W]``。
            stream: 流句柄。

        Returns:
            ``out``。
        """
        c_in, h, w = (int(v) for v in x.shape)
        self.shim.conv3x3(x.ptr, wgt.ptr, None if bias is None else bias.ptr, out.ptr, c_in,
                          int(out.shape[0]), h, w, x.dtype.code, _s(stream))
        return out

    def im2col9(self, x: A.Array, a: A.Array, off: int, rows: int, *,
                stream: int | None = None) -> A.Array:
        """把 3×3 的九个偏移版本摊进 ``a``：``a[t, k*Cin+ci]``。

        Args:
            x: ``[Cin, H, W]``。
            a: ``[rows, 9*Cin]``，本段独占。
            off: 本段第一个 token 的全局下标。
            rows: 本段 token 数。
            stream: 流句柄。

        Returns:
            ``a``。
        """
        c_in, h, w = (int(v) for v in x.shape)
        self.shim.im2col9(x.ptr, a.ptr, c_in, h, w, off, rows, x.dtype.code, _s(stream))
        return a

    def w9(self, wgt: A.Array, out: A.Array, *, stream: int | None = None) -> A.Array:
        """权重重排：``[Cout, Cin, 3, 3]`` → ``[Cout, 9*Cin]``。

        Args:
            wgt: ``[Cout, Cin, 3, 3]``。
            out: ``[Cout, 9*Cin]``。
            stream: 流句柄。

        Returns:
            ``out``。
        """
        c_out, c_in = (int(v) for v in wgt.shape[0:2])
        self.shim.w9(wgt.ptr, out.ptr, c_in, c_out, wgt.dtype.code, _s(stream))
        return out

    def blit_cols(self, src: A.Array, bias: A.Array | None, dst: A.Array, off: int, hw: int, *,
                  rows: int | None = None, stream: int | None = None) -> A.Array:
        """把 ``[Cout, rows]`` 写进 ``[Cout, HW]`` 的第 ``off`` 列（顺带加 bias）。

        Args:
            src: ``[Cout, rows]``（可以比 ``rows`` 宽，多出来的不拷）。
            bias: 可空，``[Cout]``。
            dst: ``[Cout, HW]``。
            off: 本段起始列。
            hw: 每行总长度。
            rows: 要拷的行数（``None`` 表示用 ``src`` 的列数）。
            stream: 流句柄。

        Returns:
            ``dst``。
        """
        nrows = int(src.shape[1]) if rows is None else int(rows)
        self.shim.blit_cols(src.ptr, None if bias is None else bias.ptr, dst.ptr,
                            int(src.shape[0]), int(src.shape[1]), nrows, off, hw,
                            src.dtype.code, _s(stream))
        return dst

    # RoPE

    def rope_int(self, q: A.Array, k: A.Array, cos: A.Array, sin: A.Array, qo: A.Array,
                 ko: A.Array, *, hd: int, stream: int | None = None) -> tuple[A.Array, A.Array]:
        """交错配对 RoPE：``(x[2p], x[2p+1])`` 旋转 ``θ_p``。

        Args:
            q: ``[M, nh, hd]``。
            k: ``[M, nkv, hd]``。
            cos: ``[M, hd/2]`` fp32（甲方给 fp32 表，落点只在输出）。
            sin: ``[M, hd/2]`` fp32。
            qo: ``[M, nh, hd]``。
            ko: ``[M, nkv, hd]``。
            hd: 头维。
            stream: 流句柄。

        Returns:
            ``(qo, ko)``。
        """
        m = int(q.shape[0])
        self.shim.rope_int(q.ptr, k.ptr, cos.ptr, sin.ptr, qo.ptr, ko.ptr, int(q.shape[1]),
                           int(k.shape[1]), hd, hd, m, q.dtype.code, _s(stream))
        return qo, ko

    # 注意力

    def blk_attn(self, q: A.Array, k: A.Array, v: A.Array, bound: A.Array, qcausal: A.Array,
                 out: A.Array | None = None, *, scale: float,
                 stream: int | None = None) -> A.Array:
        """每行一个上界、段内因果的稠密注意力。

        Args:
            q: ``[J, nh, hd]``。
            k: ``[J, nh, hd]``。
            v: ``[J, nh, hd]``。
            bound: ``[J]`` int32，每行可见的 key 上界（不含）。
            qcausal: ``[J]`` int32，非零则该行夹到 ``j <= i``。
            out: ``[J, nh, hd]``；``None`` 时新分配。
            scale: 分数缩放。
            stream: 流句柄。

        Returns:
            ``[J, nh, hd]``。
        """
        o = self._like(q, out)
        self.shim.blk_attn(q.ptr, k.ptr, v.ptr, bound.ptr, qcausal.ptr, o.ptr, int(q.shape[0]),
                           int(q.shape[1]), int(q.shape[2]), float(scale), q.dtype.code,
                           _s(stream))
        return o

    def split_heads(self, x: A.Array, out: A.Array, *, stream: int | None = None) -> A.Array:
        """头重排：``[J, nh, hd] → [nh, J, hd]``。

        Args:
            x: ``[J, nh, hd]``。
            out: ``[nh, J, hd]``。
            stream: 流句柄。

        Returns:
            ``out``。
        """
        self.shim.split_heads(x.ptr, out.ptr, int(x.shape[0]), int(x.shape[1]),
                              int(x.shape[2]), x.dtype.code, _s(stream))
        return out

    def merge_heads(self, x: A.Array, out: A.Array, *, stream: int | None = None) -> A.Array:
        """头重排的逆：``[nh, J, hd] → [J, nh, hd]``。

        Args:
            x: ``[nh, J, hd]``。
            out: ``[J, nh, hd]``。
            stream: 流句柄。

        Returns:
            ``out``。
        """
        self.shim.merge_heads(x.ptr, out.ptr, int(x.shape[1]), int(x.shape[0]),
                              int(x.shape[2]), x.dtype.code, _s(stream))
        return out

    def mask_blk(self, sc: A.Array, bound: A.Array, qcausal: A.Array, r0: int, *,
                 scale: float, stream: int | None = None) -> A.Array:
        """分数掩码 + 缩放（就地）。

        Args:
            sc: ``[n, J]`` 分数，``r0`` 起 n 行。
            bound: ``[J]`` int32。
            qcausal: ``[J]`` int32。
            r0: 本块首行的全局行号。
            scale: 分数缩放。
            stream: 流句柄。

        Returns:
            ``sc``。
        """
        self.shim.mask_blk(sc.ptr, bound.ptr, qcausal.ptr, int(r0), int(sc.shape[0]),
                           int(sc.shape[1]), float(scale), sc.dtype.code, _s(stream))
        return sc


def _s(stream: int | None) -> Any:
    """流句柄。

    Args:
        stream: 句柄号或 ``None``。

    Returns:
        ``c_void_p`` 可接受的值。
    """
    return None if stream is None else int(stream)
