"""MOSS-Image 引擎的稠密算子面：``ctypes`` 直调 ``moss.cu``，**不 import torch**。

Module: ``coffin/cxrt``。只 import ``ctypes`` 与 ``cxrt.*``。

这一族只服务 ``models/mossimage``：逐元素、搬运、稠密注意力、2D 卷积、分组归一化、
最近邻上采样。已经有的族（gemm/norm/attn/delta/conv1d/solve）不在这里重复——
RMSNorm 走 :class:`cxrt.norm.RMSNormOps`，GEMM 走 :class:`cxrt.linalg.GemmOps`，
GDN 的递推步走 :class:`cxrt.attn.AttnShim.delta`。

Constraints:
    * 每个出口的类型由 ``abi.json`` 提供（构建期从 ``kernels/moss.cu`` 抽），
      这里不再手写 ``argtypes`` 副本。
    * 形状与 dtype 的校验留在本层（这里能给出带数组描述的消息），``.cu`` 那边只判
      「内核索引得了」。
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Any

from cxrt import array as A
from cxrt import tensors as T
from cxrt.dtypes import BF16, F32
from cxrt.errors import ShapeError
from cxrt.shim import Shim

_P = ctypes.c_void_p
_I = ctypes.c_int
_LL = ctypes.c_longlong
_D = ctypes.c_double


class MossShim:
    """``moss.cu`` 的薄转发层。"""

    def __init__(self, shim: Shim) -> None:
        """绑定出口。

        Args:
            shim: 已装载的共享库。
        """
        self.add_bias = shim.export("coffin_moss_add_bias")
        self.res = shim.export("coffin_moss_res")
        self.modulate = shim.export("coffin_moss_modulate")
        self.situ = shim.export("coffin_moss_situ")
        self.silu = shim.export("coffin_moss_silu")
        self.sigmoid_mul = shim.export("coffin_moss_sigmoid_mul")
        self.cast = shim.export("coffin_moss_cast")
        self.transpose = shim.export("coffin_moss_transpose")
        self.softmax = shim.export("coffin_moss_softmax")
        self.embed = shim.export("coffin_moss_embed")
        self.conv1d4_silu = shim.export("coffin_moss_conv1d4_silu")
        self.gdn_split = shim.export("coffin_moss_gdn_split")
        self.attn = shim.export("coffin_moss_attn")
        self.conv2d = shim.export("coffin_moss_conv2d")
        self.im2col = shim.export("coffin_moss_im2col")
        self.groupnorm = shim.export("coffin_moss_groupnorm")
        self.upsample2x = shim.export("coffin_moss_upsample2x")
        self.im2col9 = shim.export("coffin_moss_im2col9")
        self.w9 = shim.export("coffin_moss_w9")
        self.blit_cols = shim.export("coffin_moss_blit_cols")
        self.add_bias_ch = shim.export("coffin_moss_add_bias_ch")
        self.groupnorm_fast = shim.export("coffin_moss_groupnorm_fast")
        self.rms_modulate = shim.export("coffin_moss_rms_modulate")
        self.res_rms_modulate = shim.export("coffin_moss_res_rms_modulate")
        self.qkv_norm_rope = shim.export("coffin_moss_qkv_norm_rope")
        self.situ_fused = shim.export("coffin_moss_situ_fused")
        self.cfg_combine = shim.export("coffin_moss_cfg_combine")
        self.lat_step2 = shim.export("coffin_moss_lat_step2")
        self.copy_pad2d = shim.export("coffin_moss_copy_pad2d")
        self.quant_weight_i8_pad = shim.export("coffin_moss_quant_weight_i8_pad")
        self.situ_quant_i8 = shim.export("coffin_moss_situ_quant_i8")
        self.i32_res_rms_modulate = shim.export("coffin_moss_i32_res_rms_modulate")
        self.i32_res = shim.export("coffin_moss_i32_res")
        self.path = shim.path


def load_moss_shim(lib_path: str | Path) -> MossShim:
    """装载 moss shim。

    Args:
        lib_path: ``cxrt.build`` 产出的 ``.so`` 路径。

    Returns:
        绑好出口的 :class:`MossShim`。
    """
    return MossShim(Shim(lib_path))


class MossOps:
    """稠密算子的可调用面。

    Attributes:
        shim: :class:`MossShim`。
        rt: 运行时句柄。
        alloc: 分配器。
    """

    def __init__(self, shim: MossShim, rt: Any, alloc: Any) -> None:
        """绑定运行时。"""
        self.shim = shim
        self.cudart = rt
        self.alloc = alloc

    # 逐元素

    def add_bias(self, out: A.Array, bias: A.Array, *, stream: int | None = None) -> A.Array:
        """``out[r, c] += bias[c]``。

        Args:
            out: ``[M, N]`` 目的地（也被读）。
            bias: ``[N]``，dtype 同 ``out``。
            stream: 流句柄。

        Returns:
            ``out``。
        """
        cols = out.shape[-1]
        self.shim.add_bias(out.ptr, bias.ptr, cols, out.numel, out.dtype.code, _s(stream))
        return out

    def res(self, inout: A.Array, add: A.Array, gate: A.Array | None = None,
            *, stream: int | None = None) -> A.Array:
        """``inout += add * gate[r]``。

        Args:
            inout: ``[M, N]`` 残差流。
            add: ``[M, N]`` 加数。
            gate: 可空，``[grows, N]`` 逐通道门（按列给，不是每行一个标量）；``grows == 1``
                时整块共用一行（batch=1 的调制）。
            stream: 流句柄。

        Returns:
            ``inout``。
        """
        grows = 1 if gate is None else int(gate.shape[0])
        self.shim.res(inout.ptr, add.ptr, None if gate is None else gate.ptr,
                      inout.shape[-1], inout.numel, inout.dtype.code, grows, _s(stream))
        return inout

    def modulate(self, x: A.Array, scale: A.Array, shift: A.Array,
                 out: A.Array | None = None, *, stream: int | None = None) -> A.Array:
        """``out = x * (1 + scale[r]) + shift[r]``。

        Args:
            x: ``[M, N]``。
            scale: ``[srows, N]`` 逐通道系数；``srows == 1`` 时整块共用一行。
            shift: ``[srows, N]`` 逐通道偏置。
            out: 目的地；``None`` 时按 ``x`` 分配。
            stream: 流句柄。

        Returns:
            ``out``。
        """
        if out is None:
            out = A.Array.empty(self.cudart, self.alloc, x.shape, x.dtype)
        self.shim.modulate(x.ptr, scale.ptr, shift.ptr, out.ptr, x.shape[-1], x.numel,
                           x.dtype.code, int(scale.shape[0]), _s(stream))
        return out

    def silu(self, x: A.Array, out: A.Array | None = None, *,
             stream: int | None = None) -> A.Array:
        """``out = x * sigmoid(x)``。"""
        if out is None:
            out = A.Array.empty(self.cudart, self.alloc, x.shape, x.dtype)
        self.shim.silu(x.ptr, out.ptr, x.numel, x.dtype.code, _s(stream))
        return out

    def situ(self, hid: A.Array, gate: A.Array, out: A.Array | None = None, *,
             stream: int | None = None) -> A.Array:
        """MOSS 的 SwiGLU 变体。

        Args:
            hid: ``[n]`` 上半。
            gate: ``[n]`` 下半。
            out: 目的地；``None`` 时按 ``hid`` 分配。
            stream: 流句柄。

        Returns:
            ``out``。
        """
        if out is None:
            out = A.Array.empty(self.cudart, self.alloc, hid.shape, hid.dtype)
        self.shim.situ(hid.ptr, gate.ptr, out.ptr, hid.numel, hid.dtype.code, _s(stream))
        return out

    def sigmoid_mul(self, x: A.Array, gate: A.Array, out: A.Array | None = None, *,
                    stream: int | None = None) -> A.Array:
        """``out = x * sigmoid(gate)``。"""
        if out is None:
            out = A.Array.empty(self.cudart, self.alloc, x.shape, x.dtype)
        self.shim.sigmoid_mul(x.ptr, gate.ptr, out.ptr, x.numel, x.dtype.code, _s(stream))
        return out

    def cast(self, x: A.Array, dtype: Any, out: A.Array | None = None, *,
             stream: int | None = None) -> A.Array:
        """把 ``x`` 拷/转成 ``dtype``。

        Args:
            x: 源。
            dtype: 目标 dtype。
            out: 目的地；``None`` 时按 ``x.shape`` 分配。
            stream: 流句柄。

        Returns:
            ``out``。
        """
        if out is None:
            out = A.Array.empty(self.cudart, self.alloc, x.shape, dtype)
        self.shim.cast(x.ptr, out.ptr, x.numel, x.dtype.code, out.dtype.code, _s(stream))
        return out

    # 搬运

    def transpose(self, x: A.Array, out: A.Array | None = None, *,
                  stream: int | None = None) -> A.Array:
        """二维转置，``x`` 必须是 ``[rows, cols]`` 连续。"""
        rows, cols = x.shape
        if not x.contiguous:
            raise ShapeError(f"transpose needs a dense source, got {x.describe()}")
        if out is None:
            out = A.Array.empty(self.cudart, self.alloc, (cols, rows), x.dtype)
        self.shim.transpose(x.ptr, out.ptr, rows, cols, x.dtype.code, _s(stream))
        return out

    def softmax(self, x: A.Array, *, stream: int | None = None) -> A.Array:
        """逐行 softmax（就地）。"""
        rows, cols = x.shape
        self.shim.softmax(x.ptr, rows, cols, x.dtype.code, _s(stream))
        return x

    def embed(self, ids: A.Array, table: A.Array, out: A.Array | None = None, *,
              stream: int | None = None) -> A.Array:
        """``out[s, :] = table[ids[s], :]``。

        Args:
            ids: ``[s]`` int32。
            table: ``[V, H]`` 词嵌入。
            out: ``[s, H]`` 目的地；``None`` 时分配。
            stream: 流句柄。

        Returns:
            ``out``。
        """
        s = ids.numel
        h = table.shape[-1]
        if out is None:
            out = A.Array.empty(self.cudart, self.alloc, (s, h), table.dtype)
        self.shim.embed(ids.ptr, table.ptr, out.ptr, s, h, table.dtype.code, _s(stream))
        return out

    # GDN

    def conv1d4_silu(self, x: A.Array, taps: A.Array, out: A.Array | None = None, *,
                     stream: int | None = None) -> A.Array:
        """4 抽头因果 depthwise conv1d + SiLU，输出 fp32。

        Args:
            x: ``[s, C]`` bf16 激活。
            taps: ``[C, 4]`` fp32 抽头。
            out: ``[s, C]`` fp32 目的地；``None`` 时分配。
            stream: 流句柄。

        Returns:
            ``out``。
        """
        s, c = x.shape
        if out is None:
            out = A.Array.empty(self.cudart, self.alloc, (s, c), F32)
        self.shim.conv1d4_silu(x.ptr, taps.ptr, out.ptr, s, c, x.dtype.code, _s(stream))
        return out

    def gdn_split(self, act: A.Array, b: A.Array, a: A.Array, a_log: A.Array,
                  dt_bias: A.Array, q: A.Array, k: A.Array, v: A.Array, g: A.Array,
                  beta: A.Array, *, nk: int, nv: int, dk: int, dv: int,
                  stream: int | None = None) -> None:
        """把 conv 输出切成 q/k/v 并算 ``g``/``beta``。

        Args:
            act: ``[s, 2nk dk + nv dv]`` fp32。
            b: ``[s, nv]`` 写入门投影。
            a: ``[s, nv]`` 衰减投影。
            a_log: ``[nv]`` fp32。
            dt_bias: ``[nv]`` fp32。
            q/k/v: 目的地，fp32。
            g/beta: ``[s, nv]`` fp32 目的地。
            nk: key 头数。
            nv: value 头数。
            dk: key 维。
            dv: value 维。
            stream: 流句柄。
        """
        s = act.shape[0]
        self.shim.gdn_split(act.ptr, b.ptr, a.ptr, a_log.ptr, dt_bias.ptr, q.ptr, k.ptr, v.ptr,
                            g.ptr, beta.ptr, s, nk, nv, dk, dv, b.dtype.code, _s(stream))

    # 注意力 / 卷积

    def attn(self, q: A.Array, k: A.Array, v: A.Array, out: A.Array | None = None, *,
             scale: float, causal: bool, stream: int | None = None) -> A.Array:
        """稠密注意力 ``softmax(scale q k^T) v``，支持 GQA 与因果。

        Args:
            q: ``[s, nh, hd]`` bf16。
            k: ``[s, nkv, hd]``。
            v: ``[s, nkv, hd]``。
            out: ``[s, nh, hd]`` 目的地；``None`` 时分配。
            scale: softmax 缩放。
            causal: 是否因果。
            stream: 流句柄。

        Returns:
            ``out``。
        """
        s, nh, hd = q.shape
        nkv = k.shape[1]
        if out is None:
            out = A.Array.empty(self.cudart, self.alloc, q.shape, q.dtype)
        self.shim.attn(q.ptr, k.ptr, v.ptr, out.ptr, s, nh, nkv, hd, float(scale),
                       0 if not causal else 1, q.dtype.code, _s(stream))
        return out

    def conv2d(self, x: A.Array, weight: A.Array, bias: A.Array | None,
               out: A.Array | None = None, *, ks: int, pad: int,
               stream: int | None = None) -> A.Array:
        """稠密 2D 卷积（步长 1）。

        Args:
            x: ``[Cin, H, W]``。
            weight: ``[Cout, Cin, ks, ks]``。
            bias: 可空 ``[Cout]``。
            out: ``[Cout, H, W]`` 目的地；``None`` 时分配。
            ks: 核大小（1 或 3）。
            pad: 单边 padding。
            stream: 流句柄。

        Returns:
            ``out``。
        """
        cin, h, w = x.shape
        cout = weight.shape[0]
        if out is None:
            out = A.Array.empty(self.cudart, self.alloc, (cout, h, w), x.dtype)
        self.shim.conv2d(x.ptr, weight.ptr, None if bias is None else bias.ptr, out.ptr, cin,
                         cout, h, w, ks, pad, x.dtype.code, _s(stream))
        return out

    def im2col(self, x: A.Array, col: A.Array, *, row0: int, rows: int, ks: int, pad: int,
               stream: int | None = None) -> A.Array:
        """把 ``x`` 的 ``rows`` 条输出行摊进 ``col``。

        目的地由调用方分配：分带摊的时候同一块 ``col`` 要反复用，形状只在第一带不同。

        Args:
            x: ``[Cin, H, W]`` fp32。
            col: ``[rows*W, Cin*ks*ks]`` fp32 目的地。
            row0: 这一段的第一条输出行。
            rows: 这一段的输出行数。
            ks: 核大小（1 或 3）。
            pad: 单边 padding。
            stream: 流句柄。

        Returns:
            ``col``。
        """
        cin, h, w = x.shape
        self.shim.im2col(x.ptr, col.ptr, cin, h, w, int(row0), int(rows), int(ks), int(pad),
                         _s(stream))
        return col

    def groupnorm(self, x: A.Array, gamma: A.Array, beta: A.Array, *,
                  groups: int, eps: float, silu: bool, out: A.Array | None = None,
                  stream: int | None = None) -> A.Array:
        """分组归一化（可选 SiLU）。

        Args:
            x: ``[C, H, W]``。
            gamma: ``[C]``。
            beta: ``[C]``。
            groups: 组数。
            eps: 方差下限。
            silu: 归一化后是否接 SiLU。
            out: 目的地；``None`` 时分配。
            stream: 流句柄。

        Returns:
            ``out``。
        """
        c, h, w = x.shape
        if out is None:
            out = A.Array.empty(self.cudart, self.alloc, x.shape, x.dtype)
        self.shim.groupnorm(x.ptr, gamma.ptr, beta.ptr, out.ptr, c, h, w, groups, float(eps),
                            1 if silu else 0, x.dtype.code, _s(stream))
        return out

    def upsample2x(self, x: A.Array, out: A.Array | None = None, *,
                   stream: int | None = None) -> A.Array:
        """最近邻 2 倍上采样。"""
        c, h, w = x.shape
        if out is None:
            out = A.Array.empty(self.cudart, self.alloc, (c, 2 * h, 2 * w), x.dtype)
        self.shim.upsample2x(x.ptr, out.ptr, c, h, w, x.dtype.code, _s(stream))
        return out

    # VAE 加速算子

    def im2col9(self, x: A.Array, a: A.Array, off: int, rows: int, *,
                stream: int | None = None) -> A.Array:
        """把 fp32 ``x [Cin, H, W]`` 的 3x3 邻域摊进 ``a [rows, ld]``（fp32 或 bf16）。"""
        cin, h, w = (int(v) for v in x.shape)
        ld = int(a.strides[0])
        self.shim.im2col9(x.ptr, a.ptr, cin, h, w, int(off), int(rows), ld, a.dtype.code,
                          _s(stream))
        return a

    def w9(self, w: A.Array, out: A.Array, *, stream: int | None = None) -> A.Array:
        """3x3 卷积权重重排：``[Cout, Cin, 3, 3]`` fp32 → ``[Cout, ld]``（fp32 或 bf16）。"""
        cout, cin = int(w.shape[0]), int(w.shape[1])
        ld = int(out.strides[0])
        self.shim.w9(w.ptr, out.ptr, cin, cout, ld, out.dtype.code, _s(stream))
        return out

    def blit_cols(self, src: A.Array, bias: A.Array | None, dst: A.Array, off: int, hw: int, *,
                  rows: int, stream: int | None = None) -> A.Array:
        """把 ``src [Cout, ld]`` 的前 ``rows`` 列加 bias 写回 ``dst [Cout, HW]`` 第 ``off`` 列。"""
        cout = int(dst.shape[0])
        ld = int(src.strides[0])
        self.shim.blit_cols(src.ptr, None if bias is None else bias.ptr, dst.ptr, cout, ld,
                            int(rows), int(off), int(hw), src.dtype.code, _s(stream))
        return dst

    def add_bias_ch(self, out: A.Array, bias: A.Array, *, stream: int | None = None) -> A.Array:
        """按通道加偏置：``out[co, p] += bias[co]``（fp32）。"""
        cout, hw = int(out.shape[0]), int(out.shape[1])
        self.shim.add_bias_ch(out.ptr, bias.ptr, cout, hw, _s(stream))
        return out

    def groupnorm_fast(self, x: A.Array, gamma: A.Array, beta: A.Array, stats: A.Array, *,
                       groups: int, eps: float, silu: bool, out: A.Array | None = None,
                       stream: int | None = None) -> A.Array:
        """两趟并行 fp32 GroupNorm（可选 SiLU）。"""
        c, h, w = (int(v) for v in x.shape)
        if out is None:
            out = A.Array.empty(self.cudart, self.alloc, x.shape, x.dtype)
        self.shim.groupnorm_fast(x.ptr, gamma.ptr, beta.ptr, out.ptr, stats.ptr, c, h, w,
                                 int(groups), float(eps), 1 if silu else 0, _s(stream))
        return out

    # DiT 融合算子

    def rms_modulate(self, x: A.Array, w: A.Array, scale: A.Array, shift: A.Array,
                     out: A.Array, *, eps: float = 1e-6, stream: int | None = None) -> A.Array:
        """融合 RMSNorm + 逐通道调制，结果按 ``out`` 的行间距写出（bf16）。"""
        rows, cols = int(x.shape[0]), int(x.shape[1])
        out_ld = int(out.strides[0])
        self.shim.rms_modulate(x.ptr, w.ptr, scale.ptr, shift.ptr, out.ptr, rows, cols, out_ld,
                               float(eps), _s(stream))
        return out

    def res_rms_modulate(self, x: A.Array, add: A.Array, gate: A.Array, w: A.Array,
                         scale: A.Array, shift: A.Array, out: A.Array, *, eps: float = 1e-6,
                         stream: int | None = None) -> A.Array:
        """融合残差门控累加 + RMSNorm + 调制（就地更新 ``x``，输出按 ``out`` 行间距写）。"""
        rows, cols = int(x.shape[0]), int(x.shape[1])
        out_ld = int(out.strides[0])
        self.shim.res_rms_modulate(x.ptr, add.ptr, gate.ptr, w.ptr, scale.ptr, shift.ptr, out.ptr,
                                   rows, cols, out_ld, float(eps), _s(stream))
        return out

    def qkv_norm_rope(self, qkv: A.Array, qw: A.Array, kw: A.Array, cos: A.Array, sin: A.Array, *,
                      nh: int, eps: float = 1e-6, stream: int | None = None) -> A.Array:
        """就地对打包 QKV ``[rows, qkv_ld]`` 的 Q/K 做 per-head RMSNorm + RoPE（hd=128）。"""
        rows = int(qkv.shape[0])
        qkv_ld = int(qkv.strides[0])
        self.shim.qkv_norm_rope(qkv.ptr, qw.ptr, kw.ptr, cos.ptr, sin.ptr, rows, int(nh), qkv_ld,
                                float(eps), _s(stream))
        return qkv

    def situ_fused(self, ug: A.Array, out: A.Array, *, stream: int | None = None) -> A.Array:
        """融合读取 ``[rows, 2*ffn]``，算 MOSS SwiGLU 变体并按 ``out`` 行间距写出。"""
        rows = int(ug.shape[0])
        ffn = int(ug.shape[1]) // 2
        out_ld = int(out.strides[0])
        self.shim.situ_fused(ug.ptr, out.ptr, rows, ffn, out_ld, _s(stream))
        return out

    def cfg_combine(self, cond: A.Array, uncond: A.Array, v_out: A.Array | None,
                    lat_inout: A.Array | None, guidance: float, ds: float, *,
                    stream: int | None = None) -> None:
        """设备侧 CFG 速度场合并（可选同步推一步 Euler）。"""
        self.shim.cfg_combine(cond.ptr, uncond.ptr, None if v_out is None else v_out.ptr,
                              None if lat_inout is None else lat_inout.ptr, float(guidance),
                              float(ds), cond.numel, _s(stream))

    def lat_step2(self, lat: A.Array, v1: A.Array, v2: A.Array | None, c1: float, c2: float, *,
                  stream: int | None = None) -> None:
        """设备侧二阶步进：``lat += c1 * v1 + c2 * v2``。"""
        self.shim.lat_step2(lat.ptr, v1.ptr, None if v2 is None else v2.ptr, float(c1), float(c2),
                            lat.numel, _s(stream))

    def copy_pad2d(self, src: A.Array, dst: A.Array, *, stream: int | None = None) -> A.Array:
        """设备侧二维行间距拷贝 ``[rows, cols] -> [rows, dst_ld]``（bf16）。"""
        rows, cols = int(src.shape[0]), int(src.shape[1])
        dst_ld = int(dst.strides[0])
        self.shim.copy_pad2d(src.ptr, dst.ptr, rows, cols, dst_ld, _s(stream))
        return dst

    def quant_weight_i8_pad(self, w: A.Array, wq: A.Array, ws: A.Array, *,
                            stream: int | None = None) -> None:
        """设备侧把 bf16 权重 ``[N, K]`` 按行量化为 int8 ``[N, dst_ld]`` + ``ws [N]``。"""
        n, k = int(w.shape[0]), int(w.shape[1])
        dst_ld = int(wq.strides[0])
        self.shim.quant_weight_i8_pad(w.ptr, wq.ptr, ws.ptr, n, k, dst_ld, _s(stream))

    def situ_quant_i8(self, ug: A.Array, out_q: A.Array, out_s: A.Array, *,
                      stream: int | None = None) -> None:
        """融合 ``situ`` + 逐行对称 int8 量化，写出 ``[rows, out_ld]`` int8 与 ``[rows]`` scale。"""
        rows = int(ug.shape[0])
        ffn = int(ug.shape[1]) // 2
        out_ld = int(out_q.strides[0])
        self.shim.situ_quant_i8(ug.ptr, out_q.ptr, out_s.ptr, rows, ffn, out_ld, _s(stream))

    def i32_res_rms_modulate(self, x: A.Array, acc: A.Array, xs: A.Array, ws: A.Array,
                             gate: A.Array, w: A.Array, scale: A.Array, shift: A.Array,
                             out: A.Array, *, eps: float = 1e-6,
                             stream: int | None = None) -> A.Array:
        """融合 W8A8 epilogue + 门控残差 + 下一层 RMSNorm+调制。"""
        rows, cols = int(x.shape[0]), int(x.shape[1])
        out_ld = int(out.strides[0])
        self.shim.i32_res_rms_modulate(x.ptr, acc.ptr, xs.ptr, ws.ptr, gate.ptr, w.ptr, scale.ptr,
                                       shift.ptr, out.ptr, rows, cols, out_ld, float(eps),
                                       _s(stream))
        return out

    def i32_res(self, x: A.Array, acc: A.Array, xs: A.Array, ws: A.Array, gate: A.Array, *,
                stream: int | None = None) -> A.Array:
        """融合 W8A8 epilogue + 门控残差。"""
        rows, cols = int(x.shape[0]), int(x.shape[1])
        self.shim.i32_res(x.ptr, acc.ptr, xs.ptr, ws.ptr, gate.ptr, rows, cols, _s(stream))
        return x


def _s(stream: int | None) -> Any:
    """流句柄。

    Args:
        stream: 句柄号或 ``None``。

    Returns:
        ``c_void_p`` 可接受的值。
    """
    return None if stream is None else int(stream)
