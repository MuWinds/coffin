"""Qwen-Image-2.1 的 cxrt 绑定：在 MOSS 那套 ``Eng`` 上加一条 ``qwen`` 算子面。

Module: ``coffin/models/qwenimage``。不 import torch。

为什么直接继承 ``models.mossimage.rt.Eng``：那边的 ``gemm``/``gemm_f32``/``bias``/
``rms``/``to_dev``/``Shards``/``to_bf16`` 与模型无关，是这台设备的通用底座；带 ``q``
前缀的那条 shim（``build_qwenimg``）才是本模型独有的。

Constraints:
    * ``build_qwenimg`` 编的是 ``kernels/abi/qwenimg_abi.cu``，与 ``moss_abi.cu``
      分开；两条 shim 各自有独立缓存，改一条不会让另一条重编。
    * 权重一律 fp32 直搬：VAE 的 checkpoint 本来就是 ``float32``，而 DiT 那侧走
      bf16（见 :meth:`Eng.to_bf16`）。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from cxrt import Array, F32
from models.mossimage.rt import Eng as MossEng
from models.mossimage.rt import Shards, gain_of, to_bf16  # noqa: F401  (再导出)

__all__ = ["Eng", "Shards", "gain_of", "to_bf16", "to_f32"]


class Eng(MossEng):
    """MOSS 的算子面 + ``qwenimg``（DiT 行归一 / 交错 RoPE / VAE 通道重排）。

    Attributes:
        qwen: :class:`cxrt.QwenImgOps`。
    """

    def __init__(self, index: int = 0) -> None:
        """打开设备，编（或复用）第五条 shim。

        Args:
            index: 设备序号。
        """
        super().__init__(index)
        self.qwen = self.runtime.build_qwenimg()

    def stats(self) -> str:
        """一行池状态（附 qwen shim 的路径，便于确认用的是哪份编译产物）。"""
        return f'{super().stats()} qwenimg={self.qwen.shim.path}'


def to_f32(values: np.ndarray) -> np.ndarray:
    """任意宿主数组 → C 连续的 fp32。

    Args:
        values: 数值数组（``float32``/``float64``）。

    Returns:
        ``np.float32`` 的连续数组。
    """
    return np.ascontiguousarray(values, dtype=np.float32)


def dev_f32(eng: Eng, values: np.ndarray) -> Array:
    """宿主数组 → 设备 fp32 数组。

    Args:
        eng: 算子面。
        values: 宿主数据。

    Returns:
        设备数组。
    """
    return eng.to_dev(to_f32(values), F32)


def squeeze_gamma(raw: np.ndarray) -> np.ndarray:
    """把 ``(C,1,1)`` / ``(C,1,1,1)`` 的逐通道增益压成 ``(C,)``。

    Wan 的 ``RMS_norm`` 两种 ``images`` 形态只差在广播维度，数值上都是逐通道一个
    标量；压平之后走同一条 ``l2norm`` 内核。

    Args:
        raw: checkpoint 原样数组。

    Returns:
        ``(C,)`` fp32。
    """
    return to_f32(raw).reshape(-1)


def shape_of(a: Any) -> tuple[int, ...]:
    """设备数组的形状（``Array.shape`` 的便捷封装，便于断言）。"""
    return tuple(int(v) for v in a.shape)
