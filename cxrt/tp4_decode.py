"""TP4 解码融合层驱动的 C ABI 装载面，无 torch。

Module: ``coffin/cxrt``。只 import ``ctypes`` 与 ``cxrt.*``，**不 import torch**。
把 LinearAttn / FullAttn / SparseMoE 各压成「prepare 绑常量 + run 单次发射」，
供 TP4 的单流（B=1）和批解码（B=2..8）共用。

Constraints:
    * 签名必须与 ``backends/corex/kernels/abi/tp4_decode_abi.cu`` 逐字一致。
    * 句柄持有的是裸设备指针，调用方负责保证所有权重、状态与 KV 池张量在句柄释放前存活。
"""

from __future__ import annotations

import ctypes
from pathlib import Path

from cxrt.shim import Shim


class Tp4DecodeShim:
    """TP4 解码融合层驱动 C ABI 出口的薄转发层。"""

    def __init__(self, shim: Shim) -> None:
        """绑定 prepare / run / free 出口。

        Args:
            shim: 已装载的 ``libcoffin_tp4_decode.so``。
        """
        p = ctypes.c_void_p
        i = ctypes.c_int
        ll = ctypes.c_longlong
        u64 = ctypes.c_uint64
        d = ctypes.c_double
        pu64 = ctypes.POINTER(u64)

        self._moe_prepare = shim.export(
            "coffin_tp4_moe_prepare",
            [p] * 11 + [u64] * 8 + [ll, i] + [i] * 5 + [d, i, i, pu64],
        )
        self.moe_run = shim.export(
            "coffin_tp4_moe_run",
            [u64, p, p, p, i, ll, p],
        )
        self._lin_prepare = shim.export(
            "coffin_tp4_lin_prepare",
            [p] * 11 + [u64] * 8 + [ll, i] + [i] * 5 + [d, d, i, i, pu64],
        )
        self.lin_run = shim.export(
            "coffin_tp4_lin_run",
            [u64, p, p, p, i, i, ll, p],
        )
        self._full_prepare = shim.export(
            "coffin_tp4_full_prepare",
            [p] * 16 + [u64] * 8 + [ll, i] + [i] * 10 + [d, d, i, i, pu64],
        )
        self.full_run = shim.export(
            "coffin_tp4_full_run",
            [u64, p, p, p, p, p, p, i, i, i, ll, p],
        )
        self.decode_layers = shim.export(
            "coffin_tp4_decode_layers",
            [i, p, p, p, p, p, p, p, p, p, i, i, i, ll, p],
        )
        self._free = shim.export("coffin_tp4_free", [u64])
        self.path = shim.path

    def moe_prepare(self, *args) -> int:
        """准备一层 TP4 MoE 解码句柄，返回整数句柄。"""
        out = ctypes.c_uint64(0)
        self._moe_prepare(*args, ctypes.byref(out))
        return int(out.value)

    def lin_prepare(self, *args) -> int:
        """准备一层 TP4 LinearAttn 解码句柄，返回整数句柄。"""
        out = ctypes.c_uint64(0)
        self._lin_prepare(*args, ctypes.byref(out))
        return int(out.value)

    def full_prepare(self, *args) -> int:
        """准备一层 TP4 FullAttn 解码句柄，返回整数句柄。"""
        out = ctypes.c_uint64(0)
        self._full_prepare(*args, ctypes.byref(out))
        return int(out.value)

    def free(self, handle: int) -> None:
        """释放 :meth:`moe_prepare` / :meth:`lin_prepare` / :meth:`full_prepare` 返回的句柄。"""
        if handle:
            self._free(int(handle))


def load_tp4_decode_shim(lib_path: str | Path) -> Tp4DecodeShim:
    """装载 TP4 解码融合层驱动 shim。"""
    return Tp4DecodeShim(Shim(lib_path))
