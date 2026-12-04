"""MOSS-Image 的 cxrt 绑定、权重装载与 GEMM 便捷调用。**不 import torch**。

Module: ``coffin/models/mossimage``。

这一层只做三件事：

* 把 ``cxrt`` 的算子面（norm / gemm / attn / moss）打包成一个 ``Eng``；
* 读 safetensors（自己解头，bf16 直接按 ``uint16`` 位容器搬，不经过 torch）；
* 提供 ``gemm`` / ``bias`` / ``norm`` 这些每层都要调一次的薄封装。

Constraints:
    * 权重一律**按 checkpoint 的 nk 布局**直接进 cublas 的 ``OP_T``（``[N, K]``），
      一次转置都不做。需要拆开的分裂权重（``q_proj`` 的 q/gate 交织、
      ``ffn_up_gate`` 的上下半）在**装载时**拆成两份稠密 Array，而不是在 GEMM 上收
      一个带间距的输出——``cxrt/linalg.py`` 有意不吃 ``ldc``。
    * 默认流一条到底：算子都不传 ``stream``，H2D 也走默认流，顺序天然成立。换成
      多流要先给每个算子显式传句柄，这里不做半吊子的并行。
"""

from __future__ import annotations

import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

import cxrt
from cxrt import Array, BF16, F32, I8, I32
from cxrt.memory import HostBuffer

#: safetensors 的 dtype 名到 numpy 位容器。bf16 没有 numpy 类型，用 ``uint16`` 承载。
_PACK = {
    'BF16': np.uint16,
    'F32': np.float32,
    'F16': np.float16,
    'I32': np.int32,
    'I64': np.int64,
    'U8': np.uint8,
}


class Shards:
    """一个目录下所有 ``.safetensors`` 的索引（按需缓存句柄与 memmap）。

    Attributes:
        entries: ``name -> (文件, 数据起点, 形状, dtype 名)``。
    """

    def __init__(self, folder: str | Path, prefix: str = '') -> None:
        """扫描目录，解析每个分片的 JSON 头。

        Args:
            folder: 权重目录。
            prefix: 只登记这个前缀下的键，并按前缀裁掉（模型只吃文本塔时用）。
        """
        self.entries: dict[str, tuple[Path, int, tuple[int, ...], str]] = {}
        self._mmaps: dict[Path, np.memmap] = {}
        self._files: dict[Path, tuple[Any, threading.Lock]] = {}
        for path in sorted(Path(folder).glob('*.safetensors')):
            with open(path, 'rb') as f:
                n = int(np.frombuffer(f.read(8), dtype='<u8')[0])
                header = json.loads(f.read(n).decode('utf-8'))
            base = 8 + n
            for name, meta in header.items():
                if name == '__metadata__':
                    continue
                if prefix and not name.startswith(prefix):
                    continue
                key = name[len(prefix):] if prefix else name
                self.entries[key] = (path, base + meta['data_offsets'][0],
                                     tuple(meta['shape']), meta['dtype'])

    def __contains__(self, name: str) -> bool:
        """名字在不在索引里。"""
        return name in self.entries

    def keys(self) -> Iterable[str]:
        """全部键名。"""
        return self.entries.keys()

    def meta(self, name: str) -> tuple[Path, int, tuple[int, ...], str, int]:
        """返回张量元信息 ``(path, offset, shape, dtype_name, nbytes)``。"""
        path, off, shape, dt = self.entries[name]
        count = int(np.prod(shape)) if shape else 1
        nbytes = count * np.dtype(_PACK[dt]).itemsize
        return path, off, shape, dt, nbytes

    def _file(self, path: Path) -> tuple[Any, threading.Lock]:
        """返回该分片的无缓冲只读文件句柄与锁，``readinto`` 直写目标内存、零额外拷贝。"""
        pair = self._files.get(path)
        if pair is None:
            pair = (open(path, 'rb', buffering=0), threading.Lock())
            self._files[path] = pair
        return pair

    def pread_bytes(self, name: str, dst: memoryview | np.ndarray) -> int:
        """把张量原始字节直接读进目标缓冲（零中间拷贝、零 memmap 页错误）。

        Args:
            name: 张量名。
            dst: 可写的一维字节视图（如 pinned ``HostBuffer`` 的切片）。

        Returns:
            读取的字节数。
        """
        path, off, _, _, nbytes = self.meta(name)
        mv = memoryview(dst).cast('B')[:nbytes]
        f, lock = self._file(path)
        with lock:
            f.seek(off)
            done = 0
            while done < nbytes:
                got = f.readinto(mv[done:])
                if not got:
                    raise EOFError(f'{path}: short read on {name} at {done}/{nbytes}')
                done += got
        return nbytes

    def pread_array(self, name: str) -> np.ndarray:
        """用 ``os.pread`` 读出完整宿主数组（比逐页缺页中断的 memmap 更适合顺序全读）。"""
        _, _, shape, dt, nbytes = self.meta(name)
        buf = np.empty(nbytes, dtype=np.uint8)
        self.pread_bytes(name, buf)
        return buf.view(_PACK[dt]).reshape(shape)

    def raw(self, name: str) -> np.ndarray:
        """返回一块宿主视图（缓存的 ``np.memmap`` 切片，不拷数据）。

        Args:
            name: 张量名（已裁掉前缀）。

        Returns:
            形状为 checkpoint 原样的 numpy 视图；bf16 是 ``uint16`` 位。

        Raises:
            KeyError: 名字不在索引里。
        """
        path, off, shape, dt = self.entries[name]
        view = self._mmaps.get(path)
        if view is None:
            view = np.memmap(path, dtype=np.uint8, mode='r')
            self._mmaps[path] = view
        count = int(np.prod(shape)) if shape else 1
        payload = view[off:off + count * np.dtype(_PACK[dt]).itemsize]
        return payload.view(_PACK[dt]).reshape(shape)

    def close_files(self) -> None:
        """关闭已缓存的文件句柄，保留 memmap 视图。"""
        for f, _ in self._files.values():
            try:
                f.close()
            except OSError:
                pass
        self._files.clear()

    def close(self) -> None:
        """关闭已缓存的文件句柄与 memmap 引用。"""
        self.close_files()
        self._mmaps.clear()


class Eng:
    """一台设备上的算子面 + 分配器。

    Attributes:
        runtime: :class:`cxrt.Runtime`。
        cudart: 驱动绑定。
        alloc: 显存池。
        norm: :class:`cxrt.RMSNormOps`。
        gemm_ops: :class:`cxrt.GemmOps`。
        attn: :class:`cxrt.AttnOps`（同时提供 ``shim.delta``）。
        moss: :class:`cxrt.MossOps`。
    """

    def __init__(self, index: int = 0) -> None:
        """打开设备并编（或复用）四条 shim。

        Args:
            index: 设备序号。
        """
        self.runtime = cxrt.open_runtime(index)
        self.cudart = self.runtime.cudart
        self.alloc = self.runtime.alloc
        self.norm = self.runtime.build_norm()
        self.gemm_ops = self.runtime.build_gemm()
        self.attn = self.runtime.build_attn()
        self.moss = self.runtime.build_moss()
        self.bf16 = BF16
        self.f32 = F32
        self._stage: HostBuffer | None = None

    def _get_stage(self, nbytes: int) -> HostBuffer:
        """返回至少 ``nbytes`` 字节的可复用 pinned 暂存，省掉重复 ``cudaMallocHost``。"""
        if self._stage is not None and self._stage.nbytes >= nbytes:
            return self._stage
        if self._stage is not None:
            self._stage.close()
        cap = max(nbytes, 16 << 20)
        self._stage = HostBuffer(self.cudart, cap)
        return self._stage

    # 内存

    def empty(self, shape: tuple[int, ...], dtype: Any, *, exact: bool = False) -> Array:
        """分配一块稠密设备数组。"""
        return Array.empty(self.cudart, self.alloc, tuple(shape), dtype, exact=exact)

    def zeros(self, shape: tuple[int, ...], dtype: Any, *, exact: bool = False) -> Array:
        """分配并清零。"""
        out = Array.empty(self.cudart, self.alloc, tuple(shape), dtype, exact=exact)
        out.fill(0)
        return out

    def to_dev(self, values: np.ndarray, dtype: Any | None = None, *,
               exact: bool = False) -> Array:
        """把宿主数组搬到设备（复用 pinned 暂存）。

        Args:
            values: 宿主数据；bf16 用 ``uint16`` 位。
            dtype: 目标 dtype；``None`` 时按 numpy 类型映射。
            exact: 为真时按 256B 对齐精确分配（权重专用，消除 2 的幂显存浪费）。

        Returns:
            设备数组。
        """
        nbytes = int(values.size) * (dtype.itemsize if dtype is not None else values.dtype.itemsize)
        stage = self._get_stage(max(nbytes, 256))
        return Array.from_numpy(self.cudart, self.alloc, values, dtype, exact=exact, staging=stage)

    def stream_weights(self, tasks: list[tuple]) -> dict[Any, Array]:
        """双缓冲 pinned 内存流式装载一组权重：后台线程顺序读盘，主线程做 H2D 与可选设备后处理。

        每项任务为 4 元组 ``(key, shape, dtype, fill_fn)``，或 6 元组
        ``(key, shape, dtype, fill_fn, order_key, post_fn)``：
        * ``order_key``：按分片文件与偏移排序，消除跨片随机寻道；
        * ``post_fn(raw_dev)``：提供时先把紧凑字节 H2D 到复用设备暂存，再由 ``post_fn``
          在设备侧做 ``ld+32`` 补齐或 int8 量化，彻底省掉宿主拷贝。

        Args:
            tasks: 装载任务列表。

        Returns:
            ``key -> Any`` 字典（默认是 ``Array``，带 ``post_fn`` 时为其返回值）。
        """
        if not tasks:
            return {}
        norm = []
        for idx, item in enumerate(tasks):
            if len(item) == 4:
                k, s, d, f = item
                norm.append((('~', idx), k, s, d, f, None))
            else:
                k, s, d, f, order, post = item
                norm.append((order, k, s, d, f, post))
        norm.sort(key=lambda t: t[0])

        sizes = [int(np.prod(s)) * d.itemsize for _, _, s, d, _, _ in norm]
        cap = max(sizes)
        hb0 = HostBuffer(self.cudart, max(cap, 256))
        hb1 = HostBuffer(self.cudart, max(cap, 256))
        bufs = (hb0, hb1)
        need_dev_stage = any(t[5] is not None for t in norm)
        dev_stage = self.alloc.malloc_exact(max(cap, 256)) if need_dev_stage else None
        out: dict[Any, Any] = {}

        def _fill(slot: int, nbytes: int, fn: Callable[[np.ndarray], None]) -> int:
            view = bufs[slot].view(I8, nbytes).view(np.uint8)
            fn(view)
            return nbytes

        try:
            with ThreadPoolExecutor(max_workers=1) as ex:
                fut = ex.submit(_fill, 0, sizes[0], norm[0][4])
                for idx in range(len(norm)):
                    cur = idx & 1
                    nbytes = fut.result()
                    if idx + 1 < len(norm):
                        nxt = 1 - cur
                        fut = ex.submit(_fill, nxt, sizes[idx + 1], norm[idx + 1][4])
                    _, key, shape, dtype, _, post_fn = norm[idx]
                    if post_fn is not None and dev_stage is not None:
                        self.cudart.copy_h2d(dev_stage.ptr, bufs[cur].ptr, nbytes)
                        raw_arr = Array(self.cudart, dev_stage, tuple(int(v) for v in shape),
                                        tuple(int(v) for v in _dense_strides_local(shape)), dtype)
                        out[key] = post_fn(raw_arr)
                    else:
                        arr = Array.empty(self.cudart, self.alloc, tuple(shape), dtype, exact=True)
                        self.cudart.copy_h2d(arr.ptr, bufs[cur].ptr, nbytes)
                        out[key] = arr
            if dev_stage is not None:
                self.sync()
        finally:
            if dev_stage is not None:
                dev_stage.close()
            hb0.close()
            hb1.close()
        return out

    def sync(self) -> None:
        """等设备做完。"""
        self.cudart.device_sync()

    def trim(self) -> None:
        """把池里的空闲块还给驱动。"""
        self.alloc.trim()

    def stats(self) -> str:
        """一行池状态。"""
        return f'{self.cudart.device_name()} {self.alloc.stats()}'

    # 计算

    def gemm(self, x: Array, w: Array, out: Array | None = None, *,
             f32_out: bool = False) -> Array:
        """``out = x @ w^T``（bf16 入，fp32 累加）。

        **M 是奇数时先把行补到 8 的倍数**：这台设备的 cublas 在奇数 M 上会挑到一条
        ``2.0 TFLOP/s`` 的路径（偶数 M 是 ``33-43``），实测 ``M=1043`` 的
        ``3072x3072`` 要 9.6 ms、``M=1052`` 只要 0.6 ms——13 倍，且没有任何报错。补行
        的代价是把激活拷一份（6 MB 量级、十几微秒），换来的是「文本 token 数的奇偶不
        再决定整条链的步时」。

        Args:
            x: ``[M, K]`` bf16。
            w: ``[N, K]`` bf16（checkpoint 原布局）。
            out: ``[M, N]`` 目的地；``None`` 时分配（此时才做补行）。
            f32_out: 目的地是否 fp32。

        Returns:
            ``out``。
        """
        code = F32.code if f32_out else BF16.code
        if out is not None:
            return self.gemm_ops.bf16_nk(x, w, out, out_code=code)
        m = int(x.shape[0])
        pad = (-m) % 8
        if not pad:
            return self.gemm_ops.bf16_nk(x, w, None, out_code=code)
        xp = self.zeros((m + pad, x.shape[1]), x.dtype)
        self.moss.cast(x, x.dtype, out=xp.rows(0, m))
        res = self.gemm_ops.bf16_nk(xp, w, None, out_code=code)
        return res.rows(0, m)

    def gemm_f32(self, x: Array, w: Array, out: Array | None = None) -> Array:
        """``out = x @ w^T``（fp32）。VAE 全走这一条，补行规则同 :meth:`gemm`。"""
        if out is not None:
            return self.gemm_ops.f32_nk(x, w, out)
        m = int(x.shape[0])
        pad = (-m) % 8
        if not pad:
            return self.gemm_ops.f32_nk(x, w, None)
        xp = self.zeros((m + pad, x.shape[1]), x.dtype)
        self.moss.cast(x, x.dtype, out=xp.rows(0, m))
        res = self.gemm_ops.f32_nk(xp, w, None)
        return res.rows(0, m)

    def bias(self, out: Array, bias: Array | None) -> Array:
        """``out += bias``（逐列广播）；``bias`` 为空时不动。"""
        if bias is not None:
            self.moss.add_bias(out, bias)
        return out

    def rms(self, x: Array, gain: Array, *, stride: int = 0, eps: float = 1e-6,
            out: Array | None = None) -> Array:
        """RMSNorm（增益已含 checkpoint 的 ``1 + w`` 偏移时直接传）。"""
        return self.norm.rms_norm(x, gain, stride, eps, out)

    def rms_gated(self, x: Array, gain: Array, gate: Array, *,
                  eps: float = 1e-6) -> Array:
        """``rms(x) * gain * silu(gate)``。"""
        return self.norm.rms_norm_gated(x, gain, gate, eps)

    def delta(self, q: Array, k: Array, v: Array, beta: Array, g: Array, st: Array,
              out: Array) -> None:
        """推进一步门控 delta 规则（fp32，单 token，原地更新 ``st``）。

        Args:
            q/k: ``[1, heads, dk]`` fp32。
            v: ``[1, heads, dv]`` fp32。
            beta: ``[1, heads]`` fp32。
            g: ``[1, heads]`` fp32。
            st: ``[1, heads, dk, dv]`` fp32 状态。
            out: ``[1, heads, dv]`` fp32 目的地。
        """
        self.attn.shim.delta(q.ptr, k.ptr, v.ptr, beta.ptr, g.ptr, st.ptr, out.ptr,
                             None, 0, 0, 1, int(q.shape[1]), int(q.shape[2]), int(v.shape[2]),
                             None)


def _dense_strides_local(shape: tuple[int, ...]) -> tuple[int, ...]:
    """行主序连续步长。"""
    strides = []
    acc = 1
    for s in reversed(shape):
        strides.append(acc)
        acc *= int(s)
    return tuple(reversed(strides))


def gain_of(raw: np.ndarray) -> np.ndarray:
    """把 Qwen 的零中心归一化权重转成真增益 ``1 + w``（fp32 → bf16 位）。

    Args:
        raw: ``uint16`` bf16 位容器（checkpoint 原样）。

    Returns:
        ``uint16`` 位容器，值等于 ``1 + w`` 的 bf16 舍入。

    """
    from cxrt.dtypes import bf16_bits

    w = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    return bf16_bits((1.0 + w).astype(np.float32))


def to_bf16(values: np.ndarray) -> np.ndarray:
    """任意宿主数组 → bf16 位容器。

    Args:
        values: 数值数组（fp32/fp64）。

    Returns:
        ``uint16`` 位容器。
    """
    from cxrt.dtypes import bf16_bits

    return bf16_bits(np.asarray(values, dtype=np.float32))
