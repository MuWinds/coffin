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
from pathlib import Path
from typing import Any, Iterable

import numpy as np

import cxrt
from cxrt import Array, BF16, F32, I32
from cxrt.dtypes import from_numpy as _dev_dtype
from cxrt.memory import HostBuffer, Staging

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
    """一个目录下所有 ``.safetensors`` 的索引（不预读数据）。

    Attributes:
        entries: ``name -> (文件, 数据起点, 形状, dtype 名)``。
        cache: 宿主缓存模式，``off`` / ``pageable`` / ``pinned``。
    """

    def __init__(self, folder: str | Path, prefix: str = '', *,
                 rt: Any | None = None, cache: str = 'off') -> None:
        """扫描目录，解析每个分片的 JSON 头。

        Args:
            folder: 权重目录。
            prefix: 只登记这个前缀下的键，并按前缀裁掉（模型只吃文本塔时用）。
            rt: 运行时句柄；``cache='pinned'`` 时必须给。
            cache: 宿主缓存模式。``off`` 每次都从盘上读；``pageable`` 首次读进普通宿主
                内存；``pinned`` 首次读进 pinned 内存，之后重装只剩 H2D。

        Raises:
            ValueError: ``cache`` 不认识，或 ``pinned`` 没给 ``rt``。
        """
        if cache not in ('off', 'pageable', 'pinned'):
            raise ValueError(f'cache must be off/pageable/pinned, got {cache!r}')
        if cache == 'pinned' and rt is None:
            raise ValueError("cache='pinned' needs the runtime handle")
        self.entries: dict[str, tuple[Path, int, tuple[int, ...], str]] = {}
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
        self.cache = cache
        self._rt = rt
        self._mm: dict[Path, np.memmap] = {}
        self._host: dict[str, tuple[Any, np.ndarray]] = {}

    def __contains__(self, name: str) -> bool:
        """名字在不在索引里。"""
        return name in self.entries

    def keys(self) -> Iterable[str]:
        """全部键名。"""
        return self.entries.keys()

    def raw(self, name: str) -> np.ndarray:
        """返回一块宿主视图；开了缓存时第二次起返回缓存里那一份。

        同一个文件的 ``np.memmap`` 只建一次：原来每个张量各建一个映射，装一次 DiT
        就是五百个映射对象，而映射本身不是零成本。

        Args:
            name: 张量名（已裁掉前缀）。

        Returns:
            形状为 checkpoint 原样的 numpy 视图；bf16 是 ``uint16`` 位。

        Raises:
            KeyError: 名字不在索引里。
        """
        hit = self._host.get(name)
        if hit is not None:
            return hit[1]
        path, off, shape, dt = self.entries[name]
        mm = self._mm.get(path)
        if mm is None:
            mm = np.memmap(path, dtype=np.uint8, mode='r')
            self._mm[path] = mm
        count = int(np.prod(shape)) if shape else 1
        nbytes = count * np.dtype(_PACK[dt]).itemsize
        disk = mm[off:off + nbytes].view(_PACK[dt]).reshape(shape)
        if self.cache == 'off':
            return disk
        if self.cache == 'pinned':
            host = HostBuffer(self._rt, nbytes)
            view = host.view(_dev_dtype(np.dtype(_PACK[dt])), count).reshape(shape)
            view[...] = disk
            self._host[name] = (host, view)
            return view
        keep = np.empty(count, dtype=_PACK[dt]).reshape(shape)
        keep[...] = disk
        self._host[name] = (None, keep)
        return keep

    def release(self) -> None:
        """丢掉宿主缓存（pinned 那部分会还给驱动）。幂等。"""
        for owner, _ in self._host.values():
            if owner is not None:
                owner.close()
        self._host.clear()

    @property
    def cached_bytes(self) -> int:
        """已经读进宿主缓存的字节数。"""
        return sum(int(arr.nbytes) for _, arr in self._host.values())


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

    def __init__(self, index: int = 0, *, stage_bytes: int = 64 << 20,
                 host_cache: str = 'off') -> None:
        """打开设备并编（或复用）四条 shim。

        Args:
            index: 设备序号。
            stage_bytes: 权重装载的 pinned 暂存分段上限。
            host_cache: 权重宿主缓存模式（``off`` / ``pageable`` / ``pinned``）。长跑的服务
                用 ``pinned``：第一次装载照常读盘，之后每次重装只剩 H2D。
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
        self.staging = Staging(self.cudart, chunk=stage_bytes)
        self.host_cache = host_cache
        self._shards: dict[str, Shards] = {}

    # 内存

    def empty(self, shape: tuple[int, ...], dtype: Any) -> Array:
        """分配一块稠密设备数组。"""
        return Array.empty(self.cudart, self.alloc, tuple(shape), dtype)

    def zeros(self, shape: tuple[int, ...], dtype: Any) -> Array:
        """分配并清零。"""
        return Array.zeros(self.cudart, self.alloc, tuple(shape), dtype)

    def to_dev(self, values: np.ndarray, dtype: Any | None = None) -> Array:
        """把宿主数组搬到设备。

        走 :attr:`staging` 那块复用暂存：权重装载有几百个张量，每个都新锁一次页
        会把 9.5 GiB 的 DiT 拖成 7.5 s。

        Args:
            values: 宿主数据；bf16 用 ``uint16`` 位。
            dtype: 目标 dtype；``None`` 时按 numpy 类型映射。

        Returns:
            设备数组。
        """
        return Array.from_numpy(self.cudart, self.alloc, values, dtype, staging=self.staging)

    def shards(self, folder: str | Path, prefix: str = '') -> Shards:
        """按目录取一份权重索引，进程内复用。

        复用是宿主缓存能跨装卸存活的前提：模型卸掉时只丢设备上的权重，索引与它
        攥着的 pinned 副本还在 ``Eng`` 里。

        Args:
            folder: 权重目录。
            prefix: 只登记这个前缀下的键，并按前缀裁掉。

        Returns:
            索引对象。
        """
        key = f'{Path(folder).resolve()}::{prefix}'
        sh = self._shards.get(key)
        if sh is None:
            sh = Shards(folder, prefix, rt=self.cudart, cache=self.host_cache)
            self._shards[key] = sh
        return sh

    def release_host_cache(self) -> None:
        """把权重宿主缓存全部还给操作系统。"""
        for sh in self._shards.values():
            sh.release()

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

    def gemm_wide(self, x: Array, w: Array, *, f32_from: int = 3500) -> Array:
        """``out = x @ w^T``，给 K 特别宽的那一档（DiT 的 ``ffn_down``：K=8192）。

        库的 TN 路径在这个形状上掉速，而**换成 fp32 目的地反而更快**：M=4124 上
        ``[4124,8192]x[3072,8192]`` 出 bf16 要 10.80 ms（19.2 TFLOP/s），出 fp32 只要
        8.81 ms（23.6 TFLOP/s），再加一次窄化。M 小的时候反过来——M=1052 上出 bf16
        1.70 ms、出 fp32 2.25 ms——所以按 M 卡一刀，阈值取在实测的两个点（2104 与 4124）
        中间。

        Args:
            x: ``[M, K]`` bf16。
            w: ``[N, K]`` bf16。
            f32_from: M 不小于它就走 fp32 目的地。

        Returns:
            ``[M, N]`` bf16。
        """
        if int(x.shape[0]) < f32_from:
            return self.gemm(x, w)
        return self.moss.cast(self.gemm(x, w, f32_out=True), BF16)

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
