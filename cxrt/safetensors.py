"""safetensors 读写：不依赖 torch、不依赖 safetensors 包、不 import numpy。

Module: ``coffin/cxrt``。仓库里的 checkpoint（``Qwen3.5-4B-int8-nk``、
``occamy-1.0-W8A8``）落盘是 safetensors，不是 ``torch.save`` 的 zip：文件头 8 字节是
小端 ``uint64`` 的 JSON 头长度，紧随其后是一张按张量名索引的表，每个条目给出
``dtype``、``shape`` 与 ``data_offsets``。数据区紧接着 JSON 头。

读它只需要三件事：解析头、把 ``data_offsets`` 加上前缀、按 dtype 解释字节。这里用
``mmap`` 的 copy-on-write 映射把数据区直接交给 :class:`cxrt.xt.Array`，
**不把整份权重读进内存**——4B 的 w8a8 checkpoint 是 GB 级别，拷贝一遍就把机器逼到
交换区。用 ``ACCESS_COPY`` 而不是只读映射，是因为 ``ctypes.from_buffer`` 需要可写视图；
写进私有页，文件本身不动。

bf16 的处理：safetensors 里它就是 16 位，而 ``xt`` 的 ``BF16`` 存储也是 16 位位模式，
所以这里不再移位成 fp32——原来那一步会让每个权重白白翻倍。
"""

from __future__ import annotations

import json
import mmap
import struct
from pathlib import Path
from typing import Any

from cxrt import xt
from cxrt.tt import Tensor

#: safetensors 的 dtype 串到 ``xt`` 的 dtype。``I16`` / ``U16`` 之外的类型都有对应。
_DTYPES: dict[str, Any] = {
    "F64": xt.F64, "F32": xt.F32, "F16": xt.F16, "BF16": xt.BF16,
    "I64": xt.I64, "I32": xt.I32, "I8": xt.I8, "U8": xt.U8, "BOOL": xt.BOOL,
}

#: 反向表：写盘时用。
_NAMES: dict[Any, str] = {value: key for key, value in _DTYPES.items()}

#: 头长度上限：一个 JSON 头不该有几十 MB，超了就是文件坏了。
_MAX_HEADER = 100 * 2 ** 20


def _header_bytes(handle: Any) -> tuple[int, bytes]:
    """读出 (头长度, 头字节)。"""
    head = handle.read(8)
    if len(head) < 8:
        raise ValueError("truncated safetensors header")
    length = struct.unpack("<Q", head)[0]
    if not 0 < length <= _MAX_HEADER:
        raise ValueError(f"implausible safetensors header length {length}")
    raw = handle.read(length)
    if len(raw) < length:
        raise ValueError(f"header claims {length} bytes, file has {len(raw)}")
    return length, raw


def read_header(path: Any) -> dict[str, Any]:
    """读出 safetensors 的 JSON 头。

    Args:
        path: 文件路径。

    Returns:
        头里除 ``__metadata__`` 之外的条目；元数据仍挂在 ``"__metadata__"`` 上。

    Raises:
        ValueError: 头长度或 JSON 不合法。
    """
    fp = Path(path)
    with fp.open("rb") as handle:
        _length, raw = _header_bytes(handle)
    try:
        return json.loads(raw.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{fp}: bad header json ({exc})") from None


def load(path: Any, keep_alive: bool = True) -> dict[str, Any]:
    """读一个 safetensors 文件。

    Args:
        path: 文件路径。
        keep_alive: ``True``（默认）时张量与映射共享页，不拷贝；``False`` 时给每个
            张量一份紧凑拷贝（调试用，代价是整份权重进内存）。

    Returns:
        ``{张量名: Tensor}``。

    Raises:
        ValueError: 头不合法，或 dtype 不支持。
    """
    fp = Path(path)
    with fp.open("rb") as handle:
        length, raw = _header_bytes(handle)
        base = 8 + length
        mapping = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_COPY)
    header = json.loads(raw.decode("utf-8"))
    view = memoryview(mapping)
    out: dict[str, Any] = {}
    try:
        for name, info in header.items():
            if name == "__metadata__":
                continue
            dtype_name = info.get("dtype", "")
            if dtype_name not in _DTYPES:
                raise ValueError(f"{fp}: unsupported dtype {dtype_name!r} for {name}")
            begin, end = (int(v) for v in info["data_offsets"])
            shape = tuple(int(v) for v in info.get("shape", ()))
            dtype = _DTYPES[dtype_name]
            if (end - begin) // dtype.itemsize != _product(shape):
                raise ValueError(f"{fp}: {name} spans {end - begin} B, which is not "
                                 f"{_product(shape)} x {dtype.itemsize} B")
            arr = xt.Array.from_buffer(view[base + begin: base + end], shape, dtype)
            out[name] = Tensor(arr if keep_alive else arr.contiguous_copy())
    except BaseException:
        view.release()
        mapping.close()
        raise
    # 张量各自持有一段 ``memoryview``，它引用着 mapping，所以这里不用额外收口；
    # 只有某个张量还在，映射就还在。
    return out


def save(path: Any, tensors: dict[str, Any], metadata: dict[str, str] | None = None) -> None:
    """写一个 safetensors 文件。

    与官方实现同构：头里每个条目给 ``dtype`` / ``shape`` / ``data_offsets``，
    数据区按 8 字节对齐往后排。

    Args:
        path: 目标路径。
        tensors: ``{名字: Tensor}``。
        metadata: 可选元数据。

    Raises:
        ValueError: 遇到 ``xt`` 没有对应的 safetensors 名字的 dtype。
    """
    fp = Path(path)
    header: dict[str, Any] = {}
    payload: list[bytes] = []
    cursor = 0
    for name, value in tensors.items():
        arr = getattr(value, "data", value)
        dtype_name = _NAMES.get(arr.dtype)
        if dtype_name is None:
            raise ValueError(f"{name}: no safetensors dtype for {arr.dtype}")
        dense = arr.contiguous_copy()
        data = bytes(dense.storage.mem[: dense.numel * arr.dtype.itemsize])
        header[name] = {"dtype": dtype_name, "shape": list(arr.shape),
                        "data_offsets": [cursor, cursor + len(data)]}
        payload.append(data)
        cursor += len(data)
    if metadata:
        header["__metadata__"] = dict(metadata)
    raw = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with fp.open("wb") as handle:
        handle.write(struct.pack("<Q", len(raw)))
        handle.write(raw)
        for data in payload:
            handle.write(data)


def is_safetensors(path: Any) -> bool:
    """按后缀与头判断是不是 safetensors。

    Args:
        path: 文件路径。

    Returns:
        是则为真。
    """
    fp = Path(path)
    if fp.suffix == ".safetensors":
        return True
    try:
        read_header(fp)
    except (ValueError, OSError):
        return False
    return True


def _product(shape: tuple[int, ...]) -> int:
    """形状的元素个数。"""
    total = 1
    for size in shape:
        total *= size
    return total


__all__ = ["is_safetensors", "load", "read_header", "save"]
