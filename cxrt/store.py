"""不依赖 torch 读 checkpoint：``python3 -m cxrt.store`` / ``cxrt.store.load``。

Module: ``coffin/cxrt``。要跑起来就必须能读权重，而仓库里的 checkpoint 是
``torch.save`` 的产物（``Qwen3.5-4B-int8-nk``、``occamy-1.0-W8A8-nk``）。这里按它
真实的容器格式解，不引入 torch、不 import numpy：

- 新格式是一个 zip：``<name>/data.pkl`` + ``<name>/data/<key>`` + ``version`` +
  ``byteorder``；
- ``data.pkl`` 是 pickle，里面引用 ``torch._utils._rebuild_tensor_v2``、
  ``torch.Size`` 与各种 ``*Storage`` 类型。做法是给这些 global 名注册本地替身，
  让 unpickler 把它们解析到本模块的函数/类上；
- 真正的字节在 zip 的 ``data/<key>`` 里，``persistent_id`` 给出 ``(storage_type,
  key, location, numel)``，据此把原始缓冲读成 :class:`cxrt.xt.Array`。

读出来的是 :class:`cxrt.tt.Tensor`。``BFloat16Storage`` 的 16 位位模式**原样**装进
``xt`` 的 bf16 存储（旧版会先移位成 fp32，等于把每个 bf16 权重翻倍）。
"""

from __future__ import annotations

import io
import pickle
import zipfile
from pathlib import Path
from typing import Any

from cxrt import xt
from cxrt.tt import Tensor

#: torch 的存储类名到 ``xt`` dtype。没有对应类型的存储（如 ``ShortStorage``）不猜，
#: 遇到就报错：猜错会让一次读盘错误表现为数值漂移。
_STORAGE_TYPES: dict[str, Any] = {
    "FloatStorage": xt.F32,
    "DoubleStorage": xt.F64,
    "HalfStorage": xt.F16,
    "CharStorage": xt.I8,
    "ByteStorage": xt.U8,
    "IntStorage": xt.I32,
    "LongStorage": xt.I64,
    "BoolStorage": xt.BOOL,
    "BFloat16Storage": xt.BF16,
}


class _StorageType:
    """pickle 里的存储类替身：只用来标记 dtype 与读字节。

    Attributes:
        name: 如 ``"FloatStorage"``。
    """

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        self.name = name

    def __repr__(self) -> str:                              # pragma: no cover - 展示
        return f"<storage {self.name}>"


class _Size(tuple):
    """``torch.Size`` 的替身：就是个 tuple。"""

    def __new__(cls, values: Any = ()) -> "_Size":          # pragma: no cover - pickle
        return super().__new__(cls, values)


def _storage_array(raw: bytes, dtype: Any, numel: int) -> xt.Array:
    """把一段裸字节包成 ``[numel]`` 的一维数组。

    Args:
        raw: zip 里读出来的字节。
        dtype: ``xt`` 的存储类型。
        numel: 元素个数。

    Returns:
        一维数组，内容就是 ``raw`` 的前 ``numel * itemsize`` 字节。

    Raises:
        ValueError: zip 里的字节不够。
    """
    need = numel * dtype.itemsize
    if len(raw) < need:
        raise ValueError(f"storage holds {len(raw)} B, expected {need} B "
                         f"({numel} x {dtype.itemsize})")
    # ``bytes`` 是只读缓冲，包不进可写视图；这里给一份 ``bytearray`` 拷贝。
    # 解开的权重本来就要被模型改写（量化后的 scale 会被原地重算），所以不是浪费。
    return xt.Array.from_buffer(bytearray(raw[:need]), (numel,), dtype)


class _Loader(pickle.Unpickler):
    """把 torch 的 global 名接到本地替身上的 unpickler。

    Attributes:
        archive: 打开着的 zip。
        prefix: zip 内的目录前缀（``data.pkl`` 所在的那层）。
        cache: 已读过的 storage，按 key 缓存（多个张量可能共享一块存储）。
    """

    def __init__(self, archive: zipfile.ZipFile, prefix: str) -> None:
        super().__init__(io.BytesIO(archive.read(prefix + "data.pkl")))
        self.archive = archive
        self.prefix = prefix
        self.cache: dict[str, xt.Array] = {}

    def find_class(self, module: str, name: str) -> Any:
        """解析 pickle 里的 global 名。

        Args:
            module: 模块名。
            name: 属性名。

        Returns:
            本地替身。

        Raises:
            pickle.UnpicklingError: 出现未支持的类型（宁可报错也不猜）。
        """
        if module.startswith("torch"):
            if name in {"_rebuild_tensor_v2", "_rebuild_tensor"}:
                return _rebuild_tensor_v2
            if name in {"_rebuild_parameter", "_rebuild_parameter_with_state"}:
                return _rebuild_parameter
            if name == "Size":
                return _Size
            if name in _STORAGE_TYPES:
                return _StorageType(name)
            if name in {"Tensor", "Parameter"}:
                return Tensor
        if module in {"collections", "builtins", "numpy", "numpy.core.multiarray",
                      "numpy._core.multiarray"}:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"unsupported global {module}.{name}")

    def _storage(self, storage: Any, key: str, numel: int) -> xt.Array:
        """读出一个 storage 的真实内容。

        Args:
            storage: :class:`_StorageType`。
            key: zip 内的文件名。
            numel: 元素个数。

        Returns:
            一维数组（多个张量共享同一块时返回同一个对象）。

        Raises:
            pickle.UnpicklingError: 存储类型没有对应的 ``xt`` dtype。
        """
        got = self.cache.get(key)
        if got is not None:
            return got
        dtype = _STORAGE_TYPES.get(storage.name)
        if dtype is None:
            raise pickle.UnpicklingError(
                f"{storage.name}: no xt dtype for this torch storage type")
        raw = self.archive.read(self.prefix + "data/" + key)
        arr = _storage_array(raw, dtype, int(numel))
        self.cache[key] = arr
        return arr


def _resolve_storage(loader: _Loader, pid: tuple) -> xt.Array:
    """把 ``('storage', type, key, numel)`` 解析成数组。

    Args:
        loader: 当前 :class:`_Loader`。
        pid: persistent id。

    Returns:
        一维数组。
    """
    if len(pid) >= 4:
        storage, key, numel = pid[1], pid[2], pid[3]
    else:
        storage, key, numel = pid[1], pid[2], 0
    return loader._storage(storage, str(key), int(numel))       # noqa: SLF001


def _rebuild_tensor_v2(storage: Any, storage_offset: int, size: Any, stride: Any,
                       requires_grad: bool = False, backward_hooks: Any = None,
                       metadata: Any = None) -> Tensor:
    """``_rebuild_tensor_v2`` 的替身：按 offset + size + stride 取出视图并拷贝。

    Args:
        storage: 已被 :func:`_resolve_storage` 换过的一维数组。
        storage_offset: 元素偏移。
        size: 形状。
        stride: **元素**步长。
        requires_grad: 忽略。
        backward_hooks: 忽略。
        metadata: 忽略。

    Returns:
        :class:`cxrt.tt.Tensor`。

    Raises:
        pickle.UnpicklingError: storage 没有被事先解析成数组。
    """
    if not isinstance(storage, xt.Array):
        raise pickle.UnpicklingError("storage was not resolved before rebuild")
    shape = tuple(int(v) for v in size)
    view = xt.Array(storage.storage, shape, tuple(int(v) for v in stride), storage.dtype,
                    int(storage_offset) * storage.dtype.itemsize)
    return Tensor(view.contiguous_copy())


def _rebuild_parameter(data: Any, requires_grad: bool = True, backward_hooks: Any = None,
                       state: Any = None) -> Tensor:
    """``_rebuild_parameter`` 的替身：本项目没有梯度，按普通张量给出。

    Args:
        data: 张量。
        requires_grad: 忽略。
        backward_hooks: 忽略。
        state: 忽略。

    Returns:
        :class:`cxrt.tt.Tensor`。
    """
    del requires_grad, backward_hooks, state
    return data


class _StoreLoader(_Loader):
    """:class:`_Loader` 的收尾版：persistent id 直接解析成数组。"""

    def persistent_load(self, pid: Any) -> Any:
        """返回 ``('storage', ...)`` 解析后的数组。

        Args:
            pid: persistent id。

        Returns:
            一维数组。

        Raises:
            pickle.UnpicklingError: 不是存储引用。
        """
        if not (isinstance(pid, tuple) and pid and pid[0] == "storage"):
            raise pickle.UnpicklingError(f"unsupported persistent id {pid!r}")
        return _resolve_storage(self, pid)


def _find_prefix(archive: zipfile.ZipFile) -> str:
    """找出 ``data.pkl`` 所在的目录前缀。

    Args:
        archive: 打开的 zip。

    Returns:
        前缀，形如 ``"archive/"`` 或 ``""``。

    Raises:
        ValueError: zip 里没有 ``data.pkl``。
    """
    for name in archive.namelist():
        if name.endswith("data.pkl"):
            return name[: -len("data.pkl")]
    raise ValueError("no data.pkl in archive")


def load(path: Any) -> Any:
    """读 ``torch.save`` 产物**或** safetensors，不依赖 torch。

    Args:
        path: 文件路径（``str`` / ``Path``）。

    Returns:
        pickle 出来的对象（通常是 ``dict``，键 -> :class:`Tensor`），或 safetensors
        的 ``{张量名: Tensor}``。

    Raises:
        ValueError: 两种容器都不匹配。
    """
    fp = Path(path)
    if fp.suffix == ".safetensors":
        from cxrt import safetensors as _st

        return _st.load(fp)
    if not zipfile.is_zipfile(fp):
        # 兜底：缺后缀但其实是 safetensors（头是 8 字节长度 + JSON）。
        from cxrt import safetensors as _st

        if _st.is_safetensors(fp):
            return _st.load(fp)
        raise ValueError(f"{fp} is neither a torch zip archive nor safetensors")
    with zipfile.ZipFile(fp) as archive:
        prefix = _find_prefix(archive)
        loader = _StoreLoader(archive, prefix)
        version = b""
        if prefix + "version" in archive.namelist():
            version = archive.read(prefix + "version")
        obj = loader.load()
    # version 只用于记录，不影响解析：fail-safe 地把它挂在对象上便于排查。
    if isinstance(obj, dict):
        obj.setdefault("__version__", version.decode("ascii", "ignore") or "unknown")
    return obj


def save(obj: Any, path: Any) -> None:
    """写我们自己的存档（safetensors），不追求 torch 兼容。

    Args:
        obj: ``dict[str, Tensor]`` 或 ``Tensor``。
        path: 目标路径。

    Raises:
        ValueError: 载荷不是字典也不是张量。
    """
    from cxrt import safetensors as _st

    if isinstance(obj, dict):
        tensors = {k: v for k, v in obj.items() if isinstance(v, Tensor)}
    elif isinstance(obj, Tensor):
        tensors = {"value": obj}
    else:
        raise ValueError(f"unsupported payload {type(obj)}")
    _st.save(Path(path).with_suffix(".safetensors"), tensors)


def state_dict_of(path: Any) -> dict[str, Tensor]:
    """把 checkpoint 归成一个纯权重表（去掉 ``__version__`` 之类的元数据键）。

    Args:
        path: checkpoint 路径。

    Returns:
        ``{"layer.weight": Tensor}``。

    Raises:
        ValueError: 载荷既不是字典也不是张量。
    """
    raw = load(path)
    if isinstance(raw, dict):
        return {k: v for k, v in raw.items() if isinstance(v, Tensor)}
    if isinstance(raw, Tensor):
        return {"value": raw}
    raise ValueError(f"unsupported checkpoint payload {type(raw)}")


__all__ = ["load", "save", "state_dict_of"]
