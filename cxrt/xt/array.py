"""``Array``：宿主张量，指针 + 形状 + 步长 + dtype，**不 import numpy**。

Module: ``coffin/cxrt/xt``。它把 torch 里「张量是什么」这件事重新讲一遍，并且只讲
推理链用得到的那一半：没有 autograd、没有隐式类型提升的魔法、没有广播临时数组。

三条约定的理由：

* **视图零拷贝**：``transpose`` / ``reshape`` / ``narrow`` / ``expand`` / ``flip`` /
  ``unfold`` / ``diagonal`` 只改 ``offset`` 与 ``shape``/``strides``，共享同一块
  :class:`~cxrt.xt.storage.Storage`。设备路径上的 ``kernels`` 只收裸指针加间距，
  所以视图不需要「先变成连续」才能喂进去。
* **步长单位是元素**，与 torch 一致；只有真正算字节地址的地方才乘 ``itemsize``，
  并且集中在 :meth:`Array.ptr` 与内核调用前的换算里。混用元素与字节是这一层唯一
  能算错的东西。
* **广播靠 0 步长表达**，不做临时数组。``expand`` 造出来的视图 ``strides`` 里是 0，
  内核按间距寻址，等价于 numpy 的 ``broadcast_to``——它本来就是只读的，写入会被
  :meth:`Array.copy_from` 的「目标连续」检查挡住。
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

from . import dtype as D
from .storage import Storage

#: 维数上限。内核按定长数组接维度，超过这个数就是有人在写错东西。
MAX_DIM = 8


# ---------------------------------------------------------------------------
# 纯函数小工具
# ---------------------------------------------------------------------------


def _dense_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    """行主序的连续步长，单位是元素。"""
    strides: list[int] = []
    step = 1
    for size in reversed(shape):
        strides.append(step)
        step *= size
    return tuple(reversed(strides))


def _prod(shape: tuple[int, ...]) -> int:
    """形状的元素总数。"""
    total = 1
    for size in shape:
        total *= size
    return total


def _broadcast_shapes(a: tuple[int, ...], b: tuple[int, ...]) -> tuple[int, ...]:
    """两个形状的广播结果。

    Args:
        a: 左侧形状。
        b: 右侧形状。

    Returns:
        逐维取大的结果。

    Raises:
        ValueError: 某维既不相等也不是 1。
    """
    if a == b:
        return a
    n = max(len(a), len(b))
    out: list[int] = []
    for i in range(n):
        # 右对齐：比对方短的那一侧，缺的高位按 1 算（原来的下标算错了，走成越界）。
        ia = len(a) - n + i
        ib = len(b) - n + i
        da = a[ia] if ia >= 0 else 1
        db = b[ib] if ib >= 0 else 1
        if da == db:
            out.append(da)
        elif da == 1:
            out.append(db)
        elif db == 1:
            out.append(da)
        else:
            raise ValueError(f"shapes {a} and {b} are not broadcastable")
    return tuple(out)


def _python_scalar(dtype: D.HType, value: float) -> Any:
    """按 ``dtype`` 把一个读出来的 double 极性化成 Python 标量。"""
    kind = dtype.kind
    if kind in ("i", "u"):
        return int(value)
    if kind == "b":
        return bool(value)
    return value


def _normalize_key(key: Any) -> Any:
    """把索引里的 ``list``（整数序列）折成 ``int64`` 数组。

    torch/numpy 都会把 ``a[[0, 2]]`` 当「沿第 0 维挑两行」，而 ``_basic_key`` 只认
    ``int`` / ``slice`` / ``None`` / ``...``。MoE 的专家栈（``stack[[expert]]``）就是这么
    用的，不折就会落到「找不到索引数组」的报错上。
    """
    items = key if isinstance(key, tuple) else (key,)
    if not any(isinstance(item, list) for item in items):
        return key
    folded = tuple(Array.from_sequence(item, D.I64) if isinstance(item, list) else item
                   for item in items)
    return folded


def _is_scalar(value: Any) -> bool:
    """是不是 Python 标量（不是 ``Array`` / 序列）。"""
    return isinstance(value, (int, float, bool)) and not isinstance(value, Array)


def _seq_shape(value: Sequence[Any]) -> tuple[int, ...]:
    """嵌套序列的形状。"""
    shape = [len(value)]
    first = value[0] if len(value) else None
    if isinstance(first, (list, tuple)):
        shape.extend(_seq_shape(first))
    return tuple(shape)


def _flatten(value: Any, out: list[float]) -> None:
    """把嵌套序列摊平进 ``out``。"""
    if isinstance(value, (list, tuple)):
        for item in value:
            _flatten(item, out)
    else:
        out.append(float(value))


# ---------------------------------------------------------------------------
# Array
# ---------------------------------------------------------------------------


class Array:
    """一块存储上的多维视图。

    Attributes:
        storage: 底层存储。
        offset: 视图起点相对存储的**字节**偏移。
        shape: 各维长度。
        strides: 各维步长，单位是**元素**；可以为负（``flip`` 就是这么实现的），
            也可以是 0（广播）。
        dtype: :class:`~cxrt.xt.dtype.HType`。
    """

    __slots__ = ("storage", "offset", "shape", "strides", "dtype", "_closed")

    def __init__(self, storage: Storage, shape: tuple[int, ...],
                 strides: tuple[int, ...], dtype: D.HType, offset: int = 0) -> None:
        if len(shape) != len(strides):
            raise ValueError(f"shape {shape} and strides {strides} disagree")
        if len(shape) > MAX_DIM:
            raise ValueError(f"xt supports at most {MAX_DIM} dimensions, got {len(shape)}")
        self.storage = storage
        self.offset = int(offset)
        self.shape = tuple(int(s) for s in shape)
        self.strides = tuple(int(s) for s in strides)
        self.dtype = dtype
        self._closed = False

    # 构造 ---------------------------------------------------------------

    @classmethod
    def empty(cls, shape: Sequence[int], dtype: D.HType = D.F32,
              device: str = "cpu") -> "Array":
        """分配未初始化（本实现清零）的数组。

        Args:
            shape: 形状。
            dtype: 存储类型。
            device: 设备标记；非 ``cpu`` 目前没有分配器，直接拒绝。

        Returns:
            新数组。

        Raises:
            ValueError: 形状非法，或设备不是宿主。
        """
        shape_t = tuple(int(s) for s in shape)
        if any(s < 0 for s in shape_t):
            raise ValueError(f"Array.empty{shape_t}: negative dimension")
        if _prod(shape_t) == 0:
            return cls(Storage.host(1), shape_t, _dense_strides(shape_t), dtype,
                       0)
        if device != "cpu":
            raise ValueError(f"Array.empty: no allocator for device {device!r}")
        storage = Storage.host(_prod(shape_t) * dtype.itemsize)
        return cls(storage, shape_t, _dense_strides(shape_t), dtype, 0)

    @classmethod
    def zeros(cls, shape: Sequence[int], dtype: D.HType = D.F32,
              device: str = "cpu") -> "Array":
        """分配并清零。"""
        return cls.empty(shape, dtype, device)

    @classmethod
    def full(cls, shape: Sequence[int], value: float, dtype: D.HType = D.F32,
             device: str = "cpu") -> "Array":
        """分配并填一个值。"""
        out = cls.empty(shape, dtype, device)
        out.fill(value)
        return out

    @classmethod
    def from_sequence(cls, value: Sequence[Any], dtype: D.HType | None = None,
                      device: str = "cpu") -> "Array":
        """由嵌套序列建数组。

        Args:
            value: 嵌套的 ``int`` / ``float`` 序列。
            dtype: 目标类型；``None`` 时按内容推断为 ``float32``（与 torch 的
                ``torch.tensor([1,2])`` 一致：整数序列给 ``int64``）。
            device: 设备标记。

        Returns:
            新数组，内容是拷贝。

        Raises:
            ValueError: 序列为空或各层长度不一致。
        """
        shape = _seq_shape(value)
        if dtype is None:
            dtype = _infer_dtype(value)
        out = cls.empty(shape, dtype, device)
        flat: list[float] = []
        _flatten(value, flat)
        if len(flat) != _prod(shape):
            raise ValueError(f"ragged sequence for shape {shape}")
        out._write_flat(flat)
        return out

    @classmethod
    def from_buffer(cls, buffer: object, shape: Sequence[int], dtype: D.HType,
                    strides: Sequence[int] | None = None, offset: int = 0,
                    device: str = "cpu") -> "Array":
        """把一段**已有**的字节（mmap、``bytes``、ctypes 数组）包成数组，零拷贝。

        safetensors 走这条：文件里那 2.5 GB 权重按页映射进来，读哪块才把哪块拉进内存。

        Args:
            buffer: 支持 buffer 协议的对象，长度要够 ``offset`` 之后的那些元素。
            shape: 形状。
            dtype: 把字节解释成什么类型；bf16 直接就是它的 16 位位模式。
            strides: 元素步长；``None`` 表示按形状给行主序紧凑步长。
            offset: 起始字节偏移。
            device: 设备标记。

        Returns:
            新数组，共享 ``buffer`` 的内存。

        Raises:
            ValueError: 缓冲不够长。
        """
        shape_t = tuple(int(s) for s in shape)
        strides_t = tuple(strides) if strides is not None else _dense_strides(shape_t)
        need = offset
        if shape_t:
            need += sum((s - 1) * st for s, st in zip(shape_t, strides_t) if s)
        need += dtype.itemsize
        if need > memoryview(buffer).nbytes:
            raise ValueError(f"buffer holds {memoryview(buffer).nbytes} B, "
                             f"but {shape_t} needs {need}")
        return cls(Storage.wrap(buffer, device), shape_t, strides_t, dtype, offset)

    @classmethod
    def arange(cls, start: float, end: float | None = None, step: float = 1,
               dtype: D.HType = D.I64, device: str = "cpu") -> "Array":
        """等差数列。"""
        if end is None:
            start, end = 0, start
        count = max(0, int(math.ceil((end - start) / step))) if step else 0
        out = cls.empty((count,), dtype, device)
        mem = out.storage.mem
        for i in range(count):
            dtype.write(mem, i * dtype.itemsize, start + i * step)
        return out

    @classmethod
    def eye(cls, rows: int, cols: int | None = None, dtype: D.HType = D.F32) -> "Array":
        """单位矩阵。"""
        cols = rows if cols is None else cols
        out = cls.zeros((rows, cols), dtype)
        for i in range(min(rows, cols)):
            dtype.write(out.storage.mem, (i * cols + i) * dtype.itemsize, 1.0)
        return out

    @classmethod
    def from_bytes(cls, payload: bytes, shape: Sequence[int], dtype: D.HType,
                   strides: Sequence[int] | None = None, offset: int = 0) -> "Array":
        """由一段字节建数组（拷贝进新存储）。

        Args:
            payload: 原始字节，长度至少覆盖视图范围。
            shape: 形状。
            dtype: 存储类型。
            strides: 步长（元素）；``None`` 取连续步长。
            offset: 起始字节偏移。

        Returns:
            新数组。它是 checkpoint 装载的落点：盘上的字节直接进存储，不再过一遍
            numpy 的 ``as_strided``。
        """
        shape_t = tuple(int(s) for s in shape)
        strides_t = tuple(strides) if strides is not None else _dense_strides(shape_t)
        out = cls.empty(shape_t, dtype)
        out.strides = strides_t
        out.offset = 0
        mem = out.storage.mem
        itemsize = dtype.itemsize
        if offset == 0 and strides_t == _dense_strides(shape_t):
            view = memoryview(payload)
            mem[: len(payload)] = view[: len(mem)]
            return out
        for linear, coords in enumerate(_coords(shape_t)):
            src = offset + sum(c * s * itemsize for c, s in zip(coords, strides_t))
            dst = linear * itemsize
            mem[dst:dst + itemsize] = payload[src:src + itemsize]
        return out

    # 元数据 -------------------------------------------------------------

    @property
    def ndim(self) -> int:
        """维数。"""
        return len(self.shape)

    @property
    def numel(self) -> int:
        """元素个数。"""
        return _prod(self.shape)

    @property
    def nbytes(self) -> int:
        """这个视图覆盖的字节跨度（含行间填充）。"""
        if not self.shape:
            return self.dtype.itemsize
        span = 1
        for size, step in zip(self.shape, self.strides):
            span += (size - 1) * abs(step)
        return span * self.dtype.itemsize

    @property
    def ptr(self) -> int:
        """视图起点的字节地址。裸指针 + 元素步长，就是内核的全部输入。

        Raises:
            ValueError: 视图不在宿主上。``xt`` 的内核全是 CPU 内核，把设备地址交给
                它们只会得到随机数（或者更糟：一次非法访问）。设备地址请走
                :class:`cxrt.Array` 或 ``tt.Tensor.data_ptr``。
        """
        if self._closed:
            raise ValueError("Array is closed")
        if self.storage.device != "cpu":
            raise ValueError(
                f"Array on {self.storage.device} has no host address: xt kernels are "
                f"host-only; use a device kernel instead")
        return self.storage.ptr + self.offset

    def data_ptr(self) -> int:
        """``torch.Tensor.data_ptr`` 的同名入口。"""
        return self.ptr

    @property
    def mem(self) -> memoryview:
        """整块存储的缓冲；``struct`` 与 :meth:`_write_flat` 用它。"""
        return self.storage.mem

    @property
    def contiguous(self) -> bool:
        """是否行主序连续。"""
        return self.strides == _dense_strides(self.shape)

    def is_contiguous(self) -> bool:
        """``torch.Tensor.is_contiguous`` 的同名入口。"""
        return self.contiguous

    def describe(self) -> str:
        """一行形状/步长/dtype 描述，错误消息与自检用。"""
        return (f"{self.dtype.name}{list(self.shape)} strides={list(self.strides)} "
                f"ptr={self.ptr:#x}")

    def __repr__(self) -> str:                              # pragma: no cover - 展示
        return f"Array({self.dtype.name}{list(self.shape)})"

    def __len__(self) -> int:
        return self.shape[0] if self.shape else 0

    # dtype / 设备迁移 -----------------------------------------------------

    def astype(self, dtype: D.HType) -> "Array":
        """转换 dtype，返回新数组（总是拷贝）。

        Args:
            dtype: 目标类型。

        Returns:
            同形状的新数组。
        """
        from . import ops

        out = Array.empty(self.shape, dtype)
        if dtype == self.dtype:
            ops.copy_into(self, out)
        else:
            ops.cast_into(self, out)
        return out

    def view_dtype(self, dtype: D.HType) -> "Array":
        """按位重解释同一块内存（``tensor.view(torch.int16)``）。

        这是「同一个 16 位容器换个说法」那条用法（``models/qwen35/parallel.py`` 用它
        在 bf16 与 int16 之间搬宿主内存）：元素大小相同就是纯换标签；大小不同时按字节
        比例缩放最后一维（4 字节的 f32 拆成两个 int16，或反过来）。

        Args:
            dtype: 目标类型。

        Returns:
            共享存储的视图。

        Raises:
            ValueError: 非连续，或最后一维不能按字节比例整除。
        """
        if dtype == self.dtype:
            return Array(self.storage, self.shape, self.strides, dtype, self.offset)
        if not self.is_contiguous():
            raise ValueError("view_dtype needs a contiguous array")
        old, new = self.dtype.itemsize, dtype.itemsize
        if self.ndim == 0:
            raise ValueError("view_dtype on a 0-d array")
        last = self.shape[-1]
        if old >= new:
            if old % new:
                raise ValueError(f"{old}-byte elements do not split into {new}-byte ones")
            ratio = old // new
            shape = self.shape[:-1] + (last * ratio,)
        else:
            if new % old:
                raise ValueError(f"{new}-byte elements are not a multiple of {old}")
            ratio = new // old
            if last % ratio:
                raise ValueError(f"last dim {last} is not a multiple of {ratio}")
            shape = self.shape[:-1] + (last // ratio,)
        strides = tuple(s * old // new for s in self.strides[:-1]) + (max(1, old // new),)
        return Array(self.storage, shape, strides, dtype, self.offset)

    def to_device(self, device: str) -> "Array":
        """换设备标记（宿主内存不移动）。

        Args:
            device: 目标设备标记。

        Returns:
            自己的副本描述；宿主内存本来就只有一份。
        """
        out = Array(self.storage, self.shape, self.strides, self.dtype, self.offset)
        out.storage = _retag(self.storage, device)
        return out

    # 视图 ---------------------------------------------------------------

    def _child(self, shape: Sequence[int], strides: Sequence[int], offset: int) -> "Array":
        """造一个共享存储的视图。"""
        return Array(self.storage, tuple(shape), tuple(strides), self.dtype, offset)

    def reshape(self, *shape: Any) -> "Array":
        """改形状；连续时零拷贝，否则先拷贝。

        Args:
            *shape: 目标形状，可含一个 ``-1``。

        Returns:
            视图或新数组。

        Raises:
            ValueError: 元素总数不匹配或 ``-1`` 用法非法。
        """
        target = _shape_tuple(shape)
        if target == self.shape:
            return self
        known = 1
        infer = -1
        for i, size in enumerate(target):
            if size < 0:
                if infer >= 0:
                    raise ValueError(f"reshape{target}: only one -1 allowed")
                infer = i
            else:
                known *= size
        if infer >= 0:
            rest = self.numel // known if known else 0
            target = target[:infer] + (rest,) + target[infer + 1:]
        if _prod(target) != self.numel:
            raise ValueError(f"reshape{target} does not fit {list(self.shape)}")
        if self.contiguous:
            return self._child(target, _dense_strides(target), self.offset)
        return self.contiguous_copy().reshape(target)

    view = reshape

    def view_as(self, other: "Array") -> "Array":
        """按另一个数组的形状 reshape。"""
        return self.reshape(other.shape)

    def flatten(self, start: int = 0, end: int = -1) -> "Array":
        """展平一段维度。"""
        start = start % self.ndim
        end = end % self.ndim if end != -1 else self.ndim - 1
        merged = 1
        for dim in range(start, end + 1):
            merged *= self.shape[dim]
        return self.reshape(self.shape[:start] + (merged,) + self.shape[end + 1:])

    def squeeze(self, dim: int | None = None) -> "Array":
        """去掉长度 1 的维度。"""
        if dim is None:
            keep = [i for i, s in enumerate(self.shape) if s != 1]
        else:
            axis = dim % self.ndim
            if self.shape[axis] != 1:
                return self
            keep = [i for i in range(self.ndim) if i != axis]
        return self._child([self.shape[i] for i in keep], [self.strides[i] for i in keep],
                           self.offset)

    def unsqueeze(self, dim: int) -> "Array":
        """插入长度 1 的维度。"""
        axis = dim if dim >= 0 else self.ndim + 1 + dim
        shape = list(self.shape)
        strides = list(self.strides)
        if axis >= self.ndim:
            shape.append(1)
            strides.append(1)
        else:
            shape.insert(axis, 1)
            strides.insert(axis, strides[axis] * self.shape[axis])
        return self._child(shape, strides, self.offset)

    def transpose(self, dim0: int, dim1: int) -> "Array":
        """交换两维。"""
        shape = list(self.shape)
        strides = list(self.strides)
        shape[dim0], shape[dim1] = shape[dim1], shape[dim0]
        strides[dim0], strides[dim1] = strides[dim1], strides[dim0]
        return self._child(shape, strides, self.offset)

    def permute(self, *dims: Any) -> "Array":
        """重排维度。"""
        axes = _shape_tuple(dims)
        if len(axes) != self.ndim:
            raise ValueError(f"permute{axes} needs {self.ndim} axes")
        return self._child([self.shape[a] for a in axes], [self.strides[a] for a in axes],
                           self.offset)

    @property
    def T(self) -> "Array":
        """最后两维转置。"""
        if self.ndim < 2:
            return self
        return self.transpose(self.ndim - 2, self.ndim - 1)

    def t(self) -> "Array":
        """2-D 转置（1-D 原样返回）。"""
        return self if self.ndim < 2 else self.transpose(self.ndim - 2, self.ndim - 1)

    def narrow(self, dim: int, start: int, length: int) -> "Array":
        """沿某维取一段，零拷贝。"""
        axis = dim % self.ndim
        if start < 0:
            start += self.shape[axis]
        if not (0 <= start and start + length <= self.shape[axis]):
            raise ValueError(f"narrow({dim},{start},{length}) out of range for "
                             f"{list(self.shape)}")
        shape = list(self.shape)
        shape[axis] = length
        offset = self.offset + start * self.strides[axis] * self.dtype.itemsize
        return self._child(shape, self.strides, offset)

    def expand(self, *shape: Any) -> "Array":
        """广播到目标形状，零拷贝（靠 0 步长）。"""
        target = _shape_tuple(shape)
        if len(target) < self.ndim:
            raise ValueError(f"expand{target} drops dimensions of {list(self.shape)}")
        lead = len(target) - self.ndim
        strides: list[int] = [0] * lead
        for i in range(self.ndim):
            size, want = self.shape[i], target[lead + i]
            if want == size:
                strides.append(self.strides[i])
            elif size == 1:
                strides.append(0)
            else:
                raise ValueError(f"expand: dim {i} of {list(self.shape)} is {size}, "
                                 f"cannot become {want}")
        return self._child(target, strides, self.offset)

    def flip(self, dims: Any) -> "Array":
        """沿给定维翻转，零拷贝（负步长 + 偏移挪到最后一个元素）。"""
        axes = (dims,) if isinstance(dims, int) else tuple(dims)
        shape = list(self.shape)
        strides = list(self.strides)
        offset = self.offset
        for axis in axes:
            axis %= self.ndim
            offset += (shape[axis] - 1) * strides[axis] * self.dtype.itemsize
            strides[axis] = -strides[axis]
        return self._child(shape, strides, offset)

    def unfold(self, dim: int, size: int, step: int) -> "Array":
        """滑动窗口：窗口维追加在最后（与 torch 的 ``unfold`` 同口径）。

        这里是**视图**而不是拷贝：窗口维的步长就是原维的步长，原维的步长变成
        ``原步长 * step``，所以 ``[K-1+T, C] -> [T, C, K]`` 一次元数据操作就够，
        卷积的三出口因此不付展开的代价。
        """
        axis = dim % self.ndim
        count = (self.shape[axis] - size) // step + 1
        if count <= 0:
            raise ValueError(f"unfold(dim={dim}, size={size}, step={step}) yields no window")
        shape = list(self.shape)
        strides = list(self.strides)
        shape.append(int(size))
        strides.append(self.strides[axis])
        shape[axis] = count
        strides[axis] = self.strides[axis] * int(step)
        return self._child(shape, strides, self.offset)

    def diagonal(self, offset: int = 0, dim1: int = 0, dim2: int = 1) -> "Array":
        """取对角，返回**可写视图**（``ops/delta.py`` 依赖这一点）。"""
        d1, d2 = dim1 % self.ndim, dim2 % self.ndim
        if d1 == d2:
            raise ValueError("diagonal needs two distinct dims")
        row, col = (offset, 0) if offset >= 0 else (0, -offset)
        length = min(self.shape[d1] - row, self.shape[d2] - col)
        shape = list(self.shape)
        strides = list(self.strides)
        base = self.offset + (row * self.strides[d1] + col * self.strides[d2]) * self.dtype.itemsize
        stride = self.strides[d1] + self.strides[d2]
        shape[d1] = length
        strides[d1] = stride
        del shape[d2]
        del strides[d2]
        return self._child(shape, strides, base)

    def unbind(self, dim: int = 0) -> tuple["Array", ...]:
        """沿某维拆成一串子视图。"""
        axis = dim % self.ndim
        return tuple(self.narrow(axis, i, 1).squeeze(axis) for i in range(self.shape[axis]))

    def drop_axis(self, axis: int) -> "Array":
        """把某一维从**形状**里去掉，步长留着。

        归约的输入就是这么用的：``[M, N]`` 沿第 1 维求和时，内核看到的是「形状
        ``[M]``、步长按 ``[N, 1]`` 走」的视图，被归约的那一维由 ``red_len`` /
        ``red_stride`` 单独描述。这样内核只有一套遍历，不必认识 ``axis`` 参数。

        Args:
            axis: 去掉的维。

        Returns:
            形状少一维、访问范围不变的视图。
        """
        axis %= self.ndim
        shape = self.shape[:axis] + self.shape[axis + 1:]
        strides = self.strides[:axis] + self.strides[axis + 1:]
        return self._child(shape, strides, self.offset)

    # 索引 ---------------------------------------------------------------

    def __getitem__(self, key: Any) -> "Array":
        key = _normalize_key(key)
        basic = self._basic_key(key)
        if basic is not None:
            offset, shape, strides = basic
            return self._child(shape, strides, offset)
        return self._advanced_get(key)

    def __setitem__(self, key: Any, value: Any) -> None:
        from . import ops

        key = _normalize_key(key)
        if isinstance(key, Array) and key.dtype.kind == "b":
            if key.shape != self.shape:
                raise ValueError(f"boolean mask {list(key.shape)} does not match "
                                 f"{list(self.shape)}")
            target = self._mask_offsets(key)
            values = _to_array(value, self.dtype)
            flat = values._flat_values()
            if len(flat) == 1:
                flat = flat * len(target)
            for dst, src in zip(target, flat):
                self.dtype.write(self.mem, dst, src)
            return
        basic = self._basic_key(key)
        if basic is None:
            self._advanced_set(key, value)
            return
        offset, shape, strides = basic
        view = self._child(shape, strides, offset)
        # 切片视图不连续也照样能写：``kernel.copy`` 是按两侧各自的字节步长走 odometer
        # 的，基本切片不会自重叠，所以不需要先 contiguous（torch/numpy 也是这么做的）。
        ops.copy_into(_to_array(value, self.dtype), view)

    def _basic_key(self, key: Any) -> tuple[int, tuple[int, ...],
                                            tuple[int, ...]] | None:
        """把「只有整数、切片、None、省略号」的索引算成 (偏移, 形状, 步长)。

        Args:
            key: ``__getitem__`` 收到的键。

        Returns:
            三元组；含数组索引时返回 ``None``（那不是一张视图）。
        """
        items = key if isinstance(key, tuple) else (key,)
        if any(isinstance(item, (Array, list)) for item in items):
            return None
        if sum(1 for item in items if item is Ellipsis) > 1:
            raise IndexError("only one ellipsis allowed")
        consumers = sum(1 for item in items if item is not None and item is not Ellipsis)
        offset = self.offset
        shape: list[int] = []
        strides: list[int] = []
        axis = 0
        inserted = 0
        for item in items:
            if item is Ellipsis:
                for _ in range(self.ndim - consumers):
                    shape.append(self.shape[axis])
                    strides.append(self.strides[axis])
                    axis += 1
                continue
            if item is None:
                shape.append(1)
                strides.append(self.strides[axis] if axis < self.ndim else 1)
                inserted += 1
                continue
            if axis >= self.ndim:
                raise IndexError(f"too many indices for {list(self.shape)}")
            if isinstance(item, int) and not isinstance(item, bool):
                index = item + self.shape[axis] if item < 0 else item
                if not 0 <= index < self.shape[axis]:
                    raise IndexError(f"index {item} out of range for dim {axis}")
                offset += index * self.strides[axis] * self.dtype.itemsize
                axis += 1
                continue
            if isinstance(item, slice):
                size = self.shape[axis]
                start, stop, step = item.indices(size)
                count = len(range(start, stop, step))
                shape.append(count)
                strides.append(self.strides[axis] * step)
                offset += start * self.strides[axis] * self.dtype.itemsize
                axis += 1
                continue
            return None
        while axis < self.ndim:
            shape.append(self.shape[axis])
            strides.append(self.strides[axis])
            axis += 1
        return offset, tuple(shape), tuple(strides)

    def _mask_offsets(self, mask: "Array") -> list[int]:
        """布尔掩码的真值位置换成一串字节偏移。"""
        offsets: list[int] = []
        itemsize = self.dtype.itemsize
        for coords in _coords(self.shape):
            index = sum(c * s for c, s in zip(coords, mask.strides))
            if mask.dtype.read(mask.mem, mask.offset + index * mask.dtype.itemsize):
                offsets.append(self.offset + sum(c * s * itemsize
                                                 for c, s in zip(coords, self.strides)))
        return offsets

    def _advanced_get(self, key: Any) -> "Array":
        """数组索引：按 numpy 的语义取一份**拷贝**。

        ``a[idx]`` 挑的是 ``idx`` 落下那一层维：结果形状是 ``idx.shape + a.shape[1:]``，
        不是把 ``idx`` 挂到末尾。查表（``Embedding``）与按 token 取值都走这条。
        """
        items = key if isinstance(key, tuple) else (key,)
        if isinstance(key, Array) and key.dtype.kind == "b":
            if key.shape != self.shape:
                raise ValueError(f"boolean mask {list(key.shape)} does not match "
                                 f"{list(self.shape)}")
            offsets = self._mask_offsets(key)
            out = Array.empty((len(offsets),), self.dtype)
            for i, offset in enumerate(offsets):
                self.dtype.write(out.mem, i * self.dtype.itemsize,
                                 self.dtype.read(self.mem, offset))
            return out
        # 混合索引：只做模型里真实出现的「基本索引 + 一个整型数组」，其余明确报错。
        index_array, head = self._split_index(items)
        offset, shape, strides = head
        out = Array.empty(index_array.shape + shape[1:], self.dtype)
        flat: list[float] = []
        for src in self._index_positions(index_array, offset, shape, strides):
            flat.append(self.dtype.read(self.mem, src))
        out._write_flat(flat)
        return out

    def _split_index(self, items: tuple) -> tuple["Array", tuple]:
        """把「基本索引 + 一个整型数组」拆成 (索引数组, 基础视图三元组)。

        Args:
            items: ``__getitem__`` 的键元组。

        Returns:
            ``(索引数组, (偏移, 形状, 步长))``；形状是数组之后剩下的那些维。

        Raises:
            IndexError: 多个数组、数组后面还有索引，或前面不是基本索引。
        """
        arrays = [item for item in items if isinstance(item, Array)]
        if len(arrays) != 1:
            kinds = [type(item).__name__ for item in items]
            raise IndexError(f"xt supports one index array per lookup, "
                             f"got {len(arrays)} (key kinds {kinds})")
        index_array = arrays[0]
        position = next(i for i, item in enumerate(items) if item is index_array)
        if any(isinstance(item, Array) for item in items[position + 1:]):
            raise IndexError("index arrays cannot be followed by another index array")
        base = self._basic_key(items[:position])
        if base is None:
            raise IndexError("index arrays must follow basic indices")
        offset, shape, strides = base
        if not shape:
            raise IndexError(f"too many indices for {list(self.shape)}")
        return index_array, (offset, shape, strides)

    def _index_positions(self, index_array: "Array", offset: int, shape: tuple[int, ...],
                         strides: tuple[int, ...]) -> list[int]:
        """按 ``a[idx]`` 的行主序，给出每个结果元素的源字节偏移。"""
        itemsize = self.dtype.itemsize
        first = strides[0] * itemsize
        tails: list[int] = []
        for coords in _coords(shape[1:]):
            tails.append(offset + sum(c * s * itemsize
                                      for c, s in zip(coords, strides[1:])))
        if not tails:                                    # 数组已经是最后一层维
            tails = [offset]
        picks = [int(v) for v in index_array._flat_values()]
        return [pick * first + tail for pick in picks for tail in tails]

    def _advanced_set(self, key: Any, value: Any) -> None:
        """数组索引赋值：逐元素写。"""
        target = self._advanced_get_positions(key)
        values = _to_array(value, self.dtype)
        flat = values._flat_values()
        if len(flat) == 1:
            flat = flat * len(target)
        for offset, val in zip(target, flat):
            self.dtype.write(self.mem, offset, val)

    def _advanced_get_positions(self, key: Any) -> list[int]:
        """数组索引对应的字节偏移列表（与 :meth:`_advanced_get` 的行主序一致）。"""
        items = key if isinstance(key, tuple) else (key,)
        index_array, (offset, shape, strides) = self._split_index(items)
        return self._index_positions(index_array, offset, shape, strides)

    # 数据搬运 -----------------------------------------------------------

    def _flat_values(self) -> list[float]:
        """按行主序读出全部元素（含广播视图的重复）。"""
        itemsize = self.dtype.itemsize
        read = self.dtype.read
        mem = self.mem
        base = self.offset
        if self.contiguous:
            return [read(mem, base + i * itemsize) for i in range(self.numel)]
        out: list[float] = []
        for coords in _coords(self.shape):
            out.append(read(mem, base + sum(c * s * itemsize
                                            for c, s in zip(coords, self.strides))))
        return out

    def _write_flat(self, values: Sequence[float]) -> None:
        """按行主序写入全部元素。

        Args:
            values: 元素列表，长度必须等于 :attr:`numel`。

        Raises:
            ValueError: 长度不符，或目标不连续（写广播视图是错的）。
        """
        if len(values) != self.numel:
            raise ValueError(f"_write_flat got {len(values)} values for {self.numel} slots")
        if not self.contiguous:
            raise ValueError(f"_write_flat needs a contiguous target, got {self.describe()}")
        write = self.dtype.write
        mem = self.mem
        base = self.offset
        itemsize = self.dtype.itemsize
        for i, value in enumerate(values):
            write(mem, base + i * itemsize, value)

    def copy_from(self, other: Any, non_blocking: bool = False) -> "Array":
        """把 ``other`` 写进本数组（原地），支持广播。

        Args:
            other: ``Array`` / 标量 / 序列。
            non_blocking: 兼容参数，忽略。

        Returns:
            自己，便于串接。
        """
        from . import ops

        ops.copy_into(_to_array(other, self.dtype), self)
        return self

    def fill(self, value: float) -> "Array":
        """原地填一个值（任意步长的视图都行，内核按 strides 走）。"""
        from . import kernel

        kernel.fill(self, value)
        return self

    def copy(self) -> "Array":
        """深拷贝。"""
        from . import ops

        out = Array.empty(self.shape, self.dtype)
        ops.copy_into(self, out)
        return out

    def contiguous_copy(self) -> "Array":
        """转成连续的副本（已连续则返回自己）。"""
        return self if self.contiguous else self.copy()

    def clone(self) -> "Array":
        """``torch.Tensor.clone`` 的同名入口。"""
        return self.copy()

    def item(self) -> Any:
        """单元素取值。

        整数 / 布尔类型给 ``int`` / ``bool``，与 numpy、torch 一致：``argmax().item()``
        在下游常被直接当下标用，给 ``float`` 会一路传染成「用小数当索引」。

        Raises:
            ValueError: 元素数不是 1。
        """
        if self.numel != 1:
            raise ValueError(f"item() needs a single element, got {self.numel}")
        return _python_scalar(self.dtype, self.dtype.read(self.mem, self.offset))

    def tolist(self) -> Any:
        """转成嵌套的 Python 列表（整型给 ``int``、布尔给 ``bool``）。"""
        raw = self._flat_values()
        kind = self.dtype.kind
        if kind in ("i", "u"):
            values: list[Any] = [int(v) for v in raw]
        elif kind == "b":
            values = [bool(v) for v in raw]
        else:
            values = raw
        flat = iter(values)

        def build(shape: tuple[int, ...]) -> Any:
            if not shape:
                return next(flat)
            return [build(shape[1:]) for _ in range(shape[0])]

        return build(self.shape)

    def numpy(self) -> Any:
        """转 numpy（**懒 import**，只有真正要用 numpy 的离线工具才会拉它进来）。

        Returns:
            ``numpy.ndarray``，dtype 映射到 numpy 的对应类型；bf16 给 fp32。
        """
        import numpy as np

        mapping = {"float32": "float32", "float16": "float16", "float64": "float64",
                   "bfloat16": "float32", "int8": "int8", "int32": "int32",
                   "int64": "int64", "uint8": "uint8", "uint16": "uint16",
                   "uint32": "uint32", "bool": "bool"}
        return np.array(self.tolist(), dtype=mapping[self.dtype.name]).reshape(self.shape)

    # 算术（全部转给 ops） ---------------------------------------------

    def _binary(self, name: str, other: Any) -> "Array":
        from . import ops

        return ops.binary(name, self, other)

    def _compare(self, name: str, other: Any) -> "Array":
        from . import ops

        return ops.compare(name, self, other)

    def __add__(self, other: Any) -> "Array":
        return self._binary("add", other)

    def __radd__(self, other: Any) -> "Array":
        return self._binary("add", other)

    def __sub__(self, other: Any) -> "Array":
        return self._binary("sub", other)

    def __rsub__(self, other: Any) -> "Array":
        from . import ops

        return ops.binary("sub", _to_array(other, self.dtype), self)

    def __mul__(self, other: Any) -> "Array":
        return self._binary("mul", other)

    __rmul__ = __mul__

    def __truediv__(self, other: Any) -> "Array":
        return self._binary("div", other)

    def __rtruediv__(self, other: Any) -> "Array":
        from . import ops

        return ops.binary("div", _to_array(other, self.dtype), self)

    def __pow__(self, other: Any) -> "Array":
        return self._binary("pow", other)

    def __rpow__(self, other: Any) -> "Array":
        from . import ops

        return ops.binary("pow", _to_array(other, self.dtype), self)

    def __floordiv__(self, other: Any) -> "Array":
        from . import ops

        return ops.binary("floordiv", self, other)

    def __mod__(self, other: Any) -> "Array":
        from . import ops

        return ops.binary("mod", self, other)

    def __neg__(self) -> "Array":
        from . import ops

        return ops.unary("neg", self)

    def __abs__(self) -> "Array":
        from . import ops

        return ops.unary("abs", self)

    def __matmul__(self, other: Any) -> "Array":
        from . import ops

        return ops.matmul(self, other)

    def __lt__(self, other: Any) -> "Array":
        return self._compare("lt", other)

    def __le__(self, other: Any) -> "Array":
        return self._compare("le", other)

    def __gt__(self, other: Any) -> "Array":
        return self._compare("gt", other)

    def __ge__(self, other: Any) -> "Array":
        return self._compare("ge", other)

    def __eq__(self, other: Any) -> "Array":                # type: ignore[override]
        return self._compare("eq", other)

    def __ne__(self, other: Any) -> "Array":                # type: ignore[override]
        return self._compare("ne", other)

    def __hash__(self) -> int:                              # pragma: no cover
        return id(self)

    def __float__(self) -> float:
        return float(self.item())

    def __int__(self) -> int:
        return int(self.item())

    def __index__(self) -> int:
        return int(self.item())

    def __iter__(self) -> Iterable["Array"]:
        if not self.shape:
            raise TypeError("iteration over a 0-d array")
        for i in range(self.shape[0]):
            yield self[i]

    # 就地算术 -----------------------------------------------------------

    def add_(self, other: Any, alpha: float = 1) -> "Array":
        """``self += alpha * other``。"""
        from . import ops

        return ops.binary_into("add", self, other, self, alpha=alpha)

    def sub_(self, other: Any, alpha: float = 1) -> "Array":
        """``self -= alpha * other``。"""
        from . import ops

        return ops.binary_into("sub", self, other, self, alpha=alpha)

    def mul_(self, other: Any) -> "Array":
        """``self *= other``。"""
        from . import ops

        return ops.binary_into("mul", self, other, self)

    def div_(self, other: Any) -> "Array":
        """``self /= other``。"""
        from . import ops

        return ops.binary_into("div", self, other, self)

    def fill_(self, value: Any) -> "Array":
        """原地填值。"""
        return self.fill(value)

    def zero_(self) -> "Array":
        """原地清零。"""
        return self.fill(0)

    def copy_(self, other: Any) -> "Array":
        """``torch.Tensor.copy_``：原地写入，返回自身。"""
        self.copy_from(other)
        return self

    def masked_fill_(self, mask: Any, value: Any) -> "Array":
        """就地把掩码处填成 ``value``（掩码按 numpy 规则广播）。"""
        from . import ops

        ops.masked_fill_into(self, _to_array(mask, D.BOOL), value)
        return self

    def clamp_(self, min: Any = None, max: Any = None) -> "Array":
        """就地裁剪。"""
        from . import ops

        ops.clamp_into(self, self, min, max)
        return self

    def clamp_min_(self, min: Any) -> "Array":
        """就地下限裁剪。"""
        return self.clamp_(min=min)

    def neg_(self) -> "Array":
        """就取负。"""
        from . import ops

        ops.unary_into("neg", self, self)
        return self

    def addcmul_(self, tensor1: Any, tensor2: Any, value: Any = 1) -> "Array":
        """``self += value * t1 * t2``。"""
        from . import ops

        temp = ops.binary("mul", tensor1, tensor2)
        ops.binary_into("add", self, ops.binary("mul", temp, float(value)), self)
        return self

    def index_add_(self, dim: int, index: Any, source: Any) -> "Array":
        """按 ``index`` 就地累加。"""
        from . import ops

        ops.index_add_into(self, int(dim), _to_array(index, D.I64), _to_array(source, self.dtype))
        return self

    def index_copy_(self, dim: int, index: Any, source: Any) -> "Array":
        """按 ``index`` 就地覆盖。"""
        from . import ops

        ops.index_copy_into(self, int(dim), _to_array(index, D.I64),
                            _to_array(source, self.dtype))
        return self


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def _coords(shape: tuple[int, ...]) -> Iterable[tuple[int, ...]]:
    """按行主序遍历形状的每个坐标。

    Args:
        shape: 形状。

    Yields:
        坐标元组。
    """
    if not shape:
        yield ()
        return
    total = _prod(shape)
    idx = [0] * len(shape)
    for _ in range(total):
        yield tuple(idx)
        for dim in range(len(shape) - 1, -1, -1):
            idx[dim] += 1
            if idx[dim] < shape[dim]:
                break
            idx[dim] = 0


def _shape_tuple(shape: Any) -> tuple[int, ...]:
    """把 ``reshape(2, 3)`` / ``reshape((2, 3))`` 归一成元组。"""
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        return tuple(int(v) for v in shape[0])
    return tuple(int(v) for v in shape)


def _infer_dtype(value: Any) -> D.HType:
    """由嵌套序列的内容推断 dtype：全整数给 int64，否则 float32。"""
    leaf = value
    while isinstance(leaf, (list, tuple)) and leaf:
        leaf = leaf[0]
    if isinstance(leaf, bool):
        return D.BOOL
    return D.I64 if isinstance(leaf, int) else D.F32


def _retag(storage: Storage, device: str) -> Storage:
    """给存储换一个设备标记（不改内存）。"""
    if storage.device == device:
        return storage
    out = Storage.__new__(Storage)
    out._buf = storage._buf                             # noqa: SLF001 - 只换标记
    out._mem = storage._mem                             # noqa: SLF001
    out.nbytes = storage.nbytes
    out.device = device
    out._owned = False                                  # noqa: SLF001
    out._closed = False                                 # noqa: SLF001
    return out


def _to_array(value: Any, dtype: D.HType | None = None) -> Array:
    """把 ``Array`` / 标量 / 序列统一成 ``Array``。

    Args:
        value: 任意输入。
        dtype: 目标类型；``None`` 时沿用来源的类型（标量给 float32）。

    Returns:
        ``Array``。已经是数组且类型匹配时原样返回（不拷贝）。

    Raises:
        TypeError: 不支持的类型。
    """
    if isinstance(value, Array):
        if dtype is None or value.dtype == dtype:
            return value
        return value.astype(dtype)
    if isinstance(value, (list, tuple)):
        return Array.from_sequence(value, dtype)
    if isinstance(value, bool):
        return Array.from_sequence([1.0 if value else 0.0], dtype or D.BOOL)
    if isinstance(value, (int, float)):
        return Array.from_sequence([value], dtype or D.F32)
    raise TypeError(f"cannot make an xt array from {type(value)!r}")


def as_array(value: Any, dtype: D.HType | None = None) -> Array:
    """公开的 :func:`_to_array`，供 ``tt`` 层使用。"""
    return _to_array(value, dtype)


__all__ = ["Array", "MAX_DIM", "as_array"]
