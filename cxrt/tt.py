"""torch 形状的薄壳：让 ``models/`` / ``engine/`` 的推理逻辑在没有 torch 的进程里跑。

Module: ``coffin/cxrt``。这不是「再写一个 torch」，只覆盖推理链实际用到的面：

- 数据结构：``Tensor`` + dtype 常量 + ``device``；
- 容器与常量：``zeros`` / ``empty`` / ``full`` / ``arange`` / ``cat`` / ``stack`` / ``split``；
- 少量真算子：``matmul`` / ``bmm`` / ``softmax`` / ``where`` / ``nonzero`` / ``cumsum``；
- 训练期残留的壳：``no_grad`` / ``inference_mode`` / ``cuda`` 之类。

**存储从 numpy 换成了 ``cxrt.xt``**：``Tensor.data`` 现在是一张
:class:`cxrt.xt.Array`（指针 + 形状 + 步长 + dtype），算子落在
:mod:`cxrt.xt.ops`，内核在 :mod:`cxrt.xt.kernel` 里有一条 C 路径与一条纯 Python
回退。这一层负责的只剩「torch 的语义」：形状怎么升、dtype 怎么推进、哪个入口是视图、
就地运算写哪里。

两个行为与上一版（numpy 支撑）有意不同，都是往「更像真东西」的方向挪：

* **bf16 真按 16 位存**。旧版用 fp32 承载、写入时舍入成 bf16 值；现在存储就是
  ``uint16``。两者持有的**数值**相同（都是 bf16 可表示的数），但内存减半，
  并且与设备上 ``bfloat16`` 内核的口径一致。代价是中间计算从 fp32 变成 double，
  极少数落在舍入边界的元素末位可能差一格，对拍 gold 需要以这一版重新定。
* **视图真的共享内存**。``reshape`` / ``transpose`` / ``narrow`` / ``expand`` /
  ``flip`` / ``unfold`` / ``diagonal`` 都不再复制；``diagonal`` 仍是可写视图
  （``ops/delta.py`` 依赖这一点）。

约束：本模块只 import ``cxrt.xt`` 与标准库，**不 import torch、不 import numpy**；
``load`` 走 ``cxrt.store``。
"""

from __future__ import annotations

import builtins as _builtins
import math
import random as _random
import types
from typing import Any, Iterable, Sequence

from cxrt import dev as _devstore
from cxrt import xt

#: 本进程的 cudart 绑定；``None`` 表示还没试过或试过失败。
_DRIVER: Any = None
_DRIVER_TRIED = False


def _driver() -> Any:
    """返回本进程的 :class:`cxrt.driver.Cudart`，懒装载并记忆失败。

    Returns:
        ``Cudart``；这台主机没有驱动（比如登录节点、纯 CPU 机器）时为 ``None``。
        失败被记住是有意的：``cuda.is_available()`` 会被 probe、日志和
        ``Caps`` 各问一次，每次重新 ``dlopen`` 一遍 libcudart 没有意义。
    """
    global _DRIVER, _DRIVER_TRIED
    if _DRIVER is not None or _DRIVER_TRIED:
        return _DRIVER
    _DRIVER_TRIED = True
    try:
        from cxrt.driver import Cudart                    # noqa: PLC0415 - 避免包初始化环
        _DRIVER = Cudart()
    except Exception:                                  # pragma: no cover - 无驱动主机
        _DRIVER = None
    return _DRIVER

# dtype

#: dtype 就是 :class:`cxrt.xt.dtype.HType`；``torch.float32`` 与 ``xt.F32`` 是同一个
#: 对象，接 ABI 时不需要翻译，``isinstance(x, torch.dtype)`` 也照旧成立。
dtype = xt.HType

float32 = xt.F32
float16 = xt.F16
bfloat16 = xt.BF16
int8 = xt.I8
int16 = xt.I16
int32 = xt.I32
int64 = xt.I64
uint8 = xt.U8
bool = xt.BOOL
long = int64
half = float16
float_ = float32
double = xt.F64
float64 = xt.F64

#: 名字到 dtype 的映射，供 ``to("float32")`` 与配置里读到的字符串使用。
DTYPES = {d.name: d for d in (float32, float16, bfloat16, int8, int32, int64,
                              uint8, bool, double)}

#: 与 ``cxrt.dtypes`` 的 dtype 码一一对应，接 ABI 时用它换算。
CODE_OF = {float32: 0, bfloat16: 1, int8: 2, int32: 3, int64: 4, uint8: 5}

#: torch 的类型推进阶：宽者胜，浮点压整数。``bf16 + fp32 -> fp32`` 是真的（不是
#: 更窄的那个赢），``fp32 + int64 -> fp32`` 也是。推理链里出现的组合都在表内。
_PROMOTE_RANK = {
    bool: 0, uint8: 1, int8: 1, int32: 3, int64: 4,
    float16: 5, bfloat16: 6, float32: 7, double: 8,
}


def promote_types(a: Any, b: Any) -> dtype:
    """torch 的类型推进：返回两者运算后的 dtype。

    Args:
        a: dtype 或带 ``dtype`` 的对象。
        b: 同上。

    Returns:
        推进后的 dtype。

    Raises:
        TypeError: 传进来的不是 dtype。
    """
    da = a.dtype if not isinstance(a, dtype) else a
    db = b.dtype if not isinstance(b, dtype) else b
    if not isinstance(da, dtype) or not isinstance(db, dtype):
        raise TypeError(f"promote_types got {type(a)!r}, {type(b)!r}")
    ra, rb = _PROMOTE_RANK.get(da, 99), _PROMOTE_RANK.get(db, 99)
    return da if ra >= rb else db


def _promote(left: dtype, right: dtype | None) -> dtype:
    """二元运算的结果 dtype：浮点优先、宽者优先，bf16 与 fp32 混合给 fp32。

    Args:
        left: 左侧 dtype。
        right: 右侧 dtype，``None`` 表示标量。

    Returns:
        结果 dtype。
    """
    if right is None or left == right:
        return left
    order = [bfloat16, float16, float32, double]
    if left in order and right in order:
        if bfloat16 in (left, right) and float32 not in (left, right):
            return bfloat16
        return left if order.index(left) > order.index(right) else right
    if left in order:
        return left
    if right in order:
        return right
    return left


# device

class device:
    """设备标记。推理链只用到 ``cuda:0`` 与 ``cpu`` 两种。"""

    __slots__ = ("type", "index")

    def __init__(self, spec: Any = "cuda", index: int | None = None) -> None:
        if isinstance(spec, device):
            self.type, self.index = spec.type, spec.index
            return
        text = str(spec)
        if ":" in text:
            head, tail = text.split(":", 1)
            self.type = head
            self.index = int(tail) if tail.isdigit() else None
        else:
            self.type = text
            self.index = index

    def __repr__(self) -> str:                              # pragma: no cover - 展示
        return f"device(type='{self.type}', index={self.index})"

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, str):
            other = device(other)
        return isinstance(other, device) and (other.type, other.index) == (self.type, self.index)

    def __hash__(self) -> int:
        return hash((self.type, self.index))


#: 进程级默认设备。推理链里由启动脚本决定，这里只给一个能被盖掉的默认值。
_default_device = device("cpu")


def set_default_device(spec: Any) -> None:
    """设置默认设备（等价于 ``torch.set_default_device``）。"""
    global _default_device
    _default_device = device(spec)


def get_default_device() -> device:
    """当前默认设备。"""
    return _default_device


# Tensor

def _place(arr: xt.Array, dev: device) -> xt.Array:
    """把宿主数组搬到张量标签所指的设备上。

    为什么需要这一条：链路里有一批算子直接走 ``xt.ops``（宿主内核）算完，再用
    ``_wrap(结果, dtype, self.device)`` 挂回标签。``COFFIN_TT_DEV=1`` 时那个标签是
    ``cuda``，而结果其实还在宿主内存里——这样的张量送进 corex 内核，内核拿到的是
    宿主地址，读出来是垃圾（严重时把卡跑死）。所以贴标签之前必须对齐存储位置。

    Args:
        arr: ``xt`` 数组。
        dev: 目标设备标签。

    Returns:
        与 ``dev`` 一致的数组：本来就在设备上、或标签是宿主时原样返回；否则拷一份
        上设备（带步长的先实体化成连续宿主数组再搬）。

    Note:
        往返记在 ``dev.stats()["bridges"]`` 里，与设备桥同一本账。
    """
    if not _devstore.enabled() or "cuda" not in str(dev) or _devstore.is_device(arr):
        return arr
    if not arr.contiguous:
        arr = arr.copy()
    return _devstore.to_device(arr, _devstore.DEFAULT_TAG)


def _wrap(arr: xt.Array, dtype_: dtype, dev: device) -> "Tensor":
    """用已有数组造张量，**不转换 dtype、不拷贝**。

    ``reshape``/``transpose``/切片这些纯元数据操作走这一条：数组本身就是视图，
    再套一层 ``Tensor`` 不应该顺手做一次 bf16 舍入拷贝，否则 ``x.reshape(-1, n)``
    与 ``x`` 不再共享缓冲区，而 ``ops/norm.py`` 正是靠 ``data_ptr`` 相等判断
    「这个目标是不是稠密视图」。

    唯一的例外是**存储位置与标签不符**：数组在宿主、标签却在设备上时必须搬一次
    （见 :func:`_place`），否则后续设备内核会读到宿主地址。已经对齐时确实一次都
    不拷贝。
    """
    out = Tensor.__new__(Tensor)
    out.data = _place(arr, dev)
    out.dtype = dtype_
    out.device = dev
    return out


class Tensor:
    """``xt`` 支撑的张量，语义对齐推理链用到的那部分 torch。

    Attributes:
        data: :class:`cxrt.xt.Array`。
        dtype: dtype 常量（就是 ``xt`` 的 HType）。
        device: :class:`device`。
    """

    __slots__ = ("data", "dtype", "device")

    def __init__(self, data: Any, dtype_: dtype | None = None,
                 dev: device | None = None) -> None:
        if isinstance(data, Tensor):
            # 与 torch 的 ``Tensor(t)`` 略有不同：这里共享同一块存储而不拷贝。
            # 理由是这个构造几乎只出现在 ``Parameter(zeros(...))`` 里，拷贝会让
            # 每个权重在初始化时多付一份内存；值已经在这个 dtype 里，也不需要舍入。
            arr = data.data
            dev = dev or data.device
        else:
            arr = data if isinstance(data, xt.Array) else _make(data)
        if dtype_ is not None:
            arr = _cast(arr, dtype_)
        self.data = _place(arr, dev or _default_device)
        self.dtype = self.data.dtype
        self.device = dev or _default_device

    # 构造与属性

    @property
    def shape(self) -> tuple[int, ...]:
        """形状。"""
        return self.data.shape

    @property
    def ndim(self) -> int:
        """维数。"""
        return self.data.ndim

    @property
    def is_cuda(self) -> bool:
        """设备是不是 CUDA（壳下实际是宿主内存，``device`` 只是标签）。

        上层用 ``if not x.is_cuda: 走慢路径`` 这种写法挑执行路线，所以这里按标签回答，
        不要根据内存位置判断。
        """
        return "cuda" in str(self.device)

    is_npu = is_cuda

    @property
    def T(self) -> "Tensor":
        """最后两维转置。"""
        if self.ndim < 2:
            return self
        return _wrap(self.data.transpose(self.ndim - 2, self.ndim - 1), self.dtype,
                     self.device)

    def t(self) -> "Tensor":
        """torch 的 ``.t()``：2-D 转置（1-D 原样返回）。"""
        if self.ndim < 2:
            return self
        return _wrap(self.data.transpose(self.ndim - 2, self.ndim - 1), self.dtype,
                     self.device)

    def dim(self) -> int:
        """维数（方法形式）。"""
        return self.ndim

    def size(self, dim: int | None = None) -> Any:
        """形状，或某一维的长度。"""
        if dim is None:
            return self.shape
        return self.shape[dim]

    def numel(self) -> int:
        """元素个数。"""
        return self.data.numel

    def element_size(self) -> int:
        """每个元素的字节数（按 dtype 报，不按存放类型）。"""
        return self.dtype.itemsize

    def item(self) -> Any:
        """单元素张量转 Python 标量。"""
        return _hosted(self.data).item()

    def __int__(self) -> int:
        """单元素张量转 ``int``：``int(t.argmax())`` 是驱动里最常见的写法。"""
        return int(self.item())

    def __float__(self) -> float:
        """单元素张量转 ``float``。"""
        return float(self.item())

    def __index__(self) -> int:
        """让单元素张量能直接当下标用（切片、``range`` 都走这条）。"""
        return int(self.item())

    def tolist(self) -> Any:
        """转 Python 列表。"""
        return _hosted(self.data).tolist()

    def numpy(self) -> Any:
        """转 numpy（**懒 import**：只有真正要 numpy 的离线工具才会拉它进来）。"""
        return _hosted(self.data).numpy()

    def __array__(self, dtype_: Any = None) -> Any:          # pragma: no cover - 互操作
        array = _hosted(self.data).numpy()
        return array if dtype_ is None else array.astype(dtype_)

    def __len__(self) -> int:
        return self.data.shape[0]

    def __repr__(self) -> str:                              # pragma: no cover - 展示
        return f"Tensor({self.data.describe()})"

    # dtype / device 迁移

    def to(self, target: Any = None, *args: Any, **kwargs: Any) -> "Tensor":
        """换 dtype 或设备；两者都给时按 torch 的位置参数语义处理。

        Args:
            target: ``dtype`` / ``device`` / 字符串，或 ``device=`` 关键字。
            *args: 第二个位置参数（dtype 或 device）。
            **kwargs: ``dtype=`` / ``device=`` / ``non_blocking=`` 等。

        Returns:
            新的 :class:`Tensor`。
        """
        want_dtype: dtype | None = None
        want_device: Any = None
        for item in (target, *args):
            if item is None:
                continue
            if isinstance(item, xt.HType):
                want_dtype = item
            elif isinstance(item, device):
                want_device = item
            elif isinstance(item, str) and item in DTYPES:
                want_dtype = DTYPES[item]
            elif isinstance(item, str):
                want_device = device(item)
        want_dtype = kwargs.get("dtype", want_dtype)
        want_device = kwargs.get("device", want_device)
        out = self
        if want_dtype is not None and want_dtype != self.dtype:
            out = _wrap(_cast(self.data, want_dtype), want_dtype, self.device)
        if want_device is not None:
            target = want_device if isinstance(want_device, device) else device(want_device)
            out = _wrap(_move(out.data, target), out.dtype, target)
        return out

    def type_as(self, other: "Tensor") -> "Tensor":
        """对齐另一个张量的 dtype。"""
        return self.to(other.dtype)

    def float(self) -> "Tensor":
        """转 fp32。"""
        return self.to(float32)

    def half(self) -> "Tensor":
        """转 fp16。"""
        return self.to(float16)

    def bfloat16(self) -> "Tensor":
        """转 bf16。"""
        return self.to(bfloat16)

    def int(self) -> "Tensor":
        """转 int32。"""
        return self.to(int32)

    def long(self) -> "Tensor":
        """转 int64。"""
        return self.to(int64)

    def byte(self) -> "Tensor":
        """转 uint8。"""
        return self.to(uint8)

    def bool(self) -> "Tensor":
        """转 bool。"""
        return self.to(bool)

    def cpu(self) -> "Tensor":
        """放到 CPU。"""
        return self.to(device("cpu"))

    def cuda(self, index: int | None = None) -> "Tensor":
        """放到卡上。"""
        return self.to(device("cuda", index))

    def pin_memory(self) -> "Tensor":
        """无操作，保留接口。"""
        return self

    def detach(self) -> "Tensor":
        """去掉梯度语义（本壳没有梯度，直接返回自身）。"""
        return self

    def clone(self) -> "Tensor":
        """深拷贝。"""
        return _wrap(_copy_arr(self.data), self.dtype, self.device)

    def contiguous(self, *args: Any, **kwargs: Any) -> "Tensor":
        """保证 C 连续。"""
        if self.data.contiguous:
            return self
        return _wrap(_copy_arr(self.data), self.dtype, self.device)

    def copy_(self, other: Any) -> "Tensor":
        """原地写入，返回自身（torch 语义）。"""
        src = _cast(_arr(other), self.dtype)
        if _devstore.enabled() and (_devstore.is_device(self.data)
                                    or _devstore.is_device(src)):
            _devstore.copy_into(self.data, src)
        else:
            self.data.copy_from(src)
        return self

    def fill_(self, value: Any) -> "Tensor":
        """原地填值。"""
        _fill_on(self.data, float(value))
        return self

    def zero_(self) -> "Tensor":
        """原地清零。"""
        return self.fill_(0)

    def add_(self, other: Any, alpha: Any = 1) -> "Tensor":
        """原地加。"""
        xt.ops.binary_into("add", self.data, _arr(other), self.data, alpha=float(alpha))
        return self

    def mul_(self, other: Any) -> "Tensor":
        """原地乘。"""
        xt.ops.binary_into("mul", self.data, _arr(other), self.data)
        return self

    # 形状

    def reshape(self, *shape: Any) -> "Tensor":
        """改形状（连续时零拷贝）。"""
        return _wrap(self.data.reshape(*_shape_tuple(shape)), self.dtype, self.device)

    def view(self, *shape: Any) -> "Tensor":
        """改形状；单参数是 dtype 时按位重解释（``t.view(torch.int16)``）。"""
        if len(shape) == 1 and isinstance(shape[0], xt.HType):
            body = self.data.view_dtype(shape[0])
            return _wrap(body, body.dtype, self.device)
        return _wrap(self.data.reshape(*_shape_tuple(shape)), self.dtype, self.device)

    def view_as(self, other: "Tensor") -> "Tensor":
        """按另一个张量的形状 reshape。"""
        return self.reshape(other.shape)

    def as_strided(self, size: Any, stride: Any, storage_offset: int | None = None) -> "Tensor":
        """按显式形状/步长取视图；``storage_offset`` 省略时沿用本张量的起点。"""
        return as_strided(self, size, stride,
                          0 if storage_offset is None else storage_offset)

    def flatten(self, start: int = 0, end: int = -1) -> "Tensor":
        """展平一段维度。"""
        return _wrap(self.data.flatten(start, end), self.dtype, self.device)

    def squeeze(self, dim: int | None = None) -> "Tensor":
        """去掉长度 1 的维度。"""
        return _wrap(self.data.squeeze(dim), self.dtype, self.device)

    def unsqueeze(self, dim: int) -> "Tensor":
        """插入长度 1 的维度。"""
        return _wrap(self.data.unsqueeze(dim), self.dtype, self.device)

    def transpose(self, dim0: int, dim1: int) -> "Tensor":
        """交换两维。"""
        return _wrap(self.data.transpose(dim0, dim1), self.dtype, self.device)

    def permute(self, *dims: Any) -> "Tensor":
        """重排维度。"""
        return _wrap(self.data.permute(*_shape_tuple(dims)), self.dtype, self.device)

    def stride(self, dim: int | None = None) -> Any:
        """步长，**按元素**而不是按字节报（torch 的口径）。

        模型层用它判「最后一维连不连续」，例如 ``x.stride(-1) != 1``。``xt`` 的
        ``strides`` 本来就是元素单位，所以这里是直接透传，不再有除元素宽度的换算。
        """
        if dim is None:
            return self.data.strides
        return self.data.strides[dim]

    def expand(self, *shape: Any) -> "Tensor":
        """广播到指定形状（长度 1 的维度可改大），零拷贝。"""
        return _wrap(self.data.expand(*_shape_tuple(shape)), self.dtype, self.device)

    def repeat(self, *shape: Any) -> "Tensor":
        """按倍数重复（``np.tile`` 语义）。"""
        return _wrap(xt.ops.tile(self.data, _shape_tuple(shape)), self.dtype, self.device)

    def narrow(self, dim: int, start: int, length: int) -> "Tensor":
        """沿某维取一段，零拷贝。"""
        return _wrap(self.data.narrow(dim, start, length), self.dtype, self.device)

    def split(self, sizes: int | Sequence[int], dim: int = 0) -> tuple["Tensor", ...]:
        """沿某维切分。"""
        return split(self, sizes, dim)

    def chunk(self, parts: int, dim: int = 0) -> tuple["Tensor", ...]:
        """沿某维均分。"""
        return chunk(self, parts, dim)

    def index_select(self, dim: int, index: "Tensor") -> "Tensor":
        """按索引表取值。"""
        return _wrap(xt.ops.index_select(self.data, dim, _arr(index).astype(int64)),
                     self.dtype, self.device)

    def gather(self, dim: int, index: "Tensor") -> "Tensor":
        """沿某维按索引取值（同形状索引）。"""
        return _wrap(xt.ops.gather(self.data, dim, _arr(index).astype(int64)),
                     self.dtype, self.device)

    def masked_fill(self, mask: "Tensor", value: Any) -> "Tensor":
        """掩码位置填值，掩码按 ``xt`` 的规则广播（``[L,L]`` 可以盖到 ``[H,nc,L,L]``）。"""
        return _wrap(xt.ops.where(_arr(mask).astype(bool), _arr(value), self.data),
                     self.dtype, self.device)

    def masked_select(self, mask: "Tensor") -> "Tensor":
        """展平后取掩码为真的元素。"""
        return _wrap(xt.ops.masked_select(self.data, _arr(mask).astype(bool)),
                     self.dtype, self.device)

    def where(self, condition: "Tensor", other: "Tensor") -> "Tensor":
        """``condition ? self : other``（torch 的三参形式）。"""
        return where(condition, self, other)

    def __getitem__(self, key: Any) -> "Tensor":
        return _wrap(self.data[_key(key)], self.dtype, self.device)

    def __setitem__(self, key: Any, value: Any) -> None:
        self.data[_key(key)] = _arr(value)

    # 算术 -----------------------------------------------------------------

    def _binary(self, other: Any, op: str) -> "Tensor":
        """按「浮点优先、宽者优先」的规则算二元运算。"""
        out = xt.ops.binary(op, self.data, _arr(other))
        want = _promote(self.dtype, other.dtype if isinstance(other, Tensor) else None)
        return _wrap(_cast(out, want), want, self.device)

    def _reverse(self, other: Any, op: str) -> "Tensor":
        """反向二元（``scalar - tensor`` 这类）。"""
        left = _arr(other)
        out = xt.ops.binary(op, left, self.data)
        want = _promote(self.dtype, left.dtype if isinstance(other, Tensor) else None)
        return _wrap(_cast(out, want), want, self.device)

    def __add__(self, other: Any) -> "Tensor":
        return self._binary(other, "add")

    def __radd__(self, other: Any) -> "Tensor":
        return self._reverse(other, "add")

    def __sub__(self, other: Any) -> "Tensor":
        return self._binary(other, "sub")

    def __rsub__(self, other: Any) -> "Tensor":
        return self._reverse(other, "sub")

    def __mul__(self, other: Any) -> "Tensor":
        return self._binary(other, "mul")

    def __rmul__(self, other: Any) -> "Tensor":
        return self._reverse(other, "mul")

    def __truediv__(self, other: Any) -> "Tensor":
        return self._binary(other, "div")

    def __rtruediv__(self, other: Any) -> "Tensor":
        return self._reverse(other, "div")

    def __pow__(self, exponent: Any) -> "Tensor":
        return self._binary(exponent, "pow")

    def __rpow__(self, base: Any) -> "Tensor":
        """``theta ** tensor``：rope 的 ``theta`` 是 Python 标量，这里兜住反向幂。"""
        base_arr = _arr(base)
        out = xt.ops.binary("pow", base_arr, self.data)
        return _wrap(_cast(out, self.dtype), self.dtype, self.device)

    def __floordiv__(self, other: Any) -> "Tensor":
        return self._binary(other, "floordiv")

    def __neg__(self) -> "Tensor":
        return _wrap(xt.ops.unary("neg", self.data), self.dtype, self.device)

    def __abs__(self) -> "Tensor":
        return _wrap(xt.ops.unary("abs", self.data), self.dtype, self.device)

    def __matmul__(self, other: "Tensor") -> "Tensor":
        return matmul(self, other)

    def _compare(self, other: Any, op: str) -> "Tensor":
        return _wrap(xt.ops.compare(op, self.data, _arr(other)), bool, self.device)

    def __lt__(self, other: Any) -> "Tensor":
        return self._compare(other, "lt")

    def __le__(self, other: Any) -> "Tensor":
        return self._compare(other, "le")

    def __gt__(self, other: Any) -> "Tensor":
        return self._compare(other, "gt")

    def __ge__(self, other: Any) -> "Tensor":
        return self._compare(other, "ge")

    def __eq__(self, other: Any) -> "Tensor":                # type: ignore[override]
        return self._compare(other, "eq")

    def __ne__(self, other: Any) -> "Tensor":                # type: ignore[override]
        return self._compare(other, "ne")

    def __hash__(self) -> int:                               # pragma: no cover
        return id(self)

    # 归约与逐元素 ---------------------------------------------------------

    def sum(self, dim: Any = None, keepdim: bool = False) -> "Tensor":
        """求和。"""
        return _wrap(xt.ops.reduce("sum", self.data, dim, keepdim), self.dtype, self.device)

    def mean(self, dim: Any = None, keepdim: bool = False) -> "Tensor":
        """平均值。"""
        return _wrap(xt.ops.reduce("mean", self.data, dim, keepdim), self.dtype, self.device)

    def max(self, dim: Any = None) -> Any:
        """最大值；给了 ``dim`` 时返回 ``(values, indices)``。"""
        if dim is None:
            return _wrap(xt.ops.reduce("max", self.data, None, False), self.dtype,
                         self.device)
        values = xt.ops.reduce("max", self.data, dim, False)
        return (_wrap(values, self.dtype, self.device),
                _wrap(xt.ops.argmax(self.data, int(dim)), int64, self.device))

    def min(self, dim: Any = None) -> Any:
        """最小值；给了 ``dim`` 时返回 ``(values, indices)``。"""
        if dim is None:
            return _wrap(xt.ops.reduce("min", self.data, None, False), self.dtype,
                         self.device)
        values = xt.ops.reduce("min", self.data, dim, False)
        return (_wrap(values, self.dtype, self.device),
                _wrap(xt.ops.argmin(self.data, int(dim)), int64, self.device))

    def argmax(self, dim: int | None = None) -> "Tensor":
        """最大值下标。"""
        return _wrap(xt.ops.argmax(self.data, dim), int64, self.device)

    def argmin(self, dim: int | None = None) -> "Tensor":
        """最小值下标。"""
        return _wrap(xt.ops.argmin(self.data, dim), int64, self.device)

    def cumsum(self, dim: int) -> "Tensor":
        """累加。"""
        return _wrap(xt.ops.cumsum(self.data, dim), self.dtype, self.device)

    def softmax(self, dim: int = -1) -> "Tensor":
        """数值稳定的 softmax。"""
        return softmax(self, dim)

    def sigmoid(self) -> "Tensor":
        """logistic。"""
        return sigmoid(self)

    def exp(self) -> "Tensor":
        """指数。"""
        return self._unary("exp")

    def sqrt(self) -> "Tensor":
        """开方。"""
        return self._unary("sqrt")

    def rsqrt(self) -> "Tensor":
        """平方根的倒数。"""
        return self._unary("rsqrt")

    def tanh(self) -> "Tensor":
        """双曲正切。"""
        return self._unary("tanh")

    def cos(self) -> "Tensor":
        """余弦（RoPE 的 cos 表就是它算的）。"""
        return self._unary("cos")

    def sin(self) -> "Tensor":
        """正弦。"""
        return self._unary("sin")

    def abs(self) -> "Tensor":
        """绝对值。"""
        return self._unary("abs")

    def clamp(self, min: Any = None, max: Any = None) -> "Tensor":
        """裁剪区间。"""
        body = self.data
        if min is not None:
            body = xt.ops.binary("max", body, _arr(min))
        if max is not None:
            body = xt.ops.binary("min", body, _arr(max))
        return _wrap(_cast(body, self.dtype), self.dtype, self.device)

    def pow(self, exponent: Any) -> "Tensor":
        """幂。"""
        return self._binary(exponent, "pow")

    def _unary(self, name: str) -> "Tensor":
        """一元运算，dtype 不变。"""
        return _wrap(xt.ops.unary(name, self.data), self.dtype, self.device)

    def log(self) -> "Tensor":
        """自然对数。"""
        return self._unary("log")

    def round(self) -> "Tensor":
        """四舍五入（就近偶数）。"""
        return self._unary("round")

    def floor(self) -> "Tensor":
        """向下取整。"""
        return self._unary("floor")

    def ceil(self) -> "Tensor":
        """向上取整。"""
        return self._unary("ceil")

    def neg(self) -> "Tensor":
        """取负。"""
        return self._unary("neg")

    def amax(self, dim: int | None = None, keepdim: bool = False) -> "Tensor":
        """最大值。"""
        return _wrap(xt.ops.reduce("max", self.data, dim, keepdim), self.dtype, self.device)

    def amin(self, dim: int | None = None, keepdim: bool = False) -> "Tensor":
        """最小值。"""
        return _wrap(xt.ops.reduce("min", self.data, dim, keepdim), self.dtype, self.device)

    def flip(self, dims: Any) -> "Tensor":
        """沿给定维翻转，零拷贝（负步长）。"""
        return _wrap(self.data.flip(dims), self.dtype, self.device)

    def sort(self, dim: int = -1, descending: bool = False
             ) -> tuple["Tensor", "Tensor"]:
        """沿某维排序，返回 ``(值, 下标)``。"""
        values, indices = xt.ops.sort(self.data, dim, descending)
        return (_wrap(values, self.dtype, self.device),
                _wrap(indices, int64, self.device))

    def topk(self, k: int, dim: int = -1, largest: bool = True,
             sorted: bool = True) -> tuple["Tensor", "Tensor"]:
        """方法形式的 :func:`topk`。"""
        return topk(self, k, dim, largest, sorted)

    def tril(self, diagonal: int = 0) -> "Tensor":
        """下三角（其余清零）。"""
        return tril(self, diagonal)

    def triu(self, diagonal: int = 0) -> "Tensor":
        """上三角（其余清零）。"""
        return triu(self, diagonal)

    def sub_(self, other: Any, alpha: Any = 1) -> "Tensor":
        """就地减法。"""
        xt.ops.binary_into("sub", self.data, _arr(other), self.data, alpha=float(alpha))
        return self

    def div_(self, other: Any) -> "Tensor":
        """就地除法。"""
        xt.ops.binary_into("div", self.data, _arr(other), self.data)
        return self

    def new_ones(self, *shape: Any, dtype: Any = None, device: Any = None) -> "Tensor":
        """同样设备上的全 1 张量。"""
        return ones(*shape, dtype=dtype or self.dtype, device=device or self.device)

    def new_tensor(self, value: Any, dtype: Any = None, device: Any = None) -> "Tensor":
        """同设备上的新张量。"""
        return Tensor(value, dtype or self.dtype, device or self.device)

    def double(self) -> "Tensor":
        """转 fp64。"""
        return self.to(double)

    def unfold(self, dim: int, size: int, step: int) -> "Tensor":
        """滑动窗口，窗口维追加在最后（torch 的 ``unfold`` 口径）。

        卷积的三出口都靠它把 ``[K-1+T, C]`` 展开成 ``[T, C, K]``。上一版 numpy 实现
        是 ``sliding_window_view`` 再抽稀、最后**拷贝**一份；现在直接是视图：原维
        步长变成 ``原步长 * step``，窗口维的步长就是原步长。
        """
        return _wrap(self.data.unfold(dim, int(size), int(step)), self.dtype, self.device)

    def repeat_interleave(self, repeats: int, dim: int = 0) -> "Tensor":
        """把每个元素重复 ``repeats`` 次（``[h, ...] -> [h*rep, ...]``）。"""
        axis = dim % self.ndim
        index: list[int] = []
        for position in range(self.shape[axis]):
            index.extend([position] * int(repeats))
        probe = Tensor(index, int64)
        picked = self.index_select(axis, probe)
        return picked.reshape(self.shape[:axis] + (len(index),) + self.shape[axis + 1:])

    def is_contiguous(self) -> bool:
        """是否行主序连续。"""
        return self.data.contiguous

    def mm(self, other: "Tensor") -> "Tensor":
        """2-D 矩阵乘。"""
        return matmul(self, other)

    def bmm(self, other: "Tensor") -> "Tensor":
        """批量矩阵乘。"""
        return matmul(self, other)

    def einsum(self, equation: str, *operands: "Tensor") -> "Tensor":
        """方法形式的 :func:`einsum`。"""
        return einsum(equation, self, *operands)

    def unbind(self, dim: int = 0) -> tuple["Tensor", ...]:
        """沿某维拆成一串张量（都是视图）。"""
        return tuple(_wrap(item, self.dtype, self.device) for item in self.data.unbind(dim))

    def diagonal(self, offset: int = 0, dim1: int = 0, dim2: int = 1) -> "Tensor":
        """取对角，返回**可写视图**（``ops/delta.py`` 依赖这一点）。"""
        return _wrap(self.data.diagonal(offset, dim1, dim2), self.dtype, self.device)

    def prod(self, dim: int | None = None, keepdim: bool = False) -> "Tensor":
        """连乘。"""
        return _wrap(xt.ops.reduce("prod", self.data, dim, keepdim), self.dtype, self.device)

    def maximum(self, other: Any) -> "Tensor":
        """逐元素取大。"""
        return self._binary(other, "max")

    def minimum(self, other: Any) -> "Tensor":
        """逐元素取小。"""
        return self._binary(other, "min")

    def nonzero(self, **kwargs: Any) -> "Tensor":
        """非零元素下标，``[n, ndim]`` int64。"""
        return _wrap(xt.ops.nonzero(self.data), int64, self.device)

    def is_floating_point(self) -> bool:
        """是否浮点。"""
        return self.dtype.floating

    def data_ptr(self) -> int:
        """缓冲区地址。

        模型层拿它做「这个张量是不是那个张量的稠密视图」的判断（``ops/norm.py``），
        与设备内核拿它当入参是同一个用途。设备上的地址从存储算，**不走**
        ``xt.Array.ptr``：那个属性只对宿主视图成立，它的存在就是为了让宿主内核
        在设备地址上亮红。
        """
        if _devstore.is_device(self.data):
            return self.data.storage.ptr + self.data.offset
        return self.data.ptr

    def addcmul_(self, tensor1: Any, tensor2: Any, value: Any = 1) -> "Tensor":
        """就地 ``self += value * t1 * t2``。"""
        product = xt.ops.binary("mul", _arr(value), _arr(tensor1))
        product = xt.ops.binary("mul", product, _arr(tensor2))
        xt.ops.binary_into("add", self.data, product, self.data)
        return self

    def index_add_(self, dim: int, index: "Tensor", source: "Tensor") -> "Tensor":
        """就地按 ``index`` 累加。"""
        xt.ops.index_add_into(self.data, dim, _arr(index).astype(int64), _arr(source))
        return self

    def index_copy_(self, dim: int, index: "Tensor", source: "Tensor") -> "Tensor":
        """就地按 ``index`` 覆盖。"""
        xt.ops.index_copy_into(self.data, dim, _arr(index).astype(int64), _arr(source))
        return self

    def masked_fill_(self, mask: Any, value: Any) -> "Tensor":
        """就地把 ``mask`` 处填成 ``value``（掩码同样按 ``xt`` 的规则广播）。"""
        xt.ops.masked_fill_into(self.data, _arr(mask).astype(bool), value)
        return self

    def clamp_(self, min: Any = None, max: Any = None) -> "Tensor":
        """就地裁剪。"""
        xt.ops.clamp_into(self.data, self.data, min, max)
        return self

    def clamp_min(self, min: Any) -> "Tensor":
        """下限裁剪（函数形式）。"""
        return self._binary(min, "max")

    def clamp_min_(self, min: Any) -> "Tensor":
        """就地下限裁剪。"""
        xt.ops.clamp_into(self.data, self.data, min, None)
        return self

    def neg_(self) -> "Tensor":
        """就取负。"""
        xt.ops.unary_into("neg", self.data, self.data)
        return self

    # 便捷构造 -------------------------------------------------------------

    def new_empty(self, shape: Sequence[int], dtype_: Any = None) -> "Tensor":
        """新分配（未初始化）。"""
        return empty(shape, dtype=dtype_ or self.dtype, device=self.device)

    def new_zeros(self, shape: Sequence[int], dtype_: Any = None) -> "Tensor":
        """新分配并清零。"""
        return zeros(shape, dtype=dtype_ or self.dtype, device=self.device)

    def new_full(self, shape: Sequence[int], value: Any, dtype_: Any = None) -> "Tensor":
        """新分配并填值。"""
        return full(shape, value, dtype=dtype_ or self.dtype, device=self.device)

    def to_tensor_list(self) -> list["Tensor"]:
        """沿第 0 维拆成若干张量（内部辅助）。"""
        return [self[i] for i in range(self.shape[0])]


# ---------------------------------------------------------------------------
# 辅助函数
# ---------------------------------------------------------------------------


def _cast(arr: xt.Array, target: dtype) -> xt.Array:
    """按 dtype 转换数组；bf16 由存储本身负责舍入。

    Args:
        arr: 输入数组。
        target: 目标 dtype。

    Returns:
        转换后的数组（类型相同则原样返回）。设备上的转换走主机往返，见
        :func:`cxrt.dev.cast`：设备侧的类型转换内核还没写。
    """
    if arr.dtype == target:
        return arr
    if _devstore.is_device(arr):
        return _devstore.cast(arr, target)
    return arr.astype(target)


def _hosted(arr: xt.Array) -> xt.Array:
    """把数组搬到宿主，供 ``item`` / ``tolist`` / ``numpy`` 这类只读出口使用。

    Args:
        arr: 输入数组。

    Returns:
        宿主上的数组；本来就在宿主上的原样返回。设备上的走 D2H，记账在
        ``dev.stats()["bridges"]`` 里。
    """
    return (arr if not _devstore.is_device(arr)
            else (_devstore.to_host(arr) if arr.contiguous
                  else _devstore.to_host_span(arr)))


def _move(arr: xt.Array, target: device) -> xt.Array:
    """按设备标记移动数组。

    Args:
        arr: 输入数组。
        target: 目标设备标签。

    Returns:
        目标设备上的数组描述：``cpu``↔``cuda`` 是真拷贝，同一侧只换标签（宿主内存
        不会因为标签变了就被搬一次）。
    """
    src_cuda = _devstore.is_device(arr)
    dst_cuda = "cuda" in str(target)
    if src_cuda == dst_cuda:
        return arr.to_device(str(target))
    if not _devstore.enabled():
        # 开关关着时设备只是标签：保持这一层之前的行为，免得现有调用点因为一次
        # ``x.cuda()`` 就去要驱动。
        return arr.to_device(str(target))
    if dst_cuda:
        return _devstore.to_device(_hosted(arr).astype(arr.dtype), str(target))
    return _hosted(arr)


def _copy_arr(arr: xt.Array) -> xt.Array:
    """返回一份彼此不共享存储的副本。

    Args:
        arr: 输入数组。

    Returns:
        新数组。设备上的副本走 D2H → 宿主稠密拷贝 → H2D：设备侧的 strided 拷贝内核
        还没写，而 ``contiguous()`` 的入参经常是带步长甚至零步长（``expand``）的视图。
        这笔往返记在 ``dev.stats()`` 里。
    """
    if not _devstore.is_device(arr):
        return arr.copy()
    tag = getattr(arr.storage, "device", _devstore.DEFAULT_TAG)
    host = _devstore.to_host(arr) if arr.contiguous else _devstore.to_host_span(arr)
    return _devstore.to_device(host.astype(arr.dtype), tag)


def _make(value: Any) -> xt.Array:
    """把输入变成 ``xt.Array``。

    Args:
        value: ``Array`` / 标量 / 序列 / numpy 数组。

    Returns:
        新数组（标量与序列会分配并填入）。

    Raises:
        TypeError: 不支持的类型。
    """
    if isinstance(value, xt.Array):
        return value
    # ``bool`` 在本模块底部被 dtype 短名遮蔽，这里必须走 builtins。
    if isinstance(value, (list, tuple, int, float, _builtins.bool)):
        return xt.as_array(value)
    interface = getattr(value, "__array_interface__", None)
    if interface is not None:                                # numpy 数组：懒桥接
        import numpy as np

        dense = np.ascontiguousarray(value)
        out = xt.Array.empty(dense.shape, xt.BY_NAME[str(dense.dtype)])
        out.storage.mem[: dense.nbytes] = memoryview(dense.tobytes())
        return out
    raise TypeError(f"cannot build a Tensor from {type(value)!r}")


def _arr(value: Any) -> xt.Array:
    """把 ``Tensor`` / 标量 / 序列统一成 ``xt.Array``（``Tensor`` 取底层数组）。"""
    if isinstance(value, Tensor):
        return value.data
    return _make(value)


def _key(key: Any) -> Any:
    """把索引里的 ``Tensor`` 换成数组，其余原样。"""
    if isinstance(key, Tensor):
        return key.data
    if isinstance(key, tuple):
        return tuple(item.data if isinstance(item, Tensor) else item for item in key)
    return key


def _shape_tuple(shape: Any) -> tuple[int, ...]:
    """把 ``reshape(2, 3)`` / ``reshape((2, 3))`` / ``reshape([2, 3])`` 归一。"""
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        return tuple(int(v) for v in shape[0])
    return tuple(int(v) for v in shape)


def _dev(dev: Any) -> device:
    """归一 ``device=`` 参数。"""
    if dev is None:
        return _default_device
    return dev if isinstance(dev, device) else device(dev)


def _norm_dtype(dtype_: Any, default: dtype = float32) -> dtype:
    """归一 ``dtype=`` 参数，允许传字符串。"""
    if dtype_ is None:
        return default
    if isinstance(dtype_, dtype):
        return dtype_
    if isinstance(dtype_, str):
        return DTYPES[dtype_]
    raise TypeError(f"unsupported dtype {dtype_!r}")


def _alloc(shape: tuple[int, ...], d: dtype, dev: device) -> xt.Array:
    """按设备建数组：``COFFIN_TT_DEV=1`` 且要求 ``cuda`` 时落到真显存。

    Args:
        shape: 形状。
        d: 存储类型。
        dev: 目标设备（标签）。

    Returns:
        ``xt.Array``。宿主设备或开关关闭时是宿主数组，与这一层之前的语义一致。

    Raises:
        RtError: 设备存储打开但驱动不可用、或显存不足。这里的失败必须冒出来：一个
            要显存却静默拿到宿主内存的张量，会让后面的内核读到野指针。
    """
    if _devstore.enabled() and "cuda" in str(dev):
        return _devstore.zeros(shape, d, _devstore.DEFAULT_TAG)
    return xt.Array.zeros(shape, d)


def _fill_on(arr: xt.Array, value: float) -> None:
    """把一个数组填成常量，设备上的走 ``dev.fill``。

    Args:
        arr: 目标数组。
        value: 填充值。

    Returns:
        无。设备上走主机往返，记账在 ``dev.stats()`` 里；宿主上直接写字节。
    """
    if _devstore.is_device(arr):
        _devstore.fill(arr, float(value))
        return
    arr.fill(float(value))


# ---------------------------------------------------------------------------
# 容器与常量
# ---------------------------------------------------------------------------


def zeros(*shape: Any, dtype: Any = None, device: Any = None, **kwargs: Any) -> Tensor:
    """全零张量。"""
    d = _norm_dtype(dtype, float32)
    if len(shape) == 1 and not isinstance(shape[0], (tuple, list)):
        shape_t = (int(shape[0]),)
    else:
        shape_t = _shape_tuple(shape)
    return _wrap(_alloc(shape_t, d, _dev(device)), d, _dev(device))


def ones(*shape: Any, dtype: Any = None, device: Any = None, **kwargs: Any) -> Tensor:
    """全一张量。"""
    d = _norm_dtype(dtype, float32)
    shape_t = (int(shape[0]),) if len(shape) == 1 and not isinstance(shape[0], (tuple, list)) \
        else _shape_tuple(shape)
    dev = _dev(device)
    body = _alloc(shape_t, d, dev)
    _fill_on(body, 1.0)
    return _wrap(body, d, dev)


def empty(*shape: Any, dtype: Any = None, device: Any = None, **kwargs: Any) -> Tensor:
    """未初始化张量（``xt`` 的分配总是清零，避免出现脏值）。"""
    d = _norm_dtype(dtype, float32)
    shape_t = (int(shape[0]),) if len(shape) == 1 and not isinstance(shape[0], (tuple, list)) \
        else _shape_tuple(shape)
    return _wrap(_alloc(shape_t, d, _dev(device)), d, _dev(device))


def full(shape: Any, value: Any, dtype: Any = None, device: Any = None,
         **kwargs: Any) -> Tensor:
    """填值张量。"""
    d = _norm_dtype(dtype, float32)
    shape_t = _shape_tuple((shape,))
    dev = _dev(device)
    body = _alloc(shape_t, d, dev)
    _fill_on(body, float(value))
    return _wrap(body, d, dev)


def zeros_like(other: Tensor, dtype: Any = None, device: Any = None, **kwargs: Any) -> Tensor:
    """同形状全零。"""
    return zeros(other.shape, dtype=_norm_dtype(dtype, other.dtype), device=device or other.device)


def ones_like(other: Tensor, dtype: Any = None, device: Any = None, **kwargs: Any) -> Tensor:
    """同形状全一。"""
    return ones(other.shape, dtype=_norm_dtype(dtype, other.dtype), device=device or other.device)


def empty_like(other: Tensor, dtype: Any = None, device: Any = None, **kwargs: Any) -> Tensor:
    """同形状未初始化。"""
    return empty(other.shape, dtype=_norm_dtype(dtype, other.dtype), device=device or other.device)


def full_like(other: Tensor, value: Any, dtype: Any = None, device: Any = None,
              **kwargs: Any) -> Tensor:
    """同形状填值。"""
    return full(other.shape, value, dtype=_norm_dtype(dtype, other.dtype),
                device=device or other.device)


def arange(start: Any, end: Any = None, step: Any = 1, dtype: Any = None,
           device: Any = None, **kwargs: Any) -> Tensor:
    """等差数列。"""
    d = _norm_dtype(dtype, int64)
    if end is None:
        start, end = 0, start
    out = xt.Array.arange(float(start), float(end), float(step), d)
    return _wrap(out, d, _dev(device))


def linspace(start: Any, end: Any, steps: int, dtype: Any = None,
             device: Any = None, **kwargs: Any) -> Tensor:
    """等分点。"""
    d = _norm_dtype(dtype, float32)
    count = int(steps)
    out = xt.Array.empty((count,), d)
    if count == 1:
        out.fill(float(start))
    else:
        delta = (float(end) - float(start)) / (count - 1)
        for i in range(count):
            d.write(out.mem, i * d.itemsize, float(start) + delta * i)
    return _wrap(out, d, _dev(device))


def as_strided(input: Tensor, size: Sequence[int], stride: Sequence[int],
                storage_offset: int = 0) -> Tensor:
    """按显式形状/步长在**同一块存储**上取视图（``torch.as_strided`` 的等价）。

    Args:
        input: 源张量。
        size: 各维长度。
        stride: 各维步长，单位是元素，允许 0 与负值。
        storage_offset: 视图起点相对 ``input`` 起点的元素偏移。

    Returns:
        与 ``input`` 共享存储的新张量。
    """
    base = input.data
    body = xt.Array(base.storage, tuple(int(s) for s in size),
                    tuple(int(s) for s in stride), base.dtype,
                    offset=base.offset + int(storage_offset) * base.dtype.itemsize)
    return _wrap(body, base.dtype, input.device)


def bincount(input: Tensor, weights: Tensor | None = None, minlength: int = 0) -> Tensor:
    """统计非负整数出现次数（``torch.bincount`` 的等价）。

    Args:
        input: 1-D 非负整数张量。
        weights: 可选的同形权重；给了就按权重累加（结果为 fp32）。
        minlength: 输出至少多长。

    Returns:
        ``[max(minlength, max(input)+1)]`` 的计数张量；有 ``weights`` 时是 fp32。
    """
    values = [int(v) for v in input.reshape(-1).tolist()]
    top = max(values) + 1 if values else 0
    count = max(int(minlength), top)
    d = float32 if weights is not None else int64
    out = xt.Array.empty((count,), d)
    acc = [0.0] * count
    if weights is None:
        for v in values:
            acc[v] += 1.0
    else:
        for v, w in zip(values, weights.reshape(-1).tolist()):
            acc[v] += float(w)
    for i, value in enumerate(acc):
        d.write(out.mem, i * d.itemsize, value)
    return _wrap(out, d, input.device)


def tensor(data: Any, dtype: Any = None, device: Any = None, **kwargs: Any) -> Tensor:
    """由数据建张量（拷贝）。"""
    src = _arr(data)
    return _wrap(_cast(src.copy(), _norm_dtype(dtype, src.dtype)), _norm_dtype(dtype, src.dtype),
                 _dev(device))


def as_tensor(data: Any, dtype: Any = None, device: Any = None, **kwargs: Any) -> Tensor:
    """由数据建张量（尽量不拷贝）。"""
    if isinstance(data, Tensor):
        return data.to(dtype) if dtype is not None else data
    src = _arr(data)
    d = _norm_dtype(dtype, src.dtype)
    return _wrap(_cast(src, d), d, _dev(device))


def from_numpy(arr: Any) -> Tensor:
    """包装 numpy 数组（拷贝一次；只有调用方本来就在用 numpy 时才会走到这里）。"""
    built = _make(arr)
    return _wrap(built, built.dtype, _default_device)


def frombuffer(buf: Any, dtype: Any = None, count: int = -1, offset: int = 0) -> Tensor:
    """由字节缓冲建一维张量。"""
    d = _norm_dtype(dtype, float32)
    raw = memoryview(buf)[offset:]
    slots = len(raw) // d.itemsize if count < 0 else int(count)
    out = xt.Array.empty((slots,), d)
    out.storage.mem[: slots * d.itemsize] = raw[: slots * d.itemsize]
    return _wrap(out, d, _default_device)


def is_tensor(value: Any) -> bool:
    """是否 :class:`Tensor`。"""
    return isinstance(value, Tensor)


def cat(items: Iterable[Tensor], dim: int = 0) -> Tensor:
    """拼接。"""
    seq = list(items)
    return _wrap(xt.ops.concat([_arr(x) for x in seq], dim), seq[0].dtype, seq[0].device)


concat = cat


def stack(items: Iterable[Tensor], dim: int = 0) -> Tensor:
    """堆叠。"""
    seq = list(items)
    return _wrap(xt.ops.stack([_arr(x) for x in seq], dim), seq[0].dtype, seq[0].device)


def split(value: Tensor, sizes: int | Sequence[int], dim: int = 0) -> tuple[Tensor, ...]:
    """按份数或按每份长度切分。"""
    total = value.shape[dim]
    if isinstance(sizes, int):
        parts = [sizes] * (total // sizes)
        if total % sizes:
            parts.append(total % sizes)
    else:
        parts = [int(s) for s in sizes]
    out: list[Tensor] = []
    offset = 0
    for size in parts:
        out.append(_wrap(value.data.narrow(dim, offset, int(size)), value.dtype, value.device))
        offset += int(size)
    return tuple(out)


def chunk(value: Tensor, parts: int, dim: int = 0) -> tuple[Tensor, ...]:
    """尽量均分成 ``parts`` 份。"""
    total = value.shape[dim]
    size = math.ceil(total / parts)
    return split(value, size, dim)


def where(condition: Any, a: Any = None, b: Any = None) -> Tensor:
    """三参选择，或单参 ``nonzero``。"""
    if a is None and b is None:
        return nonzero(condition)
    ref = a if isinstance(a, Tensor) else (b if isinstance(b, Tensor) else None)
    out = xt.ops.where(_arr(condition).astype(bool), _arr(a), _arr(b))
    d = ref.dtype if ref is not None else out.dtype
    return _wrap(_cast(out, d), d, ref.device if ref is not None else _default_device)


def nonzero(value: Any, as_tuple: bool = False) -> Any:
    """非零下标。"""
    flat = _arr(value)
    dev = value.device if isinstance(value, Tensor) else _default_device
    table = xt.ops.nonzero(flat)
    if as_tuple:
        columns = table.shape[0]
        return tuple(_wrap(table.narrow(0, i, 1).reshape(-1), int64, dev)
                     for i in range(columns))
    if table.numel == 0:
        return zeros((0, 0), dtype=int64, device=dev)
    return _wrap(table, int64, dev)


def cumsum(value: Tensor, dim: int) -> Tensor:
    """累加。"""
    return value.cumsum(dim)


def baddbmm(input: Tensor, batch1: Tensor, batch2: Tensor, *, beta: float = 1.0,
            alpha: float = 1.0) -> Tensor:
    """``beta * input + alpha * batch1 @ batch2``（逐批）。"""
    body = xt.ops.baddbmm(_arr(input), _arr(batch1), _arr(batch2), beta=beta, alpha=alpha)
    return _wrap(_cast(body, input.dtype), input.dtype, input.device)


def maximum(a: Any, b: Any) -> Tensor:
    """逐元素取大。"""
    ta = a if isinstance(a, Tensor) else Tensor(a)
    tb = b if isinstance(b, Tensor) else Tensor(b)
    d = promote_types(ta.dtype, tb.dtype)
    return _wrap(_cast(xt.ops.binary("max", ta.data, tb.data), d), d, ta.device)


def minimum(a: Any, b: Any) -> Tensor:
    """逐元素取小。"""
    ta = a if isinstance(a, Tensor) else Tensor(a)
    tb = b if isinstance(b, Tensor) else Tensor(b)
    d = promote_types(ta.dtype, tb.dtype)
    return _wrap(_cast(xt.ops.binary("min", ta.data, tb.data), d), d, ta.device)


def matmul_nk(a: Tensor, b: Tensor, scale: Tensor | None = None) -> Tensor:
    """nk 布局的点积乘：``out = a @ (b * scale[:, None])^T``。

    与 ``matmul(a, b.T)`` 数值等价，但 ``b`` 在 nk 布局（``[n, k]``、K 连续）时不取
    转置视图，内层是一次连续的 SIMD 点积；``b`` 是 int8 且给了 ``scale`` 时标尺在
    点积之后乘一次，也就是把反量化折进 GEMM——W8A16 的权重不必先膨胀成 bf16。

    Args:
        a: ``[m, k]`` 或 ``[k]``。
        b: ``[n, k]``，int8 / bf16 / f32。
        scale: ``[n]`` f32 每行标尺，或 ``None``。

    Returns:
        ``[m, n]``（``a`` 1-D 时 ``[n]``）。
    """
    arr = xt.ops.matmul_nk(_arr(a), _arr(b), None if scale is None else _arr(scale))
    return _wrap(arr, arr.dtype, a.device if isinstance(a, Tensor) else _default_device)


def matmul(a: Tensor, b: Tensor) -> Tensor:
    """矩阵乘（支持 >=3 维的批）。"""
    d = _promote(a.dtype, b.dtype)
    return _wrap(_cast(xt.ops.matmul(_arr(a), _arr(b)), d), d, a.device)


def bmm(a: Tensor, b: Tensor) -> Tensor:
    """批量矩阵乘（三维）。"""
    return matmul(a, b)


def softmax(value: Tensor, dim: int = -1) -> Tensor:
    """数值稳定的 softmax（fp32 里算，bf16 进 bf16 出）。"""
    out = xt.ops.softmax(value.data, dim)
    return _wrap(_cast(out, value.dtype), value.dtype, value.device)


def sigmoid(value: Tensor) -> Tensor:
    """logistic。"""
    return value._unary("sigmoid")


def exp(value: Tensor) -> Tensor:
    """指数。"""
    return value._unary("exp")


def rsqrt(value: Tensor) -> Tensor:
    """平方根的倒数。"""
    return value._unary("rsqrt")


def sqrt(value: Tensor) -> Tensor:
    """开方。"""
    return value._unary("sqrt")


def cos(value: Tensor) -> Tensor:
    """余弦。"""
    return value._unary("cos")


def sin(value: Tensor) -> Tensor:
    """正弦。"""
    return value._unary("sin")


def sum(value: Tensor, dim: Any = None, keepdim: bool = False) -> Tensor:
    """求和。"""
    return value.sum(dim, keepdim)


def max(value: Tensor, dim: Any = None) -> Any:
    """最大值。"""
    return value.max(dim)


def min(value: Tensor, dim: Any = None) -> Any:
    """最小值。"""
    return value.min(dim)


def argmax(value: Tensor, dim: int | None = None) -> Tensor:
    """最大值下标。"""
    return value.argmax(dim)


def isfinite(value: Tensor) -> Tensor:
    """有限性判断。"""
    return _wrap(xt.ops.isfinite(value.data), bool, value.device)


def isnan(value: Tensor) -> Tensor:
    """NaN 判断。"""
    return _wrap(xt.ops.isnan(value.data), bool, value.device)


def allclose(a: Tensor, b: Tensor, rtol: float = 1e-5, atol: float = 1e-8) -> bool:
    """接近判定（``torch.allclose`` 的接口）。

    Args:
        a: 左侧张量。
        b: 右侧张量。
        rtol: 相对误差。
        atol: 绝对误差。

    Returns:
        是否逐元素满足 ``|a - b| <= atol + rtol * |b|``。
    """
    left = _arr(a).astype(double).reshape(-1)._flat_values()
    right = _arr(b)
    if right.shape != _arr(a).shape:
        return False
    right_values = right.astype(double).reshape(-1)._flat_values()
    # ``all`` / ``abs`` 在本模块被同名算子遮蔽，这里必须走 builtins。
    return _builtins.all(_builtins.abs(x - y) <= atol + rtol * _builtins.abs(y)
                         for x, y in zip(left, right_values))


def equal(a: Tensor, b: Tensor) -> bool:
    """逐元素相等。"""
    if _arr(a).shape != _arr(b).shape:
        return False
    return _arr(a).reshape(-1)._flat_values() == _arr(b).reshape(-1)._flat_values()


# ---------------------------------------------------------------------------
# 上下文管理（推理链里只用来关梯度）
# ---------------------------------------------------------------------------


class _NoGrad:
    """``no_grad`` / ``inference_mode`` 的空实现：本壳没有梯度。"""

    def __enter__(self) -> "_NoGrad":
        return self

    def __exit__(self, *exc: Any) -> None:
        return None

    def __call__(self, fn: Any) -> Any:
        """当装饰器用。"""
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            with self:
                return fn(*args, **kwargs)
        return wrapped


no_grad = _NoGrad
inference_mode = _NoGrad
enable_grad = _NoGrad


class profiler:
    """``torch.profiler`` 的壳。"""

    @staticmethod
    def profile(*args: Any, **kwargs: Any) -> _NoGrad:
        """无操作地进入。"""
        return _NoGrad()


class _Stream:
    """``torch.cuda.Stream`` 的等价。

    本壳的流就是 ``cudart`` 的默认流（句柄 ``0``）：链路里没有任何别的东西在建流，
    所以「当前流」= 默认流，与 :mod:`cxrt.dev` 的拷贝、corex 后端启动内核用的是同
    一条队列。缺了 ``cuda_stream`` 这个属性，``backends/corex._stream()`` 会按
    「torch 在场」的分支去读它然后 ``AttributeError``——所以它是这个类的第一个字段。
    """

    #: 底层流句柄。默认流是 0，与 ``cudart`` 的默认流一致。
    cuda_stream = 0

    def synchronize(self) -> None:
        """等设备把这条流上的工作做完。"""
        rt = _driver()
        if rt is not None:
            rt.device_sync()

    def wait_event(self, event: Any) -> None:
        """不排队：所有工作都在同一条流上，天然有序。"""
        del event
        return None

    def wait_stream(self, stream: Any) -> None:
        """同上。"""
        del stream
        return None

    def record_event(self, event: Any = None) -> Any:
        """记一个事件（返回传入的那个或新的 ``Event``）。"""
        return event if event is not None else Event()


class Event:
    """``torch.cuda.Event`` 的占位：计时恒为 0。"""

    def __init__(self, enable_timing: bool = False, blocking: bool = False,
                 interprocess: bool = False) -> None:
        self.enable_timing = _builtins.bool(enable_timing)
        self.blocking = _builtins.bool(blocking)
        self.interprocess = _builtins.bool(interprocess)
        self._recorded = False

    def record(self, stream: Any = None) -> None:
        """记一次（空操作）。"""
        del stream
        self._recorded = True

    def synchronize(self) -> None:
        """空操作。"""
        return None

    def wait(self, stream: Any = None) -> None:
        """空操作。"""
        del stream
        return None

    def query(self) -> bool:
        """恒为「已完成」。"""
        return True

    def elapsed_time(self, end_event: Any) -> float:
        """两事件间隔：本壳不记账，恒 0.0。"""
        del end_event
        return 0.0


class _DeviceProps:
    """``torch.cuda.get_device_properties`` 的返回物：只有日志与 ``Caps`` 会用它。"""

    def __init__(self, name: str = "cxrt-tt", total_memory: int = 0, index: int = 0) -> None:
        self.name = name
        self.total_memory = total_memory
        self.index = index
        self.major = 0
        self.minor = 0
        self.multi_processor_count = 0
        self.max_threads_per_multi_processor = 0

    def __repr__(self) -> str:
        return f"_DeviceProps(name={self.name!r}, total_memory={self.total_memory})"


class _DeviceCtx:
    """``torch.cuda.device(i)`` 的上下文：进的时候真的切设备，出的时候切回去。"""

    def __init__(self, index: Any = None) -> None:
        self.index = index
        self._previous: int | None = None

    def __enter__(self) -> "_DeviceCtx":
        rt = _driver()
        if rt is not None and self.index is not None:
            try:
                self._previous = int(rt.current_device())
                rt.set_device(int(self.index))
            except Exception:                          # pragma: no cover - 驱动故障
                self._previous = None
        return self

    def __exit__(self, *exc: Any) -> None:
        rt = _driver()
        if rt is not None and self._previous is not None:
            try:
                rt.set_device(self._previous)
            except Exception:                          # pragma: no cover - 驱动故障
                pass
        self._previous = None
        return None


class _NoGraph:
    """``torch.cuda.graph`` 的占位：进入即报错（本壳不捕获图）。"""

    def __enter__(self) -> "_NoGraph":
        raise RuntimeError("cxrt.tt 没有 CUDA graph 捕获；caps.graph 恒为 False，"
                           "调用方不应走到这里")

    def __exit__(self, *exc: Any) -> None:
        return None

    def __call__(self, fn: Any) -> Any:
        """当装饰器用。"""
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            with self:
                return fn(*args, **kwargs)
        return wrapped


class cuda:
    """``torch.cuda`` 的等价：**真的去问驱动**，不再谎报「没有卡」。

    这一层以前恒返回 ``False``/``0``/``"cxrt-tt"``，因为「张量只在宿主上」是真的。
    从 :mod:`cxrt.dev` 打开设备存储之后，链路上确实有设备、也确实有卡，再谎报会让
    ``backends/corex.probe()`` 永远选不到那张卡（而它正是唯一能在无 torch 进程里用
    这张卡的后端）。所以这里改成向 :class:`cxrt.driver.Cudart` 要事实：装载失败（没
    有驱动的主机）仍然安静地报「没有卡」。
    """

    @staticmethod
    def is_available() -> bool:
        """本机有没有可见的 CoreX 设备。

        Returns:
            有设备为真。判据是 ``cudart`` 报的设备数，不是「有没有 torch」。
        """
        rt = _driver()
        if rt is None:
            return False
        try:
            return int(rt.device_count()) > 0
        except Exception:                              # pragma: no cover - 驱动故障
            return False

    @staticmethod
    def synchronize() -> None:
        """等整台设备上的工作做完。"""
        rt = _driver()
        if rt is not None:
            rt.device_sync()

    @staticmethod
    def current_device() -> int:
        """当前设备号。"""
        rt = _driver()
        try:
            return int(rt.current_device()) if rt is not None else 0
        except Exception:                              # pragma: no cover - 驱动故障
            return 0

    @staticmethod
    def device_count() -> int:
        """可见设备数。"""
        rt = _driver()
        try:
            return int(rt.device_count()) if rt is not None else 0
        except Exception:                              # pragma: no cover - 驱动故障
            return 0

    @staticmethod
    def memory_allocated() -> int:
        """已分配字节数：本壳不记账，恒 0。"""
        return 0

    @staticmethod
    def empty_cache() -> None:
        """把池里的空闲块还给驱动。"""
        if _devstore._RUNTIME is not None:
            _devstore._RUNTIME.alloc.trim()            # noqa: SLF001 - 同包内部件

    @staticmethod
    def current_stream(device: Any = None) -> "_Stream":
        """当前流：默认流（句柄 0），与 ``cxrt.dev`` 的拷贝同一条队列。"""
        del device
        return _Stream()

    @staticmethod
    def default_stream(device: Any = None) -> "_Stream":
        """默认流。"""
        del device
        return _Stream()

    @staticmethod
    def get_device_name(device: Any = None) -> str:
        """设备名（驱动报的那个，例如 ``Iluvatar BI-V100``）。

        Args:
            device: 设备号，``None`` 取当前设备。

        Returns:
            设备名字串；没有驱动时回退到 ``"cxrt-tt"``。
        """
        rt = _driver()
        if rt is None:
            return "cxrt-tt"
        try:
            if device is not None:
                rt.set_device(int(device))
            return str(rt.device_name())
        except Exception:                              # pragma: no cover - 驱动故障
            return "cxrt-tt"

    @staticmethod
    def get_device_properties(device: Any = None) -> "_DeviceProps":
        """设备属性：只问名字，不问显存。

        Note:
            **不查** ``cudaMemGetInfo``：这一个调用在天数驱动上偶发阻塞（实测过一次，
            进程卡死在 ``mem_info`` 里，导入链就停在 ``corex._arch()``）。这条路径在
            ``import models.qwen35`` 期间就会被问到，所以它必须是纯名字查询。容量留给
            需要的人自己测（:func:`cxrt.driver.Cudart.mem_info`），这里报 0。
        """
        rt = _driver()
        if rt is None:
            return _DeviceProps()
        index = 0 if device is None else int(device)
        try:
            rt.set_device(index)
            name = str(rt.device_name())
        except Exception:                              # pragma: no cover - 驱动故障
            name = "cxrt-tt"
        return _DeviceProps(name=name, total_memory=0, index=index)

    @staticmethod
    def get_device_capability(device: Any = None) -> tuple[int, int]:
        """算力档：CoreX 不按 NVIDIA 的 major/minor 报，这里恒 ``(0, 0)``。"""
        del device
        return (0, 0)

    @staticmethod
    def device(device: Any = None) -> "_DeviceCtx":
        """``with torch.cuda.device(i):`` 的等价：进上下文时真的 ``set_device``。"""
        return _DeviceCtx(device)

    @staticmethod
    def graph(*args: Any, **kwargs: Any) -> "_NoGraph":
        """``torch.cuda.graph``：本壳不捕获图，进入即报错。"""
        del args, kwargs
        return _NoGraph()


class cpu:
    """``torch.cpu`` 的壳。"""

    @staticmethod
    def is_available() -> bool:
        """CPU 一直在。"""
        return True

    @staticmethod
    def synchronize() -> None:
        """无操作。"""
        return None

    @staticmethod
    def current_device() -> str:
        """当前设备名。"""
        return "cpu"


class _Rng:
    """xorshift64* 加 Box-Muller。够用于初始化与随机探测，不追求统计学质量。"""

    __slots__ = ("_state", "_spare")

    def __init__(self, seed: int | None = None) -> None:
        self._state = (seed if seed is not None else 0x2545F4914F6CDD1D) & 0xFFFF_FFFF_FFFF_FFFF
        if self._state == 0:
            self._state = 0x9E3779B97F4A7C15
        self._spare: float | None = None

    def next_u64(self) -> int:
        """推进一次状态。"""
        x = self._state
        x ^= (x >> 12) & 0xFFFF_FFFF_FFFF_FFFF
        x ^= (x << 25) & 0xFFFF_FFFF_FFFF_FFFF
        x ^= (x >> 27) & 0xFFFF_FFFF_FFFF_FFFF
        self._state = x
        return (x * 0x2545F4914F6CDD1D) & 0xFFFF_FFFF_FFFF_FFFF

    def random(self) -> float:
        """[0,1)。"""
        return (self.next_u64() >> 11) / float(1 << 53)

    def normal(self) -> float:
        """标准正态（Box-Muller）。"""
        if self._spare is not None:
            value, self._spare = self._spare, None
            return value
        u1 = _builtins.max(self.random(), 1e-12)
        u2 = self.random()
        radius = math.sqrt(-2.0 * math.log(u1))
        self._spare = radius * math.sin(2.0 * math.pi * u2)
        return radius * math.cos(2.0 * math.pi * u2)


_rng = _Rng()
_rng_seed = 0x2545F4914F6CDD1D


def manual_seed(seed: int) -> None:
    """设置随机种子（派生 ``randn`` / ``rand`` 用）。"""
    global _rng, _rng_seed
    _rng_seed = int(seed)
    _rng = _Rng(int(seed))


def randn(*shape: Any, dtype: Any = None, device: Any = None, **kwargs: Any) -> Tensor:
    """标准正态。"""
    d = _norm_dtype(dtype, float32)
    shape_t = _shape_tuple(shape)
    out = xt.Array.empty(shape_t, d)
    total = out.numel
    for i in range(total):
        d.write(out.mem, i * d.itemsize, _rng.normal())
    return _wrap(out, d, _dev(device))


def rand(*shape: Any, dtype: Any = None, device: Any = None, **kwargs: Any) -> Tensor:
    """[0,1) 均匀。"""
    d = _norm_dtype(dtype, float32)
    shape_t = _shape_tuple(shape)
    out = xt.Array.empty(shape_t, d)
    for i in range(out.numel):
        d.write(out.mem, i * d.itemsize, _rng.random())
    return _wrap(out, d, _dev(device))


#: 壳的版本号。下游有拿它做分支的代码，给一个明确的字串比留空更安全。
__version__ = "2.6.0+cxrt"


class version:
    """``torch.version`` 的壳：全是 ``None``，表示「不是 CUDA 构建、也不是 ROCm」。"""

    cuda = None
    hip = None
    miopen = None
    cudnn = None
    nccl = None


#: ``torch.Size`` 就是 tuple；模型里会 ``torch.Size([2, 3])``。
Size = tuple


class autograd:
    """``torch.autograd`` 的壳：没有梯度。"""

    @staticmethod
    def no_grad() -> _NoGrad:
        """无梯度上下文。"""
        return _NoGrad()

    @staticmethod
    def set_grad_enabled(mode: bool) -> _NoGrad:    # noqa: D401 - 语义同上下文
        """无梯度上下文。"""
        return _NoGrad()

    @staticmethod
    def backward(*args: Any, **kwargs: Any) -> None:
        """无操作。"""
        return None


class jit:
    """``torch.jit`` 的壳：装饰器原样返回被装饰对象。"""

    @staticmethod
    def script(obj: Any = None, **kwargs: Any) -> Any:
        """直接返回原对象。"""
        return obj

    @staticmethod
    def ignore(*args: Any, **kwargs: Any) -> Any:
        """当装饰器用。"""
        if args and callable(args[0]):
            return args[0]

        def _wrap(fn: Any) -> Any:
            return fn
        return _wrap

    @staticmethod
    def is_scripting() -> bool:
        """恒假。"""
        return False


class amp:
    """``torch.amp`` 的壳。"""

    @staticmethod
    def autocast(*args: Any, **kwargs: Any) -> _NoGrad:
        """无操作地进入。"""
        return _NoGrad()

    class GradScaler:
        """空的梯度缩放器。"""

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        def scale(self, value: Any) -> Any:
            return value


def set_grad_enabled(mode: bool) -> _NoGrad:
    """无梯度上下文。"""
    return _NoGrad()


def is_grad_enabled() -> bool:
    """恒假（没有梯度）。"""
    return False


def set_float32_matmul_precision(precision: str) -> None:
    """无操作，保留接口。"""
    return None


def use_deterministic_algorithms(mode: bool, **kwargs: Any) -> None:
    """无操作，保留接口。"""
    return None


class _Finfo:
    """``torch.finfo``。"""

    def __init__(self, d: Any) -> None:
        info = xt.finfo(_norm_dtype(d))
        self.bits = info.bits
        self.eps = info.eps
        self.max = info.max
        self.min = info.min
        self.tiny = info.tiny


class _Iinfo:
    """``torch.iinfo``。"""

    def __init__(self, d: Any) -> None:
        info = xt.iinfo(_norm_dtype(d))
        self.bits = info.bits
        self.max = info.max
        self.min = info.min


def finfo(d: Any) -> _Finfo:
    """浮点 dtype 的数值范围。"""
    return _Finfo(d)


def iinfo(d: Any) -> _Iinfo:
    """整数 dtype 的范围。"""
    return _Iinfo(d)


def tril(value: Tensor, diagonal: int = 0) -> Tensor:
    """取下三角（其余清零）。"""
    return _wrap(xt.ops.tril(_arr(value), diagonal), value.dtype, value.device)


def triu(value: Tensor, diagonal: int = 0) -> Tensor:
    """取上三角（其余清零）。"""
    return _wrap(xt.ops.tril(_arr(value), diagonal, upper=True), value.dtype, value.device)


def einsum(spec: str, *operands: Any) -> Tensor:
    """爱因斯坦求和。"""
    ref = next((item for item in operands if isinstance(item, Tensor)), None)
    arrays = [_arr(x) for x in operands]
    out = xt.ops.einsum(spec, *arrays)
    d = ref.dtype if ref is not None else out.dtype
    return _wrap(_cast(out, d), d, ref.device if ref is not None else _default_device)


def gelu(value: Tensor, approximate: str = "none") -> Tensor:
    """GELU（转给 ``ttnn.functional``，避免两处实现走散）。"""
    from cxrt import ttnn

    return ttnn.functional.gelu(value, approximate=approximate)


def relu(value: Tensor) -> Tensor:
    """ReLU。"""
    return value._unary("relu")


def tanh(value: Tensor) -> Tensor:
    """双曲正切。"""
    return value.tanh()


def norm(value: Tensor, p: Any = 2, dim: Any = None, keepdim: bool = False) -> Tensor:
    """范数（只实现 ``p=2`` / ``p=1`` / ``inf`` 这三种推理链会用到的）。"""
    body = _arr(value).astype(float64)
    if p in (2, 2.0, "fro"):
        square = xt.ops.binary("mul", body, body)
        total = xt.ops.reduce("sum", square, dim, keepdim)
        out = xt.ops.unary("sqrt", total)
    elif p in (1, 1.0):
        out = xt.ops.reduce("sum", xt.ops.unary("abs", body), dim, keepdim)
    elif p in (float("inf"), -float("inf")):
        out = xt.ops.reduce("max" if p > 0 else "min", xt.ops.unary("abs", body), dim, keepdim)
    else:
        raise ValueError(f"norm: p={p!r} is not supported")
    return _wrap(_cast(out, value.dtype), value.dtype, value.device)


def topk(value: Tensor, k: int, dim: int = -1, largest: bool = True,
         sorted: bool = True) -> tuple[Tensor, Tensor]:
    """沿某维取前 ``k`` 个，返回 ``(值, 下标)``。

    路由（MoE 的 ``softmax -> topk``）就靠它；下标是 ``int64``，与 torch 一致。
    同值时的顺序不定：torch 也没承诺，而路由在数值相同处取谁，本来就是任意的。
    """
    axis = dim % value.ndim
    taken = int(k) if int(k) <= value.shape[axis] else value.shape[axis]
    values, indices = xt.ops.topk(value.data, taken, axis, largest, sorted)
    return (_wrap(values, value.dtype, value.device),
            _wrap(indices, int64, value.device))


class _Linalg:
    """``torch.linalg`` 用到的那一小块：三角求解。"""

    @staticmethod
    def solve_triangular(lower: Tensor, rhs: Tensor, *, upper: bool = False,
                         unitriangular: bool = False) -> Tensor:
        """解 ``L X = B``（或 ``U X = B``），逐批前代/回代。

        Args:
            lower: ``[bn, L, L]`` 三角系数。
            rhs: ``[bn, L, n]`` 右端项。
            upper: ``True`` 时按上三角解。
            unitriangular: 对角线视为 1。

        Returns:
            与 ``rhs`` 同形同 dtype。

        Raises:
            ValueError: 阶数与右端行数不匹配。
        """
        out = xt.ops.solve_triangular(_arr(lower), _arr(rhs), upper=upper,
                                      unitriangular=unitriangular)
        return _wrap(_cast(out, rhs.dtype), rhs.dtype, rhs.device)


linalg = _Linalg()


def eye(n: int, m: int | None = None, dtype: Any = None, device: Any = None) -> Tensor:
    """单位矩阵（``torch.eye``）。"""
    d = _norm_dtype(dtype, float32)
    return _wrap(xt.Array.eye(int(n), None if m is None else int(m), d), d, _dev(device))


def sort(value: Tensor, dim: int = -1, descending: bool = False,
         stable: bool = False) -> tuple[Tensor, Tensor]:
    """沿某维排序，返回 ``(值, 下标)``（``stable`` 只影响同值先后，这里本来就稳定）。"""
    del stable
    return value.sort(dim, descending)


def argsort(value: Tensor, dim: int = -1, descending: bool = False,
            stable: bool = False) -> Tensor:
    """排序下标。"""
    del stable
    return value.sort(dim, descending)[1]


def unique(value: Tensor, sorted: bool = True, return_inverse: bool = False,
           return_counts: bool = False) -> Any:
    """去重（推理链只用 ``unique(x).tolist()`` 这一种形状）。

    值在宿主机上是可读的，所以走「取值 → 排序 → 取相邻不等的第一个」这条；
    返回一维、dtype 与输入相同。
    """
    raw = [v for v in value.data._flat_values()]
    if sorted:
        keep: list[float] = []
        # 参数名 ``sorted`` 把内建遮蔽了，这里必须走 builtins。
        order = _builtins.sorted(range(len(raw)), key=lambda i: raw[i])
        for i in order:
            if not keep or raw[i] != keep[-1]:
                keep.append(raw[i])
    else:
        seen: dict[float, None] = {}
        keep = []
        for v in raw:
            if v not in seen:
                seen[v] = None
                keep.append(v)
    out = _wrap(xt.Array.from_sequence([[v for v in keep]], value.dtype).reshape(-1),
                value.dtype, value.device)
    if not return_inverse and not return_counts:
        return out
    extras: list[Any] = []
    if return_inverse:
        index_of = {v: i for i, v in enumerate(keep)}
        inv = [float(index_of[v]) for v in raw]
        table = xt.Array.empty((len(inv),), int64)
        table._write_flat(inv)
        extras.append(_wrap(table, int64, value.device))
    if return_counts:
        counts = [0.0] * len(keep)
        index_of = {v: i for i, v in enumerate(keep)}
        for v in raw:
            counts[index_of[v]] += 1.0
        table = xt.Array.empty((len(counts),), int64)
        table._write_flat(counts)
        extras.append(_wrap(table, int64, value.device))
    return (out, *extras)


def multinomial(probs: Tensor, num_samples: int = 1, replacement: bool = False,
                generator: Any = None) -> Tensor:
    """按权重抽下标（逆 CDF）。只用 ``int(torch.multinomial(p, 1))`` 这一种形状。

    Args:
        probs: 一维概率（非负、和为 1 的最好；这里只按相对权重大小归一）。
        num_samples: 抽几个。
        replacement: 有放回 / 无放回。无放回时把抽中的位置权重清零再抽。
        generator: 兼容参数，本壳只有一条全局随机流。

    Returns:
        ``int64`` 下标张量；``num_samples == 1`` 时是一维长度 1，``int(...)`` 能直接
        取到值。
    """
    del generator
    body = [_builtins.max(0.0, v) for v in probs.data._flat_values()]
    if not body:
        raise ValueError("multinomial on an empty tensor")
    picks: list[float] = []
    for _ in range(int(num_samples)):
        total = _builtins.sum(body)
        if total <= 0.0:
            raise ValueError("multinomial: all weights are zero")
        target = _rng.random() * total
        acc = 0.0
        last = len(body) - 1
        for i, weight in enumerate(body):
            acc += weight
            if target <= acc or i == last:
                picks.append(float(i))
                if not replacement:
                    body[i] = 0.0
                break
    out = xt.Array.empty((len(picks),), int64)
    out._write_flat(picks)
    return _wrap(out, int64, probs.device)


def add(a: Any, b: Any, alpha: Any = 1, out: Tensor | None = None) -> Tensor:
    """``out = a + alpha * b``；``out`` 给定时写进去（``ep.py`` 的跨 rank 累加用它）。"""
    left = _arr(a)
    right = _arr(b)
    if alpha != 1:
        right = xt.ops.binary("mul", right, float(alpha))
    total = xt.ops.binary("add", left, right)
    ref = a if isinstance(a, Tensor) else b if isinstance(b, Tensor) else None
    d = ref.dtype if ref is not None else total.dtype
    if out is not None:
        xt.kernel.copy(out.data, _cast(total, out.dtype))
        return out
    return _wrap(_cast(total, d), d, ref.device if ref is not None else _default_device)


def div(a: Any, b: Any, rounding_mode: str | None = None) -> Tensor:
    """真除法；``rounding_mode="floor"`` / ``"trunc"`` 时再按整数方向取整。"""
    quot = a / b if isinstance(a, Tensor) else (_make(a) / b)
    if not rounding_mode:
        return quot
    body = quot.data
    if rounding_mode == "floor":
        body = xt.ops.unary("floor", body)
    else:                                     # trunc：向零取整 = 负数上取整、正数下取整
        floor = xt.ops.unary("floor", body)
        ceil = xt.ops.unary("ceil", body)
        body = xt.ops.where(xt.ops.binary("lt", body, 0.0), ceil, floor)
    return _wrap(_cast(body, quot.dtype), quot.dtype, quot.device)


def index_select(value: Tensor, dim: int, index: Any) -> Tensor:
    """模块级入口：``torch.index_select(t, 0, idx)``。"""
    return value.index_select(dim, index)


def remainder(a: Any, b: Any) -> Tensor:
    """取余，同号约定与 torch 的 ``remainder`` 一致（``a - floor(a/b)*b``）。"""
    ref = a if isinstance(a, Tensor) else b
    out = xt.ops.binary("mod", _arr(a) if isinstance(a, Tensor) else float(a),
                        _arr(b) if isinstance(b, Tensor) else float(b))
    return _wrap(_cast(out, ref.dtype), ref.dtype, ref.device)


def bitwise_xor(a: Any, b: Any) -> Tensor:
    """按位异或（整型；随手解 ``(u ^ v)`` 这类小表达式）。"""
    left = a if isinstance(a, Tensor) else _make(a)
    right = b if isinstance(b, Tensor) else _make(b)
    out = xt.Array.empty(left.shape, left.dtype)
    flat = [float(int(x) ^ int(y))
            for x, y in zip(left.data._flat_values(), right.data._flat_values())]
    out._write_flat(flat)
    return _wrap(out, left.dtype, left.device)


def cummax(value: Tensor, dim: int = -1) -> tuple[Tensor, Tensor]:
    """沿某维的累积最大值与下标。"""
    axis = dim % value.ndim
    moved = value.transpose(axis, -1).contiguous()
    rows = moved.data.numel // (moved.shape[-1] or 1)
    cols = moved.shape[-1]
    flat = moved.data._flat_values()
    values: list[float] = []
    indices: list[float] = []
    for r in range(rows):
        best, best_at = float("-inf"), 0
        for c in range(cols):
            v = flat[r * cols + c]
            if v > best:
                best, best_at = v, c
            values.append(best)
            indices.append(float(best_at))
    vout = xt.Array.empty((rows, cols), value.dtype)
    vout._write_flat(values)
    iout = xt.Array.empty((rows, cols), int64)
    iout._write_flat(indices)
    return (_wrap(vout.reshape(moved.shape).transpose(axis, -1), value.dtype, value.device),
            _wrap(iout.reshape(moved.shape).transpose(axis, -1), int64, value.device))


def randint(low: int = 0, high: int | None = None, size: Any = None, dtype: Any = None,
            device: Any = None, **kwargs: Any) -> Tensor:
    """``[low, high)`` 整数均匀。"""
    del kwargs
    if high is None:
        low, high = 0, int(low)
    d = _norm_dtype(dtype, int64)
    shape_t = _shape_tuple(size)
    out = xt.Array.empty(shape_t, d)
    span = _builtins.max(1, int(high) - int(low))
    flat = [float(int(low) + int(_rng.random() * span)) for _ in range(out.numel)]
    out._write_flat(flat)
    return _wrap(out, d, _dev(device))


class Generator:
    """``torch.Generator`` 的最小面：只有一个种子，抽签由模块级 RNG 完成。"""

    def __init__(self, device: Any = None) -> None:
        self.device = _dev(device)
        self._seed = 0

    def manual_seed(self, seed: int) -> "Generator":
        """设置种子。"""
        self._seed = int(seed)
        manual_seed(seed)
        return self

    def initial_seed(self) -> int:
        """初始种子。"""
        return self._seed


#: ``memory_format`` 这类「只是告诉分配器布局偏好」的常量：本壳的存储永远连续，
#: 所以它只需要存在，不需要有含义。
contiguous_format = "contiguous_format"


class _ProfilerActivity:
    """``torch.profiler.ProfilerActivity`` 的最小常量面（只有被判断/取值时才用到）。"""

    CPU = "cpu"
    CUDA = "cuda"


profiler = types.SimpleNamespace(ProfilerActivity=_ProfilerActivity,
                                 record_function=lambda name: contextlib.nullcontext(),
                                 profile=None)


def compile(model: Any = None, **kwargs: Any) -> Any:
    """``torch.compile`` 的壳：原样返回（本壳没有图编译）。"""
    return model


def _dynamo_stub() -> Any:
    """``torch._dynamo`` 的空壳。"""
    return types.SimpleNamespace(config=types.SimpleNamespace(
        suppress_errors=True), disable=lambda fn=None, **k: (fn if fn else (lambda f: f)))


def load(path: Any, map_location: Any = None, **kwargs: Any) -> Any:
    """读 checkpoint——交给 :mod:`cxrt.store`，那里不依赖 torch。

    Args:
        path: ``.pt`` / ``.bin`` 路径。
        map_location: 兼容 torch 的参数名，本壳忽略。
        **kwargs: 其余 torch 参数（``weights_only`` 等），忽略。

    Returns:
        反序列化出来的对象（dict / Tensor / 标量）。
    """
    from cxrt import store

    return store.load(path)


def save(obj: Any, path: Any, **kwargs: Any) -> None:
    """写自有存档（``.xtz``），只用于自有产物，不追求 torch 兼容。"""
    from cxrt import store

    store.save(obj, path)


#: ``nn`` 半边在 :mod:`cxrt.ttnn`；安装脚本会把两者拼成同一个 ``torch`` 命名空间。
