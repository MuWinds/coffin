"""Host dtype 词汇表：``xt`` 层自己做的一套类型，**不 import numpy**。

Module: ``coffin/cxrt/xt``。叶子模块，只 import ``struct``。

为什么另起一套而不是接着用 ``cxrt.dtypes``：那个模块的 dtype 是**设备**存储类型
（描述内核 ABI 收什么），带一个 ``numpy`` 字段当宿主侧的观察方式；而这一层要的是
「宿主侧真能算的类型」—— ``float16`` / ``double`` / ``bool`` 都得在，bf16 也必须
能按位读写。两边的码值对齐（0 f32, 1 bf16, 2 i8, 3 i32, 4 i64, 5 u8, 6 u16,
7 u32），所以接 ABI 时不需要翻译表，只是在这一套后面续了三个 host-only 的类型。

算术约定：读出来的元素一律是 Python ``float``（IEEE double），写回去时按目标类型
舍入。浮点写回是「一次舍入」——``struct.pack('<f', v)`` 与 C 的 ``(float)v`` 都是
IEEE 就近取偶，所以纯 Python 回退与 C 内核逐位相同，测试可以按位对拍，不必挂容差。
"""

from __future__ import annotations

import struct

_TABLE = [
    # name, itemsize, code, kind, struct 格式
    ("float32", 4, 0, "f", "<f"),
    ("bfloat16", 2, 1, "f", "<H"),
    ("int8", 1, 2, "i", "<b"),
    ("int32", 4, 3, "i", "<i"),
    ("int64", 8, 4, "i", "<q"),
    ("uint8", 1, 5, "u", "<B"),
    ("uint16", 2, 6, "u", "<H"),
    ("uint32", 4, 7, "u", "<I"),
    ("float16", 2, 8, "f", "<e"),
    ("float64", 8, 9, "f", "<d"),
    ("bool", 1, 10, "b", "<B"),
    # 宿主专有：设备 ABI 只有 0–7 这八个码，``int16`` 只是「用视图在 16 位容器上来
    # 回搬 bf16」时需要的容器（``models/qwen35/parallel.py`` 就这么干），因此给它一个
    # 不与设备码冲突的值。
    ("int16", 2, 11, "i", "<h"),
]


class HType:
    """一种宿主存储类型。

    Attributes:
        name: ``"float32"`` 之类，错误消息与诊断里用。
        itemsize: 每个元素的字节数。
        code: 内核 ABI 码；**改它就是改 ABI**。
        kind: ``f`` 浮点 / ``i`` 有符号 / ``u`` 无符号 / ``b`` 布尔，决定运算与提升。
        fmt: ``struct`` 的单元素格式（bf16 是 ``<H``，位容器口径）。
    """

    __slots__ = ("name", "itemsize", "code", "kind", "fmt", "_codec")

    def __init__(self, name: str, itemsize: int, code: int, kind: str, fmt: str) -> None:
        self.name = name
        self.itemsize = itemsize
        self.code = code
        self.kind = kind
        self.fmt = fmt
        self._codec = struct.Struct(fmt)

    def __repr__(self) -> str:                              # pragma: no cover - 展示
        return f"xt.{self.name}"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, HType) and other.name == self.name

    def __hash__(self) -> int:
        return hash(self.name)

    @property
    def floating(self) -> bool:
        """是不是浮点。整型不参与 ``eps`` / ``rsqrt`` 这类参数校验。"""
        return self.kind == "f"

    def read(self, buf: object, offset: int) -> float:
        """从字节缓冲的 ``offset`` 处读一个元素，按 ``float`` 返回。

        Args:
            buf: 支持 buffer 协议的对象（``memoryview`` / ``bytes`` / ctypes 数组）。
            offset: 字节偏移。

        Returns:
            元素的数值。bf16 在这里被还原成精确值。

        Raises:
            struct.error: 偏移越界。
        """
        raw = self._codec.unpack_from(buf, offset)[0]
        if self.code == 1:
            return _BF16_DECODE[raw]
        if self.kind == "b":
            return 1.0 if raw else 0.0
        return float(raw)

    def write(self, buf: object, offset: int, value: float) -> None:
        """把一个值写到字节缓冲的 ``offset`` 处。

        Args:
            buf: 支持 buffer 协议的对象。
            offset: 字节偏移。
            value: 数值；整数按截断取整（与 numpy / torch 的 ``astype`` 同口径）。
        """
        if self.code == 1:
            self._codec.pack_into(buf, offset, _float_to_bf16(value))
        elif self.kind == "b":
            self._codec.pack_into(buf, offset, 1 if value else 0)
        elif self.kind == "i":
            self._codec.pack_into(buf, offset, int(value))
        elif self.kind == "u":
            self._codec.pack_into(buf, offset, max(0, int(value)))
        else:
            self._codec.pack_into(buf, offset, value)


F32 = HType(*_TABLE[0])
BF16 = HType(*_TABLE[1])
I8 = HType(*_TABLE[2])
I32 = HType(*_TABLE[3])
I64 = HType(*_TABLE[4])
U8 = HType(*_TABLE[5])
U16 = HType(*_TABLE[6])
U32 = HType(*_TABLE[7])
F16 = HType(*_TABLE[8])
F64 = HType(*_TABLE[9])
BOOL = HType(*_TABLE[10])
I16 = HType(*_TABLE[11])

#: 名字到类型，供 ``to("float32")`` 与配置字符串使用。
BY_NAME: dict[str, HType] = {
    "float32": F32, "float": F32, "bfloat16": BF16, "int8": I8, "int32": I32,
    "int64": I64, "long": I64, "uint8": U8, "uint16": U16, "uint32": U32,
    "float16": F16, "half": F16, "float64": F64, "double": F64, "bool": BOOL,
    "int16": I16, "short": I16,
}

#: 内核 ABI 码到类型（host 侧的类型比设备多三个，码值仍然唯一）。
BY_CODE: dict[int, HType] = {t.code: t for t in (F32, BF16, I8, I32, I64, U8, U16, U32,
                                                F16, F64, BOOL, I16)}

#: 类型推进的秩：宽者胜，浮点压整数。``bf16 + fp32 -> fp32`` 是真的。
_RANK = {BOOL: 0, U8: 1, I8: 1, U16: 2, I16: 2, F16: 2, BF16: 3, I32: 3, U32: 3,
         F32: 4, I64: 4, F64: 5}


def promote(a: HType, b: HType | None) -> HType:
    """两类型运算后的结果类型；``b=None`` 表示右侧是 Python 标量。

    Args:
        a: 左侧类型。
        b: 右侧类型或 ``None``。

    Returns:
        结果类型。标量不抬类型（``bf16 + 1.0`` 仍是 bf16），与非原地运算的规则一致。
    """
    if b is None or b == a:
        return a
    if a.floating and not b.floating:
        return a
    if b.floating and not a.floating:
        return b
    ra, rb = _RANK.get(a, 99), _RANK.get(b, 99)
    return a if ra >= rb else b


def is_float_type(dt: HType) -> bool:
    """是否浮点类型（含 bf16 / fp16）。"""
    return dt.kind == "f"


# bf16 的位级转换
#
# bf16 用 uint16 承载 fp32 的高 16 位，窄化按就近取偶——与 ``cxrt.dtypes.bf16_bits``
# 和内核 ``CxScalar<uint16_t>`` 是同一套位运算，所以 host 参考与设备输出能按位对拍。
# 解码走一张 65536 项的表：热路径上是「一个下标」，比每个元素都过一遍 struct 快两个
# 数量级，而建表只需要一次。fp16 的编解码交给 ``struct`` 的 ``<e``（Python 自带的
# IEEE 754 半精度），不在这一层手写位运算。


def _float_to_bf16(value: float) -> int:
    """fp32 → bf16 位模式，就近取偶。

    Args:
        value: 任意浮点。

    Returns:
        ``uint16`` 位模式。NaN 的载荷向上进一位，读回来仍是 NaN。
    """
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    if (bits & 0x7FFF_FFFF) > 0x7F80_0000:              # NaN：保住载荷
        return (bits >> 16) | 0x1
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) >> 16) & 0xFFFF


def _build_bf16_decode() -> list[float]:
    """建 65536 项的 bf16 解码表。

    Returns:
        下标为位模式、值为精确 ``float`` 的列表。
    """
    unpack = struct.Struct("<f").unpack
    return [unpack(struct.pack("<I", bits << 16))[0] for bits in range(0x10000)]


#: bf16 位模式 → 浮点值的解码表（64 KiB，导入时建一次）。
_BF16_DECODE: list[float] = _build_bf16_decode()


class _FInfo:
    """``finfo`` 的结果对象，字段名与 torch 一致。"""

    __slots__ = ("bits", "eps", "max", "min", "tiny")

    def __init__(self, bits: int, eps: float, big: float, tiny: float) -> None:
        self.bits = bits
        self.eps = eps
        self.max = big
        self.min = -big
        self.tiny = tiny

    def __repr__(self) -> str:                              # pragma: no cover - 展示
        return f"finfo(bits={self.bits}, eps={self.eps})"


def finfo(dt: HType) -> _FInfo:
    """浮点类型的数值范围。

    Args:
        dt: 浮点类型。

    Returns:
        ``bits`` / ``eps`` / ``max`` / ``min`` / ``tiny``。
    """
    if dt.code == 1:                                        # bf16：7 位显式尾数
        return _FInfo(16, 2.0 ** -8, 3.3895313892515355e38, 2.0 ** -126)
    if dt.code == 8:                                        # fp16
        return _FInfo(16, 2.0 ** -11, 65504.0, 2.0 ** -24)
    if dt.code == 9:
        return _FInfo(64, 2.0 ** -53, 1.7976931348623157e308, 2.0 ** -1022)
    return _FInfo(32, 2.0 ** -24, 3.4028234663852886e38, 2.0 ** -126)


class _IBounds:
    """``iinfo`` 的结果对象。"""

    __slots__ = ("bits", "max", "min")

    def __init__(self, bits: int, big: int) -> None:
        self.bits = bits
        self.max = big
        self.min = -big - 1

    def __repr__(self) -> str:                              # pragma: no cover - 展示
        return f"iinfo(bits={self.bits}, max={self.max})"


def iinfo(dt: HType) -> _IBounds:
    """整数类型的取值范围。

    Args:
        dt: 整数类型。

    Returns:
        ``bits`` / ``max`` / ``min``。

    Raises:
        TypeError: 传进来的不是整型。
    """
    if dt.kind == "b":
        return _IBounds(8, 1)
    if dt.code == 5:
        return _IBounds(8, 255)
    if dt.code == 6:
        return _IBounds(16, 65535)
    if dt.code == 7:
        return _IBounds(32, 4294967295)
    if dt.kind != "i":
        raise TypeError(f"iinfo needs an integer dtype, got {dt.name}")
    return _IBounds(dt.itemsize * 8, (1 << (dt.itemsize * 8 - 1)) - 1)


__all__ = ["HType", "BY_CODE", "BY_NAME", "BOOL", "BF16", "F16", "F32", "F64", "I8",
           "I32", "I64", "U8", "U16", "U32", "finfo", "iinfo", "is_float_type",
           "promote"]
