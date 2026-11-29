"""C ABI 装载：``ctypes`` 直接调 shim ``.so``，取代 pybind11 与 ``TORCH_CHECK``。

Module: ``coffin/cxrt``。只 import ``ctypes``、``json`` 与标准库，**不 import
torch**。

约定（``kernels/*.cu`` 是唯一手写处，其余由 :mod:`cxrt.abi` 抽取）：

* 每个出口返回 ``int``：``0`` 成功，非零失败。
* 指针一律 ``void*``（``ctypes.c_void_p``），整数用 ``c_int`` / ``c_long`` / ``c_longlong``，
  浮点用 ``c_float`` / ``c_double``。不用 ``size_t``：它在不同平台宽度不同，跨语言传它
  是自找麻烦。
* 出口的最后两个参数固定是 ``char* err, int errlen``。失败时把原因写进去，Python
  侧把整段消息抬成 :class:`~coffin.cxrt.errors.RtError`。

为什么不用 pybind11：pybind 本身虽然不带 torch，但它的类型转换器是按 torch 张量写的；
自己写一套类型转换器等于重造 ABI，还不如直接暴露扁平指针参数——内核要的本来就只有
指针、形状和间距。而且 pybind 会把 ``.so`` 绑死在某个 CPython ABI 上，``ctypes`` 不会。

Constraints:
    * ``argtypes`` **不再手写**。构建时 ``abi.json`` 落在 ``.so`` 同目录，这里按符号名
      查表填 ``argtypes``，所以「改 ``.cu`` 忘了改 Python」这一类漏改不可能发生；漏改
      的唯一下场是 ``.so`` 与 ``abi.json`` 不匹配，而两者是同一次构建产物。
    * 手工传 ``argtypes`` 仍然支持：留给离机单测与别的装载方式（自己包一个 ``.so`` 的
      场景），但仓库里已经没有任何调用点用它。
    * 这里只做「调用 + 错误码翻译」，不做任何形状推导。形状属于算子语义，在
      ``rt/norm.py`` 那一层判，那里能给出带数组描述的错误消息。
"""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
from typing import Any

from cxrt.errors import RtError

#: 错误缓冲长度。够装下一个文件名加一句描述，又不至于每次调用都分配大对象。
ERR_LEN = 512

#: ``abi.json`` 里的类型名 → ``ctypes`` 类型。名字由 :mod:`cxrt.abi` 的白名单产出。
_CTYPES = {
    "c_void_p": ctypes.c_void_p,
    "c_char_p": ctypes.c_char_p,
    "c_int": ctypes.c_int,
    "c_uint": ctypes.c_uint,
    "c_long": ctypes.c_long,
    "c_ulong": ctypes.c_ulong,
    "c_longlong": ctypes.c_longlong,
    "c_ulonglong": ctypes.c_ulonglong,
    "c_size_t": ctypes.c_size_t,
    "c_float": ctypes.c_float,
    "c_double": ctypes.c_double,
}

#: 构建时写进 shim 目录的签名清单。
MANIFEST = "abi.json"


class Shim:
    """一个 shim 共享库，以及它导出的入口。

    Attributes:
        path: ``.so`` 路径。
    """

    def __init__(self, path: str | Path) -> None:
        """装载共享库。

        Args:
            path: ``.so`` 路径。

        Raises:
            RtError: 装载失败（缺依赖、架构不符、符号缺失）。
        """
        self.path = Path(path)
        try:
            self._lib = ctypes.CDLL(str(self.path))
        except OSError as exc:                    # pragma: no cover - 需要真库
            raise RtError(f"cannot load shim {self.path}: {exc}") from exc
        self._exports = self._read_manifest()

    def _read_manifest(self) -> dict[str, dict]:
        """读同目录的 ``abi.json``。

        Returns:
            符号名 → 签名描述。没有清单时返回空字典：老缓存目录仍能用手工
            ``argtypes`` 工作，只是享受不到自动绑定。

        Raises:
            RtError: 清单本身是坏的（构建期解析失败会写成 ``{"errors": [...]}``）。
        """
        path = self.path.parent / MANIFEST
        if not path.is_file():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RtError(f"corrupt {path}: {exc}") from exc
        if "errors" in data:
            raise RtError(f"{path} records a failed signature scan: {data['errors']}")
        return data.get("exports", {})

    def _auto_argtypes(self, name: str) -> list[Any]:
        """按 ``abi.json`` 填 ``argtypes``。

        Args:
            name: 出口名。

        Returns:
            与 ``.cu`` 参数表等长的 ``ctypes`` 类型列表（不含尾部错误缓冲）。

        Raises:
            RtError: 清单里没有这个符号。这通常意味着库里也没有，或者缓存目录是旧版本。
        """
        entry = self._exports.get(name)
        if entry is None:
            raise RtError(f"{self.path.name}: no {name} in {MANIFEST}; "
                          f"rebuild the shim (or pass argtypes explicitly)")
        return [_CTYPES[t] for t in entry["call_argtypes"]]

    def export(self, name: str, argtypes: list[Any] | None = None) -> Any:
        """取一个出口并包成「自动查错误码」的可调用对象。

        Args:
            name: 出口名，例如 ``coffin_rms_norm``。
            argtypes: 除错误缓冲之外的参数类型；``None`` 表示从 ``abi.json`` 查（推荐）。

        Returns:
            可调用对象：按 ``argtypes`` 传参，成功返回 ``None``，失败抛
            :class:`RtError`。

        Raises:
            RtError: 库里没有这个符号。缺符号通常意味着编的是另一份源码，早点报出来
                比在内核里读到垃圾好。清单里没有这个符号也在这里报。
        """
        if argtypes is None:
            argtypes = self._auto_argtypes(name)
        try:
            fn = getattr(self._lib, name)
        except AttributeError as exc:             # pragma: no cover - 需要真库
            raise RtError(f"{self.path.name} has no export {name}") from exc
        fn.argtypes = argtypes + [ctypes.c_char_p, ctypes.c_int]
        fn.restype = ctypes.c_int
        err = ctypes.create_string_buffer(ERR_LEN)

        def call(*args: Any) -> None:
            code = fn(*args, err, ERR_LEN)
            if code:
                message = err.value.decode("utf-8", "replace") or f"error code {code}"
                raise RtError(f"{name}: {message}")

        call.__name__ = name
        return call

    def export_code(self, name: str, argtypes: list[Any] | None = None) -> Any:
        """取一个出口，包成「返回错误码」的可调用对象。

        给**可失败**的加速路径用：形状不合时调用方要回退，而不是抛异常。语义与
        :meth:`export` 只差这一点——成功都返回 ``0``。

        Args:
            name: 出口名，例如 ``coffin_kv_pool_store``。
            argtypes: 除错误缓冲之外的参数类型；``None`` 表示从 ``abi.json`` 查。

        Returns:
            可调用对象：按 ``argtypes`` 传参，返回 ``0`` 或非零错误码。

        Raises:
            RtError: 库里没有这个符号，或清单里没有。
        """
        if argtypes is None:
            argtypes = self._auto_argtypes(name)
        try:
            fn = getattr(self._lib, name)
        except AttributeError as exc:             # pragma: no cover - 需要真库
            raise RtError(f"{self.path.name} has no export {name}") from exc
        fn.argtypes = argtypes + [ctypes.c_char_p, ctypes.c_int]
        fn.restype = ctypes.c_int
        err = ctypes.create_string_buffer(ERR_LEN)

        def call(*args: Any) -> int:
            return int(fn(*args, err, ERR_LEN))

        call.__name__ = name
        return call


class NormShim:
    """归一化族五个出口的 C ABI 面。

    这是一个极薄的转发层：签名不在本文件里——它从 ``abi.json`` 读，而 ``abi.json`` 是
    构建期从 ``kernels/norm.cu`` 抽出来的。``cxrt/norm.py`` 负责形状与 dtype
    校验，这里只保证「按 ABI 传参」。
    """

    def __init__(self, shim: Shim) -> None:
        """绑定五个出口。

        Args:
            shim: 已装载的共享库。
        """
        self.rms_norm = shim.export("coffin_rms_norm")
        self.add_rms_norm = shim.export("coffin_add_rms_norm")
        self.rms_norm_gated = shim.export("coffin_rms_norm_gated")
        self.rms_norm_i8 = shim.export("coffin_rms_norm_i8")
        self.add_rms_norm_i8 = shim.export("coffin_add_rms_norm_i8")
        self.path = shim.path


def load_norm_shim(lib_path: str | Path) -> NormShim:
    """装载 norm shim。

    Args:
        lib_path: ``cxrt.build`` 产出的 ``.so`` 路径。

    Returns:
        绑好五个出口的 :class:`NormShim`。
    """
    return NormShim(Shim(lib_path))
