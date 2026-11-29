"""C ABI 签名的唯一抽取点：从 ``kernels/*.cu`` 读签名，产出给 Python / 头文件 / 文档。

Module: ``coffin/cxrt``。只 import 标准库，**不 import torch**——它要在构建期与运行期
都能跑，不能把 torch 拖进来。

为什么要有这一层：一个出口的签名现在手写在三个地方（``.cu`` 的定义、``cxrt/*.py`` 的
``argtypes``、``docs`` 的表格），改一处漏两处。``ctypes`` 少写一个参数不报错，只会把后面
所有参数整体错位一格，症状是内核读到垃圾。所以让 ``.cu`` 成为唯一手写处，其余三处都由
这里抽出来。

抽取规则（故意窄，宁可报错也不猜）：

* 只认行首的 ``int coffin_xxx(``（可以带 ``extern "C"`` 前缀）。注释、调用点、函数指针
  一律不认——签名只出现在定义上。
* 参数逐个过白名单。出现没见过的类型立刻抛 :class:`AbiError`，**不**用正则硬猜：
  猜错的 ABI 比缺一个函数贵得多。
* 最后一个参数必须是 ``int``，倒数第二个必须是 ``char*``（错误缓冲）。这条不是风格，
  是 :class:`cxrt.shim.Shim` 的约定：它自己会在尾巴上补 ``(err, ERR_LEN)``。

指针一律映射成 ``c_void_p``。与 ``cxrt`` 现有约定一致（调用点传的是整数地址），而且
指针的 pointee 类型在 ABI 上没有意义——`int*` 与 `uint64_t*` 在寄存器里是同一个东西。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

#: 允许出现在出口参数里的 C 类型，以及它对应的 ``ctypes`` 类型名。
#:
#: 指针单独处理（见 :func:`_ctype_of`）：任何 ``T*`` 都是 ``c_void_p``。
_CTYPE = {
    "int": "c_int",
    "unsigned": "c_uint",
    "unsigned int": "c_uint",
    "long": "c_long",
    "unsigned long": "c_ulong",
    "long long": "c_longlong",
    "unsigned long long": "c_ulonglong",
    "int64_t": "c_longlong",
    "uint64_t": "c_ulonglong",
    "size_t": "c_size_t",
    "float": "c_float",
    "double": "c_double",
}

#: 行首的定义头。``^`` 用 ``MULTILINE``，这样注释里出现的名字不会被当成定义。
_HEAD = re.compile(
    r'^\s*(?:extern\s+"C"\s+)?int\s+(coffin_[A-Za-z0-9_]+)\s*\(', re.MULTILINE)

#: 参数尾部名字：``const void* xp`` → 类型 ``const void*``、名字 ``xp``。
_TAIL_NAME = re.compile(r"\s+([A-Za-z_][A-Za-z0-9_]*)\s*$")


class AbiError(Exception):
    """解析到的签名不满足约定。

    消息里必须带 ``文件:行`` 与原始参数文本：这条错误的价值就是让人一眼看到是哪个出口的
    哪个参数坏了。
    """


@dataclass
class Param:
    """一个出口参数。

    Attributes:
        ctype: 原始 C 类型文本，例如 ``const void*`` 或 ``long long``。
        name: 参数名。没有名字时是空串（当前所有出口都带名字）。
    """

    ctype: str
    name: str = ""

    def py_type(self) -> str:
        """返回 ``ctypes`` 类型名，例如 ``c_void_p``。

        Raises:
            AbiError: 类型不在白名单里。
        """
        return _ctype_of(self.ctype)


@dataclass
class Export:
    """一个 ``extern "C"`` 出口。

    Attributes:
        name: 符号名，例如 ``coffin_rms_norm``。
        params: 参数列表，顺序即 ABI 顺序。
        source: 定义所在的文件名（不含目录），只为报错与文档。
        line: 定义所在的行号，从 1 起。
    """

    name: str
    params: list[Param]
    source: str = ""
    line: int = 0

    @property
    def ret(self) -> str:
        """返回类型。当前约定所有出口都返回 ``int`` 错误码。"""
        return "int"

    def signature(self) -> str:
        """返回一行的 C 声明，例如 ``int coffin_x(const void* xp, ...)``。"""
        return f"int {self.name}({', '.join(_decl(p) for p in self.params)})"

    def argtypes(self) -> list[str]:
        """返回 ``ctypes`` 类型名列表，**含**尾部错误缓冲的两个参数。

        Returns:
            与 :attr:`params` 等长的类型名列表。

        Raises:
            AbiError: 有参数类型不在白名单里。
        """
        return [p.py_type() for p in self.params]

    def call_argtypes(self) -> list[str]:
        """返回调用方要写的 ``ctypes`` 类型名，即去掉尾部 ``(err, errlen)``。

        Returns:
            长度 = ``len(params) - 2``。
        """
        return self.argtypes()[:-2]

    def as_json(self) -> dict:
        """返回可序列化的一份描述。"""
        return {
            "ret": self.ret,
            "source": self.source,
            "line": self.line,
            "params": [{"type": p.ctype, "name": p.name} for p in self.params],
            "call_argtypes": self.call_argtypes(),
        }


def _decl(param: Param) -> str:
    """把参数拼回声明文本。"""
    return f"{param.ctype} {param.name}" if param.name else param.ctype


def _ctype_of(ctype: str) -> str:
    """把 C 类型名映射成 ``ctypes`` 类型名。

    Args:
        ctype: 原始类型文本，例如 ``const void*``。

    Returns:
        ``c_void_p`` 或白名单里的整数/浮点类型名。

    Raises:
        AbiError: 既不是指针也不在白名单里。
    """
    norm = ctype.replace("const ", "").strip()
    if norm in ("char*", "char *"):
        return "c_char_p"
    if "*" in norm:
        return "c_void_p"
    if norm not in _CTYPE:
        raise AbiError(f"unknown parameter type {ctype!r}")
    return _CTYPE[norm]


def _split_params(text: str) -> list[str]:
    """按顶层逗号切参数。参数里没有函数指针，所以只需要数圆括号。"""
    out: list[str] = []
    depth = 0
    cur: list[str] = []
    for ch in text:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    if "".join(cur).strip():
        out.append("".join(cur))
    return [p.strip() for p in out]


def _parse_param(text: str, where: str) -> Param:
    """拆一个参数的类型与名字。

    Args:
        text: 例如 ``const void* xp``、``void*``。
        where: 报错前缀，``文件:行 符号``。

    Returns:
        :class:`Param`。

    Raises:
        AbiError: 空参数，或类型不在白名单里。
    """
    if not text:
        raise AbiError(f"{where}: empty parameter")
    if text.endswith("*"):
        return Param(text.replace("  ", " ").strip())
    match = _TAIL_NAME.search(text)
    if not match:
        raise AbiError(f"{where}: cannot read parameter {text!r}")
    ctype = text[:match.start()].strip()
    if not ctype:
        raise AbiError(f"{where}: parameter {text!r} has no type")
    param = Param(ctype.replace("  ", " "), match.group(1))
    _ctype_of(param.ctype)          # 早失败：把未识别类型挡在解析期，别留给调用点
    return param


def parse_text(text: str, source: str = "") -> list[Export]:
    """从一个 ``.cu`` 的文本里抽所有出口。

    Args:
        text: 源文件全文。
        source: 文件名，只用于报错与文档。

    Returns:
        按出现顺序排列的 :class:`Export`。

    Raises:
        AbiError: 参数类型不认识，或尾部不是 ``(char*, int)``。
    """
    out: list[Export] = []
    for match in _HEAD.finditer(text):
        name = match.group(1)
        line = text.count("\n", 0, match.start()) + 1
        start = match.end()
        depth, i = 1, start
        while i < len(text) and depth:
            if text[i] == "(":
                depth += 1
            elif text[i] == ")":
                depth -= 1
            i += 1
        if depth:
            raise AbiError(f"{source}:{line} {name}: unbalanced parentheses")
        where = f"{source}:{line} {name}"
        params = [_parse_param(p, where) for p in _split_params(text[start:i - 1])]
        if len(params) < 2 or params[-1].ctype != "int" or _ctype_of(params[-2].ctype) != "c_char_p":
            raise AbiError(f"{where}: last two parameters must be (char* err, int errlen), "
                           f"got ({params[-2].ctype if len(params) > 1 else '?'}, "
                           f"{params[-1].ctype if params else '?'})")
        out.append(Export(name, params, source, line))
    return out


def parse_files(paths: Iterable[Path]) -> dict[str, Export]:
    """抽多个文件，按符号名索引。

    Args:
        paths: ``.cu`` 文件列表。

    Returns:
        符号名 → :class:`Export`。

    Raises:
        AbiError: 同一符号被定义两次。两个 TU 导出同名符号会让链接器随机挑一个，
            症状是「改了没生效」。
    """
    exports: dict[str, Export] = {}
    for path in paths:
        path = Path(path)
        for export in parse_text(path.read_text(encoding="utf-8"), path.name):
            if export.name in exports:
                first = exports[export.name]
                raise AbiError(f"duplicate export {export.name}: "
                               f"{first.source}:{first.line} and {path.name}:{export.line}")
            exports[export.name] = export
    return exports


def manifest(exports: dict[str, Export], family: str = "") -> dict:
    """把一组出口序列化成写入 ``abi.json`` 的结构。

    Args:
        exports: 符号名 → 出口。
        family: 这一族的名字，例如 ``norm``。

    Returns:
        可直接 ``json.dumps`` 的字典。
    """
    return {
        "format": "coffin-abi/1",
        "family": family,
        "exports": {name: e.as_json() for name, e in sorted(exports.items())},
    }


def write_manifest(sources: Iterable[Path], out: Path, family: str = "") -> dict:
    """抽 ``sources`` 的签名并写到 ``out``。

    Args:
        sources: 参与这次构建的 ``.cu``。
        out: 目标 ``abi.json`` 路径。
        family: 族名，仅用于人读。

    Returns:
        写下去的字典。
    """
    data = manifest(parse_files(sources), family or Path(out).parent.name)
    Path(out).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return data
