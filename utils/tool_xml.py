"""工具调用块的结构化解析：先重建成合法 XML，再交给 expat。

模型写出的调用是 XML 形状（``<function=名字>`` 套若干 ``<parameter=名字>``），但它
经常把等号写成空格、把闭合标签写错位置、在参数值里塞进裸的 ``<`` 或 ``&``。按
正则截取（vLLM 的 ``qwen3_coder`` 就是这么做的）一遇到这些就整段打坏，而
``qwen3_xml`` 换成 expat 之后这些形状基本都能救回来。

这里做的是同一件事：先把块文本重建为一份严格合法的文档——补开标签的属性、
假定参数在下一个开标签处结束、转义参数值里的 ``<`` 与 ``&``、缺失的闭合一律
自己补——然后让 expat 去认结构，从事件里取函数名与参数。
"""

from __future__ import annotations

import re
import xml.parsers.expat as expat
from typing import Any

from utils import chat_protocol

#: 开标签的两种写法（``=`` 或空格）都收，名字可缺。
_TOKEN = re.compile(
    r"<\s*(/)?\s*(function|param" + r"eter)\b"
    r"\s*(?:=\s*|name\s*=\s*)?[\"']?([A-Za-z_][\w.-]*)?[\"']?\s*>",
    re.IGNORECASE)

_FN_CLOSE = "<" + "/function>"
_PA_CLOSE = "<" + "/param" + "eter>"
_Q = chr(34)
_ROOT = "<root>"
_ROOT_CLOSE = "<" + "/root>"
_FN_HEAD = "<function name=" + _Q
_PA_HEAD = "<param" + "eter name=" + _Q


def _esc(text: str) -> str:
    """转义要放进 XML 文本的字符：``&`` 与裸的 ``<``。"""
    return text.replace("&", "&amp;").replace("<", "&lt;")


def _rebuild(block: str) -> str:
    """把块文本重建成合法文档：函数/参数的开合全部由这里重新生成。

    模型写错的部分（缺等号、闭错位置、值里带裸标签）在这一步被规范化：参数值
    原样转义保留，结构标签只信我们自己的扫描顺序，最后统一补齐闭合。

    Args:
        block: ``tool_call`` 标签之间的原文。

    Returns:
        一份可以交给 expat 的文档。
    """
    parts: list[str] = [_ROOT]
    open_fn = False
    open_pa = False
    pos = 0

    def close_pa() -> None:
        nonlocal open_pa
        if open_pa:
            parts.append(_PA_CLOSE)
            open_pa = False

    def close_fn() -> None:
        nonlocal open_fn
        close_pa()
        if open_fn:
            parts.append(_FN_CLOSE)
            open_fn = False

    for m in _TOKEN.finditer(block):
        chunk = block[pos:m.start()]
        if chunk and open_pa:
            parts.append(_esc(chunk))
        pos = m.end()
        closing, kind, name = m.group(1), m.group(2).lower(), m.group(3)
        if kind == "function":
            close_fn()
            if not closing and name:
                parts.append(_FN_HEAD + _esc(name) + _Q + ">")
                open_fn = True
        else:
            close_pa()
            if not closing and name:
                parts.append(_PA_HEAD + _esc(name) + _Q + ">")
                open_pa = True

    tail = block[pos:]
    if tail and open_pa:
        parts.append(_esc(tail))
    close_fn()
    parts.append(_ROOT_CLOSE)
    return "".join(parts)


def parse_block(block: str, specs: dict[str, dict[str, str]] | None = None
                ) -> list[tuple[str, dict[str, Any]]] | None:
    """用 expat 解析一个调用块，返回 ``(函数名, 参数)`` 列表。

    Args:
        block: ``tool_call`` 标签之间的原文。
        specs: 工具 schema 的 ``函数名 -> 参数类型`` 表；``None`` 时不按类型定型。

    Returns:
        若干个调用；重建后的文档 expat 也不认、或者块里没有函数时返回 ``None``，
        由调用方退回宽松扫描或当成正文。
    """
    if not block or not block.strip():
        return None
    doc = _rebuild(block)
    calls: list[tuple[str, dict[str, Any]]] = []
    state = {"fn": "", "pa": "", "buf": [], "args": {}}

    def start(tag, attrs):
        if tag == "function":
            state["fn"] = attrs.get("name", "")
            state["args"] = {}
        elif tag == "param" + "eter":
            state["pa"] = attrs.get("name", "")
            state["buf"] = []

    def end(tag):
        if tag == "param" + "eter" and state["pa"]:
            raw = "".join(state["buf"])
            if specs:
                tp = chat_protocol.param_type(specs, state["fn"], state["pa"])
                state["args"][state["pa"]] = chat_protocol.convert_param(raw, tp)
            else:
                state["args"][state["pa"]] = raw
            state["pa"] = ""
        elif tag == "function" and state["fn"]:
            calls.append((state["fn"], state["args"]))
            state["fn"] = ""

    def chars(data):
        if state["pa"]:
            state["buf"].append(data)

    p = expat.ParserCreate()
    p.StartElementHandler = start
    p.EndElementHandler = end
    p.CharacterDataHandler = chars
    try:
        p.Parse(doc, True)
    except expat.ExpatError:
        return None
    return calls or None

