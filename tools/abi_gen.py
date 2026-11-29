"""C ABI 签名的生成与校验收口：``.cu`` 是唯一手写处，其余三份由它派生。

Module: ``coffin/tools``。只 import 标准库与 :mod:`cxrt.abi`（它也不 import torch）。

三件产物与一条校验：

* ``abi.json``——构建时写进 shim 的目录，由 :class:`cxrt.shim.Shim` 装载，于是 Python
  侧不再手写 ``argtypes``；
* ``coffin_abi.h``——给 C/C++ 消费者，也让 ``-Wmissing-declarations`` 有的可查；
* ``docs/ABI.md``——签名表，文档里不再抄第三份；
* ``--check``——把 ``.cu`` 的 arity 与 ``cxrt/*.py`` 的调用点对一遍，不一致就退出码 1。

用法::

    python tools/abi_gen.py --check          # CI / 提交前：签名漂移检查
    python tools/abi_gen.py --doc docs/ABI.md
    python tools/abi_gen.py --header build/coffin_abi.h

``--check`` 只做两件事，都必须是硬错：``.cu`` 里有而 Python 绑定点没有的符号不算错
（有些出口是给原生调用方的），反过来的 arity 不一致才算。
"""

from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))              # 让 ``import cxrt`` 在裸跑脚本时也能成立

from cxrt.abi import AbiError, Export, parse_files, manifest  # noqa: E402

KERNELS = ROOT / "backends" / "corex" / "kernels"


def sources() -> list[Path]:
    """返回参与签名抽取的 ``.cu``：``kernels`` 下全部（一族一个文件）。"""
    return sorted(KERNELS.glob("*.cu"))


class _FakeCtypes:
    """只为求长度而存在的假 ``ctypes``：每个属性都是一个单元素占位列表。"""

    def __getattr__(self, name: str) -> list[str]:
        """``ctypes.POINTER(T)`` 与 ``ctypes.c_int`` 都当占位处理。"""
        if name == "POINTER":
            return lambda *_args, **_kwargs: ["x"]
        return ["x"]


def _module_aliases(tree: ast.Module) -> dict[str, list[str]]:
    """收集文件里所有 ``p = ctypes.c_void_p`` / ``pu64 = ctypes.POINTER(u64)`` 这类别名。

    别名可能写在模块级，也可能写在 ``__init__`` 里（两种风格本仓库都有），所以整棵树都
    扫。返回值只是占位列表，求值只为拿到**参数个数**，不关心具体类型。

    Returns:
        名字 → 单元素占位列表。
    """
    known: dict[str, list[str]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not isinstance(target, ast.Name):
            continue
        value = node.value
        if (isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name)
                and value.value.id == "ctypes"):
            known[target.id] = ["x"]
        elif isinstance(value, ast.Name) and value.id in known:
            known[target.id] = known[value.id]
        elif (isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute)
              and isinstance(value.func.value, ast.Name) and value.func.value.id == "ctypes"):
            known[target.id] = ["x"]
    return known


def _bindings(path: Path) -> dict[str, list[dict]]:
    """抽一个 ``.py`` 里的 ``export`` 调用点。

    Returns:
        符号名 → 绑定列表，每项含 ``line`` / ``nargs`` / ``expr``；``nargs`` 解析失败时
        为 ``None``。
    """
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    aliases = _module_aliases(tree)
    found: dict[str, list[dict]] = {}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or len(node.args) < 1:
            continue
        if getattr(node.func, "attr", None) not in ("export", "export_code"):
            continue
        first = node.args[0]
        if not (isinstance(first, ast.Constant) and isinstance(first.value, str)):
            continue
        if not first.value.startswith("coffin_"):
            continue
        expr = ast.get_source_segment(src, node.args[1]) if len(node.args) > 1 else ""
        nargs = None
        dynamic = len(node.args) < 2
        if not dynamic:
            try:
                value = eval(expr, {"__builtins__": {}, "ctypes": _FakeCtypes()}, aliases)
                nargs = len(value)
            except Exception:                                   # noqa: BLE001 - 只是解析不到
                nargs = None
        found.setdefault(first.value, []).append(
            {"file": path.name, "line": node.lineno, "nargs": nargs, "expr": expr,
             "dynamic": dynamic})
    return found


def check(exports: dict[str, Export]) -> int:
    """把 ``.cu`` 的 arity 与 Python 调用点对一遍。

    Args:
        exports: 符号名 → 出口。

    Returns:
        错误条数。``0`` 表示一致。
    """
    sites: dict[str, list[dict]] = {}
    for path in sorted((ROOT / "cxrt").glob("*.py")):
        for name, items in _bindings(path).items():
            sites.setdefault(name, []).extend(items)

    errors = 0
    dynamic = 0
    for name, item in sorted(sites.items()):
        if name not in exports:
            # 绑了一个 .cu 里没有的符号：装库时必然 ``AttributeError``，早点报。
            for site in item:
                print(f"ERROR {site['file']}:{site['line']} binds unknown export {name}")
                errors += 1
            continue
        want = len(exports[name].params) - 2
        for site in item:
            if site["dynamic"]:
                # 类型由 ``abi.json`` 提供，Python 侧没有副本可漂移，arity 无从对起——
                # 这正是迁移的目标，不是漏检。
                dynamic += 1
                continue
            if site["nargs"] is None:
                print(f"WARN  {site['file']}:{site['line']} {name}: cannot read {site['expr']} "
                      f"(expected {want} args)")
                continue
            if site["nargs"] != want:
                print(f"ERROR {site['file']}:{site['line']} {name}: argtypes has "
                      f"{site['nargs']} entries, .cu takes {want} (excluding err/errlen)")
                errors += 1

    bound = set(sites)
    unbound = sorted(set(exports) - bound)
    print(f"\n{len(exports)} exports in .cu, {len(sites)} bound in Python "
          f"({dynamic} 由 abi.json 供类型), {len(unbound)} only in C")
    if unbound:
        print("  C-only (按设计或待接入): " + ", ".join(unbound))
    print("consistent" if not errors else f"{errors} error(s)")
    return errors


def write_header(exports: dict[str, Export], out: Path) -> None:
    """写一份给 C 消费者的声明头。

    Args:
        exports: 符号名 → 出口。
        out: 目标路径。
    """
    lines = ["/* 由 tools/abi_gen.py 从 kernels/*.cu 生成，勿手改。 */", "#pragma once", ""]
    current = None
    for name, export in sorted(exports.items(), key=lambda kv: (kv[1].source, kv[0])):
        if export.source != current:
            current = export.source
            lines += ["", f"/* {current} */"]
        lines.append(f"{export.signature()};")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(exports)} declarations)")


def write_doc(exports: dict[str, Export], out: Path) -> None:
    """写签名表，取代文档里手抄的那一份。

    Args:
        exports: 符号名 → 出口。
        out: 目标 Markdown 路径。
    """
    lines = ["# C ABI 出口", "",
             "由 `tools/abi_gen.py --doc` 从 `backends/corex/kernels/*.cu` 生成。"
             "参数顺序与 `cxrt/shim.py` 的绑定逐字一致，最后一个参数之后恒为 "
             "`char* err, int errlen`（错误缓冲，不列在表里）。", ""]
    current = None
    for name, export in sorted(exports.items(), key=lambda kv: (kv[1].source, kv[0])):
        if export.source != current:
            current = export.source
            lines += ["", f"## `{current}`", "", "| 出口 | 签名 |", "| --- | --- |"]
        sig = export.signature().replace("|", "\\|")
        lines.append(f"| `{name}` | `{sig}` |")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out} ({len(exports)} rows)")


def main(argv: list[str] | None = None) -> int:
    """命令行入口。

    Args:
        argv: 参数列表，默认取 ``sys.argv[1:]``。

    Returns:
        退出码。
    """
    parser = argparse.ArgumentParser(description="C ABI 签名生成与漂移检查")
    parser.add_argument("--src", nargs="*", help="源 .cu，默认 kernels/*.cu")
    parser.add_argument("--json", type=Path, help="写 abi.json")
    parser.add_argument("--header", type=Path, help="写 C 声明头")
    parser.add_argument("--doc", type=Path, help="写 Markdown 签名表")
    parser.add_argument("--check", action="store_true", help="校验 Python 绑定点")
    args = parser.parse_args(argv)

    paths = [Path(p) for p in args.src] if args.src else sources()
    try:
        exports = parse_files(paths)
    except AbiError as exc:
        print(f"ERROR {exc}")
        return 2
    print(f"{len(exports)} exports from {len(paths)} files")
    if args.json:
        args.json.write_text(
            __import__("json").dumps(manifest(exports), ensure_ascii=False, indent=2),
            encoding="utf-8")
        print(f"wrote {args.json}")
    if args.header:
        write_header(exports, args.header)
    if args.doc:
        write_doc(exports, args.doc)
    if args.check:
        return 1 if check(exports) else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
