"""验收「推理链路里没有真 torch，也没有 numpy」：静态清点 + 运行时身份断言。

Module: ``coffin/tools``。只 import 标准库，自己**不 import torch**——它是那条线本身
的守卫，不该依赖被守卫的东西。

两件事分开做：

* ``--static``（默认含）：把引擎里所有 ``import torch`` / ``torch.*`` 的模块清点出来，
  按「corex 推理链路 / 其它」分组打印。链路里唯一允许出现 ``import torch`` 的文件是
  :mod:`backends.framework`——它是「本进程用哪套张量」的唯一入口，在去 torch 的模式下
  那一行根本不会执行。
* ``--runtime``：在一个**干净的子进程**里直接 import 推理链路的所有模块（不装任何
  壳），然后断言 ``'torch' not in sys.modules`` 与 ``'numpy' not in sys.modules``。
  任一不成立就退出码 1——这是硬门。

用法::

    python tools/audit_no_torch.py                  # 先清点，再跑运行时断言
    python tools/audit_no_torch.py --static         # 只清点
    python tools/audit_no_torch.py --runtime --imports models.qwen35,engine_api,backends.corex

退出码 ``0`` 表示运行时断言全过（静态清点不影响退出码）。
"""

from __future__ import annotations

import argparse
import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: 推理链路（corex 那张卡上真正会跑的）模块/包。清点时它们归一组，其余归另一组。
_CHAIN = (
    "run_chat.py", "engine_api.py", "quantized_load.py", "int8_weights.py",
    "cxrt", "ops", "models/qwen35", "models/qwen4exp", "backends/corex",
    "backends/protocol.py", "backends/registry.py", "backends/framework.py",
    "serving", "engine", "cache", "utils/mm_input.py",
)

#: 链路里**允许**出现 ``import torch`` 的文件：张量族入口本身。它那几行只在
#: 「本进程决定用真 torch」时执行，去 torch 模式下走进 ``cxrt.tt`` 分支。
_ALLOWED = ("backends/framework.py",)

#: 运行时断言里默认要 import 的模块：模型的表层、量化加载器、corex 后端本身、两条
#: 模型的实现（4B 的 qwen35 与 occamy 的 qwen4exp）以及它们共用的旁路。
_DEFAULT_IMPORTS = ("models.qwen35", "models.qwen4exp", "quantized_load", "engine_api",
                    "backends.corex", "backends.framework", "ops", "cache", "utils.mm_input",
                    "cxrt.tt", "cxrt.dist")

#: 子进程脚本：**不装壳**，直接 import，再断言进程里根本没有 torch 与 numpy。
_CHILD = """
import os
import sys

# 这个子进程验的是「链路不靠真 torch 也能 import」，不是「这台主机有没有卡」：把
# ``COFFIN_BACKEND`` 之类的强制选择清掉，否则 ``models.qwen35`` 会因为
# 「corex 这张卡不可用」而拒载，看起来像 torch 的问题，其实不是。
for _name in ("COFFIN_BACKEND", "COFFIN_PREFILL_NK", "COFFIN_LAYER_DRIVER"):
    os.environ.pop(_name, None)

# 在装了 torch 的卡上也要走无 torch 那条：这是被验的口径本身。
os.environ["COFFIN_NO_TORCH"] = "1"

import importlib

bad = []
for name in __MODS__:
    try:
        importlib.import_module(name)
    except Exception as exc:
        bad.append((name, type(exc).__name__ + ": " + str(exc).replace("\\n", " ")[:200]))

import backends
from backends import framework as tt

print("torch_in_modules:", "torch" in sys.modules)
print("numpy_in_modules:", "numpy" in sys.modules)
print("backend:", backends.backend().name)
print("tensor_mod:", getattr(tt.Tensor, "__module__", "?"))
print("framework:", getattr(getattr(tt, "LIB", None), "__name__", "?"))
print("leaks:", ",".join(sorted(n for n in sys.modules
                                if n.split(".")[0] in ("torch", "numpy"))) or "-")
for name, err in bad:
    print("IMPORT-FAIL", name, err)
print("RESULT", "OK" if not bad and "torch" not in sys.modules and "numpy" not in sys.modules
      else "FAIL")
sys.exit(0 if not bad and "torch" not in sys.modules and "numpy" not in sys.modules else 1)
"""


def _chain_modules() -> list[Path]:
    """收集引擎里的 .py 文件（跳过测试、工具、文档构件）。

    Returns:
        文件列表。
    """
    out = []
    for p in ROOT.rglob("*.py"):
        parts = p.relative_to(ROOT).parts
        if any(x in parts for x in (".git", "__pycache__", "tests", "tools")):
            continue
        out.append(p)
    return sorted(out)


def _count(name: str = "torch", imports_only: bool = False) -> tuple[int, int, list[tuple[str, int, int]]]:
    """清点某个外部依赖的 ``import`` 与属性引用。

    Args:
        name: 顶层模块名，``"torch"`` 或 ``"numpy"``。
        imports_only: 只数 import 行（属性引用不计）。

    Returns:
        ``(import 行数总计, 属性引用总计, [(相对路径, import 行, 引用数)])``。
    """
    import re

    pat_import = re.compile(rf"^\s*(import {name}\b|from {name}(\.[\w]+)* import)", re.M)
    alts = f"({name}|np)" if name == "numpy" else f"({name})"
    pat_ref = re.compile(rf"\b{alts}\.")
    total_import = 0
    total_ref = 0
    rows: list[tuple[str, int, int]] = []
    for p in _chain_modules():
        text = p.read_text(encoding="utf-8")
        n_import = len(pat_import.findall(text))
        n_ref = 0 if imports_only else len(pat_ref.findall(text))
        if n_import:
            rel = str(p.relative_to(ROOT)).replace("\\", "/")
            rows.append((rel, n_import, n_ref))
            total_import += n_import
            total_ref += n_ref
    rows.sort(key=lambda r: -r[1])
    return total_import, total_ref, rows


def _in_chain(rel: str) -> bool:
    """判断一个相对路径是否属于 corex 推理链路。

    Args:
        rel: 相对仓库根的 posix 路径。

    Returns:
        属于返回 ``True``。
    """
    for entry in _CHAIN:
        if entry.endswith(".py"):
            if rel == entry:
                return True
        elif rel == entry or rel.startswith(entry + "/"):
            return True
    return False


def _static() -> int:
    """打印清点结果。

    Returns:
        0。
    """
    total_import, total_ref, rows = _count("torch", imports_only=False)
    chain = [r for r in rows if _in_chain(r[0]) and r[0] not in _ALLOWED]
    other = [r for r in rows if not _in_chain(r[0])]
    allowed = [r for r in rows if _in_chain(r[0]) and r[0] in _ALLOWED]
    print(f"模块里出现 `import torch`: {len(rows)} 个，import 行 {total_import} 条，"
          f"`torch.` 引用 {total_ref} 处")
    print(f"  其中 corex 推理链路 {len(chain)} 个 / 其它 {len(other)} 个\n")
    print("  [corex 链路]")
    for rel, n_import, n_ref in chain:
        print(f"    {rel:<44} import={n_import}  refs={n_ref}")
    if allowed:
        print("\n  [链路里唯一允许的入口]")
        for rel, n_import, n_ref in allowed:
            print(f"    {rel:<44} import={n_import}  refs={n_ref}")
    if other:
        print("\n  [不在链路里]")
        for rel, n_import, n_ref in other:
            print(f"    {rel:<44} import={n_import}  refs={n_ref}")

    n_import, n_ref, nrows = _count("numpy", imports_only=False)
    nchain = [r for r in nrows if _in_chain(r[0])]
    print(f"\n链路里出现 `import numpy`: {len(nchain)} 个模块，import 行 {n_import} 条，"
          f"`numpy.`/`np.` 引用 {n_ref} 处（链路外另有 "
          f"{len(nrows) - len(nchain)} 个模块，不在本条口径里）")
    for rel, c_import, c_ref in nchain:
        print(f"    {rel:<44} import={c_import}  refs={c_ref}")
    print()
    return 0


def _runtime(imports: tuple[str, ...]) -> int:
    """在干净子进程里断言进程里没有真 torch，也没有 numpy。

    Args:
        imports: 要在子进程里 import 的模块名。

    Returns:
        0 表示断言全过。
    """
    code = _CHILD.replace("__MODS__", repr(list(imports)))
    proc = subprocess.run([sys.executable, "-B", "-c", code], cwd=str(ROOT),
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    print(proc.stdout.rstrip())
    fields = {}
    for line in proc.stdout.splitlines():
        key, sep, value = line.partition(":")
        if sep and key.strip() in {"torch_in_modules", "numpy_in_modules", "backend",
                                   "tensor_mod", "framework", "leaks"}:
            fields[key.strip()] = value.strip()
    import_fail = [ln for ln in proc.stdout.splitlines() if ln.startswith("IMPORT-FAIL")]
    ok = (proc.returncode == 0
          and fields.get("torch_in_modules") == "False"
          and fields.get("numpy_in_modules") == "False"
          and fields.get("tensor_mod") == "cxrt.tt"
          and not import_fail)
    if not ok:
        if import_fail:
            print("FAIL: 有链路模块在无 torch 的进程里 import 不起来——还有调用点依赖真 torch")
        elif fields.get("torch_in_modules") != "False" or fields.get("numpy_in_modules") != "False":
            print(f"FAIL: 进程里混进了 {fields.get('leaks', '?')}")
        else:
            print("FAIL: 运行时断言不成立（张量族不是 cxrt.tt）")
        return 1
    print(f"OK: 进程里没有 torch 也没有 numpy —— 张量族是 {fields.get('framework', '?')}，"
          f"选中的后端是 {fields.get('backend', '?')}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """命令行入口。

    Args:
        argv: 参数列表；``None`` 读 ``sys.argv``。

    Returns:
        进程退出码。
    """
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--static", action="store_true", help="只做清点")
    ap.add_argument("--runtime", action="store_true", help="只做运行时断言")
    ap.add_argument("--imports", default=",".join(_DEFAULT_IMPORTS),
                    help="运行时断言里要 import 的模块名，逗号分隔")
    args = ap.parse_args(argv)

    do_static = args.static or not (args.static or args.runtime)
    do_runtime = args.runtime or not (args.static or args.runtime)

    rc = 0
    if do_static:
        rc |= _static()
    if do_runtime:
        rc |= _runtime(tuple(m for m in args.imports.split(",") if m))
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
