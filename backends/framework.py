"""推理链路绑定的那一套张量库：要么是真 ``torch``，要么是 :mod:`cxrt.tt`。

Module: ``coffin/backends``。模型、引擎、服务、corex 后端原本各写一行
``import torch``，这行的意思其实只有一句：「拿本进程在用的那套张量」。这套张量

* 在**有 torch 且没要求去 torch**时就是厂商 torch——CoreX 的 ABI 内核收的是
  它的 ``data_ptr``，所以这是默认（也是最快）的那条；
* 在 ``COFFIN_NO_TORCH=1``，或者进程里的 ``torch`` 已经被
  :mod:`cxrt.torchshim` 顶掉时，是 :mod:`cxrt.tt`——一个 torch 形状、底层落在
  :mod:`cxrt.xt`（自研 ``xt`` 存储与内核，**不含 numpy**）的壳。

选择在 import 时做一次，之后不再变（与 :mod:`backends` 的 backend 选择同一口径：
进程内没有热切换）。这样「链路里还有没有 torch」就变成一个可以静态检查的事实：
链路文件里不再出现 ``import torch``，只有 :data:`LIB` 这一个入口。

为什么不让 ``cxrt.tt`` 也挂 ``nn``：那会让 ``tt`` 与 ``ttnn`` 互相 import，在
``cxrt`` 包初始化期间形成半初始化模块；这层 facade 把方向固定成单向。

Constraints:
    * 本模块**不 import numpy**，也不 import ``coffin`` 里除 ``cxrt`` 之外的任何包。
    * ``COFFIN_NO_TORCH=1`` 时绝不 ``import torch``：判断顺序先看 ``sys.modules``，
      只有当 torch 不在场、且没有要求去 torch 时才尝试加载。
"""

from __future__ import annotations

import os
import sys
from types import ModuleType
from typing import Any

#: 这些值都算「要求去 torch」。与 ``run_chat`` / ``cxrt.install`` 用的口径一致。
_TRUTHY = {"1", "true", "yes", "on"}

#: 壳的模块名与文件名：用来把「真 torch」与「被顶掉的 torch」分开。
_SHIM_NAME = "cxrt.torchshim"


def _env_flag(name: str) -> bool:
    """读一个布尔环境变量。

    Args:
        name: 变量名。

    Returns:
        ``1/true/yes/on``（不区分大小写）返回 ``True``。
    """
    return os.environ.get(name, "").strip().lower() in _TRUTHY


def _is_shim(mod: ModuleType | None) -> bool:
    """判断 ``sys.modules['torch']`` 是不是 :mod:`cxrt.torchshim`。

    Args:
        mod: 待判定的模块；``None`` 直接返回 ``False``。

    Returns:
        是壳返回 ``True``。
    """
    if mod is None:
        return False
    if getattr(mod, "__name__", "") == _SHIM_NAME:
        return True
    path = str(getattr(mod, "__file__", "") or "").replace("\\", "/")
    return path.endswith("cxrt/torchshim.py")


def _real_torch() -> ModuleType | None:
    """找本进程里那套**真** torch。

    Returns:
        真 torch 模块；没有、或被壳顶掉、或要求去 torch时返回 ``None``。
    """
    if _env_flag("COFFIN_NO_TORCH"):
        return None
    mod = sys.modules.get("torch")
    if mod is not None:
        return None if _is_shim(mod) else mod
    try:
        import torch as mod                       # noqa: PLC0415 - 故意惰性
    except Exception:                              # pragma: no cover - 无 torch 的主机
        return None
    return None if _is_shim(mod) else mod


def _pick() -> ModuleType:
    """挑张量库。

    Returns:
        ``torch``（真）或 :mod:`cxrt.tt`。
    """
    mod = _real_torch()
    if mod is not None:
        return mod
    from cxrt import tt as _tt                     # noqa: PLC0415 - 避免循环导入
    return _tt


#: 链路绑定的张量库（模块对象）。**不要把它叫 ``tensor``**：链路里 ``tt.tensor(...)``
#: 是 torch 的建张量函数，模块级同名属性会把它盖掉。所以模块手柄叫 ``LIB``，
#: 而 ``tt.tensor`` 经本模块的 ``__getattr__`` 落到 ``LIB.tensor`` 那个函数上。
LIB: ModuleType = _pick()

#: 是不是真 torch。给少数需要「只有在真 torch 上才有意义」的分支判断用。
is_torch: bool = LIB is not None and not _is_shim(LIB) and getattr(
    LIB, "__name__", "") == "torch"

#: ``torch.nn`` 的等价：真 torch 取 ``torch.nn``，壳取 :mod:`cxrt.ttnn`。
if is_torch:
    nn = LIB.nn
else:
    from cxrt import ttnn as nn                    # noqa: PLC0415 - 只在壳模式加载

#: ``torch.nn.functional`` 的等价。
F = nn.functional

#: ``torch.distributed`` 的等价。壳模式下是 :mod:`cxrt.dist`（单进程空实现，
#: 集合通信是空操作），与 ``cxrt.install`` 注册的那个 ``torch.distributed`` 同口径。
if is_torch:
    _dist = getattr(LIB, "distributed", None)
    if _dist is None:                              # pragma: no cover - 极老的 torch
        import torch.distributed as _dist           # noqa: PLC0415
else:
    from cxrt import dist as _dist                 # noqa: PLC0415
dist = _dist

#: torch 的那几个短名字。``tt`` 里不能定义 ``float = float32``（会遮蔽模块内的内建
#: ``float``），所以只在 facade 上给；链路里 ``torch.float`` 这种拼法因此照旧可用。
float = getattr(LIB, "float", getattr(LIB, "float32", None))
float64 = getattr(LIB, "float64", getattr(LIB, "double", None))
double = getattr(LIB, "double", None)
int = getattr(LIB, "int", getattr(LIB, "int32", None))
int64 = getattr(LIB, "int64", None)
long = getattr(LIB, "long", getattr(LIB, "int64", None))
half = getattr(LIB, "half", getattr(LIB, "float16", None))
bool = getattr(LIB, "bool", getattr(LIB, "BOOL", None))


def __getattr__(name: str) -> Any:
    """未显式承接的名字一律顺延给 ``LIB``。

    Args:
        name: 属性名。

    Returns:
        ``LIB`` 上的同名属性（``tensor`` 函数 / ``Tensor`` / ``zeros`` / ``cuda`` …）。

    Raises:
        AttributeError: 两边都没有。
    """
    try:
        return getattr(LIB, name)
    except AttributeError:
        raise AttributeError(f"module 'backends.framework' has no attribute {name!r}") from None


__all__ = ["F", "LIB", "dist", "is_torch", "nn"]
