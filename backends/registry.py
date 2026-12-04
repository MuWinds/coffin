"""为本进程挑出唯一要跑的后端：环境变量覆盖，然后自动探测，最后参考实现。

选择只发生一次，在 import 时，此后不再重来：没有运行时热切换，换后端就是换进程。
顺序是固定且刻意平淡的——``COFFIN_BACKEND``（精确名字）优先，方便调试和 A/B；
否则逐个探测清单里的后端，第一个报告可用的胜出，纯 torch 参考实现作为兜底的最后一
个候选。

一份清单，三个手写模块

:data:`BUILTIN` 是唯一的后端清单，每一项都要真代码：``hip`` 有内核、调优和一条编译
路径，``corex`` 同样带着自己的内核与 C ABI 构建，``reference`` 是其余一切解析到的兜
底。清单短到能一眼读完，所以这里没有发现层——按文件名扫目录的布局只装得下声明，而
这三个后端各自的内核、切块和编译路径，一份声明表达不了。

谁认领这台主机由后端自己判定，不由这里的顺序判定。``hip`` 和 ``corex`` 共享
``cuda`` 命名空间，两者的 :func:`probe` 因此是互斥的：``hip`` 要求 ROCm 构建标记
（``torch.version.hip`` 已设置），``corex`` 要求它不是 ROCm 构建、且设备名匹配
Iluvatar。一个按构建标记认卡、一个按设备名认卡，同一台主机上最多只有一个答
``True``。

Module: ``coffin/backends``。与 ``protocol`` 一起位于依赖图底部：它可以 import
``torch``、``protocol`` 以及内置后端模块，不得 import ``coffin/ops``、``models``、
``engine``、``serving`` 或 ``cache`` 里的任何东西。

Constraints:
    * ``select()`` 是唯一会就后端选择抛出异常的地方。它必须点名被请求的后端、试过的
      每个候选，以及每个候选的 :meth:`reason`——一个被悄悄选中的参考后端，看起来
      就和一个莫名其妙很慢的部署一模一样。
    * 显式的 ``COFFIN_BACKEND`` 绝不会落到别的后端。拼写错误或坏掉的构建必须响亮
      地失败；悄悄改跑参考实现只会把故障藏在 10 倍减速后面。
    * import 本模块不得编译、构建或探测任何东西：它只 import 内置模块、读它们的名
      字。纯 CPU 主机上的 ``import backends`` 必须能跑，测试套件就指望这一点。
"""

from __future__ import annotations

import importlib
import os
from typing import Sequence

from backends.protocol import Backend, Caps, Ops

#: 按名字钉住后端的环境变量；为空或未设置表示自动探测。只在 import
#: :mod:`coffin.backends` 时读一次。
ENV_VAR = "COFFIN_BACKEND"

#: 手写后端清单，按声明顺序排列。三项都是需要真代码的模块，清单短到能一眼读完，
#: 所以没有第二处要同步的地方：``backends/`` 里有哪些平台，这个元组就说完了。
#:
#: ``hip`` 和 ``corex`` 共用 ``cuda`` 命名空间，但它们的 probe 互斥（ROCm 构建标记
#: 对设备名），所以谁胜出不由这里的顺序决定。``reference`` 放最后，因为它永远报可
#: 用，排在它后面的后端都到不了。
BUILTIN: tuple[str, ...] = ("hip", "corex", "reference")

#: 每个内置后端在本包内的模块名。
_BUILTIN_MODULE = {
    "hip": "backends.hip",
    "corex": "backends.corex",
    "reference": "backends.reference",
}

#: 每个内置后端的探测优先级，只用于排序。参考实现排最后因为它永远报可用；
#: ``hip`` 和 ``corex`` 是故意同优先级的——它们的 probe 互斥，一块卡归谁不该由排序
#: 决定。
_BUILTIN_PRIORITY = {"hip": 0, "corex": 0, "reference": 1000}

#: 自身**硬 import torch** 的后端。在去 torch 的进程里它们不是「探测失败」，而是
#: 压根不能进场：import 它们就等于把真 torch 拉进一个必须没有 torch 的进程。所以
#: 先看模式，再决定要不要 import。
_TORCH_ONLY: frozenset[str] = frozenset({"hip"})


def _torch_allowed() -> bool:
    """本进程是否允许使用真 torch。

    Returns:
        允许为 ``True``。判断口径与 :mod:`backends.framework` 完全同一条：那边说
        「本进程的张量族是 :mod:`cxrt.tt`」，那边就不许有 torch 入场。
    """
    from backends import framework                     # noqa: PLC0415 - 避免循环导入
    return bool(framework.is_torch)


class Candidate:
    """一个可被选中的后端，以及它在排序里的位置。

    Attributes:
        name: 后端标识符，即 ``COFFIN_BACKEND`` 接受的名字。
        backend: 协议驱动的模块。
        priority: 平局裁决，越小越优。参考实现取最大值，所以永远排最后。
    """

    __slots__ = ("name", "backend", "priority", "error")

    def __init__(self, name: str, backend: Backend | None, priority: int = 0,
                 error: str = "") -> None:
        """记录一个后端及其优先级。

        Args:
            name: 后端标识符，即 ``COFFIN_BACKEND`` 接受的名字。
            backend: 协议驱动的模块；import 失败时为 ``None``。
            priority: 平局裁决，越小越优。参考实现取最大值，所以永远排最后。
            error: import 失败的原因；正常加载时为空串。
        """
        self.name = name
        self.backend = backend
        self.priority = priority
        self.error = error

    def rank(self) -> tuple[int, str]:
        """排序键：优先级在先，名字兜底。

        Returns:
            ``(priority, name)``。末尾的名字让顺序成为全序，两个同优先级的后端就不
            会让选择结果取决于 import 顺序。
        """
        return (self.priority, self.name)


def _builtins() -> tuple[Candidate, ...]:
    """加载每一个手写后端。

    Returns:
        按 :data:`BUILTIN` 声明顺序，每个一项 :class:`Candidate`。**只有张量库缺失**
        造成的 ``ImportError`` 会被记成「不可用」；其它异常照旧抛出，因为那是本仓库
        自己的 bug，不是某个恰好不在的平台。``hip`` 需要真 torch，所以在去 torch 的
        进程里它自然落进前一类。
    """
    out = []
    for name in BUILTIN:
        if name in _TORCH_ONLY and not _torch_allowed():
            out.append(Candidate(name, None, priority=_BUILTIN_PRIORITY[name],
                                 error="requires real torch (COFFIN_NO_TORCH=1)"))
            continue
        try:
            module = importlib.import_module(_BUILTIN_MODULE[name])
        except ImportError as exc:
            out.append(Candidate(name, None, priority=_BUILTIN_PRIORITY[name],
                                 error=f"{type(exc).__name__}: {exc}"))
            continue
        out.append(Candidate(name, module, priority=_BUILTIN_PRIORITY[name]))
    return tuple(out)


def candidates() -> tuple[Candidate, ...]:
    """返回所有可选后端，优先级高的在前。

    Returns:
        清单里每个后端一项，按 :meth:`Candidate.rank` 排序。参考实现因为优先级最高
        而排最后，这正是它成为保证兜底的原因。
    """
    return tuple(sorted(_builtins(), key=Candidate.rank))


def _backend_named(name: str) -> Backend | None:
    """按名字解析一个后端，不探测它。

    Args:
        name: 来自 ``COFFIN_BACKEND`` 或调用方的后端标识符。

    Returns:
        后端对象；这个名字不在清单里时返回 ``None``。查的是一个字典，所以解析名字
        不付探测或 import 目录的代价。

    Raises:
        ImportError: 具名内置后端存在但模块 import 不了。这里报出来而不是吞掉，
            因为一个被显式钉住却悄悄变成别的后端的情形，正是这一层要防的故障。
    """
    module_name = _BUILTIN_MODULE.get(name)
    if module_name is None:
        return None
    if name in _TORCH_ONLY and not _torch_allowed():
        raise RuntimeError(
            f"backend {name!r} requires real torch, but this process runs without it "
            f"(COFFIN_NO_TORCH=1): importing it would put torch back into sys.modules")
    return importlib.import_module(module_name)


def available_names() -> tuple[str, ...]:
    """返回本次构建可选的后端名，按探测顺序。

    Returns:
        名字列表，优先级最高的在先。清单就是 :data:`BUILTIN`，所以加一个手写后端只
        要往它和 ``_BUILTIN_MODULE`` 里各加一行，别处都不用动。
    """
    return tuple(candidate.name for candidate in candidates())


def _load(name: str) -> Backend:
    """按名字解析后端，失败时连同已知名字一起抛出。

    Args:
        name: 后端标识符。

    Returns:
        后端对象。

    Raises:
        KeyError: 清单里没有这个名字。消息会列出可用项，因为拼错名字是最常见的原因。
        RuntimeError: 名字对，但这台主机的张量库让该后端 import 不起来（例如去 torch
            的进程里显式要 ``hip``）。
    """
    try:
        backend = _backend_named(name)
    except ImportError as exc:
        raise RuntimeError(
            f"{ENV_VAR}={name!r} cannot be imported on this host: {exc}") from exc
    if backend is None:
        raise KeyError(f"unknown backend {name!r}; known: {', '.join(available_names())}")
    return backend

def _describe(candidate: Candidate) -> str:
    """给某个候选生成一行状态，供选择错误的文案使用。

    Args:
        candidate: 后端以及它在排序里的位置。

    Returns:
        ``"name: state (reason)"``。只在失败路径上调用，因为生成 reason 可能 import
        一个可选依赖不存在的后端。
    """
    if candidate.backend is None:
        return f"{candidate.name}: import failed ({candidate.error})"
    try:
        present = candidate.backend.probe()
        ok = candidate.backend.usable() if present else False
        why = "" if ok else (candidate.backend.reason() or "not usable")
    except Exception as exc:                      # pragma: no cover - 探测出错
        return f"{candidate.name}: probe raised {type(exc).__name__}: {exc}"
    state = "usable" if ok else ("present, unusable" if present else "absent")
    return f"{candidate.name}: {state}{(' (' + why + ')') if why else ''}"


def select(requested: str | None = None) -> Backend:
    """为本进程挑一个后端。

    Args:
        requested: 来自 ``COFFIN_BACKEND`` 的后端名；``None`` 表示读环境变量再自动
            探测。显式传值供测试使用，这样不必改环境变量就能走到失败路径。

    Returns:
        选中的后端。

    Raises:
        RuntimeError: 显式给的名字不是已知后端，或显式指定的后端不可用。消息会逐个
            列出候选及其探测结果和 reason，因为常见原因是主机上的驱动或工具链问题，
            而不是名字写错。
        RuntimeError: 自动探测找不到任何可用后端。这只有当参考后端本身坏掉时才可能
            发生，所以那段消息就是一份 bug 报告。
    """
    explicit = requested if requested is not None else os.environ.get(ENV_VAR, "")
    explicit = (explicit or "").strip()

    if explicit:
        try:
            backend = _load(explicit)
        except KeyError as exc:
            raise RuntimeError(
                f"{ENV_VAR}={explicit!r} is not a known backend; "
                f"known: {', '.join(available_names())}. Unset it to auto-detect."
            ) from exc
        if not backend.usable():
            raise RuntimeError(
                f"{ENV_VAR}={explicit!r} was requested but is not usable on this "
                f"host: {backend.reason() or 'no reason reported'}. "
                f"Unset it to auto-detect, or set {ENV_VAR}=reference to run the "
                f"pure-torch backend.\nCandidates: "
                + "; ".join(_describe(candidate) for candidate in candidates()))
        return backend

    for candidate in candidates():
        if candidate.backend is None:
            continue
        try:
            if candidate.backend.probe() and candidate.backend.usable():
                return candidate.backend
        except Exception:                          # pragma: no cover - 探测出错
            continue

    raise RuntimeError(
        "no usable backend: the reference backend reported unusable, which is a bug "
        "in backends.reference rather than a host problem.\nCandidates: "
        + "; ".join(_describe(candidate) for candidate in candidates()))


#: 选中的后端。任何需要选择结果的地方都 import 下面某个访问器，而不是直接拿这个名字。
_backend: Backend | None = None


def backend() -> Backend:
    """返回进程级后端，首次使用时才做选择。

    Returns:
        选中的后端；每次调用都是同一个对象，因为选两次要么会重建内核，要么会让进程
        的两部分对设备产生分歧。

    Raises:
        RuntimeError: 选择失败，带上 :func:`select` 的诊断信息。
    """
    global _backend
    if _backend is None:
        _backend = select()
    return _backend


def _reset_for_tests(module: Backend | None = None) -> None:
    """强行改写记忆化的选择结果，好让测试去跑另一个后端。

    Args:
        module: 要钉住的后端，绕过 :func:`select`；``None`` 清掉记忆，下次
            :func:`backend` 调用重新选择。

    Returns:
        无。不是公开 API：它存在是因为重载过后端包的测试必须能重新钉住模块级的表。
    """
    global _backend
    _backend = module


def ops() -> Ops:
    """返回所选后端的完整算子表。

    Returns:
        表，每个名字都可调用：后端的原生条目，加上它没实现的一切的参考实现。模型
        代码在 import 时绑定的就是这个对象。

    Raises:
        RuntimeError: 选择失败。
    """
    return backend().ops()


def caps() -> Caps:
    """返回所选后端的能力记录。

    Returns:
        模型代码用来读 dtype、设备和行为标志的那条记录。

    Raises:
        RuntimeError: 选择失败。
    """
    return backend().caps()


def status() -> str:
    """渲染所选后端的一行启动横幅。

    Returns:
        ``backend=hip device=cuda:0 native=17/44 graph=1 autotune=1``。它替代传输层
        原先打印的 ``hip=...`` 字段：没有这一行，一次悄悄回退到参考实现的运行看起来
        就像模型慢，而不是内核没编出来。

    Raises:
        RuntimeError: 选择失败。
    """
    b = backend()
    c = b.caps()
    return (f"backend={c.name} device={b.device} "
            f"native={len(c.native)}/{len(Ops.NAMES)} "
            f"graph={int(c.graph)} autotune={int(c.autotune)}")


def describe_all() -> Sequence[str]:
    """为每个候选渲染一行状态，供诊断转储使用。

    Returns:
        按探测顺序，每个候选一条 ``name: state``。与 :func:`status` 不同，它会碰每个
        后端的 ``probe``，所以这是诊断调用而不是启动调用。坏掉的后端不会从这份转储里
        消失：``probe`` 抛异常的那一行带着异常类型出现，而不是被略去。
    """
    return tuple(_describe(candidate) for candidate in candidates())
