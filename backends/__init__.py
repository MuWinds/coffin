"""平台层：coffin 里唯一知道自己在什么硬件上运行的地方。

模型代码在 import 时绑定本包的 ``ops`` 表，之后像调用一列设备原语那样调用它，
永远不知道是哪个平台在应答。这一层存在的全部理由就在这里：``hip_ops``、
``"cuda"`` 这个 device 字面量、``ops/dtypes.py`` 的 ``D``/``WF``、
``models/qwen35/tuning.py`` 的 ``ATTN_SPLIT`` 全是平台事实，它们搬到这里，
模型族才不用继续背着它们。

Module: ``coffin/backends``。与 ``backends.protocol`` 一起位于依赖图底部：
``ops/``、``models/``、``engine/``、``serving/``、``cache/`` 从这里 import，
本包不 import 它们任何一个。import 本包不得编译内核、分配设备张量、要求有
加速卡——纯 CPU 主机上它解析到纯 torch 的参考后端，测试套件和
``COFFIN_BACKEND=reference`` 冒烟运行就靠这一点。

Constraints:
    * 选择只做一次，在首次用到 ``ops`` 属性时确定，此后不再变化：没有运行时
      热切换。捕获了某个 backend 引用的代码会在进程整个
      生命周期里持有它。
    * ``ops`` 是一张表，不是一个模块：一次读进模块级别名（``ops = backends.ops``）
      再调用表里的条目。每个条目都可调用——参考实现会补齐所选 backend 缺的
      部分——所以正常路径上任何调用点都不得对条目做 ``None`` 判断。
    * ``device``/``act_dtype``/``weight_dtype`` 取自 ``caps``，用来替代模型代码
      现在写死的字面量。直接 import 它们，不要重新推导。
"""

from __future__ import annotations

import os
from typing import Any

from backends import protocol, registry
from backends.protocol import Backend, Caps, Ops, make_device
from backends.registry import (
    ENV_VAR,
    available_names,
    backend,
    caps,
    candidates,
    describe_all,
    select,
    status,
)

#. ``ops`` 与 ``device`` 是**惰性**的：本包在 import 期不解析后端，也不 import
#. 任何一个后端模块。首次读这两个名字时才做一次选择，结果缓存进模块全局。
#. 这不只是省一点启动时间——``backends.hip`` 自己 ``import torch``，而「本进程
#. 不许有 torch」是这条链路要证明的口径；import 期就选后端会让任何一句
#. ``from backends import protocol`` 把 torch 拉进一个本不该有它的进程。
#.
#. 但**名字拼错仍然要在 import 期就炸**：那是一条只读字符串的检查，不解析后端，
#. 也就不会拉进任何模块；而放过它的代价是整条推理路径悄悄降级到参考实现。

_pinned = (os.environ.get(ENV_VAR, "") or "").strip()
if _pinned and _pinned not in registry.BUILTIN:
    raise RuntimeError(
        f"{ENV_VAR}={_pinned!r} is not a known backend; "
        f"known: {', '.join(registry.BUILTIN)}. Unset it to auto-detect.")


def __getattr__(name: str) -> object:
    """惰性暴露 ``reference`` / ``ops`` / ``device``。

    Args:
        name: 属性名。

    Returns:
        ``reference`` 子模块，或首次解析出来的算子表 / 设备。

    Raises:
        AttributeError: 其它未定义的名字。
    """
    if name == "reference":
        # 先把名字塞进模块全局再返回：``from backends import reference`` 会走
        # ``_handle_fromlist`` → ``getattr(本包, "reference")``，而第二条 import 语句
        # 已经让 ``backends.reference`` 进了 ``sys.modules``，于是 ``import_module``
        # 不再给父包挂属性，``__getattr__`` 就会被同一个名字无限重入。
        import importlib                                 # noqa: PLC0415 - 只在首次访问
        module = importlib.import_module("backends.reference")
        globals()["reference"] = module
        return module
    if name == "ops":
        value = backend().ops()
        globals()["ops"] = value
        return value
    if name == "device":
        value = backend().device
        globals()["device"] = value
        _align_default_device(value)
        return value
    raise AttributeError(f"module 'backends' has no attribute {name!r}")


def _align_default_device(value: Any) -> None:
    """把张量库的**默认设备**对齐到后端声明的那一个。

    Args:
        value: ``backend().device`` 的返回值（``torch.device`` 或 ``DeviceRef``）。

    Note:
        这一步替代了 torch 路径里的 ``torch.set_default_device("cuda")``：没有 torch
        时，凡是「不给 device 的 ``tt.tensor``/``tt.Tensor(...)``」都落到 ``cpu``，
        权重于是留在宿主内存里——而 corex 的内核拿到宿主指针读出来是垃圾，还会把卡
        跑死（实测）。模型代码在 import 期就会问 ``backends.device``，所以把对齐放在
        这里，任何入口（``run_chat``/``engine_api``/``cxrt.run_qwen35``）都不必自己设。

        只在张量族是 ``cxrt.tt`` 时动手；有真 torch 时 torch 自己管这件事。
    """
    from backends import framework as _framework          # noqa: PLC0415 - 避免环
    from cxrt import dev as _dev                          # noqa: PLC0415 - 避免环

    lib = _framework.LIB
    setter = getattr(lib, "set_default_device", None)
    if setter is None or not _dev.enabled() or getattr(_framework, "is_torch", False):
        return
    text = str(value)
    if "cuda" in text:
        setter(text)


def reload() -> None:
    """重新解析 backend 选择，并刷新模块级的 ``ops``。

    由 ``engine_api.reload`` 的有序重载调用，那里会就地重建引擎模块。重载不改变
    选择本身（``COFFIN_BACKEND``）：它只是让变更过的 backend 表或能力记录被重新
    拾取，不是让进程换平台。

    Returns:
        无。``ops`` 和 ``device`` 就地重新绑定；已经把它们绑进局部名字的调用方
        仍持有旧值，重载顺序把本包排在所有绑定它的模块之前就是这个原因。
    """
    global ops, device
    # 下面这条指令压制的是「访问包内私有钩子」的告警，这里是有意保留的测试入口。
    registry._reset_for_tests(None)          # noqa: SLF001 - package-internal hook
    ops = backend().ops()
    device = backend().device
    _align_default_device(device)


#: 本包导出给引擎其余部分的名字。
__all__ = [
    "Backend", "Caps", "ENV_VAR", "Ops",
    "available_names", "backend", "caps", "candidates", "describe_all", "device",
    "make_device", "ops", "protocol", "reference", "registry",
    "reload", "select", "status",
]
