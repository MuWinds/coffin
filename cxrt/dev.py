"""设备存储：让 ``tt`` 里 ``device="cuda"`` 的张量真的落到显存上。

Module: ``coffin/cxrt``。只 import ``cxrt`` 与 ``cxrt.xt``，不 import torch、不 import
numpy。

这一层补的是层③的第一块地基（``docs/COREX-NO-TORCH.md`` §6 的分层表）：在它之前
``tt.Tensor`` 的 ``device`` 只是一个标签，``data`` 永远是宿主 ``xt.Array``，所以
``COFFIN_NO_TORCH=1`` 的进程里 hundreds 个 ``torch.empty(..., device="cuda")`` 只
在标签上像设备张量。从这里开始，设备是真设备：地址来自 ``cxrt`` 的池，视图仍是
``xt.Array``（步长与偏移的语义不变），内核拿 ``data_ptr()`` 就能用。

边界要说清楚：

* **算子还没搬。** 这一层只提供分配、清零、填充、H2D/D2H/D2D、dtype 转换和
  ``contiguous``。任何 ``xt.ops`` 落在设备存储上都会在 ``Storage.mem`` 处亮红——
  宿主 ``memoryview`` 对设备地址没有意义，静默算下去只会得到随机数。
* **默认关闭。** ``COFFIN_TT_DEV=1`` 才生效。算子面补齐之前打开它，链会在第一个
  没搬的算子上停住；那是有意的，比悄悄走一遍错误的数学好。
* **所有主机往返都记账。** ``stats()`` 里的 ``bridges`` 就是这个数字。层③的第二步
  是把这些往返逐个换成内核，记账表就是那一步的输入。

Constraints:
    * 设备视图只借地址，所有权在本模块的 ``Buffer`` 上：``Array → Storage(owner=Buffer)``，
      Storage 释放时 Buffer 随之回收进池。不要用 ``Storage.borrow`` 装自己分配的内存，
      那个按地址缓存，永远不会被回收。
    * 拷贝只支持**连续**视图。带步长的设备视图（转置、切片）要走 strided 拷贝内核，
      还没写；这里直接拒绝，而不是先拷贝成错的形状。
"""

from __future__ import annotations

import ctypes
import os
from typing import Any

from cxrt import xt
from cxrt.driver import Cudart
from cxrt.errors import RtError, ShapeError
from cxrt.memory import Allocator, HostBuffer
from cxrt.stream import Stream

#: 打开设备存储的开关。只有显式打开才把 ``device="cuda"`` 变成真显存；见模块头的
#: 「默认关闭」。
ENV_VAR = "COFFIN_TT_DEV"

#: 设备标记的默认值。CoreX 与 ROCm 都只暴露 ``cuda:0``，多卡由 ``set_index`` 改。
DEFAULT_TAG = "cuda:0"

#: 记账：分配次数、主机往返次数、搬过的字节数。诊断用，不参与任何判断。
_STATS = {"allocs": 0, "bridges": 0, "h2d_bytes": 0, "d2h_bytes": 0}

#: 进程级运行时。``None`` 表示还没打开。
_RUNTIME: Any = None

#: ``(nbytes) -> ctypes 数组类型`` 的缓存。每次 ``from_address`` 都新建类型会让
#: 一条解码路径多出几十个类型对象，缓存在这里只花一次。
_BLOCKS: dict[int, Any] = {}


def enabled() -> bool:
    """设备存储是否打开。

    Returns:
        ``COFFIN_TT_DEV`` 取 ``1`` / ``on`` / ``true`` 时为真。默认关。

    Note:
        读环境变量而不是模块级常量：``run_chat.py`` 与测试都要能在同一个进程里
        打开再关掉，缓存成常量会让第二个用例拿到第一个用例的状态。
    """
    return (os.environ.get(ENV_VAR, "") or "").strip().lower() in ("1", "on", "true")


def runtime() -> Any:
    """返回本进程的设备运行时，第一次调用时才打开。

    Returns:
        :class:`cxrt.Runtime`。分配器、流与设备序号都在里面。

    Raises:
        RtError: 驱动装载失败，或没有可见设备。

    Note:
        流被钉在**默认流**（句柄 0）上：``backends/corex`` 在没有 torch 的进程里所有内核
        都启动在 0 号流上（``corex._stream()`` 无 torch 时返回 ``0``），而这一层的
        H2D/D2H 必须排在同一批队列里，否则拷贝与内核会互相看见对方的中间状态（症状是
        偶发错值，不是崩溃）。``open_runtime`` 现在默认就返回默认流，这里显式再钉一次
        只是为了让「谁决定用哪条流」这件事在调用点可见。
    """
    global _RUNTIME
    if _RUNTIME is None:
        from cxrt import open_runtime

        rt = open_runtime()
        rt.stream = Stream.default(rt.cudart)
        _RUNTIME = rt
    return _RUNTIME


def set_runtime(rt: Any) -> None:
    """钉住运行时，供测试注入假驱动。

    Args:
        rt: 与 :class:`cxrt.Runtime` 同形的对象（``cudart`` / ``alloc`` / ``stream`` /
            ``index``）。

    Returns:
        无。传 ``None`` 清掉，下一次 :func:`runtime` 重新打开。
    """
    global _RUNTIME
    _RUNTIME = rt


def stats() -> dict[str, int]:
    """返回记账表的一份拷贝。

    Returns:
        ``allocs`` / ``bridges`` / ``h2d_bytes`` / ``d2h_bytes``。
    """
    return dict(_STATS)


def reset_stats() -> None:
    """清零记账。测试与一次性测量用。"""
    for key in _STATS:
        _STATS[key] = 0


def _block_type(nbytes: int) -> Any:
    """取（并缓存）一个能覆盖 ``nbytes`` 的 ``ctypes`` 字节数组类型。

    Args:
        nbytes: 字节数，正数。

    Returns:
        ``ctypes.c_char * nbytes``。
    """
    out = _BLOCKS.get(nbytes)
    if out is None:
        out = ctypes.c_char * nbytes
        _BLOCKS[nbytes] = out
    return out


def _addr(arr: xt.Array) -> int:
    """视图起点的设备地址。

    Args:
        arr: ``xt`` 数组，可能在设备上。

    Returns:
        存储起点 + 字节偏移。与 :attr:`xt.Array.ptr` 的区别在于这里**不要求**
        宿主存储：那个属性对设备视图是故意会抛的，这一层却正需要设备地址。
    """
    return arr.storage.ptr + arr.offset


def _numel(shape: tuple[int, ...]) -> int:
    """元素总数；空形状按标量 1 算。"""
    total = 1
    for size in shape:
        total *= int(size)
    return total


def _dense_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    """行主序的连续步长，单位是元素。"""
    acc = 1
    out: list[int] = []
    for size in reversed(shape):
        out.append(acc)
        acc *= int(size)
    return tuple(reversed(out))


def is_device(arr: xt.Array) -> bool:
    """数组是不是落在设备上。

    Args:
        arr: ``xt`` 数组。

    Returns:
        存储的 ``device`` 不是 ``cpu`` 时为真。判据是存储而不是张量标签：标签可以
        被随手写错，地址不会。
    """
    return getattr(arr.storage, "device", "cpu") != "cpu"


def _require_contiguous(arr: xt.Array, what: str) -> None:
    """拒绝带步长的视图。

    Args:
        arr: 要拷贝的数组。
        what: 报错前缀，指明是哪个调用点。

    Raises:
        ShapeError: 视图不连续。stride 拷贝内核还没写，先拷贝一半的形状会把数据
            摆到错误的位置。
    """
    if not arr.contiguous:
        raise ShapeError(f"{what}: {arr.shape} with strides {arr.strides} is not "
                         f"contiguous; a strided device copy kernel does not exist yet")


def alloc(shape: tuple[int, ...], dtype: xt.HType, tag: str = DEFAULT_TAG) -> xt.Array:
    """在设备上分配一块内存并包成数组视图。

    Args:
        shape: 形状，每维为正。
        dtype: 存储类型。
        tag: 设备标记，写进 ``Storage.device``。

    Returns:
        新数组，内容未定义（与 ``torch.empty`` 同语义）。

    Raises:
        ShapeError: 形状为空或某维非正。
        RtError: 显存不足。
    """
    shape_t = tuple(int(s) for s in shape)
    if any(size <= 0 for size in shape_t):
        raise ShapeError(f"dev.alloc{shape_t}: every dimension must be positive")
    rt = runtime()
    buf = rt.alloc.malloc(_numel(shape_t) * dtype.itemsize)
    _STATS["allocs"] += 1
    block = _block_type(buf.nbytes).from_address(buf.ptr)
    # 所有权挂在 Storage 上：``Array`` 只持有 Storage，Storage 释放时 Buffer 跟着回池。
    storage = xt.Storage(block, buf.nbytes, tag, False, buf)
    return xt.Array(storage, shape_t, _dense_strides(shape_t), dtype)


def zeros(shape: tuple[int, ...], dtype: xt.HType, tag: str = DEFAULT_TAG) -> xt.Array:
    """分配并清零。

    Args:
        shape: 形状。
        dtype: 存储类型。
        tag: 设备标记。

    Returns:
        全零数组。

    Raises:
        ShapeError: 形状非法。
        RtError: 显存不足。
    """
    out = alloc(shape, dtype, tag)
    rt = runtime()
    rt.cudart.memset(_addr(out), 0, _numel(out.shape) * out.dtype.itemsize,
                     rt.stream.handle)
    return out


def fill(arr: xt.Array, value: float) -> None:
    """把设备数组填成一个值。

    Args:
        arr: 设备上的连续数组。
        value: 填充值，按数组 dtype 换算。

    Raises:
        ShapeError: 视图不连续。
        RtError: 拷贝失败。

    Note:
        走主机往返：设备侧 ``fill`` 内核还没写，而精确的 dtype 换算在宿主 ``xt`` 上
        已经存在。这条记账在 ``stats()["bridges"]`` 里。
    """
    _require_contiguous(arr, "dev.fill")
    host = xt.Array.full(arr.shape, float(value), arr.dtype)
    _upload_into(arr, host)


def _upload_into(dst: xt.Array, src: xt.Array) -> None:
    """把宿主数组按字节搬进设备数组（两者都连续、同 dtype）。

    Args:
        dst: 设备目标。
        src: 宿主来源。

    Raises:
        RtError: 驱动拒绝拷贝。
        ShapeError: dtype 或形状不一致。
    """
    if dst.dtype != src.dtype or dst.shape != src.shape:
        raise ShapeError(f"upload {src.shape}/{src.dtype} into {dst.shape}/{dst.dtype}")
    nbytes = _numel(src.shape) * src.dtype.itemsize
    rt = runtime()
    rt.cudart.copy_h2d(_addr(dst), _addr(src), nbytes, rt.stream.handle)
    _STATS["h2d_bytes"] += nbytes
    _STATS["bridges"] += 1


def to_device(arr: xt.Array, tag: str = DEFAULT_TAG) -> xt.Array:
    """把宿主数组拷到设备。

    Args:
        arr: 宿主上的连续数组。
        tag: 目标设备标记。

    Returns:
        设备上的新数组。

    Raises:
        ShapeError: 来源不连续，或来源已经在设备上。
    """
    if is_device(arr):
        raise ShapeError("dev.to_device: source is already on a device")
    _require_contiguous(arr, "dev.to_device")
    out = alloc(arr.shape, arr.dtype, tag)
    _upload_into(out, arr)
    return out


def to_host_span(arr: xt.Array) -> xt.Array:
    """把设备数组（允许带步长）**视图覆盖的那一段**搬回宿主，视图原样重建。

    与 :func:`to_host` 的区别：那个只搬视图自己那一小段、只接受连续视图；这个是按
    视图的**包围盒**（``Array.nbytes``）搬，再按同样的 ``shape``/``strides`` 重建宿主
    视图（偏移归零，因为基址挪到了视图起点）。归约、转置这类运算的输入天生是带步长
    的设备视图。

    Note:
        只搬包围盒、**不搬整块 storage**：激活经常是几百 MiB 缓冲区里的一小块视图，
        按 storage 搬会把「一个 5×2560 的激活」变成「2 GiB 的往返」（q123 实测）。

    Args:
        arr: 设备上的数组，视图与否都行。

    Returns:
        宿主上的同形视图，与 ``arr`` 指向同样的相对位置。

    Raises:
        ShapeError: 来源本来就在宿主上，或包围盒是空的。
        RtError: 驱动拒绝拷贝。
    """
    return to_host_window(arr)


def to_host_storage(arr: xt.Array) -> xt.Array:
    """把设备数组所在 ``storage`` 的整块字节搬回宿主，视图（含 ``offset``）原样重建。

    什么时候必须用这条：内核会**越过视图**去读底层存储的场合（``drop_axis`` 出来的
    0 维视图 + ``red_len``/``red_stride``）。包围盒（:func:`to_host_window`）在这种情况下
    只覆盖视图自己的那一段，内核读出去就是垃圾（q126 的 ``sum dim1``/``cumsum1``
    就是这样错的）。

    Args:
        arr: 设备上的数组。

    Returns:
        宿主视图，``shape``/``strides``/``offset`` 与 ``arr`` 完全一致。

    Raises:
        ShapeError: 来源在宿主上或存储是空的。
        RtError: 驱动拒绝拷贝。
    """
    if not is_device(arr):
        raise ShapeError("dev.to_host_storage: source is already on the host")
    nbytes = int(arr.storage.nbytes)
    if nbytes <= 0:
        raise ShapeError(f"dev.to_host_storage: {arr.shape} has an empty storage")
    rt = runtime()
    host_buf = HostBuffer(rt.cudart, nbytes)
    rt.cudart.copy_d2h(host_buf.ptr, arr.storage.ptr, nbytes, rt.stream.handle)
    _STATS["d2h_bytes"] += nbytes
    _STATS["bridges"] += 1
    block = _block_type(nbytes).from_address(host_buf.ptr)
    storage = xt.Storage(block, nbytes, "cpu", False, host_buf)
    return xt.Array(storage, arr.shape, arr.strides, arr.dtype, arr.offset)


def to_host_window(arr: xt.Array, nbytes: int | None = None) -> xt.Array:
    """把设备视图从**视图起点**起的一段字节搬回宿主。

    Args:
        arr: 设备数组。
        nbytes: 要搬多少字节；``None`` 表示视图的包围盒（``Array.nbytes``）。归约/扫描
            要传 ``red_len * red_stride``——它们会**越过视图本身**去读底层存储。

    Returns:
        宿主上的同形视图：基址挪到视图起点，所以 ``offset`` 归零。

    Raises:
        ShapeError: 来源在宿主上，或要搬的字节数不是正数。
        RtError: 驱动拒绝拷贝。
    """
    if not is_device(arr):
        raise ShapeError("dev.to_host_window: source is already on the host")
    span = int(arr.nbytes)
    want = span if nbytes is None else max(int(nbytes), span)
    if want <= 0:
        raise ShapeError(f"dev.to_host_window: {arr.shape} has an empty window")
    rt = runtime()
    host_buf = HostBuffer(rt.cudart, want)
    rt.cudart.copy_d2h(host_buf.ptr, _addr(arr), want, rt.stream.handle)
    _STATS["d2h_bytes"] += want
    _STATS["bridges"] += 1
    block = _block_type(want).from_address(host_buf.ptr)
    storage = xt.Storage(block, want, "cpu", False, host_buf)
    return xt.Array(storage, arr.shape, arr.strides, arr.dtype, 0)


#: 懒建的 cublas GEMM 面；`False` 表示试过但不可用。
_GEMM: Any = None


def addr(arr: xt.Array) -> int:
    """返回视图起点的设备字节地址。

    Args:
        arr: 设备数组（视图也行）。

    Returns:
        裸地址，给 C ABI 当指针用。
    """
    return _addr(arr)


def gemm_ops() -> Any:
    """懒建（并缓存）cublas GEMM 面。

    Returns:
        ``cxrt.linalg.GemmOps``；库不可用时返回 ``None``，调用方退回宿主往返。
    """
    global _GEMM
    if _GEMM is None:
        try:
            from cxrt import linalg
            _GEMM = linalg.GemmOps(linalg.Cublas())
        except Exception:
            _GEMM = False
    return _GEMM or None


def to_host(arr: xt.Array) -> xt.Array:
    """把设备数组拷回宿主。

    Args:
        arr: 设备上的连续数组。

    Returns:
        宿主上的新数组，形状与 dtype 不变。

    Raises:
        ShapeError: 视图不连续，或来源本来就在宿主上。
        RtError: 驱动拒绝拷贝。
    """
    if not is_device(arr):
        raise ShapeError("dev.to_host: source is already on the host")
    _require_contiguous(arr, "dev.to_host")
    nbytes = _numel(arr.shape) * arr.dtype.itemsize
    rt = runtime()
    host_buf = HostBuffer(rt.cudart, nbytes)
    rt.cudart.copy_d2h(host_buf.ptr, _addr(arr), nbytes, rt.stream.handle)
    _STATS["d2h_bytes"] += nbytes
    _STATS["bridges"] += 1
    block = _block_type(nbytes).from_address(host_buf.ptr)
    storage = xt.Storage(block, nbytes, "cpu", False, host_buf)
    return xt.Array(storage, arr.shape, _dense_strides(arr.shape), arr.dtype)


def cast(arr: xt.Array, target: xt.HType) -> xt.Array:
    """换 dtype；设备上走主机往返。

    Args:
        arr: 来源数组（宿主或设备）。
        target: 目标 dtype。

    Returns:
        目标 dtype 的数组，位置与来源相同（设备→设备，宿主→宿主）。

    Raises:
        RtError: 拷贝失败。

    Note:
        设备侧的类型转换内核还没写。这里走 D2H → ``xt.Array.astype`` → H2D，数值
        与将来那个内核的口径一致（同一套舍入规则就在 ``xt`` 里）。
    """
    if arr.dtype == target:
        return arr
    if not is_device(arr):
        return arr.astype(target)
    host = to_host(arr) if arr.contiguous else to_host_span(arr)
    _STATS["bridges"] += 1
    return to_device(host.astype(target), getattr(arr.storage, "device", DEFAULT_TAG))


def _run_offsets(shape: tuple[int, ...], strides: tuple[int, ...],
                 itemsize: int) -> tuple[list[int], int, int]:
    """把任意步长视图拆成「连续小段」的字节偏移表。

    Args:
        shape: 视图形状。
        strides: 元素步长。
        itemsize: 单个元素字节数。

    Returns:
        ``(offsets, run_bytes, record_bytes)``：每一段的起点偏移（相对视图原点）、
        每段字节数（``run_bytes``）、相邻段起点之间的字节跨度。
    """
    from .xt.array import _coords                              # noqa: PLC0415 - 避免环

    if not shape:
        return [0], itemsize, itemsize
    if shape[-1] == 1 or strides[-1] == 1:
        run_bytes = shape[-1] * itemsize
        record_bytes = strides[-1] * itemsize if strides[-1] != 1 else run_bytes
        outer_shape, outer_strides = shape[:-1], strides[:-1]
        offsets = [sum(c * s * itemsize for c, s in zip(cs, outer_strides))
                   for cs in _coords(outer_shape)]
        return offsets, run_bytes, record_bytes
    offsets = [sum(c * s * itemsize for c, s in zip(cs, strides)) for cs in _coords(shape)]
    return offsets, itemsize, itemsize


def _copy_runs(dst: xt.Array, src: xt.Array, *, to_device: bool) -> int:
    """按小段搬运一个带步长视图，逐段求地址。

    Args:
        dst: 目标视图。
        src: 来源视图，形状与步长与 ``dst`` 一致。
        to_device: ``True`` 走 H2D，``False`` 走 D2H。

    Returns:
        搬了多少字节。

    Raises:
        RtError: 驱动拒绝拷贝。
    """
    offsets, run_bytes, _ = _run_offsets(dst.shape, dst.strides, dst.dtype.itemsize)
    rt = runtime()
    dst_base, src_base = _addr(dst), _addr(src)
    total = 0
    for off in offsets:
        if to_device:
            rt.cudart.copy_h2d(dst_base + off, src_base + off, run_bytes, rt.stream.handle)
        else:
            rt.cudart.copy_d2h(dst_base + off, src_base + off, run_bytes, rt.stream.handle)
        total += run_bytes
    return total


def copy_into(dst: xt.Array, src: xt.Array) -> None:
    """把 ``src`` 写进 ``dst``（原地，两者形状相同）。

    Args:
        dst: 目标；连续走一次整块拷贝，带步长则按连续小段逐段拷贝。
        src: 来源，形状与 dtype 必须一致；带步长时按同样的分段走。

    Raises:
        ShapeError: 形状或 dtype 不一致，或一侧连续、另一侧带步长（分段对不上）。
        RtError: 驱动拒绝拷贝。
    """
    if dst.shape != src.shape:
        raise ShapeError(f"copy_into: {src.shape} into {dst.shape}")
    if dst.dtype != src.dtype:
        raise ShapeError(f"copy_into: {src.dtype} into {dst.dtype}")
    rt = runtime()
    dst_dev, src_dev = is_device(dst), is_device(src)
    if dst_dev and not src_dev and not dst.contiguous:
        if src.strides != dst.strides or src.offset != dst.offset:
            raise ShapeError(f"copy_into: strided destination {dst.shape}/{dst.strides} "
                             f"needs a source view with the same geometry, got "
                             f"{src.shape}/{src.strides}")
        total = _copy_runs(dst, src, to_device=True)
        _STATS["h2d_bytes"] += total
        _STATS["bridges"] += 1
        return
    _require_contiguous(dst, "copy_into(dst)")
    _require_contiguous(src, "copy_into(src)")
    nbytes = _numel(src.shape) * src.dtype.itemsize
    if dst_dev and src_dev:
        rt.cudart.copy_d2d(_addr(dst), _addr(src), nbytes, rt.stream.handle)
    elif dst_dev:
        rt.cudart.copy_h2d(_addr(dst), _addr(src), nbytes, rt.stream.handle)
        _STATS["h2d_bytes"] += nbytes
        _STATS["bridges"] += 1
    elif src_dev:
        rt.cudart.copy_d2h(_addr(dst), _addr(src), nbytes, rt.stream.handle)
        _STATS["d2h_bytes"] += nbytes
        _STATS["bridges"] += 1
    else:
        raise ShapeError("copy_into: both operands are on the host; use xt.Array.copy_from")


__all__ = ["DEFAULT_TAG", "ENV_VAR", "alloc", "cast", "copy_into", "enabled", "fill",
           "is_device", "reset_stats", "runtime", "set_runtime", "stats", "to_device",
           "addr", "gemm_ops", "to_host", "to_host_span", "to_host_storage", "to_host_window", "zeros"]

