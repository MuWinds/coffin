"""单进程的 ``torch.distributed`` 等价件：没初始化、world 1、集合通信是空操作。

Module: ``coffin/cxrt``。推理链路里 ``dist`` 只承担三件事：问「有没有初始化」、
问「world 多大」，以及在 world==1 时把集合通信当空操作走完。真 torch
（或者 ``COFFIN_NO_TORCH=1`` 下 ``cxrt.install`` 注册的 ``torch.distributed``）
在单卡上是同一个语义，本模块把那份语义做成一个可以直接 import 的模块，好让
链路文件写 ``from backends import framework as tt`` 之后仍有 ``tt.dist`` 可用。

多卡（TP/EP/PP）不走这里：那条路要么由厂商 torch 的 ``torch.distributed`` 提供，
要么在去 torch 的模式下由 :mod:`cxrt.p2p` 的 IPC 句柄交换接管。所以这里的
``all_gather_object`` 收到非空请求、``init_process_group`` 收到 world>1 时会
明确报错，而不是静默给出错误结果。

Constraints:
    * 不 import torch、不 import numpy。
"""

from __future__ import annotations

from typing import Any


class _ReduceOp:
    """``torch.distributed.ReduceOp`` 的常量面。"""

    SUM = "sum"
    MAX = "max"
    MIN = "min"
    PRODUCT = "prod"
    AVG = "avg"
    BAND = "band"
    BOR = "bor"
    BXOR = "bxor"


#: :class:`_ReduceOp` 的实例，与 ``torch.distributed.ReduceOp`` 同名导出。
ReduceOp = _ReduceOp

#: 既不是真 ``nccl`` 也不是 ``gloo``：一个占位名字，日志里能看出是单进程路径。
_BACKEND = "cxrt-single"


def is_available() -> bool:
    """有分布式能力吗。

    Returns:
        恒为 ``False``：本模块只覆盖单进程。
    """
    return False


def is_initialized() -> bool:
    """进程组初始化了吗。

    Returns:
        恒为 ``False``。
    """
    return False


def is_mpi_available() -> bool:
    """MPI 后端可用吗。

    Returns:
        恒为 ``False``。
    """
    return False


def is_nccl_available() -> bool:
    """NCCL 后端可用吗。

    Returns:
        恒为 ``False``。
    """
    return False


def get_backend(group: Any = None) -> str:
    """返回后端名。

    Args:
        group: 进程组，忽略。

    Returns:
        占位后端名。
    """
    return _BACKEND


def get_rank(group: Any = None) -> int:
    """本进程在组内的 rank。

    Args:
        group: 进程组，忽略。

    Returns:
        恒为 ``0``。
    """
    return 0


def get_world_size(group: Any = None) -> int:
    """组内进程数。

    Args:
        group: 进程组，忽略。

    Returns:
        恒为 ``1``。
    """
    return 1


def init_process_group(*args: Any, **kwargs: Any) -> None:
    """初始化进程组。

    Args:
        *args: 忽略。
        **kwargs: ``world_size`` 大于 1 时直接报错。

    Raises:
        RuntimeError: 要求多进程。
    """
    world = kwargs.get("world_size")
    if world is None and args:
        world = args[0]
    if world not in (None, "", 0, 1, "1"):
        raise RuntimeError(
            "cxrt.dist 只覆盖单进程；多卡请用真 torch 的 torch.distributed，"
            "或者在 corex 的 p2p 路径上传 IPC 句柄")


def destroy_process_group(group: Any = None) -> None:
    """销毁进程组（空操作）。

    Args:
        group: 忽略。

    Returns:
        无。
    """
    return None


def barrier(*args: Any, **kwargs: Any) -> None:
    """屏障（world 1 时是空操作）。

    Args:
        *args: 忽略。
        **kwargs: 忽略。

    Returns:
        无。
    """
    return None


def all_reduce(tensor: Any = None, *args: Any, **kwargs: Any) -> Any:
    """全归约（world 1 时原样返回）。

    Args:
        tensor: 参与归约的张量。
        *args: 忽略。
        **kwargs: 忽略。

    Returns:
        作用于 ``tensor`` 时返回 ``None``（与 torch 一致：原地完成）。
    """
    del tensor, args, kwargs
    return None


def all_gather(tensor_list: Any = None, tensor: Any = None, *args: Any, **kwargs: Any) -> None:
    """全收集：world 1 时把唯一一份抄进列表第 0 个槽。

    Args:
        tensor_list: 输出列表。
        tensor: 本地张量。
        *args: 忽略。
        **kwargs: 忽略。

    Returns:
        无。
    """
    if tensor_list is None or tensor is None:
        return None
    if len(tensor_list) != 1:
        raise RuntimeError(
            f"cxrt.dist 的 all_gather 只支持 world=1（收到 {len(tensor_list)} 个槽）")
    tensor_list[0].copy_(tensor)
    return None


def all_gather_object(object_list: Any, obj: Any, *args: Any, **kwargs: Any) -> None:
    """对象全收集：world 1 时把本进程的对象放进第 0 个槽。

    Args:
        object_list: 输出列表。
        obj: 本进程对象。
        *args: 忽略。
        **kwargs: 忽略。

    Returns:
        无。
    """
    if object_list is None:
        return None
    if len(object_list) != 1:
        raise RuntimeError(
            f"cxrt.dist 的 all_gather_object 只支持 world=1（收到 {len(object_list)} 个槽）；"
            "多卡句柄交换要走真 torch.distributed 或 cxrt.p2p")
    object_list[0] = obj
    return None


def broadcast(tensor: Any = None, src: int = 0, *args: Any, **kwargs: Any) -> Any:
    """广播（world 1 时原样返回）。

    Args:
        tensor: 张量。
        src: 源 rank，忽略。
        *args: 忽略。
        **kwargs: 忽略。

    Returns:
        ``None``（原地完成）。
    """
    del tensor, src, args, kwargs
    return None


def broadcast_object_list(object_list: Any, src: int = 0, *args: Any, **kwargs: Any) -> None:
    """对象广播（world 1 时原样返回）。

    Args:
        object_list: 对象列表。
        src: 源 rank，忽略。
        *args: 忽略。
        **kwargs: 忽略。

    Returns:
        无。
    """
    del object_list, src, args, kwargs
    return None


def send(tensor: Any, dst: int, *args: Any, **kwargs: Any) -> None:
    """点对点发送：单进程没有对端。

    Args:
        tensor: 张量。
        dst: 目的 rank。
        *args: 忽略。
        **kwargs: 忽略。

    Raises:
        RuntimeError: 恒抛出。
    """
    raise RuntimeError(f"cxrt.dist: send(to rank {dst}) 需要多进程传输层")


def recv(tensor: Any, src: int, *args: Any, **kwargs: Any) -> None:
    """点对点接收：单进程没有对端。

    Args:
        tensor: 张量。
        src: 源 rank。
        *args: 忽略。
        **kwargs: 忽略。

    Raises:
        RuntimeError: 恒抛出。
    """
    raise RuntimeError(f"cxrt.dist: recv(from rank {src}) 需要多进程传输层")


def new_group(*args: Any, **kwargs: Any) -> None:
    """建子组：单进程没有子组。

    Args:
        *args: 忽略。
        **kwargs: 忽略。

    Returns:
        恒为 ``None``（调用方按「没有可用的 p2p/NCCL 组」处理）。
    """
    del args, kwargs
    return None


def get_group_rank(group: Any, global_rank: int) -> int:
    """组内 rank（world 1 时恒 0）。

    Args:
        group: 忽略。
        global_rank: 忽略。

    Returns:
        恒为 ``0``。
    """
    del group, global_rank
    return 0


#: ``torch.distributed.nn`` 的最小等价：只有 ``all_reduce``（world 1 时恒等）。
class _NN:
    """``torch.distributed.nn`` 的壳。"""

    @staticmethod
    def all_reduce(tensor: Any, *args: Any, **kwargs: Any) -> Any:
        """全归约（world 1 时原样返回张量）。

        Args:
            tensor: 张量。
            *args: 忽略。
            **kwargs: 忽略。

        Returns:
            ``tensor`` 本身。
        """
        del args, kwargs
        return tensor


nn = _NN

group = object
