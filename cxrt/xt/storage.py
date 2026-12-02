"""宿主/设备内存的持有者：``xt`` 的存储层，**不 import numpy**。

Module: ``coffin/cxrt/xt``。只 import ``ctypes``。

存储的唯一职责是「一块有地址的字节」，视图（:class:`~cxrt.xt.array.Array`）只记住
自己的偏移与步长。这样 slice/transpose/expand 都是元数据操作，谁也不必为「多一个
视图」付一次拷贝。

宿主内存统一用 ctypes 数组而不是 ``bytearray``：``ctypes.addressof`` 直接给出内核
要的裸指针，``memoryview`` 给出 ``struct`` 要的可写缓冲，两个都不需要额外鞋拔子。
设备内存则走 :meth:`Storage.borrow`——地址是驱动给的，这里只包一层不接管所有权。
"""

from __future__ import annotations

import ctypes

#: 借用的设备内存在这个进程里包成 ctypes 数组时的引用表：``Array`` 只持有 Storage，
#: 而 ctypes 的 ``from_address`` 对象一旦被回收，裸指针仍然有效但 memoryview 失效，
#: 所以按地址缓存一份，保证同一块设备内存只包一次。
_BORROWED: dict[tuple[int, int], "Storage"] = {}


class Storage:
    """一块字节内存。

    Attributes:
        nbytes: 字节数。
        device: 这块内存所在设备的标记（``cpu`` 或 ``cuda:0`` 之类）。
    """

    __slots__ = ("_buf", "_mem", "nbytes", "device", "_owned", "_closed", "_owner")

    def __init__(self, buf: ctypes.Array, nbytes: int, device: str,
                 owned: bool, owner: object = None) -> None:
        self._buf = buf
        # 视图按需构造：设备地址上也允许存在 ``Storage``（内核要的是地址），但谁去碰
        # ``mem`` 都必须是错误——见 :attr:`mem`。宿主存储第一次访问时再建 ``B`` 视图，
        # 省掉每个设备块一次无用的 ``cast``。
        self._mem = None
        self.nbytes = int(nbytes)
        self.device = device
        self._owned = owned
        self._closed = False
        # 包来的内存要有人一直引用着：``mmap`` 被回收、页面就会被撤掉，
        # 而裸地址看上去仍然有效，读起来是随机数据。
        self._owner = owner

    # 构造 ---------------------------------------------------------------

    @classmethod
    def host(cls, nbytes: int) -> "Storage":
        """分配一块宿主内存（内容为零）。

        Args:
            nbytes: 字节数。

        Returns:
            新的存储块。

        Raises:
            ValueError: 尺寸非正。
        """
        if nbytes <= 0:
            raise ValueError(f"Storage.host({nbytes}): size must be positive")
        return cls((ctypes.c_char * nbytes)(), nbytes, "cpu", True)

    @classmethod
    def wrap(cls, buffer: object, device: str = "cpu") -> "Storage":
        """把已有的可写缓冲包成一整块存储（零拷贝）。

        Args:
            buffer: ``memoryview`` / ctypes 数组 / ``bytearray`` 等支持 buffer 协议的对象。
            device: 设备标记。

        Returns:
            包好的存储块；所有权不归本对象，所以关掉时不会释放对方的内存。
        """
        mem = memoryview(buffer)
        if not mem.c_contiguous:
            raise ValueError("Storage.wrap needs a contiguous buffer")
        block = (ctypes.c_char * mem.nbytes).from_buffer(mem)
        return cls(block, mem.nbytes, device, False, mem)

    @classmethod
    def borrow(cls, ptr: int, nbytes: int, device: str = "cuda:0") -> "Storage":
        """借一块设备内存：有地址、能读写，但**不**归本对象释放。

        Args:
            ptr: 设备地址。
            nbytes: 字节数。
            device: 设备标记。

        Returns:
            借用视图；同一地址重复借用返回同一个对象，避免重复包壳。

        Raises:
            ValueError: 地址或尺寸非法。
        """
        key = (int(ptr), int(nbytes))
        cached = _BORROWED.get(key)
        if cached is not None:
            return cached
        if key[0] <= 0 or key[1] <= 0:
            raise ValueError(f"Storage.borrow({ptr:#x}, {nbytes}): invalid span")
        block = (ctypes.c_char * key[1]).from_address(key[0])
        storage = cls(block, key[1], device, False)
        _BORROWED[key] = storage
        return storage

    # 元数据 -------------------------------------------------------------

    @property
    def ptr(self) -> int:
        """整块存储的起始地址。"""
        if self._closed:
            raise ValueError("storage is closed")
        return ctypes.addressof(self._buf)

    @property
    def mem(self) -> memoryview:
        """整块存储的 ``memoryview``，``struct`` 与内核都吃它。

        Raises:
            ValueError: 存储不在宿主上。设备地址没有宿主内存视图：``xt`` 的算子全是
                CPU 内核，让它们照着一个设备地址算下去只会得到随机数，所以这里必须
                亮红，而不是返回一块看起来能用的缓冲。
        """
        if self._closed:
            raise ValueError("storage is closed")
        if self.device != "cpu":
            raise ValueError(
                f"storage lives on {self.device}: xt kernels are host-only, and no "
                f"device kernel exists for this operation")
        if self._mem is None:
            # 统一成 ``B``（无符号字节）视图：ctypes 数组原生的 ``c`` 格式不支持切片
            # 赋值，而 ``struct`` 与 :meth:`Array._write_flat` 都通过切片写字节。
            self._mem = memoryview(self._buf).cast("B")
        return self._mem

    def release(self) -> None:
        """解除引用。宿主内存随 GC 回收；借来的内存本来就不归我们。幂等。"""
        if self._closed:
            return
        self._closed = True
        self._mem = None
        self._owner = None

    def __repr__(self) -> str:                              # pragma: no cover - 展示
        return f"Storage({self.nbytes} B, device={self.device})"


__all__ = ["Storage"]
