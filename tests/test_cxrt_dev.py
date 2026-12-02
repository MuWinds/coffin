"""``cxrt.dev`` 的单元测试：设备存储、往返与 dtype 转换。

Module: ``coffin/tests``。没有卡时能验的是**数据流**，不是吞吐：假驱动用真宿主内存
冒充显存地址，所以 H2D/D2H/D2D 走的是真 memcpy，副本内容可以逐字节比较。内核启动
仍然要卡，这里只守三件事——分配真的落到运行时上、视图共享地址、以及宿主内核碰到
设备存储必须报错而不是算出随机数。
"""

from __future__ import annotations

import ctypes
import os
import unittest

import support  # noqa: F401 - 侧效：把 coffin/ 放进 sys.path

from cxrt import dev
from cxrt import tt
from cxrt import xt
from cxrt.errors import ShapeError
from cxrt.memory import Allocator
from cxrt.stream import Stream


class FakeCudart:
    """用真宿主内存模拟的设备驱动。

    地址是真的（``malloc`` 返回一块 ctypes 缓冲的首地址），所以 ``xt`` 的视图与
    ``ctypes.memmove`` 都能直接按地址读写；只有「设备」这个标签是假的。
    """

    def __init__(self) -> None:
        self._device: dict[int, ctypes.Array] = {}
        self._host: dict[int, ctypes.Array] = {}
        self.copies = 0

    def _alloc(self, nbytes: int, table: dict[int, ctypes.Array]) -> int:
        if nbytes <= 0:
            raise ValueError(f"malloc({nbytes}): size must be positive")
        block = (ctypes.c_char * nbytes)()
        # 地址必须是缓冲自己的地址：``Storage`` 会用 ``from_address`` 把它包成设备
        # 内存，合成一个假数字等于让所有视图指向未映射页。
        ptr = ctypes.addressof(block)
        table[ptr] = block
        return ptr

    def _of(self, table: dict[int, ctypes.Array], ptr: int, nbytes: int) -> ctypes.Array:
        for base, block in table.items():
            if base <= ptr and ptr + nbytes <= base + len(block):
                return block
        raise ValueError(f"address {ptr:#x}+{nbytes} is not in this fake space")

    def malloc(self, nbytes: int) -> int:
        return self._alloc(nbytes, self._device)

    def free(self, ptr: int) -> None:
        self._device.pop(ptr, None)

    def malloc_host(self, nbytes: int) -> int:
        return self._alloc(nbytes, self._host)

    def free_host(self, ptr: int) -> None:
        self._host.pop(ptr, None)

    def memset(self, ptr: int, value: int, nbytes: int, stream: int | None = None) -> None:
        block = self._of(self._device, ptr, nbytes)
        ctypes.memset(ctypes.addressof(block), value & 0xFF, nbytes)

    def copy_h2d(self, dst: int, src: int, nbytes: int, stream: int | None = None) -> None:
        ctypes.memmove(dst, src, nbytes)
        self.copies += 1

    def copy_d2h(self, dst: int, src: int, nbytes: int, stream: int | None = None) -> None:
        ctypes.memmove(dst, src, nbytes)
        self.copies += 1

    def copy_d2d(self, dst: int, src: int, nbytes: int, stream: int | None = None) -> None:
        ctypes.memmove(dst, src, nbytes)
        self.copies += 1

    def stream_create(self) -> int:
        return 1

    def stream_destroy(self, handle: int) -> None:
        return None

    def stream_sync(self, handle: int) -> None:
        return None

    def device_sync(self) -> None:
        return None


class _Runtime:
    """与 :class:`cxrt.Runtime` 同形的四件套。"""

    def __init__(self) -> None:
        self.cudart = FakeCudart()
        self.alloc = Allocator(self.cudart, retain_bytes=0)
        self.stream = Stream.create(self.cudart)
        self.index = 0


class DeviceStorageTest(unittest.TestCase):
    """``COFFIN_TT_DEV=1`` 下 ``device="cuda"`` 是真的设备存储。"""

    def setUp(self) -> None:
        self._env = os.environ.get(dev.ENV_VAR)
        os.environ[dev.ENV_VAR] = "1"
        self._rt = _Runtime()
        dev.set_runtime(self._rt)
        dev.reset_stats()

    def tearDown(self) -> None:
        dev.set_runtime(None)
        if self._env is None:
            os.environ.pop(dev.ENV_VAR, None)
        else:
            os.environ[dev.ENV_VAR] = self._env

    def test_zeros_land_on_the_device(self) -> None:
        """分配要走运行时，标签与存储必须同时是设备。

        守的是层③的入口条件：``device="cuda"`` 若只改标签，后面的内核拿到的是宿主
        地址，症状是「能跑但输出乱」。
        """
        t = tt.zeros((2, 3), dtype=tt.float32, device="cuda")
        self.assertEqual(t.data.storage.device, "cuda:0")
        self.assertNotEqual(t.data_ptr(), 0)
        self.assertEqual(t.to("cpu").tolist(), [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        # 宿主内核拿不到设备地址：``ptr`` 会抛，这正是「算子还没搬」时的正确表现。
        with self.assertRaises(ValueError):
            t.data.ptr
        self.assertGreaterEqual(dev.stats()["allocs"], 1)
        self.assertGreaterEqual(dev.stats()["d2h_bytes"], 24)

    def test_full_survives_the_round_trip(self) -> None:
        """``full`` 在设备上买不到「初值即填好」，值要能来回一趟不变。"""
        t = tt.full((4,), 3.0, dtype=tt.float32, device="cuda")
        self.assertEqual(t.to("cpu").tolist(), [3.0, 3.0, 3.0, 3.0])
        self.assertGreaterEqual(dev.stats()["bridges"], 1)

    def test_cast_stays_on_the_device(self) -> None:
        """dtype 转换不能把张量悄悄搬回宿主：``to`` 之后存储仍是设备。"""
        t = tt.full((2, 2), 1.5, dtype=tt.float32, device="cuda")
        bf = t.to(tt.bfloat16)
        self.assertEqual(bf.dtype, tt.bfloat16)
        self.assertEqual(bf.data.storage.device, "cuda:0")
        self.assertEqual(bf.to("cpu").dtype, tt.bfloat16)
        self.assertAlmostEqual(bf.to("cpu").tolist()[0][0], 1.5)

    def test_copy_between_devices(self) -> None:
        """设备到设备的 ``copy_`` 只看内容，不看中间落在哪。"""
        src = tt.full((3,), 7.0, dtype=tt.float32, device="cuda")
        dst = tt.zeros((3,), dtype=tt.float32, device="cuda")
        dst.copy_(src)
        self.assertEqual(dst.to("cpu").tolist(), [7.0, 7.0, 7.0])

    def test_views_share_the_address(self) -> None:
        """reshape/切片是元数据操作，不该触发一次设备拷贝。"""
        t = tt.zeros((2, 6), dtype=tt.float32, device="cuda")
        flat = t.view(12)
        self.assertEqual(flat.data_ptr(), t.data_ptr())
        self.assertEqual(flat.data.storage.device, "cuda:0")
        # 切片带步长：设备侧的 strided 拷贝内核还没写，往返必须亮红，而不是把
        # 一列当成连续的行搬回来。
        with self.assertRaises(ShapeError):
            t[:, :3].to("cpu")

    def test_scalar_reads_bridge_back(self) -> None:
        """``int(t.argmax())`` 这类标量出口必须能拿到值，而不是设备地址上的垃圾。"""
        t = tt.full((1,), 5.0, dtype=tt.float32, device="cuda")
        self.assertEqual(t.item(), 5.0)
        self.assertEqual(int(t), 5)

    def test_host_kernels_refuse_device_storage(self) -> None:
        """``xt.ops`` 照着一个设备地址算下去只会得到随机数，必须亮红。"""
        t = tt.zeros((2, 2), dtype=tt.float32, device="cuda")
        with self.assertRaises(ValueError):
            xt.ops.binary("add", t.data, t.data)


class DeviceOffTest(unittest.TestCase):
    """开关关着时行为与之前完全一致：设备只是标签。"""

    def setUp(self) -> None:
        self._env = os.environ.pop(dev.ENV_VAR, None)
        dev.set_runtime(None)

    def tearDown(self) -> None:
        if self._env is not None:
            os.environ[dev.ENV_VAR] = self._env

    def test_cuda_label_stays_a_label(self) -> None:
        t = tt.zeros((2,), dtype=tt.float32, device="cuda")
        self.assertEqual(t.data.storage.device, "cpu")
        self.assertEqual(t.tolist(), [0.0, 0.0])
        self.assertTrue(t.is_cuda)


if __name__ == "__main__":                              # pragma: no cover - 手跑
    unittest.main()
