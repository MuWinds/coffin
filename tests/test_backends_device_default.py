"""守「无 torch 时，张量库的默认设备跟随后端」这条不变量。

为什么值得一条独立用例：没有 torch 就没有 ``torch.set_default_device("cuda")``，
``tt.Tensor(...)`` 不给 device 时会落到 ``cpu``；权重于是留在宿主内存，而 corex 的内核
拿到宿主指针读出来是 0、写下去能把整张卡跑死（实测，见 docs/COREX-NO-TORCH.md §11.2）。
对齐点在 ``backends.__getattr__("device")``，模型 import 期就会走到那里，所以这里只验
接线：该设的时候设、不该设的时候不设。
"""
import pytest

from backends import framework


class _RecordingLib:
    """替身：只记下 ``set_default_device`` 收到了什么。"""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def set_default_device(self, spec: str) -> None:
        self.calls.append(spec)


class _StubBackend:
    """替身：只带 ``device``，``_align_default_device`` 也只用这个。"""

    device = "cuda:0"


def _wire(monkeypatch, *, is_torch: bool, enabled: bool):
    """把 ``framework`` / ``cxrt.dev`` / ``backends.backend`` 三处都换成可控替身。"""
    import backends
    from cxrt import dev as cxrt_dev

    lib = _RecordingLib()
    monkeypatch.setattr(framework, "LIB", lib)
    monkeypatch.setattr(framework, "is_torch", is_torch)
    monkeypatch.setattr(cxrt_dev, "enabled", lambda: enabled)
    monkeypatch.setattr(backends, "backend", lambda: _StubBackend())
    return lib


@pytest.mark.parametrize("dev_spec", ["cuda:0", "cuda"])
def test_default_device_set_when_device_follows_backend(monkeypatch, dev_spec):
    """设备存储开着、张量族是 ``cxrt.tt`` 时，后端声明的设备要落到默认设备上。"""
    import backends

    lib = _wire(monkeypatch, is_torch=False, enabled=True)
    backends._align_default_device(dev_spec)                     # noqa: SLF001 - 守的就是它
    assert lib.calls == [dev_spec]


@pytest.mark.parametrize("is_torch,enabled,dev_spec", [
    (True, True, "cuda:0"),      # 有真 torch：默认设备归 torch 管，不去碰
    (False, False, "cuda:0"),    # 设备存储没开：全宿主，设了反而让标签与存储不符
    (False, True, "cpu"),        # reference 后端：本来就是宿主
])
def test_default_device_untouched(monkeypatch, is_torch, enabled, dev_spec):
    """不该设的三个场合：有 torch、没开设备存储、后端就在 cpu 上。"""
    import backends

    lib = _wire(monkeypatch, is_torch=is_torch, enabled=enabled)
    backends._align_default_device(dev_spec)                     # noqa: SLF001 - 守的就是它
    assert lib.calls == []
