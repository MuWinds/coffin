"""``xt`` 的自检：两条内核路径逐位互对，再拿 numpy 当期望值。

开发期脚本，不是产品代码的一部分。numpy 在这里只出现在「算期望值」那一侧；被测的
``xt`` 本身一行 numpy 都不用。

三层校验：
    1. 原生 C 内核 vs 纯 Python 回退，**逐位相等**（这是本模块唯一的硬契约）；
    2. 两者分别 vs numpy 的期望值，按浮点容差（顺序不同，末位可能差一两位）；
    3. 视图语义 vs numpy（切片/转置/翻转/广播）。

用法::

    python tools/xt_selftest.py              # 有编译器就两条路径都跑
    XT_NATIVE=0 python tools/xt_selftest.py  # 只跑纯 Python 回退
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Callable

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np                                          # noqa: E402 - 只做期望值

from cxrt.xt import Array, F32, I64, kernel, ops            # noqa: E402

CASES: list[tuple[str, Callable[[], Array], np.ndarray]] = []


def case(name: str, expected: np.ndarray):
    """登记一个用例：名字、被测调用、numpy 期望值。"""

    def register(func: Callable[[], Array]) -> Callable[[], Array]:
        CASES.append((name, func, np.asarray(expected)))
        return func

    return register


def a(values, dtype=F32) -> Array:
    """从 numpy 造一个 xt 数组（字节直灌，不经过 numpy 桥）。"""
    dense = np.ascontiguousarray(values)
    arr = Array.empty(dense.shape, dtype)
    payload = dense.astype(np.float32).tobytes() if dtype is F32 else dense.tobytes()
    arr.storage.mem[: len(payload)] = memoryview(payload)
    return arr


def evaluate(mode: str) -> dict[str, list[float]] | None:
    """在给定内核路径下跑一遍全部用例。

    Args:
        mode: ``native`` 或 ``python``。

    Returns:
        名字到输出（``tolist`` 后的扁平列表）的映射；该路径不可用时返回 ``None``。
    """
    kernel._LIB = None if mode == "native" else False        # noqa: SLF001 - 自检专用
    available = kernel.native() if mode == "native" else True
    if mode == "native" and available is None:
        return None
    out: dict[str, list[float]] = {}
    for name, func, _ in CASES:
        value = func()
        out[name] = value._flat_values()
    return out


def main() -> int:
    np.random.seed(7)
    x = np.random.randn(13, 7).astype(np.float32)
    y = np.random.randn(7).astype(np.float32)
    lhs = np.random.randn(9, 5).astype(np.float32)
    rhs = np.random.randn(5, 6).astype(np.float32)
    batch_a = np.random.randn(3, 4, 5).astype(np.float32)
    batch_b = np.random.randn(3, 5, 2).astype(np.float32)
    logits = np.random.randn(4, 6).astype(np.float32)
    p = np.random.randn(2, 3, 5).astype(np.float32)
    q = np.random.randn(2, 4, 5).astype(np.float32)

    case("add", x + y)(lambda: ops.binary("add", a(x), a(y)))
    case("sub_scalar", x - 2.5)(lambda: ops.binary("sub", a(x), 2.5))
    case("mul", x * y)(lambda: ops.binary("mul", a(x), a(y)))
    case("div_scalar", x / 3.0)(lambda: ops.binary("div", a(x), 3.0))
    case("neg", -x)(lambda: ops.unary("neg", a(x)))
    case("exp", np.exp(x))(lambda: ops.unary("exp", a(x)))
    case("tanh", np.tanh(x))(lambda: ops.unary("tanh", a(x)))
    case("relu", np.maximum(x, 0))(lambda: ops.unary("relu", a(x)))
    case("transpose", x.T)(lambda: ops.binary("add", a(x).T, 0.0))
    case("narrow", x[:, 2:5])(lambda: a(x).narrow(1, 2, 3))
    case("flip", x[:, ::-1])(lambda: a(x).flip(1))
    case("getitem", x[1:5, ::2])(lambda: a(x)[1:5, ::2])
    case("sum0", x.sum(axis=0))(lambda: ops.reduce("sum", a(x), 0))
    case("sum1", x.sum(axis=1))(lambda: ops.reduce("sum", a(x), 1))
    case("mean", np.array(x.mean()))(lambda: ops.reduce("mean", a(x), None))
    case("max1", x.max(axis=1))(lambda: ops.reduce("max", a(x), 1))
    case("mm", lhs @ rhs)(lambda: ops.matmul(a(lhs), a(rhs)))
    case("bmm", batch_a @ batch_b)(lambda: ops.matmul(a(batch_a), a(batch_b)))
    expected_soft = np.exp(logits - logits.max(axis=-1, keepdims=True))
    case("softmax", expected_soft / expected_soft.sum(axis=-1, keepdims=True))(
        lambda: ops.softmax(a(logits), -1))
    case("einsum_ghd_gsd", np.einsum("ghd,gsd->ghs", p, q))(
        lambda: ops.einsum("ghd,gsd->ghs", a(p), a(q)))
    case("argmax", x.argmax(axis=1))(lambda: ops.argmax(a(x), 1))
    index = np.array([[0, 1], [2, 3]], dtype=np.int64)
    case("gather", np.take_along_axis(x[:2], index, axis=1))(
        lambda: ops.gather(a(x[:2]), 1, a(index, I64)))

    native = evaluate("native")
    label = kernel.backend_name() if native is not None else "python only"
    fallback = evaluate("python")
    failures: list[str] = []
    #: GEMM 的快路径把累加从 double 换成 f32（`docs/XT.md` 的数值口径），所以它与
    #: Python 回退（double 累加）不再逐位相同，只按相对误差比。别的算子仍要求逐位一致。
    tolerant = ("mm", "bmm")

    if native is not None:
        for name, _, _ in CASES:
            same = np.allclose(np.asarray(native[name], dtype=np.float64),
                              np.asarray(fallback[name], dtype=np.float64),
                              rtol=1e-5, atol=1e-6) if name in tolerant \
                else native[name] == fallback[name]
            if not same:
                failures.append(f"{name}: native {native[name][:4]} != python "
                                f"{fallback[name][:4]}")
    else:
        print("no compiler: native path skipped, only the Python fallback was checked")
        # 有编译器却编不出来是**真错**，不是"这台机器没编译器"：这种情况内核会静默落到
        # 纯 Python 回退（语义仍对，但慢几十倍，实测 4B 一条 8 token 从 29 s 变成 15 分钟
        # 以上）。上一轮 `job->dtb` 那个笔误就是这么漏过去的——所以这里让它硬失败。
        if kernel._compiler() is not None and os.environ.get(kernel._ENV_NATIVE, "") != "0":
            failures.append("compiler found but the kernel did not build: "
                            f"{(kernel._LAST_ERROR or '')[:400]}")

    for name, _, expected in CASES:
        for tag, table in (("native", native), ("python", fallback)):
            if table is None:
                continue
            got = np.array(table[name], dtype=np.float64)
            want = np.asarray(expected, dtype=np.float64).reshape(-1)
            rtol = 1e-4 if name in tolerant else 1e-5
            if got.size != want.size or not np.allclose(got, want, rtol=rtol, atol=1e-6):
                failures.append(f"{name}[{tag}]: xt={got[:5]} numpy={want[:5]}")

    print(f"native={label} cases={len(CASES)}")
    if failures:
        print(f"\n{len(failures)} failure(s):")
        for line in failures:
            print("  -", line)
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
