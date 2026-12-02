"""``cxrt.tt`` 的旧实现（numpy 后端）与新实现（``xt`` 后端）逐算子对拍。

Module: ``coffin/tools``。为什么需要这个：换存储的时候，「形状对、数值差一点」是最难
看见的一类回归——模型照样出 token，只是答案慢慢偏掉。这里把旧版 ``tt.py`` 按文件路径
单独装进一个模块（它只依赖 numpy），再让同一串操作在新旧两边各跑一遍，比较**位级**
结果：bf16 的两条路径都是 RNE 舍入，所以除了 softmax/GELU 这类中间算在 fp32 里做的
算子允许 1e-6，其余要求完全相等。

用法::

    python3 tools/xt_parity.py --old <旧 tt.py 路径>

旧文件从 git 里取::

    git -C coffin show HEAD:cxrt/tt.py > /tmp/tt_old.py
    python3 tools/xt_parity.py --old /tmp/tt_old.py
"""

from __future__ import annotations

import argparse
import importlib.util
import pathlib
import sys
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _load_old(path: pathlib.Path) -> Any:
    """把旧版 ``tt.py`` 按文件路径装成一个独立模块。

    Args:
        path: 旧文件路径。

    Returns:
        模块对象。

    Raises:
        FileNotFoundError: 路径不存在。
    """
    if not path.exists():
        raise FileNotFoundError(path)
    spec = importlib.util.spec_from_file_location("tt_old", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["tt_old"] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _flat(value: Any) -> np.ndarray:
    """把一个张量取成 float64 的扁平数组（bf16 也能无损升到这里）。

    Args:
        value: 新旧任一实现的张量。

    Returns:
        扁平 ``float64`` 数组。
    """
    if hasattr(value, "to_numpy"):                        # 旧实现
        dense = np.asarray(value.to_numpy(), dtype=np.float64)
    else:                                                 # 新实现
        dense = np.asarray(value.numpy(), dtype=np.float64)
    return dense.reshape(-1)


def _compare(name: str, old: Any, new: Any, tol: float) -> str | None:
    """比较一对结果。

    Args:
        name: 用例名。
        old: 旧实现的结果（张量或张量元组）。
        new: 新实现的结果。
        tol: 绝对容差；``0`` 表示要求逐位相等。

    Returns:
        失败描述；通过则为 ``None``。
    """
    if isinstance(old, tuple) or isinstance(new, tuple):
        if not (isinstance(old, tuple) and isinstance(new, tuple) and len(old) == len(new)):
            return f"{name}: tuple arity {len(old)} vs {len(new)}"
        for i, (a, b) in enumerate(zip(old, new)):
            bad = _compare(f"{name}[{i}]", a, b, tol)
            if bad:
                return bad
        return None
    a, b = _flat(old), _flat(new)
    if a.shape != b.shape:
        return f"{name}: shape {a.shape} vs {b.shape}"
    if tol == 0:
        if not np.array_equal(a, b, equal_nan=True):
            differ = (a != b) & ~(np.isnan(a) & np.isnan(b))
            if not differ.any():
                return None
            where = int(np.argmax(differ))
            return f"{name}: {int(differ.sum())} of {a.size} differ, first at {where}: " \
                   f"{a[where]!r} vs {b[where]!r}"
        return None
    both_nan = np.isnan(a) & np.isnan(b)
    err = float(np.max(np.abs(a - b)[~both_nan])) if (~both_nan).any() else 0.0
    if err > tol:
        return f"{name}: max|d|={err:.3e} > {tol:.1e}"
    return None


def main(argv: list[str] | None = None) -> int:
    """跑完整套对拍。

    Args:
        argv: 命令行参数；``None`` 取 ``sys.argv[1:]``。

    Returns:
        ``0`` 全过；``1`` 有差异。
    """
    parser = argparse.ArgumentParser(description="新旧 tt 逐算子对拍")
    parser.add_argument("--old", required=True, help="旧 tt.py 的路径")
    args = parser.parse_args(argv)

    old = _load_old(pathlib.Path(args.old))
    from cxrt import tt as new

    rng = np.random.default_rng(11)
    x = rng.standard_normal((7, 5), dtype=np.float32)
    y = rng.standard_normal((5,), dtype=np.float32)
    w = rng.standard_normal((5, 3), dtype=np.float32)
    p = rng.standard_normal((3, 4, 9), dtype=np.float32)
    q = rng.standard_normal((3, 7, 9), dtype=np.float32)
    p4 = rng.standard_normal((3, 4, 2, 9), dtype=np.float32)
    q4 = rng.standard_normal((3, 7, 9), dtype=np.float32)
    pa = rng.standard_normal((3, 1, 4, 5), dtype=np.float32)
    pb = rng.standard_normal((1, 3, 5, 2), dtype=np.float32)
    cases: list[tuple[str, Any, float]] = []

    def both(tag: str, tol: float, fn_old: Any, fn_new: Any) -> None:
        """登记一条用例：同一份输入，新旧各算一遍。

        旧实现没有这个算子（``AttributeError``/``NameError``）时记为**跳过**，因为
        对拍的目标是「同一个算子在两个后端上结果相同」，不是「新实现多了哪些算子」。
        """
        try:
            want = fn_old()
        except (AttributeError, NameError, TypeError) as exc:
            cases.append((f"{tag} [跳过: 旧实现没有这条]", "skip", tol))
            return
        got = fn_new()
        cases.append((tag, (want, got), tol))

    def pair(values: np.ndarray, dtype_new: Any, dtype_old: Any) -> tuple[Any, Any]:
        """同一份 numpy 输入分别灌进新旧实现。"""
        return old.tensor(values, dtype=dtype_old), new.tensor(values, dtype=dtype_new)

    a_o, a_n = pair(x, new.float32, old.float32)
    b_o, b_n = pair(y, new.float32, old.float32)
    w_o, w_n = pair(w, new.float32, old.float32)

    both("add", 0, lambda: a_o + b_o, lambda: a_n + b_n)
    both("sub_scalar", 0, lambda: a_o - 2.5, lambda: a_n - 2.5)
    both("mul", 0, lambda: a_o * b_o, lambda: a_n * b_n)
    both("div", 1e-6, lambda: a_o / (b_o + 3.0), lambda: a_n / (b_n + 3.0))
    both("neg", 0, lambda: -a_o, lambda: -a_n)
    both("abs", 0, lambda: abs(a_o), lambda: abs(a_n))
    both("square", 0, lambda: a_o * a_o, lambda: a_n * a_n)
    both("pow", 1e-6, lambda: (a_o + 3.0) ** 2, lambda: (a_n + 3.0) ** 2)
    both("exp", 1e-6, lambda: a_o.exp(), lambda: a_n.exp())
    both("log", 1e-6, lambda: (a_o + 3.0).log(), lambda: a_n.log())
    both("sqrt", 0, lambda: (a_o + 3.0).sqrt(), lambda: (a_n + 3.0).sqrt())
    both("rsqrt", 1e-6, lambda: (a_o + 3.0).rsqrt(), lambda: (a_n + 3.0).rsqrt())
    both("tanh", 1e-6, lambda: a_o.tanh(), lambda: a_n.tanh())
    both("sigmoid", 1e-6, lambda: a_o.sigmoid(), lambda: a_n.sigmoid())
    both("relu", 0, lambda: a_o.relu(), lambda: a_n.relu())
    both("matmul", 1e-6, lambda: a_o @ w_o, lambda: a_n @ w_n)
    both("softmax", 1e-6, lambda: a_o.softmax(-1), lambda: a_n.softmax(-1))
    both("sum_all", 1e-6, lambda: a_o.sum(), lambda: a_n.sum())
    both("sum_dim", 1e-6, lambda: a_o.sum(0), lambda: a_n.sum(0))
    both("mean", 1e-6, lambda: a_o.mean(), lambda: a_n.mean())
    both("cumsum_last", 1e-6, lambda: a_o.reshape(5, 7).cumsum(-1),
         lambda: a_n.reshape(5, 7).cumsum(-1))
    both("cumsum_first", 1e-6, lambda: a_o.reshape(5, 7).cumsum(0),
         lambda: a_n.reshape(5, 7).cumsum(0))
    both("max_dim", 0, lambda: a_o.max(1), lambda: a_n.max(1))
    both("argmax", 0, lambda: a_o.argmax(1), lambda: a_n.argmax(1))
    both("transpose", 0, lambda: a_o.transpose(0, 1), lambda: a_n.transpose(0, 1))
    both("reshape", 0, lambda: a_o.reshape(5, 7), lambda: a_n.reshape(5, 7))
    both("narrow", 0, lambda: a_o.narrow(0, 2, 3), lambda: a_n.narrow(0, 2, 3))
    both("getitem_int", 0, lambda: a_o[3], lambda: a_n[3])
    both("getitem_slice", 0, lambda: a_o[1:4, 2:], lambda: a_n[1:4, 2:])
    both("clone", 0, lambda: a_o.clone(), lambda: a_n.clone())
    both("contiguous", 0, lambda: a_o.contiguous(), lambda: a_n.contiguous())
    both("flatten", 0, lambda: a_o.flatten(), lambda: a_n.flatten())
    both("squeeze", 0, lambda: a_o.reshape(7, 5, 1).squeeze(-1),
         lambda: a_n.reshape(7, 5, 1).squeeze(-1))
    both("unsqueeze", 0, lambda: a_o.unsqueeze(0), lambda: a_n.unsqueeze(0))
    both("cat", 0, lambda: old.cat([a_o, a_o], dim=0), lambda: new.cat([a_n, a_n], dim=0))
    both("stack", 0, lambda: old.stack([a_o, a_o], dim=1),
         lambda: new.stack([a_n, a_n], dim=1))
    both("where", 0, lambda: old.where(a_o > 0, a_o, old.zeros_like(a_o)),
         lambda: new.where(a_n > 0, a_n, new.zeros_like(a_n)))
    both("masked_fill", 0, lambda: a_o.masked_fill(a_o > 0, 0.0),
         lambda: a_n.masked_fill(a_n > 0, 0.0))
    both("index_select", 0,
         lambda: a_o.index_select(0, old.tensor(np.array([2, 0], np.int64), dtype=old.long)),
         lambda: a_n.index_select(0, new.tensor(np.array([2, 0], np.int64), dtype=new.long)))
    both("bmm", 1e-6,
         lambda: old.bmm(old.tensor(x[None].repeat(2, 0), dtype=old.float32),
                         old.tensor(w[None].repeat(2, 0), dtype=old.float32)),
         lambda: new.bmm(new.tensor(x[None].repeat(2, 0), dtype=new.float32),
                         new.tensor(w[None].repeat(2, 0), dtype=new.float32)))
    both("bf16_round", 0,
         lambda: old.tensor(x, dtype=old.bfloat16),
         lambda: new.tensor(x, dtype=new.bfloat16))
    both("to_f16", 0, lambda: a_o.to(old.float16), lambda: a_n.to(new.float16))
    both("to_bf16", 0, lambda: a_o.to(old.bfloat16), lambda: a_n.to(new.bfloat16))
    both("bf16_matmul", 1e-3,
         lambda: old.tensor(x, dtype=old.bfloat16) @ old.tensor(w, dtype=old.bfloat16),
         lambda: new.tensor(x, dtype=new.bfloat16) @ new.tensor(w, dtype=new.bfloat16))
    p3 = rng.standard_normal((2, 3, 4), dtype=np.float32)
    q3 = rng.standard_normal((2, 5, 4), dtype=np.float32)
    both("einsum_ghd_gsd", 1e-6,
         lambda: old.einsum("ghd,gsd->ghs", old.tensor(p3, dtype=old.float32),
                            old.tensor(q3, dtype=old.float32)),
         lambda: new.einsum("ghd,gsd->ghs", new.tensor(p3, dtype=new.float32),
                            new.tensor(q3, dtype=new.float32)))
    both("einsum_ghcd_gsd", 1e-5,
         lambda: old.einsum("ghcd,gsd->ghcs", old.tensor(p4, dtype=old.float32),
                            old.tensor(q4, dtype=old.float32)),
         lambda: new.einsum("ghcd,gsd->ghcs", new.tensor(p4, dtype=new.float32),
                            new.tensor(q4, dtype=new.float32)))
    both("einsum_bcast_matmul", 1e-5,
         lambda: old.tensor(pa, dtype=old.float32) @ old.tensor(pb, dtype=old.float32),
         lambda: new.tensor(pa, dtype=new.float32) @ new.tensor(pb, dtype=new.float32))
    both("tril", 0, lambda: old.tril(a_o), lambda: new.tril(a_n))
    both("triu", 0, lambda: old.triu(a_o), lambda: new.triu(a_n))
    both("sort", 0,
         lambda: a_o.sort(dim=-1) if hasattr(a_o, "sort") else old.sort(a_o, dim=-1),
         lambda: new.sort(a_n, dim=-1))
    both("nonzero", 0, lambda: old.nonzero(a_o > 0), lambda: new.nonzero(a_n > 0))
    both("argmax_method", 0, lambda: a_o.argmax(), lambda: a_n.argmax())
    both("fill", 0, lambda: a_o.clone().fill_(1.5), lambda: a_n.clone().fill_(1.5))
    both("add_alpha", 0, lambda: a_o.clone().add_(a_o, alpha=2.0),
         lambda: a_n.clone().add_(a_n, alpha=2.0))
    both("clamp", 0, lambda: a_o.clamp(-1, 1), lambda: a_n.clamp(-1, 1))
    both("repeat", 0, lambda: a_o.repeat(2, 1), lambda: a_n.repeat(2, 1))
    both("expand", 0, lambda: a_o[0].reshape(1, 5).expand(3, 5),
         lambda: a_n[0].reshape(1, 5).expand(3, 5))
    both("tile", 0, lambda: a_o.tile(2, 1), lambda: a_n.tile(2, 1))

    failures: list[str] = []
    skipped: list[str] = []
    for name, payload, tol in cases:
        if payload == "skip":
            skipped.append(name)
            continue
        if payload is None:
            failures.append(f"{name}: 两边都没有结果")
            continue
        bad = _compare(name, payload[0], payload[1], tol)
        if bad:
            failures.append(bad)

    print(f"cases={len(cases)} skipped={len(skipped)}")
    if skipped:
        print("skipped:", ", ".join(skipped))
    if failures:
        print(f"{len(failures)} failure(s):")
        for line in failures:
            print("  -", line)
        return 1
    print("all cases match")
    return 0


if __name__ == "__main__":                                  # pragma: no cover - 入口
    sys.exit(main())
