"""``xt`` 的算子面：广播、归约、矩阵乘、softmax、einsum 都收在这一层。

Module: ``coffin/cxrt/xt``。它是 ``tt`` 与内核之间的中间层，存在的理由是**把
numpy 的语义一条条讲清楚**：广播怎么对齐、归约沿哪一维、``matmul`` 的 1-D 怎么升
维、``einsum`` 什么时候退化成 batched matmul。内核只认「形状 + 步长 + 指针」，语义
全在这里。

约定：
    * 每个 ``*_into`` 入口写调用方给的 ``out``，其余入口都新建数组并返回；
    * 原地运算允许 ``out`` 与输入互为别名：逐元素写的每个输出只依赖对应位置的输入，
      遍历顺序也不变，所以不需要先拷一份；
    * 类型推进按 :func:`cxrt.xt.dtype.promote`，标量不抬类型。
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

from . import dtype as D
from . import kernel
from .array import Array, _broadcast_shapes, _to_array

#: 比较算子的结果类型。
BOOL = D.BOOL


# 逐元素

def binary(name: str, a: Any, b: Any) -> Array:
    """非原地二元运算。

    Args:
        name: 算子名（见 :data:`~cxrt.xt.kernel.BINARY_OPS`）。
        a: 左操作数；Python 标量会作为标量参与，不建数组。
        b: 右操作数。

    Returns:
        新数组，dtype 是推进后的类型（比较算子给 ``bool``）。
    """
    a_arr = a if isinstance(a, Array) else None
    b_arr = b if isinstance(b, Array) else None
    if a_arr is None and not isinstance(a, (int, float, bool)):
        a_arr = _to_array(a)
    if b_arr is None and not isinstance(b, (int, float, bool)):
        b_arr = _to_array(b)
    shape, dtype = _binary_shape_dtype(name, a_arr, a, b_arr, b)
    out = Array.empty(shape, dtype)
    kernel.binary(kernel.BINARY_OPS[name], out, a_arr, b_arr,
                  float(a) if a_arr is None else 0.0,
                  float(b) if b_arr is None else 0.0)
    return out


def _binary_shape_dtype(name: str, a_arr: Array | None, a: Any,
                        b_arr: Array | None, b: Any) -> tuple[tuple[int, ...], D.HType]:
    """算输出形状与 dtype。"""
    shapes = [x.shape for x in (a_arr, b_arr) if x is not None]
    if not shapes:
        shape: tuple[int, ...] = ()
    else:
        shape = shapes[0]
        for other in shapes[1:]:
            shape = _broadcast_shapes(shape, other)
    if name in {"lt", "le", "gt", "ge", "eq", "ne"}:
        return shape, BOOL
    if a_arr is not None and b_arr is not None:
        return shape, D.promote(a_arr.dtype, b_arr.dtype)
    source = a_arr if a_arr is not None else b_arr
    return shape, source.dtype if source is not None else D.F32


def compare(name: str, a: Any, b: Any) -> Array:
    """比较运算，结果给 ``bool``。"""
    return binary(name, a, b)


def binary_into(name: str, a: Any, b: Any, out: Array, alpha: float = 1.0) -> Array:
    """原地二元运算：把结果写进 ``out`` 并返回它。

    Args:
        name: 算子名。
        a: 左操作数。
        b: 右操作数。
        out: 目的地；允许与输入别名。
        alpha: ``add`` / ``sub`` 的系数，等价于先乘再算。

    Returns:
        ``out``。
    """
    if alpha != 1.0:
        b = binary("mul", b, alpha)
    a_arr = a if isinstance(a, Array) else None
    b_arr = b if isinstance(b, Array) else None
    kernel.binary(kernel.BINARY_OPS[name], out, a_arr, b_arr,
                  float(a) if a_arr is None else 0.0,
                  float(b) if b_arr is None else 0.0)
    return out


def unary(name: str, a: Array, arg: float = 0.0) -> Array:
    """非原地一元运算，dtype 不变。"""
    out = Array.empty(a.shape, a.dtype)
    kernel.unary(kernel.UNARY_OPS[name], out, a, arg)
    return out


def unary_into(name: str, a: Array, out: Array, arg: float = 0.0) -> Array:
    """原地一元运算。"""
    kernel.unary(kernel.UNARY_OPS[name], out, a, arg)
    return out


def cast_into(src: Array, out: Array) -> Array:
    """把 ``src`` 拷进 ``out``，按 ``out`` 的类型舍入。"""
    kernel.copy(out, src)
    return out


def copy_into(src: Any, out: Array) -> Array:
    """把 ``src`` 按广播写进 ``out``。

    Args:
        src: ``Array`` / 标量 / 序列。
        out: 目的地。

    Returns:
        ``out``。
    """
    src_arr = src if isinstance(src, Array) else _to_array(src, out.dtype)
    # 赋值时多余的前导长度 1 的维要摘掉：``t[...] = x``（``x`` 是 ``(1,)``）往 0 维
    # 视图上写，numpy/torch 都允许，但步长对齐要求秩不比目标多。
    while src_arr.ndim > out.ndim and src_arr.shape[0] == 1:
        src_arr = src_arr.drop_axis(0)
    kernel.copy(out, src_arr)
    return out


def clamp_into(src: Array, out: Array, low: Any = None, high: Any = None) -> Array:
    """裁剪区间，写进 ``out``。"""
    if low is not None:
        kernel.unary(kernel.UNARY_OPS["clamp_min"], out, src, float(low))
        src = out
    if high is not None:
        kernel.unary(kernel.UNARY_OPS["clamp_max"], out, src, float(high))
    if low is None and high is None:
        kernel.copy(out, src)
    return out


def masked_fill_into(dst: Array, mask: Array, value: Any) -> Array:
    """把 ``mask`` 处填成 ``value``，原地。

    Args:
        dst: 目的地。
        mask: 布尔掩码；按 numpy 规则广播到 ``dst``。
        value: 填进去的值。

    Returns:
        ``dst``。
    """
    from .array import _coords

    fill = float(value)
    kernel.select(dst, mask, fill, dst)
    return dst


def where(cond: Array, a: Any, b: Any) -> Array:
    """``cond ? a : b``，三个操作数都按 numpy 规则广播。"""
    a_arr = a if isinstance(a, Array) else _to_array(a)
    b_arr = b if isinstance(b, Array) else _to_array(b)
    shape = cond.shape
    for other in (a_arr.shape, b_arr.shape):
        shape = _broadcast_shapes(shape, other)
    dtype = D.promote(a_arr.dtype, b_arr.dtype)
    out = Array.empty(shape, dtype)
    kernel.select(out, cond, a_arr, b_arr)
    return out


def _offset_of(arr: Array, coords: tuple[int, ...], shape: tuple[int, ...]) -> int:
    """把输出坐标映射成 ``arr`` 的字节偏移（含广播）。"""
    lead = len(shape) - arr.ndim
    total = arr.offset
    for i in range(arr.ndim):
        size = arr.shape[i]
        index = coords[lead + i]
        if size != 1:
            total += index * arr.strides[i] * arr.dtype.itemsize
    return total


def masked_select(a: Array, mask: Array) -> Array:
    """展平后取掩码为真的元素。"""
    from .array import _coords

    picked: list[float] = []
    for coords in _coords(a.shape):
        if mask.dtype.read(mask.mem, _offset_of(mask, coords, a.shape)):
            picked.append(a.dtype.read(a.mem, _offset_of(a, coords, a.shape)))
    out = Array.empty((len(picked),), a.dtype)
    out._write_flat(picked)
    return out


def nonzero(a: Array) -> Array:
    """非零元素下标，``[n, ndim]`` int64。"""
    from .array import _coords

    rows: list[float] = []
    for coords in _coords(a.shape):
        if a.dtype.read(a.mem, _offset_of(a, coords, a.shape)) != 0.0:
            rows.extend(float(c) for c in coords)
    out = Array.empty((len(rows) // max(1, a.ndim), a.ndim), D.I64)
    out._write_flat(rows)
    return out


# 归约

def reduce(name: str, a: Array, dim: Any = None, keepdim: bool = False) -> Array:
    """沿维归约。

    Args:
        name: ``sum`` / ``mean`` / ``max`` / ``min`` / ``prod``。
        a: 输入。
        dim: 维号、维号元组，或 ``None``（全部维）。
        keepdim: 是否保留被归约的维（长度 1）。

    Returns:
        归约结果。``mean`` 对整型输入给 ``float32``，其余沿用输入类型。
    """
    axes = _axes_of(a, dim)
    dtype = a.dtype
    if name == "mean" and not dtype.floating:
        dtype = D.F32
    if name == "mean" and len(axes) > 1:
        # 均值不能连着归约两次（均值的均值不是均值）：先求和，再除一次总数。
        total = reduce("sum", a, axes, keepdim=keepdim)
        divisor = 1
        for axis in axes:
            divisor *= a.shape[axis]
        out = binary("div", total, float(divisor))
        return out.astype(dtype) if out.dtype != dtype else out
    out = a
    for axis in sorted(axes, reverse=True):
        out = _reduce_one(name, out, axis)
    if keepdim:
        for axis in sorted(axes):
            out = out.unsqueeze(axis)
    return out.astype(dtype) if out.dtype != dtype else out


def _axes_of(a: Array, dim: Any) -> list[int]:
    """把 ``dim`` 归一成若干个非负维号。"""
    if dim is None:
        return list(range(a.ndim))
    if isinstance(dim, int):
        return [dim % a.ndim]
    return [int(d) % a.ndim for d in dim]


def _reduce_one(name: str, a: Array, axis: int) -> Array:
    """沿单个维归约一次。"""
    out_shape = a.shape[:axis] + a.shape[axis + 1:]
    out = Array.empty(out_shape, a.dtype)
    view = a.drop_axis(axis)
    kernel.reduce(kernel.REDUCE_OPS[name], out, view, a.shape[axis],
                  a.strides[axis] * a.dtype.itemsize)
    return out


def argmax(a: Array, dim: int | None = None) -> Array:
    """最大值下标。``dim=None`` 时按展平后的顺序给一个 ``int64`` 标量。"""
    if dim is None:
        flat = a.reshape(-1)
        anchor = Array.empty((), D.I64)
        # 归约内核要求「被归约的那一维已经不在形状里」，所以传 ``flat.drop_axis(0)``
        # （0 维视图），而不是把 ``flat`` 本身递进去。
        kernel.reduce(kernel.R_ARGMAX, anchor, flat.drop_axis(0), flat.numel,
                      a.dtype.itemsize)
        return anchor
    axis = dim % a.ndim
    out = Array.empty(a.shape[:axis] + a.shape[axis + 1:], D.I64)
    kernel.reduce(kernel.R_ARGMAX, out, a.drop_axis(axis), a.shape[axis],
                  a.strides[axis] * a.dtype.itemsize)
    return out


def argmin(a: Array, dim: int | None = None) -> Array:
    """最小值下标。"""
    if dim is None:
        flat = a.reshape(-1)
        anchor = Array.empty((), D.I64)
        kernel.reduce(kernel.R_ARGMN, anchor, flat.drop_axis(0), flat.numel,
                      a.dtype.itemsize)
        return anchor
    axis = dim % a.ndim
    out = Array.empty(a.shape[:axis] + a.shape[axis + 1:], D.I64)
    kernel.reduce(kernel.R_ARGMN, out, a.drop_axis(axis), a.shape[axis],
                  a.strides[axis] * a.dtype.itemsize)
    return out


def cumsum(a: Array, dim: int) -> Array:
    """沿维累加。

    内核的约定与 ``_reduce_one`` 一样：它按「被累加那一维已从形状里摘掉」的视图走
    odometer，再沿 ``red_stride`` 走 ``red_len`` 步，所以这里两侧都传 ``drop_axis``
    视图，步长取连续副本在该维的元素距离。
    """
    axis = dim % a.ndim
    out = Array.empty(a.shape, a.dtype)
    contiguous = a.contiguous_copy()
    stride = contiguous.strides[axis] * a.dtype.itemsize
    kernel.cumsum(out.drop_axis(axis), contiguous.drop_axis(axis),
                  a.shape[axis], stride)
    return out


# softmax / norm

def softmax(a: Array, dim: int = -1, dtype: D.HType | None = None) -> Array:
    """数值稳定的 softmax。

    Args:
        a: 输入。
        dim: 沿哪一维归一。
        dtype: 计算与输出的类型；``None`` 时沿用输入（bf16 输入仍给 bf16）。

    Returns:
        与输入同形。
    """
    axis = dim % a.ndim
    target = dtype or a.dtype
    compute = a.dtype if a.dtype == D.BF16 else D.F32
    body = a.astype(compute) if a.dtype != compute else a.copy()
    peak = reduce("max", body, axis, keepdim=True)
    kernel.binary(kernel.BINARY_OPS["sub"], body, body, peak)
    kernel.unary(kernel.UNARY_OPS["exp"], body, body)
    total = reduce("sum", body, axis, keepdim=True)
    kernel.binary(kernel.BINARY_OPS["div"], body, body, total)
    return body if body.dtype == target else body.astype(target)


def rms_norm(a: Array, weight: Array, eps: float = 1e-6) -> Array:
    """零中心 RMSNorm：``x / sqrt(mean(x**2) + eps) * w``（fp32 里算）。"""
    body = a.astype(D.F32) if a.dtype != D.F32 else a
    square = binary("mul", body, body)
    mean_sq = reduce("mean", square, -1, keepdim=True)
    inv = unary("rsqrt", binary("add", mean_sq, eps))
    out = binary("mul", body, inv)
    out = binary("mul", out, weight.astype(D.F32))
    return out.astype(a.dtype)


# 矩阵乘

def dequant_rows(q: Array, scale: Array, dtype: D.HType) -> Array:
    """``int8 [rows, cols]`` × 每行标尺 ``[rows]`` → ``dtype [rows, cols]``。

    这是权重落地的热路径，所以走一次遍历的融合内核；数值口径是「先 f32 乘、再舍入到
    ``dtype``」，与分步写法逐位相同。

    Args:
        q: ``[rows, cols]`` 的量化权重。
        scale: ``[rows]``，每行一个标尺。
        dtype: 输出类型（模型稠密路径用 bf16）。

    Returns:
        反量化后的数组。

    Raises:
        ValueError: 形状不是 2-D，或标尺长度与行数不符。
    """
    if q.ndim != 2:
        raise ValueError(f"dequant_rows needs a 2-D input, got {list(q.shape)}")
    rows, cols = q.shape
    if scale.ndim != 1 or scale.shape[0] != rows:
        raise ValueError(f"dequant_rows scale must be [{rows}], got {list(scale.shape)}")
    out = Array.empty((rows, cols), dtype)
    kernel.dequant_rows(out, q, scale)
    return out


def matmul(a: Array, b: Array) -> Array:
    """矩阵乘，支持 1-D 与批维。

    Args:
        a: ``[..., M, K]`` 或 ``[K]``。
        b: ``[..., K, N]`` 或 ``[K]``。

    Returns:
        ``[..., M, N]``；1-D 操作数会按 torch 的规则升降维。

    Raises:
        ValueError: 内维对不上。
    """
    left = a.unsqueeze(0) if a.ndim == 1 else a
    right = b.unsqueeze(-1) if b.ndim == 1 else b
    if left.shape[-1] != right.shape[-2]:
        raise ValueError(f"matmul: {list(a.shape)} @ {list(b.shape)} mismatches")
    batch = _broadcast_shapes(left.shape[:-2], right.shape[:-2])
    dtype = D.promote(a.dtype, b.dtype)
    out = Array.empty(batch + (left.shape[-2], right.shape[-1]), dtype)
    rows, inner, cols = left.shape[-2], left.shape[-1], right.shape[-1]
    if batch:
        for index in _batch_indices(batch):
            lhs = _slice_batch(left, index)
            rhs = _slice_batch(right, index)
            dst = _slice_batch(out, index)
            kernel.mm(dst, lhs, rhs)
    else:
        kernel.mm(out, left, right)
    result = out
    if a.ndim == 1:
        result = result.squeeze(0)
    if b.ndim == 1:
        result = result.squeeze(-1)
    del rows, inner, cols
    return result


def matmul_nk(a: Array, b: Array, scale: Array | None = None) -> Array:
    """nk 布局的点积乘：``out[i, j] = sum_k a[i, k] * b[j, k] * scale[j]``。

    权重在 nk 布局（``[n, k]``，K 连续）时比 ``matmul(a, b.T)`` 快一整档：两侧都连续，
    内层是一次 SIMD 点积；``b`` 是 int8 时标尺在点积之后乘一次，省掉反量化出来的
    中间副本。等价于 ``matmul(a, b.astype(f32).T * scale)``，但按 f32 累加。

    Args:
        a: ``[m, k]``（也接受 1-D ``[k]``，按 torch 的规则升降维）。
        b: ``[n, k]``，int8 / bf16 / f32。
        scale: ``[n]`` 的 f32 每行标尺，或 ``None``。

    Returns:
        ``[m, n]``（``a`` 是 1-D 时 ``[n]``），dtype 按 :func:`dtype.promote`。

    Raises:
        ValueError: 内维对不上，或 ``scale`` 不是 f32 / 长度不等于 ``n``。
    """
    left = a.unsqueeze(0) if a.ndim == 1 else a
    if left.ndim != 2 or b.ndim != 2:
        raise ValueError(f"matmul_nk needs 2-D operands, got {a.shape} and {b.shape}")
    if left.shape[1] != b.shape[1]:
        raise ValueError(f"matmul_nk: {list(a.shape)} @ {list(b.shape)} mismatches")
    if scale is not None:
        if scale.dtype != D.F32:
            raise ValueError(f"matmul_nk scale must be f32, got {scale.dtype.name}")
        if scale.shape != (b.shape[0],):
            raise ValueError(f"matmul_nk scale must be [{b.shape[0]}], got {list(scale.shape)}")
    out_dt = D.promote(left.dtype, b.dtype)
    out = Array.empty((left.shape[0], b.shape[0]), out_dt)
    kernel.matmul_nk(out, left, b, scale)
    return out.squeeze(0) if a.ndim == 1 else out


def _batch_indices(shape: tuple[int, ...]) -> Iterable[tuple[int, ...]]:
    """批维的所有坐标。"""
    from .array import _coords

    return _coords(shape)


def _slice_batch(arr: Array, index: tuple[int, ...]) -> Array:
    """按（可能被广播过的）批坐标取一个 2-D 切片视图。

    广播批维时 ``index`` 比这个操作数自己的批维更长：多出来的坐标按 numpy 的规则
    忽略（等价于取 0），而长度为 1 的批维无论坐标是多少都只能取 0，否则会把
    ``[G]`` 这种单批维操作数切成一维，后面 GEMM 就找不到它的第二维了。
    """
    nb = arr.ndim - 2
    offset = arr.offset
    for i in range(nb):
        j = len(index) - nb + i
        coord = index[j] if j >= 0 else 0
        if arr.shape[i] == 1:
            coord = 0
        offset += coord * arr.strides[i] * arr.dtype.itemsize
    shape = arr.shape[nb:]
    strides = arr.strides[nb:]
    return Array(arr.storage, shape, strides, arr.dtype, offset)


def bmm(a: Array, b: Array) -> Array:
    """批量矩阵乘（三维）。"""
    return matmul(a, b)


def baddbmm(input_: Array, batch1: Array, batch2: Array, beta: float = 1.0,
            alpha: float = 1.0) -> Array:
    """``beta * input + alpha * batch1 @ batch2``。"""
    body = matmul(batch1, batch2)
    if alpha != 1.0:
        body = binary("mul", body, alpha)
    if beta != 1.0:
        input_ = binary("mul", input_, beta)
    return binary("add", body, input_)


def einsum(spec: str, *operands: Any) -> Array:
    """爱因斯坦求和。

    两条路：能认成 batched matmul 的走 :func:`matmul`（注意力里的
    ``ghd,gsd->ghs`` / ``ghs,gsd->ghd`` 都走这条），其余走朴素的多重循环。前者是
    热路径，后者是兜底的正确性路径。

    Args:
        spec: ``"ij,jk->ik"`` 形式；隐式输出（不带 ``->``）按 numpy 规则推导。
        *operands: 参与运算的数组。

    Returns:
        结果数组。

    Raises:
        ValueError: 下标不合法，或无法推导输出。
    """
    arrays = [x if isinstance(x, Array) else _to_array(x) for x in operands]
    if "->" in spec:
        lhs, out_spec = spec.split("->")
    else:
        lhs, out_spec = spec, _implicit_output(spec.split(","))
    terms = lhs.split(",")
    if len(terms) != len(arrays):
        raise ValueError(f"einsum spec {spec!r} has {len(terms)} terms, "
                         f"got {len(arrays)} operands")
    for term, arr in zip(terms, arrays):
        if len(term) != arr.ndim:
            raise ValueError(f"einsum term {term!r} does not match {list(arr.shape)}")
    shape = _einsum_fast(arrays, terms, out_spec)
    if shape is not None:
        return shape
    return _einsum_slow(arrays, terms, out_spec)


def _implicit_output(terms: Sequence[str]) -> str:
    """numpy 的隐式输出规则：只出现一次的下标按字母排序。"""
    seen: dict[str, int] = {}
    for term in terms:
        for label in term:
            seen[label] = seen.get(label, 0) + 1
    return "".join(sorted(label for label, count in seen.items() if count == 1))


def _einsum_fast(arrays: list[Array], terms: list[str],
                 out_spec: str) -> Array | None:
    """能退化成 batched matmul 时直接算，否则返回 ``None``。

    判据：两个操作数、恰好一个「两边都有且不在输出里」的收缩下标、其余不在输出里的
    下标必须是它（也就是说没有自由维被丢掉）。
    """
    if len(arrays) != 2:
        return None
    t0, t1 = terms[0], terms[1]
    batch = [label for label in t0 if label in t1 and label in out_spec]
    if any(label in t0 and label in t1 and label not in out_spec for label in batch):
        return None
    contracted = [label for label in t0 if label in t1 and label not in out_spec]
    if len(contracted) != 1:
        return None
    free0 = [label for label in t0 if label not in batch and label not in contracted]
    free1 = [label for label in t1 if label not in batch and label not in contracted]
    if any(label not in out_spec for label in free0 + free1):
        return None
    # 排成 [批..., M, K] 与 [批..., K, N]
    order0 = batch + free0 + contracted
    order1 = batch + contracted + free1
    left = arrays[0].permute(*[t0.index(label) for label in order0]) \
        if order0 != t0 else arrays[0]
    right = arrays[1].permute(*[t1.index(label) for label in order1]) \
        if order1 != t1 else arrays[1]
    # 两边批维不那么齐全时（``ghcd,gsd->ghcs`` 的右边只有 ``g``），必须按**标签**对齐
    # 而不是靠右对齐。matmul 把「除最后两维以外」都当批维，左边最后两维是
    # ``free0[-1]``（M）与 ``contracted``（K），所以真正的批前缀是 ``batch + free0[:-1]``；
    # 右边缺的下标补成长度 1 的维，让 matmul 去广播。
    left_batch = batch + free0[:-1]
    left = _align_batch(left, [label for label in left_batch if label in t0], left_batch)
    right = _align_batch(right, [label for label in left_batch if label in t1], left_batch)
    body = matmul(left, right)
    want = batch + free0 + free1
    if out_spec == want:
        return body
    return body.permute(*[want.index(label) for label in out_spec])


def _align_batch(arr: Array, present: list[str], batch: list[str]) -> Array:
    """把操作数的批前缀补成长度 1 的维，使其与 ``batch`` 的标签顺序一一对应。

    Args:
        arr: 已经 permute 成 ``[present 顺序的批..., 其余若干维]`` 的数组。
        present: ``arr`` 批前缀对应的标签。
        batch: 目标批标签顺序（两个操作数共用同一套）。
        trailing: ``arr`` 末尾那几维的个数（``[M, K]`` 是 2，``[K, N]`` 是 2）。

    Returns:
        批前缀与 ``batch`` 对齐的数组（缺的标签补 1）。
    """
    missing = [label for label in batch if label not in present]
    if not missing:
        return arr
    shape = [arr.shape[present.index(label)] if label in present else 1
             for label in batch]
    tail = arr.shape[len(present):]
    return arr.reshape(tuple(shape) + tuple(tail))


def _einsum_slow(arrays: list[Array], terms: list[str], out_spec: str) -> Array:
    """朴素多重循环：对每个输出坐标，内层遍历被收缩的下标。

    这一条只在自己写出来的、认不出 matmul 形状的表达式上跑（配置文件里的融合算子里
    偶尔出现），正确性是唯一的诉求，所以内层用最直白的实现。
    """
    from itertools import product

    letters = sorted({label for term in terms for label in term})
    sizes: dict[str, int] = {}
    for term, arr in zip(terms, arrays):
        for label, size in zip(term, arr.shape):
            if label in sizes and sizes[label] != size:
                raise ValueError(f"einsum label {label!r} has sizes "
                                 f"{sizes[label]} and {size}")
            sizes[label] = size
    kept = [label for label in letters if label in out_spec]
    summed = [label for label in letters if label not in out_spec]
    out_shape = tuple(sizes[label] for label in kept)
    dtype = arrays[0].dtype
    for arr in arrays[1:]:
        dtype = D.promote(dtype, arr.dtype)
    out = Array.empty(out_shape, dtype)
    combos = list(product(*[range(sizes[label]) for label in summed])) if summed else [()]
    strides: list[dict[str, int]] = []
    for arr, term in zip(arrays, terms):
        strides.append({label: arr.strides[term.index(label)] * arr.dtype.itemsize
                        for label in summed if label in term})
    from .array import _coords

    for coords in _coords(out_shape):
        base = [a.offset + sum(c * a.strides[terms[k].index(label)] * a.dtype.itemsize
                               for label, c in zip(kept, coords) if label in terms[k])
                for k, a in enumerate(arrays)]
        acc = 0.0
        for combo in combos:
            product_ = 1.0
            for k, arr in enumerate(arrays):
                offset = base[k]
                for label, value in zip(summed, combo):
                    step = strides[k].get(label)
                    if step is not None:
                        offset += value * step
                product_ *= arr.dtype.read(arr.mem, offset)
            acc += product_
        out.dtype.write(out.mem, _offset_of(out, coords, out_shape), acc)
    return out


# 索引与拼接

def index_select(a: Array, dim: int, index: Array) -> Array:
    """按索引表沿某维取值。"""
    axis = dim % a.ndim
    positions = [int(v) for v in index._flat_values()]
    shape = a.shape[:axis] + (len(positions),) + a.shape[axis + 1:]
    out = Array.empty(shape, a.dtype)
    for slot, pick in enumerate(positions):
        # 两侧都保持与 ``out`` 同秩、只在 ``axis`` 处长度为 1：``copy_into`` 的步长
        # 对齐是按「秩 ≤ 目标秩」判定的，压掉一维会让它报 cannot align。
        copy_into(a.narrow(axis, pick, 1), out.narrow(axis, slot, 1))
    return out


def gather(a: Array, dim: int, index: Array) -> Array:
    """沿 ``dim`` 按 ``index`` 取值：``out[c] = a[c 换掉 dim 处的下标]``。

    Args:
        a: 输入。
        dim: 被替换的维。
        index: 索引表，与输出同形。

    Returns:
        与 ``index`` 同形的新数组。
    """
    from .array import _coords

    axis = dim % a.ndim
    out = Array.empty(index.shape, a.dtype)
    picks = index._flat_values()
    for slot, coords in enumerate(_coords(out.shape)):
        source = list(coords)
        source[axis] = int(picks[slot])
        out.dtype.write(out.mem, _offset_of(out, coords, out.shape),
                        a.dtype.read(a.mem, _offset_of(a, tuple(source), a.shape)))
    return out


def index_add_into(dst: Array, dim: int, index: Array, src: Array) -> Array:
    """按 ``index`` 就地累加。

    ``src`` 与 ``dst`` 同秩：沿 ``axis`` 的长度要么等于 ``len(index)``（每个下标一份），
    要么是 1（所有下标共用同一份）。
    """
    axis = dim % dst.ndim
    slots = [int(v) for v in index._flat_values()]
    shared = src.shape[axis] != len(slots)
    for slot, pick in enumerate(slots):
        piece = src.narrow(axis, 0 if shared else slot, 1)
        target = dst.narrow(axis, pick, 1)
        binary_into("add", target, piece, target)
    return dst


def index_copy_into(dst: Array, dim: int, index: Array, src: Array) -> Array:
    """按 ``index`` 就地覆盖（``src`` 的形状约定同 :func:`index_add_into`）。"""
    axis = dim % dst.ndim
    slots = [int(v) for v in index._flat_values()]
    shared = src.shape[axis] != len(slots)
    for slot, pick in enumerate(slots):
        piece = src.narrow(axis, 0 if shared else slot, 1)
        copy_into(piece, dst.narrow(axis, pick, 1))
    return dst


def tile(a: Array, reps: Sequence[int]) -> Array:
    """按倍数平铺（``np.tile`` 语义）：``reps`` 比维数长时先补前导维。

    Args:
        a: 输入。
        reps: 每维重复次数。

    Returns:
        新数组。平铺结果是真拷贝：视图做不到「同一块数据重复出现」。
    """
    from .array import _coords

    reps_t = tuple(int(r) for r in reps)
    if len(reps_t) < a.ndim:
        reps_t = (1,) * (a.ndim - len(reps_t)) + reps_t
    source = a.reshape((1,) * (len(reps_t) - a.ndim) + a.shape)
    out_shape = tuple(size * rep for size, rep in zip(source.shape, reps_t))
    out = Array.empty(out_shape, a.dtype)
    for coords in _coords(out_shape):
        src = [c if size == 0 else c % size for c, size in zip(coords, source.shape)]
        out.dtype.write(out.mem, _offset_of(out, coords, out_shape),
                        source.dtype.read(source.mem, _offset_of(source, tuple(src),
                                                                  source.shape)))
    return out


def tril(a: Array, diagonal: int = 0, upper: bool = False) -> Array:
    """取三角块，其余清零；支持最后两维之外的批维。

    Args:
        a: 输入，至少 2 维。
        diagonal: 相对主对角线的偏移（正数往上）。
        upper: ``True`` 取上三角。

    Returns:
        新数组。
    """
    from .array import _coords

    if a.ndim < 2:
        raise ValueError("tril needs at least two dimensions")
    rows, cols = a.shape[-2], a.shape[-1]
    out = a.copy()
    for coords in _coords(a.shape):
        row, col = coords[-2], coords[-1]
        keep = (col >= row + diagonal) if upper else (col <= row + diagonal)
        if not keep:
            out.dtype.write(out.mem, _offset_of(out, coords, a.shape), 0.0)
    return out


def concat(items: Iterable[Array], dim: int = 0) -> Array:
    """拼接。"""
    seq = list(items)
    axis = dim % seq[0].ndim
    out_shape = list(seq[0].shape)
    out_shape[axis] = sum(item.shape[axis] for item in seq)
    out = Array.empty(out_shape, seq[0].dtype)
    offset = 0
    for item in seq:
        copy_into(item, out.narrow(axis, offset, item.shape[axis]))
        offset += item.shape[axis]
    return out


def stack(items: Iterable[Array], dim: int = 0) -> Array:
    """堆叠。"""
    seq = list(items)
    return concat([item.unsqueeze(dim) for item in seq], dim)


# 排序与 pad（这几个不做成内核：调用量小，语义边界多，Python 更好核对）

def sort(a: Array, dim: int = -1, descending: bool = False
         ) -> tuple[Array, Array]:
    """沿某维排序，返回 ``(值, 下标)``。

    实现方式是「把被排的那一维挪到最后 → 按行做一次 Python 排序 → 挪回原顺序」。
    模型里只在采样与 top-k 上用得到，行长度是词表量级但行数很小，Python 的
    ``sorted`` 够用，而且下标语义一眼能核对。
    """
    axis = dim % a.ndim
    others = [i for i in range(a.ndim) if i != axis]
    moved = a.permute(*(others + [axis]))
    cols = moved.shape[-1]
    rows = moved.numel // (cols or 1)
    dense = moved.contiguous_copy().reshape(rows, cols)
    # 整块写完再收口：逐行 ``values[r] = ...`` 要求源的形状与行视图逐维相等，
    # 而 ``from_sequence`` 只能造出 ``[1, cols]`` 这种带前导维的形状，容易踩秩错位。
    flat = dense._flat_values()
    out_values: list[float] = []
    out_indices: list[float] = []
    for r in range(rows):
        row = flat[r * cols:(r + 1) * cols]
        order = sorted(range(cols), key=lambda i: row[i], reverse=descending)
        out_values.extend(row[i] for i in order)
        out_indices.extend(float(i) for i in order)
    values = Array.empty((rows, cols), a.dtype)
    values._write_flat(out_values)
    indices = Array.empty((rows, cols), D.I64)
    indices._write_flat(out_indices)
    back = others + [axis]
    restore = [back.index(i) for i in range(a.ndim)]
    return (values.reshape(moved.shape).permute(*restore),
            indices.reshape(moved.shape).permute(*restore))


def topk(a: Array, k: int, dim: int = -1, largest: bool = True,
         sorted_: bool = True) -> tuple[Array, Array]:
    """沿某维取前 ``k`` 个，返回 ``(值, 下标)``。"""
    del sorted_
    axis = dim % a.ndim
    values, indices = sort(a, axis, descending=largest)
    return values.narrow(axis, 0, k), indices.narrow(axis, 0, k)


def pad(a: Array, spec: Sequence[int], mode: str = "constant",
        value: float = 0.0) -> Array:
    """按 torch 的 ``(last_left, last_right, ...)`` 顺序补边。"""
    if len(spec) % 2:
        raise ValueError(f"pad spec must have even length, got {tuple(spec)}")
    widths = [(0, 0)] * a.ndim
    for depth in range(len(spec) // 2):
        left, right = int(spec[2 * depth]), int(spec[2 * depth + 1])
        widths[a.ndim - 1 - depth] = (left, right)
    out_shape = tuple(size + widths[i][0] + widths[i][1] for i, size in enumerate(a.shape))
    out = Array.empty(out_shape, a.dtype)
    if mode == "constant":
        # 常数补边 = 整块先填 value，再把原数组搬到中间那块：两次 C 内核调用，
        # 不要按元素走 Python 循环（prefill 里 pad 曾经吃掉三分之一的时间）。
        if any(left or right for left, right in widths):
            kernel.fill(out, value)
        else:
            out = Array.empty(out_shape, a.dtype)     # 没有补边时形状等于 a
        inner = tuple(slice(widths[i][0], widths[i][0] + a.shape[i])
                      for i in range(a.ndim))
        kernel.copy(out[inner], a)
        return out
    from .array import _coords

    for coords in _coords(out_shape):
        src = []
        for axis, index in enumerate(coords):
            shift = index - widths[axis][0]
            if 0 <= shift < a.shape[axis]:
                src.append(shift)
            elif mode == "replicate":
                src.append(min(max(shift, 0), a.shape[axis] - 1))
            elif mode == "reflect":
                src.append(_reflect_index(shift, a.shape[axis]))
            else:
                raise ValueError(f"pad mode {mode!r} is not supported")
        target = _offset_of(out, coords, out_shape)
        out.dtype.write(out.mem, target,
                        a.dtype.read(a.mem, _offset_of(a, tuple(src), a.shape)))
    return out


def _reflect_index(index: int, size: int) -> int:
    """反射模式的合法下标：``[-1] -> 1``、``[size] -> size-2``。"""
    if size == 1:
        return 0
    period = 2 * (size - 1)
    value = index % period
    return value if value < size else period - value


def solve_triangular(lower: Array, rhs: Array, upper: bool = False,
                     unitriangular: bool = False) -> Array:
    """解 ``A X = B``（逐批前代/回代）。

    Args:
        lower: ``[bn, L, L]`` 三角系数。
        rhs: ``[bn, L, n]`` 右端项。
        upper: ``True`` 时按上三角解。
        unitriangular: 对角线视为 1。

    Returns:
        与 ``rhs`` 同形。

    Raises:
        ValueError: 阶数与右端行数不匹配。
    """
    a = lower.astype(D.F64) if lower.dtype != D.F64 else lower
    b = rhs.astype(D.F64) if rhs.dtype != D.F64 else rhs
    if a.ndim != 3 or a.shape[-1] != a.shape[-2]:
        raise ValueError(f"coefficient must be [bn, L, L], got {list(a.shape)}")
    if b.shape[:-2] != a.shape[:-2] or b.shape[-2] != a.shape[-1]:
        raise ValueError(f"rhs {list(b.shape)} does not match {list(a.shape)}")
    order = a.shape[-1]
    out = b.contiguous_copy()
    rows = range(order - 1, -1, -1) if upper else range(order)
    for i in rows:
        acc = out.narrow(1, i, 1).squeeze(1)             # [bn, n]，strided 视图
        near = range(i + 1, order) if upper else range(i)
        for j in near:
            coefficient = a.narrow(1, i, 1).squeeze(1).narrow(1, j, 1)   # [bn, 1]
            row = out.narrow(1, j, 1).squeeze(1)                          # [bn, n]
            acc = binary("sub", acc, binary("mul", coefficient, row))
        if not unitriangular:
            diagonal = a.narrow(1, i, 1).squeeze(1).narrow(1, i, 1)       # [bn, 1]
            acc = binary("div", acc, diagonal)
        copy_into(acc, out.narrow(1, i, 1).squeeze(1))
    return out.astype(rhs.dtype)


def isfinite(a: Array) -> Array:
    """有限性判断。"""
    out = Array.empty(a.shape, BOOL)
    for coords in _coords_of(a):
        value = a.dtype.read(a.mem, _offset_of(a, coords, a.shape))
        out.dtype.write(out.mem, _offset_of(out, coords, a.shape),
                        1.0 if value == value and abs(value) != float("inf") else 0.0)
    return out


def isnan(a: Array) -> Array:
    """NaN 判断。"""
    out = Array.empty(a.shape, BOOL)
    for coords in _coords_of(a):
        value = a.dtype.read(a.mem, _offset_of(a, coords, a.shape))
        out.dtype.write(out.mem, _offset_of(out, coords, a.shape),
                        1.0 if value != value else 0.0)
    return out


def _coords_of(a: Array) -> Iterable[tuple[int, ...]]:
    """形状的全部坐标。"""
    from .array import _coords

    return _coords(a.shape)


__all__ = ["argmax", "argmin", "baddbmm", "binary", "binary_into", "bmm", "clamp_into",
           "compare", "concat", "copy_into", "cumsum", "einsum", "gather",
           "index_add_into", "index_copy_into", "index_select", "isfinite", "isnan",
           "masked_fill_into", "masked_select", "matmul", "nonzero", "pad", "reduce",
           "rms_norm", "softmax", "solve_triangular", "sort", "stack", "tile", "topk",
           "tril", "unary", "unary_into", "where"]
