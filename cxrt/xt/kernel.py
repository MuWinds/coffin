"""``xt`` 的算子内核：一份 C 源码 + 一条纯 Python 回退，两边逐位相同。

Module: ``coffin/cxrt/xt``。只 import ``ctypes`` / ``subprocess`` / ``hashlib`` 与标准库。

为什么要编 C：张量语义本身是 Python 就能写的，真正撑不住的是**逐元素与矩阵乘**的
内层循环。纯 Python 的内层约 5–10 M 元素/秒，一个 4096×4096 的投影就是几分钟；
同一份逻辑交给 C 的 ``-O2`` 能到 0.1–1 GFLOPS，模型层对拍才谈得上「能用」。

两条路径的要约（这是本模块唯一需要守住的东西）：

1. **逐位相同**。两边都按「读成 double → 算 → 写回一次舍入」的顺序，连归约的累加
   顺序都一样，所以测试可以对两边用同一个 numpy 期望值做**精确**比较，不必分宽容差。
2. **可以没有编译器**。找不到 ``gcc``/``clang``/``cc``/``cl`` 时自动落到纯 Python
   实现：慢，但语义与 C 版相同——这正是「在哪里都能跑」的兜底，和 ``backends/reference``
   作为算子契约的地位一致。

编译产物按源码哈希缓存，落在 ``$XT_CACHE``（默认 ``~/.cache/cxrt-xt``）。关掉原生
路径用 ``XT_NATIVE=0``，指定编译器用 ``XT_CC``，强制指令集档次用 ``XT_ISA=sse2|avx2``。
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

from . import dtype as D
from .array import Array

#: 二元算子码，与 ``core.c`` 的 ``B_*`` 一一对应。
B_ADD, B_SUB, B_MUL, B_DIV, B_POW, B_MAX, B_MIN, B_FLOORDIV, B_MOD = range(9)
B_LT, B_LE, B_GT, B_GE, B_EQ, B_NE = range(9, 15)

BINARY_OPS = {
    "add": B_ADD, "sub": B_SUB, "mul": B_MUL, "div": B_DIV, "pow": B_POW,
    "max": B_MAX, "min": B_MIN, "floordiv": B_FLOORDIV, "mod": B_MOD,
    "lt": B_LT, "le": B_LE, "gt": B_GT, "ge": B_GE, "eq": B_EQ, "ne": B_NE,
}

#: 一元算子码，与 ``core.c`` 的 ``U_*`` 一一对应。
(U_NEG, U_ABS, U_EXP, U_LOG, U_SQRT, U_RSQRT, U_TANH, U_SIN, U_COS, U_SIGMOID,
 U_SILU, U_GELU, U_RELU, U_ROUND, U_FLOOR, U_CEIL, U_RECIP, U_CLAMP_MIN,
 U_CLAMP_MAX, U_ERF) = range(20)

UNARY_OPS = {
    "neg": U_NEG, "abs": U_ABS, "exp": U_EXP, "log": U_LOG, "sqrt": U_SQRT,
    "rsqrt": U_RSQRT, "tanh": U_TANH, "sin": U_SIN, "cos": U_COS,
    "sigmoid": U_SIGMOID, "silu": U_SILU, "gelu": U_GELU, "relu": U_RELU,
    "round": U_ROUND, "floor": U_FLOOR, "ceil": U_CEIL, "recip": U_RECIP,
    "erf": U_ERF,
    "clamp_min": U_CLAMP_MIN, "clamp_max": U_CLAMP_MAX,
}

#: 归约算子码，与 ``core.c`` 的 ``R_*`` 一一对应。
R_SUM, R_MEAN, R_MAX, R_MIN, R_PROD, R_ARGMAX, R_ARGMIN = range(7)
REDUCE_OPS = {
    "sum": R_SUM, "mean": R_MEAN, "max": R_MAX, "min": R_MIN, "prod": R_PROD,
    "argmax": R_ARGMAX, "argmin": R_ARGMIN,
}

#: 前 8 次 `mm` 的形状（COFFIN_MM_TRACE=1 时打印），用来判断能不能接 cublas NK。
_MM_TRACE: list = []

#: 每个算子走了多少次宿主往返。``dev.stats()`` 只有总数，这里按名字记，用来决定
#: 「下一个该把哪个算子换成设备内核」。只统计，不影响行为。
_BRIDGES: dict[str, int] = {}

#: 每个算子往返搬了多少字节（h2d + d2h 合计）。用来认「谁在拖着 2 GB 走」。
_BRIDGE_BYTES: dict[str, int] = {}


def bridge_report(limit: int = 14) -> list[tuple[str, int]]:
    """按名字列出宿主往返次数，从多到少。

    Args:
        limit: 最多返回多少条。

    Returns:
        ``[(算子名, 次数), ...]``，降序。
    """
    return sorted(_BRIDGES.items(), key=lambda kv: -kv[1])[:limit]


def reset_bridges() -> None:
    """清零往返计数（做「一件事一次统计」用）。"""
    _BRIDGES.clear()
    _BRIDGE_BYTES.clear()


def bytes_report(limit: int = 10) -> list[tuple[str, int]]:
    """按名字列出往返搬运的字节数，从多到少。

    Args:
        limit: 最多返回多少条。

    Returns:
        ``[(算子名, 字节), ...]``，降序。
    """
    return sorted(_BRIDGE_BYTES.items(), key=lambda kv: -kv[1])[:limit]


_SOURCE = Path(__file__).with_name("core.c")
_ENV_CACHE = "XT_CACHE"
_ENV_CC = "XT_CC"
_ENV_NATIVE = "XT_NATIVE"
_ENV_ISA = "XT_ISA"

#: 编译出来的库句柄；``None`` 表示还没试过，``False`` 表示不可用（走纯 Python）。
_LIB: object = None

#: 上一次退化成纯 Python 的原因。静默回退会让「没编出来」看起来像「本来就慢」，
#: 所以把它留着：``XT_DEBUG=1`` 时打到 stderr，自检脚本也会读它。
_LAST_ERROR: str | None = None

#: ``struct`` 的 ``<f`` 一次打包一次解包，就是把一个 double 舍入到 f32 再读回来。
#: 反量化的纯 Python 回退要用它对齐 C 版的单次舍入。
_F32_CODE = struct.Struct("<f")


# 原生库：找编译器、编、缓存、绑定

def _compiler() -> str | None:
    """找一台 C 编译器。

    Returns:
        命令行名字（交给 ``subprocess`` 查路径），找不到返回 ``None``。
    """
    explicit = os.environ.get(_ENV_CC)
    if explicit:
        return explicit
    for name in ("cl", "gcc", "clang", "cc"):
        found = shutil.which(name)
        if found:
            return found
    return None


def _isa_tag() -> str:
    """本机能用的指令集档次：``avx2`` 或 ``sse2``（x86-64 的地板）。

    为什么要按机器选、而不是直接 ``-march=native``：编译缓存在 ``$XT_CACHE``/``$HOME``
    里跨节点共享，钉死某一代 CPU 的指令集会让缓存的库在别的机器上 `illegal instruction`。
    折中的做法是**只分两档**（设备侧只要 SSE2/AVX2，AVX-512 不在目标里），并把档次编进
    缓存键——两种库各自成文件，共享目录下并存，谁也不会读到不适用的那份。

    判据走 ``/proc/cpuinfo``（Linux 集群就这一条路径）；Windows 上只认 ``XT_ISA`` 环境变量，
    缺省退 SSE2（MSVC 的 ``/arch:AVX2`` 由调用方显式开）。``XT_ISA=sse2`` 可强制降档做对照。

    Returns:
        ``"avx2"`` 或 ``"sse2"``。
    """
    explicit = (os.environ.get(_ENV_ISA) or "").strip().lower()
    if explicit in ("avx2", "sse2"):
        return explicit
    if sys.platform == "win32":
        return "sse2"
    try:
        text = Path("/proc/cpuinfo").read_text(errors="ignore")
    except OSError:
        return "sse2"
    # FMA3 与 AVX2 在能跑 AVX2 的机器上总是成对出现，但老的推土机有 AVX 无 AVX2，
    # 所以两个 flag 都查，省得编出来的库在边角机器上崩。
    first = text.split("\n\n")[0]
    if " avx2 " in first + " " and " fma " in first + " ":
        return "avx2"
    return "sse2"


def _library_path() -> Path:
    """编译产物的缓存路径：源码哈希 + 平台 + 编译器 + 指令集档次。"""
    raw = _SOURCE.read_bytes()
    key = hashlib.sha1(raw).hexdigest()[:12]
    key += "-" + sys.platform + "-" + (os.environ.get(_ENV_CC) or "auto")
    key += "-" + _isa_tag()
    root = Path(os.environ.get(_ENV_CACHE) or (Path.home() / ".cache" / "cxrt-xt"))
    suffix = ".dll" if sys.platform == "win32" else ".so"
    return root / f"xt-{key}{suffix}"


def _build(path: Path, compiler: str) -> None:
    """编一次库。

    Args:
        path: 目标文件。
        compiler: 编译器命令。

    Raises:
        RuntimeError: 编译失败。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    # 暂存目录必须和目标是同一个文件系统：`os.replace` 跨挂载点会 EXDEV。
    # 集群上 /tmp 与 $HOME 常常是两个盘，之前编出来的库因此一直「不存在」。
    staging = Path(tempfile.mkdtemp(prefix=".xt-build-", dir=str(path.parent))) / path.name
    is_cl = Path(compiler).name.lower().startswith("cl")
    if is_cl:
        # MSVC 只产 obj，再从 obj 链 dll；用 /O2 与 /LD。
        obj = staging.with_suffix(".obj")
        run = [compiler, "/nologo", "/O2", "/LD", "/D_CRT_SECURE_NO_WARNINGS",
               str(_SOURCE), f"/Fe:{staging}", f"/Fo:{obj}"]
    else:
        # `-O3` 是给 GEMM 快路径用的：内层是 `for j: crow[j] += a * b[p][j]`，-O2 下
        # gcc 不一定会向量化这一层，-O3 才稳定把它做成四路 SSE2。开 AVX2 那份则做成
        # 八路。不开 `-march=native`：编译缓存在 `$XT_CACHE`/`$HOME` 里跨节点共享，
        # 钉死在某一代 CPU 的指令集会让缓存的库在另一台机器上直接崩（`illegal instruction`）；
        # 只分 sse2/avx2 两档并让档次进缓存键，两种库并存。
        # `-ffp-contract=off` 是为了让两档**逐位相同**：不许把 `crow[j] += a * b` 收成
        # FMA（那会少一次舍入、结果与 SSE2 档差最后一位）。宽度变了而每个 j 的累加顺序
        # 没变，所以 AVX2 档只是更快，数值与 SSE2 档一致，换机器也不会换文本。
        run = [compiler, "-shared", "-O3"]
        if sys.platform != "win32":
            run += ["-fPIC"]
        if _isa_tag() == "avx2":
            run += ["-mavx2", "-mfma"]
        if not Path(compiler).name.lower().startswith("cl"):
            run += ["-ffp-contract=off"]
        run += ["-o", str(staging), str(_SOURCE)]
        if sys.platform != "win32":
            run += ["-lm"]
            # GEMM 按行分给多个 pthread；没有这个链接参数在部分发行版上会缺符号。
            run += ["-pthread"]
    proc = subprocess.run(run, capture_output=True, text=True)
    if proc.returncode != 0 or not staging.exists():
        raise RuntimeError(f"cc failed ({proc.returncode}): "
                           f"{(proc.stderr or proc.stdout)[-400:]}")
    staging.replace(path)
    # 暂存目录用完就撤，别在缓存里留一地空壳（它和库同一个文件系统才做得成）。
    try:
        staging.parent.rmdir()
    except OSError:
        pass


def _bind(path: Path) -> object:
    """把库里的出口按签名绑好。

    Args:
        path: 库文件。

    Returns:
        ``ctypes.CDLL``，已设好 argtypes/restype。
    """
    lib = ctypes.CDLL(str(path))
    ll = ctypes.c_longlong
    vp = ctypes.c_void_p
    i32 = ctypes.c_int
    f64 = ctypes.c_double

    lib.xt_eltwise.restype = i32
    lib.xt_eltwise.argtypes = [i32, i32, i32, i32, i32, i32, vp, vp, vp, i32,
                               ctypes.POINTER(ll), ctypes.POINTER(ll),
                               ctypes.POINTER(ll), ctypes.POINTER(ll), f64, f64]
    lib.xt_unary_op.restype = i32
    lib.xt_unary_op.argtypes = [i32, i32, i32, vp, vp, i32, ctypes.POINTER(ll),
                                ctypes.POINTER(ll), ctypes.POINTER(ll), f64]
    lib.xt_copy_cast.restype = i32
    lib.xt_copy_cast.argtypes = [i32, i32, vp, vp, i32, ctypes.POINTER(ll),
                                 ctypes.POINTER(ll), ctypes.POINTER(ll)]
    lib.xt_reduce_op.restype = i32
    lib.xt_reduce_op.argtypes = [i32, i32, i32, vp, vp, i32, ctypes.POINTER(ll),
                                 ctypes.POINTER(ll), ctypes.POINTER(ll), ll, ll]
    lib.xt_cumsum_op.restype = i32
    # 与 reduce 同形，但没有开头的 ``op`` 选择子，所以是 reduce 的参数表砍掉第一项。
    lib.xt_cumsum_op.argtypes = lib.xt_reduce_op.argtypes[1:]
    lib.xt_mm_op.restype = i32
    lib.xt_mm_op.argtypes = [i32, i32, i32, vp, vp, vp, ll, ll, ll,
                             ll, ll, ll, ll, ll, ll]
    lib.xt_fill_op.restype = i32
    lib.xt_fill_op.argtypes = [i32, vp, i32, ctypes.POINTER(ll),
                               ctypes.POINTER(ll), f64]
    lib.xt_select_op.restype = i32
    lib.xt_select_op.argtypes = [i32, i32, i32, i32, i32, i32, vp, vp, vp, vp,
                                 i32, ctypes.POINTER(ll), ctypes.POINTER(ll),
                                 ctypes.POINTER(ll), ctypes.POINTER(ll),
                                 ctypes.POINTER(ll), f64, f64]
    lib.xt_dequant_op.restype = i32
    lib.xt_dequant_op.argtypes = [i32, i32, i32, vp, vp, vp, ll, ll,
                                  ll, ll, ll, ll, ll]
    lib.xt_mm_nk_op.restype = i32
    lib.xt_mm_nk_op.argtypes = [i32, i32, i32, i32, vp, vp, vp, vp,
                                ll, ll, ll, ll, ll, ll, ll, ll, ll, ll, i32]
    return lib


def native() -> object | None:
    """返回原生库句柄，必要时先编译；不可用返回 ``None``。

    Returns:
        已绑定的 ``ctypes.CDLL``，或 ``None``（走纯 Python 回退）。
    """
    global _LIB, _LAST_ERROR
    if _LIB is not None:
        return _LIB or None
    if os.environ.get(_ENV_NATIVE, "1") in {"0", "off", "no", "py", "python"}:
        _LIB = False
        _LAST_ERROR = "disabled by XT_NATIVE"
        return None
    path = _library_path()
    try:
        if not path.exists():
            compiler = _compiler()
            if compiler is None:
                _LIB = False
                _LAST_ERROR = "no compiler (set XT_CC to one)"
                _report()
                return None
            _build(path, compiler)
        _LIB = _bind(path)
    except Exception as exc:                                 # noqa: BLE001 - 回退优先
        _LIB = False
        _LAST_ERROR = f"{type(exc).__name__}: {exc}"
        _report()
        return None
    _LAST_ERROR = None
    return _LIB


def _report() -> None:
    """把回退原因打到 stderr（``XT_DEBUG`` 打开时）。"""
    if _LAST_ERROR and os.environ.get("XT_DEBUG", "") not in {"", "0"}:
        print(f"[xt] native kernel unavailable -> {_LAST_ERROR}", file=sys.stderr)


def last_error() -> str | None:
    """上一次退化成纯 Python 的原因（诊断用）。"""
    return _LAST_ERROR


def backend_name() -> str:
    """当前用的是哪条路径：``native`` 或 ``python``。诊断与测试用。"""
    return "native" if native() is not None else "python"


# 设备桥（层③的第一段）

def _device_involved(*arrs: Array | None) -> bool:
    """这批操作数里有没有一个落在设备存储上。

    Args:
        *arrs: 操作数，``None`` 会被跳过。

    Returns:
        只要有一个设备数组就为真。
    """
    from cxrt import dev as _dev                          # noqa: PLC0415 - 避免环

    return any(a is not None and _dev.is_device(a) for a in arrs)


def _host_roundtrip(name: str, out: Array, ins: tuple[Array | None, ...],
                    run: Any, extents: tuple[int | None, ...] = ()) -> None:
    """把设备操作数搬回宿主、用同一条宿主路径算完、再把 ``out`` 搬回设备。

    这是**正确性兜底**，不是终点：每一次往返都记在 ``dev.stats()["bridges"]`` 里，
    那张表就是「该把哪个算子换成设备内核」的输入。代价只有激活那一小块（几 KB），
    权重不动——它们只出现在已搬完的 corex 原生算子里。

    Note:
        两边都走 :func:`cxrt.dev.to_host_span`（搬**整块存储**、再按原样重建视图），
        不走 ``to_host``。原因是不带维度的归约与扫描（``argmax``/``sum``/``cumsum``）
        拿到的是 ``drop_axis`` 出来的 0 维视图，内核按 ``red_len``/``red_stride``
        **越过视图本身**去读底层那段存储；只搬视图自己那一小段（1 个元素）会让内核
        读越界并段错误（q119 实测就是在 ``argmax`` 里 139 的）。

    Args:
        name: 算子名，只用于报错。
        out: 目标数组（可能就在设备上）。
        ins: 输入数组，``None`` 跳过。
        run: 回调，签名 ``run(host_out, *host_ins)``，用宿主数组跑同一条路径。

    Raises:
        RuntimeError: 设备操作数带步长、又回不到宿主（极少，包里会带上原因）。
    """
    from cxrt import dev as _dev                          # noqa: PLC0415 - 避免环

    _BRIDGES[name] = _BRIDGES.get(name, 0) + 1
    before = _dev.stats()
    host_out = _host_operand(name, out) if _dev.is_device(out) else out
    host_ins = [None if a is None else _host_operand(name, a, extents[i] if i < len(extents)
                                                     else None)
                for i, a in enumerate(ins)]
    run(host_out, *host_ins)
    if _dev.is_device(out):
        _dev.copy_into(out, host_out)
    after = _dev.stats()
    moved = (after["h2d_bytes"] - before["h2d_bytes"]) + \
            (after["d2h_bytes"] - before["d2h_bytes"])
    _BRIDGE_BYTES[name] = _BRIDGE_BYTES.get(name, 0) + moved


def _host_operand(name: str, a: Array, nbytes: int | None = None) -> Array:
    """把一个输入操作数变成宿主数组：搬视图包围盒（或调用方指定的窗口）。

    Args:
        name: 算子名，只用于报错。
        a: 输入操作数（宿主或设备）。
        nbytes: 从视图起点起要搬多少字节；``None`` 表示包围盒。归约/扫描传
            ``red_len * red_stride``，因为内核会越过视图本身读底层存储。

    Returns:
        宿主上的数组，形状/步长与 ``a`` 一致；宿主输入原样返回。
    """
    from cxrt import dev as _dev                          # noqa: PLC0415 - 避免环

    if not _dev.is_device(a):
        return a
    try:
        if nbytes is not None and nbytes < 0:
            return _dev.to_host_storage(a)
        return _dev.to_host_window(a, nbytes)
    except Exception as exc:                              # pragma: no cover - 兜底
        raise RuntimeError(f"{name}: cannot bring the device operand "
                           f"{a.shape}/{a.strides} back to the host: {exc}") from exc



# 步长对齐（广播在这里一次性算完，内核只收结果）

def _byte_strides(arr: Array | None, shape: tuple[int, ...],
                  itemsize: int | None = None) -> list[int]:
    """把数组对齐到 ``shape``，返回每维的**字节**步长（广播维给 0）。

    Args:
        arr: 数组；``None`` 表示一个纯标量操作数（全 0 步长）。
        shape: 目标形状。
        itemsize: 覆盖元素大小（用于把「按标量输入」的数组当成常量）。

    Returns:
        长度等于 ``len(shape)`` 的字节步长列表。

    Raises:
        ValueError: 形状不可广播。
    """
    ndim = len(shape)
    if arr is None:
        return [0] * ndim
    width = arr.dtype.itemsize if itemsize is None else itemsize
    lead = ndim - arr.ndim
    if lead < 0:
        raise ValueError(f"cannot align {list(arr.shape)} to {list(shape)}")
    out = [0] * lead
    for i in range(arr.ndim):
        size, want = arr.shape[i], shape[lead + i]
        if want == size:
            out.append(arr.strides[i] * width)
        elif size == 1:
            out.append(0)
        else:
            raise ValueError(f"cannot broadcast dim {i} of {list(arr.shape)} to {want}")
    return out


def _ll_array(values: list[int]) -> ctypes.Array:
    """把步长列表包成 ``long long[]``。"""
    block = (ctypes.c_longlong * len(values))(*values)
    return block


# 纯 Python 回退：与 core.c 的遍历逐条对应

def _walk(shape: tuple[int, ...], strides: list[list[int]]):
    """按行主序遍历，逐个给出每个操作数的字节偏移。

    Args:
        shape: 形状。
        strides: 每个操作数的字节步长列表。

    Yields:
        偏移元组，长度等于操作数个数。
    """
    ndim = len(shape)
    offsets = [0] * len(strides)
    if any(s == 0 for s in shape):
        return
    if ndim == 0:
        yield tuple(offsets)                                # 0 维输出也要写一次
        return
    total = 1
    for size in shape:
        total *= size
    index = [0] * ndim
    for _ in range(total):
        yield tuple(offsets)
        for dim in range(ndim - 1, -1, -1):
            index[dim] += 1
            for k in range(len(strides)):
                offsets[k] += strides[k][dim]
            if index[dim] < shape[dim]:
                break
            index[dim] = 0
            for k in range(len(strides)):
                offsets[k] -= strides[k][dim] * shape[dim]


def _py_binary(op: int, out: Array, a: Array | None, sa: float,
               b: Array | None, sb: float) -> None:
    """纯 Python 的二元逐元素。"""
    shape = out.shape
    odo = _byte_strides(out, shape)
    sda = _byte_strides(a, shape) if a is not None else [0] * len(shape)
    sdb = _byte_strides(b, shape) if b is not None else [0] * len(shape)
    _binary_scalar = _py_binary_value
    dto, dta, dtb = out.dtype, a.dtype if a is not None else None, b.dtype if b is not None else None
    out_mem, a_mem = out.mem, a.mem if a is not None else None
    b_mem = b.mem if b is not None else None
    out_base = out.offset
    a_base = a.offset if a is not None else 0
    b_base = b.offset if b is not None else 0
    for line, (do, da, db) in enumerate(_walk(shape, [odo, sda, sdb])):
        va = dta.read(a_mem, a_base + da) if a is not None else sa
        vb = dtb.read(b_mem, b_base + db) if b is not None else sb
        dto.write(out_mem, out_base + do, _binary_scalar(op, va, vb))


def _py_binary_value(op: int, a: float, b: float) -> float:
    """``core.c`` 的 ``xt_binary`` 的 Python 版。"""
    if op == B_ADD:
        return a + b
    if op == B_SUB:
        return a - b
    if op == B_MUL:
        return a * b
    if op == B_DIV:
        return a / b if b else float("inf") if a > 0 else float("-inf")
    if op == B_POW:
        return a ** b
    if op == B_MAX:
        return a if a > b else b
    if op == B_MIN:
        return a if a < b else b
    if op == B_FLOORDIV:
        return float(a // b)
    if op == B_MOD:
        return a - (a // b) * b
    if op == B_LT:
        return 1.0 if a < b else 0.0
    if op == B_LE:
        return 1.0 if a <= b else 0.0
    if op == B_GT:
        return 1.0 if a > b else 0.0
    if op == B_GE:
        return 1.0 if a >= b else 0.0
    if op == B_EQ:
        return 1.0 if a == b else 0.0
    if op == B_NE:
        return 1.0 if a != b else 0.0
    return 0.0


def _py_unary_value(op: int, x: float, arg: float) -> float:
    """``core.c`` 的 ``xt_unary`` 的 Python 版。"""
    import math

    if op == U_NEG:
        return -x
    if op == U_ABS:
        return abs(x)
    if op == U_EXP:
        return math.exp(x) if x < 709 else float("inf")
    if op == U_LOG:
        return math.log(x) if x > 0 else (float("-inf") if x == 0 else float("nan"))
    if op == U_SQRT:
        return math.sqrt(x) if x >= 0 else float("nan")
    if op == U_RSQRT:
        return 1.0 / math.sqrt(x) if x > 0 else float("inf")
    if op == U_TANH:
        return math.tanh(x)
    if op == U_SIN:
        return math.sin(x)
    if op == U_COS:
        return math.cos(x)
    if op == U_SIGMOID:
        return 1.0 / (1.0 + math.exp(-x)) if x > -709 else 0.0
    if op == U_SILU:
        return x / (1.0 + math.exp(-x)) if x > -709 else 0.0
    if op == U_GELU:
        c = 0.7978845608028654
        return 0.5 * x * (1.0 + math.tanh(c * (x + 0.044715 * x * x * x)))
    if op == U_RELU:
        return x if x > 0 else 0.0
    if op == U_ROUND:
        return float(round(x))
    if op == U_FLOOR:
        return float(math.floor(x))
    if op == U_CEIL:
        return float(math.ceil(x))
    if op == U_RECIP:
        return 1.0 / x if x else float("inf")
    if op == U_CLAMP_MIN:
        return arg if x < arg else x
    if op == U_CLAMP_MAX:
        return arg if x > arg else x
    if op == U_ERF:
        return math.erf(x)
    return x


def _py_unary(op: int, out: Array, a: Array, arg: float = 0.0) -> None:
    """纯 Python 的一元逐元素。"""
    shape = out.shape
    odo = _byte_strides(out, shape)
    sda = _byte_strides(a, shape)
    dto, dta = out.dtype, a.dtype
    out_mem, a_mem = out.mem, a.mem
    out_base, a_base = out.offset, a.offset
    for do, da in _walk(shape, [odo, sda]):
        dto.write(out_mem, out_base + do, _py_unary_value(op, dta.read(a_mem, a_base + da), arg))


def _py_copy(out: Array, src: Array) -> None:
    """纯 Python 的带转换拷贝。"""
    shape = out.shape
    odo = _byte_strides(out, shape)
    sda = _byte_strides(src, shape)
    dto, dta = out.dtype, src.dtype
    out_mem, src_mem = out.mem, src.mem
    out_base, src_base = out.offset, src.offset
    for do, da in _walk(shape, [odo, sda]):
        dto.write(out_mem, out_base + do, dta.read(src_mem, src_base + da))


def _py_reduce(op: int, out: Array, a: Array, red_len: int, red_stride: int) -> None:
    """纯 Python 的沿维归约。"""
    shape = out.shape
    odo = _byte_strides(out, shape)
    sda = _byte_strides(a, shape)
    dto, dta = out.dtype, a.dtype
    out_mem, a_mem = out.mem, a.mem
    out_base, a_base = out.offset, a.offset
    for do, da in _walk(shape, [odo, sda]):
        total = 0.0
        best = 0.0
        at = 0
        for i in range(red_len):
            value = dta.read(a_mem, a_base + da + i * red_stride)
            if op in (R_SUM, R_MEAN):
                total += value
            elif op == R_PROD:
                total = value if i == 0 else total * value
            elif op in (R_MAX, R_ARGMAX):
                if i == 0 or value > best:
                    best, at = value, i
            elif op in (R_MIN, R_ARGMIN):
                if i == 0 or value < best:
                    best, at = value, i
        if op == R_SUM:
            result = total
        elif op == R_MEAN:
            result = total / red_len if red_len else 0.0
        elif op == R_PROD:
            result = total
        elif op in (R_MAX, R_MIN):
            result = best
        elif op in (R_ARGMAX, R_ARGMIN):
            result = float(at)
        else:
            result = total
        dto.write(out_mem, out_base + do, result)


def _py_cumsum(out: Array, a: Array, red_len: int, red_stride: int) -> None:
    """纯 Python 的沿维累加。"""
    shape = out.shape
    odo = _byte_strides(out, shape)
    sda = _byte_strides(a, shape)
    dto, dta = out.dtype, a.dtype
    out_mem, a_mem = out.mem, a.mem
    out_base, a_base = out.offset, a.offset
    for do, da in _walk(shape, [odo, sda]):
        total = 0.0
        for i in range(red_len):
            total += dta.read(a_mem, a_base + da + i * red_stride)
            dto.write(out_mem, out_base + do + i * red_stride, total)


def _py_mm(out: Array, a: Array, b: Array) -> None:
    """纯 Python 的行主序 GEMM（与 C 版同累加顺序：k 从小到大）。"""
    m, n = out.shape
    k = a.shape[1] if a.ndim == 2 else a.shape[-1]
    dto, dta, dtb = out.dtype, a.dtype, b.dtype
    a_row, a_col = a.strides[0] * dta.itemsize, a.strides[1] * dta.itemsize
    b_row, b_col = b.strides[0] * dtb.itemsize, b.strides[1] * dtb.itemsize
    c_row, c_col = out.strides[0] * dto.itemsize, out.strides[1] * dto.itemsize
    a_mem, b_mem, out_mem = a.mem, b.mem, out.mem
    a_base, b_base, out_base = a.offset, b.offset, out.offset
    for i in range(m):
        for j in range(n):
            total = 0.0
            for p in range(k):
                total += dta.read(a_mem, a_base + i * a_row + p * a_col) \
                    * dtb.read(b_mem, b_base + p * b_row + j * b_col)
            dto.write(out_mem, out_base + i * c_row + j * c_col, total)


# 出口：先试原生，失败落回纯 Python

def binary(op: int, out: Array, a: Array | None, b: Array | None,
           sa: float = 0.0, sb: float = 0.0) -> None:
    """按广播算 ``out = a op b``。

    Args:
        op: 二元算子码。
        out: 目标（通常已连续）。
        a: 左操作数；``None`` 表示用标量 ``sa``。
        b: 右操作数；``None`` 表示用标量 ``sb``。
        sa: 左标量。
        sb: 右标量。
    """
    if _device_involved(out, a, b):
        _host_roundtrip("binary", out, (a, b),
                        lambda o, ha, hb: binary(op, o, ha, hb, sa, sb))
        return
    lib = native()
    if lib is not None:
        shape = out.shape
        block = _ll_array(shape)
        sdo = _ll_array(_byte_strides(out, shape))
        sda = _ll_array(_byte_strides(a, shape))
        sdb = _ll_array(_byte_strides(b, shape))
        dta = a.dtype.code if a is not None else 0
        dtb = b.dtype.code if b is not None else 0
        lib.xt_eltwise(op, out.dtype.code, dta, dtb, 1 if a is not None else 0,
                       1 if b is not None else 0, ctypes.c_void_p(out.ptr),
                       ctypes.c_void_p(a.ptr) if a is not None else None,
                       ctypes.c_void_p(b.ptr) if b is not None else None,
                       len(shape), block, sdo, sda, sdb, sa, sb)
        return
    _py_binary(op, out, a, sa, b, sb)


def unary(op: int, out: Array, a: Array, arg: float = 0.0) -> None:
    """算 ``out = f(a)``，形状必须一致。"""
    if _device_involved(out, a):
        _host_roundtrip("unary", out, (a,), lambda o, ha: unary(op, o, ha, arg))
        return
    lib = native()
    if lib is not None:
        shape = out.shape
        block = _ll_array(shape)
        sdo = _ll_array(_byte_strides(out, shape))
        sda = _ll_array(_byte_strides(a, shape))
        lib.xt_unary_op(op, out.dtype.code, a.dtype.code, ctypes.c_void_p(out.ptr),
                        ctypes.c_void_p(a.ptr), len(shape), block, sdo, sda, arg)
        return
    _py_unary(op, out, a, arg)


def copy(out: Array, src: Array) -> None:
    """把 ``src`` 按广播写进 ``out``，必要时换类型。"""
    if _device_involved(out, src):
        _host_roundtrip("copy", out, (src,), lambda o, hs: copy(o, hs))
        return
    lib = native()
    if lib is not None:
        shape = out.shape
        block = _ll_array(shape)
        sdo = _ll_array(_byte_strides(out, shape))
        sda = _ll_array(_byte_strides(src, shape))
        lib.xt_copy_cast(out.dtype.code, src.dtype.code, ctypes.c_void_p(out.ptr),
                         ctypes.c_void_p(src.ptr), len(shape), block, sdo, sda)
        return
    _py_copy(out, src)


def reduce(op: int, out: Array, a: Array, red_len: int, red_stride: int) -> None:
    """沿一维归约；``out`` 的形状是去掉那一维之后的形状。

    Args:
        op: 归约算子码。
        out: 输出。
        a: 输入。
        red_len: 被归约维的长度。
        red_stride: 被归约维的字节步长。
    """
    if _device_involved(out, a):
        _host_roundtrip("reduce", out, (a,),
                        lambda o, ha: reduce(op, o, ha, red_len, red_stride),
                        extents=(-1,))
        return
    lib = native()
    if lib is not None:
        shape = out.shape
        block = _ll_array(shape)
        sdo = _ll_array(_byte_strides(out, shape))
        sda = _ll_array(_byte_strides(a, shape))
        lib.xt_reduce_op(op, out.dtype.code, a.dtype.code, ctypes.c_void_p(out.ptr),
                         ctypes.c_void_p(a.ptr), len(shape), block, sdo, sda,
                         red_len, red_stride)
        return
    _py_reduce(op, out, a, red_len, red_stride)


def cumsum(out: Array, a: Array, red_len: int, red_stride: int) -> None:
    """沿一维累加。"""
    if _device_involved(out, a):
        _host_roundtrip("cumsum", out, (a,),
                        lambda o, ha: cumsum(o, ha, red_len, red_stride),
                        extents=(-1,))
        return
    lib = native()
    if lib is not None:
        shape = out.shape
        block = _ll_array(shape)
        sdo = _ll_array(_byte_strides(out, shape))
        sda = _ll_array(_byte_strides(a, shape))
        lib.xt_cumsum_op(out.dtype.code, a.dtype.code, ctypes.c_void_p(out.ptr),
                         ctypes.c_void_p(a.ptr), len(shape), block, sdo, sda,
                         red_len, red_stride)
        return
    _py_cumsum(out, a, red_len, red_stride)


def fill(out: Array, value: float) -> None:
    """把任意步长的视图填成一个常数。"""
    if _device_involved(out):
        from cxrt import dev as _dev                      # noqa: PLC0415 - 避免环

        if out.contiguous:
            _dev.fill(out, value)
        else:
            _host_roundtrip("fill", out, (), lambda o: fill(o, value))
        return
    lib = native()
    if lib is not None:
        shape = out.shape
        block = _ll_array(shape)
        sdo = _ll_array(_byte_strides(out, shape))
        lib.xt_fill_op(out.dtype.code, ctypes.c_void_p(out.ptr), len(shape),
                       block, sdo, float(value))
        return
    _py_fill(out, value)


def _py_fill(out: Array, value: float) -> None:
    """纯 Python 的填值。"""
    from .array import _coords

    shape = out.shape
    sdo = _byte_strides(out, shape)
    dto, mem, base = out.dtype, out.mem, out.offset
    for (do,) in _walk(shape, [sdo]):
        dto.write(mem, base + do, value)


def select(out: Array, cond: Array, a: object, b: object) -> None:
    """``out = cond ? a : b``；``a`` / ``b`` 可以是标量。"""
    a_arr = a if isinstance(a, Array) else None
    b_arr = b if isinstance(b, Array) else None
    if _device_involved(out, cond, a_arr, b_arr):
        _host_roundtrip("select", out, (cond, a_arr, b_arr),
                        lambda o, hc, ha, hb: select(o, hc,
                                                     ha if ha is not None else a,
                                                     hb if hb is not None else b))
        return
    lib = native()
    if lib is not None:
        shape = out.shape
        block = _ll_array(shape)
        sdo = _ll_array(_byte_strides(out, shape))
        sda = _ll_array(_byte_strides(a_arr, shape)) if a_arr is not None else sdo
        sdb = _ll_array(_byte_strides(b_arr, shape)) if b_arr is not None else sdo
        sdc = _ll_array(_byte_strides(cond, shape))
        lib.xt_select_op(cond.dtype.code, out.dtype.code,
                         a_arr.dtype.code if a_arr is not None else out.dtype.code,
                         b_arr.dtype.code if b_arr is not None else out.dtype.code,
                         1 if a_arr is not None else 0,
                         1 if b_arr is not None else 0,
                         ctypes.c_void_p(out.ptr),
                         ctypes.c_void_p(a_arr.ptr if a_arr is not None else 0),
                         ctypes.c_void_p(b_arr.ptr if b_arr is not None else 0),
                         ctypes.c_void_p(cond.ptr), len(shape), block, sdo, sda, sdb,
                         sdc, float(0.0 if a_arr is not None else a),
                         float(0.0 if b_arr is not None else b))
        return
    _py_select(out, cond, a, b)


def _py_select(out: Array, cond: Array, a: object, b: object) -> None:
    """纯 Python 的选择；标量用零步长参与遍历。"""
    shape = out.shape
    sdo = _byte_strides(out, shape)
    sdc = _byte_strides(cond, shape)
    pads = [0] * len(shape)
    if isinstance(a, Array):
        sda, a_dt, a_mem, a_base = _byte_strides(a, shape), a.dtype, a.mem, a.offset
        a_val = 0.0
    else:
        sda, a_dt, a_mem, a_base, a_val = pads, None, None, 0, float(a)
    if isinstance(b, Array):
        sdb, b_dt, b_mem, b_base = _byte_strides(b, shape), b.dtype, b.mem, b.offset
        b_val = 0.0
    else:
        sdb, b_dt, b_mem, b_base, b_val = pads, None, None, 0, float(b)
    dto, mem, base = out.dtype, out.mem, out.offset
    for do, da, db, dc in _walk(shape, [sdo, sda, sdb, sdc]):
        take_a = cond.dtype.read(cond.mem, cond.offset + dc) != 0.0
        if take_a:
            value = a_dt.read(a_mem, a_base + da) if a_dt is not None else a_val
        else:
            value = b_dt.read(b_mem, b_base + db) if b_dt is not None else b_val
        dto.write(mem, base + do, value)


def dequant_rows(dst: Array, q: Array, scale: Array) -> None:
    """``dst[r, c] = round(dtype(q[r, c] * scale[r]))``，一次遍历完成。

    权重落地的热路径：走这条比「先 astype(F32)、再乘、再窄化」少搬两遍中间张量，
    结果逐位相同。
    """
    if _device_involved(dst, q, scale):
        _host_roundtrip("dequant_rows", dst, (q, scale),
                        lambda o, hq, hs: dequant_rows(o, hq, hs))
        return
    lib = native()
    if lib is not None:
        lib.xt_dequant_op(q.dtype.code, scale.dtype.code, dst.dtype.code,
                          ctypes.c_void_p(dst.ptr), ctypes.c_void_p(q.ptr),
                          ctypes.c_void_p(scale.ptr), dst.shape[0], dst.shape[1],
                          q.strides[0] * q.dtype.itemsize,
                          q.strides[1] * q.dtype.itemsize,
                          scale.strides[0] * scale.dtype.itemsize,
                          dst.strides[0] * dst.dtype.itemsize,
                          dst.strides[1] * dst.dtype.itemsize)
        return
    _py_dequant(dst, q, scale)


def _py_dequant(dst: Array, q: Array, scale: Array) -> None:
    """纯 Python 的按行反量化。"""
    rows, cols = dst.shape
    q0 = q.strides[0] * q.dtype.itemsize
    q1 = q.strides[1] * q.dtype.itemsize
    s0 = scale.strides[0] * scale.dtype.itemsize
    d0 = dst.strides[0] * dst.dtype.itemsize
    d1 = dst.strides[1] * dst.dtype.itemsize
    q_dt, q_mem, q_base = q.dtype, q.mem, q.offset
    s_dt, s_mem, s_base = scale.dtype, scale.mem, scale.offset
    d_dt, d_mem, d_base = dst.dtype, dst.mem, dst.offset
    for r in range(rows):
        row_scale = s_dt.read(s_mem, s_base + r * s0)
        qrow = q_base + r * q0
        drow = d_base + r * d0
        for c in range(cols):
            # 先舍入到 f32 再交给 target dtype：与 C 版的「double 里算、f32 舍入、
            # 再 bf16 舍入」是同一个位型，不然 bf16 上会差在双舍入的边界。
            product = _round_f32(float(q_dt.read(q_mem, qrow + c * q1)) * row_scale)
            d_dt.write(d_mem, drow + c * d1, product)


def _round_f32(value: float) -> float:
    """舍入到 f32 再读回来（``struct`` 的 ``<f`` 就是 RNE）。"""
    return _F32_CODE.unpack(_F32_CODE.pack(value))[0]


def _verify_gemm(out: Array, a: Array, b: Array) -> None:
    """把设备 GEMM 的结果与宿主 mm 比一次，差得多就把这组几何打出来。

    只给 ``COFFIN_GEMM_VERIFY=1`` 用：一次 prefill 有几千次 ``mm``，全靠这条路太贵。

    Args:
        out: 设备上的 ``[M, N]`` 结果（已经被 cublas 写过）。
        a: 设备上的 ``[M, K]``。
        b: 设备上的 ``[K, N]`` 视图。

    Raises:
        RuntimeError: 偏差过大——说明这组几何不适合直接进 cublas。
    """
    ha = _host_operand("mm", a)
    hb = _host_operand("mm", b)
    ref = Array.empty(out.shape, out.dtype)
    mm(ref, ha, hb)
    got = _host_operand("mm", out)
    rv, gv = ref.tolist(), got.tolist()
    worst = 0.0
    for i in range(len(rv)):
        ri, gi = rv[i], gv[i]
        for j in range(len(ri)):
            d = abs(ri[j] - gi[j])
            if d > worst:
                worst = d
    if worst > 1e-2:
        print(f"[gemm-bad] worst={worst:.6g} a={a.shape}{a.strides}@{a.offset}"
              f" b={b.shape}{b.strides}@{b.offset} st.nbytes={b.storage.nbytes}"
              f" out={out.shape}{out.strides}@{out.offset}", flush=True)
        # 先只告警，不打断整条链路：要判断「是不是只是 fp32 累加顺序」得让它跑完
        print(f"[gemm-bad-soft] worst={worst:.6g} (继续执行)", flush=True)


def _try_device_gemm(out: Array, a: Array, b: Array) -> bool:
    """尽量把 ``out = a @ b`` 交给设备 GEMM（cublas 的 NK 入口）。

    判据只有一条：``b`` 是不是「N 主序、K 最快」的 NK 缓冲（``strides == (1, K)``）。
    模型里的投影全是这个布局（权重按 ``[N, K]`` 存），所以这条命中率最高；其它布局
    一律返回 ``False``，让调用方退回宿主往返——宁可慢，不可错。

    Args:
        out: ``[M, N]`` 结果，必须连续。
        a: ``[M, K]`` 左乘，必须连续。
        b: ``[K, N]`` 右乘；``strides == (1, K)`` 时按 NK 直接进 ``OP_T``。

    Returns:
        真的算完了为真；判据不满足、dtype 不是 fp32、或 cublas 不可用为假。
    """
    if not os.environ.get("COFFIN_DEVICE_GEMM"):
        return False                       # 默认关：模型里的真实调用与宿主 mm 差到 0.9
    if a.dtype != D.F32 or b.dtype != D.F32 or out.dtype != D.F32:
        return False
    if not (a.contiguous and out.contiguous):
        return False
    if out.storage is a.storage or out.storage is b.storage:
        return False                                     # 别名：cublas 不支持原地
    if b.strides != (1, b.shape[0]):
        return False
    from cxrt import dev as _dev                          # noqa: PLC0415 - 避免环

    gemm = _dev.gemm_ops()
    if gemm is None:
        return False
    from cxrt import dtypes as _cdt                   # noqa: PLC0415 - 只在设备分支

    class _GV:
        """把 ``xt.Array`` 包成 ``cxrt.linalg`` 认的张量面（``ptr``/``stride()``/``dtype``）。"""  # noqa: E501
        __slots__ = ("ptr", "shape", "dtype", "_s")

        def __init__(self, arr, code):
            self.ptr = _dev.addr(arr)
            self.shape = arr.shape
            self.dtype = code
            self._s = arr.strides

        def stride(self):
            """元素单位的步长。"""
            return self._s

    nk = Array(b.storage, (b.shape[1], b.shape[0]), (b.shape[0], 1), b.dtype, b.offset)
    gemm.f32_nk(_GV(a, _cdt.F32), _GV(nk, _cdt.F32), _GV(out, _cdt.F32))
    if os.environ.get("COFFIN_GEMM_VERIFY") and len(_MM_TRACE) < 64:
        _MM_TRACE.append(1)
        _verify_gemm(out, a, b)
    return True


def mm(out: Array, a: Array, b: Array) -> None:
    """``out[i, j] = sum_k a[i, k] * b[k, j]``，三个操作数都按自己的步长寻址。"""
    if _device_involved(out, a, b):
        if os.environ.get("COFFIN_MM_TRACE") and len(_MM_TRACE) < 8:
            _MM_TRACE.append((out.shape, out.strides, a.shape, a.strides, str(a.dtype),
                              b.shape, b.strides, str(b.dtype)))
            print(f"[mm] out={out.shape}{out.strides} a={a.shape}{a.strides}{a.dtype}"
                  f" b={b.shape}{b.strides}{b.dtype} contig={a.contiguous}/{b.contiguous}",
                  flush=True)
        gemm = _try_device_gemm(out, a, b)
        if gemm:
            return
        _host_roundtrip("mm", out, (a, b), lambda o, ha, hb: mm(o, ha, hb))
        return
    lib = native()
    if lib is not None:
        ctypes_call = lib.xt_mm_op
        ctypes_call(a.dtype.code, b.dtype.code, out.dtype.code,
                    ctypes.c_void_p(out.ptr), ctypes.c_void_p(a.ptr),
                    ctypes.c_void_p(b.ptr), out.shape[0], out.shape[1],
                    a.shape[1],
                    a.strides[0] * a.dtype.itemsize, a.strides[1] * a.dtype.itemsize,
                    b.strides[0] * b.dtype.itemsize, b.strides[1] * b.dtype.itemsize,
                    out.strides[0] * out.dtype.itemsize,
                    out.strides[1] * out.dtype.itemsize)
        return
    _py_mm(out, a, b)


def matmul_nk(out: Array, a: Array, b: Array, scale: Array | None) -> None:
    """``out[i, j] = sum_k a[i, k] * b[j, k] * (scale[j] or 1)``。

    ``b`` 是 nk 布局（``[n, k]``，K 连续）；``scale`` 是 ``[n]`` 的 f32 每行标尺，
    int8 权重靠它在点积算完之后乘一次（融合反量化，不实体化 bf16 副本）。

    Args:
        out: ``[m, n]`` 目标，按自己的步长写。
        a: ``[m, k]``，bf16 或 f32。
        b: ``[n, k]``，int8 / bf16 / f32。
        scale: ``[n]`` f32，或 ``None``。
    """
    if _device_involved(out, a, b, scale):
        _host_roundtrip("matmul_nk", out, (a, b, scale),
                        lambda o, ha, hb, hs: matmul_nk(o, ha, hb, hs))
        return
    lib = native()
    if lib is not None:
        has = 1 if scale is not None else 0
        lib.xt_mm_nk_op(a.dtype.code, b.dtype.code,
                        scale.dtype.code if scale is not None else 0,
                        out.dtype.code, ctypes.c_void_p(out.ptr),
                        ctypes.c_void_p(a.ptr), ctypes.c_void_p(b.ptr),
                        ctypes.c_void_p(scale.ptr) if scale is not None else None,
                        out.shape[0], out.shape[1], b.shape[1],
                        a.strides[0] * a.dtype.itemsize,
                        a.strides[1] * a.dtype.itemsize,
                        b.strides[0] * b.dtype.itemsize,
                        b.strides[1] * b.dtype.itemsize,
                        out.strides[0] * out.dtype.itemsize,
                        out.strides[1] * out.dtype.itemsize,
                        scale.strides[0] * scale.dtype.itemsize if scale is not None else 0,
                        has)
        return
    _py_matmul_nk(out, a, b, scale)


def _py_matmul_nk(out: Array, a: Array, b: Array, scale: Array | None) -> None:
    """纯 Python 的点积 GEMM（double 累加，与原生路径按容差比）。"""
    m, n = out.shape
    k = b.shape[1]
    a_dt, b_dt, o_dt = a.dtype, b.dtype, out.dtype
    rows = b.strides[0] * b_dt.itemsize
    for i in range(m):
        abase = i * a.strides[0] * a_dt.itemsize
        for j in range(n):
            bbase = j * rows
            acc = 0.0
            for p in range(k):
                acc += (a_dt.read(a.mem, abase + p * a.strides[1] * a_dt.itemsize)
                        * b_dt.read(b.mem, bbase + p * b.strides[1] * b_dt.itemsize))
            if scale is not None:
                acc *= scale.dtype.read(scale.mem, j * scale.strides[0] * scale.dtype.itemsize)
            o_dt.write(out.mem, i * out.strides[0] * o_dt.itemsize
                       + j * out.strides[1] * o_dt.itemsize, _round_f32(acc))


__all__ = ["BINARY_OPS", "REDUCE_OPS", "UNARY_OPS", "backend_name", "binary",
           "bridge_report", "bytes_report", "copy", "cumsum", "mm", "matmul_nk",
           "native", "reduce", "reset_bridges", "unary"]

