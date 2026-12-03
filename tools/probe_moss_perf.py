"""MOSS-Image 在卡上的性能分解：显存余量、装载、GEMM、注意力、逐元素、VAE、端到端。

Module: ``coffin/tools``。只 import ``cxrt`` / ``models.mossimage`` / numpy，
**不 import torch**：这条生成链本身就要 torch-free，探针也不许把它带进来。

每一节各自分配与释放，所以整份探针的显存峰值等于最大那一节。数字一律带单位打印，
方便和 ``docs/COREX-NO-TORCH.md`` §8.4 的历史值直接比。

Constraints:
    * 计时一律 ``device_sync`` 收口：默认流上不 sync 的话，测到的是发射时间而不是
      执行时间，DiT 这种发射密集的链会差出好几倍。
    * 要跑很多次的形状（GEMM / 注意力 / 逐元素）目的地预分配（``out=``），否则测到的
      带宽里混着池的档位分配行为，而那不是被测对象。
    * 逐算子归因那一节给每个算子前后各 sync 一次，因此**它的总和一定大于干净计时**；
      两节分开打印，不要拿归因之和当步时。
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable

import numpy as np

MODEL = Path('/data/home/2024240384035/coffin-work/models/MOSS-Image-SFT')


def _timeit(eng, fn: Callable[[], Any], iters: int = 20, warmup: int = 3) -> float:
    """跑 ``fn`` 若干次，返回单次秒数（含设备同步）。

    Args:
        eng: 算子面，用它 sync。
        fn: 无参闭包。
        iters: 计时次数。
        warmup: 预热次数；第一次发射常常带着指令缓存与池的冷启动。

    Returns:
        单次平均秒数。
    """
    for _ in range(warmup):
        fn()
    eng.sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    eng.sync()
    return (time.perf_counter() - t0) / iters


def _walk(obj: Any):
    """递归遍历嵌套字典/列表里的叶子。

    Args:
        obj: 字典 / 列表 / 叶子。

    Yields:
        叶子对象。
    """
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _walk(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk(v)
    else:
        yield obj


def _cfg(model: Path) -> dict:
    """读 DiT 的形状参数。

    Args:
        model: checkpoint 根目录。

    Returns:
        ``transformer/config.json`` 的内容。
    """
    return json.loads((model / 'transformer' / 'config.json').read_text())


def sec_boot(index: int) -> None:
    """分步打开运行时并打出每一步耗时。

    初始化卡住的时候（驱动或编译），整条 ``Eng(...)`` 只会安静地挂着；拆成四步之后
    日志里能看到停在哪一步。

    Args:
        index: 设备序号。
    """
    import cxrt

    t0 = time.perf_counter()
    rt = cxrt.open_runtime(index)
    print(f'[boot] open_runtime {time.perf_counter() - t0:.2f}s', flush=True)
    for name in ('build_norm', 'build_gemm', 'build_attn', 'build_moss'):
        t0 = time.perf_counter()
        getattr(rt, name)()
        print(f'[boot] {name} {time.perf_counter() - t0:.2f}s', flush=True)


def sec_mem(eng) -> None:
    """打印板卡名与显存余量。

    这条决定「文本塔 + DiT 能不能同时常驻」：分配器修好之后三块合计 24976 MiB，
    卡上要留出 1024² 的激活峰值 28800 MiB，余量不够就得退回逐请求装卸。

    Args:
        eng: 算子面。
    """
    free, total = eng.cudart.mem_info()
    print(f'[mem] {eng.cudart.device_name()} free={free / 2 ** 30:.2f} GiB '
          f'total={total / 2 ** 30:.2f} GiB', flush=True)


def sec_gemm(eng, cfg: dict, rows: tuple[int, ...]) -> None:
    """DiT 三种投影形状在各个 M 上的 GEMM 吞吐。

    CFG 批融合把 M 从 s 抬到 2s，值不值得做取决于这条曲线在 2s 处是不是抬头上扬。

    Args:
        eng: 算子面。
        cfg: DiT 配置。
        rows: 要扫的 M。
    """
    from cxrt import BF16

    d, f = int(cfg['dim']), int(cfg['ffn_dim'])
    shapes = (('proj', d, d), ('up', f, d), ('down', d, f))
    for m in rows:
        for tag, n, k in shapes:
            x = eng.zeros((m, k), BF16)
            w = eng.zeros((n, k), BF16)
            out = eng.zeros((m, n), BF16)
            sec = _timeit(eng, lambda: eng.gemm(x, w, out=out))
            tflops = 2.0 * m * n * k / sec / 1e12
            print(f'[gemm] M={m:5d} {tag:5s} [{m},{k}]x[{n},{k}] '
                  f'{sec * 1e3:8.3f} ms {tflops:6.2f} TFLOP/s', flush=True)
            del x, w, out
        eng.trim()


def sec_gemm_k(eng, cfg: dict, rows: tuple[int, ...]) -> None:
    """``ffn_down``（K=8192）在各个 K 上的吞吐，以及拆 K 累加的实测。

    库在大 K 上掉速：M=4124 时 K=8192 只有 20.1 TFLOP/s，K=3072 是 38.9。拆 K 不用拷
    贝任何一边（``lda`` / ``ldb`` 保持整块 K 的行距），所以这里把「单次 K=8192」「拆两段
    累加进 fp32 再窄化」「拆四段」都量一遍，拆不拆由数字定。

    Args:
        eng: 算子面。
        cfg: DiT 配置。
        rows: 要扫的 M。
    """
    from cxrt import BF16, F32

    d = int(cfg['dim'])
    for m in rows:
        for k in (2048, 3072, 4096, 6144, 8192):
            x = eng.zeros((m, k), BF16)
            w = eng.zeros((d, k), BF16)
            out = eng.zeros((m, d), BF16)
            sec = _timeit(eng, lambda: eng.gemm(x, w, out=out))
            print(f'[gemmk] M={m:5d} K={k:5d} single bf16-out {sec * 1e3:8.3f} ms '
                  f'{2.0 * m * d * k / sec / 1e12:6.2f} TFLOP/s', flush=True)
            del x, w, out
        x = eng.zeros((m, 8192), BF16)
        w = eng.zeros((d, 8192), BF16)
        acc = eng.zeros((m, d), F32)
        out = eng.zeros((m, d), BF16)
        for parts in (2, 4):
            def split(parts: int = parts) -> None:
                eng.gemm_ops.bf16_nk_split(x, w, acc, parts=parts)
                eng.moss.cast(acc, BF16, out=out)

            sec = _timeit(eng, split)
            print(f'[gemmk] M={m:5d} K= 8192 split{parts}+cast    {sec * 1e3:8.3f} ms '
                  f'{2.0 * m * d * 8192 / sec / 1e12:6.2f} TFLOP/s', flush=True)
        # 每段各写各的目的地，再逐元素相加：fp32 累加那条路（beta=1）在这张卡上慢，
        # 所以把「相加」交给 moss.res，两种精度各量一遍。
        sec = _timeit(eng, lambda: eng.gemm(x, w, out=acc, f32_out=True))
        print(f'[gemmk] M={m:5d} K= 8192 single f32-out  {sec * 1e3:8.3f} ms '
              f'{2.0 * m * d * 8192 / sec / 1e12:6.2f} TFLOP/s', flush=True)
        p0 = eng.zeros((m, d), F32)
        p1 = eng.zeros((m, d), F32)

        def parts_f32() -> None:
            eng.gemm_ops.bf16_nk_part(x, w, p0, index=0, parts=2)
            eng.gemm_ops.bf16_nk_part(x, w, p1, index=1, parts=2)
            eng.moss.res(p0, p1)
            eng.moss.cast(p0, BF16, out=out)

        sec = _timeit(eng, parts_f32)
        print(f'[gemmk] M={m:5d} K= 8192 2xf32+res+cast {sec * 1e3:8.3f} ms '
              f'{2.0 * m * d * 8192 / sec / 1e12:6.2f} TFLOP/s', flush=True)
        del p0, p1
        b0 = eng.zeros((m, d), BF16)
        b1 = eng.zeros((m, d), BF16)

        def parts_bf16() -> None:
            eng.gemm_ops.bf16_nk_part(x, w, b0, index=0, parts=2)
            eng.gemm_ops.bf16_nk_part(x, w, b1, index=1, parts=2)
            eng.moss.res(b0, b1)

        sec = _timeit(eng, parts_bf16)
        print(f'[gemmk] M={m:5d} K= 8192 2xbf16+res      {sec * 1e3:8.3f} ms '
              f'{2.0 * m * d * 8192 / sec / 1e12:6.2f} TFLOP/s', flush=True)
        del x, w, acc, out, b0, b1
        eng.trim()


def sec_gemm_i8(eng, cfg: dict, rows: tuple[int, ...]) -> None:
    """DiT 的三种投影形状上 int8 的吞吐。

    §8.8.6 那条「int8 在这条链路上最多与 bf16 打平」的依据是库的 int8 上限 39.5 TOPS；
    这里把它放到 DiT 的真实形状上量一遍，让那条结论从推出来的变成测出来的。

    Args:
        eng: 算子面。
        cfg: DiT 配置。
        rows: 要扫的 M（int8 要求 4 的倍数）。
    """
    from cxrt import I8, I32

    d, f = int(cfg['dim']), int(cfg['ffn_dim'])
    shapes = (('proj', d, d), ('up', f, d), ('down', d, f))
    rng = np.random.default_rng(7)
    for m in rows:
        for tag, n, k in shapes:
            x = eng.to_dev(rng.integers(-8, 8, size=(m, k), dtype=np.int8), I8)
            w = eng.to_dev(rng.integers(-8, 8, size=(n, k), dtype=np.int8), I8)
            out = eng.empty((m, n), I32)
            sec = _timeit(eng, lambda: eng.gemm_ops.i8_nk(x, w, out), iters=10)
            print(f'[gemmi8] M={m:5d} {tag:5s} [{m},{k}]x[{n},{k}] '
                  f'{sec * 1e3:8.3f} ms {2.0 * m * n * k / sec / 1e12:6.2f} TOPS', flush=True)
            del x, w, out
        eng.trim()


def sec_attn(eng, cfg: dict, rows: tuple[int, ...]) -> None:
    """flash attention 在各个序列长度上的耗时。

    Args:
        eng: 算子面。
        cfg: DiT 配置。
        rows: 要扫的序列长度。
    """
    from cxrt import BF16

    h = int(cfg['num_heads'])
    for s in rows:
        q = eng.zeros((1, s, h, 128), BF16)
        k = eng.zeros((1, s, h, 128), BF16)
        v = eng.zeros((1, s, h, 128), BF16)
        out = eng.zeros((1, s, h, 128), BF16)
        sec = _timeit(eng, lambda: eng.attn.flash_attn_bf16(q, k, v, out=out), iters=10)
        tflops = 4.0 * s * s * h * 128 / sec / 1e12
        print(f'[attn] s={s:5d} h={h} {sec * 1e3:8.3f} ms {tflops:6.2f} TFLOP/s', flush=True)
        del q, k, v, out
        eng.trim()


def sec_ops(eng, cfg: dict, rows: int) -> None:
    """一个 DiT 块里除 GEMM / 注意力之外的算子耗时。

    Args:
        eng: 算子面。
        cfg: DiT 配置。
        rows: 行数（序列长度）。
    """
    from cxrt import BF16, F32

    d, f, h = int(cfg['dim']), int(cfg['ffn_dim']), int(cfg['num_heads'])
    hd = d // h
    x = eng.zeros((rows, d), BF16)
    gain = eng.zeros((d,), BF16)
    one = eng.zeros((1, d), BF16)
    out = eng.zeros((rows, d), BF16)
    q = eng.zeros((rows, h, hd), BF16)
    k = eng.zeros((rows, h, hd), BF16)
    qr = eng.zeros((rows, h, hd), BF16)
    kr = eng.zeros((rows, h, hd), BF16)
    cos = eng.zeros((rows, hd), F32)
    sin = eng.zeros((rows, hd), F32)
    hid = eng.zeros((rows, f), BF16)
    gate = eng.zeros((rows, f), BF16)
    act = eng.zeros((rows, f), BF16)
    cases = (
        ('rms', lambda: eng.rms(x, gain, out=out)),
        ('modulate', lambda: eng.moss.modulate(x, one, one, out=out)),
        ('res', lambda: eng.moss.res(x, out, one)),
        ('rope', lambda: eng.attn.rope_apply(q, k, cos, sin, qr, kr, rotary_dim=hd)),
        ('situ', lambda: eng.moss.situ(hid, gate, out=act)),
        ('cast', lambda: eng.moss.cast(x, BF16, out=out)),
        ('bias', lambda: eng.bias(out, gain)),
    )
    for tag, fn in cases:
        sec = _timeit(eng, fn)
        print(f'[ops] rows={rows} {tag:9s} {sec * 1e6:9.1f} us', flush=True)


def _read_all(folder: Path) -> tuple[int, float]:
    """把一个目录下的全部 safetensors 顺序读一遍。

    Args:
        folder: 权重目录。

    Returns:
        ``(字节数, 秒数)``。
    """
    total = 0
    t0 = time.perf_counter()
    for path in sorted(folder.glob('*.safetensors')):
        with open(path, 'rb') as fh:
            while True:
                block = fh.read(1 << 24)
                if not block:
                    break
                total += len(block)
    return total, time.perf_counter() - t0


def sec_load(eng, model: Path) -> None:
    """DiT 装载的三个成分：读盘、pinned 分配、H2D。

    现状每张量新分配一块 pinned（``Array.copy_from``），所以先量出「每张量新分配」与
    「复用一块」两条 H2D 的差，那才是装载 7.5 s 的可回收部分。

    Args:
        eng: 算子面。
        model: checkpoint 根目录。
    """
    from cxrt import BF16
    from models.mossimage.dit import Dit

    nbytes, sec = _read_all(model / 'transformer')
    print(f'[load] read transformer shards {nbytes / 2 ** 30:.2f} GiB in {sec:.2f}s '
          f'({nbytes / sec / 2 ** 30:.2f} GiB/s)', flush=True)

    chunk = 64 << 20
    dst = eng.empty((chunk // 2,), BF16)

    def fresh_pinned() -> None:
        """现状的写法：每次拷都新分配一块 pinned 再还回去。"""
        host_ptr = eng.cudart.malloc_host(chunk)
        eng.cudart.copy_h2d(dst.ptr, host_ptr, chunk)
        eng.cudart.free_host(host_ptr)

    fresh = _timeit(eng, fresh_pinned, iters=10, warmup=2)
    print(f'[load] h2d 64MiB fresh-pinned  {fresh * 1e3:8.2f} ms '
          f'({chunk / fresh / 2 ** 30:.2f} GiB/s)', flush=True)
    host = eng.cudart.malloc_host(chunk)
    reuse = _timeit(eng, lambda: eng.cudart.copy_h2d(dst.ptr, host, chunk), iters=10, warmup=2)
    print(f'[load] h2d 64MiB reused-pinned {reuse * 1e3:8.2f} ms '
          f'({chunk / reuse / 2 ** 30:.2f} GiB/s)', flush=True)
    page = np.zeros(chunk // 4, dtype=np.float32)
    pageable = _timeit(eng, lambda: eng.cudart.copy_h2d(dst.ptr, page.ctypes.data, chunk),
                       iters=10, warmup=2)
    print(f'[load] h2d 64MiB pageable     {pageable * 1e3:8.2f} ms '
          f'({chunk / pageable / 2 ** 30:.2f} GiB/s)', flush=True)
    eng.cudart.free_host(host)
    del dst, page
    eng.trim()

    for rnd in range(2):
        t0 = time.perf_counter()
        dit = Dit(eng, model / 'transformer', verbose=False)
        dt = time.perf_counter() - t0
        size = sum(a.nbytes for a in _walk(dit.W) if hasattr(a, 'nbytes'))
        print(f'[load] dit round{rnd} {dt:.2f}s {size / 2 ** 30:.2f} GiB '
              f'({size / dt / 2 ** 30:.2f} GiB/s)', flush=True)
        del dit
        gc.collect()
        eng.trim()


class _Attrib:
    """给算子面套一层逐算子计时。

    Attributes:
        eng: 算子面。
        sec: 标签到累计秒数。
        calls: 标签到调用次数。
    """

    def __init__(self, eng) -> None:
        self.eng = eng
        self.sec: dict[str, float] = {}
        self.calls: dict[str, int] = {}

    def wrap(self, obj: Any, name: str, label: str) -> None:
        """把 ``obj.name`` 换成带同步计时的版本。

        Args:
            obj: 持有方法的对象。
            name: 方法名。
            label: 归因用的标签。
        """
        orig = getattr(obj, name)

        def timed(*args, **kwargs):
            self.eng.sync()
            t0 = time.perf_counter()
            out = orig(*args, **kwargs)
            self.eng.sync()
            self.sec[label] = self.sec.get(label, 0.0) + (time.perf_counter() - t0)
            self.calls[label] = self.calls.get(label, 0) + 1
            return out

        setattr(obj, name, timed)

    def report(self, total: float) -> None:
        """按耗时降序打印归因。

        Args:
            total: 这一步的墙钟秒数。
        """
        for label, sec in sorted(self.sec.items(), key=lambda kv: -kv[1]):
            print(f'  [attr] {label:10s} {sec * 1e3:8.1f} ms {self.calls[label]:5d} calls '
                  f'{100.0 * sec / max(total, 1e-9):5.1f}%', flush=True)


def sec_dit(eng, model: Path, sizes: tuple[int, ...], ctx_len: int) -> None:
    """DiT 单步前向的干净计时与逐算子归因。

    Args:
        eng: 算子面。
        model: checkpoint 根目录。
        sizes: latent 边长（32 → 512 图，64 → 1024 图）。
        ctx_len: 假条件的文本 token 数。
    """
    from cxrt import BF16
    from models.mossimage.dit import Dit
    from models.mossimage.rt import to_bf16

    t0 = time.perf_counter()
    dit = Dit(eng, model / 'transformer', verbose=False)
    print(f'[dit] loaded {time.perf_counter() - t0:.1f}s', flush=True)
    rng = np.random.default_rng(7)
    ctx = eng.to_dev(to_bf16(rng.standard_normal((ctx_len, 4096)) * 2.0), BF16)
    for size in sizes:
        lat = rng.standard_normal((1, 128, size, size), dtype=np.float32)
        dit.forward(lat, 1.0, ctx)
        eng.sync()
        t0 = time.perf_counter()
        dit.forward(lat, 1.0, ctx)
        eng.sync()
        clean = time.perf_counter() - t0
        print(f'[dit] size={size} s={size * size + ctx_len} clean fwd {clean * 1e3:.1f} ms',
              flush=True)
        probe = _Attrib(eng)
        probe.wrap(eng, 'gemm', 'gemm')
        probe.wrap(eng, 'rms', 'rms')
        probe.wrap(eng, 'bias', 'bias')
        probe.wrap(eng, 'to_dev', 'h2d')
        probe.wrap(eng.moss, 'modulate', 'modulate')
        probe.wrap(eng.moss, 'res', 'res')
        probe.wrap(eng.moss, 'situ', 'situ')
        probe.wrap(eng.moss, 'cast', 'cast')
        probe.wrap(eng.attn, 'rope_apply', 'rope')
        probe.wrap(eng.attn, 'flash_attn_bf16', 'flash_attn')
        t0 = time.perf_counter()
        dit.forward(lat, 1.0, ctx)
        eng.sync()
        total = time.perf_counter() - t0
        print(f'[dit] size={size} instrumented fwd {total * 1e3:.1f} ms', flush=True)
        probe.report(total)
        for obj, name in ((eng, 'gemm'), (eng, 'rms'), (eng, 'bias'), (eng, 'to_dev'),
                          (eng.moss, 'modulate'), (eng.moss, 'res'), (eng.moss, 'situ'),
                          (eng.moss, 'cast'), (eng.attn, 'rope_apply'),
                          (eng.attn, 'flash_attn_bf16')):
            if hasattr(obj, '__dict__') and name in obj.__dict__:
                delattr(obj, name)
    del dit, ctx
    gc.collect()
    eng.trim()


def sec_vae(eng, model: Path, sizes: tuple[int, ...]) -> None:
    """VAE 解码逐段耗时（verbose 打的是累计值）。

    Args:
        eng: 算子面。
        model: checkpoint 根目录。
        sizes: 图像边长（512 / 1024）。
    """
    from models.mossimage.vae import Vae

    vae = Vae(eng, model / 'vae', verbose=False)
    rng = np.random.default_rng(7)
    for size in sizes:
        lat = rng.standard_normal((1, 128, size // 16, size // 16), dtype=np.float32)
        z = vae.unpatch(vae.denorm(lat))
        t0 = time.perf_counter()
        vae.decode(z, verbose=True)
        eng.sync()
        print(f'[vae] size={size} decode {time.perf_counter() - t0:.2f}s', flush=True)
    del vae
    gc.collect()
    eng.trim()


def _report(tag: str, ref: np.ndarray, got: np.ndarray) -> None:
    """打两边的最大绝对差与相对差（按 ``ref`` 的量级归一）。

    Args:
        tag: 这一对是什么。
        ref: 旧路径的结果。
        got: 新路径的结果。
    """
    a = np.asarray(ref, dtype=np.float64)
    b = np.asarray(got, dtype=np.float64)
    diff = float(np.abs(a - b).max())
    scale = float(np.abs(a).max()) or 1.0
    print(f'[verify] {tag}: max_abs={diff:.3e} rel={diff / scale:.3e} '
          f'ref_absmax={scale:.3e} ref_std={float(a.std()):.3e}', flush=True)


def sec_digest(eng, model: Path) -> None:
    """固定输入下 DiT / VAE 输出的摘要，给「改动前后是否逐位相同」当判据。

    基线树与工作树在同一个作业里各跑一遍，两边的 sha 必须一致：补行只该动那些永远
    不读的尾行，真实行的数值得逐位不变。数值对拍（:func:`sec_verify`）比的是同一棵树
    里的新旧两条路径，比不出「这次改动有没有动到结果」。

    Args:
        eng: 算子面。
        model: checkpoint 根目录。
    """
    import hashlib

    from cxrt import BF16
    from models.mossimage.dit import Dit
    from models.mossimage.vae import Vae

    def line(tag: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        print(f'[digest] {tag:15s} sum={float(a.sum()):14.6f} absmax={float(np.abs(a).max()):9.6f} '
              f'std={float(a.std()):9.6f} sha={hashlib.sha1(a.tobytes()).hexdigest()[:16]}',
              flush=True)

    rng = np.random.default_rng(11)
    dit = Dit(eng, model / 'transformer', verbose=False)
    latent = rng.standard_normal((1, 128, 32, 32), dtype=np.float32)
    ctx = eng.to_dev(rng.standard_normal((35, 4096), dtype=np.float32), BF16)
    nctx = eng.to_dev(rng.standard_normal((28, 4096), dtype=np.float32), BF16)
    line('dit cond', dit.forward(latent, 0.5, ctx))
    line('dit uncond', dit.forward(latent, 0.5, nctx, skip_layers=(22,)))
    both = dit.forward_cfg(latent, 0.5, ctx, nctx, skip_layers=(22,))
    line('dit cfg cond', both[0])
    line('dit cfg uncond', both[1])
    # 1024² 那一档单支也要摘一个：ffn_down 的 fp32 目的地只在 M >= 3500 时才走，
    # 512² 的摘要照不到那条路。
    big = rng.standard_normal((1, 128, 64, 64), dtype=np.float32)
    line('dit cond 1024', dit.forward(big, 0.5, ctx))
    del big
    del dit, ctx, nctx
    gc.collect()
    eng.trim()

    vae = Vae(eng, model / 'vae', verbose=False)
    line('vae 512', vae.decode(vae.unpatch(vae.denorm(latent))))
    del vae
    gc.collect()
    eng.trim()


def sec_solver(eng, model: Path, size: int = 512) -> None:
    """采样器对照：Euler 与二阶多步的各个步数，量它们与 56 步参考的差距。

    步数是采样时间里最大的一根杠杆（28 步 → 14 步等于采样直接快一倍），但步数不能白减。
    这里用「二阶多步 56 步」当参考——它比 Euler 28 更接近真解——量每个配置的 latent /
    图像 cos 与 PSNR，并把 PNG 存下来给人眼看。

    Args:
        eng: 算子面。
        model: checkpoint 根目录。
        size: 图像边长。
    """
    from PIL import Image

    from models.mossimage.pipeline import Pipeline

    def cos(a: np.ndarray, b: np.ndarray) -> float:
        x = a.astype(np.float64).ravel()
        y = b.astype(np.float64).ravel()
        return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))

    pipe = Pipeline(eng, model, keep=('text', 'dit', 'vae'), verbose=False)
    ctx, nctx = pipe.encode('a photo of a corgi puppy on a sandy beach at sunset')
    cases = (('euler', 28), ('euler', 14), ('multistep2', 10), ('multistep2', 12),
             ('multistep2', 14), ('multistep2', 16), ('multistep2', 20),
             ('multistep2', 28), ('multistep2', 56))
    got: list[tuple[str, int, float, np.ndarray, np.ndarray]] = []
    for solver, steps in cases:
        t0 = time.perf_counter()
        lat = pipe.sample(ctx, nctx, height=size, width=size, steps=steps, guidance=3.0,
                          seed=7, keep_loaded=True, solver=solver)
        sec = time.perf_counter() - t0
        img = pipe.decode(lat, keep_loaded=True)
        got.append((solver, steps, sec, lat, img))
        print(f'[solver] {solver:11s} steps={steps:3d} sample {sec:6.2f}s '
              f'latent_std={float(lat.std()):.4f}', flush=True)
    ref_lat, ref_img = got[-1][3], got[-1][4]
    for solver, steps, sec, lat, img in got:
        mse = float(((img - ref_img) ** 2).mean())
        psnr = float(10.0 * np.log10(4.0 / mse)) if mse > 0 else float('inf')
        px = np.clip(img.transpose(1, 2, 0) * 127.5 + 127.5, 0, 255).astype(np.uint8)
        name = f'solver_{solver}_{steps}.png'
        Image.fromarray(px).save(name)
        print(f'[solver] {solver:11s} steps={steps:3d} vs ms2-56: '
              f'latent_cos={cos(lat, ref_lat):.6f} img_cos={cos(img, ref_img):.6f} '
              f'psnr={psnr:6.2f} dB -> {name}', flush=True)
    pipe.close()


def sec_verify(eng, model: Path) -> None:
    """数值对拍：改过算术的两处各自与旧路径比一遍。

    im2col 卷积（GEMM 的求和顺序与直卷积不同）与 CFG 批融合（两支拼成一条序列）都改了
    算术，所以出图之前先把它们和旧路径逐元素比一遍：差值应该是浮点重排的量级，而不是
    结构性错误（那种会差出几个数量级）。

    Args:
        eng: 算子面。
        model: checkpoint 根目录。
    """
    from cxrt import BF16
    from models.mossimage.dit import Dit
    from models.mossimage.vae import Vae

    rng = np.random.default_rng(11)

    vae = Vae(eng, model / 'vae', verbose=False)
    lat = rng.standard_normal((1, 128, 32, 32), dtype=np.float32)
    z = vae.unpatch(vae.denorm(lat))
    direct = Vae._conv

    def _direct(self, x, wb, ks):
        """旧路径：逐输出点的直卷积。"""
        return self.eng.moss.conv2d(x, wb[0], wb[1], ks=ks, pad=ks // 2)

    try:
        Vae._conv = _direct
        ref = vae.decode(z)
    finally:
        Vae._conv = direct
    got = vae.decode(z)
    _report('vae im2col vs direct (512x512x3)', ref, got)
    del vae
    gc.collect()
    eng.trim()

    dit = Dit(eng, model / 'transformer', verbose=False)
    latent = rng.standard_normal((1, 128, 32, 32), dtype=np.float32)
    ctx = eng.to_dev(rng.standard_normal((35, 4096), dtype=np.float32), BF16)
    nctx = eng.to_dev(rng.standard_normal((28, 4096), dtype=np.float32), BF16)
    cond_ref = dit.forward(latent, 0.5, ctx)
    unc_ref = dit.forward(latent, 0.5, nctx, skip_layers=(22,))
    cond_got, unc_got = dit.forward_cfg(latent, 0.5, ctx, nctx, skip_layers=(22,))
    _report('dit cond (cfg_batch vs single)', cond_ref, cond_got)
    _report('dit uncond (cfg_batch vs single)', unc_ref, unc_got)
    del dit, ctx, nctx
    gc.collect()
    eng.trim()


def sec_e2e(eng, model: Path, sizes: tuple[int, ...], steps: int,
             keep: tuple[str, ...] = (), rounds: int = 2) -> None:
    """端到端三段耗时：编码（含文本塔装载）、采样（含 DiT 装载）、解码（含 VAE 装载）。

    每个尺寸出两轮：``keep=()`` 时两轮都带装卸（服务现在的默认行为），``keep`` 里有
    ``dit`` / ``vae`` 时第二轮就是纯计算。编码也跑两次，第二次换一个 prompt，量的是
    「文本塔已在卡上、只做前向」那一档。

    Args:
        eng: 算子面。
        model: checkpoint 根目录。
        sizes: 图像边长。
        steps: 采样步数（探针用少量步数，只看每步与装载的比例）。
        keep: 常驻哪几块，取 ``text`` / ``dit`` / ``vae`` 的子集。
        rounds: 跑几轮。第一轮带装载（冷），之后是常驻态（热）。
    """
    from models.mossimage.pipeline import Pipeline

    tag = 'all' if keep else 'swap'
    pipe = Pipeline(eng, model, keep=keep, verbose=False)
    prompts = ('a photo of a corgi puppy on a sandy beach at sunset',
               'a red sports car on a mountain road at dawn')
    for rnd, prompt in enumerate(prompts[:max(1, rounds)]):
        t0 = time.perf_counter()
        ctx, nctx = pipe.encode(prompt)
        enc = time.perf_counter() - t0
        print(f'[e2e] keep={tag} encode round{rnd} {enc:.2f}s', flush=True)
        for size in sizes:
            for img in range(2):
                t0 = time.perf_counter()
                lat = pipe.sample(ctx, nctx, height=size, width=size, steps=steps,
                                 guidance=3.0, seed=7, keep_loaded=True)
                smp = time.perf_counter() - t0
                t0 = time.perf_counter()
                pipe.decode(lat, keep_loaded=True)
                dec = time.perf_counter() - t0
                print(f'[e2e] keep={tag} enc_round{rnd} size={size} steps={steps} img{img} '
                      f'sample {smp:.2f}s decode {dec:.2f}s total {smp + dec:.2f}s', flush=True)
                if 'dit' not in keep:
                    pipe.drop('dit')
                if 'vae' not in keep:
                    pipe.drop('vae')
        del ctx, nctx
        if 'text' not in keep:
            pipe.drop('text')
    pipe.close()


def main(argv: list[str] | None = None) -> int:
    """按需跑其中几节。

    Args:
        argv: 命令行参数。

    Returns:
        进程退出码。
    """
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default=str(MODEL))
    ap.add_argument('--device', type=int, default=0)
    ap.add_argument('--only', default='mem,gemm,gemmk,gemmi8,attn,ops,load,dit,vae,verify,e2e')
    ap.add_argument('--rows', default='1052,2104,4124,8248')
    ap.add_argument('--sizes', default='32,64')
    ap.add_argument('--img-sizes', default='512,1024')
    ap.add_argument('--steps', type=int, default=4)
    ap.add_argument('--rounds', type=int, default=2,
                    help='端到端跑几轮（第一轮带装载，之后常驻）')
    ap.add_argument('--ctx-len', type=int, default=35)
    ap.add_argument('--keep', default='swap', choices=('swap', 'all'),
                    help='端到端那一节的常驻策略')
    args = ap.parse_args(argv)

    from models.mossimage.rt import Eng

    model = Path(args.model)
    only = set(filter(None, args.only.split(',')))
    rows = tuple(int(x) for x in args.rows.split(',') if x)
    sizes = tuple(int(x) for x in args.sizes.split(',') if x)
    img = tuple(int(x) for x in args.img_sizes.split(',') if x)

    if 'boot' in only:
        sec_boot(args.device)
    eng = Eng(args.device)
    cfg = _cfg(model)
    print(f'[cfg] dim={cfg["dim"]} ffn={cfg["ffn_dim"]} heads={cfg["num_heads"]} '
          f'layers={cfg["num_layers"]} text_dim={cfg["text_dim"]}', flush=True)
    sec_mem(eng)
    # 每一节各自兜住异常：一节炸了（多半是显存或某个形状没覆盖到）不该让后面几节的数
    # 跟着丢——上一次就是 VAE 挂在 256x256 的转置上，端到端那一节整个没跑。
    sections = (
        ('gemm', lambda: sec_gemm(eng, cfg, rows)),
        ('gemmk', lambda: sec_gemm_k(eng, cfg, rows)),
        ('gemmi8', lambda: sec_gemm_i8(eng, cfg, rows)),
        ('attn', lambda: sec_attn(eng, cfg, rows)),
        ('ops', lambda: sec_ops(eng, cfg, rows[0])),
        ('load', lambda: sec_load(eng, model)),
        ('dit', lambda: sec_dit(eng, model, sizes, args.ctx_len)),
        ('vae', lambda: sec_vae(eng, model, img)),
        ('verify', lambda: sec_verify(eng, model)),
        ('digest', lambda: sec_digest(eng, model)),
        ('solver', lambda: sec_solver(eng, model)),
        ('e2e', lambda: sec_e2e(eng, model, img, args.steps,
                                keep=('text', 'dit', 'vae') if args.keep == 'all' else (),
                                rounds=args.rounds)),
    )
    failed: list[str] = []
    for name, run in sections:
        if name not in only:
            continue
        try:
            run()
        except Exception as exc:                                # noqa: BLE001 - 探针要活下来
            failed.append(name)
            print(f'[{name}] FAILED {type(exc).__name__}: {exc}', flush=True)
            traceback.print_exc()
            gc.collect()
            eng.trim()
    sec_mem(eng)
    if failed:
        print(f'[probe] failed sections: {", ".join(failed)}', flush=True)
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
