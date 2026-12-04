"""Qwen4-35B-A3B 的四卡 TP 驱动：专家栈沿 intermediate 切四路，稠密层复制。

为什么是「专家栈 TP + 稠密复制」而不是把注意力也切了：35 B 参数里 32 B 是 256 个路由
专家，**装得下与否只由专家栈决定**；稠密部分（QSA/GDN 投影、共享专家、embed、lm_head）
只有 1 B 出头，复制四份一共 1 GiB/卡。而切稠密会撞上 QSA 的稀疏索引器：每个 QSA 层
的「本步可见集」必须各 rank 一致，四个 rank 各按自己那几个头去选就会选出四份不同的
可见集，稀疏核的语义立刻不成立——要切必须把索引器整段复制，那时省下的带宽还不够付它。

切法：``gate_up_proj`` ``[E, 2*I, H]`` 在 gate 与 up 两半的**同位置**各切 ``I/4`` 列再
拼回来，``down_proj`` ``[E, H, I]`` 切 K 轴。每层在 MoE 之后 all_reduce 一次路由专家
的输出；共享专家是复制的，不能进归约，否则会被放大 4 倍——``SparseMoeBlock`` 已经
把归约点放在这个位置上。

归约两条路：decode 的 ``rows=1`` 走共享内存板（``parallel.ShmAllReduce``，那个类固定
按 2560 宽寻址，所以把 2048 宽的激活补零到 2560 再用，不另造一份实现）；prefill 行多，
板每轮要搬 ``rows*2560*4``，直接走 gloo。

用法：四个进程各绑一张卡，环境变量给 ``RANK`` / ``WORLD`` / ``MODEL_DIR`` / ``INIT_FILE``
/ ``COMBINE_BOARD``。rank 0 负责先建板文件再 barrier。

Module: ``coffin/tools``。不是库，只给沙箱里的对照作业用。
"""

from __future__ import annotations

import json
import os
import sys
import time

import torch
import torch.distributed as dist

#: ``parallel.ShmAllReduce`` 的固定宽度；我们按它补零复用那条实现。
BOARD_HIDDEN = 2560


def combine_factory(world: int, hidden: int, dtype: torch.dtype, board) -> callable:
    """造一个 ``(x) -> all_reduce(SUM)(x)`` 的归约函数。

    载荷是 ``[rows, H]`` 的激活。两条路按行数分：``rows == 1``（decode）走共享内存
    板——主机把 8 KB 写进自己那一格、自旋等计数、读四格求和，实测 0.61 ms/次，比
    设备侧集合通信的 0.94 ms 还快（那个数已经是 Corex CCL 在这四张卡上的地板）；
    ``rows > 1``（prefill）走设备侧集合通信——板在这条路上每轮要在主存里搬
    ``rows*2560*4`` 字节，行数一大就比卡上归约慢一个量级。

    Args:
        world: 进程数。
        hidden: 激活宽度。
        dtype: 回给模型的 dtype。
        board: 已打开的 :class:`~models.qwen4exp.parallel.ShmAllReduce`，``None``
            表示 ``rows == 1`` 也走集合通信。

    Returns:
        闭包；内部按行数缓存缓冲，避免每层重新分配。
    """
    if os.environ.get("TP_NOOP_COMBINE", "").strip() == "1":
        # 只量计算、跳过归约的对照：数值是错的（少了另外三个 rank 的贡献）。
        def _noop(x: torch.Tensor) -> torch.Tensor:
            return x

        _noop.stats = {"ms": 0.0, "calls": 0}
        return _noop

    device_reduce = os.environ.get("COMBINE_BACKEND", "shm").strip() == "nccl"
    state: dict[str, object] = {"buf": None, "out": None, "cpu": None}

    def combine(x: torch.Tensor) -> torch.Tensor:
        t0 = time.perf_counter()
        rows = int(x.shape[0])
        if board is not None and rows == 1:
            buf = state["buf"]
            if buf is None:
                buf = state["buf"] = torch.zeros((1, BOARD_HIDDEN), dtype=torch.float32,
                                                 pin_memory=True)
                state["out"] = torch.empty((1, BOARD_HIDDEN), dtype=torch.float32,
                                           pin_memory=True)
            buf[0, :hidden].copy_(x.detach().reshape(-1)[:hidden])
            board(buf, state["out"])
            res = state["out"][:, :hidden].to(dtype=dtype, device=x.device).reshape(x.shape)
        elif device_reduce:
            # 卡上集合通信：整条路没有 D2H/H2D，fp32 归约是为了和 CPU 路径同精度。
            y = x.detach().float()
            dist.all_reduce(y)
            res = y.to(dtype=dtype).reshape(x.shape)
        else:
            cpu = state["cpu"]
            if cpu is None or cpu.shape[0] < rows:
                cpu = state["cpu"] = torch.empty((rows, hidden), dtype=torch.float32,
                                                 pin_memory=True)
            view = cpu[:rows]
            view.copy_(x.detach().reshape(rows, hidden).float())
            dist.all_reduce(view)
            res = view.to(dtype=dtype, device=x.device).reshape(x.shape)
        combine.stats["ms"] += (time.perf_counter() - t0) * 1000
        combine.stats["calls"] += 1
        if os.environ.get("TP_COMBINE_MEAN", "").strip() == "1":
            # 只给对照用：四个 rank 各算完整专家时，求平均才等于单卡那一路。
            res = (res.float() / world).to(dtype)
        return res

    combine.stats = {"ms": 0.0, "calls": 0}
    return combine


def main() -> int:
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD", "4"))
    model_dir = os.environ.get("MODEL_DIR", os.path.expanduser("~/models/Qwen4-35B-A3B"))
    init_file = os.environ.get("INIT_FILE", "/tmp/q4tp4_init")
    board_prefix = os.environ.get("COMBINE_BOARD", "/tmp/q4tp4_board")
    max_seq = int(os.environ.get("MAX_SEQ", "2048"))
    n_prompt = int(os.environ.get("NPROMPT", "512"))
    n_new = int(os.environ.get("NDEC", "32"))
    chunk = int(os.environ.get("CHUNK", "512"))
    layers = int(os.environ.get("LAYERS", "0")) or None

    backend = os.environ.get("COMBINE_BACKEND", "shm").strip()
    dist.init_process_group("nccl" if backend == "nccl" else "gloo",
                            init_method=f"file://{init_file}",
                            rank=rank, world_size=world)
    torch.cuda.set_device(0)

    sys.path.insert(0, os.environ.get("ENGINE", os.path.expanduser("~/coffin-work/base/coffin")))
    from models.qwen4exp.config import TextConfig
    from models.qwen4exp.weights import load_host_ngram_table, read_config
    from models.qwen4exp.engine import Qwen4Engine
    from models.qwen4exp.parallel import ShmAllReduce, board_path, prepare_shm_boards

    raw = read_config(model_dir)
    cfg = TextConfig.from_dict(raw.get("text_config", raw))
    if layers:
        cfg.num_hidden_layers = layers
        cfg.layer_types = list(cfg.layer_types)[:layers]
        cfg.mtp_num_hidden_layers = 0
    hidden = int(cfg.hidden_size)
    inter = int(cfg.moe_intermediate_size)
    span = None if os.environ.get("TP_FULL", "").strip() == "1" else \
        (rank * inter // world, (rank + 1) * inter // world)

    board = None
    if board_prefix:
        if rank == 0:
            prepare_shm_boards(board_prefix, world, [1])
        dist.barrier()
        board = ShmAllReduce(board_path(board_prefix, 1), rank, world, rows=1)

    table = load_host_ngram_table(model_dir, cfg, device="cuda:0") if cfg.ple_layer_ids else None
    ple_tables = {cfg.ple_layer_ids[0] - 1: table} if table is not None else None

    t0 = time.time()
    comb = combine_factory(world, hidden, torch.bfloat16, board)
    eng = Qwen4Engine(model_dir, max_seq=max_seq, quant=True,
                      expert_span=span, ple_tables=ple_tables, max_layers=layers,
                      combine=comb)
    load_s = time.time() - t0
    report = dict(eng.load_report or {})
    report.update({"rank": rank, "span": list(span) if span else "full", "load_s": round(load_s, 1),
                   "vram_gib": round(torch.cuda.memory_allocated() / 2**30, 2)})
    print(f"[rank{rank}] {json.dumps(report, ensure_ascii=False)}", flush=True)

    toks = [(1000 + i * 7) % 200000 for i in range(n_prompt)]
    dist.barrier()
    t0 = time.time()
    eng.reset()
    logits = eng.prefill(toks, chunk=chunk)
    torch.cuda.synchronize()
    dist.barrier()
    pre = time.time() - t0
    if rank == 0:
        print(f"[tp4] prefill {n_prompt} tok in {pre*1000:.0f} ms -> "
              f"{n_prompt/pre:.1f} tok/s; combine {comb.stats['calls']} calls "
              f"{comb.stats['ms']:.0f} ms -> "
              f"{(comb.stats['ms']/max(1, comb.stats['calls'])):.2f} ms/call",
              flush=True)

    def pick(lg: torch.Tensor) -> int:
        row = lg if lg.dim() == 1 else lg.reshape(-1, lg.shape[-1])[-1]
        return int(row.argmax())

    if rank == 0:
        row = logits if logits.dim() == 1 else logits.reshape(-1, logits.shape[-1])[-1]
        print(f"[tp4] prefill logits[:5]={row[:5].tolist()}", flush=True)

    token = pick(logits)
    tok_buf = torch.zeros(1, dtype=torch.int64, device="cuda:0")
    stats0 = dict(comb.stats)
    greedy = [token]
    steps: list[float] = []
    for _ in range(n_new):
        tok_buf[0] = token
        dist.broadcast(tok_buf, src=0)
        token = int(tok_buf.item())
        torch.cuda.synchronize()
        t0 = time.time()
        logits = eng.decode_step(token)
        torch.cuda.synchronize()
        steps.append((time.time() - t0) * 1000)
        token = pick(logits)
        greedy.append(token)

    steady = sorted(steps[3:]) or steps
    p50 = steady[len(steady) // 2]
    if rank == 0:
        calls = comb.stats["calls"] - stats0["calls"]
        cms = comb.stats["ms"] - stats0["ms"]
        print(f"[tp4] decode {len(steps)} steps: first={steps[0]:.1f} ms "
              f"p50={p50:.1f} ms mean={sum(steady)/len(steady):.1f} ms "
              f"-> {1000/p50:.2f} tok/s", flush=True)
        print(f"[tp4] combine {calls} calls {cms:.1f} ms -> "
              f"{(cms/calls if calls else 0):.3f} ms/call, {cms/len(steps):.1f} ms/step",
              flush=True)
        print(f"[tp4] greedy[:8]={greedy[:8]}", flush=True)
        print(f"[tp4] peak vram={torch.cuda.max_memory_allocated()/2**30:.2f} GiB", flush=True)
        print(f"[tp4] TP4_DONE layers={cfg.num_hidden_layers} world={world} "
              f"noop={os.environ.get('TP_NOOP_COMBINE', '0')}", flush=True)
    dist.barrier()
    dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
