"""常驻推理运行时的 unix socket 传输层。

Module: ``coffin.serving``。socket 的 accept/read/write 行为归本模块；模型生命周期
仍在 ``runtime_service.Server`` 里。

Constraints:
    * 启动横幅是后端静默回退唯一会被看见的地方，所以它原样打印
      ``backends.status()``，而不是自己拼一份字段列表：``backend=``、``device=``、
      ``native=``、``graph=``、``autotune=`` 这些字段就是运维诊断时看的东西，手工
      拼出来的横幅会在后端新增开关的那一刻就开始漂移。
    * 这里不许碰设备：会分配或同步的传输层在没有任何加速卡的主机上根本绑不了
      socket，而参考后端恰恰就是必须在那样的机器上跑通的情况。
"""

from __future__ import annotations

import json
import os
import socket
import threading
import time
import traceback

from backends import framework as tt

import backends

from .ctl import CtlHub, CtlServer
from .runtime_service import Server
from .runtime_support import MMError

_TP_LOCK = threading.Lock()

#: rank 0 侧的控制通道。请求派发只往这里写，不再走 ``broadcast_object_list``；单进程
#: 服务下为 ``None``。见 :mod:`ctl` 里为什么不能用集合操作做这件事。
_CTL: CtlHub | None = None


def _ctl_send(req: dict) -> None:
    """把一条请求派发给其它 rank。

    Args:
        req: 请求字典。
    """
    assert _CTL is not None, "TP 派发前必须先建好控制通道"
    _CTL.send(req)

#: 非 0 rank 的广播循环等「本地已提交」的上限（秒）。提交本身只是一次入队，但它要
#: 拿引擎锁，而引擎锁正被当前那一步占着——一步可能是一整个 2048 token 的预填充块
#: （实测 321 token / 3.2 s，线性外推一块约 20 s），所以下限按「块」估而不是按
#: 「一条请求」估。真超时说明这条请求根本没进调度器，此时继续收下一条广播只会让
#: 四个 rank 的批组成永久分叉，停服比带着错位的 rank 继续跑安全。
#: `COFFIN_SUBMIT_GATE_S` 可覆盖。
_SUBMIT_GATE_S = float(os.environ.get("COFFIN_SUBMIT_GATE_S", "120") or "120")


def _init_tensor_parallel():
    """在多进程服务启动时建立 Gloo 组并绑定模型分片。

    Returns:
        ``(rank, world_size, dist)``；单进程服务返回 ``None``。
    """
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world <= 1:
        return None
    rank = int(os.environ["RANK"])
    from backends import framework as tt
    dist = tt.dist

    dist.init_process_group("gloo", init_method="env://", rank=rank,
                           world_size=world)
    from models.qwen35.parallel import configure

    # ``COFFIN_PARALLEL=pp`` 走层切分管线，其余走张量并行。默认仍是 tp，因为那是既
    # 有部署形态；而 MoE 模型在这张卡上必须显式选 pp——TP 每层两次跨卡归约，40 层
    # 就是每 token 80 次，实测把 decode 从单卡的 82 ms/步拖到 170 ms/步。
    mode = os.environ.get("COFFIN_PARALLEL", "tp")
    configure(rank, world, mode)
    print(f"[serve] parallel mode={mode} rank={rank}/{world}", flush=True)
    return rank, world, dist


def _run_request(srv_model: "Server", req: dict, on_submitted=None):
    """在所有 rank 上按同序执行请求，只有 rank 0 使用返回值。

    集合操作只有两部分：请求广播（本函数外层）与模型内部的跨卡归约。归约由每个
    rank 唯一的 engine loop 线程发出，所以多条生成线程并发只是各自等自己的输出队列，
    不会交错集合顺序——这正是 ``pp``、``ep`` 以及设备侧 P2P 归约下的 ``tp`` 可以
    并发的原因（见 :func:`_concurrent_parallel`）。

    Args:
        srv_model: 本进程的服务对象。
        req: 广播过来的请求字典。
        on_submitted: 请求真正排进本地调度器时调用一次。广播循环用它把「准入顺序」
            钉在「广播顺序」上：不等这一下，两条请求的提交线程谁先拿到引擎锁就是
            运气，四个 rank 的批组成会分叉。
    """
    if req.get("op") == "chat_stream":
        yield from srv_model.stream_chat(req, on_submitted=on_submitted)
        return
    result = srv_model.handle(req, on_submitted=on_submitted)
    yield result


def _concurrent_parallel() -> bool:
    """返回当前拓扑是否允许「广播循环不等生成结束」。

    判据是「生成期会不会占用 gloo 进程组」，不是拓扑名字：

    * ``pp`` 段间走 UDP，生成期不碰 gloo ⇒ 可以并发。
    * ``ep`` 的跨卡归约已经搬到设备内存 P2P（:class:`models.qwen35.ep.P2pReduce`），
      gloo 只用于请求广播与 IPC 句柄交换（后者只在建连时发生）⇒ 同样可以并发。
      这条以前不成立：那时 EP 每层走主机暂存 + gloo 归约，多个生成线程会把不同
      请求的归约交错在一起，所以历史上只有 ``pp`` 能并发。P2P 落地后条件变了，
      判据没跟着改，于是 ``ep`` 一直走「整次生成独占广播循环」的老路——
      ``--max-num-seqs`` 因此形同虚设（实测 M=1/2/4/8/16 的聚合吞吐恒为 26.5 tok/s，
      请求严格串行）。
    * ``tp`` 同一套话：跨卡归约搬进设备内存之后（``parallel.init_p2p``），40 层
      每步的上百次归约全部在 P2P 核里完成，gloo 在服务期只剩启动握手。所以 TP4 也
      能并发。**但只有 P2P 真的起来时才成立**：``COFFIN_TP_COLLECTIVE=gloo``、
      world 不是 4、或启动自检失败退回到 CPU 归约时，每层仍是一次
      ``dist.all_reduce``，多个生成线程会把集合顺序交错开，那时必须保持整次
      生成独占广播循环。

    剩下的唯一风险是「同一批请求在四个 rank 上被看到的步不同」。跨卡归约本身是
    一次屏障，四个 rank 因此始终处在同一个归约轮次上；派发走 Unix socket，到达
    各 rank 的时间差在亚毫秒量级，而一步是 20 ms 量级。真正会让批组成分叉的是
    **准入顺序**，所以并发路线上每个 rank 都要等本地的提交完成再收下一条请求
    （见 :func:`_tp_worker` 的准入门）。

    Returns:
        允许并发返回 ``True``。
    """
    mode = os.environ.get("COFFIN_PARALLEL", "tp")
    if os.environ.get("COFFIN_TP_SERIAL") == "1":
        # 应急闸：把 TP 退回「整次生成独占调度循环」的老路。派发已经走 socket、
        # 温度采样已经走共享内存信箱，都不占 gloo；这闸现在只剩一个用处——后端
        # 没起 P2P、每层退回 ``dist.all_reduce`` 时，避免多个生成线程把集合顺序
        # 交错。
        return False
    if mode in ("pp", "ep"):
        return True
    if mode != "tp":
        return False
    from models.qwen35.parallel import context

    parallel = context()
    return (parallel is not None and parallel.mode == "tp"
            and getattr(parallel, "_p2p", None) is not None)


def _tp_worker(srv_model: "Server", dist) -> None:
    """从控制通道取请求，并在本地推进同一份服务状态。

    派发走 :mod:`ctl` 的 Unix socket，而不是 ``broadcast_object_list``：后者是集合
    操作，和模型内部走 gloo 的通信共用同一个进程组，两条路径同时发出就会把对端的
    接收缓冲打坏（``invalid load key, '\\x00'`` / ``unpickling stack underflow``），
    整组 rank 随之掉线。socket 只是「复制一段 JSON」，没有集合语义，也没有要排的队。

    非 0 rank 收到请求后**不能**等生成结束——生成交给独立线程，循环立刻回去收下一条
    （``broadcast_object_list`` 时代这么做的原因见 git 历史）。哪条拓扑能这么做见
    :func:`_concurrent_parallel`。

    并发不等于「准入也乱序」：线程起来之后先等 ``submitted`` 事件（由
    ``handle`` / ``stream_chat`` 在请求真正进调度器那一刻置位），再收下一条请求。
    于是四个 rank 的准入门是串行的、顺序与派发一致，而生成仍是并行的。
    """
    concurrent = _concurrent_parallel()
    srv_model.start()
    if concurrent and os.environ.get("RANK") == "0":
        print(f"[serve] {os.environ.get('COFFIN_PARALLEL', 'tp')} request concurrency "
              f"on: generation keeps its own collective order, admission stays "
              f"ordered by the submit gate", flush=True)
    ctl = CtlServer(int(os.environ.get("RANK", "0")))
    ctl.listen()
    ctl.accept()
    pending: list[threading.Thread] = []

    def _generate(req: dict, submitted: threading.Event | None = None) -> None:
        """在独立线程里把一条请求跑完；非 0 rank 不使用返回值。"""
        try:
            result = None
            for result in _run_request(srv_model, req, on_submitted=None if submitted is None
                                       else submitted.set):
                pass
            if isinstance(result, dict) and result.get("stopping"):
                srv_model.stop()
        except Exception:
            srv_model.stop()
            raise
        finally:
            # 提交失败（渲染、图像解码、容量拒绝）也要放行广播循环，否则整个 rank
            # 会卡在这里等一个永远不会置位的事件；那种失败在 rank 0 上会作为错误
            # 回复发给客户端，不需要每个 rank 都跟着停。
            if submitted is not None:
                submitted.set()

    while True:
        req = ctl.recv()
        if req is None:
            break
        if not concurrent or req.get("op") in _SYNCHRONOUS_OPS:
            _generate(req)
            continue
        submitted = threading.Event()
        thread = threading.Thread(target=_generate, args=(req, submitted), daemon=True)
        thread.start()
        if not submitted.wait(_SUBMIT_GATE_S):
            print(f"[serve] {req.get('op')} was not admitted within "
                  f"{_SUBMIT_GATE_S:.0f}s; stopping so the ranks stay aligned",
                  flush=True)
            srv_model.stop()
            return
        pending = [t for t in pending if t.is_alive()] + [thread]
    ctl.close()
    dist.destroy_process_group()


#: 必须整组跑完才允许下一条广播的操作。它们同步调用模型、不经引擎循环，占着
#: 同一份 EP combine 轮次；如果像生成那样丢进线程就回来收下一条广播，两段
#: 归约会交错进同一个轮次计数器，四个 rank 会互相等一个永远不会到的对端。
_SYNCHRONOUS_OPS = frozenset((
    "pd_prefill", "pd_decode", "pd_decode_batch", "bench", "profile", "ops",
    "spec", "verify", "reload", "reset",
))

def serve(model_dir: str, max_seq: int, bench: bool, sock_path: str,
          spec_k: int = 0, int8: bool = True, prefix_cache: bool = True,
          block_size: int = 64, snapshots: int = 8, snapshot_interval: int = 512,
          max_seconds: float = 0.0, max_num_seqs: int = 1,
          num_blocks: int = 0, spec_batch: bool = False,
          spec_sparse_k: int = 0, spec_min_ctx: int = 0,
          vision: bool = True, vision_int8: bool = False,
          image_max_pixels: int = 1048576, image_min_pixels: int = 65536,
          max_images: int = 4, max_image_bytes: int = 8388608,
          graph: bool = True, prefill_quantum: int = 2048) -> None:
    """建好服务、绑定 unix socket，然后一直服务到被要求停止。

    参数表与 ``Server.__init__`` 一一对应，各开关的含义见那里。这里的一切都是
    进程级的，不是按请求的。

    Args:
        model_dir: checkpoint 目录。
        max_seq: 上下文窗口，prompt 和输出共享。
        bench: 保留旧的单流 bench 路径可用。
        sock_path: 要绑的 unix socket；该路径上已有的文件会先被删掉，一次被杀掉
            的运行留下的陈旧 socket 因此不会挡住启动。
        spec_k: 每个投机步的草稿数，0 表示关闭。
        int8: 把二维权重量化。
        prefix_cache: 启用分页基数前缀缓存。
        block_size: KV 块的 token 粒度。
        snapshots: 循环状态快照预算。
        snapshot_interval: 每 N 个 token 打一次快照，取整到块。
        max_seconds: 一次生成的墙钟上限，0 表示不限。
        max_num_seqs: 批解码步里的行数。
        num_blocks: KV 池大小，0 表示按窗口推算。
        spec_batch: 在批处理引擎里投机。
        spec_sparse_k: 近似的批验证，只用历史块里的 top-k。
        spec_min_ctx: 缓存长度低于它就跳过批投机。
        vision: checkpoint 有视觉塔时加载它。
        vision_int8: 视觉塔的二维权重保持 int8。
        image_max_pixels: 处理器服务的最大图像。
        image_min_pixels: 处理器放大之后的最小图像。
        max_images: 一个请求接受的图像数。
        max_image_bytes: 单张图像允许的解码字节数。
        graph: 把解码步 capture 成设备图。``False`` 改跑 eager 步；这是给
            还不信任图回放的后端留的逃生口，而它必须在图 capture 之前就传到引擎，
            所以它走构造参数，而不是环境变量。
        prefill_quantum: 一个请求每步最多预填充多少 prompt token。调度器用它把长
            prompt 和短 prompt 交错开；0 表示退回该步的全部 token 预算。
    """
    tp = _init_tensor_parallel()
    srv_model = Server(model_dir, max_seq, bench, spec_k, int8, prefix_cache, block_size,
                       snapshots, snapshot_interval, max_seconds, max_num_seqs,
                       num_blocks, spec_batch, spec_sparse_k, spec_min_ctx,
                       vision, vision_int8, image_max_pixels, image_min_pixels,
                       max_images, max_image_bytes, graph=graph,
                       prefill_quantum=prefill_quantum)
    info = srv_model.info
    print(f"[serve] model {info['model']} ({info['arch']}) at {info['model_path']}",
          flush=True)
    prefix_on = (srv_model.pc is not None
                 or (srv_model.engine.bm is not None
                     and srv_model.engine.bm.radix is not None))
    print(f"[serve] {backends.status()}", flush=True)
    print(f"[serve] weights {srv_model.load_s:.1f}s + build {srv_model.build_s:.1f}s  "
          f"eos={sorted(srv_model.eos)}  "
          f"int8={int8}  max_seq={max_seq}  "
          f"prefix_cache={'paged' if prefix_on else 'off'}"
          f"{' (bs=%d, snapshots=%d)' % (block_size, snapshots) if prefix_on else ''}"
          f"  batch={srv_model.cfg.max_num_seqs if srv_model.engine.batching else 'off'}"
          f"  blocks={srv_model.cfg.num_blocks}"
          f"  spec_k={srv_model.cfg.spec_k}"
          f"{' (batched)' if srv_model.cfg.spec_batch else ''}"
          f"  max_seconds={max_seconds or 'none'}"
          f"  vision={'off' if not srv_model.vision else ('int8' if srv_model.vision_int8 else 'fp16')}"
          f" (max {srv_model.image_max_pixels} px, {srv_model.max_images} imgs)"
          # 权重账：专家栈的布局（kn / nk 原生）会差出一整份转置副本，而那张卡只有
          # 31.7 GiB——记一行，下一回 OOM 时不必再猜是谁占的。
          f"  gpu_after_load={tt.cuda.memory_allocated() / 2**30:.2f}GiB",
          flush=True)
    if tp is not None and tp[0] != 0:
        _tp_worker(srv_model, tp[2])
        return
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(sock_path)
    srv.listen(8)
    print(f"[serve] listening on {sock_path}", flush=True)
    srv_model.start()

    # 控制通道要在收第一条请求之前就建好：派发不再走集合广播，对端没连上的话请求
    # 会直接发不出去。放在 start() 之后，是因为对端的 accept 也在 start() 之后。
    global _CTL
    if tp is not None:
        _CTL = CtlHub(tp[1])
        _CTL.connect()
        print(f"[serve] control channel ready: {tp[1] - 1} peer ranks", flush=True)

    # accept 超时是循环发现 ``_stop`` 的唯一办法：阻塞式 accept 会让 socket 在
    # 收到 ``stop`` 之后继续开着，直到恰好有新的客户端连上来。
    srv.settimeout(0.5)
    while not srv_model._stop:
        try:
            conn, _ = srv.accept()
        except socket.timeout:
            continue

        # 每条连接一个线程：引擎线程会把在途请求凑成批，慢的 SSE 客户端因此不再
        # 挡住下一个请求。
        threading.Thread(target=_serve_connection, args=(srv_model, conn),
                         daemon=True).start()
    srv_model.stop()
    srv.close()
    if os.path.exists(sock_path):
        os.unlink(sock_path)
    if tp is not None:
        tp[2].destroy_process_group()


def _serve_connection(srv_model: "Server", conn: socket.socket) -> None:
    """在自己的线程上服务一个 JSON 行请求（或一条 SSE 流）。

    回复作为一整行发出去，客户端「读到换行」的循环因此才能结束。``chat_stream`
    操作则每个流事件写一行，由 OpenAI 入口把它们变成 SSE 帧。

    Args:
        srv_model: 共享的服务对象；所有线程看到的是同一个。
        conn: 已接受的连接。无论哪种情况都在这里关掉，包括请求格式错误时，
            所以坏客户端不会泄漏描述符。
    """
    try:
        if os.environ.get("COFFIN_DEBUG_STEP"):
            print(f"[conn] t={time.time():.3f} accepted", flush=True)
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = conn.recv(65536)
            if not chunk:
                break
            buf += chunk
        req = json.loads(buf.decode() or "{}")
        t0 = time.time()
        tp = int(os.environ.get("WORLD_SIZE", "1")) > 1
        if req.get("op") == "chat_stream":
            # 每个 token 一行回复，客户端才能把它们当作 SSE 转发出去。
            if tp:
                released: list[bool] = []

                def _release() -> None:
                    if not released:
                        released.append(True)
                        _TP_LOCK.release()

                _TP_LOCK.acquire()
                try:
                    _ctl_send(req)
                    for line in srv_model.stream_chat(req, on_submitted=_release):
                        conn.sendall((json.dumps(line, ensure_ascii=False) + "\n").encode())
                finally:
                    _release()
            else:
                for line in srv_model.stream_chat(req):
                    conn.sendall((json.dumps(line, ensure_ascii=False) + "\n").encode())
            print(f"[serve] chat_stream -> {round((time.time() - t0) * 1000, 1)}ms",
                  flush=True)
            return
        if tp:
            # 这把锁只该保证「四个 rank 看到同一个准入顺序」，不该保证「整条生成独占」：
            # 罩住整次生成的话，引擎一步里永远只凑得到一条序列，--max-num-seqs 形同虚设。
            # 所以派发与提交在锁内，收 token 在锁外——提交那一刻起顺序就已经固定了。
            released: list[bool] = []

            def _release() -> None:
                # 只放一次：正常路径由 on_submitted 放开，异常路径由 finally 兜底。
                if not released:
                    released.append(True)
                    _TP_LOCK.release()

            _TP_LOCK.acquire()
            try:
                _ctl_send(req)
                rep = srv_model.handle(req, on_submitted=_release)
            finally:
                _release()
        else:
            rep = srv_model.handle(req)
        rep["wall_ms"] = round((time.time() - t0) * 1000, 1)
        conn.sendall((json.dumps(rep, ensure_ascii=False) + "\n").encode())
        print(f"[serve] {req.get('op')} -> {rep.get('wall_ms')}ms", flush=True)
        if rep.get("stopping"):
            srv_model.stop()
    except Exception as exc:  # keep the server alive on a bad request
        # 从无法干净答复的路径里逃出来的 ``MMError``（比如 200 已经发出去的流），
        # 仍然带着自己的状态码上报，HTTP 外壳据此映射，而不是一律当成 500。
        rep = {"ok": False, "error": str(exc)}
        if isinstance(exc, MMError):
            rep["status"] = exc.status
        try:
            conn.sendall((json.dumps(rep) + "\n").encode())
        except Exception:
            pass
        print(f"[serve] error: {exc}", flush=True)
        if os.environ.get("COFFIN_SERVE_TB") == "1":
            traceback.print_exc()
    finally:
        conn.close()


def call(sock_path: str, req: dict) -> dict:
    """向正在运行的服务发一个请求，返回它的回复。

    线协议的客户端部分：发一行 JSON，收回一行。

    Args:
        sock_path: 服务绑定的引擎 socket。
        req: 请求字典；``op`` 决定走哪个处理分支。

    Returns:
        解码后的回复。它可能带 ``ok: False``；本函数不会因为被拒绝而抛异常，
        因为命令行无论如何都要把回复打出来。

    Raises:
        OSError: 服务没在 ``sock_path`` 上监听。先把服务起起来；客户端重试
            修不好一个不存在的服务。
        json.JSONDecodeError: 服务在一整行还没发完时就关了连接。
    """
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(sock_path)
    s.sendall((json.dumps(req) + "\n").encode())
    buf = b""
    while not buf.endswith(b"\n"):
        chunk = s.recv(65536)
        if not chunk:
            break
        buf += chunk
    s.close()
    return json.loads(buf.decode())
