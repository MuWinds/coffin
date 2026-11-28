"""常驻推理服务的运行时 mixin。

Module: ``coffin.serving``。每个 mixin 管一个生命周期关注点，操作的是
``runtime_service.Server`` 建好的状态。

Constraints:
    * mixin 不持有进程状态；模型、分词器和请求队列的准备工作仍然只在
      ``Server.__init__`` 一处完成。
    * 这里不写任何平台事实。设备、显存读数、计时屏障以及「有没有内核」全部来自
      ``backends``；读数辅助函数放在 ``runtime_support``，因为它们必须在没有
      加速卡的主机上退化成空操作，而那里 ``COFFIN_BACKEND=reference`` 仍要把
      启动横幅和诊断跑起来。
    * 图像预处理是这里唯一需要 checkpoint 处理器的路径，而且只从带 ``images``
      的请求进入：纯文本部署绝不能 import 视觉栈。
"""

from __future__ import annotations

import gc
import json
import os
import queue
import threading
import time
import traceback
from pathlib import Path

import torch

if os.environ.get("COFFIN_CPY_TRACE"):
    from . import cpy_trace  # noqa: F401  一次性拷贝溯源（不带环境变量时根本不 import）

import backends
import engine_api
from engine import llm_engine
from engine.config import EngineConfig
from engine.prefix_engine import merge_parts
from engine.sequence import SamplingParams, Sequence, SequenceStatus
from utils.tool_call import parse_tool_calls, split_thinking
from utils import chat_protocol

from .runtime_support import (MMError, _decode_image, allocated_gib, empty_cache,
                              profiler_activities, reserved_gib, sync)


def _self_device_us(row) -> float:
    """取一个 ``FunctionEventAvg`` 的自有设备时间，单位 µs。

    这套 torch（fork28/34）上的属性名仍是 ``self_cuda_time_total``；上游改名为
    ``self_device_time_total`` 之后，直接读新名字会抛 AttributeError，而
    ``profile`` 是诊断 op，抛出去会把四个 rank 的锁步一起带崩。两个名字都试。

    Args:
        row: ``prof.key_averages()`` 的元素。

    Returns:
        自有设备时间；两个名字都不存在时按 0 处理。
    """
    for attr in ("self_device_time_total", "self_cuda_time_total"):
        value = getattr(row, attr, None)
        if value is not None:
            return float(value)
    return 0.0



class RuntimeLifecycleMixin:
    """启动、拆解和 reload：模型、引擎和视觉塔。

    它管服务生命里的三种转换——首次构建、``reload`` 之后的整体重建、一次一步的
    引擎循环——关于请求内容一概不管。之所以不放进 ``Server.__init__``，是因为
    reload 重跑的恰好就是构建那一步，两者不能各写一份。

    Constraints:
        * ``_build`` 是唯一构造模型或引擎的地方，reload 因此不可能跳过首次启动
          做过的任何一步。
        * 先拆再建：池加上 captured 的图已经超过这张卡的容量，一边建新的还一边
          留着旧的，结果不是「不整洁」而是直接 OOM。
    """

    def _load_weight_kwargs(self) -> dict:
        """本服务的权重怎么加载：文本量化加视觉策略。

        视觉塔和文本权重共用一个常驻字典（reload 才能从显存重建），但它有自己的
        内存策略：默认 fp16，``--vision-int8`` 时 int8，``--no-vision`` 时压根
        不加载。只有 checkpoint 声明了视觉配置才转发这些参数，纯文本 checkpoint
        因此仍走最朴素的调用。

        Returns:
            给 ``engine_api.load_weights`` 的额外关键字参数；没有
            ``vision_config`` 的 checkpoint 返回空字典。
        """
        raw = json.loads((Path(self.model_dir) / "config.json").read_text())
        if not raw.get("vision_config"):
            return {}
        return {"vision": self.vision, "vision_quant": self.vision_int8}

    def _build(self) -> None:
        """建模型、建引擎，然后拉起视觉塔。

        从 ``__init__`` 里拆出来，是因为 ``_reload`` 会拿已经在显存里的张量把
        这一步原样再跑一遍。``build_s`` 由 ``ping`` 和启动日志上报，构建慢了
        不用 profiler 也看得见。
        """
        t0 = time.time()
        # 建哪个模型族由 checkpoint 配置决定；``serve`` 自己只认识
        # engine_api.Model 这个契约。
        self.model = engine_api.create_model(self.model_dir, max_seq=self.max_seq,
                                            bench=self.bench, weights=self.weights,
                                            paged=self.prefix_cache)
        # 前缀缓存、块池、调度器和 captured 的图都归引擎；``serve`` 只留传输和渲染。
        self.engine = llm_engine.LLMEngine(self.cfg, self.model)
        self.engine.eos = set(self.eos)
        self.engine.build()
        self.pc = self.engine.pc
        # 视觉塔放在这里建，在引擎的池和图都就绪之后：它是 eager 模块，从不进
        # 解码图，所以最后起来也仍能在第一个带图请求时用上。``--no-vision`` 跳过
        # 它，这是把那 0.62 GiB 拿回来的唯一办法。
        if self.vision and self.model.vision_sd and self.model.vision is None:
            try:
                t_v = time.time()
                self.model.enable_vision(quant=self.vision_int8)
                print(f"[serve] vision tower ready in {time.time() - t_v:.1f}s "
                      f"(int8={self.vision_int8}, "
                      f"{len(self.model.vision_sd)} tensors)", flush=True)
            except Exception as exc:  # noqa: BLE001 - text serving must still work
                print(f"[serve] vision tower unavailable: {type(exc).__name__}: {exc}",
                      flush=True)
                self.vision = False
        elif not self.vision:
            self.model.vision_sd = {}
        self.build_s = time.time() - t0

    def _reload(self) -> None:
        """用显存里的内容重建模型、引擎和后端算子表。

        老模型（缓冲区加上它 capture 的图池）先拆掉，否则两个模型在 16 GB 里放
        不下。图是在 ``close()`` 里显式置空的：活着的 ``CUDAGraph`` 会把它私有的
        内存池钉住，而那个池约占模型体积的一半（所有分组投影的副本），所以光把
        ``self.model`` 丢掉是不够的。
        """
        import gc

        def _mem(tag: str) -> None:
            print(f"[reload] {tag}: alloc={allocated_gib():.2f} "
                  f"reserved={reserved_gib():.2f} GiB", flush=True)

        _mem("before")
        old = self.model
        self.engine = None
        self.model = None
        if old is not None:
            old.close()          # 置空图和层（图会钉住自己的池）
        del old
        gc.collect()
        sync()
        empty_cache()
        _mem("after teardown")

        # 只重新解析后端这一层，不逐模块 reload：内核构建在后端模块上是记忆化的，
        # 重新 import 算子表会让引擎继续调用闭包里的已拆解上下文。
        backends.reload()

        # 每个引擎模块按依赖先后 reload：顺序反了会让旧类绑到新张量上。
        engine_api.reload()
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            from models.qwen35.parallel import configure

            configure(int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]))
        self.processor = None    # transformers 的类重新导入过：惰性重建
        self._processor_failed = None
        self.n_reload += 1
        self._build()
        _mem("after build")

    def start(self) -> None:
        """在自己的线程上跑服务循环。

        幂等：第二次调用是空操作，``serve`` 因此可以在开始接受连接之前就把循环
        起好，不必自己记状态。
        """
        if self._loop_thread is not None:
            return
        self._loop_thread = threading.Thread(target=self._engine_loop,
                                             name="engine-loop", daemon=True)
        self._loop_thread.start()

    def stop(self) -> None:
        """请求引擎线程退出，并最多等它 5 s。

        线程本身也按 0.2 s 超时轮询条件变量，所以漏掉一次通知的代价是一步，而不是
        卡死。join 超时不算错误：它是守护线程，进程本来也要退了。
        """
        self._stop = True
        with self._cv:
            self._cv.notify_all()
        if self._loop_thread is not None:
            self._loop_thread.join(timeout=5.0)
            self._loop_thread = None

    def _engine_loop(self) -> None:
        """每次迭代跑一次 ``engine.step()``，把 token 分发给各请求。

        0.2 s 的等待给漏掉的通知兜底：循环还必须能注意到 ``_paused``（有诊断代码
        正在动模型）和 ``_stop``，这两个都不能无限等下去。
        """
        while not self._stop:
            with self._cv:
                while not self._stop:
                    engine = self.engine
                    if engine is not None and not self._paused \
                            and engine.scheduler.has_work():
                        break
                    self._cv.wait(0.2)
                if self._stop:
                    return
            try:
                with self._lock:
                    events = self.engine.step()
            # 服务要继续活着，所以把错误报给每个在途请求，而不是把线程弄挂。
            except Exception as exc:  # noqa: BLE001
                print(f"[serve] engine step failed: {exc}", flush=True)
                # 栈一定要打：一行消息只能说明「哪类错」，定位靠的是调用链。前几次排
                # 战线上的问题（见 `docs/DECODE-LAUNCH-LEDGER.md` §12.13）就因为没有栈
                # 只能靠猜。异常路径不在热路径上，打印成本无所谓。
                traceback.print_exc()
                self._fail(str(exc))
                self.engine.reset()
                continue
            for seq, tok, done in events:
                with self._lock:
                    out_q = self._outputs.get(seq.seq_id)
                if out_q is not None:
                    out_q.put({"token": tok, "done": done, "error": None,
                               "prefill_s": seq.prefill_s})
                if done:
                    with self._lock:
                        self._outputs.pop(seq.seq_id, None)

    def _fail(self, message: str) -> None:
        """把一次引擎故障报告给每个在途请求，并丢掉所有队列。

        失败的 ``step()` 已经把这一批的状态弄丢了，所以每个等待中的连接都直接收
        到错误，而不是继续阻塞在一个再也没有人来喂的队列上。字典在锁内整体换掉，
        并发提交的请求因此不可能落进被丢弃的那一份。

        Args:
            message: 故障文本，原样发给每个在等待的连接。
        """
        with self._lock:
            pending, self._outputs = self._outputs, {}
        for out_q in pending.values():
            out_q.put({"token": None, "done": True, "error": message,
                       "prefill_s": 0.0})


class RuntimeGenerationMixin:
    """文本生成：提交请求、收回 token、夹紧预算。

    这里的一切都与引擎的请求队列打交道，所以一个请求和其他所有请求一样由同一套批
    处理步进循环服务；唯一例外是 ``_spec_generate``，它直接驱动模型，因为投机循环
    需要整个验证窗口的 logits。

    Constraints:
        * 输出预算在请求提交之前就要按上下文窗口夹紧：解码步写 KV 时不做越界检查，
          RoPE 表也是按 ``max_seq`` 定尺寸的，预算不夹就会撞穿两者。
        * ``_spec_generate`` 要求验证图是按 ``k + 1`` 个 token capture 的，而且只支持
          贪心：接受判断是拿主模型的 argmax 与草稿比对。
    """

    def _submit(self, ids: list[int], params: SamplingParams, mm=None):
        """把一个请求排进队列，返回它的序列和 token 队列。

        ``mm`` 挂在 :class:`~sequence.Sequence` 上（``seq.mm``），runner、块管理器和
        基数树读的都是它：树拿 ``mm.digest`` 给块键加盐，两张不同的图因此永远无法
        共用同一段缓存 KV。队列是在引擎循环 ``step()`` 所用的同一把锁*内部*注册的，
        所以一条预填充中的序列总有一个等着收 token 的队列。

        Args:
            ids: prompt 的 token id，已经渲染好，带图请求的话也已经展开成处理器
                的布局。
            params: 这个请求的采样与停止策略。
            mm: 请求的 ``MMInput``，文本 prompt 传 ``None``。

        Returns:
            ``(seq, out_q)``：引擎侧的序列，以及将收到
            ``{"token", "done", "error", "prefill_s"}`` 事件的队列。
        """
        out_q: queue.Queue = queue.Queue()
        with self._lock:
            seq = self.engine.add_request(ids, params, mm=mm)
            self._outputs[seq.seq_id] = out_q
            self._cv.notify()
            if os.environ.get("COFFIN_DEBUG_STEP"):
                print(f"[req] t={time.time():.3f} seq={seq.seq_id} "
                      f"waiting={len(self.engine.scheduler.waiting)} "
                      f"running={len(self.engine.scheduler.running)}", flush=True)
        return seq, out_q

    def _blocking_generate(self, prompt_ids: list[int], max_new: int,
                           temperature: float, deadline: float = 0.0, mm=None,
                           on_submitted=None, space: dict | None = None):
        """提交一个请求，一直收 token 到引擎说完成。

        Args:
            prompt_ids: prompt 的 token id。
            max_new: 以 token 计的输出预算，已经由 ``_room`` 夹紧。
            temperature: 0 表示贪心。
            deadline: 以 epoch 秒计的截止时间，0 表示不限。
            mm: 请求的 ``MMInput``，或 ``None``。

        Returns:
            ``(tokens, prefill_s, decode_s)``。``decode_s`` 不含预填充，且下界
            取 0，因为两段计时读的是不同的时钟，短回答上可能倒挂几微秒。

        Raises:
            RuntimeError: 引擎为这个请求报了错。失败的那一步已经被重置，调用方
                可以重新发起一个新请求，但这条序列不能再用。
        """
        seq, out_q = self._submit(prompt_ids,
                                  self._sampling(max_new, temperature, deadline, space), mm=mm)
        # 请求已经进引擎了：准入顺序从这一刻起固定，调用方可以放开那把罩住整次生成的锁。
        # 锁只该保证「四个 rank 看到同一个顺序」，不该保证「整条生成独占」。
        if on_submitted is not None:
            on_submitted()
        t0 = time.time()
        out: list[int] = []
        while True:
            ev = out_q.get()
            if ev["error"]:
                raise RuntimeError(ev["error"])
            if ev["token"] is not None:
                out.append(ev["token"])
            if ev["done"]:
                break
        total = time.time() - t0
        pre = seq.prefill_s
        return out, pre, max(total - pre, 0.0)

    def _room(self, n_prompt: int, max_new) -> tuple[int, bool]:
        """把输出预算夹到上下文窗口还剩的空间以内。

        窗口由 prompt *和* 输出共享（总共 262144 个 token），而解码步自身没有越界
        检查：它按 ``pos`` 写 KV 缓存，RoPE 表也只有 ``[max_seq]`` 那么长，预算
        超过剩余空间就会同时撞穿两者。长上下文客户端经常看都不看 prompt 长度就要一
        整个窗口，所以引擎把它夹紧，而不是让它越界。

        Args:
            n_prompt: 图像展开之后的 prompt token 长度。
            max_new: 请求的输出预算；``None`` 或负数表示「能放多少写多少」，也就是
                调用方没有表态。

        Returns:
            ``(budget, window_full)``。``budget`` 是这个请求实际能生成多少，永远
            不为负——刚好占满窗口的 prompt 一个 token 也生成不了。``window_full``
            表示这个*请求*是被窗口截断的，而不是自己跑完的。两者都随回复返回，
            客户端才能分清「完成」和「没地方了」。
        """
        room = max(0, self.max_seq - n_prompt)
        if max_new is None or int(max_new) < 0:
            return room, False
        return max(0, min(int(max_new), room)), int(max_new) > room

    def _sampling(self, max_new: int, temperature: float,
                  deadline: float = 0.0, space: dict | None = None) -> SamplingParams:
        """构造引擎调度器看到的、按请求生效的解码策略。

        默认值取官方 Occamy 的推荐解码（``temperature=1.0``、``top_p=0.95``、
        ``top_k=20``、``presence_penalty=1.5``）。这四项缺一不可：只给温度会在
        24.8 万词表的长尾里乱蹦，只给 greedy 又会在长生成里打转。请求里显式给了
        哪一项就覆盖哪一项。

        Args:
            max_new: 输出预算，已经过 ``_room`` 夹紧。
            temperature: 0 表示贪心，也正是投机路径的开启条件。
            deadline: 以 epoch 秒计的截止时间，0 表示不限。
            space: 请求里的采样覆盖项，``None`` 表示全用默认。

        Returns:
            采样参数，附上本服务完整的停止 id 集合，这样每条路径都会停在模板自己的
            轮次结束 token 上。
        """
        space = space or {}
        top_p = float(space.get("top_p", 0.95))
        top_k = int(space.get("top_k", 20) or 0)
        # 带工具时罚项默认必须是 0。模板把工具格式说明原样写进 system，里面就有
        # ``<tool_call>`` ``<function=...>`` ``<parameter=...>`` 和全部工具名；罚项是
        # 按「这个 token 在上下文里出现过」扣分的，于是标签自己被打分，模型被逼去
        # 造替代写法：实测同一个 12.8K 的 agent 历史，``presence_penalty=1.5`` 下 12
        # 次里 4 次吐出 ``<env_name>``/``read``/``project_structure`` 这类标签漂移或
        # 干脆把原始 XML 当正文；改成 0 之后 9/9 全是 schema 里合法的调用。
        tools = bool(space.get("tools"))
        penalty = float(space.get("presence_penalty", 0.0 if tools else 1.5) or 0.0)
        return SamplingParams(temperature=temperature, max_tokens=max_new,
                              top_p=top_p, top_k=top_k, presence_penalty=penalty,
                              eos=set(self.eos), deadline=deadline)

    def _deadline(self, req: dict) -> float:
        """这次生成的墙钟上限（epoch 秒，0 = 不限）。

        请求只能把服务级的 ``--max-seconds`` 改短，永远不能改长：这一刀是为了兜住
        静默下来却不关 socket 的客户端，所以客户端没法把自己排除在外。

        Args:
            req: 请求字典；``max_seconds`` 覆盖服务默认值。

        Returns:
            绝对的截止时刻；没有上限时返回 0。
        """
        secs = float(req.get("max_seconds") or self.max_seconds or 0.0)
        return time.time() + secs if secs > 0 else 0.0

    def _cached_tokens(self) -> int:
        """上一个 prompt 有多少是从前缀缓存里直接来的。

        Returns:
            匹配到的前缀长度，什么都没复用时是 0。在请求结束之后读，因为批处理步
            是按序列更新它的，而只有回复需要这个数。
        """
        if self.pc is not None:
            return self.pc.last_matched
        return int(getattr(self.engine, "last_matched", 0))

    @torch.inference_mode()
    def _generate(self, prompt_ids: list[int], max_new: int, temperature: float,
                  deadline: float = 0.0, mm=None,
                  on_submitted=None, space: dict | None = None) -> tuple[list[int], float, float]:
        """走引擎的批处理路径做非流式生成。

        Args:
            prompt_ids: prompt 的 token id。
            max_new: 输出预算，已经过 ``_room`` 夹紧。
            temperature: 0 表示贪心。
            deadline: 以 epoch 秒计的截止时间，0 表示不限。
            mm: 请求的 ``MMInput``，或 ``None``。

        Returns:
            ``(tokens, prefill_s, decode_s)``，与 ``_blocking_generate`` 返回的
            一致。

        Raises:
            RuntimeError: 引擎为这个请求报了错。
        """
        return self._blocking_generate(prompt_ids, max_new, temperature, deadline,
                                       mm=mm, on_submitted=on_submitted, space=space)

    @torch.inference_mode()
    def _spec_generate(self, prompt_ids: list[int], max_new: int, k: int,
                       deadline: float = 0.0,
                       mm=None) -> tuple[list[int], float, float]:
        """贪心投机解码，直接驱动模型而不是走调度器。

        它绕过引擎的请求队列：先重置模型、预填充，然后直接在 ``spec_step`` 上循环。
        ``spec`` 操作因此能拿它和普通路径做 A/B；代价是验证图必须已经按 ``k + 1``
        个 token capture 过（``capture_verify``），否则第一步就会抛异常。

        只支持贪心：接受/拒绝判断是拿主模型的 argmax 与草稿比对，这对贪心成立，对
        采样不成立。

        Args:
            prompt_ids: prompt 的 token id。
            max_new: 输出预算，已经过 ``_room`` 夹紧。
            k: 每步的草稿数；验证图必须已按 ``k + 1`` 个 token capture。
            deadline: 以 epoch 秒计的截止时间，0 表示不限。
            mm: 请求的 ``MMInput``，或 ``None``。支持而不是拒绝：
                ``prefill(mm=...)`` 会把请求的 ``rope_delta`` 写进去，草稿模型和
                验证图每步都读它（``spec_step`` 会把它拷进 ``mtp.rope_delta``），
                所以带图 prompt 和文本 prompt 投机的行为完全一样。

        Returns:
            ``(tokens, prefill_s, decode_s)``。``decode_s`` 只覆盖投机循环，所以
            可以直接和普通路径的解码时间对比。
        """
        m = self.model
        m.reset()
        t0 = time.time()
        logits = m.prefill(prompt_ids, mm=mm)
        t_pre = time.time() - t0
        m.n_drafted = m.n_accepted = m.n_spec_steps = 0
        out: list[int] = []
        t1 = time.time()
        while len(out) < max_new:
            if int(m.pos1) + m.verify_c > m.max_seq:
                break
            if deadline and time.time() >= deadline:
                break
            toks, logits = m.spec_step(logits, k)
            stop = False
            for t in toks:
                if t in self.eos:
                    stop = True
                    break
                out.append(t)
                if len(out) >= max_new:
                    break
            if stop:
                break
        return out[:max_new], t_pre, time.time() - t1


class RuntimeChatMixin:
    """对话渲染、图像预处理和操作分派。

    它把 OpenAI 形状的请求变成引擎能跑的 token id，再把引擎的 token 流变回回复或
    SSE 序列。诊断类操作也归它管，这也是它们在这里而不是在传输层被拒绝的原因：
    它们直接动模型，所以必须和解码步拿同一把锁。

    Constraints:
        * 文本和图像共用一条渲染规则：模板照常渲染 prompt，图像路径只是之后把同一
          段文本交给处理器，所以加入视觉能力不可能改变纯文本 prompt 的渲染结果。
        * 图像路径完全跑在预填充之前，所以每一次拒绝都是一个干净的状态码，而不是
          一个生成到一半的回答。
    """

    def _vision_ready(self) -> bool:
        """这个服务到底能不能处理带图请求。

        从 checkpoint 配置读，而不是看 ``self.vision``，因为视觉塔只在第一个带图
        请求时才惰性构建：光看那个开关会对纯文本 checkpoint 回答「能」，把一个本该
        清楚的 503 变成预填充跑到一半才失败。

        Returns:
            没传 ``--no-vision`` 且 checkpoint 声明了 ``vision_config`` 时返回
            ``True``。
        """
        if not self.vision:
            return False
        raw = json.loads((Path(self.model_dir) / "config.json").read_text())
        return bool(raw.get("vision_config"))

    def _ensure_processor(self):
        """首次使用时才加载 checkpoint 的图像处理器。

        惰性而不是启动时加载，因为除了分词器，它是 transformers 里唯一导入开销很大
        的部件，而纯文本部署根本碰不到它。那约 2 s 落在第一个带图请求上，那里相对
        一次本来就要几百毫秒的预填充只多一秒，而不是摊到每一次冷启动。

        Returns:
            加载好的 ``AutoProcessor``。

        Raises:
            MMError: 处理器加载不了（503）。坏掉的 checkpoint 不能每个请求都重试，
                所以失败会被记住并上报，而不是反复尝试。
        """
        if self.processor is not None:
            return self.processor
        if self._processor_failed is not None:
            raise MMError(f"the image processor is unavailable on this server: "
                          f"{self._processor_failed}", 503)
        try:
            from transformers import AutoProcessor

            processor = AutoProcessor.from_pretrained(self.model_dir)
            if getattr(processor, "image_processor", None) is None:
                # 旧版 AutoProcessor 不认识 Qwen3VLProcessor 时会返回 tokenizer；
                # 静态图片沿用 checkpoint 声明的 Qwen2VL 图像算法，不改权重或模板。
                config_path = Path(self.model_dir) / "preprocessor_config.json"
                config = json.loads(config_path.read_text(encoding="utf-8"))
                if (config.get("processor_class") != "Qwen3VLProcessor"
                        or config.get("image_processor_type") != "Qwen2VLImageProcessorFast"):
                    raise ValueError("AutoProcessor returned an object without an image processor")
                from transformers import AutoImageProcessor, Qwen2VLProcessor

                image_processor = AutoImageProcessor.from_pretrained(
                    self.model_dir, use_fast=True,
                    min_pixels=self.image_min_pixels, max_pixels=self.image_max_pixels)
                processor = Qwen2VLProcessor(image_processor=image_processor,
                                            tokenizer=self.tok)
            if getattr(processor, "image_processor", None) is None:
                raise ValueError("loaded processor has no image processor")
        except Exception as exc:  # noqa: BLE001 - reported as a 503, not a crash
            self._processor_failed = f"{type(exc).__name__}: {exc}"
            raise MMError(f"could not load the image processor: "
                          f"{self._processor_failed}", 503) from None
        self.processor = processor
        print(f"[serve] image processor ready: {type(self.processor).__name__} "
              f"({type(self.processor.image_processor).__name__})", flush=True)
        return self.processor

    def _prepare_mm(self, images: list[dict], text: str):
        """把带图请求的片段变成引擎用的 ``MMInput``。

        整条图像路径都跑在 prompt 预填充*之前*，所以每次拒绝都是干净的 400，而不是
        一个生成到一半的回答：

        1. 每张图做 PIL 解码 + 摆正 + 转 RGB（``_decode_image``）；
        2. checkpoint 的处理器处理 ``text``（渲染好的 prompt，其中的
           ``{"type": "image"}`` 标记已经变成
           ``<|vision_start|><|image_pad|><|vision_end|>``）——它把每张图缩到
           ``[image_min_pixels, image_max_pixels]`` 区间、切 patch，并把
           ``<|image_pad|>`` 段展开成每个合并 patch 一个 token；
        3. 自检展开后的数量恰好是 ``Σ grid.prod() / 4``，正是这一步把处理器版本
           漂移变成 400，而不是模型深处的一次下标错位；
        4. 视觉塔 -> 嵌入，``mm_input`` -> 三维位置。

        Args:
            images: 请求的 ``images`` 数组，每张图一个 ``{"b64", "mime"}`` 字典，
                按 prompt 顺序排列。
            text: 渲染好的 prompt，也就是处理器展开图像占位符之前的对话模板输出。

        Returns:
            ``(token_ids, mm)``。``token_ids`` 用的是处理器自己给的 id：带图
            prompt 上分词器和处理器本来一致，但从处理器取才能保证占位符和
            ``pixel_values`` 对得上（数量是断言过的，分歧不可能悄悄过去）。

        Raises:
            MMError: 服务没有视觉塔（503）；``images`` 为空或不是列表；请求带的
                图像超过 ``--max-images``；某张图解不开；处理器失败；或者占位符段
                与网格对不上。每一条都是客户端错误，带着传输层可以直接转发的状态码。
        """
        from utils.mm_input import (IMAGE_TOKEN_ID, MMInput, find_image_spans,
                                    image_digest, mrope_positions)

        proc = self._ensure_processor()
        if not self._vision_ready():
            raise MMError("this server cannot serve images (no vision tower was "
                          "loaded; see --no-vision)", 503)
        if not isinstance(images, list) or not images:
            raise MMError("`images` must be a non-empty array")
        if len(images) > self.max_images:
            raise MMError(f"too many images: {len(images)} > --max-images "
                          f"{self.max_images}")

        pil: list = []
        chunks: list[bytes] = []
        for i, item in enumerate(images):
            if not isinstance(item, dict) or "b64" not in item:
                raise MMError(f"image {i}: expected {{'b64': ..., 'mime': ...}}")
            img, raw = _decode_image(str(item["b64"]), str(item.get("mime") or ""),
                                     self.max_image_bytes)
            pil.append(img)
            chunks.append(raw)

        t0 = time.time()
        try:
            out = proc(text=[text], images=pil, return_tensors="pt",
                       size={"shortest_edge": self.image_min_pixels,
                             "longest_edge": self.image_max_pixels})
        except MMError:
            raise
        except Exception as exc:  # noqa: BLE001 - a bad image must not 500 the server
            raise MMError(f"image preprocessing failed: {type(exc).__name__}: {exc}") from None
        prep_ms = (time.time() - t0) * 1000

        ids = out["input_ids"][0].tolist()
        grid = out["image_grid_thw"].long()
        pixel_values = out["pixel_values"]
        # 每张图里一个合并后的视觉 patch 对应一个 prompt token。
        want = int((grid.prod(-1) // 4).sum())

        # 三个廉价检查合起来把整套对齐钉死，处理器或模板漂移因此在这里就失败，而
        # 不是变成模型内部的一次嵌入/KV 下标错位：
        #
        # 1. 处理器自带的分词器必须和服务端渲染 prompt 用的是同一个——若两者不同，
        #    每个 id 都会错，模型答出来的东西会完全不相干；
        # 2. 展开量必须*恰好*是「每个图像标记变成 grid.prod()/4 个 token」；未展开
        #    的渲染每张图只有一个 ``<|image_pad|>``，所以
        #    ``len(ids) == len(unexpanded) - n_images + Σ grid.prod()/4`` 正是
        #    处理器自己的契约；
        # 3. 由此得到的占位符段是模型要覆写的地方，它们的数量和顺序必须与视觉塔编码
        #    的网格一致。
        plain_ids = self.tok.encode(text)
        n_plain_pads = sum(1 for t in plain_ids if t == IMAGE_TOKEN_ID)
        if n_plain_pads != len(images):
            raise MMError(
                f"the rendered prompt has {n_plain_pads} image placeholders but the "
                f"request carries {len(images)} images; the template and the image "
                f"parts disagree")
        if len(ids) != len(plain_ids) - len(images) + want:
            raise MMError(
                f"image expansion does not match the processor's grid: {len(ids)} "
                f"prompt tokens vs {len(plain_ids)} unexpanded - {len(images)} "
                f"placeholders + {want} image tokens")
        spans = find_image_spans(ids)
        got = sum(e - s for s, e in spans)
        if len(spans) != len(images) or got != want:
            raise MMError(
                f"image placeholder mismatch: the prompt has {len(spans)} image runs "
                f"covering {got} tokens, the processor produced {len(images)} images "
                f"needing {want} tokens (image_pad count must equal "
                f"sum(grid.prod()/4))")

        embeds = self.model.image_embeds(pixel_values, grid)
        positions, rope_delta = mrope_positions(spans, grid, len(ids),
                                               device=backends.device)
        mm = MMInput(embeds=embeds, grid_thw=grid, positions=positions,
                     rope_delta=int(rope_delta),
                     digest=image_digest(chunks), spans=spans)
        self.n_image_req += 1
        print(f"[serve] mm: {len(images)} img grid={grid.tolist()} "
              f"img_tokens={want} n_prompt={len(ids)} rope_delta={rope_delta} "
              f"prep={prep_ms:.0f}ms ", flush=True)
        return ids, mm

    def _render_with_text(self, messages: list[dict], tools, enable_thinking: bool,
                          forced_prefix: str = "") -> tuple[list[int], str]:
        """用 checkpoint 自带的 jinja 模板渲染一段对话。

        用 checkpoint 的模板而不是手拼字符串，才能让工具 schema、思考模式和特殊
        token 与模型训练时见过的完全一致。

        Args:
            messages: OpenAI 对话格式的轮次。
            tools: 工具 schema 或 ``None``；模板会把它们渲染进 system 轮次，所以
                带工具的文本 prompt 并不是一个朴素 prompt。
            enable_thinking: 模板是否打开推理段。
            forced_prefix: 追加到 assistant 轮次的模板开头，用于实现
                ``tool_choice: required``。

        Returns:
            ``(token_ids, text)``。保留文本，是因为图像路径要把*渲染好的* prompt
            交给处理器，也因为调用方会看它的结尾判断思考段有没有被打开。

        Raises:
            MMError: checkpoint 没有可用的对话模板（400）——回一个能读懂的理由，
                而不是让 jinja 在请求中间抛 traceback。两个模型族的模板来源不同：
                qwen3.5 写在 ``tokenizer_config.json`` 里，occamy 1.0 放在同目录的
                ``chat_template.jinja``，加载时已经由 ``ensure_template`` 统一。
        """
        if not getattr(self.tok, "chat_template", None):
            raise MMError("checkpoint has no chat template: put one in "
                          "tokenizer_config.json or chat_template.jinja", 400)
        try:
            text = self.tok.apply_chat_template(
                messages, tools=tools, enable_thinking=enable_thinking,
                tokenize=False, add_generation_prompt=True)
        except Exception as exc:      # noqa: BLE001 - jinja 的错误五花八门
            raise MMError(f"chat template failed: {type(exc).__name__}: {exc}",
                          400) from exc
        if forced_prefix:
            # ``tool_choice: required``（OpenAI 的 ``ChatCompletionToolChoiceOption``）
            # 是靠续写 assistant 轮次实现的：渲染好的 prompt 已经停在 assistant 头
            # 上，追加模板的开头之后，模型除了把这个调用写完没有别的出路。
            text += forced_prefix
        return self.tok.encode(text), text

    def _render(self, messages: list[dict], tools, enable_thinking: bool,
                forced_prefix: str = "") -> list[int]:
        """渲染好的对话的 token id；不需要文本形式。

        Args:
            messages: OpenAI 对话格式的轮次。
            tools: 工具 schema 或 ``None``。
            enable_thinking: 模板是否打开推理段。
            forced_prefix: 追加到 assistant 轮次的模板开头。

        Returns:
            可以直接提交的 prompt token id。
        """
        return self._render_with_text(messages, tools, enable_thinking, forced_prefix)[0]

    def _split(self, raw: str, enable_thinking: bool) -> tuple[str, str]:
        """在知道有没有要求思考的前提下，把推理段和答案分开。

        ``split_thinking`` 分不清「没有推理」和「推理在闭合标记之前就被截断了」：
        开着思考而文本里没有闭合标记时，到目前为止生成的全部*都是*推理。把它当
        答案返回，思考模型的内心独白就会变成一条看起来像回复的东西。

        Args:
            raw: 完整的生成文本，含强制开头。
            enable_thinking: 调用方是否向模板要求过推理。

        Returns:
            ``(thinking, answer)``。模型什么都没产出时两者都是空串；推理段被截断
            时答案是空串。
        """
        thinking, answer = split_thinking(raw, self.markers)
        if enable_thinking and not thinking and self.markers["think_close"] not in raw:
            thinking, answer = answer, ""
        return thinking, answer

    def _drop_control(self, text: str) -> str:
        """剔掉解码结果里混进来的轮次控制 token。

        流式解码必须保留 ``<think>``、``<tool_call>`` 这类结构标记——它们就是模板
        方言，而推理段的闭合标记正是外壳切分推理和答案的唯一依据。但
        ``<|im_end|>``、``<|endoftext|>`` 这类控制 token 发给客户端只会变成可见
        乱码，所以按字符串整段剔掉：它们是单个 token，解码结果里必然完整出现。

        Args:
            text: 一段增量解码结果。

        Returns:
            去掉 ``<|...|>`` 形状控制 token 之后的文本。
        """
        for token in self.control_texts:
            if token in text:
                text = text.replace(token, "")
        return text

    def _thinking_for(self, req: dict, prefix: str) -> bool:
        """这一轮模板是否真的会打开推理段。

        请求要思考、又没在强制调用，还不够：模板本身得认 ``enable_thinking``。
        两个模型族的模板同源，但把判断绑在模板实际能力上，换模板时行为不会悄悄
        变成「要了思考、却按思考模式切分一段没有思考的输出」。

        Args:
            req: 请求字典。
            prefix: 强制工具调用的开头；非空时这一轮必须关掉推理。

        Returns:
            模板这一轮会打开 ``<think>`` 时为 ``True``。
        """
        return bool(req.get("enable_thinking", False)) and not prefix \
            and self.template_thinks

    def _reasoning_tokens(self, out: list[int], thinking_on: bool) -> int | None:
        """落在推理段里的 token 数，供 OpenAI 的 ``usage.reasoning_tokens``。

        闭合标记在词表里是单 token 时，它在生成序列里的下标就是推理段的长度。
        截断的推理段（没有闭合标记）整段都算推理。词表里没有这个 token 时返回
        ``None``——由调用方省略该字段，而不是报一个不准的数。

        Args:
            out: 生成的 token id。
            thinking_on: 这一轮是否要求了推理。

        Returns:
            推理段的 token 数；数不准时为 ``None``。
        """
        if self.think_close_id is None:
            return None
        if self.think_close_id in out:
            return out.index(self.think_close_id)
        return len(out) if thinking_on else 0

    def _render_request(self, req: dict, thinking_on: bool, prefix: str):
        """渲染一个请求的 prompt -> ``(token_ids, text, MMInput|None)``。

        纯文本路径就是渲染、编码、不带 ``mm``。带 ``images`` 的请求用*同样的*
        方式渲染（模板把它的 ``{"type": "image"}`` 标记变成视觉分隔符），然后把
        渲染好的文本交给处理器，区别仅此而已——两条路径共用一条渲染规则，加入视觉
        因此不可能改变纯文本 prompt 的渲染结果。

        Args:
            req: 请求字典：``messages``、可选的 ``tools`` 和 ``images``。
            thinking_on: 模板是否应打开推理段。
            prefix: 强制工具调用的开头，调用方没要求 ``tool_choice: required`` 时
                为空。

        Returns:
            ``(token_ids, text, mm)``；文本请求的 ``mm`` 是 ``None``。带图请求
            的 token id 是处理器展开后的，不是分词器的。

        Raises:
            MMError: 强制工具调用生效时请求带了 ``images``（400），或者图像路径
                拒绝（状态码来自 ``_prepare_mm``）。两者互斥，因为强制调用需要
                assistant 轮次直接开口就是调用，没有留给视觉分隔符的位置。
        """
        messages = req.get("messages", [])
        images = req.get("images") or []
        ids, prompt = self._render_with_text(messages, req.get("tools"), thinking_on,
                                             prefix)
        if not images:
            return ids, prompt, None
        if prefix:
            raise MMError("tool_choice=required forces the assistant turn to open "
                          "with a call; it cannot be combined with images")
        mm_ids, mm = self._prepare_mm(images, prompt)
        return mm_ids, prompt, mm

    @torch.inference_mode()
    def stream_chat(self, req: dict, on_submitted=None):
        """把 ``chat`` 做成生成器：每步一行回复，供 SSE 客户端使用。

        先产出 ``type: "start"``（prompt 长度，以及 prompt 自身是否已经打开了
        推理段），然后每个解码出的片段产出一行 ``type: "token"``，最后是一个
        ``type: "done"``，字段与 ``chat`` 回复完全一致。这三行就是 OpenAI 入口
        转发的全部契约，所以新字段归 ``done``，绝不能新加一种行类型。

        token 行上的 ``text`` 是*增量*的：每步只解码新 token 的 id，流式开销因此
        与回答长度成线性。上一步的 id 只在它停在一个多字节字符中间时才留着，而这种
        情况最多也就一两个 id。

        被拒绝的请求以 ``type: "error"`` 连同状态码产出，而且在 ``start`` 行
        *之前*：那时 SSE 的 200 已经发出去了，OpenAI 入口会把这一行的状态码映射进
        流事件，而不是假装请求成功了。

        这里刻意不用投机解码：投机循环要等一整个 K+1 验证窗口才会返回，这正好与流式
        想要的相反。

        Args:
            req: 请求字典：``messages``、可选的 ``tools``、``images``、
                ``max_new``、``temperature``、``enable_thinking``、
                ``tool_prefix`` 和 ``max_seconds``。

        Raises:
            RuntimeError: 引擎为这个请求报了错。它是在 ``start`` 行之后抛的，
                所以传输层会关掉这条流，而不是发一个宣称成功的 ``done``。
        """
        prefix = str(req.get("tool_prefix") or "")

        # 强制调用必须开在答案最前面，所以这一轮关掉推理：否则模板会在调用该出现
        # 的位置先打开推理段。
        thinking_on = self._thinking_for(req, prefix)
        try:
            ids, prompt, mm = self._render_request(req, thinking_on, prefix)
        except MMError as exc:
            yield {"type": "error", "ok": False, "error": str(exc),
                   "status": exc.status}
            return
        n, window_full = self._room(len(ids), req.get("max_new"))
        # OpenAI 的默认温度本来就是 1.0；官方 Occamy 也按 1.0 + top_p/top_k/出现
        # 惩罚采样。请求里给了具体值才覆盖。
        temp = float(req.get("temperature", 1.0))
        deadline = self._deadline(req)
        yield {"type": "start", "n_prompt": len(ids), "max_new": n,
               # 由 prompt 本身判断，而不是靠字符串结尾猜：模板可能把开标记和换行
               # 拆在两处，两个模型族的模板细节也不必一致。
               "prompt_opens_think": chat_protocol.opens_reasoning(prompt, self.markers),
               # 外壳的流式过滤器靠这一份解析推理段和调用标记，两个模型族各用
               # 自己模板里的写法，外壳不写死任何一个。
               "markers": self.markers,
               "forced_tool": bool(prefix),
               "n_images": mm.num_images if mm is not None else 0,
               "image_tokens": len(mm) if mm is not None else 0}
        t0 = time.time()
        seq, out_q = self._submit(ids, self._sampling(n, temp, deadline, req), mm=mm)
        # 与 _blocking_generate 同理：请求进了引擎，准入顺序已定，锁可以放开了。
        if on_submitted is not None:
            on_submitted()
        out: list[int] = []
        hold: list[int] = []             # 暂扣的 token id：UTF-8 编码不完整
        t1 = time.time()
        while True:
            ev = out_q.get()
            if ev["error"]:
                raise RuntimeError(ev["error"])
            nxt = ev["token"]
            if nxt is not None:
                out.append(nxt)

                # 增量解码：每步解码整个列表是 O(n^2)，长回答里它会成为主要开销
                # （一条 20k token 的回复要在分词器里耗掉几分钟）。单个 token 可能
                # 停在 UTF-8 序列中间，所以它的 id 先扣住，和接下来的几个一起解码，
                # 直到那个字符补齐。
                held = hold + [nxt] if hold else [nxt]
                # 不能按 ``skip_special_tokens`` 解码：``<think>``、``<tool_call>``
                # 这些是模板方言的一部分，被当成控制 token 吃掉之后，外壳就看不到
                # 推理段的闭合标记，整段答案会被错误地归进 ``reasoning_content``。
                # 轮次结束的控制 token 单独剔掉（见 ``_drop_control``）。
                text = self._drop_control(
                    self.tok.decode(held, skip_special_tokens=False))
                if text.endswith("\ufffd"):
                    hold = held
                else:
                    hold = []
                    if text:
                        yield {"type": "token", "id": nxt, "text": text}
            if ev["done"]:
                break
        if hold:                         # 这个字符始终没补全（被截断）
            text = self._drop_control(
                self.tok.decode(hold, skip_special_tokens=False))
            if text:
                yield {"type": "token", "id": hold[-1], "text": text}
        t_dec = time.time() - t1
        t_pre = seq.prefill_s
        raw = self.tok.decode(out, skip_special_tokens=False)

        # 强制开头是在 *prompt* 里的，所以解析调用之前要先把它拼回生成文本前面——
        # 否则那个块看起来就是一段没有 `<tool_call>` 包着的 `<function=...>`。
        full = prefix + raw
        thinking, answer = self._split(full, thinking_on)
        calls = parse_tool_calls(answer, req.get("tools"), self.markers)
        yield {"type": "done", "ok": True, "text": answer, "thinking": thinking,
               "raw": full, "tokens": out,
               "tool_calls": [c.to_openai_dict() for c in calls],
               "n_reasoning": self._reasoning_tokens(out, thinking_on),
               "n_prompt": len(ids), "n_new": len(out), "max_new": n,
               "window_full": window_full, "cached_tokens": self._cached_tokens(),
               "prefill_ms": round(t_pre * 1000, 1),
               "decode_ms": round(t_dec * 1000, 1),
               "decode_tok_s": round(len(out) / t_dec, 2) if t_dec else None,
               # 生成为什么停下（仅当是引擎自己判定的）
               "stopped": ("deadline" if deadline and time.time() >= deadline else None),
               "spec_k": 0, "spec": None}

    def handle(self, req: dict, on_submitted=None) -> dict:
        """处理一个非流式操作。

        诊断类操作（bench/profile/ops/spec/reload/reset）直接动模型，所以有请求
        在飞时会被拒绝，跑的时候还会暂停引擎循环：``step`` 和诊断拿的是同一把锁。
        暂停正是它们安全的前提——reload 会把模型拆掉，profiler 抓取否则会和活着的
        一步交错在一起。

        Args:
            req: 一个请求字典；``op`` 默认是 ``ping``。

        Returns:
            回复字典，总是带 ``ok``。拒绝是 ``ok: False`` 加一个 ``error`` 字符串，
            不是异常：传输层会把它变成一行客户端能读的普通 JSON。
        """
        op = req.get("op", "ping")
        debug = op in ("reload", "reset", "bench", "profile", "ops", "spec",
                       "verify", "pd_prefill", "pd_decode", "pd_decode_batch")
        if not debug:
            return self._handle_impl(req, on_submitted=on_submitted)
        engine = self.engine
        # ``pd_decode_batch`` 是唯一**要求**开批的 op：它按行装状态，行是批处理
        # 才有的东西。其余诊断仍然只在单流引擎上成立。
        if op != "pd_decode_batch" and op in (
                "bench", "profile", "ops", "spec", "verify", "pd_prefill",
                "pd_decode") and engine is not None and engine.batching:
            return {"ok": False, "error": "diagnostic ops need the single-stream "
                                          "engine (run without --max-num-seqs)"}
        if engine is not None and (engine.scheduler.waiting or engine.scheduler.running):
            return {"ok": False, "error": "engine busy: diagnostic ops need an idle engine"}
        with self._lock:
            self._paused = True
            try:
                return self._handle_impl(req)
            finally:
                self._paused = False
                self._cv.notify_all()

    def _decode_one(self, logits: torch.Tensor) -> torch.Tensor:
        """走一次贪心解码步，返回下一步的 logits。

        它的 token 回填不走主机：``argmax`` 与写回都是设备上的小内核，一次 D2H 都不
        发生。这条循环量的是解码器本身，不该把「每 token 取回一次分词结果」的代价
        摊进来——那是流式服务的事，由引擎在产出 token 的地方付。

        Args:
            logits: 上一步的 ``[vocab]`` logits；内容由模型自己回填时不需要它。

        Returns:
            下一个位置的 logits；两种路径下都是同一个缓冲区。
        """
        return self.model.decode_step() if self.graph else self.model.greedy_logits()

    def _handle_impl(self, req: dict, on_submitted=None) -> dict:
        """分派一个操作并构造它的回复。

        每个回复都带同一组计时字段（``prefill_ms``、``decode_ms``、
        ``decode_tok_s``、``cached_tokens``），探针比较各条路径时因此不用特判。
        这里不加锁：调用方已经持有。

        Args:
            req: 请求字典；它的键取决于 ``op``。

        Returns:
            回复字典；未知操作为 ``{"ok": False, "error": ...}``。
        """
        op = req.get("op", "ping")
        self.n_req += 1
        if op == "ping":
            caps = backends.caps()
            out = {"ok": True, **self.info,
                   # 报的是实际决定，而不只是模型就绪与否：capture 关掉时根本没有
                   # 图，只报 ``graph_ready`` 会被读成 capture 失败。
                   "graph": self.graph and self.model.graph_ready,
                   "max_seq": self.max_seq,
                   "load_s": round(self.load_s, 1), "build_s": round(self.build_s, 1),
                   "n_req": self.n_req, "n_reload": self.n_reload,
                   # 后端横幅原样带出：HTTP 外壳会把 ``ping`` 的结果并进
                   # ``/health``，运维分辨「平台不对」和「平台慢」需要的字段就随它
                   # 一起走。
                   "backend": caps.name, "device": str(backends.device),
                   "native_ops": len(caps.native), "total_ops": len(backends.Ops.NAMES),
                   "int8": self.int8,
                   "vram_gib": round(allocated_gib(), 2),
                   "batch": bool(self.engine is not None and self.engine.batching),
                   "decode_capacity": int(getattr(self.model, "decode_capacity", 1)),
                   # 本服务接受什么样的带图请求；OpenAI 外壳读 ``vision`` 提前回
                   # 503，而不是把一个引擎反正也会拒绝的请求转发下去
                   "vision": bool(self.vision and self.model.vision_sd),
                   "vision_int8": self.vision_int8,
                   "image_max_pixels": self.image_max_pixels,
                   "image_min_pixels": self.image_min_pixels,
                   "max_images": self.max_images,
                   "n_image_req": self.n_image_req,
                   # 对话线格式：外壳的流式解析按这一份走，两个模型族各用自己模板
                   # 里出现的标记；``thinks`` 为 False 说明模板不认思考开关。
                   "chat": {"markers": self.markers,
                            "thinks": self.template_thinks,
                            "reasoning_tokens": self.think_close_id is not None},
                   "processor": ("loaded" if self.processor is not None
                                 else ("failed" if self._processor_failed else "lazy"))}

            if self.engine is not None:
                out["queue"] = {"waiting": len(self.engine.scheduler.waiting),
                                "running": len(self.engine.scheduler.running)}
            if self.pc is not None:
                out["prefix"] = self.pc.stats()
            elif self.engine is not None and self.engine.bm is not None \
                    and self.engine.bm.radix is not None:
                out["prefix"] = self.engine.bm.stats()
            return out
        if op == "tokenize":
            # 只做编码：PD 探针要在两端喂**同一串** token，而客户端没有分词器。
            return {"ok": True, "tokens": self.tok.encode(req.get("prompt", ""))}
        if op == "reload":
            self._reload()
            return {"ok": True, "build_s": round(self.build_s, 1), "n_reload": self.n_reload,
                    "backend": backends.caps().name,
                    "reason": backends.backend().reason()}
        if op == "reset":
            self.engine.reset()
            return {"ok": True}
        if op == "stop":
            return {"ok": True, "stopping": True}
        if op == "generate":
            ids = req.get("tokens") or self.tok.encode(req.get("prompt", ""))
            n, window_full = self._room(len(ids), req.get("max_new"))
            temp = float(req.get("temperature", 0.0))
            deadline = self._deadline(req)
            k = int(req.get("spec_k", self.spec_k))
            spec = None
            if k and temp == 0:
                out, t_pre, t_dec = self._spec_generate(ids, n, k, deadline)
                spec = self.model.spec_stats
            else:
                out, t_pre, t_dec = self._generate(ids, n, temp, deadline,
                                                   on_submitted=on_submitted)
            return {"ok": True, "tokens": out, "text": self.tok.decode(out),
                    "n_prompt": len(ids), "n_new": len(out), "max_new": n,
                    "window_full": window_full, "cached_tokens": self._cached_tokens(),
                    "prefill_ms": round(t_pre * 1000, 1), "decode_ms": round(t_dec * 1000, 1),
                    "decode_tok_s": round(len(out) / t_dec, 2) if t_dec else None,
                    "stopped": ("deadline" if deadline and time.time() >= deadline else None),
                    "spec_k": k if spec else 0, "spec": spec}
        if op == "chat":
            prefix = str(req.get("tool_prefix") or "")
            thinking_on = self._thinking_for(req, prefix)
            try:
                ids, _prompt, mm = self._render_request(req, thinking_on, prefix)
            except MMError as exc:
                return {"ok": False, "error": str(exc), "status": exc.status}
            n, window_full = self._room(len(ids), req.get("max_new"))
            # 与流式路径一致：默认 1.0 + top_p 0.95 + top_k 20 + 出现惩罚 1.5。
            temp = float(req.get("temperature", 1.0))
            deadline = self._deadline(req)
            k = int(req.get("spec_k", self.spec_k))
            spec = None
            if k and temp == 0:
                out, t_pre, t_dec = self._spec_generate(ids, n, k, deadline, mm=mm)
                spec = self.model.spec_stats
            else:
                out, t_pre, t_dec = self._generate(ids, n, temp, deadline, mm=mm,
                                                   on_submitted=on_submitted, space=req)
            raw = self.tok.decode(out, skip_special_tokens=False)
            full = prefix + raw
            thinking, answer = self._split(full, thinking_on)
            calls = parse_tool_calls(answer, req.get("tools"), self.markers)
            return {"ok": True, "text": answer, "thinking": thinking, "raw": full,
                    "tool_calls": [c.to_openai_dict() for c in calls], "forced_tool": bool(prefix),
                    "n_reasoning": self._reasoning_tokens(out, thinking_on),
                    "n_prompt": len(ids), "n_new": len(out), "max_new": n,
                    "window_full": window_full, "cached_tokens": self._cached_tokens(),
                    "prefill_ms": round(t_pre * 1000, 1),
                    "decode_tok_s": round(len(out) / t_dec, 2) if t_dec else None,
                    "stopped": ("deadline" if deadline and time.time() >= deadline else None),
                    "spec_k": k if spec else 0, "spec": spec,
                    # 图像路径实际做了什么，供探针上报
                    "n_images": mm.num_images if mm is not None else 0,
                    "image_tokens": len(mm) if mm is not None else 0}
        if op == "spec":
            # 在同一段 prompt 上把两条解码路径做 A/B。计时之前两者都先预热；投机
            # 输出拿普通的贪心输出去比，因为一个「差不多一样好」的投机循环不算解码器。
            n = int(req.get("n", 48))
            ids = self.tok.encode(req.get("prompt") or "The quick brown fox")
            k = int(req.get("spec_k", self.spec_k or 1))
            self.model.capture_verify(k + 1)
            self._generate(ids, 8, 0.0)
            plain, _, t_a = self._generate(ids, n, 0.0)
            self._spec_generate(ids, 8, k)
            spec, _, t_b = self._spec_generate(ids, n, k)
            same = sum(a == b for a, b in zip(plain, spec))
            return {"ok": True, "n": n, "k": k, "n_prompt": len(ids),
                    "plain_tok_s": round(len(plain) / t_a, 2),
                    "spec_tok_s": round(len(spec) / t_b, 2),
                    "speedup": round((len(spec) / t_b) / (len(plain) / t_a), 3),
                    "exact": f"{same}/{min(len(plain), len(spec))}",
                    "accept": self.model.spec_stats}
        if op == "pd_prefill":
            return self._pd_prefill(req)
        if op == "pd_decode":
            return self._pd_decode(req)
        if op == "pd_decode_batch":
            return self._pd_decode_batch(req)
        if op == "cprof":
            # 主机下发的归因：整步 25.5 ms 全在 Python 侧，得先知道它花在哪些函数上。
            # cProfile 每次调用要多付约 1 µs，绝对值会偏高，但排序和占比是可信的。
            n = int(req.get("n", 6))
            ids = self.tok.encode(req.get("prompt") or "The quick brown fox")
            self.model.reset()
            logits = self.model.prefill(ids)
            for _ in range(3):
                logits = self._decode_one(logits)
            sync()
            import cProfile
            import io
            import pstats
            pr = cProfile.Profile()
            pr.enable()
            for _ in range(n):
                logits = self._decode_one(logits)
            pr.disable()
            sync()
            buf = io.StringIO()
            pstats.Stats(pr, stream=buf).sort_stats(req.get("sort", "tottime")).print_stats(
                int(req.get("top", 30)))
            return {"ok": True, "n": n, "ms_per_step": None, "text": buf.getvalue()}
        if op == "bench":
            n = int(req.get("n", 30))
            ids = self.tok.encode(req.get("prompt") or "The quick brown fox")
            self.model.reset()
            logits = self.model.prefill(ids)
            for _ in range(3):  # 不计时：第一次回放要付图缓存预热的代价
                logits = self._decode_one(logits)
            sync()
            t0 = time.time()
            for _ in range(n):
                logits = self._decode_one(logits)
            # 只到这一步为止量到的墙钟是**主机下发耗时**：没有同步，设备侧还在排队，
            # 所以它回答的是「主机能不能把这一千多次发射及时喂进去」。它与总步时的差
            # 就是设备侧的净执行时间；两者相等说明主机是瓶颈，差很大说明设备是瓶颈。
            t_host = time.time() - t0
            sync()
            dt = time.time() - t0
            return {"ok": True, "n": n, "ms_per_step": round(dt / n * 1000, 2),
                    "host_ms_per_step": round(t_host / n * 1000, 2),
                    "decode_tok_s": round(n / dt, 2)}
        if op == "profile":
            n = int(req.get("n", 30))
            ids = self.tok.encode(req.get("prompt") or "The quick brown fox")
            self.model.reset()
            logits = self.model.prefill(ids)
            for _ in range(3):
                logits = self._decode_one(logits)
            sync()
            with torch.profiler.profile(
                    activities=profiler_activities(device=True)) as prof:
                for _ in range(n):
                    logits = self._decode_one(logits)
                sync()
            ka = prof.key_averages()
            total = sum(_self_device_us(r) for r in ka)
            # 归因要看全表：只列前 18 名时，剩下 50 个各 10 余微秒的小核加起来能占
            # 一整成，而那正是「簿记」那一列的真身。
            rows = sorted(ka, key=_self_device_us, reverse=True)[:int(req.get("top", 18))]
            # 整步的**发射次数**：直接读 ``cudaLaunchKernel`` 这一条的调用数（主机侧真正
            # 发下去的次数，与逐核表里各内核 ``calls`` 之和同源）。不能拿「自有设备时间 > 0
            # 的条目计数」去凑：这张卡上的 ``key_averages`` 把内核事件重复计了一份，凑出
            # 来的数会虚高一倍多（实测单流 2844，而真值是这里读到的那个）。
            launch = next((r.count for r in ka if r.key.endswith("cudaLaunchKernel")), None)
            return {"ok": True, "total_us": round(total / n, 1),
                    "launches": None if launch is None else launch // n,
                    "listed": len(rows), "all": len(ka),
                    "rows": [{"kernel": r.key[:120], "calls": r.count // n,
                              "us": round(_self_device_us(r) / n, 1),
                              "pct": round(100 * _self_device_us(r) / max(total, 1e-9), 1)}
                             for r in rows]}
        if op == "ops":
            # 走 eager（不经过图）的前向，每个 aten 算子才各自可见；按算子名归组
            # 并统计它的自身设备时间 -> 逐算子归因
            n = int(req.get("n", 5))
            ids = self.tok.encode(req.get("prompt") or "The quick brown fox")
            self.model.reset()
            tok = int(self.model.prefill(ids).argmax())
            with torch.inference_mode(), torch.profiler.profile(
                    activities=profiler_activities(device=True)) as prof:
                for _ in range(n):
                    self.model.logits(tok)
                sync()
            ka = prof.key_averages()
            total = sum(_self_device_us(r) for r in ka)
            rows = sorted(ka, key=_self_device_us, reverse=True)[:25]
            return {"ok": True, "n": n, "total_us": round(total / n, 1),
                    "rows": [{"op": r.key[:70], "calls": r.count // n,
                              "us": round(_self_device_us(r) / n, 1),
                              "pct": round(100 * _self_device_us(r) / max(total, 1e-9), 1)}
                             for r in rows]}
        if op == "verify":
            return self._verify_ab(req)
        return {"ok": False, "error": f"unknown op {op!r}"}

    def _pd_prefill(self, req: dict) -> dict:
        """预填充端：跑一遍 prompt，把本 rank 的状态落盘，交给解码端。

        每个 rank 只导出自己那几十层，所以 PP2 的两段各写一份 ``rank<i>.pt``；
        解码端按全局层号合并（见 ``PrefixCacheEngine.adopt_merged``）。目录由
        调用方给，必须是两端都能看到的路径（同机时放 ``/dev/shm`` 最省事）。

        Args:
            req: ``tokens`` 或 ``prompt``、``out_dir``，以及可选的 ``tag``。

        Returns:
            ``{ok, rank, n_tokens, layer_begin, layer_end, prefill_ms,
            export_ms, state_bytes, out_dir}``；失败时是 ``{ok: False, error}``。
        """
        pc = self.pc
        if pc is None:
            return {"ok": False,
                    "error": "pd_prefill needs the single-stream prefix engine "
                             "(run without --max-num-seqs and with prefix cache)"}
        tokens = list(req.get("tokens") or self.tok.encode(req.get("prompt", "")))
        out_dir = str(req.get("out_dir") or "")
        if not tokens:
            return {"ok": False, "error": "empty prompt"}
        if not out_dir:
            return {"ok": False, "error": "pd_prefill needs out_dir"}
        rank = int(os.environ.get("RANK", 0))
        # 块大小在池上（pool.bs），不在 BlockManager 上。之前取 pc.bm.bs 拿到 0，
        # aligned 恒为真，下面的判断根本不执行——这一条差点让一段错的补齐逻辑上线。
        bs = int(getattr(getattr(pc, "pool", None), "bs", 0) or 0)
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        # ``profile`` 只为一件事存在：预填充的逐内核归因。``profile`` op 量的是解码，
        # 而预填充的 M、分块边界与流水等待在解码上都不出现。窗口包住整次
        # ``pc.prefill``，所以它同时含「算」和「等对端」两段——两者的比例正是要看的东西。
        prof = None
        if req.get("profile"):
            prof = torch.profiler.profile(
                activities=profiler_activities(device=True))
            prof.start()
        # 预填充就是一条路：prompt 多长就按多长跑，不做补齐、不做拒绝。
        # 实测（6038 之后的多轮）补齐后的状态与原始状态并不相同：KV 的量化尺度是
        # 按整块算的，往尾巴塞填充 token 会把真实位置的重化分范围一起改掉，等于
        # 引入扰动而不是修复。「未对齐就复读」的真因是块表缓存去重（见
        # _pd_decode_batch 里改走 model._assign_row_table），与长度无关。
        logits = pc.prefill(tokens)
        t_pre = time.time() - t0
        report = None
        if prof is not None:
            prof.stop()
            sync()
            ka = prof.key_averages()
            total = sum(_self_device_us(r) for r in ka)
            launch = next((r.count for r in ka
                           if r.key.endswith("cudaLaunchKernel")), None)
            rows = sorted(ka, key=_self_device_us, reverse=True)[:16]
            report = {"total_us": round(total, 1),
                      "launches": launch,
                      "rows": [{"kernel": r.key[:120], "calls": r.count,
                                "us": round(_self_device_us(r), 1)}
                               for r in rows]}
            print(f"[ppprof] rank={rank} n={int(os.environ.get('WORLD_SIZE', 1))} "
                  f"pf_ms={t_pre * 1e3:.1f} launches={launch} total_us={total:.0f}",
                  flush=True)
            for row in report["rows"]:
                print(f"[ppprof] {row['us']:9.1f}us calls={row['calls']:5d} "
                      f"{row['kernel']}", flush=True)
        t1 = time.time()
        state = pc.export_state()
        path = Path(out_dir) / f"rank{rank}.pt"
        torch.save(state, path)
        if rank == 0:
            # 各段的 logits 是同一个张量的同一次重放（末段把 hidden 回给各段），
            # 只存一份就够；解码端每轮都要它当第一步的起点。
            torch.save({"logits": logits.detach().to("cpu").contiguous()},
                       Path(out_dir) / "logits.pt")
        t_exp = time.time() - t1
        sync()
        if int(os.environ.get("WORLD_SIZE", 1)) > 1:
            # 别让 rank 0 先回：解码端会立刻去读所有 rank 的文件，晚到的 rank 还没
            # 落盘就会被读成半截 zip。
            import torch.distributed as dist

            dist.barrier()
        return {"ok": True, "rank": rank, "n_tokens": int(state["n_tokens"]),
                "layer_begin": int(state["layer_begin"]),
                "layer_end": int(state["layer_end"]), "out_dir": out_dir,
                "matched": int(pc.last_matched), "tokens": tokens,
                # 交接的第一步就是 argmax 这份 logits，所以把它一起报出来：解码端
                # 可能一个 token 都不产（首个采样就是 EOS），那时只有这里能看出
                # 是预填充端的 logits 就不对，还是装回去之后才不对。
                "top1": int(logits.argmax()),
                "top1_val": float(logits.max()),
                "prefill_ms": round(t_pre * 1000, 1),
                "export_ms": round(t_exp * 1000, 1),
                "state_bytes": int(path.stat().st_size),
                "profile": report}

    def _pd_decode(self, req: dict) -> dict:
        """解码端：装回预填充端给的状态，然后接着解码。

        所有 rank 都装同一份合并状态（EP 下每个 rank 持全层，专家只是切片，
        激活/KV 是复制的），所以这里必须整组一起跑，和一次普通解码步一样。

        Args:
            req: ``out_dir``、完整 ``tokens``（用来核对长度）、``max_new``，
                可选 ``eos``。

        Returns:
            ``{ok, tokens, text, n_new, load_ms, adopt_ms, decode_ms,
            decode_tok_s, first_token_ms}``；失败时是 ``{ok: False, error}``。
        """
        pc = self.pc
        if pc is None:
            return {"ok": False,
                    "error": "pd_decode needs the single-stream prefix engine "
                             "(run without --max-num-seqs and with prefix cache)"}
        out_dir = str(req.get("out_dir") or "")
        tokens = list(req.get("tokens") or [])
        max_new = int(req.get("max_new", 16))
        _pd_trace = bool(os.environ.get("COFFIN_PD_TRACE"))
        if not out_dir:
            return {"ok": False, "error": "pd_decode needs out_dir"}
        if not tokens:
            return {"ok": False, "error": "pd_decode needs the prompt tokens"}
        t0 = time.time()
        rank = int(os.environ.get("RANK", 0))
        if _pd_trace:
            print(f"[pd] rank={rank} enter pos_tokens={len(tokens)} "
                  f"max_new={max_new} dir={out_dir}", flush=True)
        parts = [torch.load(str(p), map_location="cpu")
                 for p in sorted(Path(out_dir).glob("rank*.pt"))]
        logits = torch.load(str(Path(out_dir) / "logits.pt"),
                            map_location="cpu")["logits"]
        t_load = time.time() - t0
        if _pd_trace:
            print(f"[pd] rank={rank} load {t_load * 1000:.1f}ms "
                  f"parts={len(parts)}", flush=True)
        t1 = time.time()
        pc.adopt_merged(parts, logits, tokens)
        t_adopt = time.time() - t1
        if _pd_trace:
            print(f"[pd] rank={rank} adopt {t_adopt * 1000:.1f}ms "
                  f"pos={int(pc.model.pos1)}", flush=True)
        t2 = time.time()
        limit = float(req.get("step_limit_s", 120.0))
        # 解码端第一步采样的就是预填充端交过来的 logits；把它单独报出来，
        # 「一个 token 都没产」时才能分清是 EOS 提前收尾还是根本没开始。
        first_choice = int(pc.pending_logits.argmax())
        if _pd_trace:
            print(f"[pd] rank={rank} first_choice={first_choice}", flush=True)
        out: list[int] = []
        first_ms = None
        for nxt in pc.decode_iter(pc.pending_logits, max_new, eos=self.eos):
            if first_ms is None:
                first_ms = (time.time() - t2) * 1000
            out.append(nxt)
            if int(os.environ.get("RANK", 0)) == 0:
                print(f"[pd] step {len(out)} tok={nxt} "
                      f"t={(time.time() - t2) * 1000:.0f}ms", flush=True)
            if time.time() - t2 > limit:
                raise RuntimeError(
                    f"pd_decode exceeded {limit:.0f}s at token {len(out)}; "
                    "the decode side is not converging")
        t_dec = time.time() - t2
        return {"ok": True, "tokens": out, "text": self.tok.decode(out),
                "n_new": len(out), "n_parts": len(parts),
                "first_choice": first_choice,
                "load_ms": round(t_load * 1000, 1),
                "adopt_ms": round(t_adopt * 1000, 1),
                "decode_ms": round(t_dec * 1000, 1),
                "first_token_ms": round(first_ms, 1) if first_ms is not None else None,
                "decode_tok_s": round(len(out) / t_dec, 2) if t_dec else None}

    def _pd_decode_batch(self, req: dict) -> dict:
        """解码端开批：把若干份交接状态**按行**装进批处理引擎，然后一起解码。

        与 :meth:`_pd_decode` 的差别是状态装进哪个行：那条走单流前缀引擎
        （``self.pc``），行恒为 0；这里走批处理引擎，每份状态认领一个解码行，
        KV 写进该行的块表槽位、线性注意力递推态写进该行。两条路径因此不能
        共用同一个实例：开批时 ``self.pc`` 是 ``None``。

        装完之后这批序列以「已预填充 ``pos`` 个 token」的身份直接进解码循环，
        不再过调度器：块在装配阶段一次分够（prompt + ``max_new``），所以循环里
        不会有人回来要块。

        Args:
            req: ``items``（每项 ``{"dir": 状态目录, "tokens": prompt tokens,
                "max_new": 可选}``）、``max_new``（批默认值）；``eos`` 不生效，
                这里一律跑满 ``max_new``——吞吐测量不该被早停改变样本量。

        Returns:
            ``{ok, n, items[].tokens/text/n_new, adopt_ms, decode_ms,
            decode_tok_s, steps}``；失败时是 ``{ok: False, error}``。
        """
        eng = self.engine
        if eng is None or not eng.batching or eng.bm is None:
            return {"ok": False,
                    "error": "pd_decode_batch needs the batched engine "
                             "(run with --max-num-seqs > 1)"}
        items = list(req.get("items") or [])
        max_new = max(1, int(req.get("max_new", 32)))
        if not items:
            return {"ok": False, "error": "pd_decode_batch needs items"}
        runner, bm = eng.runner, eng.bm
        model, pool = runner.model, bm.pool
        rank = int(os.environ.get("RANK", 0))
        _trace = bool(os.environ.get("COFFIN_PD_TRACE"))
        _verify = bool(os.environ.get("COFFIN_PD_VERIFY"))
        device = model.pos.device

        def _say(tag: str) -> None:
            if _trace:
                print(f"[pdbatch] rank={rank} {tag}", flush=True)

        t0 = time.time()
        seqs: list[Sequence] = []
        for i, it in enumerate(items):
            out_dir = str(it.get("dir") or "")
            tokens = list(it.get("tokens") or [])
            if not out_dir or not tokens:
                return {"ok": False, "error": f"item {i} needs dir and tokens"}
            parts = [torch.load(str(p), map_location="cpu")
                     for p in sorted(Path(out_dir).glob("rank*.pt"))]
            logits = torch.load(str(Path(out_dir) / "logits.pt"),
                                map_location="cpu")["logits"]
            pos, linear, kv, rope_delta = merge_parts(parts, tokens, model, pool)
            n_new = max(1, int(it.get("max_new", max_new)))
            params = SamplingParams(max_tokens=n_new, ignore_eos=True,
                                    temperature=0.0)
            seq = Sequence(tokens, params)
            seq.status = SequenceStatus.RUNNING
            seq.dense = False
            seq.prefill_started = True
            row = runner._claim_row(seq)
            # 一次分够：prompt 的块 + 本次生成要写的块。解码循环里再要块就得
            # 打断整批，而这里拿不到别的可回收对象。
            span = pos + n_new
            bm.reserve((span + pool.bs - 1) // pool.bs)
            bm.ensure_blocks(seq, span)
            # 块表必须走模型自己的记账入口：``_assign_row_table`` 除了写池的槽位
            # 表，还更新它自己的去重缓存（``_row_tables``）。直接调
            # ``bm.assign`` 只写池，缓存留在上一轮的块表上，之后 ``set_rows``
            # 会认为「表没变」而跳过重建——池和缓存指向两张不同的表，解码读到
            # 的是上一个序列的槽位。这一步不是优化，是正确性。
            model._assign_row_table(row, seq.block_table)
            slots = pool.slots_for(torch.arange(pos, device=pool.pos2slot.device),
                                   row=row)
            for idx, (k, v, sk, sv) in kv.items():
                # 与单流同一条契约：导出是 [nkv, pos, hd]，池要 [pos, nkv, hd]。
                pool.write_range(
                    int(idx), slots,
                    k.to(pool.k.device).transpose(0, 1).contiguous(),
                    sk.to(pool.kscale.device).transpose(0, 1).contiguous(),
                    v.to(pool.v.device).transpose(0, 1).contiguous(),
                    sv.to(pool.vscale.device).transpose(0, 1).contiguous())
            states = {int(j): (st.to(device), conv.to(device))
                      for j, (st, conv) in linear.items()}
            model.restore_linear_states(states, row=row)
            model.pos[row:row + 1].fill_(pos)
            if rope_delta is not None:
                model.rope_delta[row] = int(rope_delta.reshape(-1)[0])
            seq.num_cached_tokens = pos
            seq.prefill_cursor = pos
            seq.num_scheduled_tokens = pos
            seq.prefill_logits = logits.to(device)
            seqs.append(seq)
            _say(f"row={row} pos={pos} blocks={len(seq.block_table)} item={i}")
            if _verify:
                self._verify_row(model, pool, pos, kv, linear, row)
        t_adopt = time.time() - t0

        t1 = time.time()
        finished: list[Sequence] = []
        for seq in seqs:
            tok = runner.sample(seq.prefill_logits, 0.0)
            if self._push(seq, tok):
                finished.append(seq)
        # 逐内核归因只能在这里做：批处理引擎不接受 ``profile`` 这个诊断 op（它要求
        # 单流引擎），而 EP 的归约是四个 rank 的锁步，进程外的 profiler 抓不到
        # 「本 rank 花了多少设备时间」。开关跟着请求走，所以同一批里只有要量的那一轮
        # 付 profiler 的钱。
        prof = None
        if req.get("profile"):
            prof = torch.profiler.profile(
                activities=profiler_activities(device=True))
            prof.__enter__()
        steps = 0
        try:
            while steps < max_new:
                active = [s for s in seqs if s not in finished]
                if not active:
                    break
                tokens = runner.decode(active)
                for seq, tok in zip(active, tokens):
                    if self._push(seq, tok):
                        finished.append(seq)
                steps += 1
        finally:
            if prof is not None:
                sync()
                prof.__exit__(None, None, None)
        if prof is not None:
            per = max(steps, 1)
            ka = prof.key_averages()
            total = sum(_self_device_us(r) for r in ka)
            # 同上：发射次数直接读 ``cudaLaunchKernel`` 那一条，别用设备侧条目计数去凑
            # （这个 fork 的 ``key_averages`` 会把内核事件重复计一份）。
            launch = next((r.count for r in ka if r.key.endswith("cudaLaunchKernel")), None)
            print(f"[pdprof] rank={rank} steps={per} rows={len(seqs)} "
                  f"total_us={total / per:.1f} "
                  f"launches/step={None if launch is None else launch // per} "
                  f"all={len(ka)}", flush=True)
            for r in sorted(ka, key=_self_device_us, reverse=True)[:22]:
                print(f"[pdprof] {_self_device_us(r) / per:9.1f}us "
                      f"calls/step={r.count // per:5d} {r.key[:56]}", flush=True)
        t_dec = time.time() - t1
        out_items = []
        for it, seq in zip(items, seqs):
            head = len(it["tokens"])
            new = seq.token_ids[head:]
            out_items.append({"tokens": new, "n_new": len(new),
                              "text": self.tok.decode(new),
                              "row": seq.row})
        for seq in seqs:
            bm.release(seq)
            runner.release_row(seq)
        total = sum(x["n_new"] for x in out_items)
        return {"ok": True, "n": len(seqs), "items": out_items,
                "adopt_ms": round(t_adopt * 1000, 1),
                "decode_ms": round(t_dec * 1000, 1),
                "steps": steps, "n_new": total,
                "decode_tok_s": round(total / t_dec, 2) if t_dec else None}

    @staticmethod
    def _push(seq: Sequence, tok: int) -> bool:
        """追加一个 token，返回这条序列是否已经跑到 ``max_tokens``。

        这里不借 ``LLMEngine._commit``：那条路会走 ``scheduler.finish``，而这条
        路径上的序列根本没经过调度器。早停条件只有长度一处，因为
        ``ignore_eos`` 恒为真——吞吐测量的样本量必须固定。

        Args:
            seq: 要推进的序列。
            tok: 本次采样出的 token。

        Returns:
            ``True`` 表示这条已经满了，应当退出批。
        """
        seq.append_token(tok)
        return seq.num_completion_tokens >= seq.params.max_tokens

    @staticmethod
    def _verify_row(model, pool, pos: int, kv: dict, linear: dict, row: int) -> None:
        """回读校验：池里第 ``row`` 行读回来的 KV / 循环态与刚写进去的是否一致。

        「输出复读」既可能是写错了（KV 没进池）也可能是读错了（槽位表指到别处），
        这两件事在输出上长得一模一样。这里把刚写的内容原路读回来比一遍，就能
        把两者分开。

        Args:
            model: 本实例的模型，用来取线性态参考行。
            pool: 池。
            pos: 写进去的位置数。
            kv: 刚写的 ``{全局池化层: (k, v, kscale, vscale)}``。
            linear: 刚写的 ``{全局线性层: (state, conv)}``。
            row: 写入的目标行。
        """
        for idx, (k, _, _, _) in kv.items():
            got = pool.gather(int(idx), pos, row=row)[0]
            bad = int((got.to("cpu") != k.to("cpu")).sum())
            print(f"[pdverify] kv layer={idx} row={row} pos={pos} "
                  f"mismatch={bad}/{int(k.numel())}", flush=True)
        for j, (st, _) in linear.items():
            ref = model.layers[int(j)].mix.state[row]
            bad = int((ref.to("cpu").to(st.dtype) != st.to("cpu")).sum())
            print(f"[pdverify] linear layer={j} row={row} "
                  f"mismatch={bad}/{int(st.numel())}", flush=True)


    def _verify_ab(self, req: dict) -> dict:
        """量一次整模型校验前向（``c`` 个候选 token）的融合开/关差异。

        ``COFFIN_DELTA_CHAIN`` 选择线性注意力的实现。无 graph 的 CoreX 路径会在每次
        replay 时重新执行 Python 分支；支持 graph capture 的路径则按分支分别捕获。
        两边从同一 prompt 与 token 位置开始，并在同一进程里交替测量。

        Args:
            req: 请求字典；``c`` 是校验宽度（2/4/8），``n`` 是每轮重放次数，
                ``prompt`` 可选，用来填 KV（校验位置紧跟它的末尾）。带 ``drafts``
                时改跑完整的投机步循环，见 :meth:`_spec_loop`。

        Returns:
            ``{ok, c, n, same_logits, maxdiff, chain_off: {...}, chain_on: {...}}``。
            每种写法报 host 提交与设备排空的 µs/次、kernel top rows 和目标 kernel。
        """
        if req.get("drafts") is not None:
            return self._spec_loop(req)
        c = int(req.get("c", 4))
        n = int(req.get("n", 30))
        ids = self.tok.encode(req.get("prompt") or "The quick brown fox")
        m = self.model
        if m._verify_graph is None or m.verify_c != c:
            os.environ["COFFIN_DELTA_CHAIN"] = "0"
            m.capture_verify(c)
        captured_mode = None

        def prepare(chain_on: bool) -> None:
            """选择指定分支并把相同输入铺进校验缓冲。"""
            nonlocal captured_mode
            os.environ["COFFIN_DELTA_CHAIN"] = "1" if chain_on else "0"
            # CoreX 没有 graph 时 replay 会重新执行 Python 分支；有 graph 才需按模式重捕获。
            if getattr(m._verify_graph, "captured", False) and captured_mode != chain_on:
                m._verify_graph = None
                sync()
                m.capture_verify(c)
                captured_mode = chain_on
            m.reset()
            logits = m.prefill(ids)
            base = int(m.pos1)
            tok = int(logits.argmax())
            m.verify_toks.fill_(tok)
            m.verify_pos.copy_(torch.arange(base, base + c, dtype=m.verify_pos.dtype,
                                            device=m.verify_pos.device))

        def replay(chain_on: bool) -> None:
            os.environ["COFFIN_DELTA_CHAIN"] = "1" if chain_on else "0"
            m._verify_graph.replay()

        # 逐位对拍：两边都从「重置 + 同一 prompt 预填充」出发，分别执行对应分支。
        outs = {}
        for chain_on in (False, True):
            prepare(chain_on)
            replay(chain_on)
            sync()
            outs[chain_on] = (m.verify_logits.clone(), m.verify_hidden.clone())
        same_logits = bool(torch.equal(outs[False][0], outs[True][0]))
        maxdiff = float((outs[False][0].float() - outs[True][0].float()).abs().max())

        def timeit(chain_on: bool) -> tuple[float, float]:
            """量一轮：host 侧从进循环到最后一个 launch 返回，设备侧到排空。"""
            for _ in range(3):
                replay(chain_on)
            sync()
            t0 = time.perf_counter()
            for _ in range(n):
                replay(chain_on)
            t1 = time.perf_counter()
            sync()
            t2 = time.perf_counter()
            return (t1 - t0) / n * 1e6, (t2 - t0) / n * 1e6

        def census(chain_on: bool, steps: int = 8) -> dict:
            """在一个独立窗口里数这次校验重放了多少个内核。

            profiler 会把墙钟拉长，所以它单独开窗，绝不和上面的干净窗口混用。
            """
            replay(chain_on)
            sync()
            with torch.profiler.profile(
                    activities=profiler_activities(device=True),
                    with_stack=False) as prof:
                for _ in range(steps):
                    replay(chain_on)
                sync()
            calls = 0
            rows = []
            for row in prof.key_averages():
                us = getattr(row, "self_device_time_total", None)
                if us is None:
                    us = getattr(row, "self_cuda_time_total", 0)
                if not us:
                    continue
                calls += int(row.count)
                rows.append({"kernel": str(row.key)[:56],
                             "calls": round(int(row.count) / steps, 1),
                             "us": round(float(us) / steps, 1)})
            rows.sort(key=lambda item: -item["us"])
            target_totals = {"gemv_m": {"calls": 0.0, "us": 0.0},
                             "moe_grouped_i8": {"calls": 0.0, "us": 0.0}}
            for item in rows:
                name = item["kernel"].lower()
                if any(token in name for token in
                       ("gemv_nk_i8_m", "gemv_nk_dense", "moe_grouped_i8_expert")):
                    group = target_totals["gemv_m"]
                    group["calls"] += item["calls"]
                    group["us"] += item["us"]
                if "moe_grouped_i8" in name:
                    group = target_totals["moe_grouped_i8"]
                    group["calls"] += item["calls"]
                    group["us"] += item["us"]
            target_totals = {name: {"calls": round(value["calls"], 1),
                                   "us": round(value["us"], 1)}
                             for name, value in target_totals.items()}
            target_rows = [item for item in rows if any(
                name in item["kernel"].lower() for name in
                ("gemv_nk_i8_m", "gemv_nk_dense", "moe_grouped_i8"))]
            return {"n_kernel_per_step": round(calls / steps, 1),
                    "rows": rows[:8], "targets": target_rows,
                    "target_totals": target_totals}

        def med(pairs, index: int) -> float:
            """两轮的中位数；两轮时就是平均，保留小数以便看点散布。"""
            values = sorted(pair[index] for pair in pairs)
            mid = len(values) // 2
            return (values[mid] if len(values) % 2 else 0.5 * (values[mid - 1] + values[mid]))

        # 交替两轮 capture 顺序，控制时钟与热状态带来的偏差。
        runs = {"chain_off": [], "chain_on": []}
        kernel_census = {}
        for order in ((False, True), (True, False)):
            for chain_on in order:
                prepare(chain_on)
                key = "chain_on" if chain_on else "chain_off"
                if key not in kernel_census:
                    kernel_census[key] = census(chain_on)
                runs[key].append(timeit(chain_on))

        os.environ["COFFIN_DELTA_CHAIN"] = "0"

        off = {"host_us": round(med(runs["chain_off"], 0), 1),
               "dev_us": round(med(runs["chain_off"], 1), 1),
               "launches_per_token_per_layer": 1,
               "kernels": kernel_census["chain_off"]}
        on = {"host_us": round(med(runs["chain_on"], 0), 1),
              "dev_us": round(med(runs["chain_on"], 1), 1),
              "launches_per_token_per_layer": 4,
              "kernels": kernel_census["chain_on"]}
        rank = os.environ.get("RANK", "0")
        for tag, row in (("chain=0", off), ("chain=1", on)):
            print(f"[verify] rank={rank} c={c} n={n} {tag} "
                  f"host_us={row['host_us']} dev_us={row['dev_us']} "
                  f"launch/token/layer={row['launches_per_token_per_layer']} "
                  f"n_kernel/step={row['kernels']['n_kernel_per_step']}",
                  flush=True)
            for item in row["kernels"]["rows"][:4]:
                print(f"[verify-row] rank={rank} {tag} calls={item['calls']} "
                      f"us={item['us']} {item['kernel']}", flush=True)
            for item in row["kernels"]["targets"]:
                print(f"[verify-target] rank={rank} {tag} calls={item['calls']} "
                      f"us={item['us']} {item['kernel']}", flush=True)
            print(f"[verify-family] rank={rank} {tag} "
                  f"{row['kernels']['target_totals']}", flush=True)
        m.reset()
        return {"ok": True, "c": c, "n": n, "graph": bool(self.graph),
                "same_logits": same_logits, "maxdiff": maxdiff,
                "chain_off": off, "chain_on": on,
                "host_delta_us": round(off["host_us"] - on["host_us"], 1),
                "dev_delta_us": round(off["dev_us"] - on["dev_us"], 1),
                "raw": {k: [[round(p[0], 1), round(p[1], 1)] for p in v]
                        for k, v in runs.items()}}

    def _spec_loop(self, req: dict) -> dict:
        """用外部草稿流跑一遍完整的 C 宽投机步循环，只量真实的一步。

        每一步都是 ``spec_step``：草稿进校验图、按接受前缀提交、其余从基态重放
        回滚。选哪种递推写法由 ``COFFIN_DELTA_CHAIN`` 定，所以同一份草稿流可以
        跑两遍做 A/B——两遍的 token 序列必须逐位相同，否则差异不是性能而是行为。

        Args:
            req: ``drafts`` 是外部草稿器的 token 流（按 ``k`` 个一组切给每一步），
                ``k`` 是每步草稿数（默认 3，即 C=4），``steps`` 是循环步数，
                ``mode`` 是 ``fused`` / ``chain``，``prompt`` 可选。

        Returns:
            ``{ok, mode, k, steps, tokens, accept, host_us_per_step,
            dev_us_per_step, raw}``；``tokens`` 是这套循环实际产出的 token。
        """
        drafts = list(req.get("drafts") or [])
        k = int(req.get("k", 3))
        steps = int(req.get("steps", len(drafts) // max(k, 1)))
        mode = "chain" if req.get("mode") == "chain" else "fused"
        os.environ["COFFIN_DELTA_CHAIN"] = "1" if mode == "chain" else "0"
        ids = self.tok.encode(req.get("prompt") or "The quick brown fox")
        m = self.model
        if m._verify_graph is None or m.verify_c != k + 1:
            m.capture_verify(k + 1)
        m.reset()
        logits = m.prefill(ids)
        m.n_drafted = m.n_accepted = m.n_spec_steps = 0
        out: list[int] = []
        host: list[float] = []
        dev: list[float] = []
        for step in range(steps):
            part = drafts[step * k:(step + 1) * k]
            if len(part) < k:
                break
            sync()
            t0 = time.perf_counter()
            toks, logits = m.spec_step(logits, k, draft_tokens=part)
            t1 = time.perf_counter()
            sync()
            t2 = time.perf_counter()
            out.extend(toks)
            host.append((t1 - t0) * 1e6)
            dev.append((t2 - t0) * 1e6)
        accept = dict(m.spec_stats)
        m.reset()
        os.environ["COFFIN_DELTA_CHAIN"] = "0"
        rank = os.environ.get("RANK", "0")
        print(f"[specloop] rank={rank} mode={mode} k={k} steps={len(host)} "
              f"host_us={round(sum(host) / max(len(host), 1), 1)} "
              f"dev_us={round(sum(dev) / max(len(dev), 1), 1)} "
              f"tokens={len(out)} accept_rate={accept.get('accept_rate')}", flush=True)
        return {"ok": True, "mode": mode, "k": k, "steps": len(host),
                "tokens": out, "accept": accept,
                "host_us_per_step": round(sum(host) / max(len(host), 1), 1),
                "dev_us_per_step": round(sum(dev) / max(len(dev), 1), 1),
                "raw": [[round(h, 1), round(d, 1)] for h, d in zip(host, dev)]}

