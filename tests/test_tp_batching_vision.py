"""TP4 并发判据、提交回调与视觉权重分片的静态契约。

Module: ``coffin/tests``。这里测的三件事都只在四卡上才会暴露，但判据本身是纯逻辑，
所以不需要加速卡：

* `_concurrent_parallel` 把 `tp` 判成并发的**唯一**前提是设备侧 P2P 归约已经起来
  （`parallel._p2p is not None`）。退回 Gloo 时必须回到串行，否则多个生成线程会把
  集合顺序交错开；
* `_run_request` 必须把 `on_submitted` 透传给 `handle` / `stream_chat`，否则广播
  循环的提交门永远等不到事件；
* `shard_weight` 对 `model.visual.` 一律原样返回。视觉塔是每卡完整一份、视觉侧没有
  归约，被切开的塔不会报错，只会让四张卡编码出不同的图像。

    python -m unittest discover -s tests -p "test_tp_batching_vision.py" -v
"""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest import mock

import support  # noqa: F401

import torch

import models.qwen35.parallel as parallel
from models.qwen35.parallel import shard_weight
from serving import runtime_transport as rt


class _FakeServer:
    """记录提交回调，并把请求回成一个可断言的结果。"""

    def __init__(self) -> None:
        self.submitted = 0
        self.seen: list[dict] = []

    def handle(self, req: dict, on_submitted=None) -> dict:
        if on_submitted is not None:
            on_submitted()
        self.submitted += 1
        self.seen.append(req)
        return {"ok": True, "op": req.get("op")}

    def stream_chat(self, req: dict, on_submitted=None):
        if on_submitted is not None:
            on_submitted()
        self.submitted += 1
        self.seen.append(req)
        yield {"type": "start"}
        yield {"type": "token", "text": "x"}


class ConcurrentGateTest(unittest.TestCase):
    """并发判据只看「生成期还碰不碰 gloo」。"""

    def _concurrent(self, mode: str, ctx) -> bool:
        with mock.patch.dict(os.environ, {"COFFIN_PARALLEL": mode}), \
                mock.patch.object(parallel, "_context", ctx):
            return rt._concurrent_parallel()

    def test_pp_and_ep_stay_concurrent(self):
        for mode in ("pp", "ep"):
            with self.subTest(mode=mode):
                self.assertTrue(self._concurrent(mode, SimpleNamespace(mode=mode)))

    def test_tp_needs_the_device_reduce(self):
        p2p = object()
        self.assertTrue(self._concurrent("tp", SimpleNamespace(mode="tp", _p2p=p2p)))
        self.assertFalse(self._concurrent("tp", SimpleNamespace(mode="tp", _p2p=None)))

    def test_tp_without_a_context_is_serial(self):
        """单卡（没有上下文）或退回 Gloo 时必须串行，这才是旧的正确行为。"""
        self.assertFalse(self._concurrent("tp", None))


class SubmitCallbackTest(unittest.TestCase):
    """提交门靠 `on_submitted`；它在两条入口上都得被调用。"""

    def test_handle_reports_submission(self):
        srv = _FakeServer()

        def _mark():
            marks.append(True)

        marks: list[bool] = []
        out = list(rt._run_request(srv, {"op": "generate"}, on_submitted=_mark))
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0], {"ok": True, "op": "generate"})
        self.assertEqual(marks, [True])

    def test_stream_reports_submission(self):
        srv = _FakeServer()
        marks: list[bool] = []
        events = list(rt._run_request(srv, {"op": "chat_stream"},
                                      on_submitted=lambda: marks.append(True)))
        self.assertEqual([e["type"] for e in events], ["start", "token"])
        self.assertEqual(marks, [True])


class VisionShardTest(unittest.TestCase):
    """视觉权重不分片：前缀判据必须挡在任何文本后缀规则之前。"""

    CFG = {"hidden_size": 2048, "num_attention_heads": 16,
           "linear_num_key_heads": 4, "linear_key_head_dim": 128,
           "linear_num_value_heads": 4, "linear_value_head_dim": 128}

    def test_visual_tensor_is_untouched(self):
        value = torch.zeros(4304, 1152)
        out = shard_weight("model.visual.blocks.3.mlp.linear_fc1.weight", value,
                           self.CFG, rank=1, world_size=4)
        self.assertIs(out, value)
        self.assertEqual(tuple(out.shape), (4304, 1152))

    def test_prefix_guard_beats_a_matching_suffix(self):
        """即使视觉键的名字撞上一条文本分片规则，也仍然原样返回。

        真实 checkpoint 的键是 ``mlp.linear_fc1`` / ``attn.proj``，今天撞不上；这条
        用例钉的是判据本身——将来塔里出现 ``.self_attn.o_proj`` 之类的名字时，切成
        四份不会报错，只会让四张卡各编码一段塔。
        """
        value = torch.zeros(1152, 1152)
        out = shard_weight("model.visual.blocks.0.self_attn.o_proj.weight", value,
                           self.CFG, rank=2, world_size=4)
        self.assertIs(out, value)
        self.assertEqual(tuple(out.shape), (1152, 1152))

    def test_text_down_projection_is_still_sharded(self):
        """对照组：文本的 K 轴分片不能被这一条顺手关掉。"""
        value = torch.zeros(2048, 4096)
        out = shard_weight("model.language_model.layers.0.mlp.down_proj.weight",
                           value, self.CFG, rank=1, world_size=4)
        self.assertEqual(tuple(out.shape), (2048, 1024))


if __name__ == "__main__":
    unittest.main()
