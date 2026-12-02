"""``cxrt.tt`` / ``cxrt.ttnn`` / ``cxrt.torchshim`` 的用例。

Module: ``coffin/tests``。三条主线：

1. 张量语义要和 torch 对齐到「模型层能直接换 import」的程度（形状、dtype、bf16
   舍入、``to`` 的位置参数、``split``/``cat`` 的返回形状）；
2. ``nn`` 半边要能把扁平点号键的权重灌进去（``state_dict`` / ``load_state_dict``）；
3. facade 装出来的模块名字面必须覆盖模型里真实用到的那些（``torch.nn.Module``、
   ``torch.nn.functional``、``torch.Tensor``），且全程不出现 torch。

存储换成 ``cxrt.xt`` 之后，期望值仍然由 numpy 算——但 numpy 只出现在**断言**这一侧，
被测的张量一行 numpy 都不碰，``.numpy()`` 是一条用于对拍的懒桥。

运行：``python -m unittest discover -s tests -p "test_cxrt_tt.py"``
"""

from __future__ import annotations

import os
import sys
import unittest

import numpy as np


class TensorTests(unittest.TestCase):
    """张量本身的行为。"""

    def setUp(self) -> None:
        from cxrt import tt
        from cxrt import xt

        self.tt = tt
        self.xt = xt

    def test_shape_dtype_device(self) -> None:
        """形状、dtype、设备读得回来；``data`` 是 ``xt.Array``。"""
        x = self.tt.zeros(2, 3, dtype=self.tt.bfloat16)
        self.assertEqual(x.shape, (2, 3))
        self.assertEqual(x.dtype, self.tt.bfloat16)
        self.assertEqual(x.numel(), 6)
        self.assertEqual(x.dim(), 2)
        self.assertEqual(x.size(1), 3)
        self.assertIsInstance(x.data, self.xt.Array)
        self.assertEqual(x.element_size(), 2)

    def test_fill_fast_path_matches_elementwise(self) -> None:
        """`fill_` 的尾部连续段快路径（memset / 定长循环）要与逐元素写入等价。

        覆盖三种形态：连续整块、非连续视图（只写视图内、不动邻居）、``-0.0``（
        ``== 0.0`` 但符号位不同，memset 会把它写成 ``+0.0``）。
        """
        import numpy as np

        tt = self.tt

        body = tt.tensor(np.arange(12, dtype="f4").reshape(3, 4))
        view = body[1, ::2]
        view.fill_(0.0)
        self.assertTrue(np.array_equal(body.numpy(), np.array(
            [[0, 1, 2, 3], [0, 5, 0, 7], [8, 9, 10, 11]], dtype="f4")))

        wide = tt.zeros(2, 5)
        wide.fill_(0.75)
        self.assertTrue(np.array_equal(wide.numpy(), np.full((2, 5), 0.75, dtype="f4")))

        neg = tt.zeros(3)
        neg.fill_(-0.0)
        self.assertTrue(np.all(np.signbit(neg.numpy())))
        self.assertFalse(np.any(np.signbit(tt.zeros(3).numpy())))

        half = tt.zeros(4, dtype=tt.bfloat16)
        half.fill_(0.1)
        out = half.numpy()
        self.assertTrue(np.all(out == out[0]))          # 四格一致
        self.assertLess(abs(float(out[0]) - 0.1), 1e-2)  # 落在 bf16 的 0.1 附近

    def test_dequant_fast_path_matches_elementwise(self) -> None:
        """int8 按行反量化的向量化快路径要与「逐元素乘 + RNE 窄化」逐位相同。

        覆盖：行宽是 8 的倍数、不是（走标量尾巴）、只有一列、以及 ``scale`` 是 NaN
        （bf16 转换要保住载荷的 ``|1`` 那一手）。
        """
        from cxrt.xt import dtype as D, ops
        from cxrt.xt.array import Array

        def bf16_bits(values: np.ndarray) -> bytes:
            u = np.asarray(values, dtype="f4").view("u4").astype("u8")
            mag = u & 0x7FFFFFFF
            out = np.where(mag > 0x7F800000,
                           ((u >> 16) | 1) & 0xFFFF,
                           ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF)
            return out.astype("u2").tobytes()

        rng = np.random.default_rng(11)
        for rows, cols in ((256, 2048), (13, 37), (5, 8), (3, 1)):
            q = rng.integers(-128, 128, size=(rows, cols), dtype="i1")
            s = (rng.random(rows).astype("f4") * 0.02 + 1e-4).astype("f4")
            qa = Array.from_buffer(bytearray(q.tobytes()), (rows, cols), D.I8)
            sa = Array.from_buffer(bytearray(s.tobytes()), (rows,), D.F32)
            got = ops.dequant_rows(qa, sa, D.BF16).contiguous_copy()
            self.assertEqual(bytes(got.mem),
                             bf16_bits(q.astype("f4") * s[:, None]), f"{rows}x{cols}")

        nan_scale = np.array([float("nan"), 1.0], dtype="f4")
        q = np.array([[1, -2, 3], [4, 5, 6]], dtype="i1")
        qa = Array.from_buffer(bytearray(q.tobytes()), (2, 3), D.I8)
        sa = Array.from_buffer(bytearray(nan_scale.tobytes()), (2,), D.F32)
        got = ops.dequant_rows(qa, sa, D.BF16).contiguous_copy()
        want = bf16_bits(q.astype("f4") * nan_scale[:, None])
        self.assertEqual(bytes(got.mem), want)  # NaN 保载荷（|1 那一手）

    def test_matmul_nk_matches_dequant_then_matmul(self) -> None:
        """nk 点积 GEMM（int8 权重 + 行标尺）与「先反量化再乘」按容差一致。

        覆盖 decode 的 ``1xK``、扎根多行的 prefill、行宽不是 8 的倍数，以及 bf16
        输出（末位一次 RNE，比 bf16 权重 GEMM 更准，不是逐位相同）。
        """
        from cxrt.xt import dtype as D, ops
        from cxrt.xt.array import Array

        rng = np.random.default_rng(23)
        for rows, n, k, out_name in ((1, 1024, 2048, "bf16"), (5, 256, 512, "bf16"),
                                     (37, 13, 9, "f32")):
            a = (rng.random((rows, k)).astype("f4") - 0.5) * 2
            q = rng.integers(-127, 128, size=(n, k), dtype="i1")
            s = (rng.random(n).astype("f4") * 0.02 + 1e-4).astype("f4")
            aa = Array.from_buffer(bytearray(a.tobytes()), (rows, k), D.F32)
            qa = Array.from_buffer(bytearray(q.tobytes()), (n, k), D.I8)
            sa = Array.from_buffer(bytearray(s.tobytes()), (n,), D.F32)
            out = ops.matmul_nk(aa, qa, sa)
            got = np.frombuffer(bytes(out.contiguous_copy().mem), dtype="f4").reshape(rows, n)
            want = (a.astype("f8") @ (q.astype("f8") * s.astype("f8")[:, None]).T)
            scale = np.abs(want).max()
            self.assertLess(np.abs(got - want).max() / scale, 2e-2 if out_name == "bf16" else 1e-5,
                            f"{rows}x{n}x{k}")

    def test_nk_gemv_is_one_pass_over_int8(self) -> None:
        """单行 nk 点积走内核时，一遍 2048x1024 的 GEMV 应该在毫秒级。

        这不是精度用例，是把「权重留 int8、标尺进 GEMM」这件事钉住：老路径要先折出
        2 GB bf16 再乘，单行 decode 根本没有摊销的机会。
        """
        import time

        from cxrt.xt import dtype as D, kernel, ops
        from cxrt.xt.array import Array

        if kernel.native() is None:
            self.skipTest("no native kernel")
        rng = np.random.default_rng(7)
        k, n = 2048, 1024
        a = Array.from_buffer(bytearray((rng.random(k).astype("f4")).tobytes()), (k,), D.F32)
        q = Array.from_buffer(bytearray(rng.integers(-127, 128, size=(n, k), dtype="i1").tobytes()),
                              (n, k), D.I8)
        s = Array.from_buffer(bytearray((rng.random(n).astype("f4")).tobytes()), (n,), D.F32)
        ops.matmul_nk(a, q, s)                       # 预热（首次调用会编库）
        # 取三批里最快的一批：判据要的是「有没有走点积内核」，不能被别的负载抖动带跑。
        best = None
        for _ in range(3):
            start = time.perf_counter()
            for _ in range(10):
                ops.matmul_nk(a, q, s)
            span = time.perf_counter() - start
            best = span if best is None else min(best, span)
        # 走通用 double 慢路径时同一条 GEMV 实测 23 ms（SSE2 档，每个元素一次 xt_load）。
        self.assertLess(best / 10, 0.02)

    def test_isa_tier_goes_into_cache_key(self) -> None:
        """指令集档次必须进缓存键，否则共享缓存目录会把 AVX2 库喂给 SSE2 机器。

        只认 ``sse2`` / ``avx2`` 两档（AVX-512 不在目标里），``XT_ISA`` 可强制降档。
        """
        from cxrt.xt import kernel

        self.assertIn(kernel._isa_tag(), ("sse2", "avx2"))
        tag = kernel._isa_tag()
        name = kernel._library_path().name
        self.assertTrue(name.endswith(f"-{tag}.dll") or name.endswith(f"-{tag}.so"), name)
        os.environ["XT_ISA"] = "avx2" if tag == "sse2" else "sse2"
        try:
            other = kernel._library_path().name
        finally:
            os.environ.pop("XT_ISA", None)
        self.assertNotEqual(name, other)
        self.assertEqual(kernel._isa_tag(), tag)

    def test_bf16_rounding_is_not_identity(self) -> None:
        """bf16 必须真的按 8 位尾数舍入，否则 dtype 只是个标签。

        bf16 的尾数是 7 位显式（8 位有效），所以在 1.0 附近的步长是
        ``2^-7 = 0.0078125``：``1.00390625``（``1 + 2^-8``，正好半格）会被舍成 1.0；
        而 ``1.0078125`` 恰好落在格点上，不该被动。
        """
        values = np.array([1.0078125, 0.1, 12345.678], dtype=np.float32)
        x = self.tt.tensor(values, dtype=self.tt.bfloat16)
        dense = self.tt.tensor(values, dtype=self.tt.float32)
        self.assertNotEqual(float(x[1]), float(dense[1]))
        self.assertEqual(float(x[0]), 1.0078125)
        halfway = self.tt.tensor(np.array([1.00390625], dtype=np.float32),
                                 dtype=self.tt.bfloat16)
        self.assertEqual(float(halfway[0]), 1.0)

    def test_to_accepts_positional_dtype_and_device(self) -> None:
        """``to`` 的位置参数、字符串与关键字三种写法都要认。"""
        x = self.tt.ones(2, 2)
        self.assertEqual(x.to(self.tt.bfloat16).dtype, self.tt.bfloat16)
        self.assertEqual(x.to("bfloat16").dtype, self.tt.bfloat16)
        self.assertEqual(x.to(dtype=self.tt.float16).dtype, self.tt.float16)
        self.assertEqual(x.to("cuda:0").device, self.tt.device("cuda", 0))

    def test_arithmetic_promotes_like_torch(self) -> None:
        """类型推进按 torch 的规则：bf16 与 fp32 混合得 fp32，标量不抬 dtype。"""
        a = self.tt.ones(2, 2, dtype=self.tt.bfloat16)
        b = self.tt.ones(2, 2, dtype=self.tt.float32)
        self.assertEqual((a + b).dtype, self.tt.float32)
        self.assertEqual((a + a).dtype, self.tt.bfloat16)
        self.assertEqual((b + 1.0).dtype, self.tt.float32)

    def test_matmul_matches_numpy(self) -> None:
        """矩阵乘与 numpy 一致，含三维批。"""
        rng = np.random.default_rng(0)
        a = self.tt.tensor(rng.standard_normal((2, 3), dtype=np.float32))
        b = self.tt.tensor(rng.standard_normal((3, 4), dtype=np.float32))
        self.assertTrue(np.allclose((a @ b).numpy(), a.numpy() @ b.numpy(), atol=1e-6))
        p = self.tt.tensor(rng.standard_normal((2, 5, 3), dtype=np.float32))
        q = self.tt.tensor(rng.standard_normal((2, 3, 4), dtype=np.float32))
        self.assertTrue(np.allclose(self.tt.bmm(p, q).numpy(),
                                    np.matmul(p.numpy(), q.numpy()), atol=1e-5))

    def test_softmax_rows_sum_to_one(self) -> None:
        """softmax 沿最后一维归一。"""
        x = self.tt.tensor(np.array([[1.0, 2.0, 3.0]], dtype=np.float32))
        out = x.softmax(dim=-1)
        self.assertAlmostEqual(float(out.sum()), 1.0, places=6)

    def test_split_and_chunk_carry_remainder(self) -> None:
        """``split`` 按长度切、``chunk`` 均分时余数进最后一块。"""
        x = self.tt.arange(10)
        parts = self.tt.split(x, 3)
        self.assertEqual([p.shape for p in parts], [(3,), (3,), (3,), (1,)])
        self.assertEqual(len(self.tt.chunk(x, 4)), 4)

    def test_cat_and_stack(self) -> None:
        """拼接与堆叠的形状。"""
        a = self.tt.zeros(2, 3)
        b = self.tt.ones(2, 3)
        self.assertEqual(self.tt.cat([a, b], dim=0).shape, (4, 3))
        self.assertEqual(self.tt.cat([a, b], dim=1).shape, (2, 6))
        self.assertEqual(self.tt.stack([a, b], dim=0).shape, (2, 2, 3))

    def test_where_and_nonzero(self) -> None:
        """三参选择与单参 ``nonzero``。"""
        cond = self.tt.tensor(np.array([[True, False]], dtype=bool_()))
        out = self.tt.where(cond, self.tt.ones(1, 2), self.tt.zeros(1, 2))
        self.assertEqual(float(out[0, 0]), 1.0)
        self.assertEqual(float(out[0, 1]), 0.0)
        idx = self.tt.nonzero(self.tt.tensor(np.array([0, 1, 0, 2], dtype=np.int8)))
        self.assertEqual(idx.shape, (2, 1))
        self.assertEqual(int(idx[0, 0]), 1)

    def test_getitem_and_view_share_semantics(self) -> None:
        """切片、``view``、``reshape`` 的结果形状与内容。"""
        x = self.tt.arange(12).reshape(3, 4)
        self.assertEqual(x[1].shape, (4,))
        self.assertEqual(x[:, 2].shape, (3,))
        self.assertEqual(x.view(2, 6).shape, (2, 6))
        self.assertEqual(float(x[2, 3].item()), 11.0)

    def test_views_alias_and_copies_do_not(self) -> None:
        """视图共享地址，拷贝不共享——``ops/norm.py`` 就是靠这个判断的。"""
        x = self.tt.tensor(np.arange(12, dtype=np.float32).reshape(3, 4))
        self.assertEqual(x.reshape(-1).data_ptr(), x.data_ptr())
        self.assertEqual(x.transpose(0, 1).data_ptr(), x.data_ptr())
        self.assertNotEqual(x.clone().data_ptr(), x.data_ptr())
        self.assertEqual(int(x.stride(-1)), 1)
        self.assertFalse(x.transpose(0, 1).is_contiguous())

    def test_diagonal_is_a_writable_view(self) -> None:
        """``diagonal`` 写回去要落在原张量上（``ops/delta.py`` 依赖这一点）。"""
        x = self.tt.tensor(np.zeros((3, 3), dtype=np.float32))
        x.diagonal().add_(1.0)
        self.assertEqual(np.trace(x.numpy()), 3.0)

    def test_masked_fill_and_index_select(self) -> None:
        """掩码填值与按索引取值。"""
        x = self.tt.ones(2, 2)
        mask = self.tt.tensor(np.array([[True, False], [False, True]], dtype=bool_()))
        out = x.masked_fill(mask, 0.0)
        self.assertEqual(out.tolist(), [[0.0, 1.0], [1.0, 0.0]])
        table = self.tt.arange(6).reshape(3, 2)
        picked = table.index_select(0, self.tt.tensor(np.array([2, 0], dtype=np.int64)))
        self.assertEqual(picked.tolist(), [[4.0, 5.0], [0.0, 1.0]])

    def test_sort_and_topk(self) -> None:
        """排序给的是稳定下标，``topk`` 取前 k 个。"""
        x = self.tt.tensor(np.array([[3.0, 1.0, 2.0]], dtype=np.float32))
        values, indices = x.sort(dim=-1)
        self.assertEqual(values.tolist(), [[1.0, 2.0, 3.0]])
        self.assertEqual(indices.tolist(), [[1, 2, 0]])
        top, where = self.tt.topk(x, 2, dim=-1)
        self.assertEqual(top.tolist(), [[3.0, 2.0]])
        self.assertEqual(where.tolist(), [[0, 2]])

    def test_unfold_is_a_view(self) -> None:
        """``unfold`` 是视图：卷积三出口不付展开的拷贝代价。"""
        x = self.tt.tensor(np.arange(12, dtype=np.float32).reshape(6, 2))
        window = x.unfold(0, 3, 1)
        self.assertEqual(window.shape, (4, 2, 3))
        self.assertEqual(window.data_ptr(), x.data_ptr())


class ModuleTests(unittest.TestCase):
    """``nn`` 半边的行为。"""

    def setUp(self) -> None:
        from cxrt import ttnn

        self.nn = ttnn

    def test_linear_forward_and_shapes(self) -> None:
        """``Linear`` 的权重按 ``[out, in]`` 布局，前向是 ``x @ W^T + b``。"""
        from cxrt import tt

        lin = self.nn.Linear(4, 2, bias=True)
        w = np.arange(8, dtype=np.float32).reshape(2, 4)
        lin.weight.copy_(tt.tensor(w))
        lin.bias.copy_(tt.tensor(np.array([1.0, -1.0], dtype=np.float32)))
        x = tt.ones(3, 4)
        out = lin(x)
        want = np.ones((3, 4), np.float32) @ w.T + np.array([1.0, -1.0], np.float32)
        self.assertEqual(out.shape, (3, 2))
        self.assertTrue(np.allclose(out.numpy(), want, atol=1e-5))

    def test_embedding_lookup(self) -> None:
        """查表按 id 取行。"""
        from cxrt import tt

        emb = self.nn.Embedding(5, 3)
        emb.weight.copy_(tt.tensor(np.arange(15, dtype=np.float32).reshape(5, 3)))
        out = emb(tt.tensor(np.array([2, 0], dtype=np.int64)))
        self.assertEqual(out.tolist(), [[6.0, 7.0, 8.0], [0.0, 1.0, 2.0]])

    def test_state_dict_uses_dotted_keys(self) -> None:
        """``state_dict`` 的键是点号扁平的，与 checkpoint 命名一致。"""
        outer = self.nn.Module()
        outer.blk = self.nn.Linear(2, 2)
        keys = sorted(outer.state_dict())
        self.assertEqual(keys, ["blk.bias", "blk.weight"])

    def test_load_state_dict_writes_through(self) -> None:
        """灌权重写进 ``Parameter`` 的底层数组，而不是换对象。"""
        from cxrt import tt

        lin = self.nn.Linear(2, 2)
        target = lin.weight
        payload = {"weight": tt.ones(2, 2), "bias": tt.zeros(2)}
        result = lin.load_state_dict(payload)
        self.assertEqual(result.missing_keys, [])
        self.assertIs(lin.weight, target)
        self.assertEqual(lin.weight.tolist(), [[1.0, 1.0], [1.0, 1.0]])

    def test_module_getattr_reaches_submodule(self) -> None:
        """子模块挂上后按名字取得到。"""
        blk = self.nn.Module()
        blk.attn = self.nn.Linear(2, 2)
        self.assertEqual(blk.attn.weight.shape, (2, 2))

    def test_dequant_matches_f32_then_cast(self) -> None:
        """融合反量化与「先 f32 乘、再窄化」逐位相同（权重落地靠这条）。"""
        import numpy as np

        from cxrt import dense_weights, tt

        rng = np.random.default_rng(5)
        rows, cols = 37, 129
        q = rng.integers(-128, 127, size=(rows, cols))
        s = rng.random(rows)
        weight = tt.tensor(q, dtype=tt.int8)
        scale = tt.tensor(s.astype("f4"), dtype=tt.float32)
        got = dense_weights.dequantize(weight, scale)
        want = tt.tensor((q.astype("f4") * s.astype("f4")[:, None]), dtype=tt.bfloat16)
        self.assertTrue(np.array_equal(got.numpy(), want.numpy()))

    def test_dequant_stack_keeps_expert_axis(self) -> None:
        """MoE 专家栈 ``[E, N, K]`` 按 ``[E, N]`` 标尺反量化，结果与逐个专家折一致。"""
        import numpy as np

        from cxrt import dense_weights, tt

        rng = np.random.default_rng(6)
        experts, rows, cols = 4, 9, 33
        q = rng.integers(-128, 127, size=(experts, rows, cols))
        s = rng.random((experts, rows))
        weight = tt.tensor(q, dtype=tt.int8)
        scale = tt.tensor(s.astype("f4"), dtype=tt.float32)
        got = dense_weights.dequantize(weight, scale)
        self.assertEqual(tuple(got.shape), (experts, rows, cols))
        want = tt.tensor(q.astype("f4") * s.astype("f4")[:, :, None], dtype=tt.bfloat16)
        self.assertTrue(np.array_equal(got.numpy(), want.numpy()))
        # 与"每个专家单独按二维折"逐位相同：折平的顺序不能把 E 与 N 弄串。
        for e in range(experts):
            one = dense_weights.dequantize(weight[e], scale[e])
            self.assertTrue(np.array_equal(one.numpy(), want.numpy()[e]))

    def test_pad_where_masked_fill_on_broadcast_mask(self) -> None:
        """补边 / 选择 / 原地填都要按 numpy 的广播与写入语义走。"""
        import numpy as np

        from cxrt import tt, ttnn

        body = tt.tensor(np.arange(24, dtype="f4").reshape(2, 3, 4))
        cases = [((1, 2), ((0, 0), (0, 0), (1, 2)),
                  (1, 2, 3, 4), ((0, 0), (3, 4), (1, 2)))]
        for left, deep_l, right, deep_r in cases:
            got = ttnn.pad(body, left, value=-2.0)
            self.assertTrue(np.array_equal(got.numpy(),
                                           np.pad(body.numpy(), deep_l, constant_values=-2.0)))
            got = ttnn.pad(body, right, value=-2.0)
            self.assertTrue(np.array_equal(got.numpy(),
                                           np.pad(body.numpy(), deep_r, constant_values=-2.0)))

        mask = (tt.arange(8) > 3)[None, None, :]
        scores = tt.ones(2, 3, 8)
        scores.masked_fill_(mask, -9.0)
        self.assertTrue(np.array_equal(
            scores.numpy(), np.where(np.broadcast_to(mask.numpy(), (2, 3, 8)),
                                     -9.0, 1.0)))
        picked = tt.where(mask, body[0, 0, :1].reshape(1, 1, 1), scores)
        self.assertTrue(np.array_equal(
            picked.numpy(), np.where(mask.numpy(), body.numpy()[0, 0, 0], scores.numpy())))

    def test_tolist_item_keep_integer_types(self) -> None:
        """``tolist`` / ``item`` 的 Python 类型要跟着 dtype 走。

        整型返回 ``int``、布尔返回 ``bool``：MoE 路由把 ``unique(index).tolist()`` 的
        元素直接当下标用，给 ``float`` 就会在 ``stack[3.0]`` 上炸掉。
        """
        from cxrt import tt

        idx = tt.tensor([4, 2, 4], dtype=tt.int64)
        self.assertEqual(tt.unique(idx).tolist(), [2, 4])
        self.assertIsInstance(tt.unique(idx).tolist()[0], int)
        self.assertIsInstance(tt.tensor([0.1, 0.9]).argmax().item(), int)
        flags = tt.tensor([True, False])
        self.assertEqual(flags.tolist(), [True, False])
        self.assertIsInstance(flags[0].item(), bool)
        self.assertIsInstance(tt.tensor([1.5]).tolist()[0], float)

    def test_list_index_selects_rows(self) -> None:
        """``a[[0, 2]]`` 是沿第 0 维挑行（torch/numpy 都是这条），赋值同理。"""
        import numpy as np

        from cxrt import tt

        body = tt.arange(24, dtype=tt.float32).reshape(4, 6)
        self.assertTrue(np.array_equal(body[[0, 2]].numpy(), body.numpy()[[0, 2]]))
        self.assertEqual(body[[1]].shape, (1, 6))
        cache = tt.zeros(3, 4)
        cache[[0, 2]] = tt.ones(2, 4)
        self.assertTrue(np.array_equal(cache.numpy(),
                                       np.array([[1, 1, 1, 1], [0, 0, 0, 0], [1, 1, 1, 1]],
                                                dtype="f4")))

    def test_setitem_into_slice_writes_through(self) -> None:
        """往切片视图里赋值要落到底层存储上，即使这个视图本身不连续。

        缓存（``kcache[:, p0:p1] = ...``）就靠这条：切片沿中间维，整块不连续，
        但每一行仍是连续的。
        """
        from cxrt import tt

        cache = tt.zeros(4, 16, 256)
        block = tt.ones(4, 5, 256)
        cache[:, 3:8] = block
        body = cache.numpy()
        self.assertEqual(float(body.sum()), 4.0 * 5 * 256)
        self.assertTrue((body[:, 3:8, :] == 1.0).all())
        self.assertTrue((body[:, :3, :] == 0.0).all())

        grid = tt.arange(12, dtype=tt.float32).reshape(3, 4)
        grid[:, 1:3] = 0
        self.assertEqual(grid.tolist(),
                         [[0.0, 0.0, 0.0, 3.0],
                          [4.0, 0.0, 0.0, 7.0],
                          [8.0, 0.0, 0.0, 11.0]])

    def test_functional_pad_matches_torch_order(self) -> None:
        """``F.pad`` 的 ``(left, right, ...)`` 顺序按维度由内向外。"""
        from cxrt import tt

        x = tt.ones(2, 3)
        out = self.nn.functional.pad(x, (1, 2))
        self.assertEqual(out.shape, (2, 6))
        out2 = self.nn.functional.pad(x, (0, 0, 1, 1))
        self.assertEqual(out2.shape, (4, 3))

    def test_gelu_matches_reference(self) -> None:
        """GELU 的 tanh 近似与精确式都要与 numpy 的参考值对上。"""
        from cxrt import tt

        values = np.array([[-2.0, -0.5, 0.0, 0.5, 2.0]], dtype=np.float32)
        x = tt.tensor(values, dtype=tt.float32)
        approx = self.nn.functional.gelu(x, approximate="tanh").numpy()
        exact = self.nn.functional.gelu(x, approximate="none").numpy()
        c = np.sqrt(2.0 / np.pi)
        want_tanh = 0.5 * values * (1.0 + np.tanh(c * (values + 0.044715 * values ** 3)))
        want_exact = 0.5 * values * (1.0 + np.vectorize(__import__("math").erf)(
            values / np.sqrt(2.0)))
        self.assertTrue(np.allclose(approx, want_tanh, atol=1e-6))
        self.assertTrue(np.allclose(exact, want_exact, atol=1e-6))

    def test_rms_norm_matches_reference(self) -> None:
        """``F.rms_norm`` 与 fp32 的参考实现一致。"""
        from cxrt import tt

        values = np.random.default_rng(3).standard_normal((4, 8), dtype=np.float32)
        gain = np.linspace(0.5, 1.5, 8, dtype=np.float32)
        x = tt.tensor(values, dtype=tt.bfloat16)
        out = self.nn.functional.rms_norm(x, tt.tensor(gain, dtype=tt.bfloat16)).numpy()
        body = x.numpy()
        want = body / np.sqrt(np.mean(body * body, axis=-1, keepdims=True) + 1e-6) * gain
        self.assertTrue(np.allclose(out, want, atol=1e-2, rtol=1e-2))


class FacadeTests(unittest.TestCase):
    """装出来的 torch 形状模块。"""

    def test_facade_exposes_nn_and_functional(self) -> None:
        """``torch.nn`` / ``torch.nn.functional`` / ``torch.Tensor`` 都在。"""
        from cxrt import torchshim as torch

        self.assertTrue(callable(torch.zeros))
        self.assertTrue(callable(torch.cat))
        self.assertEqual(torch.nn.Module.__name__, "Module")
        self.assertTrue(callable(torch.nn.functional.pad))
        self.assertTrue(callable(torch.nn.functional.silu))
        self.assertEqual(torch.F.pad, torch.nn.functional.pad)
        self.assertIs(torch.Tensor, __import__("cxrt.tt", fromlist=["Tensor"]).Tensor)

    def test_dtype_names_match_torch_spelling(self) -> None:
        """dtype 名字按 torch 的写法提供，模型里的 ``dtype=`` 常量不用改。"""
        from cxrt import torchshim as torch

        for name in ("float32", "float16", "bfloat16", "int8", "int32", "int64",
                     "bool", "long", "half"):
            self.assertTrue(hasattr(torch, name), name)

    def test_no_torch_leaks_in(self) -> None:
        """整条导入路径上不许把 torch 拉进 ``sys.modules``。"""
        from cxrt import torchshim  # noqa: F401 - 触发导入

        self.assertNotIn("torch", sys.modules)


def bool_() -> np.dtype:
    """numpy 的 bool 类型（避免与 ``cxrt.tt.bool`` 的名字冲突）。"""
    return np.dtype(np.bool_)


if __name__ == "__main__":                                  # pragma: no cover
    unittest.main()
