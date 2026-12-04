"""Qwen3.5-9B 文本塔（MOSS-Image 的文本条件），纯 cxrt 实现。

Module: ``coffin/models/mossimage``。

结构照官方 ``Qwen3_5TextModel`` 的文本半边：32 层，``layer_types`` 按
``[linear, linear, linear, full]`` 循环（24 层门控 delta、8 层 GQA），末尾一层
RMSNorm。三种 mixer 的算子顺序与 ``moss-golden/engine/textenc.py``（已与官方
逐位对拍过的那份 torch 基准）逐项一致，所以这里可以直接拿它对拍。

Constraints:
    * **归一化权重是零中心的**：checkpoint 里的 ``input_layernorm.weight`` 量级在
      0.03 上下，真增益是 ``1 + w``（装载时 ``rt.gain_of`` 一次算掉）。当成普通增益
      乘会让每层 pre-norm 输出被压掉 95%，文本条件变成噪声级——那就是「拼贴图」那个
      bug。GDN 内部的 ``norm.weight`` 是普通权重（量级 0.88），不能一起加 1。
    * ``q_proj`` 的输出是 ``[head: q(hd) | gate(hd)]`` 交织，装载时按头拆成两份稠密
      权重（``/q`` / ``/gate``）。不在 GEMM 上收间距输出：``cxrt/linalg.py`` 有意不吃
      ``ldc``。
    * GDN 的递推在**逐 token**上做（``coffin_delta`` 是单步算子）。36 个 token × 24
      层 = 864 次发射，每次都是 ``[32, 128, 128]`` 的小网格；走分块预填充那条
      （``delta_normed_seq``）要先立块表契约，等这个引擎跑稳再说。
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from cxrt import Array, BF16, F32, I32
from cxrt.dtypes import bf16_to_f32
from models.mossimage.rt import Eng, Shards, gain_of, to_bf16


def _inv_freq(theta: float, half: int) -> np.ndarray:
    """partial RoPE 的逆频率 ``theta^(-i/half)``，``i = 0..half-1``。

    Args:
        theta: rope 底数。
        half: 频率个数（= rotary_dim / 2）。

    Returns:
        ``[half]`` fp64。
    """
    return 1.0 / (theta ** (np.arange(half, dtype=np.float64) / half))


class TextTower:
    """文本塔：权重常驻设备，``forward`` 吃 token id 出最后一层隐状态。

    Attributes:
        cfg: ``text_config`` 的字典。
        dtype: 激活 dtype（bf16）。
    """

    def __init__(self, eng: Eng, path: str | Path, verbose: bool = True) -> None:
        """装载 ``language_model.*`` 的全部权重。

        Args:
            eng: 算子面。
            path: ``text_encoder`` 目录（含 ``config.json`` 与分片）。
            verbose: 打印装载摘要。
        """
        self.eng = eng
        cfg = json.loads((Path(path) / 'config.json').read_text())['text_config']
        self.cfg = cfg
        self.hidden = int(cfg['hidden_size'])
        self.nh = int(cfg['num_attention_heads'])
        self.nkv = int(cfg['num_key_value_heads'])
        self.hd = int(cfg['head_dim'])
        self.nk = int(cfg['linear_num_key_heads'])
        self.nv = int(cfg['linear_num_value_heads'])
        self.dk = int(cfg['linear_key_head_dim'])
        self.dv = int(cfg['linear_value_head_dim'])
        self.rot = int(self.hd * float(cfg['rope_parameters']['partial_rotary_factor']))
        self.theta = float(cfg['rope_parameters']['rope_theta'])
        self.eps = float(cfg.get('rms_norm_eps', 1e-6))
        self.inter = int(cfg['intermediate_size'])
        self.kinds = list(cfg['layer_types'])

        sh = eng.shards(path)
        t0 = time.time()
        # 词表 248320×4096 bf16 占 1.9 GiB 显存，每次仅查几十个 token；留宿主 memmap
        # 按 id 切片后上传几百 KB，省掉约 2 GiB 显存和 ~1.5 s 装载时间。
        self._embed_sh = sh
        self._embed_host = sh.raw('language_model.embed_tokens.weight')
        self.final_gain = eng.to_dev(gain_of(sh.raw('language_model.norm.weight')), BF16,
                                     exact=True)
        self.layers = self._load_all_layers(sh)
        sh.close_files()
        if verbose:
            n = sum(a.numel for L in self.layers for a in L.values() if isinstance(a, Array))
            print(f'[text] {len(self.layers)} layers, {n / 1e9:.2f}B 权重, '
                  f'{time.time() - t0:.1f}s', flush=True)

    def _load_all_layers(self, sh: Shards) -> list[dict[str, Any]]:
        """双缓冲流式把全部 32 层权重装进精确分配的设备显存。"""
        tasks = []
        layers: list[dict[str, Any]] = []
        q_splits: list[tuple[int, str]] = []
        for i in range(len(self.kinds)):
            p = f'language_model.layers.{i}.'
            kind = 'linear' if self.kinds[i].startswith('linear') else 'full'
            w: dict[str, Any] = {'kind': kind}
            layers.append(w)

            def add_raw(layer_idx: int, tag: str, name: str, dtype=BF16) -> None:
                path_f, off, shape, _, _ = sh.meta(name)
                tasks.append(((layer_idx, tag), shape, dtype,
                              lambda dst, _n=name: sh.pread_bytes(_n, dst),
                              (str(path_f), off, 0), None))

            def add_gain(layer_idx: int, tag: str, name: str) -> None:
                path_f, off, shape, _, _ = sh.meta(name)

                def _fn(dst: np.ndarray, _n=name) -> None:
                    raw = sh.pread_array(_n)
                    g = gain_of(raw)
                    dst[:] = g.view(np.uint8).reshape(-1)

                tasks.append(((layer_idx, tag), shape, BF16, _fn, (str(path_f), off, 0), None))

            add_gain(i, 'ln1', p + 'input_layernorm.weight')
            add_gain(i, 'ln2', p + 'post_attention_layernorm.weight')
            if kind == 'linear':
                q = 'linear_attn.'
                add_raw(i, 'qkv', p + q + 'in_proj_qkv.weight')
                add_raw(i, 'z', p + q + 'in_proj_z.weight')
                add_raw(i, 'b', p + q + 'in_proj_b.weight')
                add_raw(i, 'a', p + q + 'in_proj_a.weight')
                conv_dim = 2 * self.nk * self.dk + self.nv * self.dv

                tname = p + q + 'conv1d.weight'
                pf_t, off_t, _, _, _ = sh.meta(tname)

                def _taps_fn(dst: np.ndarray, _n=tname, _cd=conv_dim) -> None:
                    arr = bf16_to_f32(sh.pread_array(_n)).reshape(_cd, 4)
                    dst[:] = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint8).reshape(-1)

                tasks.append(((i, 'taps'), (conv_dim, 4), F32, _taps_fn, (str(pf_t), off_t, 0), None))
                for tag, key in (('A_log', 'A_log'), ('dt_bias', 'dt_bias')):
                    pf_k, off_k, shape, _, _ = sh.meta(p + q + key)

                    def _f32_fn(dst: np.ndarray, _n=p + q + key) -> None:
                        arr = bf16_to_f32(sh.pread_array(_n))
                        dst[:] = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint8).reshape(-1)

                    tasks.append(((i, tag), shape, F32, _f32_fn, (str(pf_k), off_k, 0), None))
                add_raw(i, 'gnorm', p + q + 'norm.weight')
                add_raw(i, 'o', p + q + 'out_proj.weight')
            else:
                a = 'self_attn.'
                qname = p + a + 'q_proj.weight'
                q_splits.append((i, qname))
                add_raw(i, 'k', p + a + 'k_proj.weight')
                add_raw(i, 'v', p + a + 'v_proj.weight')
                add_raw(i, 'o', p + a + 'o_proj.weight')
                add_gain(i, 'qnorm', p + a + 'q_norm.weight')
                add_gain(i, 'knorm', p + a + 'k_norm.weight')
            m = 'mlp.'
            add_raw(i, 'mg', p + m + 'gate_proj.weight')
            add_raw(i, 'mu', p + m + 'up_proj.weight')
            add_raw(i, 'md', p + m + 'down_proj.weight')

        # q_proj 按头在 uint16 位级直接拆成 q 与 gate，不做 bf16->fp32->bf16 往返。
        nh, hd, hid = self.nh, self.hd, self.hidden
        q_cache: dict[int, np.ndarray] = {}
        for i, qname in q_splits:
            pf_q, off_q, _, _, _ = sh.meta(qname)

            def _q_fn(dst: np.ndarray, _i=i, _n=qname) -> None:
                raw = sh.pread_array(_n).reshape(nh, 2 * hd, hid)
                q_part = np.ascontiguousarray(raw[:, :hd, :]).reshape(nh * hd, hid)
                q_cache[_i] = np.ascontiguousarray(raw[:, hd:, :]).reshape(nh * hd, hid)
                dst[:] = q_part.view(np.uint8).reshape(-1)

            def _g_fn(dst: np.ndarray, _i=i) -> None:
                g_part = q_cache.pop(_i)
                dst[:] = g_part.view(np.uint8).reshape(-1)

            tasks.append(((i, 'q'), (nh * hd, hid), BF16, _q_fn, (str(pf_q), off_q, 0), None))
            tasks.append(((i, 'gate'), (nh * hd, hid), BF16, _g_fn, (str(pf_q), off_q, 1), None))

        loaded = self.eng.stream_weights(tasks)
        for (layer_idx, tag), arr in loaded.items():
            layers[layer_idx][tag] = arr
        return layers

    def rope_tables(self, count: int) -> tuple[np.ndarray, np.ndarray]:
        """``[count, rot]`` 的 cos/sin 表（fp32，后半与前半相同）。

        官方把 ``rot/2`` 个频率首尾相接拼两遍后再做 ``rotate_half``，所以通道
        ``i`` 与 ``i + rot/2`` 用同一个相位；``cohrt/2`` 宽的表拼起来正是那两遍。

        Args:
            count: token 数。

        Returns:
            ``(cos, sin)``，各 ``[count, rot]`` fp32。
        """
        half = self.rot // 2
        phase = np.arange(count, dtype=np.float64)[:, None] * _inv_freq(self.theta, half)[None]
        cos = np.concatenate((np.cos(phase), np.cos(phase)), -1).astype(np.float32)
        sin = np.concatenate((np.sin(phase), np.sin(phase)), -1).astype(np.float32)
        return cos, sin

    def forward(self, ids: np.ndarray, verbose: bool = False) -> Array:
        """跑一遍文本塔。

        Args:
            ids: ``[S]`` int32 token id（prompt 的 chat 模板已经拼好）。
            verbose: 每层打印耗时。

        Returns:
            ``[S, hidden]`` bf16 设备数组（``language_model.norm`` 之后）。
        """
        eng = self.eng
        s = int(ids.shape[0])
        cos, sin = self.rope_tables(s)
        cos_d = eng.to_dev(cos, F32)
        sin_d = eng.to_dev(sin, F32)
        emb_host = np.ascontiguousarray(self._embed_host[ids])
        x = eng.to_dev(emb_host, BF16)
        for i, L in enumerate(self.layers):
            t0 = time.time()
            n = eng.rms(x, L['ln1'], eps=self.eps)
            mix = self._linear(eng, L, n, s) if L['kind'] == 'linear' \
                else self._full(eng, L, n, s, cos_d, sin_d)
            eng.moss.res(x, mix)
            n = eng.rms(x, L['ln2'], eps=self.eps)
            mix = self._mlp(eng, L, n, s)
            eng.moss.res(x, mix)
            if verbose:
                print(f'  [text] L{i:02d} {L["kind"]:6s} {1000 * (time.time() - t0):.1f} ms',
                      flush=True)
        return eng.rms(x, self.final_gain, eps=self.eps)

    def _mlp(self, eng: Eng, L: dict, n: Array, s: int) -> Array:
        """``down(silu(gate(x)) * up(x))``。

        Args:
            eng: 算子面。
            L: 层权重。
            n: ``[S, H]`` 已归一化的激活。
            s: token 数。

        Returns:
            ``[S, H]``。
        """
        g = eng.gemm(n, L['mg'])
        u = eng.gemm(n, L['mu'])
        act = eng.attn.silu_mul(g, u)
        return eng.gemm(act, L['md'])

    def _linear(self, eng: Eng, L: dict, n: Array, s: int) -> Array:
        """门控 delta 分支。

        Args：
            eng: 算子面。
            L: 层权重。
            n: ``[S, H]`` 归一化后的激活。
            s: token 数。

        Returns:
            ``[S, H]`` 混合器输出。
        """
        nv, nk, dk, dv = self.nv, self.nk, self.dk, self.dv
        qkv = eng.gemm(n, L['qkv'])
        z = eng.gemm(n, L['z'])
        b = eng.gemm(n, L['b'])
        a = eng.gemm(n, L['a'])
        act = eng.moss.conv1d4_silu(qkv, L['taps'])
        q = eng.empty((s, nv, dk), F32)
        k = eng.empty((s, nv, dk), F32)
        v = eng.empty((s, nv, dv), F32)
        g = eng.empty((s, nv), F32)
        beta = eng.empty((s, nv), F32)
        eng.moss.gdn_split(act, b, a, L['A_log'], L['dt_bias'], q, k, v, g, beta,
                           nk=nk, nv=nv, dk=dk, dv=dv)
        st = eng.zeros((1, nv, dk, dv), F32)
        out = eng.empty((s, nv, dv), F32)
        # 逐 token 递推：``Array.row`` 只吃二维，所以先摊平成 ``[s, nv*dv]`` 再切
        # 一行、再 view 回三维。
        q2 = q.view((s, nv * dk))
        k2 = k.view((s, nv * dk))
        v2 = v.view((s, nv * dv))
        o2 = out.view((s, nv * dv))
        for i in range(s):
            eng.delta(q2.rows(i, i + 1).view((1, nv, dk)), k2.rows(i, i + 1).view((1, nv, dk)),
                      v2.rows(i, i + 1).view((1, nv, dv)), beta.rows(i, i + 1),
                      g.rows(i, i + 1), st, o2.rows(i, i + 1).view((1, nv, dv)))
        ob = eng.moss.cast(out.view((s * nv, dv)), BF16)
        y = eng.rms_gated(ob, L['gnorm'], z.view((s * nv, dv)), eps=self.eps)
        return eng.gemm(y.view((s, self.nv * self.dv)), L['o'])

    def _full(self, eng: Eng, L: dict, n: Array, s: int, cos: Array, sin: Array) -> Array:
        """GQA 全注意力分支（partial RoPE + 输出门）。

        Args:
            eng: 算子面。
            L: 层权重。
            n: ``[S, H]`` 归一化后的激活。
            s: token 数。
            cos/sin: ``[S, rot]`` fp32 表。

        Returns:
            ``[S, H]`` 混合器输出。
        """
        nh, nkv, hd = self.nh, self.nkv, self.hd
        q = eng.gemm(n, L['q'])
        gate = eng.gemm(n, L['gate'])
        k = eng.gemm(n, L['k'])
        v = eng.gemm(n, L['v'])
        qn = eng.rms(q.view((s * nh, hd)), L['qnorm'], eps=self.eps).view((s, nh, hd))
        kn = eng.rms(k.view((s * nkv, hd)), L['knorm'], eps=self.eps).view((s, nkv, hd))
        qr, kr = eng.attn.rope_apply(qn, kn, cos, sin, rotary_dim=self.rot)
        o = eng.moss.attn(qr, kr, v.view((s, nkv, hd)), scale=hd ** -0.5, causal=True)
        og = eng.moss.sigmoid_mul(o.view((s, nh * hd)), gate)
        return eng.gemm(og, L['o'])
