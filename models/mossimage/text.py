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
        self.embed = eng.to_dev(sh.raw('language_model.embed_tokens.weight'), BF16)
        self.final_gain = eng.to_dev(gain_of(sh.raw('language_model.norm.weight')), BF16)
        self.layers = [self._load_layer(sh, i) for i in range(len(self.kinds))]
        if verbose:
            n = sum(a.numel for L in self.layers for a in L.values() if isinstance(a, Array))
            print(f'[text] {len(self.layers)} layers, {n / 1e9:.2f}B 权重, '
                  f'{time.time() - t0:.1f}s', flush=True)

    def _load_layer(self, sh: Shards, i: int) -> dict[str, Any]:
        """把一层（含 MLP）的全部权重搬上设备。

        Args:
            sh: 权重索引。
            i: 层号。

        Returns:
            ``name -> Array`` 的字典；``kind`` 键带 mixer 类型。
        """
        eng = self.eng
        p = f'language_model.layers.{i}.'
        kind = 'linear' if self.kinds[i].startswith('linear') else 'full'
        w: dict[str, Any] = {'kind': kind}
        w['ln1'] = eng.to_dev(gain_of(sh.raw(p + 'input_layernorm.weight')), BF16)
        w['ln2'] = eng.to_dev(gain_of(sh.raw(p + 'post_attention_layernorm.weight')), BF16)
        if kind == 'linear':
            q = 'linear_attn.'
            w['qkv'] = eng.to_dev(sh.raw(p + q + 'in_proj_qkv.weight'), BF16)
            w['z'] = eng.to_dev(sh.raw(p + q + 'in_proj_z.weight'), BF16)
            w['b'] = eng.to_dev(sh.raw(p + q + 'in_proj_b.weight'), BF16)
            w['a'] = eng.to_dev(sh.raw(p + q + 'in_proj_a.weight'), BF16)
            taps = sh.raw(p + q + 'conv1d.weight')
            conv_dim = 2 * self.nk * self.dk + self.nv * self.dv
            w['taps'] = eng.to_dev(bf16_to_f32(taps).reshape(conv_dim, 4), F32)
            w['A_log'] = eng.to_dev(bf16_to_f32(sh.raw(p + q + 'A_log')), F32)
            w['dt_bias'] = eng.to_dev(bf16_to_f32(sh.raw(p + q + 'dt_bias')), F32)
            w['gnorm'] = eng.to_dev(sh.raw(p + q + 'norm.weight'), BF16)
            w['o'] = eng.to_dev(sh.raw(p + q + 'out_proj.weight'), BF16)
        else:
            a = 'self_attn.'
            raw = sh.raw(p + a + 'q_proj.weight')
            wide = bf16_to_f32(raw).reshape(self.nh, 2 * self.hd, self.hidden)
            w['q'] = eng.to_dev(to_bf16(wide[:, :self.hd].reshape(self.nh * self.hd, -1)), BF16)
            w['gate'] = eng.to_dev(to_bf16(wide[:, self.hd:].reshape(self.nh * self.hd, -1)),
                                   BF16)
            w['k'] = eng.to_dev(sh.raw(p + a + 'k_proj.weight'), BF16)
            w['v'] = eng.to_dev(sh.raw(p + a + 'v_proj.weight'), BF16)
            w['o'] = eng.to_dev(sh.raw(p + a + 'o_proj.weight'), BF16)
            w['qnorm'] = eng.to_dev(gain_of(sh.raw(p + a + 'q_norm.weight')), BF16)
            w['knorm'] = eng.to_dev(gain_of(sh.raw(p + a + 'k_norm.weight')), BF16)
        m = 'mlp.'
        w['mg'] = eng.to_dev(sh.raw(p + m + 'gate_proj.weight'), BF16)
        w['mu'] = eng.to_dev(sh.raw(p + m + 'up_proj.weight'), BF16)
        w['md'] = eng.to_dev(sh.raw(p + m + 'down_proj.weight'), BF16)
        return w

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
        id_d = eng.to_dev(np.ascontiguousarray(ids, dtype=np.int32), I32)
        x = eng.moss.embed(id_d, self.embed)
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
