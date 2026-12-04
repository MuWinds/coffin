"""MOSS-Image 的 DiT（42 层 adaLN + 联合注意力），纯 cxrt 高性能实现。

Module: ``coffin/models/mossimage``。

结构：图像 patch 嵌入 + 文本精炼（2 个 ``TextBlock``）→ 拼成 ``[image | text]``
一条序列 → 42 个 ``Block``（共享调制 + 联合自注意力 + SwiGLU 变体）→ 取图像段做
final norm、头调制、投影回 latent。

核心优化：
    * 权重装载时把 ``q/k/v`` 拼成单矩阵、保持 ``ffn_up_gate`` 融合，并按 ``K % 128 == 0``
      加 32 列行间距（``3072 -> 3104``、``8192 -> 8224``），避开 BI-V100 cublas TN
      128 相位塌陷，bf16 GEMM 从 20~40 TF 提升至 45~57 TF。
    * RoPE 表、2 层 ``TextBlock`` 与时间调制按步/按采样复用，消除 56 次重复计算。
    * ``rms_modulate`` / ``res_rms_modulate`` / ``qkv_norm_rope`` / ``situ_fused`` 融合
      逐元素与归一化，直接按 ``ld+32`` 落盘且全部走 32-bit 合并访存。
    * 512²（总行 <= 3072）时把 cond/uncond 合并为单批做所有线性投影与逐元素融合，
      1024² 时逐支保持最佳 cublas 分块效率；采样循环内 latent 全程驻留设备。

Constraints:
    * 注意力走本仓 bf16 flash attention（``AttnOps.flash_attn_qkv_bf16``），直接读取
      打包 QKV（``pitch = 3*dim``）并按 ``opitch = dim + 32`` 写回。
    * 时间嵌入与四坐标 RoPE 的三角函数在宿主 fp64 上算完再上卡（本机 fp64 三角函数
      静默返回 0）。
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cxrt import Array, BF16, F32, I8, I32
from models.mossimage.rt import Eng, Shards

#: 可选低显存开关：设 ``MOSS_DIT_DOWN_I8=1`` 让 ``ffn_down`` 走 W8A8（省 1 GiB 显存）；默认纯 bf16 保画质。
_DOWN_I8 = os.environ.get('MOSS_DIT_DOWN_I8', '0').strip() == '1'


def _pad8(n: int) -> int:
    """向上补齐到 8 的倍数，避开 cublas 奇数 M 慢路径。"""
    return ((n + 7) // 8) * 8


def _pad_ld(k: int) -> int:
    """``K % 128 == 0`` 时加 32 列行间距，避开 BI-V100 TN 128 相位塌陷。"""
    return k + 32 if (k % 128) == 0 else k


@dataclass
class PreparedContext:
    """一次采样内不变的预计算状态：RoPE 表、精炼后的文本条件与可复用暂存。"""

    h: int
    wd: int
    hw: int
    s_c: int
    s_u: int
    text_c: Array
    text_u: Array
    cos_c: Array
    sin_c: Array
    cos_u: Array
    sin_u: Array
    cos_both: Array
    sin_both: Array
    batched: bool
    scratch: dict[str, Array]


class Dit:
    """MOSS-Image 的 DiT。

    Attributes:
        cfg: ``transformer/config.json``。
        dim: 隐宽。
        heads: 头数。
        num_layers: 层数。
    """

    def __init__(self, eng: Eng, path: str | Path, verbose: bool = True) -> None:
        """装载全部权重。

        Args:
            eng: 算子面。
            path: ``transformer`` 目录。
            verbose: 打印摘要。
        """
        self.eng = eng
        cfg = json.loads((Path(path) / 'config.json').read_text())
        self.cfg = cfg
        self.dim = int(cfg['dim'])
        self.ffn = int(cfg['ffn_dim'])
        self.heads = int(cfg['num_heads'])
        self.num_layers = int(cfg['num_layers'])
        self.text_dim = int(cfg['text_dim'])
        self.freq = int(cfg['freq_dim'])
        self.ch = int(cfg['latent_channels'])
        self.base = float(cfg.get('rope_base', 10000.0))
        self.hd = self.dim // self.heads
        self.bands = int(self.hd // 8)
        self.dim_ld = _pad_ld(self.dim)
        self.ffn_ld = _pad_ld(self.ffn)
        self.down_i8 = bool(_DOWN_I8)
        self._rope_cache: dict[tuple[int, int, int], tuple[Array, Array]] = {}
        self._scratch_cache: dict[tuple[int, int], dict[str, Array]] = {}

        sh = Shards(path)
        t0 = time.time()
        try:
            W = self._load(sh)
        finally:
            sh.close()
        self.W = W
        if verbose:
            n = sum(a.numel for a in _walk(W) if isinstance(a, Array))
            print(f'[dit] {self.num_layers} layers, {n / 1e9:.2f}B 权重, '
                  f'{time.time() - t0:.1f}s', flush=True)

    # 装载

    def _load(self, sh: Shards) -> dict[str, Any]:
        """把权重全部搬上设备；主块权重合并 QKV/UG 并按 ``ld+32`` 排布。

        Args:
            sh: 权重索引。

        Returns:
            嵌套字典；``layers[i]`` 下是这一层的权重。
        """
        eng, W = self.eng, {}
        W['video_w'] = eng.to_dev(sh.pread_array('video_embedder.weight'), BF16, exact=True)
        W['video_b'] = eng.to_dev(sh.pread_array('video_embedder.bias'), BF16, exact=True)
        W['tp'] = eng.to_dev(sh.pread_array('text_embedder.proj.weight'), BF16, exact=True)
        W['tpb'] = eng.to_dev(sh.pread_array('text_embedder.proj.bias'), BF16, exact=True)
        W['tblocks'] = [self._load_tblock(sh, i) for i in (0, 1)]
        W['t0w'] = eng.to_dev(sh.pread_array('time_embedding.0.weight'), BF16, exact=True)
        W['t0b'] = eng.to_dev(sh.pread_array('time_embedding.0.bias'), BF16, exact=True)
        W['t2w'] = eng.to_dev(sh.pread_array('time_embedding.2.weight'), BF16, exact=True)
        W['t2b'] = eng.to_dev(sh.pread_array('time_embedding.2.bias'), BF16, exact=True)
        # 6 组块调制与 2 组头调制拼成一次 [1, dim] -> [1, 8*dim] 投影，省掉 7 次小 GEMM。
        sw = sh.pread_array('shared_block_modulation.weight')
        sb = sh.pread_array('shared_block_modulation.bias')
        hsw = sh.pread_array('video_head_modulation.weight')
        hsb = sh.pread_array('video_head_modulation.bias')
        W['mod_all_w'] = eng.to_dev(np.ascontiguousarray(np.concatenate((sw, hsw), axis=0)),
                                    BF16, exact=True)
        W['mod_all_b'] = eng.to_dev(np.ascontiguousarray(np.concatenate((sb, hsb), axis=0)),
                                    BF16, exact=True)
        W['layers'] = self._load_all_blocks(sh)
        W['fn'] = eng.to_dev(sh.pread_array('final_norm_video.weight'), BF16, exact=True)
        W['fl'] = eng.to_dev(sh.pread_array('final_linear_video.weight'), BF16, exact=True)
        return W

    def _load_tblock(self, sh: Shards, i: int) -> dict[str, Array]:
        """文本精炼块的权重（``qkv`` 融合，带偏置）。"""
        eng = self.eng
        p = f'text_embedder.blocks.{i}.'
        qkv = sh.pread_array(p + 'qkv.weight')
        qkvb = sh.pread_array(p + 'qkv.bias')
        d = self.dim
        w = {}
        for j, tag in enumerate(('q', 'k', 'v')):
            w[tag] = eng.to_dev(qkv[j * d:(j + 1) * d], BF16, exact=True)
            w[tag + 'b'] = eng.to_dev(qkvb[j * d:(j + 1) * d], BF16, exact=True)
        for tag in ('norm1', 'norm2', 'q_norm', 'k_norm'):
            w[tag] = eng.to_dev(sh.pread_array(p + tag + '.weight'), BF16, exact=True)
        for tag in ('proj', 'ffn_gate', 'ffn_up', 'ffn_down'):
            w[tag] = eng.to_dev(sh.pread_array(p + tag + '.weight'), BF16, exact=True)
            w[tag + 'b'] = eng.to_dev(sh.pread_array(p + tag + '.bias'), BF16, exact=True)
        return w

    def _load_all_blocks(self, sh: Shards) -> list[dict[str, Any]]:
        """双缓冲顺序读盘 + 设备侧 ``ld+32`` 补齐 / ``ffn_down`` 量化（零宿主内存拷贝）。"""
        eng, d, f, d_ld, f_ld = self.eng, self.dim, self.ffn, self.dim_ld, self.ffn_ld
        down_i8 = self.down_i8
        tasks = []

        def _pad_post(rows: int, cols: int, ld: int):
            def _fn(raw_dev: Array) -> Array:
                dst = eng.empty((rows, ld), BF16, exact=True)
                eng.moss.copy_pad2d(raw_dev, dst)
                return dst.narrow(cols)
            return _fn

        def _qdown_post(rows: int, cols: int, ld: int):
            def _fn(raw_dev: Array) -> tuple[Array, Array]:
                wq = eng.empty((rows, ld), I8, exact=True)
                ws = eng.empty((rows,), F32, exact=True)
                eng.moss.quant_weight_i8_pad(raw_dev, wq, ws)
                return wq.narrow(cols), ws
            return _fn

        for i in range(self.num_layers):
            p = f'layers.{i}.'
            for tag in ('norm1', 'norm2', 'q_norm', 'k_norm'):
                name = p + tag + '.weight'
                pf, off, shape, _, _ = sh.meta(name)
                tasks.append(((i, tag), shape, BF16,
                              lambda dst, _n=name: sh.pread_bytes(_n, dst),
                              (str(pf), off), None))

            # Q/K/V 直接按段读进同一块 pinned 缓冲，设备侧一次性 pad 到 d_ld。
            qn, kn, vn = p + 'proj.q.weight', p + 'proj.k.weight', p + 'proj.v.weight'
            pf_q, off_q, _, _, nb_q = sh.meta(qn)

            def _qkv_fn(dst: np.ndarray, _q=qn, _k=kn, _v=vn, _nb=nb_q) -> None:
                sh.pread_bytes(_q, dst[:_nb])
                sh.pread_bytes(_k, dst[_nb:2 * _nb])
                sh.pread_bytes(_v, dst[2 * _nb:3 * _nb])

            tasks.append(((i, 'qkv'), (3 * d, d), BF16, _qkv_fn,
                          (str(pf_q), off_q), _pad_post(3 * d, d, d_ld)))

            on = p + 'proj.o.weight'
            pf_o, off_o, _, _, _ = sh.meta(on)
            tasks.append(((i, 'o'), (d, d), BF16,
                          lambda dst, _n=on: sh.pread_bytes(_n, dst),
                          (str(pf_o), off_o), _pad_post(d, d, d_ld)))

            ugn = p + 'proj.ffn_up_gate.weight'
            pf_ug, off_ug, _, _, _ = sh.meta(ugn)
            tasks.append(((i, 'ffn_ug'), (2 * f, d), BF16,
                          lambda dst, _n=ugn: sh.pread_bytes(_n, dst),
                          (str(pf_ug), off_ug), _pad_post(2 * f, d, d_ld)))

            dn = p + 'proj.ffn_down.weight'
            pf_dn, off_dn, _, _, _ = sh.meta(dn)
            post_dn = _qdown_post(d, f, f_ld) if down_i8 else _pad_post(d, f, f_ld)
            tasks.append(((i, 'ffn_down'), (d, f), BF16,
                          lambda dst, _n=dn: sh.pread_bytes(_n, dst),
                          (str(pf_dn), off_dn), post_dn))

        loaded = eng.stream_weights(tasks)
        layers: list[dict[str, Any]] = [{} for _ in range(self.num_layers)]
        for (i, tag), val in loaded.items():
            if tag == 'ffn_down' and down_i8:
                layers[i]['ffn_down_q'], layers[i]['ffn_down_s'] = val
            else:
                layers[i][tag] = val
        return layers

    # 预计算与暂存

    def _rope(self, height: int, width: int, text: int) -> tuple[np.ndarray, np.ndarray]:
        """四坐标 (r, f, h, w) 的 partial RoPE 表：``[height*width + text, hd]``。"""
        bands = (1.0 / (self.base ** (np.arange(self.bands, dtype=np.float64) / self.bands)))
        yy, xx = np.meshgrid(np.arange(height), np.arange(width), indexing='ij')
        image = np.stack((np.zeros_like(yy), np.full_like(yy, text),
                          yy - (height - 1) / 2.0, xx - (width - 1) / 2.0), -1)
        image = image.reshape(-1, 4).astype(np.float64)
        txt = np.zeros((text, 4), dtype=np.float64)
        txt[:, 1] = np.arange(text)
        coord = np.concatenate((image, txt), 0)
        phase = coord[:, :, None] * bands[None, None, :]
        sin = np.sin(phase).reshape(len(coord), -1)
        cos = np.cos(phase).reshape(len(coord), -1)
        return (np.concatenate((cos, cos), -1).astype(np.float32),
                np.concatenate((sin, sin), -1).astype(np.float32))

    def _get_rope(self, h: int, wd: int, sx: int) -> tuple[Array, Array]:
        """按 ``(h, wd, sx)`` 缓存设备上的 RoPE 表，避免每步重复算与上传。"""
        key = (h, wd, sx)
        got = self._rope_cache.get(key)
        if got is None:
            cos, sin = self._rope(h, wd, sx)
            got = (self.eng.to_dev(cos, F32), self.eng.to_dev(sin, F32))
            if len(self._rope_cache) > 8:
                self._rope_cache.clear()
            self._rope_cache[key] = got
        return got

    def _refine_text(self, ctx: Array, h: int, wd: int) -> tuple[Array, Array, Array]:
        """运行文本投影与 2 个 ``TextBlock``（一次采样只需做一遍）。"""
        eng = self.eng
        sx = int(ctx.shape[0])
        hw = h * wd
        cos_d, sin_d = self._get_rope(h, wd, sx)
        text = eng.gemm(ctx, self.W['tp'])
        eng.bias(text, self.W['tpb'])
        for tb in self.W['tblocks']:
            text = self._tblock(tb, text, sx, cos_d, sin_d, hw)
        return text, cos_d, sin_d

    def _get_scratch(self, m_max: int) -> dict[str, Array]:
        """按最大行数复用主循环全部中间缓冲，零层内分配抖动。"""
        m_pad = _pad8(m_max)
        key = (m_pad, self.dim)
        got = self._scratch_cache.get(key)
        if got is None:
            eng, d, f, d_ld, f_ld = self.eng, self.dim, self.ffn, self.dim_ld, self.ffn_ld
            # 清零一次，保证尾部补齐行不含 NaN。
            got = {
                'x': eng.zeros((m_pad, d), BF16),
                'y_pad': eng.zeros((m_pad, d_ld), BF16),
                'qkv': eng.zeros((m_pad, 3 * d), BF16),
                'attn_pad': eng.zeros((m_pad, d_ld), BF16),
                'o_out': eng.zeros((m_pad, d), BF16),
                'ug': eng.zeros((m_pad, 2 * f), BF16),
                'situ_pad': eng.zeros((m_pad, f_ld), BF16),
                'ffn_out': eng.zeros((m_pad, d), BF16),
            }
            if self.down_i8:
                got['situ_q'] = eng.zeros((m_pad, f_ld), I8)
                got['situ_s'] = eng.zeros((m_pad,), F32)
                got['ffn_acc'] = eng.empty((m_pad, d), I32)
            if len(self._scratch_cache) > 4:
                self._scratch_cache.clear()
            self._scratch_cache[key] = got
        return got

    def prepare(self, h: int, wd: int, ctx: Array, nctx: Array) -> PreparedContext:
        """为一次完整采样预计算 RoPE 表、精炼文本条件与可复用暂存。"""
        hw = h * wd
        text_c, cos_c, sin_c = self._refine_text(ctx, h, wd)
        text_u, cos_u, sin_u = self._refine_text(nctx, h, wd)
        s_c = hw + int(ctx.shape[0])
        s_u = hw + int(nctx.shape[0])
        # 512²（s_c+s_u≈2082）合批推高 cublas 到 54 TF；1024²（s_c≈4120）单支即达 56 TF。
        batched = (s_c + s_u) <= 3072
        if batched:
            cos_both = self.eng.empty((s_c + s_u, self.hd), F32)
            sin_both = self.eng.empty((s_c + s_u, self.hd), F32)
            self.eng.moss.cast(cos_c, F32, out=cos_both.rows(0, s_c))
            self.eng.moss.cast(cos_u, F32, out=cos_both.rows(s_c, s_c + s_u))
            self.eng.moss.cast(sin_c, F32, out=sin_both.rows(0, s_c))
            self.eng.moss.cast(sin_u, F32, out=sin_both.rows(s_c, s_c + s_u))
            scratch = self._get_scratch(s_c + s_u)
        else:
            cos_both, sin_both = cos_c, sin_c
            scratch = self._get_scratch(max(s_c, s_u))
        return PreparedContext(
            h=h, wd=wd, hw=hw, s_c=s_c, s_u=s_u,
            text_c=text_c, text_u=text_u,
            cos_c=cos_c, sin_c=sin_c, cos_u=cos_u, sin_u=sin_u,
            cos_both=cos_both, sin_both=sin_both,
            batched=batched, scratch=scratch,
        )

    # 前向

    def _modulation(self, sigma: float) -> tuple[tuple[Array, ...], tuple[Array, Array]]:
        """算时间嵌入与全部 8 组调制（1 次合并 GEMM），返回 ``(block_mod6, head_mod2)``。"""
        eng, d = self.eng, self.dim
        half = self.freq // 2
        freq = 10000.0 ** (-np.arange(half, dtype=np.float64) / half)
        phase = np.float64(np.float32(sigma)) * freq
        emb = np.concatenate((np.cos(phase), np.sin(phase))).astype(np.float32)[None]
        t = eng.gemm(eng.to_dev(emb, BF16), self.W['t0w'])
        eng.bias(t, self.W['t0b'])
        t = eng.moss.silu(t)
        t = eng.gemm(t, self.W['t2w'])
        eng.bias(t, self.W['t2b'])
        all8 = eng.gemm(t, self.W['mod_all_w'])
        eng.bias(all8, self.W['mod_all_b'])
        flat = all8.view((8, d))
        mod = tuple(flat.rows(i, i + 1) for i in range(6))
        head = (flat.rows(6, 7), flat.rows(7, 8))
        return mod, head

    def _tblock(self, tb: dict, text: Array, s: int, cos: Array, sin: Array,
                hw: int) -> Array:
        """文本精炼块（qkv、per-head q/k norm、SwiGLU 变体）。"""
        eng, d, nh, hd = self.eng, self.dim, self.heads, self.hd
        n = eng.rms(text, tb['norm1'])
        q = eng.gemm(n, tb['q'])
        eng.bias(q, tb['qb'])
        k = eng.gemm(n, tb['k'])
        eng.bias(k, tb['kb'])
        v = eng.gemm(n, tb['v'])
        eng.bias(v, tb['vb'])
        qn = eng.rms(q.view((s * nh, hd)), tb['q_norm']).view((s, nh, hd))
        kn = eng.rms(k.view((s * nh, hd)), tb['k_norm']).view((s, nh, hd))
        tcos = cos.rows(hw, hw + s)
        tsin = sin.rows(hw, hw + s)
        qr, kr = eng.attn.rope_apply(qn, kn, tcos, tsin, rotary_dim=hd)
        o = eng.attn.flash_attn_bf16(qr.view((1, s, nh, hd)), kr.view((1, s, nh, hd)),
                                     v.view((1, s, nh, hd)))
        if o is None:
            raise RuntimeError('flash_attn_bf16 refused the shape')
        y = eng.gemm(o.view((s, d)), tb['proj'])
        eng.bias(y, tb['projb'])
        eng.moss.res(text, y)

        n = eng.rms(text, tb['norm2'])
        g = eng.gemm(n, tb['ffn_gate'])
        eng.bias(g, tb['ffn_gateb'])
        u = eng.gemm(n, tb['ffn_up'])
        eng.bias(u, tb['ffn_upb'])
        a = eng.moss.situ(u, g)
        y = eng.gemm(a, tb['ffn_down'])
        eng.bias(y, tb['ffn_downb'])
        return eng.moss.res(text, y)

    def _run_layers_single(self, sc: dict[str, Array], s: int, cos_d: Array, sin_d: Array,
                           mod: tuple[Array, ...], skip: set[int]) -> None:
        """单支跑完 42 层主块（使用融合算子与 ``ld+32`` 零拷贝 GEMM）。"""
        eng, d, f, nh = self.eng, self.dim, self.ffn, self.heads
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod
        m_pad = _pad8(s)
        x = sc['x'].rows(0, s)
        y_pad = sc['y_pad'].rows(0, m_pad).narrow(d)
        y_act = sc['y_pad'].rows(0, s).narrow(d)
        qkv_pad = sc['qkv'].rows(0, m_pad)
        qkv_act = sc['qkv'].rows(0, s)
        attn_pad = sc['attn_pad'].rows(0, m_pad).narrow(d)
        attn_act = sc['attn_pad'].rows(0, s).narrow(d)
        o_pad = sc['o_out'].rows(0, m_pad)
        o_act = sc['o_out'].rows(0, s)
        ug_pad = sc['ug'].rows(0, m_pad)
        ug_act = sc['ug'].rows(0, s)
        situ_pad = sc['situ_pad'].rows(0, m_pad).narrow(f)
        situ_act = sc['situ_pad'].rows(0, s).narrow(f)
        ffn_pad = sc['ffn_out'].rows(0, m_pad)
        ffn_act = sc['ffn_out'].rows(0, s)
        if self.down_i8:
            sq_pad = sc['situ_q'].rows(0, m_pad).narrow(f)
            sq_act = sc['situ_q'].rows(0, s).narrow(f)
            ss_act = sc['situ_s'].rows(0, s) if sc['situ_s'].ndim == 2 else sc['situ_s']
            acc_pad = sc['ffn_acc'].rows(0, m_pad)
            acc_act = sc['ffn_acc'].rows(0, s)

        active = [L for i, L in enumerate(self.W['layers']) if i not in skip]
        if not active:
            return
        eng.moss.rms_modulate(x, active[0]['norm1'], scale_a, shift_a, y_act)
        n_act = len(active)
        for idx, L in enumerate(active):
            eng.gemm_ops.bf16_nk(y_pad, L['qkv'], qkv_pad)
            eng.moss.qkv_norm_rope(qkv_act, L['q_norm'], L['k_norm'], cos_d, sin_d, nh=nh)
            if eng.attn.flash_attn_qkv_bf16(qkv_act, attn_act, s=s, nh=nh) is None:
                raise RuntimeError('flash_attn_qkv_bf16 refused the shape')
            eng.gemm_ops.bf16_nk(attn_pad, L['o'], o_pad)
            eng.moss.res_rms_modulate(x, o_act, gate_a, L['norm2'], scale_f, shift_f, y_act)
            eng.gemm_ops.bf16_nk(y_pad, L['ffn_ug'], ug_pad)
            if self.down_i8:
                eng.moss.situ_quant_i8(ug_act, sq_act, ss_act)
                eng.gemm_ops.i8_nk(sq_pad, L['ffn_down_q'], acc_pad)
                if idx + 1 < n_act:
                    eng.moss.i32_res_rms_modulate(
                        x, acc_act, ss_act, L['ffn_down_s'], gate_f,
                        active[idx + 1]['norm1'], scale_a, shift_a, y_act)
                else:
                    eng.moss.i32_res(x, acc_act, ss_act, L['ffn_down_s'], gate_f)
            else:
                eng.moss.situ_fused(ug_act, situ_act)
                eng.gemm_ops.bf16_nk(situ_pad, L['ffn_down'], ffn_pad)
                if idx + 1 < n_act:
                    eng.moss.res_rms_modulate(x, ffn_act, gate_f, active[idx + 1]['norm1'],
                                              scale_a, shift_a, y_act)
                else:
                    eng.moss.res(x, ffn_act, gate_f)

    def _run_layers_batched(self, prep: PreparedContext, mod: tuple[Array, ...],
                            skip: set[int]) -> None:
        """合批跑完 42 层（cond 在 ``[0, s_c)``，uncond 在 ``[s_c, s_tot)``）。

        非跳过层将两支合为一次大 GEMM 与一次融合逐元素核，仅注意力分两段调用；
        跳过层（如第 22 层）只对 cond 段 ``[0, s_c)`` 执行，与逐支数学完全等价。
        """
        eng, d, f, nh = self.eng, self.dim, self.ffn, self.heads
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = mod
        sc = prep.scratch
        s_c, s_u = prep.s_c, prep.s_u
        s_tot = s_c + s_u
        m_pad = _pad8(s_tot)
        mc_pad = _pad8(s_c)

        x_all = sc['x'].rows(0, s_tot)
        y_all_pad = sc['y_pad'].rows(0, m_pad).narrow(d)
        y_all = sc['y_pad'].rows(0, s_tot).narrow(d)
        qkv_all_pad = sc['qkv'].rows(0, m_pad)
        qkv_all = sc['qkv'].rows(0, s_tot)
        qkv_c = sc['qkv'].rows(0, s_c)
        qkv_u = sc['qkv'].rows(s_c, s_tot)
        attn_all_pad = sc['attn_pad'].rows(0, m_pad).narrow(d)
        attn_c = sc['attn_pad'].rows(0, s_c).narrow(d)
        attn_u = sc['attn_pad'].rows(s_c, s_tot).narrow(d)
        o_all_pad = sc['o_out'].rows(0, m_pad)
        o_all = sc['o_out'].rows(0, s_tot)
        ug_all_pad = sc['ug'].rows(0, m_pad)
        ug_all = sc['ug'].rows(0, s_tot)
        situ_all_pad = sc['situ_pad'].rows(0, m_pad).narrow(f)
        situ_all = sc['situ_pad'].rows(0, s_tot).narrow(f)
        ffn_all_pad = sc['ffn_out'].rows(0, m_pad)
        ffn_all = sc['ffn_out'].rows(0, s_tot)

        # cond 独占切片（用于 skip 层）
        x_c = sc['x'].rows(0, s_c)
        y_c_pad = sc['y_pad'].rows(0, mc_pad).narrow(d)
        y_c = sc['y_pad'].rows(0, s_c).narrow(d)
        qkv_c_pad = sc['qkv'].rows(0, mc_pad)
        attn_c_pad = sc['attn_pad'].rows(0, mc_pad).narrow(d)
        o_c_pad = sc['o_out'].rows(0, mc_pad)
        o_c = sc['o_out'].rows(0, s_c)
        ug_c_pad = sc['ug'].rows(0, mc_pad)
        ug_c = sc['ug'].rows(0, s_c)
        situ_c_pad = sc['situ_pad'].rows(0, mc_pad).narrow(f)
        situ_c = sc['situ_pad'].rows(0, s_c).narrow(f)
        ffn_c_pad = sc['ffn_out'].rows(0, mc_pad)
        ffn_c = sc['ffn_out'].rows(0, s_c)
        if self.down_i8:
            sq_all_pad = sc['situ_q'].rows(0, m_pad).narrow(f)
            sq_all = sc['situ_q'].rows(0, s_tot).narrow(f)
            acc_all_pad = sc['ffn_acc'].rows(0, m_pad)
            acc_all = sc['ffn_acc'].rows(0, s_tot)
            sq_c_pad = sc['situ_q'].rows(0, mc_pad).narrow(f)
            sq_c = sc['situ_q'].rows(0, s_c).narrow(f)
            acc_c_pad = sc['ffn_acc'].rows(0, mc_pad)
            acc_c = sc['ffn_acc'].rows(0, s_c)
            ss_all = sc['situ_s']

        layers = self.W['layers']
        n_layers = len(layers)
        norm1_ready = False
        for i, L in enumerate(layers):
            if i in skip:
                # 仅对 cond 段执行这一层
                eng.moss.rms_modulate(x_c, L['norm1'], scale_a, shift_a, y_c)
                eng.gemm_ops.bf16_nk(y_c_pad, L['qkv'], qkv_c_pad)
                eng.moss.qkv_norm_rope(qkv_c, L['q_norm'], L['k_norm'],
                                       prep.cos_c, prep.sin_c, nh=nh)
                if eng.attn.flash_attn_qkv_bf16(qkv_c, attn_c, s=s_c, nh=nh) is None:
                    raise RuntimeError('flash_attn_qkv_bf16 refused the shape')
                eng.gemm_ops.bf16_nk(attn_c_pad, L['o'], o_c_pad)
                eng.moss.res_rms_modulate(x_c, o_c, gate_a, L['norm2'], scale_f, shift_f, y_c)
                eng.gemm_ops.bf16_nk(y_c_pad, L['ffn_ug'], ug_c_pad)
                if self.down_i8:
                    eng.moss.situ_quant_i8(ug_c, sq_c, ss_all)
                    eng.gemm_ops.i8_nk(sq_c_pad, L['ffn_down_q'], acc_c_pad)
                    eng.moss.i32_res(x_c, acc_c, ss_all, L['ffn_down_s'], gate_f)
                else:
                    eng.moss.situ_fused(ug_c, situ_c)
                    eng.gemm_ops.bf16_nk(situ_c_pad, L['ffn_down'], ffn_c_pad)
                    eng.moss.res(x_c, ffn_c, gate_f)
                norm1_ready = False
                continue

            if not norm1_ready:
                eng.moss.rms_modulate(x_all, L['norm1'], scale_a, shift_a, y_all)
            eng.gemm_ops.bf16_nk(y_all_pad, L['qkv'], qkv_all_pad)
            eng.moss.qkv_norm_rope(qkv_all, L['q_norm'], L['k_norm'],
                                   prep.cos_both, prep.sin_both, nh=nh)
            if eng.attn.flash_attn_qkv_bf16(qkv_c, attn_c, s=s_c, nh=nh) is None:
                raise RuntimeError('flash_attn_qkv_bf16 refused the shape')
            if eng.attn.flash_attn_qkv_bf16(qkv_u, attn_u, s=s_u, nh=nh) is None:
                raise RuntimeError('flash_attn_qkv_bf16 refused the shape')
            eng.gemm_ops.bf16_nk(attn_all_pad, L['o'], o_all_pad)
            eng.moss.res_rms_modulate(x_all, o_all, gate_a, L['norm2'], scale_f, shift_f, y_all)
            eng.gemm_ops.bf16_nk(y_all_pad, L['ffn_ug'], ug_all_pad)
            if self.down_i8:
                eng.moss.situ_quant_i8(ug_all, sq_all, ss_all)
                eng.gemm_ops.i8_nk(sq_all_pad, L['ffn_down_q'], acc_all_pad)
                if i + 1 < n_layers and (i + 1) not in skip:
                    eng.moss.i32_res_rms_modulate(
                        x_all, acc_all, ss_all, L['ffn_down_s'], gate_f,
                        layers[i + 1]['norm1'], scale_a, shift_a, y_all)
                    norm1_ready = True
                else:
                    eng.moss.i32_res(x_all, acc_all, ss_all, L['ffn_down_s'], gate_f)
                    norm1_ready = False
            else:
                eng.moss.situ_fused(ug_all, situ_all)
                eng.gemm_ops.bf16_nk(situ_all_pad, L['ffn_down'], ffn_all_pad)
                if i + 1 < n_layers and (i + 1) not in skip:
                    eng.moss.res_rms_modulate(x_all, ffn_all, gate_f, layers[i + 1]['norm1'],
                                              scale_a, shift_a, y_all)
                    norm1_ready = True
                else:
                    eng.moss.res(x_all, ffn_all, gate_f)
                    norm1_ready = False

    def _head_out(self, x_img: Array, head: tuple[Array, Array], y_buf: Array) -> Array:
        """图像段末层 norm + 调制 + 线性投影，返回 ``[hw, ch]`` bf16。"""
        eng = self.eng
        eng.moss.rms_modulate(x_img, self.W['fn'], head[1], head[0], y_buf)
        return eng.gemm(y_buf, self.W['fl'])

    def forward_pair_dev(self, lat_tok_f32: Array, sigma: float, prep: PreparedContext, *,
                         skip_layers: tuple[int, ...] = (22,)) -> tuple[Array, Array]:
        """设备侧同时跑 cond + uncond 一步，返回 ``(v_cond, v_uncond)`` 各 ``[hw, ch]`` bf16。

        Args:
            lat_tok_f32: ``[hw, ch]`` fp32 设备 latent。
            sigma: 当前 timestep。
            prep: :meth:`prepare` 产出的预计算上下文。
            skip_layers: uncond 跳过的层号。

        Returns:
            ``(v_cond, v_uncond)``，均为 ``[hw, ch]`` bf16 设备数组。
        """
        eng = self.eng
        hw = prep.hw
        skip = set(skip_layers)
        # video_embedder 只需对当前 latent 算一次，cond 与 uncond 共用。
        lat_bf = eng.moss.cast(lat_tok_f32, BF16)
        xv = eng.gemm(lat_bf, self.W['video_w'])
        eng.bias(xv, self.W['video_b'])
        mod, head = self._modulation(sigma)
        sc = prep.scratch

        if prep.batched:
            s_c, s_u = prep.s_c, prep.s_u
            eng.moss.cast(xv, BF16, out=sc['x'].rows(0, hw))
            eng.moss.cast(prep.text_c, BF16, out=sc['x'].rows(hw, s_c))
            eng.moss.cast(xv, BF16, out=sc['x'].rows(s_c, s_c + hw))
            eng.moss.cast(prep.text_u, BF16, out=sc['x'].rows(s_c + hw, s_c + s_u))
            self._run_layers_batched(prep, mod, skip)
            vc = self._head_out(sc['x'].rows(0, hw), head, sc['o_out'].rows(0, hw))
            vu = self._head_out(sc['x'].rows(s_c, s_c + hw), head, sc['o_out'].rows(0, hw))
            return vc, vu

        # 大分辨率（1024²）：逐支跑满 56 TF，仍共用 xv / mod / prep。
        eng.moss.cast(xv, BF16, out=sc['x'].rows(0, hw))
        eng.moss.cast(prep.text_c, BF16, out=sc['x'].rows(hw, prep.s_c))
        self._run_layers_single(sc, prep.s_c, prep.cos_c, prep.sin_c, mod, set())
        vc = self._head_out(sc['x'].rows(0, hw), head, sc['o_out'].rows(0, hw))

        eng.moss.cast(xv, BF16, out=sc['x'].rows(0, hw))
        eng.moss.cast(prep.text_u, BF16, out=sc['x'].rows(hw, prep.s_u))
        self._run_layers_single(sc, prep.s_u, prep.cos_u, prep.sin_u, mod, skip)
        vu = self._head_out(sc['x'].rows(0, hw), head, sc['o_out'].rows(0, hw))
        return vc, vu

    def forward_cond_dev(self, lat_tok_f32: Array, sigma: float, prep: PreparedContext) -> Array:
        """只跑 cond 分支（用于高噪声/低噪声跳过 CFG 或无引导步），返回 ``[hw, ch]`` bf16。"""
        eng = self.eng
        hw = prep.hw
        lat_bf = eng.moss.cast(lat_tok_f32, BF16)
        xv = eng.gemm(lat_bf, self.W['video_w'])
        eng.bias(xv, self.W['video_b'])
        mod, head = self._modulation(sigma)
        sc = prep.scratch
        eng.moss.cast(xv, BF16, out=sc['x'].rows(0, hw))
        eng.moss.cast(prep.text_c, BF16, out=sc['x'].rows(hw, prep.s_c))
        self._run_layers_single(sc, prep.s_c, prep.cos_c, prep.sin_c, mod, set())
        return self._head_out(sc['x'].rows(0, hw), head, sc['o_out'].rows(0, hw))

    def forward(self, latent: np.ndarray, sigma: float, ctx: Array, *,
                skip_layers: tuple[int, ...] = (), verbose: bool = False) -> np.ndarray:
        """单支兼容入口：吃宿主 packed latent，吐 fp32 速度场 ``[1, 128, H, W]``。"""
        eng = self.eng
        _, ch, h, wd = latent.shape
        hw = h * wd
        sx = int(ctx.shape[0])
        s = hw + sx
        t0 = time.time()

        video_in = np.ascontiguousarray(latent[0].reshape(ch, hw).T)
        xv = eng.gemm(eng.to_dev(video_in, BF16), self.W['video_w'])
        eng.bias(xv, self.W['video_b'])
        text, cos_d, sin_d = self._refine_text(ctx, h, wd)
        mod, head = self._modulation(sigma)

        sc = self._get_scratch(s)
        eng.moss.cast(xv, BF16, out=sc['x'].rows(0, hw))
        eng.moss.cast(text, BF16, out=sc['x'].rows(hw, s))
        self._run_layers_single(sc, s, cos_d, sin_d, mod, set(skip_layers))
        out = self._head_out(sc['x'].rows(0, hw), head, sc['o_out'].rows(0, hw))
        v = eng.moss.cast(out, F32).to_numpy(staging=eng._get_stage(hw * ch * 4))  # noqa: SLF001
        if verbose:
            print(f'  [dit] forward {1000 * (time.time() - t0):.1f} ms', flush=True)
        return np.ascontiguousarray(v.T.reshape(1, ch, h, wd))


def _walk(obj: Any):
    """递归遍历嵌套字典里的叶子。"""
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _walk(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk(v)
    else:
        yield obj
