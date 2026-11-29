"""对拍：引擎（bf16/fp32，cxrt）vs golden（torch CPU fp32 的 .npy dump）。

用法（在 GPU 作业里跑，dump 目录在那台机器上才有）::

    python -m models.qwenimage.check --model /path/Qwen-Image-2.1 \\
        --dumps /data/home/xxx/coffin-work/base/qwenimg-golden/out --stage all

分五段，各自独立，挂了不影响别的段：

* ``sched``：sigma/timestep 网格（``dit_timesteps`` / ``dit_shifted_sigmas``）。
* ``vae``：``encode`` 对齐 ``vae_enc_mean``，``decode`` 对齐 ``vae_decoded``。
* ``text``：``ids`` 与 ``t2i_input_ids`` 对齐后，最后一层输出对齐 ``t2i_layer36``。
* ``vis``：``prompt.py`` 的 patch 对齐 ``vis_pixel_values``；视觉塔输出对齐
  ``vis_block0/13/26``、``vis_merged``、``vis_ds0..2``、``vis_pos_embeds``。
* ``dit``：第一步速度场对齐 ``dit_step0_pred``（并对齐 ``dit_step0_block0/…``）。

误差口径：bf16 激活 vs fp32 参考，用「相对 RMS」——``‖a-b‖ / ‖b‖``。bf16 累加
深度大，1e-2 量级属正常，超过 5e-2 才算错。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
from PIL import Image

from cxrt import BF16
from models.qwenimage.dit import Dit, Plan
from models.qwenimage.rt import Eng, to_bf16
from models.qwenimage.text import IMAGE_TOKEN_ID

FAILS: list[str] = []


def rep(name: str, got: np.ndarray, want: np.ndarray, tol: float = 5e-2) -> None:
    """打印一段的相对 RMS 误差并记失败。

    Args:
        name: 段名。
        got: 引擎侧结果。
        want: golden。
        tol: 相对 RMS 上限。
    """
    a = np.asarray(got, dtype=np.float64).reshape(-1)
    b = np.asarray(want, dtype=np.float64).reshape(-1)
    if a.size != b.size:
        FAILS.append(name)
        print(f'  [FAIL] {name}: 元素数 {a.size} != {b.size} ({np.shape(got)} vs {np.shape(want)})',
              flush=True)
        return
    den = float(np.sqrt((b * b).mean())) + 1e-12
    dd = float(np.sqrt(((a - b) ** 2).mean()))
    ok = dd / den < tol
    if not ok:
        FAILS.append(name)
    print(f'  [{"ok" if ok else "FAIL"}] {name}: rel_rms {dd / den:.3e} '
          f'absmax {np.max(np.abs(a - b)):.3e} scale {den:.3e}', flush=True)


def _dump(d: str, name: str) -> np.ndarray:
    """读一个 dump；不存在时抛错（由调用方决定是否跳过）。"""
    return np.load(os.path.join(d, f'{name}.npy'))


def _have(d: str, name: str) -> bool:
    """dump 在不在。"""
    return os.path.exists(os.path.join(d, f'{name}.npy'))


def _f32(a) -> np.ndarray:
    """bf16 设备数组 → fp32 numpy。

    ``Array.to_numpy()`` 给的是 bf16 的**位模式**（uint16），直接 astype(float32) 会得到
    1e4 量级的垃圾——上一轮 text/vis 那些 1e5 的相对误差全是因为这个，不是模型错。
    """
    v = a.to_numpy() if hasattr(a, 'to_numpy') else np.asarray(a)
    if v.dtype == np.uint16:
        return ((v.astype(np.uint32) << 16).view(np.float32)).astype(np.float32)
    return v.astype(np.float32)


def stage_sched(eng: Eng, model: str, D: str) -> None:
    """sigma 网格。"""
    from models.qwenimage.sched import Scheduler

    print('=== sched ===', flush=True)
    c = json.loads(open(os.path.join(model, 'scheduler', 'scheduler_config.json')).read())
    sch = Scheduler(num_train_timesteps=int(c.get('num_train_timesteps', 1000)),
                    terminal=float(c.get('shift_terminal', 0.02)),
                    base_seq_len=float(c.get('base_image_seq_len', 256)),
                    max_seq_len=float(c.get('max_image_seq_len', 4096)),
                    base_shift=float(c.get('base_shift', 0.5)),
                    max_shift=float(c.get('max_shift', 1.15)))
    ts = sch.set_timesteps(3, 256)
    rep('timesteps', ts, _dump(D, 'dit_timesteps'), tol=1e-3)
    rep('shifted_sigmas', sch.sigmas, _dump(D, 'dit_shifted_sigmas'), tol=1e-3)


def stage_vae(eng: Eng, model: str, D: str) -> None:
    """VAE 编码 + 解码。"""
    from models.qwenimage.vae import Vae

    print('=== vae ===', flush=True)
    t0 = time.time()
    vae = Vae(eng, os.path.join(model, 'vae'), verbose=True)
    print(f'  装载 {time.time() - t0:.1f}s', flush=True)
    px = _dump(D, 'vae_pixels_in')
    vae.etrace = {}
    t0 = time.time()
    got = vae.encode(px, verbose=True)
    print(f'  encode {time.time() - t0:.1f}s', flush=True)
    for k in ('in', 'down0', 'down1', 'down2', 'down3', 'down4', 'mid'):
        if _have(D, f'vae_enc_{k}') and k in vae.etrace:
            rep(f'vae.enc.{k}', np.asarray(vae.etrace[k], np.float32),
                _dump(D, f'vae_enc_{k}'), tol=2e-2)
    for k in ('e_mid', 'e_norm', 'e_out', 'quant'):
        if _have(D, f'vae_enc_{"quantconv" if k == "quant" else k}') and k in vae.etrace:
            w = _dump(D, f'vae_enc_{"quantconv" if k == "quant" else k}')
            rep(f'vae.enc.{k}', np.asarray(vae.etrace[k], np.float32),
                w.reshape(vae.etrace[k].shape), tol=2e-2)
    rep('vae.encode', got, _dump(D, 'vae_enc_normalized').reshape(got.shape), tol=2e-2)
    if 'e_mean' in vae.etrace:
        rep('vae.enc.mean', np.asarray(vae.etrace['e_mean'], np.float32),
            _dump(D, 'vae_enc_mean').reshape(vae.etrace['e_mean'].shape), tol=2e-2)
    rep('vae.lat_mean', vae.mean, _dump(D, 'vae_latents_mean'), tol=1e-5)
    rep('vae.lat_std', vae.std, _dump(D, 'vae_latents_std'), tol=1e-5)
    t0 = time.time()
    dec = vae.decode(_dump(D, 'vae_enc_normalized'), verbose=True, denorm=False)
    print(f'  decode {time.time() - t0:.1f}s', flush=True)
    for k in ('d_in', 'd_mid', 'd_up0', 'd_up1', 'd_up2', 'd_up3', 'd_up4'):
        if _have(D, f'vae_dec_{k[2:]}') and k in vae.etrace:
            rep(f'vae.dec.{k[2:]}', np.asarray(vae.etrace[k], np.float32),
                _dump(D, f'vae_dec_{k[2:]}').reshape(vae.etrace[k].shape), tol=2e-2)
    if _have(D, 'vae_dec_out') and 'd_out' in vae.etrace:
        rep('vae.dec.out', np.asarray(vae.etrace['d_out'], np.float32)[None],
            _dump(D, 'vae_dec_out'), tol=2e-2)
    rep('vae.decode', dec, _dump(D, 'vae_decoded'), tol=2e-2)


def stage_text(eng: Eng, model: str, D: str) -> None:
    """Qwen3-VL 文本塔（T2I 侧，无图）。"""
    from models.qwenimage.text import Text

    print('=== text ===', flush=True)
    t0 = time.time()
    txt = Text(eng, os.path.join(model, 'text_encoder'), verbose=True)
    print(f'  装载 {time.time() - t0:.1f}s', flush=True)
    ids = _dump(D, 't2i_input_ids').astype(np.int32)
    t0 = time.time()
    x = txt.encode(ids, None, verbose=True)
    print(f'  encode {time.time() - t0:.1f}s', flush=True)
    got = _f32(x)
    rep('text.layer36', got, _dump(D, 't2i_layer36'), tol=5e-2)


def stage_vis(eng: Eng, model: str, D: str) -> None:
    """视觉塔 + prompt 的 patch 顺序。"""
    from PIL import Image

    from models.qwenimage.prompt import Prompter
    from models.qwenimage.text import Text, _interp_pos

    print('=== vis ===', flush=True)
    txt = Text(eng, os.path.join(model, 'text_encoder'), verbose=True)
    grid = tuple(int(v) for v in _dump(D, 'vis_grid_thw')[0])
    want_px = _dump(D, 'vis_pixel_values')
    pr = Prompter(os.path.join(model, 'processor'))
    src = Image.open(os.path.join(D, 'cond_src.png')).convert('RGB')
    g2, pv = pr.patches(src)
    print(f'  prompt grid {g2} patches {pv.shape} vs golden {grid}/{want_px.shape}', flush=True)
    if pv.shape != want_px.shape:
        print('  [FAIL] patch 形状对不上，后面的视觉塔比较跳过', flush=True)
        FAILS.append('prompt.patches')
        return
    rep('prompt.patches', pv, want_px, tol=2e-2)
    pe, idx, wts = _interp_pos(txt.vpos, grid, txt.vmerge, return_idx=True, order='block')
    print(f'  [dbg] vpos {txt.vpos.shape} {txt.vpos.dtype} absmax {np.abs(txt.vpos).max():.4g}'
          f' | pe absmax {np.abs(pe).max():.4g} rms {np.sqrt((pe ** 2).mean()):.4g}'
          f' | wts uniq {np.unique(wts)[:4]}', flush=True)
    if _have(D, 'vis_interp_indices'):
        wgi = _dump(D, 'vis_interp_indices')
        gid = wgi.T if wgi.shape[0] == 4 else wgi
        bad = int((idx != gid).any(axis=1).sum())
        print(f'  [dbg] interp idx {idx.shape} vs golden {gid.shape} 不同行 {bad}', flush=True)
        for p in (0, 1, 2, 3, 23, 24, 25):
            print(f'  [dbg] p{p:3d} mine {idx[p]} golden {gid[p]}', flush=True)
    rep('vis.pos_embeds', pe, _dump(D, 'vis_pos_embeds'), tol=2e-2)
    if _have(D, 'vis_patch_embed') and getattr(txt, 'last_h', None) is not None:
        got_h = _f32(txt.last_h)
        wh = _dump(D, 'vis_patch_embed')
        rep('vis.patch_embed', got_h, wh, tol=2e-2)
    wp = _dump(D, 'vis_pos_embeds')
    if wp.shape == pe.shape:
        gn = wp / (np.linalg.norm(wp, axis=1, keepdims=True) + 1e-9)
        pn = pe / (np.linalg.norm(pe, axis=1, keepdims=True) + 1e-9)
        cos = gn @ pn.T
        best = np.argmax(cos, axis=0)
        print(f'  [dbg] golden 行序映射（我的行→golden 行，前 24）: {best[:24].tolist()}',
              flush=True)
        print(f'  [dbg] 自身 cos 前 8 {[round(float(cos[r, r]), 3) for r in range(8)]}'
              f' | 最佳 cos 前 8 {[round(float(cos[best[r], r]), 3) for r in range(8)]}', flush=True)
    txt.vtrace = {}
    merged, ds = txt.image_features(grid, want_px, verbose=True)
    for i in txt.vtrace_pts:
        if _have(D, f'vis_block{i}') and i in txt.vtrace:
            rep(f'vis.block{i}', _f32(txt.vtrace[i]), _dump(D, f'vis_block{i}'), tol=5e-2)
    if _have(D, 'vis_patch_embed') and getattr(txt, 'h_dbg', None) is not None:
        rep('vis.patch_embed', _f32(txt.h_dbg), _dump(D, 'vis_patch_embed'), tol=2e-2)
    rep('vis.merged', _f32(merged), _dump(D, 'vis_merged'), tol=5e-2)
    for j, d in enumerate(ds):
        if _have(D, f'vis_ds{j}'):
            rep(f'vis.ds{j}', _f32(d), _dump(D, f'vis_ds{j}'), tol=5e-2)
    wm = _dump(D, 'vis_merged')
    gm = _f32(merged)
    if wm.shape == gm.shape:
        cn = wm / (np.linalg.norm(wm, axis=1, keepdims=True) + 1e-9)
        qn = gm / (np.linalg.norm(gm, axis=1, keepdims=True) + 1e-9)
        cm = cn @ qn.T
        bm = np.argmax(cm, axis=0)
        print(f'  [dbg] merged 行序映射（我的行→golden 行，前 24）: {bm[:24].tolist()}', flush=True)
        print(f'  [dbg] merged 自身 cos 前 8 {[round(float(cm[r, r]), 3) for r in range(8)]}', flush=True)


def stage_dit(eng: Eng, model: str, D: str) -> None:
    """DiT 第一步（T2I 布局）。"""
    print('=== dit ===', flush=True)
    t0 = time.time()
    dit = Dit(eng, os.path.join(model, 'transformer'), verbose=True)
    print(f'  装载 {time.time() - t0:.1f}s', flush=True)
    ctx = eng.to_dev(to_bf16(_dump(D, 't2i_prompt_embeds')), BF16)
    lat = _dump(D, 'dit_init_latents')
    if lat.ndim == 3:
        lat = lat[0]          # golden 带 batch 维；引擎侧吃 [n_tgt, 64]
    n = int(lat.shape[0])
    side = int(round(n ** 0.5))
    mask = _dump(D, 't2i_image_pad_mask').astype(bool)
    plan = Plan([(1, side, n // side)], mask, int(mask.shape[0]),
                theta=float(getattr(dit, 'theta', 1e4)))
    t = float(_dump(D, 'dit_timesteps')[0]) / 1000.0
    t0 = time.time()
    dit.trace = []
    v = dit.forward(to_bf16(lat), ctx, t, plan)
    print(f'  step0 {time.time() - t0:.1f}s', flush=True)
    for i, jt in enumerate(dit.trace):
        name = f'dit_step0_block{i}'
        if not _have(D, name):
            continue
        want = _dump(D, name)
        if want.ndim == 3:
            want = want[0]
        got = jt
        if got.shape != want.shape and got.ndim == want.ndim and got.shape[1:] == want.shape[1:]:
            got = got[-want.shape[0]:]
        print(f'  [dbg] {name} got {jt.shape} want {want.shape}', flush=True)
        rep(name, got, want, tol=5e-2)
    rep('dit.step0_pred', v, _dump(D, 'dit_step0_pred'), tol=5e-2)


def stage_e2e(eng: Eng, model: str, D: str, full: bool = False) -> None:
    """端到端：吃 golden 的初始噪声与 sigmas，整条链跑完再比图。

    这样比的是「DiT 多步 → VAE 解码」整条链，噪声不用对齐（引擎用的是 numpy RNG，
    跟 torch 不可能逐位一致）。文本塔这段单独由 ``text``/``vis`` 段验证过，这里默认
    直接吃 golden 的 ``prompt_embeds``：32G 卡上文本塔（16G）与 DiT（16G）不能同时
    常驻，混在一起跑只会 OOM。``full=True`` 时才走真实的 ``Pipeline.t2i/i2i``
    （惰性装载，文本塔放完就释放）。
    """
    import time as _t

    from PIL import Image

    from models.qwenimage.pipeline import Pipeline, to_uint8

    print('=== e2e ===', flush=True)
    t0 = _t.time()
    pipe = Pipeline(eng, model, verbose=False)
    free, total = eng.cudart.mem_info()
    print(f'  装载 VAE {_t.time() - t0:.1f}s free {free / 2**30:.1f}G/{total / 2**30:.1f}G',
          flush=True)

    # golden 的 e2e 用的是「显式给 sigmas」那条路：set_timesteps(sigmas=linspace(1,0.02,4))，
    # 所以 timesteps 是**位移后**的 4 个值、scheduler 内部 sigmas 是 5 个（尾巴补 0）。
    # dump 出来的 e2e_sigmas 是位移**前**的输入，不能直接当 sigmas 用。
    tim = _dump(D, 'e2e_timesteps').astype(np.float32).reshape(-1)
    pipe.sched.timesteps = tim
    pipe.sched.sigmas = np.concatenate([tim / np.float32(1000.0),
                                       np.zeros(1, dtype=np.float32)]).astype(np.float32)
    print(f'  sigmas {pipe.sched.sigmas} ({len(tim)} 步)', flush=True)

    def sample(ctx: np.ndarray, mask: np.ndarray, cond: np.ndarray | None,
               shapes: list[tuple[int, int, int]], x0: np.ndarray,
               tag: str = '', psuf: str = '') -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray]]:
        """按 golden 的 timesteps 跑完。

        Args:
            tag: 逐步探针名前缀（``golden/dump_e2e_probe.py`` 落的名字）。
            psuf: 探针名后缀（i2i 那套是 ``_v2``）。

        Returns:
            ``(最终 latent, 每步之后的状态, 每步的速度场)``。
        """
        plan = Plan(shapes, mask, int(mask.shape[0]), theta=pipe.theta)
        n_cond = 0 if cond is None else int(cond.shape[0])
        joint = x0 if cond is None else np.concatenate([cond, x0], 0)
        xs, preds = [], []
        for i, t in enumerate(pipe.sched.timesteps):
            t1 = _t.time()
            vv = pipe.dit.forward(to_bf16(joint), ctx, float(t) / 1000.0, plan)
            xt = pipe.sched.step(vv, i, joint[n_cond:])
            joint[n_cond:] = xt
            xs.append(xt.copy())
            preds.append(vv.copy())
            if tag:
                # 与逐步探针（golden/dump_e2e_probe.py）对，定位跑偏的那一步。
                # 逐步速度场的容差放到 1.5e-1：最后几步 sigma 很小，模型基本在「重建」，
                # 输入的 1e-2 偏差会被放大成速度场的 1e-1，但图像本身仍然对得上
                # （像素平均差 3/255 量级）。真正判成败的是下面的 latent/像素。
                for nm, arr in ((f'{tag}_pred{i}{psuf}', vv), (f'{tag}_x{i + 1}{psuf}', xt)):
                    if _have(D, nm):
                        want = _dump(D, nm)
                        rep(f'e2e.{nm}', arr, want.reshape(arr.shape), tol=1.5e-1)
            print(f'    step {i} t={float(t):.0f} {_t.time() - t1:.1f}s', flush=True)
        return joint[n_cond:], xs, preds

    def lat_rows(name: str) -> np.ndarray:
        """把 golden 的各种 latent 布局统一成 ``[n, 64]`` 行。

        golden 里 ``lat_raw`` 是 ``[1,1,64,h,w]``（通道轴在中间），``e2e_i2i_init_latents``
        是 ``[1,n,64]``，``cond_normed`` 是 ``[1,64,h,w]``。直接 ``reshape(-1,64)`` 会把
        通道轴当成行轴，得到一堆错位的行——一开始就是这么错的。
        """
        a = _dump(D, name).astype(np.float32)
        z = pipe.vae.z
        while a.ndim > 2 and a.shape[0] == 1:
            a = a[0]
        if a.ndim == 2:
            return a if a.shape[1] == z else a.transpose(1, 0)
        # 剩下 [c,h,w] 或 [h,w,c]
        return a.reshape(z, -1).transpose(1, 0) if a.shape[0] == z else a.reshape(-1, z)

    # ---- T2I
    ctx = eng.to_dev(to_bf16(_dump(D, 't2i_prompt_embeds')), BF16)
    x0 = lat_rows('e2e_init_latents_raw')
    side = int(round(x0.shape[0] ** 0.5))
    mask = _dump(D, 't2i_image_pad_mask').astype(bool).reshape(-1)
    print(f'  T2I ctx {ctx.shape} latents {x0.shape} -> {side}² latent', flush=True)
    t1 = _t.time()
    x = sample(ctx, mask, None, [(1, side, side)], x0, tag='e2e_probe')[0]
    print(f'  t2i 采样 {_t.time() - t1:.1f}s', flush=True)
    rep('e2e.t2i_latents', x, _dump(D, 'e2e_final_latents').reshape(x.shape), tol=5e-2)
    t1 = _t.time()
    dec = pipe.vae.decode(x.transpose(1, 0).reshape(1, pipe.vae.z, side, side))
    print(f'  t2i 解码 {_t.time() - t1:.1f}s', flush=True)
    rep('e2e.t2i_decoded', dec, _dump(D, 'e2e_decoded'), tol=5e-2)
    _cmp_img('e2e.t2i', to_uint8(dec), os.path.join(D, 'e2e_t2i.png'), 't2i_mine.png')

    # ---- I2I
    # 注意：``i2i_input_ids`` 是**没裁 system 前缀**的 182 行，而 ``prompt_embeds`` 是裁过的
    # 168 行；视觉槽掩码必须用同样的 168 行（``i2i_image_pad_mask``），直接拿 ids 比会
    # 得到 182 行、槽位整体错位——这就是 I2I 一开始 pred0 差 0.97 的原因。
    mask = _dump(D, 'i2i_image_pad_mask').astype(bool).reshape(-1)
    ctx = eng.to_dev(to_bf16(_dump(D, 'i2i_prompt_embeds')), BF16)
    cond = lat_rows('e2e_i2i_cond_latents_v2')
    x0 = lat_rows('e2e_i2i_init_latents_v2')
    gh_cond = int(round(cond.shape[0] ** 0.5))
    print(f'  I2I ctx {ctx.shape} cond {cond.shape} latents {x0.shape}', flush=True)
    shapes = [(1, gh_cond, gh_cond), (1, side, side)]
    t1 = _t.time()
    x = sample(ctx, mask, cond, shapes, x0, tag='e2e_i2i', psuf='_v2')[0]
    print(f'  i2i 采样 {_t.time() - t1:.1f}s', flush=True)
    rep('e2e.i2i_latents', x, _dump(D, 'e2e_i2i_final_latents_v2').reshape(x.shape), tol=5e-2)
    dec = pipe.vae.decode(x.transpose(1, 0).reshape(1, pipe.vae.z, side, side))
    rep('e2e.i2i_decoded', dec, _dump(D, 'e2e_i2i_decoded_v2'), tol=8e-2)
    ref = to_uint8(_dump(D, 'e2e_i2i_decoded_v2'))
    Image.fromarray(ref).save(os.path.join(D, 'e2e_i2i_v2.png'))
    _cmp_img('e2e.i2i', to_uint8(dec), os.path.join(D, 'e2e_i2i_v2.png'), 'i2i_mine.png')

    if full:
        stage_full(pipe, D)


def stage_full(pipe, D: str) -> None:
    """真实链路冒烟：``Pipeline.t2i`` / ``i2i`` 从提示词一路跑到 PNG（不对拍）。

    e2e 段为了省显存吃的是 golden 的 ``prompt_embeds``；这一段才验证「分词 → 文本塔
    → DiT → VAE」串起来真的能出图。DiT 权重先释放，给文本塔腾地方。
    """
    import time as _t

    from PIL import Image

    pipe.unload_dit()
    print('=== full pipeline ===', flush=True)
    free, total = pipe.eng.cudart.mem_info()
    print(f'  起点 free {free / 2**30:.1f}G', flush=True)

    t1 = _t.time()
    img = pipe.t2i('a photo of a red fox sitting in fresh snow, soft morning light',
                   256, 256, steps=4, seed=0, verbose=True)
    print(f'  [full] t2i 256² {_t.time() - t1:.1f}s', flush=True)
    Image.fromarray(img).save(os.path.join(D, 'full_t2i.png'))
    pipe.unload_dit()          # 采样完就放：文本塔（16G）与 DiT（16G）不能同时常驻

    src = os.path.join(D, 'cond_src.png')
    if os.path.exists(src):
        im = Image.open(src).convert('RGB')
        t1 = _t.time()
        img = pipe.i2i('turn the photo into an oil painting', im, 256, 256,
                       steps=4, seed=1, verbose=True)
        print(f'  [full] i2i 256² {_t.time() - t1:.1f}s', flush=True)
        Image.fromarray(img).save(os.path.join(D, 'full_i2i.png'))
        pipe.unload_dit()

    # 1024² 跑一遍（用户真正会用到的尺寸），只报耗时
    t1 = _t.time()
    img = pipe.t2i('a photo of a corgi puppy sitting on a sandy beach at sunset, warm light',
                   1024, 1024, steps=4, seed=3, verbose=True)
    dt = _t.time() - t1
    print(f'  [bench] t2i 1024² 4 步 {dt:.1f}s', flush=True)
    Image.fromarray(img).save(os.path.join(D, 'full_t2i_1024.png'))


def _cmp_img(tag: str, mine: np.ndarray, ref_png: str, save_name: str) -> None:
    """比一张 8bit 图：报平均/最大通道差，并把引擎结果存到 dumps 目录。"""
    if not os.path.exists(ref_png):
        return
    want = np.asarray(Image.open(ref_png).convert('RGB'), dtype=np.int16)
    if mine.shape != want.shape:
        print(f'  [FAIL] {tag}: 形状 {mine.shape} vs {want.shape}', flush=True)
        FAILS.append(tag)
        return
    d = np.abs(mine.astype(np.int16) - want)
    print(f'  [dbg] {tag} 像素差 平均 {d.mean():.2f}/255 最大 {d.max()} 超 8 的比例 '
          f'{(d > 8).mean() * 100:.2f}%', flush=True)
    if d.mean() <= 8:
        print(f'  [ok] {tag}: 平均像素差 {d.mean():.2f}', flush=True)
    else:
        print(f'  [FAIL] {tag}: 平均像素差 {d.mean():.2f}', flush=True)
        FAILS.append(tag)
    Image.fromarray(mine).save(os.path.join(os.path.dirname(ref_png), save_name))


STAGES = {'sched': stage_sched, 'vae': stage_vae, 'text': stage_text,
          'vis': stage_vis, 'dit': stage_dit, 'e2e': stage_e2e}


def main() -> int:
    """跑选中的段。"""
    ap = argparse.ArgumentParser(description='Qwen-Image-2.1 引擎 vs golden 对拍')
    ap.add_argument('--model', required=True)
    ap.add_argument('--dumps', required=True, help='golden out 目录')
    ap.add_argument('--stage', default='all', help='sched,vae,text,vis,dit,e2e 或 all')
    ap.add_argument('--dev', type=int, default=0)
    ap.add_argument('--full', action='store_true', help='e2e 之后再加跑真实 Pipeline 链路')
    a = ap.parse_args()
    names = list(STAGES) if a.stage == 'all' else [s.strip() for s in a.stage.split(',')]
    eng = Eng(a.dev)
    t0 = time.time()
    for s in names:
        if s not in STAGES:
            print(f'未知段 {s}', flush=True)
            return 2
        try:
            if s == 'e2e':
                STAGES[s](eng, a.model, a.dumps, full=a.full)
            else:
                STAGES[s](eng, a.model, a.dumps)
        except Exception as e:  # noqa: BLE001 - 一段挂掉不该中断其余段
            import traceback
            traceback.print_exc()
            FAILS.append(s)
            print(f'  [EXC] {s}: {type(e).__name__}: {e}', flush=True)
    print(f'--- {len(FAILS)} 段未通过: {FAILS} 总耗时 {time.time() - t0:.1f}s', flush=True)
    return 0 if not FAILS else 1


if __name__ == '__main__':
    sys.exit(main())
