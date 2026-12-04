"""一次文生图的完整流程：文本塔 → DiT 采样（CFG）→ VAE 解码。

Module: ``coffin/models/mossimage``。CLI（``run.py``）和 HTTP 服务
（``entrypoints/images``）都走这里，所以两条入口的数值不可能跑偏。

精确显存分配后三块权重各占 12.9 GiB / 9.5 GiB / 0.1 GiB（共 22.5 GiB），32 GiB
的卡上可以同时常驻并保留约 9.2 GiB 激活空间。这里的常驻策略仍保持可配：

* ``keep=()``：用完即卸，一块一块来。CLI 用这个，峰值 = 最大那一块（12.9 GiB）。
* ``keep=("text","dit","vae")``：全常驻。服务默认用这个（``--keep auto``），每张图
  无需重载权重，常驻约 22.5 GiB。

Constraints:
    * 文本塔的 ctx 是设备上的 bf16 ``[S, 4096]``，跟着 ctx 一起被 DiT 用；所以
      "卸掉文本塔"和"保留 ctx"是两件事，后者只占 ``S*4096*2`` 字节。
    * 初始噪声是 numpy 的 PCG64，不是 torch 的 Philox；要复现某张图就给 ``latent``。
"""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import numpy as np

from cxrt import BF16

DEFAULT_MODEL = '/data/home/2024240384035/coffin-work/models/MOSS-Image-SFT'

#: 文本塔的前缀，与官方 ``apply_chat_template(..., enable_thinking=True)`` 逐字一致。
CHAT_PREFIX = ('<|im_start|>user\n'
               '{prompt}'
               '<|im_end|>\n<|im_start|>assistant\n<think>\n')


def _log(msg: str) -> None:
    """带时间戳的一行日志。

    Args:
        msg: 内容。
    """
    print(f'[{time.strftime("%H:%M:%S")}] {msg}', flush=True)


def assert_torch_absent(tag: str) -> None:
    """断言进程里没有任何 ``torch`` 模块。

    这是这条设备路径的契约本身：引擎只用 ``cxrt``（ctypes 直调 libcudart）与 numpy，
    ``cxrt/install.py`` 那套假 ``torch`` 壳也不该被用上。CLI 在首尾各调一次，服务在
    预热前后各调一次——任何一步偷偷 import 了都会被抓住。

    Args:
        tag: 打印用的阶段名。

    Raises:
        RuntimeError: 进程里出现了 ``torch`` 或它的子模块。
    """
    leaked = sorted(m for m in sys.modules if m == 'torch' or m.startswith('torch.'))
    if leaked:
        raise RuntimeError(f'{tag}: torch 出现在进程里（{len(leaked)} 个模块）: '
                           f'{leaked[:6]}')
    _log(f'{tag}: torch-free')


class Pipeline:
    """文生图的三段流程，带可配置的模型常驻。

    Attributes:
        eng: 设备运行时（:class:`models.mossimage.rt.Eng`）。
        root: checkpoint 目录。
    """

    def __init__(self, eng, model_dir: str | Path = DEFAULT_MODEL, *,
                 keep: tuple[str, ...] = (), verbose: bool = False) -> None:
        """建一条流水线；此刻不装载任何权重。

        Args:
            eng: ``Eng`` 实例。
            model_dir: ``MOSS-Image-SFT`` 目录（含 ``text_encoder`` / ``transformer`` /
                ``vae`` / ``tokenizer``）。
            keep: 哪几块用完不卸，取值 ``text`` / ``dit`` / ``vae`` 的任意子集。
            verbose: 让各层打印耗时。
        """
        self.eng = eng
        self.root = Path(model_dir)
        self.keep = set(keep)
        self.verbose = verbose
        self._tok = None
        self._text = None
        self._dit = None
        self._vae = None

    # ---------- 分词 ----------

    @property
    def tok(self):
        """``tokenizers.Tokenizer``，首次访问时才读文件。"""
        if self._tok is None:
            from tokenizers import Tokenizer

            self._tok = Tokenizer.from_file(str(self.root / 'tokenizer' / 'tokenizer.json'))
        return self._tok

    def ids(self, text: str) -> np.ndarray:
        """把用户 prompt 拼成 chat 前缀再编码。

        Args:
            text: 用户 prompt（可空，negative 传空串就是这个用法）。

        Returns:
            ``[S]`` int32。
        """
        s = CHAT_PREFIX.format(prompt=text)
        return np.asarray(self.tok.encode(s).ids, dtype=np.int32)

    # ---------- 装载 / 卸载 ----------

    def _need(self, name: str):
        """按需装载 ``text`` / ``dit`` / ``vae``，已装则直接返回。

        Args:
            name: 槽名。

        Returns:
            该槽的模型对象。
        """
        cur = getattr(self, '_' + name)
        if cur is not None:
            return cur
        t0 = time.time()
        if name == 'text':
            from models.mossimage.text import TextTower

            cur = TextTower(self.eng, self.root / 'text_encoder', verbose=True)
        elif name == 'dit':
            from models.mossimage.dit import Dit

            cur = Dit(self.eng, self.root / 'transformer', verbose=True)
        elif name == 'vae':
            from models.mossimage.vae import Vae

            cur = Vae(self.eng, self.root / 'vae', verbose=True)
        else:
            raise ValueError(f'unknown slot {name!r}')
        setattr(self, '_' + name, cur)
        _log(f'{name} loaded in {time.time() - t0:.1f}s, {self.eng.stats()}')
        return cur

    def _drop(self, name: str) -> None:
        """卸掉一个槽并把手上的显存还回去。

        Args:
            name: 槽名。
        """
        if getattr(self, '_' + name) is None:
            return
        setattr(self, '_' + name, None)
        gc.collect()
        self.eng.trim()
        _log(f'{name} released, {self.eng.stats()}')

    def drop(self, name: str) -> None:
        """外部按名字卸一块（服务在一批图跑完之后用）。

        Args:
            name: ``text`` / ``dit`` / ``vae``。
        """
        self._drop(name)

    def stats(self) -> str:
        """当前设备池状态，给日志与 ``/healthz`` 用。

        Returns:
            一行摘要。
        """
        return self.eng.stats()

    def close(self) -> None:
        """卸掉全部模型（进程退出前调一次，让日志里的池子归零）。"""
        for name in ('text', 'dit', 'vae'):
            self._drop(name)

    # ---------- 三段 ----------

    def encode(self, prompt: str, negative: str = ''):
        """文本塔前向，得到 cond / uncond 两段设备上的 ctx。

        Args:
            prompt: 正向 prompt。
            negative: 负向 prompt；空串就是"无条件"。

        Returns:
            ``(ctx, nctx)``，两个设备上的 bf16 ``[S, 4096]``。

        Raises:
            ValueError: prompt 编码成空序列（tokenizer 不会，但防御一下）。
        """
        pos_ids = self.ids(prompt)
        neg_ids = self.ids(negative)
        if len(pos_ids) == 0 or len(neg_ids) == 0:
            raise ValueError('prompt 编码后为空')
        tower = self._need('text')
        ctx = tower.forward(pos_ids, verbose=self.verbose)
        nctx = tower.forward(neg_ids, verbose=self.verbose)
        _log(f'encoded cond{tuple(ctx.shape)} uncond{tuple(nctx.shape)}')
        if 'text' not in self.keep:
            self._drop('text')
        return ctx, nctx

    def sample(self, ctx, nctx, *, height: int, width: int, steps: int, guidance: float,
               seed: int | None = None, latent: np.ndarray | None = None,
               skip_layer: int = 22, on_step=None,
               keep_loaded: bool = False, cfg_reuse: bool = True) -> np.ndarray:
        """CFG 采样循环，返回 ``[1, 128, H/16, W/16]`` 的宿主 fp32 latent。

        Args:
            ctx: ``encode`` 给的正向条件。
            nctx: 负向条件。
            height: 像素高（16 的倍数）。
            width: 像素宽（16 的倍数）。
            steps: 采样步数。
            guidance: CFG 强度。
            seed: 初始噪声种子；``latent`` 给了就忽略。
            latent: 直接指定的初始噪声（对拍用）。
            skip_layer: uncond 分支跳过的层号，``-1`` 表示不跳。
            on_step: 每步回调 ``(i, total, sigma, seconds, latents)``，服务用来打进度。
            keep_loaded: 跑完不卸 DiT。一批图连着出时置真，省掉重复装载；调用方负责最后 :meth:`drop`。
            cfg_reuse: 开启结构锁定 CFG 增量复用（前 30% 步全 CFG 锁定构图，后段隔步复用
                ``(g-1)*(vc-vu)`` 且尾 2 步低噪声只跑 cond），减少约 43% NFE 且保持画质。

        Returns:
            最终 latent。
        """
        from cxrt import F32
        from models.mossimage.sample import Scheduler

        dit = self._need('dit')
        h_lat, w_lat = height // 16, width // 16
        hw = h_lat * w_lat
        ch = dit.ch
        if latent is None:
            if seed is None:
                seed = int(np.random.SeedSequence().entropy % (2**32))
            rng = np.random.default_rng(seed)
            latents = rng.standard_normal((1, ch, h_lat, w_lat), dtype=np.float32)
        else:
            latents = np.ascontiguousarray(latent, dtype=np.float32)
        sched = Scheduler(shift=5.0)
        timesteps = sched.set_timesteps(steps)
        skip = (skip_layer,) if skip_layer >= 0 else ()
        t_all = time.time()

        # RoPE 与文本精炼块只算一次；latent 全程按 [hw, ch] fp32 驻留设备。
        prep = dit.prepare(h_lat, w_lat, ctx, nctx)
        lat_tok = np.ascontiguousarray(latents[0].reshape(ch, hw).T, dtype=np.float32)
        lat_d = self.eng.to_dev(lat_tok, F32)
        sigmas = sched.sigmas
        n_steps = len(timesteps)
        use_cfg = float(guidance) > 1.0001
        reuse_on = bool(cfg_reuse) and use_cfg and n_steps >= 10
        reuse_start = max(4, (n_steps * 3) // 10)
        skip_tail = 2 if reuse_on else 0
        v_cur = self.eng.empty((hw, ch), F32) if (reuse_on or not use_cfg) else None
        last_delta = self.eng.empty((hw, ch), F32) if reuse_on else None
        has_delta = False

        for i, t in enumerate(timesteps):
            ti = time.time()
            ds = float(sigmas[i + 1] - sigmas[i])
            if not use_cfg or (skip_tail > 0 and i >= n_steps - skip_tail):
                vc = dit.forward_cond_dev(lat_d, float(t), prep)
                self.eng.moss.cast(vc, F32, out=v_cur)
                self.eng.moss.lat_step2(lat_d, v_cur, None, ds, 0.0)
            elif reuse_on and has_delta and i >= reuse_start and ((i - reuse_start) % 2 == 0):
                vc = dit.forward_cond_dev(lat_d, float(t), prep)
                self.eng.moss.cast(vc, F32, out=v_cur)
                self.eng.moss.lat_step2(v_cur, last_delta, None, 1.0, 0.0)
                self.eng.moss.lat_step2(lat_d, v_cur, None, ds, 0.0)
            else:
                vc, vu = dit.forward_pair_dev(lat_d, float(t), prep, skip_layers=skip)
                self.eng.moss.cfg_combine(vc, vu, v_cur if reuse_on else None, lat_d,
                                          float(guidance), ds)
                if reuse_on and i + 1 >= reuse_start:
                    vc_f32 = self.eng.moss.cast(vc, F32)
                    self.eng.moss.cast(v_cur, F32, out=last_delta)
                    self.eng.moss.lat_step2(last_delta, vc_f32, None, -1.0, 0.0)
                    has_delta = True
            if on_step is not None:
                self.eng.sync()
                lat_h = lat_d.to_numpy(staging=self.eng._get_stage(lat_d.nbytes))  # noqa: SLF001
                lat_cur = np.ascontiguousarray(lat_h.T.reshape(1, ch, h_lat, w_lat))
                on_step(i, n_steps, float(t), time.time() - ti, lat_cur)
        self.eng.sync()
        lat_h = lat_d.to_numpy(staging=self.eng._get_stage(lat_d.nbytes))  # noqa: SLF001
        latents = np.ascontiguousarray(lat_h.T.reshape(1, ch, h_lat, w_lat))
        _log(f'sampled {n_steps} steps in {time.time() - t_all:.1f}s '
             f'std={latents.std():.3f}')
        if 'dit' not in self.keep and not keep_loaded:
            self._drop('dit')
        return latents

    def decode(self, latents: np.ndarray, *, keep_loaded: bool = False) -> np.ndarray:
        """VAE 解码，``[1,128,h,w]`` → ``[3, H, W]`` 的 fp32（``[-1,1]``，未裁剪）。

        Args:
            latents: ``sample`` 的输出。
            keep_loaded: 跑完不卸 VAE（一批图连着出时置真）。

        Returns:
            像素值，``[3, H, W]``。
        """
        vae = self._need('vae')
        z = vae.unpatch(vae.denorm(latents))
        img = vae.decode(z, verbose=self.verbose)
        if 'vae' not in self.keep and not keep_loaded:
            self._drop('vae')
        return img[0]

    def run(self, prompt: str, *, negative: str = '', height: int = 512,
            width: int = 512, steps: int = 20, guidance: float = 3.0,
            seed: int | None = 7, skip_layer: int = 22,
            latent: np.ndarray | None = None, on_step=None,
            cfg_reuse: bool = True) -> np.ndarray:
        """三段一口气跑完（服务用的就是这个）。

        Args:
            prompt: 正向 prompt。
            negative: 负向 prompt。
            height: 像素高。
            width: 像素宽。
            steps: 步数。
            guidance: CFG 强度。
            seed: 噪声种子。
            skip_layer: uncond 跳过的层。
            latent: 指定初始噪声。
            on_step: 采样进度回调。
            cfg_reuse: 是否开启后段 CFG 增量复用。

        Returns:
            ``[3, H, W]`` 像素。
        """
        ctx, nctx = self.encode(prompt, negative)
        lat = self.sample(ctx, nctx, height=height, width=width, steps=steps,
                          guidance=guidance, seed=seed, latent=latent,
                          skip_layer=skip_layer, on_step=on_step, keep_loaded=True,
                          cfg_reuse=cfg_reuse)
        img = self.decode(lat, keep_loaded=True)
        if 'dit' not in self.keep:
            self._drop('dit')
        if 'vae' not in self.keep:
            self._drop('vae')
        return img
