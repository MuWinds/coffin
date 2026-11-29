"""Qwen-Image-2.1 的 T2I / I2I 编排（纯 cxrt，推理全程不碰 torch）。

一条链路：``prompt.py`` 出 token/patch → ``text.py``（Qwen3-VL）出 ``prompt_embeds``
→ ``Dit`` + ``Scheduler`` 迭代 → ``vae.py`` 解码出图。

T2I 与 I2I 只差三件事，别写成两套：

* 提示词模板：T2I 直接套 ``T2I_TEMPLATE``；I2I 在 user 段插
  ``<image1><|vision_start|><|image_pad|><|vision_end|>``，于是 ``ids`` 里多了
  ``t*gh*gw/4`` 个图像槽，视觉塔的输出被 scatter 进去。
* DiT 的 ``img_shapes``：T2I 只有目标图一项；I2I 条件图在前、目标图最后，
  条件图的 latent 行**固定不动**，采样只更新尾部 ``n_tgt`` 行。
* ``Plan`` 的 ``mask``：T2I 全 False；I2I 在图像槽位置 True（每个槽代表 2×2 个
  latent token，``SLOT=4`` 由 ``dit.py`` 展开）。

Constraints:
    * 所有算子走 cxrt；宿主侧只用 numpy 做装箱/取整。
    * 目标尺寸必须是 16 的整数倍（VAE 空间 16×）；条件图由 ``SmartResize`` 自己折。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from models.qwenimage.dit import Dit, Plan
from models.qwenimage.prompt import Prompter
from models.qwenimage.rt import Eng, to_bf16
from models.qwenimage.sched import Scheduler
from models.qwenimage.text import IMAGE_TOKEN_ID, Text
from models.qwenimage.vae import Vae


def rgba_of(image) -> np.ndarray:
    """``PIL.Image`` → ``[4, H, W]`` fp32 ``[-1, 1]``，第 4 通道填 1。

    Args:
        image: 任意模式的 ``PIL.Image``。

    Returns:
        ``[4, H, W]`` fp32。
    """
    rgb = np.asarray(image.convert('RGB'), dtype=np.float32) / 127.5 - 1.0
    rgba = np.concatenate([rgb.transpose(2, 0, 1),
                           np.ones((1, rgb.shape[0], rgb.shape[1]), dtype=np.float32)], 0)
    return rgba


def to_uint8(pixels: np.ndarray) -> np.ndarray:
    """``[1, 4, H, W]`` fp32 ``[-1, 1]`` → ``[H, W, 3]`` uint8。

    Args:
        pixels: VAE 解码输出（第 4 通道是 alpha 占位）。

    Returns:
        ``[H, W, 3]`` uint8。
    """
    rgb = np.clip((pixels[0, :3] + 1.0) * 0.5, 0.0, 1.0)
    return (rgb * 255.0 + 0.5).astype(np.uint8).transpose(1, 2, 0)


class Pipeline:
    """把四件套装好，暴露 :meth:`t2i` 与 :meth:`i2i`。

    文本塔（8B）与 DiT（20B）一起常驻会撑爆单卡，所以两者都是**用到才装**
    （:attr:`text` / :attr:`dit` 是惰性属性），并在用完后由 :meth:`unload_text`
    / :meth:`unload_dit` 释放回驱动。VAE 只有几百 MB，常驻。

    Attributes:
        text: Qwen3-VL 编码器（惰性）。
        vae: VAE（编码 + 解码）。
        dit: single-stream DiT（惰性）。
        sched: FlowMatch Euler。
        theta: DiT 的 RoPE 底数。
    """

    def __init__(self, eng: Eng, path: str | Path, verbose: bool = True,
                 stage: str | None = None) -> None:
        """装好调度器与分词器；大件按需装。

        Args:
            eng: 算子面。
            path: ``Qwen-Image-2.1`` 模型根目录。
            verbose: 打印装载摘要。
            stage: ``None`` 全装；``'text'`` 只装文本塔；``'dit'`` 只装 DiT。
        """
        self.eng = eng
        self.verbose = verbose
        root = Path(path)
        self.root = root
        self._text: Text | None = None
        self._dit: Dit | None = None
        self.vae = Vae(eng, root / 'vae', verbose)
        self.prompt = Prompter(root / 'processor')
        tc = json.loads((root / 'transformer' / 'config.json').read_text())
        self.theta = float(tc.get('rope_theta', 10000.0))
        if stage == 'text':
            self.text
        elif stage == 'dit':
            self.dit
        c = json.loads((root / 'scheduler' / 'scheduler_config.json').read_text())
        self.sched = Scheduler(
            num_train_timesteps=int(c.get('num_train_timesteps', 1000)),
            terminal=float(c.get('shift_terminal', 0.02)),
            base_seq_len=float(c.get('base_image_seq_len', 256)),
            max_seq_len=float(c.get('max_image_seq_len', 8192)),
            base_shift=float(c.get('base_shift', 0.5)),
            max_shift=float(c.get('max_shift', 0.9)),
        )

    # ---------------------------------------------------------------- 惰性装载

    @property
    def text(self) -> Text:
        """文本塔（首次访问时装载）。"""
        if self._text is None:
            if self.verbose:
                print('  [load] text_encoder', flush=True)
            self._text = Text(self.eng, self.root / 'text_encoder', self.verbose)
        return self._text

    @property
    def dit(self) -> Dit:
        """DiT（首次访问时装载）。"""
        if self._dit is None:
            if self.verbose:
                print('  [load] transformer', flush=True)
            self._dit = Dit(self.eng, self.root / 'transformer', self.verbose)
        return self._dit

    def unload_text(self) -> None:
        """释放文本塔权重（编码完成后立刻调，给 DiT 腾地方）。"""
        self._text = None
        self.eng.trim()

    def unload_dit(self) -> None:
        """释放 DiT 权重（采样完成后可调）。"""
        self._dit = None
        self.eng.trim()

    def stats(self) -> str:
        """一行显存池状态。"""
        return self.eng.stats()

    # ---------------------------------------------------------------- 内部

    def _sample(self, ctx, mask: np.ndarray, cond: np.ndarray | None, shapes: list[tuple[int, int, int]],
                steps: int, seed: int, verbose: bool) -> np.ndarray:
        """跑采样循环，返回目标 latent（已反归一化前的归一化态）。

        Args:
            ctx: ``[s_vlm, 4096]`` 文本塔输出。
            mask: ``[s_vlm]`` bool，视觉槽位置。
            cond: ``[n_cond, 64]`` 条件图 latent（已归一化）；T2I 给 ``None``。
            shapes: 每张图 ``(1, h_lat, w_lat)``，条件图在前、目标图最后。
            steps: 采样步数。
            seed: 噪声种子。
            verbose: 逐步打印。

        Returns:
            ``[n_tgt, 64]`` fp32。
        """
        eng = self.eng
        n_tgt = int(np.prod(shapes[-1]))
        plan = Plan(shapes, mask, int(mask.shape[0]), theta=self.theta)
        rng = np.random.default_rng(seed)
        x = rng.standard_normal((n_tgt, self.vae.z)).astype(np.float32)
        cond_rows = 0 if cond is None else int(cond.shape[0])
        if cond is not None and cond_rows != plan.n - n_tgt:
            raise ValueError(f'条件 latent {cond_rows} 行，布局要 {plan.n - n_tgt} 行')
        joint = x if cond is None else np.concatenate([cond.astype(np.float32), x], 0)
        ts = self.sched.set_timesteps(steps, n_tgt)
        for i, t in enumerate(ts):
            t0 = time.time()
            v = self.dit.forward(to_bf16(joint), ctx, float(t) / 1000.0, plan)
            x = self.sched.step(v, i, x)
            if cond is not None:
                joint[cond_rows:] = x
            else:
                joint = x
            if verbose:
                print(f'  [sample] step {i} t={float(t):.1f} {1000 * (time.time() - t0):.0f} ms',
                      flush=True)
        return x

    def _decode(self, x: np.ndarray, hw: tuple[int, int], verbose: bool) -> np.ndarray:
        """``[n_tgt, 64]`` → ``[1, 4, H, W]`` 像素。

        Args:
            x: 目标 latent（归一化态）。
            hw: ``(h_lat, w_lat)``。
            verbose: 打耗时。

        Returns:
            ``[1, 4, H, W]`` fp32，``[-1, 1]``。
        """
        z = x.transpose(1, 0).reshape(1, self.vae.z, hw[0], hw[1])
        return self.vae.decode(z, verbose=verbose)

    # ---------------------------------------------------------------- 对外

    def t2i(self, prompt: str, height: int = 1024, width: int = 1024, steps: int = 4,
            seed: int = 0, verbose: bool = False) -> np.ndarray:
        """文生图。

        Args:
            prompt: 提示词。
            height: 输出高（16 的倍数）。
            width: 输出宽（16 的倍数）。
            steps: 采样步数。
            seed: 噪声种子。
            verbose: 逐步打印。

        Returns:
            ``[H, W, 3]`` uint8。
        """
        ids = self.prompt.encode_text(prompt)
        ctx = self.text.encode(ids, None, verbose=verbose)
        self.unload_text()          # 8B 让位给 DiT
        hw = (height // 16, width // 16)
        x = self._sample(ctx, np.zeros(len(ids), dtype=bool), None,
                        [(1, hw[0], hw[1])], steps, seed, verbose)
        return to_uint8(self._decode(x, hw, verbose))

    def i2i(self, prompt: str, image, height: int | None = None, width: int | None = None,
            steps: int = 4, seed: int = 0, verbose: bool = False) -> np.ndarray:
        """图生图（图像编辑）。

        Args:
            prompt: 编辑指令。
            image: ``PIL.Image`` 条件图。
            height: 输出高；``None`` 时按条件图折到 16 的倍数。
            width: 输出宽；``None`` 同上。
            steps: 采样步数。
            seed: 噪声种子。
            verbose: 逐步打印。

        Returns:
            ``[H, W, 3]`` uint8。
        """
        ids, grids, patches = self.prompt.encode_image(prompt, [image])
        ctx = self.text.encode(ids, [(g, p) for g, p in zip(grids, _split_patches(grids, patches))],
                               verbose=verbose)
        self.unload_text()
        mask = ids == IMAGE_TOKEN_ID
        h, w = image.size[1], image.size[0]
        height = int(height or (h - h % 16))
        width = int(width or (w - w % 16))
        # 条件图先编码：注意它的 latent 格用的是 SmartResize 之后的尺寸，不是输出尺寸。
        cond_px = rgba_of(image.resize((grids[0][2] * 16, grids[0][1] * 16)))
        cond = self.vae.encode(cond_px, verbose=verbose)
        cond = cond.reshape(self.vae.z, -1).transpose(1, 0).astype(np.float32)
        hw = (height // 16, width // 16)
        shapes = [(1, grids[0][1], grids[0][2]), (1, hw[0], hw[1])]
        x = self._sample(ctx, mask, cond, shapes, steps, seed, verbose)
        return to_uint8(self._decode(x, hw, verbose))


def _split_patches(grids: list[tuple[int, int, int]], patches: np.ndarray) -> list[np.ndarray]:
    """把多图合并的 ``[sum(h*w), 1536]`` 按每图 token 数切开。

    Args:
        grids: 每张图 ``(t, gh, gw)``。
        patches: 拼接后的 patch 矩阵。

    Returns:
        每图一份 ``[gh*gw, 1536]``。
    """
    out = []
    at = 0
    for t, gh, gw in grids:
        n = t * gh * gw
        out.append(patches[at:at + n])
        at += n
    if at != patches.shape[0]:
        raise ValueError(f'patch 行数 {patches.shape[0]} 与 grids 合计 {at} 不符')
    return out
