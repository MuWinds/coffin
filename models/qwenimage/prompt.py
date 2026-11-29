"""Qwen-Image-2.1 的提示词与图像预处理：模板、分词、图像 token 展开、patch 切块。

Module: ``coffin/models/qwenimage``。**不 import torch**：分词走 ``tokenizers``（Rust
绑定，numpy 进出），图像走 ``PIL`` + ``numpy``。

和官方 ``QwenImage21Pipeline._get_qwen_prompt_embeds`` 逐项对齐的三处细节，任何一处
偏了都会让条件变成噪声级：

* 模板是**裸字符串**直接进分词器，不走 ``apply_chat_template``（两者切出来的 id 不同）；
* 开头那段 system 前缀的 id 要**丢掉**（``_drop_idx``），文本塔只吃对话体（14 个 id，
  由前缀自身分词得到，不写死）；
* 每个 ``<|image_pad|>`` 要按 ``(h/16)*(w/16)/merge²`` 展开成一组图像 token，展开位置
  就是 DiT 侧 ``img_mask`` 为真的位置。

Constraints:
    * ``smart_resize`` 的取整必须先按 ``factor = patch * merge`` 折到整倍，再受
      min/max_pixels 夹逼；顺序反了会出现非整倍的边长，patch 切块直接对不上格。
    * ``pixel_values`` 是 ``[num_patches, 3 * 2 * 16 * 16]``，通道在最外层、时间维把同一
      帧复制两次（``temporal_patch_size=2``）；这与视觉塔 patch_embed 的卷积核布局
      ``(2, 16, 16)`` 一一对应。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

SYS_PROMPT = 'Comprehend and analyze the provided prompt.'

#: 文生图模板（``{}`` 处填提示词）。
T2I_TEMPLATE = (
    f'<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n'
    '<|im_start|>user\n{}<|im_end|>\n'
    '<|im_start|>assistant\n'
)

#: 图生图模板：一段 ``<image1>`` 占位，多图时按 ``_multi_image_template`` 追加。
TI2I_TEMPLATE = (
    f'<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n'
    '<|im_start|>user\n<image1><|vision_start|><|image_pad|><|vision_end|>{}<|im_end|>\n'
    '<|im_start|>assistant\n'
)

#: 图像前缀里的字符串（不计入前缀 id，因为它属于 user 段）。
_IMG_SLOT = '<image1><|vision_start|><|image_pad|><|vision_end|>'


class SmartResize:
    """官方 ``smart_resize``：折到 ``factor`` 整倍并受像素上下限夹逼。

    Attributes:
        factor: patch × merge。
        lo: ``min_pixels``。
        hi: ``max_pixels``。
    """

    def __init__(self, factor: int, lo: int, hi: int) -> None:
        """记录三个约束。

        Args:
            factor: 边长必须是它的倍数。
            lo: 最小像素数。
            hi: 最大像素数。
        """
        self.factor = factor
        self.lo = lo
        self.hi = hi

    def _round(self, v: float) -> int:
        """四舍五入到 ``factor`` 的倍数（银行家舍入，与 ``round_by_factor`` 一致）。"""
        return int(round(v / self.factor)) * self.factor

    def __call__(self, height: int, width: int) -> tuple[int, int]:
        """算出缩放后的 ``(h, w)``。

        Args:
            height: 原高。
            width: 原宽。

        Returns:
            ``(h, w)``，都是 ``factor`` 的整倍，且在 ``[lo, hi]`` 像素区间内。
        """
        if height < width:
            height, width = width, height
        h_bar = max(self.factor, self._round(height))
        w_bar = max(self.factor, self._round(width))
        if h_bar * w_bar > self.hi:
            beta = (height * width / self.hi) ** 0.5
            h_bar = max(self.factor, self._round(height / beta))
            w_bar = max(self.factor, self._round(width / beta))
        elif h_bar * w_bar < self.lo:
            beta = (self.lo / (height * width)) ** 0.5
            h_bar = self._round(height * beta)
            w_bar = self._round(width * beta)
        return h_bar, w_bar


class Prompter:
    """模板 + 分词 + 图像展开，出 id 序列与视觉塔要的 patch。

    Attributes:
        tokenizer: ``tokenizers.Tokenizer``。
        img_token_id: ``<|image_pad|>`` 的 id。
        drop: 要丢掉的 system 前缀 id 数。
        patch: patch 边长（16）。
        merge: 合并边长（2）。
        resize: :class:`SmartResize`。
        mean: 归一化均值（0.5）。
        std: 归一化标准差（0.5）。
    """

    def __init__(self, folder: str | Path) -> None:
        """从 ``processor`` 目录读分词器与预处理参数。

        Args:
            folder: ``processor`` 目录（含 ``tokenizer.json`` 与
                ``preprocessor_config.json``）。

        Raises:
            FileNotFoundError: 目录里缺文件。
        """
        from tokenizers import Tokenizer

        folder = Path(folder)
        self.tokenizer = Tokenizer.from_file(str(folder / 'tokenizer.json'))
        cfg = json.loads((folder / 'preprocessor_config.json').read_text())
        self.patch = int(cfg['patch_size'])
        self.merge = int(cfg['merge_size'])
        size = cfg['size']
        self.resize = SmartResize(self.patch * self.merge, int(size['shortest_edge']),
                                  int(size['longest_edge']))
        self.mean = float(cfg['image_mean'][0])
        self.std = float(cfg['image_std'][0])
        self.temporal = int(cfg['temporal_patch_size'])
        self.img_token_id = self.tokenizer.encode('<|image_pad|>').ids[0]
        self.vis_start = self.tokenizer.encode('<|vision_start|>').ids[0]
        self.vis_end = self.tokenizer.encode('<|vision_end|>').ids[0]
        # 前缀 id 数：直接从模板的 system 段分词得到，比抄 chat_template 稳。
        self.drop = len(self.tokenizer.encode(
            f'<|im_start|>system\n{SYS_PROMPT}<|im_end|>\n').ids)

    def encode_text(self, prompt: str) -> np.ndarray:
        """文生图：模板套提示词，丢掉 system 前缀。

        Args:
            prompt: 用户提示词。

        Returns:
            ``[S]`` int32。
        """
        text = T2I_TEMPLATE.format(prompt if prompt else ' ')
        ids = np.asarray(self.tokenizer.encode(text).ids, dtype=np.int32)
        return ids[self.drop:]

    def encode_image(self, prompt: str, images: list[Any]) -> tuple[np.ndarray, list[tuple[int, int, int]],
                                                                    np.ndarray]:
        """图生图：模板 + 多图占位，展开图像 token，切 patch。

        Args:
            prompt: 用户提示词。
            images: ``PIL.Image`` 列表（RGB；带 alpha 的由调用方先合成到白底）。

        Returns:
            ``(ids, grids, pixel_values)``：``ids`` 为 ``[S]`` int32；``grids`` 是每张图
            ``(t, h/16, w/16)``；``pixel_values`` 为 ``[sum(h*w), 1536]`` fp32。
        """
        if not images:
            raise ValueError('encode_image needs at least one image')
        slot = _IMG_SLOT
        for i in range(2, len(images) + 1):
            slot += f' <image{i}><|vision_start|><|image_pad|><|vision_end|>'
        body = TI2I_TEMPLATE.format(prompt if prompt else ' ')
        body = body.replace(_IMG_SLOT, slot)
        ids = np.asarray(self.tokenizer.encode(body).ids, dtype=np.int32)
        ids = ids[self.drop:]

        grids: list[tuple[int, int, int]] = []
        patches: list[np.ndarray] = []
        for img in images:
            grid, vals = self.patches(img)
            grids.append(grid)
            patches.append(vals)
        pixel_values = np.concatenate(patches, 0)

        # 每个 <|image_pad|> 展开成该图的视觉 token 数（按出现顺序）。
        out: list[int] = []
        cursor = 0
        for v in ids.tolist():
            if v != self.img_token_id:
                out.append(v)
                continue
            t, gh, gw = grids[cursor]
            cursor += 1
            out.extend([self.img_token_id] * (t * gh * gw // (self.merge ** 2)))
        return np.asarray(out, dtype=np.int32), grids, pixel_values

    def patches(self, image: Any) -> tuple[tuple[int, int, int], np.ndarray]:
        """一张图 → ``grid`` 与 ``[h*w, 1536]`` patch 矩阵。

        Args:
            image: ``PIL.Image``（任意模式，内部转 RGB）。

        Returns:
            ``((1, h/16, w/16), pixel_values)``。
        """
        from PIL import Image

        img = image.convert('RGB')
        w, h = img.size
        rh, rw = self.resize(h, w)
        img = img.resize((rw, rh), Image.BICUBIC)
        grid = (1, rh // self.patch, rw // self.patch)

        arr = np.asarray(img, dtype=np.float32) / 255.0
        arr = (arr - self.mean) / self.std
        # [C, H, W]
        arr = arr.transpose(2, 0, 1)

        ph = pw = self.patch
        c, hh, ww = arr.shape
        gh, gw, m = grid[1], grid[2], self.merge
        blocks = arr.reshape(c, gh, ph, gw, pw)
        # 两个顺序都得照 Qwen 抄，错任一个都不会报错、只会把图悄悄编歪：
        #   1) patch 的行序是 (gh/m, m, gw/m, m)——merge 窗口里的 4 个 patch 必须相邻，
        #      因为 merger 直接 view(-1, 4C) 把这 4 个拼成 1 个 token，pos_embed 也按这个序展开；
        #   2) 每个 patch 的 1536 维内部是 (C, T, ph, pw)，对应的就是 PatchEmbed 的
        #      view(-1, in_channels, T, ph, pw)。
        blocks = blocks.reshape(c, gh // m, m, ph, gw // m, m, pw)
        blocks = blocks.transpose(1, 4, 2, 5, 0, 3, 6)
        blocks = np.expand_dims(blocks, 5)
        blocks = np.repeat(blocks, self.temporal, axis=5)
        vals = blocks.reshape(gh * gw, c * self.temporal * ph * pw)
        return grid, np.ascontiguousarray(vals, dtype=np.float32)
