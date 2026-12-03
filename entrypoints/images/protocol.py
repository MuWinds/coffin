"""``/v1/images/generations`` 的请求校验与响应编码。

Module: ``coffin/entrypoints/images``。把 OpenAI Images 的线格式翻成本引擎的参数，
并把解码出来的 ``[3, H, W]`` 浮点数组编成客户端要的字节。

Constraints:
    * 只认 **文生图**：``/v1/images/edits`` 与 ``variations`` 不实现（本引擎没有图生图
      encoder，FLUX.2 VAE 只做解码）。
    * ``background=transparent`` 拒绝：VAE 输出 3 通道，没有 alpha，假装支持会让客户端
      拿到一张"透明但其实不透明"的图。
    * 尺寸只要求是 16 的倍数：latent 是 ``H/16 × W/16``。非 1:1 能跑但没做过验收，
      所以不在默认档里。
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass

#: ``quality`` 的合法取值。``high`` / ``auto`` 都用服务端默认步数（20 步二阶多步），
#: ``low`` / ``medium`` 是给"先看构图"用的快档。
QUALITIES = ('low', 'medium', 'high', 'auto')

#: 快档对应的步数，其余档位落到服务端的 ``--steps``。
#:
#: 这两个数是卡上量出来的（``docs/COREX-NO-TORCH.md`` §8.9.1，512²、参考取二阶多步
#: 56 步）：12 步 27.55 dB、14 步 30.53 dB、16 步 28.83 dB、20 步 32.71 dB。**16 步比
#: 14 步差**——步数变了，吸附到训练网格上的 sigma 序列也跟着变，quality 不随步数单调。
FAST_STEPS = {'low': 12, 'medium': 14}

#: 能编出来的格式，PIL 的格式名。
FORMATS = {'png': 'PNG', 'jpeg': 'JPEG', 'webp': 'WEBP'}

#: 单边像素的边界。1024² 是官方主档；512² 是快档。
MIN_SIDE, MAX_SIDE, MULTIPLE = 256, 2048, 16

_SIZE_RE = re.compile(r'^(\d{2,4})\s*[x×*]\s*(\d{2,4})$')


@dataclass
class Request:
    """一条已经校验过的生图请求。

    Attributes:
        prompt: 正向 prompt。
        negative: 负向 prompt（本引擎的扩展字段，OpenAI 没有）。
        height: 像素高。
        width: 像素宽。
        n: 张数。
        steps: 采样步数。
        guidance: CFG 强度。
        seed: 噪声种子；``None`` 表示每次随机。
        output_format: ``png`` / ``jpeg`` / ``webp``。
        response_format: ``b64_json`` 或 ``url``。
        quality: 客户端给的档位名，原样回写进响应。
    """

    prompt: str
    negative: str
    height: int
    width: int
    n: int
    steps: int
    guidance: float
    seed: int | None
    output_format: str
    response_format: str
    quality: str


def parse_size(text) -> tuple[int, int]:
    """解析 ``size`` 字段。

    Args:
        text: ``auto`` / ``"1024x1024"`` / ``"512*512"`` 之类。

    Returns:
        ``(height, width)``。

    Raises:
        ValueError: 形状不认识、不是 16 的倍数、或者超出 ``[256, 2048]``。
    """
    if text is None or text == 'auto':
        return 1024, 1024
    m = _SIZE_RE.match(str(text).strip())
    if not m:
        raise ValueError(f'`size` must look like "1024x1024" or "auto", got {text!r}')
    w, h = int(m.group(1)), int(m.group(2))
    for side, name in ((h, 'height'), (w, 'width')):
        if side % MULTIPLE:
            raise ValueError(f'`size` {name} {side} must be a multiple of {MULTIPLE}')
        if not MIN_SIDE <= side <= MAX_SIDE:
            raise ValueError(f'`size` {name} {side} must be within [{MIN_SIDE}, {MAX_SIDE}]')
    return h, w


def _as_int(value, name: str, lo: int, hi: int) -> int:
    """把 JSON 里的整数取出来并卡范围（``bool`` 不算整数）。

    Args:
        value: 原始值。
        name: 字段名，用于错误信息。
        lo: 下界。
        hi: 上界。

    Returns:
        整数。

    Raises:
        ValueError: 不是整数或越界。
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f'`{name}` must be an integer, got {value!r}')
    if not lo <= value <= hi:
        raise ValueError(f'`{name}` must be within [{lo}, {hi}], got {value}')
    return value


def parse(body: dict, *, default_steps: int = 28, default_guidance: float = 3.0,
          max_n: int = 10) -> tuple[Request | None, str | None]:
    """校验请求体。

    Args:
        body: 解析后的 JSON。
        default_steps: 客户端没给 ``steps`` 也没给 ``quality`` 时的步数。
        default_guidance: 默认 CFG。
        max_n: 一次最多几张。

    Returns:
        ``(Request, None)`` 或 ``(None, 错误信息)``。
    """
    prompt = body.get('prompt')
    if not isinstance(prompt, str) or not prompt.strip():
        return None, '`prompt` must be a non-empty string'
    negative = body.get('negative_prompt') or ''
    if not isinstance(negative, str):
        return None, '`negative_prompt` must be a string'

    try:
        n = _as_int(body.get('n', 1), 'n', 1, max_n)
        height, width = parse_size(body.get('size'))
        if body.get('steps') is not None:
            steps = _as_int(body['steps'], 'steps', 1, 64)
        else:
            quality = body.get('quality') or 'auto'
            if not isinstance(quality, str) or quality not in QUALITIES:
                raise ValueError(f'`quality` must be one of {list(QUALITIES)}, '
                                 f'got {quality!r}')
            steps = FAST_STEPS.get(quality, default_steps)
        guidance = body.get('guidance')
        guidance = default_guidance if guidance is None else float(guidance)
        if not 0.0 <= guidance <= 20.0:
            raise ValueError(f'`guidance` must be within [0, 20], got {guidance}')
        seed = body.get('seed')
        seed = None if seed is None else _as_int(seed, 'seed', 0, 2**31 - 1)
        fmt = body.get('output_format') or 'png'
        if fmt not in FORMATS:
            raise ValueError(f'`output_format` must be one of {sorted(FORMATS)}, got {fmt!r}')
        rf = body.get('response_format') or 'b64_json'
        if rf not in ('b64_json', 'url'):
            raise ValueError(f'`response_format` must be "b64_json" or "url", got {rf!r}')
        bg = body.get('background') or 'opaque'
        if bg == 'transparent':
            raise ValueError('`background=transparent` is not supported: the decoder '
                             'outputs 3 channels and has no alpha')
        if body.get('partial_images'):
            raise ValueError('`partial_images` is not supported: this server does not '
                             'stream images')
    except (ValueError, TypeError) as exc:
        return None, str(exc)

    quality = body.get('quality') or 'auto'
    return Request(prompt=prompt, negative=negative, height=height, width=width, n=n,
                   steps=steps, guidance=guidance, seed=seed, output_format=fmt,
                   response_format=rf, quality=quality), None


def to_bytes(arr, fmt: str) -> bytes:
    """``[-1, 1]`` fp32 ``[3, H, W]`` → 编码好的图片字节。

    Args:
        arr: 解码器输出（会被裁剪到 ``[-1, 1]`` 再量化到 8 位）。
        fmt: ``png`` / ``jpeg`` / ``webp``。

    Returns:
        字节。

    Raises:
        ValueError: 不认识的格式。
    """
    import numpy as np
    from PIL import Image

    if fmt not in FORMATS:
        raise ValueError(f'unknown output_format {fmt!r}')
    img = np.clip(arr, -1.0, 1.0)
    px = np.clip(np.round((img.transpose(1, 2, 0) + 1.0) * 127.5), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    pil = Image.fromarray(px)
    if fmt == 'jpeg':
        pil.save(buf, FORMATS[fmt], quality=95, subsampling=0)
    elif fmt == 'webp':
        pil.save(buf, FORMATS[fmt], quality=95, method=4)
    else:
        pil.save(buf, FORMATS[fmt], compress_level=6)
    return buf.getvalue()


def png_of(arr) -> bytes:
    """只要 PNG 时的快捷方式（测试与调试用）。

    Args:
        arr: 同 :func:`to_bytes`。

    Returns:
        字节。
    """
    return to_bytes(arr, 'png')
