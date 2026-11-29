"""命令行入口：``python -m models.qwenimage.run --prompt ...``。

示例::

    python -m models.qwenimage.run --model /path/Qwen-Image-2.1 \\
        --prompt "a red fox in snow" --size 1024x1024 --steps 4 --out fox.png
    python -m models.qwenimage.run --model /path/Qwen-Image-2.1 \\
        --prompt "make it winter" --image src.png --out edit.png

``--dev`` 是**逻辑**卡号（作业里 ``CUDA_VISIBLE_DEVICES`` 由调度器锁死，覆写无效）：
gpu-node-06 的 0 号卡会挂死，其它节点/卡按探测结果用 3–7 更稳。
"""

from __future__ import annotations

import argparse
import time

from PIL import Image

from models.qwenimage.pipeline import Pipeline
from models.qwenimage.rt import Eng


def main() -> int:
    """跑一次推理。

    Returns:
        进程退出码。
    """
    ap = argparse.ArgumentParser(description='Qwen-Image-2.1 推理（纯 cxrt）')
    ap.add_argument('--model', required=True, help='模型根目录')
    ap.add_argument('--prompt', required=True, help='提示词 / 编辑指令')
    ap.add_argument('--image', default=None, help='条件图（给了就走 I2I）')
    ap.add_argument('--size', default=None, help='输出尺寸 WxH，如 1024x1024')
    ap.add_argument('--steps', type=int, default=4, help='采样步数')
    ap.add_argument('--seed', type=int, default=0, help='噪声种子')
    ap.add_argument('--dev', type=int, default=0, help='逻辑卡号')
    ap.add_argument('--out', default='out.png', help='输出 PNG')
    ap.add_argument('--verbose', action='store_true', help='打印分段耗时')
    a = ap.parse_args()

    t0 = time.time()
    eng = Eng(a.dev)
    pipe = Pipeline(eng, a.model, verbose=True)
    print(f'[run] 装载完成 {time.time() - t0:.1f}s', flush=True)

    hw = None
    if a.size:
        w, h = (int(x) for x in a.size.lower().split('x'))
        hw = (h, w)
    if a.image:
        img = Image.open(a.image)
        t1 = time.time()
        px = pipe.i2i(a.prompt, img, height=hw[0] if hw else None,
                      width=hw[1] if hw else None, steps=a.steps, seed=a.seed,
                      verbose=a.verbose)
        print(f'[run] i2i 完成 {time.time() - t1:.1f}s', flush=True)
    else:
        t1 = time.time()
        px = pipe.t2i(a.prompt, height=hw[0] if hw else 1024, width=hw[1] if hw else 1024,
                      steps=a.steps, seed=a.seed, verbose=a.verbose)
        print(f'[run] t2i 完成 {time.time() - t1:.1f}s', flush=True)
    Image.fromarray(px).save(a.out)
    print(f'[run] saved {a.out} {px.shape} 总耗时 {time.time() - t0:.1f}s', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
