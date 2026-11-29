"""Qwen-Image-2.1 的 FlowMatch Euler 调度器（动态位移 + 终止位移），纯 numpy。

Module: ``coffin/models/qwenimage``。

对齐 ``diffusers`` 的 ``FlowMatchEulerDiscreteScheduler`` 在 ``use_dynamic_shifting=True``、
``time_shift_type="exponential"``、``shift_terminal=0.02`` 下的行为：

1. sigma 网格由调用方给（这里是 ``linspace(1.0, 1/steps, steps)``）；
2. 按图像序列长度算 ``mu``（``calculate_shift``），再做指数位移
   ``exp(mu) / (exp(mu) + (1/t - 1)^sigma)``；
3. 末尾拉伸到 ``shift_terminal``：``scale = (1 - z[-1]) / (1 - terminal)``，
   ``z' = 1 - (1 - z) / scale``；
4. ``timesteps = sigmas * 1000``，``sigmas`` 补一个 0 收尾；
5. Euler 一步 ``x += (sigma_next - sigma) * v``。

Constraints:
    * ``mu`` 是**分辨率**的函数（``image_seq_len`` 是 latent token 数），不是步数的函数；
      1024² 与 512² 的网格不同，别按步数缓存。
    * 位移、拉伸、timestep 三处都在 fp32 上算；``timesteps`` 是给 DiT 的连续值，
      不是训练步号。
"""

from __future__ import annotations

import numpy as np


def calculate_shift(image_seq_len: float, base_seq_len: float = 256, max_seq_len: float = 4096,
                    base_shift: float = 0.5, max_shift: float = 1.15) -> float:
    """官方 ``calculate_shift``：按序列长度线性插值 ``mu``。

    Args:
        image_seq_len: latent token 数（``h_lat * w_lat``）。
        base_seq_len: 短边基准。
        max_seq_len: 长边基准。
        base_shift: 基准位移。
        max_shift: 最大位移。

    Returns:
        ``mu``。
    """
    m = (max_shift - base_shift) / (max_seq_len - base_seq_len)
    b = base_shift - m * base_seq_len
    return image_seq_len * m + b


class Scheduler:
    """动态位移的 FlowMatch Euler。

    Attributes:
        total: ``num_train_timesteps``（1000）。
        terminal: ``shift_terminal``。
        sigmas: ``[steps + 1]`` fp32，末位 0。
        timesteps: ``[steps]`` fp32（``sigma * 1000``）。
    """

    def __init__(self, num_train_timesteps: int = 1000, terminal: float = 0.02,
                 base_seq_len: float = 256, max_seq_len: float = 4096,
                 base_shift: float = 0.5, max_shift: float = 1.15) -> None:
        """记录配置；网格由 :meth:`set_timesteps` 决定。

        Args:
            num_train_timesteps: 训练步数。
            terminal: 末尾 sigma。
            base_seq_len: 位移基准短边。
            max_seq_len: 位移基准长边。
            base_shift: 基准位移。
            max_shift: 最大位移。
        """
        self.total = num_train_timesteps
        self.terminal = terminal
        self.base_seq_len = base_seq_len
        self.max_seq_len = max_seq_len
        self.base_shift = base_shift
        self.max_shift = max_shift
        self.sigmas: np.ndarray | None = None
        self.timesteps: np.ndarray | None = None

    def set_timesteps(self, steps: int, image_seq_len: int) -> np.ndarray:
        """按官方口径铺一张 sigma 网格。

        Args:
            steps: 采样步数。
            image_seq_len: latent token 数。

        Returns:
            ``[steps]`` fp32 timesteps。
        """
        raw = np.linspace(1.0, 1.0 / steps, steps, dtype=np.float64)
        mu = float(calculate_shift(image_seq_len, self.base_seq_len, self.max_seq_len,
                                   self.base_shift, self.max_shift))
        emu = np.exp(mu)
        shifted = emu / (emu + (1.0 / raw - 1.0))

        one_minus = 1.0 - shifted
        scale = one_minus[-1] / (1.0 - self.terminal)
        shifted = 1.0 - one_minus / scale

        shifted = shifted.astype(np.float32)
        self.timesteps = (shifted * np.float32(self.total)).astype(np.float32)
        self.sigmas = np.concatenate((shifted, np.zeros(1, dtype=np.float32))
                                     ).astype(np.float32)
        return self.timesteps

    def step(self, v: np.ndarray, index: int, x: np.ndarray) -> np.ndarray:
        """Euler 一步，fp32。

        Args:
            v: 模型输出（同 ``x`` 形状）。
            index: 当前步号（0 起）。
            x: 当前 latent。

        Returns:
            新 latent（fp32）。
        """
        ds = np.float32(self.sigmas[index + 1] - self.sigmas[index])
        return (x + ds * v).astype(np.float32)
