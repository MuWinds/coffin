"""MOSS 的 FlowMatch Euler 调度器（V2 nearest-grid），纯 numpy。

Module: ``coffin/models/mossimage``。

官方 ``MOSSImageScheduler`` 是 ``FlowMatchEulerDiscreteScheduler`` 的子类，把网格换成
训练项目的 nearest-grid 形式（``shift = 5``）后交给父类。这里只留数学：sigma 序列，
以及 ``x += (sigma_next - sigma) * v`` 这一步 Euler。全在宿主 fp32 上算——它是
O(100) 个标量，没有任何理由占一次设备往返。

Constraints:
    * ``sigmas`` 末尾补 0，``timesteps = sigmas[:-1] * 1000``：DiT 吃的是 **timestep**
      （连续 sigma），不是训练步号。
    * nearest 吸附时等距偏下（``<=``），与 ``torch.searchsorted`` 的左边界口径一致。
"""

from __future__ import annotations

import numpy as np


class Scheduler:
    """``MOSSImageScheduler`` 的等价实现。

    Attributes:
        sigmas: ``[steps + 1]`` fp32，末位 0。
        timesteps: ``[steps]`` fp32。
    """

    def __init__(self, num_train_timesteps: int = 1000, shift: float = 5.0,
                 training_shift: float = 1.0, solver: str = 'euler') -> None:
        """建一个调度器。

        Args:
            num_train_timesteps: 训练步数（1000）。
            shift: 推理网格的 shift（MOSS 用 5.0）。
            training_shift: 训练网格的 shift（1.0）。
            solver: ``euler`` 或 ``multistep2``（二阶多步，见 :meth:`step`）。

        Raises:
            ValueError: ``solver`` 不认识。
        """
        if solver not in ('euler', 'multistep2'):
            raise ValueError(f'unknown solver {solver!r}')
        self.solver = solver
        self.total = num_train_timesteps
        self.shift = shift
        self.training_shift = training_shift
        self.sigmas: np.ndarray | None = None
        self.timesteps: np.ndarray | None = None

    def _grid(self, count: int, shift: float) -> np.ndarray:
        """``shift * v / (1 + (shift - 1) * v)``，``v`` 从 1 线性降到下限。

        Args:
            count: 点数。
            shift: 该网格的 shift。

        Returns:
            ``[count]`` fp64，从 1 单调降到 ``shift/(total+shift-1)`` 经同一映射后的值。
        """
        lower = shift / (self.total + shift - 1)
        v = np.linspace(1.0, lower, count, dtype=np.float64)
        return shift * v / (1.0 + (shift - 1.0) * v)

    def set_timesteps(self, num_inference_steps: int = 28) -> np.ndarray:
        """定 sigma 网格，并把推理 sigma 吸附到训练见过的值上。

        Args:
            num_inference_steps: 采样步数。

        Returns:
            ``[steps]`` fp32 timesteps。
        """
        sigmas = self._grid(num_inference_steps, self.shift)
        training = self._grid(self.total, self.training_shift)[::-1]
        upper = np.clip(np.searchsorted(training, sigmas, side='left'), 0, self.total - 1)
        lower = np.clip(upper - 1, 0, None)
        nearest = np.where(np.abs(sigmas - training[lower]) <= np.abs(training[upper] - sigmas),
                           lower, upper)
        picked = training[nearest]
        keep = np.ones(len(picked), dtype=bool)
        keep[1:] = picked[1:] != picked[:-1]
        sigmas = picked[keep]
        self.sigmas = np.concatenate((sigmas, np.zeros(1, dtype=np.float64))).astype(np.float32)
        self.timesteps = (self.sigmas[:-1] * np.float32(self.total)).astype(np.float32)
        return self.timesteps

    def step(self, v: np.ndarray, index: int, x: np.ndarray,
             v_prev: np.ndarray | None = None) -> np.ndarray:
        """走一步：``x_{i+1} = x_i + ∫ v dσ``，积分按 ``solver`` 近似。

        ``euler``：``x_{i+1} = x_i + (sigma_{i+1} - sigma_i) * v``。

        ``multistep2``（给了 ``v_prev`` 且 ``index > 0`` 时）：把 v 在
        ``[sigma_i, sigma_{i+1}]`` 上按前两步线性外推，
        ``∫ v dσ ≈ h_i v_i + h_i²/(2 h_{i-1}) · (v_i - v_{i-1})``，
        ``h_i = sigma_{i+1} - sigma_i``、``h_{i-1} = sigma_i - sigma_{i-1}``。
        v 是 σ 的线性函数时这一项精确成立，所以它是真二阶：同样的步数误差小得多，
        同样的误差步数少得多。第一步没有 ``v_prev``，退回 Euler。

        Args:
            v: 模型输出（同形状 fp32）。
            index: 当前步号。
            x: 当前 latent。
            v_prev: 上一步的模型输出；``None`` 时走 Euler。

        Returns:
            新 latent（fp32）。
        """
        h = np.float32(self.sigmas[index + 1] - self.sigmas[index])
        if self.solver == 'multistep2' and v_prev is not None and index > 0:
            hp = np.float32(self.sigmas[index] - self.sigmas[index - 1])
            return (x + h * v + (h * h / (2.0 * hp)) * (v - v_prev)).astype(np.float32)
        return (x + h * v).astype(np.float32)
