"""MOSS-Image 的纯 cxrt 推理引擎（文生图，全流程无 torch）。

Module: ``coffin/models/mossimage``。

四块：

* :class:`~models.mossimage.text.TextTower` —— Qwen3.5-9B 文本塔（24 层门控 delta +
  8 层 GQA），出 ``[S, 4096]`` 条件。
* :class:`~models.mossimage.dit.Dit` —— 42 层 adaLN DiT（5.08B），联合注意力走本仓的
  bf16 flash attention 内核。
* :class:`~models.mossimage.vae.Vae` —— FLUX.2 解码器（fp32，0.23B）。
* :class:`~models.mossimage.sample.Scheduler` —— V2 nearest-grid FlowMatch Euler。

两个入口：

* CLI / 一次性出图：``python -m models.mossimage.run --prompt ...``；
* HTTP 服务（OpenAI Images 形状）：``python -m entrypoints.cli.images``。

两者共用 :class:`~models.mossimage.pipeline.Pipeline`，所以同 prompt / 同 seed 出的
PNG 逐字节相同。

Constraints:
    * 导入本包只做名字绑定，不碰设备、不读权重；``Eng`` 由调用方显式建。
"""

from models.mossimage.dit import Dit
from models.mossimage.pipeline import Pipeline, assert_torch_absent
from models.mossimage.rt import Eng, Shards, gain_of, to_bf16
from models.mossimage.sample import Scheduler
from models.mossimage.text import TextTower
from models.mossimage.vae import Vae

__all__ = ['Dit', 'Eng', 'Pipeline', 'Scheduler', 'Shards', 'TextTower', 'Vae',
           'assert_torch_absent', 'gain_of', 'to_bf16']
