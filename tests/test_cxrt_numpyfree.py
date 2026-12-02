"""运行路径的 numpy 禁令：``cxrt`` 的宿主张量层换成 ``xt`` 之后，整条路径不许拉 numpy。

Module: ``coffin/tests``。为什么要有这一条：``tt`` 原来用 numpy 当存储，于是
``import torch``（其实是 ``cxrt.torchshim``）会把 numpy 拖进进程；现在存储是
:mod:`cxrt.xt`，numpy 只剩「开发期对拍」这一个用途。禁令用 ``sys.meta_path`` 上的
阻断器硬验一遍——不是 grep 源码，而是**真的导不进来**。

放在子进程里跑：阻断器一旦生效，同进程里其它用例的 numpy 也会跟着失效。

覆盖三件事：
    1. 导 ``cxrt`` 全家（含 ``install()`` 装出来的 torch 壳）不碰 numpy；
    2. 导 ``models.qwen35`` / ``engine`` / ``engine_api`` 不碰 numpy；
    3. 在这条路径上真算一遍（matmul / softmax / rms_norm / 索引），确认不是「能导入
       但因为没人调用才没报错」。
"""

from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path

#: 仓库根（``coffin/``）。用例在子进程里跑，需要它进 ``sys.path``。
ROOT = Path(__file__).resolve().parents[1]

#: 子进程脚本。任何一步 import numpy 就立刻失败并打印是谁拉着它。
SCRIPT = r"""
import sys, traceback

class Blocker:
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "numpy":
            print("numpy was imported by:")
            traceback.print_stack()
            raise SystemExit(2)
        return None

sys.meta_path.insert(0, Blocker())

import cxrt.install as inst
inst.install()

import cxrt
from cxrt import tt, ttnn

import engine_api
import engine
import models.qwen35
import models.qwen35.model
import ops

x = tt.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=tt.float32)
w = tt.tensor([[0.5, -0.5], [2.0, 1.0]], dtype=tt.float32)
assert (x @ w).tolist() == [[4.5, 1.5], [9.5, 2.5]], (x @ w).tolist()
assert abs(float(x.softmax(dim=-1).sum()) - 2.0) < 1e-6
assert [round(v, 5) for v in ttnn.functional.rms_norm(x, tt.ones(2)).reshape(-1).tolist()] \
    == [0.63246, 1.26491, 0.84853, 1.13137]
assert x[tt.tensor([1, 0])].tolist() == [[3.0, 4.0], [1.0, 2.0]]
assert tt.arange(6).reshape(2, 3).transpose(0, 1).shape == (3, 2)
assert "numpy" not in sys.modules, sorted(m for m in sys.modules if "numpy" in m)
print("NUMPY-FREE-OK")
"""


class NumpyFreeTests(unittest.TestCase):
    """``cxrt`` 的运行路径不许 import numpy。"""

    def test_runtime_path_never_imports_numpy(self) -> None:
        """子进程里导全家 + 真算一遍，全程 numpy 不得出现。"""
        done = subprocess.run([sys.executable, "-c", SCRIPT], cwd=str(ROOT),
                              capture_output=True, text=True, timeout=180)
        self.assertEqual(done.returncode, 0,
                         msg=f"stdout:\n{done.stdout}\nstderr:\n{done.stderr}")
        self.assertIn("NUMPY-FREE-OK", done.stdout)


if __name__ == "__main__":                                  # pragma: no cover
    unittest.main()
