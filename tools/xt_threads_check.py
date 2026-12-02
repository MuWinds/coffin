"""验证「多线程 GEMM 与单线程逐位相同」：两个子进程各算一遍，比字节。

用法：``python thread_check.py``（自己会用 XT_THREADS=1 与 =16 各起一个子进程）。
"""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

CASES = [(1, 64, 32), (1, 2560, 128), (5, 256, 2560), (64, 128, 2560), (3, 7, 5)]


def dump(path: str) -> int:
    """把固定输入上的矩阵乘结果按字节写到 ``path``。"""
    import numpy as np

    import cxrt.tt as tt

    rng = np.random.default_rng(7)
    chunks = []
    for m, n, k in CASES:
        a = tt.tensor(rng.standard_normal((m, k)).astype("f4"))
        b = tt.tensor(rng.standard_normal((k, n)).astype("f4"))
        chunks.append((a @ b).numpy().tobytes())
        ab = tt.tensor(a.numpy(), dtype=tt.bfloat16)
        bb = tt.tensor(b.numpy(), dtype=tt.bfloat16)
        chunks.append((ab @ bb).numpy().tobytes())
    Path(path).write_bytes(b"".join(chunks))
    return 0


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "dump":
        return dump(sys.argv[2])
    root = Path(__file__).resolve().parent.parent
    outs = []
    for threads in ("1", "16"):
        path = Path(tempfile.mkdtemp()) / f"mm-{threads}.bin"
        env = dict(os.environ, XT_THREADS=threads, PYTHONPATH=str(root))
        sub = subprocess.run([sys.executable, __file__, "dump", str(path)],
                             cwd=str(root), env=env, capture_output=True, text=True)
        if sub.returncode != 0:
            print(f"[fail] XT_THREADS={threads}: {sub.stderr[-500:]}")
            return 1
        outs.append(path.read_bytes())
    same = outs[0] == outs[1]
    print(f"threads 1 vs 16 bitwise identical: {same} ({len(outs[0])} bytes)")
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
