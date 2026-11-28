"""温度采样时让四个 rank 用同一个 token，走共享内存而不是 torch 集合。

贪心路径各 rank 的 argmax 结果确定，本来就不需要通信；``temperature > 0`` 时
各 rank 的 logits 有舍入差异，独立抽样会让 KV 从下一个 token 起永久分叉。原先
这里靠 ``dist.broadcast(agreed, src=0)``，而那是 gloo 集合操作——和请求派发
同时发出就会交错、把整组打挂。改成 rank0 把 token 写进一块 ``/dev/shm`` 的
16 字节信箱（序号 + token），其余 rank 自旋读，语义等价但完全不碰 torch。

信箱格式：``<qq`` = (序号, token)，序号从 1 单调递增。
"""

from __future__ import annotations

import mmap
import os
import struct
import time

_STAMP = struct.Struct("<qq")
_WAIT_S = 15.0


class _Mail:
    """一块跨 rank 共享的 (序号, token) 信箱。

    Attributes:
        rank: 本进程的 rank。
        seen: 本进程已经收到过的序号。
    """

    def __init__(self, rank: int) -> None:
        self.rank = rank
        self.seen = 0
        # 每次启动用独立的信箱文件：同一 uid 反复重启服务时，上一轮遗留的 seq
        # 会被非 leader 误当成"已见过"，之后永远等不到更大的 seq 而超时整组 abort。
        # launcher 导出 COFFIN_TOKEN_EPOCH 保证同一次启动的四个 rank 用同一个文件。
        epoch = os.environ.get("COFFIN_TOKEN_EPOCH") or "0"
        path = os.environ.get("COFFIN_TOKEN_MB") or f"/dev/shm/occamy_token_{os.getuid()}_{epoch}.bin"
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            if os.fstat(fd).st_size < _STAMP.size:
                os.ftruncate(fd, _STAMP.size)
            self._mm = mmap.mmap(fd, _STAMP.size)
        finally:
            os.close(fd)
        if rank == 0:
            _STAMP.pack_into(self._mm, 0, 0, 0)

    def agree(self, token: int) -> int:
        """rank0 定稿并公布，其余 rank 取回同一个 token。

        Args:
            token: 本 rank 自己采到的 token。

        Returns:
            四个 rank 一致的 token。
        """
        if self.rank == 0:
            self.seen += 1
            _STAMP.pack_into(self._mm, 0, self.seen, int(token))
            return int(token)
        deadline = time.time() + _WAIT_S
        while True:
            seq, tok = _STAMP.unpack(self._mm[: _STAMP.size])
            if seq > self.seen:
                self.seen = seq
                return int(tok)
            if time.time() > deadline:
                raise RuntimeError(
                    f"token mailbox: rank{self.rank} 等 rank0 的采样结果超时"
                    f"（seen={self.seen}, seq={seq}）")
            time.sleep(0.0002)


_MAIL: _Mail | None = None
_MAIL_TRIED = False


def is_leader() -> bool:
    """本进程是不是负责定稿采样的那个 rank。

    温度采样只该在 rank 0 上跑：其余 rank 的 logits 与它只差舍入，再采样一遍
    既浪费一次词表大小的计算，也是 multinomial 在本卡上偶尔卡死的来源。

    Returns:
        多进程下 rank 0 为 ``True``；单进程服务恒为 ``True``。
    """
    return int(os.environ.get("RANK", "0")) == 0


def agree(token: int) -> int:
    """把本 rank 采到的 token 对齐成全局一致的 token。

    Args:
        token: 本 rank 的采样结果。

    Returns:
        对齐后的 token；单进程服务下原样返回，不建信箱。
    """
    global _MAIL, _MAIL_TRIED
    if not _MAIL_TRIED:
        _MAIL_TRIED = True
        if int(os.environ.get("WORLD_SIZE", "1")) > 1:
            _MAIL = _Mail(int(os.environ.get("RANK", "0")))
    if _MAIL is None:
        return int(token)
    return _MAIL.agree(int(token))
