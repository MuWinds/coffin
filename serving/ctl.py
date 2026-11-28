"""rank0 与各 rank 之间的控制通道：替代 gloo 的请求对象广播。

为什么不用 ``torch.distributed.broadcast_object_list``：它是**集合**操作，和
模型内部任何一次走 gloo 的通信共用同一个进程组；一旦两条路径在不同线程上同时
发出，对端收到的缓冲会变成全零（``invalid load key, '\\x00'``）或者被截断
（``unpickling stack underflow``），随后整组 rank 掉线、客户端只看到
``Connection reset by peer``。请求派发本身只是「把一段 JSON 复制给另外三个进程」，
没有任何集合语义，用一条 Unix socket 传就够了，而且不占 gloo。

协议：长度前缀（``>Q``）+ ``pickle`` 载荷；rank0 退出（EOF）即视为「不再有请求」。
"""

from __future__ import annotations

import os
import pickle
import socket
import struct
import time

_HDR = struct.Struct(">Q")
_CHUNK = 64 * 1024


def ctl_path(rank: int) -> str:
    """返回该 rank 的控制通道地址。

    Args:
        rank: 目标 rank 编号。

    Returns:
        ``/tmp`` 下的 Unix socket 路径，按 uid 和 rank 区分。
    """
    return f"/tmp/occamy_ctl_{os.getuid()}_{rank}.sock"


class CtlServer:
    """非 0 rank 侧：等 rank0 连上来，然后逐条收取请求。

    Attributes:
        path: 监听地址。
    """

    def __init__(self, rank: int, path: str | None = None) -> None:
        self.path = path or ctl_path(rank)
        self._srv: socket.socket | None = None
        self._conn: socket.socket | None = None

    def listen(self) -> None:
        """建监听；上一个进程留下的旧 socket 文件先删掉。"""
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(self.path)
        srv.listen(1)
        self._srv = srv

    def accept(self, timeout: float = 900.0) -> None:
        """阻塞等 rank0 连上来。

        Args:
            timeout: 最长等待秒数；rank0 迟迟不来说明它已经死在加载阶段。
        """
        assert self._srv is not None, "accept() 之前必须先 listen()"
        self._srv.settimeout(timeout)
        conn, _ = self._srv.accept()
        conn.settimeout(None)
        self._conn = conn

    def recv(self):
        """读一条请求；rank0 关闭连接时返回 ``None``。

        Returns:
            反序列化后的请求字典，或 ``None``。
        """
        if self._conn is None:
            return None
        head = self._read_exact(_HDR.size)
        if head is None:
            return None
        size = _HDR.unpack(head)[0]
        body = self._read_exact(size)
        if body is None:
            return None
        return pickle.loads(body)

    def _read_exact(self, n: int) -> bytes | None:
        """读满 ``n`` 字节，对端提前关闭时返回 ``None``。

        Args:
            n: 需要的字节数。

        Returns:
            长度为 ``n`` 的字节串，或 ``None``。
        """
        buf = b""
        while len(buf) < n:
            chunk = self._conn.recv(min(_CHUNK, n - len(buf)))
            if not chunk:
                return None
            buf += chunk
        return buf

    def close(self) -> None:
        """关掉连接、监听并清理 socket 文件。"""
        for s in (self._conn, self._srv):
            try:
                if s is not None:
                    s.close()
            except OSError:
                pass
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass


class CtlHub:
    """rank0 侧：给每个非 0 rank 维持一条连接，按请求逐条发送。

    Attributes:
        world: 总 rank 数。
    """

    def __init__(self, world: int) -> None:
        self.world = world
        self._conns: list[socket.socket] = []

    def connect(self, timeout: float = 900.0) -> None:
        """连上全部非 0 rank。

        Args:
            timeout: 最长等待秒数；超时视为对端没起来，直接抛错而不是带着半条
                通道继续跑。
        """
        deadline = time.time() + timeout
        for rank in range(1, self.world):
            path = ctl_path(rank)
            while True:
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    s.connect(path)
                except OSError:
                    s.close()
                    if time.time() > deadline:
                        raise RuntimeError(f"ctl: rank{rank} 的控制通道连不上（{path}）")
                    time.sleep(0.05)
                    continue
                s.settimeout(None)
                self._conns.append(s)
                break

    def send(self, obj) -> None:
        """把一个请求发给所有 rank。

        Args:
            obj: 可 pickle 的请求字典。
        """
        payload = pickle.dumps(obj, protocol=4)
        blob = _HDR.pack(len(payload)) + payload
        for conn in self._conns:
            conn.sendall(blob)

    def close(self) -> None:
        """关闭所有连接；对端会读到 EOF。"""
        for conn in self._conns:
            try:
                conn.close()
            except OSError:
                pass
        self._conns = []
