"""在卡上验 ``/v1/images/generations``：冷/热/1024 三条请求，外带错误路径。

Module: ``coffin/tools``。前置：服务已经起着（``python3 -m entrypoints.cli.images``），
本探针只发请求、存图、对字节。

测的是三件在单元测试里测不到的事：

1. 常驻之后**每张图的耗时**是不是真的只有采样 + 解码（不含 23 s 装载）；
2. HTTP 出图与 CLI 出图在同 prompt / 同 seed 下是否**逐字节相同**——两条入口共用
   :class:`models.mossimage.pipeline.Pipeline`，这一条就是那个复用的验收；
3. 1024² 的请求在 HTTP 上不会被 keep-alive 或超时掐断。

不 import torch：它只是 HTTP 客户端。
"""

from __future__ import annotations

import argparse
import base64
import json
import struct
import time
import urllib.error
import urllib.request
from pathlib import Path


def _json(url: str, body: dict | None = None, timeout: float = 600.0):
    """发一条请求，返回 ``(状态码, 响应体)``；HTTP 错误也解析体。

    Args:
        url: 完整地址。
        body: ``None`` 表示 GET。
        timeout: 秒。

    Returns:
        ``(code, obj_or_raw)``。
    """
    data = None if body is None else json.dumps(body).encode('utf-8')
    req = urllib.request.Request(url, data=data,
                                 headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
            try:
                return resp.status, json.loads(raw)
            except json.JSONDecodeError:
                return resp.status, raw
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, raw


def _wait(base: str, seconds: float) -> dict:
    """等到 ``/healthz`` 说 ok。

    Args:
        base: 根地址。
        seconds: 最多等多久。

    Returns:
        ``/healthz`` 的响应体。

    Raises:
        RuntimeError: 等超时。
    """
    t0 = time.time()
    while time.time() - t0 < seconds:
        try:
            code, obj = _json(base + '/healthz', timeout=5)
            if code == 200:
                return obj
        except Exception:  # noqa: BLE001 - 服务还没监听
            pass
        time.sleep(2)
    raise RuntimeError(f'healthz never came up within {seconds}s')


def _png_size(raw: bytes) -> tuple[int, int]:
    """读 PNG 的 IHDR 宽高。

    Args:
        raw: 文件字节。

    Returns:
        ``(width, height)``。
    """
    if not raw.startswith(b'\x89PNG\r\n\x1a\n'):
        raise ValueError('not a PNG')
    w, h = struct.unpack('>II', raw[16:24])
    return int(w), int(h)


def main() -> int:
    """打三条请求并核对。

    Returns:
        进程退出码。
    """
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='http://127.0.0.1:18190')
    ap.add_argument('--work', required=True)
    ap.add_argument('--prompt', default='a photo of a corgi puppy on a sandy beach at sunset')
    ap.add_argument('--cli', default='', help='CLI 出的那张 png，用来逐字节对拍')
    ap.add_argument('--wait', type=float, default=180.0)
    args = ap.parse_args()

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    bad = 0

    info = _wait(args.base, args.wait)
    print(f'[http] healthz: {json.dumps(info, ensure_ascii=False)}', flush=True)

    code, obj = _json(args.base + '/v1/models', timeout=10)
    print(f'[http] models: {code} {json.dumps(obj, ensure_ascii=False)[:160]}', flush=True)
    bad += 0 if code == 200 and obj['data'][0]['id'] == info['served_model_name'] else 1

    body = {'prompt': args.prompt, 'size': '512x512', 'steps': 28, 'seed': 7}
    code, obj = _json(args.base + '/v1/images/generations', body)
    if code != 200:
        print(f'[http] FAIL 512 cold: {code} {obj}', flush=True)
        return 1
    raw = base64.b64decode(obj['data'][0]['b64_json'])
    (work / 'http_512.png').write_bytes(raw)
    px = _png_size(raw)
    print(f'[http] 512 cold {obj["total_seconds"]}s item={obj["data"][0]["seconds"]}s '
          f'png={px} {len(raw)}B', flush=True)
    bad += 0 if px == (512, 512) else 1

    t0 = time.time()
    code, obj = _json(args.base + '/v1/images/generations', body)
    raw2 = base64.b64decode(obj['data'][0]['b64_json'])
    print(f'[http] 512 warm {obj["total_seconds"]}s wall={time.time() - t0:.1f}s '
          f'identical={raw2 == raw}', flush=True)
    (work / 'http_512b.png').write_bytes(raw2)

    if args.cli:
        cli = Path(args.cli).read_bytes()
        same = cli == raw
        print(f'[http] cli vs http: identical={same} '
              f'({len(cli)}B vs {len(raw)}B)', flush=True)
        bad += 0 if same else 1

    big = {'prompt': args.prompt, 'size': '1024x1024', 'quality': 'high', 'seed': 7}
    code, obj = _json(args.base + '/v1/images/generations', big, timeout=900)
    if code != 200:
        print(f'[http] FAIL 1024: {code} {obj}', flush=True)
        return 1
    raw3 = base64.b64decode(obj['data'][0]['b64_json'])
    (work / 'http_1024.png').write_bytes(raw3)
    px3 = _png_size(raw3)
    print(f'[http] 1024 {obj["total_seconds"]}s png={px3} {len(raw3)}B '
          f'quality={obj["quality"]}', flush=True)
    bad += 0 if px3 == (1024, 1024) else 1

    code, obj = _json(args.base + '/v1/images/generations',
                      {'prompt': 'x', 'background': 'transparent'})
    print(f'[http] transparent -> {code} {obj.get("error", {}).get("message", "")[:80]}',
          flush=True)
    bad += 0 if code == 400 else 1

    code, obj = _json(args.base + '/v1/images/edits', {'prompt': 'x'})
    print(f'[http] edits -> {code} {obj.get("error", {}).get("code")}', flush=True)
    bad += 0 if code == 400 and obj.get('error', {}).get('code') == 'unsupported_endpoint' else 1

    print(f'[result] bad={bad}', flush=True)
    return 0 if bad == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
