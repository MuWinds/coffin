"""用假服务自测 OpenAI Images 入口，不需要 GPU。

Module: ``coffin/tests``。这一层是纯协议代码——请求校验、参数映射、响应形状、错误
信封、``url`` 回取——所以把 :class:`entrypoints.images.app.ImageService` 换成桩，在
任何机器上都能验。真模型那条链在卡上用 ``tools/probe_images_http.py`` 验。

Constraints:
    * 桩服务不碰 cxrt：本文件的目的是验线格式，不是验数值。
    * 整个模块只起一个 HTTP 服务（``setUpModule``），省掉 TIME_WAIT。
"""

from __future__ import annotations

import base64
import json
import threading
import unittest
import urllib.error
import urllib.request

import numpy as np

import support  # noqa: F401

from entrypoints.images import app as _app
from entrypoints.images import protocol

_MODE: dict = {}

_PNG_MAGIC = b'\x89PNG\r\n\x1a\n'
_JPEG_MAGIC = b'\xff\xd8'


class StubService:
    """记录收到的请求并返回一张渐变图。"""

    def __init__(self) -> None:
        self.seen: list[protocol.Request] = []
        self.model_dir = '/models/MOSS-Image-SFT'
        self.last_seconds = 0.0
        self.last_encode = 0.0

    def describe(self) -> dict:
        """冒充 :meth:`ImageService.describe`。"""
        return {'device': 0, 'resident': ['text', 'dit', 'vae'], 'pool': 'stub'}

    def generate(self, req: protocol.Request, log=print):
        """返回 ``n`` 张与请求同尺寸的渐变图。

        Args:
            req: 请求。
            log: 日志函数（桩不使用）。

        Returns:
            ``(images, seconds)``。
        """
        self.seen.append(req)
        yy, xx = np.mgrid[0:req.height, 0:req.width]
        base = ((xx / max(req.width - 1, 1)) * 2.0 - 1.0)[None].repeat(3, axis=0)
        imgs = [np.tanh(base + 0.01 * i).astype(np.float32) for i in range(req.n)]
        seconds = [round(1.5 + 0.1 * i, 2) for i in range(req.n)]
        self.last_seconds = seconds[-1]
        return imgs, seconds


def setUpModule() -> None:
    """装配并起动一个服务，桩在后面。"""
    service = StubService()
    httpd = _app.build_server('127.0.0.1', 0, service, served_name='moss-image-sft',
                              steps=28, guidance=3.0, max_n=10)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    _MODE.update({'httpd': httpd, 'service': service, 'port': port})


def tearDownModule() -> None:
    """关服务。"""
    _MODE['httpd'].shutdown()
    _MODE['httpd'].server_close()


def _post(body: dict, port: int | None = None) -> tuple[int, dict]:
    """发一条 POST，返回 ``(状态码, 响应体)``。

    Args:
        body: JSON 请求体。
        port: 端口，缺省用模块级那个。

    Returns:
        ``(code, obj)``。
    """
    port = port or _MODE['port']
    data = json.dumps(body).encode('utf-8')
    req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/images/generations',
                                 data=data, headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def _get(path: str) -> tuple[int, bytes, str]:
    """发一条 GET。

    Args:
        path: 以 ``/`` 开头的路径。

    Returns:
        ``(状态码, 响应体, content-type)``。
    """
    url = f'http://127.0.0.1:{_MODE["port"]}{path}'
    try:
        with urllib.request.urlopen(url, timeout=10) as resp:
            return resp.status, resp.read(), resp.headers.get('Content-Type', '')
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read(), exc.headers.get('Content-Type', '')


class TestParse(unittest.TestCase):
    """``protocol.parse`` 的纯函数部分。"""

    def test_size_auto(self) -> None:
        """``auto`` 走 1024²，这是 OpenAI 的默认档。"""
        self.assertEqual(protocol.parse_size('auto'), (1024, 1024))
        self.assertEqual(protocol.parse_size(None), (1024, 1024))

    def test_size_forms(self) -> None:
        """``x`` / ``*`` / ``×`` 都认。"""
        for text in ('512x512', '512*512', '1024×1024'):
            self.assertEqual(protocol.parse_size(text)[0], protocol.parse_size(text)[1])

    def test_size_rejects(self) -> None:
        """不按 16 对齐、越界、形状不认识都要报错。"""
        for bad in ('1023x1024', '100x100', '4096x4096', 'big'):
            with self.assertRaises(ValueError):
                protocol.parse_size(bad)

    def test_steps_from_quality(self) -> None:
        """``low``/``medium`` 走快档，``high``/``auto`` 落到服务端默认。"""
        req, err = protocol.parse({'prompt': 'x', 'quality': 'low'}, default_steps=28)
        self.assertIsNone(err)
        self.assertEqual(req.steps, 12)
        req, _ = protocol.parse({'prompt': 'x', 'quality': 'high'}, default_steps=28)
        self.assertEqual(req.steps, 28)
        req, _ = protocol.parse({'prompt': 'x', 'steps': 7}, default_steps=28)
        self.assertEqual(req.steps, 7)

    def test_rejects(self) -> None:
        """几个必须拒的字段。"""
        cases = [
            ({}, 'prompt'),
            ({'prompt': '   '}, 'prompt'),
            ({'prompt': 'x', 'background': 'transparent'}, 'transparent'),
            ({'prompt': 'x', 'partial_images': 2}, 'partial_images'),
            ({'prompt': 'x', 'n': 0}, 'n'),
            ({'prompt': 'x', 'n': True}, 'n'),
            ({'prompt': 'x', 'quality': 'ultra'}, 'quality'),
            ({'prompt': 'x', 'output_format': 'gif'}, 'output_format'),
        ]
        for body, needle in cases:
            req, err = protocol.parse(body)
            self.assertIsNone(req, body)
            self.assertIn(needle, err, body)


class TestEndpoints(unittest.TestCase):
    """HTTP 层。"""

    def test_models(self) -> None:
        """``/v1/models`` 报出服务名。"""
        code, raw, ctype = _get('/v1/models')
        self.assertEqual(code, 200)
        obj = json.loads(raw)
        self.assertEqual(obj['data'][0]['id'], 'moss-image-sft')
        self.assertIn('application/json', ctype)

    def test_health(self) -> None:
        """``/healthz`` 带常驻状态与最近一张的耗时。"""
        code, raw, _ = _get('/healthz')
        self.assertEqual(code, 200)
        obj = json.loads(raw)
        self.assertEqual(obj['status'], 'ok')
        self.assertEqual(obj['resident'], ['text', 'dit', 'vae'])

    def test_generation_b64(self) -> None:
        """默认走 ``b64_json``，回来的是真 PNG，尺寸与请求一致。"""
        code, obj = _post({'prompt': 'a corgi', 'size': '512x512'})
        self.assertEqual(code, 200)
        item = obj['data'][0]
        raw = base64.b64decode(item['b64_json'])
        self.assertTrue(raw.startswith(_PNG_MAGIC))
        self.assertEqual((obj['size'], obj['output_format']), ('512x512', 'png'))
        seen = _MODE['service'].seen[-1]
        self.assertEqual((seen.width, seen.height, seen.prompt), (512, 512, 'a corgi'))

    def test_generation_n_and_formats(self) -> None:
        """``n=2`` 出两张；``jpeg`` 的首字节是 SOI。"""
        code, obj = _post({'prompt': 'x', 'n': 2, 'size': '256x256',
                           'output_format': 'jpeg'})
        self.assertEqual(code, 200)
        self.assertEqual(len(obj['data']), 2)
        for item in obj['data']:
            self.assertTrue(base64.b64decode(item['b64_json']).startswith(_JPEG_MAGIC))
        self.assertEqual([s for s in obj['seeds']], [None, None])

    def test_seed_echo(self) -> None:
        """给了 ``seed`` 就按 seed, seed+1… 回写，客户端能复现。"""
        code, obj = _post({'prompt': 'x', 'size': '256x256', 'n': 2, 'seed': 41})
        self.assertEqual(code, 200)
        self.assertEqual(obj['seeds'], [41, 42])

    def test_url_roundtrip(self) -> None:
        """``response_format=url`` 给出的地址能被 ``GET /files/`` 取回。"""
        code, obj = _post({'prompt': 'x', 'size': '256x256', 'response_format': 'url'})
        self.assertEqual(code, 200)
        url = obj['data'][0]['url']
        code2, raw, ctype = _get(url.split(f':{_MODE["port"]}')[-1])
        self.assertEqual(code2, 200)
        self.assertEqual(ctype, 'image/png')
        self.assertTrue(raw.startswith(_PNG_MAGIC))

    def test_errors(self) -> None:
        """错误信封与状态码：客户端按 ``error.code`` 分支。"""
        code, obj = _post({'prompt': ''})
        self.assertEqual(code, 400)
        self.assertEqual(obj['error']['type'], 'invalid_request_error')

        code, obj = _post({'prompt': 'x', 'model': 'gpt-image-1'})
        self.assertEqual(code, 404)
        self.assertEqual(obj['error']['code'], 'model_not_found')

        code, obj = _post({'prompt': 'x', 'background': 'transparent'})
        self.assertEqual(code, 400)
        self.assertIn('transparent', obj['error']['message'])

    def test_edits_not_implemented(self) -> None:
        """``/v1/images/edits`` 明确回 400，而不是 404 让人以为路径写错了。"""
        port = _MODE['port']
        data = json.dumps({'prompt': 'x'}).encode('utf-8')
        req = urllib.request.Request(f'http://127.0.0.1:{port}/v1/images/edits', data=data,
                                     headers={'Content-Type': 'application/json'})
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(req, timeout=10)
        self.assertEqual(cm.exception.code, 400)
        self.assertEqual(json.loads(cm.exception.read())['error']['code'],
                         'unsupported_endpoint')


if __name__ == '__main__':
    unittest.main()
