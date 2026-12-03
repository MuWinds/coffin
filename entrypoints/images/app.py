"""OpenAI Images 兼容的 HTTP 适配器（``/v1/images/generations``）。

Module: ``coffin/entrypoints/images``。与 chat 那个适配器（``entrypoints/openai``）
并列，不共用进程：chat 的引擎住在 socket 后面，这里把权重直接攥在本进程里——
生图没有流、没有 KV、没有增量 token，一条请求就是一次完整的采样加解码，中间
没有值得跨进程搬的东西。

Constraints:
    * 只用标准库 + PIL。请求校验与编解码在 ``protocol.py``，这里只管路由和线程。
    * 单卡单流：``ImageService`` 一把锁，后到的请求排队。``n`` 张也是串行出的。
    * 不实现 ``/v1/images/edits`` 与 ``variations``（没有图生图 encoder）。
"""

from __future__ import annotations

import base64
import json
import os
import tempfile
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from entrypoints.images import protocol

#: 服务状态：``service`` / ``served_name`` / ``created`` / ``files_dir`` / ``base_url``。
STATE: dict = {}

#: 编出来的图片名（``response_format=url`` 时由 ``GET /files/<name>`` 取回）。
_NAME_LEN = 32

_MIME = {'png': 'image/png', 'jpeg': 'image/jpeg', 'webp': 'image/webp'}


class ImageService:
    """持权重、串行出图的单卡服务。

    Attributes:
        model_dir: checkpoint 目录。
    """

    def __init__(self, model_dir: str, device: int = 0, keep: tuple[str, ...] | str = 'auto',
                 steps: int = 20, guidance: float = 3.0, skip_layer: int = 22,
                 solver: str = 'multistep2', verbose: bool = False) -> None:
        """只记参数，不碰设备。

        Args:
            model_dir: ``MOSS-Image-SFT`` 目录。
            device: 卡号。
            keep: 常驻哪几块，取 ``text`` / ``dit`` / ``vae`` 的子集，或 ``'auto'``：
                先按三块全常驻装，装不下（显存被别的东西吃掉）就整体退回逐请求装卸。
                2026-12-03 在 gpu-node-09 实测这张卡 32768 MiB 里只占了 257 MiB；三块权重
                合计 24.4 GiB（文本塔 15139 MiB + DiT 9695 MiB + VAE 132 MiB），加上
                1024² 的激活峰值 28.1 GiB，所以 ``auto`` 实际落在全常驻。
            steps: 默认步数。
            guidance: 默认 CFG。
            skip_layer: uncond 分支跳过的层。
            solver: 采样器，``euler`` 或 ``multistep2``（默认）。
            verbose: 让模型逐层打印耗时。
        """
        self.model_dir = model_dir
        self.device = device
        self.auto = keep == 'auto'
        self.keep = ('text', 'dit', 'vae') if self.auto else tuple(keep)
        self.steps = steps
        self.guidance = guidance
        self.skip_layer = skip_layer
        self.solver = solver
        self.verbose = verbose
        self.lock = threading.Lock()
        self.eng = None
        self.pipe = None
        self.last_seconds = 0.0
        self.last_encode = 0.0
        #: 最近几条 prompt 的编码结果。ctx 是 ``[S,4096]`` bf16、一条几百 KB，留着
        #: 比重新装 14.8 GiB 的文本塔便宜得多；上限 2 条，防长跑进程慢慢长。
        self._ctx: dict[tuple[str, str], tuple] = {}
        self._ctx_max = 2

    def warmup(self) -> dict:
        """建运行时、装常驻的模型，返回给 ``/healthz`` 用的摘要。

        ``keep='auto'`` 时先按三块全常驻装，任何一块分配失败就整体退回逐请求装卸
        （已经装上的先卸掉），服务照常起来，只是每张图多付装载。

        Returns:
            摘要字典（设备、池、常驻块）。

        Raises:
            RuntimeError: 权重装不下且 ``keep`` 不是 ``auto``。这时要缩小 ``keep``
                （``--keep swap``）。
        """
        from cxrt.errors import RtError

        from models.mossimage.pipeline import Pipeline, assert_torch_absent
        from models.mossimage.rt import Eng

        assert_torch_absent('warmup')
        t0 = time.time()
        self.eng = Eng(self.device)
        self.pipe = Pipeline(self.eng, self.model_dir, keep=self.keep, verbose=self.verbose)
        fell_back = ''
        try:
            for name in self.keep:
                self.pipe._need(name)                   # noqa: SLF001 - 预热就是干这个
        except RtError as exc:
            if not self.auto:
                raise RuntimeError(f'weights do not fit with keep={self.keep}: {exc}') from exc
            for name in ('text', 'dit', 'vae'):
                self.pipe.drop(name)
            self.pipe.keep = set()
            self.keep = ()
            fell_back = f' (fell back to swap: {exc})'
        assert_torch_absent('ready')
        info = self.describe()
        info['warmup_seconds'] = round(time.time() - t0, 1)
        if fell_back:
            print(f'[server] resident load failed{fell_back}', flush=True)
        return info

    def describe(self) -> dict:
        """当前设备与常驻状态的摘要。

        Returns:
            ``{"device": ..., "resident": [...], "pool": ...}``。
        """
        return {'device': self.device, 'resident': list(self.keep),
                'ctx_cache': len(self._ctx),
                'pool': self.eng.stats() if self.eng is not None else ''}

    def generate(self, req: protocol.Request, log=print):
        """出一条请求的全部图片。

        文本塔只跑一次：``n`` 张共用一个 ctx，同一请求内 DiT / VAE 也不重复装卸。
        ``n=1`` 时和 :meth:`models.mossimage.pipeline.Pipeline.run` 等价。

        Args:
            req: 校验过的请求。
            log: 日志函数。

        Returns:
            ``(images, seconds)``：``[3, H, W]`` 浮点数组的列表，和每张的耗时。
        """
        images, seconds = [], []
        with self.lock:
            key = (req.prompt, req.negative)
            hit = self._ctx.pop(key, None)
            if hit is not None:
                self._ctx[key] = hit                       # LRU：用到就挪到队尾
                ctx, nctx = hit
                enc = 0.0
                log(f'[gen] ctx cache hit ({len(self._ctx)} entries), {self.pipe.stats()}')
            else:
                t_enc = time.time()
                ctx, nctx = self.pipe.encode(req.prompt, req.negative)
                enc = round(time.time() - t_enc, 2)
                log(f'[gen] encoded in {enc}s, {self.pipe.stats()}')
                self._ctx[key] = (ctx, nctx)
                while len(self._ctx) > self._ctx_max:
                    self._ctx.pop(next(iter(self._ctx)))
            self.last_encode = enc
            try:
                for i in range(req.n):
                    seed = None if req.seed is None else req.seed + i
                    t0 = time.time()

                    def step(k, total, sigma, secs, lat, _i=i):
                        if (k + 1) % 5 == 0 or k + 1 == total:
                            log(f'[gen] img {_i + 1}/{req.n} step {k + 1}/{total} '
                                f'sigma={sigma:.1f} {secs:.2f}s std={lat.std():.3f}')

                    lat = self.pipe.sample(ctx, nctx, height=req.height, width=req.width,
                                           steps=req.steps, guidance=req.guidance,
                                           seed=seed, skip_layer=self.skip_layer,
                                           on_step=step, keep_loaded=True,
                                           solver=self.solver)
                    img = self.pipe.decode(lat, keep_loaded=True)
                    images.append(img)
                    seconds.append(round(time.time() - t0, 2))
                    log(f'[gen] img {i + 1}/{req.n} done in {seconds[-1]}s '
                        f'seed={seed} {req.width}x{req.height} steps={req.steps}')
            finally:
                if 'dit' not in self.pipe.keep:
                    self.pipe.drop('dit')
                if 'vae' not in self.pipe.keep:
                    self.pipe.drop('vae')
        self.last_seconds = seconds[-1] if seconds else 0.0
        return images, seconds


def _clean_files(folder: str, keep: int = 200) -> None:
    """只保留最新的 ``keep`` 个文件，避免 url 模式把磁盘占满。

    Args:
        folder: 图片目录。
        keep: 保留个数。
    """
    try:
        names = sorted(os.listdir(folder), key=lambda n: os.path.getmtime(os.path.join(folder, n)))
        for name in names[: max(0, len(names) - keep)]:
            os.remove(os.path.join(folder, name))
    except Exception:  # 清理是旁路，不能影响请求
        pass


class Handler(BaseHTTPRequestHandler):
    """``/v1/images/generations`` 与发现路由。

    线格式跟 OpenAI Images 对齐：成功是 ``{"created": ..., "data": [{"b64_json":
    ...}]}``，失败是 ``{"error": {"message", "type", "code"}}``。多带几个客户端
    会忽略的字段（``seconds`` / ``seeds``）用于测速与复现。
    """

    protocol_version = 'HTTP/1.1'
    server_version = 'coffin-images/0.1'

    def log_message(self, fmt, *args):  # noqa: A003 - stdlib hook name
        print(f'[http] {self.address_string()} {fmt % args}', flush=True)

    def _json(self, code: int, obj) -> None:
        """写一个带 ``Content-Length`` 的 JSON 响应。

        Args:
            code: 状态码。
            obj: 响应体。
        """
        body = json.dumps(obj, ensure_ascii=False).encode('utf-8')
        self.send_response(code)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Access-Control-Allow-Origin', '*')
        self.end_headers()
        self.wfile.write(body)

    def _error(self, code: int, message: str, err_type: str = 'invalid_request_error',
               err_code: str | None = None) -> None:
        """写出 OpenAI 的错误信封。

        Args:
            code: 状态码。
            message: 展示给用户的原因。
            err_type: ``invalid_request_error`` / ``server_error`` / ``not_found_error``。
            err_code: 机器可读的错误名；缺省用状态码。
        """
        self._json(code, {'error': {'message': message, 'type': err_type,
                                    'code': err_code or code}})

    def _body(self) -> dict | None:
        """读请求体；已经写出 400 时返回 ``None``。

        Returns:
            解析后的字典或 ``None``。
        """
        try:
            n = int(self.headers.get('Content-Length') or 0)
            return json.loads(self.rfile.read(n) or b'{}')
        except Exception as exc:  # noqa: BLE001
            self._error(400, f'bad request body: {exc}')
            return None

    def do_OPTIONS(self):  # noqa: N802
        """浏览器预检。"""
        self.send_response(204)
        self.send_header('Access-Control-Allow-Origin', '*')
        self.send_header('Access-Control-Allow-Headers', 'content-type, authorization')
        self.send_header('Access-Control-Allow-Methods', 'GET, POST, OPTIONS')
        self.send_header('Content-Length', '0')
        self.end_headers()

    def do_GET(self):  # noqa: N802
        """``/healthz`` / ``/v1/models`` / ``/files/<name>``。"""
        path = self.path.split('?', 1)[0].rstrip('/') or '/'
        svc = STATE.get('service')
        if path in ('/health', '/healthz'):
            if svc is None:
                self._json(503, {'status': 'unavailable'})
                return
            self._json(200, {'status': 'ok', 'served_model_name': STATE['served_name'],
                             'model_path': svc.model_dir, 'arch': 'moss_image',
                             'last_seconds': svc.last_seconds, **svc.describe()})
        elif path == '/v1/models':
            self._json(200, {'object': 'list', 'data': [{
                'id': STATE['served_name'], 'object': 'model',
                'created': STATE['created'], 'owned_by': 'coffin-engine'}]})
        elif path.startswith('/files/'):
            self._file(path[len('/files/'):])
        else:
            self._error(404, f'no route {self.path}', 'not_found_error', 'not_found')

    def _file(self, name: str) -> None:
        """取回 ``response_format=url`` 产出的图片。

        Args:
            name: 文件名，必须是 32 位 hex + 已知后缀。
        """
        stem, _, ext = name.partition('.')
        if len(stem) != _NAME_LEN or ext not in _MIME:
            self._error(404, f'no such file {name}', 'not_found_error', 'not_found')
            return
        fp = os.path.join(STATE['files_dir'], name)
        if not os.path.exists(fp):
            self._error(404, f'no such file {name}', 'not_found_error', 'not_found')
            return
        with open(fp, 'rb') as f:
            body = f.read()
        self.send_response(200)
        self.send_header('Content-Type', _MIME[ext])
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'private, max-age=3600')
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):  # noqa: N802
        """``/v1/images/generations``：校验、出图、按格式回写。"""
        path = self.path.split('?', 1)[0].rstrip('/') or '/'
        if path in ('/v1/images/edits', '/v1/images/variations'):
            self._error(400, f'{path} is not implemented: this engine only does text-to-image',
                        err_code='unsupported_endpoint')
            return
        if path != '/v1/images/generations':
            self._error(404, f'no route {self.path}', 'not_found_error', 'not_found')
            return
        body = self._body()
        if body is None:
            return
        try:
            self._generations(body)
        except (BrokenPipeError, ConnectionResetError):
            print(f'[http] {self.address_string()} client hung up', flush=True)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            try:
                self._error(500, f'{type(exc).__name__}: {exc}', 'server_error')
            except Exception:
                pass

    def _generations(self, body: dict) -> None:
        """一条生图请求的完整处理。

        Args:
            body: 请求体。
        """
        svc: ImageService | None = STATE.get('service')
        if svc is None:
            self._error(503, 'service is still loading weights', 'server_error')
            return
        model = body.get('model')
        if model and model != STATE['served_name']:
            self._error(404, f'model {model!r} not found; served model is '
                              f'{STATE["served_name"]!r}', 'not_found_error',
                        'model_not_found')
            return
        req, err = protocol.parse(body, default_steps=STATE['steps'],
                                  default_guidance=STATE['guidance'],
                                  max_n=STATE['max_n'])
        if err:
            self._error(400, err)
            return
        print(f'[http] images: n={req.n} {req.width}x{req.height} steps={req.steps} '
              f'cfg={req.guidance} seed={req.seed} fmt={req.output_format} '
              f'as={req.response_format} prompt={req.prompt[:60]!r}', flush=True)
        t0 = time.time()
        images, seconds = svc.generate(req, log=lambda m: print(m, flush=True))
        data = []
        for arr, secs in zip(images, seconds):
            raw = protocol.to_bytes(arr, req.output_format)
            if req.response_format == 'url':
                name = uuid.uuid4().hex + '.' + req.output_format
                fp = os.path.join(STATE['files_dir'], name)
                with open(fp, 'wb') as f:
                    f.write(raw)
                _clean_files(STATE['files_dir'])
                data.append({'url': f'{self._base_url()}/files/{name}', 'seconds': secs})
            else:
                data.append({'b64_json': base64.b64encode(raw).decode('ascii'),
                             'seconds': secs})
        self._json(200, {
            'created': int(time.time()),
            'data': data,
            'model': STATE['served_name'],
            'size': f'{req.width}x{req.height}',
            'quality': req.quality,
            'output_format': req.output_format,
            'background': 'opaque',
            'seeds': [None if req.seed is None else req.seed + i for i in range(req.n)],
            'encode_seconds': svc.last_encode,
            'total_seconds': round(time.time() - t0, 2),
        })

    def _base_url(self) -> str:
        """``url`` 模式下客户端可达的根地址。

        Returns:
            比如 ``http://127.0.0.1:18100``；``--public-base-url`` 设了就优先用它。
        """
        if STATE.get('base_url'):
            return STATE['base_url'].rstrip('/')
        host = self.headers.get('Host') or f'{self.server.server_address[0]}:' \
                                            f'{self.server.server_address[1]}'
        return f'http://{host}'


def build_server(host: str, port: int, service: ImageService, *,
                 served_name: str = 'moss-image-sft', steps: int = 20,
                 guidance: float = 3.0, max_n: int = 10,
                 files_dir: str | None = None, base_url: str = ''):
    """装配好 HTTP 服务（不 ``serve_forever``，测试自己起线程）。

    Args:
        host: 监听地址。
        port: 端口，``0`` 表示随机。
        service: 已 warmup 的服务。
        served_name: ``/v1/models`` 报的名字。
        steps: 默认步数。
        guidance: 默认 CFG。
        max_n: 一次最多几张。
        files_dir: url 模式的落盘目录，缺省用临时目录。
        base_url: url 模式对外报的根地址。

    Returns:
        未启动的 ``ThreadingHTTPServer``。
    """
    files_dir = files_dir or os.path.join(tempfile.gettempdir(), 'coffin-images')
    os.makedirs(files_dir, exist_ok=True)
    STATE.update({'service': service, 'served_name': served_name,
                  'created': int(time.time()), 'steps': steps, 'guidance': guidance,
                  'max_n': max_n, 'files_dir': files_dir, 'base_url': base_url})
    srv = ThreadingHTTPServer((host, port), Handler)
    srv.daemon_threads = True
    return srv
