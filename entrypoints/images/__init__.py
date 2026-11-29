"""OpenAI Images 兼容的 HTTP 适配器（文生图）。

Module: ``coffin/entrypoints/images``。与 ``entrypoints.openai`` 并列：那个把请求转给
socket 后面的 chat 引擎，这个把 MOSS-Image 的权重攥在自己进程里直接出图。

Constraints:
    * 线格式按 OpenAI Images 对齐（``/v1/images/generations`` 的请求体与
      ``{"created", "data": [{"b64_json"}]}`` 的响应体），客户端依赖这些键。
    * 这里的任何异常都必须转成 HTTP 响应，进程不能因为一条坏请求退出。
"""

from entrypoints.images.app import (  # noqa: F401
    STATE,
    Handler,
    ImageService,
    build_server,
)
