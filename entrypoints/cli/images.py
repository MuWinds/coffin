"""OpenAI Images 兼容服务（``/v1/images/generations``）的命令行入口。

Module: ``coffin.entrypoints.cli``。与 ``cli.openai`` 不同，这里没有"等引擎"那一步：
权重就装在本进程。

实测（BI-V100，32 GiB）：精确显存分配后三块权重共占约 22.5 GiB（Text 12.9 GiB /
DiT 9.5 GiB / VAE 0.1 GiB），剩余约 9.2 GiB 足以容纳 1024² 中间缓冲。所以默认
``--keep auto``：空闲显存 >= 26 GiB 自动全常驻（预热约 5 s，之后 512² 新 prompt
约 8.9 s、1024² 约 43.8 s），显存不足时自动回落到 ``swap`` 逐请求装卸。

Constraints:
    * ``/v1/images/edits`` 与 ``variations`` 不实现；请求会拿到 400 与
      ``unsupported_endpoint``。
"""

from __future__ import annotations

import argparse
import json
import time

from entrypoints.images import app as _app


def main() -> None:
    """建服务、预热、开始监听，直到进程被杀。

    Raises:
        SystemExit: 预热失败（``--keep all`` 装不下时最常见）。
    """
    ap = argparse.ArgumentParser(
        description="OpenAI Images compatible HTTP API for MOSS-Image (text-to-image)")
    ap.add_argument("--model", default="", help="MOSS-Image-SFT 目录（缺省用"
                                              " models.mossimage.pipeline.DEFAULT_MODEL）")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18100)
    ap.add_argument("--served-model-name", default="moss-image-sft",
                    help="`/v1/models` 报的 id，也是 `model` 字段的合法值")
    ap.add_argument("--keep", default="auto", choices=("auto", "all", "swap"),
                    help="auto=显存 >= 26 GiB 自动全常驻，否则 swap（默认）；"
                         "all=三块常驻（约 23 GiB，零换入换出）；swap=逐请求装卸")
    ap.add_argument("--steps", type=int, default=20, help="默认采样步数（quality=high/auto）")
    ap.add_argument("--guidance", type=float, default=3.0, help="默认 CFG 强度")
    ap.add_argument("--skip-layer", type=int, default=22,
                    help="uncond 分支跳过的层（官方 22；-1 = 不跳）")
    ap.add_argument("--no-cfg-cache", action="store_true",
                    help="关闭后段 CFG 增量复用（每步全跑 cond+uncond）")
    ap.add_argument("--max-n", type=int, default=10, help="一条请求最多几张（常驻下每张约 8.7 s@512）")
    ap.add_argument("--files-dir", default="",
                    help="response_format=url 的落盘目录（缺省为系统临时目录）")
    ap.add_argument("--public-base-url", default="",
                    help="url 模式对外报的根地址（缺省按请求的 Host 头拼）")
    ap.add_argument("--verbose", action="store_true", help="逐层打印耗时")
    args = ap.parse_args()

    from models.mossimage.pipeline import DEFAULT_MODEL

    model = args.model or DEFAULT_MODEL
    if args.keep == "auto":
        import cxrt
        rt = cxrt.open_runtime(args.device)
        free_b, _ = rt.cudart.mem_info()
        keep = ("text", "dit", "vae") if free_b >= (26 << 30) else ()
        resolved_keep = "all" if keep else "swap"
    else:
        keep = {"all": ("text", "dit", "vae"), "swap": ()}[args.keep]
        resolved_keep = args.keep
    svc = _app.ImageService(model, device=args.device, keep=keep, steps=args.steps,
                            guidance=args.guidance, skip_layer=args.skip_layer,
                            cfg_reuse=not args.no_cfg_cache, verbose=args.verbose)
    print(f"[server] loading {model} (keep={resolved_keep}) ...", flush=True)
    t0 = time.time()
    try:
        info = svc.warmup()
    except RuntimeError as exc:
        raise SystemExit(f"weights do not fit with --keep {args.keep}: {exc}\n"
                         f"retry with --keep swap")
    print(f"[server] ready in {time.time() - t0:.1f}s: {json.dumps(info, ensure_ascii=False)}",
          flush=True)
    srv = _app.build_server(args.host, args.port, svc,
                            served_name=args.served_model_name, steps=args.steps,
                            guidance=args.guidance, max_n=args.max_n,
                            files_dir=args.files_dir or None,
                            base_url=args.public_base_url)
    print(f"[server] listening on http://{args.host}:{args.port}/v1 "
          f"(POST /v1/images/generations, GET /v1/models, GET /healthz; "
          f"model id {args.served_model_name}, keep={resolved_keep}, steps={args.steps}, "
          f"cfg={args.guidance}, n<={args.max_n})", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
