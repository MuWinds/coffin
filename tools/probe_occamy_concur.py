"""并发（批解码）与视觉的冒烟探针。

Module: coffin/tools。服务已经起好的前提下，从**外部客户端视角**验证两件事：

* 并发：``N`` 条同样的请求同时进 socket。批开着的 TP4 上它们应当被同一次前向推进
  ——聚合吞吐高于单条、总墙钟明显短于 ``N`` 倍单条——而且贪心输出逐 token 相同。
  最后这一条才是真正的契约：静态批必须算出与非批处理一模一样的数字
  （见 ``models/qwen35/batch.py`` 的模块约束）。
* 视觉：现场构造一张 PNG 走 ``op: chat``，报告 ``n_images`` / ``image_tokens`` /
  ``prefill_ms``。三者都非零才说明处理器、视觉塔、mRoPE 与分页池这条链真的接上了，
  而不是「服务接受了请求、回了 503」。

用法（服务已起）::

    python tools/probe_occamy_concur.py --sock /tmp/occamy_tp4.sock
    python tools/probe_occamy_concur.py --sock ... --concurrency 4 --image /tmp/a.png

输出 ``CONCUR_JSON_BEGIN..END``，任何失败都照常打在 JSON 里；退出码仍然是 0，
因为要的是证据，不是「命令成功」。
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import sys
import threading
import time
from pathlib import Path

_ENGINE = Path(__file__).resolve().parents[1]
if str(_ENGINE) not in sys.path:
    sys.path.insert(0, str(_ENGINE))

from serving.runtime_transport import call  # noqa: E402


def _show(tag: str, payload: dict, limit: int = 240) -> None:
    """打一条结果；长字符串截断，保住形状与失败原因。"""
    out = {}
    for k, v in payload.items():
        if isinstance(v, str) and len(v) > limit:
            out[k] = v[:limit] + f"…({len(v)} chars)"
        elif isinstance(v, list) and len(v) > 16:
            out[k] = v[:16] + [f"…{len(v) - 16} more"]
        else:
            out[k] = v
    print(f"[{tag}] " + json.dumps(out, ensure_ascii=False), flush=True)


def _make_png(path: str) -> bytes:
    """造一张带几何结构的 PNG。

    Args:
        path: 写入路径；同时作为返回值来源（调用方再读一遍字节）。

    Returns:
        PNG 字节。四块色块加一条斜线，视觉塔看到的是可区分的 patch，而不是纯色图
        那种每块都一样、出错也看不出来的输入。
    """
    from PIL import Image, ImageDraw

    img = Image.new("RGB", (512, 512), (248, 248, 248))
    d = ImageDraw.Draw(img)
    d.rectangle((24, 24, 232, 232), fill=(200, 40, 40))
    d.rectangle((280, 24, 488, 232), fill=(40, 90, 200))
    d.rectangle((24, 280, 232, 488), fill=(40, 160, 90))
    d.rectangle((280, 280, 488, 488), fill=(20, 20, 20))
    d.line((24, 488, 488, 24), fill=(240, 210, 40), width=10)
    img.save(path)
    return Path(path).read_bytes()


def _one(sock: str, req: dict, slot: int, out: list) -> None:
    """跑一条请求并把计时与结果放进 ``out[slot]``。"""
    t0 = time.time()
    try:
        rep = call(sock, req)
    except Exception as exc:                      # noqa: BLE001 - 探针要留住原因
        rep = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    rep["_wall_s"] = time.time() - t0
    out[slot] = rep


def _solo(sock: str, prompt: str, n: int) -> dict:
    """单条基线：同一 prompt、同一预算，串行跑一次。"""
    t0 = time.time()
    rep = call(sock, {"op": "generate", "prompt": prompt, "max_new": n,
                      "temperature": 0})
    rep["_wall_s"] = time.time() - t0
    return rep


def _concurrency(sock: str, prompt: str, n: int, n_way: int, baseline: bool) -> dict:
    """并发跑 ``n_way`` 条同一请求，再和单条基线比。

    Args:
        sock: 引擎 socket。
        prompt: 四条请求共用的 prompt。
        n: 每条的输出 token 上限。
        n_way: 并发条数。
        baseline: 是否先串行跑一条做基线。

    Returns:
        汇总字典（打印用）。
    """
    solo = _solo(sock, prompt, n) if baseline else None
    results: list = [None] * n_way
    threads = []
    t0 = time.time()
    for i in range(n_way):
        thread = threading.Thread(
            target=_one, args=(sock, {"op": "generate", "prompt": prompt,
                                      "max_new": n, "temperature": 0}, i, results),
            daemon=True)
        threads.append(thread)
        thread.start()
    for thread in threads:
        thread.join()
    wall = time.time() - t0

    ok = [r for r in results if r and r.get("ok")]
    tokens = [list(r.get("tokens") or []) for r in ok]
    same = bool(tokens) and all(t == tokens[0] for t in tokens)
    total = sum(len(t) for t in tokens)
    agg = total / wall if wall else 0.0
    solo_rate = 0.0
    if solo and solo.get("ok"):
        solo_rate = len(solo.get("tokens") or []) / max(solo.get("_wall_s") or 0.0, 1e-9)
    for i, rep in enumerate(results):
        _show(f"concur.rank{i}", rep)
    return {
        "concurrency": n_way,
        "ok": len(ok),
        "failed": n_way - len(ok),
        "wall_ms": round(wall * 1000, 1),
        "tokens": total,
        "agg_tok_s": round(agg, 2),
        "identical": same,
        "solo_tok_s": round(solo_rate, 2) if solo_rate else None,
        "speedup": round(agg / solo_rate, 2) if solo_rate else None,
        "errors": [r.get("error") for r in results if r and not r.get("ok")],
    }


def _vision(sock: str, image_path: str, prompt: str, n: int) -> dict:
    """一张图走 ``op: chat``，报告图像路径实际做了多少事。"""
    raw = _make_png(image_path)
    req = {
        "op": "chat",
        "messages": [{"role": "user", "content": [
            {"type": "image"},
            {"type": "text", "text": prompt},
        ]}],
        "images": [{"b64": base64.b64encode(raw).decode(),
                    "mime": "image/png"}],
        "max_new": n,
        "temperature": 0,
    }
    t0 = time.time()
    rep = call(sock, req)
    rep["_wall_s"] = time.time() - t0
    _show("vision", rep)
    n_img = int(rep.get("n_images") or 0)
    img_tokens = int(rep.get("image_tokens") or 0)
    return {
        "ok": bool(rep.get("ok")),
        "n_images": n_img,
        "image_tokens": img_tokens,
        "n_prompt": rep.get("n_prompt"),
        "prefill_ms": rep.get("prefill_ms"),
        "wall_ms": round((rep.get("_wall_s") or 0) * 1000, 1),
        "text_head": (rep.get("text") or "")[:80],
        "vision_roundtrip": bool(n_img and img_tokens and rep.get("ok")),
        "error": None if rep.get("ok") else rep.get("error"),
    }


def main(argv: list[str] | None = None) -> int:
    """命令行入口：ping 一次，然后跑并发与（可选）视觉。"""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sock", default="/tmp/occamy_tp4.sock")
    ap.add_argument("--concurrency", type=int, default=4,
                    help="同时进 socket 的请求数；批开着时应当小于 4 倍单条墙钟")
    ap.add_argument("-n", "--max-new", type=int, default=16)
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--image", nargs="?", const="/tmp/occamy_probe.png",
                    default=None, help="跑一次带图请求；不给路径就写 /tmp/occamy_probe.png")
    ap.add_argument("--no-baseline", action="store_true",
                    help="不先跑单条基线（省一半时间，但没有 speedup）")
    args = ap.parse_args(argv)

    if not Path(args.sock).exists():
        print(f"no socket: {args.sock}", flush=True)
        return 66

    ping = call(args.sock, {"op": "ping"})
    _show("ping", {k: ping.get(k) for k in
                   ("ok", "batch", "decode_capacity", "vision", "vision_int8",
                    "backend", "vram_gib", "max_seq")})
    if not ping.get("ok"):
        print("CONCUR_JSON_BEGIN")
        print(json.dumps({"ping": ping}, ensure_ascii=False))
        print("CONCUR_JSON_END")
        return 0

    summ = {"ping": {"batch": ping.get("batch"),
                     "decode_capacity": ping.get("decode_capacity"),
                     "vision": ping.get("vision")}}
    summ["concurrency"] = _concurrency(args.sock, args.prompt, args.max_new,
                                       max(1, args.concurrency),
                                       not args.no_baseline)
    if args.image:
        summ["vision"] = _vision(args.sock, args.image, "Describe this image briefly.",
                                 args.max_new)

    print("CONCUR_JSON_BEGIN")
    print(json.dumps(summ, ensure_ascii=False))
    print("CONCUR_JSON_END")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
