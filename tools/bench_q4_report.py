"""Summarize unprofiled bench_q35 engine logs, one file per configuration."""

import argparse
from pathlib import Path
import re
from statistics import median


def read_runs(path):
    runs = []
    pending = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("ENGINE "):
            if pending is not None:
                raise ValueError(f"{path} lacks SPEC stats for the preceding run")
            pending = dict(re.findall(r"(\w+)=([^ ]+)", line))
        elif line.startswith("SPEC stats:") and pending is not None:
            stats = dict(re.findall(r"(\w+)=(\d+)", line))
            if int(pending["spec_k"]) != 0 or any(
                int(stats[k]) for k in ("steps", "drafted", "accepted")
            ):
                raise ValueError(f"{path} includes speculative decoding")
            steps = int(pending["dec_steps"])
            if steps < 1 or steps != int(pending["gen"]) - 1:
                raise ValueError(f"{path} has an invalid decode step count")
            if int(pending["run"]) != len(runs):
                raise ValueError(f"{path} must contain one complete benchmark")
            runs.append(pending)
            pending = None
    if pending is not None or len(runs) < 2:
        raise ValueError(f"{path} needs a cold run and at least one complete warm run")
    if len({(r["prompt"], r["gen"], r.get("budget")) for r in runs}) != 1:
        raise ValueError(f"{path} mixes request shapes or budgets")
    return runs


def summarize(path):
    runs = read_runs(path)
    n = int(runs[0]["prompt"])
    warm = runs[1:]
    prefill = median(float(r["prefill_ms"]) for r in warm)
    decode = median(float(r["dec_mean"]) for r in warm)
    # Positive headroom means the median latency is within the target budget.
    return (path.name, n, runs[0]["gen"], runs[0].get("budget", "?"), len(warm),
            runs[0]["prefill_ms"], f"{prefill:.2f}", f"{1000*n/prefill:.2f}",
            f"{1000*n/3000-prefill:+.2f}", f"{decode:.3f}", f"{1000/decode:.2f}",
            f"{1000/80-decode:+.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    args = parser.parse_args()
    print("file prompt gen budget warm cold_ttft_ms ttft_ms prefill_tps "
          "prefill_headroom_ms decode_ms decode_tps decode_headroom_ms")
    for path in args.logs:
        try:
            print(*summarize(path))
        except (ValueError, KeyError, OSError, ZeroDivisionError) as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()

