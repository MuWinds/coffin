set -u

# 给 occamy-1.0 重新量化一版**带视觉塔**的 W8A8 目录。
#
# 为什么要有这一步：`occamy-1.0-W8A8-nk` 是 `quant_disk.py` 不带 `--include-vision` 的产物，
# `quant_index.json` 里 `"vision": false`、`skipped_vision_tensors: 333`，`model.visual.*`
# 一个字节都没落盘。TP 的视觉塔每卡一份完整权重（不分片、视觉侧没有归约），加载器只能
# 从同一个目录里拿，所以「文本 int8 + 视觉 bf16」必须由同一次量化写出来。
#
# 必须在一张加速卡上跑：`--device auto` 选中的是后端那张卡。登录节点没有驱动，
# 用 `--device cpu` 虽然能跑，但量化路径的舍入与运行时那条不一致，「预量化 vs 运行时
# 量化逐位一致」的验收口径就没了（见 tools/quant_disk.py 顶部的 Constraints）。
#
# 用法（由 qjob.py 作为作业脚本投递，或在大卡节点上直接 bash）：
#   qjob.py q-occamy-vis --script tools/quant_occamy_vision.sh \
#       --tree ../../../coffin:coffin -g 1 -c 8 -t 30 --wait
#
# 覆盖：OCCAMY_SRC / OCCAMY_OUT。

H=/data/home/2024240384035
PY=/data/software/Anaconda3/2024.10-1/envs/py310/bin/python

# 两种布局：qjob 把入口放在载荷根、`coffin/` 在它旁边；直接在本树里跑时入口在 `tools/`。
HERE=$(cd "$(dirname "$0")" && pwd)
if [ -d "$HERE/coffin/tools" ]; then
    ENGINE_ROOT=$HERE/coffin
else
    ENGINE_ROOT=$(cd "$HERE/.." && pwd)
fi

SRC=${OCCAMY_SRC:-$H/models/occamy-1.0}
OUT=${OCCAMY_OUT:-$H/models/occamy-1.0-W8A8-nk-vision}

export PATH=/data/software/Anaconda3/2024.10-1/envs/py310/bin:$PATH
export TORCH_EXTENSIONS_DIR=$H/torch_ext_coffin_corex
export COFFIN_BACKEND=${COFFIN_BACKEND:-corex}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$ENGINE_ROOT${PYTHONPATH:+:$PYTHONPATH}

echo "HOST=$(hostname)  ENGINE=$ENGINE_ROOT"
echo "SRC=$SRC"
echo "OUT=$OUT"

if [ ! -d "$SRC" ]; then
    echo "SRC_MISSING=$SRC"
    exit 66
fi

if [ -f "$OUT/quant_index.json" ]; then
    if "$PY" -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('vision') else 1)" \
            "$OUT/quant_index.json"; then
        echo "ALREADY_DONE=$OUT (vision=true, reuse)"
        exit 0
    fi
    echo "OUT_EXISTS_WITHOUT_VISION=$OUT -> re-writing it in place"
fi

echo "--- healthy card ---"
# 只要看到 `is_available` 就开工是不够的：BI-V100 集群里有节点单卡把驱动卡死在
# `cudaStreamCreate` 里——进程握着卡、GPU util 100%、CPU 却在 nanosleep 空转，
# 日志一行不涨。这里逐张建一条流并加硬超时，把「卡在不健康的卡上」变成选下一张；
# 选中的那张通过 CUDA_VISIBLE_DEVICES 交给量化进程，它只认 cuda:0 就够了。
PICKED=""
for cand in 0 1 2 3 4 5 6 7; do
    if CUDA_VISIBLE_DEVICES=$cand timeout 60 "$PY" -B -u -c "
import torch
print('  dev', torch.cuda.get_device_name(0))
s = torch.cuda.Stream()
" >/dev/null 2>&1; then
        PICKED=$cand
        echo "PICKED_DEVICE=$cand"
        break
    fi
    echo "DEAD_DEVICE=$cand (cudaStreamCreate did not return in 60s)"
done
if [ -z "$PICKED" ]; then
    echo "NO_HEALTHY_DEVICE"
    exit 65
fi
export CUDA_VISIBLE_DEVICES=$PICKED

echo "--- quantise (int8 text + bf16 vision) ---"
# 硬超时比作业时限短一点：进程自己退出会把 rc 打出来，不会只留一个被 kjob 砍死的空日志。
time timeout 2880 "$PY" -B -u "$ENGINE_ROOT/tools/quant_disk.py" \
    --checkpoint "$SRC" --out "$OUT" --include-vision
rc=$?
echo "QUANT_RC=$rc"
if [ "$rc" -ne 0 ]; then
    exit "$rc"
fi

echo "--- index summary ---"
"$PY" -B -u - "$OUT/quant_index.json" <<'PY'
import json
import sys

idx = json.load(open(sys.argv[1], encoding="utf-8"))
print("VISION", idx.get("vision"))
print("SKIPPED_VISION", idx.get("skipped_vision_tensors"))
print("FILES", len(idx.get("files") or {}))
print("TOTALS", json.dumps(idx.get("totals") or {}, ensure_ascii=False))
kinds = idx.get("kinds") or {}
print("KINDS", json.dumps({k: sum(1 for v in kinds.values() if v == k) for k in set(kinds.values())}))
print("HAS_VISUAL", any(t.startswith("model.visual.") for t in idx.get("tensors") or ()))
PY
echo "QUANT_VISION_DONE"
