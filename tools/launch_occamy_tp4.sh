set -u

# 四卡张量并行把 Occamy-1.0（w8a8 预量化目录，nk 布局）起成常驻服务，并跑一遍冒烟请求。
#
# 四进程各只看到一张卡：这个引擎的张量并行按"一个进程一张健康 GPU"设计
# （models/qwen35/parallel.py），进程组是 CPU 上的 Gloo，跨 rank 只有请求广播与
# 设备侧 P2P 归约。所以这里不能用 torchrun 的 device 分配，必须每个 rank 自己设
# CUDA_VISIBLE_DEVICES 并把 RANK/WORLD_SIZE 写进环境。
#
# 默认起的是「能并发 + 能看图」的形态：
#   OCCAMY_BATCH=4   批解码行数（--max-num-seqs）。TP4 的跨卡归约在 P2P 设备内存里
#                    完成，gloo 只剩请求广播，所以多条请求可以同时在飞，调度器把
#                    它们凑成一次预填充/一次批解码。
#   OCCAMY_VISION=1  四个 rank 各装一份 fp16 视觉塔。产物必须带 model.visual.*
#                    （quant_disk.py --include-vision），脚本会先查 quant_index.json。
#   关掉就回到单条串行、纯文本：OCCAMY_BATCH=1 OCCAMY_VISION=0。
#
# 用法：
#   bash tools/launch_occamy_tp4.sh            # 起服务 + 冒烟 + 并发/视觉探针 + 停服务
#   OCCAMY_KEEP=1 bash tools/launch_occamy_tp4.sh   # 只起服务，不走冒烟也不停

H=/data/home/2024240384035
PY=/data/software/Anaconda3/2024.10-1/envs/py310/bin/python
# 两种布局：由 qjob 投递时本文件叫 `run.sh`、引擎树在它旁边的 `coffin/`；直接在本树里
# 跑时它在 `coffin/tools/` 下、引擎根就是上一级。只按后一种算会把 `$HERE/..` 认成
# `coffin-work`，四个 rank 全在 import 阶段找不到包。
HERE=$(cd "$(dirname "$0")" && pwd)
if [ -d "$HERE/coffin/tools" ]; then
    ENGINE_ROOT=$HERE/coffin
else
    ENGINE_ROOT=$(cd "$HERE/.." && pwd)
fi
# 默认指向**带视觉**的那版产物：`occamy-1.0-W8A8-nk` 是没带 `--include-vision` 的旧目录
# （quant_index.json 里 vision:false、333 个 model.visual.* 没落盘），拿它起服务会在视觉
# 预检处 exit 67。文本-only 的场景显式给 OCCAMY_MODEL 指回旧目录即可。
MODEL=${OCCAMY_MODEL:-$H/models/occamy-1.0-W8A8-nk-vision}
SOCK=${OCCAMY_SOCK:-/tmp/occamy_tp4.sock}
WORLD=${OCCAMY_WORLD:-4}
MAX_SEQ=${OCCAMY_SEQ:-16384}
LOGDIR=${OCCAMY_LOGS:-$ENGINE_ROOT/../occamy_tp4_logs}
PORT=${OCCAMY_PORT:-29531}

export PATH=/data/software/Anaconda3/2024.10-1/envs/py310/bin:$PATH
export TORCH_EXTENSIONS_DIR=$H/torch_ext_coffin_corex
export COFFIN_BACKEND=${COFFIN_BACKEND:-corex}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$ENGINE_ROOT${PYTHONPATH:+:$PYTHONPATH}
# 合并窗口按「步」计：突发到达的几条请求先空转一步再准入，第一条就不会被抢成
# 「稠密单发」把其余几条挡在门外（那会让 --max-num-seqs 退化成串行）。代价是
# 真正孤身一条时多等一步（约 20 ms）。0 表示不等待。
export COFFIN_BATCH_WINDOW=${COFFIN_BATCH_WINDOW:-1}

echo "HOST=$(hostname)  ENGINE=$ENGINE_ROOT"
echo "MODEL=$MODEL  WORLD=$WORLD  MAX_SEQ=$MAX_SEQ  BATCH=${OCCAMY_BATCH:-4}  VISION=${OCCAMY_VISION:-1}"
if [ ! -d "$MODEL" ]; then
    echo "MODEL_MISSING=$MODEL"
    exit 66
fi

# 批与视觉的开关先落到两个数组里，四个 rank 用同一份。
BATCH=${OCCAMY_BATCH:-4}
VISION=${OCCAMY_VISION:-1}
VISION_ARGS=(--no-vision)
if [ "$VISION" = "1" ]; then
    # 视觉塔要求产物里有 model.visual.*：quant_disk.py 不带 --include-vision 时这些
    # 张量不会被写出来（quant_index.json 里是 "vision": false）。先查一遍，比起完
    # 四个 rank、读完 9 GiB 再由加载器抛 "checkpoint has no vision tensors" 便宜。
    if [ ! -f "$MODEL/quant_index.json" ]; then
        echo "VISION_PREFLIGHT=skip (no quant_index.json; the loader decides)"
        VISION_ARGS=()
    elif "$PY" -c "import json,sys; sys.exit(0 if json.load(open(sys.argv[1])).get('vision') else 1)" \
            "$MODEL/quant_index.json"; then
        echo "VISION_PREFLIGHT=ok"
        VISION_ARGS=()
    else
        echo "VISION_MISSING=$MODEL carries no model.visual.* tensors"
        echo "  re-quantise: python3 tools/quant_disk.py --checkpoint <src> --out $MODEL --layout nk --include-vision"
        echo "  or start text-only: OCCAMY_VISION=0 bash $0"
        exit 67
    fi
fi

# 卡的健康是会话级事实：同一机箱里会有一张卡挂死，每次坏的是哪张都不一样，所以逐卡
# 用 8x8 matmul 实测，只取通过的那几张。timeout 只写 5 秒——挂死的表现是永不返回。
AVAILABLE=${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}
CARDS=()
echo "--- card selection (need $WORLD) ---"
for DEV in $(echo "$AVAILABLE" | tr ',' ' '); do
    if [ ${#CARDS[@]} -ge "$WORLD" ]; then
        break
    fi
    if CUDA_VISIBLE_DEVICES=$DEV timeout --foreground -k 2 5 "$PY" -B -u -c \
        "import torch; a=torch.randn(8,8,dtype=torch.bfloat16,device='cuda'); b=a@a; torch.cuda.synchronize(); raise SystemExit(0 if bool(torch.isfinite(b).all()) else 1)" \
        >/dev/null 2>&1; then
        CARDS+=("$DEV")
    else
        echo "DEAD_CARD=$DEV"
    fi
done
if [ ${#CARDS[@]} -lt "$WORLD" ]; then
    echo "NOT_ENOUGH_HEALTHY_CARDS got=${#CARDS[@]} need=$WORLD"
    exit 64
fi
echo "PICKED=${CARDS[*]}"
# 之后每一次 python 调用（预热、ping、探针）都会在 `import backends` 时建默认流，
# 默认流落在 `CUDA_VISIBLE_DEVICES` 的第一张上——而那张很可能正是上面刚判死的。
# 所以把可见卡钉到第一张健康卡；四个 rank 自己会用自己的 CUDA_VISIBLE_DEVICES 覆盖。
export CUDA_VISIBLE_DEVICES=${CARDS[0]}

# 四个 rank 同时 import 后端会在共用的 TORCH_EXTENSIONS_DIR 上抢同一个 build lock：
# 谁先把 ``coffin_corex_ops_v20/lock`` 建出来，其余三个有时会撞上「目录刚被删」的窗口，
# 报 FileNotFoundError 并在起服务前就退出（实测 790 的 rank2 就是这样死的，而其余三个
# 静默等在 Gloo 里）。所以先用**一个**进程把扩展编译/校验出来，再起四个 rank。
echo "--- warm the corex extension (single process) ---"
# 这一句也必须钉在**一张健康的卡**上：`import backends` 会顺手建默认流，裸着跑就会
# 挑 CUDA_VISIBLE_DEVICES 里的第一张，而那张恰好是上面刚判死的，于是整段预热在
# 驱动的 nanosleep 里空转——日志停在 `--- quantise ---`/`--- warm ---` 一行不涨。
CUDA_VISIBLE_DEVICES=${CARDS[0]} "$PY" -B -u -c "import sys; sys.path.insert(0, '$ENGINE_ROOT'); import backends; print(backends.status())" \
    || { echo "BACKEND_WARMUP_FAILED"; exit 65; }

mkdir -p "$LOGDIR"
rm -f "$SOCK"
# 稠密（非 int8）那一档：`--fp16` 是 `runtime.py` 的 `action="store_false"`，用它才能让
# 参考后端拿到 bf16 专家栈（它没有分组 int8 内核，见 occref1 的报错）。开关必须在本
# 文件里翻成参数：`--env 'EXTRA=--fp16'` 里那个值以 `-` 开头，网关不肯当赋值传下来。
DENSE=()
[ "${FP16:-0}" = "1" ] && DENSE=(--fp16)
PIDS=()
# TP 采样信箱是 /dev/shm 里按 uid 共享的文件。上一轮服务留下的 seq 会被这一轮的非
# leader 当成"已经见过"，之后永远等不到更大的 seq，整组在 15s 后 abort（现象是
# `rank1 等 rank0 的采样结果超时（seen=700, seq=2）`）。所以每次启动换一个 epoch，
# 四个 rank 继承同一个值，等于用一份全新的信箱。
export COFFIN_TOKEN_EPOCH=${COFFIN_TOKEN_EPOCH:-$(date +%s%N)}
rm -f /dev/shm/occamy_token_$(id -u).bin
echo "TOKEN_MB_EPOCH=$COFFIN_TOKEN_EPOCH"
for ((R = 0; R < WORLD; R++)); do
    CUDA_VISIBLE_DEVICES=${CARDS[$R]} RANK=$R WORLD_SIZE=$WORLD \
    MASTER_ADDR=127.0.0.1 MASTER_PORT=$PORT \
        "$PY" -B -u -m entrypoints.cli.runtime --serve \
        --model "$MODEL" --sock "$SOCK" --max-seq "$MAX_SEQ" \
        "${DENSE[@]}" --no-bench "${VISION_ARGS[@]}" --prefill-quantum 2048 --max-num-seqs "$BATCH" \
        > "$LOGDIR/rank$R.log" 2>&1 &
    PIDS+=($!)
    echo "STARTED rank=$R card=${CARDS[$R]} pid=$!"
done

cleanup() {
    for pid in "${PIDS[@]:-}"; do
        kill "$pid" 2>/dev/null
    done
}
trap cleanup EXIT

echo "--- waiting for socket (up to 600 s) ---"
for _ in $(seq 1 600); do
    if [ -S "$SOCK" ]; then
        break
    fi
    if ! kill -0 "${PIDS[0]}" 2>/dev/null; then
        echo "RANK0_DIED"
        tail -40 "$LOGDIR/rank0.log"
        exit 70
    fi
    sleep 1
done
if [ ! -S "$SOCK" ]; then
    echo "SOCKET_TIMEOUT"
    for ((R = 0; R < WORLD; R++)); do
        echo "=== rank$R tail ==="
        tail -20 "$LOGDIR/rank$R.log"
    done
    exit 71
fi
echo "SOCKET_READY=$SOCK"

grep -h "^\[serve\]" "$LOGDIR"/rank*.log || true

echo "--- ping ---"
"$PY" -B -u -m entrypoints.cli.runtime --sock "$SOCK" ping || echo "PING_FAILED=$?"

echo "--- generate / chat ---"
# 不用 `runtime.py generate`：它直接读 `r["text"]`，服务端回错误字典时就成了
# `KeyError: 'text'`，真正的原因被这个键访问吞掉。探针原样打字段。
PROBE_N=${PROBE_N:-24}
PROBE_REPEAT=${PROBE_REPEAT:-1}
PROBE_GEN=${PROBE_GEN:-1}
"$PY" -B -u "$ENGINE_ROOT/tools/probe_occamy_gen.py" --sock "$SOCK" -n "$PROBE_N" \
    --repeat "$PROBE_REPEAT" --ngenerate "$PROBE_GEN" --repeat-step "${PROBE_STEP:-1}" || echo "GEN_PROBE_FAILED=$?"

# 并发 + 视觉探针：四路同时进 socket，看它们是不是被同一批推进（墙钟明显短于 4 倍
# 单条、同一 prompt 的贪心输出逐 token 相同），以及一张图能不能走完视觉塔。
# OCCAMY_BATCH=1 时它只是串行基线，读数照样打出来。
CONCUR_ARGS=(--sock "$SOCK" --concurrency "${PROBE_CONCUR:-4}" -n "${PROBE_CONCUR_N:-16}")
if [ "$VISION" = "1" ]; then
    CONCUR_ARGS+=(--image)
fi
"$PY" -B -u "$ENGINE_ROOT/tools/probe_occamy_concur.py" "${CONCUR_ARGS[@]}" \
    || echo "CONCUR_PROBE_FAILED=$?"

if [ "${OCCAMY_KEEP:-0}" = "1" ]; then
    echo "OCCAMY_KEEP=1 -> 保持服务运行，PIDS=${PIDS[*]}"
    trap - EXIT
    wait
    exit 0
fi

echo "--- stop ---"
"$PY" -B -u -m entrypoints.cli.runtime --sock "$SOCK" stop || true
wait
echo "TP4_SERVE_DONE"
