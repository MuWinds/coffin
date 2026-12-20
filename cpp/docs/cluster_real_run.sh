#!/usr/bin/env bash
# =============================================================================
# C++ 图像模型（Qwen-Image / MOSS-Image）真实大权重集群冒烟脚本
#
# 目标：在 BI-V100 集群（或任意带 g++/cmake 的 Linux 机器）上，用真实 checkpoint
# 跑一次最小分辨率出图，记录模型路径、命令、时延、RSS 峰值与输出校验和。
#
# 用法（在登录节点或作业脚本里）：
#   MODEL_DIR=/data/home/<学号>/models/Qwen-Image-2.1 \
#   PROMPT="a red fox in snow" SIZE=512x512 STEPS=4 SOLVER=euler \
#   bash cluster_real_run.sh qwenimage
#
#   MODEL_DIR=/data/home/<学号>/models/MOSS-Image \
#   PROMPT="a cat" SIZE=512x512 STEPS=20 SOLVER=multistep2 \
#   bash cluster_real_run.sh mossimage
#
# 变量：
#   MODEL_DIR   模型根目录（必须含 transformer/ text_encoder/ vae/，tokenizer.json）
#   PROMPT      正向提示词
#   NEGATIVE    负向提示词（仅 Qwen-Image CFG；留空则关闭引导）
#   SIZE        WxH，16 的倍数
#   STEPS       采样步数
#   SOLVER      euler | multistep2（MOSS 生效；Qwen 走 FlowMatch Euler）
#   SEED        初始噪声种子
#   OUT         输出 PNG 路径
#   BUILD_DIR   C++ 构建目录（默认 $SCRIPT_DIR/../build）
# =============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CPP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

MODEL_DIR="${MODEL_DIR:?set MODEL_DIR to the real checkpoint root}"
PROMPT="${PROMPT:-a red fox in snow}"
NEGATIVE="${NEGATIVE:-}"
SIZE="${SIZE:-512x512}"
STEPS="${STEPS:-4}"
SOLVER="${SOLVER:-euler}"
SEED="${SEED:-7}"
OUT="${OUT:-${SCRIPT_DIR}/cluster_out.png}"
BUILD_DIR="${BUILD_DIR:-${CPP_DIR}/build}"

if [[ ! -d "${MODEL_DIR}" ]]; then
  echo "ERROR: MODEL_DIR does not exist: ${MODEL_DIR}" >&2
  exit 2
fi
for sub in transformer text_encoder vae; do
  if [[ ! -d "${MODEL_DIR}/${sub}" ]]; then
    echo "WARN: ${MODEL_DIR}/${sub} missing (some ports tolerate a missing sub-dir)" >&2
  fi
done

# ---- 1. 构建（本地源码已随同步树到集群；缺工具链时按集群模块补齐） ----
if [[ ! -x "${BUILD_DIR}/bin/coffin-qwenimage" ]]; then
  echo "[build] configuring in ${BUILD_DIR}"
  cmake -S "${CPP_DIR}" -B "${BUILD_DIR}" -G Ninja \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++
  cmake --build "${BUILD_DIR}" -j"$(nproc)"
fi

W="${SIZE%%x*}"
H="${SIZE##*x}"

run_qwenimage() {
  echo "[run] qwenimage model=${MODEL_DIR} size=${SIZE} steps=${STEPS} solver=${SOLVER}"
  local args=(
    -m "${MODEL_DIR}"
    --prompt "${PROMPT}"
    --size "${W}x${H}"
    --steps "${STEPS}"
    --seed "${SEED}"
    --out "${OUT}"
  )
  if [[ -n "${NEGATIVE}" ]]; then
    args+=(--negative "${NEGATIVE}" --guidance 3.0)
  fi

  # /usr/bin/time -v 记录 RSS 峰值；没有 time 就退化为直接运行。
  if command -v /usr/bin/time >/dev/null 2>&1; then
    /usr/bin/time -v "${BUILD_DIR}/bin/coffin-qwenimage" "${args[@]}" 2> "${OUT}.time"
    grep -E "Elapsed|Maximum resident|User time|System time" "${OUT}.time" || true
  else
    "${BUILD_DIR}/bin/coffin-qwenimage" "${args[@]}"
  fi
}

run_mossimage() {
  echo "[run] mossimage model=${MODEL_DIR} size=${SIZE} steps=${STEPS} solver=${SOLVER}"
  local args=(
    -m "${MODEL_DIR}"
    --prompt "${PROMPT}"
    --size "${W}x${H}"
    --steps "${STEPS}"
    --solver "${SOLVER}"
    --seed "${SEED}"
    --out "${OUT}"
  )

  if command -v /usr/bin/time >/dev/null 2>&1; then
    /usr/bin/time -v "${BUILD_DIR}/bin/coffin-mossimage" "${args[@]}" 2> "${OUT}.time"
    grep -E "Elapsed|Maximum resident|User time|System time" "${OUT}.time" || true
  else
    "${BUILD_DIR}/bin/coffin-mossimage" "${args[@]}"
  fi
}

case "${1:-qwenimage}" in
  qwenimage) run_qwenimage ;;
  mossimage) run_mossimage ;;
  *) echo "ERROR: unknown model '${1}' (qwenimage|mossimage)" >&2; exit 2 ;;
esac

# ---- 2. 输出校验：存在性 + 尺寸 + sha256，便于复现比对 ----
if [[ ! -s "${OUT}" ]]; then
  echo "ERROR: output image missing or empty: ${OUT}" >&2
  exit 3
fi
echo "[out] ${OUT}"
sha256sum "${OUT}"
file "${OUT}" 2>/dev/null || true
echo "[done] model=${MODEL_DIR} prompt=${PROMPT} size=${SIZE} steps=${STEPS} solver=${SOLVER}"
