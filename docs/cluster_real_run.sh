set -euo pipefail
# =============================================================================
# C++ 图像模型（Qwen-Image / MOSS-Image）真实大权重集群冒烟脚本
#
# 目标：在 BI-V100 集群（或任意带 g++/cmake 的 Linux 机器）上，用真实 checkpoint
# 跑一次最小分辨率出图，记录模型路径、命令、时延、RSS 峰值与输出校验和。
#
# 用法（在登录节点或作业脚本里）：
#   MODEL_DIR=/data/home/<学号>/models/Qwen-Image-2.1 \
#   PROMPT="a red fox in snow" NEGATIVE="blurry" SIZE=512x512 STEPS=4 \
#   SOLVER=euler SEED=7 OUT=$HOME/coffin-work/qwen_out.png \
#   bash cluster_real_run.sh qwenimage
#
#   MODEL_DIR=/data/home/<学号>/models/MOSS-Image \
#   PROMPT="a cat" NEGATIVE="" SIZE=512x512 STEPS=20 SOLVER=multistep2 \
#   SEED=7 OUT=$HOME/coffin-work/moss_out.png \
#   bash cluster_real_run.sh mossimage
#
# 变量：
#   MODEL_DIR    模型根目录（必须含 transformer/ text_encoder/ vae/，tokenizer.json）
#   PROMPT       正向提示词
#   NEGATIVE     负向提示词（留空则不传 --negative，走单分支）
#   GUIDANCE     CFG 强度；留空时保留 CLI 默认（Qwen 1.0 / MOSS 3.0）
#   SIZE         WxH，16 的倍数
#   STEPS        采样步数
#   SOLVER       euler | multistep2（MOSS 生效；Qwen 走 FlowMatch Euler）
#   SEED         初始噪声种子
#   OUT          输出 PNG 路径（所在目录自动 mkdir -p）
#   BUILD_DIR    C++ 构建目录（默认 $SCRIPT_DIR/../build）
#   JOBS         构建并行度（默认 nproc）
#   CMAKE_GENERATOR  显式指定 cmake 生成器；缺省探测 Ninja，无 Ninja 回退 Unix Makefiles
#   EXTRA_ARGS   追加到 cmake 配置命令的额外参数（空格分隔）
#   SKIP_BUILD   置 1 跳过配置/构建，直接复用已存在的二进制
# =============================================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CPP_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

MODEL_DIR="${MODEL_DIR:?set MODEL_DIR to the real checkpoint root}"
PROMPT="${PROMPT:-a red fox in snow}"
NEGATIVE="${NEGATIVE:-}"
GUIDANCE="${GUIDANCE:-}"
SIZE="${SIZE:-512x512}"
STEPS="${STEPS:-4}"
SOLVER="${SOLVER:-euler}"
SEED="${SEED:-7}"
OUT="${OUT:-${SCRIPT_DIR}/cluster_out.png}"
BUILD_DIR="${BUILD_DIR:-${CPP_DIR}/build}"
JOBS="${JOBS:-$(nproc)}"
CMAKE_GENERATOR="${CMAKE_GENERATOR:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
SKIP_BUILD="${SKIP_BUILD:-0}"

if [[ ! -d "${MODEL_DIR}" ]]; then
  echo "ERROR: MODEL_DIR does not exist: ${MODEL_DIR}" >&2
  exit 2
fi
for sub in transformer text_encoder vae; do
  if [[ ! -d "${MODEL_DIR}/${sub}" ]]; then
    echo "WARN: ${MODEL_DIR}/${sub} missing (some ports tolerate a missing sub-dir)" >&2
  fi
done

# 输出目录自动创建，避免重定向时目录不存在。
mkdir -p "$(dirname "${OUT}")"

W="${SIZE%%x*}"
H="${SIZE##*x}"

# ---- 二进制定位：先 ${BUILD_DIR}/bin（全平台统一输出目录），再构建根（旧布局） ----
resolve_binary() {
  local name="$1"
  local dir cand suffix
  for dir in "${BUILD_DIR}/bin" "${BUILD_DIR}"; do
    for suffix in "" ".exe"; do
      cand="${dir}/${name}${suffix}"
      if [[ -x "${cand}" ]]; then
        echo "${cand}"
        return 0
      fi
    done
  done
  return 1
}

BIN_PATH=""

ensure_build() {
  local bin_name="$1"
  local binary gen cmake_extra=()

  binary="$(resolve_binary "${bin_name}" || true)"

  if [[ "${SKIP_BUILD}" == "1" ]]; then
    if [[ -z "${binary}" ]]; then
      echo "ERROR: SKIP_BUILD=1 but binary not found: ${bin_name}" >&2
      exit 6
    fi
    echo "[build] SKIP_BUILD=1, using ${binary}"
    BIN_PATH="${binary}"
    return 0
  fi

  if [[ -z "${binary}" ]]; then
    echo "[build] configuring in ${BUILD_DIR}"
    if [[ -z "${CMAKE_GENERATOR}" ]]; then
      if command -v ninja >/dev/null 2>&1; then
        gen="Ninja"
      else
        gen="Unix Makefiles"
      fi
    else
      gen="${CMAKE_GENERATOR}"
    fi
    if [[ -n "${EXTRA_ARGS}" ]]; then
      # shellcheck disable=SC2086
      cmake_extra=( ${EXTRA_ARGS} )
    fi
    if ! cmake -S "${CPP_DIR}" -B "${BUILD_DIR}" -G "${gen}" \
        -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++ "${cmake_extra[@]}"; then
      echo "ERROR: cmake configure failed in ${BUILD_DIR}" >&2
      exit 4
    fi
    if ! cmake --build "${BUILD_DIR}" -j "${JOBS}"; then
      echo "ERROR: build failed in ${BUILD_DIR}" >&2
      exit 5
    fi
    binary="$(resolve_binary "${bin_name}" || true)"
  fi

  if [[ -z "${binary}" ]]; then
    echo "ERROR: built binary not found after build: ${bin_name}" >&2
    exit 6
  fi
  BIN_PATH="${binary}"
}

# /usr/bin/time -v 记录 RSS 峰值；没有 time 就退化为直接运行。
run_with_time() {
  local time_log="${OUT}.time"
  if command -v /usr/bin/time >/dev/null 2>&1; then
    /usr/bin/time -v "${BIN_PATH}" "$@" 2> "${time_log}"
    grep -E "Elapsed|Maximum resident|User time|System time" "${time_log}" || true
  else
    "${BIN_PATH}" "$@"
  fi
}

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
    args+=(--negative "${NEGATIVE}")
    if [[ -n "${GUIDANCE}" ]]; then
      args+=(--guidance "${GUIDANCE}")
    else
      args+=(--guidance 3.0)
    fi
  fi
  run_with_time "${args[@]}"
}

run_mossimage() {
  echo "[run] mossimage model=${MODEL_DIR} size=${SIZE} steps=${STEPS} solver=${SOLVER}"
  local args=(
    -m "${MODEL_DIR}"
    --prompt "${PROMPT}"
    --height "${H}"
    --width "${W}"
    --steps "${STEPS}"
    --solver "${SOLVER}"
    --seed "${SEED}"
    --out "${OUT}"
  )
  # MOSS CLI 不识别 --size；负向条件按需透传，引导强度仅在显式设置 GUIDANCE 时覆盖默认 3.0。
  if [[ -n "${NEGATIVE}" ]]; then
    args+=(--negative "${NEGATIVE}")
    if [[ -n "${GUIDANCE}" ]]; then
      args+=(--guidance "${GUIDANCE}")
    fi
  fi
  run_with_time "${args[@]}"
}

case "${1:-qwenimage}" in
  qwenimage) ensure_build coffin-qwenimage; run_qwenimage ;;
  mossimage) ensure_build coffin-mossimage; run_mossimage ;;
  *) echo "ERROR: unknown model '${1}' (qwenimage|mossimage)" >&2; exit 2 ;;
esac

# ---- 输出校验：存在性 + 尺寸 + sha256，便于复现比对 ----
if [[ ! -s "${OUT}" ]]; then
  echo "ERROR: output image missing or empty: ${OUT}" >&2
  exit 3
fi
echo "[out] ${OUT}"
sha256sum "${OUT}"
file "${OUT}" 2>/dev/null || true
echo "[done] model=${MODEL_DIR} prompt=${PROMPT} size=${SIZE} steps=${STEPS} solver=${SOLVER}"
