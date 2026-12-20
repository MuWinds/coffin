set -uo pipefail
# =============================================================================
# cluster_image_bench.sh -- qjob.py 单作业 runner：Qwen-Image / MOSS-Image 真实权重实测
#
# 提交方式（由 qjob.py 走 tar 载荷上传，作业 command 为一行 bash 调用本脚本）：
#   WORKDIR=$HOME/coffin-work/<tag>/coffin \
#   QWEN_MODEL=/data/home/<学号>/models/Qwen-Image-2.1 \
#   MOSS_MODEL=/data/home/<学号>/models/MOSS-Image \
#   PROMPT="a red fox in snow" SIZE=512x512 STEPS_QWEN=4 STEPS_MOSS=20 \
#   SOLVER_MOSS=euler SEED=7 \
#   bash cluster_image_bench.sh
#
# 脚本职责：Release（+ OpenMP，若工具链提供）编译 C++；按顺序跑 Qwen-Image 与
# MOSS-Image；逐阶段记录模型路径/命令、/usr/bin/time -v 的 Elapsed/User/System/
# Maximum resident、输出文件大小/sha256/file，以及主机 CPU/内存快照。单个阶段
# 失败不阻断另一阶段；末尾打印并落盘 summary。
#
# 变量：
#   WORKDIR        必选：随载荷同步下来的源码树（其下含 cpp/）
#   QWEN_MODEL     Qwen-Image checkpoint 根目录；留空跳过 Qwen 阶段
#   MOSS_MODEL     MOSS-Image checkpoint 根目录；留空跳过 MOSS 阶段
#   PROMPT         正向提示词（默认 a red fox in snow）
#   NEGATIVE       负向提示词（留空不传 --negative，单分支）
#   GUIDANCE       CFG 强度；留空保留 CLI 默认（Qwen 1.0 / MOSS 3.0）
#   SIZE           WxH，16 的倍数（默认 512x512）
#   STEPS_QWEN     Qwen 采样步数（默认 4）
#   STEPS_MOSS     MOSS 采样步数（默认 20）
#   SOLVER_MOSS    MOSS 求解器 euler|multistep2（默认 euler）
#   SEED           初始噪声种子（默认 7）
#   OUT_ROOT       产物/日志目录（默认 $WORKDIR/bench_out）
#   BUILD_DIR      C++ 构建目录（默认 $WORKDIR/cpp/build）
#   JOBS           构建并行度（默认 nproc）
#   CMAKE_GENERATOR  显式生成器；缺省探测 Ninja，无 Ninja 回退 Unix Makefiles
#   EXTRA_ARGS     追加到 cmake 配置命令的额外参数（空格分隔）
#   SKIP_BUILD     置 1 跳过配置/构建，直接复用已存在二进制
# =============================================================================

WORKDIR="${WORKDIR:?set WORKDIR to the synced coffin source tree (contains cpp/)}"
QWEN_MODEL="${QWEN_MODEL:-}"
MOSS_MODEL="${MOSS_MODEL:-}"
PROMPT="${PROMPT:-a red fox in snow}"
NEGATIVE="${NEGATIVE:-}"
GUIDANCE="${GUIDANCE:-}"
SIZE="${SIZE:-512x512}"
STEPS_QWEN="${STEPS_QWEN:-4}"
STEPS_MOSS="${STEPS_MOSS:-20}"
SOLVER_MOSS="${SOLVER_MOSS:-euler}"
SEED="${SEED:-7}"
OUT_ROOT="${OUT_ROOT:-${WORKDIR}/bench_out}"
BUILD_DIR="${BUILD_DIR:-${WORKDIR}/cpp/build}"
JOBS="${JOBS:-$(nproc)}"
CMAKE_GENERATOR="${CMAKE_GENERATOR:-}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
SKIP_BUILD="${SKIP_BUILD:-0}"

CPP_DIR="${WORKDIR}/cpp"

mkdir -p "${OUT_ROOT}"

W="${SIZE%%x*}"
H="${SIZE##*x}"

FAILED_STAGES=0

# ---------------------------------------------------------------------------
# 主机快照：CPU / 内存 / 内核，便于事后比对不同节点的实测数据。
# ---------------------------------------------------------------------------
{
  echo "== host snapshot =="
  echo "date_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "nproc=$(nproc)"
  if command -v lscpu >/dev/null 2>&1; then
    lscpu
  else
    echo "lscpu: not available"
  fi
  echo "-- memory --"
  if command -v free >/dev/null 2>&1; then
    free -h
  else
    cat /proc/meminfo
  fi
} | tee "${OUT_ROOT}/host_info.txt"

# ---------------------------------------------------------------------------
# 二进制定位：先 ${BUILD_DIR}/bin（全平台统一输出目录），再构建根（旧布局）。
# ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# 编译一次，两个阶段复用。OpenMP 由 CMake find_package(OpenMP) 按需链接；
# 工具链不带 OpenMP 时不致命，回退纯线程。
# ---------------------------------------------------------------------------
ensure_build() {
  local bin_name="$1"
  local binary gen cmake_extra=()

  binary="$(resolve_binary "${bin_name}" || true)"

  if [[ "${SKIP_BUILD}" == "1" ]]; then
    if [[ -z "${binary}" ]]; then
      echo "ERROR: SKIP_BUILD=1 but binary not found: ${bin_name}" >&2
      return 6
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
      return 4
    fi
    if ! cmake --build "${BUILD_DIR}" -j "${JOBS}"; then
      echo "ERROR: build failed in ${BUILD_DIR}" >&2
      return 5
    fi
    binary="$(resolve_binary "${bin_name}" || true)"
  fi

  if [[ -z "${binary}" ]]; then
    echo "ERROR: built binary not found after build: ${bin_name}" >&2
    return 6
  fi
  BIN_PATH="${binary}"
  return 0
}

# 从 /usr/bin/time -v 日志里取一个字段值（按冒号分隔，取第一条命中）。
time_field() {
  local log="$1" label="$2"
  awk -F': ' -v k="${label}" '$1 ~ k {print $2; exit}' "${log}"
}

# ---------------------------------------------------------------------------
# 单阶段执行：运行 → 解析 time 日志 → 记录产物校验信息 → 写 record 文件。
# 失败只记录状态，不中断后续阶段。
# ---------------------------------------------------------------------------
run_stage() {
  local stage="$1" label="$2" model_dir="$3" steps="$4" solver="$5" bin_name="$6"

  echo ""
  echo "=============================================================="
  echo "[stage] ${stage} (${label})"
  echo "=============================================================="

  if [[ -z "${model_dir}" ]]; then
    echo "[stage] ${stage}: MODEL 为空，跳过"
    echo "stage=${stage}" >> "${OUT_ROOT}/summary.txt"
    echo "status=SKIPPED" >> "${OUT_ROOT}/summary.txt"
    return 0
  fi
  if [[ ! -d "${model_dir}" ]]; then
    echo "[stage] ${stage}: MODEL 目录不存在: ${model_dir}" >&2
    echo "stage=${stage}" >> "${OUT_ROOT}/summary.txt"
    echo "status=FAILED" >> "${OUT_ROOT}/summary.txt"
    FAILED_STAGES=$((FAILED_STAGES + 1))
    return 1
  fi

  local rc=0
  ensure_build "${bin_name}" || rc=$?
  if [[ "${rc}" -ne 0 ]]; then
    echo "[stage] ${stage}: 构建失败 rc=${rc}" >&2
    echo "stage=${stage}" >> "${OUT_ROOT}/summary.txt"
    echo "status=FAILED" >> "${OUT_ROOT}/summary.txt"
    FAILED_STAGES=$((FAILED_STAGES + 1))
    return 1
  fi

  local out="${OUT_ROOT}/${stage}.png"
  local time_log="${OUT_ROOT}/${stage}.time"
  local record="${OUT_ROOT}/${stage}.record"

  local args=(
    -m "${model_dir}"
    --prompt "${PROMPT}"
    --steps "${steps}"
    --seed "${SEED}"
    --out "${out}"
  )
  if [[ "${stage}" == "qwen" ]]; then
    args+=(--size "${W}x${H}")
  else
    args+=(--height "${H}" --width "${W}" --solver "${solver}")
  fi
  if [[ -n "${NEGATIVE}" ]]; then
    args+=(--negative "${NEGATIVE}")
    if [[ -n "${GUIDANCE}" ]]; then
      args+=(--guidance "${GUIDANCE}")
    fi
  fi

  echo "[stage] ${stage} model=${model_dir}"
  echo "[stage] ${stage} command: ${BIN_PATH} ${args[*]}"

  if command -v /usr/bin/time >/dev/null 2>&1; then
    /usr/bin/time -v "${BIN_PATH}" "${args[@]}" 2> "${time_log}" || rc=$?
  else
    "${BIN_PATH}" "${args[@]}" || rc=$?
  fi

  local elapsed user_s system_s maxrss_kb size_bytes sha file_type status
  elapsed=""; user_s=""; system_s=""; maxrss_kb=""; size_bytes=""; sha=""; file_type=""; status="PASS"
  if [[ -s "${time_log}" ]]; then
    elapsed="$(time_field "${time_log}" "Elapsed")"
    user_s="$(time_field "${time_log}" "User time")"
    system_s="$(time_field "${time_log}" "System time")"
    maxrss_kb="$(time_field "${time_log}" "Maximum resident")"
    grep -E "Elapsed|Maximum resident|User time|System time" "${time_log}" || true
  fi

  status="PASS"
  if [[ "${rc}" -ne 0 ]]; then
    status="FAILED"
    FAILED_STAGES=$((FAILED_STAGES + 1))
  elif [[ ! -s "${out}" ]]; then
    status="FAILED: output missing or empty"
    FAILED_STAGES=$((FAILED_STAGES + 1))
  else
    size_bytes="$(stat -c '%s' "${out}" 2>/dev/null || stat -f '%z' "${out}" 2>/dev/null || echo '')"
    sha="$(sha256sum "${out}" 2>/dev/null | awk '{print $1}')"
    file_type="$(file "${out}" 2>/dev/null || echo '')"
  fi

  {
    echo "stage=${stage}"
    echo "label=${label}"
    echo "model=${model_dir}"
    echo "command=${BIN_PATH} ${args[*]}"
    echo "output=${out}"
    echo "output_bytes=${size_bytes:-}"
    echo "sha256=${sha:-}"
    echo "file_type=${file_type:-}"
    echo "elapsed=${elapsed:-}"
    echo "user_s=${user_s:-}"
    echo "system_s=${system_s:-}"
    echo "maxrss_kb=${maxrss_kb:-}"
    echo "status=${status}"
  } > "${record}"

  echo "[record] ${record}"
  echo "stage=${stage}" >> "${OUT_ROOT}/summary.txt"
  echo "status=${status}" >> "${OUT_ROOT}/summary.txt"
  echo "output=${out}" >> "${OUT_ROOT}/summary.txt"
  echo "sha256=${sha:-}" >> "${OUT_ROOT}/summary.txt"
  echo "elapsed=${elapsed:-}" >> "${OUT_ROOT}/summary.txt"
  echo "maxrss_kb=${maxrss_kb:-}" >> "${OUT_ROOT}/summary.txt"

  [[ "${rc}" -eq 0 ]]
}

# ---------------------------------------------------------------------------
# 按顺序跑两个阶段；任一失败不影响另一阶段。
# ---------------------------------------------------------------------------
: > "${OUT_ROOT}/summary.txt"

run_stage qwen "Qwen-Image" "${QWEN_MODEL}" "${STEPS_QWEN}" "euler" coffin-qwenimage
run_stage moss "MOSS-Image" "${MOSS_MODEL}" "${STEPS_MOSS}" "${SOLVER_MOSS}" coffin-mossimage

# ---------------------------------------------------------------------------
# 汇总：stdout 与 summary.txt 各一份。
# ---------------------------------------------------------------------------
echo ""
echo "=============================================================="
echo "[summary] bench 产物目录: ${OUT_ROOT}"
echo "=============================================================="
cat "${OUT_ROOT}/summary.txt"

if [[ "${FAILED_STAGES}" -gt 0 ]]; then
  echo "[summary] ${FAILED_STAGES} stage(s) failed" >&2
  exit 1
fi
echo "[summary] all stages passed"
exit 0
