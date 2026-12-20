set -uo pipefail
# =============================================================================
# cluster_image_job.sh -- qjob.py 作业入口（作为 run.sh 上传到作业目录根）
#
# 提交示例（在 platform/scow/tools 下，用干净的 cpp 源码 staging 目录）：
#   python qjob.py img-bench-1 --script ../../../coffin-repo/stage/run.sh \
#       --tree ../../../coffin-repo/stage/coffin:coffin \
#       --gpus 8 -c 96 -t 120 --wait --tail 0
#
# 产物落在作业目录 <job>/bench_out：qwen.png、moss.png、*.time、*.record、
# host_info.txt、summary.txt；作业日志为 <tag>.out / <tag>.err。
# =============================================================================

JOB_DIR="$(cd "$(dirname "$0")" && pwd)"

export WORKDIR="${WORKDIR:-${JOB_DIR}/coffin}"
export QWEN_MODEL="${QWEN_MODEL:-${HOME}/coffin-work/models/Qwen-Image-2.1}"
export MOSS_MODEL="${MOSS_MODEL:-${HOME}/coffin-work/models/MOSS-Image-SFT}"
export OUT_ROOT="${OUT_ROOT:-${JOB_DIR}/bench_out}"
export JOBS="${JOBS:-96}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-${JOBS}}"
export EXTRA_ARGS="${EXTRA_ARGS:--DCOFFIN_NATIVE=ON}"
export PROMPT="${PROMPT:-a red fox in snow}"
export NEGATIVE="${NEGATIVE:-}"
export SIZE="${SIZE:-512x512}"
export STEPS_QWEN="${STEPS_QWEN:-4}"
export STEPS_MOSS="${STEPS_MOSS:-4}"
export SOLVER_MOSS="${SOLVER_MOSS:-multistep2}"
export SEED="${SEED:-7}"

echo "[job] host=$(hostname) job_dir=${JOB_DIR}"
echo "[job] workdir=${WORKDIR} out=${OUT_ROOT} jobs=${JOBS} omp=${OMP_NUM_THREADS}"
echo "[job] qwen_model=${QWEN_MODEL}"
echo "[job] moss_model=${MOSS_MODEL}"

exec bash "${WORKDIR}/cpp/docs/cluster_image_bench.sh"