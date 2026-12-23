set -u
export PYTHONUNBUFFERED=1
JOB_DIR="$(cd "$(dirname "$0")" && pwd)"
echo "=== HOST ==="
hostname
uname -a
nproc
ixsmi 2>&1 | head -n 25 || true

echo "=== FIND COREX SDK ==="
COREX_ROOT=""
for d in /usr/local/corex /opt/corex /usr/local/corex-3.2.1; do
  if [ -d "$d" ] && [ -f "$d/include/cuda_runtime.h" ]; then
    COREX_ROOT="$d"
    break
  fi
done
if [ -z "$COREX_ROOT" ]; then
  COREX_ROOT="$(dirname "$(dirname "$(find /usr /opt -name cuda_runtime.h 2>/dev/null | head -n 1)")")"
fi
echo "COREX_ROOT=$COREX_ROOT"
ls -la "$COREX_ROOT/bin/clang++" "$COREX_ROOT/lib"*/*cublas* "$COREX_ROOT/lib"*/*cudart* 2>&1 | head -n 20

echo "=== PICK HEALTHY GPU ==="
PY="$(command -v python3 || true)"
for cand in /data/software/Anaconda3/2024.10-1/envs/py310/bin/python /opt/conda/bin/python; do
  if [ -x "$cand" ]; then PY="$cand"; break; fi
done
PICKED=""
for DEV in 0 1 2 3 4 5 6 7; do
  if CUDA_VISIBLE_DEVICES=$DEV timeout --foreground -k 5 5 "$PY" -B -u -c \
      "import torch; a=torch.randn(8,8,dtype=torch.bfloat16,device='cuda'); b=a@a; torch.cuda.synchronize(); raise SystemExit(0 if bool(torch.isfinite(b).all()) else 1)" \
      >/dev/null 2>&1; then
    PICKED=$DEV
    break
  fi
done
echo "PICKED_GPU=${PICKED:-NONE}"
if [ -z "$PICKED" ]; then
  echo "ERROR: no healthy GPU found"
  exit 1
fi
export CUDA_VISIBLE_DEVICES=$PICKED

echo "=== BUILD COFFIN.CPP WITH COREX ==="
BUILD_DIR="$JOB_DIR/build-corex"
rm -rf "$BUILD_DIR"
GEN_ARGS=""
if command -v ninja >/dev/null 2>&1; then
  GEN_ARGS="-G Ninja"
fi
cmake -S "$JOB_DIR/cpp" -B "$BUILD_DIR" $GEN_ARGS \
  -DCMAKE_BUILD_TYPE=Release \
  -DCOFFIN_ENABLE_COREX=ON \
  -DCOREX_ROOT="$COREX_ROOT" \
  -DCOREX_GPU_ARCH=ivcore10 \
  -DCOFFIN_BUILD_TESTS=OFF 2>&1
if [ $? -ne 0 ]; then
  echo "CMAKE_CONFIGURE_FAILED"
  exit 2
fi
cmake --build "$BUILD_DIR" -j "$(nproc)" 2>&1
if [ $? -ne 0 ]; then
  echo "CMAKE_BUILD_FAILED"
  exit 3
fi

export LD_LIBRARY_PATH="$COREX_ROOT/lib64:$COREX_ROOT/lib:${LD_LIBRARY_PATH:-}"
echo "=== LDD ==="
ldd "$BUILD_DIR/bin/coffin-cli" 2>&1 | head -n 30

echo "=== BENCH BACKEND (QWEN3.5-4B SHAPES, WARMUP) ==="
timeout --foreground -k 10 300 "$BUILD_DIR/bin/bench_backend" --qwen35-4b 20 2>&1 || echo "BENCH_EXIT=$?"

echo "=== COFFIN-CLI END-TO-END (STREAM TIMING, RUN 1) ==="
MODEL="$HOME/models/Qwen3.5-4B-int8-nk"
timeout --foreground -k 10 300 "$BUILD_DIR/bin/coffin-cli" \
  -m "$MODEL" --backend corex --stream \
  -p "The capital of France is" -n 64 --max-seq 4096 --no-prefix-cache 2>&1 || echo "CLI_EXIT=$?"

echo "=== COFFIN-CLI LONG DECODE (128 TOK, STREAM) ==="
timeout --foreground -k 10 300 "$BUILD_DIR/bin/coffin-cli" \
  -m "$MODEL" --backend corex --stream \
  -p "Write a concise explanation of how GPU tensor cores work and why memory bandwidth matters for LLM inference." -n 128 --max-seq 4096 --no-prefix-cache 2>&1 || echo "CLI2_EXIT=$?"

echo "=== COFFIN-CLI PER-OP PROFILE (COFFIN_COREX_PROF=1) ==="
COFFIN_COREX_PROF=1 timeout --foreground -k 10 300 "$BUILD_DIR/bin/coffin-cli" \
  -m "$MODEL" --backend corex --stream \
  -p "The capital of France is" -n 32 --max-seq 4096 --no-prefix-cache 2>&1 || echo "PROF_EXIT=$?"

echo "=== COFFIN-CLI PREFILL 512 TOK ==="
P512="$(python3 -c 'print("The quick brown fox jumps over the lazy dog. " * 52)')"
timeout --foreground -k 10 300 "$BUILD_DIR/bin/coffin-cli" \
  -m "$MODEL" --backend corex --stream \
  -p "$P512" -n 32 --max-seq 4096 --no-prefix-cache 2>&1 || echo "P512_EXIT=$?"

echo "=== ALL_DONE ==="
