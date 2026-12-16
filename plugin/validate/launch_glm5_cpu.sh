#!/bin/bash
# Single clean default-ON launcher for GLM-5.3-Flash dual-socket TP2 on Intel Xeon EMR.
# Eliminates manual multi-flag jungles and scattered external .so dependencies.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON_BIN="${GLM5_PYTHON:-/scratch/bkaul/venvs/sglang-cpu/bin/python}"
SGLANG_PY="${SGLANG_PYTHON_PATH:-/data/nfs_home/bkaul/sglang/python}"
THREADS_PER_RANK="${GLM5_THREADS_PER_RANK:-32}"
SPINCOUNT="${GLM5_SPINCOUNT:-3000}"
SHM_FILE="${GLM_TP2_SHM:-/dev/shm/glm5_tp2_${SLURM_JOB_ID:-$$}.bin}"
PERF_OUT="${GLM5_PERF_OUT:-}"

export OMP_NUM_THREADS="$THREADS_PER_RANK"
export MKL_NUM_THREADS="$THREADS_PER_RANK"
export OPENBLAS_NUM_THREADS="$THREADS_PER_RANK"
export OMP_PLACES=cores
export OMP_PROC_BIND=spread
export OMP_WAIT_POLICY=PASSIVE
export KMP_BLOCKTIME=0
export GOMP_SPINCOUNT="$SPINCOUNT"
export SGLANG_USE_CPU_ENGINE=1
export INTEL_CPU_GLM5_CKERNEL=1
export INTEL_CPU_GLM5_CK_STRICT=1
export PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export GLM_TP2_SHM="$SHM_FILE"

# Pre-build unified glm5_cpu_ops.so once before spawning both ranks
export PYTHONPATH="$REPO_ROOT/plugin:$REPO_ROOT/plugin/validate:${GLM5_EXTRA_PYTHONPATH:-}:$SGLANG_PY"
SO_PATH="$("$PYTHON_BIN" -c 'from intel_cpu_models import _glm5_ckernels as g; print(g.build_or_get_so())')"
export INTEL_CPU_GLM5_SO="$SO_PATH"
echo "[launch_glm5_cpu] unified C++ library: $SO_PATH"

trap 'rm -f "$SHM_FILE"' EXIT
rm -f "$SHM_FILE"
"$PYTHON_BIN" -c 'import os; fd=os.open(os.environ["GLM_TP2_SHM"], os.O_CREAT|os.O_TRUNC|os.O_RDWR, 0o600); os.ftruncate(fd, 9*1024*1024); os.close(fd)'

RUNNER="${1:-$REPO_ROOT/plugin/validate/glm5_tp2_runner.py}"
shift || true

# Auto-detect socket -> NUMA node lists (EMR: 0 / 1; GNR SNC-3: 0,1,2 / 3,4,5).
# When a socket has multiple SNC domains, interleave across all local-socket domains
# so weights stripe across all memory channels instead of saturating only the first SNC.
SOCK0_NODES="${GLM5_SOCK0_NODES:-$(lscpu -p=SOCKET,NODE | grep -v '^#' | awk -F, '$1==0{print $2}' | sort -nu | paste -sd, -)}"
SOCK1_NODES="${GLM5_SOCK1_NODES:-$(lscpu -p=SOCKET,NODE | grep -v '^#' | awk -F, '$1==1{print $2}' | sort -nu | paste -sd, -)}"
SOCK0_NODES="${SOCK0_NODES:-0}"
SOCK1_NODES="${SOCK1_NODES:-1}"
if [[ "$SOCK0_NODES" == *,* ]]; then
  MEM0_ARG="--interleave=$SOCK0_NODES"
  MEM1_ARG="--interleave=$SOCK1_NODES"
else
  MEM0_ARG="-m$SOCK0_NODES"
  MEM1_ARG="-m$SOCK1_NODES"
fi
echo "[launch_glm5_cpu] topology: rank0=(-N$SOCK0_NODES $MEM0_ARG) rank1=(-N$SOCK1_NODES $MEM1_ARG) threads/rank=$THREADS_PER_RANK"

if [[ -n "$PERF_OUT" ]] && command -v perf >/dev/null 2>&1; then
  GLM_TP2_RANK=0 numactl -N"$SOCK0_NODES" "$MEM0_ARG" perf record -F 99 -o "$PERF_OUT.data" -- \
    "$PYTHON_BIN" -Bu "$RUNNER" "$@" > rank0.log 2>&1 &
  p0=$!
else
  GLM_TP2_RANK=0 numactl -N"$SOCK0_NODES" "$MEM0_ARG" "$PYTHON_BIN" -Bu "$RUNNER" "$@" > rank0.log 2>&1 &
  p0=$!
fi

GLM_TP2_RANK=1 numactl -N"$SOCK1_NODES" "$MEM1_ARG" "$PYTHON_BIN" -Bu "$RUNNER" "$@" > rank1.log 2>&1 &
p1=$!

wait "$p0"; rc0=$?
wait "$p1"; rc1=$?
cat rank0.log
if [[ -n "$PERF_OUT" && -f "$PERF_OUT.data" ]]; then
  perf report --stdio --no-children -n --percent-limit 0.5 -i "$PERF_OUT.data" > "$PERF_OUT.txt" 2>&1 || true
fi
test "$rc0" -eq 0 && test "$rc1" -eq 0
