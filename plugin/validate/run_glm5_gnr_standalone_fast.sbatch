#!/bin/bash
# Fast GNR-AP 1-socket GLM-5.3-Flash standalone BF16 + AMX-INT8 kernel sweep (Decode M=1..64 + Prefill M=1024).
# Measures BOTH:
#   (A) 1-socket interleaved (96c on 0-31,42-73,85-116 --interleave=0,1,2 — avoids 128t barrier overhead)
#   (B) 3x concurrent 1-SNC3 local replicas (40c each on SNC 0, 1, 2 = 120c = 1 full socket, zero cross-SNC barriers)
#SBATCH --partition=gnrap
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:45:00
#SBATCH --job-name=glm5_gnr_k
#SBATCH --output=/scratch/bkaul/glm5_gnr_k_%j.log
set -euo pipefail

source /scratch/$USER/venvs/sglang-cpu/bin/activate
WT=/data/nfs_home/bkaul/glm5-bf16-int8-roofline
RDIR=$WT/plugin/validate/results
export PYTHONPATH=$WT/plugin:$WT/plugin/validate:/data/nfs_home/bkaul/sglang/python
mkdir -p "$RDIR"
cd "$WT"

echo "=== Host: $(hostname) | Job: ${SLURM_JOB_ID} ==="
lscpu | grep -E "Model name|Socket|NUMA"

# Pre-build unified .so once before launching concurrent replicas
SO_PATH="$(python -c 'from intel_cpu_models import _glm5_ckernels as g; print(g.build_or_get_so())')"
export INTEL_CPU_GLM5_SO="$SO_PATH"
echo "Unified .so: $SO_PATH"

echo "=== PART A: GNR-AP 1-Socket Interleaved (96c: 32c/SNC across SNC 0,1,2, ACTIVE) ==="
OMP_NUM_THREADS=96 MKL_NUM_THREADS=96 OMP_PROC_BIND=close OMP_PLACES=cores \
  OMP_WAIT_POLICY=ACTIVE GOMP_SPINCOUNT=300000 \
  GLM5_OP_OUT="$RDIR/glm5_bf16_int8_gnr_96c_active_v3.json" \
  numactl --physcpubind=0-31,42-73,85-116 --interleave=0,1,2 \
  python -u "$WT/plugin/validate/bench_glm5_bf16_int8_standalone.py"

echo "=== PART B: GNR-AP 3x Concurrent 1-SNC3 Local Replicas (40c/SNC = 120c = 1 Socket, ACTIVE) ==="
OMP_NUM_THREADS=40 MKL_NUM_THREADS=40 OMP_PROC_BIND=close OMP_PLACES=cores \
  OMP_WAIT_POLICY=ACTIVE GOMP_SPINCOUNT=300000 \
  GLM5_OP_OUT="$RDIR/glm5_bf16_int8_gnr_snc40c_r0_active_v3.json" \
  numactl --physcpubind=0-39 --membind=0 \
  python -u "$WT/plugin/validate/bench_glm5_bf16_int8_standalone.py" > "/scratch/bkaul/glm5_gnr_k_${SLURM_JOB_ID}_r0.log" 2>&1 &
p0=$!

OMP_NUM_THREADS=40 MKL_NUM_THREADS=40 OMP_PROC_BIND=close OMP_PLACES=cores \
  OMP_WAIT_POLICY=ACTIVE GOMP_SPINCOUNT=300000 \
  GLM5_OP_OUT="$RDIR/glm5_bf16_int8_gnr_snc40c_r1_active_v3.json" \
  numactl --physcpubind=42-81 --membind=1 \
  python -u "$WT/plugin/validate/bench_glm5_bf16_int8_standalone.py" > "/scratch/bkaul/glm5_gnr_k_${SLURM_JOB_ID}_r1.log" 2>&1 &
p1=$!

OMP_NUM_THREADS=40 MKL_NUM_THREADS=40 OMP_PROC_BIND=close OMP_PLACES=cores \
  OMP_WAIT_POLICY=ACTIVE GOMP_SPINCOUNT=300000 \
  GLM5_OP_OUT="$RDIR/glm5_bf16_int8_gnr_snc40c_r2_active_v3.json" \
  numactl --physcpubind=85-124 --membind=2 \
  python -u "$WT/plugin/validate/bench_glm5_bf16_int8_standalone.py" > "/scratch/bkaul/glm5_gnr_k_${SLURM_JOB_ID}_r2.log" 2>&1 &
p2=$!

wait "$p0"; rc0=$?
wait "$p1"; rc1=$?
wait "$p2"; rc2=$?
cat "/scratch/bkaul/glm5_gnr_k_${SLURM_JOB_ID}_r0.log"
test "$rc0" -eq 0 && test "$rc1" -eq 0 && test "$rc2" -eq 0

echo "[DONE] GNR-AP standalone v2 (96c interleaved + 3x40c SNC-3 replicas) complete (job ${SLURM_JOB_ID})"
