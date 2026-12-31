#!/bin/bash
# Fast EMR 1-socket (64c) GLM-5.3-Flash standalone BF16 + AMX-INT8 kernel sweep (Decode M=1..64 + Prefill M=1024).
#SBATCH --partition=emr
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:45:00
#SBATCH --job-name=glm5_emr_k
#SBATCH --output=/scratch/bkaul/glm5_emr_k_%j.log
set -euo pipefail

source /scratch/$USER/venvs/sglang-cpu/bin/activate
WT=/data/nfs_home/bkaul/glm5-bf16-int8-roofline
RDIR=$WT/plugin/validate/results
export PYTHONPATH=$WT/plugin:$WT/plugin/validate:/data/nfs_home/bkaul/sglang/python
mkdir -p "$RDIR"
cd "$WT"

echo "=== Host: $(hostname) | Job: ${SLURM_JOB_ID} ==="
lscpu | grep -E "Model name|Socket|NUMA"

OMP_NUM_THREADS=64 MKL_NUM_THREADS=64 OMP_PROC_BIND=close OMP_PLACES=cores \
  OMP_WAIT_POLICY=ACTIVE GOMP_SPINCOUNT=300000 \
  GLM5_OP_OUT="$RDIR/glm5_bf16_int8_emr_64c_active_v3.json" \
  numactl --physcpubind=0-63 --membind=0 \
  python -u "$WT/plugin/validate/bench_glm5_bf16_int8_standalone.py"

echo "[DONE] EMR standalone v2 complete (job ${SLURM_JOB_ID})"
