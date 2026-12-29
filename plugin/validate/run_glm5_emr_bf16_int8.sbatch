#!/bin/bash
# EMR (Xeon 8592+, 64c/sock) combined GLM-5.3-Flash BF16 + AMX-INT8 standalone + E2E INT8 verification.
#SBATCH --partition=emr
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --job-name=glm5_emr_b16i8
#SBATCH --output=/scratch/bkaul/glm5_emr_b16i8_%j.log
set -euo pipefail

source /scratch/$USER/venvs/sglang-cpu/bin/activate
WT=/data/nfs_home/bkaul/glm5-bf16-int8-roofline
RDIR=$WT/plugin/validate/results
EXTRA_PY=/data/nfs_home/bkaul/glm5-campaign-20261115/reference-probes/gsm8k-paired-406015-v1:/data/nfs_home/bkaul/glm5-campaign-20261115/reference-probes/integration-decode-412471/plugin
export PYTHONPATH=$WT/plugin:$WT/plugin/validate:$EXTRA_PY:/data/nfs_home/bkaul/sglang/python
mkdir -p "$RDIR" "/tmp/glm5_run_${SLURM_JOB_ID}"
cd "/tmp/glm5_run_${SLURM_JOB_ID}"

echo "=== Host: $(hostname) | Job: ${SLURM_JOB_ID} ==="
lscpu | grep -E "Model name|Socket|NUMA"

echo "=== PART 1: EMR 64-core 1-socket Standalone M=1..64 + M=1024 (OMP_WAIT_POLICY=ACTIVE) ==="
OMP_NUM_THREADS=64 MKL_NUM_THREADS=64 OMP_PROC_BIND=close OMP_PLACES=cores \
  OMP_WAIT_POLICY=ACTIVE GOMP_SPINCOUNT=300000 \
  GLM5_OP_OUT="$RDIR/glm5_bf16_int8_emr_64c_active.json" \
  numactl --physcpubind=0-63 --membind=0 \
  python -u "$WT/plugin/validate/bench_glm5_bf16_int8_standalone.py"

echo "=== PART 2: EMR TP=2 Real-Weight 45L E2E W8A8 AMX-INT8 (B=1,8,32,64 + Q256 Parity) ==="
GLM5_EXTRA_PYTHONPATH="$EXTRA_PY" \
  GLM_MOE_INT8_G128=1 GLM_MOE_ADAPTIVE=1 \
  GLM_BSWEEP="1,8,32,64" \
  GLM_BSWEEP_OUT="$RDIR/glm5_e2e_emr_int8_opt.json" \
  GLM5_THREADS_PER_RANK=32 GLM5_SPINCOUNT=3000 \
  bash "$WT/plugin/validate/launch_glm5_cpu.sh" "$WT/plugin/validate/glm5_bsweep_runner.py"

echo "[DONE] EMR GLM-5.3 BF16 + INT8 standalone & E2E complete (job ${SLURM_JOB_ID})"
