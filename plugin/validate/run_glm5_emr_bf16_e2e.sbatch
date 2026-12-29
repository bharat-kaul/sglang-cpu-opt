#!/bin/bash
# EMR (Xeon 8592+, dual-socket 1007 GiB) Lossless BF16 TP=2 E2E B=1,8,32,64 sweep + Q256 parity.
#SBATCH --partition=emr
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --job-name=glm5_emr_bf16e2e
#SBATCH --output=/scratch/bkaul/glm5_emr_bf16e2e_%j.log
set -euo pipefail

source /scratch/$USER/venvs/sglang-cpu/bin/activate
WT=/data/nfs_home/bkaul/glm5-bf16-int8-roofline
RDIR=$WT/plugin/validate/results
EXTRA_PY=/data/nfs_home/bkaul/glm5-campaign-20261115/reference-probes/gsm8k-paired-406015-v1:/data/nfs_home/bkaul/glm5-campaign-20261115/reference-probes/integration-decode-412471/plugin
mkdir -p "$RDIR" "/tmp/glm5_run_${SLURM_JOB_ID}"
cd "/tmp/glm5_run_${SLURM_JOB_ID}"

echo "=== Host: $(hostname) | Job: ${SLURM_JOB_ID} ==="
GLM5_EXTRA_PYTHONPATH="$EXTRA_PY" \
  GLM_MOE_BF16=1 GLM_MOE_ADAPTIVE=1 \
  GLM_BSWEEP="1,8,32,64" \
  GLM_BSWEEP_OUT="$RDIR/glm5_e2e_emr_bf16_opt.json" \
  GLM5_THREADS_PER_RANK=32 GLM5_SPINCOUNT=3000 \
  bash "$WT/plugin/validate/launch_glm5_cpu.sh" "$WT/plugin/validate/glm5_bsweep_runner.py"

echo "[DONE] EMR GLM-5.3 Lossless BF16 TP=2 E2E complete (job ${SLURM_JOB_ID})"
