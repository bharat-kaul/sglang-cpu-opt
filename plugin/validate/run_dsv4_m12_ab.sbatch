#!/bin/bash
#SBATCH --partition=emr
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:30:00
#SBATCH --array=0-2
#SBATCH --job-name=dsv4_m12_ab
#SBATCH --output=/scratch/bkaul/dsv4_m12_ab_%A_%a.log
set -euo pipefail

source /scratch/$USER/venvs/sglang-cpu/bin/activate
WT=/data/nfs_home/bkaul/dsv4-stage12-opt
CKPT=/scratch/bkaul/models/DeepSeek-V4-Flash
RDIR=$WT/plugin/validate/results/stage12_m12
mkdir -p "$RDIR"
NODE=$(hostname -s)
TASK=${SLURM_ARRAY_TASK_ID:-0}
JOB=${SLURM_JOB_ID:-local}

export TORCH_EXTENSIONS_DIR="/tmp/dsv4_m12_ext_${USER}_${JOB}_${TASK}"
mkdir -p "$TORCH_EXTENSIONS_DIR"
trap 'rm -rf "$TORCH_EXTENSIONS_DIR"' EXIT
source "$WT/plugin/intel_cpu_models/dsv4_cpu_preset.sh" tp1

run_arm() {
  local arm=$1
  (
    export INTEL_CPU_DSV4_PROV_OUT="$RDIR/prov_${JOB}_${TASK}_${arm}.json"
    rm -f "$INTEL_CPU_DSV4_PROV_OUT"
    if [ "$arm" = "stage12_prev" ]; then
      export INTEL_CPU_DSV4_MHC_FULL_FUSE=0
      export INTEL_CPU_DSV4_SPARSE_BF16_AMX=0
    else
      export INTEL_CPU_DSV4_MHC_FULL_FUSE=1
      export INTEL_CPU_DSV4_SPARSE_BF16_AMX=1
    fi
    echo "=== NODE=$NODE TASK=$TASK ARM=$arm SPIN=$GOMP_SPINCOUNT ==="
    numactl --physcpubind=0-31 --membind=0 \
      python3 -u "$WT/plugin/validate/bench_dsv4_stage12.py" \
        --model "$CKPT" --arm "$arm" --tp 1 --reps 3 \
        --workloads "1:128:16,32:128:8,1:1024:8" \
        --out "$RDIR/ab_${JOB}_${TASK}_${NODE}_${arm}.json"
  )
}

if [ $((TASK % 2)) -eq 0 ]; then
  run_arm stage12_prev; run_arm stage12_m12
else
  run_arm stage12_m12; run_arm stage12_prev
fi
