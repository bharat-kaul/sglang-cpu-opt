#!/bin/bash
#SBATCH --partition=emr
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:30:00
#SBATCH --array=0-2
#SBATCH --job-name=dsv4_s12_ab
#SBATCH --output=/scratch/bkaul/dsv4_s12_ab_%A_%a.log
set -euo pipefail

source /scratch/$USER/venvs/sglang-cpu/bin/activate
WT=/data/nfs_home/bkaul/dsv4-stage12-opt
CKPT=/scratch/bkaul/models/DeepSeek-V4-Flash
RDIR=$WT/plugin/validate/results/stage12
mkdir -p "$RDIR"
NODE=$(hostname -s)
TASK=${SLURM_ARRAY_TASK_ID:-0}
JOB=${SLURM_JOB_ID:-local}

export SGLANG_USE_CPU_ENGINE=1
export SGLANG_EXTERNAL_MODEL_PACKAGE=intel_cpu_models
export PYTHONPATH=$WT/plugin
export TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_dsv4_s12_${NODE}
export INTEL_CPU_DSV4_DSA_CPU=1
export INTEL_CPU_DSV4_MXFP4_MOE=1
export INTEL_CPU_DSV4_DSA_CKERNEL=1
export INTEL_CPU_DSV4_CK_STRICT=1
export INTEL_CPU_DSV4_CHUNK_ACCUM=1
export INTEL_CPU_DSV4_MXFP4_CLAMP=1
export INTEL_CPU_DSV4_SHARED_CLAMP=1
export INTEL_CPU_DSV4_COOP_MHC=0
export INTEL_CPU_DSV4_DECODE_THREADS=32
export INTEL_CPU_DSV4_DECODE_THREADS_STICKY=0
export OMP_WAIT_POLICY=active
export GOMP_SPINCOUNT=1000000
export OMP_NUM_THREADS=32
export SGLANG_CPU_OMP_THREADS_BIND=0-31

run_arm() {
  local arm=$1
  (
    export INTEL_CPU_DSV4_PROV_OUT="$RDIR/prov_${JOB}_${TASK}_${arm}.json"
    rm -f "$INTEL_CPU_DSV4_PROV_OUT"
    if [ "$arm" = "base" ]; then
      export INTEL_CPU_DSV4_SPARSE_SCALAR=1
      export INTEL_CPU_DSV4_CK_ELEMENTWISE=0
      export INTEL_CPU_DSV4_CK_MHC_GLUE=0
      export INTEL_CPU_DSV4_MOE_SINGLE_REGION=0
    elif [ "$arm" = "stage1" ]; then
      unset INTEL_CPU_DSV4_SPARSE_SCALAR || true
      export INTEL_CPU_DSV4_CK_ELEMENTWISE=1
      export INTEL_CPU_DSV4_CK_MHC_GLUE=1
      export INTEL_CPU_DSV4_MOE_SINGLE_REGION=0
    elif [ "$arm" = "stage12" ]; then
      unset INTEL_CPU_DSV4_SPARSE_SCALAR || true
      export INTEL_CPU_DSV4_CK_ELEMENTWISE=1
      export INTEL_CPU_DSV4_CK_MHC_GLUE=1
      export INTEL_CPU_DSV4_MOE_SINGLE_REGION=1
    fi
    echo "=== NODE=$NODE TASK=$TASK ARM=$arm ==="
    numactl --physcpubind=0-31 --membind=0 \
      python3 -u "$WT/plugin/validate/bench_dsv4_stage12.py" \
        --model "$CKPT" --arm "$arm" --tp 1 --reps 3 \
        --workloads "1:128:16,32:128:8,1:1024:8" \
        --out "$RDIR/ab_${JOB}_${TASK}_${NODE}_${arm}.json"
  )
}

# Rotate arm order across the 3 nodes to cancel any thermal/cache-warmth order drift.
if [ "$TASK" -eq 0 ]; then
  run_arm base; run_arm stage1; run_arm stage12
elif [ "$TASK" -eq 1 ]; then
  run_arm stage1; run_arm stage12; run_arm base
else
  run_arm stage12; run_arm base; run_arm stage1
fi
