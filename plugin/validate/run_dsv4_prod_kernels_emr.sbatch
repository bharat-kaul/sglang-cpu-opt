#!/bin/bash
#SBATCH --partition=emr
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:25:00
#SBATCH --job-name=dsv4_kprod_emr
#SBATCH --output=/scratch/bkaul/dsv4_kprod_emr_%j.log
set -euo pipefail

source /scratch/$USER/venvs/sglang-cpu/bin/activate
WT=/data/nfs_home/bkaul/dsv4-stage12-opt
RDIR=$WT/plugin/validate/results/prod_kernels
mkdir -p "$RDIR"
JOB=${SLURM_JOB_ID:-local}

export PYTHONPATH=$WT/plugin
export TORCH_EXTENSIONS_DIR="/tmp/dsv4_kprod_emr_${USER}_${JOB}"
mkdir -p "$TORCH_EXTENSIONS_DIR"
trap 'rm -rf "$TORCH_EXTENSIONS_DIR"' EXIT
export OMP_WAIT_POLICY=active
export GOMP_SPINCOUNT=1000000
export INTEL_CPU_DSV4_MOE_SINGLE_REGION=1
export INTEL_CPU_DSV4_MXFP4_CLAMP=1
export INTEL_CPU_DSV4_SHARED_CLAMP=1

echo "=== DSv4 Prod Kernels EMR 1-socket NODE=$(hostname -s) JOB=$JOB ==="
for T in 32 64; do
  BIND="0-$((T - 1))"
  echo "--- EMR 1-socket ${T}t (bind=$BIND) ---"
  OMP_NUM_THREADS=$T OMP_PROC_BIND=close OMP_PLACES=cores \
    numactl --physcpubind="$BIND" --membind=0 \
    python3 -u "$WT/plugin/validate/bench_dsv4_prod_kernels.py" \
      --platform emr --threads "$T" --replicas 1 --ms "64,1024" \
      --out "$RDIR/emr_1x${T}t_${JOB}.json"
done
echo "EMR_PROD_KERNELS_DONE"
