#!/bin/bash
# Combined GNR-AP standalone kernel M=1..64 sweep for BOTH DSv4-Flash and GLM-5.3-Flash
# Runs both 1-SNC (42c local --membind=0) and 1-socket (128c --interleave=0,1,2) in ONE node grab.
#SBATCH --partition=gnrap
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --job-name=dsv4_glm5_gnr_k
#SBATCH --output=/scratch/bkaul/dsv4_glm5_gnr_k_%j.log
set -euo pipefail

source /scratch/$USER/venvs/sglang-cpu/bin/activate
WT=/data/nfs_home/bkaul/nemotron-cascade3-pilot
RDIR=$WT/plugin/validate/results
export PYTHONPATH=$WT/plugin
export TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_gnr_standalone_${SLURM_JOB_ID}
mkdir -p "$TORCH_EXTENSIONS_DIR" "$RDIR"
cd "$WT"

echo "=== Host: $(hostname) | Job: ${SLURM_JOB_ID} ==="
lscpu | grep -E "Model name|Socket|NUMA"

echo "=== PART 1A: DSv4 standalone M=1..64 (1-SNC, 42c, --membind=0) ==="
OMP_NUM_THREADS=42 OMP_PROC_BIND=close OMP_PLACES=cores \
  OP_OUT="$RDIR/operating_point_gnr_snc1.json" \
  numactl --physcpubind=0-41 --membind=0 \
  python -u "$WT/plugin/validate/bench_operating_point.py"

echo "=== PART 1B: DSv4 standalone M=1..64 (1-socket, 128c, --interleave=0,1,2) ==="
OMP_NUM_THREADS=128 OMP_PROC_BIND=close OMP_PLACES=cores \
  OP_OUT="$RDIR/operating_point_gnr_sock1.json" \
  numactl --physcpubind=0-127 --interleave=0,1,2 \
  python -u "$WT/plugin/validate/bench_operating_point.py"

echo "=== PART 2A: GLM-5.3 standalone M=1..64 (1-SNC, 42c, --membind=0) ==="
OMP_NUM_THREADS=42 OMP_PROC_BIND=close OMP_PLACES=cores \
  GLM5_OP_OUT="$RDIR/glm5_operating_point_gnr_snc1.json" \
  numactl --physcpubind=0-41 --membind=0 \
  python -u "$WT/plugin/validate/bench_glm5_gnr_standalone.py"

echo "=== PART 2B: GLM-5.3 standalone M=1..64 (1-socket, 128c, --interleave=0,1,2) ==="
OMP_NUM_THREADS=128 OMP_PROC_BIND=close OMP_PLACES=cores \
  GLM5_OP_OUT="$RDIR/glm5_operating_point_gnr_sock1.json" \
  numactl --physcpubind=0-127 --interleave=0,1,2 \
  python -u "$WT/plugin/validate/bench_glm5_gnr_standalone.py"

echo "[DONE] Combined DSv4 + GLM-5.3 GNR-AP standalone sweep complete (job ${SLURM_JOB_ID})"
