#!/bin/bash
# GNR-AP K3 (mamba2_selective_state_update_cpu) SNC-3 mitigation benchmark
# Tests: (1) 128c default baseline, (2) 128c --interleave=0,1,2, (3) 128c parallel first-touch,
#        (4) 1-SNC 42c local --membind=0, (5) 3x concurrent SNC-3 DP (all 3 chiplets on 1 socket).
#SBATCH --partition=gnrap
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:25:00
#SBATCH --job-name=nem3_k3_gnr_mit
#SBATCH --output=/scratch/bkaul/nem3_k3_gnr_mit_%j.log
set -euo pipefail

source /scratch/$USER/venvs/sglang-cpu/bin/activate
WT=/data/nfs_home/bkaul/nemotron-cascade3-pilot
RDIR=$WT/plugin/validate/nemotron_cascade3/results
SCRIPT=$WT/plugin/validate/nemotron_cascade3/bench_k3_gnr_mitigation.py
export PYTHONPATH=$WT/plugin
export TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_nem3_k3_${SLURM_JOB_ID}
mkdir -p "$TORCH_EXTENSIONS_DIR" "$RDIR"
cd "$WT"
J=${SLURM_JOB_ID}

echo "=== Host: $(hostname) | Job: $J ==="
lscpu | grep -E "Model name|Socket|NUMA"

echo "=== 1. Baseline: 128c default (single-thread NUMA-0 alloc) ==="
OMP_NUM_THREADS=128 OMP_PROC_BIND=close OMP_PLACES=cores \
  numactl --physcpubind=0-127 \
  python -u "$SCRIPT" --mode sock1_128c_default --out "$RDIR/k3_gnr_${J}_128c_default.json"

echo "=== 2. Mitigation A: 128c --interleave=0,1,2 ==="
OMP_NUM_THREADS=128 OMP_PROC_BIND=close OMP_PLACES=cores \
  numactl --physcpubind=0-127 --interleave=0,1,2 \
  python -u "$SCRIPT" --mode sock1_128c_interleave --out "$RDIR/k3_gnr_${J}_128c_interleave.json"

echo "=== 3. Mitigation B: 128c parallel OpenMP first-touch (zero cross-SNC traffic) ==="
OMP_NUM_THREADS=128 OMP_PROC_BIND=close OMP_PLACES=cores \
  numactl --physcpubind=0-127 \
  python -u "$SCRIPT" --mode sock1_128c_firsttouch --firsttouch --out "$RDIR/k3_gnr_${J}_128c_firsttouch.json"

echo "=== 4. Mitigation C: 1-SNC local (42c, --membind=0) ==="
OMP_NUM_THREADS=42 OMP_PROC_BIND=close OMP_PLACES=cores \
  numactl --physcpubind=0-41 --membind=0 \
  python -u "$SCRIPT" --mode snc1_42c_local --out "$RDIR/k3_gnr_${J}_snc1_42c.json"

echo "=== 5. Mitigation D: 3x concurrent SNC-3 DP on 1 socket (3x42c, --membind=0,1,2) ==="
OMP_NUM_THREADS=42 OMP_PROC_BIND=close OMP_PLACES=cores \
  numactl --physcpubind=0-41 --membind=0 \
  python -u "$SCRIPT" --mode snc3dp_dom0 --out "$RDIR/k3_gnr_${J}_snc3dp_dom0.json" &
P0=$!
OMP_NUM_THREADS=42 OMP_PROC_BIND=close OMP_PLACES=cores \
  numactl --physcpubind=42-83 --membind=1 \
  python -u "$SCRIPT" --mode snc3dp_dom1 --out "$RDIR/k3_gnr_${J}_snc3dp_dom1.json" &
P1=$!
OMP_NUM_THREADS=42 OMP_PROC_BIND=close OMP_PLACES=cores \
  numactl --physcpubind=85-126 --membind=2 \
  python -u "$SCRIPT" --mode snc3dp_dom2 --out "$RDIR/k3_gnr_${J}_snc3dp_dom2.json" &
P2=$!
wait $P0 $P1 $P2

echo "[DONE] K3 GNR-AP mitigation benchmark complete (job $J)"
