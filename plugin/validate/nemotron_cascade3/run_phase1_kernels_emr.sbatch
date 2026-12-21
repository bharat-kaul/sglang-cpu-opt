#!/bin/bash
#SBATCH --partition=emr
#SBATCH --constraint=ddr5600
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=00:20:00
#SBATCH --job-name=nem3_p1_kernels
#SBATCH --output=/scratch/bkaul/nem3_p1_kernels_%j.log
set -euo pipefail

export OMP_NUM_THREADS=64
export OMP_PROC_BIND=close
export OMP_PLACES=cores
export KMP_BLOCKTIME=1
export NEM3_EXT_DIR="/tmp/nem3_ext_${SLURM_JOB_ID}"

# Pin strictly to NUMA domain 0 (64 physical cores: 0-63) matching TP=1 deployment!
numactl --physcpubind=0-63 --membind=0 \
  /scratch/bkaul/venvs/sglang-cpu/bin/python -u \
  /data/nfs_home/bkaul/nemotron-cascade3-pilot/plugin/kernels/nemotron_cascade3/bench_and_validate.py \
  --out "/data/nfs_home/bkaul/nemotron-cascade3-pilot/plugin/validate/nemotron_cascade3/results/phase1_kernels_${SLURM_JOB_ID}.json"
