#!/bin/bash
#SBATCH --partition=emr
#SBATCH --constraint=ddr5600
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=00:25:00
#SBATCH --job-name=nem3_cpu_bringup
#SBATCH --output=/scratch/bkaul/nem3_cpu_bringup_%j.log
set -euo pipefail

export PYTHONPATH="/data/nfs_home/bkaul/nemotron-cascade3-pilot/plugin:${PYTHONPATH:-}"
export SGLANG_EXTERNAL_MODEL_PACKAGE=intel_cpu_models
export SGLANG_USE_CPU_ENGINE=1
unset OMP_PROC_BIND OMP_PLACES KMP_BLOCKTIME
export SGLANG_CPU_OMP_THREADS_BIND=0-31
export OMP_NUM_THREADS=32
export OMP_WAIT_POLICY=active
export GOMP_SPINCOUNT=1000000
export NEM3_EXT_DIR="/tmp/nem3_ext_${SLURM_JOB_ID}"
export NEM3_DISPATCH_AUDIT=1
export NEM3_DISPATCH_AUDIT_OUT="/data/nfs_home/bkaul/nemotron-cascade3-pilot/plugin/validate/nemotron_cascade3/results/dispatch_audit_${SLURM_JOB_ID}.json"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Run full real-weight greedy parity check against the H200 GPU oracle (job 438050)
# plus S=1024 B=1 & B=32 E2E throughput on 1 NUMA domain (32 worker cores + 2 OS/sched cores)
numactl --physcpubind=0-33 --membind=0 \
  /scratch/bkaul/venvs/sglang-cpu/bin/python -u \
  /data/nfs_home/bkaul/nemotron-cascade3-pilot/plugin/validate/nemotron_cascade3/cpu_e2e_parity_and_bench.py \
  --model /scratch/bkaul/models/Nemotron-Labs-Cascade-3-30B-A3B \
  --gpu-oracle /data/nfs_home/bkaul/nemotron-cascade3-pilot/plugin/validate/nemotron_cascade3/results/gpu_oracle_greedy_438050.json \
  --bench-b1 --bench-b32 \
  --out "/data/nfs_home/bkaul/nemotron-cascade3-pilot/plugin/validate/nemotron_cascade3/results/cpu_bringup_${SLURM_JOB_ID}.json"
