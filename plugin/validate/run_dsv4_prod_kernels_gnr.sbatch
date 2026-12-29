#!/bin/bash
#SBATCH --partition=gnrap
#SBATCH --nodelist=pcl-gnrap01
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:35:00
#SBATCH --job-name=dsv4_kprod_gnr
#SBATCH --output=/scratch/bkaul/dsv4_kprod_gnr_%j.log
set -euo pipefail

source /scratch/$USER/venvs/sglang-cpu/bin/activate
WT=/data/nfs_home/bkaul/dsv4-stage12-opt
RDIR=$WT/plugin/validate/results/prod_kernels
mkdir -p "$RDIR"
JOB=${SLURM_JOB_ID:-local}

export PYTHONPATH=$WT/plugin
export TORCH_EXTENSIONS_DIR="/tmp/dsv4_kprod_gnr_${USER}_${JOB}"
SHM="/dev/shm/dsv4_kprod_gnr_${USER}_${JOB}"
mkdir -p "$TORCH_EXTENSIONS_DIR"
trap 'rm -rf "$TORCH_EXTENSIONS_DIR" "$SHM"*' EXIT
export OMP_WAIT_POLICY=active
export GOMP_SPINCOUNT=1000000
export INTEL_CPU_DSV4_MOE_SINGLE_REGION=1
export INTEL_CPU_DSV4_MXFP4_CLAMP=1
export INTEL_CPU_DSV4_SHARED_CLAMP=1

echo "=== DSv4 Prod Kernels GNR-AP 1-socket (3 concurrent SNC-local replicas) NODE=$(hostname -s) JOB=$JOB ==="
declare -a NUMA_CPUS
for n in 0 1 2; do
  NUMA_CPUS[$n]=$(cat "/sys/devices/system/node/node${n}/cpulist")
  echo "NUMA $n cpulist: ${NUMA_CPUS[$n]}"
done

pick_cpus() {
  local cpulist=$1
  local nthreads=$2
  python3 -c "
s = '$cpulist'
cpus = []
for part in s.split(','):
    if '-' in part:
        a, b = map(int, part.split('-'))
        cpus.extend(range(a, b + 1))
    else:
        cpus.append(int(part))
sel = cpus[:$nthreads]
print(f'{sel[0]}-{sel[-1]}' if sel == list(range(sel[0], sel[-1]+1)) else ','.join(map(str, sel)))
"
}

# Pre-build all C++ extensions once before launching 3 concurrent SNC replicas
python3 -u -c "
from intel_cpu_models import _dsv4_moe_clamp, _dsv4_shared_clamp, _dsv4_shm_ep, _dsa_ckernels as ck
_dsv4_moe_clamp.load(); _dsv4_shared_clamp.load(); _dsv4_shm_ep.load()
ck._mod('cp', 'compressor.cpp'); ck._mod('il', 'indexer_logits.cpp'); ck._mod('tk', 'indexer_topk.cpp')
ck._mod('ew', 'dsv4_elementwise.cpp'); ck._mod_amx('sa_amx', 'sparse_attend_bf16_amx.cpp')
print('PREBUILD_OK', flush=True)
"

# Sweep right-sized threads per SNC across 3 concurrent SNC-local replicas (1 socket = NUMA 0,1,2)
for T in 16 24 32 42; do
  SHM_T="${SHM}_${T}t"
  rm -f "$SHM_T"
  echo "--- GNR 1-socket 3 x ${T}t concurrent SNC-local replicas ---"
  pids=()
  for r in 0 1 2; do
    BIND=$(pick_cpus "${NUMA_CPUS[$r]}" "$T")
    OMP_NUM_THREADS=$T OMP_PROC_BIND=close OMP_PLACES=cores \
      numactl --physcpubind="$BIND" --membind="$r" \
      python3 -u "$WT/plugin/validate/bench_dsv4_prod_kernels.py" \
        --platform gnr --threads "$T" --replicas 3 --rank "$r" --shm "$SHM_T" \
        --ms "64,1024" --out "$RDIR/gnr_3x${T}t_${JOB}.json" &
    pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p"; done
done
echo "GNR_PROD_KERNELS_DONE"
