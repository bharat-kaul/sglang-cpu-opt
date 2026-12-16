#!/bin/bash
#SBATCH --partition=gnrap
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --job-name=dsv4_s12_gnr
#SBATCH --output=/scratch/bkaul/dsv4_s12_gnr_%j.log
set -euo pipefail

source /scratch/$USER/venvs/sglang-cpu/bin/activate
WT=/data/nfs_home/bkaul/dsv4-stage12-opt
CKPT=/scratch/bkaul/models/DeepSeek-V4-Flash
RDIR=$WT/plugin/validate/results/stage12_gnr
mkdir -p "$RDIR"
NODE=$(hostname -s)
JOB=${SLURM_JOB_ID:-local}

# Auto-discover first 32 CPUs of NUMA 0 and NUMA 1 on GNR (never guess topology).
read -r NUMA0_32 NUMA1_32 < <(python3 - <<'PY'
import subprocess
out = subprocess.check_output(["numactl", "--hardware"], text=True)
nodes = {}
for line in out.splitlines():
    if "cpus:" in line and line.startswith("node "):
        parts = line.split()
        nid = int(parts[1])
        cpus = [int(x) for x in parts[3:]]
        nodes[nid] = cpus
def fmt(lst):
    s = lst[:32]
    return f"{s[0]}-{s[-1]}" if s == list(range(s[0], s[-1]+1)) else ",".join(map(str, s))
print(fmt(nodes[0]), fmt(nodes[1]))
PY
)
echo "=== GNR NODE=$NODE JOB=$JOB NUMA0_32=$NUMA0_32 NUMA1_32=$NUMA1_32 ==="
numactl --hardware | head -n 16

export TORCH_EXTENSIONS_DIR=/scratch/$USER/torch_ext_dsv4_s12_${NODE}
source "$WT/plugin/intel_cpu_models/dsv4_cpu_preset.sh" tp1
export SGLANG_CPU_OMP_THREADS_BIND="$NUMA0_32"

# 1) Paired TP1 base
(
  export INTEL_CPU_DSV4_PROV_OUT="$RDIR/prov_${JOB}_gnr_base.json"
  rm -f "$INTEL_CPU_DSV4_PROV_OUT"
  export INTEL_CPU_DSV4_SPARSE_SCALAR=1
  export INTEL_CPU_DSV4_CK_ELEMENTWISE=0
  export INTEL_CPU_DSV4_CK_MHC_GLUE=0
  export INTEL_CPU_DSV4_MOE_SINGLE_REGION=0
  echo "=== ARM: gnr_base (TP1 32t NUMA0) ==="
  numactl --physcpubind="$NUMA0_32" --membind=0 \
    python3 -u "$WT/plugin/validate/bench_dsv4_stage12.py" \
      --model "$CKPT" --arm "gnr_base" --tp 1 --reps 3 --mem-fraction 0.15 \
      --workloads "1:128:16,32:128:8,1:1024:8" \
      --out "$RDIR/gnr_${JOB}_${NODE}_base.json"
)

# 2) Paired TP1 stage12
(
  export INTEL_CPU_DSV4_PROV_OUT="$RDIR/prov_${JOB}_gnr_stage12.json"
  rm -f "$INTEL_CPU_DSV4_PROV_OUT"
  unset INTEL_CPU_DSV4_SPARSE_SCALAR || true
  export INTEL_CPU_DSV4_CK_ELEMENTWISE=1
  export INTEL_CPU_DSV4_CK_MHC_GLUE=1
  export INTEL_CPU_DSV4_MOE_SINGLE_REGION=1
  echo "=== ARM: gnr_stage12 (TP1 32t NUMA0) ==="
  numactl --physcpubind="$NUMA0_32" --membind=0 \
    python3 -u "$WT/plugin/validate/bench_dsv4_stage12.py" \
      --model "$CKPT" --arm "gnr_stage12" --tp 1 --reps 3 --mem-fraction 0.15 \
      --workloads "1:128:16,32:128:8,1:1024:8" \
      --out "$RDIR/gnr_${JOB}_${NODE}_stage12.json"
)

# 3) TP2 stage12 across NUMA0 + NUMA1 (64c local DRAM)
(
  export INTEL_CPU_DSV4_PROV_OUT="$RDIR/prov_${JOB}_gnr_stage12_tp2.json"
  rm -f "$INTEL_CPU_DSV4_PROV_OUT"
  unset INTEL_CPU_DSV4_SPARSE_SCALAR || true
  export INTEL_CPU_DSV4_CK_ELEMENTWISE=1
  export INTEL_CPU_DSV4_CK_MHC_GLUE=1
  export INTEL_CPU_DSV4_MOE_SINGLE_REGION=1
  export SGLANG_CPU_OMP_THREADS_BIND="${NUMA0_32}|${NUMA1_32}"
  echo "=== ARM: gnr_stage12_tp2 (TP2 64c NUMA0|NUMA1) ==="
  python3 -u "$WT/plugin/validate/bench_dsv4_stage12.py" \
    --model "$CKPT" --arm "gnr_stage12_tp2" --tp 2 --reps 3 --mem-fraction 0.25 \
    --workloads "1:128:16,32:128:8,64:128:8,1:1024:8" \
    --out "$RDIR/gnr_${JOB}_${NODE}_stage12_tp2.json"
)
echo "GNR_STAGE12_DONE"
