#!/bin/bash
# GNR-AP (Xeon 6980P, 128c/sock, 6 SNC-3 domains) combined GLM-5.3-Flash BF16 + AMX-INT8 standalone + 6-SNC EP6 INT8 E2E.
#SBATCH --partition=gnrap
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --job-name=glm5_gnr_b16i8
#SBATCH --output=/scratch/bkaul/glm5_gnr_b16i8_%j.log
set -euo pipefail

source /scratch/$USER/venvs/sglang-cpu/bin/activate
WT=/data/nfs_home/bkaul/glm5-bf16-int8-roofline
RDIR=$WT/plugin/validate/results
EXTRA_PY=/data/nfs_home/bkaul/glm5-campaign-20261115/reference-probes/gsm8k-paired-406015-v1:/data/nfs_home/bkaul/glm5-campaign-20261115/reference-probes/integration-decode-412471/plugin
export PYTHONPATH=$WT/plugin:$WT/plugin/validate:$EXTRA_PY:/data/nfs_home/bkaul/sglang/python
mkdir -p "$RDIR"
cd "$WT"

echo "=== Host: $(hostname) | Job: ${SLURM_JOB_ID} ==="
lscpu | grep -E "Model name|Socket|NUMA"

SO_PATH="$(python -c 'from intel_cpu_models import _glm5_ckernels as g; print(g.build_or_get_so())')"
export INTEL_CPU_GLM5_SO="$SO_PATH"
echo "Unified .so: $SO_PATH"

echo "=== PART 1A: GNR-AP 3x Concurrent 1-SNC3 40c Replicas (OMP_WAIT_POLICY=ACTIVE) ==="
for r in 0 1 2; do
  case $r in
    0) CPUS="0-39" ;;
    1) CPUS="42-81" ;;
    2) CPUS="85-124" ;;
  esac
  OMP_NUM_THREADS=40 MKL_NUM_THREADS=40 OMP_PROC_BIND=close OMP_PLACES=cores \
    OMP_WAIT_POLICY=ACTIVE GOMP_SPINCOUNT=300000 \
    GLM5_OP_OUT="$RDIR/glm5_bf16_int8_gnr_snc40c_r${r}_active.json" \
    numactl --physcpubind="$CPUS" --membind=$r \
    python -u "$WT/plugin/validate/bench_glm5_bf16_int8_standalone.py" > "/scratch/bkaul/glm5_gnr_act_${SLURM_JOB_ID}_r${r}.log" 2>&1 &
done
wait
cat "/scratch/bkaul/glm5_gnr_act_${SLURM_JOB_ID}_r0.log"

echo "=== PART 1B: GNR-AP 1-Socket 96c Interleaved (OMP_WAIT_POLICY=ACTIVE) ==="
OMP_NUM_THREADS=96 MKL_NUM_THREADS=96 OMP_PROC_BIND=close OMP_PLACES=cores \
  OMP_WAIT_POLICY=ACTIVE GOMP_SPINCOUNT=300000 \
  GLM5_OP_OUT="$RDIR/glm5_bf16_int8_gnr_96c_active.json" \
  numactl --physcpubind=0-31,42-73,85-116 --interleave=0,1,2 \
  python -u "$WT/plugin/validate/bench_glm5_bf16_int8_standalone.py"

echo "=== PART 2: GNR-AP 6-SNC EP6 + W8A8 AMX-INT8 E2E (B=1,8,32,64 + Q256 Parity) ==="
SHM_FILE="/dev/shm/glm5_ep6_int8_${SLURM_JOB_ID}.bin"
trap 'rm -f "$SHM_FILE"' EXIT
rm -f "$SHM_FILE"
python -c "import os; fd=os.open('$SHM_FILE', os.O_CREAT|os.O_TRUNC|os.O_RDWR, 0o600); os.ftruncate(fd, 33*1024*1024); os.close(fd)"

SO_PATH="$(python -c 'from intel_cpu_models import _glm5_ckernels as g; print(g.build_or_get_so())')"
export INTEL_CPU_GLM5_SO="$SO_PATH"
export INTEL_CPU_GLM5_CKERNEL=1 INTEL_CPU_GLM5_CK_STRICT=1
export GLM_TP2_SHM="$SHM_FILE" GLM_TP_SIZE=6 GLM_MOE_INT8_G128=1 GLM_MOE_ADAPTIVE=1
export GLM_BSWEEP="1,8,32,64"
export GLM_BSWEEP_OUT="$RDIR/glm5_e2e_gnr_ep6_int8.json"
export OMP_NUM_THREADS=24 MKL_NUM_THREADS=24 OMP_PROC_BIND=close OMP_PLACES=cores
export OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0 GOMP_SPINCOUNT=3000

CPU_RANGES=("0-23" "42-65" "85-108" "128-151" "170-193" "213-236")
PIDS=()
for r in 0 1 2 3 4 5; do
  GLM_TP2_RANK=$r numactl --physcpubind="${CPU_RANGES[$r]}" --membind=$r \
    python -Bu "$WT/plugin/validate/glm5_ep6_runner.py" > "/scratch/bkaul/glm5_ep6_int8_${SLURM_JOB_ID}_r${r}.log" 2>&1 &
  PIDS+=($!)
done
RC=0
for p in "${PIDS[@]}"; do
  wait "$p" || RC=$?
done
cat "/scratch/bkaul/glm5_ep6_int8_${SLURM_JOB_ID}_r0.log"
test "$RC" -eq 0

echo "[DONE] GNR-AP GLM-5.3 BF16 + INT8 standalone & EP6 INT8 E2E complete (job ${SLURM_JOB_ID})"
