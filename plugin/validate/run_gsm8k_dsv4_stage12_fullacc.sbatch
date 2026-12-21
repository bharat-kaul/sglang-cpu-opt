#!/bin/bash
#SBATCH --partition=emr
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --job-name=dsv4_s12_gsm8k
#SBATCH --output=/scratch/bkaul/dsv4_s12_gsm8k_%A_%a.log
# Same-build full 1,311-question GSM8K accuracy signoff for DSv4 Stage 1+2 (exact perf config:
# 32t warm pool, DSA_CKERNEL=1, CK_ELEMENTWISE=1, CK_MHC_GLUE=1, MOE_SINGLE_REGION=1,
# MXFP4_CLAMP=1, SHARED_CLAMP=1, CHUNK_ACCUM=1, CK_STRICT=1).
set -euo pipefail
source /scratch/$USER/venvs/sglang-cpu/bin/activate
WT=/data/nfs_home/bkaul/dsv4-stage12-opt
NODE=$(hostname -s)
TAG=${DSV4_GSM8K_TAG:-s12_fullacc}
NSHARDS=${DSV4_GSM8K_NSHARDS:-8}
SHARD=${SLURM_ARRAY_TASK_ID}

export SGLANG_USE_CPU_ENGINE=1
export SGLANG_EXTERNAL_MODEL_PACKAGE=intel_cpu_models
export PYTHONPATH=$WT/plugin
export TORCH_EXTENSIONS_DIR="/tmp/dsv4_s12_gsm8k_ext_${USER}_${SLURM_JOB_ID}_${SHARD}"
export MAX_JOBS=4
mkdir -p "$TORCH_EXTENSIONS_DIR"
trap 'rm -rf "$TORCH_EXTENSIONS_DIR"' EXIT
export INTEL_CPU_GLM5_CKERNEL=0

# Stagger shard startup across 8 shards to avoid stampeding shared NFS on the 137 GB checkpoint
sleep $(( SHARD * 15 ))

export INTEL_CPU_DSV4_DSA_CPU=1
export INTEL_CPU_DSV4_MXFP4_MOE=1
export INTEL_CPU_DSV4_DSA_CKERNEL=1
export INTEL_CPU_DSV4_CK_STRICT=1
export INTEL_CPU_DSV4_CK_ELEMENTWISE=1
export INTEL_CPU_DSV4_CK_MHC_GLUE=1
export INTEL_CPU_DSV4_MHC_FULL_FUSE=${INTEL_CPU_DSV4_MHC_FULL_FUSE:-1}
export INTEL_CPU_DSV4_SPARSE_BF16_AMX=${INTEL_CPU_DSV4_SPARSE_BF16_AMX:-1}
export INTEL_CPU_DSV4_MOE_SINGLE_REGION=1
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
export CONTEXT_LEN=4096 MAX_TOTAL_TOKENS=131072 SWA_RATIO=0.5

OUT_DIR="/scratch/bkaul/dsv4_s12_gsm8k_${TAG}"
mkdir -p "$OUT_DIR"
export INTEL_CPU_DSV4_PROV_OUT="$OUT_DIR/prov_shard_${SHARD}.json"

echo "=== GSM8K STAGE12 TAG=$TAG SHARD=$SHARD/$NSHARDS NODE=$NODE SHA=$(git -C $WT rev-parse --short HEAD) ==="
cd "$WT/plugin/validate"
numactl --physcpubind=0-31 --membind=0 \
  python3 -u task_gsm8k_chunked.py \
    --model /scratch/bkaul/models/DeepSeek-V4-Flash \
    --data /scratch/bkaul/gsm8k_test.jsonl \
    --num-questions 1319 --num-shards "$NSHARDS" --shard-index "$SHARD" \
    --chunk-size 32 --num-shots 8 --max-new-tokens 256 \
    --watchdog-timeout 6000 --chunked-prefill-size 512 \
    --out "$OUT_DIR/shard_${SHARD}.json" \
    --gens-out "$OUT_DIR/gens_${SHARD}.json" \
    --gens-schema-v2
echo "[done] stage12 gsm8k shard $SHARD"
