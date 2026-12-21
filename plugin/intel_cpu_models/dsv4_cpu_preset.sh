#!/usr/bin/env bash
# Single clean launch preset for DeepSeek-V4-Flash CPU (Stage 1 + Stage 2 validated config).
# Eliminates manual multi-flag exports. Usage:
#   source plugin/intel_cpu_models/dsv4_cpu_preset.sh [tp1|tp2]
#
# Verified on EMR (real 43L MXFP4 checkpoint):
#   - 3-node replicated perf: jobs 429141 (TP1 A/B) & 429142 (TP2)
#   - Same-build full 1,311-Q GSM8K: 1,244/1,311 (94.89%, 0 invalid vs. GPU 94.97%), jobs 429394/429395
#   - Strict dispatch provenance: eager == 0 across all 11 hot ops.

MODE="${1:-tp1}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLUGIN_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export SGLANG_USE_CPU_ENGINE=1
export SGLANG_EXTERNAL_MODEL_PACKAGE=intel_cpu_models
export PYTHONPATH="${PLUGIN_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# Native C++/AVX-512/AMX kernels + accuracy-verified clamps (all 11 hot ops, eager == 0)
export INTEL_CPU_DSV4_DSA_CPU=1
export INTEL_CPU_DSV4_MXFP4_MOE=1
export INTEL_CPU_DSV4_DSA_CKERNEL=1
export INTEL_CPU_DSV4_CK_STRICT=1
export INTEL_CPU_DSV4_CK_ELEMENTWISE=1
export INTEL_CPU_DSV4_CK_MHC_GLUE=1
export INTEL_CPU_DSV4_MHC_FULL_FUSE=1
export INTEL_CPU_DSV4_SPARSE_BF16_AMX=1
export INTEL_CPU_DSV4_MOE_SINGLE_REGION=1
export INTEL_CPU_DSV4_CHUNK_ACCUM=1
export INTEL_CPU_DSV4_MXFP4_CLAMP=1
export INTEL_CPU_DSV4_SHARED_CLAMP=1
export INTEL_CPU_DSV4_COOP_MHC=0

# Validated warm OpenMP thread pool (disable GLM5 hooks so plugins never clobber each other)
export INTEL_CPU_GLM5_CKERNEL=0
export OMP_WAIT_POLICY=active
export GOMP_SPINCOUNT="${GOMP_SPINCOUNT:-1000000}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-32}"
export INTEL_CPU_DSV4_DECODE_THREADS="${INTEL_CPU_DSV4_DECODE_THREADS:-32}"
export INTEL_CPU_DSV4_DECODE_THREADS_STICKY=0

if [ "${MODE}" = "tp2" ]; then
  export SGLANG_CPU_OMP_THREADS_BIND="${SGLANG_CPU_OMP_THREADS_BIND:-0-31|64-95}"
  echo "[dsv4_cpu_preset] Loaded TP2 dual-socket local-DRAM preset (32t/rank, 64c, spin=${GOMP_SPINCOUNT}, bind=${SGLANG_CPU_OMP_THREADS_BIND})"
else
  export SGLANG_CPU_OMP_THREADS_BIND="${SGLANG_CPU_OMP_THREADS_BIND:-0-31}"
  echo "[dsv4_cpu_preset] Loaded TP1 single-socket preset (32t, spin=${GOMP_SPINCOUNT}, bind=${SGLANG_CPU_OMP_THREADS_BIND}; run under numactl --physcpubind=0-33 --membind=0)"
fi
