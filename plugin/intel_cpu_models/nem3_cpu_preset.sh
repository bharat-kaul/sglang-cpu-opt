#!/usr/bin/env bash
# Single clean launch preset for Nemotron-Labs-Cascade-3-30B-A3B CPU (no sglang/ fork).
# Usage:
#   source plugin/intel_cpu_models/nem3_cpu_preset.sh [tp1|tp2]

MODE="${1:-tp1}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLUGIN_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

export SGLANG_USE_CPU_ENGINE=1
export SGLANG_EXTERNAL_MODEL_PACKAGE=intel_cpu_models
export PYTHONPATH="${PLUGIN_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# Native C++/AVX-512/AMX kernels (K1-K5, eager == 0)
export NEM3_CPU_MOE=1
export NEM3_CPU_SSD=1
export NEM3_CPU_SSU=1
export NEM3_CPU_NORM=1
export NEM3_CPU_RELU2=1

# Isolate cross-model hooks
export INTEL_CPU_GLM5_CKERNEL=0
export INTEL_CPU_DSV4_DSA_CPU=0

unset OMP_PROC_BIND OMP_PLACES KMP_BLOCKTIME
export OMP_WAIT_POLICY=active
export GOMP_SPINCOUNT="${GOMP_SPINCOUNT:-1000000}"

if [ "${MODE}" = "tp2" ]; then
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-32}"
  export SGLANG_CPU_OMP_THREADS_BIND="${SGLANG_CPU_OMP_THREADS_BIND:-0-31|64-95}"
  echo "[nem3_cpu_preset] Loaded TP2 dual-socket local-DRAM preset (32t/rank, 64c, bind=${SGLANG_CPU_OMP_THREADS_BIND})"
else
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-32}"
  export SGLANG_CPU_OMP_THREADS_BIND="${SGLANG_CPU_OMP_THREADS_BIND:-0-31}"
  echo "[nem3_cpu_preset] Loaded TP1 single-socket preset (${OMP_NUM_THREADS}t, bind=${SGLANG_CPU_OMP_THREADS_BIND}; run under numactl --physcpubind=0-33 --membind=0)"
fi
