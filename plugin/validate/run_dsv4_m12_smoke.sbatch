#!/bin/bash
#SBATCH --partition=emr
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=00:08:00
#SBATCH --job-name=dsv4_m12_smoke
#SBATCH --output=/scratch/bkaul/dsv4_m12_smoke_%j.log
set -euo pipefail

source /scratch/$USER/venvs/sglang-cpu/bin/activate
WT=/data/nfs_home/bkaul/dsv4-stage12-opt
export TORCH_EXTENSIONS_DIR="/tmp/dsv4_m12_smoke_${USER}_${SLURM_JOB_ID}"
mkdir -p "$TORCH_EXTENSIONS_DIR"
trap 'rm -rf "$TORCH_EXTENSIONS_DIR"' EXIT
source "$WT/plugin/intel_cpu_models/dsv4_cpu_preset.sh" tp1

echo "=== SMOKE GATE NODE=$(hostname -s) JOB=$SLURM_JOB_ID SPIN=$GOMP_SPINCOUNT ==="
numactl --physcpubind=0-31 --membind=0 python3 -u -c '
import json, time, sglang as sgl
eng = sgl.Engine(
    model_path="/scratch/bkaul/models/DeepSeek-V4-Flash",
    device="cpu", tp_size=1, dtype="bfloat16", load_format="dummy",
    json_model_override_args=json.dumps({"num_hidden_layers": 2}),
    disable_overlap_schedule=True, trust_remote_code=True,
    mem_fraction_static=0.25, log_level="warning", disable_radix_cache=True,
)
t1 = time.perf_counter()
eng.generate(input_ids=[[100 + i for i in range(128)]], sampling_params={"max_new_tokens": 2, "temperature": 0.0})
dt1 = time.perf_counter() - t1
print(f"SMOKE_RUN1_COLD={dt1:.2f}s", flush=True)
t2 = time.perf_counter()
eng.generate(input_ids=[[200 + i for i in range(128)]], sampling_params={"max_new_tokens": 8, "temperature": 0.0})
dt2 = time.perf_counter() - t2
print(f"SMOKE_RUN2_WARM={dt2:.2f}s", flush=True)
eng.shutdown()
assert dt2 < 1.0, f"FAIL: 2L warm forward stalled ({dt2:.2f}s >= 1.0s)!"
print("SMOKE_GATE_PASS", flush=True)
'
