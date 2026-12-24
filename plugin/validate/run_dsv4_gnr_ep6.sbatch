#!/bin/bash
#SBATCH --partition=gnrap
#SBATCH --nodelist=pcl-gnrap01
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=01:30:00
#SBATCH --job-name=dsv4_gnr_ep6
#SBATCH --output=/scratch/bkaul/dsv4_gnr_ep6_%j.log
set -euo pipefail

source /scratch/$USER/venvs/sglang-cpu/bin/activate
WT=/data/nfs_home/bkaul/dsv4-stage12-opt
CKPT=/scratch/bkaul/models/DeepSeek-V4-Flash
RDIR=$WT/plugin/validate/results/stage12_gnr_ep6
mkdir -p "$RDIR"
JOB=${SLURM_JOB_ID:-local}
NODE=$(hostname -s)

export TORCH_EXTENSIONS_DIR="/tmp/dsv4_gnr_ep6_ext_${USER}_${JOB}"
mkdir -p "$TORCH_EXTENSIONS_DIR"
SHM_FILE="/dev/shm/dsv4_ep6_${USER}_${JOB}"
cleanup() {
  rm -rf "$TORCH_EXTENSIONS_DIR" "$SHM_FILE" "${SHM_FILE}_rep" 2>/dev/null || true
}
trap cleanup EXIT

source "$WT/plugin/intel_cpu_models/dsv4_cpu_preset.sh" tp1
export INTEL_CPU_DSV4_EP_SIZE=6
export INTEL_CPU_DSV4_EP_SHM="$SHM_FILE"
export INTEL_CPU_GLM5_CKERNEL=0
export OMP_WAIT_POLICY=active
export GOMP_SPINCOUNT=1000000

echo "=== DSv4 GNR 6-SNC DP6+EP6 NODE=$NODE JOB=$JOB SHA=$(git -C $WT rev-parse --short HEAD) ==="
lscpu | grep -E "Model name|Socket|NUMA node[0-5]" || true

# Detect exact CPU lists for NUMA nodes 0..5 on pcl-gnrap01
declare -a NUMA_CPUS
for n in 0 1 2 3 4 5; do
  NUMA_CPUS[$n]=$(cat "/sys/devices/system/node/node${n}/cpulist")
  echo "NUMA $n cpulist: ${NUMA_CPUS[$n]}"
done

# Helper: take first T physical CPUs from a NUMA node cpulist (e.g. "0-42,256-298" -> "0-23")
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

# Pre-compile all C++ extensions ONCE on rank 0 + run 6-process EP=6 vs EP=1 parity gate
TDIR="/tmp/dsv4_gnr_ep6_parity_${USER}_${JOB}"
mkdir -p "$TDIR"
python3 -u - "$TDIR" << 'PY'
import sys, torch, sgl_kernel
from intel_cpu_models import _dsv4_moe_clamp, _dsv4_shared_clamp, _dsv4_shm_ep
tdir = sys.argv[1]
mod = _dsv4_moe_clamp.load()
_dsv4_shared_clamp.load()
_dsv4_shm_ep.load()
torch.manual_seed(42)
E, N, K, topk = 256, 2048, 4096, 6
M_per_rank = [3, 5, 1, 4, 2, 6]
M_tot = sum(M_per_rank)
x_all = torch.randn(M_tot, K, dtype=torch.bfloat16) * 0.2
w13_p = torch.ops.sgl_kernel.convert_weight_packed(torch.randint(0, 256, (E, 2 * N, K // 2), dtype=torch.uint8))
w2_p = torch.ops.sgl_kernel.convert_weight_packed(torch.randint(0, 256, (E, K, N // 2), dtype=torch.uint8))
s13_p = torch.ops.sgl_kernel.convert_scale_packed(torch.randint(124, 130, (E, 2 * N, K // 32), dtype=torch.uint8))
s2_p = torch.ops.sgl_kernel.convert_scale_packed(torch.randint(124, 130, (E, K, N // 32), dtype=torch.uint8))
logits = torch.randn(M_tot, E)
topk_w, topk_ids = torch.topk(logits, topk, dim=-1)
topk_w = torch.softmax(topk_w, dim=-1).float()
topk_ids = topk_ids.to(torch.int32)
ref = mod.fused_experts(x_all, w13_p, w2_p, topk_w, topk_ids, False, 4, s13_p, s2_p,
                        None, None, None, None, None, None, 10.0, True, "silu")
torch.save({"x_all": x_all, "topk_w": topk_w, "topk_ids": topk_ids, "ref": ref, "M_per_rank": M_per_rank}, f"{tdir}/common.pt")
for r in range(6):
    e0, e1 = _dsv4_shm_ep.expert_range(E, r, 6)
    torch.save({"e0": e0, "e1": e1, "w13": w13_p[e0:e1].contiguous(), "w2": w2_p[e0:e1].contiguous(),
                "s13": s13_p[e0:e1].contiguous(), "s2": s2_p[e0:e1].contiguous()}, f"{tdir}/r{r}.pt")
print("PREBUILD_AND_REF_OK", flush=True)
PY

rm -f "${SHM_FILE}_parity"
ppids=()
for r in 0 1 2 3 4 5; do
  INTEL_CPU_DSV4_EP_SIZE=6 INTEL_CPU_DSV4_EP_RANK=$r INTEL_CPU_DSV4_EP_SHM="${SHM_FILE}_parity" OMP_NUM_THREADS=4 \
    python3 -u - "$TDIR" "$r" << 'PY' &
import sys, torch, sgl_kernel
from intel_cpu_models import _dsv4_moe_clamp, _dsv4_shm_ep
tdir, rank = sys.argv[1], int(sys.argv[2])
c = torch.load(f"{tdir}/common.pt", weights_only=True)
w = torch.load(f"{tdir}/r{rank}.pt", weights_only=True)
epm = _dsv4_shm_ep.load()
moem = _dsv4_moe_clamp.load()
e0, e1 = w["e0"], w["e1"]
M_per_rank = c["M_per_rank"]
off, mloc = sum(M_per_rank[:rank]), M_per_rank[rank]
xa, ia, wa, my_off, my_m = epm.shm_allgather_moe(
    c["x_all"][off:off+mloc], c["topk_ids"][off:off+mloc], c["topk_w"][off:off+mloc])
lids = torch.where((ia >= e0) & (ia < e1), ia - e0, -1)
part = moem.fused_experts(xa, w["w13"], w["w2"], wa, lids, False, 4, w["s13"], w["s2"],
                          None, None, None, None, None, None, 10.0, True, "silu")
out_dp = epm.shm_reduce_scatter_bf16(part, my_off, my_m)
lids2 = torch.where((c["topk_ids"] >= e0) & (c["topk_ids"] < e1), c["topk_ids"] - e0, -1)
part2 = moem.fused_experts(c["x_all"], w["w13"], w["w2"], c["topk_w"], lids2, False, 4, w["s13"], w["s2"],
                           None, None, None, None, None, None, 10.0, True, "silu")
out_rep = epm.shm_allreduce_bf16(part2)
torch.save({"dp": out_dp, "rep": out_rep}, f"{tdir}/out_{rank}.pt")
PY
  ppids+=($!)
done
for p in "${ppids[@]}"; do wait "$p"; done
python3 -u - "$TDIR" << 'PY'
import sys, torch
tdir = sys.argv[1]
ref = torch.load(f"{tdir}/common.pt", weights_only=True)["ref"]
outs = [torch.load(f"{tdir}/out_{r}.pt", weights_only=True) for r in range(6)]
cat_dp = torch.cat([o["dp"] for o in outs], dim=0)
out_rep = outs[0]["rep"]
diff_dp = (cat_dp.float() - ref.float()).abs().max().item()
cos_dp = torch.nn.functional.cosine_similarity(cat_dp.float().flatten(), ref.float().flatten(), dim=0).item()
diff_rep = (out_rep.float() - ref.float()).abs().max().item()
cos_rep = torch.nn.functional.cosine_similarity(out_rep.float().flatten(), ref.float().flatten(), dim=0).item()
print(f"EP6_PARITY | dp_ep: max_diff={diff_dp:.6f} cos={cos_dp:.7f} | rep_ep: max_diff={diff_rep:.6f} cos={cos_rep:.7f}", flush=True)
assert cos_dp >= 0.99999 and cos_rep >= 0.99999
print("EP6_PARITY_PASS", flush=True)
PY
rm -rf "$TDIR" "${SHM_FILE}_parity"

run_ep6() {
  local mode=$1
  local threads=$2
  local workloads=$3
  local out_json=$4
  local shm_f=$5
  rm -f "$shm_f"
  echo "=== LAUNCH mode=$mode threads=${threads}t x 6 workloads=$workloads ==="
  local pids=()
  for r in 0 1 2 3 4 5; do
    local bind
    bind=$(pick_cpus "${NUMA_CPUS[$r]}" "$threads")
    (
      export INTEL_CPU_DSV4_EP_RANK=$r
      export INTEL_CPU_DSV4_EP_MODE="$mode"
      export INTEL_CPU_DSV4_EP_SHM="$shm_f"
      export OMP_NUM_THREADS="$threads"
      export INTEL_CPU_DSV4_DECODE_THREADS="$threads"
      export SGLANG_CPU_OMP_THREADS_BIND="$bind"
      export INTEL_CPU_DSV4_PROV_OUT="$RDIR/prov_${JOB}_${mode}_${threads}t_r${r}.json"
      numactl --physcpubind="$bind" --membind="$r" \
        python3 -u "$WT/plugin/validate/bench_dsv4_gnr_ep6.py" \
          --model "$CKPT" --reps 3 --mem-fraction 0.40 \
          --workloads "$workloads" --out "$out_json"
    ) &
    pids+=($!)
    sleep 2
  done
  local fail=0
  for p in "${pids[@]}"; do
    if ! wait "$p"; then fail=1; fi
  done
  if [ "$fail" -ne 0 ]; then
    echo "ERROR: EP6 run mode=$mode threads=$threads failed!" >&2
    exit 1
  fi
}

# 1. Primary 6-SNC DP6-Attn + EP6-MoE sweep at 24t x 6 (GLM5-proven GNR sweet spot)
run_ep6 dp_ep 24 "1:128:16,6:128:8,10:128:8,16:128:8,32:128:8,1:1024:8" \
  "$RDIR/gnr_ep6_dpep_24t_${JOB}.json" "$SHM_FILE"

# 2. Check 32t x 6 on B32/B64/B192 to verify thread sweet spot for DSv4 MXFP4
run_ep6 dp_ep 32 "6:128:8,10:128:8,16:128:8,32:128:8" \
  "$RDIR/gnr_ep6_dpep_32t_${JOB}.json" "${SHM_FILE}_32t"

# 3. Single-request low-latency rep_ep (B=1 across all 6 SNCs)
run_ep6 rep_ep 24 "1:128:16,1:1024:8" \
  "$RDIR/gnr_ep6_repep_24t_${JOB}.json" "${SHM_FILE}_rep"

echo "=== ALL GNR EP6 RUNS COMPLETE ==="
