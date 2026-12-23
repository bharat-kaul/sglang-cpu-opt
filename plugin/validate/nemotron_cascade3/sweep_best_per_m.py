#!/usr/bin/env python3
"""Best-per-M (M=1,4,16,32,64) standalone kernel sweep across thread counts on EMR DDR5-5600 (NUMA 0)."""

import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

# Driver spawns isolated per-thread-count subprocesses so OpenMP thread pool is cleanly pinned for each NT!
WORKER_CODE = r"""
import json, os, statistics, sys, time, torch, sgl_kernel
sys.path.insert(0, '/data/nfs_home/bkaul/nemotron-cascade3-pilot/plugin')
from kernels.nemotron_cascade3 import get_nem3_kernels

mod = get_nem3_kernels()
torch.manual_seed(42)
flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32)

def bench(fn, reps=5):
    fn()
    ms = []
    for _ in range(reps):
        flush.add_(1)
        t0 = time.perf_counter()
        fn()
        ms.append((time.perf_counter() - t0) * 1e3)
    return round(statistics.median(ms), 4)

E, H, I, topk = 128, 2688, 1856, 6
w1 = mod.pack_vnni2_bf16_3d(torch.randn(E, I, H, dtype=torch.bfloat16) * 0.02)
w2 = mod.pack_vnni2_bf16_3d(torch.randn(E, H, I, dtype=torch.bfloat16) * 0.02)
Hm, Dm, Nm, Gm = 64, 64, 128, 8
A = -torch.exp(torch.randn(Hm, dtype=torch.float32) * 0.5)
D_skip = torch.randn(Hm, dtype=torch.bfloat16)
dt_bias = torch.randn(Hm, dtype=torch.bfloat16)
w_gn = torch.randn(4096, dtype=torch.bfloat16)
w_rn = torch.ones(H, dtype=torch.bfloat16)
w_lin = torch.ops.sgl_kernel.convert_weight_packed(torch.randn(10304, H, dtype=torch.bfloat16) * 0.02)
w_cv = torch.ops.sgl_kernel.causal_conv1d_weight_pack(torch.randn(6144, 4, dtype=torch.bfloat16) * 0.1)
b_cv = torch.randn(6144, dtype=torch.bfloat16) * 0.1

out = {}
for M in (1, 4, 16, 32, 64):
    # K1: relu2_fused_moe (BF16)
    x1 = torch.randn(M, H, dtype=torch.bfloat16)
    tid = torch.randint(0, E, (M, topk), dtype=torch.int32)
    tw = torch.rand(M, topk, dtype=torch.float32) * 2.5
    e_dist = int(torch.unique(tid).numel())
    t_k1 = bench(lambda: mod.relu2_fused_moe_cpu(x1, w1, w2, tw, tid))
    b_k1 = e_dist * (2 * H * I * 2)

    # K3: selective_state_update (FP32 state R+W)
    st = torch.randn(M, Hm, Dm, Nm, dtype=torch.float32) * 0.1
    x3 = torch.randn(M, Hm, Dm, dtype=torch.bfloat16)
    dt3 = torch.randn(M, Hm, dtype=torch.bfloat16)
    B3 = torch.randn(M, Gm, Nm, dtype=torch.bfloat16) * 0.1
    C3 = torch.randn(M, Gm, Nm, dtype=torch.bfloat16) * 0.1
    idx3 = torch.arange(M, dtype=torch.int64)
    t_k3 = bench(lambda: mod.mamba2_selective_state_update_cpu(st, x3, dt3, A, B3, C3, D_skip, dt_bias, idx3, True, 0.0, float('inf')))
    b_k3 = M * Hm * Dm * Nm * 4 * 2

    # K4: gated_rmsnorm (T=M, D=4096)
    x4 = torch.randn(M, 4096, dtype=torch.bfloat16)
    g4 = torch.randn(M, 4096, dtype=torch.bfloat16)
    t_k4 = bench(lambda: mod.mamba2_gated_rmsnorm_cpu(x4, w_gn, g4, 512, 1e-5))
    b_k4 = M * 4096 * 2 * 3

    # Donor: weight_packed_linear (2688 -> 10304)
    t_lin = bench(lambda: torch.ops.sgl_kernel.weight_packed_linear(x1, w_lin, None, True))
    b_lin = (10304 * H + M * (H + 10304)) * 2

    # Donor: rmsnorm_cpu (H=2688)
    t_rn = bench(lambda: torch.ops.sgl_kernel.rmsnorm_cpu(x1, w_rn, 1e-5))
    b_rn = M * H * 2 * 2

    # Donor: causal_conv1d_update (C=6144, k=4)
    xc = torch.randn(M, 6144, dtype=torch.bfloat16)
    stc = torch.randn(M, 6144, 3, dtype=torch.bfloat16)
    idxc = torch.arange(M, dtype=torch.int32)
    t_cv = bench(lambda: torch.ops.sgl_kernel.causal_conv1d_update_cpu(xc, stc, w_cv, b_cv, True, None, idxc, -1, True))
    b_cv_bytes = M * 6144 * (3 * 2 + 2) * 2

    out[str(M)] = {
        'K1_relu2_moe': {'ms': t_k1, 'bw_gbs': round(b_k1/(t_k1*1e-3)/1e9, 1), 'e_dist': e_dist},
        'K3_ssm_update': {'ms': t_k3, 'bw_gbs': round(b_k3/(t_k3*1e-3)/1e9, 1)},
        'K4_gated_rmsnorm': {'ms': t_k4, 'bw_gbs': round(b_k4/(t_k4*1e-3)/1e9, 1)},
        'Donor_packed_linear': {'ms': t_lin, 'bw_gbs': round(b_lin/(t_lin*1e-3)/1e9, 1)},
        'Donor_rmsnorm': {'ms': t_rn, 'bw_gbs': round(b_rn/(t_rn*1e-3)/1e9, 1)},
        'Donor_conv1d_update': {'ms': t_cv, 'bw_gbs': round(b_cv_bytes/(t_cv*1e-3)/1e9, 1)},
    }
print('RESULT_JSON:' + json.dumps(out))
"""


def main():
    out_path = Path(sys.argv[1])
    per_nt = {}
    for nt in (1, 8, 16, 32, 64):
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = str(nt)
        env["OMP_PROC_BIND"] = "close"
        env["OMP_PLACES"] = "cores"
        cmd = ["numactl", f"--physcpubind=0-{nt-1}", "--membind=0", sys.executable, "-u", "-c", WORKER_CODE]
        txt = subprocess.check_output(cmd, env=env, text=True)
        line = [ln for ln in txt.splitlines() if ln.startswith("RESULT_JSON:")][-1]
        per_nt[str(nt)] = json.loads(line[len("RESULT_JSON:"):])
        print(f"[done NT={nt:2d}]", flush=True)

    # Pick best thread count per (kernel, M)
    kernels = list(per_nt["64"]["1"].keys())
    best = {}
    for k in kernels:
        best[k] = {}
        for M in ("1", "4", "16", "32", "64"):
            win_nt = min(per_nt.keys(), key=lambda nt: per_nt[nt][M][k]["ms"])
            rec = dict(per_nt[win_nt][M][k])
            rec["best_threads"] = int(win_nt)
            best[k][M] = rec
            print(f"  {k:22s} M={int(M):2d}: {rec['ms']:7.4f} ms | {rec['bw_gbs']:6.1f} GB/s (best@{win_nt}t)", flush=True)

    payload = {
        "node": os.uname().nodename,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "machine_peak_bw_1sock_gbs": 358.4,
        "measured_1gb_dram_read_1sock_gbs": 291.3,
        "best_per_M": best,
        "all_threads": per_nt,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"[WROTE] {out_path}", flush=True)


if __name__ == "__main__":
    main()
