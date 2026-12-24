#!/usr/bin/env python3
"""M=1..64 standalone sweep for K1-W8A16 (and BF16 local-NUMA confirmation) on EMR or GNR-AP."""

import json
import os
from pathlib import Path
import statistics
import sys
import time
import torch
import torch.nn.functional as F
import sgl_kernel

sys.path.insert(0, "/data/nfs_home/bkaul/nemotron-cascade3-pilot/plugin")
from kernels.nemotron_cascade3 import get_nem3_kernels


def bench(fn, flush, reps=5):
    fn()
    ms = []
    for _ in range(reps):
        flush.add_(1)
        t0 = time.perf_counter()
        fn()
        ms.append((time.perf_counter() - t0) * 1e3)
    return round(statistics.median(ms), 4)


def main():
    out_path = Path(sys.argv[1])
    tag = sys.argv[2]
    mod = get_nem3_kernels()
    torch.manual_seed(42)
    flush = torch.empty(64 * 1024 * 1024, dtype=torch.int32)

    E, H, I, topk = 128, 2688, 1856, 6
    w1 = torch.randn(E, I, H, dtype=torch.bfloat16) * 0.02
    w2 = torch.randn(E, H, I, dtype=torch.bfloat16) * 0.02
    pw1_bf = mod.pack_vnni2_bf16_3d(w1)
    pw2_bf = mod.pack_vnni2_bf16_3d(w2)
    pw1_i8, s1 = mod.quantize_pack_w8a16_vnni2_3d(w1)
    pw2_i8, s2 = mod.quantize_pack_w8a16_vnni2_3d(w2)

    Hm, Dm, Nm, Gm = 64, 64, 128, 8
    A = -torch.exp(torch.randn(Hm, dtype=torch.float32) * 0.5)
    D_skip = torch.randn(Hm, dtype=torch.bfloat16)
    dt_bias = torch.randn(Hm, dtype=torch.bfloat16)
    w_gn = torch.randn(4096, dtype=torch.bfloat16)
    w_lin = torch.ops.sgl_kernel.convert_weight_packed(torch.randn(10304, H, dtype=torch.bfloat16) * 0.02)
    w_cv = torch.randn(6144, 4, dtype=torch.bfloat16) * 0.1
    b_cv = torch.randn(6144, dtype=torch.bfloat16) * 0.1
    w_cv_p = mod.pack_conv1d_w4_fp32(w_cv)

    # 1GB cold DRAM read check on this exact NUMA binding
    r_buf = torch.randn(512 * 1024 * 1024, dtype=torch.bfloat16)
    t_dram = bench(lambda: r_buf.sum(), flush, reps=5)
    dram_gbs = round((r_buf.numel() * 2) / (t_dram * 1e-3) / 1e9, 1)
    print(f"[{tag}] 1GB cold DRAM read = {dram_gbs} GB/s ({t_dram} ms)", flush=True)

    res = {
        "tag": tag,
        "node": os.uname().nodename,
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "dram_1gb_read_gbs": dram_gbs,
        "M_sweep": {},
    }

    for M in (1, 4, 16, 32, 64):
        x = torch.randn(M, H, dtype=torch.bfloat16)
        tid = torch.randint(0, E, (M, topk), dtype=torch.int32)
        tw = torch.rand(M, topk, dtype=torch.float32) * 2.5
        e_dist = int(torch.unique(tid).numel())

        y_bf = mod.relu2_fused_moe_cpu(x, pw1_bf, pw2_bf, tw, tid)
        y_i8 = mod.relu2_fused_moe_w8a16_cpu(x, pw1_i8, s1, pw2_i8, s2, tw, tid)
        cos = round(F.cosine_similarity(y_bf.double().flatten(), y_i8.double().flatten(), dim=0).item(), 6)

        t_bf = bench(lambda: mod.relu2_fused_moe_cpu(x, pw1_bf, pw2_bf, tw, tid), flush)
        t_i8 = bench(lambda: mod.relu2_fused_moe_w8a16_cpu(x, pw1_i8, s1, pw2_i8, s2, tw, tid), flush)
        b_bf = e_dist * (2 * H * I * 2)
        b_i8 = e_dist * (2 * H * I * 1)

        st = torch.randn(M, Hm, Dm, Nm, dtype=torch.float32) * 0.1
        x3 = torch.randn(M, Hm, Dm, dtype=torch.bfloat16)
        dt3 = torch.randn(M, Hm, dtype=torch.bfloat16)
        B3 = torch.randn(M, Gm, Nm, dtype=torch.bfloat16) * 0.1
        C3 = torch.randn(M, Gm, Nm, dtype=torch.bfloat16) * 0.1
        idx3 = torch.arange(M, dtype=torch.int64)
        t_k3 = bench(lambda: mod.mamba2_selective_state_update_cpu(st, x3, dt3, A, B3, C3, D_skip, dt_bias, idx3, True, 0.0, float("inf")), flush)
        b_k3 = M * Hm * Dm * Nm * 4 * 2

        t_lin = bench(lambda: torch.ops.sgl_kernel.weight_packed_linear(x, w_lin, None, True), flush)
        b_lin = (10304 * H + M * (H + 10304)) * 2

        res["M_sweep"][str(M)] = {
            "e_dist": e_dist,
            "K1_BF16": {"ms": t_bf, "bw_gbs": round(b_bf / (t_bf * 1e-3) / 1e9, 1)},
            "K1_W8A16": {"ms": t_i8, "bw_gbs": round(b_i8 / (t_i8 * 1e-3) / 1e9, 1), "speedup_vs_bf16": round(t_bf / t_i8, 2), "cos": cos},
            "K3_SSM": {"ms": t_k3, "bw_gbs": round(b_k3 / (t_k3 * 1e-3) / 1e9, 1)},
            "Donor_linear": {"ms": t_lin, "bw_gbs": round(b_lin / (t_lin * 1e-3) / 1e9, 1)},
        }
        print(f"  [{tag} M={M:2d}] K1_BF16={t_bf:6.3f}ms ({res['M_sweep'][str(M)]['K1_BF16']['bw_gbs']:5.1f} GB/s) | K1_W8A16={t_i8:6.3f}ms ({res['M_sweep'][str(M)]['K1_W8A16']['bw_gbs']:5.1f} GB/s, {res['M_sweep'][str(M)]['K1_W8A16']['speedup_vs_bf16']}x) | K3={res['M_sweep'][str(M)]['K3_SSM']['bw_gbs']:5.1f} GB/s", flush=True)

    # Also T=1024 K4 gated_rmsnorm & causal_conv1d_fwd
    x4 = torch.randn(1024, 4096, dtype=torch.bfloat16)
    g4 = torch.randn(1024, 4096, dtype=torch.bfloat16)
    t_k4 = bench(lambda: mod.mamba2_gated_rmsnorm_cpu(x4, w_gn, g4, 512, 1e-5), flush)
    xc = torch.randn(1024, 6144, dtype=torch.bfloat16)
    qsl = torch.tensor([0, 1024], dtype=torch.int32)
    t_cv = bench(lambda: mod.causal_conv1d_fwd_avx512_cpu(xc, w_cv_p, b_cv.float(), qsl), flush)
    res["prefill_T1024"] = {
        "K4_gated_rmsnorm": {"ms": t_k4, "bw_gbs": round((1024 * 4096 * 2 * 3) / (t_k4 * 1e-3) / 1e9, 1)},
        "K5b_conv1d_fwd": {"ms": t_cv, "bw_gbs": round((1024 * 6144 * 2 * 2) / (t_cv * 1e-3) / 1e9, 1)},
    }
    print(f"  [{tag} T=1024] K4={t_k4:.4f}ms ({res['prefill_T1024']['K4_gated_rmsnorm']['bw_gbs']} GB/s) | K5b_conv1d={t_cv:.4f}ms ({res['prefill_T1024']['K5b_conv1d_fwd']['bw_gbs']} GB/s)", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    print(f"[WROTE] {out_path}", flush=True)


if __name__ == "__main__":
    main()
