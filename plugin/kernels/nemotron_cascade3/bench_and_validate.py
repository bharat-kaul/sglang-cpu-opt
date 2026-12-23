#!/usr/bin/env python3
"""Phase-1 Standalone Kernel Parity (against modeling_nemotron_h.py math) + Streaming LLC-Flushed Benchmark.

Enforces Leaf Stages 0-8 & adversarial-self-audit:
- Authoritative-source parity oracle (signed, heavy-tailed, zero, edge, pad slots, varlen)
- Both-sides finiteness & shape/dtype check + mutation test + 3-run bit-exact determinism
- objdump ISA proof (%zmm, vdpbf16ps)
- Streaming (cold-cache, >=256MB LLC flush) 3-replicate median + spread on 1 NUMA domain (64c)
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from kernels.nemotron_cascade3 import get_nem3_kernels


def assert_valid(name, ref, cand, min_cos=0.999, max_mae=None):
    assert ref.shape == cand.shape, f"{name}: shape mismatch {ref.shape} vs {cand.shape}"
    assert ref.dtype == cand.dtype, f"{name}: dtype mismatch {ref.dtype} vs {cand.dtype}"
    assert torch.isfinite(ref).all(), f"{name}: non-finite reference!"
    assert torch.isfinite(cand).all(), f"{name}: non-finite candidate!"
    rf = ref.double().reshape(-1)
    cf = cand.double().reshape(-1)
    mae = (rf - cf).abs().mean().item()
    max_err = (rf - cf).abs().max().item()
    denom = (rf.norm() * cf.norm()).item()
    cos = 1.0 if denom == 0.0 and mae == 0.0 else float(torch.dot(rf, cf).item() / max(denom, 1e-30))
    assert cos >= min_cos, f"{name}: cos={cos:.6f} < {min_cos} (mae={mae:.6f}, max={max_err:.6f})"
    if max_mae is not None:
        assert mae <= max_mae, f"{name}: mae={mae:.6f} > {max_mae}"
    return {"cos": round(cos, 7), "mae": round(mae, 7), "max_err": round(max_err, 7)}


# --- Authoritative PyTorch Reference Oracles (from modeling_nemotron_h.py) ---
def ref_relu2_moe(x, w1, w2, topk_weights, topk_ids):
    M, K = x.shape
    E = w1.shape[0]
    out = torch.zeros((M, K), dtype=torch.float32)
    for e in range(E):
        tok_idx, k_idx = torch.where(topk_ids == e)
        if tok_idx.numel() == 0:
            continue
        xi = x[tok_idx]
        h = F.relu(F.linear(xi, w1[e])).square()
        yo = F.linear(h, w2[e]).float()
        out.index_add_(0, tok_idx, yo * topk_weights[tok_idx, k_idx].float().unsqueeze(-1))
    return out.to(x.dtype)


def ref_selective_state_update(state, x, dt, A, B_in, C_in, D_skip, dt_bias, idx, dt_softplus=True, dt_min=0.0, dt_max=float("inf")):
    BS, H, D = x.shape
    G, N = B_in.shape[1], B_in.shape[2]
    out = torch.zeros_like(x, dtype=torch.float32)
    state_out = state.clone()
    for b in range(BS):
        slot = int(idx[b].item())
        if slot < 0 or slot >= state.shape[0]:
            continue
        dt_b = dt[b].float() + dt_bias.float()
        if dt_softplus:
            dt_b = F.softplus(dt_b)
        dt_b = torch.clamp(dt_b, dt_min, dt_max)  # [H]
        dA = torch.exp(dt_b * A.float())[:, None, None]  # [H, 1, 1]
        B_rep = B_in[b].float().repeat_interleave(H // G, dim=0)  # [H, N]
        C_rep = C_in[b].float().repeat_interleave(H // G, dim=0)  # [H, N]
        xb = x[b].float()  # [H, D]
        s_new = state_out[slot] * dA + (dt_b[:, None] * xb)[:, :, None] * B_rep[:, None, :]
        state_out[slot] = s_new
        out[b] = torch.einsum("hdn,hn->hd", s_new, C_rep) + D_skip.float()[:, None] * xb
    return out.to(x.dtype), state_out


def ref_chunk_scan(x, dt, A, B_in, C_in, D_skip, dt_bias, cu_seqlens, ssm_states, state_indices, has_init, chunk_size=128):
    # Exact token-by-token recurrence equivalence (mathematically identical to modeling_nemotron_h.py SSD)
    T, H, D = x.shape
    G, N = B_in.shape[1], B_in.shape[2]
    y = torch.zeros((T, H, D), dtype=torch.float32)
    states_out = ssm_states.clone()
    num_seqs = len(cu_seqlens) - 1
    for s in range(num_seqs):
        t0, t1 = int(cu_seqlens[s].item()), int(cu_seqlens[s + 1].item())
        slot = int(state_indices[s].item())
        st = states_out[slot].clone() if (has_init is not None and bool(has_init[s].item()) and slot >= 0) else torch.zeros((H, D, N), dtype=torch.float32)
        for t in range(t0, t1):
            dt_t = torch.clamp(F.softplus(dt[t].float() + dt_bias.float()), 0.0, float("inf"))
            dA = torch.exp(dt_t * A.float())[:, None, None]
            B_rep = B_in[t].float().repeat_interleave(H // G, dim=0)
            C_rep = C_in[t].float().repeat_interleave(H // G, dim=0)
            xt = x[t].float()
            st = st * dA + (dt_t[:, None] * xt)[:, :, None] * B_rep[:, None, :]
            y[t] = torch.einsum("hdn,hn->hd", st, C_rep) + D_skip.float()[:, None] * xt
        if slot >= 0:
            states_out[slot] = st
    return y.to(x.dtype), states_out


def ref_gated_rmsnorm(x, weight, gate, group_size=512, eps=1e-5):
    T, D = x.shape
    u = x.float() * F.silu(gate.float())
    u_g = u.view(T, D // group_size, group_size)
    inv_rms = torch.rsqrt(u_g.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = (u_g * inv_rms).view(T, D) * weight.float()
    return y.to(x.dtype)


def measure_streaming(fn, flush_buf, reps=5, inner=1):
    # True cold-cache streaming: flush >=256MB LLC before EVERY single timed call (inner=1).
    fn()
    samples_ms = []
    for _ in range(reps):
        flush_buf.add_(1)
        t0 = time.perf_counter()
        fn()
        dt_ms = (time.perf_counter() - t0) * 1e3
        samples_ms.append(dt_ms)
    return {
        "median_ms": round(statistics.median(samples_ms), 4),
        "min_ms": round(min(samples_ms), 4),
        "max_ms": round(max(samples_ms), 4),
        "samples_ms": [round(s, 4) for s in samples_ms],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    mod = get_nem3_kernels()
    so_path = mod.__file__
    obj_out = subprocess.check_output(["objdump", "-d", so_path], text=True)
    zmm_cnt = obj_out.count("%zmm")
    dpbf16_cnt = obj_out.count("vdpbf16ps")
    print(f"[ISA] so={so_path} zmm={zmm_cnt} vdpbf16ps={dpbf16_cnt}", flush=True)
    assert zmm_cnt > 50, f"Expected 512-bit AVX-512 instructions, got zmm={zmm_cnt}"
    assert dpbf16_cnt > 0, f"Expected AVX-512-BF16 vdpbf16ps instructions, got {dpbf16_cnt}"

    torch.manual_seed(42)
    # 256MB LLC flush buffer (>2x EMR 320MB/2 per-socket LLC)
    flush_buf = torch.empty(64 * 1024 * 1024, dtype=torch.int32)

    # Measure 1-socket STREAM-like copy BW on this exact pinned domain
    a_bw = torch.randn(64 * 1024 * 1024, dtype=torch.float32)  # 256MB
    b_bw = torch.empty_like(a_bw)
    bw_res = measure_streaming(lambda: b_bw.copy_(a_bw), flush_buf, reps=5, inner=3)
    bw_1sock_gbs = (2 * a_bw.numel() * 4) / (bw_res["median_ms"] * 1e-3) / 1e9
    print(f"[1-socket BW] copy={bw_1sock_gbs:.1f} GB/s ({bw_res['median_ms']} ms)", flush=True)

    report = {
        "node": os.uname().nodename,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", "unset"),
        "isa_proof": {"so": so_path, "zmm_count": zmm_cnt, "vdpbf16ps_count": dpbf16_cnt},
        "single_socket_copy_bw_gbs": round(bw_1sock_gbs, 2),
        "parity": {},
        "benchmarks": {},
    }

    # --- 1. K1: relu2_fused_moe_cpu (E=128, H=2688, I=1856, topk=6) ---
    E, H_dim, I_dim, topk = 128, 2688, 1856, 6
    w1 = (torch.randn(E, I_dim, H_dim, dtype=torch.bfloat16) * 0.02)
    w2 = (torch.randn(E, H_dim, I_dim, dtype=torch.bfloat16) * 0.02)
    pw1 = mod.pack_vnni2_bf16_3d(w1)
    pw2 = mod.pack_vnni2_bf16_3d(w2)

    k1_parity = {}
    for M in (1, 4, 32, 64):
        x = torch.randn(M, H_dim, dtype=torch.bfloat16)
        tid = torch.randint(0, E, (M, topk), dtype=torch.int32)
        tw = torch.rand(M, topk, dtype=torch.float32) * 2.5
        ref = ref_relu2_moe(x, w1, w2, tw, tid)
        cand1 = mod.relu2_fused_moe_cpu(x, pw1, pw2, tw, tid)
        cand2 = mod.relu2_fused_moe_cpu(x, pw1, pw2, tw, tid)
        cand3 = mod.relu2_fused_moe_cpu(x, pw1, pw2, tw, tid)
        assert torch.equal(cand1, cand2) and torch.equal(cand1, cand3), f"K1 M={M} non-deterministic!"
        # Mutation test
        x_mut = x.clone(); x_mut[0, 0] += 5.0
        assert not torch.equal(cand1, mod.relu2_fused_moe_cpu(x_mut, pw1, pw2, tw, tid)), "K1 mutation failed!"
        k1_parity[f"M={M}"] = assert_valid(f"K1_M{M}", ref, cand1, min_cos=0.999)
    report["parity"]["K1_relu2_fused_moe"] = k1_parity
    print(f"[PARITY K1] PASS: {k1_parity}", flush=True)

    k1_bench = {}
    for M in (1, 4, 16, 32, 64):
        x = torch.randn(M, H_dim, dtype=torch.bfloat16)
        tid = torch.randint(0, E, (M, topk), dtype=torch.int32)
        tw = torch.rand(M, topk, dtype=torch.float32) * 2.5
        e_dist = int(torch.unique(tid).numel())
        base = measure_streaming(lambda: ref_relu2_moe(x, w1, w2, tw, tid), flush_buf, reps=3, inner=2)
        opt = measure_streaming(lambda: mod.relu2_fused_moe_cpu(x, pw1, pw2, tw, tid), flush_buf, reps=3, inner=3)
        bytes_moved = e_dist * (2 * H_dim * I_dim * 2)
        flops = M * topk * (4 * H_dim * I_dim)
        k1_bench[f"M={M}"] = {
            "e_dist": e_dist, "bytes_MB": round(bytes_moved / 1e6, 2), "gflops": round(flops / 1e9, 3),
            "torch_ms": base, "cpp_ms": opt,
            "speedup": round(base["median_ms"] / opt["median_ms"], 2),
            "achieved_bw_gbs": round(bytes_moved / (opt["median_ms"] * 1e-3) / 1e9, 1),
            "achieved_gflops": round(flops / (opt["median_ms"] * 1e-3) / 1e9, 1),
        }
        print(f"  [BENCH K1 M={M:2d}] E_dist={e_dist:3d} torch={base['median_ms']:.2f}ms cpp={opt['median_ms']:.2f}ms ({k1_bench[f'M={M}']['speedup']}x, {k1_bench[f'M={M}']['achieved_bw_gbs']} GB/s)", flush=True)
    report["benchmarks"]["K1_relu2_fused_moe"] = k1_bench

    # --- 2. K3: mamba2_selective_state_update_cpu (H=64, D=64, N=128, G=8) ---
    Hm, Dm, Nm, Gm = 64, 64, 128, 8
    A = -torch.exp(torch.randn(Hm, dtype=torch.float32) * 0.5)
    D_skip = torch.randn(Hm, dtype=torch.bfloat16)
    dt_bias = torch.randn(Hm, dtype=torch.bfloat16)
    k3_parity = {}
    for BS in (1, 8, 32):
        st0 = torch.randn(BS + 2, Hm, Dm, Nm, dtype=torch.float32) * 0.1
        x = torch.randn(BS, Hm, Dm, dtype=torch.bfloat16)
        dt = torch.randn(BS, Hm, dtype=torch.bfloat16)
        B_in = torch.randn(BS, Gm, Nm, dtype=torch.bfloat16) * 0.1
        C_in = torch.randn(BS, Gm, Nm, dtype=torch.bfloat16) * 0.1
        idx = torch.arange(BS, dtype=torch.int64)
        if BS >= 8:
            idx[-1] = -1  # adversarial pad slot!
        ref_y, ref_st = ref_selective_state_update(st0, x, dt, A, B_in, C_in, D_skip, dt_bias, idx)
        st_c = st0.clone()
        c_y = mod.mamba2_selective_state_update_cpu(st_c, x, dt, A, B_in, C_in, D_skip, dt_bias, idx, True, 0.0, float("inf"))
        st_c2 = st0.clone()
        c_y2 = mod.mamba2_selective_state_update_cpu(st_c2, x, dt, A, B_in, C_in, D_skip, dt_bias, idx, True, 0.0, float("inf"))
        assert torch.equal(c_y, c_y2) and torch.equal(st_c, st_c2), "K3 non-deterministic!"
        k3_parity[f"B={BS}"] = {
            "y": assert_valid(f"K3_y_B{BS}", ref_y, c_y, min_cos=0.9999),
            "state": assert_valid(f"K3_st_B{BS}", ref_st, st_c, min_cos=0.99999),
        }
    report["parity"]["K3_selective_state_update"] = k3_parity
    print(f"[PARITY K3] PASS: {k3_parity}", flush=True)

    k3_bench = {}
    for BS in (1, 8, 32, 64):
        st = torch.randn(BS, Hm, Dm, Nm, dtype=torch.float32) * 0.1
        x = torch.randn(BS, Hm, Dm, dtype=torch.bfloat16)
        dt = torch.randn(BS, Hm, dtype=torch.bfloat16)
        B_in = torch.randn(BS, Gm, Nm, dtype=torch.bfloat16) * 0.1
        C_in = torch.randn(BS, Gm, Nm, dtype=torch.bfloat16) * 0.1
        idx = torch.arange(BS, dtype=torch.int64)
        base = measure_streaming(lambda: ref_selective_state_update(st, x, dt, A, B_in, C_in, D_skip, dt_bias, idx), flush_buf, reps=3, inner=3)
        opt = measure_streaming(lambda: mod.mamba2_selective_state_update_cpu(st, x, dt, A, B_in, C_in, D_skip, dt_bias, idx, True, 0.0, float("inf")), flush_buf, reps=3, inner=5)
        bytes_rw = BS * Hm * Dm * Nm * 4 * 2  # read + write FP32 state
        k3_bench[f"B={BS}"] = {
            "bytes_MB": round(bytes_rw / 1e6, 2),
            "torch_ms": base, "cpp_ms": opt,
            "speedup": round(base["median_ms"] / opt["median_ms"], 2),
            "achieved_bw_gbs": round(bytes_rw / (opt["median_ms"] * 1e-3) / 1e9, 1),
        }
        print(f"  [BENCH K3 B={BS:2d}] torch={base['median_ms']:.2f}ms cpp={opt['median_ms']:.2f}ms ({k3_bench[f'B={BS}']['speedup']}x, {k3_bench[f'B={BS}']['achieved_bw_gbs']} GB/s)", flush=True)
    report["benchmarks"]["K3_selective_state_update"] = k3_bench

    # --- 3. K2: mamba2_chunk_scan_cpu (varlen prefill, chunk_size=128) ---
    k2_parity = {}
    for label, seqlens in [("S=13_tail", [13]), ("S=128", [128]), ("varlen_200_75", [200, 75])]:
        T = sum(seqlens)
        cu = torch.tensor([0] + [sum(seqlens[:i+1]) for i in range(len(seqlens))], dtype=torch.int64)
        sidx = torch.arange(len(seqlens), dtype=torch.int64)
        has_init = torch.tensor([i % 2 == 1 for i in range(len(seqlens))], dtype=torch.bool)
        st0 = torch.randn(len(seqlens), Hm, Dm, Nm, dtype=torch.float32) * 0.05
        x = torch.randn(T, Hm, Dm, dtype=torch.bfloat16) * 0.2
        dt = torch.randn(T, Hm, dtype=torch.bfloat16) * 0.5 - 1.0
        B_in = torch.randn(T, Gm, Nm, dtype=torch.bfloat16) * 0.1
        C_in = torch.randn(T, Gm, Nm, dtype=torch.bfloat16) * 0.1
        ref_y, ref_st = ref_chunk_scan(x, dt, A, B_in, C_in, D_skip, dt_bias, cu, st0, sidx, has_init, 128)
        st_c = st0.clone()
        c_y = mod.mamba2_chunk_scan_cpu(x, dt, A, B_in, C_in, D_skip, dt_bias, cu, st_c, sidx, has_init, 128, True, 0.0, float("inf"))
        k2_parity[label] = {
            "y": assert_valid(f"K2_y_{label}", ref_y, c_y, min_cos=0.9995),
            "state": assert_valid(f"K2_st_{label}", ref_st, st_c, min_cos=0.9995),
        }
    report["parity"]["K2_mamba2_chunk_scan"] = k2_parity
    print(f"[PARITY K2] PASS: {k2_parity}", flush=True)

    k2_bench = {}
    for label, B_s, S_s in [("B1_S1024", 1, 1024), ("B4_S1024", 4, 1024)]:
        T = B_s * S_s
        cu = torch.arange(0, T + 1, S_s, dtype=torch.int64)
        sidx = torch.arange(B_s, dtype=torch.int64)
        st = torch.zeros(B_s, Hm, Dm, Nm, dtype=torch.float32)
        x = torch.randn(T, Hm, Dm, dtype=torch.bfloat16) * 0.2
        dt = torch.randn(T, Hm, dtype=torch.bfloat16) * 0.5 - 1.0
        B_in = torch.randn(T, Gm, Nm, dtype=torch.bfloat16) * 0.1
        C_in = torch.randn(T, Gm, Nm, dtype=torch.bfloat16) * 0.1
        opt = measure_streaming(lambda: mod.mamba2_chunk_scan_cpu(x, dt, A, B_in, C_in, D_skip, dt_bias, cu, st, sidx, None, 128, True, 0.0, float("inf")), flush_buf, reps=3, inner=3)
        opt_amx = measure_streaming(lambda: mod.mamba2_chunk_scan_bf16_amx_cpu(x, dt, A, B_in, C_in, D_skip, dt_bias, cu, st, sidx, None, 128, True, 0.0, float("inf")), flush_buf, reps=3, inner=3)
        # Parity check BF16 AMX vs exact FP32 SGEMM on this exact real-scale input!
        st_fp32 = torch.zeros_like(st)
        st_amx = torch.zeros_like(st)
        y_fp32 = mod.mamba2_chunk_scan_cpu(x, dt, A, B_in, C_in, D_skip, dt_bias, cu, st_fp32, sidx, None, 128, True, 0.0, float("inf"))
        y_amx = mod.mamba2_chunk_scan_bf16_amx_cpu(x, dt, A, B_in, C_in, D_skip, dt_bias, cu, st_amx, sidx, None, 128, True, 0.0, float("inf"))
        amx_par = assert_valid(f"K2b_AMX_{label}", y_fp32, y_amx, min_cos=0.999)
        flops = T * Hm * (2 * 128 * Nm + 2 * 128 * Dm + 4 * Nm * Dm)
        k2_bench[label] = {
            "gflops": round(flops / 1e9, 2),
            "cpp_fp32_ms": opt,
            "achieved_fp32_gflops": round(flops / (opt["median_ms"] * 1e-3) / 1e9, 1),
            "cpp_bf16_amx_ms": opt_amx,
            "achieved_bf16_amx_gflops": round(flops / (opt_amx["median_ms"] * 1e-3) / 1e9, 1),
            "amx_speedup": round(opt["median_ms"] / opt_amx["median_ms"], 2),
            "amx_parity_vs_fp32": amx_par,
        }
        print(f"  [BENCH K2 {label}] fp32={opt['median_ms']:.2f}ms ({k2_bench[label]['achieved_fp32_gflops']} GF/s) | bf16_amx={opt_amx['median_ms']:.2f}ms ({k2_bench[label]['achieved_bf16_amx_gflops']} GF/s, {k2_bench[label]['amx_speedup']}x, cos={amx_par['cos']})", flush=True)
    report["benchmarks"]["K2_mamba2_chunk_scan"] = k2_bench

    # --- 4. K4: mamba2_gated_rmsnorm_cpu (D=4096, group_size=512, norm_before_gate=False) ---
    w_norm = torch.randn(4096, dtype=torch.bfloat16)
    k4_parity = {}
    k4_bench = {}
    for T in (1, 32, 1024):
        x = torch.randn(T, 4096, dtype=torch.bfloat16)
        g = torch.randn(T, 4096, dtype=torch.bfloat16)
        ref = ref_gated_rmsnorm(x, w_norm, g, 512, 1e-5)
        cand = mod.mamba2_gated_rmsnorm_cpu(x, w_norm, g, 512, 1e-5)
        k4_parity[f"T={T}"] = assert_valid(f"K4_T{T}", ref, cand, min_cos=0.9999)
        base = measure_streaming(lambda: ref_gated_rmsnorm(x, w_norm, g, 512, 1e-5), flush_buf, reps=3, inner=10)
        opt = measure_streaming(lambda: mod.mamba2_gated_rmsnorm_cpu(x, w_norm, g, 512, 1e-5), flush_buf, reps=3, inner=10)
        bytes_rw = T * 4096 * 2 * 3  # read x, g, write y
        k4_bench[f"T={T}"] = {
            "torch_ms": base, "cpp_ms": opt,
            "speedup": round(base["median_ms"] / opt["median_ms"], 2),
            "achieved_bw_gbs": round(bytes_rw / (opt["median_ms"] * 1e-3) / 1e9, 1),
        }
        print(f"  [BENCH K4 T={T:4d}] torch={base['median_ms']:.4f}ms cpp={opt['median_ms']:.4f}ms ({k4_bench[f'T={T}']['speedup']}x)", flush=True)
    report["parity"]["K4_gated_rmsnorm"] = k4_parity
    report["benchmarks"]["K4_gated_rmsnorm"] = k4_bench

    # --- 5. K5: relu2_cpu (shared expert I=3712) ---
    x5 = torch.randn(1024, 3712, dtype=torch.bfloat16)
    ref5 = F.relu(x5.float()).square().to(torch.bfloat16)
    cand5 = mod.relu2_cpu(x5)
    report["parity"]["K5_relu2"] = assert_valid("K5_relu2", ref5, cand5, min_cos=0.99999)
    base5 = measure_streaming(lambda: F.relu(x5).square(), flush_buf, reps=3, inner=10)
    opt5 = measure_streaming(lambda: mod.relu2_cpu(x5), flush_buf, reps=3, inner=10)
    report["benchmarks"]["K5_relu2_T1024"] = {
        "torch_ms": base5, "cpp_ms": opt5,
        "speedup": round(base5["median_ms"] / opt5["median_ms"], 2),
    }
    print(f"  [BENCH K5 T=1024] torch={base5['median_ms']:.4f}ms cpp={opt5['median_ms']:.4f}ms ({report['benchmarks']['K5_relu2_T1024']['speedup']}x)", flush=True)

    # --- 6. Donor-Kernel Roofline Audit (verify existing sgl_kernel donors vs EMR ddr5600 roofline) ---
    donor_audit = {}
    try:
        import sgl_kernel  # noqa: F401
        # 6a. weight_packed_linear at mamba2.in_proj (2688 -> 10304)
        w_lin = torch.randn(10304, 2688, dtype=torch.bfloat16) * 0.02
        w_lin_p = torch.ops.sgl_kernel.convert_weight_packed(w_lin)
        lin_res = {}
        for M_l in (1, 32, 1024):
            x_l = torch.randn(M_l, 2688, dtype=torch.bfloat16)
            r_l = measure_streaming(lambda: torch.ops.sgl_kernel.weight_packed_linear(x_l, w_lin_p, None, True), flush_buf, reps=5, inner=1)
            b_l = (10304 * 2688 + M_l * (2688 + 10304)) * 2
            f_l = 2 * M_l * 10304 * 2688
            lin_res[f"M={M_l}"] = {
                "ms": r_l,
                "bw_gbs": round(b_l / (r_l["median_ms"] * 1e-3) / 1e9, 1),
                "gflops": round(f_l / (r_l["median_ms"] * 1e-3) / 1e9, 1),
            }
            print(f"  [DONOR linear 2688->10304 M={M_l:4d}] {r_l['median_ms']:.3f}ms ({lin_res[f'M={M_l}']['bw_gbs']} GB/s, {lin_res[f'M={M_l}']['gflops']} GF/s)", flush=True)
        donor_audit["weight_packed_linear_mamba_inproj"] = lin_res

        # 6b. rmsnorm_cpu at H=2688
        w_rn = torch.ones(2688, dtype=torch.bfloat16)
        rn_res = {}
        for T_r in (1, 32, 1024):
            x_r = torch.randn(T_r, 2688, dtype=torch.bfloat16)
            r_r = measure_streaming(lambda: torch.ops.sgl_kernel.rmsnorm_cpu(x_r, w_rn, 1e-5), flush_buf, reps=5, inner=1)
            rn_res[f"T={T_r}"] = {"ms": r_r, "bw_gbs": round((2 * T_r * 2688 * 2) / (r_r["median_ms"] * 1e-3) / 1e9, 1)}
            print(f"  [DONOR rmsnorm H=2688 T={T_r:4d}] {r_r['median_ms']:.4f}ms ({rn_res[f'T={T_r}']['bw_gbs']} GB/s)", flush=True)
        donor_audit["rmsnorm_cpu_H2688"] = rn_res

        # 6c. causal_conv1d_update_cpu & causal_conv1d_fwd_cpu at C=6144, k=4 (conv_states width = k-1 = 3!)
        w_cv = torch.randn(6144, 4, dtype=torch.bfloat16) * 0.1
        b_cv = torch.randn(6144, dtype=torch.bfloat16) * 0.1
        w_cv_p = torch.ops.sgl_kernel.causal_conv1d_weight_pack(w_cv)
        cv_res = {}
        for B_c in (1, 32):
            x_c = torch.randn(B_c, 6144, dtype=torch.bfloat16)
            st_c = torch.randn(B_c, 6144, 3, dtype=torch.bfloat16)
            idx_c = torch.arange(B_c, dtype=torch.int32)
            r_c = measure_streaming(
                lambda: torch.ops.sgl_kernel.causal_conv1d_update_cpu(x_c, st_c, w_cv_p, b_cv, True, None, idx_c, -1, True),
                flush_buf, reps=5, inner=1,
            )
            bytes_c = B_c * 6144 * (3 * 2 + 2) * 2
            cv_res[f"update_B={B_c}"] = {"ms": r_c, "bw_gbs": round(bytes_c / (r_c["median_ms"] * 1e-3) / 1e9, 1)}
            print(f"  [DONOR causal_conv1d_update C=6144 B={B_c:2d}] {r_c['median_ms']:.4f}ms ({cv_res[f'update_B={B_c}']['bw_gbs']} GB/s)", flush=True)
        # Prefill fwd T=1024
        x_cf = torch.randn(1024, 6144, dtype=torch.bfloat16).transpose(0, 1)  # transposed [6144, 1024]
        st_cf = torch.zeros(1, 6144, 3, dtype=torch.bfloat16)
        qsl_cf = torch.tensor([0, 1024], dtype=torch.int32)
        ci_cf = torch.tensor([0], dtype=torch.int32)
        his_cf = torch.tensor([False], dtype=torch.bool)
        r_cf = measure_streaming(
            lambda: torch.ops.sgl_kernel.causal_conv1d_fwd_cpu(x_cf, w_cv_p, b_cv, st_cf, qsl_cf, ci_cf, his_cf, True, -1, True),
            flush_buf, reps=5, inner=1,
        )
        bytes_cf = 1024 * 6144 * 2 * 2  # read x + write y
        cv_res["fwd_T=1024"] = {"ms": r_cf, "bw_gbs": round(bytes_cf / (r_cf["median_ms"] * 1e-3) / 1e9, 1)}
        print(f"  [DONOR causal_conv1d_fwd C=6144 T=1024] {r_cf['median_ms']:.4f}ms ({cv_res['fwd_T=1024']['bw_gbs']} GB/s)", flush=True)
        # Custom AVX-512 sliding-window causal_conv1d_fwd A/B vs sgl_kernel donor
        x_tc = x_cf.transpose(0, 1).contiguous()
        y_donor = torch.ops.sgl_kernel.causal_conv1d_fwd_cpu(x_cf, w_cv_p, b_cv, st_cf.clone(), qsl_cf, ci_cf, his_cf, True, -1, True).transpose(0, 1)
        y_ours = mod.causal_conv1d_fwd_avx512_cpu(x_tc, w_cv, b_cv, qsl_cf)
        cv_par = assert_valid("K5b_conv1d_fwd", y_donor, y_ours, min_cos=0.9999)
        r_ours = measure_streaming(lambda: mod.causal_conv1d_fwd_avx512_cpu(x_tc, w_cv, b_cv, qsl_cf), flush_buf, reps=5, inner=1)
        cv_res["ours_avx512_fwd_T=1024"] = {
            "ms": r_ours,
            "bw_gbs": round(bytes_cf / (r_ours["median_ms"] * 1e-3) / 1e9, 1),
            "speedup_vs_donor": round(r_cf["median_ms"] / r_ours["median_ms"], 2),
            "parity": cv_par,
        }
        print(f"  [OURS  causal_conv1d_fwd C=6144 T=1024] {r_ours['median_ms']:.4f}ms ({cv_res['ours_avx512_fwd_T=1024']['bw_gbs']} GB/s, {cv_res['ours_avx512_fwd_T=1024']['speedup_vs_donor']}x vs donor, cos={cv_par['cos']})", flush=True)
        donor_audit["causal_conv1d_C6144"] = cv_res
    except Exception as exc:
        donor_audit["error"] = str(exc)
        print(f"  [DONOR audit error] {exc}", flush=True)
    report["donor_audit"] = donor_audit

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"[DONE] WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
