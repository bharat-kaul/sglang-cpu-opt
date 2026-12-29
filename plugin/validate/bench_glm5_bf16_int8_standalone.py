#!/usr/bin/env python3
"""Parity + Cold-Cache M=1..64 Standalone Benchmark for GLM-5.3-Flash BF16 & AMX-INT8 Kernels.

Measures true 1-socket EMR (64c) and GNR-AP (128c / SNC-3) roofline efficiency for:
  1. Routed MoE (E=288, top-8, H=4096, inter=2048): BF16 AMX vs W8A8 AMX-INT8-G128
  2. Dense Linear (4096 -> 12288): BF16 AMX vs W8A8 AMX-INT8-G128
  3. KDA Decode + Gated Norm (H=64, D=128, FP32 state)
  4. KDA Conv + Gates (H=64, D=128, FP32 state)
  5. KDA Sigmoid-Gated RMSNorm (H=64, D=128)
  6. mHC Pre (H=4096)
"""
from __future__ import annotations

import json
import math
import os
import socket
import statistics as st
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parents[2]
KD = ROOT / "plugin/kernels/glm5"
CF = ["-O3", "-fopenmp", "-march=native", "-mprefer-vector-width=512", "-DCPU_CAPABILITY_AVX512"]
MS = [1, 2, 4, 8, 16, 32, 64]

_FLUSH = None
_SINK = 0.0


def _flush() -> None:
    global _FLUSH, _SINK
    if _FLUSH is None:
        _FLUSH = torch.empty(192 * 1024 * 1024, dtype=torch.float32)  # 768 MB > L3
    _FLUSH.uniform_(-1.0, 1.0)
    _SINK += float(_FLUSH[::4096].sum())


def tstream(fn, args, it: int = 11) -> float:
    fn(*args)  # warmup
    samples = []
    for _ in range(it):
        _flush()
        t0 = time.perf_counter()
        fn(*args)
        samples.append((time.perf_counter() - t0) * 1e6)  # us
    return st.median(samples)


def quant_g128_i8(w_f: torch.Tensor):
    N, K = w_f.shape
    tg = w_f.view(N, K // 128, 128)
    sc = tg.abs().amax(dim=-1).clamp(min=1e-8) / 127.0
    q = torch.clamp(torch.round(tg / sc.unsqueeze(-1)), -127, 127).to(torch.int8).reshape(N, K).contiguous()
    sc_p = sc.view(N // 64, 64, K // 128).transpose(-2, -1).contiguous()
    return q, sc_p


def quant_g128_i8_3d(w_f: torch.Tensor):
    E, N, K = w_f.shape
    tg = w_f.view(E, N, K // 128, 128)
    sc = tg.abs().amax(dim=-1).clamp(min=1e-8) / 127.0
    q = torch.clamp(torch.round(tg / sc.unsqueeze(-1)), -127, 127).to(torch.int8).reshape(E, N, K).contiguous()
    sc_p = sc.view(E, N // 64, 64, K // 128).transpose(-2, -1).contiguous()
    return q, sc_p


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def run_parity_checks(mod) -> dict:
    torch.manual_seed(42)
    checks = {}

    # 1. Dense linear BF16 & INT8-G128 vs PyTorch F.linear
    for m in (1, 4, 16, 64):
        x = torch.randn(m, 1024, dtype=torch.bfloat16)
        w = torch.randn(512, 1024, dtype=torch.bfloat16)
        ref = F.linear(x.float(), w.float())
        w_bf = torch.ops.glm5_tp2.pack_bf16_vnni2_2d(w)
        y_bf = torch.ops.glm5_tp2.bf16_linear_amx(x, w_bf)
        q_i8, s_i8 = quant_g128_i8(w.float())
        w_i8 = torch.ops.glm5_tp2.pack_int8_vnni4_2d(q_i8)
        y_i8 = torch.ops.glm5_tp2.int8_g128_linear_amx(x, w_i8, s_i8)
        c_bf = cos_sim(y_bf, ref)
        c_i8 = cos_sim(y_i8, ref)
        assert c_bf >= 0.9999, f"bf16_linear_amx parity failed at M={m}: cos={c_bf}"
        assert c_i8 >= 0.9990, f"int8_g128_linear_amx parity failed at M={m}: cos={c_i8}"
        checks[f"linear_M{m}"] = {"bf16_cos": round(c_bf, 6), "int8_cos": round(c_i8, 6)}

    # 2. MoE BF16 vs INT8-G128 vs INT8-G128-EP (small inter=128, full E=288)
    m_moe, h_moe, inter_moe = 8, 512, 128
    x_m = torch.randn(m_moe, h_moe, dtype=torch.bfloat16) * 0.2
    router = torch.randn(288, h_moe, dtype=torch.float32) * 0.1
    bias = torch.zeros(288, dtype=torch.float32)
    w13_f = torch.randn(288, 2 * inter_moe, h_moe, dtype=torch.bfloat16) * 0.05
    w2_f = torch.randn(288, h_moe, inter_moe, dtype=torch.bfloat16) * 0.05
    sw13_f = torch.randn(2 * inter_moe, h_moe, dtype=torch.bfloat16) * 0.05
    sw2_f = torch.randn(h_moe, inter_moe, dtype=torch.bfloat16) * 0.05

    y_moe_bf = torch.ops.glm5_tp2.moe_parexp_bf16(
        x_m, router, bias,
        torch.ops.glm5_tp2.pack_bf16_vnni2_3d(w13_f),
        torch.ops.glm5_tp2.pack_bf16_vnni2_3d(w2_f),
        torch.ops.glm5_tp2.pack_bf16_vnni2_2d(sw13_f),
        torch.ops.glm5_tp2.pack_bf16_vnni2_2d(sw2_f),
    )
    q13, s13 = quant_g128_i8_3d(w13_f.float())
    q2, s2 = quant_g128_i8_3d(w2_f.float())
    sq13, ss13 = quant_g128_i8(sw13_f.float())
    sq2, ss2 = quant_g128_i8(sw2_f.float())
    p_w13 = torch.ops.glm5_tp2.pack_int8_vnni4_3d(q13)
    p_w2 = torch.ops.glm5_tp2.pack_int8_vnni4_3d(q2)
    p_sw13 = torch.ops.glm5_tp2.pack_int8_vnni4_2d(sq13)
    p_sw2 = torch.ops.glm5_tp2.pack_int8_vnni4_2d(sq2)

    y_moe_i8 = torch.ops.glm5_tp2.moe_parexp_int8_g128(
        x_m, router, bias, p_w13, s13, p_w2, s2, p_sw13, ss13, p_sw2, ss2
    )
    y_moe_ep = torch.ops.glm5_tp2.moe_parexp_int8_g128_ep(
        x_m, router, bias, p_w13, s13, p_w2, s2, p_sw13, ss13, p_sw2, ss2, 0, 288
    )
    c_moe_bf_i8 = cos_sim(y_moe_bf, y_moe_i8)
    c_moe_i8_ep = cos_sim(y_moe_i8, y_moe_ep)
    assert c_moe_bf_i8 >= 0.998, f"moe BF16 vs INT8 parity failed: cos={c_moe_bf_i8}"
    assert c_moe_i8_ep >= 0.99999, f"moe INT8 vs INT8-EP parity failed: cos={c_moe_i8_ep}"
    checks["moe_parity"] = {"bf16_vs_int8_cos": round(c_moe_bf_i8, 6), "int8_vs_ep_cos": round(c_moe_i8_ep, 6)}

    # 3. KDA gated norm vs PyTorch reference
    x_gn = torch.randn(1, 16, 64, 128, dtype=torch.bfloat16)
    g_gn = torch.randn(1, 16, 64, 128, dtype=torch.bfloat16)
    nw = torch.randn(128, dtype=torch.bfloat16)
    y_gn = torch.ops.glm5_tp2.kda_gated_norm_tp(x_gn, g_gn, nw, 1e-6)
    xf = x_gn.float()
    ref_gn = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * nw.float() * torch.sigmoid(g_gn.float())).bfloat16()
    c_gn = cos_sim(y_gn, ref_gn)
    assert c_gn >= 0.9999, f"kda_gated_norm_tp parity failed: cos={c_gn}"
    checks["kda_gated_norm_cos"] = round(c_gn, 6)

    # 4. KDA decode + fused decode_gated_norm vs PyTorch reference
    m_k, H, D = 4, 8, 128
    C = 3 * H * D
    mq = torch.randn(m_k, C, dtype=torch.bfloat16)
    a_t = torch.randn(m_k, H * D, dtype=torch.bfloat16)
    b_t = torch.randn(m_k, H, dtype=torch.bfloat16)
    conv_w = torch.randn(C, 4, dtype=torch.float32) * 0.2
    a_log = torch.randn(H, dtype=torch.float32) * 0.2
    dt_bias = torch.randn(H * D, dtype=torch.float32) * 0.1
    cs0 = torch.randn(m_k + 2, C, 3, dtype=torch.bfloat16) * 0.2
    ts0 = torch.randn(m_k + 2, H, D, D, dtype=torch.float32) * 0.1
    slots = torch.arange(m_k, dtype=torch.int64)

    cs1, ts1 = cs0.clone(), ts0.clone()
    y_kda = torch.ops.glm5_tp2.kda_decode_tp(mq, a_t, b_t, conv_w, a_log, dt_bias, cs1, ts1, slots)
    # Reference
    cs_r, ts_r = cs0.clone(), ts0.clone()
    y_ref = torch.zeros(1, m_k, H, D, dtype=torch.bfloat16)
    for r in range(m_k):
        cat = torch.cat([cs_r[r], mq[r].unsqueeze(-1)], dim=-1).float()
        cv = (cat * conv_w).sum(dim=-1)
        cs_r[r] = cat[:, 1:].bfloat16()
        sv = F.silu(cv).bfloat16().float()
        q = sv[:H * D].view(H, D)
        k = sv[H * D:2 * H * D].view(H, D)
        v = sv[2 * H * D:].view(H, D)
        q = q / torch.sqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6) / math.sqrt(128.0)
        k = k / torch.sqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
        al_e = torch.exp(a_log).unsqueeze(-1)
        g = -5.0 * torch.sigmoid(al_e * (a_t[r].view(H, D).float() + dt_bias.view(H, D)))
        gexp = torch.exp(g)
        beta = torch.sigmoid(b_t[r].float()).view(H, 1)
        S = ts_r[r] * gexp.unsqueeze(1)
        pred = (S * k.unsqueeze(1)).sum(dim=-1)
        delta = (v - pred) * beta
        S = S + delta.unsqueeze(-1) * k.unsqueeze(1)
        ts_r[r] = S
        y_ref[0, r] = (S * q.unsqueeze(1)).sum(dim=-1).bfloat16()
    c_kda_y = cos_sim(y_kda, y_ref)
    c_kda_s = cos_sim(ts1[:m_k], ts_r[:m_k])
    assert c_kda_y >= 0.9999 and c_kda_s >= 0.9999, f"kda_decode_tp parity failed: y={c_kda_y}, s={c_kda_s}"

    # Verify fused kda_decode_gated_norm_tp matches kda_decode_tp + kda_gated_norm_tp
    cs2, ts2 = cs0.clone(), ts0.clone()
    fused_in = torch.cat([mq, b_t], dim=-1).contiguous()
    gate_k = torch.randn(m_k, H * D, dtype=torch.bfloat16)
    y_fused = torch.ops.glm5_tp2.kda_decode_gated_norm_tp(
        fused_in, a_t, gate_k, nw, 1e-6, conv_w, a_log, dt_bias, cs2, ts2, slots
    )
    y_unfused = torch.ops.glm5_tp2.kda_gated_norm_tp(y_kda, gate_k.view(1, m_k, H, D), nw, 1e-6).view(m_k, H * D)
    c_fused = cos_sim(y_fused, y_unfused)
    assert c_fused >= 0.9999, f"kda_decode_gated_norm_tp parity failed: cos={c_fused}"
    checks["kda_decode"] = {"y_cos": round(c_kda_y, 6), "state_cos": round(c_kda_s, 6), "fused_cos": round(c_fused, 6)}
    print("PARITY PASS:", json.dumps(checks), flush=True)
    return checks


def main() -> None:
    only_parity = "--parity-only" in sys.argv
    out_path = Path(os.environ.get("GLM5_OP_OUT", str(ROOT / "plugin/validate/results/glm5_bf16_int8_standalone.json")))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(ROOT / "plugin"))
    from intel_cpu_models import _glm5_ckernels as gck
    gck.load_ops()
    parity = run_parity_checks(None)
    if only_parity:
        return

    # Full GLM-5.3-Flash 1-socket layer shapes
    H_dim, Inter_lin = 4096, 12288
    E_moe, TopK, Inter_moe = 288, 8, 2048
    H_kda, D_kda = 64, 128
    C_kda = 3 * H_kda * D_kda

    print("Allocating & prepacking GLM-5.3-Flash full-layer BF16 + INT8 weights...", flush=True)
    # Dense Linear [12288, 4096]
    w_lin_bf_raw = torch.randn(Inter_lin, H_dim, dtype=torch.bfloat16) * 0.02
    w_lin_bf = torch.ops.glm5_tp2.pack_bf16_vnni2_2d(w_lin_bf_raw)
    q_lin_i8, s_lin_i8 = quant_g128_i8(w_lin_bf_raw.float())
    w_lin_i8 = torch.ops.glm5_tp2.pack_int8_vnni4_2d(q_lin_i8)
    del w_lin_bf_raw, q_lin_i8

    # MoE [288, 2*2048, 4096] & [288, 4096, 2048] + shared
    router = torch.randn(E_moe, H_dim, dtype=torch.float32) * 0.05
    bias = torch.zeros(E_moe, dtype=torch.float32)
    # Allocate in BF16 and INT8 directly to save RAM/time
    w13_bf = torch.empty((E_moe, (2 * Inter_moe) // 64, H_dim // 2, 64, 2), dtype=torch.bfloat16).uniform_(-0.02, 0.02)
    w2_bf = torch.empty((E_moe, H_dim // 64, Inter_moe // 2, 64, 2), dtype=torch.bfloat16).uniform_(-0.02, 0.02)
    sw13_bf = torch.empty(((2 * Inter_moe) // 64, H_dim // 2, 64, 2), dtype=torch.bfloat16).uniform_(-0.02, 0.02)
    sw2_bf = torch.empty((H_dim // 64, Inter_moe // 2, 64, 2), dtype=torch.bfloat16).uniform_(-0.02, 0.02)

    w13_i8 = torch.randint(-64, 64, (E_moe, (2 * Inter_moe) // 64, H_dim // 4, 64, 4), dtype=torch.int8)
    s13_i8 = torch.full((E_moe, (2 * Inter_moe) // 64, H_dim // 128, 64), 0.001, dtype=torch.float32)
    w2_i8 = torch.randint(-64, 64, (E_moe, H_dim // 64, Inter_moe // 4, 64, 4), dtype=torch.int8)
    s2_i8 = torch.full((E_moe, H_dim // 64, Inter_moe // 128, 64), 0.001, dtype=torch.float32)
    sw13_i8 = torch.randint(-64, 64, ((2 * Inter_moe) // 64, H_dim // 4, 64, 4), dtype=torch.int8)
    ss13_i8 = torch.full(((2 * Inter_moe) // 64, H_dim // 128, 64), 0.001, dtype=torch.float32)
    sw2_i8 = torch.randint(-64, 64, (H_dim // 64, Inter_moe // 4, 64, 4), dtype=torch.int8)
    ss2_i8 = torch.full((H_dim // 64, Inter_moe // 128, 64), 0.001, dtype=torch.float32)

    # KDA weights
    conv_w = torch.randn(C_kda, 4, dtype=torch.float32) * 0.2
    a_log = torch.randn(H_kda, dtype=torch.float32) * 0.2
    dt_bias = torch.randn(H_kda * D_kda, dtype=torch.float32) * 0.1
    norm_w = torch.ones(D_kda, dtype=torch.bfloat16)

    # mHC weights
    mhc_fn = torch.randn(24, 16384, dtype=torch.float32) * 0.01
    mhc_sc = torch.ones(3, dtype=torch.float32)
    mhc_base = torch.zeros(24, dtype=torch.float32)
    mhc_norm = torch.ones(H_dim, dtype=torch.bfloat16)

    results = {
        "node": socket.gethostname(),
        "job": os.environ.get("SLURM_JOB_ID", "local"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
        "parity": parity,
        "M_sweep": {},
    }

    it_map = {1: 15, 2: 15, 4: 15, 8: 11, 16: 9, 32: 7, 64: 5}
    for m in MS:
        it = it_map[m]
        x_h = torch.randn(m, H_dim, dtype=torch.bfloat16) * 0.1

        # Count distinct active routed experts for exact DRAM byte accounting
        logits = F.linear(x_h.float(), router)
        scores = torch.sigmoid(logits) + bias
        topk_ids = torch.topk(scores, TopK, dim=-1).indices
        e_dist = int(topk_ids.unique().numel())

        # 1. MoE BF16 vs INT8
        us_moe_bf = tstream(
            torch.ops.glm5_tp2.moe_parexp_bf16,
            (x_h, router, bias, w13_bf, w2_bf, sw13_bf, sw2_bf),
            it=it,
        )
        us_moe_i8 = tstream(
            torch.ops.glm5_tp2.moe_parexp_int8_g128,
            (x_h, router, bias, w13_i8, s13_i8, w2_i8, s2_i8, sw13_i8, ss13_i8, sw2_i8, ss2_i8),
            it=it,
        )
        # Active weight bytes (e_dist routed + 1 shared) * 3 * 4096 * 2048 * (2B or 1B)
        moe_elems = (e_dist + 1) * 3 * H_dim * Inter_moe
        moe_bf_bytes = moe_elems * 2
        moe_i8_bytes = moe_elems * 1 + (e_dist + 1) * (2 * Inter_moe * (H_dim // 128) + H_dim * (Inter_moe // 128)) * 4
        moe_flops = m * (TopK + 1) * 6 * H_dim * Inter_moe

        # 2. Dense Linear (4096 -> 12288) Authored BF16 AMX vs INT8 AMX (single OpenMP runtime)
        us_lin_bf = tstream(torch.ops.glm5_tp2.bf16_linear_amx, (x_h, w_lin_bf), it=it)
        us_lin_i8 = tstream(torch.ops.glm5_tp2.int8_g128_linear_amx, (x_h, w_lin_i8, s_lin_i8), it=it)
        lin_bf_bytes = Inter_lin * H_dim * 2 + m * (H_dim + Inter_lin) * 2
        lin_i8_bytes = Inter_lin * H_dim * 1 + Inter_lin * (H_dim // 128) * 4 + m * (H_dim + Inter_lin) * 2
        lin_flops = 2 * m * Inter_lin * H_dim

        # 3. KDA Decode Fused (conv + gates + recurrence + gated norm)
        fused_in = torch.randn(m, C_kda + H_kda, dtype=torch.bfloat16) * 0.1
        a_t = torch.randn(m, H_kda * D_kda, dtype=torch.bfloat16) * 0.1
        gate_k = torch.randn(m, H_kda * D_kda, dtype=torch.bfloat16) * 0.1
        cs = torch.zeros(m + 4, C_kda, 3, dtype=torch.bfloat16)
        ts = torch.zeros(m + 4, H_kda, D_kda, D_kda, dtype=torch.float32)
        slots = torch.arange(m, dtype=torch.int64)
        us_kda_fused = tstream(
            torch.ops.glm5_tp2.kda_decode_gated_norm_tp,
            (fused_in, a_t, gate_k, norm_w, 1e-6, conv_w, a_log, dt_bias, cs, ts, slots),
            it=it,
        )
        # Active FP32 temporal state R+W + BF16 conv state R+W + gate/output
        kda_bytes = m * (2 * H_kda * D_kda * D_kda * 4 + 2 * C_kda * 3 * 2 + 4 * H_kda * D_kda * 2)

        # 4. KDA Conv + Gates standalone
        mq = fused_in[:, :C_kda].contiguous()
        b_t = fused_in[:, C_kda:].contiguous()
        us_kda_conv = tstream(
            torch.ops.glm5_tp2.kda_decode_tp,
            (mq, a_t, b_t, conv_w, a_log, dt_bias, cs, ts, slots),
            it=it,
        )

        # 5. KDA Gated RMSNorm standalone
        x_gn = torch.randn(1, m, H_kda, D_kda, dtype=torch.bfloat16)
        g_gn = torch.randn(1, m, H_kda, D_kda, dtype=torch.bfloat16)
        us_gn = tstream(torch.ops.glm5_tp2.kda_gated_norm_tp, (x_gn, g_gn, norm_w, 1e-6), it=it)
        gn_bytes = m * H_kda * D_kda * 2 * 3  # read x, read gate, write y

        # 6. mHC Pre
        x_mhc = torch.randn(m, 16384, dtype=torch.bfloat16) * 0.1
        us_mhc = tstream(torch.ops.glm5_tp2.mhc_pre_v2, (x_mhc, mhc_fn, mhc_sc, mhc_base, mhc_norm), it=it)
        mhc_bytes = m * (16384 + 4096) * 2 + 24 * 16384 * 4

        row = {
            "e_dist": e_dist,
            "moe_bf16": {
                "us": round(us_moe_bf, 2),
                "bytes": moe_bf_bytes,
                "flops": moe_flops,
                "bw_gbs": round(moe_bf_bytes / (us_moe_bf * 1e3), 2),
                "gflops": round(moe_flops / (us_moe_bf * 1e3), 2),
            },
            "moe_int8": {
                "us": round(us_moe_i8, 2),
                "bytes": moe_i8_bytes,
                "flops": moe_flops,
                "bw_gbs": round(moe_i8_bytes / (us_moe_i8 * 1e3), 2),
                "gflops": round(moe_flops / (us_moe_i8 * 1e3), 2),
                "speedup_vs_bf16": round(us_moe_bf / us_moe_i8, 2),
            },
            "linear_bf16": {
                "us": round(us_lin_bf, 2),
                "bytes": lin_bf_bytes,
                "flops": lin_flops,
                "bw_gbs": round(lin_bf_bytes / (us_lin_bf * 1e3), 2),
                "gflops": round(lin_flops / (us_lin_bf * 1e3), 2),
            },
            "linear_int8": {
                "us": round(us_lin_i8, 2),
                "bytes": lin_i8_bytes,
                "flops": lin_flops,
                "bw_gbs": round(lin_i8_bytes / (us_lin_i8 * 1e3), 2),
                "gflops": round(lin_flops / (us_lin_i8 * 1e3), 2),
                "speedup_vs_bf16": round(us_lin_bf / us_lin_i8, 2),
            },
            "kda_decode_fused": {
                "us": round(us_kda_fused, 2),
                "bytes": kda_bytes,
                "bw_gbs": round(kda_bytes / (us_kda_fused * 1e3), 2),
            },
            "kda_conv_gates": {
                "us": round(us_kda_conv, 2),
                "bytes": kda_bytes,
                "bw_gbs": round(kda_bytes / (us_kda_conv * 1e3), 2),
            },
            "kda_gated_norm": {
                "us": round(us_gn, 2),
                "bytes": gn_bytes,
                "bw_gbs": round(gn_bytes / (us_gn * 1e3), 2),
            },
            "mhc_pre": {
                "us": round(us_mhc, 2),
                "bytes": mhc_bytes,
                "bw_gbs": round(mhc_bytes / (us_mhc * 1e3), 2),
            },
        }
        results["M_sweep"][str(m)] = row
        print(
            f"M={m:2d} (E={e_dist:3d}) | MoE BF16={us_moe_bf/1e3:6.2f}ms ({row['moe_bf16']['bw_gbs']:5.1f} GB/s) "
            f"INT8={us_moe_i8/1e3:6.2f}ms ({row['moe_int8']['bw_gbs']:5.1f} GB/s, {row['moe_int8']['speedup_vs_bf16']}x) | "
            f"Lin BF16={us_lin_bf:6.1f}us ({row['linear_bf16']['bw_gbs']:5.1f} GB/s) I8={us_lin_i8:6.1f}us ({row['linear_int8']['speedup_vs_bf16']}x) | "
            f"KDA={us_kda_fused/1e3:5.2f}ms ({row['kda_decode_fused']['bw_gbs']:5.1f} GB/s) | "
            f"GN={us_gn:5.1f}us | mHC={us_mhc:5.1f}us",
            flush=True,
        )

    # Prefill Operating Point: M = 1024 tokens (matching Nemotron 1B Prefill group)
    M_pre = 1024
    x_pre = torch.randn(M_pre, H_dim, dtype=torch.bfloat16) * 0.1
    us_pre_lin_bf = tstream(torch.ops.glm5_tp2.bf16_linear_amx, (x_pre, w_lin_bf), it=7)
    us_pre_lin_i8 = tstream(torch.ops.glm5_tp2.int8_g128_linear_amx, (x_pre, w_lin_i8, s_lin_i8), it=7)
    pre_lin_flops = 2 * M_pre * Inter_lin * H_dim
    pre_lin_bf_bytes = Inter_lin * H_dim * 2 + M_pre * (H_dim + Inter_lin) * 2
    pre_lin_i8_bytes = Inter_lin * H_dim * 1 + Inter_lin * (H_dim // 128) * 4 + M_pre * (H_dim + Inter_lin) * 2

    x_gn_p = torch.randn(1, M_pre, H_kda, D_kda, dtype=torch.bfloat16)
    g_gn_p = torch.randn(1, M_pre, H_kda, D_kda, dtype=torch.bfloat16)
    us_pre_gn = tstream(torch.ops.glm5_tp2.kda_gated_norm_tp, (x_gn_p, g_gn_p, norm_w, 1e-6), it=9)
    pre_gn_bytes = M_pre * H_kda * D_kda * 2 * 3

    x_mhc_p = torch.randn(M_pre, 16384, dtype=torch.bfloat16) * 0.1
    us_pre_mhc = tstream(torch.ops.glm5_tp2.mhc_pre_v2, (x_mhc_p, mhc_fn, mhc_sc, mhc_base, mhc_norm), it=9)
    pre_mhc_bytes = M_pre * (16384 + 4096) * 2 + 24 * 16384 * 4

    # KDA Prefill varlen: B=4 seqs x S=256 = 1024 tokens (256 tasks across H=64 heads)
    fused_p = torch.randn(M_pre, C_kda + H_kda, dtype=torch.bfloat16) * 0.1
    a_p = torch.randn(M_pre, H_kda * D_kda, dtype=torch.bfloat16) * 0.1
    gate_p = torch.randn(M_pre, H_kda * D_kda, dtype=torch.bfloat16) * 0.1
    cs_p = torch.zeros(8, C_kda, 3, dtype=torch.bfloat16)
    ts_p = torch.zeros(8, H_kda, D_kda, D_kda, dtype=torch.float32)
    cu_p = torch.tensor([0, 256, 512, 768, 1024], dtype=torch.int64)
    sl_p = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
    us_pre_kda = tstream(
        torch.ops.glm5_tp2.kda_prefill_varlen_tp,
        (fused_p, a_p, gate_p, norm_w, 1e-6, conv_w, a_log, dt_bias, cs_p, ts_p, cu_p, sl_p),
        it=5,
    )
    # 5 FLOPs/elem per token over S[H, D, D] (decay + dot + update + out_dot) = 7 * M * H * D * D
    pre_kda_flops = 7 * M_pre * H_kda * D_kda * D_kda

    results["Prefill_M1024"] = {
        "linear_bf16": {
            "us": round(us_pre_lin_bf, 2),
            "bytes": pre_lin_bf_bytes,
            "flops": pre_lin_flops,
            "gflops": round(pre_lin_flops / (us_pre_lin_bf * 1e3), 2),
            "tflops": round(pre_lin_flops / (us_pre_lin_bf * 1e6), 2),
        },
        "linear_int8": {
            "us": round(us_pre_lin_i8, 2),
            "bytes": pre_lin_i8_bytes,
            "flops": pre_lin_flops,
            "gflops": round(pre_lin_flops / (us_pre_lin_i8 * 1e3), 2),
            "tflops": round(pre_lin_flops / (us_pre_lin_i8 * 1e6), 2),
        },
        "kda_gated_norm": {
            "us": round(us_pre_gn, 2),
            "bytes": pre_gn_bytes,
            "bw_gbs": round(pre_gn_bytes / (us_pre_gn * 1e3), 2),
        },
        "mhc_pre": {
            "us": round(us_pre_mhc, 2),
            "bytes": pre_mhc_bytes,
            "bw_gbs": round(pre_mhc_bytes / (us_pre_mhc * 1e3), 2),
        },
        "kda_prefill_varlen": {
            "us": round(us_pre_kda, 2),
            "flops": pre_kda_flops,
            "gflops": round(pre_kda_flops / (us_pre_kda * 1e3), 2),
        },
    }
    print(
        f"PREFILL M=1024 | Lin BF16={us_pre_lin_bf/1e3:.2f}ms ({results['Prefill_M1024']['linear_bf16']['tflops']:.1f} TF/s) "
        f"Lin INT8={us_pre_lin_i8/1e3:.2f}ms ({results['Prefill_M1024']['linear_int8']['tflops']:.1f} TF/s) | "
        f"GN={us_pre_gn:.1f}us ({results['Prefill_M1024']['kda_gated_norm']['bw_gbs']:.1f} GB/s) | "
        f"mHC={us_pre_mhc:.1f}us ({results['Prefill_M1024']['mhc_pre']['bw_gbs']:.1f} GB/s) | "
        f"KDA_pre={us_pre_kda/1e3:.2f}ms ({results['Prefill_M1024']['kda_prefill_varlen']['gflops']:.1f} GF/s)",
        flush=True,
    )

    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"WROTE {out_path}", flush=True)


if __name__ == "__main__":
    main()
