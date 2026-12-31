#!/usr/bin/env python3
"""Generate Nemotron-format GLM-5.3-Flash standalone kernel charts (BF16 EMR vs GNR-AP + AMX-INT8).

Matches docs/nemotron-cascade3-kernel-performance.md:
  1A: glm5_bf16_eff_msweep_v2.png   — M=1..64 % Roofline Efficiency Line Graph (EMR BF16)
  1B: glm5_bf16_best_emr_gnr_v1.png — Unified M-only Horizontal Bar Chart (Decode [M=64] | Prefill [M=1024]): EMR vs GNR-AP
  2:  glm5_bf16_int8_4bar_v2.png    — 4-bar/kernel Roofline Efficiency (EMR BF16, EMR INT8, GNR BF16, GNR INT8)
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RDIR = ROOT / "plugin/validate/results"
PLOTS = ROOT / "docs/plots/glm5"
PLOTS.mkdir(parents=True, exist_ok=True)

# 1-socket calibrated ceilings (exact same hardware constants as Nemotron Cascade-3)
EMR_DRAM = 291.3    # GB/s cold STREAM DDR5-5600 (64c, 8 ch)
GNR_DRAM = 630.7    # GB/s cold STREAM MRDIMM-8800 (128c, 12 ch = 2.16x EMR)
EMR_BF16_TF = 49.5  # TF/s BF16 AMX (1-socket 64c)
GNR_BF16_TF = 99.0  # TF/s BF16 AMX (1-socket 128c)
EMR_FP32_GF = 3860.0
GNR_FP32_GF = 7720.0
MS = ["1", "2", "4", "8", "16", "32", "64"]


def render(svg: str, stem: str) -> None:
    svg_p = PLOTS / f"{stem}.svg"
    png_p = PLOTS / f"{stem}.png"
    svg_p.write_text(svg)
    subprocess.run(["rsvg-convert", "-w", "2200", "-o", str(png_p), str(svg_p)], check=True)
    print(f"WROTE {png_p}")


def best_gnr_entry(gnr_96: dict, gnr_reps: list[dict], section: str, key: str, m: str | None = None):
    """Pick the higher 1-socket aggregate throughput between 96c interleaved and 3x40c SNC-3 local replicas."""
    e96 = gnr_96[section][m][key] if m else gnr_96[section][key]
    bw96 = e96.get("bw_gbs", 0.0)
    gf96 = e96.get("gflops", 0.0)
    if not gnr_reps:
        return e96, "96c-intlv", 1

    # 3x concurrent 1-SNC3 local replicas = 1 full socket (120c, 12 MRDIMM ch)
    rep_entries = [r[section][m][key] if m else r[section][key] for r in gnr_reps]
    agg_bw = sum(r.get("bw_gbs", 0.0) for r in rep_entries)
    agg_gf = sum(r.get("gflops", 0.0) for r in rep_entries)
    agg_tf = sum(r.get("tflops", 0.0) for r in rep_entries)
    med_us = sorted(r["us"] for r in rep_entries)[len(rep_entries) // 2]
    eff_us = med_us / len(rep_entries)  # effective 1-socket time per unit work

    if (agg_bw > bw96 and bw96 > 0) or (agg_gf > gf96 and bw96 == 0):
        merged = dict(rep_entries[0])
        merged["us_per_replica"] = med_us
        merged["us_eff"] = eff_us
        merged["bw_gbs"] = round(agg_bw, 1)
        merged["gflops"] = round(agg_gf, 1)
        merged["tflops"] = round(agg_tf, 2)
        return merged, "3xSNC3", len(rep_entries)
    e96_c = dict(e96)
    e96_c["us_eff"] = e96["us"]
    return e96_c, "96c-intlv", 1


def fmt_us(us: float) -> str:
    return f"{us/1e3:.1f}ms" if us >= 1000.0 else f"{us:.0f}us"


def build_1a_msweep(emr: dict) -> None:
    W, H = 1040, 440
    L, R, T, B = 68, 250, 74, 54
    PW, PH = W - L - R, H - T - B
    xpx = lambda idx: L + (idx / (len(MS) - 1)) * PW
    ypx = lambda pct: T + PH * (1.0 - min(pct, 108.0) / 108.0)

    series = [
        ("Routed MoE BF16 (288E, top-8)", "moe_bf16", "#2563eb"),
        ("Routed MoE AMX-INT8 (W8A8)", "moe_int8", "#7c3aed"),
        ("KDA Decode Fused (FP32 state)", "kda_decode_fused", "#0d9488"),
        ("Dense Linear BF16 (AMX)", "linear_bf16", "#d97706"),
        ("mHC Pre (H=4096)", "mhc_pre", "#dc2626"),
    ]

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#ffffff;font-family:Inter,Arial,sans-serif">',
        f'  <rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'  <text x="{W/2}" y="28" text-anchor="middle" font-size="18" font-weight="700" fill="#0f172a">Section 1 (BF16 &amp; INT8) — Kernel Roofline Efficiency Across M = 1..64 (EMR)</text>',
        f'  <text x="{W/2}" y="48" text-anchor="middle" font-size="11.5" fill="#475569">1-Socket EMR (Xeon 8592+, 64c, 291.3 GB/s cold STREAM) · Cold-cache medians (*L3-assisted capped at 100%)</text>',
    ]
    for tick in (0, 25, 50, 75, 100):
        yt = ypx(tick)
        col = "#dc2626" if tick == 100 else "#e2e8f0"
        dash = 'stroke-dasharray="6,4" stroke-width="1.8"' if tick == 100 else 'stroke-width="1"'
        lines.append(f'  <line x1="{L}" y1="{yt:.1f}" x2="{L+PW}" y2="{yt:.1f}" stroke="{col}" {dash}/>')
        lines.append(f'  <text x="{L-10}" y="{yt+4:.1f}" text-anchor="end" font-size="11" fill="#334155">{tick}%</text>')
    for idx, m in enumerate(MS):
        xm = xpx(idx)
        lines.append(f'  <line x1="{xm:.1f}" y1="{T}" x2="{xm:.1f}" y2="{T+PH}" stroke="#f1f5f9" stroke-width="1"/>')
        lines.append(f'  <text x="{xm:.1f}" y="{T+PH+20}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#1e293b">M={m}</text>')
    lines.append(f'  <text x="18" y="{T+PH/2:.1f}" transform="rotate(-90 18 {T+PH/2:.1f})" text-anchor="middle" font-size="12" font-weight="600" fill="#0f172a">% of 1-Socket EMR DRAM Roofline</text>')

    for label, key, col in series:
        pts = []
        for idx, m in enumerate(MS):
            pct = min(100.0, emr["M_sweep"][m][key]["bw_gbs"] / EMR_DRAM * 100.0)
            pts.append((xpx(idx), ypx(pct), pct))
        poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
        lines.append(f'  <polyline fill="none" stroke="{col}" stroke-width="2.6" points="{poly}"/>')
        for idx, (x, y, pct) in enumerate(pts):
            lines.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>')
            if idx == len(pts) - 1:
                lines.append(f'  <text x="{x+7:.1f}" y="{y+4:.1f}" font-size="10" font-weight="700" fill="{col}">{pct:.0f}%</text>')

    ly0 = T + 18
    lines.append(f'  <text x="{L+PW+14}" y="{ly0}" font-size="11.5" font-weight="700" fill="#0f172a">GLM-5.3 Kernels (EMR 64c)</text>')
    for idx, (label, _, col) in enumerate(series):
        ly = ly0 + 26 + idx * 26
        lines.append(f'  <line x1="{L+PW+14}" y1="{ly-4}" x2="{L+PW+32}" y2="{ly-4}" stroke="{col}" stroke-width="3"/>')
        lines.append(f'  <text x="{L+PW+38}" y="{ly}" font-size="10.5" fill="#1e293b">{label}</text>')
    lines.append("</svg>")
    render("\n".join(lines), "glm5_bf16_eff_msweep_v3")


def build_1b_nemotron_bar(emr: dict, gnr_96: dict, gnr_reps: list[dict]) -> None:
    em64 = emr["M_sweep"]["64"]
    emp = emr["Prefill_M1024"]

    g_moe, g_moe_tag, _ = best_gnr_entry(gnr_96, gnr_reps, "M_sweep", "moe_bf16", "64")
    g_kda, g_kda_tag, _ = best_gnr_entry(gnr_96, gnr_reps, "M_sweep", "kda_decode_fused", "64")
    g_lin, g_lin_tag, _ = best_gnr_entry(gnr_96, gnr_reps, "M_sweep", "linear_bf16", "64")

    gp_gn, gp_gn_tag, _ = best_gnr_entry(gnr_96, gnr_reps, "Prefill_M1024", "kda_gated_norm")
    gp_mhc, gp_mhc_tag, _ = best_gnr_entry(gnr_96, gnr_reps, "Prefill_M1024", "mhc_pre")
    gp_lin, gp_lin_tag, _ = best_gnr_entry(gnr_96, gnr_reps, "Prefill_M1024", "linear_bf16")

    def sp_str(e_val: float, g_val: float) -> str:
        return f"{g_val / max(e_val, 1e-6):.2f}x"

    bar_rows = [
        # --- Decode group [M=64] ---
        ("Routed MoE BF16 [M=64]",
         min(100.0, em64["moe_bf16"]["bw_gbs"] / EMR_DRAM * 100.0),
         f"{em64['moe_bf16']['bw_gbs']:.0f} GB/s ({fmt_us(em64['moe_bf16']['us'])})",
         min(100.0, g_moe["bw_gbs"] / GNR_DRAM * 100.0),
         f"{g_moe['bw_gbs']:.0f} GB/s ({g_moe_tag}, {sp_str(em64['moe_bf16']['bw_gbs'], g_moe['bw_gbs'])})"),
        ("KDA Decode Fused [M=64]",
         min(100.0, em64["kda_decode_fused"]["bw_gbs"] / EMR_DRAM * 100.0),
         f"{em64['kda_decode_fused']['bw_gbs']:.0f} GB/s ({fmt_us(em64['kda_decode_fused']['us'])})",
         min(100.0, g_kda["bw_gbs"] / GNR_DRAM * 100.0),
         f"{g_kda['bw_gbs']:.0f} GB/s ({g_kda_tag}, {sp_str(em64['kda_decode_fused']['bw_gbs'], g_kda['bw_gbs'])})"),
        ("Dense Linear BF16 [M=64]",
         min(100.0, em64["linear_bf16"]["bw_gbs"] / EMR_DRAM * 100.0),
         f"{em64['linear_bf16']['bw_gbs']:.0f} GB/s ({fmt_us(em64['linear_bf16']['us'])})",
         min(100.0, g_lin["bw_gbs"] / GNR_DRAM * 100.0),
         f"{g_lin['bw_gbs']:.0f} GB/s ({g_lin_tag}, {sp_str(em64['linear_bf16']['bw_gbs'], g_lin['bw_gbs'])})"),
        # --- Prefill group [M=1024] ---
        ("KDA Gated RMSNorm [M=1024]",
         min(100.0, emp["kda_gated_norm"]["bw_gbs"] / EMR_DRAM * 100.0),
         f"{emp['kda_gated_norm']['bw_gbs']:.0f} GB/s ({fmt_us(emp['kda_gated_norm']['us'])})",
         min(100.0, gp_gn["bw_gbs"] / GNR_DRAM * 100.0),
         f"{gp_gn['bw_gbs']:.0f} GB/s ({gp_gn_tag}, {sp_str(emp['kda_gated_norm']['bw_gbs'], gp_gn['bw_gbs'])})"),
        ("mHC Pre [M=1024]",
         min(100.0, emp["mhc_pre"]["bw_gbs"] / EMR_DRAM * 100.0),
         f"{emp['mhc_pre']['bw_gbs']:.0f} GB/s ({fmt_us(emp['mhc_pre']['us'])})",
         min(100.0, gp_mhc["bw_gbs"] / GNR_DRAM * 100.0),
         f"{gp_mhc['bw_gbs']:.0f} GB/s ({gp_mhc_tag}, {sp_str(emp['mhc_pre']['bw_gbs'], gp_mhc['bw_gbs'])})"),
        ("Dense Linear BF16 [M=1024]",
         min(100.0, emp["linear_bf16"]["tflops"] / EMR_BF16_TF * 100.0),
         f"{emp['linear_bf16']['tflops']:.1f} TF/s ({fmt_us(emp['linear_bf16']['us'])})",
         min(100.0, gp_lin["tflops"] / GNR_BF16_TF * 100.0),
         f"{gp_lin['tflops']:.1f} TF/s ({gp_lin_tag}, {sp_str(emp['linear_bf16']['tflops'], gp_lin['tflops'])})"),
    ]

    W2, H2 = 1140, 540
    L2, R2, T2, B2 = 275, 290, 82, 70
    PW2, MAX_X = W2 - L2 - R2, 110.0
    RH2 = (H2 - T2 - B2 - 22) / len(bar_rows)
    x2 = lambda pct: L2 + (min(pct, MAX_X) / MAX_X) * PW2

    lines2 = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W2}" height="{H2}" viewBox="0 0 {W2} {H2}" style="background:#ffffff;font-family:Inter,Arial,sans-serif">',
        f'  <rect width="{W2}" height="{H2}" fill="#ffffff"/>',
        f'  <text x="{W2/2}" y="28" text-anchor="middle" font-size="18" font-weight="700" fill="#0f172a">Section 1 (BF16) — GLM-5.3 Kernel Efficiency vs. Roofline: EMR vs. GNR-AP</text>',
        f'  <text x="{W2/2}" y="49" text-anchor="middle" font-size="11.5" fill="#475569">Operating point M (tokens) stamped on every bar: Top 3 = Decode [M=64] · Bottom 3 = Prefill [M=1024] · GNR uses 3xSNC3 (40c) or 96c-intlv</text>',
        f'  <text x="{L2}" y="70" font-size="11" font-weight="700" fill="#334155">DECODE KERNELS (all measured at M = 64 tokens)</text>',
    ]
    for tick in (0, 25, 50, 75, 100):
        xt = x2(tick)
        col = "#dc2626" if tick == 100 else ("#94a3b8" if tick == 75 else "#e2e8f0")
        dash = 'stroke-dasharray="6,4"' if tick == 100 else ('stroke-dasharray="3,3"' if tick == 75 else "")
        lines2.append(f'  <line x1="{xt:.1f}" y1="{T2}" x2="{xt:.1f}" y2="{H2-B2}" stroke="{col}" stroke-width="{"2" if tick==100 else "1"}" {dash}/>')
        lines2.append(f'  <text x="{xt:.1f}" y="{H2-B2+18}" text-anchor="middle" font-size="11" fill="#334155">{tick}%</text>')

    for i, (lbl, epct, etxt, gpct, gtxt) in enumerate(bar_rows):
        extra_y = 22 if i >= 3 else 0
        if i == 3:
            div_y = T2 + 3 * RH2 + 5
            lines2.append(f'  <line x1="20" y1="{div_y:.1f}" x2="{W2-20}" y2="{div_y:.1f}" stroke="#cbd5e1" stroke-width="1.2" stroke-dasharray="4,3"/>')
            lines2.append(f'  <text x="{L2}" y="{div_y+15:.1f}" font-size="11" font-weight="700" fill="#334155">PREFILL KERNELS (all measured at M = 1024 tokens)</text>')
        cy = T2 + i * RH2 + RH2 / 2 + extra_y
        bh = RH2 * 0.34
        lines2.append(f'  <text x="{L2-12}" y="{cy+4:.1f}" text-anchor="end" font-size="12" font-weight="600" fill="#1e293b">{lbl}</text>')
        ew = max(2.0, x2(epct) - L2)
        lines2.append(f'  <rect x="{L2}" y="{cy-bh-1.5:.1f}" width="{ew:.1f}" height="{bh:.1f}" rx="3" fill="#2563eb" stroke="#1e293b" stroke-width="0.5"/>')
        lines2.append(f'  <text x="{L2+ew+7:.1f}" y="{cy-bh/2+2:.1f}" font-size="10.5" font-weight="700" fill="#1d4ed8">EMR {epct:.0f}% | {etxt}</text>')
        gw = max(2.0, x2(gpct) - L2)
        lines2.append(f'  <rect x="{L2}" y="{cy+1.5:.1f}" width="{gw:.1f}" height="{bh:.1f}" rx="3" fill="#0d9488" stroke="#1e293b" stroke-width="0.5"/>')
        lines2.append(f'  <text x="{L2+gw+7:.1f}" y="{cy+bh/2+5:.1f}" font-size="10.5" font-weight="700" fill="#0f766e">GNR {gpct:.0f}% | {gtxt}</text>')

    lines2.append(f'  <text x="{L2+PW2/2:.1f}" y="{H2-34}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">% of Each Platform\'s 1-Socket Roofline (GNR has 2.16x higher DRAM BW &amp; 2.0x higher AMX peak)</text>')
    lines2.append(f'  <rect x="{L2}" y="{H2-20}" width="14" height="12" rx="2" fill="#2563eb"/><text x="{L2+20}" y="{H2-10}" font-size="11" fill="#1e293b">EMR DDR5-5600 (64c, 291 GB/s, 49.5 TF/s)</text>')
    lines2.append(f'  <rect x="{L2+310}" y="{H2-20}" width="14" height="12" rx="2" fill="#0d9488"/><text x="{L2+330}" y="{H2-10}" font-size="11" fill="#1e293b">GNR-AP MRDIMM-8800 (1-Sock 3x40c SNC-3 / 96c, 631 GB/s, 99 TF/s)</text>')
    lines2.append("</svg>")
    render("\n".join(lines2), "glm5_bf16_best_emr_gnr_v2")


def build_4bar_bf16_int8(emr: dict, gnr_96: dict, gnr_reps: list[dict]) -> None:
    em64 = emr["M_sweep"]["64"]
    emp = emr["Prefill_M1024"]

    g_moe_bf, _, _ = best_gnr_entry(gnr_96, gnr_reps, "M_sweep", "moe_bf16", "64")
    g_moe_i8, _, _ = best_gnr_entry(gnr_96, gnr_reps, "M_sweep", "moe_int8", "64")
    g_lin_bf, _, _ = best_gnr_entry(gnr_96, gnr_reps, "M_sweep", "linear_bf16", "64")
    g_lin_i8, _, _ = best_gnr_entry(gnr_96, gnr_reps, "M_sweep", "linear_int8", "64")
    g_kda, _, _ = best_gnr_entry(gnr_96, gnr_reps, "M_sweep", "kda_decode_fused", "64")
    gp_lin_bf, _, _ = best_gnr_entry(gnr_96, gnr_reps, "Prefill_M1024", "linear_bf16")
    gp_lin_i8, _, _ = best_gnr_entry(gnr_96, gnr_reps, "Prefill_M1024", "linear_int8")
    gp_gn, _, _ = best_gnr_entry(gnr_96, gnr_reps, "Prefill_M1024", "kda_gated_norm")
    gp_mhc, _, _ = best_gnr_entry(gnr_96, gnr_reps, "Prefill_M1024", "mhc_pre")

    # (name, (emr_bf_pct, txt), (emr_i8_pct, txt), (gnr_bf_pct, txt), (gnr_i8_pct, txt), gnr_vs_emr_ratio)
    groups = [
        (
            "Routed MoE\n[M=64]",
            (min(100.0, em64["moe_bf16"]["bw_gbs"] / EMR_DRAM * 100), f"{em64['moe_bf16']['bw_gbs']:.0f} GB/s"),
            (min(100.0, em64["moe_int8"]["bw_gbs"] / EMR_DRAM * 100), f"{em64['moe_int8']['bw_gbs']:.0f} GB/s"),
            (min(100.0, g_moe_bf["bw_gbs"] / GNR_DRAM * 100), f"{g_moe_bf['bw_gbs']:.0f} GB/s"),
            (min(100.0, g_moe_i8["bw_gbs"] / GNR_DRAM * 100), f"{g_moe_i8['bw_gbs']:.0f} GB/s"),
            g_moe_i8["bw_gbs"] / max(em64["moe_int8"]["bw_gbs"], 1e-6),
        ),
        (
            "Dense Linear\n[M=64]",
            (min(100.0, em64["linear_bf16"]["bw_gbs"] / EMR_DRAM * 100), f"{em64['linear_bf16']['bw_gbs']:.0f} GB/s"),
            (min(100.0, em64["linear_int8"]["bw_gbs"] / EMR_DRAM * 100), f"{em64['linear_int8']['bw_gbs']:.0f} GB/s"),
            (min(100.0, g_lin_bf["bw_gbs"] / GNR_DRAM * 100), f"{g_lin_bf['bw_gbs']:.0f} GB/s"),
            (min(100.0, g_lin_i8["bw_gbs"] / GNR_DRAM * 100), f"{g_lin_i8['bw_gbs']:.0f} GB/s"),
            g_lin_bf["bw_gbs"] / max(em64["linear_bf16"]["bw_gbs"], 1e-6),
        ),
        (
            "KDA Decode\n[M=64]",
            (min(100.0, em64["kda_decode_fused"]["bw_gbs"] / EMR_DRAM * 100), f"{em64['kda_decode_fused']['bw_gbs']:.0f} GB/s"),
            (min(100.0, em64["kda_decode_fused"]["bw_gbs"] / EMR_DRAM * 100), f"{em64['kda_decode_fused']['bw_gbs']:.0f} GB/s"),
            (min(100.0, g_kda["bw_gbs"] / GNR_DRAM * 100), f"{g_kda['bw_gbs']:.0f} GB/s"),
            (min(100.0, g_kda["bw_gbs"] / GNR_DRAM * 100), f"{g_kda['bw_gbs']:.0f} GB/s"),
            g_kda["bw_gbs"] / max(em64["kda_decode_fused"]["bw_gbs"], 1e-6),
        ),
        (
            "Dense Linear\n[M=1024]",
            (min(100.0, emp["linear_bf16"]["tflops"] / EMR_BF16_TF * 100), f"{emp['linear_bf16']['tflops']:.0f} TF"),
            (min(100.0, emp["linear_int8"]["tflops"] / (2 * EMR_BF16_TF) * 100), f"{emp['linear_int8']['tflops']:.0f} TF"),
            (min(100.0, gp_lin_bf["tflops"] / GNR_BF16_TF * 100), f"{gp_lin_bf['tflops']:.0f} TF"),
            (min(100.0, gp_lin_i8["tflops"] / (2 * GNR_BF16_TF) * 100), f"{gp_lin_i8['tflops']:.0f} TF"),
            gp_lin_i8["tflops"] / max(emp["linear_int8"]["tflops"], 1e-6),
        ),
        (
            "KDA Norm\n[M=1024]",
            (min(100.0, emp["kda_gated_norm"]["bw_gbs"] / EMR_DRAM * 100), f"{emp['kda_gated_norm']['bw_gbs']:.0f} GB/s"),
            (min(100.0, emp["kda_gated_norm"]["bw_gbs"] / EMR_DRAM * 100), f"{emp['kda_gated_norm']['bw_gbs']:.0f} GB/s"),
            (min(100.0, gp_gn["bw_gbs"] / GNR_DRAM * 100), f"{gp_gn['bw_gbs']:.0f} GB/s"),
            (min(100.0, gp_gn["bw_gbs"] / GNR_DRAM * 100), f"{gp_gn['bw_gbs']:.0f} GB/s"),
            gp_gn["bw_gbs"] / max(emp["kda_gated_norm"]["bw_gbs"], 1e-6),
        ),
        (
            "mHC Pre\n[M=1024]",
            (min(100.0, emp["mhc_pre"]["bw_gbs"] / EMR_DRAM * 100), f"{emp['mhc_pre']['bw_gbs']:.0f} GB/s"),
            (min(100.0, emp["mhc_pre"]["bw_gbs"] / EMR_DRAM * 100), f"{emp['mhc_pre']['bw_gbs']:.0f} GB/s"),
            (min(100.0, gp_mhc["bw_gbs"] / GNR_DRAM * 100), f"{gp_mhc['bw_gbs']:.0f} GB/s"),
            (min(100.0, gp_mhc["bw_gbs"] / GNR_DRAM * 100), f"{gp_mhc['bw_gbs']:.0f} GB/s"),
            gp_mhc["bw_gbs"] / max(emp["mhc_pre"]["bw_gbs"], 1e-6),
        ),
    ]

    W, H = 1320, 560
    L, R, T, B = 75, 30, 92, 102
    PW, PH = W - L - R, H - T - B
    ymax = 115.0
    ypx = lambda v: T + PH * (1.0 - min(v, ymax) / ymax)

    colors = ["#60a5fa", "#1d4ed8", "#34d399", "#047857"]
    labels = ["EMR BF16 (64c)", "EMR AMX-INT8 (64c)", "GNR-AP BF16 (3x40c SNC-3)", "GNR-AP AMX-INT8 (3x40c SNC-3)"]

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Inter,Arial,sans-serif">',
        f'  <rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'  <text x="{W/2}" y="28" text-anchor="middle" font-size="18" font-weight="700" fill="#0f172a">GLM-5.3-Flash — 4-Bar Kernel Roofline Efficiency: EMR vs. GNR-AP (BF16 &amp; AMX-INT8)</text>',
        f'  <text x="{W/2}" y="48" text-anchor="middle" font-size="12" fill="#475569">4 bars/kernel vs. 100% 1-socket roofline (EMR 291.3 GB/s · GNR-AP 630.7 GB/s = 2.16x EMR) · Badge = GNR ÷ EMR absolute throughput ratio</text>',
    ]
    for yv in (0, 25, 50, 75, 100):
        yp = ypx(yv)
        col = "#dc2626" if yv == 100 else "#e2e8f0"
        dash = ' stroke-dasharray="6,4" stroke-width="1.8"' if yv == 100 else ' stroke-width="1"'
        out.append(f'  <line x1="{L}" y1="{yp:.1f}" x2="{L+PW}" y2="{yp:.1f}" stroke="{col}"{dash}/>')
        out.append(f'  <text x="{L-10}" y="{yp+4:.1f}" text-anchor="end" font-size="11.5" fill="{"#dc2626" if yv==100 else "#475569"}" font-weight="{"700" if yv==100 else "400"}">{yv}%</text>')
    out.append(f'  <text x="20" y="{T+PH/2:.1f}" transform="rotate(-90 20 {T+PH/2:.1f})" text-anchor="middle" font-size="12.5" font-weight="600" fill="#0f172a">% of 1-Socket Hardware Roofline</text>')

    gw = PW / len(groups)
    bw = min(36.0, (gw - 34.0) / 4.0)
    gap = 4.5
    for gi, (glabel, b0, b1, b2, b3, ratio) in enumerate(groups):
        gx0 = L + gi * gw + (gw - (4 * bw + 3 * gap)) / 2.0
        for bi, (pct, txt) in enumerate((b0, b1, b2, b3)):
            bx = gx0 + bi * (bw + gap)
            by = ypx(pct)
            bh = max(2.0, ypx(0) - by)
            out.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{colors[bi]}"/>')
            out.append(f'  <text x="{bx+bw/2:.1f}" y="{by-13:.1f}" text-anchor="middle" font-size="9" font-weight="700" fill="#0f172a">{pct:.0f}%</text>')
            out.append(f'  <text x="{bx+bw/2:.1f}" y="{by-3:.1f}" text-anchor="middle" font-size="7.8" fill="#475569">{txt}</text>')
        cx = L + (gi + 0.5) * gw
        out.append(f'  <rect x="{cx-48:.1f}" y="{T-26:.1f}" width="96" height="19" rx="9" fill="#ecfdf5" stroke="#059669" stroke-width="1"/>')
        out.append(f'  <text x="{cx:.1f}" y="{T-13:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="#047857">GNR {ratio:.2f}x EMR</text>')
        for li, line in enumerate(glabel.split("\n")):
            out.append(f'  <text x="{cx:.1f}" y="{T+PH+20+li*15:.1f}" text-anchor="middle" font-size="11.5" font-weight="{"700" if li==0 else "400"}" fill="{"#0f172a" if li==0 else "#475569"}">{line}</text>')

    lx0, ly = L + 110, H - 26
    for i, (lab, col) in enumerate(zip(labels, colors)):
        lx = lx0 + i * 285
        out.append(f'  <rect x="{lx}" y="{ly-11}" width="14" height="12" rx="2" fill="{col}"/>')
        out.append(f'  <text x="{lx+20}" y="{ly-1}" font-size="11.5" fill="#1e293b">{lab}</text>')
    out.append("</svg>")
    render("\n".join(out), "glm5_bf16_int8_4bar_v3")


def build_e2e_v2() -> None:
    batches = ["B=1", "B=8", "B=32", "B=64"]
    series_e2e = [
        ("EMR Lossless BF16 TP2 (454985)",           "#60a5fa", [2.97, 10.73, 23.29, 34.24]),
        ("EMR W8A8 AMX-INT8 TP2 (433690)",           "#1d4ed8", [3.43, 12.94, 32.64, 52.45]),
        ("GNR-AP W8A8 AMX-INT8 (TP4/EP6, 433691/454986)", "#34d399", [4.58, 17.58, 30.11, 47.00]),
        ("GNR-AP Lossless BF16 DP6+EP6 (433380)",    "#047857", [3.38, 19.61, 40.07, 66.23]),
    ]
    W, H = 1140, 520
    ml, mr, mt, mb = 78, 32, 98, 72
    pw, ph = W - ml - mr, H - mt - mb
    ymax = 80.0
    yp = lambda v: mt + ph * (1.0 - min(v, ymax) / ymax)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="Inter,Arial,sans-serif">',
        f'  <rect width="{W}" height="{H}" fill="#ffffff"/>',
        '  <text x="28" y="32" font-size="18.5" font-weight="700" fill="#0f172a">GLM-5.3-Flash (45L Real Weights) — End-to-End Decode Throughput: EMR vs. GNR-AP (BF16 &amp; AMX-INT8)</text>',
        '  <text x="28" y="54" font-size="12" fill="#475569">D0 baseline: 0.32 tok/s (B=1) / 0.60 tok/s (B=8) → up to 4.58 tok/s (B=1, 14.4x) and 66.23 tok/s (B=64, 1.93x EMR BF16) · Full GSM8K: 95.45% INT8</text>',
    ]
    for yv in (0, 20, 40, 60, 80):
        yy = yp(yv)
        out.append(f'  <line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="{"#334155" if yv==0 else "#cbd5e1"}" stroke-width="{"1.2" if yv==0 else "0.9"}"/>')
        out.append(f'  <text x="{ml-10}" y="{yy+4:.1f}" text-anchor="end" font-size="11.5" fill="#334155">{yv}</text>')
    out.append(f'  <line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'  <text x="22" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="13" font-weight="700" fill="#0f172a" transform="rotate(-90 22 {mt+ph/2:.1f})">Aggregate Decode Throughput (tok/s)</text>')

    gstep = pw / len(batches)
    bw = 42.0
    gap = 6.0
    for bi, blbl in enumerate(batches):
        gx0 = ml + bi * gstep + (gstep - (4 * bw + 3 * gap)) / 2.0
        for si, (_, col, vals) in enumerate(series_e2e):
            v = vals[bi]
            bx = gx0 + si * (bw + gap)
            by = yp(v)
            bh = max(2.0, yp(0) - by)
            out.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{col}" stroke="#0f172a" stroke-width="0.6"/>')
            out.append(f'  <text x="{bx+bw/2:.1f}" y="{by-6:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#0f172a">{v:.2f}</text>')
        cx = ml + (bi + 0.5) * gstep
        out.append(f'  <text x="{cx:.1f}" y="{mt+ph+22}" text-anchor="middle" font-size="12.5" font-weight="700" fill="#0f172a">{blbl}</text>')

    # Legend (2x2 clean)
    for si, (lab, col, _) in enumerate(series_e2e):
        lx = ml + 40 + (si % 2) * 510
        ly = H - 36 + (si // 2) * 19
        out.append(f'  <rect x="{lx}" y="{ly-10}" width="13" height="11" rx="2" fill="{col}"/>')
        out.append(f'  <text x="{lx+19}" y="{ly-1}" font-size="11" fill="#1e293b">{lab}</text>')
    out.append("</svg>")
    render("\n".join(out), "glm5_e2e_emr_vs_gnr_v2")


def _load_merged(v3_path: Path, v2_path: Path) -> dict:
    """Use v3 (strided INT8 linear + 4-row mHC) while retaining v2's reverted single-call BF16 prefill linear."""
    d = json.loads(v3_path.read_text())
    if v2_path.exists():
        d2 = json.loads(v2_path.read_text())
        if "Prefill_M1024" in d2 and "linear_bf16" in d2["Prefill_M1024"]:
            d["Prefill_M1024"]["linear_bf16"] = d2["Prefill_M1024"]["linear_bf16"]
    return d


def main() -> None:
    emr = _load_merged(
        RDIR / "glm5_bf16_int8_emr_64c_active_v3.json",
        RDIR / "glm5_bf16_int8_emr_64c_active.json",
    )
    gnr96 = _load_merged(
        RDIR / "glm5_bf16_int8_gnr_96c_active_v3.json",
        RDIR / "glm5_bf16_int8_gnr_96c_active.json",
    )
    gnr_reps = [
        _load_merged(
            RDIR / f"glm5_bf16_int8_gnr_snc40c_r{i}_active_v3.json",
            RDIR / f"glm5_bf16_int8_gnr_snc40c_r{i}_active.json",
        )
        for i in range(3)
    ]
    build_1a_msweep(emr)
    build_1b_nemotron_bar(emr, gnr96, gnr_reps)
    build_4bar_bf16_int8(emr, gnr96, gnr_reps)
    build_e2e_v2()


if __name__ == "__main__":
    main()
