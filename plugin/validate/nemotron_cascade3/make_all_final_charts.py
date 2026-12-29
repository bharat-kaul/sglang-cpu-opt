#!/usr/bin/env python3
"""Generate all 4 final Nemotron-Cascade-3 charts (BF16 kernels, INT8 W8A16 kernels, EMR vs GNR-AP E2E)."""

import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "plugin/validate/nemotron_cascade3/results"
PLOTS = ROOT / "docs/plots"
PLOTS.mkdir(parents=True, exist_ok=True)

EMR_MS = json.loads((RES / "best_per_m_emr_441419.json").read_text())["best_per_M"]
EMR_P1 = json.loads((RES / "phase1_kernels_441240.json").read_text())
GNR_P1 = json.loads((RES / "phase1_kernels_gnr_441275.json").read_text())
EMR_W8 = json.loads((RES / "w8a16_msweep_emr_442217.json").read_text())
GNR_SNC1 = json.loads((RES / "w8a16_msweep_gnr_snc1_442218.json").read_text())
GNR_INTLV = json.loads((RES / "w8a16_msweep_gnr_sock1_442218.json").read_text())
GNR_K3_FT = json.loads((RES / "k3_gnr_454758_128c_firsttouch.json").read_text())

EMR_DRAM = 291.3
GNR_DRAM = 630.7
GNR_SNC_DRAM = 221.7
EMR_FP32 = 3863.6
GNR_FP32 = 7727.2


def render(svg_text: str, stem: str) -> Path:
    s = PLOTS / f"{stem}.svg"
    p = PLOTS / f"{stem}.png"
    s.write_text(svg_text)
    subprocess.run(["rsvg-convert", str(s), "-o", str(p)], check=True)
    print(f"WROTE {p} ({p.stat().st_size} bytes)")
    return p


# ----------------------------------------------------------------------------
# 1. BF16 Chart 1: M=1..64 % Efficiency vs. Roofline Line Graph (EMR)
# ----------------------------------------------------------------------------
MS = ["1", "4", "16", "32", "64"]
series = [
    ("K1 relu2_fused_moe (BF16 DRAM)", "K1_relu2_moe", "#2563eb"),
    ("K3 selective_state_update (FP32 state*)", "K3_ssm_update", "#059669"),
    ("Donor: weight_packed_linear (55MB L3*)", "Donor_packed_linear", "#7c3aed"),
    ("Donor: causal_conv1d_update (≤6MB)", "Donor_conv1d_update", "#d97706"),
    ("K4 gated_rmsnorm (≤1.5MB)", "K4_gated_rmsnorm", "#dc2626"),
    ("Donor: rmsnorm_cpu (≤0.7MB)", "Donor_rmsnorm", "#64748b"),
]
W, H = 1080, 460
L, R, T, B = 75, 290, 74, 62
PW, PH = W - L - R, H - T - B
MAX_Y = 115.0
x_of = lambda i: L + (i / (len(MS) - 1)) * PW
y_of = lambda pct: T + PH - (min(pct, MAX_Y) / MAX_Y) * PH

lines = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#ffffff;font-family:Inter,Arial,sans-serif">',
    f'  <text x="{W/2}" y="28" text-anchor="middle" font-size="18" font-weight="700" fill="#0f172a">Section 1 (BF16) — Kernel Roofline Efficiency Across M = 1..64 (EMR)</text>',
    f'  <text x="{W/2}" y="49" text-anchor="middle" font-size="11.5" fill="#475569">Best achievable per M across threads (1..64t) · 1-Socket EMR DDR5-5600 (291.3 GB/s cold DRAM; *L3≤320MB capped at 100%)</text>',
]
for yv in (0, 25, 50, 75, 100):
    yy = y_of(yv)
    col = "#dc2626" if yv == 100 else ("#94a3b8" if yv == 75 else "#e2e8f0")
    dash = 'stroke-dasharray="7,4"' if yv == 100 else ('stroke-dasharray="3,3"' if yv == 75 else "")
    lines.append(f'  <line x1="{L}" y1="{yy:.1f}" x2="{L+PW}" y2="{yy:.1f}" stroke="{col}" stroke-width="{"2" if yv==100 else "1"}" {dash}/>')
    lines.append(f'  <text x="{L-10}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{yv}%</text>')
for i, m in enumerate(MS):
    xx = x_of(i)
    lines.append(f'  <line x1="{xx:.1f}" y1="{T}" x2="{xx:.1f}" y2="{T+PH}" stroke="#f1f5f9" stroke-width="1"/>')
    lines.append(f'  <text x="{xx:.1f}" y="{T+PH+22}" text-anchor="middle" font-size="12" font-weight="700" fill="#1e293b">M={m}</text>')
lines.append(f'  <line x1="{L}" y1="{T+PH}" x2="{L+PW}" y2="{T+PH}" stroke="#334155" stroke-width="1.4"/>')
lines.append(f'  <line x1="{L}" y1="{T}" x2="{L}" y2="{T+PH}" stroke="#334155" stroke-width="1.4"/>')
lines.append(f'  <text x="20" y="{T+PH/2}" transform="rotate(-90 20 {T+PH/2})" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">Efficiency (% of DRAM Roofline)</text>')
lines.append(f'  <text x="{L+PW/2}" y="{H-12}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">Decode Batch Size M (M = B = tokens/step; optimal threads per M)</text>')
for label, key, col in series:
    pts = [(x_of(i), y_of(min(100.0, EMR_MS[key][m]["bw_gbs"] / EMR_DRAM * 100.0)), min(100.0, EMR_MS[key][m]["bw_gbs"] / EMR_DRAM * 100.0)) for i, m in enumerate(MS)]
    lines.append(f'  <polyline fill="none" stroke="{col}" stroke-width="2.6" points="{" ".join(f"{x:.1f},{y:.1f}" for x,y,_ in pts)}"/>')
    for i, (x, y, pct) in enumerate(pts):
        lines.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>')
        if i == 4 or (key == "K1_relu2_moe" and i == 0):
            dy = -9 if key not in ("Donor_rmsnorm", "Donor_packed_linear") else 14
            lines.append(f'  <text x="{x:.1f}" y="{y+dy:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="{col}">{pct:.0f}%</text>')
ly0 = T + 18
lines.append(f'  <text x="{L+PW+12}" y="{ly0}" font-size="11.5" font-weight="700" fill="#0f172a">BF16 Kernels (Best per M)</text>')
for idx, (label, _, col) in enumerate(series):
    ly = ly0 + 24 + idx * 25
    lines.append(f'  <line x1="{L+PW+12}" y1="{ly-4}" x2="{L+PW+30}" y2="{ly-4}" stroke="{col}" stroke-width="3"/>')
    lines.append(f'  <text x="{L+PW+36}" y="{ly}" font-size="10.5" fill="#1e293b">{label}</text>')
lines.append("</svg>")
render("\n".join(lines), "nem3_bf16_eff_msweep_v2")

# ----------------------------------------------------------------------------
# 2. BF16 Chart 2: Unified M-only Bar Chart (Decode M=64 | Prefill M=1024): EMR vs GNR-AP
# ----------------------------------------------------------------------------
eb, ed = EMR_P1["benchmarks"], EMR_P1["donor_audit"]
gb, gd = GNR_P1["benchmarks"], GNR_P1["donor_audit"]
# Strictly M-only notation (M = tokens processed by kernel); visually grouped into Decode (M=64) and Prefill (M=1024)
bar_rows = [
    ("K1 relu2_fused_moe [M=64]",
     EMR_MS["K1_relu2_moe"]["64"]["bw_gbs"] / EMR_DRAM * 100.0, f"{EMR_MS['K1_relu2_moe']['64']['bw_gbs']:.0f} GB/s (8.9ms)",
     GNR_INTLV["M_sweep"]["64"]["K1_BF16"]["bw_gbs"] / GNR_DRAM * 100.0, f"{GNR_INTLV['M_sweep']['64']['K1_BF16']['bw_gbs']:.0f} GB/s (4.1ms, 2.2x)"),
    ("K3 selective_state_update [M=64]",
     min(100.0, EMR_MS["K3_ssm_update"]["64"]["bw_gbs"] / EMR_DRAM * 100.0), f"{EMR_MS['K3_ssm_update']['64']['bw_gbs']:.0f} GB/s (L3*)",
     min(100.0, GNR_K3_FT["M"]["64"]["gbs"] / GNR_DRAM * 100.0), f"{GNR_K3_FT['M']['64']['gbs']:.0f} GB/s ({GNR_K3_FT['M']['64']['median_ms']:.2f}ms, 1st-touch*)"),
    ("Donor: packed_linear [M=64]",
     min(100.0, EMR_MS["Donor_packed_linear"]["64"]["bw_gbs"] / EMR_DRAM * 100.0), f"{EMR_MS['Donor_packed_linear']['64']['bw_gbs']:.0f} GB/s (L3*)",
     GNR_INTLV["M_sweep"]["64"]["Donor_linear"]["bw_gbs"] / GNR_DRAM * 100.0, f"{GNR_INTLV['M_sweep']['64']['Donor_linear']['bw_gbs']:.0f} GB/s"),
    # --- Prefill group (all at M=1024 tokens) ---
    ("K4 gated_rmsnorm [M=1024]",
     min(100.0, eb["K4_gated_rmsnorm"]["T=1024"]["achieved_bw_gbs"] / EMR_DRAM * 100.0), f"{eb['K4_gated_rmsnorm']['T=1024']['achieved_bw_gbs']:.0f} GB/s (73us)",
     gb["K4_gated_rmsnorm"]["T=1024"]["achieved_bw_gbs"] / GNR_DRAM * 100.0, f"{gb['K4_gated_rmsnorm']['T=1024']['achieved_bw_gbs']:.0f} GB/s (68us)"),
    ("causal_conv1d_fwd [M=1024]",
     248.0 / EMR_DRAM * 100.0, "248 GB/s (102us)",
     gd["causal_conv1d_C6144"]["ours_avx512_fwd_T=1024"]["bw_gbs"] / GNR_DRAM * 100.0, f"{gd['causal_conv1d_C6144']['ours_avx512_fwd_T=1024']['bw_gbs']:.0f} GB/s (105us)"),
    ("K2b chunk_scan AMX [M=1024]",
     eb["K2_mamba2_chunk_scan"]["B1_S1024"]["achieved_bf16_amx_gflops"] / EMR_FP32 * 100.0, f"{eb['K2_mamba2_chunk_scan']['B1_S1024']['achieved_bf16_amx_gflops']:.0f} GF/s (1.7ms)",
     gb["K2_mamba2_chunk_scan"]["B4_S1024"]["achieved_bf16_amx_gflops"] / GNR_FP32 * 100.0, f"{gb['K2_mamba2_chunk_scan']['B4_S1024']['achieved_bf16_amx_gflops']:.0f} GF/s (11.8ms)"),
]
W2, H2 = 1080, 540
L2, R2, T2, B2 = 275, 240, 82, 70
PW2, MAX_X = W2 - L2 - R2, 110.0
RH2 = (H2 - T2 - B2 - 22) / len(bar_rows)
x2 = lambda pct: L2 + (min(pct, MAX_X) / MAX_X) * PW2

lines2 = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W2}" height="{H2}" viewBox="0 0 {W2} {H2}" style="background:#ffffff;font-family:Inter,Arial,sans-serif">',
    f'  <text x="{W2/2}" y="28" text-anchor="middle" font-size="18" font-weight="700" fill="#0f172a">Section 1 (BF16) — Kernel Efficiency vs. Roofline: EMR vs. GNR-AP</text>',
    f'  <text x="{W2/2}" y="49" text-anchor="middle" font-size="11.5" fill="#475569">Operating point M (tokens) stamped on every bar: Top 3 = Decode [M=64] · Bottom 3 = Prefill [M=1024]</text>',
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
lines2.append(f'  <text x="{L2+PW2/2:.1f}" y="{H2-34}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">% of Each Platform\'s 1-Socket Roofline (*L3-assisted capped at 100%; GNR has 2.16x higher BW ceiling)</text>')
lines2.append(f'  <rect x="{L2}" y="{H2-20}" width="14" height="12" rx="2" fill="#2563eb"/><text x="{L2+20}" y="{H2-10}" font-size="11" fill="#1e293b">EMR DDR5-5600 (64c, 291 GB/s)</text>')
lines2.append(f'  <rect x="{L2+265}" y="{H2-20}" width="14" height="12" rx="2" fill="#0d9488"/><text x="{L2+285}" y="{H2-10}" font-size="11" fill="#1e293b">GNR-AP MRDIMM-8800 (128c, 631 GB/s)</text>')
lines2.append("</svg>")
render("\n".join(lines2), "nem3_bf16_best_emr_gnr_v4")

# ----------------------------------------------------------------------------
# 3. INT8 W8A16 Chart 3: K1-W8A16 vs K1-BF16 across M=1..64 (EMR & GNR-AP)
# ----------------------------------------------------------------------------
W3, H3 = 1080, 440
lines3 = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W3}" height="{H3}" viewBox="0 0 {W3} {H3}" style="background:#ffffff;font-family:Inter,Arial,sans-serif">',
    f'  <text x="{W3/2}" y="28" text-anchor="middle" font-size="18" font-weight="700" fill="#0f172a">Section 2 (INT8 W8A16 MoE) — K1 Latency &amp; Speedup vs. BF16 (M = 1..64)</text>',
    f'  <text x="{W3/2}" y="48" text-anchor="middle" font-size="11.5" fill="#475569">93% of weights quantized to per-channel INT8 (58.75 → 29.38 GB) · H200 200-Q GSM8K PASS (-1.0 pp) · jobs 442217 &amp; 442218</text>',
]
for p_idx, (title, src, max_ms) in enumerate([
    ("EMR DDR5-5600 (1 Socket, 64c)", EMR_W8["M_sweep"], 10.5),
    ("GNR-AP MRDIMM-8800 (1 Socket Interleaved, 128c)", GNR_INTLV["M_sweep"], 5.0),
]):
    px0, pw, py0, py1 = 68 + p_idx * 525, 450, 90, 355
    ph = py1 - py0
    lines3.append(f'  <text x="{px0+pw/2}" y="76" text-anchor="middle" font-size="13.5" font-weight="700" fill="#1e293b">{title}</text>')
    lines3.append(f'  <line x1="{px0}" y1="{py1}" x2="{px0+pw}" y2="{py1}" stroke="#334155" stroke-width="1.2"/>')
    lines3.append(f'  <line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py1}" stroke="#334155" stroke-width="1.2"/>')
    for frac in (0.25, 0.5, 0.75, 1.0):
        gy = py1 - frac * ph
        lines3.append(f'  <line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines3.append(f'  <text x="{px0-8}" y="{gy+4:.1f}" text-anchor="end" font-size="10.5" fill="#475569">{max_ms*frac:.1f}ms</text>')
    gw = pw / len(MS)
    bw = gw * 0.34
    for i, m in enumerate(MS):
        gx = px0 + i * gw + gw * 0.14
        t_bf = src[m]["K1_BF16"]["ms"]
        t_i8 = src[m]["K1_W8A16"]["ms"]
        sp = src[m]["K1_W8A16"]["speedup_vs_bf16"]
        h_bf = (t_bf / max_ms) * ph
        h_i8 = (t_i8 / max_ms) * ph
        lines3.append(f'  <rect x="{gx:.1f}" y="{py1-h_bf:.1f}" width="{bw:.1f}" height="{h_bf:.1f}" rx="3" fill="#94a3b8" stroke="#334155" stroke-width="0.6"/>')
        lines3.append(f'  <text x="{gx+bw/2:.1f}" y="{py1-h_bf-4:.1f}" text-anchor="middle" font-size="9" fill="#475569">{t_bf:.2f}</text>')
        lines3.append(f'  <rect x="{gx+bw+3:.1f}" y="{py1-h_i8:.1f}" width="{bw:.1f}" height="{h_i8:.1f}" rx="3" fill="#7c3aed" stroke="#1e293b" stroke-width="0.6"/>')
        lines3.append(f'  <text x="{gx+bw+3+bw/2:.1f}" y="{py1-h_i8-4:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="#5b21b6">{t_i8:.2f}</text>')
        lines3.append(f'  <text x="{gx+bw:.1f}" y="{py1+16:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">M={m}</text>')
        lines3.append(f'  <text x="{gx+bw:.1f}" y="{py1+31:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="#7c3aed">{sp:.2f}x</text>')
lines3.append(f'  <rect x="{W3/2-190}" y="{H3-24}" width="14" height="12" rx="2" fill="#94a3b8"/><text x="{W3/2-170}" y="{H3-14}" font-size="11.5" fill="#1e293b">K1 Native BF16 (ms)</text>')
lines3.append(f'  <rect x="{W3/2+20}" y="{H3-24}" width="14" height="12" rx="2" fill="#7c3aed"/><text x="{W3/2+40}" y="{H3-14}" font-size="11.5" fill="#1e293b">K1 Opt-In INT8 W8A16 (ms, 50% DRAM)</text>')
lines3.append("</svg>")
render("\n".join(lines3), "nem3_int8_w8a16_emr_gnr_v1")

# ----------------------------------------------------------------------------
# 4. E2E Chart 4: EMR vs. GNR-AP Full-Node End-to-End Throughput (BF16 + W8A16)
# ----------------------------------------------------------------------------
W4, H4 = 1080, 450
e2e_panels = [
    ("Prefill Throughput (tok/s, S=1024, B=32/replica)", [
        ("EMR TP=1\n(1 sock)", 1745, "#60a5fa"),
        ("EMR TP=2\n(2 sock)", 3013, "#2563eb"),
        ("GNR 2xDP\n(2 sock)", 3190, "#14b8a6"),
        ("GNR 6xDP\n(6 SNC-3)", 10290, "#0f766e"),
    ], 11500.0),
    ("Decode Throughput (agg. tok/s, S=1024, B=32/replica)", [
        ("EMR TP=1\nBF16", 384, "#60a5fa"),
        ("EMR TP=2\nBF16", 558, "#2563eb"),
        ("EMR TP=2\nW8A16", 931, "#7c3aed"),
        ("GNR 2xDP\nBF16", 833, "#14b8a6"),
        ("GNR 6xDP\nBF16", 2122, "#0f766e"),
    ], 2400.0),
]
lines4 = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W4}" height="{H4}" viewBox="0 0 {W4} {H4}" style="background:#ffffff;font-family:Inter,Arial,sans-serif">',
    f'  <text x="{W4/2}" y="28" text-anchor="middle" font-size="18" font-weight="700" fill="#0f172a">Nemotron-Labs-Cascade-3-30B-A3B — End-to-End Throughput: EMR vs. GNR-AP</text>',
    f'  <text x="{W4/2}" y="48" text-anchor="middle" font-size="11.5" fill="#475569">Measured full-model E2E (eager == 0, 4/4 H200 parity) · GNR-AP 6x SNC-3 DP delivers 3.4x prefill &amp; 3.8x decode vs. EMR TP=2</text>',
]
for p_idx, (title, items, max_v) in enumerate(e2e_panels):
    px0, pw, py0, py1 = 68 + p_idx * 525, 455, 88, 355
    ph = py1 - py0
    lines4.append(f'  <text x="{px0+pw/2}" y="74" text-anchor="middle" font-size="13.5" font-weight="700" fill="#1e293b">{title}</text>')
    lines4.append(f'  <line x1="{px0}" y1="{py1}" x2="{px0+pw}" y2="{py1}" stroke="#334155" stroke-width="1.2"/>')
    lines4.append(f'  <line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py1}" stroke="#334155" stroke-width="1.2"/>')
    for frac in (0.25, 0.5, 0.75, 1.0):
        gy = py1 - frac * ph
        lines4.append(f'  <line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines4.append(f'  <text x="{px0-8}" y="{gy+4:.1f}" text-anchor="end" font-size="10.5" fill="#475569">{max_v*frac:.0f}</text>')
    gw = pw / len(items)
    bw = gw * 0.56
    for i, (lbl, val, col) in enumerate(items):
        gx = px0 + i * gw + (gw - bw) / 2
        vh = (val / max_v) * ph
        lines4.append(f'  <rect x="{gx:.1f}" y="{py1-vh:.1f}" width="{bw:.1f}" height="{vh:.1f}" rx="4" fill="{col}" stroke="#1e293b" stroke-width="0.7"/>')
        lines4.append(f'  <text x="{gx+bw/2:.1f}" y="{py1-vh-6:.1f}" text-anchor="middle" font-size="11" font-weight="700" fill="#0f172a">{val:,}</text>')
        for li, part in enumerate(lbl.split("\n")):
            lines4.append(f'  <text x="{gx+bw/2:.1f}" y="{py1+16+li*14:.1f}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#1e293b">{part}</text>')
lines4.append(f'  <rect x="{W4/2-265}" y="{H4-24}" width="14" height="12" rx="2" fill="#2563eb"/><text x="{W4/2-245}" y="{H4-14}" font-size="11" fill="#1e293b">EMR BF16</text>')
lines4.append(f'  <rect x="{W4/2-155}" y="{H4-24}" width="14" height="12" rx="2" fill="#7c3aed"/><text x="{W4/2-135}" y="{H4-14}" font-size="11" fill="#1e293b">EMR Opt-In W8A16</text>')
lines4.append(f'  <rect x="{W4/2+15}" y="{H4-24}" width="14" height="12" rx="2" fill="#0f766e"/><text x="{W4/2+35}" y="{H4-14}" font-size="11" fill="#1e293b">GNR-AP BF16 (2xDP / 6x SNC-3 DP)</text>')
lines4.append("</svg>")
render("\n".join(lines4), "nem3_e2e_emr_vs_gnr_v4")
