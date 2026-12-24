#!/usr/bin/env python3
"""Generate the two Nemotron-Cascade-3 (BF16) standalone kernel charts:
1. docs/plots/nem3_kernels_eff_msweep_v1.png — Line graph: % Efficiency vs. Machine Peak BW Roofline across M=1..64 (EMR).
2. docs/plots/nem3_kernels_best_emr_gnr_v1.png — Paired bar chart: Best operating point across all kernels vs. Roofline (EMR + GNR-AP).
"""

import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
EMR_MS = json.loads((ROOT / "plugin/validate/nemotron_cascade3/results/best_per_m_emr_441419.json").read_text())["best_per_M"]
EMR_P1 = json.loads((ROOT / "plugin/validate/nemotron_cascade3/results/phase1_kernels_441240.json").read_text())
GNR_P1 = json.loads((ROOT / "plugin/validate/nemotron_cascade3/results/phase1_kernels_gnr_441275.json").read_text())

# Machine 1-socket BW ceilings:
#   EMR DDR5-5600 (8-ch): 358.4 GB/s wire peak (291.3 GB/s measured 1GB cold DRAM)
#   GNR-AP MRDIMM-8800 (12-ch): 844.8 GB/s wire peak (630.7 GB/s measured STREAM Triad)
EMR_DRAM = 291.3
GNR_DRAM = 630.7
EMR_FP32 = 3863.6
GNR_FP32 = 7727.2  # 2x cores vs EMR (128c/sock vs 64c/sock)

# ============================================================================
# CHART 1: Efficiency (% of Roofline) Line Graph across M = 1, 4, 16, 32, 64
# ============================================================================
MS = ["1", "4", "16", "32", "64"]
series = [
    ("K1 relu2_fused_moe (BF16 DRAM)", "K1_relu2_moe", "#2563eb"),
    ("K3 selective_state_update (FP32 state*)", "K3_ssm_update", "#059669"),
    ("Donor: weight_packed_linear (55MB L3*)", "Donor_packed_linear", "#7c3aed"),
    ("Donor: causal_conv1d_update (≤6MB)", "Donor_conv1d_update", "#d97706"),
    ("K4 gated_rmsnorm (≤1.5MB)", "K4_gated_rmsnorm", "#dc2626"),
    ("Donor: rmsnorm_cpu (≤0.7MB)", "Donor_rmsnorm", "#64748b"),
]

W, H = 1080, 480
L, R, T, B = 75, 290, 74, 66
PW, PH = W - L - R, H - T - B
MAX_Y = 115.0

def x_of(i): return L + (i / (len(MS) - 1)) * PW
def y_of(pct): return T + PH - (min(pct, MAX_Y) / MAX_Y) * PH

lines = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#ffffff;font-family:Inter,Arial,sans-serif">',
    f'  <text x="{W/2}" y="28" text-anchor="middle" font-size="18" font-weight="700" fill="#0f172a">Nemotron-Labs-Cascade-3-30B-A3B (BF16) — Kernel Roofline Efficiency (M = 1..64)</text>',
    f'  <text x="{W/2}" y="49" text-anchor="middle" font-size="11.5" fill="#475569">Best achievable per M across threads (1..64t) · 1-Socket EMR DDR5-5600 (291.3 GB/s cold DRAM; *L3≤320MB capped at 100%)</text>',
]

for yv in (0, 25, 50, 75, 100):
    yy = y_of(yv)
    col = "#dc2626" if yv == 100 else ("#94a3b8" if yv == 75 else "#e2e8f0")
    dash = 'stroke-dasharray="7,4"' if yv == 100 else ('stroke-dasharray="3,3"' if yv == 75 else "")
    sw = "2" if yv == 100 else "1"
    lines.append(f'  <line x1="{L}" y1="{yy:.1f}" x2="{L+PW}" y2="{yy:.1f}" stroke="{col}" stroke-width="{sw}" {dash}/>')
    lines.append(f'  <text x="{L-10}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{yv}%</text>')

lines.append(f'  <text x="{L+PW-4}" y="{y_of(100)-6:.1f}" text-anchor="end" font-size="10.5" font-weight="700" fill="#dc2626">100% 1-Socket Cold DRAM Roofline</text>')

for i, m in enumerate(MS):
    xx = x_of(i)
    lines.append(f'  <line x1="{xx:.1f}" y1="{T}" x2="{xx:.1f}" y2="{T+PH}" stroke="#f1f5f9" stroke-width="1"/>')
    lines.append(f'  <text x="{xx:.1f}" y="{T+PH+22}" text-anchor="middle" font-size="12" font-weight="700" fill="#1e293b">M={m}</text>')

lines.append(f'  <line x1="{L}" y1="{T+PH}" x2="{L+PW}" y2="{T+PH}" stroke="#334155" stroke-width="1.4"/>')
lines.append(f'  <line x1="{L}" y1="{T}" x2="{L}" y2="{T+PH}" stroke="#334155" stroke-width="1.4"/>')
lines.append(f'  <text x="20" y="{T+PH/2}" transform="rotate(-90 20 {T+PH/2})" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">Efficiency (% of DRAM Roofline)</text>')
lines.append(f'  <text x="{L+PW/2}" y="{H-14}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">Batch / Token Count (M) — Optimal Thread Count per M</text>')

for label, key, col in series:
    pts = [(x_of(i), y_of(min(100.0, EMR_MS[key][m]["bw_gbs"] / EMR_DRAM * 100.0)), min(100.0, EMR_MS[key][m]["bw_gbs"] / EMR_DRAM * 100.0)) for i, m in enumerate(MS)]
    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
    lines.append(f'  <polyline fill="none" stroke="{col}" stroke-width="2.6" points="{poly}"/>')
    for i, (x, y, pct) in enumerate(pts):
        lines.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>')
        if i == 4 or (key == "K1_relu2_moe" and i == 0):
            dy = -9 if key not in ("Donor_rmsnorm", "Donor_packed_linear") else 14
            lines.append(f'  <text x="{x:.1f}" y="{y+dy:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="{col}">{pct:.0f}%</text>')

ly0 = T + 18
lines.append(f'  <text x="{L+PW+12}" y="{ly0}" font-size="11.5" font-weight="700" fill="#0f172a">Kernels (Best per M, BF16)</text>')
for idx, (label, key, col) in enumerate(series):
    ly = ly0 + 24 + idx * 26
    lines.append(f'  <line x1="{L+PW+12}" y1="{ly-4}" x2="{L+PW+30}" y2="{ly-4}" stroke="{col}" stroke-width="3"/>')
    lines.append(f'  <circle cx="{L+PW+21}" cy="{ly-4}" r="3.5" fill="{col}"/>')
    lines.append(f'  <text x="{L+PW+36}" y="{ly}" font-size="10.5" fill="#1e293b">{label}</text>')
lines.append(f'  <text x="{L+PW+12}" y="{T+PH-22}" font-size="9.5" fill="#475569">*Ops with working set ≤320MB</text>')
lines.append(f'  <text x="{L+PW+12}" y="{T+PH-9}" font-size="9.5" fill="#475569">are L3-assisted (capped at 100%).</text>')
lines.append("</svg>")

s1 = ROOT / "docs/plots/nem3_kernels_eff_msweep_v1.svg"
p1 = ROOT / "docs/plots/nem3_kernels_eff_msweep_v1.png"
s1.write_text("\n".join(lines))
subprocess.run(["rsvg-convert", str(s1), "-o", str(p1)], check=True)
print(f"WROTE {p1} ({p1.stat().st_size} bytes)")

# ============================================================================
# CHART 2: Paired EMR vs. GNR-AP Bar Chart at Best Operating Point per Kernel
# ============================================================================
eb, ed = EMR_P1["benchmarks"], EMR_P1["donor_audit"]
gb, gd = GNR_P1["benchmarks"], GNR_P1["donor_audit"]

bar_rows = [
    ("K1 relu2_fused_moe (M=64, DRAM)",
     EMR_MS["K1_relu2_moe"]["32"]["bw_gbs"] / EMR_DRAM * 100.0, f"268 GB/s (M=32)",
     gb["K1_relu2_fused_moe"]["M=64"]["achieved_bw_gbs"] / GNR_DRAM * 100.0, f"{gb['K1_relu2_fused_moe']['M=64']['achieved_bw_gbs']:.0f} GB/s (220x)"),
    ("K2b mamba2_chunk_scan AMX (Prefill)",
     eb["K2_mamba2_chunk_scan"]["B1_S1024"]["achieved_bf16_amx_gflops"] / EMR_FP32 * 100.0, f"{eb['K2_mamba2_chunk_scan']['B1_S1024']['achieved_bf16_amx_gflops']:.0f} GF/s",
     gb["K2_mamba2_chunk_scan"]["B4_S1024"]["achieved_bf16_amx_gflops"] / GNR_FP32 * 100.0, f"{gb['K2_mamba2_chunk_scan']['B4_S1024']['achieved_bf16_amx_gflops']:.0f} GF/s"),
    ("K3 selective_state_update (B=64)",
     min(100.0, eb["K3_selective_state_update"]["B=64"]["achieved_bw_gbs"] / EMR_DRAM * 100.0), f"{eb['K3_selective_state_update']['B=64']['achieved_bw_gbs']:.0f} GB/s (L3*)",
     gb["K3_selective_state_update"]["B=64"]["achieved_bw_gbs"] / GNR_DRAM * 100.0, f"{gb['K3_selective_state_update']['B=64']['achieved_bw_gbs']:.0f} GB/s (59x)"),
    ("K4 gated_rmsnorm (T=1024)",
     min(100.0, eb["K4_gated_rmsnorm"]["T=1024"]["achieved_bw_gbs"] / EMR_DRAM * 100.0), f"{eb['K4_gated_rmsnorm']['T=1024']['achieved_bw_gbs']:.0f} GB/s (31x)",
     gb["K4_gated_rmsnorm"]["T=1024"]["achieved_bw_gbs"] / GNR_DRAM * 100.0, f"{gb['K4_gated_rmsnorm']['T=1024']['achieved_bw_gbs']:.0f} GB/s (34x)"),
    ("Donor: weight_packed_linear (M=1)",
     min(100.0, ed["weight_packed_linear_mamba_inproj"]["M=1"]["bw_gbs"] / EMR_DRAM * 100.0), f"{ed['weight_packed_linear_mamba_inproj']['M=1']['bw_gbs']:.0f} GB/s (L3*)",
     gd["weight_packed_linear_mamba_inproj"]["M=1"]["bw_gbs"] / GNR_DRAM * 100.0, f"{gd['weight_packed_linear_mamba_inproj']['M=1']['bw_gbs']:.0f} GB/s"),
    ("causal_conv1d_fwd (T=1024)",
     248.0 / EMR_DRAM * 100.0, "248 GB/s (donor)",
     gd["causal_conv1d_C6144"]["ours_avx512_fwd_T=1024"]["bw_gbs"] / GNR_DRAM * 100.0, f"{gd['causal_conv1d_C6144']['ours_avx512_fwd_T=1024']['bw_gbs']:.0f} GB/s (ours 1.5x)"),
]

W2, H2 = 1080, 520
L2, R2, T2, B2 = 275, 225, 76, 72
PW2 = W2 - L2 - R2
MAX_X = 110.0
RH2 = (H2 - T2 - B2) / len(bar_rows)

def x2(pct): return L2 + (min(pct, MAX_X) / MAX_X) * PW2

lines2 = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W2}" height="{H2}" viewBox="0 0 {W2} {H2}" style="background:#ffffff;font-family:Inter,Arial,sans-serif">',
    f'  <text x="{W2/2}" y="28" text-anchor="middle" font-size="18" font-weight="700" fill="#0f172a">Nemotron-Labs-Cascade-3-30B-A3B (BF16) — Best Operating Point: EMR vs. GNR-AP</text>',
    f'  <text x="{W2/2}" y="49" text-anchor="middle" font-size="11.5" fill="#475569">1-Socket Roofline % · EMR DDR5-5600 (64c, 291.3 GB/s DRAM) vs. GNR-AP MRDIMM-8800 (128c, 630.7 GB/s STREAM, job 441275)</text>',
]

for tick in (0, 25, 50, 75, 100):
    xt = x2(tick)
    col = "#dc2626" if tick == 100 else ("#94a3b8" if tick == 75 else "#e2e8f0")
    dash = 'stroke-dasharray="6,4"' if tick == 100 else ('stroke-dasharray="3,3"' if tick == 75 else "")
    sw = "2" if tick == 100 else "1"
    lines2.append(f'  <line x1="{xt:.1f}" y1="{T2}" x2="{xt:.1f}" y2="{H2-B2}" stroke="{col}" stroke-width="{sw}" {dash}/>')
    lines2.append(f'  <text x="{xt:.1f}" y="{H2-B2+18}" text-anchor="middle" font-size="11" fill="#334155">{tick}%</text>')

lines2.append(f'  <text x="{x2(100):.1f}" y="{T2-6}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#dc2626">100% Roofline</text>')

for i, (lbl, epct, etxt, gpct, gtxt) in enumerate(bar_rows):
    cy = T2 + i * RH2 + RH2 / 2
    bh = RH2 * 0.34
    lines2.append(f'  <text x="{L2-12}" y="{cy+4:.1f}" text-anchor="end" font-size="12" font-weight="600" fill="#1e293b">{lbl}</text>')
    # EMR bar (top, blue)
    ew = max(2.0, x2(epct) - L2)
    lines2.append(f'  <rect x="{L2}" y="{cy-bh-1.5:.1f}" width="{ew:.1f}" height="{bh:.1f}" rx="3" fill="#2563eb" stroke="#1e293b" stroke-width="0.5"/>')
    lines2.append(f'  <text x="{L2+ew+7:.1f}" y="{cy-bh/2+2:.1f}" font-size="10.5" font-weight="700" fill="#1d4ed8">EMR {epct:.0f}% | {etxt}</text>')
    # GNR bar (bottom, teal)
    gw = max(2.0, x2(gpct) - L2)
    lines2.append(f'  <rect x="{L2}" y="{cy+1.5:.1f}" width="{gw:.1f}" height="{bh:.1f}" rx="3" fill="#0d9488" stroke="#1e293b" stroke-width="0.5"/>')
    lines2.append(f'  <text x="{L2+gw+7:.1f}" y="{cy+bh/2+5:.1f}" font-size="10.5" font-weight="700" fill="#0f766e">GNR {gpct:.0f}% | {gtxt}</text>')

lines2.append(f'  <text x="{L2+PW2/2:.1f}" y="{H2-36}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">% of Platform 1-Socket Roofline (*L3-assisted capped at 100%)</text>')
lines2.append(f'  <rect x="{L2}" y="{H2-22}" width="14" height="12" rx="2" fill="#2563eb"/>')
lines2.append(f'  <text x="{L2+20}" y="{H2-12}" font-size="11.5" fill="#1e293b">EMR DDR5-5600 (64c/sock, 291.3 GB/s)</text>')
lines2.append(f'  <rect x="{L2+290}" y="{H2-22}" width="14" height="12" rx="2" fill="#0d9488"/>')
lines2.append(f'  <text x="{L2+310}" y="{H2-12}" font-size="11.5" fill="#1e293b">GNR-AP MRDIMM-8800 (128c/sock, 630.7 GB/s)</text>')
lines2.append("</svg>")

s2 = ROOT / "docs/plots/nem3_kernels_best_emr_gnr_v1.svg"
p2 = ROOT / "docs/plots/nem3_kernels_best_emr_gnr_v1.png"
s2.write_text("\n".join(lines2))
subprocess.run(["rsvg-convert", str(s2), "-o", str(p2)], check=True)
print(f"WROTE {p2} ({p2.stat().st_size} bytes)")
