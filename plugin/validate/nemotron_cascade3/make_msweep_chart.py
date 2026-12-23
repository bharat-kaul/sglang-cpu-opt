#!/usr/bin/env python3
"""Generate clean M=1..64 Best-Achievable Kernel Performance vs. Machine Peak BW chart (EMR DDR5-5600, BF16)."""

import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
DATA = json.loads((ROOT / "plugin/validate/nemotron_cascade3/results/best_per_m_emr_441419.json").read_text())
BEST = DATA["best_per_M"]

WIRE_PEAK = 358.4   # 8-ch DDR5-5600 x 8B per socket
DRAM_MEAS = 291.3   # measured 1GB cold DRAM read (job 441265)
MS = ["1", "4", "16", "32", "64"]

series = [
    ("K1 relu2_fused_moe (BF16, DRAM)", "K1_relu2_moe", "#2563eb", "o"),
    ("K3 selective_state_update (L3≤320MB)", "K3_ssm_update", "#059669", "s"),
    ("Donor: weight_packed_linear (55MB L3)", "Donor_packed_linear", "#7c3aed", "D"),
    ("Donor: causal_conv1d_update (≤6MB)", "Donor_conv1d_update", "#d97706", "^"),
    ("K4 gated_rmsnorm (≤1.5MB)", "K4_gated_rmsnorm", "#dc2626", "v"),
    ("Donor: rmsnorm_cpu (≤0.7MB)", "Donor_rmsnorm", "#64748b", "x"),
]

W, H = 1080, 500
L, R, T, B = 78, 285, 76, 68
PW, PH = W - L - R, H - T - B
MAX_Y = 720.0

def x_of(idx):
    return L + (idx / (len(MS) - 1)) * PW

def y_of(bw):
    return T + PH - (min(bw, MAX_Y) / MAX_Y) * PH

lines = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#ffffff;font-family:Inter,Arial,sans-serif">',
    f'  <text x="{W/2}" y="28" text-anchor="middle" font-size="18" font-weight="700" fill="#0f172a">Nemotron-Labs-Cascade-3-30B-A3B (BF16) — Best Kernel BW Across M = 1..64 (EMR)</text>',
    f'  <text x="{W/2}" y="49" text-anchor="middle" font-size="11.5" fill="#475569">Best achievable per M across threads (1..64t) · 1-Socket EMR DDR5-5600 (NUMA 0, cold-cache streaming, job 441419)</text>',
]

# Y gridlines
for yv in (0, 100, 200, 300, 400, 500, 600, 700):
    yy = y_of(yv)
    lines.append(f'  <line x1="{L}" y1="{yy:.1f}" x2="{L+PW}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
    lines.append(f'  <text x="{L-10}" y="{yy+4:.1f}" text-anchor="end" font-size="11" fill="#475569">{yv}</text>')

# X gridlines & labels
for i, m in enumerate(MS):
    xx = x_of(i)
    lines.append(f'  <line x1="{xx:.1f}" y1="{T}" x2="{xx:.1f}" y2="{T+PH}" stroke="#f1f5f9" stroke-width="1"/>')
    lines.append(f'  <text x="{xx:.1f}" y="{T+PH+22}" text-anchor="middle" font-size="12" font-weight="700" fill="#1e293b">M={m}</text>')

# Axes
lines.append(f'  <line x1="{L}" y1="{T+PH}" x2="{L+PW}" y2="{T+PH}" stroke="#334155" stroke-width="1.4"/>')
lines.append(f'  <line x1="{L}" y1="{T}" x2="{L}" y2="{T+PH}" stroke="#334155" stroke-width="1.4"/>')
lines.append(f'  <text x="20" y="{T+PH/2}" transform="rotate(-90 20 {T+PH/2})" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">Achieved Bandwidth (GB/s)</text>')
lines.append(f'  <text x="{L+PW/2}" y="{H-14}" text-anchor="middle" font-size="12" font-weight="600" fill="#334155">Batch / Token Count (M) — Optimal Thread Count per M</text>')

# Roofline reference lines
yw = y_of(WIRE_PEAK)
yd = y_of(DRAM_MEAS)
lines.append(f'  <line x1="{L}" y1="{yw:.1f}" x2="{L+PW}" y2="{yw:.1f}" stroke="#dc2626" stroke-width="2" stroke-dasharray="7,4"/>')
lines.append(f'  <text x="{L+PW+8}" y="{yw+4:.1f}" font-size="10.5" font-weight="700" fill="#dc2626">358.4 GB/s Wire Peak</text>')
lines.append(f'  <line x1="{L}" y1="{yd:.1f}" x2="{L+PW}" y2="{yd:.1f}" stroke="#ea580c" stroke-width="1.5" stroke-dasharray="4,3"/>')
lines.append(f'  <text x="{L+PW+8}" y="{yd+4:.1f}" font-size="10.5" font-weight="600" fill="#ea580c">291.3 GB/s Cold DRAM</text>')

# Plot each kernel curve
for idx, (label, key, col, _mk) in enumerate(series):
    pts = [(x_of(i), y_of(BEST[key][m]["bw_gbs"]), BEST[key][m]["bw_gbs"]) for i, m in enumerate(MS)]
    poly = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
    lines.append(f'  <polyline fill="none" stroke="{col}" stroke-width="2.6" points="{poly}"/>')
    for i, (x, y, bw) in enumerate(pts):
        lines.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{col}" stroke="#ffffff" stroke-width="1.2"/>')
        if i in (0, 4) or (key == "K1_relu2_moe" and i == 3):
            dy = -9 if key != "Donor_rmsnorm" else 14
            lines.append(f'  <text x="{x:.1f}" y="{y+dy:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="{col}">{bw:.0f}</text>')

# Legend box on right
ly0 = T + 18
lines.append(f'  <text x="{L+PW+12}" y="{ly0}" font-size="11.5" font-weight="700" fill="#0f172a">Kernels (BF16 / FP32 state)</text>')
for idx, (label, key, col, _mk) in enumerate(series):
    ly = ly0 + 22 + idx * 24
    lines.append(f'  <line x1="{L+PW+12}" y1="{ly-4}" x2="{L+PW+30}" y2="{ly-4}" stroke="{col}" stroke-width="3"/>')
    lines.append(f'  <circle cx="{L+PW+21}" cy="{ly-4}" r="3.5" fill="{col}"/>')
    lines.append(f'  <text x="{L+PW+36}" y="{ly}" font-size="10.5" fill="#1e293b">{label}</text>')

lines.append(f'  <text x="{L+PW+12}" y="{T+PH-20}" font-size="9.5" fill="#475569">Note: Curves &gt; 358 GB/s fit</text>')
lines.append(f'  <text x="{L+PW+12}" y="{T+PH-7}" font-size="9.5" fill="#475569">inside EMR 320 MB/sock L3.</text>')
lines.append("</svg>")

svg_path = ROOT / "docs/plots/nem3_kernels_msweep_emr_v1.svg"
png_path = ROOT / "docs/plots/nem3_kernels_msweep_emr_v1.png"
svg_path.write_text("\n".join(lines))
subprocess.run(["rsvg-convert", str(svg_path), "-o", str(png_path)], check=True)
print(f"WROTE {png_path} ({png_path.stat().st_size} bytes)")
