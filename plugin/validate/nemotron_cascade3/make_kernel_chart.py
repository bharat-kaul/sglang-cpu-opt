#!/usr/bin/env python3
"""Generate data-driven EMR Optimized-vs-Roofline standalone kernel chart from phase1_kernels_441227.json (SVG -> PNG)."""

import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
DATA = json.loads((ROOT / "plugin/validate/nemotron_cascade3/results/phase1_kernels_441240.json").read_text())

# True 1-socket EMR DDR5-5600 (8-ch x 5600 MT/s x 8B) ceilings:
#   Datasheet wire peak = 358.4 GB/s; measured 1 GB cold DRAM read = 291.3 GB/s (job 441265);
#   EMR per-socket L3 = 320 MB (ops <= 320 MB are L3-assisted); 1-sock FP32 peak = 3863.6 GF/s.
DRAM_BW = 291.3
FP32_PEAK = 3863.6
b = DATA["benchmarks"]
d = DATA["donor_audit"]

rows = [
    ("K1 relu2_fused_moe (M=32, 2.0GB DRAM)", 268.7 / DRAM_BW * 100.0,
     "269 GB/s (95% of sgl_kernel MoE, 5.1x)", "#2563eb"),
    ("K2b mamba2_chunk_scan AMX (B=1 S=1024)", b["K2_mamba2_chunk_scan"]["B1_S1024"]["achieved_bf16_amx_gflops"] / FP32_PEAK * 100.0,
     f"{b['K2_mamba2_chunk_scan']['B1_S1024']['achieved_bf16_amx_gflops']:.0f} GF/s ({b['K2_mamba2_chunk_scan']['B1_S1024']['amx_speedup']:.1f}x vs FP32)", "#2563eb"),
    ("K3 selective_state_upd (B=64, 268MB L3*)", min(100.0, b["K3_selective_state_update"]["B=64"]["achieved_bw_gbs"] / DRAM_BW * 100.0),
     f"{b['K3_selective_state_update']['B=64']['achieved_bw_gbs']:.0f} GB/s (L3-assisted, {b['K3_selective_state_update']['B=64']['speedup']:.0f}x)", "#2563eb"),
    ("K4 gated_rmsnorm (T=1024, 25MB L3*)", min(100.0, b["K4_gated_rmsnorm"]["T=1024"]["achieved_bw_gbs"] / DRAM_BW * 100.0),
     f"{b['K4_gated_rmsnorm']['T=1024']['achieved_bw_gbs']:.0f} GB/s (L3-assisted, {b['K4_gated_rmsnorm']['T=1024']['speedup']:.0f}x)", "#2563eb"),
    ("Donor: sgl_kernel MoE (M=32, 2.1GB DRAM)", 282.3 / DRAM_BW * 100.0,
     "282 GB/s (upstream AMX MoE peer)", "#059669"),
    ("Donor: weight_packed_linear (55MB L3*)", min(100.0, d["weight_packed_linear_mamba_inproj"]["M=1"]["bw_gbs"] / DRAM_BW * 100.0),
     f"{d['weight_packed_linear_mamba_inproj']['M=1']['bw_gbs']:.0f} GB/s (L3-assisted)", "#059669"),
    ("Donor: causal_conv1d_fwd (T=1024, 25MB)", d["causal_conv1d_C6144"]["fwd_T=1024"]["bw_gbs"] / DRAM_BW * 100.0,
     f"{d['causal_conv1d_C6144']['fwd_T=1024']['bw_gbs']:.0f} GB/s", "#059669"),
]

W, H = 1040, 480
L_MARGIN, R_MARGIN, T_MARGIN, B_MARGIN = 300, 210, 72, 75
PLOT_W = W - L_MARGIN - R_MARGIN
MAX_X = 115.0
ROW_H = (H - T_MARGIN - B_MARGIN) / len(rows)

def x_of(pct):
    return L_MARGIN + (pct / MAX_X) * PLOT_W

lines = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#ffffff;font-family:Inter,Arial,sans-serif">',
    f'  <text x="{W/2}" y="30" text-anchor="middle" font-size="18" font-weight="700" fill="#0f172a">Nemotron-Labs-Cascade-3-30B-A3B — Standalone CPU Kernels vs. EMR Roofline</text>',
    f'  <text x="{W/2}" y="52" text-anchor="middle" font-size="12" fill="#475569">1-Socket EMR DDR5600 (Xeon 8592+, NUMA 0 / 64c, cold-cache LLC-flushed streaming, job 441240)</text>',
]

# Grid & ticks
for tick in (0, 25, 50, 75, 100):
    xt = x_of(tick)
    col = "#dc2626" if tick == 100 else ("#94a3b8" if tick == 75 else "#e2e8f0")
    dash = 'stroke-dasharray="6,4"' if tick == 100 else ('stroke-dasharray="3,3"' if tick == 75 else "")
    sw = "2" if tick == 100 else "1"
    lines.append(f'  <line x1="{xt:.1f}" y1="{T_MARGIN}" x2="{xt:.1f}" y2="{H-B_MARGIN}" stroke="{col}" stroke-width="{sw}" {dash}/>')
    lines.append(f'  <text x="{xt:.1f}" y="{H-B_MARGIN+18}" text-anchor="middle" font-size="11" fill="#334155">{tick}%</text>')

lines.append(f'  <text x="{x_of(100):.1f}" y="{T_MARGIN-6}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#dc2626">100% Roofline</text>')

for i, (label, pct, annot, color) in enumerate(rows):
    cy = T_MARGIN + i * ROW_H + ROW_H / 2
    bh = ROW_H * 0.58
    by = cy - bh / 2
    bw = max(2.0, (min(pct, MAX_X) / MAX_X) * PLOT_W)
    lines.append(f'  <text x="{L_MARGIN-12}" y="{cy+4:.1f}" text-anchor="end" font-size="12.5" font-weight="600" fill="#1e293b">{label}</text>')
    lines.append(f'  <rect x="{L_MARGIN}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="4" fill="{color}" stroke="#1e293b" stroke-width="0.6"/>')
    lines.append(f'  <text x="{L_MARGIN + bw + 8:.1f}" y="{cy+4:.1f}" font-size="12" font-weight="700" fill="#0f172a">{pct:.1f}%  |  {annot}</text>')

# X-axis label & legend
lines.append(f'  <text x="{L_MARGIN + PLOT_W/2:.1f}" y="{H-36}" text-anchor="middle" font-size="11.5" font-weight="600" fill="#334155">% of 1-Socket EMR DDR5-5600 Roofline (291.3 GB/s 1GB DRAM read / 3,864 GF/s FP32; *L3≤320MB capped at 100%)</text>')
lines.append(f'  <rect x="{L_MARGIN}" y="{H-22}" width="14" height="12" rx="2" fill="#2563eb"/>')
lines.append(f'  <text x="{L_MARGIN+20}" y="{H-12}" font-size="11.5" fill="#1e293b">Authored C++/AVX-512/AMX (K1–K4)</text>')
lines.append(f'  <rect x="{L_MARGIN+250}" y="{H-22}" width="14" height="12" rx="2" fill="#059669"/>')
lines.append(f'  <text x="{L_MARGIN+270}" y="{H-12}" font-size="11.5" fill="#1e293b">Audited Native C++ Donors (sgl_kernel)</text>')
lines.append("</svg>")

svg_path = ROOT / "docs/plots/nem3_kernels_emr_v3.svg"
png_path = ROOT / "docs/plots/nem3_kernels_emr_v3.png"
svg_path.parent.mkdir(parents=True, exist_ok=True)
svg_path.write_text("\n".join(lines))
subprocess.run(["rsvg-convert", str(svg_path), "-o", str(png_path)], check=True)
print(f"WROTE {png_path} ({png_path.stat().st_size} bytes)")

