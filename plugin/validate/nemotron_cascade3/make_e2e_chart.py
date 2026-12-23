#!/usr/bin/env python3
"""Generate succinct data-driven E2E Roofline vs. Measured chart for Nemotron-Cascade-3 on EMR DDR5600."""

import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
tp1_1 = json.loads((ROOT / "plugin/validate/nemotron_cascade3/results/cpu_bringup_441211.json").read_text())["bench"]
tp1_2 = json.loads((ROOT / "plugin/validate/nemotron_cascade3/results/cpu_e2e_tp1_rep2_441235.json").read_text())["bench"]
tp2_1 = json.loads((ROOT / "plugin/validate/nemotron_cascade3/results/cpu_e2e_tp2_amx_441242.json").read_text())["bench"]
tp2_2 = json.loads((ROOT / "plugin/validate/nemotron_cascade3/results/cpu_e2e_final_tp2_441276.json").read_text())["bench"]

# 2-node means for both TP=1 (32c) and TP=2 (64c, K2b AMX)
tp1_p1 = (tp1_1["B1_S1024_G64"]["prefill_tok_s"] + tp1_2["B1_S1024_G64"]["prefill_tok_s"]) / 2
tp1_d1 = (tp1_1["B1_S1024_G64"]["decode_tok_s"] + tp1_2["B1_S1024_G64"]["decode_tok_s"]) / 2
tp1_p32 = (tp1_1["B32_S1024_G64"]["prefill_tok_s"] + tp1_2["B32_S1024_G64"]["prefill_tok_s"]) / 2
tp1_d32 = (tp1_1["B32_S1024_G64"]["decode_agg_tok_s"] + tp1_2["B32_S1024_G64"]["decode_agg_tok_s"]) / 2

tp2_p1 = (tp2_1["B1_S1024_G64"]["prefill_tok_s"] + tp2_2["B1_S1024_G64"]["prefill_tok_s"]) / 2
tp2_d1 = (tp2_1["B1_S1024_G64"]["decode_tok_s"] + tp2_2["B1_S1024_G64"]["decode_tok_s"]) / 2
tp2_p32 = (tp2_1["B32_S1024_G64"]["prefill_tok_s"] + tp2_2["B32_S1024_G64"]["prefill_tok_s"]) / 2
tp2_d32 = (tp2_1["B32_S1024_G64"]["decode_agg_tok_s"] + tp2_2["B32_S1024_G64"]["decode_agg_tok_s"]) / 2

# True 8-ch DDR5-5600 datasheet wire ceilings (358.4 GB/s/sock, 716.8 GB/s 2-sock) & uPP BF16 GEMM (10.96/21.92 TF/s)
panels = [
    ("Prefill Throughput (tok/s, S=1024)", [
        ("TP=1 B=1", tp1_p1, 1789.3),
        ("TP=1 B=32", tp1_p32, 1789.3),
        ("TP=2 B=1", tp2_p1, 3578.6),
        ("TP=2 B=32", tp2_p32, 3578.6),
    ], 4100.0),
    ("Decode Throughput (agg. tok/s, S=1024)", [
        ("TP=1 B=1", tp1_d1, 54.5),
        ("TP=1 B=32*", tp1_d32, 215.6),
        ("TP=2 B=1", tp2_d1, 109.0),
        ("TP=2 B=32*", tp2_d32, 431.2),
    ], 640.0),
]

W, H = 1080, 440
lines = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" style="background:#ffffff;font-family:Inter,Arial,sans-serif">',
    f'  <text x="{W/2}" y="28" text-anchor="middle" font-size="18" font-weight="700" fill="#0f172a">Nemotron-Labs-Cascade-3-30B-A3B — E2E Measured vs. Calculated Roofline (EMR DDR5600)</text>',
    f'  <text x="{W/2}" y="48" text-anchor="middle" font-size="11.5" fill="#475569">2-node means: TP=1 (32c, 441211/441235) &amp; TP=2 (64c, K2b AMX, 441242/441276) · 8-ch DDR5-5600 (358.4 GB/s/sock wire) · *real routing &lt; uniform</text>',
]

for p_idx, (title, items, max_v) in enumerate(panels):
    px0 = 65 + p_idx * 525
    pw = 455
    py0, py1 = 90, 355
    ph = py1 - py0
    lines.append(f'  <text x="{px0 + pw/2}" y="76" text-anchor="middle" font-size="13.5" font-weight="700" fill="#1e293b">{title}</text>')
    lines.append(f'  <line x1="{px0}" y1="{py1}" x2="{px0+pw}" y2="{py1}" stroke="#334155" stroke-width="1.2"/>')
    lines.append(f'  <line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py1}" stroke="#334155" stroke-width="1.2"/>')

    # 4 horizontal gridlines
    for frac in (0.25, 0.5, 0.75, 1.0):
        gy = py1 - frac * ph
        gv = max_v * frac
        lines.append(f'  <line x1="{px0}" y1="{gy:.1f}" x2="{px0+pw}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        lines.append(f'  <text x="{px0-8}" y="{gy+4:.1f}" text-anchor="end" font-size="10.5" fill="#475569">{gv:.0f}</text>')

    grp_w = pw / len(items)
    bar_w = grp_w * 0.34
    for i, (lbl, meas, roof) in enumerate(items):
        gx = px0 + i * grp_w + grp_w * 0.14
        mh = (meas / max_v) * ph
        rh = (roof / max_v) * ph
        pct = (meas / roof) * 100.0
        # Roofline bar (light slate)
        lines.append(f'  <rect x="{gx + bar_w + 4:.1f}" y="{py1 - rh:.1f}" width="{bar_w:.1f}" height="{rh:.1f}" rx="3" fill="#cbd5e1" stroke="#64748b" stroke-width="0.8"/>')
        lines.append(f'  <text x="{gx + bar_w + 4 + bar_w/2:.1f}" y="{py1 - rh - 5:.1f}" text-anchor="middle" font-size="9.5" fill="#475569">{roof:.0f}</text>')
        # Measured bar (blue)
        lines.append(f'  <rect x="{gx:.1f}" y="{py1 - mh:.1f}" width="{bar_w:.1f}" height="{mh:.1f}" rx="3" fill="#2563eb" stroke="#1e293b" stroke-width="0.8"/>')
        lines.append(f'  <text x="{gx + bar_w/2:.1f}" y="{py1 - mh - 5:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="#0f172a">{meas:.0f}</text>')
        lines.append(f'  <text x="{gx + bar_w:.1f}" y="{py1 + 16:.1f}" text-anchor="middle" font-size="11" font-weight="600" fill="#1e293b">{lbl}</text>')
        lines.append(f'  <text x="{gx + bar_w:.1f}" y="{py1 + 31:.1f}" text-anchor="middle" font-size="10" fill="#2563eb">({pct:.0f}% roof)</text>')

# Legend
lines.append(f'  <rect x="{W/2 - 210}" y="{H-26}" width="14" height="12" rx="2" fill="#2563eb"/>')
lines.append(f'  <text x="{W/2 - 190}" y="{H-16}" font-size="11.5" fill="#1e293b">Measured E2E (Native C++ K1–K5)</text>')
lines.append(f'  <rect x="{W/2 + 40}" y="{H-26}" width="14" height="12" rx="2" fill="#cbd5e1" stroke="#64748b" stroke-width="0.8"/>')
lines.append(f'  <text x="{W/2 + 60}" y="{H-16}" font-size="11.5" fill="#1e293b">Calculated Idealized Roofline (uniform routing)</text>')
lines.append("</svg>")

svg_path = ROOT / "docs/plots/nem3_e2e_emr_v2.svg"
png_path = ROOT / "docs/plots/nem3_e2e_emr_v2.png"
svg_path.write_text("\n".join(lines))
subprocess.run(["rsvg-convert", str(svg_path), "-o", str(png_path)], check=True)
print(f"WROTE {png_path} ({png_path.stat().st_size} bytes)")
