#!/usr/bin/env python3
"""Render DSv4 Stage 1+2 + M1/M2 real-weight EMR progression chart from committed JSON summaries."""
import json
import statistics
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "plugin/validate/results/dsv4_stage12_emr_429141_429142.json"
M12_DIR = REPO / "plugin/validate/results/stage12_m12"
OUT_SVG = REPO / "docs/plots/dsv4_stage12_emr_v2.svg"
OUT_PNG = REPO / "docs/plots/dsv4_stage12_emr_v2.png"

COLORS = {
    "base": "#c0504d",
    "stage1": "#d9822b",
    "stage12": "#18796e",
    "stage12_m12": "#0e9f6e",
    "stage12_tp2": "#1d4f91",
}
LABELS = {
    "base": "Base (1-sock 32t)",
    "stage1": "Stage 1 (all-C++)",
    "stage12": "Stage 1+2 (1-reg MoE)",
    "stage12_m12": "Stage 1+2+M1+M2 (BF16 AMX)",
    "stage12_tp2": "Stage 1+2 TP2 (2-sock 64c)",
}


def draw_panel(x0, y0, pw, ph, title, subtitle, groups, ymax, unit):
    out = []
    out.append(f'<text x="{x0}" y="{y0 - 24}" font-size="16" font-weight="700" fill="#1a2433">{title}</text>')
    out.append(f'<text x="{x0}" y="{y0 - 7}" font-size="11.5" fill="#526075">{subtitle}</text>')
    # Gridlines
    for i in range(5):
        val = ymax * i / 4.0
        yy = y0 + ph - (ph * i / 4.0)
        out.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0 + pw}" y2="{yy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        out.append(f'<text x="{x0 - 8}" y="{yy + 4:.1f}" text-anchor="end" font-size="11" fill="#526075">{val:.0f}</text>')
    out.append(f'<line x1="{x0}" y1="{y0 + ph}" x2="{x0 + pw}" y2="{y0 + ph}" stroke="#94a3b8" stroke-width="1.2"/>')

    gw = pw / len(groups)
    for gi, (glabel, bars) in enumerate(groups):
        gx = x0 + gi * gw
        nb = len(bars)
        bw = min(34, (gw - 26) / nb)
        gap = 5
        total_w = nb * bw + (nb - 1) * gap
        bx0 = gx + (gw - total_w) / 2.0
        for bi, (arm, val, ratio_txt) in enumerate(bars):
            bh = max(2.0, ph * (val / ymax))
            bx = bx0 + bi * (bw + gap)
            by = y0 + ph - bh
            out.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" rx="3" fill="{COLORS[arm]}"/>')
            out.append(f'<text x="{bx + bw/2:.1f}" y="{by - 6:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="#1a2433">{val:.1f}</text>')
            if ratio_txt:
                out.append(f'<text x="{bx + bw/2:.1f}" y="{by - 18:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="{COLORS[arm]}">{ratio_txt}</text>')
        out.append(f'<text x="{gx + gw/2:.1f}" y="{y0 + ph + 18}" text-anchor="middle" font-size="12" font-weight="600" fill="#1a2433">{glabel}</text>')
    return "\n".join(out)


def main():
    d = json.loads(DATA.read_text())
    arms = d["arms"]
    paired = d["paired_speedups"]

    # Load 3-node replicated M1+M2 paired A/B (job 437586)
    m12_nodes = {}
    for f in sorted(M12_DIR.glob("ab_43758*_*.json")):
        j = json.loads(f.read_text())
        m12_nodes.setdefault(j["hostname"], {})[j["arm"]] = j

    W, H = 1280, 565

    pref_groups = []
    dec_groups = []
    for wk, glabel in [("B1_S128_G16", "B1 / S128"), ("B32_S128_G8", "B32 / S128"), ("B1_S1024_G8", "B1 / S1024")]:
        b_p = arms["base"]["workloads"][wk]["prefill_median"]
        s1_p = arms["stage1"]["workloads"][wk]["prefill_median"]
        s12_p = arms["stage12"]["workloads"][wk]["prefill_median"]
        m12_p = statistics.median(m12_nodes[n]["stage12_m12"]["workloads"][wk]["prefill_tok_s_median"] for n in m12_nodes)
        m12_p_pair = statistics.median(
            m12_nodes[n]["stage12_m12"]["workloads"][wk]["prefill_tok_s_median"]
            / m12_nodes[n]["stage12_prev"]["workloads"][wk]["prefill_tok_s_median"]
            for n in m12_nodes
        )
        tp2_p = arms["stage12_tp2"]["workloads"][wk]["prefill_median"]
        pref_groups.append((glabel, [
            ("base", b_p, ""),
            ("stage1", s1_p, f"{paired[wk]['stage1']['prefill_median']:.2f}x"),
            ("stage12", s12_p, f"{paired[wk]['stage12']['prefill_median']:.2f}x"),
            ("stage12_m12", m12_p, f"{paired[wk]['stage12']['prefill_median'] * m12_p_pair:.2f}x"),
            ("stage12_tp2", tp2_p, f"{tp2_p / b_p:.2f}x"),
        ]))

        b_d = arms["base"]["workloads"][wk]["decode_median"]
        s1_d = arms["stage1"]["workloads"][wk]["decode_median"]
        s12_d = arms["stage12"]["workloads"][wk]["decode_median"]
        m12_d = statistics.median(m12_nodes[n]["stage12_m12"]["workloads"][wk]["decode_tok_s_median"] for n in m12_nodes)
        m12_d_pair = statistics.median(
            m12_nodes[n]["stage12_m12"]["workloads"][wk]["decode_tok_s_median"]
            / m12_nodes[n]["stage12_prev"]["workloads"][wk]["decode_tok_s_median"]
            for n in m12_nodes
        )
        tp2_d = arms["stage12_tp2"]["workloads"][wk]["decode_median"]
        dec_groups.append((glabel, [
            ("base", b_d, ""),
            ("stage1", s1_d, f"{paired[wk]['stage1']['decode_median']:.2f}x"),
            ("stage12", s12_d, f"{paired[wk]['stage12']['decode_median']:.2f}x"),
            ("stage12_m12", m12_d, f"{paired[wk]['stage12']['decode_median'] * m12_d_pair:.2f}x"),
            ("stage12_tp2", tp2_d, f"{tp2_d / b_d:.2f}x"),
        ]))

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="DejaVu Sans, Arial, sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="36" y="34" font-size="18.5" font-weight="700" fill="#0f172a">DeepSeek-V4-Flash Real-Weight EMR Progression — Stage 1 + Stage 2 + M1/M2 (Fused mHC &amp; BF16 AMX Sparse Attend)</text>',
        '<text x="36" y="54" font-size="12" fill="#475569">3-node medians (429141/429142 + M1/M2 paired A/B 437586), 43L MXFP4 · Same-build GSM8K (437602): 1,254/1,311 (95.65%, 0 invalid vs. GPU 94.97%) · eager=0</text>',
    ]
    # Legend
    lx = 36
    for arm, step in [("base", 185), ("stage1", 185), ("stage12", 215), ("stage12_m12", 285), ("stage12_tp2", 260)]:
        svg.append(f'<rect x="{lx}" y="68" width="14" height="14" rx="2" fill="{COLORS[arm]}"/>')
        svg.append(f'<text x="{lx + 20}" y="79" font-size="11.5" fill="#1e293b">{LABELS[arm]}</text>')
        lx += step

    svg.append(draw_panel(64, 145, 555, 345, "Prefill Throughput (tok/s)", "Higher is better · M1+M2 adds +5.5–12.2% over Stage 1+2 (cumul. up to 1.60x 1-sock)", pref_groups, 240.0, "tok/s"))
    svg.append(draw_panel(685, 145, 555, 345, "Decode Throughput (tok/s)", "Higher is better · M1+M2 adds +6.4–23.8% over Stage 1+2 (B32: 46.4 tok/s; TP2 B64: 73.0)", dec_groups, 64.0, "tok/s"))
    svg.append('<text x="36" y="546" font-size="10.5" fill="#64748b">Sources: plugin/validate/results/dsv4_stage12_emr_429141_429142.json + stage12_m12/ab_43758*_*.json (paired 3-node EMR) + gsm8k_437602 (8 shards, 3.72 node-h).</text>')
    svg.append("</svg>")
    OUT_SVG.write_text("\n".join(svg) + "\n")
    subprocess.run(["rsvg-convert", "-z", "2", str(OUT_SVG), "-o", str(OUT_PNG)], check=True)
    print(f"Rendered {OUT_PNG} ({OUT_PNG.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
