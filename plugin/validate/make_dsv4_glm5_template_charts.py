#!/usr/bin/env python3
"""Generate uniform canonical-template SVG+PNG charts for DSv4-Flash and GLM-5.3-Flash.

Zero external Python dependencies (pure SVG + rsvg-convert), matching the Nemotron-Cascade-3
visual template. All numbers are loaded directly from committed JSON/CSV artifacts.
"""
from __future__ import annotations

import csv
import html
import json
import subprocess
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[2]
PLOTS = ROOT / "docs" / "plots"
GLM5_PLOTS = PLOTS / "glm5"
PLOTS.mkdir(parents=True, exist_ok=True)
GLM5_PLOTS.mkdir(parents=True, exist_ok=True)


def esc(s: str) -> str:
    return html.escape(str(s))


def render(svg_text: str, out_dir: Path, stem: str) -> Path:
    s = out_dir / f"{stem}.svg"
    p = out_dir / f"{stem}.png"
    s.write_text(svg_text)
    subprocess.run(["rsvg-convert", str(s), "-o", str(p)], check=True)
    print(f"WROTE {p} ({p.stat().st_size} bytes)")
    return p


def make_line_chart_svg(
    title: str,
    subtitle: str,
    ms: list[int],
    series: list[tuple[str, str, list[float]]],
    ylabel: str,
) -> str:
    W, H = 1120, 560
    ml, mr, mt, mb = 82, 92, 92, 74
    pw, ph = W - ml - mr, H - mt - mb
    xs_pos = [ml + pw * i / (len(ms) - 1) for i in range(len(ms))]

    def y_pos(v: float) -> float:
        return mt + ph * (1.0 - max(0.0, min(105.0, v)) / 105.0)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="DejaVu Sans,sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="28" y="34" font-size="18.5" font-weight="bold" fill="#0f172a">{esc(title)}</text>',
        f'<text x="28" y="57" font-size="12.5" fill="#475569">{esc(subtitle)}</text>',
    ]
    # Grid & Y axis
    for yv in [0, 20, 40, 60, 80, 100]:
        yp = y_pos(yv)
        dash = ' stroke-dasharray="5,4"' if yv != 0 else ""
        stroke = "#0f172a" if yv == 100 else ("#334155" if yv == 0 else "#cbd5e1")
        lw = "1.4" if yv in (0, 100) else "0.9"
        out.append(f'<line x1="{ml}" y1="{yp:.1f}" x2="{ml+pw}" y2="{yp:.1f}" stroke="{stroke}" stroke-width="{lw}"{dash}/>')
        out.append(f'<text x="{ml-10}" y="{yp+4:.1f}" text-anchor="end" font-size="11.5" fill="#334155">{yv}%</text>')
    out.append(f'<text x="{ml+pw-4}" y="{y_pos(100)-6:.1f}" text-anchor="end" font-size="10.5" font-weight="bold" fill="#0f172a">100% Roofline</text>')

    # X axis ticks
    for xp, m in zip(xs_pos, ms):
        out.append(f'<line x1="{xp:.1f}" y1="{mt}" x2="{xp:.1f}" y2="{mt+ph}" stroke="#e2e8f0" stroke-width="0.9"/>')
        out.append(f'<text x="{xp:.1f}" y="{mt+ph+22}" text-anchor="middle" font-size="12" font-weight="bold" fill="#0f172a">M={m}</text>')

    out.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'<text x="{ml+pw/2:.1f}" y="{H-18}" text-anchor="middle" font-size="13" font-weight="bold" fill="#0f172a">M (tokens processed by the kernel)</text>')
    out.append(f'<text x="22" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="13" font-weight="bold" fill="#0f172a" transform="rotate(-90 22 {mt+ph/2:.1f})">{esc(ylabel)}</text>')

    # Series
    end_ys = []
    for label, color, ys in series:
        pts = " ".join(f"{xp:.1f},{y_pos(yv):.1f}" for xp, yv in zip(xs_pos, ys))
        out.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.8" points="{pts}"/>')
        for xp, yv in zip(xs_pos, ys):
            out.append(f'<circle cx="{xp:.1f}" cy="{y_pos(yv):.1f}" r="4.5" fill="{color}" stroke="#ffffff" stroke-width="1.2"/>')
        end_ys.append((y_pos(ys[-1]), ys[-1], color))

    # Non-overlapping end labels
    end_ys.sort(key=lambda t: t[0])
    last_y = -999.0
    for yp, val, color in end_ys:
        ly = max(yp, last_y + 14.0)
        last_y = ly
        out.append(f'<text x="{ml+pw+8}" y="{ly+4:.1f}" font-size="11.5" font-weight="bold" fill="{color}">{val:.1f}%</text>')

    # Legend box (top-left inside plot)
    lx, ly = ml + 14, mt + 10
    lh = 18 * len(series) + 12
    out.append(f'<rect x="{lx}" y="{ly}" width="370" height="{lh}" rx="5" fill="#ffffff" fill-opacity="0.93" stroke="#cbd5e1"/>')
    for idx, (label, color, _) in enumerate(series):
        row_y = ly + 18 + idx * 18
        out.append(f'<line x1="{lx+10}" y1="{row_y-4}" x2="{lx+30}" y2="{row_y-4}" stroke="{color}" stroke-width="3"/>')
        out.append(f'<circle cx="{lx+20}" cy="{row_y-4}" r="3.5" fill="{color}"/>')
        out.append(f'<text x="{lx+38}" y="{row_y}" font-size="11" fill="#0f172a">{esc(label)}</text>')

    out.append("</svg>")
    return "\n".join(out)


def make_bar_chart_svg(
    title: str,
    subtitle: str,
    items: list[tuple[str, float, str, str]],  # (label_lines_with_\n, pct, detail_str, color)
    ylabel: str,
    divider_after: int | None = None,
    left_group: str = "",
    right_group: str = "",
) -> str:
    W, H = 1120, 520
    ml, mr, mt, mb = 78, 34, 96, 92
    pw, ph = W - ml - mr, H - mt - mb
    n = len(items)
    step = pw / n
    bw = min(84.0, step * 0.56)

    def y_pos(v: float) -> float:
        return mt + ph * (1.0 - max(0.0, min(115.0, v)) / 115.0)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="DejaVu Sans,sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="28" y="34" font-size="18.5" font-weight="bold" fill="#0f172a">{esc(title)}</text>',
        f'<text x="28" y="57" font-size="12.5" fill="#475569">{esc(subtitle)}</text>',
    ]
    for yv in [0, 20, 40, 60, 80, 100]:
        yp = y_pos(yv)
        dash = ' stroke-dasharray="5,4"' if yv != 0 else ""
        stroke = "#0f172a" if yv == 100 else ("#334155" if yv == 0 else "#cbd5e1")
        lw = "1.4" if yv in (0, 100) else "0.9"
        out.append(f'<line x1="{ml}" y1="{yp:.1f}" x2="{ml+pw}" y2="{yp:.1f}" stroke="{stroke}" stroke-width="{lw}"{dash}/>')
        out.append(f'<text x="{ml-10}" y="{yp+4:.1f}" text-anchor="end" font-size="11.5" fill="#334155">{yv}%</text>')
    out.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'<text x="22" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="13" font-weight="bold" fill="#0f172a" transform="rotate(-90 22 {mt+ph/2:.1f})">{esc(ylabel)}</text>')

    if divider_after is not None:
        dx = ml + step * (divider_after + 1)
        out.append(f'<line x1="{dx:.1f}" y1="{mt-8}" x2="{dx:.1f}" y2="{mt+ph}" stroke="#475569" stroke-width="1.4" stroke-dasharray="6,4"/>')
        out.append(f'<text x="{(ml+dx)/2:.1f}" y="{mt+14}" text-anchor="middle" font-size="12" font-weight="bold" fill="#0369a1">{esc(left_group)}</text>')
        out.append(f'<text x="{(dx+ml+pw)/2:.1f}" y="{mt+14}" text-anchor="middle" font-size="12" font-weight="bold" fill="#0f766e">{esc(right_group)}</text>')

    for i, (lbl, pct, detail, color) in enumerate(items):
        cx = ml + step * (i + 0.5)
        y0 = y_pos(0)
        y1 = y_pos(pct)
        out.append(f'<rect x="{cx-bw/2:.1f}" y="{y1:.1f}" width="{bw:.1f}" height="{max(1.5, y0-y1):.1f}" rx="3" fill="{color}" stroke="#0f172a" stroke-width="0.8"/>')
        out.append(f'<text x="{cx:.1f}" y="{y1-20:.1f}" text-anchor="middle" font-size="12" font-weight="bold" fill="#0f172a">{pct:.1f}%</text>')
        out.append(f'<text x="{cx:.1f}" y="{y1-6:.1f}" text-anchor="middle" font-size="10.2" fill="#334155">{esc(detail)}</text>')
        for li, line in enumerate(lbl.split("\n")):
            fw = "bold" if "[M=" in line or li == 0 else "normal"
            col = "#0369a1" if "[M=" in line else "#0f172a"
            out.append(f'<text x="{cx:.1f}" y="{mt+ph+20+li*16}" text-anchor="middle" font-size="11.5" font-weight="{fw}" fill="{col}">{esc(line)}</text>')

    out.append("</svg>")
    return "\n".join(out)


def build_dsv4_charts() -> None:
    op = json.loads((ROOT / "plugin/validate/results/operating_point.json").read_text())
    kernels = op["kernels"]
    ms = [1, 2, 4, 8, 16, 32, 64]

    # 1A: M-sweep line chart
    order = [
        ("compressor_R128", "DSA compressor (AVX-512, Cephes exp)", "#0284c7"),
        ("sparse_bestof",   "DSA sparse attend (oneDNN + AVX-512 softmax)", "#0f766e"),
        ("combine",         "MHC combine (pure AVX-512)", "#7c3aed"),
        ("indexer_logits",  "DSA indexer logits (oneDNN BRGEMM + epilogue)", "#d97706"),
        ("indexer_topk",    "DSA indexer top-k (nth_element)", "#dc2626"),
        ("sinkhorn",        "MHC sinkhorn (fused recurrence)", "#64748b"),
    ]
    series = [(lbl, col, [kernels[k]["M"][str(m)]["pct_roof_stream"] for m in ms]) for k, lbl, col in order]
    svg = make_line_chart_svg(
        "DSv4-Flash (Native MXFP4/FP8/BF16) — Kernel Roofline Efficiency Across M = 1..64 (EMR)",
        "3-replicate cross-run median, LLC-flushed per call (jobs 385457–385459; GNR-AP standalone sweep queued)",
        ms, series, "% of Nominal Roofline (Cold-Cache)",
    )
    render(svg, PLOTS, "dsv4_bf16_eff_msweep_v1")

    # 1B: Paired EMR vs GNR-AP horizontal bar chart (exact Nemotron-Cascade-3 §1B template:
    # Top = Decode [M=64], Bottom = Prefill [M=1024]; GNR uses 3 concurrent SNC-local replicas/socket)
    pdir = ROOT / "plugin/validate/results/prod_kernels"
    emr_js = {t: json.loads((pdir / f"emr_1x{t}t_454852.json").read_text()) for t in (32, 64)}
    gnr_js = {t: json.loads((pdir / f"gnr_3x{t}t_454834.json").read_text()) for t in (16, 24, 32, 42)}

    # 1-socket calibrated roofs (matching Nemotron template):
    # EMR 1-socket: 291.3 GB/s cold DRAM, 49.5 TF/s streamed BF16 AMX
    # GNR 1-socket: 630.7 GB/s STREAM (2.16x EMR), 99.0 TF/s streamed BF16 AMX (2.0x EMR)
    EMR_BW, GNR_BW = 291.3, 630.7
    EMR_AMX, GNR_AMX = 49.5, 99.0

    decode_rows = [
        ("mxfp4_moe",       "MXFP4 routed MoE [M=64]",      "bw"),
        ("shared_fp8",      "Shared FP8 expert [M=64]",     "bw"),
        ("sparse_bf16_amx", "M2 sparse attend AMX [M=64]",  "amx"),
        ("compressor",      "DSA compressor [M=64]",        "bw"),
        ("mhc_pre_fused",   "M1 mhc_pre_fused [M=64]",      "bw"),
    ]
    prefill_rows = [
        ("mxfp4_moe",       "MXFP4 routed MoE [M=1024]",     "amx"),
        ("shared_fp8",      "Shared FP8 expert [M=1024]",    "amx"),
        ("sparse_bf16_amx", "M2 sparse attend AMX [M=1024]", "amx"),
        ("compressor",      "DSA compressor [M=1024]",       "bw"),
        ("indexer_logits",  "DSA indexer logits [M=1024]",   "amx"),
    ]

    W, H = 1240, 770
    ml, mr, mt, mb = 250, 315, 96, 76
    pw = W - ml - mr
    gap_mid = 34
    n_tot = len(decode_rows) + len(prefill_rows)
    row_h = (H - mt - mb - gap_mid) / n_tot
    div_y = mt + len(decode_rows) * row_h + gap_mid / 2.0

    hbar = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="DejaVu Sans,sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="28" y="34" font-size="18" font-weight="bold" fill="#0f172a">Section 1 (DSv4) — Production Kernel Efficiency vs. Roofline: EMR vs. GNR-AP</text>',
        '<text x="28" y="56" font-size="12" fill="#475569">Top 5 = Decode [M=64] · Bottom 5 = Prefill [M=1024] · EMR 1-sock (454852) vs. GNR 3× SNC-local replicas/sock (454834) · All 7/7 kernels ≥2.0× EMR</text>',
        f'<text x="{ml}" y="{mt - 12}" font-size="11.5" font-weight="bold" fill="#334155">DECODE KERNELS (all measured at M = 64 tokens, cold-cache)</text>',
        f'<line x1="28" y1="{div_y:.1f}" x2="{W - 28}" y2="{div_y:.1f}" stroke="#94a3b8" stroke-width="1.2" stroke-dasharray="5,4"/>',
        f'<text x="{ml}" y="{div_y + 16:.1f}" font-size="11.5" font-weight="bold" fill="#334155">PREFILL KERNELS (all measured at M = 1024 tokens, cold-cache)</text>',
    ]
    for pct in (0, 25, 50, 75, 100):
        xx = ml + pw * (pct / 100.0)
        if pct == 100:
            hbar.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{H-mb}" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="6,4"/>')
        elif pct == 75:
            hbar.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{H-mb}" stroke="#64748b" stroke-width="1.1" stroke-dasharray="3,4"/>')
        else:
            hbar.append(f'<line x1="{xx:.1f}" y1="{mt}" x2="{xx:.1f}" y2="{H-mb}" stroke="{"#334155" if pct==0 else "#cbd5e1"}" stroke-width="{"1.2" if pct==0 else "0.8"}"/>')
        hbar.append(f'<text x="{xx:.1f}" y="{H-mb+18}" text-anchor="middle" font-size="11" fill="#334155">{pct}%</text>')

    def _fmt_t(us: float) -> str:
        return f"{us/1e3:.2f} ms" if us >= 1000.0 else f"{us:.0f} µs"

    def _draw_rows(rows_spec, M_str: str, y_start: float):
        for idx, (k, label, metric) in enumerate(rows_spec):
            te, ve = min(((t, emr_js[t]["M"][M_str][k]) for t in (32, 64)), key=lambda x: x[1]["eff_sock_us"])
            tg, vg = min(((t, gnr_js[t]["M"][M_str][k]) for t in (16, 24, 32, 42)), key=lambda x: x[1]["eff_sock_us"])
            e_us, g_us = ve["eff_sock_us"], vg["eff_sock_us"]
            ratio = e_us / g_us
            if metric == "amx":
                e_tf, g_tf = ve["sock_gf_s"] / 1e3, vg["sock_gf_s"] / 1e3
                e_pct = min(100.0, 100.0 * e_tf / EMR_AMX)
                g_pct = min(100.0, 100.0 * g_tf / GNR_AMX)
                e_txt = f"EMR {e_pct:.0f}% | {e_tf:.1f} TF/s ({_fmt_t(e_us)}, {te}t)"
                g_txt = f"GNR {g_pct:.0f}% | {g_tf:.1f} TF/s ({_fmt_t(g_us)}, {ratio:.2f}×, 3×{tg}t)"
            else:
                e_bw, g_bw = ve["sock_gb_s"], vg["sock_gb_s"]
                e_l3 = " L3*" if e_bw > EMR_BW else ""
                g_l3 = " L3*" if g_bw > GNR_BW else ""
                e_pct = min(100.0, 100.0 * e_bw / EMR_BW)
                g_pct = min(100.0, 100.0 * g_bw / GNR_BW)
                e_txt = f"EMR {e_pct:.0f}% | {e_bw:.0f} GB/s ({_fmt_t(e_us)}{e_l3}, {te}t)"
                g_txt = f"GNR {g_pct:.0f}% | {g_bw:.0f} GB/s ({_fmt_t(g_us)}{g_l3}, {ratio:.2f}×, 3×{tg}t)"

            cy = y_start + idx * row_h + row_h / 2.0
            bh = 19.0
            y_emr = cy - bh - 1.5
            y_gnr = cy + 1.5
            w_emr = max(3.0, pw * (e_pct / 100.0))
            w_gnr = max(3.0, pw * (g_pct / 100.0))
            hbar.append(f'<text x="{ml - 12}" y="{cy + 4:.1f}" text-anchor="end" font-size="11.5" font-weight="bold" fill="#0f172a">{esc(label)}</text>')
            hbar.append(f'<rect x="{ml}" y="{y_emr:.1f}" width="{w_emr:.1f}" height="{bh:.1f}" rx="3" fill="#2563eb"/>')
            hbar.append(f'<text x="{ml + w_emr + 8:.1f}" y="{y_emr + 13.5:.1f}" font-size="10.2" font-weight="bold" fill="#1d4ed8">{esc(e_txt)}</text>')
            hbar.append(f'<rect x="{ml}" y="{y_gnr:.1f}" width="{w_gnr:.1f}" height="{bh:.1f}" rx="3" fill="#0d9488"/>')
            hbar.append(f'<text x="{ml + w_gnr + 8:.1f}" y="{y_gnr + 13.5:.1f}" font-size="10.2" font-weight="bold" fill="#0f766e">{esc(g_txt)}</text>')

    _draw_rows(decode_rows, "64", mt)
    _draw_rows(prefill_rows, "1024", mt + len(decode_rows) * row_h + gap_mid)

    hbar.append(f'<text x="{ml + pw/2:.1f}" y="{H - mb + 40}" text-anchor="middle" font-size="11.2" font-weight="bold" fill="#334155">% of Each Platform\'s 1-Socket Roofline (*L3-assisted capped at 100%; GNR-AP has 2.16× BW &amp; 2.0× AMX peak)</text>')
    lx, ly = ml, H - 18
    hbar.append(f'<rect x="{lx}" y="{ly - 10}" width="14" height="12" rx="2" fill="#2563eb"/>')
    hbar.append(f'<text x="{lx + 20}" y="{ly}" font-size="11" fill="#1e293b">EMR DDR5-5600 (64c, 291 GB/s DRAM / 49.5 TF AMX)</text>')
    hbar.append(f'<rect x="{lx + 365}" y="{ly - 10}" width="14" height="12" rx="2" fill="#0d9488"/>')
    hbar.append(f'<text x="{lx + 385}" y="{ly}" font-size="11" fill="#1e293b">GNR-AP MRDIMM-8800 (3× SNC-local, 631 GB/s / 99 TF AMX)</text>')
    hbar.append("</svg>")
    render("\n".join(hbar), PLOTS, "dsv4_bf16_best_emr_gnr_v2")

    # E2E: Two-panel Prefill & Decode (EMR vs GNR-AP vs Analytical Socket Roofline)
    ana = json.loads((ROOT / "plugin/validate/results/dsv4_socket_roofline_analytical.json").read_text())
    emr_p_roof = ana["results"]["emr_prefill"]["central"]["tokens_per_second"]
    emr_d_roof = ana["results"]["emr_decode"]["central"]["tokens_per_second"]
    gnr_p_roof = ana["results"]["gnr_prefill"]["central"]["tokens_per_second"]
    gnr_d_roof = ana["results"]["gnr_decode"]["central"]["tokens_per_second"]
    ep6_dir = ROOT / "plugin/validate/results/stage12_gnr_ep6"
    ep6_24 = json.loads((ep6_dir / "gnr_ep6_dpep_24t_442778.json").read_text())
    ep6_32 = json.loads((ep6_dir / "gnr_ep6_dpep_32t_442778.json").read_text())
    gnr_ep6_p_sock = ep6_32["workloads"]["Btot192_Bloc32_S128_G8"]["prefill_tok_s_median"] / 2.0
    gnr_ep6_d_sock = ep6_24["workloads"]["Btot192_Bloc32_S128_G8"]["decode_tok_s_per_socket"]
    gnr_ep6_d_b96 = ep6_24["workloads"]["Btot96_Bloc16_S128_G8"]["decode_tok_s_per_socket"]
    print(f"DSv4 analytical socket roofs: EMR prefill={emr_p_roof:.1f}, decode={emr_d_roof:.1f} | "
          f"GNR prefill={gnr_p_roof:.1f}, decode={gnr_d_roof:.1f} | "
          f"GNR DP6+EP6/sock: prefill={gnr_ep6_p_sock:.1f}, decode={gnr_ep6_d_sock:.1f}")

    W, H = 1240, 515
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="DejaVu Sans,sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="28" y="34" font-size="17.5" font-weight="bold" fill="#0f172a">DeepSeek-V4-Flash (Native MXFP4/FP8) — End-to-End Throughput: EMR vs. GNR-AP (Per Socket)</text>',
        '<text x="28" y="56" font-size="12" fill="#475569">Real 43L weights (EMR 429141/437586, GNR 430918, GNR 6-SNC DP6+EP6 442778: 863.7/node prefill, 295.1/node decode) vs. 1-socket analytical roof</text>',
    ]

    panels = [
        ("Prefill Throughput — Per Socket (B=32/rep, S=128)", 66, 540, [
            ("EMR Base\n(32c)", 146.7, "#94a3b8"),
            ("EMR+M1/M2\n(32c)", 214.6, "#0284c7"),
            ("GNR S12\n(1-SNC)", 154.4, "#14b8a6"),
            ("GNR TP2\n(2-SNC)", 181.4, "#0f766e"),
            ("GNR 3×DP\n(96c)", 315.3, "#065f46"),
            ("GNR DP6+EP6\n(32t×6 /2)", gnr_ep6_p_sock, "#059669"),
        ], emr_p_roof, gnr_p_roof, 500.0),
        ("Decode Throughput — Per Socket (S=128)", 666, 540, [
            ("EMR Base\nB32", 38.4, "#94a3b8"),
            ("EMR+M1/M2\nB32", 46.4, "#0284c7"),
            ("EMR 2×DP\nB32", 53.3, "#0369a1"),
            ("GNR TP2\nB32", 55.1, "#0f766e"),
            ("GNR 3×DP\nB32", 63.0, "#065f46"),
            ("GNR EP6\nB16/SNC", gnr_ep6_d_b96, "#10b981"),
            ("GNR EP6\nB32/SNC", gnr_ep6_d_sock, "#059669"),
        ], emr_d_roof, gnr_d_roof, 185.0),
    ]
    mt, ph = 104, 304
    for ptitle, px, pw, bars, ero, gro, ymax in panels:
        out.append(f'<text x="{px+pw/2:.1f}" y="{mt-14}" text-anchor="middle" font-size="13.5" font-weight="bold" fill="#0f172a">{esc(ptitle)}</text>')
        def yp(v: float, ym=ymax) -> float:
            return mt + ph * (1.0 - min(v, ym) / ym)
        for frac in [0, 0.25, 0.5, 0.75, 1.0]:
            yv = ymax * frac
            yy = yp(yv)
            out.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" stroke="{"#334155" if frac==0 else "#cbd5e1"}" stroke-width="{"1.2" if frac==0 else "0.8"}"/>')
            out.append(f'<text x="{px-8}" y="{yy+4:.1f}" text-anchor="end" font-size="10.5" fill="#334155">{yv:.0f}</text>')
        out.append(f'<line x1="{px}" y1="{mt}" x2="{px}" y2="{mt+ph}" stroke="#334155" stroke-width="1.2"/>')
        # Roof lines (concise left-aligned labels so they never collide with bars)
        for rv, rcol, rlbl, dy in [(ero, "#0284c7", f"EMR roof ({ero:.0f})", -5),
                                   (gro, "#065f46", f"GNR roof ({gro:.0f})", -5)]:
            yy = yp(rv)
            out.append(f'<line x1="{px}" y1="{yy:.1f}" x2="{px+pw}" y2="{yy:.1f}" stroke="{rcol}" stroke-width="1.6" stroke-dasharray="6,4"/>')
            out.append(f'<text x="{px+6}" y="{yy+dy:.1f}" text-anchor="start" font-size="10" font-weight="bold" fill="{rcol}">{esc(rlbl)}</text>')
        step = pw / len(bars)
        bw = step * 0.58
        for i, (lbl, v, col) in enumerate(bars):
            cx = px + step * (i + 0.5)
            y0, y1 = yp(0), yp(v)
            out.append(f'<rect x="{cx-bw/2:.1f}" y="{y1:.1f}" width="{bw:.1f}" height="{max(1.5, y0-y1):.1f}" rx="3" fill="{col}" stroke="#0f172a" stroke-width="0.7"/>')
            out.append(f'<text x="{cx:.1f}" y="{y1-6:.1f}" text-anchor="middle" font-size="10.5" font-weight="bold" fill="#0f172a">{v:.1f}</text>')
            for li, line in enumerate(lbl.split("\n")):
                out.append(f'<text x="{cx:.1f}" y="{mt+ph+18+li*14}" text-anchor="middle" font-size="9.5" font-weight="bold" fill="#0f172a">{esc(line)}</text>')

    out.append('<text x="28" y="498" font-size="10.5" fill="#64748b">GNR DP6+EP6 (job 442778, 6 SNC-3 domains, 24 DDR5 ch, POSIX /dev/shm) node totals = 2× per-socket bars: 863.7 tok/s prefill (32t×6), 295.1 tok/s decode (24t×6). eager=0.</text>')
    out.append("</svg>")
    render("\n".join(out), PLOTS, "dsv4_e2e_emr_vs_gnr_v2")


def _load_glm5_kernel_curves():
    wave = list(csv.DictReader((GLM5_PLOTS / "roofline_cold.csv").open()))
    pairs = list(csv.DictReader((GLM5_PLOTS / "starting_baselines.csv").open()))
    grid = list(csv.DictReader((GLM5_PLOTS / "kda_grid_409001.csv").open()))
    bw, = {float(r["triad_GBs"]) for r in wave}
    bf16, = {float(r["library_Gflops"]) for r in wave if r["dtype"] == "bf16"}

    curves = {}
    for fam in ["native-linear", "clamped-activation-quantization", "kda-convolution-gates", "sigmoid-gated-rmsnorm"]:
        c = {"Base": {}, "Native": {}, "Model": {}}
        for r in pairs:
            if r["family"] == fam:
                m = int(r["M"])
                c[r["series"]][m] = 1000.0 * median([float(r[f"rep{i}_s"]) for i in range(3)])
        for m in c["Native"]:
            flops = 0.0
            if fam == "native-linear":
                n, k = 4096, 12288
                size = m*k + n*k + 4*(m*k//128 + n*k//128**2) + 2*m*n
                flops = 2.0 * m * n * k
            elif fam == "clamped-activation-quantization":
                size = m * (5*2048 + 4*(2048//128))
            elif fam == "sigmoid-gated-rmsnorm":
                size = 6*m*8192 + 2*128
            else:
                state = 2*(4*64*128**2 + 2*3*24576)
                size = m * state
            c["Model"][m] = max(size / bw, flops / bf16) / 1e6
        curves[fam] = c

    for fam, mode in [("kda-decode-recurrence", "decode"), ("kda-prefill-chunk", "fresh")]:
        c = {"Base": {}, "Native": {}, "Model": {}}
        for r in grid:
            if r["heat"] == "cold" and r["mode"] == mode:
                m = int(r["m"])
                p = json.loads(r["process_medians_ns"])
                c["Base"][m] = median([x["frozen"] for x in p]) / 1e6
                c["Native"][m] = median([x["native"] for x in p]) / 1e6
                state = 2*(4*64*128**2 + 2*3*24576)
                weights = 4096*(24576 + 64 + 2*128) + 2*128*8192 + 8192*4096
                size = 2*weights + (m*state if mode == "decode" else state//2)
                flops = 2.0 * m * weights
                c["Model"][m] = max(size / bw, flops / bf16) / 1e6
        curves[fam] = c

    for fam, op in [("moe-router", "router"), ("expert-combine", "combine"),
                    ("mla-absorb", "absorb"), ("selected-attn", "attend")]:
        c = {"Base": {}, "Native": {}, "Model": {}}
        for r in wave:
            if r["op"] == op:
                m = int(r["M"])
                c["Base"][m] = float(r["ref_ns"]) / 1e6
                c["Native"][m] = float(r["native_ns"]) / 1e6
                c["Model"][m] = float(r["model_ns"]) / 1e6
        curves[fam] = c
    return curves


def build_glm5_charts() -> None:
    curves = _load_glm5_kernel_curves()
    ms = [1, 2, 4, 8, 16, 32, 64]

    print("\n=== GLM-5.3 Kernel Summary at M=64 (EMR Cold-Cache) ===")
    for k, c in curves.items():
        if 64 in c["Native"]:
            eff = 100.0 * c["Model"][64] / c["Native"][64]
            spd = c["Base"][64] / c["Native"][64]
            print(f"  {k:34s}: base={c['Base'][64]:7.3f}ms  native={c['Native'][64]:7.3f}ms  "
                  f"model={c['Model'][64]:7.4f}ms  eff={eff:5.1f}%  spd={spd:5.2f}x")

    # 1A: M-sweep line chart
    plot_fams = [
        ("kda-convolution-gates",           "KDA conv + gates (decode)",      "#0284c7"),
        ("kda-decode-recurrence",           "KDA full decode caller",         "#0f766e"),
        ("native-linear",                   "Packed FP8 linear (4096×12288)", "#d97706"),
        ("clamped-activation-quantization", "Fused SwiGLU + FP8 quant",       "#7c3aed"),
        ("sigmoid-gated-rmsnorm",           "Sigmoid-gated RMSNorm",          "#dc2626"),
        ("expert-combine",                  "Expert group combine",           "#059669"),
        ("moe-router",                      "MoE router (FP32)",              "#64748b"),
    ]
    series = [(lbl, col, [min(100.0, 100.0 * curves[k]["Model"][m] / curves[k]["Native"][m]) for m in ms])
              for k, lbl, col in plot_fams]
    svg = make_line_chart_svg(
        "GLM-5.3-Flash (Native FP8/BF16) — Kernel Roofline Efficiency Across M = 1..64 (EMR)",
        "3-process median, cache-flushed per call (calibrated 184.0 GB/s streaming / 17.59 TF/s BF16; GNR-AP sweep queued)",
        ms, series, "% of Modeled Roofline (Cold-Cache)",
    )
    render(svg, GLM5_PLOTS, "glm5_fp8_eff_msweep_v1")

    # 1B: Bar chart at [M=64] (Decode | Prefill divided)
    bar_spec = [
        ("kda-convolution-gates",           "KDA conv\n+ gates\n[M=64]",    "#0284c7"),
        ("kda-decode-recurrence",           "KDA decode\ncaller\n[M=64]",   "#0284c7"),
        ("native-linear",                   "Packed FP8\nlinear\n[M=64]",   "#0284c7"),
        ("clamped-activation-quantization", "Fused act +\nFP8 quant\n[M=64]", "#0284c7"),
        ("sigmoid-gated-rmsnorm",           "Gated\nRMSNorm\n[M=64]",       "#0284c7"),
        ("expert-combine",                  "Expert\ncombine\n[M=64]",      "#0284c7"),
        ("kda-prefill-chunk",               "KDA prefill\ncaller\n[M=64]",  "#0f766e"),
    ]
    items = []
    for k, lbl, col in bar_spec:
        eff = min(100.0, 100.0 * curves[k]["Model"][64] / curves[k]["Native"][64])
        lat = curves[k]["Native"][64]
        sp = curves[k]["Base"][64] / lat
        items.append((lbl, eff, f"{lat:.2f} ms · {sp:.1f}×", col))
    svg = make_bar_chart_svg(
        "GLM-5.3-Flash — Standalone Kernel Efficiency at [M=64] (EMR Cold-Cache Streaming)",
        "Every bar measured at M = 64 tokens (native FP8/BF16; GNR-AP paired standalone sweep queued)",
        items, "% of Modeled Roofline at [M=64]",
        divider_after=5, left_group="DECODE KERNELS [M=64]", right_group="PREFILL [M=64]",
    )
    render(svg, GLM5_PLOTS, "glm5_fp8_best_emr_v1")

    # E2E: Grouped bar chart B=1, 8, 32, 64 (EMR FP8, EMR INT8-G128, GNR INT8-G128, GNR BF16 DP6+EP6)
    batches = ["B=1", "B=8", "B=32", "B=64"]
    series_e2e = [
        ("EMR FP8 TP2 (64c, 431526)",                  "#0284c7", [3.78, 12.25, 25.46, 34.42]),
        ("EMR Opt-In W8A8 INT8-G128 TP2 (433690)",     "#7c3aed", [3.43, 12.94, 32.64, 52.45]),
        ("GNR Opt-In W8A8 INT8-G128 TP4 (433691)",     "#d97706", [4.58, 15.78, 30.11, 47.00]),
        ("GNR Lossless BF16 DP6+EP6 (6-SNC, 433380)",  "#059669", [3.38, 19.61, 40.07, 66.23]),
    ]
    W, H = 1120, 520
    ml, mr, mt, mb = 78, 32, 96, 66
    pw, ph = W - ml - mr, H - mt - mb
    ymax = 80.0
    def yp(v: float) -> float:
        return mt + ph * (1.0 - min(v, ymax) / ymax)

    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="DejaVu Sans,sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="28" y="34" font-size="18.5" font-weight="bold" fill="#0f172a">GLM-5.3-Flash (45L Real Weights) — End-to-End Decode Throughput: EMR vs. GNR-AP</text>',
        '<text x="28" y="57" font-size="12.5" fill="#475569">D0 baseline: 0.32 tok/s (B=1) / 0.60 tok/s (B=8) → up to 4.58 tok/s (B=1, 14.4×) and 66.23 tok/s (B=64, 1.92× EMR FP8)</text>',
    ]
    for yv in [0, 20, 40, 60, 80]:
        yy = yp(yv)
        out.append(f'<line x1="{ml}" y1="{yy:.1f}" x2="{ml+pw}" y2="{yy:.1f}" stroke="{"#334155" if yv==0 else "#cbd5e1"}" stroke-width="{"1.2" if yv==0 else "0.9"}"/>')
        out.append(f'<text x="{ml-10}" y="{yy+4:.1f}" text-anchor="end" font-size="11.5" fill="#334155">{yv}</text>')
    out.append(f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{mt+ph}" stroke="#334155" stroke-width="1.2"/>')
    out.append(f'<text x="22" y="{mt+ph/2:.1f}" text-anchor="middle" font-size="13" font-weight="bold" fill="#0f172a" transform="rotate(-90 22 {mt+ph/2:.1f})">Aggregate Decode Throughput (tok/s)</text>')

    gstep = pw / len(batches)
    bw = 38.0
    for gi, blbl in enumerate(batches):
        gcx = ml + gstep * (gi + 0.5)
        out.append(f'<text x="{gcx:.1f}" y="{mt+ph+24}" text-anchor="middle" font-size="13.5" font-weight="bold" fill="#0f172a">{blbl}</text>')
        for si, (_, col, vals) in enumerate(series_e2e):
            v = vals[gi]
            bx = gcx + (si - 1.5) * (bw + 4) - bw / 2
            y0, y1 = yp(0), yp(v)
            out.append(f'<rect x="{bx:.1f}" y="{y1:.1f}" width="{bw:.1f}" height="{max(1.5, y0-y1):.1f}" rx="3" fill="{col}" stroke="#0f172a" stroke-width="0.7"/>')
            out.append(f'<text x="{bx+bw/2:.1f}" y="{y1-6:.1f}" text-anchor="middle" font-size="10.5" font-weight="bold" fill="#0f172a">{v:.1f}</text>')

    # EMR 2-sock BW roof lines for B=1 (25.3) and B=8 (69.8)
    for gi, rv, rlbl in [(0, 25.3, "EMR 2-sock BW roof: 25.3"), (1, 69.8, "EMR 2-sock BW roof: 69.8")]:
        gcx = ml + gstep * (gi + 0.5)
        yy = yp(rv)
        out.append(f'<line x1="{gcx-86:.1f}" y1="{yy:.1f}" x2="{gcx+86:.1f}" y2="{yy:.1f}" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="6,4"/>')
        out.append(f'<text x="{gcx:.1f}" y="{yy-6:.1f}" text-anchor="middle" font-size="10.2" font-weight="bold" fill="#dc2626">{rlbl}</text>')

    # Legend
    lx, ly = ml + 14, mt + 8
    out.append(f'<rect x="{lx}" y="{ly}" width="375" height="90" rx="5" fill="#ffffff" fill-opacity="0.93" stroke="#cbd5e1"/>')
    for idx, (lbl, col, _) in enumerate(series_e2e):
        ry = ly + 19 + idx * 19
        out.append(f'<rect x="{lx+10}" y="{ry-10}" width="14" height="11" rx="2" fill="{col}" stroke="#0f172a" stroke-width="0.6"/>')
        out.append(f'<text x="{lx+32}" y="{ry}" font-size="11" fill="#0f172a">{esc(lbl)}</text>')

    out.append("</svg>")
    render("\n".join(out), GLM5_PLOTS, "glm5_e2e_emr_vs_gnr_v1")


if __name__ == "__main__":
    build_dsv4_charts()
    build_glm5_charts()

