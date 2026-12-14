"""Export verified GLM-5.3-Flash end-to-end EMR measurements and render charts from committed CSVs."""
import csv
import json
import subprocess
import sys
from pathlib import Path
from statistics import median
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/plots/glm5"


def _med(vals):
    return median(vals)


def export(probes: Path) -> None:
    confirm = json.loads((probes / "decode-confirm-v1/summary.json").read_text())

    # 1. All-5 workloads table (3-node replicated medians)
    all_off = {
        "fresh8_prefill": (13590.94, 11879.28, "411713,411897,411899"),
        "fresh8_decode": (3021.82, 3019.94, "411713,411897,411899"),
        "gsm256_decode": (None, 3156.5, "425602,425603,425604"),
        "m8_prefill": (16528.70, 16480.45, "411713,411897,411899"),
        "m8_decode": (13308.10, 13301.68, "411713,411897,411899"),
    }
    labels = {
        "fresh8_prefill": "B1 prefill (fresh8, 8 tok)",
        "fresh8_decode": "B1 decode (fresh8)",
        "gsm256_decode": "B1 decode (GSM8K Q256)",
        "m8_prefill": "B8 prefill (m8, 8x1 tok)",
        "m8_decode": "B8 decode (m8, 8 reqs)",
    }
    with (DATA / "e2e_workloads.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["key", "label", "all_off_ms", "seven_switch_spin0_ms", "base_spin3000_ms",
                    "opt_spin3000_ms", "opt_min_ms", "opt_max_ms", "paired_speedup_med",
                    "paired_speedup_min", "paired_speedup_max", "total_speedup_vs_anchor",
                    "anchor_jobs", "confirm_jobs"])
        for k, label in labels.items():
            off_ms, sw_ms, ajobs = all_off[k]
            c = confirm[k]
            opt_ms = c["opt_med_ms"]
            anchor = off_ms if off_ms is not None else sw_ms
            w.writerow([
                k, label,
                "" if off_ms is None else f"{off_ms:.2f}",
                f"{sw_ms:.2f}",
                f"{c['base_med_ms']:.2f}",
                f"{opt_ms:.2f}",
                f"{1000*min(c['opt_s']):.2f}",
                f"{1000*max(c['opt_s']):.2f}",
                f"{c['speedup_med']:.4f}",
                f"{min(c['ratios']):.4f}",
                f"{max(c['ratios']):.4f}",
                f"{anchor/opt_ms:.4f}",
                ajobs,
                "425664,425665,425666",
            ])

    # 2. Incremental B1 GSM8K Q256 decode ladder
    wire_runs = [json.loads((probes / f"decode-wire-ab-v1/run-{j}/clean.json").read_text())
                 for j in ("425602", "425603", "425604")]
    ab_runs = [json.loads((probes / f"decode-critical-ab-v1/run-{j}/clean.json").read_text())
               for j in ("423284", "423285", "423286")]
    spin_cand = json.loads((probes / "decode-critical-spin-v1/run-423297/candidate/clean.json").read_text())
    scale_16s0 = json.loads((probes / "decode-scale-v1/run-425642/clean.json").read_text())
    scale_32s3 = json.loads((probes / "decode-scale-v1/run-425644/clean.json").read_text())

    def wmed(runs, mode):
        return 1000 * _med([_med([z["wall"] for z in r["rows"] if z["mode"] == mode]) for r in runs])

    a0_ms = wmed(wire_runs, "arm0")
    ladder = [
        ("7-switch baseline (16t, spin=0)", a0_ms, "3-proc median", "425602,425603,425604"),
        ("+ GOMP_SPINCOUNT=3000 only", 1000 * _med([z["wall"] for z in spin_cand["rows"] if z["mode"] == "clean"]), "1-proc (2 trials)", "423297"),
        ("+ block64 FP8 mm only (762 calls)", wmed(ab_runs, "b"), "3-proc median", "423284,423285,423286"),
        ("+ Native KDA decode (34 layers)", wmed(wire_runs, "arm1"), "3-proc median", "425602,425603,425604"),
        ("+ Composed block64_handoff MoE (42L)", wmed(wire_runs, "arm2"), "3-proc median", "425602,425603,425604"),
        ("+ All-layer native mHC (45L, spin=0)", 1000 * _med([z["wall"] for z in scale_16s0["rows"] if z["mode"] in ("b1_arm2_mhc_0", "b1_arm2_mhc_1")]), "1-proc (2 trials)", "425642"),
        ("+ GOMP_SPINCOUNT=3000 (16t, confirmed)", confirm["gsm256_decode"]["opt_med_ms"], "3-proc median", "425664,425665,425666"),
        ("+ 32t-spin3000 (screening best B1)", 1000 * _med([z["wall"] for z in scale_32s3["rows"] if z["mode"] in ("b1_arm2_mhc_0", "b1_arm2_mhc_1")]), "1-proc (2 trials)", "425644"),
    ]
    with (DATA / "e2e_b1_ladder.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "ms_per_token", "speedup_vs_arm0", "estimator", "jobs"])
        for name, val, est, jobs in ladder:
            w.writerow([name, f"{val:.2f}", f"{a0_ms / val:.4f}", est, jobs])

    # 3. Exclusive module attribution (B1 before vs after; B8 after)
    base_runs = [json.loads((probes / f"decode-critical-v1/run-{j}/clean.json").read_text())
                 for j in ("423280", "423281", "423282")]
    conf_runs = [json.loads((probes / f"decode-confirm-v1/run-{j}/clean.json").read_text())
                 for j in ("425664", "425665", "425666")]

    def base_bucket(r):
        p = next(z for z in r["rows"] if z["mode"] == "parts")
        d = p["parts"]
        mlp = d["MLP other / fp8_mm"] + d["MLP other"]
        mla = d["MLA other / fp8_mm"] + d["MLA other"]
        kda = d["KDA other"]
        lo = d["layer other"]
        out = p["wall"] - sum(d.values())
        return dict(MLP=mlp, MLA=mla, KDA=kda, layer_other=lo, outside=out, wall=p["wall"])

    def opt_bucket(r, wl):
        p = next(z for z in r["rows"] if z["workload"] == wl and z["phase"] == "decode" and z["arm"] == "parts_opt")
        d = p["parts"]
        mlp = d["MoE"] + d["Dense MLP"]
        mla = d["MLA"]
        kda = d["KDA"]
        lo = d["layer other"]
        out = p["wall"] - sum(d.values())
        return dict(MLP=mlp, MLA=mla, KDA=kda, layer_other=lo, outside=out, wall=p["wall"])

    with (DATA / "e2e_attribution.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "component", "ms", "share_pct", "jobs"])
        for series, dicts, jobs in [
            ("B1 Baseline (7-switch, 16t-spin0)", [base_bucket(r) for r in base_runs], "423280,423281,423282"),
            ("B1 Optimized (16t-spin3000)", [opt_bucket(r, "gsm256") for r in conf_runs], "425664,425665,425666"),
            ("B8 Optimized (m8, 16t-spin3000)", [opt_bucket(r, "m8") for r in conf_runs], "425664,425665,425666"),
        ]:
            for comp, label in [("MLP", "MoE + Dense MLP"), ("MLA", "MLA attention"),
                                ("KDA", "KDA attention"), ("layer_other", "Layer other (mHC/norms)"),
                                ("outside", "Outside timed modules")]:
                ms_val = 1000 * _med([x[comp] for x in dicts])
                pct = _med([100 * x[comp] / x["wall"] for x in dicts])
                w.writerow([series, label, f"{ms_val:.2f}", f"{pct:.2f}", jobs])

    # 4. Thread / socket scaling wave
    scale_watch = [json.loads(line) for line in (probes / "decode-scale-v1/watchlist.jsonl").read_text().splitlines()]
    with (DATA / "e2e_thread_scaling.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "threads", "spin", "job", "b1_arm0_ms", "b1_arm2_ms", "b1_arm2_mhc_ms",
                    "b8_arm0_ms", "b8_arm2_ms", "b8_arm2_mhc_ms"])
        for spec in scale_watch:
            r = json.loads((probes / f"decode-scale-v1/run-{spec['job']}/clean.json").read_text())
            g = lambda *ms: 1000 * _med([z["wall"] for z in r["rows"] if z["mode"] in ms])
            w.writerow([
                spec["config"], spec["threads"], spec["spin"], spec["job"],
                f"{g('b1_arm0'):.2f}", f"{g('b1_arm2_0', 'b1_arm2_1'):.2f}", f"{g('b1_arm2_mhc_0', 'b1_arm2_mhc_1'):.2f}",
                f"{g('b8_arm0'):.2f}", f"{g('b8_arm2_0', 'b8_arm2_1'):.2f}", f"{g('b8_arm2_mhc_0', 'b8_arm2_mhc_1'):.2f}",
            ])


def render() -> None:
    # Chart 1: All-5 workloads (Baseline vs Optimized) + B1 incremental ladder
    wrows = list(csv.DictReader((DATA / "e2e_workloads.csv").open()))
    lrows = list(csv.DictReader((DATA / "e2e_b1_ladder.csv").open()))

    W, H = 1320, 600
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
           '<rect width="100%" height="100%" fill="#ffffff"/>',
           '<g font-family="DejaVu Sans, Arial, sans-serif" fill="#1f2937">']

    def txt(x, y, s, size=13, weight="normal", anchor="start", fill="#1f2937"):
        svg.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{fill}">{escape(s)}</text>')

    txt(24, 34, "GLM-5.3-Flash End-to-End CPU Performance on EMR (45 Layers, Real FP8 Weights, 16 Workers)", 18, "bold")
    txt(24, 56, "Left: 3-node replicated workloads (baseline vs. wired Phase-1 native stack + mHC + spin3000). Right: B1 GSM8K Q256 decode ladder.", 12.5, fill="#4b5563")

    # Left panel: 5 workloads
    lx0, lx1 = 225, 515
    max_w = max(float(r["all_off_ms"] or r["seven_switch_spin0_ms"]) for r in wrows) * 1.05
    sx = lambda v: lx0 + (v / max_w) * (lx1 - lx0)
    txt(24, 92, "A. Full-Model Workloads (ms, lower is better)", 14, "bold")
    svg.append('<rect x="24" y="106" width="12" height="12" fill="#dc2626" rx="2"/>')
    txt(42, 117, "Baseline (spin=0)", 11.5, fill="#4b5563")
    svg.append('<rect x="175" y="106" width="12" height="12" fill="#0f766e" rx="2"/>')
    txt(193, 117, "Wired Native + mHC (spin=3000)", 11.5, fill="#4b5563")

    for i, r in enumerate(wrows):
        y = 148 + i * 80
        base_v = float(r["all_off_ms"] or r["seven_switch_spin0_ms"])
        opt_v = float(r["opt_spin3000_ms"])
        sp = float(r["total_speedup_vs_anchor"])
        txt(lx0 - 12, y + 18, r["label"], 12.5, "bold", "end")
        svg.append(f'<rect x="{lx0}" y="{y}" width="{sx(base_v)-lx0:.1f}" height="17" fill="#dc2626" rx="3"/>')
        txt(sx(base_v) + 6, y + 13, f"{base_v:,.0f} ms", 11.5, fill="#991b1b")
        svg.append(f'<rect x="{lx0}" y="{y+21}" width="{sx(opt_v)-lx0:.1f}" height="17" fill="#0f766e" rx="3"/>')
        txt(sx(opt_v) + 6, y + 34, f"{opt_v:,.0f} ms ({sp:.2f}x)", 12, "bold", fill="#0f766e")

    # Right panel: B1 incremental ladder
    rx0, rx1 = 930, 1175
    max_l = max(float(r["ms_per_token"]) for r in lrows) * 1.05
    srx = lambda v: rx0 + (v / max_l) * (rx1 - rx0)
    txt(660, 92, "B. B1 GSM8K Q256 Decode Ladder (ms/token)", 14, "bold")
    colors = ["#dc2626", "#f97316", "#eab308", "#0284c7", "#0d9488", "#0f766e", "#115e59", "#134e4a"]
    for i, r in enumerate(lrows):
        y = 136 + i * 51
        v = float(r["ms_per_token"])
        sp = float(r["speedup_vs_arm0"])
        txt(rx0 - 12, y + 16, r["step"], 11.5, "bold" if i in (0, 4, 6, 7) else "normal", "end")
        svg.append(f'<rect x="{rx0}" y="{y+2}" width="{srx(v)-rx0:.1f}" height="20" fill="{colors[i]}" rx="3"/>')
        txt(srx(v) + 8, y + 16, f"{v:,.0f} ms ({sp:.2f}x)", 11.5, "bold" if i in (6, 7) else "normal")

    txt(24, H - 18, "Sources: jobs 411713/411897/411899 (all-off), 425602-604 (wiring A/B), 425642/425644 (scaling), 425664-666 (3-node confirmation). Exact bit-identical logits.", 11, fill="#6b7280")
    svg.append("</g></svg>")
    subprocess.run(["rsvg-convert", "-o", str(DATA / "e2e_speedups_v2.png")], input="".join(svg).encode(), check=True)

    # Chart 2: Time attribution (stacked horizontal bars) + Thread scaling curve
    arows = list(csv.DictReader((DATA / "e2e_attribution.csv").open()))
    trows = list(csv.DictReader((DATA / "e2e_thread_scaling.csv").open()))

    W2, H2 = 1320, 560
    svg2 = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W2}" height="{H2}" viewBox="0 0 {W2} {H2}">',
            '<rect width="100%" height="100%" fill="#ffffff"/>',
            '<g font-family="DejaVu Sans, Arial, sans-serif" fill="#1f2937">']

    def txt2(x, y, s, size=13, weight="normal", anchor="start", fill="#1f2937"):
        svg2.append(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{fill}">{escape(s)}</text>')

    txt2(24, 34, "GLM-5.3-Flash Decode Attribution & Thread/Socket Scaling on EMR (Dual-Socket Xeon 8592+)", 18, "bold")
    txt2(24, 56, "Left: exclusive module time before vs. after wiring Phase-1 native kernels. Right: global OMP thread scaling (TP1, interleaved memory).", 12.5, fill="#4b5563")

    # Left panel: stacked bars for B1 Baseline vs B1 Opt
    comp_colors = {
        "MoE + Dense MLP": "#0f766e",
        "MLA attention": "#2563eb",
        "KDA attention": "#d97706",
        "Layer other (mHC/norms)": "#7c3aed",
        "Outside timed modules": "#9ca3af",
    }
    txt2(24, 92, "A. Exclusive Time Attribution (B1 & B8 Decode, ms/step)", 14, "bold")
    # Two-row legend so labels never collide
    legend_pos = [
        ("MoE + Dense MLP", 24, 108),
        ("MLA attention", 175, 108),
        ("KDA attention", 305, 108),
        ("Layer other (mHC/norms)", 24, 128),
        ("Outside timed modules", 215, 128),
    ]
    for cname, lx, ly in legend_pos:
        svg2.append(f'<rect x="{lx}" y="{ly}" width="11" height="11" fill="{comp_colors[cname]}" rx="2"/>')
        txt2(lx + 16, ly + 10, cname, 11, fill="#374151")

    bx0, bx1 = 215, 565
    max_b = 3300.0
    sb = lambda v: (v / max_b) * (bx1 - bx0)
    b1_series = ["B1 Baseline (7-switch, 16t-spin0)", "B1 Optimized (16t-spin3000)"]
    for idx, sname in enumerate(b1_series):
        y = 172 + idx * 88
        txt2(bx0 - 12, y + 21, "B1 Baseline (16t-spin0)" if idx == 0 else "B1 Opt (16t-spin3000)", 12.5, "bold", "end")
        cur_x = bx0
        tot = 0.0
        for cname in comp_colors:
            row = next(r for r in arows if r["series"] == sname and r["component"] == cname)
            v = float(row["ms"])
            tot += v
            wbar = sb(v)
            svg2.append(f'<rect x="{cur_x:.1f}" y="{y}" width="{wbar:.1f}" height="34" fill="{comp_colors[cname]}"/>')
            if wbar > 36:
                txt2(cur_x + wbar / 2, y + 21, f"{v:.0f}", 11, "bold", "middle", "#ffffff")
            cur_x += wbar
        txt2(cur_x + 8, y + 22, f"{tot:,.0f} ms", 12.5, "bold")

    # B8 Optimized stacked bar below (normalized % bar + ms labels)
    txt2(24, 376, "B8 Optimized (m8, 16t-spin3000): 4,894 ms profiled", 12, "bold", fill="#374151")
    txt2(24, 394, "(64.5% MoE+Dense, 16.2% KDA, 11.6% MLA, 6.6% mHC/other)", 11, fill="#4b5563")
    cur_x = 24
    b8_w = 575.0
    for cname in comp_colors:
        row = next(r for r in arows if r["series"] == "B8 Optimized (m8, 16t-spin3000)" and r["component"] == cname)
        pct = float(row["share_pct"])
        v = float(row["ms"])
        wbar = b8_w * (pct / 100.0)
        svg2.append(f'<rect x="{cur_x:.1f}" y="408" width="{wbar:.1f}" height="32" fill="{comp_colors[cname]}"/>')
        if wbar > 54:
            txt2(cur_x + wbar / 2, 428, f"{v:,.0f} ({pct:.0f}%)", 10.5, "bold", "middle", "#ffffff")
        cur_x += wbar

    # Right panel: Thread scaling (B1 and B8 relative to 16t-spin0)
    txt2(695, 92, "B. Global Thread Scaling on Arm 2 + mHC (TP1, EMR)", 14, "bold")
    px0, px1, py0, py1 = 765, 1275, 150, 440
    svg2.append(f'<line x1="{px0}" y1="{py1}" x2="{px1}" y2="{py1}" stroke="#9ca3af"/>')
    svg2.append(f'<line x1="{px0}" y1="{py0}" x2="{px0}" y2="{py1}" stroke="#9ca3af"/>')
    ymin, ymax = 0.85, 1.55
    sy = lambda v: py1 - ((v - ymin) / (ymax - ymin)) * (py1 - py0)
    for tick in (0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5):
        yt = sy(tick)
        svg2.append(f'<line x1="{px0}" y1="{yt:.1f}" x2="{px1}" y2="{yt:.1f}" stroke="#e5e7eb" stroke-dasharray="3,3"/>')
        txt2(px0 - 10, yt + 4, f"{tick:.1f}x", 11, "normal", "end", "#4b5563")
    svg2.append(f'<text x="712" y="{(py0+py1)/2:.1f}" font-size="11.5" font-weight="bold" text-anchor="middle" fill="#4b5563" transform="rotate(-90 712 {(py0+py1)/2:.1f})">Relative latency (vs 16t-spin0)</text>')

    xs = [px0 + 40 + i * ((px1 - px0 - 80) / (len(trows) - 1)) for i in range(len(trows))]
    b1_ref = float(trows[0]["b1_arm2_mhc_ms"])
    b8_ref = float(trows[0]["b8_arm2_mhc_ms"])
    b1_pts = [(xs[i], sy(float(r["b1_arm2_mhc_ms"]) / b1_ref), float(r["b1_arm2_mhc_ms"])) for i, r in enumerate(trows)]
    b8_pts = [(xs[i], sy(float(r["b8_arm2_mhc_ms"]) / b8_ref), float(r["b8_arm2_mhc_ms"])) for i, r in enumerate(trows)]

    # Carefully offset B1 (below at 32t/64t/128t, above at 16t) vs B8 (above at 32t/64t/128t, below at 16t)
    b1_dy = [-12, -12, 18, 18, 18]
    b8_dy = [18, 18, -12, -12, -12]
    for pts, col, dys in [(b1_pts, "#0f766e", b1_dy), (b8_pts, "#dc2626", b8_dy)]:
        path = " ".join(f"{'M' if i==0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y, _) in enumerate(pts))
        svg2.append(f'<path d="{path}" fill="none" stroke="{col}" stroke-width="2.5"/>')
        for (x, y, v), dy in zip(pts, dys):
            svg2.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{col}"/>')
            txt2(x, y + dy, f"{v:,.0f}", 10.5, "bold", "middle", col)

    for i, r in enumerate(trows):
        txt2(xs[i], py1 + 22, r["config"], 11, "bold" if i in (1, 2) else "normal", "middle")

    svg2.append(f'<line x1="{px0+10}" y1="122" x2="{px0+34}" y2="122" stroke="#0f766e" stroke-width="2.5"/>')
    txt2(px0 + 40, 126, "B1 decode (ms labeled)", 11.5, fill="#0f766e")
    svg2.append(f'<line x1="{px0+230}" y1="122" x2="{px0+254}" y2="122" stroke="#dc2626" stroke-width="2.5"/>')
    txt2(px0 + 260, 126, "B8 decode (ms labeled)", 11.5, fill="#dc2626")

    txt2(24, H2 - 18, "Sources: jobs 423280-282 (B1 baseline), 425664-666 (B1/B8 opt 3-node), 425642-646 (scaling wave). Lower latency is better; >32t regresses on TP1.", 11, fill="#6b7280")
    svg2.append("</g></svg>")
    subprocess.run(["rsvg-convert", "-o", str(DATA / "e2e_attribution_v2.png")], input="".join(svg2).encode(), check=True)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        export(Path(sys.argv[1]))
    render()
