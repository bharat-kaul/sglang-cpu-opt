"""Export verified GLM-5.3-Flash D0->D6 end-to-end EMR measurements and render DSv4-style v4 charts."""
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
    gsm_tp2 = json.loads((probes / "gsm-tp2-d10c-full-v1/summary.json").read_text())

    tp2_runs = [json.loads((probes / f"decode-tp2-v3/run-{j}/clean.json").read_text())
                for j in ("427915", "427916", "427917")]
    tp2_b1_ms = 1000 * _med([next(z["wall"] for z in r["rows"] if z["mode"] == "b1_old_mhc") for r in tp2_runs])
    tp2_b8_ms = 1000 * _med([next(z["wall"] for z in r["rows"] if z["mode"] == "b8_old_mhc") for r in tp2_runs])

    opt7_runs = [json.loads((probes / f"decode-tp2-opt7-v1/run-{j}/clean.json").read_text())
                 for j in ("428683", "428684", "428685")]
    opt8_runs = [json.loads((probes / f"decode-tp2-opt8-v1/run-{j}/clean.json").read_text())
                 for j in ("429038", "429039", "429040")]
    opt9_runs = [json.loads((probes / f"decode-tp2-opt9b-v1/run-{j}/clean.json").read_text())
                 for j in ("429483", "429484", "429485")]
    opt10_runs = [json.loads((probes / f"decode-tp2-d10c-pkg-v1/run-{j}/clean.json").read_text())
                  for j in ("429645", "429646", "429647")]

    wire_runs = [json.loads((probes / f"decode-wire-ab-v1/run-{j}/clean.json").read_text())
                 for j in ("425602", "425603", "425604")]
    parexp_32 = json.loads((probes / "decode-parexp-v1/run-427844/clean.json").read_text())
    attn_32 = json.loads((probes / "decode-attn-probe-v1/run-427848/clean.json").read_text())
    scale_16 = json.loads((probes / "decode-scale-v1/run-425642/clean.json").read_text())

    def wmed(runs, mode):
        return 1000 * _med([_med([z["wall"] for z in r["rows"] if z["mode"] == mode]) for r in runs])

    def wl_med(runs, wl, modes):
        return 1000 * _med([_med([z["wall"] for z in r["rows"] if z["workload"] == wl and z["mode"] in modes]) for r in runs])

    b1_d0 = wmed(wire_runs, "arm0")
    b1_d1 = wmed(wire_runs, "arm1")
    b1_d2 = wmed(wire_runs, "arm2")
    b1_d3 = confirm["gsm256_decode"]["opt_med_ms"]
    b1_d4 = 1000 * _med([z["wall"] for z in parexp_32["rows"] if z["mode"] in ("b1_new_0", "b1_new_1")])
    b1_d5 = 1000 * _med([z["wall"] for z in attn_32["rows"] if z["workload"] == "b1" and z["mode"] in ("opt_all", "opt_all_2")])
    b1_d6 = tp2_b1_ms
    b1_d7 = wl_med(opt7_runs, "b1", ("b1_new_0", "b1_new_1"))
    b1_d8 = wl_med(opt8_runs, "b1", ("b1_new_0", "b1_new_1"))
    b1_d9 = wl_med(opt9_runs, "b1", ("b1_new_0", "b1_new_1"))
    b1_d10 = wl_med(opt10_runs, "b1", ("b1_d10_0", "b1_d10_1"))

    b8_d0 = 1000 * next(z["wall"] for z in scale_16["rows"] if z["mode"] == "b8_arm0")
    b8_d2 = 1000 * _med([z["wall"] for z in scale_16["rows"] if z["mode"] in ("b8_arm2_0", "b8_arm2_1")])
    b8_d3 = confirm["m8_decode"]["opt_med_ms"]
    b8_d4 = 1000 * _med([z["wall"] for z in parexp_32["rows"] if z["mode"] in ("b8_new_0", "b8_new_1")])
    b8_d5 = 1000 * next(z["wall"] for z in attn_32["rows"] if z["workload"] == "b8" and z["mode"] == "opt_mla_1t")
    b8_d6 = tp2_b8_ms
    b8_d7 = wl_med(opt7_runs, "b8", ("b8_new_0", "b8_new_1"))
    b8_d8 = wl_med(opt8_runs, "b8", ("b8_new_0", "b8_new_1"))
    b8_d9 = wl_med(opt9_runs, "b8", ("b8_new_0", "b8_new_1"))
    b8_d10 = wl_med(opt10_runs, "b8", ("b8_d10_0", "b8_d10_1"))

    with (DATA / "e2e_b1_ladder.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "short_label", "sub_label", "ms_per_token", "tok_s", "speedup_vs_d0", "estimator", "jobs"])
        for st, lbl, sub, ms_v, est, jobs in [
            ("D0", "D0 Base", "7-sw 16t", b1_d0, "3-proc median", "425602,425603,425604"),
            ("D1", "D1 +KDA", "C++ 34L", b1_d1, "3-proc median", "425602,425603,425604"),
            ("D2", "D2 +MoE", "blk64 42L", b1_d2, "3-proc median", "425602,425603,425604"),
            ("D3", "D3 +mHC", "45L+spin", b1_d3, "3-proc median", "425664,425665,425666"),
            ("D4", "D4 +ParExp", "flat 32t", b1_d4, "1-proc (2 trials)", "427844"),
            ("D5", "D5 +MLA1t", "TP1 32t", b1_d5, "1-proc (2 trials)", "427848"),
            ("D6", "D6 +TP2", "64c 95.6%", b1_d6, "3-proc median", "427915,427916,427917"),
            ("D7", "D7 +mHCv2", "AVX512", b1_d7, "3-proc median", "428683,428684,428685"),
            ("D8", "D8 +MLA", "C++ dec", b1_d8, "3-proc median", "429038,429039,429040"),
            ("D9", "D9 +KPool", "all-C++ MLA", b1_d9, "3-proc median", "429483,429484,429485"),
            ("D10", "D10 Final", "eager=0", b1_d10, "3-proc median", "429645,429646,429647"),
        ]:
            w.writerow([st, lbl, sub, f"{ms_v:.2f}", f"{1000.0/ms_v:.4f}", f"{b1_d0/ms_v:.4f}", est, jobs])

    with (DATA / "e2e_b8_ladder.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "short_label", "sub_label", "ms_per_step", "agg_tok_s", "speedup_vs_d0", "estimator", "jobs"])
        for st, lbl, sub, ms_v, est, jobs in [
            ("D0", "D0 Base", "16t-s0", b8_d0, "1-proc", "425642"),
            ("D2", "D2 +MoE", "blk64", b8_d2, "1-proc (2 trials)", "425642"),
            ("D3", "D3 +mHC", "45L+s", b8_d3, "3-proc median", "425664,425665,425666"),
            ("D4", "D4 +ParE", "flat32t", b8_d4, "1-proc (2 trials)", "427844"),
            ("D5", "D5 +1tM", "TP1 32t", b8_d5, "1-proc", "427848"),
            ("D6", "D6 +TP2", "64c", b8_d6, "3-proc median", "427915,427916,427917"),
            ("D7", "D7 +mHC2", "AVX512", b8_d7, "3-proc median", "428683,428684,428685"),
            ("D8", "D8 +MLA", "C++dec", b8_d8, "3-proc median", "429038,429039,429040"),
            ("D9", "D9 +KP", "C++MLA", b8_d9, "3-proc median", "429483,429484,429485"),
            ("D10", "D10 Pkg", "eager=0", b8_d10, "3-proc median", "429645,429646,429647"),
        ]:
            w.writerow([st, lbl, sub, f"{ms_v:.2f}", f"{8000.0/ms_v:.4f}", f"{b8_d0/ms_v:.4f}", est, jobs])

    base_runs = [json.loads((probes / f"decode-critical-v1/run-{j}/clean.json").read_text())
                 for j in ("423280", "423281", "423282")]
    conf_runs = [json.loads((probes / f"decode-confirm-v1/run-{j}/clean.json").read_text())
                 for j in ("425664", "425665", "425666")]

    def base_b(r):
        p = next(z for z in r["rows"] if z["mode"] == "parts")
        d = p["parts"]
        return dict(MLP=d["MLP other / fp8_mm"]+d["MLP other"], MLA=d["MLA other / fp8_mm"]+d["MLA other"],
                    KDA=d["KDA other"], mHC=d["layer other"], outside=p["wall"]-sum(d.values()), wall=p["wall"])

    def opt_b(r):
        p = next(z for z in r["rows"] if z["workload"] == "gsm256" and z["arm"] == "parts_opt")
        d = p["parts"]
        return dict(MLP=d["MoE"]+d["Dense MLP"], MLA=d["MLA"], KDA=d["KDA"],
                    mHC=d["layer other"], outside=p["wall"]-sum(d.values()), wall=p["wall"])

    def tp2_b(r):
        p = next(z for z in r["rows"] if z["mode"] == "b1_parts")
        d = p["parts"]
        top_sum = d["MoE"] + d["Dense MLP"] + d["MLA"] + d["KDA"] + d["mHC"] + d["embed+head"]
        return dict(MLP=d["MoE"]+d["Dense MLP"], MLA=d["MLA"], KDA=d["KDA"],
                    mHC=d["mHC"], outside=d["embed+head"]+max(0.0, p["wall"]-top_sum), wall=p["wall"])

    with (DATA / "e2e_attribution.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series", "component", "ms", "share_pct", "jobs"])
        for series, dicts, jobs in [
            ("D0 Baseline (TP1 16t)", [base_b(r) for r in base_runs], "423280,423281,423282"),
            ("D3 Wired (TP1 16t)", [opt_b(r) for r in conf_runs], "425664,425665,425666"),
            ("D9 Final (TP2 32t/sock)", [tp2_b(r) for r in opt9_runs], "429483,429484,429485"),
        ]:
            for comp, label in [("MLP", "MoE + Dense MLP"), ("MLA", "MLA attention"),
                                ("KDA", "KDA attention"), ("mHC", "mHC / norms"),
                                ("outside", "Embed + head + outside")]:
                ms_val = 1000 * _med([x[comp] for x in dicts])
                pct = _med([100 * x[comp] / x["wall"] for x in dicts])
                w.writerow([series, label, f"{ms_val:.2f}", f"{pct:.2f}", jobs])

    with (DATA / "e2e_tp2_scaling.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "total_cores", "job", "b1_ms", "b8_ms"])
        for j, cfg, cores in [("427907", "tp2-32t", 64), ("427908", "tp2-48t", 96), ("427909", "tp2-60t", 120)]:
            r = json.loads((probes / f"decode-tp2-v2/run-{j}/clean.json").read_text())
            b1 = 1000 * _med([z["wall"] for z in r["rows"] if z["mode"] in ("b1_0", "b1_1", "b1_2")])
            b8 = 1000 * _med([z["wall"] for z in r["rows"] if z["mode"] in ("b8_0", "b8_1", "b8_2")])
            w.writerow([cfg, cores, j, f"{b1:.2f}", f"{b8:.2f}"])

    with (DATA / "e2e_gsm8k_signoff.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["arm", "correct", "total", "accuracy_pct", "decode_tok_s", "node_hours", "jobs"])
        w.writerow(["GPU Oracle (TP4 H200)", gsm_tp2["gpu_correct"], 1319, f"{gsm_tp2['gpu_pct']:.2f}", "", "20.57 H200-dev-h", "gsm-full-paired-v1"])
        w.writerow(["CPU TP1 Baseline (16t)", gsm_tp2["tp1_correct"], 1319, f"{gsm_tp2['tp1_pct']:.2f}", "0.319", "106.14 EMR-node-h", "gsm-full-paired-v1"])
        w.writerow(["CPU TP2 Optimized (64c)", gsm_tp2["tp2_correct"], 1319, f"{gsm_tp2['tp2_pct']:.2f}", f"{gsm_tp2['mean_decode_tok_s']:.3f}", f"{gsm_tp2['node_hours']:.2f} EMR-node-h", "429650_[0-13]"])


def render() -> None:
    b1_rows = list(csv.DictReader((DATA / "e2e_b1_ladder.csv").open()))
    b8_rows = list(csv.DictReader((DATA / "e2e_b8_ladder.csv").open()))
    arows = list(csv.DictReader((DATA / "e2e_attribution.csv").open()))
    trows = list(csv.DictReader((DATA / "e2e_tp2_scaling.csv").open()))

    FONT = '-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif'
    NAVY, SLATE, GRID = "#0b2447", "#5b6b80", "#eef2f7"
    RED, GREEN, TEAL = "#c0504d", "#2f6f4f", "#18796e"

    def save_png(svg_str: str, out_name: str) -> None:
        subprocess.run(["rsvg-convert", "-z", "2", "-o", str(DATA / out_name)], input=svg_str.encode(), check=True)

    # ── Chart 1: Progressive B1 Decode Bar Chart (D0 -> D8) ──
    W, H = 1280, 540
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         f'<text x="48" y="36" font-size="21" font-weight="700" fill="{NAVY}">GLM-5.3-Flash Progressive B1 Decode Optimization Journey on EMR (D0 → D10)</text>',
         f'<text x="48" y="60" font-size="12" fill="{SLATE}">Real 45-layer FP8 checkpoint (GSM8K Q256, 79-tok prompt). Higher tok/s is better. Full 1,319-Q GSM8K on exact D10 build: 95.07% (exact match to H200 GPU 95.07%), eager==0 strict provenance.</text>']

    px0, py0, pw, ph = 82, 98, 1150, 352
    ymax = 3.6
    Y = lambda v: py0 + ph - (v / ymax) * ph
    for gv in (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5):
        yy = Y(gv)
        s.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0+pw}" y2="{yy:.1f}" stroke="{GRID}"/>')
        s.append(f'<text x="{px0-10}" y="{yy+4:.1f}" font-size="10.5" fill="#7c93ad" text-anchor="end">{gv:.1f}</text>')
    s.append(f'<line x1="{px0}" y1="{py0+ph:.1f}" x2="{px0+pw}" y2="{py0+ph:.1f}" stroke="#cbd5e1"/>')
    s.append(f'<text x="32" y="{py0+ph/2:.1f}" font-size="11.5" fill="{SLATE}" transform="rotate(-90 32 {py0+ph/2:.1f})" text-anchor="middle">B1 decode tok/s</text>')

    gap = 14
    bw = (pw - gap * (len(b1_rows) - 1)) / len(b1_rows)
    for i, r in enumerate(b1_rows):
        x = px0 + i * (bw + gap)
        val, ms_v, sp = float(r["tok_s"]), float(r["ms_per_token"]), float(r["speedup_vs_d0"])
        col = RED if i == 0 else (GREEN if i == len(b1_rows) - 1 else TEAL)
        yv = Y(val)
        bh = py0 + ph - yv
        s.append(f'<rect x="{x:.1f}" y="{yv:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}" rx="3"/>')
        s.append(f'<text x="{x+bw/2:.1f}" y="{yv-9:.1f}" font-size="13.5" font-weight="700" fill="{col}" text-anchor="middle">{val:.2f}</text>')
        if bh > 38:
            s.append(f'<text x="{x+bw/2:.1f}" y="{yv+18:.1f}" font-size="11" font-weight="700" fill="#ffffff" text-anchor="middle">{sp:.2f}×</text>')
            s.append(f'<text x="{x+bw/2:.1f}" y="{yv+34:.1f}" font-size="9.5" fill="#e2e8f0" text-anchor="middle">{ms_v:,.0f} ms</text>')
        else:
            s.append(f'<text x="{x+bw/2:.1f}" y="{yv-25:.1f}" font-size="9.5" font-weight="600" fill="{SLATE}" text-anchor="middle">{sp:.2f}×</text>')
        s.append(f'<text x="{x+bw/2:.1f}" y="{py0+ph+19:.1f}" font-size="11" font-weight="700" fill="{NAVY}" text-anchor="middle">{escape(r["short_label"])}</text>')
        s.append(f'<text x="{x+bw/2:.1f}" y="{py0+ph+34:.1f}" font-size="9" fill="{SLATE}" text-anchor="middle">{escape(r["sub_label"])}</text>')

    s.append(f'<text x="48" y="{H-16}" font-size="10.5" fill="#7c93ad">Analytical EMR weight-streaming roofs (22.69 GB/tok): 1-socket 12.65 tok/s, 2-socket TP2 25.30 tok/s (D10 = 12.3% of 2-sock roof). D10 3-node jobs: 429645-429647.</text>')
    s.append("</svg>")
    save_png("".join(s), "e2e_progression_v7.png")

    # ── Chart 2: Progressive B8 Decode Bar Chart (D0 -> D9) + GSM8K Campaign Cost ──
    W2, H2 = 1280, 540
    s2 = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W2} {H2}" width="{W2}" height="{H2}" font-family="{FONT}">',
          f'<rect width="{W2}" height="{H2}" fill="#ffffff"/>',
          f'<text x="48" y="36" font-size="21" font-weight="700" fill="{NAVY}">GLM-5.3-Flash B8 Decode Progression (17.60×) &amp; Full 1,319-Q GSM8K Campaign Cost</text>',
          f'<text x="48" y="60" font-size="12" fill="{SLATE}">Left: B8 aggregate decode throughput (D0 → D10, higher is better). Right: real end-to-end EMR node-hours for all 1,319 GSM8K questions (D10 final build, lower is better).</text>']

    bx0, by0, bw_p, bh_p = 80, 108, 770, 340
    s2.append(f'<text x="{bx0}" y="{by0-14}" font-size="15" font-weight="700" fill="{NAVY}">A. B8 Aggregate Decode Throughput (m8, tok/s)</text>')
    ymax2 = 11.5
    Y2 = lambda v: by0 + bh_p - (v / ymax2) * bh_p
    for gv in (0, 2, 4, 6, 8, 10):
        yy = Y2(gv)
        s2.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx0+bw_p}" y2="{yy:.1f}" stroke="{GRID}"/>')
        s2.append(f'<text x="{bx0-8}" y="{yy+4:.1f}" font-size="10.5" fill="#7c93ad" text-anchor="end">{gv}</text>')
    s2.append(f'<line x1="{bx0}" y1="{by0+bh_p:.1f}" x2="{bx0+bw_p}" y2="{by0+bh_p:.1f}" stroke="#cbd5e1"/>')
    s2.append(f'<text x="32" y="{by0+bh_p/2:.1f}" font-size="11" fill="{SLATE}" transform="rotate(-90 32 {by0+bh_p/2:.1f})" text-anchor="middle">agg decode tok/s</text>')

    g2 = 12
    barw = (bw_p - g2 * (len(b8_rows) - 1)) / len(b8_rows)
    for i, r in enumerate(b8_rows):
        x = bx0 + i * (barw + g2)
        val, sp = float(r["agg_tok_s"]), float(r["speedup_vs_d0"])
        col = RED if i == 0 else (GREEN if i == len(b8_rows) - 1 else TEAL)
        yv = Y2(val)
        bh = by0 + bh_p - yv
        s2.append(f'<rect x="{x:.1f}" y="{yv:.1f}" width="{barw:.1f}" height="{bh:.1f}" fill="{col}" rx="3"/>')
        s2.append(f'<text x="{x+barw/2:.1f}" y="{yv-8:.1f}" font-size="13" font-weight="700" fill="{col}" text-anchor="middle">{val:.2f}</text>')
        if bh > 26:
            s2.append(f'<text x="{x+barw/2:.1f}" y="{yv+18:.1f}" font-size="10.5" font-weight="700" fill="#ffffff" text-anchor="middle">{sp:.2f}×</text>')
        s2.append(f'<text x="{x+barw/2:.1f}" y="{by0+bh_p+19:.1f}" font-size="10.5" font-weight="700" fill="{NAVY}" text-anchor="middle">{escape(r["short_label"])}</text>')
        s2.append(f'<text x="{x+barw/2:.1f}" y="{by0+bh_p+33:.1f}" font-size="8.8" fill="{SLATE}" text-anchor="middle">{escape(r["sub_label"])}</text>')

    cx0, cy0, cw, ch = 930, 108, 300, 340
    s2.append(f'<text x="{cx0}" y="{cy0-14}" font-size="15" font-weight="700" fill="{NAVY}">B. Full 1,319-Q GSM8K Cost</text>')
    ymax_c = 120.0
    Yc = lambda v: cy0 + ch - (v / ymax_c) * ch
    for gv in (0, 25, 50, 75, 100):
        yy = Yc(gv)
        s2.append(f'<line x1="{cx0}" y1="{yy:.1f}" x2="{cx0+cw}" y2="{yy:.1f}" stroke="{GRID}"/>')
        s2.append(f'<text x="{cx0-8}" y="{yy+4:.1f}" font-size="10.5" fill="#7c93ad" text-anchor="end">{gv}</text>')
    s2.append(f'<line x1="{cx0}" y1="{cy0+ch:.1f}" x2="{cx0+cw}" y2="{cy0+ch:.1f}" stroke="#cbd5e1"/>')
    s2.append(f'<text x="{cx0-42}" y="{cy0+ch/2:.1f}" font-size="11" fill="{SLATE}" transform="rotate(-90 {cx0-42} {cy0+ch/2:.1f})" text-anchor="middle">EMR node-hours</text>')

    cbw = 96
    for idx, (lbl, sub, val, col, tag) in enumerate([("TP1 Baseline", "94.92% acc", 106.14, RED, "1.0×"), ("TP2 (D6)", "95.60% acc", 14.96, GREEN, "7.10× less")]):
        x = cx0 + 36 + idx * (cbw + 48)
        yv = Yc(val)
        bh = cy0 + ch - yv
        s2.append(f'<rect x="{x:.1f}" y="{yv:.1f}" width="{cbw}" height="{bh:.1f}" fill="{col}" rx="3"/>')
        s2.append(f'<text x="{x+cbw/2:.1f}" y="{yv-9:.1f}" font-size="15" font-weight="700" fill="{col}" text-anchor="middle">{val:.1f} h</text>')
        if bh > 28:
            s2.append(f'<text x="{x+cbw/2:.1f}" y="{yv+20:.1f}" font-size="11" font-weight="700" fill="#ffffff" text-anchor="middle">{tag}</text>')
        else:
            s2.append(f'<text x="{x+cbw/2:.1f}" y="{yv-27:.1f}" font-size="11" font-weight="700" fill="{GREEN}" text-anchor="middle">{tag}</text>')
        s2.append(f'<text x="{x+cbw/2:.1f}" y="{cy0+ch+19:.1f}" font-size="11.5" font-weight="700" fill="{NAVY}" text-anchor="middle">{lbl}</text>')
        s2.append(f'<text x="{x+cbw/2:.1f}" y="{cy0+ch+34:.1f}" font-size="10" fill="{SLATE}" text-anchor="middle">{sub}</text>')

    s2.append(f'<text x="48" y="{H2-16}" font-size="10.5" fill="#7c93ad">Full GSM8K (1,319 Q) on exact D10 build: 95.07% vs H200 GPU 95.07% (10.03 node-h, 10.6x lower). D10 B8 jobs: 429645-429647 (10.76 agg tok/s, 15.4% of 2-sock roof).</text>')
    s2.append("</svg>")
    save_png("".join(s2), "e2e_speedups_v7.png")

    # ── Chart 3: B1 Attribution (D0 -> D3 -> D9) + TP2 Thread Scaling ──
    W3, H3 = 1280, 540
    s3 = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W3} {H3}" width="{W3}" height="{H3}" font-family="{FONT}">',
          f'<rect width="{W3}" height="{H3}" fill="#ffffff"/>',
          f'<text x="48" y="36" font-size="21" font-weight="700" fill="{NAVY}">GLM-5.3-Flash B1 Attribution Across Milestones (D0 → D3 → D9) &amp; TP2 Scaling</text>',
          f'<text x="48" y="60" font-size="12" fill="{SLATE}">Left: exclusive module latency across optimization milestones (ms/token). Right: TP2 dual-socket local-DRAM thread sweep (64, 96, 120 cores).</text>']

    comp_colors = [
        ("MoE + Dense MLP", "#2f6f4f"),
        ("MLA attention", "#1b6ca8"),
        ("KDA attention", "#d97706"),
        ("mHC / norms", "#7c3aed"),
        ("Embed + head + outside", "#94a3b8"),
    ]
    ax0, ay0, aw, ah = 84, 116, 560, 330
    s3.append(f'<text x="{ax0}" y="{ay0-14}" font-size="15" font-weight="700" fill="{NAVY}">A. B1 Decode Attribution: D0 → D3 → D9 (ms/token)</text>')
    ymax3 = 3500.0
    Y3 = lambda v: ay0 + ah - (v / ymax3) * ah
    for gv in (0, 500, 1000, 1500, 2000, 2500, 3000):
        yy = Y3(gv)
        s3.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax0+aw}" y2="{yy:.1f}" stroke="{GRID}"/>')
        s3.append(f'<text x="{ax0-8}" y="{yy+4:.1f}" font-size="10.5" fill="#7c93ad" text-anchor="end">{gv}</text>')
    s3.append(f'<line x1="{ax0}" y1="{ay0+ah:.1f}" x2="{ax0+aw}" y2="{ay0+ah:.1f}" stroke="#cbd5e1"/>')
    s3.append(f'<text x="34" y="{ay0+ah/2:.1f}" font-size="11" fill="{SLATE}" transform="rotate(-90 34 {ay0+ah/2:.1f})" text-anchor="middle">ms / token</text>')

    sbw = 96
    for idx, (sname, lbl, sub) in enumerate([("D0 Baseline (TP1 16t)", "D0 Baseline", "TP1 16t"),
                                             ("D3 Wired (TP1 16t)", "D3 Wired", "TP1 16t"),
                                             ("D9 Final (TP2 32t/sock)", "D9 Final", "TP2 64c")]):
        bx = ax0 + 26 + idx * (sbw + 40)
        cum = 0.0
        for cname, col in comp_colors:
            row = next(r for r in arows if r["series"] == sname and r["component"] == cname)
            v = float(row["ms"])
            y_bot, y_top = Y3(cum), Y3(cum + v)
            hseg = y_bot - y_top
            s3.append(f'<rect x="{bx:.1f}" y="{y_top:.1f}" width="{sbw}" height="{hseg:.1f}" fill="{col}"/>')
            if hseg > 17:
                s3.append(f'<text x="{bx+sbw/2:.1f}" y="{(y_top+y_bot)/2+4:.1f}" font-size="10" font-weight="700" fill="#ffffff" text-anchor="middle">{v:.0f}</text>')
            cum += v
        s3.append(f'<text x="{bx+sbw/2:.1f}" y="{Y3(cum)-9:.1f}" font-size="14" font-weight="700" fill="{NAVY}" text-anchor="middle">{cum:,.0f} ms</text>')
        s3.append(f'<text x="{bx+sbw/2:.1f}" y="{ay0+ah+19:.1f}" font-size="12" font-weight="700" fill="{NAVY}" text-anchor="middle">{lbl}</text>')
        s3.append(f'<text x="{bx+sbw/2:.1f}" y="{ay0+ah+34:.1f}" font-size="10" fill="{SLATE}" text-anchor="middle">{sub}</text>')

    lgx = ax0 + 422
    for idx, (cname, col) in enumerate(comp_colors):
        lgy = ay0 + 20 + idx * 28
        s3.append(f'<rect x="{lgx}" y="{lgy}" width="12" height="12" fill="{col}" rx="2"/>')
        s3.append(f'<text x="{lgx+18}" y="{lgy+10}" font-size="11" fill="{SLATE}">{escape(cname)}</text>')

    tx0, ty0, tw, th = 735, 116, 495, 330
    s3.append(f'<text x="{tx0}" y="{ty0-14}" font-size="15" font-weight="700" fill="{NAVY}">B. TP2 Dual-Socket Thread Sweep (D6, B1 ms/tok)</text>')
    ymax4 = 900.0
    Y4 = lambda v: ty0 + th - (v / ymax4) * th
    for gv in (0, 200, 400, 600, 800):
        yy = Y4(gv)
        s3.append(f'<line x1="{tx0}" y1="{yy:.1f}" x2="{tx0+tw}" y2="{yy:.1f}" stroke="{GRID}"/>')
        s3.append(f'<text x="{tx0-8}" y="{yy+4:.1f}" font-size="10.5" fill="#7c93ad" text-anchor="end">{gv}</text>')
    s3.append(f'<line x1="{tx0}" y1="{ty0+th:.1f}" x2="{tx0+tw}" y2="{ty0+th:.1f}" stroke="#cbd5e1"/>')

    tgap = 36
    tbw = (tw - tgap * (len(trows) - 1) - 40) / len(trows)
    for i, r in enumerate(trows):
        bx = tx0 + 20 + i * (tbw + tgap)
        v, b8v = float(r["b1_ms"]), float(r["b8_ms"])
        col = GREEN if i == 0 else (TEAL if i == 1 else RED)
        yv = Y4(v)
        bh = ty0 + th - yv
        s3.append(f'<rect x="{bx:.1f}" y="{yv:.1f}" width="{tbw:.1f}" height="{bh:.1f}" fill="{col}" rx="3"/>')
        s3.append(f'<text x="{bx+tbw/2:.1f}" y="{yv-9:.1f}" font-size="15" font-weight="700" fill="{col}" text-anchor="middle">{v:,.0f} ms</text>')
        s3.append(f'<text x="{bx+tbw/2:.1f}" y="{yv+20:.1f}" font-size="11" font-weight="600" fill="#ffffff" text-anchor="middle">B8: {b8v:,.0f} ms</text>')
        s3.append(f'<text x="{bx+tbw/2:.1f}" y="{ty0+th+19:.1f}" font-size="12" font-weight="700" fill="{NAVY}" text-anchor="middle">{escape(r["config"])}</text>')
        s3.append(f'<text x="{bx+tbw/2:.1f}" y="{ty0+th+34:.1f}" font-size="10" fill="{SLATE}" text-anchor="middle">{r["total_cores"]} total cores</text>')

    s3.append(f'<text x="48" y="{H3-16}" font-size="10.5" fill="#7c93ad">Sources: jobs 423280-282 (D0), 425664-666 (D3), 427907-909 (TP2 scaling), 429483-485 (D9 3-node confirmation). Lower ms/token is better.</text>')
    s3.append("</svg>")
    save_png("".join(s3), "e2e_attribution_v7.png")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        export(Path(sys.argv[1]))
    render()
