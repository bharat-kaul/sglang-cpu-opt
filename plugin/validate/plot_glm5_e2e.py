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
    wrows = {r["key"]: r for r in csv.DictReader((DATA / "e2e_workloads.csv").open())}
    lrows = list(csv.DictReader((DATA / "e2e_b1_ladder.csv").open()))
    arows = list(csv.DictReader((DATA / "e2e_attribution.csv").open()))
    trows = list(csv.DictReader((DATA / "e2e_thread_scaling.csv").open()))

    FONT = '-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif'
    NAVY, SLATE, GRID = "#0b2447", "#5b6b80", "#eef2f7"
    RED, GREEN, TEAL, BLUE = "#c0504d", "#2f6f4f", "#18796e", "#1b6ca8"

    def save_png(svg_str: str, out_name: str) -> None:
        subprocess.run(
            ["rsvg-convert", "-z", "2", "-o", str(DATA / out_name)],
            input=svg_str.encode(),
            check=True,
        )

    # ── Chart 1: DSv4-style 2-panel vertical bar chart (Prefill & Decode throughput, tok/s) ──
    W, H = 1240, 560
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}">',
         f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
         f'<text x="48" y="36" font-size="21" font-weight="700" fill="{NAVY}">GLM-5.3-Flash CPU End-to-End Throughput — Baseline vs. Optimized (EMR)</text>',
         f'<text x="48" y="60" font-size="12" fill="{SLATE}">Real 45-layer FP8 checkpoint, TP1, 16 spread workers on Xeon 8592+ (DDR5-5600), 3-node replicated medians. Higher is better. Exact bit-identical logits.</text>',
         f'<rect x="48" y="76" width="13" height="13" fill="{RED}" rx="2"/>',
         f'<text x="67" y="87" font-size="11.5" fill="{SLATE}">Baseline (all-off / 7-switch, spin=0)</text>',
         f'<rect x="305" y="76" width="13" height="13" fill="{GREEN}" rx="2"/>',
         f'<text x="324" y="87" font-size="11.5" fill="{SLATE}">Optimized (wired Phase-1 native KDA + block64 MoE + 45L mHC, spin=3000)</text>']

    def grouped_panel(title, unit, groups, x0, y0, w, h, ymax, ystep):
        top, plotH = y0 + 30, h - 78
        Y = lambda v: top + plotH - (v / ymax) * plotH
        s.append(f'<text x="{x0}" y="{y0+14}" font-size="15" font-weight="700" fill="{NAVY}">{escape(title)}</text>')
        gv = 0.0
        while gv <= ymax + 1e-9:
            yy = Y(gv)
            s.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+w}" y2="{yy:.1f}" stroke="{GRID}"/>')
            s.append(f'<text x="{x0-8}" y="{yy+4:.1f}" font-size="10.5" fill="#7c93ad" text-anchor="end">{gv:.1f}</text>')
            gv += ystep
        s.append(f'<line x1="{x0}" y1="{top+plotH:.1f}" x2="{x0+w}" y2="{top+plotH:.1f}" stroke="#cbd5e1"/>')
        s.append(f'<text x="{x0-42}" y="{top+plotH/2:.1f}" font-size="11" fill="{SLATE}" transform="rotate(-90 {x0-42} {top+plotH/2:.1f})" text-anchor="middle">{escape(unit)}</text>')
        ng = len(groups)
        ggap = 36
        gw = (w - ggap * (ng - 1)) / ng
        bw = min(74, (gw - 16) / 2)
        for i, (glabel, gsub, bval, oval, sp) in enumerate(groups):
            gx = x0 + i * (gw + ggap) + (gw - (2 * bw + 12)) / 2
            for j, (val, col, tag) in enumerate([(bval, RED, "base"), (oval, GREEN, f"{sp:.2f}×")]):
                bx = gx + j * (bw + 12)
                yv = Y(val)
                bh = top + plotH - yv
                s.append(f'<rect x="{bx:.1f}" y="{yv:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}" rx="3"/>')
                s.append(f'<text x="{bx+bw/2:.1f}" y="{yv-8:.1f}" font-size="14" font-weight="700" fill="{col}" text-anchor="middle">{val:.2f}</text>')
                if bh > 24:
                    s.append(f'<text x="{bx+bw/2:.1f}" y="{yv+17:.1f}" font-size="10.5" font-weight="600" fill="#ffffff" text-anchor="middle">{escape(tag)}</text>')
            cx = gx + bw + 6
            s.append(f'<text x="{cx:.1f}" y="{top+plotH+19:.1f}" font-size="12" font-weight="600" fill="{NAVY}" text-anchor="middle">{escape(glabel)}</text>')
            s.append(f'<text x="{cx:.1f}" y="{top+plotH+34:.1f}" font-size="10" fill="{SLATE}" text-anchor="middle">{escape(gsub)}</text>')

    def tps(key, toks):
        r = wrows[key]
        b = float(r["all_off_ms"] or r["seven_switch_spin0_ms"])
        o = float(r["opt_spin3000_ms"])
        return 1000.0 * toks / b, 1000.0 * toks / o, float(r["total_speedup_vs_anchor"])

    prefill_groups = [
        ("B1 Prefill (fresh8)", "8 prompt tokens", *tps("fresh8_prefill", 8)),
        ("B8 Prefill (m8)", "8 reqs × 1 tok", *tps("m8_prefill", 8)),
    ]
    decode_groups = [
        ("B1 Decode (fresh8)", "short context", *tps("fresh8_decode", 1)),
        ("B1 Decode (GSM8K)", "Q256, 79-tok prompt", *tps("gsm256_decode", 1)),
        ("B8 Decode (m8)", "8 concurrent reqs", *tps("m8_decode", 8)),
    ]
    grouped_panel("Prefill Throughput (TTFT)", "prefill tok/s", prefill_groups, 72, 118, 460, 395, 2.0, 0.5)
    grouped_panel("Decode Throughput (TPOT / Agg)", "decode tok/s", decode_groups, 610, 118, 585, 395, 2.0, 0.5)
    s.append(f'<text x="48" y="{H-16}" font-size="10.5" fill="#7c93ad">Sources: jobs 411713/411897/411899 (all-off), 425602-604 (B1 GSM8K anchor), 425664-666 (3-node confirmation). GSM8K full-set accuracy: CPU 94.92% vs GPU 95.07% (1,319 Q).</text>')
    s.append("</svg>")
    save_png("".join(s), "e2e_speedups_v3.png")

    # ── Chart 2: DSv4-style progressive vertical bar chart (B1 GSM8K Q256 Decode Progression) ──
    W2, H2 = 1240, 520
    s2 = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W2} {H2}" width="{W2}" height="{H2}" font-family="{FONT}">',
          f'<rect width="{W2}" height="{H2}" fill="#ffffff"/>',
          f'<text x="48" y="36" font-size="21" font-weight="700" fill="{NAVY}">Decode (B1 GSM8K Q256) Wall-Time Progression on EMR</text>',
          f'<text x="48" y="59" font-size="12" fill="{SLATE}">Real 45-layer FP8 model, 16 spread workers (TP1). Higher tok/s is better. Dashed line = measured 16-core read-only scan of the 11.07 GB FP8 weights (2.07 tok/s; not a compute ceiling).</text>']

    px0, py0, pw, ph = 84, 96, 1108, 345
    ymax2 = 2.30
    Y2 = lambda v: py0 + ph - (v / ymax2) * ph
    for gv in (0.0, 0.5, 1.0, 1.5, 2.0):
        yy = Y2(gv)
        s2.append(f'<line x1="{px0}" y1="{yy:.1f}" x2="{px0+pw}" y2="{yy:.1f}" stroke="{GRID}"/>')
        s2.append(f'<text x="{px0-10}" y="{yy+4:.1f}" font-size="10.5" fill="#7c93ad" text-anchor="end">{gv:.1f}</text>')
    s2.append(f'<line x1="{px0}" y1="{py0+ph:.1f}" x2="{px0+pw}" y2="{py0+ph:.1f}" stroke="#cbd5e1"/>')
    s2.append(f'<text x="34" y="{py0+ph/2:.1f}" font-size="11.5" fill="{SLATE}" transform="rotate(-90 34 {py0+ph/2:.1f})" text-anchor="middle">B1 decode tok/s</text>')

    # Dashed 16-core weight-scan reference (11.07 GB / 482.8 ms = 2.071 tok/s)
    yr2 = Y2(2.071)
    s2.append(f'<line x1="{px0}" y1="{yr2:.1f}" x2="{px0+pw}" y2="{yr2:.1f}" stroke="{BLUE}" stroke-width="2" stroke-dasharray="7 5"/>')
    s2.append(f'<text x="{px0}" y="{yr2-7:.1f}" font-size="11" font-weight="600" fill="{BLUE}">16-core read-only weight scan: 2.07 tok/s (483 ms for 11.07 GB; omits compute/KDA/MLA — TP2 needed to unlock dual-socket BW)</text>')

    # Pick the clean 5-stage progressive story from e2e_b1_ladder.csv + D4 next
    by_step = {r["step"]: float(r["ms_per_token"]) for r in lrows}
    d0 = 1000.0 / by_step["7-switch baseline (16t, spin=0)"]
    d1 = 1000.0 / by_step["+ Native KDA decode (34 layers)"]
    d2 = 1000.0 / by_step["+ Composed block64_handoff MoE (42L)"]
    d3 = 1000.0 / by_step["+ GOMP_SPINCOUNT=3000 (16t, confirmed)"]
    stages = [
        ("D0 Baseline", "7-switch, 16t-spin0", d0, by_step["7-switch baseline (16t, spin=0)"], RED, "1.00×"),
        ("D1 +KDA Decode", "native C++ 34L", d1, by_step["+ Native KDA decode (34 layers)"], TEAL, f"{d1/d0:.2f}×"),
        ("D2 +MoE Handoff", "block64_handoff 42L", d2, by_step["+ Composed block64_handoff MoE (42L)"], TEAL, f"{d2/d0:.2f}×"),
        ("D3 +45L mHC + Spin", "confirmed 3-node", d3, by_step["+ GOMP_SPINCOUNT=3000 (16t, confirmed)"], GREEN, f"{d3/d0:.2f}×"),
        ("D4 +Parallel MoE / TP2", "dual-socket target", None, None, "#c9d3df", "pending"),
    ]
    gap2 = 34
    bw2 = (pw - gap2 * (len(stages) - 1)) / len(stages)
    for i, (lbl, sub, val, ms_v, col, tag) in enumerate(stages):
        x = px0 + i * (bw2 + gap2)
        if val is None:
            gh = Y2(1.40)
            s2.append(f'<rect x="{x:.1f}" y="{gh:.1f}" width="{bw2:.1f}" height="{py0+ph-gh:.1f}" fill="#f1f5f9" stroke="#9db0c6" stroke-width="1.5" stroke-dasharray="6 4" rx="3"/>')
            s2.append(f'<text x="{x+bw2/2:.1f}" y="{(gh+py0+ph)/2:.1f}" font-size="13" font-weight="600" fill="#7c93ad" text-anchor="middle">next opportunity</text>')
            s2.append(f'<text x="{x+bw2/2:.1f}" y="{(gh+py0+ph)/2+18:.1f}" font-size="11" fill="#7c93ad" text-anchor="middle">(~1.5×–2.2× est.)</text>')
        else:
            yv = Y2(val)
            bh = py0 + ph - yv
            s2.append(f'<rect x="{x:.1f}" y="{yv:.1f}" width="{bw2:.1f}" height="{bh:.1f}" fill="{col}" rx="3"/>')
            s2.append(f'<text x="{x+bw2/2:.1f}" y="{yv-10:.1f}" font-size="16" font-weight="700" fill="{col}" text-anchor="middle">{val:.2f} tok/s</text>')
            if bh > 36:
                s2.append(f'<text x="{x+bw2/2:.1f}" y="{yv+20:.1f}" font-size="12" font-weight="700" fill="#ffffff" text-anchor="middle">{tag}</text>')
                s2.append(f'<text x="{x+bw2/2:.1f}" y="{yv+36:.1f}" font-size="10.5" fill="#e2e8f0" text-anchor="middle">{ms_v:,.0f} ms</text>')
        s2.append(f'<text x="{x+bw2/2:.1f}" y="{py0+ph+20:.1f}" font-size="12" font-weight="700" fill="{NAVY}" text-anchor="middle">{escape(lbl)}</text>')
        s2.append(f'<text x="{x+bw2/2:.1f}" y="{py0+ph+36:.1f}" font-size="10.5" fill="{SLATE}" text-anchor="middle">{escape(sub)}</text>')

    s2.append(f'<text x="48" y="{H2-16}" font-size="10.5" fill="#7c93ad">Solid = measured 3-node EMR medians (jobs 425602-604, 425664-666); dashed ghost = next architectural lever (parallel-across-experts MoE + TP2).</text>')
    s2.append("</svg>")
    save_png("".join(s2), "e2e_progression_v3.png")

    # ── Chart 3: DSv4-style vertical stacked attribution + thread scaling vertical bars ──
    W3, H3 = 1240, 540
    s3 = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W3} {H3}" width="{W3}" height="{H3}" font-family="{FONT}">',
          f'<rect width="{W3}" height="{H3}" fill="#ffffff"/>',
          f'<text x="48" y="36" font-size="21" font-weight="700" fill="{NAVY}">GLM-5.3-Flash Decode Time Attribution &amp; Global Thread Scaling (EMR)</text>',
          f'<text x="48" y="59" font-size="12" fill="{SLATE}">Left: exclusive module latency before vs. after wiring Phase-1 native stack (ms/token). Right: global OMP thread sweep on Arm 2 + 45L mHC (TP1).</text>']

    comp_colors = [
        ("MoE + Dense MLP", "#2f6f4f"),
        ("MLA attention", "#1b6ca8"),
        ("KDA attention", "#d97706"),
        ("Layer other (mHC/norms)", "#7c3aed"),
        ("Outside timed modules", "#94a3b8"),
    ]
    # Left panel: 2 tall vertical stacked bars (B1 Baseline vs B1 Opt)
    ax0, ay0, aw, ah = 84, 118, 430, 330
    s3.append(f'<text x="{ax0}" y="{ay0-14}" font-size="15" font-weight="700" fill="{NAVY}">A. B1 Decode Attribution (ms/token)</text>')
    ymax3 = 3500.0
    Y3 = lambda v: ay0 + ah - (v / ymax3) * ah
    for gv in (0, 500, 1000, 1500, 2000, 2500, 3000):
        yy = Y3(gv)
        s3.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax0+aw}" y2="{yy:.1f}" stroke="{GRID}"/>')
        s3.append(f'<text x="{ax0-8}" y="{yy+4:.1f}" font-size="10.5" fill="#7c93ad" text-anchor="end">{gv}</text>')
    s3.append(f'<line x1="{ax0}" y1="{ay0+ah:.1f}" x2="{ax0+aw}" y2="{ay0+ah:.1f}" stroke="#cbd5e1"/>')
    s3.append(f'<text x="34" y="{ay0+ah/2:.1f}" font-size="11" fill="{SLATE}" transform="rotate(-90 34 {ay0+ah/2:.1f})" text-anchor="middle">ms / token</text>')

    b1_series = [
        ("B1 Baseline (7-switch, 16t-spin0)", "Baseline", "16t-spin0"),
        ("B1 Optimized (16t-spin3000)", "Optimized", "16t-spin3000"),
    ]
    sbw = 104
    for idx, (sname, lbl, sub) in enumerate(b1_series):
        bx = ax0 + 36 + idx * (sbw + 54)
        cum = 0.0
        for cname, col in comp_colors:
            row = next(r for r in arows if r["series"] == sname and r["component"] == cname)
            v = float(row["ms"])
            y_bot = Y3(cum)
            y_top = Y3(cum + v)
            hseg = y_bot - y_top
            s3.append(f'<rect x="{bx:.1f}" y="{y_top:.1f}" width="{sbw}" height="{hseg:.1f}" fill="{col}"/>')
            if hseg > 18:
                s3.append(f'<text x="{bx+sbw/2:.1f}" y="{(y_top+y_bot)/2+4:.1f}" font-size="10.5" font-weight="700" fill="#ffffff" text-anchor="middle">{v:.0f}</text>')
            cum += v
        s3.append(f'<text x="{bx+sbw/2:.1f}" y="{Y3(cum)-9:.1f}" font-size="14" font-weight="700" fill="{NAVY}" text-anchor="middle">{cum:,.0f} ms</text>')
        s3.append(f'<text x="{bx+sbw/2:.1f}" y="{ay0+ah+19:.1f}" font-size="12" font-weight="700" fill="{NAVY}" text-anchor="middle">{lbl}</text>')
        s3.append(f'<text x="{bx+sbw/2:.1f}" y="{ay0+ah+34:.1f}" font-size="10" fill="{SLATE}" text-anchor="middle">{sub}</text>')

    # Legend next to stacked bars
    lgx = ax0 + 312
    for idx, (cname, col) in enumerate(comp_colors):
        lgy = ay0 + 28 + idx * 28
        s3.append(f'<rect x="{lgx}" y="{lgy}" width="12" height="12" fill="{col}" rx="2"/>')
        s3.append(f'<text x="{lgx+18}" y="{lgy+10}" font-size="11" fill="{SLATE}">{escape(cname)}</text>')

    # Right panel: Thread scaling vertical bars (B1 decode ms/token, lower is better)
    tx0, ty0, tw, th = 640, 118, 550, 330
    s3.append(f'<text x="{tx0}" y="{ty0-14}" font-size="15" font-weight="700" fill="{NAVY}">B. Global Thread Scaling on Arm 2 + mHC (B1 ms/token)</text>')
    ymax4 = 1800.0
    Y4 = lambda v: ty0 + th - (v / ymax4) * th
    for gv in (0, 300, 600, 900, 1200, 1500, 1800):
        yy = Y4(gv)
        s3.append(f'<line x1="{tx0}" y1="{yy:.1f}" x2="{tx0+tw}" y2="{yy:.1f}" stroke="{GRID}"/>')
        s3.append(f'<text x="{tx0-8}" y="{yy+4:.1f}" font-size="10.5" fill="#7c93ad" text-anchor="end">{gv}</text>')
    s3.append(f'<line x1="{tx0}" y1="{ty0+th:.1f}" x2="{tx0+tw}" y2="{ty0+th:.1f}" stroke="#cbd5e1"/>')

    tgap = 22
    tbw = (tw - tgap * (len(trows) - 1)) / len(trows)
    for i, r in enumerate(trows):
        bx = tx0 + i * (tbw + tgap)
        v = float(r["b1_arm2_mhc_ms"])
        b8v = float(r["b8_arm2_mhc_ms"])
        col = GREEN if r["config"] in ("16t-spin3000", "32t-spin3000") else (RED if r["config"] in ("64t-spin3000", "128t-spin3000") else TEAL)
        yv = Y4(v)
        bh = ty0 + th - yv
        s3.append(f'<rect x="{bx:.1f}" y="{yv:.1f}" width="{tbw:.1f}" height="{bh:.1f}" fill="{col}" rx="3"/>')
        s3.append(f'<text x="{bx+tbw/2:.1f}" y="{yv-8:.1f}" font-size="13.5" font-weight="700" fill="{col}" text-anchor="middle">{v:,.0f}</text>')
        s3.append(f'<text x="{bx+tbw/2:.1f}" y="{yv+18:.1f}" font-size="10" fill="#ffffff" text-anchor="middle">B8: {b8v/1000:.2f}s</text>')
        s3.append(f'<text x="{bx+tbw/2:.1f}" y="{ty0+th+19:.1f}" font-size="11" font-weight="700" fill="{NAVY}" text-anchor="middle">{escape(r["config"])}</text>')
        s3.append(f'<text x="{bx+tbw/2:.1f}" y="{ty0+th+34:.1f}" font-size="9.5" fill="{SLATE}" text-anchor="middle">{"best B8" if r["config"]=="16t-spin3000" else ("best B1" if r["config"]=="32t-spin3000" else ("regresses" if r["config"] in ("64t-spin3000","128t-spin3000") else "anchor"))}</text>')

    s3.append(f'<text x="48" y="{H3-16}" font-size="10.5" fill="#7c93ad">Sources: jobs 423280-282 (B1 baseline), 425664-666 (B1/B8 opt 3-node), 425642-646 (scaling wave). Lower ms/token is better.</text>')
    s3.append("</svg>")
    save_png("".join(s3), "e2e_attribution_v3.png")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        export(Path(sys.argv[1]))
    render()
