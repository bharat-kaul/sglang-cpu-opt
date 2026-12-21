"""Render 2x-DPI EMR vs. GNR B=1..64 decode comparison & 1,319-Q GSM8K signoff chart."""
import csv
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "docs/plots/glm5"
CSV_PATH = DATA / "e2e_emr_vs_gnr_bsweep.csv"
PNG_PATH = DATA / "e2e_emr_vs_gnr_bsweep_v1.png"

NAVY = "#13293d"
SLATE = "#4a607a"
GRID = "#dce4ec"
C_EMR_FP8 = "#6c7a89"
C_EMR_I8 = "#2b7a78"
C_GNR_I8 = "#d97706"
C_GNR_BF16 = "#0f52ba"
C_GPU = "#5b6472"
C_ACC_FP8 = "#2b7a78"
C_ACC_I8 = "#0f52ba"


def export(probes: Path) -> None:
    emr_fp8 = {r["batch"]: r for r in json.loads((probes / "bsweep-emr-vs-gnr-v2/emr-431526/bsweep.json").read_text())["results"]}
    emr_bf16 = {r["batch"]: r for r in json.loads((probes / "bf16-ep6-v1/emr-433339/bf16_emr.json").read_text())["results"]}
    emr_i8 = {r["batch"]: r for r in json.loads((probes / "int8-g128-signoff-v1/emr-bs-433690/bsweep.json").read_text())["results"]}
    gnr_i8 = {r["batch"]: r for r in json.loads((probes / "int8-g128-signoff-v1/gnr-bs-433691/bsweep.json").read_text())["results"]}
    gnr_bf16 = {r["batch"]: r for r in json.loads((probes / "bf16-ep6-v1/gnr-433380/t24/bf16_gnr.json").read_text())["results"]}

    with CSV_PATH.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["batch", "emr_fp8_ms", "emr_bf16_ms", "emr_int8_g128_ms", "gnr_int8_g128_tp4_ms", "gnr_bf16_dp6_ep6_ms"])
        for b in (1, 8, 32, 64):
            w.writerow([
                b,
                f"{emr_fp8[b]['med_ms']:.2f}",
                f"{emr_bf16[b]['med_ms']:.2f}",
                f"{emr_i8[b]['med_ms']:.2f}",
                f"{gnr_i8[b]['med_ms']:.2f}",
                f"{gnr_bf16[b]['med_ms']:.2f}",
            ])


def render() -> None:
    with CSV_PATH.open() as f:
        rows = list(csv.DictReader(f))

    W, H = 1200, 540
    s = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" font-family="DejaVu Sans,Arial,sans-serif">',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="42" y="36" font-size="20" font-weight="700" fill="{NAVY}">GLM-5.3-Flash: EMR vs. GNR Decode Throughput (B = 1..64) &amp; Certified 1,319-Q GSM8K</text>',
        f'<text x="42" y="58" font-size="12" fill="{SLATE}">Real 45-layer checkpoint, eager == 0 strict provenance, zero BIOS changes (GNR fixed SNC-3). Higher tok/s and higher accuracy are better.</text>',
    ]

    # ── Panel A (left): Grouped bars of Aggregate Decode tok/s at B = 1, 8, 32, 64 ──
    ax0, ay0, aw, ah = 62, 118, 700, 345
    s.append(f'<text x="{ax0}" y="{ay0-22}" font-size="14" font-weight="700" fill="{NAVY}">A. Aggregate Decode Throughput by Batch Size (tok/s)</text>')

    series = [
        ("emr_fp8_ms", "EMR FP8 TP2 (64c)", C_EMR_FP8),
        ("emr_int8_g128_ms", "EMR INT8-G128 TP2 (64c)", C_EMR_I8),
        ("gnr_int8_g128_tp4_ms", "GNR INT8-G128 TP4 (4-SNC)", C_GNR_I8),
        ("gnr_bf16_dp6_ep6_ms", "GNR BF16 DP6+EP6 (6-SNC)", C_GNR_BF16),
    ]
    # Legend
    lx = ax0
    for _, lbl, col in series:
        s.append(f'<rect x="{lx}" y="{ay0-12}" width="11" height="11" rx="2" fill="{col}"/>')
        s.append(f'<text x="{lx+15}" y="{ay0-2}" font-size="10.5" fill="{NAVY}">{lbl}</text>')
        lx += 176

    ymax = 75.0
    for yv in (0, 15, 30, 45, 60, 75):
        yy = ay0 + ah - ah * (yv / ymax)
        s.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax0+aw}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'<text x="{ax0-8}" y="{yy+4:.1f}" font-size="10.5" text-anchor="end" fill="{SLATE}">{yv}</text>')
    s.append(f'<line x1="{ax0}" y1="{ay0+ah}" x2="{ax0+aw}" y2="{ay0+ah}" stroke="{NAVY}" stroke-width="1.2"/>')

    gw = aw / len(rows)
    bw = 30
    gap = 6
    for gi, r in enumerate(rows):
        b = int(r["batch"])
        gx = ax0 + gi * gw + (gw - (4 * bw + 3 * gap)) / 2
        s.append(f'<text x="{ax0 + (gi + 0.5) * gw:.1f}" y="{ay0+ah+20}" font-size="12" font-weight="700" text-anchor="middle" fill="{NAVY}">B = {b}</text>')
        for si, (col_key, _, col) in enumerate(series):
            tps = b * 1000.0 / float(r[col_key])
            bh = ah * (tps / ymax)
            bx = gx + si * (bw + gap)
            by = ay0 + ah - bh
            s.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw}" height="{bh:.1f}" rx="2" fill="{col}"/>')
            s.append(f'<text x="{bx + bw/2:.1f}" y="{by - 4:.1f}" font-size="9.5" font-weight="700" text-anchor="middle" fill="{col}">{tps:.1f}</text>')

    # Callout badges for key speedups
    s.append(f'<text x="{ax0 + 0.5*gw:.1f}" y="{ay0+ah+36}" font-size="10" text-anchor="middle" fill="{C_GNR_I8}">Best B1: 4.58 (1.33× EMR INT8)</text>')
    s.append(f'<text x="{ax0 + 1.5*gw:.1f}" y="{ay0+ah+36}" font-size="10" text-anchor="middle" fill="{C_GNR_BF16}">1.60× EMR FP8 / 1.91× BF16</text>')
    s.append(f'<text x="{ax0 + 2.5*gw:.1f}" y="{ay0+ah+36}" font-size="10" text-anchor="middle" fill="{C_GNR_BF16}">1.57× EMR FP8 / 1.72× BF16</text>')
    s.append(f'<text x="{ax0 + 3.5*gw:.1f}" y="{ay0+ah+36}" font-size="10" text-anchor="middle" fill="{C_GNR_BF16}">1.92× EMR FP8 / 1.84× BF16</text>')

    # ── Panel B (right): Full 1,319-Question GSM8K Accuracy Signoff ──
    bx0, by0, bw_p, bh_p = 820, 118, 340, 345
    s.append(f'<text x="{bx0}" y="{by0-22}" font-size="14" font-weight="700" fill="{NAVY}">B. Full 1,319-Q GSM8K Signoff (%)</text>')
    s.append(f'<text x="{bx0}" y="{by0-4}" font-size="10.5" fill="{SLATE}">All 1,319 test questions; exact final binaries</text>')

    ymin_a, ymax_a = 92.0, 96.5
    for yv in (92, 93, 94, 95, 96):
        yy = by0 + bh_p - bh_p * ((yv - ymin_a) / (ymax_a - ymin_a))
        s.append(f'<line x1="{bx0}" y1="{yy:.1f}" x2="{bx0+bw_p}" y2="{yy:.1f}" stroke="{GRID}" stroke-width="1"/>')
        s.append(f'<text x="{bx0-8}" y="{yy+4:.1f}" font-size="10.5" text-anchor="end" fill="{SLATE}">{yv}%</text>')
    s.append(f'<line x1="{bx0}" y1="{by0+bh_p}" x2="{bx0+bw_p}" y2="{by0+bh_p}" stroke="{NAVY}" stroke-width="1.2"/>')

    # GPU 95.07% reference dashed line
    ygpu = by0 + bh_p - bh_p * ((95.07 - ymin_a) / (ymax_a - ymin_a))
    s.append(f'<line x1="{bx0}" y1="{ygpu:.1f}" x2="{bx0+bw_p}" y2="{ygpu:.1f}" stroke="{C_GPU}" stroke-width="1.3" stroke-dasharray="5 3"/>')

    acc_bars = [
        ("H200 GPU\n(FP8 Oracle)", 95.07, "1254/1319", "20.57 H200-h", C_GPU),
        ("EMR D10c\n(TP2 FP8)", 95.07, "1254/1319", "10.03 EMR-h", C_ACC_FP8),
        ("EMR INT8\n(Group-128)", 95.45, "1259/1319", "9.53 EMR-h", C_ACC_I8),
    ]
    abw = 68
    agw = bw_p / len(acc_bars)
    for ai, (lbl, pct, frac, cost, col) in enumerate(acc_bars):
        cx = bx0 + (ai + 0.5) * agw
        bar_h = bh_p * ((pct - ymin_a) / (ymax_a - ymin_a))
        by = by0 + bh_p - bar_h
        s.append(f'<rect x="{cx - abw/2:.1f}" y="{by:.1f}" width="{abw}" height="{bar_h:.1f}" rx="3" fill="{col}"/>')
        s.append(f'<text x="{cx:.1f}" y="{by - 18:.1f}" font-size="12" font-weight="700" text-anchor="middle" fill="{col}">{pct:.2f}%</text>')
        s.append(f'<text x="{cx:.1f}" y="{by - 5:.1f}" font-size="9.5" text-anchor="middle" fill="{SLATE}">{frac}</text>')
        l1, l2 = lbl.split("\n")
        s.append(f'<text x="{cx:.1f}" y="{by0+bh_p+17}" font-size="10.5" font-weight="700" text-anchor="middle" fill="{NAVY}">{l1}</text>')
        s.append(f'<text x="{cx:.1f}" y="{by0+bh_p+31}" font-size="10" text-anchor="middle" fill="{SLATE}">{l2}</text>')
        s.append(f'<text x="{cx:.1f}" y="{by0+bh_p+45}" font-size="9.5" text-anchor="middle" fill="{SLATE}">{cost}</text>')

    s.append(f'<text x="42" y="{H-12}" font-size="10" fill="#7c93ad">Sources: EMR jobs 431526 (FP8), 433339 (BF16), 433690 (INT8-G128), 433689_[0-13] (1,319-Q GSM8K); GNR jobs 433691 (TP4 INT8-G128), 433380 (6-SNC BF16 DP6+EP6).</text>')
    s.append("</svg>")
    subprocess.run(["rsvg-convert", "-z", "2", "-o", str(PNG_PATH)], input="".join(s).encode(), check=True)
    print(f"Rendered {PNG_PATH}")


if __name__ == "__main__":
    if len(sys.argv) == 2:
        export(Path(sys.argv[1]))
    render()
