# GLM-5.3-Flash — End-to-End CPU Wall-Time & Accuracy (EMR & GNR-AP)

> **Direct 100%-reliable chart viewer (no GitHub raw/Camo proxy):** https://bharat-kaul.github.io/sglang-cpu-opt/glm5.html  
> **Model & Precision:** `GLM-5.3-Flash` (45 layers: 34 KDA + 11 MLA, 42 MoE × 288 **Native FP8** routed experts + opt-in **Group-128 `W8A8` AMX-INT8** & **Lossless BF16 `DP6+EP6`**; zero `sglang/` fork, `eager == 0`)  
> **Companion Page:** [Standalone Kernel Performance (FP8/BF16 & INT8)](glm5-kernel-performance-journey.md) · **Full Historical Log:** [archive](archive/verbose-pre-template/glm5-end-to-end-performance.md)

---

## 1. End-to-End Measured vs. Roofline: EMR vs. GNR-AP (`B = 1..64` Real 45L Weights)

![GLM-5.3-Flash — End-to-End Decode Throughput: EMR vs. GNR-AP (BF16 & AMX-INT8)](plots/glm5/glm5_e2e_emr_vs_gnr_v2.png)

> [Open chart directly on Pages](https://bharat-kaul.github.io/sglang-cpu-opt/images/2785cca32565ab75d18a79541d288f0bc03034e0c92fd827c484284c07a28cd8/docs/plots/glm5/glm5_e2e_emr_vs_gnr_v2.png)

| Platform & Config (`eager == 0`, 16/16 exact Q256 tokens) | `B=1` Decode | `B=8` Decode | `B=32` Decode | `B=64` Decode | Jobs |
|---|---:|---:|---:|---:|---|
| **EMR D0 Baseline** (`TP=1`, 16t, 7-switch) | `0.32 tok/s` (`3,157 ms`) | `0.60 tok/s` (`13,310 ms`) | — | — | `425602–604` |
| **EMR D10 FP8 · `TP=2`** (64c, adaptive MoE + AVX-512 `dpbf16`) | `3.78 tok/s` (`264.4 ms`, `11.9×`) | `12.25 tok/s` (`653.1 ms`, `20.4×`) | `25.46 tok/s` | `34.42 tok/s` | `429645–47`, `431526` |
| **EMR Lossless BF16 · `TP=2`** (64c, AMX `TDPBF16PS`) | `2.97 tok/s` (`336.2 ms`) | `10.73 tok/s` (`745.5 ms`) | `23.29 tok/s` | `34.24 tok/s` | `454985` |
| **EMR Opt-In `W8A8` INT8-G128 · `TP=2`** (64c, AMX `TDPBSSD`) | `3.43 tok/s` (`291.4 ms`) | `12.94 tok/s` (`618.5 ms`) | `32.64 tok/s` (`1.28×`) | **`52.45 tok/s`** (**`1.52×`** FP8) | `433690`, `454984` |
| **GNR-AP Opt-In `W8A8` INT8-G128 · `TP=4` / `EP6`** (4–6 SNC) | **`4.58 tok/s`** (`218.5 ms`, **`14.4×`** D0) | `17.58 tok/s` (`455.1 ms`, `EP6`) | `30.11 tok/s` | `47.00 tok/s` | `433691`, `454986` |
| **GNR-AP Lossless BF16 · `DP6+EP6`** (6-SNC, 24 DDR5 ch = `1,358 GB/s`) | `3.38 tok/s` (`295.6 ms`) | **`19.61 tok/s`** (`1.60×` EMR FP8) | **`40.07 tok/s`** (`1.57×`) | **`66.23 tok/s`** (**`1.93×`** EMR BF16) | `433380` |
| *Analytical EMR 2-Socket BW Roof* (`574.2 GB/s` Triad, `22.7 / 65.8 GB`) | *`25.30 tok/s` (`40 ms`)* | *`69.80 tok/s` (`115 ms`)* | — | — | `403523` |

---

## 2. Gap Attribution & Recommendations

- **Software FP8 unpack vs. native AMX (`1.52×` on EMR):** Because Intel AMX has no native FP8 tile, `fp8_mm_block64` spends substantial cycles in software FP8→BF16 `decode_vec`. **Fix implemented:** Opt-in **Group-128 `W8A8` AMX-INT8 (`TDPBSSD`)** lifted EMR `B=64` to **`52.45 tok/s` (`1.52×`)** and GNR `B=1` to **`4.58 tok/s` (`218.5 ms`)** while improving GSM8K accuracy (`95.45%`).
- **GNR SNC-3 topology (`TP=2` spillover vs. `DP6+EP6`):** Under SNC-3, each NUMA domain has 4 channels (`226 GB/s`, `251 GiB`), so `TP=2` (~250 GiB/rank) spilled across chiplets (`0.69×` EMR). **Fix implemented:** **Lossless BF16 `TP=1 (DP6-Attn) + EP6-MoE`** across all 6 SNCs (`~110 GiB`/SNC, zero attention all-reduce) unlocked **`66.23 tok/s` at `B=64` (`1.92×` EMR FP8)**.
- **Remaining gap to BW roof (`12–19%` at `B=1..8`):** Dominated by replicated 288-expert routing + small-M per-layer dispatch across 45 layers. **Recommendation:** Fuse `DP6+EP6` with `W8A8` INT8-G128 experts on GNR-AP (combines `6`-SNC zero-all-reduce scaling with `2×` smaller INT8 weights).

---

## 3. Accuracy Sign-Off (Full 1,319-Q GSM8K vs. `TP=4` H200 GPU Oracle)

| System & Build (`eager == 0`, frozen greedy protocol) | Correct / 1,319 | Accuracy | Delta vs. H200 | Invalid / Trunc | Campaign Cost | Jobs |
|---|---:|---:|---:|---:|---:|---|
| **H200 GPU Oracle** (`TP=4`, FP8) | `1,254 / 1,319` | **95.07%** | — | `5 / 1` | `20.57` H200 dev-h | `gsm-full-paired-v1` |
| **EMR CPU `TP=1` Baseline** (`16t-spin0`) | `1,252 / 1,319` | `94.92%` | `-0.15 pp` | `5 / 1` | `106.14` EMR node-h | `gsm-full-paired-v1` |
| **EMR CPU D10 FP8 (`TP=2`, final unified `.so`)** | **`1,254 / 1,319`** | **95.07%** | **`0.00 pp`** | `3 / 3` | **`10.03` EMR node-h** (`10.6×`↓) | `429650_[0-13]` |
| **EMR CPU Opt-In `W8A8` INT8-G128 (`TP=2`)** | **`1,259 / 1,319`** | **95.45%** | **`+0.38 pp`** | `4 / 2` | **`9.53` EMR node-h** (`11.1×`↓) | `433689_[0-13]` |
