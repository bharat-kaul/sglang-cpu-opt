# DeepSeek-V4-Flash — End-to-End CPU Wall-Time & Accuracy (EMR & GNR-AP)

> **Direct 100%-reliable chart viewer (no GitHub raw/Camo proxy):** https://bharat-kaul.github.io/sglang-cpu-opt/dsv4.html  
> **Model & Precision:** `DeepSeek-V4-Flash` (284B total / 13B active, 43 layers; **Native MXFP4 W4A16** routed MoE + **FP8** MLA/shared + **BF16** AMX compute; ~200 GB resident fits 1 NUMA domain; zero `sglang/` fork, `eager == 0`)  
> **Companion Page:** [Standalone Kernel Performance](kernel-pilot-performance.md) · **Full Historical Log:** [archive](archive/verbose-pre-template/dsv4-e2e-wall-time.md)

---

## 1. End-to-End Measured vs. Roofline: EMR vs. GNR-AP (Real 43L Weights)

![DeepSeek-V4-Flash — End-to-End Throughput: EMR vs. GNR-AP](https://bharat-kaul.github.io/sglang-cpu-opt/images/972548f495acba5b1f8a347f6748d80962a9865a2de6ceaf13fe7302453183de/docs/plots/dsv4_e2e_emr_vs_gnr_v1.png)

> [Open chart directly on Pages](https://bharat-kaul.github.io/sglang-cpu-opt/images/972548f495acba5b1f8a347f6748d80962a9865a2de6ceaf13fe7302453183de/docs/plots/dsv4_e2e_emr_vs_gnr_v1.png)

| Platform & Config (`eager == 0` under `CK_STRICT=1`, `S=128` unless noted) | Prefill `B=32` | Decode `B=32` (TPOT) | Decode `B=64` | Decode `B=1` (`S=1024`) | Jobs |
|---|---:|---:|---:|---:|---|
| **EMR `base` (`main`, 1-sock 32c)** | `146.7 tok/s` | `38.4 tok/s` (`834 ms`) | — | `4.76 tok/s` (`210 ms`) | `429141/42` |
| **EMR `stage12_m12` (1-sock 32c, +1-Region MoE + M1/M2 AMX)** | **`214.6 tok/s`** (`1.46×`) | `46.4 tok/s` (`690 ms`, `1.21×`) | — | **`5.86 tok/s`** (`171 ms`, **`1.24×`** M1/M2) | `437586` |
| **EMR `stage12_tp2` (2-sock 64c, local DRAM)** | `212.0 tok/s` | `51.9 tok/s` (`1.35×`) | **`73.0 tok/s`** (`877 ms`) | `5.60 tok/s` | `429141/42` |
| **GNR-AP `stage12` (1-SNC 32c)** | `154.4 tok/s` | `40.8 tok/s` (`785 ms`) | — | `4.80 tok/s` (`208 ms`) | `430918` |
| **GNR-AP `stage12_tp2` (2-SNC 64c)** | `181.4 tok/s` | **`55.1 tok/s`** (`581 ms`) | `63.5 tok/s` (`1,008 ms`) | `4.12 tok/s` *(B=1 AR)* | `430918` |
| **GNR-AP `3×DP` (1-sock 96c, 3 SNC replicas)** | **`315.3 tok/s`** (`98%` roof) | **`63.0 tok/s`** (`51%` roof) | — | — | `2026-11-12` |
| *Central Analytical 1-Socket Roofline* (`dsv4_socket_roofline_analytical.json`) | *EMR `203` / GNR `321` tok/s* | *EMR `88` / GNR `125` tok/s* | — | — | [analytical](../plugin/validate/results/dsv4_socket_roofline_analytical.json) |

---

## 2. Gap Attribution & Recommendations

- **Prefill is at the analytical socket roofline:** EMR `stage12_m12` (`214.6 tok/s`) and GNR `3×DP` (`315.3 tok/s`, `98%` of `321 tok/s` central analytical roof) have closed the Stage 1+2 + M1/M2 prefill gaps (`eager == 0`, 1-region cooperative MXFP4 MoE, native BF16 AMX sparse attention).
- **Decode gap (`52–63 tok/s` vs. `88–125 tok/s` analytical socket roof at `B=32`):** Decode still runs a dense causal fallback over KV history instead of incremental-sparse paged attention, plus per-layer dispatch across 43 layers. **Recommendations:** (1) wire incremental-sparse decode (`O(context²) → O(context·topk)`) into the paged Flash-MLA serving runtime, and (2) run `6× SNC-3 DP` on dual-socket GNR-AP (same pattern that scaled Nemotron-Cascade-3 `5.91×`).

---

## 3. Accuracy Sign-Off (Full Matched 1,311-Q GSM8K vs. `TP=4` GPU Oracle)

| Configuration (identical 1,311 post-shot GSM8K protocol) | Correct / 1,311 | Accuracy | Delta vs. GPU | Invalid | Provenance |
|---|---:|---:|---:|---:|---|
| **Matched GPU Oracle** (`TP=4`, fresh matched protocol) | `1,245 / 1,311` | **94.97%** | — | `0` | [20261109.json](../plugin/validate/results/dsv4_latest_fullacc_20261109.json) |
| **EMR CPU Baseline** (pre-`wkv_gate` / pre-clamp fixes) | `1,044 / 1,311` | `79.63%` | `-15.34 pp` | — | [closure](dev/DSv4-accuracy-closure.md) |
| **EMR CPU Stage 1+2** (routed+shared SwiGLU clamps ON) | `1,246 / 1,311` | **95.04%** | `+0.07 pp` | `0` | [20261109.json](../plugin/validate/results/dsv4_latest_fullacc_20261109.json) |
| **EMR CPU Final `stage12_m12` (+M1/M2 BF16 AMX, `eager == 0`)** | **`1,254 / 1,311`** | **95.65%** | **`+0.68 pp`** | **`0`** | `job 437602` (8 shards, `3.72` EMR node-h) |

<details><summary>Archived shared socket-comparison charts (synced with README)</summary>

<!-- dsv4-comparison:start -->
![Baseline versus EMR optimized versus GNR, with run types labeled](https://bharat-kaul.github.io/sglang-cpu-opt/images/e3c816e025ddaf7a5b14a4cbc2fea5ddecab7ae4d6c0577f23006632fc3a04a2/docs/plots/dsv4_baseline_emr_gnr_20261112_v5.png)

![Measured short real-weight GNR versus EMR comparison](https://bharat-kaul.github.io/sglang-cpu-opt/images/fd6db7a74f41583540f571753e487748c3f5da02e69bb063fc3e18aebe3dae75/docs/plots/dsv4_socket_walltime_402060_402075.png)
<!-- dsv4-comparison:end -->

</details>
