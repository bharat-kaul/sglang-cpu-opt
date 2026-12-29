# DeepSeek-V4-Flash — End-to-End CPU Wall-Time & Accuracy (EMR & GNR-AP)

> **Direct 100%-reliable chart viewer (no GitHub raw/Camo proxy):** https://bharat-kaul.github.io/sglang-cpu-opt/dsv4.html  
> **Model & Precision:** `DeepSeek-V4-Flash` (284B total / 13B active, 43 layers; **Native MXFP4 W4A16** routed MoE + **FP8** MLA/shared + **BF16** AMX compute; ~200 GB resident fits 1 NUMA domain; zero `sglang/` fork, `eager == 0`)  
> **Companion Page:** [Standalone Kernel Performance](kernel-pilot-performance.md) · **Full Historical Log:** [archive](archive/verbose-pre-template/dsv4-e2e-wall-time.md)

---

## 1. End-to-End Measured vs. Roofline: EMR vs. GNR-AP (Real 43L Weights)

![DeepSeek-V4-Flash — End-to-End Throughput: EMR vs. GNR-AP](plots/dsv4_e2e_emr_vs_gnr_v2.png)

> [Open chart directly on Pages](https://bharat-kaul.github.io/sglang-cpu-opt/images/6d24bb1db5c5f96a435ba1212fa62e845ed70748054e4f73483509debaa76f4a/docs/plots/dsv4_e2e_emr_vs_gnr_v2.png)

| Platform & Config (`eager == 0` under `CK_STRICT=1`, `S=128` unless noted) | Prefill `B=32/rep` | Decode `B=32/rep` (TPOT) | Decode `B=64` / `B=96` | Decode `B=1` (`S=128 / S=1024`) | Jobs |
|---|---:|---:|---:|---:|---|
| **EMR `base` (`main`, 1-sock 32c)** | `146.7 tok/s` | `38.4 tok/s` (`834 ms`) | — | `4.91 / 4.76 tok/s` | `429141/42` |
| **EMR `stage12_m12` (1-sock 32c, +1-Region MoE + M1/M2 AMX)** | `214.6 tok/s` (`1.46×`) | `46.4 tok/s` (`690 ms`, `1.21×`) | — | `5.72 / 5.86 tok/s` (`1.24×` M1/M2) | `437586` |
| **EMR `stage12_tp2` (2-sock 64c, local DRAM)** | `212.0 tok/s` | `51.9 tok/s` (`1.35×`) | `73.0 tok/s` (`B=64`) | `5.76 / 5.60 tok/s` | `429141/42` |
| **GNR-AP `stage12` (1-SNC 32c)** | `154.4 tok/s` | `40.8 tok/s` (`785 ms`) | — | `4.52 / 4.80 tok/s` | `430918` |
| **GNR-AP `stage12_tp2` (2-SNC 64c)** | `181.4 tok/s` | `55.1 tok/s` (`581 ms`) | `63.5 tok/s` (`B=64`) | `5.06 / 4.12 tok/s` | `430918` |
| **GNR-AP `3×DP` (1-sock 96c, prior `1ac61ec`)** | `315.3 tok/s` | `63.0 tok/s` (`51%` roof) | — | — | `402075` |
| **GNR-AP `DP6-Attn + EP6-MoE` (`24t×6` / `32t×6`, 6 SNC-3, `/dev/shm`)** | **`863.7` (`431.8/sock`, `2.32×` EMR)** | **`295.1` (`147.5/sock`, `2.77×` EMR)** | **`193.5`** (`96.7/sock` @ `B=96`) | **`5.92 / 5.32 tok/s`** (`rep_ep`, `169 ms`) | `442778` |
| *Analytical 1-Socket Roofline (Central / Optimistic)* | *EMR `203` / GNR `321` (`473` opt.)* | *EMR `88` / GNR `125` (`180` opt.)* | — | — | [analytical](../plugin/validate/results/dsv4_socket_roofline_analytical.json) |

---

## 2. Gap Attribution & Recommendations

- **GNR SNC-3 scaling wall closed (`63.0 → 147.5 tok/s/sock`, `2.77×` EMR):** Sharding the 256 MXFP4 routed experts unevenly across all 6 SNC-3 domains (`43/43/43/43/42/42`, `~23 GB`/SNC) with zero-all-reduce `DP6` attention, lock-free POSIX `/dev/shm` collectives (`dsv4_shm_ep.cpp`), and right-sized `24t×6` decode (`+7–18%` faster than `32t×6` on 4-channel SNCs) pushes GNR-AP past the central analytical roofline (`125 tok/s/sock`) to **`82%` of the optimistic decode target (`180/sock`)** and **`91%` of the optimistic prefill target (`473/sock`)** (`eager == 0` across 18/18 rank provenance files).
- **Remaining optional stretch items (diminishing returns):** (1) incremental-sparse paged-MLA decode (`O(context·topk)`) for ultra-long contexts (`S ≥ 4K`), and (2) `CP6` / uneven-`TP6` only if single-user `B=1, S ≥ 4K` TTFT becomes a headline KPI.

---

## 3. Accuracy Sign-Off (Full Matched 1,311-Q GSM8K vs. `TP=4` GPU Oracle)

| Configuration (identical 1,311 post-shot GSM8K protocol) | Correct / 1,311 | Accuracy | Delta vs. GPU | Invalid | Provenance |
|---|---:|---:|---:|---:|---|
| **Matched GPU Oracle** (`TP=4`, fresh matched protocol) | `1,245 / 1,311` | **94.97%** | — | `0` | [20261109.json](../plugin/validate/results/dsv4_latest_fullacc_20261109.json) |
| **EMR CPU Baseline** (pre-`wkv_gate` / pre-clamp fixes) | `1,044 / 1,311` | `79.63%` | `-15.34 pp` | — | [closure](dev/DSv4-accuracy-closure.md) |
| **EMR CPU Stage 1+2** (routed+shared SwiGLU clamps ON) | `1,246 / 1,311` | **95.04%** | `+0.07 pp` | `0` | [20261109.json](../plugin/validate/results/dsv4_latest_fullacc_20261109.json) |
| **EMR CPU Final `stage12_m12` (+M1/M2 BF16 AMX, `eager == 0`)** | **`1,254 / 1,311`** | **95.65%** | **`+0.68 pp`** | **`0`** | `job 437602` (8 shards, `3.72` EMR node-h) |
