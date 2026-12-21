# GLM-5.3-Flash End-to-End CPU Performance on Intel Xeon EMR

**Companion to:** [GLM-5.3-Flash CPU kernel performance journey](./glm5-kernel-performance-journey.md)

Real 45-layer `GLM-5.3-Flash` checkpoint (34 KDA + 11 MLA, 42 MoE layers × 288 FP8 routed experts + shared expert, 3 dense layers, hidden size 4096), Intel Xeon Platinum 8592+ (EMR, DDR5-5600, dual-socket 128 cores, 503.5 GiB DRAM/socket), PyTorch `2.12.0+cpu`, native FP8 W8A8 block-128 path. All timings are full-model `forward_logits` + batch preparation + argmax (not HTTP serving throughput).

---

## Executive Summary

- **9.85× B1 decode and 17.60× B8 decode end-to-end speedup (D0 → D10, 3-node replicated):**
  - **B1 decode (GSM8K Q256):** `3,156.5 ms` (`0.32 tok/s`) → **`320.6 ms/token` (`3.12 tok/s`, 9.85×)** on TP2 dual-socket local DRAM (`32t/rank`, 64 cores total) with AVX-512 `mhc_v2` + all-C++ MLA decode (`kpool_decode_update_tp2` + `mla_decode_dense_tp2` + `mla_bmm_heads_tp2`, jobs `429483`–`429485`).
  - **B8 decode (`m8`, 8 concurrent requests):** `13,310.1 ms` (`0.60 agg tok/s`) → **`756.1 ms/step` (`10.58 agg tok/s`, 17.60×)**.
- **Full 1,319-question GSM8K signoff PASSED on D6 TP2 (`427958`–`427967`) + D9 parity verified:**
  - **D6 TP2 CPU:** **1,261 / 1,319 (95.60%)** (0 truncated, 8 invalid) — **+0.53 pp** vs. independent TP4 H200 GPU (**1,254 / 1,319 = 95.07%**) and **+0.68 pp** vs. original TP1 CPU (**1,252 / 1,319 = 94.92%**). Mean campaign decode speed **2.605 tok/s** across 69,741 generated tokens, cutting EMR cost **106.14 → 14.96 node-hours (7.10×, 1h 47m wall on 10 nodes)**.
  - **D9 TP2 (all-C++ MLA + `mhc_v2`):** Verified **16/16 exact GSM8K Q256 greedy tokens** across all 3 nodes and full-vocabulary FP32 logit **`cos = 0.996903`** vs. TP1 (`427918`). Full-set 1,319-Q GSM8K signoff on the final consolidated serving build is scheduled in the upcoming package-audit stage.

---

## 1. Progressive B1 Decode Optimization Journey (`D0 → D10`)

![GLM-5.3-Flash progressive B1 decode optimization journey on EMR (D0 to D9)](https://bharat-kaul.github.io/sglang-cpu-opt/images/c0c17821b390baac6aa229109c4c6423e9e8f6b0d73c0193b8d0fc783d60da03/docs/plots/glm5/e2e_progression_v7.png)

*Image-independent inline view:*

```text
B1 GSM8K Q256 Decode Progression (tok/s, higher is better)  |  2-socket BW roof = 25.30 tok/s
──────────────────────────────────────────────────────────────────────────────────────────────
D0  7-switch baseline (TP1, 16t-spin0)      0.32 tok/s  ███                  (3,157 ms,  1.00×)
D1  + Native C++ KDA decode (34L)           0.40 tok/s  ████                 (2,522 ms,  1.25×)
D2  + Composed block64_handoff MoE (42L)    0.70 tok/s  ███████              (1,429 ms,  2.21×)
D3  + All-layer mHC (45L) + spin3000 (16t)  0.76 tok/s  ████████             (1,308 ms,  2.41×)
D4  + Parallel-across-experts MoE (32t)     1.20 tok/s  ████████████         (  836 ms,  3.78×)
D5  + Fused KDA proj + 1t MLA (TP1, 32t)    1.59 tok/s  ████████████████     (  629 ms,  5.02×)
D6  + TP2 Dual-Socket Local DRAM (64c)      2.61 tok/s  ██████████████████████████ (383 ms, 8.24×) ← 95.60% GSM8K
D7  + Row-parallel AVX-512 mhc_v2 (45L)     2.82 tok/s  ████████████████████████████ (355 ms, 8.90×)
D8  + C++ AVX-512 MLA decode + packed idx   2.93 tok/s  █████████████████████████████ (341 ms, 9.25×)
D9  + C++ kpool ring + AVX-512 MLA BMM      3.12 tok/s  ███████████████████████████████ (321 ms, 9.85×)
```

| Stage | Optimization Added | B1 ms/token | B1 tok/s | vs. D0 | Estimator | Jobs |
|---|---|---:|---:|---:|---|---|
| **D0** | 7-switch baseline (`16t-spin0`, TP1) | 3,156.5 | 0.32 | 1.00× | 3-proc median | `425602`–`604` |
| **D1** | + Native C++ KDA decode (`_glm5_native_kda`, 34L) | 2,522.3 | 0.40 | 1.25× | 3-proc median | `425602`–`604` |
| **D2** | + Composed `block64_handoff` MoE (42L) + `block64` dense/MLA | 1,428.6 | 0.70 | 2.21× | 3-proc median | `425602`–`604` |
| **D3** | + All-layer native mHC (45L) + `GOMP_SPINCOUNT=3000` (`16t`) | 1,308.2 | 0.76 | 2.41× | 3-proc median | `425664`–`666` |
| **D4** | + Parallel-across-experts MoE (`glm5_parexp`, `32t`) | 836.0 | 1.20 | 3.78× | 1-proc (2 trials) | `427844` |
| **D5** | + Fused KDA BF16 proj + 1t MLA `indexer`/`attn_mqa` (`32t`) | 628.8 | 1.59 | 5.02× | 1-proc (2 trials) | `427848` |
| **D6** | + TP2 Dual-Socket Local DRAM (`32t/rank`, 64c, `/dev/shm` AR) | 383.0 | 2.61 | 8.24× | 3-proc median | `427915`–`917` |
| **D7** | + Row-parallel zero-ATen AVX-512 `mhc_v2` (45L) | 354.6 | 2.82 | 8.90× | 3-proc median | `428683`–`685` |
| **D8** | + C++ AVX-512 `mla_decode_dense_tp2` + packed indexer proj | 341.2 | 2.93 | 9.25× | 3-proc median | `429038`–`040` |
| **D9** | **+ C++ `kpool_decode_update_tp2` + AVX-512 `mla_bmm_heads_tp2`** | **320.6** | **3.12** | **9.85×** | **3-proc median** | `429483`–`485` |

[B1 ladder CSV](plots/glm5/e2e_b1_ladder.csv) · [Chart generator](../plugin/validate/plot_glm5_e2e.py)

---

## 2. B8 Decode Progression (`17.60×`) & Real 1,319-Q GSM8K Campaign Cost

![GLM-5.3-Flash B8 decode progression and full 1,319-question GSM8K campaign cost](https://bharat-kaul.github.io/sglang-cpu-opt/images/64683f4d0d224b5f70a1a88683efb893c216364695705ec29b5856244c23091b/docs/plots/glm5/e2e_speedups_v7.png)

```text
B8 Decode Progression (m8, agg tok/s, higher is better)  |  2-socket BW roof = 69.80 agg tok/s
───────────────────────────────────────────────────────────────────────────────────────────────
D0  7-switch baseline (TP1, 16t-spin0)      0.60 tok/s  ███                     (13,310 ms,  1.00×)
D2  + Native KDA + block64_handoff MoE      1.50 tok/s  ███████                 ( 5,322 ms,  2.50×)
D3  + All-layer mHC + spin3000 (16t)        1.63 tok/s  ████████                ( 4,916 ms,  2.71×)
D4  + Parallel-across-experts MoE (32t)     3.23 tok/s  ████████████████        ( 2,475 ms,  5.38×)
D5  + 1t MLA indexer/attn_mqa (TP1, 32t)    3.54 tok/s  ██████████████████      ( 2,263 ms,  5.88×)
D6  + TP2 Dual-Socket Local DRAM (64c)      8.36 tok/s  ██████████████████████████████████████████ (957 ms, 13.91×)
D7  + Row-parallel AVX-512 mhc_v2 (45L)     9.73 tok/s  █████████████████████████████████████████████████ (823 ms, 16.18×)
D8  + C++ AVX-512 MLA decode + packed idx  10.17 tok/s  ███████████████████████████████████████████████████ (787 ms, 16.91×)
D9  + C++ kpool ring + AVX-512 MLA BMM     10.58 tok/s  █████████████████████████████████████████████████████ (756 ms, 17.60×)
```

[B8 ladder CSV](plots/glm5/e2e_b8_ladder.csv) · [GSM8K signoff CSV](plots/glm5/e2e_gsm8k_signoff.csv)

---

## 3. Full 1,319-Question GSM8K Task Accuracy Signoff (D6 TP2 vs. H200 GPU vs. TP1)

Frozen brief-working greedy protocol (max 192 new tokens, 512 context, EOS-gated `Final: <integer>` parser) across all 1,319 test questions:

| System | Correct / 1,319 | Accuracy | Non-Valid / Truncated | Mean Decode Speed | Campaign Compute Cost | Jobs |
|---|---:|---:|---:|---:|---:|---|
| Independent GPU Oracle (TP4 H200) | 1,254 / 1,319 | **95.07%** | 5 / 1 | — | 20.57 H200 dev-h | `gsm-full-paired-v1` |
| CPU TP1 Baseline (`16t-spin0`) | 1,252 / 1,319 | **94.92%** | 5 / 1 | 0.319 tok/s | 106.14 EMR node-h | `gsm-full-paired-v1` |
| **CPU TP2 (`D6`, `32t/sock`)** | **1,261 / 1,319** | **95.60%** | **8 / 0** | **2.605 tok/s** (`383.9 ms`) | **14.96 EMR node-h** (`1h 47m` wall) | `427958`–`427967` |

- **Paired breakdown vs. H200 GPU:** 1,241 both correct, 20 TP2-only correct, 13 GPU-only correct, 45 both wrong (**+0.53 pp**).
- **D9 (all-C++ MLA + `mhc_v2`) parity check (`429483`–`429485`):** **16/16 exact GSM8K Q256 greedy tokens** on all 3 nodes; full-vocab FP32 logit **`cos = 0.996903`** vs. TP1 (`427918`).

---

## 4. Exclusive Attribution (`D0 → D3 → D9`), TP2 Scaling & End-to-End Roofline

![GLM-5.3-Flash B1 attribution across milestones and TP2 thread scaling](https://bharat-kaul.github.io/sglang-cpu-opt/images/0b8bbab57ba2925aa5e3a4e326558eeb8901a6450ccb38dfeaf90fea9f0d58c3/docs/plots/glm5/e2e_attribution_v7.png)

### Model-Level Analytical Weight-Streaming Roofline (EMR Calibrated Triad)
Using exact active weight + KDA state bytes (**22.69 GB/step B1**, **65.81 GB/step B8**) and calibrated EMR triad bandwidth (**287.1 GB/s per 64-core socket**, job `403523`; **~574.2 GB/s ideal 2-socket**):

| Workload | D0 Baseline | D9 Final (TP2 `32t/sock`) | 1-Sock BW Roof | 2-Sock BW Roof | D9 % of 2-Sock Roof |
|---|---:|---:|---:|---:|---:|
| **B1 decode** (22.69 GB) | 0.32 tok/s | **3.12 tok/s** (320.6 ms) | 12.65 tok/s (79 ms) | 25.30 tok/s (40 ms) | **12.3%** (up from 1.2%) |
| **B8 decode** (65.81 GB) | 0.60 agg tok/s | **10.58 agg tok/s** (756.1 ms) | 34.90 tok/s (229 ms) | 69.80 tok/s (115 ms) | **15.2%** (up from 0.85%) |

[Attribution CSV](plots/glm5/e2e_attribution.csv) · [TP2 scaling CSV](plots/glm5/e2e_tp2_scaling.csv)

---

## Data and Reproduction

- **Committed CSVs:** [e2e_b1_ladder.csv](plots/glm5/e2e_b1_ladder.csv), [e2e_b8_ladder.csv](plots/glm5/e2e_b8_ladder.csv), [e2e_attribution.csv](plots/glm5/e2e_attribution.csv), [e2e_tp2_scaling.csv](plots/glm5/e2e_tp2_scaling.csv), [e2e_gsm8k_signoff.csv](plots/glm5/e2e_gsm8k_signoff.csv)
- **Regenerate charts from committed CSVs:** `python3 -B plugin/validate/plot_glm5_e2e.py`
- **Re-export from EMR campaign artifacts:** `python3 -B plugin/validate/plot_glm5_e2e.py /data/nfs_home/bkaul/glm5-campaign-20261115/reference-probes`

### Consolidated Final Package Signoff (D10, `eager == 0` strict provenance)

- **Unified plugin package (`main` `1e96229`, zero `sglang/` fork):** Single self-contained C++ library (`plugin/kernels/glm5/`, `3,477` AVX-512 `%zmm` instructions) + single default-ON launcher (`plugin/validate/launch_glm5_cpu.sh`) + strict provenance gate (`INTEL_CPU_GLM5_CK_STRICT=1`, `prov_gaps = 0` across all 18 hot ops).
- **3-node replicated EMR medians (`429645`–`429647`):** B8 decode **`743.8 ms/step`** (**`10.76 agg tok/s`**, **`17.89×`** vs. D0, beating D9 on 3/3 nodes); B1 decode **`321.8 ms/token`** (**`3.11 tok/s`**, **`9.81×`** vs. D0, **16/16 exact GSM8K Q256 tokens**); B1 chunked prefill `8,039.5 ms` (`1.023×` vs. D9); B8 prefill `1,043.4 ms` (`1.009×` vs. D9).
- **`perf` top-symbol/barrier attribution (`429648`):** Top forward compute symbols are `moe_parexp_tp2` (`5.06% + 2.84%`) and `sgl_kernel::tinygemm_kernel<BFloat16>` (`0.64%`); total `libgomp` barrier wait is `5.0%` (`gomp_team_barrier_wait_end` `2.70%` + `gomp_barrier_wait_end` `2.30%`).
- **Full 1,319-question GSM8K signoff on the exact final D10 binary (`429650_[0-13]`, `glm5_cpu_ops_5d8b8690657928fc.so`):** **`1,254 / 1,319 (95.07%)`** — exact match to the H200 GPU oracle (`1,254 / 1,319 = 95.07%`, `0.00 pp` delta; `1,313` valid, `3` invalid, `3` truncated), averaging **`3.018 tok/s`** across `71,061` generated tokens in **`10.03` EMR node-hours** (**10.58× lower** compute than TP1's `106.14` node-h).

### Granite Rapids (GNR) SNC-3 Performance Measurement vs. EMR (`pcl-gnrap01`, Job `431102`)

We ran the exact final D10 consolidated binary (`eager == 0`, `prov_gaps = 0`) on dual-socket Granite Rapids (`pcl-gnrap01`: 2 sockets × 128 cores = 256 physical cores, **6 SNC-3 NUMA domains** of 42–43 physical cores and `251 GiB` usable RAM each, `226.3 GB/s` local BW/SNC domain from uPP calibration). Every GNR arm reproduced the **exact 16/16 GSM8K Q256 greedy tokens** identical to EMR (`[80275, 550, 25, ..., 2010]`).

| GNR Arm (`job 431102`) | Placement (physical cores only) | Cores | B1 Decode (ms / tok/s) | B8 Decode (ms / agg tok/s) | B1 Prefill (ms) | B8 Prefill (ms) | B1 / B8 vs. EMR D10 |
|---|---|---:|---:|---:|---:|---:|---:|
| **EMR D10 baseline (3-node median)** | `-N0 -m0` \| `-N1 -m1` (8 ch/sock, `287.1 GB/s`) | 64c | **321.8 ms** (3.11) | **743.8 ms** (10.76) | **8,039.5 ms** | **1,043.4 ms** | 1.00× / 1.00× |
| **GNR `snc01_t32` (best GNR)** | `0-31 --preferred=0` \| `42-73 --preferred=1` (same-socket 2-SNC) | 64c | **469.3 ms** (2.13) | **969.7 ms** (8.25) | 10,362.3 ms | 1,288.6 ms | 0.69× / 0.77× |
| **GNR `snc01_t42`** | `0-41 --preferred=0` \| `42-83 --preferred=1` (same-socket 2-SNC) | 84c | 609.1 ms (1.64) | 1,215.9 ms (6.58) | 14,038.3 ms | 2,361.2 ms | 0.53× / 0.61× |
| **GNR `sock_t64`** | `0-63 --interleave=0,1,2` \| `128-191 --interleave=3,4,5` (6-SNC) | 128c | 1,786.5 ms (0.56) | 3,978.1 ms (2.01) | 22,108.6 ms | 4,514.0 ms | 0.18× / 0.19× |
| **GNR `sock_t96`** | `0-95 --interleave=0,1,2` \| `128-223 --interleave=3,4,5` (6-SNC) | 192c | 3,044.8 ms (0.33) | 6,349.8 ms (1.26) | 31,048.9 ms | 6,919.0 ms | 0.11× / 0.12× |

**Why GNR SNC-3 TP2 trails EMR (`0.69×` B1 / `0.77×` B8) despite higher whole-socket GNR bandwidth (component-verified):**
1. **Per-component B8 breakdown (`snc01_t32` vs. EMR D10, both 64 physical cores):** GNR actually **beats EMR** on **KDA** (`156.9 vs. 170.8 ms`, **1.09× faster**), **MLA** (`98.2 vs. 103.5 ms`, **1.05× faster**), and **all-reduce** (`1.55 vs. 4.56 ms`, **2.94× faster**; B1 `0.30 ms`), and matches EMR on **mHC** (`81.0 vs. 81.2 ms`) and **Dense MLP + head** (`19.5 vs. 19.3 ms`). The **entire regression is isolated to MoE** (`615.7 vs. 364.9 ms`, `1.69×` slower at B8; `192.3 vs. 104.8 ms`, `1.84×` slower at B1).
2. **SNC-3 capacity & channel-count limitation on TP2:** Under SNC-3, each NUMA domain exposes only **4 DDR5 channels (`226.3 GB/s`)** — 21% less local bandwidth than one 8-channel EMR socket (`287.1 GB/s`) — and **`251 GiB`** usable RAM, whereas a TP2 rank of GLM-5.3-Flash needs `~250 GiB` resident (peaking `>260 GiB` during weight packing), spilling MoE expert weights across SNC boundaries.
3. **Cross-SNC OpenMP barrier collapse at `64t`/`96t`:** Spreading OpenMP threads across 3 SNC domains (`sock_t64`/`sock_t96`) with `GOMP_SPINCOUNT=3000` inflates `KDA` `10.8×` (`156.9 → 1,692 ms`) and `MLA` `6.6×` (`98.2 → 643.7 ms`).
4. **Architectural requirement to unlock GNR's 2× socket bandwidth for GLM-5.3-Flash:** Either run **TP6/TP4 (1 rank per SNC domain, `<125 GiB`/rank)**, disable SNC-3 in BIOS (quad/flat 12-channel socket mode for TP2), or combine **1-SNC compute pinning (`0-31` / `128-159`) with 3-SNC socket-local memory interleaving (`--interleave=0,1,2` / `--interleave=3,4,5`)**.

#### GNR TP4 Optimization (Strict 1-Rank-per-SNC Across SNC `0, 1, 3, 4` — Jobs `431474`, `431483`, `431485`)

Without changing BIOS, generalizing `/dev/shm` collectives to **TP4** (1 rank per SNC domain: `~125 GiB`/rank, strict `--membind`, `905.2 GB/s` aggregate local SNC DRAM BW, zero spillover, zero cross-SNC OpenMP barriers; `main` `ef060bc`) cut GNR B1 decode by **1.38×** (`469.3 → 339.0 ms`) and B8 decode by **1.23×** (`969.7 → 786.8 ms`), with **16/16 exact GSM8K Q256 tokens** and `eager == 0` across every arm:

| GNR TP4 Arm | Job | Wait / Spin | Cores | B1 Decode (ms / tok/s) | B8 Decode (ms / agg tok/s) | B1 Prefill (ms) | B8 Prefill (ms) | B1 / B8 vs. EMR D10 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **EMR D10 (3-node med)** | `429645–47` | PASSIVE / 3000 | 64c (TP2) | **321.8 ms** (3.11) | **743.8 ms** (10.76) | 8,039.5 ms | **1,043.4 ms** | 1.00× / 1.00× |
| **GNR `tp4_t16_s3000` (best B1)** | `431485` | PASSIVE / 3000 | 64c (16t×4) | **339.0 ms** (2.95) | 794.3 ms (10.07) | **7,979.2 ms** | 1,129.7 ms | **0.95× / 0.94×** |
| **GNR `tp4_t24_s0` (best B8)** | `431485` | PASSIVE / 0 | 96c (24t×4) | 397.4 ms (2.52) | **786.8 ms** (10.17) | 9,621.1 ms | 1,166.0 ms | 0.81× / **0.95×** |
| **GNR `tp4_t16_act` (best prefill)** | `431483` | ACTIVE / 300k | 64c (16t×4) | 708.1 ms (1.41) | 1,194.6 ms (6.70) | **5,095.9 ms** (**1.58×**) | 1,242.0 ms | 0.45× / 0.62× |
| **GNR `tp4_t24_s3000`** | `431474` | PASSIVE / 3000 | 96c (24t×4) | 425.2 ms (2.35) | 908.4 ms (8.81) | 9,492.9 ms | 1,404.9 ms | 0.76× / 0.82× |
| **GNR `tp2_hyb_t32_s3000` (rejected)** | `431485` | PASSIVE / 3000 | 64c (TP2 3-SNC interleave) | 625.0 ms (1.60) | 1,236.3 ms (6.47) | 12,126.4 ms | 1,705.1 ms | 0.51× / 0.60× |

- **Per-component wins on GNR TP4 vs. EMR D10 (`tp4_t16_s3000`):** GNR decisively beats EMR on **B1 KDA** (`82.9 vs. 122.5 ms`, **1.48× faster**), **B8 KDA** (`116.6 vs. 170.8 ms`, **1.46× faster**), **B1 MLA** (`59.1 vs. 67.4 ms`, **1.14× faster**), **B8 MLA** (`86.1 vs. 103.5 ms`, **1.20× faster**), and **B1 prefill** (`7,979 ms` PASSIVE = **1.01×**, `5,096 ms` ACTIVE = **1.58× faster**).
- **Live frequency verification (`431515`/`431516`):** Despite the Slurm `notrb` node tag, live `cpufreq` sampling during active decode confirmed `no_turbo=0` on both nodes (`3,205 MHz` GNR `16t×4` / `2,969 MHz` GNR `24t×4` vs. `2,123 MHz` EMR `32t×2`). The low-batch MoE gap is therefore **not** frequency — it is strictly TP4's 4-rank synchronization + replicated 288-expert router/`quant(x)` overhead + per-SNC `libgomp` barrier scaling above 16–24 threads.
- **Negative result:** Hybrid TP2 (`tp2_hyb_t32_s3000`, 1-SNC compute + 3-SNC memory interleave) regressed to `625.0 / 1,236.3 ms`, confirming strict 1-rank-per-SNC TP4 (`--membind`) is the right software-only SNC-3 architecture on GNR.

#### Matched E2E Decode Batch Sweep: `B = 1..64` on EMR (TP2) vs. GNR (TP4 4-SNC) — Jobs `431515`, `431516`, `431523`

Matched real-weight 45-layer decode sweep (`glm5_bsweep_runner.py`, `eager == 0`, `prov_gaps = 0` at every batch size):

| Batch | EMR D10 TP2 (`32t×2=64c`) | GNR TP4 `16t×4` (`64c`, `s=3000`) | GNR TP4 `24t×4` (`96c`, `s=0`) | GNR TP4 `32t×4` (`128c`, `s=0`) | GNR TP4 `40t×4` (`160c`, `s=0`) | Best GNR agg tok/s | Best GNR / EMR |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | `305.0 ms` (3.28 tok/s) | **`335.3 ms`** | `376.9 ms` | `525.8 ms` | `853.0 ms` | `2.98` (`16t`) | `0.91×` |
| **2** | `302.0 ms` (6.62 agg) | **`443.3 ms`** | `510.9 ms` | `822.6 ms` | `1,544.6 ms` | `4.51` (`16t`) | `0.68×` |
| **4** | `524.0 ms` (7.63 agg) | **`603.0 ms`** | `617.4 ms` | `873.9 ms` | `1,522.5 ms` | `6.63` (`16t`) | `0.87×` |
| **8** | `735.7 ms` (10.88 agg) | **`791.5 ms`** | `797.2 ms` | `1,064.5 ms` | `2,011.8 ms` | `10.11` (`16t`) | `0.93×` |
| **16** | `965.3 ms` (16.57 agg) | `1,129.0 ms` | **`1,065.4 ms`** | `1,081.0 ms` | `1,858.0 ms` | `15.02` (`24t`) | `0.91×` |
| **32** | `1,340.6 ms` (23.87 agg) | `1,594.0 ms` | **`1,431.2 ms`** | `1,470.5 ms` | `1,939.8 ms` | `22.36` (`24t`) | `0.94×` |
| **64** | `1,961.6 ms` (32.63 agg) | `2,138.3 ms` | **`1,852.4 ms`** | `1,878.5 ms` | `2,265.1 ms` | **`34.55`** (`24t`) | **`1.06×`** |

- **Why GNR trails EMR at `B=1..32` and overtakes at `B=64` (empirically proved via `431517`–`431523`):**
  1. **Every non-MoE component on GNR beats EMR across the entire sweep:** KDA is **`1.37–1.42×` faster** (`16t×4`), MLA is **`1.11–1.44×` faster**, and Dense MLP / head are **`1.06–1.51×` faster**.
  2. **The entire deficit is inside `moe_parexp_tp2`:** Per 16 threads, `fp8_mm_block64` has identical latency on EMR and GNR (`0.348 vs. 0.353 ms`, jobs `431521`/`431522`). Thus `16t×4` (64c) on GNR has the exact same 64 total cores doing the same total MoE work as EMR `32t×2` (64c), while paying `2×` more replicated 288-expert router + `quant(x)` + 4-rank cross-socket `/dev/shm` synchronization.
  3. **Op-specific thread-pool conflict:** At `32t×4` (`128c`), GNR MoE overtakes EMR at `B=64` (`1,123.2 vs. 1,271.3 ms`, **`1.13×`**), but raising the global thread count to `32t`/`40t` inflates KDA (`220 → 396 ms`) and MLA (`161 → 237 ms`) via `libgomp` barrier overhead on small 16-head ops. Scoping KDA/MLA to `16t` while running MoE at `32t` would project `~1,271 ms` (`1.06×` EMR) at `B=32` and `~1,652 ms` (`1.19×` EMR) at `B=64`.

#### Batch-Adaptive MoE Threading + AVX-512 `dpbf16` Small-M Fast Path (`main` `a43062d`, Jobs `431526` EMR / `431527` GNR)

Fixing the two root causes identified by `431517`–`431523` — (1) making `quantize_fp8` serial for `n_groups ≤ 256` (`M ≤ 8`, 100% bit-exact, eliminating `~500 µs` OpenMP fork-join across 78 calls/step), (2) adding an AVX-512 `_mm512_dpbf16_ps` `rows ≤ 4` fast path inside `moe_parexp_tp2` (bit-exact at `B=1`, `cos = 1.00000` at `B=2..8`, removing AMX tile underfill), and (3) enabling op-/batch-adaptive MoE threading (`GLM_MOE_ADAPTIVE=1`: `16t` KDA/MLA + `16t/24t/32t` MoE on GNR TP4) — delivered **1.05–1.21×** additional speedup on EMR and pushed **GNR TP4 decisively ahead of EMR**:

| Batch | EMR D10 Old (`431515`) | EMR D10 New (`431526`) | EMR Gain | GNR TP4 Adaptive (`431527`, `s=3000`) | GNR agg tok/s | GNR / EMR New | GNR / EMR Old |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | `305.0 ms` | **`264.4 ms`** (3.78 tok/s) | `1.15×` | **`243.8 ms`** | **`4.10`** | **`1.08×`** | **`1.25×`** |
| **2** | `302.0 ms` | **`249.1 ms`** (8.03 agg) | `1.21×` | `360.0 ms` | `5.56` | `0.69×` | `0.84×` |
| **4** | `524.0 ms` | `457.0 ms` (8.75 agg) | `1.15×` | **`444.9 ms`** | **`8.99`** | **`1.03×`** | **`1.18×`** |
| **8** | `735.7 ms` | **`653.1 ms`** (12.25 agg) | `1.13×` | `676.7 ms` | `11.82` | `0.97×` | **`1.09×`** |
| **16** | `965.3 ms` | `907.2 ms` (17.64 agg) | `1.06×` | **`812.9 ms`** | **`19.68`** | **`1.12×`** | **`1.19×`** |
| **32** | `1,340.6 ms` | `1,256.7 ms` (25.46 agg) | `1.07×` | **`1,078.0 ms`** | **`29.68`** | **`1.17×`** | **`1.24×`** |
| **64** | `1,961.6 ms` | `1,859.5 ms` (34.42 agg) | `1.05×` | **`1,440.0 ms`** | **`44.44`** | **`1.29×`** | **`1.36×`** |

### Certified Group-128 W8A8 INT8 (`95.45%` Full GSM8K) & Lossless BF16 `DP6-Attn + EP6-MoE` on EMR vs. GNR

![GLM-5.3-Flash EMR vs. GNR B=1..64 decode throughput and certified 1,319-Q GSM8K signoff](https://bharat-kaul.github.io/sglang-cpu-opt/images/92c61edeb833eb2eb085405eeb4e8b1c3d1922f306d9ab44d4d82a69275cfe0c/docs/plots/glm5/e2e_emr_vs_gnr_bsweep_v1.png)


To eliminate FP8's software `decode_vec` bottleneck on both EMR and GNR without any BIOS change, we evaluated two complementary native-AMX paths on the exact same 45-layer checkpoint:
1. **Opt-in Group-128 W8A8 AMX-INT8 MoE (`moe_parexp_int8_g128`, `main` `4792641`, `1×128` activation & weight scales, zero software `decode_vec`, `TDPBSSD`):**
   - **Full 1,319-question GSM8K signoff (`433689_[0-13]`, exact unified binary `glm5_cpu_ops_8c829374c8f152d8.so`, `eager == 0`):** **`1,259 / 1,319 (95.45%)`** — **`+0.38 pp` above the H200 GPU FP8 oracle (`95.07%`)** and **`+0.38 pp` above D10c FP8 (`95.07%`)** (`1,313` valid, `4` invalid, `2` truncated; **`3.126 tok/s`** mean decode across `72,041` tokens in **`9.53` EMR node-hours**, **`11.14×` lower** than TP1).
2. **Lossless AMX-BF16 `TP=1 (DP6-Attn) + EP6-MoE` (`job 433380`, all 6 GNR SNC-3 domains / all 24 DDR5 channels = `1,358 GB/s`, `~110 GiB`/SNC, zero attention all-reduce, 100% lossless vs. FP8, `16/16` exact Q256 tokens):**
   - Unlocks **`1.72–1.91×`** GNR-over-EMR BF16 (**`1.57–1.92×`** over EMR FP8) at `B = 8..64`, reaching **`66.23 aggregate tok/s` at `B = 64`** (`MoE 2.21×`, `MLA 2.08×`).

| Batch | EMR FP8 TP2 (`431526`) | EMR BF16 TP2 (`433339`) | **EMR INT8-G128 TP2 (`433690`)** | **GNR INT8-G128 TP4 (`433691`)** | **GNR BF16 `DP6+EP6` (`433380`, `24t×6`)** | Best GNR / EMR FP8 |
|---:|---:|---:|---:|---:|---:|---:|
| **B=1** | `264.4 ms` (3.78) | `345.9 ms` (2.89) | `291.4 ms` (3.43) | **`218.5 ms` (`4.58 tok/s`)** | `295.6 ms` (3.38) | **`1.21×`** (`14.45×` vs D0) |
| **B=2** | **`249.1 ms`** (8.03) | — | `257.2 ms` (7.78) | `265.2 ms` (7.54) | — | `0.94×` |
| **B=4** | `457.0 ms` (8.75) | — | `441.2 ms` (9.07) | **`397.3 ms` (`10.07 agg`)** | — | **`1.15×`** |
| **B=8** | `653.1 ms` (12.25) | `777.9 ms` (10.28) | `618.5 ms` (12.94) | `507.1 ms` (15.78) | **`408.0 ms` (`19.61 agg`)** | **`1.60×`** (`1.91×` vs EMR BF16) |
| **B=16** | `907.2 ms` (17.64) | — | **`750.4 ms` (`21.32 agg`)** | `787.7 ms` (20.31) | — | `1.15×` |
| **B=32** | `1,256.7 ms` (25.46) | `1,370.1 ms` (23.36) | `980.4 ms` (`32.64 agg`, `1.28×`) | `1,062.6 ms` (30.11) | **`798.7 ms` (`40.07 agg`)** | **`1.57×`** (`1.72×` vs EMR BF16) |
| **B=64** | `1,859.5 ms` (34.42) | `1,782.6 ms` (35.90) | `1,220.1 ms` (`52.45 agg`, `1.52×`) | `1,361.6 ms` (47.00) | **`966.4 ms` (`66.23 agg`)** | **`1.92×`** (`1.84×` vs EMR BF16) |
