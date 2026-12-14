# GLM-5.3-Flash End-to-End CPU Performance on Intel Xeon EMR

**Companion to:** [GLM-5.3-Flash CPU kernel performance journey](./glm5-kernel-performance-journey.md)

Real 45-layer `GLM-5.3-Flash` checkpoint (34 KDA + 11 MLA, 42 MoE layers × 288 FP8 routed experts + shared expert, 3 dense layers, hidden size 4096), TP1, Intel Xeon Platinum 8592+ (EMR, DDR5-5600), interleaved memory across 2 sockets, PyTorch `2.12.0+cpu`, native FP8 W8A8 block-128 activation/weight path. All timings are full-model `forward_logits` + batch preparation + logits finite check/argmax (not HTTP serving throughput).

---

## Executive Summary

- **Accuracy validated on the full 1,319-question GSM8K test set:** CPU scored **1,252/1,319 (94.92%)** versus **1,254/1,319 (95.07%)** on an independent TP4 H200 GPU mathematical reference (**−0.15 percentage points**; symmetric disagreements: 19 CPU-only correct, 21 GPU-only correct; 5 invalid and 1 truncated on each side).
- **End-to-end speedups of 2.07×–2.86× across all five real-weight workloads (3-node replicated):** Wiring the already-built Phase-1 native kernels (`glm5_kda_decode.so`, composed `block64_handoff.so` MoE/FFN, `block64` FP8 linear, and all-layer native `glm5_handoff` mHC pre/post) with `GOMP_SPINCOUNT=3000` at 16 spread workers reduced:
  - **B1 prefill (`fresh8`, 8 tokens):** 13,590.9 → **4,758.5 ms** (**2.86×** vs. all-off; **2.144×** paired vs. 7-switch)
  - **B1 decode (`fresh8`):** 3,021.8 → **1,203.3 ms/token** (**2.51×** vs. all-off; **2.439×** paired vs. 7-switch)
  - **B1 decode (GSM8K Q256, 79-tok prompt):** 3,156.5 → **1,308.2 ms/token** (**2.41×** vs. 7-switch spin=0; **2.338×** paired @ spin=3000)
  - **B8 prefill (`m8`, 8 × 1 tok):** 16,528.7 → **7,998.5 ms** (**2.07×** vs. all-off; **1.965×** paired vs. 7-switch)
  - **B8 decode (`m8`, 8 reqs):** 13,308.1 → **4,915.9 ms/step** (**2.71×** vs. all-off; **2.580×** paired vs. 7-switch; **1.63 agg tok/s**)
- **Bit-identical numerical preservation:** Every optimized arm matched the unmodified baseline full-vocabulary logits (`[B, 154880]` FP32) with exact SHA-256 identity (`max_abs_diff = 0.00e+00`) across all three independent EMR nodes.

![GLM-5.3-Flash CPU end-to-end throughput — baseline vs. optimized (EMR)](https://bharat-kaul.github.io/sglang-cpu-opt/images/017efe01b0321da6678f87d7cb46043b5f3620c1ada6d88e8eb536f49af79f6f/docs/plots/glm5/e2e_speedups_v3.png)

*Image-independent inline view (renders directly on `github.com` even when `raw.githubusercontent.com` is blocked):*

```text
GLM-5.3-Flash End-to-End Throughput (EMR, 16t, 3-node replicated) — higher tok/s is better
────────────────────────────────────────────────────────────────────────────────────────────
B1 Prefill (fresh8, 8 tok)   Base 0.59  ████████████
                             Opt  1.68  ██████████████████████████████████  (2.86×)

B8 Prefill (m8, 8×1 tok)     Base 0.48  ██████████
                             Opt  1.00  ████████████████████                (2.07×)

B1 Decode (fresh8)           Base 0.33  ███████
                             Opt  0.83  █████████████████                   (2.51×)

B1 Decode (GSM8K Q256)       Base 0.32  ██████
                             Opt  0.76  ███████████████                     (2.41×)

B8 Decode (m8, 8 reqs agg)   Base 0.60  ████████████
                             Opt  1.63  █████████████████████████████████   (2.71×)
```

[Workload CSV](plots/glm5/e2e_workloads.csv) · [B1 ladder CSV](plots/glm5/e2e_b1_ladder.csv) · [Chart generator](../plugin/validate/plot_glm5_e2e.py)

---

## 1. Replicated Full-Model Results (3 EMR Nodes)

Each confirmation cell is the median of three independent exclusive EMR DDR5-5600 processes (`425664` on `pcl-sprh01`, `425665` on `pcl-sprh03`, `425666` on `pcl-sprh05`), each running paired interleaved `ABBA`/`BAAB` trials comparing `base` (7-switch `integration-ladder-411899`) vs. `opt` (fully wired Phase-1 native stack + all-layer mHC) at 16 spread workers and `GOMP_SPINCOUNT=3000`. All-off baselines come from 3-node jobs `411713`, `411897`, `411899` at `16t-spin0`.

| Workload | All-Off @16t-spin0 (ms) | 7-Switch @16t-spin0 (ms) | 7-Switch @16t-spin3000 (ms) | Wired Native + mHC @16t-spin3000 (ms, 3-proc range) | Paired Speedup @spin3000 (range) | Total Speedup vs. Anchor |
|---|---:|---:|---:|---:|---:|---:|
| B1 prefill (`fresh8`, 8 tok) | 13,590.9 | 11,879.3 | 10,243.1 | **4,758.5** (4,725.0–4,794.1) | **2.144×** (2.141–2.168×) | **2.86×** |
| B1 decode (`fresh8`, 1 tok) | 3,021.8 | 3,019.9 | 2,935.6 | **1,203.3** (1,198.1–1,207.3) | **2.439×** (2.439–2.440×) | **2.51×** |
| B1 decode (GSM8K Q256, 79-tok prompt) | — | 3,156.5 | 3,044.6 | **1,308.2** (1,297.4–1,311.9) | **2.338×** (2.321–2.344×) | **2.41×** |
| B8 prefill (`m8`, 8 × 1 tok) | 16,528.7 | 16,480.5 | 15,719.5 | **7,998.5** (7,882.8–8,000.3) | **1.965×** (1.964–1.994×) | **2.07×** |
| B8 decode (`m8`, 8 reqs) | 13,308.1 | 13,301.7 | 12,630.9 | **4,915.9** (4,874.2–4,928.3) | **2.580×** (2.562–2.591×) | **2.71×** |

---

## 2. Why the Earlier 7-Switch Integration Was Flat on Decode (Incremental B1 Ladder)

![Decode (B1 GSM8K Q256) wall-time progression on EMR](https://bharat-kaul.github.io/sglang-cpu-opt/images/546d2242697ac4763928ed2144fff4e91cbee6498333317c98e8073eb00a87c0/docs/plots/glm5/e2e_progression_v3.png)

```text
B1 GSM8K Q256 Decode Progression (tok/s, higher is better)  |  16-core read-only weight scan = 2.07 tok/s
─────────────────────────────────────────────────────────────────────────────────────────────────────────
D0  7-switch baseline (16t, spin=0)   0.32 tok/s  ██████               (3,157 ms, 1.00×)
D1  + Native KDA decode (34L)         0.40 tok/s  ████████             (2,522 ms, 1.25×)
D2  + Composed block64_handoff MoE    0.70 tok/s  ██████████████       (1,429 ms, 2.21×)
D3  + All-layer mHC + spin3000 (16t)  0.76 tok/s  ███████████████      (1,308 ms, 2.41×)  ← confirmed 3-node
D4  + Parallel MoE + TP2 (next)       ~1.2–1.6    ░░░░░░░░░░░░░░░░░░░░ (target ~600–850 ms)
```

The initial 7-switch integration (`integration-ladder-411899`) improved `fresh8` prefill by **1.142×** but left B1 decode at **1.001×**. End-to-end critical-path attribution (`decode-critical-v1`) and code inspection revealed that the 7 follow-up switches had been wired onto the unoptimized reference base (`406015`) **without carrying over the Phase-1 native decode base layer**:
1. All 34 KDA layers were falling back to pure-PyTorch `kda_decode_reference` because `_glm5_native_kda` was never attached.
2. All 42 MoE layers were running a Python `for expert in torch.unique(topk_ids)` loop calling eager `glm_silu_and_mul_clamp`, separate `quantize_fp8`, and the reference `fp8_mm` instead of composed `block64_handoff.moe`.
3. Only layer 4 had native `mhc_pre` enabled; the remaining 44 layers ran eager mHC pre/post.

| Optimization Step (B1 GSM8K Q256 Decode) | ms/token | Speedup vs. 7-Switch (16t-spin0) | Estimator | Jobs |
|---|---:|---:|---|---|
| 7-switch baseline (`16t-spin0`) | 3,156.5 | 1.00× | 3-proc median | `425602`–`425604` |
| + `GOMP_SPINCOUNT=3000` only | 3,033.6 | 1.04× | 1-proc (control–cand–control) | `423297` |
| + `block64` FP8 mm only (762 calls) | 2,644.6 | 1.19× | 3-proc median | `423284`–`423286` |
| + Native KDA decode (`_glm5_native_kda`, 34 layers) | 2,522.3 | 1.25× | 3-proc median | `425602`–`425604` |
| + Composed `block64_handoff` MoE (42L) + `block64` dense/MLA | 1,428.6 | 2.21× | 3-proc median | `425602`–`425604` |
| + All-layer native `glm5_handoff` mHC (45L, `spin=0`) | 1,335.1 | 2.36× | 1-proc (2 trials) | `425642` |
| + `GOMP_SPINCOUNT=3000` (`16t`, **confirmed**) | **1,308.2** | **2.41×** | 3-proc median | `425664`–`425666` |
| + `32t-spin3000` (screening best B1; loses on B8) | 1,262.7 | 2.50× | 1-proc (2 trials) | `425644` |

---

## 3. Exclusive Time Attribution & Thread/Socket Scaling

![GLM-5.3-Flash decode time attribution and global thread scaling on EMR](https://bharat-kaul.github.io/sglang-cpu-opt/images/0cc05c24c9fdf8b87305f31d825c3324e0a624fd72443c8b23686b48dc83ba2f/docs/plots/glm5/e2e_attribution_v3.png)

```text
B1 Decode Exclusive Attribution (ms/token)          Global Thread Scaling on Arm 2 + 45L mHC (B1 ms/token)
──────────────────────────────────────────────────  ──────────────────────────────────────────────────────
Baseline (3,153 ms):                                16t-spin0     1,335 ms  █████████████████████████
  MoE+Dense 1,733 | KDA 918 | MLA 321 | Other 181   16t-spin3000  1,300 ms  ████████████████████████  (best B8: 4.93s)
Optimized (1,302 ms):                               32t-spin3000  1,263 ms  ███████████████████████   (best B1)
  MoE+Dense   630 | MLA 307 | KDA 287 | Other  78   64t-spin3000  1,342 ms  █████████████████████████ (regresses)
                                                    128t-spin3000 1,567 ms  ██████████████████████████████ (regresses)
```

[Attribution CSV](plots/glm5/e2e_attribution.csv) · [Thread-scaling CSV](plots/glm5/e2e_thread_scaling.csv)

### Exclusive Module Breakdown (3-Node Replicated Medians)

| Exclusive Component | B1 Baseline (`16t-spin0`) | B1 Optimized (`16t-spin3000`) | B8 Optimized (`m8`, `16t-spin3000`) |
|---|---:|---:|---:|
| MoE + Dense MLP | 1,732.9 ms (55.0%) | **629.8 ms** (48.4%) | **3,203.6 ms** (65.4%) |
| MLA attention | 320.9 ms (10.2%) | **306.6 ms** (23.5%) | **567.9 ms** (11.6%) |
| KDA attention | 918.2 ms (29.1%) | **286.8 ms** (22.0%) | **796.0 ms** (16.2%) |
| Layer other (mHC / norms) | 168.1 ms (5.3%) | **65.8 ms** (5.1%) | **325.7 ms** (6.6%) |
| Outside timed modules | 13.2 ms (0.4%) | **11.9 ms** (0.9%) | **10.7 ms** (0.2%) |

### Global OpenMP Thread Scaling (`decode-scale-v1`, 1 Node/Config, TP1)

| Config | B1 Arm 2 (ms) | B1 Arm 2+mHC (ms) | B8 Arm 2 (ms) | B8 Arm 2+mHC (ms) | Exact Parity (`max_abs_diff`) |
|---|---:|---:|---:|---:|---|
| `16t-spin0` (`425642`) | 1,430.3 | 1,335.1 | 5,321.5 | 5,039.7 | `0.00e+00` |
| `16t-spin3000` (`425643`) | 1,411.3 | 1,299.5 | 5,161.5 | **4,926.2** | `0.00e+00` |
| `32t-spin3000` (`425644`) | 1,382.3 | **1,262.7** | 5,348.4 | 4,996.8 | `0.00e+00` |
| `64t-spin3000` (`425645`) | 1,470.5 | 1,342.0 | 5,952.4 | 5,563.3 | `0.00e+00` |
| `128t-spin3000` (`425646`) | 1,723.3 | 1,567.0 | 7,822.7 | 7,367.2 | `0.00e+00` |

**Why >16–32 global threads regress on TP1:** Inside `block64_handoff.moe`, the 8 active routed experts execute sequentially as separate OpenMP regions (only 64 `N`-tiles each at `BN=64`), so >16–32 threads starve for work per barrier while reading 50% of interleaved weights across UPI. `16t-spin3000` is the best general-purpose TP1 operating point.

---

## 4. Full-Set Task Accuracy Validation (GSM8K)

Under a frozen brief-working greedy protocol (max 192 new tokens, 512 context, EOS-gated `Final: <integer>` parser, 14 gated blocks covering all 1,319 test questions; 106.14 EMR node-hours and 20.57 H200 device-hours):

| Metric | CPU (`integration-ladder-411899`) | Independent GPU Oracle (TP4 H200, mathematical NoPE) |
|---|---:|---:|
| Correct / Total | **1,252 / 1,319 (94.92%)** | **1,254 / 1,319 (95.07%)** |
| Both correct | 1,233 | 1,233 |
| Exclusive wins | 19 (CPU-only) | 21 (GPU-only) |
| Both incorrect | 46 | 46 |
| Invalid / Truncated | 5 / 1 | 5 / 1 |
| Exact token-sequence match | 588 / 1,319 | 588 / 1,319 |

Because the wired Phase-1 native stack (`425664`–`425666`) reproduces the `integration-ladder-411899` full-vocabulary logits with **exact SHA-256 identity** on every evaluated workload, it preserves this verified accuracy contract. *(This validates task accuracy under the frozen brief-working protocol against the independent GPU reference; it is not an external leaderboard or long-context IFBench reproduction.)*

---

## 5. Remaining >10% End-to-End Opportunities

1. **Parallel-across-experts MoE + TP2 across sockets (targets MoE: 615 ms = 47.3% of B1; 3,158 ms = 64.5% of B8):** Fusing the 8 active routed experts into one `(expert, tile)` OpenMP region eliminates per-expert barriers, and running **TP2 (1 rank per socket, local DRAM)** removes cross-socket UPI traffic and unlocks full dual-socket memory bandwidth (~500+ GB/s vs. ~23 GB/s observed on 16-core interleaved scans).
2. **MLA `absorb` and decode attention (targets MLA: 307 ms = 23.5% of B1; 568 ms = 11.6% of B8):** Now the #2 bucket on B1 decode; `absorb` remains ~57× above its provisional byte/FLOP model at M=32.

---

## Data and Reproduction

- **Committed CSVs:** [e2e_workloads.csv](plots/glm5/e2e_workloads.csv), [e2e_b1_ladder.csv](plots/glm5/e2e_b1_ladder.csv), [e2e_attribution.csv](plots/glm5/e2e_attribution.csv), [e2e_thread_scaling.csv](plots/glm5/e2e_thread_scaling.csv)
- **Regenerate charts from committed CSVs:** `python3 -B plugin/validate/plot_glm5_e2e.py`
- **Re-export from EMR campaign artifacts:** `python3 -B plugin/validate/plot_glm5_e2e.py /data/nfs_home/bkaul/glm5-campaign-20261115/reference-probes`
- **No production defaults were changed** by these diagnostic replay waves; all measurements are pinned by Slurm job IDs and SHA-256 manifests.
