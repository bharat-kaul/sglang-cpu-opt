# GLM-5.3-Flash CPU kernel performance journey

## Kernel performance at a glance

![Starting baseline, optimized latency and modeled roofline for all 17 GLM kernel panels at M=32](https://bharat-kaul.github.io/sglang-cpu-opt/images/0d6970c11b0e884507e14fade27de091f8618f252e2417ebaa01b0cd18ff633e/docs/plots/glm5/journeys_m32_v4.png)

The overview above shows the original optimization wave. For the **subsequent
implementation decisions**, see [the seven opt-in caller gains and ten retained
families](#implemented-caller-gains). For **full-model 45-layer end-to-end
performance (D0 → D10 progressive journey: 9.81× B1 decode, 17.89× B8 decode on
TP2 dual-socket local DRAM, eager==0 strict provenance) and full 1,319-question GSM8K signoff on the exact final D10 build (95.07%
TP2 CPU vs. 95.07% H200 GPU, 10.03 EMR node-h), plus certified opt-in Group-128 W8A8 INT8 (95.45% full GSM8K, 52.45 agg tok/s EMR B=64, 218.5 ms GNR B=1) and lossless GNR BF16 DP6+EP6 (66.23 agg tok/s B=64, 1.92× EMR FP8)**, see [GLM-5.3-Flash End-to-End CPU Performance](./glm5-end-to-end-performance.md). For the **per-kernel Q1 (compute roofline), Q2 (memory-BW roofline & AI vs. ridge), and Q3 (latency-bound) audit covering all 17 families**, see [Q1 / Q2 / Q3 Roofline Gap Audit (all 17 families)](#q1--q2--q3-roofline-gap-audit-all-17-families).

**Every panel shows three quantities:** the measured **starting baseline** (red), the measured **optimized implementation** (teal), and a **modeled roofline** (purple dashed), all in milliseconds for the operation named in the panel. **Speedup = baseline / optimized. Model gap = optimized / modeled floor.** A 3× speedup is an observed improvement; a 3× model gap is not a promise of another 3×.

**Baseline means where we started**, not a newly written scalar kernel. For packed FP8 linear this was the frozen C++ multiply; at M=32 it fell from **4.84 to 1.55 ms (3.13×)**, versus a **0.277 ms model (5.58× gap)**. Where we started in Torch or in a mixed CPU caller, its measured time is the baseline. The eleven historical subgraph panels compare reference and candidate in the initial wave; later caller and holdout results remain in the kernel sections. Sources: [starting timing pairs](plots/glm5/starting_baselines.csv), [original subgraph wave](plots/glm5/roofline_cold.csv), [KDA callers](plots/glm5/kda_grid_409001.csv). [C++-to-C++ comparisons](plots/glm5/cpp_baselines.csv) answer a different question.

<details><summary>Roofline assumptions and exclusions</summary>

The [original eleven models](#roofline-comparison) retain their published byte and dot counts. The other six use the same job 406478 calibration (184.04 GB/s streaming bandwidth; 17.59 TFLOP/s BF16 library rate). Packed FP8 counts packed operands, scales, output and dot FLOPs. Activation/quantization and gated norm count useful input/output bytes. Strided recurrent decode counts active convolution and temporal state reads/writes. The two full KDA callers count the seven BF16 projection weights once, their dot FLOPs, and pool traffic: one final state write for a fresh sequence, or a read/write per active decode slot. Use the larger of byte-time and dot-time where both are modeled. These optimistic models omit work such as conversion, nonlinear arithmetic, intermediate traffic and dispatch; logical bytes are not DRAM-counter readings. **No whole-family attainable ceiling is certified.**

</details>

![Starting baseline, optimized latency and modeled roofline at each measured batch size](https://bharat-kaul.github.io/sglang-cpu-opt/images/b0db44285a36cc828f02bd4de85b93b6bd5c3badabd726e866106d055ecfc31c/docs/plots/glm5/journeys_msweep_v4.png)

**Across batches:** the horizontal axis is batch size, the vertical axis is latency in milliseconds. Lines connect measured or modeled coordinates; they do not establish intermediate results. [M=32 figure](plots/glm5/journeys_m32_v4.png) · [Batch sweep](plots/glm5/journeys_msweep_v4.png) · [Offline plots](plots/glm5/journeys.html?raw=true) · [Model formulas and renderer](../plugin/validate/plot_glm5_panels.py).

### Detailed caller and roofline evidence

#### Implemented caller gains

![Seven bounded opt-in implementation gains, with three-process ranges for the full caller](https://bharat-kaul.github.io/sglang-cpu-opt/images/b69c239446140fad6a7d893745486c4d0d6a0509550696e369c4a16ae783fac0/docs/plots/glm5/implementation_callers_v1.png)

[Measured latencies, process ranges and jobs](plots/glm5/implementation_callers.csv)
· [Chart generator](../plugin/validate/plot_glm5_implementation.py).
These are representative conditions for seven families, not seven changes that
can be added together: several measurements include the same enclosing caller.
The chart uses the **previously selected** caller as its denominator for latency
reduction (speedup = previous / implemented). It does not substitute a measured
alternative for a whole-family roofline.

**Follow-up: output head implemented and measured.** The opt-in checked vocabulary
head removes a duplicate scan of the BF16 logits. It still rejects nonfinite
logits while converting them to FP32. The comparison below starts at the
previously optimized caller, **not** the original baseline in the chart above.
It includes the checkpoint embedding, one deterministic fixture layer, final
norm and full checkpoint vocabulary head; it is not full-model latency.

| Batch / selected rows | Cache | Previous → implemented (ms) | Paired speedup (three-process range) |
|---|---|---:|---:|
| 1 / 1 | flushed | 10.20 → 7.48 | 1.37× (1.34–1.40×) |
| 32 / 32 | flushed | 22.05 → 18.46 | 1.18× (1.17–1.25×) |
| 64 / 64 | flushed | 26.29 → 22.02 | 1.19× (1.18–1.21×) |
| 64 / 64 | reused | 25.66 → 21.84 | 1.19× (1.15–1.19×) |

EMR jobs `409918`–`409920`, 16 workers, three trials per arm per process;
latencies are medians of process medians and speedups are medians of paired
process ratios. Of 258 timed batch/selection/cache combinations, 257 exceeded
1.10× in every process. The exception was flushed 17 / 17 (1.09954× in one
process). The broad correctness process checked 3,616 selections, including
empty selections and padded batches, against the previous caller and frozen
CPU reference. All three processes checked nonfinite rejection; job `409927`
also checked invalid coordinates and donor shape, dtype, device and input.
No ordinary head or serving default changed.

**KDA prefill.** Job `409937` tested a caller that uses four workers for the
prefill operation and restores the caller's 16-worker setting before output
projection. This is a per-block opt-in, not a process-wide thread-pool resize.
For M=32 split across five fresh requests (64-head case, cache flushed), the
previously selected projected caller took **294.63 ms** and the implemented
caller **68.29 ms**: **4.29×** paired median (4.19–4.40×). With one fresh
request at M=32, the same comparison was **111.38 → 80.36 ms**, **1.39×**
(1.24–2.24×). Each of the 26 selected cases exceeded 1.10× in all three
processes under both warm and flushed conditions. The comparisons checked
output, both state pools, and a subsequent decode against the frozen CPU
reference. Sparse decode itself retains its previous schedule; the trial with
one active row measured 0.98× warm and 1.04× flushed.

**Attention.** Job `409939` compared two ways to use the opt-in: on top of the
previously selected native stages, and by itself on the ordinary CPU caller.
The distinction matters, particularly for the pooled indexer. These are **warm**
layer-3 caller measurements, not streaming or full-model measurements.

| M=32 caller | Frozen CPU (ms) | Previously selected stages (ms) | Selected stages + new dispatch (ms) | Opt-in alone (ms) |
|---|---:|---:|---:|---:|
| Pooled indexer, all rows S=2048 | 204.50 | 141.96 | 38.60 | 65.30 |
| Fresh RadixAttention, supplied IDs | 76.26 | 57.18 | 13.42 | 14.13 |

Against the previously selected stages, the implemented dispatch gave **3.68×**
for the indexer and **4.29×** for fresh attention (paired process medians).
Outputs, IDs, cache and ring contents were checked against frozen CPU results;
the full-layer continuation check ran in the first replica. Also selected:
all-padding M=32 projection and two decode ring-update configurations. The
separate latent cache-writer change was not selected. Defaults are unchanged.

**Experts.** Job `409941` retained an M=8 row-wise mHC pre implementation on
top of the block64 routed + shared FFN. With repeated routes and flushed cache,
the whole FFN fell from **18.55 to 16.44 ms** (1.130×, range 1.104–1.131×).
The warm repeated-route median was 1.107×, but one replica was below 1.10×.
Skewed routes gained 1.072–1.077× and independent routes 1.019–1.026×
(cold and warm medians). These are not universal 10% gains.

**Disposition of all 17 families.** Seven received opt-ins: KDA prefill, pooled
score/select, fresh latent attention, all-padding index projection, pooled ring
update, output head, and mHC pre. Five component leads did not translate to a
new selection: sparse KDA decode, latent KV pack/read, FP8 linear tiling,
clamped activation/quantization, and MoE routing. Five more kept their previous
selection after the initial screen: expert grouping/gather/combine, KDA
convolution/gates, gated RMSNorm, MLA absorption/expansion, and state-pool
metadata. All comparisons are CPU fixture measurements. No serving default,
GPU-equivalence claim, end-to-end timing, or whole-family achievable ceiling
follows from this wave.

<!-- glm5-inline -->

![All 17 EMR kernel families: baseline and optimized caller latencies, available subgraph roofline models, and follow-up measurements including four KDA state configurations](https://bharat-kaul.github.io/sglang-cpu-opt/images/bc43d72d8a09fed502f6038759b494d4f43f34957abdf0fdf5d8081531cd8ce3/docs/plots/glm5/kernel_overview_v5.png)

<details><summary>Show numeric data</summary>

| Family | Baseline µs | Native µs | Speedup | Gain (4 blocks = 2×) | Isolated M8 model µs¹ |
| --- | --- | --- | --- | --- | --- |
| Packed linear | 1,349.15 | 1,073.18 | 1.26× | ▏█ | — |
| Activation + FP8 quantization | 6,949.61 | 700.88 | 9.92× | ▏█████████████ | — |
| MoE router (retained donor) | 837.30 | 737.03 | 1.14× | ▏█ | router: 26 |
| Expert gather + combine | 38,839.51 | 29,200.93 | 1.33× | ▏██ | combine: 3.56 |
| KDA convolution + gates | 35,973.70 | 5,491.22 | 6.55× | ▏███████████ | — |
| KDA decode recurrence | 35,973.70 | 5,491.22 | 6.55× | ▏███████████ | — |
| KDA prefill | 289,847.31 | 268,720.30 | 1.08× | ▏ | — |
| Sigmoid-gated RMSNorm | 482.98 | 440.84 | 1.10× | ▏█ | — |
| mHC pre / post | 3,570.68 | 3,437.40 | 1.04× | ▏ | mixed_norm: 3.25 |
| MLA absorption / expansion | 830.98 | 755.96 | 1.10× | ▏█ | absorb: 95.4 |
| Indexer projection + rotation | 9,113.17 | 8,344.12 | 1.09× | ▏█ | rotate: 0.54 |
| Pooled compression + write | 2,252.11 | 840.30 | 2.68× | ▏██████ | compress: 0.15 |
| Pooled scoring + selection | 1,004.61 | 454.08 | 2.21× | ▏█████ | tail: 0.713 |
| Latent KV pack / read | 818.42 | 545.05 | 1.50× | ▏██ | pack: 0.0675 |
| Selected latent attention | 6,363.39 | 6,273.49 | 1.01× | ▏ | attend: 81.9 |
| Embedding / final head | 22,435.29 | 19,763.38 | 1.14× | ▏█ | contract: 1.78 |
| State pool + metadata | 446.58 | 380.50 | 1.17× | ▏█ | allocate: 0.00148 |

¹ The modeled time is for the named **subgraph**, not the caller in the latency columns. Whole-family rooflines: **0/17 verified**.

</details>

<!-- /glm5-inline -->

 Each row compares two implementations on identical inputs. It shows the lowest-speedup case in the named benchmark, except for the router, which shows the **retained native donor** at M=8 cold rather than the rejected alternative. Times are medians of three process medians; bars show their ratio on a log₂ scale (zero length = parity). These are named caller or kernel timings, not averages across batch sizes. The two KDA decode rows share a caller; do not sum them.

**Right: how close to a roofline?** The three numbers compare the baseline, the native path and a provisional model **for the same isolated subgraph** at M=8 cold. These are not ceilings for the callers on the left. A dash means there is no corresponding modeled subgraph in this sweep. Through job **408917**, all 17 families have a measured stage or peer comparison, but **0 of 17 has a verified whole-family roofline**. [Caller fixtures and process timings](plots/glm5/overview_callers.csv) · [Subgraph timings and model inputs](plots/glm5/roofline_cold.csv) · [Roofline assumptions](#roofline-comparison) · [Chart renderer](../plugin/validate/plot_glm5_overview.py)

**Bottom: do the gains survive between kernels?** Complete layer-0 KDA dense decode measured **2.586–3.792×** across every M=1–64, warm and cold (408912). Fresh extend measured **1.349–2.026×** across the same batch sizes: 60 sizes in 408911 and four earlier anchors in 408621 with different seeds and initial state. Layer-3 mapped attention beat frozen CPU on **142/142** comparisons (408903), but lost to the prior native path on **7/142**. In the mHC/QKV/FFN run (408624), **5 of 160** frozen-reference comparisons lost, all in attention preparation through QKV projection; the worst was **0.979×** at M=1 cold. That run used captured attention output, not a timed attention core. [Paired comparisons, including separate controls](plots/glm5/joined_screens_408917.csv)

**Correctness is a separate result.** The five-layer run (408917) matched same-node frozen CPU at **464/464** tensor boundaries, but the frozen CPU run itself differed from the historical capture (406015) at **205/232** comparable boundaries. It does not establish historical parity or five-layer throughput. [Per-boundary comparisons](plots/glm5/live_state_408917.csv)

**QKV holdout.** On independent short-capture inputs (408994), a fixed native mHC-pre schedule with the unchanged packed QKV projection beat the frozen CPU path in **126/128** comparisons. Both losses were at M=8: **0.975× warm, 0.986× cold**. The fixed path's geometric-mean gain over the *incumbent native path* was **1.473× warm, 1.470× cold**; no batch-specific exceptions were selected. [Holdout and same-path controls](plots/glm5/qkv_holdout_408994.csv).

**KDA state coverage through 409001.** Across all four fixtures, every one of the three paired process medians favored native at each of **508 warm/cold coordinates**. The 17-token prefix sweep covered M=1–64 (M=17 from 408621); the mixed fixture covered M=3–64 because it requires two live requests and one padded row. Outputs, both state pools and continuations matched the frozen CPU caller. Jobs 409000 and 409001 supplied the new measurements; timed-out job 408997 supplied none. These are layer-0 caller results, not a whole-family roofline. [508 coordinates and process timings](plots/glm5/kda_grid_409001.csv)

**Emerald Rapids (EMR), batch M = 1–64.** Fusing activation and FP8 quantization cut that isolated kernel's latency by **9.92–83.02×**. The more informative caller-level result is KDA prefill: at M=64 the parallel subchunk reduced fresh prefill from **195.84 to 121.33 ms (1.61×)**, but the same substitution *increased* latency at M=8 and 16. That is why the journey records regressions and tests dispatch rules separately.

**How to read the plots.** A point is the matching CPU reference latency divided by candidate latency on the same node; **1× is parity**, and below 1× is a loss. Ratios use replicated process medians. Cold means a cache flush before each timed call, not measured DRAM traffic. The figures show measured batch sizes only; connecting lines do not qualify intermediate sizes. Axes use log scales and the vertical range varies by panel. These are standalone or named caller measurements on synthetic inputs, **not model speedups, GPU accuracy results or percentages of an accepted roofline**.

[Activation fusion](#activation-and-fp8-quantization) · [FP8 linear](#native-fp8-linear) · [Decode and norm](#kda-decode-and-gated-rmsnorm) · [Prefill](#kda-prefill-from-subchunk-to-caller) · [Eleven-family wave](#eleven-family-native-candidate-wave) · [Roofline comparison](#roofline-comparison) · [Q1/Q2/Q3 roofline audit](#q1--q2--q3-roofline-gap-audit-all-17-families) · [Data and reproduction](#data-and-reproduction)

## Activation and FP8 quantization

| Review Question | Answer (M=32, `adaptive`, job `406473`, streaming, EMR) |
|---|---|
| **Q1a. Compute roofline gap (by dtype)** | **N/A (`0` committed GEMM FLOPs)** — *(Pending (bytes-only isolated width-2048; whole-caller FLOPs/bytes pending))*. |
| **Q1b. Reason for compute gap** | Non-GEMM elementwise clamp + SiLU + multiply + block-128 FP8 quant (`0` committed GEMM FLOPs); dominated by fixed call/alloc latency at M=1–8 and cache/vector throughput at M=32–64. |
| **Q1c. Mechanisms to fix compute gap** | Already AVX-512 vectorized (`9.92–83.02×` speedup); further reduction requires epilogue fusion into the preceding `gate_up` GEMM rather than standalone FLOP tuning. |
| **Q2a. Memory-BW roofline gap & AI vs. ridge** | Achieved **`2.58 GB/s`** (**`1.40%`** of `184.04 GB/s`, **`98.60%` gap**); kernel **`AI = 0.00 FLOP/B`** (bytes-only) vs. machine ridge **`17.87`** (FP32) / **`95.60`** (BF16) on `329.7 KB`. |
| **Q2b. Reason for memory-BW gap** | Cache-resident `0.33 MB` working set fits in L2 (nominal `184.04 GB/s` DRAM triad is the wrong operative ceiling); fixed call/alloc overhead and serial↔parallel switching dilute achieved BW. |
| **Q2c. Mechanisms to fix memory-BW gap** | Fuse directly into the preceding `gate_up` GEMM epilogue so the intermediate BF16/FP8 buffer is never written to memory; keep serial AVX-512 below the parallel crossover. |
| **Q3. Latency-bound? (Why & mitigation)** | **Yes (cache-resident / dispatch-bound at M=1–8)** — `10–659 KB` takes `20.4–208.2 µs` (`20.4 µs` at M=1 even after `29×` fusion). **Mitigation:** fuse clamp + SiLU + multiply + FP8 quant into the `gate_up` GEMM epilogue to remove the launch and intermediate allocation. |

Jobs **406471 → 406472 → 406473**: fuse clamp, SiLU, multiply, BF16 rounding and block-128 FP8 quantization; compare scalar and vector conversion with serial and parallel loops; then measure a fixed adaptive dispatch at both widths for every integer M. The final curve is a measured policy, not the fastest point cherry-picked from each curve.

<!-- glm5-inline -->

![Activation fusion speedups by width, variant and batch, cache-flushed](https://bharat-kaul.github.io/sglang-cpu-opt/images/7cc2197566d34fea2f43ce757a0db26793e28820d140d3fd5d80f7592feade23/docs/plots/glm5/activation_cold_v1.png)

<details><summary>Show numeric data</summary>

| Series (×) | Trend by M¹ | M1 | M2 | M4 | M8 | M16 | M32 | M64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 406471 \| width 2048 · serial | ▅▅▃▁▇█▅ | 13.1 | 12.5 | 8.69 | 6.31 | 18.8 | 22.3 | 12.5 |
| 406471 \| width 2048 · parallel | ▁▁▁▂▅██ | 1.17 | 0.986 | 1.19 | 1.22 | 5.85 | 13.8 | 15.9 |
| 406471 \| width 12288 · serial | ▄██▆▅▃▁ | 7.01 | 23.6 | 28.1 | 15.8 | 8.29 | 4.23 | 2.15 |
| 406471 \| width 12288 · parallel | ▁▆████▇ | 1.35 | 7.61 | 13 | 12.3 | 11.5 | 11.7 | 10 |
| 406472 \| width 2048 · serial | ▆▆▂▁▇█▄ | 17.3 | 16.7 | 8.97 | 7.04 | 18.9 | 22.4 | 12.5 |
| 406472 \| width 2048 · parallel | ▁▁▁▁▆██ | 1.14 | 1.11 | 1.2 | 1.26 | 6.09 | 12.7 | 12.7 |
| 406472 \| width 2048 · vector_serial | ▁▁▅▂▇█▅ | 15.7 | 14.4 | 27.7 | 18.4 | 40.3 | 52 | 32.2 |
| 406472 \| width 2048 · vector_parallel | ▁▁▁▂▆██ | 1.03 | 1.08 | 1.08 | 1.58 | 7.69 | 12.7 | 13.6 |
| 406472 \| width 12288 · serial | ▅▇█▆▅▃▁ | 7.91 | 23.6 | 29.4 | 15.9 | 8.48 | 4.26 | 2.1 |
| 406472 \| width 12288 · parallel | ▁▆████▇ | 1.06 | 6.79 | 13.2 | 12.7 | 13.4 | 13.4 | 10.3 |
| 406472 \| width 12288 · vector_serial | ▃▇█▆▅▃▁ | 12.8 | 45.5 | 66.2 | 39.7 | 22.9 | 12.2 | 6.3 |
| 406472 \| width 12288 · vector_parallel | ▁▆▇▇██▇ | 1.32 | 6.49 | 11.1 | 12.6 | 14.9 | 15.1 | 11.5 |
| 406473 \| width 2048 · adaptive | ▄▂▁▃▂▂▃▃▆▆▇▆▆▆▆▆████▇▇▇▇▇▇▇▇▇▇▇▇▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▅▆▅▅▅▅▅▅▅▅▅▅▅▅▅ | 26.7 | 12.4 | 20.4 | 17.9 | 39.4 | 53.5 | 33.9 |
| 406473 \| width 12288 · adaptive | ▃▆█▇▇▇▆▆▆▅▅▅▅▄▄▄▄▄▃▃▃▁▃▂▂▂▁▃▁▁▂▂▂▂▁▂▂▂▁▁▂▂▂▂▁▁▂▂▂▂▂▂▁▂▁▂▁▁▁▂▁▂▂▁ | 18.7 | 45.3 | 63.8 | 42.3 | 22.9 | 13 | 10.3 |

¹ One tick per measured batch size, in ascending order; height is log-scaled within each row. Numeric columns show selected batch sizes.

</details>

<!-- /glm5-inline -->
<details><summary>Warm-cache measurements</summary>

<!-- glm5-inline -->

![Activation fusion, warm](https://bharat-kaul.github.io/sglang-cpu-opt/images/46fd895a7e2d18ce941afb3250da0df21974a715adb3959545ecbf4f108f2106/docs/plots/glm5/activation_warm_v1.png)

<details><summary>Show numeric data</summary>

| Series (×) | Trend by M¹ | M1 | M2 | M4 | M8 | M16 | M32 | M64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 406471 \| width 2048 · serial | █▆▄▁▆▆▄ | 35.5 | 20.5 | 11.2 | 5.91 | 22.1 | 23.2 | 12.2 |
| 406471 \| width 2048 · parallel | ▁▁▁▁▇██ | 0.987 | 0.997 | 0.988 | 1.1 | 9.52 | 14.1 | 14.4 |
| 406471 \| width 12288 · serial | ▄██▆▅▃▁ | 7.73 | 28.6 | 30.2 | 16.4 | 8.31 | 4.12 | 2.14 |
| 406471 \| width 12288 · parallel | ▁▆████▇ | 0.907 | 8.45 | 15.3 | 16.8 | 15 | 14.9 | 11.6 |
| 406472 \| width 2048 · serial | █▆▃▁▆▆▄ | 37.9 | 20.2 | 10.8 | 5.86 | 21.6 | 22.8 | 12.3 |
| 406472 \| width 2048 · parallel | ▁▁▁▁▇██ | 1.09 | 0.989 | 1.06 | 1.18 | 11.3 | 15 | 14.6 |
| 406472 \| width 2048 · vector_serial | █▆▃▁█▇▅ | 69.4 | 44.3 | 27.3 | 16.9 | 63.9 | 61.9 | 35.6 |
| 406472 \| width 2048 · vector_parallel | ▁▁▁▁▇██ | 1.12 | 0.95 | 1 | 1.17 | 9.46 | 15.8 | 17.7 |
| 406472 \| width 12288 · serial | ▄██▆▅▃▁ | 7.1 | 28.6 | 31 | 16.3 | 8.38 | 4.2 | 2.06 |
| 406472 \| width 12288 · parallel | ▁▆████▇ | 0.979 | 8.83 | 14.5 | 14.6 | 14.8 | 17.5 | 14.1 |
| 406472 \| width 12288 · vector_serial | ▄██▆▄▃▁ | 19.3 | 85.9 | 95.8 | 50.2 | 23.5 | 12.2 | 6.22 |
| 406472 \| width 12288 · vector_parallel | ▁▆▇▇▇██ | 1.08 | 8.53 | 17.3 | 15.2 | 17.2 | 21.7 | 18.2 |
| 406473 \| width 2048 · adaptive | ▄▂▁▃▂▂▁▁▇▇▇▇▆▆▆▆█▇█▇▆▆▆▇▇▆▇▆▆▆▆▅▆▅▅▆▅▅▅▅▅▅▅▅▅▅▅▅▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄ | 34.9 | 21.6 | 30.2 | 16.6 | 65.6 | 60.9 | 34.9 |
| 406473 \| width 12288 · adaptive | ▂███▇▆▆▅▅▄▄▄▄▃▃▃▃▃▂▂▂▂▂▂▁▁▂▂▁▁▂▂▁▂▂▁▂▂▁▃▂▁▂▂▁▂▂▂▃▂▂▂▁▂▂▁▂▁▂▂▂▃▁▁ | 19.7 | 86.8 | 92.3 | 46.9 | 24.2 | 20.1 | 15 |

¹ One tick per measured batch size, in ascending order; height is log-scaled within each row. Numeric columns show selected batch sizes.

</details>

<!-- /glm5-inline -->
</details>

## Native FP8 linear

| Review Question | Answer (M=32, `block64`, job `406483`, streaming, EMR) |
|---|---|
| **Q1a. Compute roofline gap (by dtype)** | Achieved **`2,081.2 GFLOP/s`** — **`63.27%`** of FP32 (`3.29 TF`, **`36.73%` gap**); **`11.83%`** of BF16/FP8 AMX (`17.59 TF`, **`88.17%` gap**). *(Single shape 4096×12288 (7-shape whole-caller roofline pending))* |
| **Q1b. Reason for compute gap** | BW-bound at M=32 (`AI=63.15 < 95.60` BF16 ridge); crosses into compute-bound at M=64 (`AI=124.66`, `2,627.3 GFLOP/s` = `14.9%` BF16), where FP8→BF16 block dequant, tile underfill at small M, and 16-worker cap leave an `85.1–88.2%` compute gap. |
| **Q1c. Mechanisms to fix compute gap** | Fuse FP8→BF16 dequant into L1-contiguous BRGEMM (`lda=BK=128`), scale to socket-local TP2 (`32t/rank`, local DRAM), and specialize M=1–8 AVX-512 vs. M≥16 AMX-BF16. |
| **Q2a. Memory-BW roofline gap & AI vs. ridge** | Achieved **`32.96 GB/s`** (**`17.91%`** of `184.04 GB/s`, **`82.09%` gap**); kernel **`AI = 63.15 FLOP/B`** vs. machine ridge **`17.87`** (FP32) / **`95.60`** (BF16) on `51.01 MB`. |
| **Q2b. Reason for memory-BW gap** | 16 workers cannot saturate EMR's 8-channel DDR5 (`45.97 GB/s` at M=1, `32.96 GB/s` at M=32); FP8→BF16 unpack overhead and cross-socket NUMA traffic cap streaming BW. |
| **Q2c. Mechanisms to fix memory-BW gap** | Pin socket-local TP2 (`numactl -N0/-N1`, 32t/rank), prepack FP8 weights into VNNI/tile layout, and keep L1-contiguous BRGEMM (`lda=BK=128`). |
| **Q3. Latency-bound? (Why & mitigation)** | **No** (BW-bound `M≤32`; compute-bound `M=64`) — streams `51.0 MB` in `1.55 ms`. Residual multi-expert OpenMP barrier latency in MoE callers is mitigated by flattening all active experts into 2 parallel regions (`moe_parexp`, shipped in E2E D4) with `GOMP_SPINCOUNT=3000`. |

Jobs **406480 → 406483**: keep checkpoint weights packed, compare native checks alone against bounded vector-tile conversion, then vary row and column tile sizes. The `block64` candidate measured **1.89–4.02×** at the four MLP shapes and seven M anchors. The panel labels retain the output dtype and the two non-batch dimensions from the benchmark. The projections and vocabulary head outside this subset are not covered by these timings.

<!-- glm5-inline -->

![FP8 linear candidate speedups on four measured MLP shapes, cache-flushed](https://bharat-kaul.github.io/sglang-cpu-opt/images/9971b5b8ea405f9211ecf1220a3bc90ae6c10ee42d28db7da11f65e91443fbe9/docs/plots/glm5/linear_cold_v1.png)

<details><summary>Show numeric data</summary>

| Series (×) | Trend by M¹ | M1 | M2 | M4 | M8 | M16 | M32 | M64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 406480 \| fp8_mm_fp32 [4096, 2048] · native_checks | ▅▁▃▆▄▆█ | 1.05 | 0.937 | 1.01 | 1.1 | 1.01 | 1.08 | 1.16 |
| 406480 \| fp8_mm_fp32 [4096, 2048] · vector_tiles | ▃▂▂▅▄▁█ | 1.91 | 1.85 | 1.87 | 2.07 | 2.06 | 1.8 | 2.38 |
| 406480 \| fp8_mm_bf16 [4096, 4096] · native_checks | ▁▃▃▄█▄▆ | 0.962 | 1.02 | 0.998 | 1.03 | 1.14 | 1.04 | 1.09 |
| 406480 \| fp8_mm_bf16 [4096, 4096] · vector_tiles | ▅▇▅▃█▁▇ | 2.2 | 2.32 | 2.19 | 2.08 | 2.4 | 1.98 | 2.31 |
| 406480 \| fp8_mm_bf16 [4096, 12288] · native_checks | ▁▂▃▄▆██ | 0.987 | 1.01 | 1.04 | 1.06 | 1.1 | 1.16 | 1.15 |
| 406480 \| fp8_mm_bf16 [4096, 12288] · vector_tiles | ▄▁▁▄▄▇█ | 2.46 | 2.23 | 2.19 | 2.48 | 2.52 | 2.85 | 2.92 |
| 406480 \| fp8_mm_bf16 [24576, 4096] · native_checks | ▁▁▂▄▅█▇ | 0.999 | 0.997 | 1.03 | 1.07 | 1.1 | 1.22 | 1.19 |
| 406480 \| fp8_mm_bf16 [24576, 4096] · vector_tiles | ▂▁▄▆▆█▇ | 2.42 | 2.3 | 2.55 | 2.78 | 2.71 | 2.93 | 2.87 |
| 406483 \| fp8_mm_fp32 [4096, 2048] · native_checks | ▆▁▆▃▅▄█ | 1.08 | 0.92 | 1.12 | 0.987 | 1.06 | 1.03 | 1.18 |
| 406483 \| fp8_mm_fp32 [4096, 2048] · vector_tiles | █▁▄▂▃▅█ | 2.18 | 1.68 | 1.88 | 1.76 | 1.84 | 1.96 | 2.17 |
| 406483 \| fp8_mm_fp32 [4096, 2048] · row64 | ▅▁▁▃▅▂█ | 2.06 | 1.71 | 1.7 | 1.89 | 2.01 | 1.76 | 2.31 |
| 406483 \| fp8_mm_fp32 [4096, 2048] · block64 | █▁▁▇▁▅▆ | 2.3 | 1.89 | 1.91 | 2.22 | 1.91 | 2.12 | 2.15 |
| 406483 \| fp8_mm_bf16 [4096, 4096] · native_checks | ▄▅▃▁▅▇█ | 1 | 1.03 | 0.97 | 0.935 | 1.03 | 1.07 | 1.11 |
| 406483 \| fp8_mm_bf16 [4096, 4096] · vector_tiles | ▂▄▁▄▇▅█ | 2.07 | 2.17 | 1.97 | 2.19 | 2.39 | 2.23 | 2.45 |
| 406483 \| fp8_mm_bf16 [4096, 4096] · row64 | ▂▃▂▁▅▁█ | 2.14 | 2.17 | 2.14 | 2.06 | 2.36 | 2.07 | 2.56 |
| 406483 \| fp8_mm_bf16 [4096, 4096] · block64 | ▄▅▅▁▇▇█ | 2.19 | 2.31 | 2.3 | 1.97 | 2.43 | 2.44 | 2.56 |
| 406483 \| fp8_mm_bf16 [4096, 12288] · native_checks | ▃▃▁▃▄▇█ | 1.03 | 1.04 | 0.991 | 1.04 | 1.05 | 1.14 | 1.17 |
| 406483 \| fp8_mm_bf16 [4096, 12288] · vector_tiles | ▃▁▂▃▃▄█ | 2.5 | 2.36 | 2.44 | 2.47 | 2.46 | 2.55 | 2.85 |
| 406483 \| fp8_mm_bf16 [4096, 12288] · row64 | ▃▄▁▃▃▄█ | 2.43 | 2.53 | 2.31 | 2.49 | 2.44 | 2.54 | 2.88 |
| 406483 \| fp8_mm_bf16 [4096, 12288] · block64 | ▄▄▁▄▄▅█ | 2.9 | 2.93 | 2.5 | 2.89 | 2.85 | 3.13 | 3.55 |
| 406483 \| fp8_mm_bf16 [24576, 4096] · native_checks | ▂▁▁▃▄▇█ | 1.04 | 1.01 | 1.02 | 1.06 | 1.1 | 1.17 | 1.19 |
| 406483 \| fp8_mm_bf16 [24576, 4096] · vector_tiles | ▃▁▁▄▃▆█ | 2.48 | 2.33 | 2.37 | 2.55 | 2.47 | 2.71 | 2.88 |
| 406483 \| fp8_mm_bf16 [24576, 4096] · row64 | ▁▁▁▂▂▂█ | 2.54 | 2.49 | 2.52 | 2.61 | 2.62 | 2.66 | 3.5 |
| 406483 \| fp8_mm_bf16 [24576, 4096] · block64 | ▂▁▁▂▂▆█ | 3.2 | 3.13 | 3.1 | 3.19 | 3.26 | 3.69 | 4.02 |

¹ One tick per measured batch size, in ascending order; height is log-scaled within each row. Numeric columns show selected batch sizes.

</details>

<!-- /glm5-inline -->
<details><summary>Warm-cache measurements</summary>

<!-- glm5-inline -->

![FP8 linear, warm](https://bharat-kaul.github.io/sglang-cpu-opt/images/7b71af3ac92aac5e01d65f766e68e6b146e92e0633494218a27d2aafe1cd4345/docs/plots/glm5/linear_warm_v1.png)

<details><summary>Show numeric data</summary>

| Series (×) | Trend by M¹ | M1 | M2 | M4 | M8 | M16 | M32 | M64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 406480 \| fp8_mm_fp32 [4096, 2048] · native_checks | ▃▅█▇▁▄█ | 0.954 | 1.02 | 1.14 | 1.09 | 0.887 | 0.992 | 1.13 |
| 406480 \| fp8_mm_fp32 [4096, 2048] · vector_tiles | ▁▂▄▄▃▆█ | 1.43 | 1.6 | 1.81 | 1.83 | 1.64 | 2.26 | 2.62 |
| 406480 \| fp8_mm_bf16 [4096, 4096] · native_checks | ▆▆▁▂▇▃█ | 1.08 | 1.09 | 0.971 | 1 | 1.11 | 1.02 | 1.14 |
| 406480 \| fp8_mm_bf16 [4096, 4096] · vector_tiles | ▁▂▃▃▆▅█ | 1.57 | 1.77 | 1.9 | 1.84 | 2.31 | 2.13 | 2.79 |
| 406480 \| fp8_mm_bf16 [4096, 12288] · native_checks | ▃▃▁▄▅██ | 1.04 | 1.05 | 0.992 | 1.08 | 1.12 | 1.19 | 1.19 |
| 406480 \| fp8_mm_bf16 [4096, 12288] · vector_tiles | ▁▄▂▄▆▇█ | 2.3 | 2.53 | 2.42 | 2.54 | 2.71 | 2.85 | 2.96 |
| 406480 \| fp8_mm_bf16 [24576, 4096] · native_checks | ▁▁▂▂▅▇█ | 1.01 | 1.02 | 1.03 | 1.04 | 1.12 | 1.18 | 1.2 |
| 406480 \| fp8_mm_bf16 [24576, 4096] · vector_tiles | ▁▁▁▂▄▇█ | 2.59 | 2.61 | 2.61 | 2.64 | 2.77 | 2.96 | 3 |
| 406483 \| fp8_mm_fp32 [4096, 2048] · native_checks | ▃▁█▅▅▂▆ | 1.01 | 0.903 | 1.25 | 1.11 | 1.07 | 0.968 | 1.13 |
| 406483 \| fp8_mm_fp32 [4096, 2048] · vector_tiles | ▂▁▅▄▅▅█ | 1.45 | 1.37 | 2.02 | 1.84 | 2.05 | 1.94 | 2.67 |
| 406483 \| fp8_mm_fp32 [4096, 2048] · row64 | ▂▁▂▂▅▆█ | 1.72 | 1.53 | 1.63 | 1.68 | 2.13 | 2.4 | 2.75 |
| 406483 \| fp8_mm_fp32 [4096, 2048] · block64 | ▁▂▃▂▃▅█ | 1.58 | 1.67 | 1.99 | 1.87 | 2.09 | 2.53 | 3.55 |
| 406483 \| fp8_mm_bf16 [4096, 4096] · native_checks | ▃▁█▆▆▇▆ | 0.99 | 0.934 | 1.19 | 1.1 | 1.1 | 1.14 | 1.11 |
| 406483 \| fp8_mm_bf16 [4096, 4096] · vector_tiles | ▁▃▄▄▇██ | 1.65 | 1.85 | 2.09 | 2.01 | 2.46 | 2.66 | 2.61 |
| 406483 \| fp8_mm_bf16 [4096, 4096] · row64 | ▁▂▄▃▄▆█ | 1.66 | 1.86 | 2.08 | 2.03 | 2.19 | 2.45 | 2.93 |
| 406483 \| fp8_mm_bf16 [4096, 4096] · block64 | ▁▃█▆▇██ | 1.7 | 1.99 | 2.96 | 2.49 | 2.74 | 2.87 | 2.98 |
| 406483 \| fp8_mm_bf16 [4096, 12288] · native_checks | ▁▂▃▄▅▇█ | 0.988 | 1.02 | 1.05 | 1.06 | 1.1 | 1.15 | 1.18 |
| 406483 \| fp8_mm_bf16 [4096, 12288] · vector_tiles | ▁▇▂▆▆▆█ | 2.31 | 2.73 | 2.39 | 2.67 | 2.67 | 2.68 | 2.84 |
| 406483 \| fp8_mm_bf16 [4096, 12288] · row64 | ▁▂▄▄▅▆█ | 2.28 | 2.43 | 2.67 | 2.59 | 2.76 | 2.82 | 3.17 |
| 406483 \| fp8_mm_bf16 [4096, 12288] · block64 | ▁▂▂▆▆▆█ | 2.71 | 2.79 | 2.86 | 3.32 | 3.31 | 3.3 | 3.65 |
| 406483 \| fp8_mm_bf16 [24576, 4096] · native_checks | ▁▁▂▃▅▇█ | 1.02 | 1.02 | 1.06 | 1.06 | 1.13 | 1.18 | 1.2 |
| 406483 \| fp8_mm_bf16 [24576, 4096] · vector_tiles | ▁▁▅▃▇██ | 2.47 | 2.45 | 2.74 | 2.62 | 2.91 | 2.95 | 2.92 |
| 406483 \| fp8_mm_bf16 [24576, 4096] · row64 | ▁▁▂▁▄▃█ | 2.63 | 2.63 | 2.67 | 2.6 | 2.93 | 2.91 | 3.63 |
| 406483 \| fp8_mm_bf16 [24576, 4096] · block64 | ▁▁▂▅▆▅█ | 3.24 | 3.25 | 3.37 | 3.75 | 3.93 | 3.79 | 4.28 |

¹ One tick per measured batch size, in ascending order; height is log-scaled within each row. Numeric columns show selected batch sizes.

</details>

<!-- /glm5-inline -->
</details>

## KDA decode and gated RMSNorm

### KDA convolution + gates (`kda-convolution-gates`)

| Review Question | Answer (M=32, `decode_strided_selected`, job `406498`, streaming, EMR) |
|---|---|
| **Q1a. Compute roofline gap (by dtype)** | **N/A (`0` committed GEMM FLOPs)** — *(Pending (bytes-only conv+state decode; whole-caller FLOPs/bytes pending))*. |
| **Q1b. Reason for compute gap** | Non-GEMM 3-tap depthwise convolution + FP32 exp/sigmoid gates + state commit (`0` committed GEMM FLOPs); bounded by strided state streaming and transcendental gate evaluation. |
| **Q1c. Mechanisms to fix compute gap** | Vectorize AVX-512 exp/sigmoid gates, fuse 3-tap conv + state commit in one pass over each pool slot, and shard 32 heads/rank on TP2. |
| **Q2a. Memory-BW roofline gap & AI vs. ridge** | Achieved **`24.39 GB/s`** (**`13.25%`** of `184.04 GB/s`, **`86.75%` gap**); kernel **`AI = 0.00 FLOP/B`** (bytes-only) vs. machine ridge **`17.87`** (FP32) / **`95.60`** (BF16) on `277.87 MB`. |
| **Q2b. Reason for memory-BW gap** | Streams `277.9 MB` at M=32 (`555.7 MB` at M=64, reaching `30.96 GB/s` = `16.8%` triad); strided pool accesses, FP32 nonlinear gates, and 16-worker cap leave an `86.7%` BW gap at M=32. |
| **Q2c. Mechanisms to fix memory-BW gap** | Shard 32 heads/rank across dual sockets (TP2 local DRAM), vectorize AVX-512 gates, and fuse conv + state commit into one contiguous C++ pass (`kda_decode_tp`). |
| **Q3. Latency-bound? (Why & mitigation)** | **Partial (`M=1` only; BW-bound for `M≥8`)** — `2.46 ms` at M=1 (`8.7 MB`, `3.53 GB/s`) reflects per-head strided dispatch/barriers, transitioning to streaming BW (`24.4–31.0 GB/s`) at M=32–64. **Mitigation:** single-region C++ `kda_decode_tp` with bounded M=1 threads. |

### KDA decode recurrence (`kda-decode-recurrence`)

| Review Question | Answer (M=32, layer-0 `decode` caller, job `408912`, streaming, EMR) |
|---|---|
| **Q1a. Compute roofline gap (by dtype)** | Achieved **`203.7 GFLOP/s`** — **`6.19%`** of FP32 (`3.29 TF`, **`93.81%` gap**); **`1.16%`** of BF16/FP8 AMX (`17.59 TF`, **`98.84%` gap**). *(Partial (7 BF16 projections + pool counted; conv/recurrence/norm FLOPs & intermediate bytes pending))* |
| **Q1b. Reason for compute gap** | Strictly BW-bound across all M (`AI=15.92 < 95.60` BF16 ridge at M=32; `0.97–21.20` across M=1–64) streaming `275 MB` of 7 BF16 projection weights + FP32 state, plus unmodeled conv/recurrence/norm passes. |
| **Q1c. Mechanisms to fix compute gap** | Fuse the 4 KDA BF16 input projections (`qkv+b+f_a+g_a`, E2E D5), shard 32 heads/rank on socket-local TP2 (E2E D6), and keep state update inside one C++ OpenMP region. |
| **Q2a. Memory-BW roofline gap & AI vs. ridge** | Achieved **`12.79 GB/s`** (**`6.95%`** of `184.04 GB/s`, **`93.05%` gap**); kernel **`AI = 15.92 FLOP/B`** vs. machine ridge **`17.87`** (FP32) / **`95.60`** (BF16) on `553.12 MB`. |
| **Q2b. Reason for memory-BW gap** | Achieves `37.33 GB/s` (`20.3%` triad) at M=1, dropping to `12.79 GB/s` (`7.0%`) at M=32 as sequential projection barriers and non-GEMM state/gate passes accumulate. |
| **Q2c. Mechanisms to fix memory-BW gap** | Fuse the 4 BF16 input projections, shard across TP2 local DRAM (2× aggregate BW), and fuse recurrence + gated norm in C++. |
| **Q3. Latency-bound? (Why & mitigation)** | **No (BW-bound across `M=1–64`; secondary multi-call barriers)** — streams `284–831 MB` (`7.61–51.27 ms`). Secondary per-projection barrier latency is mitigated by fusing the 4 input projections (E2E D5) and sharding on TP2 (E2E D6). |

### Sigmoid-gated RMSNorm (`sigmoid-gated-rmsnorm`)

| Review Question | Answer (M=32, `gated_norm_fused_serial`, job `406518`, streaming, EMR) |
|---|---|
| **Q1a. Compute roofline gap (by dtype)** | **N/A (`0` committed GEMM FLOPs)** — *(Pending (bytes-only isolated norm; whole-caller FLOPs/bytes pending))*. |
| **Q1b. Reason for compute gap** | Non-GEMM FP32/BF16 RMSNorm + sigmoid gate (`0` committed GEMM FLOPs); M≥8 jumps 37× (`45.4 µs → 1.67 ms`) from OpenMP fork-join / ATen staging overhead, not FP32 ALU saturation. |
| **Q1c. Mechanisms to fix compute gap** | Run zero-ATen serial AVX-512 for M≤8 and `num_threads(min(M,8))` row-parallel for M>8; fuse into the KDA recurrence epilogue (`kda_gated_norm_tp` in E2E D6–D9). |
| **Q2a. Memory-BW roofline gap & AI vs. ridge** | Achieved **`0.88 GB/s`** (**`0.48%`** of `184.04 GB/s`, **`99.52%` gap**); kernel **`AI = 0.00 FLOP/B`** (bytes-only) vs. machine ridge **`17.87`** (FP32) / **`95.60`** (BF16) on `1.57 MB`. |
| **Q2b. Reason for memory-BW gap** | Cache-resident `1.57 MB` at M=32 fits in L2 (wrong operative ceiling for DRAM triad); OpenMP barrier + ATen staging cliff at M≥8 holds achieved BW to `0.24–1.38 GB/s`. |
| **Q2c. Mechanisms to fix memory-BW gap** | Eliminate ATen staging and OpenMP fork-join at small M; fuse directly into KDA decode epilogue (`kda_gated_norm_tp`). |
| **Q3. Latency-bound? (Why & mitigation)** | **Yes (cache-resident; 37× OpenMP cliff at M=8)** — `45.4 µs → 1,668.6 → 1,796.1 → 2,281.8 µs`. **Mitigation:** zero-ATen serial AVX-512 for M≤8, `num_threads(min(M,8))` for M>8, and fusion into KDA recurrence epilogue. |

- **406495 → 406497 → 406498, decode:** move convolution, gates and recurrence into native loops while retaining the reference reduction order. Compare serial and parallel loops, then contiguous-state copies against the original commit. Serial copies helped M=1 but lost at large M. The fixed policy used serial at M=1, parallel otherwise, and the native commit at M=1 and M≥32. Across both convolution-state layouts it delivered **6.55–8.70× cold**. That ratio is for the *combined decoder*, not for each constituent kernel.
- **406496 → 406498 → 406518, norm:** compare native serial and parallel preparation, then fuse sigmoid, ordered affine/gate multiplies and BF16 store. The fused candidate beat the frozen reference, but lost to the prior native implementation at **seven cold M values**. Both curves are shown against the same reference. No unconditional replacement was selected.

<!-- glm5-inline -->

![Decode and gated RMSNorm journeys with state layout and commit variants, cache-flushed](https://bharat-kaul.github.io/sglang-cpu-opt/images/99b113e3eb6b54df06ef27da4c92a4b807b5466a6e1727bf0155f8f2157dd596/docs/plots/glm5/decode_norm_cold_v1.png)

<details><summary>Show numeric data</summary>

| Series (×) | Trend by M¹ | M1 | M2 | M4 | M8 | M16 | M32 | M64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 406495 \| decode_contiguous · serial | █▇▆▆▄▂▁ | 7.58 | 6.57 | 4.8 | 4.02 | 2.56 | 1.7 | 1.14 |
| 406495 \| decode_contiguous · parallel | ▁▄▅█▇▆▃ | 6.18 | 6.92 | 7.12 | 7.86 | 7.57 | 7.31 | 6.73 |
| 406495 \| decode_strided · serial | █▇▆▆▄▂▁ | 7.52 | 6.42 | 4.62 | 3.88 | 2.47 | 1.69 | 1.15 |
| 406495 \| decode_strided · parallel | ▁▃▄█▅▆▃ | 6.02 | 6.64 | 6.87 | 7.99 | 7.13 | 7.27 | 6.66 |
| 406496 \| gated_norm · serial | ▅▁▁███▇ | 3.89 | 1.1 | 1.09 | 7.99 | 7.77 | 7.12 | 5.25 |
| 406496 \| gated_norm · parallel | ▁▃▃████ | 0.186 | 0.412 | 0.614 | 5.14 | 5.37 | 5.17 | 4.9 |
| 406497 \| decode_contiguous · serial | █▇▆▆▄▂▁ | 7.72 | 6.01 | 4.72 | 3.93 | 2.18 | 1.59 | 1.07 |
| 406497 \| decode_contiguous · parallel | ▁▃▆█▆▅▂ | 6.18 | 6.68 | 7.3 | 8.01 | 7.51 | 7.27 | 6.51 |
| 406497 \| decode_contiguous · commit_serial | █▇▆▅▄▂▁ | 8.52 | 6.25 | 4.64 | 3.42 | 2.09 | 1.32 | 0.812 |
| 406497 \| decode_contiguous · commit_parallel | ▁▃▇█▇▇▅ | 6.2 | 6.66 | 7.38 | 7.57 | 7.45 | 7.36 | 6.87 |
| 406497 \| decode_strided · serial | █▇▆▆▄▃▁ | 7.47 | 5.98 | 4.48 | 3.95 | 2.15 | 1.54 | 0.924 |
| 406497 \| decode_strided · parallel | ▁▅▅█▇▅▃ | 5.96 | 6.92 | 6.86 | 7.78 | 7.44 | 7.03 | 6.49 |
| 406497 \| decode_strided · commit_serial | █▇▆▅▃▂▁ | 8.79 | 6.17 | 4.41 | 3.39 | 2.03 | 1.26 | 0.917 |
| 406497 \| decode_strided · commit_parallel | ▁▃▃██▅▃ | 6.45 | 6.8 | 6.75 | 7.76 | 7.72 | 7.22 | 6.8 |
| 406498 \| gated_norm · selected | ▅▁▁▁██████████████▇███▇▇█▇█▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▆▇▇▇▇▇▆▆▇▆▆▆▆▆▆▆ | 3.93 | 1.28 | 1.14 | 8.22 | 7.8 | 6.37 | 4.82 |
| 406498 \| decode_contiguous · selected | █▁▂▂▇▆▇▄▃▄▃▃▄▃▃▃▂▃▃▂▂▂▂▃▃▃▃▃▂▂▁▃▃▃▃▃▃▃▂▃▃▃▃▂▂▂▃▂▂▂▂▂▂▂▂▂▂▂▂▂▁▁▁▁ | 8.7 | 6.97 | 7.16 | 7.66 | 7.34 | 7.3 | 7 |
| 406498 \| decode_strided · selected | ▇▁▂▁▆█▇▅▄▄▄▄▄▄▃▃▄▄▃▃▂▃▄▃▃▃▃▃▃▂▃▄▄▄▃▃▄▃▃▃▃▃▃▄▃▃▃▃▃▃▂▂▂▃▃▃▂▂▃▃▂▂▂▃ | 8.44 | 6.55 | 6.55 | 7.55 | 7.18 | 7.33 | 7.03 |
| 406518 \| gated_norm · serial | ▅▂▁▁███████████▇█▇█▇██▇▇▇█▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▆▆▇▆▇▆▆▆▆▆▆▆ | 3.87 | 1.4 | 1.07 | 7.33 | 7.27 | 6.94 | 5.07 |
| 406518 \| gated_norm · fused_serial | ▆▂▁▁███████████████████▇████████▇▇█▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇ | 4.41 | 1.31 | 1.12 | 7.57 | 8.08 | 7.47 | 5.89 |

¹ One tick per measured batch size, in ascending order; height is log-scaled within each row. Numeric columns show selected batch sizes.

</details>

<!-- /glm5-inline -->
<details><summary>Warm-cache measurements</summary>

<!-- glm5-inline -->

![Decode and gated RMSNorm, warm](https://bharat-kaul.github.io/sglang-cpu-opt/images/349f51c2e3f36593213db8661460aa1237cfe2b0e01d4df37394a689c1f73de8/docs/plots/glm5/decode_norm_warm_v1.png)

<details><summary>Show numeric data</summary>

| Series (×) | Trend by M¹ | M1 | M2 | M4 | M8 | M16 | M32 | M64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 406495 \| decode_contiguous · serial | █▇▆▆▄▂▁ | 8.25 | 6.92 | 5.01 | 4.17 | 2.59 | 1.7 | 1.14 |
| 406495 \| decode_contiguous · parallel | ▁▄▅█▇▆▂ | 6.39 | 7.09 | 7.19 | 7.95 | 7.6 | 7.41 | 6.68 |
| 406495 \| decode_strided · serial | █▇▆▆▄▂▁ | 7.88 | 6.08 | 4.94 | 4.11 | 2.53 | 1.52 | 1.14 |
| 406495 \| decode_strided · parallel | ▁▃▃█▆▅▂ | 6.53 | 6.89 | 6.82 | 7.83 | 7.5 | 7.22 | 6.63 |
| 406496 \| gated_norm · serial | ▆▁▁██▇▇ | 4.44 | 1.3 | 1.26 | 7.82 | 7.29 | 6.41 | 5.48 |
| 406496 \| gated_norm · parallel | ▁▃▄████ | 0.144 | 0.388 | 0.562 | 5.05 | 5.21 | 5.31 | 5.26 |
| 406497 \| decode_contiguous · serial | █▇▆▆▄▂▁ | 7.9 | 6.09 | 4.81 | 3.9 | 2.4 | 1.58 | 1.07 |
| 406497 \| decode_contiguous · parallel | ▁▄▅█▆▄▂ | 6.31 | 6.91 | 7.17 | 8.12 | 7.67 | 7.07 | 6.43 |
| 406497 \| decode_contiguous · commit_serial | █▇▆▅▄▂▁ | 9.24 | 6.24 | 4.78 | 3.55 | 2.02 | 1.25 | 0.814 |
| 406497 \| decode_contiguous · commit_parallel | ▁▃▄█▅▆▂ | 6.58 | 7.11 | 7.37 | 8.28 | 7.47 | 7.72 | 6.91 |
| 406497 \| decode_strided · serial | █▇▆▆▄▃▁ | 8.46 | 6.17 | 4.68 | 4.26 | 2.15 | 1.53 | 0.915 |
| 406497 \| decode_strided · parallel | ▁▂▂█▆▅▁ | 6.36 | 6.54 | 6.6 | 7.81 | 7.28 | 7.15 | 6.42 |
| 406497 \| decode_strided · commit_serial | █▇▆▅▃▂▁ | 9.1 | 6.26 | 4.41 | 3.51 | 1.95 | 1.36 | 0.909 |
| 406497 \| decode_strided · commit_parallel | ▁▃▃█▅▆▄ | 6.2 | 6.72 | 6.73 | 8.15 | 7.32 | 7.48 | 6.84 |
| 406498 \| gated_norm · selected | ▆▁▂▂██████████▇██▇▇██▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▆▇▇▆▆▆▆ | 4.51 | 0.881 | 1.17 | 8.34 | 8.09 | 6.33 | 5.01 |
| 406498 \| decode_contiguous · selected | █▁▁▁▆▆▆▃▂▄▃▂▂▂▂▃▂▃▂▂▂▂▂▂▂▂▁▂▁▂▁▃▂▂▂▂▂▂▂▁▂▁▂▂▁▂▃▂▂▂▂▂▂▂▂▁▂▂▂▁▁▁▁▂ | 9.17 | 7.02 | 7.09 | 7.59 | 7.5 | 7.47 | 7.2 |
| 406498 \| decode_strided · selected | █▁▁▃▇██▅▅▅▄▄▃▄▄▅▄▄▄▂▄▃▄▃▃▃▃▃▂▃▂▃▃▄▄▄▄▄▃▃▃▃▃▃▃▃▃▄▃▃▂▃▂▃▃▂▃▂▃▂▂▂▂▂ | 8.36 | 6.65 | 7 | 7.5 | 7.51 | 7.15 | 6.85 |
| 406518 \| gated_norm · serial | ▅▁▁▁████████████████▇██▇▇▇█▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▆▇▇▇▇▆▇▆▇▆▆▆▆▆ | 3.97 | 1.22 | 1.11 | 7.83 | 7.92 | 6.49 | 4.88 |
| 406518 \| gated_norm · fused_serial | ▆▁▁▁███████████████████▇▇████▇▇██▇▇▇▇▇▇█▇▇▇▇▇▇▇▇▇▇▇█▇▇▇▇▇▇▇▇▇▇▇▇ | 4.79 | 1.1 | 1.23 | 8.45 | 8.28 | 8.23 | 6.06 |

¹ One tick per measured batch size, in ascending order; height is log-scaled within each row. Numeric columns show selected batch sizes.

</details>

<!-- /glm5-inline -->
</details>

## KDA prefill: from subchunk to caller

| Review Question | Answer (M=32, layer-0 `fresh` caller, job `408621`, streaming, EMR) |
|---|---|
| **Q1a. Compute roofline gap (by dtype)** | Achieved **`79.0 GFLOP/s`** — **`2.40%`** of FP32 (`3.29 TF`, **`97.60%` gap**); **`0.45%`** of BF16/FP8 AMX (`17.59 TF`, **`99.55%` gap**). *(Partial (7 BF16 projections + pool counted; conv/recurrence/norm FLOPs & intermediate bytes pending))* |
| **Q1b. Reason for compute gap** | Nominally BW-bound on GEMM AI (`AI=31.50 < 95.60` BF16 ridge at M=32), but actual runtime is dominated by serial chunk recurrence dependencies, state staging, and 16-worker OpenMP contention. |
| **Q1c. Mechanisms to fix compute gap** | Scope prefill recurrence to 4 workers (proven `4.29×` recovery in job `409937`: `294.6 → 68.3 ms` at M=32), pack contiguous V/K tiles preserving FP32 stride parity, and fuse input projections. |
| **Q2a. Memory-BW roofline gap & AI vs. ridge** | Achieved **`2.51 GB/s`** (**`1.36%`** of `184.04 GB/s`, **`98.64%` gap**); kernel **`AI = 31.50 FLOP/B`** vs. machine ridge **`17.87`** (FP32) / **`95.60`** (BF16) on `279.59 MB`. |
| **Q2b. Reason for memory-BW gap** | Streams `279.6 MB` weights but achieves only `2.51 GB/s` (`1.4%` triad) at M=32 (`13.87 GB/s` at M=1) because 16-worker OpenMP contention and serial chunk recurrence stall DRAM streaming. |
| **Q2c. Mechanisms to fix memory-BW gap** | Use 4-worker scoped prefill (`4.29×` in job `409937`), fuse input projections, and tile chunk state in L2 cache to avoid DRAM round-trips. |
| **Q3. Latency-bound? (Why & mitigation)** | **Partial — Yes (recurrence + OpenMP contention latency)** — `20.2 → 90.1 → 111.5 → 116.5 ms` (`73.4×` model gap at M=32). **Mitigation:** 4-worker per-block prefill dispatch (proven `4.29×` in job `409937`) + fused input projections. |

**407379:** keep the FP32 batched-matmul donor, move the subchunk control flow to C++, and use AVX-512 for TF32 operand rounding. The parallel workers had to inherit inference mode before the full-prefill benchmark could run. The serial path lost at all 18 full-prefill coordinates; parallel won at 14. At M=64, fresh/prefix/ragged speedups were **1.61× / 1.59× / 1.05×**. The `intra_*` panels isolate the subchunk; `fresh`, `prefix` and `ragged` include the rest of the KDA prefill step and its state writes.

<!-- glm5-inline -->

![Serial and parallel prefill speedups at isolated and complete KDA boundaries, cache-flushed](https://bharat-kaul.github.io/sglang-cpu-opt/images/ebe4a7ef2efc5de060845338f1d5a583dc2167d42b09cef197f8476da9c58e3b/docs/plots/glm5/prefill_cold_v1.png)

<details><summary>Show numeric data</summary>

| Series (×) | Trend by M¹ | M1 | M2 | M4 | M8 | M16 | M32 | M64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fresh · parallel | ▂▂▃▁▁▃█ | 1 | 1.02 | 1.09 | 0.916 | 0.914 | 1.07 | 1.61 |
| fresh · serial | █▁▂▄▄▂▁ | 0.903 | 0.425 | 0.46 | 0.57 | 0.574 | 0.49 | 0.432 |
| intra_fused · parallel | ▄▅▅█▁▁▁▁▁▁▁▁▁▁▁▁▂▃▃▃▄▄▃▃▃▄▃▄▄▄▄▄▅▅▅▅▆▆▆▆▆▆▆▆▆▆▆▆▆▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇ | 1.46 | 1.97 | 3.75 | 0.656 | 0.67 | 1.23 | 3.14 |
| intra_fused · serial | █▁▁▄▆▆▆▆▆▆▆▆▆▆▆▆▇▆▆▆▇▇▇▇▇▇▇▇▇▇▇▇█▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇████████████████ | 0.322 | 0.038 | 0.0967 | 0.187 | 0.193 | 0.23 | 0.32 |
| intra_nonfused · parallel | ▂▆▆▅▁▁▁▁▁▁▁▁▁▁▁▁▂▂▂▂▄▄▄▄▄▄▄▄▄▄▄▄▅▅▅▅▆▆▆▆▆▆▆▆▆▆▆▆▇▇▇▇████████████ | 1.37 | 2.79 | 2.35 | 1.14 | 1.14 | 1.89 | 3.9 |
| intra_nonfused · serial | █▁▁▁▆▆▆▆▆▆▆▆▆▆▆▆▇▅▅▅▇▇▇▇▇▇▇▇▇▇▇▇▇▆▆▆▇▇▇▇▇▇▇▇▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆▆ | 0.584 | 0.0478 | 0.0536 | 0.327 | 0.328 | 0.353 | 0.339 |
| prefix · parallel | ▂▂▃▁▁▃█ | 1.02 | 1.01 | 1.1 | 0.912 | 0.924 | 1.05 | 1.59 |
| prefix · serial | █▁▂▄▄▂▁ | 0.934 | 0.426 | 0.471 | 0.572 | 0.576 | 0.49 | 0.433 |
| ragged · parallel | ▁█▄▂ | — | — | — | 1.05 | 1.06 | 1.05 | 1.05 |
| ragged · serial | ▅▁██ | — | — | — | 0.438 | 0.351 | 0.541 | 0.544 |

¹ One tick per measured batch size, in ascending order; height is log-scaled within each row. Numeric columns show selected batch sizes.

</details>

<!-- /glm5-inline -->
<details><summary>Warm-cache measurements</summary>

<!-- glm5-inline -->

![Prefill isolated and complete boundaries, warm](https://bharat-kaul.github.io/sglang-cpu-opt/images/035b8ec2c7815ce8af351ddd07ccd4e66432cb632eafa774f9d0b5382a357099/docs/plots/glm5/prefill_warm_v1.png)

<details><summary>Show numeric data</summary>

| Series (×) | Trend by M¹ | M1 | M2 | M4 | M8 | M16 | M32 | M64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fresh · parallel | ▂▂▃▁▁▃█ | 1.01 | 1.01 | 1.1 | 0.92 | 0.91 | 1.07 | 1.6 |
| fresh · serial | █▁▂▄▄▂▁ | 0.898 | 0.422 | 0.464 | 0.57 | 0.568 | 0.493 | 0.429 |
| intra_fused · parallel | ▃▆▅█▁▁▁▁▁▁▁▁▁▁▁▁▂▃▃▃▄▄▃▄▃▄▃▄▄▃▄▄▅▅▅▅▆▅▆▅▆▆▅▆▆▆▅▆▆▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇ | 1.2 | 2.04 | 3.86 | 0.663 | 0.678 | 1.24 | 3.13 |
| intra_fused · serial | ▇▁▁▄▆▆▆▆▆▆▆▆▆▆▆▆▇▆▆▆▇▇▇▇▇▇▇▇▇▇▇▇█▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇████████████████ | 0.273 | 0.0381 | 0.0955 | 0.191 | 0.195 | 0.233 | 0.32 |
| intra_nonfused · parallel | ▂█▆▅▁▁▁▁▁▁▁▁▁▁▁▁▂▂▂▂▄▄▄▄▄▄▄▄▄▄▄▄▄▅▅▅▆▆▆▆▆▆▆▆▆▆▆▆▇▇▇▇████████████ | 1.41 | 3.68 | 2.41 | 1.15 | 1.14 | 1.9 | 4 |
| intra_nonfused · serial | █▁▁▁▇▇▇▇▇▇▇▇▇▇▇▇▇▆▆▆▇▇▇▇▇▇▇▇▇▇▇▇▇▇▆▆▇▇▇▇▇▇▇▇▆▆▆▆▇▆▆▆▇▇▇▇▇▇▇▇▇▇▇▇ | 0.494 | 0.0477 | 0.0517 | 0.331 | 0.331 | 0.352 | 0.34 |
| prefix · parallel | ▂▂▃▁▁▃█ | 1 | 1.02 | 1.08 | 0.918 | 0.924 | 1.06 | 1.58 |
| prefix · serial | █▁▂▄▄▂▁ | 0.903 | 0.434 | 0.469 | 0.571 | 0.575 | 0.494 | 0.432 |
| ragged · parallel | ▁█▃▁ | — | — | — | 1.05 | 1.07 | 1.05 | 1.05 |
| ragged · serial | ▅▁██ | — | — | — | 0.439 | 0.353 | 0.541 | 0.542 |

¹ One tick per measured batch size, in ascending order; height is log-scaled within each row. Numeric columns show selected batch sizes.

</details>

<!-- /glm5-inline -->
</details>

**407549, held-out policy:** use parallel native code for fused subchunks with M≥32; retain the reference otherwise. Fresh and prefix requests at M=33, 40, 48, 56 and 63 improved **1.17–1.61× cold**. The smaller sizes and ragged requests exercise the fallback; ratios near 1 there do not represent a new kernel win. No serving default changed.

<!-- glm5-inline -->

![Held-out whole-prefill dispatch, cache-flushed](https://bharat-kaul.github.io/sglang-cpu-opt/images/b4e71fbea63e386a6b0fbc88a75974e79ad72d0d680361fc94c35011f788ef25/docs/plots/glm5/holdout_cold_v1.png)

<details><summary>Show numeric data</summary>

| Series (×) | Trend by M¹ | M1 | M2 | M4 | M8 | M16 | M32 | M64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fresh · selected | ▁▁▃▅▅██ | — | — | — | — | — | — | — |
| prefix · selected | ▁▁▃▅▅██ | — | — | — | — | — | — | — |
| ragged · selected | ▃▄▅▅█▁▅ | — | — | — | — | — | — | — |

¹ One tick per measured batch size, in ascending order; height is log-scaled within each row. Numeric columns show selected batch sizes.

</details>

<!-- /glm5-inline -->
<details><summary>Warm-cache measurements</summary>

<!-- glm5-inline -->

![Held-out whole-prefill dispatch, warm](https://bharat-kaul.github.io/sglang-cpu-opt/images/8ebc4013e53aa3a2c63c738b77f5154f74c05b660f6380213747916a70e7ba80/docs/plots/glm5/holdout_warm_v1.png)

<details><summary>Show numeric data</summary>

| Series (×) | Trend by M¹ | M1 | M2 | M4 | M8 | M16 | M32 | M64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| fresh · selected | ▁▁▃▅▅██ | — | — | — | — | — | — | — |
| prefix · selected | ▁▁▃▅▅██ | — | — | — | — | — | — | — |
| ragged · selected | ▁▇▇▅▆▄█ | — | — | — | — | — | — | — |

¹ One tick per measured batch size, in ascending order; height is log-scaled within each row. Numeric columns show selected batch sizes.

</details>

<!-- /glm5-inline -->
</details>

## Eleven-family native candidate wave

### Norm / embedding / final contraction (`norm-embedding-final-contraction`)

| Review Question | Answer (M=32, `contract` subgraph, job `407583`, streaming, EMR) |
|---|---|
| **Q1a. Compute roofline gap (by dtype)** | **N/A (`0` committed GEMM FLOPs)** — *(Pending (whole-caller FLOPs/bytes not yet verified; isolated subgraph only))*. |
| **Q1b. Reason for compute gap** | Non-GEMM 4-stream BF16 reduction (`0` committed GEMM FLOPs in `contract`; enclosing `154,880`-col vocabulary head GEMM FLOPs pending); plateaus at `399–431 µs` from OpenMP barrier + ATen dispatch. |
| **Q1c. Mechanisms to fix compute gap** | Run serial AVX-512 for M≤8 and fuse 4-stream contraction + final RMSNorm; for the enclosing vocab head, remove duplicate BF16 logit scan (`1.18–1.37×`, jobs `409918–409920`) and shard LM head on TP2. |
| **Q2a. Memory-BW roofline gap & AI vs. ridge** | Achieved **`3.13 GB/s`** (**`1.70%`** of `184.04 GB/s`, **`98.30%` gap**); kernel **`AI = 0.00 FLOP/B`** (bytes-only) vs. machine ridge **`17.87`** (FP32) / **`95.60`** (BF16) on `1.31 MB`. |
| **Q2b. Reason for memory-BW gap** | Cache-resident `1.31 MB` at M=32 (`3.13 GB/s` = `1.70%` triad); OpenMP barrier + ATen dispatch cap `contract` BW, while the enclosing vocab head is DRAM-BW-bound at small M. |
| **Q2c. Mechanisms to fix memory-BW gap** | Fuse 4-stream contraction + final RMSNorm in serial AVX-512 at M≤8; remove duplicate logit scan (`409918–409920`) and shard LM head on TP2. |
| **Q3. Latency-bound? (Why & mitigation)** | **Yes (for `contract` subgraph; 11× barrier jump at M=8)** — `35.1 → 399.4 → 418.2 → 430.9 µs` (`41 KB–2.62 MB`). Enclosing vocab head is BW-bound, not latency-bound. **Mitigation:** serial AVX-512 at M≤8 + fused contraction/RMSNorm. |

### State pool + metadata (`state-pool-metadata`)

| Review Question | Answer (M=32, `allocate` subgraph, job `407573`, streaming, EMR) |
|---|---|
| **Q1a. Compute roofline gap (by dtype)** | **N/A (`0` committed GEMM FLOPs)** — *(Pending (whole-caller FLOPs/bytes not yet verified; isolated subgraph only))*. |
| **Q1b. Reason for compute gap** | Integer index bookkeeping (`0` floating-point ops — non-floating-point); 100% Python/ATen dispatch and tensor allocation latency (`24.3–27.1 µs`). |
| **Q1c. Mechanisms to fix compute gap** | No FLOP optimization applicable; hoist slot allocation out of the layer loop into preallocated host buffers or fold into C++ runtime prepare. |
| **Q2a. Memory-BW roofline gap & AI vs. ridge** | Achieved **`0.04 GB/s`** (**`0.02%`** of `184.04 GB/s`, **`99.98%` gap**); kernel **`AI = 0.00 FLOP/B`** (bytes-only) vs. machine ridge **`17.87`** (FP32) / **`95.60`** (BF16) on `1.1 KB`. |
| **Q2b. Reason for memory-BW gap** | Negligible `1.1 KB` at M=32 (`32 B–2.2 KB` across M=1–64; `0.04 GB/s` = `0.02%` triad); DRAM triad is completely inapplicable to a 1 KB metadata allocation. |
| **Q2c. Mechanisms to fix memory-BW gap** | Not BW-limited; eliminate per-call allocation and Python/ATen dispatch (see Q3). |
| **Q3. Latency-bound? (Why & mitigation)** | **Yes (100% dispatch/allocation latency; flat `~25 µs`)** — `24.5 → 25.3 → 25.3 → 25.9 µs` across 64× batch growth (`140,867×` nominal model gap at M=1). **Mitigation:** preallocated reusable host metadata buffers + C++ runtime prepare. |

Build **407572**, EMR array **407573**. Each candidate matched the tested valid synthetic outputs and layouts at M=1–64. Performance was sampled at seven anchors, not 64. Some candidates perform fewer checks than the enclosing caller: use these results to select caller experiments, not to bypass validation.

| Plot | Optimization and measured boundary | What the measurement does not establish |
|---|---|---|
| `router` | FP32 projection and top-8; omit the redundant mask for a single expert group | Whole MoE layer latency |
| `combine` | Fuse eight ordered routed contributions, the shared contribution and BF16 store | Grouping, gather or scatter cost; **0.30× at M=8** rules out unconditional dispatch |
| `mixed_norm` | Native four-channel residual mix and normalization; retain unrounded variance | Full mHC pre/post and Sinkhorn latency |
| `absorb` | Native wrapper around BF16 MLA absorption using `bmm` | Expansion or a consistent gain over the existing donor |
| `rotate` | Row-local Hadamard butterflies followed by BF16 rounding and FP8 quantization | Full indexer; losses at M=4 and 8 |
| `compress` | Four-slot gated contraction and rotation/quantization | Mask handling and actual cache writes |
| `tail` | Copy selected history and append the causal tail | Scoring, top-k or physical-page remapping |
| `pack` | Produce the packed 528-byte latent row with group scales | Random reads or masked writes |
| `attend` | Batched score/softmax/value math on already-gathered keys, context 257 | Long-context selection and cache read; little change against the original donor |
| `contract` | Reduce four BF16 residual streams into one output pass | Embedding, final normalization or vocabulary projection |
| `allocate` | Compute page-64 token indices directly | Allocator state transitions and whole runtime latency |

<!-- glm5-inline -->

![All eleven native candidate subgraphs versus their CPU references, cache-flushed](https://bharat-kaul.github.io/sglang-cpu-opt/images/11bca3404b892caeb5a8eab33d25463ced9c8f90d68d9239070d295cb2890406/docs/plots/glm5/family_candidates_cold_v1.png)

<details><summary>Show numeric data</summary>

| Series (×) | Trend by M¹ | M1 | M2 | M4 | M8 | M16 | M32 | M64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| router · native | ▄▂█▆▂▁▂ | 1.2 | 1.11 | 1.4 | 1.28 | 1.12 | 1.08 | 1.12 |
| combine · native | ▅▄▄▁█▇█ | 3.94 | 2.15 | 1.81 | 0.301 | 20.2 | 15.2 | 23.6 |
| mixed_norm · native | █▃▄▂▂▁▂ | 1.41 | 1.08 | 1.14 | 1.04 | 1.02 | 0.979 | 1.01 |
| absorb · native | █▁▄▃▂▃▇ | 1.07 | 0.971 | 1.01 | 1 | 0.983 | 0.996 | 1.06 |
| rotate · native | ▅▅▁▁▃██ | 1.9 | 2 | 0.737 | 0.812 | 1.31 | 3.78 | 3.75 |
| compress · native | ▁▂▁███▇ | 1.08 | 1.11 | 1.07 | 1.53 | 1.55 | 1.53 | 1.49 |
| tail · native | ▆▇██▁▃▄ | 4.38 | 5.56 | 6.21 | 6.69 | 1.77 | 2.41 | 3.05 |
| pack · native | █▃▃▃▃▄▁ | 2.44 | 1.69 | 1.71 | 1.78 | 1.71 | 1.81 | 1.49 |
| attend · native | █▁▄▄▃▄▄ | 1.03 | 0.982 | 1 | 1 | 0.998 | 1.01 | 1.01 |
| contract · native | ▁▆█▂▅▅▅ | 1.93 | 10.2 | 19.8 | 2.59 | 7.51 | 7.12 | 7.57 |
| allocate · native | ▅█▁▃▃▇▅ | 9.02 | 9.3 | 8.56 | 8.77 | 8.77 | 9.21 | 9.03 |

¹ One tick per measured batch size, in ascending order; height is log-scaled within each row. Numeric columns show selected batch sizes.

</details>

<!-- /glm5-inline -->
<details><summary>Warm-cache measurements</summary>

<!-- glm5-inline -->

![Eleven native candidate subgraphs, warm](https://bharat-kaul.github.io/sglang-cpu-opt/images/9c4ce9903c83f2a1bc831749f34f6831d00b420918dc0a701233ef7a91dfa6ce/docs/plots/glm5/family_candidates_warm_v1.png)

<details><summary>Show numeric data</summary>

| Series (×) | Trend by M¹ | M1 | M2 | M4 | M8 | M16 | M32 | M64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| router · native | █▅▆▅▂▂▁ | 1.16 | 1.14 | 1.15 | 1.15 | 1.12 | 1.12 | 1.12 |
| combine · native | ▅▄▃▁███ | 3.29 | 1.79 | 1.24 | 0.369 | 22.5 | 21.1 | 19.5 |
| mixed_norm · native | █▆▆▁▃▃▃ | 1.6 | 1.35 | 1.28 | 0.833 | 1.01 | 1.02 | 1.04 |
| absorb · native | ▁▇█▄▅▄▃ | 0.944 | 1.02 | 1.03 | 0.984 | 0.996 | 0.982 | 0.972 |
| rotate · native | █▇▁▂▄██ | 3.41 | 2.51 | 0.49 | 0.727 | 1.34 | 3.76 | 3.92 |
| compress · native | ▂▁▃▇▇█▇ | 1.09 | 1.05 | 1.2 | 1.54 | 1.53 | 1.61 | 1.54 |
| tail · native | ▇█▅▅▁▁▃ | 14.9 | 19.3 | 6.23 | 7.86 | 1.91 | 1.97 | 3.27 |
| pack · native | █▇▆▆▅▄▁ | 2.71 | 2.46 | 2.19 | 2.25 | 2.01 | 1.92 | 1.36 |
| attend · native | ▁▆▄▃██▇ | 0.973 | 0.993 | 0.985 | 0.982 | 1 | 1 | 1 |
| contract · native | ▁▇█▁▃▃▄ | 1.97 | 28.2 | 37.9 | 2.3 | 4.67 | 5.37 | 6.86 |
| allocate · native | █▄▄▃▃▃▁ | 52.1 | 31.3 | 33 | 29.8 | 29.3 | 28.4 | 22.1 |

¹ One tick per measured batch size, in ascending order; height is log-scaled within each row. Numeric columns show selected batch sizes.

</details>

<!-- /glm5-inline -->
</details>

## From isolated kernels to their callers

Build **407601**, EMR array **407602**. Each caller was checked against its CPU reference for M=1–64; seven batch sizes were timed in three processes. The cache tests also checked that invalid active writes left prior bytes intact and that reads rejected invalid selected rows, not unused rows.

| Caller | Cold speedup range | Interpretation |
|---|---:|---|
| MLA value expansion | 0.95–1.07× | Wrapping the existing batched GEMM did not consistently improve it. |
| Masked latent-KV write | 1.81–6.86× | The pack gain survives active-row validation, packing and committing to the cache. |
| Selected latent-KV read | 1.92–12.60× | Gather and convert only the selected packed rows, validating scales and BF16 outputs. |
| Cached selected attention | 1.99–2.10× | Replacing the cache read alone roughly halved the caller time. The workload cycles through lengths 2047, 2048, 2049, 2175 and padding; it is not the no-prefix BF16 path. |
| Pooled compression and cache write | 0.95–1.07× | The rotation change alone is approximately neutral once mask handling and writes are included. |
| Indexer projection and quantization | 0.93–1.87× | Mixed by batch size; the full projection caller reached 1.87× at M=64. |

<!-- glm5-inline -->

![Caller-level speedups including cache state and validation, cache-flushed](https://bharat-kaul.github.io/sglang-cpu-opt/images/d0762eccac080a32f0f00ae1bf3e630d7ed08b787bd5769485898e1d0698691d/docs/plots/glm5/caller_comparisons_cold_v1.png)

<details><summary>Show numeric data</summary>

| Series (×) | Trend by M¹ | M1 | M2 | M4 | M8 | M16 | M32 | M64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| expand · candidate | █▅▁▅█▅▅ | 1.07 | 1.01 | 0.951 | 1.02 | 1.07 | 1.02 | 1.02 |
| write · candidate | ▁▁▁██▇▅ | 1.81 | 1.89 | 1.87 | 6.86 | 6.27 | 5.22 | 3.75 |
| read · candidate | ▃▃▃██▆▁ | 3.54 | 3.58 | 3.43 | 12.6 | 11.5 | 7.99 | 1.92 |
| attention · candidate | █▁▂██▇▆ | 2.1 | 1.99 | 2.01 | 2.1 | 2.1 | 2.09 | 2.07 |
| pool_write · candidate | ▁█▅▆▄▄▅ | 0.946 | 1.07 | 1.01 | 1.03 | 1 | 1 | 1.01 |
| index_proj · candidate | ▂▂▁▂▃██ | 1.01 | 1.03 | 0.929 | 1.02 | 1.14 | 1.84 | 1.87 |

¹ One tick per measured batch size, in ascending order; height is log-scaled within each row. Numeric columns show selected batch sizes.

</details>

<!-- /glm5-inline -->
<details><summary>Warm-cache measurements</summary>

<!-- glm5-inline -->

![Caller-level speedups, warm](https://bharat-kaul.github.io/sglang-cpu-opt/images/9419415f43a175aca3be86720009217e57999033223eb1a47f089c2e520e1338/docs/plots/glm5/caller_comparisons_warm_v1.png)

<details><summary>Show numeric data</summary>

| Series (×) | Trend by M¹ | M1 | M2 | M4 | M8 | M16 | M32 | M64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| expand · candidate | ▁▅▄▆▅▆█ | 0.922 | 0.996 | 0.976 | 1.02 | 0.986 | 1.01 | 1.05 |
| write · candidate | ▁▁▁█▇▆▅ | 1.93 | 1.87 | 1.82 | 7.15 | 6.41 | 5.18 | 4.15 |
| read · candidate | ▅▅▄█▇▆▁ | 9.52 | 8.23 | 6.69 | 31.5 | 18.2 | 13.2 | 1.5 |
| attention · candidate | ▁▃▂▇██▆ | 1.97 | 2.01 | 1.99 | 2.1 | 2.12 | 2.12 | 2.08 |
| pool_write · candidate | ▇█▁▃▁▂▁ | 1.12 | 1.14 | 1 | 1.04 | 1.01 | 1.02 | 0.999 |
| index_proj · candidate | ▂▂▁▁▃██ | 1.01 | 1.01 | 0.924 | 0.927 | 1.13 | 1.85 | 1.9 |

¹ One tick per measured batch size, in ascending order; height is log-scaled within each row. Numeric columns show selected batch sizes.

</details>

<!-- /glm5-inline -->
</details>

## Roofline comparison

**Unlike the speedup plots, this chart shows absolute latency; lower is better.** Each panel compares the frozen CPU reference and native candidate from array **407573** with a provisional model at the seven measured batch sizes. The solid lines use cache-flushed timings (median of three process medians). These are the eleven isolated operations, not complete families or serving calls.

<!-- glm5-inline -->

![Reference and native cold latency in microseconds against a provisional compute/byte model for eleven EMR subgraphs](https://bharat-kaul.github.io/sglang-cpu-opt/images/77d113a4abcbe6c8e288cfb4774cfd1f8a461f7029e0d7479a6d93f2afbfd88f/docs/plots/glm5/family_roofline_cold_v1.png)

<details><summary>Show numeric data</summary>

| Series (µs) | Trend by M¹ | M1 | M2 | M4 | M8 | M16 | M32 | M64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| router · ref | ▁▁▄▃▇▇█ | 588 | 595 | 848 | 812 | 1.27e+03 | 1.39e+03 | 1.56e+03 |
| router · native | ▁▂▂▃▇██ | 492 | 537 | 604 | 635 | 1.14e+03 | 1.29e+03 | 1.39e+03 |
| router · model | ▁▁▁▁▁▂█ | 25.7 | 25.7 | 25.8 | 26 | 26.4 | 27.1 | 45.9 |
| combine · ref | ▁▁▂▂███ | 101 | 120 | 148 | 205 | 1.09e+04 | 1.09e+04 | 1.11e+04 |
| combine · native | ▁▃▃█▇█▇ | 25.7 | 55.7 | 82 | 679 | 537 | 714 | 470 |
| combine · model | ▁▂▃▅▆▇█ | 0.445 | 0.89 | 1.78 | 3.56 | 7.12 | 14.2 | 28.5 |
| mixed_norm · ref | ▁▁▁▄███ | 135 | 141 | 161 | 612 | 6.45e+03 | 6.26e+03 | 6.45e+03 |
| mixed_norm · native | ▁▂▂▄███ | 96 | 131 | 142 | 589 | 6.33e+03 | 6.39e+03 | 6.4e+03 |
| mixed_norm · model | ▁▂▃▄▆▇█ | 0.445 | 0.846 | 1.65 | 3.25 | 6.46 | 12.9 | 25.7 |
| absorb · ref | ▁▆█████ | 772 | 3.22e+03 | 6.36e+03 | 6.36e+03 | 6.25e+03 | 6.18e+03 | 6.77e+03 |
| absorb · native | ▁▆█████ | 720 | 3.31e+03 | 6.32e+03 | 6.33e+03 | 6.36e+03 | 6.2e+03 | 6.39e+03 |
| absorb · model | ▁▁▁▂▃▅█ | 91.7 | 92.2 | 93.3 | 95.4 | 99.7 | 108 | 125 |
| rotate · ref | ▁▂▂▃▆██ | 206 | 295 | 380 | 929 | 7.64e+03 | 2.23e+04 | 2.23e+04 |
| rotate · native | ▁▂▄▅███ | 109 | 147 | 515 | 1.14e+03 | 5.85e+03 | 5.89e+03 | 5.94e+03 |
| rotate · model | ▁▂▃▅▆▇█ | 0.0675 | 0.135 | 0.27 | 0.54 | 1.08 | 2.16 | 4.32 |
| compress · ref | ▁▁▁▆▅▆█ | 2.23e+03 | 2.3e+03 | 2.28e+03 | 3.33e+03 | 3.27e+03 | 3.48e+03 | 4.16e+03 |
| compress · native | ▁▁▂▂▂▃█ | 2.06e+03 | 2.06e+03 | 2.14e+03 | 2.17e+03 | 2.11e+03 | 2.28e+03 | 2.79e+03 |
| compress · model | ▁▂▃▄▅▇█ | 0.0285 | 0.0459 | 0.0808 | 0.15 | 0.29 | 0.568 | 1.13 |
| tail · ref | ▁▂▂▃▇▇█ | 116 | 189 | 197 | 265 | 844 | 1.1e+03 | 1.43e+03 |
| tail · native | ▁▂▁▂███ | 26.5 | 34 | 31.7 | 39.6 | 476 | 456 | 469 |
| tail · model | ▁▂▃▅▆▇█ | 0.089 | 0.178 | 0.356 | 0.713 | 1.43 | 2.85 | 5.7 |
| pack · ref | ▁▂▂▂▃▄█ | 171 | 199 | 216 | 254 | 310 | 440 | 1.13e+03 |
| pack · native | ▁▃▃▃▄▅█ | 70.1 | 118 | 126 | 143 | 181 | 243 | 759 |
| pack · model | ▁▂▃▅▆▇█ | 0.00843 | 0.0169 | 0.0337 | 0.0675 | 0.135 | 0.27 | 0.54 |
| attend · ref | ▁▂▃▄▆▇█ | 2.43e+03 | 4.57e+03 | 8.88e+03 | 1.8e+04 | 3.59e+04 | 7.2e+04 | 1.45e+05 |
| attend · native | ▁▂▃▄▆▇█ | 2.35e+03 | 4.66e+03 | 8.85e+03 | 1.79e+04 | 3.59e+04 | 7.16e+04 | 1.44e+05 |
| attend · model | ▁▂▃▅▆▇█ | 10.2 | 20.5 | 41 | 81.9 | 164 | 328 | 655 |
| contract · ref | ▁▄▆▆███ | 68 | 423 | 1.11e+03 | 1.04e+03 | 3.03e+03 | 2.98e+03 | 3.26e+03 |
| contract · native | ▁▁▂████ | 35.1 | 41.5 | 56 | 399 | 404 | 418 | 431 |
| contract · model | ▁▂▃▅▆▇█ | 0.223 | 0.445 | 0.89 | 1.78 | 3.56 | 7.12 | 14.2 |
| allocate · ref | ▄▆▁▄█▇▇ | 221 | 228 | 208 | 222 | 238 | 233 | 234 |
| allocate · native | ▁▁▁▄█▄▅ | 24.5 | 24.5 | 24.3 | 25.3 | 27.1 | 25.3 | 25.9 |
| allocate · model | ▁▂▃▅▆▇█ | 0.000174 | 0.000348 | 0.000739 | 0.00148 | 0.00296 | 0.00591 | 0.0118 |

¹ One tick per measured batch size, in ascending order; height is log-scaled within each row. Numeric columns show selected batch sizes.

</details>

<!-- /glm5-inline -->

**What the dashed line means.** Calibration job **406478** measured large-array triad bandwidth of **184.04 GB/s** and cache-warm library GEMM rates of **3.29 TFLOP/s FP32** and **17.59 TFLOP/s BF16** on EMR. For router, absorption and gathered attention, model time is `max(unique logical bytes / triad bandwidth, GEMM FLOPs / matching dtype rate)`. Count two FLOPs per multiply-add; attention includes both contractions and counts the fixture's shared KV input once. For the other eight panels, the line is **only** useful input/output bytes divided by triad bandwidth, not a compute ceiling. The model excludes temporary traffic, conversion, selection, validation and dispatch. Logical bytes are not DRAM-counter measurements.

**What to investigate first.** Expert combine at M=8 takes **679 µs** native versus **205 µs** baseline, despite a byte model of just **3.56 µs**. At M=64 the same candidate takes **470 µs** versus **11,102 µs** baseline. Test serial versus threaded combine around M=8 before changing dispatch. For MLA absorption at M=64, native takes **6.39 ms**, baseline **6.77 ms**, and the model gives **0.125 ms**. Time the identical strided BF16 batched GEMM without the wrapper, then add validation back; this separates a shape/layout limitation from wrapper cost.

**Qualification still pending.** The calibration was a separate run, not a shape-matched measurement on every timing node. Do not read the gap as recoverable speedup. For credible efficiency percentages we need matched-node, matched-thread streamed and resident measurements: exact-layout GEMM for the contractions; copy/gather, conversion and dispatch measurements for the other paths. Warm timings need a separate cache-resident reference, not the triad line.

[Absolute timings, work counts and model times (CSV)](plots/glm5/roofline_cold.csv) · [Work formulas, source hashes and renderer](../plugin/validate/plot_glm5_roof.py). Run `python3 -B plugin/validate/plot_glm5_roof.py` to render from the CSV; pass the campaign reference-probes directory to regenerate it from the pinned jobs.

## Q1 / Q2 / Q3 Roofline Gap Audit (all 17 families)

Every one of the **17 GLM-5.3-Flash kernel families** is audited below against the mandatory Q1 / Q2 / Q3 roofline reporting contract ([standalone-kernel-optimization-playbook.md](standalone-kernel-optimization-playbook.md), `.agents/skills/shared/roofline-validation/SKILL.md`), with **all 17 families (rows 1–17)** explicitly answered in Q1, Q2, and Q3 directly from the committed measurement CSVs.

**Calibration & Audit Scope (committed CSVs, zero guessed work counts):**
- **Machine ceilings (EMR job `406478`, verbatim in [roofline_cold.csv](plots/glm5/roofline_cold.csv)):** streaming triad memory bandwidth = **`184.04 GB/s`**; FP32 library GEMM = **`3,289.66 GFLOP/s`** (`3.29 TFLOP/s`, **FP32 ridge AI = `17.87 FLOP/byte`**); BF16 library GEMM = **`17,593.83 GFLOP/s`** (`17.59 TFLOP/s`, **BF16 ridge AI = `95.60 FLOP/byte`**). EMR (`Xeon Platinum 8592+`) has no native AMX FP8 tile instruction, so packed FP8 linear (`native-linear`) dequantizes to BF16 and is gated against the **BF16 ceiling (`17,593.83 GFLOP/s`, ridge `95.60 FLOP/byte`)**. *(For full-node 64-core/128-core E2E rooflines, see [machine_constants_emr.json](../plugin/validate/results/machine_constants_emr.json) and [glm5-end-to-end-performance.md](glm5-end-to-end-performance.md); the 17 standalone CSVs below were all timed at the 16-worker wave configuration matching job `406478`.)*
- **Whole-caller completeness (explicitly flagged, never guessed):** **0 of 17 families** currently have a verified whole-caller FLOPs + DRAM-counter byte ceiling. **6 of 17 families** have committed GEMM FLOPs and unique logical bytes (`roofline_cold.csv`, `starting_baselines.csv`, `kda_grid_409001.csv`); **11 of 17 families** have **bytes-only** provisional models (`gemm_flops = 0` in the committed CSVs) and their enclosing whole-caller FLOPs/bytes remain **pending**.

### Q1 — Compute Roofline Audit (all 17 families: achieved GFLOP/s, compute gap, root cause, and fixes)

All **17 kernel families** are listed below. The **6 GEMM-modeled families** report exact achieved `GFLOP/s`, `%` of dtype ceiling, and `×` gap directly from the committed CSVs; the **11 non-GEMM / bytes-only families** explicitly report `N/A (0 committed GEMM FLOPs)` with whole-caller FLOPs flagged as pending rather than guessed, along with their Q1(b) gap diagnosis and Q1(c) compute-path fix.

| # | Family (CSV scope) | Compute dtype & ceiling | Q1(a) Achieved GFLOP/s (`M=1` / `M=32` / `M=64`) | Q1(a) % of ceiling & gap (`M=1` / `M=32` / `M=64`) | Q1(b) Reason for compute gap | Q1(c) Concrete mechanisms to reduce gap |
|---:|---|---|---:|---:|---|---|
| 1 | **Packed linear** (`native-linear`) — `block64` (`starting_baselines.csv`, job `406483`) | FP8→BF16 AMX (`17,593.8 GFLOP/s`) | `91.9` / `2081.2` / `2627.3` | `0.52%` (191.5×) / `11.83%` (8.5×) / `14.93%` (6.7×) | M=1–32 is BW-bound (`AI=2.00–63.15 < 95.60`); at M=64 (`AI=124.66 > 95.60`) crosses into compute-bound, where per-block FP8→BF16 dequant, small-M tile underfill, and 16-worker cap leave a 6.7× compute gap. | Fuse FP8→BF16 dequant into L1-contiguous BRGEMM (`lda=BK=128`), scale to socket-local TP2 (`32t/rank`, local DRAM), and specialize M=1–8 AVX-512 vs. M≥16 AMX-BF16. |
| 2 | **Activation + FP8 quantization** (`clamped-activation-quantization`) — `adaptive` (`starting_baselines.csv`, job `406473`) | FP32/BF16→FP8 elementwise (`0` GEMM FLOPs; whole-caller pending) | N/A (`0` GEMM FLOPs) | N/A (bytes-only; whole-caller pending) | Not GEMM-compute-bound: non-GEMM elementwise clamp + SiLU + multiply + block-128 FP8 quant (low FLOP/byte); wall time is governed by fixed call/alloc latency at M=1–8 and cache/vector throughput at M=32–64. | Already AVX-512 vectorized (`9.92–83.02×` speedup); further reduction comes from fusing directly into the preceding `gate_up` GEMM epilogue rather than standalone FLOP optimization. |
| 3 | **MoE router (retained donor)** (`moe-router`) — `router` subgraph (`roofline_cold.csv`, job `407574`) | FP32 (`3,289.7 GFLOP/s`) | `4.8` / `58.4` / `108.7` | `0.15%` (685.6×) / `1.77%` (56.4×) / `3.30%` (30.3×) | M=1–32 is BW/latency-bound (`AI=0.50–15.15 < 17.87`) with narrow `N=288` experts and top-k/group-selection + wrapper overhead; at M=64 (`AI=28.77 > 17.87`) dispatch and selection still dominate (30.3× gap). | Keep retained native donor; fuse FP32 GEMM with sigmoid/bias/group-topk in a single AVX-512 pass and avoid 16-thread OpenMP fork-join at M≤8. |
| 4 | **Expert gather + combine** (`expert-group-gather-combine`) — `combine` subgraph (`roofline_cold.csv`, job `407575`) | BF16/FP32 weighted reduction (`0` GEMM FLOPs; full MoE FFN FLOPs pending) | N/A (`0` GEMM FLOPs) | N/A (bytes-only; whole-caller pending) | Not GEMM-compute-bound: isolated `combine` is a pure weighted gather/accumulate (`AI≈0`); wall time is dominated by OpenMP fork-join inversion at M=8 (`679 µs`) and memory scatter/gather. | Use serial AVX-512 accumulation for M≤8 and collapse routed + shared expert GEMMs and combine into 2 parallel regions/layer (`moe_parexp`, shipped in E2E D4). |
| 5 | **KDA convolution + gates** (`kda-convolution-gates`) — `decode_strided_selected` (`starting_baselines.csv`, job `406498`) | FP32/BF16 conv + nonlinear gates (`0` GEMM FLOPs; whole-caller pending) | N/A (`0` GEMM FLOPs) | N/A (bytes-only; whole-caller pending) | Not GEMM-compute-bound: 3-tap depthwise convolution + exp/sigmoid gate arithmetic is memory-streaming and transcendental-bound on 8.7–556 MB of state rather than AMX/GEMM-bound. | Vectorize AVX-512 exp/sigmoid gates, fuse 3-tap conv + state commit in a single pass over each pool slot, and shard 32 heads/rank across dual sockets (TP2). |
| 6 | **KDA decode recurrence** (`kda-decode-recurrence`) — layer-0 `decode` caller (`kda_grid_409001.csv`, job `408912`) | BF16 (`17,593.8 GFLOP/s`) | `36.2` / `203.7` / `343.6` | `0.21%` (486.2×) / `1.16%` (86.4×) / `1.95%` (51.2×) | Strictly BW-bound across all M (`AI=0.97–21.20 < 95.60`) streaming 275 MB of 7 BF16 projection weights + per-token FP32 state; sequential per-projection calls and non-GEMM conv/recurrence/norm inflate wall time. | Fuse the 4 KDA BF16 input projections (`qkv+b+f_a+g_a`), shard 32 heads/rank on socket-local TP2 (realized in E2E D5–D6), and keep state update inside one C++ OpenMP region. |
| 7 | **KDA prefill** (`kda-prefill-chunk`) — layer-0 `fresh` caller (`kda_grid_409001.csv`, job `408621`) | BF16 (`17,593.8 GFLOP/s`) | `13.7` / `79.0` / `151.2` | `0.08%` (1288.3×) / `0.45%` (222.7×) / `0.86%` (116.3×) | BW-bound on nominal GEMM AI (`AI=0.98–63.01 < 95.60`), but actual latency is dominated by serial chunk recurrence, state staging, and 16-worker OpenMP contention on small chunk sub-problems. | Scope prefill recurrence to 4 workers (proven `4.29×` recovery in job `409937`: `294.6 → 68.3 ms` at M=32), pack contiguous V/K tiles without breaking FP32 stride parity, and fuse input projections. |
| 8 | **Sigmoid-gated RMSNorm** (`sigmoid-gated-rmsnorm`) — `gated_norm_fused_serial` (`starting_baselines.csv`, job `406518`) | FP32/BF16 reduction + sigmoid (`0` GEMM FLOPs; whole-caller pending) | N/A (`0` GEMM FLOPs) | N/A (bytes-only; whole-caller pending) | Not GEMM-compute-bound: isolated RMSNorm + sigmoid gate has tiny arithmetic per row; M≥8 jumps 37× (`45 µs → 1.67 ms`) from OpenMP fork-join / ATen staging overhead, not FP32 ALU saturation. | Run zero-ATen AVX-512 serial for M≤8 and `num_threads(min(M,8))` row-parallel for M>8; fuse into the KDA recurrence epilogue (`kda_gated_norm_tp` in E2E D6–D9). |
| 9 | **mHC pre / post** (`mhc-pre-post`) — `mixed_norm` subgraph (`roofline_cold.csv`, job `407576`) | FP32 Sinkhorn + RMSNorm (`0` GEMM FLOPs; whole-caller pending) | N/A (`0` GEMM FLOPs) | N/A (bytes-only; whole-caller pending) | Not GEMM-compute-bound: 20-step iterative Sinkhorn + 4-stream mix/norm is latency-bound by ATen temporary allocations and OpenMP barriers (`96 µs → 6.39 ms` at M=32). | Use zero-ATen AVX-512 C++ (`mhc_pre_v2` / `mhc_post_v2`, shipped in E2E D7) with in-register Sinkhorn, pure serial at M=1, and `num_threads(min(M,8))` row-parallel at M>1. |
| 10 | **MLA absorption / expansion** (`mla-absorption-expansion`) — `absorb` subgraph (`roofline_cold.csv`, job `407577`) | BF16 (`17,593.8 GFLOP/s`) | `23.3` / `86.6` / `167.9` | `0.13%` (755.0×) / `0.49%` (203.2×) / `0.95%` (104.8×) | BW-bound (`AI=0.99–46.55 < 95.60`) on 64-head strided batched GEMM (`256×512`); M≥8 hits a ~6.3 ms plateau (51–66× model gap) from strided BMM fallback and OpenMP barrier overhead. | Replace strided `torch.bmm` with a single-region AVX-512/BRGEMM head-parallel kernel (`mla_bmm_heads_tp2`, shipped in E2E D9) and prepack absorption/expansion weights per head. |
| 11 | **Indexer projection + rotation** (`index-projection-norm-rotation`) — `rotate` subgraph (`roofline_cold.csv`, job `407578`) | FP32/BF16 RoPE (`0` GEMM FLOPs in `rotate`; enclosing `wq`/`wk` GEMM FLOPs pending) | N/A (`0` GEMM FLOPs) | N/A (bytes-only; whole-caller pending) | Not GEMM-compute-bound in the timed `rotate` subgraph: sub-800 KB working set is dominated by OpenMP fork-join cliff (`109 µs → 5.89 ms`) and per-head strided RoPE indexing. | Fuse QK-norm + RoPE in one zero-alloc AVX-512 pass capped at `num_threads(min(M,8))`, and pack enclosing `[wk; compress_gate]` projection into one GEMM (E2E D8). |
| 12 | **Pooled compression + write** (`pooled-compression-cache-write`) — `compress` subgraph (`roofline_cold.csv`, job `407579`) | FP32/BF16 pool + quant (`0` GEMM FLOPs in `compress`; whole-caller pending) | N/A (`0` GEMM FLOPs) | N/A (bytes-only; whole-caller pending) | Not GEMM-compute-bound: tiny 5–207 KB subgraph is flat at `2.06–2.79 ms` across M=1–64 due to wrapper, masked scatter, and OpenMP barrier latency. | Eliminate ATen wrapper and fuse masked pool compression + ring cache write into a single serial/low-thread AVX-512 C++ kernel (`kpool_decode_update_tp2`, shipped in E2E D9). |
| 13 | **Pooled scoring + selection** (`pooled-score-select-tail`) — `tail` subgraph (`roofline_cold.csv`, job `407580`) | FP32/int64 top-k & tail append (`0` GEMM FLOPs in `tail`; enclosing scorer GEMM FLOPs pending) | N/A (`0` GEMM FLOPs) | N/A (bytes-only; whole-caller pending) | Not GEMM-compute-bound in `tail`: comparison/selection control-flow and M≥16 OpenMP dispatch cliff (`26.5 → 456 µs`) dominate over floating-point arithmetic. | Use serial AVX-512 partial selection below M=16 and fuse pooled scoring + causal tail append + physical token remap (`3.68×` caller speedup proven in job `409939`). |
| 14 | **Latent KV pack / read** (`latent-kv-pack-read`) — `pack` subgraph (`roofline_cold.csv`, job `407581`) | BF16→FP8 quant/pack (`0` GEMM FLOPs; whole-caller pending) | N/A (`0` GEMM FLOPs) | N/A (bytes-only; whole-caller pending) | Not GEMM-compute-bound: pure per-row max-abs scale + FP8 quantization/packing on 1.6–99 KB; call dispatch and scattered slot writes dominate. | Vectorize FP8 pack with AVX-512 and fuse directly into the MLA decode/extend kernel (`mla_decode_dense_tp2` in E2E D8) to remove the standalone launch. |
| 15 | **Selected latent attention** (`selected-latent-attention`) — `attend` subgraph (`roofline_cold.csv`, job `407582`) | FP32 (`3,289.7 GFLOP/s`) | `14.3` / `15.1` / `15.0` | `0.44%` (229.3×) / `0.46%` (218.5×) / `0.46%` (219.5×) | Nominally compute-bound at every M (`AI=85.44–249.18 > 17.87`), yet stalls at a flat `14.35–15.07 GFLOP/s` (`0.46%` FP32 ceiling, `218–229×` gap) due to unvectorized per-token FP32 gather-attention and scalar softmax loops. | Use AVX-512 online-softmax MQA with fused FP8 KV dequant (`mla_decode_dense_tp2` in E2E D8) and batched head-parallel dispatch (`4.29×` proven in job `409939` for fresh RadixAttention). |
| 16 | **Embedding / final head** (`norm-embedding-final-contraction`) — `contract` subgraph (`roofline_cold.csv`, job `407583`) | BF16 4-stream sum (`0` GEMM FLOPs in `contract`; enclosing 154,880-col vocab GEMM FLOPs pending) | N/A (`0` GEMM FLOPs) | N/A (bytes-only; whole-caller pending) | Not GEMM-compute-bound in `contract`: simple 4-stream reduction (`41 KB–2.62 MB`) plateaus at `399–431 µs` from OpenMP barrier + ATen dispatch; enclosing vocab head is BW-bound at small M. | Run serial AVX-512 for M≤8 and fuse contraction + final RMSNorm; for the enclosing vocab head, remove the duplicate BF16 logit scan (`1.18–1.37×`, jobs `409918–409920`) and shard LM head on TP2. |
| 17 | **State pool + metadata** (`state-pool-metadata`) — `allocate` subgraph (`roofline_cold.csv`, job `407573`) | Integer index math (`0` FLOPs — non-floating-point) | N/A (`0` GEMM FLOPs) | N/A (bytes-only; whole-caller pending) | Not compute-bound: zero floating-point operations and 32 B–2.2 KB of int64 indices; 100% Python/ATen dispatch and tensor allocation latency (`24.3–27.1 µs`). | No FLOP optimization applicable; hoist allocation out of the layer loop into preallocated host buffers or fold into C++ runtime prepare. |

### Q2 — Memory-Bandwidth Roofline Audit (all 17 families: achieved GB/s, BW gap, AI vs. ridge AI, root cause, and fixes)

All **17 families** are evaluated against the committed EMR triad ceiling (**`184.04 GB/s`**) using the exact `logical_bytes` committed in `roofline_cold.csv` and `plot_glm5_panels.py`. Machine ridge AI is **`17.87 FLOP/byte`** (FP32) and **`95.60 FLOP/byte`** (BF16 / FP8→BF16). Where logical bytes fit inside L1/L2 cache (`< 5.3 MB`), nominal DRAM triad is the **wrong operative ceiling** and the kernel is classified as latency/cache-bound rather than DRAM-BW-bound.

| # | Family | Logical bytes (`M=1` / `M=32`) | Q2(a) Achieved BW GB/s (`M=1` / `M=32` / `M=64`) | Q2(a) BW % & gap vs. 184.04 GB/s (`M=1` / `M=32`) | Q2(a) Achieved AI vs. ridge (`M=1` / `M=32` / `M=64`) | Whole-caller status | Q2(b) Reason for BW gap | Q2(c) Concrete mechanisms to reduce gap |
|---:|---|---:|---:|---:|---:|---|---|---|
| 1 | **Packed linear** (`native-linear`) | `50.36 MB` / `51.01 MB` | `45.97` / `32.96` / `21.08` | `24.98%` (4.0×) / `17.91%` (5.6×) | `2.00` / `63.15` / `124.66` vs. `95.60` | Single shape 4096x12288 (7-shape caller pending) | **BW-bound (M≤32) → Compute-bound (M=64).** Highest achieved DRAM BW in the wave (`45.97 GB/s` at M=1 = 25.0% triad), but 16 workers cannot saturate EMR's 8-channel DDR5 and FP8→BF16 unpack + cross-socket NUMA traffic cap BW. | Pin socket-local TP2 (`numactl -N0/-N1`, 32t/rank), prepack FP8 weights into VNNI/tile layout, and keep L1-contiguous BRGEMM (`lda=BK=128`). |
| 2 | **Activation + FP8 quantization** (`clamped-activation-quantization`) | `10.3 KB` / `329.7 KB` | `0.51` / `2.58` / `3.17` | `0.28%` (363.5×) / `1.40%` (71.3×) | `0` (bytes-only) | Pending (bytes-only; width-2048 isolated) | **Latency-bound (cache-resident; 10–659 KB).** Working set fits in L1/L2; nominal DRAM triad is the wrong operative ceiling. Fixed call/alloc latency dominates M=1–8 (`20–36 µs`), and serial/parallel switching limits M=32–64. | Fuse directly into the preceding `gate_up` GEMM epilogue so the intermediate BF16/FP8 buffer is never written to memory; keep serial AVX-512 below the parallel crossover. |
| 3 | **MoE router (retained donor)** (`moe-router`) | `4.73 MB` / `4.98 MB` | `9.62` / `3.85` / `3.78` | `5.22%` (19.1×) / `2.09%` (47.8×) | `0.50` / `15.15` / `28.77` vs. `17.87` | Pending (subgraph only) | **Latency/BW-bound (M≤32) → Compute-bound (M=64).** Only 4.7–5.2 MB logical bytes (fits in L2/L3); achieved `3.78–9.62 GB/s` is gated by small-N `288`-expert FP32 GEMM dispatch and sigmoid/group-topk selection overhead. | Fuse router GEMM + bias + group-topk into one serial/low-thread AVX-512 kernel; avoid 16-thread fork-join for M≤8. |
| 4 | **Expert gather + combine** (`expert-group-gather-combine`) | `81.9 KB` / `2.62 MB` | `3.19` / `3.67` / `11.16` | `1.73%` (57.7×) / `2.00%` (50.1×) | `0` (bytes-only) | Pending (subgraph only) | **Latency-bound (M≤32) → Cache/BW-bound (M=64).** Only 82 KB–5.24 MB logical bytes; M=8 hits an OpenMP fork-join inversion (`679 µs`, `0.96 GB/s`, `0.30×` vs. ref) before scaling to `11.16 GB/s` at M=64. | Use serial AVX-512 combine for M≤8 and collapse routed+shared expert gather/GEMM/combine into 2 parallel regions/layer (`moe_parexp`, shipped in E2E D4). |
| 5 | **KDA convolution + gates** (`kda-convolution-gates`) | `8.68 MB` / `277.87 MB` | `3.53` / `24.39` / `30.96` | `1.92%` (52.1×) / `13.25%` (7.5×) | `0` (bytes-only) | Pending (bytes-only; conv+state decode) | **Latency-bound (M=1) → BW-bound (M≥8, 69–556 MB).** Scales from `3.53 GB/s` (M=1, 8.7 MB) to `30.96 GB/s` (M=64, 555.7 MB = 16.8% triad); strided pool reads/writes, FP32 nonlinear gates, and 16-worker cap limit streaming BW. | Shard 32 heads/rank across dual sockets (TP2), vectorize AVX-512 exp/sigmoid gates, and fuse 3-tap conv + state commit in one pass over the pool slot. |
| 6 | **KDA decode recurrence** (`kda-decode-recurrence`) | `283.93 MB` / `553.12 MB` | `37.33` / `12.79` / `16.21` | `20.28%` (4.9×) / `6.95%` (14.4×) | `0.97` / `15.92` / `21.20` vs. `95.60` | Partial (7 BF16 proj + pool; conv/recurrence/norm omitted) | **BW-bound (284–831 MB).** Streams 275 MB BF16 weights + FP32 state; achieved `37.33 GB/s` at M=1 (20.3% triad) drops to `12.79–16.21 GB/s` at M=8–64 as non-GEMM state/gate passes and multi-call barriers grow. | Fuse the 4 BF16 input projections (`qkv+b+f_a+g_a`), shard across TP2 local DRAM (2× aggregate BW), and fuse recurrence + gated norm in C++. |
| 7 | **KDA prefill** (`kda-prefill-chunk`) | `279.59 MB` / `279.59 MB` | `13.87` / `2.51` / `2.40` | `7.54%` (13.3×) / `1.36%` (73.4×) | `0.98` / `31.50` / `63.01` vs. `95.60` | Partial (7 BF16 proj + pool; conv/recurrence/norm omitted) | **BW-bound (nominal) / Latency-contention-bound.** Streams 280 MB weights, but achieved `2.40–13.87 GB/s` (1.3–7.5% triad) because serial chunk recurrence and 16-worker OpenMP contention dominate over DRAM streaming. | Use 4-worker scoped prefill (`4.29×` in job `409937`), fuse input projections, and tile chunk state in L2 cache so state is not round-tripped to DRAM. |
| 8 | **Sigmoid-gated RMSNorm** (`sigmoid-gated-rmsnorm`) | `49.4 KB` / `1.57 MB` | `1.09` / `0.88` / `1.38` | `0.59%` (169.1×) / `0.48%` (210.1×) | `0` (bytes-only) | Pending (bytes-only; isolated norm) | **Latency-bound (cache-resident; 49 KB–3.15 MB).** Working set fits in L2; M=1 runs in `45.4 µs` (`1.09 GB/s`) then jumps 37× to `1.67 ms` at M=8 (`0.24 GB/s`) from OpenMP fork-join / ATen staging overhead. | Run zero-ATen serial AVX-512 for M≤8 and row-parallel `num_threads(min(M,8))` for M>8; fuse into the KDA recurrence epilogue (`kda_gated_norm_tp` in E2E D6–D9). |
| 9 | **mHC pre / post** (`mhc-pre-post`) | `81.9 KB` / `2.37 MB` | `0.85` / `0.37` / `0.74` | `0.46%` (215.5×) / `0.20%` (496.7×) | `0` (bytes-only) | Pending (subgraph only) | **Latency-bound (cache-resident; 82 KB–4.73 MB).** Fits in L2; jumps from `96 µs` (M=1) to `6.39 ms` (M=32, `0.37 GB/s`) due to iterative 20-step Sinkhorn, ATen temporary allocations, and 16-worker OpenMP barriers. | Replace with zero-ATen AVX-512 C++ (`mhc_pre_v2` / `mhc_post_v2`, shipped in E2E D7): pure serial at M=1, `num_threads(min(M,8))` row-parallel at M>1. |
| 10 | **MLA absorption / expansion** (`mla-absorption-expansion`) | `16.88 MB` / `19.92 MB` | `23.44` / `3.21` / `3.61` | `12.74%` (7.9×) / `1.75%` (57.3×) | `0.99` / `26.95` / `46.55` vs. `95.60` | Pending (subgraph only) | **BW-bound (M=1) → Overhead/strided-BMM-bound (M≥8).** Reads 16.9–23.1 MB weights (`23.44 GB/s` at M=1 = 12.7% triad), then collapses to `2.78–3.61 GB/s` at M=8–64 due to strided 64-head `bmm` dispatch and barrier overhead. | Use single-region head-parallel AVX-512/BRGEMM (`mla_bmm_heads_tp2`, shipped in E2E D9) and prepack per-head weights contiguously. |
| 11 | **Indexer projection + rotation** (`index-projection-norm-rotation`) | `12.4 KB` / `397.3 KB` | `0.11` / `0.07` / `0.13` | `0.06%` (1611.9×) / `0.04%` (2727.5×) | `0` (bytes-only) | Pending (subgraph only) | **Latency-bound (cache-resident; 12–795 KB).** Tiny working set (`0.07–0.13 GB/s`, `1,377–2,728×` nominal triad gap); jumps `109 µs → 5.89 ms` at M=1→32 from OpenMP fork-join + per-head strided RoPE. | Fuse QK-norm + RoPE into one zero-alloc AVX-512 pass over head rows; keep serial at small M and use packed `[wk; compress_gate]` projection (E2E D8). |
| 12 | **Pooled compression + write** (`pooled-compression-cache-write`) | `5.3 KB` / `104.6 KB` | `0.00` / `0.05` / `0.07` | `0.00%` (72198.6×) / `0.02%` (4017.2×) | `0` (bytes-only) | Pending (subgraph only) | **Latency-bound (cache-resident; 5.3–207 KB).** Flat `2.06–2.79 ms` across M=1–64 (`0.003–0.074 GB/s`, `2,483–72,199×` gap); almost 100% wrapper, mask-scatter, and OpenMP barrier latency. | Eliminate Python/ATen wrapper and fuse masked pool compression + ring write into a single serial/low-thread C++ kernel (`kpool_decode_update_tp2` in E2E D9). |
| 13 | **Pooled scoring + selection** (`pooled-score-select-tail`) | `16.4 KB` / `524.8 KB` | `0.62` / `1.15` / `2.24` | `0.34%` (297.1×) / `0.63%` (159.9×) | `0` (bytes-only) | Pending (subgraph only) | **Latency-bound (cache-resident; 16 KB–1.05 MB).** Stays `26.5–39.6 µs` at M=1–8 (`0.62–3.32 GB/s`), then jumps 12× to `456–469 µs` at M=16–64 from OpenMP dispatch + top-k selection overhead. | Keep serial AVX-512 partial-sort/topk below M=16, fuse scoring + causal tail append + physical remap (proven `3.68×` caller gain in job `409939`). |
| 14 | **Latent KV pack / read** (`latent-kv-pack-read`) | `1.6 KB` / `49.7 KB` | `0.02` / `0.20` / `0.13` | `0.01%` (8309.1×) / `0.11%` (899.2×) | `0` (bytes-only) | Pending (subgraph only) | **Latency-bound (cache-resident; 1.6–99 KB).** Tiny per-token KV slot (`0.02–0.20 GB/s`, `899–8,309×` gap); dominated by ATen call overhead, per-row scale calculation, and scattered slot writes. | Fuse FP8 KV pack/write directly into the MLA decode/extend kernel (`mla_decode_dense_tp2` in E2E D8) so no separate pack call is dispatched. |
| 15 | **Selected latent attention** (`selected-latent-attention`) | `394.2 KB` / `4.46 MB` | `0.17` / `0.06` / `0.06` | `0.09%` (1096.1×) / `0.03%` (2956.3×) | `85.44` / `241.83` / `249.18` vs. `17.87` | Pending (subgraph only) | **Compute/implementation-bound (394 KB–8.65 MB).** Nominally compute-bound (`AI=85.4–249.2 > 17.87`), so low BW (`0.06–0.17 GB/s`) reflects the 218× compute stall in the unvectorized FP32 gather-attention loop. | Vectorize QK^T and PV with AVX-512/AMX online softmax + fused FP8 KV dequant (`mla_decode_dense_tp2` in D8; `4.29×` fresh attention dispatch in job `409939`). |
| 16 | **Embedding / final head** (`norm-embedding-final-contraction`) | `41.0 KB` / `1.31 MB` | `1.17` / `3.13` / `6.08` | `0.63%` (157.9×) / `1.70%` (58.7×) | `0` (bytes-only) | Pending (subgraph only) | **Latency-bound (cache-resident; 41 KB–2.62 MB).** 4-stream contraction fits in L2 (`35.1 µs` at M=1 → `399–431 µs` plateau at M=8–64, `0.82–6.08 GB/s`) due to OpenMP barrier + ATen dispatch; full vocab head (`154,880` cols) is BW-bound in enclosing caller. | Run serial AVX-512 at M≤8 and fuse 4-stream contraction + final RMSNorm; for the enclosing vocab head, remove duplicate BF16 logit scan (`1.18–1.37×` proven in jobs `409918–409920`) and shard LM head on TP2. |
| 17 | **State pool + metadata** (`state-pool-metadata`) | `32 B` / `1.1 KB` | `0.00` / `0.04` / `0.08` | `0.00%` (140866.6×) / `0.02%` (4283.5×) | `0` (bytes-only) | Pending (subgraph only) | **Pure latency/dispatch-bound (32 B–2.2 KB).** Flat `24.3–27.1 µs` across M=1–64 (`0.001–0.084 GB/s`, `2,194–140,867×` nominal gap); zero arithmetic and negligible bytes — 100% Python/ATen call + tensor allocation latency. | Hoist slot allocation out of per-layer forward into a preallocated host buffer or fuse metadata bookkeeping into the C++ runtime prepare step. |

### Q3 — Latency-Bound Kernel Audit (all 17 families: explicit verdict, root cause, and elimination mechanisms)

A kernel is **latency-bound** when its wall time is governed neither by the compute ceiling (Q1) nor by streaming DRAM bandwidth (Q2), but by fixed per-call dispatch, tensor allocation, OpenMP fork-join barriers, selection/control-flow, or serial recurrence. Every one of the **17 families** is classified explicitly below (`11 Yes`, `3 Partial`, `3 No`):

| # | Family (committed scope) | Latency-bound? | Observed latency (`M=1` → `M=8` → `M=32` → `M=64`) | WHY latency-bound (or why not) | Concrete mechanisms to eliminate or mitigate latency |
|---:|---|---|---|---|---|
| 1 | **Packed linear** (`native-linear`) | **No** (BW-bound `M≤32`; compute-bound `M=64`) | `1,095.7 µs → 1,197.7 µs → 1,547.7 µs → 2,452.1 µs` | Streams 50.4–51.7 MB weights (`1.10–2.45 ms`, up to `45.97 GB/s` and `2,627 GFLOP/s`). Latency is NOT the primary bound, though sequential per-expert launches in MoE layers add OpenMP barrier cost. | In enclosing MoE layers, flatten all active experts into 2 `at::parallel_for` regions (`moe_parexp`, shipped in E2E D4) and pin socket-local TP2 (`GOMP_SPINCOUNT=3000`). |
| 2 | **Activation + FP8 quantization** (`clamped-activation-quantization`) | **Yes** (cache-resident; `M=1–8` dispatch/alloc-bound) | `20.4 µs → 36.2 µs → 127.7 µs → 208.2 µs` | 10–659 KB fits in L1/L2; `20.4 µs` at M=1 (`363.5×` nominal model gap) is dominated by fixed call + output-buffer allocation latency even after `29×` fusion. | Fuse clamp + SiLU + multiply + block-128 FP8 quant directly into the `gate_up` GEMM epilogue to eliminate the launch and intermediate tensor entirely. |
| 3 | **MoE router (retained donor)** (`moe-router`) | **Yes** (`M=1–32`; small-N dispatch + selection) | `491.7 µs → 635.4 µs → 1,293.6 µs → 1,389.4 µs` | `N=288` FP32 GEMM + sigmoid + group-topk takes `491.7–635.4 µs` at M=1–8 vs. `25.7 µs` byte floor (`19–24×` gap) due to small-N GEMM dispatch, top-k control-flow, and 16t barriers. | Fuse FP32 router GEMM with bias/sigmoid/group-topk in one serial/low-thread AVX-512 kernel without 16-worker OpenMP fork-join. |
| 4 | **Expert gather + combine** (`expert-group-gather-combine`) | **Yes** (`M=1–32`; OpenMP fork-join inversion at `M=8`) | `25.7 µs → 679.2 µs → 713.6 µs → 469.7 µs` | 82 KB–5.24 MB working set; native is `0.30×` slower than reference at M=8 (`679 vs. 205 µs`) because waking 16 OpenMP threads costs more than 655 KB of combine work. | Force serial AVX-512 combine for M≤8; better yet, eliminate standalone combine by fusing routed+shared experts into 2 parallel regions/layer (`moe_parexp` in E2E D4). |
| 5 | **KDA convolution + gates** (`kda-convolution-gates`) | **Partial** (`M=1` only; BW-bound for `M≥8`) | `2,459.2 µs → 7,267.9 µs → 11.39 ms → 17.95 ms` | At M=1 (8.7 MB), `2.46 ms` (`3.53 GB/s`, `52×` gap) reflects per-head strided dispatch and barrier overhead; by M=32–64 (278–556 MB) it transitions to streaming BW (`24.4–31.0 GB/s`). | Fuse 3-tap conv + gates + state commit into a single C++ OpenMP pass (`kda_decode_tp`) and keep thread count bounded at M=1. |
| 6 | **KDA decode recurrence** (`kda-decode-recurrence`) | **No** (BW-bound across `M=1–64`; secondary multi-call barrier overhead) | `7,605.9 µs → 24.34 ms → 43.23 ms → 51.27 ms` | Streams 284–831 MB of BF16 weights + FP32 state (`7.61–51.27 ms`, `37.33 GB/s` at M=1). Primary bound is DRAM weight/state streaming, though 7 separate projections add per-call barriers. | Fuse the 4 BF16 input projections (`qkv+b+f_a+g_a`) into one GEMM (E2E D5) and shard 32 heads/rank on socket-local TP2 (E2E D6). |
| 7 | **KDA prefill** (`kda-prefill-chunk`) | **Partial — Yes (contention/recurrence latency)** | `20.15 ms → 90.09 ms → 111.51 ms → 116.48 ms` | Streams 280 MB weights, but `20.2–116.5 ms` (`2.40–13.87 GB/s`, `59–77×` gap at M=8–64) is dominated by serial chunk recurrence dependencies and 16-worker OpenMP contention. | Scope prefill recurrence to 4 workers (proven `4.29×` recovery in job `409937`: `294.6 → 68.3 ms` at M=32) and fuse input projections. |
| 8 | **Sigmoid-gated RMSNorm** (`sigmoid-gated-rmsnorm`) | **Yes** (cache-resident; 37× OpenMP cliff at `M=8`) | `45.4 µs → 1,668.6 µs → 1,796.1 µs → 2,281.8 µs` | 49 KB–3.15 MB fits in L2; jumps from `45.4 µs` (M=1) to `1.67 ms` (M=8, `780.5×` gap) from OpenMP fork-join and ATen staging overhead. | Use zero-ATen serial AVX-512 for M≤8 and row-parallel `num_threads(min(M,8))` for M>8; fuse into the KDA recurrence epilogue (`kda_gated_norm_tp`). |
| 9 | **mHC pre / post** (`mhc-pre-post`) | **Yes** (cache-resident; 67× barrier/alloc cliff `M=1→32`) | `96.0 µs → 589.5 µs → 6,390.8 µs → 6,401.0 µs` | 82 KB–4.73 MB fits in L2; jumps `96.0 µs → 6.39 ms` (`496.7×` gap at M=32) due to ATen temporary allocations, 16-worker OpenMP barriers, and serial 20-step Sinkhorn loop. | Zero-ATen C++ AVX-512 `mhc_pre_v2` / `mhc_post_v2` (shipped in E2E D7): pure serial at M=1, `num_threads(min(M,8))` row-parallel at M>1, in-register Sinkhorn. |
| 10 | **MLA absorption / expansion** (`mla-absorption-expansion`) | **Partial — Yes for `M≥8`** (strided-BMM barrier plateau; BW-bound at `M=1`) | `720.0 µs → 6,329.1 µs → 6,201.9 µs → 6,393.4 µs` | At M=1 (`720 µs`, `23.44 GB/s`) it streams 16.9 MB weights; at M=8–64 it hits a flat `6.20–6.39 ms` plateau (`51–66×` gap) from strided 64-head `torch.bmm` dispatch/barrier overhead. | Replace strided `torch.bmm` with single-region head-parallel AVX-512/BRGEMM (`mla_bmm_heads_tp2`, shipped in E2E D9). |
| 11 | **Indexer projection + rotation** (`index-projection-norm-rotation`) | **Yes** (cache-resident; 54× OpenMP cliff `M=1→32`) | `108.7 µs → 1,144.3 µs → 5,888.1 µs → 5,944.9 µs` | 12–795 KB fits in L2; jumps `108.7 µs → 5.89 ms` (`2,728×` gap at M=32) from OpenMP fork-join thrash and per-head strided RoPE indexing. | Fuse QK-norm + RoPE into one contiguous zero-alloc AVX-512 pass capped at `num_threads(min(M,8))` and pack `[wk; compress_gate]` (E2E D8). |
| 12 | **Pooled compression + write** (`pooled-compression-cache-write`) | **Yes** (pure wrapper/barrier latency; flat `~2.1 ms`) | `2,060.3 µs → 2,169.2 µs → 2,282.6 µs → 2,794.4 µs` | 5.3–207 KB takes a flat `2.06–2.79 ms` across M=1–64 (`72,199×` gap at M=1) — almost 100% Python/ATen wrapper, masked scatter, and OpenMP barrier latency. | Eliminate ATen wrapper and fuse masked pool compression + ring cache write into a single zero-alloc C++ kernel (`kpool_decode_update_tp2` in E2E D9). |
| 13 | **Pooled scoring + selection** (`pooled-score-select-tail`) | **Yes** (selection control-flow + 12× cliff at `M=16`) | `26.5 µs → 39.6 µs → 456.1 µs → 469.3 µs` | 16 KB–1.05 MB stays `26.5–39.6 µs` at M=1–8 then jumps to `456–469 µs` at M=16–64 due to top-k selection branches and OpenMP thread wakeup. | Keep serial AVX-512 partial selection below M=16 and fuse pooled scoring + causal tail append + physical remap (`3.68×` proven in job `409939`). |
| 14 | **Latent KV pack / read** (`latent-kv-pack-read`) | **Yes** (tiny-tensor dispatch + scattered slot writes) | `70.1 µs → 142.7 µs → 242.7 µs → 759.2 µs` | 1.6–99 KB takes `70.1–759.2 µs` (`899–8,309×` gap); sub-100 KB working set cannot amortize a standalone ATen kernel launch. | Eliminate as a standalone launch by fusing FP8 KV pack/write directly into the MLA decode/extend kernel (`mla_decode_dense_tp2` in E2E D8). |
| 15 | **Selected latent attention** (`selected-latent-attention`) | **No** (compute/implementation-bound; linear scaling `2.35 → 143.8 ms`) | `2,348.1 µs → 17.88 ms → 71.60 ms → 143.82 ms` | Scales strictly linearly with M (`2.35 → 17.88 → 71.60 → 143.82 ms` at a flat `14.3–15.1 GFLOP/s`), proving per-token unvectorized FP32 inner-loop compute — not fixed dispatch latency — is the bound. | Vectorize QK^T and PV with AVX-512 online-softmax MQA + fused FP8 KV dequant (`mla_decode_dense_tp2` in D8; `4.29×` fresh attention dispatch in job `409939`). |
| 16 | **Embedding / final head** (`norm-embedding-final-contraction`) | **Yes** (for `contract` subgraph; 11× barrier jump at `M=8`) | `35.1 µs → 399.4 µs → 418.2 µs → 430.9 µs` | 41 KB–2.62 MB fits in L2 and plateaus at `399–431 µs` for M=8–64 from OpenMP barrier + ATen dispatch (enclosing 154,880-col vocab head is BW-bound, not latency-bound). | Run serial AVX-512 at M≤8 and fuse 4-stream contraction + final RMSNorm; for the enclosing vocab head, remove duplicate BF16 logit scan (`1.18–1.37×`, jobs `409918–409920`). |
| 17 | **State pool + metadata** (`state-pool-metadata`) | **Yes** (100% dispatch/allocation latency; flat `~25 µs`) | `24.5 µs → 25.3 µs → 25.3 µs → 25.9 µs` | 32 B–2.2 KB stays flat at `24.5–25.9 µs` across 64× batch growth (`140,867×` nominal gap at M=1); zero FLOPs and negligible bytes. | Preallocate reusable host metadata buffers outside the layer loop and fold slot-index updates into the C++ runtime prepare step. |

<details><summary>Show full 4-anchor (M = 1, 8, 32, 64) Q1 / Q2 / Q3 numeric ledger computed directly from committed CSVs</summary>

| Family | M | Opt (µs) | Speedup | Bytes (MB) | FLOPs (GF) | Dtype | Ach. GFLOP/s | Compute % (Gap) | Ach. BW (GB/s) | BW % (Gap) | AI vs. Ridge | Model (µs) | Model Gap |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `native-linear` | 1 | 1,095.69 | 2.90× | 50.365 | 0.1007 | fp8->bf16 | 91.87 | 0.52% (191.5×) | 45.97 | 24.98% (4.0×) | 2.00 / 95.60 | 273.66 | 4.0× |
| `native-linear` | 8 | 1,197.70 | 2.89× | 50.511 | 0.8053 | fp8->bf16 | 672.37 | 3.82% (26.2×) | 42.17 | 22.91% (4.4×) | 15.94 / 95.60 | 274.45 | 4.4× |
| `native-linear` | 32 | 1,547.75 | 3.13× | 51.012 | 3.2212 | fp8->bf16 | 2081.23 | 11.83% (8.5×) | 32.96 | 17.91% (5.6×) | 63.15 / 95.60 | 277.17 | 5.6× |
| `native-linear` | 64 | 2,452.08 | 3.55× | 51.679 | 6.4425 | fp8->bf16 | 2627.34 | 14.93% (6.7×) | 21.08 | 11.45% (8.7×) | 124.66 / 95.60 | 366.18 | 6.7× |
| `clamped-activation-quantization` | 1 | 20.35 | 28.98× | 0.010 | 0.0000 | none | — | — | 0.51 | 0.28% (363.5×) | 0 / — | 0.06 | 363.5× |
| `clamped-activation-quantization` | 8 | 36.19 | 17.15× | 0.082 | 0.0000 | none | — | — | 2.28 | 1.24% (80.8×) | 0 / — | 0.45 | 80.8× |
| `clamped-activation-quantization` | 32 | 127.69 | 53.30× | 0.330 | 0.0000 | none | — | — | 2.58 | 1.40% (71.3×) | 0 / — | 1.79 | 71.3× |
| `clamped-activation-quantization` | 64 | 208.16 | 33.53× | 0.659 | 0.0000 | none | — | — | 3.17 | 1.72% (58.1×) | 0 / — | 3.58 | 58.1× |
| `moe-router` | 1 | 491.68 | 1.20× | 4.728 | 0.0024 | fp32 | 4.80 | 0.15% (685.6×) | 9.62 | 5.22% (19.1×) | 0.50 / 17.87 | 25.69 | 19.1× |
| `moe-router` | 8 | 635.43 | 1.28× | 4.786 | 0.0189 | fp32 | 29.70 | 0.90% (110.8×) | 7.53 | 4.09% (24.4×) | 3.94 / 17.87 | 26.00 | 24.4× |
| `moe-router` | 32 | 1,293.64 | 1.08× | 4.984 | 0.0755 | fp32 | 58.36 | 1.77% (56.4×) | 3.85 | 2.09% (47.8×) | 15.15 / 17.87 | 27.08 | 47.8× |
| `moe-router` | 64 | 1,389.38 | 1.12× | 5.248 | 0.1510 | fp32 | 108.68 | 3.30% (30.3×) | 3.78 | 2.05% (48.7×) | 28.77 / 17.87 | 45.90 | 30.3× |
| `expert-group-gather-combine` | 1 | 25.70 | 3.94× | 0.082 | 0.0000 | none | — | — | 3.19 | 1.73% (57.7×) | 0 / — | 0.45 | 57.7× |
| `expert-group-gather-combine` | 8 | 679.24 | 0.30× | 0.655 | 0.0000 | none | — | — | 0.96 | 0.52% (190.7×) | 0 / — | 3.56 | 190.7× |
| `expert-group-gather-combine` | 32 | 713.65 | 15.24× | 2.621 | 0.0000 | none | — | — | 3.67 | 2.00% (50.1×) | 0 / — | 14.24 | 50.1× |
| `expert-group-gather-combine` | 64 | 469.70 | 23.64× | 5.243 | 0.0000 | none | — | — | 11.16 | 6.06% (16.5×) | 0 / — | 28.49 | 16.5× |
| `kda-convolution-gates` | 1 | 2,459.24 | 8.44× | 8.684 | 0.0000 | none | — | — | 3.53 | 1.92% (52.1×) | 0 / — | 47.18 | 52.1× |
| `kda-convolution-gates` | 8 | 7,267.94 | 7.55× | 69.468 | 0.0000 | none | — | — | 9.56 | 5.19% (19.3×) | 0 / — | 377.46 | 19.3× |
| `kda-convolution-gates` | 32 | 11,392.59 | 7.33× | 277.873 | 0.0000 | none | — | — | 24.39 | 13.25% (7.5×) | 0 / — | 1,509.84 | 7.5× |
| `kda-convolution-gates` | 64 | 17,952.31 | 7.03× | 555.745 | 0.0000 | none | — | — | 30.96 | 16.82% (5.9×) | 0 / — | 3,019.67 | 5.9× |
| `kda-decode-recurrence` | 1 | 7,605.95 | 3.43× | 283.935 | 0.2753 | bf16 | 36.19 | 0.21% (486.2×) | 37.33 | 20.28% (4.9×) | 0.97 / 95.60 | 1,542.77 | 4.9× |
| `kda-decode-recurrence` | 8 | 24,335.91 | 3.44× | 344.719 | 2.2020 | bf16 | 90.48 | 0.51% (194.4×) | 14.17 | 7.70% (13.0×) | 6.39 / 95.60 | 1,873.05 | 13.0× |
| `kda-decode-recurrence` | 32 | 43,229.91 | 2.89× | 553.124 | 8.8080 | bf16 | 203.75 | 1.16% (86.4×) | 12.79 | 6.95% (14.4×) | 15.92 / 95.60 | 3,005.43 | 14.4× |
| `kda-decode-recurrence` | 64 | 51,274.77 | 3.22× | 830.996 | 17.6161 | bf16 | 343.56 | 1.95% (51.2×) | 16.21 | 8.81% (11.4×) | 21.20 / 95.60 | 4,515.27 | 11.4× |
| `kda-prefill-chunk` | 1 | 20,154.72 | 1.75× | 279.593 | 0.2753 | bf16 | 13.66 | 0.08% (1288.3×) | 13.87 | 7.54% (13.3×) | 0.98 / 95.60 | 1,519.18 | 13.3× |
| `kda-prefill-chunk` | 8 | 90,091.56 | 1.40× | 279.593 | 2.2020 | bf16 | 24.44 | 0.14% (719.8×) | 3.10 | 1.69% (59.3×) | 7.88 / 95.60 | 1,519.18 | 59.3× |
| `kda-prefill-chunk` | 32 | 111,510.84 | 1.48× | 279.593 | 8.8080 | bf16 | 78.99 | 0.45% (222.7×) | 2.51 | 1.36% (73.4×) | 31.50 / 95.60 | 1,519.18 | 73.4× |
| `kda-prefill-chunk` | 64 | 116,476.90 | 2.00× | 279.593 | 17.6161 | bf16 | 151.24 | 0.86% (116.3×) | 2.40 | 1.30% (76.7×) | 63.01 / 95.60 | 1,519.18 | 76.7× |
| `sigmoid-gated-rmsnorm` | 1 | 45.40 | 4.41× | 0.049 | 0.0000 | none | — | — | 1.09 | 0.59% (169.1×) | 0 / — | 0.27 | 169.1× |
| `sigmoid-gated-rmsnorm` | 8 | 1,668.63 | 7.57× | 0.393 | 0.0000 | none | — | — | 0.24 | 0.13% (780.5×) | 0 / — | 2.14 | 780.5× |
| `sigmoid-gated-rmsnorm` | 32 | 1,796.09 | 7.47× | 1.573 | 0.0000 | none | — | — | 0.88 | 0.48% (210.1×) | 0 / — | 8.55 | 210.1× |
| `sigmoid-gated-rmsnorm` | 64 | 2,281.83 | 5.89× | 3.146 | 0.0000 | none | — | — | 1.38 | 0.75% (133.5×) | 0 / — | 17.09 | 133.5× |
| `mhc-pre-post` | 1 | 95.96 | 1.41× | 0.082 | 0.0000 | none | — | — | 0.85 | 0.46% (215.5×) | 0 / — | 0.45 | 215.5× |
| `mhc-pre-post` | 8 | 589.49 | 1.04× | 0.598 | 0.0000 | none | — | — | 1.01 | 0.55% (181.4×) | 0 / — | 3.25 | 181.4× |
| `mhc-pre-post` | 32 | 6,390.85 | 0.98× | 2.368 | 0.0000 | none | — | — | 0.37 | 0.20% (496.7×) | 0 / — | 12.87 | 496.7× |
| `mhc-pre-post` | 64 | 6,401.01 | 1.01× | 4.728 | 0.0000 | none | — | — | 0.74 | 0.40% (249.2×) | 0 / — | 25.69 | 249.2× |
| `mla-absorption-expansion` | 1 | 719.98 | 1.07× | 16.876 | 0.0168 | bf16 | 23.30 | 0.13% (755.0×) | 23.44 | 12.74% (7.9×) | 0.99 / 95.60 | 91.69 | 7.9× |
| `mla-absorption-expansion` | 8 | 6,329.06 | 1.00× | 17.564 | 0.1342 | bf16 | 21.21 | 0.12% (829.6×) | 2.78 | 1.51% (66.3×) | 7.64 / 95.60 | 95.43 | 66.3× |
| `mla-absorption-expansion` | 32 | 6,201.94 | 1.00× | 19.923 | 0.5369 | bf16 | 86.56 | 0.49% (203.2×) | 3.21 | 1.75% (57.3×) | 26.95 / 95.60 | 108.25 | 57.3× |
| `mla-absorption-expansion` | 64 | 6,393.38 | 1.06× | 23.069 | 1.0737 | bf16 | 167.95 | 0.95% (104.8×) | 3.61 | 1.96% (51.0×) | 46.55 / 95.60 | 125.34 | 51.0× |
| `index-projection-norm-rotation` | 1 | 108.75 | 1.90× | 0.012 | 0.0000 | none | — | — | 0.11 | 0.06% (1611.9×) | 0 / — | 0.07 | 1611.9× |
| `index-projection-norm-rotation` | 8 | 1,144.32 | 0.81× | 0.099 | 0.0000 | none | — | — | 0.09 | 0.05% (2120.3×) | 0 / — | 0.54 | 2120.3× |
| `index-projection-norm-rotation` | 32 | 5,888.12 | 3.78× | 0.397 | 0.0000 | none | — | — | 0.07 | 0.04% (2727.5×) | 0 / — | 2.16 | 2727.5× |
| `index-projection-norm-rotation` | 64 | 5,944.91 | 3.75× | 0.795 | 0.0000 | none | — | — | 0.13 | 0.07% (1376.9×) | 0 / — | 4.32 | 1376.9× |
| `pooled-compression-cache-write` | 1 | 2,060.34 | 1.08× | 0.005 | 0.0000 | none | — | — | 0.00 | 0.00% (72198.6×) | 0 / — | 0.03 | 72198.6× |
| `pooled-compression-cache-write` | 8 | 2,169.24 | 1.53× | 0.028 | 0.0000 | none | — | — | 0.01 | 0.01% (14423.0×) | 0 / — | 0.15 | 14423.0× |
| `pooled-compression-cache-write` | 32 | 2,282.65 | 1.53× | 0.105 | 0.0000 | none | — | — | 0.05 | 0.02% (4017.2×) | 0 / — | 0.57 | 4017.2× |
| `pooled-compression-cache-write` | 64 | 2,794.37 | 1.49× | 0.207 | 0.0000 | none | — | — | 0.07 | 0.04% (2483.2×) | 0 / — | 1.13 | 2483.2× |
| `pooled-score-select-tail` | 1 | 26.45 | 4.38× | 0.016 | 0.0000 | none | — | — | 0.62 | 0.34% (297.1×) | 0 / — | 0.09 | 297.1× |
| `pooled-score-select-tail` | 8 | 39.57 | 6.69× | 0.131 | 0.0000 | none | — | — | 3.32 | 1.80% (55.5×) | 0 / — | 0.71 | 55.5× |
| `pooled-score-select-tail` | 32 | 456.10 | 2.41× | 0.525 | 0.0000 | none | — | — | 1.15 | 0.63% (159.9×) | 0 / — | 2.85 | 159.9× |
| `pooled-score-select-tail` | 64 | 469.25 | 3.05× | 1.050 | 0.0000 | none | — | — | 2.24 | 1.22% (82.3×) | 0 / — | 5.70 | 82.3× |
| `latent-kv-pack-read` | 1 | 70.07 | 2.44× | 0.002 | 0.0000 | none | — | — | 0.02 | 0.01% (8309.1×) | 0 / — | 0.01 | 8309.1× |
| `latent-kv-pack-read` | 8 | 142.65 | 1.78× | 0.012 | 0.0000 | none | — | — | 0.09 | 0.05% (2114.5×) | 0 / — | 0.07 | 2114.5× |
| `latent-kv-pack-read` | 32 | 242.66 | 1.81× | 0.050 | 0.0000 | none | — | — | 0.20 | 0.11% (899.2×) | 0 / — | 0.27 | 899.2× |
| `latent-kv-pack-read` | 64 | 759.20 | 1.49× | 0.099 | 0.0000 | none | — | — | 0.13 | 0.07% (1406.7×) | 0 / — | 0.54 | 1406.7× |
| `selected-latent-attention` | 1 | 2,348.09 | 1.03× | 0.394 | 0.0337 | fp32 | 14.35 | 0.44% (229.3×) | 0.17 | 0.09% (1096.1×) | 85.44 / 17.87 | 10.24 | 229.3× |
| `selected-latent-attention` | 8 | 17,876.46 | 1.00× | 1.312 | 0.2695 | fp32 | 15.07 | 0.46% (218.2×) | 0.07 | 0.04% (2508.1×) | 205.44 / 17.87 | 81.92 | 218.2× |
| `selected-latent-attention` | 32 | 71,600.25 | 1.01× | 4.457 | 1.0779 | fp32 | 15.05 | 0.46% (218.5×) | 0.06 | 0.03% (2956.3×) | 241.83 / 17.87 | 327.67 | 218.5× |
| `selected-latent-attention` | 64 | 143,819.32 | 1.01× | 8.652 | 2.1559 | fp32 | 14.99 | 0.46% (219.5×) | 0.06 | 0.03% (3059.3×) | 249.18 / 17.87 | 655.35 | 219.5× |
| `norm-embedding-final-contraction` | 1 | 35.15 | 1.93× | 0.041 | 0.0000 | none | — | — | 1.17 | 0.63% (157.9×) | 0 / — | 0.22 | 157.9× |
| `norm-embedding-final-contraction` | 8 | 399.43 | 2.59× | 0.328 | 0.0000 | none | — | — | 0.82 | 0.45% (224.3×) | 0 / — | 1.78 | 224.3× |
| `norm-embedding-final-contraction` | 32 | 418.20 | 7.12× | 1.311 | 0.0000 | none | — | — | 3.13 | 1.70% (58.7×) | 0 / — | 7.12 | 58.7× |
| `norm-embedding-final-contraction` | 64 | 430.93 | 7.57× | 2.621 | 0.0000 | none | — | — | 6.08 | 3.31% (30.3×) | 0 / — | 14.24 | 30.3× |
| `state-pool-metadata` | 1 | 24.49 | 9.02× | 0.000 | 0.0000 | none | — | — | 0.00 | 0.00% (140866.6×) | 0 / — | 0.00 | 140866.6× |
| `state-pool-metadata` | 8 | 25.32 | 8.77× | 0.000 | 0.0000 | none | — | — | 0.01 | 0.01% (17129.4×) | 0 / — | 0.00 | 17129.4× |
| `state-pool-metadata` | 32 | 25.32 | 9.21× | 0.001 | 0.0000 | none | — | — | 0.04 | 0.02% (4283.5×) | 0 / — | 0.01 | 4283.5× |
| `state-pool-metadata` | 64 | 25.94 | 9.03× | 0.002 | 0.0000 | none | — | — | 0.08 | 0.05% (2194.2×) | 0 / — | 0.01 | 2194.2× |

</details>

## All 64 batch sizes and follow-up callers

EMR array **407619** completed all eleven isolated C++ candidates at **every integer M=1–64**. Each point below compares cache-flushed reference and candidate timings on the same node (three processes, three samples per process). Five candidates had a faster median at all 64 sizes: pooled compression excluding writes, causal tail append, latent pack, four-stream contraction and allocation-index calculation. This is a pointwise median comparison, not confidence intervals or qualification of five complete families. The other six had at least one slower median.

<!-- glm5-inline -->

![Eleven subgraphs measured at every integer batch size](https://bharat-kaul.github.io/sglang-cpu-opt/images/4b432873d9e7259135208b9e82a3c840436385422d01e855085c9b04e58e24a4/docs/plots/glm5/dense_sweep_cold_v1.png)

<details><summary>Show numeric data</summary>

| Series (×) | Trend by M¹ | M1 | M2 | M4 | M8 | M16 | M32 | M64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| op: router | ▇▂▂█▇▄█▁▃▆▃▃▆▄▃▆▃▃▆▁▃▁▁▄▄▆▅▂▄▅▃▄▃▂▃▂▂▃▄▆▁▅▃▃▂▃▅▃▁▄▄▆▃▄▄▅▃▃▂▁▃▂▃▄ | 1.35 | 1.02 | 1.41 | 0.977 | 1.24 | 1.14 | 1.15 |
| op: combine | ▄▄▄▄▄▃▃▁▇█▇█▇█▇███▇██▇████▇████▇▇█▇█▇▇▇▇█▇███▇█▇▇█▇▇▇▇▇▇▇▇▇█▇███ | 2.33 | 2.22 | 1.89 | 0.399 | 23 | 17.9 | 23.4 |
| op: mixed_norm | █▆▆▅▆▇▇▅▂▂▂▃▂▁▂▁▂▂▁▂▂▂▂▂▂▁▂▂▁▂▃▂▁▂▃▃▂▂▁▂▂▂▂▂▂▂▂▂▁▁▂▁▂▂▂▂▁▂▂▂▂▂▂▁ | 1.26 | 1.18 | 1.12 | 1.12 | 0.969 | 1.02 | 0.982 |
| op: absorb | ▆▄▅▅▅▅▄▄▄▄▄▅▄▅▃▆▄▄▃▅▃▅▃▅▄▅▄▂▅▆▆▆▂▄▄▆▅▂▃▆▅▄█▄▃▄▃▄▄▅▆▅▂▅▃▄▇▄▅▁▃▃▄▆ | 1.03 | 0.997 | 1.01 | 0.999 | 1.03 | 1.03 | 1.03 |
| op: rotate | ▆▅▆▁▂▂▂▂▄▄▄▄▄▄▄▄████████████████████████████████████████████████ | 2.13 | 2.05 | 0.665 | 0.807 | 1.29 | 3.73 | 3.82 |
| op: compress | ▁▃▂▁▂▅▇▆▆▇▇▆▇▆▆▆▆▆▇▇▇▆▆▆▇▆▆▆▆▅▇▆▆▆▆▇▅▆▇▆▇▆▆▇▆▆▆▆▇▇▇▇▆▇▆▇▇▆▆▆▆▇█▅ | 1.01 | 1.16 | 1.05 | 1.5 | 1.57 | 1.56 | 1.46 |
| op: tail | ▇▇▇▇▇▇▇████████▂▂▂▁▂▄▂▂▂▂▂▃▂▂▃▂▂▃▄▃▄▂▃▄▃▃▄▃▂▄▃▃▄▃▂▄▄▄▄▄▄▅▄▄▄▅▃▃▅ | 5.39 | 5.42 | 5.96 | 6.67 | 1.79 | 1.65 | 3.18 |
| op: pack | ▄▄▅▄▄▄▅▃▄▄▅▃▄▃▄▄█▇▄▄▄▄▁▆▄▄▅▄▅▄▅▄▄▇▇▅▄█▅▃▃▆▅▄▃▅▄▅▄▄▄▄▃▅▅▄▅▆▄▄▃▄▄▂ | 1.8 | 1.84 | 1.75 | 1.72 | 1.81 | 1.85 | 1.55 |
| op: attend | ▅▃▅█▁▃▂▆▂▄▄▅▅▃▄▃▄▅▄▄▂▄▃▂▅▅▂▄▄▄▄▃▅▄▃▃▃▄▄▄▄▄▄▅▄▃▄▅▃▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄ | 1.01 | 0.992 | 1.04 | 1.02 | 0.996 | 0.999 | 1 |
| op: contract | ▂▇██▇▇▇▁▅▅▅▅▅▄▅▄▄▅▄▅▄▅▅▄▄▄▅▅▅▄▄▄▄▅▄▄▅▄▄▄▄▄▄▅▄▅▄▄▄▅▄▅▃▄▅▄▃▄▄▄▅▅▅▄ | 2.38 | 13.6 | 18.1 | 1.85 | 5.3 | 5.66 | 5.04 |
| op: allocate | █▁▂▃▄▄▃▃▃▄▄▅▃▄▆▃▄▅▃▃▄▅▄▄▆▂▆▅▅▄▄▃▆▅▄▅▄▅▇▄▃▄▄▃▂▃▄▄▅▃▃▃▅▂▃▃▅▃▃█▃▄▇▅ | 10.5 | 7.77 | 8.56 | 8.52 | 8.52 | 8.55 | 9.29 |

¹ One tick per measured batch size, in ascending order; height is log-scaled within each row. Numeric columns show selected batch sizes.

</details>

<!-- /glm5-inline -->

[Speedups, including losses](plots/glm5/dense_sweep.csv). The roofline section above remains provisional. The new same-fixture component controls (matrix multiply or first-input copy) are not complete-operation ceilings.

**Caller checks.** Job **407631** exercised new no-prefix BF16 attention and pooled scoring, selection and physical-token remapping. Cold median paired speedups were **1.08×** for the tested extend caller and **1.22× / 1.23×** for short/long decode. Job **407632** measured **1.39–1.53×** for four runtime preparation transitions, and **1.16–1.90×** for final contraction/norm/head on tested *nonempty* selected-row sets. Embedding expansion was mixed (**0.73–3.04×**), so universal replacement is not supported. These are synthetic caller tests, not whole-model results.

**Full-width expert and mHC retry.** Job **407630** exposed an empty-batch layout mismatch in mHC pre: an in-place multiply retained the wrong stride. Restoring the reference’s allocating multiply fixed the layout without relaxing the test. In **407634**, three EMR processes matched the synthetic CPU reference’s output bytes and layouts for mHC pre/post at every M=0–64, and for the full-width MoE and joined mHC-pre → MoE → mHC-post caller at M=0, 1, 2, 4, 8, 16, 32 and 64. The two full-width callers were **1.36–1.42× faster cold** across the seven nonempty anchors. This is not an all-M timing result or real-checkpoint accuracy evidence.

## Full-width expert sweep and small-batch fixes

### Expert group gather + combine (`expert-group-gather-combine`)

| Review Question | Answer (M=32, `combine` subgraph, job `407575`, streaming, EMR) |
|---|---|
| **Q1a. Compute roofline gap (by dtype)** | **N/A (`0` committed GEMM FLOPs)** — *(Pending (whole-caller FLOPs/bytes not yet verified; isolated subgraph only))*. |
| **Q1b. Reason for compute gap** | Pure weighted gather/accumulate (`0` committed GEMM FLOPs in isolated `combine`; full MoE FFN FLOPs pending); wall time is governed by OpenMP fork-join and memory scatter/gather. |
| **Q1c. Mechanisms to fix compute gap** | Use serial AVX-512 accumulation for M≤8 and collapse routed + shared expert GEMMs and combine into 2 parallel regions/layer (`moe_parexp`, shipped in E2E D4). |
| **Q2a. Memory-BW roofline gap & AI vs. ridge** | Achieved **`3.67 GB/s`** (**`2.00%`** of `184.04 GB/s`, **`98.00%` gap**); kernel **`AI = 0.00 FLOP/B`** (bytes-only) vs. machine ridge **`17.87`** (FP32) / **`95.60`** (BF16) on `2.62 MB`. |
| **Q2b. Reason for memory-BW gap** | Cache-resident `2.62 MB` at M=32 (`82 KB–5.24 MB` across M=1–64); M=8 suffers an OpenMP fork-join inversion (`679 µs`, `0.96 GB/s`, `0.30×` vs. ref) before reaching `11.16 GB/s` at M=64. |
| **Q2c. Mechanisms to fix memory-BW gap** | Force serial AVX-512 combine for M≤8 and fuse gather + expert GEMMs + combine into 2 parallel regions/layer (`moe_parexp`). |
| **Q3. Latency-bound? (Why & mitigation)** | **Yes (`M=1–32`, OpenMP fork-join inversion at M=8)** — `25.7 → 679.2 → 713.6 → 469.7 µs` (`0.30×` regression at M=8 from waking 16 threads on `655 KB`). **Mitigation:** serial AVX-512 at M≤8; eliminated as a standalone launch via `moe_parexp` (E2E D4). |

### mHC pre / post (`mhc-pre-post`)

| Review Question | Answer (M=32, `mixed_norm` subgraph, job `407576`, streaming, EMR) |
|---|---|
| **Q1a. Compute roofline gap (by dtype)** | **N/A (`0` committed GEMM FLOPs)** — *(Pending (whole-caller FLOPs/bytes not yet verified; isolated subgraph only))*. |
| **Q1b. Reason for compute gap** | Non-GEMM 20-step iterative Sinkhorn + 4-stream mix/norm (`0` committed GEMM FLOPs); latency-bound by ATen temporary allocations and OpenMP barriers (`96 µs → 6.39 ms` at M=32). |
| **Q1c. Mechanisms to fix compute gap** | Use zero-ATen AVX-512 C++ (`mhc_pre_v2` / `mhc_post_v2`, shipped in E2E D7) with in-register Sinkhorn, pure serial at M=1, and `num_threads(min(M,8))` row-parallel at M>1. |
| **Q2a. Memory-BW roofline gap & AI vs. ridge** | Achieved **`0.37 GB/s`** (**`0.20%`** of `184.04 GB/s`, **`99.80%` gap**); kernel **`AI = 0.00 FLOP/B`** (bytes-only) vs. machine ridge **`17.87`** (FP32) / **`95.60`** (BF16) on `2.37 MB`. |
| **Q2b. Reason for memory-BW gap** | Cache-resident `2.37 MB` at M=32 fits in L2; ATen temporary allocations + 16-worker OpenMP barriers collapse achieved BW to `0.37 GB/s` (`0.20%` triad). |
| **Q2c. Mechanisms to fix memory-BW gap** | Replace with zero-ATen AVX-512 `mhc_pre_v2` / `mhc_post_v2` (shipped in E2E D7) to eliminate temporary tensors and excess OpenMP barriers. |
| **Q3. Latency-bound? (Why & mitigation)** | **Yes (cache-resident; 67× barrier/alloc cliff M=1→32)** — `96.0 → 589.5 → 6,390.8 → 6,401.0 µs`. **Mitigation:** zero-ATen AVX-512 `mhc_pre_v2` / `mhc_post_v2` (pure serial M=1, `num_threads(min(M,8))` M>1, shipped in E2E D7). |

EMR jobs **407638–407641** split the 64 nonempty batch sizes across four nodes. The joined mHC-pre → MoE → mHC-post caller matched reference bytes and layouts and was **1.37–1.47× faster cold at every M**. MoE alone was **1.33–1.46×**, and mHC post **4.87–27.64×**. Isolated mHC pre had a slower median at **8/64** sizes (minimum **0.985×**); the joined result does not justify replacing standalone pre unconditionally. Paired measurements on synthetic full-width W8A8 weights; median of three process medians per path, three cold samples per process. These are caller results, not tokens/s.

<!-- glm5-inline -->

![Full-width MoE and mHC callers at all batch sizes](https://bharat-kaul.github.io/sglang-cpu-opt/images/b23fea60631d9d1b4dd3ce10ee6200048d02a552fcc5724161a5da83407f8840/docs/plots/glm5/full_width_callers_cold_v1.png)

<details><summary>Show numeric data</summary>

| Series (×) | Trend by M¹ | M1 | M2 | M4 | M8 | M16 | M32 | M64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ffn | ▁▁▃▃▂▁▁▁█▇▇▆▆▅▅▄▄▅▃▄▄▄▄▄▂▃▃▃▂▃▃▃▃▃▂▃▃▄▃▃▃▂▃▂▃▃▃▂▂▂▂▃▃▂▃▄▂▄▃▄▃▃▃▂ | 1.38 | 1.38 | 1.4 | 1.37 | 1.42 | 1.4 | 1.39 |
| moe | ▁▄▃▂▃▃▂▂██▇▇▇▇▇▆▆▆▅▅▅▆▅▅▅▆▅▅▅▅▅▅▅▅▄▅▄▄▅▅▄▄▅▄▅▄▄▄▅▅▅▅▄▄▅▄▄▅▅▅▅▅▅▅ | 1.33 | 1.39 | 1.35 | 1.36 | 1.41 | 1.4 | 1.4 |
| post | ▇▅█▃▃▂▁▃▃▃▂▃▃▃▃▃▃▂▃▄▂▂▃▃▃▃▃▃▁▁▂▃▂▂▃▂▂▂▃▂▃▃▁▂▃▃▂▂▃▃▃▁▃▂▃▂▂▃▃▃▂▂▂▃ | 20 | 12.8 | 8.68 | 7.16 | 8.71 | 8.17 | 7.42 |
| pre | █▂▆▄▂▅▃▇▁▂▂▂▂▁▂▁▂▂▂▂▂▂▂▁▂▂▁▂▂▂▂▂▂▃▂▃▂▁▂▃▂▂▂▂▄▂▂▂▁▂▂▃▂▂▃▁▂▃▂▂▂▃▃▂ | 1.19 | 1.02 | 1.06 | 1.16 | 0.985 | 1 | 1.01 |

¹ One tick per measured batch size, in ascending order; height is log-scaled within each row. Numeric columns show selected batch sizes.

</details>

<!-- /glm5-inline -->

[Process medians and job IDs](plots/glm5/full_width_sweep.csv) · [Chart renderer](../plugin/validate/plot_glm5_caller_sweep.py)

**Small-batch dispatch.** Job **407642** kept expert combine serial through M=8 and index rotation serial through 256 input rows. Both beat their matched reference at all 64 sizes (**1.63–26.59×** and **1.29–3.95×** respectively). Compression, which also calls rotation, had one cold loss (**0.992×**); an isolated rotation win does not certify compression. Job **407644** used a serial AVX-512 embedding path through M=16: at M=8 it took **59–65 μs** cold. At vocabulary width 154,880 the head matched output bytes for **2,144** batch/selected-count combinations; timings on boundary cases do not cover every combination.

**Measured EMR calibration, job 407645.** On 16 physical cores in NUMA domain 0, triad reached **184.02 GB/s**. Register-resident BF16/FP32 compute reached **45.57/3.746 TFLOP/s**, versus **12.78/2.991 TFLOP/s** with streamed weights in dense linear. Shape matters: cold M=64 MLA absorption BMM measured **0.884 TFLOP/s** and router logits **0.230 TFLOP/s**. Those last two are rates for the matching contractions, not ceilings for validation, routing or the whole caller. The earlier roofline chart retains its original calibration and caveats.

## Ragged indexer extend and mixed decode

| Review Question | Answer (M=32, `rotate` subgraph, job `407578`, streaming, EMR) |
|---|---|
| **Q1a. Compute roofline gap (by dtype)** | **N/A (`0` committed GEMM FLOPs)** — *(Pending (whole-caller FLOPs/bytes not yet verified; isolated subgraph only))*. |
| **Q1b. Reason for compute gap** | Non-GEMM RoPE subgraph (`0` committed GEMM FLOPs in `rotate`; enclosing `wq`/`wk` projection FLOPs pending); sub-800 KB working set is dominated by OpenMP fork-join cliff (`109 µs → 5.89 ms`). |
| **Q1c. Mechanisms to fix compute gap** | Fuse QK-norm + RoPE in one zero-alloc AVX-512 pass capped at `num_threads(min(M,8))`, and pack enclosing `[wk; compress_gate]` into one GEMM (E2E D8). |
| **Q2a. Memory-BW roofline gap & AI vs. ridge** | Achieved **`0.07 GB/s`** (**`0.04%`** of `184.04 GB/s`, **`99.96%` gap**); kernel **`AI = 0.00 FLOP/B`** (bytes-only) vs. machine ridge **`17.87`** (FP32) / **`95.60`** (BF16) on `397.3 KB`. |
| **Q2b. Reason for memory-BW gap** | Tiny `0.40 MB` working set at M=32 fits in L2 (nominal DRAM triad is the wrong operative ceiling); OpenMP fork-join thrash and strided per-head RoPE hold BW to `0.07 GB/s`. |
| **Q2c. Mechanisms to fix memory-BW gap** | Eliminate OpenMP fork-join thrash via `num_threads(min(M,8))`, fuse QK-norm + RoPE into one contiguous pass, and pack `[wk; compress_gate]` (E2E D8). |
| **Q3. Latency-bound? (Why & mitigation)** | **Yes (cache-resident; 54× OpenMP cliff M=1→32)** — `108.7 → 1,144.3 → 5,888.1 → 5,944.9 µs`. **Mitigation:** zero-alloc fused AVX-512 QK-norm + RoPE with `num_threads(min(M,8))` + packed `[wk; compress_gate]` projection. |

EMR job **407646** compared the opt-in native ragged gather, scoring and token remap with the CPU reference. Output and committed cache/ring bytes matched on ten synthetic caller fixtures, including padding, zero complete pools and tied cutoff scores. The table shows cold speedup as the median of three **paired process ratios**, with their range. It excludes the upstream projection chain.

| Caller fixture | Median cold speedup | Process range |
|---|---:|---:|
| Fresh ragged extend, 64 rows | 1.25× | 1.22–1.29× |
| Extend at cutoff | 1.06× | 1.04–1.06× |
| Mixed decode, 64 rows | 1.58× | 1.57–1.62× |
| Extend, no complete pools | 1.02× | 0.84–1.13× |
| Extend, no active rows | 1.05× | 0.91–1.05× |

The degenerate extend cases did not consistently beat the reference. This is not an all-context speedup or a change to serving dispatch.

**Including projection and quantization.** Job **407647** used frozen layer-3 checkpoint weights and identical synthetic inputs for both paths. Across ten fixtures, projection outputs, selected indices and committed cache/ring bytes matched the CPU reference. Cold speedup for the complete indexer caller was **1.17×, 1.18× and 1.27×** at decode M=7, 8 and 9, and **1.60×** at M=33. Active ragged extend measured **1.06–1.61×**. Singleton decode and extend with no completed pools were approximately neutral. All-padding decode was slower in each process (**0.955–0.992×**, median **0.965×**). These are paired process ratios, not full-layer or serving measurements.

**All-padding decode follow-up.** In EMR job **407659**, the revised opt-in indexer reduced all-padding M=8 cold latency from **5.99 to 4.36 ms** versus the CPU reference. Paired speedup was **1.37×** (three processes: **1.36–1.38×**). With one live row, median speedup ranged from essentially neutral to **2.22×** across the tested fixtures. Active M=8 and M=33 retained **1.17×** and **1.61×**. Projection outputs, selected indices and committed cache/ring bytes matched on ten synthetic decode fixtures. Invalid-shape, dtype and nonfinite-input tests still rejected invalid calls without state changes. This resolves the reported M=8 regression, not every possible batch/context case.

**Standalone mHC pre holdout.** The initial fused candidate in **407664** regressed at M=8 warm and cold. For **407897** the rule was fixed before timing: use the archived native implementation at M=8 and the fused implementation elsewhere. On fresh inputs, no measured median was slower than the frozen CPU reference across **64 batch sizes × two cache conditions**. This closes the measured standalone regression, not the entire family.

## MLA absorption and expansion

| Review Question | Answer (M=32, `absorb` subgraph, job `407577`, streaming, EMR) |
|---|---|
| **Q1a. Compute roofline gap (by dtype)** | Achieved **`86.6 GFLOP/s`** — **`2.63%`** of FP32 (`3.29 TF`, **`97.37%` gap**); **`0.49%`** of BF16/FP8 AMX (`17.59 TF`, **`99.51%` gap**). *(Pending (whole-caller FLOPs/bytes not yet verified; isolated subgraph only))* |
| **Q1b. Reason for compute gap** | BW-bound (`AI=26.95 < 95.60` BF16 ridge at M=32) on 64-head strided batched GEMM (`256×512`); M≥8 hits a flat `~6.3 ms` plateau (`57.3×` model gap) from strided BMM fallback and OpenMP barriers. |
| **Q1c. Mechanisms to fix compute gap** | Replace strided `torch.bmm` with a single-region head-parallel AVX-512/BRGEMM kernel (`mla_bmm_heads_tp2`, shipped in E2E D9) and prepack per-head weights contiguously. |
| **Q2a. Memory-BW roofline gap & AI vs. ridge** | Achieved **`3.21 GB/s`** (**`1.75%`** of `184.04 GB/s`, **`98.25%` gap**); kernel **`AI = 26.95 FLOP/B`** vs. machine ridge **`17.87`** (FP32) / **`95.60`** (BF16) on `19.92 MB`. |
| **Q2b. Reason for memory-BW gap** | Reads `19.92 MB` at M=32 (`23.44 GB/s` = `12.7%` triad at M=1), then collapses to `3.21 GB/s` (`1.75%`) at M=32 due to strided 64-head `bmm` dispatch and barrier overhead. |
| **Q2c. Mechanisms to fix memory-BW gap** | Use single-region head-parallel AVX-512/BRGEMM (`mla_bmm_heads_tp2`, shipped in E2E D9) with contiguous per-head weight layout. |
| **Q3. Latency-bound? (Why & mitigation)** | **Partial — Yes for `M≥8` (strided-BMM barrier plateau; BW-bound at M=1)** — `720.0 → 6,329.1 → 6,201.9 → 6,393.4 µs`. **Mitigation:** single-region head-parallel `mla_bmm_heads_tp2` (shipped in E2E D9). |

Job **407924** retained the strided BF16 batched GEMM and changed the validation around it. The C++ path scans dense BF16 storage for nonfinite exponent bits without allocating an intermediate mask; non-dense views still use the stride-aware check. Compared with the frozen CPU reference, absorption was **1.10–6.19× faster cold**, and expansion **1.41–6.00× faster cold**. Both improved at every M=1–64 across the three-process median timings and matched the reference output bytes and layouts. Tests also checked that nonfinite inputs or results were rejected and unused storage outside a view was ignored. These figures measure the projections including validation, not the complete MLA layer.

<!-- glm5-inline -->

![MLA projection speedups across all batch sizes](https://bharat-kaul.github.io/sglang-cpu-opt/images/d29f34d960e2af1e74dd5882ee53bb6177dd7b6d706adffb74186f56fbe87818/docs/plots/glm5/mla_checks_cold_v1.png)

<details><summary>Show numeric data</summary>

| Series (×) | Trend by M¹ | M1 | M2 | M4 | M8 | M16 | M32 | M64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| op: absorb | ▁▇▇▇▇██▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇█▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇▇ | 1.1 | 5.03 | 5.35 | 5.4 | 5.24 | 4.9 | 5.22 |
| op: expand_values | ▁▅▇█████▇▇█▇▇█▇▇▇███▇▇█▇▇▇▇█▇█▇▇▇▇▇██▇▇▇▇█▇▇▇▇▇▇▇▇▇▇█▇▇▇▇▇▇▇▇▇▇▇ | 1.41 | 3.46 | 5.43 | 6 | 4.88 | 5.38 | 4.64 |

¹ One tick per measured batch size, in ascending order; height is log-scaled within each row. Numeric columns show selected batch sizes.

</details>

<!-- /glm5-inline -->

[Exact cold speedups (CSV)](plots/glm5/mla_checks.csv)

## Packed FP8 projections: all seven shapes

EMR job **407926** compared the existing optimized kernel (406483) to the frozen native reference (405982) on representative packed checkpoint weights for **all seven FP8 text-graph projection shapes**. Outputs matched in bytes and dtype at every M=1–64. Across 1,792 comparisons (seven shapes × 64 batch sizes × warm/cold × two timed boundaries), no median paired speedup fell below 1×. Cold speedups were **1.40–6.61×** for matrix multiplication alone and **1.27–5.55×** including activation quantization. This closes the FP8 projection **shape sweep**, not serving or the overall kernel phase.

<!-- glm5-inline -->

![Cold speedup for packed FP8 projection shapes](https://bharat-kaul.github.io/sglang-cpu-opt/images/901fc5235d1bb3f2124bd04c4c18de5ecbf25a35d6c60c413a83d4874ec6c628/docs/plots/glm5/fp8_shapes_cold_v1.png)

<details><summary>Show numeric data</summary>

| Series (×) | Trend by M¹ | M1 | M2 | M4 | M8 | M16 | M32 | M64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dense_down · mm | ▁▂▂▁▂▂▂▁▂▁▂▃▃▂▃▃▃▂▃▃▃▃▃▃▃▃▃▃▃▃▃▃███▇█▇▇▇▇▇▇▇▇▆▆▆▆▅▅▅▅▆▄▄▅▄▄▄▄▄▅▄ | 2.46 | 2.65 | 2.58 | 2.5 | 2.97 | 3.16 | 3.54 |
| dense_down · quant_mm | ▁▂▂▁▁▁▁▂▂▂▂▂▃▃▃▃▂▃▂▃▂▂▂▃▃▂▃▃▂▃▂▃███▇█▇█▇▇▇▇▇▇▆▇▆▆▆▅▅▅▆▅▅▆▅▅▅▄▅▅▅ | 2.15 | 2.25 | 2.1 | 2.26 | 2.6 | 2.47 | 3 |
| dense_gate_up · mm | ▁▁▂▁▁▂▁▁▁▂▂▁▁▁▁▁▁▂▂▃▂▂▂▁▃▂▂▃▂▂▂▃███▆▇▇▇▇▇▇▆▆▆▆▆▅▆▅▅▅▅▅▄▄▄▄▄▄▄▃▄▄ | 3.04 | 3.19 | 3.04 | 3.18 | 3.17 | 3.6 | 4.17 |
| dense_gate_up · quant_mm | ▁▁▂▁▁▂▁▁▂▂▂▂▂▂▂▂▃▂▂▃▂▃▂▃▃▂▂▂▂▃▃▃███▇▇▇▇▇▇▇▇▆▇▇▆▆▆▆▆▅▆▆▅▅▅▅▅▅▅▄▅▄ | 2.59 | 2.54 | 2.58 | 2.66 | 2.9 | 3.09 | 3.62 |
| expert_down · mm | ▄▁▅▄▃▃▂▄▄▃▅▄▃▃▄▅▄▃▃▄▂▅▄▄▅▄▂▃▂▃▃▃█▅▇▅▇▇▇▅▆▄▄▆▆▅▅▅▆▅▅▅▅▅▄▆▄▅▆▄▄▄▅▅ | 1.96 | 1.4 | 2.01 | 2.12 | 2.25 | 1.87 | 2.26 |
| expert_down · quant_mm | ▂▄▄▁▃▂▃▃▁▃▄▃▃▃▃▃▃▃▄▂▄▄▃▄▅▄▁▃▃▄▃▃▆█▇▇▇▇▇▆▆▆▇▇▆▅▆▄▆▆▄▅▅▆▇▆█▅▆▅▆▄▆▄ | 1.46 | 1.64 | 1.33 | 1.54 | 1.57 | 1.58 | 1.72 |
| expert_gate_up · mm | ▃▃▃▁▂▃▅▃▃▅▃▄▆▂▃▃▁▃▄▄▂▃▃▁▃▃▁▃▅▃▂▂▇▆▆▇▇██▇▇▆▆▇▅▆▆▅▆▅▅▄▅▅▃▄▅▄▄▃▄▃▅▄ | 2.27 | 2.4 | 1.92 | 2.39 | 2.24 | 2.05 | 2.67 |
| expert_gate_up · quant_mm | ▁▂▁▁▁▂▁▂▂▂▂▁▃▂▁▂▁▁▂▁▁▃▂▁▃▁▄▃▂▃▂▂▇▆█▆▆▆▅▆▅▆▆▄▅▅▆▄▄▄▃▃▅▅▄▂▄▄▄▃▃▃▅▃ | 1.73 | 1.77 | 1.71 | 1.9 | 1.84 | 1.86 | 2.02 |
| mla_a · mm | ▅▅▃▄▂▁▁▂▆▄▅▅▂▄▂▂▂▂▂▅▃▂▁▃▄▂▃▂▁▂▂▄▆▇▇▆▇▇█▆█▅█▆▅▆▃▅▆▇▆▅▅▆▄▆▇▅▅▆▅▄▆▄ | 2.12 | 1.99 | 1.86 | 1.52 | 1.6 | 1.79 | 1.85 |
| mla_a · quant_mm | ▃▃▃▃▄▃▃▂▅▅▅▃▃▄▃▄▄▅▃▃▄▅▄▄▃▃▄▁▄▄▄▄▇▇██▇▆▇▇▇▇▅▅▆▆▇▅▆▅▆▆▅▆▅▅▆▆▅▆▆▆▇▆ | 1.49 | 1.46 | 1.51 | 1.41 | 1.67 | 1.64 | 1.82 |
| mla_o · mm | ▁▁▂▂▂▃▁▂▂▂▃▃▂▃▂▃▃▃▃▃▂▂▃▄▃▃▂▃▃▃▃▃▇█▇▇▇▇▆▆▆▆▆▆▆▆▅▅▅▅▅▅▅▅▄▅▅▄▄▄▄▄▄▄ | 2.65 | 2.49 | 2.84 | 2.97 | 3.14 | 3.1 | 3.69 |
| mla_o · quant_mm | ▁▁▂▂▁▃▂▁▃▂▂▂▂▂▂▂▂▂▃▂▃▂▂▃▂▂▃▂▃▃▃▃██▇▇▇▇▇▆▇▆▆▇▆▆▆▆▆▅▆▅▅▆▅▄▅▅▄▅▄▄▅▄ | 2.2 | 2.25 | 2.42 | 2.3 | 2.47 | 2.62 | 3.21 |
| mla_qb · mm | ▄▂▁▃▅▁▃▃▃▂▂▃▄▃▃▃▂▃▄▅▄▄▃▂▂▃▃▅▄▃▄▄█▇█▇█▇▇▇▇█▆▇▇▇▆▇▆▆▆▅▄▄▅▄▄▄▄▄▄▅▅▄ | 2.74 | 2.33 | 2.68 | 2.58 | 2.63 | 2.78 | 2.88 |
| mla_qb · quant_mm | ▁▁▂▂▂▁▂▁▂▂▁▂▂▂▂▂▂▂▂▂▂▃▃▂▃▂▂▂▃▃▃▂█▇█▇▇▆▇▇▇▆▆▆▆▆▆▆▆▅▅▅▄▅▄▄▄▄▄▃▃▃▄▄ | 1.83 | 1.89 | 2.08 | 1.85 | 2.02 | 2.08 | 2.56 |

¹ One tick per measured batch size, in ascending order; height is log-scaled within each row. Numeric columns show selected batch sizes.

</details>

<!-- /glm5-inline -->

[Per-coordinate timings and paired process speedup ranges](plots/glm5/fp8_shapes.csv)

## Native KDA prefill with state updates

In EMR job **407927**, the opt-in native caller matched the frozen CPU caller byte-for-byte on outputs and both convolution and temporal state across **72 synthetic cases**. These include fresh M=1–64, prefixes, padded ragged inputs, and a 64→65 chunk-boundary diagnostic. Four invalid-input tests left both state pools unchanged.

The comparison below is against the **previous selective implementation** (407549), not just the original baseline. With caches flushed, fresh prefill improved **1.32–1.85×** across M=1–64. The two padded ragged cases improved **1.08–1.13×**. Each point is the median of three paired process ratios, with three cold calls per path per process. This measures the complete tested prefill caller, not model throughput.

<!-- glm5-inline -->

![Fresh KDA prefill with native state updates versus the previous selective caller](https://bharat-kaul.github.io/sglang-cpu-opt/images/2c28cb3c7d99b3582dc3b76d8f54e89e958cb87dd1bfc195413e09d263ff3589/docs/plots/glm5/kda_extend_native_cold_v1.png)

<details><summary>Show numeric data</summary>

| Series (×) | Trend by M¹ | M1 | M2 | M4 | M8 | M16 | M32 | M64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| heads=64 | █▆▆▇▁▁▁▁▁▁▁▁▁▁▁▁▂▃▃▃▄▄▄▄▄▄▄▄▄▄▄▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂▂ | 1.85 | 1.69 | 1.79 | 1.33 | 1.34 | 1.41 | 1.39 |

¹ One tick per measured batch size, in ascending order; height is log-scaled within each row. Numeric columns show selected batch sizes.

</details>

<!-- /glm5-inline -->

[All 72 cases, including prefixes and ragged inputs (CSV)](plots/glm5/kda_extend_native.csv)

## Complete cached latent attention

### Latent KV pack / read (`latent-kv-pack-read`)

| Review Question | Answer (M=32, `pack` subgraph, job `407581`, streaming, EMR) |
|---|---|
| **Q1a. Compute roofline gap (by dtype)** | **N/A (`0` committed GEMM FLOPs)** — *(Pending (whole-caller FLOPs/bytes not yet verified; isolated subgraph only))*. |
| **Q1b. Reason for compute gap** | Non-GEMM BF16→FP8 per-row max-abs scale + quant/pack (`0` committed GEMM FLOPs; whole-caller pending); dominated by ATen call overhead and scattered slot writes on `1.6–99 KB`. |
| **Q1c. Mechanisms to fix compute gap** | Vectorize FP8 pack with AVX-512 and fuse directly into the MLA decode/extend kernel (`mla_decode_dense_tp2` in E2E D8) to remove the standalone launch. |
| **Q2a. Memory-BW roofline gap & AI vs. ridge** | Achieved **`0.20 GB/s`** (**`0.11%`** of `184.04 GB/s`, **`99.89%` gap**); kernel **`AI = 0.00 FLOP/B`** (bytes-only) vs. machine ridge **`17.87`** (FP32) / **`95.60`** (BF16) on `49.7 KB`. |
| **Q2b. Reason for memory-BW gap** | Tiny `0.05 MB` at M=32 fits in L1/L2 (`0.20 GB/s`, `0.11%` triad); nominal DRAM triad is the wrong operative ceiling because call dispatch and scattered cache-line writes dominate. |
| **Q2c. Mechanisms to fix memory-BW gap** | Fuse FP8 KV pack/write directly into `mla_decode_dense_tp2` (E2E D8) so no separate pack call or buffer round-trip occurs. |
| **Q3. Latency-bound? (Why & mitigation)** | **Yes (tiny-tensor dispatch + scattered slot writes)** — `70.1 → 142.7 → 242.7 → 759.2 µs` on `1.6–99 KB`. **Mitigation:** eliminate standalone launch via fused FP8 KV write in `mla_decode_dense_tp2` (E2E D8). |

### Selected latent attention (`selected-latent-attention`)

| Review Question | Answer (M=32, `attend` subgraph, job `407582`, streaming, EMR) |
|---|---|
| **Q1a. Compute roofline gap (by dtype)** | Achieved **`15.1 GFLOP/s`** — **`0.46%`** of FP32 (`3.29 TF`, **`99.54%` gap**); **`0.09%`** of BF16/FP8 AMX (`17.59 TF`, **`99.91%` gap**). *(Pending (whole-caller FLOPs/bytes not yet verified; isolated subgraph only))* |
| **Q1b. Reason for compute gap** | Nominally compute-bound at every M (`AI=241.83 > 17.87` FP32 ridge at M=32; `85.4–249.2` across M=1–64), yet stalls at a flat `14.35–15.07 GFLOP/s` (`0.46%` FP32) due to unvectorized per-token FP32 gather-attention and scalar softmax loops. |
| **Q1c. Mechanisms to fix compute gap** | Vectorize QK^T and PV with AVX-512 online-softmax MQA + fused FP8 KV dequant (`mla_decode_dense_tp2` in E2E D8) and batched head-parallel dispatch (`4.29×` fresh attention proven in job `409939`). |
| **Q2a. Memory-BW roofline gap & AI vs. ridge** | Achieved **`0.06 GB/s`** (**`0.03%`** of `184.04 GB/s`, **`99.97%` gap**); kernel **`AI = 241.83 FLOP/B`** vs. machine ridge **`17.87`** (FP32) / **`95.60`** (BF16) on `4.46 MB`. |
| **Q2b. Reason for memory-BW gap** | Compute/implementation-bound (`AI=241.83 ≫ 17.87`), so ultra-low `0.06 GB/s` (`0.03%` triad) is a symptom of the `218.5×` scalar FP32 inner-loop compute stall rather than DRAM starvation. |
| **Q2c. Mechanisms to fix memory-BW gap** | Fix the compute inner loop first (`mla_decode_dense_tp2` AVX-512 online softmax + fused FP8 dequant; `4.29×` fresh attention dispatch in job `409939`) before any DRAM-BW tuning. |
| **Q3. Latency-bound? (Why & mitigation)** | **No (compute/implementation-bound; strict linear scaling)** — `2.35 → 17.88 → 71.60 → 143.82 ms` at flat `14.3–15.1 GFLOP/s` proves per-token inner-loop compute, not fixed dispatch latency, is the bound. **Mitigation:** AVX-512 online-softmax MQA (`mla_decode_dense_tp2`, E2E D8). |

Jobs **407929–407931** tested every M=1–64 at context lengths **2047, 2048 and 2049**. The C++ caller validates the selected tokens, gathers packed FP8 keys with the reference BF16 rounding, and shares one FP32 panel between the score and value contractions. Outputs matched reference bytes at all 192 coordinates. Cold speedups were **1.19–1.28× over the earlier optimized cache-read path** and **2.39–2.68× over the frozen CPU reference** (median of three paired process ratios at each coordinate). Additional mixed-context fixtures through length 4099, padding, invalid selection and cache-write ordering were tested; the quoted speedup ranges apply only to the 192 cutoff coordinates.

<!-- glm5-inline -->

![Cached attention speedups over both earlier callers around the selection cutoff](https://bharat-kaul.github.io/sglang-cpu-opt/images/b642633d8a46cdadb09ddeb8415749a33f4ea38b487b5fa6811a7bec0bfc4d04/docs/plots/glm5/cached_latent_cold_v1.png)

<details><summary>Show numeric data</summary>

| Series (×) | Trend by M¹ | M1 | M2 | M4 | M8 | M16 | M32 | M64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S=2048 vs reference | █▆▆▅▆▇▅▅▆▆▄▇▄▇▆▄▇▄▄▃▅▄▄▄▆▃▅▄▆▄▄▅▄▄▄▂▅▄▄▃▅▃▃▅▃▃▅▄▃▃▃▁▃▃▃▄▄▃▄▄▃▄▃▃ | 2.57 | 2.51 | 2.5 | 2.5 | 2.47 | 2.49 | 2.44 |
| S=2048 vs native_read | █▆▃▂▄▄▃▃▄▄▁▄▄▃▂▄▄▃▃▃▄▄▃▃▃▂▅▄▅▂▄▄▃▄▃▃▃▄▄▃▃▂▄▃▄▃▄▃▃▄▄▃▃▃▃▃▃▃▃▄▃▄▄▃ | 1.28 | 1.26 | 1.21 | 1.21 | 1.23 | 1.23 | 1.22 |
| S=2047 vs reference | ▄▅█▃▇▅▄▄▄▄▅▄▆▄▃▄▃▄▂▂▂▄▅▄▄▃▃▃▄▄▃▃▄▃▃▃▃▄▅▂▃▂▂▄▃▃▃▃▃▃▃▄▃▃▃▁▃▂▂▂▂▃▃▂ | 2.49 | 2.51 | 2.46 | 2.49 | 2.47 | 2.45 | 2.43 |
| S=2047 vs native_read | ▅▃█▄▅▅▂▃▁▃▂▂▃▃▂▂▂▃▂▃▃▄▄▃▅▃▂▂▄▂▄▃▃▃▃▂▄▄▃▃▃▂▃▃▄▂▃▃▂▃▃▂▄▂▄▃▃▃▃▃▃▃▃▃ | 1.25 | 1.23 | 1.24 | 1.23 | 1.21 | 1.23 | 1.22 |
| S=2049 vs reference | ▆▄▇▃█▅▃▄▃▄▂▅▄▅▂▅▅▄▄▃▂▅▄▄▃▃▃▄▂▃▄▂▃▅▄▃▅▃▃▂▃▄▃▃▄▃▃▃▂▃▂▂▂▂▃▂▃▃▃▂▄▃▁▃ | 2.62 | 2.57 | 2.53 | 2.56 | 2.59 | 2.52 | 2.53 |
| S=2049 vs native_read | ▅▂▅▁█▂▁▂▁▃▂▃▅▃▁▃▄▃▃▂▂▂▄▂▃▃▃▄▃▃▃▂▂▁▄▄▃▂▃▂▃▂▂▂▃▂▃▃▃▂▃▂▂▂▃▂▂▃▂▃▂▃▂▂ | 1.25 | 1.23 | 1.21 | 1.22 | 1.23 | 1.22 | 1.22 |

¹ One tick per measured batch size, in ascending order; height is log-scaled within each row. Numeric columns show selected batch sizes.

</details>

<!-- /glm5-inline -->

[All 192 paired comparisons (CSV)](plots/glm5/cached_latent.csv). These are synthetic caller timings, not serving throughput.

## Pooled compression including masked cache writes

| Review Question | Answer (M=32, `compress` subgraph, job `407579`, streaming, EMR) |
|---|---|
| **Q1a. Compute roofline gap (by dtype)** | **N/A (`0` committed GEMM FLOPs)** — *(Pending (whole-caller FLOPs/bytes not yet verified; isolated subgraph only))*. |
| **Q1b. Reason for compute gap** | Non-GEMM pool compression subgraph (`0` committed GEMM FLOPs in `compress`; whole-caller pending); flat `2.06–2.79 ms` across M=1–64 is dominated by wrapper, masked scatter, and OpenMP barrier latency. |
| **Q1c. Mechanisms to fix compute gap** | Eliminate ATen wrapper and fuse masked pool compression + ring cache write into one serial/low-thread AVX-512 C++ kernel (`kpool_decode_update_tp2`, shipped in E2E D9). |
| **Q2a. Memory-BW roofline gap & AI vs. ridge** | Achieved **`0.05 GB/s`** (**`0.02%`** of `184.04 GB/s`, **`99.98%` gap**); kernel **`AI = 0.00 FLOP/B`** (bytes-only) vs. machine ridge **`17.87`** (FP32) / **`95.60`** (BF16) on `104.6 KB`. |
| **Q2b. Reason for memory-BW gap** | Tiny `0.10 MB` at M=32 (`5.3–207 KB` across M=1–64) fits in L1/L2; `0.05 GB/s` (`0.02%` triad) reflects fixed ~2.1 ms wrapper/barrier latency rather than memory bandwidth. |
| **Q2c. Mechanisms to fix memory-BW gap** | Remove ATen wrapper and fuse compression + masked ring write into `kpool_decode_update_tp2` (shipped in E2E D9). |
| **Q3. Latency-bound? (Why & mitigation)** | **Yes (pure wrapper/barrier latency; flat `~2.1 ms`)** — `2,060.3 → 2,169.2 → 2,282.6 → 2,794.4 µs` on `5–207 KB` (`72,199×` gap at M=1). **Mitigation:** single-call zero-alloc C++ `kpool_decode_update_tp2` (E2E D9). |

The earlier rotation-only change did not consistently speed up the full write. Jobs **407933–407934** instead fused the four-slot contraction, rotation, quantization and cache commit in C++. For both scale modes and every M=1–64, the tested masks produced reference-identical bytes; rejected batches did not partially update the cache.

In **407934**, cold mixed-mask writes were **3.17–9.37× faster than the CPU reference** and **2.81–8.86× faster than the earlier native rotation path**. Isolated compression improved **2.54–5.93×** over the 407642 implementation. In the six complete decode-ring cases, the gain over native rotation was **1.07–2.14×**. These are medians of three paired process ratios. One process measured **0.65×** against native rotation for the rounded M=32 return-only case; it was not a median regression.

<!-- glm5-inline -->

![Mixed-mask pooled writes at both scale settings](https://bharat-kaul.github.io/sglang-cpu-opt/images/612b6dcf0d98018a81453db56dd53d062126fb282ceaa39b6e1b14bdaca50d6e/docs/plots/glm5/pooled_commit_cold_v1.png)

<details><summary>Show numeric data</summary>

| Series (×) | Trend by M¹ | M1 | M2 | M4 | M8 | M16 | M32 | M64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| round=0 vs reference | ▃▅▂▃▁▃▅▃▆▇▅▇▅▆▅▆▅▅▄▅▅▃▃▅▇▃▄▆▄▇▇▇▅▆▇▇▆▇▆▅▆▅▅▇▇█▆▆▇▆▇▇▆▅▅█▅▇▇▅▆▇▇▇ | 4.05 | 5.77 | 4 | 4.62 | 6.91 | 8.64 | 8.16 |
| round=0 vs read | ▄▅▃▃▁▄▆▄▇▇▆▇▆▆▆▆▆▆▄▅▆▄▄▅▇▄▄▆▅▇▇█▆▇▇▇▇▇▇▅▆▆▅▇▇█▇▆▇▇▇▇▇▆▇█▆▇▇▅▇██▇ | 4.37 | 5.24 | 3.98 | 4.47 | 6.65 | 8.34 | 7.77 |
| round=1 vs reference | ▅▂▂▁▂▃▄▆▅▆▆▃▇▅▄▄▆▅▆▅▅▅▄▅▅▄▆▅▅▅▇▆▆▆▅█▆▇▇▇▆▅▇▆▇▅▄▅█▇▇▆▆▄▇▆▆▅▆▆▆▅▆▇ | 5.81 | 3.87 | 3.49 | 6.63 | 5.51 | 7.25 | 7.62 |
| round=1 vs read | ▆▂▂▁▂▃▄▅▅▆▆▄▆▆▅▅▆▅▆▅▆▆▄▅▅▄▆▅▅▅▇▆▆▅▄▇▆▆▇▇▇▅▇▆▇▅▅▇█▇▆▆▅▅▆▅▅▅▇▆▆▅▆▇ | 6.38 | 3.85 | 3.23 | 5.77 | 5.59 | 7.07 | 7.65 |

¹ One tick per measured batch size, in ascending order; height is log-scaled within each row. Numeric columns show selected batch sizes.

</details>

<!-- /glm5-inline -->

[Per-fixture median and process range](plots/glm5/pooled_commit.csv)

## Qualification status through job 407934

Of the **11 families in the original parallel wave**, eight had no measured regression on their named reference comparisons. Three still had losses: standalone MoE routing at seven batch sizes, and two families sharing the projected-indexer caller on sparse or degenerate inputs. Across the **full 17-family inventory**, the corresponding count was **14 with no measured loss, three with a loss**.

These are benchmark outcomes, not completion percentages. Three families had matched component calibration, but none had an achievable roofline matched to its full scope. **Zero families were formally qualified** at this cutoff. The measurements above remain valid for their stated inputs; coverage outside those inputs and whole-caller efficiency still require evidence. Serving defaults are unchanged.

## Matched whole-caller scheduling trials

EMR jobs **407941–407943** compared two executable schedules on the same node at each of **576 cold coordinates**. Narrower FP8 projection tiles beat the existing schedule at **119/448** shape/batch coordinates, but never on MLA output or dense gate/up. Coarser head scheduling beat the existing fresh KDA extend path at only **2/64** sizes. For cached attention at S=2048, dense position lookup won at **63/64**, with a median paired speedup across M of **1.014×**. These are demonstrated alternatives for specific callers, **not optimal-latency or hardware ceilings**. The attention comparison used one cold call per arm per process; projection and KDA used three. None was promoted.

<!-- glm5-inline -->

![Alternative schedules versus current native schedules, cold](https://bharat-kaul.github.io/sglang-cpu-opt/images/7ab119040c5f89741381b73d2c1554c08066d90283d62db9ed52be3d78fcca8b/docs/plots/glm5/schedule_trials_cold_v1.png)

<details><summary>Show numeric data</summary>

| Series (×) | Trend by M¹ | M1 | M2 | M4 | M8 | M16 | M32 | M64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| tag: dense_down | ▆▅▇▇▃▅▃▆▄▄▄▄▄▂▇▄▄▆▄▂▅▃▁▄▄▅▅▆▃▄▂▅▄▄▅▄▆▃▆▅▅▄▄▆▅▂▅▇▇▇▆▆▆▄█▆▅▅█▆▆▄▃▃ | 0.913 | 0.895 | 0.961 | 0.929 | 0.862 | 0.88 | 0.837 |
| tag: dense_gate_up | ▄▆▇▇▅▅▅▃▅▃▅▄▂▂▅▄▅▃▃▃▃▄▃▅▂▂▁▅▄▄▅▅▃▄▂▇▁▄▄▃▃▅▆▄▅▅▅▇▆▆▆▇▇▃█▇▆▇█▇▄▁▆▇ | 0.825 | 0.867 | 0.889 | 0.809 | 0.829 | 0.835 | 0.901 |
| tag: expert_down | ▇▅▂▄▂▄▅▆▅▁▇▄▄▄▆▃▆▇▄▃▃▅▅▂▅▄▆▄▆▆▄▁▃▄▄▅▅▃▇▂▄▇▄▅▄▇▆▅▄█▄▄▅▃▄▇▃▆▄▅▆▃▅▅ | 1.13 | 1.02 | 0.968 | 1.09 | 0.918 | 0.845 | 1.05 |
| tag: expert_gate_up | ▄▆▆▆▅▄▄▄▂▃▆▃▆▂▅▆▆▆▃▃▇▅▅▁▄▃▃▄▅▆▅▅▄▅▄▄▅▄▅▄▆▆▅▆▄▄▃▆▆▆▆▅█▇▆▆█▆▅▆▆▃▅▆ | 0.907 | 1.02 | 1.02 | 0.905 | 1.02 | 0.992 | 1.02 |
| tag: mla_a | ▅▅▅▄█▇▂▅▅▅█▆▅▅▃▄▆▆▅▆▆▅▆▆▃▅▇▆▆▆▇▄▆▂▇▃▅▆▅▅▄▄▅▄▅▄▆▅▄▅▆▄▅▆▇▄▅▆▆▄▅▁▃▅ | 1.02 | 1.05 | 0.964 | 1.03 | 0.983 | 0.966 | 0.997 |
| tag: mla_o | ▅▅▇▃▇▇▄▂▁▆▂▅▅▅▆▄▄▄▄▁▄▄▅▄▄▆▃▅▄▆▄▅▅▅▅▅▄▄▄▇▅▆▆▄▆█▇▆▅▆▅▄▃▂▅▆▄▄▅▆▅▄▃▅ | 0.886 | 0.89 | 0.825 | 0.789 | 0.838 | 0.877 | 0.862 |
| tag: mla_qb | ▄▄▄▄▆▄▅▅▃▄▆▇▅▅▅▄▅▅▄▄▃▇▃▅▄▃▃▄▃▁▂▃▃▄▃▅▂▅▃▄▆▃▃▄▆▄▅▅▅▆▇▇▇▇▆▇▇▇█▇▆▅▆▇ | 0.894 | 0.875 | 0.875 | 0.943 | 0.903 | 0.841 | 1.04 |
| tag: fresh | ▆▇▇▇▇██▇█▇▇▇███▇▇▇▆▇▇▆▇▆▆▆▇▆▇▇▇▆▆▆▆▅▅▅▅▆▅▄▄▅▄▄▄▄▄▃▂▃▃▂▂▂▃▃▂▂▂▁▂▁ | 0.982 | 0.986 | 0.993 | 0.993 | 0.989 | 0.982 | 0.92 |
| tag: S2048 | ▄█▅▇▁▄▆▄▅▃▄▆▃▅▆▄▅▄▅▄▅▅▅▃▄▄▅▅▄▄▄▅▅▄▄▄▄▅▄▅▅▄▅▄▄▄▄▅▃▅▆▆▄▅▄▅▆▄▃▄▄▄▄▄ | 1.01 | 1.04 | 1.04 | 1.01 | 1.01 | 1.02 | 1.01 |

¹ One tick per measured batch size, in ascending order; height is log-scaled within each row. Numeric columns show selected batch sizes.

</details>

<!-- /glm5-inline -->

[Per-coordinate paired speedups and median latencies (CSV)](plots/glm5/schedule_trials.csv)

**Standalone router:** job **407939** removed temporary logits-validation masks but lost against the frozen reference at M=14, 25 and 45. Job **407944** also fused the selected-weight gather and index conversion: it beat the reference at **60/64** sizes, losing at M=7, 10, 16 and 17 (worst **0.937×**). The losses moved, so neither run justifies a fixed batch blacklist or an unconditional dispatch change.

## Sparse indexer holdouts

Job **407945** retested the two projected-indexer cases flagged in the qualification review. With fixed C++ validation and masking, extend with no completed pool was **1.13× faster cold** than the frozen caller (paired process range **1.09–1.15×**); decode with only the first row active was **1.10× faster** (**1.05–1.13×**). All three processes favored the candidate in both cases. Active decode gained **1.25× at M=8** and **2.06× at M=33**. Outputs, selection indices and committed cache/ring bytes matched on ten synthetic fixtures.

In first-live decode, the query-weight multiply alone took about **0.50 ms reference versus 0.51 ms candidate**. The speedup was in the complete caller, not a faster matrix multiply. These results resolve the two named holdouts, not a whole-family roofline or a serving change.

## Router decision: retain the existing native kernel

| Review Question | Answer (M=32, `router` subgraph, job `407574`, streaming, EMR) |
|---|---|
| **Q1a. Compute roofline gap (by dtype)** | Achieved **`58.4 GFLOP/s`** — **`1.77%`** of FP32 (`3.29 TF`, **`98.23%` gap**); **`0.33%`** of BF16/FP8 AMX (`17.59 TF`, **`99.67%` gap**). *(Pending (whole-caller FLOPs/bytes not yet verified; isolated subgraph only))* |
| **Q1b. Reason for compute gap** | BW/latency-bound at M=32 (`AI=15.15 < 17.87` FP32 ridge) with narrow `N=288` experts and top-k/group-selection + wrapper overhead; even at M=64 (`AI=28.77 > 17.87`) selection/dispatch leaves a `96.7%` FP32 gap. |
| **Q1c. Mechanisms to fix compute gap** | Retain existing native donor; fuse FP32 router GEMM + sigmoid + bias + group-topk into a single AVX-512 pass and avoid 16-thread OpenMP fork-join at M≤8. |
| **Q2a. Memory-BW roofline gap & AI vs. ridge** | Achieved **`3.85 GB/s`** (**`2.09%`** of `184.04 GB/s`, **`97.91%` gap**); kernel **`AI = 15.15 FLOP/B`** vs. machine ridge **`17.87`** (FP32) / **`95.60`** (BF16) on `4.98 MB`. |
| **Q2b. Reason for memory-BW gap** | Only `4.98 MB` logical bytes (L2/L3-resident); achieved `3.85 GB/s` (`9.62 GB/s` at M=1) is gated by small-N `288`-expert dispatch and selection branches rather than DRAM streaming. |
| **Q2c. Mechanisms to fix memory-BW gap** | Fuse router GEMM + bias + group-topk in one serial/low-thread AVX-512 kernel without 16-worker OpenMP barriers. |
| **Q3. Latency-bound? (Why & mitigation)** | **Yes (`M=1–32`, small-N dispatch + selection latency)** — takes `491.7 → 635.4 → 1,293.6 → 1,389.4 µs` vs. `25.7–45.9 µs` model. **Mitigation:** single-pass fused AVX-512 GEMM + group-topk without 16t fork-join. |

EMR jobs **407951 and 407952** used layer-4 checkpoint weights and replayed activations. At every M=1–64, the alternative matched reference expert IDs, weights and layouts, including tie and correction-bias controls. It did **not** demonstrate a consistent speed advantage: **14 batch-size/cache-condition combinations** were slower than the existing native kernel in both jobs. Against the frozen CPU reference, no loss repeated across jobs, but the holdout minimum was **0.986× warm and 0.989× cold**. Even repeated timings of the identical native kernel varied. Retain the existing kernel; there is no evidence for a batch-size exception list or a change to serving dispatch. This resolves the implementation choice, not whole-family roofline qualification.

## Fresh attention and sparse physical remapping

| Review Question | Answer (M=32, `tail` subgraph, job `407580`, streaming, EMR) |
|---|---|
| **Q1a. Compute roofline gap (by dtype)** | **N/A (`0` committed GEMM FLOPs)** — *(Pending (whole-caller FLOPs/bytes not yet verified; isolated subgraph only))*. |
| **Q1b. Reason for compute gap** | Non-GEMM top-k / causal tail append (`0` committed GEMM FLOPs in `tail`; enclosing scorer GEMM FLOPs pending); comparison/selection control-flow and M≥16 OpenMP dispatch cliff dominate. |
| **Q1c. Mechanisms to fix compute gap** | Use serial AVX-512 partial selection below M=16 and fuse pooled scoring + causal tail append + physical token remap (`3.68×` caller speedup proven in job `409939`). |
| **Q2a. Memory-BW roofline gap & AI vs. ridge** | Achieved **`1.15 GB/s`** (**`0.63%`** of `184.04 GB/s`, **`99.37%` gap**); kernel **`AI = 0.00 FLOP/B`** (bytes-only) vs. machine ridge **`17.87`** (FP32) / **`95.60`** (BF16) on `524.8 KB`. |
| **Q2b. Reason for memory-BW gap** | Cache-resident `0.52 MB` at M=32 (`16 KB–1.05 MB`); stays `26.5–39.6 µs` at M=1–8 then jumps 12× to `456 µs` at M=32 (`1.15 GB/s`) from OpenMP wakeup and selection branches. |
| **Q2c. Mechanisms to fix memory-BW gap** | Keep serial AVX-512 partial selection for M<16 and fuse scoring + tail append + physical remap (`3.68×` in job `409939`). |
| **Q3. Latency-bound? (Why & mitigation)** | **Yes (selection control-flow + 12× cliff at M=16)** — `26.5 → 39.6 → 456.1 → 469.3 µs`. **Mitigation:** serial AVX-512 partial selection at M<16 + fused scorer/tail/remap dispatch (`3.68×`, job `409939`). |

In EMR job **407955**, fresh no-prefix BF16 attention matched the frozen caller’s output and cache bytes at every M=1–64 with cache saving both on and off. The median cold speedup across those 128 cases was **1.31×**. The only slower median was **M=1 with cache saving enabled (0.92×)**; retain the existing path there rather than enabling the candidate unconditionally. At M=64 with saves, the frozen caller took **156.5 ms**, the native caller **116.7 ms**, and the matched FP32 compute component **97.8 ms**. The component excludes caller work and is not a whole-operation ceiling.

Invalid selections were rejected before cache writes; score overflow preserved the reference’s post-write state. Six tied sparse-remap cases matched selected indices, outputs and cache contents, with **1.44–2.24×** cold speedups.

<!-- glm5-inline -->

![Fresh BF16 attention at each M with cache save enabled and disabled](https://bharat-kaul.github.io/sglang-cpu-opt/images/9bb01289dd8526be2b2ff83f51543f82dc1c8f60225bec4e84b8208565bfe55f/docs/plots/glm5/fresh_attention_cold_v1.png)

<details><summary>Show numeric data</summary>

| Series (×) | Trend by M¹ | M1 | M2 | M4 | M8 | M16 | M32 | M64 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| cache_save: 0 | ▂▂▂▁▁▃▃▄▄▅▄▆▅▅▇▆▇▇▆▆▇▆▆▇▆▇██▇▇▇█▇▇▇▇▇██▇▇▇█▇██████▇▇████████████ | 1.11 | 1.08 | 1.06 | 1.17 | 1.28 | 1.33 | 1.33 |
| cache_save: 1 | ▁▄▃▄▄▄▅▆▆▆▆▆▇▆▇▆▇▇▇▇▇▇▇▇▇▇█▇▇▇▇█▇███▇█▇████████▇████████████████ | 0.92 | 1.06 | 1.09 | 1.22 | 1.21 | 1.31 | 1.34 |

¹ One tick per measured batch size, in ascending order; height is log-scaled within each row. Numeric columns show selected batch sizes.

</details>

<!-- /glm5-inline -->

[All 128 cold comparisons and component timings](plots/glm5/fresh_attention.csv)

## Prefixed KDA and mixed chunk boundaries

Job **407956** checked nonzero-prefix inputs at every M=1–64, including continuation calls. Outputs and both committed state pools matched the frozen CPU reference byte-for-byte. Median cold speedups ranged from **1.37–2.28× versus frozen** and **1.003–1.075× versus the previous optimized caller (407927)**.

Job **407954** exposed a one-byte output mismatch for packed lengths `[65,16,1,2,0]` in both native paths. A fixed rule using the frozen implementation on nonfused mixed multichunk calls passed all five mixed cases in 407956. For the failing input, that correct path ran at **0.576×** the speed of the incorrect native path. The latter is not an eligible performance baseline. Native handling of this mixed case remains open.

**Native repair (407957, 407961).** The first FP32 state projection at token 65 diverged after native staging made a transposed V/K state row contiguous. Preserving the reference strides fixed the result without changing tolerances. The old binary reproduced both historical one-byte errors; both repaired native paths matched frozen output, both state pools and continuation results across 38 replay and independent cases without the frozen fallback. This is correctness evidence; the repaired mixed path needs its own timing before a speedup can be claimed.

**Repaired native timings (407968).** With both state commits inside the timer, direct/staged were **1.72×/1.74× faster** than the correct frozen caller on the original mixed-cross extend and **1.39×/1.42×** on its continuation. Across five held-out permutations and their continuations the range was **1.38–1.76×**. Output and both pools matched frozen bytes. No tested case needed the frozen fallback for performance. Against older native paths, only byte-verified controls were eligible: the worst observed slowdown was **4.3%** for direct at prefixed M=1. The erroneous old mixed-cross result is excluded.

**M=1 cache-save specialization (407971).** An independent cold sweep tested a fixed C++ path for the previous exception. At M=1 with cache saving on, it took **0.887 ms**, versus **2.399 ms** frozen and **2.301 ms** for the prior native caller. Across all 128 batch/save combinations, outputs and cache bytes matched, and no median regressed against frozen. Outside the specialization, the lowest measured speedup against the prior native caller was **0.962×** (M=12, cache saving off). Invalid-input rejection and write-before-overflow ordering were preserved. Job 407970 is excluded: it failed on an overflow-test literal.

## Data and reproduction

**Qualification update through 407952:** 16 of 17 families have no loss on their current named source comparisons (14 previously clean, plus two resolved sparse-indexer holds). The remaining family retains its existing native router; the alternative was not promoted. No family yet has both complete caller coverage and a matched whole-family roofline. The 576 comparisons of feasible schedules across three families do not establish ceilings. Priority caller gaps are prefixed KDA, fresh no-prefix attention and sparse physical remapping.

[Exact plotted ratios (CSV)](plots/glm5/measurements.csv) · [Source artifact names and SHA-256 hashes](plots/glm5/sources.json) · [Evidence exporter](../plugin/validate/export_glm5_journey.py) · [Chart renderer](../plugin/validate/plot_glm5_journey.py)

To render from the portable CSV, run `python -B plugin/validate/plot_glm5_journey.py` from the repository root with `rsvg-convert` available. To refresh the data from the cluster, run `python -B plugin/validate/export_glm5_journey.py <campaign-reference-probes-directory>` first. For new measurements, add the completed paired evidence to the exporter, update the interpretation here, version any changed PNG filenames and run `python plugin/validate/check_doc_images.py`. Baseline-only profiles, failed jobs and queued caller trials do not produce speedup curves.
