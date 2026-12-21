# DSv4-Flash CPU — end-to-end wall time: baseline & progressive improvement

Live ledger of the **North-Star metric** — end-to-end tok/s for DeepSeek-V4-Flash on CPU — as each authored
kernel is integrated into the serving path. This is the **Phase 2** deliverable of the
[methodology playbook](methodology-playbook.md#phase-2--north-star-end-to-end-wall-time); the per-kernel
standalone results live on the [kernel-pilot performance page](kernel-pilot-performance.md).

## Stage 1 + Stage 2 Performance Improvement Journey (2026-12-14, Real-Weight EMR)

Auditing the `main` serving path uncovered three wiring/fusion gaps: (1) serving sparse attention called a naive scalar loop instead of an active-key-compacted oneDNN SGEMM + AVX-512 Cephes `exp512_ps`, (2) `indexer_topk` ran twice back-to-back while `indexer_logits` materialized a `[N, S, D]` broadcast copy of shared `ck[S, D]`, (3) Q/K norm+RoPE and MHC pre/post glue ran eager PyTorch, and (4) `fused_experts_cpu` / `shared_expert_cpu` launched **4 + 3 separate OpenMP fork-join regions** per layer.

- **Stage 1 (All-C++/AVX-512 wiring):** fixed duplicate `indexer_topk`, added zero-copy `indexer_logits_shared`, replaced scalar `sparse_attend_masked` with per-query active-key-compacted oneDNN SGEMM + AVX-512 `exp512_ps`, and ported Q/K norm+RoPE and MHC pre/combine+norm/post to AVX-512 C++ ([dsv4_elementwise.cpp](../plugin/kernels/dsa_pilot/dsv4_elementwise.cpp)).
- **Stage 2 (Single-region cooperative MoE + Socket-local TP2):** collapsed all 4 routed MXFP4 MoE stages and all 3 shared-expert stages into **one `#pragma omp parallel` region** per call with flat dynamic `(mb, nb)` decode scheduling ([dsv4_moe_single_region.h](../plugin/kernels/dsv4_moe_single_region.h), verified **bit-exact** `max_diff = 0.0` against the original multi-region path), plus dual-socket local-DRAM **TP2** (`32t/rank`, 64 cores total).
- **M1 + M2 Follow-Up Mitigations (2026-12-20, Job `437586` + GSM8K `437602`):**
  - **M1 (`mhc_pre_fused_cpu`):** fused `hc_pre` prologue + 20-iter Sinkhorn + `hc_combine` + RMSNorm into one OpenMP region with zero intermediate allocations (2.03–3.83× standalone on EMR `433312`).
  - **M2 (`sparse_attend_masked_bf16_amx`):** native BF16 Intel AMX `_tile_dpbf16ps` active-key-compacted sparse attention with zero FP32 Q/KV upcast (1.28–1.66× standalone on EMR `433312`).
  - **3-node EMR paired A/B (`437586`, `stage12_m12 / stage12_prev`):** **+5.5% to +12.2% prefill** and **+6.4% to +23.8% decode** on top of Stage 1+2 (`B32/S128`: **214.6 tok/s prefill / 46.4 tok/s decode** on 1 socket; `B1/S1024`: **191.5 tok/s prefill / 5.86 tok/s decode**, **1.238×** decode). Same-build **1,311-Q GSM8K (`437602`)**: **1,254 / 1,311 (95.65%, 0 invalid)**, **`eager == 0`** across all 8 shards (+0.76 pp over Stage 1+2, +0.68 pp over matched GPU 94.97%).

![DeepSeek-V4-Flash Stage 1+2 + M1/M2 real-weight EMR progression](https://bharat-kaul.github.io/sglang-cpu-opt/images/e0bf42c0c100c9a17d69a9316da8e7a22cfadd9df01febeb41c4a1606640d9e3/docs/plots/dsv4_stage12_emr_v2.png)

[Open Stage 1+2 + M1/M2 progression chart directly](https://bharat-kaul.github.io/sglang-cpu-opt/images/e0bf42c0c100c9a17d69a9316da8e7a22cfadd9df01febeb41c4a1606640d9e3/docs/plots/dsv4_stage12_emr_v2.png) if the embed is blank. · [Vector chart](plots/dsv4_stage12_emr_v2.svg) · [Stage 1+2 JSON](../plugin/validate/results/dsv4_stage12_emr_429141_429142.json) · [M1+M2 JSONs](../plugin/validate/results/stage12_m12) · [Chart generator](../plugin/validate/plot_dsv4_stage12.py).

### 3-Node Replicated Real-Weight EMR Results (Jobs `429141`/`429142` + M1/M2 Paired A/B `437586`)

| Workload | `base` (`main`, 1-sock 32t) | `stage1` (All-C++ AVX-512) | `stage12` (+1-Region MoE) | **`stage12_m12` (+M1/M2 BF16 AMX)** | Paired `m12 / stage12` (3-node range) | `stage12_tp2` (2-sock 64c) |
|---|---:|---:|---:|---:|---:|---:|
| **B1 / S128 Prefill** | 60.98 tok/s | 65.53 tok/s (1.07×) | 72.85 tok/s (1.21×) | **77.69 tok/s** (**1.28×**) | **1.055×** [1.010–1.073×] | **95.87 tok/s** (1.57×) |
| **B1 / S128 Decode** | 4.91 tok/s (203.6 ms) | 5.24 tok/s (1.08×) | 5.35 tok/s (1.09×) | **5.72 tok/s** (174.8 ms, **1.16×**) | **1.064×** [1.064–1.086×] | **5.76 tok/s** (1.17×) |
| **B32 / S128 Prefill** | 146.71 tok/s | 189.17 tok/s (1.28×) | 192.33 tok/s (1.30×) | **214.55 tok/s** (**1.38×**) | **1.063×** [1.058–1.072×] | **211.99 tok/s** (1.44×) |
| **B32 / S128 Decode** | 38.37 tok/s (834.1 ms) | 41.18 tok/s (1.07×) | 45.70 tok/s (1.19×) | **46.41 tok/s** (689.5 ms, **1.29×**) | **1.086×** [1.024–1.088×] | **51.94 tok/s** (1.35×) |
| **B1 / S1024 Prefill** | 122.92 tok/s | 162.98 tok/s (1.32×) | 171.98 tok/s (1.43×) | **191.51 tok/s** (**1.60×**) | **1.122×** [1.104–1.125×] | **185.01 tok/s** (1.51×) |
| **B1 / S1024 Decode** | 4.76 tok/s (210.0 ms) | 5.03 tok/s (1.06×) | 5.38 tok/s (1.16×) | **5.86 tok/s** (170.6 ms, **1.44×**) | **1.238×** [1.205–1.256×] | **5.60 tok/s** (1.18×) |
| **B64 / S128 Decode** | — | — | — | — | — | **72.95 tok/s** (877.3 ms) |

- **Strict dispatch provenance (`INTEL_CPU_DSV4_CK_STRICT=1`):** **`eager == 0`** across all hot ops including `mhc_pre_fused` and `sparse_attend_bf16_amx` on all 3 A/B nodes and all 8 GSM8K shards.
- **Same-build full 1,311-question GSM8K signoff (M1+M2 job `437602`, staggered 8 shards, 3.72 EMR node-hours):** **1,254 / 1,311 (95.65%)** with **0 invalid** answers and **`eager == 0`** across all 8 shards — **+0.68 pp** vs. matched GPU (**1,245 / 1,311 = 94.97%**) and **+0.76 pp** vs. prior Stage 1+2 (`429394`/`429395`: **1,244 / 1,311 = 94.89%**). [M1+M2 GSM8K JSONs](../plugin/validate/results/stage12_m12/gsm8k_437602) · [Stage 1+2 GSM8K JSON](../plugin/validate/results/dsv4_stage12_gsm8k_429394_429395.json).

### Matched Real-Weight GNR Confirmation (`pcl-gnrap01`, Job `430918`, 3 Reps/Arm)

Single-node paired confirmation on Granite Rapids (`pcl-gnrap01`, 6 SNC domains, 251 GiB/domain; TP1 = 32t on NUMA 0 with `--mem-fraction 0.15`; TP2 = 64c across NUMA 0|1 with `--mem-fraction 0.25`):

| Workload | `gnr_base` (1-SNC 32t) | `gnr_stage12` (1-SNC 32t) | Paired `stage12 / base` | `gnr_stage12_tp2` (2-SNC 64c) | `tp2 / base` |
|---|---:|---:|---:|---:|---:|
| **B1 / S128 Prefill** | 43.99 tok/s | **55.00 tok/s** | **1.250×** | **82.90 tok/s** | **1.884×** |
| **B1 / S128 Decode** | 4.25 tok/s (235.6 ms) | **4.52 tok/s** (221.1 ms) | **1.065×** | **5.06 tok/s** (197.7 ms) | **1.192×** |
| **B32 / S128 Prefill** | 121.68 tok/s | **154.36 tok/s** | **1.269×** | **181.35 tok/s** | **1.490×** |
| **B32 / S128 Decode** | 35.04 tok/s (913.2 ms) | **40.79 tok/s** (784.5 ms) | **1.164×** | **55.05 tok/s** (581.2 ms) | **1.571×** |
| **B1 / S1024 Prefill** | 97.31 tok/s | **129.53 tok/s** | **1.331×** | **151.96 tok/s** | **1.562×** |
| **B1 / S1024 Decode** | 4.23 tok/s (236.6 ms) | **4.80 tok/s** (208.2 ms) | **1.136×** | 4.12 tok/s (242.7 ms) | 0.975× *(B=1 AR overhead)* |
| **B64 / S128 Decode** | — | — | — | **63.52 tok/s** (1007.6 ms) | — |

- **Cross-architecture exactness:** Every GNR arm reproduced the **exact same greedy output token SHA-256** as EMR (`e96ffd047e00`, `7ce24dbc3ea9`, `943327db9725`, and TP2 `0fe3a22a6048`, `acce3cdd941d`, `6dc5f2e64493`, `40a3119e5e10`) with **`eager == 0`** across all 11 hot ops. Raw JSONs: [plugin/validate/results/stage12_gnr/](../plugin/validate/results/stage12_gnr).

## Node comparison — baseline vs optimized (EMR, GNR) vs roofline

### Baseline versus EMR optimized versus GNR (2026-11-12)

The historical naive baseline and current real-weight results are shown
together below, with their different protocols labeled. **This is a
cross-experiment comparison, not a controlled baseline-to-optimized speedup
measurement.** The baseline is a 4L/8L dummy-weight extrapolation; EMR optimized
and GNR use the full 43-layer real model. Only the latter two are matched runs.

<!-- dsv4-comparison:start -->
![Baseline versus EMR optimized versus GNR, with run types labeled](https://bharat-kaul.github.io/sglang-cpu-opt/images/e3c816e025ddaf7a5b14a4cbc2fea5ddecab7ae4d6c0577f23006632fc3a04a2/docs/plots/dsv4_baseline_emr_gnr_20261112_v5.png)

[Vector chart](plots/dsv4_baseline_emr_gnr_20261112_v5.svg).

| B32 / S128 | Historical naive baseline, dummy-weight proxy | EMR optimized, real weights, 2 replicas | GNR, real weights, 3 replicas |
|---|---:|---:|---:|
| Prefill tokens/s | 79.8 | 186.166 [184.982, 186.807] | 315.278 [315.095, 315.304] |
| Decode tokens/s | 36.2 | 53.321 [51.911, 53.456] | 63.034 [62.990, 67.491] |

Real-weight columns report socket medians [min, max] from three rounds, five
output tokens per request. The proxy baseline retains its originally reported
estimator; it is not relabeled as a three-round median. Historical baseline and
current runs also differ in host/configuration and timing protocol, not just
weights. No baseline-to-current speedup factor or shared roofline is inferred.
The historical optimized proxy remains in its own section below.

### Matched achievable roofline targets

**The roofline is an analytical workload-on-hardware prediction, not a measured model ceiling.**
The chart now shows two explicit scenarios for each deployment/phase. Hardware microbenchmarks
calibrate resource inputs; existing model measurements test the prediction. **No new full-model
run or accuracy evaluation was needed.** These estimates do not certify optimal kernels.

| B32 / S128, five output tokens, fixed32 per replica | Measured socket tokens/s | Central analytical scenario, approx. tok/s | Optimistic analytical scenario, approx. tok/s |
|---|---:|---:|---:|
| EMR prefill, two replicas | 186.166 | 203 | 298 |
| GNR prefill, three replicas | 315.278 | 321 | 473 |
| EMR decode, two replicas | 53.321 | 88 | 129 |
| GNR decode, three replicas | 63.034 | 125 | 180 |

These are **conditional scenarios, not confidence intervals or measured achievable ceilings**.
In particular, proximity to the central prefill estimate does **not** establish near-optimality:
changing the uncalibrated SIMD conversion/issue assumptions materially moves the prediction.
No certified percentage attained is reported.

The model uses source-derived matrix shapes, native packed weight/scale payloads and
the **existing forward schedule, checked across all 15 replica/round samples**:
16 prefill forwards of **256 tokens (two S128 requests)** and four decode forwards of
32 tokens at contexts129,130,131,132. A single M4096 prefill GEMM would model the wrong
weight reuse and expert occupancy. Only request-ending tokens compute vocabulary logits.
EMR's two replicas share NUMA domain0; GNR's three use separate domains0/1/2.
Multiplying one isolated replica's bandwidth by its replica count is not valid for EMR.
The same-domain versus separate-domain distinction matters even though both report socket throughput.

**Resource model.** For a fused packed contraction, use
`max(padded_FLOPs / AMX_rate, logical_bytes / BW, conversion_lane_ops / SIMD_rate)`;
the conversion term assumes a pipelined native implementation, not a widened weight tensor.
Other serialized stages add their own compute/memory/vector budgets and a declared native-call
cost. FP32 compressor, MHC and attention math use an FP32 resource, not AMX BF16 throughput.
The model includes attention/indexing, compressor projection/pooling/state, MHC, norms,
RoPE/quantization, routing/SiLU, embeddings/head, KV/activation movement and native dispatch.
Vector/transcendental costs are approximate instruction budgets, **not measured op rates**.
Loading, network/tokenization/sampling and current framework gaps are outside this optimized
phase-forward target, not claimed irreducible costs.

**Hardware inputs, three independent concurrent-process rounds, median [min,max]:**

| Same socket CPU/NUMA allocation as the bars | EMR | GNR |
|---|---:|---:|
| Logical read GB/s, 1GiB buffers per worker | 256.8 [255.8,260.2] | 758.6 [746.8,771.1] |
| Warm BF16 M32/K4096/N4096, TF/s | 6.74 [6.71,6.86] | 6.92 [6.40,6.97] |
| Warm BF16 M512/K4096/N4096, TF/s | 26.77 [26.51,28.17] | 39.40 [39.19,39.48] |

Jobs **402525 / 402526**; all replica work divided by a common timing span.
These are calibration inputs, not native packed-MoE ceilings. Memory rates count logical
bytes, not controller traffic. Both nodes had **turbo enabled**; this is a cross-run
Nov13 calibration against Nov12 model timing, not a frequency-pinned experiment.
[EMR raw samples/identity](../plugin/validate/results/dsv4_socket_calibration_emr_20261113.json),
[GNR raw samples/identity](../plugin/validate/results/dsv4_socket_calibration_gnr_20261113.json).

**Assumptions, not observations about current routing or best kernels:**

- Central/optimistic routing fits a coverage curve to the historical59 distinct experts at B32,
  yielding225 at256 tokens; expert occupancy is balanced within a forward and AMX work is
  padded to M16. The actual current distribution may differ.
- Each active expert includes **13,369,344 bytes** of MXFP4 weights **and scales**.
  Shared experts are FP8, **25,167,360 bytes/layer**. Checkpoint `wo_a` is FP8 but the
  current CPU path retains BF16; this extra runtime weight traffic is included.
- Central/optimistic use75%/100% of the warm GEMM calibration and50%/75% of a
  nominal AVX-512 issue model (EMR1.9/GNR2.0 GHz, not measured all-core clocks).
  Conversion assumes **four SIMD lane operations per weight**. These rate-transfer
  and instruction budgets are assumptions, not assembly counts or standalone measurements.
- Active expert weights stream once per forward; KV is shared across heads with fused
  attention and no intermediate-score DRAM. Native call cost is5us/1us. Cross-layer
  cache reuse is not credited. There is no percentage fitted to current model runtime.

**Sensitivity and falsification.** Holding other central assumptions fixed:

| Changed assumption | EMR prefill | GNR prefill | EMR decode | GNR decode |
|---|---:|---:|---:|---:|
| Uniform routing instead of historical59 curve | 183 | 290 | 45 | 67 |
| Two expert-weight/conversion passes instead of one | 113 | 179 | 51 | 76 |
| Two conversion lane ops/weight instead of four | 334 | 533 | 137 | 184 |
| Eight conversion lane ops/weight instead of four | 113 | 179 | 51 | 76 |

All entries are analytical tok/s, not measurements. The deliberately cautious **joint**
stress scenario (uniform routing, two passes,50% GEMM rate,25% SIMD issue,20us calls)
predicts51/81 prefill and12/19 decode tok/s (EMR/GNR). Existing measurements already
**contradict that joint scenario as a ceiling**. It remains in the output with an explicit
contradiction disposition; we neither clamp it nor claim that it identifies which
assumption is wrong. Some one-at-a-time scenarios are similarly contradicted.
A short packed-conversion/occupancy microbenchmark is the most useful next refinement
if tighter targets are needed; another full-model load is not a prerequisite.

**Central analytical time budget (socket phase seconds, not profiling):**

| Op family | EMR prefill | GNR prefill | EMR decode | GNR decode |
|---|---:|---:|---:|---:|
| Routed MXFP4, including tile occupancy and conversion | 32.040 | 30.438 | 2.101 | 1.996 |
| Dense/shared projections | 4.858 | 4.948 | 0.607 | 0.883 |
| Compressor projection, FP32 | 1.290 | 1.226 | 0.042 | 0.040 |
| Attention, FP32 | 0.887 | 0.843 | 0.056 | 0.053 |
| Fused vector work | 0.818 | 0.549 | 0.032 | 0.023 |
| MHC projections, indexer, pool/state, embedding/head | 0.398 | 0.252 | 0.068 | 0.088 |

The large routed-conversion term is a **model hypothesis**, not measured bottleneck attribution.
Complete unrounded budgets, scenarios and sensitivities are in the
[analytical record](../plugin/validate/results/dsv4_socket_roofline_analytical.json);
[inputs](../plugin/validate/results/dsv4_socket_roofline_inputs.json) retain checkpoint-header
shapes/bytes/hashes, schedule hashes and existing measurement provenance.
Reproduce without a model load, using the
[model/chart generator](../plugin/validate/model_socket_roofline.py):

```bash
python plugin/validate/model_socket_roofline.py
# To render: add --plot /tmp/dsv4_socket_roofline (requires rsvg-convert).
```

Changing the plotted measurements does not change the predicted targets; a regression test
enforces that separation. See the
[matched target publication contract](methodology-playbook.md#matched-end-to-end-target-publication).

### Matched real-weight EMR versus GNR detail

| B32 / S128, five output tokens | EMR, current native path | GNR, same native path |
|---|---:|---:|
| Isolated request time, median [min, max], s | 39.305 [39.186, 39.423] | 48.779 [48.371, 50.882] |
| Socket complete-request generated tokens/s, median [min, max] | 6.571 [6.522, 6.604] | 11.134 [11.131, 11.227] |

Here "optimized" names the existing native implementation, **not** a claim of
best achievable performance. Both platforms ran main computation pinned to
`1ac61ec`; the later main `8109a40` commit changes documentation/skills only.
These results do not measure the older runtime on this `dsv4-tree-pilot` branch.
This publication changes documentation and the plot only.

![Measured short real-weight GNR versus EMR comparison](https://bharat-kaul.github.io/sglang-cpu-opt/images/fd6db7a74f41583540f571753e487748c3f5da02e69bb063fc3e18aebe3dae75/docs/plots/dsv4_socket_walltime_402060_402075.png)
<!-- dsv4-comparison:end -->

| Per-replica point | Isolated latency speedup | Socket request throughput ratio | Socket prefill throughput ratio | Socket decode throughput ratio |
|---|---:|---:|---:|---:|
| B1 / S3072 | 0.825x | 1.729x | 1.745x | 1.544x |
| B32 / S128 | 0.806x | 1.695x | 1.694x | 1.182x |
| B64 / S128 | 0.766x | 1.668x | 1.672x | 0.949x |

Above 1 favors GNR: latency speedup is EMR time / GNR time; throughput ratios
are GNR rate / EMR rate. Ratios use platform medians, not paired-trial ratios.
**GNR delivers 1.67–1.73x socket request throughput, but isolated requests are
slower at fixed32.** B64 socket decode has a lower GNR median with widely
overlapping sample ranges, not an established repeatable regression.

- **Deployment:** EMR has two TP1 replicas using 64 socket cores; GNR has three
  using 96 of 128 socket cores, each on a separate NUMA domain. Both use 32
  threads per replica. Batch is per replica, so socket concurrency is `2B`
  versus `3B`, not identical total concurrency.
- **Sampling:** two EMR / three GNR isolated-process samples; three socket rounds
  reuse those resident processes. Warmups excluded. Five output tokens means
  one prefill and four decode steps, not steady-state throughput or TTFT/ITL.
  No C4 candidate, full accuracy rerun, thread sweep or new kernel optimization.
- **Timing:** complete-request rate is `replicas * B * 5 / common_request_wall`;
  phase rates divide `replicas * B * S` (prefill) or `replicas * B * 4` (decode)
  by the earliest-to-latest forward span across replicas for that phase.
- **Evidence:** jobs EMR **402060** / GNR **402075**, source-bound raw
  reconciliation and exact generated-token agreement for these short probes.
  Recorded scheduler load/post-request samples passed no-swap/99%-local gates.
  GNR used remote-socket checkpoint page-cache prewarming for loading, not
  inference compute. This establishes fit only for the tested arrangement.
- **Unexplained observation:** GNR socket requests were faster than its earlier
  isolated requests. No measured mechanism supports a frequency/cache
  explanation or an ideal three-domain scaling claim.

See the pinned [full protocol, all sample ranges and provenance](https://github.com/bharat-kaul/sglang-cpu-opt/blob/d2dfa30625ee35bc1516fd5e1c1de2794dfe94fe/docs/e2e-wall-time.md#gnr-versus-emr-real-weight-comparison-and-socket-scaling),
[unrounded samples and run identities](https://github.com/bharat-kaul/sglang-cpu-opt/blob/d2dfa30625ee35bc1516fd5e1c1de2794dfe94fe/plugin/validate/results/dsv4_socket_walltime_402060_402075.json),
and [reconciler/chart generator](https://github.com/bharat-kaul/sglang-cpu-opt/blob/d2dfa30625ee35bc1516fd5e1c1de2794dfe94fe/plugin/validate/summarize_socket_walltime.py).

### Historical naive baseline versus optimized: dummy-weight proxy

**Historical record, not the denominator for the real-weight chart above.**
The following configuration, accuracy statements and roofline estimates belong
to the older experiment; they do not certify the current main runtime or supply
a matched real-weight naive baseline.

In particular, the green **~275 tok/s prefill** line below is an analytical estimate with an
assumed recoverable fraction, not a calibrated target for the current replicas. The historical
**678 tok/s decode** line is a full-node logical weight-streaming bound, not an established
achievable mixed-op target. Preserve those historical labels as provenance, not current acceptance.

![DSV4-Flash CPU wall-time — baseline vs optimized vs roofline, EMR and GNR](https://bharat-kaul.github.io/sglang-cpu-opt/images/8de20fd64a209adc5a2eb7bfa671ae7ee818bfea140f7ab06accab1a84639a00/docs/plots/dsv4_node_walltime_v6.png)

**43L two-depth extrapolation** (4L+8L dummy-weight proxy, **real-router guard ON** so routing matches the
real ~59 distinct experts/B=32 — see the mode-collapse note below). **Baseline** = fully naive (eager DSA +
OMP spin-wait + no thread-cap, the default first-run CPU path). **Optimized** = all authored C/AMX DSA kernels
(**dispatch-proven**, `eager=0`) + spin-wait OMP, all 128 cores. Operating point B=32, S=128. The accuracy of
the latest accuracy-fix configuration is measured separately: **GSM8K CPU 1246/1311 (95.04%) versus
fresh matched GPU 1245/1311 (94.97%)**. This does not revalidate the different performance configuration
above. See [accuracy closure and evaluated flags](dev/DSv4-accuracy-closure.md).

| EMR, 43L (two-depth) | baseline (naive) | optimized (C/AMX) | **speedup** |
|---|---:|---:|---:|
| **prefill** tok/s | 79.8 | 174.5 | **2.19×** |
| **decode** tok/s | 36.2 | 57.5 | **1.59×** |

*(Historical GNR proxy column remains unmeasured — ghost bars. The completed real-weight GNR results above use a different protocol and do not fill these bars.)* Matched-depth ratios
(4L and 8L, directly measured) agree with the extrapolation: prefill 2.18× at both depths, decode 1.32× (4L) /
1.44× (8L). Harness: [run_dsv4_perf_matrix.sbatch](../plugin/validate/run_dsv4_perf_matrix.sbatch), attribution
[run_dsv4_perf_attrib.sbatch](../plugin/validate/run_dsv4_perf_attrib.sbatch) (job 392780).

**Roofline position (honest, real-router, MEASURED EMR constants).** Roofline computed from a direct
uarch-probe of the EMR node (pcl-spr08: **AMX bf16 12.4 TFLOPS, DRAM 848 GB/s full-node**, job 392787):
**prefill ≈ 43% of the AMX compute roof** (409 tok/s), **decode ≈ 8% of the weight-streaming roof** (678 tok/s).
**But the 409 prefill roof is an IDEALIZED upper bound** — it counts only dense-GEMM (linear-layer) FLOPs and
assumes attention/DSA/MHC/norms/glue are free; only ~40% of real prefill wall-time is that GEMM, so 174.5 is
far closer to the achievable mixed-op ceiling than "43%" implies (**see "Prefill headroom" below**). **Decode
has large headroom** — and this **supersedes the earlier "~76% of roofline" claim**, which was a
**mode-collapse artifact**: a dummy-random
router collapsed routing onto a few experts, so `W_active` was ~2.3× too small and the proxy looked near-roof.
With the real router (correct `W_active` = 40 GB/step), the decode bound is **overhead/dispatch + the not-yet-
fused aten ops**, not raw BW.

### Roofline calculation (EMR + GNR — formulas + measured constants)

Both rooflines are rooted in **native-compute peak + DRAM bandwidth** (gap-ledger rule 13 — low-bit
experts/KV cut *bytes*, they do not raise a compute ceiling the HW lacks). Constants are **measured** per node
by the uarch-perf-probe ([tools/uarch_perf_probe](../tools/uarch_perf_probe); EMR job 392787, GNR job 372840).

| measured constant | **EMR** (pcl-spr08, 2 NUMA) | **GNR** (pcl-gnrap01, 6 NUMA) |
|---|---:|---:|
| AMX bf16 compute peak | **12.4 TFLOPS** | **30.9 TFLOPS** |
| DRAM BW, per-domain | 328.9 GB/s | 226.3 GB/s |
| DRAM BW, full-node (triad) | **848 GB/s** | **2152 GB/s** |

**Prefill (TTFT) — compute-bound.** `prefill_tok/s_roof = AMX_bf16_peak / FLOPs_per_token`.
FLOPs/token (43L, linear layers only, 2 MACs/param) = **30.2 GFLOP** = MLA proj + MoE active-experts
(top-6 + 1 shared) + router, summed over 43 layers.
- EMR: `12.4e3 / 30.2 = ` **409 tok/s** → optimized 174.5 = **43%**.
- GNR: `30.9e3 / 30.2 = ` **1023 tok/s** (the higher AMX peak raises the ceiling; GNR measured bars pending).

> **⚠ This prefill roofline is IDEALIZED** — linear-layer **dense-GEMM FLOPs only**, at the **resident** AMX
> peak. It assumes attention/DSA/MHC/norms/softmax/glue cost nothing. See **"Prefill headroom"** below for the
> per-op attribution (only ~40% of prefill is that GEMM), why 409 is structurally unreachable, what's actually
> recoverable, a **refined (additive) roofline**, and how to **validate the headroom cheaply before investing**.

**Decode (TPOT) — memory-bound (weight-streaming).** `decode_tok/s_roof = B / (W_active / BW_full-node)`,
where **`W_active`** = bytes read per decode step = per layer `[ distinct_experts(B)·fp4_bytes_per_expert +
shared_expert + dense/attn fp8 ]`, summed over 43 layers, **with REAL routing** (the mode-collapse guard):
- distinct_experts(B=32) ≈ **59** (measured, not dummy-random's ~135) × **12.58 MB/expert** (fp4: 3·moe_inter·H·0.5 B) = 742 MB/layer
- + dense/attn (fp8) ~175 MB/layer + shared ~13 MB/layer → **≈0.93 GB/layer × 43 = `W_active` ≈ 40 GB/step**
- EMR: `32 / (40 / 848) = ` **678 tok/s** → optimized 57.5 = **8%** (large headroom; overhead/dispatch-bound).
- GNR: `32 / (40 / 2152) = ` **1721 tok/s** full-node theoretical (a single tp=1 rank rarely saturates all 6
  domains, so treat as an upper bound; GNR measured bars pending).

> **⚠ The 678 decode roofline is idealized — but decode is BW-bound BY NATURE, latency-bound BY
> IMPLEMENTATION (a 12–62× gap that IS the opportunity).** Decode streams each weight once per step and
> reuses it ~M times, so it *should* approach the weight-streaming roofline. It doesn't: measured decode is
> **12× above the BW floor at M=32** (557 ms/step vs a 47 ms floor → **92% non-streaming overhead**) and
> **62× at M=1** (654 ms vs 10.6 ms → **98% overhead**). **This is a latency/overhead problem, not a
> physics ceiling.**
>
> **Correction (supersedes an earlier "~63 tok/s achievable" claim, which was WRONG).** The ~63 figure was
> derived as *"decode is ~88% C/AMX dispatched → only ~15% recoverable → 57.5/0.91 ≈ 63"* — it conflated
> **"dispatched to a C kernel" with "running at the kernel's roofline."** They are not the same: our own
> data shows `moe.expert_apply` (the C kernel) runs at **8 threads = 0.1 ms but 120 threads = 5175 ms** — a
> ~50,000× *threading* pathology; the kernel hits its floor at low threads but runs far above it otherwise.
> So "dispatched" ≠ "efficient," and the real achievable is the **BW roofline** (94 @ M=1 → 678 @ M=32 →
> 861 @ M=64), not 63. **The decode optimization thesis is to close the 12–62× latency gap** via (1)
> **thread right-sizing** (parallelize across experts/layers, not within a tiny M=1 GEMM), (2)
> **BRGEMM/grouped-expert GEMM** (one batched weight-stream instead of ~258 tiny per-expert launches/step),
> (3) **dispatch reduction / graph-capture**, and (4) **weight prefetch/overlap** — the Kimi-K3 single-stream
> levers. Larger batch *also* helps (amortizes fixed cost), but it is not the only lever. *(Sizing run:
> `run_dsv4_decode_reassess.sbatch`, job 393516 — thread sweep + per-op-vs-BW-floor attribution at M=1.)*

**Batch-sensitivity of the decode roofline (MoE: `W_active` GROWS with B).** Because more batch activates more
*distinct* experts, `W_active(B)` rises with B, so the decode roofline grows **sub-linearly** — doubling B does
**not** double the ceiling. Fitting a coverage model `distinct(B) = 256·(1−(1−p)^B)` to the measured
`distinct_experts(32) = 59`:

| B | distinct experts | `W_active` (GB) | decode roofline (tok/s) | × vs B=32 |
|--:|--:|--:|--:|--:|
| 16 | ~31 (est.) | ~25 | ~554 | 0.82× |
| **32** | **59 (measured)** | **40** | **678** | 1.00× |
| **64** | **~104 (est.)** | **~63** | **~840** | **~1.24×** |
| 128 | ~166 (est.) | ~96 | ~1130 | ~1.67× |

So the **decode roofline at M=64 ≈ ~840 tok/s (+24% vs M=32), not 2×** — the MoE expert-set growth (`W_active`
40 → ~63 GB) eats most of the batch gain, until experts saturate (all 256 → `W_active` ~143 GB, after which the
roofline grows linearly again). `distinct(64)` is **estimated** (coverage model fit to the single measured
point) — measure it directly with `INTEL_CPU_DSV4_EXPERT_HIST=1` to firm it up. **More important than the
roofline shift:** achieved decode improves *more* at M=64 by amortizing the per-step overhead (decode is
latency-bound at B=32), which is the real reason to raise batch.

*Why the old "~76% of roofline" was wrong:* it used dummy-random routing → ~135 "distinct" experts is actually
a collapsed subset, so the proxy under-read expert bytes (`W_active` ~2.3× too small) and looked near-roof. The
real-router `W_active` = 40 GB is the honest number.

## Prefill headroom — the 409 tok/s roofline is IDEALIZED (dense-GEMM only)

The **409 tok/s prefill roofline is a loose upper bound, not a reachable target.** Its denominator counts
**only the linear-layer dense-GEMM FLOPs** (30.2 GFLOP/token: MLA proj + MoE experts + router) at the
**resident** AMX peak (12.4 TF), and assumes the rest of the forward — attention (DSA sparse O(S²) +
lightning-indexer), MHC hash-clustering, softmax, norms, masking, and all layout/dtype glue — is **free**. It
isn't. A **wall-clock, category-tagged** attribution of a real prefill (job 393238, full 43L real weights, real
routing, B=32 S=128, optimized throughput config; `INTEL_CPU_DSV4_TIMEIT` boundary timers, parent timers
`moe`/`dsa.mla.attend` excluded to avoid double-count) confirms only **~41% of prefill wall-time is the AMX-GEMM
work the roofline models** (self-profiler had estimated ~40% — the wall-clock measurement validates it):

| prefill leaf (wall-clock) | bucket | % of timed leaves | in the 409 roofline? |
|---|---|---:|---|
| **`mla.b.mask`** (per-token Python mask-construction loop) | **glue** | **27.6%** ← #1 target | ❌ assumed free |
| `mla.b.pv` (attention PV GEMM) | kernel | 18.9% | ✅ |
| `moe.expert_apply` (MXFP4 experts) | kernel | 14.2% | ✅ |
| `mhc.hc_post` + `mhc.hc_pre` (MHC, eager) | torch | 16.7% | ❌ assumed free |
| `dsa.indexer` + `dsa.compressor` (eager) | torch | 14.8% | ❌ assumed free |
| `dense.fp8_linear` (MLA proj) | kernel | 7.8% | ✅ |

**Compute ≈ 41% / recoverable overhead ≈ 59%** of timed leaves. **⚠ The end-to-end prefill value of attacking
the `mla.b.mask` region is currently UNVALIDATED — both measurements that claimed to settle it are unreliable
(see below).** The `mla.b.mask` leaf (a per-token Python loop that materializes the coverage mask) *looked* like
the #1 recoverable target at ~28% of timed leaves, so we vectorized it (bit-exact, proven over 4000 fuzz cases +
in-situ assert) and cut the region from 8.7s → 0.25s (35×). **Bit-exactness stands; the perf claim does not.**

**⚠ UNVALIDATED — two broken measurements (do not cite either as proof):**
- The earlier `ABLATE_MASK` **"+7.3%"** (job 393314) was a **confounded proxy** — it forced a DENSE mask that
  changed attention semantics (more keys attended), so its delta mixed the mask-construction cost with a changed
  PV workload. Not the mask-construction lever.
- The follow-up **interleaved A/B** (job 393518) that reported **"−0.2% = zero gain"** is **invalid**: it toggled
  `os.environ` *per-rep after `sgl.Engine` construction*, but the Engine runs the model in an `mp.Process` worker
  **subprocess** that never sees the client's post-spawn `os.environ`. **Both arms ran the identical (spawn-time)
  configuration** → the "loop vs vectorized" comparison was really the same code twice, so it proves nothing
  about mask vectorization. (Same class of bug invalidated the increment-1 MHC A/B; the fix is a worker-side
  control file re-read per forward — see `dsv4_decode_fusion_review_response.md`.)

**What stands (methodology, not this datum):** a TIMEIT *region-timer* leaf is **not** a critical-path
attribution — accumulated region time can overlap/hide behind concurrent AMX compute, so only a **valid**
counterfactual (worker-side toggle, measure end-to-end wall) can decide whether removing it moves wall-clock.
The vectorized mask is **kept** (bit-exact, cleaner); whether it is a prefill *lever* awaits a repaired,
worker-verified A/B at a matched operating point.

<details><summary>Earlier self_cpu-profiler estimate (superseded by the wall-clock measurement above)</summary>

An earlier `torch.profiler` self-time profile (job 390877) estimated ~40% GEMM / 26% glue / 24% eager / 10%
fallback-matmul. The wall-clock TIMEIT above supersedes it: it confirms the ~40% compute but, by timing the
actual op *regions*, reveals the glue is concentrated in one op (`mla.b.mask`) rather than diffuse across
thousands of `copy_`/`index` calls — a more actionable picture.
</details>

**Why 409 is structurally unreachable (Amdahl).** ~60% of prefill is non-dense-GEMM work that is
memory-/dispatch-bound and physically cannot run at the AMX compute peak. Even an *infinitely fast* GEMM leaves
that 60% → the ceiling for **this op graph** is far below 409. The AMX GEMMs are already ~76% of their own
roofline, so **the headroom is not in the kernels — it is in the work the roofline pretends is free.** Hence
**174.5 is much closer to the achievable mixed-op ceiling than "43%" suggests.**

**Recoverable vs irreducible (the real levers, each bounded):**
- **~26% glue → inter-kernel-fusion.** The 14,790 `copy_` calls are the seam tax (dtype/layout/staging between
  kernels); fuse layouts / emit kernel-native output. *Bounded:* some gather/unpack is irreducible for
  sparse-MoE + MXFP4.
- **~24% eager math → kernelize** the DSA/MHC/softmax/masking (the same "port the torch ops" lever as decode).
- **~10% fallback `mm`/`bmm` → route to the AMX kernel** (the MLA attention bmm that missed the tuned path).
- *Not a lever:* making the AMX GEMMs faster — already near their own roof.

Realistic recovery is a **fraction** of that ~60%, so prefill could plausibly move from 174.5 toward **~250–300,
not** to 409. *(The wall-clock TIMEIT above supersedes the earlier `self_cpu` over-weighting, but note the
single-op `mla.b.mask` recovery it seemed to localize is UNVALIDATED — see the two-broken-measurements note
above; the real prefill lever must be re-established by a valid, worker-verified counterfactual.)*

## B=1 decode headroom (the Xeon low-batch operating point) — a DIFFERENT target

Xeon is targeted for **low-batch latency**, so the decode recovery must be attributed at **B=1**, not B=32. The
wall-clock TIMEIT attribution at B=1 (job 393239, full 43L real weights, latency config: OMP passive +
decode-cap=8; parents excluded) shows a **different** picture from prefill:

| B=1 decode leaf (wall-clock) | bucket | % of timed leaves |
|---|---|---:|
| `moe.expert_apply` (MXFP4 experts — weight-streaming) | kernel | 35.5% |
| `dense.fp8_linear` (MLA proj) | kernel | 16.9% |
| **`dsa.compressor` + `dsa.indexer` (eager)** | **torch** | **19.9%** |
| **`mhc.hc_pre` + `mhc.hc_post` (eager)** | **torch** | **9.8%** |
| `mla.b.pv` (attention PV) | kernel | 8.8% |
| `mla.b.mask` + `mla.b.gather` (glue) | framework | 6.9% |

**Compute ≈ 63% / recoverable overhead ≈ 37%.** The decode recovery target is **NOT the mask** (only ~7% here,
vs ~28% in prefill) — it is the **~30% eager/torch DSA compressor + indexer + MHC**, i.e. the "port the torch
decode ops to kernels" lever, now **ROI-justified by measurement at the operating point that matters for Xeon.**
The MoE `expert_apply` dominates (35%) and is weight-streaming compute at ~50% of its floor (partially
recoverable via the already-found MoE thread-scaling lever, not fusion). Corroborating signs this overhead is
real and recoverable: at B=1 the DSA C-kernels-ON path (7.3 tok/s) was *slower* than OFF (8.4), and the
overhead-attribution found `moe.expert_apply` **inverse thread scaling** (8 threads 0.1 ms → 120 threads 5175 ms).

**KPI-framing lesson:** the prefill and B=1-decode recovery targets are **different** (mask-fusion vs
eager-op-kernelization). Attributing at a single operating point (B=32) under-weighted the decode fixed-cost
levers that define the Xeon low-batch value. **Attribute optimization decisions at the TARGET operating point.**

## A refined roofline (recommended) — an additive "achievable" ceiling, not one idealized line

The single-resource AMX roofline is a weak signal precisely because it hides everything it assumes free.
Replace it with an **additive time-budget roofline** that gives each op-class its *own* achievable rate:

> `T_prefill_floor = Σ_class ( Work_class / AchievableRate_class )`,  `tok/s_achievable = tokens / T_prefill_floor`
> - **dense GEMM** → FLOPs / **streamed**-AMX-achievable (NOT the resident 12.4 TF peak — use the
>   establish-achievable streamed-GEMM rate, which is materially lower)
> - **sparse attention / bmm** → bytes gathered / achievable gather-BW (O(S·topk), not O(S²) dense)
> - **elementwise / norms / softmax** → activation bytes (read+write) / cache-or-DRAM BW
> - **glue** → bytes copied / memcpy-BW (or an explicit irreducible-overhead floor)

Report **two numbers**: the **idealized AMX ceiling** (409 — loose upper bound) **and** the **achievable mixed
roofline** (Σ per-class floors — the real target). Then the meaningful signal is **achieved ÷ achievable-mixed**,
and **achievable-mixed ÷ idealized** quantifies how much of the gap is *structural* (unreachable without changing
the op graph). This is the `model-roofline-analysis` skill's per-op-class, Amdahl-ranked method applied as a time
budget.

**First-order DSv4 time-budget rooflines — ⚠ WITHDRAWN for prefill (the attribution they rest on was refuted).**

*Prefill — ~~`~275 tok/s`~~ WITHDRAWN.* This estimate applied a "~60% of the non-GEMM is recoverable" floor to
the region-timer op-class split (GEMM 40% / glue 26% / eager 24% / fallback-mm 10%). But the mask A/B (above)
showed the biggest "recoverable" item (mask, ~19% by region timer) gives **0% end-to-end** — its region time is
overlapped/hidden, not critical-path. So the region-timer "60% recoverable" is **not** a reliable basis for an
achievable roofline, and the ~275 is withdrawn. The honest statement: prefill is **~202 tok/s** (clean
throughput_bench baseline; the earlier 174.5 is a different, lower-reading harness — see note), the idealized AMX
roofline is 409, and the **true achievable is UNKNOWN pending counterfactual (not region-timer) attribution** of
what actually sits on the prefill critical path. *(Harness note: bench_one_batch read ~175–187 tok/s; the
interleaved throughput_bench reads ~202 — protocol differences, not a regression.)*

*Decode — ~~`~63 tok/s`~~ WITHDRAWN (the estimate was wrong).* The earlier derivation (*"~88% C/AMX → only
~15% recoverable → 57.5/0.91 ≈ 63"*) **conflated dispatch with efficiency** and is superseded. Decode is
weight-streaming by nature, so its achievable is the **BW roofline** (678 @ M=32), and measured 57.5 is **12×
below the BW floor** — a latency/overhead problem (per-step threading pathology + ~258 tiny per-expert GEMM
launches), not a near-ceiling state. The true achievable is being **measured** (thread sweep + per-op-vs-BW-floor
attribution, job 393516) rather than estimated; the lever is thread right-sizing + BRGEMM expert-grouping +
dispatch reduction (converting latency-bound → BW-bound), *and* larger batch. See the **decode reassessment** box
in "Node comparison" above.

> These two time-budget numbers are **analytical estimates** — the softest inputs are the *recoverable fractions*
> (prefill 60% of the non-GEMM; decode 60% of the non-kernel). The **counterfactual-ablation experiment below
> replaces those assumptions with MEASURED floors** before any kernel is authored.

## Validating recoverable headroom BEFORE investing (cheap counterfactual ablation)

Don't author fused kernels on faith. The reliable, cheap "burn a few tokens to be sure" test is a
**counterfactual ablation**: in a **timing-only** run (dummy weights, 4L/8L proxy — output correctness does not
matter), **remove / no-op the suspected-recoverable work and measure the prefill delta**:

| lever to test | ablation (timing-only, env-gated) | the delta measures |
|---|---|---|
| glue (~26%) | replace layout/dtype conversions + `copy_`/`cat` with pass-through / preallocated reuse | **upper bound** of inter-kernel-fusion gain |
| eager DSA/MHC/softmax (~24%) | swap the eager math for a cheap stand-in (identity/zeros) | upper bound of kernelizing it |
| fallback `mm`/`bmm` (~10%) | route to the AMX kernel (or no-op) | upper bound of routing it |

The measured speedup is the **maximum** recoverable (you fully removed the cost), so it **bounds the ROI before a
single kernel is written**: if ablating glue + eager-math buys <15%, don't invest; if it buys 30–40%, build the
real fused kernels. Complement with **env-gated boundary timers** (wall-clock, to correct the `self_cpu`
over-weighting) and the **isolation microbench vs roofline floor** already in `operating_point.json`; gate each
lever on the **Amdahl bound** `share × (1 − floor/measured)` before committing. Method per the
**overhead-attribution** + **kernel-feasibility-gate** skills; harness:
[run_dsv4_perf_attrib.sbatch](../plugin/validate/run_dsv4_perf_attrib.sbatch).

## Decode (TPOT) — attribution (corrected, real-router phase-split, job 392782)

![Decode wall-time progression vs roofline](https://bharat-kaul.github.io/sglang-cpu-opt/images/20cd6a97765e77ee2003716c702ed22b1ba60804d39821ac830a74bd059c743a/docs/plots/e2e_decode_progression_v7.png)

**What actually runs at decode (optimized path, dispatch-provenance-verified):** the heavy compute is **C/AMX
kernels, all dispatched** — the dispatch-provenance shows `eager=0` for `sparse_attend`, `moe`, `compressor`,
`indexer`, `sinkhorn`, `combine`, `topk`. By the phase-split TIMEIT (8L, B=32): the **kernel bucket is ~88% of
decode wall**; MoE core (`moe`+`expert_apply`) ~41%, dense fp8 ~10%, MLA attention core (qk/pv) ~5%.
- **The genuinely *not-C* compute is small: MHC `hc_pre`+`hc_post` ≈ 7%** (standard bf16 **aten** matmul+RMSNorm,
  never hand-fused to a C kernel — *optimized BLAS, not slow eager Python*), and the **attention mask/gather
  *glue* ≈ 8%** (the inter-kernel seam). **Framework/dispatch is ~8%, not ~40%** — the earlier "~40% unoptimized
  torch / ~39% framework" framing was **wrong on two counts**: it used a stale pre-fix profile, and it misread
  the TIMEIT *category tag* ("torch") as *eager dispatch* — the dispatch-provenance is the authority, and it
  shows those ops run as C kernels.
- **Remaining decode levers (small, specific — not a 40% rewrite):** (1) author a fused C kernel for **MHC**
  (~7%); (2) kill the **attention-glue seam** (~8%, an inter-kernel-fusion target — fuse gather/mask into the
  attend); (3) the proxy at B=32 real-router is **overhead/dispatch-bound** (far below the BW roof), so
  grain-size / parallel-region tuning is the lever, not more kernels. *bf16-KV is a prefill/long-context lever,
  not a decode one.*

**MoE mode-collapse guard (now ENFORCED in code, not just described).** Under `--load-format dummy` the router
weights are random → routing collapses onto a few of the 256 experts (~135 distinct/B=32 vs the real ~59),
under-counting expert weight-streaming and making decode look **falsely fast / falsely near-roofline**. The
proxy now injects the **real (tiny) gate weights + `tid2eid`** from the checkpoint
(`INTEL_CPU_DSV4_REAL_ROUTER=1`) so routing matches the real model (verified: distinct-expert count 135 → ~60).
All node-comparison numbers above use this guard.

The full segregated ledger (prefill vs decode, stage-by-stage) is below.

![DSv4-Flash CPU end-to-end wall time — progressive improvement](https://bharat-kaul.github.io/sglang-cpu-opt/images/47313d452ade1a85d9cf7e03aa17ce7476ec60529c92b88aa4bec5547c712b93/docs/plots/e2e_walltime_v3.png)

Solid bar = measured & integrated (fingerprint-gated); dashed = pending Phase-2 integration.

## Phase-2 integration — status (in progress, honest)

The authored DSA/MHC C/C++ kernels are now **wired into the serving forward**, env-gated
(`INTEL_CPU_DSV4_DSA_CKERNEL=1`, per-op `INTEL_CPU_DSV4_CK_<op>`), default-OFF. **Op-level parity is validated**
(indexer cos 0.99999 / compressor cos 1.0 / MHC sinkhorn+combine cos 1.0; bf16-KV bit-identical). The
**controlled held-fixed end-to-end A/B now shows integration is perf-safe** — neutral at decode, a modest win at
prefill:

| perf-proxy (4-layer dummy), **held-fixed** OFF-vs-ON | prefill tok/s | decode tok/s |
|---|---:|---:|
| C-kernels OFF (torch) · B=32 | 880.2 | 91.2 |
| C-kernels ON · B=32 | **1002.8** (1.14×) | **94.2** (1.03×) |

(EMR, **job 386039** — all kernels OFF-vs-ON, mem-fraction fixed 0.85, prefill+decode in the *same* job;
[results](../plugin/validate/results/).)

> **⚠ Superseded — the earlier "10× regression" was a measurement artifact.** A prior *sequential* bisection
> (job 385956/386002) reported a ~10× prefill and ~4× decode regression and hypothesized **OpenMP runtime
> oversubscription** (GNU libgomp vs Intel libiomp5 collision). The **held-fixed** A/B above refutes it:
> toggling ops across *separate* runs drifted the scheduler/KV-pool/batching regime between points (the torch
> baseline alone swung decode 81→24 with a `mem-fraction` knob), manufacturing a phantom. The kernels are
> perf-neutral-to-positive end-to-end. **Root lesson (now in the playbook): measure integration deltas with a
> held-fixed OFF-vs-ON A/B in one job — never a sequential bisection; and a *tiny* op "regressing" large is a
> tell for a global/measurement pathology, not a slow op.**

**Next (the real levers, measured by the job-390418 decode attribution):** (1) **port the ~40% unoptimized-torch
decode ops to kernels** — `dsa.mla.attend` (the per-token Python-loop sparse attention, ~18%), MHC `hc_pre`+
`hc_post` (~17%), `dsa.indexer` einsum (~3.5%); (2) **MoE `expert_apply` thread-cap** (~26%, a thread-count
pathology — cap threads around the MoE apply, `runtime-config-tuning`, not a new kernel); (3) **incremental-sparse**
prefill O(S²)→O(S·topk). Framework/dispatch is only ~5% (the earlier "~39%" claim was wrong), and bf16-KV is a
prefill/long-context lever (the serving attention KV is already bf16). Every stage stays env-gated default-OFF
and fingerprint-gated.

## Operating point & headline
- **Input** S = 1024, **output** G = 8/step (G=256 applied analytically), full depth **43 layers**.
- **North-Star:** B=32 aggregate decode tok/s (throughput) **and** B=1 single-stream decode tok/s (latency floor).
- **Max-throughput demonstration (full-node):** **4L proxy decode 91.2 tok/s; 43L B=32 extrapolates to 9.4
  tok/s** (two-depth, job 390445: 4L=91.2, 8L=48.2 → t_layer=78.3 ms, t_fixed=37.9 ms). The B=1 latency floor is
  **0.80 tok/s** (43L).
- **⚠ NUMA config is the single biggest throughput knob.** This node is **one socket, 128 cores, 3 SNC NUMA
  domains**. The **full-node** config (all 3 domains, `OMP_NUM_THREADS=128`, no single-domain bind — the
  established canonical throughput config, cf. the Olmo2 certificate) gives **91 tok/s @ 4L**; a **single-NUMA
  per-rank** bind (`numactl -N0 -m0`, 1 SNC domain) gives only **32 tok/s** — a **2.8× gap**, confirmed by a
  held-fixed same-harness A/B (job 390442: 90.8 vs 32.0). Decode is weight-streaming BW-bound, so using all
  memory controllers is decisive. The demonstration and all ledger numbers below are **full-node**.
- **Node:** EMR Xeon (single socket, 128c, 3 SNC domains), `--constraint=ddr5600 --exclusive`,
  `OMP_NUM_THREADS=128 OMP_PROC_BIND=close OMP_PLACES=cores`, all NUMA domains.

## Prefill and decode are TWO work items (different rooflines, different maturity)

Prefill and decode are tracked **separately** — different bound, roofline, levers, and status. Optimizing one
says little about the other.

| | **Prefill (TTFT)** — compute-bound | **Decode (TPOT)** — memory-bound |
|---|---|---|
| **roofline** | `TTFT_floor = prefill_FLOPs / peak` (AMX bf16) | `tok/s_roof(M) = M·BW / (W_active + M·KV_tok)` |
| **DSA/MHC kernel leverage** | **HIGH** — indexer + sparse-attn run over the full S-token prompt (O(S·ctx)); the authored compute kernels are the main win | **LOW** — 1 query token/step; decode is dominated by MoE weight streaming, not DSA compute |
| **Phase-1 state** | unoptimized torch O(S²) attention — the big *unrealized* opportunity | **~76% of roof** (full-node) on the MoE weight-streaming core; the gap is the ~40% compute-bound torch DSA/MHC decode ops, not pure BW |
| **open levers** | (1) wire the authored DSA kernels (**done — held-fixed A/B neutral-to-positive, 1.14× prefill**); (2) incremental-sparse decode O(S²)→O(S·topk) | (1) **port the ~40% torch decode ops to kernels** (`mla.attend` loop + MHC + indexer); (2) **MoE `expert_apply` thread-cap** (~26%); (3) 43L full-depth validation |
| **status** | integration wired & **perf-safe** (held-fixed A/B: 1.14× prefill, job 386039) → authored-DSA compute win still to be realized via incremental-sparse | **MoE core ~76% roof; wall-time NOT done** — the lever is **porting the torch DSA/MHC decode ops to kernels** + the MoE thread-cap (measured attribution), not a framework pass |

**Are we done with decode?** No. The **MoE weight-streaming core** is near roofline (~76% at full-node B=32),
but the **job-390418 TIMEIT attribution shows ~40% of decode is unoptimized TORCH compute** — `dsa.mla.attend`
(per-token Python loop, ~18%), MHC `hc_pre`+`hc_post` (~17%), `dsa.indexer` einsum (~3.5%) — plus `moe.expert_apply`
(~26%, a thread-count pathology). Framework/dispatch is only ~5%. So the path to higher decode tok/s is **porting
those torch decode ops to kernels + the MoE thread-cap**, and the C-kernel swap is **perf-neutral** at decode
(held-fixed A/B 1.03×, job 390418). The remaining decode work is **porting the torch DSA/MHC decode ops to
kernels** (not a framework pass), the *same class* of compute-kernel work as prefill but on the decode-shaped
(M=1-per-seq) ops.

## Baseline (measured) — the denominator every optimization is scored against

| metric | full-depth (43L) | source |
|---|---:|---|
| **decode (B=1 latency floor)** | **1253 ms/step = 0.80 tok/s** | two-depth extrapolation, job 385387 |
| **decode (B=32 throughput, full-node)** | **3403 ms/step = 9.40 tok/s** | two-depth extrapolation, job 390445 (4L=91.2, 8L=48.2 tok/s) |
| **prefill (TTFT)** | **67.8 s** (S=1024) | two-depth extrapolation, job 385387 |

The **B=32 full-node** row is the max-throughput demonstration headline (all 3 SNC NUMA domains / 128c). The
B=1 row is the unoptimized single-stream floor. Both are the torch-reference-DSA path; the authored-kernel +
torch-op-port levers (D2/D3) raise the B=32 number from here.

**Why "dummy weights" are not fast:** `--load-format dummy` removes the checkpoint read and the fp4/fp8→bf16
dtype bridge, so *model load* is instant — but a GEMM with random weights does the **identical FLOPs**, so
*compute* is unchanged. The slowness is the unoptimized torch attention, not the weights.

**⚠ But the dummy *router* can mislead MoE wall-time (mode collapse).** DSv4 routes each token to a small
subset of its **256 experts**, and the batched-decode cost is set by the **distinct-expert working set** —
which *grows with batch* (`distinct_experts(B)·per_expert_bytes`). A random dummy router routes **degenerately**
(collapses the whole batch onto the same few experts), so a naive dummy proxy would read too few experts and
report a **falsely fast** MoE decode (and a single-expert path would hide the grouped-GEMM gather/scatter
routing bugs). This proxy therefore **keeps the real router/gate weights** (tiny — loaded even with dummy
*expert* weights), drives **varied tokens**, and **gates on the measured distinct-expert-per-batch histogram
matching the real `E(distinct | B)`** (not 1, not all-N) before any MoE wall-time is trusted. *(Methodology:
the [perf-proxy MoE mode-collapse rule](methodology-playbook.md#phase-2--north-star-end-to-end-wall-time).)*

## Calibration (two-depth linear model)
Wall time is linear in depth because every DSv4 layer is the same MoE+MLA+DSA archetype, so we extrapolate
from two shallow proxies instead of paying full depth each iteration:

$$t(L) = t_{fixed} + L\cdot t_{layer},\quad t_{layer}=\frac{t_8-t_4}{4},\quad t_{fixed}=t_4-4\,t_{layer}$$

| regime | proxy4 (4L) | proxy8 (8L) | $t_{fixed}$ | $t_{layer}$ | → 43L |
|---|---:|---:|---:|---:|---:|
| decode (ms/step) | 198.3 | 306.5 | 90.2 | 27.04 | **1253** |
| prefill (ms) | 7216 | 13425 | 1007 | 1552 | **67 754** |

Per-layer cost dominates (decode 93%, prefill 98.5%), so $t_{fixed}$ is small and the extrapolation is
well-conditioned. One full-depth dummy run will **validate** it before any headline number is final.

## Progressive-improvement ledgers (segregated by phase)
Two independent ledgers — **prefill (TTFT)** and **decode (TPOT)** — each records the wall time as (a) the
authored kernels are integrated **one at a time**, then (b) the **end-to-end optimizations** (overhead/dispatch,
bf16-KV, batching) land, every stage scored against **that phase's roofline**. Iteration metric = **perf-proxy
(4-layer dummy) B=32 tok/s** (queue-free vehicle); the **43-layer** headline is extrapolated/validated at the end.
Each stage is env-gated default-OFF, fingerprint/parity-gated; a measured **regression is a valid, recorded
stage** — the *why* is kept.

### Prefill progression — TTFT, compute-bound (roofline = prefill_FLOPs / AMX-peak)
*Prefill is where the authored DSA compute kernels are the main unrealized win (sparse-attn + indexer over the
full S-token prompt).*

| # | stage | prefill tok/s (proxy B=32) | Δ vs baseline | status |
|---|---|---:|---:|---|
| P0 | **baseline** (torch-ref DSA) | **880** | 1.00× | ✅ job 386039 (held-fixed) |
| P1 | all C-kernels ON (held-fixed A/B) | **1003** | **1.14×** | ✅ measured — **WIN** (job 386039) |
| ~~P1′~~ | ~~all C-kernels ON (naive, sequential bisect)~~ | ~~83.3~~ | ~~0.09×~~ | ⊘ **superseded** — phantom from un-held-fixed sweep (job 385956) |
| P2 | per-kernel held-fixed A/B (indexer/compressor/sparse/MHC) | — | — | ⏳ attribute the 1.14× to ops |
| P3 | + dispatch/parallel-region overhead pass | — | — | ⏳ |
| P4 | + incremental-sparse O(S²)→O(S·topk) | — | — | ⏳ (algorithmic) |
| P5 | 43L extrapolation + roofline (% of TTFT ceiling) | — | — | ⏳ |

### Decode progression — TPOT (full-node, all NUMA domains / 128c — the max-throughput config)
*The MoE weight-streaming core is ~76% of the BW roofline at B=32; the job-390418 attribution shows the open work
is **porting the ~40% unoptimized-torch decode ops to kernels** (`dsa.mla.attend` loop + MHC + indexer) + the MoE
`expert_apply` thread-cap — not a framework/dispatch pass (that bucket is only ~5%).*

| # | stage | decode tok/s (proxy B=32, full-node) | Δ vs baseline | status |
|---|---|---:|---:|---|
| D0 | **baseline** (torch-ref DSA, full-node 128c/all-NUMA) | **91.2** | 1.00× | ✅ job 386039/390418 (held-fixed) |
| D1 | all C-kernels ON (held-fixed A/B) | **94.2** | **1.03×** | ✅ measured — **NEUTRAL** (job 390418) |
| ~~D1′~~ | ~~all C-kernels ON (naive, sequential bisect)~~ | ~~21.9~~ | ~~0.27×~~ | ⊘ **superseded** — phantom from un-held-fixed sweep (job 385956/386002) |
| D2 | + port torch decode ops to kernels (`mla.attend` ~18% + MHC ~17% + indexer ~3.5%) | — | — | ⏳ **the main decode lever** (job 390418 attribution) |
| D3 | + MoE `expert_apply` thread-cap (~26%, thread-count fix) | — | — | ⏳ runtime-config, not a kernel |
| D4 | 43L extrapolation (full-node) | **9.40** | — | ✅ job 390445 (4L=91.2, 8L=48.2 → 43L) |

> **NUMA is the biggest throughput knob (confirmed, job 390442):** full-node (all 3 SNC domains, 128c) = **90.8
> tok/s @ 4L**; single-NUMA per-rank (`numactl -N0 -m0`, 1 domain) = **32.0 tok/s** — a **2.8× BW-bound gap** on
> the identical harness. All decode numbers here are full-node.

Full data: [wall_time_progress.json](../plugin/validate/results/wall_time_progress.json),
[dsv4_globalchk_386039](../plugin/validate/results/) (held-fixed OFF-vs-ON, prefill+decode); the superseded
sequential sweep is [dsv4_p2integ_*](../plugin/validate/results/) (job 385956).

## Method & gates (per stage)
1. **Freeze the kosher baseline** — tag the commit, golden dummy-weight fingerprint; every optimization is
   env-gated default-OFF so gate-off reproduces the baseline byte-for-byte.
2. **Integrate one op on the truncated proxy**, measure proxy4 (+ periodic proxy8 recalibration), extrapolate
   to 43L per regime — recording each delta **broken down into kernel / framework / dispatch** so it is
   bisectable to one op.
3. **MoE routing fidelity** (this is an MoE model): keep the **real router/gate weights** + drive **varied
   tokens**, and gate the proxy's **distinct-expert-per-batch histogram** against the real `E(distinct | B)`
   (not 1, not all-N) before trusting any MoE wall-time — a collapsed dummy router under-counts expert traffic.
4. **Gate:** the dummy-weight output fingerprint stays invariant (overhead/precision-equivalent transforms only).
5. **Publish the delta** here — including a no-change/regression, with the root cause.
6. **Address framework / dispatch overhead last** (after the kernels are wired): fewer/bigger parallel regions,
   bind-once-at-init, one rank per NUMA domain, prepack — doing it after keeps the per-kernel attribution clean.
7. After all ops: **one full-depth dummy run measures** the real wall time and **attributes it across
   components** (kernel / framework / dispatch), **validates** the two-depth extrapolation, and exposes residual
   depth-accumulating overhead to bisect; then the real-weight **accuracy** sign-off (Phase 3).

## Provenance
- Baseline + calibration: EMR job **385387** (`BATCHES=1` proxy4+proxy8, S=1024, reps=3, tp=1, bf16, dummy
  weights, mem-fraction 0.6), via `plugin/validate/bench_wall_time.py` / `run_dsv4_step0_calib.sbatch`.
- Chart: `plugin/validate/make_e2e_walltime_plot.py` from `results/wall_time_progress.json` (dependency-free SVG).
- The B≥8 baseline points are unmeasurable pre-optimization (torch-reference materialized attention OOM/
  watchdog-kills); they populate as the optimized DSA kernels replace that path.
