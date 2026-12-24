# GLM-5.3-Flash — Standalone CPU Kernel Performance (Native FP8/BF16 & Opt-In INT8)

> **Direct 100%-reliable chart viewer (no GitHub raw/Camo proxy):** https://bharat-kaul.github.io/sglang-cpu-opt/glm5.html  
> **Model:** `GLM-5.3-Flash` (45 layers: 34 KDA + 11 MLA, 42 MoE layers × 288 FP8 routed experts + shared expert, 3 dense layers, `H = 4096`)  
> **Target (1 Socket):** **EMR** (`Xeon 8592+`, 64c, 8-ch DDR5-5600; standalone calibration `184.0 GB/s` streaming / `17.59 TF/s` BF16 library rate, job `406478`; GNR-AP paired standalone sweep queued)  
> **Operating-Point Convention:** Every kernel uses **`M` = tokens processed by the kernel** (`M = 1..64` cold-cache 3-process medians; bar chart at **`[M=64]`**).  
> **Companion Page:** [End-to-End Wall-Time & Accuracy](glm5-end-to-end-performance.md) · **Full Historical Wave Log:** [archive](archive/verbose-pre-template/glm5-kernel-performance-journey.md)

---

## Section 1 — Native FP8 / BF16 (Default Serving Path)

### 1A. Kernel Roofline Efficiency Across `M = 1..64` (Line Graph, EMR)

![Section 1 (FP8/BF16) — GLM-5.3 Kernel Roofline Efficiency Across M = 1..64 (EMR)](https://bharat-kaul.github.io/sglang-cpu-opt/images/ea8e7531f0fe6fc52ae3c4203a8e0d2d69193cd90e53146835152f3ac1bacbc0/docs/plots/glm5/glm5_fp8_eff_msweep_v1.png)

> [Open chart directly on Pages](https://bharat-kaul.github.io/sglang-cpu-opt/images/ea8e7531f0fe6fc52ae3c4203a8e0d2d69193cd90e53146835152f3ac1bacbc0/docs/plots/glm5/glm5_fp8_eff_msweep_v1.png)

### 1B. Kernel Efficiency vs. Roofline at `[M=64]` (Decode | Prefill, EMR)

![Section 1 (FP8/BF16) — GLM-5.3 Kernel Efficiency at M = 64 (EMR)](https://bharat-kaul.github.io/sglang-cpu-opt/images/f055d50447999caa9b32921bfc9fd928ed8809dd6d264a075fd7075d8d0d8406/docs/plots/glm5/glm5_fp8_best_emr_v1.png)

> [Open chart directly on Pages](https://bharat-kaul.github.io/sglang-cpu-opt/images/f055d50447999caa9b32921bfc9fd928ed8809dd6d264a075fd7075d8d0d8406/docs/plots/glm5/glm5_fp8_best_emr_v1.png)

### 1C. Per-Kernel Deep Dives (Native FP8 / BF16, EMR `[M=64]`)

#### 1 · `kda-convolution-gates` (`[M=64]` Decode, 34 KDA Layers)
1. **Roofline calculation:** Active FP32 temporal state + 3-tap BF16 conv history R+W = `64 × 2 × (4·64·128² + 2·3·24576) = 555.7 MB` → **Memory-BW-bound** (modeled floor `3.02 ms` at `184.0 GB/s`). Measured: **EMR `17.95 ms` (`16.8%` modeled roof, `7.03×` vs. frozen `126.23 ms`)**; GNR-AP standalone sweep queued (in E2E TP4, GNR KDA beats EMR by `1.46–1.48×`).
2. **Optimizations done:** Native C++ strided decode kernel (`_glm5_native_kda`) fusing 3-tap causal conv1d update, exponential decay gates, and in-place temporal state update with selected thread dispatch.
3. **Why headroom remains:** Non-contiguous strided state-pool slot indexing and per-head OpenMP scheduling overhead keep effective bandwidth below contiguous DRAM Triad.
4. **Mitigation options:** Contiguous batch-local state packing for high-`M` decode and scoping KDA to `16` threads/rank (eliminated `libgomp` barrier inflation in E2E).

#### 2 · `kda-decode-recurrence` (`[M=64]` Full Layer-0 KDA Decode Caller)
1. **Roofline calculation:** Seven BF16 projections (`272.6 MB` weights) + `M = 64` state R+W (`555.7 MB`) = `828.3 MB` → **Memory-BW-bound** (modeled floor `4.52 ms`). Measured: **EMR `51.28 ms` (`8.8%` modeled roof, `3.22×` vs. frozen `165.11 ms`)**.
2. **Optimizations done:** Fused KDA BF16 projections, native C++ decode recurrence + gated RMSNorm fusion, and eliminating Python/ATen intermediate allocations.
3. **Why headroom remains:** Modeled floor omits nonlinear gate math, strided pool gathers, and multiple OpenMP region transitions across the 7 projections + recurrence.
4. **Mitigation options:** Cooperative single-region C++ fusion across `in_proj → conv → recurrence → gated_rmsnorm → out_proj` (the remaining E2E B1 latency lever).

#### 3 · `native-linear` (`[M=64]` Packed FP8 `4096 × 12288` Linear)
1. **Roofline calculation:** Packed FP8 weight + block-128 scales + BF16 I/O = `51.4 MB` (`6.44 GFLOP`) → **Compute/dequant-bound** (modeled floor `0.366 ms` at `17.59 TF/s` BF16). Measured: **EMR `2.45 ms` (`14.9%` modeled roof, `3.55×` vs. frozen `8.70 ms`; `3.13×` at `M=32`)**.
2. **Optimizations done:** `block64` packed FP8 GEMM (`fp8_mm_block64`) with AVX-512 `_mm512_dpbf16_ps` fast path for `rows ≤ 4` and parallel-across-experts MoE (`moe_parexp_tp2`).
3. **Why headroom remains:** Intel Xeon AMX has **no native FP8 tile** — software `decode_vec` (FP8→BF16 unpack) caps instruction throughput well below native BF16 AMX peak on both EMR and GNR-AP.
4. **Mitigation options:** Eliminate software FP8 unpack via **Opt-In Group-128 `W8A8` AMX-INT8 (`TDPBSSD`)** (Section 2 below) or **Lossless BF16 `DP6+EP6`** on GNR-AP (`1.92×` E2E over EMR FP8).

#### 4 · `clamped-activation-quantization` (`[M=64]` Fused SwiGLU + FP8 Quant, `I = 2048`)
1. **Roofline calculation:** Logical I/O bytes = `64 × (5·2048 + 64) = 0.66 MB` → **Dispatch/L2-latency-bound** (modeled floor `3.6 µs`). Measured: **EMR `208 µs` (`1.7%` modeled roof, `33.5×` vs. frozen `6.98 ms`; `9.9–83.0×` across shapes)**.
2. **Optimizations done:** Single-pass AVX-512 fusion of clamped SwiGLU + group-128 FP8 quantization with serial fast path for `n_groups ≤ 256` (`M ≤ 8`, eliminating ~500 µs/step OMP fork-join).
3. **Why headroom remains:** `0.66 MB` working set is dominated by OpenMP launch/barrier latency and `exp` evaluation, not DRAM bandwidth.
4. **Mitigation options:** Fuse directly into the `w1/w3` MoE GEMM epilogue (`block64_handoff` already removes the intermediate DRAM round-trip).

#### 5 · `sigmoid-gated-rmsnorm` (`[M=64]` KDA Gated RMSNorm, `D = 8192`)
1. **Roofline calculation:** Reads `x` and `gate` + writes `y` (`6 × 64 × 8192 + 256 = 3.15 MB`) → **Dispatch/L2-latency-bound** (modeled floor `17.1 µs`). Measured: **EMR `2.28 ms` (`0.7%` modeled roof, `5.89×` vs. frozen `13.43 ms`) at `[M=64]`**.
2. **Optimizations done:** Single-pass fused serial AVX-512 C++ kernel (`kda_gated_norm_tp`) eliminating 3–4 eager ATen intermediate tensors.
3. **Why headroom remains:** `3.15 MB` working set is dominated by serial/dispatch overhead and sigmoid `exp` evaluation rather than DRAM streaming bandwidth.
4. **Mitigation options:** Already fused directly into `kda_decode_gated_norm_tp` in E2E serving (removing the standalone launch).

#### 6 · `expert-combine` (`[M=64]` Expert Group Gather + Combine)
1. **Roofline calculation:** Weighted scatter/combine over top-k expert outputs (`5.24 MB` logical bytes) → **Dispatch/memory-latency-bound** (modeled floor `28.5 µs`). Measured: **EMR `0.47 ms` (`6.1%` modeled roof, `23.6×` vs. frozen `11.10 ms`) at `[M=64]`**.
2. **Optimizations done:** Native C++ AVX-512 weighted gather/reduce replacing Python/ATen index-add loops.
3. **Why headroom remains:** Irregular scattered expert-to-token indexing and OpenMP launch overhead on a `5.2 MB` working set.
4. **Mitigation options:** Already absorbed into `moe_parexp_tp2` / `moe_parexp_int8_g128` inside one parallel region.

#### 7 · `moe-router` (`[M=64]` 288-Expert FP32 Router)
1. **Roofline calculation:** `64 × 4096 × 288` FP32 matmul + top-k (`5.25 MB`, `0.151 GFLOP`, `AI = 28.8 FLOP/B`) → **FP32 Compute / latency-bound** (modeled floor `45.9 µs` at `3.29 TF/s`). Measured: **EMR `1.39 ms` (`3.3%` modeled roof, `1.12×` vs. frozen `1.56 ms`) at `[M=64]`**.
2. **Optimizations done:** Native C++ FP32 router contraction + fused top-k selection inside `moe_parexp_tp2`.
3. **Why headroom remains:** Small `N = 288` FP32 GEMM underfills 64-core parallel tiles and is replicated per TP rank.
4. **Mitigation options:** Scope router to single-socket/low thread count (`≤16t`) or fuse with layer-input norm to avoid extra barrier.

#### 8 · `kda-prefill-chunk` (`[M=64]` Fresh Layer-0 KDA Prefill Caller)
1. **Roofline calculation:** Seven BF16 projections (`272.6 MB`) + single final state write (`4.3 MB`) → **Compute/projection-bound** (modeled floor `1.52 ms`). Measured: **EMR `116.5 ms` (`1.3%` modeled roof, `2.00×` vs. frozen `233.0 ms`; `4.29×` paired median on 5-request `M=32` via 4-worker per-block opt-in, job `409937`)**.
2. **Optimizations done:** Native C++ KDA prefill with state-pool updates and 4-worker thread scoping to avoid cross-head barrier contention before restoring 16 workers for `out_proj`.
3. **Why headroom remains:** Per-chunk FP32 recurrence + scalar/small-tile state updates dominate over the linear projection FLOPs modeled by the optimistic floor.
4. **Mitigation options:** Vectorized BF16 AMX chunked contractions with FP32 state accumulation (same pattern as Nemotron K2b).

---

## Section 2 — Opt-In INT8 (`Group-128 W8A8 AMX-INT8` MoE, `moe_parexp_int8_g128`)

#### `moe_parexp_int8_g128` (`[M=1..64]` Decode, 42 Routed MoE Layers, `95.45%` Full GSM8K)
1. **Roofline calculation:** Keeps 1-byte/weight footprint (`~22.7 GB` @ `M=1`, `~65.8 GB` @ `M=8` active) while unlocking native **AMX-INT8 `TDPBSSD`** (`2×` BF16 tile peak, zero software FP8 unpack). Measured E2E (45L real weights): lifts **EMR `TP=2` `B=64`** from `34.42 → 52.45 tok/s` (**`1.52×`** over EMR FP8) and **GNR-AP `TP=4` `B=1`** to **`218.5 ms` (`4.58 tok/s`, `1.33×` EMR INT8 / `14.45×` vs. D0)**; full 1,319-Q GSM8K = **`1,259/1,319` (`95.45%`, `+0.38 pp` vs. H200 FP8 oracle, job `433689`)**.
2. **Optimizations done:** VNNI4 INT8 weight packing (`pack_int8_vnni4_3d`), `1×128` group-scaled dynamic activation quantization, and native AMX-INT8 `TDPBSSD` inside the parallel-across-experts MoE loop (`main` `4792641`), eliminating FP8's software `decode_vec` bottleneck.
3. **Why headroom remains:** Dynamic per-group-128 activation quantization + per-TP-rank replicated routing still add overhead at small `M`, and `TP=4` on GNR-AP leaves 2 of 6 SNC-3 domains idle (unlike `DP6+EP6`).
4. **Mitigation options:** Combine `moe_parexp_int8_g128` with **6-SNC `DP6-Attn + EP6-MoE`** on GNR-AP (unifies all 24 MRDIMM channels with native AMX-INT8 experts).
