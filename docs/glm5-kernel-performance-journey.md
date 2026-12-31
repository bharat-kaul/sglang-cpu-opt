# GLM-5.3-Flash — Standalone CPU Kernel Performance (BF16 & AMX-INT8)

> **Direct 100%-reliable chart viewer (no GitHub raw/Camo proxy):** https://bharat-kaul.github.io/sglang-cpu-opt/glm5.html  
> **Model:** `GLM-5.3-Flash` (45 layers: 34 KDA + 11 MLA, 42 MoE layers × 288 routed experts + shared expert, 3 dense layers, `H = 4096`)  
> **Targets (1 Socket):** **EMR** (`Xeon 8592+`, 64c, 8-ch DDR5-5600: `291.3 GB/s` cold STREAM, `320 MB` L3, `49.5 TF/s` BF16 AMX, `3.86 TF/s` FP32) · **GNR-AP** (`Xeon 6980P`, 128c, 12-ch MRDIMM-8800: `630.7 GB/s` STREAM = `2.16×` EMR, `3×40c` SNC-3 local replicas = `120c`, `99.0 TF/s` BF16 AMX)  
> **Operating-Point Convention:** Every kernel uses **`M` = tokens processed by the kernel** (Decode `[M=1..64]`, bar chart at **`[M=64]`**; Prefill at **`[M=1024]`**; cold-cache `OMP_WAIT_POLICY=ACTIVE` medians, single OpenMP runtime, jobs `455189`/`454984` EMR & `455190`/`454986` GNR-AP).  
> **Companion Page:** [End-to-End Wall-Time & Accuracy](glm5-end-to-end-performance.md) · **Full Historical Wave Log:** [archive](archive/verbose-pre-template/glm5-kernel-performance-journey.md)

---

## Section 1 — Native BF16 (AMX `TDPBF16PS` + FP32 KDA State)

### 1A. Kernel Roofline Efficiency Across `M = 1..64` (Line Graph, EMR)

![Section 1 (BF16 & INT8) — GLM-5.3 Kernel Roofline Efficiency Across M = 1..64 (EMR)](plots/glm5/glm5_bf16_eff_msweep_v3.png)

> [Open chart directly on Pages](https://bharat-kaul.github.io/sglang-cpu-opt/images/addfc78be935950a74d544345e1f6dbe7f1f6eb41aa463f4ee218bbcaa44f395/docs/plots/glm5/glm5_bf16_eff_msweep_v3.png)

### 1B. Kernel Efficiency vs. Roofline: EMR vs. GNR-AP (Decode `[M=64]` | Prefill `[M=1024]`)

![Section 1 (BF16) — GLM-5.3 Kernel Efficiency vs. Roofline: EMR vs. GNR-AP](plots/glm5/glm5_bf16_best_emr_gnr_v2.png)

> [Open chart directly on Pages](https://bharat-kaul.github.io/sglang-cpu-opt/images/60c49068d6abb1e3a0afa79deedde6054474ae52fb6e4893ce2fc0890cc64570/docs/plots/glm5/glm5_bf16_best_emr_gnr_v2.png)

### 1C. Per-Kernel Deep Dives (BF16, EMR `64c` vs. GNR-AP `3×40c` SNC-3)

#### 1 · `moe_parexp_bf16` (Routed + Shared MoE, `[M=64]` Decode, 42 MoE Layers)
1. **Roofline calculation:** At `M = 64` (`E_dist = 238 / 288` active routed experts + 1 shared, `H = 4096, I = 2048`), weight bytes = `239 × 3 × 4096 × 2048 × 2 B = 12.03 GB` (true DRAM stream), `FLOPs = 28.99 GFLOP`, `AI = 2.4 FLOP/B` → **Memory-BW-bound**. Measured: **EMR `43.6 ms` (`276 GB/s`, `95%` DRAM on DDR5-5600 `sprh12`, job `455189`)**; **GNR-AP `3×40c` SNC-3 = `672 GB/s` (`100%` of `631 GB/s` STREAM, `2.44×` EMR, job `455190`)**.
2. **Optimizations done:** One-time VNNI2 BF16 prepacking (`pack_bf16_vnni2_3d`), parallel-across-experts task flattening (`moe_parexp_bf16`), AVX-512 `_mm512_dpbf16_ps` fast path for `rows ≤ 4` + AMX `cpublas::brgemm` for `rows > 4`, AVX-512 Cephes `exp512_ps` clamped SwiGLU, and `3×40c` SNC-3 local replica pinning on GNR-AP.
3. **Why headroom remains:** Saturated on both EMR (`95%` DRAM) and GNR-AP (`100%` STREAM).
4. **Mitigation options:** Halve weight bytes via **Opt-In Group-128 `W8A8` AMX-INT8 (`TDPBSSD`)** (Section 2 below, **`1.80–2.27×`** faster than BF16).

#### 2 · `kda_decode_gated_norm_tp` (Fused KDA Decode + Gated Norm, `[M=64]` Decode, 34 KDA Layers)
1. **Roofline calculation:** Active FP32 temporal state + 3-tap BF16 conv history R+W = `559.9 MB` (`AI ≈ 0.9 FLOP/B`) → **Memory/L3-BW-bound**. Measured: **EMR `0.58 ms` (`971 GB/s`, L3-assisted `100%`, `31×` vs. old `17.95 ms`)**; **GNR-AP `3×40c` SNC-3 = `900 GB/s` (`100%` roof)**.
2. **Optimizations done:** Removed the hard-coded `32`-thread cap, replaced the 2-pass store+reload of each `128`-float state row with a **single-pass 8-ZMM register-resident** load+update+store, and replaced scalar `std::exp()` with AVX-512 Cephes `exp512_ps` + fused sigmoid-gated RMSNorm.
3. **Why headroom remains:** Already at `100%` DRAM/L3 ceiling on both EMR and GNR-AP (standalone replicates all 64 heads = `268 MB` per SNC-3 vs. `168 MB` local L3; real sharded serving holds `45–89 MB` per SNC-3 inside L3).
4. **Mitigation options:** Cooperative single-region fusion with surrounding KDA projections in E2E serving.

#### 3 · `bf16_linear_amx` (Dense Linear `4096 × 12288`, `[M=64]` Decode & `[M=1024]` Prefill)
1. **Roofline calculation:** Weight bytes = `100.7 MB`. At `M = 64`, **Memory/L3-bound**; at `M = 1024`, `FLOPs = 103.1 GFLOP` (`AI = 768 FLOP/B`) → **BF16 AMX Compute-bound**. Measured: **EMR `262 µs` (`392 GB/s`, L3 `100%`) @ `M=64`** and **`2.22 ms` (`46.4 TF/s`, `94%` of `49.5 TF/s`) @ `M=1024`**; **GNR-AP `3×40c` SNC-3 = `516 GB/s` (`82%`) @ `M=64`** and **`58.5 TF/s` (`59%`, `1.26×` EMR) @ `M=1024`**.
2. **Optimizations done:** VNNI2 weight prepacking (`pack_bf16_vnni2_2d`), adaptive AVX-512 `dpbf16` (`rows ≤ 4`) vs. single-call AMX `brgemm` (`rows > 4`, relying on oneDNN's internal K-blocking after an outer `KB=512` trial regressed `0.71–0.79×`), `schedule(dynamic, 1)`, and single-OpenMP-runtime `ACTIVE` execution.
3. **Why headroom remains:** At `M=1024` on GNR-AP `3×40c` (`120` active AMX cores), all-core AMX power/turbo throttling caps sustained frequency below EMR's 64-core socket.
4. **Mitigation options:** Use **`int8_g128_linear_amx`** (`TDPBSSD`) at `M=1024`, which reaches **`51.6 TF/s` EMR / `76.5 TF/s` GNR-AP** (surpassing BF16 on both platforms).

#### 4 · `kda_gated_norm_tp` (Sigmoid-Gated RMSNorm, `[M=1024]` Prefill, `H=64, D=128`)
1. **Roofline calculation:** Reads `x` and `gate` + writes `y` (`50.3 MB`) → **Memory-BW-bound**. Measured: **EMR `225 µs` (`224 GB/s`, `77%` DRAM)**; **GNR-AP `3×40c` SNC-3 = `476 GB/s` (`75%` DRAM, `2.12×` EMR)**. At `[M=64]` (`3.15 MB`), EMR dropped from `2.28 ms` to **`34.7 µs` (`66×` faster)**.
2. **Optimizations done:** Replaced single-threaded scalar `std::exp()` with AVX-512 `exp512_ps` + team-stable OpenMP (`if(total >= 2048)`), eliminating the `libgomp` team-resize cliff at small `M`.
3. **Why headroom remains:** Cold output RFO and `exp512_ps` instruction latency account for the remaining `23–25%` below STREAM Triad.
4. **Mitigation options:** Already fused directly into `kda_decode_gated_norm_tp` and `kda_prefill_varlen_tp` in E2E serving.

#### 5 · `mhc_pre_v2` (mHC Pre-Norm & Sinkhorn Routing, `[M=1024]` Prefill, `H=4096`)
1. **Roofline calculation:** Streams `[M, 16384]` input + `1.57 MB` FP32 `fn` weights + `[M, 4096]` output (`43.5 MB`) → **Memory/L2-bound**. Measured: **EMR `471 µs` (`92.4 GB/s`, `32%` — `+1.64×` over `v2`)**; **GNR-AP `3×40c` SNC-3 = `137 GB/s` (`22%`, `1.48×` EMR — `+1.48×` over `v2`)**.
2. **Optimizations done:** Zero-ATen AVX-512 **4-row blocked** C++ kernel (`mhc_pre_v2`) that streams `fn[24, 16384]` once per 4 rows (`4×` less L2/L3 weight traffic) and fuses projection, 20-step Sinkhorn, branch combine, and RMSNorm.
3. **Why headroom remains:** Each 4-row block still touches `1.57 MB` of FP32 `fn` weights (256 passes over `1.57 MB` = `402 MB` of L2/L3 traffic vs. `43.5 MB` logical I/O).
4. **Mitigation options:** Convert `fn` projection at `M ≥ 64` to BF16 AMX `brgemm` (`M × 16384 × 24`) to stream `fn` once per tile.

#### 6 · `kda_prefill_varlen_tp` (Varlen KDA Prefill, `[M=1024]` = `B=4×256`)
1. **Roofline calculation:** `7 × 1024 × 64 × 128² = 7.52 GFLOP` L2-resident FP32 state recurrence → **FP32 Compute-bound**. Measured: **EMR `3.93 ms` (`1,914 GF/s`, `50%` FP32 peak, `30×` vs. old `116.5 ms`)**; **GNR-AP `3×40c` SNC-3 = `3,930 GF/s` (`51%` FP32 peak, `2.05×` EMR)**.
2. **Optimizations done:** Single-pass 8-ZMM register-resident state update + AVX-512 `exp512_ps` + uncapped `(seq, head)` parallelism.
3. **Why headroom remains:** Token-by-token recurrence is bounded by FP32 FMA latency and horizontal reductions per head.
4. **Mitigation options:** Port Nemotron `K2b` BF16-AMX chunked contractions with FP32 state accumulation for long-context prefill.

---

## Section 2 — Opt-In AMX-INT8 (`Group-128 W8A8`, `95.45%` Full GSM8K)

### 2A. 4-Bar Kernel Roofline Efficiency: EMR vs. GNR-AP (BF16 & AMX-INT8)

![Section 2 — GLM-5.3 4-Bar Kernel Roofline Efficiency: EMR vs. GNR-AP (BF16 & AMX-INT8)](plots/glm5/glm5_bf16_int8_4bar_v3.png)

> [Open chart directly on Pages](https://bharat-kaul.github.io/sglang-cpu-opt/images/03254006dd76949b727e337ca103b136f37ef5e3f14724b86f8de9151651820d/docs/plots/glm5/glm5_bf16_int8_4bar_v3.png)

#### `moe_parexp_int8_g128` & `int8_g128_linear_amx` (`[M=1..64]` Decode & `[M=1024]` Prefill)
1. **Roofline calculation:** Halves weight DRAM footprint (`12.03 → 6.20 GB` @ `M=64` MoE) while unlocking native **AMX-INT8 `TDPBSSD`** (`2×` BF16 tile peak, zero software FP8 unpack). Measured standalone (`v3`, jobs `455189`/`455190`): **EMR MoE `[M=64]` = `23.2 ms` (`267 GB/s`, `92%` DRAM, `1.88×` BF16; `2.27×` @ `M=1`)** and **Dense Linear `[M=1024]` = `51.6 TF/s` (`52%` INT8 peak, `1.45×` over `v2`, faster than BF16)**; **GNR-AP `3×40c` SNC-3 MoE `[M=64]` = `639 GB/s` (`100%` STREAM, `1.80×` BF16, `2.39×` EMR)** and **Dense Linear `[M=1024]` = `76.5 TF/s` (`1.22×` over `v2`, `1.48×` EMR)**. Full 1,319-Q GSM8K = **`1,259/1,319` (`95.45%`, `+0.38 pp` vs. H200 FP8 oracle, job `433689`)**.
2. **Optimizations done:** VNNI4 INT8 weight packing (`pack_int8_vnni4_{2d,3d}`), OpenMP-parallel `1×128` dynamic activation quantization, zero-copy strided `lda=k` AMX `brgemm` (`+1.45×` EMR / `+1.22×` GNR), AVX-512 `exp512_ps` clamped SwiGLU+quant, and native AMX-INT8 `TDPBSSD` across both `TP` (`moe_parexp_int8_g128`) and `EP6` (`moe_parexp_int8_g128_ep`).
3. **Why headroom remains:** Per-group `BK=128` dequant/scale-accumulate epilogue (32 `int32 → fp32` FMA passes per output tile) caps `int8_g128_linear_amx` at `39–52%` of raw INT8 tile peak at `M=1024`.
4. **Mitigation options:** Pair `moe_parexp_int8_g128_ep` with zero-all-reduce `DP6-Attn` on GNR-AP so E2E decode reflects the full `2.39×` kernel advantage.
