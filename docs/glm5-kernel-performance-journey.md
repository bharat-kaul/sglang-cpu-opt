# GLM-5.3-Flash — Standalone CPU Kernel Performance (BF16 & AMX-INT8)

> **Direct 100%-reliable chart viewer (no GitHub raw/Camo proxy):** https://bharat-kaul.github.io/sglang-cpu-opt/glm5.html  
> **Model:** `GLM-5.3-Flash` (45 layers: 34 KDA + 11 MLA, 42 MoE layers × 288 routed experts + shared expert, 3 dense layers, `H = 4096`)  
> **Targets (1 Socket):** **EMR** (`Xeon 8592+`, 64c, 8-ch DDR5-5600: `291.3 GB/s` cold STREAM, `320 MB` L3, `49.5 TF/s` BF16 AMX, `3.86 TF/s` FP32) · **GNR-AP** (`Xeon 6980P`, 128c, 12-ch MRDIMM-8800: `630.7 GB/s` STREAM = `2.16×` EMR, `3×40c` SNC-3 local replicas = `120c`, `99.0 TF/s` BF16 AMX)  
> **Operating-Point Convention:** Every kernel uses **`M` = tokens processed by the kernel** (Decode `[M=1..64]`, bar chart at **`[M=64]`**; Prefill at **`[M=1024]`**; cold-cache `OMP_WAIT_POLICY=ACTIVE` medians, single OpenMP runtime, jobs `454984` EMR & `454986` GNR-AP).  
> **Companion Page:** [End-to-End Wall-Time & Accuracy](glm5-end-to-end-performance.md) · **Full Historical Wave Log:** [archive](archive/verbose-pre-template/glm5-kernel-performance-journey.md)

---

## Section 1 — Native BF16 (AMX `TDPBF16PS` + FP32 KDA State)

### 1A. Kernel Roofline Efficiency Across `M = 1..64` (Line Graph, EMR)

![Section 1 (BF16 & INT8) — GLM-5.3 Kernel Roofline Efficiency Across M = 1..64 (EMR)](plots/glm5/glm5_bf16_eff_msweep_v2.png)

> [Open chart directly on Pages](https://bharat-kaul.github.io/sglang-cpu-opt/images/57e5269fafb4724b13050525ba2a1f31fd4eabf8b5753150254e183792c1f186/docs/plots/glm5/glm5_bf16_eff_msweep_v2.png)

### 1B. Kernel Efficiency vs. Roofline: EMR vs. GNR-AP (Decode `[M=64]` | Prefill `[M=1024]`)

![Section 1 (BF16) — GLM-5.3 Kernel Efficiency vs. Roofline: EMR vs. GNR-AP](plots/glm5/glm5_bf16_best_emr_gnr_v1.png)

> [Open chart directly on Pages](https://bharat-kaul.github.io/sglang-cpu-opt/images/02c1bafee615e784a2967a51ed933f2c02276753a452593cb537324dc8ae3647/docs/plots/glm5/glm5_bf16_best_emr_gnr_v1.png)

### 1C. Per-Kernel Deep Dives (BF16, EMR `64c` vs. GNR-AP `3×40c` SNC-3)

#### 1 · `moe_parexp_bf16` (Routed + Shared MoE, `[M=64]` Decode, 42 MoE Layers)
1. **Roofline calculation:** At `M = 64` (`E_dist = 238 / 288` active routed experts + 1 shared, `H = 4096, I = 2048`), weight bytes = `239 × 3 × 4096 × 2048 × 2 B = 12.03 GB` (true DRAM stream), `FLOPs = 28.99 GFLOP`, `AI = 2.4 FLOP/B` → **Memory-BW-bound**. Measured: **EMR `56.4 ms` (`213 GB/s`, `73%` on `spr03`; `260 GB/s`, `89%` on `sprh14` `442724`)**; **GNR-AP `3×40c` SNC-3 = `674 GB/s` (`100%` of `631 GB/s` STREAM, `2.60–3.16×` EMR)**.
2. **Optimizations done:** One-time VNNI2 BF16 prepacking (`pack_bf16_vnni2_3d`), parallel-across-experts task flattening (`moe_parexp_bf16`), AVX-512 `_mm512_dpbf16_ps` fast path for `rows ≤ 4` + AMX `cpublas::brgemm` for `rows > 4`, AVX-512 Cephes `exp512_ps` clamped SwiGLU, and `3×40c` SNC-3 local replica pinning on GNR-AP.
3. **Why headroom remains:** Effectively saturated on GNR-AP (`100%` STREAM) and near ceiling on EMR (`89%` on DDR5-5600 `sprh14`).
4. **Mitigation options:** Halve weight bytes via **Opt-In Group-128 `W8A8` AMX-INT8 (`TDPBSSD`)** (Section 2 below, **`1.82–2.59×`** faster than BF16).

#### 2 · `kda_decode_gated_norm_tp` (Fused KDA Decode + Gated Norm, `[M=64]` Decode, 34 KDA Layers)
1. **Roofline calculation:** Active FP32 temporal state + 3-tap BF16 conv history R+W = `559.9 MB` (`AI ≈ 0.9 FLOP/B`) → **Memory/L3-BW-bound**. Measured: **EMR `0.86 ms` (`653 GB/s`, L3-assisted `100%`, `20.9×` vs. old `17.95 ms`)**; **GNR-AP `3×40c` SNC-3 = `912 GB/s` (`100%` roof, `1.40×` EMR)**.
2. **Optimizations done:** Removed the hard-coded `32`-thread cap, replaced the 2-pass store+reload of each `128`-float state row with a **single-pass 8-ZMM register-resident** load+update+store, and replaced scalar `std::exp()` with AVX-512 Cephes `exp512_ps` + fused sigmoid-gated RMSNorm.
3. **Why headroom remains:** Already at `100%` DRAM/L3 ceiling on both EMR and GNR-AP (`1.40×` ratio reflects standalone replicating all 64 heads = `268 MB` per SNC-3 vs. `168 MB` local L3; real sharded serving holds `45–89 MB` per SNC-3 inside L3).
4. **Mitigation options:** Cooperative single-region fusion with surrounding KDA projections in E2E serving.

#### 3 · `bf16_linear_amx` (Dense Linear `4096 × 12288`, `[M=64]` Decode & `[M=1024]` Prefill)
1. **Roofline calculation:** Weight bytes = `100.7 MB`. At `M = 64`, **Memory/L3-bound**; at `M = 1024`, `FLOPs = 103.1 GFLOP` (`AI = 768 FLOP/B`) → **BF16 AMX Compute-bound**. Measured: **EMR `254 µs` (`404 GB/s`, L3 `100%`) @ `M=64`** and **`2.22 ms` (`46.4 TF/s`, `94%` of `49.5 TF/s`) @ `M=1024`**; **GNR-AP `3×40c` SNC-3 = `520 GB/s` (`82%`) @ `M=64`** and **`58.5 TF/s` (`59%`, `1.26×` EMR) @ `M=1024`**.
2. **Optimizations done:** VNNI2 weight prepacking (`pack_bf16_vnni2_2d`), adaptive AVX-512 `dpbf16` (`rows ≤ 4`) vs. AMX `brgemm` (`rows > 4`), and single-OpenMP-runtime `ACTIVE` execution.
3. **Why headroom remains:** At `M=1024`, passing full `K=4096` (`512 KB` B-tile) without K-blocking or M-reuse streams `W` `16×` from L3/DRAM, and `192` tiles across `40` cores has a `~20%` static tail imbalance at `M=64`.
4. **Mitigation options:** Add 2D M/K cache-blocking (`BK=512`, reuse `B` across `M_block`) + `schedule(dynamic, 1)` (in progress).

#### 4 · `kda_gated_norm_tp` (Sigmoid-Gated RMSNorm, `[M=1024]` Prefill, `H=64, D=128`)
1. **Roofline calculation:** Reads `x` and `gate` + writes `y` (`50.3 MB`) → **Memory-BW-bound**. Measured: **EMR `225 µs` (`224 GB/s`, `77%` DRAM)**; **GNR-AP `3×40c` SNC-3 = `473 GB/s` (`75%` DRAM, `2.12×` EMR)**. At `[M=64]` (`3.15 MB`), EMR dropped from `2.28 ms` to **`33.4 µs` (`68×` faster)**.
2. **Optimizations done:** Replaced single-threaded scalar `std::exp()` with AVX-512 `exp512_ps` + team-stable OpenMP (`if(total >= 2048)`), eliminating the `libgomp` team-resize cliff at small `M`.
3. **Why headroom remains:** Cold output RFO and `exp512_ps` instruction latency account for the remaining `23–25%` below STREAM Triad.
4. **Mitigation options:** Already fused directly into `kda_decode_gated_norm_tp` and `kda_prefill_varlen_tp` in E2E serving.

#### 5 · `mhc_pre_v2` (mHC Pre-Norm & Sinkhorn Routing, `[M=1024]` Prefill, `H=4096`)
1. **Roofline calculation:** Streams `[M, 16384]` input + `1.57 MB` FP32 `fn` weights + `[M, 4096]` output (`43.5 MB`) → **Memory/L2-bound**. Measured: **EMR `771 µs` (`56.5 GB/s`, `19%`)**; **GNR-AP `3×40c` SNC-3 = `92.3 GB/s` (`15%`, `1.63×` EMR)**.
2. **Optimizations done:** Zero-ATen AVX-512 row-parallel C++ kernel fusing projection, 20-step Sinkhorn, branch combine, and RMSNorm.
3. **Why headroom remains:** Currently reloads the `1.57 MB` `fn[24, 16384]` matrix once per row (`1,024×` = `1.6 GB` redundant L2/L3 reads).
4. **Mitigation options:** Block `4–8` rows together to reuse `fn` in registers/L1 (`~3–4×` expected lift, in progress).

#### 6 · `kda_prefill_varlen_tp` (Varlen KDA Prefill, `[M=1024]` = `B=4×256`)
1. **Roofline calculation:** `7 × 1024 × 64 × 128² = 7.52 GFLOP` L2-resident FP32 state recurrence → **FP32 Compute-bound**. Measured: **EMR `3.88 ms` (`1,936 GF/s`, `50%` FP32 peak, `30×` vs. old `116.5 ms`)**; **GNR-AP `3×40c` SNC-3 = `3,928 GF/s` (`51%` FP32 peak, `2.03×` EMR)**.
2. **Optimizations done:** Single-pass 8-ZMM register-resident state update + AVX-512 `exp512_ps` + uncapped `(seq, head)` parallelism.
3. **Why headroom remains:** Token-by-token recurrence is bounded by FP32 FMA latency and horizontal reductions per head.
4. **Mitigation options:** Port Nemotron `K2b` BF16-AMX chunked contractions with FP32 state accumulation for long-context prefill.

---

## Section 2 — Opt-In AMX-INT8 (`Group-128 W8A8`, `95.45%` Full GSM8K)

### 2A. 4-Bar Kernel Roofline Efficiency: EMR vs. GNR-AP (BF16 & AMX-INT8)

![Section 2 — GLM-5.3 4-Bar Kernel Roofline Efficiency: EMR vs. GNR-AP (BF16 & AMX-INT8)](plots/glm5/glm5_bf16_int8_4bar_v2.png)

> [Open chart directly on Pages](https://bharat-kaul.github.io/sglang-cpu-opt/images/a939e84c408b3637750824bb5e2b2332ca4d003b3f626c726a9d053679d246a9/docs/plots/glm5/glm5_bf16_int8_4bar_v2.png)

#### `moe_parexp_int8_g128` & `int8_g128_linear_amx` (`[M=1..64]` Decode & `[M=1024]` Prefill)
1. **Roofline calculation:** Halves weight DRAM footprint (`12.03 → 6.20 GB` @ `M=64` MoE) while unlocking native **AMX-INT8 `TDPBSSD`** (`2×` BF16 tile peak, zero software FP8 unpack). Measured standalone (`[M=64]`): **EMR MoE `29.4 ms` (`211 GB/s`, `1.92×` BF16; `2.59×` @ `M=1`)**; **GNR-AP `3×40c` SNC-3 MoE = `638 GB/s` (`100%` STREAM, `1.82×` BF16, `3.02×` EMR)**. Full 1,319-Q GSM8K = **`1,259/1,319` (`95.45%`, `+0.38 pp` vs. H200 FP8 oracle, job `433689`)**.
2. **Optimizations done:** VNNI4 INT8 weight packing (`pack_int8_vnni4_{2d,3d}`), `1×128` group-scaled dynamic activation quantization, AVX-512 `exp512_ps` clamped SwiGLU+quant, and native AMX-INT8 `TDPBSSD` across both `TP` (`moe_parexp_int8_g128`) and `EP6` (`moe_parexp_int8_g128_ep`).
3. **Why headroom remains:** At `M=1024` dense linear (`35.5 TF/s` EMR, `62.8 TF/s` GNR = `1.77×`), calling `brgemm` with `BK=128` + `atile` `memcpy` 32 times per tile limits compute efficiency (`32–36%` of INT8 peak).
4. **Mitigation options:** Pass strided `lda=K` directly into `brgemm` (zero `atile` copy) and pair `moe_parexp_int8_g128_ep` with zero-all-reduce `DP6-Attn` on GNR-AP.
