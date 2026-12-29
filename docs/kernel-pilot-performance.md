# DeepSeek-V4-Flash — Standalone CPU Kernel Performance (Native MXFP4 / FP8 / BF16)

> **Direct 100%-reliable chart viewer (no GitHub raw/Camo proxy):** https://bharat-kaul.github.io/sglang-cpu-opt/dsv4.html  
> **Model:** `DeepSeek-V4-Flash` (284B total / 13B active, 43 layers, 64-head MLA, 256 MXFP4 routed experts top-6, novel DSA + MHC ops)  
> **Targets (1 Socket):** **EMR** (`Xeon 8592+`, 64c, 8-ch DDR5-5600: `358.4 GB/s` wire / `291.3 GB/s` cold DRAM, `124.5 TF/s` BF16 AMX, `7.78 TF/s` FP32 @ 1.9 GHz base) · **GNR-AP** (`Xeon 6980P`, 128c, 12-ch MRDIMM-8800: `844.8 GB/s` wire / `630.7 GB/s` STREAM = `2.16×` EMR; `221.7 GB/s` per SNC-3 domain; `15.56 TF/s` FP32)  
> **Operating-Point Convention:** Every kernel uses **`M` = tokens processed by the kernel** (`M = 1..64` LLC-flushed 3-replicate cross-run medians, EMR jobs `385457–385459` vs. GNR-AP paired sweep job `442436`; bar chart at **`[M=64]`**).  
> **Companion Page:** [End-to-End Wall-Time & Accuracy](e2e-wall-time.md) · **Full Historical Pilot Log:** [archive](archive/verbose-pre-template/dsv4-kernel-pilot-performance.md)

---

## Section 1 — Native MXFP4 / FP8 / BF16 (Default Serving Path)

### 1A. Kernel Roofline Efficiency Across `M = 1..64` (Line Graph, EMR)

![Section 1 — DSv4-Flash Kernel Roofline Efficiency Across M = 1..64 (EMR)](plots/dsv4_bf16_eff_msweep_v1.png)

> [Open chart directly on Pages](https://bharat-kaul.github.io/sglang-cpu-opt/images/436bf9d2bd70c999caf64e8ba6db2611580a9234a48a898a8117b98c8fce4763/docs/plots/dsv4_bf16_eff_msweep_v1.png)

### 1B. Kernel Efficiency vs. Roofline: EMR vs. GNR-AP (`[M=64]` Cold-Cache Streaming)

![Section 1 — DSv4-Flash Kernel Efficiency vs. Roofline: EMR vs. GNR-AP at M = 64](plots/dsv4_bf16_best_emr_gnr_v1.png)

> [Open chart directly on Pages](https://bharat-kaul.github.io/sglang-cpu-opt/images/e2996d4399586af5ce7691445245ac2c1d8c66fde4707a156e0695fd1cb7e674/docs/plots/dsv4_bf16_best_emr_gnr_v1.png)

> **Key GNR-AP Diagnostic (Job `442436`):** Every one of the 6 standalone DSA/MHC kernels is **`0.35–0.89×` SLOWER on GNR-AP 128c 1-socket** than on EMR 64c (`compressor` `285 vs 100 µs`, `MHC combine` `71 vs 28 µs`, `indexer logits` `636 vs 320 µs`, `sparse attend FP32` `939 vs 832 µs`, `indexer top-k` `75 vs 39 µs`, `MHC sinkhorn` `74 vs 28 µs`). **Root cause:** all 6 have small working sets (`6 KB – 42 MB`) where 128-thread cross-SNC-3 OpenMP barriers + inter-chiplet cache-line migration dominate; pinning inside 1 SNC (`42c`) helps (`38 µs` combine, `487 µs` indexer), but 1 SNC only has 4 DDR5 channels (`222 GB/s < EMR 291 GB/s`). Note: the dominant **MXFP4 routed MoE** (`dsv4_fused_experts_cpu`) and **M1/M2** kernels are not in this 6-kernel legacy pilot sweep — a paired EMR vs. GNR-AP sweep at `M=64` (Decode) & `M=1024` (Prefill) covering all production kernels is the next diagnostic step.

### 1C. Per-Kernel Deep Dives (EMR `[M=64]` & Serving `[M=32]`)

#### 1 · `DSA compressor` (`compressor_R128`, Pure AVX-512)
1. **Roofline calculation:** Streams KV window (`S = 1024`) to compute softmax-pooled compressed KV → **Memory-BW-bound**. Measured: **EMR `100.5 µs` (`94.2%` nominal BW roof, `6.1×` vs. Torch) at `[M=64]`** and **`63.6 µs` (`75.0%`, `5.2×`) at `[M=32]`**; GNR-AP standalone sweep queued.
2. **Optimizations done:** Pure-authored AVX-512 C++ kernel replacing per-lane `libm expf` with hand-inlined 512-bit Cephes `exp512_ps` (`~1 ULP`, exact-libm oracle retained for A/B) and single-pass reduction.
3. **Why headroom remains:** Only **`5.8%` below nominal DRAM wire peak** at `M=64` — effectively saturated on EMR.
4. **Mitigation options:** None needed in isolation; already at hardware bandwidth ceiling.

#### 2 · `DSA sparse attend` (`sparse_bestof` → M2 `sparse_attend_masked_bf16_amx`)
1. **Roofline calculation:** Active-key-compacted attention over selected top-k tokens → **Compute-bound**. Measured (FP32 `at::bmm` baseline): **EMR `832.4 µs` (`66.3%` FP32 roof, `1.8×`) at `[M=64]`** and **`465.2 µs` (`59.3%`, `1.6×`) at `[M=32]`**. Follow-up **M2 (`sparse_attend_masked_bf16_amx`, job `433312`)** added an additional **`1.28–1.66×` standalone speedup** by moving contractions to native BF16 AMX `_tile_dpbf16ps`.
2. **Optimizations done:** Replaced naive scalar loop with active-key-compacted oneDNN `at::bmm` + AVX-512 Cephes `exp512_ps` softmax/sink, then upgraded to native BF16 Intel AMX `_tile_dpbf16ps` with zero FP32 Q/KV upcast (M2).
3. **Why headroom remains:** Small per-query compacted key count (`top-k`) underfills full AMX tile pipelines and still pays softmax/exp epilogue overhead.
4. **Mitigation options:** Incremental-sparse paged KV decode (`O(context²) → O(context·topk)`) and Flash-MLA serving runtime integration.

#### 3 · `MHC combine` (Pure AVX-512 → M1 `mhc_pre_fused_cpu`)
1. **Roofline calculation:** Streams 4 hash-clustered residual branches (`4 × M × 4096 × 4 B` read + `M × 4096 × 4 B` write, `AI ≈ 0.35 FLOP/B`) → **Memory-BW-bound** at `M=64` (nominal floor `14.6 µs` @ `M=64`, `7.3 µs` @ `M=32`). Measured: **EMR `27.8 µs` (`52.6%` nominal roof, `4.6×` vs. Torch) at `[M=64]`** (`27.4 µs`, `26.7%`, `2.3×` at `[M=32]`).
2. **Optimizations done:** Pure-authored AVX-512 accumulate-once C++ kernel, then fused into **M1 (`mhc_pre_fused_cpu`, job `433312`)** with `hc_pre` + Sinkhorn + RMSNorm in one OpenMP region (`2.03–3.83×` faster than unfused C++).
3. **Why headroom remains:** Working set (`~5.2 MB` at `M=64`) is small enough that OpenMP fork-join barrier latency (`~13 µs`) accounts for nearly half of standalone time.
4. **Mitigation options:** Already mitigated in E2E serving via M1 single-region fusion (`eager == 0`, `+5.5–23.8%` E2E alongside M2 in job `437586`).

#### 4 · `MHC sinkhorn` (Pure AVX-512 → M1 `mhc_pre_fused_cpu`)
1. **Roofline calculation:** 20-iteration Sinkhorn normalization on tiny `M × 4 × 4` routing matrices (`floor = 0.017 µs` @ `M=32`, `0.034 µs` @ `M=64`) → **Dispatch/barrier-bound**. Measured: **EMR `27.5 µs` (`0.1%` nominal roof, `24.1×` vs. ~40 tiny Torch ops) at `[M=64]`** (`26.5 µs`, `0.1%`, `23.3×` at `[M=32]`).
2. **Optimizations done:** Collapsed ~40 eager PyTorch ops into a single fused AVX-512 C++ recurrence, then absorbed into **M1 (`mhc_pre_fused_cpu`)** with zero intermediate allocations.
3. **Why headroom remains:** Moving only kilobytes of data means 99.9% of standalone wall time is OpenMP/C++ entry overhead, not arithmetic or DRAM bandwidth.
4. **Mitigation options:** Already eliminated as a standalone launch by M1 single-region fusion; nothing further needed.

#### 5 · `DSA indexer logits` (`indexer_logits`, oneDNN BRGEMM + Authored Epilogue)
1. **Roofline calculation:** Small-M lightning-indexer score contraction (`S = 1024`) → **Small-GEMM / dispatch-bound** (nominal byte floor `100.3 µs` @ `M=64` / `50.1 µs` @ `M=32`; attribution job `385397` shows operative BRGEMM floor is `≈110 µs` @ `M=32`). Measured: **EMR `319.8 µs` (`31.3%` nominal, `2.0×`) at `[M=64]`** and **`211.5 µs` (`23.7%` nominal / `~52%` operative, `4.3×`) at `[M=32]`**.
2. **Optimizations done:** oneDNN BRGEMM with fused q-prep epilogue, adaptive tiling, and zero-copy `indexer_logits_shared` (eliminating `[N, S, D]` broadcast copy of shared `ck[S, D]`).
3. **Why headroom remains:** Small-GEMM tile underfill inside BRGEMM plus `q` convert/pack and parallel-region barrier overhead.
4. **Mitigation options:** Persist prepacked/shared `ck` in paged KV cache and fuse top-k selection directly into the indexer epilogue.

#### 6 · `DSA indexer top-k` (`indexer_topk`, Pure-Authored `nth_element`)
1. **Roofline calculation:** Selects top-k indices from small FP32 score vectors (`floor = 0.73 µs` @ `M=32`) → **Selection / branch-latency-bound**. Measured: **EMR `38.9 µs` (`3.8%`, `13.6×`) at `[M=64]`** and **`39.8 µs` (`1.8%`, `12.8×`) at `[M=32]`** (collapsed Torch's full sort + fixed duplicate back-to-back call in Stage 1).
2. **Optimizations done:** Pure-authored C++ `std::nth_element` partial selection replacing Torch full sort, plus removing duplicate serving invocation.
3. **Why headroom remains:** Data-dependent partitioning branches and OpenMP launch overhead dominate sub-40 µs selection.
4. **Mitigation options:** AVX-512 bitonic/radix top-k or epilogue fusion into `indexer_logits` (low E2E Amdahl share after Stage 1).
