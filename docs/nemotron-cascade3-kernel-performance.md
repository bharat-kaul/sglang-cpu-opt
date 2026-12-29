# Nemotron-Labs-Cascade-3-30B-A3B — Standalone CPU Kernel Performance (BF16 & INT8)

> **Direct 100%-reliable chart viewer (no GitHub raw/Camo proxy):** https://bharat-kaul.github.io/sglang-cpu-opt/nemotron-cascade3.html  
> **Model:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (`NemotronHForCausalLM`, 31.6B / 3B active, 52 layers: 23 Mamba-2 + 23 ReLU² MoE + 6 NoPE GQA)  
> **Targets (1 Socket):** **EMR** (`Xeon 8592+`, 64c, 8-ch DDR5-5600: `358.4 GB/s` wire / `291.3 GB/s` cold DRAM, `320 MB` L3, `49.5 TF/s` BF16 AMX, `3.86 TF/s` FP32) · **GNR-AP** (`Xeon 6980P`, 128c, 12-ch MRDIMM-8800: `844.8 GB/s` wire / `630.7 GB/s` STREAM = `2.16×` EMR; `221.7 GB/s` per SNC-3 domain)  
> **Operating-Point Convention:** Every kernel uses **`M` = tokens processed by the kernel** (Decode kernels measured at **`M = 1..64`**, bar chart at **`M = 64`**; Prefill kernels measured at **`M = 1024`**).  
> **Companion Page:** [End-to-End Wall-Time & Accuracy Journey](nemotron-cascade3-e2e-wall-time.md)

---

## Section 1 — Native BF16 (Default, FP32 Mamba-2 SSM State)

### 1A. Kernel Roofline Efficiency Across `M = 1..64` (Line Graph, EMR)

![Section 1 (BF16) — Kernel Roofline Efficiency Across M = 1..64 (EMR)](plots/nem3_bf16_eff_msweep_v2.png)

> [Open chart directly on Pages](https://bharat-kaul.github.io/sglang-cpu-opt/images/aa958a8f18ede5dd89313ffa9f9a2cf029450e3c328d25f5e1b9749813ca87a2/docs/plots/nem3_bf16_eff_msweep_v2.png)

### 1B. Kernel Efficiency vs. Roofline: EMR vs. GNR-AP (Decode `M = 64` | Prefill `M = 1024`)

![Section 1 (BF16) — Kernel Efficiency vs. Roofline: EMR vs. GNR-AP](plots/nem3_bf16_best_emr_gnr_v4.png)

> [Open chart directly on Pages](https://bharat-kaul.github.io/sglang-cpu-opt/images/f99bf54a89a3e7b01ac4f6f7f0a0c31a5f7cf321d01de227c6faa72611c7716b/docs/plots/nem3_bf16_best_emr_gnr_v4.png)

### 1C. Per-Kernel Deep Dives (BF16)

#### K1 · `relu2_fused_moe_cpu` (`M = 64` Decode, 93% of weights)
1. **Roofline calculation:** At `M = 64` (`E_dist = 120–123 / 128` experts, `H = 2688, I = 1856`, non-gated `relu2`), weight bytes = `123 × 2 × 2688 × 1856 × 2 B = 2.45 GB` (true DRAM stream, `> 320 MB` L3), `FLOPs = 64 × 6 × 4 × 2688 × 1856 = 7.66 GFLOP`, `AI = 3.1 FLOP/B` ≪ BF16 ridge (`18.95`) → **Memory-BW-bound**. 1-socket floors: EMR `8.42 ms` (`291.3 GB/s`), GNR-AP `3.89 ms` (`630.7 GB/s`). Measured: **EMR `8.93 ms` (`266 GB/s`, `91%` DRAM, `5.6×` vs PyTorch)**; **GNR-AP `4.09 ms` (`591 GB/s`, `94%` STREAM, `220×` vs PyTorch, `2.2×` EMR)**.
2. **Optimizations done:** One-time VNNI2 weight prepacking (`[E, N/32, K/2, 32, 2]`), single `#pragma omp parallel` region fusing token gather + `w1` + AVX-512 `relu2` + `w2` + weighted reduce, adaptive AVX-512-BF16 `_mm512_dpbf16_ps` `tinygemm` (`m_size ≤ 4`) vs. AMX `cpublas::brgemm` (`m_size > 4`), and adaptive expert-grouped persistent L1 scratch (`tls_ic1_pool`, `+39%` when `num_mb ≥ 2 × threads`).
3. **Why headroom remains:** Only `6–9%` below 1-socket DRAM ceiling on both EMR and GNR-AP (and `95.2%` of Intel's upstream `sgl_kernel.fused_experts_cpu` at `282 GB/s`), due to scattered streaming across ~120 distinct 20 MB experts.
4. **Mitigation options:** Nothing material remains in BF16. The only way to go faster is halving weight bytes via **opt-in INT8 `W8A16`** (Section 2 below, `+1.62–1.85×` on EMR).

#### K3 · `mamba2_selective_state_update_cpu` (`M = 64` Decode, FP32 SSM State)
1. **Roofline calculation:** At `M = 64` (`H = 64, D = 64, N = 128`), FP32 state R+W = `64 × 64 × 64 × 128 × 4 B × 2 = 268.4 MB`, `5` FLOPs/element (`AI = 0.625 FLOP/B`) → **Memory-BW-bound**. 1-socket floors: EMR `0.92 ms` DRAM (`320 MB` L3), GNR-AP `0.43 ms` (`630.7 GB/s`, `504 MB` L3). Measured: **EMR `0.39 ms` (`684 GB/s`, L3-assisted `100%`)**; **GNR-AP `0.352 ms` (`762.9 GB/s`, L3-assisted `100%`, `2.20×` vs. `0.774 ms` default NUMA-0 alloc, job `454758`)** with parallel OpenMP first-touch, and **`0.548–0.566 ms` (`1,441 GB/s` agg)** across `3×42c` concurrent SNC-3 DP (`0.040 ms` @ `M = 1`, `1.8×` faster than `128c`).
2. **Optimizations done:** Single-pass AVX-512 C++ kernel parallelized with `collapse(2) schedule(static)` over `(M, head)` that computes `dt/dA`, updates `state[d, n]` in place, and accumulates `y[d]` in ZMM registers in one read+write pass, **plus GNR-AP SNC-3 NUMA mitigation** (parallel OpenMP first-touch matching the static `(M, head)` partition, or `1` replica per SNC-3 domain with `--membind=0..2`).
3. **Why headroom remains:** Closed on both EMR and GNR-AP (`100%` of 1-socket STREAM ceiling; the `134.2 MB` cold state read streams from local DRAM while the in-place write hits L1/L2/L3). Without parallel first-touch, single-thread NUMA-0 allocation throttled GNR-AP `128c` to `347–421 GB/s` (`55–67%`) via remote cross-SNC reads (`--interleave=0,1,2` recovered `479 GB/s` / `76%`).
4. **Mitigation options:** **Validated & closed** (job `454758`): use parallel OpenMP first-touch for `128c` single-instance runs (`0.352 ms`, beats EMR `0.39 ms`) and `1` replica per SNC-3 domain (`40–42c, --membind=0..5`) for serving (`1.8×` faster at `M=1..4` and linear `3×` socket scaling).

#### Donor · `weight_packed_linear` (`M = 64` Decode & `M = 1024` Prefill, `2688 → 10304`)
1. **Roofline calculation:** Weight bytes = `10304 × 2688 × 2 B = 55.4 MB` (`≤ 320 MB` L3). At `M = 64`, **Memory/L3-bound**; at `M = 1024`, `AI = 674 FLOP/B` → **BF16 AMX Compute-bound**. Measured: **EMR `0.178 ms` (`321 GB/s`, L3 `100%`)** @ `M = 64` and **`49.5 TF/s`** @ `M = 1024`; **GNR-AP `0.094 ms` (`592 GB/s`, `94%`)** @ `M = 1` and `34.3 TF/s` @ `M = 1024`.
2. **Optimizations done:** Reused prepacked VNNI2 `sgl_kernel.weight_packed_linear` (verified at ceiling; no rewrite needed).
3. **Why headroom remains:** Minimal on both platforms (`94–100%` of DRAM/L3 ceiling at decode).
4. **Mitigation options:** None needed in BF16.

#### K4 · `mamba2_gated_rmsnorm_cpu` (`M = 1024` Prefill, `D = 4096, group_size = 512`)
1. **Roofline calculation:** At `M = 1024`, bytes = `1024 × 4096 × 2 B × 3 (read x, z; write y) = 25.17 MB`, `AI ≈ 2 FLOP/B` → **Memory-BW-bound** (floors: EMR `86.4 µs`, GNR-AP `39.9 µs`). Measured: **EMR `72.8 µs` (`346 GB/s`, L3 `100%`, `30.8×`)**; **GNR-AP `67.9 µs` (`371 GB/s`, `59%`, `34.1×`)**.
2. **Optimizations done:** Single-pass stack-buffered (`u[512]` L1-resident) AVX-512 fusion of `x * silu(z)` (inlined Cephes `avx512_exp_ps`) and group-RMSNorm, eliminating 4–5 eager DRAM intermediates.
3. **Why headroom remains:** GNR-AP is faster in absolute µs (`67.9` vs `72.8 µs`); its lower `%` (`59%`) is due to GNR's `2.16×` higher `631 GB/s` denominator plus 128-thread cross-SNC barrier overhead on a `25 MB` working set.
4. **Mitigation options:** Pinning inside 1 SNC-3 domain (`42c`) removes cross-chiplet barriers (`154 GB/s` = `70%` of local `222 GB/s` domain); nothing further needed in BF16.

#### `causal_conv1d_fwd` (`M = 1024` Prefill, `C = 6144, k = 4, silu`)
1. **Roofline calculation:** At `M = 1024`, bytes = `1024 × 6144 × 2 B × 2 (read x, write y) = 25.17 MB` → **Memory-BW-bound** (floors: EMR `86.4 µs`, GNR-AP `39.9 µs`). Measured: **EMR `101.5 µs` (`248 GB/s`, `85%` DRAM, `sgl_kernel` BF16 VNNI donor)**; **GNR-AP `104.7 µs` (`240 GB/s`, `38%`, our AVX-512 kernel = `1.50×` faster than `sgl_kernel` donor)**.
2. **Optimizations done:** Audited `sgl_kernel` donor (BF16 VNNI `vdpbf16ps`) and authored tiled `32×64` prepacked AVX-512 `causal_conv1d_fwd_avx512_cpu` with fused `conv_states` update and full `has_initial_state = True` support (missing in upstream `conv.cpp:367`). Non-temporal stores tested slower (`195 µs`) because the `12.6 MB` output is L3-resident.
3. **Why headroom remains:** On EMR, `85%` DRAM is near ceiling (residual is cold-output RFO + 2nd OMP `update_conv_state` region in `conv.cpp`). On GNR-AP (`38%`), `25 MB` across 128 cores spans 3 SNC domains and is dispatch/barrier-limited against `631 GB/s`.
4. **Mitigation options:** Already at ceiling on EMR; on GNR-AP, SNC-3-local `40c` DP replicas eliminate cross-chiplet barriers (`< 0.1%` of total E2E prefill time).

#### K2b · `mamba2_chunk_scan_bf16_amx_cpu` (`M = 1024` Prefill, `chunk = 128`, BF16 AMX + FP32 State)
1. **Roofline calculation:** At `M = 1024` (`H = 64, D = 64, N = 128`), `FLOPs ≈ 1024 × 64 × (2·128·128 + 2·128·64 + 4·128·64) = 5.37 GFLOP` (`21.47 GFLOP` at `M = 4096`), L2-resident `32 KB` state → **Compute-bound** (FP32 floors: EMR `1.39 ms`, GNR-AP `2.78 ms` at `M=4096`). Measured: **EMR `1.67 ms` (`3,208 GF/s`, `83%` FP32 peak, `5.53×` vs FP32 SGEMM)**; **GNR-AP `11.75 ms` @ `M = 4096` (`1,827 GF/s`, `24%` 128c FP32 peak, `1.44×` vs FP32 SGEMM)**, `cos = 0.9999998`.
2. **Optimizations done:** Parallelized over `(seq, head)` with L2-resident FP32 state, upgraded all 4 chunk contractions to BF16 AMX `cpublas::brgemm` with FP32 accumulation (exact FP32 SGEMM fallback for non-16-aligned tails), and vectorized FP32→BF16 conversion and causal `exp` decay with AVX-512 intrinsics.
3. **Why headroom remains:** Per-chunk transposed VNNI2 packing (`B_buf^T`, `cur_state^T`) is still scalar; on GNR-AP 128c, `256` tasks across `128` cores leaves only 2 tasks/core against a `2×` higher 128c denominator.
4. **Mitigation options:** Vectorize transposed VNNI2 packing with AVX-512 16×16 transpose or keep `B`/`C` natively BF16 end-to-end (`K2b` is `< 5%` of E2E prefill time).

---

## Section 2 — Opt-In INT8 (`W8A16` Routed MoE, `NEM3_CPU_MOE_W8A16=1`)

Quantizes only the 23 routed `relu2` MoE layers (`93%` of weights: `58.75 → 29.38 GB`) via calibration-free per-channel symmetric INT8 while keeping Mamba-2 (FP32 state), GQA attention, norms, and router in native BF16/FP32. (`W8A16` passed 200-Q GSM8K on H200 at `87.50%`, `-1.00 pp`, `0` invalid; `W8A8` was rejected at `78.0%` due to `relu2` activation outliers.)

![Section 2 (INT8 W8A16 MoE) — K1 Latency & Speedup vs. BF16 (M = 1..64)](plots/nem3_int8_w8a16_emr_gnr_v1.png)

> [Open chart directly on Pages](https://bharat-kaul.github.io/sglang-cpu-opt/images/8dd0ae2dbdc725073d6eafdc1a5de375629a2db6a8ebba48a7ba305e46aaaebe/docs/plots/nem3_int8_w8a16_emr_gnr_v1.png)

#### K1-W8A16 · `relu2_fused_moe_w8a16_cpu` (`M = 1..64` Decode)
1. **Roofline calculation:** Halves routed MoE DRAM bytes (`2.45 → 1.23 GB` @ `M = 64`), cutting the 1-socket DRAM floor by `2×` (EMR `4.21 ms`, GNR-AP `1.95 ms`). Measured: **EMR `0.22 / 0.92 / 2.70 / 4.42 / 5.62 ms`** across `M = 1/4/16/32/64` (**`1.62–1.85×`** faster than BF16; `931.3 tok/s` E2E `TP=2` decode = **`1.67×`** vs BF16); **GNR-AP `0.16 / 0.50 / 1.59 / 2.90 / 3.68 ms`** (**`1.77–2.44×`** at `M = 1..4`, `1.11–1.30×` at `M = 16..64`), `cos = 0.999913`.
2. **Optimizations done:** One-time per-channel symmetric `int8_t` VNNI2 quantization + FP32 scale extraction at load (`quantize_pack_w8a16_vnni2_3d`), in-register AVX-512 `int8 → int32 → fp32 → bf16` dequant fused into `tinygemm` (`m_size ≤ 4`) and tile-dequant before AMX `brgemm` (`m_size > 4`), with per-channel scale applied once in the epilogue.
3. **Why headroom remains:** On EMR (`74–94%` DRAM), `W8A16` is near its `2×` BW ceiling. On GNR-AP (`52–76%` STREAM at `M = 16..64`), the 4-instruction `int8 → bf16` software unpack loop becomes instruction-rate-bound against GNR's `2.16×` faster MRDIMM-8800.
4. **Mitigation options:** On GNR-AP, reaching the full `2×` INT8 speedup at `M ≥ 16` requires native AMX-INT8 `TDPBSSD` (`W8A8`), which needs SmoothQuant / group-scaled activations to tame `relu2`'s positive outliers.
