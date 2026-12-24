# Nemotron-Labs-Cascade-3-30B-A3B (BF16) — Standalone CPU Kernel Performance (`M = 1..64`)

> **Model & Precision:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (`NemotronHForCausalLM`, 31.6B / 3B active, **Native BF16 weights & activations**, FP32 Mamba-2 SSM state & router, 52 layers: 23 Mamba-2 + 23 ReLU² MoE + 6 NoPE GQA)  
> **Target (1 Socket / NUMA 0):** Intel Xeon Platinum 8592+ (`emr --constraint=ddr5600`, 64c, 8-ch DDR5-5600: **`358.4 GB/s` machine peak BW**, **`291.3 GB/s` measured 1 GB cold DRAM read**, `320 MB` L3, `49.5 TF/s` BF16 AMX, `3.86 TF/s` FP32)  
> **Provenance:** [nem3_cpu_kernels.cpp](../plugin/kernels/nemotron_cascade3/nem3_cpu_kernels.cpp) (`1,132 %zmm`, `40 vdpbf16ps` + AMX `brgemm`), cold-cache LLC-flushed per call, FP64 cosine vs. `modeling_nemotron_h.py` (`cos ≥ 0.999986`), raw JSON: [best_per_m_emr_441419.json](../plugin/validate/nemotron_cascade3/results/best_per_m_emr_441419.json), [phase1_kernels_441240.json](../plugin/validate/nemotron_cascade3/results/phase1_kernels_441240.json)  
> **Companion Page:** [End-to-End Wall-Time & Accuracy Journey](nemotron-cascade3-e2e-wall-time.md)

---

## 1. Kernel Roofline Efficiency Across `M = 1..64` (Line Graph, EMR)

![Nemotron-Labs-Cascade-3-30B-A3B (BF16) kernel roofline efficiency across M=1..64](https://bharat-kaul.github.io/sglang-cpu-opt/images/3c0e8f9705b977ed466ad10fe5518b5b43b1b8e275684c9c18f431f4228e466d/docs/plots/nem3_kernels_eff_msweep_v1.png)

> Direct chart link (Pages): https://bharat-kaul.github.io/sglang-cpu-opt/images/3c0e8f9705b977ed466ad10fe5518b5b43b1b8e275684c9c18f431f4228e466d/docs/plots/nem3_kernels_eff_msweep_v1.png

## 2. Best Operating Point Across All Kernels: EMR vs. GNR-AP (Bar Chart)

![Nemotron-Labs-Cascade-3-30B-A3B (BF16) best operating point per kernel: EMR vs GNR-AP](https://bharat-kaul.github.io/sglang-cpu-opt/images/d635efa99b24be9900bd7bab2aee4969e24069cbb31ffb61cb44b58ec32b5002/docs/plots/nem3_kernels_best_emr_gnr_v1.png)

> Direct chart link (Pages): https://bharat-kaul.github.io/sglang-cpu-opt/images/d635efa99b24be9900bd7bab2aee4969e24069cbb31ffb61cb44b58ec32b5002/docs/plots/nem3_kernels_best_emr_gnr_v1.png

*(Every `M=1..64` point is the best measured latency/BW across threads `1..64t` for that `M`. GNR-AP `job 441275` measured on `pcl-gnrap01`, 1 socket = 128c, `630.7 GB/s` STREAM Triad: [phase1_kernels_gnr_441275.json](../plugin/validate/nemotron_cascade3/results/phase1_kernels_gnr_441275.json).)*

### Best-Per-`M` Summary Table (1 Socket EMR DDR5-5600, Cold Streaming)

| Kernel (BF16 / FP32 state) | `M = 1` | `M = 4` | `M = 16` | `M = 32` | `M = 64` | Regime (`M=1 → 64`) |
|---|---:|---:|---:|---:|---:|---|
| **K1** `relu2_fused_moe` *(DRAM)* | `0.483 ms` (`248 GB/s`, 64t) | `1.753 ms` (`262 GB/s`, 64t) | `4.994 ms` (`264 GB/s`, 64t) | **`7.522 ms` (`268 GB/s`, 64t)** | `8.935 ms` (`266 GB/s`, 64t) | **At DRAM ceiling** (`75%` wire / `92%` cold DRAM / `95%` vs `sgl_kernel` MoE) |
| **K3** `selective_state_update` | `0.025 ms` (`168 GB/s`, 32t) | `0.049 ms` (`342 GB/s`, 32t) | `0.135 ms` (`496 GB/s`, 32t) | **`0.224 ms` (`598 GB/s`, 64t)** | `0.393 ms` (`684 GB/s`, 64t) | **At ceiling** (`L3`-assisted for `M≥16`, `28–37×` vs PyTorch) |
| **K4** `mamba2_gated_rmsnorm` | `8.7 µs` (`2.8 GB/s`, 32t) | `11.2 µs` (`8.8 GB/s`, 16t) | `13.8 µs` (`28.5 GB/s`, 16t) | **`15.4 µs` (`51.1 GB/s`, 32t)** | `17.1 µs` (`92.0 GB/s`, 32t) | **Latency-bound** (`≤1.5 MB`; hits `346 GB/s` at prefill `T=1024`) |
| **Donor** `weight_packed_linear` | `0.119 ms` (`466 GB/s`, 64t) | `0.128 ms` (`433 GB/s`, 64t) | `0.131 ms` (`428 GB/s`, 64t) | `0.145 ms` (`389 GB/s`, 64t) | `0.178 ms` (`321 GB/s`, 64t) | **At ceiling** (`55 MB` L3; `49.5 TF/s` AMX at prefill `T=1024`) |
| **Donor** `causal_conv1d_update` | `14.6 µs` (`6.7 GB/s`, 16t) | `19.2 µs` (`20.5 GB/s`, 16t) | `25.8 µs` (`61.0 GB/s`, 16t) | `25.6 µs` (`123 GB/s`, 16t) | `32.6 µs` (`193 GB/s`, 32t) | **Latency-bound** (`≤6 MB`; prefill `fwd T=1024` hits `248 GB/s` = `85%` DRAM) |
| **Donor** `rmsnorm_cpu` (`H=2688`) | `7.3 µs` (`1.5 GB/s`, 16t) | `9.7 µs` (`4.4 GB/s`, 16t) | `12.2 µs` (`14.1 GB/s`, 8t) | `10.7 µs` (`32.2 GB/s`, 16t) | `12.4 µs` (`55.5 GB/s`, 32t) | **Latency-bound** (`≤0.7 MB`; prefill `T=1024` hits `358 GB/s`) |
| **K2b** `mamba2_chunk_scan` *(Prefill)* | `B=1, S=1024`: **`1.67 ms` (`3,208 GF/s`, `5.53×` vs FP32)** | `B=4, S=1024`: **`12.65 ms` (`1,698 GF/s`, `1.48×` vs FP32)** | — | — | — | **Compute-bound** (BF16 AMX + FP32 state, `cos = 0.9999998`) |

---

## 2. Per-Kernel Notes (Gap & Optimizations)

### K1 · `relu2_fused_moe_cpu` (93% of weights)
- **Gap & Why:** Flat at **`248–268 GB/s` across `M=1..64`** (`75%` of `358.4 GB/s` wire peak / `92%` of `291.3 GB/s` cold DRAM / `95%` of Intel's upstream `sgl_kernel.fused_experts_cpu` at `282 GB/s`). Nothing material remains in BF16; cutting weight precision to opt-in **`W8A16` INT8** cuts bytes `2×` and speeds up K1 by **`1.46–1.74×`** (`4.31 ms` @ `M=32`).
- **Optimizations:** One-time VNNI2 weight packing (`[E, N/32, K/2, 32, 2]`), single `#pragma omp parallel` region fusing gather + `w1` + AVX-512 `relu2` + `w2` + weighted reduce, adaptive AVX-512-BF16 `_mm512_dpbf16_ps` `tinygemm` (`m_size ≤ 4`) vs. AMX `brgemm` (`m_size > 4`), plus adaptive expert-grouped persistent L1 scratch (`+39%` when `num_mb ≥ 2 × threads`).

### K2b · `mamba2_chunk_scan_bf16_amx_cpu` (Prefill Chunked SSD, `chunk=128`)
- **Gap & Why:** Hits **`3,208 GF/s` (`1.67 ms`)** at `B=1, S=1024` (`83%` of FP32 peak, `5.53×` over FP32 SGEMM). Remaining overhead at `B=4` (`12.65 ms`) is per-chunk transposed VNNI2 packing.
- **Optimizations:** Independent `(seq, head)` parallelism with L2-resident FP32 state, 4 chunk contractions on BF16 AMX `cpublas::brgemm` with FP32 accumulation (exact FP32 SGEMM fallback for tail chunks), and AVX-512 vectorized `avx512_exp_ps` causal decay.

### K3 · `mamba2_selective_state_update_cpu` (Decode FP32 SSM State)
- **Gap & Why:** Reaches **`168 GB/s` (`25 µs`)** at `M=1` and **`598–684 GB/s`** at `M=32..64` (L3-assisted, `28–37×` vs. PyTorch) — **at ceiling** across all `M`.
- **Optimizations:** Single-pass AVX-512 C++ kernel over `(batch, head)` that computes `dt/dA`, updates `state[d, n]` in place, and accumulates `y[d]` in ZMM registers in one read+write pass.

### K4 · `mamba2_gated_rmsnorm_cpu` & K5 · `relu2_cpu`
- **Gap & Why:** At `M=1..64`, K4 moves only `24 KB–1.5 MB` so latency is fixed dispatch (`8.7–17.1 µs`, best at `16–32t`); at prefill `T=1024` (`25 MB`) it saturates memory at **`346 GB/s` (`30.8×`)**. K5 (`relu2_cpu`) hits `30.8 µs` (`2.95×`) at `T=1024`.
- **Optimizations:** Single-pass stack-buffered (`u[512]` L1-resident) AVX-512 fusion of `x * silu(z)` (inlined Cephes `avx512_exp_ps`) and group-RMSNorm (`group_size=512`), eliminating 4–5 eager DRAM intermediates.

### Audited `sgl_kernel` Donors (`weight_packed_linear`, `causal_conv1d`, `rmsnorm_cpu`)
- **Gap & Why:** All verified at ceiling (`weight_packed_linear`: `466 GB/s` @ `M=1`, `49.5 TF/s` @ `T=1024`; `causal_conv1d_fwd`: `248 GB/s` = `85.1%` DRAM via BF16 VNNI `vdpbf16ps`; `rmsnorm_cpu`: `358 GB/s` @ `T=1024`). Multi-chunk `causal_conv1d_fwd` (`has_initial_state=True`, missing in upstream `conv.cpp:367`) is routed to our parity-verified AVX-512 kernel (`cos = 0.99989`).
