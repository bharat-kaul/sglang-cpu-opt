# Nemotron-Labs-Cascade-3-30B-A3B — Standalone CPU Kernel Performance Journey

> **Model:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (`NemotronHForCausalLM`, 31.6B / 3B active, BF16, 52 layers: 23 Mamba-2 + 23 ReLU² MoE + 6 NoPE GQA)  
> **Target:** Intel Xeon Platinum 8592+ (`emr --constraint=ddr5600`, NUMA 0 / 64c `TP=1`; 1-socket ceilings: `578.5 GB/s` DRAM Triad, `322.5 GB/s` cold 2-stream copy, `49.5 TF/s` prepacked BF16 AMX, `3.86 TF/s` FP32 AVX-512)  
> **Provenance:** [nem3_cpu_kernels.cpp](../plugin/kernels/nemotron_cascade3/nem3_cpu_kernels.cpp) (`1,132 %zmm`, `40 vdpbf16ps` + AMX `cpublas::brgemm` via `objdump`), cold-cache LLC-flushed per call (`inner=1`, 5-rep median), FP64 cosine vs. `modeling_nemotron_h.py` (`cos ∈ [0.999986, 1.000000]`), raw JSON: [phase1_kernels_441240.json](../plugin/validate/nemotron_cascade3/results/phase1_kernels_441240.json)  
> **Companion Page:** [End-to-End Wall-Time & Accuracy Journey](nemotron-cascade3-e2e-wall-time.md)

---

## 1. Standalone Kernels vs. EMR Roofline

![Nemotron-Labs-Cascade-3-30B-A3B standalone CPU kernels vs. 1-socket EMR DDR5600 roofline](plots/nem3_kernels_emr_v2.png)

> Direct chart link (Pages fallback): https://bharat-kaul.github.io/sglang-cpu-opt/images/34d4fdb0c5225d3503fa9a7b8f1d9310797536f27aebb2e3b7f1bd55b37b00bc/docs/plots/nem3_kernels_emr_v2.png

*(GNR-AP secondary confirmation plot will be added alongside EMR once EMR BF16 standalone & E2E closure is signed off.)*

---

## 2. Per-Kernel Roofline, Gap Analysis & Optimizations

### K1 · `relu2_fused_moe_cpu` (Non-Gated ReLU² FusedMoE — 93% of weights)
- **Roofline (`M=32, E=128, topk=6, E_dist=89, H=2688, I=1856`):** `Bytes = 89 × 2 × 2688 × 1856 × 2 B = 1.776 GB`, `FLOPs = 32 × 6 × 4 × 2688 × 1856 = 3.831 GFLOP` → `AI = 2.16 FLOP/B` ≪ BF16 ridge (`18.95`) → **Memory-BW-bound**, 1-socket Triad floor `3.07 ms` (`5.51 ms` at 2-stream copy BW).
- **Result vs. Roofline:** **`6.91 ms`** (**`5.15×`** vs. PyTorch `35.59 ms`; `M=1`: `0.46 ms`, `6.9×`; `M=64`: `9.50 ms`, `5.5×`) → **`256.9 GB/s`** (**`44.4%`** of Triad / **`79.7%`** of 1-socket copy BW; `554 GF/s` = `1.1%` of prepacked AMX peak due to BW bound; not latency-bound for `M≥4`).
- **Gap & Remediation:** The remaining gap to `weight_packed_linear` (`427–490 GB/s`) is non-contiguous streaming across `89–94` scattered 20 MB experts. Controlled A/B (`job 441262`) proved **expert-grouped persistent per-thread scratch (`tls_ic1_pool`)** delivers **`+39%` at 32 threads** (`11.41 → 8.21 ms` @ `M=32`, `164 → 229 GB/s`) when `num_mb ≥ 2 × threads`, while balanced `(mb × NB)` sharding avoids the 2-wave tail at 64 threads (`6.94 ms`, `270.5 GB/s`); dual-accumulator K-unroll tested neutral. Further gains require reducing weight precision (INT8/FP4) if accuracy budget permits.
- **Optimizations:** Prepacked `w1` and `w2` once at load into VNNI2 `[E, N/32, K/2, 32, 2]`, fused Stages 1–3 into a single `#pragma omp parallel` region with adaptive dispatch between **expert-grouped persistent per-thread L1 scratch** (`num_mb ≥ 2 × threads`, zero `ic1` DRAM traffic & zero inter-stage barrier) and balanced `(mb × NB)` sharding (`num_mb < 2 × threads`), and switched adaptively between AVX-512-BF16 `_mm512_dpbf16_ps` `tinygemm` (`m_size ≤ 4`) and AMX `cpublas::brgemm` (`m_size > 4`).

### K2b · `mamba2_chunk_scan_bf16_amx_cpu` (Prefill Chunked SSD, `chunk_size=128`, BF16 AMX + FP32 State)
- **Roofline (`B=1..4, S=1024, H=64, D=64, N=128, G=8`):** `FLOPs ≈ T·H·(2·C·N + 2·C·D + 4·N·D) = 5.37 GFLOP` (`B=1`) / `21.47 GFLOP` (`B=4`), L2-resident `32 KB` state + `<256 KB` chunk scratch → **Compute-bound** (1-socket FP32 floor `1.39 / 5.56 ms`; BF16 AMX unlocks `>10×` compute headroom on the 4 inner contractions).
- **Result vs. Roofline:** **`1.67 ms`** at `B=1, S=1024` (**`3,207.5 GF/s`**, **`5.53×`** over our FP32 SGEMM `9.25 ms`, **`83.0%`** of FP32 peak, `cos = 0.9999998`); `B=4, S=1024`: **`12.65 ms`** (**`1,698.2 GF/s`**, **`1.48×`** over FP32 SGEMM `18.66 ms`, `cos = 0.9999998`).
- **Gap & Remediation:** Remaining time at `B=4` is per-chunk transposed VNNI2 packing (`B_buf^T`, `cur_state^T`) and scalar tail packing; further speedup requires SIMD-transposed VNNI2 packing or keeping `B`/`C` natively BF16 end-to-end.
- **Optimizations:** Parallelized independently over `(seq, head)` with L2-resident FP32 running state, upgraded all 4 chunk contractions to BF16 AMX `at::native::cpublas::brgemm` with FP32 accumulation (matching Hopper's BF16 Tensor Core SSD, while keeping exact FP32 SGEMM fallback for non-multiple-of-16 tail chunks), and vectorized FP32→BF16 conversion and causal `exp(dA_cs)` decay with AVX-512 intrinsics (`avx512_exp_ps`).

### K3 · `mamba2_selective_state_update_cpu` (Decode SSM State Update, FP32)
- **Roofline (`B=64` cold DRAM / `B=32`, `H=64, D=64, N=128`):** `Bytes = B × 64 × 64 × 128 × 4 B × 2 (R+W) = 268.4 MB` (`B=64`), `FLOPs = 5` per element → `AI = 0.625 FLOP/B` ≪ FP32 ridge `6.68` → **Memory-BW-bound**, 1-socket Triad floor `0.464 ms` (`B=64`).
- **Result vs. Roofline:** **`0.52 ms`** at `B=64` (**`28.63×`** vs. PyTorch `15.03 ms`, **`511.4 GB/s` = `88.4%` of 1-socket Triad**); `B=32`: **`0.21 ms`** (**`37.44×`**, `632.8 GB/s`, partially L3-assisted); `B=1`: **`0.04 ms`** (**`8.79×`**, latency-bound at `4.2 MB`).
- **Gap & Remediation:** **At ceiling** (`88.4%` of DRAM Triad at cold `B=64`); the remaining `11.6%` is hardware-prefetch startup and write-allocate RFO traffic — nothing material left to bridge without changing state precision (which `modeling_nemotron_h.py` requires in FP32).
- **Optimizations:** Wrote a single-pass AVX-512 C++ kernel parallelized with `collapse(2) schedule(static)` over `(batch, head)` that computes `dt = clamp(softplus(dt + dt_bias))`, `dA = exp(dt * A)`, updates `state[d, n]` in place, and accumulates `y[d] = sum_n(state * C) + D * x` in ZMM registers in a single DRAM read+write pass.

### K4 · `mamba2_gated_rmsnorm_cpu` (`x * silu(z)` + Group-RMSNorm, `group_size=512`)
- **Roofline (`T=1024, D=4096, group_size=512`):** `Bytes = 1024 × 4096 × 2 B × 3 (read x, z; write y) = 25.17 MB`, `AI ≈ 2 FLOP/B` → **Memory-BW-bound** at `T=1024` (Triad floor `43.5 µs`), **Latency-bound** at `T≤32`.
- **Result vs. Roofline:** **`69.3 µs`** at `T=1024` (**`33.66×`** vs. PyTorch `2.33 ms`, **`363.2 GB/s` = `62.8%` Triad / `>100%` copy BW**); `T=32`: **`25.6 µs`** (`9.55×`); `T=1`: **`11.3 µs`** (`6.63×`).
- **Gap & Remediation:** **At ceiling** at `T=1024` (saturates 1-socket copy bandwidth); `T≤32` (`24–768 KB`) is fixed OMP/call-dispatch latency with serial fallback below 16 groups.
- **Optimizations:** Fused `u = x * silu(z)` (using inlined Cephes AVX-512 `avx512_exp_ps`), group sum-of-squares, and `rsqrt(var + eps) * weight` into one stack-buffered (`u[512]` L1-resident) AVX-512 pass over `(token, group)`, eliminating 4–5 eager DRAM intermediates.

### K5 · `relu2_cpu` (Shared-Expert Activation, `I=3712`)
- **Roofline & Result (`T=1024`):** `15.2 MB` working set (L3-resident), **`32.0 µs`** (**`2.55×`** vs. PyTorch `81.7 µs`, `475 GB/s` cache-resident — **At ceiling**). Uses 32-wide AVX-512 BF16→FP32→`max(0,x)^2`→BF16 with serial fallback for `N < 8192`.

### Audited Native C++ Donors (`sgl_kernel`, `job 441227`) — All Verified at Ceiling (No Rewrite Needed)
- **`weight_packed_linear` (`mamba2.in_proj 2688→10304`):** `M=1`: **`0.113 ms`** (**`489.6 GB/s` = `84.6%` Triad**); `M=32`: **`0.132 ms`** (`426.9 GB/s`, `13.5 TF/s`); `M=1024`: **`1.145 ms`** (**`49.5 TF/s`** on 1 socket AMX BF16) — **At ceiling**.
- **`rmsnorm_cpu` (`H=2688`):** `T=1024`: **`30.8 µs`** (**`357.5 GB/s`**, `61.8%` Triad / `>100%` copy BW); `T=1`: `8.9 µs` — **At ceiling**.
- **`causal_conv1d_{fwd,update}_cpu` (`C=6144, k=4, silu`):** `fwd T=1024`: **`114.6 µs`** (**`219.6 GB/s`**, `68%` copy BW); `update B=32`: **`55.4 µs`** (`1.27 ms` total across all 23 layers); `update B=1`: `30.4 µs` — **At ceiling** (tiny working set at decode).
