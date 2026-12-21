# Nemotron-Labs-Cascade-3-30B-A3B — Standalone CPU Kernel Performance Journey

> **Model:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (`NemotronHForCausalLM`, 31.6B total / 3B active, BF16, 52 layers: 23 Mamba-2 + 23 ReLU² MoE + 6 NoPE GQA Attention)  
> **Primary Target Hardware:** Intel Xeon Platinum 8592+ (`emr`, `--constraint=ddr5600`, 2×64c, 2 NUMA domains; pinned to NUMA 0 / 64 physical cores `0-63` for `TP=1`)  
> **Secondary Target Hardware:** Intel Xeon 6980P (`gnrap`, 2×128c, 6 SNC-3 domains)  
> **Operating Point:** `S = 1024`, `B = 32` (throughput headline) + `B = 1` (latency floor), `G = 128`  
> **Authoritative Artifact:** [phase1_kernels_438064.json](../plugin/validate/nemotron_cascade3/results/phase1_kernels_438064.json) · **Source:** [nem3_cpu_kernels.cpp](../plugin/kernels/nemotron_cascade3/nem3_cpu_kernels.cpp)  
> **Companion Page:** [End-to-End Wall-Time Journey](nemotron-cascade3-e2e-wall-time.md)

## 0. Hardware Ceilings & Measurement Provenance (EMR `ddr5600`)

Measured live on `emr --constraint=ddr5600` (`pcl-sprh01` via `uarch_perf_probe`, and NUMA-0 pinned `job 438064`):

| Metric | Full Node (2 sockets, 128c) | Single Socket / NUMA 0 (`TP=1`, 64c) | Source |
|---|---:|---:|---|
| DRAM Triad Bandwidth | `1157.0 GB/s` | `578.5 GB/s` (nominal `full/2`) | [machine_constants_emr_ddr5600.json](../plugin/validate/nemotron_cascade3/machine_constants_emr_ddr5600.json) |
| Single-Socket 2-Stream Copy BW (cold) | — | `322.5 GB/s` | `job 438064` (256 MB copy, LLC-flushed) |
| Peak Cache Bandwidth (`128 MB`) | `2094.8 GB/s` | `1047.4 GB/s` | `uarch_perf_probe` |
| BF16 AMX Streamed GEMM | `21,921.0 GFLOP/s` | `10,960.5 GFLOP/s` | `uarch_perf_probe` |
| FP32 AVX-512 GEMM | `7,727.2 GFLOP/s` | `3,863.6 GFLOP/s` | `uarch_perf_probe` |
| Roofline Ridge (BF16 / FP32) | `18.95 / 6.68 FLOP/B` | `18.95 / 6.68 FLOP/B` | `peak / DRAM Triad` |

- **Build flags:** `-O3 -march=native -fopenmp -mprefer-vector-width=512 -DCPU_CAPABILITY_AVX512`
- **ISA verification (`objdump -d`):** `759 %zmm` instructions, `40 vdpbf16ps` instructions, plus `at::native::cpublas::brgemm` (AMX BF16) and MKL/oneDNN SGEMM (`at::mm_out`/`addmm_out`).
- **Streaming discipline:** 256 MB LLC flush (`> 2×` per-socket LLC) before **every single timed call** (`inner=1`), 5 replicates, median reported.
- **Correctness oracle:** Authoritative PyTorch math transcribed directly from `modeling_nemotron_h.py`, FP64 cosine, both-sides finiteness, mutation test, and 3-run `torch.equal` bit-exact determinism.

---

## 1. Per-Kernel Performance-Gap Ledger (Phase-1 Exit, `job 438064`)

| Kernel | Operating Point | Roofline Floor (1-sock) | PyTorch Baseline | Optimized C/C++ (median) | Speedup | % Roof (1-sock) | Regime | Gap Class | Owning Phase | Status |
|---|---|---:|---:|---:|---:|---:|---|---|---|---|
| **K1** `relu2_fused_moe` | `M=1` / `M=32` / `M=64` | `0.21 / 3.07 / 4.24 ms` (Triad) | `3.18 / 40.04 / 59.49 ms` | **`0.47 / 7.08 / 9.57 ms`** | **`6.82× / 5.66× / 6.21×`** | `44% / 43% / 44%` Triad (`78–80%` copy BW) | Memory-BW | **AT-CEILING** *(persistent scratch → Phase 2)* | Phase 1 / Phase 2 | Closed (P1) |
| **K2** `mamba2_chunk_scan` | `B=1,S=1024` / `B=4,S=1024` | `1.39 / 5.56 ms` (FP32 peak) | *(6D eager OOMs)* | **`12.50 / 20.09 ms`** | N/A (gap) | `11.1% / 27.7%` FP32 peak | Compute (small SGEMM + `expf`) | **AT-CEILING** | Phase 1 | Closed (P1) |
| **K3** `mamba2_selective_state_update` | `B=1` / `B=32` / `B=64` | `0.007 / 0.232 / 0.463 ms` (Triad) | `0.36 / 8.92 / 16.91 ms` | **`0.04 / 0.23 / 0.56 ms`** | **`8.75× / 39.65× / 30.30×`** | `18% / 103%* / 83%` Triad | Memory-BW (`B≥32`) / Latency (`B=1`) | **AT-CEILING** | Phase 1 | Closed (P1) |
| **K4** `mamba2_gated_rmsnorm` | `T=1` / `T=32` / `T=1024` | `0.04 / 1.36 / 43.5 µs` (Triad) | `76.6 / 323.1 / 2169 µs` | **`13.5 / 28.5 / 78.4 µs`** | **`5.67× / 11.34× / 27.67×`** | `0.3% / 4.8% / 55.5%` Triad (`99.6%` copy BW) | Latency (`T≤32`) / Memory-BW (`T=1024`) | **AT-CEILING** (`T=1024`) / **WRONG-CEILING** (`T≤32`) | Phase 1 | Closed (P1) |
| **K5** `relu2_cpu` | `T=1024` | `26.3 µs` (Triad) | `109.1 µs` | **`38.9 µs`** | **`2.80×`** | `67.6%` Triad (L3-resident) | Cache-resident | **AT-CEILING** | Phase 1 | Closed (P1) |

*\*K3 `B=32` (134 MB state) sits near the EMR per-socket LLC boundary and benefits slightly from L3 residency; at `B=64` (268 MB, fully spilling LLC) it sustains `480.9 GB/s` = `83.1%` of 1-socket DRAM Triad.*

---

## 2. Per-Kernel Deep Dives & Mandatory Q1 / Q2 / Q3 Cards

### K1 — `relu2_fused_moe_cpu` (Non-gated ReLU² FusedMoE, 93% of weights)

| Review Question | Answer (`M=32, E=128, topk=6, H=2688, I=1856`, streaming, `emr ddr5600` NUMA 0) |
|---|---|
| **Q1a. Compute roofline gap (by dtype)** | Achieved `540.9 GFLOP/s` — `4.9%` of 1-socket BF16 AMX (`10,960.5 GF/s`, `95.1%` gap). |
| **Q1b. Reason for compute gap** | Deeply memory-BW-bound at decode (`AI = 2.15 FLOP/B` ≪ BF16 ridge `18.95`); each active expert sees only `~2.2` tokens on average, streaming `1.78 GB` of BF16 weights per layer. |
| **Q1c. Mechanisms to fix compute gap** | Already switches adaptively: AVX-512-BF16 `_mm512_dpbf16_ps` `tinygemm` for `m_size ≤ 4` (avoids AMX tile underfill) and `cpublas::brgemm` (AMX) for `m_size > 4` (prefill). |
| **Q2a. Memory-BW roofline gap & AI vs. ridge** | Achieved `251.0 GB/s` (`43.4%` of `578.5 GB/s` Triad, `77.8%` of `322.5 GB/s` 1-sock copy BW); `AI = 2.15 FLOP/B` vs BF16 ridge `18.95`. |
| **Q2b. Reason for memory-BW gap** | Non-contiguous expert-weight streams (`89` distinct experts), per-call `at::empty` scratch allocations (`ic1`, `ic2`, `sorted_A`), and OpenMP barrier synchronization between Stage 1 and Stage 2. |
| **Q2c. Mechanisms to fix memory-BW gap** | Merged Stages 1–3 into one `#pragma omp parallel` region with static scheduling (done); Phase-2 persistent thread-local scratch buffers will eliminate per-call `at::empty` page faults. |
| **Q3. Latency-bound? (Why & mitigation)** | No at `M≥4` (BW-bound); partially at `M=1` (`0.47 ms`, 6 active experts = `120 MB`), mitigated by parallelizing over `(mblock × NB)` (`348` tasks) to fill all 64 cores even at `M=1` (`6.82×` speedup). |

### K2 — `mamba2_chunk_scan_cpu` (Prefill Chunked SSD, `chunk_size=128`, FP32)

| Review Question | Answer (`B=4, S=1024, H=64, D=64, N=128, G=8`, streaming, `emr ddr5600` NUMA 0) |
|---|---|
| **Q1a. Compute roofline gap (by dtype)** | Achieved `1,068.9 GFLOP/s` — `27.7%` of 1-socket FP32 peak (`3,863.6 GF/s`, `72.3%` gap). |
| **Q1b. Reason for compute gap** | Four small per-chunk SGEMMs (`128×128×128`, `128×64×128`, `64×128×128`) interleaved with scalar causal `expf` decay masks and per-chunk gather/copy; FP32 has no AMX unit. |
| **Q1c. Mechanisms to fix compute gap** | Upgraded all 4 contractions to donor MKL/oneDNN SGEMM (`at::mm_out`/`addmm_out` over zero-alloc `at::from_blob`, `+31%` over hand-written AVX-512 loops: `815 → 1,069 GF/s`). |
| **Q2a. Memory-BW roofline gap & AI vs. ridge** | Compute-bound (`AI > 40 FLOP/B` ≫ FP32 ridge `6.68`); per-head state (`32 KB`) and chunk scratch (`< 256 KB`) are L1/L2-resident. |
| **Q2b. Reason for memory-BW gap** | N/A — L2-resident compute-bound kernel. |
| **Q2c. Mechanisms to fix memory-BW gap** | N/A — working set fits in private L2 per core (`2 MB/core`). |
| **Q3. Latency-bound? (Why & mitigation)** | No at `B≥4`; at `B=1` (`64` heads across `64` cores), tail-head imbalance lowers utilization to `429.6 GF/s`. |

### K3 — `mamba2_selective_state_update_cpu` (Decode SSM State Update, FP32)

| Review Question | Answer (`B=64` cold DRAM / `B=32`, `H=64, D=64, N=128`, streaming, `emr ddr5600` NUMA 0) |
|---|---|
| **Q1a. Compute roofline gap (by dtype)** | Achieved `~150 GFLOP/s` (`3.9%` of FP32 peak) — purely memory-BW-bound (`AI = 0.625 FLOP/B`). |
| **Q1b. Reason for compute gap** | Only 5 FLOPs per 8 bytes (read + write FP32 state element); `AI = 0.625` ≪ FP32 ridge `6.68`. |
| **Q1c. Mechanisms to fix compute gap** | N/A — compute is completely hidden behind DRAM traffic. |
| **Q2a. Memory-BW roofline gap & AI vs. ridge** | Achieved `480.9 GB/s` at `B=64` (`83.1%` of `578.5 GB/s` Triad, `16.9%` gap); `596.3 GB/s` at `B=32` (partially L3-assisted); `AI = 0.625 FLOP/B` vs ridge `6.68`. |
| **Q2b. Reason for memory-BW gap** | Minimal gap (`16.9%`) at `B=64` from prefetch startup and `state` write-allocate RFO traffic; `B=1` (`4.2 MB`) is launch/barrier-limited (`101.8 GB/s`). |
| **Q2c. Mechanisms to fix memory-BW gap** | Already fused into a single-pass AVX-512 kernel reading/writing each state element once (`39.65×` @ `B=32`, `30.30×` @ `B=64`). |
| **Q3. Latency-bound? (Why & mitigation)** | Only at `B=1` (`40 µs`, `8.75×` vs PyTorch) due to OpenMP fork-join over `64` heads; mitigated by `collapse(2) schedule(static)`. |

### K4 — `mamba2_gated_rmsnorm_cpu` (`x * silu(z)` + Group-RMSNorm, `group_size=512`)

| Review Question | Answer (`T=1024` / `T=32` / `T=1`, `D=4096, group_size=512`, streaming, `emr ddr5600` NUMA 0) |
|---|---|
| **Q1a. Compute roofline gap (by dtype)** | Memory-BW-bound (`T=1024`) and latency-bound (`T≤32`); inlined Cephes AVX-512 `exp` hides `silu(z)` compute. |
| **Q1b. Reason for compute gap** | Low AI (`~2 FLOP/B` ≪ ridge `6.68`). |
| **Q1c. Mechanisms to fix compute gap** | Already uses inlined AVX-512 `avx512_exp_ps` (`~1 ULP`) + stack-resident `u[512]` L1 buffer (`27.67×` @ `T=1024`). |
| **Q2a. Memory-BW roofline gap & AI vs. ridge** | Achieved `321.1 GB/s` at `T=1024` (`99.6%` of `322.5 GB/s` 1-sock copy BW, `55.5%` of Triad). |
| **Q2b. Reason for memory-BW gap** | Saturates 1-socket copy bandwidth at `T=1024`; tiny working set (`24 KB` at `T=1`, `768 KB` at `T=32`) is dispatch-limited. |
| **Q2c. Mechanisms to fix memory-BW gap** | Single-pass stack-buffered fusion already eliminates 4–5 eager DRAM round-trips. |
| **Q3. Latency-bound? (Why & mitigation)** | Yes for `T=1` (`13.5 µs`) and `T=32` (`28.5 µs`); mitigated by serial fallback below `16` groups (`if (total_groups >= 16)`). |

### K5 — `relu2_cpu` (Shared-Expert Activation, `I=3712`)

| Review Question | Answer (`T=1024, I=3712`, streaming, `emr ddr5600` NUMA 0) |
|---|---|
| **Q1a–Q1c. Compute gap** | Pure elementwise (`AI = 0.5 FLOP/B`), AVX-512 `max(0,x)^2` achieves `2.80×` over PyTorch (`38.9 µs`). |
| **Q2a–Q2c. Memory-BW gap** | `391 GB/s` (cache-resident `15.2 MB` working set > `322.5 GB/s` DRAM copy BW). |
| **Q3. Latency-bound?** | Serial threshold `if (N >= 8192)` avoids OMP spawn overhead at decode `B=1`. |

---

## 3. What Didn't Work & Self-Audit Catches (First-Class Record)

1. **Measurement catch (`job 438059 → 438061`):** Initial benchmark used `inner=5` after a single LLC flush, allowing L3 reuse on calls 2–5 (`895 GB/s` on K3 `B=32`). Caught by physics sanity check (Rule 10) and fixed to `inner=1` with a 256 MB LLC flush before **every** timed call.
2. **Cosine precision catch (`job 438059 → 438061`):** FP32 `torch.dot / norm` produced `1.0022` on large FP32 state tensors due to FP32 reduction drift. Fixed to FP64 cosine (`cos ∈ [0.999986, 1.000000]`).
3. **Donor SGEMM symbol catch (`job 438063 → 438064`):** `at::native::cpublas::gemm` is not `TORCH_API`-exported in `libtorch_cpu.so`; switched to zero-alloc `at::from_blob` + `at::mm_out`/`addmm_out`, lifting K2 from `815 → 1,069 GF/s` (`+31%`) with `cos = 1.0000000`.
