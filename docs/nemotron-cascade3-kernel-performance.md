# Nemotron-Labs-Cascade-3-30B-A3B — Standalone CPU Kernel Performance Journey

> **Model:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (`NemotronHForCausalLM`, 31.6B total / 3B active, BF16, 52 layers: 23 Mamba-2 + 23 ReLU² MoE + 6 NoPE GQA Attention)  
> **Primary Target Hardware:** Intel Xeon Platinum 8592+ (`emr`, `--constraint=ddr5600`, 2×64c, 2 NUMA domains; live uPP calibration in [machine_constants_emr_ddr5600.json](../plugin/validate/nemotron_cascade3/machine_constants_emr_ddr5600.json))  
> **Secondary Target Hardware:** Intel Xeon 6980P (`gnrap`, 2×128c, 6 SNC-3 domains)  
> **Operating Point:** `S = 1024`, `B = 32` (throughput headline) + `B = 1` (latency floor), `G = 128`  
> **Companion Page:** [End-to-End Wall-Time Journey](nemotron-cascade3-e2e-wall-time.md)

## 0. Hardware Ceilings (Measured Live on Target `emr` `ddr5600`)

Measured via `tools/uarch_perf_probe` on `pcl-sprh01.sc.intel.com` (2026-12-21):

| Metric | Full Node (2 sockets, 128c) | Single Socket / 1 NUMA Domain (`TP=1`, 64c est.) |
|---|---|---|
| DRAM Triad Bandwidth | `1157.0 GB/s` | `578.5 GB/s` |
| Peak Cache Bandwidth (`128 MB`) | `2094.8 GB/s` | `1047.4 GB/s` |
| BF16 AMX Streamed GEMM | `21,921.0 GFLOP/s` | `10,960.5 GFLOP/s` |
| FP32 AVX-512 GEMM | `7,727.2 GFLOP/s` | `3,863.6 GFLOP/s` |
| INT8 AMX GEMM | `41,970.6 GOPS` | `20,985.3 GOPS` |
| Roofline Ridge (BF16 / FP32) | `18.95 / 6.68 FLOP/B` | `18.95 / 6.68 FLOP/B` |

> *Note:* Single-socket figures are provisional (`full/2`) until single-socket STREAM/GEMM confirmation is recorded in Phase 1 Stage 0.

## 1. Per-Kernel Performance-Gap Ledger (Populated in Phase 1)

| Kernel | Op Contract | Roofline Floor (streaming) | Baseline (PyTorch) | Optimized C/C++ | Speedup | % Roof | Regime | Gap Class | Owning Phase | Status |
|---|---|---|---|---|---|---|---|---|---|---|
| **K1** `relu2_fused_moe` | 128 experts, top-6, H=2688, I=1856, BF16, non-gated `relu2` | *TBD Stage 0* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | Phase 1 | Open |
| **K2** `mamba2_chunk_scan` | Prefill SSD, H=64, D=64, N=128, G=8, chunk=128, FP32 | *TBD Stage 0* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | Phase 1 | Open |
| **K3** `mamba2_selective_state_update` | Decode SSM update, H=64, D=64, N=128, G=8, FP32 state | *TBD Stage 0* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | Phase 1 | Open |
| **K4** `mamba2_gated_rmsnorm` | `x * silu(z)` + group-RMSNorm (`group_size=512`, eps=1e-5) | *TBD Stage 0* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | Phase 1 | Open |
| **K5** `causal_conv1d_silu` | Depthwise causal conv1d (`C=6144, k=4, silu`, prefill + decode) | *TBD Stage 0* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | Phase 1 | Open |

*(Each kernel section below will include its mandatory Q1/Q2/Q3 roofline review card, streaming M-sweep `M=1..64`, `objdump %zmm`/AMX ISA proof, `f4_acceptance` parity vs `modeling_nemotron_h.py`, and "what didn't work, and why" record as Phase 1 progresses.)*
