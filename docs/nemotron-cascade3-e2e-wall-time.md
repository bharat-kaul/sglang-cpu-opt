# Nemotron-Labs-Cascade-3-30B-A3B — End-to-End CPU Wall-Time & Accuracy Journey

> **Model:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (`NemotronHForCausalLM`, 63.16 GB BF16, 52 layers: 23 Mamba-2 + 23 ReLU² MoE + 6 NoPE GQA Attention)  
> **Primary Target Hardware:** Intel Xeon Platinum 8592+ (`emr`, `--constraint=ddr5600`, `TP=1`, 1 NUMA domain / 64 physical cores)  
> **Secondary Target Hardware:** Intel Xeon 6980P (`gnrap`, `TP=1`)  
> **Operating Point:** `S = 1024`, `B = 32` (throughput headline) + `B = 1` (latency floor), `G = 128`  
> **Companion Page:** [Standalone Kernel Performance Journey](nemotron-cascade3-kernel-performance.md)

## 1. Phase-0 Analytical Roofline Ceilings (Idealized Single-Socket `TP=1`, EMR `ddr5600`)

Derived from the exact 13-shard safetensors census (`63.16 GB` BF16) and live `uarch_perf_probe` (`578.5 GB/s` 1-socket BW est., `10.96 TF/s` BF16 AMX, `3.86 TF/s` FP32 AVX-512):

| Phase / Operating Point | Active Bytes / Step | FLOPs / Step | Arithmetic Intensity | Regime | Idealized 1-Socket Floor | Idealized 1-Socket Ceiling | Dominant Op-Class |
|---|---:|---:|---:|---|---:|---:|---|
| **Decode `B=1, S=1024`** (latency floor) | `6.57 GB` (`E_dist=6.0`) | `6.60 GFLOP` | `1.00 FLOP/B` | Memory-BW | `11.36 ms/tok` | `88.0 tok/s` | Routed MoE (`41.9%`), Mamba proj (`27.1%`) |
| **Decode `B=32, S=1024`** (throughput) | `53.18 GB` (`E_dist=100.5`) | `211.16 GFLOP` | `3.97 FLOP/B` | Memory-BW | `91.94 ms/step` | `348.1 tok/s` | Routed MoE (`86.7%`), SSM state R/W (`5.8%`) |
| **Prefill `B=1, S=1024`** (`T=1024`) | `63.16 GB` | `6.05 TFLOP` | `95.7 FLOP/B` | Compute | `572.3 ms` | `1,789 tok/s` | Routed MoE (`46.6%`), Mamba proj (`30.2%`) |
| **Prefill `B=32, S=1024`** (`T=32768`) | `63.16 GB` | `193.46 TFLOP` | `3063 FLOP/B` | Compute | `18,313 ms` | `1,789 tok/s` | Routed MoE (`46.6%`), Mamba proj (`30.2%`), FP32 SSD (`5.6%` time) |

> *Note:* Above values are **idealized single-resource predictions** (not calibrated achievable targets). Matched achievable time-budget targets will be published alongside measured E2E numbers in Phase 2.

## 2. Progressive Integration Wall-Time Ledger (Populated in Phase 2)

| Step | Toggle / Change | Proxy Prefill (tok/s) | Proxy Decode B=32 (tok/s) | Proxy Decode B=1 (tok/s) | Full-Depth Prefill (tok/s) | Full-Depth Decode B=32 (tok/s) | Full-Depth Decode B=1 (tok/s) | Dispatch Provenance (`eager==0`?) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 0. Kosher baseline | Reference CPU bring-up | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | Baseline |
| 1. +K1 `relu2_fused_moe` | `NEM3_CPU_MOE=1` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| 2. +K3 `selective_state_update` | `NEM3_CPU_SSU=1` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| 3. +K2 `mamba2_chunk_scan` | `NEM3_CPU_SSD=1` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| 4. +K4 `gated_rmsnorm` + K5 `conv1d` | `NEM3_CPU_NORM_CONV=1` | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| 5. Runtime/NUMA config tuning | Final optimal preset | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

## 3. Accuracy Sign-Off Ledger (Populated in Phase 0 & Phase 3)

| Benchmark / Gate | GPU Oracle (`1× H200`, SGLang `0.5.20`) | CPU Optimized (`emr` `ddr5600`) | Published Card | Status |
|---|---|---|---|---|
| Frozen 4-prompt greedy parity (instruct) | *In flight* | *TBD* | — | Phase 0 |
| Per-layer parity (all 52 layers) | *TBD* | *TBD* | — | Phase 0/2 |
| **Route B:** GSM8K (matched CPU↔GPU) | *TBD* | *TBD* | — | Phase 3 |
| **Route A:** GPQA-Diamond (`enable_thinking=True`) | *TBD* | *TBD* | `84.8%` | Phase 3 |
