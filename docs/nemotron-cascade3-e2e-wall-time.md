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

## 2. Measured End-to-End Wall-Time (`job 441211`, EMR `ddr5600`, 1 Socket / 32c `TP=1`, `eager == 0`)

- **Launch preset:** `SGLANG_CPU_OMP_THREADS_BIND=0-31`, `OMP_NUM_THREADS=32`, `OMP_WAIT_POLICY=active`, `GOMP_SPINCOUNT=1000000`, `numactl --physcpubind=0-33 --membind=0`, `chunked_prefill_size=4096`.
- **Dispatch provenance ([dispatch_audit_441211.json](../plugin/validate/nemotron_cascade3/results/dispatch_audit_441211.json)):** `eager == 0` across all 7 hot ops (`100% c_kernel`: `relu2_fused_moe`, `mamba2_chunk_scan`, `mamba2_selective_state_update`, `mamba2_gated_rmsnorm`, `shared_relu2`, `causal_conv1d_fwd`, `causal_conv1d_update`).
- **Kosher eager baseline (`job 441215`, `NEM3_CPU_*=0`):** tripped SGLang's 300s watchdog on its first batch due to eager Mamba-2 + MoE overhead.

| Step / Config | Prefill `B=1, S=1025` | Decode `B=1` (TPOT) | Prefill `B=32, S=1024` | Decode `B=32` Agg. (TPOT) | Dispatch (`eager==0`?) |
|---|---:|---:|---:|---:|---|
| 1-thread misconfig (`job 440207`, `torch_num_threads=1`) | `87.4 tok/s` (`11.73 s`) | `2.11 tok/s` (`473.6 ms`) | *(timed out)* | *(timed out)* | Yes (`eager=0`) |
| **All native C++ K1–K5 + 32c preset (`job 441211`)** | **`1,129.8 tok/s`** (`0.907 s`, **12.9×**) | **`21.40 tok/s`** (`46.74 ms`, **10.1×**) | **`1,798.4 tok/s`** (`18.32 s`) | **`356.91 tok/s`** (`89.66 ms`)* | **Yes (`eager=0`)** |

*\*Self-audit note: `356.91 tok/s` slightly exceeds the `348.1 tok/s` uniform-routing analytical estimate because real learned routing on English text activates fewer distinct experts than uniform random routing (`E_dist < 100.5/128`).*

## 3. Accuracy Sign-Off Ledger (Identical Checkpoint, `TP=1`, `enable_thinking=False`)

| Benchmark / Gate | GPU Oracle (`1× H200`, `sglang:v0.5.20-cu130`) | CPU Optimized (`emr ddr5600`, 32c NUMA 0) | Delta / Notes | Status |
|---|---|---|---|---|
| Frozen 4-prompt greedy parity (`jobs 438050 / 441211`) | 4/4 reference | **4/4 exact char-for-char match** | Axis-3 batch invariance (`B1==B4`): `True` | **PASS** |
| **Route B:** Matched 200-Q GSM8K (`jobs 441216 / 441217`) | **`177/200` (`88.50%`)**, `0` invalid | **`177/200` (`88.50%`)**, `0` invalid | **`0.00 pp` delta** (`both_ok=172`, `gpu_only=5`, `cpu_only=5`, `91.0%` identical pred) | **PASS** |
| **Route A:** GPQA-Diamond (`enable_thinking=True`) | *Pending* | *Pending* | Published card: `84.8%` | Pending |
