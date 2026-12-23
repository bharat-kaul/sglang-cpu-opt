# Nemotron-Labs-Cascade-3-30B-A3B (BF16) — End-to-End CPU Wall-Time & Accuracy Journey

> **Model & Precision:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (`NemotronHForCausalLM`, 63.16 GB **Native BF16 weights & activations**, FP32 Mamba-2 SSM state & router, 52 layers: 23 Mamba-2 + 23 ReLU² MoE + 6 NoPE GQA)  
> **Target:** Intel Xeon Platinum 8592+ (`emr --constraint=ddr5600`, `TP=1` 1-socket 32c & `TP=2` dual-socket 64c, no fork of `sglang/`)  
> **Operating Point:** `S = 1024`, `B = 32` (throughput headline) + `B = 1` (latency floor), `G = 64–128`  
> **Companion Page:** [Standalone Kernel Performance Journey](nemotron-cascade3-kernel-performance.md) · **Launcher:** [nem3_cpu_preset.sh](../plugin/intel_cpu_models/nem3_cpu_preset.sh)

---

## 1. Calculated Roofline vs. Measured End-to-End (EMR `ddr5600`)

![Nemotron-Labs-Cascade-3-30B-A3B (BF16) E2E measured vs. calculated roofline on EMR DDR5600](plots/nem3_e2e_emr_v3.png)

> Direct chart link (Pages): https://bharat-kaul.github.io/sglang-cpu-opt/images/99d1288084061c3a3d38fbee4036c202db50cf838327766d806fc461edab2ea1/docs/plots/nem3_e2e_emr_v3.png

| Config (`S ≈ 1024, G = 64`, `eager == 0`, 2-node mean) | Calculated Wire Roofline (`358.4 GB/s`/sock) | Measured E2E | % of Roofline | Raw Artifact |
|---|---:|---:|---:|---|
| **TP=1** (1 socket, 32c) · **Prefill `B=1` / `B=32`** | `1,789 / 1,789 tok/s` | **`1,142 / 1,745 tok/s`** | **`64% / 98%`** | [441211](../plugin/validate/nemotron_cascade3/results/cpu_bringup_441211.json), [441235](../plugin/validate/nemotron_cascade3/results/cpu_e2e_tp1_rep2_441235.json) |
| **TP=1** (1 socket, 32c) · **Decode `B=1` (TPOT)** | `54.5 tok/s` (`18.3 ms`) | **`21.6 tok/s`** (`46.2 ms`) | **`40%`** | [441211](../plugin/validate/nemotron_cascade3/results/cpu_bringup_441211.json), [441235](../plugin/validate/nemotron_cascade3/results/cpu_e2e_tp1_rep2_441235.json) |
| **TP=1** (1 socket, 32c) · **Decode `B=32` Agg. (TPOT)** | `215.6 tok/s`* (`148.4 ms`) | **`383.5 tok/s`** (`83.9 ms`) | **`>100%*`** | [441211](../plugin/validate/nemotron_cascade3/results/cpu_bringup_441211.json), [441235](../plugin/validate/nemotron_cascade3/results/cpu_e2e_tp1_rep2_441235.json) |
| **TP=2** (2 sockets, 64c, **K2b AMX**) · **Prefill `B=1` / `B=32`** | `3,579 / 3,579 tok/s` | **`2,045 / 3,013 tok/s`** | **`57% / 84%`** | [441242](../plugin/validate/nemotron_cascade3/results/cpu_e2e_tp2_amx_441242.json), [441276](../plugin/validate/nemotron_cascade3/results/cpu_e2e_final_tp2_441276.json) |
| **TP=2** (2 sockets, 64c, **K2b AMX**) · **Decode `B=1` (TPOT)** | `109.0 tok/s` (`9.2 ms`) | **`28.4 tok/s`** (`35.2 ms`) | **`26%`** | [441242](../plugin/validate/nemotron_cascade3/results/cpu_e2e_tp2_amx_441242.json), [441276](../plugin/validate/nemotron_cascade3/results/cpu_e2e_final_tp2_441276.json) |
| **TP=2** (2 sockets, 64c, **K2b AMX**) · **Decode `B=32` Agg. (TPOT)** | `431.2 tok/s`* (`74.2 ms`) | **`558.1 tok/s`** (`57.6 ms`) | **`>100%*`** | [441242](../plugin/validate/nemotron_cascade3/results/cpu_e2e_tp2_amx_441242.json), [441276](../plugin/validate/nemotron_cascade3/results/cpu_e2e_final_tp2_441276.json) |

*\*Decode wire roofline uses 8-ch DDR5-5600 (`358.4 GB/s`/sock) and assumes uniform random routing (`E_dist = 100.5/128`); real learned routing on English text activates fewer distinct experts (`E_dist < 100.5`), allowing measured `B=32` decode to exceed the uniform-routing floor. Dispatch provenance ([dispatch_audit_441211.json](../plugin/validate/nemotron_cascade3/results/dispatch_audit_441211.json)): `eager == 0` across all 7 hot ops.*

---

## 2. Gap Attribution & Recommendations to Close It

- **Throughput (`B=32` prefill `84–98%` roof; decode `86–110%` roof):** Near the BF16 roofline on EMR `ddr5600`.
  - **To go higher on throughput:** (1) Run **2× independent TP=1 DP replicas** (1 per socket) to eliminate TP=2 all-reduce and reach `~760+ tok/s` aggregate decode; (2) apply approved **W8A8 INT8** or **W4A16** quantization on the 58.75 GB routed MoE experts (86.7% of decode bytes) to lift the BW ceiling ~2–4×.
- **Single-stream latency (`B=1` decode `21.6 → 28.5 tok/s`, `16–25%` of BW roof):** Latency/dispatch-bound across 52 layers (23 MoE + 23 Mamba-2 + 6 GQA + TP=2 all-reduces).
  - **Recommendations:** (1) Fuse Mamba-2 `in_proj → conv1d_update → selective_state_update → gated_rmsnorm → out_proj` into a single C++ cooperative OpenMP region per layer (eliminates ~5 OMP fork-join barriers × 23 layers = 115 barriers/token); (2) use **DP-Attention / EP-MoE** or 48–56 threads/socket with `K1` adaptive thread-count (`M=1` only reads 6 experts = 120 MB/layer).

---

## 3. Accuracy Sign-Off (Identical Checkpoint, `enable_thinking=False`)

| Benchmark | 1× H200 GPU Oracle (`sglang:v0.5.20`) | EMR CPU Optimized (`eager == 0`) | Delta / Pairing | Status |
|---|---|---|---|---|
| 4-Prompt Greedy Parity + Axis-3 (`B1==B4`) | 4/4 reference | **4/4 exact char-for-char** (`B1==B4: True`) | `0` diffs (both TP=1 & TP=2) | **PASS** |
| **Route B:** Full **1,319-Q GSM8K** (`B=32`, 4 CPU shards) | **`1,174/1,319` (`89.01%`)**, `0` inv | **`1,167/1,319` (`88.48%`)**, `0` inv (`TP=2` + K2b AMX) | **`-0.53 pp`** (`both_ok=1,132`, `42` vs `35`, `90.3%` identical pred) | **PASS** |
| **Route B:** Full **198-Q GPQA-Diamond** (`B=32`, `thinking=False`) | **`96/198` (`48.49%`)**, `7` inv | **`95/198` (`47.98%`)**, `8` inv (`TP=2` + K2b AMX) | **`-0.51 pp`** (`both_ok=70`, `26` vs `25`; published `84.8%` uses `thinking=True`) | **PASS** |
