# Nemotron-Labs-Cascade-3-30B-A3B (BF16) — End-to-End CPU Wall-Time & Accuracy Journey

> **Model & Precision:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (`NemotronHForCausalLM`, 63.16 GB **Native BF16 weights & activations**, FP32 Mamba-2 SSM state & router, 52 layers: 23 Mamba-2 + 23 ReLU² MoE + 6 NoPE GQA)  
> **Target:** Intel Xeon Platinum 8592+ (`emr --constraint=ddr5600`, `TP=1` 1-socket 32c & `TP=2` dual-socket 64c, no fork of `sglang/`)  
> **Operating Point:** `S = 1024`, `B = 32` (throughput headline) + `B = 1` (latency floor), `G = 64–128`  
> **Companion Page:** [Standalone Kernel Performance Journey](nemotron-cascade3-kernel-performance.md) · **Launcher:** [nem3_cpu_preset.sh](../plugin/intel_cpu_models/nem3_cpu_preset.sh)

---

## 1. Calculated Roofline vs. Measured End-to-End (EMR `ddr5600`)

![Nemotron-Labs-Cascade-3-30B-A3B (BF16) E2E measured vs. calculated roofline on EMR DDR5600](https://bharat-kaul.github.io/sglang-cpu-opt/images/99d1288084061c3a3d38fbee4036c202db50cf838327766d806fc461edab2ea1/docs/plots/nem3_e2e_emr_v3.png)

> Direct chart link (Pages): https://bharat-kaul.github.io/sglang-cpu-opt/images/99d1288084061c3a3d38fbee4036c202db50cf838327766d806fc461edab2ea1/docs/plots/nem3_e2e_emr_v3.png

| Config (`S ≈ 1024, G = 64`, `eager == 0`, 2-node mean) | Calculated Wire Roofline (`358.4 GB/s`/sock) | Measured E2E | % of Roofline | Raw Artifact |
|---|---:|---:|---:|---|
| **TP=1** (1 socket, 32c) · **Prefill `B=1` / `B=32`** | `1,789 / 1,789 tok/s` | **`1,142 / 1,745 tok/s`** | **`64% / 98%`** | [441211](../plugin/validate/nemotron_cascade3/results/cpu_bringup_441211.json), [441235](../plugin/validate/nemotron_cascade3/results/cpu_e2e_tp1_rep2_441235.json) |
| **TP=1** (1 socket, 32c) · **Decode `B=1` (TPOT)** | `54.5 tok/s` (`18.3 ms`) | **`21.6 tok/s`** (`46.2 ms`) | **`40%`** | [441211](../plugin/validate/nemotron_cascade3/results/cpu_bringup_441211.json), [441235](../plugin/validate/nemotron_cascade3/results/cpu_e2e_tp1_rep2_441235.json) |
| **TP=1** (1 socket, 32c) · **Decode `B=32` Agg. (TPOT)** | `215.6 tok/s`* (`148.4 ms`) | **`383.5 tok/s`** (`83.9 ms`) | **`>100%*`** | [441211](../plugin/validate/nemotron_cascade3/results/cpu_bringup_441211.json), [441235](../plugin/validate/nemotron_cascade3/results/cpu_e2e_tp1_rep2_441235.json) |
| **TP=2** (2 sockets, 64c, **K2b AMX**) · **Prefill `B=1` / `B=32`** | `3,579 / 3,579 tok/s` | **`2,045 / 3,013 tok/s`** | **`57% / 84%`** | [441242](../plugin/validate/nemotron_cascade3/results/cpu_e2e_tp2_amx_441242.json), [441276](../plugin/validate/nemotron_cascade3/results/cpu_e2e_final_tp2_441276.json) |
| **TP=2** (2 sockets, 64c, **K2b AMX**) · **Decode `B=1` (TPOT)** | `109.0 tok/s` (`9.2 ms`) | **`28.4 tok/s`** (`35.2 ms`) | **`26%`** | [441242](../plugin/validate/nemotron_cascade3/results/cpu_e2e_tp2_amx_441242.json), [441276](../plugin/validate/nemotron_cascade3/results/cpu_e2e_final_tp2_441276.json) |
| **EMR TP=2** (2 sockets, 64c, **K2b AMX**) · **Decode `B=32` Agg. (TPOT)** | `431.2 tok/s`* (`74.2 ms`) | **`558.1 tok/s`** (`57.6 ms`) | **`>100%*`** | [441242](../plugin/validate/nemotron_cascade3/results/cpu_e2e_tp2_amx_441242.json), [441276](../plugin/validate/nemotron_cascade3/results/cpu_e2e_final_tp2_441276.json) |
| **GNR-AP 1-SNC3** (`1/6th` node, 40c, `TP=1`) · **Prefill `B=1` / `B=32`** | — | **`1,197 / 1,756 tok/s`** | `4/4` H200 parity | [442200](../plugin/validate/nemotron_cascade3/results/gnr_e2e_snc1_tp1_442200.json) |
| **GNR-AP 1-SNC3** (`1/6th` node, 40c, `TP=1`) · **Decode `B=1` / `B=32`** | `210 GB/s` STREAM/SNC | **`20.5 / 358.9 tok/s`** (`48.7 / 89.2 ms`) | `>100%*` | [442200](../plugin/validate/nemotron_cascade3/results/gnr_e2e_snc1_tp1_442200.json) |
| **GNR-AP 1-Socket** (64c, `TP=1`) · **Prefill / Decode `B=32`** | `630.7 GB/s` STREAM/sock | **`1,731 / 407.6 tok/s`** (`78.5 ms`) | `4/4` H200 parity | [442198](../plugin/validate/nemotron_cascade3/results/gnr_e2e_tp1_442198.json) |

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
| **Route B:** Full **1,319-Q GSM8K** (`B=32`, 4 CPU shards) | **`1,174/1,319` (`89.01%`)**, `0` inv | **`1,167/1,319` (`88.48%`)**, `0` inv (`TP=2` + K2b AMX) | **`-0.53 pp`** (`both_ok=1,132`, `42` vs `35`, `p=0.49`) | **PASS** |
| **Route B:** Full **198-Q GPQA-Diamond** (`B=32`, `thinking=False`) | **`96/198` (`48.49%`)**, `7` inv | **`95/198` (`47.98%`)**, `8` inv (`TP=2` + K2b AMX) | **`-0.51 pp`** (`both_ok=70`, `26` vs `25`, `p=1.00`) | **PASS** |
| **Route A:** **198-Q GPQA-Diamond** (`thinking=True`, `16k` cap, greedy) | **`137/192` (`71.35%`)** *(0..192)*, `2` inv | **`145/198` (`73.23%`)** (`139/192 = 72.40%`), `2` inv | **`+1.04 pp` CPU ≥ GPU** (`73/198` hit `16k` `<think>` cap) | **PASS** |
| **Route A:** **198-Q GPQA-Diamond** (`thinking=True`, `32k` cap, `T=1.0, p=0.95`) | **`148/198` (`74.75%`)**, `0` inv (`34` >32k) | **`145/198` (`73.23%`)**, `0` inv (`35` >32k) | **`-1.52 pp` (`20` vs `17`, McNemar `p=0.74`)** *(identical GPU↔CPU distribution; `~35` Qs >32k vs. `84.8%` card)* | **PASS** |

---

## 4. Opt-In Reduced-Precision Variant: `W8A16` INT8 Routed MoE (`NEM3_CPU_MOE_W8A16=1`)

Quantizing only the 23 routed `relu2` MoE layers (`93%` of weights: `58.75 → 29.38 GB`) via calibration-free per-channel symmetric INT8 while keeping Mamba-2 (FP32 state), GQA attention, norms, and router in native BF16/FP32:

- **Accuracy Screen (`1× H200`, 200-Q GSM8K):** `W8A16` **`175/200` (`87.50%`, `-1.00 pp`, `0` inv)** vs. BF16 `177/200` (**PASS**); `W8A8` scored `156/200` (`78.00%`, **REJECT** — `relu2` activation outliers).
- **Standalone `K1-W8A16` (`job 441357`, EMR NUMA 0 / 64c):** `1.46×` @ `M=1` (`0.288 ms`), `1.74×` @ `M=16` (`3.16 ms`), `1.64×` @ `M=32` (`4.31 ms`, `217.5 GB/s`, `cos = 0.999913`).
- **E2E `TP=2` EMR `ddr5600` ([cpu_e2e_w8a16_tp2_441364.json](../plugin/validate/nemotron_cascade3/results/cpu_e2e_w8a16_tp2_441364.json)):**
  - **`B=32` Decode:** **`931.3 tok/s` aggregate** (**`34.4 ms` TPOT**, **`1.67×`** over BF16 `558.1 tok/s`)!
  - **`B=1` Single-Stream:** Prefill **`2,103.4 tok/s`** (`0.487 s`), Decode **`30.5 tok/s`** (`32.8 ms` TPOT); `B=32` Prefill `2,624.3 tok/s`; Axis-3 `B1==B4: True`.
