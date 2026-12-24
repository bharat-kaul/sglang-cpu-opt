# Nemotron-Labs-Cascade-3-30B-A3B — End-to-End CPU Wall-Time & Accuracy (EMR & GNR-AP)

> **Direct 100%-reliable chart viewer (no GitHub raw/Camo proxy):** https://bharat-kaul.github.io/sglang-cpu-opt/nemotron-cascade3.html  
> **Model & Precision:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (`NemotronHForCausalLM`, 63.16 GB **Native BF16** + opt-in **INT8 `W8A16`** MoE, FP32 Mamba-2 SSM state, 52 layers: 23 Mamba-2 + 23 ReLU² MoE + 6 NoPE GQA; zero `sglang/` fork, `eager == 0`)  
> **Companion Page:** [Standalone Kernel Performance (BF16 & INT8)](nemotron-cascade3-kernel-performance.md) · **Launcher:** [nem3_cpu_preset.sh](../plugin/intel_cpu_models/nem3_cpu_preset.sh)

---

## 1. End-to-End Measured vs. Roofline: EMR vs. GNR-AP (`S ≈ 1024, G = 64`)

![Nemotron-Labs-Cascade-3-30B-A3B — End-to-End Throughput: EMR vs. GNR-AP](https://bharat-kaul.github.io/sglang-cpu-opt/images/97b4b60f1abcc09e6176a59bc316c1557cc1edf026de9bdfb00954e23181f0f2/docs/plots/nem3_e2e_emr_vs_gnr_v4.png)

> [Open chart directly on Pages](https://bharat-kaul.github.io/sglang-cpu-opt/images/97b4b60f1abcc09e6176a59bc316c1557cc1edf026de9bdfb00954e23181f0f2/docs/plots/nem3_e2e_emr_vs_gnr_v4.png)

| Platform & Config (`S ≈ 1024, G = 64`, `eager == 0`, `4/4` H200 parity) | Prefill `B=32/rep` | Decode `B=32/rep` (TPOT) | Decode `B=1` (TPOT) | Artifact |
|---|---:|---:|---:|---|
| **EMR BF16 · `TP=1`** (1 socket, 32c, 2-node mean) | `1,745 tok/s` (`98%` roof) | `383.5 tok/s` (`83.9 ms`) | `21.6 tok/s` (`46.2 ms`) | [441211](../plugin/validate/nemotron_cascade3/results/cpu_bringup_441211.json), [441235](../plugin/validate/nemotron_cascade3/results/cpu_e2e_tp1_rep2_441235.json) |
| **EMR BF16 · `TP=2`** (2 sockets, 64c, K2b AMX, 2-node mean) | `3,013 tok/s` (`84%` roof) | `558.1 tok/s` (`57.6 ms`) | `28.4 tok/s` (`35.2 ms`) | [441242](../plugin/validate/nemotron_cascade3/results/cpu_e2e_tp2_amx_441242.json), [441276](../plugin/validate/nemotron_cascade3/results/cpu_e2e_final_tp2_441276.json) |
| **EMR Opt-In `W8A16` · `TP=2`** (2 sockets, 64c, `29.4 GB` MoE) | `2,624 tok/s` | **`931.3 tok/s`** (`34.4 ms`, **`1.67×`** BF16) | **`30.5 tok/s`** (`32.8 ms`) | [441364](../plugin/validate/nemotron_cascade3/results/cpu_e2e_w8a16_tp2_441364.json) |
| **GNR-AP BF16 · `1-SNC3`** (`1/6th` node, 40c, `--membind=0`) | `1,756 tok/s` | `358.9 tok/s` (`89.2 ms`) | `20.5 tok/s` (`48.7 ms`) | [442200](../plugin/validate/nemotron_cascade3/results/gnr_e2e_snc1_tp1_442200.json) |
| **GNR-AP BF16 · `2×DP`** (2 sockets, 240c interleaved) | `3,190 tok/s` | `833.5 tok/s` (`77 ms`, **`1.49×`** EMR TP2) | `19.4 tok/s`/rep | [442218](../plugin/validate/nemotron_cascade3/results/gnr_e2e_dp2_rank0_442218.json) |
| **GNR-AP BF16 · `6× SNC-3 DP`** (full node, 6×40c=240c, 24 MRDIMM ch) | **`10,290 tok/s`** (**`3.42×`** EMR TP2) | **`2,121.6 tok/s`** (`90.5 ms`, **`3.80×`** EMR TP2) | — | [442220](../plugin/validate/nemotron_cascade3/results/gnr_e2e_dp6_snc0_442220.json) |

---

## 2. Gap Attribution & Recommendations

- **Why GNR-AP `6× SNC-3 DP` (`2,122 tok/s`) beats `2×DP` (`833 tok/s`) by `2.55×`:** Each of GNR-AP's 6 SNC-3 chiplets has `256 GB` local RAM and `210–222 GB/s` local MRDIMM-8800 BW, easily fitting the `63.2 GB` BF16 model (`>170 GB` headroom/domain). Pinning 1 replica strictly inside each SNC-3 domain (`40c, --membind=0..5`) eliminates all cross-chiplet OMP barriers and delivers near-linear `5.91×` scaling (`358.9 → 2,121.6 tok/s`).
- **Single-stream latency (`B=1` decode `21.6 → 30.5 tok/s`):** Dispatch/barrier-bound across 52 layers (115+ OMP fork-join barriers/token). **Recommendation:** fuse Mamba-2 `in_proj → conv1d_update → selective_state_update → gated_rmsnorm → out_proj` into one cooperative C++ OpenMP region per layer.

---

## 3. Accuracy Sign-Off (Identical Checkpoint vs. `1× H200` `sglang:v0.5.20`)

| Benchmark | 1× H200 GPU Oracle | EMR CPU Optimized (`TP=2`, `eager == 0`) | Delta & McNemar Pairing | Status |
|---|---|---|---|---|
| 4-Prompt Greedy + Axis-3 (`B1==B4`) | 4/4 reference | **4/4 exact char-for-char** (EMR & GNR-AP) | `0` diffs | **PASS** |
| **Route B:** Full **1,319-Q GSM8K** (`B=32`, BF16) | **`1,174/1,319` (`89.01%`)**, `0` inv | **`1,167/1,319` (`88.48%`)**, `0` inv | `-0.53 pp` (`42` vs `35`, `p = 0.49`) | **PASS** |
| **Route B:** Full **198-Q GPQA** (`thinking=False`, BF16) | **`96/198` (`48.49%`)**, `7` inv | **`95/198` (`47.98%`)**, `8` inv | `-0.51 pp` (`26` vs `25`, `p = 1.00`) | **PASS** |
| **Route A:** Full **198-Q GPQA** (`thinking=True, 16K`, greedy) | **`137/192` (`71.35%`)** | **`145/198` (`73.23%`)** (`139/192 = 72.40%`) | `+1.04 pp` (CPU ≥ GPU) | **PASS** |
| **Route A:** Full **198-Q GPQA** (`thinking=True, 32K, T=1.0, p=0.95`) | **`148/198` (`74.75%`)**, `0` inv (`34` >32K) | **`145/198` (`73.23%`)**, `0` inv (`35` >32K) | `-1.52 pp` (`20` vs `17`, **`p = 0.74`**) | **PASS** |
| **Opt-In `W8A16` INT8 MoE** (200-Q GSM8K screen) | `177/200` (`88.50%`) BF16 | `175/200` (`87.50%`) `W8A16` (`W8A8`: `78.0%` REJECT) | `-1.00 pp`, `0` inv | **PASS** |
