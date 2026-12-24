# Nemotron-Labs-Cascade-3-30B-A3B — Standalone CPU Kernel Performance (BF16 & INT8)

> **Direct 100%-reliable chart viewer (no GitHub raw/Camo proxy):** https://bharat-kaul.github.io/sglang-cpu-opt/nemotron-cascade3.html  
> **Model:** `nvidia/Nemotron-Labs-Cascade-3-30B-A3B` (`NemotronHForCausalLM`, 31.6B / 3B active, 52 layers: 23 Mamba-2 + 23 ReLU² MoE + 6 NoPE GQA)  
> **Targets (1 Socket):** **EMR** (`Xeon 8592+`, 64c, 8-ch DDR5-5600: `358.4 GB/s` wire / `291.3 GB/s` cold DRAM) · **GNR-AP** (`Xeon 6980P`, 128c, 12-ch MRDIMM-8800: `844.8 GB/s` wire / `630.7 GB/s` STREAM = `2.16×` EMR; `221.7 GB/s` per SNC-3 domain)  
> **Notation:** For decode, `M = B = tokens/step` (unified on **`M = 64`** peak operating point); prefill-only ops are explicitly marked **`Prefill (T = 1024)`**.  
> **Companion Page:** [End-to-End Wall-Time & Accuracy Journey](nemotron-cascade3-e2e-wall-time.md)

---

## Section 1 — Native BF16 (Default, FP32 Mamba-2 SSM State)

### 1A. Kernel Roofline Efficiency Across `M = 1..64` (Line Graph, EMR)

![Section 1 (BF16) — Kernel Roofline Efficiency Across M = 1..64 (EMR)](https://bharat-kaul.github.io/sglang-cpu-opt/images/aa958a8f18ede5dd89313ffa9f9a2cf029450e3c328d25f5e1b9749813ca87a2/docs/plots/nem3_bf16_eff_msweep_v2.png)

> [Open chart directly on Pages](https://bharat-kaul.github.io/sglang-cpu-opt/images/aa958a8f18ede5dd89313ffa9f9a2cf029450e3c328d25f5e1b9749813ca87a2/docs/plots/nem3_bf16_eff_msweep_v2.png)

### 1B. Unified Peak Operating Point (`M = 64` Decode / `T = 1024` Prefill): EMR vs. GNR-AP

![Section 1 (BF16) — Unified Peak Point (M=64 Decode / T=1024 Prefill): EMR vs. GNR-AP](https://bharat-kaul.github.io/sglang-cpu-opt/images/e24e677d44ab2d4ad2ab9cddc3903a20fe153765ec15e11e6cb72e4ba42fa61b/docs/plots/nem3_bf16_best_emr_gnr_v2.png)

> [Open chart directly on Pages](https://bharat-kaul.github.io/sglang-cpu-opt/images/e24e677d44ab2d4ad2ab9cddc3903a20fe153765ec15e11e6cb72e4ba42fa61b/docs/plots/nem3_bf16_best_emr_gnr_v2.png)

### 1C. Per-Kernel EMR vs. GNR-AP Gap & Mitigation Summary (BF16)

| Kernel | EMR Peak (`291.3 GB/s` DRAM) | GNR-AP Peak (`630.7 GB/s` STREAM) | Why Gap Exists & Mitigation (EMR vs. GNR-AP) |
|---|---|---|---|
| **K1** `relu2_fused_moe` (`M=64`, DRAM) | `8.93 ms` (**`266 GB/s`**, `91%`) | **`4.09 ms` (`591 GB/s`, `94%`, `2.2×` EMR)** | **At ceiling on both** (`98%` of local `222 GB/s` on 1 SNC-3 domain `42c`). Only way faster: INT8 `W8A16` (Section 2). |
| **K2b** `mamba2_chunk_scan` AMX (`Prefill T=1024`) | `1.67 ms` (`3,208 GF/s`, `83%` FP32) | `11.75 ms` @ `B=4` (`1,827 GF/s`, `24%` 128c FP32) | GNR-AP is faster in wall-time (`11.75` vs `12.65 ms`), lower % due to `2×` 128c denominator + per-chunk VNNI2 transpose; mitigate via SIMD-transposed VNNI2 pack. |
| **K3** `selective_state_update` (`M=64`, FP32) | `0.39 ms` (`684 GB/s`, L3 `100%`) | `0.64 ms` (`421 GB/s`, `67%`) | GNR 128t run crossed 3 SNC-3 domains (domain-0 first-touch remote traffic). **Mitigation:** pin 1 replica per SNC-3 domain (`42c, --membind=0` → `328 GB/s` = `100%` local domain!). |
| **K4** `mamba2_gated_rmsnorm` (`Prefill T=1024`) | `72.8 µs` (`346 GB/s`, L3 `100%`) | **`67.9 µs` (`371 GB/s`, `59%`)** | GNR is **faster** in µs; lower % is purely GNR's `2.16×` higher BW denominator + 128c cross-SNC barrier. Mitigated by SNC-3-local `42c` pinning. |
| **Donor** `weight_packed_linear` (`M=64`) | `0.178 ms` (`321 GB/s`, L3 `100%`) | `0.158 ms` @ `M=32` (`592 GB/s` @ `M=1`, `94%`) | **At ceiling on both** (`49.5 TF/s` AMX @ `T=1024`). |
| **`causal_conv1d_fwd`** (`Prefill T=1024`) | `101.5 µs` (`248 GB/s`, `85%`, donor) | `104.7 µs` (`240 GB/s`, `38%`, **ours `1.5×` donor**) | On GNR, our AVX-512 kernel beats `sgl_kernel` by `1.5×`; lower % vs. `631 GB/s` is `25 MB` working-set dispatch + 3-SNC barrier. |

- **Optimizations Applied (BF16, [nem3_cpu_kernels.cpp](../plugin/kernels/nemotron_cascade3/nem3_cpu_kernels.cpp)):** One-time VNNI2 packing (`[E, N/32, K/2, 32, 2]`), single-region OpenMP K1 fusing gather + `w1` + AVX-512 `relu2` + `w2` + reduce with adaptive AVX-512-BF16 `tinygemm` (`m_size≤4`) vs. AMX `brgemm` (`m_size>4`) + expert-grouped persistent L1 scratch (`+39%` at `32t`); K2b BF16 AMX `brgemm` + FP32 state + AVX-512 Cephes `exp` (`5.5×` vs. FP32 SGEMM); single-pass AVX-512 K3 (`28–59×`) & stack-buffered K4 (`31–34×`).

---

## Section 2 — Opt-In INT8 (`W8A16` Routed MoE, `NEM3_CPU_MOE_W8A16=1`)

Quantizes only the 23 routed `relu2` MoE layers (`93%` of model weights: `58.75 → 29.38 GB`) via calibration-free per-channel symmetric INT8 while keeping Mamba-2 (FP32 state), GQA attention, norms, and router in native BF16/FP32. (`W8A16` passed 200-Q GSM8K on H200 at `87.50%`, `-1.00 pp`, `0` invalid; `W8A8` was rejected at `78.0%` due to `relu2` activation outliers.)

![Section 2 (INT8 W8A16 MoE) — K1 Latency & Speedup vs. BF16 (M = 1..64)](https://bharat-kaul.github.io/sglang-cpu-opt/images/8dd0ae2dbdc725073d6eafdc1a5de375629a2db6a8ebba48a7ba305e46aaaebe/docs/plots/nem3_int8_w8a16_emr_gnr_v1.png)

> [Open chart directly on Pages](https://bharat-kaul.github.io/sglang-cpu-opt/images/8dd0ae2dbdc725073d6eafdc1a5de375629a2db6a8ebba48a7ba305e46aaaebe/docs/plots/nem3_int8_w8a16_emr_gnr_v1.png)

| Platform (`K1-W8A16` vs. `K1-BF16`) | `M = 1` | `M = 4` | `M = 16` | `M = 32` | `M = 64` | Parity (`cos` vs BF16) |
|---|---:|---:|---:|---:|---:|---:|
| **EMR 64c** (`job 442217`) | `0.22 ms` (`1.05×`) | `0.92 ms` (**`1.85×`**) | `2.70 ms` (**`1.71×`**) | `4.42 ms` (**`1.74×`**) | `5.62 ms` (**`1.62×`**) | `0.999913` |
| **GNR-AP 128c Interleaved** (`job 442218`) | **`0.16 ms` (`1.77×`)** | **`0.50 ms` (`2.44×`)** | `1.59 ms` (`1.30×`) | `2.90 ms` (`1.15×`) | `3.68 ms` (`1.11×`) | `0.999913` |

- **Gap & Mitigation (`W8A16`):** On EMR (`291 GB/s`), `W8A16` delivers **`1.62–1.85×`** across `M=4..64` (`931.3 tok/s` E2E `TP=2` decode = **`1.67×`** vs. BF16!). On GNR-AP (`631 GB/s`), `W8A16` wins **`1.77–2.44×`** at low batch (`M=1..4`) and tapers to `1.11–1.30×` at `M=16..64` because in-register `int8 → fp32 → bf16` dequant becomes instruction-bound against GNR's `2.16×` faster MRDIMM-8800; mitigating that on GNR requires native AMX-INT8 `TDPBSSD` (blocked by `relu2` activation outliers unless smoothquant/group-scale is applied).
