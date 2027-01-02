# sglang-cpu-opt — Automated Day-0 CPU Model Enablement for SGLang

**North Star:** An agentic AI-systems performance-engineering workflow (parameterized **spine-and-leaf** playbooks + 32 skills) that takes a newly released LLM and delivers **accurate, roofline-validated Intel Xeon (AVX-512 / AMX) inference in SGLang as an external plugin — zero `sglang/` fork**.

**Two theses, one workflow:**
- **Thesis 1 — Reuse existing kernels:** When every op in a new model is covered by existing Xeon AMX kernels, the workflow autonomously wires, parity-checks, and roofline-certifies it via the plugin (proven on OLMo-2-7B and OLMoE-1B-7B).
- **Thesis 2 — Author new kernels:** When a genuinely new architecture introduces novel ops with no CPU kernel, the coverage gate routes only those gaps to our kernel-authoring loop to build, validate, and integrate native C++/AVX-512/AMX kernels toward the hardware roofline (proven on DeepSeek-V4-Flash, GLM-5.3-Flash, and Nemotron-Cascade-3).

> **Playbooks & Summary:** 📘 [Methodology Playbook (Spine)](docs/methodology-playbook.md) · 📗 [Kernel-Optimization Playbook (Leaf)](docs/standalone-kernel-optimization-playbook.md) · 📄 [One-Page Thesis Summary](THESIS_SUMMARY.md) · 📊 [Direct Pages Chart Gallery](https://bharat-kaul.github.io/sglang-cpu-opt/)

![Staged agentic workflow for Day-0 CPU model enablement: 32 skills mapped from HW characterization through roofline, kernel reuse and authoring, validation and certification](docs/agentic-workflow-slide.png)

---

## Enabled Models (Thesis 2 — Novel-Kernel Authoring, `eager == 0`)

### 1 · DeepSeek-V4-Flash *(284B / 13B active · 43L MLA + DSA + MHC · Native MXFP4 / FP8)*
1. **Accuracy delivered:** Full matched **1,311-Q GSM8K = `95.65%` (`1,254/1,311`, `0` invalid)** on the final `stage12_m12` build (`+0.68 pp` vs. matched `TP=4` GPU oracle `94.97%`, `1,245/1,311`).
2. **End-to-End performance:** **EMR** `stage12_m12` (1-sock 32c) **`214.6 tok/s` prefill / `46.4 tok/s` decode** at `B=32` (`51.9` @ `B=32` & **`73.0 tok/s`** @ `B=64` on `TP=2`); **GNR-AP 6-SNC `DP6-Attn + EP6-MoE`** (24 DDR5 ch, POSIX `/dev/shm`) delivers **`863.7 tok/s` prefill (`431.8/sock`, `2.32×` EMR) / `295.1 tok/s` decode (`147.5/sock`, `2.77×` EMR, `82%` optimistic roof)** at `B=32/SNC` (**`145.6 tok/s`**, `2.00×` EMR at equal `B≈64`), backed by **all 7/7 standalone production kernels at `2.00–7.91×` EMR** (`3×` SNC-local).
3. **Deep-dive pages:** 🧩 [Standalone Kernels](docs/kernel-pilot-performance.md) · ⏱️ [End-to-End Wall-Time & Accuracy](docs/e2e-wall-time.md) · 📊 [Direct Pages Viewer](https://bharat-kaul.github.io/sglang-cpu-opt/dsv4.html) · 📦 [Upstream PR-Handoff](docs/dsv4-pr-handoff.md)

### 2 · GLM-5.3-Flash *(45L: 34 KDA + 11 MLA · 288 Experts · BF16 & Opt-In `W8A8` AMX-INT8)*
1. **Accuracy delivered:** Full **1,319-Q GSM8K = `95.07%` (`1,254/1,319`)** on final D10 FP8 (`0.00 pp` vs. H200 GPU `95.07%`) and **`95.45%` (`1,259/1,319`, `+0.38 pp`)** on opt-in **Group-128 `W8A8` AMX-INT8**.
2. **End-to-End performance:** **EMR** `TP=2` delivers **`3.78 / 12.25 / 34.42 tok/s`** (`B=1/8/64`, FP8), **`34.24 tok/s`** @ `B=64` (lossless BF16), and **`52.45 tok/s`** @ `B=64` (`W8A8` INT8, **`1.52×`** FP8/BF16); **GNR-AP** reaches **`4.58 tok/s`** @ `B=1` (`218.5 ms`, `TP=4` INT8, `14.4×` D0), **`17.58 tok/s`** @ `B=8` (`EP6` INT8), and **`66.23 tok/s`** @ `B=64` (lossless BF16 `DP6+EP6`, **`1.93×`** EMR BF16), backed by **standalone MoE & KDA kernels at `92–100%` roofline (`2.39–2.44×` GNR-AP over EMR on `3×40c` SNC-3)**.
3. **Deep-dive pages:** 🧩 [Standalone Kernels](docs/glm5-kernel-performance-journey.md) · ⏱️ [End-to-End Wall-Time & Accuracy](docs/glm5-end-to-end-performance.md) · 📊 [Direct Pages Viewer](https://bharat-kaul.github.io/sglang-cpu-opt/glm5.html)

### 3 · Nemotron-Labs-Cascade-3-30B-A3B *(31.6B / 3B active · 52L: 23 Mamba-2 + 23 ReLU² MoE + 6 NoPE GQA · BF16 & Opt-In `W8A16`)*
1. **Accuracy delivered:** 4/4 exact H200 greedy parity + Axis-3 batch invariance; full **1,319-Q GSM8K = `88.48%` vs. H200 `89.01%`** (`p=0.49`, `0` invalid); full **198-Q 32K thinking GPQA-Diamond = `73.23%` vs. H200 `74.75%`** (`p=0.74`, `0` invalid); opt-in `W8A16` MoE `87.50%` on 200-Q GSM8K (`-1.00 pp`).
2. **End-to-End performance (`S≈1024, B=32/rep`):** **EMR** `TP=2` delivers **`3,013 tok/s` prefill / `558.1 tok/s` decode** (BF16) and **`931.3 tok/s` decode** (opt-in `W8A16`, **`1.67×`** BF16); **GNR-AP `6× SNC-3 DP`** (240c / 24 MRDIMM ch; K3 SSM update hits `100%` roofline at `0.352 ms` via parallel first-touch / `3×` linear SNC-3 scaling) delivers **`10,290 tok/s` prefill / `2,121.6 tok/s` decode** (**`3.80×`** EMR `TP=2`).
3. **Deep-dive pages:** 🧩 [Standalone Kernels](docs/nemotron-cascade3-kernel-performance.md) · ⏱️ [End-to-End Wall-Time & Accuracy](docs/nemotron-cascade3-e2e-wall-time.md) · 📊 [Direct Pages Viewer](https://bharat-kaul.github.io/sglang-cpu-opt/nemotron-cascade3.html)

---

## Enabled Models (Thesis 1 — Reuse Existing AMX Kernels, 1-Socket GNR `TP=1, B=8`)

| Model | Precision | Accuracy (vs. HF / GSM8K) | Prefill / Decode (`tok/s`) | Proof |
|---|---|---|---|---|
| **OLMo-2-7B** (dense) | BF16 / INT8 | parity `1.0` · GSM8K `0.60 / 0.61` | `1,321 / 91` (BF16) · `2,013 / 135` (INT8) | [report](plugin/validate/results/olmo2_7b_bf16_roofline.md) · [certificates](plugin/certificates) |
| **OLMoE-1B-7B** (MoE) | BF16 | parity `1.0` · GSM8K `0.19` *(1B base)* | `7,629 / 251` | [certificates](plugin/certificates) |

---

## Repository Map

- **`.agents/`** — Agentic workflow definitions (`agents/`) and 32 grouped optimization/enablement skills ([`.agents/skills/README.md`](.agents/skills/README.md)).
- **`docs/`** — Spine & leaf playbooks, succinct per-model kernel & E2E pages, and [`docs/archive/`](docs/archive) (full historical logs, including the [previous verbose README](docs/archive/verbose-pre-template/README.md)).
- **`plugin/`** — No-fork SGLang CPU model plugins (`intel_cpu_models/`), native C++/AVX-512/AMX kernels (`kernels/`), validators/evaluators (`validate/`), and enablement certificates (`certificates/`).
- **`tools/`** — Hardware characterization and cold-DRAM microbenchmark probes (`uarch_perf_probe/`).
