# sglang-cpu-opt — Automated CPU Model Enablement for SGLang

**North Star:** Deliver an AI Systems Performance Engineering Agentic Workflow along with skill files to automate day-0 support for new AI inference models with accuracy and performance.

**How:** An **agentic workflow** (parameterized skill files + agents) that takes a newly
released model and enables **performant, accurate CPU inference** in SGLang on Intel
Xeon (AMX) — as an Intel-maintained **plugin, no fork** — by reusing existing
hand-optimized kernels or creating new kernels (having distilled knowhow into skill files) and proving both correctness and performance.

## TL;DR — status at a glance
A reusable **spine-and-leaf playbook** (a phase-gated methodology **spine** + per-technique optimization **leaf** skills) drives every enablement. Two proven paths:
- **Thesis 1 — reuse known kernels:** OLMo-2-7B (BF16 + auto-INT8) and OLMoE enabled; **accuracy parity 1.0**; peer-relative within donor-kernel efficiency (eff_rel 0.94–1.26). → [details](#thesis-1--throughput-all-known-kernels--proven)
- **Thesis 2 — author new kernels:** **DeepSeek-V4-Flash** — novel DSA + MHC kernels authored & validated; **full matched GSM8K evaluation: CPU 1246/1311 (95.04%), GPU 1245/1311 (94.97%)**, with zero invalid answers. No aggregate CPU deficit in this run; not a claim of numerical equivalence or statistically significant superiority. **Baseline→optimized 2.19× prefill / 1.59× decode** remains a separate performance measurement. → [accuracy result and reproduction](docs/dev/DSv4-accuracy-closure.md)
- **Second architecture — GLM-5.3-Flash:** native/fused kernels + socket-local TP2 deliver **9.81× B1 / 17.89× B8 decode speedups** on EMR (D0 → D10 consolidated `eager==0` plugin package, three-node replicated final timings; B8 baseline: one process). Full-set GSM8K on the **exact final D10 build** scored **1254/1319 (95.07%) vs. GPU 1254/1319 (95.07%)** (0.00 pp delta, `3.018 tok/s` mean, `10.03` EMR node-h, **10.58× lower cost**). → [executive summary and deep dives](#2--glm-53-flash--kernel-gains-translated-into-full-model-speedups)
- **Third architecture — Nemotron-Labs-Cascade-3-30B-A3B (Hybrid Mamba-2 + ReLU² MoE + NoPE GQA):** consolidated no-fork C++/AVX-512/AMX plugin (`eager==0`); **EMR `TP=2` delivers `3,013 / 558 tok/s` (BF16) and `931 tok/s` decode (opt-in `W8A16`)**; **GNR-AP `6× SNC-3 DP` delivers `10,290 tok/s` prefill / `2,122 tok/s` decode (BF16, `3.8×` EMR `TP=2`)**. Full 1,319-Q GSM8K **88.48% vs. H200 89.01%** (`p=0.49`) and 198-Q 32K thinking GPQA-Diamond **73.23% vs. H200 74.75%** (`p=0.74`). → [summary & deep dives](#3--nemotron-labs-cascade-3-30b-a3b--hybrid-mamba-2--relu²-moe-bf16--w8a16)
- **Dig deeper:** 📘 [methodology playbook](docs/methodology-playbook.md) · 📗 [kernel-optimization playbook](docs/standalone-kernel-optimization-playbook.md)
  - **DSv4-Flash:** 🧩 [Kernels](docs/kernel-pilot-performance.md) · ⏱️ [E2E](docs/e2e-wall-time.md) · 📊 [Pages viewer](https://bharat-kaul.github.io/sglang-cpu-opt/dsv4.html)
  - **GLM-5.3-Flash:** 🧩 [Kernels](docs/glm5-kernel-performance-journey.md) · ⏱️ [E2E](docs/glm5-end-to-end-performance.md) · 📊 [Pages viewer](https://bharat-kaul.github.io/sglang-cpu-opt/glm5.html)
  - **Nemotron-Cascade-3:** 🧩 [Kernels](docs/nemotron-cascade3-kernel-performance.md) · ⏱️ [E2E](docs/nemotron-cascade3-e2e-wall-time.md) · 📊 [Pages viewer](https://bharat-kaul.github.io/sglang-cpu-opt/nemotron-cascade3.html)

> **Start here:** [THESIS_SUMMARY.md](THESIS_SUMMARY.md) — the one-page summary.
>
> **Correctness & hygiene, up front:** every enablement clears a fixed gate set *before* any number is published — (1) **dtype hygiene** — each weight family's stored dtype is audited and mapped to a supported compute dtype (low-bit **moved**, bf16 **computed**), and every `stored ≠ compute` dequant bridge is **parity-checked, not assumed**; (2) **coverage-gate** — no novel op is silently dense-approximated; (3) **accuracy oracle** — per-op kernel parity → real-prompt coherence → per-layer parity → task accuracy; (4) **reference oracle (Thesis 2, wherever a GPU + the model are available)** — a GPU reference forward captures per-(layer,op) tensors/logits so CPU bring-up is diffed against ground truth; the first divergent layer localizes integration bugs that per-op checks can't; (5) **honest roofline** — target vs measured at one labeled machine config. Unproven numbers are labeled UNVALIDATED, never implied.
>
> **Bird's-eye view of the agentic workflow & skills** — the staged, measure-first methodology behind the North Star (HW characterization → analysis → roofline → coverage → reuse/author → validate → certify), with all **32 skills** mapped to each stage.

![Staged agentic workflow for Day-0 CPU model enablement: 32 skills mapped from HW characterization through roofline, kernel reuse and authoring, validation and certification](https://bharat-kaul.github.io/sglang-cpu-opt/images/49d6a36061ab34f1bc6865f0c0f40b8d47b8f330061b982454c77e52300328ff/docs/agentic-workflow-slide.png)

[Open workflow image directly](https://bharat-kaul.github.io/sglang-cpu-opt/images/49d6a36061ab34f1bc6865f0c0f40b8d47b8f330061b982454c77e52300328ff/docs/agentic-workflow-slide.png) if the embed is blank.

> Interactive version: [docs/agentic-workflow-slide.html](docs/agentic-workflow-slide.html) (open in a browser).

## Two theses, one plugin

Two enablement paths through the same agentic workflow: **Thesis 1** reuses existing AMX kernels
(wiring + validation only); **Thesis 2** authors the missing kernels for a genuinely new architecture.

### Thesis 1 — throughput, all-known-kernels — PROVEN
Results on Intel Xeon 6980P / Granite Rapids, **single socket**:

> **Machine config is matched:** roofline **and** measured below are BOTH **single socket**
> (TP=1, 128c NUMA 0-2, batch 8). We always compare roofline vs measured at the *same* config
> (never single-socket roofline against dual-socket measured).

| Model | Precision | Accuracy (vs HF) | gsm8k | Throughput prefill / decode (tok/s) | Roofline vs measured (1-socket) |
|-------|-----------|------------------|-------|-------------------------------------|---------------------------------|
| OLMo-2-7B (dense) | BF16 | next-token parity 1.0 | 0.60 | 1321 / 91 | GEMM 60.6→18.2 TF (30% of streamed ceiling) · [report](plugin/validate/results/olmo2_7b_bf16_roofline.md) |
| OLMo-2-7B (dense) | INT8 (auto-quantized) | parity 1.0 | 0.61 | 2013 / 135 (~1.5×) | int8 ceiling ~121 TF/socket · report pending |
| OLMoE-1B-7B (MoE) | BF16 | parity 1.0 | 0.19* | 7629 / 251 | MoE decode weight-streaming bound · report pending |

*1B-active base model. Machine-checkable proof: [plugin/certificates/](plugin/certificates).

**Peer-relative performance** (OLMo-2-7B dense GEMMs vs the Llama-3-8B donor on the
identical AMX kernel): `eff_rel` 0.94–1.26 — all PASS. Both BF16 and INT8 were produced
automatically from the same donor kernels (capability inheritance).

### Thesis 2 — new-kernel leg

When the coverage-gate finds a genuinely new op, we **author the kernel**. The method is a
**spine-and-leaf playbook**: a shared **spine** every model walks — *HW characterization → decompose →
coverage-gate → roofline → reuse-or-author → validate → certify* — that calls into per-technique **leaf**
skills (parallelize, tile, vectorize/AMX, prepack/BRGEMM, quantize, fuse) whenever a kernel must be driven
toward its roofline. Two pages document it in full:

- 📘 **[Methodology playbook](docs/methodology-playbook.md)** — *the spine*: the Phase 0→3 waterfall + gate
  ladder, the per-kernel performance-gap ledger, and §5 correctness-bug localization & serving-completeness
  (boundary-capture + reference-replay, the weight-prepack audit, the three serving axes).
- 📗 **[Kernel-optimization playbook](docs/standalone-kernel-optimization-playbook.md)** — *the leaf*: the
  staged *how* for driving one kernel to its roofline (establish-achievable → parallelize → tile →
  vectorize/AMX → prepack/BRGEMM → quantize → fuse), each step gated by measurement.

#### What the playbook enforces (reusable across models)
- **Coverage-gate routing** — decompose the model, match every op to existing CPU kernels, and route
  *only* the genuinely novel ops to the author leg (here: DSA + MHC); never dense-approximate a gap.
- **Up-front precision / data-type hygiene** — census each weight family's *stored* dtype from the
  **real checkpoint** and map it to a HW-supported *compute* dtype (low-bit **moved**, bf16
  **computed**); every `stored ≠ compute` dequant bridge is **parity-checked, not assumed**.
- **Reference-first kernel authoring** — write each novel kernel against an in-tree numeric oracle and
  gate on parity *before* it enters the serving path. No unverified kernel ships.
- **Autonomous debugging loop (skill-driven) — test cheaply, learn the most per run, fail fast.** The
  agent drives bring-up and bug-localization itself through a set of workflow skills:
  **cheap iteration** on a *tiny arch-faithful* config (seconds, not minutes on a scarce big-memory
  node) plus a **deterministic-dummy CPU↔GPU parity** harness that localizes correctness **per-layer
  without a real-weight load** (bit-identical dummy weights across the CPU engine and the GPU
  container); **high-information runs** that disposition *several* hypotheses in one expensive run (a
  pre-submit disposition matrix + multi-vector capture, never a one yes/no run); **async-heartbeat
  auto-wake** so the loop runs *submit → wait → auto-wake → fix → resubmit* with no human polling; and
  **sneak-preview + early-abort** on any long run — chunk-checkpoint a usable partial, read it against
  an expected floor, and `scancel`+fix the moment it is clearly off instead of paying the full wall.
  See [`.agents/skills`](.agents/skills) — `shared/high-information-runs`,
  `throughput-enablement/accuracy-oracle`, `throughput-enablement/cpu-model-wiring`.
- **Performance methodology — cheapest, highest-signal first (the order matters):**
  1. **Rule out systemic-config pathology FIRST.** A single mis-setting (thread cliff, OpenMP
     spin-wait, NUMA bind) inflates *every* op roughly uniformly and dwarfs any per-op tuning — sweep
     it before ranking hotspots. (Here it was worth **63× prefill / 10× decode** on its own.)
  2. **Truncated model + dummy weights.** A depth-reduced, full-**WIDTH** proxy reproduces every
     per-op bottleneck queue-free in ~1/N the time; nearly all fix-iteration lives here.
  3. **Full model + dummy weights.** The authoritative perf-vs-roofline run at full shapes/footprint on
     the target node — *before* paying any real-weight load — catching depth-aggregate + capacity
     effects the proxy can't.
  4. **Full model + real weights.** Paid **only** for accuracy + a final no-regression confirm.
- **Accuracy oracle gates before any perf claim** — real-prompt coherence → per-token parity → task
  accuracy; a failing gate blocks the number (it did here — see below).
- **Boundary-capture + reference-replay localization** — when a per-layer cosine vs a *same-checkpoint*
  GPU oracle flags a divergent layer, dump that op's operands and replay an **independent** reference on the
  **identical** operands to split *arithmetic bug* from *wrong operands*, then an **operand-identity check**
  (live weight vs raw checkpoint) names the line. This drove a ~15-pt DSV4 gap to one weight; method in
  [playbook §5](docs/methodology-playbook.md).

**We applied this playbook to two structurally different architectures:** DeepSeek-V4-Flash,
the flagship below, and **GLM-5.3-Flash**, whose kernel and full-model results are
[summarized below](#2--glm-53-flash--kernel-gains-translated-into-full-model-speedups).

#### 1 · DeepSeek-V4-Flash — flagship (novel kernels authored + validated)
**DeepSeek-V4-Flash** (284B total / 13B active MoE; 43 layers, 64-head MLA, 256 experts top-6) carries
**two genuinely novel op families** — DeepSeek Sparse Attention (lightning-indexer + KV-compressor +
top-k sparse-MLA) and MHC hash-clustering — while everything else is covered by the DeepSeek-V2 CPU donors.

> **Deep dives for this model:** 🧩 **[Kernel performance (MXFP4/FP8/BF16)](docs/kernel-pilot-performance.md)** (`M=1..64` efficiency + `[M=64]` bar chart + 4-part per-kernel cards) · ⏱️ **[End-to-end wall time & accuracy](docs/e2e-wall-time.md)** (EMR + GNR-AP vs. roofline + GSM8K) · 📊 **[Direct Pages chart viewer](https://bharat-kaul.github.io/sglang-cpu-opt/dsv4.html)** · 📦 **[Upstream PR-handoff](docs/dsv4-pr-handoff.md)** · ✅ **[Full accuracy record](docs/dev/DSv4-accuracy-closure.md)**.

- **Scope** — scope-discovery surfaced the *true* scope (DSA + MHC **plus** a runtime infra layer, not
  the "4 DSA kernels" a static op-scan implied) → [coverage/scope](plugin/coverage/deepseek_v4_flash_coverage.yaml).
- **Novel kernels authored + parity-validated on CPU** — DSA compressor softmax-pool, lightning-indexer,
  sparse-prefill attention ([compressor](plugin/intel_cpu_models/dsa_compressor_cpu.py),
  [indexer](plugin/intel_cpu_models/dsa_indexer_cpu.py),
  [sparse-attn](plugin/intel_cpu_models/dsa_sparse_attention_cpu.py)) + the MLA-core/MHC/infra layer
  ([_dsv4_cpu_infra.py](plugin/intel_cpu_models/_dsv4_cpu_infra.py)); the **composed** DSA attention
  reduces **exactly to dense at top-k=all** (err 1.8e-7), proving the sparse math
  ([dsa_attention_cpu.py](plugin/intel_cpu_models/dsa_attention_cpu.py)). A `index_gemm(M16)`
  feasibility gate returned a data-driven DEFER — no wrong kernel built.
- **Runs end-to-end at tp=1 by keeping the MXFP4 nibbles** — the routed experts stay **native 4-bit**
  on the CPU **MXFP4 W4A16** MoE kernel (fused fp4→bf16), so the model holds **~200 GB → fits ONE
  NUMA/SNC domain → clean tp=1** (loads ~135 s) → [run](plugin/validate/run_deepseekv4_flash_mxfp4_tp1.sbatch).
- **Correctness PASSES** — the accuracy oracle caught a real decode bug (DSA selection stubbed at
  decode → MLA gathered nothing → zero attention); fixed with a causal **dense fallback**. Per-token
  parity now passes (coherent, correct generations); the MXFP4 bridge is parity-checked standalone
  (cos 0.999992) and in-situ on the real checkpoint (cos 0.999995).
- **Full accuracy evaluation completed (2026-11-09): CPU 1246/1311 versus fresh GPU 1245/1311.**
  The evaluated CPU configuration enables chunk accumulation and routed/shared SwiGLU clamps,
  disables unsupported prefix-cache reuse, and leaves experimental activation quantization OFF.
  CPU reproduces all 1311 generation texts and answers from its prior 1246 run.
  Earlier prepack, compressed-state and batching repairs remain part of the serving path.
  [Result, exact flags, limitations and reproduce commands](docs/dev/DSv4-accuracy-closure.md).
- **Performance measured (Stage 1+2 + M1/M2 real-weight EMR, 3-node replicated, jobs `429141`/`429142`/`437586`):**
  Wiring all hot ops to native C++/AVX-512/AMX (`eager == 0` under `CK_STRICT=1`), single-region cooperative MXFP4 MoE, **M1** full-chain fused `mhc_pre_fused_cpu`, and **M2** native BF16 Intel AMX `sparse_attend_masked_bf16_amx` delivered **1.28–1.60× prefill** and **1.16–1.44× decode** cumulative on 1 socket (32t) — reaching **214.6 tok/s prefill / 46.4 tok/s decode** at B32/S128 and **191.5 tok/s prefill / 5.86 tok/s decode** (+23.8% decode from M1+M2) at B1/S1024 — plus **51.9 tok/s** (B32) / **73.0 tok/s** (B64) on dual-socket **TP2** (64c). **Same-build full 1,311-Q GSM8K signoff (`437602`):** **1,254/1,311 (95.65%)**, 0 invalid (+0.68 pp vs. GPU 94.97%), `eager == 0` across all 8 shards. → [Stage 1+2 + M1/M2 journey & data](docs/e2e-wall-time.md#stage-1--stage-2-performance-improvement-journey-2026-12-14-real-weight-emr).
  *(Historical naive→C/AMX 43L proxy extrapolation: prefill 79.8 → 174.5 tok/s, 2.19×; decode 36.2 → 57.5 tok/s, 1.59×.)*

**Key learnings (each distilled into a reusable skill — full set in the [playbook](docs/methodology-playbook.md)):**
1. **Compute from the native precision — keep the MXFP4 nibbles, never up-convert.** Feeding packed fp4
   straight to the W4A16 kernel is both a *capacity* win (~200 GB vs ~275 GB → fits one domain → tp=1) and
   *lossless* (fp4·2^k is exact in bf16). Up-converting fp4→fp8 doubled the footprint and forced a tp>1 swamp
   (~330× slower M=1 decode).
2. **Validate the measurement before optimizing.** The first per-op profile was an artifact — idle OpenMP
   threads busy-wait and thrash each forward; `OMP_WAIT_POLICY=passive` was worth **63× prefill / 10× decode**
   in that regime (but is a *regime-specific* lever — it regresses B=32 throughput, where spin wins).
3. **Audit every weight for prepack-vs-consumption mismatch (the ~15-pt correctness bug).** On a port that
   blanket VNNI/AMX-packs linears, a weight consumed by a plain matmul must be kept **row-major** — a packed
   weight + plain matmul is a *silent permutation*. The DSA `wkv_gate` hit this; signature = *live weight vs
   raw checkpoint orthogonal but per-row norms preserved*.
4. **Localize correctness bugs with boundary-capture + reference-replay, and validate three serving axes.**
   Per-layer cosine vs a same-checkpoint GPU oracle → first divergent layer → operand-identity check names the
   line; then prefill ≠ serving-correct (decode persistence + cross-request batching are separate gates). Full
   method: [playbook §5](docs/methodology-playbook.md).

**Remaining (scoped):** wire the authored DSA kernels into an **incremental-sparse decode**
(O(context²)→O(context·topk)) + the paged flash-MLA *serving* runtime — backend plumbing + tuning,
not novel-kernel authoring (the DSA math is authored + proven in isolation).

#### DeepSeek-V4-Flash — full matched accuracy evaluation

The final custom-protocol GSM8K run evaluates the same **1311 post-shot questions**
on both backends: **CPU 1246 (95.04%), GPU 1245 (94.97%)**. CPU-only successes:
9; GPU-only successes: 8; extracted-answer agreement: 1283/1311.
This closes the aggregate accuracy-gap campaign, not every per-question numerical
difference. It is not a published-score reproduction or a repeatability certificate.

**Accuracy evidence for comparison across sessions:** [per-question CPU/GPU results (1311-row CSV)](plugin/validate/results/dsv4_latest_fullacc_20261109_questions.csv)
· [combined summary](plugin/validate/results/dsv4_latest_fullacc_20261109.json)
· [evidence index: full generations, shard scores, job logs and comparison instructions](docs/dev/DSv4-accuracy-closure.md#per-question-results-and-session-handoff).
The CSV and summary are in git; full generations and raw logs require shared-cluster access.

The historical GPU1250 run used batch64 and a different engine/cache lifecycle;
the fresh comparison uses identical shard boundaries, batch32, prefill512,
radix cache OFF, prompts, stops and scoring. CPU is TP1, GPU TP4. The earlier
302/320 CPU subset must not be compared as if it were the same evaluation as
the 1311-question GPU run. [Full provenance](docs/dev/DSv4-accuracy-closure.md).

**(A) Numerical diagnostics and task accuracy answer different questions.**
Historical component checks reported MXFP4 bridge cosine 0.999992 standalone /
0.999995 in situ, and sparse-to-dense error 1.8e-7 at top-k = all. These are
bounded operator checks, not proof of bit identity or all-token parity.
Per-layer captures helped localize the earlier prepack bug; later matched-prefix
traces still show CPU/GPU differences and reference execution sensitivity.
Coherent generations and smooth layer-cosine curves cannot establish that a
residual difference is harmless. The [chronological review](docs/dev/DSv4-shared-clamp-disposition-REVIEW.md)
separates operator evidence, selected-case experiments and full-task results.

**(B) Accuracy recovery required multiple corrections: attention layout/state, cache lifecycle, and routed/shared SwiGLU clamping.**

![DSV4-Flash final matched full-set CPU/GPU accuracy](https://bharat-kaul.github.io/sglang-cpu-opt/images/0b37c4fb1b5527a406318280dfd8a9ab8ba41c348f19c11cd492ee66f556dea6/docs/plots/dsv4_accuracy_full_20261109.png)

[Open accuracy chart directly](https://bharat-kaul.github.io/sglang-cpu-opt/images/0b37c4fb1b5527a406318280dfd8a9ab8ba41c348f19c11cd492ee66f556dea6/docs/plots/dsv4_accuracy_full_20261109.png) if the embed is blank.

| Row | gsm8k | Note |
|---|---|---|
| Published Flash-**Base** (DeepSeek) | **≈0.908** | reference point — a *different* (base, FP8) checkpoint |
| Historical GPU reference on Flash-Base | **0.923** | 1210/1311, [`gpu_base_gsm8k.json`](plugin/validate/results/gpu_base_gsm8k.json); a custom-protocol reference, not exact published-protocol reproduction |
| CPU baseline (pre-fix) | **0.796** | the number the "eval harness" story tried to explain away |
| + `wkv_gate` row-major fix (prefill) | **0.865** | compressed attention now correct in prefill (layer-2 cosine 0.9997) |
| + decode persist + request-aware mask (historical subset) | 0.9437 | 302/320; not comparable as a full-set result |
| Historical GPU, post-trained Flash | 0.9535 | 1250/1311; older execution protocol |
| **Latest CPU, full set** | **0.9504** | **1246/1311**, chunk accumulation + routed/shared **SwiGLU clamps ON**, experimental quantization OFF |
| **Fresh matched GPU, full set** | **0.9497** | **1245/1311**, TP4; [machine-readable result](plugin/validate/results/dsv4_latest_fullacc_20261109.json) |

- **The decisive move was the correctly-bound oracle.** The published 90.8 is Flash-**Base** (FP8), a
  *different* checkpoint — which we **evaluated on GPU** (**0.923** under our custom protocol); our
  post-trained Flash has no published gsm8k number, so "below 90.8" was never a
  valid signal. Running the **GPU on the same checkpoint + same harness** gave **0.9535** → the real target was
  ~0.95, and CPU at 0.80 was genuinely ~15 pts low. *Comparator-provenance dissolved the false "below published"
  panic; the correctly-bound GPU oracle then revealed the gap was real after all.*
- **An early bug: a silent weight-layout permutation.** The DSA compressor's `wkv_gate` projection was
  AMX-VNNI-**prepacked** (as the CPU path packs every linear) but **consumed by a plain matmul**
  (`compute_kv_score → linear_bf16_fp32`) → scrambled projection → garbage compressed KV → wrong attention on
  every compressed layer (37 of 43). This is the **same bug class** the plugin had already fixed for `wo_a`;
  `wkv_gate` was simply never audited.
- **Localized to one line via boundary-capture + reference-replay** (method now in the playbook §5): per-layer
  attn-output cosine vs the GPU oracle broke **exactly at the first compressed layer** (pure-SWA layers 0/1 =
  0.9995); a boundary capture + independent replay on identical operands showed the attention *arithmetic* was
  correct (self-consistency cos≈1.0) so the compressed-KV *values* were wrong; the operand-identity check — live
  `wkv_gate.weight` vs the raw checkpoint = **cos 0.0007 with per-row norms preserved** — named it a prepack
  permutation.
- **The initial attention fixes** (playbook §5.4): (1) keep `wkv_gate` row-major → **0.865**;
  (2) persist per-request compressed KV so **decode** attends long-range context (a prefill-only handoff ran
  decode SWA-only); (3) make the coverage mask **request-aware** (a position-only mask leaks across a batched
  prefill) → **0.9437 on the historical 320-question subset**. Subsequent full-set
  work addressed cache lifecycle, chunk accumulation and the missing SwiGLU clamps detailed below.
  The earlier attribution of the remaining gap to "benign accumulation" was not
  established by that subset or by layer cosine alone. The latest matched full-set
  result above supersedes that conclusion.
- **The later SwiGLU correction: apply the configured clamp in BOTH routed and shared experts.**
  The CPU expert paths had omitted the clamp used by the GPU/reference path.
  The native CPU correction computes `SiLU(min(gate, limit)) * clamp(up, -limit, limit)`
  with this checkpoint's `swiglu_limit=10`, preserving packed-weight GEMMs.
  It is implemented in the [routed-expert loader](plugin/intel_cpu_models/_dsv4_moe_clamp.py)
  and [shared-expert loader](plugin/intel_cpu_models/_dsv4_shared_clamp.py), using the
  [clamped activation kernel](plugin/kernels/dsv4_moe_clamp.h).
  In the recorded full-set comparison, routed-clamp/shared-OFF CPU scored **1240/1311**;
  routed+shared clamps scored **1246/1311** (**13 recoveries, 7 regressions; net +6**).
  The latest full CPU run reproduced all 1311 texts and answers from that 1246 run.
  See the [experiment record](docs/dev/DSv4-shared-clamp-disposition-REVIEW.md).
  **These fixes are on `main`, but remain opt-in:** the reported **95.04%** CPU result uses
  `INTEL_CPU_DSV4_MXFP4_CLAMP=1` and `INTEL_CPU_DSV4_SHARED_CLAMP=1`, along with the
  [complete evaluated configuration](docs/dev/DSv4-accuracy-closure.md).

**Reproducible, not hand-waved:** generations are saved (`--gens-out`) and scored offline
([`score_gsm8k.py`](plugin/validate/score_gsm8k.py) grid); the full run is node-parallel + chunked
([`run_gsm8k_dsv4_sharded.sbatch`](plugin/validate/run_gsm8k_dsv4_sharded.sbatch) +
[`combine_gsm8k_shards.py`](plugin/validate/combine_gsm8k_shards.py)); the standard harness is
[`run_gsm8k_lmeval.sbatch`](plugin/validate/run_gsm8k_lmeval.sbatch). Method codified in
[`accuracy-oracle`](.agents/skills/throughput-enablement/accuracy-oracle/SKILL.md).

**Precision & compute-type hygiene (checked up front, before any kernel is chosen).** GNR AMX has
native matmul tiles for **bf16 / fp16 / int8 only — no fp8 or fp4**. So model discovery audits every
weight family's *stored* dtype (from the real checkpoint, not just `quantization_config`) and maps it
to a *compute* dtype the hardware actually supports: sub-16-bit weights are **moved** low-bit (a
bandwidth/capacity win) and **computed in bf16** after a fused dequant. Every `stored ≠ compute` step
is a dequant **bridge** verified numerically, not assumed:

| Weight family (DeepSeek-V4-Flash) | Stored / moved | Compute (AMX) | Bridge | Lossless? | Correctness gate |
|---|---|---|---|---|---|
| MoE routed experts | **MXFP4** (e2m1 + e8m0 group-32) | **bf16** | W4A16, fused fp4→bf16 in-GEMM | ✅ fp4·2^k exact in bf16 | ✅ [parity](plugin/validate/test_mxfp4_moe_cpu.py) PASS · standalone cos 0.999992 + in-situ real-ckpt cos 0.999995 |
| MLA / indexer / shared-expert proj | **fp8** e4m3 | **bf16** | W8A16, dequant fp8→bf16 | ✅ fp8 levels exact in bf16 | donor fp8 CPU path |
| norms / router / embed / lm_head | bf16 | bf16 | none (native) | — | native |

int8 is the only low-precision AMX *compute* tile; fp4/fp8 route through **bf16** compute (not int8)
to stay lossless — the low precision is spent purely on movement/footprint. Keeping the experts
**native 4-bit** (instead of up-converting fp4→fp8, which doubles the footprint) is what lets the
whole model fit **one NUMA domain at tp=1**. Bridges + status: [dtype_bridge_gates](plugin/coverage/deepseek_v4_flash_coverage.yaml).

#### 2 · GLM-5.3-Flash — kernel gains translated into full-model speedups

**Delivered:** **9.81× B1 / 17.89× B8 full-model decode speedups** (`eager==0` strict provenance) on a second architecture:
45 layers combining **34 KDA + 11 MLA attention layers**, with FP8 routed experts.
Measurements use the real checkpoint on Intel Xeon Platinum 8592+ (**Emerald
Rapids**). The final D10 consolidated plugin package (`plugin/kernels/glm5/`, single default-ON launcher `launch_glm5_cpu.sh`, `eager==0` strict provenance) uses **TP2, socket-local DRAM, 32 workers
per rank (64 cores total)** with fused KDA decode+gated-norm, AVX-512 `mhc_v2`, AVX-512 `rmsnorm`, and all-C++ MLA decode,
with final timing medians from **three independent EMR nodes** (`429645`–`429647`) and `perf` attribution (`429648`). The D0 seven-switch baseline uses TP1, 16 workers and interleaved
memory: these are combined kernel, integration and runtime-configuration gains.

> **Deep dives for this model:** 🧩 **[Standalone kernel performance (FP8/BF16 & INT8)](docs/glm5-kernel-performance-journey.md)** (`M=1..64` efficiency + `[M=64]` bar chart + 4-part per-kernel cards) · ⏱️ **[End-to-end wall time & accuracy](docs/glm5-end-to-end-performance.md)** (EMR + GNR-AP FP8/INT8/`DP6+EP6` + GSM8K) · 📊 **[Direct Pages chart viewer](https://bharat-kaul.github.io/sglang-cpu-opt/glm5.html)**.

- **Kernel results:** fused activation + FP8 quantization achieved **9.92–83.02×**
  isolated speedups across the tested shapes/cache conditions; packed FP8 linear
  at M=32 improved **4.84 → 1.55 ms (3.13×)**. A follow-up KDA prefill caller
  improved **294.63 → 68.29 ms (4.29× paired median)** for M=32 split across five
  fresh requests. These are distinct kernel/caller comparisons, not additive
  model speedups.
- **Full-model decode:** B1 GSM8K Q256 improves **3,156.5 → 321.8 ms/token
  (9.81×; 3.11 tok/s)**; B8 improves **13,310.1 → 743.8 ms/step
  (17.89×; 10.76 aggregate tok/s)**. B1 D0 and D10 are three-process medians;
  B8 D0 is a single-process anchor, while D10 is a three-process median.
  These are full-model forward measurements, **not HTTP serving throughput
  or long-context benchmarks**; the latest report does not establish new TP2
  prefill results.
- **What unlocked the gains:** native KDA, composed MoE/FFN and all-layer mHC
  integration, followed by **parallel-across-experts MoE, fused KDA BF16
  projections, single-thread MLA dispatch, and socket-local TP2** with shared-memory
  all-reduce. D4/D5 intermediate stages are single-process screens, not replicated
  final results.
- **GNR SNC-3 comparison (`pcl-gnrap01`, `notrb` base clock, jobs `431102`/`431474`/`431483`/`431485`, `eager == 0`, 16/16 exact Q256 tokens):** Software-only **TP4 (strict 1-rank-per-SNC across SNC `0,1,3,4`, ~125 GiB/rank, `905.2 GB/s` local DRAM BW)** improved GNR by **1.38× B1 / 1.23× B8** over GNR TP2 (`469.3 / 969.7 ms`), reaching **339.0 ms B1 (2.95 tok/s, 0.95× EMR; 9.31× vs. D0)** at `16t×4` (`64c`) and **786.8 ms B8 (10.17 agg tok/s, 0.95× EMR; 16.92× vs. D0)** at `24t×4` (`96c`). GNR TP4 beat EMR on **KDA (`1.46–1.48×`)**, **MLA (`1.14–1.20×`)**, and **B1 prefill (`1.01×` PASSIVE; `1.58×` at `5,096 ms` ACTIVE)**; with small-M serial `quantize_fp8`, AVX-512 `_mm512_dpbf16_ps` `rows≤4` MoE, and batch-adaptive MoE threading (`GLM_MOE_ADAPTIVE=1`, `a43062d`, jobs `431526`/`431527`), **EMR** itself improved `1.05–1.21×` (`B1 264.4 ms = 3.78 tok/s`, `B8 653.1 ms = 12.25 agg`, `B32 1,256.7 ms = 25.46 agg`, `B64 1,859.5 ms = 34.42 agg`), and **GNR TP4 Adaptive** decisively beat even the new EMR across the sweep: **`B1 243.8 ms` (`4.10 tok/s`, `1.08×` EMR)**, **`B16 812.9 ms` (`19.68 agg`, `1.12×`)**, **`B32 1,078.0 ms` (`29.68 agg tok/s`, `1.17×`)**, and **`B64 1,440.0 ms` (`44.44 agg tok/s`, `1.29×`)**.
- **Opt-in Group-128 W8A8 AMX-INT8 & Lossless GNR BF16 `DP6-Attn + EP6-MoE` (`main` `4792641`, jobs `433689`–`433691`, `433339`, `433380`):** Certified Group-128 W8A8 INT8 MoE (`moe_parexp_int8_g128`) passed **full 1,319-question GSM8K at 1,259/1,319 (95.45%, +0.38 pp vs. H200 GPU 95.07%, 9.53 EMR node-h, 11.14× lower than TP1)**, accelerating **EMR TP2** to **52.45 agg tok/s at B=64 (`1.52×` vs. EMR FP8)** and **GNR TP4** to **218.5 ms B=1 (`4.58 tok/s`, `1.33×` EMR INT8 / `14.45×` vs. D0)**. Without changing BIOS, **GNR Lossless BF16 `TP=1 (DP6-Attn) + EP6-MoE`** across all 6 SNCs (`~110 GiB`/SNC, zero attention all-reduce) reached **19.61 agg tok/s at B=8 (`1.91×` EMR BF16)**, **40.07 agg tok/s at B=32 (`1.72×`)**, and **66.23 agg tok/s at B=64 (`1.84×` EMR BF16 / `1.92×` EMR FP8)**.
- **Full-set accuracy on the exact final D10 build (`429650_[0-13]`):** **1,254/1,319 (95.07%)** vs. H200 GPU **1,254/1,319 (95.07%)** (`0.00 pp` delta, `3.018 tok/s` mean across `71,061` tokens in `10.03` EMR node-h, **10.58× lower** compute than TP1). Earlier D6 TP2: **1,261/1,319 (95.60%)** versus
  independent TP4 H200 GPU **1,254/1,319 (95.07%)** under the frozen brief-working
  GSM8K protocol. TP2 had **8 invalid, 0 truncated** answers; GPU had **5 invalid,
  1 truncated**. The **+0.53 percentage-point** observed difference is not a claim
  of numerical equivalence or statistically significant superiority. D9 verified
  **16/16 exact GSM8K Q256 greedy tokens** on all 3 nodes (`cos=0.996903` vs. TP1);
  full-set GSM8K on the final consolidated build is scheduled in the package-audit stage.
- **Actual evaluation cost:** **106.14 → 14.96 EMR node-hours (7.10× reduction)**,
  with **2.605 tok/s mean decode throughput across 69,741 generated tokens**;
  the TP2 campaign completed in **1h 47m across 10 nodes**. This campaign mean
  is separate from the short-probe timing medians.

**Roofline status:** the latest report adds an idealized decode weight/state
streaming bound; it is not a matched achievable mixed-op ceiling. Per-kernel
models remain provisional, and **no whole-family achievable ceiling is certified**.
Parallel-expert MoE and TP2 are now implemented milestones, not pending work.
Published evidence: [docs revision `bd4932d`](https://github.com/bharat-kaul/sglang-cpu-opt/blob/bd4932da6b842a496f78f168f85ef4f41221300a/docs/glm5-end-to-end-performance.md).

#### 3 · Nemotron-Labs-Cascade-3-30B-A3B — Hybrid Mamba-2 + ReLU² MoE (BF16 & W8A16)

**Delivered:** End-to-end no-fork CPU enablement of NVIDIA's **31.6B / 3B-active hybrid architecture** (`NemotronHForCausalLM`, 52 layers: 23 Mamba-2 + 23 non-gated ReLU² MoE + 6 NoPE GQA, 63.16 GB BF16) via a consolidated C++/AVX-512/AMX plugin (`plugin/kernels/nemotron_cascade3/`, preset `plugin/intel_cpu_models/nem3_cpu_preset.sh`, strict `eager == 0`).

> **Deep dives for this model:** 🧩 **[Standalone kernel performance (BF16 & INT8)](docs/nemotron-cascade3-kernel-performance.md)** (`M=1..64` efficiency + EMR vs. GNR-AP bar charts) · ⏱️ **[End-to-end wall time & accuracy](docs/nemotron-cascade3-e2e-wall-time.md)** (EMR + GNR-AP `6× SNC-3 DP` + GSM8K/GPQA) · 📊 **[Direct Pages chart viewer](https://bharat-kaul.github.io/sglang-cpu-opt/nemotron-cascade3.html)** (no raw/Camo proxy).

- **Authored native C++ kernels (K1–K5):** Non-gated ReLU² FusedMoE (`91–94%` of 1-socket DRAM on both EMR `268 GB/s` and GNR-AP `591 GB/s`, `2.2×` EMR; opt-in `W8A16` INT8 adds `1.62–1.85×` on EMR), BF16 AMX Mamba-2 chunked SSD (`5.5×` over FP32 SGEMM, `cos=0.9999998`), single-pass AVX-512 selective state update (`28–59×`), and fused gated group-RMSNorm (`31–34×`).
- **End-to-end throughput (`S ≈ 1024, B = 32/replica, G = 64`):** **EMR BF16 `TP=2`** reaches **`3,013 tok/s` prefill / `558.1 tok/s` decode** (`28.4 tok/s` @ `B=1`); **EMR opt-in `W8A16` `TP=2`** lifts decode to **`931.3 tok/s` (`1.67×`)**; **GNR-AP BF16 `6× SNC-3 DP`** (1 replica per SNC-3 chiplet, 240c / 24 MRDIMM channels) reaches **`10,290 tok/s` prefill / `2,121.6 tok/s` decode** (**`3.80×`** EMR `TP=2`).
- **Accuracy sign-off vs. `1× H200` (`sglang:v0.5.20`):** 4/4 exact greedy parity + Axis-3 batch invariance; full **1,319-Q GSM8K** **88.48% vs. 89.01%** (`-0.53 pp`, McNemar `p=0.49`, `0` invalid); full **198-Q GPQA-Diamond** `47.98% vs. 48.49%` (`thinking=False`, `p=1.00`) and **`73.23% vs. 74.75%`** (`thinking=True, 32K, T=1.0, p=0.95`, `p=0.74`, `0` invalid).

![Nemotron-Labs-Cascade-3-30B-A3B — End-to-End Throughput: EMR vs. GNR-AP](https://bharat-kaul.github.io/sglang-cpu-opt/images/97b4b60f1abcc09e6176a59bc316c1557cc1edf026de9bdfb00954e23181f0f2/docs/plots/nem3_e2e_emr_vs_gnr_v4.png)

[Open Nemotron-Cascade-3 E2E chart directly](https://bharat-kaul.github.io/sglang-cpu-opt/images/97b4b60f1abcc09e6176a59bc316c1557cc1edf026de9bdfb00954e23181f0f2/docs/plots/nem3_e2e_emr_vs_gnr_v4.png) if the embed is blank.

## Roofline target vs measured (published with every result)
Publication requires the **roofline achievable target** alongside the **measured**
number, or an explicit **target pending** state identifying missing evidence. Analytical
targets are workload-on-hardware predictions with explicit assumptions, not measured model
ceilings; short microbenchmarks refine inputs, while model runs validate predictions.
Pending is not completed roofline validation and has no percentage attained. A supported target also needs a
**per-op breakdown** of which kernels fall short of their roofline (measured is
usually below target — the gap is the remaining optimization RoI). Target is published up front;
measured fills in when the kernels run. **Both legs share the same per-kernel roofline-vs-measured
view** — in the **reuse leg (Thesis 1)** measured = the *reused donor* kernel; in the **new-kernel
leg (Thesis 2)** measured = *our authored* kernel — and **Thesis 2 additionally carries a whole-model
end-to-end wall-time roofline-vs-measured chart** (the full enablement, not just one op).
- **Thesis 1 — donor-kernel optimization** (OLMo-2-7B, BF16, GNR): [report](plugin/validate/results/olmo2_7b_donor_roofline.md)
  · ![chart](https://bharat-kaul.github.io/sglang-cpu-opt/images/b1455b5bbd99c4b9e4c3cf507cf942f392205c9db13d310477b7dd72313bd95a/plugin/validate/results/olmo2_7b_donor_roofline.png) — reused donor GEMMs run at 0.94–1.26× the donor's own efficiency (wiring preserved) yet only **42–60% of the AMX ceiling** → headroom. Backend is oneDNN/LIBXSMM BRGEMM (best-in-class inner loop), so the gap is **composition/memory-traffic**, not tile-loop quality.
  [Open donor-kernel chart directly](https://bharat-kaul.github.io/sglang-cpu-opt/images/b1455b5bbd99c4b9e4c3cf507cf942f392205c9db13d310477b7dd72313bd95a/plugin/validate/results/olmo2_7b_donor_roofline.png) if the embed is blank.
- **Thesis 2 — new-kernel authoring** · DeepSeek-V4-Flash (authored DSA kernels; MXFP4 W4A16 MoE; EMR).
  **(a) Per-kernel roofline vs baseline vs C/C++** — the authored DSA kernels against their own roofline
  (same view as Thesis 1):

  ![DeepSeek-V4-Flash per-kernel roofline vs baseline vs C/C++ (DSA kernels, M=32 streaming)](https://bharat-kaul.github.io/sglang-cpu-opt/images/320e572c8cfd78be781770b5f6770aea6f40581ea225fe878f38724d8e2a225d/docs/plots/operating_point_v6.png)

  [Open DSv4 kernel chart directly](https://bharat-kaul.github.io/sglang-cpu-opt/images/320e572c8cfd78be781770b5f6770aea6f40581ea225fe878f38724d8e2a225d/docs/plots/operating_point_v6.png) if the embed is blank.

  Full per-kernel ledger, M-sweep, and GNR-vs-EMR: **[kernel performance journey](docs/kernel-pilot-performance.md)**.

  **(b) End-to-end: baseline versus EMR optimized versus GNR.**
  The historical dummy-weight baseline and current full-real-weight socket
  measurements are shown together, with run types and replica counts labeled.
  This is not a controlled baseline-to-current speedup measurement.

  <!-- dsv4-comparison:start -->
  ![Baseline versus EMR optimized versus GNR, with run types labeled](https://bharat-kaul.github.io/sglang-cpu-opt/images/e3c816e025ddaf7a5b14a4cbc2fea5ddecab7ae4d6c0577f23006632fc3a04a2/docs/plots/dsv4_baseline_emr_gnr_20261112_v5.png)

  [Open DSv4 baseline/optimized/target chart directly](https://bharat-kaul.github.io/sglang-cpu-opt/images/e3c816e025ddaf7a5b14a4cbc2fea5ddecab7ae4d6c0577f23006632fc3a04a2/docs/plots/dsv4_baseline_emr_gnr_20261112_v5.png) if the embed is blank.

  **All four analytical targets are now shown**: central/optimistic prefill estimates
  **203/298 tok/s (EMR), 321/473 (GNR)**; decode **88/129 (EMR), 125/180 (GNR)**.
  These are conditional scenarios, not measured ceilings, confidence intervals or proof
  of near-optimality. Routing and SIMD conversion assumptions materially affect them.
  Hardware calibration and archived forward schedules were reused; **no new full-model
  run** was required. The historical prefill estimate and full-node decode bound are not
  reused for these two-versus-three-replica socket runs.
  [Target states, evidence requirements and calibration status](docs/e2e-wall-time.md#matched-achievable-roofline-targets).

  The second chart compares only matched real-weight EMR/GNR runs. These are
  short fixed32 probes, not tuned-platform or steady-state benchmarks. Isolated
  GNR requests were slower; socket request throughput improved, but the B64
  decode median did not. Socket concurrency differs: two EMR versus three GNR
  replicas, with the same batch per replica.

  ![Measured short real-weight GNR versus EMR comparison](https://bharat-kaul.github.io/sglang-cpu-opt/images/fd6db7a74f41583540f571753e487748c3f5da02e69bb063fc3e18aebe3dae75/docs/plots/dsv4_socket_walltime_402060_402075.png)

  [Open DSv4 EMR/GNR chart directly](https://bharat-kaul.github.io/sglang-cpu-opt/images/fd6db7a74f41583540f571753e487748c3f5da02e69bb063fc3e18aebe3dae75/docs/plots/dsv4_socket_walltime_402060_402075.png) if the embed is blank.
  <!-- dsv4-comparison:end -->

  **[Canonical timing tables, spread, protocol and provenance](docs/e2e-wall-time.md#node-comparison--baseline-vs-optimized-emr-gnr-vs-roofline).**
  Both pages embed the same PNG files; the image gate checks their references
  remain synchronized. Numeric tables are maintained on the detailed page,
  not duplicated here. Historical proxy/idealized-roofline charts remain there;
  no shared roofline is claimed for this cross-experiment comparison.

  **(c) Latest Stage 1+2 + M1/M2 real-weight EMR + GNR progression (2026-12-14–20).**
  Wiring all hot ops to native C++/AVX-512/AMX (`eager == 0`) + single-region cooperative MXFP4 MoE + **M1** full-chain fused `mhc_pre_fused_cpu` + **M2** native BF16 AMX `sparse_attend_masked_bf16_amx`
  improves `main` on **EMR** (3-node replicated, jobs `429141`/`429142`/`437586`) by **1.28–1.60× prefill / 1.16–1.44× decode** cumulative on 1 socket (32t) (`B32/S128`: **214.6 / 46.4 tok/s**; `B1/S1024`: **191.5 / 5.86 tok/s**, +23.8% decode from M1+M2),
  and up to **51.9 tok/s (B32) / 73.0 tok/s (B64)** on TP2 (64c), with same-build full-set GSM8K **1,254/1,311 (95.65%, 0 invalid)** (`437602`) vs. GPU **94.97%**.
  On **GNR** (`pcl-gnrap01`, job `430918`), paired TP1 improves **1.25–1.33× prefill / 1.07–1.16× decode** (B32: `121.7 → 154.4` / `35.0 → 40.8 tok/s`),
  and TP2 reaches **181.4 tok/s prefill (1.49×) / 55.1 tok/s decode (1.57×)** at B32 with identical output token SHA-256s to EMR.

  ![DeepSeek-V4-Flash Stage 1+2 + M1/M2 real-weight EMR progression](https://bharat-kaul.github.io/sglang-cpu-opt/images/768f34a7818543b869804b8436654491eace671dbfb9b1eac890881912e54201/docs/plots/dsv4_stage12_emr_v3.png)

  [Open DSv4 Stage 1+2 + M1/M2 chart directly](https://bharat-kaul.github.io/sglang-cpu-opt/images/768f34a7818543b869804b8436654491eace671dbfb9b1eac890881912e54201/docs/plots/dsv4_stage12_emr_v3.png) if the embed is blank. · [Full Stage 1+2 + M1/M2 table & provenance](docs/e2e-wall-time.md#stage-1--stage-2-performance-improvement-journey-2026-12-14-real-weight-emr).
- **GLM-5.3-Flash — native/fused kernels and full-model integration (EMR).**

  **(a) Per-kernel: starting baseline versus optimized versus modeled roofline.**
  The original optimization wave covers 17 panels at M=32. For example, packed
  FP8 linear improves **4.84 → 1.55 ms (3.13×)** versus a **0.277 ms modeled
  floor**. The resulting **5.58× model gap is not a promised speedup**: these
  provisional models omit conversion, nonlinear arithmetic, intermediate traffic
  and dispatch; **no whole-family achievable ceiling is certified**.

  ![GLM-5.3-Flash: baseline, optimized latency and provisional modeled roofline across 17 kernel panels at M=32](https://bharat-kaul.github.io/sglang-cpu-opt/images/0d6970c11b0e884507e14fade27de091f8618f252e2417ebaa01b0cd18ff633e/docs/plots/glm5/journeys_m32_v4.png)

  [Open GLM kernel chart directly](https://bharat-kaul.github.io/sglang-cpu-opt/images/0d6970c11b0e884507e14fade27de091f8618f252e2417ebaa01b0cd18ff633e/docs/plots/glm5/journeys_m32_v4.png) if the embed is blank.

  **[Kernel performance journey, model assumptions and subsequent caller gains](https://github.com/bharat-kaul/sglang-cpu-opt/blob/docs/glm5-kernel-performance-journey/docs/glm5-kernel-performance-journey.md).**
  The chart is the original wave, not a replacement for the later implementation
  decisions recorded in that report.

  **(b) End-to-end: D0 → D10 decode progression and full-set evaluation cost.**
  Real 45-layer checkpoint; D0 is the seven-switch TP1 baseline at 16 workers,
  D9 is **TP2 with socket-local DRAM, 32 workers/rank (64 cores total)** +
  AVX-512 `mhc_v2` + all-C++ MLA decode.
  B1 decode improves **3,156.5 → 320.6 ms/token (9.85×; 3.12 tok/s)**.
  D0/D6/D7/D8/D9 B1 timings are three-process medians; D4/D5 are single-process screens.

  ![GLM-5.3-Flash B1 decode progression from D0 to D10: native kernels, fusion and socket-local TP2](https://bharat-kaul.github.io/sglang-cpu-opt/images/c0c17821b390baac6aa229109c4c6423e9e8f6b0d73c0193b8d0fc783d60da03/docs/plots/glm5/e2e_progression_v7.png)

  [Open GLM B1 progression chart directly](https://bharat-kaul.github.io/sglang-cpu-opt/images/c0c17821b390baac6aa229109c4c6423e9e8f6b0d73c0193b8d0fc783d60da03/docs/plots/glm5/e2e_progression_v7.png) if the embed is blank.

  B8 decode improves **13,310.1 → 756.1 ms/step (17.60×; 10.58 aggregate tok/s)**.
  Its D0 anchor is single-process; D6/D7/D8/D9 are three-process medians. Full-set GSM8K
  compute cost on D6 TP2 falls **7.10×**, with **95.60% TP2 CPU accuracy vs. 95.07% GPU**.

  ![GLM-5.3-Flash B8 decode progression and full 1319-question GSM8K campaign cost](https://bharat-kaul.github.io/sglang-cpu-opt/images/64683f4d0d224b5f70a1a88683efb893c216364695705ec29b5856244c23091b/docs/plots/glm5/e2e_speedups_v7.png)

  [Open GLM B8 and evaluation-cost chart directly](https://bharat-kaul.github.io/sglang-cpu-opt/images/64683f4d0d224b5f70a1a88683efb893c216364695705ec29b5856244c23091b/docs/plots/glm5/e2e_speedups_v7.png) if the embed is blank.

  The timing ladder uses short full-model forward workloads,
  **not HTTP serving throughput or long-context benchmarks**.
  **[Canonical timings, estimator/job provenance, accuracy and reproduction](https://github.com/bharat-kaul/sglang-cpu-opt/blob/docs/glm5-kernel-performance-journey/docs/glm5-end-to-end-performance.md).**

  **(b2) EMR vs. GNR `B = 1..64` decode comparison (FP8, certified Group-128 INT8, and lossless GNR BF16 `DP6+EP6`) & 1,319-Q GSM8K.**
  Zero BIOS changes (GNR fixed SNC-3): **GNR INT8-G128 TP4** reaches **4.58 tok/s at B=1** (`218.5 ms`, `1.33×` EMR INT8); **EMR INT8-G128 TP2** reaches **52.45 agg tok/s at B=64** (`1.52×` EMR FP8) with **95.45% full 1,319-Q GSM8K** (`+0.38 pp` vs. H200 GPU); and **GNR Lossless BF16 `DP6-Attn + EP6-MoE`** across all 6 SNCs reaches **66.23 agg tok/s at B=64** (`1.84×` EMR BF16 / `1.92×` EMR FP8).

  ![GLM-5.3-Flash EMR vs. GNR B=1..64 decode throughput and 1,319-Q GSM8K signoff](https://bharat-kaul.github.io/sglang-cpu-opt/images/92c61edeb833eb2eb085405eeb4e8b1c3d1922f306d9ab44d4d82a69275cfe0c/docs/plots/glm5/e2e_emr_vs_gnr_bsweep_v1.png)

  [Open EMR vs. GNR comparison chart directly](https://bharat-kaul.github.io/sglang-cpu-opt/images/92c61edeb833eb2eb085405eeb4e8b1c3d1922f306d9ab44d4d82a69275cfe0c/docs/plots/glm5/e2e_emr_vs_gnr_bsweep_v1.png) if the embed is blank.

  **(c) Decode analytical bandwidth bound versus measured.**
  The report models **22.69 GB/step at B1** and **65.81 GB/step at B8**, using
  **287.1 GB/s per 64-core socket** and ideal two-socket scaling to **574.2 GB/s**.
  It reports bounds of **25.30 tok/s B1 / 69.80 aggregate tok/s B8**, with D6
  measured at **10.3% / 12.0% of those idealized bounds**.
  These are **not percentages of a matched achievable roofline**: D6 uses only
  **32 cores/socket**, and the model omits FP8 conversion, non-GEMM KDA/MLA
  compute and synchronization. The report's proposed 40–60% mixed-op target
  range is a heuristic, not a validated workload-specific target.
  **Achievable mixed-op target remains pending; no new TP2 prefill target or
  result is supplied.** All three GLM PNGs are unchanged copies from the
  detailed reports at `515aa94`.
- Regenerate from a `model-profile-hotspots` run: `python plugin/validate/roofline_vs_measured.py
  --in <profile.json> --out-prefix plugin/validate/results/<name>`.

## Repository map
- [Chart gallery](https://bharat-kaul.github.io/sglang-cpu-opt/) — direct access to
  DSv4 and GLM5 charts if GitHub's image proxy fails to load the embedded figures.
- [`docs/`](docs) — the deep-dive pages linked from Thesis 2 above:
  [methodology](docs/methodology-playbook.md) + [kernel-optimization](docs/standalone-kernel-optimization-playbook.md)
  playbooks, [kernel-journey](docs/kernel-pilot-performance.md) + [end-to-end wall-time](docs/e2e-wall-time.md)
  performance, and [`docs/archive/`](docs/archive) (point-in-time page snapshots; git history is the full archive).
- [`.agents/`](.agents) — the workflow: `agents/` (model-enablement, cpu-optimizer) and
  grouped `skills/` — see [`.agents/skills/README.md`](.agents/skills/README.md), which
  marks the **throughput-thesis** skills.
- [`plugin/`](plugin) — generated model classes (`intel_cpu_models/`), generic validators
  (`validate/`), the auto-quantizer (`quantize/`), **certificates** (`certificates/*.yaml`),
  and the DeepSeek coverage analysis (`coverage/*.yaml`).
- [`tools/`](tools) — node calibration + microbenchmarks.

## Reproduce
Each certificate carries its exact `reproduce:` commands. SGLang CPU install:
`sglang/docs/docs/hardware-platforms/cpu_server.mdx`. The validators are generic —
point `--model` / `--config` at any model. Weights are not stored here (downloaded separately).
