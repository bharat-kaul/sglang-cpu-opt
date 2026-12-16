# Skills — organized by workflow leg

Two legs share one plugin. Skills are grouped so it is obvious which belong to the
**throughput thesis** (enable a new model from EXISTING kernels) versus the
**new-kernel leg** (write/optimize a kernel). `shared/` skills are used by both.

## Operating principles (the skills are framework- AND hardware-agnostic)
- **Acceptance authority:** [canonical policy](../../docs/methodology-playbook.md#canonical-acceptance-policy).
  Every standalone kernel must be native C/C++ with measured optimization and fusion exploration.
  ROI orders work, not coverage. Preserve source precision and packed production weights; additional
  lossy movement/compute requires approval and validation. Separate idealized bounds from calibrated
  targets. A threshold pass alone does not establish completion.
- **Every phase has an adversarial exit audit and executable prefix gate.**
  Use [enablement_gate.py](../../plugin/validate/enablement_gate.py) and the
  [certificate contract](throughput-enablement/enablement-certificate/SKILL.md#executable-phase-exits-and-final-certificate).
  Bind the audit to evaluated evidence; resolve findings and replay negative controls before advancing.
  Preserve the Xeon batch1-64 goal and required external approvals. Historical GREEN labels are not gate results.
- **The METHOD is the skill; the framework/HW/scheduler are the current concrete INSTANCE.**
  Today the instance is SGLang + x86 CPU (AMX) + Slurm (EMR/GNR/H200). The methods —
  op-decomposition, reference-oracle parity, multi-vector differential debugging, roofline
  validation, high-information runs, node-to-run-shape matching — transfer unchanged to vLLM /
  TensorRT-LLM / a new accelerator. When porting, **swap the instance, keep the method**: names
  like `Fp8LinearMethod`, `bench_one_batch`, `sinfo`, `gnrap` are examples, not dependencies.
  Read framework/HW specifics as "the equivalent in your stack," and keep new skill prose
  instance-neutral (state the principle, cite the current tool in parentheses).
- **Step 0 = the [mandatory startup infrastructure gate](../../docs/methodology-playbook.md#mandatory-startup-infrastructure-gate).** Probe
  what the scheduler/cloud actually offers RIGHT NOW and classify it by run shape:
  (a) a **parallel farm** (many idle nodes) for independent bisection waves,
  (b) the **fastest single node** for one decisive run,
  (c) the **reference-oracle node class** (e.g. GPU box) for ground truth.
  Concretely: enumerate partitions/queues and idle counts (`sinfo`/cloud API), accelerator
  availability and how to request partial devices, per-node-class load time and ISA. This
  inventory determines the run strategy (`high-information-runs`: wave vs single, where the
  oracle lives) and the portability gate (portable checks on compatible allocated nodes;
  ISA-specific checks and final performance on the target capability/configuration).
  Record CPU/GPU topology, per-domain/rank memory, scheduler limits, actual storage and software
  alongside timestamped availability. Budget peak memory and shared-checkpoint readers, then assign
  CPU work, GPU oracle and parallel shards. Re-check before each submit and verify the allocation
  before loading. The discovery gate requires `inventory` + `execution_plan` evidence; missing,
  stale or overcommitted plans block. This is separate from discovering the model's code dependencies.

## `throughput-enablement/` — THE THROUGHPUT THESIS
Enable a new all-known-kernels model on CPU, no fork. Load in this order:
1. `model-enablement-playbook` — orchestrator index (load first)
2. `model-op-decomposition` — config → normalized op graph
2b. `fusion-analysis` — graph-level fusion opportunities (BW/AI lever); routes each to a
   donor fused-kernel or a new-fused-kernel task; cross-checks external impls/claims
   (vLLM, TRT-LLM, FlashInfer, authors' report, blogs) — code = oracle, claim = hint
2c. `model-roofline-analysis` — TOP roofline tier: whole-model, per-phase (prefill/decode),
   Amdahl-ranked plan; orders all required standalone work without low-ROI exemptions
2c2. `enablement-scope-discovery` — dependency-closure scan of the ACTUAL forward + backend +
   KV/memory-pool code to the sub-op leaf; enumerates ALL novel kernel families (across every
   subsystem, not just attention) + the runtime substrate; classifies routing/port/authoring;
   honest scope BEFORE the first bring-up (catches second families like DSV4 MHC + the infra layer)
3. `kernel-capability-registry` — op → existing kernel contracts (+ donors, precisions)
4. `coverage-gate` — 100% covered? else route the gap to the new-kernel leg
5. `cpu-model-wiring` / `cpu-serving-integration` — source-faithful reference bring-up;
   missing functional paths may need authoring before a model profile exists
6. `accuracy-oracle` — bring-up parity, then full-shape/depth parity before optimization
6b. `model-profile-hotspots` — representative profile, rank by share*(1-floor/measured)
6c. `cpu-optimization-playbook` — complete every standalone kernel and fusion ledger; human review
6d. `cpu-serving-integration` / `accuracy-oracle` — native integration, dispatch and final real-weight/task checks
7. `peer-relative-roofline` — perf vs the donor running the identical kernel
8. `enablement-certificate` — machine-checkable pass/fail + PR-ready diff
9. `audit-and-prep-package` — **(final stage, user-gated)** execute ONLY on explicit user go-ahead after optimization & accuracy close: source-verified `eager == 0` wiring audit, fusion/>10% opportunity check, single self-contained no-fork plugin + default-ON launcher, adversarial unit parity + 3-node E2E A/B + `perf` attribution + full-set task signoff on the exact final binary, synced docs/charts/Q1-Q2-Q3 cards, and upstream PR-handoff map (without raising the PR)

Driven by the `model-enablement` agent.

## `shared/` — used by BOTH legs
- [audit-and-prep-package](shared/audit-and-prep-package/SKILL.md) — **final user-gated
  stage** (run ONLY on explicit user go-ahead after optimization/signoff close): source
  `eager == 0` audit, fusion/>10% check, single no-fork plugin + default-ON preset,
  unit parity + 3-node E2E A/B + `perf` + full-set task signoff on the exact final
  binary, synced docs/charts, and upstream PR-handoff map (no PR raised).
- [cheap-e2e-debug](shared/cheap-e2e-debug/SKILL.md) — choose a quick scored
  real-weight task for debugging and performance replay; bound investigation
  by its impact on the actual acceptance decision.
- `adversarial-self-audit` — PRE-SUBMIT gate for ANY reviewed artifact (gate/validator/parser/record/
  review-response): fix the vulnerability CLASS not the shown instance, validate by FALSIFICATION not
  confirmation, test adversarial cases through the FULL entry path, and apply provenance to your OWN
  claims (verify every "closed/all/validated/cited" against the artifact + real source before writing it).
  Stops the multi-round FAIL spiral where each round only patches the last counterexample. Run its
  checklist before handing anything to a reviewer.
- `establish-achievable-performance` — calibrate the node's achievable ceilings (step 0)
- `roofline-validation` — turn a throughput number into a pass/fail verdict
- `overhead-attribution` — split a slow run into KERNEL vs unoptimized-TORCH vs FRAMEWORK
  time EARLY (tagged env-gated boundary timers → op profiler → kernel-isolation vs the uPP
  roofline floor), so you fix the right layer and don't author a kernel that can't move
  end-to-end time. Refines `model-profile-hotspots`; feeds `kernel-feasibility-gate`.
- `runtime-config-tuning` — the FRAMEWORK/CONFIG lever: make already-optimal kernels reach
  their roofline via thread count/affinity, NUMA/SNC binding, TP-rank→domain map, prepack,
  dtype/ISA dispatch. Cheap, no-code, usually the highest-leverage first fix (a mis-set knob
  inflates the whole run). Triggered by `overhead-attribution` (kernel far from floor, isolated-fast).
- `compute-from-native-precision` — WHENEVER the checkpoint ships ANY reduced/packed precision
  (fp4/MXFP4/int4/int8/fp8/AWQ/GPTQ): compute DIRECTLY from the packed form, dequant fused in the
  GEMM — never materialize a widened (bf16/fp32) copy (not a load-time re-encode, not a per-forward
  temp). Precision-agnostic rule (generalizes "multiply straight from the MXFP4 nibbles"); fronts
  `quantization-amx-int8` + `weight-prepacking-brgemm`. Widening costs memory traffic, alloc
  overhead, and footprint for zero accuracy gain.
- `high-information-runs` — experiment design when the RUN is the bottleneck: cut NUM_RUNS
  (not run_cost) by making each expensive run a MULTI-ANGLE probe with a disposition matrix
  planned up front (one load → many answers; in-situ A/B + per-op sweeps; pre-screen cheap
  hypotheses off-line). Reduces serial cluster wait. Applies `overhead-attribution` probes at scale.
- `perf-proxy` — cut RUN_COST: iterate bottleneck-hunting + fixes on a DEPTH-reduced, FULL-WIDTH,
  real-config proxy (dummy weights, queue-free, ~1/N time) BEFORE any full-model run; confirm
  depth-aggregate effects + tok/s once on the full model. Shrink DEPTH not WIDTH (a narrow config
  mis-ranks perf). Pairs with `high-information-runs` (cheap runs × more-per-run).

The throughput thesis needs `throughput-enablement/` **plus** `shared/`.

## `kernel-optimization/` — NEW-KERNEL LEG (write/optimize a kernel)
For a coverage GAP (e.g. DeepSeek-V4 DSA indexer). Driven by the `cpu-optimizer` agent.
- `cpu-optimization-playbook` — orchestrator index for this leg
- `kernel-feasibility-gate` — MANDATORY before optimization: user-reviewed roofline
  walk-through + baseline microbenchmark; Amdahl sets priority, not exemption
- `kernel-authoring` — GENERATIVE: write a new kernel by adapting a donor (SGLang corpus
  map + LIBXSMM/TPP + oneDNN); load first when authoring, before the tuning skills
- `cpu-serving-integration` — MAKE IT RUN: wire authored kernels into the model's serving
  runtime (attention backend forward + paged KV-cache pack/unpack + metadata); ends at the
  proof deliverable (model runs + accuracy + roofline-vs-measured)
- `openmp-parallelization`, `cache-blocking-tiling`, `amx-vectorization`,
  `weight-prepacking-brgemm`, `quantization-amx-int8`
- `inter-kernel-fusion` — explore producer-consumer fusion during standalone work and recheck
  serving seams during integration; fused regions get their own correctness and cost model.
- `cpu-gemm-amx-bf16` — worked example composing the above

## Cross-cutting / org-reusable plug-ins (used by ANY workflow)
- `uarch-perf-probe` — **uArch Performance Probe (uPP):** standalone microbenchmark suite that
  CHARACTERIZES a CPU microarchitecture and emits `machine_constants.json` (compute peak per
  dtype, cache/DRAM BW ladder, NUMA/SNC BW matrix, roofline ridge, gather-stage crossover,
  thread scaling) with self-validation (freq-hygiene + ISA-dispatch + DCE-guarded timing).
  Converts "trust the priors" → "regenerate the priors on the real silicon" for an unseen uarch
  (e.g. a GNR follow-on), and refreshes/verifies them on a known part. Feeds
  `establish-achievable-performance`, `model-roofline-analysis`, and the `kernel-authoring`
  knobs. Runnable suite: `tools/uarch_perf_probe/`. No model/serving dependency — any agentic
  workflow can call it; this repo's DeepSeek-V4 workflow is the demo consumer.
