# CPU Enablement & Kernel-Optimization Playbook — Methodology

How a new model is brought up and made fast on Intel Xeon (EMR/GNR) CPUs: a **waterfall** of phases that
starts with discovery + provenance and ends with a running, accurate, roofline-validated model — orchestrated
by a **spine-leaf** set of skills, where **every phase is closed by a gate** so the output of one phase is
*trusted* before the next begins.

> This page defines the acceptance policy; `.agents/skills/` supplies the procedures. Prose is not executable
> enforcement: validator coverage must be demonstrated separately. A worked application is
> [kernel-pilot-performance.md](kernel-pilot-performance.md) (the DSv4-Flash DSA standalone-kernel results).
> The **Phase-1 "how-to"** — the staged way to optimize one kernel — is the
> [Standalone Kernel Optimization Playbook](standalone-kernel-optimization-playbook.md).

> ## ⛔ NON-NEGOTIABLE — consult this playbook step-by-step BEFORE any kernel-optimization implementation.
> Every kernel/op optimization pass **must** walk the Phase-1/Phase-2 kernel rules below *before* writing code
> and **bear them in mind throughout**. In particular, before an implementation starts, confirm on paper:
> (1) the op's **regime at the target M** (compute vs BW, using the matching ceilings); (2) that the compute
> path is **C/C++**, authored or an optimized native library, with measured ISA/tiling/threading/packing
> and fusion choices; (3) the plan is **adaptive in M** where measurement warrants it; (4) end-to-end ROI
> ranks work but never exempts a standalone kernel from optimization; (5) **dispatch-provenance**
> will prove zero eager ops in the hot chain. Skipping this walk is a process defect, not a shortcut.

## Canonical acceptance policy

This section is the single authority for phase order, standalone completion, precision and performance
math in both legs. Dependent skills reference it rather than define competing rules. Historical results
are evidence for their recorded configuration, not permanent ceilings or exemptions.

### Phase boundaries

1. **Discovery:** bind the source numerical contract, complete op/fused-op graph, actual shapes,
   dispatch branches and target hardware. Start with the infrastructure gate below; calibrate and
   agree on the operating points and review gates.
2. **Correct reference / bring-up:** establish a source-faithful runnable path and correctness fixtures.
   Temporary Python/torch fallbacks are allowed only here and as retained oracles. If a missing op prevents
   execution, implement its minimal source-conformed path before demanding a full-model profile.
   Mark unmeasured costs unknown; synthetic bypasses are not performance or correctness acceptance.
3. **Standalone optimization:** every kernel must meet the completion requirements below. Rank by ROI,
   but low end-to-end share is not permission to skip a kernel. Review this phase before production
   integration; an early diagnostic model run is not that integration or a completion claim.
4. **Serving integration:** wire accepted kernels one at a time, prove actual native dispatch and
   preserve state/request identity. Realize the recorded producer-consumer fusion and layout opportunities;
   any resulting fused kernel re-enters standalone correctness and performance acceptance.
5. **Final validation and approval:** validate real-weight numerics/task accuracy, measured end-to-end
   performance and evidence completeness. Existing human review and tolerance approvals remain required.

### Mandatory startup infrastructure gate

At the start of either workflow leg, frame the KPI (Xeon request batch 1..64, latency/throughput
points), then **discover actual infrastructure before choosing a node, TP count or parallel wave**.
This is deployment-resource discovery, distinct from `enablement-scope-discovery`'s model-code walk.
Historical profiles and site-specific kickoff notes are candidates to verify, not live availability.

**1. Discover and record a timestamped inventory.**

| Area | Required observations |
|---|---|
| CPUs | Eligible node classes, ISA support, sockets, physical/SMT cores, NUMA/SNC topology, RAM per domain, current allocations; calibrated bandwidth/compute profiles or explicit calibration gaps |
| GPUs | Eligible types/counts, VRAM per device, device partitioning/MIG if applicable, interconnect/topology, driver/runtime compatibility and permissible TP layouts |
| Scheduler | Accessible partitions/accounts/QoS, job/array/concurrency limits, wall limits, pending/running allocations, reservations and GPU request mechanism |
| Storage | Actual mount type/locality, free space/quota, checkpoint/cache locations and revisions, staging capacity, shared-reader bandwidth constraints; `/scratch` is not proof of local storage |
| Software/access | Python/framework/plugin revisions, compiler/native libraries, CPU ISA dispatch support, GPU/container/collective stack, offline caches and model-access availability; never store credentials |

Use read-only scheduler queries first (for example `sinfo`, `squeue`, `scontrol show partition/node`,
and permitted account/QoS queries). Probe `lscpu`, `numactl --hardware`, GPU inventory/topology,
mounts and software on the relevant node class, **not just the login host**. Use short, explicitly
budgeted allocations when compute-node probes are required. No unauthorized SSH, GPU use or
benchmarking on login/shared unallocated resources. An inaccessible required fact is unknown, not zero.

**2. Budget before allocation or loading.** From the actual source/config/weight inventory, account
for resident weights, load/prepack transients, KV/state caches, activations and capture buffers.
Compute the peak per CPU NUMA domain and per GPU rank; never assume total bytes divide evenly by TP.
Budget separately for widened oracle-only fixtures, disk staging and container pulls. Preserve native
production checkpoint precision. Record TP divisibility/replication constraints, compatible collectives
and the minimum resource configuration that fits with justified headroom. Early hardware/calibration
probes need their own small budgets; they do not require a model run or a completed model calibration.

**3. Produce a resource-aware execution plan.**
- Map CPU correctness/bring-up, standalone sweeps, target-node performance, GPU reference capture
  and final accuracy shards to eligible resources. A portable check may use a compatible idle node;
  ISA-specific correctness and final performance still need the actual target capability/configuration.
- Co-plan independent CPU and GPU work; overlap it when dependency, memory and storage budgets permit.
  Select a legal GPU/TP configuration by fit, topology and expected completion time, not GPU count alone.
  Use the TP-consistent oracle path; an unavailable reference requires an approved alternative or a blocker,
  never silently reduced model depth or omitted parity.
- Define shard-to-job mapping, dependencies, concurrency caps, unique immutable outputs, retry/approval
  boundaries and monitoring before launch. Separate **loading slots** from **running engines**:
  stagger/rate-limit shared-checkpoint readers (CPU AND GPU), release a slot only after engine-ready
  confirmation, and do not infer storage capacity from idle node count.
- Minimize total enablement wall time, including queue, load and reference readiness, without competing
  experiments contaminating final performance measurements. Do not treat every idle node as automatically
  eligible or every independent compute job as an independent storage reader.

**4. Refresh and reconcile before every submission/retry.** Recheck availability, quotas, storage
capacity and outstanding job identities. A snapshot is not a reservation. After allocation/queue wait,
verify the actual assigned CPU/GPU IDs, topology, memory and software before loading. If they differ
from the plan, re-budget/replan; renew affected audits/approvals rather than relabel old evidence.
If submission outcome is ambiguous, reconcile with the scheduler before resubmitting.

**Required evidence:** timestamped `inventory` and `execution_plan` artifacts with raw probe/queue
sources, selected resource identities, budgets, concurrency limits, freshness policy and blockers.
Bind selected hardware/runtime manifests to the phase plan's identity. The discovery
`infrastructure` adapter must validate both artifacts and report zero `missing`, `stale` and
`overcommitted` obligations; a missing check or input blocks the executable gate.
Freshness is evaluated against the relevant plan/submission/allocation event, not today's wall clock
when replaying historical evidence. The launch adapter performs the live refresh; the certificate
checker does not reserve nodes or guarantee future availability. Source/site-specific probe validation
must be implemented and reviewed before claiming a real infrastructure PASS.

Complete the discovery prefix before model/proxy/oracle jobs; only the budgeted discovery/calibration
probes above precede it. Keep its adversarial audit explicit: try a stale queue snapshot, an unsupported
TP layout, an underestimated per-rank peak and simultaneous shared-storage readers. The
[high-information-runs procedures](../.agents/skills/shared/high-information-runs/SKILL.md) supply the
wave/placement details; local process recovery is not a substitute for Slurm reconciliation.

### Every phase exits through an adversarial audit and executable gate

At discovery, reference bring-up, standalone completion, integration and final validation:
1. Try to falsify the phase's result: missing branches, wrong source/config/operands, invalid numbers,
   unmeasured assumptions and misleading performance targets. Exercise positive and negative controls.
2. Check alignment with **best demonstrated Xeon model performance at request batch 1..64**:
   retain B1 latency and declared throughput points, source correctness, complete native standalone
   optimization and fusion exploration. Low model ROI affects priority, never kernel coverage.
3. Record the audit against the exact evidence manifest, with findings, resolutions and supporting
   artifacts. An unresolved finding blocks phase acceptance. A loss/neutral result may resolve an
   optimization proposal honestly; it does not excuse a failing correctness or coverage requirement.
4. Run [enablement_gate.py](../plugin/validate/enablement_gate.py) with `--through` for that phase.
   It replays all required prefix checks and their negative controls, verifies source/artifact identity,
   and rejects incomplete evidence. Do not advance on a narrative PASS or an old certificate.

The [executable contract and commands](../.agents/skills/throughput-enablement/enablement-certificate/SKILL.md#executable-phase-exits-and-final-certificate)
define the independently approved plan, source-faithful replay adapters, evidence and approvals.
Every phase requires a bound self-audit; standalone and final additionally require external human
approval. A self-audit supplements tests and approval, never substitutes for them.
Before a new model has reviewed adapters/complete evidence, the correct result is BLOCKED.
These checks enforce acceptance; they do not establish universal optimality or implement scheduler
restart/resume orchestration.

For automation, use the
[local phase recovery runner](../.agents/skills/throughput-enablement/enablement-certificate/SKILL.md#local-failure-restart-and-approval-handling):
one owner, persistent bounded attempts, explicit restart, immutable accepted reports and an approval
pause that launches no checks. Restart revalidates the entire evidence prefix; never adopt a partial
PASS or blindly relaunch while an earlier child owns the lease. Model/Slurm launch recovery remains
a separate acceptance-rehearsal check, not something local subprocess tests establish.

For distributed dummy parity, use the
[TP-consistent shared checkpoint path](../.agents/skills/throughput-enablement/accuracy-oracle/SKILL.md#tp-consistent-shared-checkpoint-path).
Generate one source-reviewed global fixture and let normal checkpoint loaders shard it; rank-local
dummy RNG is restricted to TP1. Bind captures to the same checkpoint and explicit input IDs, compare
the complete declared layer/logit inventory, and keep oracle-only fixtures separate from native
production precision and real-weight task accuracy. CPU loader tests do not replace a model's GPU gate.

### Standalone completion

- **Every compute kernel is C/C++**, either authored or an optimized native library. Python may orchestrate
  and test it; an eager multi-op replacement does not satisfy native kernel coverage. Verify the binary
  and actual dispatched implementation, not just the wrapper language.
- Define the source-derived domain: shape/M/KV ranges, layouts, distributions and dispatch branches.
  Perform measured sweeps of applicable ISA/intrinsics, algorithm, tiling, threading, packing,
  reduced-precision movement and fusion choices. Include producer-consumer fusion and shared operands.
  AMX and fusion are candidates to test, not compulsory choices when another native path measures better.
- Preserve source-conformed correctness and a no-regression floor against the same-contract baseline
  across the declared domain. Use at least three independent process samples, order-varied comparisons,
  median plus spread, and source/build/config/input identity. Unresolved noise is not proof of a tie.
- Record each opportunity as **adopted**, **measured loss/neutral**, **not applicable with evidence**, or
  **unresolved**. An unresolved applicable standalone opportunity blocks an unqualified "fully optimized"
  claim. Integration-only opportunities retain an owner and block final closure until dispositioned.
- A threshold pass is necessary where specified, but never sufficient for completion. Report **best
  demonstrated within the declared search/domain**, the tested alternatives and remaining limits;
  neither C/C++ nor a percentage proves a universal "best possible" implementation.

### Precision contract

- Preserve the original model's storage, compute, accumulation and intermediate-rounding semantics,
  including QAT boundaries. Higher precision is not automatically more correct.
- Keep native reduced/packed weights in production. Prepack without widening the whole tensor;
  decode to a supported compute dtype inside the kernel in bounded tiles when necessary. A widened
  reference-only fixture must be explicitly labeled, capacity-budgeted and excluded from production
  coverage and performance acceptance.
- Explore reduced-precision movement for weights, activations, KV and intermediates where legal.
  Include scales, conversion, packing and reuse costs in measurements. Additional lossy reductions
  require explicit accuracy-budget approval and numerical/task validation before promotion.
- Lossless storage conversion proves only value preservation over its tested domain. It never waives
  validation of the consuming kernel, accumulation order, intermediate rounding or serving behavior.

### Performance math and target selection

Use consistent units and the actual compute dtype/ISA and memory level:

```text
AI = FLOPs / bytes
ridge = compute_rate / bandwidth
floor_time = max(FLOPs / compute_rate, bytes / bandwidth)
efficiency = floor_time / measured_time
recoverable_share = measured_share * (1 - floor_time / measured_time)
```

The recoverable-share expression is an estimate for non-overlapped work, not causal attribution.
Confirm end-to-end gains with controlled A/B measurements. Reject non-finite/nonpositive evidence;
if measured time beats the modeled floor, investigate the model/measurement instead of clamping it.

**Default BW roofline = true cold DRAM bandwidth (`buffer ≥ 3×` total LLC, bounded by datasheet wire peak `channels × MT/s × 8 B`).**
Never use an L3-polluted microbenchmark (such as a `192 MB` Triad on a `640 MB` LLC server) as a DRAM
ceiling. Score all BW-bound kernels against true DRAM BW by default, and explicitly tag kernels whose
working set fits inside LLC as **`L3-assisted`** rather than inflating the DRAM denominator.

Publish separately:
- **Idealized bound:** theoretical or resident-probe compute plus relevant bandwidth, with assumptions.
  A resident-tile rate is not automatically achievable by a full streamed kernel.
- **Analytical achievable estimate:** source-derived workload mapped to sustainable hardware rates,
  with explicit precision, reuse, fusion, dependency and utilization assumptions. Publish sensitivity
  ranges for uncertain terms. Hardware calibration or short targeted microbenchmarks may refine the
  inputs; running the full model is not a prerequisite for deriving or publishing this estimate.
- **Calibrated achievable target:** supported by matched shape, dtype, locality, threading, cache regime
  and operation-specific measurements/costs. A best-observed library result is a provisional baseline,
  not proof that no better kernel exists. A low rate alone does not identify the bottleneck.

Set thresholds against the justified target before evaluating a candidate. Both agreed absolute and
peer-relative checks remain required where applicable; a slow donor cannot waive an absolute failure.
An unavailable donor/target is missing evidence, not a pass; any alternative acceptance route needs
explicit approval. For serialized op classes, sum their time budgets; for overlapping/fused work,
model the actual dependency/resource schedule rather than assuming either a sum or a maximum.

### Matched end-to-end target publication

Publish a separate prefill and decode analytical target for each measured deployment, or explicitly mark
**achievable target pending** with the missing evidence. A historical estimate or a hardware-only
bound cannot silently fill a missing workload model. Label analytical estimates as predictions,
not measured ceilings or proof of optimality. A ratio to an estimate must be labeled as such,
not certified efficiency. README and detailed pages must use the same data and versioned chart.
Regenerate the raster before running the filename bumper/manifest update; do not overwrite
newly registered image bytes under the same name afterward.

- Bind each target to source/checkpoint, request batch, forward/chunk shapes,
  context/decode lengths, precision, threads, CPU sets, NUMA placement and replica count.
  Bind input-dependent observations to input IDs; label assumed routing distributions separately.
  Distinguish batch per replica from aggregate socket concurrency, and phase-forward throughput
  from complete-request throughput, TTFT/ITL and steady-state rates.
- Calibrate the actual resource allocation concurrently. Two replicas sharing a NUMA domain
  share its bandwidth; three replicas on distinct domains each stream their own weights.
  Neither replica count nor the fraction of allocated cores proves linear bandwidth scaling.
  Aggregate logical work over the common wall interval, not the sum of isolated peak rates.
- Derive parameter/scale layouts from the checkpoint and source. Use existing per-layer routing
  observations when applicable; otherwise model explicit routing scenarios and their sensitivity.
  A historical expert count may be a labeled scenario, not a claim about the current inputs.
  Do not require a costly model load just to replace a transparent analytical assumption.
  Active packed weight
  bytes are a logical traffic model, not measured DRAM transactions; account for cache reuse,
  repeated reads, scales, conversion, KV and activation traffic.
- Use short targeted microbenchmarks only where sensitivity analysis identifies a material
  uncertainty. State which model parameter the probe will refine before running it. Full-model
  performance runs validate predictions or investigate discrepancies; they do not define the
  analytical target from the implementation being judged and are not a roofline-publication gate.
- If diagnostic runs are justified separately, keep clean timing separate from profiler/counter/routing runs, preferably using
  the same resident model. Check identical generated work and state. Inclusive nested profiler
  times must not be summed; exclusive CPU time across threads is not elapsed wall time.
- Build the mixed-op budget from source-derived work and applicable resource rates.
  A large-square warm BF16 GEMM is not calibration for packed small-expert GEMMs, gathers,
  recurrence or dispatch: any transfer of that rate is an assumption, with sensitivity reported.
  Model conversion, recurrence and dispatch separately where material. Unmodeled terms must be
  listed as exclusions, not silently zeroed; an incomplete subtotal is not a full-model estimate.
  Never replace the work model with an arbitrary percentage recoverable from current runtime.
- Retain raw samples, independent process identities, ranges and calibration age. A new
  calibration against an older run is a cross-run model until conditions and workload are
  reconciled; do not silently relabel it as a target measured with that older run.

---

## 1. Spine-leaf structure

The method is **not** a monolith. A thin **spine** (two orchestrators) *routes* a target through a library of
**leaf** skills, loading each only when its trigger condition is met and gating every step against the
measured roofline. The spine decides *which* technique and *in what order*; the leaves *do* the work.

![Spine-leaf structure: two orchestrators route a target through leaf skills, each roofline-gated](https://bharat-kaul.github.io/sglang-cpu-opt/images/c6175672e5611ca4aede7d69ac1cb9c8e20d281444e1c734b68339cc68e3b483/docs/spine-leaf-slide_v2.png)

<details><summary>Same structure as a Mermaid source graph</summary>

```mermaid
flowchart TD
    subgraph SPINE["SPINE — orchestrators (routing + phase order + gates)"]
      MEP["model-enablement-playbook<br/>(throughput leg: wire a model from EXISTING kernels)"]
      COP["cpu-optimization-playbook<br/>(new-kernel leg: write / optimize a kernel)"]
    end
    subgraph DISCOVERY["LEAVES — discovery & decomposition"]
      D1["enablement-scope-discovery"]
      D2["model-op-decomposition"]
      D3["fusion-analysis"]
      D4["model-profile-hotspots"]
      D5["model-roofline-analysis"]
    end
    subgraph AUTHOR["LEAVES — author & optimize (ordered, roofline-gated)"]
      A0["establish-achievable-performance"]
      A1["kernel-authoring (donor-first)"]
      A2["openmp-parallelization"]
      A3["cache-blocking-tiling"]
      A4["amx-vectorization / cpu-gemm-amx-bf16"]
      A5["weight-prepacking-brgemm"]
      A6["quantization-amx-int8"]
      A7["inter-kernel-fusion"]
      A8["sub-numa-clustering / runtime-config-tuning"]
    end
    subgraph GATES["LEAVES — gates (integrity)"]
      G1["kernel-feasibility-gate"]
      G2["coverage-gate"]
      G3["roofline-validation"]
      G4["accuracy-oracle / f4_acceptance"]
      G5["adversarial-self-audit"]
      G6["enablement-certificate"]
    end
    MEP --> DISCOVERY
    COP --> AUTHOR
    DISCOVERY -->|genuine gap| COP
    AUTHOR --> GATES
    GATES -->|pass| MEP
```

</details>

- **`cpu-optimization-playbook`** — the *new-kernel* leg: write/optimize a kernel; routes it through
  establish-achievable → parallelize → tile → vectorize/AMX → prepack/BRGEMM → quantize → fuse, each gated by
  the roofline.
- **`model-enablement-playbook`** — the *throughput* leg: wire a whole model from existing kernels; its
  `coverage-gate` hands any genuine kernel gap to the new-kernel leg via the `cpu-optimizer` agent.
- **`shared/`** leaves (roofline-validation, establish-achievable-performance, perf-proxy, runtime-config-tuning,
  overhead-attribution, adversarial-self-audit, compute-from-native-precision) are used by both legs.

---

## 2. The waterfall — phases, in order

### Evidence and investment checkpoints

- **Capture before spending another model load.** Save actual operator inputs,
  masks, outputs and source/build identities; replay geometry and numerical
  hypotheses cheaply. A query-count sweep is not a serving batch sweep.
- **Pair partial accuracy by question identity.** Compare the same completed
  IDs against both the fresh matched baseline and historical CPU/GPU results.
  Publish recoveries, regressions and invalid answers; percentages from
  different partial subsets cannot establish a gap.
- **Reuse a resident load, not contaminated state.** A bounded performance
  panel can follow accuracy in the same engine if warmups, scheduler/plugin
  resets, input/cache anchors and forward schedules are explicit. Separate
  clean timings from intrusive captures. Report paired estimators and process
  spread; five generated tokens do not establish sustained decode.
- **Keep closure separate from promotion.** A correctness-screened candidate
  can have a worthwhile scoped gain yet not justify native integration and
  selector maintenance. Retain its losses and final disposition; do not label
  it a generic improvement or certify a future port using its old accuracy.
- **Prove domain fit through loading as well as inference.** Checkpoint bytes,
  resident model bytes and load-time page-cache/temporary bytes differ.
  Node-wide free memory does not guarantee capacity under strict NUMA binding.
  Save raw RSS/HWM/swap/locality and domain anonymous/file/free memory *before*
  rejecting a run. Gate the first replica before loading the remaining replicas.
- **Measure socket scaling, never multiply it into existence.** Extra domains
  can host concurrent replicas; that is aggregate throughput, not lower
  single-request latency. Compare viable replica counts on both platforms over
  common intervals. Failed/warmup-only runs supply no speedup bar.

These checkpoints were exercised by the
[C4 serving campaign](https://github.com/bharat-kaul/sglang-cpu-opt/blob/042756fe2a7c11185a5b58fcc51b0f8dee907e23/docs/dev/DSv4-serving-screen-401145-findings.md) and
[GNR/EMR measurement attempts](https://github.com/bharat-kaul/sglang-cpu-opt/blob/042756fe2a7c11185a5b58fcc51b0f8dee907e23/docs/e2e-wall-time.md#gnr-versus-emr-real-weight-comparison-and-socket-scaling).
These pinned experimental records are evidence, not production-code promotion.

### Phase sequence

Each phase has a **purpose** (what it accomplishes), a **method** (how), and a **closing gate** (what makes
its output trusted). The order is strict: a later phase may not start until the prior gate passes.

```mermaid
flowchart LR
    P0["Phase 0<br/>Discovery &amp; Provenance"] --> P1["Phase 1<br/>All kernels in optimized C/C++<br/>(standalone, roofline, parallel wave)"]
    P1 --> RV{"⛔ Phase-1 exit<br/>PAUSE FOR REVIEW"}
    RV --> P2["Phase 2<br/>North-Star end-to-end<br/>WALL TIME"]
    P2 --> P3["Phase 3<br/>Accuracy sign-off<br/>(correctness → perf → task)"]
    P3 --> CERT["Enablement certificate<br/>(runs + accurate + roofline-vs-measured)"]
```

### Phase 0 — Discovery & Provenance

- **Accomplishes:** a trustworthy map of *what* must be built — the model's **dataflow graph** (not just an op
  *list*): every op **and fused op** as a **node**, plus the **edges** (producer→consumer), the **operands
  shared across nodes** (e.g. a KV cache or a compressed representation read by several ops), the **per-edge
  dtype/layout flow** (what each op actually *receives* from its producer), each node's **scaling dimension**
  (what makes its cost grow — batch / seq / top-k / experts), and the **architectural *intent*** of each
  sub-graph (e.g. a cheap low-precision *filter* feeding a precise *consumer*). Plus per-op shapes/dtypes, the
  knobs (batch/token **M**, KV-cache **S**/topk/page), the dynamic dispatch branches, and a **provenance
  binding** of every future kernel to the published source op at a pinned revision.
- **Method:** `enablement-scope-discovery` + `model-op-decomposition` + `fusion-analysis` read the *actual*
  model/reference (not assumptions); shapes are captured from a real run, never config-inferred. The
  **dataflow graph (nodes + edges + shared operands + intent) is verified against the EXTERNAL reference
  architecture** (the paper / official repo / reference kernels), not inferred from config or our own port — a
  composite mechanism (e.g. a sparse-attention sub-graph: compress → index → select → attend) is only understood
  once its stages and their hand-offs are confirmed against the source design.
  `model-profile-hotspots` + `model-roofline-analysis` rank the work by ROI and bound class.
- **Gate (trust):** **graph-/shape-provenance gate** — a kernel target is admitted only with captured shapes +
  dtypes + the source-op contract (storage/compute/accumulator dtype, intermediate rounding, mask/sink,
  output boundary, state) **and its place in the externally-verified dataflow graph** (what produces its
  inputs, what consumes its outputs, which operands it shares, what dimension it scales with). *A
  config-inferred shape — or a kernel scoped in isolation from its verified graph context — is flagged
  UNVERIFIED and cannot carry a perf claim.*
- **Gate (trust): UPFRONT VNNI-PREPACK vs. CONSUMPTION-PATH AUDIT (before first forward).** Because CPU
  enablement blanket-VNNI-packs `LinearBase` weights at load (`UnquantizedLinearMethod`), grep the target
  model class during Phase 0 for every direct `.weight` consumer (`torch.mm`, `F.linear`, `einsum`,
  `conv1d.weight.view`, or custom kernels that bypass `quant_method.apply`) and emit a per-weight
  `(consumer_path, expects_vnni_or_row_major)` table in the scope manifest. Exempt every row-major consumer
  using a **structural** predicate (never `layer.prefix` alone — subclasses such as `ReplicatedLinear` do
  not store `self.prefix`) and place a **fail-closed runtime assertion** at the consumer call site. *(Promoted
  upfront from §5 Rule 3 after recurring across DSv4 `wo_a`/`wkv_gate` and Nemotron-Cascade-3
  `conv1d`/`NemotronHMoE.gate`.)*
- **Gate (trust): REFERENCE+ORACLE HANDSHAKE — bind the source BEFORE porting; validate anchors BEFORE acceptance.** Establish the two
  correctness anchors *up front*, so every op is ported against an authoritative contract and a frozen
  per-layer target from day one (not reverse-engineered after an accuracy miss). The ordered handshake:
  1. **Authors' reference = PRIMARY provenance.** Locate the authors' reference inference code
     (`inference/model.py`+`kernel.py` / `modeling_*.py` / released paper code), pin its path/commit, and make
     it a **required input** to decomposition alongside the config + framework model class. Extract each op's
     **numerical contract** (dtype at each stage, QAT round-trips, norm scope, RoPE direction/convention, scale
     factors, mask, routing kind). Port to **match** it — *"numerically exact / higher precision" is a BUG when
     the model is QAT-trained for a lower precision.*
  2. **Compare the GPU oracle (the framework stack you'll run) AGAINST that reference** — op-level torch
     transcription + the oracle reproducing published accuracy via a trusted path (the reference often needs
     special deps and may not run end-to-end, so this is usually op-level, not a full reference run). If the GPU
     oracle itself deviates from the reference, resolve that **first** — else "CPU matching the GPU" silently
     inherits the GPU's deviation.
  3. **Only if they match, RUN the GPU implementation to produce the frozen anchors:** **(a)** certify it hits
     the **published accuracy** on the right checkpoint+protocol (this certifies the oracle *before* it judges
     task claims; use the explicitly approved matched-reference route when no applicable published score
     exists); **(b)** capture **per-(layer, sub-op) fingerprints** (logits/tensors) once, reused for later
     CPU A/Bs.
  4. **Before porting EACH op, read the reference op and match its contract;** minimal reference bring-up
     may precede full-model capture if needed to run at all. It is not optimized acceptance. Validate the port against the
     reference math (a cheap op-level `cos` on random inputs, **no model load**) — not only a self-oracle (a
     self-oracle derived from your own reading **inherits your blindspot**).

  **Capture-contract + comparison rules that make the fingerprints trustworthy** (learned the hard way):
  **(i)** a canonical capture contract — same TP degree, batch/seq, prefill chunking, **frozen token-ids**,
  identical named sub-op taps + layout convention (define which axis is "hidden"; how clustered streams flatten),
  greedy/teacher-forced, fixed seed; **request-BIND** the capture to the real prompt and **reject the
  warmup/dummy forward** (assert the embedding anchor). **(ii)** Discrete artifacts (expert indices, hash
  lookups, top-k selections) use **exact set-match, not cosine**. **(iii)** Per-layer cosine is **thresholded**
  (≈≥0.999 at bf16) at **sub-op granularity**, with first-divergence bisection on fail. **(iv)** The pass bar is
  the measured **noise floor** (GPU-vs-GPU run-to-run + version), on a **version-pinned** oracle — not 1.0.
  **(v)** Success = per-op cosine/exact-match vs reference **and** end-to-end published/peer accuracy;
  **top-1-vs-GPU is a LOCALIZER, not the success criterion** (it can stay flat as a cross-config artifact while
  accuracy is fine, or vice-versa). *(Cost moves EARLIER, not up: the GPU time + published-accuracy repro +
  layer-capture plumbing are paid once, up front, and reused. Had this handshake been a Phase-0 precondition,
  the DSV4 ~15-pt bug would have surfaced at port time, not after a multi-day arc.)*

### Phase 1 — All kernels in optimized C/C++ (the hard prerequisite)

- **Accomplishes:** every op/fused-op has a **C/C++ kernel (authored or optimized native library)**, each optimized across its knobs
  (full M-sweep + KV) **toward roofline**, with a published per-kernel roofline-target-vs-measured record.
- **Standing practice (exhaust in-phase + publish):** every legitimate **kernel-authoring** optimization for a
  kernel is **attempted in this phase** — not deferred, not left as a "could try." Attempt it, **measure it
  under the streaming methodology, and publish the result on the standalone-kernel page** — including a
  **measured loss**, which is a valid, first-class disposition (it closes the lever honestly so it is not
  re-proposed). *Example: sparse-attend's bf16-AMX lever was attempted in 3 configs, all measured slower than
  the fp32 donor, and that loss is published.* Only levers realized in the **serving path** (memory-traffic /
  dtype / layout) are handed to Phase 2; everything that lives **inside the kernel** is exhausted here.
- **Method (donor-first, parallel wave):** reuse an existing optimized primitive wherever one exists
  (OneDNN, ATen cpublas BRGEMM + VNNI pack, `at::bmm`, MKL, LIBXSMM) and author only the irreducible glue;
  author a net-new kernel when no donor covers the contract or measurements justify replacing its
  implementation/composition (`kernel-authoring`). The per-kernel
  optimizations are **independent work items → fan them out in parallel**, ranked by ROI. Apply techniques
  in order (parallelize → tile → vectorize/AMX → prepack → quantize → fuse), **re-running `roofline-validation`
  after each step** and classifying the regime (BW / compute / selection / dispatch / cache-resident) before
  assuming headroom. The staged how-to is the
  [Standalone Kernel Optimization Playbook](standalone-kernel-optimization-playbook.md).
- **Gates (trust), all required per kernel:**
  - **`kernel-feasibility-gate`** (before optimization): user-reviewed roofline + measured
    baseline → design go/no-go. Minimal functional reference bring-up can precede the profile.
  - **No-regression floor** vs the same-contract torch fallback at *every* M (faster or at worst a tie; else
    dispatch to the library path at that M).
  - **Fusion gate** — no avoidable intermediate DRAM round-trip (record the irreducible residual + why).
  - **Precision/BW gate** — preserve native packed storage and the source accumulation/rounding boundaries;
    a precision that changes the reference dtype is a *conformance decision*, not a free lever.
  - **`accuracy-oracle` / `f4_acceptance`** — per-op acceptance: output contract (shape/dtype/device),
    finiteness, run-to-run **determinism**, selection membership (`tie_eps=0`), and a *screened* continuous
    error vs a **source-conformed** oracle. (Thresholds are the human reviewer's to ratify → verdict is
    PARTIAL, never a silent PASS.)
  - **Transcendental rule** — a replaced `exp`/`erf`/`tanh` uses an industry-standard minimax, carries a
    **measured ULP** (≈1 ULP bar for exp, vs fp64 over the real range), guards the edge cases the approximation
    changes, and **keeps both** the exact-`libm` (bit-exact oracle) and approx variants for the E2E A/B.
  - **Standalone-kernel performance PAGE** (like [kernel-pilot-performance.md](kernel-pilot-performance.md)):
    per-kernel roofline + baseline + optimization + analysis, **streaming (cold-cache) headline latency**
    (flush ≥2× LLC; warm only as a labeled secondary), `objdump %zmm` ISA check + stated flags, honest
    regime verdicts ("at ceiling" is a valid outcome **only after a config sweep shows the bound doesn't
    move** — see [§4 rule 7](#4-per-kernel-performance-gap-ledger-model-agnostic)), replicated with the noisy column flagged.
  - **In-phase exhaustion + gap ledger** — every legitimate kernel-authoring lever is attempted, measured, and
    its outcome (win *or* measured loss) published; every kernel exits Phase 1 with a
    [gap-ledger](#4-per-kernel-performance-gap-ledger-model-agnostic) row whose owning phase is assigned (no
    un-triaged gap, no deferred in-kernel lever).

### ⛔ Phase-1 exit — PAUSE FOR REVIEW (the integrity checkpoint)

- **Accomplishes:** prevents a mis-aimed or under-validated Phase 1 from contaminating the whole E2E phase.
- **Method:** run the **adversarial self-audit** *yourself* first — conform every oracle/reference to the
  authoritative published source, validate by **falsification** (red-team unseen sibling cases through the
  *full* entry path, not confirmation), and apply provenance to your *own* claims (re-verify every
  "closed/all/validated" against the artifact + real source).
- **Gate (trust):** **human review ratifies policy/tolerances** — the executor never silently widens a
  tolerance, drops a case, swaps a comparator, or relabels uncertainty as parity. Do **not** auto-advance.

### Phase 2 — North-Star end-to-end wall time

- **Accomplishes:** the actual deployment metric — end-to-end tok/s at a chosen operating point — with each
  optimization's wall-time contribution attributed.
- **Method:**
  1. **Frame the KPI first (ask the user):** fix the operating point **(input S, batch B=M, output G)** +
     headline metric (throughput serving vs B=1 latency floor; default both).
  2. **Preserve the kosher baseline:** freeze the golden fingerprint, **tag** the baseline commit, make every
     optimization **env-gated default-OFF** so gate-off reproduces the baseline byte-for-byte. Clear the known
     systemic pathologies on the *baseline* (threads bound once at init, one rank per NUMA domain, no
     per-forward `set_num_threads`).
  3. **Integrate the authored kernels progressively — on the truncated `perf-proxy`.** The depth-reduced,
     full-width proxy is the integration *vehicle* (queue-free, ~`full/proxy`× faster): wire each authored
     kernel **one at a time**, env-gated default-OFF, with a per-toggle dummy-weight fingerprint gate, and
     record each wall-time delta **broken down into kernel / framework / dispatch** (via `overhead-attribution`)
     so every delta is bisectable to one op and the residual is *named*, not lumped. Predict full depth during
     iteration with the **two-depth linear model** `t(L) = t_fixed + L·t_layer` *per regime* (prefill/decode) —
     never naive `t_proxy/layers × full_layers`.
     - **Resolve every integration AMBIGUITY against the reference oracle — the way fingerprinting resolves
       correctness.** When the wiring is unclear (which op *form* does the serving path use? is attention MQA
       `k==v` or generic? is there a sink and where — numerator or denominator? what dtype/layout does the
       producer supply? does the kernel gather internally or take pre-gathered inputs?), **do not guess from a
       local scaffold** — a Phase-0 *validator* (e.g. a dense-reducible reference op) is often a simplification,
       not the deployment form. Consult the **two oracles**: the **reference source** (DeepSeek `inference/
       kernel.py` / `model.py`) for the op's *signature + semantics* (MQA/sink/gather/scale/dtype), and the
       **GPU per-(layer,op) capture** for the *parity gate* (diff the wired op against ground truth; first
       divergent layer localizes the bug). *Worked: the DSA sparse-attend CPU validator was generic gather-SDPA
       with no sink, but the reference `sparse_attn_kernel` (and the real serving attend) is **MQA `k==v` +
       per-head sink in the denominator + gather-by-top-k-indices** — wiring to the validator's form would have
       silently corrupted attention (the "zero-attention" bug class). The MHC sinkhorn/combine signatures were
       likewise *confirmed* against the reference `hc_split_sinkhorn` before wiring.* Oracle-for-ambiguity is a
       standing gate, not a one-off: an unverified integration assumption is as dangerous as an unverified number.
  4. **Carry forward the integration-class levers** surfaced during the standalone-kernel phase — memory-traffic,
     dtype, and data-layout wins that the kernel already supports but that are realized only in the serving path
     (e.g. a **bf16 KV cache**: numerically identical to what a bf16-rounding GEMM consumes, yet halves the
     dominant read and **amortizes across every op that reads that cache**, with the most leverage at decode
     M=1). Log each at discovery as a tracked Phase-2 lever (mechanism / amortization / expected delta /
     fingerprint-invariant gate / status), so it is optimized here instead of rediscovered later.
  5. **Address framework / dispatch overhead last** (after the kernels are in). With the authored kernels
     wired, the residual is the per-op **dispatch/framework tax** — OpenMP barriers, allocations, thread-pool
     rebuilds, lost affinity — attacked with **fewer/bigger parallel regions, bind-once-at-init, one rank per
     NUMA domain, prepack** (`runtime-config-tuning`). Doing it *after* kernel integration keeps the per-kernel
     attribution clean: a global config pathology otherwise masquerades as uniform per-op cost.
     - **Measure every integration delta with a HELD-FIXED A/B, never a sequential bisection — the instrument
       lies otherwise.** The only trustworthy integration number is **gate-OFF vs gate-ON with every other knob
       (mem-fraction, layers, batch, threads, affinity) held identical in the *same* job**. A **sequential
       per-op sweep** (toggle op1, measure; toggle op2, measure; …) silently drifts the scheduler/KV-pool/
       batching regime between points and manufactures **phantom regressions** — the baseline itself can swing
       3× from a config knob (`mem-fraction` 0.85→0.5 moved the torch decode 81→24) that has nothing to do with
       the kernels. *Worked (DSv4): a sequential bisection "found" a 4× `compressor`+`sinkhorn` decode
       regression and a 10× prefill regression (jobs 385956/386002); the controlled held-fixed all-kernels
       OFF-vs-ON (job 386039, mem-fraction fixed) showed the opposite — prefill **1.14×** and decode **1.03×**,
       i.e. neutral-to-positive. The regression was the measurement, not the kernels.*
     - **A tiny-per-call op "regressing" large is a tell for a GLOBAL pathology (or a measurement confound), not
       a slow op.** When bisection flags a trivial op (a 4×4 sinkhorn, a small compress window) with a big
       end-to-end hit, the op cannot *do* that much work — it is either perturbing global thread state
       (per-call parallel-region barrier: `at::parallel_for` spawning N threads for trivial work ~128×/decode)
       or the number came from an un-held-fixed sweep. **Fix the integration *pattern* once** (adaptive serial/
       coarse-grain below the grain-size floor; keep dispatch thread-pool-neutral — no nested `#pragma omp
       parallel`, no per-forward `set_num_threads`), **not** the kernel — and **re-confirm on a held-fixed A/B**
       before recording it. "Validate the instrument before you document the pathology."
  6. **Full-depth dummy-weight run — measure & attribute.** Once proxy iteration converges, run the
     **full-depth (all-layer) dummy-weight** model to *measure* the real wall time and **attribute it across
     components** (per-kernel / framework / dispatch, via the per-op pivot). This both **validates the two-depth
     extrapolation** and exposes any residual depth-accumulating overhead (allocator / thread-pool /
     cache-residency) to bisect. Only now is the headline tok/s final — then the real-weight accuracy sign-off
     (Phase 3).
- **MoE proxy mode-collapse guard (when the model is MoE).** A depth-reduced **dummy-weight** proxy's random
  router routes **degenerately** — it collapses the whole batch onto the *same* few experts, not the real
  learned distribution — which **invalidates both the wall-time and the correctness check** until fixed:
  batched-MoE decode cost tracks the **distinct-expert working set** (which grows with batch), so a collapsed
  router under-counts expert memory traffic and looks **falsely fast**, and a single-expert path hides the
  grouped-GEMM gather/scatter routing bugs. **Keep the real router/gate weights** (tiny — load them even with
  dummy *expert* weights), drive **varied tokens** (never one repeated prompt), match the real top-k/grouping,
  and **gate on the measured distinct-expert-per-batch histogram matching the real `E(distinct | B)`** (not 1,
  not all-N) before trusting any MoE perf or parity from the proxy. (See `perf-proxy`.)
- **The ceiling is the model-level throughput roofline (target measured tok/s ≥ 70–75% at *every* M).**
  Decode is memory-bound: `tok/s_roof(M) = M·BW / (W_active + M·KV_tok)`, where `W_active` = weight bytes
  read per step (**MoE-aware: active experts only**, at the checkpoint dtype) and `KV_tok` = KV bytes/token
  (KV dtype). Prefill is compute-bound → a separate `FLOPs/peak` roofline, so **split the ceiling by phase.**
  The **TPOT** (time-per-output-token) roofline is the same ceiling inverted per request:
  `TPOT_floor(M) = (W_active/M + KV_tok) / BW` — so batching amortizes `W_active` across `M` tokens (TPOT
  falls as M rises until KV_tok/BW dominates), and a **prefill TTFT** floor = `prefill_FLOPs / peak`. Both the
  wall-time (prefill FLOPs-bound) and TPOT (decode BW-bound) rooflines are rooted in **native-compute peak + BW**
  (gap-ledger rule 13) — low-bit experts/KV cut the *bytes* (`W_active`, `KV_tok`), they do not raise a compute
  ceiling the HW lacks. Plot `tok/s_roof(M)` as the **ceiling line** on the E2E progression chart; the
  measured-vs-roofline gap is **integration efficiency**, attributed by the per-op pivot (e.g. MoE ~47%,
  authored DSA+MHC ~25–30%). The roofline rewards memory-traffic levers directly — **bf16-KV halves `KV_tok`;
  fp4/fp8 experts shrink `W_active`; both raise the ceiling** — and at M=1 the ceiling is both LOW (weights read
  for one token) and hard to reach (overhead), so batching raises both the ceiling and the efficiency (DSv4
  ~26% at M=1 vs ~75% batched). The 70–75% headroom budgets non-overlap, dispatch gaps, and the authored-op
  slice (not pure weight-GEMM). **Execution loop:** integrate one kernel → measure wall-time + TPOT vs the
  roofline → attribute the gap (kernel / framework / **dispatch & parallelization overhead**) → clear the
  overhead (bind-once, fewer/bigger parallel regions, one rank per NUMA domain, prepack) → re-measure, so
  **every integration step updates measured-vs-roofline** until the 70–75% target holds at every M.
- **BOUND vs TARGET:** apply the [canonical formulas](#canonical-acceptance-policy). Resident-probe
  compute and streamed-GEMM observations have different meanings. A low rate alone does not prove
  memory boundedness; cache blocking alone does not prove resident-peak utilization.
- **REGIME IS OPERATING-POINT-SPECIFIC.** The weight-only approximation `AI = 2*M/elsize` gives
  crossover `M = ridge*elsize/2`; include activation/KV/scale traffic in the full model.
  Routed MoE uses per-expert token counts, not request batch. Sweep actual shapes and threads
  rather than declaring every CPU-serving op memory-bound or prescribing one thread rule.
- **NATIVE OPTIMIZATION IS REQUIRED IN EVERY REGIME.** Test supported ISA/intrinsics, tiling,
  packing, threading, double-buffering and fusion where applicable. AMX may help reach bandwidth
  by reducing compute/feed costs, but AVX or another native path can win at small shapes.
  Choose by source-conformed measurement, not an unconditional mandate to use AMX.
- **ROOFLINE HONESTY — publish the IDEALIZED ceiling AND the ACHIEVABLE time-budget; score against the latter.**
  A single `FLOPs/peak` (or `bytes/BW`) roofline is an **idealized upper bound**: it counts only the *modeled*
  resource (dense-GEMM FLOPs, or weight-streaming bytes) and implicitly assumes **every other op-class is free**
  — attention/sparse/indexer, norms/softmax, the fused-op residual (e.g. MHC), and all layout/dtype **glue**.
  That is rarely true: profile the phase and categorize wall-time **by op-class**. *Worked example — DSv4 prefill:*
  only **~40%** of wall-time is the AMX GEMM the 409 tok/s roofline models; **~60%** is glue (~26%), eager
  elementwise/attention math (~24%), and fallback matmul (~10%) the roofline assumes free — so "43% of roofline"
  **overstates the gap** and hides where it is. **Rule: publish TWO ceilings** — (1) the **idealized**
  single-resource roofline (loose upper bound), and (2) an **ACHIEVABLE time-budget roofline**
  using matched operation-specific targets and explicitly modeled extra costs. Sum time budgets only
  for serialized classes; model overlap/fusion separately. Time efficiency is **target time / measured
  time** (equivalently measured throughput / target throughput); the structural fraction is
  **idealized time / target time**. Attribute headroom before assigning it to GEMMs or glue.
  Chart both bounds/targets with their assumptions; provisional baselines are not ceilings.
- **COMPUTE-BOUND vs LATENCY-BOUND — and "DISPATCHED to a C kernel ≠ RUNNING at its roofline."** At small M a
  memory-bound op can sit far below its `bytes/BW` ceiling because the per-step **fixed cost** (kernel launch,
  parallel-region entry/barriers, non-overlapped tiny GEMMs, thread-oversubscription) dominates — it is
  **latency-bound by IMPLEMENTATION**, not by physics. Critically, **do not read "the op dispatches to a C/AMX
  kernel" as "the op is near its roofline"**: a C kernel at tiny M can run **1000×+ above its own floor**
  (DSv4 `moe.expert_apply`: 8 threads = 0.1 ms vs 120 threads = 5175 ms — a ~50,000× *threading* pathology; the
  kernel hits its floor only at the right thread count). So a decode that is "~88% dispatched-to-C" can still be
  **12–62× above the BW floor** (DSv4: M=32 = 12×, M=1 = 62×). **The latency gap is an OPPORTUNITY, not a
  ceiling** — and the fix is not only "bigger batch": it is **thread right-sizing** (parallelize across
  experts/layers, not within a tiny GEMM), **BRGEMM/grouped-GEMM** (one batched weight-stream vs hundreds of
  tiny per-expert launches), **dispatch reduction / graph-capture**, and **weight prefetch/overlap** — the
  Kimi-K3 single-stream levers that convert a latency-bound step into a BW-bound one. **Score ops by
  %-of-their-own-kernel-roofline (ms/step vs weight-bytes/BW), not by dispatch**; name the regime first; the
  mistake to avoid is anchoring an "achievable" estimate on the current latency-bound implementation (it hides a
  10×+ opportunity).
- **MoE roofline is SUB-LINEAR in batch — `W_active(B)` GROWS with distinct experts.** For sparse-MoE decode,
  `W_active` is **not constant**: more batch activates more *distinct* experts, so doubling B does **not** double
  the ceiling (DSv4: B=32→64 roofline 678→~840 tok/s, +24% not +100%, because `W_active` 40→~63 GB). Fit
  `distinct(B)=N·(1−(1−p)^B)` to a **measured** `distinct_experts(B0)` and carry `W_active(B)` through the
  `tok/s_roof(M)` formula; it saturates at all-N experts (then grows linearly again). **Never assume `W_active`
  constant for MoE**, and never read `distinct_experts` off a dummy-random router (it degenerates — see
  perf-proxy). *(This corrects the naive "batching amortizes a fixed `W_active`" reading above — the amortization
  is only partial for MoE.)*
- **VALIDATE recoverable headroom BEFORE authoring (cheap counterfactual ablation).** Don't build fused kernels
  on faith. In a **timing-only** run (dummy weights, depth-proxy — output correctness irrelevant), **no-op /
  pass-through the suspected-recoverable op-class** (glue copies → preallocated reuse; eager math → identity
  stand-in; fallback matmul → route to the kernel) and measure the delta: it is the **MAX** recoverable (you
  removed the targeted work). It bounds recoverable time only if downstream execution and scheduling
  remain comparable; changed routing/cache state invalidates that inference. Use it to prioritize designs,
  not to exempt low-share kernels or declare an achievable ceiling. Complement with env-gated **boundary timers** (wall-clock, to correct
  `self_cpu` over-weighting of many-call small ops) and gate each lever on the **Amdahl bound**
  `share·(1−floor/measured)`. (overhead-attribution + kernel-feasibility-gate + inter-kernel-fusion.)
- **A REGION-TIMER (or `self_cpu`) LEAF SHARE IS NOT A CRITICAL-PATH ATTRIBUTION — only a drift-robust
  counterfactual A/B is.** An op can accumulate large wall-region time yet contribute **~0** to end-to-end wall
  because it **overlaps/hides behind** other work (chunked-prefill pipelining, async kernels, the scheduler). The
  ONLY trustworthy attribution is: **change the one thing and measure END-TO-END wall**, in a **drift-robust**
  design — *one* engine load, **interleave** the A/B arms per rep (alternate order each pair), paired-median over
  many reps — so thermal/run-order drift (which can be larger than the effect, and which inverts if you run A
  then B sequentially) cancels. *Worked miss (DSv4 prefill mask): the `mla.b.mask` region timer read ~19% of
  prefill; we vectorized it bit-exactly (region 8.7s→0.25s, 35×, proven correct) — and the clean interleaved A/B
  showed **−0.2% (ZERO) end-to-end**. The region time was overlapped, not on the critical path. Two earlier
  numbers built on the same region-timer method (a "+7.3%" ablation that also changed attention semantics, and a
  "~275 achievable" estimate) were therefore unreliable and withdrawn.* **Law:** no lever is real until a clean
  interleaved counterfactual moves end-to-end wall; region-timer shares only *nominate* candidates to test.
- **ATTRIBUTE AT THE TARGET OPERATING POINT — recovery targets DIFFER by phase/batch.** The op-class whose
  overhead dominates is **operating-point-specific**, so attribute (and ROI-gate) at the point the deployment
  actually targets, not just the throughput point. Attributing only at B=32 under-weights the B=1 decode
  fixed-cost levers that define the Xeon low-batch value. *(But weight these nominations by the counterfactual
  rule above — a large region-timer share at the target point is a candidate to A/B-test, not a proven lever;
  DSv4's "mask ~19% at B=32" looked dominant and tested to 0%.)* Pairs with the model-enablement
  **FRAME-THE-KPI-FIRST** rule: the target S/B/G decides which attribution — and thus which candidates — matter.
- **DISPATCH-PROVENANCE & WIRING-CHAIN audit (a kernel that EXISTS is not a kernel that RAN).** Unit parity
  proves a kernel is *correct*, not that the serving forward *dispatches* to it — a hot-path op can silently
  stay an **eager-torch reimplementation** (einsum / per-token Python loop) that **bypasses** an authored C/C++
  kernel that already exists (even one with a ready wrapper). The mandatory audit: **(a)** treat the op inventory
  as a **graph** (nodes + dtype/shape/layout edges = the seam map, so kernels are authored *fused*, not
  isolated-then-glued); **(b)** instrument the hot forward so every op logs which impl ACTUALLY RAN —
  `c_kernel` / `torch_op` / `eager` — and **gate: assert ZERO `eager` ops in the hot chain** (each eager op in
  the hot path is a DEFECT ticket, not a note — promote the `overhead-attribution` kernel/torch/framework tag of
  a hot-path non-`c_kernel` op to a FAILING gate); **(c)** registry-vs-dispatch cross-check — for every authored
  kernel, assert the serving path CALLS it (runtime dispatch counter) — *a kernel that exists but is never
  dispatched = a WIRING GAP, surfaced loud*; **(d)** end-to-end dispatch proof + A/B vs the eager oracle, not
  just unit parity. *Worked miss (DSV4): decode was ~46 s/step and weeks of profiling/feasibility-gating treated
  it as "author/wire a kernel" — the real cause was the serving forward reimplementing DSA/attention in eager
  torch while the fused `indexer_logits.cpp`/`indexer_topk.cpp`/`sparse_attend.cpp` kernels sat un-dispatched
  (one had a ready wrapper never called). A 1-shot dispatch-provenance trace at bring-up replaces that whole
  arc.* **Law:** *a kernel is done when the serving forward is PROVEN to dispatch to it and no eager op remains
  in the hot chain — not when it exists and passes unit parity.*
- **MULTI-DOMAIN (SNC / CHIPLET) PARALLELISM, ADAPTIVE THREADING & NATIVE-ISA PRECISION BRIDGING (architecture-agnostic):**
  On multi-domain CPUs (`N_domains` memory/cache domains, often fixed in BIOS), never span one OpenMP pool across domains (pin physical cores strictly inside 1 domain with `--membind`). Pick **largest head-divisible `TP`** (`1 rank / domain`) for low-batch latency (`B = 1..4`), and **`DP(N_domains)`-Attention (`TP=1`, zero attention all-reduce) + `EP(N_domains)`-MoE** across **all `N_domains` domains** for high-batch throughput whenever `E % N_domains == 0` — engaging 100% of memory channels even when `H % N_domains != 0`. Inside C++, keep global `OMP_NUM_THREADS` tuned for narrow-head ops and expand wide MoE loops via batch-adaptive `#pragma omp parallel num_threads(op_nt)` (serial below grain floor; SIMD dot microkernel for `rows ≤ 4` instead of underfilled matrix tiles). When the CPU lacks native matrix instructions for a checkpoint's reduced precision (e.g., FP8), watch for the **software-unpack trap** hiding generational DRAM-BW gains — bridge it via **group-scaled (`1×G`) W8A8 on native INT8 matrix units** (accuracy-gated) or **lossless native-precision `DP+EP`** when per-domain RAM fits. Always sample live loaded `cpufreq` rather than trusting scheduler feature tags (`notrb`). *(See `runtime-config-tuning`, `openmp-parallelization`, `quantization-amx-int8`, `amx-vectorization`.)*
- **Gate (trust):** per-toggle **dummy-weight fingerprint** stays invariant (perf transform, not a numeric
  change); **dispatch-provenance = zero eager ops in the hot chain + every authored kernel proven dispatched**;
  the full-depth run validates the extrapolation; the roofline+pivot report pair is emitted.

### Phase 3 — Accuracy sign-off (correctness → perf → task, in that order)

- **Accomplishes:** proves the fast CPU build is *numerically faithful*, then *task-accurate*.
- **Method:** per-layer **parity** vs the reference oracle (real weights, one short prefill) is the first
  correctness gate; on the dummy proxy the guard is the optimized-vs-reference A/B on the same input; **task
  accuracy** (real weights, full generation) is last. The task sign-off has two legitimate routes —
  **(A) reproduce the published card number** or **(B) CPU-vs-GPU equivalence on a short benchmark** — surfaced
  as a **user decision** (cost vs external-validation tradeoff), never silently chosen.
- **Gate (trust):** golden per-op parity + full-model re-diff; an optimization becomes the default only after
  it passes both. `enablement-certificate` records runs-end-to-end + accuracy-parity + roofline-vs-measured.
- **COMPARATOR-PROVENANCE (mandatory before any "we're at X vs published Y").** A published number is a
  **claim**, not a motivating given, until you open its authoritative source and bind Y to
  `{exact checkpoint VARIANT, HF revision hash, eval harness + protocol (shots/extraction/generation-budget),
  the specific table cell}`. If any differ from what you ran, the comparison is **NOT apples-to-apples** —
  label it so until reconciled; never write the exoneration ("the gap is the harness, not the port") before
  the binding. This is symmetric to pinning a kernel's donor source op, applied to the EVALUATION comparator.
  *Worked miss (DSV4): "CPU gsm8k ~0.77 below the published 90.8%" was carried for weeks — 90.8% is
  Flash-**Base** (FP8); we ran the post-trained Flash (FP4+FP8), which has no published gsm8k number. Our
  compute-path provenance (shape/dispatch/scope) could not catch it: it instruments the computation, not the
  comparator — a different axis that needs its own binding.*
  **Resolution (the other half of the lesson — bind to the RIGHT anchor, then believe it):** removing the
  wrong anchor is necessary but not sufficient. The decisive move was running the **GPU oracle on the SAME
  post-trained Flash checkpoint + the SAME harness/protocol** (route B, §Phase-3 TWO-CHECKPOINTS) — GPU-Flash
  scored **0.9535**, so the apples-to-apples target was ~0.95, not ~0.80. That **refuted** the comfortable
  "it's the eval harness, not the port" story and proved a **real ~15-pt CPU port bug** (see §5). *Meta: a
  checkpoint/harness mismatch and a real port bug can coexist; comparator-provenance dissolves the false panic,
  but you must still build the correctly-bound oracle and act on what it shows — do not let "the gap is the
  harness" become an unfalsified exoneration.*
- **TWO CHECKPOINTS, TWO ROLES — don't fuse the model you OPTIMIZE with the model you VALIDATE accuracy
  against.** When the architecture is identical, the kernels/harness are validated on *either* variant.
  **Accuracy anchor →** the variant that has the PUBLISHED number (e.g. Base): run it so the CPU-correctness
  claim is apples-to-apples vs an external number (no self-generated gap to explain). **Perf/tok-s headline →**
  the variant whose footprint the demonstration depends on (e.g. the FP4 post-trained checkpoint that fits one
  NUMA domain — an FP4-specific story that does NOT transfer to an FP8 Base). Report the perf-checkpoint's
  accuracy as **CPU-vs-GPU equivalence on identical token IDs** (route B), and the correctness anchor as the
  **published-number reproduction on the Base variant** (route A) — two runs, two legitimate claims, neither
  forced to carry the other's burden.

### Phase 4 — Audit and Prep the Package (final stage, user-gated)

- **Trigger:** Executed **only on explicit user go-ahead** (e.g., `"audit and prep the package"`) after Phase 2
  optimization and Phase 3 accuracy signoff close. Never auto-run and never auto-raise an upstream PR.
- **Skill:** [`audit-and-prep-package`](../.agents/skills/shared/audit-and-prep-package/SKILL.md).
- **Accomplishes:** turns a verified research/campaign build into a clean, self-contained, upstream-handoff-ready
  external plugin package proven on the **exact final binary**:
  1. **Source-verified code & wiring audit (`eager == 0`):** verify every hot op in the serving forward dispatches
     to native C/C++ SIMD/matrix kernels (`objdump`-verified) under strict provenance, with zero bypassed kernels,
     zero dead experimental code, zero widened-weight materialization, and zero redundant copies or thread-pool
     resizes.
  2. **Fusion & >10% E2E opportunity audit:** check intra-op/inter-op fusions and any remaining >10% prefill/decode
     opportunities; revert and record any neutral/regressing attempt as a first-class negative result.
  3. **Consolidated no-fork plugin + single default-ON preset + full proof on the exact final binary:** unify
     scattered `.so` builds into one plugin C++ library (`plugin/kernels/<model>/`), replace multi-flag jungles
     with one default-ON launcher, and prove the exact final binary with (a) adversarial unit parity + strict
     provenance tests, (b) 3-node replicated real-weight E2E A/B benchmarks, (c) `perf` top-symbol/barrier
     attribution, and (d) full-set task accuracy signoff pinned to that exact binary.
  4. **Publish & PR-handoff package (no PR raised yet):** verify standardized 2-column Q1/Q2/Q3 roofline review
     cards per kernel, sync `README.md` + docs + versioned `gh-pages` charts (`check_doc_images.py` green), and
     deliver a file-by-file upstream PR handoff map plus a one-command reproduction.
- **Gate (trust):** explicit user go-ahead + `prov_gaps == 0` (`eager == 0`) + 7-check adversarial unit parity +
  3-node replicated E2E A/B + `perf` attribution + full-set task signoff on the exact final `.so` + synced docs/charts.

---

## 3. The gate ladder (why each phase output is trusted)

| phase | closing gate | what it guarantees |
|---|---|---|
| 0 Discovery / reference bring-up | shape-provenance gate **+ reference+oracle handshake** | source contract bound before porting; runnable reference and validated anchors before optimized acceptance; temporary fallbacks are not native completion |
| 1 Author (per kernel) | feasibility → no-regression floor → fusion → precision → `f4_acceptance` → page | correct (contract/finite/deterministic/selection), never slower than torch, no wasted DRAM traffic, published roofline record |
| 1 exit | adversarial self-audit + **human review** | falsified not just confirmed; tolerances ratified by a human, not the executor |
| 2 E2E | kosher-baseline freeze/tag/env-gate + per-toggle fingerprint + **dispatch-provenance (zero eager in hot chain)** + two-depth validation | every speedup is bisectable to one op; baseline is one `git checkout` away; **the serving path is proven to dispatch to each authored kernel**; extrapolation is validated |
| 3 Accuracy | golden parity + full re-diff + task sign-off (user-chosen route) **+ boundary-capture/reference-replay localization on any divergence** | numerically faithful *and* task-accurate vs a trusted reference; any gap localized to the first divergent op, not explained away |
| 4 Audit & Prep Package *(user-gated)* | explicit user go-ahead + strict `eager == 0` + consolidated no-fork plugin + unit parity + 3-node E2E A/B + `perf` + full-set task signoff on exact final binary + PUBLISH-SYNC | demo-ready and upstream-PR-handoff-ready package with zero fork, single default-ON preset, and end-to-end proof bound to one exact binary (without raising PR) |
| cycle exit | roofline+pivot report pair + standalone-kernel page + certificate + PR-handoff package | "done" = runs + accurate + roofline-vs-measured + handoff-ready, published |

> **Definition of done includes publishing.** Any phase whose output changes a published fact is not complete
> until the collateral is synced per the **PUBLISH-SYNC invariant** below — prose + charts (regenerated from
> data, cache-busted) + gap ledger, committed and pushed. A measured win that isn't on the page didn't ship.

**Cross-cutting invariants** (hold in every phase): PROVENANCE always (no claim without its bound evidence);
DONOR-FIRST *for the compute inner loop* — never re-implement a library GEMM, **but own the composition/fusion
when the op is dispatch- or materialization-bound** (donor-first is not a reason to ship a donor whose per-call
dispatch dominates — see gap-ledger rule 14); MEASURE don't assume (regime, ULP, streaming number,
ISA via `objdump`); and `adversarial-self-audit` before submitting any gate/record/review-response — fix the
vulnerability **class**, not the shown instance.

**PUBLISH-SYNC invariant (collateral update is part of the work, not a follow-up).** Any change that alters a
**published fact** — a skill/playbook edit, a performance-optimization pass, a new or revised measurement, a
gap-ledger change, a kernel landing — **automatically** triggers, *in the same unit of work and before the task
is called done*, a sync of the published collateral: **(a) prose** (README / THESIS / docs pages that state the
fact), **(b) charts** regenerated **from the committed data** (`make_*.py` → re-render PNG, cache-bust the
filename) with their embedding + caption updated, **(c) the gap ledger / opportunities / roofline tables**, and
**(d) commit + push**. "Done" is not "the code or number changed"; "done" is "the published artifacts reflect it
and are pushed." Charts are **generated-from-data** (edit the JSON / re-run the bench, re-run the generator) —
never hand-edited pixels. No separate prompt is required to publish.

> **Chart-RENDER invariant (so an updated chart actually shows on GitHub, every time).** GitHub proxies repo
> images through the `camo` cache **keyed on the file URL**, so a chart whose *bytes* change under the *same
> filename* keeps rendering the **stale** image. Therefore every content change to a chart **must bump its
> versioned filename** (`foo_v4.png → foo_v5.png`) and update every markdown reference — a new URL forces a
> fresh fetch. This is mechanized, not manual:
> - `python plugin/validate/bump_chart.py docs/plots/<chart>.png` (or `--all`) renames to the next `_vN`,
>   rewrites `README.md` and non-archive `docs/**/*.md` references together, and
>   refreshes the render-guard manifest. A failed render check exits nonzero.
> - `python plugin/validate/check_doc_images.py` is the **gate**: it fails if any doc image is missing, is an
>   **SVG** (GitHub blanks inline `<img>` SVGs — always rasterize to PNG), is a git-LFS pointer / 0-byte stub /
>   non-raster, **or** if a referenced chart's bytes changed without a filename bump (the stale-camo trap). It
>   runs locally via the `.githooks/pre-commit` hook (`git config core.hooksPath .githooks`) and in CI
>   (`.github/workflows/doc-images.yml`) on README, docs, and image-tool changes.
>   Embed PNGs; SVG source/download links may remain, but do not embed SVGs.
> - **Single chart, multiple embeddings:** README and the detailed wall-time page use
>   the same versioned PNGs, not separately generated copies. Their
>   `dsv4-comparison` marker blocks are checked for the same two image paths.
>   Keep numeric tables on the detailed page and link from the README. A missing
>   chart, one-page-only filename bump or removed marker fails the gate.
> - **Validate the destination, not just the local file:** identify the exact URL's
>   branch (the repository homepage uses the default branch), commit the image
>   bytes and reference together, push that branch, and confirm its remote commit.
>   Separate branches do not synchronize automatically: promote the same chart
>   assets/references and run the gate on each requested publication branch.
> - **Pure-SVG + `rsvg-convert` chart generation (zero `matplotlib` dependency):**
>   Generate charts directly as deterministic pure SVG from committed JSON/CSV
>   artifacts (standard-library Python only; see `plugin/validate/nemotron_cascade3/make_all_final_charts.py`
>   and `plugin/validate/make_dsv4_glm5_template_charts.py`), then rasterize with
>   `rsvg-convert input.svg -o output_vN.png` and run `check_doc_images.py`. This
>   eliminates missing-`matplotlib` failures across cluster venvs and guarantees
>   reproducible typography and layout.
> - **Deploy `gh-pages` BEFORE pushing Markdown + publish full-content `<model>.html` viewers:**
>   Always commit/push new hash-bound PNGs to `gh-pages` and poll until every URL
>   returns **HTTP 200** *before* pushing the Markdown commit that embeds them (so
>   GitHub Camo never caches a transient 404). Pair every model with a direct,
>   proxy-free `gh-pages` viewer (`<model>.html`) that renders the **complete
>   succinct page** — charts **plus** every kernel's 4-part breakdown and the E2E /
>   accuracy tables (never chart-only HTML cards). In a browser, confirm every
>   embedded image loads with nonzero `naturalWidth` and `naturalHeight`; a Markdown
>   alt label or HTTP 200 alone is not visual verification.
> - **Succinct publication templates (mandatory):**
>   - **`README.md`:** Upfront 2–3 sentence Thesis 1 / Thesis 2 overview above the
>     workflow diagram, then for each enabled model **only**: (1) Accuracy delivered,
>     (2) End-to-End performance (EMR & GNR-AP), and (3) links to the succinct kernel,
>     E2E, and Pages viewer docs (archive verbose historical logs under `docs/archive/`).
>   - **End-to-End wall-time page:** (1) Calculated roofline vs. measured chart &
>     compact table (EMR & GNR-AP; on GNR-AP SNC-3, prefer **1 replica per SNC-3
>     domain** with `--membind=0..5` whenever a replica fits `≤251 GiB` to avoid
>     cross-chiplet OpenMP barriers — and for multi-SNC single-instance runs, fault
>     large persistent state/KV buffers with **parallel OpenMP first-touch**
>     matching the kernel's `schedule(static)` partition so remote cross-SNC reads
>     don't throttle streaming to ~55–67%; verified `2.20×` on Nemotron K3,
>     `347 → 763 GB/s`, `0.352 ms`, job `454758`), (2) Gap attribution & concrete
>     recommendations, and (3) Compact accuracy sign-off table.
>   - **Repo-relative embeds vs. Camo proxy:** When `camo.githubusercontent.com`
>     returns `504` / `ERR_BLOCKED_BY_ORB` behind corporate proxies, embed
>     **repo-relative PNG paths** (`plots/...png`) in Markdown (which bypass Camo
>     via `github.com/.../raw/main/...`) while keeping direct `bharat-kaul.github.io`
>     fallback links and full-content `<model>.html` Pages viewers.
>   - **Standalone kernel page:** Canonical template in
>     [standalone-kernel-optimization-playbook.md](standalone-kernel-optimization-playbook.md)
>     (separate precision sections, `M`-only labels, `M=1..64` line + `[M=64]/[M=1024]`
>     bar chart, and exact 4-part per-kernel breakdown).

### Image hosting and browser failures

The PNGs used by README and active documentation are mirrored, byte-for-byte, on
[the repository's GitHub Pages chart site](https://bharat-kaul.github.io/sglang-cpu-opt/).
Pages embeds use `https://bharat-kaul.github.io/sglang-cpu-opt/images/<sha256>/<repo-path>`;
repository-relative embeds remain supported. Select the route by testing the
affected browser, not by assuming the last working host is permanently reliable.
Keep the original versioned rasters in Git. The content hash makes the hosted URL
immutable; `check_doc_images.py` resolves these URLs back to local files and checks
their hashes, raster format and shared-chart identity rather than skipping them as
external images. It does **not** prove that the hosted asset has been deployed.

This fixes a different failure from stale images: the affected browser could load
`github.com` but not `raw.githubusercontent.com` (504/ORB failures), even while
server-side curl returned valid PNGs. Bumping filenames, changing relative paths,
or adding `?raw=true` did not repair that network route. Pages-hosted images loaded
both directly and through GitHub's image proxy. Do not diagnose every blank chart
as a stale cache; reproduce the failed request in the same browser first.

**Pages availability does not guarantee GitHub embedding.** GitHub rewrites
Pages-hosted embeds to `camo.githubusercontent.com`. A browser-side proxy 504 can
coexist with HTTP 200 from cluster-side curl. Test the same unchanged PNG through
**all three delivery paths** before choosing a repair:

| Browser result | Repository-side action |
|---|---|
| Repository raw fails; Pages and its Camo embed load | Use the hash-bound Pages publication procedure below. |
| Pages loads directly; Camo fails; repository raw loads | Restore repository-relative embeds on the affected page; retain Pages as the direct fallback. |
| Both embedding routes fail | Keep the working direct gallery available and report the remaining limitation; do not claim inline rendering is fixed. |

The second case occurred on the main README after the first Pages repair:
all six unchanged PNGs loaded through repository raw while Camo timed out.
A cache purge and fresh URL did not help. **Do not assume yesterday's raw-host
failure still applies, or jump from one failed route to network-admin escalation.**
GitHub documents a [Camo cache purge](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/about-anonymized-urls#removing-an-image-from-camos-cache);
test one image before considering a broader purge. No filename bump or chart
regeneration is needed for a transport-only change. The shared-image gate binds
local raster identity even when README and a detailed report use different routes.
Keep the gallery link in the repository map, not the README's opening message.
Do not change proxy/security settings to make a check pass.

**Recurring failures need a persistent direct-view path.** Both raw and Camo
have alternated between working and failing without a source commit. A successful
reload proves rendering at that time, not a permanent repair. Keep an explicit
plain link to the hash-bound Pages PNG beside each README chart: unlike the
embedded image, this link opens Pages directly without Camo. Verify that link
as a top-level navigation or on the Pages site; injecting a Pages image into
`github.com` can fail GitHub's image CSP and is not a valid direct-host test.
Retain the gallery and refresh its pinned README inventory when charts are added.
After publishing, check every embed on reload and in a newly opened page, and
report persistent fallback availability separately from observed embed success.

Publication sequence (no model runs or new measurements):

1. Generate changed charts, then run `bump_chart.py` as above. It refreshes existing
   Pages embeds too. When selecting Pages delivery for local embeds, run
   `python plugin/validate/publish_doc_images.py rewrite`.
2. Run `check_doc_images.py` and `test_doc_images.py`; commit the source-document
   changes so the site builder reads the intended immutable Git snapshot.
3. In a clean `gh-pages` worktree, preserve existing assets and build with the
   publisher from the source worktree:
   `python plugin/validate/publish_doc_images.py build --output /path/to/gh-pages-worktree
   --refs HEAD origin/dsv4-tree-pilot origin/docs/glm5-kernel-performance-journey`.
   Substitute the actual publication refs if working on another branch. The tool
   inventories README and non-archive `docs/**/*.md`, validates every referenced
   raster before writing, and records source commits in `publication.json`.
4. Commit/push `gh-pages`, wait for deployment, and verify new assets in the browser
   **before** pushing the source-document links. Repository Settings → Pages uses
   **Deploy from a branch → gh-pages → / (root)**. Do not change visibility or
   network/proxy settings as part of a chart fix.
5. Verify the final README and each affected report on its actual published branch:
   images must have nonzero `naturalWidth` and `naturalHeight`. Check the gallery
   too. Historical archive snapshots and unrelated external badges are not rewritten.

The [publisher](../plugin/validate/publish_doc_images.py) changes image transport
only: it does not regenerate plots or alter performance numbers. Keep the numeric
tables/inline views as accessible fallbacks, not a claim that a PNG has rendered.

> - **Diagnose browser vs. repo separately:** when an image fails to render in a browser, test a known-good page on `main` in the *same* browser first and inspect the failed network request (`naturalWidth == 0` / `requestFailed`) before iterating on Markdown syntax or assuming a cache/format bug.


---

## 4. Per-kernel performance-gap ledger (model-agnostic)

The standing mechanism that turns "roofline vs measured" into a tracked to-do list for **any** model. Every
standalone kernel gets **one row**; a kernel is not "done" until its gap is *classified* and, if recoverable,
*assigned an owning phase*. It is populated at **Phase-1 exit**, carried through Phase 2/3, and **published on
the standalone-kernel page** so the gap analysis ships alongside the speedup — not just the win.

**Ledger row (one per kernel):**

| field | meaning |
|---|---|
| roofline floor | analytic `max(bytes/BW, FLOPs/peak)` vs the **nominal** peak (not an achievable ceiling) |
| measured | promoted-variant **streaming** latency (LLC-flushed), 3-replicate median |
| % roof | floor / measured — the honest ceiling check |
| regime / bound | BW · compute · cache-resident · selection · dispatch · recurrence |
| **gap class** | **RECOVERABLE** (roofline *is* the operative bound and measured is below it) · **WRONG-CEILING** (selection/dispatch/recurrence — a byte/FLOP roofline is not the bound; low % is diagnostic, not owed) · **AT-CEILING** (meets the roof, or cache-resident so the nominal roof under-counts) |
| root cause | *why* perf is lost — attributed, not guessed (which bytes, which overhead, which serial dependency) |
| opportunity | the concrete lever + **expected effect** (e.g. "bf16-KV halves the dominant read → floor 50→25 µs, ~1.5×") |

> **Mandatory Q1 / Q2 / Q3 completeness contract:** Every kernel row on a model's standalone kernel page
> must explicitly answer **(Q1)** compute-roofline FLOPs gap per datatype (FP32, BF16, …), reason, and
> fix mechanism; **(Q2)** memory-BW roofline gap + kernel `AI` vs. machine ridge `AI`, reason, and fix
> mechanism; and **(Q3)** if neither compute- nor BW-bound, why the kernel is **latency-bound** and the
> mechanisms to mitigate that latency. See
> [standalone-kernel-optimization-playbook.md](standalone-kernel-optimization-playbook.md#mandatory-critical-questions-every-kernel-performance-report-must-answer-q1--q2--q3).
| **owning phase** | where the fix is realized (see mapping below) |
| status | open · in-flight · closed · owed-to-Phase-2 |

**Owning-phase mapping** (every RECOVERABLE gap gets exactly one):

- **Phase 1 — kernel authoring:** the lever lives *inside the kernel* — compute dtype (bf16/AMX), fusion,
  vectorization, transcendental, tiling. *(e.g. sparse-attend bf16-AMX GEMM.)*
- **Phase 2 — E2E integration:** the lever is realized only in the **serving path** — memory-traffic / cache
  dtype / data layout / batching. The kernel may already support it; the caller must supply it. These are
  **mirrored into the Phase-2 carry-forward lever backlog** (default-OFF, env-gated, dummy-weight
  fingerprint-invariant). *(e.g. bf16 KV cache, amortized across every KV-reading op.)*
- **Phase 3 — accuracy:** a numerically non-identical candidate (a tolerance-gated bf16/fp8 path) that is
  **ratified** by the task-accuracy gate before promotion. *(e.g. the sparse bf16 candidate.)*
- **Closed — regime ceiling:** WRONG-CEILING or AT-CEILING kernels — no owed work; the low/high % is honest.

**Rules.**
1. **Every kernel gets a row** — nothing ships without one.
2. **No `RECOVERABLE` without attribution.** Prove the gap with stage timers or an isolation microbench that
   separates a *real bandwidth shortfall* from *fixed convert/pack/dispatch overhead*. A low roofline-% alone
   does **not** prove the gap is recoverable.
3. **`WRONG-CEILING` is a valid result, not a failure.** A selection / dispatch / recurrence op at 2% of a byte
   roofline is *at its real ceiling* — the byte roofline is simply the wrong yardstick.
4. **Mirror every `RECOVERABLE` gap to its owning queue** (Phase-2 backlog or the author queue) so it isn't
   rediscovered later.
5. **The ledger is the per-kernel source of truth**, published on the standalone-kernel page.
6. **Predicted ≠ measured.** The *opportunity* column is a **hypothesis** — label it unvalidated, and never
   publish a predicted speedup as a result. Validate cheapest-first: component model → isolation microbench →
   minimal variant → full. A one-component roofline over-predicts when the op has other first-order costs the
   lever doesn't move (the sparse-attend bf16 miss) — so an **expensive** change needs the isolation microbench
   *before* you commit; a **cheap** one, just measure it. *(See standalone
   [Stage 1.5](standalone-kernel-optimization-playbook.md#stage-15--validate-a-levers-upside-before-committing-cost-scaled).)*

**7. A bound is a tested hypothesis, not a wall.** Before you write `AT-CEILING` or `WRONG-CEILING`, do two things:
   - **Sweep the config** — tiles / grain / effective-threads (via `grain_size` or task-count; **never**
     per-forward `set_num_threads`, which loses thread affinity). If the bound **moves**, it was config → fix it
     and ship the per-M optimum. If it **doesn't** move, it's algorithmic/hardware → the ceiling is earned.
   - **Test the one knob attribution points to** — the **precision** lever where it hits the dominant component
     (bf16/fp8 can win *or* lose; publish either), and **author your own inner GEMM** only if measurement puts
     the bottleneck *inside* the donor (rare — otherwise route around it and publish the gap).

   Closing on assertion is the anti-pattern: sinkhorn's low-batch win (adaptive serial dispatch, +1.15–2.09×,
   bit-exact) was found because the knob was *tested*; three other ceilings were *confirmed* because the knob
   measured a loss.

**8. Target each component, not the total %.** Split the latency into **data-movement / compute / dispatch** and
   give each its own target: data-movement ≥ 75% of the **operative** bandwidth (DRAM if the working set spills
   cache, **cache bandwidth if it fits** — not nominal DRAM); compute against a calibrated shape/dtype target;
   overhead measured and minimized. The roofline-% of the *total* is only a **diagnostic** of which component dominates — not the
   target — and the nominal roofline can be the **wrong ceiling** (an op at 24% of the nominal DRAM roof but
   ~52% of its measured *operative* floor is already near its real ceiling).

**9. Hunt data reuse where tiling allows it — predict the traffic cut, then measure it.** When you shard into
   tiles (rule 7), look for an operand that is **re-read from DRAM** and block/order the loop so it is read
   **once** and reused from cache. This raises the op's effective arithmetic intensity (fewer DRAM bytes per
   FLOP) and moves it right on the roofline — **capped at the compute ridge** (reuse turns a BW-bound op
   compute-bound, then stops). **State the predicted floor first:** reuse factor = total reads ÷ unique bytes,
   so the floor drops from `redundant_bytes/BW` to `unique_bytes/BW`. Then size the tile **jointly** for reuse
   + cache-fit + core-fill (rule 7), re-assess per M (small M is often already cache-resident → overhead is the
   lever; large M must block to keep reuse before eviction), own the **composition** not the donor's inner loop
   (donor-first), and **validate on traffic** — confirm the operand is read from DRAM ≈ once (achieved bytes ≈
   unique bytes); a latency win *without* a measured traffic drop means the reuse didn't bite.

**10. The best ISA is per‑(target, shape, M) — probe it, sweep it, dispatch adaptively (and conformance‑gate the switch).**
   The structure is arch‑invariant (author once); the **inner compute** (AMX‑bf16/int8 · AVX‑512‑bf16/fp16/fp32 ·
   AVX2) is arch‑specific and chosen by **measurement** — AMX is **not** always best (it underfills narrow or
   small‑M GEMMs where AVX‑512 wins). The mechanism:
   - **Probe** the target's CPUID flags (`uarch-perf-probe`) — never infer the ISA from the part name (EMR‑8580
     has AMX‑bf16 *and* AVX‑512‑bf16 *and* fp16; a client like Panther Lake has **no AMX** → AVX2/AVX‑VNNI).
   - **Isolation M‑sweep** each candidate ISA at the real GEMM shape, **find the crossover M**, and **dispatch
     the per‑M optimum** (like adaptive tiling). The donor dispatches its own ISA; your authored glue owns its
     ISA and needs an AVX2/scalar fallback for AMX/AVX‑512‑less targets. Add a path by *need* or *measured
     upside*, not speculatively.
   - **Conformance‑gate the switch** (ISA paths aren't bit‑exact): validate each to the oracle on **realistic**
     distributions. A precision change (fp32 vs the model's bf16 boundary) is Phase‑3‑gated; a dtype proxy
     (fp16 for a bf16 roofline) is **perf‑only**, fenced from accuracy. *Worked example — indexer score GEMM:
     AVX‑512 beats AMX **2.6× at M=1 → tie at M=32 → AMX wins M=64** (AMX underfills the K=128/N=64 shape), so
     the win lands at the decode latency floor; but the fast path is **fp32** (a precision change — open,
     Phase‑3‑gated), the conformance‑safe bf16 single‑bmm measured **slower**, and the shipped bf16 tiled
     brgemm stays the best bit‑exact path. Counter‑example — **sparse attend**: fat GEMMs where AMX is already
     the right, well‑utilized ISA, so an AVX‑512 swap can't help; the rule correctly excludes it.*
   - **AMX‑underfill at low M is often a CALL‑SHAPE artifact, not an ISA verdict — reframe before you switch.**
     Measured (wave 385951): a *batched* `at::bmm` of the score GEMM is catastrophic at batch‑1 on AMX (12× slow)
     and AVX‑512‑bf16 "rescues" it — but the **shipped single‑brgemm `m1` path already avoids it** by framing the
     long sequence dim S as the GEMM's **M‑dimension** (so AMX fills), and then AMX *wins* at M≥8 while the forced
     AVX‑512‑bf16 *loses*. So: when AMX underfills, first ask *can I reshape the GEMM so AMX fills* (batch→M,
     coalesce tiles) — a conformance‑safe win — before concluding "switch ISA." The ISA switch is the last resort,
     for shapes that genuinely can't be reframed.

**11. Optimize the graph, not the node — and enumerate the decision space it seeds.** A kernel is a **node** in
   the model's dataflow graph (discovered + externally verified in Phase 0 — see the graph-provenance gate),
   **not an island**. Before optimizing, read its graph context: what **produces** its inputs (upstream
   dtype/layout/residency), what **consumes** its outputs, which operands are **shared**, which **dimension it
   scales with**, and the architectural **intent**. Then build a **decision-space ledger** for the node whose
   axes are *seeded by the graph*:
   - **local axes:** donor · ISA (AMX/AVX-512/AVX2) · precision/dtype · algorithm · layout/packing · fusion;
   - **graph axes** (only visible from the graph): the **true input dtype/layout the pipeline supplies** (a
     standalone fp32/contiguous assumption may be an *artifact* — the real producer may emit bf16/fp8),
     **cross-kernel fusion** of producer→consumer pairs (kill the intermediate DRAM round-trip),
     **shared-operand residency** (read once, reused across nodes), and **pipeline-position priority**
     (optimize the node that scales with the hard dimension, not the one with the worst *local* %).

   **Dispose of every axis explicitly** — *shipped · measured-loss · N/A because X · **UNTESTED (named)***. An
   unexplored alternative is **named as untested, never silently absent** — that is how a blind spot (an
   alternative no one put on the list) is prevented. And **carry Phase-0 discovery findings forward** as
   pre-seeded rows (e.g. *"the reference already ships an AVX-512 kernel here"* — a fact our coverage report
   held but our kernel authoring ignored). *Worked: the DSA sub-graph (compressor→indexer→top-k→sparse-attn) —
   the **indexer** scales with seq-length (the long-context bottleneck) while **sparse** is bounded by top-k;
   sparse's fp32-KV was a **standalone artifact** (the pipeline supplies bf16/fp8); and the indexer's AVX-512
   win was **pre-stated in Phase-0** but not carried forward.*

**12. Benchmark the reference's *actual* algorithm/dtype/fusion — not a locally-plausible reformulation.** A
   kernel's ceiling is the ceiling of the **algorithm the reference uses**, measured at the **dtype and fusion
   structure it uses** — not of whatever formulation is convenient to write on CPU. External verification
   (Phase 0) must therefore capture, from the reference source, three things beyond the op-list/shapes/edges:
   the **algorithm** (e.g. FlashAttention-style fused gather+score+softmax+value vs a dense gather-then-two-GEMMs),
   the **dtype flow** (e.g. fp8/bf16 *stored* KV with fused dequant vs fp32), and the **fusion boundaries** (what
   is kept resident / never materialized to DRAM). Reconstructing a *different* formulation and measuring **its**
   ceiling measures the **wrong wall** — and worse, a negative result obtained under that reformulation (e.g. a
   bf16 GEMM that "lost") can be an **artifact of the reformulation** (a fp32→bf16 cast the reference never pays
   on its natively-bf16 operand), which then wrongly **closes** a real opportunity. *Worked: DSA sparse-attend —
   our dense-fp32 reformulation measured "compute-bound, at-ceiling," but the DeepSeek reference (`inference/
   kernel.py` `sparse_attn_kernel`) is **flash-fused, bf16-KV-resident, nothing materialized**.* **The reference
   is the right *algorithm* — not a guaranteed CPU win.** A GPU reference's algorithm/dtype/fusion is a
   **hypothesis to measure on the target HW**, never a result: fusion/precision that wins on a GPU can **lose on
   a CPU** because the cost model differs (cheap GPU shared-mem residency + warp GEMMs vs expensive CPU per-block
   AMX-underfill + pack/dispatch). *Measured (wave job 385941): the bf16-flash sparse path **lost** on CPU (flash
   0.33–0.76×, bf16-native dense 1.18×@M32 only) — the fp32 donor **is** the CPU ceiling, now known by direct
   bf16-native + flash measurement, not inference. The reference check was still essential: it turned an
   assumption into a falsifiable test.* So: reconstruct the reference algorithm, **measure it on the target**,
   and let the measurement — not the reference's provenance — decide ship/close.

**13. The roofline compute ceiling is the NATIVE-dtype peak; a sub-native low-bit dtype is a DATA-MOVEMENT
   optimization, not a ceiling.** The roofline has exactly two HW ceilings: the **BW slope** and the **compute
   peak of the dtypes the HW computes *natively*** (e.g. AMX bf16/int8 or AVX FP32 — *not* fp8/fp4 on GNR/EMR, which
   have no tile). A dtype the HW lacks a compute unit for is **never a compute-roofline point**: it is used for
   **storage/movement** — retain packed storage and decode bounded tiles into a source-conformed supported
   compute dtype. Benefits can include capacity, cache residency, operand feeding and DRAM traffic;
   measure conversion costs and the effect on the actual bottleneck rather than assuming a speedup.
   Keep the roofline at **native-compute + BW**, compute `%roof` against it, and put
   the low-bit down-conversion in the **optimization/upside ledger** as a traffic cut — **do not relabel a
   storage optimization as a lower roofline** (that implies a compute capability the HW lacks and over-credits
   the win). *Worked: the indexer "fp8 ceiling" was this error — fp8 has no AMX tile, so it is a BW-only lever
   that helps at long context but buys ~0 at S=1024 where the op is dispatch-bound (wave 385941: 0.1–3.7% of the
   BW roof). Same principle as the MXFP4 MoE: fp4 **moved**, bf16 **computed**.*

**14. Donor-first has an EXIT CONDITION: own the *composition* when the op is dispatch/materialization-bound, not
   the donor's inner loop.** Donor-first forbids re-implementing a **library GEMM inner loop** you can't beat —
   that is a statement about **compute FLOPS**. It does **not** oblige you to accept the donor's **call shape**.
   When the regime is **dispatch- or materialization-bound** (low M / small-op / decode), the donor's cost is
   its **per-call primitive dispatch + the intermediate tensors it forces you to materialize** (e.g. two separate
   `at::bmm` calls + a `[N,H,K]` scores round-trip + a separate softmax pass), which can **exceed** the GEMM win
   it buys. The lever is then **FUSION / owning the composition**: one pass, intermediates kept **resident**
   (L1/L2), producer→consumer fused (softmax into the value step; logits into top-k), **persistent** packed
   micro-kernels instead of per-call primitive creation — *keeping the donor's math* where it is actually used.
   **Decision rule:** attribute first (rule 8) — if **data-movement ≈ 0 and compute ≈ 0 but latency ≫ roofline**
   (tiny `%roof` that is **flat** vs problem size), the op is **dispatch-bound → the donor is the wrong *shape*,
   author the fusion** (not the inner GEMM). Conversely if the donor's inner GEMM **is** the bottleneck (high
   `%roof`, compute-bound), keep it. *Don't get stuck shipping a donor whose per-call overhead dominates just
   because "donor-first."* Still **measure** the own-fused path against the donor before committing (rule 6) —
   over-blocking can reintroduce the very dispatch cost you set out to remove (the DSA sparse `blockbf16` flash
   lost by splitting into 64-token blocks). *Worked: DSA sparse/indexer are dispatch-bound at decode — the fp32
   donor forces 2 dispatches + a materialized score matrix; the lever is a fused one-pass kernel, not a faster
   GEMM. The ISA knob (AVX-512 vs AMX, rule 10) is the sibling: AMX tile-setup is pure dispatch overhead at low
   M, so the no-tile ISA wins there.*

---

## 5. Correctness-bug localization & serving-completeness (model-agnostic)

### Residual-gap decision checkpoint

For an already-running model, distinguish **a proven local implementation
defect** from **a small difference between recorded task scores**. Before another
expensive diagnostic series, set a run budget, original-batch reproduction
requirement, recovery/regression controls and an answer-level stop condition.
Improved layer cosine or selected-case recovery does not establish a net task gain.

If the remaining gap is small, the reference protocol has changed, or repeated
local interventions fail to produce broad answer improvement, return to a fresh
matched full-task evaluation. Do not block this measurement on recovering one
historical reference answer. Reference stability and matched complete operands
are necessary for causal attribution; they are not prerequisites for reporting
a new, explicitly bounded task score.

Use identical question coverage, prompts, batch grouping/order, prefill,
cache/engine lifecycle, decoding and scoring. Save actual outputs and resolved
settings. Run independent CPU/reference jobs concurrently and CPU shards as a
checkpointed wave with a measured loading-concurrency limit. Report partial
comparisons on identical completed IDs; close with full coverage and paired
recoveries/regressions. A near-zero aggregate gap closes this campaign, not
per-token equivalence or every enablement gate.

Operational rules live in [high-information-runs](../.agents/skills/shared/high-information-runs/SKILL.md);
attribution and scoring rules in [accuracy-oracle](../.agents/skills/throughput-enablement/accuracy-oracle/SKILL.md).
[DSv4 worked closure](dev/DSv4-accuracy-closure.md) shows why this checkpoint
prevents a low-ROI single-example loop.

The Phase-3 companion to §4's perf ledger: how to **localize a correctness gap to one line** and how to know a
ported serving op is actually *done*. Distilled from the DeepSeek-V4-Flash compressed-attention bring-up, where
early CPU GSM8K scores improved from 0.796 to 0.865 to 0.9437 on a 320-question
subset. That subset did not establish a one-point gap against a full-set GPU run.
The final matched 1311-question evaluation is **CPU1246 versus GPU1245**;
[configuration, provenance and limits](dev/DSv4-accuracy-closure.md). Aggregate
task accuracy does not establish per-token or per-operator equivalence.

**1. The two-reference correctness anchor (authors' reference FIRST, GPU oracle SECOND).** Before porting, read
the **authors' reference implementation** (`inference/model.py`+`kernel.py`) and extract each op's **numerical
contract** — dtype at each stage, QAT round-trips (fp8/fp4 `act_quant`), norm scope, RoPE direction/convention,
scale factors, masking, routing kind. Port to **match** it, not to maximize precision ("numerically exact" is a
**bug** when the model is QAT-trained for a lower precision). The **GPU oracle that reproduces the published
accuracy on the SAME checkpoint** is the second reference, for the wired system. A self-built torch oracle is
convenience only — it **shares your blindspot** (the DSV4 MoE parity oracle omitted the same SwiGLU clamp the
kernel omitted, so parity passed while both were wrong). Capture the GPU oracle's **per-(layer,op) tensors +
logits once** and reuse them for every CPU A/B.

**2. Localize with BOUNDARY CAPTURE + REFERENCE REPLAY on IDENTICAL operands — never cosine-chase.** The method
that drove "somewhere in a 43-layer model" to one weight in ~4 runs:
   - **Per-layer OUTPUT cosine vs the version-matched GPU oracle → first divergent LAYER** (here the attention-
     module output broke exactly at the first compressed/DSA layer; pure-SWA layers were 0.9995).
   - **BOUNDARY capture at the suspect op:** dump **all** operands + output (q, keys, mask, sink, scale, out);
     replay an **independent** reference on the **identical captured operands**. This splits *arithmetic bug*
     from *wrong operands* (here: attention self-consistency cos≈1.0 + membership/mask/sink all correct → the
     arithmetic was fine, the operand VALUES were wrong).
   - **OPERAND-IDENTITY check (the decisive probe):** recompute the operand from the **RAW CHECKPOINT weights**
     and compare to production. **Comparing the live weight to the raw-checkpoint weight is the single
     highest-value probe for a silent layout/permutation bug** — the signature is **orthogonal cosine with
     per-row norms preserved = a layout permutation (prepack), not a value error**.

**3. The WEIGHT-PREPACK vs CONSUMPTION-PATH audit (a whole silent bug class).** On a CPU port that blanket
   VNNI/AMX-prepacks every linear's weight, a weight is correct **only if its consumer uses the matching
   packed-GEMM** (`weight_packed_linear`, is_vnni). **Any weight consumed by a plain matmul, a hand-rolled
   einsum, or a custom kernel must be EXEMPTED from the pack (kept row-major) or un-packed first.** Make it a
   Phase-1 checklist: for **every** weight, `(consumer path) × (pack applied?)` must match. The failure is
   **silent** (no crash, just wrong numbers) and **invisible to op-level cosine on self-oracles** (both sides
   share the blindspot). *Worked: the DSV4 `wkv_gate` (DSA compressor projection) was consumed by a plain
   `compute_kv_score → linear_bf16_fp32` matmul but got VNNI-packed → scrambled projection → garbage compressed
   KV → the whole ~15-pt gap. The plugin had already hit + fixed the identical class for `wo_a` but never
   audited the other plain-matmul-consumed weights.*

**4. "PREFILL-CORRECT" ≠ "SERVING-CORRECT" — validate a ported op on THREE axes.** A teacher-forced single-
   sequence layer-cosine certifies only **axis 1**. A ported serving op is done only when all three pass:
   - **(1) Prefill numerics** — per-layer cosine vs the oracle on a real prompt.
   - **(2) DECODE** — autoregressive generation. A prefill-only handoff/stash **silently drops state across
     steps** (DSV4: the compressed-KV handoff was consumed once in prefill and never persisted → decode ran
     SWA-only, missing long-range context). Persist per-request state (keyed by `req_pool_index`) and
     re-publish it each decode step.
   - **(3) BATCHING / cross-request identity** — a mask/cache keyed only on position **leaks across requests**
     in a batched prefill (positions are per-request 0-indexed → request A's query sees request B's blocks).
     Masks and caches must carry **(source, request, logical-block, physical-slot) identity**, not position
     alone.
   **The end-to-end ACCURACY metric — not the per-layer cosine — is what surfaces axes 2 and 3; keep it in the
   loop even after the per-layer numerics look perfect.** (DSV4: layer-cosine was 0.9997 after the axis-1 fix,
   but gsm8k only reached 0.865 until decode-persistence + cross-request masking took it to 0.9437.)

**5. Capture hygiene (so an expensive diagnostic run is trustworthy).**
   - **Request-BIND the capture** to the forward whose `input_ids` match the frozen prompt; **reject the engine
     WARMUP/dummy forward** (a one-shot "first forward" capture otherwise fires on 256 copies of token 0, making
     every cross-leg tensor look orthogonal). Assert the embedding anchor before trusting downstream diffs.
   - **The offline test must call the ACTUAL production function**, not a second transcription — a test that
     compares two transcriptions of the same math is **circular** and certifies nothing. Refactor the producer
     into a pure fn that **both** production and the test call.
   - **count ≠ softmax MASS** — "291 of 419 keys" does not prove a source dominates; measure the real per-head
     softmax mass before blaming it.
   - **TP-layout traps** — a CPU last-global-head vector vs a GPU rank-local last-head vector are **different
     heads**; prefer **replicated / all-reduced** boundaries (post-o_proj `[N,hidden]`, 1-KV-head MLA compressed
     KV) that are TP-invariant, or reconstruct sharded ones in global coordinates before comparing.
   - **Multi-hypothesis runs** — with ~15-min real-weight loads, env-gate isolation switches
     (`FORCE_DENSE`, `COMPRESSOR_FIX`, boundary/operand captures) so one run resolves several unknowns at once
     (weight/ape/out_loc identity **and** the output cosine), not one yes/no per run.

**6. Symmetric multi-model plugin isolation (when one external plugin package hosts multiple models).**
   SGLang imports every module under `SGLANG_EXTERNAL_MODEL_PACKAGE` in **alphabetical order**. If Model B's
   `install()` overwrites a shared upstream symbol (e.g. `_mhc.mhc_post`, `silu_and_mul_clamp`,
   `FusedRMSNormGated`, or `shared_expert_cpu`) and loads a second OpenMP `.so`, it can corrupt Model A's
   active `libgomp` thread pool (worked: `glm5_next_cpu` loading after `deepseek_v4_cpu` caused a **342×**
   `GOMP_parallel` livelock on DSv4: `58.2 s → 0.17 s`). **Rule:** Every model plugin's global monkey-patches
   must be **symmetrically guarded** on its own active model flag so running Model A never hooks or loads
   Model B's `.so` and vice versa.

**7. All-SNC `DP6-Attn + EP6-MoE` with lock-free POSIX `/dev/shm` collectives for large MoE on GNR-AP.**
   On dual-socket GNR-AP (`SNC-3` = 6 NUMA domains, 4 DDR5/MRDIMM channels each = 24 channels / `1,358 GB/s`),
   `TP=2` uses only **2 of 6 SNCs (33% of node BW)** and can run *slower* than EMR's 16-channel `TP=2`.
   For large MoE models that exceed or crowd a single SNC, shard routed experts unevenly across all 6 SNCs
   (e.g. `43/43/43/43/42/42` for `E=256`, `~23 GB`/SNC), keep `TP=1` attention local per SNC (`DP6`, zero
   attention all-reduce), exchange MoE tokens via lock-free POSIX `/dev/shm` (`allgather_moe` + chunked
   AVX-512 `reduce_scatter_bf16`, microseconds vs. Gloo TCP milliseconds), and right-size decode to `24t×6`
   (saturates 4 channels/SNC with minimal barrier overhead; `+7–18%` faster than `32t×6`). *Worked: lifted
   DSv4 GNR decode `63.0 → 147.5 tok/s/sock` (`295.1/node`, `2.77×` EMR, `82%` optimistic roof; job `442778`)
   and GLM-5.3-Flash `66.23 tok/s` (`1.92×` EMR FP8; job `433380`).*
