# Standalone Kernel Optimization Playbook (CPU / Intel Xeon)

How to take **one operator** from its torch/library baseline to **as close to the roofline as its regime
allows** — a staged, *measure-after-every-step* approach. This is the **Phase-1 "how"** of the
[methodology](methodology-playbook.md): it expands the leaf skills the `cpu-optimization-playbook` spine routes
through, in the order it routes them.

> Distilled from our own spine-leaf skills (`cpu-optimization-playbook`, `kernel-authoring`, and the
> `kernel-optimization/` + `shared/` leaves) — the generally-useful HPC-kernel ideas are already encoded there.
> Worked results for the six DSv4 DSA kernels are on [kernel-pilot-performance.md](kernel-pilot-performance.md).

**Rules of the road** (apply to every stage):
- Follow the [canonical acceptance policy](methodology-playbook.md#canonical-acceptance-policy):
  every kernel must be C/C++ (authored or optimized native library), with measured optimization and
  fusion exploration. Low end-to-end ROI changes priority, not scope. A percentage pass alone is not done.
- **Audit every phase exit, then run the executable prefix gate.** Follow the
  [phase-exit rule](methodology-playbook.md#every-phase-exits-through-an-adversarial-audit-and-executable-gate):
  falsify the result, bind the audit to evaluated evidence and verify alignment with Xeon request-batch
  1..64 performance. Unresolved findings block advancement; self-audit does not replace tests or
  human approval. Individual technique-stage records feed the enclosing standalone phase's evidence.
- **Keep operator agreement separate from task recovery.** A more accurate
  standalone operator need not improve autoregressive answers. Match actual
  native operands, numerical boundaries and consumed prefixes before attributing
  a difference; equal target-row inputs do not prove equal attention KV history.
  Validate interventions on original answer batches and collateral-regression
  controls. If repeated tensor improvements fail to yield a net answer gain,
  return to the [spine's residual-gap checkpoint](methodology-playbook.md#residual-gap-decision-checkpoint),
  rather than extending a low-ROI precision sweep. No default promotion follows
  from cosine improvements or full-task aggregate parity alone.
- **Work the stages in order.** Each is more complex and *less portable* than the last; only advance when the
  earlier stage is exhausted or clearly cannot help. **Re-run the roofline after every stage.**
- **Keep the reference runnable.** Bind the retained oracle to the published numerical contract;
  a convenient torch/library baseline is not automatically a source-faithful oracle. A/B each change.
- **Measure correctly or not at all** (Stage 0): streaming/cold-cache, right build flags, `objdump`-verified
  ISA, replicated. A speedup measured wrong is worse than none.
- **Target per component, not the total %.** Decompose each kernel into **data-movement + compute +
  dispatch/overhead** by measured attribution and target *each*: data-movement ≥ 75% of the **operative** BW
  (DRAM if the working set exceeds cache; **cache BW if it fits** — not nominal DRAM), compute against a
  calibrated shape/dtype target, overhead measured and minimized. The roofline-% of *total* latency is diagnostic, not
  the target — and the nominal roofline can be the **wrong ceiling** (cache-resident / dispatch-bound ops).
- **A bound is a tested hypothesis, not a wall.** A measured bound prompts a **config sweep** (tiles / grain /
  effective-threads, via `grain_size`/task-count — **never per-forward `set_num_threads`**, an affinity cliff):
  it either *moves* the bound (ship the per-M optimum) or returns negative. "At ceiling" is valid **only after**
  the sweep shows no move *and* the attribution-motivated knob — **precision** where it hits the dominant
  component, or **authoring our own donor** inner loop when measurement localizes the bottleneck there — has
  been measured (a win *or* a published loss). Closing on assertion is the anti-pattern.
- **Lead with M=1, then sweep M=2–64.** M=1 has the highest overhead-to-work ratio, so it exposes the fixed-cost
  pathologies (alloc, dispatch, per-call pack) most clearly, and **techniques carry** (overhead-killing, fusion,
  access-pattern fixes generalize) while **code/config/ISA do not** (the BW ceiling cache→DRAM, the compute ISA
  AVX↔AMX, and the per-M config are earned fresh — AVX-512 often beats AMX at M=1 where tiles underfill). Gate:
  **best-case per M, bit-exact throughout, no regression at the throughput point M=B.**
- **The best ISA is per-(target, shape, M) — probe it, sweep it, dispatch adaptively.** AMX is *not* always best:
  it underfills **narrow or small-M GEMMs** where AVX-512 wins. **Probe** the target's CPUID flags
  (`uarch-perf-probe`; never infer the ISA from the part name — EMR has AMX **and** AVX-512-bf16/fp16; a client
  like Panther Lake has **no AMX**), **M-sweep** each candidate ISA at the real GEMM shape, **find the crossover**,
  and **dispatch the per-M optimum**. The donor dispatches its own ISA; your authored glue owns its ISA and needs
  an AVX2/scalar fallback for AMX/AVX-512-less targets. **Conformance-gate the switch** (ISA paths aren't
  bit-exact; a precision change like fp32-vs-bf16 is Phase-3-gated on *realistic* distributions; a dtype proxy
  like fp16-for-bf16 is perf-only). *Worked: indexer score GEMM — AVX-512 wins 2.6×@M1→AMX@M64 (narrow K=128/N=64);
  counter-example: sparse's fat GEMMs are already AMX-optimal, so the rule excludes them.*
- **Optimize the graph, not the node.** Your kernel is a **node** in the model's dataflow graph (discovered +
  externally verified in Phase 0). Before you trust a standalone result, check its graph context: the **real
  input dtype/layout the pipeline supplies** (a standalone fp32/contiguous assumption may be an *artifact*),
  the **producer→consumer fusion** available, the **shared operand** you can read once, and whether this node
  is even the **pipeline's bottleneck** (optimize the one that scales with the hard dimension). Enumerate the
  decision space the graph seeds (local axes: donor/ISA/precision/algorithm/layout/fusion; graph axes:
  input-dtype/cross-kernel-fusion/shared-residency/pipeline-priority) and **dispose of every axis explicitly**
  — an untested alternative is *named*, never silently absent. See
  [methodology §4 rule 11](methodology-playbook.md#4-per-kernel-performance-gap-ledger-model-agnostic).
- **Tiling has two faces — overhead *and* reuse.** Sharding into tiles fills cores and cuts per-call overhead
  (fewer/bigger tiles at low M), but a tile also lets you **reuse a loaded operand from cache instead of
  re-reading it from DRAM**. Where an operand is re-read (BW-bound, reuse factor > 1), block/order the loop so
  it is read **once** and reused — this raises effective arithmetic intensity and moves the op right on the
  roofline, **capped at the compute ridge** (reuse turns a BW-bound op compute-bound, then stops). **Predict**
  the floor first (reuse factor = total reads ÷ unique bytes → floor `redundant_bytes/BW` → `unique_bytes/BW`),
  size the tile jointly for reuse + cache-fit + core-fill, re-assess per M, own the *composition* not the
  donor's inner loop, and **validate on measured DRAM traffic** (operand read ≈ once), not latency alone. See
  Stage 3 and `cache-blocking-tiling`.

---

## The stages at a glance

```mermaid
flowchart LR
    S0["0 · Baseline &amp; measurement"] --> S1["1 · Classify (roofline)"]
    S1 --> S15["1.5 · Validate upside\n(cost-scaled ladder)"]
    S15 --> S2["2 · Donor-first"]
    S2 --> S3["3 · Parallelize &amp; tile"]
    S3 --> S4["4 · Fuse (kill DRAM round-trips)"]
    S4 --> S5["5 · Precision / BW"]
    S5 --> S6["6 · Vectorize / AMX / intrinsics"]
    S6 --> S7["7 · Prepack / BRGEMM"]
    S7 --> S8["8 · Validate &amp; publish"]
    S1 -.regime decides which stages help.-> S4
```

| stage | purpose | our skill(s) | gate that makes it trusted |
|---|---|---|---|
| 0 Baseline & measurement | a trustworthy number to optimize against | `establish-achievable-performance`, `high-information-runs` | streaming + flags + `objdump` ISA + sensitive correctness |
| 1 Classify (roofline) | name the bound; pick the right lever | `roofline-validation`, `model-roofline-analysis` | floor computed at the **right** hierarchy level |
| 1.5 Validate upside | prove the lever *wins* before committing (cost-scaled) | `kernel-feasibility-gate`, `overhead-attribution` | whole-op component model; predicted≠measured; Tier-1 microbench before an expensive pass |
| 2 Donor-first | reuse native primitives before replacing them | `kernel-authoring` (+ `assets/donor-kernel-map.md`) | replacements require measured justification against the best donor |
| 3 Parallelize & tile | fill the cores; keep the working set in cache | `openmp-parallelization`, `cache-blocking-tiling`, `sub-numa-clustering` | measured shape-specific thread count and NUMA placement |
| 4 Fuse | eliminate avoidable DRAM round-trips | `inter-kernel-fusion` + **FUSION GATE** | no materialized intermediate; residual justified |
| 5 Precision / BW | move fewer bytes at the reference's tolerance | `compute-from-native-precision`, `quantization-amx-int8` + **PRECISION/BW GATE** | source-conformed accumulation/rounding; additional lossy changes require approval |
| 6 Vectorize / AMX / intrinsics | use the full ISA; inline transcendentals | `amx-vectorization`, `cpu-gemm-amx-bf16` + **TRANSCENDENTAL RULE** | 512-bit confirmed; ULP measured; both exact+approx kept |
| 7 Prepack / BRGEMM | amortize layout; AMX-efficient contraction | `weight-prepacking-brgemm` | pack once; brgemm dispatched (`ONEDNN_VERBOSE`) |
| 8 Validate & publish | prove correct + record vs roofline | `roofline-validation`, `accuracy-oracle`/`f4_acceptance` | no-regression floor; F4 gates; the kernel page |

---

## Stage 0 — Baseline & measurement setup

**Purpose.** Produce a *reliable, reproducible* number to optimize against — and the reference to A/B against.

**How (our skills + concrete moves):**
- **Pin the baseline:** the torch/library op the kernel replaces, at the kernel's exact arithmetic contract
  (same shapes/dtypes/mask/output boundary). This is both the perf baseline and the correctness oracle.
- **Build flags (standard):** `-O3 -march=native -fopenmp -mprefer-vector-width=512 -DCPU_CAPABILITY_AVX512`.
  GCC defaults to 256-bit and ATen `at::vec` falls back to AVX2 in a JIT extension without the last two —
  `objdump -d <so> | grep -c %zmm` to **confirm the binary is actually 512-bit** (a mis-built "vectorized"
  variant was once wrongly rejected).
- **Measure STREAMING (cold cache), not warm.** Flush ≥2× the LLC before every timed call so inputs stream
  from DRAM. Warm buffer reuse lets an L3-resident working set re-read from cache and *flatters* the result
  (e.g. 37µs warm vs 62µs cold). Quote warm only as a labeled secondary (the fused-pipeline case).
- **Sensitive correctness:** random **and** heavy-tailed **and** edge inputs (masked `−∞`, all-masked, tails
  where `N mod VL ≠ 0`); a **mutation test** (perturb one input → output must change); `f4_acceptance`.
- **Problem size vs LLC:** compute the working set and compare to L3 — pick sizes deliberately above/below it
  and state which (a win that collapses once data leaves the LLC is the memory-bound signature).
- **Replicate:** ≥3 runs, cross-run median; flag the noisy column (torch baselines allocate temporaries).

**Gate:** the measurement obeys first-principles ordering and the right methodology — else fix the instrument
before optimizing.

## Stage 1 — Classify the kernel (roofline)

**Purpose.** Name the bound so you apply the *right* lever; most of the win comes from choosing correctly here.

**How:** compute the byte/FLOP contract → `floor = max(bytes/BW, FLOPs/peak)` vs the nominal peak; the

### Mandatory Critical Questions Every Kernel Performance Report Must Answer (Q1 / Q2 / Q3)

No standalone kernel optimization page (for any model) is complete until it answers **all three**
questions explicitly for **every** kernel in the model's journey:

- **Q1 — Compute roofline gap (per datatype: FP32, BF16, INT8, …):**
  - **(a) Gap:** What is the kernel's achieved GFLOP/s and FLOPs gap from the specified compute roofline
    (peak machine FLOPs or reproducible measured microbenchmark FLOPs) for each relevant datatype?
  - **(b) Reason:** Why does this gap exist (e.g., overheads, latency, small problem size / tile underfill,
    low utilization, memory-bound regime, non-GEMM ops)?
  - **(c) Mechanisms:** What concrete mechanisms (if any) can close or reduce this gap (e.g., ISA/dtype
    switch, AMX/AVX-512 tiling, custom microkernel, fusion)?
- **Q2 — Memory-bandwidth roofline gap (kernel AI vs. machine ridge AI):**
  - **(a) Gap:** What is the kernel's achieved memory bandwidth (GB/s) and bandwidth gap from the memory
    slope, and how does the kernel's Arithmetic Intensity (`AI = FLOPs / byte`) compare to the machine's
    ridge point (`ridge = compute_ceiling / memory_BW`)?
  - **(b) Reason:** Why does this gap exist (e.g., overheads, latency, small working set / size-limited
    operative BW, gather/strided access, cache residency, memory-path contention)?
  - **(c) Mechanisms:** What concrete mechanisms (if any) can close or reduce this gap (e.g., lower-precision
    storage/streaming, prefetch, cache blocking/reuse, eliminating intermediate DRAM round-trips)?
- **Q3 — Latency-bound kernels (neither compute-bound nor memory-BW-bound):**
  - If a kernel sits far below **both** the compute ceiling and the memory-BW slope, classify it explicitly
    as **latency-bound** (selection / dispatch / allocation / recurrence / fork-join overhead), explain
    **why** it is latency-bound, and state the **concrete mechanisms** to eliminate or mitigate that latency
    (e.g., adaptive serial dispatch at low M, fewer/coarser tiles, preallocated scratch, collapsing per-op
    OpenMP fork-join regions into a single cooperative region).

**Standard per-kernel Markdown template (place at the top of every kernel's deep-dive section, before detailed prose):**

```markdown
| Review Question | Answer (`<operating point>`, streaming, `<node>`) |
|---|---|
| **Q1a. Compute roofline gap (by dtype)** | Achieved `X GFLOP/s` — `Y%` of FP32 (`<peak>`, `100-Y%` gap); `Z%` of BF16 AMX (`<peak>`, `100-Z%` gap). |
| **Q1b. Reason for compute gap** | ... |
| **Q1c. Mechanisms to fix compute gap** | ... |
| **Q2a. Memory-BW roofline gap & AI vs. ridge** | Achieved `A GB/s` (`B%` of `<BW>`, `100-B%` gap); kernel `AI = C FLOP/B` vs. ridge `<FP32>` / `<BF16>`. |
| **Q2b. Reason for memory-BW gap** | ... |
| **Q2c. Mechanisms to fix memory-BW gap** | ... |
| **Q3. Latency-bound? (Why & mitigation)** | Yes / No — ... |
```
arithmetic intensity vs the ridge `peak/BW` tells BW- vs compute-bound. Then classify the **regime** and route:

| regime | signal | lever (stages that help) |
|---|---|---|
| **memory-bound @ DRAM peak** | achieved ≈ 80–100% DRAM BW | reduce traffic: **fuse** (4), **precision** (5), recompute vs load |
| **memory-bound below peak** | low BW, strided/indirect access | fix access pattern: **unit-stride/tile** (3), gather-not-scatter |
| **compute-bound** | AI > ridge | less work first (**fuse**/algebra), then **ISA/AMX** (6), **prepack** (7) |
| **latency / dispatch-bound** | tiny per-item work, many ops | **batch**, fully unroll, **fuse adjacent ops** (4); FLOP roofline is the WRONG ceiling |
| **cache-resident** | measured BW **above** DRAM peak | say so; DRAM tricks (streaming stores) *hurt* here |

> **A surprising roofline-% can be WRONG — question it.** One kernel read "27% of roofline / BW-bound" but was
> actually *exp-compute-bound AND cache-resident* (17MB fits L3). Two cheap checks: (a) working set vs LLC;
> (b) measured BW *above* DRAM peak ⇒ cache-resident, not a win. Beating your own "floor" means it was computed
> against the wrong level of the memory hierarchy.

**Gate:** the floor is computed at the hierarchy level the data actually comes from; the regime is named, not
assumed — and "already at the ceiling" is a *valid* outcome (don't invent headroom the regime forbids).

## Stage 1.5 — Validate a lever's upside before committing (cost-scaled)

**Integration is a separate investment decision.** A valid isolated win and
no observed task-accuracy loss do not require shipping a candidate. Measure
preparation-inclusive whole-operation cost at the actual serving signature,
then the relevant end-to-end workloads. A gathered `[N,K,D]` donor is not a
shared `[K,D]` masked serving kernel. Query count, shared-key count, visibility,
mask arrangement and cache state can jointly move the crossover; request batch
alone is not the operator geometry. Hold prompt length fixed before attributing
a difference to batch.

Record a scoped win, a loss or a decision not to integrate as a legitimate
outcome, without claiming the design space exhausted. Do not build a native
port and selector merely because a Python composition passed a task screen:
the final native/conditional path needs its own validation. Preserve immutable
evidence so a future workload can reopen the question without repeating discovery.
Worked example: [C4 campaign disposition](https://github.com/bharat-kaul/sglang-cpu-opt/blob/042756fe2a7c11185a5b58fcc51b0f8dee907e23/docs/dev/DSv4-serving-screen-401145-findings.md#archived-crossover-screen-401721-no-production-integration).

Classifying the bound (Stage 1) tells you *which* lever; it does **not** prove the lever will *win*. A roofline
that models **one component** (e.g. a GEMM's FLOPs) over-predicts when the op has other first-order costs the
lever doesn't touch — or *worsens*. *(Real case: sparse-attend's bf16-AMX looked like 2.6–4× from the GEMM
compute peak, but the op's value-GEMM, the fp32↔bf16 conversion casts, and small-M dispatch are first-order;
three bf16 configs all measured **slower** than the fp32 donor.)* Two rules and a cost-scaled ladder:

- **Rule 1 — model the WHOLE op, not one component.** Before claiming upside, decompose the op into its
  components (GEMM₁, GEMM₂, convert, softmax, reduce, dispatch), apply the lever to each, and confirm it moves
  the **dominant** component *and does not inflate the others*. A lever aimed at a non-dominant component (the
  GEMM when the op is already at 60% of roof) cannot deliver a large win however big its *local* speedup.
- **Rule 2 — predicted ≠ measured.** A roofline upside is a **hypothesis**, not a result. Label it "predicted,
  unvalidated" until a measurement promotes it — never publish a predicted multiple as an outcome.

**The ladder (cheapest-first; stop as soon as a tier kills the lever):**
1. **Tier 0 — analytical (free):** the whole-op component model above.
2. **Tier 1 — isolation microbench (~minutes):** measure the lever's *target primitive* in isolation at the
   **real shapes** (e.g. bf16 vs fp32 `at::bmm`, both GEMMs). Catches "the primitive doesn't actually get
   faster" (wrong ISA dispatch, small-M pathology) before any fused kernel is authored.
3. **Tier 2 — minimal variant (~1 job):** the simplest end-to-end form, measured **whole-call incl.
   conversions**. Catches interaction effects an isolated test can't (cache residency, dispatch, materialization).
4. **Tier 3 — full:** optimized variant + tolerance + replicate.

**When to run which — the ladder's cost scales with the *full pass's* cost.** **Cheap pass** (hours — most
standalone kernels): the cost screen can go from Tier 0 to a minimal measured variant after
the user-reviewed baseline/feasibility gate; cheap does not waive correctness, review or final
acceptance. **Expensive pass** (multi-day port, net-new kernel from scratch, scarce-HW time):
use Tier 1 before committing when it represents the proposed lever. **Emergent levers**
(cross-op fusion, cache-residency, dispatch restructuring) may have no faithful isolated proxy;
use the smallest matched pair/region experiment and document why it is the appropriate test.

**Gate:** no upside is published as a result without measurement; choose and record a representative
cost screen before committing expensive work. All kernels retain the canonical completion obligations.

## Stage 2 — Donor-first

**Purpose.** Reuse a tuned library before spending effort on a replacement.

**How:** where an optimized primitive exists — OneDNN (eltwise/softmax/reorder), ATen **cpublas BRGEMM** +
VNNI `pack`, `at::bmm`, MKL, LIBXSMM/TPP — **use it** and author only the irreducible glue (fused epilogue,
dispatch, tiling, gather, online-softmax composition). Author a net-new kernel when no donor covers the
contract or measured attribution justifies a replacement; compare against the best donor. *In the
DSv4 set, indexer-logits and sparse keep their GEMMs on the oneDNN/`at::bmm` donor and author only the epilogue.*

**Gate:** donor reuse is the starting point, not proof of optimality; replacements need measured evidence.

## Stage 3 — Parallelize & tile

**Purpose.** Use every core even at small batch, and keep each task's working set in L1/L2.

**How:** choose the parallel-region granularity so **all cores are filled even at M=1** — parallelize over the
*independent* axis (e.g. the compressor parallelizes over N×D-tiles, not N alone, so small batch still saturates
64 cores). Tile the reduction so the per-task working set is L1/L2-resident; serial-threshold tiny-total-work
cases (avoid thread-team spin-up that *regresses* at M=1). Pin threads once at init; one rank per NUMA domain
(`sub-numa-clustering`); first-touch each rank's data into its own socket.

**Tiling has two faces — pick the tile for both.** The *count* of tiles trades off overhead (fewer/bigger tiles
cut per-call dispatch at low M; see the M=1 rule), while the *size* of a tile sets **data reuse**: a tile held
in cache can be reused across the inner loop instead of re-read from DRAM. Where an operand is re-read
(BW-bound, reuse factor > 1), **block and order the loop so it is read once and reused** — e.g. the indexer
packs `q^T` once per request and reuses it across every S-tile, and keeps the scores L2-resident so the
epilogue reads them from cache (no DRAM round-trip). **Predict** the gain first (reuse factor = total reads ÷
unique bytes → the BW-floor drops from `redundant_bytes/BW` to `unique_bytes/BW`, **capped at the compute
ridge** — reuse turns a BW-bound op compute-bound, then stops), then **validate on DRAM traffic** (achieved
bytes ≈ unique operand bytes, not reuse× that — the `cache-blocking-tiling` gate). Re-assess per M: at small M
the working set is often already cache-resident (reuse is free; the lever is overhead), at large M it spills
cache so you must block to keep reuse before eviction.

**Gate:** cores filled at small M; no small-M regression vs the serial/torch path.

## Stage 4 — Fuse (kill avoidable DRAM round-trips)

**Purpose.** A BW-bound op that writes an intermediate to DRAM and re-reads it has *doubled* its traffic for
nothing.

**How (`inter-kernel-fusion` + the FUSION GATE):** keep the contraction in the donor GEMM but **fuse the
epilogue** (relu/scale/weight/softmax/reduction) so intermediates stay L1/L2-resident and never touch DRAM;
compose multi-step reductions as **one streaming pass** — online-softmax (running max/denom/accumulator,
never materialize the weight tensor), accumulate-once tiling (read x once, write y once). *This was the
compressor's first and biggest structural win: ~6 passes + a materialized `w[N,R,D]` DRAM temporary → one pass.*

**Gate (FUSION GATE):** prove there is **no avoidable intermediate round-trip**; record the irreducible
residual and *why* (e.g. keeping it would forfeit a near-roofline library GEMM).

## Stage 5 — Precision / BW

**Purpose.** Move fewer bytes by storing/reading at the lowest precision the *reference* tolerates.

**How (`compute-from-native-precision` + PRECISION/BW GATE):**
- **Reduced-movement candidate:** if compute already rounds an operand, storing that rounded form may
  remove bytes without changing what it consumes. Verify rounding/scale identity, all shared consumers
  and serving state before making that claim; include conversion/packing costs in the measurement.
- **SOURCE-CONFORMED ACCUMULATION:** use FP32 where the source contract permits, and preserve every
  published intermediate-rounding boundary. Final-only downconversion is not universally valid.
- **Conformance, not free:** a precision that changes the *reference* dtype (bf16 where the oracle is fp32) is
  a **conformance decision**, not a free lever — gate on the reference precision. *Ground it in the source:
  "run the compressor pool in bf16" contradicts `model.py` (`x = x.float()  # compression need fp32`) and
  measured a non-win (same speed, 4-orders-worse error, since `exp` must be fp32 regardless).*

**Gate (PRECISION/BW GATE):** original numerical boundaries and native packed storage preserved;
additional lossy changes require approval and numerical/task validation. Measure benefits and
conversion costs; movement precision can affect capacity, cache/operand feeding and DRAM traffic.

## Stage 6 — Vectorize / AMX / intrinsics

**Purpose.** Use the full ISA; stop relying on the compiler for the hot transcendental.

**How (`amx-vectorization`, `cpu-gemm-amx-bf16` + TRANSCENDENTAL RULE):** confirm 512-bit (`objdump %zmm`);
force FMA; register-block the accumulators (stay under 32 zmm to avoid spills); unit-stride, SIMD-lane-innermost
inner loops. For a transcendental-bound kernel, **hand-inline the `exp`/`erf`/`tanh`** (an industry-standard
minimax — Cephes/Sleef-class range-reduce + FMA poly + `2^n` bit-scale) to remove the non-inlined `at::vec`/
Sleef **call boundary** — that was the whole compressor Stage-6 win (at::vec Sleef 80.7µs → inlined Cephes
36.9µs warm, 2.2×). **Bound and keep both:**
- **Measure the ULP** vs an fp64 reference over the *real* argument range — **≈1 ULP bar for `exp`** (0.5 ULP /
  correctly-rounded is impractical for a hot vector kernel and isn't met by the reference stack either: GPU
  `ex2.approx` ≈ 2 ULP). A reduced-degree "fast" variant (several ULP) is acceptable only if the downstream
  (bf16/fp4 quant) demonstrably swamps it AND it is gated.
- **Guard the edge cases the approximation changes** (`exp(−inf) → ~1e-38`, not 0 → an all-masked guard).
- **Keep BOTH** the exact-`libm` path (bit-exact oracle) and the approx for the end-to-end accuracy A/B —
  never delete the exact path.

**Gate (TRANSCENDENTAL RULE):** industry-standard poly, measured ULP within bar, edge cases guarded, both
variants retained, F4-screened until the E2E task metric confirms.

## Stage 7 — Prepack / BRGEMM

**Purpose.** Amortize weight layout and feed the AMX contraction efficiently.

**How (`weight-prepacking-brgemm`):** VNNI-pack the reused operand **once** at load (bf16 VNNI2 `[K/2,N,2]`,
int8 VNNI4 `[K/4,N,4]` + per-col INT32 compensation for the u8×s8 trick); loop tiles so the brgemm M is large
(AMX-efficient) while enough parallelism remains at small N. For gather-GEMM, stage gathered rows into a
contiguous VNNI temp then brgemm (AMX has no gather) — but only when `M ≥ TILE_M` and the staged copy amortizes.

**Gate:** pack is done once (amortized); the intended ISA actually dispatched (`ONEDNN_VERBOSE`, throughput
magnitude — never trust capability flags alone).

## Stage 8 — Validate & publish

**Purpose.** Prove the optimized kernel is correct and record how close to the ceiling it got.

**How:** re-run `roofline-validation` after the final stage; enforce the **no-regression floor** vs the
torch fallback at *every* M (faster or at worst a tie; else dispatch to the library path at that M); run
`f4_acceptance` (output contract, finiteness, run-to-run **determinism**, selection `tie_eps=0`, screened
continuous vs a source-conformed oracle). Then publish the per-kernel record on the
[standalone-kernel performance page](kernel-pilot-performance.md): roofline floor + baseline + optimization +
analysis, streaming headline latency, the lever(s) applied, and the honest regime verdict. **Emit one
[performance-gap ledger](methodology-playbook.md#4-per-kernel-performance-gap-ledger-model-agnostic) row per
kernel** — classify the roofline-vs-measured gap (RECOVERABLE / WRONG-CEILING / AT-CEILING), attribute the
root cause, state the opportunity + expected effect, and assign the **owning phase** (kernel-authoring here,
or hand off to the Phase-2 integration backlog / Phase-3 accuracy ratification). A kernel is not "done" until
its gap is classified and any recoverable gap is mirrored to its owning queue. **Also publish a "what didn't
work, and why" record** (the attempted lever, its measured number, the root cause) alongside the wins — the
*why* of a rejection is as valuable as a win: it stops the same dead end being re-proposed.

**Gate:** no-regression floor holds; F4 hard gates pass; the published page exists (a chart alone is not the
deliverable — the roofline+pivot report pair + this page are); **every kernel has a gap-ledger row with an
owning phase** (no un-triaged gap).

**Canonical kernel performance page template (mandatory for all future models — reference exemplar: [nemotron-cascade3-kernel-performance.md](nemotron-cascade3-kernel-performance.md)):**
1. **Separate sections by precision** (Section 1: **Native BF16**; Section 2: **Opt-In INT8 / reduced precision** when applicable), with a direct GitHub Pages chart-viewer link at the top.
2. **Strictly `M`-only notation (`M` = tokens processed by the kernel)** — never mix `M`, `B`, and `T` across charts or headers.
3. **Two top-of-section charts:**
   - **Chart A (Line graph):** `% of Roofline Efficiency` across `M = 1..64` (best achievable per `M` across threads/knobs).
   - **Chart B (Paired EMR vs. GNR-AP bar chart):** Visually divided into **DECODE KERNELS (all at `[M=64]`)** and **PREFILL KERNELS (all at `[M=1024]`)**, with `[M=64]` / `[M=1024]` stamped on every bar.
4. **Exact 4-part per-kernel breakdown** for every authored and audited donor kernel:
   1. **Roofline calculation** (bytes, FLOPs, AI vs. ridge, EMR & GNR-AP floors vs. measured),
   2. **Optimizations done** (brief summary of C++/AVX-512/AMX work),
   3. **Why headroom remains** (explicit EMR vs. GNR-AP root cause),
   4. **Mitigation options** (concrete levers, or why nothing material remains at this precision).
5. **Multi-chiplet (GNR-AP SNC-3) standalone benchmarking rule:** Never benchmark sub-100 MB standalone kernels on GNR-AP as a single 128-thread process with `--interleave=0,1,2` — cross-SNC-3 OpenMP barriers and remote-chiplet traffic invert performance (`0.35–0.89×` EMR on DSv4 DSA/MHC in job `442436`). Always measure **3 truly concurrent SNC-local replicas per socket** (`--membind=0,1,2`, synchronized via POSIX `/dev/shm` barrier, sweeping right-sized `16t / 24t / 32t / 42t` per SNC) and report aggregate 1-socket `GB/s` or `TF/s` + effective latency (`per_rep_us / 3`). On DSv4 (`454834`), this immediately flipped all 7/7 production kernels to **`2.00–7.91×` EMR** and aligned standalone kernels 1-to-1 with E2E `DP6+EP6` (`2.77×` decode / `2.32×` prefill).
6. **Production-kernel parity rule:** Chart B must benchmark the **actual serving production kernels** (e.g., single-region `MXFP4 MoE`, `Shared FP8`, `M1 mhc_pre_fused`, `M2 BF16 AMX sparse attend`), retiring legacy pilot prototypes once fused or replaced in serving.

---

## What's different from a generic HPC-kernel guide

This playbook keeps the universal spine (measure → classify → algorithm/layout → intrinsics → validate) but is
distilled around **our** CPU-serving reality, which adds first-class stages a generic guide omits:
**donor-first** (Stage 2 — use the tuned library, don't re-roll it), the **fusion gate** (Stage 4), the
**precision/BW gate with the free-BW + conformance rules** (Stage 5), the **transcendental ULP + keep-both
rule** (Stage 6), and **correctness as a hard gate** throughout (`f4_acceptance`, `tie_eps=0`, source-conformed
oracle) rather than a closing checksum. Data-layout (AoS→SoA) folds into Stages 3/6 — our kernels are already
unit-stride SoA, so it is usually a non-issue, but check it when a loop will not vectorize.
