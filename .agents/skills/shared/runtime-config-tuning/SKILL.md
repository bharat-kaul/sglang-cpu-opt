---
name: runtime-config-tuning
description: "The FRAMEWORK/CONFIG lever, separate from kernel authoring: make already-optimal kernels actually run at their roofline by fixing thread count + affinity, OpenMP wait policy (idle-thread spin vs park — OMP_WAIT_POLICY/KMP_BLOCKTIME, a frequent root cause of a whole forward being uniformly slow or the 2nd forward collapsing), NUMA/SNC binding, OMP/env, TP-rank-to-domain mapping, weight prepack, and dtype/ISA dispatch — the settings that decide whether a kernel gets its cores and bandwidth. Use when overhead-attribution tags an op 'kernel far below its roofline floor' (isolated-fast but slow end-to-end), when scaling to tp>1, or when a whole run is uniformly slow (a config problem inflates everything). Cheap, reversible, and usually the highest-leverage first fix — no code. Reads uPP machine_constants.json for the core/BW budget; feeds roofline-validation."
---

# Runtime Config Tuning (make optimal kernels reach their roofline)

A certified-optimal kernel still misses its roofline if the runtime starves it of
cores or bandwidth. This is the **framework/config** bucket from `overhead-attribution`:
the kernel is fine, the *deployment* is wrong. It is the first thing to fix because it
is cheap, reversible, requires no code, and a single mis-setting inflates the WHOLE run.

**Origin lesson (this repo):** DeepSeek-V4-Flash MoE `fused_experts` measured ~1920 ms/call
while its isolated GEMM floor was ~0.33 ms and its fp8 weight-stream floor ~0.67 ms —
~1000–2000× above roofline. The kernel was not the problem; the tp=4 run set no
`OMP_NUM_THREADS` / `SGLANG_CPU_OMP_THREADS_BIND`, so each rank was thread-starved and
contended. No kernel work could have fixed that.

**Origin lesson 2 — the DECODE (M=1) thread cliff (this repo):** at decode the batch is 1
token, so every GEMM/op is trivially small and the cost is the parallel-for *barrier*, not
compute. Running the whole decode forward at the framework's default thread count (the full
NUMA-domain core count, e.g. 42) was catastrophic; a decode-wide cap swept sharply:

| threads | 8 | 16 | 24 | 32 | **40 (bound−2)** | 42 (bound) |
|---|---|---|---|---|---|---|
| decode s/tok | 0.563 | 0.429 | 0.306 | 0.182 | **0.062** | **12.8** |

Monotonic improvement up to `bound−2`, then a **~200× cliff at the full bound**: using *all*
domain cores leaves none for the main/framework/OS thread, so the barrier stalls on
descheduled worker threads. Two rules fall out:
- **Leave headroom.** Cap threads at ~`domain_cores − 2` for the M=1 decode phase; never use
  the full bound. Prefill (large M, compute-bound) is separate — it wants all cores.
- **Thread settings are PHASE-dependent.** The optimum for decode (barrier-bound, wants
  headroom) ≠ prefill (compute-bound, wants all cores). Cap per-phase (hook the decode
  forward), don't set one global thread count.
- **Decode throughput is a BATCHING win first, kernel second — but the THREAD-COUNT optimum does
  NOT simply scale with batch (this repo, measured in-model).** The batching win is real and large:
  per-token MoE cost fell 1.39 ms → 0.32 ms (4.4×) and BW efficiency 26% → 75% from M=1 → M=64 in the
  ISOLATED MoE kernel, and aggregate decode throughput rose ~10× (8→81 tok/s) B=1→32 through the real
  engine — purely from continuous batching, NO kernel change. **So profile decode at a REALISTIC
  serving batch, not M=1** (M=1 is the single-stream regime non-batching engines like Kimi-K3 are stuck
  in; a continuous-batching server escapes it). **BUT do not scale the thread cap off the isolated
  kernel's preference.** The isolated MoE wants MORE threads as M grows (M≥16 → 32); the WHOLE decode
  forward does not — measured in-model, a static cap of ~8 threads matched or BEAT a batch-aware cap
  that scaled to 32 at every batch (B=16: 63 vs 57 tok/s; B=32: 85 vs 81). Reason: the MoE is only
  ~37% of the decode forward; the other ~63% (attention/norms/MHC/dense) is barrier-bound at small
  batch and prefers FEW threads, and it dominates the composite thread choice. **Tune the decode thread
  count on the WHOLE forward in-model (it collapses to ~8 here), not on the isolated hot kernel** —
  the recurring "isolated microbench misleads" trap. Weight-streaming decode is BW-bound at every tier
  (K3 NVMe-streamed, this repo RAM-resident 4-bit); the throughput lever is amortizing the stream over
  the batch, not the kernel's thread count.
- **Confirmed dead-end: giving the hot kernel MORE threads than the rest of the (capped) forward does
  NOT help when the kernel is FRAMEWORK-bound in-model.** Tried raise-only MoE-decode-threads (MoE@32/64
  while the decode forward stays at 8) under passive wait — no change (B=32 84.9→85.5, noise). Reason:
  in-model the decode MoE sits ~4.5× above its isolated-kernel time (expert_apply 6.3 ms vs 1.39 ms at
  M=1) — it is dominated by the per-call dispatch/gather FRAMEWORK overhead, not the kernel's bandwidth,
  so the kernel's thread preference is moot in-model. Lesson: before chasing a kernel's thread/BW optimum,
  check the in-model-vs-isolated gap (`overhead-attribution`) — if the op is framework-bound, NO thread
  knob moves it; attack the dispatch/gather glue instead.
- **Isolated microbenches MISLEAD here.** An isolated M=1 GEMM on an idle node is *fastest at
  the full thread count* (0.017 ms @ 42) — the exact opposite of in-model, because idle has no
  framework threads to contend. You MUST measure in-model wall time (a per-op timer like
  `INTEL_CPU_DSV4_TIMEIT`), not an isolated kernel bench, to see the contention cliff.
- **Don't self-tune by sweeping across live decode steps — it's confounded.** Probing a
  different thread count on each of the first few decode steps mixes two confounds: each probe
  sits at a *different context length*, and resizing the thread pool upward charges the resize
  cost to the higher-thread probe. In this repo that in-run sweep picked threads=8 and rated the
  true optimum (40) as the *worst* — the exact inverse of the clean fixed-cap sweep. Use a
  **deterministic rule** (`domain_cores − headroom`) taken from an **offline fixed-cap sweep**
  (one fixed value per run, compare steady-state medians); never a live in-run search.
- **Single-OpenMP-runtime hygiene (GLM-5.3 finding, job `454900`):** Never import a `libiomp5`-linked extension (such as `sgl_kernel`) in the same timed process as a `-fopenmp` (`libgomp`) C++ extension without unifying the OpenMP runtime; two competing 64-thread pools degraded MoE DRAM BW from `260 → 203 GB/s` and `weight_packed_linear` to `29 GB/s`.
- **Cold-cache standalone benchmarks require `OMP_WAIT_POLICY=ACTIVE` (GLM-5.3 finding, jobs `454917` vs `454984`):** Under `PASSIVE` + small `GOMP_SPINCOUNT`, worker threads park during the `768 MB` LLC-flush pass and pay `~500–900 µs` of futex wakeup on every timed sub-ms call (making a `153 µs` / `657 GB/s` GEMM look like `1.1 ms` / `92 GB/s`). Always use `OMP_WAIT_POLICY=ACTIVE` (or warm the pool after `_flush()`) in standalone cold-cache kernel sweeps.
- **A thread cap tuned on a PROXY / dummy weights does NOT transfer to the real model.** The
  `bound−2` decode optimum above was found on a 4-layer perf-proxy with *dummy* MoE weights (a
  trivial MoE), so attention dominated and wanted many threads. On the REAL model the MoE is a
  heavy 256-expert `fused_experts` with its OWN steep inverse thread scaling (~0.1 ms @ 8 vs
  ~2 s @ 40), and it DOMINATES the decode forward — so the real-model whole-forward optimum
  collapsed to ~8 threads, ~5× lower than the proxy's 40. **Re-tune the thread count on the REAL
  weights** (real MoE compute), never ship the proxy's value. The dominant op sets the cap.
- **One cap tuned to the DOMINANT op — do NOT nest a second per-op cap inside it.** It is
  tempting to keep a high whole-forward cap (good for attention) and drop threads only around
  the MoE. In this repo, composing a per-op MoE `set_num_threads` INSIDE the decode-wide cap
  regressed decode ~200× (the per-op resize churns the parallel-for pool / re-inits the barrier
  every layer). Use a SINGLE cap set to the dominant op's optimum for the whole forward.
- **tp>1: you CANNOT cap threads per-forward — it DEADLOCKS.** `set_num_threads()` inside the
  forward desyncs the sgl_kernel shared-memory spin barriers (MoE dispatch / all-reduce) that
  were sized to the thread count at init — verified hang (even with gloo all-reduce; and a
  "set once, no restore" variant hung too because unequal-core domains give ranks different
  counts). For tp>1, leave headroom at LAUNCH via `SGLANG_CPU_OMP_THREADS_BIND` (bind each rank
  to its domain cores MINUS ~2) so the count is fixed once and the barriers size correctly. Note
  tp>1 M=1 decode is ~330× slower than tp=1 here regardless (barrier cliff per rank) — prefer
  tp=1 for memory-bound decode (see `sub-numa-clustering`).
- **TP HURTS a cap-needing decode when the model fits one domain — tp=1+cap beats tp>1 (measured).**
  Because the decode cap can't apply at tp>1 (deadlock), a barrier-bound M=1 decode is stuck at the full
  per-rank bind count. DSV4 full-43 dummy: GNR tp=2 (per-socket, 128 thr/rank, cap self-skipped) decode
  = 3.3 tok/s vs EMR tp=1+cap=8 = 9.3 (**2.8× WORSE**); prefill +11% (compute shards). So TP is a
  CAPACITY / prefill lever — for decode on a model that FITS one NUMA/SNC domain, tp=1 with the cap wins;
  extra domains buy nothing for decode. Shard (tp>1) only when the model does NOT fit one domain, and
  accept the decode-thread penalty then. (Cheap full-dummy GNR run killed the GNR-tp-for-decode idea
  before any full-weight bring-up — the perf-proxy ladder working.)

**Origin lesson 3 — OpenMP IDLE-THREAD SPIN-WAIT is the deeper cause; fix it FIRST (this repo).**
Much of "the decode thread cliff" and a separate "the 2nd forward is ~300× slower than the 1st"
pathology trace to ONE root cause: by default idle OpenMP workers **busy-wait** between parallel
regions (`OMP_WAIT_POLICY=active`; Intel/LLVM OMP `KMP_BLOCKTIME`=200 ms). With many threads and
sequential/nested regions (a transformer forward is thousands of small regions), the idle pool spins
on every core and **thrashes the next region** — so a forward that follows prior forwards collapses.
Measured (DSV4, 4-layer proxy, 64 threads): benchmark prefill **167 s** vs warmup 0.57 s (293×), and
decode **1.5 s/step**. Setting `OMP_WAIT_POLICY=passive` + `KMP_BLOCKTIME=0` (park idle threads) at
the SAME 64 threads: prefill **2.66 s (63×)**, decode **0.13 s/step (10×)**, reproducible. This is
scheduling-only → **token-identical** (no accuracy gate needed, just confirm ids).
- **Diagnosis signature:** a *uniform* ∝-work slowdown of a WHOLE forward (every op inflated by a
  similar factor), present on the 2nd+ forward but not the 1st, that SURVIVES process pinning
  (`numactl --physcpubind`) and disappears only at 1 thread → it's spin-wait, not op cost, not NUMA,
  not allocator, not thread *count*. (A standalone warm microbench of any single op looks fine; the
  pathology is contention BETWEEN regions, so it only shows in-model across multiple forwards.)
- **This REFRAMES Origin lesson 2:** the decode "cap threads at bound−2" and "never use the full
  bound" guidance is largely a WORKAROUND for spin-wait (fewer spinning threads = less thrash). With
  passive wait, uncapped decode at the full bound is fine (0.21 s, no cliff); the cap then buys only a
  minor M=1 win (0.21→0.13 s). **Apply the spin-wait fix FIRST (set once at launch, keep full
  threads); treat per-phase thread-capping as a small secondary lever, not the primary fix** — and it
  avoids the per-forward `set_num_threads` churn that the tp>1 / don't-nest rules warn against.
- **Beware the red herring:** `OMP_PROC_BIND=close`/`OMP_PLACES=cores`/`GOMP_CPU_AFFINITY` can
  *collapse* a framework that sets its own thread count (SGLang `init_cpu_threads_env`) down to 1
  thread — which "fixes" the cliff trivially by removing parallelism. Verify the thread COUNT held
  (log `torch.get_num_threads()` per forward) before crediting a pinning env. Prior art converges
  here: Kimi-K3 on the same Xeon uses `OMP_PROC_BIND=close OMP_PLACES=cores` + one rank/socket, set
  ONCE at launch, never retuned per-forward.

## The knobs (in leverage order), each vs a uPP-measured budget

**Capacity gate before a multi-replica load:** checkpoint size is not resident
model size, and neither includes all loading temporaries/page cache. Under
strict NUMA binding, domain-local memory can be exhausted while the node has
ample free RAM. Preserve scheduler and parent RSS/HWM/swap, resident pages by
domain, and domain free/anonymous/file memory before rejecting a sample.
Validate the first replica's load and isolated run before loading the rest.
Keep no-swap/locality criteria unchanged on retries; investigate the rejected
values rather than retrying the same launch. Avoid host-wide cache eviction,
swapoff or sysctl changes on shared machines. A failed load is not a kernel
performance result or proof that the steady-state model cannot fit.

Report replica latency separately from socket aggregate throughput; compare
viable replica counts on both machines and use a common concurrent interval,
not a sum of isolated rates or a domain-count multiplier.

0. **OpenMP wait policy (set FIRST, at launch).** `OMP_WAIT_POLICY=passive` + `KMP_BLOCKTIME=0`
   so idle workers park instead of spinning. Highest-leverage, zero-code, token-identical; prevents
   the inter-region spin-contention that inflates every multi-forward run (Origin lesson 3). Must be
   set BEFORE the OpenMP pool initializes (launch env / sbatch, not mid-process).
1. **Thread count + affinity.** Each TP rank must get a disjoint, NUMA-local core set.
   Set `OMP_NUM_THREADS` = cores-per-domain and bind (`SGLANG_CPU_OMP_THREADS_BIND`,
   `numactl --cpunodebind`/`--physcpubind`, `GOMP/KMP_AFFINITY`). Check against uPP
   `threading.cores_to_saturate_bw` and `meta.cpu_count / n_domains`. Symptom of failure:
   throughput flat vs threads, or all ranks on the same cores.
2. **NUMA / SNC binding + first-touch.** One TP rank per SNC domain, membind local; weights
   first-touched on the owning domain. Remote access costs the uPP `remote_bw_penalty`
   (~0.6 on GNR). Aggregate BW = `domains_used × per_domain_bw` only if sharded NUMA-local.
3. **TP-rank ↔ domain mapping.** #ranks should divide the domain count and shard heads/experts
   evenly; a bad map leaves domains idle (see `sub-numa-clustering`). **sglang asserts `dim % tp == 0`
   (QKV/MoE projection sizes, heads) — so valid tp is constrained by the MODEL, not the hardware domain
   count.** A model with 2^k dims (e.g. DSV4 proj=32768, 64 heads) accepts only power-of-2 tp {2,4,8,..},
   NEVER tp=6 — so a 6-SNC-domain node can't do one-rank-per-domain for it; fall back to tp=2 (per socket).
   Fail-fast cheaply on the perf-proxy before committing a scarce-node run.
4. **Weight prepack / layout.** Confirm the kernel's VNNI/packed layout is actually applied
   (`is_vnni=True` reaching a *packed* weight), else it falls off the fast path.
5. **Dtype / ISA dispatch.** Verify the intended ISA fired (`ONEDNN_VERBOSE=1`, kernel
   throughput magnitude) — capability flags false-negative on GNR. A silent fp8→scalar or
   AVX-512 fallback looks like a "slow kernel".
6. **Batching / grouping.** Grouped-MoE and gather kernels should process only the routed
   experts/rows, not the full set — confirm the op isn't streaming everything.

## Procedure
1. Get the op's isolated roofline floor (kernel-isolation) and the uPP core/BW budget.
2. Read the ACTUAL runtime state — threads, affinity, membind, packed-ness, dispatched ISA
   (a one-time diagnostic log of `torch.get_num_threads()` + weight shape/dtype at the first
   call is enough; worked example: the `[MOE DIAG]` line under `INTEL_CPU_DSV4_TIMEIT=1`).
3. Change ONE knob at a time; re-measure vs the floor; keep what moves it.
4. Re-run `roofline-validation`; if the op now sits at its floor, the config was the lever.

## Full hardware-envelope sweep (don't stop at 8 vs. 16 threads)
Once the Phase-1 native base layer is wired into the full model, run a fixed-config **hardware-envelope
sweep** across `{16t, 32t, full-socket, full-node / TP-per-socket}` × `{spin=0, spin>0}` (e.g.
`GOMP_SPINCOUNT=3000` under passive wait). Testing only small core counts (such as 8 vs. 16 on a
128-core node) misses both spin-wait wins and structural scaling walls. If throughput plateaus or
regresses before full-socket/full-node (GLM-5.3-Flash: `64t` and `128t` regressed on TP1 because
`block64_handoff.moe` ran 8 sequential per-expert OpenMP regions over cross-socket interleaved memory),
record the exact scaling blocker as a top-ranked gap-ledger item rather than stopping at 16 cores.

## Multi-Domain / Sub-NUMA (SNC / Chiplet) Parallelism Selection (Architecture-Agnostic)

Modern multi-socket and chiplet CPUs expose **`N_domains` memory/cache domains** (`lscpu` / `numactl --hardware`: e.g., 2 domains on 2-socket flat CPUs, 6 domains on 2-socket SNC-3 CPUs, or `8+` on future chiplet generations), often under fixed BIOS settings you cannot change. Treat `N_domains`, per-domain RAM `C_dom`, per-domain physical cores `P_dom`, and per-domain local BW `BW_dom` as **probed parameters** (`uarch-perf-probe`), never hardcoded constants:

1. **Strict domain-local OpenMP invariant (never span one thread pool across domains):**
   - Pin **physical cores only** (`--physcpubind=<local_phys_cores>`, excluding SMT siblings) and bind memory strictly to the same domain (`--membind=<d>`).
   - Spanning a single OpenMP pool across multiple SNC/chiplet domains with passive/spin barriers triggers severe barrier collapse (`6–10×` latency inflation) and cross-domain memory hops.
   - Cross-domain memory interleaving (`--interleave=d0,d1,...`) under a single rank is also slower than strict 1-rank-per-domain `--membind` once per-rank weights fit in `C_dom`.
2. **Choosing between Tensor Parallelism (TP) and Hybrid Data+Expert Parallelism (`DP-Attn + EP-MoE`) given `N_domains`:**
   - **Check capacity first:** `weights_per_rank + KV_and_state_per_rank + packing_headroom < C_dom`. If a TP2 rank approaches `C_dom` (e.g., `~250 GiB` in a `251 GiB` domain), weights spill across domains during packing and destroy local BW.
   - **Low-batch latency (`B = 1..4`):** pick the **largest `TP`** (`TP ≤ N_domains`, 1 rank/domain) that evenly divides attention heads (`H % TP == 0`) and fits `C_dom`. Every token gets `TP × BW_dom` local bandwidth across `TP` domains. *(Worked instance: TP4 across 4 of 6 GNR SNC-3 domains beat TP2 by `1.38×` at B=1.)*
   - **High-batch throughput (`B ≥ N_domains`) on MoE models when `H % N_domains != 0` but `E % N_domains == 0`:** do **not** leave `N_domains - TP` domains (33%+ of memory channels) idle! Use **`DP(N_domains)`-Attention (`TP=1` replicated non-routed weights per domain, each domain owning `B / N_domains` requests with ZERO attention all-reduce) + `EP(N_domains)`-MoE (`E / N_domains` routed experts per domain)** across **all `N_domains` domains**. This engages 100% of memory channels and cores, halves synchronization barriers (eliminating all attention all-reduces), and scales `mHC`/norm work linearly with `N_domains`. *(Worked instance: on 6-SNC GNR, `DP6-Attn + EP6-MoE` unlocked `1.84–1.92×` over EMR at B=8..64 with no BIOS change.)*
3. **Probe live loaded frequency — never trust scheduler feature tags:**
   - Before attributing any cross-generation gap to clock frequency, sample live `scaling_cur_freq` and `no_turbo` **during active decode/prefill** on the pinned cores. Scheduler tags (e.g., Slurm `notrb`) can disagree with actual loaded clocks and create false exonerations that hide real kernel/threading bottlenecks.

## Boundary with the other skills
- `overhead-attribution` DECIDES this is the lever (kernel-tagged, far from floor, isolated-fast).
- `sub-numa-clustering` owns the SNC math (domains, effective tp, capacity/divisibility).
- `openmp-parallelization` tunes intra-kernel threading of code you OWN; this skill tunes the
  runtime around kernels you may NOT own (framework/library), which is the common day-0 case.
- Never reach for kernel authoring while a config knob is still wrong — it wastes budget and
  hides the real cause.
