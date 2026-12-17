---
name: high-information-runs
description: "Experiment-design discipline for when the RUN is the bottleneck (long model load + slow real-scale decode + serial cluster queue). Loop wall-time = num_runs x run_cost; you can't cut run_cost (real weights/scale), so cut NUM_RUNS: make each expensive run a MULTI-ANGLE probe that resolves several hypotheses at once, with a disposition matrix planned BEFORE submitting. Use when iterating on a model that takes many minutes to load and runs slowly, when cluster queue waits dominate, or whenever you catch yourself submitting one run to answer one yes/no question. Front-load every cheap in-situ probe onto one load; pre-screen the cheap-to-kill hypotheses off-line first."
---

# High-Information Runs (maximize dispositions per expensive run)

Start with the [mandatory infrastructure gate](../../../../docs/methodology-playbook.md#mandatory-startup-infrastructure-gate).
The timestamped inventory and per-node/rank/load-slot budget determine which parallel waves are
safe. This leaf implements that resource-aware plan; it does not override scheduler allocation,
source precision, oracle validity or publication configuration requirements.

An analytical end-to-end target does not require an expensive model run. First derive work
from source, reuse hardware calibration, and publish routing/reuse/utilization assumptions
with sensitivity ranges. Use short targeted microbenchmarks to refine material uncertainties.
Only propose a model run for a distinct validation question that cannot be answered cheaply.
If approved, collect clean timings and separate diagnostic observations in one resident-model
load where possible. Profiling alone is not an achievable floor. Preserve native execution and
check identical inputs/state/generated work across diagnostic and clean requests. Shared-resource
calibration must reproduce the replica layout, not merely the same node name.

## Full-accuracy waves: optimize completion time, not loader count

- Distinguish **allocated / waiting-to-load / loading / generating / complete**.
  Slurm RUNNING does not imply active inference. Report scored questions and
  completion artifacts, not just allocation counts.
- For a bandwidth-limited shared checkpoint, gate **weight loading** separately
  from generation. Release a load slot when the engine is ready; ready engines
  continue generating concurrently. Fixed sleeps may still overlap every loader.
  Record load-start/ready times and include queue/wait time in wall-limit planning.
- A two-loader cap is a starting hypothesis, not an optimum. Increase in a
  bounded step (for example 2 to 4) and judge **engines ready per minute plus
  overall completion time**, not only per-node load time. Include GPU readers.
  Record the before/after cohort and do not claim a replicated throughput result
  from one staggered campaign. Leave running generation untouched.
- Check mounts before staging: a path named `/scratch` may be shared NFS.
  Bulk prewarm/copy adds a full checkpoint read; local SSD staging needs capacity,
  checkpoint identity verification and enough reuse to amortize the copy.
  Avoid tmpfs for large models that compete with weights/KV for RAM. Preserve
  packed weights and existing native multithreaded loading; do not widen weights
  or add an unmeasured loader solely to shorten a one-off evaluation.
- Prefer a resident engine across batches when the agreed protocol permits it,
  but **do not silently change engine/cache lifecycle to save load time** during
  a matched accuracy comparison. Record such a change as a separate protocol.
- Checkpoint raw responses before analysis can fail. Test the real wrapper for
  loader failure, slot release and child-exit propagation; helper-only tests
  missed actual bookkeeping failures in the residual-gap campaign.
- Monitor both partial accuracy and completion at submission. After a tool/session
  interruption, verify the watchers still exist. Where accounting is unavailable,
  retain observed `scontrol` terminal states and require complete artifacts;
  disappearing jobs alone are not success. Replacement shards need an explicit
  shard-to-job map so intentional cancellations do not poison the remaining wave.
- ETA is **latest engine-ready time + measured remaining generation**, not
  fastest shard time or time since array submission. Use prior matched shard
  times until real chunks land, then update from the current run.

The full-task score is the objective; do not attach intrusive numerical traces
or precision variants to an accuracy run. A high-information accuracy wave
already answers baseline reproduction, aggregate gap, paired recoveries,
regressions and truncation/invalid rates from saved generations.

## Reusing evidence without forcing integration

- Compare partial accuracy on identical completed question IDs, not percentages
  from different subsets. Keep fresh matched and historical baselines separate.
- A bounded performance panel may reuse the resident accuracy engine, but reset
  scheduler and plugin state, bind initial input/cache anchors and forward
  schedules, and exclude warmup/capture work. Report the generation horizon;
  a handful of decode steps is not sustained throughput.
- Capture real operator operands once and sweep geometry without another model
  load. Do not confuse query rows with request batch, or compare different prompt
  lengths and call the effect batch scaling.
- A scoped win with broader losses can close as **record, do not integrate**.
  Do not automatically pay for a native port, selector and another accuracy
  wave. Preserve source-bound samples and the decision; a future port must earn
  its own numerical/task validation.

## ⛔ ASYNC-HEARTBEAT — never fire-and-forget a job then wait for a human to ask "is it done?"
A recurring velocity leak: submit an sbatch (or a long download/decode), then STOP and idle until the
operator prompts a status check. The submit→detach→human-prompt round-trip serializes the whole loop on
human attention. Kill it by making completion AUTO-WAKE the agent:
1. **Immediately after submitting any long job, launch a BLOCKING WAITER in the agent's ASYNC terminal**
   (`scripts/await_job.sh <jobid> [log] [hb_secs]`, or `sbatch --wait <script>`). The async terminal
   notifies the agent on completion → it wakes and dispositions the result with NO human prompt. The
   waiter also emits periodic HEARTBEAT lines (elapsed + last log line) for liveness and a DONE summary.
2. **Keep a WATCHLIST LEDGER** (one row per in-flight job: id, purpose, node, log, expected PASS signal,
   disposition-per-outcome); update at submit and at completion.
3. **Re-orient from the watchlist FIRST on every wake** — what's pending, did it land — before new work.
4. **Parallel jobs → one waiter each** (or one over the array); each completion wakes the agent. Don't
   serialize behind a single manual check.
5. **A waiter must CONFIRM completion, not trust one empty `squeue`.** `squeue -j X` returning empty can be a
   transient controller blip (or an instant crash) — concluding "done" on the first empty misfires (seen:
   a blip fired a watcher that then "combined" 0 shards; a crash looked like success). Confirm with `sacct`'s
   authoritative terminal state (COMPLETED/FAILED/TIMEOUT/…) before dispositioning; treat empty-squeue +
   non-terminal-sacct as "still running". If accounting is unavailable, retain observed `scontrol`
   terminal states and require complete artifacts. Verify the waiter's failure/unknown-state behavior
   before relying on it; an empty-queue fallback in `scripts/await_job.sh` is NOT completion proof.
6. **FAIL-FAST on the first partial — never pay the full wall to learn a run is bad.** Instrument long runs to
   emit a USABLE partial EARLY (checkpoint per unit of work — per chunk, per shard-chunk), read that partial
   against an EXPECTED threshold (prior known-good number, a published target, or a sanity floor), and
   `scancel` + fix if it's clearly off — instead of all-or-nothing. Corollary: the cheap PRE-CHECK that gates
   an expensive run should ITSELF be incrementally-checkpointed (a per-question/per-unit **sneak preview**),
   not one blocking call whose only signal is completion — else the gate is as slow to disprove as the thing
   it gates. (This repo: a chunked gsm8k shard surfaces ~150–300 Q within ~40 min of a 3 h run — enough to
   abort a regressed harness before burning the wall; a one-shot 16-Q pre-check gave no signal until it finished.)
   **ARM IT AUTOMATICALLY AT SUBMIT — do NOT rely on running the combine reactively ("when asked").** The
   sneak-preview is the accuracy analogue of the completion watcher in #5: right after launching the array,
   fire `scripts/sneak_preview.sh <array_jobid> <shard_glob> [floor] [min_q] [interval]` in the ASYNC terminal.
   It periodically combines the partial shard jsons, prints a running accuracy, and ALERTS (or `--abort`
   scancels) when accuracy falls below the floor or the invalid rate spikes — so the fail-fast triggers
   on its own within ~1 chunk. A codified-but-not-armed check is a check that silently does not happen; the
   anti-pattern (this repo) was treating "the skill says to sneak-preview" as done while the run burned
   un-watched until a human asked for a status. Arm the watcher at the same moment you arm `await_job.sh`.7. **Make the run OBSERVABLE, and NEVER probe a saturated server to "preview" it.** Two traps that waste wall:
   (a) piping a progress-bar tool through `tail`/buffering (e.g. `lm_eval … | tail -50`) hides tqdm + results
   until EOF → you can't tell slow from hung; stream unbuffered (`stdbuf -oL -eL …`, no pipe) and emit an
   incremental artifact (`--log_samples`, per-chunk json) so progress is readable from the LOG. (b) Poking a
   busy single-stream server (a `/v1/completions` probe, an extra client) to sneak-preview ADDS CONTENTION and
   SLOWS the very run you're measuring — on a CPU-bound server it can wedge it. Read progress from the log/artifact;
   if you need a real partial score, launch a SEPARATE small job, don't poke the running one. `/health` is the
   only safe instant poke. (This repo: completion-probing a saturated CPU gsm8k server stretched its wall and
   briefly wedged the detokenizer; the fix was log-only observation + a separate small `--limit` run.)
8. **Quote ETAs from the MEASURED per-unit rate, never a guess.** A wrong ETA repeated from intuition erodes
   trust and invites exactly the impatient probing that slows the run. Derive remaining-time from a real rate:
   the progress bar's `s/it` (e.g. tqdm `1/8 [07:02<49:16, 422s/it]` → ~7 min/item → size/ETA from that), or a
   prior run's per-unit cost (a chunked-shard json gives sec/question directly). If the rate is not yet
   observable, say "unknown until the first unit completes" instead of inventing a number — then surface the
   per-unit cost the moment it appears. (This repo: several ~15-min ETAs were wrong because CPU gsm8k is
   ~7 min/question — a fact that was knowable only once the bar rendered; guessing before that was the error.)
9. **NEVER wait on an unbounded `live == 0` multi-job loop — use a BOUNDED, HEALTH-CHECKING heartbeat.**
   An async watcher that only exits when *every* job leaves `squeue` goes silently deaf if one job fails early
   while sibling jobs hang until their 2-hour Slurm wall limit (DSv4 M1+M2 incident: A/B array died at ~25 min
   while 8 GSM8K shards hung in `GOMP_parallel` for 1h47m with zero auto-wake). Every async cluster watcher MUST:
   - **Cap each watch window at 10–15 minutes** (exit with `HEARTBEAT_TIMEOUT` so the agent automatically wakes,
     inspects progress, and re-arms if healthy);
   - **Exit immediately on any job failure** (`sacct` / `squeue` showing any task `FAILED`/`TIMEOUT`/`CANCELLED`,
     or a job exiting without its expected output artifact);
   - **Exit immediately on a >5-minute post-load log stall** (log byte-size unchanged for >5 min once weight load
     reaches 100%) so hung jobs are diagnosed and `scancel`ed within minutes;
   - **Gate real-weight waves behind a fast 2-layer dummy smoke job** (`--dependency=afterok:<smoke_job>`) and
     keep `TORCH_EXTENSIONS_DIR` on node-local `/tmp` (never shared NFS) with finite `GOMP_SPINCOUNT=3000` +
     ≥2 OS/watchdog headroom cores when pinning threads.
This is the control-flow dual of the disposition matrix: the matrix says what each outcome means; the
async-heartbeat guarantees the agent is actually there to read the outcome the instant it exists.

When the run is the bottleneck, **loop wall-time = num_runs × run_cost**. `run_cost` is
mostly fixed (real weights load + slow decode + queue wait), so the only lever is
`num_runs`. Cut it by designing each expensive run to **disposition several hypotheses at
once**, not one. The default trap — one ~35-min run per yes/no question — makes the loop
serial and slow; a single well-instrumented run can answer five.

## ⛔ MANDATORY PRE-SUBMIT GATE (default behavior — do NOT wait to be told)
Before launching ANY expensive run, satisfy this checklist. If you catch yourself submitting a run to
answer one yes/no question, STOP and widen it.
1. **List EVERY open hypothesis now** (all suspects, not just the top one).
2. **Instrument ALL of them in this one run** — multi-vector capture of every candidate op boundary on
   reference + target, keyed by `(layer, op, n_tokens, tp_rank)`.
3. **Write the disposition matrix** (outcome → rules in/out → next action). If a hypothesis can't be
   dispositioned as designed, ADD the instrument or don't submit.
4. **Fold in every "check next" caveat.** If you write "if X looks clean, next check Y", instrument Y in
   the SAME run. Deferring a follow-up to a later run is THE anti-pattern this skill exists to kill.
5. **Parallelize within the resource plan:** independent hypotheses → a WAVE across eligible nodes;
   co-plan CPU + GPU reference and overlap computation when budgets permit. Check `sinfo`/`squeue`
   first; serialize dependencies/shared mutable state and throttle shared-storage loading independently.
6. **Independence due-diligence BEFORE co-running/parallelizing** (a hidden dependency wastes the run):
   - **No shared mutable state:** each hypothesis's instrument/variant must not alter state the others
     read — env flags, weights, KV/caches, global counters, output-file keys, RNG, thread count.
   - **Capture vs variant:** a read-only CAPTURE (tap) can always be co-run. A VARIANT that changes the
     forward (e.g. force-bf16 A/B, force-dense) CONTAMINATES any other measurement of the "real" path in
     that run — allow at most ONE forward-altering variant per run, and only co-run captures that are
     INVARIANT to that change (e.g. a shadow comparing kernel-vs-reference on the same input).
   - **No result-dependency:** if designing hypothesis B's test needs A's outcome, they are SEQUENTIAL,
     not parallel — don't fake-parallelize; carry B once A is known (or instrument B's superset now).
   - **Distinct output keys:** rank/layer/op/token/file keys so co-captured signals don't collide.
   - If any fails → ISOLATE (separate runs/nodes) or SEQUENCE. Parallelism only pays when the branches
     are genuinely independent.

## The method
1. **Separate the expensive part from the cheap part.** Expensive = model load + a few
   slow steps. Cheap = anything measurable ONCE the model is resident: in-situ config
   sweeps, boundary sub-timers, ISA-dispatch checks, shape/dtype logs, in-process A/B of
   variants. Attach ALL cheap probes to ONE run — **one load, many answers**.
2. **Enumerate the open hypotheses first, then instrument ALL of them in one run.** Before
   submitting, list every open question; if the same load can answer five, don't submit a
   run that answers one.
3. **In-situ A/B and factorial sweeps.** Use the loaded model to time N configs in-process
   (as the MoE thread-sweep timed 4/8/16/60 threads in one call) and to A/B a fix vs
   baseline — resolving "which wins" WITHOUT a second run. Generalize a single-op probe to
   a per-op sweep so one run dispositions a *systemic* question across all ops.
4. **Write the DISPOSITION MATRIX before submitting.** A table: each measurable outcome →
   what it rules in/out → the next action. If a branch can't be dispositioned by the run as
   designed, ADD the instrument that would. This forces the run to be decisive, not merely
   data-gathering (which costs a second run just to interpret).
5. **Pre-screen cheaply; carry only the survivors — together.** Kill cheap-to-kill
   hypotheses on tiny / login-node / microbench first (free). The expensive run carries only
   the hypotheses that NEED real scale, and carries them ALL at once.
6. **Instrument the NEXT question now.** From the analytical ranking, anticipate the likely
   next bottleneck and add its probe, so the run that resolves the current one already holds
   the data for the next — collapsing two runs into one.
7. **Env-gated, inert-by-default probes.** One build must run in many modes without rebuilds,
   and instrumentation must never pollute a clean measurement (guarded timers/sweeps).

## Match the node to the run SHAPE (infra awareness cuts wall-time as much as instrumentation)
`num_runs × run_cost` also depends on WHERE you run. **MANDATORY PRE-LAUNCH GATE — execute every single
launch, no reflex `--partition=` default:**
1. **Classify the task:** portable correctness / weight-dump / capture / bisection can use compatible
   idle nodes; an ISA-specific path still needs the actual target capability. Perf/roofline FINAL =
   target HW/config only; GPU oracle = a compatible reference GPU allocation. Do not consume a scarce
   final-performance node for a portable capture when suitable alternatives are available.
2. **Check availability across ALL candidate partitions in one shot** before deciding:
   Discover accessible CPU AND GPU partitions first; then query their node/GRES availability and
   queues together. EMR/GNR/H200 names are site examples, never the complete hard-coded inventory.
3. **Pick by (task-class × availability × wave-count)**, then launch. Catching yourself send a portable
   capture to the scarce fast node — or waiting in its queue behind others — is the bug.
4. **GPU-centric rule (when the plan needs BOTH CPU and GPU runs):** co-plan them from startup.
   Size a legal TP configuration against per-rank load peak, KV/state/capture memory and topology;
   a reference must fit the forward, not merely the weights. Request devices through the scheduler,
   using its assigned IDs/visibility rather than claiming GPUs that only look idle in `nvidia-smi`.
   Prefer efficient allocations, not necessarily the fewest GPUs if that harms completion time.
   Overlap independent CPU/GPU computation while respecting quotas, shared mutable state and the
   combined checkpoint-reader budget. Different partitions can still contend on the same NFS mount.
Route by run shape:
- **Independent hypotheses (bisection, a variant sweep that can't be merged into one load) → fan out a
  WAVE across the many-node partition** (e.g. EMR/SPR with 7-8 idle nodes): N runs finish in ~1 run of
  wall-time instead of N. This is the parallel dual of a high-information run — when you CAN'T collapse
  to one run, collapse the wall-time instead.
- **A single decisive run → the FASTEST single node** (e.g. GNR), not the parallel farm. Don't default
  to the farm out of habit for a one-shot; but if the fast node is `alloc`/busy, a job already RUNNING
  on a slower node beats a PENDING job on the fast one — queue wait is part of run_cost.
- **The reference oracle lives on its own node class** (e.g. GPU box). Request a fitting scheduler
  allocation with legal TP and record the assigned GPU IDs; don't demand a whole node unnecessarily.
  Serialize jobs that share mutable global
  state (e.g. concurrent `nvidia-ctk cdi generate` clobber a shared spec → "unresolvable CDI devices").
- **Portability gates the choice.** CORRECTNESS is ISA-portable → run it anywhere idle (the farm).
  PERF is NOT → final numbers must be on the target HW, so a perf run can't be parallelized onto the
  farm; a correctness bisection can.
- **Pre-flight cheap probes on the login node / a tiny alloc** (shape/dtype/offline math) so the
  scheduled nodes only carry what needs real scale.

## Anti-patterns
- One-question-per-run serial iteration (the default) — each expensive run a single yes/no.
- Re-loading the model to flip one flag that could have been swept in-process.
- Gathering data with no disposition plan → a follow-up run just to interpret it.
- Carrying an already-cheaply-killable hypothesis into the expensive run.
- Defaulting to the parallel farm for a single decisive run (an idle FASTER single node wins), or
  blocking on a busy fast node when an idle slower node is already free (queue wait is run_cost).
- Running independent bisection hypotheses SERIALLY when idle nodes could run them as a parallel wave.

## Worked example (this repo)
The decode-slowness diagnosis. Serial version: run 1 "is MoE the cost?", run 2 "is it
threads?", run 3 "which thread count?", run 4 "does it hit other ops?", run 5 "what's in the
unattributed 45%?" — five ~35-min runs. Batched version: ONE run carries
overhead-attribution tags (all ops → the share split), a per-op in-situ thread sweep
(systemic vs MoE-only), the MoE-fix A/B (autotune pick + effect), and dense/norm/lm_head
sub-timers (the 45%) — dispositioning the whole "decode" question in a single load.

## Disposition-matrix template
| Instrument in the run | Outcome | Rules in / out | Next action |
|---|---|---|---|
| overhead split (kernel/torch/framework) | which bucket dominates | picks the lever class | route to the bucket's skill |
| per-op thread sweep | which ops scale inversely | MoE-only vs systemic | point cap vs decode-wide thread-fit |
| fix A/B in-process | Δ vs baseline | confirms/denies the fix | ship or discard, no extra run |
| sub-timers on the unattributed | where the residual is | dense vs norm vs lm_head | next kernel/config target |

## Ties in
- `model-profile-hotspots`: this is HOW to run that empirical tier when runs are expensive.
- `overhead-attribution`: its boundary timers + in-situ ISO are the cheap probes to batch.
- `uarch-perf-probe`: the off-line pre-screen (login node / microbench) before the expensive run.
