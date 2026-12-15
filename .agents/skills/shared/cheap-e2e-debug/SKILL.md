---
name: cheap-e2e-debug
description: "Use when a real-weight model can generate but the acceptance benchmark is too slow for debugging. Choose a quick scored end-to-end workload, reuse it for a clean performance baseline and a separate profiled replay, and bound investigation by the decision it can change."
---

# Choose a cheap end-to-end debug workload

**Shrink the workload, not the model or the claim.** The deliverable is a fast
test that can change a decision about the port. It is not a miniature proof
of leaderboard accuracy or production throughput.

1. **Write the decision first.** State the external acceptance target, the
   suspected failure that could block it, and what result would change the
   next action. Set a time/resource ceiling and a maximum number of diagnostic
   rounds. Count related follow-ups against the same ceiling, even when the
   suspected layer changes. Unused compute is not a reason to keep digging.
2. **Choose the cheapest discriminating workload.** Prefer a small public task
   with an objective scorer, a reusable independent reference and enough
   generated tokens to exercise prefill, cache updates, decode and answer
   extraction. Estimate load plus prompt and generation time from a pilot.
   Record the paths it misses: a short arithmetic task cannot validate
   long-context selection, tool use or vision. If that missing path is the
   suspected failure, choose another proxy.
3. **Freeze the comparison.** Separate known regressions, pilot examples for
   checking the template/cap/scorer, and untouched confirmation examples.
   Pin prompts, decoding, scorer, checkpoint and reference identity. Check
   truncations and parse failures before scaling. Compare each side to gold;
   count both directions of correctness reversal. Identical aggregate accuracy
   can conceal different failures. Reuse compatible saved outputs first.
4. **Use the same inputs for performance, not the same instrumented run.**
   On target hardware record clean prefill and decode time, input/output token
   counts, batch size and request boundary. Replay a typical and a longer case
   on the warm model with timers; verify unchanged tokens on the replayed
   prefix. Rank time by phase and keep an unattributed remainder. Label these
   numbers as proxy results; model-loop timing excludes queueing and transport.
5. **Exit by decision, not curiosity.** A repeatable scored regression or
   violated implementation contract earns a bounded same-input replay with a
   matched control. A specific defect earns a narrow fix and held-out retest.
   If only numerical differences remain and the next probe would not change
   the release decision, record them and return to acceptance. If a material
   risk is unresolved at the ceiling, stop that branch and present the human
   with the evidence, options, incremental cost and recommended choice.

Example: use a short scored math subset on the full chat checkpoint to test
generation and profile decode. If both systems miss an answer, that alone is
not a CPU regression. If a CPU-only miss persists, compare logits on the same
token history before collecting layer tensors. Do not silently substitute the
math score for the agreed external benchmark.
