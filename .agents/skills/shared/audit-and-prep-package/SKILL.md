---
name: audit-and-prep-package
description: "Use ONLY after explicit user go-ahead (e.g., 'Audit and Prep the package') as the FINAL stage after model optimization and accuracy signoff close. Audits the CPU implementation in source (eager == 0 strict provenance, native C/C++ AVX-512/AMX dispatch, zero bypassed kernels or redundant copies), checks for remaining intra-op/inter-op fusions and >10% E2E opportunities, consolidates all kernels into a clean external plugin (no framework fork) with a single default-ON launch preset, proves the exact final binary with adversarial unit parity + 3-node replicated real-weight E2E A/B + perf top-symbol/barrier attribution + full-set task accuracy signoff, publishes synced docs/charts/Q1-Q2-Q3 review cards, and delivers an upstream PR-handoff file map + one-command reproduction without raising the PR."
---

# Audit and Prep the Package (Final User-Gated Stage)

Final consolidation, verification, and handoff stage that prepares an enabled and
optimized CPU model implementation for local demonstration and upstream PR
handoff **without raising the PR**.

> **Mandatory User-Go-Ahead Gate:** Do **NOT** execute this stage automatically
> when optimization or accuracy signoff finishes. Wait for the user's explicit
> go-ahead (e.g., `"audit and prep the package"`). Never open an upstream PR as
> part of this stage; produce a clean, review-ready local package and handoff
> summary instead.

## When to Load

- **Trigger:** Explicit user go-ahead after Phase 2 (E2E optimization) and Phase 3
  (accuracy signoff) / `enablement-certificate` have closed.
- **Applies to:** Both workflow legs (throughput-enablement and new-kernel
  co-design) whenever a model is being packaged for local demo and upstream PR
  handoff.

## Four Mandatory Workstreams (execute in order)

### 1. Code & Wiring Audit (no assumptions — verify in source)
- Walk the **actual serving forward** for every hot operator family (attention
  prefill/decode, linear/quantized GEMMs, MoE routed + shared experts, residual
  / norm / routing / positional ops, output head) and verify in source that each
  op is implemented in native C/C++ with target SIMD/matrix intrinsics (e.g.,
  AVX-512 / AMX, `objdump`-verified) and **actually dispatched** in serving.
- Enforce **strict dispatch provenance (`eager == 0`)**: instrument hot-op call
  sites so strict mode raises immediately on any silent eager-framework fallback.
- Verify **native-precision compute** (`compute-from-native-precision`): zero
  widened weight materialization (e.g., no FP4/FP8 → BF16/FP32 load-time or
  per-forward copies).
- Flag and fix:
  - Any standalone-benchmarked C/C++ kernel bypassed or replaced by a slower
    variant in serving.
  - Any dead/rejected experimental code left in the hot library.
  - Any redundant `.contiguous()` copies, broadcasts, casts, duplicate calls, or
    per-layer thread-pool resizes (`omp_set_num_threads` / libgomp team-size
    thrashing).
  - Any remaining eager framework glue in the hot path.

### 2. Fusion & >10% E2E Opportunity Audit
- Review both **intra-op** and **inter-op** fusions at the target operating
  point(s): OpenMP parallel-region collapse, projection packing/fusion,
  attention absorb/decode/KV-write fusion, MoE epilogue + routed/shared fusion,
  and zero-allocation norm/residual fusion.
- Quantify any remaining **>10% E2E prefill or decode** speedup opportunities on
  the target CPU generation (e.g., EMR, and GNR if available).
- Any attempted optimization that measures slower or neutral is **reverted and
  documented as a first-class negative result** (never left in the final build).

### 3. Autonomous Local Execution (Consolidation & Proof on the Exact Final Binary)
- Work in a **clean git worktree** using the **external plugin + self-contained
  C++ kernel build workflow** (never fork the upstream serving repo, e.g. no
  `sglang/` fork, and eliminate scattered external `.so` dependencies).
- Replace manual multi-flag environment jungles with a **single clean default-ON
  launch preset** (e.g., `plugin/validate/launch_<model>_cpu.sh` + default-ON
  loader with strict provenance toggle).
- Prove the **exact same final optimized binary** with all four checks:
  1. **Adversarial unit parity & strict-provenance suite:** empty batch `M=0`,
     odd/unaligned batch sizes `M=1..64`, padded/inactive slots (`slot = -1`),
     varlen sequences, mixed weight dtypes, and negative test confirming strict
     mode raises on eager fallback.
  2. **3-node replicated real-weight E2E A/B benchmark:** clean medians across
     3 independent nodes comparing the prior milestone vs. the final consolidated
     package on both latency (B1) and throughput (batch) points, with `prov_gaps
     == 0` (`eager == 0`) and exact greedy token parity.
  3. **`perf` top-symbol & barrier attribution:** lightweight `perf record` /
     `perf report` on a separate non-timing run of the exact final binary,
     verifying compute symbols dominate and OpenMP barrier wait is bounded.
  4. **Full-set task accuracy signoff on the exact final binary:** run the full
     evaluation set (e.g., all 1,319 GSM8K questions, staggered across cluster
     shards to avoid NFS stampedes) pinned to the exact final `.so`, verifying
     task parity against the trusted reference oracle (e.g., GPU oracle).

### 4. Publish & Upstream PR Handoff Package (without raising the PR)
- **Roofline Q1/Q2/Q3 Review Cards:** verify every kernel section in the kernel
  performance journey doc opens with the standardized 2-column
  `Review Question | Answer` card (`Q1a/b/c`, `Q2a/b/c`, `Q3`) computed directly
  from committed CSVs/JSONs (marking unverified whole-caller counts `Pending`,
  never guessing).
- **PUBLISH-SYNC:** regenerate versioned charts from data, update `README.md`
  and E2E/kernel docs together, publish hash-bound PNGs to `gh-pages`
  (`publish_doc_images.py`), pass `check_doc_images.py`, and verify live `HTTP
  200` / browser rendering.
- **PR-Handoff Summary (no PR raised yet):** deliver a file-by-file mapping from
  every local plugin C++/Python/test file to its target upstream path (e.g.,
  `sgl-kernel/csrc/cpu/` and `sglang/srt/models/`), plus a **one-command local
  reproduction** for both the unit test suite and the real-weight E2E benchmark.

## Exit Gate (PASS requires ALL)
- [ ] Explicit user go-ahead recorded before execution.
- [ ] `eager == 0` (`prov_gaps == 0`) verified in strict mode on the final build.
- [ ] Zero upstream framework fork; single self-contained C++ library + single default-ON launcher.
- [ ] Adversarial unit parity suite passes; 3-node replicated E2E A/B + `perf` attribution recorded.
- [ ] Full-set task accuracy signoff completed on the **exact same final binary**.
- [ ] Docs, Q1/Q2/Q3 cards, `README.md`, and versioned `gh-pages` charts synced and verified (`check_doc_images.py` green).
- [ ] Upstream PR-handoff file map and one-command reproduction delivered (PR not yet raised).
