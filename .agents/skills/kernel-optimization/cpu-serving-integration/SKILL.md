---
name: cpu-serving-integration
description: "Use for two distinct stages: source-faithful reference serving bring-up before optimization, then production integration after every standalone kernel passes native C/C++ acceptance and review. Covers attention backend forward, paged KV layout, metadata and request identity. Temporary reference paths do not satisfy optimized completion."
---

# CPU Serving Integration (make the model actually run)

Authoring the novel kernels (kernel-authoring) proves the math; it does NOT make the
model serve. A modern arch's attention runs through a **backend forward** that calls a
serving kernel (e.g. `flash_mla_with_kvcache` / `flash_mla_sparse_fwd`) over a **paged
KV cache**, driven by per-query indices + metadata. Getting a running model means
porting THAT layer to CPU — a larger, distinct effort from the compute kernels it calls.

## Pipeline position
Per the [canonical acceptance policy](../../../../docs/methodology-playbook.md#canonical-acceptance-policy):
discovery → reference bring-up → correctness/profile → standalone optimization and review →
production integration → final validation/certificate. This skill serves both bring-up and
integration, with separate acceptance states. A missing feature may need a minimal reference
implementation before profiling; final compute kernels must all be C/C++.

## The serving-runtime surface (what to port)
1. **Attention backend forward.** The arch's backend (`<arch>_backend.py`) `forward`
   calls the CUDA serving kernel over the paged cache. Establish a source-faithful CPU reference,
   then dispatch accepted native C/C++ kernels in production. Know the attention form:
   - **MLA-absorbed** (DeepSeek): value == key (one latent), so
     `out = softmax(q·kᵀ·scale ⊕ per_head_sink)·k` — the per-head attention *sink* is a
     virtual key column dropped after softmax. `head_dim_v == head_dim`.
   - GQA/MHA: standard, k and v distinct.
2. **Paged KV cache pack/unpack.** The cache is a **packed byte buffer**, not plain
   tensors — you MUST reproduce the exact byte layout to write AND read it. DSV4 example:
   584 B/token = 448 fp8 nope + 64 bf16 rope (128 B) + 7 ue8m0 tile-scales + 1 pad, with
   nope/rope in the token region and scales in a separate per-page region (see
   `index_buf_accessor._set_k_and_s_torch` — it has an in-tree torch writer; write the
   matching **unpack**). Per-64-tile fp8 uses pow2 (ue8m0) scales: `val * 2^(scale-127)`.
3. **Metadata prep.** positions, compressed-attn metadata, page indices, topk lengths —
   several are Triton with torch fallbacks (route via `enablement-scope-discovery`).
4. **Gather.** Per query, gather its attended tokens via the page indices (+ compressed
   "extra" indices), unpack to bf16, attend.

## Staged plan for a SPARSE/DSA attention (accuracy validation is gated on REAL weights)
A sparse-attention arch (DSA) is a CHAIN, not one kernel — stage it, and know that only a
running path proves integration and only REAL weights prove accuracy (dummy weights give no
meaningful accuracy; the accuracy loop needs the full checkpoint / node run either way):
1. **Structural bypass (dense) FIRST** — force `need_compress=False` in BOTH prefill AND
   decode metadata (DSV4: decode's `make_forward_metadata_from_raw_decode` hardcodes it True
   and builds the compress-plan JIT — patch it too), no-op the compressor, force non-sparse
   attention. Gets the model GENERATING end-to-end (embed→attn→MoE→head) = structural proof,
   NOT accuracy. This alone clears the whole infra/dtype ladder.
2. **Then wire the sparse chain** to replace the bypass, one component at a time, each reusing
   the parity-validated compute kernels: (a) **compressor** — compress KV (from the dense KV
   stash, avoiding the paged state-pool) per-layer c4/c128 + rope-on-compressed; (b) **indexer**
   — `compute_weights`+`compute_q` (projections/rope/quant) then logits vs compressed keys;
   (c) **top-k** selection; (d) **sparse attend** over selected tokens + per-head sink.
3. **Validate accuracy on REAL weights** vs the arch's pure-torch reference oracle
   (`test/kits/.../dsa_attention.py`) — per-layer/logits then task. The unit kernels can be
   green while integration (weight sourcing, rope phase, index base, sink) is wrong, so this
   end-to-end real-weight check is the actual gate.
Cost note: the compute math is a handful of small kernels; the CHAIN INTEGRATION (weight
sourcing + state/stash plumbing + exact rope/index/sink matching) is the multi-week surface —
scope it as such in `enablement-scope-discovery`, don't discover it reactively.

## Reference-wiring-FIRST (the correctness backbone)
**Build the end-to-end serving path with fallback/reference kernels and make it RUN +
CORRECT *before* optimizing anything.** Per-kernel parity (kernel-authoring 1b) proves a
kernel's *math* but NOT its *integration*: a wrong paged byte layout, page-index, sink,
or metadata field passes unit parity and still yields garbage end-to-end. Only a running
reference serving path catches those. This ordering also surfaces the whole INFRA layer
(NUMA/TP, config adjustment, allocator, KV pool) that static analysis misses — reactively,
one break at a time, is how DSV4 revealed ~24 breaks; doing it deliberately front-loads them.

The reference path supplies source-conformed fixtures, not optimized completion. After
standalone acceptance and review, integrate native kernels and revalidate actual serving dispatch.

### The tiny-faithful config (makes it practical at any model size)
The user's fair objection — "the real model is 100s of GB, you can't iterate on it" — is
solved by a **tiny but architecturally-faithful config**: copy EVERY architecture *switch*
from the real config (attention form e.g. MLA, sparse/DSA on, hash/clustering layers on,
quant scheme e.g. fp8 block-quant, `head_dim`/rope/compress-ratios, `num_key_value_heads`)
but shrink the *dimensions* (2 layers, tiny hidden/experts) and use `--load-format dummy`.
It runs in **seconds on a login node**, exercises the **same code paths**, and hits the
**same wiring/infra breaks** (DSV4: reproduced the TP `num_key_value_heads` config bug and
the MoE/attention breaks on tiny, not on the 806 GB model). Debug the plumbing here; spend
expensive full-scale load cycles only on the final accuracy/perf run.
- **Faithful means the switches, not the sizes.** A tiny config with `num_hash_layers=0`
  or DSA bypassed is NOT faithful — it silently skips whole subsystems. Match every flag.
- **Keep optimized kernels behind a flag** so the reference path stays runnable, then
  **A/B-diff reference-vs-optimized on the same input** = an end-to-end correctness
  regression harness (stronger than unit parity).
- **What tiny-faithful + dummy weights does NOT catch:** (a) accuracy — needs REAL
  weights + `accuracy-oracle`; (b) weight-shape/quant-packing artifacts that differ from
  real (DSV4 dummy fp8 gave a spurious `packed_w1 260 vs 512` that real weights resolve —
  do NOT chase dummy-only shape bugs); (c) some scale-only bugs (memory/NUMA/TP capacity).
  Keep TWO run types: **structural/wiring** (tiny, dummy, cheap, frequent) and
  **accuracy+scale** (real weights, expensive, final).

## Procedure
1. Read the backend `forward` to get the interface (q/k/v shapes, compress_ratio, sink,
   which caches + index tensors) and the serving kernel's contract.
2. Get the AUTHORITATIVE attention math from the arch's **pure-torch test reference**
   (`test/kits/.../<arch>_attention.py`) — it is the oracle for the absorbed form + sink.
3. Port `forward` to torch: store KV (packed) → read caches → unpack → per-query gather →
   attention (reusing authored kernels) → return. Iterate on a TINY same-arch config.
4. Validate: (a) runs end-to-end; (b) `accuracy-oracle` — per-layer/logits parity + task
   vs a trusted reference (HF / GPU path) on REAL weights; (c) `model-profile-hotspots` →
   `roofline_vs_measured.py` for the perf proof (same machine config, labeled).

## Learnings (DeepSeek-V4, transferable)
- **Wiring/infra ≫ kernels in break-count.** The bring-up cleared ~24 breaks; almost all
  were plumbing (Triton→torch ports, config/TP, allocator, metadata, `input_ids`
  threading), not novel math. Front-load them with reference-wiring-first on tiny-faithful.
- **CPU multi-NUMA = TP across NUMA.** SGLang CPU sizes each rank's memory as
  `total/n_numa` and binds it to one NUMA node, so a model bigger than one NUMA node's RAM
  MUST be TP-sharded (tp = #NUMA, or a divisor of the head count). A tp=1 process OOMs at
  the single-node limit regardless of total RAM. On a node with more NUMA nodes than ranks,
  no explicit bind is needed; when ranks > NUMA nodes, set `SGLANG_CPU_OMP_THREADS_BIND`.
- **MLA breaks the generic unaligned-CPU-TP head padding.** `adjust_config_with_unaligned_cpu_tp`
  fires when `total_kv_heads % tp != 0`; MLA's single replicated latent KV head (1) always
  trips it and the GQA-oriented pad rewrites `num_key_value_heads` (1→N), violating the
  model's `num_key_value_heads == 1` invariant. Patch the pad size to 1 for MLA. General
  lesson: framework TP/config helpers assume GQA — verify they no-op for MLA/novel attention.
- **A novel-feature backend has no dense fallback** — DSA sparse attention IS the dsv4
  forward; you cannot bypass it to a dense path. Verify a fallback exists before
  planning any bypass (also in `model-profile-hotspots`).
- **Compute authoring ≪ serving port.** The novel DSA math (compressor/indexer/sparse)
  was a handful of small parity-validated kernels; the paged flash-MLA serving forward
  (unpack + absorbed attention + sparse gather + plan/state-pool) is the larger effort.
  Scope them separately in `enablement-scope-discovery`.
- **The paged cache is a packed byte layout** with a separate scale region — reproduce it
  exactly (there is usually an in-tree torch accessor for the write; mirror it for read).
- **v==k + sink** is the MLA-absorbed shortcut that makes the torch attention simple.

## Phase-1 → Phase-2 Wiring Closure Audit (mandatory before any E2E timing closes)
Distilled from GLM-5.3-Flash, where 7 follow-up switches were wired onto the unoptimized reference base
without carrying over the Phase-1 native decode base layer (`_glm5_native_kda`, composed
`block64_handoff.moe`, all-layer native mHC) — leaving **2.4×–2.7×** of already-qualified speedups
unused while E2E decode appeared flat (`1.001×`):

1. **No orphaned qualified kernels (dispatch-coverage check).** On a real prefill + decode step,
   every qualified Phase-1 C/C++ kernel in the campaign manifest must record `calls > 0` on its target
   phase (or carry an explicit, reviewed exclusion). Fail closed if any Python loop or reference
   fallback executes on a hot module (>2% of step time).
2. **Single-layer-to-full-model reconciliation.** Compare `measured_e2e_bucket_ms` against
   `num_layers × standalone_caller_ms` for every major module. Any ratio **> 1.25×** blocks phase
   closure and forces a call-path/wiring inspection before reporting results (GLM: KDA `918 ms` vs
   `34 × 7.6 ms = 259 ms` → 3.5×; MoE `1,733 ms` vs `42 × 13.7 ms = 577 ms` → 3.0× immediately
   exposed unwired fallbacks).
3. **All-layer promotion (never leave a fixture wired to one layer).** Single-layer fixtures are for
   authoring and parity only. Promote every layer-uniform kernel across all matching layers and assert
   `wired_layers == total_matching_layers` (GLM: promoting `mhc_pre/post` from layer 4 only to all 45
   layers cut `layer other` from `171 → 66 ms`, a 7–9% E2E win).
4. **Serving-variant identity (same kernel, not a slower twin).** Dispatch provenance must bind the
   **exact C++ symbol/variant** executed in serving — not just `c_kernel > 0` — and confirm it matches
   the promoted standalone kernel's algorithm/ISA (DSv4: standalone benchmarked oneDNN `at::bmm` +
   AVX-512 `exp512_ps`, while serving dispatched a naive scalar `sparse_attend_masked` twin; meanwhile
   `indexer_topk` was invoked twice back-to-back and `indexer_logits` materialized a `[N,S,D]` broadcast
   copy of shared `ck[S,D]`). Audit every `"fused_*"` CPU helper to ensure it is native C++/intrinsics
   and not a multi-pass eager PyTorch port (`_cpu_fused_q_norm_rope`, `_cpu_fused_k_norm_rope_flashmla`),
   and never reference symbols absent from the installed `sgl_kernel` wheel without an in-plugin or
   private donor build.

## PR-Handoff Readiness Gate (before handing local plugin work to an upstream PR team)
1. **Single default-ON preset:** expose one clean, reproducible SGLang launch with native kernels
   default-ON (no 10–15 opt-in env-flag jungle that silently falls back to eager PyTorch).
2. **Same-build accuracy + performance closure:** run full-set task accuracy (e.g., full GSM8K) on the
   **exact same final optimized build and runtime config** that produced the headline E2E numbers —
   never ship a split where accuracy was measured on a cold/8-thread config and performance on a
   different warm/32-thread config.
3. **Upstream file-mapping spec:** include a concise table mapping each local C++/Python file to its
   target upstream path (`sgl-kernel/csrc/cpu/`, `sglang/srt/models/`) plus a one-command SGLang
   reproduction and before/after `perf` + `eager == 0` provenance artifacts.

## Gate — the workflow's PROOF deliverable
Enablement is only "done" when the model **RUNS end-to-end on CPU**, is **accuracy-parity
vs a trusted reference** (accuracy-oracle, real weights), AND has a **published
roofline-target-vs-measured** perf artifact at a labeled machine config. Running without
accuracy, or accuracy without the perf-vs-roofline proof, is not done — the certificate
requires all three (enablement-certificate). That triple IS the thesis proof.
