# DeepSeek-V4-Flash CPU — Upstream SGLang PR-Handoff Package

**Purpose:** Self-contained verification scorecard, upstream file-mapping specification, and one-command SGLang reproduction for handing our locally verified **DeepSeek-V4-Flash** (`DSv4`) CPU enablement (Stage 1 + Stage 2) to the upstream PR team.

---

## 1. Verification Scorecard (Same-Build Performance + Accuracy Closure)

| Gate | Status | Evidence (Committed in Repo) |
|---|---|---|
| **Native C++/AVX-512/AMX coverage** | **PASS (`eager == 0`)** | All **11 hot ops** (`compressor`, `indexer`, `k_norm_rope`, `mhc_combine_norm`, `mhc_pre_prologue`, `moe`, `q_norm_rope`, `rope_inplace`, `sinkhorn`, `sparse_attend`, `topk`) dispatched under `INTEL_CPU_DSV4_CK_STRICT=1` on all benchmark nodes and all 8 GSM8K shards ([stage12/prov_*.json](../plugin/validate/results/stage12)). |
| **Native precision (zero widened weights)** | **PASS** | Routed experts remain native packed **MXFP4** (W4A16 fused FP4→BF16 in-GEMM, ~200 GB total RSS → fits 1 NUMA domain at TP1). Shared experts remain native FP8 W8A16. |
| **Unit & bit-exact parity** | **PASS** | [test_dsv4_stage1_kernels.py](../plugin/validate/test_dsv4_stage1_kernels.py) passes all Stage-1 AVX-512/AMX ops (`cos ≥ 0.9999`); [dsv4_moe_single_region.h](../plugin/kernels/dsv4_moe_single_region.h) verified **bit-exact (`max_diff = 0.0`)** at `M=1, 32, 128` and identical token SHA-256 in 43L serving. |
| **3-node replicated real-weight E2E (EMR)** | **PASS (+16% to +60% 1-sock)** | Jobs `429141`/`429142` (Stage 1+2) + `437586` (M1 fused `mhc_pre` + M2 native BF16 AMX sparse attend): **1.28–1.60× prefill / 1.16–1.44× decode** cumulative on 1-socket 32t (`B32/S128`: **214.6 prefill / 46.4 decode**; `B1/S1024`: **191.5 prefill / 5.86 decode**, +23.8% decode from M1+M2); TP2 (64c) B32 **51.9 decode**, B64 **73.0 decode**. [Stage 1+2 JSON](../plugin/validate/results/dsv4_stage12_emr_429141_429142.json) · [M1+M2 JSONs](../plugin/validate/results/stage12_m12) · [Journey](e2e-wall-time.md#stage-1--stage-2-performance-improvement-journey-2026-12-14-real-weight-emr). |
| **Matched real-weight E2E (GNR-AP, 6-SNC `DP6+EP6`)** | **PASS (`2.77×` EMR decode)** | Job `442778` (`pcl-gnrap01`, 6 SNC-3 domains, 24 DDR5 ch, POSIX `/dev/shm`, `eager == 0` across 18/18 rank provenance files): **`295.1 tok/s/node` (`147.5/sock`, `2.77×` EMR, `82%` optimistic roof)** decode at `24t×6` (`B=32/SNC`), **`863.7 tok/s/node` (`431.8/sock`, `2.32×` EMR, `91%` optimistic roof)** prefill at `32t×6`, and **`5.92 tok/s` (`168.9 ms`)** `B=1` (`rep_ep`). Prior TP1/TP2 confirmation: job `430918` (`1.49–1.88×` prefill, `1.57×` decode). [EP6 JSONs](../plugin/validate/results/stage12_gnr_ep6) · [TP1/TP2 JSONs](../plugin/validate/results/stage12_gnr). |
| **Same-build full 1,311-Q GSM8K signoff** | **PASS (95.65%)** | Job `437602` (staggered 8 shards, 3.72 EMR node-hours) on the **exact Stage 1+2 + M1/M2 build**: **1,254 / 1,311 (95.65%)**, **0 invalid**, **`eager == 0`** across all 8 shards (**+0.68 pp** vs. matched GPU **1,245 / 1,311 = 94.97%**, +0.76 pp vs. Stage 1+2 **94.89%** `429394`/`429395`). [M1+M2 GSM8K JSONs](../plugin/validate/results/stage12_m12/gsm8k_437602). |
| **Per-kernel Q1 / Q2 / Q3 roofline cards** | **PASS** | Standardized 2-column `Review Question | Answer` cards (Q1a/b/c compute by dtype, Q2a/b/c BW & AI vs. ridge, Q3 latency-bound verdict & mitigation) at the top of every kernel section in [kernel-pilot-performance.md](kernel-pilot-performance.md#31-indexer-logits--onednn-donor--fused-epilogue). |
| **Docs & chart publication gate** | **PASS** | `check_doc_images.py` + `test_doc_images.py`; [dsv4_stage12_emr_v3.png](https://bharat-kaul.github.io/sglang-cpu-opt/images/768f34a7818543b869804b8436654491eace671dbfb9b1eac890881912e54201/docs/plots/dsv4_stage12_emr_v3.png) live (`HTTP/2 200`). |

---

## 2. Upstream File-Mapping Specification (Plugin → SGLang PR #1)

All production compute kernels below should be compiled AOT inside `sgl-kernel` (replacing runtime `torch.utils.cpp_extension.load()`), and the monkeypatches in `_dsv4_cpu_infra.py` should become native `if current_platform.is_cpu():` branches in SGLang.

| Local File (Lines) | Role | Target Upstream Path in `sglang` / `sgl-kernel` | PR Action |
|---|---:|---|---|
| [plugin/kernels/dsa_pilot/avx512_exp.h](../plugin/kernels/dsa_pilot/avx512_exp.h) (28) | Hand-inlined AVX-512 Cephes `exp512_ps` (~1 ULP) | `sgl-kernel/csrc/cpu/vec_exp.h` (or `vec.h`) | **Upstream AOT** |
| [plugin/kernels/dsa_pilot/compressor.cpp](../plugin/kernels/dsa_pilot/compressor.cpp) (388) | DSA online-softmax pool (`compressor_softmax_pool_fp32intrin`) | `sgl-kernel/csrc/cpu/dsa_compressor.cpp` | **Upstream AOT** (keep D1 + C1 oracle) |
| [plugin/kernels/dsa_pilot/indexer_logits.cpp](../plugin/kernels/dsa_pilot/indexer_logits.cpp) (446) | Tiled AMX BRGEMM + zero-copy `indexer_logits_shared` + small-S FP32 AVX-512 | `sgl-kernel/csrc/cpu/dsa_indexer.cpp` | **Upstream AOT** |
| [plugin/kernels/dsa_pilot/indexer_topk.cpp](../plugin/kernels/dsa_pilot/indexer_topk.cpp) (126) | O(S) `std::nth_element` selection (`N=1` serial, row-parallel, chunked) | `sgl-kernel/csrc/cpu/dsa_indexer.cpp` | **Upstream AOT** |
| [plugin/kernels/dsa_pilot/sparse_attend.cpp](../plugin/kernels/dsa_pilot/sparse_attend.cpp) (571) | Active-key-compacted oneDNN SGEMM + `exp512_ps` `sparse_attend_masked` (FP32 fallback) | `sgl-kernel/csrc/cpu/dsa_sparse_attend.cpp` | **Upstream AOT** (drop experimental rejected BF16 variants) |
| [plugin/kernels/dsa_pilot/sparse_attend_bf16_amx.cpp](../plugin/kernels/dsa_pilot/sparse_attend_bf16_amx.cpp) | **M2:** native BF16 Intel AMX `_tile_dpbf16ps` active-key-compacted `sparse_attend_masked_bf16_amx` (default-ON) | `sgl-kernel/csrc/cpu/dsa_sparse_attend_amx.cpp` | **Upstream AOT** |
| [plugin/kernels/dsa_pilot/sinkhorn.cpp](../plugin/kernels/dsa_pilot/sinkhorn.cpp) (93) | Fused 20-iter L1-resident Sinkhorn + adaptive serial dispatch | `sgl-kernel/csrc/cpu/mhc.cpp` | **Upstream AOT** |
| [plugin/kernels/dsa_pilot/combine.cpp](../plugin/kernels/dsa_pilot/combine.cpp) (51) | Accumulate-once MHC combine | `sgl-kernel/csrc/cpu/mhc.cpp` | **Upstream AOT** |
| [plugin/kernels/dsa_pilot/dsv4_elementwise.cpp](../plugin/kernels/dsa_pilot/dsv4_elementwise.cpp) | AVX-512 Q/K norm+RoPE, in-place RoPE, **M1** full-chain `mhc_pre_fused_cpu`, `mhc_post` | `sgl-kernel/csrc/cpu/dsv4_elementwise.cpp` (or `rope.cpp` + `mhc.cpp`) | **Upstream AOT** |
| [plugin/kernels/dsv4_moe_clamp.h](../plugin/kernels/dsv4_moe_clamp.h) (20) | Vectorized SwiGLU clamp epilogue (`dsv4_silu_clamp_mul`) | `sgl-kernel/csrc/cpu/moe.h` | **Upstream AOT** (wire into `moe_fp8.cpp` when `limit > 0`) |
| [plugin/kernels/dsv4_moe_single_region.h](../plugin/kernels/dsv4_moe_single_region.h) (411) | Single `#pragma omp parallel` region for 4-stage routed MXFP4 MoE + 3-stage shared expert + flat dynamic decode scheduling | `sgl-kernel/csrc/cpu/moe_fp8.cpp` | **Upstream AOT** (replaces multi-region fork-joins) |
| [plugin/kernels/dsv4_shared_clamp.h](../plugin/kernels/dsv4_shared_clamp.h) (12) | Runtime clamp toggle for shared expert donor | `sgl-kernel/csrc/cpu/moe_fp8.cpp` (`limit` param) | **Replace with explicit `limit` arg** |
| [plugin/intel_cpu_models/deepseek_v4_cpu.py](../plugin/intel_cpu_models/deepseek_v4_cpu.py) (67) + `dsa_*_cpu.py` (172) | Model registration + clean Python dispatch wrappers | `sglang/srt/models/deepseek_v4.py` & `sglang/srt/layers/attention/` | **Upstream** (default-ON on CPU) |
| [plugin/intel_cpu_models/_dsv4_cpu_infra.py](../plugin/intel_cpu_models/_dsv4_cpu_infra.py) (5,296) | Runtime CPU infra (MLA/DSA route-2 wiring, MXFP4 W4A16 prepack, `wkv_gate` row-major fix, chunked compressed-KV accumulator, radix-cache guard) + diagnostic/capture hooks | `sglang/srt/models/deepseek_v4.py`, `sglang/srt/layers/quantization/fp8.py`, `sglang/srt/mem_cache/deepseek_v4_memory_pool.py` | **Port production fixes only** (drop capture/TIMEIT/diagnostic hooks) |
| `_dsa_ckernels.py`, `_dsv4_moe_clamp.py`, `_dsv4_shared_clamp.py`, `dsv4_shared_quant_diagnostic.h` | Plugin JIT loaders & diagnostic toggles | *(Not needed upstream once AOT ops live in `sgl-kernel`)* | **Drop in PR** |

---

## 3. One-Command Local SGLang Reproduction

### A. Unit & Bit-Exact Kernel Parity (runs in <10 s on any AVX-512 Xeon)
```bash
source /scratch/$USER/venvs/sglang-cpu/bin/activate
python3 -B plugin/validate/test_dsv4_stage1_kernels.py
```

### B. Single-Socket Real-Weight E2E Benchmark (TP1, 32t)
```bash
source /scratch/$USER/venvs/sglang-cpu/bin/activate
source plugin/intel_cpu_models/dsv4_cpu_preset.sh tp1
numactl --physcpubind=0-31 --membind=0 \
  python3 -u plugin/validate/bench_dsv4_stage12.py \
    --model /scratch/bkaul/models/DeepSeek-V4-Flash --arm stage12 --tp 1 --reps 3 \
    --workloads "1:128:16,32:128:8,1:1024:8" --out /tmp/dsv4_stage12_tp1.json
```

### C. Dual-Socket Local-DRAM E2E Benchmark (TP2, 64c)
```bash
source /scratch/$USER/venvs/sglang-cpu/bin/activate
source plugin/intel_cpu_models/dsv4_cpu_preset.sh tp2
python3 -u plugin/validate/bench_dsv4_stage12.py \
  --model /scratch/bkaul/models/DeepSeek-V4-Flash --arm stage12_tp2 --tp 2 --reps 3 \
  --workloads "1:128:16,32:128:8,64:128:8,1:1024:8" --out /tmp/dsv4_stage12_tp2.json
```

### D. Same-Build Full 1,311-Question GSM8K Signoff (Staggered 8 Shards)
```bash
sbatch --array=0-3 --export=ALL,DSV4_GSM8K_TAG=verify,DSV4_GSM8K_NSHARDS=8 plugin/validate/run_gsm8k_dsv4_stage12_fullacc.sbatch
sbatch --array=4-7 --begin=now+60 --export=ALL,DSV4_GSM8K_TAG=verify,DSV4_GSM8K_NSHARDS=8 plugin/validate/run_gsm8k_dsv4_stage12_fullacc.sbatch
```

---

## 4. Scoped Follow-Up Opportunities (Post-PR #1 / PR #2)

1. **Full per-layer C++ cooperative decode driver** (extending single-region MoE to wrap norms, MHC, attention, and MoE in one `#pragma omp parallel` region per layer) — targets the remaining OpenMP fork-join wait across non-MoE ops *(est. 1.3–1.8× additional decode)*.
2. **Native BF16 AMX serving sparse attention** (wiring `sparse_attention_kernel/sparse_attn.cpp` from `origin/dsv4-tree-pilot`, 2.15× standalone over FP32) + **incremental sparse paged-MLA decode** (`O(context·topk)`) for long-context (`S ≥ 4K`) serving.
3. **Native FP8 `wo_a` GEMM** (re-enabling `_FP8_WO_A_GEMM` on CPU to halve `wo_a` weight traffic) and **fused `indexer_logits + causal_mask + topk`** epilogue.
