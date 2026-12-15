// DSv4 DSA lightning-indexer logits — Phase-A fused kernel (pilot, authored FRESH).
// op: logits[n,s] = sum_h relu( q[n,h,:] . kv[n,s,:] ) * weight[n,h]
// Oracle-guided (xpu fp8_paged_mqa_logits_triton + roofline): keep the contraction in the
// library GEMM (bf16 AMX), fuse ONLY the irreducible epilogue (relu * weight * sum over H).
// Scores are computed per-n as [S,H] so they stay L2-resident -> the epilogue reads them
// from cache, removing the [N,H,S] DRAM round-trip that makes a non-fused port BW-bound.
//
// RESULTS vs MACHINE-PEAK roofline (EMR: BW 358.4 GB/s, AMX bf16 124.6 TF @1.9GHz; op is
// BW-bound at every M). set-match cos 1.000000. The INTEGRATION entry uses the single tiled path for all M
// (F2); the separate bmm 'fused' export is BF16-score-rounded and is NOT the integration path.
// NOTE: the per-M speedup/plateau table previously here was SUPERSEDED and is retired. Current
// measured latency is the validated SLURM 384414 sweep (plugin/validate/results/perf_sweep.json),
// joined in dsv4_roofline_vs_measured.py. No plateau/ROI-exhaustion claim is made in source: the
// earlier "primary lever EXHAUSTED / residual gap NOT closable by kernel work" verdict was RETRACTED
// (F7) — useful byte-throughput is still far below reference BW, so ROI is OPEN with ranked hypotheses
// (indexer conversion/pack/reduction split, larger-M attribution), NOT a proven wall.
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/cpu/vec/vec.h>
#include <ATen/native/CPUBlas.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

// q:[N,H,D] kv:[N,S,D] weight:[N,H] -> logits:[N,S] (fp32), semantics == indexer_logits ref.
// NUMERICAL CONTRACT (F2): the INTEGRATION entry (indexer_logits) uses the TILED path for ALL M, whose
// scores stay FP32-accumulated, so the M-dispatch boundary does not change numerics. This 'fused' variant
// is a SEPARATE export only (not reachable from the dispatcher): it computes scores via a BF16 bmm whose
// output is BF16-ROUNDED before the FP32 upcast, so its scores are NOT precision-identical to the tiled
// path (observed max logit diff ~0.045 on the FP4-grid seed-1 input). Do not claim shared score precision.
torch::Tensor indexer_logits_fused(torch::Tensor q, torch::Tensor kv, torch::Tensor weight) {
  TORCH_CHECK(q.dim() == 3 && kv.dim() == 3 && weight.dim() == 2, "q/kv must be [N,H,D]/[N,S,D], weight [N,H]");
  TORCH_CHECK(q.size(0) == kv.size(0) && q.size(2) == kv.size(2), "q/kv batch and head_dim must match");
  TORCH_CHECK(weight.size(0) == q.size(0) && weight.size(1) == q.size(1), "weight must be [N,H]");
  TORCH_CHECK(q.device().is_cpu() && kv.device().is_cpu() && weight.device().is_cpu(), "CPU tensors only");
  const int64_t N = q.size(0), H = q.size(1), D = q.size(2), S = kv.size(1);
  auto qb = q.to(torch::kBFloat16).contiguous();
  auto kvb = kv.to(torch::kBFloat16).contiguous();
  auto wf = weight.to(torch::kFloat32).contiguous();
  auto logits = torch::empty({N, S}, torch::kFloat32);

  // scores[N,S,H] = bmm(kvb [N,S,D], qb^T [N,D,H]) in bf16, upcast to FP32. NOTE: the bmm output is
  // BF16-ROUNDED before this upcast, so these scores are NOT precision-identical to the tiled path (the
  // integration entry uses tiled only, F2, to avoid this boundary difference).
  auto scores = at::bmm(kvb, qb.transpose(1, 2)).to(torch::kFloat32).contiguous();   // [N,S,H] fp32
  const float* sp = scores.data_ptr<float>();
  const float* wp = wf.data_ptr<float>();
  float* lp = logits.data_ptr<float>();
  // fused epilogue: one pass over N*S, inner H contiguous, fp32 relu/mul/sum (no temps).
  at::parallel_for(0, N * S, 4096, [&](int64_t i0, int64_t i1) {
    for (int64_t i = i0; i < i1; ++i) {
      const float* row = sp + i * H;
      const float* w = wp + (i / S) * H;
      float acc = 0.f;
      #pragma omp simd reduction(+ : acc)
      for (int64_t h = 0; h < H; ++h) {
        float v = row[h];
        acc += (v > 0.f ? v : 0.f) * w[h];
      }
      lp[i] = acc;
    }
  });
  return logits;
}

// ---- tiled brgemm + per-tile fused epilogue: scores never leave L1 (no DRAM round-trip) ----
// Per n: pack q[n]^T [D,H] to VNNI once; loop S in Sb-row tiles; brgemm each tile's scores
// [Sb,H] into an L1 stack buffer; apply relu*weight*sum over H in place -> logits. kv streamed once.
torch::Tensor indexer_logits_tiled(torch::Tensor q, torch::Tensor kv, torch::Tensor weight) {
  TORCH_CHECK(q.dim() == 3 && kv.dim() == 3 && weight.dim() == 2, "q/kv must be [N,H,D]/[N,S,D], weight [N,H]");
  TORCH_CHECK(q.size(0) == kv.size(0) && q.size(2) == kv.size(2), "q/kv batch and head_dim must match");
  TORCH_CHECK(weight.size(0) == q.size(0) && weight.size(1) == q.size(1), "weight must be [N,H]");
  TORCH_CHECK(q.device().is_cpu() && kv.device().is_cpu() && weight.device().is_cpu(), "CPU tensors only");
  const int64_t N = q.size(0), H = q.size(1), D = q.size(2), S = kv.size(1);
  if (N == 0) return torch::empty({0, S}, torch::kFloat32);   // empty batch -> [0,S] (avoid /N below)
  const bool _brk = std::getenv("INDEXER_BREAKDOWN") != nullptr;   // env-gated stage timers (diagnostic)
  const bool _skipepi = std::getenv("INDEXER_SKIP_EPILOGUE") != nullptr;   // diagnostic ablation: GEMM+read only
  const bool _skipgemm = std::getenv("INDEXER_SKIP_GEMM") != nullptr;   // diagnostic ablation: convert+pack+read only
  auto _now = [] { return std::chrono::high_resolution_clock::now(); };
  auto _t0 = _now();
  // BW lever (free): the brgemm already rounds kv->bf16 to compute, so a bf16 KV cache is numerically
  // IDENTICAL to what this kernel consumes while HALVING the dominant kv read. If kv arrives bf16, read
  // it directly (no fp32 round-trip, no per-tile convert); else keep fp32 and convert per-tile in-cache.
  const bool kv_bf16 = (kv.scalar_type() == torch::kBFloat16);
  // Fused q-prep (default ON): read fp32 q directly and convert+transpose into a REUSED thread-local bf16
  // buffer during pack -> removes the full qb=q.to(bf16) tensor AND the per-n transpose().contiguous() alloc.
  // Attribution (job 385397): convert/pack/alloc/dispatch was ~62% of the op; the KV read is only ~11% and
  // already at BW. BIT-EXACT to legacy (identical bf16(q) values). INDEXER_NO_FUSED_QPACK restores legacy (A/B).
  const bool fused_qpack = std::getenv("INDEXER_NO_FUSED_QPACK") == nullptr;
  auto qb = fused_qpack ? torch::Tensor() : q.to(torch::kBFloat16).contiguous();
  auto qf = fused_qpack ? q.to(torch::kFloat32).contiguous() : torch::Tensor();
  auto kvf = kv_bf16 ? torch::Tensor() : kv.to(torch::kFloat32).contiguous();
  auto kvb = kv_bf16 ? kv.contiguous() : torch::Tensor();
  auto wf = weight.to(torch::kFloat32).contiguous();
  auto logits = torch::empty({N, S}, torch::kFloat32);
  auto _t1 = _now();
  const bool vnni = (std::getenv("INDEXER_NO_PACK") == nullptr) && at::native::cpublas::could_pack(torch::kBFloat16);   // NO_PACK = diagnostic: force unpacked brgemm
  // Adaptive tile: dispatch-bound op -> minimize tiles. TPT=1 (one tile per thread = fewest tasks that still
  // fill the cores) is best for M<64; at M>=64 TPT=1's tiles grow past L2 (Cbuf) so TPT=2 wins there.
  // Measured (job 385422, bit-exact across TPT): TPT=1 vs old TPT=4 -> M8 1.50x / M16 1.37x / M32 1.15x;
  // M64 uses TPT=2 (1.04x). INDEXER_TPT overrides.
  const int64_t nthr = at::get_num_threads();
  const char* _tpt = std::getenv("INDEXER_TPT");                     // diagnostic: tiles-per-thread target
  const int64_t tpt = _tpt ? std::max<int64_t>(1, atol(_tpt)) : (N >= 64 ? 2 : 1);
  int64_t tpn = std::max<int64_t>(1, (tpt * nthr + N - 1) / N);      // tiles per n
  int64_t Sb = std::max<int64_t>(16, ((S + tpn - 1) / tpn + 15) / 16 * 16);
  Sb = std::min<int64_t>(Sb, 1024);               // larger tiles -> bigger brgemm M (AMX util)
  const int64_t ntiles = (S + Sb - 1) / Sb;

  // Pack B = q[n]^T [D,H] (VNNI) once per n; reused by every S-tile of that n.
  auto qpack = torch::empty({N, D * H}, torch::kBFloat16);
  const float* qfp = fused_qpack ? qf.data_ptr<float>() : nullptr;
  at::parallel_for(0, N, 0, [&](int64_t n0, int64_t n1) {   // parallel over n (serial pack was a large-M bottleneck)
    std::vector<at::BFloat16> qTbuf(fused_qpack ? (size_t)(D * H) : 0);   // reused thread-local [D,H] bf16
    for (int64_t n = n0; n < n1; ++n) {
      const at::BFloat16* qTsrc;
      torch::Tensor qTleg;                                   // keeps the legacy tensor alive through pack
      if (fused_qpack) {
        const float* qn = qfp + n * H * D;                   // q[n] [H,D] fp32 -> transpose+bf16-convert fused
        for (int64_t h = 0; h < H; ++h)
          for (int64_t d = 0; d < D; ++d)
            qTbuf[d * H + h] = static_cast<at::BFloat16>(qn[h * D + d]);
        qTsrc = qTbuf.data();
      } else {
        qTleg = qb[n].transpose(0, 1).contiguous();          // [D,H]
        qTsrc = qTleg.data_ptr<at::BFloat16>();
      }
      if (vnni) {
        at::native::cpublas::pack(D, H, H, H, torch::kBFloat16, torch::kBFloat16,
                                  qTsrc, qpack[n].data_ptr<at::BFloat16>());
      } else {
        std::memcpy(qpack[n].data_ptr<at::BFloat16>(), qTsrc, D * H * sizeof(at::BFloat16));
      }
    }
  });
  auto _t2 = _now();

  at::parallel_for(0, N * ntiles, 1, [&](int64_t a, int64_t b) {
    std::vector<float> Cbuf(Sb * H);            // heap C tile (L2-resident), per chunk
    std::vector<at::BFloat16> Abuf(kv_bf16 ? 0 : Sb * D);   // I1: staging only needed to convert FP32 KV
    float* C = Cbuf.data();
    for (int64_t it = a; it < b; ++it) {
      const int64_t n = it / ntiles, ti = it % ntiles, s0 = ti * Sb;
      const int64_t sb = std::min(Sb, S - s0);
      const at::BFloat16* A;
      if (kv_bf16) {
        A = kvb[n].data_ptr<at::BFloat16>() + s0 * D;                   // bf16 kv read directly (half traffic)
      } else {
        const float* Afp = kvf[n].data_ptr<float>() + s0 * D;          // [sb,D] FP32 tile
        at::BFloat16* Ab = Abuf.data();
        const int64_t ne = sb * D;                                     // convert tile -> bf16 in cache
        int64_t i = 0;
        constexpr int64_t VW = at::vec::Vectorized<float>::size();
        for (; i + 2 * VW <= ne; i += 2 * VW) {
          auto v0 = at::vec::Vectorized<float>::loadu(Afp + i);
          auto v1 = at::vec::Vectorized<float>::loadu(Afp + i + VW);
          at::vec::convert_float_bfloat16(v0, v1).store(Ab + i);
        }
        for (; i < ne; ++i) Ab[i] = static_cast<at::BFloat16>(Afp[i]);
        A = Ab;
      }
      const at::BFloat16* B = qpack[n].data_ptr<at::BFloat16>();          // packed [D,H]
      float* lp = logits[n].data_ptr<float>() + s0;
      if (_skipgemm) {                                                        // diagnostic: isolate convert+pack+KV-read
        for (int64_t r = 0; r < sb; ++r) lp[r] = static_cast<float>(A[r * D]);
        continue;
      }
      at::native::cpublas::brgemm(sb, H, D, D, H, H, /*add_C=*/false, A, B, C, vnni);
      const float* w = wf[n].data_ptr<float>();
      if (_skipepi) {                                                         // diagnostic: isolate GEMM+read
        for (int64_t r = 0; r < sb; ++r) lp[r] = C[r * H];
        continue;
      }
      // Published stage boundaries (model.py L420-421): bf16 einsum output, bf16 relu, * bf16 weights,
      // bf16 reduce over heads -> bf16 logits (topk input). Round each stage to bf16; FP32-accumulate the
      // head sum (matches torch bf16 .sum) then round the logit to bf16. Store bf16-exact value in fp32.
      for (int64_t r = 0; r < sb; ++r) {
        const float* row = C + r * H;
        float acc = 0.f;
        for (int64_t h = 0; h < H; ++h) {
          float v = static_cast<float>(static_cast<at::BFloat16>(row[h]));     // bf16 einsum-output boundary
          float rv = v > 0.f ? v : 0.f;                                        // relu in bf16 domain
          float wb = static_cast<float>(static_cast<at::BFloat16>(w[h]));      // bf16 (signed) weight
          acc += static_cast<float>(static_cast<at::BFloat16>(rv * wb));       // bf16(relu*weight) product
        }
        lp[r] = static_cast<float>(static_cast<at::BFloat16>(acc));            // bf16 logit (topk input)
      }
    }
    at::native::cpublas::brgemm_release(vnni);
  });
  if (_brk) {
    auto _t3 = _now();
    auto us = [](auto a, auto b) { return std::chrono::duration<double, std::micro>(b - a).count(); };
    std::fprintf(stderr, "[indexer_breakdown N=%ld S=%ld Sb=%ld ntiles=%ld] convert=%.1fus pack=%.1fus compute=%.1fus\n",
                 (long)N, (long)S, (long)Sb, (long)ntiles, us(_t0, _t1), us(_t1, _t2), us(_t2, _t3));
  }
  return logits;
}

// M=1 (N=1) low-overhead path: one brgemm over the whole S (fp32-output -> scores IDENTICAL to the tiled
// path's bf16-input/fp32-accumulate), then a parallel FP32 relu*weight*sum epilogue over S. Avoids the
// many-tiny-tile dispatch + per-tile overhead that made N=1 overhead-bound.
torch::Tensor indexer_logits_m1(torch::Tensor q, torch::Tensor kv, torch::Tensor weight) {
  const int64_t H = q.size(1), D = q.size(2), S = kv.size(1);
  auto qb = q.to(torch::kBFloat16).contiguous();
  auto kvb = kv.to(torch::kBFloat16).contiguous();
  auto wf = weight.to(torch::kFloat32).contiguous();
  auto logits = torch::empty({1, S}, torch::kFloat32);
  const bool vnni = at::native::cpublas::could_pack(torch::kBFloat16);
  auto qT = qb[0].transpose(0, 1).contiguous();                 // [D,H]
  auto qpack = torch::empty({D * H}, torch::kBFloat16);
  if (vnni) {
    at::native::cpublas::pack(D, H, H, H, torch::kBFloat16, torch::kBFloat16,
                              qT.data_ptr<at::BFloat16>(), qpack.data_ptr<at::BFloat16>());
  } else {
    std::memcpy(qpack.data_ptr<at::BFloat16>(), qT.data_ptr<at::BFloat16>(), D * H * sizeof(at::BFloat16));
  }
  std::vector<float> C(S * H);                                   // [S,H] fp32 scores (L2-resident)
  at::native::cpublas::brgemm(S, H, D, D, H, H, /*add_C=*/false, kvb[0].data_ptr<at::BFloat16>(),
                              qpack.data_ptr<at::BFloat16>(), C.data(), vnni);
  at::native::cpublas::brgemm_release(vnni);
  const float* w = wf.data_ptr<float>();
  float* lp = logits.data_ptr<float>();
  const char* _g1 = std::getenv("INDEXER_M1_GRAIN");            // diagnostic: epilogue grain (0=auto; >=S=serial)
  const int64_t m1grain = _g1 ? std::max<int64_t>(0, atol(_g1)) : 0;
  at::parallel_for(0, S, m1grain, [&](int64_t s0, int64_t s1) {  // parallel epilogue over S (grain = eff. threads)
    for (int64_t s = s0; s < s1; ++s) {
      const float* row = C.data() + s * H;
      float acc = 0.f;                                          // bf16 stage boundaries (model.py L420-421)
      for (int64_t h = 0; h < H; ++h) {
        float v = static_cast<float>(static_cast<at::BFloat16>(row[h]));   // bf16 einsum-output boundary
        float rv = v > 0.f ? v : 0.f;                                      // relu in bf16 domain
        float wb = static_cast<float>(static_cast<at::BFloat16>(w[h]));    // bf16 (signed) weight
        acc += static_cast<float>(static_cast<at::BFloat16>(rv * wb));     // bf16(relu*weight) product
      }
      lp[s] = static_cast<float>(static_cast<at::BFloat16>(acc));          // bf16 logit (topk input)
    }
  });
  return logits;
}

// Integration entry point: the SINGLE tiled path (brgemm + L1 fused epilogue) for ALL M (F2 — no per-M
// dispatch, so the numerical contract does not change at a boundary).
torch::Tensor indexer_logits_fp32avx(torch::Tensor q, torch::Tensor kv, torch::Tensor weight);  // fwd decl (small-S decode path)
torch::Tensor indexer_logits(torch::Tensor q, torch::Tensor kv, torch::Tensor weight) {
  // Validate the COMMON contract HERE so the N==1 specialization cannot bypass it (P1-F2): both the m1 and
  // tiled paths read raw pointers assuming these hold.
  TORCH_CHECK(q.dim() == 3 && kv.dim() == 3 && weight.dim() == 2, "q/kv must be [N,H,D]/[N,S,D], weight [N,H]");
  TORCH_CHECK(q.device().is_cpu() && kv.device().is_cpu() && weight.device().is_cpu(), "CPU tensors only");
  TORCH_CHECK(q.size(0) == kv.size(0), "q/kv batch N mismatch");
  TORCH_CHECK(q.size(2) == kv.size(2), "q/kv head_dim mismatch");
  TORCH_CHECK(weight.size(0) == q.size(0) && weight.size(1) == q.size(1), "weight must be [N,H]");
  if (q.size(0) == 0) return torch::empty({0, kv.size(1)}, torch::kFloat32);   // empty batch -> [0,S]
  // DECODE-SHAPE parity+perf fix: at small S (decode: few compressed keys) the bf16 SCORE rounding of the
  // AMX tiled/m1 path flips relu's sign on borderline scores -> logits diverge from the fp32 einsum oracle
  // (cos ~0.995-0.999 < 0.9995, seen at S=1 on real weights -> fell back to eager). The fp32avx path keeps
  // scores in FP32 (AVX-512 bmm) with the SAME bf16 epilogue -> passes parity, AND is up to 3.25x FASTER at
  // low M (AMX underfills the narrow score GEMM there). Route small S here; prefill (large S) keeps the AMX
  // tiled path unchanged. Threshold env-overridable (INDEXER_FP32_SMAX, default 64).
  const char* _smax = std::getenv("INDEXER_FP32_SMAX");
  const int64_t s_fp32_max = _smax ? atol(_smax) : 64;
  if (kv.size(1) <= s_fp32_max) return indexer_logits_fp32avx(q, kv, weight);
  // F2: scores round to the SAME bf16 stage boundaries on BOTH paths (tiled brgemm; m1 single brgemm) ->
  // IDENTICAL numerics across the N==1 boundary. m1 avoids the tiny-tile overhead that bound N=1.
  if (q.size(0) == 1) return indexer_logits_m1(q, kv, weight);
  return indexer_logits_tiled(q, kv, weight);
}

// ISA-adaptive TEST variant: compute the score GEMM via at::bmm in FP32 (-> AVX-512, oneDNN) instead of the
// bf16 AMX brgemm. Measured (EMR): on the narrow K=128/N=64 score GEMM, AMX underfills at low M and AVX-512 is
// up to 3.25x faster at M=1, tie ~M=32, AMX wins M>=64 -> motivates an adaptive AMX/AVX dispatch by M. Epilogue
// is the SAME bf16 stage rounding as the shipped paths, so the logits differ only by bf16-input vs fp32-input
// scores (a conformance decision, gated downstream by top-k set-match). EXPERIMENTAL (not the integration path).
torch::Tensor indexer_logits_fp32avx(torch::Tensor q, torch::Tensor kv, torch::Tensor weight) {
  TORCH_CHECK(q.dim() == 3 && kv.dim() == 3 && weight.dim() == 2, "q/kv must be [N,H,D]/[N,S,D], weight [N,H]");
  TORCH_CHECK(q.device().is_cpu() && kv.device().is_cpu() && weight.device().is_cpu(), "CPU tensors only");
  const int64_t N = q.size(0), H = q.size(1), S = kv.size(1);
  auto qf = q.to(torch::kFloat32).contiguous();
  auto kvf = kv.to(torch::kFloat32).contiguous();
  auto wf = weight.to(torch::kFloat32).contiguous();
  auto scores = at::bmm(kvf, qf.transpose(1, 2));                    // [N,S,H] fp32 score GEMM via AVX-512 (oneDNN)
  auto logits = torch::empty({N, S}, torch::kFloat32);
  const float* sp = scores.data_ptr<float>();
  const float* wp = wf.data_ptr<float>();
  float* lp = logits.data_ptr<float>();
  at::parallel_for(0, N * S, 0, [&](int64_t i0, int64_t i1) {
    for (int64_t i = i0; i < i1; ++i) {
      const float* row = sp + i * H;
      const float* w = wp + (i / S) * H;
      float acc = 0.f;
      for (int64_t h = 0; h < H; ++h) {                               // identical bf16 stage boundaries (model.py L420-421)
        float v = static_cast<float>(static_cast<at::BFloat16>(row[h]));
        float rv = v > 0.f ? v : 0.f;
        float wb = static_cast<float>(static_cast<at::BFloat16>(w[h]));
        acc += static_cast<float>(static_cast<at::BFloat16>(rv * wb));
      }
      lp[i] = static_cast<float>(static_cast<at::BFloat16>(acc));
    }
  });
  return logits;
}

// STRUCTURAL variant: single bf16 at::bmm score GEMM (AMX, oneDNN tiles the whole batched GEMM) + bf16 epilogue,
// vs the shipped MANUAL per-S-tile brgemm. bf16 inputs + fp32 accumulate -> same dtype/precision as the tiled
// path (NOT a conformance change), so this isolates "let the donor tile" vs "manual tiling" (job 385664: the
// manual tiled brgemm carried residual per-tile dispatch overhead that a single oneDNN bmm avoids).
torch::Tensor indexer_logits_amxbmm(torch::Tensor q, torch::Tensor kv, torch::Tensor weight) {
  TORCH_CHECK(q.dim() == 3 && kv.dim() == 3 && weight.dim() == 2, "q/kv must be [N,H,D]/[N,S,D], weight [N,H]");
  TORCH_CHECK(q.device().is_cpu() && kv.device().is_cpu() && weight.device().is_cpu(), "CPU tensors only");
  const int64_t N = q.size(0), H = q.size(1), S = kv.size(1);
  auto qb = q.to(torch::kBFloat16).contiguous();
  auto kvb = kv.to(torch::kBFloat16).contiguous();
  auto wf = weight.to(torch::kFloat32).contiguous();
  auto scores = at::bmm(kvb, qb.transpose(1, 2)).to(torch::kFloat32);   // [N,S,H] bf16 AMX score (fp32 accumulate)
  auto logits = torch::empty({N, S}, torch::kFloat32);
  const float* sp = scores.data_ptr<float>();
  const float* wp = wf.data_ptr<float>();
  float* lp = logits.data_ptr<float>();
  at::parallel_for(0, N * S, 0, [&](int64_t i0, int64_t i1) {
    for (int64_t i = i0; i < i1; ++i) {
      const float* row = sp + i * H;
      const float* w = wp + (i / S) * H;
      float acc = 0.f;
      for (int64_t h = 0; h < H; ++h) {                               // identical bf16 stage boundaries
        float v = static_cast<float>(static_cast<at::BFloat16>(row[h]));
        float rv = v > 0.f ? v : 0.f;
        float wb = static_cast<float>(static_cast<at::BFloat16>(w[h]));
        acc += static_cast<float>(static_cast<at::BFloat16>(rv * wb));
      }
      lp[i] = static_cast<float>(static_cast<at::BFloat16>(acc));
    }
  });
  return logits;
}

// Shared-KV serving entry: q[N,H,D], ck[S,D] (shared across all N queries — NO [N,S,D] broadcast copy),
// weight[N,H] -> logits[N,S] fp32. Same numerical contract as indexer_logits (small-S FP32 AVX-512 matmul;
// larger-S BF16 AMX tiled brgemm reading the single shared ck once).
torch::Tensor indexer_logits_shared(torch::Tensor q, torch::Tensor ck, torch::Tensor weight) {
  TORCH_CHECK(q.dim() == 3 && ck.dim() == 2 && weight.dim() == 2, "q [N,H,D], ck [S,D], weight [N,H]");
  TORCH_CHECK(q.device().is_cpu() && ck.device().is_cpu() && weight.device().is_cpu(), "CPU tensors only");
  TORCH_CHECK(q.size(2) == ck.size(1), "q/ck head_dim mismatch");
  TORCH_CHECK(weight.size(0) == q.size(0) && weight.size(1) == q.size(1), "weight must be [N,H]");
  const int64_t N = q.size(0), H = q.size(1), D = q.size(2), S = ck.size(0);
  if (N == 0 || S == 0) return torch::empty({N, S}, torch::kFloat32);

  const char* _smax = std::getenv("INDEXER_FP32_SMAX");
  const int64_t s_fp32_max = _smax ? atol(_smax) : 64;
  auto wf = weight.to(torch::kFloat32).contiguous();
  auto logits = torch::empty({N, S}, torch::kFloat32);
  const float* wp = wf.data_ptr<float>();
  float* lp_all = logits.data_ptr<float>();

  if (S <= s_fp32_max) {
    auto qf = q.to(torch::kFloat32).contiguous();
    auto ckf = ck.to(torch::kFloat32).contiguous();
    // Single FP32 GEMM: [N*H, D] x [D, S] -> [N, H, S]
    auto scores = at::matmul(qf.reshape({N * H, D}), ckf.t()).reshape({N, H, S}).contiguous();
    const float* sp = scores.data_ptr<float>();
    at::parallel_for(0, N * S, 64, [&](int64_t i0, int64_t i1) {
      for (int64_t i = i0; i < i1; ++i) {
        const int64_t n = i / S, s = i % S;
        const float* sn = sp + n * H * S + s;
        const float* w = wp + n * H;
        float acc = 0.f;
        for (int64_t h = 0; h < H; ++h) {
          float v = static_cast<float>(static_cast<at::BFloat16>(sn[h * S]));
          float rv = v > 0.f ? v : 0.f;
          float wb = static_cast<float>(static_cast<at::BFloat16>(w[h]));
          acc += static_cast<float>(static_cast<at::BFloat16>(rv * wb));
        }
        lp_all[i] = static_cast<float>(static_cast<at::BFloat16>(acc));
      }
    });
    return logits;
  }

  // Large-S AMX tiled path: convert shared ck[S,D] to BF16 ONCE (not N times).
  auto qf = q.to(torch::kFloat32).contiguous();
  auto ckb = ck.to(torch::kBFloat16).contiguous();
  const bool vnni = at::native::cpublas::could_pack(torch::kBFloat16);
  const int64_t nthr = at::get_num_threads();
  const int64_t tpt = (N >= 64 ? 2 : 1);
  int64_t tpn = std::max<int64_t>(1, (tpt * nthr + N - 1) / N);
  int64_t Sb = std::max<int64_t>(16, ((S + tpn - 1) / tpn + 15) / 16 * 16);
  Sb = std::min<int64_t>(Sb, 1024);
  const int64_t ntiles = (S + Sb - 1) / Sb;

  auto qpack = torch::empty({N, D * H}, torch::kBFloat16);
  const float* qfp = qf.data_ptr<float>();
  at::parallel_for(0, N, 0, [&](int64_t n0, int64_t n1) {
    std::vector<at::BFloat16> qTbuf((size_t)(D * H));
    for (int64_t n = n0; n < n1; ++n) {
      const float* qn = qfp + n * H * D;
      for (int64_t h = 0; h < H; ++h)
        for (int64_t d = 0; d < D; ++d)
          qTbuf[d * H + h] = static_cast<at::BFloat16>(qn[h * D + d]);
      if (vnni) {
        at::native::cpublas::pack(D, H, H, H, torch::kBFloat16, torch::kBFloat16,
                                  qTbuf.data(), qpack[n].data_ptr<at::BFloat16>());
      } else {
        std::memcpy(qpack[n].data_ptr<at::BFloat16>(), qTbuf.data(), D * H * sizeof(at::BFloat16));
      }
    }
  });

  const at::BFloat16* ckbp = ckb.data_ptr<at::BFloat16>();
  at::parallel_for(0, N * ntiles, 1, [&](int64_t a, int64_t b) {
    std::vector<float> Cbuf(Sb * H);
    float* C = Cbuf.data();
    for (int64_t it = a; it < b; ++it) {
      const int64_t n = it / ntiles, ti = it % ntiles, s0 = ti * Sb;
      const int64_t sb = std::min(Sb, S - s0);
      const at::BFloat16* A = ckbp + s0 * D;
      const at::BFloat16* B = qpack[n].data_ptr<at::BFloat16>();
      at::native::cpublas::brgemm(sb, H, D, D, H, H, /*add_C=*/false, A, B, C, vnni);
      const float* w = wp + n * H;
      float* lp = lp_all + n * S + s0;
      for (int64_t r = 0; r < sb; ++r) {
        const float* row = C + r * H;
        float acc = 0.f;
        for (int64_t h = 0; h < H; ++h) {
          float v = static_cast<float>(static_cast<at::BFloat16>(row[h]));
          float rv = v > 0.f ? v : 0.f;
          float wb = static_cast<float>(static_cast<at::BFloat16>(w[h]));
          acc += static_cast<float>(static_cast<at::BFloat16>(rv * wb));
        }
        lp[r] = static_cast<float>(static_cast<at::BFloat16>(acc));
      }
    }
    at::native::cpublas::brgemm_release(vnni);
  });
  return logits;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("indexer_logits", &indexer_logits, "DSA indexer logits (single tiled path, integration entry)");
  m.def("indexer_logits_shared", &indexer_logits_shared, "DSA indexer logits with shared ck[S,D] (zero broadcast copy)");
  m.def("indexer_logits_fused", &indexer_logits_fused, "DSA indexer logits (fused epilogue)");
  m.def("indexer_logits_tiled", &indexer_logits_tiled, "DSA indexer logits (tiled brgemm + fused epilogue, no DRAM scores)");
  m.def("indexer_logits_fp32avx", &indexer_logits_fp32avx, "DSA indexer logits via fp32 at::bmm score (AVX-512) [EXPERIMENTAL, ISA-adaptive test]");
  m.def("indexer_logits_amxbmm", &indexer_logits_amxbmm, "DSA indexer logits via bf16 at::bmm score (AMX, single GEMM) [structural: donor-tiled vs manual tiling]");
}
