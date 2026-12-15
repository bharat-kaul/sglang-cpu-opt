// DSv4 DSA sparse attend (top-k KV) — Phase-A kernel (pilot, authored per PUBLISHED model.py).
// MLA sparse attention: q[N,H,D] attends over K gathered latent KV[N,K,D] (num_key_value_heads=1 =>
// MQA: ONE kv latent shared across H=64 heads; k === v = the latent, D = head_dim = 512) with a
// per-head learned softmax SINK (attn_sink[H]) that absorbs probability but contributes no value.
// Ref: DeepSeek-V4-Flash inference/model.py Attention.sparse_attn(q, kv, attn_sink, topk, scale).
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/cpu/vec/vec.h>
#include <ATen/native/CPUBlas.h>
#include <cmath>
#include <vector>
#include <cstdlib>
#include "avx512_exp.h"   // exp512_ps (inlined Cephes exp) for the hand-exp softmax variant

// q:[N,H,D]; kv:[N,K,D] (shared k==v latent); sink:[H] -> out:[N,H,D]. scale default = D**-0.5.
torch::Tensor sparse_attend(torch::Tensor q, torch::Tensor kv, torch::Tensor sink, double scale_) {
  TORCH_CHECK(q.device().is_cpu() && kv.device().is_cpu() && sink.device().is_cpu(), "CPU tensors only");
  TORCH_CHECK(std::isfinite(scale_), "scale must be finite (pass a finite scale<=0 for the default D**-0.5)");
  TORCH_CHECK(q.dim() == 3 && kv.dim() == 3 && sink.dim() == 1, "bad dims");
  TORCH_CHECK(q.size(0) == kv.size(0), "q/kv batch N mismatch");
  TORCH_CHECK(q.size(2) == kv.size(2), "q/kv head_dim mismatch");
  TORCH_CHECK(sink.size(0) == q.size(1), "sink must be [H]");
  auto qc = q.to(torch::kFloat32).contiguous();
  auto kc = kv.to(torch::kFloat32).contiguous();
  auto sc = sink.to(torch::kFloat32).contiguous();
  const int64_t N = qc.size(0), H = qc.size(1), D = qc.size(2), K = kc.size(1);
  const float scale = scale_ > 0 ? (float)scale_ : (float)(1.0 / std::sqrt((double)D));
  auto out = torch::empty({N, H, D}, torch::kFloat32);
  const float* qp = qc.data_ptr<float>();
  const float* kp = kc.data_ptr<float>();
  const float* sp = sc.data_ptr<float>();
  float* op = out.data_ptr<float>();

  at::parallel_for(0, N * H, 0, [&](int64_t i0, int64_t i1) {
    std::vector<float> acc(D);
    for (int64_t i = i0; i < i1; ++i) {
      const int64_t n = i / H, h = i % H;
      const float* qrow = qp + (n * H + h) * D;
      const float* kvbase = kp + n * K * D;          // latent shared across heads (MQA)
      float m = sp[h], l = 1.f;                        // sink: logit sp[h], weight exp(0)=1, no value
      for (int64_t d = 0; d < D; ++d) acc[d] = 0.f;
      for (int64_t kk = 0; kk < K; ++kk) {
        const float* kvr = kvbase + kk * D;
        float s = 0.f;
        #pragma omp simd reduction(+ : s)
        for (int64_t d = 0; d < D; ++d) s += qrow[d] * kvr[d];
        s *= scale;
        float mnew = s > m ? s : m;
        float corr = std::exp(m - mnew), e = std::exp(s - mnew);
        l = l * corr + e;
        #pragma omp simd
        for (int64_t d = 0; d < D; ++d) acc[d] = acc[d] * corr + e * kvr[d];
        m = mnew;
      }
      float inv = 1.f / l;
      float* orow = op + (n * H + h) * D;
      #pragma omp simd
      for (int64_t d = 0; d < D; ++d) orow[d] = acc[d] * inv;
    }
  });
  return out;
}

// fp32 bmm DONOR path (OneDNN/MKL via at::bmm) + FUSED softmax/sink epilogue. For N>=2 the two
// matmuls are GEMM-bound; MKL bmm sits near fp32 roofline (~64% peak) where the scalar online-
// softmax loses badly. We reuse the donor for the GEMMs but fuse the softmax (max/exp/sum/div +
// sink) into ONE parallel pass over [N,H,K] in-place, avoiding the ref's 4 extra full temporaries
// (m,e,denom,w). Bit-conformant with the fp32 oracle (no bf16), so it holds the no-regression floor.
torch::Tensor sparse_attend_fp32bmm(torch::Tensor q, torch::Tensor kv, torch::Tensor sink, double scale_) {
  TORCH_CHECK(q.device().is_cpu() && kv.device().is_cpu() && sink.device().is_cpu(), "CPU tensors only");
  TORCH_CHECK(std::isfinite(scale_), "scale must be finite (pass a finite scale<=0 for the default D**-0.5)");
  TORCH_CHECK(q.dim() == 3 && kv.dim() == 3 && sink.dim() == 1, "bad dims");
  TORCH_CHECK(q.size(0) == kv.size(0), "q/kv batch N mismatch");
  TORCH_CHECK(q.size(2) == kv.size(2), "q/kv head_dim mismatch");
  TORCH_CHECK(sink.size(0) == q.size(1), "sink must be [H]");
  auto qc = q.to(torch::kFloat32).contiguous();
  auto kc = kv.to(torch::kFloat32).contiguous();
  auto sc = sink.to(torch::kFloat32).contiguous();
  const int64_t N = qc.size(0), H = qc.size(1), D = qc.size(2), K = kc.size(1);
  const float scale = scale_ > 0 ? (float)scale_ : (float)(1.0 / std::sqrt((double)D));
  // scores[N,H,K] = q @ kv^T  (donor GEMM)
  auto scores = at::bmm(qc, kc.transpose(1, 2));                               // [N,H,K] fp32
  const float* sp = sc.data_ptr<float>();
  float* sdp = scores.data_ptr<float>();
  // fused in-place softmax(+per-head sink) over K: row r = (n,h) -> scores[r, :]*scale
  at::parallel_for(0, N * H, 0, [&](int64_t i0, int64_t i1) {
    for (int64_t i = i0; i < i1; ++i) {
      const int64_t h = i % H;
      float* row = sdp + i * K;
      float m = sp[h];                                  // sink logit participates in the max
      for (int64_t kk = 0; kk < K; ++kk) { float s = row[kk] * scale; row[kk] = s; if (s > m) m = s; }
      float l = std::exp(sp[h] - m);                    // sink weight (no value contribution)
      for (int64_t kk = 0; kk < K; ++kk) { float e = std::exp(row[kk] - m); row[kk] = e; l += e; }
      float inv = 1.f / l;
      #pragma omp simd
      for (int64_t kk = 0; kk < K; ++kk) row[kk] *= inv;
    }
  });
  // out[N,H,D] = w @ kv  (donor GEMM)
  return at::bmm(scores, kc);                                                  // [N,H,D] fp32
}

// HAND-EXP variant of fp32bmm (SKILL Stage-4 / compressor learning): identical to sparse_attend_fp32bmm but
// the softmax exp loop over K is vectorized with the INLINED Cephes exp512_ps instead of scalar std::exp,
// removing the per-lane libm call. fp32 operands + fp32 accumulate; ~1 ULP exp (F4-screened, not bit-exact
// to libm). Only the exp pass changes; the GEMMs stay on the oneDNN at::bmm donor. At M>=8 sparse is GEMM-
// bound so the exp is a small share -> MEASURE the win (don't assume); kept as a separate E2E-A/B variant.
torch::Tensor sparse_attend_fp32bmm_hx(torch::Tensor q, torch::Tensor kv, torch::Tensor sink, double scale_) {
  TORCH_CHECK(q.device().is_cpu() && kv.device().is_cpu() && sink.device().is_cpu(), "CPU tensors only");
  TORCH_CHECK(std::isfinite(scale_), "scale must be finite (pass a finite scale<=0 for the default D**-0.5)");
  TORCH_CHECK(q.dim() == 3 && kv.dim() == 3 && sink.dim() == 1, "bad dims");
  TORCH_CHECK(q.size(0) == kv.size(0), "q/kv batch N mismatch");
  TORCH_CHECK(q.size(2) == kv.size(2), "q/kv head_dim mismatch");
  TORCH_CHECK(sink.size(0) == q.size(1), "sink must be [H]");
  auto qc = q.to(torch::kFloat32).contiguous();
  auto kc = kv.to(torch::kFloat32).contiguous();
  auto sc = sink.to(torch::kFloat32).contiguous();
  const int64_t N = qc.size(0), H = qc.size(1), D = qc.size(2), K = kc.size(1);
  const float scale = scale_ > 0 ? (float)scale_ : (float)(1.0 / std::sqrt((double)D));
  auto scores = at::bmm(qc, kc.transpose(1, 2));                               // [N,H,K] fp32 (donor GEMM)
  const bool _skip_sm = std::getenv("SPARSE_SKIP_SOFTMAX") != nullptr;    // diagnostic: isolate softmax cost
  const bool _skip_vg = std::getenv("SPARSE_SKIP_VALUE_GEMM") != nullptr; // diagnostic: isolate value-GEMM cost
  const float* sp = sc.data_ptr<float>();
  float* sdp = scores.data_ptr<float>();
  if (!_skip_sm) at::parallel_for(0, N * H, 0, [&](int64_t i0, int64_t i1) {
    for (int64_t i = i0; i < i1; ++i) {
      const int64_t h = i % H;
      float* row = sdp + i * K;
      float m = sp[h];
      for (int64_t kk = 0; kk < K; ++kk) { float s = row[kk] * scale; row[kk] = s; if (s > m) m = s; }
      float l = std::exp(sp[h] - m);                        // sink weight (scalar, one per row)
      int64_t kk = 0;
#if defined(__AVX512F__)
      const __m512 vm = _mm512_set1_ps(m);
      __m512 vacc = _mm512_setzero_ps();
      for (; kk + 16 <= K; kk += 16) {
        __m512 e = exp512_ps(_mm512_sub_ps(_mm512_loadu_ps(row + kk), vm));    // inlined Cephes exp
        _mm512_storeu_ps(row + kk, e);
        vacc = _mm512_add_ps(vacc, e);
      }
      l += _mm512_reduce_add_ps(vacc);
#endif
      for (; kk < K; ++kk) { float e = std::exp(row[kk] - m); row[kk] = e; l += e; }   // scalar tail
      float inv = 1.f / l;
      #pragma omp simd
      for (int64_t kk2 = 0; kk2 < K; ++kk2) row[kk2] *= inv;
    }
  });
  if (_skip_vg) return torch::empty({N, H, D}, scores.options());             // diagnostic: skip value GEMM
  return at::bmm(scores, kc);                                                  // [N,H,D] fp32 (donor GEMM)
}

// Best-of dispatcher with hand-exp (N==1 scalar online-softmax; N>=2 fp32 bmm donor + hand-exp softmax).
torch::Tensor sparse_attend_bestof_hx(torch::Tensor q, torch::Tensor kv, torch::Tensor sink, double scale_) {
  if (q.size(0) == 1) return sparse_attend(q, kv, sink, scale_);
  return sparse_attend_fp32bmm_hx(q, kv, sink, scale_);
}

// Best-of dispatcher: N==1 => scalar online-softmax (avoids bmm launch overhead, 3.38x torch,
// bit-exact); N>=2 => fp32 bmm donor + fused softmax (GEMM-bound regime, holds floor vs torch).
// The bf16 AMX path is NOT wired here: it is non-conformant to the fp32 oracle (cos~0.9999,
// degrading with M) and did not beat torch at any M; it remains experimental (sparse_attend_amx).
torch::Tensor sparse_attend_bestof(torch::Tensor q, torch::Tensor kv, torch::Tensor sink, double scale_) {
  if (q.size(0) == 1) return sparse_attend(q, kv, sink, scale_);
  return sparse_attend_fp32bmm(q, kv, sink, scale_);
}

// bf16 AMX batched GEMM: score=bmm(q,kv^T) then softmax(+sink) then out=bmm(w,kv). At real dims
// (H=64 is the GEMM M, D=512, K=512) the two matmuls are AMX-tileable, unlike per-query M=1.
torch::Tensor sparse_attend_amx(torch::Tensor q, torch::Tensor kv, torch::Tensor sink, double scale_) {
  TORCH_CHECK(q.device().is_cpu() && kv.device().is_cpu() && sink.device().is_cpu(), "CPU tensors only");
  TORCH_CHECK(std::isfinite(scale_), "scale must be finite (pass a finite scale<=0 for the default D**-0.5)");
  TORCH_CHECK(q.dim() == 3 && kv.dim() == 3 && sink.dim() == 1, "bad dims");
  TORCH_CHECK(q.size(0) == kv.size(0), "q/kv batch N mismatch");
  TORCH_CHECK(q.size(2) == kv.size(2), "q/kv head_dim mismatch");
  TORCH_CHECK(sink.size(0) == q.size(1), "sink must be [H]");
  const int64_t N = q.size(0), H = q.size(1), D = q.size(2), K = kv.size(1);
  const double scale = scale_ > 0 ? scale_ : 1.0 / std::sqrt((double)D);
  auto qb = q.to(torch::kBFloat16).contiguous();
  auto kb = kv.to(torch::kBFloat16).contiguous();
  auto sk = sink.to(torch::kFloat32).view({1, H, 1});
  auto scores = at::bmm(qb, kb.transpose(1, 2)).to(torch::kFloat32) * scale;   // [N,H,K]
  auto m = at::maximum(std::get<0>(scores.max(-1, true)), sk);                 // [N,H,1]
  auto e = (scores - m).exp();                                                 // [N,H,K]
  auto denom = e.sum(-1, true) + (sk - m).exp();                               // + sink term
  auto w = (e / denom).to(torch::kBFloat16);
  return at::bmm(w, kb).to(torch::kFloat32);                                   // [N,H,D]
}
// S1 (review b51d1eb): SOURCE-FAITHFUL 64-block flash attention with BF16-input/FP32-output GEMMs via the
// cpublas brgemm facility (the same library capability the indexer uses). Per n: run all H heads as a GEMM
// dim; stream K in 64-blocks; per block do a bf16 score GEMM (fp32 accumulate), an online-softmax update
// with a BF16 cast of the UNNORMALIZED exp'd weights before the value GEMM (bf16, fp32 accumulate), per-block
// fp32 rescale of the running sum/accumulator; add the sink AFTER the block loop with the FINAL running max;
// BF16 output. Matches sparse_ref.ora_sparse_blockwise op/rounding order. NOT bit-exact to the fp32 donor
// (bf16 operands) -> F4-SCREENED. EXPERIMENTAL: measured vs the shipped fp32-bmm donor; a loss is a valid
// disposition (many small packed GEMMs per request may outweigh the bf16 AMX contraction).
// Both GEMMs are framed with N=64 (the AMX pack tile width caps N): the value step computes the TRANSPOSED
// accumulator accT[D,H] = kvblkT[D,blk] @ wblkT[blk,H] (N=H=64), reusing the transposed KV tile as score-B
// and value-A.
torch::Tensor sparse_attend_blockbf16(torch::Tensor q, torch::Tensor kv, torch::Tensor sink, double scale_) {
  TORCH_CHECK(q.device().is_cpu() && kv.device().is_cpu() && sink.device().is_cpu(), "CPU tensors only");
  TORCH_CHECK(std::isfinite(scale_), "scale must be finite (pass a finite scale<=0 for the default D**-0.5)");
  TORCH_CHECK(q.dim() == 3 && kv.dim() == 3 && sink.dim() == 1, "bad dims");
  TORCH_CHECK(q.size(0) == kv.size(0), "q/kv batch N mismatch");
  TORCH_CHECK(q.size(2) == kv.size(2), "q/kv head_dim mismatch");
  TORCH_CHECK(sink.size(0) == q.size(1), "sink must be [H]");
  const int64_t N = q.size(0), H = q.size(1), D = q.size(2), K = kv.size(1);
  const float scale = scale_ > 0 ? (float)scale_ : (float)(1.0 / std::sqrt((double)D));
  constexpr int64_t BLK = 64;
  auto qb = q.to(torch::kBFloat16).contiguous();                 // [N,H,D] bf16 (score A)
  auto kvb = kv.to(torch::kBFloat16).contiguous();               // [N,K,D] bf16 (source for the transposed tile)
  auto out = torch::empty({N, H, D}, torch::kFloat32);
  const at::BFloat16* qp = qb.data_ptr<at::BFloat16>();
  const at::BFloat16* kp = kvb.data_ptr<at::BFloat16>();
  auto skc = sink.to(torch::kFloat32).contiguous();
  const float* skp = skc.data_ptr<float>();
  float* op = out.data_ptr<float>();
  const bool vnni = at::native::cpublas::could_pack(torch::kBFloat16);

  at::parallel_for(0, N, 0, [&](int64_t n0, int64_t n1) {
    std::vector<at::BFloat16> kvtile(D * BLK), spack(D * BLK), wpack(BLK * H), wblkT(BLK * H);
    std::vector<float> sblk(H * BLK), accT(D * H), m(H), l(H), resc(H);
    for (int64_t n = n0; n < n1; ++n) {
      const at::BFloat16* qn = qp + n * H * D;
      const at::BFloat16* kn = kp + n * K * D;
      for (int64_t h = 0; h < H; ++h) { m[h] = -INFINITY; l[h] = 0.f; }
      std::fill(accT.begin(), accT.end(), 0.f);
      for (int64_t s0 = 0; s0 < K; s0 += BLK) {
        const int64_t blk = std::min(BLK, K - s0);
        // transpose kvblk[blk,D] -> kvtile[D,blk] (contiguous), used as score-B source AND value-A
        for (int64_t j = 0; j < blk; ++j) {
          const at::BFloat16* krow = kn + (s0 + j) * D;
          for (int64_t d = 0; d < D; ++d) kvtile[d * blk + j] = krow[d];
        }
        // score GEMM: sblk[H,blk] = qn[H,D] @ kvtile[D,blk] (N=blk<=64), bf16 operands -> fp32 C
        const at::BFloat16* Bs = kvtile.data();
        int64_t ldbs = blk;
        if (vnni) { at::native::cpublas::pack(D, blk, blk, blk, torch::kBFloat16, torch::kBFloat16, kvtile.data(), spack.data()); Bs = spack.data(); }
        at::native::cpublas::brgemm(H, blk, D, D, ldbs, blk, /*add_C=*/false, qn, Bs, sblk.data(), vnni);
        // online softmax update over this block (fp32 state); sink added AFTER the loop
        for (int64_t h = 0; h < H; ++h) {
          float* srow = sblk.data() + h * blk;
          float mprev = m[h], mx = mprev;
          for (int64_t j = 0; j < blk; ++j) { srow[j] *= scale; if (srow[j] > mx) mx = srow[j]; }
          float mnew = mx;
          float rc = (mprev == -INFINITY) ? 0.f : std::exp(mprev - mnew);
          resc[h] = rc;
          float ls = l[h] * rc;
          for (int64_t j = 0; j < blk; ++j) {
            float e = std::exp(srow[j] - mnew);
            ls += e;
            wblkT[j * H + h] = static_cast<at::BFloat16>(e);       // wblkT[blk,H]: BF16 unnormalized exp
          }
          l[h] = ls; m[h] = mnew;
        }
        for (int64_t d = 0; d < D; ++d) {                         // rescale running accT[D,H] by resc[h]
          float* arow = accT.data() + d * H;
          for (int64_t h = 0; h < H; ++h) arow[h] *= resc[h];
        }
        // value GEMM: accT[D,H] += kvtile[D,blk] @ wblkT[blk,H] (N=H<=64), bf16 operands -> fp32 C (add_C)
        const at::BFloat16* Bv = wblkT.data();
        int64_t ldbv = H;
        if (vnni) { at::native::cpublas::pack(blk, H, H, H, torch::kBFloat16, torch::kBFloat16, wblkT.data(), wpack.data()); Bv = wpack.data(); }
        at::native::cpublas::brgemm(D, H, blk, blk, ldbv, H, /*add_C=*/true, kvtile.data(), Bv, accT.data(), vnni);
      }
      if (vnni) at::native::cpublas::brgemm_release(vnni);
      for (int64_t h = 0; h < H; ++h) {
        float denom = l[h] + std::exp(skp[h] - m[h]);             // sink post-loop with FINAL running max
        float inv = 1.f / denom;
        float* orow = op + (n * H + h) * D;
        for (int64_t d = 0; d < D; ++d)
          orow[d] = static_cast<float>(static_cast<at::BFloat16>(accT[d * H + h] * inv));   // bf16 output (transposed read)
      }
    }
  });
  return out;
}

// BF16-AMX GEMM + FUSED hand-exp softmax — the configuration the two prior bf16 variants MISSED.
// MEASURED DISPOSITION (EMR job 385343): REJECTED — 0.02-0.88x of fp32bmm_hx at M=1..64 (slower at EVERY M;
// ~15% slower at the M=32 operating point, pathological at M=1). Instrument check: the SCORE bmm does win in
// bf16 (1.5-2x at M>=16) but the VALUE bmm does not, and the fp32<->bf16 conversion casts + small-M dispatch
// eat the GEMM savings. Tolerance-clean (cos 0.99999 normal / 0.9996 sharp) but PERF-LOSING. Kept EXPERIMENTAL
// (not dispatched); fp32bmm_hx stays shipped. Residual untested idea: score-gemm-only bf16 hybrid. FP8 = stretch.
// Both big bmms run on bf16 operands (at::bmm -> AMX, fp32 accumulate internally); the softmax/sink
// epilogue stays FP32 and FUSED in-place (the fp32bmm_hx Cephes-exp pass), so there is NO materialized
// 4-temporary softmax (the tax that sank sparse_attend_amx) and NO 64-block micro-GEMM/pack (the tax that
// sank sparse_attend_blockbf16). This isolates the AMX contraction win. Faithful to the GPU TileLang bf16
// reference (H200 oracle job 384502: bf16 operands, fp32 accumulate). NOT bit-exact to the fp32 oracle
// (bf16 operands) -> TOLERANCE-gated (cos/rel/ULP on realistic distributions), a CANDIDATE pending the
// full-model accuracy gate; the fp32 donor remains the shipped bit-exact sibling.
torch::Tensor sparse_attend_bf16bmm_hx(torch::Tensor q, torch::Tensor kv, torch::Tensor sink, double scale_) {
  TORCH_CHECK(q.device().is_cpu() && kv.device().is_cpu() && sink.device().is_cpu(), "CPU tensors only");
  TORCH_CHECK(std::isfinite(scale_), "scale must be finite (pass a finite scale<=0 for the default D**-0.5)");
  TORCH_CHECK(q.dim() == 3 && kv.dim() == 3 && sink.dim() == 1, "bad dims");
  TORCH_CHECK(q.size(0) == kv.size(0), "q/kv batch N mismatch");
  TORCH_CHECK(q.size(2) == kv.size(2), "q/kv head_dim mismatch");
  TORCH_CHECK(sink.size(0) == q.size(1), "sink must be [H]");
  auto qb = q.to(torch::kBFloat16).contiguous();
  auto kb = kv.to(torch::kBFloat16).contiguous();
  auto sc = sink.to(torch::kFloat32).contiguous();
  const int64_t N = qb.size(0), H = qb.size(1), K = kb.size(1);
  const float scale = scale_ > 0 ? (float)scale_ : (float)(1.0 / std::sqrt((double)qb.size(2)));
  auto scores = at::bmm(qb, kb.transpose(1, 2)).to(torch::kFloat32);          // [N,H,K] bf16-AMX GEMM -> fp32
  const float* sp = sc.data_ptr<float>();
  float* sdp = scores.data_ptr<float>();
  at::parallel_for(0, N * H, 0, [&](int64_t i0, int64_t i1) {
    for (int64_t i = i0; i < i1; ++i) {
      const int64_t h = i % H;
      float* row = sdp + i * K;
      float m = sp[h];
      for (int64_t kk = 0; kk < K; ++kk) { float s = row[kk] * scale; row[kk] = s; if (s > m) m = s; }
      float l = std::exp(sp[h] - m);                        // sink weight (scalar, one per row)
      int64_t kk = 0;
#if defined(__AVX512F__)
      const __m512 vm = _mm512_set1_ps(m);
      __m512 vacc = _mm512_setzero_ps();
      for (; kk + 16 <= K; kk += 16) {
        __m512 e = exp512_ps(_mm512_sub_ps(_mm512_loadu_ps(row + kk), vm));    // inlined Cephes exp
        _mm512_storeu_ps(row + kk, e);
        vacc = _mm512_add_ps(vacc, e);
      }
      l += _mm512_reduce_add_ps(vacc);
#endif
      for (; kk < K; ++kk) { float e = std::exp(row[kk] - m); row[kk] = e; l += e; }   // scalar tail
      float inv = 1.f / l;
      #pragma omp simd
      for (int64_t kk2 = 0; kk2 < K; ++kk2) row[kk2] *= inv;
    }
  });
  auto wb = scores.to(torch::kBFloat16);                                      // bf16 weights for value GEMM
  return at::bmm(wb, kb).to(torch::kFloat32);                                 // [N,H,D] bf16-AMX GEMM -> fp32
}

// SCORE-ONLY bf16 hybrid (Rule-9 lever the full-bf16 path missed). Attribution (job 385511, M=32): the SCORE
// GEMM is 48% of the op and bf16-able; the VALUE GEMM did NOT benefit in bf16 (bf16bmm_hx REJECTED 385343) ->
// keep value fp32. Score runs bf16-AMX (fp32 accumulate), softmax stays fp32 hand-exp, value stays the fp32
// donor. Standalone pays the kv->bf16 cast for the score; with bf16 KV provided by the engine the cast is
// free (Phase-2 integration). NOT bit-exact to fp32 (bf16 score) -> TOLERANCE-gated; MEASURE win/loss.
torch::Tensor sparse_attend_scorehybrid(torch::Tensor q, torch::Tensor kv, torch::Tensor sink, double scale_) {
  TORCH_CHECK(q.device().is_cpu() && kv.device().is_cpu() && sink.device().is_cpu(), "CPU tensors only");
  TORCH_CHECK(std::isfinite(scale_), "scale must be finite (pass a finite scale<=0 for the default D**-0.5)");
  TORCH_CHECK(q.dim() == 3 && kv.dim() == 3 && sink.dim() == 1, "bad dims");
  TORCH_CHECK(q.size(0) == kv.size(0), "q/kv batch N mismatch");
  TORCH_CHECK(q.size(2) == kv.size(2), "q/kv head_dim mismatch");
  TORCH_CHECK(sink.size(0) == q.size(1), "sink must be [H]");
  const int64_t N = q.size(0), H = q.size(1), D = q.size(2), K = kv.size(1);
  const float scale = scale_ > 0 ? (float)scale_ : (float)(1.0 / std::sqrt((double)D));
  auto kc = kv.to(torch::kFloat32).contiguous();                              // fp32 kv for the value GEMM
  auto qb = q.to(torch::kBFloat16).contiguous();                              // bf16 operands for the score GEMM (AMX)
  auto kb = kv.to(torch::kBFloat16).contiguous();
  auto sc = sink.to(torch::kFloat32).contiguous();
  auto scores = at::bmm(qb, kb.transpose(1, 2)).to(torch::kFloat32);          // [N,H,K] bf16-AMX score -> fp32
  const float* sp = sc.data_ptr<float>();
  float* sdp = scores.data_ptr<float>();
  at::parallel_for(0, N * H, 0, [&](int64_t i0, int64_t i1) {                 // fp32 hand-exp softmax(+sink), in-place
    for (int64_t i = i0; i < i1; ++i) {
      const int64_t h = i % H;
      float* row = sdp + i * K;
      float m = sp[h];
      for (int64_t kk = 0; kk < K; ++kk) { float s = row[kk] * scale; row[kk] = s; if (s > m) m = s; }
      float l = std::exp(sp[h] - m);
      int64_t kk = 0;
#if defined(__AVX512F__)
      const __m512 vm = _mm512_set1_ps(m);
      __m512 vacc = _mm512_setzero_ps();
      for (; kk + 16 <= K; kk += 16) {
        __m512 e = exp512_ps(_mm512_sub_ps(_mm512_loadu_ps(row + kk), vm));
        _mm512_storeu_ps(row + kk, e);
        vacc = _mm512_add_ps(vacc, e);
      }
      l += _mm512_reduce_add_ps(vacc);
#endif
      for (; kk < K; ++kk) { float e = std::exp(row[kk] - m); row[kk] = e; l += e; }
      float inv = 1.f / l;
      #pragma omp simd
      for (int64_t kk2 = 0; kk2 < K; ++kk2) row[kk2] *= inv;
    }
  });
  return at::bmm(scores, kc);                                                 // fp32 value GEMM (donor, unchanged)
}

// SERVING-INTEGRATION variant (scalar fallback kept for A/B): shared latent kv[K,D] + per-query mask[N,K].
torch::Tensor sparse_attend_masked_scalar(torch::Tensor q, torch::Tensor kv, torch::Tensor mask,
                                          torch::Tensor sink, double scale_) {
  TORCH_CHECK(q.device().is_cpu() && kv.device().is_cpu() && mask.device().is_cpu() && sink.device().is_cpu(),
              "CPU tensors only");
  TORCH_CHECK(std::isfinite(scale_), "scale must be finite");
  TORCH_CHECK(q.dim() == 3 && kv.dim() == 2 && mask.dim() == 2 && sink.dim() == 1, "bad dims");
  TORCH_CHECK(q.size(2) == kv.size(1), "q/kv head_dim mismatch");
  TORCH_CHECK(mask.size(0) == q.size(0) && mask.size(1) == kv.size(0), "mask must be [N,K]");
  TORCH_CHECK(sink.size(0) == q.size(1), "sink must be [H]");
  auto qc = q.to(torch::kFloat32).contiguous();
  auto kc = kv.to(torch::kFloat32).contiguous();
  auto sc = sink.to(torch::kFloat32).contiguous();
  auto mc = mask.to(torch::kBool).contiguous();
  const int64_t N = qc.size(0), H = qc.size(1), D = qc.size(2), K = kc.size(0);
  if (N == 0 || K == 0) return torch::zeros({N, H, D}, torch::kFloat32);
  const float scale = scale_ > 0 ? (float)scale_ : (float)(1.0 / std::sqrt((double)D));
  auto out = torch::zeros({N, H, D}, torch::kFloat32);
  const float* qp = qc.data_ptr<float>();
  const float* kp = kc.data_ptr<float>();
  const float* sp = sc.data_ptr<float>();
  const bool* mp = mc.data_ptr<bool>();
  float* op = out.data_ptr<float>();

  at::parallel_for(0, N * H, 0, [&](int64_t i0, int64_t i1) {
    std::vector<float> acc(D);
    for (int64_t i = i0; i < i1; ++i) {
      const int64_t n = i / H, h = i % H;
      const float* qrow = qp + (n * H + h) * D;
      const bool* mrow = mp + n * K;
      float m = sp[h], l = 1.f;
      for (int64_t d = 0; d < D; ++d) acc[d] = 0.f;
      for (int64_t kk = 0; kk < K; ++kk) {
        if (!mrow[kk]) continue;
        const float* kvr = kp + kk * D;
        float s = 0.f;
        #pragma omp simd reduction(+ : s)
        for (int64_t d = 0; d < D; ++d) s += qrow[d] * kvr[d];
        s *= scale;
        float mnew = s > m ? s : m;
        float corr = std::exp(m - mnew), e = std::exp(s - mnew);
        l = l * corr + e;
        #pragma omp simd
        for (int64_t d = 0; d < D; ++d) acc[d] = acc[d] * corr + e * kvr[d];
        m = mnew;
      }
      float inv = 1.f / l;
      float* orow = op + (n * H + h) * D;
      #pragma omp simd
      for (int64_t d = 0; d < D; ++d) orow[d] = acc[d] * inv;
    }
  });
  return out;
}

// SERVING-INTEGRATION fast path: active-key-compacted per-query SGEMM + AVX-512 Cephes exp512_ps.
// In serving, kv[K,D] concatenates all B requests (e.g. K=4096 at B=32,S=128) so ~97% of mask[n,kk]
// is false. Compacting each query's active keys (Ka ~ 128) skips all masked work while sharing the
// gathered kv_n[Ka,D] (256 KB, L2-resident) across all H=64 heads via oneDNN SGEMM.
static inline void attend_one_query_compacted(
    const float* qn, const float* kp, const bool* mrow, const float* sp,
    float* on, int64_t H, int64_t D, int64_t K, float scale, bool parallel_heads) {
  std::vector<int64_t> active;
  active.reserve(256);
  for (int64_t kk = 0; kk < K; ++kk) {
    if (mrow[kk]) active.push_back(kk);
  }
  const int64_t Ka = (int64_t)active.size();
  if (Ka == 0) return;

  // Gather active keys ONCE for all H=64 heads (256 KB at Ka=128, D=512 -> L2-resident).
  auto kv_n = torch::empty({Ka, D}, torch::kFloat32);
  float* knp = kv_n.data_ptr<float>();
  for (int64_t a = 0; a < Ka; ++a) {
    std::memcpy(knp + a * D, kp + active[a] * D, (size_t)D * sizeof(float));
  }
  auto q_t = torch::from_blob(const_cast<float*>(qn), {H, D}, torch::kFloat32);
  // [H, D] x [D, Ka] -> [H, Ka] (32 KB at H=64, Ka=128 -> L1-resident!)
  auto scores = at::matmul(q_t, kv_n.t());
  float* sdp = scores.data_ptr<float>();

  auto sm_row = [&](int64_t h) {
    float* row = sdp + h * Ka;
    float m = sp[h];
    for (int64_t a = 0; a < Ka; ++a) {
      float s = row[a] * scale;
      row[a] = s;
      if (s > m) m = s;
    }
    float l = std::exp(sp[h] - m);
    int64_t a = 0;
#if defined(__AVX512F__)
    const __m512 vm = _mm512_set1_ps(m);
    __m512 vacc = _mm512_setzero_ps();
    for (; a + 16 <= Ka; a += 16) {
      __m512 e = exp512_ps(_mm512_sub_ps(_mm512_loadu_ps(row + a), vm));
      _mm512_storeu_ps(row + a, e);
      vacc = _mm512_add_ps(vacc, e);
    }
    l += _mm512_reduce_add_ps(vacc);
#endif
    for (; a < Ka; ++a) {
      float e = std::exp(row[a] - m);
      row[a] = e;
      l += e;
    }
    float inv = 1.f / l;
    int64_t a2 = 0;
#if defined(__AVX512F__)
    const __m512 vinv = _mm512_set1_ps(inv);
    for (; a2 + 16 <= Ka; a2 += 16) {
      _mm512_storeu_ps(row + a2, _mm512_mul_ps(_mm512_loadu_ps(row + a2), vinv));
    }
#endif
    for (; a2 < Ka; ++a2) row[a2] *= inv;
  };

  if (parallel_heads) {
    at::parallel_for(0, H, 4, [&](int64_t h0, int64_t h1) {
      for (int64_t h = h0; h < h1; ++h) sm_row(h);
    });
  } else {
    for (int64_t h = 0; h < H; ++h) sm_row(h);
  }

  // [H, Ka] x [Ka, D] -> [H, D]
  auto out_t = torch::from_blob(on, {H, D}, torch::kFloat32);
  at::matmul_out(out_t, scores, kv_n);
}

torch::Tensor sparse_attend_masked(torch::Tensor q, torch::Tensor kv, torch::Tensor mask,
                                   torch::Tensor sink, double scale_) {
  TORCH_CHECK(q.device().is_cpu() && kv.device().is_cpu() && mask.device().is_cpu() && sink.device().is_cpu(),
              "CPU tensors only");
  TORCH_CHECK(std::isfinite(scale_), "scale must be finite");
  TORCH_CHECK(q.dim() == 3 && kv.dim() == 2 && mask.dim() == 2 && sink.dim() == 1, "bad dims");
  TORCH_CHECK(q.size(2) == kv.size(1), "q/kv head_dim mismatch");
  TORCH_CHECK(mask.size(0) == q.size(0) && mask.size(1) == kv.size(0), "mask must be [N,K]");
  TORCH_CHECK(sink.size(0) == q.size(1), "sink must be [H]");
  if (std::getenv("INTEL_CPU_DSV4_SPARSE_SCALAR") != nullptr) {
    return sparse_attend_masked_scalar(q, kv, mask, sink, scale_);
  }
  auto qc = q.to(torch::kFloat32).contiguous();
  auto kc = kv.to(torch::kFloat32).contiguous();
  auto sc = sink.to(torch::kFloat32).contiguous();
  auto mc = mask.to(torch::kBool).contiguous();
  const int64_t N = qc.size(0), H = qc.size(1), D = qc.size(2), K = kc.size(0);
  auto out = torch::zeros({N, H, D}, torch::kFloat32);
  if (N == 0 || K == 0) return out;
  const float scale = scale_ > 0 ? (float)scale_ : (float)(1.0 / std::sqrt((double)D));
  const float* qp = qc.data_ptr<float>();
  const float* kp = kc.data_ptr<float>();
  const float* sp = sc.data_ptr<float>();
  const bool* mp = mc.data_ptr<bool>();
  float* op = out.data_ptr<float>();

  if (N >= 4) {
    // Parallel across queries: each thread runs single-threaded L2-resident SGEMMs on its query.
    at::parallel_for(0, N, 1, [&](int64_t n0, int64_t n1) {
      for (int64_t n = n0; n < n1; ++n) {
        attend_one_query_compacted(
            qp + n * H * D, kp, mp + n * K, sp, op + n * H * D, H, D, K, scale, false);
      }
    });
  } else {
    // Small N (e.g. B=1 decode): let oneDNN SGEMM and softmax use the full thread team.
    for (int64_t n = 0; n < N; ++n) {
      attend_one_query_compacted(
          qp + n * H * D, kp, mp + n * K, sp, op + n * H * D, H, D, K, scale, true);
    }
  }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sparse_attend", &sparse_attend, "DSA MLA sparse attend (MQA flash, per-head sink; scalar online-softmax)");
  m.def("sparse_attend_masked", &sparse_attend_masked, "SERVING: shared kv[K,D] + per-query mask[N,K] + sink, oneDNN SGEMM + AVX-512 Cephes exp");
  m.def("sparse_attend_masked_scalar", &sparse_attend_masked_scalar, "SERVING scalar fallback");
  m.def("sparse_attend_fp32bmm", &sparse_attend_fp32bmm, "DSA MLA sparse attend via fp32 bmm donor + fused softmax (+sink)");
  m.def("sparse_attend_fp32bmm", &sparse_attend_fp32bmm, "DSA MLA sparse attend via fp32 bmm donor + fused softmax (+sink)");
  m.def("sparse_attend_bestof", &sparse_attend_bestof, "DSA MLA sparse attend best-of dispatch (N==1 scalar, else fp32 bmm donor)");
  m.def("sparse_attend_fp32bmm_hx", &sparse_attend_fp32bmm_hx, "fp32 bmm donor + HAND-EXP (inlined Cephes exp512) fused softmax; ~1 ULP, F4-screened");
  m.def("sparse_attend_bestof_hx", &sparse_attend_bestof_hx, "best-of dispatch with hand-exp softmax (N==1 scalar, else fp32 bmm + Cephes exp)");
  m.def("sparse_attend_amx", &sparse_attend_amx, "DSA MLA sparse attend via bf16 AMX bmm (+sink) [EXPERIMENTAL, non-conformant]");
  m.def("sparse_attend_blockbf16", &sparse_attend_blockbf16, "S1: source-faithful 64-block bf16-in/fp32-out brgemm flash (+sink) [EXPERIMENTAL]");
  m.def("sparse_attend_bf16bmm_hx", &sparse_attend_bf16bmm_hx, "bf16-AMX big bmms + FUSED hand-exp fp32 softmax (+sink); EXPERIMENTAL, REJECTED on measured loss (job 385343)");
  m.def("sparse_attend_scorehybrid", &sparse_attend_scorehybrid, "score-only bf16-AMX GEMM + fp32 value GEMM + hand-exp softmax; EXPERIMENTAL, tolerance-gated (job 385511 attribution lever)");
}
