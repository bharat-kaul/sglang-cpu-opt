// Native CPU C++/AVX-512/AMX kernels for Nemotron-Labs-Cascade-3-30B-A3B (NemotronHForCausalLM)
// Build flags: -O3 -march=native -fopenmp -mprefer-vector-width=512 -DCPU_CAPABILITY_AVX512
//
// Kernels:
//   K1: relu2_fused_moe_cpu            - Non-gated ReLU^2 FusedMoE (VNNI2 + AVX-512-BF16 tinygemm + AMX brgemm)
//   K2: mamba2_chunk_scan_cpu          - Prefill chunked SSD (chunk_size=128, FP32 state/accum, varlen)
//   K3: mamba2_selective_state_update  - Decode single-pass AVX-512 FP32 SSM state update
//   K4: mamba2_gated_rmsnorm_cpu       - Single-pass AVX-512 group-RMSNorm (norm_before_gate=False)
//   K5: relu2_cpu                      - AVX-512 ReLU^2 for shared expert

#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/native/CPUBlas.h>
#include <torch/extension.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <omp.h>
#include <vector>

namespace {

#if defined(__AVX512F__) && defined(__AVX512BF16__)
inline __m512 bf16_to_fp32_16(const at::BFloat16* p) {
  __m256i v16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
  __m512i v32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(v16), 16);
  return _mm512_castsi512_ps(v32);
}

inline void fp32_to_bf16_32(at::BFloat16* dst, __m512 v0, __m512 v1) {
  __m512bh vb = _mm512_cvtne2ps_pbh(v1, v0);
  _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst), reinterpret_cast<__m512i>(vb));
}

// Fast AVX-512 expf (Cephes-class minimax, ~1 ULP over [-88, 88])
inline __m512 avx512_exp_ps(__m512 x) {
  const __m512 exp_hi = _mm512_set1_ps(88.3762626647949f);
  const __m512 exp_lo = _mm512_set1_ps(-88.3762626647949f);
  const __m512 log2ef = _mm512_set1_ps(1.44269504088896341f);
  const __m512 c1 = _mm512_set1_ps(0.693359375f);
  const __m512 c2 = _mm512_set1_ps(-2.12194440e-4f);
  const __m512 p0 = _mm512_set1_ps(1.9875691500e-4f);
  const __m512 p1 = _mm512_set1_ps(1.3981999507e-3f);
  const __m512 p2 = _mm512_set1_ps(8.3334519073e-3f);
  const __m512 p3 = _mm512_set1_ps(4.1665795894e-2f);
  const __m512 p4 = _mm512_set1_ps(1.6666665459e-1f);
  const __m512 p5 = _mm512_set1_ps(5.0000001201e-1f);
  const __m512 one = _mm512_set1_ps(1.0f);

  x = _mm512_min_ps(_mm512_max_ps(x, exp_lo), exp_hi);
  __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, log2ef), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  x = _mm512_fnmadd_ps(fx, c1, x);
  x = _mm512_fnmadd_ps(fx, c2, x);

  __m512 y = p0;
  y = _mm512_fmadd_ps(y, x, p1);
  y = _mm512_fmadd_ps(y, x, p2);
  y = _mm512_fmadd_ps(y, x, p3);
  y = _mm512_fmadd_ps(y, x, p4);
  y = _mm512_fmadd_ps(y, x, p5);
  y = _mm512_fmadd_ps(y, _mm512_mul_ps(x, x), _mm512_add_ps(x, one));

  __m512i emm0 = _mm512_cvtps_epi32(fx);
  emm0 = _mm512_add_epi32(emm0, _mm512_set1_epi32(0x7f));
  emm0 = _mm512_slli_epi32(emm0, 23);
  return _mm512_mul_ps(y, _mm512_castsi512_ps(emm0));
}

template <int ROWS, bool APPLY_RELU2_TO_BF16>
inline void tinygemm_vnni2_bf16_n32(
    const at::BFloat16* __restrict__ A,
    const at::BFloat16* __restrict__ B,  // [K/2, 32, 2]
    void* __restrict__ C_out,
    int64_t K,
    int64_t lda,
    int64_t ldc) {
  __m512 acc0[ROWS], acc1[ROWS];
#pragma GCC unroll 4
  for (int r = 0; r < ROWS; ++r) {
    acc0[r] = _mm512_setzero_ps();
    acc1[r] = _mm512_setzero_ps();
  }
  const int64_t K2 = K >> 1;
  const uint32_t* A32 = reinterpret_cast<const uint32_t*>(A);
  const int64_t lda32 = lda >> 1;

  for (int64_t k = 0; k < K2; ++k) {
    const __m512bh b0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(B + k * 64));
    const __m512bh b1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(B + k * 64 + 32));
#pragma GCC unroll 4
    for (int r = 0; r < ROWS; ++r) {
      __m512bh a_bcast = reinterpret_cast<__m512bh>(_mm512_set1_epi32(static_cast<int>(A32[r * lda32 + k])));
      acc0[r] = _mm512_dpbf16_ps(acc0[r], a_bcast, b0);
      acc1[r] = _mm512_dpbf16_ps(acc1[r], a_bcast, b1);
    }
  }

  if constexpr (APPLY_RELU2_TO_BF16) {
    const __m512 zero = _mm512_setzero_ps();
    auto* dst = reinterpret_cast<at::BFloat16*>(C_out);
#pragma GCC unroll 4
    for (int r = 0; r < ROWS; ++r) {
      __m512 v0 = _mm512_max_ps(acc0[r], zero);
      __m512 v1 = _mm512_max_ps(acc1[r], zero);
      v0 = _mm512_mul_ps(v0, v0);
      v1 = _mm512_mul_ps(v1, v1);
      fp32_to_bf16_32(dst + r * ldc, v0, v1);
    }
  } else {
    auto* dst = reinterpret_cast<float*>(C_out);
#pragma GCC unroll 4
    for (int r = 0; r < ROWS; ++r) {
      _mm512_storeu_ps(dst + r * ldc, acc0[r]);
      _mm512_storeu_ps(dst + r * ldc + 16, acc1[r]);
    }
  }
}

template <bool APPLY_RELU2_TO_BF16>
inline void dispatch_tinygemm_n32(
    const at::BFloat16* A,
    const at::BFloat16* B,
    void* C_out,
    int64_t M,
    int64_t K,
    int64_t lda,
    int64_t ldc) {
  int64_t m = 0;
  for (; m + 4 <= M; m += 4) {
    void* dst = APPLY_RELU2_TO_BF16
                    ? static_cast<void*>(reinterpret_cast<at::BFloat16*>(C_out) + m * ldc)
                    : static_cast<void*>(reinterpret_cast<float*>(C_out) + m * ldc);
    tinygemm_vnni2_bf16_n32<4, APPLY_RELU2_TO_BF16>(A + m * lda, B, dst, K, lda, ldc);
  }
  int64_t rem = M - m;
  if (rem > 0) {
    void* dst = APPLY_RELU2_TO_BF16
                    ? static_cast<void*>(reinterpret_cast<at::BFloat16*>(C_out) + m * ldc)
                    : static_cast<void*>(reinterpret_cast<float*>(C_out) + m * ldc);
    if (rem == 1)
      tinygemm_vnni2_bf16_n32<1, APPLY_RELU2_TO_BF16>(A + m * lda, B, dst, K, lda, ldc);
    else if (rem == 2)
      tinygemm_vnni2_bf16_n32<2, APPLY_RELU2_TO_BF16>(A + m * lda, B, dst, K, lda, ldc);
    else if (rem == 3)
      tinygemm_vnni2_bf16_n32<3, APPLY_RELU2_TO_BF16>(A + m * lda, B, dst, K, lda, ldc);
  }
}

inline void relu2_fp32_to_bf16_row(at::BFloat16* __restrict__ dst, const float* __restrict__ src, int64_t N) {
  const __m512 zero = _mm512_setzero_ps();
  int64_t j = 0;
  for (; j + 32 <= N; j += 32) {
    __m512 v0 = _mm512_max_ps(_mm512_loadu_ps(src + j), zero);
    __m512 v1 = _mm512_max_ps(_mm512_loadu_ps(src + j + 16), zero);
    v0 = _mm512_mul_ps(v0, v0);
    v1 = _mm512_mul_ps(v1, v1);
    fp32_to_bf16_32(dst + j, v0, v1);
  }
  for (; j < N; ++j) {
    float v = src[j] > 0.0f ? src[j] : 0.0f;
    dst[j] = static_cast<at::BFloat16>(v * v);
  }
}
#endif

}  // namespace

at::Tensor pack_vnni2_bf16_3d(const at::Tensor& w) {
  TORCH_CHECK(w.is_cpu() && w.scalar_type() == at::kBFloat16 && w.dim() == 3);
  auto wc = w.contiguous();
  const int64_t E = wc.size(0);
  const int64_t N = wc.size(1);
  const int64_t K = wc.size(2);
  TORCH_CHECK(N % 32 == 0 && K % 2 == 0);
  const int64_t NB = N / 32;
  const int64_t K2 = K / 2;
  auto out = at::empty({E, N, K}, wc.options());
  const auto* src = wc.data_ptr<at::BFloat16>();
  auto* dst = out.data_ptr<at::BFloat16>();

#pragma omp parallel for collapse(2) schedule(static)
  for (int64_t e = 0; e < E; ++e) {
    for (int64_t nb = 0; nb < NB; ++nb) {
      const at::BFloat16* s_base = src + (e * N + nb * 32) * K;
      at::BFloat16* d_base = dst + e * N * K + nb * 32 * K;
      for (int64_t k = 0; k < K2; ++k) {
        for (int64_t n = 0; n < 32; ++n) {
          d_base[k * 64 + n * 2 + 0] = s_base[n * K + k * 2 + 0];
          d_base[k * 64 + n * 2 + 1] = s_base[n * K + k * 2 + 1];
        }
      }
    }
  }
  return out;
}

at::Tensor relu2_fused_moe_cpu(
    const at::Tensor& x,
    const at::Tensor& packed_w1,
    const at::Tensor& packed_w2,
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids) {
  TORCH_CHECK(x.is_cpu() && x.scalar_type() == at::kBFloat16 && x.dim() == 2);
  TORCH_CHECK(packed_w1.is_cpu() && packed_w1.scalar_type() == at::kBFloat16 && packed_w1.dim() == 3);
  TORCH_CHECK(packed_w2.is_cpu() && packed_w2.scalar_type() == at::kBFloat16 && packed_w2.dim() == 3);

  auto xc = x.contiguous();
  auto w1c = packed_w1.contiguous();
  auto w2c = packed_w2.contiguous();
  auto twc = topk_weights.to(at::kFloat).contiguous();
  auto tidc = topk_ids.to(at::kInt).contiguous();

  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t E = w1c.size(0);
  const int64_t N = w1c.size(1);
  const int64_t topk = tidc.size(1);
  TORCH_CHECK(N % 32 == 0 && K % 32 == 0);

  auto output = at::empty({M, K}, xc.options());
  if (M == 0) return output;

  const int64_t total_pairs = M * topk;
  const int32_t* ids_ptr = tidc.data_ptr<int32_t>();
  const float* tw_ptr = twc.data_ptr<float>();

  std::vector<int32_t> counts(E, 0);
  for (int64_t i = 0; i < total_pairs; ++i) {
    int32_t e = ids_ptr[i];
    TORCH_CHECK(e >= 0 && e < E, "expert id out of range");
    counts[e]++;
  }
  std::vector<int32_t> offsets(E + 1, 0);
  std::vector<int32_t> active_experts;
  active_experts.reserve(E);
  for (int64_t e = 0; e < E; ++e) {
    offsets[e + 1] = offsets[e] + counts[e];
    if (counts[e] > 0) active_experts.push_back(static_cast<int32_t>(e));
  }
  std::vector<int32_t> cursor = offsets;
  std::vector<int32_t> sorted_pair_ids(total_pairs);
  for (int64_t i = 0; i < total_pairs; ++i) {
    int32_t e = ids_ptr[i];
    sorted_pair_ids[cursor[e]++] = static_cast<int32_t>(i);
  }

  constexpr int64_t BLOCK_M = 32;
  constexpr int64_t BLOCK_N = 32;
  struct MBlock { int32_t expert, start, size; };
  std::vector<MBlock> mblocks;
  mblocks.reserve(active_experts.size() + total_pairs / BLOCK_M + 1);
  for (int32_t e : active_experts) {
    int32_t s = offsets[e];
    int32_t c = counts[e];
    for (int32_t off = 0; off < c; off += BLOCK_M) {
      mblocks.push_back({e, s + off, static_cast<int32_t>(std::min<int64_t>(BLOCK_M, c - off))});
    }
  }

  const int64_t num_mb = static_cast<int64_t>(mblocks.size());
  const int64_t NB1 = N / BLOCK_N;
  const int64_t NB2 = K / BLOCK_N;
  const int64_t stride_w1 = N * K;
  const int64_t stride_w2 = K * N;

  const auto* x_ptr = xc.data_ptr<at::BFloat16>();
  const auto* w1_ptr = w1c.data_ptr<at::BFloat16>();
  const auto* w2_ptr = w2c.data_ptr<at::BFloat16>();

  // Persistent reusable scratch buffers (eliminates per-call page faults / allocs)
  static std::vector<at::BFloat16> ic1_buf;
  static std::vector<float> ic2_buf;
  static std::vector<at::BFloat16> sorted_A_buf;
  if (static_cast<int64_t>(ic1_buf.size()) < total_pairs * N) ic1_buf.resize(total_pairs * N);
  if (static_cast<int64_t>(ic2_buf.size()) < total_pairs * K) ic2_buf.resize(total_pairs * K);
  if (static_cast<int64_t>(sorted_A_buf.size()) < total_pairs * K) sorted_A_buf.resize(total_pairs * K);
  auto* ic1_ptr = ic1_buf.data();
  auto* ic2_ptr = ic2_buf.data();
  auto* sorted_A_ptr = sorted_A_buf.data();

  // Adaptive expert-grouped persistent per-thread scratch (verified job 441262):
  // When num_mb >= 2 * max_t (e.g. 32t E2E preset, M=16..64), per-thread L1-resident ic1 wins by +27% to +39%
  // (11.41ms -> 8.21ms @ M=32) with zero inter-stage barrier and zero ic1 DRAM traffic.
  // Below 2*max_t (e.g. 64t or low M), balanced (mb x NB) sharding avoids 2-wave load tail (270.5 GB/s).
  static std::vector<at::BFloat16> tls_ic1_pool;
  const int max_t = omp_get_max_threads();
  const bool use_expert_fused = (num_mb >= 2 * max_t);
  const int64_t per_t_ic1 = BLOCK_M * N;
  if (use_expert_fused && static_cast<int64_t>(tls_ic1_pool.size()) < static_cast<int64_t>(max_t) * per_t_ic1) {
    tls_ic1_pool.resize(static_cast<int64_t>(max_t) * per_t_ic1);
  }

  const int64_t total_tasks_1 = num_mb * NB1;
  const int64_t total_tasks_2 = num_mb * NB2;
  std::vector<int32_t> inv_pos(total_pairs);
  for (int64_t p = 0; p < total_pairs; ++p) inv_pos[sorted_pair_ids[p]] = static_cast<int32_t>(p);
  auto* out_ptr = output.data_ptr<at::BFloat16>();

#pragma omp parallel
  {
    alignas(64) float C_local[BLOCK_M * BLOCK_N];
    bool used_brgemm = false;
    const int tid = omp_get_thread_num();

#pragma omp for schedule(static)
    for (int64_t p = 0; p < total_pairs; ++p) {
      int32_t tok = sorted_pair_ids[p] / static_cast<int32_t>(topk);
      std::memcpy(sorted_A_ptr + p * K, x_ptr + tok * K, K * sizeof(at::BFloat16));
    }

    if (use_expert_fused) {
      at::BFloat16* ic1_e = tls_ic1_pool.data() + static_cast<int64_t>(tid) * per_t_ic1;
#pragma omp for schedule(dynamic, 1)
      for (int64_t mb_idx = 0; mb_idx < num_mb; ++mb_idx) {
        const auto& mb = mblocks[mb_idx];
        const at::BFloat16* A = sorted_A_ptr + static_cast<int64_t>(mb.start) * K;
        const at::BFloat16* W1e = w1_ptr + static_cast<int64_t>(mb.expert) * stride_w1;
        const at::BFloat16* W2e = w2_ptr + static_cast<int64_t>(mb.expert) * stride_w2;
        float* ic2_e = ic2_ptr + static_cast<int64_t>(mb.start) * K;

        for (int64_t nb = 0; nb < NB1; ++nb) {
          const at::BFloat16* B = W1e + nb * BLOCK_N * K;
          at::BFloat16* dst = ic1_e + nb * BLOCK_N;
#if defined(__AVX512F__) && defined(__AVX512BF16__)
          if (mb.size <= 4) {
            dispatch_tinygemm_n32<true>(A, B, dst, mb.size, K, K, N);
          } else
#endif
          {
            at::native::cpublas::brgemm(mb.size, BLOCK_N, K, K, BLOCK_N, BLOCK_N, false, A, B, C_local);
            used_brgemm = true;
            for (int64_t m = 0; m < mb.size; ++m) {
#if defined(__AVX512F__) && defined(__AVX512BF16__)
              relu2_fp32_to_bf16_row(dst + m * N, C_local + m * BLOCK_N, BLOCK_N);
#else
              for (int64_t j = 0; j < BLOCK_N; ++j) {
                float v = C_local[m * BLOCK_N + j];
                dst[m * N + j] = static_cast<at::BFloat16>(v > 0.0f ? v * v : 0.0f);
              }
#endif
            }
          }
        }
        for (int64_t nb = 0; nb < NB2; ++nb) {
          const at::BFloat16* B = W2e + nb * BLOCK_N * N;
          float* dst = ic2_e + nb * BLOCK_N;
#if defined(__AVX512F__) && defined(__AVX512BF16__)
          if (mb.size <= 4) {
            dispatch_tinygemm_n32<false>(ic1_e, B, dst, mb.size, N, N, K);
          } else
#endif
          {
            at::native::cpublas::brgemm(mb.size, BLOCK_N, N, N, BLOCK_N, K, false, ic1_e, B, dst);
            used_brgemm = true;
          }
        }
      }
    } else {
#pragma omp for schedule(static)
      for (int64_t task = 0; task < total_tasks_1; ++task) {
        const int64_t mb_idx = task / NB1;
        const int64_t nb = task % NB1;
        const auto& mb = mblocks[mb_idx];
        const at::BFloat16* A = sorted_A_ptr + static_cast<int64_t>(mb.start) * K;
        const at::BFloat16* B = w1_ptr + static_cast<int64_t>(mb.expert) * stride_w1 + nb * BLOCK_N * K;
        at::BFloat16* dst = ic1_ptr + static_cast<int64_t>(mb.start) * N + nb * BLOCK_N;

#if defined(__AVX512F__) && defined(__AVX512BF16__)
        if (mb.size <= 4) {
          dispatch_tinygemm_n32<true>(A, B, dst, mb.size, K, K, N);
        } else
#endif
        {
          at::native::cpublas::brgemm(mb.size, BLOCK_N, K, K, BLOCK_N, BLOCK_N, false, A, B, C_local);
          used_brgemm = true;
          for (int64_t m = 0; m < mb.size; ++m) {
#if defined(__AVX512F__) && defined(__AVX512BF16__)
            relu2_fp32_to_bf16_row(dst + m * N, C_local + m * BLOCK_N, BLOCK_N);
#else
            for (int64_t j = 0; j < BLOCK_N; ++j) {
              float v = C_local[m * BLOCK_N + j];
              v = v > 0.0f ? v * v : 0.0f;
              dst[m * N + j] = static_cast<at::BFloat16>(v);
            }
#endif
          }
        }
      }

#pragma omp for schedule(static)
      for (int64_t task = 0; task < total_tasks_2; ++task) {
        const int64_t mb_idx = task / NB2;
        const int64_t nb = task % NB2;
        const auto& mb = mblocks[mb_idx];
        const at::BFloat16* A = ic1_ptr + static_cast<int64_t>(mb.start) * N;
        const at::BFloat16* B = w2_ptr + static_cast<int64_t>(mb.expert) * stride_w2 + nb * BLOCK_N * N;
        float* dst = ic2_ptr + static_cast<int64_t>(mb.start) * K + nb * BLOCK_N;

#if defined(__AVX512F__) && defined(__AVX512BF16__)
        if (mb.size <= 4) {
          dispatch_tinygemm_n32<false>(A, B, dst, mb.size, N, N, K);
        } else
#endif
        {
          at::native::cpublas::brgemm(mb.size, BLOCK_N, N, N, BLOCK_N, K, false, A, B, dst);
          used_brgemm = true;
        }
      }
    }

    if (used_brgemm) at::native::cpublas::brgemm_release();

#pragma omp for schedule(static)
    for (int64_t m = 0; m < M; ++m) {
      at::BFloat16* o_row = out_ptr + m * K;
      const int64_t base_pair = m * topk;
#if defined(__AVX512F__) && defined(__AVX512BF16__)
      for (int64_t j = 0; j < K; j += 32) {
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        for (int64_t k_i = 0; k_i < topk; ++k_i) {
          int32_t sp = inv_pos[base_pair + k_i];
          __m512 wv = _mm512_set1_ps(tw_ptr[base_pair + k_i]);
          const float* r = ic2_ptr + static_cast<int64_t>(sp) * K + j;
          acc0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(r), acc0);
          acc1 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(r + 16), acc1);
        }
        fp32_to_bf16_32(o_row + j, acc0, acc1);
      }
#else
      for (int64_t j = 0; j < K; ++j) {
        float acc = 0.0f;
        for (int64_t k_i = 0; k_i < topk; ++k_i) {
          int32_t sp = inv_pos[base_pair + k_i];
          acc += tw_ptr[base_pair + k_i] * ic2_ptr[static_cast<int64_t>(sp) * K + j];
        }
        o_row[j] = static_cast<at::BFloat16>(acc);
      }
#endif
    }
  }

  return output;
}

at::Tensor mamba2_selective_state_update_cpu(
    at::Tensor state,
    const at::Tensor& x,
    const at::Tensor& dt,
    const at::Tensor& A,
    const at::Tensor& B_in,
    const at::Tensor& C_in,
    const at::Tensor& D_skip,
    const at::Tensor& dt_bias,
    const at::Tensor& state_batch_indices,
    bool dt_softplus,
    double dt_min,
    double dt_max) {
  TORCH_CHECK(state.is_cpu() && state.scalar_type() == at::kFloat && state.dim() == 4);
  auto xc = x.to(at::kFloat).contiguous();
  auto dtc = dt.to(at::kFloat).contiguous();
  auto Ac = A.to(at::kFloat).contiguous();
  auto Bc = B_in.to(at::kFloat).contiguous();
  auto Cc = C_in.to(at::kFloat).contiguous();
  auto Dc = D_skip.to(at::kFloat).contiguous();
  auto dtbc = dt_bias.to(at::kFloat).contiguous();
  auto idx_c = state_batch_indices.to(at::kLong).contiguous();

  const int64_t BS = xc.size(0);
  const int64_t H = xc.size(1);
  const int64_t D = xc.size(2);
  const int64_t G = Bc.size(1);
  const int64_t N = Bc.size(2);
  TORCH_CHECK(H % G == 0);
  const int64_t heads_per_group = H / G;
  const int64_t max_slots = state.size(0);

  auto y = at::empty({BS, H, D}, xc.options());
  float* s_base = state.data_ptr<float>();
  const float* x_ptr = xc.data_ptr<float>();
  const float* dt_ptr = dtc.data_ptr<float>();
  const float* A_ptr = Ac.data_ptr<float>();
  const float* B_ptr = Bc.data_ptr<float>();
  const float* C_ptr = Cc.data_ptr<float>();
  const float* D_ptr = Dc.data_ptr<float>();
  const float* dtb_ptr = dtbc.data_ptr<float>();
  const int64_t* idx_ptr = idx_c.data_ptr<int64_t>();
  float* y_ptr = y.data_ptr<float>();

  const int64_t s_stride_slot = H * D * N;
  const int64_t s_stride_h = D * N;
  const float f_dt_min = static_cast<float>(dt_min);
  const float f_dt_max = static_cast<float>(dt_max);

#pragma omp parallel for collapse(2) schedule(static)
  for (int64_t b = 0; b < BS; ++b) {
    for (int64_t h = 0; h < H; ++h) {
      const int64_t slot = idx_ptr[b];
      if (slot < 0 || slot >= max_slots) {
        std::memset(y_ptr + (b * H + h) * D, 0, D * sizeof(float));
        continue;
      }
      const int64_t g = h / heads_per_group;
      float dt_val = dt_ptr[b * H + h] + dtb_ptr[h];
      if (dt_softplus) {
        dt_val = (dt_val > 20.0f) ? dt_val : std::log1pf(std::expf(dt_val));
      }
      if (dt_val < f_dt_min) dt_val = f_dt_min;
      if (dt_val > f_dt_max) dt_val = f_dt_max;

      const float dA = std::expf(dt_val * A_ptr[h]);
      const float D_val = D_ptr[h];

      float* s_hd = s_base + slot * s_stride_slot + h * s_stride_h;
      const float* B_bg = B_ptr + (b * G + g) * N;
      const float* C_bg = C_ptr + (b * G + g) * N;
      const float* x_bh = x_ptr + (b * H + h) * D;
      float* y_bh = y_ptr + (b * H + h) * D;

#if defined(__AVX512F__)
      const __m512 vdA = _mm512_set1_ps(dA);
      for (int64_t d = 0; d < D; ++d) {
        float* s_row = s_hd + d * N;
        const float xv = x_bh[d];
        const __m512 vdt_x = _mm512_set1_ps(dt_val * xv);
        __m512 acc0 = _mm512_setzero_ps();
        __m512 acc1 = _mm512_setzero_ps();
        int64_t n = 0;
        for (; n + 32 <= N; n += 32) {
          __m512 s0 = _mm512_loadu_ps(s_row + n);
          __m512 s1 = _mm512_loadu_ps(s_row + n + 16);
          __m512 b0 = _mm512_loadu_ps(B_bg + n);
          __m512 b1 = _mm512_loadu_ps(B_bg + n + 16);
          __m512 c0 = _mm512_loadu_ps(C_bg + n);
          __m512 c1 = _mm512_loadu_ps(C_bg + n + 16);
          s0 = _mm512_fmadd_ps(s0, vdA, _mm512_mul_ps(vdt_x, b0));
          s1 = _mm512_fmadd_ps(s1, vdA, _mm512_mul_ps(vdt_x, b1));
          _mm512_storeu_ps(s_row + n, s0);
          _mm512_storeu_ps(s_row + n + 16, s1);
          acc0 = _mm512_fmadd_ps(s0, c0, acc0);
          acc1 = _mm512_fmadd_ps(s1, c1, acc1);
        }
        float sum = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
        for (; n < N; ++n) {
          float sn = s_row[n] * dA + dt_val * xv * B_bg[n];
          s_row[n] = sn;
          sum += sn * C_bg[n];
        }
        y_bh[d] = sum + D_val * xv;
      }
#else
      for (int64_t d = 0; d < D; ++d) {
        float* s_row = s_hd + d * N;
        const float xv = x_bh[d];
        const float dt_x = dt_val * xv;
        float sum = 0.0f;
        for (int64_t n = 0; n < N; ++n) {
          float sn = s_row[n] * dA + dt_x * B_bg[n];
          s_row[n] = sn;
          sum += sn * C_bg[n];
        }
        y_bh[d] = sum + D_val * xv;
      }
#endif
    }
  }
  return y.to(x.scalar_type());
}

at::Tensor mamba2_chunk_scan_cpu(
    const at::Tensor& x,
    const at::Tensor& dt,
    const at::Tensor& A,
    const at::Tensor& B_in,
    const at::Tensor& C_in,
    const at::Tensor& D_skip,
    const at::Tensor& dt_bias,
    const at::Tensor& cu_seqlens,
    at::Tensor ssm_states,
    const at::Tensor& state_indices,
    const std::optional<at::Tensor>& has_initial_states,
    int64_t chunk_size,
    bool dt_softplus,
    double dt_min,
    double dt_max) {
  auto xc = x.to(at::kFloat).contiguous();
  auto dtc = dt.to(at::kFloat).contiguous();
  auto Ac = A.to(at::kFloat).contiguous();
  auto Bc = B_in.to(at::kFloat).contiguous();
  auto Cc = C_in.to(at::kFloat).contiguous();
  auto Dc = D_skip.to(at::kFloat).contiguous();
  auto dtbc = dt_bias.to(at::kFloat).contiguous();
  auto cu_c = cu_seqlens.to(at::kLong).contiguous();
  auto sidx_c = state_indices.to(at::kLong).contiguous();

  const int64_t T = xc.size(0);
  const int64_t H = xc.size(1);
  const int64_t D = xc.size(2);
  const int64_t G = Bc.size(1);
  const int64_t N = Bc.size(2);
  const int64_t num_seqs = cu_c.size(0) - 1;
  TORCH_CHECK(H % G == 0);
  const int64_t heads_per_group = H / G;
  const int64_t max_slots = ssm_states.size(0);

  auto y = at::empty({T, H, D}, xc.options());
  const float* x_ptr = xc.data_ptr<float>();
  const float* dt_ptr = dtc.data_ptr<float>();
  const float* A_ptr = Ac.data_ptr<float>();
  const float* B_ptr = Bc.data_ptr<float>();
  const float* C_ptr = Cc.data_ptr<float>();
  const float* D_ptr = Dc.data_ptr<float>();
  const float* dtb_ptr = dtbc.data_ptr<float>();
  const int64_t* cu_ptr = cu_c.data_ptr<int64_t>();
  const int64_t* sidx_ptr = sidx_c.data_ptr<int64_t>();
  const bool* has_init_ptr = has_initial_states.has_value()
                                 ? has_initial_states.value().to(at::kBool).contiguous().data_ptr<bool>()
                                 : nullptr;
  float* y_ptr = y.data_ptr<float>();
  float* s_base = ssm_states.data_ptr<float>();

  const float f_dt_min = static_cast<float>(dt_min);
  const float f_dt_max = static_cast<float>(dt_max);

#pragma omp parallel for collapse(2) schedule(dynamic, 1)
  for (int64_t s = 0; s < num_seqs; ++s) {
    for (int64_t h = 0; h < H; ++h) {
      const int64_t t0 = cu_ptr[s];
      const int64_t t1 = cu_ptr[s + 1];
      const int64_t seq_len = t1 - t0;
      if (seq_len <= 0) continue;

      const int64_t g = h / heads_per_group;
      const int64_t slot = sidx_ptr[s];
      const bool use_init = (has_init_ptr != nullptr && has_init_ptr[s] && slot >= 0 && slot < max_slots);
      const float Ah = A_ptr[h];
      const float Dh = D_ptr[h];
      const float dtbh = dtb_ptr[h];

      std::vector<float> cur_state(D * N, 0.0f);
      if (use_init) {
        std::memcpy(cur_state.data(), s_base + (slot * H + h) * D * N, D * N * sizeof(float));
      }

      std::vector<float> dA_cs(chunk_size);
      std::vector<float> x_dt(chunk_size * D);
      std::vector<float> B_buf(chunk_size * N);
      std::vector<float> C_buf(chunk_size * N);
      std::vector<float> CB(chunk_size * chunk_size);
      std::vector<float> B_dec(chunk_size * N);
      std::vector<float> Y_diag(chunk_size * D);
      std::vector<float> Y_off(chunk_size * D);

      auto f32_opts = at::TensorOptions().dtype(at::kFloat).device(at::kCPU);

      for (int64_t c0 = 0; c0 < seq_len; c0 += chunk_size) {
        const int64_t clen = std::min(chunk_size, seq_len - c0);

        float running_cs = 0.0f;
        for (int64_t l = 0; l < clen; ++l) {
          const int64_t tok = t0 + c0 + l;
          float dtv = dt_ptr[tok * H + h] + dtbh;
          if (dt_softplus) dtv = (dtv > 20.0f) ? dtv : std::log1pf(std::expf(dtv));
          if (dtv < f_dt_min) dtv = f_dt_min;
          if (dtv > f_dt_max) dtv = f_dt_max;

          running_cs += Ah * dtv;
          dA_cs[l] = running_cs;

          const float* x_row = x_ptr + (tok * H + h) * D;
          float* xdt_row = x_dt.data() + l * D;
          for (int64_t d = 0; d < D; ++d) xdt_row[d] = x_row[d] * dtv;

          std::memcpy(B_buf.data() + l * N, B_ptr + (tok * G + g) * N, N * sizeof(float));
          std::memcpy(C_buf.data() + l * N, C_ptr + (tok * G + g) * N, N * sizeof(float));
        }

        auto t_B = at::from_blob(B_buf.data(), {clen, N}, f32_opts);
        auto t_C = at::from_blob(C_buf.data(), {clen, N}, f32_opts);
        auto t_CB = at::from_blob(CB.data(), {clen, clen}, f32_opts);
        auto t_xdt = at::from_blob(x_dt.data(), {clen, D}, f32_opts);
        auto t_Yd = at::from_blob(Y_diag.data(), {clen, D}, f32_opts);
        auto t_Yo = at::from_blob(Y_off.data(), {clen, D}, f32_opts);
        auto t_st = at::from_blob(cur_state.data(), {D, N}, f32_opts);
        auto t_Bd = at::from_blob(B_dec.data(), {clen, N}, f32_opts);

        // 1. Donor SGEMM: CB[clen, clen] = C_buf[clen, N] @ B_buf[clen, N]^T
        at::mm_out(t_CB, t_C, t_B.t());

        // Apply causal exponential decay mask to CB (AVX-512 vectorized exp)
        for (int64_t l = 0; l < clen; ++l) {
          const float csl = dA_cs[l];
          float* cb_row = CB.data() + l * clen;
          int64_t j = 0;
#if defined(__AVX512F__) && defined(__AVX512BF16__)
          const __m512 vcsl = _mm512_set1_ps(csl);
          for (; j + 16 <= l + 1; j += 16) {
            __m512 vdiff = _mm512_sub_ps(vcsl, _mm512_loadu_ps(dA_cs.data() + j));
            __m512 vdec = avx512_exp_ps(vdiff);
            _mm512_storeu_ps(cb_row + j, _mm512_mul_ps(_mm512_loadu_ps(cb_row + j), vdec));
          }
#endif
          for (; j <= l; ++j) cb_row[j] *= std::expf(csl - dA_cs[j]);
          for (int64_t j2 = l + 1; j2 < clen; ++j2) cb_row[j2] = 0.0f;
        }

        // 2. Donor SGEMM: Y_diag[clen, D] = CB[clen, clen] @ x_dt[clen, D]
        at::mm_out(t_Yd, t_CB, t_xdt);

        // 3. Donor SGEMM: Y_off[clen, D] = C_buf[clen, N] @ cur_state[D, N]^T
        at::mm_out(t_Yo, t_C, t_st.t());

        // Combine y = Y_diag + exp(dA_cs) * Y_off + D * x
        for (int64_t l = 0; l < clen; ++l) {
          const int64_t tok = t0 + c0 + l;
          const float* x_row = x_ptr + (tok * H + h) * D;
          const float* yd_row = Y_diag.data() + l * D;
          const float* yo_row = Y_off.data() + l * D;
          float* y_row = y_ptr + (tok * H + h) * D;
          const float decay_out = std::expf(dA_cs[l]);
#if defined(__AVX512F__)
          const __m512 vdec = _mm512_set1_ps(decay_out);
          const __m512 vDh = _mm512_set1_ps(Dh);
          int64_t d = 0;
          for (; d + 16 <= D; d += 16) {
            __m512 vy = _mm512_fmadd_ps(vdec, _mm512_loadu_ps(yo_row + d), _mm512_loadu_ps(yd_row + d));
            vy = _mm512_fmadd_ps(vDh, _mm512_loadu_ps(x_row + d), vy);
            _mm512_storeu_ps(y_row + d, vy);
          }
          for (; d < D; ++d) y_row[d] = yd_row[d] + decay_out * yo_row[d] + Dh * x_row[d];
#else
          for (int64_t d = 0; d < D; ++d) y_row[d] = yd_row[d] + decay_out * yo_row[d] + Dh * x_row[d];
#endif
        }

        // 4. Donor SGEMM: cur_state[D, N] = chunk_decay * cur_state + x_dt[clen, D]^T @ B_dec[clen, N]
        const float cs_end = dA_cs[clen - 1];
        const float chunk_decay = std::expf(cs_end);
        for (int64_t l = 0; l < clen; ++l) {
          const float dec = std::expf(cs_end - dA_cs[l]);
          const float* b_row = B_buf.data() + l * N;
          float* bd_row = B_dec.data() + l * N;
          for (int64_t n = 0; n < N; ++n) bd_row[n] = b_row[n] * dec;
        }
        at::addmm_out(t_st, t_st, t_xdt.t(), t_Bd, chunk_decay, 1.0f);
      }

      if (slot >= 0 && slot < max_slots) {
        std::memcpy(s_base + (slot * H + h) * D * N, cur_state.data(), D * N * sizeof(float));
      }
    }
  }
  return y.to(x.scalar_type());
}

at::Tensor mamba2_gated_rmsnorm_cpu(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& gate,
    int64_t group_size,
    double eps) {
  TORCH_CHECK(x.is_cpu() && x.scalar_type() == at::kBFloat16 && x.dim() == 2);
  TORCH_CHECK(gate.is_cpu() && gate.scalar_type() == at::kBFloat16 && gate.sizes() == x.sizes());
  TORCH_CHECK(weight.is_cpu() && weight.dim() == 1 && weight.size(0) == x.size(1));

  auto xc = x.contiguous();
  auto gc = gate.contiguous();
  auto wc = weight.to(at::kFloat).contiguous();

  const int64_t T = xc.size(0);
  const int64_t D = xc.size(1);
  TORCH_CHECK(D % group_size == 0);
  const int64_t n_groups = D / group_size;

  auto out = at::empty_like(xc);
  const auto* x_ptr = xc.data_ptr<at::BFloat16>();
  const auto* g_ptr = gc.data_ptr<at::BFloat16>();
  const float* w_ptr = wc.data_ptr<float>();
  auto* o_ptr = out.data_ptr<at::BFloat16>();
  const float feps = static_cast<float>(eps);
  const float inv_gs = 1.0f / static_cast<float>(group_size);

  const int64_t total_groups = T * n_groups;
#pragma omp parallel for schedule(static) if (total_groups >= 16)
  for (int64_t tg = 0; tg < total_groups; ++tg) {
    const int64_t t = tg / n_groups;
    const int64_t gr = tg % n_groups;
    const int64_t off = gr * group_size;
    const at::BFloat16* xr = x_ptr + t * D + off;
    const at::BFloat16* zr = g_ptr + t * D + off;
    const float* wr = w_ptr + off;
    at::BFloat16* orow = o_ptr + t * D + off;

    alignas(64) float u_buf[1024];
    std::vector<float> u_heap;
    float* u = (group_size <= 1024) ? u_buf : (u_heap.resize(group_size), u_heap.data());

    float sum_sq = 0.0f;
#if defined(__AVX512F__) && defined(__AVX512BF16__)
    __m512 vsum = _mm512_setzero_ps();
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 neg_zero = _mm512_set1_ps(-0.0f);
    int64_t j = 0;
    for (; j + 16 <= group_size; j += 16) {
      __m512 vx = bf16_to_fp32_16(xr + j);
      __m512 vz = bf16_to_fp32_16(zr + j);
      __m512 neg_z = _mm512_xor_ps(vz, neg_zero);
      __m512 sig = _mm512_div_ps(one, _mm512_add_ps(one, avx512_exp_ps(neg_z)));
      __m512 vu = _mm512_mul_ps(vx, _mm512_mul_ps(vz, sig));
      _mm512_storeu_ps(u + j, vu);
      vsum = _mm512_fmadd_ps(vu, vu, vsum);
    }
    sum_sq = _mm512_reduce_add_ps(vsum);
    for (; j < group_size; ++j) {
      float xv = static_cast<float>(xr[j]);
      float zv = static_cast<float>(zr[j]);
      float uv = xv * (zv / (1.0f + std::expf(-zv)));
      u[j] = uv;
      sum_sq += uv * uv;
    }
    const float inv_rms = 1.0f / std::sqrtf(sum_sq * inv_gs + feps);
    const __m512 vinv = _mm512_set1_ps(inv_rms);
    j = 0;
    for (; j + 32 <= group_size; j += 32) {
      __m512 y0 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(u + j), vinv), _mm512_loadu_ps(wr + j));
      __m512 y1 = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(u + j + 16), vinv), _mm512_loadu_ps(wr + j + 16));
      fp32_to_bf16_32(orow + j, y0, y1);
    }
    for (; j < group_size; ++j) {
      orow[j] = static_cast<at::BFloat16>(u[j] * inv_rms * wr[j]);
    }
#else
    for (int64_t j = 0; j < group_size; ++j) {
      float xv = static_cast<float>(xr[j]);
      float zv = static_cast<float>(zr[j]);
      float uv = xv * (zv / (1.0f + std::expf(-zv)));
      u[j] = uv;
      sum_sq += uv * uv;
    }
    const float inv_rms = 1.0f / std::sqrtf(sum_sq * inv_gs + feps);
    for (int64_t j = 0; j < group_size; ++j) {
      orow[j] = static_cast<at::BFloat16>(u[j] * inv_rms * wr[j]);
    }
#endif
  }
  return out;
}

at::Tensor relu2_cpu(const at::Tensor& x) {
  TORCH_CHECK(x.is_cpu() && x.scalar_type() == at::kBFloat16);
  auto xc = x.contiguous();
  auto out = at::empty_like(xc);
  const int64_t N = xc.numel();
  const auto* s = xc.data_ptr<at::BFloat16>();
  auto* d = out.data_ptr<at::BFloat16>();

#pragma omp parallel for schedule(static) if (N >= 8192)
  for (int64_t i = 0; i < (N & ~31LL); i += 32) {
#if defined(__AVX512F__) && defined(__AVX512BF16__)
    const __m512 zero = _mm512_setzero_ps();
    __m512 v0 = _mm512_max_ps(bf16_to_fp32_16(s + i), zero);
    __m512 v1 = _mm512_max_ps(bf16_to_fp32_16(s + i + 16), zero);
    fp32_to_bf16_32(d + i, _mm512_mul_ps(v0, v0), _mm512_mul_ps(v1, v1));
#else
    for (int64_t k = 0; k < 32; ++k) {
      float v = static_cast<float>(s[i + k]);
      d[i + k] = static_cast<at::BFloat16>(v > 0.0f ? v * v : 0.0f);
    }
#endif
  }
  for (int64_t i = (N & ~31LL); i < N; ++i) {
    float v = static_cast<float>(s[i]);
    d[i] = static_cast<at::BFloat16>(v > 0.0f ? v * v : 0.0f);
  }
  return out;
}

// ============================================================================
// K2b: Mamba-2 Prefill Chunked SSD with BF16 AMX BRGEMM (FP32 state & accum)
// ============================================================================
// Matches Hopper BF16 Tensor Core SSD: 4 chunk GEMMs run on AMX BF16 with FP32
// accumulation; state, dA_cs, and exponential decay remain FP32.
inline void cvt_fp32_to_bf16_vec(at::BFloat16* __restrict__ dst, const float* __restrict__ src, int64_t count) {
  int64_t i = 0;
#if defined(__AVX512F__) && defined(__AVX512BF16__)
  for (; i + 32 <= count; i += 32) {
    fp32_to_bf16_32(dst + i, _mm512_loadu_ps(src + i), _mm512_loadu_ps(src + i + 16));
  }
#endif
  for (; i < count; ++i) dst[i] = static_cast<at::BFloat16>(src[i]);
}

inline void pack_bf16_rowmajor_to_vnni2(
    at::BFloat16* __restrict__ dst,
    const float* __restrict__ src,
    int64_t rows_K,
    int64_t cols_N,
    bool transpose_src) {
  const int64_t K2 = rows_K / 2;
  if (!transpose_src) {
    for (int64_t k = 0; k < K2; ++k) {
      const float* r0 = src + (2 * k) * cols_N;
      const float* r1 = src + (2 * k + 1) * cols_N;
      at::BFloat16* d = dst + k * cols_N * 2;
      int64_t n = 0;
#if defined(__AVX512F__) && defined(__AVX512BF16__)
      for (; n + 16 <= cols_N; n += 16) {
        __m256i b0 = reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(_mm512_loadu_ps(r0 + n)));
        __m256i b1 = reinterpret_cast<__m256i>(_mm512_cvtneps_pbh(_mm512_loadu_ps(r1 + n)));
        __m256i lo = _mm256_unpacklo_epi16(b0, b1);
        __m256i hi = _mm256_unpackhi_epi16(b0, b1);
        __m256i p0 = _mm256_permute2x128_si256(lo, hi, 0x20);
        __m256i p1 = _mm256_permute2x128_si256(lo, hi, 0x31);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + 2 * n), p0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + 2 * n + 16), p1);
      }
#endif
      for (; n < cols_N; ++n) {
        d[2 * n + 0] = static_cast<at::BFloat16>(r0[n]);
        d[2 * n + 1] = static_cast<at::BFloat16>(r1[n]);
      }
    }
  } else {
    for (int64_t k = 0; k < K2; ++k) {
      at::BFloat16* d = dst + k * cols_N * 2;
      for (int64_t n = 0; n < cols_N; ++n) {
        d[2 * n + 0] = static_cast<at::BFloat16>(src[n * rows_K + 2 * k]);
        d[2 * n + 1] = static_cast<at::BFloat16>(src[n * rows_K + 2 * k + 1]);
      }
    }
  }
}

at::Tensor mamba2_chunk_scan_bf16_amx_cpu(
    const at::Tensor& x,
    const at::Tensor& dt,
    const at::Tensor& A,
    const at::Tensor& B_in,
    const at::Tensor& C_in,
    const at::Tensor& D_skip,
    const at::Tensor& dt_bias,
    const at::Tensor& cu_seqlens,
    at::Tensor ssm_states,
    const at::Tensor& state_indices,
    const std::optional<at::Tensor>& has_initial_states,
    int64_t chunk_size,
    bool dt_softplus,
    double dt_min,
    double dt_max) {
  auto xc = x.to(at::kFloat).contiguous();
  auto dtc = dt.to(at::kFloat).contiguous();
  auto Ac = A.to(at::kFloat).contiguous();
  auto Bc = B_in.to(at::kFloat).contiguous();
  auto Cc = C_in.to(at::kFloat).contiguous();
  auto Dc = D_skip.to(at::kFloat).contiguous();
  auto dtbc = dt_bias.to(at::kFloat).contiguous();
  auto cu_c = cu_seqlens.to(at::kLong).contiguous();
  auto sidx_c = state_indices.to(at::kLong).contiguous();

  const int64_t T = xc.size(0);
  const int64_t H = xc.size(1);
  const int64_t D = xc.size(2);
  const int64_t G = Bc.size(1);
  const int64_t N = Bc.size(2);
  const int64_t num_seqs = cu_c.size(0) - 1;
  TORCH_CHECK(H % G == 0 && D % 16 == 0 && N % 16 == 0);
  const int64_t heads_per_group = H / G;
  const int64_t max_slots = ssm_states.size(0);

  auto y = at::empty({T, H, D}, xc.options());
  const float* x_ptr = xc.data_ptr<float>();
  const float* dt_ptr = dtc.data_ptr<float>();
  const float* A_ptr = Ac.data_ptr<float>();
  const float* B_ptr = Bc.data_ptr<float>();
  const float* C_ptr = Cc.data_ptr<float>();
  const float* D_ptr = Dc.data_ptr<float>();
  const float* dtb_ptr = dtbc.data_ptr<float>();
  const int64_t* cu_ptr = cu_c.data_ptr<int64_t>();
  const int64_t* sidx_ptr = sidx_c.data_ptr<int64_t>();
  const bool* has_init_ptr = has_initial_states.has_value()
                                 ? has_initial_states.value().to(at::kBool).contiguous().data_ptr<bool>()
                                 : nullptr;
  float* y_ptr = y.data_ptr<float>();
  float* s_base = ssm_states.data_ptr<float>();
  const float f_dt_min = static_cast<float>(dt_min);
  const float f_dt_max = static_cast<float>(dt_max);

#pragma omp parallel
  {
    std::vector<float> cur_state(D * N);
    std::vector<float> dA_cs(chunk_size);
    std::vector<float> x_dt(chunk_size * D);
    std::vector<float> B_buf(chunk_size * N);
    std::vector<float> C_buf(chunk_size * N);
    std::vector<float> CB(chunk_size * chunk_size);
    std::vector<float> B_dec(chunk_size * N);
    std::vector<float> Y_diag(chunk_size * D);
    std::vector<float> Y_off(chunk_size * D);
    // BF16 AMX scratch buffers (all L2-resident!)
    std::vector<at::BFloat16> A_bf16(chunk_size * std::max({N, D, chunk_size}));
    std::vector<at::BFloat16> B_vnni(std::max(chunk_size, D) * std::max({N, D, chunk_size}));
    bool used_brgemm = false;
    auto f32_opts = at::TensorOptions().dtype(at::kFloat).device(at::kCPU);

#pragma omp for collapse(2) schedule(dynamic, 1)
    for (int64_t s = 0; s < num_seqs; ++s) {
      for (int64_t h = 0; h < H; ++h) {
        const int64_t t0 = cu_ptr[s];
        const int64_t t1 = cu_ptr[s + 1];
        const int64_t seq_len = t1 - t0;
        if (seq_len <= 0) continue;

        const int64_t g = h / heads_per_group;
        const int64_t slot = sidx_ptr[s];
        const bool use_init = (has_init_ptr != nullptr && has_init_ptr[s] && slot >= 0 && slot < max_slots);
        const float Ah = A_ptr[h];
        const float Dh = D_ptr[h];
        const float dtbh = dtb_ptr[h];

        if (use_init) {
          std::memcpy(cur_state.data(), s_base + (slot * H + h) * D * N, D * N * sizeof(float));
        } else {
          std::fill(cur_state.begin(), cur_state.end(), 0.0f);
        }

        for (int64_t c0 = 0; c0 < seq_len; c0 += chunk_size) {
          const int64_t clen = std::min(chunk_size, seq_len - c0);
          const bool amx_ok = (clen % 16 == 0);

          float running_cs = 0.0f;
          for (int64_t l = 0; l < clen; ++l) {
            const int64_t tok = t0 + c0 + l;
            float dtv = dt_ptr[tok * H + h] + dtbh;
            if (dt_softplus) dtv = (dtv > 20.0f) ? dtv : std::log1pf(std::expf(dtv));
            if (dtv < f_dt_min) dtv = f_dt_min;
            if (dtv > f_dt_max) dtv = f_dt_max;
            running_cs += Ah * dtv;
            dA_cs[l] = running_cs;

            const float* x_row = x_ptr + (tok * H + h) * D;
            float* xdt_row = x_dt.data() + l * D;
            for (int64_t d = 0; d < D; ++d) xdt_row[d] = x_row[d] * dtv;
            std::memcpy(B_buf.data() + l * N, B_ptr + (tok * G + g) * N, N * sizeof(float));
            std::memcpy(C_buf.data() + l * N, C_ptr + (tok * G + g) * N, N * sizeof(float));
          }

          if (amx_ok) {
            // 1. AMX BF16: CB[clen, clen] = C_buf[clen, N] @ B_buf[clen, N]^T
            cvt_fp32_to_bf16_vec(A_bf16.data(), C_buf.data(), clen * N);
            pack_bf16_rowmajor_to_vnni2(B_vnni.data(), B_buf.data(), N, clen, true);
            at::native::cpublas::brgemm(clen, clen, N, N, clen, clen, false, A_bf16.data(), B_vnni.data(), CB.data());
            used_brgemm = true;
          } else {
            auto t_B = at::from_blob(B_buf.data(), {clen, N}, f32_opts);
            auto t_C = at::from_blob(C_buf.data(), {clen, N}, f32_opts);
            auto t_CB = at::from_blob(CB.data(), {clen, clen}, f32_opts);
            at::mm_out(t_CB, t_C, t_B.t());
          }

          // Causal exp decay mask (AVX-512)
          for (int64_t l = 0; l < clen; ++l) {
            const float csl = dA_cs[l];
            float* cb_row = CB.data() + l * clen;
            int64_t j = 0;
#if defined(__AVX512F__) && defined(__AVX512BF16__)
            const __m512 vcsl = _mm512_set1_ps(csl);
            for (; j + 16 <= l + 1; j += 16) {
              __m512 vdec = avx512_exp_ps(_mm512_sub_ps(vcsl, _mm512_loadu_ps(dA_cs.data() + j)));
              _mm512_storeu_ps(cb_row + j, _mm512_mul_ps(_mm512_loadu_ps(cb_row + j), vdec));
            }
#endif
            for (; j <= l; ++j) cb_row[j] *= std::expf(csl - dA_cs[j]);
            for (int64_t j2 = l + 1; j2 < clen; ++j2) cb_row[j2] = 0.0f;
          }

          if (amx_ok) {
            // 2. AMX BF16: Y_diag[clen, D] = CB[clen, clen] @ x_dt[clen, D]
            cvt_fp32_to_bf16_vec(A_bf16.data(), CB.data(), clen * clen);
            pack_bf16_rowmajor_to_vnni2(B_vnni.data(), x_dt.data(), clen, D, false);
            at::native::cpublas::brgemm(clen, D, clen, clen, D, D, false, A_bf16.data(), B_vnni.data(), Y_diag.data());

            // 3. AMX BF16: Y_off[clen, D] = C_buf[clen, N] @ cur_state[D, N]^T
            cvt_fp32_to_bf16_vec(A_bf16.data(), C_buf.data(), clen * N);
            pack_bf16_rowmajor_to_vnni2(B_vnni.data(), cur_state.data(), N, D, true);
            at::native::cpublas::brgemm(clen, D, N, N, D, D, false, A_bf16.data(), B_vnni.data(), Y_off.data());
          } else {
            auto t_CB = at::from_blob(CB.data(), {clen, clen}, f32_opts);
            auto t_xdt = at::from_blob(x_dt.data(), {clen, D}, f32_opts);
            auto t_Yd = at::from_blob(Y_diag.data(), {clen, D}, f32_opts);
            auto t_C = at::from_blob(C_buf.data(), {clen, N}, f32_opts);
            auto t_st = at::from_blob(cur_state.data(), {D, N}, f32_opts);
            auto t_Yo = at::from_blob(Y_off.data(), {clen, D}, f32_opts);
            at::mm_out(t_Yd, t_CB, t_xdt);
            at::mm_out(t_Yo, t_C, t_st.t());
          }

          for (int64_t l = 0; l < clen; ++l) {
            const int64_t tok = t0 + c0 + l;
            const float* x_row = x_ptr + (tok * H + h) * D;
            const float* yd_row = Y_diag.data() + l * D;
            const float* yo_row = Y_off.data() + l * D;
            float* y_row = y_ptr + (tok * H + h) * D;
            const float decay_out = std::expf(dA_cs[l]);
#if defined(__AVX512F__)
            const __m512 vdec = _mm512_set1_ps(decay_out);
            const __m512 vDh = _mm512_set1_ps(Dh);
            for (int64_t d = 0; d < D; d += 16) {
              __m512 vy = _mm512_fmadd_ps(vdec, _mm512_loadu_ps(yo_row + d), _mm512_loadu_ps(yd_row + d));
              vy = _mm512_fmadd_ps(vDh, _mm512_loadu_ps(x_row + d), vy);
              _mm512_storeu_ps(y_row + d, vy);
            }
#else
            for (int64_t d = 0; d < D; ++d) y_row[d] = yd_row[d] + decay_out * yo_row[d] + Dh * x_row[d];
#endif
          }

          // 4. cur_state[D, N] = chunk_decay * cur_state + x_dt[clen, D]^T @ B_dec[clen, N]
          const float cs_end = dA_cs[clen - 1];
          const float chunk_decay = std::expf(cs_end);
          for (int64_t l = 0; l < clen; ++l) {
            const float dec = std::expf(cs_end - dA_cs[l]);
            const float* b_row = B_buf.data() + l * N;
            float* bd_row = B_dec.data() + l * N;
            for (int64_t n = 0; n < N; ++n) bd_row[n] = b_row[n] * dec;
          }
          if (amx_ok) {
            for (int64_t i = 0; i < D * N; ++i) cur_state[i] *= chunk_decay;
            // A_bf16 = x_dt^T [D, clen]
            for (int64_t d = 0; d < D; ++d) {
              for (int64_t l = 0; l < clen; ++l) {
                A_bf16[d * clen + l] = static_cast<at::BFloat16>(x_dt[l * D + d]);
              }
            }
            pack_bf16_rowmajor_to_vnni2(B_vnni.data(), B_dec.data(), clen, N, false);
            at::native::cpublas::brgemm(D, N, clen, clen, N, N, true, A_bf16.data(), B_vnni.data(), cur_state.data());
          } else {
            auto t_st = at::from_blob(cur_state.data(), {D, N}, f32_opts);
            auto t_xdt = at::from_blob(x_dt.data(), {clen, D}, f32_opts);
            auto t_Bd = at::from_blob(B_dec.data(), {clen, N}, f32_opts);
            at::addmm_out(t_st, t_st, t_xdt.t(), t_Bd, chunk_decay, 1.0f);
          }
        }

        if (slot >= 0 && slot < max_slots) {
          std::memcpy(s_base + (slot * H + h) * D * N, cur_state.data(), D * N * sizeof(float));
        }
      }
    }
    if (used_brgemm) at::native::cpublas::brgemm_release();
  }
  return y.to(x.scalar_type());
}

// Prepack [C, 4] BF16 conv1d weights -> [C/32, 4, 32] FP32 (only 96 KB, done once at load!)
at::Tensor pack_conv1d_w4_fp32(const at::Tensor& weight) {
  TORCH_CHECK(weight.is_cpu() && weight.dim() == 2 && weight.size(1) == 4 && weight.size(0) % 32 == 0);
  auto wf = weight.to(at::kFloat).contiguous();
  const int64_t C = wf.size(0);
  const int64_t C32 = C / 32;
  auto out = at::empty({C32, 4, 32}, at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
  const float* src = wf.data_ptr<float>();
  float* dst = out.data_ptr<float>();
  for (int64_t cb = 0; cb < C32; ++cb) {
    for (int k = 0; k < 4; ++k) {
      for (int i = 0; i < 32; ++i) {
        dst[(cb * 4 + k) * 32 + i] = src[(cb * 32 + i) * 4 + k];
      }
    }
  }
  return out;
}

// ============================================================================
// K5b: Prepacked Tiled 128x64 AVX-512 Causal Conv1d (NT stores + fused state + has_initial_state)
// ============================================================================
at::Tensor causal_conv1d_fwd_avx512_cpu(
    const at::Tensor& x_tc,           // [T, C] contiguous BF16
    const at::Tensor& packed_w_fp32,  // [C/32, 4, 32] FP32 (from pack_conv1d_w4_fp32) or [C, 4] BF16
    const at::Tensor& bias_fp32,      // [C] FP32 or BF16
    const at::Tensor& cu_seqlens,     // [n_seqs + 1]
    const std::optional<at::Tensor>& conv_states = std::nullopt,       // [num_slots, C, 3] BF16
    const std::optional<at::Tensor>& cache_indices = std::nullopt,     // [n_seqs]
    const std::optional<at::Tensor>& has_initial_state = std::nullopt  // [n_seqs] bool
) {
  TORCH_CHECK(x_tc.is_cpu() && x_tc.scalar_type() == at::kBFloat16);
  auto xc = x_tc.contiguous();
  auto wp = (packed_w_fp32.dim() == 3 && packed_w_fp32.scalar_type() == at::kFloat)
                ? packed_w_fp32.contiguous()
                : pack_conv1d_w4_fp32(packed_w_fp32);
  auto bc = (bias_fp32.scalar_type() == at::kFloat) ? bias_fp32.contiguous() : bias_fp32.to(at::kFloat).contiguous();
  auto cuc = cu_seqlens.to(at::kLong).contiguous();

  const int64_t T = xc.size(0);
  const int64_t C = xc.size(1);
  const int64_t n_seqs = cuc.size(0) - 1;
  TORCH_CHECK(C % 64 == 0, "C must be multiple of 64");

  constexpr int64_t BLOCK_M = 32;
  constexpr int64_t BLOCK_N = 64;
  const int64_t NB = C / BLOCK_N;

  struct SeqTile { int64_t seq, t0, t1, mb_start, mb_len; bool is_last; };
  std::vector<SeqTile> tiles;
  const int64_t* cu_ptr = cuc.data_ptr<int64_t>();
  for (int64_t s = 0; s < n_seqs; ++s) {
    const int64_t t0 = cu_ptr[s], t1 = cu_ptr[s + 1];
    const int64_t slen = t1 - t0;
    for (int64_t m0 = 0; m0 < slen; m0 += BLOCK_M) {
      int64_t mlen = std::min(BLOCK_M, slen - m0);
      tiles.push_back({s, t0, t1, m0, mlen, (m0 + mlen == slen)});
    }
  }
  const int64_t num_mtiles = static_cast<int64_t>(tiles.size());

  auto out = at::empty_like(xc);
  const auto* x_ptr = xc.data_ptr<at::BFloat16>();
  const float* wp_ptr = wp.data_ptr<float>();
  const float* b_ptr = bc.data_ptr<float>();
  auto* o_ptr = out.data_ptr<at::BFloat16>();
  // 12.6 MB output fits in EMR's 320 MB L3; NT stores hurt by bypassing L3 (verified job 441271: 194.9us vs 158.7us)
  const bool use_nt_store = false;

  at::BFloat16* cs_ptr = conv_states.has_value() ? conv_states.value().data_ptr<at::BFloat16>() : nullptr;
  const int64_t cs_stride_slot = conv_states.has_value() ? conv_states.value().stride(0) : 0;
  const int64_t cs_stride_c = conv_states.has_value() ? conv_states.value().stride(1) : 0;
  const int64_t cs_stride_k = conv_states.has_value() ? conv_states.value().stride(2) : 0;
  const int64_t max_slots = conv_states.has_value() ? conv_states.value().size(0) : 0;
  auto ci_c = cache_indices.has_value() ? cache_indices.value().to(at::kLong).contiguous() : at::Tensor();
  const int64_t* ci_ptr = cache_indices.has_value() ? ci_c.data_ptr<int64_t>() : nullptr;
  auto his_c = has_initial_state.has_value() ? has_initial_state.value().to(at::kBool).contiguous() : at::Tensor();
  const bool* his_ptr = has_initial_state.has_value() ? his_c.data_ptr<bool>() : nullptr;

  const int64_t total_tasks = num_mtiles * NB;
#pragma omp parallel for schedule(static)
  for (int64_t task = 0; task < total_tasks; ++task) {
    const int64_t mt_idx = task / NB;
    const int64_t nb = task % NB;
    const auto& tile = tiles[mt_idx];
    const int64_t c0 = nb * BLOCK_N;
    const int64_t slot = (cs_ptr && ci_ptr) ? ci_ptr[tile.seq] : -1;
    const bool use_init = (tile.mb_start == 0 && cs_ptr && his_ptr && his_ptr[tile.seq] && slot >= 0 && slot < max_slots);

#if defined(__AVX512F__) && defined(__AVX512BF16__)
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 neg_zero = _mm512_set1_ps(-0.0f);

    for (int sub = 0; sub < 2; ++sub) {
      const int64_t cb_idx = nb * 2 + sub;
      const int64_t cb = cb_idx * 32;
      const float* wbase = wp_ptr + cb_idx * 128;
      // 8 direct aligned 512-bit loads — ZERO scalar unpack!
      const __m512 vw0_0 = _mm512_loadu_ps(wbase + 0),   vw0_1 = _mm512_loadu_ps(wbase + 16);
      const __m512 vw1_0 = _mm512_loadu_ps(wbase + 32),  vw1_1 = _mm512_loadu_ps(wbase + 48);
      const __m512 vw2_0 = _mm512_loadu_ps(wbase + 64),  vw2_1 = _mm512_loadu_ps(wbase + 80);
      const __m512 vw3_0 = _mm512_loadu_ps(wbase + 96),  vw3_1 = _mm512_loadu_ps(wbase + 112);
      const __m512 vb_0  = _mm512_loadu_ps(b_ptr + cb),  vb_1  = _mm512_loadu_ps(b_ptr + cb + 16);

      auto load_halo = [&](int64_t rel_m, __m512& h0, __m512& h1) {
        if (rel_m >= 0) {
          const at::BFloat16* xp = x_ptr + (tile.t0 + rel_m) * C + cb;
          h0 = bf16_to_fp32_16(xp);
          h1 = bf16_to_fp32_16(xp + 16);
        } else if (use_init) {
          const int64_t k_idx = 3 + rel_m;
          alignas(64) float tmp[32];
          for (int i = 0; i < 32; ++i) {
            tmp[i] = static_cast<float>(cs_ptr[slot * cs_stride_slot + (cb + i) * cs_stride_c + k_idx * cs_stride_k]);
          }
          h0 = _mm512_load_ps(tmp);
          h1 = _mm512_load_ps(tmp + 16);
        } else {
          h0 = _mm512_setzero_ps();
          h1 = _mm512_setzero_ps();
        }
      };

      __m512 x0_0, x0_1, x1_0, x1_1, x2_0, x2_1;
      load_halo(tile.mb_start - 3, x0_0, x0_1);
      load_halo(tile.mb_start - 2, x1_0, x1_1);
      load_halo(tile.mb_start - 1, x2_0, x2_1);

      for (int64_t m = 0; m < tile.mb_len; ++m) {
        const int64_t tok = tile.t0 + tile.mb_start + m;
        const at::BFloat16* xp = x_ptr + tok * C + cb;
        if (m + 2 < tile.mb_len) {
          _mm_prefetch(reinterpret_cast<const char*>(xp + 2 * C), _MM_HINT_T0);
        }
        __m512 x3_0 = bf16_to_fp32_16(xp);
        __m512 x3_1 = bf16_to_fp32_16(xp + 16);

        __m512 a0 = _mm512_fmadd_ps(x0_0, vw0_0, vb_0);
        __m512 a1 = _mm512_fmadd_ps(x0_1, vw0_1, vb_1);
        a0 = _mm512_fmadd_ps(x1_0, vw1_0, a0);
        a1 = _mm512_fmadd_ps(x1_1, vw1_1, a1);
        a0 = _mm512_fmadd_ps(x2_0, vw2_0, a0);
        a1 = _mm512_fmadd_ps(x2_1, vw2_1, a1);
        a0 = _mm512_fmadd_ps(x3_0, vw3_0, a0);
        a1 = _mm512_fmadd_ps(x3_1, vw3_1, a1);

        __m512 s0 = _mm512_div_ps(one, _mm512_add_ps(one, avx512_exp_ps(_mm512_xor_ps(a0, neg_zero))));
        __m512 s1 = _mm512_div_ps(one, _mm512_add_ps(one, avx512_exp_ps(_mm512_xor_ps(a1, neg_zero))));
        __m512bh vb_out = _mm512_cvtne2ps_pbh(_mm512_mul_ps(a1, s1), _mm512_mul_ps(a0, s0));
        auto* op = reinterpret_cast<__m512i*>(o_ptr + tok * C + cb);
        if (use_nt_store) {
          _mm512_stream_si512(op, reinterpret_cast<__m512i>(vb_out));
        } else {
          _mm512_storeu_si512(op, reinterpret_cast<__m512i>(vb_out));
        }

        x0_0 = x1_0; x0_1 = x1_1;
        x1_0 = x2_0; x1_1 = x2_1;
        x2_0 = x3_0; x2_1 = x3_1;
      }

      if (tile.is_last && cs_ptr && slot >= 0 && slot < max_slots) {
        alignas(64) at::BFloat16 h0[32], h1[32], h2[32];
        fp32_to_bf16_32(h0, x0_0, x0_1);
        fp32_to_bf16_32(h1, x1_0, x1_1);
        fp32_to_bf16_32(h2, x2_0, x2_1);
        for (int i = 0; i < 32; ++i) {
          at::BFloat16* base = cs_ptr + slot * cs_stride_slot + (cb + i) * cs_stride_c;
          base[0 * cs_stride_k] = h0[i];
          base[1 * cs_stride_k] = h1[i];
          base[2 * cs_stride_k] = h2[i];
        }
      }
    }
#endif
  }
  if (use_nt_store) _mm_sfence();
  return out;
}

// ============================================================================
// K1-W8A16: Per-channel INT8 Weight-Only Non-Gated ReLU^2 FusedMoE (50% DRAM!)
// ============================================================================
// Quantizes [E, N, K] BF16 -> VNNI2 int8 [E, N/32, K/2, 32, 2] + FP32 scale [E, N].
// Cuts decode MoE weight traffic by 2x (58.75 GB -> 29.38 GB); scale applied once in epilogue.
std::tuple<at::Tensor, at::Tensor> quantize_pack_w8a16_vnni2_3d(const at::Tensor& w) {
  TORCH_CHECK(w.is_cpu() && w.scalar_type() == at::kBFloat16 && w.dim() == 3);
  auto wc = w.contiguous();
  const int64_t E = wc.size(0);
  const int64_t N = wc.size(1);
  const int64_t K = wc.size(2);
  TORCH_CHECK(N % 32 == 0 && K % 2 == 0);
  const int64_t NB = N / 32;
  const int64_t K2 = K / 2;

  auto wq = at::empty({E, N, K}, at::TensorOptions().dtype(at::kChar).device(at::kCPU));
  auto scales = at::empty({E, N}, at::TensorOptions().dtype(at::kFloat).device(at::kCPU));
  const auto* src = wc.data_ptr<at::BFloat16>();
  int8_t* dst = wq.data_ptr<int8_t>();
  float* sc_ptr = scales.data_ptr<float>();

#pragma omp parallel for collapse(2) schedule(static)
  for (int64_t e = 0; e < E; ++e) {
    for (int64_t nb = 0; nb < NB; ++nb) {
      const at::BFloat16* s_base = src + (e * N + nb * 32) * K;
      int8_t* d_base = dst + e * N * K + nb * 32 * K;
      float inv_sc[32];
      for (int64_t n = 0; n < 32; ++n) {
        const at::BFloat16* row = s_base + n * K;
        float amax = 1e-8f;
        for (int64_t k = 0; k < K; ++k) {
          float v = std::fabs(static_cast<float>(row[k]));
          if (v > amax) amax = v;
        }
        float sc = amax / 127.0f;
        sc_ptr[e * N + nb * 32 + n] = sc;
        inv_sc[n] = 127.0f / amax;
      }
      for (int64_t k = 0; k < K2; ++k) {
        for (int64_t n = 0; n < 32; ++n) {
          int q0 = static_cast<int>(std::lrintf(static_cast<float>(s_base[n * K + 2 * k + 0]) * inv_sc[n]));
          int q1 = static_cast<int>(std::lrintf(static_cast<float>(s_base[n * K + 2 * k + 1]) * inv_sc[n]));
          q0 = std::max(-127, std::min(127, q0));
          q1 = std::max(-127, std::min(127, q1));
          d_base[k * 64 + n * 2 + 0] = static_cast<int8_t>(q0);
          d_base[k * 64 + n * 2 + 1] = static_cast<int8_t>(q1);
        }
      }
    }
  }
  return std::make_tuple(wq, scales);
}

#if defined(__AVX512F__) && defined(__AVX512BF16__)
inline __m512bh int8_32_to_bf16_32(const int8_t* p) {
  __m128i lo16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
  __m128i hi16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16));
  __m512 f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo16));
  __m512 f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi16));
  return _mm512_cvtne2ps_pbh(f1, f0);
}

template <int ROWS, bool APPLY_RELU2_TO_BF16>
inline void tinygemm_w8a16_vnni2_n32(
    const at::BFloat16* __restrict__ A,
    const int8_t* __restrict__ B,      // [K/2, 32, 2] int8 (HALF the bytes!)
    const float* __restrict__ scale,   // [32] FP32
    void* __restrict__ C_out,
    int64_t K,
    int64_t lda,
    int64_t ldc) {
  __m512 acc0[ROWS], acc1[ROWS];
#pragma GCC unroll 4
  for (int r = 0; r < ROWS; ++r) {
    acc0[r] = _mm512_setzero_ps();
    acc1[r] = _mm512_setzero_ps();
  }
  const int64_t K2 = K >> 1;
  const uint32_t* A32 = reinterpret_cast<const uint32_t*>(A);
  const int64_t lda32 = lda >> 1;

  for (int64_t k = 0; k < K2; ++k) {
    const __m512bh b0 = int8_32_to_bf16_32(B + k * 64);
    const __m512bh b1 = int8_32_to_bf16_32(B + k * 64 + 32);
#pragma GCC unroll 4
    for (int r = 0; r < ROWS; ++r) {
      __m512bh a_bcast = reinterpret_cast<__m512bh>(_mm512_set1_epi32(static_cast<int>(A32[r * lda32 + k])));
      acc0[r] = _mm512_dpbf16_ps(acc0[r], a_bcast, b0);
      acc1[r] = _mm512_dpbf16_ps(acc1[r], a_bcast, b1);
    }
  }

  const __m512 sc0 = _mm512_loadu_ps(scale);
  const __m512 sc1 = _mm512_loadu_ps(scale + 16);
  if constexpr (APPLY_RELU2_TO_BF16) {
    const __m512 zero = _mm512_setzero_ps();
    auto* dst = reinterpret_cast<at::BFloat16*>(C_out);
#pragma GCC unroll 4
    for (int r = 0; r < ROWS; ++r) {
      __m512 v0 = _mm512_max_ps(_mm512_mul_ps(acc0[r], sc0), zero);
      __m512 v1 = _mm512_max_ps(_mm512_mul_ps(acc1[r], sc1), zero);
      fp32_to_bf16_32(dst + r * ldc, _mm512_mul_ps(v0, v0), _mm512_mul_ps(v1, v1));
    }
  } else {
    auto* dst = reinterpret_cast<float*>(C_out);
#pragma GCC unroll 4
    for (int r = 0; r < ROWS; ++r) {
      _mm512_storeu_ps(dst + r * ldc, _mm512_mul_ps(acc0[r], sc0));
      _mm512_storeu_ps(dst + r * ldc + 16, _mm512_mul_ps(acc1[r], sc1));
    }
  }
}

template <bool APPLY_RELU2_TO_BF16>
inline void dispatch_tinygemm_w8a16_n32(
    const at::BFloat16* A,
    const int8_t* B,
    const float* scale,
    void* C_out,
    int64_t M,
    int64_t K,
    int64_t lda,
    int64_t ldc) {
  int64_t m = 0;
  for (; m + 4 <= M; m += 4) {
    void* dst = APPLY_RELU2_TO_BF16
                    ? static_cast<void*>(reinterpret_cast<at::BFloat16*>(C_out) + m * ldc)
                    : static_cast<void*>(reinterpret_cast<float*>(C_out) + m * ldc);
    tinygemm_w8a16_vnni2_n32<4, APPLY_RELU2_TO_BF16>(A + m * lda, B, scale, dst, K, lda, ldc);
  }
  int64_t rem = M - m;
  if (rem > 0) {
    void* dst = APPLY_RELU2_TO_BF16
                    ? static_cast<void*>(reinterpret_cast<at::BFloat16*>(C_out) + m * ldc)
                    : static_cast<void*>(reinterpret_cast<float*>(C_out) + m * ldc);
    if (rem == 1) tinygemm_w8a16_vnni2_n32<1, APPLY_RELU2_TO_BF16>(A + m * lda, B, scale, dst, K, lda, ldc);
    else if (rem == 2) tinygemm_w8a16_vnni2_n32<2, APPLY_RELU2_TO_BF16>(A + m * lda, B, scale, dst, K, lda, ldc);
    else if (rem == 3) tinygemm_w8a16_vnni2_n32<3, APPLY_RELU2_TO_BF16>(A + m * lda, B, scale, dst, K, lda, ldc);
  }
}
#endif

at::Tensor relu2_fused_moe_w8a16_cpu(
    const at::Tensor& x,
    const at::Tensor& packed_w1_i8,
    const at::Tensor& w1_scales,
    const at::Tensor& packed_w2_i8,
    const at::Tensor& w2_scales,
    const at::Tensor& topk_weights,
    const at::Tensor& topk_ids) {
  TORCH_CHECK(x.is_cpu() && x.scalar_type() == at::kBFloat16 && x.dim() == 2);
  TORCH_CHECK(packed_w1_i8.is_cpu() && packed_w1_i8.scalar_type() == at::kChar && packed_w1_i8.dim() == 3);
  TORCH_CHECK(packed_w2_i8.is_cpu() && packed_w2_i8.scalar_type() == at::kChar && packed_w2_i8.dim() == 3);

  auto xc = x.contiguous();
  auto w1c = packed_w1_i8.contiguous();
  auto w1sc = w1_scales.to(at::kFloat).contiguous();
  auto w2c = packed_w2_i8.contiguous();
  auto w2sc = w2_scales.to(at::kFloat).contiguous();
  auto twc = topk_weights.to(at::kFloat).contiguous();
  auto tidc = topk_ids.to(at::kInt).contiguous();

  const int64_t M = xc.size(0);
  const int64_t K = xc.size(1);
  const int64_t E = w1c.size(0);
  const int64_t N = w1c.size(1);
  const int64_t topk = tidc.size(1);
  auto output = at::empty({M, K}, xc.options());
  if (M == 0) return output;

  const int64_t total_pairs = M * topk;
  const int32_t* ids_ptr = tidc.data_ptr<int32_t>();
  const float* tw_ptr = twc.data_ptr<float>();

  std::vector<int32_t> counts(E, 0);
  for (int64_t i = 0; i < total_pairs; ++i) counts[ids_ptr[i]]++;
  std::vector<int32_t> offsets(E + 1, 0);
  std::vector<int32_t> active_experts;
  for (int64_t e = 0; e < E; ++e) {
    offsets[e + 1] = offsets[e] + counts[e];
    if (counts[e] > 0) active_experts.push_back(static_cast<int32_t>(e));
  }
  std::vector<int32_t> cursor = offsets;
  std::vector<int32_t> sorted_pair_ids(total_pairs);
  for (int64_t i = 0; i < total_pairs; ++i) sorted_pair_ids[cursor[ids_ptr[i]]++] = static_cast<int32_t>(i);

  constexpr int64_t BLOCK_M = 32;
  constexpr int64_t BLOCK_N = 32;
  struct MBlock { int32_t expert, start, size; };
  std::vector<MBlock> mblocks;
  for (int32_t e : active_experts) {
    for (int32_t off = 0; off < counts[e]; off += BLOCK_M) {
      mblocks.push_back({e, offsets[e] + off, static_cast<int32_t>(std::min<int64_t>(BLOCK_M, counts[e] - off))});
    }
  }

  const int64_t num_mb = static_cast<int64_t>(mblocks.size());
  const int64_t NB1 = N / BLOCK_N;
  const int64_t NB2 = K / BLOCK_N;
  const int64_t stride_w1 = N * K;
  const int64_t stride_w2 = K * N;

  const auto* x_ptr = xc.data_ptr<at::BFloat16>();
  const int8_t* w1_ptr = w1c.data_ptr<int8_t>();
  const float* w1s_ptr = w1sc.data_ptr<float>();
  const int8_t* w2_ptr = w2c.data_ptr<int8_t>();
  const float* w2s_ptr = w2sc.data_ptr<float>();

  static std::vector<at::BFloat16> ic1_buf, sorted_A_buf, tls_ic1_pool;
  static std::vector<float> ic2_buf;
  if (static_cast<int64_t>(ic1_buf.size()) < total_pairs * N) ic1_buf.resize(total_pairs * N);
  if (static_cast<int64_t>(ic2_buf.size()) < total_pairs * K) ic2_buf.resize(total_pairs * K);
  if (static_cast<int64_t>(sorted_A_buf.size()) < total_pairs * K) sorted_A_buf.resize(total_pairs * K);

  const int max_t = omp_get_max_threads();
  const bool use_expert_fused = (num_mb >= 2 * max_t);
  const int64_t per_t_ic1 = BLOCK_M * N;
  if (use_expert_fused && static_cast<int64_t>(tls_ic1_pool.size()) < static_cast<int64_t>(max_t) * per_t_ic1) {
    tls_ic1_pool.resize(static_cast<int64_t>(max_t) * per_t_ic1);
  }

  auto* ic1_ptr = ic1_buf.data();
  auto* ic2_ptr = ic2_buf.data();
  auto* sorted_A_ptr = sorted_A_buf.data();
  auto* out_ptr = output.data_ptr<at::BFloat16>();
  std::vector<int32_t> inv_pos(total_pairs);
  for (int64_t p = 0; p < total_pairs; ++p) inv_pos[sorted_pair_ids[p]] = static_cast<int32_t>(p);

  const int64_t total_tasks_1 = num_mb * NB1;
  const int64_t total_tasks_2 = num_mb * NB2;

#pragma omp parallel
  {
    alignas(64) float C_local[BLOCK_M * BLOCK_N];
    std::vector<at::BFloat16> B_deq(std::max(K, N) * BLOCK_N);
    bool used_brgemm = false;
    const int tid = omp_get_thread_num();

#pragma omp for schedule(static)
    for (int64_t p = 0; p < total_pairs; ++p) {
      int32_t tok = sorted_pair_ids[p] / static_cast<int32_t>(topk);
      std::memcpy(sorted_A_ptr + p * K, x_ptr + tok * K, K * sizeof(at::BFloat16));
    }

    auto run_w1_tile = [&](const MBlock& mb, int64_t nb, at::BFloat16* dst) {
      const at::BFloat16* A = sorted_A_ptr + static_cast<int64_t>(mb.start) * K;
      const int8_t* B = w1_ptr + static_cast<int64_t>(mb.expert) * stride_w1 + nb * BLOCK_N * K;
      const float* sc = w1s_ptr + static_cast<int64_t>(mb.expert) * N + nb * BLOCK_N;
#if defined(__AVX512F__) && defined(__AVX512BF16__)
      if (mb.size <= 4) {
        dispatch_tinygemm_w8a16_n32<true>(A, B, sc, dst, mb.size, K, K, N);
        return;
      }
      for (int64_t k = 0; k < (K * BLOCK_N); k += 32) {
        __m512bh v = int8_32_to_bf16_32(B + k);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(B_deq.data() + k), reinterpret_cast<__m512i>(v));
      }
      at::native::cpublas::brgemm(mb.size, BLOCK_N, K, K, BLOCK_N, BLOCK_N, false, A, B_deq.data(), C_local);
      used_brgemm = true;
      const __m512 sc0 = _mm512_loadu_ps(sc), sc1 = _mm512_loadu_ps(sc + 16);
      const __m512 zero = _mm512_setzero_ps();
      for (int64_t m = 0; m < mb.size; ++m) {
        __m512 v0 = _mm512_max_ps(_mm512_mul_ps(_mm512_loadu_ps(C_local + m * BLOCK_N), sc0), zero);
        __m512 v1 = _mm512_max_ps(_mm512_mul_ps(_mm512_loadu_ps(C_local + m * BLOCK_N + 16), sc1), zero);
        fp32_to_bf16_32(dst + m * N, _mm512_mul_ps(v0, v0), _mm512_mul_ps(v1, v1));
      }
#endif
    };

    auto run_w2_tile = [&](const MBlock& mb, int64_t nb, const at::BFloat16* A_in, float* dst) {
      const int8_t* B = w2_ptr + static_cast<int64_t>(mb.expert) * stride_w2 + nb * BLOCK_N * N;
      const float* sc = w2s_ptr + static_cast<int64_t>(mb.expert) * K + nb * BLOCK_N;
#if defined(__AVX512F__) && defined(__AVX512BF16__)
      if (mb.size <= 4) {
        dispatch_tinygemm_w8a16_n32<false>(A_in, B, sc, dst, mb.size, N, N, K);
        return;
      }
      for (int64_t k = 0; k < (N * BLOCK_N); k += 32) {
        __m512bh v = int8_32_to_bf16_32(B + k);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(B_deq.data() + k), reinterpret_cast<__m512i>(v));
      }
      at::native::cpublas::brgemm(mb.size, BLOCK_N, N, N, BLOCK_N, K, false, A_in, B_deq.data(), dst);
      used_brgemm = true;
      const __m512 sc0 = _mm512_loadu_ps(sc), sc1 = _mm512_loadu_ps(sc + 16);
      for (int64_t m = 0; m < mb.size; ++m) {
        _mm512_storeu_ps(dst + m * K, _mm512_mul_ps(_mm512_loadu_ps(dst + m * K), sc0));
        _mm512_storeu_ps(dst + m * K + 16, _mm512_mul_ps(_mm512_loadu_ps(dst + m * K + 16), sc1));
      }
#endif
    };

    if (use_expert_fused) {
      at::BFloat16* ic1_e = tls_ic1_pool.data() + static_cast<int64_t>(tid) * per_t_ic1;
#pragma omp for schedule(dynamic, 1)
      for (int64_t mb_idx = 0; mb_idx < num_mb; ++mb_idx) {
        const auto& mb = mblocks[mb_idx];
        float* ic2_e = ic2_ptr + static_cast<int64_t>(mb.start) * K;
        for (int64_t nb = 0; nb < NB1; ++nb) run_w1_tile(mb, nb, ic1_e + nb * BLOCK_N);
        for (int64_t nb = 0; nb < NB2; ++nb) run_w2_tile(mb, nb, ic1_e, ic2_e + nb * BLOCK_N);
      }
    } else {
#pragma omp for schedule(static)
      for (int64_t task = 0; task < total_tasks_1; ++task) {
        const auto& mb = mblocks[task / NB1];
        const int64_t nb = task % NB1;
        run_w1_tile(mb, nb, ic1_ptr + static_cast<int64_t>(mb.start) * N + nb * BLOCK_N);
      }
#pragma omp for schedule(static)
      for (int64_t task = 0; task < total_tasks_2; ++task) {
        const auto& mb = mblocks[task / NB2];
        const int64_t nb = task % NB2;
        run_w2_tile(mb, nb, ic1_ptr + static_cast<int64_t>(mb.start) * N, ic2_ptr + static_cast<int64_t>(mb.start) * K + nb * BLOCK_N);
      }
    }
    if (used_brgemm) at::native::cpublas::brgemm_release();

#pragma omp for schedule(static)
    for (int64_t m = 0; m < M; ++m) {
      at::BFloat16* o_row = out_ptr + m * K;
      const int64_t base_pair = m * topk;
#if defined(__AVX512F__) && defined(__AVX512BF16__)
      for (int64_t j = 0; j < K; j += 32) {
        __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
        for (int64_t k_i = 0; k_i < topk; ++k_i) {
          int32_t sp = inv_pos[base_pair + k_i];
          __m512 wv = _mm512_set1_ps(tw_ptr[base_pair + k_i]);
          const float* r = ic2_ptr + static_cast<int64_t>(sp) * K + j;
          acc0 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(r), acc0);
          acc1 = _mm512_fmadd_ps(wv, _mm512_loadu_ps(r + 16), acc1);
        }
        fp32_to_bf16_32(o_row + j, acc0, acc1);
      }
#endif
    }
  }
  return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("pack_vnni2_bf16_3d", &pack_vnni2_bf16_3d, "Pack [E,N,K] BF16 weights to VNNI2");
  m.def("quantize_pack_w8a16_vnni2_3d", &quantize_pack_w8a16_vnni2_3d, "Quantize+pack [E,N,K] BF16->int8 VNNI2+scales");
  m.def("relu2_fused_moe_cpu", &relu2_fused_moe_cpu, "K1: Non-gated ReLU^2 FusedMoE (BF16)");
  m.def("relu2_fused_moe_w8a16_cpu", &relu2_fused_moe_w8a16_cpu, "K1-W8A16: Per-channel INT8 Non-gated ReLU^2 FusedMoE");
  m.def("mamba2_selective_state_update_cpu", &mamba2_selective_state_update_cpu, "K3: Decode SSM state update");
  m.def("mamba2_chunk_scan_cpu", &mamba2_chunk_scan_cpu, "K2: Prefill Mamba-2 chunked SSD (FP32 SGEMM)");
  m.def("mamba2_chunk_scan_bf16_amx_cpu", &mamba2_chunk_scan_bf16_amx_cpu, "K2b: Prefill Mamba-2 chunked SSD (BF16 AMX)");
  m.def("mamba2_gated_rmsnorm_cpu", &mamba2_gated_rmsnorm_cpu, "K4: Gated Group-RMSNorm");
  m.def("relu2_cpu", &relu2_cpu, "K5: AVX-512 ReLU^2");
  m.def("pack_conv1d_w4_fp32", &pack_conv1d_w4_fp32, "Prepack [C,4] BF16 conv1d weights to [C/32,4,32] FP32");
  m.def("causal_conv1d_fwd_avx512_cpu", &causal_conv1d_fwd_avx512_cpu,
        "K5b: Tiled 32x64 AVX-512 causal_conv1d with fused conv_states + has_initial_state",
        py::arg("x_tc"), py::arg("weight"), py::arg("bias"), py::arg("cu_seqlens"),
        py::arg("conv_states") = std::nullopt, py::arg("cache_indices") = std::nullopt,
        py::arg("has_initial_state") = std::nullopt);
}
