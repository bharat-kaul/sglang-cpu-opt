#pragma once
// DSv4 Stage-2 Single-Region Cooperative MoE & Shared Expert kernels.
// Collapses the 4 separate OpenMP fork-join regions of fused_experts_fp_kernel_impl
// (and 3 separate regions of shared_expert_fp8_kernel_impl) into ONE `#pragma omp parallel`
// region per call, plus flat dynamic (mb, nb) load balancing for low-M decode (!use_brgemm)
// where each mb is a distinct expert (zero cross-mb weight reuse) and uneven expert row
// counts otherwise cause straggler tails.
#include "common.h"
#include "gemm.h"
#include "dsv4_moe_clamp.h"
#include <cstdlib>
#include <vector>

inline bool& dsv4_moe_single_region_ref() {
  static bool on = []() {
    const char* v = std::getenv("INTEL_CPU_DSV4_MOE_SINGLE_REGION");
    return v == nullptr || std::string(v) != "0";
  }();
  return on;
}

inline bool dsv4_moe_single_region_enabled() {
  return dsv4_moe_single_region_ref();
}

inline void dsv4_parallel_2d_bounds(
    int64_t m, int64_t n, int nth, int ith,
    int64_t& begin_m, int64_t& end_m, int64_t& begin_n, int64_t& end_n) {
  int eff_nth = (m == 1) ? nth : std::max(1, (nth >> 1) * 2);
  if (ith >= eff_nth) {
    begin_m = end_m = 0;
    begin_n = end_n = 0;
    return;
  }
  float r = float(m) / float(std::max<int64_t>(n, 1));
  int nth_m = std::max(1, (int)std::ceil(std::sqrt(r * eff_nth)));
  int nth_n = 1;
  for (; nth_m > 0; --nth_m) {
    nth_n = eff_nth / nth_m;
    if (nth_m * nth_n == eff_nth) break;
  }
  int ith_m = ith / nth_n;
  int ith_n = ith % nth_n;
  int64_t bm = div_up(m, (int64_t)nth_m);
  int64_t bn = div_up(n, (int64_t)nth_n);
  begin_m = ith_m * bm;
  end_m = std::min(m, begin_m + bm);
  begin_n = ith_n * bn;
  end_n = std::min(n, begin_n + bn);
}

template <typename scalar_t, typename packed_t, typename param_t, bool is_mxfp4>
void dsv4_fused_experts_fp_single_region_impl(
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ ic0,
    scalar_t* __restrict__ ic1,
    scalar_t* __restrict__ ic2,
    scalar_t* __restrict__ A_tmp,
    scalar_t* __restrict__ B_tmp,
    float* __restrict__ C_tmp,
    const scalar_t* __restrict__ input,
    const packed_t* __restrict__ packed_w1,
    const packed_t* __restrict__ packed_w2,
    const float* __restrict__ w1_bias,
    const float* __restrict__ w2_bias,
    const param_t* __restrict__ w1s,
    const param_t* __restrict__ w2s,
    int64_t block_size_N,
    int64_t block_size_K,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ expert_ids,
    const int32_t* __restrict__ offsets,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t E,
    int64_t topk,
    int64_t num_tokens_post_pad,
    float alpha,
    float limit,
    CPUActMethod act_func,
    bool with_bias) {
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();

  const int64_t MB = div_up(num_tokens_post_pad, BLOCK_M);
  const int64_t NB = div_up(2 * N, BLOCK_N);
  const int64_t scale_size_N1 = div_up(2 * N, block_size_N);
  const int64_t scale_size_K1 = div_up(K, block_size_K);
  const int64_t blocks_n_per_group = block_size_N / BLOCK_N;
  auto scale_offset_per_block = [&](int64_t a) -> int64_t {
    if constexpr (is_mxfp4) return a * BLOCK_N;
    else return a / blocks_n_per_group;
  };

  const int64_t packed_K = get_row_size<packed_t>(K);
  const int64_t stride_e1 = 2 * N * packed_K;
  const int64_t stride_n1 = packed_K;

  const int64_t OC = K;
  const int64_t IC = N;
  const int64_t MB2 = MB;
  const int64_t NB2 = div_up(OC, BLOCK_N);
  const int64_t scale_size_N2 = div_up(K, block_size_N);
  const int64_t scale_size_K2 = div_up(N, block_size_K);
  const int64_t packed_IC = get_row_size<packed_t>(IC);
  const int64_t stride_e2 = OC * packed_IC;
  const int64_t stride_oc = packed_IC;

  const int64_t avg_M = std::max(int64_t(1), M * topk / E);
  const bool use_brgemm = can_use_brgemm<packed_t>(avg_M);
  const int64_t B_tmp_size_per_thread = MAX_CACHE_BLOCK_SIZE * BLOCK_N * std::max(K, N);
  const bool flat_decode = !use_brgemm;

  // Hoist A gather once for flat decode scheduling (small: M*topk*K*2B <= ~768KB at B=32).
  std::vector<scalar_t> A_gathered;
  if (flat_decode) {
    A_gathered.resize((size_t)(M * topk * K));
  }
  scalar_t* __restrict__ Ag = flat_decode ? A_gathered.data() : nullptr;

#if defined(_OPENMP)
#pragma omp parallel
#endif
  {
    const int tid = get_thread_num();
#if defined(_OPENMP)
    const int nth = omp_get_num_threads();
#else
    const int nth = 1;
#endif
    alignas(64) scalar_t C_local[BLOCK_M * BLOCK_K];

    // ---- Stage 1: ic0 = hidden_states @ w1 ----
    if (flat_decode) {
      // Gather A once per mb in parallel across the existing team.
#if defined(_OPENMP)
#pragma omp for schedule(static)
#endif
      for (int64_t mb = 0; mb < MB; ++mb) {
        const int64_t m_size = offsets[mb + 1] - offsets[mb];
        const int64_t offset = offsets[mb];
        const int32_t* A_ids = sorted_ids + mb * BLOCK_M;
        for (int64_t m = 0; m < m_size; ++m) {
          int32_t index = A_ids[m] / topk;
          copy_stub(Ag + (offset + m) * K, input + index * K, K);
        }
      }
      // Flat dynamic load-balanced (mb, nb) execution (zero cross-mb weight reuse at decode).
      const int64_t total_tiles1 = MB * NB;
#if defined(_OPENMP)
#pragma omp for schedule(dynamic, 4)
#endif
      for (int64_t t = 0; t < total_tiles1; ++t) {
        const int64_t mb = t / NB;
        const int64_t nb = t % NB;
        const int64_t m_size = offsets[mb + 1] - offsets[mb];
        const int64_t n_size = std::min(2 * N - nb * BLOCK_N, BLOCK_N);
        const int32_t expert_id = expert_ids[mb];
        const packed_t* __restrict__ B = packed_w1 + expert_id * stride_e1 + nb * BLOCK_N * stride_n1;
        const param_t* __restrict__ Bs =
            w1s + expert_id * scale_size_N1 * scale_size_K1 + scale_offset_per_block(nb) * scale_size_K1;
        const float* __restrict__ B_bias = with_bias ? w1_bias + expert_id * 2 * N + nb * BLOCK_N : nullptr;
        const int64_t offset = offsets[mb];
        tinygemm_kernel<scalar_t>(
            Ag + offset * K, B, ic0 + offset * 2 * N + nb * BLOCK_N,
            B_tmp + tid * B_tmp_size_per_thread, C_tmp + tid * 2 * BLOCK_M * BLOCK_N,
            B_bias, Bs, m_size, n_size, K, K, n_size, 2 * N,
            false, block_size_K, true);
      }
    } else {
      int64_t mb0, mb1, nb0, nb1;
      dsv4_parallel_2d_bounds(MB, NB, nth, tid, mb0, mb1, nb0, nb1);
      scalar_t* __restrict__ A = A_tmp + tid * BLOCK_M * K;
      loop_2d<packed_t>(mb0, mb1, nb0, nb1, BLOCK_N * K, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
        int64_t n_size = std::min(2 * N - nb * BLOCK_N, BLOCK_N);
        int32_t expert_id = expert_ids[mb];
        const packed_t* __restrict__ B = packed_w1 + expert_id * stride_e1 + nb * BLOCK_N * stride_n1;
        const param_t* __restrict__ Bs =
            w1s + expert_id * scale_size_N1 * scale_size_K1 + scale_offset_per_block(nb) * scale_size_K1;
        const float* __restrict__ B_bias = with_bias ? w1_bias + expert_id * 2 * N + nb * BLOCK_N : nullptr;
        int32_t pre_expert_id = mb == 0 ? -1 : expert_ids[mb - 1];
        bool do_unpack = (mb == mb0) || (expert_id != pre_expert_id);
        int64_t m_size = offsets[mb + 1] - offsets[mb];
        if (nb_offset == 0) {
          const int32_t* A_ids = sorted_ids + mb * BLOCK_M;
          for (int64_t m = 0; m < m_size; ++m) {
            int32_t index = A_ids[m] / topk;
            copy_stub(A + m * K, input + index * K, K);
          }
        }
        const int64_t offset = offsets[mb];
        tinygemm_kernel<scalar_t>(
            A, B, ic0 + offset * 2 * N + nb * BLOCK_N,
            B_tmp + tid * B_tmp_size_per_thread + nb_offset * BLOCK_N * K,
            C_tmp + tid * 2 * BLOCK_M * BLOCK_N,
            B_bias, Bs, m_size, n_size, K, K, n_size, 2 * N,
            true, block_size_K, do_unpack);
      });
      at::native::cpublas::brgemm_release();
#if defined(_OPENMP)
#pragma omp barrier
#endif
    }

    // ---- Stage 1.5: ic1 = activation(ic0) (inside SAME OpenMP team!) ----
    const int64_t total_active = (MB > 0) ? offsets[MB] : 0;
    const bool ep_sparse = (total_active < M * topk);
    {
      int64_t b15 = 0, e15 = 0;
      balance211(total_active, (int64_t)nth, (int64_t)tid, b15, e15);
      for (int64_t m = b15; m < e15; ++m) {
        if (act_func == CPUActMethod::silu_and_mul) {
          if constexpr (is_mxfp4) {
            dsv4_silu_clamp_mul(ic1 + m * N, ic0 + m * 2 * N, ic0 + m * 2 * N + N, N, limit);
          } else {
            silu_and_mul_stub(ic1 + m * N, ic0 + m * 2 * N, ic0 + m * 2 * N + N, N);
          }
        } else if (act_func == CPUActMethod::gelu_and_mul) {
          gelu_and_mul_stub(ic1 + m * N, ic0 + m * 2 * N, ic0 + m * 2 * N + N, N);
        } else if (act_func == CPUActMethod::swiglu) {
          clamp_sigmoid_and_mul_stub(ic1 + m * N, ic0 + m * 2 * N, N / 2, alpha, limit);
          clamp_sigmoid_and_mul_stub(ic1 + m * N + N / 2, ic0 + m * 2 * N + N, N / 2, alpha, limit);
        }
      }
      if (ep_sparse) {
        int64_t bz = 0, ez = 0;
        balance211(M * topk, (int64_t)nth, (int64_t)tid, bz, ez);
        if (ez > bz) {
          std::memset(ic2 + bz * K, 0, (ez - bz) * K * sizeof(scalar_t));
        }
      }
    }
#if defined(_OPENMP)
#pragma omp barrier
#endif

    // ---- Stage 2: ic2 = ic1 @ w2 * topk_weights ----
    if (flat_decode) {
      const int64_t total_tiles2 = MB2 * NB2;
#if defined(_OPENMP)
#pragma omp for schedule(dynamic, 4)
#endif
      for (int64_t t = 0; t < total_tiles2; ++t) {
        const int64_t mb = t / NB2;
        const int64_t nb = t % NB2;
        const int64_t m_size = offsets[mb + 1] - offsets[mb];
        const int64_t n_size = std::min(OC - nb * BLOCK_N, BLOCK_N);
        const scalar_t* __restrict__ A = ic1 + offsets[mb] * N;
        const int32_t* A_ids = sorted_ids + mb * BLOCK_M;
        const int32_t expert_id = expert_ids[mb];
        const packed_t* __restrict__ B = packed_w2 + expert_id * stride_e2 + nb * BLOCK_N * stride_oc;
        const param_t* __restrict__ Bs =
            w2s + expert_id * scale_size_N2 * scale_size_K2 + scale_offset_per_block(nb) * scale_size_K2;
        const float* __restrict__ B_bias = with_bias ? w2_bias + expert_id * OC + nb * BLOCK_N : nullptr;
        tinygemm_kernel<scalar_t>(
            A, B, C_local,
            B_tmp + tid * B_tmp_size_per_thread, C_tmp + tid * 2 * BLOCK_M * BLOCK_N,
            B_bias, Bs, m_size, n_size, IC, IC, n_size, BLOCK_N,
            false, block_size_K, true);
        for (int64_t m = 0; m < m_size; ++m) {
          int32_t index = A_ids[m];
          float weight = topk_weights[index];
          copy_mul_stub(ic2 + index * K + nb * BLOCK_N, C_local + m * BLOCK_N, weight, n_size);
        }
      }
    } else {
      int64_t mb0, mb1, nb0, nb1;
      dsv4_parallel_2d_bounds(MB2, NB2, nth, tid, mb0, mb1, nb0, nb1);
      loop_2d<packed_t>(mb0, mb1, nb0, nb1, BLOCK_N * IC, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
        int64_t m_size = offsets[mb + 1] - offsets[mb];
        int64_t n_size = std::min(OC - nb * BLOCK_N, BLOCK_N);
        const scalar_t* __restrict__ A = ic1 + offsets[mb] * N;
        const int32_t* A_ids = sorted_ids + mb * BLOCK_M;
        int32_t expert_id = expert_ids[mb];
        const packed_t* __restrict__ B = packed_w2 + expert_id * stride_e2 + nb * BLOCK_N * stride_oc;
        const param_t* __restrict__ Bs =
            w2s + expert_id * scale_size_N2 * scale_size_K2 + scale_offset_per_block(nb) * scale_size_K2;
        const float* __restrict__ B_bias = with_bias ? w2_bias + expert_id * OC + nb * BLOCK_N : nullptr;
        int32_t pre_expert_id = mb == 0 ? -1 : expert_ids[mb - 1];
        bool do_unpack = (mb == mb0) || (expert_id != pre_expert_id);
        tinygemm_kernel<scalar_t>(
            A, B, C_local,
            B_tmp + tid * B_tmp_size_per_thread + nb_offset * BLOCK_N * IC,
            C_tmp + tid * 2 * BLOCK_M * BLOCK_N,
            B_bias, Bs, m_size, n_size, IC, IC, n_size, BLOCK_N,
            true, block_size_K, do_unpack);
        for (int64_t m = 0; m < m_size; ++m) {
          int32_t index = A_ids[m];
          float weight = topk_weights[index];
          copy_mul_stub(ic2 + index * K + nb * BLOCK_N, C_local + m * BLOCK_N, weight, n_size);
        }
      });
      at::native::cpublas::brgemm_release();
#if defined(_OPENMP)
#pragma omp barrier
#endif
    }

    // ---- Stage 3: out = ic2.sum(dim=1) (inside SAME OpenMP team!) ----
    {
      int64_t b3 = 0, e3 = 0;
      balance211(M, (int64_t)nth, (int64_t)tid, b3, e3);
      for (int64_t m = b3; m < e3; ++m) {
        sum_stub(output + m * K, ic2 + m * topk * K, topk, K);
      }
    }
  }
}

template <typename scalar_t>
void dsv4_shared_expert_fp8_single_region_impl(
    scalar_t* __restrict__ output,
    scalar_t* __restrict__ ic0,
    scalar_t* __restrict__ ic1,
    scalar_t* __restrict__ B_tmp,
    float* __restrict__ C_tmp,
    const scalar_t* __restrict__ input,
    const at::Float8_e4m3fn* __restrict__ packed_w1,
    const at::Float8_e4m3fn* __restrict__ packed_w2,
    const float* __restrict__ w1s,
    const float* __restrict__ w2s,
    int64_t block_size_N,
    int64_t block_size_K,
    const scalar_t* __restrict__ fused_experts_out,
    float routed_scaling_factor,
    int64_t M,
    int64_t N,
    int64_t K,
    float clamp_limit) {
  constexpr int64_t BLOCK_M = block_size_m();
  constexpr int64_t BLOCK_N = block_size_n();
  const int64_t MB = div_up(M, BLOCK_M);
  const int64_t NB = div_up(2 * N, BLOCK_N);
  const int64_t scale_size_K1 = div_up(K, block_size_K);
  const int64_t blocks_n_per_group = block_size_N / BLOCK_N;
  const bool use_brgemm = can_use_brgemm<at::Float8_e4m3fn>(M);
  const bool apply_scaling_factor = fused_experts_out != nullptr;
  const int64_t B_tmp_size_per_thread = MAX_CACHE_BLOCK_SIZE * BLOCK_N * std::max(K, N);
  const int64_t OC = K;
  const int64_t IC = N;
  const int64_t MB2 = MB;
  const int64_t NB2 = div_up(K, BLOCK_N);
  const int64_t scale_size_K2 = div_up(N, block_size_K);

#if defined(_OPENMP)
#pragma omp parallel
#endif
  {
    const int tid = get_thread_num();
#if defined(_OPENMP)
    const int nth = omp_get_num_threads();
#else
    const int nth = 1;
#endif
    // Stage 1
    {
      int64_t mb0, mb1, nb0, nb1;
      dsv4_parallel_2d_bounds(MB, NB, nth, tid, mb0, mb1, nb0, nb1);
      loop_2d<at::Float8_e4m3fn>(mb0, mb1, nb0, nb1, BLOCK_N * K, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
        int64_t m_size = std::min(M - mb * BLOCK_M, BLOCK_M);
        int64_t n_size = std::min(2 * N - nb * BLOCK_N, BLOCK_N);
        bool do_unpack = (mb == mb0);
        tinygemm_kernel<scalar_t>(
            input + mb * BLOCK_M * K, packed_w1 + nb * BLOCK_N * K,
            ic0 + mb * BLOCK_M * 2 * N + nb * BLOCK_N,
            B_tmp + tid * B_tmp_size_per_thread + nb_offset * BLOCK_N * K,
            C_tmp + tid * 2 * BLOCK_M * BLOCK_N, nullptr,
            w1s + (nb / blocks_n_per_group) * scale_size_K1,
            m_size, n_size, K, K, n_size, 2 * N, use_brgemm, block_size_K, do_unpack);
      });
    }
#if defined(_OPENMP)
#pragma omp barrier
#endif
    // Stage 1.5
    {
      int64_t b15 = 0, e15 = 0;
      balance211(M, (int64_t)nth, (int64_t)tid, b15, e15);
      for (int64_t m = b15; m < e15; ++m) {
        if (clamp_limit > 0.0f) {
          dsv4_silu_clamp_mul(ic1 + m * N, ic0 + m * 2 * N, ic0 + m * 2 * N + N, N, clamp_limit);
        } else {
          silu_and_mul_stub(ic1 + m * N, ic0 + m * 2 * N, ic0 + m * 2 * N + N, N);
        }
      }
    }
#if defined(_OPENMP)
#pragma omp barrier
#endif
    // Stage 2
    {
      int64_t mb0, mb1, nb0, nb1;
      dsv4_parallel_2d_bounds(MB2, NB2, nth, tid, mb0, mb1, nb0, nb1);
      alignas(64) scalar_t C[BLOCK_M * BLOCK_K];
      loop_2d<at::Float8_e4m3fn>(mb0, mb1, nb0, nb1, BLOCK_N * IC, [&](int64_t mb, int64_t nb, int64_t nb_offset) {
        int64_t m_size = std::min(M - mb * BLOCK_M, BLOCK_M);
        int64_t n_size = std::min(OC - nb * BLOCK_N, BLOCK_N);
        bool do_unpack = (mb == mb0);
        tinygemm_kernel<scalar_t>(
            ic1 + mb * BLOCK_M * N, packed_w2 + nb * BLOCK_N * N, C,
            B_tmp + tid * B_tmp_size_per_thread + nb_offset * BLOCK_N * IC,
            C_tmp + tid * 2 * BLOCK_M * BLOCK_N, nullptr,
            w2s + (nb / blocks_n_per_group) * scale_size_K2,
            m_size, n_size, IC, IC, n_size, BLOCK_N, use_brgemm, block_size_K, do_unpack);
        scalar_t* __restrict__ out = output + mb * BLOCK_M * K + nb * BLOCK_N;
        const scalar_t* __restrict__ fused_out =
            apply_scaling_factor ? fused_experts_out + mb * BLOCK_M * K + nb * BLOCK_N : nullptr;
        for (int64_t m = 0; m < m_size; ++m) {
          const scalar_t* __restrict__ fused_out_row = apply_scaling_factor ? (fused_out + m * K) : nullptr;
          add_mul_stub(out + m * K, C + m * BLOCK_N, fused_out_row, routed_scaling_factor, n_size);
        }
      });
    }
    if (use_brgemm) {
      at::native::cpublas::brgemm_release();
    }
  }
}
