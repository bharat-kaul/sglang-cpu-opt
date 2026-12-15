// Retain the frozen W8A8 BRGEMM schedule; adapt SGLang's exact FP8 conversion.
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/native/CPUBlas.h>
#include <torch/library.h>
#include "cpu/vec.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace {
constexpr int BK = 128;

void check_matrix(const at::Tensor& tensor, at::ScalarType dtype, const char* name) {
  TORCH_CHECK(tensor.device().is_cpu() && tensor.scalar_type() == dtype &&
                  tensor.dim() == 2 && tensor.is_contiguous(),
              name, ": expected contiguous CPU matrix with declared dtype");
}

void check_scales(const at::Tensor& scales, bool positive) {
  const float* values = scales.const_data_ptr<float>();
  int64_t i = 0;
  for (; i + 16 <= scales.numel(); i += 16) {
    const __m512 x = _mm512_loadu_ps(values + i);
    const auto finite = _mm512_cmp_ps_mask(_mm512_abs_ps(x), _mm512_set1_ps(INFINITY), _CMP_LT_OQ);
    const auto sign = positive ? _mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_GT_OQ)
                               : _mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_GE_OQ);
    TORCH_CHECK((finite & sign) == 0xffff, "Invalid FP8 block scales");
  }
  for (; i < scales.numel(); ++i) {
    TORCH_CHECK(std::isfinite(values[i]) && (positive ? values[i] > 0.f : values[i] >= 0.f),
                "Invalid FP8 block scales");
  }
}

const std::array<at::BFloat16, 256>& fp8_table() {
  static const auto values = [] {
    std::array<at::BFloat16, 256> result;
    for (int i = 0; i < 256; ++i) {
      at::Float8_e4m3fn value;
      value.x = static_cast<uint8_t>(i);
      result[i] = at::BFloat16(static_cast<float>(value));
    }
    return result;
  }();
  return values;
}

template <bool VECTOR>
void decode(const uint8_t* source, at::BFloat16* destination, int count) {
  if constexpr (VECTOR) {
    for (int i = 0; i < count; i += 32) {
      const __m256i bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(source + i));
      const __m256i magnitude = _mm256_and_si256(bytes, _mm256_set1_epi8(127));
      TORCH_CHECK(_mm256_movemask_epi8(_mm256_cmpeq_epi8(magnitude, _mm256_set1_epi8(127))) == 0,
                  "Nonfinite FP8 operand");
      const __m512bh decoded = cvt_e4m3_bf16_intrinsic_with_denorm(bytes);
      _mm512_storeu_si512(destination + i, (__m512i)decoded);
    }
  } else {
    const auto& table = fp8_table();
    for (int i = 0; i < count; ++i) {
      TORCH_CHECK((source[i] & 127) != 127, "Nonfinite FP8 operand");
      destination[i] = table[source[i]];
    }
  }
}

template <bool VECTOR, int BM = 32, int BN = 32>
at::Tensor mm(const at::Tensor& input, const at::Tensor& packed_weight,
              const at::Tensor& input_scales, const at::Tensor& weight_scales, bool float_output) {
  check_matrix(input, at::kFloat8_e4m3fn, "input");
  check_matrix(packed_weight, at::kFloat8_e4m3fn, "weight");
  check_matrix(input_scales, at::kFloat, "input scales");
  check_matrix(weight_scales, at::kFloat, "weight scales");
  const int64_t m = input.size(0), k = input.size(1), n = packed_weight.size(0);
  TORCH_CHECK(m <= 64 && k > 0 && k % BK == 0 && n > 0 && n % BN == 0 &&
                  packed_weight.size(1) == k, "Expected M<=64,K%128=0,N%32=0");
  const int64_t groups = k / BK;
  TORCH_CHECK(input_scales.size(0) == m && input_scales.size(1) == groups &&
                  weight_scales.size(0) == (n + BK - 1) / BK && weight_scales.size(1) == groups,
              "Block128 scale shapes differ from operands");
  check_scales(input_scales, true);
  check_scales(weight_scales, false);
  auto output = at::empty({m, n}, input.options().dtype(float_output ? at::kFloat : at::kBFloat16));
  const auto* a = reinterpret_cast<const uint8_t*>(input.const_data_ptr<at::Float8_e4m3fn>());
  const auto* b = reinterpret_cast<const uint8_t*>(packed_weight.const_data_ptr<at::Float8_e4m3fn>());
  const float* sa = input_scales.const_data_ptr<float>();
  const float* sb = weight_scales.const_data_ptr<float>();
  float* yf = float_output ? output.data_ptr<float>() : nullptr;
  at::BFloat16* yb = float_output ? nullptr : output.data_ptr<at::BFloat16>();
  const int64_t nt = n / BN, mt = (m + BM - 1) / BM;
  at::parallel_for(0, mt * nt, 1, [&](int64_t begin, int64_t end) {
    struct Release {
      ~Release() { at::native::cpublas::brgemm_release(); }
    } release;
    alignas(64) at::BFloat16 atile[BM * BK], btile[BK * BN];
    alignas(64) float partial[BM * BN], accum[BM * BN];
    for (int64_t tile = begin; tile < end; ++tile) {
      const int64_t row = tile / nt * BM, col = tile % nt * BN;
      const int rows = static_cast<int>(std::min<int64_t>(BM, m - row));
      std::fill_n(accum, rows * BN, 0.f);
      for (int64_t group = 0; group < groups; ++group) {
        for (int i = 0; i < rows; ++i) {
          decode<VECTOR>(a + (row + i) * k + group * BK, atile + i * BK, BK);
        }
        if constexpr (BN == 32) {
          decode<VECTOR>(b + col * k + group * BK * BN, btile, BK * BN);
        } else {
          // Join native N32 panels directly into the wider tile's VNNI order.
          for (int pair = 0; pair < BK / 2; ++pair) {
            for (int sub = 0; sub < BN; sub += 32) {
              decode<VECTOR>(b + (col + sub) * k + group * BK * 32 + pair * 64,
                             btile + pair * BN * 2 + sub * 2, 64);
            }
          }
        }
        at::native::cpublas::brgemm(rows, BN, BK, BK, BN, BN, false, atile, btile, partial);
        const float ws = sb[col / BK * groups + group];
        for (int i = 0; i < rows; ++i) {
          const float scale = sa[(row + i) * groups + group] * ws;
          if constexpr (VECTOR) {
            for (int j = 0; j < BN; j += 16) {
              const int offset = i * BN + j;
              _mm512_store_ps(accum + offset, _mm512_fmadd_ps(
                  _mm512_load_ps(partial + offset), _mm512_set1_ps(scale), _mm512_load_ps(accum + offset)));
            }
          } else {
            for (int j = 0; j < BN; ++j) {
              const int offset = i * BN + j;
              accum[offset] = std::fma(partial[offset], scale, accum[offset]);
            }
          }
        }
      }
      for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < BN; ++j) {
          const float value = accum[i * BN + j];
          TORCH_CHECK(std::isfinite(value), "Nonfinite FP32 GEMM output");
          if (float_output) {
            yf[(row + i) * n + col + j] = value;
          } else {
            const at::BFloat16 rounded(value);
            TORCH_CHECK(std::isfinite(static_cast<float>(rounded)), "BF16 GEMM output overflow");
            yb[(row + i) * n + col + j] = rounded;
          }
        }
      }
    }
  });
  return output;
}

at::Tensor mm_block64(const at::Tensor& input, const at::Tensor& packed_weight,
                     const at::Tensor& input_scales, const at::Tensor& weight_scales, bool float_output) {
  if (packed_weight.dim() == 2 && packed_weight.size(0) % 64 == 0) {
    return mm<true, 64, 64>(input, packed_weight, input_scales, weight_scales, float_output);
  }
  return mm<true, 64, 32>(input, packed_weight, input_scales, weight_scales, float_output);
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(glm5_optimized, m) {
  m.def("fp8_mm_checked(Tensor input, Tensor weight, Tensor input_scales, Tensor weight_scales, bool float_output=False) -> Tensor");
  m.def("fp8_mm_vector(Tensor input, Tensor weight, Tensor input_scales, Tensor weight_scales, bool float_output=False) -> Tensor");
  m.def("fp8_mm_row64(Tensor input, Tensor weight, Tensor input_scales, Tensor weight_scales, bool float_output=False) -> Tensor");
  m.def("fp8_mm_block64(Tensor input, Tensor weight, Tensor input_scales, Tensor weight_scales, bool float_output=False) -> Tensor");
  m.impl("fp8_mm_checked", c10::kCPU, &mm<false>);
  m.impl("fp8_mm_vector", c10::kCPU, &mm<true>);
  m.impl("fp8_mm_row64", c10::kCPU, &mm<true, 64>);
  m.impl("fp8_mm_block64", c10::kCPU, &mm_block64);
}
