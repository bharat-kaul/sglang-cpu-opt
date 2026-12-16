// Adapted from SGLang gemm_fp8.cpp's block loop and CPUBlas BRGEMM interface.
// Unlike W8A16, scales are applied to FP32 block products, not BF16 operands.
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/native/CPUBlas.h>
#include <torch/library.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <tuple>

namespace {
constexpr int BM = 32;
constexpr int BN = 32;
constexpr int BK = 128;

void check_matrix(const at::Tensor& value, at::ScalarType dtype, const char* name) {
  TORCH_CHECK(value.device().is_cpu() && value.scalar_type() == dtype &&
                  value.dim() == 2 && value.is_contiguous(),
              name, ": expected contiguous CPU matrix with declared dtype");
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

std::tuple<at::Tensor, at::Tensor> quantize(const at::Tensor& input) {
  check_matrix(input, at::kBFloat16, "input");
  const int64_t m = input.size(0), k = input.size(1);
  TORCH_CHECK(k > 0 && k % BK == 0, "input K must be a positive multiple of128");
  auto output = at::empty({m, k}, input.options().dtype(at::kFloat8_e4m3fn));
  auto scales = at::empty({m, k / BK}, input.options().dtype(at::kFloat));
  const auto* x = input.const_data_ptr<at::BFloat16>();
  auto* q = output.data_ptr<at::Float8_e4m3fn>();
  auto* s = scales.data_ptr<float>();
  const int64_t n_groups = m * (k / BK);
  auto run_groups = [&](int64_t begin, int64_t end) {
    for (int64_t group = begin; group < end; ++group) {
      float amax = 1e-10f;
      for (int j = 0; j < BK; ++j) {
        const float value = static_cast<float>(x[group * BK + j]);
        TORCH_CHECK(std::isfinite(value), "Nonfinite activation");
        amax = std::max(amax, std::abs(value));
      }
      s[group] = amax * (1.f / 448.f);
      const float multiplier = 448.f / amax;
      for (int j = 0; j < BK; ++j) {
        const float scaled = static_cast<float>(x[group * BK + j]) * multiplier;
        q[group * BK + j] = at::Float8_e4m3fn(std::clamp(scaled, -448.f, 448.f));
      }
    }
  };
  if (n_groups <= 256) {
    run_groups(0, n_groups);
  } else {
    at::parallel_for(0, n_groups, 32, run_groups);
  }
  return {output, scales};
}

at::Tensor mm(
    const at::Tensor& input,
    const at::Tensor& packed_weight,
    const at::Tensor& input_scales,
    const at::Tensor& weight_scales,
    bool float_output) {
  check_matrix(input, at::kFloat8_e4m3fn, "quantized input");
  check_matrix(packed_weight, at::kFloat8_e4m3fn, "packed weight");
  check_matrix(input_scales, at::kFloat, "input scales");
  check_matrix(weight_scales, at::kFloat, "weight scales");
  const int64_t m = input.size(0), k = input.size(1), n = packed_weight.size(0);
  TORCH_CHECK(k > 0 && k % BK == 0 && n > 0 && n % BN == 0 &&
                  packed_weight.size(1) == k,
              "Expected matching K%128=0 and N%32=0 packed matrices");
  const int64_t groups = k / BK;
  TORCH_CHECK(input_scales.size(0) == m && input_scales.size(1) == groups &&
                  weight_scales.size(0) == (n + BK - 1) / BK &&
                  weight_scales.size(1) == groups,
              "Block128 scale shapes differ from operands");
  TORCH_CHECK(at::isfinite(input_scales).all().item<bool>() &&
                  input_scales.gt(0).all().item<bool>() &&
                  at::isfinite(weight_scales).all().item<bool>() &&
                  weight_scales.ge(0).all().item<bool>(),
              "Expected finite positive activation scales and nonnegative weight scales");
  auto output = at::empty({m, n}, input.options().dtype(float_output ? at::kFloat : at::kBFloat16));
  const auto* a = reinterpret_cast<const uint8_t*>(input.const_data_ptr<at::Float8_e4m3fn>());
  const auto* b = reinterpret_cast<const uint8_t*>(packed_weight.const_data_ptr<at::Float8_e4m3fn>());
  const float* sa = input_scales.const_data_ptr<float>();
  const float* sb = weight_scales.const_data_ptr<float>();
  const auto& table = fp8_table();
  const int64_t nt = n / BN, mt = (m + BM - 1) / BM;
  at::parallel_for(0, mt * nt, 1, [&](int64_t begin, int64_t end) {
    struct Release {
      ~Release() { at::native::cpublas::brgemm_release(); }
    } release;
    alignas(64) at::BFloat16 atile[BM * BK], btile[BK * BN];
    alignas(64) float partial[BM * BN], accum[BM * BN];
    for (int64_t tile = begin; tile < end; ++tile) {
      const int64_t row = (tile / nt) * BM, col = (tile % nt) * BN;
      const int rows = static_cast<int>(std::min<int64_t>(BM, m - row));
      std::fill_n(accum, rows * BN, 0.f);
      for (int64_t group = 0; group < groups; ++group) {
        for (int i = 0; i < rows; ++i) {
          for (int j = 0; j < BK; ++j) {
            const auto byte = a[(row + i) * k + group * BK + j];
            TORCH_CHECK((byte & 127) != 127, "Nonfinite quantized activation");
            atile[i * BK + j] = table[byte];
          }
        }
        // SGLang packed FP8: [N/32, K/2, 32, 2]. Convert one tile, never whole weights.
        const uint8_t* block = b + col * k + group * BK * BN;
        for (int j = 0; j < BK * BN; ++j) {
          TORCH_CHECK((block[j] & 127) != 127, "Nonfinite packed weight");
          btile[j] = table[block[j]];
        }
        at::native::cpublas::brgemm(rows, BN, BK, BK, BN, BN, false, atile, btile, partial);
        const float ws = sb[(col / BK) * groups + group];
        for (int i = 0; i < rows; ++i) {
          const float scale = sa[(row + i) * groups + group] * ws;
          for (int j = 0; j < BN; ++j) {
            const int index = i * BN + j;
            accum[index] = std::fma(partial[index], scale, accum[index]);
          }
        }
      }
      for (int i = 0; i < rows; ++i) {
        for (int j = 0; j < BN; ++j) {
          const float value = accum[i * BN + j];
          TORCH_CHECK(std::isfinite(value), "Nonfinite FP32 GEMM output");
          if (float_output) {
            output.data_ptr<float>()[(row + i) * n + col + j] = value;
          } else {
            const at::BFloat16 rounded(value);
            TORCH_CHECK(std::isfinite(static_cast<float>(rounded)), "BF16 GEMM output overflow");
            output.data_ptr<at::BFloat16>()[(row + i) * n + col + j] = rounded;
          }
        }
      }
    }
  });
  return output;
}
}  // namespace

TORCH_LIBRARY_FRAGMENT(glm5_reference, m) {
  m.def("quantize_fp8(Tensor input) -> (Tensor, Tensor)");
  m.def("fp8_mm(Tensor input, Tensor packed_weight, Tensor input_scales, Tensor weight_scales, bool float_output=False) -> Tensor");
  m.impl("quantize_fp8", c10::kCPU, &quantize);
  m.impl("fp8_mm", c10::kCPU, &mm);
}
