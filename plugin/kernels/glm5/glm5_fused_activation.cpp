// Adapt SGLang activation.cpp's row/channel traversal; reuse ATen's vector exp.
// Quantization preserves fp8_w8a8_reference.cpp's separate scale and multiplier.
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/cpu/vec/vec.h>
#include <ATen/cpu/vec/vec512/vec512_float8.h>
#include <torch/library.h>

#include <algorithm>
#include <cmath>
#include <immintrin.h>
#include <tuple>

namespace {
using Vec = at::vec::Vectorized<float>;
constexpr int GROUP = 128;

void check_input(const at::Tensor& input) {
  TORCH_CHECK(input.device().is_cpu() && input.scalar_type() == at::kBFloat16 &&
                  input.dim() == 2 && input.is_contiguous(),
              "Expected contiguous CPU BF16 gate/up matrix");
  TORCH_CHECK(input.size(0) <= 64 && input.size(1) > 0 && input.size(1) % (2 * GROUP) == 0,
              "Expected M<=64 and positive intermediate width divisible by128");
}

Vec load_bf16(const at::BFloat16* input) {
  const auto bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input));
  return Vec(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bits), 16)));
}

template <bool VECTOR>
void activation_block(const at::BFloat16* gate, const at::BFloat16* up, at::BFloat16* output) {
  const Vec one(1.f), maximum(10.f), minimum(-10.f);
  alignas(64) float values[16];
  for (int d = 0; d < GROUP; d += 16) {
    const Vec raw_g = load_bf16(gate + d), raw_u = load_bf16(up + d);
    const auto finite_g = _mm512_cmp_ps_mask(_mm512_abs_ps(raw_g), _mm512_set1_ps(INFINITY), _CMP_LT_OQ);
    const auto finite_u = _mm512_cmp_ps_mask(_mm512_abs_ps(raw_u), _mm512_set1_ps(INFINITY), _CMP_LT_OQ);
    TORCH_CHECK(finite_g == 0xffff && finite_u == 0xffff, "Nonfinite gate/up input");
    const Vec g = at::vec::minimum(raw_g, maximum);
    const Vec u = at::vec::maximum(at::vec::minimum(raw_u, maximum), minimum);
    const Vec activated = (g / (one + g.neg().exp())) * u;
    if constexpr (VECTOR) {
      // Integer rounding preserves BF16 subnormals; VCVTNEPS2BF16 flushes them.
      const __m512i bits = _mm512_castps_si512(activated);
      const __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
      const __m512i rounded = _mm512_add_epi32(bits, _mm512_add_epi32(lsb, _mm512_set1_epi32(0x7fff)));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(output + d),
                         _mm512_cvtepi32_epi16(_mm512_srli_epi32(rounded, 16)));
    } else {
      activated.store(values);
      for (int i = 0; i < 16; ++i) {
        output[d + i] = at::BFloat16(values[i]);
      }
    }
  }
}

template <typename Function>
void blocks(int64_t count, bool parallel, const Function& fn) {
  if (parallel) {
    at::parallel_for(0, count, 1, fn);
  } else {
    fn(0, count);
  }
}

template <bool VECTOR>
at::Tensor activation(const at::Tensor& input, bool parallel) {
  check_input(input);
  const int64_t m = input.size(0), width = input.size(1) / 2, groups = width / GROUP;
  auto output = at::empty({m, width}, input.options());
  const auto* x = input.const_data_ptr<at::BFloat16>();
  auto* y = output.data_ptr<at::BFloat16>();
  blocks(m * groups, parallel, [&](int64_t begin, int64_t end) {
    for (int64_t block = begin; block < end; ++block) {
      const int64_t row = block / groups, offset = block % groups * GROUP;
      activation_block<VECTOR>(x + row * 2 * width + offset, x + row * 2 * width + width + offset,
                       y + row * width + offset);
    }
  });
  return output;
}

template <bool VECTOR>
std::tuple<at::Tensor, at::Tensor> activation_quantize(const at::Tensor& input, bool parallel) {
  check_input(input);
  const int64_t m = input.size(0), width = input.size(1) / 2, groups = width / GROUP;
  auto output = at::empty({m, width}, input.options().dtype(at::kFloat8_e4m3fn));
  auto scales = at::empty({m, groups}, input.options().dtype(at::kFloat));
  const auto* x = input.const_data_ptr<at::BFloat16>();
  auto* y = output.data_ptr<at::Float8_e4m3fn>();
  auto* s = scales.data_ptr<float>();
  blocks(m * groups, parallel, [&](int64_t begin, int64_t end) {
    alignas(64) at::BFloat16 intermediate[GROUP];
    for (int64_t block = begin; block < end; ++block) {
      const int64_t row = block / groups, offset = block % groups * GROUP;
      activation_block<VECTOR>(x + row * 2 * width + offset, x + row * 2 * width + width + offset, intermediate);
      float amax = 1e-10f;
      if constexpr (VECTOR) {
        __m512 maximum = _mm512_set1_ps(amax);
        for (int i = 0; i < GROUP; i += 16) {
          maximum = _mm512_max_ps(maximum, _mm512_abs_ps(load_bf16(intermediate + i)));
        }
        amax = _mm512_reduce_max_ps(maximum);
      } else {
        for (int i = 0; i < GROUP; ++i) {
          amax = std::max(amax, std::abs(static_cast<float>(intermediate[i])));
        }
      }
      s[block] = amax * (1.f / 448.f);
      const float multiplier = 448.f / amax;
      if constexpr (VECTOR) {
        for (int i = 0; i < GROUP; i += 16) {
          const __m512 scaled = _mm512_mul_ps(load_bf16(intermediate + i), _mm512_set1_ps(multiplier));
          const __m512 clamped = _mm512_max_ps(_mm512_min_ps(scaled, _mm512_set1_ps(448.f)), _mm512_set1_ps(-448.f));
          const __m128i packed = at::vec::cvtfp32_fp8e4m3(clamped);
          _mm_storeu_si128(reinterpret_cast<__m128i*>(y + block * GROUP + i), packed);
        }
      } else {
        for (int i = 0; i < GROUP; ++i) {
          y[block * GROUP + i] = at::Float8_e4m3fn(
              std::clamp(static_cast<float>(intermediate[i]) * multiplier, -448.f, 448.f));
        }
      }
    }
  });
  return {output, scales};
}

std::tuple<at::Tensor, at::Tensor> activation_quantize_adaptive(const at::Tensor& input) {
  check_input(input);
  const int64_t elements = input.numel() / 2;
  if (elements < 8192) {
    return activation_quantize<false>(input, false);
  }
  return activation_quantize<true>(input, elements > 262144);
}
}  // namespace

TORCH_LIBRARY(glm5_optimized, m) {
  m.def("clamped_silu(Tensor input, bool parallel=False) -> Tensor");
  m.def("clamped_silu_quantize(Tensor input, bool parallel=False) -> (Tensor, Tensor)");
  m.def("clamped_silu_vector(Tensor input, bool parallel=False) -> Tensor");
  m.def("clamped_silu_quantize_vector(Tensor input, bool parallel=False) -> (Tensor, Tensor)");
  m.def("clamped_silu_quantize_adaptive(Tensor input) -> (Tensor, Tensor)");
  m.impl("clamped_silu", c10::kCPU, &activation<false>);
  m.impl("clamped_silu_quantize", c10::kCPU, &activation_quantize<false>);
  m.impl("clamped_silu_vector", c10::kCPU, &activation<true>);
  m.impl("clamped_silu_quantize_vector", c10::kCPU, &activation_quantize<true>);
  m.impl("clamped_silu_quantize_adaptive", c10::kCPU, &activation_quantize_adaptive);
}
