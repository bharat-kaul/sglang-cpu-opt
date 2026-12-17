// Native BF16 Intel AMX serving sparse attention (adapted from dsv4-tree-pilot's 2.15x
// standalone sparse_attn.cpp to serving's shared kv[K,512] + per-query mask[N,K] + sink[H]).
// Zero FP32 upcast of Q or KV; active-key-compacted per query; 4 AMX tile accumulators
// (_tile_dpbf16ps); AVX-512 Cephes exp; FP32 online-softmax & output accumulation.
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <immintrin.h>
#include <omp.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

namespace {
constexpr int D = 512, Heads = 32, Block = 64;

struct alignas(64) TileConfig {
  uint8_t palette = 1, start = 0, reserved[14] = {};
  uint16_t columns[16] = {};
  uint8_t rows[16] = {};
  TileConfig() {
    for (int i = 0; i < 8; ++i) {
      columns[i] = 64;
      rows[i] = 16;
    }
  }
};
static_assert(sizeof(TileConfig) == 64);

inline void transpose16(__m512i* r) {
  __m512i t[16], u[16], v[16];
  for (int i = 0; i < 16; i += 4) {
    t[i] = _mm512_unpacklo_epi32(r[i], r[i + 1]);
    t[i + 1] = _mm512_unpackhi_epi32(r[i], r[i + 1]);
    t[i + 2] = _mm512_unpacklo_epi32(r[i + 2], r[i + 3]);
    t[i + 3] = _mm512_unpackhi_epi32(r[i + 2], r[i + 3]);
    u[i] = _mm512_unpacklo_epi64(t[i], t[i + 2]);
    u[i + 1] = _mm512_unpackhi_epi64(t[i], t[i + 2]);
    u[i + 2] = _mm512_unpacklo_epi64(t[i + 1], t[i + 3]);
    u[i + 3] = _mm512_unpackhi_epi64(t[i + 1], t[i + 3]);
  }
  for (int i = 0; i < 16; i += 8)
    for (int j = 0; j < 4; ++j) {
      v[i + j] = _mm512_shuffle_i32x4(u[i + j], u[i + j + 4], 0x88);
      v[i + j + 4] = _mm512_shuffle_i32x4(u[i + j], u[i + j + 4], 0xdd);
    }
  for (int i = 0; i < 8; ++i) {
    r[i] = _mm512_shuffle_i32x4(v[i], v[i + 8], 0x88);
    r[i + 8] = _mm512_shuffle_i32x4(v[i], v[i + 8], 0xdd);
  }
}

inline __m512 exp_negative(__m512 x) {
  const __mmask16 live = _mm512_cmp_ps_mask(x, _mm512_set1_ps(-87.33654475f), _CMP_GE_OQ);
  x = _mm512_max_ps(x, _mm512_set1_ps(-87.33654475f));
  const __m512 n = _mm512_roundscale_ps(
      _mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)),
      _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m512 r = _mm512_fnmadd_ps(n, _mm512_set1_ps(0.693359375f), x);
  r = _mm512_fnmadd_ps(n, _mm512_set1_ps(-2.12194440e-4f), r);
  __m512 y = _mm512_set1_ps(1.9875691500E-4f);
  y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.3981999507E-3f));
  y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(8.3334519073E-3f));
  y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(4.1665795894E-2f));
  y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.6666665459E-1f));
  y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(5.0000001201E-1f));
  y = _mm512_fmadd_ps(y, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1)));
  const __m512i power = _mm512_slli_epi32(
      _mm512_add_epi32(_mm512_cvtps_epi32(n), _mm512_set1_epi32(127)), 23);
  return _mm512_maskz_mov_ps(live, _mm512_mul_ps(y, _mm512_castsi512_ps(power)));
}

inline void gemm32(const uint16_t* a, int lda, const uint16_t* b, int ldb,
                   float* c, int ldc, int k, bool add) {
  if (add) {
    _tile_loadd(0, c, ldc * 4);
    _tile_loadd(1, c + 16, ldc * 4);
    _tile_loadd(2, c + 16 * ldc, ldc * 4);
    _tile_loadd(3, c + 16 * ldc + 16, ldc * 4);
  } else {
    _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
  }
  for (int p = 0; p < k; p += 32) {
    _tile_loadd(4, a + p, lda * 2);
    _tile_loadd(5, a + 16 * lda + p, lda * 2);
    _tile_loadd(6, b + (p / 2) * ldb, ldb * 2);
    _tile_loadd(7, b + (p / 2) * ldb + 32, ldb * 2);
    _tile_dpbf16ps(0, 4, 6);
    _tile_dpbf16ps(1, 4, 7);
    _tile_dpbf16ps(2, 5, 6);
    _tile_dpbf16ps(3, 5, 7);
  }
  _tile_stored(0, c, ldc * 4);
  _tile_stored(1, c + 16, ldc * 4);
  _tile_stored(2, c + 16 * ldc, ldc * 4);
  _tile_stored(3, c + 16 * ldc + 16, ldc * 4);
}

struct alignas(64) Scratch {
  uint16_t gathered[Block * D], values[Block * D], query[D * Heads];
  uint16_t probability[Heads * Block];
  float scores[Block * Heads], accumulator[Heads * D];
  float maximum[Heads], denominator[Heads], correction[Heads];
};

inline void attend_group_f32out(
    const uint16_t* q, const uint16_t* kv, const int32_t* indices,
    const float* sink, float* out, int topk, float scale, Scratch& s) {
  if (topk <= 0) {
    std::fill_n(out, Heads * D, 0.f);
    return;
  }
  for (int d = 0; d < D; d += 32)
    for (int h = 0; h < Heads; h += 16) {
      __m512i rows[16];
      for (int i = 0; i < 16; ++i)
        rows[i] = _mm512_loadu_si512(q + (h + i) * D + d);
      transpose16(rows);
      for (int i = 0; i < 16; ++i)
        _mm512_store_si512(s.query + (d + 2 * i) * Heads + 2 * h, rows[i]);
    }
  std::fill_n(s.accumulator, Heads * D, 0.f);
  std::fill_n(s.maximum, Heads, -INFINITY);
  std::fill_n(s.denominator, Heads, 0.f);

  alignas(64) static constexpr uint16_t even_odd_lo[32] = {
      0, 32, 1, 33, 2, 34, 3, 35, 4, 36, 5, 37, 6, 38, 7, 39,
      8, 40, 9, 41, 10, 42, 11, 43, 12, 44, 13, 45, 14, 46, 15, 47};
  alignas(64) static constexpr uint16_t even_odd_hi[32] = {
      16, 48, 17, 49, 18, 50, 19, 51, 20, 52, 21, 53, 22, 54, 23, 55,
      24, 56, 25, 57, 26, 58, 27, 59, 28, 60, 29, 61, 30, 62, 31, 63};
  const __m512i lo = _mm512_load_si512(even_odd_lo);
  const __m512i hi = _mm512_load_si512(even_odd_hi);
  const __m512 neg_inf = _mm512_set1_ps(-INFINITY);
  const __m512 zero = _mm512_setzero_ps();
  alignas(64) static constexpr uint16_t zeros[D] = {};

  for (int start = 0; start < topk; start += Block) {
    bool valid[Block];
    const uint16_t* selected[Block];
    for (int j = 0; j < Block; ++j) {
      const int index = start + j < topk ? indices[start + j] : -1;
      valid[j] = index >= 0;
      selected[j] = valid[j] ? kv + int64_t(index) * D : zeros;
    }
    for (int j = 0; j < 8; ++j)
      for (int d = 0; d < D; d += 32)
        _mm_prefetch(reinterpret_cast<const char*>(selected[j] + d), _MM_HINT_T0);
    for (int j = 0; j < Block; j += 2) {
      if (j + 8 < Block)
        for (int d = 0; d < D; d += 32) {
          _mm_prefetch(reinterpret_cast<const char*>(selected[j + 8] + d), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(selected[j + 9] + d), _MM_HINT_T0);
        }
      for (int d = 0; d < D; d += 32) {
        const __m512i a = _mm512_loadu_si512(selected[j] + d);
        const __m512i b = _mm512_loadu_si512(selected[j + 1] + d);
        _mm512_store_si512(s.gathered + j * D + d, a);
        _mm512_store_si512(s.gathered + (j + 1) * D + d, b);
        _mm512_store_si512(s.values + j * D + d * 2, _mm512_permutex2var_epi16(a, lo, b));
        _mm512_store_si512(s.values + j * D + d * 2 + 32, _mm512_permutex2var_epi16(a, hi, b));
      }
    }
    gemm32(s.gathered, D, s.query, Heads * 2, s.scores, Heads, D, false);
    gemm32(s.gathered + 32 * D, D, s.query, Heads * 2, s.scores + 32 * Heads, Heads, D, false);

    for (int h = 0; h < Heads; h += 16) {
      const __m512 old = _mm512_load_ps(s.maximum + h);
      __m512 maximum = old;
      for (int j = 0; j < Block; ++j) {
        __m512 v = valid[j] ? _mm512_mul_ps(
            _mm512_load_ps(s.scores + j * Heads + h), _mm512_set1_ps(scale)) : neg_inf;
        _mm512_store_ps(s.scores + j * Heads + h, v);
        maximum = _mm512_max_ps(maximum, v);
      }
      const __mmask16 active = _mm512_cmp_ps_mask(maximum, neg_inf, _CMP_NEQ_OQ);
      const __m512 safe_max = _mm512_maskz_mov_ps(active, maximum);
      const __m512 correction = exp_negative(_mm512_sub_ps(old, safe_max));
      __m512 total = zero;
      for (int j = 0; j < Block; ++j) {
        __m512 p = exp_negative(_mm512_sub_ps(
            _mm512_load_ps(s.scores + j * Heads + h), safe_max));
        _mm512_store_ps(s.scores + j * Heads + h, p);
        total = _mm512_add_ps(total, p);
      }
      _mm512_store_ps(s.denominator + h, _mm512_add_ps(total,
          _mm512_mul_ps(_mm512_load_ps(s.denominator + h), correction)));
      _mm512_store_ps(s.maximum + h, maximum);
      _mm512_store_ps(s.correction + h, correction);
    }
    for (int h = 0; h < Heads; h += 16)
      for (int j = 0; j < Block; j += 16) {
        __m512i rows[16];
        for (int i = 0; i < 16; ++i)
          rows[i] = _mm512_load_si512(s.scores + (j + i) * Heads + h);
        transpose16(rows);
        for (int i = 0; i < 16; ++i)
          _mm256_store_si256(reinterpret_cast<__m256i*>(s.probability + (h + i) * Block + j),
                             (__m256i)_mm512_cvtneps_pbh(_mm512_castsi512_ps(rows[i])));
      }
    for (int h = 0; h < Heads; ++h) {
      const __m512 correction = _mm512_set1_ps(s.correction[h]);
      for (int d = 0; d < D; d += 16)
        _mm512_store_ps(s.accumulator + h * D + d,
            _mm512_mul_ps(_mm512_load_ps(s.accumulator + h * D + d), correction));
    }
    for (int d = 0; d < D; d += 32)
      gemm32(s.probability, Block, s.values + d * 2, D * 2,
             s.accumulator + d, D, Block, true);
  }
  for (int h = 0; h < Heads; ++h) {
    const float delta = sink[h] - s.maximum[h];
    const float correction = delta > 0 ? std::exp(-delta) : 1.f;
    const float denom = delta > 0 ? s.denominator[h] * correction + 1.f
                                  : s.denominator[h] + std::exp(delta);
    const __m512 inv = _mm512_set1_ps(correction / denom);
    for (int d = 0; d < D; d += 16)
      _mm512_storeu_ps(out + h * D + d,
          _mm512_mul_ps(_mm512_load_ps(s.accumulator + h * D + d), inv));
  }
}

bool ensure_amx_initialized() {
  static std::once_flag flag;
  static bool ok = false;
  std::call_once(flag, []() {
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("amx-bf16") || !__builtin_cpu_supports("amx-tile") ||
        !__builtin_cpu_supports("avx512bf16") || !__builtin_cpu_supports("avx512bw")) {
      ok = false;
      return;
    }
    ok = (syscall(SYS_arch_prctl, 0x1023, 18) == 0);
  });
  return ok;
}
}  // namespace

// q: [N, H, 512] bf16; kv: [K, 512] bf16; mask: [N, K] bool; sink: [H] fp32 -> out: [N, H, 512] fp32.
torch::Tensor sparse_attend_masked_bf16_amx(
    torch::Tensor q, torch::Tensor kv, torch::Tensor mask, torch::Tensor sink, double scale_) {
  TORCH_CHECK(ensure_amx_initialized(), "AMX BF16 not supported or arch_prctl denied");
  TORCH_CHECK(q.device().is_cpu() && kv.device().is_cpu() && mask.device().is_cpu() && sink.device().is_cpu(),
              "CPU tensors only");
  TORCH_CHECK(q.dim() == 3 && kv.dim() == 2 && mask.dim() == 2 && sink.dim() == 1, "bad dims");
  const int64_t N = q.size(0), H = q.size(1), head_dim = q.size(2), K = kv.size(0);
  TORCH_CHECK(head_dim == D && kv.size(1) == D, "AMX sparse_attend requires D==512");
  TORCH_CHECK(H >= Heads && (H % Heads) == 0, "AMX sparse_attend requires H divisible by 32");
  TORCH_CHECK(mask.size(0) == N && mask.size(1) == K && sink.size(0) == H, "shape mismatch");
  TORCH_CHECK(std::isfinite(scale_), "scale must be finite");

  auto out = torch::zeros({N, H, D}, torch::kFloat32);
  if (N == 0 || K == 0) return out;

  auto qb = (q.scalar_type() == torch::kBFloat16 && q.is_contiguous())
                ? q : q.to(torch::kBFloat16).contiguous();
  auto kvb = (kv.scalar_type() == torch::kBFloat16 && kv.is_contiguous())
                 ? kv : kv.to(torch::kBFloat16).contiguous();
  auto mc = (mask.scalar_type() == torch::kBool && mask.is_contiguous())
                ? mask : mask.to(torch::kBool).contiguous();
  auto sc = (sink.scalar_type() == torch::kFloat32 && sink.is_contiguous())
                ? sink : sink.to(torch::kFloat32).contiguous();

  const float scale = scale_ > 0 ? static_cast<float>(scale_) : static_cast<float>(1.0 / std::sqrt(double(D)));
  const uint16_t* qp = reinterpret_cast<const uint16_t*>(qb.data_ptr<at::BFloat16>());
  const uint16_t* kvp = reinterpret_cast<const uint16_t*>(kvb.data_ptr<at::BFloat16>());
  const bool* mp = mc.data_ptr<bool>();
  const float* sp = sc.data_ptr<float>();
  float* op = out.data_ptr<float>();

  // Compact active key indices per query once (shared across all H/32 head groups).
  std::vector<std::vector<int32_t>> active_rows((size_t)N);
  const int64_t groups = H / Heads;
  const int64_t total_tasks = N * groups;

  #pragma omp parallel
  {
    #pragma omp for schedule(static)
    for (int64_t n = 0; n < N; ++n) {
      const bool* mrow = mp + n * K;
      auto& vec = active_rows[(size_t)n];
      vec.reserve(256);
      for (int64_t kk = 0; kk < K; ++kk) {
        if (mrow[kk]) vec.push_back(static_cast<int32_t>(kk));
      }
    }
    Scratch scratch;
    TileConfig config;
    _tile_loadconfig(&config);
    #pragma omp for schedule(dynamic, 1)
    for (int64_t task = 0; task < total_tasks; ++task) {
      const int64_t n = task / groups;
      const int64_t h = (task % groups) * Heads;
      const auto& vec = active_rows[(size_t)n];
      attend_group_f32out(
          qp + (n * H + h) * D, kvp, vec.empty() ? nullptr : vec.data(),
          sp + h, op + (n * H + h) * D, static_cast<int>(vec.size()), scale, scratch);
    }
    _tile_release();
  }
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("sparse_attend_masked_bf16_amx", &sparse_attend_masked_bf16_amx,
        "Native BF16 Intel AMX masked sparse attention (zero FP32 Q/KV upcast)");
}
