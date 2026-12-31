// TP2 dual-socket CPU ops: lock-free /dev/shm all-reduce, parallel-across-experts MoE (inter=1024),
// and 32-head AVX-512 KDA decode + sigmoid-gated RMSNorm128.
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/native/CPUBlas.h>
#include <torch/library.h>
#include "cpu/vec.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <immintrin.h>
#include <omp.h>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>

namespace {
using at::Tensor;
using BF = at::BFloat16;
using Pair = std::tuple<Tensor, Tensor>;
constexpr int E = 288, K = 8, BM = 64, BN = 64, BK = 128;

// ── Fast ~1-ULP AVX-512 Cephes exp512_ps + BF16 load/store helpers ──
static inline __m512 exp512_ps(__m512 x) {
  const __m512 hi = _mm512_set1_ps(88.3762626647949f);
  const __m512 lo = _mm512_set1_ps(-88.3762626647949f);
  x = _mm512_max_ps(_mm512_min_ps(x, hi), lo);
  const __m512 log2ef = _mm512_set1_ps(1.44269504088896341f);
  const __m512 c1 = _mm512_set1_ps(0.693359375f);
  const __m512 c2 = _mm512_set1_ps(-2.12194440e-4f);
  __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, log2ef), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  __m512 z = _mm512_fnmadd_ps(fx, c1, x);
  z = _mm512_fnmadd_ps(fx, c2, z);
  __m512 p = _mm512_set1_ps(1.9875691500e-4f);
  p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(1.3981999507e-3f));
  p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(8.3334519073e-3f));
  p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(4.1665795894e-2f));
  p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(1.6666665459e-1f));
  p = _mm512_fmadd_ps(p, z, _mm512_set1_ps(5.0000001201e-1f));
  p = _mm512_fmadd_ps(p, _mm512_mul_ps(z, z), _mm512_add_ps(z, _mm512_set1_ps(1.0f)));
  __m512i emm0 = _mm512_add_epi32(_mm512_cvtps_epi32(fx), _mm512_set1_epi32(0x7f));
  return _mm512_mul_ps(p, _mm512_castsi512_ps(_mm512_slli_epi32(emm0, 23)));
}

static inline __m512 bf16_load16(const BF* p) {
  __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
  return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bv), 16));
}

static inline void bf16_store16(BF* p, __m512 v) {
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(p), (__m256i)_mm512_cvtneps_pbh(v));
}

// ── Lock-free N-rank (1..8) POSIX /dev/shm all-reduce & all-gather ──
constexpr int MAX_TP = 8;
struct ShmHeader {
  alignas(64) std::atomic<uint64_t> ready[MAX_TP];
  alignas(64) std::atomic<uint64_t> done[MAX_TP];
  alignas(64) float buf[MAX_TP][1 << 20];  // 4 MiB per rank (32 MiB total)
};

static ShmHeader* g_shm = nullptr;
static int g_rank = -1;
static int g_world = 1;
static uint64_t g_seq = 0;

void shm_init_world(const std::string& path, int64_t rank, int64_t world_size) {
  TORCH_CHECK(world_size >= 1 && world_size <= MAX_TP, "Invalid world_size: ", world_size);
  TORCH_CHECK(rank >= 0 && rank < world_size, "Invalid rank ", rank, " for world_size ", world_size);
  int fd = open(path.c_str(), O_RDWR | O_CREAT, 0600);
  TORCH_CHECK(fd >= 0, "Failed to open shm file: ", path);
  TORCH_CHECK(ftruncate(fd, sizeof(ShmHeader)) == 0, "ftruncate failed");
  void* ptr = mmap(nullptr, sizeof(ShmHeader), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  TORCH_CHECK(ptr != MAP_FAILED, "mmap failed");
  g_shm = reinterpret_cast<ShmHeader*>(ptr);
  g_rank = static_cast<int>(rank);
  g_world = static_cast<int>(world_size);
  g_seq = 0;
}

void shm_init(const std::string& path, int64_t rank) {
  shm_init_world(path, rank, 2);
}

void shm_allreduce_fp32_inplace(float* data, int64_t n) {
  if (g_shm == nullptr || g_world <= 1) return;
  TORCH_CHECK(n <= (1 << 20), "Invalid shm allreduce size");
  const int me = g_rank, W = g_world;
  const uint64_t seq = ++g_seq;
  std::memcpy(g_shm->buf[me], data, n * sizeof(float));
  g_shm->ready[me].store(seq, std::memory_order_release);
  for (int r = 0; r < W; ++r) {
    if (r == me) continue;
    while (g_shm->ready[r].load(std::memory_order_acquire) < seq) {
      _mm_pause();
    }
  }
  std::memcpy(data, g_shm->buf[0], n * sizeof(float));
  for (int r = 1; r < W; ++r) {
    const float* other = g_shm->buf[r];
    int64_t i = 0;
    for (; i + 16 <= n; i += 16) {
      _mm512_storeu_ps(data + i, _mm512_add_ps(_mm512_loadu_ps(data + i), _mm512_loadu_ps(other + i)));
    }
    for (; i < n; ++i) data[i] += other[i];
  }
  g_shm->done[me].store(seq, std::memory_order_release);
  for (int r = 0; r < W; ++r) {
    if (r == me) continue;
    while (g_shm->done[r].load(std::memory_order_acquire) < seq) {
      _mm_pause();
    }
  }
}

Tensor shm_allreduce_bf16(const Tensor& x) {
  TORCH_CHECK(x.is_contiguous() && x.scalar_type() == at::kBFloat16);
  if (g_shm == nullptr || g_world <= 1) return x;
  const int64_t n = x.numel();
  TORCH_CHECK(n <= (1 << 20), "Invalid shm bf16 allreduce size");
  const int me = g_rank, W = g_world;
  const uint64_t seq = ++g_seq;
  const BF* src = x.const_data_ptr<BF>();
  float* my_buf = g_shm->buf[me];
  for (int64_t i = 0; i < n; ++i) my_buf[i] = static_cast<float>(src[i]);
  g_shm->ready[me].store(seq, std::memory_order_release);
  for (int r = 0; r < W; ++r) {
    if (r == me) continue;
    while (g_shm->ready[r].load(std::memory_order_acquire) < seq) {
      _mm_pause();
    }
  }
  auto out = at::empty_like(x);
  BF* dst = out.data_ptr<BF>();
  for (int64_t i = 0; i < n; ++i) {
    float s = g_shm->buf[0][i];
    for (int r = 1; r < W; ++r) s += g_shm->buf[r][i];
    dst[i] = BF(s);
  }
  g_shm->done[me].store(seq, std::memory_order_release);
  for (int r = 0; r < W; ++r) {
    if (r == me) continue;
    while (g_shm->done[r].load(std::memory_order_acquire) < seq) {
      _mm_pause();
    }
  }
  return out;
}

Tensor shm_allgather_fp32(const Tensor& x) {
  TORCH_CHECK(x.is_contiguous() && x.scalar_type() == at::kFloat && x.dim() == 2);
  if (g_shm == nullptr || g_world <= 1) return x;
  const int64_t m = x.size(0), d = x.size(1);
  TORCH_CHECK(d <= (1 << 20), "Row width exceeds shm buffer");
  const int me = g_rank, W = g_world;
  const int64_t max_rows = std::max<int64_t>(1, (1 << 20) / std::max<int64_t>(1, d));
  auto out = at::empty({m, W * d}, x.options());
  const float* src = x.const_data_ptr<float>();
  float* dst = out.data_ptr<float>();
  for (int64_t r0 = 0; r0 < m; r0 += max_rows) {
    const int64_t rc = std::min<int64_t>(max_rows, m - r0);
    const int64_t n = rc * d;
    const uint64_t seq = ++g_seq;
    std::memcpy(g_shm->buf[me], src + r0 * d, n * sizeof(float));
    g_shm->ready[me].store(seq, std::memory_order_release);
    for (int r = 0; r < W; ++r) {
      if (r == me) continue;
      while (g_shm->ready[r].load(std::memory_order_acquire) < seq) {
        _mm_pause();
      }
    }
    for (int64_t row = 0; row < rc; ++row) {
      for (int r = 0; r < W; ++r) {
        std::memcpy(dst + ((r0 + row) * W + r) * d, g_shm->buf[r] + row * d, d * sizeof(float));
      }
    }
    g_shm->done[me].store(seq, std::memory_order_release);
    for (int r = 0; r < W; ++r) {
      if (r == me) continue;
      while (g_shm->done[r].load(std::memory_order_acquire) < seq) {
        _mm_pause();
      }
    }
  }
  return out;
}

inline void decode_vec(const uint8_t* source, BF* destination, int count) {
  for (int i = 0; i < count; i += 32) {
    const __m256i bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(source + i));
    const __m256i magnitude = _mm256_and_si256(bytes, _mm256_set1_epi8(127));
    TORCH_CHECK(_mm256_movemask_epi8(_mm256_cmpeq_epi8(magnitude, _mm256_set1_epi8(127))) == 0,
                "Nonfinite FP8 operand");
    const __m512bh decoded = cvt_e4m3_bf16_intrinsic_with_denorm(bytes);
    _mm512_storeu_si512(destination + i, (__m512i)decoded);
  }
}

Pair route(const Tensor& x, const Tensor& router, const Tensor& bias) {
  auto logits = at::linear(x.to(at::kFloat), router);
  auto scores = logits.sigmoid();
  auto ids = std::get<1>((scores + bias).topk(K, -1, true, false));
  auto selected = scores.gather(1, ids);
  return {selected / (selected.sum(-1, true) + 1e-20), ids.to(at::kInt)};
}

Pair quant(const Tensor& x) {
  static const auto op = c10::Dispatcher::singleton()
      .findSchemaOrThrow("glm5_reference::quantize_fp8", "").typed<Pair(const Tensor&)>();
  return op.call(x);
}

Pair act_quant(const Tensor& x) {
  static const auto op = c10::Dispatcher::singleton()
      .findSchemaOrThrow("glm5_optimized::clamped_silu_quantize_adaptive", "")
      .typed<Pair(const Tensor&)>();
  return op.call(x);
}

struct Task {
  int64_t row_off, m, mt;
  const uint8_t* w13;
  const float* s13;
  const uint8_t* w2;
  const float* s2;
  bool is_shared;
};


inline void dpbf16_tile_small_m(int rows, const BF* atile, const BF* btile, float* partial) {
  // rows in [1..4], BN=64 (4 ZMMs), BK=128 (64 VNNI-2 pairs)
  __m512 c[4][4];
  for (int i = 0; i < rows; ++i)
    for (int b = 0; b < 4; ++b)
      c[i][b] = _mm512_setzero_ps();
  for (int pair = 0; pair < BK / 2; ++pair) {
    const BF* bp = btile + pair * (BN * 2);
    const __m512bh b0 = (__m512bh)_mm512_load_si512(reinterpret_cast<const void*>(bp + 0));
    const __m512bh b1 = (__m512bh)_mm512_load_si512(reinterpret_cast<const void*>(bp + 32));
    const __m512bh b2 = (__m512bh)_mm512_load_si512(reinterpret_cast<const void*>(bp + 64));
    const __m512bh b3 = (__m512bh)_mm512_load_si512(reinterpret_cast<const void*>(bp + 96));
    for (int i = 0; i < rows; ++i) {
      int32_t apair;
      std::memcpy(&apair, atile + i * BK + pair * 2, sizeof(int32_t));
      const __m512bh va = (__m512bh)_mm512_set1_epi32(apair);
      c[i][0] = _mm512_dpbf16_ps(c[i][0], va, b0);
      c[i][1] = _mm512_dpbf16_ps(c[i][1], va, b1);
      c[i][2] = _mm512_dpbf16_ps(c[i][2], va, b2);
      c[i][3] = _mm512_dpbf16_ps(c[i][3], va, b3);
    }
  }
  for (int i = 0; i < rows; ++i) {
    _mm512_store_ps(partial + i * BN + 0,  c[i][0]);
    _mm512_store_ps(partial + i * BN + 16, c[i][1]);
    _mm512_store_ps(partial + i * BN + 32, c[i][2]);
    _mm512_store_ps(partial + i * BN + 48, c[i][3]);
  }
}

inline int select_moe_threads(int64_t m) {
  static const int adaptive = []() {
    const char* v = std::getenv("GLM_MOE_ADAPTIVE");
    return (v && v[0] == '1') ? 1 : 0;
  }();
  const int base = omp_get_max_threads();
  if (!adaptive) return base;
  if (m <= 2) return base;
  if (m <= 8) return std::max(base, 24);
  return std::max(base, 32);
}

// ── Parallel-across-experts TP2 MoE (each rank owns inter=1024 slice of every expert) ──
Tensor moe_parexp_tp2(const Tensor& x, const Tensor& router, const Tensor& bias,
                      const Tensor& w13, const Tensor& s13, const Tensor& w2, const Tensor& s2,
                      const Tensor& sw13, const Tensor& ss13, const Tensor& sw2, const Tensor& ss2) {
  const int64_t m = x.size(0), h = x.size(1), inter = w2.size(2);
  const int64_t n13 = 2 * inter;
  TORCH_CHECK(h % 128 == 0 && inter % 128 == 0);
  if (!m) return at::empty_like(x);

  auto [weights, ids] = route(x, router, bias);
  auto [q, scales] = quant(x);

  std::array<int64_t, E + 1> offsets{};
  const auto* id = ids.const_data_ptr<int32_t>();
  const int64_t n_routed = ids.numel();
  for (int64_t n = 0; n < n_routed; ++n) ++offsets[id[n] + 1];
  for (int e = 0; e < E; ++e) offsets[e + 1] += offsets[e];
  auto cursors = offsets;

  const int64_t total_rows = n_routed + m;
  const int64_t groups_h = h / BK, groups_i = inter / BK;

  std::vector<int64_t> slot_for_row(n_routed);
  std::vector<float> scale_for_row(total_rows);
  auto all_q = at::empty({total_rows, h}, q.options());
  auto all_s = at::empty({total_rows, groups_h}, scales.options());

  const auto* q_src = reinterpret_cast<const uint8_t*>(q.const_data_ptr<at::Float8_e4m3fn>());
  const float* s_src = scales.const_data_ptr<float>();
  const float* w_flat = weights.const_data_ptr<float>();
  auto* q_dst = reinterpret_cast<uint8_t*>(all_q.data_ptr<at::Float8_e4m3fn>());
  float* s_dst = all_s.data_ptr<float>();

  for (int64_t n = 0; n < n_routed; ++n) {
    const int64_t dst = cursors[id[n]]++;
    const int64_t tok = n / K;
    slot_for_row[dst] = n;
    scale_for_row[dst] = w_flat[n];
    std::memcpy(q_dst + dst * h, q_src + tok * h, h);
    std::memcpy(s_dst + dst * groups_h, s_src + tok * groups_h, groups_h * sizeof(float));
  }
  std::memcpy(q_dst + n_routed * h, q_src, m * h);
  std::memcpy(s_dst + n_routed * groups_h, s_src, m * groups_h * sizeof(float));
  const float inv_scale = static_cast<float>(1.0 / 2.5);
  for (int64_t r = 0; r < m; ++r) scale_for_row[n_routed + r] = inv_scale;

  const auto* w13_base = reinterpret_cast<const uint8_t*>(w13.const_data_ptr<at::Float8_e4m3fn>());
  const float* s13_base = s13.const_data_ptr<float>();
  const auto* w2_base = reinterpret_cast<const uint8_t*>(w2.const_data_ptr<at::Float8_e4m3fn>());
  const float* s2_base = s2.const_data_ptr<float>();
  const int64_t w13_stride = n13 * h, s13_stride = (n13 / 128) * groups_h;
  const int64_t w2_stride = h * inter, s2_stride = (h / 128) * groups_i;

  std::vector<Task> tasks;
  tasks.reserve(std::min<int64_t>(n_routed, E) + 1);
  for (int e = 0; e < E; ++e) {
    const int64_t lo = offsets[e], hi = offsets[e + 1];
    if (hi == lo) continue;
    const int64_t em = hi - lo;
    tasks.push_back(Task{lo, em, (em + BM - 1) / BM,
                         w13_base + e * w13_stride, s13_base + e * s13_stride,
                         w2_base + e * w2_stride, s2_base + e * s2_stride, false});
  }
  tasks.push_back(Task{n_routed, m, (m + BM - 1) / BM,
                       reinterpret_cast<const uint8_t*>(sw13.const_data_ptr<at::Float8_e4m3fn>()),
                       ss13.const_data_ptr<float>(),
                       reinterpret_cast<const uint8_t*>(sw2.const_data_ptr<at::Float8_e4m3fn>()),
                       ss2.const_data_ptr<float>(), true});

  const int64_t nt13 = n13 / BN, nt2 = h / BN;
  struct WorkItem { int32_t task_idx, m_tile, n_tile; };
  std::vector<WorkItem> work13, work2;
  work13.reserve(tasks.size() * nt13);
  work2.reserve(tasks.size() * nt2);
  for (int32_t ti = 0; ti < static_cast<int32_t>(tasks.size()); ++ti) {
    for (int32_t mt = 0; mt < static_cast<int32_t>(tasks[ti].mt); ++mt) {
      for (int32_t nt = 0; nt < static_cast<int32_t>(nt13); ++nt) work13.push_back({ti, mt, nt});
      for (int32_t nt = 0; nt < static_cast<int32_t>(nt2); ++nt) work2.push_back({ti, mt, nt});
    }
  }

  const int moe_nt = select_moe_threads(m);
  auto gate_up = at::empty({total_rows, n13}, x.options());
  BF* gu_ptr = gate_up.data_ptr<BF>();
  const int64_t n_w13 = static_cast<int64_t>(work13.size());
  #pragma omp parallel num_threads(moe_nt)
  {
    bool used_amx = false;
    alignas(64) BF atile[BM * BK], btile[BK * BN];
    alignas(64) float partial[BM * BN], accum[BM * BN];
    #pragma omp for schedule(static)
    for (int64_t idx = 0; idx < n_w13; ++idx) {
      const auto& wi = work13[idx];
      const auto& tk = tasks[wi.task_idx];
      const int64_t row_local = wi.m_tile * BM, col = wi.n_tile * BN;
      const int rows = static_cast<int>(std::min<int64_t>(BM, tk.m - row_local));
      const uint8_t* a = q_dst + (tk.row_off + row_local) * h;
      const float* sa = s_dst + (tk.row_off + row_local) * groups_h;
      std::fill_n(accum, rows * BN, 0.f);
      for (int64_t g = 0; g < groups_h; ++g) {
        for (int i = 0; i < rows; ++i) decode_vec(a + i * h + g * BK, atile + i * BK, BK);
        for (int pair = 0; pair < BK / 2; ++pair)
          for (int sub = 0; sub < BN; sub += 32)
            decode_vec(tk.w13 + (col + sub) * h + g * BK * 32 + pair * 64, btile + pair * BN * 2 + sub * 2, 64);
        if (rows <= 4) {
          dpbf16_tile_small_m(rows, atile, btile, partial);
        } else {
          used_amx = true;
          at::native::cpublas::brgemm(rows, BN, BK, BK, BN, BN, false, atile, btile, partial);
        }
        const float ws = tk.s13[(col / BK) * groups_h + g];
        for (int i = 0; i < rows; ++i) {
          const __m512 vsc = _mm512_set1_ps(sa[i * groups_h + g] * ws);
          for (int j = 0; j < BN; j += 16) {
            const int off = i * BN + j;
            _mm512_store_ps(accum + off, _mm512_fmadd_ps(_mm512_load_ps(partial + off), vsc, _mm512_load_ps(accum + off)));
          }
        }
      }
      for (int i = 0; i < rows; ++i) {
        BF* dst_row = gu_ptr + (tk.row_off + row_local + i) * n13 + col;
        for (int j = 0; j < BN; ++j) dst_row[j] = BF(accum[i * BN + j]);
      }
    }
    if (used_amx) at::native::cpublas::brgemm_release();
  }

  auto all_aq = at::empty({total_rows, inter}, q.options());
  auto all_as = at::empty({total_rows, groups_i}, scales.options());
  for (int64_t r0 = 0; r0 < total_rows; r0 += 64) {
    const int64_t r1 = std::min<int64_t>(r0 + 64, total_rows);
    auto [aq, as] = act_quant(gate_up.slice(0, r0, r1));
    all_aq.slice(0, r0, r1).copy_(aq);
    all_as.slice(0, r0, r1).copy_(as);
  }
  const auto* aq_ptr = reinterpret_cast<const uint8_t*>(all_aq.const_data_ptr<at::Float8_e4m3fn>());
  const float* as_ptr = all_as.const_data_ptr<float>();

  auto parts_f = at::empty({n_routed, h}, scales.options());
  auto shared_f = at::empty({m, h}, scales.options());
  float* parts_ptr = parts_f.data_ptr<float>();
  float* shared_ptr = shared_f.data_ptr<float>();

  const int64_t n_w2 = static_cast<int64_t>(work2.size());
  #pragma omp parallel num_threads(moe_nt)
  {
    bool used_amx = false;
    alignas(64) BF atile[BM * BK], btile[BK * BN];
    alignas(64) float partial[BM * BN], accum[BM * BN];
    #pragma omp for schedule(static)
    for (int64_t idx = 0; idx < n_w2; ++idx) {
      const auto& wi = work2[idx];
      const auto& tk = tasks[wi.task_idx];
      const int64_t row_local = wi.m_tile * BM, col = wi.n_tile * BN;
      const int rows = static_cast<int>(std::min<int64_t>(BM, tk.m - row_local));
      const uint8_t* a = aq_ptr + (tk.row_off + row_local) * inter;
      const float* sa = as_ptr + (tk.row_off + row_local) * groups_i;
      std::fill_n(accum, rows * BN, 0.f);
      for (int64_t g = 0; g < groups_i; ++g) {
        for (int i = 0; i < rows; ++i) decode_vec(a + i * inter + g * BK, atile + i * BK, BK);
        for (int pair = 0; pair < BK / 2; ++pair)
          for (int sub = 0; sub < BN; sub += 32)
            decode_vec(tk.w2 + (col + sub) * inter + g * BK * 32 + pair * 64, btile + pair * BN * 2 + sub * 2, 64);
        if (rows <= 4) {
          dpbf16_tile_small_m(rows, atile, btile, partial);
        } else {
          used_amx = true;
          at::native::cpublas::brgemm(rows, BN, BK, BK, BN, BN, false, atile, btile, partial);
        }
        const float ws = tk.s2[(col / BK) * groups_i + g];
        for (int i = 0; i < rows; ++i) {
          const __m512 vsc = _mm512_set1_ps(sa[i * groups_i + g] * ws);
          for (int j = 0; j < BN; j += 16) {
            const int off = i * BN + j;
            _mm512_store_ps(accum + off, _mm512_fmadd_ps(_mm512_load_ps(partial + off), vsc, _mm512_load_ps(accum + off)));
          }
        }
      }
      for (int i = 0; i < rows; ++i) {
        const int64_t global_r = tk.row_off + row_local + i;
        float* dst_row = tk.is_shared
            ? (shared_ptr + (row_local + i) * h + col)
            : (parts_ptr + slot_for_row[global_r] * h + col);
        const float rw = scale_for_row[global_r];
        for (int j = 0; j < BN; ++j) dst_row[j] = accum[i * BN + j] * rw;
      }
    }
    if (used_amx) at::native::cpublas::brgemm_release();
  }

  auto local_sum = at::empty({m, h}, scales.options());
  float* ls_ptr = local_sum.data_ptr<float>();
  #pragma omp parallel for if(m * h >= 65536)
  for (int64_t r = 0; r < m; ++r) {
    #pragma omp simd
    for (int64_t j = 0; j < h; ++j) {
      float sum = shared_ptr[r * h + j];
      for (int k = 0; k < K; ++k) sum += parts_ptr[(r * K + k) * h + j];
      ls_ptr[r * h + j] = sum;
    }
  }
  shm_allreduce_fp32_inplace(ls_ptr, m * h);

  auto out = at::empty_like(x);
  BF* y = out.data_ptr<BF>();
  for (int64_t i = 0; i < m * h; ++i) y[i] = BF(ls_ptr[i] * 2.5f);
  return out;
}

// ── Parametrized H-head AVX-512 KDA decode (supports H=32 for TP2) ──
Tensor kda_decode_tp(const Tensor& mixed_qkv, const Tensor& a, const Tensor& b,
                     const Tensor& conv_w, const Tensor& a_log, const Tensor& dt_bias,
                     Tensor conv_state, Tensor temporal_state, const Tensor& slots) {
  const int64_t rows = slots.numel();
  const int64_t H = a_log.numel();
  constexpr int D = 128;
  const int64_t C = 3 * H * D;
  auto out = at::zeros({1, rows, H, D}, mixed_qkv.options());

  const auto* sl = slots.const_data_ptr<int64_t>();
  const BF* mq = mixed_qkv.const_data_ptr<BF>();
  const BF* ap = a.const_data_ptr<BF>();
  const BF* bp = b.const_data_ptr<BF>();
  const float* cw = conv_w.const_data_ptr<float>();
  const float* al = a_log.const_data_ptr<float>();
  const float* db = dt_bias.const_data_ptr<float>();
  BF* cs = conv_state.data_ptr<BF>();
  float* ts = temporal_state.data_ptr<float>();
  BF* yp = out.data_ptr<BF>();

  std::vector<int64_t> active_rows;
  for (int64_t r = 0; r < rows; ++r) if (sl[r] >= 0) active_rows.push_back(r);
  const int64_t na = static_cast<int64_t>(active_rows.size());
  const int64_t total_heads = na * H;
  const int max_t = omp_get_max_threads();
  const int nt = (na <= 1) ? std::min<int>(8, max_t)
                           : static_cast<int>(std::min<int64_t>(total_heads, max_t));

  #pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t job = 0; job < total_heads; ++job) {
    const int64_t ai = job / H, h = job % H;
    const int64_t r = active_rows[ai];
    const int64_t slot = sl[r];

    alignas(64) float qv[D], kv[D], vv[D];
    const int64_t q_base = h * D, k_base = (H + h) * D, v_base = (2 * H + h) * D;
    const BF* mq_r = mq + r * C;
    BF* cs_s = cs + slot * C * 3;

    auto conv_silu = [&](int64_t base, float* dst) {
      alignas(64) float cv_buf[D];
      for (int d = 0; d < D; ++d) {
        const int64_t c = base + d;
        BF* st = cs_s + c * 3;
        const float w0 = cw[c * 4 + 0], w1 = cw[c * 4 + 1], w2 = cw[c * 4 + 2], w3 = cw[c * 4 + 3];
        const BF x0 = st[0], x1 = st[1], x2 = st[2], x3 = mq_r[c];
        cv_buf[d] = float(x0) * w0 + float(x1) * w1 + float(x2) * w2 + float(x3) * w3;
        st[0] = x1; st[1] = x2; st[2] = x3;
      }
      const __m512 v1 = _mm512_set1_ps(1.0f);
      const __m512 vneg = _mm512_set1_ps(-0.0f);
      for (int d = 0; d < D; d += 16) {
        __m512 cv = _mm512_load_ps(cv_buf + d);
        __m512 sv = _mm512_div_ps(cv, _mm512_add_ps(v1, exp512_ps(_mm512_xor_ps(cv, vneg))));
        // Round through BF16 to preserve exact contract
        __m256i bv = (__m256i)_mm512_cvtneps_pbh(sv);
        __m512 fv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bv), 16));
        _mm512_store_ps(dst + d, fv);
      }
    };
    conv_silu(q_base, qv);
    conv_silu(k_base, kv);
    conv_silu(v_base, vv);

    __m512 vqn = _mm512_setzero_ps(), vkn = _mm512_setzero_ps();
    for (int d = 0; d < D; d += 16) {
      __m512 q0 = _mm512_load_ps(qv + d), k0 = _mm512_load_ps(kv + d);
      vqn = _mm512_fmadd_ps(q0, q0, vqn);
      vkn = _mm512_fmadd_ps(k0, k0, vkn);
    }
    const __m512 vqs = _mm512_set1_ps((1.0f / std::sqrt(_mm512_reduce_add_ps(vqn) + 1e-6f)) * (1.0f / std::sqrt(128.0f)));
    const __m512 vks = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(vkn) + 1e-6f));
    __m512 qreg[8], kreg[8], greg[8];
    const __m512 val = _mm512_set1_ps(std::exp(al[h]));
    const __m512 vm5 = _mm512_set1_ps(-5.0f), v1 = _mm512_set1_ps(1.0f), vneg = _mm512_set1_ps(-0.0f);
    const BF* ar = ap + r * (H * D) + h * D;
    const float* dbr = db + h * D;
    for (int idx = 0; idx < 8; ++idx) {
      const int d = idx * 16;
      qreg[idx] = _mm512_mul_ps(_mm512_load_ps(qv + d), vqs);
      kreg[idx] = _mm512_mul_ps(_mm512_load_ps(kv + d), vks);
      __m512 rg = _mm512_add_ps(bf16_load16(ar + d), _mm512_loadu_ps(dbr + d));
      __m512 g = _mm512_div_ps(vm5, _mm512_add_ps(v1, exp512_ps(_mm512_xor_ps(_mm512_mul_ps(val, rg), vneg))));
      greg[idx] = exp512_ps(g);
    }
    const float beta = 1.0f / (1.0f + std::exp(-float(bp[r * H + h])));

    float* S = ts + (slot * H + h) * (D * D);
    BF* yh = yp + (r * H + h) * D;

    // Single-pass 8-ZMM register-resident state update (1 load + 1 store per element)
    for (int row = 0; row < D; ++row) {
      float* sr = S + row * D;
      __m512 s0 = _mm512_mul_ps(_mm512_loadu_ps(sr + 0), greg[0]);
      __m512 s1 = _mm512_mul_ps(_mm512_loadu_ps(sr + 16), greg[1]);
      __m512 s2 = _mm512_mul_ps(_mm512_loadu_ps(sr + 32), greg[2]);
      __m512 s3 = _mm512_mul_ps(_mm512_loadu_ps(sr + 48), greg[3]);
      __m512 s4 = _mm512_mul_ps(_mm512_loadu_ps(sr + 64), greg[4]);
      __m512 s5 = _mm512_mul_ps(_mm512_loadu_ps(sr + 80), greg[5]);
      __m512 s6 = _mm512_mul_ps(_mm512_loadu_ps(sr + 96), greg[6]);
      __m512 s7 = _mm512_mul_ps(_mm512_loadu_ps(sr + 112), greg[7]);

      __m512 vdot = _mm512_mul_ps(s0, kreg[0]);
      vdot = _mm512_fmadd_ps(s1, kreg[1], vdot);
      vdot = _mm512_fmadd_ps(s2, kreg[2], vdot);
      vdot = _mm512_fmadd_ps(s3, kreg[3], vdot);
      vdot = _mm512_fmadd_ps(s4, kreg[4], vdot);
      vdot = _mm512_fmadd_ps(s5, kreg[5], vdot);
      vdot = _mm512_fmadd_ps(s6, kreg[6], vdot);
      vdot = _mm512_fmadd_ps(s7, kreg[7], vdot);

      const __m512 vdel = _mm512_set1_ps((vv[row] - _mm512_reduce_add_ps(vdot)) * beta);
      s0 = _mm512_fmadd_ps(vdel, kreg[0], s0); _mm512_storeu_ps(sr + 0, s0);
      s1 = _mm512_fmadd_ps(vdel, kreg[1], s1); _mm512_storeu_ps(sr + 16, s1);
      s2 = _mm512_fmadd_ps(vdel, kreg[2], s2); _mm512_storeu_ps(sr + 32, s2);
      s3 = _mm512_fmadd_ps(vdel, kreg[3], s3); _mm512_storeu_ps(sr + 48, s3);
      s4 = _mm512_fmadd_ps(vdel, kreg[4], s4); _mm512_storeu_ps(sr + 64, s4);
      s5 = _mm512_fmadd_ps(vdel, kreg[5], s5); _mm512_storeu_ps(sr + 80, s5);
      s6 = _mm512_fmadd_ps(vdel, kreg[6], s6); _mm512_storeu_ps(sr + 96, s6);
      s7 = _mm512_fmadd_ps(vdel, kreg[7], s7); _mm512_storeu_ps(sr + 112, s7);

      __m512 vout = _mm512_mul_ps(s0, qreg[0]);
      vout = _mm512_fmadd_ps(s1, qreg[1], vout);
      vout = _mm512_fmadd_ps(s2, qreg[2], vout);
      vout = _mm512_fmadd_ps(s3, qreg[3], vout);
      vout = _mm512_fmadd_ps(s4, qreg[4], vout);
      vout = _mm512_fmadd_ps(s5, qreg[5], vout);
      vout = _mm512_fmadd_ps(s6, qreg[6], vout);
      vout = _mm512_fmadd_ps(s7, qreg[7], vout);
      yh[row] = BF(_mm512_reduce_add_ps(vout));
    }
  }
  return out;
}

Tensor kda_gated_norm_tp(const Tensor& x, const Tensor& gate, const Tensor& weight, double eps) {
  const int64_t m = x.size(1), H = x.size(2);
  constexpr int D = 128;
  auto out = at::empty_like(x);
  const BF* xp = x.const_data_ptr<BF>();
  const BF* gp = gate.const_data_ptr<BF>();
  const BF* wp = weight.const_data_ptr<BF>();
  BF* yp = out.data_ptr<BF>();
  const float epsf = static_cast<float>(eps);
  const int64_t total = m * H;
  __m512 wreg[8];
  for (int i = 0; i < 8; ++i) wreg[i] = bf16_load16(wp + i * 16);
  // Avoid libgomp team-resize cliffs: stay serial for small L2 tensors, reuse full team for large tensors.
  #pragma omp parallel for if(total >= 2048) schedule(static)
  for (int64_t idx = 0; idx < total; ++idx) {
    const BF* xr = xp + idx * D;
    const BF* gr = gp + idx * D;
    BF* yr = yp + idx * D;
    __m512 xreg[8];
    __m512 vss = _mm512_setzero_ps();
    for (int i = 0; i < 8; ++i) {
      xreg[i] = bf16_load16(xr + i * 16);
      vss = _mm512_fmadd_ps(xreg[i], xreg[i], vss);
    }
    const __m512 vinv = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(vss) / float(D) + epsf));
    const __m512 v1 = _mm512_set1_ps(1.0f), vneg = _mm512_set1_ps(-0.0f);
    for (int i = 0; i < 8; ++i) {
      __m512 normed = _mm512_mul_ps(_mm512_mul_ps(xreg[i], vinv), wreg[i]);
      __m512 gv = bf16_load16(gr + i * 16);
      __m512 sig = _mm512_div_ps(v1, _mm512_add_ps(v1, exp512_ps(_mm512_xor_ps(gv, vneg))));
      bf16_store16(yr + i * 16, _mm512_mul_ps(normed, sig));
    }
  }
  return out;
}

// ── Row-parallel zero-ATen-dispatch AVX-512 mHC pre/post (no 32-thread barriers!) ──
std::tuple<Tensor, Tensor, Tensor> mhc_pre_v2(
    const Tensor& x, const Tensor& fn, const Tensor& scale, const Tensor& base, const Tensor& norm) {
  const int64_t m = x.size(0);
  constexpr int H = 4096, D = 16384, OUT = 24;
  auto y_out = at::empty({m, H}, x.options());
  auto comb_out = at::empty({m, 16}, scale.options());
  auto post_out = at::empty({m, 4}, scale.options());
  if (!m) return {y_out, comb_out, post_out};

  const BF* xp = x.const_data_ptr<BF>();
  const float* fnp = fn.const_data_ptr<float>();
  const float* scp = scale.const_data_ptr<float>();
  const float* bp = base.const_data_ptr<float>();
  const BF* np = norm.const_data_ptr<BF>();
  BF* yp = y_out.data_ptr<BF>();
  float* cp = comb_out.data_ptr<float>();
  float* pp = post_out.data_ptr<float>();

  auto finish_row = [&](int64_t r, const float* xf, const float* mixes) {
    float p[4], post[4], comb[4][4];
    for (int i = 0; i < 4; ++i) {
      p[i] = 1.0f / (1.0f + std::exp(-(mixes[i] * scp[0] + bp[i]))) + 1e-6f;
      post[i] = 2.0f / (1.0f + std::exp(-(mixes[4 + i] * scp[1] + bp[4 + i])));
      pp[r * 4 + i] = post[i];
    }
    for (int i = 0; i < 4; ++i) {
      float amax = -INFINITY;
      for (int j = 0; j < 4; ++j) {
        comb[i][j] = mixes[8 + i * 4 + j] * scp[2] + bp[8 + i * 4 + j];
        if (comb[i][j] > amax) amax = comb[i][j];
      }
      float rsum = 0.f;
      for (int j = 0; j < 4; ++j) { comb[i][j] = std::exp(comb[i][j] - amax); rsum += comb[i][j]; }
      for (int j = 0; j < 4; ++j) comb[i][j] = comb[i][j] / rsum + 1e-6f;
    }
    for (int j = 0; j < 4; ++j) {
      float csum = 1e-6f;
      for (int i = 0; i < 4; ++i) csum += comb[i][j];
      for (int i = 0; i < 4; ++i) comb[i][j] /= csum;
    }
    for (int it = 1; it < 20; ++it) {
      for (int i = 0; i < 4; ++i) {
        float rsum = 1e-6f;
        for (int j = 0; j < 4; ++j) rsum += comb[i][j];
        for (int j = 0; j < 4; ++j) comb[i][j] /= rsum;
      }
      for (int j = 0; j < 4; ++j) {
        float csum = 1e-6f;
        for (int i = 0; i < 4; ++i) csum += comb[i][j];
        for (int i = 0; i < 4; ++i) comb[i][j] /= csum;
      }
    }
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j)
        cp[r * 16 + i * 4 + j] = comb[i][j];

    alignas(64) float mixed[H];
    const __m512 vp0 = _mm512_set1_ps(p[0]), vp1 = _mm512_set1_ps(p[1]),
                 vp2 = _mm512_set1_ps(p[2]), vp3 = _mm512_set1_ps(p[3]);
    __m512 vmss = _mm512_setzero_ps();
    for (int j = 0; j < H; j += 16) {
      __m512 s = _mm512_mul_ps(vp0, _mm512_load_ps(xf + j));
      s = _mm512_fmadd_ps(vp1, _mm512_load_ps(xf + H + j), s);
      s = _mm512_fmadd_ps(vp2, _mm512_load_ps(xf + 2 * H + j), s);
      s = _mm512_fmadd_ps(vp3, _mm512_load_ps(xf + 3 * H + j), s);
      _mm512_store_ps(mixed + j, s);
      vmss = _mm512_fmadd_ps(s, s, vmss);
    }
    const float inv_m = 1.0f / std::sqrt(_mm512_reduce_add_ps(vmss) / float(H) + 1e-5f);
    BF* yr = yp + r * H;
    for (int j = 0; j < H; ++j) {
      const float mb = float(BF(mixed[j]));
      yr[j] = BF(mb * inv_m * float(np[j]));
    }
  };

  if (m == 1) {
    alignas(64) float xf[D];
    __m512 vss = _mm512_setzero_ps();
    for (int j = 0; j < D; j += 16) {
      __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xp + j));
      __m512 fv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bv), 16));
      _mm512_store_ps(xf + j, fv);
      vss = _mm512_fmadd_ps(fv, fv, vss);
    }
    const float inv_rms = 1.0f / std::sqrt(_mm512_reduce_add_ps(vss) / float(D) + 1e-5f);
    alignas(64) float mixes[OUT];
    // Pure serial on M=1 (zero OpenMP barrier; 1.57 MB fn fits in L2)
    for (int o = 0; o < OUT; ++o) {
      const float* wr = fnp + o * D;
      __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
      for (int j = 0; j < D; j += 64) {
        a0 = _mm512_fmadd_ps(_mm512_load_ps(xf + j), _mm512_loadu_ps(wr + j), a0);
        a1 = _mm512_fmadd_ps(_mm512_load_ps(xf + j + 16), _mm512_loadu_ps(wr + j + 16), a1);
        a2 = _mm512_fmadd_ps(_mm512_load_ps(xf + j + 32), _mm512_loadu_ps(wr + j + 32), a2);
        a3 = _mm512_fmadd_ps(_mm512_load_ps(xf + j + 48), _mm512_loadu_ps(wr + j + 48), a3);
      }
      mixes[o] = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3))) * inv_rms;
    }
    finish_row(0, xf, mixes);
  } else {
    // 4-row blocked projection: streams fn[24, 16384] (1.57 MB) ONCE per 4 rows (4x less L2/L3 traffic)
    const int64_t n_blocks = (m + 3) / 4;
    #pragma omp parallel for if(m >= 16) schedule(static)
    for (int64_t blk = 0; blk < n_blocks; ++blk) {
      const int64_t r0 = blk * 4;
      const int cnt = static_cast<int>(std::min<int64_t>(4, m - r0));
      alignas(64) float xf[4][D];
      float inv_rms[4];
      for (int b = 0; b < cnt; ++b) {
        const BF* xr = xp + (r0 + b) * D;
        __m512 vss = _mm512_setzero_ps();
        for (int j = 0; j < D; j += 16) {
          __m512 fv = bf16_load16(xr + j);
          _mm512_store_ps(xf[b] + j, fv);
          vss = _mm512_fmadd_ps(fv, fv, vss);
        }
        inv_rms[b] = 1.0f / std::sqrt(_mm512_reduce_add_ps(vss) / float(D) + 1e-5f);
      }
      alignas(64) float mixes[4][OUT];
      if (cnt == 4) {
        for (int o = 0; o < OUT; ++o) {
          const float* wr = fnp + o * D;
          __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(),
                 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
          for (int j = 0; j < D; j += 16) {
            __m512 wv = _mm512_loadu_ps(wr + j);
            a0 = _mm512_fmadd_ps(_mm512_load_ps(xf[0] + j), wv, a0);
            a1 = _mm512_fmadd_ps(_mm512_load_ps(xf[1] + j), wv, a1);
            a2 = _mm512_fmadd_ps(_mm512_load_ps(xf[2] + j), wv, a2);
            a3 = _mm512_fmadd_ps(_mm512_load_ps(xf[3] + j), wv, a3);
          }
          mixes[0][o] = _mm512_reduce_add_ps(a0) * inv_rms[0];
          mixes[1][o] = _mm512_reduce_add_ps(a1) * inv_rms[1];
          mixes[2][o] = _mm512_reduce_add_ps(a2) * inv_rms[2];
          mixes[3][o] = _mm512_reduce_add_ps(a3) * inv_rms[3];
        }
      } else {
        for (int o = 0; o < OUT; ++o) {
          const float* wr = fnp + o * D;
          __m512 acc[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps(), _mm512_setzero_ps()};
          for (int j = 0; j < D; j += 16) {
            __m512 wv = _mm512_loadu_ps(wr + j);
            for (int b = 0; b < cnt; ++b)
              acc[b] = _mm512_fmadd_ps(_mm512_load_ps(xf[b] + j), wv, acc[b]);
          }
          for (int b = 0; b < cnt; ++b)
            mixes[b][o] = _mm512_reduce_add_ps(acc[b]) * inv_rms[b];
        }
      }
      for (int b = 0; b < cnt; ++b) finish_row(r0 + b, xf[b], mixes[b]);
    }
  }
  return {y_out, comb_out, post_out};
}

Tensor mhc_post_v2(const Tensor& x, const Tensor& residual, const Tensor& h_res, const Tensor& h_post) {
  const int64_t m = x.size(0);
  constexpr int H = 4096;
  auto out = at::empty_like(residual);
  if (!m) return out;
  const BF* v = x.const_data_ptr<BF>();
  const BF* r = residual.const_data_ptr<BF>();
  const float* c = h_res.const_data_ptr<float>();
  const float* p = h_post.const_data_ptr<float>();
  BF* y = out.data_ptr<BF>();

  const int nt = static_cast<int>(std::min<int64_t>(m, 8));
  #pragma omp parallel for num_threads(nt) if(m >= 2) schedule(static)
  for (int64_t t = 0; t < m; ++t) {
    for (int o = 0; o < 4; ++o) {
      const float c0 = c[t * 16 + 0 * 4 + o], c1 = c[t * 16 + 1 * 4 + o],
                  c2 = c[t * 16 + 2 * 4 + o], c3 = c[t * 16 + 3 * 4 + o];
      const float po = p[t * 4 + o];
      const BF* r0 = r + (t * 4 + 0) * H;
      const BF* r1 = r + (t * 4 + 1) * H;
      const BF* r2 = r + (t * 4 + 2) * H;
      const BF* r3 = r + (t * 4 + 3) * H;
      const BF* vt = v + t * H;
      BF* yo = y + (t * 4 + o) * H;
      #pragma omp simd
      for (int j = 0; j < H; ++j) {
        float sum = c0 * float(r0[j]) + c1 * float(r1[j]) + c2 * float(r2[j]) + c3 * float(r3[j]);
        yo[j] = BF(po * float(vt[j]) + sum);
      }
    }
  }
  return out;
}

// ── Fused AVX-512 MLA decode: exact FP8 latent cache write + dequant + online-softmax MQA ──
Tensor mla_decode_dense_tp2(
    const Tensor& query,          // [M, H, 512] BF16 (H=32 for TP2)
    const Tensor& latent,         // [M, 512] BF16 incoming K==V
    Tensor cache,                 // [cap, 1, 528] uint8 (512 E4M3FN + 4 FP32 scales)
    const Tensor& out_cache_loc,  // [M] int64/int32
    const Tensor& seq_lens,       // [M] int64/int32
    const Tensor& req_rows,       // [M] int64/int32
    const Tensor& req_to_token,   // [max_reqs, max_ctx] int32/int64
    double softmax_scale) {
  const int64_t M = query.size(0), H = query.size(1);
  constexpr int D = 512;
  auto out = at::zeros({M, H, D}, query.options());
  if (!M) return out;

  auto loc64 = out_cache_loc.to(at::kLong).contiguous();
  auto slen64 = seq_lens.to(at::kLong).contiguous();
  auto rrow64 = req_rows.to(at::kLong).contiguous();
  auto r2t64 = req_to_token.to(at::kLong).contiguous();

  const BF* qp = query.const_data_ptr<BF>();
  const BF* lp = latent.const_data_ptr<BF>();
  uint8_t* cp = cache.data_ptr<uint8_t>();
  const int64_t* locp = loc64.const_data_ptr<int64_t>();
  const int64_t* slp = slen64.const_data_ptr<int64_t>();
  const int64_t* rrp = rrow64.const_data_ptr<int64_t>();
  const int64_t* map_p = r2t64.const_data_ptr<int64_t>();
  const int64_t map_stride = r2t64.size(1);
  BF* op = out.data_ptr<BF>();
  const float scale_f = static_cast<float>(softmax_scale);

  // 1. Write incoming BF16 latent [M, 512] into cache[loc] in exact 528-byte FP8+scale format.
  for (int64_t r = 0; r < M; ++r) {
    if (slp[r] <= 0) continue;
    const BF* src = lp + r * D;
    uint8_t* dst = cp + locp[r] * 528;
    float scales[4];
    for (int g = 0; g < 4; ++g) {
      float amax = 0.f;
      alignas(64) float vals[128];
      for (int j = 0; j < 128; ++j) {
        float v = float(src[g * 128 + j]);
        vals[j] = v;
        float av = std::fabs(v);
        if (av > amax) amax = av;
      }
      const float sc = amax * (1.0f / 448.0f);
      const float inv = 1.0f / sc;
      scales[g] = sc;
      for (int j = 0; j < 128; ++j) {
        float sv = vals[j] * inv;
        sv = std::fmax(std::fmin(sv, 448.0f), -448.0f);
        at::Float8_e4m3fn qv(sv);
        dst[g * 128 + j] = qv.x;
      }
    }
    std::memcpy(dst + 512, scales, 16);
  }

  // 2. Decode each request's causal KV history once to FP32 (matching read_nope_latent_bf16),
  //    then compute online-softmax MQA across all M * H heads in ONE OpenMP region.
  std::vector<int64_t> kv_off(M + 1, 0);
  for (int64_t r = 0; r < M; ++r) kv_off[r + 1] = kv_off[r] + std::max<int64_t>(0, slp[r]);
  const int64_t total_kv = kv_off[M];
  std::vector<float> kv_buf(total_kv * D);

  const int nt = (M == 1) ? 8 : std::min<int>(16, omp_get_max_threads());

  // Dequantize all needed KV rows (512 E4M3FN + 4 FP32 scales -> BF16 -> FP32 boundary).
  #pragma omp parallel for num_threads(nt) if(total_kv >= 16) schedule(static)
  for (int64_t r = 0; r < M; ++r) {
    const int64_t S = slp[r];
    if (S <= 0) continue;
    const int64_t* req_locs = map_p + rrp[r] * map_stride;
    for (int64_t s = 0; s < S; ++s) {
      const uint8_t* row_p = cp + req_locs[s] * 528;
      float scales[4];
      std::memcpy(scales, row_p + 512, 16);
      float* dst = kv_buf.data() + (kv_off[r] + s) * D;
      alignas(64) BF tmp_bf[128];
      for (int g = 0; g < 4; ++g) {
        decode_vec(row_p + g * 128, tmp_bf, 128);
        const __m512 vsc = _mm512_set1_ps(scales[g]);
        for (int j = 0; j < 128; j += 16) {
          __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(tmp_bf + j));
          __m512 fv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bv), 16));
          __m512 scaled = _mm512_mul_ps(fv, vsc);
          // Match read_nope_latent_bf16 (.bfloat16().float()) rounding boundary
          __m256bh rounded = _mm512_cvtneps_pbh(scaled);
          __m512 back = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32((__m256i)rounded), 16));
          _mm512_storeu_ps(dst + g * 128 + j, back);
        }
      }
    }
  }

  // Online-softmax MQA across all M * H heads.
  #pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t job = 0; job < M * H; ++job) {
    const int64_t r = job / H, h = job % H;
    const int64_t S = slp[r];
    if (S <= 0) continue;

    alignas(64) float qf[D];
    const BF* qh = qp + (r * H + h) * D;
    for (int j = 0; j < D; j += 16) {
      __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(qh + j));
      _mm512_store_ps(qf + j, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bv), 16)));
    }

    const float* kv_r = kv_buf.data() + kv_off[r] * D;
    alignas(64) float acc[D];
    std::fill_n(acc, D, 0.f);
    float m_max = -INFINITY;
    float l_sum = 0.f;

    for (int64_t s = 0; s < S; ++s) {
      const float* ks = kv_r + s * D;
      __m512 v0 = _mm512_setzero_ps(), v1 = _mm512_setzero_ps(), v2 = _mm512_setzero_ps(), v3 = _mm512_setzero_ps();
      for (int j = 0; j < D; j += 64) {
        v0 = _mm512_fmadd_ps(_mm512_load_ps(qf + j), _mm512_loadu_ps(ks + j), v0);
        v1 = _mm512_fmadd_ps(_mm512_load_ps(qf + j + 16), _mm512_loadu_ps(ks + j + 16), v1);
        v2 = _mm512_fmadd_ps(_mm512_load_ps(qf + j + 32), _mm512_loadu_ps(ks + j + 32), v2);
        v3 = _mm512_fmadd_ps(_mm512_load_ps(qf + j + 48), _mm512_loadu_ps(ks + j + 48), v3);
      }
      const float score = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(v0, v1), _mm512_add_ps(v2, v3))) * scale_f;
      const float new_max = (score > m_max) ? score : m_max;
      const float alpha = std::exp(m_max - new_max);
      const float w = std::exp(score - new_max);
      l_sum = l_sum * alpha + w;
      m_max = new_max;
      const __m512 va = _mm512_set1_ps(alpha), vw = _mm512_set1_ps(w);
      for (int j = 0; j < D; j += 16) {
        __m512 cur = _mm512_load_ps(acc + j);
        _mm512_store_ps(acc + j, _mm512_fmadd_ps(vw, _mm512_loadu_ps(ks + j), _mm512_mul_ps(va, cur)));
      }
    }

    const float inv_l = 1.0f / l_sum;
    BF* oh = op + (r * H + h) * D;
    for (int j = 0; j < D; ++j) oh[j] = BF(acc[j] * inv_l);
  }
  return out;
}

// ── Opt9-1a: C++ kpool decode ring update + closing-pool softmax/Hadamard/FP8 cache write ──
void kpool_decode_update_tp2(
    Tensor buf,                   // [pages, 8448] uint8
    Tensor tail_k,                // [max_reqs, tail_size, 128] BF16
    Tensor tail_score,            // [max_reqs, tail_size, 128] BF16
    const Tensor& key,            // [M, 128] BF16
    const Tensor& slot_score,     // [M, 128] BF16
    const Tensor& ape,            // [4, 128] FP32
    const Tensor& req_to_token,   // [max_reqs, max_ctx] int32/int64
    const Tensor& req_rows,       // [M] int32/int64
    const Tensor& seq_lens,       // [M] int32/int64
    const Tensor& out_cache_loc,  // [M] int32/int64
    bool round_scale) {
  const int64_t M = key.size(0);
  const int64_t tail_size = tail_k.size(1);
  constexpr int D = 128, POOL = 4;
  auto rr64 = req_rows.to(at::kLong).contiguous();
  auto sl64 = seq_lens.to(at::kLong).contiguous();
  auto loc64 = out_cache_loc.to(at::kLong).contiguous();
  auto r2t64 = req_to_token.to(at::kLong).contiguous();

  uint8_t* bufp = buf.data_ptr<uint8_t>();
  BF* tkp = tail_k.data_ptr<BF>();
  BF* tsp = tail_score.data_ptr<BF>();
  const BF* kp = key.const_data_ptr<BF>();
  const BF* sp = slot_score.const_data_ptr<BF>();
  const float* apep = ape.const_data_ptr<float>();
  const int64_t* rrp = rr64.const_data_ptr<int64_t>();
  const int64_t* slp = sl64.const_data_ptr<int64_t>();
  const int64_t* locp = loc64.const_data_ptr<int64_t>();
  const int64_t* map_p = r2t64.const_data_ptr<int64_t>();
  const int64_t map_stride = r2t64.size(1);

  for (int64_t r = 0; r < M; ++r) {
    const int64_t req = rrp[r], len = slp[r], pos = len - 1, cloc = locp[r];
    if (req < 0 || req >= tail_k.size(0) || cloc == 0 || pos < 0 || pos >= len) continue;
    const BF* kr = kp + r * D;
    const BF* sr = sp + r * D;

    if ((pos % POOL) == (POOL - 1)) {
      // Closing pool: compress 4 slots -> Hadamard -> FP8 + scale -> write to buf[page, slot]
      const int64_t pool_id = pos / POOL;
      const int64_t token_page_row = (pool_id / 64) * POOL;
      const int64_t phys_tok = map_p[req * map_stride + token_page_row * 64];
      const int64_t page = phys_tok / 64;
      const int64_t pslot = pool_id % 64;

      alignas(64) float sk[POOL][D], ss[POOL][D];
      for (int s = 0; s < POOL; ++s) {
        const BF* ksrc = (s == POOL - 1) ? kr : (tkp + (req * tail_size + ((pos - (POOL - 1) + s) % tail_size)) * D);
        const BF* ssrc = (s == POOL - 1) ? sr : (tsp + (req * tail_size + ((pos - (POOL - 1) + s) % tail_size)) * D);
        const float* ar = apep + s * D;
        for (int d = 0; d < D; ++d) {
          sk[s][d] = float(ksrc[d]);
          ss[s][d] = float(ssrc[d]) + ar[d];
        }
      }
      alignas(64) float val[D];
      for (int d = 0; d < D; ++d) {
        float mx = std::max(std::max(ss[0][d], ss[1][d]), std::max(ss[2][d], ss[3][d]));
        float num = 0.f, den = 0.f;
        for (int s = 0; s < POOL; ++s) {
          float p = std::exp(ss[s][d] - mx);
          num = std::fma(sk[s][d], p, num);
          den += p;
        }
        val[d] = float(BF(num / den));
      }
      // 128-point Hadamard butterfly
      for (int stride = 1; stride <= 64; stride <<= 1) {
        for (int blk = 0; blk < D; blk += 2 * stride) {
          for (int j = 0; j < stride; ++j) {
            float l = val[blk + j], ri = val[blk + stride + j];
            val[blk + j] = l + ri;
            val[blk + stride + j] = l - ri;
          }
        }
      }
      float amax = 1e-4f;
      for (int d = 0; d < D; ++d) {
        val[d] = float(BF(val[d] * 0.08838834764831845f));
        float av = std::fabs(val[d]);
        if (av > amax) amax = av;
      }
      float sc = amax * (1.0f / 448.0f);
      if (round_scale) sc = std::exp2(std::ceil(std::log2(sc)));
      uint8_t* dst_k = bufp + page * 8448 + pslot * 128;
      for (int d = 0; d < D; ++d) {
        float qv = std::fmax(std::fmin(val[d] / sc, 448.0f), -448.0f);
        dst_k[d] = at::Float8_e4m3fn(qv).x;
      }
      std::memcpy(bufp + page * 8448 + 8192 + pslot * 4, &sc, 4);
    }

    const int64_t tslot = pos % tail_size;
    std::memcpy(tkp + (req * tail_size + tslot) * D, kr, D * sizeof(BF));
    std::memcpy(tsp + (req * tail_size + tslot) * D, sr, D * sizeof(BF));
  }
}

// ── Opt9-1b: AVX-512 C++ per-head BF16 BMM ([M, H, K] x [H, N, K]^T -> [M, H, N]) ──
Tensor mla_bmm_heads_tp2(const Tensor& x, const Tensor& w_t) {
  // x: [M, H, K] contiguous BF16; w_t: [H, N, K] contiguous BF16 (transposed once at load!)
  const int64_t M = x.size(0), H = x.size(1), K_in = x.size(2), N_out = w_t.size(1);
  auto out = at::empty({M, H, N_out}, x.options());
  if (!M) return out;
  const BF* xp = x.const_data_ptr<BF>();
  const BF* wp = w_t.const_data_ptr<BF>();
  BF* op = out.data_ptr<BF>();

  const int nt = (M == 1) ? 8 : std::min<int>(16, omp_get_max_threads());
  #pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t job = 0; job < M * H; ++job) {
    const int64_t r = job / H, h = job % H;
    const BF* xr = xp + (r * H + h) * K_in;
    const BF* wh = wp + h * N_out * K_in;
    BF* yr = op + (r * H + h) * N_out;
    alignas(64) float xf[512];  // K_in is 256 or 512
    for (int64_t k = 0; k < K_in; k += 16) {
      __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xr + k));
      _mm512_store_ps(xf + k, _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bv), 16)));
    }
    for (int64_t n = 0; n < N_out; ++n) {
      const BF* wn = wh + n * K_in;
      __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
      for (int64_t k = 0; k < K_in; k += 64) {
        __m512 w0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wn + k))), 16));
        __m512 w1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wn + k + 16))), 16));
        __m512 w2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wn + k + 32))), 16));
        __m512 w3 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wn + k + 48))), 16));
        a0 = _mm512_fmadd_ps(_mm512_load_ps(xf + k), w0, a0);
        a1 = _mm512_fmadd_ps(_mm512_load_ps(xf + k + 16), w1, a1);
        a2 = _mm512_fmadd_ps(_mm512_load_ps(xf + k + 32), w2, a2);
        a3 = _mm512_fmadd_ps(_mm512_load_ps(xf + k + 48), w3, a3);
      }
      yr[n] = BF(_mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3))));
    }
  }
  return out;
}

// ── Fused KDA decode + sigmoid-gated RMSNorm (reads strided fused_in directly; zero .contiguous() copies) ──
Tensor kda_decode_gated_norm_tp(
    const Tensor& fused_in, const Tensor& a, const Tensor& gate, const Tensor& norm_w, double eps,
    const Tensor& conv_w, const Tensor& a_log, const Tensor& dt_bias,
    Tensor conv_state, Tensor temporal_state, const Tensor& slots) {
  const int64_t rows = fused_in.size(0);
  const int64_t stride_in = fused_in.size(1);
  const int64_t H = a_log.size(0);
  constexpr int D = 128;
  const int64_t C = 3 * H * D;
  auto out = at::zeros({rows, H * D}, fused_in.options());
  if (!rows) return out;

  const auto* sl = slots.const_data_ptr<int64_t>();
  const BF* fin = fused_in.const_data_ptr<BF>();
  const BF* ap = a.const_data_ptr<BF>();
  const BF* gp = gate.const_data_ptr<BF>();
  const BF* nwp = norm_w.const_data_ptr<BF>();
  const float* cw = conv_w.const_data_ptr<float>();
  const float* al = a_log.const_data_ptr<float>();
  const float* db = dt_bias.const_data_ptr<float>();
  BF* cs = conv_state.data_ptr<BF>();
  float* ts = temporal_state.data_ptr<float>();
  BF* yp = out.data_ptr<BF>();
  const float epsf = static_cast<float>(eps);

  std::vector<int64_t> active_rows;
  active_rows.reserve(rows);
  for (int64_t r = 0; r < rows; ++r) if (sl[r] >= 0) active_rows.push_back(r);
  const int64_t na = static_cast<int64_t>(active_rows.size());
  const int64_t total_heads = na * H;
  const int max_t = omp_get_max_threads();
  const int nt = (na <= 1) ? std::min<int>(8, max_t)
                           : static_cast<int>(std::min<int64_t>(total_heads, max_t));

  __m512 nwreg[8];
  for (int i = 0; i < 8; ++i) nwreg[i] = bf16_load16(nwp + i * 16);

  #pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t job = 0; job < total_heads; ++job) {
    const int64_t ai = job / H, h = job % H;
    const int64_t r = active_rows[ai];
    const int64_t slot = sl[r];

    alignas(64) float qv[D], kv[D], vv[D], ytmp[D];
    const int64_t q_base = h * D, k_base = (H + h) * D, v_base = (2 * H + h) * D;
    const BF* mq_r = fin + r * stride_in;
    const BF* bp_r = mq_r + C;
    BF* cs_s = cs + slot * C * 3;

    auto conv_silu = [&](int64_t base, float* dst) {
      alignas(64) float cv_buf[D];
      for (int d = 0; d < D; ++d) {
        const int64_t c = base + d;
        BF* st = cs_s + c * 3;
        const float w0 = cw[c * 4 + 0], w1 = cw[c * 4 + 1], w2 = cw[c * 4 + 2], w3 = cw[c * 4 + 3];
        const BF x0 = st[0], x1 = st[1], x2 = st[2], x3 = mq_r[c];
        cv_buf[d] = float(x0) * w0 + float(x1) * w1 + float(x2) * w2 + float(x3) * w3;
        st[0] = x1; st[1] = x2; st[2] = x3;
      }
      const __m512 v1 = _mm512_set1_ps(1.0f), vneg = _mm512_set1_ps(-0.0f);
      for (int d = 0; d < D; d += 16) {
        __m512 cv = _mm512_load_ps(cv_buf + d);
        __m512 sv = _mm512_div_ps(cv, _mm512_add_ps(v1, exp512_ps(_mm512_xor_ps(cv, vneg))));
        __m256i bv = (__m256i)_mm512_cvtneps_pbh(sv);
        __m512 fv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bv), 16));
        _mm512_store_ps(dst + d, fv);
      }
    };
    conv_silu(q_base, qv);
    conv_silu(k_base, kv);
    conv_silu(v_base, vv);

    __m512 vqn = _mm512_setzero_ps(), vkn = _mm512_setzero_ps();
    for (int d = 0; d < D; d += 16) {
      __m512 q0 = _mm512_load_ps(qv + d), k0 = _mm512_load_ps(kv + d);
      vqn = _mm512_fmadd_ps(q0, q0, vqn);
      vkn = _mm512_fmadd_ps(k0, k0, vkn);
    }
    const __m512 vqs = _mm512_set1_ps((1.0f / std::sqrt(_mm512_reduce_add_ps(vqn) + 1e-6f)) * (1.0f / std::sqrt(128.0f)));
    const __m512 vks = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(vkn) + 1e-6f));
    __m512 qreg[8], kreg[8], greg[8];
    const __m512 val = _mm512_set1_ps(std::exp(al[h]));
    const __m512 vm5 = _mm512_set1_ps(-5.0f), v1 = _mm512_set1_ps(1.0f), vneg = _mm512_set1_ps(-0.0f);
    const BF* ar = ap + r * (H * D) + h * D;
    const float* dbr = db + h * D;
    for (int idx = 0; idx < 8; ++idx) {
      const int d = idx * 16;
      qreg[idx] = _mm512_mul_ps(_mm512_load_ps(qv + d), vqs);
      kreg[idx] = _mm512_mul_ps(_mm512_load_ps(kv + d), vks);
      __m512 rg = _mm512_add_ps(bf16_load16(ar + d), _mm512_loadu_ps(dbr + d));
      __m512 g = _mm512_div_ps(vm5, _mm512_add_ps(v1, exp512_ps(_mm512_xor_ps(_mm512_mul_ps(val, rg), vneg))));
      greg[idx] = exp512_ps(g);
    }
    const float beta = 1.0f / (1.0f + std::exp(-float(bp_r[h])));

    float* S = ts + (slot * H + h) * (D * D);
    float ss = 0.f;
    for (int row = 0; row < D; ++row) {
      float* sr = S + row * D;
      __m512 s0 = _mm512_mul_ps(_mm512_loadu_ps(sr + 0), greg[0]);
      __m512 s1 = _mm512_mul_ps(_mm512_loadu_ps(sr + 16), greg[1]);
      __m512 s2 = _mm512_mul_ps(_mm512_loadu_ps(sr + 32), greg[2]);
      __m512 s3 = _mm512_mul_ps(_mm512_loadu_ps(sr + 48), greg[3]);
      __m512 s4 = _mm512_mul_ps(_mm512_loadu_ps(sr + 64), greg[4]);
      __m512 s5 = _mm512_mul_ps(_mm512_loadu_ps(sr + 80), greg[5]);
      __m512 s6 = _mm512_mul_ps(_mm512_loadu_ps(sr + 96), greg[6]);
      __m512 s7 = _mm512_mul_ps(_mm512_loadu_ps(sr + 112), greg[7]);

      __m512 vdot = _mm512_mul_ps(s0, kreg[0]);
      vdot = _mm512_fmadd_ps(s1, kreg[1], vdot);
      vdot = _mm512_fmadd_ps(s2, kreg[2], vdot);
      vdot = _mm512_fmadd_ps(s3, kreg[3], vdot);
      vdot = _mm512_fmadd_ps(s4, kreg[4], vdot);
      vdot = _mm512_fmadd_ps(s5, kreg[5], vdot);
      vdot = _mm512_fmadd_ps(s6, kreg[6], vdot);
      vdot = _mm512_fmadd_ps(s7, kreg[7], vdot);

      const __m512 vdel = _mm512_set1_ps((vv[row] - _mm512_reduce_add_ps(vdot)) * beta);
      s0 = _mm512_fmadd_ps(vdel, kreg[0], s0); _mm512_storeu_ps(sr + 0, s0);
      s1 = _mm512_fmadd_ps(vdel, kreg[1], s1); _mm512_storeu_ps(sr + 16, s1);
      s2 = _mm512_fmadd_ps(vdel, kreg[2], s2); _mm512_storeu_ps(sr + 32, s2);
      s3 = _mm512_fmadd_ps(vdel, kreg[3], s3); _mm512_storeu_ps(sr + 48, s3);
      s4 = _mm512_fmadd_ps(vdel, kreg[4], s4); _mm512_storeu_ps(sr + 64, s4);
      s5 = _mm512_fmadd_ps(vdel, kreg[5], s5); _mm512_storeu_ps(sr + 80, s5);
      s6 = _mm512_fmadd_ps(vdel, kreg[6], s6); _mm512_storeu_ps(sr + 96, s6);
      s7 = _mm512_fmadd_ps(vdel, kreg[7], s7); _mm512_storeu_ps(sr + 112, s7);

      __m512 vout = _mm512_mul_ps(s0, qreg[0]);
      vout = _mm512_fmadd_ps(s1, qreg[1], vout);
      vout = _mm512_fmadd_ps(s2, qreg[2], vout);
      vout = _mm512_fmadd_ps(s3, qreg[3], vout);
      vout = _mm512_fmadd_ps(s4, qreg[4], vout);
      vout = _mm512_fmadd_ps(s5, qreg[5], vout);
      vout = _mm512_fmadd_ps(s6, qreg[6], vout);
      vout = _mm512_fmadd_ps(s7, qreg[7], vout);
      const float yv = float(BF(_mm512_reduce_add_ps(vout)));
      ytmp[row] = yv;
      ss += yv * yv;
    }

    // Fused sigmoid-gated RMSNorm128 directly in AVX-512 registers -> contiguous [rows, H*D]
    const __m512 vinv = _mm512_set1_ps(1.0f / std::sqrt(ss / float(D) + epsf));
    const BF* gr = gp + r * (H * D) + h * D;
    BF* yh = yp + r * (H * D) + h * D;
    for (int i = 0; i < 8; ++i) {
      __m512 gv = bf16_load16(gr + i * 16);
      __m512 sig = _mm512_div_ps(v1, _mm512_add_ps(v1, exp512_ps(_mm512_xor_ps(gv, vneg))));
      __m512 res = _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(ytmp + i * 16), vinv), _mm512_mul_ps(nwreg[i], sig));
      bf16_store16(yh + i * 16, res);
    }
  }
  return out;
}

// ── Single-region L2-resident varlen KDA prefill + fused sigmoid-gated RMSNorm ──
Tensor kda_prefill_varlen_tp(
    const Tensor& fused_in, const Tensor& a, const Tensor& gate, const Tensor& norm_w, double eps,
    const Tensor& conv_w, const Tensor& a_log, const Tensor& dt_bias,
    Tensor conv_state, Tensor temporal_state, const Tensor& cu_seqlens, const Tensor& slots) {
  const int64_t rows = fused_in.size(0);
  const int64_t stride_in = fused_in.size(1);
  const int64_t H = a_log.size(0);
  const int64_t n_seqs = slots.size(0);
  constexpr int D = 128;
  const int64_t C = 3 * H * D;
  auto out = at::zeros({rows, H * D}, fused_in.options());
  if (!rows || !n_seqs) return out;

  const auto* cu = cu_seqlens.const_data_ptr<int64_t>();
  const auto* sl = slots.const_data_ptr<int64_t>();
  const BF* fin = fused_in.const_data_ptr<BF>();
  const BF* ap = a.const_data_ptr<BF>();
  const BF* gp = gate.const_data_ptr<BF>();
  const BF* nwp = norm_w.const_data_ptr<BF>();
  const float* cw = conv_w.const_data_ptr<float>();
  const float* al = a_log.const_data_ptr<float>();
  const float* db = dt_bias.const_data_ptr<float>();
  BF* cs = conv_state.data_ptr<BF>();
  float* ts = temporal_state.data_ptr<float>();
  BF* yp = out.data_ptr<BF>();
  const float epsf = static_cast<float>(eps);

  const int64_t total_jobs = n_seqs * H;
  const int nt = static_cast<int>(std::min<int64_t>(total_jobs, omp_get_max_threads()));
  __m512 nwreg[8];
  for (int i = 0; i < 8; ++i) nwreg[i] = bf16_load16(nwp + i * 16);

  #pragma omp parallel for num_threads(nt) schedule(static)
  for (int64_t job = 0; job < total_jobs; ++job) {
    const int64_t seq = job / H, h = job % H;
    const int64_t slot = sl[seq];
    const int64_t t0 = cu[seq], t1 = cu[seq + 1];
    if (slot < 0 || t1 <= t0) continue;

    const int64_t q_base = h * D, k_base = (H + h) * D, v_base = (2 * H + h) * D;
    BF* cs_s = cs + slot * C * 3;
    float* S = ts + (slot * H + h) * (D * D);
    const __m512 val = _mm512_set1_ps(std::exp(al[h]));
    const __m512 vm5 = _mm512_set1_ps(-5.0f), v1 = _mm512_set1_ps(1.0f), vneg = _mm512_set1_ps(-0.0f);
    const float* dbr = db + h * D;

    alignas(64) float qv[D], kv[D], vv[D], ytmp[D];
    for (int64_t r = t0; r < t1; ++r) {
      const BF* mq_r = fin + r * stride_in;
      const BF* bp_r = mq_r + C;
      auto conv_silu = [&](int64_t base, float* dst) {
        alignas(64) float cv_buf[D];
        for (int d = 0; d < D; ++d) {
          const int64_t c = base + d;
          BF* st = cs_s + c * 3;
          const float w0 = cw[c * 4 + 0], w1 = cw[c * 4 + 1], w2 = cw[c * 4 + 2], w3 = cw[c * 4 + 3];
          const BF x0 = st[0], x1 = st[1], x2 = st[2], x3 = mq_r[c];
          cv_buf[d] = float(x0) * w0 + float(x1) * w1 + float(x2) * w2 + float(x3) * w3;
          st[0] = x1; st[1] = x2; st[2] = x3;
        }
        for (int d = 0; d < D; d += 16) {
          __m512 cv = _mm512_load_ps(cv_buf + d);
          __m512 sv = _mm512_div_ps(cv, _mm512_add_ps(v1, exp512_ps(_mm512_xor_ps(cv, vneg))));
          __m256i bv = (__m256i)_mm512_cvtneps_pbh(sv);
          __m512 fv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bv), 16));
          _mm512_store_ps(dst + d, fv);
        }
      };
      conv_silu(q_base, qv);
      conv_silu(k_base, kv);
      conv_silu(v_base, vv);

      __m512 vqn = _mm512_setzero_ps(), vkn = _mm512_setzero_ps();
      for (int d = 0; d < D; d += 16) {
        __m512 q0 = _mm512_load_ps(qv + d), k0 = _mm512_load_ps(kv + d);
        vqn = _mm512_fmadd_ps(q0, q0, vqn);
        vkn = _mm512_fmadd_ps(k0, k0, vkn);
      }
      const __m512 vqs = _mm512_set1_ps((1.0f / std::sqrt(_mm512_reduce_add_ps(vqn) + 1e-6f)) * (1.0f / std::sqrt(128.0f)));
      const __m512 vks = _mm512_set1_ps(1.0f / std::sqrt(_mm512_reduce_add_ps(vkn) + 1e-6f));
      __m512 qreg[8], kreg[8], greg[8];
      const BF* ar = ap + r * (H * D) + h * D;
      for (int idx = 0; idx < 8; ++idx) {
        const int d = idx * 16;
        qreg[idx] = _mm512_mul_ps(_mm512_load_ps(qv + d), vqs);
        kreg[idx] = _mm512_mul_ps(_mm512_load_ps(kv + d), vks);
        __m512 rg = _mm512_add_ps(bf16_load16(ar + d), _mm512_loadu_ps(dbr + d));
        __m512 g = _mm512_div_ps(vm5, _mm512_add_ps(v1, exp512_ps(_mm512_xor_ps(_mm512_mul_ps(val, rg), vneg))));
        greg[idx] = exp512_ps(g);
      }
      const float beta = 1.0f / (1.0f + std::exp(-float(bp_r[h])));

      float ss = 0.f;
      for (int row = 0; row < D; ++row) {
        float* sr = S + row * D;
        __m512 s0 = _mm512_mul_ps(_mm512_loadu_ps(sr + 0), greg[0]);
        __m512 s1 = _mm512_mul_ps(_mm512_loadu_ps(sr + 16), greg[1]);
        __m512 s2 = _mm512_mul_ps(_mm512_loadu_ps(sr + 32), greg[2]);
        __m512 s3 = _mm512_mul_ps(_mm512_loadu_ps(sr + 48), greg[3]);
        __m512 s4 = _mm512_mul_ps(_mm512_loadu_ps(sr + 64), greg[4]);
        __m512 s5 = _mm512_mul_ps(_mm512_loadu_ps(sr + 80), greg[5]);
        __m512 s6 = _mm512_mul_ps(_mm512_loadu_ps(sr + 96), greg[6]);
        __m512 s7 = _mm512_mul_ps(_mm512_loadu_ps(sr + 112), greg[7]);

        __m512 vdot = _mm512_mul_ps(s0, kreg[0]);
        vdot = _mm512_fmadd_ps(s1, kreg[1], vdot);
        vdot = _mm512_fmadd_ps(s2, kreg[2], vdot);
        vdot = _mm512_fmadd_ps(s3, kreg[3], vdot);
        vdot = _mm512_fmadd_ps(s4, kreg[4], vdot);
        vdot = _mm512_fmadd_ps(s5, kreg[5], vdot);
        vdot = _mm512_fmadd_ps(s6, kreg[6], vdot);
        vdot = _mm512_fmadd_ps(s7, kreg[7], vdot);

        const __m512 vdel = _mm512_set1_ps((vv[row] - _mm512_reduce_add_ps(vdot)) * beta);
        s0 = _mm512_fmadd_ps(vdel, kreg[0], s0); _mm512_storeu_ps(sr + 0, s0);
        s1 = _mm512_fmadd_ps(vdel, kreg[1], s1); _mm512_storeu_ps(sr + 16, s1);
        s2 = _mm512_fmadd_ps(vdel, kreg[2], s2); _mm512_storeu_ps(sr + 32, s2);
        s3 = _mm512_fmadd_ps(vdel, kreg[3], s3); _mm512_storeu_ps(sr + 48, s3);
        s4 = _mm512_fmadd_ps(vdel, kreg[4], s4); _mm512_storeu_ps(sr + 64, s4);
        s5 = _mm512_fmadd_ps(vdel, kreg[5], s5); _mm512_storeu_ps(sr + 80, s5);
        s6 = _mm512_fmadd_ps(vdel, kreg[6], s6); _mm512_storeu_ps(sr + 96, s6);
        s7 = _mm512_fmadd_ps(vdel, kreg[7], s7); _mm512_storeu_ps(sr + 112, s7);

        __m512 vout = _mm512_mul_ps(s0, qreg[0]);
        vout = _mm512_fmadd_ps(s1, qreg[1], vout);
        vout = _mm512_fmadd_ps(s2, qreg[2], vout);
        vout = _mm512_fmadd_ps(s3, qreg[3], vout);
        vout = _mm512_fmadd_ps(s4, qreg[4], vout);
        vout = _mm512_fmadd_ps(s5, qreg[5], vout);
        vout = _mm512_fmadd_ps(s6, qreg[6], vout);
        vout = _mm512_fmadd_ps(s7, qreg[7], vout);
        const float yv = float(BF(_mm512_reduce_add_ps(vout)));
        ytmp[row] = yv;
        ss += yv * yv;
      }

      const __m512 vinv = _mm512_set1_ps(1.0f / std::sqrt(ss / float(D) + epsf));
      const BF* gr = gp + r * (H * D) + h * D;
      BF* yh = yp + r * (H * D) + h * D;
      for (int i = 0; i < 8; ++i) {
        __m512 gv = bf16_load16(gr + i * 16);
        __m512 sig = _mm512_div_ps(v1, _mm512_add_ps(v1, exp512_ps(_mm512_xor_ps(gv, vneg))));
        __m512 res = _mm512_mul_ps(_mm512_mul_ps(_mm512_load_ps(ytmp + i * 16), vinv), _mm512_mul_ps(nwreg[i], sig));
        bf16_store16(yh + i * 16, res);
      }
    }
  }
  return out;
}

// ── Zero-ATen AVX-512 BF16 RMSNorm (replaces eager RMSNorm.forward_native) ──
Tensor rmsnorm_bf16_avx512(const Tensor& x, const Tensor& weight, double eps) {
  auto xc = x.contiguous();
  const int64_t D = xc.size(-1);
  const int64_t rows = xc.numel() / D;
  auto out = at::empty_like(xc);
  if (!rows) return out;
  const BF* xp = xc.const_data_ptr<BF>();
  auto wc = weight.contiguous();
  const bool w_fp32 = (wc.scalar_type() == at::kFloat);
  const float* wpf = w_fp32 ? wc.const_data_ptr<float>() : nullptr;
  const BF* wpb = w_fp32 ? nullptr : wc.const_data_ptr<BF>();
  BF* yp = out.data_ptr<BF>();
  const float epsf = static_cast<float>(eps);
  const int nt = static_cast<int>(std::min<int64_t>(rows, std::min<int>(8, omp_get_max_threads())));
  #pragma omp parallel for num_threads(nt) if(rows > 16) schedule(static)
  for (int64_t r = 0; r < rows; ++r) {
    const BF* xr = xp + r * D;
    BF* yr = yp + r * D;
    __m512 vss = _mm512_setzero_ps();
    int64_t j = 0;
    for (; j + 16 <= D; j += 16) {
      __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xr + j));
      __m512 fv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bv), 16));
      vss = _mm512_fmadd_ps(fv, fv, vss);
    }
    float ss = _mm512_reduce_add_ps(vss);
    for (; j < D; ++j) { float v = float(xr[j]); ss += v * v; }
    const float inv = 1.0f / std::sqrt(ss / float(D) + epsf);
    if (w_fp32) {
      for (int64_t k = 0; k < D; ++k) yr[k] = BF(float(xr[k]) * inv * wpf[k]);
    } else {
      for (int64_t k = 0; k < D; ++k) yr[k] = BF(float(xr[k]) * inv * float(wpb[k]));
    }
  }
  return out;
}

// ── Fused 4-stream final contraction + row selection + final RMSNorm ──
Tensor mhc_final_contract_norm(const Tensor& h, const Tensor& logit_rows, const Tensor& weight, double eps) {
  const int64_t n_sel = logit_rows.size(0);
  constexpr int H = 4096;
  auto out = at::empty({n_sel, H}, h.options());
  if (!n_sel) return out;
  const BF* hp = h.const_data_ptr<BF>();
  const int64_t* idx = logit_rows.const_data_ptr<int64_t>();
  const BF* wp = weight.const_data_ptr<BF>();
  BF* yp = out.data_ptr<BF>();
  const float epsf = static_cast<float>(eps);
  const int nt = static_cast<int>(std::min<int64_t>(n_sel, std::min<int>(8, omp_get_max_threads())));
  #pragma omp parallel for num_threads(nt) if(n_sel > 16) schedule(static)
  for (int64_t i = 0; i < n_sel; ++i) {
    const int64_t r = idx[i];
    const BF* hr = hp + r * (4 * H);
    BF* yr = yp + i * H;
    alignas(64) float mean_v[H];
    const __m512 vq = _mm512_set1_ps(0.25f);
    __m512 vss = _mm512_setzero_ps();
    for (int j = 0; j < H; j += 16) {
      auto load_bf = [](const BF* p) {
        __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bv), 16));
      };
      __m512 s = _mm512_add_ps(_mm512_add_ps(load_bf(hr + j), load_bf(hr + H + j)),
                               _mm512_add_ps(load_bf(hr + 2 * H + j), load_bf(hr + 3 * H + j)));
      __m512 mv = _mm512_mul_ps(s, vq);
      // Match BF16 rounding of unflatten(-1,(4,4096)).mean(dim=-2) before final_norm
      __m256i mbf = (__m256i)_mm512_cvtneps_pbh(mv);
      __m512 mf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(mbf), 16));
      _mm512_store_ps(mean_v + j, mf);
      vss = _mm512_fmadd_ps(mf, mf, vss);
    }
    const float inv = 1.0f / std::sqrt(_mm512_reduce_add_ps(vss) / float(H) + epsf);
    for (int j = 0; j < H; ++j) yr[j] = BF(mean_v[j] * inv * float(wp[j]));
  }
  return out;
}

// ── Single-dispatch FP8 block-quantize + block64 AMX GEMM ──
Tensor fp8_linear_bf16(const Tensor& x, const Tensor& packed_weight, const Tensor& weight_scales) {
  static auto q_op = c10::Dispatcher::singleton().findSchemaOrThrow("glm5_reference::quantize_fp8", "").typed<Pair(const Tensor&)>();
  static auto mm_op = c10::Dispatcher::singleton().findSchemaOrThrow("glm5_optimized::fp8_mm_block64", "").typed<Tensor(const Tensor&, const Tensor&, const Tensor&, const Tensor&, bool)>();
  auto [q, sc] = q_op.call(x.contiguous());
  return mm_op.call(q, packed_weight, sc, weight_scales, false);
}

// ── Variable-row BF16 all-gather across W ranks (for token-sharded DP mHC) ──
Tensor shm_allgather_bf16_rows(const Tensor& x_local, const Tensor& row_offsets) {
  TORCH_CHECK(x_local.is_contiguous() && x_local.scalar_type() == at::kBFloat16 && x_local.dim() == 2);
  if (g_shm == nullptr || g_world <= 1) return x_local;
  const auto* off = row_offsets.const_data_ptr<int64_t>();
  const int me = g_rank, W = g_world;
  const int64_t total_rows = off[W], d = x_local.size(1);
  const int64_t my_rows = off[me + 1] - off[me];
  TORCH_CHECK(x_local.size(0) == my_rows && my_rows * d <= (1 << 20), "Invalid shm_allgather_bf16_rows");
  const uint64_t seq = ++g_seq;
  if (my_rows > 0) {
    const BF* src = x_local.const_data_ptr<BF>();
    float* dst_f = g_shm->buf[me];
    std::memcpy(dst_f, src, my_rows * d * sizeof(BF));
  }
  g_shm->ready[me].store(seq, std::memory_order_release);
  for (int r = 0; r < W; ++r) {
    if (r == me) continue;
    while (g_shm->ready[r].load(std::memory_order_acquire) < seq) _mm_pause();
  }
  auto out = at::empty({total_rows, d}, x_local.options());
  BF* dst = out.data_ptr<BF>();
  for (int r = 0; r < W; ++r) {
    const int64_t rc = off[r + 1] - off[r];
    if (rc > 0) {
      std::memcpy(dst + off[r] * d, g_shm->buf[r], rc * d * sizeof(BF));
    }
  }
  g_shm->done[me].store(seq, std::memory_order_release);
  for (int r = 0; r < W; ++r) {
    if (r == me) continue;
    while (g_shm->done[r].load(std::memory_order_acquire) < seq) _mm_pause();
  }
  return out;
}

// ── Expert-Parallel (EP6) + Shared-Sharded MoE with dynamic load balancing & dpbf16 rows<=4 ──
Tensor moe_parexp_ep(
    const Tensor& x, const Tensor& router, const Tensor& bias,
    const Tensor& w13, const Tensor& s13, const Tensor& w2, const Tensor& s2,
    const Tensor& sw13, const Tensor& ss13, const Tensor& sw2, const Tensor& ss2,
    int64_t expert_lo, int64_t expert_hi) {
  const int64_t m = x.size(0), h = x.size(1);
  const int64_t r_inter = w2.size(2), s_inter = sw2.size(1);
  const int64_t r_n13 = 2 * r_inter, s_n13 = 2 * s_inter;
  if (!m) return at::empty_like(x);

  auto [weights, ids] = route(x, router, bias);
  auto [q, scales] = quant(x);

  const int64_t n_local_e = expert_hi - expert_lo;
  std::vector<int64_t> offsets(n_local_e + 1, 0);
  const auto* id = ids.const_data_ptr<int32_t>();
  const int64_t n_total_routed = ids.numel();
  for (int64_t n = 0; n < n_total_routed; ++n) {
    const int64_t e = id[n];
    if (e >= expert_lo && e < expert_hi) ++offsets[e - expert_lo + 1];
  }
  for (int64_t le = 0; le < n_local_e; ++le) offsets[le + 1] += offsets[le];
  auto cursors = offsets;

  const int64_t n_local_routed = offsets[n_local_e];
  const int64_t total_rows = n_local_routed + m;
  const int64_t groups_h = h / BK, r_groups_i = r_inter / BK, s_groups_i = s_inter / BK;

  std::vector<int64_t> tok_for_row(n_local_routed);
  std::vector<float> scale_for_row(total_rows);
  auto all_q = at::empty({total_rows, h}, q.options());
  auto all_s = at::empty({total_rows, groups_h}, scales.options());

  const auto* q_src = reinterpret_cast<const uint8_t*>(q.const_data_ptr<at::Float8_e4m3fn>());
  const float* s_src = scales.const_data_ptr<float>();
  const float* w_flat = weights.const_data_ptr<float>();
  auto* q_dst = reinterpret_cast<uint8_t*>(all_q.data_ptr<at::Float8_e4m3fn>());
  float* s_dst = all_s.data_ptr<float>();

  for (int64_t n = 0; n < n_total_routed; ++n) {
    const int64_t e = id[n];
    if (e < expert_lo || e >= expert_hi) continue;
    const int64_t dst = cursors[e - expert_lo]++;
    const int64_t tok = n / K;
    tok_for_row[dst] = tok;
    scale_for_row[dst] = w_flat[n];
    std::memcpy(q_dst + dst * h, q_src + tok * h, h);
    std::memcpy(s_dst + dst * groups_h, s_src + tok * groups_h, groups_h * sizeof(float));
  }
  std::memcpy(q_dst + n_local_routed * h, q_src, m * h);
  std::memcpy(s_dst + n_local_routed * groups_h, s_src, m * groups_h * sizeof(float));
  const float inv_scale = static_cast<float>(1.0 / 2.5);
  for (int64_t r = 0; r < m; ++r) scale_for_row[n_local_routed + r] = inv_scale;

  const auto* w13_base = reinterpret_cast<const uint8_t*>(w13.const_data_ptr<at::Float8_e4m3fn>());
  const float* s13_base = s13.const_data_ptr<float>();
  const auto* w2_base = reinterpret_cast<const uint8_t*>(w2.const_data_ptr<at::Float8_e4m3fn>());
  const float* s2_base = s2.const_data_ptr<float>();
  const int64_t w13_stride = r_n13 * h, s13_stride = (r_n13 / 128) * groups_h;
  const int64_t w2_stride = h * r_inter, s2_stride = (h / 128) * r_groups_i;

  struct EpTask {
    int64_t row_off, m, mt, inter, n13, groups_i;
    const uint8_t *w13, *w2;
    const float *s13, *s2;
    bool is_shared;
  };
  std::vector<EpTask> tasks;
  tasks.reserve(n_local_e + 1);
  for (int64_t le = 0; le < n_local_e; ++le) {
    const int64_t lo = offsets[le], hi = offsets[le + 1];
    if (hi == lo) continue;
    const int64_t em = hi - lo;
    tasks.push_back(EpTask{lo, em, (em + BM - 1) / BM, r_inter, r_n13, r_groups_i,
                           w13_base + le * w13_stride, w2_base + le * w2_stride,
                           s13_base + le * s13_stride, s2_base + le * s2_stride, false});
  }
  tasks.push_back(EpTask{n_local_routed, m, (m + BM - 1) / BM, s_inter, s_n13, s_groups_i,
                         reinterpret_cast<const uint8_t*>(sw13.const_data_ptr<at::Float8_e4m3fn>()),
                         reinterpret_cast<const uint8_t*>(sw2.const_data_ptr<at::Float8_e4m3fn>()),
                         ss13.const_data_ptr<float>(), ss2.const_data_ptr<float>(), true});

  struct WorkItem { int32_t task_idx, m_tile, n_tile; };
  std::vector<WorkItem> work13, work2;
  const int64_t nt2 = h / BN;
  for (int32_t ti = 0; ti < static_cast<int32_t>(tasks.size()); ++ti) {
    const int64_t nt13_t = tasks[ti].n13 / BN;
    for (int32_t mt = 0; mt < static_cast<int32_t>(tasks[ti].mt); ++mt) {
      for (int32_t nt = 0; nt < static_cast<int32_t>(nt13_t); ++nt) work13.push_back({ti, mt, nt});
      for (int32_t nt = 0; nt < static_cast<int32_t>(nt2); ++nt) work2.push_back({ti, mt, nt});
    }
  }

  const int moe_nt = select_moe_threads(m);
  auto r_gu = at::empty({n_local_routed, r_n13}, x.options());
  auto s_gu = at::empty({m, s_n13}, x.options());
  BF* r_gu_p = r_gu.data_ptr<BF>();
  BF* s_gu_p = s_gu.data_ptr<BF>();

  const int64_t n_w13 = static_cast<int64_t>(work13.size());
  #pragma omp parallel num_threads(moe_nt)
  {
    bool used_amx = false;
    alignas(64) BF atile[BM * BK], btile[BK * BN];
    alignas(64) float partial[BM * BN], accum[BM * BN];
    #pragma omp for schedule(dynamic, 4)
    for (int64_t idx = 0; idx < n_w13; ++idx) {
      const auto& wi = work13[idx];
      const auto& tk = tasks[wi.task_idx];
      const int64_t row_local = wi.m_tile * BM, col = wi.n_tile * BN;
      const int rows = static_cast<int>(std::min<int64_t>(BM, tk.m - row_local));
      const uint8_t* a = q_dst + (tk.row_off + row_local) * h;
      const float* sa = s_dst + (tk.row_off + row_local) * groups_h;
      std::fill_n(accum, rows * BN, 0.f);
      for (int64_t g = 0; g < groups_h; ++g) {
        for (int i = 0; i < rows; ++i) decode_vec(a + i * h + g * BK, atile + i * BK, BK);
        for (int pair = 0; pair < BK / 2; ++pair)
          for (int sub = 0; sub < BN; sub += 32)
            decode_vec(tk.w13 + (col + sub) * h + g * BK * 32 + pair * 64, btile + pair * BN * 2 + sub * 2, 64);
        if (rows <= 4) {
          dpbf16_tile_small_m(rows, atile, btile, partial);
        } else {
          used_amx = true;
          at::native::cpublas::brgemm(rows, BN, BK, BK, BN, BN, false, atile, btile, partial);
        }
        const float ws = tk.s13[(col / BK) * groups_h + g];
        for (int i = 0; i < rows; ++i) {
          const __m512 vsc = _mm512_set1_ps(sa[i * groups_h + g] * ws);
          for (int j = 0; j < BN; j += 16) {
            const int off = i * BN + j;
            _mm512_store_ps(accum + off, _mm512_fmadd_ps(_mm512_load_ps(partial + off), vsc, _mm512_load_ps(accum + off)));
          }
        }
      }
      for (int i = 0; i < rows; ++i) {
        BF* dst_row = tk.is_shared
            ? (s_gu_p + (row_local + i) * s_n13 + col)
            : (r_gu_p + (tk.row_off + row_local + i) * r_n13 + col);
        for (int j = 0; j < BN; ++j) dst_row[j] = BF(accum[i * BN + j]);
      }
    }
    if (used_amx) at::native::cpublas::brgemm_release();
  }

  auto r_aq = at::empty({n_local_routed, r_inter}, q.options());
  auto r_as = at::empty({n_local_routed, r_groups_i}, scales.options());
  for (int64_t r0 = 0; r0 < n_local_routed; r0 += 64) {
    const int64_t r1 = std::min<int64_t>(r0 + 64, n_local_routed);
    auto [aq, as] = act_quant(r_gu.slice(0, r0, r1));
    r_aq.slice(0, r0, r1).copy_(aq);
    r_as.slice(0, r0, r1).copy_(as);
  }
  auto [s_aq, s_as] = act_quant(s_gu);

  const auto* r_aq_p = reinterpret_cast<const uint8_t*>(r_aq.const_data_ptr<at::Float8_e4m3fn>());
  const float* r_as_p = r_as.const_data_ptr<float>();
  const auto* s_aq_p = reinterpret_cast<const uint8_t*>(s_aq.const_data_ptr<at::Float8_e4m3fn>());
  const float* s_as_p = s_as.const_data_ptr<float>();

  auto parts_f = at::empty({n_local_routed, h}, scales.options());
  auto shared_f = at::empty({m, h}, scales.options());
  float* parts_ptr = parts_f.data_ptr<float>();
  float* shared_ptr = shared_f.data_ptr<float>();

  const int64_t n_w2 = static_cast<int64_t>(work2.size());
  #pragma omp parallel num_threads(moe_nt)
  {
    bool used_amx = false;
    alignas(64) BF atile[BM * BK], btile[BK * BN];
    alignas(64) float partial[BM * BN], accum[BM * BN];
    #pragma omp for schedule(dynamic, 4)
    for (int64_t idx = 0; idx < n_w2; ++idx) {
      const auto& wi = work2[idx];
      const auto& tk = tasks[wi.task_idx];
      const int64_t row_local = wi.m_tile * BM, col = wi.n_tile * BN;
      const int rows = static_cast<int>(std::min<int64_t>(BM, tk.m - row_local));
      const uint8_t* a = tk.is_shared ? (s_aq_p + row_local * s_inter) : (r_aq_p + (tk.row_off + row_local) * r_inter);
      const float* sa = tk.is_shared ? (s_as_p + row_local * s_groups_i) : (r_as_p + (tk.row_off + row_local) * r_groups_i);
      std::fill_n(accum, rows * BN, 0.f);
      for (int64_t g = 0; g < tk.groups_i; ++g) {
        for (int i = 0; i < rows; ++i) decode_vec(a + i * tk.inter + g * BK, atile + i * BK, BK);
        for (int pair = 0; pair < BK / 2; ++pair)
          for (int sub = 0; sub < BN; sub += 32)
            decode_vec(tk.w2 + (col + sub) * tk.inter + g * BK * 32 + pair * 64, btile + pair * BN * 2 + sub * 2, 64);
        if (rows <= 4) {
          dpbf16_tile_small_m(rows, atile, btile, partial);
        } else {
          used_amx = true;
          at::native::cpublas::brgemm(rows, BN, BK, BK, BN, BN, false, atile, btile, partial);
        }
        const float ws = tk.s2[(col / BK) * tk.groups_i + g];
        for (int i = 0; i < rows; ++i) {
          const __m512 vsc = _mm512_set1_ps(sa[i * tk.groups_i + g] * ws);
          for (int j = 0; j < BN; j += 16) {
            const int off = i * BN + j;
            _mm512_store_ps(accum + off, _mm512_fmadd_ps(_mm512_load_ps(partial + off), vsc, _mm512_load_ps(accum + off)));
          }
        }
      }
      for (int i = 0; i < rows; ++i) {
        const int64_t global_r = tk.row_off + row_local + i;
        float* dst_row = tk.is_shared
            ? (shared_ptr + (row_local + i) * h + col)
            : (parts_ptr + global_r * h + col);
        const float rw = scale_for_row[global_r];
        for (int j = 0; j < BN; ++j) dst_row[j] = accum[i * BN + j] * rw;
      }
    }
    if (used_amx) at::native::cpublas::brgemm_release();
  }

  // Sum local routed experts + local shared slice into local_sum[m, h]
  auto local_sum = shared_f.clone();
  float* ls_ptr = local_sum.data_ptr<float>();
  for (int64_t r = 0; r < n_local_routed; ++r) {
    const int64_t tok = tok_for_row[r];
    float* dst = ls_ptr + tok * h;
    const float* src = parts_ptr + r * h;
    for (int64_t j = 0; j < h; j += 16) {
      _mm512_storeu_ps(dst + j, _mm512_add_ps(_mm512_loadu_ps(dst + j), _mm512_loadu_ps(src + j)));
    }
  }
  shm_allreduce_fp32_inplace(ls_ptr, m * h);

  auto out = at::empty({m, h}, x.options());
  BF* out_ptr = out.data_ptr<BF>();
  for (int64_t i = 0; i < m * h; ++i) out_ptr[i] = BF(ls_ptr[i]);
  return out;
}


// ── Opt-in Group-128 W8A8 INT8 AMX (TDPBSSD) MoE (1x128 act & weight scales, zero decode_vec) ──
Tensor pack_int8_vnni4_2d(const Tensor& w) {
  TORCH_CHECK(w.is_contiguous() && w.scalar_type() == at::kChar && w.dim() == 2);
  const int64_t N = w.size(0), K_in = w.size(1);
  TORCH_CHECK(N % BN == 0 && K_in % 4 == 0);
  auto out = at::empty({N / BN, K_in / 4, BN, 4}, w.options());
  const int8_t* src = w.const_data_ptr<int8_t>();
  int8_t* dst = out.data_ptr<int8_t>();
  #pragma omp parallel for schedule(static)
  for (int64_t nb = 0; nb < N / BN; ++nb) {
    int8_t* d_tile = dst + nb * (K_in * BN);
    for (int64_t k4 = 0; k4 < K_in / 4; ++k4) {
      int8_t* d_row = d_tile + k4 * (BN * 4);
      for (int n = 0; n < BN; ++n) {
        const int8_t* s = src + (nb * BN + n) * K_in + k4 * 4;
        d_row[n * 4 + 0] = s[0]; d_row[n * 4 + 1] = s[1];
        d_row[n * 4 + 2] = s[2]; d_row[n * 4 + 3] = s[3];
      }
    }
  }
  return out;
}

Tensor pack_int8_vnni4_3d(const Tensor& w) {
  TORCH_CHECK(w.is_contiguous() && w.scalar_type() == at::kChar && w.dim() == 3);
  const int64_t num_e = w.size(0), N = w.size(1), K_in = w.size(2);
  TORCH_CHECK(N % BN == 0 && K_in % 4 == 0);
  auto out = at::empty({num_e, N / BN, K_in / 4, BN, 4}, w.options());
  const int8_t* src = w.const_data_ptr<int8_t>();
  int8_t* dst = out.data_ptr<int8_t>();
  #pragma omp parallel for schedule(static)
  for (int64_t e = 0; e < num_e; ++e) {
    const int8_t* se = src + e * N * K_in;
    int8_t* de = dst + e * N * K_in;
    for (int64_t nb = 0; nb < N / BN; ++nb) {
      int8_t* d_tile = de + nb * (K_in * BN);
      for (int64_t k4 = 0; k4 < K_in / 4; ++k4) {
        int8_t* d_row = d_tile + k4 * (BN * 4);
        for (int n = 0; n < BN; ++n) {
          const int8_t* s = se + (nb * BN + n) * K_in + k4 * 4;
          d_row[n * 4 + 0] = s[0]; d_row[n * 4 + 1] = s[1];
          d_row[n * 4 + 2] = s[2]; d_row[n * 4 + 3] = s[3];
        }
      }
    }
  }
  return out;
}

inline void quant_bf16_to_int8_g128(const BF* x, int8_t* q, float* scales, int64_t m, int64_t k) {
  const int64_t ng = k / BK;
  const __m512 vabs = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
  const __m512 vlo = _mm512_set1_ps(-127.0f), vhi = _mm512_set1_ps(127.0f);
  for (int64_t r = 0; r < m; ++r) {
    for (int64_t g = 0; g < ng; ++g) {
      const BF* xg = x + r * k + g * BK;
      int8_t* qg = q + r * k + g * BK;
      __m512 vamax = _mm512_set1_ps(1e-8f);
      for (int j = 0; j < BK; j += 16) {
        __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xg + j));
        __m512 fv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bv), 16));
        vamax = _mm512_max_ps(vamax, _mm512_and_ps(fv, vabs));
      }
      const float amax = _mm512_reduce_max_ps(vamax);
      scales[r * ng + g] = amax / 127.0f;
      const __m512 vinv = _mm512_set1_ps(127.0f / amax);
      for (int j = 0; j < BK; j += 16) {
        __m256i bv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xg + j));
        __m512 fv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(bv), 16));
        __m512 sv = _mm512_min_ps(vhi, _mm512_max_ps(vlo, _mm512_mul_ps(fv, vinv)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(qg + j), _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(sv)));
      }
    }
  }
}

inline void clamped_silu_quant_int8_g128(const BF* gu, int8_t* aq, float* as, int64_t rows, int64_t inter) {
  const int64_t ng = inter / BK;
  const __m512 vlo = _mm512_set1_ps(-127.0f), vhi = _mm512_set1_ps(127.0f);
  const __m512 v7 = _mm512_set1_ps(7.0f), vm7 = _mm512_set1_ps(-7.0f);
  const __m512 v1 = _mm512_set1_ps(1.0f), vneg = _mm512_set1_ps(-0.0f);
  const __m512 vabs = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
  #pragma omp parallel for if(rows >= 8) schedule(static)
  for (int64_t r = 0; r < rows; ++r) {
    const BF* g_ptr = gu + r * (2 * inter);
    const BF* u_ptr = g_ptr + inter;
    for (int64_t g = 0; g < ng; ++g) {
      alignas(64) float tmp[BK];
      __m512 vamax = _mm512_set1_ps(1e-8f);
      const int64_t base = g * BK;
      for (int j = 0; j < BK; j += 16) {
        __m512 gv = _mm512_min_ps(bf16_load16(g_ptr + base + j), v7);
        __m512 uv = _mm512_max_ps(vm7, _mm512_min_ps(v7, bf16_load16(u_ptr + base + j)));
        __m512 y = _mm512_mul_ps(_mm512_div_ps(gv, _mm512_add_ps(v1, exp512_ps(_mm512_xor_ps(gv, vneg)))), uv);
        _mm512_store_ps(tmp + j, y);
        vamax = _mm512_max_ps(vamax, _mm512_and_ps(y, vabs));
      }
      const float amax = _mm512_reduce_max_ps(vamax);
      as[r * ng + g] = amax / 127.0f;
      const __m512 vinv = _mm512_set1_ps(127.0f / amax);
      int8_t* dst = aq + r * inter + base;
      for (int j = 0; j < BK; j += 16) {
        __m512 sv = _mm512_min_ps(vhi, _mm512_max_ps(vlo, _mm512_mul_ps(_mm512_load_ps(tmp + j), vinv)));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + j), _mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(sv)));
      }
    }
  }
}

Tensor moe_parexp_int8_g128(
    const Tensor& x, const Tensor& router, const Tensor& bias,
    const Tensor& w13, const Tensor& s13, const Tensor& w2, const Tensor& s2,
    const Tensor& sw13, const Tensor& ss13, const Tensor& sw2, const Tensor& ss2) {
  const int64_t m = x.size(0), h = x.size(1);
  const int64_t inter = w2.size(2) * 4;
  const int64_t n13 = 2 * inter;
  const int64_t gh = h / BK, gi = inter / BK;
  if (!m) return at::empty_like(x);

  auto [weights, ids] = route(x, router, bias);
  auto q_tok = at::empty({m, h}, x.options().dtype(at::kChar));
  auto sc_tok = at::empty({m, gh}, x.options().dtype(at::kFloat));
  quant_bf16_to_int8_g128(x.const_data_ptr<BF>(), q_tok.data_ptr<int8_t>(), sc_tok.data_ptr<float>(), m, h);

  std::array<int64_t, E + 1> offsets{};
  const auto* id = ids.const_data_ptr<int32_t>();
  const int64_t n_routed = ids.numel();
  for (int64_t n = 0; n < n_routed; ++n) ++offsets[id[n] + 1];
  for (int e = 0; e < E; ++e) offsets[e + 1] += offsets[e];
  auto cursors = offsets;

  const int64_t total_rows = n_routed + m;
  std::vector<int64_t> slot_for_row(n_routed);
  std::vector<float> rw_for_row(total_rows);
  auto all_q = at::empty({total_rows, h}, q_tok.options());
  auto all_sc = at::empty({total_rows, gh}, sc_tok.options());

  const int8_t* q_src = q_tok.const_data_ptr<int8_t>();
  const float* sc_src = sc_tok.const_data_ptr<float>();
  const float* w_flat = weights.const_data_ptr<float>();
  int8_t* q_dst = all_q.data_ptr<int8_t>();
  float* sc_dst = all_sc.data_ptr<float>();

  for (int64_t n = 0; n < n_routed; ++n) {
    const int64_t dst = cursors[id[n]]++;
    const int64_t tok = n / K;
    slot_for_row[dst] = n;
    rw_for_row[dst] = w_flat[n];
    std::memcpy(q_dst + dst * h, q_src + tok * h, h);
    std::memcpy(sc_dst + dst * gh, sc_src + tok * gh, gh * sizeof(float));
  }
  std::memcpy(q_dst + n_routed * h, q_src, m * h);
  std::memcpy(sc_dst + n_routed * gh, sc_src, m * gh * sizeof(float));
  // Matches glm5_ops.cpp route() contract: weights are normalized (no 2.5x yet);
  // shared gets 1/2.5 here and final sum multiplies everything by 2.5f -> routed*2.5 + shared*1.0!
  const float inv_scale = static_cast<float>(1.0 / 2.5);
  for (int64_t r = 0; r < m; ++r) rw_for_row[n_routed + r] = inv_scale;

  const int8_t* w13_base = w13.const_data_ptr<int8_t>();
  const float* s13_base = s13.const_data_ptr<float>();
  const int8_t* w2_base = w2.const_data_ptr<int8_t>();
  const float* s2_base = s2.const_data_ptr<float>();
  const int64_t w13_stride = n13 * h, s13_stride = n13 * gh;
  const int64_t w2_stride = h * inter, s2_stride = h * gi;

  struct I8Task { int64_t row_off, m, mt; const int8_t* w13; const float* s13; const int8_t* w2; const float* s2; bool is_shared; };
  std::vector<I8Task> tasks;
  tasks.reserve(std::min<int64_t>(n_routed, E) + 1);
  for (int e = 0; e < E; ++e) {
    const int64_t lo = offsets[e], hi = offsets[e + 1];
    if (hi == lo) continue;
    const int64_t em = hi - lo;
    tasks.push_back(I8Task{lo, em, (em + BM - 1) / BM, w13_base + e * w13_stride, s13_base + e * s13_stride,
                           w2_base + e * w2_stride, s2_base + e * s2_stride, false});
  }
  tasks.push_back(I8Task{n_routed, m, (m + BM - 1) / BM, sw13.const_data_ptr<int8_t>(), ss13.const_data_ptr<float>(),
                         sw2.const_data_ptr<int8_t>(), ss2.const_data_ptr<float>(), true});

  const int64_t nt13 = n13 / BN, nt2 = h / BN;
  struct WorkItem { int32_t ti, mt, nt; };
  std::vector<WorkItem> work13, work2;
  work13.reserve(tasks.size() * nt13);
  work2.reserve(tasks.size() * nt2);
  for (int32_t ti = 0; ti < static_cast<int32_t>(tasks.size()); ++ti) {
    for (int32_t mt = 0; mt < static_cast<int32_t>(tasks[ti].mt); ++mt) {
      for (int32_t nt = 0; nt < static_cast<int32_t>(nt13); ++nt) work13.push_back({ti, mt, nt});
      for (int32_t nt = 0; nt < static_cast<int32_t>(nt2); ++nt) work2.push_back({ti, mt, nt});
    }
  }

  const int moe_nt = select_moe_threads(m);
  auto gate_up = at::empty({total_rows, n13}, x.options());
  BF* gu_ptr = gate_up.data_ptr<BF>();
  const int64_t n_w13 = static_cast<int64_t>(work13.size());
  #pragma omp parallel num_threads(moe_nt)
  {
    alignas(64) int8_t atile[BM * BK];
    alignas(64) int32_t c_i32[BM * BN];
    alignas(64) float accum[BM * BN];
    #pragma omp for schedule(static)
    for (int64_t idx = 0; idx < n_w13; ++idx) {
      const auto& wi = work13[idx];
      const auto& tk = tasks[wi.ti];
      const int64_t row_local = wi.mt * BM, col = wi.nt * BN;
      const int rows = static_cast<int>(std::min<int64_t>(BM, tk.m - row_local));
      const int8_t* a = q_dst + (tk.row_off + row_local) * h;
      const float* sa = sc_dst + (tk.row_off + row_local) * gh;
      const int8_t* b_tile = tk.w13 + wi.nt * (h * BN);
      const float* s_tile = tk.s13 + wi.nt * (gh * BN);
      std::fill_n(accum, rows * BN, 0.f);
      for (int64_t g = 0; g < gh; ++g) {
        for (int i = 0; i < rows; ++i) std::memcpy(atile + i * BK, a + i * h + g * BK, BK);
        at::native::cpublas::brgemm(rows, BN, BK, BK, BN, BN, false, atile, b_tile + g * (BK * BN), c_i32, true);
        const float* ws = s_tile + g * BN;
        for (int i = 0; i < rows; ++i) {
          const __m512 vsa = _mm512_set1_ps(sa[i * gh + g]);
          for (int j = 0; j < BN; j += 16) {
            const int off = i * BN + j;
            __m512 cf = _mm512_cvtepi32_ps(_mm512_load_si512(c_i32 + off));
            __m512 sc = _mm512_mul_ps(vsa, _mm512_loadu_ps(ws + j));
            _mm512_store_ps(accum + off, _mm512_fmadd_ps(cf, sc, _mm512_load_ps(accum + off)));
          }
        }
      }
      for (int i = 0; i < rows; ++i) {
        BF* dst_row = gu_ptr + (tk.row_off + row_local + i) * n13 + col;
        for (int j = 0; j < BN; j += 16) {
          _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_row + j), (__m256i)_mm512_cvtneps_pbh(_mm512_load_ps(accum + i * BN + j)));
        }
      }
    }
    at::native::cpublas::brgemm_release(true);
  }

  auto all_aq = at::empty({total_rows, inter}, q_tok.options());
  auto all_as = at::empty({total_rows, gi}, sc_tok.options());
  clamped_silu_quant_int8_g128(gu_ptr, all_aq.data_ptr<int8_t>(), all_as.data_ptr<float>(), total_rows, inter);

  const int8_t* aq_ptr = all_aq.const_data_ptr<int8_t>();
  const float* as_ptr = all_as.const_data_ptr<float>();
  auto parts_f = at::empty({n_routed, h}, sc_tok.options());
  auto shared_f = at::empty({m, h}, sc_tok.options());
  float* parts_ptr = parts_f.data_ptr<float>();
  float* shared_ptr = shared_f.data_ptr<float>();

  const int64_t n_w2 = static_cast<int64_t>(work2.size());
  #pragma omp parallel num_threads(moe_nt)
  {
    alignas(64) int8_t atile[BM * BK];
    alignas(64) int32_t c_i32[BM * BN];
    alignas(64) float accum[BM * BN];
    #pragma omp for schedule(static)
    for (int64_t idx = 0; idx < n_w2; ++idx) {
      const auto& wi = work2[idx];
      const auto& tk = tasks[wi.ti];
      const int64_t row_local = wi.mt * BM, col = wi.nt * BN;
      const int rows = static_cast<int>(std::min<int64_t>(BM, tk.m - row_local));
      const int8_t* a = aq_ptr + (tk.row_off + row_local) * inter;
      const float* sa = as_ptr + (tk.row_off + row_local) * gi;
      const int8_t* b_tile = tk.w2 + wi.nt * (inter * BN);
      const float* s_tile = tk.s2 + wi.nt * (gi * BN);
      std::fill_n(accum, rows * BN, 0.f);
      for (int64_t g = 0; g < gi; ++g) {
        for (int i = 0; i < rows; ++i) std::memcpy(atile + i * BK, a + i * inter + g * BK, BK);
        at::native::cpublas::brgemm(rows, BN, BK, BK, BN, BN, false, atile, b_tile + g * (BK * BN), c_i32, true);
        const float* ws = s_tile + g * BN;
        for (int i = 0; i < rows; ++i) {
          const __m512 vsa = _mm512_set1_ps(sa[i * gi + g]);
          for (int j = 0; j < BN; j += 16) {
            const int off = i * BN + j;
            __m512 cf = _mm512_cvtepi32_ps(_mm512_load_si512(c_i32 + off));
            __m512 sc = _mm512_mul_ps(vsa, _mm512_loadu_ps(ws + j));
            _mm512_store_ps(accum + off, _mm512_fmadd_ps(cf, sc, _mm512_load_ps(accum + off)));
          }
        }
      }
      for (int i = 0; i < rows; ++i) {
        const int64_t gr = tk.row_off + row_local + i;
        const __m512 vrw = _mm512_set1_ps(rw_for_row[gr]);
        float* dst_row = tk.is_shared
            ? (shared_ptr + (row_local + i) * h + col)
            : (parts_ptr + slot_for_row[gr] * h + col);
        for (int j = 0; j < BN; j += 16) {
          _mm512_storeu_ps(dst_row + j, _mm512_mul_ps(_mm512_load_ps(accum + i * BN + j), vrw));
        }
      }
    }
    at::native::cpublas::brgemm_release(true);
  }

  auto local_sum = at::empty({m, h}, sc_tok.options());
  float* ls_ptr = local_sum.data_ptr<float>();
  for (int64_t tok = 0; tok < m; ++tok) {
    const float* sh = shared_ptr + tok * h;
    float* dst = ls_ptr + tok * h;
    for (int64_t j = 0; j < h; j += 16) {
      __m512 s = _mm512_loadu_ps(sh + j);
      for (int k = 0; k < K; ++k) s = _mm512_add_ps(s, _mm512_loadu_ps(parts_ptr + (tok * K + k) * h + j));
      _mm512_storeu_ps(dst + j, s);
    }
  }
  shm_allreduce_fp32_inplace(ls_ptr, m * h);

  auto out = at::empty({m, h}, x.options());
  BF* out_ptr = out.data_ptr<BF>();
  for (int64_t i = 0; i < m * h; ++i) out_ptr[i] = BF(ls_ptr[i] * 2.5f);
  return out;
}

// ── Native VNNI2 BF16 packing + AMX dense linear + AMX INT8-G128 dense linear + BF16 MoE + EP6 INT8-G128 MoE ──
Tensor pack_bf16_vnni2_2d(const Tensor& w) {
  TORCH_CHECK(w.is_contiguous() && w.scalar_type() == at::kBFloat16 && w.dim() == 2);
  const int64_t N = w.size(0), K_in = w.size(1);
  TORCH_CHECK(N % BN == 0 && K_in % 2 == 0);
  auto out = at::empty({N / BN, K_in / 2, BN, 2}, w.options());
  const BF* src = w.const_data_ptr<BF>();
  BF* dst = out.data_ptr<BF>();
  #pragma omp parallel for schedule(static)
  for (int64_t nb = 0; nb < N / BN; ++nb) {
    BF* d_tile = dst + nb * (K_in * BN);
    for (int64_t k2 = 0; k2 < K_in / 2; ++k2) {
      BF* d_row = d_tile + k2 * (BN * 2);
      for (int n = 0; n < BN; ++n) {
        const BF* s = src + (nb * BN + n) * K_in + k2 * 2;
        d_row[n * 2 + 0] = s[0];
        d_row[n * 2 + 1] = s[1];
      }
    }
  }
  return out;
}

Tensor pack_bf16_vnni2_3d(const Tensor& w) {
  TORCH_CHECK(w.is_contiguous() && w.scalar_type() == at::kBFloat16 && w.dim() == 3);
  const int64_t num_e = w.size(0), N = w.size(1), K_in = w.size(2);
  TORCH_CHECK(N % BN == 0 && K_in % 2 == 0);
  auto out = at::empty({num_e, N / BN, K_in / 2, BN, 2}, w.options());
  const BF* src = w.const_data_ptr<BF>();
  BF* dst = out.data_ptr<BF>();
  #pragma omp parallel for schedule(static)
  for (int64_t e = 0; e < num_e; ++e) {
    const BF* se = src + e * N * K_in;
    BF* de = dst + e * N * K_in;
    for (int64_t nb = 0; nb < N / BN; ++nb) {
      BF* d_tile = de + nb * (K_in * BN);
      for (int64_t k2 = 0; k2 < K_in / 2; ++k2) {
        BF* d_row = d_tile + k2 * (BN * 2);
        for (int n = 0; n < BN; ++n) {
          const BF* s = se + (nb * BN + n) * K_in + k2 * 2;
          d_row[n * 2 + 0] = s[0];
          d_row[n * 2 + 1] = s[1];
        }
      }
    }
  }
  return out;
}

Tensor bf16_linear_amx(const Tensor& x, const Tensor& w_vnni2) {
  TORCH_CHECK(x.is_contiguous() && x.scalar_type() == at::kBFloat16 && x.dim() == 2);
  const int64_t m = x.size(0), k = x.size(1);
  const int64_t nt_n = w_vnni2.size(0), n = nt_n * BN;
  TORCH_CHECK(w_vnni2.size(1) * 2 == k && k % BK == 0);
  auto out = at::empty({m, n}, x.options());
  if (!m) return out;
  const BF* xp = x.const_data_ptr<BF>();
  const BF* wp = w_vnni2.const_data_ptr<BF>();
  BF* yp = out.data_ptr<BF>();
  const int64_t nt_m = (m + BM - 1) / BM;
  const int64_t gk = k / BK;

  if (m <= BM) {
    // Decode path: dynamic load balancing over N tiles eliminates 192/40 SNC-3 tail imbalance
    #pragma omp parallel
    {
      bool used_amx = false;
      alignas(64) BF atile[BM * BK];
      alignas(64) float partial[BM * BN], accum[BM * BN];
      const int rows = static_cast<int>(m);
      #pragma omp for schedule(dynamic, 1)
      for (int64_t nb = 0; nb < nt_n; ++nb) {
        const int64_t col0 = nb * BN;
        const BF* b_tile = wp + nb * (k * BN);
        std::fill_n(accum, rows * BN, 0.f);
        if (rows <= 4) {
          for (int64_t g = 0; g < gk; ++g) {
            for (int i = 0; i < rows; ++i) std::memcpy(atile + i * BK, xp + i * k + g * BK, BK * sizeof(BF));
            dpbf16_tile_small_m(rows, atile, b_tile + g * (BK * BN), partial);
            for (int ij = 0; ij < rows * BN; ij += 16)
              _mm512_store_ps(accum + ij, _mm512_add_ps(_mm512_load_ps(accum + ij), _mm512_load_ps(partial + ij)));
          }
        } else {
          used_amx = true;
          at::native::cpublas::brgemm(rows, BN, k, k, BN, BN, false, xp, b_tile, accum);
        }
        for (int i = 0; i < rows; ++i) {
          BF* dst = yp + i * n + col0;
          for (int j = 0; j < BN; j += 16) bf16_store16(dst + j, _mm512_load_ps(accum + i * BN + j));
        }
      }
      if (used_amx) at::native::cpublas::brgemm_release();
    }
    return out;
  }

  // Prefill path: pass full k to oneDNN brgemm (which K-blocks internally without extra C-tile round-trips)
  const int64_t total_tiles = nt_m * nt_n;
  #pragma omp parallel
  {
    alignas(64) float accum[BM * BN];
    #pragma omp for schedule(dynamic, 1)
    for (int64_t idx = 0; idx < total_tiles; ++idx) {
      const int64_t mt = idx / nt_n, nb = idx % nt_n;
      const int64_t row0 = mt * BM, col0 = nb * BN;
      const int rows = static_cast<int>(std::min<int64_t>(BM, m - row0));
      const BF* b_tile = wp + nb * (k * BN);
      at::native::cpublas::brgemm(rows, BN, k, k, BN, BN, false, xp + row0 * k, b_tile, accum);
      for (int i = 0; i < rows; ++i) {
        BF* dst = yp + (row0 + i) * n + col0;
        for (int j = 0; j < BN; j += 16) bf16_store16(dst + j, _mm512_load_ps(accum + i * BN + j));
      }
    }
    at::native::cpublas::brgemm_release();
  }
  return out;
}

Tensor int8_g128_linear_amx(const Tensor& x, const Tensor& w_vnni4, const Tensor& ws) {
  TORCH_CHECK(x.is_contiguous() && x.scalar_type() == at::kBFloat16 && x.dim() == 2);
  const int64_t m = x.size(0), k = x.size(1);
  const int64_t nt_n = w_vnni4.size(0), n = nt_n * BN;
  const int64_t gk = k / BK;
  TORCH_CHECK(w_vnni4.size(1) * 4 == k && k % BK == 0);
  auto out = at::empty({m, n}, x.options());
  if (!m) return out;

  auto q_tok = at::empty({m, k}, x.options().dtype(at::kChar));
  auto sc_tok = at::empty({m, gk}, x.options().dtype(at::kFloat));
  const BF* x_src = x.const_data_ptr<BF>();
  int8_t* q_dst = q_tok.data_ptr<int8_t>();
  float* sc_dst = sc_tok.data_ptr<float>();
  #pragma omp parallel for if(m >= 16) schedule(static)
  for (int64_t r = 0; r < m; ++r) {
    quant_bf16_to_int8_g128(x_src + r * k, q_dst + r * k, sc_dst + r * gk, 1, k);
  }

  const int8_t* qp = q_tok.const_data_ptr<int8_t>();
  const float* sp = sc_tok.const_data_ptr<float>();
  const int8_t* wp = w_vnni4.const_data_ptr<int8_t>();
  const float* wsp = ws.const_data_ptr<float>();
  BF* yp = out.data_ptr<BF>();
  const int64_t nt_m = (m + BM - 1) / BM;
  const int64_t total_tiles = nt_m * nt_n;
  #pragma omp parallel
  {
    alignas(64) int32_t c_i32[BM * BN];
    alignas(64) float accum[BM * BN];
    #pragma omp for schedule(dynamic, 1)
    for (int64_t idx = 0; idx < total_tiles; ++idx) {
      const int64_t mt = idx / nt_n, nb = idx % nt_n;
      const int64_t row0 = mt * BM, col0 = nb * BN;
      const int rows = static_cast<int>(std::min<int64_t>(BM, m - row0));
      const int8_t* a = qp + row0 * k;
      const float* sa = sp + row0 * gk;
      const int8_t* b_tile = wp + nb * (k * BN);
      const float* s_tile = wsp + nb * (gk * BN);
      std::fill_n(accum, rows * BN, 0.f);
      for (int64_t g = 0; g < gk; ++g) {
        // Direct strided lda=k eliminates per-group atile memcpy
        at::native::cpublas::brgemm(rows, BN, BK, k, BN, BN, false, a + g * BK, b_tile + g * (BK * BN), c_i32, true);
        const float* wsg = s_tile + g * BN;
        for (int i = 0; i < rows; ++i) {
          const __m512 vsa = _mm512_set1_ps(sa[i * gk + g]);
          for (int j = 0; j < BN; j += 16) {
            const int off = i * BN + j;
            __m512 cf = _mm512_cvtepi32_ps(_mm512_load_si512(c_i32 + off));
            __m512 sc = _mm512_mul_ps(vsa, _mm512_loadu_ps(wsg + j));
            _mm512_store_ps(accum + off, _mm512_fmadd_ps(cf, sc, _mm512_load_ps(accum + off)));
          }
        }
      }
      for (int i = 0; i < rows; ++i) {
        BF* dst = yp + (row0 + i) * n + col0;
        for (int j = 0; j < BN; j += 16) bf16_store16(dst + j, _mm512_load_ps(accum + i * BN + j));
      }
    }
    at::native::cpublas::brgemm_release(true);
  }
  return out;
}

Tensor moe_parexp_bf16(
    const Tensor& x, const Tensor& router, const Tensor& bias,
    const Tensor& w13, const Tensor& w2, const Tensor& sw13, const Tensor& sw2) {
  const int64_t m = x.size(0), h = x.size(1);
  const int64_t inter = w2.size(2) * 2;
  const int64_t n13 = 2 * inter;
  if (!m) return at::empty_like(x);

  auto [weights, ids] = route(x, router, bias);
  std::array<int64_t, E + 1> offsets{};
  const auto* id = ids.const_data_ptr<int32_t>();
  const int64_t n_routed = ids.numel();
  for (int64_t n = 0; n < n_routed; ++n) ++offsets[id[n] + 1];
  for (int e = 0; e < E; ++e) offsets[e + 1] += offsets[e];
  auto cursors = offsets;

  const int64_t total_rows = n_routed + m;
  std::vector<int64_t> slot_for_row(n_routed);
  std::vector<float> rw_for_row(total_rows);
  auto all_x = at::empty({total_rows, h}, x.options());
  const BF* x_src = x.const_data_ptr<BF>();
  const float* w_flat = weights.const_data_ptr<float>();
  BF* x_dst = all_x.data_ptr<BF>();

  for (int64_t n = 0; n < n_routed; ++n) {
    const int64_t dst = cursors[id[n]]++;
    const int64_t tok = n / K;
    slot_for_row[dst] = n;
    rw_for_row[dst] = w_flat[n];
    std::memcpy(x_dst + dst * h, x_src + tok * h, h * sizeof(BF));
  }
  std::memcpy(x_dst + n_routed * h, x_src, m * h * sizeof(BF));
  const float inv_scale = static_cast<float>(1.0 / 2.5);
  for (int64_t r = 0; r < m; ++r) rw_for_row[n_routed + r] = inv_scale;

  const BF* w13_base = w13.const_data_ptr<BF>();
  const BF* w2_base = w2.const_data_ptr<BF>();
  const int64_t w13_stride = n13 * h, w2_stride = h * inter;

  struct BfTask { int64_t row_off, m, mt; const BF* w13; const BF* w2; bool is_shared; };
  std::vector<BfTask> tasks;
  tasks.reserve(std::min<int64_t>(n_routed, E) + 1);
  for (int e = 0; e < E; ++e) {
    const int64_t lo = offsets[e], hi = offsets[e + 1];
    if (hi == lo) continue;
    const int64_t em = hi - lo;
    tasks.push_back(BfTask{lo, em, (em + BM - 1) / BM, w13_base + e * w13_stride, w2_base + e * w2_stride, false});
  }
  tasks.push_back(BfTask{n_routed, m, (m + BM - 1) / BM, sw13.const_data_ptr<BF>(), sw2.const_data_ptr<BF>(), true});

  const int64_t nt13 = n13 / BN, nt2 = h / BN;
  struct WorkItem { int32_t ti, mt, nt; };
  std::vector<WorkItem> work13, work2;
  work13.reserve(tasks.size() * nt13);
  work2.reserve(tasks.size() * nt2);
  for (int32_t ti = 0; ti < static_cast<int32_t>(tasks.size()); ++ti) {
    for (int32_t mt = 0; mt < static_cast<int32_t>(tasks[ti].mt); ++mt) {
      for (int32_t nt = 0; nt < static_cast<int32_t>(nt13); ++nt) work13.push_back({ti, mt, nt});
      for (int32_t nt = 0; nt < static_cast<int32_t>(nt2); ++nt) work2.push_back({ti, mt, nt});
    }
  }

  const int moe_nt = select_moe_threads(m);
  auto gate_up = at::empty({total_rows, n13}, x.options());
  BF* gu_ptr = gate_up.data_ptr<BF>();
  const int64_t gh = h / BK, gi = inter / BK;
  const int64_t n_w13 = static_cast<int64_t>(work13.size());
  #pragma omp parallel num_threads(moe_nt)
  {
    bool used_amx = false;
    alignas(64) BF atile[BM * BK];
    alignas(64) float partial[BM * BN], accum[BM * BN];
    #pragma omp for schedule(static)
    for (int64_t idx = 0; idx < n_w13; ++idx) {
      const auto& wi = work13[idx];
      const auto& tk = tasks[wi.ti];
      const int64_t row_local = wi.mt * BM, col = wi.nt * BN;
      const int rows = static_cast<int>(std::min<int64_t>(BM, tk.m - row_local));
      const BF* a = x_dst + (tk.row_off + row_local) * h;
      const BF* b_tile = tk.w13 + wi.nt * (h * BN);
      std::fill_n(accum, rows * BN, 0.f);
      if (rows <= 4) {
        for (int64_t g = 0; g < gh; ++g) {
          for (int i = 0; i < rows; ++i) std::memcpy(atile + i * BK, a + i * h + g * BK, BK * sizeof(BF));
          dpbf16_tile_small_m(rows, atile, b_tile + g * (BK * BN), partial);
          for (int ij = 0; ij < rows * BN; ij += 16)
            _mm512_store_ps(accum + ij, _mm512_add_ps(_mm512_load_ps(accum + ij), _mm512_load_ps(partial + ij)));
        }
      } else {
        used_amx = true;
        at::native::cpublas::brgemm(rows, BN, h, h, BN, BN, false, a, b_tile, accum);
      }
      for (int i = 0; i < rows; ++i) {
        BF* dst_row = gu_ptr + (tk.row_off + row_local + i) * n13 + col;
        for (int j = 0; j < BN; j += 16) bf16_store16(dst_row + j, _mm512_load_ps(accum + i * BN + j));
      }
    }
    if (used_amx) at::native::cpublas::brgemm_release();
  }

  auto act = at::empty({total_rows, inter}, x.options());
  BF* act_ptr = act.data_ptr<BF>();
  const __m512 v7 = _mm512_set1_ps(7.0f), vm7 = _mm512_set1_ps(-7.0f);
  const __m512 v1 = _mm512_set1_ps(1.0f), vneg = _mm512_set1_ps(-0.0f);
  #pragma omp parallel for if(total_rows >= 8) num_threads(moe_nt) schedule(static)
  for (int64_t r = 0; r < total_rows; ++r) {
    const BF* gp = gu_ptr + r * n13;
    const BF* up = gp + inter;
    BF* dst = act_ptr + r * inter;
    for (int64_t j = 0; j < inter; j += 16) {
      __m512 gv = _mm512_min_ps(bf16_load16(gp + j), v7);
      __m512 uv = _mm512_max_ps(vm7, _mm512_min_ps(v7, bf16_load16(up + j)));
      __m512 y = _mm512_mul_ps(_mm512_div_ps(gv, _mm512_add_ps(v1, exp512_ps(_mm512_xor_ps(gv, vneg)))), uv);
      bf16_store16(dst + j, y);
    }
  }

  auto parts_f = at::empty({n_routed, h}, x.options().dtype(at::kFloat));
  auto shared_f = at::empty({m, h}, x.options().dtype(at::kFloat));
  float* parts_ptr = parts_f.data_ptr<float>();
  float* shared_ptr = shared_f.data_ptr<float>();

  const int64_t n_w2 = static_cast<int64_t>(work2.size());
  #pragma omp parallel num_threads(moe_nt)
  {
    bool used_amx = false;
    alignas(64) BF atile[BM * BK];
    alignas(64) float partial[BM * BN], accum[BM * BN];
    #pragma omp for schedule(static)
    for (int64_t idx = 0; idx < n_w2; ++idx) {
      const auto& wi = work2[idx];
      const auto& tk = tasks[wi.ti];
      const int64_t row_local = wi.mt * BM, col = wi.nt * BN;
      const int rows = static_cast<int>(std::min<int64_t>(BM, tk.m - row_local));
      const BF* a = act_ptr + (tk.row_off + row_local) * inter;
      const BF* b_tile = tk.w2 + wi.nt * (inter * BN);
      std::fill_n(accum, rows * BN, 0.f);
      if (rows <= 4) {
        for (int64_t g = 0; g < gi; ++g) {
          for (int i = 0; i < rows; ++i) std::memcpy(atile + i * BK, a + i * inter + g * BK, BK * sizeof(BF));
          dpbf16_tile_small_m(rows, atile, b_tile + g * (BK * BN), partial);
          for (int ij = 0; ij < rows * BN; ij += 16)
            _mm512_store_ps(accum + ij, _mm512_add_ps(_mm512_load_ps(accum + ij), _mm512_load_ps(partial + ij)));
        }
      } else {
        used_amx = true;
        at::native::cpublas::brgemm(rows, BN, inter, inter, BN, BN, false, a, b_tile, accum);
      }
      for (int i = 0; i < rows; ++i) {
        const int64_t gr = tk.row_off + row_local + i;
        const __m512 vrw = _mm512_set1_ps(rw_for_row[gr]);
        float* dst_row = tk.is_shared
            ? (shared_ptr + (row_local + i) * h + col)
            : (parts_ptr + slot_for_row[gr] * h + col);
        for (int j = 0; j < BN; j += 16)
          _mm512_storeu_ps(dst_row + j, _mm512_mul_ps(_mm512_load_ps(accum + i * BN + j), vrw));
      }
    }
    if (used_amx) at::native::cpublas::brgemm_release();
  }

  auto local_sum = at::empty({m, h}, x.options().dtype(at::kFloat));
  float* ls_ptr = local_sum.data_ptr<float>();
  for (int64_t tok = 0; tok < m; ++tok) {
    const float* sh = shared_ptr + tok * h;
    float* dst = ls_ptr + tok * h;
    for (int64_t j = 0; j < h; j += 16) {
      __m512 s = _mm512_loadu_ps(sh + j);
      for (int k = 0; k < K; ++k) s = _mm512_add_ps(s, _mm512_loadu_ps(parts_ptr + (tok * K + k) * h + j));
      _mm512_storeu_ps(dst + j, s);
    }
  }
  shm_allreduce_fp32_inplace(ls_ptr, m * h);

  auto out = at::empty({m, h}, x.options());
  BF* out_ptr = out.data_ptr<BF>();
  for (int64_t i = 0; i < m * h; ++i) out_ptr[i] = BF(ls_ptr[i] * 2.5f);
  return out;
}

Tensor moe_parexp_int8_g128_ep(
    const Tensor& x, const Tensor& router, const Tensor& bias,
    const Tensor& w13, const Tensor& s13, const Tensor& w2, const Tensor& s2,
    const Tensor& sw13, const Tensor& ss13, const Tensor& sw2, const Tensor& ss2,
    int64_t expert_lo, int64_t expert_hi) {
  const int64_t m = x.size(0), h = x.size(1);
  const int64_t r_inter = w2.size(2) * 4, s_inter = sw2.size(1) * 4;
  const int64_t r_n13 = 2 * r_inter, s_n13 = 2 * s_inter;
  const int64_t gh = h / BK, r_gi = r_inter / BK, s_gi = s_inter / BK;
  if (!m) return at::empty_like(x);

  auto [weights, ids] = route(x, router, bias);
  auto q_tok = at::empty({m, h}, x.options().dtype(at::kChar));
  auto sc_tok = at::empty({m, gh}, x.options().dtype(at::kFloat));
  quant_bf16_to_int8_g128(x.const_data_ptr<BF>(), q_tok.data_ptr<int8_t>(), sc_tok.data_ptr<float>(), m, h);

  const int64_t n_local_e = expert_hi - expert_lo;
  std::vector<int64_t> offsets(n_local_e + 1, 0);
  const auto* id = ids.const_data_ptr<int32_t>();
  const int64_t n_total_routed = ids.numel();
  for (int64_t n = 0; n < n_total_routed; ++n) {
    const int64_t e = id[n];
    if (e >= expert_lo && e < expert_hi) ++offsets[e - expert_lo + 1];
  }
  for (int64_t le = 0; le < n_local_e; ++le) offsets[le + 1] += offsets[le];
  auto cursors = offsets;

  const int64_t n_local_routed = offsets[n_local_e];
  const int64_t total_rows = n_local_routed + m;
  std::vector<int64_t> tok_for_row(n_local_routed);
  std::vector<float> rw_for_row(total_rows);
  auto all_q = at::empty({total_rows, h}, q_tok.options());
  auto all_sc = at::empty({total_rows, gh}, sc_tok.options());

  const int8_t* q_src = q_tok.const_data_ptr<int8_t>();
  const float* sc_src = sc_tok.const_data_ptr<float>();
  const float* w_flat = weights.const_data_ptr<float>();
  int8_t* q_dst = all_q.data_ptr<int8_t>();
  float* sc_dst = all_sc.data_ptr<float>();

  for (int64_t n = 0; n < n_total_routed; ++n) {
    const int64_t e = id[n];
    if (e < expert_lo || e >= expert_hi) continue;
    const int64_t dst = cursors[e - expert_lo]++;
    const int64_t tok = n / K;
    tok_for_row[dst] = tok;
    rw_for_row[dst] = w_flat[n];
    std::memcpy(q_dst + dst * h, q_src + tok * h, h);
    std::memcpy(sc_dst + dst * gh, sc_src + tok * gh, gh * sizeof(float));
  }
  std::memcpy(q_dst + n_local_routed * h, q_src, m * h);
  std::memcpy(sc_dst + n_local_routed * gh, sc_src, m * gh * sizeof(float));
  const float inv_scale = static_cast<float>(1.0 / 2.5);
  for (int64_t r = 0; r < m; ++r) rw_for_row[n_local_routed + r] = inv_scale;

  const int8_t* w13_base = w13.const_data_ptr<int8_t>();
  const float* s13_base = s13.const_data_ptr<float>();
  const int8_t* w2_base = w2.const_data_ptr<int8_t>();
  const float* s2_base = s2.const_data_ptr<float>();
  const int64_t w13_stride = r_n13 * h, s13_stride = r_n13 * gh;
  const int64_t w2_stride = h * r_inter, s2_stride = h * r_gi;

  struct EpI8Task {
    int64_t row_off, m, mt, inter, n13, gi;
    const int8_t *w13, *w2;
    const float *s13, *s2;
    bool is_shared;
  };
  std::vector<EpI8Task> tasks;
  tasks.reserve(n_local_e + 1);
  for (int64_t le = 0; le < n_local_e; ++le) {
    const int64_t lo = offsets[le], hi = offsets[le + 1];
    if (hi == lo) continue;
    const int64_t em = hi - lo;
    tasks.push_back(EpI8Task{lo, em, (em + BM - 1) / BM, r_inter, r_n13, r_gi,
                             w13_base + le * w13_stride, w2_base + le * w2_stride,
                             s13_base + le * s13_stride, s2_base + le * s2_stride, false});
  }
  tasks.push_back(EpI8Task{n_local_routed, m, (m + BM - 1) / BM, s_inter, s_n13, s_gi,
                           sw13.const_data_ptr<int8_t>(), sw2.const_data_ptr<int8_t>(),
                           ss13.const_data_ptr<float>(), ss2.const_data_ptr<float>(), true});

  struct WorkItem { int32_t ti, mt, nt; };
  std::vector<WorkItem> work13, work2;
  const int64_t nt2 = h / BN;
  for (int32_t ti = 0; ti < static_cast<int32_t>(tasks.size()); ++ti) {
    const int64_t nt13_t = tasks[ti].n13 / BN;
    for (int32_t mt = 0; mt < static_cast<int32_t>(tasks[ti].mt); ++mt) {
      for (int32_t nt = 0; nt < static_cast<int32_t>(nt13_t); ++nt) work13.push_back({ti, mt, nt});
      for (int32_t nt = 0; nt < static_cast<int32_t>(nt2); ++nt) work2.push_back({ti, mt, nt});
    }
  }

  const int moe_nt = select_moe_threads(m);
  auto r_gu = at::empty({n_local_routed, r_n13}, x.options());
  auto s_gu = at::empty({m, s_n13}, x.options());
  BF* r_gu_p = r_gu.data_ptr<BF>();
  BF* s_gu_p = s_gu.data_ptr<BF>();

  const int64_t n_w13 = static_cast<int64_t>(work13.size());
  #pragma omp parallel num_threads(moe_nt)
  {
    alignas(64) int8_t atile[BM * BK];
    alignas(64) int32_t c_i32[BM * BN];
    alignas(64) float accum[BM * BN];
    #pragma omp for schedule(dynamic, 4)
    for (int64_t idx = 0; idx < n_w13; ++idx) {
      const auto& wi = work13[idx];
      const auto& tk = tasks[wi.ti];
      const int64_t row_local = wi.mt * BM, col = wi.nt * BN;
      const int rows = static_cast<int>(std::min<int64_t>(BM, tk.m - row_local));
      const int8_t* a = q_dst + (tk.row_off + row_local) * h;
      const float* sa = sc_dst + (tk.row_off + row_local) * gh;
      const int8_t* b_tile = tk.w13 + wi.nt * (h * BN);
      const float* s_tile = tk.s13 + wi.nt * (gh * BN);
      std::fill_n(accum, rows * BN, 0.f);
      for (int64_t g = 0; g < gh; ++g) {
        for (int i = 0; i < rows; ++i) std::memcpy(atile + i * BK, a + i * h + g * BK, BK);
        at::native::cpublas::brgemm(rows, BN, BK, BK, BN, BN, false, atile, b_tile + g * (BK * BN), c_i32, true);
        const float* ws = s_tile + g * BN;
        for (int i = 0; i < rows; ++i) {
          const __m512 vsa = _mm512_set1_ps(sa[i * gh + g]);
          for (int j = 0; j < BN; j += 16) {
            const int off = i * BN + j;
            __m512 cf = _mm512_cvtepi32_ps(_mm512_load_si512(c_i32 + off));
            __m512 sc = _mm512_mul_ps(vsa, _mm512_loadu_ps(ws + j));
            _mm512_store_ps(accum + off, _mm512_fmadd_ps(cf, sc, _mm512_load_ps(accum + off)));
          }
        }
      }
      for (int i = 0; i < rows; ++i) {
        BF* dst_row = tk.is_shared
            ? (s_gu_p + (row_local + i) * s_n13 + col)
            : (r_gu_p + (tk.row_off + row_local + i) * r_n13 + col);
        for (int j = 0; j < BN; j += 16) bf16_store16(dst_row + j, _mm512_load_ps(accum + i * BN + j));
      }
    }
    at::native::cpublas::brgemm_release(true);
  }

  auto r_aq = at::empty({n_local_routed, r_inter}, q_tok.options());
  auto r_as = at::empty({n_local_routed, r_gi}, sc_tok.options());
  auto s_aq = at::empty({m, s_inter}, q_tok.options());
  auto s_as = at::empty({m, s_gi}, sc_tok.options());
  if (n_local_routed > 0) clamped_silu_quant_int8_g128(r_gu_p, r_aq.data_ptr<int8_t>(), r_as.data_ptr<float>(), n_local_routed, r_inter);
  clamped_silu_quant_int8_g128(s_gu_p, s_aq.data_ptr<int8_t>(), s_as.data_ptr<float>(), m, s_inter);

  const int8_t* r_aq_p = r_aq.const_data_ptr<int8_t>();
  const float* r_as_p = r_as.const_data_ptr<float>();
  const int8_t* s_aq_p = s_aq.const_data_ptr<int8_t>();
  const float* s_as_p = s_as.const_data_ptr<float>();
  auto parts_f = at::empty({n_local_routed, h}, sc_tok.options());
  auto shared_f = at::empty({m, h}, sc_tok.options());
  float* parts_ptr = parts_f.data_ptr<float>();
  float* shared_ptr = shared_f.data_ptr<float>();

  const int64_t n_w2 = static_cast<int64_t>(work2.size());
  #pragma omp parallel num_threads(moe_nt)
  {
    alignas(64) int8_t atile[BM * BK];
    alignas(64) int32_t c_i32[BM * BN];
    alignas(64) float accum[BM * BN];
    #pragma omp for schedule(dynamic, 4)
    for (int64_t idx = 0; idx < n_w2; ++idx) {
      const auto& wi = work2[idx];
      const auto& tk = tasks[wi.ti];
      const int64_t row_local = wi.mt * BM, col = wi.nt * BN;
      const int rows = static_cast<int>(std::min<int64_t>(BM, tk.m - row_local));
      const int8_t* a = tk.is_shared ? (s_aq_p + row_local * s_inter) : (r_aq_p + (tk.row_off + row_local) * r_inter);
      const float* sa = tk.is_shared ? (s_as_p + row_local * s_gi) : (r_as_p + (tk.row_off + row_local) * r_gi);
      const int8_t* b_tile = tk.w2 + wi.nt * (tk.inter * BN);
      const float* s_tile = tk.s2 + wi.nt * (tk.gi * BN);
      std::fill_n(accum, rows * BN, 0.f);
      for (int64_t g = 0; g < tk.gi; ++g) {
        for (int i = 0; i < rows; ++i) std::memcpy(atile + i * BK, a + i * tk.inter + g * BK, BK);
        at::native::cpublas::brgemm(rows, BN, BK, BK, BN, BN, false, atile, b_tile + g * (BK * BN), c_i32, true);
        const float* ws = s_tile + g * BN;
        for (int i = 0; i < rows; ++i) {
          const __m512 vsa = _mm512_set1_ps(sa[i * tk.gi + g]);
          for (int j = 0; j < BN; j += 16) {
            const int off = i * BN + j;
            __m512 cf = _mm512_cvtepi32_ps(_mm512_load_si512(c_i32 + off));
            __m512 sc = _mm512_mul_ps(vsa, _mm512_loadu_ps(ws + j));
            _mm512_store_ps(accum + off, _mm512_fmadd_ps(cf, sc, _mm512_load_ps(accum + off)));
          }
        }
      }
      for (int i = 0; i < rows; ++i) {
        const int64_t gr = tk.row_off + row_local + i;
        const __m512 vrw = _mm512_set1_ps(rw_for_row[gr]);
        float* dst_row = tk.is_shared
            ? (shared_ptr + (row_local + i) * h + col)
            : (parts_ptr + gr * h + col);
        for (int j = 0; j < BN; j += 16)
          _mm512_storeu_ps(dst_row + j, _mm512_mul_ps(_mm512_load_ps(accum + i * BN + j), vrw));
      }
    }
    at::native::cpublas::brgemm_release(true);
  }

  auto local_sum = shared_f.clone();
  float* ls_ptr = local_sum.data_ptr<float>();
  for (int64_t r = 0; r < n_local_routed; ++r) {
    const int64_t tok = tok_for_row[r];
    float* dst = ls_ptr + tok * h;
    const float* src = parts_ptr + r * h;
    for (int64_t j = 0; j < h; j += 16)
      _mm512_storeu_ps(dst + j, _mm512_add_ps(_mm512_loadu_ps(dst + j), _mm512_loadu_ps(src + j)));
  }
  shm_allreduce_fp32_inplace(ls_ptr, m * h);

  auto out = at::empty({m, h}, x.options());
  BF* out_ptr = out.data_ptr<BF>();
  for (int64_t i = 0; i < m * h; ++i) out_ptr[i] = BF(ls_ptr[i] * 2.5f);
  return out;
}

}  // namespace

TORCH_LIBRARY(glm5_tp2, m) {
  m.def("shm_init", &shm_init);
  m.def("shm_init_world", &shm_init_world);
  m.def("shm_allreduce_bf16(Tensor x) -> Tensor");
  m.def("shm_allgather_fp32(Tensor x) -> Tensor");
  m.def("shm_allgather_bf16_rows(Tensor x_local, Tensor row_offsets) -> Tensor");
  m.def("pack_int8_vnni4_2d(Tensor w) -> Tensor");
  m.def("pack_int8_vnni4_3d(Tensor w) -> Tensor");
  m.def("pack_bf16_vnni2_2d(Tensor w) -> Tensor");
  m.def("pack_bf16_vnni2_3d(Tensor w) -> Tensor");
  m.def("bf16_linear_amx(Tensor x, Tensor w_vnni2) -> Tensor");
  m.def("int8_g128_linear_amx(Tensor x, Tensor w_vnni4, Tensor ws) -> Tensor");
  m.def("moe_parexp_bf16(Tensor x, Tensor router, Tensor bias, Tensor w13, Tensor w2, Tensor sw13, Tensor sw2) -> Tensor");
  m.def("moe_parexp_int8_g128(Tensor x, Tensor router, Tensor bias, Tensor w13, Tensor s13, Tensor w2, Tensor s2, Tensor sw13, Tensor ss13, Tensor sw2, Tensor ss2) -> Tensor");
  m.def("moe_parexp_int8_g128_ep(Tensor x, Tensor router, Tensor bias, Tensor w13, Tensor s13, Tensor w2, Tensor s2, Tensor sw13, Tensor ss13, Tensor sw2, Tensor ss2, int expert_lo, int expert_hi) -> Tensor");
  m.def("moe_parexp_ep(Tensor x, Tensor router, Tensor bias, Tensor w13, Tensor s13, Tensor w2, Tensor s2, Tensor sw13, Tensor ss13, Tensor sw2, Tensor ss2, int expert_lo, int expert_hi) -> Tensor");
  m.def("moe_parexp_tp2(Tensor x, Tensor router, Tensor bias, Tensor w13, Tensor s13, Tensor w2, Tensor s2, Tensor sw13, Tensor ss13, Tensor sw2, Tensor ss2) -> Tensor");
  m.def("kda_decode_tp(Tensor mixed_qkv, Tensor a, Tensor b, Tensor conv_w, Tensor a_log, Tensor dt_bias, Tensor conv_state, Tensor temporal_state, Tensor slots) -> Tensor");
  m.def("kda_decode_gated_norm_tp(Tensor fused_in, Tensor a, Tensor gate, Tensor norm_w, float eps, Tensor conv_w, Tensor a_log, Tensor dt_bias, Tensor conv_state, Tensor temporal_state, Tensor slots) -> Tensor");
  m.def("kda_prefill_varlen_tp(Tensor fused_in, Tensor a, Tensor gate, Tensor norm_w, float eps, Tensor conv_w, Tensor a_log, Tensor dt_bias, Tensor conv_state, Tensor temporal_state, Tensor cu_seqlens, Tensor slots) -> Tensor");
  m.def("kda_gated_norm_tp(Tensor x, Tensor gate, Tensor weight, float eps) -> Tensor");
  m.def("mhc_pre_v2(Tensor x, Tensor fn, Tensor scale, Tensor base, Tensor norm) -> (Tensor, Tensor, Tensor)");
  m.def("mhc_post_v2(Tensor x, Tensor residual, Tensor h_res, Tensor h_post) -> Tensor");
  m.def("mla_decode_dense_tp2(Tensor query, Tensor latent, Tensor cache, Tensor out_cache_loc, Tensor seq_lens, Tensor req_rows, Tensor req_to_token, float softmax_scale) -> Tensor");
  m.def("kpool_decode_update_tp2(Tensor buf, Tensor tail_k, Tensor tail_score, Tensor key, Tensor slot_score, Tensor ape, Tensor req_to_token, Tensor req_rows, Tensor seq_lens, Tensor out_cache_loc, bool round_scale) -> ()");
  m.def("mla_bmm_heads_tp2(Tensor x, Tensor w_t) -> Tensor");
  m.def("rmsnorm_bf16_avx512(Tensor x, Tensor weight, float eps) -> Tensor");
  m.def("mhc_final_contract_norm(Tensor h, Tensor logit_rows, Tensor weight, float eps) -> Tensor");
  m.def("fp8_linear_bf16(Tensor x, Tensor packed_weight, Tensor weight_scales) -> Tensor");
  m.impl("shm_allreduce_bf16", c10::kCPU, &shm_allreduce_bf16);
  m.impl("shm_allgather_fp32", c10::kCPU, &shm_allgather_fp32);
  m.impl("shm_allgather_bf16_rows", c10::kCPU, &shm_allgather_bf16_rows);
  m.impl("pack_int8_vnni4_2d", c10::kCPU, &pack_int8_vnni4_2d);
  m.impl("pack_int8_vnni4_3d", c10::kCPU, &pack_int8_vnni4_3d);
  m.impl("pack_bf16_vnni2_2d", c10::kCPU, &pack_bf16_vnni2_2d);
  m.impl("pack_bf16_vnni2_3d", c10::kCPU, &pack_bf16_vnni2_3d);
  m.impl("bf16_linear_amx", c10::kCPU, &bf16_linear_amx);
  m.impl("int8_g128_linear_amx", c10::kCPU, &int8_g128_linear_amx);
  m.impl("moe_parexp_bf16", c10::kCPU, &moe_parexp_bf16);
  m.impl("moe_parexp_int8_g128", c10::kCPU, &moe_parexp_int8_g128);
  m.impl("moe_parexp_int8_g128_ep", c10::kCPU, &moe_parexp_int8_g128_ep);
  m.impl("moe_parexp_ep", c10::kCPU, &moe_parexp_ep);
  m.impl("moe_parexp_tp2", c10::kCPU, &moe_parexp_tp2);
  m.impl("kda_decode_tp", c10::kCPU, &kda_decode_tp);
  m.impl("kda_decode_gated_norm_tp", c10::kCPU, &kda_decode_gated_norm_tp);
  m.impl("kda_prefill_varlen_tp", c10::kCPU, &kda_prefill_varlen_tp);
  m.impl("kda_gated_norm_tp", c10::kCPU, &kda_gated_norm_tp);
  m.impl("mhc_pre_v2", c10::kCPU, &mhc_pre_v2);
  m.impl("mhc_post_v2", c10::kCPU, &mhc_post_v2);
  m.impl("mla_decode_dense_tp2", c10::kCPU, &mla_decode_dense_tp2);
  m.impl("kpool_decode_update_tp2", c10::kCPU, &kpool_decode_update_tp2);
  m.impl("mla_bmm_heads_tp2", c10::kCPU, &mla_bmm_heads_tp2);
  m.impl("rmsnorm_bf16_avx512", c10::kCPU, &rmsnorm_bf16_avx512);
  m.impl("mhc_final_contract_norm", c10::kCPU, &mhc_final_contract_norm);
  m.impl("fp8_linear_bf16", c10::kCPU, &fp8_linear_bf16);
}
