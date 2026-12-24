// Lock-free POSIX /dev/shm collectives for intra-node multi-SNC DSv4 EP (e.g., GNR 6-SNC DP6+EP6).
// Zero TCP/Gloo overhead: all 6 SNC domains share coherent host memory on pcl-gnrap01.
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <torch/extension.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <immintrin.h>
#include <omp.h>
#include <string>
#include <sys/mman.h>
#include <tuple>
#include <unistd.h>

namespace {
using at::Tensor;
using BF = at::BFloat16;

constexpr int MAX_EP = 8;
constexpr int64_t MAX_M_PER_RANK = 4096;
constexpr int64_t MAX_H = 4096;
constexpr int64_t MAX_K = 8;
constexpr int64_t OUT_CHUNK_M = 512;  // chunked reduce_scatter/allreduce -> unbounded M_tot

struct Dsv4EpShm {
  alignas(64) std::atomic<uint64_t> ready[MAX_EP];
  alignas(64) std::atomic<uint64_t> done[MAX_EP];
  alignas(64) int64_t m_rank[MAX_EP];
  alignas(64) int64_t h_dim;
  alignas(64) int64_t k_dim;
  alignas(64) uint16_t x_buf[MAX_EP][MAX_M_PER_RANK * MAX_H];
  alignas(64) int32_t ids_buf[MAX_EP][MAX_M_PER_RANK * MAX_K];
  alignas(64) float w_buf[MAX_EP][MAX_M_PER_RANK * MAX_K];
  alignas(64) uint16_t out_buf[MAX_EP][OUT_CHUNK_M * MAX_H];
};

static Dsv4EpShm* g_shm = nullptr;
static int g_rank = -1;
static int g_world = 1;
static uint64_t g_seq = 0;

inline void wait_ready(uint64_t seq) {
  const int me = g_rank, W = g_world;
  g_shm->ready[me].store(seq, std::memory_order_release);
  for (int r = 0; r < W; ++r) {
    if (r == me) continue;
    while (g_shm->ready[r].load(std::memory_order_acquire) < seq) {
      _mm_pause();
    }
  }
}

inline void wait_done(uint64_t seq) {
  const int me = g_rank, W = g_world;
  g_shm->done[me].store(seq, std::memory_order_release);
  for (int r = 0; r < W; ++r) {
    if (r == me) continue;
    while (g_shm->done[r].load(std::memory_order_acquire) < seq) {
      _mm_pause();
    }
  }
}

void shm_init(const std::string& path, int64_t rank, int64_t world_size) {
  TORCH_CHECK(world_size >= 1 && world_size <= MAX_EP, "Invalid ep world_size: ", world_size);
  TORCH_CHECK(rank >= 0 && rank < world_size, "Invalid ep rank ", rank, " / ", world_size);
  int fd = open(path.c_str(), O_RDWR | O_CREAT, 0600);
  TORCH_CHECK(fd >= 0, "Failed to open shm file: ", path);
  TORCH_CHECK(ftruncate(fd, sizeof(Dsv4EpShm)) == 0, "ftruncate failed on ", path);
  void* ptr = mmap(nullptr, sizeof(Dsv4EpShm), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
  close(fd);
  TORCH_CHECK(ptr != MAP_FAILED, "mmap failed on ", path);
  g_shm = reinterpret_cast<Dsv4EpShm*>(ptr);
  g_rank = static_cast<int>(rank);
  g_world = static_cast<int>(world_size);
  g_seq = 0;
}

void shm_barrier() {
  if (g_shm == nullptr || g_world <= 1) return;
  const uint64_t seq = ++g_seq;
  wait_ready(seq);
  wait_done(seq);
}

// All-gather (x, topk_ids, topk_weights) across all EP ranks for DP+EP MoE.
// Returns (x_all[M_tot, H], ids_all[M_tot, K], w_all[M_tot, K], my_offset, my_m).
std::tuple<Tensor, Tensor, Tensor, int64_t, int64_t> shm_allgather_moe(
    const Tensor& x_in, const Tensor& ids_in, const Tensor& w_in) {
  Tensor x = x_in.contiguous();
  Tensor ids = (ids_in.scalar_type() == at::kInt ? ids_in : ids_in.to(at::kInt)).contiguous();
  Tensor w = (w_in.scalar_type() == at::kFloat ? w_in : w_in.to(at::kFloat)).contiguous();
  TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kBFloat16, "x must be BF16 [M, H]");
  TORCH_CHECK(ids.dim() == 2 && w.dim() == 2, "ids/w must be 2D [M, K]");
  const int64_t my_m = x.size(0);
  const int64_t H = x.size(1);
  const int64_t K = ids.size(1);
  if (g_shm == nullptr || g_world <= 1) {
    return {x, ids, w, 0, my_m};
  }
  TORCH_CHECK(my_m <= MAX_M_PER_RANK && H <= MAX_H && K <= MAX_K,
              "shm_allgather_moe overflow: M=", my_m, " H=", H, " K=", K);

  const int me = g_rank, W = g_world;
  const uint64_t seq = ++g_seq;
  g_shm->m_rank[me] = my_m;
  if (me == 0) {
    g_shm->h_dim = H;
    g_shm->k_dim = K;
  }
  if (my_m > 0) {
    std::memcpy(g_shm->x_buf[me], x.const_data_ptr<BF>(), my_m * H * sizeof(uint16_t));
    std::memcpy(g_shm->ids_buf[me], ids.const_data_ptr<int32_t>(), my_m * K * sizeof(int32_t));
    std::memcpy(g_shm->w_buf[me], w.const_data_ptr<float>(), my_m * K * sizeof(float));
  }
  wait_ready(seq);

  int64_t offsets[MAX_EP];
  int64_t m_tot = 0;
  for (int r = 0; r < W; ++r) {
    offsets[r] = m_tot;
    m_tot += g_shm->m_rank[r];
  }
  const int64_t my_off = offsets[me];

  Tensor x_all = at::empty({m_tot, H}, x.options());
  Tensor ids_all = at::empty({m_tot, K}, ids.options());
  Tensor w_all = at::empty({m_tot, K}, w.options());
  uint16_t* x_dst = reinterpret_cast<uint16_t*>(x_all.data_ptr<BF>());
  int32_t* ids_dst = ids_all.data_ptr<int32_t>();
  float* w_dst = w_all.data_ptr<float>();

  if (m_tot >= 64) {
#pragma omp parallel for schedule(static)
    for (int r = 0; r < W; ++r) {
      const int64_t mr = g_shm->m_rank[r];
      const int64_t off = offsets[r];
      if (mr > 0) {
        std::memcpy(x_dst + off * H, g_shm->x_buf[r], mr * H * sizeof(uint16_t));
        std::memcpy(ids_dst + off * K, g_shm->ids_buf[r], mr * K * sizeof(int32_t));
        std::memcpy(w_dst + off * K, g_shm->w_buf[r], mr * K * sizeof(float));
      }
    }
  } else {
    for (int r = 0; r < W; ++r) {
      const int64_t mr = g_shm->m_rank[r];
      const int64_t off = offsets[r];
      if (mr > 0) {
        std::memcpy(x_dst + off * H, g_shm->x_buf[r], mr * H * sizeof(uint16_t));
        std::memcpy(ids_dst + off * K, g_shm->ids_buf[r], mr * K * sizeof(int32_t));
        std::memcpy(w_dst + off * K, g_shm->w_buf[r], mr * K * sizeof(float));
      }
    }
  }
  wait_done(seq);
  return {x_all, ids_all, w_all, my_off, my_m};
}

// AVX-512 FP32 sum of W BF16 rows -> BF16 dst
inline void sum_bf16_rows_avx512(
    uint16_t* __restrict__ dst,
    const uint16_t* const* __restrict__ srcs,
    int W, int64_t n) {
  int64_t i = 0;
#if defined(__AVX512F__)
  for (; i + 16 <= n; i += 16) {
    __m512 acc = _mm512_castsi512_ps(
        _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(srcs[0] + i))), 16));
    for (int r = 1; r < W; ++r) {
      __m512 v = _mm512_castsi512_ps(
          _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)(srcs[r] + i))), 16));
      acc = _mm512_add_ps(acc, v);
    }
#if defined(__AVX512BF16__)
    __m256bh bh = _mm512_cvtneps_pbh(acc);
    _mm256_storeu_si256((__m256i*)(dst + i), (__m256i)bh);
#else
    __m512i bits = _mm512_castps_si512(acc);
    __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(bits, 16), _mm512_set1_epi32(1));
    __m512i rounded = _mm512_add_epi32(bits, _mm512_add_epi32(_mm512_set1_epi32(0x7FFF), lsb));
    __m256i out16 = _mm512_cvtepi32_epi16(_mm512_srli_epi32(rounded, 16));
    _mm256_storeu_si256((__m256i*)(dst + i), out16);
#endif
  }
#endif
  for (; i < n; ++i) {
    float s = 0.0f;
    for (int r = 0; r < W; ++r) {
      uint32_t u = static_cast<uint32_t>(srcs[r][i]) << 16;
      float f;
      std::memcpy(&f, &u, sizeof(float));
      s += f;
    }
    dst[i] = BF(s).x;
  }
}

// Reduce-scatter partial_all[M_tot, H] -> rank's own slice [my_offset : my_offset + my_m, H].
// Chunked by OUT_CHUNK_M so M_tot is unbounded and SHM stays L3-friendly.
Tensor shm_reduce_scatter_bf16(const Tensor& partial_in, int64_t my_offset, int64_t my_m) {
  Tensor partial = partial_in.contiguous();
  TORCH_CHECK(partial.dim() == 2 && partial.scalar_type() == at::kBFloat16);
  const int64_t m_tot = partial.size(0);
  const int64_t H = partial.size(1);
  if (g_shm == nullptr || g_world <= 1) {
    return partial.narrow(0, my_offset, my_m).contiguous();
  }
  TORCH_CHECK(H <= MAX_H, "H > MAX_H");
  Tensor out = at::empty({my_m, H}, partial.options());
  const uint16_t* src_all = reinterpret_cast<const uint16_t*>(partial.const_data_ptr<BF>());
  uint16_t* dst_all = reinterpret_cast<uint16_t*>(out.data_ptr<BF>());
  const int me = g_rank, W = g_world;

  for (int64_t c0 = 0; c0 < m_tot; c0 += OUT_CHUNK_M) {
    const int64_t cm = std::min(OUT_CHUNK_M, m_tot - c0);
    const uint64_t seq = ++g_seq;
    std::memcpy(g_shm->out_buf[me], src_all + c0 * H, cm * H * sizeof(uint16_t));
    wait_ready(seq);

    // Intersect [c0, c0 + cm) with [my_offset, my_offset + my_m)
    const int64_t lo = std::max(c0, my_offset);
    const int64_t hi = std::min(c0 + cm, my_offset + my_m);
    if (lo < hi) {
      const int64_t rows = hi - lo;
      if (rows * H >= 32768) {
#pragma omp parallel for schedule(static)
        for (int64_t r_idx = 0; r_idx < rows; ++r_idx) {
          const int64_t g_row = lo + r_idx;
          const int64_t buf_off = (g_row - c0) * H;
          const uint16_t* ptrs[MAX_EP];
          for (int r = 0; r < W; ++r) ptrs[r] = g_shm->out_buf[r] + buf_off;
          sum_bf16_rows_avx512(dst_all + (g_row - my_offset) * H, ptrs, W, H);
        }
      } else {
        for (int64_t r_idx = 0; r_idx < rows; ++r_idx) {
          const int64_t g_row = lo + r_idx;
          const int64_t buf_off = (g_row - c0) * H;
          const uint16_t* ptrs[MAX_EP];
          for (int r = 0; r < W; ++r) ptrs[r] = g_shm->out_buf[r] + buf_off;
          sum_bf16_rows_avx512(dst_all + (g_row - my_offset) * H, ptrs, W, H);
        }
      }
    }
    wait_done(seq);
  }
  return out;
}

// Full all-reduce BF16 [M, H] across all EP ranks (for replicated-input B=1 latency mode).
Tensor shm_allreduce_bf16(const Tensor& partial_in) {
  return shm_reduce_scatter_bf16(partial_in, 0, partial_in.size(0));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("shm_init", &shm_init);
  m.def("shm_barrier", &shm_barrier);
  m.def("shm_allgather_moe", &shm_allgather_moe);
  m.def("shm_reduce_scatter_bf16", &shm_reduce_scatter_bf16);
  m.def("shm_allreduce_bf16", &shm_allreduce_bf16);
}
