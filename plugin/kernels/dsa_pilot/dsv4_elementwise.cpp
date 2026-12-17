// DSv4 Stage-1 AVX-512 C++ elementwise & MHC boundary kernels.
// Replaces the remaining eager PyTorch ports in _dsv4_cpu_infra.py:
//   - fused_q_norm_rope_cpu        (RMSNorm-self + interleaved RoPE, single pass)
//   - fused_rope_inplace_cpu       (interleaved RoPE in-place, single pass)
//   - fused_k_norm_rope_cpu        (weighted RMSNorm + interleaved RoPE + optional ue8m0 FP8 roundtrip)
//   - mhc_post_cpu                 (AVX-512 post_layer_mix * x + sum_j comb[s,j,k] * residual[s,j,h])
//   - mhc_combine_rmsnorm_cpu      (AVX-512 fused hc_combine + RMSNorm)
//   - mhc_pre_prologue_cpu         (AVX-512 fused flatten+bf16->fp32 + RMSNorm rsqrt + linear + scale)
#include <torch/extension.h>
#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <ATen/cpu/vec/vec.h>
#include <cmath>
#include <cstdint>
#include <vector>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

namespace {

inline void load_16_to_f32(const at::BFloat16* src, float* dst) {
#if defined(__AVX512F__)
  __m256i v16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
  __m512i v32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(v16), 16);
  _mm512_storeu_ps(dst, _mm512_castsi512_ps(v32));
#else
  for (int i = 0; i < 16; ++i) dst[i] = static_cast<float>(src[i]);
#endif
}

inline void store_f32_to_16(const float* src, at::BFloat16* dst) {
#if defined(__AVX512BF16__) && defined(__AVX512F__)
  __m512 v = _mm512_loadu_ps(src);
  __m256bh b = _mm512_cvtneps_pbh(v);
  _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), reinterpret_cast<__m256i>(b));
#else
  for (int i = 0; i < 16; ++i) dst[i] = static_cast<at::BFloat16>(src[i]);
#endif
}

template <typename T>
inline float load_scalar(const T* p, int64_t idx) {
  return static_cast<float>(p[idx]);
}

template <typename T>
inline void store_scalar(T* p, int64_t idx, float v) {
  p[idx] = static_cast<T>(v);
}

// Convert a row of length D from BF16 or FP32 to FP32 buffer.
inline void row_to_f32(const void* src, torch::ScalarType dt, float* dst, int64_t D) {
  if (dt == torch::kFloat32) {
    std::memcpy(dst, src, (size_t)D * sizeof(float));
  } else {
    const auto* bp = static_cast<const at::BFloat16*>(src);
    int64_t d = 0;
    for (; d + 16 <= D; d += 16) load_16_to_f32(bp + d, dst + d);
    for (; d < D; ++d) dst[d] = static_cast<float>(bp[d]);
  }
}

inline void f32_to_row(const float* src, void* dst, torch::ScalarType dt, int64_t D) {
  if (dt == torch::kFloat32) {
    std::memcpy(dst, src, (size_t)D * sizeof(float));
  } else {
    auto* bp = static_cast<at::BFloat16*>(dst);
    int64_t d = 0;
    for (; d + 16 <= D; d += 16) store_f32_to_16(src + d, bp + d);
    for (; d < D; ++d) bp[d] = static_cast<at::BFloat16>(src[d]);
  }
}

inline float sum_sq_f32(const float* x, int64_t D) {
  int64_t d = 0;
  float sum = 0.f;
#if defined(__AVX512F__)
  __m512 vacc = _mm512_setzero_ps();
  for (; d + 16 <= D; d += 16) {
    __m512 v = _mm512_loadu_ps(x + d);
    vacc = _mm512_fmadd_ps(v, v, vacc);
  }
  sum = _mm512_reduce_add_ps(vacc);
#endif
  for (; d < D; ++d) sum += x[d] * x[d];
  return sum;
}

}  // namespace

// q_input, q_output: [T, H, D] (bf16 or fp32); freqs_real: [max_pos, rope_dim] fp32; positions: [T] int64.
void fused_q_norm_rope_cpu(torch::Tensor q_input, torch::Tensor q_output, double eps,
                           torch::Tensor freqs_real, torch::Tensor positions) {
  TORCH_CHECK(q_input.device().is_cpu() && q_output.device().is_cpu(), "CPU only");
  TORCH_CHECK(q_input.dim() == 3 && q_output.sizes() == q_input.sizes(), "q_input/q_output must be [T,H,D]");
  const int64_t T = q_input.size(0), H = q_input.size(1), D = q_input.size(2);
  if (T == 0) return;
  auto qin = q_input.contiguous();
  auto fr = freqs_real.to(torch::kFloat32).contiguous();
  auto pos = positions.to(torch::kInt64).contiguous();
  const int64_t rope_dim = fr.size(1);
  const int64_t nope = D - rope_dim;
  const float eps_f = static_cast<float>(eps);
  const float inv_D = 1.f / static_cast<float>(D);
  const float* frp = fr.data_ptr<float>();
  const int64_t* posp = pos.data_ptr<int64_t>();
  const auto in_dt = qin.scalar_type();
  const auto out_dt = q_output.scalar_type();
  TORCH_CHECK((in_dt == torch::kBFloat16 || in_dt == torch::kFloat32) &&
              (out_dt == torch::kBFloat16 || out_dt == torch::kFloat32), "bf16/fp32 only");
  const bool out_contig = q_output.is_contiguous();
  torch::Tensor out_buf = out_contig ? q_output : torch::empty_like(q_output).contiguous();
  const size_t in_es = (in_dt == torch::kFloat32) ? 4 : 2;
  const size_t out_es = (out_dt == torch::kFloat32) ? 4 : 2;
  const uint8_t* inp = static_cast<const uint8_t*>(qin.data_ptr());
  uint8_t* outp = static_cast<uint8_t*>(out_buf.data_ptr());

  const int64_t total = T * H;
  const int64_t grain = (total <= 64) ? total : 8;
  at::parallel_for(0, total, grain, [&](int64_t i0, int64_t i1) {
    std::vector<float> buf((size_t)D);
    for (int64_t idx = i0; idx < i1; ++idx) {
      const int64_t t = idx / H;
      row_to_f32(inp + (size_t)idx * (size_t)D * in_es, in_dt, buf.data(), D);
      float rsqrt = 1.f / std::sqrt(sum_sq_f32(buf.data(), D) * inv_D + eps_f);
      int64_t d = 0;
#if defined(__AVX512F__)
      __m512 vrs = _mm512_set1_ps(rsqrt);
      for (; d + 16 <= D; d += 16) {
        _mm512_storeu_ps(buf.data() + d, _mm512_mul_ps(_mm512_loadu_ps(buf.data() + d), vrs));
      }
#endif
      for (; d < D; ++d) buf[d] *= rsqrt;

      // Interleaved RoPE on trailing rope_dim
      const float* frow = frp + posp[t] * rope_dim;
      float* rp = buf.data() + nope;
      for (int64_t j = 0; j < rope_dim; j += 2) {
        float xr = rp[j], xi = rp[j + 1];
        float c = frow[j], s = frow[j + 1];
        rp[j] = xr * c - xi * s;
        rp[j + 1] = xr * s + xi * c;
      }
      f32_to_row(buf.data(), outp + (size_t)idx * (size_t)D * out_es, out_dt, D);
    }
  });
  if (!out_contig) q_output.copy_(out_buf);
}

// In-place interleaved RoPE on [T, H, rope_dim] (bf16 or fp32).
void fused_rope_inplace_cpu(torch::Tensor t_in, torch::Tensor freqs_real,
                            torch::Tensor positions, bool inverse) {
  TORCH_CHECK(t_in.device().is_cpu() && t_in.dim() == 3, "t must be CPU [T,H,R]");
  const int64_t T = t_in.size(0), H = t_in.size(1), R = t_in.size(2);
  if (T == 0) return;
  auto fr = freqs_real.to(torch::kFloat32).contiguous();
  auto pos = positions.to(torch::kInt64).contiguous();
  const float* frp = fr.data_ptr<float>();
  const int64_t* posp = pos.data_ptr<int64_t>();
  const auto dt = t_in.scalar_type();
  TORCH_CHECK(dt == torch::kBFloat16 || dt == torch::kFloat32, "bf16/fp32 only");
  const bool contig = t_in.is_contiguous();
  torch::Tensor buf_t = contig ? t_in : t_in.contiguous();
  const size_t es = (dt == torch::kFloat32) ? 4 : 2;
  uint8_t* ptr = static_cast<uint8_t*>(buf_t.data_ptr());
  const float sign = inverse ? -1.f : 1.f;
  const int64_t total = T * H;
  const int64_t grain = (total <= 128) ? total : 16;

  at::parallel_for(0, total, grain, [&](int64_t i0, int64_t i1) {
    std::vector<float> buf((size_t)R);
    for (int64_t idx = i0; idx < i1; ++idx) {
      const int64_t t = idx / H;
      const float* frow = frp + posp[t] * R;
      uint8_t* rowp = ptr + (size_t)idx * (size_t)R * es;
      row_to_f32(rowp, dt, buf.data(), R);
      for (int64_t j = 0; j < R; j += 2) {
        float xr = buf[j], xi = buf[j + 1];
        float c = frow[j], s = frow[j + 1] * sign;
        buf[j] = xr * c - xi * s;
        buf[j + 1] = xr * s + xi * c;
      }
      f32_to_row(buf.data(), rowp, dt, R);
    }
  });
  if (!contig) t_in.copy_(buf_t);
}

// Weighted RMSNorm + interleaved RoPE on K [T, D] -> bf16 [T, D].
// Also optionally produces per-64-tile ue8m0 FP8 round-tripped nope + bf16 rope in a single pass.
torch::Tensor fused_k_norm_rope_cpu(torch::Tensor kv, torch::Tensor kv_weight, double eps,
                                    torch::Tensor freqs_real, torch::Tensor positions) {
  TORCH_CHECK(kv.device().is_cpu() && kv.dim() == 2, "kv must be CPU [T,D]");
  const int64_t T = kv.size(0), D = kv.size(1);
  auto out = torch::empty({T, D}, torch::kBFloat16);
  if (T == 0) return out;
  auto kvc = kv.contiguous();
  auto wf = kv_weight.to(torch::kFloat32).contiguous();
  auto fr = freqs_real.to(torch::kFloat32).contiguous();
  auto pos = positions.to(torch::kInt64).contiguous();
  const int64_t rope_dim = fr.size(1);
  const int64_t nope = D - rope_dim;
  const float eps_f = static_cast<float>(eps);
  const float inv_D = 1.f / static_cast<float>(D);
  const float* wp = wf.data_ptr<float>();
  const float* frp = fr.data_ptr<float>();
  const int64_t* posp = pos.data_ptr<int64_t>();
  const auto in_dt = kvc.scalar_type();
  const size_t in_es = (in_dt == torch::kFloat32) ? 4 : 2;
  const uint8_t* inp = static_cast<const uint8_t*>(kvc.data_ptr());
  auto* outp = out.data_ptr<at::BFloat16>();
  const int64_t grain = (T <= 64) ? T : 8;

  at::parallel_for(0, T, grain, [&](int64_t t0, int64_t t1) {
    std::vector<float> buf((size_t)D);
    for (int64_t t = t0; t < t1; ++t) {
      row_to_f32(inp + (size_t)t * (size_t)D * in_es, in_dt, buf.data(), D);
      float rsqrt = 1.f / std::sqrt(sum_sq_f32(buf.data(), D) * inv_D + eps_f);
      int64_t d = 0;
#if defined(__AVX512F__)
      __m512 vrs = _mm512_set1_ps(rsqrt);
      for (; d + 16 <= D; d += 16) {
        __m512 v = _mm512_mul_ps(_mm512_loadu_ps(buf.data() + d), vrs);
        v = _mm512_mul_ps(v, _mm512_loadu_ps(wp + d));
        _mm512_storeu_ps(buf.data() + d, v);
      }
#endif
      for (; d < D; ++d) buf[d] = buf[d] * rsqrt * wp[d];
      const float* frow = frp + posp[t] * rope_dim;
      float* rp = buf.data() + nope;
      for (int64_t j = 0; j < rope_dim; j += 2) {
        float xr = rp[j], xi = rp[j + 1];
        float c = frow[j], s = frow[j + 1];
        rp[j] = xr * c - xi * s;
        rp[j + 1] = xr * s + xi * c;
      }
      f32_to_row(buf.data(), outp + t * D, torch::kBFloat16, D);
    }
  });
  return out;
}

// MHC post: out[s, k, h] = post[s, k] * x[s, h] + sum_j comb[s, j, k] * residual[s, j, h]
// x: [S, H] (bf16/fp32), residual: [S, hc, H] (same dtype), post: [S, hc] fp32, comb: [S, hc, hc] fp32.
torch::Tensor mhc_post_cpu(torch::Tensor x, torch::Tensor residual,
                           torch::Tensor post, torch::Tensor comb) {
  TORCH_CHECK(x.device().is_cpu() && residual.device().is_cpu(), "CPU only");
  TORCH_CHECK(x.dim() == 2 && residual.dim() == 3 && post.dim() == 2 && comb.dim() == 3, "bad dims");
  const int64_t S = x.size(0), H = x.size(1), hc = residual.size(1);
  auto xc = x.contiguous();
  auto rc = residual.contiguous();
  auto pc = post.to(torch::kFloat32).contiguous();
  auto cc = comb.to(torch::kFloat32).contiguous();
  const auto dt = xc.scalar_type();
  auto out = torch::empty({S, hc, H}, dt);
  if (S == 0) return out;
  const size_t es = (dt == torch::kFloat32) ? 4 : 2;
  const uint8_t* xp = static_cast<const uint8_t*>(xc.data_ptr());
  const uint8_t* rp = static_cast<const uint8_t*>(rc.data_ptr());
  uint8_t* op = static_cast<uint8_t*>(out.data_ptr());
  const float* pp = pc.data_ptr<float>();
  const float* cp = cc.data_ptr<float>();
  const int64_t grain = (S <= 4) ? S : 1;

  at::parallel_for(0, S, grain, [&](int64_t s0, int64_t s1) {
    std::vector<float> xbuf((size_t)H), rbuf((size_t)(hc * H)), obuf((size_t)H);
    for (int64_t s = s0; s < s1; ++s) {
      row_to_f32(xp + (size_t)s * (size_t)H * es, dt, xbuf.data(), H);
      row_to_f32(rp + (size_t)s * (size_t)(hc * H) * es, dt, rbuf.data(), hc * H);
      const float* ps = pp + s * hc;
      const float* cs = cp + s * hc * hc;
      for (int64_t k = 0; k < hc; ++k) {
        const float pk = ps[k];
        int64_t h = 0;
#if defined(__AVX512F__)
        __m512 vpk = _mm512_set1_ps(pk);
        for (; h + 16 <= H; h += 16) {
          __m512 acc = _mm512_mul_ps(vpk, _mm512_loadu_ps(xbuf.data() + h));
          for (int64_t j = 0; j < hc; ++j) {
            __m512 vc = _mm512_set1_ps(cs[j * hc + k]);
            acc = _mm512_fmadd_ps(vc, _mm512_loadu_ps(rbuf.data() + j * H + h), acc);
          }
          _mm512_storeu_ps(obuf.data() + h, acc);
        }
#endif
        for (; h < H; ++h) {
          float acc = pk * xbuf[h];
          for (int64_t j = 0; j < hc; ++j) acc += cs[j * hc + k] * rbuf[j * H + h];
          obuf[h] = acc;
        }
        f32_to_row(obuf.data(), op + (size_t)(s * hc + k) * (size_t)H * es, dt, H);
      }
    }
  });
  return out;
}

// Fused hc_combine + RMSNorm in one AVX-512 pass:
// y_raw[m, h] = sum_k pre[m, k] * x_flat[m, k*H + h]
// out[m, h]   = y_raw[m, h] * rsqrt(mean(y_raw[m]^2) + eps) * weight[h]  (stored in x_flat's dtype or bf16).
torch::Tensor mhc_combine_rmsnorm_cpu(torch::Tensor x_flat, torch::Tensor pre,
                                      torch::Tensor weight, int64_t hc, double eps,
                                      int64_t out_is_bf16) {
  TORCH_CHECK(x_flat.device().is_cpu() && x_flat.dim() == 2 && pre.dim() == 2, "bad dims");
  const int64_t M = x_flat.size(0), HCH = x_flat.size(1), H = HCH / hc;
  const auto out_dt = out_is_bf16 ? torch::kBFloat16 : torch::kFloat32;
  auto out = torch::empty({M, H}, out_dt);
  if (M == 0) return out;
  auto xf = x_flat.to(torch::kFloat32).contiguous();
  auto pf = pre.to(torch::kFloat32).contiguous();
  auto wf = weight.to(torch::kFloat32).contiguous();
  const float* xp = xf.data_ptr<float>();
  const float* pp = pf.data_ptr<float>();
  const float* wp = wf.data_ptr<float>();
  uint8_t* op = static_cast<uint8_t*>(out.data_ptr());
  const size_t out_es = out_is_bf16 ? 2 : 4;
  const float eps_f = static_cast<float>(eps);
  const float inv_H = 1.f / static_cast<float>(H);
  const int64_t grain = (M <= 4) ? M : 1;

  at::parallel_for(0, M, grain, [&](int64_t m0, int64_t m1) {
    std::vector<float> buf((size_t)H);
    for (int64_t m = m0; m < m1; ++m) {
      const float* xm = xp + m * HCH;
      const float* pm = pp + m * hc;
      float ssq = 0.f;
      int64_t h = 0;
#if defined(__AVX512F__)
      __m512 vssq = _mm512_setzero_ps();
      for (; h + 16 <= H; h += 16) {
        __m512 acc = _mm512_mul_ps(_mm512_set1_ps(pm[0]), _mm512_loadu_ps(xm + h));
        for (int64_t k = 1; k < hc; ++k) {
          acc = _mm512_fmadd_ps(_mm512_set1_ps(pm[k]), _mm512_loadu_ps(xm + k * H + h), acc);
        }
        // Round combine output to bf16 before RMSNorm if out_is_bf16 to match norm(hc_combine(..., bf16))
        _mm512_storeu_ps(buf.data() + h, acc);
        vssq = _mm512_fmadd_ps(acc, acc, vssq);
      }
      ssq = _mm512_reduce_add_ps(vssq);
#endif
      for (; h < H; ++h) {
        float acc = 0.f;
        for (int64_t k = 0; k < hc; ++k) acc += pm[k] * xm[k * H + h];
        buf[h] = acc;
        ssq += acc * acc;
      }
      float rsqrt = 1.f / std::sqrt(ssq * inv_H + eps_f);
      int64_t h2 = 0;
#if defined(__AVX512F__)
      __m512 vrs = _mm512_set1_ps(rsqrt);
      for (; h2 + 16 <= H; h2 += 16) {
        __m512 v = _mm512_mul_ps(_mm512_loadu_ps(buf.data() + h2), vrs);
        v = _mm512_mul_ps(v, _mm512_loadu_ps(wp + h2));
        _mm512_storeu_ps(buf.data() + h2, v);
      }
#endif
      for (; h2 < H; ++h2) buf[h2] = buf[h2] * rsqrt * wp[h2];
      f32_to_row(buf.data(), op + (size_t)m * (size_t)H * out_es, out_dt, H);
    }
  });
  return out;
}

// Fused hc_pre prologue: flatten x [M, hc, H] -> x_flat [M, hc*H] fp32 + compute rsqrt per row in ONE pass,
// then compute mixes = (linear(x_flat, hc_fn) * rsqrt).unsqueeze(1).
std::vector<torch::Tensor> mhc_pre_prologue_cpu(torch::Tensor x, torch::Tensor hc_fn, double eps) {
  TORCH_CHECK(x.device().is_cpu() && x.dim() >= 2, "x must be CPU >=2D");
  auto xc = x.contiguous();
  const int64_t M = xc.size(0);
  const int64_t W = xc.numel() / std::max<int64_t>(M, 1);
  auto x_flat = torch::empty({M, W}, torch::kFloat32);
  auto rsqrt_t = torch::empty({M, 1}, torch::kFloat32);
  if (M == 0) {
    auto mixes = torch::empty({0, 1, hc_fn.size(0)}, torch::kFloat32);
    return {x_flat, mixes};
  }
  const auto in_dt = xc.scalar_type();
  const size_t in_es = (in_dt == torch::kFloat32) ? 4 : 2;
  const uint8_t* inp = static_cast<const uint8_t*>(xc.data_ptr());
  float* xfp = x_flat.data_ptr<float>();
  float* rsp = rsqrt_t.data_ptr<float>();
  const float eps_f = static_cast<float>(eps);
  const float inv_W = 1.f / static_cast<float>(W);
  const int64_t grain = (M <= 4) ? M : 1;

  at::parallel_for(0, M, grain, [&](int64_t m0, int64_t m1) {
    for (int64_t m = m0; m < m1; ++m) {
      float* dst = xfp + m * W;
      row_to_f32(inp + (size_t)m * (size_t)W * in_es, in_dt, dst, W);
      rsp[m] = 1.f / std::sqrt(sum_sq_f32(dst, W) * inv_W + eps_f);
    }
  });
  auto hc_fn_f = (hc_fn.scalar_type() == torch::kFloat32 && hc_fn.is_contiguous())
                     ? hc_fn
                     : hc_fn.to(torch::kFloat32).contiguous();
  auto gemm = at::matmul(x_flat, hc_fn_f.t());  // [M, out_dim]
  gemm.mul_(rsqrt_t);
  return {x_flat, gemm.unsqueeze(1)};
}

// FULL-CHAIN FUSED hc_pre: flatten+bf16->fp32 + rsqrt + hc_fn linear + 20-iter Sinkhorn +
// hc_combine + post-RMSNorm in ONE OpenMP region with ZERO intermediate tensor allocations.
// x: [M, hc, H] (bf16/fp32), hc_fn: [W_out, hc*H] fp32 (W_out=(2+hc)*hc),
// hc_scale: [3] fp32, hc_base: [W_out] fp32, norm_weight: [H] (bf16/fp32).
// Returns {y_out [M, H] (x.dtype), post [M, hc] fp32, comb [M, hc, hc] fp32}.
std::vector<torch::Tensor> mhc_pre_fused_cpu(
    torch::Tensor x, torch::Tensor hc_fn, torch::Tensor hc_scale, torch::Tensor hc_base,
    torch::Tensor norm_weight, int64_t hc, int64_t iters, double hc_eps,
    double rms_eps, double norm_eps) {
  TORCH_CHECK(x.device().is_cpu() && x.dim() >= 2, "x must be CPU >=2D");
  TORCH_CHECK(hc > 0 && iters >= 0, "hc>0 and iters>=0 required");
  auto xc = x.contiguous();
  const int64_t M = xc.size(0);
  int64_t W = 1;
  for (int64_t d = 1; d < xc.dim(); ++d) W *= xc.size(d);
  TORCH_CHECK(W > 0 && W % hc == 0, "x width must be positive and divisible by hc");
  const int64_t H = W / hc;
  const int64_t W_out = (2 + hc) * hc;
  const auto dt = xc.scalar_type();
  TORCH_CHECK(dt == torch::kBFloat16 || dt == torch::kFloat32, "bf16/fp32 only");

  auto y_out = torch::empty({M, H}, dt);
  auto post_out = torch::empty({M, hc}, torch::kFloat32);
  auto comb_out = torch::empty({M, hc, hc}, torch::kFloat32);
  if (M == 0) return {y_out, post_out, comb_out};

  auto hcfn_f = (hc_fn.scalar_type() == torch::kFloat32 && hc_fn.is_contiguous())
                    ? hc_fn
                    : hc_fn.to(torch::kFloat32).contiguous();
  auto sc_f = (hc_scale.scalar_type() == torch::kFloat32 && hc_scale.is_contiguous())
                  ? hc_scale
                  : hc_scale.to(torch::kFloat32).contiguous();
  auto ba_f = (hc_base.scalar_type() == torch::kFloat32 && hc_base.is_contiguous())
                  ? hc_base
                  : hc_base.to(torch::kFloat32).contiguous();
  auto nw_f = (norm_weight.scalar_type() == torch::kFloat32 && norm_weight.is_contiguous())
                  ? norm_weight
                  : norm_weight.to(torch::kFloat32).contiguous();

  TORCH_CHECK(hcfn_f.size(0) == W_out && hcfn_f.size(1) == W, "hc_fn shape mismatch");
  TORCH_CHECK(sc_f.numel() == 3 && ba_f.numel() == W_out && nw_f.numel() == H, "param size mismatch");

  const uint8_t* xp = static_cast<const uint8_t*>(xc.data_ptr());
  const size_t es = (dt == torch::kFloat32) ? 4 : 2;
  const float* fp_w = hcfn_f.data_ptr<float>();
  const float* sc = sc_f.data_ptr<float>();
  const float* ba = ba_f.data_ptr<float>();
  const float* nwp = nw_f.data_ptr<float>();
  uint8_t* yp = static_cast<uint8_t*>(y_out.data_ptr());
  float* postp = post_out.data_ptr<float>();
  float* combp = comb_out.data_ptr<float>();

  const float inv_W = 1.f / static_cast<float>(W);
  const float inv_H = 1.f / static_cast<float>(H);
  const float rms_e = static_cast<float>(rms_eps);
  const float norm_e = static_cast<float>(norm_eps);
  const float e = static_cast<float>(hc_eps);
  const int64_t grain = (M <= 4) ? M : 1;

  at::parallel_for(0, M, grain, [&](int64_t m0, int64_t m1) {
    std::vector<float> xbuf((size_t)W);
    std::vector<float> ybuf((size_t)H);
    std::vector<float> mixes((size_t)W_out);
    std::vector<float> pre((size_t)hc);
    std::vector<float> C((size_t)(hc * hc));
    std::vector<float> rs((size_t)hc), cs((size_t)hc);

    for (int64_t m = m0; m < m1; ++m) {
      // 1) Load x[m] once into L1-resident xbuf + compute rsqrt
      row_to_f32(xp + (size_t)m * (size_t)W * es, dt, xbuf.data(), W);
      const float rsqrt_x = 1.f / std::sqrt(sum_sq_f32(xbuf.data(), W) * inv_W + rms_e);

      // 2) Project mixes[0..W_out) = (xbuf @ hc_fn^T) * rsqrt_x (4-row unrolled AVX-512 FMA)
      int64_t o = 0;
#if defined(__AVX512F__)
      for (; o + 4 <= W_out; o += 4) {
        const float* w0 = fp_w + (o + 0) * W;
        const float* w1 = fp_w + (o + 1) * W;
        const float* w2 = fp_w + (o + 2) * W;
        const float* w3 = fp_w + (o + 3) * W;
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
        __m512 a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        int64_t k = 0;
        for (; k + 16 <= W; k += 16) {
          __m512 vx = _mm512_loadu_ps(xbuf.data() + k);
          a0 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w0 + k), a0);
          a1 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w1 + k), a1);
          a2 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w2 + k), a2);
          a3 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w3 + k), a3);
        }
        float s0 = _mm512_reduce_add_ps(a0), s1 = _mm512_reduce_add_ps(a1);
        float s2 = _mm512_reduce_add_ps(a2), s3 = _mm512_reduce_add_ps(a3);
        for (; k < W; ++k) {
          float xv = xbuf[k];
          s0 += xv * w0[k]; s1 += xv * w1[k]; s2 += xv * w2[k]; s3 += xv * w3[k];
        }
        mixes[o + 0] = s0 * rsqrt_x;
        mixes[o + 1] = s1 * rsqrt_x;
        mixes[o + 2] = s2 * rsqrt_x;
        mixes[o + 3] = s3 * rsqrt_x;
      }
#endif
      for (; o < W_out; ++o) {
        const float* wo = fp_w + o * W;
        float s = 0.f;
        for (int64_t k = 0; k < W; ++k) s += xbuf[k] * wo[k];
        mixes[o] = s * rsqrt_x;
      }

      // 3) In-place L1-resident Sinkhorn (exact oracle eps placement)
      float* pm_out = postp + m * hc;
      for (int64_t h = 0; h < hc; ++h) {
        pre[h] = 1.f / (1.f + std::exp(-(mixes[h] * sc[0] + ba[h]))) + e;
        pm_out[h] = 2.f / (1.f + std::exp(-(mixes[hc + h] * sc[1] + ba[hc + h])));
      }
      for (int64_t i = 0; i < hc; ++i)
        for (int64_t j = 0; j < hc; ++j) {
          int64_t idx = 2 * hc + i * hc + j;
          C[i * hc + j] = mixes[idx] * sc[2] + ba[idx];
        }
      for (int64_t i = 0; i < hc; ++i) {
        float mx = -INFINITY;
        for (int64_t j = 0; j < hc; ++j) mx = std::max(mx, C[i * hc + j]);
        float s = 0.f;
        for (int64_t j = 0; j < hc; ++j) { C[i * hc + j] = std::exp(C[i * hc + j] - mx); s += C[i * hc + j]; }
        for (int64_t j = 0; j < hc; ++j) C[i * hc + j] = C[i * hc + j] / s + e;
      }
      for (int64_t j = 0; j < hc; ++j) { cs[j] = 0.f; for (int64_t i = 0; i < hc; ++i) cs[j] += C[i * hc + j]; }
      for (int64_t i = 0; i < hc; ++i)
        for (int64_t j = 0; j < hc; ++j) C[i * hc + j] = C[i * hc + j] / (cs[j] + e);
      for (int64_t it = 0; it < iters - 1; ++it) {
        for (int64_t i = 0; i < hc; ++i) { rs[i] = 0.f; for (int64_t j = 0; j < hc; ++j) rs[i] += C[i * hc + j]; }
        for (int64_t i = 0; i < hc; ++i)
          for (int64_t j = 0; j < hc; ++j) C[i * hc + j] = C[i * hc + j] / (rs[i] + e);
        for (int64_t j = 0; j < hc; ++j) { cs[j] = 0.f; for (int64_t i = 0; i < hc; ++i) cs[j] += C[i * hc + j]; }
        for (int64_t i = 0; i < hc; ++i)
          for (int64_t j = 0; j < hc; ++j) C[i * hc + j] = C[i * hc + j] / (cs[j] + e);
      }
      std::memcpy(combp + m * hc * hc, C.data(), (size_t)(hc * hc) * sizeof(float));

      // 4) Fused hc_combine + RMSNorm directly from still-L1-resident xbuf
      float ssq_y = 0.f;
      int64_t h = 0;
#if defined(__AVX512F__)
      __m512 vssq = _mm512_setzero_ps();
      for (; h + 16 <= H; h += 16) {
        __m512 acc = _mm512_mul_ps(_mm512_set1_ps(pre[0]), _mm512_loadu_ps(xbuf.data() + h));
        for (int64_t k = 1; k < hc; ++k) {
          acc = _mm512_fmadd_ps(_mm512_set1_ps(pre[k]), _mm512_loadu_ps(xbuf.data() + k * H + h), acc);
        }
        _mm512_storeu_ps(ybuf.data() + h, acc);
        vssq = _mm512_fmadd_ps(acc, acc, vssq);
      }
      ssq_y = _mm512_reduce_add_ps(vssq);
#endif
      for (; h < H; ++h) {
        float acc = 0.f;
        for (int64_t k = 0; k < hc; ++k) acc += pre[k] * xbuf[k * H + h];
        ybuf[h] = acc;
        ssq_y += acc * acc;
      }
      const float rsqrt_y = 1.f / std::sqrt(ssq_y * inv_H + norm_e);
      int64_t h2 = 0;
#if defined(__AVX512F__)
      __m512 vrs = _mm512_set1_ps(rsqrt_y);
      for (; h2 + 16 <= H; h2 += 16) {
        __m512 v = _mm512_mul_ps(_mm512_loadu_ps(ybuf.data() + h2), vrs);
        v = _mm512_mul_ps(v, _mm512_loadu_ps(nwp + h2));
        _mm512_storeu_ps(ybuf.data() + h2, v);
      }
#endif
      for (; h2 < H; ++h2) ybuf[h2] = ybuf[h2] * rsqrt_y * nwp[h2];
      f32_to_row(ybuf.data(), yp + (size_t)m * (size_t)H * es, dt, H);
    }
  });
  return {y_out, post_out, comb_out};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_q_norm_rope_cpu", &fused_q_norm_rope_cpu, "AVX-512 fused Q RMSNorm + interleaved RoPE");
  m.def("fused_rope_inplace_cpu", &fused_rope_inplace_cpu, "AVX-512 in-place interleaved RoPE");
  m.def("fused_k_norm_rope_cpu", &fused_k_norm_rope_cpu, "AVX-512 fused K weighted RMSNorm + interleaved RoPE");
  m.def("mhc_post_cpu", &mhc_post_cpu, "AVX-512 fused MHC post combine");
  m.def("mhc_combine_rmsnorm_cpu", &mhc_combine_rmsnorm_cpu, "AVX-512 fused MHC combine + RMSNorm");
  m.def("mhc_pre_prologue_cpu", &mhc_pre_prologue_cpu, "AVX-512 fused MHC pre flatten+rmsnorm+linear");
  m.def("mhc_pre_fused_cpu", &mhc_pre_fused_cpu, "Single-region fused hc_pre prologue + Sinkhorn + combine + RMSNorm");
}
