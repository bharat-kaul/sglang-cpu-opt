"""Adversarial parity + microbenchmark suite for M1 (mhc_pre_fused) and M2 (sparse_attend_masked_bf16_amx)."""
import os
import sys
import time
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ["INTEL_CPU_DSV4_DSA_CKERNEL"] = "1"
os.environ["INTEL_CPU_DSV4_CK_STRICT"] = "1"

from intel_cpu_models import _dsa_ckernels as ck


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    na, nb = af.norm(), bf.norm()
    if float(na) < 1e-12 and float(nb) < 1e-12:
        return 1.0
    return float(torch.dot(af, bf) / (na * nb + 1e-20))


def test_mhc_pre_fused():
    torch.manual_seed(17)
    hc, H, iters = 4, 2048, 20
    hc_eps, rms_eps, norm_eps = 1e-5, 1e-6, 1e-6
    W_out = (2 + hc) * hc
    hc_fn = torch.randn(W_out, hc * H, dtype=torch.float32) * 0.05
    hc_scale = torch.randn(3, dtype=torch.float32) * 0.5
    hc_base = torch.randn(W_out, dtype=torch.float32) * 0.2
    nw = torch.randn(H, dtype=torch.bfloat16)

    for M in (0, 1, 4, 32, 64):
        x = torch.randn(M, hc, H, dtype=torch.bfloat16)
        # Reference: Stage-1 multi-call chain
        if M > 0:
            xf, mixes = ck.mhc_pre_prologue(x, hc_fn, rms_eps)
            pre_r, post_r, comb_r = ck.mhc_sinkhorn(mixes, hc_scale, hc_base, hc, iters, hc_eps, lambda: None)
            y_r = ck.mhc_combine_rmsnorm(xf, pre_r.squeeze(1), nw, hc, norm_eps, x.dtype)
            post_r = post_r.squeeze(1)
            comb_r = comb_r.squeeze(1)
        y_f, post_f, comb_f = ck.mhc_pre_fused(x, hc_fn, hc_scale, hc_base, nw, hc, iters, hc_eps, rms_eps, norm_eps)
        assert y_f.shape == (M, H) and post_f.shape == (M, hc) and comb_f.shape == (M, hc, hc)
        assert torch.isfinite(y_f).all() and torch.isfinite(post_f).all() and torch.isfinite(comb_f).all()
        if M > 0:
            cy = cos_sim(y_f, y_r)
            cp = cos_sim(post_f, post_r)
            cc = cos_sim(comb_f, comb_r)
            assert cy >= 0.99999 and cp >= 0.99999 and cc >= 0.99999, f"M={M}: cy={cy} cp={cp} cc={cc}"

    # Microbenchmark at B=1 and B=32 (86 calls = 1 decode step)
    for M in (1, 32):
        x = torch.randn(M, hc, H, dtype=torch.bfloat16)
        ck.mhc_pre_fused(x, hc_fn, hc_scale, hc_base, nw, hc, iters, hc_eps, rms_eps, norm_eps)
        t0 = time.perf_counter()
        for _ in range(86):
            ck.mhc_pre_fused(x, hc_fn, hc_scale, hc_base, nw, hc, iters, hc_eps, rms_eps, norm_eps)
        t_fused = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        for _ in range(86):
            xf, mixes = ck.mhc_pre_prologue(x, hc_fn, rms_eps)
            pre_r, post_r, comb_r = ck.mhc_sinkhorn(mixes, hc_scale, hc_base, hc, iters, hc_eps, lambda: None)
            ck.mhc_combine_rmsnorm(xf, pre_r.squeeze(1), nw, hc, norm_eps, x.dtype)
        t_multi = (time.perf_counter() - t0) * 1e3
        print(f"[PASS] mhc_pre_fused M={M} (86 calls/step): fused={t_fused:.2f}ms vs multi={t_multi:.2f}ms ({t_multi/t_fused:.2f}x)")


def test_sparse_attend_bf16_amx():
    torch.manual_seed(99)
    H, D = 64, 512
    scale = D ** -0.5

    for N, K, dens in [(0, 64, 0.5), (1, 128, 0.8), (8, 512, 0.25), (32, 4096, 0.03125)]:
        q = torch.randn(N, H, D, dtype=torch.bfloat16) * 0.5
        kv = torch.randn(K, D, dtype=torch.bfloat16) * 0.5
        if N == 32 and K == 4096:
            mask = torch.zeros(N, K, dtype=torch.bool)
            for n in range(N):
                mask[n, n * 128 : (n + 1) * 128] = True
            mask[0].zero_()  # adversarial all-masked row
        else:
            mask = torch.rand(N, K) < dens
            if N > 1:
                mask[0].zero_()
        sink = torch.randn(H, dtype=torch.float32)

        def ref_fn():
            if N == 0 or K == 0:
                return torch.zeros(N, H, D, dtype=torch.float32)
            qf, kvf = q.float(), kv.float()
            sc = torch.matmul(qf.reshape(N * H, D), kvf.t()).reshape(N, H, K) * scale
            sc = sc.masked_fill(~mask.unsqueeze(1), float("-inf"))
            snk = sink.reshape(1, H, 1).expand(N, H, 1)
            pp = torch.nan_to_num(torch.cat([sc, snk], dim=-1).softmax(dim=-1)[..., :-1], nan=0.0)
            return torch.matmul(pp.reshape(N * H, K), kvf).reshape(N, H, D)

        ref = ref_fn()
        out = ck.sparse_attend_masked_bf16_amx(q, kv, mask, sink, scale, ref_fn)
        assert out.shape == (N, H, D) and torch.isfinite(out).all()
        if N > 0:
            c = cos_sim(out, ref)
            max_err = float((out - ref).abs().max())
            assert c >= 0.9999 and max_err < 5e-2, f"AMX N={N} K={K}: cos={c} err={max_err}"
            if N > 1:
                assert float(out[0].abs().max()) == 0.0, "all-masked row must be 0"

    # Microbenchmark vs FP32 sparse_attend_masked at S=128 (B=32, K=4096) and S=2048 (B=1, K=2048)
    for label, N, K, Ka in [("B32_S128 (3% mask)", 32, 4096, 128), ("B1_S2048 (long ctx)", 1, 2048, 2048)]:
        q = torch.randn(N, H, D, dtype=torch.bfloat16) * 0.5
        kv = torch.randn(K, D, dtype=torch.bfloat16) * 0.5
        mask = torch.zeros(N, K, dtype=torch.bool)
        for n in range(N):
            mask[n, n * Ka : min(K, (n + 1) * Ka)] = True
        sink = torch.randn(H, dtype=torch.float32)
        ck.sparse_attend_masked_bf16_amx(q, kv, mask, sink, scale, lambda: None)
        t0 = time.perf_counter()
        for _ in range(10):
            ck.sparse_attend_masked_bf16_amx(q, kv, mask, sink, scale, lambda: None)
        t_amx = (time.perf_counter() - t0) / 10 * 1e3
        qf, kvf = q.float(), kv.float()
        ck.sparse_attend_masked(qf, kvf, mask, sink, scale, lambda: None)
        t0 = time.perf_counter()
        for _ in range(10):
            ck.sparse_attend_masked(qf, kvf, mask, sink, scale, lambda: None)
        t_fp32 = (time.perf_counter() - t0) / 10 * 1e3
        print(f"[PASS] sparse_attend_bf16_amx {label}: AMX={t_amx:.2f}ms vs FP32={t_fp32:.2f}ms ({t_fp32/t_amx:.2f}x)")


if __name__ == "__main__":
    test_mhc_pre_fused()
    test_sparse_attend_bf16_amx()
    print("ALL M1+M2 KERNEL PARITY & MICROBENCH CHECKS PASSED")
