"""Adversarial parity + microbenchmark validation for DSv4 Stage-1 C++/AVX-512 kernels."""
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


def test_indexer_shared():
    torch.manual_seed(42)
    for N, H, D, S in [(1, 64, 128, 16), (32, 64, 128, 32), (32, 64, 128, 256), (0, 64, 128, 32)]:
        q = torch.randn(N, H, D, dtype=torch.float32)
        ck_t = torch.randn(S, D, dtype=torch.float32)
        w = torch.randn(N, H, dtype=torch.float32)  # signed weights (adversarial)
        ref_scores = torch.einsum("nhd,sd->nhs", q, ck_t)
        ref = (torch.relu(ref_scores) * w.unsqueeze(-1)).sum(dim=1)
        out = ck.indexer_logits_shared(q, ck_t, w, lambda: ref)
        assert out.shape == (N, S) and torch.isfinite(out).all()
        if N > 0:
            c = cos_sim(out, ref)
            assert c >= 0.9995, f"indexer_logits_shared N={N} S={S} cos={c}"
    print("[PASS] indexer_logits_shared (small-S, large-S, signed weights, empty N=0)")


def test_sparse_attend_masked():
    torch.manual_seed(7)
    for N, H, D, K in [(1, 64, 512, 128), (32, 64, 512, 256), (8, 64, 512, 17), (0, 64, 512, 32)]:
        q = torch.randn(N, H, D, dtype=torch.float32)
        kv = torch.randn(K, D, dtype=torch.float32)
        mask = torch.rand(N, K) > 0.4
        if N > 1:
            mask[0].zero_()  # all-masked row (adversarial)
        sink = torch.randn(H, dtype=torch.float32)
        scale = D ** -0.5

        def ref_fn():
            if N == 0 or K == 0:
                return torch.zeros(N, H, D, dtype=torch.float32)
            sc = torch.matmul(q.reshape(N * H, D), kv.t()).reshape(N, H, K) * scale
            sc = sc.masked_fill(~mask.unsqueeze(1), float("-inf"))
            snk = sink.reshape(1, H, 1).expand(N, H, 1)
            pp = torch.nan_to_num(torch.cat([sc, snk], dim=-1).softmax(dim=-1)[..., :-1], nan=0.0)
            return torch.matmul(pp.reshape(N * H, K), kv).reshape(N, H, D)

        ref = ref_fn()
        out = ck.sparse_attend_masked(q, kv, mask, sink, scale, ref_fn)
        assert out.shape == (N, H, D) and torch.isfinite(out).all()
        if N > 0:
            c = cos_sim(out, ref)
            max_err = float((out - ref).abs().max())
            assert c >= 0.99999 and max_err < 1e-4, f"sparse_attend_masked N={N} K={K} cos={c} err={max_err}"
            if N > 1:
                assert float(out[0].abs().max()) == 0.0, "all-masked row must be 0"

    # Quick speedup check vs scalar fallback at N=32, K=256
    q = torch.randn(32, 64, 512, dtype=torch.float32)
    kv = torch.randn(256, 512, dtype=torch.float32)
    mask = torch.rand(32, 256) > 0.3
    sink = torch.randn(64, dtype=torch.float32)
    mod = ck._mod("sa", "sparse_attend.cpp")
    mod.sparse_attend_masked(q, kv, mask, sink, 512 ** -0.5)
    t0 = time.perf_counter()
    for _ in range(5):
        mod.sparse_attend_masked(q, kv, mask, sink, 512 ** -0.5)
    t_fast = (time.perf_counter() - t0) / 5
    t0 = time.perf_counter()
    for _ in range(2):
        mod.sparse_attend_masked_scalar(q, kv, mask, sink, 512 ** -0.5)
    t_scalar = (time.perf_counter() - t0) / 2
    print(f"[PASS] sparse_attend_masked (cos>=0.99999, all-masked=0, empty=0) | "
          f"N=32 K=256: fast={t_fast*1e3:.2f}ms vs scalar={t_scalar*1e3:.2f}ms ({t_scalar/t_fast:.2f}x)")


def test_elementwise_and_mhc():
    torch.manual_seed(123)
    T, H, D, rope_dim = 32, 64, 576, 64
    freqs_cis = torch.polar(torch.ones(512, rope_dim // 2), torch.randn(512, rope_dim // 2))
    freqs_real = torch.view_as_real(freqs_cis).flatten(-2).contiguous()
    pos = torch.randint(0, 512, (T,), dtype=torch.long)

    # 1) fused_q_norm_rope
    qin = torch.randn(T, H, D, dtype=torch.bfloat16)
    qout_c = torch.empty_like(qin)
    ck.fused_q_norm_rope(qin, qout_c, 1e-6, freqs_real, pos)
    x = qin.float()
    xn = x / torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    freq = freqs_real[pos].reshape(-1, rope_dim // 2, 2)
    fr, fi = freq[..., 0].unsqueeze(1), freq[..., 1].unsqueeze(1)
    rp = xn[..., D - rope_dim :].reshape(T, H, rope_dim // 2, 2)
    rot = torch.stack([rp[..., 0] * fr - rp[..., 1] * fi, rp[..., 0] * fi + rp[..., 1] * fr], dim=-1)
    qout_ref = xn.clone()
    qout_ref[..., D - rope_dim :] = rot.reshape(T, H, rope_dim)
    qout_ref = qout_ref.to(torch.bfloat16)
    for name, c_t, r_t in [
        ("q_norm_rope", qout_c, qout_ref),
    ]:
        c, e = cos_sim(c_t, r_t), float((c_t.float() - r_t.float()).abs().max())
        assert c >= 0.9999 and e <= 0.032, f"{name}: cos={c} err={e}"

    # 2) fused_k_norm_rope
    kv = torch.randn(T, 512, dtype=torch.bfloat16)
    kw = torch.randn(512, dtype=torch.bfloat16)
    kout_c = ck.fused_k_norm_rope(kv, kw, 1e-6, freqs_real, pos)
    xk = kv.float()
    xkn = xk * torch.rsqrt(xk.pow(2).mean(-1, keepdim=True) + 1e-6) * kw.float()
    rpk = xkn[:, 448:].reshape(T, rope_dim // 2, 2)
    rotk = torch.stack([rpk[..., 0] * freq[..., 0] - rpk[..., 1] * freq[..., 1],
                        rpk[..., 0] * freq[..., 1] + rpk[..., 1] * freq[..., 0]], dim=-1).reshape(T, rope_dim)
    kout_ref = torch.cat([xkn[:, :448], rotk], dim=-1).to(torch.bfloat16)
    assert cos_sim(kout_c, kout_ref) >= 0.9999

    # 3) mhc_pre_prologue + mhc_combine_rmsnorm + mhc_post
    M, hc, hidden = 32, 4, 2048
    xm = torch.randn(M, hc, hidden, dtype=torch.bfloat16)
    hc_fn = torch.randn((2 + hc) * hc, hc * hidden, dtype=torch.float32)
    xf_c, mixes_c = ck.mhc_pre_prologue(xm, hc_fn, 1e-6)
    xf_ref = xm.flatten(1).float()
    rs_ref = torch.rsqrt(xf_ref.square().mean(-1, keepdim=True) + 1e-6)
    mixes_ref = (F.linear(xf_ref, hc_fn) * rs_ref).unsqueeze(1)
    assert torch.equal(xf_c, xf_ref) and cos_sim(mixes_c, mixes_ref) >= 0.99999

    pre = torch.randn(M, hc, dtype=torch.float32)
    nw = torch.randn(hidden, dtype=torch.bfloat16)
    yc = ck.mhc_combine_rmsnorm(xf_c, pre, nw, hc, 1e-6, torch.bfloat16)
    y_comb = torch.einsum("mk,mkh->mh", pre, xf_ref.reshape(M, hc, hidden))
    y_ref = (y_comb * torch.rsqrt(y_comb.square().mean(-1, keepdim=True) + 1e-6) * nw.float()).to(torch.bfloat16)
    assert cos_sim(yc, y_ref) >= 0.9999

    xpost = torch.randn(M, hidden, dtype=torch.bfloat16)
    post = torch.randn(M, hc, dtype=torch.float32)
    comb = torch.randn(M, hc, hc, dtype=torch.float32)
    pout_c = ck.mhc_post(xpost, xm, post, comb)
    pout_ref = (post.unsqueeze(-1) * xpost.float().unsqueeze(1) +
                torch.einsum("sjk,sjh->skh", comb, xm.float())).to(torch.bfloat16)
    assert cos_sim(pout_c, pout_ref) >= 0.9999

    print("[PASS] dsv4_elementwise (q_norm_rope, k_norm_rope, mhc_pre_prologue, mhc_combine_rmsnorm, mhc_post)")


if __name__ == "__main__":
    test_indexer_shared()
    test_sparse_attend_masked()
    test_elementwise_and_mhc()
    print("ALL STAGE-1 KERNEL PARITY CHECKS PASSED")
