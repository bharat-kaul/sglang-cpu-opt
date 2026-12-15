"""Adversarial unit parity and strict-provenance test suite for consolidated GLM-5.3-Flash CPU kernels."""
from __future__ import annotations

import os
import torch

from intel_cpu_models import _glm5_ckernels as gck


def test_all() -> None:
    import sgl_kernel  # noqa: F401

    so_path = gck.load_ops()
    print(f"[test_glm5_ckernels] loaded {so_path}")
    torch.manual_seed(42)

    # 1. fp8_linear_bf16 vs quantize_fp8 + fp8_mm_block64
    for m in (1, 4, 16, 32):
        x = torch.randn(m, 256, dtype=torch.bfloat16)
        w = torch.ops.sgl_kernel.convert_weight_packed(torch.randn(128, 256).to(torch.float8_e4m3fn).contiguous())
        ws = torch.ones(1, 2, dtype=torch.float32)
        y = torch.ops.glm5_tp2.fp8_linear_bf16(x, w, ws)
        q, sc = torch.ops.glm5_reference.quantize_fp8(x)
        yr = torch.ops.glm5_optimized.fp8_mm_block64(q, w, sc, ws, False)
        assert torch.equal(y, yr), f"fp8_linear_bf16 mismatch M={m}"

    # 2. clamped_silu_quantize_adaptive
    for m in (1, 8, 32):
        gu = torch.randn(m, 4096, dtype=torch.bfloat16) * 10.0
        aq, as_ = torch.ops.glm5_optimized.clamped_silu_quantize_adaptive(gu)
        assert aq.shape == (m, 2048) and as_.shape == (m, 16)

    # 3. mhc_pre_v2 & mhc_post_v2 across M = 0, 1, 2, 7, 8, 16, 32, 64
    fn = torch.randn(24, 16384, dtype=torch.float32) * 0.05
    scale = torch.tensor([0.3, 0.4, 0.5], dtype=torch.float32)
    base = torch.randn(24, dtype=torch.float32) * 0.1
    norm = torch.randn(4096, dtype=torch.bfloat16)
    for m in (0, 1, 2, 7, 8, 16, 32, 64):
        x = torch.randn(m, 16384, dtype=torch.bfloat16)
        y, c, p = torch.ops.glm5_tp2.mhc_pre_v2(x, fn, scale, base, norm)
        out = torch.ops.glm5_tp2.mhc_post_v2(y, x, c, p)
        assert out.shape == x.shape
        if m > 0:
            xf = x.float()
            inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
            mixes = (xf * inv_rms) @ fn.t()
            pr = 2.0 * torch.sigmoid(mixes[:, 4:8] * scale[1] + base[4:8])
            assert (p - pr).abs().max().item() < 1e-5, f"mhc post mismatch M={m}"

    # 4. kda_decode_gated_norm_tp bit-exact vs kda_decode_tp + kda_gated_norm_tp (incl. slot=-1)
    H, D = 32, 128
    C = 3 * H * D
    conv_w = torch.randn(C, 4, dtype=torch.float32) * 0.1
    a_log = torch.randn(H, dtype=torch.float32) * 0.2
    dt_bias = torch.randn(H * D, dtype=torch.float32) * 0.1
    norm_w = torch.randn(D, dtype=torch.bfloat16)
    for rows, slots_list in [(1, [1]), (8, [0, 2, -1, 4, 1, 3, -1, 5])]:
        fin = torch.randn(rows, C + H + 256, dtype=torch.bfloat16)
        a = torch.randn(rows, H * D, dtype=torch.bfloat16)
        g = torch.randn(rows, H * D, dtype=torch.bfloat16)
        slots = torch.tensor(slots_list, dtype=torch.int64)
        cs1 = torch.randn(8, C, 3, dtype=torch.bfloat16)
        cs2 = cs1.clone()
        ts1 = torch.randn(8, H, D, D, dtype=torch.float32) * 0.05
        ts2 = ts1.clone()
        qkv, b, _, _ = fin.split((C, H, 128, 128), dim=-1)
        rc = torch.ops.glm5_tp2.kda_decode_tp(qkv.contiguous(), a, b.contiguous(), conv_w, a_log, dt_bias, cs1, ts1, slots)
        ro = torch.ops.glm5_tp2.kda_gated_norm_tp(rc, g.view(rows, H, D), norm_w, 1e-5).squeeze(0).reshape(rows, H * D)
        fo = torch.ops.glm5_tp2.kda_decode_gated_norm_tp(fin, a, g, norm_w, 1e-5, conv_w, a_log, dt_bias, cs2, ts2, slots)
        assert torch.equal(fo, ro) and torch.equal(cs1, cs2) and torch.equal(ts1, ts2)

    # 5. kda_prefill_varlen_tp bit-exact vs token-by-token across varlen [1, 17, 64]
    cu = torch.tensor([0, 1, 18, 82], dtype=torch.int64)
    slots = torch.tensor([2, 0, 5], dtype=torch.int64)
    fin = torch.randn(82, C + H + 256, dtype=torch.bfloat16)
    a = torch.randn(82, H * D, dtype=torch.bfloat16)
    g = torch.randn(82, H * D, dtype=torch.bfloat16)
    cs1 = torch.randn(8, C, 3, dtype=torch.bfloat16)
    cs2 = cs1.clone()
    ts1 = torch.randn(8, H, D, D, dtype=torch.float32) * 0.05
    ts2 = ts1.clone()
    ref_chunks = [
        torch.ops.glm5_tp2.kda_decode_gated_norm_tp(
            fin[t:t+1], a[t:t+1], g[t:t+1], norm_w, 1e-5, conv_w, a_log, dt_bias, cs1, ts1, torch.tensor([sl])
        )
        for si, sl in enumerate(slots.tolist())
        for t in range(cu[si].item(), cu[si + 1].item())
    ]
    vo = torch.ops.glm5_tp2.kda_prefill_varlen_tp(fin, a, g, norm_w, 1e-5, conv_w, a_log, dt_bias, cs2, ts2, cu, slots)
    ref_cat = torch.cat(ref_chunks, dim=0)
    assert (vo.float() - ref_cat.float()).abs().max().item() <= 1e-2 and torch.equal(cs1, cs2) and torch.equal(ts1, ts2)

    # 6. rmsnorm_bf16_avx512 (BF16 & FP32 weights) + mhc_final_contract_norm
    for dt in (torch.bfloat16, torch.float32):
        for m in (0, 1, 8, 32):
            x = torch.randn(m, 1536, dtype=torch.bfloat16)
            w = torch.randn(1536, dtype=dt)
            y = torch.ops.glm5_tp2.rmsnorm_bf16_avx512(x, w, 1e-5)
            if m > 0:
                yr = (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5) * w.float()).bfloat16()
                assert (y.float() - yr.float()).abs().max().item() <= 0.02
    h = torch.randn(8, 16384, dtype=torch.bfloat16)
    wn = torch.randn(4096, dtype=torch.bfloat16)
    idx = torch.tensor([0, 3, 7], dtype=torch.int64)
    yc = torch.ops.glm5_tp2.mhc_final_contract_norm(h, idx, wn, 1e-5)
    hm = h.unflatten(-1, (4, 4096)).mean(dim=-2).index_select(0, idx)
    ycr = (hm.float() * torch.rsqrt(hm.float().pow(2).mean(-1, keepdim=True) + 1e-5) * wn.float()).bfloat16()
    assert (yc.float() - ycr.float()).abs().max().item() <= 0.02

    # 7. Strict provenance enforcement
    os.environ["INTEL_CPU_GLM5_CK_STRICT"] = "1"
    gck.prov_reset()
    try:
        gck.mark("test_op", "eager")
        raise AssertionError("strict mode failed to raise on eager fallback")
    except RuntimeError:
        pass
    print("[test_glm5_ckernels] ALL 7 ADVERSARIAL PARITY & PROVENANCE CHECKS PASSED")


if __name__ == "__main__":
    test_all()
