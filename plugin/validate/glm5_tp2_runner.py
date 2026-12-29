"""Consolidated GLM-5.3-Flash CPU TP2 runner with strict eager==0 provenance and D9-vs-D10 A/B.

Uses ONLY the self-contained plugin C++ library (``plugin/kernels/glm5/`` via ``_glm5_ckernels``)
and SGLang's installed ``sgl_kernel`` — zero scattered external ``.so`` files, zero ``sglang/`` fork.
"""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from time import perf_counter as clock

import torch
import torch.nn.functional as F
from torch import nn

from intel_cpu_models import _glm5_ckernels as gck

CHECKPOINT = Path(os.environ.get("GLM5_MODEL_PATH", "/scratch/bkaul/models/GLM-5.3-Flash"))


def fp8_mm(x: torch.Tensor, w: torch.Tensor, ws: torch.Tensor, op_tag: str) -> torch.Tensor:
    gck.mark(op_tag, "c_kernel")
    return torch.ops.glm5_tp2.fp8_linear_bf16(x, w, ws)


class TP2DenseMLP(nn.Module):
    def __init__(self, ck, layer_id: int, rank: int, tp_size: int = 2):
        super().__init__()
        p = f"model.language_model.layers.{layer_id}.mlp"
        g_w = ck.tensor(p + ".gate_proj.weight", (12288, 4096), torch.float8_e4m3fn)
        g_s = ck.tensor(p + ".gate_proj.weight_scale_inv", (96, 32), torch.float32)
        u_w = ck.tensor(p + ".up_proj.weight", (12288, 4096), torch.float8_e4m3fn)
        u_s = ck.tensor(p + ".up_proj.weight_scale_inv", (96, 32), torch.float32)
        d_w = ck.tensor(p + ".down_proj.weight", (4096, 12288), torch.float8_e4m3fn)
        d_s = ck.tensor(p + ".down_proj.weight_scale_inv", (32, 96), torch.float32)
        inter_l, sc_l = 12288 // tp_size, 96 // tp_size
        s0, s1 = rank * inter_l, (rank + 1) * inter_l
        sc0, sc1 = rank * sc_l, (rank + 1) * sc_l
        self.w13 = torch.ops.sgl_kernel.convert_weight_packed(torch.cat([g_w[s0:s1], u_w[s0:s1]], dim=0).contiguous())
        self.s13 = torch.cat([g_s[sc0:sc1], u_s[sc0:sc1]], dim=0).contiguous()
        self.w2 = torch.ops.sgl_kernel.convert_weight_packed(d_w[:, s0:s1].contiguous())
        self.s2 = d_s[:, sc0:sc1].contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gu = fp8_mm(x, self.w13, self.s13, "dense_mlp_fp8")
        gck.mark("clamped_silu_quant", "c_kernel")
        aq, as_ = torch.ops.glm5_optimized.clamped_silu_quantize_adaptive(gu)
        gck.mark("dense_mlp_fp8", "c_kernel")
        part = torch.ops.glm5_optimized.fp8_mm_block64(aq, self.w2, as_, self.s2, False)
        return torch.ops.glm5_tp2.shm_allreduce_bf16(part)


class TP2MoE(nn.Module):
    def __init__(self, ck, layer_id: int, rank: int, tp_size: int = 2):
        super().__init__()
        p = f"model.language_model.layers.{layer_id}.mlp"
        self.router = ck.tensor(p + ".gate.weight", (288, 4096), torch.bfloat16).float().contiguous()
        self.bias = ck.tensor(p + ".gate.e_score_correction_bias", (288,), torch.float32).contiguous()
        inter_l, sc_l = 2048 // tp_size, 16 // tp_size
        s0, s1 = rank * inter_l, (rank + 1) * inter_l
        sc0, sc1 = rank * sc_l, (rank + 1) * sc_l

        w13_list, s13_list, w2_list, s2_list = [], [], [], []
        for e in range(288):
            ep = f"{p}.experts.{e}"
            gw = ck.tensor(ep + ".gate_proj.weight", (2048, 4096), torch.float8_e4m3fn)
            gs = ck.tensor(ep + ".gate_proj.weight_scale_inv", (16, 32), torch.float32)
            uw = ck.tensor(ep + ".up_proj.weight", (2048, 4096), torch.float8_e4m3fn)
            us = ck.tensor(ep + ".up_proj.weight_scale_inv", (16, 32), torch.float32)
            dw = ck.tensor(ep + ".down_proj.weight", (4096, 2048), torch.float8_e4m3fn)
            ds = ck.tensor(ep + ".down_proj.weight_scale_inv", (32, 16), torch.float32)
            w13_list.append(torch.cat([gw[s0:s1], uw[s0:s1]], dim=0))
            s13_list.append(torch.cat([gs[sc0:sc1], us[sc0:sc1]], dim=0))
            w2_list.append(dw[:, s0:s1])
            s2_list.append(ds[:, sc0:sc1])
        self.w13 = torch.ops.sgl_kernel.convert_weight_packed(torch.stack(w13_list).contiguous())
        self.s13 = torch.stack(s13_list).contiguous()
        self.w2 = torch.ops.sgl_kernel.convert_weight_packed(torch.stack(w2_list).contiguous())
        self.s2 = torch.stack(s2_list).contiguous()

        sp = p + ".shared_experts"
        sgw = ck.tensor(sp + ".gate_proj.weight", (2048, 4096), torch.float8_e4m3fn)
        sgs = ck.tensor(sp + ".gate_proj.weight_scale_inv", (16, 32), torch.float32)
        suw = ck.tensor(sp + ".up_proj.weight", (2048, 4096), torch.float8_e4m3fn)
        sus = ck.tensor(sp + ".up_proj.weight_scale_inv", (16, 32), torch.float32)
        sdw = ck.tensor(sp + ".down_proj.weight", (4096, 2048), torch.float8_e4m3fn)
        sds = ck.tensor(sp + ".down_proj.weight_scale_inv", (32, 16), torch.float32)
        self.sw13 = torch.ops.sgl_kernel.convert_weight_packed(torch.cat([sgw[s0:s1], suw[s0:s1]], dim=0).contiguous())
        self.ss13 = torch.cat([sgs[sc0:sc1], sus[sc0:sc1]], dim=0).contiguous()
        self.sw2 = torch.ops.sgl_kernel.convert_weight_packed(sdw[:, s0:s1].contiguous())
        self.ss2 = sds[:, sc0:sc1].contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gck.mark("moe_parexp", "c_kernel")
        return torch.ops.glm5_tp2.moe_parexp_tp2(
            x, self.router, self.bias, self.w13, self.s13, self.w2, self.s2,
            self.sw13, self.ss13, self.sw2, self.ss2,
        )



def _dequant_fp8_b128(w_fp8: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    N, K = w_fp8.shape
    return (w_fp8.float().view(N // 128, 128, K // 128, 128) * s.view(N // 128, 1, K // 128, 1)).reshape(N, K)


def _quant_g128_i8(w_f: torch.Tensor):
    N, K = w_f.shape
    tg = w_f.view(N, K // 128, 128)
    sc = tg.abs().amax(dim=-1).clamp(min=1e-8) / 127.0
    q = torch.clamp(torch.round(tg / sc.unsqueeze(-1)), -127, 127).to(torch.int8).reshape(N, K).contiguous()
    sc_p = sc.view(N // 64, 64, K // 128).transpose(-2, -1).contiguous()
    return q, sc_p


class TP2MoEInt8G128(nn.Module):
    def __init__(self, ck, layer_id: int, rank: int, tp_size: int = 2):
        super().__init__()
        p = f"model.language_model.layers.{layer_id}.mlp"
        self.router = ck.tensor(p + ".gate.weight", (288, 4096), torch.bfloat16).float().contiguous()
        self.bias = ck.tensor(p + ".gate.e_score_correction_bias", (288,), torch.float32).contiguous()
        inter_l, sc_l = 2048 // tp_size, 16 // tp_size
        s0, s1 = rank * inter_l, (rank + 1) * inter_l
        sc0, sc1 = rank * sc_l, (rank + 1) * sc_l

        q13_l, s13_l, q2_l, s2_l = [], [], [], []
        for e in range(288):
            ep = f"{p}.experts.{e}"
            gw = _dequant_fp8_b128(ck.tensor(ep + ".gate_proj.weight", (2048, 4096), torch.float8_e4m3fn)[s0:s1],
                                   ck.tensor(ep + ".gate_proj.weight_scale_inv", (16, 32), torch.float32)[sc0:sc1])
            uw = _dequant_fp8_b128(ck.tensor(ep + ".up_proj.weight", (2048, 4096), torch.float8_e4m3fn)[s0:s1],
                                   ck.tensor(ep + ".up_proj.weight_scale_inv", (16, 32), torch.float32)[sc0:sc1])
            dw = _dequant_fp8_b128(ck.tensor(ep + ".down_proj.weight", (4096, 2048), torch.float8_e4m3fn)[:, s0:s1],
                                   ck.tensor(ep + ".down_proj.weight_scale_inv", (32, 16), torch.float32)[:, sc0:sc1])
            q13, sc13 = _quant_g128_i8(torch.cat([gw, uw], dim=0))
            q2, sc2 = _quant_g128_i8(dw)
            q13_l.append(q13); s13_l.append(sc13)
            q2_l.append(q2); s2_l.append(sc2)
        self.w13 = torch.ops.glm5_tp2.pack_int8_vnni4_3d(torch.stack(q13_l).contiguous())
        self.s13 = torch.stack(s13_l).contiguous()
        self.w2 = torch.ops.glm5_tp2.pack_int8_vnni4_3d(torch.stack(q2_l).contiguous())
        self.s2 = torch.stack(s2_l).contiguous()

        sp = p + ".shared_experts"
        sgw = _dequant_fp8_b128(ck.tensor(sp + ".gate_proj.weight", (2048, 4096), torch.float8_e4m3fn)[s0:s1],
                                ck.tensor(sp + ".gate_proj.weight_scale_inv", (16, 32), torch.float32)[sc0:sc1])
        suw = _dequant_fp8_b128(ck.tensor(sp + ".up_proj.weight", (2048, 4096), torch.float8_e4m3fn)[s0:s1],
                                ck.tensor(sp + ".up_proj.weight_scale_inv", (16, 32), torch.float32)[sc0:sc1])
        sdw = _dequant_fp8_b128(ck.tensor(sp + ".down_proj.weight", (4096, 2048), torch.float8_e4m3fn)[:, s0:s1],
                                ck.tensor(sp + ".down_proj.weight_scale_inv", (32, 16), torch.float32)[:, sc0:sc1])
        sq13, ssc13 = _quant_g128_i8(torch.cat([sgw, suw], dim=0))
        sq2, ssc2 = _quant_g128_i8(sdw)
        self.sw13 = torch.ops.glm5_tp2.pack_int8_vnni4_2d(sq13)
        self.ss13 = ssc13
        self.sw2 = torch.ops.glm5_tp2.pack_int8_vnni4_2d(sq2)
        self.ss2 = ssc2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gck.mark("moe_parexp", "c_kernel")
        return torch.ops.glm5_tp2.moe_parexp_int8_g128(
            x, self.router, self.bias, self.w13, self.s13, self.w2, self.s2,
            self.sw13, self.ss13, self.sw2, self.ss2,
        )


class TP2MoEBF16(nn.Module):
    def __init__(self, ck, layer_id: int, rank: int, tp_size: int = 2):
        super().__init__()
        p = f"model.language_model.layers.{layer_id}.mlp"
        self.router = ck.tensor(p + ".gate.weight", (288, 4096), torch.bfloat16).float().contiguous()
        self.bias = ck.tensor(p + ".gate.e_score_correction_bias", (288,), torch.float32).contiguous()
        inter_l, sc_l = 2048 // tp_size, 16 // tp_size
        s0, s1 = rank * inter_l, (rank + 1) * inter_l
        sc0, sc1 = rank * sc_l, (rank + 1) * sc_l

        w13_l, w2_l = [], []
        for e in range(288):
            ep = f"{p}.experts.{e}"
            gw = _dequant_fp8_b128(ck.tensor(ep + ".gate_proj.weight", (2048, 4096), torch.float8_e4m3fn)[s0:s1],
                                   ck.tensor(ep + ".gate_proj.weight_scale_inv", (16, 32), torch.float32)[sc0:sc1]).bfloat16()
            uw = _dequant_fp8_b128(ck.tensor(ep + ".up_proj.weight", (2048, 4096), torch.float8_e4m3fn)[s0:s1],
                                   ck.tensor(ep + ".up_proj.weight_scale_inv", (16, 32), torch.float32)[sc0:sc1]).bfloat16()
            dw = _dequant_fp8_b128(ck.tensor(ep + ".down_proj.weight", (4096, 2048), torch.float8_e4m3fn)[:, s0:s1],
                                   ck.tensor(ep + ".down_proj.weight_scale_inv", (32, 16), torch.float32)[:, sc0:sc1]).bfloat16()
            w13_l.append(torch.cat([gw, uw], dim=0))
            w2_l.append(dw)
        self.w13 = torch.ops.glm5_tp2.pack_bf16_vnni2_3d(torch.stack(w13_l).contiguous())
        self.w2 = torch.ops.glm5_tp2.pack_bf16_vnni2_3d(torch.stack(w2_l).contiguous())
        del w13_l, w2_l

        sp = p + ".shared_experts"
        sgw = _dequant_fp8_b128(ck.tensor(sp + ".gate_proj.weight", (2048, 4096), torch.float8_e4m3fn)[s0:s1],
                                ck.tensor(sp + ".gate_proj.weight_scale_inv", (16, 32), torch.float32)[sc0:sc1]).bfloat16()
        suw = _dequant_fp8_b128(ck.tensor(sp + ".up_proj.weight", (2048, 4096), torch.float8_e4m3fn)[s0:s1],
                                ck.tensor(sp + ".up_proj.weight_scale_inv", (16, 32), torch.float32)[sc0:sc1]).bfloat16()
        sdw = _dequant_fp8_b128(ck.tensor(sp + ".down_proj.weight", (4096, 2048), torch.float8_e4m3fn)[:, s0:s1],
                                ck.tensor(sp + ".down_proj.weight_scale_inv", (32, 16), torch.float32)[:, sc0:sc1]).bfloat16()
        self.sw13 = torch.ops.glm5_tp2.pack_bf16_vnni2_2d(torch.cat([sgw, suw], dim=0).contiguous())
        self.sw2 = torch.ops.glm5_tp2.pack_bf16_vnni2_2d(sdw.contiguous())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gck.mark("moe_parexp", "c_kernel")
        return torch.ops.glm5_tp2.moe_parexp_bf16(
            x, self.router, self.bias, self.w13, self.w2, self.sw13, self.sw2,
        )


class TP2KDA(nn.Module):
    def __init__(self, ck, layer_id: int, rank: int, tp_size: int = 2):
        super().__init__()
        self.layer_id = layer_id
        p = f"model.language_model.layers.{layer_id}.self_attn"
        self.h_local = 64 // tp_size
        self.d_local = 8192 // tp_size
        self.qkv_local = 3 * self.d_local
        h0, h1 = rank * self.h_local, (rank + 1) * self.h_local
        d0, d1 = rank * self.d_local, (rank + 1) * self.d_local

        qw = ck.tensor(p + ".q_proj.weight", (8192, 4096), torch.bfloat16)[d0:d1]
        kw = ck.tensor(p + ".k_proj.weight", (8192, 4096), torch.bfloat16)[d0:d1]
        vw = ck.tensor(p + ".v_proj.weight", (8192, 4096), torch.bfloat16)[d0:d1]
        bw = ck.tensor(p + ".b_proj.weight", (64, 4096), torch.bfloat16)[h0:h1]
        faw = ck.tensor(p + ".f_a_proj.weight", (128, 4096), torch.bfloat16)
        gaw = ck.tensor(p + ".g_a_proj.weight", (128, 4096), torch.bfloat16)
        self.w_in = torch.ops.sgl_kernel.convert_weight_packed(torch.cat([qw, kw, vw, bw, faw, gaw], dim=0).contiguous())

        self.w_fb = torch.ops.sgl_kernel.convert_weight_packed(
            ck.tensor(p + ".f_b_proj.weight", (8192, 128), torch.bfloat16)[d0:d1].contiguous())
        self.w_gb = torch.ops.sgl_kernel.convert_weight_packed(
            ck.tensor(p + ".g_b_proj.weight", (8192, 128), torch.bfloat16)[d0:d1].contiguous())
        self.w_o = torch.ops.sgl_kernel.convert_weight_packed(
            ck.tensor(p + ".o_proj.weight", (4096, 8192), torch.bfloat16)[:, d0:d1].contiguous())

        cq = ck.tensor(p + ".q_conv1d.weight", (8192, 1, 4), torch.bfloat16)[d0:d1]
        ckw = ck.tensor(p + ".k_conv1d.weight", (8192, 1, 4), torch.bfloat16)[d0:d1]
        cv = ck.tensor(p + ".v_conv1d.weight", (8192, 1, 4), torch.bfloat16)[d0:d1]
        self.conv_w = torch.cat([cq, ckw, cv], dim=0).squeeze(1).float().contiguous()
        self.a_log = ck.tensor(p + ".A_log", (64,), torch.float32)[h0:h1].contiguous()
        self.dt_bias = ck.tensor(p + ".dt_bias", (8192,), torch.float32)[d0:d1].contiguous()
        self.norm_w = ck.tensor(p + ".o_norm.weight", (128,), torch.bfloat16).contiguous()

    def forward(self, x, conv_state, temporal_state, slots, is_decode: bool, *, d10: bool = True):
        gck.mark("kda_proj_in", "c_kernel")
        y = torch.ops.sgl_kernel.weight_packed_linear(x, self.w_in, None, True)
        _, _, fa, ga = y.split((self.qkv_local, self.h_local, 128, 128), dim=-1)
        fg = torch.ops.sgl_kernel.weight_packed_linear(fa.contiguous(), self.w_fb, None, True)
        gg = torch.ops.sgl_kernel.weight_packed_linear(ga.contiguous(), self.w_gb, None, True)

        if d10:
            if is_decode or slots.numel() == x.shape[0]:
                gck.mark("kda_decode_gated_norm", "c_kernel")
                core = torch.ops.glm5_tp2.kda_decode_gated_norm_tp(
                    y, fg, gg, self.norm_w, 1e-5, self.conv_w, self.a_log, self.dt_bias,
                    conv_state, temporal_state, slots,
                )
            else:
                gck.mark("kda_prefill_varlen", "c_kernel")
                cu = torch.tensor([0, x.shape[0]], dtype=torch.int64)
                core = torch.ops.glm5_tp2.kda_prefill_varlen_tp(
                    y, fg, gg, self.norm_w, 1e-5, self.conv_w, self.a_log, self.dt_bias,
                    conv_state, temporal_state, cu, slots,
                )
        else:
            qkv, b, _, _ = y.split((self.qkv_local, self.h_local, 128, 128), dim=-1)
            if is_decode or slots.numel() == x.shape[0]:
                core = torch.ops.glm5_tp2.kda_decode_tp(
                    qkv.contiguous(), fg, b.contiguous(), self.conv_w, self.a_log, self.dt_bias,
                    conv_state, temporal_state, slots,
                )
            else:
                outs = [
                    torch.ops.glm5_tp2.kda_decode_tp(
                        qkv[t:t+1].contiguous(), fg[t:t+1], b[t:t+1].contiguous(),
                        self.conv_w, self.a_log, self.dt_bias, conv_state, temporal_state, slots,
                    )
                    for t in range(x.shape[0])
                ]
                core = torch.cat(outs, dim=1)
            core = torch.ops.glm5_tp2.kda_gated_norm_tp(
                core, gg.view(x.shape[0], self.h_local, 128), self.norm_w, 1e-5
            ).squeeze(0).reshape(x.shape[0], self.d_local).contiguous()

        gck.mark("kda_proj_out", "c_kernel")
        part = torch.ops.sgl_kernel.weight_packed_linear(core, self.w_o, None, True)
        return torch.ops.glm5_tp2.shm_allreduce_bf16(part)


class TP2MLA(nn.Module):
    def __init__(self, ck, layer_id: int, rank: int, tp_size: int = 2):
        super().__init__()
        from sglang.srt.layers.radix_attention import RadixAttention
        from glm5_cpu_reference.glm5_checkpoint_reference import load_indexer

        self.layer_id = layer_id
        p = f"model.language_model.layers.{layer_id}.self_attn"
        self.h_local = 64 // tp_size
        self.d_local = 16384 // tp_size
        sc_l = 128 // tp_size
        h0, h1 = rank * self.h_local, (rank + 1) * self.h_local
        d0, d1 = rank * self.d_local, (rank + 1) * self.d_local
        sc0, sc1 = rank * sc_l, (rank + 1) * sc_l

        qa_w = ck.tensor(p + ".q_a_proj.weight", (1536, 4096), torch.float8_e4m3fn)
        qa_s = ck.tensor(p + ".q_a_proj.weight_scale_inv", (12, 32), torch.float32)
        kva_w = ck.tensor(p + ".kv_a_proj_with_mqa.weight", (512, 4096), torch.float8_e4m3fn)
        kva_s = ck.tensor(p + ".kv_a_proj_with_mqa.weight_scale_inv", (4, 32), torch.float32)
        self.qkv_a_w = torch.ops.sgl_kernel.convert_weight_packed(torch.cat([qa_w, kva_w], dim=0).contiguous())
        self.qkv_a_s = torch.cat([qa_s, kva_s], dim=0).contiguous()

        self.q_norm_w = ck.tensor(p + ".q_a_layernorm.weight", (1536,), torch.bfloat16).contiguous()
        self.kv_norm_w = ck.tensor(p + ".kv_a_layernorm.weight", (512,), torch.bfloat16).contiguous()

        self.q_b_w = torch.ops.sgl_kernel.convert_weight_packed(
            ck.tensor(p + ".q_b_proj.weight", (16384, 1536), torch.float8_e4m3fn)[d0:d1].contiguous())
        self.q_b_s = ck.tensor(p + ".q_b_proj.weight_scale_inv", (128, 12), torch.float32)[sc0:sc1].contiguous()

        kv_b = ck.tensor(p + ".kv_b_proj.weight", (32768, 512), torch.bfloat16).unflatten(0, (64, 512))[h0:h1]
        k_b, v_b = kv_b.split((256, 256), dim=1)
        self.k_b_t = k_b.transpose(1, 2).contiguous()
        self.v_b_orig = v_b.contiguous()

        self.o_w = torch.ops.sgl_kernel.convert_weight_packed(
            ck.tensor(p + ".o_proj.weight", (4096, 16384), torch.float8_e4m3fn)[:, d0:d1].contiguous())
        self.o_s = ck.tensor(p + ".o_proj.weight_scale_inv", (32, 128), torch.float32)[:, sc0:sc1].contiguous()

        self.indexer = load_indexer(ck, layer_id)
        self.k_norm_w = self.indexer.k_norm.weight.detach().contiguous()
        self.idx_kg_w = torch.ops.sgl_kernel.convert_weight_packed(
            torch.cat([self.indexer.wk.weight, self.indexer.index_kpool_compress_gate], dim=0).contiguous()
        )
        self.attn_mqa = RadixAttention(
            num_heads=self.h_local, head_dim=512, scaling=256**-0.5, num_kv_heads=1, layer_id=layer_id, v_head_dim=512
        )

    def forward(self, x, positions, forward_batch, mla_parts=None, *, d10: bool = True):
        from sglang.srt.model_executor.forward_context import get_attn_backend

        is_fast_dec = (forward_batch.forward_mode.is_decode() and int(forward_batch.seq_lens_cpu.max()) <= 2048)
        t0 = clock()
        q_lora, latent = fp8_mm(x, self.qkv_a_w, self.qkv_a_s, "mla_qkv_a").split((1536, 512), dim=-1)
        gck.mark("mla_rmsnorm", "c_kernel")
        q_lora = torch.ops.glm5_tp2.rmsnorm_bf16_avx512(q_lora, self.q_norm_w, 1e-5)
        latent = torch.ops.glm5_tp2.rmsnorm_bf16_avx512(latent, self.kv_norm_w, 1e-5)
        t1 = clock()
        q_raw = fp8_mm(q_lora, self.q_b_w, self.q_b_s, "mla_q_b").view(x.shape[0], self.h_local, 256)
        t2 = clock()
        gck.mark("mla_absorb", "c_kernel")
        query = torch.ops.glm5_tp2.mla_bmm_heads_tp2(q_raw.contiguous(), self.k_b_t)
        t3 = clock()
        if is_fast_dec:
            backend = get_attn_backend()
            meta = backend._checked_metadata(forward_batch)
            pool = backend.token_to_kv_pool
            local_layer = self.layer_id - pool.start_layer
            kg = torch.ops.sgl_kernel.weight_packed_linear(x, self.idx_kg_w, None, True)
            key, scores = kg.split((128, 128), dim=-1)
            gck.mark("mla_rmsnorm", "c_kernel")
            key = torch.ops.glm5_tp2.rmsnorm_bf16_avx512(key, self.k_norm_w, 1e-5)
            scores = scores.contiguous()
            active = meta.lengths > 0
            gck.mark("mla_kpool_update", "c_kernel")
            torch.ops.glm5_tp2.kpool_decode_update_tp2(
                pool.get_index_k_with_scale_buffer(self.layer_id),
                pool._compress_tail_k[local_layer], pool._compress_tail_score[local_layer],
                key, scores, self.indexer.index_kpool_compress_ape,
                backend.req_to_token_pool.req_to_token, meta.requests, meta.lengths,
                torch.where(active, meta.locations, 0), (self.indexer.scale_fmt is not None),
            )
            t4 = clock()
            kv_cache = pool.get_key_buffer(self.layer_id).view(torch.uint8)
            gck.mark("mla_decode_dense", "c_kernel")
            out_lat = torch.ops.glm5_tp2.mla_decode_dense_tp2(
                query, latent, kv_cache, meta.locations, meta.lengths,
                meta.requests, backend.req_to_token_pool.req_to_token, 256**-0.5,
            )
            t5 = clock()
        else:
            indices = self.indexer(x, q_lora, positions, forward_batch, self.layer_id)
            t4 = clock()
            out_lat = self.attn_mqa(query, latent.unsqueeze(1), latent.unsqueeze(1), forward_batch, topk_indices=indices)
            t5 = clock()
        gck.mark("mla_expand", "c_kernel")
        exp = torch.ops.glm5_tp2.mla_bmm_heads_tp2(
            out_lat.reshape(x.shape[0], self.h_local, 512).contiguous(), self.v_b_orig
        ).reshape(x.shape[0], self.d_local)
        t6 = clock()
        part = fp8_mm(exp, self.o_w, self.o_s, "mla_o_proj")
        t7 = clock()
        out = torch.ops.glm5_tp2.shm_allreduce_bf16(part)
        t8 = clock()
        if mla_parts is not None:
            mla_parts["MLA:qkv_a+norms"] += t1 - t0
            mla_parts["MLA:q_b_proj"] += t2 - t1
            mla_parts["MLA:absorb_query"] += t3 - t2
            mla_parts["MLA:indexer"] += t4 - t3
            mla_parts["MLA:attn_mqa"] += t5 - t4
            mla_parts["MLA:expand_values"] += t6 - t5
            mla_parts["MLA:o_proj"] += t7 - t6
            mla_parts["MLA:allreduce"] += t8 - t7
        return out


class TP2Model(nn.Module):
    def __init__(self, rank: int, tp_size: int = 2):
        super().__init__()
        from glm5_cpu_reference.glm5_checkpoint_reference import Glm5NativeCheckpoint

        self.rank = rank
        self.tp_size = tp_size
        self.layers = nn.ModuleList()
        with Glm5NativeCheckpoint(
            CHECKPOINT,
            config_sha256="bb8f01c42cb92a52ca72e65afb4d5bd8d11aef083cd210e8de25dfb904f23e9f",
            index_sha256="3c3f40366a53c3fd7974b4eab7881a365a98c2a4329150befebab99fe7c18b05",
        ) as ck:
            self.embed = ck.tensor("model.language_model.embed_tokens.weight", (154880, 4096), torch.bfloat16).clone()
            self.final_norm_w = ck.tensor("model.language_model.norm.weight", (4096,), torch.bfloat16).contiguous()
            v_local = 154880 // tp_size
            v0, v1 = rank * v_local, (rank + 1) * v_local
            self.lm_head_w = torch.ops.sgl_kernel.convert_weight_packed(
                ck.tensor("lm_head.weight", (154880, 4096), torch.bfloat16)[v0:v1].contiguous()
            )
            for l in range(45):
                p = f"model.language_model.layers.{l}"
                is_kda = (l % 4 != 3)
                layer = nn.Module()
                layer.is_kda = is_kda
                layer.is_moe = (l >= 3)
                for st in ("attn", "ffn"):
                    setattr(layer, f"hc_{st}_fn", ck.tensor(f"{p}.hc_{st}_fn", (24, 16384), torch.bfloat16).float().contiguous())
                    setattr(layer, f"hc_{st}_scale", ck.tensor(f"{p}.hc_{st}_scale", (3,), torch.float32).contiguous())
                    setattr(layer, f"hc_{st}_base", ck.tensor(f"{p}.hc_{st}_base", (24,), torch.float32).contiguous())
                layer.in_norm_w = ck.tensor(f"{p}.input_layernorm.weight", (4096,), torch.bfloat16).contiguous()
                layer.post_norm_w = ck.tensor(f"{p}.post_attention_layernorm.weight", (4096,), torch.bfloat16).contiguous()
                layer.self_attn = TP2KDA(ck, l, rank, tp_size) if is_kda else TP2MLA(ck, l, rank, tp_size)
                if os.environ.get('GLM_MOE_INT8_G128', '0') == '1':
                    moe_cls = TP2MoEInt8G128
                elif os.environ.get('GLM_MOE_BF16', '0') == '1':
                    moe_cls = TP2MoEBF16
                else:
                    moe_cls = TP2MoE
                layer.mlp = moe_cls(ck, l, rank, tp_size) if l >= 3 else TP2DenseMLP(ck, l, rank, tp_size)
                self.layers.append(layer)

    def forward_logits(self, input_ids, positions, forward_batch, logit_rows, kda_conv, kda_temp, kda_slots, is_decode: bool, *, d10: bool = True, parts=None):
        t0 = clock()
        h = F.embedding(input_ids, self.embed).repeat(1, 4).contiguous()
        if parts is not None:
            parts["embed+head"] += clock() - t0
        for idx, layer in enumerate(self.layers):
            ta = clock()
            gck.mark("mhc_pre", "c_kernel")
            x, comb, post = torch.ops.glm5_tp2.mhc_pre_v2(h, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, layer.in_norm_w)
            tb = clock()
            if layer.is_kda:
                a_out = layer.self_attn(x, kda_conv[idx], kda_temp[idx], kda_slots, is_decode, d10=d10)
            else:
                a_out = layer.self_attn(x, positions, forward_batch, mla_parts=parts, d10=d10)
            tc = clock()
            gck.mark("mhc_post", "c_kernel")
            h = torch.ops.glm5_tp2.mhc_post_v2(a_out, h, comb, post)
            gck.mark("mhc_pre", "c_kernel")
            x, comb, post = torch.ops.glm5_tp2.mhc_pre_v2(h, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, layer.post_norm_w)
            td = clock()
            m_out = layer.mlp(x)
            te = clock()
            gck.mark("mhc_post", "c_kernel")
            h = torch.ops.glm5_tp2.mhc_post_v2(m_out, h, comb, post)
            tf = clock()
            if parts is not None:
                parts["mHC"] += (tb - ta) + (td - tc) + (tf - te)
                parts["KDA" if layer.is_kda else "MLA"] += (tc - tb)
                parts["MoE" if layer.is_moe else "Dense MLP"] += (te - td)
        tg = clock()
        gck.mark("mhc_final_contract_norm", "c_kernel")
        sel = torch.ops.glm5_tp2.mhc_final_contract_norm(h, logit_rows.to(torch.int64), self.final_norm_w, 1e-5)
        gck.mark("lm_head", "c_kernel")
        local_logits = torch.ops.sgl_kernel.weight_packed_linear(sel, self.lm_head_w, None, True).float().contiguous()
        full_logits = torch.ops.glm5_tp2.shm_allgather_fp32(local_logits)
        if parts is not None:
            parts["embed+head"] += clock() - tg
        return full_logits


def main():
    gck.apply_default_preset()
    rank = int(os.environ.get("GLM_TP2_RANK", "0"))
    tp_size = int(os.environ.get("GLM_TP_SIZE", "2"))
    threads = int(os.environ.get("OMP_NUM_THREADS", "32"))
    rep = int(os.environ.get("GLM_TP2_REPLICA", "0"))
    shm_path = os.environ.get("GLM_TP2_SHM")

    import sgl_kernel  # noqa: F401
    so_path = gck.load_ops(shm_path=shm_path, rank=rank if shm_path else None, world_size=tp_size)
    torch.set_num_threads(threads)

    from glm5_integration_batches import BatchWorkload, COHORTS
    from glm5_cpu_reference.glm5_runtime_reference import Glm5ReferenceRuntime

    COHORTS["gsm"] = (1, 512, 2)

    class Request(BatchWorkload):
        prepare = Glm5ReferenceRuntime.prepare

        def __init__(self):
            super().__init__("gsm")
            self.max_context, self.request, self.length, self.last_location = 512, int(self.rows[0]), 0, -1

    probe_root = Path("/data/nfs_home/bkaul/glm5-campaign-20261115/reference-probes/gsm-reason-pilot-v1")
    ids = json.loads((probe_root / "protocol.json").read_text())["rows"]["256"]["prompt_ids"]
    expected = json.loads((probe_root / "run-418169/clean.json").read_text())["tokens"][:2]
    chunks = [ids[:8]] + [ids[i:i + 64] for i in range(8, len(ids), 64)]

    def make_kda_state(cap):
        h_local = 64 // tp_size
        c_local = 3 * h_local * 128
        conv = {i: torch.zeros((cap, c_local, 3), dtype=torch.bfloat16) for i in range(45) if i % 4 != 3}
        temp = {i: torch.zeros((cap, h_local, 128, 128), dtype=torch.float32) for i in range(45) if i % 4 != 3}
        return conv, temp

    with torch.inference_mode():
        t_load = clock()
        model = TP2Model(rank, tp_size=tp_size).eval()
        load_s = clock() - t_load

        rows = []
        saved_logits = {}

        # 1. B1 GSM8K Q256 (chunked prefill + decode A/B: D9 path vs D10 consolidated path)
        for mode, d10 in (("b1_warm", True), ("b1_d9_0", False), ("b1_d10_0", True), ("b1_d10_1", True), ("b1_d9_1", False), ("b1_parts", True)):
            w = Request()
            k_conv, k_temp = make_kda_state(3)
            k_slots = torch.tensor([1], dtype=torch.int64)
            t_pf = clock()
            for chunk in chunks:
                t = torch.tensor(chunk)
                b = w.prepare(t, decode=False)
                with w.context():
                    logits = model.forward_logits(t, b.positions, b, torch.tensor([len(t) - 1]), k_conv, k_temp, k_slots, False, d10=d10)
                tok = int(logits.argmax())
            pf_wall = clock() - t_pf

            if mode == "b1_parts":
                gck.prov_reset()
            parts = Counter() if mode == "b1_parts" else None
            t = torch.tensor([tok])
            b = w.prepare(t, decode=True)
            t0 = clock()
            with w.context():
                logits = model.forward_logits(t, b.positions, b, torch.tensor([0]), k_conv, k_temp, k_slots, True, d10=d10, parts=parts)
            elapsed = clock() - t0
            nxt = int(logits.argmax())
            if mode == "b1_parts":
                gaps = gck.prov_gate()
                assert not gaps, f"Strict provenance gate FAILED: {gaps}"
            if rank == 0:
                if mode == "b1_d10_0":
                    saved_logits["b1"] = logits.cpu().clone()
                rows.append(dict(workload="b1_prefill", mode=mode, wall=pf_wall, toks=[tok], parts={}))
                rows.append(dict(workload="b1", mode=mode, wall=elapsed, toks=[tok, nxt], match=([tok, nxt] == expected), parts=dict(parts or {})))
                print(f"rep{rep} B1 {mode}: pf={pf_wall*1000:.1f}ms dec={elapsed*1000:.1f}ms match={[tok, nxt]==expected}", dict(parts or {}), flush=True)
            del w

        # 2. B8 m8 (prefill + decode A/B)
        for mode, d10 in (("b8_warm", True), ("b8_d9_0", False), ("b8_d10_0", True), ("b8_d10_1", True), ("b8_d9_1", False), ("b8_parts", True)):
            w = BatchWorkload("m8")
            k_conv, k_temp = make_kda_state(10)
            k_slots = torch.arange(1, 9, dtype=torch.int64)
            for phase, batch_ids, batch, logit_rows in w:
                if phase == "decode":
                    parts = Counter() if mode == "b8_parts" else None
                    t0 = clock()
                    with w.context():
                        logits = model.forward_logits(batch_ids, batch.positions, batch, logit_rows, k_conv, k_temp, k_slots, True, d10=d10, parts=parts)
                    elapsed = clock() - t0
                    toks = logits.argmax(dim=-1).tolist()
                    if rank == 0:
                        if mode == "b8_d10_0":
                            saved_logits["b8"] = logits.cpu().clone()
                        rows.append(dict(workload="b8", mode=mode, wall=elapsed, toks=toks, parts=dict(parts or {})))
                        print(f"rep{rep} B8 {mode}: {elapsed*1000:.1f}ms toks={toks}", dict(parts or {}), flush=True)
                else:
                    t0 = clock()
                    with w.context():
                        _ = model.forward_logits(batch_ids, batch.positions, batch, logit_rows, k_conv, k_temp, k_slots, False, d10=d10)
                    if rank == 0 and mode in ("b8_d9_0", "b8_d9_1", "b8_d10_0", "b8_d10_1"):
                        rows.append(dict(workload="b8_prefill", mode=mode, wall=clock() - t0, toks=[], parts={}))
            del w

        # 3. 16-token greedy GSM8K Q256 parity check on D10
        w = Request()
        k_conv, k_temp = make_kda_state(3)
        k_slots = torch.tensor([1], dtype=torch.int64)
        for chunk in chunks:
            t = torch.tensor(chunk)
            b = w.prepare(t, decode=False)
            with w.context():
                logits = model.forward_logits(t, b.positions, b, torch.tensor([len(t) - 1]), k_conv, k_temp, k_slots, False, d10=True)
            tok = int(logits.argmax())
        gen = [tok]
        for _ in range(15):
            t = torch.tensor([tok])
            b = w.prepare(t, decode=True)
            with w.context():
                logits = model.forward_logits(t, b.positions, b, torch.tensor([0]), k_conv, k_temp, k_slots, True, d10=True)
            tok = int(logits.argmax())
            gen.append(tok)
        if rank == 0:
            rows.append(dict(workload="gsm256_gen16", mode="gen16", wall=0.0, toks=gen, parts={}))
            print(f"rep{rep} gen16:", gen, flush=True)
        del w

        if rank == 0:
            torch.save(saved_logits, Path("tp2_logits.pt"))
            identity = dict(
                job=os.environ.get("SLURM_JOB_ID", "local"),
                node=os.uname().nodename,
                replica=rep,
                so_path=str(so_path),
                threads_per_rank=threads,
                tp_size=tp_size,
                total_threads=tp_size * threads,
                spin=os.environ.get("GOMP_SPINCOUNT", "3000"),
                load_s=load_s,
                provenance=gck.prov_snapshot(),
                provenance_gaps=gck.prov_gate(),
            )
            Path("clean.json").write_text(json.dumps(dict(identity=identity, rows=rows), indent=2, allow_nan=False))
            Path("steps.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


if __name__ == "__main__":
    main()
