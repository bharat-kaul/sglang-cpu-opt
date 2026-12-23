"""CPU serving infrastructure & kernel wiring for Nemotron-Labs-Cascade-3-30B-A3B (no sglang/ fork).

Env toggles (all default-ON when NEM3_CPU_ALL=1, or individually gated for Phase-2 A/B):
  NEM3_CPU_MOE=1    -> K1 relu2_fused_moe_cpu (VNNI2 + AVX512-BF16 tinygemm + AMX brgemm)
  NEM3_CPU_SSD=1    -> K2 mamba2_chunk_scan_cpu (prefill chunked SSD, donor SGEMM)
  NEM3_CPU_SSU=1    -> K3 mamba2_selective_state_update_cpu (decode single-pass AVX-512)
  NEM3_CPU_NORM=1   -> K4 mamba2_gated_rmsnorm_cpu (group_size=512, norm_before_gate=False)
  NEM3_CPU_RELU2=1  -> K5 relu2_cpu (shared expert activation)
  NEM3_DISPATCH_AUDIT=1 -> record per-op c_kernel vs eager call counts
"""

from __future__ import annotations

import atexit
from collections import Counter, defaultdict
import json
import logging
import os
import time
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)

_INSTALLED = False
_DISPATCH_COUNTS: Counter[str] = Counter()
_TIME_MS: dict[str, float] = defaultdict(float)


def _flag(name: str, default: str = "1") -> bool:
    return os.environ.get(name, default) == "1"


def _record(op: str, impl: str, dt_s: float = 0.0) -> None:
    if os.environ.get("NEM3_DISPATCH_AUDIT") == "1":
        key = f"{op}:{impl}"
        _DISPATCH_COUNTS[key] += 1
        if dt_s > 0.0:
            _TIME_MS[key] += dt_s * 1e3
        if op == "relu2_fused_moe" and (_DISPATCH_COUNTS[key] % 200 == 0):
            _dump_dispatch_audit()


def get_dispatch_audit() -> dict[str, int]:
    return dict(_DISPATCH_COUNTS)


def _dump_dispatch_audit():
    if os.environ.get("NEM3_DISPATCH_AUDIT") == "1" and _DISPATCH_COUNTS:
        out = os.environ.get("NEM3_DISPATCH_AUDIT_OUT")
        summary = {
            "torch_num_threads": torch.get_num_threads(),
            "omp_num_threads_env": os.environ.get("OMP_NUM_THREADS"),
            "omp_wait_policy_env": os.environ.get("OMP_WAIT_POLICY"),
            "counts": dict(sorted(_DISPATCH_COUNTS.items())),
            "total_ms": {k: round(v, 2) for k, v in sorted(_TIME_MS.items())},
            "avg_ms": {
                k: round(_TIME_MS[k] / max(_DISPATCH_COUNTS[k], 1), 4)
                for k in sorted(_TIME_MS.keys())
            },
        }
        payload = json.dumps(summary, indent=2)
        if out:
            os.makedirs(os.path.dirname(out), exist_ok=True)
            with open(out, "w") as f:
                f.write(payload)
        print(f"[NEM3_DISPATCH_AUDIT]\n{payload}", flush=True)


atexit.register(_dump_dispatch_audit)


def _get_k():
    from kernels.nemotron_cascade3 import get_nem3_kernels
    return get_nem3_kernels()


# --- CPU causal_conv1d wrappers (reusing sgl_kernel donor conv.cpp) ---
def _cpu_causal_conv1d_fn(
    x,
    weight,
    bias=None,
    activation=None,
    conv_states=None,
    has_initial_state=None,
    cache_indices=None,
    query_start_loc=None,
    seq_lens_cpu=None,
    **kwargs,
):
    silu = activation in ("silu", "swish")
    # Upstream sgl_kernel.causal_conv1d_fwd_cpu varlen path hardcodes has_initial_state=False (conv.cpp:367);
    # route multi-chunk prefill (has_initial_state.any()) to our AVX-512 kernel, and fast-path to sgl_kernel donor (241 GB/s = 82.7% DRAM).
    need_init = has_initial_state is not None and bool(has_initial_state.any().item())
    if need_init and silu and weight.size(1) == 4 and x.size(0) % 64 == 0:
        _record("causal_conv1d_fwd", "c_kernel")
        x_tc = x.transpose(0, 1).contiguous()
        qsl = query_start_loc if query_start_loc is not None else torch.tensor([0, x_tc.size(0)], dtype=torch.int64)
        b_t = bias if bias is not None else torch.zeros((x_tc.size(1),), dtype=x_tc.dtype)
        return _get_k().causal_conv1d_fwd_avx512_cpu(
            x_tc, weight.contiguous(), b_t, qsl, conv_states, cache_indices, has_initial_state
        ).transpose(0, 1)
    if hasattr(torch.ops, "sgl_kernel") and hasattr(torch.ops.sgl_kernel, "causal_conv1d_fwd_cpu"):
        _record("causal_conv1d_fwd", "c_kernel")
        # sgl_kernel.causal_conv1d_fwd_cpu expects x transposed: stride(-2)==1 and stride(-1)==size(-2)
        if x.stride(-2) == 1 and x.stride(-1) == x.size(-2):
            x_t = x
        else:
            x_t = x.transpose(-2, -1).contiguous().transpose(-2, -1)
            if x_t.stride(-1) != x_t.size(-2):
                x_t = x_t.as_strided(x_t.shape, (1, x_t.size(-2)))
        w = weight.contiguous()
        qsl = query_start_loc.to(torch.int32) if query_start_loc is not None else None
        ci = cache_indices.to(torch.int32) if cache_indices is not None else None
        his = has_initial_state.to(torch.bool) if has_initial_state is not None else None
        return torch.ops.sgl_kernel.causal_conv1d_fwd_cpu(
            x_t, w, bias, conv_states, qsl, ci, his, silu, -1, False
        )
    # Fallback reference
    _record("causal_conv1d_fwd", "eager")
    C, T = x.shape
    width = weight.shape[1]
    out = torch.empty_like(x)
    qsl = query_start_loc.tolist() if query_start_loc is not None else [0, T]
    for s in range(len(qsl) - 1):
        t0, t1 = qsl[s], qsl[s + 1]
        xs = x[:, t0:t1].float()
        slot = int(cache_indices[s].item()) if cache_indices is not None else -1
        use_init = has_initial_state is not None and bool(has_initial_state[s].item()) and slot >= 0
        if use_init and conv_states is not None:
            init_st = conv_states[slot].float()  # [C, width-1]
            xs_pad = torch.cat([init_st, xs], dim=1)
        else:
            xs_pad = F.pad(xs, (width - 1, 0))
        if conv_states is not None and slot >= 0:
            conv_states[slot].copy_(xs_pad[:, -(width - 1) :].to(conv_states.dtype))
        ys = F.conv1d(xs_pad.unsqueeze(0), weight.float().unsqueeze(1), bias.float() if bias is not None else None, groups=C).squeeze(0)
        if silu:
            ys = F.silu(ys)
        out[:, t0:t1] = ys.to(x.dtype)
    return out


def _cpu_causal_conv1d_update(
    x,
    conv_state,
    weight,
    bias=None,
    activation=None,
    conv_state_indices=None,
    **kwargs,
):
    silu = activation in ("silu", "swish")
    if hasattr(torch.ops, "sgl_kernel") and hasattr(torch.ops.sgl_kernel, "causal_conv1d_update_cpu"):
        _record("causal_conv1d_update", "c_kernel")
        ci = conv_state_indices.to(torch.int32) if conv_state_indices is not None else None
        return torch.ops.sgl_kernel.causal_conv1d_update_cpu(
            x.contiguous(), conv_state, weight.contiguous(), bias, silu, None, ci, -1, False
        )
    _record("causal_conv1d_update", "eager")
    B, C = x.shape
    width = weight.shape[1]
    out = torch.empty_like(x)
    for b in range(B):
        slot = int(conv_state_indices[b].item()) if conv_state_indices is not None else b
        if slot < 0:
            out[b].zero_()
            continue
        st = conv_state[slot].float()  # [C, width-1]
        xb = x[b].float().unsqueeze(-1)  # [C, 1]
        win = torch.cat([st, xb], dim=-1)  # [C, width]
        conv_state[slot].copy_(win[:, 1:].to(conv_state.dtype))
        yb = (win * weight.float()).sum(dim=-1)
        if bias is not None:
            yb = yb + bias.float()
        if silu:
            yb = F.silu(yb)
        out[b] = yb.to(x.dtype)
    return out


# --- K2: CPU Mamba-2 prefill chunk_scan wrapper ---
def _cpu_mamba_chunk_scan_combined(
    x,
    dt,
    A,
    B,
    C,
    chunk_size,
    D=None,
    z=None,
    dt_bias=None,
    initial_states=None,
    cu_seqlens=None,
    dt_softplus=True,
    dt_limit=(0.0, float("inf")),
    out=None,
    return_varlen_states=False,
    return_final_states=False,
    return_track_states=False,
    state_dtype=None,
    **kwargs,
):
    # x: [1, T, H, head_dim], dt: [1, T, H], B/C: [1, T, G, N]
    x_2d = x.squeeze(0)
    dt_2d = dt.squeeze(0)
    B_2d = B.squeeze(0)
    C_2d = C.squeeze(0)
    T, H, head_dim = x_2d.shape
    N = B_2d.shape[-1]
    if cu_seqlens is None:
        cu_seqlens = torch.tensor([0, T], dtype=torch.int64, device=x.device)
    num_seqs = cu_seqlens.numel() - 1
    s_dtype = state_dtype or torch.float32
    varlen_states = (
        initial_states.to(torch.float32).clone()
        if initial_states is not None
        else torch.zeros((num_seqs, H, head_dim, N), dtype=torch.float32, device=x.device)
    )
    has_init = torch.ones((num_seqs,), dtype=torch.bool, device=x.device) if initial_states is not None else None
    sidx = torch.arange(num_seqs, dtype=torch.int64, device=x.device)
    D_t = D if D is not None else torch.zeros((H,), dtype=torch.float32, device=x.device)
    dtb_t = dt_bias if dt_bias is not None else torch.zeros((H,), dtype=torch.float32, device=x.device)

    if _flag("NEM3_CPU_SSD", "1"):
        _t0 = time.perf_counter()
        fn = _get_k().mamba2_chunk_scan_bf16_amx_cpu if _flag("NEM3_CPU_SSD_AMX", "1") else _get_k().mamba2_chunk_scan_cpu
        y = fn(
            x_2d, dt_2d, A, B_2d, C_2d, D_t, dtb_t, cu_seqlens,
            varlen_states, sidx, has_init, int(chunk_size), bool(dt_softplus),
            float(dt_limit[0]), float(dt_limit[1]),
        )
        _record("mamba2_chunk_scan", "c_kernel", time.perf_counter() - _t0)
    else:
        _record("mamba2_chunk_scan", "eager")
        G = B_2d.shape[1]
        y = torch.zeros((T, H, head_dim), dtype=torch.float32)
        for s in range(num_seqs):
            t0, t1 = int(cu_seqlens[s].item()), int(cu_seqlens[s + 1].item())
            st = varlen_states[s].clone()
            for t in range(t0, t1):
                dt_t = dt_2d[t].float() + dtb_t.float()
                if dt_softplus:
                    dt_t = F.softplus(dt_t)
                dt_t = torch.clamp(dt_t, float(dt_limit[0]), float(dt_limit[1]))
                dA = torch.exp(dt_t * A.float())[:, None, None]
                B_rep = B_2d[t].float().repeat_interleave(H // G, dim=0)
                C_rep = C_2d[t].float().repeat_interleave(H // G, dim=0)
                xt = x_2d[t].float()
                st = st * dA + (dt_t[:, None] * xt)[:, :, None] * B_rep[:, None, :]
                y[t] = torch.einsum("hdn,hn->hd", st, C_rep) + D_t.float()[:, None] * xt
            varlen_states[s] = st
        y = y.to(x.dtype)

    if out is not None:
        out.copy_(y.unsqueeze(0))
    vs = varlen_states.to(s_dtype) if return_varlen_states else None
    return (None, vs, None) if return_track_states else (y.unsqueeze(0), vs)


# --- K3: CPU Mamba-2 decode selective_state_update wrapper ---
def _cpu_selective_state_update(
    state,
    x,
    dt,
    A,
    B,
    C,
    D=None,
    z=None,
    dt_bias=None,
    dt_softplus=True,
    state_batch_indices=None,
    out=None,
    **kwargs,
):
    # Note: mamba.py expands dt to [B, H, head_dim], A to [H, head_dim, N], dt_bias/D to [H, head_dim]
    dt_2d = dt[:, :, 0] if dt.dim() == 3 else dt
    A_1d = A[:, 0, 0] if A.dim() == 3 else A
    dtb_1d = (dt_bias[:, 0] if dt_bias.dim() == 2 else dt_bias) if dt_bias is not None else torch.zeros_like(A_1d)
    D_1d = (D[:, 0] if D.dim() == 2 else D) if D is not None else torch.zeros_like(A_1d)
    idx = state_batch_indices if state_batch_indices is not None else torch.arange(x.shape[0], dtype=torch.int64)

    if _flag("NEM3_CPU_SSU", "1"):
        _t0 = time.perf_counter()
        y = _get_k().mamba2_selective_state_update_cpu(
            state, x, dt_2d, A_1d, B, C, D_1d, dtb_1d, idx, bool(dt_softplus), 0.0, float("inf")
        )
        _record("mamba2_selective_state_update", "c_kernel", time.perf_counter() - _t0)
    else:
        _record("mamba2_selective_state_update", "eager")
        BS, H, head_dim = x.shape
        G = B.shape[1]
        y = torch.zeros_like(x, dtype=torch.float32)
        for b in range(BS):
            slot = int(idx[b].item())
            if slot < 0 or slot >= state.shape[0]:
                continue
            dt_b = dt_2d[b].float() + dtb_1d.float()
            if dt_softplus:
                dt_b = F.softplus(dt_b)
            dA = torch.exp(dt_b * A_1d.float())[:, None, None]
            B_rep = B[b].float().repeat_interleave(H // G, dim=0)
            C_rep = C[b].float().repeat_interleave(H // G, dim=0)
            xb = x[b].float()
            st = state[slot].float() * dA + (dt_b[:, None] * xb)[:, :, None] * B_rep[:, None, :]
            state[slot].copy_(st.to(state.dtype))
            y[b] = torch.einsum("hdn,hn->hd", st, C_rep) + D_1d.float()[:, None] * xb
        y = y.to(x.dtype)

    if out is not None:
        out.copy_(y)
        return out
    return y


def install() -> None:
    """Install CPU Mamba-2 & ReLU^2 MoE hooks (idempotent, no sglang/ fork)."""
    global _INSTALLED
    if _INSTALLED:
        return

    from sglang.srt.utils import is_cpu
    if not is_cpu():
        return

    # 1. Bind MambaMixer2 causal_conv1d + chunk_scan + selective_state_update
    import sglang.srt.layers.attention.mamba.mamba as mamba_mod
    mamba_mod.causal_conv1d_fn = _cpu_causal_conv1d_fn
    mamba_mod.causal_conv1d_fn_triton = _cpu_causal_conv1d_fn
    mamba_mod.causal_conv1d_update = _cpu_causal_conv1d_update
    mamba_mod.causal_conv1d_update_triton = _cpu_causal_conv1d_update
    mamba_mod.mamba_chunk_scan_combined = _cpu_mamba_chunk_scan_combined
    mamba_mod.selective_state_update = _cpu_selective_state_update

    # 2. Bind Mixer2RMSNormGated.forward -> K4 mamba2_gated_rmsnorm_cpu
    from sglang.srt.layers.attention.mamba.mixer2_rms_norm_gated import Mixer2RMSNormGated

    def _cpu_gated_norm_forward(self, x, gate=None):
        if gate is None:
            return torch.ops.sgl_kernel.rmsnorm_cpu(x.contiguous(), self.weight, self.variance_epsilon)
        if _flag("NEM3_CPU_NORM", "1") and not getattr(self, "norm_before_gate", False):
            _record("mamba2_gated_rmsnorm", "c_kernel")
            return _get_k().mamba2_gated_rmsnorm_cpu(
                x, self.weight, gate, int(self.group_size), float(self.variance_epsilon)
            )
        _record("mamba2_gated_rmsnorm", "eager")
        T, D = x.shape
        u = x.float() * F.silu(gate.float())
        ug = u.view(T, D // self.group_size, self.group_size)
        inv_rms = torch.rsqrt(ug.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return ((ug * inv_rms).view(T, D) * self.weight.float()).to(x.dtype)

    Mixer2RMSNormGated.forward = _cpu_gated_norm_forward

    # 3a. Exempt MambaMixer2.conv1d (3D [C, 1, k] weight) and NemotronHMoE.gate (consumed by plain F.linear)
    # from UnquantizedLinearMethod CPU prepack (Playbook §5 Rule 3: weight-prepack vs consumption-path audit!)
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
    _orig_lin_process = UnquantizedLinearMethod.process_weights_after_loading

    def _nem3_lin_process(self, layer):
        pref = getattr(layer, "prefix", "")
        if hasattr(layer, "weight") and (
            layer.weight.dim() == 3
            or hasattr(layer, "e_score_correction_bias")
            or pref.endswith(".conv1d")
            or pref.endswith(".gate")
        ):
            layer._nem3_exempt_from_prepack = True
            return
        return _orig_lin_process(self, layer)

    UnquantizedLinearMethod.process_weights_after_loading = _nem3_lin_process

    # 3a2. Patch NemotronHMoE._forward_core_normal (CPU lacks aten::mm.dtype out_dtype=float32)
    from sglang.srt.models.nemotron_h import NemotronHMoE

    def _nem3_moe_forward_core_normal(self, hidden_states: torch.Tensor):
        assert getattr(self.gate, "_nem3_exempt_from_prepack", False), (
            "NemotronHMoE.gate weight was NOT exempted from CPU VNNI prepack!"
        )
        router_logits = F.linear(hidden_states.float(), self.gate.weight.float())
        shared_output = self.shared_experts(hidden_states) if self.shared_experts is not None else None
        topk_output = self.topk(hidden_states, router_logits)
        if self.use_latent_moe:
            hidden_states = self._apply_fc1_latent_proj(hidden_states)
        final_hidden_states = self.experts(hidden_states, topk_output)
        return final_hidden_states, shared_output

    NemotronHMoE._forward_core_normal = _nem3_moe_forward_core_normal

    # 3b. Bind non-gated relu2 FusedMoE CPU path (UnquantizedFusedMoEMethod)
    from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput
    from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod

    _orig_process = UnquantizedFusedMoEMethod.process_weights_after_loading
    _orig_apply = UnquantizedFusedMoEMethod.apply

    def _nem3_process_weights(self, layer):
        cfg = getattr(layer, "moe_runner_config", None)
        if cfg is not None and not cfg.is_gated and cfg.activation == "relu2":
            if _flag("NEM3_CPU_MOE_W8A16", "0"):
                k = _get_k()
                w1q, s1 = k.quantize_pack_w8a16_vnni2_3d(layer.w13_weight.data)
                w2q, s2 = k.quantize_pack_w8a16_vnni2_3d(layer.w2_weight.data)
                layer.w13_weight = torch.nn.Parameter(w1q, requires_grad=False)
                layer.w2_weight = torch.nn.Parameter(w2q, requires_grad=False)
                layer._nem3_w1_scales = s1
                layer._nem3_w2_scales = s2
                layer._nem3_w8a16_packed = True
                layer._nem3_vnni_packed = False
            elif _flag("NEM3_CPU_MOE", "1"):
                k = _get_k()
                layer.w13_weight = torch.nn.Parameter(k.pack_vnni2_bf16_3d(layer.w13_weight.data), requires_grad=False)
                layer.w2_weight = torch.nn.Parameter(k.pack_vnni2_bf16_3d(layer.w2_weight.data), requires_grad=False)
                layer._nem3_vnni_packed = True
                layer._nem3_w8a16_packed = False
            else:
                layer._nem3_vnni_packed = False
                layer._nem3_w8a16_packed = False
            return
        return _orig_process(self, layer)

    def _nem3_apply(self, layer, dispatch_output):
        cfg = getattr(layer, "moe_runner_config", None)
        if cfg is not None and not cfg.is_gated and cfg.activation == "relu2":
            x = dispatch_output.hidden_states
            topk_weights, topk_ids, _ = dispatch_output.topk_output
            rsf = getattr(cfg, "routed_scaling_factor", None)
            if (
                rsf is not None
                and float(rsf) != 1.0
                and not getattr(layer, "should_fuse_routed_scaling_factor_in_topk", False)
            ):
                topk_weights = topk_weights * float(rsf)
            if getattr(layer, "_nem3_w8a16_packed", False):
                _t0 = time.perf_counter()
                out = _get_k().relu2_fused_moe_w8a16_cpu(
                    x, layer.w13_weight, layer._nem3_w1_scales, layer.w2_weight, layer._nem3_w2_scales,
                    topk_weights, topk_ids,
                )
                _record("relu2_fused_moe_w8a16", "c_kernel", time.perf_counter() - _t0)
                return StandardCombineInput(hidden_states=out)
            if getattr(layer, "_nem3_vnni_packed", False) and _flag("NEM3_CPU_MOE", "1"):
                _t0 = time.perf_counter()
                out = _get_k().relu2_fused_moe_cpu(x, layer.w13_weight, layer.w2_weight, topk_weights, topk_ids)
                _record("relu2_fused_moe", "c_kernel", time.perf_counter() - _t0)
                return StandardCombineInput(hidden_states=out)
            _record("relu2_fused_moe", "eager")
            M, K = x.shape
            out = torch.zeros((M, K), dtype=torch.float32)
            for e in range(layer.w13_weight.shape[0]):
                tok_idx, k_idx = torch.where(topk_ids == e)
                if tok_idx.numel() == 0:
                    continue
                h = F.relu(F.linear(x[tok_idx], layer.w13_weight[e])).square()
                yo = F.linear(h, layer.w2_weight[e]).float()
                out.index_add_(0, tok_idx, yo * topk_weights[tok_idx, k_idx].float().unsqueeze(-1))
            return StandardCombineInput(hidden_states=out.to(x.dtype))
        return _orig_apply(self, layer, dispatch_output)

    UnquantizedFusedMoEMethod.process_weights_after_loading = _nem3_process_weights
    UnquantizedFusedMoEMethod.apply = _nem3_apply

    # 4. Bind NemotronHMLP shared-expert relu2 -> K5 relu2_cpu
    from sglang.srt.models.nemotron_h import NemotronHMLP
    _orig_mlp_fwd = NemotronHMLP.forward

    def _nem3_mlp_fwd(self, x):
        if _flag("NEM3_CPU_RELU2", "1") and getattr(self, "act_fn", None) is not None:
            up, _ = self.up_proj(x)
            _record("shared_relu2", "c_kernel")
            up = _get_k().relu2_cpu(up)
            out, _ = self.down_proj(up)
            return out
        return _orig_mlp_fwd(self, x)

    NemotronHMLP.forward = _nem3_mlp_fwd

    _INSTALLED = True
    logger.info("intel_cpu_models: Nemotron-Cascade-3 CPU Mamba-2 + ReLU^2 MoE hooks installed.")
