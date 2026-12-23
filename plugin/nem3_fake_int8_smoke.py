"""Env-gated in-place RTN INT8 fake-quant smoke hook for Nemotron-Cascade-3 routed MoE experts.

Inert unless NEM3_FAKE_INT8_MOE is set to 'w8a16' or 'w8a8'.
Quantizes ONLY the 23 routed relu2 MoE layers (93% of weights) via symmetric per-channel INT8 RTN;
in 'w8a8' mode also applies symmetric dynamic per-token INT8 RTN to MoE input activations.
"""

import os
import torch


def _rtn_per_channel_int8(w: torch.Tensor) -> torch.Tensor:
    # w: [E, N, K] BF16 -> per-(expert, out_channel) symmetric INT8 RTN
    wf = w.float()
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 127.0
    wq = torch.round(wf / scale).clamp(-127.0, 127.0) * scale
    return wq.to(w.dtype)


def _rtn_per_token_int8(x: torch.Tensor) -> torch.Tensor:
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 127.0
    xq = torch.round(xf / scale).clamp(-127.0, 127.0) * scale
    return xq.to(x.dtype)


def _install():
    mode = os.environ.get("NEM3_FAKE_INT8_MOE", "").strip().lower()
    if mode not in ("w8a16", "w8a8"):
        return

    from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod

    if getattr(UnquantizedFusedMoEMethod, "_nem3_int8_smoke_installed", False):
        return
    _orig_proc = UnquantizedFusedMoEMethod.process_weights_after_loading
    _orig_apply = UnquantizedFusedMoEMethod.apply

    def _proc_hook(self, layer):
        cfg = getattr(layer, "moe_runner_config", None)
        if cfg is not None and not cfg.is_gated and cfg.activation == "relu2":
            with torch.no_grad():
                layer.w13_weight.data.copy_(_rtn_per_channel_int8(layer.w13_weight.data))
                layer.w2_weight.data.copy_(_rtn_per_channel_int8(layer.w2_weight.data))
            print(f"[NEM3_FAKE_INT8_MOE={mode}] Quantized routed MoE weights {tuple(layer.w13_weight.shape)} & {tuple(layer.w2_weight.shape)}", flush=True)
        return _orig_proc(self, layer)

    def _apply_hook(self, layer, dispatch_output):
        cfg = getattr(layer, "moe_runner_config", None)
        if mode == "w8a8" and cfg is not None and not cfg.is_gated and cfg.activation == "relu2":
            dispatch_output = dispatch_output._replace(
                hidden_states=_rtn_per_token_int8(dispatch_output.hidden_states)
            )
        return _orig_apply(self, layer, dispatch_output)

    UnquantizedFusedMoEMethod.process_weights_after_loading = _proc_hook
    UnquantizedFusedMoEMethod.apply = _apply_hook
    UnquantizedFusedMoEMethod._nem3_int8_smoke_installed = True


_install()
