"""Hardware-agnostic request-bound per-layer capture for NemotronHModel (inert unless NEM3_LAYER_CAPTURE is set)."""

import os
import torch


def _install():
    out_path = os.environ.get("NEM3_LAYER_CAPTURE")
    if not out_path:
        return
    anchor_str = os.environ.get("NEM3_CAPTURE_ANCHOR_IDS", "")
    anchor_ids = [int(x) for x in anchor_str.split(",") if x.strip()] if anchor_str else []

    from sglang.srt.models.nemotron_h import NemotronHModel

    if getattr(NemotronHModel, "_nem3_cap_installed", False):
        return
    _orig_fwd = NemotronHModel.forward
    _done = {"saved": False}

    def _wrapped_fwd(self, input_ids, positions, forward_batch, inputs_embeds=None, pp_proxy_tensors=None, **kwargs):
        if _done["saved"]:
            return _orig_fwd(self, input_ids, positions, forward_batch, inputs_embeds=inputs_embeds, pp_proxy_tensors=pp_proxy_tensors, **kwargs)
        # Request-bind: reject warmup (token 0 repeats) and decode (len==1); capture real prompt prefill!
        ids_list = input_ids.detach().cpu().tolist() if input_ids is not None else []
        if len(ids_list) < 30 or len(set(ids_list)) < 10:
            return _orig_fwd(self, input_ids, positions, forward_batch, inputs_embeds=inputs_embeds, pp_proxy_tensors=pp_proxy_tensors, **kwargs)

        captured = {"input_ids": input_ids.detach().cpu().clone()}
        orig_layer_fwds = []

        def _make_wrapped(i, orig_fn):
            def _lf(*a, **kw):
                out = orig_fn(*a, **kw)
                hs, res = out
                val = (hs + res) if res is not None else hs
                captured[f"layer_{i}"] = val.detach().cpu().float().clone()
                return out
            return _lf

        for idx, layer in enumerate(self.layers):
            orig_fn = layer.forward
            orig_layer_fwds.append((layer, orig_fn))
            layer.forward = _make_wrapped(idx, orig_fn)

        def _emb_hook(mod, inp, out):
            t = out[0] if isinstance(out, tuple) else out
            captured["embed"] = t.detach().cpu().float().clone()
        eh = self.embed_tokens.register_forward_hook(_emb_hook)

        try:
            res = _orig_fwd(self, input_ids, positions, forward_batch, inputs_embeds=inputs_embeds, pp_proxy_tensors=pp_proxy_tensors, **kwargs)
        finally:
            eh.remove()
            for layer, orig_fn in orig_layer_fwds:
                layer.forward = orig_fn

        captured["final"] = res.detach().cpu().float().clone() if torch.is_tensor(res) else None
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        torch.save(captured, out_path)
        _done["saved"] = True
        print(f"[NEM3_LAYER_CAPTURE] SAVED {len(captured)} tensors to {out_path} (len={len(ids_list)})", flush=True)
        return res

    NemotronHModel.forward = _wrapped_fwd
    NemotronHModel._nem3_cap_installed = True


_install()
