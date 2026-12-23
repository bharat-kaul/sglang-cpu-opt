"""External CPU plugin override for NemotronHForCausalLM (Nemotron-Labs-Cascade-3-30B-A3B).

Registered via SGLANG_EXTERNAL_MODEL_PACKAGE=intel_cpu_models (no fork of sglang/).
"""

from __future__ import annotations

from intel_cpu_models import _nem3_cpu_infra
from intel_cpu_models._cpu_enablement import CpuEnablementMixin
from sglang.srt.models.nemotron_h import (
    NemotronHForCausalLM as _UpstreamNemotronHForCausalLM,
)

_nem3_cpu_infra.install()


class NemotronHForCausalLM(CpuEnablementMixin, _UpstreamNemotronHForCausalLM):
    CPU_ENABLEMENT = {
        "dense_gemm": {"kernel": "intel_amx weight_packed_linear (BF16 VNNI)", "donor": "llama/olmo2"},
        "rms_norm": {"kernel": "sgl_kernel.rmsnorm_cpu", "donor": "llama"},
        "attention_gqa_nope": {"kernel": "intel_amx RadixAttention (NoPE GQA 32Q/2KV)", "donor": "llama"},
        "causal_conv1d": {"kernel": "sgl_kernel.causal_conv1d_{fwd,update}_cpu", "donor": "sgl_kernel/mamba"},
        "relu2_fused_moe": {"kernel": "nem3_cpu_kernels.relu2_fused_moe_cpu (K1)", "status": "AUTHORED"},
        "mamba2_chunk_scan": {"kernel": "nem3_cpu_kernels.mamba2_chunk_scan_cpu (K2)", "status": "AUTHORED"},
        "mamba2_selective_state_update": {"kernel": "nem3_cpu_kernels.mamba2_selective_state_update_cpu (K3)", "status": "AUTHORED"},
        "mamba2_gated_rmsnorm": {"kernel": "nem3_cpu_kernels.mamba2_gated_rmsnorm_cpu (K4)", "status": "AUTHORED"},
        "shared_expert_relu2": {"kernel": "nem3_cpu_kernels.relu2_cpu (K5)", "status": "AUTHORED"},
    }

    def __init__(self, *, config, quant_config=None, prefix: str = "", **kwargs) -> None:
        super().__init__(config=config, quant_config=quant_config, prefix=prefix, **kwargs)
        self._init_cpu_enablement()


EntryClass = [NemotronHForCausalLM]
