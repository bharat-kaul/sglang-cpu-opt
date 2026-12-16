"""Consolidated GLM-5.3-Flash CPU C/C++ AVX-512/AMX kernel loader, preset, and strict provenance.

Consolidates all verified GLM-5.3-Flash CPU kernels into one self-contained shared library
built from ``plugin/kernels/glm5/`` (no ``sglang/`` fork, no scattered external ``.so`` files):
  - FP8 block-128 activation quantize + block-64 AMX BRGEMM (``fp8_linear_bf16``, ``fp8_mm_block64``)
  - Fused clamped SiLU + FP8 quantization (``clamped_silu_quantize_adaptive``, ``clamped_silu_vector``)
  - Parallel-across-experts TP1/TP2 MoE (``moe_parexp_tp2``)
  - Fused AVX-512 KDA decode + gated RMSNorm (``kda_decode_gated_norm_tp``, ``kda_decode_tp``, ``kda_gated_norm_tp``)
  - L2-resident varlen KDA prefill + gated RMSNorm (``kda_prefill_varlen_tp``)
  - Weight-stationary zero-ATen AVX-512 mHC pre/post + final contraction (``mhc_pre_v2``, ``mhc_post_v2``, ``mhc_final_contract_norm``)
  - All-C++ MLA decode (``mla_bmm_heads_tp2``, ``kpool_decode_update_tp2``, ``mla_decode_dense_tp2``)
  - Zero-ATen AVX-512 BF16 RMSNorm (``rmsnorm_bf16_avx512``)
  - Lock-free POSIX ``/dev/shm`` TP2 all-reduce / all-gather (TP1 passthrough when uninitialized)

Default-ON: ``INTEL_CPU_GLM5_CKERNEL=1`` by default.
Strict mode: ``INTEL_CPU_GLM5_CK_STRICT=1`` raises on any eager fallback so ``eager == 0`` is enforced.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import torch

_KERNEL_DIR = Path(__file__).resolve().parent.parent / "kernels" / "glm5"
_SOURCES = (
    "fp8_w8a8_reference.cpp",
    "glm5_fp8_linear.cpp",
    "glm5_fused_activation.cpp",
    "glm5_ops.cpp",
)
_HEADERS = ("cpu/vec.h",)
_LOADED = False
_SO_PATH: Path | None = None

_PROV: dict[str, dict[str, int]] = collections.defaultdict(lambda: {"c_kernel": 0, "eager": 0})

HOT_OPS_DECODE = (
    "mhc_pre",
    "mhc_post",
    "kda_proj_in",
    "kda_decode_gated_norm",
    "kda_proj_out",
    "mla_qkv_a",
    "mla_rmsnorm",
    "mla_q_b",
    "mla_absorb",
    "mla_kpool_update",
    "mla_decode_dense",
    "mla_expand",
    "mla_o_proj",
    "dense_mlp_fp8",
    "clamped_silu_quant",
    "moe_parexp",
    "mhc_final_contract_norm",
    "lm_head",
)


def enabled() -> bool:
    """Default-ON C++ kernel dispatch (set INTEL_CPU_GLM5_CKERNEL=0 to disable)."""
    return os.environ.get("INTEL_CPU_GLM5_CKERNEL", "1") == "1"


def strict() -> bool:
    """Strict provenance mode: raise immediately on any eager fallback."""
    return os.environ.get("INTEL_CPU_GLM5_CK_STRICT", "0") == "1"


def apply_default_preset(threads_per_rank: int = 32, spincount: int = 3000) -> dict[str, str]:
    """Apply the single clean EMR CPU launch preset without overwriting explicit user overrides."""
    defaults = {
        "OMP_NUM_THREADS": str(threads_per_rank),
        "MKL_NUM_THREADS": str(threads_per_rank),
        "OPENBLAS_NUM_THREADS": str(threads_per_rank),
        "OMP_PLACES": "cores",
        "OMP_PROC_BIND": "spread",
        "OMP_WAIT_POLICY": "PASSIVE",
        "KMP_BLOCKTIME": "0",
        "GOMP_SPINCOUNT": str(spincount),
        "SGLANG_USE_CPU_ENGINE": "1",
        "INTEL_CPU_GLM5_CKERNEL": "1",
    }
    for k, v in defaults.items():
        os.environ.setdefault(k, v)
    return {k: os.environ[k] for k in defaults}


def mark(op: str, impl: str) -> None:
    """Record actual dispatch ('c_kernel' or 'eager') at the call site."""
    if impl == "eager" and strict():
        raise RuntimeError(f"GLM5 strict provenance violation: hot op '{op}' fell back to eager PyTorch")
    _PROV[op][impl] = _PROV[op].get(impl, 0) + 1


def prov_snapshot() -> dict[str, dict[str, int]]:
    return {op: dict(counts) for op, counts in sorted(_PROV.items())}


def prov_reset() -> None:
    _PROV.clear()


def prov_gate(hot_ops: tuple[str, ...] = HOT_OPS_DECODE) -> list[str]:
    """Return list of provenance gaps (any hot op with eager > 0 or c_kernel == 0)."""
    gaps: list[str] = []
    for op in hot_ops:
        d = _PROV.get(op, {"c_kernel": 0, "eager": 0})
        if d.get("eager", 0) > 0:
            gaps.append(f"{op}: eager={d['eager']} (expected 0)")
        if d.get("c_kernel", 0) == 0:
            gaps.append(f"{op}: c_kernel=0 (never dispatched)")
    return gaps


def _source_digest() -> str:
    h = hashlib.sha256()
    for rel in (*_HEADERS, *_SOURCES):
        p = _KERNEL_DIR / rel
        h.update(rel.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def build_or_get_so(cache_dir: str | Path | None = None) -> Path:
    """Compile the unified GLM-5.3-Flash C++ library once per source digest (or reuse INTEL_CPU_GLM5_SO)."""
    env_so = os.environ.get("INTEL_CPU_GLM5_SO")
    if env_so and Path(env_so).is_file():
        return Path(env_so).resolve()

    digest = _source_digest()
    out_dir = Path(cache_dir or os.environ.get("INTEL_CPU_GLM5_CACHE", "/tmp/glm5_cpu_ops_cache"))
    out_dir.mkdir(parents=True, exist_ok=True)
    so_path = out_dir / f"glm5_cpu_ops_{digest}.so"
    if so_path.is_file():
        return so_path

    torch_dir = Path(torch.__file__).resolve().parent
    torch_inc = torch_dir / "include"
    torch_lib = torch_dir / "lib"
    py_inc = f"/usr/include/python{sys.version_info.major}.{sys.version_info.minor}"
    tmp_so = out_dir / f"glm5_cpu_ops_{digest}.{os.getpid()}.tmp.so"

    cmd = [
        "c++", "-O3", "-std=c++17", "-fPIC", "-shared", "-fopenmp",
        "-mavx512f", "-mavx512bw", "-mavx512dq", "-mavx512vl", "-mavx512bf16",
        "-mfma", "-mprefer-vector-width=512", "-DCPU_CAPABILITY_AVX512",
        "-ffp-contract=off", "-DTORCH_API_INCLUDE_EXTENSION_H",
        "-isystem", str(torch_inc),
        "-isystem", str(torch_inc / "torch/csrc/api/include"),
        "-isystem", py_inc,
        "-I", str(_KERNEL_DIR),
        *[str(_KERNEL_DIR / s) for s in _SOURCES],
        "-L", str(torch_lib),
        f"-Wl,-rpath,{torch_lib}",
        "-lc10", "-ltorch_cpu", "-ltorch", "-ltorch_python",
        "-o", str(tmp_so),
    ]
    subprocess.run(cmd, check=True)
    os.replace(tmp_so, so_path)
    return so_path


def load_ops(shm_path: str | None = None, rank: int | None = None, world_size: int = 2) -> Path:
    """Load the unified GLM-5.3-Flash C++ library (idempotent) and optionally init TP2 /dev/shm."""
    global _LOADED, _SO_PATH
    if not _LOADED:
        _SO_PATH = build_or_get_so()
        torch.ops.load_library(str(_SO_PATH))
        _LOADED = True
    if shm_path is not None and rank is not None:
        torch.ops.glm5_tp2.shm_init_world(shm_path, int(rank), int(world_size))
    return _SO_PATH  # type: ignore[return-value]
