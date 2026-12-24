"""POSIX /dev/shm Expert Parallelism (EP) helper for DSv4 on multi-SNC GNR/EMR nodes."""
from __future__ import annotations

import functools
import hashlib
import os
from pathlib import Path


def ep_size() -> int:
    return int(os.environ.get("INTEL_CPU_DSV4_EP_SIZE", "1"))


def ep_rank() -> int:
    return int(os.environ.get("INTEL_CPU_DSV4_EP_RANK", "0"))


def ep_mode() -> str:
    # "dp_ep": DP-attention (each rank has its own requests) + EP-MoE (allgather -> local MoE -> reduce_scatter)
    # "rep_ep": replicated input across all ranks (for B=1 low-latency) + EP-MoE (local MoE -> allreduce)
    return os.environ.get("INTEL_CPU_DSV4_EP_MODE", "dp_ep")


def enabled() -> bool:
    return ep_size() > 1


def expert_range(total_experts: int, rank: int | None = None, world: int | None = None) -> tuple[int, int]:
    r = ep_rank() if rank is None else rank
    w = ep_size() if world is None else world
    base, rem = divmod(total_experts, w)
    e0 = r * base + min(r, rem)
    e1 = e0 + base + (1 if r < rem else 0)
    return e0, e1


@functools.lru_cache(maxsize=1)
def load():
    import torch
    from torch.utils.cpp_extension import load as build
    from torch.utils.file_baton import FileBaton

    src = Path(__file__).parents[1] / "kernels/dsa_pilot/dsv4_shm_ep.cpp"
    key = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
    base_dir = Path(os.environ.get("TORCH_EXTENSIONS_DIR", "/tmp/dsv4_shm_ep"))
    build_dir = base_dir / f"dsv4_shm_ep_{key}"
    build_dir.mkdir(parents=True, exist_ok=True)
    baton = FileBaton(str(build_dir / "prepare.lock"))
    while not baton.try_acquire():
        baton.wait()
    try:
        mod = build(
            name=f"dsv4_shm_ep_{key}",
            sources=[str(src)],
            build_directory=str(build_dir),
            extra_cflags=["-O3", "-fopenmp", "-mavx512f", "-mavx512bw", "-mavx512vl", "-mavx512bf16"],
            extra_ldflags=["-fopenmp"],
            verbose=False,
        )
    finally:
        baton.release()

    if enabled():
        shm_path = os.environ.get("INTEL_CPU_DSV4_EP_SHM", "/dev/shm/dsv4_ep_default")
        mod.shm_init(shm_path, ep_rank(), ep_size())
    return mod
