#!/usr/bin/env python3
"""GNR-AP K3 (mamba2_selective_state_update_cpu) SNC-3 mitigation benchmark.

Tests M = 1..64 (LLC-flushed cold-cache) under:
  - default (baseline: 128c with single-thread NUMA-0 allocation)
  - interleave (128c with numactl --interleave=0,1,2)
  - firsttouch (128c with parallel first-touch allocation matching K3's collapse(2) static schedule)
  - snc1 (42c local --membind=0)
  - snc3_dp (3 concurrent 42c local processes across SNC 0, 1, 2 on 1 socket)
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import socket
import statistics as st
import time
from pathlib import Path

import torch

import sys
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "plugin"))
from kernels.nemotron_cascade3 import load_nem3_kernels  # noqa: E402

H, D, N = 64, 64, 128
MS = [1, 2, 4, 8, 16, 32, 64]

_FLUSH = None
_SINK = 0.0


def _flush() -> None:
    global _FLUSH, _SINK
    if _FLUSH is None:
        _FLUSH = torch.empty(192 * 1024 * 1024, dtype=torch.float32)  # 768 MB > L3
    _FLUSH.uniform_(-1.0, 1.0)
    _SINK += float(_FLUSH[::4096].sum())


def _alloc_state(m: int, firsttouch: bool, lib_ops) -> torch.Tensor:
    if not firsttouch:
        return torch.randn(m, H, D, N, dtype=torch.float32)
    # Allocate untouched virtual pages via mmap-backed empty tensor, then first-touch in parallel
    # using the exact K3 kernel (collapse(2) schedule(static) over (M, H)) so each SNC thread
    # faults its own (m, h) slice onto its local SNC-3 NUMA node.
    state = torch.empty(m, H, D, N, dtype=torch.float32)
    x0 = torch.zeros(m, H, D, dtype=torch.bfloat16)
    dt0 = torch.zeros(m, H, dtype=torch.float32)
    A0 = -torch.ones(H, dtype=torch.float32)
    B0 = torch.zeros(m, 1, N, dtype=torch.bfloat16)
    C0 = torch.zeros(m, 1, N, dtype=torch.bfloat16)
    D0 = torch.ones(H, dtype=torch.float32)
    dtb0 = torch.zeros(H, dtype=torch.float32)
    idx0 = torch.arange(m, dtype=torch.int64)
    # First call faults pages in parallel across the OpenMP team
    lib_ops.mamba2_selective_state_update_cpu(state, x0, dt0, A0, B0, C0, D0, dtb0, idx0, True, 0.0, 1e9)
    return state


def run_mode(mode: str, firsttouch: bool, iters: int, out_path: Path) -> None:
    ops = load_nem3_kernels()
    A = -torch.rand(H, dtype=torch.float32) - 0.5
    D_skip = torch.ones(H, dtype=torch.float32)
    dt_bias = torch.randn(H, dtype=torch.float32) * 0.1

    res = {
        "mode": mode,
        "firsttouch": firsttouch,
        "node": socket.gethostname(),
        "job": os.environ.get("SLURM_JOB_ID", "local"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
        "M": {},
    }

    for m in MS:
        state = _alloc_state(m, firsttouch, ops)
        x = torch.randn(m, H, D, dtype=torch.bfloat16)
        dt = torch.randn(m, H, dtype=torch.float32) * 0.1
        B_in = torch.randn(m, 1, N, dtype=torch.bfloat16)
        C_in = torch.randn(m, 1, N, dtype=torch.bfloat16)
        idx = torch.arange(m, dtype=torch.int64)
        args = (state, x, dt, A, B_in, C_in, D_skip, dt_bias, idx, True, 0.0, 1e9)

        # Warmup
        ops.mamba2_selective_state_update_cpu(*args)
        samples_ms = []
        for _ in range(iters):
            _flush()
            t0 = time.perf_counter()
            ops.mamba2_selective_state_update_cpu(*args)
            samples_ms.append((time.perf_counter() - t0) * 1e3)

        med_ms = st.median(samples_ms)
        bytes_rw = m * H * D * N * 4 * 2  # FP32 state read + write
        gbs = (bytes_rw / 1e9) / (med_ms / 1e3)
        res["M"][str(m)] = {
            "median_ms": round(med_ms, 4),
            "min_ms": round(min(samples_ms), 4),
            "max_ms": round(max(samples_ms), 4),
            "bytes_mb": round(bytes_rw / 1e6, 2),
            "gbs": round(gbs, 1),
        }
        print(f"[{mode}] M={m:2d} | {med_ms:7.3f} ms | {gbs:6.1f} GB/s ({bytes_rw/1e6:.1f} MB)", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"WROTE {out_path}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True)
    ap.add_argument("--firsttouch", action="store_true")
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run_mode(args.mode, args.firsttouch, args.iters, Path(args.out))


if __name__ == "__main__":
    main()
