#!/usr/bin/env python3
"""Standalone GNR-AP / EMR M=1..64 cold-cache benchmark for core GLM-5.3-Flash C++ kernels."""
from __future__ import annotations

import json
import os
import socket
import statistics as st
import time
from pathlib import Path

import torch
from torch.utils.cpp_extension import load

ROOT = Path(__file__).resolve().parents[2]
KD = ROOT / "plugin/kernels/glm5"
CF = ["-O3", "-fopenmp", "-march=native", "-mprefer-vector-width=512", "-DCPU_CAPABILITY_AVX512"]
MS = [1, 2, 4, 8, 16, 32, 64]

_FLUSH = None
_SINK = 0.0


def _flush() -> None:
    global _FLUSH, _SINK
    if _FLUSH is None:
        _FLUSH = torch.empty(192 * 1024 * 1024, dtype=torch.float32)  # 768 MB > L3
    _FLUSH.uniform_(-1.0, 1.0)
    _SINK += float(_FLUSH[::4096].sum())


def tstream(fn, args, it: int = 15) -> float:
    fn(*args)  # warmup
    samples = []
    for _ in range(it):
        _flush()
        t0 = time.perf_counter()
        fn(*args)
        samples.append((time.perf_counter() - t0) * 1e6)  # us
    return st.median(samples)


def main() -> None:
    out_path = Path(os.environ.get("GLM5_OP_OUT", str(ROOT / "plugin/validate/results/glm5_operating_point_gnr.json")))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fp8_mod = load(name="glm5_fp8_lin_bench", sources=[str(KD / "glm5_fp8_linear.cpp")], extra_cflags=CF, verbose=False)
    act_mod = load(name="glm5_act_bench", sources=[str(KD / "glm5_fused_activation.cpp")], extra_cflags=CF, verbose=False)
    ops_mod = load(name="glm5_ops_bench", sources=[str(KD / "glm5_ops.cpp")], extra_cflags=CF, verbose=False)

    # Pre-allocate shared weights
    N, K = 4096, 12288
    w_fp8 = torch.randint(0, 127, (N, K), dtype=torch.uint8).view(torch.float8_e4m3fn)
    ws_fp8 = torch.ones((N // 128, K // 128), dtype=torch.float32)

    H, D = 64, 128
    C = 3 * H * D
    conv_w = torch.randn(C, 4, dtype=torch.float32)
    a_log = torch.randn(H, dtype=torch.float32)
    dt_bias = torch.randn(H, dtype=torch.float32)
    norm_w = torch.ones(D, dtype=torch.bfloat16)

    results = {
        "node": socket.gethostname(),
        "job": os.environ.get("SLURM_JOB_ID", "local"),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS", ""),
        "kernels": {
            "native-linear": {"pretty": "Packed FP8 linear (4096x12288)", "M": {}},
            "clamped-activation-quantization": {"pretty": "Fused SwiGLU + FP8 quant (I=2048)", "M": {}},
            "kda-convolution-gates": {"pretty": "KDA conv + gates (H=64, D=128)", "M": {}},
            "sigmoid-gated-rmsnorm": {"pretty": "Sigmoid-gated RMSNorm (H=64, D=128)", "M": {}},
        },
    }

    for m in MS:
        # 1. native-linear (fp8_mm_block64)
        x_q = torch.randint(0, 127, (m, K), dtype=torch.uint8).view(torch.float8_e4m3fn)
        xs = torch.ones((m, K // 128), dtype=torch.float32)
        us_lin = tstream(fp8_mod.fp8_mm_block64, (x_q, w_fp8, xs, ws_fp8, False))
        results["kernels"]["native-linear"]["M"][str(m)] = {"cpp_stream_us": round(us_lin, 2)}

        # 2. clamped-activation-quantization
        x_act = torch.randn(m, 4096, dtype=torch.bfloat16)
        us_act = tstream(act_mod.clamped_silu_quantize_adaptive, (x_act,))
        results["kernels"]["clamped-activation-quantization"]["M"][str(m)] = {"cpp_stream_us": round(us_act, 2)}

        # 3. kda-convolution-gates
        mq = torch.randn(m, C, dtype=torch.bfloat16)
        a_t = torch.randn(m, H * D, dtype=torch.bfloat16)
        b_t = torch.randn(m, H, dtype=torch.bfloat16)
        conv_state = torch.zeros(m + 4, C, 3, dtype=torch.bfloat16)
        temp_state = torch.zeros(m + 4, H, D, D, dtype=torch.float32)
        slots = torch.arange(m, dtype=torch.int64)
        us_kda = tstream(ops_mod.kda_decode_tp, (mq, a_t, b_t, conv_w, a_log, dt_bias, conv_state, temp_state, slots))
        results["kernels"]["kda-convolution-gates"]["M"][str(m)] = {"cpp_stream_us": round(us_kda, 2)}

        # 4. sigmoid-gated-rmsnorm
        x_gn = torch.randn(1, m, H, D, dtype=torch.bfloat16)
        g_gn = torch.randn(1, m, H, D, dtype=torch.bfloat16)
        us_gn = tstream(ops_mod.kda_gated_norm_tp, (x_gn, g_gn, norm_w, 1e-6))
        results["kernels"]["sigmoid-gated-rmsnorm"]["M"][str(m)] = {"cpp_stream_us": round(us_gn, 2)}

        print(f"M={m:2d} | lin={us_lin:7.1f}us  act={us_act:6.1f}us  kda={us_kda:8.1f}us  gn={us_gn:6.1f}us", flush=True)

    out_path.write_text(json.dumps(results, indent=2) + "\n")
    print(f"WROTE {out_path}")


if __name__ == "__main__":
    main()
