#!/usr/bin/env python3
"""Paired EMR vs. GNR-AP standalone benchmark for all 7 production DSv4 C++/AVX-512/AMX kernels.

Measures both Decode [M=64] and Prefill [M=1024] with LLC flush between timed calls.
Supports --replicas R (with /dev/shm barrier via dsv4_shm_ep) so GNR-AP runs 3 truly
concurrent SNC-local processes per socket (NUMA 0/1/2, --membind=r, zero cross-chiplet
barrier) at right-sized thread counts (16t/24t/32t/42t per SNC).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path

import torch
import sgl_kernel  # noqa: F401
from intel_cpu_models import _dsa_ckernels as ck
from intel_cpu_models import _dsv4_moe_clamp as moe_clamp
from intel_cpu_models import _dsv4_shared_clamp as shared_clamp
from intel_cpu_models import _dsv4_shm_ep as shm_ep


def _flush_llc(buf: torch.Tensor) -> None:
    # Touch a large (>L3) buffer to force cold-DRAM streaming on the next kernel call.
    buf.add_(1)


def _sync(ep_mod, replicas: int) -> None:
    if replicas > 1 and ep_mod is not None:
        ep_mod.shm_barrier()


def bench_kernel(fn, flush_buf, ep_mod, replicas: int, warmup: int, reps: int, cold: bool) -> float:
    for _ in range(warmup):
        fn()
    _sync(ep_mod, replicas)
    samples_us = []
    for _ in range(reps):
        if cold and flush_buf is not None:
            _flush_llc(flush_buf)
        _sync(ep_mod, replicas)
        t0 = time.perf_counter()
        fn()
        _sync(ep_mod, replicas)
        samples_us.append((time.perf_counter() - t0) * 1e6)
    return statistics.median(samples_us)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--platform", required=True, choices=["emr", "gnr"])
    ap.add_argument("--threads", type=int, required=True)
    ap.add_argument("--replicas", type=int, default=1)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--shm", default="")
    ap.add_argument("--ms", default="64,1024")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(1234 + args.rank)

    ep_mod = None
    if args.replicas > 1:
        os.environ["INTEL_CPU_DSV4_EP_SIZE"] = str(args.replicas)
        os.environ["INTEL_CPU_DSV4_EP_RANK"] = str(args.rank)
        os.environ["INTEL_CPU_DSV4_EP_SHM"] = args.shm
        ep_mod = shm_ep.load()

    # Load all production C++ extensions
    moe_mod = moe_clamp.load()
    sh_mod = shared_clamp.load()
    # Warm up DSA/MHC C++ modules
    os.environ["INTEL_CPU_DSV4_DSA_CKERNEL"] = "1"
    os.environ["INTEL_CPU_DSV4_CK_STRICT"] = "1"

    # 384 MB per replica (>320 MB EMR L3 & >160 MB/SNC GNR L3) for cold-cache flush
    flush_buf = torch.zeros(96 * 1024 * 1024, dtype=torch.int32)

    # ---- Pre-allocate packed weights once (resident on local NUMA via --membind) ----
    E, H, I, topk = 256, 4096, 2048, 6
    w13_mx = torch.ops.sgl_kernel.convert_weight_packed(
        torch.randint(0, 256, (E, 2 * I, H // 2), dtype=torch.uint8)
    )
    w2_mx = torch.ops.sgl_kernel.convert_weight_packed(
        torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8)
    )
    s13_mx = torch.ops.sgl_kernel.convert_scale_packed(
        torch.randint(124, 130, (E, 2 * I, H // 32), dtype=torch.uint8)
    )
    s2_mx = torch.ops.sgl_kernel.convert_scale_packed(
        torch.randint(124, 130, (E, H, I // 32), dtype=torch.uint8)
    )

    # Shared FP8 expert (W8A16)
    sw13_fp8 = torch.ops.sgl_kernel.convert_weight_packed(
        torch.randn(2 * I, H, dtype=torch.bfloat16).to(torch.float8_e4m3fn).contiguous()
    )
    sw2_fp8 = torch.ops.sgl_kernel.convert_weight_packed(
        torch.randn(H, I, dtype=torch.bfloat16).to(torch.float8_e4m3fn).contiguous()
    )
    ss13 = torch.ones((2 * I // 128, H // 128), dtype=torch.float32) * 0.02
    ss2 = torch.ones((H // 128, I // 128), dtype=torch.float32) * 0.02

    # mHC weights (hc=4, H=4096)
    hc = 4
    hc_fn = torch.randn(24, hc * H, dtype=torch.bfloat16) * 0.02
    hc_scale = torch.ones(3, dtype=torch.float32) * 0.1
    hc_base = torch.zeros(24, dtype=torch.float32)
    norm_w = torch.ones(H, dtype=torch.bfloat16)

    ms = [int(x) for x in args.ms.split(",")]
    results = {}

    for M in ms:
        m_res = {}
        cold_reps = 5 if M == 64 else 3

        # 1. MXFP4 routed MoE (realistic ~115 distinct experts at M=64, ~256 at M=1024)
        x_moe = torch.randn(M, H, dtype=torch.bfloat16) * 0.2
        # Realistic skewed routing (Zipf-like top-k so distinct experts match real DSv4: ~95 at M=64)
        router_logits = torch.randn(M, E) + torch.linspace(1.2, -1.2, E).unsqueeze(0)
        tw, tids = torch.topk(router_logits, topk, dim=-1)
        tw = torch.softmax(tw, dim=-1).float().contiguous()
        tids = tids.to(torch.int32).contiguous()
        e_dist = int(torch.unique(tids).numel())
        # Actual active MXFP4 weight bytes: E_dist * (2*I*H/2 + H*I/2 + scales)
        moe_bytes = e_dist * (3 * I * H // 2 + 3 * I * H // 32) + M * H * 4
        moe_flops = 2.0 * M * topk * (3 * I * H)
        us = bench_kernel(
            lambda: moe_mod.fused_experts(
                x_moe, w13_mx, w2_mx, tw, tids, False, 4, s13_mx, s2_mx,
                None, None, None, None, None, None, 10.0, True, "silu"
            ),
            flush_buf, ep_mod, args.replicas, warmup=2, reps=cold_reps, cold=True,
        )
        m_res["mxfp4_moe"] = {
            "pretty": "MXFP4 routed MoE (1-region)",
            "kind": "bw" if M <= 64 else "amx_bf16",
            "per_rep_us": round(us, 2),
            "eff_sock_us": round(us / args.replicas, 2),
            "bytes": int(moe_bytes),
            "flops": float(moe_flops),
            "e_dist": e_dist,
            "sock_gb_s": round((moe_bytes * args.replicas) / (us * 1e3), 2),
            "sock_gf_s": round((moe_flops * args.replicas) / (us * 1e3), 2),
        }

        # 2. Shared FP8 expert (1-region)
        fused_out = torch.zeros_like(x_moe)
        sh_bytes = (3 * I * H) + M * H * 6
        sh_flops = 2.0 * M * (3 * I * H)
        us = bench_kernel(
            lambda: sh_mod.shared_experts(
                x_moe, sw13_fp8, sw2_fp8, fused_out, 1.0, False, False, True,
                ss13, ss2, [128, 128], True
            ),
            flush_buf, ep_mod, args.replicas, warmup=2, reps=cold_reps, cold=True,
        )
        m_res["shared_fp8"] = {
            "pretty": "Shared FP8 expert (1-region)",
            "kind": "bw" if M <= 64 else "amx_bf16",
            "per_rep_us": round(us, 2),
            "eff_sock_us": round(us / args.replicas, 2),
            "bytes": int(sh_bytes),
            "flops": float(sh_flops),
            "sock_gb_s": round((sh_bytes * args.replicas) / (us * 1e3), 2),
            "sock_gf_s": round((sh_flops * args.replicas) / (us * 1e3), 2),
        }

        # 3. M2 native BF16 AMX sparse attend (H=64, D=512, S=1024, K=512 active keys/query)
        H_att, D_att, S_att, K_att = 64, 512, 1024, 512
        q_att = torch.randn(M, H_att, D_att, dtype=torch.bfloat16) * 0.1
        kv_att = torch.randn(S_att, D_att, dtype=torch.bfloat16) * 0.1
        mask_att = torch.zeros((M, S_att), dtype=torch.bool)
        mask_att[:, :K_att] = True
        sink_att = torch.zeros(H_att, dtype=torch.float32)
        sa_bytes = (M * H_att * D_att * 2 * 2) + (S_att * D_att * 2) + (M * S_att)
        sa_flops = 4.0 * M * H_att * K_att * D_att
        us = bench_kernel(
            lambda: ck.sparse_attend_masked_bf16_amx(
                q_att, kv_att, mask_att, sink_att, 1.0 / (D_att ** 0.5), None
            ),
            flush_buf, ep_mod, args.replicas, warmup=2, reps=cold_reps, cold=True,
        )
        m_res["sparse_bf16_amx"] = {
            "pretty": "M2 sparse attend (BF16 AMX)",
            "kind": "amx_bf16",
            "per_rep_us": round(us, 2),
            "eff_sock_us": round(us / args.replicas, 2),
            "bytes": int(sa_bytes),
            "flops": float(sa_flops),
            "sock_gb_s": round((sa_bytes * args.replicas) / (us * 1e3), 2),
            "sock_gf_s": round((sa_flops * args.replicas) / (us * 1e3), 2),
        }

        # 4. M1 full-chain mhc_pre_fused (prologue + 20-iter Sinkhorn + combine + RMSNorm)
        x_mhc = torch.randn(M, hc, H, dtype=torch.bfloat16) * 0.2
        mhc_bytes = M * hc * H * 2 + M * H * 2 + 24 * hc * H * 2
        mhc_flops = 2.0 * M * 24 * hc * H + M * hc * H * 10
        us = bench_kernel(
            lambda: ck.mhc_pre_fused(
                x_mhc, hc_fn, hc_scale, hc_base, norm_w, hc, 20, 1e-6, 1e-6, 1e-6
            ),
            flush_buf, ep_mod, args.replicas, warmup=3, reps=cold_reps + 2, cold=True,
        )
        m_res["mhc_pre_fused"] = {
            "pretty": "M1 mhc_pre_fused (all-in-1)",
            "kind": "bw",
            "per_rep_us": round(us, 2),
            "eff_sock_us": round(us / args.replicas, 2),
            "bytes": int(mhc_bytes),
            "flops": float(mhc_flops),
            "sock_gb_s": round((mhc_bytes * args.replicas) / (us * 1e3), 2),
            "sock_gf_s": round((mhc_flops * args.replicas) / (us * 1e3), 2),
        }

        # 5. DSA compressor (compressor_R128: M groups of R=128, D=128 matching serving/pilot)
        R_c, D_c = 128, 128
        kv_c = torch.randn(M, R_c, D_c, dtype=torch.float32) * 0.1
        sc_c = torch.randn(M, R_c, D_c, dtype=torch.float32) * 0.1
        ape_c = torch.randn(R_c, D_c, dtype=torch.float32) * 0.01
        cp_bytes = (M * R_c * D_c * 4 * 2) + (M * D_c * 4)
        cp_flops = M * R_c * D_c * 6.0
        us = bench_kernel(
            lambda: ck.compress_softmax_pool(kv_c, sc_c, ape_c, None),
            flush_buf, ep_mod, args.replicas, warmup=3, reps=cold_reps + 2, cold=True,
        )
        m_res["compressor"] = {
            "pretty": "DSA compressor (AVX-512)",
            "kind": "bw",
            "per_rep_us": round(us, 2),
            "eff_sock_us": round(us / args.replicas, 2),
            "bytes": int(cp_bytes),
            "flops": float(cp_flops),
            "sock_gb_s": round((cp_bytes * args.replicas) / (us * 1e3), 2),
            "sock_gf_s": round((cp_flops * args.replicas) / (us * 1e3), 2),
        }

        # 6. DSA indexer logits (zero-copy shared ck[S, D])
        H_i, D_i, S_i = 32, 128, 1024
        q_i = torch.randn(M, H_i, D_i, dtype=torch.float32) * 0.1
        ck_i = torch.randn(S_i, D_i, dtype=torch.float32) * 0.1
        w_i = torch.randn(M, H_i, dtype=torch.float32) * 0.1
        il_bytes = M * H_i * D_i * 4 + S_i * D_i * 4 + M * S_i * 4
        il_flops = 2.0 * M * H_i * S_i * D_i
        us = bench_kernel(
            lambda: ck.indexer_logits_shared(q_i, ck_i, w_i, None),
            flush_buf, ep_mod, args.replicas, warmup=3, reps=cold_reps + 2, cold=True,
        )
        m_res["indexer_logits"] = {
            "pretty": "DSA indexer logits (shared)",
            "kind": "bw" if M <= 64 else "amx_bf16",
            "per_rep_us": round(us, 2),
            "eff_sock_us": round(us / args.replicas, 2),
            "bytes": int(il_bytes),
            "flops": float(il_flops),
            "sock_gb_s": round((il_bytes * args.replicas) / (us * 1e3), 2),
            "sock_gf_s": round((il_flops * args.replicas) / (us * 1e3), 2),
        }

        # 7. DSA indexer top-k (S=1024, K=512)
        lg_tk = torch.randn(M, S_i, dtype=torch.float32)
        tk_bytes = M * S_i * 4 + M * K_att * 8
        tk_flops = M * S_i * 2.0
        us = bench_kernel(
            lambda: ck.indexer_topk(lg_tk, K_att, None),
            flush_buf, ep_mod, args.replicas, warmup=3, reps=cold_reps + 2, cold=True,
        )
        m_res["indexer_topk"] = {
            "pretty": "DSA indexer top-k",
            "kind": "bw",
            "per_rep_us": round(us, 2),
            "eff_sock_us": round(us / args.replicas, 2),
            "bytes": int(tk_bytes),
            "flops": float(tk_flops),
            "sock_gb_s": round((tk_bytes * args.replicas) / (us * 1e3), 2),
            "sock_gf_s": round((tk_flops * args.replicas) / (us * 1e3), 2),
        }

        results[str(M)] = m_res
        if args.rank == 0:
            print(f"\n=== [{args.platform.upper()} {args.replicas}x{args.threads}t] M={M} ===", flush=True)
            for k, v in m_res.items():
                print(
                    f"  {v['pretty']:28s} | rep={v['per_rep_us']:8.1f} us | eff_sock={v['eff_sock_us']:7.1f} us | "
                    f"sock_BW={v['sock_gb_s']:6.1f} GB/s | sock_GF={v['sock_gf_s']:7.1f} GF/s",
                    flush=True,
                )

    _sync(ep_mod, args.replicas)
    if args.rank == 0:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "platform": args.platform,
            "hostname": os.uname().nodename,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
            "replicas_per_socket": args.replicas,
            "threads_per_replica": args.threads,
            "M": results,
        }
        out_p.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Wrote {out_p}", flush=True)


if __name__ == "__main__":
    main()
