#!/usr/bin/env python3
"""Multi-SNC POSIX-/dev/shm EP runner for DeepSeek-V4-Flash inside real SGLang Engine.

Each OS process runs one TP=1 SGLang Engine pinned to its local SNC NUMA domain,
holding only its local MXFP4 routed expert slice [e0, e1) (~23 GB/SNC at EP=6).
Supports both:
  - dp_ep:  DP6-Attn (independent requests per SNC, zero attn all-reduce) + EP6-MoE
  - rep_ep: Replicated B=1 input across all SNCs + EP6-MoE (single-request low latency)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import time
from pathlib import Path

import sglang as sgl
from intel_cpu_models import _dsa_ckernels as ck
from intel_cpu_models import _dsv4_shm_ep as ep


def _make_prompts(rank: int, b_local: int, seq_len: int, mode: str) -> list[list[int]]:
    base_rank = 0 if mode == "rep_ep" else rank
    prompts = []
    for i in range(b_local):
        seed = 1000 + (base_rank * 100 + i) * 7
        prompts.append([((seed + j * 13) % 50000) + 100 for j in range(seq_len)])
    return prompts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--workloads", default="1:128:16,6:128:8,10:128:8,16:128:8,32:128:8,1:1024:8",
                    help="Comma-separated B_local:S:G specs")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--mem-fraction", type=float, default=0.12)
    ap.add_argument("--dummy-layers", type=int, default=0,
                    help="If >0, load dummy weights with N layers for fast smoke/parity testing")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rank = ep.ep_rank()
    world = ep.ep_size()
    mode = ep.ep_mode()
    ep_mod = ep.load()

    t_load0 = time.perf_counter()
    eng_kwargs = dict(
        model_path=args.model,
        device="cpu",
        tp_size=1,
        dtype="bfloat16",
        disable_overlap_schedule=True,
        trust_remote_code=True,
        mem_fraction_static=args.mem_fraction,
        log_level="warning",
        disable_radix_cache=True,
        chunked_prefill_size=4096,
        max_total_tokens=131072,
        swa_full_tokens_ratio=0.5,
        context_length=4096,
    )
    if args.dummy_layers > 0:
        eng_kwargs["load_format"] = "dummy"
        eng_kwargs["json_model_override_args"] = json.dumps({"num_hidden_layers": args.dummy_layers})

    eng = sgl.Engine(**eng_kwargs)
    load_s = time.perf_counter() - t_load0
    ep_mod.shm_barrier()
    if rank == 0:
        print(f"[EP{world} {mode}] All {world} ranks loaded in {load_s:.1f}s (rank0)", flush=True)

    # Synchronized warmup
    warm_ids = _make_prompts(rank, 1, 64, mode)
    eng.generate(input_ids=warm_ids, sampling_params={"max_new_tokens": 2, "temperature": 0.0, "ignore_eos": True})
    ep_mod.shm_barrier()

    results = {}
    for spec in args.workloads.split(","):
        b_loc, s_len, g_tok = (int(x) for x in spec.strip().split(":"))
        b_tot = b_loc if mode == "rep_ep" else b_loc * world
        key = f"Btot{b_tot}_Bloc{b_loc}_S{s_len}_G{g_tok}"
        prompts = _make_prompts(rank, b_loc, s_len, mode)

        # Warmup at shape
        eng.generate(input_ids=prompts, sampling_params={"max_new_tokens": 2, "temperature": 0.0, "ignore_eos": True})
        ep_mod.shm_barrier()

        pref_tps_list, dec_tps_list, dec_ms_list = [], [], []
        out_ids_sample = []
        for rep in range(args.reps):
            ep_mod.shm_barrier()
            t0 = time.perf_counter()
            eng.generate(input_ids=prompts, sampling_params={"max_new_tokens": 1, "temperature": 0.0, "ignore_eos": True})
            ep_mod.shm_barrier()
            t_pref = time.perf_counter() - t0

            ep_mod.shm_barrier()
            t1 = time.perf_counter()
            outs = eng.generate(input_ids=prompts, sampling_params={"max_new_tokens": g_tok, "temperature": 0.0, "ignore_eos": True})
            ep_mod.shm_barrier()
            t_full = time.perf_counter() - t1

            t_dec = max(1e-6, t_full - t_pref)
            pref_tps = (b_tot * s_len) / t_pref
            dec_tps = (b_tot * (g_tok - 1)) / t_dec
            dec_ms = (t_dec / max(1, g_tok - 1)) * 1000.0
            pref_tps_list.append(pref_tps)
            dec_tps_list.append(dec_tps)
            dec_ms_list.append(dec_ms)
            if rep == 0 and outs:
                out_ids_sample = outs[0].get("output_ids", [])

        sha = hashlib.sha256(json.dumps(out_ids_sample).encode()).hexdigest()[:16]
        results[key] = {
            "B_local": b_loc,
            "B_total": b_tot,
            "S": s_len,
            "G": g_tok,
            "prefill_tok_s_median": round(statistics.median(pref_tps_list), 2),
            "decode_tok_s_median": round(statistics.median(dec_tps_list), 2),
            "decode_tok_s_per_socket": round(statistics.median(dec_tps_list) / 2.0, 2),
            "decode_step_ms_median": round(statistics.median(dec_ms_list), 2),
            "prefill_samples": [round(x, 2) for x in pref_tps_list],
            "decode_samples": [round(x, 2) for x in dec_tps_list],
            "sample_output_sha256": sha,
            "sample_output_ids": out_ids_sample[:16],
        }
        if rank == 0:
            r = results[key]
            print(
                f"[EP{world} {mode}] {key}: prefill={r['prefill_tok_s_median']:.1f} tok/s | "
                f"decode={r['decode_tok_s_median']:.2f} tok/s ({r['decode_tok_s_per_socket']:.2f}/sock, "
                f"{r['decode_step_ms_median']:.1f} ms/step) sha={sha}",
                flush=True,
            )

    prov = ck.prov_snapshot() if hasattr(ck, "prov_snapshot") else {}
    ep_mod.shm_barrier()
    eng.shutdown()

    if rank == 0:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "mode": mode,
            "ep_size": world,
            "omp_threads_per_rank": int(os.environ.get("OMP_NUM_THREADS", "0")),
            "hostname": os.uname().nodename,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
            "load_s": round(load_s, 1),
            "provenance": prov,
            "workloads": results,
        }
        out_path.write_text(json.dumps(payload, indent=2) + "\n")
        print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
