#!/usr/bin/env python3
"""Self-identifying real-weight DSv4 Stage-1/2 E2E benchmark + parity + provenance harness."""
import argparse
import hashlib
import json
import os
import random
import socket
import statistics
import subprocess
import time


def git_sha(repo_dir: str) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", repo_dir, "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--workloads", default="1:128:16,32:128:8,1:1024:8",
                   help="comma-separated B:S:G triples")
    p.add_argument("--mem-fraction", type=float, default=0.55)
    p.add_argument("--out", required=True)
    args = p.parse_args()

    import sglang as sgl

    t_load0 = time.perf_counter()
    engine = sgl.Engine(
        model_path=args.model,
        device="cpu",
        tp_size=args.tp,
        dtype="bfloat16",
        disable_overlap_schedule=True,
        trust_remote_code=True,
        mem_fraction_static=args.mem_fraction,
        log_level="warning",
        disable_radix_cache=True,
    )
    load_s = time.perf_counter() - t_load0

    # Deterministic token prompts (identical across arms for exact greedy token comparison).
    def make_ids(B: int, S: int, seed: int):
        rng = random.Random(seed)
        return [[rng.randrange(100, 30000) for _ in range(S)] for _ in range(B)]

    def timed_gen(ids, max_new: int):
        sp = {"max_new_tokens": max_new, "temperature": 0.0}
        t0 = time.perf_counter()
        outs = engine.generate(input_ids=ids, sampling_params=sp)
        dt = time.perf_counter() - t0
        return dt, outs

    results = {}
    for spec in args.workloads.split(","):
        B, S, G = [int(x) for x in spec.split(":")]
        key = f"B{B}_S{S}_G{G}"
        # Warmup
        timed_gen(make_ids(B, S, seed=999), 2)

        pref_s_list, full_s_list, dec_s_list = [], [], []
        pref_tps_list, dec_tps_list = [], []
        first_out_tokens = None

        for r in range(args.reps):
            ids = make_ids(B, S, seed=1000 + r)
            t_pref, _ = timed_gen(ids, 1)
            t_full, outs = timed_gen(ids, G)
            if first_out_tokens is None:
                first_out_tokens = [o.get("output_ids", []) for o in outs[:min(B, 4)]]
            t_dec = max(t_full - t_pref, 1e-6)
            pref_tps = (B * S) / t_pref
            # Decode produces (G - 1) additional tokens beyond the 1st token from prefill.
            dec_tps = (B * max(G - 1, 1)) / t_dec
            pref_s_list.append(round(t_pref, 6))
            full_s_list.append(round(t_full, 6))
            dec_s_list.append(round(t_dec, 6))
            pref_tps_list.append(round(pref_tps, 4))
            dec_tps_list.append(round(dec_tps, 4))

        tok_hash = hashlib.sha256(json.dumps(first_out_tokens).encode()).hexdigest()
        results[key] = {
            "B": B, "S": S, "G": G, "reps": args.reps,
            "prefill_s": pref_s_list,
            "decode_s": dec_s_list,
            "full_s": full_s_list,
            "prefill_tok_s_samples": pref_tps_list,
            "decode_tok_s_samples": dec_tps_list,
            "prefill_tok_s_median": round(statistics.median(pref_tps_list), 3),
            "decode_tok_s_median": round(statistics.median(dec_tps_list), 3),
            "decode_step_ms_median": round(statistics.median(dec_s_list) * 1e3 / max(G - 1, 1), 3),
            "sample_output_sha256": tok_hash,
            "sample_output_ids": first_out_tokens,
        }
        print(f"[{args.arm}] {key}: prefill={results[key]['prefill_tok_s_median']:.2f} tok/s, "
              f"decode={results[key]['decode_tok_s_median']:.2f} tok/s "
              f"({results[key]['decode_step_ms_median']:.1f} ms/step) sha={tok_hash[:12]}", flush=True)

    engine.shutdown()

    prov = {}
    prov_path = os.environ.get("INTEL_CPU_DSV4_PROV_OUT", "")
    if prov_path and os.path.isfile(prov_path):
        with open(prov_path) as f:
            prov = json.load(f)

    record = {
        "arm": args.arm,
        "tp": args.tp,
        "hostname": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID", ""),
        "git_sha": git_sha(os.path.join(os.path.dirname(__file__), "..", "..")),
        "load_s": round(load_s, 2),
        "env": {k: v for k, v in sorted(os.environ.items())
                if k.startswith(("INTEL_CPU_DSV4_", "OMP_", "GOMP_", "SGLANG_CPU_"))},
        "provenance": prov,
        "workloads": results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(record, f, indent=2)
    print(f"Wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
