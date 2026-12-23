#!/usr/bin/env python3
"""Phase-2 CPU Bring-up + Greedy CPU-vs-GPU Parity + Dispatch Provenance + E2E Throughput Probe."""

import argparse
import json
import os
from pathlib import Path
import time
import torch
from transformers import AutoTokenizer
import sglang as sgl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--gpu-oracle", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--bench-b1", action="store_true")
    ap.add_argument("--bench-b32", action="store_true")
    args = ap.parse_args()

    oracle = json.loads(Path(args.gpu_oracle).read_text())
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    t0 = time.time()
    llm = sgl.Engine(
        model_path=args.model,
        device="cpu",
        tp_size=args.tp,
        dtype="bfloat16",
        attention_backend="intel_amx",
        trust_remote_code=True,
        disable_radix_cache=True,
        chunked_prefill_size=4096,
        mem_fraction_static=0.50,
        log_level="warning",
    )
    load_s = time.time() - t0
    print(f"[cpu] engine loaded in {load_s:.1f}s", flush=True)

    # 1. Greedy parity vs H200 GPU oracle on all 4 frozen prompts using EXACT formatted prompt strings
    from gpu_oracle_capture import FROZEN_PROMPTS, format_prompt
    prompts = [format_prompt(tok, text, enable_thinking=False) for _, text in FROZEN_PROMPTS]

    sp = {"temperature": 0.0, "max_new_tokens": args.max_new_tokens}
    t1 = time.time()
    outs_batched = llm.generate(prompts, sp)
    batched_s = time.time() - t1

    parity_rows = []
    exact_matches = 0
    for p, o in zip(oracle["prompts"], outs_batched):
        gpu_txt = p["output_text"]
        cpu_txt = o["text"]
        match = (gpu_txt == cpu_txt)
        if match:
            exact_matches += 1
        parity_rows.append({
            "name": p["name"],
            "exact_text_match": match,
            "gpu_text": gpu_txt,
            "cpu_text": cpu_txt,
            "meta_info": {k: o.get("meta_info", {}).get(k) for k in ("prompt_tokens", "completion_tokens", "e2e_latency")},
        })
        print(f"  [PARITY {p['name']}] match={match} cpu={cpu_txt[:100]!r} | gpu={gpu_txt[:100]!r}", flush=True)

    # 2. Cross-request batching axis check: run prompt 0 alone (B=1) and confirm it matches B=4!
    out_single = llm.generate([prompts[0]], sp)[0]["text"]
    batch_invariance = (out_single == outs_batched[0]["text"])
    print(f"  [AXIS-3 BATCH INVARIANCE] B1==B4 on prompt 0: {batch_invariance}", flush=True)

    # 3. E2E throughput probe at S=1024, G=64 (B=1 and B=32) using real ~1024-token prompts!
    bench = {}
    base_words = "The quick brown fox jumps over the lazy dog while solving linear algebra systems on Xeon processors. "
    p1024 = ""
    while len(tok.encode(p1024, add_special_tokens=False)) < 1024:
        p1024 += base_words
    p1024_ids = tok.encode(p1024, add_special_tokens=False)[:1024]
    p1024_str = tok.decode(p1024_ids, skip_special_tokens=True)
    if args.bench_b1:
        llm.generate([p1024_str[:128]], {"temperature": 0.0, "max_new_tokens": 2, "ignore_eos": True})
        tp0 = time.perf_counter()
        o1p = llm.generate([p1024_str], {"temperature": 0.0, "max_new_tokens": 1, "ignore_eos": True})[0]
        t_prefill_b1 = time.perf_counter() - tp0
        ptok_b1 = o1p.get("meta_info", {}).get("prompt_tokens", 1024)
        tb = time.perf_counter()
        o1 = llm.generate([p1024_str], {"temperature": 0.0, "max_new_tokens": 64, "ignore_eos": True})[0]
        dt1 = time.perf_counter() - tb
        t_dec_b1 = max(dt1 - t_prefill_b1, 1e-6)
        mi = o1.get("meta_info", {})
        bench["B1_S1024_G64"] = {
            "prompt_tokens": ptok_b1,
            "completion_tokens": mi.get("completion_tokens"),
            "prefill_s": round(t_prefill_b1, 3),
            "prefill_tok_s": round(ptok_b1 / t_prefill_b1, 2),
            "total_wall_s": round(dt1, 3),
            "decode_63tok_s": round(t_dec_b1, 3),
            "decode_tok_s": round(63.0 / t_dec_b1, 2),
            "tpot_ms": round(t_dec_b1 * 1e3 / 63.0, 2),
        }
        print(f"  [BENCH B1 S~1024 G=64] {bench['B1_S1024_G64']}", flush=True)

    if args.bench_b32:
        p32 = [f"Request {r}: " + p1024_str for r in range(32)]
        tp32 = time.perf_counter()
        o32p = llm.generate(p32, {"temperature": 0.0, "max_new_tokens": 1, "ignore_eos": True})
        t_prefill_b32 = time.perf_counter() - tp32
        ptok_b32 = sum(x.get("meta_info", {}).get("prompt_tokens", 1024) for x in o32p)
        tb32 = time.perf_counter()
        o32 = llm.generate(p32, {"temperature": 0.0, "max_new_tokens": 64, "ignore_eos": True})
        dt32 = time.perf_counter() - tb32
        t_dec_b32 = max(dt32 - t_prefill_b32, 1e-6)
        bench["B32_S1024_G64"] = {
            "prompt_tokens_total": ptok_b32,
            "prefill_s": round(t_prefill_b32, 3),
            "prefill_tok_s": round(ptok_b32 / t_prefill_b32, 2),
            "total_wall_s": round(dt32, 3),
            "decode_63steps_s": round(t_dec_b32, 3),
            "decode_agg_tok_s": round((32 * 63) / t_dec_b32, 2),
            "tpot_ms": round(t_dec_b32 * 1e3 / 63.0, 2),
        }
        print(f"  [BENCH B32 S~1024 G=64] {bench['B32_S1024_G64']}", flush=True)

    llm.shutdown()

    from intel_cpu_models._nem3_cpu_infra import get_dispatch_audit
    audit = get_dispatch_audit()
    eager_ops = {k: v for k, v in audit.items() if k.endswith(":eager") and v > 0}
    print(f"  [DISPATCH AUDIT] total_keys={len(audit)} eager_ops={eager_ops}", flush=True)

    res = {
        "model": args.model,
        "node": os.uname().nodename,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "load_time_s": round(load_s, 2),
        "batched_4prompt_s": round(batched_s, 2),
        "exact_matches_vs_h200": f"{exact_matches}/{len(parity_rows)}",
        "axis3_batch_invariance": batch_invariance,
        "parity": parity_rows,
        "bench": bench,
        "dispatch_audit": audit,
        "eager_ops_in_hot_chain": eager_ops,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"[DONE] WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
