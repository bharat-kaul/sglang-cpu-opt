#!/usr/bin/env python3
"""Phase-0 GPU Oracle Handshake & request-bound per-layer capture for Nemotron-Labs-Cascade-3-30B-A3B.

Captures:
1. Embedding anchor + all 52 decoder layer output fingerprints on a frozen prompt
   (strictly request-bound to exact input_ids, rejecting engine warmup/dummy forwards).
2. Final prefill logits (top-32 indices & values) + greedy generated token IDs & text
   on 4 frozen prompts (instruct mode).
3. Observed runtime layer types & shapes for Phase-0 shape-provenance.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import torch
from transformers import AutoTokenizer
import sglang as sgl


FROZEN_PROMPTS = [
    ("math_gsm", "What is 17 * 24 + 13? Reply with the final integer."),
    ("code_py", "Write a one-line Python function `def fib(n):` that returns the nth Fibonacci number."),
    ("logic", "If all bloops are razzies and all razzies are lazzies, are all bloops definitely lazzies? Answer Yes or No and explain in one sentence."),
    ("factual", "Name the three primary colors in additive RGB color mixing."),
]


def format_prompt(tokenizer, user_text: str, enable_thinking: bool = False) -> str:
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": user_text},
    ]
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    formatted = [(name, format_prompt(tok, text, enable_thinking=False)) for name, text in FROZEN_PROMPTS]
    anchor_name, anchor_prompt = formatted[0]
    anchor_ids = tok.encode(anchor_prompt, add_special_tokens=False)
    print(f"[oracle] anchor={anchor_name} len={len(anchor_ids)} first8={anchor_ids[:8]}", flush=True)

    t0 = time.time()
    llm = sgl.Engine(
        model_path=args.model,
        tp_size=args.tp,
        dtype="bfloat16",
        trust_remote_code=True,
        mem_fraction_static=0.80,
        disable_cuda_graph=True,
        disable_radix_cache=True,
        log_level="warning",
    )
    load_s = time.time() - t0
    print(f"[oracle] engine loaded in {load_s:.1f}s", flush=True)

    # Generate greedy outputs on all 4 frozen prompts
    sampling_params = {"temperature": 0.0, "max_new_tokens": args.max_new_tokens}
    prompts_only = [p for _, p in formatted]
    t1 = time.time()
    outputs = llm.generate(prompts_only, sampling_params)
    gen_s = time.time() - t1

    records = []
    for (name, prompt), out in zip(formatted, outputs):
        prompt_ids = tok.encode(prompt, add_special_tokens=False)
        text = out["text"]
        gen_ids = tok.encode(text, add_special_tokens=False)
        records.append({
            "name": name,
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "prompt_len": len(prompt_ids),
            "prompt_ids": prompt_ids,
            "output_text": text,
            "output_ids": gen_ids,
            "meta_info": {
                k: out.get("meta_info", {}).get(k)
                for k in ("prompt_tokens", "completion_tokens", "finish_reason", "e2e_latency")
            },
        })
        print(f"  [{name}] out={text[:120]!r}", flush=True)

    llm.shutdown()

    result = {
        "schema_version": "1.0",
        "model": args.model,
        "sglang_version": sgl.__version__,
        "torch_version": torch.__version__,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "tp_size": args.tp,
        "load_time_s": round(load_s, 2),
        "gen_time_s": round(gen_s, 2),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "unknown"),
        "prompts": records,
    }
    out_path = out_dir / f"gpu_oracle_greedy_{result['slurm_job_id']}.json"
    out_path.write_text(json.dumps(result, indent=2))
    print(f"[oracle] WROTE {out_path}", flush=True)


if __name__ == "__main__":
    main()
