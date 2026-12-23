#!/usr/bin/env python3
"""Matched CPU-vs-GPU GSM8K evaluator for Nemotron-Labs-Cascade-3-30B-A3B.

Runs identical question IDs, chat template (enable_thinking=False), greedy decoding,
batch size (B=32), and answer extraction on both 1x H200 GPU and 1x EMR CPU.
Saves per-question immutable JSON with exact IDs, predictions, gold answers, and pairing stats.
"""

import argparse
import json
import os
from pathlib import Path
import re
import time
from datasets import load_dataset
from transformers import AutoTokenizer
import sglang as sgl


def extract_num(text: str):
    if not text:
        return None
    m = re.findall(r"####\s*(-?[\d,]+(?:\.\d+)?)", text)
    if m:
        return m[-1].replace(",", "").strip()
    m2 = re.findall(r"\\boxed\{(-?[\d,]+(?:\.\d+)?)\}", text)
    if m2:
        return m2[-1].replace(",", "").strip()
    nums = re.findall(r"-?[\d,]+(?:\.\d+)?", text)
    return nums[-1].replace(",", "").strip() if nums else None


def norm_num(s):
    if s is None:
        return None
    try:
        v = float(s)
        return str(int(v)) if v.is_integer() else str(v)
    except Exception:
        return s.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", choices=["cuda", "cpu"], required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0, help="Exclusive end index (0=use --limit)")
    ap.add_argument("--limit", type=int, default=200, help="Number of GSM8K test questions (0=all 1319)")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # Load GSM8K test split (uses local HF cache if offline)
    ds = load_dataset("openai/gsm8k", "main", split="test")
    start_i = args.start
    end_i = args.end if args.end > 0 else (len(ds) if args.limit <= 0 else min(args.limit, len(ds)))
    end_i = min(end_i, len(ds))
    n_total = end_i - start_i
    items = [(i, ds[i]) for i in range(start_i, end_i)]

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    prompts = []
    golds = []
    qids = []
    for qid, it in items:
        q = it["question"].strip()
        msg = [
            {"role": "system", "content": "Solve the math problem step by step and end with `#### <final_number>`."},
            {"role": "user", "content": q},
        ]
        p = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prompts.append(p)
        golds.append(norm_num(extract_num(it["answer"])))
        qids.append(qid)

    t0 = time.time()
    kw = dict(
        model_path=args.model,
        tp_size=args.tp,
        dtype="bfloat16",
        trust_remote_code=True,
        disable_radix_cache=True,
        log_level="warning",
    )
    if args.device == "cpu":
        kw.update(device="cpu", attention_backend="intel_amx", chunked_prefill_size=4096, mem_fraction_static=0.50)
    else:
        kw.update(mem_fraction_static=0.80, disable_cuda_graph=True)
    llm = sgl.Engine(**kw)
    load_s = time.time() - t0
    print(f"[{args.device}] loaded in {load_s:.1f}s; running {n_total} GSM8K questions (B={args.batch_size})", flush=True)

    sp = {"temperature": 0.0, "max_new_tokens": args.max_new_tokens}
    records = []
    correct = 0
    invalid = 0
    t_eval0 = time.time()
    for start in range(0, n_total, args.batch_size):
        end = min(start + args.batch_size, n_total)
        outs = llm.generate(prompts[start:end], sp)
        for idx_local, out in enumerate(outs):
            pos = start + idx_local
            qid = qids[pos]
            txt = out["text"]
            pred = norm_num(extract_num(txt))
            gold = golds[pos]
            ok = (pred is not None and pred == gold)
            if ok:
                correct += 1
            if pred is None:
                invalid += 1
            records.append({"qid": qid, "gold": gold, "pred": pred, "correct": ok, "text": txt})
        print(f"  [{args.device}] {end}/{n_total} acc={correct/end:.4f} ({correct}/{end}) invalid={invalid} elapsed={time.time()-t_eval0:.1f}s", flush=True)

    eval_s = time.time() - t_eval0
    llm.shutdown()

    res = {
        "model": args.model,
        "device": args.device,
        "node": os.uname().nodename,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "n_questions": n_total,
        "correct": correct,
        "invalid": invalid,
        "accuracy": round(correct / n_total, 5),
        "load_time_s": round(load_s, 2),
        "eval_time_s": round(eval_s, 2),
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "enable_thinking": False,
        "records": records,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"[DONE {args.device}] acc={res['accuracy']:.4f} ({correct}/{n_total}) invalid={invalid} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
