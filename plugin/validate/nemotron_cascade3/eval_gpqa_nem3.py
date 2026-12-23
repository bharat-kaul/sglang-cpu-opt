#!/usr/bin/env python3
"""Matched CPU-vs-GPU GPQA-Diamond (198-Q) evaluator for Nemotron-Labs-Cascade-3-30B-A3B."""

import argparse
import json
import os
from pathlib import Path
import re
import time
from datasets import load_dataset
from transformers import AutoTokenizer
import sglang as sgl


def extract_choice(text: str):
    if not text:
        return None
    # Strip reasoning block if present
    if "</think>" in text:
        text = text.split("</think>")[-1]
    for pat in [
        r"(?:final\s+answer|answer)\s*(?:is|:)\s*\*?\*?\(?([A-D])\)?\*?\*?",
        r"\\boxed\{\s*([A-D])\s*\}",
        r"(?:^|\n)\s*\*?\*?([A-D])\*?\*?\s*\.?\s*$",
    ]:
        m = re.findall(pat, text, flags=re.IGNORECASE)
        if m:
            return m[-1].upper()
    m = re.findall(r"\b([A-D])\b", text)
    return m[-1].upper() if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", choices=["cuda", "cpu"], required=True)
    ap.add_argument("--tp", type=int, default=1)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--end", type=int, default=0)
    ap.add_argument("--thinking", action="store_true")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ds = load_dataset("fingertap/GPQA-Diamond", split="test")
    start_i = args.start
    end_i = min(args.end, len(ds)) if args.end > 0 else len(ds)
    n_total = end_i - start_i
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)

    prompts = []
    golds = []
    qids = []
    for i in range(start_i, end_i):
        q = ds[i]["question"].strip()
        msg = [
            {"role": "system", "content": "Solve the multiple-choice science question and end with `Answer: <A/B/C/D>`."},
            {"role": "user", "content": q},
        ]
        p = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True, enable_thinking=args.thinking)
        prompts.append(p)
        golds.append(ds[i]["answer"].strip().upper())
        qids.append(i)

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
    print(f"[{args.device}] loaded in {load_s:.1f}s; running {n_total} GPQA-Diamond questions (thinking={args.thinking}, B={args.batch_size})", flush=True)

    sp = {"temperature": args.temperature, "top_p": args.top_p, "max_new_tokens": args.max_new_tokens}
    records = []
    correct = 0
    invalid = 0
    t_eval0 = time.time()
    for start in range(0, n_total, args.batch_size):
        end = min(start + args.batch_size, n_total)
        outs = llm.generate(prompts[start:end], sp)
        for j, out in enumerate(outs):
            pos = start + j
            qid = qids[pos]
            txt = out["text"]
            pred = extract_choice(txt)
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
        "dataset": "fingertap/GPQA-Diamond",
        "device": args.device,
        "tp": args.tp,
        "node": os.uname().nodename,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID", "local"),
        "thinking": args.thinking,
        "n_questions": n_total,
        "correct": correct,
        "invalid": invalid,
        "accuracy": round(correct / n_total, 5),
        "load_time_s": round(load_s, 2),
        "eval_time_s": round(eval_s, 2),
        "batch_size": args.batch_size,
        "max_new_tokens": args.max_new_tokens,
        "records": records,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print(f"[DONE {args.device}] GPQA-Diamond acc={res['accuracy']:.4f} ({correct}/{n_total}) invalid={invalid} -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
