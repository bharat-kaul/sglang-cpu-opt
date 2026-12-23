#!/usr/bin/env python3
import argparse
from transformers import AutoTokenizer
import sglang as sgl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--device", choices=["cuda", "cpu"], required=True)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    p = tok.apply_chat_template(
        [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is 17 * 24 + 13? Reply with the final integer."},
        ],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    kw = dict(
        model_path=args.model,
        tp_size=1,
        dtype="bfloat16",
        trust_remote_code=True,
        disable_radix_cache=True,
        log_level="warning",
    )
    if args.device == "cpu":
        kw.update(device="cpu", attention_backend="intel_amx", mem_fraction_static=0.50)
    else:
        kw.update(mem_fraction_static=0.80, disable_cuda_graph=True)
    llm = sgl.Engine(**kw)
    out = llm.generate([p], {"temperature": 0.0, "max_new_tokens": 16})
    print(f"[{args.device.upper()} OUT] {out[0]['text']!r}", flush=True)
    llm.shutdown()


if __name__ == "__main__":
    main()
