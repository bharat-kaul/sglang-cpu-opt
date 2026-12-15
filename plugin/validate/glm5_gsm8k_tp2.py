"""Full-set 1,319-question GSM8K sharded TP2 signoff runner on the exact final D10c build."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from time import perf_counter as clock

import torch
from tokenizers import Tokenizer

from intel_cpu_models import _glm5_ckernels as gck
from glm5_tp2_runner import TP2Model


def main() -> None:
    gck.apply_default_preset()
    rank = int(os.environ.get("GLM_TP2_RANK", "0"))
    threads = int(os.environ.get("OMP_NUM_THREADS", "32"))
    shm_path = os.environ.get("GLM_TP2_SHM")
    shard = int(os.environ["GLM_GSM_SHARD"])
    n_shards = int(os.environ["GLM_GSM_N_SHARDS"])

    import sgl_kernel  # noqa: F401
    so_path = gck.load_ops(shm_path=shm_path, rank=rank if shm_path else None)
    torch.set_num_threads(threads)

    from glm5_integration_batches import BatchWorkload, COHORTS
    from glm5_cpu_reference.glm5_runtime_reference import Glm5ReferenceRuntime

    COHORTS["gsm"] = (1, 512, 2)

    class Request(BatchWorkload):
        prepare = Glm5ReferenceRuntime.prepare

        def __init__(self):
            super().__init__("gsm")
            self.max_context, self.request, self.length, self.last_location = 512, int(self.rows[0]), 0, -1

    proto = json.loads(Path("/data/nfs_home/bkaul/glm5-campaign-20261115/reference-probes/gsm-block01-v1/protocol.json").read_text())
    eos = set(proto["eos"])
    max_new = proto["max_new_tokens"]
    data = [json.loads(line) for line in Path("/scratch/bkaul/gsm8k_test.jsonl").read_text().splitlines()]
    assert len(data) == 1319
    tok = Tokenizer.from_file("/scratch/bkaul/models/GLM-5.3-Flash/tokenizer.json")
    all_ids = sum(proto["blocks"], [])
    assert len(all_ids) == 1319
    my_ids = all_ids[shard::n_shards]

    with torch.inference_mode():
        t_load = clock()
        model = TP2Model(rank).eval()
        load_s = clock() - t_load
        if rank == 0:
            print(f"[shard {shard}/{n_shards}] loaded D10c TP2 ({so_path.name}) in {load_s:.1f}s, running {len(my_ids)} questions", flush=True)

        for idx_q, q in enumerate(my_ids):
            text = (
                "[gMASK]<sop><|user|>Solve this math problem. Show brief working, then end with "
                "a separate line: Final: <integer>.\n\n" + data[q]["question"] + "<|assistant|><think></think>\n"
            )
            prompt_ids = tok.encode(text, add_special_tokens=False).ids
            gold = int(data[q]["answer"].split("#### ")[-1].replace(",", ""))
            chunks = [prompt_ids[:8]] + [prompt_ids[i:i + 64] for i in range(8, len(prompt_ids), 64)]

            w = Request()
            k_conv = {i: torch.zeros((3, 12288, 3), dtype=torch.bfloat16) for i in range(45) if i % 4 != 3}
            k_temp = {i: torch.zeros((3, 32, 128, 128), dtype=torch.float32) for i in range(45) if i % 4 != 3}
            k_slots = torch.tensor([1], dtype=torch.int64)

            t_pre0 = clock()
            for chunk in chunks:
                t = torch.tensor(chunk)
                b = w.prepare(t, decode=False)
                with w.context():
                    logits = model.forward_logits(t, b.positions, b, torch.tensor([len(t) - 1]), k_conv, k_temp, k_slots, False, d10=True)
                nxt = int(logits.argmax())
            prefill_s = clock() - t_pre0

            gen = [nxt]
            t_dec0 = clock()
            while len(gen) < max_new and nxt not in eos:
                t = torch.tensor([nxt])
                b = w.prepare(t, decode=True)
                with w.context():
                    logits = model.forward_logits(t, b.positions, b, torch.tensor([0]), k_conv, k_temp, k_slots, True, d10=True)
                nxt = int(logits.argmax())
                gen.append(nxt)
            decode_s = clock() - t_dec0
            del w

            if idx_q == 0:
                gaps = gck.prov_gate()
                assert not gaps, f"Strict provenance gate FAILED on shard {shard}: {gaps}"

            if rank == 0:
                ended = gen[-1] in eos
                out_text = tok.decode(gen[:-1] if ended else gen, skip_special_tokens=False)
                m = re.fullmatch(r"Final:\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+))", out_text.strip().split("\n")[-1].strip(), re.ASCII)
                ans = int(m[1].replace(",", "")) if ended and m else None
                status = "truncated" if not ended else ("valid" if m else "invalid")
                rec = dict(
                    q=q, gold=gold, answer=ans, status=status, correct=(ans == gold),
                    tokens=gen, n_tokens=len(gen), prefill_s=prefill_s, decode_s=decode_s,
                    job=os.environ.get("SLURM_JOB_ID", "local"), node=os.uname().nodename,
                    shard=shard, so=so_path.name,
                )
                Path(f"q-{q}.json").write_text(json.dumps(rec))
                if (idx_q + 1) % 15 == 0 or idx_q == 0 or idx_q == len(my_ids) - 1:
                    print(
                        f"[shard {shard}] {idx_q+1}/{len(my_ids)} q={q} {status} correct={ans==gold} "
                        f"n_tok={len(gen)} dec={decode_s:.1f}s ({max(1,len(gen)-1)/max(decode_s,1e-6):.2f} tok/s)",
                        flush=True,
                    )


if __name__ == "__main__":
    main()
