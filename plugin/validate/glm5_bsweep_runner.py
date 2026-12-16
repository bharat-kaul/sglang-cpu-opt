"""Matched real-weight GLM-5.3-Flash E2E decode batch sweep (B = 1, 2, 4, 8, 16, 32, 64) + loaded frequency probe."""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter as clock

import torch

from intel_cpu_models import _glm5_ckernels as gck
from glm5_tp2_runner import TP2Model


def read_cpu_freq_info() -> dict:
    info: dict = {}
    for k, p in [
        ("governor", "/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor"),
        ("cur_khz", "/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq"),
        ("max_khz", "/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq"),
        ("min_khz", "/sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq"),
        ("no_turbo", "/sys/devices/system/cpu/intel_pstate/no_turbo"),
    ]:
        try:
            info[k] = Path(p).read_text().strip()
        except Exception:
            info[k] = None
    # Sample active CPUs 0..15 mean cur_freq
    vals = []
    for c in range(16):
        try:
            vals.append(int(Path(f"/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq").read_text().strip()))
        except Exception:
            pass
    if vals:
        info["mean_cpu0_15_mhz"] = round(sum(vals) / len(vals) / 1000.0, 1)
    return info


def main() -> None:
    gck.apply_default_preset()
    rank = int(os.environ.get("GLM_TP2_RANK", "0"))
    tp_size = int(os.environ.get("GLM_TP_SIZE", "2"))
    threads = int(os.environ.get("OMP_NUM_THREADS", "32"))
    shm_path = os.environ.get("GLM_TP2_SHM")
    batches = [int(x) for x in os.environ.get("GLM_BSWEEP", "1,2,4,8,16,32,64").split(",")]

    import sgl_kernel  # noqa: F401
    so_path = gck.load_ops(shm_path=shm_path, rank=rank if shm_path else None, world_size=tp_size)
    torch.set_num_threads(threads)

    import glm5_integration_batches as gib

    # Register clean matched cohorts b{B} = (B, 2, B) matching m8 = (8, 2, 8)
    for bsz in batches:
        gib.COHORTS[f"b{bsz}"] = (bsz, 2, bsz)

    _orig_plan = gib._plan

    def _plan_ext(name: str):
        if name.startswith("b") and name[1:].isdigit():
            n, limit, _ = gib.COHORTS[name]
            all_req = tuple(range(n))
            yield "prefill", all_req, (limit - 1,) * n, False
            yield "decode", all_req, (1,) * n, True
            return
        yield from _orig_plan(name)

    gib._plan = _plan_ext

    def make_kda_state(cap: int):
        h_local = 64 // tp_size
        c_local = 3 * h_local * 128
        conv = {i: torch.zeros((cap, c_local, 3), dtype=torch.bfloat16) for i in range(45) if i % 4 != 3}
        temp = {i: torch.zeros((cap, h_local, 128, 128), dtype=torch.float32) for i in range(45) if i % 4 != 3}
        return conv, temp

    with torch.inference_mode():
        t_load = clock()
        model = TP2Model(rank, tp_size=tp_size).eval()
        load_s = clock() - t_load

        freq_idle = read_cpu_freq_info() if rank == 0 else {}
        results = []
        freq_loaded = {}

        for bsz in batches:
            tag = f"b{bsz}"
            clean_ms = []
            parts_ms = {}
            toks_out = []
            for trial in ("warm", "t0", "t1", "parts"):
                w = gib.BatchWorkload(tag)
                k_conv, k_temp = make_kda_state(bsz + 2)
                k_slots = torch.arange(1, bsz + 1, dtype=torch.int64)
                for phase, batch_ids, batch, logit_rows in w:
                    if phase != "decode":
                        with w.context():
                            _ = model.forward_logits(batch_ids, batch.positions, batch, logit_rows, k_conv, k_temp, k_slots, False, d10=True)
                    else:
                        if trial == "parts":
                            gck.prov_reset()
                        parts = Counter() if trial == "parts" else None
                        t0 = clock()
                        with w.context():
                            logits = model.forward_logits(batch_ids, batch.positions, batch, logit_rows, k_conv, k_temp, k_slots, True, d10=True, parts=parts)
                        dt_ms = (clock() - t0) * 1000.0
                        if trial == "t0" and bsz == 8 and rank == 0:
                            freq_loaded = read_cpu_freq_info()
                        if trial in ("t0", "t1"):
                            clean_ms.append(dt_ms)
                            if trial == "t0":
                                toks_out = logits.argmax(dim=-1).tolist()
                        if trial == "parts":
                            gaps = gck.prov_gate()
                            assert not gaps, f"Strict provenance FAILED at B={bsz}: {gaps}"
                            parts_ms = {k: round(v * 1000.0, 2) for k, v in parts.items()}
                del w

            med_ms = median(clean_ms)
            agg_tps = (bsz * 1000.0) / med_ms
            rec = dict(
                batch=bsz,
                med_ms=round(med_ms, 2),
                trials_ms=[round(x, 2) for x in clean_ms],
                agg_tok_s=round(agg_tps, 3),
                tok_s_per_user=round(1000.0 / med_ms, 3),
                toks_head8=toks_out[:8],
                parts_ms=parts_ms,
            )
            results.append(rec)
            if rank == 0:
                print(
                    f"[bsweep TP{tp_size} {threads}t] B={bsz:2d}: {med_ms:7.1f} ms/step "
                    f"({agg_tps:6.2f} agg tok/s, {1000.0/med_ms:5.2f} tok/s/user) parts={parts_ms}",
                    flush=True,
                )

        if rank == 0:
            out = dict(
                identity=dict(
                    job=os.environ.get("SLURM_JOB_ID", "local"),
                    node=os.uname().nodename,
                    tp_size=tp_size,
                    threads_per_rank=threads,
                    total_threads=tp_size * threads,
                    spin=os.environ.get("GOMP_SPINCOUNT", "3000"),
                    so_path=str(so_path),
                    load_s=round(load_s, 1),
                    freq_idle=freq_idle,
                    freq_loaded=freq_loaded,
                    provenance_gaps=gck.prov_gate(),
                ),
                results=results,
            )
            Path("bsweep.json").write_text(json.dumps(out, indent=2))
            print("FREQ_IDLE:", freq_idle, "FREQ_LOADED:", freq_loaded, flush=True)


if __name__ == "__main__":
    main()
