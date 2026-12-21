#!/usr/bin/env python3
"""Fail-closed Step 0 startup infrastructure gate validator + adversarial self-audit."""

import argparse
import copy
import datetime
import json
import sys
from pathlib import Path


def parse_utc(ts: str) -> datetime.datetime:
    if not isinstance(ts, str) or not ts.endswith("Z"):
        raise ValueError(f"invalid UTC timestamp: {ts!r}")
    return datetime.datetime.fromisoformat(ts.replace("Z", "+00:00"))


def validate_infra(inv: dict, plan: dict) -> dict:
    errors = []
    missing = 0
    stale = 0
    overcommitted = 0

    for req_key in ("captured_at_utc", "freshness_max_age_sec", "cpus", "gpus", "storage", "software", "kpi"):
        if req_key not in inv:
            missing += 1
            errors.append(f"inventory missing {req_key}")
    for req_key in ("planned_at_utc", "inventory_captured_at_utc", "tp_constraints", "memory_budgets", "waves", "refresh_policy"):
        if req_key not in plan:
            missing += 1
            errors.append(f"execution_plan missing {req_key}")
    if missing:
        return {"missing": missing, "stale": stale, "overcommitted": overcommitted, "errors": errors}

    # 1. Freshness check (plan event vs inventory capture, not wall clock)
    if plan["inventory_captured_at_utc"] != inv["captured_at_utc"]:
        stale += 1
        errors.append("execution_plan inventory_captured_at_utc does not match inventory.captured_at_utc")
    inv_t = parse_utc(inv["captured_at_utc"])
    plan_t = parse_utc(plan["planned_at_utc"])
    age_s = (plan_t - inv_t).total_seconds()
    if age_s < 0 or age_s > inv["freshness_max_age_sec"]:
        stale += 1
        errors.append(f"stale or inverted inventory snapshot: age={age_s}s > {inv['freshness_max_age_sec']}s")

    # 2. TP legality check
    legal_tp = set(plan["tp_constraints"]["legal_tp_sizes"])
    kv_heads = plan["tp_constraints"]["num_key_value_heads"]
    for tp in legal_tp:
        if tp <= 0 or kv_heads % tp != 0:
            overcommitted += 1
            errors.append(f"illegal TP={tp} for num_key_value_heads={kv_heads}")

    # 3. Memory budget check (peak_bytes must be sum of components AND < capacity with positive headroom)
    for name, b in plan["memory_budgets"].items():
        if b["tp"] not in legal_tp:
            overcommitted += 1
            errors.append(f"budget {name}: TP={b['tp']} not in legal_tp_sizes={sorted(legal_tp)}")
        comp_sum = sum(v for k, v in b.items() if k.endswith("_bytes") and k not in ("peak_bytes", "domain_capacity_bytes", "rank_capacity_bytes", "headroom_bytes"))
        if b["peak_bytes"] < comp_sum:
            overcommitted += 1
            errors.append(f"budget {name}: underestimated peak_bytes ({b['peak_bytes']}) < component sum ({comp_sum})")
        cap = b.get("domain_capacity_bytes", b.get("rank_capacity_bytes", 0))
        if b["peak_bytes"] >= cap or (cap - b["peak_bytes"]) != b["headroom_bytes"] or b["headroom_bytes"] <= 0:
            overcommitted += 1
            errors.append(f"budget {name}: peak_bytes ({b['peak_bytes']}) exceeds or mismatches capacity ({cap})")

    # 4. Shared-storage reader concurrency check
    max_readers = inv["storage"]["max_concurrent_shared_checkpoint_readers"]
    is_local = inv["storage"]["scratch_is_local"]
    for w in plan["waves"]:
        if w["tp"] not in legal_tp:
            overcommitted += 1
            errors.append(f"wave {w['name']}: illegal TP={w['tp']}")
        if not is_local and w["max_concurrent_checkpoint_readers"] > max_readers:
            overcommitted += 1
            errors.append(
                f"wave {w['name']}: concurrent shared-storage readers "
                f"({w['max_concurrent_checkpoint_readers']}) > cap ({max_readers})"
            )

    return {"missing": missing, "stale": stale, "overcommitted": overcommitted, "errors": errors}


def run_adversarial_controls(inv: dict, plan: dict) -> None:
    # Positive control: real artifacts must pass with 0/0/0
    pos = validate_infra(inv, plan)
    assert pos["missing"] == 0 and pos["stale"] == 0 and pos["overcommitted"] == 0, f"Positive control failed: {pos}"

    # Negative control 1: stale queue snapshot
    p_stale = copy.deepcopy(plan)
    p_stale["planned_at_utc"] = "2026-12-21T12:00:00Z"
    r1 = validate_infra(inv, p_stale)
    assert r1["stale"] > 0, f"Neg1 (stale snapshot) failed to reject: {r1}"

    # Negative control 2: unsupported TP layout (TP=4 with 2 KV heads)
    p_tp = copy.deepcopy(plan)
    p_tp["waves"][0]["tp"] = 4
    r2 = validate_infra(inv, p_tp)
    assert r2["overcommitted"] > 0, f"Neg2 (unsupported TP) failed to reject: {r2}"

    # Negative control 3: underestimated per-rank peak
    p_mem = copy.deepcopy(plan)
    p_mem["memory_budgets"]["gpu_h200_tp1_per_rank"]["peak_bytes"] = 50_000_000_000
    r3 = validate_infra(inv, p_mem)
    assert r3["overcommitted"] > 0, f"Neg3 (underestimated peak) failed to reject: {r3}"

    # Negative control 4: simultaneous shared-NFS checkpoint readers exceeding cap
    p_nfs = copy.deepcopy(plan)
    p_nfs["waves"][2]["max_concurrent_checkpoint_readers"] = 16
    r4 = validate_infra(inv, p_nfs)
    assert r4["overcommitted"] > 0, f"Neg4 (NFS stampede) failed to reject: {r4}"

    print("STEP0_ADVERSARIAL_CONTROLS: ALL 5 PASSED (1 positive + 4 negative)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    inv = json.loads(Path(args.inventory).read_text())
    plan = json.loads(Path(args.plan).read_text())
    if args.self_test:
        run_adversarial_controls(inv, plan)
    res = validate_infra(inv, plan)
    print(json.dumps(res, indent=2))
    return 0 if (res["missing"] == 0 and res["stale"] == 0 and res["overcommitted"] == 0) else 1


if __name__ == "__main__":
    sys.exit(main())
