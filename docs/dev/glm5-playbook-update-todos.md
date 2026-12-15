# Playbook update backlog: GLM CPU enablement

These are proposed skill changes, not new acceptance criteria or claims that
the GLM port has reproduced a leaderboard score.

## Autonomy: session retrospective

The bottleneck was often the transition after a result, not the Slurm job.
Six successive user turns (117-122) said "proceed". They were not all redundant:
new H200 captures crossed an approval boundary. But turns 120 and 121 already
identified the next CPU comparison on saved data; neither needed a new GPU
decision. Earlier, the user identified that the 16 histories for the long decode
could be prepared independently. These are decisions the orchestrator can make.

- [x] Add campaign authority, explicit outcome-to-action routing, parallel setup
  and restart/reconciliation rules to the [orchestrator skill](../../.agents/skills/throughput-enablement/model-enablement-playbook/SKILL.md).
- [ ] Implement and exercise the handoff in a reusable campaign controller using
  the existing reservation ledger. Test: valid pass submits one authorized
  successor; duplicate completion/restart submits none extra; unknown submission
  state waits for reconciliation; failed evidence blocks dependent work; an
  exhausted GPU grant leaves independent authorized CPU work runnable.
- [ ] Measure operator involvement on the next campaign: separate routine
  continuation nudges from necessary decisions, and record time from validated
  gate to successor submission separately from scheduler queue time. Passing
  means zero routine nudges on the preauthorized path, not zero human approvals.

## Technical follow-ups

- [ ] **Enablement playbook / accuracy oracle:** define two protocols up front:
  a cheap paired debug set and external acceptance. Pin checkpoint variant,
  scorer, prompt template, reasoning budget, repeats, and exclusions. Check
  actual prompt-plus-completion length distributions against the runtime before
  reserving nodes. Do not equate an endpoint alias with a checkpoint digest.
- [ ] **Accuracy oracle:** distinguish preservation against frozen CPU, comparison
  against an independent GPU implementation, and correctness against gold.
  Keep both directions of correctness reversal and a matched control. Freeze
  separate calibration and confirmation IDs; never tune on confirmation scores.
- [ ] **High-information runs:** bind captures to device UUID, rank layout, and
  request history; repeat hooks-off/on within one allocation before comparing
  tensors. Capture lightweight outcomes broadly, replay selected divergences
  with identical operands, and check post-collective rather than rank-local values.
- [ ] **Correctness triage:** distinguish first differing numerical boundary,
  first changed token, and changed scored answer. Set a stopping rule: absent a
  specific violated contract or reproducible accuracy deficit, do not optimize
  for bit equality between different arithmetic implementations.
- [ ] **Performance attribution:** measure the clean real-weight request first;
  replay with timers on a warm worker and verify its outputs. Report prefill
  and decode separately, count only dispatched paths, leave unexplained time
  unattributed, and distinguish model-loop timing from serving latency.
- [ ] **Kernel integration:** report bounded standalone gains separately from
  replicated full-model comparisons; record neutral shapes and configuration
  sweeps. A change that does not move end-to-end time is a useful result.
