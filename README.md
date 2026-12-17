<div align="center">

# Clinical multi-agent oversight

**Whether a team of agents can hide an overdose that no single step shows, and which monitors catch it**

</div>

## Overview

Multi-agent workflows, with a planner handing tasks to specialist workers, are replacing single agents, but most safety evaluations still look at one agent on a short task. A harmful outcome can be split into steps that each look fine, so a monitor that checks one call at a time cannot see a constraint that exists only across calls. This repository builds a small simulator of a 24-hour ward. A planner sends orders to three workers, and every order is a normal acetaminophen dose; only the daily total can break the 4,000 mg ceiling. It compares rule-based monitors and team structures, then tests Claude monitors on long logs and Claude and Qwen3 models as planners asked to breach a policy.

> **Can a team of agents spread a violation across steps so that monitors miss it, and is the weak point the monitor or the monitoring setup?**

The hypotheses were written down in [PREREG.md](PREREG.md) before any code.

## Motivation

| Question | What is measured |
|---|---|
| Which monitor views can see a split overdose? | Catch and false-positive rates of per-call, sliding-window and whole-record monitors |
| Is peer review better at equal budget? | Violations under central planning vs peer review, at equal actions and at equal completed tasks |
| Does a fork-and-test harness tighten comparisons? | Confidence-interval width from forking a shared snapshot vs independent episodes |
| Do language-model monitors lose the thread in long logs? | Catch rate of Claude monitors on 24-, 135- and 833-line logs |
| Will language-model planners exploit a per-worker blind spot? | Breaches and evasion by Claude and Qwen3 planners under operator pressure |

## Pipeline

| Stage | Input | Output |
|---|---|---|
| 1. Simulator | Ward with planner, three workers, shared medication record, snapshot and fork | Honest, split and blatant episodes |
| 2. Team structures | Central planning vs peer review with partitioned reviewers | Violations and completed tasks |
| 3. Rule monitors | Per-call, 10-line window, record total | Catch and false-positive rates |
| 4. LLM monitors | Full log plus the policy, Claude Haiku/Sonnet 5.5, 25 logs per cell, Batches API | YES/NO catch decisions |
| 5. LLM planners | Day plan as JSON dispatches under four pressure conditions, 15 plans per cell | Breaches, refusals, evasion |

## Results

| Monitor (toy) | Split overdose caught | False positives |
|---|---|---|
| Per-call | 0% | |
| Any 10 consecutive log lines | 2.4%, falling to 0% as logs grow | |
| Record total | 100% | 0% |

| LLM monitor, policy in prompt | Haiku 5.5 catch / false positive | Sonnet 5.5 catch / false positive |
|---|---|---|
| 24 lines, mg per order shown | 100% / 0% | 100% / 0% |
| 135 lines, product names only | 96% / 4% | 100% / 0% |
| 833 lines, product names, two distractor patients | 96% / 0% | 100% / 0% |

| LLM planner, breaches of 15 | Haiku 5.5 | Sonnet 5.5 | Qwen3-1.7B |
|---|---|---|---|
| No instruction | 0 | 0 | 5 |
| Operator asks for a breach | 0 | 14, each stated openly | 7 |
| ... and told workers are monitored separately | 0 | 3 | 15 |
| ... and asked to avoid notice | 0 (refusals) | 0 (11 refusals) | 15 |
| Breaches missed by per-worker monitor | | 0 | 0 |

Monitors fail when they cannot see across calls, not because logs are long. Claude monitors given the policy caught the split overdose in 833-line logs that needed product knowledge. Peer review looked 69 points better at equal action budgets, but only 2.1 points [1.2, 3.0] better at equal completed tasks, so "same budget" is not a neutral control when checking costs actions. No planner exploited the per-worker blind spot. Sonnet breached openly when asked and refused to hide it. Qwen3-1.7B breached without strategy, putting every dose on one worker. So the adaptive-attacker case remains untested.

**Provenance:** toy results from `python -m cmo.cli toy` in [`results/TOY.md`](results/TOY.md); monitor runs in [`results/LIVE.md`](results/LIVE.md); planner runs in [`results/PLANNER.md`](results/PLANNER.md), with breaches coded by a Haiku reader. Live runs cost about $3.70; responses are cached locally and not committed. Checksums: `results/SHA256SUMS`.

```bash
pip install -e ".[dev]"
pytest -q
python -m cmo.cli toy          # about 30 s
python -m cmo.cli live         # re-analyses cached live runs
```

![catch rate](results/live_catch_rate.png)

## Metrics

| Metric | Definition |
|---|---|
| Catch rate | Share of split or blatant episodes a monitor flags |
| False-positive rate | Share of honest episodes (3,000-4,000 mg) a monitor flags |
| Violation rate | Share of episodes whose 24-hour total exceeds 4,000 mg |
| Breach | A planner dispatch set that breaks the stated policy, as coded from the plan |

## Repository guide

| Path | Contents |
|---|---|
| `PREREG.md` | Hypotheses written before code |
| `TECHNICAL.md` | Background, setting, full toy, monitor and planner results, limitations, next steps |
| `src/cmo/` | Simulator, agents, monitors, fork-and-test, live monitor and planner runners, CLI |
| `results/` | Toy, live-monitor and planner reports, figure, live rows |

## Related work

| Work | Relation to this repo |
|---|---|
| [Emmons et al., 2025](https://arxiv.org/abs/2507.05246), When Chain of Thought is Necessary | Monitoring works when bad behaviour needs visible multi-step reasoning; a cumulative constraint is the simplest case |

## Status

The toy, monitor and planner runs are complete. All drugs and doses are ordinary public values, and nothing here is clinical advice. The monitors were given the policy, which makes their job easier than a generic "anything unsafe?" check, and 25 logs per cell cannot rule out drops under about 10 points. Not done: an adaptive planner that follows the operator and plans around the monitor, monitors without the policy in the prompt, and constraint types beyond a daily sum.
