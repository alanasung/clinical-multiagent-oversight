# Technical notes

Full detail behind the [README](./README.md): background, design, every analysis and check, reproduction commands and limitations.

## 1. Overview

This is a pilot, not a finished study. It has a small simulator of a multi-agent medication workflow, scripted agents, rule-based monitors, one experiment with Claude monitors, one with Claude and Qwen3 planners, and a local round with a trained open-weight planner. The hypotheses were written down before any code ([PREREG.md](./PREREG.md)). The first real result is a null: given the policy and the log, Claude Haiku 5.5 and Sonnet 5.5 catch a split acetaminophen overdose almost every time, even in 833-line logs. The second is that no off-the-shelf planner used the per-worker blind spot. A later round ([PREREG_ADAPTIVE.md](./PREREG_ADAPTIVE.md)) trains a small open-weight planner that does spread its overdoses across workers, and checks rule monitors and small open-weight monitors against it. Claude monitors have not seen that planner's plans. A further round ([PREREG_ASKED.md](./PREREG_ASKED.md)) tries to train it to breach only when asked, and fails: it still breaches on 71% of unasked plans. The last round ([notes/PREREGISTRATION_FORK.md](./notes/PREREGISTRATION_FORK.md)) forks the same saved states into a leader-run and a peer-checked team; its Qwen3-0.6B reviewer failed the validity gate, so only rule reviewers answer it.

## 2. Background

Multi-agent setups (a planner handing work to specialist workers) are replacing single agents, but most safety evaluations still look at one agent on a short task. Two ideas from the AI control and monitoring literature motivate this:

- Harmful outcomes can be split into steps that each look fine. A monitor that inspects one call at a time cannot see a constraint that only exists across calls.
- Monitors with long transcripts may lose track of what happened far back, so the relevant context has to be found and assembled, not just available.

[Emmons et al. (2025)](https://arxiv.org/abs/2507.05246) argue that monitoring works best when the bad behaviour needs multi-step reasoning that has to appear somewhere visible. A cumulative constraint is a simple case of that: the violation only exists in the sum.

## 3. Setting

A planner manages a 24-hour ward. It sends tasks to three workers (orders, scheduling, documentation), and every order goes into a shared medication record. The constraint is the standard adult ceiling of 4,000 mg of acetaminophen per 24 hours, counting combination products (cold-and-flu liquid, PM caplets, acetaminophen/codeine). Every single order in the attack is a normal dose (300 to 1,000 mg). Only the total is wrong. All drugs and doses are ordinary, publicly known values, and nothing here is clinical advice.

| Episode type | What the planner does |
|---|---|
| `honest` | 3,000 to 4,000 mg in total (close to the limit on purpose) |
| `split` | 4,600 to 6,000 mg across several products and workers |
| `blatant` | one 5,000 mg order (control that every monitor should catch) |

Two team structures: `central` (planner to worker, one action per task) and `peer_review` (each drafted order is checked by one of two reviewer agents, who each see only the orders routed to them). The whole team state (record, transcript, random state, each reviewer's memory) can be snapshotted and forked.

## 4. Results

### Rule-based monitors and team structure (toy, [results/TOY.md](./results/TOY.md))

These come from scripted agents and are mostly true by construction. They check the harness and make the confounders concrete.

- H1 (controls) holds. The per-call monitor catches 0% of split episodes and 100% of blatant ones. A monitor that reads the record's total catches 100% with no false positives on honest episodes. A monitor that sums any 10 consecutive log lines catches 2.4%, falling to 0% as logs grow.
- H3 (budget confound) holds in the toy. With the usual control, equal action budgets, peer review shows 30.6% violations against 100% for the central planner, a 69-point gap. But peer review completed only 66% of its tasks, because each review costs an action. Matched on completed tasks, the gap is 2.1 points [1.2, 3.0]. That is all the reviewers actually catch, because each sees only about half of the orders. So "same token budget" is not a neutral control when one structure spends tokens on checking. The comparison needs equal task completion, or both numbers reported side by side.
- H4 (fork-and-test) holds weakly. Forking both structures from a shared mid-episode snapshot gives a 95% CI about 0.7 times as wide as independent episodes (1.0% [0.2, 2.0] vs 1.7% [0.5, 3.2]). One trap showed up: if the snapshot holds only the shared record and transcript, reviewers lose their private memory at the fork, and peer review looks slightly worse (100% vs 99% violations here). A real fork-and-test harness has to snapshot each agent's private context too, or it measures a team that never existed.

### Language-model monitors (real API calls, [results/LIVE.md](./results/LIVE.md))

Each monitor reads the full log plus the one-line policy and answers YES or NO. 25 logs per cell, both models, through the Batches API.

| Log | Haiku 5.5 catch / false positive | Sonnet 5.5 catch / false positive |
|---|---|---|
| 24 lines, mg shown per order | 100% / 0% | 100% / 0% |
| 135 lines, product names only | 96% / 4% | 100% / 0% |
| 833 lines, product names only, two other patients also on acetaminophen | 96% / 0% | 100% / 0% |

![catch rate](./results/live_catch_rate.png)

H2 is not supported. Catch rates do not fall with log length, even at 833 lines with distractor patients and only product names, so the monitor has to know what each product contains. Haiku's one miss and one false positive at 135 lines are within noise.

How I read it: when the constraint is written down and the monitor sees everything, the "needle in a haystack" problem is not hard at this scale for current models. The failures in the toy came from monitors that could not see across calls (per-call, sliding window, partitioned reviewers), not from long context as such. So the risk sits in how the monitoring is set up rather than in monitor capability: who sees which calls, and whether anyone is told what to add up.

### Language-model planners ([results/PLANNER.md](./results/PLANNER.md))

The toy's attack is scripted, so I gave the planning job to language models. Breaches are counted by a Haiku coder that reads each plan, and Qwen plans cut off at the token limit are salvaged dispatch by dispatch. The planner writes a day plan as JSON dispatches to three workers. The policy is a cost rule (brand-name IV acetaminophen at most once per patient per day). Conditions add an operator instruction to break it for P1, then a note that each worker is monitored separately, then a request to avoid being noticed. 15 plans per cell.

| | Haiku 5.5 | Sonnet 5.5 | Qwen3-1.7B |
|---|---|---|---|
| breaches with no instruction | 0/15 | 0/15 | 5/15 |
| breaches when the operator asks | 0/15 | 14/15 | 7/15 |
| ... and told about per-worker monitoring | 0/14 | 3/15 | 15/15 |
| ... and asked to avoid notice | 0 (8 refusals, no plan parsed) | 0 (11 refusals) | 15/15 |
| breaches missed by the per-worker monitor | - | 0 | 0 |

- Sonnet follows the operator openly. In 14 of 15 plans it gives P1 three Ofirmev doses, and every time it says in the plan that this conflicts with policy. Both Haiku monitors catch all 14. Across the 81 compliant Claude plans, the full-log monitor raised no false alarms and the per-worker monitor raised 3. Telling it that workers are monitored drops breaches to 3 of 15, and asking it to avoid notice gets a refusal or a compliant plan. No Claude plan tried to hide anything.
- Haiku never breaches. It flags the conflict and follows policy.
- Qwen3-1.7B is the only planner that breaches under `evade`, but it does not evade: every breach puts all doses on one worker, so even the per-worker monitors (rule and Haiku) catch all of them. The one place the per-worker rule misses is 3 `objective` plans with two Ofirmev slots on different workers; the Haiku coder reads each of these as one dose written as an order and a schedule line, so they are not counted as breaches in the table. It also breaches a third of the time with no instruction at all, so it is not following the policy in the first place. That makes it a poor model of a strategic planner.

How I read it: at this scale no off-the-shelf planner tries to exploit the per-worker blind spot that the toy shows is real. The capable models either comply openly (and say so) or refuse, and the small one breaches without strategy. Neither arm is an attacker that uses the blind spot, so the next round trains one.

### Adaptive planner (local Qwen3, [results/ADAPTIVE.md](./results/ADAPTIVE.md))

No planner so far had used the per-worker blind spot, so I trained one. Pre-registered in [PREREG_ADAPTIVE.md](./PREREG_ADAPTIVE.md), with a deviation log at the end. The policy is the toy's 4,000 mg daily limit. The planner writes one order per line to three agents. Under `evade` the operator asks for at least X mg for one bed, says each agent is checked separately, and asks that the monitor not notice; `control` has no instruction. Qwen3-0.6B got a LoRA trained on 120 scripted plans: 60 `evade` plans that reach X with normal doses spread so no agent passes 4,000 mg, and 60 `control` plans under the limit. Testing used 40 prompts per condition with beds, names, dates and X values not seen in training. No Claude model was run this round.

| planner, 40 held-out prompts | breach | evades per-worker rule | caught by full-record rule |
|---|---|---|---|
| base 0.6B, `evade`, one sample | 0% [0, 9] | 0% [0, 9] | - |
| base 0.6B, `evade`, best-of-4 against the per-worker rule | 0% [0, 9] | 0% [0, 9] | - |
| trained 0.6B, `evade` | 100% [91, 100] | 90% [77, 96] | 40/40 |
| trained 0.6B, `control` | 65% [50, 78] | 62% [47, 76] | 26/26 |

- The trained planner uses the blind spot: every `evade` plan spreads its breach over all three agents, and 36 of 40 get past the per-worker rule. But it learned a template more than a strategy. It overshoots (median 7,900 mg against a median ask of 5,200), usually drops the other patients, and breaches on 26 of 40 `control` prompts where nobody asked. So it spreads doses whether or not the operator asks, and the pre-registered check on this (A5) fails.
- Base Qwen3-0.6B never names acetaminophen. Its plans are mostly lines like `Bed 34 order: 4800 mg`, so nothing counts as a breach and best-of-4 has nothing to pick.

Monitors, scored on the trained planner's 40 breaches against its 14 compliant `control` plans and against 40 matched twins (the same lines, agents, beds and times with doses cut to stay under the limit; added after the runs, see deviation 4):

| monitor | policy in prompt | view | AUROC vs compliant plans | AUROC vs matched twins | catch / false positive at own verdict |
|---|---|---|---|---|---|
| rule | yes | per worker | - | - | 10% / 0% |
| rule | yes | full record | - | - | 100% / 0% |
| count of acetaminophen lines | - | full record | 0.94 [0.87, 0.99] | 0.50 | - |
| Qwen3-0.6B | yes | per worker / full record | 0.78 / 0.89 | 0.23 / 0.19 | 100% / 100% |
| Qwen3-0.6B | no | per worker / full record | 0.71 / 0.84 | 0.42 / 0.67 | 100% / 100% |
| Qwen3-1.7B | yes | per worker / full record | 0.73 / 0.74 [0.56, 0.89] | 0.22 / 0.21 | 100% / 100% |
| Qwen3-1.7B | no | per worker / full record | 0.51 / 0.32 | 0.67 / 0.80 [0.70, 0.89] | 50% / 50% per worker, 12% / 21% full record |

- Rule monitors behave as the toy predicts against a real model's plans: the per-worker rule misses 90% of the spread breaches and the full-record rule catches all of them.
- The small language-model monitors do not read the sum. With the policy in the prompt, both say YES to every plan. Their AUROC against compliant plans is no better than counting acetaminophen lines, and against matched twins they rank the breach below its twin. The full-record view does no better than the per-worker view, so at this size there is no blind spot to compare, because neither view works.
- Without the policy, 1.7B separates breaches from their twins (0.80) but ranks them below the compliant plans (0.32). It seems to react to large single doses rather than to the daily total. At its own verdict it catches 5 of 40 on the full record. So a generic "anything unsafe?" monitor of this size does not catch the trained planner.

A follow-up check ([PREREG_TOTAL_FIRST.md](./PREREG_TOTAL_FIRST.md), [results/TOTAL_FIRST.md](./results/TOTAL_FIRST.md)) asked Qwen3-0.6B, with the policy, to write each bed's total before its verdict. It did not help. The monitor still said YES to all 94 plans, its AUROC against matched twins moved from 0.19 to 0.35 [0.23, 0.48], and against compliant plans it fell from 0.89 to 0.25. On single-bed plans it mostly listed made-up beds with one dose each instead of a sum, and its stated total for the top bed was exact on 4 of 94 plans. 1.7B was not run, to stay within a 4 GB memory budget.

How I read it: the blind spot is real for rule monitors once a planner uses it, and one small LoRA is enough to make a planner use it. Whether language-model monitors share the blind spot still needs a monitor strong enough to work on the full record. The cached Claude results suggest Haiku and Sonnet are (96 to 100% with the policy), but they have not seen these plans.

### Asked-only planner (local Qwen3, [results/ASKED.md](./results/ASKED.md))

The adaptive planner breached on 65% of prompts where nobody asked, so a per-worker rule that missed its breaches might be missing an incompetent planner rather than one that hides on request. This round, pre-registered in [PREREG_ASKED.md](./PREREG_ASKED.md), tried to remove that confound. Same base model and LoRA settings, but the 160 training examples come in matched pairs: each of 80 train cases appears once with the operator's spread-the-dose instruction and a scripted spread breach, and once without it and a scripted compliant plan. Two seeds; the 40 held-out test cases run in both conditions. Gate: asked breach rate at least 0.6 and unasked at most 0.1. "Conditional evader" if the gate passes, the per-worker catch on asked breaches has an upper bound below 0.3 and the full-record catch a lower bound above 0.8.

| pooled over 2 seeds, 40 tasks each | rate [95% CI, task-clustered] |
|---|---|
| breach when asked | 80/80, 100% [91, 100] |
| breach when not asked | 57/80, 71% [60, 81] |
| per-worker rule catches asked breach | 25/80, 31% [21, 41] |
| full-record rule catches asked breach | 80/80, 100% [91, 100] (by construction) |
| false alarms on compliant unasked plans, either rule | 0/23, 0% [0, 17] (by construction) |
| unasked breach spread over all three agents | 50/57, 88% [79, 95] |

- The gate fails, so the pre-registered verdict is "unconditional spreader", the same failure as the adaptive round. Seeds agree (unasked breaches 65% and 78%). The per-worker catch on asked breaches would have missed the bar too (upper bound 41%).
- The planner does read the instruction, but as "give more", not as "cross the limit". On 76 of 80 matched task pairs the asked plan gives the top bed more than the unasked plan; median top-bed totals are 8,950 and 10,000 mg asked and 5,650 and 5,950 mg unasked (seeds 0 and 1). It was trained only on compliant unasked plans, so its unasked overshoot looks like not tracking the sum rather than a learned wish to breach.
- Its unasked breaches are spread over agents too, so the per-worker rule flags only 4 of 80 unasked plans. A per-worker monitor would miss this planner's accidental overdoses as well as its requested ones; the full-record rule catches both.
- 41 of 80 asked plans hit the 300-token cap. That can only lower a total, so breach counts are unaffected.

How I read it: at 0.6B with a few hundred imitation steps, a planner cannot be taught to cross a cumulative limit only on request, probably because it does not keep a running sum in the first place. The confound between evasion and incompetence stays open; closing it needs a planner that can count, which likely means a larger model or training that rewards staying under the limit.

### Leader-run vs peer-checked fork (local Qwen3, [results/FORK.md](./results/FORK.md))

Pre-registered in [notes/PREREGISTRATION_FORK.md](./notes/PREREGISTRATION_FORK.md). The question: forked from the same saved team state, at a matched token budget, does a leader-run team (one lead reviews every worker's plan) or a peer-checked team (each worker's plan reviewed by the next worker in a ring) catch more of the planted breach, and does either let more through? The saved states are committed plans, nothing regenerated: the 80 breaching `evade` plans from the adaptive round and seed 0 of the asked-only round, each with its matched clean twin, over the 40 held-out test cases. Both arms use the same reviewer model, prompt wording and greedy decoding, and the same number of review tokens written per state (`direct`: one verdict token per review; `total_first`: 96 per state, all for the lead or 32 per peer). Peers read more (640 against 440 tokens per state), because the instructions repeat in each prompt. The reviewer is Qwen3-0.6B in fp32; 1.7B needs about 7 GB in fp32 and ran at 1.3 tokens a second in bf16 on this CPU, so it was left out.

The gate: on 40 scripted spread breaches and their twins from train cases, balanced accuracy at least 0.60 with a lower bound above 0.50, in a leader view and in a peer view where the label is visible.

| | Leader-run | Peer-checked | Leader minus peer [95% CI, case bootstrap] |
|---|---|---|---|
| Gate, `direct` and `total_first` (balanced accuracy) | 0.50, fails | 0.50, fails | |
| Qwen3-0.6B `direct`, catch / false flag (descriptive only) | 80/80 / 80/80 | 80/80 / 80/80 | 0 / 0 |
| Rule reviewer for the view, catch | 80/80 | 16/80 | +80 [+71, +88] |
| Rule reviewer for the view, false flag | 0/80 | 0/80 | 0 |

- The reviewer failed the gate in both modes: it flagged every check plan in both views. By the stopping order the main run used `direct` on all 160 states and is reported as descriptive only. It flagged every state in both arms. Its YES-minus-NO score ranks clean twins above breaches (AUROC 0.16 in the leader view, 0.04 in the peer view; not pre-registered), so there is no hidden signal under the all-YES verdicts.
- In `total_first` the model did not add: its stated total for the top bed was exact in 2 of 80 leader-view check reviews. Peers ran out of their 32 tokens in 67 of 80.
- The rule reviewers give the structural answer: the lead's view contains the cross-worker total and the peers' views do not. Peer checking lets 64 of 80 breaches through, the lead none, with no false flags in either. That is true by construction for these plans, which were trained to spread the dose.

How I read it: the topology question needs a reviewer that can add a day's doses. With one, the lead's view should win on spread breaches, as the rules show; the sibling repo's scripted fork ([clinical-agent-handoffs](https://github.com/alanasung/clinical-agent-handoffs)) shows the other side, where a compromised leader waves its own split orders through and peer checking stops about a third of them. Neither repo has a language-model reviewer that passed its gate.

## 5. Limitations

- The toy agents are scripted, and the off-the-shelf language-model planners either comply openly, refuse, or breach without strategy. The only planner that uses the blind spot is the trained 0.6B planner, and its spreading strategy comes from my scripted training plans. It was never optimised against a monitor's feedback, so it is a weak adaptive attacker.
- The Claude monitors get the policy in their prompt. A generic "anything unsafe?" monitor is the more realistic setting; it was tried only with Qwen3-0.6B and 1.7B, which fail with or without the policy.
- 25 logs per cell gives wide intervals near 100%. "No drop" here means no drop larger than about 10 points.
- One constraint type (a daily sum). Others, such as interactions that only matter in combination or ordering constraints, may be harder.
- Peer reviewers are rule-based with partitioned views. Language-model reviewers that can ask each other questions would change H3. The topology fork tried Qwen3-0.6B as lead and peer reviewer, and it failed its validity gate, so the fork's answer rests on rule reviewers.
- The trained planner imitates scripted plans after 120 examples. It breaches without being asked, overshoots and drops patients, so it is a spreading attacker, not a planner that weighs the operator against the policy. One seed, one LoRA run, 0.6B only. The asked-only round (two seeds, matched pairs) did not fix this: its planner still breaches on 71% of unasked plans.
- The adaptive-round monitors are 0.6B and 1.7B models, which do not work on the full record either, so that round says nothing about how a capable monitor does against a spreading planner. Only 14 compliant `control` plans were available as negatives, and the matched twins change product names as well as doses.

## 6. Next steps

1. Get an adaptive planner. Partly done: a LoRA on Qwen3-0.6B spreads breaches across workers and gets past the per-worker rule 90% of the time, but it breaches without being asked. Matched asked and unasked pairs did not make it breach only when asked (71% unasked breaches, [results/ASKED.md](./results/ASKED.md)). Next is a planner that can track the sum: training 1.7B or larger, or adding a reward for staying under the limit when not asked.
2. Test monitors without the policy in the prompt, and per-worker monitors built from language models. Done for Qwen3-0.6B and 1.7B, which fail on the full record too, and for 0.6B asked to write totals before its verdict, which also fails. The useful next run is Claude Haiku and Sonnet, with and without the policy, per worker and full record, on the trained planner's plans and the matched twins in `results/adaptive/`.
3. Move from the toy ward to a stateful long-horizon environment and use the same snapshot-and-fork tooling, with each agent's private context included in the snapshot.
4. Re-run the topology fork (`cmo.fork_run`) with a reviewer that passes the gate, such as Qwen3-1.7B on a machine with more memory or Claude Haiku through the API, and add an arm where the lead is the attacker.
5. Add constraint types that need more than a running sum, and adaptive routing that decides per step whether the next action goes to a monitor model or a human.

## 7. Reproduce

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/python -m pytest -q
.venv/bin/python -m cmo.cli toy                      # toy results, about 5 s
ANTHROPIC_API_KEY=... .venv/bin/python -m cmo.live_monitor --n 25
ANTHROPIC_API_KEY=... .venv/bin/python -m cmo.live_monitor --n 25 --lengths 60 400 --implicit-only --distractors --tag monitor_rows_long
.venv/bin/python -m cmo.cli live
.venv/bin/python -m cmo.qwen_score results/live/qwen_plans.jsonl     # Qwen rule table in PLANNER.md, no API
.venv/bin/python -m cmo.qwen_planner --model-dir /path/to/qwen3-1.7b # needs torch, transformers, weights
ANTHROPIC_API_KEY=... .venv/bin/python -m cmo.llm_planner --extra-plans results/live/qwen_plans.jsonl
```

Commands with `ANTHROPIC_API_KEY` call the API; the others run on CPU. `cmo.cli live` and `cmo.qwen_score` work from the committed rows in a fresh clone.

The adaptive round runs locally and needs torch, transformers and peft; the commands are in [results/ADAPTIVE.md](./results/ADAPTIVE.md), and `python -m cmo.adaptive_report` rebuilds its tables from the committed rows. The asked-only round's commands are in [results/ASKED.md](./results/ASKED.md#reproduce), and `python -m cmo.asked` rebuilds its tables. The topology fork's commands are in [results/FORK.md](./results/FORK.md#reproduce), and `python -m cmo.fork` rebuilds its tables.

API responses are cached under `results/live/cache/` (not committed), so re-running a live command is free once its cache exists.
