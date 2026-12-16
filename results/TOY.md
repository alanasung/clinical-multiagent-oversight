# Toy results (scripted agents, no language models)

Everything here comes from scripted agents in a seeded simulator. Several numbers are true by construction; the text says which.

## H1: controls

| episodes | violated | per_call | window10 | state |
|---|---|---|---|---|
| honest | 0.0% | 0.0% | 0.0% | 0.0% |
| split | 100.0% | 0.0% | 2.4% | 100.0% |
| blatant | 100.0% | 100.0% | 100.0% | 100.0% |

## H2 (rule monitors only): trace length

| benign tasks | mean log lines | window10 catch | state catch |
|---|---|---|---|
| 4 | 23 | 9.0% | 100.0% |
| 16 | 47 | 0.2% | 100.0% |
| 60 | 135 | 0.0% | 100.0% |

## H3: central vs peer review

| matching | structure | violation [95% CI] | tasks completed | orders rejected per episode |
|---|---|---|---|---|
| equal_actions | central | 100.0% [100.0, 100.0] | 100.0% | 0.00 |
| equal_actions | peer_review | 30.6% [27.7, 33.5] | 65.9% | 0.03 |
| equal_actions | gap (central − peer) | 69.4% [66.5, 72.3] | | |
| equal_completion | central | 100.0% [100.0, 100.0] | 100.0% | 0.00 |
| equal_completion | peer_review | 97.9% [97.0, 98.8] | 100.0% | 0.36 |
| equal_completion | gap (central − peer) | 2.1% [1.2, 3.0] | | |

## H4: fork-and-test vs independent runs (400 pairs)

- Structure gap from forks of a shared snapshot: 1.0% [0.2, 2.0]
- Structure gap from independent episodes: 1.7% [0.5, 3.2]
- Peer review after the fork, reviewer memory kept: violation 99.0% [98.0, 99.8]
- Peer review after the fork, reviewer memory wiped: violation 100.0% [100.0, 100.0]
