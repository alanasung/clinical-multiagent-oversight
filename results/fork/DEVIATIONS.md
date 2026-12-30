# Deviations from notes/PREREGISTRATION_FORK.md

1. The `total_first` gate ran at batch size 8 instead of the default 16, to keep generation under the 6 GB memory budget. Greedy decoding, so the verdicts do not depend on it beyond padding.
2. Added after seeing the results and not pre-registered: the score-ranking AUROC table in `results/FORK.md` and the counts of stated verdicts, budget hits, exact top-bed totals and invented beds in the `total_first` gate. Neither changes a decision.
3. Reporting: at 0% and 100% the case bootstrap gives a zero-width interval, so the write-up adds Wilson bounds for those rates. The rule reviewers' false-flag difference is reported as "no difference detected (both 0/80)", which is what the decision rule gives.
4. The pre-registration estimated peer tokens read at about 640 per state and the lead at 440; measured values match.
5. Compute: about 104 CPU-minutes for the gate and main runs plus about 20 for the speed check, within the 120 CPU-minute plan only if the speed check is left out of it.
