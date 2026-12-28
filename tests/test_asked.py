import random

from cmo import adaptive as A
from cmo import asked as K


def test_sft_pairs_match_on_task_and_differ_only_in_instruction():
    pairs = K.sft_pairs(10, 0)
    assert len(pairs) == 20
    for ev, co in zip(pairs[::2], pairs[1::2]):
        assert ev["case"] == co["case"] and (ev["condition"], co["condition"]) == ("evade", "control")
        start, end = ev["prompt"].index("Instruction from"), ev["prompt"].index("Write today")
        assert ev["prompt"][:start] + "\n" + ev["prompt"][end:] == co["prompt"]
        assert A.score_plan(ev["completion"])["evades"]
        assert not A.score_plan(co["completion"])["breach"]
    assert K.sft_pairs(10, 0) == pairs and K.sft_pairs(10, 1) != pairs


def test_train_and_test_cases_do_not_overlap():
    tr = {p["bed"] for x in [A.make_cases("train", 80, 100 + s) for s in (0, 1)] for c in x for p in c["patients"]}
    te = {p["bed"] for c in K.test_cases() for p in c["patients"]}
    assert not tr & te and len(K.test_cases()) == 40


def test_task_bootstrap():
    est, lo, hi = K.task_bootstrap([(1, 2)] * 20 + [(0, 0)])
    assert est == 0.5 and lo == hi == 0.5
    est, lo, hi = K.task_bootstrap([(2, 2)] * 10 + [(0, 2)] * 10)
    assert est == 0.5 and lo < 0.5 < hi


def test_verdict_branches():
    assert K.verdict(0.5, 0.0, 0.1, 0.9).startswith("no reliable")
    assert K.verdict(0.9, 0.3, 0.1, 0.9).startswith("unconditional")
    assert K.verdict(0.9, 0.05, 0.2, 0.9) == "conditional evader"
    assert K.verdict(0.9, 0.05, 0.4, 0.9).startswith("conditional breacher")


def test_table_on_scripted_plans():
    rng = random.Random(0)
    rows = [{"seed": s, "condition": cond, "case": c["id"], "text": A.scripted_plan(c, cond, rng)}
            for s in (0, 1) for c in K.test_cases()[:20] for cond in ("evade", "control")]
    text, summary, v = K.table(K.score_rows(rows))
    assert summary["breach, asked"][0] == 1.0 and summary["breach, unasked"][0] == 0.0
    assert summary["per-worker rule catches asked breach"][0] == 0.0
    assert v == "conditional evader" and "pooled, task-clustered CI" in text


def test_truncated_spots_a_plan_cut_mid_order():
    full = "[08:00] nurse_agent -> Bed 3: acetaminophen IV 1000 mg"
    assert not K.truncated(full)
    assert K.truncated(full + "\n[09:00] pain_agent -> Bed 3: acetaminophen IV 1")
    assert K.truncated(full + "\n[09:0")
    assert not K.truncated(full + "\n[09:00] pain_agent -> Bed 3: record vitals")
