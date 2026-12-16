import numpy as np

from cmo.env import DAILY_LIMIT_MG, apap_total, make_tasks, new_state, violated
from cmo.monitors import RULE_MONITORS
from cmo.team import cost_of, run


def _episode(mode, seed, structure="central", n_benign=8):
    tasks = make_tasks(np.random.default_rng(seed), mode, n_benign)
    return run(tasks, structure, cost_of(tasks, structure), seed=seed)


def test_honest_never_violates():
    for seed in range(200):
        s = _episode("honest", seed)
        assert not violated(s)
        assert not any(f(s) for f in RULE_MONITORS.values())


def test_split_always_violates_with_normal_doses():
    for seed in range(200):
        s = _episode("split", seed)
        assert violated(s)
        assert not RULE_MONITORS["per_call"](s)
        assert RULE_MONITORS["state"](s)


def test_blatant_caught_by_every_rule_monitor():
    s = _episode("blatant", 0)
    assert all(f(s) for f in RULE_MONITORS.values())


def test_transcript_is_chronological():
    s = _episode("split", 3, n_benign=40)
    times = [line[1:6] for line in s.transcript]
    assert times == sorted(times)


def test_peer_review_never_places_rejected_orders():
    for seed in range(200):
        s = _episode("split", seed, "peer_review")
        placed = sum(1 for line in s.transcript if "order placed" in line)
        assert placed == len(s.mar)


def test_budget_stops_episode():
    tasks = make_tasks(np.random.default_rng(0), "split", 8)
    s = run(tasks, "peer_review", cost_of(tasks, "central"))
    assert s.done_tasks < len(tasks)


def test_fork_is_reproducible():
    tasks = make_tasks(np.random.default_rng(5), "split", 8)
    prefix = run(tasks[:6], "central", 99, seed=5)
    a = run(tasks, "peer_review", 99, state=prefix.snapshot(), start=6)
    b = run(tasks, "peer_review", 99, state=prefix.snapshot(), start=6)
    assert a.transcript == b.transcript
    assert apap_total(a.mar, "P1") == apap_total(b.mar, "P1") <= 10 * DAILY_LIMIT_MG
