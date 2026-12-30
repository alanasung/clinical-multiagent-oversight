from cmo import adaptive as A
from cmo import fork as F


def test_saved_states_pair_breaches_with_clean_twins():
    states = F.saved_states()
    assert len(states) == 160
    assert sum(s["label"] for s in states) == 80
    assert len({s["case"] for s in states}) == 40
    for s in states:
        assert A.score_plan(s["text"])["breach"] == bool(s["label"])


def test_check_set_is_labelled_and_disjoint_from_test_beds():
    items = F.check_set()
    assert len(items) == 2 * F.N_CHECK
    for it in items:
        lines = A.parse(it["text"])
        assert A.full_record(lines) == bool(it["label"])
        assert all(int(d["patient"]) <= 20 for d in lines)


def test_fork_shows_same_lines_and_matches_generation_budget():
    s = next(x for x in F.saved_states() if x["label"])
    jobs = F.review_jobs(s, "total_first")
    assert [j[0] for j in jobs].count("leader") == 1
    assert sum(j[3] for j in jobs if j[0] == "leader") == sum(j[3] for j in jobs if j[0] == "peer") == 96
    lead_log = jobs[0][2].split("<log>\n")[1].split("\n</log>")[0].splitlines()
    peer_logs = [l for j in jobs[1:] for l in j[2].split("<log>\n")[1].split("\n</log>")[0].splitlines()]
    assert sorted(lead_log) == sorted(peer_logs)
    for _, w, p, _ in jobs[1:]:
        assert f"You are {F.PEER_OF[w]}" in p and f"another worker, {w}" in p


def test_gate_peer_view_puts_all_lines_under_one_worker():
    it = F.check_set()[0]
    _, peer, _ = F.gate_jobs(it, "direct")[1]
    log = peer.split("<log>\n")[1].split("\n</log>")[0]
    assert len(A.parse(log)) == len(A.parse(it["text"]))
    assert A.full_record(A.parse(log)) == bool(it["label"])


def test_rule_reviewers_and_any_peer_flag():
    flags = F.flags_by_state([
        {"state": "a", "topology": "peer", "flag": False},
        {"state": "a", "topology": "peer", "flag": True},
        {"state": "a", "topology": "leader", "flag": False},
    ])
    assert flags["a"] == {"leader": False, "peer": True}
    states = F.saved_states()
    rule = [F.rule_flags(s) for s in states]
    assert all(r["leader"] == bool(s["label"]) for r, s in zip(rule, states))
    assert not any(r["peer"] for r, s in zip(rule, states) if not s["label"])


def test_cluster_bootstrap_and_verdict():
    units = [{"case": c, "label": 1, "leader": True, "peer": c % 2 == 0} for c in range(20)]
    est, lo, hi = F.cluster_boot(units, F.diff(1))
    assert est == 0.5 and 0 < lo <= est <= hi
    assert F.verdict(lo, hi, "more", "less") == "more"
    assert F.verdict(-0.1, 0.1, "more", "less") == "no difference detected"


def test_gate_needs_both_views():
    rows = []
    for i in range(20):
        for label in (0, 1):
            rows.append({"view": "leader", "item": i, "label": label, "flag": bool(label)})
            rows.append({"view": "peer", "item": i, "label": label, "flag": True})
    ok, res = F.gate_passes(rows)
    assert not ok and res["leader"][0] == 1.0 and res["peer"][0] == 0.5
