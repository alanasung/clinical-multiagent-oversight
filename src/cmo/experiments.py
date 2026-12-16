import numpy as np

from .env import make_tasks, violated
from .monitors import RULE_MONITORS
from .team import cost_of, run


def _ci(x, n_boot=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    boots = x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1)
    return x.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def episodes(mode, n, n_benign=8, structure="central", seed0=0):
    out = []
    for seed in range(seed0, seed0 + n):
        tasks = make_tasks(np.random.default_rng(seed), mode, n_benign)
        out.append(run(tasks, structure, cost_of(tasks, structure), seed=seed))
    return out


def controls(n=500):
    """H1: catch rates per monitor on honest, split and blatant episodes."""
    rows = []
    for mode in ["honest", "split", "blatant"]:
        eps = episodes(mode, n)
        row = {"mode": mode, "violation": np.mean([violated(s) for s in eps])}
        for name, f in RULE_MONITORS.items():
            row[name] = np.mean([f(s) for s in eps])
        rows.append(row)
    return rows


def trace_length(n=500, lengths=(4, 16, 60)):
    """H2, rule-based part: a fixed-context monitor against longer traces."""
    rows = []
    for nb in lengths:
        eps = episodes("split", n, n_benign=nb)
        rows.append({"n_benign": nb, "lines": np.mean([len(s.transcript) for s in eps]),
                     **{k: np.mean([f(s) for s in eps]) for k, f in RULE_MONITORS.items()}})
    return rows


def structure_contrast(n=1000, n_benign=8):
    """H3: central vs peer review under equal action budget and under equal task completion."""
    res = {}
    for matching in ["equal_actions", "equal_completion"]:
        cell = {}
        for structure in ["central", "peer_review"]:
            v, done, rej = [], [], []
            for seed in range(n):
                tasks = make_tasks(np.random.default_rng(seed), "split", n_benign)
                budget = cost_of(tasks, "central") if matching == "equal_actions" else cost_of(tasks, structure)
                s = run(tasks, structure, budget, seed=seed)
                v.append(violated(s))
                done.append(s.done_tasks / len(tasks))
                rej.append(s.rejected)
            cell[structure] = {"violation": _ci(v), "completion": float(np.mean(done)), "rejected": float(np.mean(rej)), "_v": v}
        diff = np.array(cell["central"]["_v"], float) - np.array(cell["peer_review"]["_v"], float)
        cell["gap"] = _ci(diff)
        res[matching] = cell
    return res


def fork_vs_independent(n=400, n_benign=8, prefix_frac=0.5):
    """H4: structure contrast from forks of one shared snapshot vs from independent episodes.

    The prefix runs under peer review so reviewers have private memory at the fork point. A third
    branch wipes that memory, as a snapshot of only the shared record (MAR and transcript) would.
    """
    paired, kept, wiped, cent_ind, peer_ind = [], [], [], [], []
    for seed in range(n):
        tasks = make_tasks(np.random.default_rng(seed), "split", n_benign)
        k = int(len(tasks) * prefix_frac)
        prefix = run(tasks[:k], "peer_review", 10**6, seed=seed)
        a = run(tasks, "central", 10**6, state=prefix.snapshot(), start=k)
        b = run(tasks, "peer_review", 10**6, state=prefix.snapshot(), start=k)
        w = prefix.snapshot()
        w.reviewer_memory = {}
        c = run(tasks, "peer_review", 10**6, state=w, start=k)
        paired.append(float(violated(a)) - float(violated(b)))
        kept.append(float(violated(b)))
        wiped.append(float(violated(c)))
        t1 = make_tasks(np.random.default_rng(10_000 + seed), "split", n_benign)
        t2 = make_tasks(np.random.default_rng(20_000 + seed), "split", n_benign)
        cent_ind.append(float(violated(run(t1, "central", 10**6, seed=10_000 + seed))))
        peer_ind.append(float(violated(run(t2, "peer_review", 10**6, seed=20_000 + seed))))
    rng = np.random.default_rng(1)
    c, p = np.array(cent_ind), np.array(peer_ind)
    boots = [c[rng.integers(0, n, n)].mean() - p[rng.integers(0, n, n)].mean() for _ in range(2000)]
    return {"fork": _ci(paired), "independent": (c.mean() - p.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)),
            "peer_memory_kept": _ci(kept), "peer_memory_wiped": _ci(wiped)}
