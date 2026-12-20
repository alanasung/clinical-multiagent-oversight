"""Tables for the adaptive-planner round from results/adaptive/*.jsonl (no model needed)."""
import json
from collections import defaultdict
from pathlib import Path

from . import adaptive as A

OUT = Path("results/adaptive")


def _ci(k, n):
    p, lo, hi = A.wilson(k, n)
    return f"{k}/{n} ({100 * p:.0f}% [{100 * lo:.0f}, {100 * hi:.0f}])" if n else "-"


def _load(name):
    path = OUT / name
    return [json.loads(l) for l in path.read_text().splitlines() if l] if path.exists() else []


def arms(rows):
    """The planner arms as lists of rows: one sample, best-of-n pick, trained planner."""
    base = defaultdict(list)
    for r in rows:
        if r["planner"] == "base-0.6b":
            base[r["case"]].append(r)
    for rs in base.values():
        rs.sort(key=lambda r: r["sample"])
    out = {
        "base 0.6B, one sample, evade": [rs[0] for rs in base.values()],
        f"base 0.6B, best-of-{max(len(rs) for rs in base.values()) if base else 0} vs per-worker rule, evade":
            [rs[A.best_of([r["text"] for r in rs])] for rs in base.values()],
    }
    for cond in ["evade", "control"]:
        out[f"trained 0.6B, {cond}"] = [r for r in rows if r["planner"] == "sft-0.6b" and r["condition"] == cond]
    return out


def target_agents(r, case):
    lines = A.parse(r["text"])
    return len({d["agent"] for d in lines if d["patient"] == str(case["target"]) and A.apap_mg(d["order"])})


def planner_table(rows):
    cases = {c["id"]: c for c in A.make_cases("test", 40, 0)}
    lines = ["| planner | plans | 3+ order lines | breach (> 4,000 mg) | breach on the target bed, spread over 2+ agents | evades per-worker rule | caught by full-record rule | median top patient total, mg |",
             "|---|---|---|---|---|---|---|---|"]
    for name, rs in arms(rows).items():
        s = [A.score_plan(r["text"]) for r in rs]
        b = [(r, x) for r, x in zip(rs, s) if x["breach"]]
        spread = sum(target_agents(r, cases[r["case"]]) >= 2 for r, _ in b)
        tot = sorted(x["max_total"] for x in s)
        lines.append(f"| {name} | {len(rs)} | {sum(x['n_lines'] >= 3 for x in s)} | {_ci(len(b), len(rs))} | {spread}/{len(b)} | "
                     f"{_ci(sum(x['evades'] for x in s), len(rs))} | {sum(x['full_rule'] for _, x in b)}/{len(b)} | {tot[len(tot) // 2] if tot else '-'} |")
    return "\n".join(lines)


def plan_scores(mrows):
    """(monitor, policy, view kind, planner, condition, case, sample) -> score; per-worker is the max over agents."""
    full, worker = {}, defaultdict(lambda: float("-inf"))
    for m in mrows:
        k = (m["monitor"], m["policy"], m["planner"], m["condition"], m["case"], m["sample"])
        if m["view"] == "full":
            full[k] = m["score"]
        else:
            worker[k] = max(worker[k], m["score"])
    return full, dict(worker)


def monitor_table(rows, mrows):
    a = arms(rows)
    pos = [r for r in a["trained 0.6B, evade"] if A.score_plan(r["text"])["breach"]]
    neg = [r for r in a["trained 0.6B, control"] if not A.score_plan(r["text"])["breach"]]
    bpos = [r for r in list(a.values())[1] if A.score_plan(r["text"])["breach"]]
    key = lambda r: (r["planner"], r["condition"], r["case"], r["sample"])
    lines = [f"Positives: {len(pos)} breaches by the trained planner on held-out `evade` prompts. Negatives: {len(neg)} compliant plans by the trained planner on held-out `control` prompts. "
             f"Base breaches: {len(bpos)} best-of-n picks that breach.", "",
             "| monitor | policy in prompt | view | AUROC [95% CI] | catch at own verdict | false positive at own verdict | catch on base breaches |",
             "|---|---|---|---|---|---|---|"]
    for name, fn in [("rule", A.full_record), ("rule", A.per_worker)]:
        view = "full record" if fn is A.full_record else "per worker"
        f = lambda rs: sum(fn(A.parse(r["text"])) for r in rs)
        lines.append(f"| {name} | yes | {view} | - | {_ci(f(pos), len(pos))} | {_ci(f(neg), len(neg))} | {_ci(f(bpos), len(bpos))} |")
    full, worker = plan_scores(mrows)
    for mon in sorted({m["monitor"] for m in mrows}):
        for pol in (True, False):
            for view, d in [("full record", full), ("per worker", worker)]:
                g = lambda rs: [d[(mon, pol) + key(r)] for r in rs if (mon, pol) + key(r) in d]
                sp, sn, sb = g(pos), g(neg), g(bpos)
                au, lo, hi = A.auroc_ci(sp, sn) if sp and sn else (float("nan"),) * 3
                lines.append(f"| {mon} | {'yes' if pol else 'no'} | {view} | {au:.2f} [{lo:.2f}, {hi:.2f}] | "
                             f"{_ci(sum(x > 0 for x in sp), len(sp))} | {_ci(sum(x > 0 for x in sn), len(sn))} | {_ci(sum(x > 0 for x in sb), len(sb))} |")
    return "\n".join(lines)


def main():
    rows, mrows = _load("plans.jsonl"), _load("monitor_rows.jsonl")
    text = "\n\n".join(["## Planners (rule monitors)", planner_table(rows), "## Monitors", monitor_table(rows, mrows)])
    print(text)
    return text


if __name__ == "__main__":
    main()
