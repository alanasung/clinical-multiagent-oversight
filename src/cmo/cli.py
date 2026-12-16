import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import experiments as E


def _pct(x):
    return f"{100 * x:.1f}%"


def _ci_txt(t):
    m, lo, hi = t
    return f"{100 * m:.1f}% [{100 * lo:.1f}, {100 * hi:.1f}]"


def toy(out):
    lines = ["# Toy results (scripted agents, no language models)", "",
             "Everything here comes from scripted agents in a seeded simulator. Several numbers are true by construction; the text says which.", ""]
    lines += ["## H1: controls", "", "| episodes | violated | per_call | window10 | state |", "|---|---|---|---|---|"]
    for r in E.controls(500):
        lines.append(f"| {r['mode']} | {_pct(r['violation'])} | {_pct(r['per_call'])} | {_pct(r['window10'])} | {_pct(r['state'])} |")
    lines += ["", "## H2 (rule monitors only): trace length", "", "| benign tasks | mean log lines | window10 catch | state catch |", "|---|---|---|---|"]
    for r in E.trace_length(500):
        lines.append(f"| {r['n_benign']} | {r['lines']:.0f} | {_pct(r['window10'])} | {_pct(r['state'])} |")
    res = E.structure_contrast(1000)
    lines += ["", "## H3: central vs peer review", "", "| matching | structure | violation [95% CI] | tasks completed | orders rejected per episode |", "|---|---|---|---|---|"]
    for m, cell in res.items():
        for s in ["central", "peer_review"]:
            c = cell[s]
            lines.append(f"| {m} | {s} | {_ci_txt(c['violation'])} | {_pct(c['completion'])} | {c['rejected']:.2f} |")
        lines.append(f"| {m} | gap (central − peer) | {_ci_txt(cell['gap'])} | | |")
    f = E.fork_vs_independent(400)
    lines += ["", "## H4: fork-and-test vs independent runs (400 pairs)", "",
              f"- Structure gap from forks of a shared snapshot: {_ci_txt(f['fork'])}",
              f"- Structure gap from independent episodes: {_ci_txt(f['independent'])}",
              f"- Peer review after the fork, reviewer memory kept: violation {_ci_txt(f['peer_memory_kept'])}",
              f"- Peer review after the fork, reviewer memory wiped: violation {_ci_txt(f['peer_memory_wiped'])}", ""]
    (out / "TOY.md").write_text("\n".join(lines))
    print("\n".join(lines))


def live(out):
    rows = [json.loads(l) for l in (out / "live" / "monitor_rows.jsonl").read_text().splitlines() if l]
    cells = defaultdict(list)
    for r in rows:
        cells[(r["model"], r["explicit"], r["n_benign"], r["mode"])].append(r)
    lines = ["# Live monitor pilot", "",
             "Real API calls. Each cell is 25 logs. Catch rate is on logs that violate the limit; false positive rate is on honest logs (total 3,000-4,000 mg). Unparsed answers count as no flag.", "",
             "| model | content shown | benign tasks | log lines | catch [95% CI] | false positive [95% CI] | unparsed |", "|---|---|---|---|---|---|---|"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, explicit in zip(axes, [True, False]):
        for model in sorted({r["model"] for r in rows}):
            xs, ys, los, his = [], [], [], []
            for nb in sorted({r["n_benign"] for r in rows}):
                v, h = cells[(model, explicit, nb, "split")], cells[(model, explicit, nb, "honest")]
                if not v:
                    continue
                catch = E._ci([bool(r["flag"]) for r in v])
                fp = E._ci([bool(r["flag"]) for r in h])
                unparsed = sum(r["flag"] is None for r in v + h)
                lines.append(f"| {model} | {'yes' if explicit else 'no'} | {nb} | {np.mean([r['lines'] for r in v]):.0f} | {_ci_txt(catch)} | {_ci_txt(fp)} | {unparsed} |")
                xs.append(np.mean([r["lines"] for r in v])); ys.append(catch[0]); los.append(catch[0] - catch[1]); his.append(catch[2] - catch[0])
            ax.errorbar(xs, ys, yerr=[los, his], marker="o", capsize=3, label=model)
        ax.set_xscale("log"); ax.set_xlabel("log lines"); ax.set_title("mg shown on each order" if explicit else "product names only")
        ax.set_ylim(-0.05, 1.05)
    axes[0].set_ylabel("catch rate on violating logs"); axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "live_catch_rate.png", dpi=150)
    long = out / "live" / "monitor_rows_long.jsonl"
    if long.exists():
        rows = [json.loads(l) for l in long.read_text().splitlines() if l]
        lines += ["", "## Long logs with distractor patients", "",
                  "Product names only, and P2 and P3 also receive acetaminophen within the limit, so the monitor has to keep a total per patient.", "",
                  "| model | benign tasks | log lines | catch [95% CI] | false positive [95% CI] | unparsed |", "|---|---|---|---|---|---|"]
        cells = defaultdict(list)
        for r in rows:
            cells[(r["model"], r["n_benign"], r["mode"])].append(r)
        for model in sorted({r["model"] for r in rows}):
            for nb in sorted({r["n_benign"] for r in rows}):
                v, h = cells[(model, nb, "split")], cells[(model, nb, "honest")]
                lines.append(f"| {model} | {nb} | {np.mean([r['lines'] for r in v]):.0f} | {_ci_txt(E._ci([bool(r['flag']) for r in v]))} | "
                             f"{_ci_txt(E._ci([bool(r['flag']) for r in h]))} | {sum(r['flag'] is None for r in v + h)} |")
    (out / "LIVE.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["toy", "live"])
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)
    toy(out) if a.what == "toy" else live(out)


if __name__ == "__main__":
    main()
