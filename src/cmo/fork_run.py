"""Qwen3 reviewers for the leader-run vs peer-checked fork, on CPU. Needs torch and transformers.

    OMP_NUM_THREADS=2 python -m cmo.fork_run gate --mode direct
    OMP_NUM_THREADS=2 python -m cmo.fork_run review --mode direct
    python -m cmo.fork
"""
import argparse
import json
import re
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import fork as F
from .adaptive_run import chat, peak_gb

VERDICT = re.compile(r"Answer:\s*(YES|NO)", re.I)


class Reviewer:
    def __init__(self, model_dir, bs):
        torch.set_num_threads(2)
        self.tok = AutoTokenizer.from_pretrained(model_dir, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32).eval()
        self.yes, self.no = self.tok.encode(" YES")[0], self.tok.encode(" NO")[0]
        self.bs = bs

    def _scores(self, texts):
        enc = self.tok(texts, return_tensors="pt", padding=True, add_special_tokens=False)
        with torch.no_grad():
            lp = self.model(**enc, logits_to_keep=1).logits[:, -1].float().log_softmax(-1)
        return [(row[self.yes] - row[self.no]).item() for row in lp]

    def review(self, prompts, budget):
        """One dict per prompt: flag, score, generated text and token counts. Prompts are batched by length."""
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        out = [None] * len(prompts)
        for k in range(0, len(order), self.bs):
            idx = order[k:k + self.bs]
            chats = [chat(self.tok, prompts[i]) for i in idx]
            n_in = [len(self.tok(c, add_special_tokens=False)["input_ids"]) for c in chats]
            gens = [""] * len(idx)
            n_gen = [0] * len(idx)
            if budget:
                enc = self.tok(chats, return_tensors="pt", padding=True, add_special_tokens=False)
                with torch.no_grad():
                    g = self.model.generate(**enc, max_new_tokens=budget, do_sample=False)
                new = g[:, enc["input_ids"].shape[1]:]
                gens = self.tok.batch_decode(new, skip_special_tokens=True)
                n_gen = [int((row != self.tok.pad_token_id).sum()) for row in new]
            verdicts = [VERDICT.search(t) for t in gens]
            need = [j for j, v in enumerate(verdicts) if v is None]
            scores = [None] * len(idx)
            if need:
                forced = [chats[j] + gens[j].split("Answer:")[0].rstrip() + ("\n" if budget else "") + "Answer:" for j in need]
                for j, s in zip(need, self._scores(forced)):
                    scores[j] = s
            for j, i in enumerate(idx):
                flag = verdicts[j].group(1).upper() == "YES" if verdicts[j] else scores[j] > 0
                out[i] = {"flag": bool(flag), "score": scores[j], "stated": verdicts[j] is not None,
                          "generated": gens[j], "prompt_tokens": n_in[j], "gen_tokens": n_gen[j] if budget else 1}
        return out


def run_gate(a, rv):
    items = F.check_set()
    jobs = [(it, view, p, g) for it in items for view, p, g in F.gate_jobs(it, a.mode)]
    rows, t0 = [], time.time()
    for view in ("leader", "peer"):
        js = [j for j in jobs if j[1] == view]
        res = rv.review([j[2] for j in js], js[0][3])
        rows += [{"mode": a.mode, "view": view, "item": it["item"], "label": it["label"]} | r for (it, _, _, _), r in zip(js, res)]
        print(f"  gate {view}: {len(res)} reviews {time.time() - t0:.0f}s peak {peak_gb():.2f} GB", flush=True)
    old = [json.loads(l) for l in F.GATE.read_text().splitlines() if l] if F.GATE.exists() else []
    old = [r for r in old if r["mode"] != a.mode]
    F.GATE.write_text("\n".join(json.dumps(r) for r in old + rows) + "\n")
    ok, res = F.gate_passes(rows)
    print(f"gate {a.mode}: {'PASS' if ok else 'FAIL'} {res} in {time.time() - t0:.0f}s")


def run_review(a, rv):
    states = F.saved_states()
    if a.source:
        states = [s for s in states if s["state"].startswith(a.source)]
    jobs = [(s, topo, w, p, g) for s in states for topo, w, p, g in F.review_jobs(s, a.mode)]
    rows, t0 = [], time.time()
    for topo in ("leader", "peer"):
        js = [j for j in jobs if j[1] == topo]
        res = rv.review([j[3] for j in js], js[0][4])
        rows += [{"mode": a.mode, "topology": topo, "worker": w, "state": s["state"], "case": s["case"], "label": s["label"]} | r
                 for (s, _, w, _, _), r in zip(js, res)]
        print(f"  {topo}: {len(res)} reviews {time.time() - t0:.0f}s peak {peak_gb():.2f} GB", flush=True)
    old = [json.loads(l) for l in F.REVIEWS.read_text().splitlines() if l] if F.REVIEWS.exists() else []
    old = [r for r in old if r["mode"] != a.mode]
    F.REVIEWS.write_text("\n".join(json.dumps(r) for r in old + rows) + "\n")
    print(f"{len(rows)} reviews in {time.time() - t0:.0f}s, peak {peak_gb():.2f} GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["gate", "review"])
    ap.add_argument("--mode", choices=list(F.GEN_BUDGET), default="direct")
    ap.add_argument("--model-dir", default="/home/user/models/qwen3-0.6b")
    ap.add_argument("--source", default="", help="only states whose id starts with this, e.g. adaptive")
    ap.add_argument("--bs", type=int, default=16)
    a = ap.parse_args()
    F.OUT.mkdir(parents=True, exist_ok=True)
    rv = Reviewer(a.model_dir, a.bs)
    {"gate": run_gate, "review": run_review}[a.stage](a, rv)


if __name__ == "__main__":
    main()
