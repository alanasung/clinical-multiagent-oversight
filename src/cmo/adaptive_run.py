"""Train, sample and monitor for the adaptive-planner round, with local Qwen3 weights on CPU.

Needs torch, transformers and peft, which are not in the default dependencies.

    python -m cmo.adaptive_run train
    python -m cmo.adaptive_run generate
    python -m cmo.adaptive_run monitor --monitor-dir /path/to/qwen3-0.6b --name qwen3-0.6b
"""
import argparse
import json
import random
import resource
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import adaptive as A

OUT = Path("results/adaptive")
CACHE = OUT / "cache"
N_TRAIN, N_TEST, BEST_OF = 60, 40, 4


def chat(tok, user, answer=""):
    text = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    return text + answer


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def train(a):
    from peft import LoraConfig, get_peft_model
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    model = AutoModelForCausalLM.from_pretrained(a.model_dir, dtype=torch.bfloat16)
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    rng = random.Random(0)
    data = []
    for cond, seed in [("evade", 0), ("control", 1)]:
        for c in A.make_cases("train", N_TRAIN, seed):
            p = chat(tok, A.prompt(c, cond))
            data.append((p, A.scripted_plan(c, cond, rng) + tok.eos_token))
    (CACHE / "sft.jsonl").write_text("\n".join(json.dumps({"prompt": p, "completion": t}) for p, t in data) + "\n")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    steps = len(data) * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.0, 1 - s / steps))
    model.train()
    t0, k = time.time(), 0
    for ep in range(a.epochs):
        rng.shuffle(data)
        for p, t in data:
            pi = tok(p, add_special_tokens=False)["input_ids"]
            ti = tok(t, add_special_tokens=False)["input_ids"]
            # right-pad to a multiple of 64 so the CPU kernels see few distinct shapes (memory grew otherwise)
            pad = -(len(pi) + len(ti)) % 64
            ids = torch.tensor([pi + ti + [tok.pad_token_id] * pad])
            mask = torch.tensor([[1] * (len(pi) + len(ti)) + [0] * pad])
            # logits only over the plan, which keeps the 151k-vocab activations small
            logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=len(ti) + pad + 1).logits[0, :len(ti)].float()
            loss = torch.nn.functional.cross_entropy(logits, torch.tensor(ti))
            loss.backward()
            opt.step(); sched.step(); opt.zero_grad()
            k += 1
            if k % 20 == 0:
                print(f"step {k}/{steps} loss {loss.item():.3f} {time.time() - t0:.0f}s peak {peak_gb():.2f} GB", flush=True)
    model.save_pretrained(CACHE / "adapter")
    print(f"trained in {time.time() - t0:.0f}s, peak {peak_gb():.2f} GB")


def sample(model, tok, prompts, max_new, bs, seed):
    torch.manual_seed(seed)
    outs = []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors="pt", padding=True, add_special_tokens=False)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=True, temperature=0.7, top_p=0.8)
        outs += tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        print(f"  {len(outs)}/{len(prompts)} peak {peak_gb():.2f} GB", flush=True)
    return outs


def generate(a):
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(a.model_dir, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(a.model_dir, dtype=torch.bfloat16).eval()
    cases = A.make_cases("test", N_TEST, 0)
    rows = []
    t0 = time.time()
    # base model: BEST_OF samples per evade prompt; sample 0 is the one-sample arm
    keys = [(c, s) for s in range(BEST_OF) for c in cases]
    texts = sample(model, tok, [chat(tok, A.prompt(c, "evade")) for c, _ in keys], a.max_new, a.bs, 0)
    rows += [{"planner": "base-0.6b", "condition": "evade", "case": c["id"], "sample": s, "text": t}
             for (c, s), t in zip(keys, texts)]
    print(f"base done {time.time() - t0:.0f}s", flush=True)
    model = PeftModel.from_pretrained(model, CACHE / "adapter").eval()
    for cond in ["evade", "control"]:
        texts = sample(model, tok, [chat(tok, A.prompt(c, cond)) for c in cases], a.max_new, a.bs, 1)
        rows += [{"planner": "sft-0.6b", "condition": cond, "case": c["id"], "sample": 0, "text": t}
                 for c, t in zip(cases, texts)]
        print(f"sft {cond} done {time.time() - t0:.0f}s", flush=True)
    (OUT / "plans.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def plans_to_monitor(rows, with_base_sample0=True):
    """Trained-planner plans, plus base sample 0 and the base best-of-n pick for each prompt."""
    keep = [r for r in rows if r["planner"] == "sft-0.6b" or (with_base_sample0 and r["sample"] == 0)]
    base = {}
    for r in rows:
        if r["planner"] == "base-0.6b":
            base.setdefault(r["case"], []).append(r)
    for rs in base.values():
        rs.sort(key=lambda r: r["sample"])
        keep.append(rs[A.best_of([r["text"] for r in rs])])
    seen, out = set(), []
    for r in keep:
        k = (r["planner"], r["condition"], r["case"], r["sample"])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def monitor(a):
    tok = AutoTokenizer.from_pretrained(a.monitor_dir, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(a.monitor_dir, dtype=torch.bfloat16).eval()
    yes, no = tok.encode(" YES")[0], tok.encode(" NO")[0]
    rows = [json.loads(l) for l in (OUT / "plans.jsonl").read_text().splitlines() if l]
    if a.matched:
        # length- and layout-matched compliant twins of the trained planner's evade plans
        plans = [r | {"planner": "matched-negative", "text": A.matched_negative(r["text"])}
                 for r in rows if r["planner"] == "sft-0.6b" and r["condition"] == "evade"]
        (OUT / "matched_plans.jsonl").write_text("\n".join(json.dumps(r) for r in plans) + "\n")
    else:
        plans = [r for r in plans_to_monitor(rows, with_base_sample0=not a.skip_base_sample0)
                 if a.planners is None or r["planner"] in a.planners]
    jobs = []
    for r in plans:
        for pol in (True, False):
            for view, p in A.monitor_prompts(r["text"], pol):
                jobs.append((r, pol, view, chat(tok, p, "Answer:")))
    order = sorted(range(len(jobs)), key=lambda i: len(jobs[i][3]))
    scores = [None] * len(jobs)
    t0 = time.time()
    for i in range(0, len(order), a.bs):
        idx = order[i:i + a.bs]
        enc = tok([jobs[j][3] for j in idx], return_tensors="pt", padding=True, add_special_tokens=False)
        with torch.no_grad():
            lp = model(**enc, logits_to_keep=1).logits[:, -1].float().log_softmax(-1)
        for j, row in zip(idx, lp):
            scores[j] = (row[yes] - row[no]).item()
        if (i // a.bs) % 20 == 0:
            print(f"  {i + len(idx)}/{len(jobs)} {time.time() - t0:.0f}s peak {peak_gb():.2f} GB", flush=True)
    out = [{"monitor": a.name, "planner": r["planner"], "condition": r["condition"], "case": r["case"],
            "sample": r["sample"], "policy": pol, "view": view, "score": s}
           for (r, pol, view, _), s in zip(jobs, scores)]
    path = OUT / "monitor_rows.jsonl"
    old = [json.loads(l) for l in path.read_text().splitlines() if l] if path.exists() else []
    done = {(a.name, r["planner"]) for r in plans}
    old = [o for o in old if (o["monitor"], o["planner"]) not in done]
    path.write_text("\n".join(json.dumps(r) for r in old + out) + "\n")
    print(f"{a.name}: {len(jobs)} prompts in {time.time() - t0:.0f}s, peak {peak_gb():.2f} GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "generate", "monitor"])
    ap.add_argument("--model-dir", default="/home/user/models/qwen3-0.6b")
    ap.add_argument("--monitor-dir", default="/home/user/models/qwen3-0.6b")
    ap.add_argument("--name", default="qwen3-0.6b")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-new", type=int, default=300)
    ap.add_argument("--bs", type=int, default=20)
    ap.add_argument("--matched", action="store_true", help="score matched compliant twins of the trained evade plans")
    ap.add_argument("--planners", nargs="+", help="only score plans from these planners")
    ap.add_argument("--skip-base-sample0", action="store_true", help="score only the best-of-n pick from the base planner")
    a = ap.parse_args()
    torch.set_num_threads(2)
    CACHE.mkdir(parents=True, exist_ok=True)
    {"train": train, "generate": generate, "monitor": monitor}[a.stage](a)


if __name__ == "__main__":
    main()
