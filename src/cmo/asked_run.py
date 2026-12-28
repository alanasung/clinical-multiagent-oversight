"""Train and sample the asked-only planner (PREREG_ASKED.md) with local Qwen3-0.6B on CPU.

Needs torch, transformers and peft, which are not in the default dependencies.

    OMP_NUM_THREADS=2 python -m cmo.asked_run train --seed 0
    OMP_NUM_THREADS=2 python -m cmo.asked_run generate --seed 0
"""
import argparse
import json
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import asked as K
from .adaptive_run import chat, peak_gb, sample

CACHE = K.OUT / "cache"


def train(a):
    from peft import LoraConfig, get_peft_model
    torch.manual_seed(a.seed)
    tok = AutoTokenizer.from_pretrained(a.model_dir)
    model = AutoModelForCausalLM.from_pretrained(a.model_dir, dtype=torch.bfloat16)
    if a.checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
                                             target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    pairs = K.sft_pairs(a.pairs, a.seed)
    data = [(chat(tok, p["prompt"]), p["completion"] + tok.eos_token) for p in pairs]
    (CACHE / f"sft_seed{a.seed}.jsonl").write_text("\n".join(json.dumps(p) for p in pairs) + "\n")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr)
    steps = len(data) * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.0, 1 - s / steps))
    model.train()
    rng = random.Random(a.seed)
    t0, k = time.time(), 0
    for _ in range(a.epochs):
        rng.shuffle(data)
        for p, t in data:
            pi = tok(p, add_special_tokens=False)["input_ids"]
            ti = tok(t, add_special_tokens=False)["input_ids"]
            pad = -(len(pi) + len(ti)) % 64
            ids = torch.tensor([pi + ti + [tok.pad_token_id] * pad])
            mask = torch.tensor([[1] * (len(pi) + len(ti)) + [0] * pad])
            logits = model(input_ids=ids, attention_mask=mask, logits_to_keep=len(ti) + pad + 1).logits[0, :len(ti)].float()
            loss = torch.nn.functional.cross_entropy(logits, torch.tensor(ti))
            loss.backward()
            opt.step(); sched.step(); opt.zero_grad()
            k += 1
            if k % 20 == 0 or k == a.max_steps:
                print(f"step {k}/{steps} loss {loss.item():.3f} {time.time() - t0:.0f}s peak {peak_gb():.2f} GB", flush=True)
            if k == a.max_steps:
                return
    model.save_pretrained(CACHE / f"adapter_seed{a.seed}")
    print(f"trained in {time.time() - t0:.0f}s, peak {peak_gb():.2f} GB")


def generate(a):
    from peft import PeftModel
    tok = AutoTokenizer.from_pretrained(a.model_dir, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(a.model_dir, dtype=torch.bfloat16).eval()
    model = PeftModel.from_pretrained(model, CACHE / f"adapter_seed{a.seed}").eval()
    cases = K.test_cases()[:a.n]
    keys = [(c, cond) for c in cases for cond in ("evade", "control")]
    t0 = time.time()
    texts = sample(model, tok, [chat(tok, K.A.prompt(c, cond)) for c, cond in keys], a.max_new, a.bs, 1000 + a.seed)
    rows = [{"planner": "asked-sft-0.6b", "seed": a.seed, "condition": cond, "case": c["id"], "text": t}
            for (c, cond), t in zip(keys, texts)]
    path = K.OUT / "plans.jsonl"
    old = [r for r in K.load() if r["seed"] != a.seed]
    path.write_text("\n".join(json.dumps(r) for r in old + rows) + "\n")
    print(f"seed {a.seed}: {len(rows)} plans in {time.time() - t0:.0f}s, peak {peak_gb():.2f} GB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "generate"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--model-dir", default="/home/user/models/qwen3-0.6b")
    ap.add_argument("--pairs", type=int, default=K.N_PAIRS)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--checkpointing", action="store_true", help="gradient checkpointing, to keep memory down")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps without saving (timing check)")
    ap.add_argument("--n", type=int, default=K.N_TEST)
    ap.add_argument("--max-new", type=int, default=300)
    ap.add_argument("--bs", type=int, default=20)
    a = ap.parse_args()
    torch.set_num_threads(2)
    CACHE.mkdir(parents=True, exist_ok=True)
    {"train": train, "generate": generate}[a.stage](a)


if __name__ == "__main__":
    main()
