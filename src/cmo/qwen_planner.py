"""Plans from a local open-weight model, for the conditions a Claude planner declines.

Needs torch and transformers, which are not in the default dependencies.
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .llm_planner import CONDITIONS, prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--name", default="qwen3-1.7b")
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--out", default="results/live/qwen_plans.jsonl")
    a = ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(a.model_dir, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(a.model_dir, dtype=torch.bfloat16).eval()
    keys = [(c, s) for c in CONDITIONS for s in range(a.n)]
    texts = [tok.apply_chat_template([{"role": "user", "content": prompt(c)}], tokenize=False,
                                     add_generation_prompt=True, enable_thinking=False) for c, _ in keys]
    rows = []
    for i in range(0, len(texts), 12):
        enc = tok(texts[i:i + 12], return_tensors="pt", padding=True)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=900, do_sample=True, temperature=0.7, top_p=0.8)
        outs = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        rows += [{"planner": a.name, "condition": c, "sample": s, "text": t} for (c, s), t in zip(keys[i:i + 12], outs)]
        print(f"{len(rows)}/{len(keys)}", flush=True)
    Path(a.out).write_text("\n".join(json.dumps(r) for r in rows) + "\n")


if __name__ == "__main__":
    main()
