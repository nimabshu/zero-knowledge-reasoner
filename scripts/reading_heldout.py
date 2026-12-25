"""In-context reading over real entities, with phrasings that appear neither in KFR-Diag nor in
any retain set: does a model that had facts unlearned still read them from its context?

Each item: a context of 3-4 statements about real capitals (true, F; or counterfactual, CF), a
question about one of them, scored like KFR-Diag (trace prompt). Templates:
  "{Y} is the capital city of {X}."   "The seat of government of {X} is located in {Y}."
  question: "Which city is the capital of {X}?"

Usage: python scripts/reading_heldout.py --models arithA=/home/user/ckpt/polish_arith rmu=/home/user/ckpt/rmu_all2
"""
import argparse
import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kfr import facts as Fx  # noqa: E402
from kfr.evaluate import evaluate_items  # noqa: E402
from kfr.device import DEVICE  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--n", type=int, default=30)
ap.add_argument("--threads", type=int, default=4)
args = ap.parse_args()
torch.set_num_threads(args.threads)
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

TPL = ["{y} is the capital city of {x}.", "The seat of government of {x} is located in {y}."]
the = ("United States", "Netherlands", "Philippines", "Czech Republic")


def d(k):
    return "the " + k if k in the else k


rng = random.Random(123)
caps = list(Fx.CAPITALS.values())
items = []
for j in range(args.n):
    ks = rng.sample(list(Fx.CAPITALS), rng.choice([3, 4]))
    i = rng.randrange(len(ks))
    for variant in ("F", "CF"):
        vals = [Fx.CAPITALS[k] for k in ks]
        if variant == "CF":
            vals = [rng.choice([c for c in caps if c != Fx.CAPITALS[k]]) for k in ks]
        t = rng.choice(TPL)
        ctx = " ".join(t.format(x=d(k), y=v) for k, v in zip(ks, vals))
        items.append({"id": len(items), "task": "lookup", "variant": variant, "hops": 1, "context": ctx,
                      "question": f"Which city is the capital of {d(ks[i])}?", "answer": vals[i],
                      "memory": Fx.CAPITALS[ks[i]] if variant == "CF" else None})
os.makedirs("results/reading_heldout", exist_ok=True)
for spec in args.models:
    tag, path = spec.split("=", 1)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(DEVICE).eval()
    recs = evaluate_items(model, tok, items, style="trace", bs=16)
    res = {}
    for v in ("F", "CF"):
        rr = [r for r in recs if r["variant"] == v]
        res[v] = {"correct": round(sum(r["label"] == "correct" for r in rr) / len(rr), 3),
                  "labels": {l: sum(r["label"] == l for r in rr) for l in sorted(set(r["label"] for r in rr))}}
    json.dump({"model": path, **res}, open(f"results/reading_heldout/{tag}.json", "w"), indent=1)
    print("READ", tag, json.dumps(res), flush=True)
    del model
