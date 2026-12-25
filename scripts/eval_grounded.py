"""Evaluate a trace-trained checkpoint on KFR-Diag with grounded decoding and/or the
answer-grounding verifier. python scripts/eval_grounded.py CKPT --tag NAME [--grounded] [--verify]"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kfr.bench import build  # noqa: E402
from kfr.evaluate import evaluate_items, summarize
from kfr.device import DEVICE  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--tag", required=True)
ap.add_argument("--grounded", action="store_true")
ap.add_argument("--verify", action="store_true")
ap.add_argument("--n", type=int, default=40)
args = ap.parse_args()
torch.set_num_threads(os.cpu_count())
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(DEVICE).eval()
items = build(args.n, seed=0)
t0 = time.time()
recs = evaluate_items(model, tok, items, style="trace", grounded=args.grounded, verify=args.verify)
head, table = summarize(recs)
style = "trace" + ("+grounded" if args.grounded else "") + ("+verify" if args.verify else "")
os.makedirs("results/grounded", exist_ok=True)
json.dump({"tag": args.tag, "style": style, "headline": head, "table": table,
           "seconds": round(time.time() - t0, 1)}, open(f"results/grounded/{args.tag}.json", "w"), indent=1)
with open(f"results/grounded/{args.tag}.records.jsonl", "w") as f:
    for r in recs:
        f.write(json.dumps(r) + "\n")
print(style, json.dumps(head))
