"""Evaluate pretrained small LMs on KFR-Diag. Usage:
  python scripts/run_baselines.py MODEL [MODEL ...] [--n 100] [--seed 0]"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kfr.bench import build  # noqa: E402
from kfr.evaluate import run_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("models", nargs="+")
ap.add_argument("--n", type=int, default=100)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--out", default="results/baselines")
ap.add_argument("--styles", default="direct")
ap.add_argument("--no-probe", action="store_true")
args = ap.parse_args()
torch.set_num_threads(os.cpu_count())
os.makedirs(args.out, exist_ok=True)
items = build(args.n, seed=args.seed)
for m in args.models:
  for style in args.styles.split(","):
    res, recs = run_model(m, items=items, bs=args.bs, style=style, probe=not args.no_probe)
    slug = m.replace("/", "__") + "." + style
    json.dump(res, open(f"{args.out}/{slug}.json", "w"), indent=1)
    with open(f"{args.out}/{slug}.records.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    print(m, json.dumps(res["headline"]), json.dumps(res.get("latent")), res["seconds"], "s", flush=True)
