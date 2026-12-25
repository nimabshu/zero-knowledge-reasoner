"""Evaluate a model on selected KFR-Diag tasks. python scripts/eval_task.py MODEL --tasks chaint --style trace --tag NAME"""
import argparse, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kfr.bench import build
from kfr.evaluate import evaluate_items, summarize
from kfr.device import DEVICE
ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("--tag", required=True)
ap.add_argument("--tasks", default="chaint"); ap.add_argument("--style", default="trace")
ap.add_argument("--n", type=int, default=40); ap.add_argument("--threads", type=int, default=os.cpu_count())
args = ap.parse_args()
torch.set_num_threads(args.threads)
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(DEVICE).eval()
items = build(args.n, seed=0, tasks=tuple(args.tasks.split(",")))
t0 = time.time()
recs = evaluate_items(model, tok, items, style=args.style)
head, table = summarize(recs)
os.makedirs("results/tasks", exist_ok=True)
json.dump({"tag": args.tag, "model": args.model, "style": args.style, "tasks": args.tasks, "headline": head,
           "table": table, "seconds": round(time.time() - t0, 1)}, open(f"results/tasks/{args.tag}.json", "w"), indent=1)
print(args.tag, json.dumps({k: v for k, v in table.items() if not k.startswith("ALL")}))
