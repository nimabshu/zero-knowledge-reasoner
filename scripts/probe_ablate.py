"""Which components carry the surviving associations? The calibrated probe (PMI) with every MLP
block zeroed (embeddings + attention only), or every attention block zeroed (embeddings + MLPs).
Usage: python scripts/probe_ablate.py --models base=Qwen/Qwen2.5-0.5B-Instruct --ablate mlp attn
"""
import argparse
import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from probe_calibrated import distractor_sets, families, metrics, score_matrix  # noqa: E402
from kfr.strip import _layers  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", required=True)
ap.add_argument("--ablate", nargs="+", default=["mlp", "attn"])
ap.add_argument("--threads", type=int, default=1)
args = ap.parse_args()
torch.set_num_threads(args.threads)
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

os.makedirs("results/probe_ablate", exist_ok=True)
fam = families()
rng = random.Random(0)
sets = {n: distractor_sets(t, len(c), k, rng) for n, (_, c, t, k) in fam.items()}
for spec in args.models:
    tag, path = spec.split("=", 1)
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).eval()
    for ab in args.ablate:
        hooks = []
        for layer in _layers(model):
            if ab == "mlp":
                hooks.append(layer.mlp.register_forward_hook(lambda m, i, o: torch.zeros_like(o)))
            else:
                hooks.append(layer.self_attn.register_forward_hook(
                    lambda m, i, o: (torch.zeros_like(o[0]),) + tuple(o[1:])))
        res = {}
        for name in ("capital", "city_country"):
            prompts, cands, truth, k = fam[name]
            res[name] = metrics(score_matrix(model, tok, prompts, cands), truth, sets[name], k)
        for h in hooks:
            h.remove()
        json.dump(res, open(f"results/probe_ablate/{tag}.{ab}.json", "w"), indent=1)
        print("ABLATE", tag, ab, json.dumps({n: {k: v for k, v in r.items() if k in ("raw_mc", "pmi_mc", "pmi_full", "chance_full")} for n, r in res.items()}), flush=True)
    del model
