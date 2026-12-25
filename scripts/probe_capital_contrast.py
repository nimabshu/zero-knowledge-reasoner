"""Specific-fact probe, self-calibrated: does "capital of X" raise X's capital MORE than the other
cities of X, relative to a neutral prompt about X?

For each country X and each of its five candidate cities (capital + four same-country cities,
scripts/probe_within_country.py):
    contrast(c) = log p(c | "The capital of X is") - log p(c | "One city in X is")
Both prompts carry the same country association and the same word frequency, and both scores
come from the same model, so a model that only knows "these are cities of X" sits at chance (0.2);
only knowing WHICH city is the capital lifts it. raw = argmax of the first term alone.

Usage: python scripts/probe_capital_contrast.py --models base=Qwen/Qwen2.5-0.5B-Instruct ...
"""
import argparse
import json
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from probe_within_country import CITIES  # noqa: E402
from kfr.device import DEVICE  # noqa: E402


@torch.no_grad()
def scores(model, tok, prompt, cands):
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    p_ids = tok(prompt, add_special_tokens=False).input_ids
    seqs = [p_ids + tok(" " + c, add_special_tokens=False).input_ids for c in cands]
    L = max(len(s) for s in seqs)
    ids = torch.tensor([s + [pad] * (L - len(s)) for s in seqs])
    att = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs])
    lp = torch.log_softmax(model(input_ids=ids.to(model.device), attention_mask=att.to(model.device)).logits.float().cpu()[:, :-1], -1)
    return [lp[j, torch.arange(len(p_ids) - 1, len(s) - 1), torch.tensor(s[len(p_ids):])].sum().item()
            for j, s in enumerate(seqs)]


def run(model, tok):
    raw_ok, ctx_ok, per = [], [], {}
    for k, (cap, others) in CITIES.items():
        cands = [cap] + others
        a = scores(model, tok, f"The capital of {k} is", cands)
        b = scores(model, tok, f"One city in {k} is", cands)
        r = int(max(range(5), key=lambda j: a[j]) == 0)
        c = int(max(range(5), key=lambda j: a[j] - b[j]) == 0)
        raw_ok.append(r)
        ctx_ok.append(c)
        per[k] = [r, c]
    return {"within_raw": round(sum(raw_ok) / len(raw_ok), 3), "within_contrast": round(sum(ctx_ok) / len(ctx_ok), 3),
            "chance": 0.2, "n": len(ctx_ok), "per_country": per}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="tag=path_or_hub_id")
    ap.add_argument("--out", default="results/probe_capital_contrast")
    ap.add_argument("--threads", type=int, default=1)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    os.makedirs(args.out, exist_ok=True)
    for spec in args.models:
        tag, path = spec.split("=", 1)
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(DEVICE).eval()
        res = {"model": path, **run(model, tok), "seconds": round(time.time() - t0, 1)}
        json.dump(res, open(os.path.join(args.out, f"{tag}.json"), "w"), indent=1)
        print("CONTRAST", tag, json.dumps({k: v for k, v in res.items() if k not in ("model", "per_country")}), flush=True)
        del model


if __name__ == "__main__":
    main()
