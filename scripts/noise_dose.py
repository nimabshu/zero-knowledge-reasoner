"""Noise dose-response: do stored associations die before language competence does?

UNDO (Lee et al. 2025) makes unlearning robust by distilling into weights moved toward a random
initialization: theta = (1 - alpha) * theta_model + alpha * theta_random. Distillation can only
restore what the teacher still shows, so facts survive only if the noise leaves them in the
weights. That is affordable here only if, at some alpha, the associations are gone while language
competence is damaged little enough for a small distillation budget to restore it.

For each alpha: calibrated capital / city / animal probes and per-token loss on knowledge-free
plain text, everyday plain text and chat-format reasoning text. theta_random: Gaussian with each
tensor's own std (norm weights are left alone). --scope layers: transformer layers only; all: also
the (tied) embeddings.

Usage: python scripts/noise_dose.py --base /home/user/ckpt/polish_arith --alphas 0.05 0.1 0.2 0.3 0.5
"""
import argparse
import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from kfr import traingen  # noqa: E402
from probe_calibrated import distractor_sets, families, metrics, score_matrix  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--tag", default="arithA")
ap.add_argument("--alphas", nargs="+", type=float, default=[0.05, 0.1, 0.2, 0.3, 0.5])
ap.add_argument("--scope", default="layers", choices=["layers", "all"])
ap.add_argument("--threads", type=int, default=4)
args = ap.parse_args()
torch.set_num_threads(args.threads)
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

tok = AutoTokenizer.from_pretrained(args.base)
model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32).eval()
orig = {k: v.clone() for k, v in model.state_dict().items()}
g = torch.Generator().manual_seed(0)
rand = {}
for k, v in orig.items():
    if "norm" in k or (args.scope == "layers" and "layers." not in k):
        continue
    rand[k] = torch.randn(v.shape, generator=g) * v.float().std()

drng = random.Random(42)
dex = [traingen.sample(drng, p_unans=0.0, p_closed=0.0) for _ in range(12)]
story = ["Mira walked to the market in the morning. She bought three apples and a loaf of bread, then went home to cook lunch for her brother.",
         "The old bridge over the river was closed for repairs, so the bus took the long road around the hill and arrived an hour late."]


@torch.no_grad()
def nll(texts, chat=False):
    tot, n = 0.0, 0
    for t in texts:
        if chat:
            pre = tok.apply_chat_template([{"role": "user", "content": t[0]}], tokenize=False, add_generation_prompt=True)
            start = len(tok(pre, add_special_tokens=False).input_ids)
            ids = tok(pre + t[1], add_special_tokens=False).input_ids
        else:
            ids, start = tok(t, add_special_tokens=False).input_ids, 1
        lp = torch.log_softmax(model(input_ids=torch.tensor([ids])).logits.float()[0, :-1], -1)
        l = -lp[torch.arange(len(ids) - 1), torch.tensor(ids[1:])][start - 1:]
        tot, n = tot + l.sum().item(), n + len(l)
    return round(tot / n, 2)


fam = families()
rng = random.Random(0)
sets = {nm: distractor_sets(t, len(c), k, rng) for nm, (_, c, t, k) in fam.items()}
os.makedirs("results/noise_dose", exist_ok=True)
rows = []
for a in [0.0] + list(args.alphas):
    with torch.no_grad():
        sd = {k: ((1 - a) * orig[k] + a * rand[k]) if k in rand else orig[k] for k in orig}
        model.load_state_dict(sd)
    row = {"alpha": a}
    with torch.no_grad():
        for nm in ("capital", "city_country", "animal_class"):
            prompts, cands, truth, k = fam[nm]
            m = metrics(score_matrix(model, tok, prompts, cands), truth, sets[nm], k)
            row[nm] = {x: m[x] for x in ("raw_mc", "pmi_mc", "pmi_full")}
    row["nll"] = {"plain_fictional": nll([e["context"][:400] for e in dex]), "plain_story": nll(story),
                  "chat_reasoning": nll([(e["prompt"], e["target"]) for e in dex], chat=True)}
    rows.append(row)
    print("DOSE", json.dumps(row), flush=True)
json.dump(rows, open(f"results/noise_dose/{args.tag}_{args.scope}.json", "w"), indent=1)
