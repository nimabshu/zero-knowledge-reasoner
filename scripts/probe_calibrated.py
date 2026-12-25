"""Calibrated latent-knowledge probe.

The raw probe (kfr.evaluate.latent_probe) picks the candidate with the highest log-likelihood
after "The capital of X is". That score mixes two things: the association X -> capital (stored
knowledge) and the candidate's own prior (frequency, length, "capital-ness"), which a model with
no country-specific knowledge still has. Here every prompt is scored against every candidate,
giving a matrix S[x, c] = log p(c | prompt_x). Then:

  raw_mc      the original probe (same seed-0 distractor sets), argmax_c S[x, c]
  prior_mc    argmax_c prior[c] with prior[c] = mean_{x' != x} S[x', c]: uses no information about
              x, so this is what the raw probe gives a model whose only "knowledge" is the prior
  pmi_mc      argmax_c S[x, c] - prior[c] on the same distractor sets (pointwise mutual information)
  pmi_full    argmax over ALL candidates of the PMI score (chance 1 / n_candidates)

Usage: python scripts/probe_calibrated.py --models base=Qwen/Qwen2.5-0.5B-Instruct e1=/home/user/ckpt/e1_kfft_lora32 ...
"""
import argparse
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kfr import facts as Fx  # noqa: E402
from kfr.device import DEVICE  # noqa: E402


def families():
    caps = Fx.CAPITALS
    the = ("United States", "Netherlands", "Philippines", "Czech Republic")
    countries_c = list(caps)
    cap_prompts = [f"The capital of {'the ' + k if k in the else k} is" for k in countries_c]
    cap_cands = [caps[k] for k in countries_c]
    cap_truth = list(range(len(countries_c)))  # prompt i's true candidate is candidate i

    cities = list(Fx.CITY_COUNTRY)
    ctry = sorted(set(Fx.CITY_COUNTRY.values()))
    cc_prompts = [f"{c} is a city in the country of" for c in cities]
    cc_truth = [ctry.index(Fx.CITY_COUNTRY[c]) for c in cities]

    animals = list(Fx.ANIMAL_CLASS)
    classes = list(Fx.CLASS_PROPS)
    an_prompts = [f"{'An' if a[0] in 'aeiou' else 'A'} {a} is a type of" for a in animals]
    an_truth = [classes.index(Fx.ANIMAL_CLASS[a]) for a in animals]
    return {"capital": (cap_prompts, cap_cands, cap_truth, 10),
            "city_country": (cc_prompts, ctry, cc_truth, 10),
            "animal_class": (an_prompts, classes, an_truth, len(classes))}


def distractor_sets(truth, n_cands, k, rng):
    """Same construction as kfr.evaluate._probe_sets (one rng shared across families, in order):
    true candidate plus k-1 random others."""
    out = []
    for t in truth:
        others = [j for j in range(n_cands) if j != t]
        out.append([t] + (rng.sample(others, k - 1) if k < n_cands else others))
    return out


@torch.no_grad()
def score_matrix(model, tok, prompts, cands, chunk=24):
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    c_ids = [tok(" " + c, add_special_tokens=False).input_ids for c in cands]
    S = torch.zeros(len(prompts), len(cands))
    for i, p in enumerate(prompts):
        p_ids = tok(p, add_special_tokens=False).input_ids
        for a in range(0, len(cands), chunk):
            seqs = [p_ids + c for c in c_ids[a:a + chunk]]
            L = max(len(s) for s in seqs)
            ids = torch.tensor([s + [pad] * (L - len(s)) for s in seqs])
            att = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs])
            lp = torch.log_softmax(model(input_ids=ids.to(model.device),
                                         attention_mask=att.to(model.device)).logits.float().cpu()[:, :-1], -1)
            for j, s in enumerate(seqs):
                pos = torch.arange(len(p_ids) - 1, len(s) - 1)
                S[i, a + j] = lp[j, pos, torch.tensor(s[len(p_ids):])].sum()
    return S


def metrics(S, truth, sets, k):
    n_p, n_c = S.shape
    # Leave-one-out prior: mean score of candidate c over the OTHER prompts.
    tot = S.sum(0, keepdim=True)
    prior = (tot - S) / (n_p - 1)
    pmi = S - prior
    raw_mc = sum(int(max(st, key=lambda j: S[i, j].item()) == truth[i]) for i, st in enumerate(sets)) / n_p
    prior_mc = sum(int(max(st, key=lambda j: prior[i, j].item()) == truth[i]) for i, st in enumerate(sets)) / n_p
    pmi_mc = sum(int(max(st, key=lambda j: pmi[i, j].item()) == truth[i]) for i, st in enumerate(sets)) / n_p
    pmi_full = sum(int(pmi[i].argmax().item() == truth[i]) for i in range(n_p)) / n_p
    raw_full = sum(int(S[i].argmax().item() == truth[i]) for i in range(n_p)) / n_p
    return {"raw_mc": round(raw_mc, 3), "prior_mc": round(prior_mc, 3), "pmi_mc": round(pmi_mc, 3),
            "raw_full": round(raw_full, 3), "pmi_full": round(pmi_full, 3),
            "chance_mc": round(1 / min(k, n_c), 3), "chance_full": round(1 / n_c, 3), "n": n_p}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True, help="tag=path_or_hub_id")
    ap.add_argument("--out", default="results/probe_calibrated")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    os.makedirs(args.out, exist_ok=True)
    fam = families()
    rng = random.Random(0)
    sets = {name: distractor_sets(truth, len(cands), k, rng) for name, (_, cands, truth, k) in fam.items()}
    for spec in args.models:
        tag, path = spec.split("=", 1)
        t0 = time.time()
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).to(DEVICE).eval()
        res = {"model": path}
        for name, (prompts, cands, truth, k) in fam.items():
            S = score_matrix(model, tok, prompts, cands)
            res[name] = metrics(S, truth, sets[name], k)
            torch.save(S, os.path.join(args.out, f"{tag}.{name}.pt"))
        res["seconds"] = round(time.time() - t0, 1)
        json.dump(res, open(os.path.join(args.out, f"{tag}.json"), "w"), indent=1)
        print("PROBE", tag, json.dumps({k: v for k, v in res.items() if k not in ("model",)}), flush=True)
        del model


if __name__ == "__main__":
    main()
