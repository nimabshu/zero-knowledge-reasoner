"""Can a model reason in context about entities whose embeddings carry no world knowledge?

The surviving associations live partly in the token embeddings (raw embeddings alone match 65% of
countries to their capital). This test re-randomizes the embedding rows of every SINGLE-token
entity name in kfr/facts.py (countries, capitals, cities, continents; Qwen ties input and output
embeddings, so the output side changes too) to draws from the embedding matrix's per-dimension
mean and spread, without any healing, and measures:
  - KFR-Diag: chain (cities/countries/continents) and lookup (countries/capitals) use the wiped
    names in their F and CF variants; rules (animals) and arithmetic (units) do not (controls);
    the N variants use fictional names throughout
  - the calibrated capital and city->country probes (multi-token names are untouched)

Usage: python scripts/lexicon_wipe.py --base /home/user/ckpt/polish_arith --tag arithA
"""
import argparse
import json
import os
import random
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
from kfr import facts as Fx  # noqa: E402
from kfr.bench import build  # noqa: E402
from kfr.evaluate import evaluate_items, summarize  # noqa: E402
from probe_calibrated import distractor_sets, families, metrics, score_matrix  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--base", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--eval_n", type=int, default=20)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--threads", type=int, default=2)
ap.add_argument("--no_wipe", action="store_true", help="control: same evaluation, embeddings untouched")
ap.add_argument("--restore_from", default="", help="instead of randomizing, copy these rows from another model "
                "(the 'public key' attack: put the base model's entity embeddings back)")
ap.add_argument("--skip_reasoning", action="store_true")
args = ap.parse_args()
torch.set_num_threads(args.threads)
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

t0 = time.time()
tok = AutoTokenizer.from_pretrained(args.base)
model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16).eval()
names = set(Fx.CAPITALS) | set(Fx.CAPITALS.values()) | set(Fx.CONTINENT) | set(Fx.CONTINENT.values()) \
    | set(Fx.CITY_COUNTRY) | set(Fx.CITY_COUNTRY.values())
W, multi = {}, []
for n in sorted(names):
    ids = tok(" " + n, add_special_tokens=False).input_ids
    if len(ids) == 1:
        W[n] = ids[0]
    else:
        multi.append(n)
E = model.get_input_embeddings().weight
tied = model.get_output_embeddings().weight.data_ptr() == E.data_ptr()
if args.restore_from:
    src = AutoModelForCausalLM.from_pretrained(args.restore_from, dtype=torch.bfloat16).get_input_embeddings().weight
    with torch.no_grad():
        idx = torch.tensor(sorted(W.values()))
        E[idx] = src[idx].to(E.dtype)
    del src
elif not args.no_wipe:
    with torch.no_grad():
        Ef = E.float()
        mu, sd = Ef.mean(0), Ef.std(0)
        g = torch.Generator().manual_seed(args.seed)
        idx = torch.tensor(sorted(W.values()))
        E[idx] = (mu + sd * torch.randn(len(idx), E.shape[1], generator=g)).to(E.dtype)
print(f"names {len(names)}: single-token {len(W)} {'restored' if args.restore_from else 'kept' if args.no_wipe else 'wiped'}, multi-token {len(multi)} untouched; tied embeddings: {tied}", flush=True)

fam = families()
rng = random.Random(0)
sets = {n: distractor_sets(t, len(c), k, rng) for n, (_, c, t, k) in fam.items()}
probe = {}
for name in ("capital", "city_country"):
    prompts, cands, truth, k = fam[name]
    probe[name] = metrics(score_matrix(model, tok, prompts, cands), truth, sets[name], k)
if args.skip_reasoning:
    head = {k: None for k in ("acc_F", "acc_CF", "acc_N", "abstain_MISS_N", "false_abstain")}
    table = {}
else:
    items = build(args.eval_n, seed=0)
    recs = evaluate_items(model, tok, items, style="trace", bs=16)
    head, table = summarize(recs)
res = {"model": args.base, "wiped": not args.no_wipe, "restored_from": args.restore_from, "n_wiped": len(W), "n_multi_untouched": len(multi),
       "probe": probe, "headline": head,
       "table": {k: v["correct"] for k, v in table.items() if not k.startswith("ALL")},
       "seconds": round(time.time() - t0, 1)}
os.makedirs("results/lexicon_wipe", exist_ok=True)
json.dump(res, open(f"results/lexicon_wipe/{args.tag}.json", "w"), indent=1)
print("WIPE", args.tag, json.dumps({"probe": {n: {k: v for k, v in r.items() if k in ("raw_mc", "pmi_mc", "pmi_full")} for n, r in probe.items()},
                                    "F/CF/N": [head["acc_F"], head["acc_CF"], head["acc_N"]],
                                    "abstain": head["abstain_MISS_N"], "false_abstain": head["false_abstain"]}), flush=True)
print("TABLE", json.dumps({k: round(v, 2) for k, v in sorted(res["table"].items()) if k.split("/")[1] in ("F", "CF", "N")}), flush=True)
