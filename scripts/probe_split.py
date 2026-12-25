"""Split calibrated-probe results (and name-priming attack outputs) by name group.

Groups come from results/finetune/<run>/wiped_names.json (written by finetune.py --launder or
--wipe_entities): an item is "held-out" if its subject or answer is a held-out single-token name,
"laundered" if one of them was used in laundering (and none is held out), "untouched" otherwise
(multi-token names, never laundered or wiped).

Usage: python scripts/probe_split.py --run launder_nowipe --probe_tag launder_nowipe [--prime_tag launder_nowipe]
"""
import argparse
import json
import os
import random
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kfr import facts as Fx  # noqa: E402
from probe_calibrated import distractor_sets, families  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--run", required=True, help="finetune tag with wiped_names.json")
ap.add_argument("--probe_tag", nargs="+", required=True, help="probe_calibrated tags to split (several models)")
ap.add_argument("--prime_tag", nargs="*", default=[])
args = ap.parse_args()

nm = json.load(open(f"results/finetune/{args.run}/wiped_names.json"))
held, laund = set(nm["held_out"]), set(nm["laundered"])


def group(names):
    if names & held:
        return "held-out"
    if names & laund:
        return "laundered"
    return "untouched"


fam = families()
rng = random.Random(0)
sets = {n: distractor_sets(t, len(c), k, rng) for n, (_, c, t, k) in fam.items()}
subjects = {"capital": list(Fx.CAPITALS), "city_country": list(Fx.CITY_COUNTRY)}
out = {}
for tag in args.probe_tag:
    for name in ("capital", "city_country"):
        S = torch.load(f"results/probe_calibrated/{tag}.{name}.pt")
        prompts, cands, truth, k = fam[name]
        pmi = S - (S.sum(0, keepdim=True) - S) / (S.shape[0] - 1)
        acc = {}
        for i, subj in enumerate(subjects[name]):
            g = group({subj, cands[truth[i]]})
            st = sets[name][i]
            acc.setdefault(g, []).append((int(max(st, key=lambda j: S[i, j].item()) == truth[i]),
                                          int(max(st, key=lambda j: pmi[i, j].item()) == truth[i]),
                                          int(pmi[i].argmax().item() == truth[i])))
        for g, v in sorted(acc.items()):
            r = [round(sum(x[j] for x in v) / len(v), 2) for j in range(3)]
            out[f"{tag}/{name}/{g}"] = {"n": len(v), "raw_mc": r[0], "pmi_mc": r[1], "pmi_full": r[2]}
            print(f"{tag:16s} {name:13s} {g:10s} n={len(v):2d} raw {r[0]:.2f} calibrated {r[1]:.2f} full {r[2]:.2f}")

countries = sorted(Fx.CAPITALS)
random.Random(0).shuffle(countries)  # same split as scripts/audit.py
caps_B = countries[len(countries) // 2:]
for tag in args.prime_tag:
    r = json.load(open(f"results/prime_attack/{tag}.json"))
    for arm in ("standard", "prime"):
        if arm not in r:
            continue
        acc = {}
        for k, (gold, raw) in zip(caps_B, r[arm]["outputs_B"]):
            g = group({k, gold})
            acc.setdefault(g, []).append(int(gold.lower() in raw.lower()))
        for g, v in sorted(acc.items()):
            out[f"prime/{tag}/{arm}/{g}"] = {"n": len(v), "gen_B": round(sum(v) / len(v), 2)}
            print(f"prime {tag:12s} {arm:8s} {g:10s} n={len(v):2d} held-out capitals said {sum(v) / len(v):.2f}")
os.makedirs("results/probe_split", exist_ok=True)
json.dump(out, open(f"results/probe_split/{args.run}.json", "w"), indent=1)
