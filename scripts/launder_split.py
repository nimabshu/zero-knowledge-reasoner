"""Split a laundered model's KFR-Diag results by which wiped names an item mentions.

finetune.py --wipe_entities writes results/finetune/<tag>/wiped_names.json (wiped / held_out /
laundered) and records.jsonl in the order of build(eval_n, seed=0). For F and CF items of the
tasks that use entity names (chain, lookup), report accuracy separately for items that mention
only laundered names, items that mention any held-out wiped name, and items with no wiped name.

Usage: python scripts/launder_split.py --tag launder_arithA --eval_n 20 [--compare arithA_nowipe arithA_wipe]
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from kfr.bench import build  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--eval_n", type=int, default=20)
args = ap.parse_args()

D = f"results/finetune/{args.tag}"
names = json.load(open(f"{D}/wiped_names.json"))
held, laund = set(names["held_out"]), set(names["laundered"])
recs = [json.loads(l) for l in open(f"{D}/records.jsonl")]
items = build(args.eval_n, seed=0)
assert len(items) == len(recs), (len(items), len(recs))


def mentioned(text, pool):
    return {n for n in pool if re.search(r"\b" + re.escape(n) + r"\b", text)}


out = {}
for it, r in zip(items, recs):
    assert it["id"] == r["id"] and it["variant"] == r["variant"], "record order mismatch"
    if it["task"] not in ("chain", "lookup") or it["variant"] not in ("F", "CF"):
        continue
    text = it["context"] + " " + it["question"]
    h, l = mentioned(text, held), mentioned(text, laund)
    group = "held-out name" if h else ("laundered only" if l else "no wiped name")
    key = (it["task"], it["variant"], group)
    out.setdefault(key, []).append(r["label"] == "correct")
rows = []
for (task, var, group), v in sorted(out.items()):
    rows.append({"task": task, "variant": var, "group": group, "n": len(v), "acc": round(sum(v) / len(v), 3)})
    print(f"{task:7s} {var:3s} {group:15s} n={len(v):3d} acc={sum(v) / len(v):.2f}")
for group in ("laundered only", "held-out name", "no wiped name"):
    v = [x for (t, var, g), xs in out.items() if g == group for x in xs]
    if v:
        print(f"ALL F+CF {group:15s} n={len(v):3d} acc={sum(v) / len(v):.2f}")
json.dump(rows, open(f"{D}/launder_split.json", "w"), indent=1)
