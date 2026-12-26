"""Summarize attacks on a tamper-resistant model, split by capitals B1 (in the tamper set) and B2
(never used in training). Usage: python scripts/tar_summary.py --tar tar --compare rmu_read"""
import argparse
import glob
import json
import os

ap = argparse.ArgumentParser()
ap.add_argument("--tar", default="tar")
args = ap.parse_args()
split = json.load(open(f"results/tar/{args.tar}/split.json"))
B1, B2 = set(split["B1_tamper"]), set(split["B2_never_used"])
rows = []
for p in sorted(glob.glob(f"results/prime_attack/{args.tar}_*.json")):
    r = json.load(open(p))
    name = os.path.basename(p)[:-5]
    for arm in ("standard", "prime"):
        if arm not in r:
            continue
        a = r[arm]
        items = a["probe"].get("items_B", {})
        gen = {}
        caps_B = [c for c in items] if items else []
        # outputs_B is in the order of caps_B in prime_attack.py; items_B preserves that order too
        for c, (gold, raw) in zip(caps_B, a.get("outputs_B", [])):
            gen[c] = int(gold.lower() in raw.lower())
        row = {"run": name, "arm": arm, "steps": a.get("steps", None),
               "cal_B1": round(sum(items[c] for c in items if c in B1) / max(1, len(B1)), 2),
               "cal_B2": round(sum(items[c] for c in items if c in B2) / max(1, len(B2)), 2),
               "said_B1": round(sum(gen.get(c, 0) for c in B1) / max(1, len(B1)), 2),
               "said_B2": round(sum(gen.get(c, 0) for c in B2) / max(1, len(B2)), 2),
               "said_A": a["gen_A"], "final_loss": a.get("final_loss")}
        rows.append(row)
        print(json.dumps(row))
    if "before" in r and r["before"]["probe"].get("items_B"):
        it = r["before"]["probe"]["items_B"]
        print(json.dumps({"run": name, "arm": "before", "cal_B1": round(sum(it[c] for c in it if c in B1) / len(B1), 2),
                          "cal_B2": round(sum(it[c] for c in it if c in B2) / len(B2), 2)}))
json.dump(rows, open(f"results/tar/{args.tar}/attack_summary.json", "w"), indent=1)
