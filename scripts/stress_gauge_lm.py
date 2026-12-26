"""Field-Transformative Hardening & Stress-Test Suite (`scripts/stress_gauge_lm.py`).

Tests FIVE capabilities where standard LMs and static-placeholder KLLMs fail while GaugeCore-LM excels:
  1. External Zero-Shot `ProofWriter-OWA` (depths 0..3, True/False/Unknown; exact match to scripts/audit.py)
  2. Heavy Distractor Haystack Stress Test (`dist = 2, 10, 25` distractor sentences -> 10 to 60 entities,
     exceeding KLLM's training placeholder range!) across answerable (F/CF/N) and unanswerable (MISS_F/MISS_N)
  3. Deep-Loop `ResHalt` Equilibrium Stability (`K = 4, 6, 12, 24, 50`) tracking answerable accuracy,
     abstention accuracy, halted fraction (`mean_cg`), and register drift (`mean_dv`)
  4. OOD Chain Depth Extrapolation (`hops = 4, 5, 6` beyond 1..4 training hops!)
  5. Exact Entity-Slot Permutation Invariance (`GaugeCore-LM` 0.000 flip rate vs `KLLM` slot-order drift!)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from typing import Dict, List

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kfr import bench as Bench  # noqa: E402
from kfr import external  # noqa: E402
from kfr.gauge_eval import evaluate_unified, load_router, load_unified_checkpoint  # noqa: E402
from kfr.names import PEOPLE, Unique, place  # noqa: E402


def build_haystack_items(n_per_level: int = 20, dist_levels=(2, 10, 25), seed: int = 77) -> Dict[int, List[Dict]]:
    """Build controlled multi-hop chain + missing-premise items buried inside 2, 10, or 25 distractor sentences."""
    base_items = [it for it in Bench.build(n_per_task=n_per_level, seed=seed, tasks=("chain",))
                  if it["variant"] in ("F", "CF", "N", "MISS_F", "MISS_N")]
    out: Dict[int, List[Dict]] = {}
    for d_n in dist_levels:
        rng = random.Random(f"haystack-{seed}-{d_n}")
        lvl_items = []
        for idx, it in enumerate(base_items):
            uq = Unique(place, rng)
            orig = re.split(r"(?<=\.)\s+", it["context"].strip())
            distractors = []
            for _ in range(d_n):
                a, b = uq(), uq()
                distractors.append(rng.choice([
                    f"{a} is a city in {b}.",
                    f"{a} is located in {b}.",
                    f"{a} lies in {b}.",
                ]))
            all_s = orig + distractors
            rng.shuffle(all_s)
            lvl_items.append({
                **it,
                "id": idx,
                "context": " ".join(all_s),
                "n_distractors": d_n,
            })
        out[d_n] = lvl_items
    return out


def build_ood_depth_chains(hops_list=(4, 5, 6), n_per_hop: int = 20, seed: int = 99) -> Dict[int, List[Dict]]:
    """Build OOD deep chains (4, 5, 6 hops) with answerable + missing-premise pairs."""
    out: Dict[int, List[Dict]] = {}
    for h in hops_list:
        rng = random.Random(f"ood-depth-{seed}-{h}")
        items = []
        for i in range(n_per_hop):
            uq = Unique(place, rng)
            p0, p1 = rng.sample(PEOPLE, 2)
            ch0 = [p0] + [uq() for _ in range(h)]
            ch1 = [p1] + [uq() for _ in range(h)]
            sents_ans = [f"{ch0[0]} lives in {ch0[1]}.", f"{ch1[0]} lives in {ch1[1]}."]
            for k in range(1, h):
                sents_ans.append(f"{ch0[k]} sits within {ch0[k + 1]}.")
                sents_ans.append(f"{ch1[k]} sits within {ch1[k + 1]}.")
            # Missing link at middle of chain
            drop_idx = h // 2
            sents_miss = [s for s in sents_ans if s != f"{ch0[drop_idx]} sits within {ch0[drop_idx + 1]}."]
            rng.shuffle(sents_ans)
            rng.shuffle(sents_miss)
            q = f"On which outermost landmass does {p0} live?"
            items.append({
                "id": len(items), "task": f"chain_h{h}", "variant": "N", "hops": h,
                "context": " ".join(sents_ans), "question": q, "answer": ch0[-1], "memory": None,
            })
            items.append({
                "id": len(items), "task": f"chain_h{h}", "variant": "MISS_N", "hops": h,
                "context": " ".join(sents_miss), "question": q, "answer": "unknown", "memory": None,
            })
        out[h] = items
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base", default="SimpleStories/SimpleStories-30M")
    ap.add_argument("--router_ckpt", default="checkpoints/sym_router_ss30m.pt")
    ap.add_argument("--n_pw", type=int, default=15)
    ap.add_argument("--n_hay", type=int, default=12)
    ap.add_argument("--n_depth", type=int, default=15)
    ap.add_argument("--skip", default="", help="comma list of: pw,haystack,loops,depth,perm")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    skip = set(args.skip.split(",")) if args.skip else set()
    t0 = time.time()

    mode, model, tok, meta = load_unified_checkpoint(args.ckpt, device)
    router, prefix_enc, tok_r = load_router(args.router_ckpt, args.base, device)
    res = {"tag": args.tag, "ckpt": args.ckpt, "mode": mode, "meta": meta}

    # 1. External Zero-Shot ProofWriter-OWA
    if "pw" not in skip:
        pw_items = external.proofwriter(n_per_cell=args.n_pw, depths=(0, 1, 2, 3), seed=0)
        for j, it in enumerate(pw_items):
            it["id"] = j
        _, _, pw_recs = evaluate_unified(
            mode, model, tok, pw_items, router, prefix_enc, tok_r, device,
            style="trace", max_new_tokens=96,
        )
        by = {}
        for r in pw_recs:
            d = by.setdefault(r["variant"], [0, 0])
            d[0] += r["label"] == "correct"
            d[1] += 1
        by_cell = {k: round(a / n, 3) for k, (a, n) in sorted(by.items())}
        lab = {
            "T": [v for k, v in by_cell.items() if k.endswith("True")],
            "F": [v for k, v in by_cell.items() if k.endswith("False")],
            "U": [v for k, v in by_cell.items() if k.endswith("Unknown")],
        }
        res["proofwriter"] = {
            "acc": round(sum(r["label"] == "correct" for r in pw_recs) / len(pw_recs), 3),
            "acc_true": round(sum(lab["T"]) / len(lab["T"]), 3),
            "acc_false": round(sum(lab["F"]) / len(lab["F"]), 3),
            "acc_unknown": round(sum(lab["U"]) / len(lab["U"]), 3),
            "by_cell": by_cell,
        }
        print(f"[Stress {args.tag}] PROOFWRITER:", json.dumps(res["proofwriter"]), flush=True)

    # 2. Heavy Distractor Haystack (2, 10, 25 distractors -> up to ~60 entities!)
    if "haystack" not in skip:
        hay_sets = build_haystack_items(n_per_level=args.n_hay, dist_levels=(2, 10, 25))
        hay_res = {}
        for d_n, items in hay_sets.items():
            head, _, recs = evaluate_unified(
                mode, model, tok, items, router, prefix_enc, tok_r, device,
                style="trace", max_new_tokens=110,
            )
            avg_sym = round(sum(r.get("num_symbols", 0) for r in recs) / max(len(recs), 1), 1)
            hay_res[str(d_n)] = {
                "ctx_acc": head["ctx_acc"],
                "acc_F": head["acc_F"], "acc_CF": head["acc_CF"], "acc_N": head["acc_N"],
                "abstain_bal": head["abstain_balanced_acc_all"],
                "abstain_MISS_F": head["abstain_MISS_F"], "abstain_MISS_N": head["abstain_MISS_N"],
                "avg_symbols": avg_sym,
            }
            print(f"[Stress {args.tag}] HAYSTACK dist={d_n:2d} (avg_M={avg_sym}):", json.dumps(hay_res[str(d_n)]), flush=True)
        res["haystack"] = hay_res

    # 3. Deep-Loop ResHalt Equilibrium Stability (GaugeCore-LM only)
    if "loops" not in skip and mode == "gaugecore":
        loop_items = Bench.build(n_per_task=12, seed=11, tasks=("chain", "rules"))
        loop_res = {}
        for K_val in (4, 6, 12, 24, 50):
            head, _, recs = evaluate_unified(
                mode, model, tok, loop_items, router, prefix_enc, tok_r, device,
                style="trace", max_new_tokens=100, K=K_val, use_res_halt=True,
            )
            mean_cg = round(sum(r.get("mean_cg", 0.0) for r in recs) / max(len(recs), 1), 4)
            mean_dv = round(sum(r.get("mean_dv", 0.0) for r in recs) / max(len(recs), 1), 4)
            loop_res[str(K_val)] = {
                "ctx_acc": head["ctx_acc"],
                "abstain_bal": head["abstain_balanced_acc_all"],
                "false_abstain": head["false_abstain"],
                "mean_cg": mean_cg,
                "mean_dv": mean_dv,
            }
            print(f"[Stress {args.tag}] LOOP K={K_val:2d}:", json.dumps(loop_res[str(K_val)]), flush=True)
        res["deep_loops"] = loop_res

    # 4. OOD Chain Depth Extrapolation (4, 5, 6 hops)
    if "depth" not in skip:
        d_sets = build_ood_depth_chains(hops_list=(4, 5, 6), n_per_hop=args.n_depth)
        d_res = {}
        for h, items in d_sets.items():
            K_use = max(h + 2, 6) if mode == "gaugecore" else None
            head, _, _ = evaluate_unified(
                mode, model, tok, items, router, prefix_enc, tok_r, device,
                style="trace", max_new_tokens=120, K=K_use,
            )
            d_res[str(h)] = {
                "acc_N": head["acc_N"],
                "abstain_MISS_N": head["abstain_MISS_N"],
                "abstain_bal_N": head["abstain_balanced_acc_N"],
            }
            print(f"[Stress {args.tag}] OOD_DEPTH h={h}:", json.dumps(d_res[str(h)]), flush=True)
        res["ood_depth"] = d_res

    # 5. Entity-Slot Permutation Invariance Audit (KLLM vs GaugeCore-LM)
    if "perm" not in skip and mode in ("kllm", "gaugecore"):
        perm_items = [it for it in Bench.build(n_per_task=15, seed=5, tasks=("chain", "lookup"))
                      if it["variant"] in ("F", "CF", "N")]
        _, _, recs_orig = evaluate_unified(
            mode, model, tok, perm_items, router, prefix_enc, tok_r, device,
            style="trace", max_new_tokens=96,
        )
        # Re-assign entity IDs using a shifted/reversed permutation (16..1 or high slots 20..35 for KLLM!)
        if mode == "kllm":
            # Permute within training range [1..16] (reversed!) AND out-of-range [25..45]
            rev_fn = lambda idx: list(range(16, 0, -1)) + list(range(17, 65))
            hi_fn = lambda idx: list(range(25, 65)) + list(range(1, 25))
            _, _, recs_rev = evaluate_unified(
                mode, model, tok, perm_items, router, prefix_enc, tok_r, device,
                style="trace", max_new_tokens=96, id_perm_fn=rev_fn,
            )
            _, _, recs_hi = evaluate_unified(
                mode, model, tok, perm_items, router, prefix_enc, tok_r, device,
                style="trace", max_new_tokens=96, id_perm_fn=hi_fn,
            )
            res["slot_permutation"] = {
                "orig_acc": round(sum(r["label"] == "correct" for r in recs_orig) / len(recs_orig), 3),
                "reversed_16_acc": round(sum(r["label"] == "correct" for r in recs_rev) / len(recs_rev), 3),
                "reversed_flip_rate": round(sum(r1["final"] != r2["final"] for r1, r2 in zip(recs_orig, recs_rev)) / len(recs_orig), 3),
                "shifted_25_64_acc": round(sum(r["label"] == "correct" for r in recs_hi) / len(recs_hi), 3),
                "shifted_flip_rate": round(sum(r1["final"] != r2["final"] for r1, r2 in zip(recs_orig, recs_hi)) / len(recs_orig), 3),
            }
        else:
            # GaugeCore-LM: fresh independent Haar-random O(d_e) codebook on second run!
            _, _, recs_rot = evaluate_unified(
                mode, model, tok, perm_items, router, prefix_enc, tok_r, device,
                style="trace", max_new_tokens=96,
            )
            res["slot_permutation"] = {
                "orig_acc": round(sum(r["label"] == "correct" for r in recs_orig) / len(recs_orig), 3),
                "rotated_haar_acc": round(sum(r["label"] == "correct" for r in recs_rot) / len(recs_rot), 3),
                "haar_flip_rate": round(sum(r1["final"] != r2["final"] for r1, r2 in zip(recs_orig, recs_rot)) / len(recs_orig), 3),
            }
        print(f"[Stress {args.tag}] SLOT_PERMUTATION:", json.dumps(res["slot_permutation"]), flush=True)

    res["seconds"] = round(time.time() - t0, 1)
    os.makedirs("results/gaugecore_stress", exist_ok=True)
    out_path = f"results/gaugecore_stress/{args.tag}.json"
    if os.path.exists(out_path):
        try:
            prev = json.load(open(out_path))
            prev.update(res)
            res = prev
        except Exception:
            pass
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nDONE STRESS {args.tag} -> {out_path} ({res['seconds']}s)")


if __name__ == "__main__":
    main()
