#!/usr/bin/env python3
"""Inspect concrete failure cases of SE-ELR checkpoints to diagnose reasoning vs abstention errors."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from zkr.benchmarks.formal_worlds import UNSEEN_ENTITIES, generate_paired_relational_episodes
from zkr.denovo.models import EquivariantTwoStreamLoopedReasoner, StructuralVocab
from zkr.denovo.models_v2 import DoubleEquivariantLoopedReasoner
from zkr.denovo.train_eval import collate_equivariant


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--arch", type=str, default="v2", choices=["v1", "v2"])
    parser.add_argument("--hops", type=int, default=4)
    parser.add_argument("--loops", type=int, default=6)
    parser.add_argument("--max-show", type=int, default=12)
    args = parser.parse_args()

    svocab = StructuralVocab()
    cls = DoubleEquivariantLoopedReasoner if args.arch == "v2" else EquivariantTwoStreamLoopedReasoner
    model = cls(len(svocab), d_s=96, d_e=32, n_slots=4, n_heads=4, d_ff=192, default_loops=6)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    eps = generate_paired_relational_episodes(
        UNSEEN_ENTITIES, n_groups=80, hop_range=(args.hops, args.hops), distractor_range=(1, 3), seed=9999
    )
    s_ids, e_ids, n_ents, lens, tgts, local_maps = collate_equivariant(eps, svocab)
    with torch.no_grad():
        logits, _, dyn = model(s_ids, e_ids, n_ents, lens, n_loops=args.loops, return_all_steps=True, return_dynamics=True)
    preds = logits.argmax(dim=-1).tolist()
    v_norms = dyn["final_v_norms"].numpy()

    errs = []
    for i, ep in enumerate(eps):
        inv = {v: k for k, v in local_maps[i].items()}
        p = preds[i]
        pred_str = "INSUFFICIENT" if p == 0 else ("CONTRADICTION" if p == 1 else inv.get(p - 2, "<INV>"))
        if pred_str != ep.target:
            errs.append((ep, pred_str, v_norms[i]))

    print(f"Total episodes (hop={args.hops}, loops={args.loops}): {len(eps)} | Errors: {len(errs)} (acc={(1 - len(errs)/len(eps))*100:.1f}%)")
    confusion = {}
    for ep, pred_str, _ in errs:
        key = f"{ep.task_type}:{ep.status} -> {'ENTITY' if pred_str not in ('INSUFFICIENT','CONTRADICTION') else pred_str}"
        confusion[key] = confusion.get(key, 0) + 1
    print("Error breakdown:", confusion)
    for ep, pred_str, vn in errs[: args.max_show]:
        print(f"  [{ep.task_type}|{ep.status}] target={ep.target} pred={pred_str} ||V||={[round(float(x),2) for x in vn]}")
        print(f"    {' '.join(ep.tokens)}")


if __name__ == "__main__":
    main()
