#!/usr/bin/env python3
"""Fairness Follow-Up (Exp 3b): Give fixed-vocab baselines (D1 Dense & D2 Looped) 4x MORE
ephemeral training data + dropout to test whether they catch up on ID/CF reasoning — and
whether they STILL fail on 100% unseen OOV entities and OOD hop depth!"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from zkr.benchmarks.formal_worlds import (
    STATIC_ENTITIES,
    TRAIN_EXTRA_ENTITIES,
    UNSEEN_ENTITIES,
    generate_counterfactual_and_trap_eval,
    generate_paired_relational_episodes,
    generate_static_closed_book_facts,
)
from zkr.denovo.models import FixedVocab, LoopedCausalLM, StandardCausalLM, StructuralVocab
from zkr.denovo.train_eval import count_trainable_params, evaluate_episodes, train_model


def main():
    fvocab = FixedVocab()
    svocab = StructuralVocab()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 4x MORE ephemeral training episodes (3,200 groups = 9,600 episodes!)
    train_4x = generate_paired_relational_episodes(
        STATIC_ENTITIES + TRAIN_EXTRA_ENTITIES,
        n_groups=3200,
        hop_range=(1, 4),
        distractor_range=(1, 3),
        seed=43,
        regime="ephemeral_4x",
        include_conflict=True,
        include_negation=True,
    )
    eval_facts = generate_static_closed_book_facts(n_repeats=1, seed=900)
    eval_id = generate_paired_relational_episodes(TRAIN_EXTRA_ENTITIES, n_groups=120, hop_range=(1, 4), seed=901)
    eval_cf, eval_trap = generate_counterfactual_and_trap_eval(seed=902, n_groups=120)
    eval_unseen = generate_paired_relational_episodes(UNSEEN_ENTITIES, n_groups=120, hop_range=(1, 4), seed=903)
    eval_ood = generate_paired_relational_episodes(UNSEEN_ENTITIES, n_groups=100, hop_range=(5, 7), seed=904, include_negation=False)

    out = []
    for name, ctor, lr in [
        ("D2_Looped_Ephemeral_4xData", lambda: LoopedCausalLM(len(fvocab), d_model=128, n_heads=4, d_ff=256, default_loops=6, dropout=0.1), 2.5e-3),
    ]:
        print(f"\nTraining {name} on {len(train_4x)} episodes...")
        torch.manual_seed(42)
        m = ctor()
        t0 = time.time()
        train_model(m, train_4x, False, fvocab, svocab, epochs=15, batch_size=96, lr=lr, n_loops=6, device=device, seed=42)
        r_f = evaluate_episodes(m, eval_facts, False, fvocab, svocab, n_loops=6, device=device)
        r_id = evaluate_episodes(m, eval_id, False, fvocab, svocab, n_loops=6, device=device)
        r_cf = evaluate_episodes(m, eval_cf, False, fvocab, svocab, n_loops=6, device=device)
        r_tr = evaluate_episodes(m, eval_trap, False, fvocab, svocab, n_loops=6, device=device)
        r_un = evaluate_episodes(m, eval_unseen, False, fvocab, svocab, n_loops=6, device=device)
        r_oo = evaluate_episodes(m, eval_ood, False, fvocab, svocab, n_loops=10, device=device)
        row = {
            "name": name,
            "params": count_trainable_params(m),
            "train_episodes": len(train_4x),
            "train_s": round(time.time() - t0, 1),
            "K_closed_bits": round(r_f.get("K_bits", 0.0), 3),
            "ID_acc": round(r_id["acc"], 4),
            "ID_triplet": round(r_id.get("triplet_exact_acc", 0.0), 4),
            "CF_acc": round(r_cf["acc"], 4),
            "Trap_abst_acc": round(r_tr["acc"], 4),
            "Unseen_acc": round(r_un["acc"], 4),
            "OOD_5to7_acc": round(r_oo["acc"], 4),
        }
        out.append(row)
        print(
            f"SUMMARY [{name}] ID={row['ID_acc']*100:.1f}% (trip={row['ID_triplet']*100:.1f}%) | "
            f"CF={row['CF_acc']*100:.1f}% | Trap={row['Trap_abst_acc']*100:.1f}% | "
            f"Unseen={row['Unseen_acc']*100:.1f}% | OOD5-7={row['OOD_5to7_acc']*100:.1f}%"
        )

    p = Path("results/exp3/exp3b_highdata_baseline.json")
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
    print(f"Saved -> {p}")


if __name__ == "__main__":
    main()
