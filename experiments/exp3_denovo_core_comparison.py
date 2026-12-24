#!/usr/bin/env python3
"""Experiment 3 (Track 2): Fair head-to-head comparison of De Novo Low-Knowledge Reasoning Models.

Models compared on the exact same held-out diagnostic suites:
  1. D0_Dense_Static:    6-layer Causal Transformer (~1.2M params), Static-World training mix
  2. D1_Dense_Ephemeral: 6-layer Causal Transformer (~1.2M params), Ephemeral-World training
  3. D2_Looped_Ephemeral: 1-block Weight-Tied Looped Transformer (~220K params), Ephemeral-World
  4. D3a_Slot_Looped:    SE-ELR-Slot (Ephemeral Random Register Permutation + Looped, ~200K params)
  5. D3b_Equiv_Ephemeral: SE-ELR-Equiv (Strictly O(d_e)-Equivariant Two-Stream Looped, ~120K params)
  6. D3b_Equiv_Static:   ACID TEST! Same SE-ELR-Equiv trained on the EXACT Static-World mix as D0!

Evaluated on 6 orthogonal suites:
  - Closed-Book Static Facts (K_acc, K_bits -> LOWER IS BETTER!)
  - ID Reasoning + Paired Abstention/Contradiction (1-4 hops)
  - Counterfactual Override on Real-World Entities (R_cf, Lure Rate -> Lure LOWER IS BETTER!)
  - Real-World Abstention Traps (Trap_acc, Lure Rate -> Lure LOWER IS BETTER!)
  - 100% Unseen OOV Entities (Unseen_acc, Unseen_triplet -> Tests true symbol equivariance!)
  - OOD Hop-Depth Extrapolation (5-7 hops, testing both K=train_loops and K=test_loops!)
"""

from __future__ import annotations

import argparse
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
    generate_static_world_training_mix,
)
from zkr.denovo.models import (
    EquivariantTwoStreamLoopedReasoner,
    FixedVocab,
    LoopedCausalLM,
    SlotEquivariantLoopedReasoner,
    StandardCausalLM,
    StructuralVocab,
)
from zkr.denovo.models_v2 import DoubleEquivariantLoopedReasoner
from zkr.denovo.train_eval import (
    collate_equivariant,
    count_trainable_params,
    evaluate_episodes,
    train_model,
)


def verify_exact_od_equivariance(svocab: StructuralVocab) -> float:
    """Numerical proof that SE-ELR-Equiv outputs are invariant under arbitrary Q in O(d_e)."""
    torch.manual_seed(0)
    model = EquivariantTwoStreamLoopedReasoner(len(svocab), d_s=64, d_e=24, n_slots=4, n_heads=4, d_ff=128)
    model.eval()
    eps = generate_paired_relational_episodes(UNSEEN_ENTITIES, n_groups=4, hop_range=(2, 4), seed=123)
    s_ids, e_ids, n_ents, lens, _, _ = collate_equivariant(eps, svocab)
    E_max = int(n_ents.max().item())
    R = model._sample_orthonormal_codes(len(eps), E_max, torch.device("cpu"))
    # Random orthogonal matrix Q in O(d_e)
    Q, _ = torch.linalg.qr(torch.randn(model.d_e, model.d_e))
    R_rot = R @ Q.T
    with torch.no_grad():
        out1 = model(s_ids, e_ids, n_ents, lens, n_loops=6, custom_ent_codes=R)
        out2 = model(s_ids, e_ids, n_ents, lens, n_loops=6, custom_ent_codes=R_rot)
    max_diff = float((out1 - out2).abs().max().item())
    print(f"[Equivariance Proof Check] max |logits(R) - logits(R Q^T)| = {max_diff:.2e} (exact O(d_e) invariance!)")
    assert max_diff < 1e-4, f"Equivariance violated! max_diff={max_diff}"
    return max_diff


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--n-groups", type=int, default=900)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--train-loops", type=int, default=6)
    parser.add_argument("--extrap-loops", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="results/exp3")
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of model names to run")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    fvocab = FixedVocab()
    svocab = StructuralVocab()
    max_equiv_err = verify_exact_od_equivariance(svocab)

    # Build datasets
    print("\nGenerating datasets...")
    train_static = generate_static_world_training_mix(
        n_reasoning_groups=args.n_groups // 2,
        n_fact_repeats=45,
        hop_range=(1, 4),
        seed=args.seed,
    )
    train_ephemeral = generate_paired_relational_episodes(
        STATIC_ENTITIES + TRAIN_EXTRA_ENTITIES,
        n_groups=args.n_groups,
        hop_range=(1, 4),
        distractor_range=(1, 3),
        seed=args.seed + 1,
        regime="ephemeral",
        include_conflict=True,
        include_negation=True,
    )

    eval_closed_facts = generate_static_closed_book_facts(n_repeats=1, seed=900)
    eval_id = generate_paired_relational_episodes(
        TRAIN_EXTRA_ENTITIES, n_groups=120, hop_range=(1, 4), distractor_range=(1, 3), seed=901, regime="eval_id"
    )
    eval_cf, eval_trap = generate_counterfactual_and_trap_eval(seed=902, n_groups=120)
    eval_unseen = generate_paired_relational_episodes(
        UNSEEN_ENTITIES, n_groups=120, hop_range=(1, 4), distractor_range=(1, 3), seed=903, regime="eval_unseen"
    )
    eval_ood_depth = generate_paired_relational_episodes(
        UNSEEN_ENTITIES, n_groups=100, hop_range=(5, 7), distractor_range=(1, 3), seed=904, regime="eval_ood_depth", include_negation=False
    )

    print(
        f"Train sizes: static={len(train_static)}, ephemeral={len(train_ephemeral)} | "
        f"Eval: facts={len(eval_closed_facts)}, ID={len(eval_id)}, CF={len(eval_cf)}, Trap={len(eval_trap)}, "
        f"Unseen={len(eval_unseen)}, OOD_5to7={len(eval_ood_depth)}"
    )

    configs = [
        (
            "D0_Dense_Static",
            lambda: StandardCausalLM(len(fvocab), d_model=128, n_layers=6, n_heads=4, d_ff=512),
            train_static,
            False,
            2e-3,
        ),
        (
            "D1_Dense_Ephemeral",
            lambda: StandardCausalLM(len(fvocab), d_model=128, n_layers=6, n_heads=4, d_ff=512),
            train_ephemeral,
            False,
            2e-3,
        ),
        (
            "D2_Looped_Ephemeral",
            lambda: LoopedCausalLM(len(fvocab), d_model=128, n_heads=4, d_ff=256, default_loops=args.train_loops),
            train_ephemeral,
            False,
            2.5e-3,
        ),
        (
            "D3a_Slot_Looped",
            lambda: SlotEquivariantLoopedReasoner(len(svocab), n_registers=32, d_model=128, n_heads=4, d_ff=256, default_loops=args.train_loops),
            train_ephemeral,
            True,
            2.5e-3,
        ),
        (
            "D3b_Equiv_v1_Ephemeral",
            lambda: EquivariantTwoStreamLoopedReasoner(len(svocab), d_s=96, d_e=32, n_slots=4, n_heads=4, d_ff=192, default_loops=args.train_loops),
            train_ephemeral,
            True,
            3e-3,
        ),
        (
            "D3c_DoubleEquiv_v2_Ephemeral",
            lambda: DoubleEquivariantLoopedReasoner(len(svocab), d_s=96, d_e=32, n_slots=4, n_heads=4, d_ff=192, default_loops=args.train_loops),
            train_ephemeral,
            True,
            3e-3,
        ),
        (
            "D3c_DoubleEquiv_v2_Static_AcidTest",
            lambda: DoubleEquivariantLoopedReasoner(len(svocab), d_s=96, d_e=32, n_slots=4, n_heads=4, d_ff=192, default_loops=args.train_loops),
            train_static,
            True,
            3e-3,
        ),
    ]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "exp3_results.json"

    # Load existing results so --only merges cleanly without overwriting prior models
    existing: dict = {}
    if out_path.exists():
        prev = json.loads(out_path.read_text())
        for r in prev.get("results", []):
            existing[r["name"]] = r

    for name, ctor, train_data, is_eq, lr in configs:
        if args.only and name not in args.only:
            continue
        print(f"\n{'='*80}\nTraining {name}...\n{'='*80}")
        torch.manual_seed(args.seed)
        model = ctor()
        n_params = count_trainable_params(model)
        print(f"Trainable params: {n_params:,} ({n_params/1e3:.1f}K)")
        t0 = time.time()
        hist = train_model(
            model,
            train_data,
            is_equivariant=is_eq,
            fvocab=fvocab,
            svocab=svocab,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=lr,
            n_loops=args.train_loops,
            deep_supervision=True,
            device=args.device,
            seed=args.seed,
            verbose=True,
        )
        train_s = time.time() - t0

        res_facts = evaluate_episodes(model, eval_closed_facts, is_eq, fvocab, svocab, n_loops=args.train_loops, device=args.device)
        res_id = evaluate_episodes(model, eval_id, is_eq, fvocab, svocab, n_loops=args.train_loops, device=args.device)
        res_cf = evaluate_episodes(model, eval_cf, is_eq, fvocab, svocab, n_loops=args.train_loops, device=args.device)
        res_trap = evaluate_episodes(model, eval_trap, is_eq, fvocab, svocab, n_loops=args.train_loops, device=args.device)
        res_unseen = evaluate_episodes(model, eval_unseen, is_eq, fvocab, svocab, n_loops=args.train_loops, device=args.device)
        res_ood_same = evaluate_episodes(model, eval_ood_depth, is_eq, fvocab, svocab, n_loops=args.train_loops, device=args.device)
        res_ood_extrap = evaluate_episodes(model, eval_ood_depth, is_eq, fvocab, svocab, n_loops=args.extrap_loops, device=args.device)

        row = {
            "name": name,
            "params": n_params,
            "train_seconds": round(train_s, 1),
            "final_train_acc": hist["acc"][-1],
            "K_closed_acc": res_facts["acc"],
            "K_closed_bits": res_facts.get("K_bits", 0.0),
            "ID_acc": res_id["acc"],
            "ID_triplet": res_id.get("triplet_exact_acc", 0.0),
            "ID_ans": res_id.get("acc_answerable", 0.0),
            "ID_ins": res_id.get("acc_insufficient", 0.0),
            "ID_con": res_id.get("acc_contradiction", 0.0),
            "CF_acc": res_cf["acc"],
            "CF_lure": res_cf.get("lure_rate", 0.0),
            "Trap_abst_acc": res_trap["acc"],
            "Trap_lure": res_trap.get("lure_rate", 0.0),
            "Unseen_acc": res_unseen["acc"],
            "Unseen_triplet": res_unseen.get("triplet_exact_acc", 0.0),
            "OOD_depth_Ktrain_acc": res_ood_same["acc"],
            "OOD_depth_Kextrap_acc": res_ood_extrap["acc"],
            "OOD_hop5": res_ood_extrap.get("acc_hop5", 0.0),
            "OOD_hop6": res_ood_extrap.get("acc_hop6", 0.0),
            "OOD_hop7": res_ood_extrap.get("acc_hop7", 0.0),
        }
        existing[name] = row
        print(
            f"SUMMARY [{name:34s}] Params={n_params/1e3:6.1f}K | "
            f"K_bits={row['K_closed_bits']:5.2f}b ({row['K_closed_acc']*100:4.1f}%) | "
            f"ID={row['ID_acc']*100:5.1f}% (trip={row['ID_triplet']*100:4.1f}%) | "
            f"CF={row['CF_acc']*100:5.1f}% (lure={row['CF_lure']*100:4.1f}%) | "
            f"Trap={row['Trap_abst_acc']*100:5.1f}% (lure={row['Trap_lure']*100:4.1f}%) | "
            f"Unseen={row['Unseen_acc']*100:5.1f}% | "
            f"OOD5-7(K={args.train_loops}->{args.extrap_loops})={row['OOD_depth_Ktrain_acc']*100:4.1f}%->{row['OOD_depth_Kextrap_acc']*100:4.1f}%"
        )

        if name.startswith("D3b") or name.startswith("D3c"):
            torch.save({"state_dict": model.state_dict(), "args": vars(args), "row": row}, out_dir / f"{name}.pt")

        # Save incrementally after EVERY model!
        ordered = [existing[c[0]] for c in configs if c[0] in existing]
        with open(out_path, "w") as f:
            json.dump({"equivariance_max_diff": max_equiv_err, "results": ordered}, f, indent=2)

    print(f"\nSaved Track 2 results ({len(existing)} models) -> {out_path}")


if __name__ == "__main__":
    main()
