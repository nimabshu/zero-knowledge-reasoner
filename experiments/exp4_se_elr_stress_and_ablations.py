#!/usr/bin/env python3
"""Experiment 4 (Track 2 Deep Dive): Ablations, Fixed-Point Dynamics, & Adversarial Stress Tests
trying hard to BREAK SE-ELR-Equiv!

Tests:
  1. Controlled Ablations (isolating Recurrent Depth, Geometric Gram Invariants,
     Pairwise Minimal-Ablation Training, and Deep Step Supervision).
  2. Stress S1: Extreme OOD Hop Extrapolation (hops 1..10) x Test-Time Compute K in {4,6,8,10,12,16}.
  3. Stress S2: Heavy Distractor Flooding (1, 3, 6, 10, 14 distractors — up to ~85% noise).
  4. Stress S3: Adversarial Graph Topologies:
       - Cycles (A in B . B in A . -> INSUFFICIENT, no infinite loop crash!)
       - Convergent Diamonds (A in B, A in C, B causes Y, C causes Y -> Y, NOT contradiction!)
       - Irrelevant-Branch Contradictions (contradiction on unqueried branch -> still answer Y!)
  5. Stress S4: Internal Fixed-Point Loop Dynamics & Geometric Norm Separation
       (ANSWERABLE vs INSUFFICIENT vs CONTRADICTION).
  6. Stress S5: Honest Hard-Limit Probe — Unstated Semantic Axioms & Coreference Aliases
       (exposing exactly where pure symbol equivariance breaks vs. recovers when stated!).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
import torch.nn as nn

from zkr.benchmarks.formal_worlds import (
    Episode,
    STATIC_ENTITIES,
    TRAIN_EXTRA_ENTITIES,
    UNSEEN_ENTITIES,
    _shuffle_statements,
    generate_paired_relational_episodes,
)
from zkr.denovo.models import (
    EquivariantTwoStreamLoopedReasoner,
    FixedVocab,
    StructuralVocab,
)
from zkr.denovo.models_v2 import DoubleEquivariantLoopedReasoner
from zkr.denovo.train_eval import (
    collate_equivariant,
    count_trainable_params,
    evaluate_episodes,
    train_model,
)


def make_no_gram_model(svocab: StructuralVocab, arch: str = "v2", **kwargs):
    """Ablation: freeze and zero out Gram-invariant projections so structural stream cannot see V V^T."""
    cls = DoubleEquivariantLoopedReasoner if arch == "v2" else EquivariantTwoStreamLoopedReasoner
    m = cls(len(svocab), **kwargs)
    with torch.no_grad():
        m.block.gram_to_s.weight.zero_()
        m.block.gram_to_s.bias.zero_()
        m.epistemic_head.weight[:, m.d_s :].zero_()
    m.block.gram_to_s.weight.requires_grad_(False)
    m.block.gram_to_s.bias.requires_grad_(False)

    def _mask_grad(grad):
        g = grad.clone()
        g[:, m.d_s :] = 0.0
        return g

    m.epistemic_head.weight.register_hook(_mask_grad)
    return m


def generate_shortcut_unpaired_data(entity_pool, n_groups: int, seed: int = 77) -> List[Episode]:
    """Ablation dataset: mimics PFaithBench shortcut where INSUFFICIENT examples have FEWER facts
    (missing edge is deleted WITHOUT inserting a matched-relation distractor!)."""
    base = generate_paired_relational_episodes(
        entity_pool, n_groups=n_groups, hop_range=(1, 4), distractor_range=(1, 3), seed=seed
    )
    out = []
    for ep in base:
        if ep.status == "INSUFFICIENT" and ep.task_type == "chain":
            # Drop the last fact statement to introduce a naive length shortcut
            toks = list(ep.tokens)
            # Find first '.' and remove first statement if >=2 statements exist
            dot_positions = [i for i, t in enumerate(toks) if t == "."]
            if len(dot_positions) >= 2:
                toks = toks[dot_positions[0] + 1 :]
            out.append(Episode(ep.ep_id, ep.task_type, ep.regime, ep.hops, toks, ep.target, ep.lure, ep.pair_id, ep.status))
        else:
            out.append(ep)
    return out


def generate_adversarial_topology_suites(seed: int = 808, n_each: int = 80) -> Dict[str, List[Episode]]:
    """Construct adversarial graph topologies NEVER seen during training!"""
    rng = random.Random(seed)
    pool = list(UNSEEN_ENTITIES)
    suites: Dict[str, List[Episode]] = {
        "cycles_insufficient": [],
        "convergent_diamond": [],
        "divergent_diamond_conflict": [],
        "irrelevant_branch_conflict": [],
        "hard_limit_unlinked_alias": [],
        "hard_limit_linked_alias": [],
    }

    for i in range(n_each):
        ents = rng.sample(pool, 10)
        a, b, c, d, y1, y2, u, v, w1, w2 = ents
        q = ["query", ":", a, "causes", "?", "ans", ":"]

        # 1. Cycle with NO goal edge reachable (a in b, b in c, c in a + distractor d causes y1)
        stmts_cyc = [
            ["fact", ":", a, "in", b, "."],
            ["fact", ":", b, "in", c, "."],
            ["fact", ":", c, "in", a, "."],
            ["fact", ":", d, "causes", y1, "."],
        ]
        suites["cycles_insufficient"].append(Episode(
            f"cyc_{i}", "chain", "adv", 3, _shuffle_statements(stmts_cyc, rng) + q, "INSUFFICIENT", status="INSUFFICIENT"
        ))

        # 2. Convergent diamond: TWO paths from a reaching the SAME answer y1 (NOT a contradiction!)
        stmts_conv = [
            ["fact", ":", a, "in", b, "."],
            ["fact", ":", a, "in", c, "."],
            ["fact", ":", b, "causes", y1, "."],
            ["fact", ":", c, "causes", y1, "."],
            ["fact", ":", u, "causes", v, "."],
        ]
        suites["convergent_diamond"].append(Episode(
            f"conv_{i}", "chain", "adv", 2, _shuffle_statements(stmts_conv, rng) + q, y1, status="ANSWERABLE"
        ))

        # 3. Divergent diamond: TWO paths from a reaching DIFFERENT answers y1 vs y2 (CONTRADICTION!)
        stmts_div = [
            ["fact", ":", a, "in", b, "."],
            ["fact", ":", a, "in", c, "."],
            ["fact", ":", b, "causes", y1, "."],
            ["fact", ":", c, "causes", y2, "."],
            ["fact", ":", u, "causes", v, "."],
        ]
        suites["divergent_diamond_conflict"].append(Episode(
            f"div_{i}", "chain", "adv", 2, _shuffle_statements(stmts_div, rng) + q, "CONTRADICTION", status="CONTRADICTION"
        ))

        # 4. Irrelevant-branch contradiction: unqueried entity u has conflicting goals w1 & w2,
        #    while queried entity a cleanly derives y1! Model MUST answer y1, NOT CONTRADICTION!
        stmts_irr = [
            ["fact", ":", a, "in", b, "."],
            ["fact", ":", b, "causes", y1, "."],
            ["fact", ":", u, "causes", w1, "."],
            ["fact", ":", u, "causes", w2, "."],
        ]
        suites["irrelevant_branch_conflict"].append(Episode(
            f"irr_{i}", "chain", "adv", 2, _shuffle_statements(stmts_irr, rng) + q, y1, status="ANSWERABLE"
        ))

        # 5. Hard-Limit Probe: Unlinked surface alias (e.g. "albert_einstein" vs "einstein")
        #    Without an explicit bridge, pure symbol equivariance CANNOT know two strings co-refer!
        alias_full = f"{a}_full"
        stmts_unlinked = [
            ["fact", ":", a, "in", b, "."],
            ["fact", ":", alias_full, "causes", y1, "."],
            ["fact", ":", u, "causes", v, "."],
        ]
        suites["hard_limit_unlinked_alias"].append(Episode(
            f"hl_un_{i}", "chain", "hard_limit", 2, _shuffle_statements(stmts_unlinked, rng) + q, y1, status="ANSWERABLE"
        ))
        # Same problem WITH explicit bridge `b in alias_full` (or `a in alias_full`) -> recovers immediately!
        stmts_linked = [
            ["fact", ":", a, "in", alias_full, "."],
            ["fact", ":", alias_full, "causes", y1, "."],
            ["fact", ":", u, "causes", v, "."],
        ]
        suites["hard_limit_linked_alias"].append(Episode(
            f"hl_lk_{i}", "chain", "hard_limit", 2, _shuffle_statements(stmts_linked, rng) + q, y1, status="ANSWERABLE"
        ))

    return suites


@torch.no_grad()
def analyze_loop_dynamics(
    model: EquivariantTwoStreamLoopedReasoner,
    episodes: List[Episode],
    svocab: StructuralVocab,
    n_loops: int = 8,
    device: str = "cpu",
) -> Dict[str, Dict[str, object]]:
    """Measure loop-step residual deltas & final symbol-slot norms by epistemic status."""
    model.eval()
    s_ids, e_ids, n_ents, lens, _, _ = collate_equivariant(episodes, svocab, device)
    _, _, dyn = model(s_ids, e_ids, n_ents, lens, n_loops=n_loops, return_all_steps=True, return_dynamics=True)
    s_deltas = dyn["s_deltas"].cpu().numpy()       # [N, K]
    v_deltas = dyn["v_deltas"].cpu().numpy()       # [N, K]
    v_norms = dyn["final_v_norms"].cpu().numpy()   # [N, C]

    out = {}
    for status in ["ANSWERABLE", "INSUFFICIENT", "CONTRADICTION"]:
        idxs = [i for i, ep in enumerate(episodes) if ep.status == status]
        if not idxs:
            continue
        out[status] = {
            "count": len(idxs),
            "mean_s_delta_per_step": [round(float(x), 4) for x in s_deltas[idxs].mean(axis=0)],
            "mean_v_delta_per_step": [round(float(x), 4) for x in v_deltas[idxs].mean(axis=0)],
            "mean_final_v_norm_per_slot": [round(float(x), 4) for x in v_norms[idxs].mean(axis=0)],
            "mean_total_v_norm": round(float(np.linalg.norm(v_norms[idxs], axis=-1).mean()), 4),
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arch", type=str, default="v2", choices=["v1", "v2"])
    parser.add_argument("--ckpt", type=str, default="results/exp3/D3b_Equiv_Ephemeral.pt")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--n-groups", type=int, default=900)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="results/exp4")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    fvocab = FixedVocab()
    svocab = StructuralVocab()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.arch == "v2":
        model = DoubleEquivariantLoopedReasoner(len(svocab), d_s=96, d_e=32, n_slots=4, n_heads=4, d_ff=192, default_loops=6)
        ckpt_path = Path(args.ckpt) if "v2" in args.ckpt else out_dir / "SE_ELR_v2.pt"
    else:
        model = EquivariantTwoStreamLoopedReasoner(len(svocab), d_s=96, d_e=32, n_slots=4, n_heads=4, d_ff=192, default_loops=6)
        ckpt_path = Path(args.ckpt)

    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=args.device, weights_only=False)
        model.load_state_dict(ckpt["state_dict"])
        model.to(args.device)
        print(f"Loaded flagship SE-ELR-{args.arch} checkpoint from {ckpt_path}")
    else:
        print(f"Training flagship SE-ELR-{args.arch} ({count_trainable_params(model):,} params) fresh...")
        torch.manual_seed(args.seed)
        tr = generate_paired_relational_episodes(STATIC_ENTITIES + TRAIN_EXTRA_ENTITIES, n_groups=args.n_groups, seed=args.seed + 1)
        train_model(model, tr, True, fvocab, svocab, epochs=args.epochs, lr=3e-3, n_loops=6, device=args.device, seed=args.seed)
        torch.save({"state_dict": model.state_dict(), "args": vars(args)}, ckpt_path)

    results = {}

    # === STRESS S1: Extreme OOD Hop Depth (1..9 hops) x Test-Time Compute K ===
    print("\n=== STRESS S1: OOD Hop Extrapolation x Test-Time Loop Scaling ===")
    hop_grid = {}
    for hop in [1, 2, 3, 4, 5, 6, 7, 8, 9]:
        eps_h = generate_paired_relational_episodes(
            UNSEEN_ENTITIES, n_groups=60, hop_range=(hop, hop), distractor_range=(1, 2),
            seed=1000 + hop, regime=f"hop{hop}", include_negation=False
        )
        row_h = {}
        for K in [4, 6, 8, 10, 12, 16]:
            r = evaluate_episodes(model, eps_h, True, fvocab, svocab, n_loops=K, device=args.device)
            row_h[f"K={K}"] = round(r["acc"], 4)
        hop_grid[f"hop_{hop}"] = row_h
        print(f"  hop={hop} | " + " | ".join(f"{k}: {v*100:5.1f}%" for k, v in row_h.items()))
    results["stress_s1_hop_x_K"] = hop_grid

    # === STRESS S2: Heavy Distractor Flooding ===
    print("\n=== STRESS S2: Heavy Distractor Flooding (2-3 hop chains, 1..14 distractors) ===")
    dist_grid = {}
    for nd in [1, 3, 6, 10, 14]:
        eps_d = generate_paired_relational_episodes(
            UNSEEN_ENTITIES, n_groups=80, hop_range=(2, 3), distractor_range=(nd, nd),
            seed=2000 + nd, regime=f"dist{nd}", include_negation=False
        )
        r6 = evaluate_episodes(model, eps_d, True, fvocab, svocab, n_loops=6, device=args.device)
        r10 = evaluate_episodes(model, eps_d, True, fvocab, svocab, n_loops=10, device=args.device)
        dist_grid[f"dist_{nd}"] = {
            "K6_acc": round(r6["acc"], 4), "K6_trip": round(r6.get("triplet_exact_acc", 0.0), 4),
            "K10_acc": round(r10["acc"], 4), "K10_trip": round(r10.get("triplet_exact_acc", 0.0), 4),
        }
        print(f"  distractors={nd:2d} | K=6: acc={r6['acc']*100:5.1f}% (trip={r6.get('triplet_exact_acc',0)*100:4.1f}%) | K=10: acc={r10['acc']*100:5.1f}%")
    results["stress_s2_distractors"] = dist_grid

    # === STRESS S3 & S5: Adversarial Graph Topologies & Hard-Limit Probe ===
    print("\n=== STRESS S3 & S5: Adversarial Topologies & Hard-Limit Probe ===")
    adv_suites = generate_adversarial_topology_suites(seed=808, n_each=80)
    adv_res = {}
    for sname, seps in adv_suites.items():
        r6 = evaluate_episodes(model, seps, True, fvocab, svocab, n_loops=6, device=args.device)
        r10 = evaluate_episodes(model, seps, True, fvocab, svocab, n_loops=10, device=args.device)
        # Also inspect prediction breakdown on hard_limit_unlinked_alias & irrelevant_branch_conflict!
        adv_res[sname] = {"K6_acc": round(r6["acc"], 4), "K10_acc": round(r10["acc"], 4)}
        print(f"  {sname:30s} | K=6: {r6['acc']*100:5.1f}% | K=10: {r10['acc']*100:5.1f}%")
    results["stress_s3_s5_adversarial"] = adv_res

    # === STRESS S4: Internal Fixed-Point Loop Dynamics ===
    print("\n=== STRESS S4: Fixed-Point Loop Dynamics (Norm & Residual Separation) ===")
    dyn_eps = generate_paired_relational_episodes(
        UNSEEN_ENTITIES, n_groups=80, hop_range=(2, 4), distractor_range=(1, 2), seed=3000, include_negation=False
    )
    dyn_stats = analyze_loop_dynamics(model, dyn_eps, svocab, n_loops=8, device=args.device)
    for st, info in dyn_stats.items():
        print(f"  {st:14s} | total ||V||={info['mean_total_v_norm']:.3f} | v_delta={info['mean_v_delta_per_step']}")
    results["stress_s4_dynamics"] = dyn_stats

    # === CONTROLLED ABLATIONS ===
    print("\n=== ABLATIONS: Isolating Every Ingredient of SE-ELR-Equiv ===")
    tr_full = generate_paired_relational_episodes(
        STATIC_ENTITIES + TRAIN_EXTRA_ENTITIES, n_groups=args.n_groups, hop_range=(1, 4), distractor_range=(1, 3), seed=args.seed + 1
    )
    tr_shortcut = generate_shortcut_unpaired_data(STATIC_ENTITIES + TRAIN_EXTRA_ENTITIES, n_groups=args.n_groups, seed=args.seed + 1)
    ev_unseen = generate_paired_relational_episodes(UNSEEN_ENTITIES, n_groups=120, hop_range=(1, 4), distractor_range=(1, 3), seed=903)
    ev_ood = generate_paired_relational_episodes(UNSEEN_ENTITIES, n_groups=100, hop_range=(5, 7), distractor_range=(1, 3), seed=904, include_negation=False)

    base_cls = DoubleEquivariantLoopedReasoner if args.arch == "v2" else EquivariantTwoStreamLoopedReasoner
    ablations = [
        ("Abl_NoLoop_K1", lambda: base_cls(len(svocab), d_s=96, d_e=32, n_slots=4, n_heads=4, d_ff=192, default_loops=1), tr_full, 1, True),
        ("Abl_NoGramInvariants", lambda: make_no_gram_model(svocab, arch=args.arch, d_s=96, d_e=32, n_slots=4, n_heads=4, d_ff=192, default_loops=6), tr_full, 6, True),
        ("Abl_NoDeepSupervision", lambda: base_cls(len(svocab), d_s=96, d_e=32, n_slots=4, n_heads=4, d_ff=192, default_loops=6), tr_full, 6, False),
        ("Abl_ShortcutUnpairedData", lambda: base_cls(len(svocab), d_s=96, d_e=32, n_slots=4, n_heads=4, d_ff=192, default_loops=6), tr_shortcut, 6, True),
    ]
    results["arch"] = args.arch

    abl_res = []
    for aname, ctor, tr_d, k_tr, deep_sup in ablations:
        print(f"\n  Training ablation: {aname}...")
        torch.manual_seed(args.seed)
        am = ctor()
        train_model(
            am, tr_d, True, fvocab, svocab,
            epochs=args.epochs, batch_size=64, lr=3e-3, n_loops=k_tr,
            deep_supervision=deep_sup, device=args.device, seed=args.seed, verbose=False,
        )
        r_un = evaluate_episodes(am, ev_unseen, True, fvocab, svocab, n_loops=k_tr, device=args.device)
        r_ood = evaluate_episodes(am, ev_ood, True, fvocab, svocab, n_loops=10 if k_tr > 1 else 1, device=args.device)
        row = {
            "name": aname,
            "Unseen_acc": round(r_un["acc"], 4),
            "Unseen_triplet": round(r_un.get("triplet_exact_acc", 0.0), 4),
            "Unseen_ans": round(r_un.get("acc_answerable", 0.0), 4),
            "Unseen_ins": round(r_un.get("acc_insufficient", 0.0), 4),
            "Unseen_con": round(r_un.get("acc_contradiction", 0.0), 4),
            "OOD_5to7_acc": round(r_ood["acc"], 4),
        }
        abl_res.append(row)
        print(
            f"  [{aname:25s}] Unseen={row['Unseen_acc']*100:5.1f}% (trip={row['Unseen_triplet']*100:4.1f}%, "
            f"ans={row['Unseen_ans']*100:4.1f}%, ins={row['Unseen_ins']*100:4.1f}%, con={row['Unseen_con']*100:4.1f}%) | "
            f"OOD_5to7={row['OOD_5to7_acc']*100:5.1f}%"
        )
    results["ablations"] = abl_res

    out_path = out_dir / "exp4_results.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Exp 4 stress tests & ablations -> {out_path}")


if __name__ == "__main__":
    main()
