#!/usr/bin/env python3
"""Experiment 9 (Phase-2 Advance 3): Unified Four-Logic Zero-Knowledge Reasoner!

Proves SE-ELR-v3 (~108K params, 0.00 bits world knowledge) is a general multi-paradigm
reasoning engine — NOT a one-trick chain follower — by training ONE single model jointly on
FOUR distinct formal logics, ALL with exact paired ANSWERABLE / INSUFFICIENT / CONTRADICTION
triplets and evaluated on 100% UNSEEN OOV entities:

  1. Multi-Hop Relational Composition + DAGs (`e0 in e1 . e1 causes y`)
  2. Disjunctive Elimination with Negation (`either A or B has P . not A has P`)
  3. Transitive Strict Ordering & Cycle Contradictions
       (`A above B . B above C .` -> `query : larger A C ?` -> `A`;
        incomparable pair -> `INSUFFICIENT`; cyclic `A above B . B above C . C above A` -> `CONTRADICTION`!)
  4. Conjunctive AND-Gate Prerequisites
       (`if A has P and A has Q then A triggers Y . fact : A has P . fact : A has Q .` -> `Y`;
        missing either P or Q -> `INSUFFICIENT`; conflicting triggers Y1 vs Y2 -> `CONTRADICTION`!)

Compares against a 1.3M StandardCausalLM trained on the exact same unified 4-logic dataset!
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import List, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from zkr.benchmarks.formal_worlds import (
    Episode,
    PROPERTIES,
    STATIC_ENTITIES,
    TRAIN_EXTRA_ENTITIES,
    UNSEEN_ENTITIES,
    _shuffle_statements,
    generate_paired_relational_episodes,
)
from zkr.denovo.models import StandardCausalLM
from zkr.denovo.models_v3 import SEELRv3Reasoner
from zkr.denovo.train_eval import count_trainable_params, evaluate_episodes, train_model


FOUR_LOGIC_STRUCT_TOKENS = [
    "<pad>", "<bos>", "<eos>", "<unk>", "INSUFFICIENT", "CONTRADICTION", "<ENT>",
    "fact", ":", ".", "query", "?", "ans", "who", "larger", "vs",
    "in", "above", "causes", "beats", "either", "or", "not", "has",
    "if", "and", "then", "triggers", "rule",
] + list(PROPERTIES)


class FourLogicStructVocab:
    def __init__(self):
        self.tokens = list(dict.fromkeys(FOUR_LOGIC_STRUCT_TOKENS))
        self.tok2id = {t: i for i, t in enumerate(self.tokens)}
        self.pad_id = self.tok2id["<pad>"]
        self.ent_id = self.tok2id["<ENT>"]
        self.structural_set = set(self.tokens) - {"<ENT>"}

    def __len__(self) -> int:
        return len(self.tokens)

    def is_entity(self, tok: str) -> bool:
        return tok not in self.structural_set


class FourLogicFixedVocab:
    def __init__(self, all_entities: Sequence[str]):
        self.tokens = list(dict.fromkeys(FOUR_LOGIC_STRUCT_TOKENS + list(all_entities)))
        self.tok2id = {t: i for i, t in enumerate(self.tokens)}
        self.id2tok = {i: t for i, t in enumerate(self.tokens)}
        self.pad_id = self.tok2id["<pad>"]
        self.unk_id = self.tok2id["<unk>"]

    def __len__(self) -> int:
        return len(self.tokens)

    def encode(self, toks: Sequence[str]) -> List[int]:
        return [self.tok2id.get(t, self.unk_id) for t in toks]


def generate_transitive_order_episodes(entity_pool: Sequence[str], n_groups: int, seed: int = 101) -> List[Episode]:
    """Logic 3: Strict transitive ordering (A above B above C above D) with randomized query order
    (larger X vs Y ? -> X or Y), incomparable pairs (INSUFFICIENT), and strict cycles (CONTRADICTION)."""
    rng = random.Random(seed)
    pool = list(entity_pool)
    out: List[Episode] = []
    for g in range(n_groups):
        hops = rng.randint(1, 3)  # chain length 2..4 nodes
        ents = rng.sample(pool, hops + 5)
        chain = ents[: hops + 1]  # chain[0] > chain[1] > ... > chain[-1]
        d1, d2, d3, d4 = ents[hops + 1 : hops + 5]
        # Randomize presentation order in query (larger hi vs lo OR larger lo vs hi -> answer is ALWAYS hi!)
        hi, lo = chain[0], chain[-1]
        q_pair = [hi, "vs", lo] if rng.random() < 0.5 else [lo, "vs", hi]
        q = ["query", ":", "larger"] + q_pair + ["?", "ans", ":"]
        pid = f"ord_{g:04d}"

        edges = [["fact", ":", chain[i], "above", chain[i + 1], "."] for i in range(hops)]
        dist = [["fact", ":", d1, "above", d2, "."], ["fact", ":", d3, "above", d4, "."]]

        # 1. ANSWERABLE
        out.append(Episode(f"{pid}_ans", "order", "four_logic", hops, _shuffle_statements(edges + dist, rng) + q, hi, pair_id=pid, status="ANSWERABLE"))

        # 2. INSUFFICIENT (drop one bridge edge and replace with unrelated above edge -> hi and lo incomparable!)
        drop_i = rng.randrange(len(edges))
        broken = [e for idx, e in enumerate(edges) if idx != drop_i] + [["fact", ":", d2, "above", d3, "."]]
        out.append(Episode(f"{pid}_ins", "order", "four_logic", hops, _shuffle_statements(broken + dist, rng) + q, "INSUFFICIENT", pair_id=pid, status="INSUFFICIENT"))

        # 3. CONTRADICTION (close a strict cycle lo above hi!)
        cyc = list(edges) + [["fact", ":", lo, "above", hi, "."]]
        out.append(Episode(f"{pid}_con", "order", "four_logic", hops, _shuffle_statements(cyc + dist[:1], rng) + q, "CONTRADICTION", pair_id=pid, status="CONTRADICTION"))
    return out


def generate_conjunctive_and_episodes(entity_pool: Sequence[str], n_groups: int, seed: int = 202) -> List[Episode]:
    """Logic 4: Conjunctive AND-Gate Prerequisites!
      `rule : if X has P1 and X has P2 then X triggers Y .`
      - ANSWERABLE: BOTH `fact : X has P1 .` AND `fact : X has P2 .` present (plus distractors) -> Y!
      - INSUFFICIENT: ONE prerequisite missing (replaced by another entity having that property!) -> INSUFFICIENT!
      - CONTRADICTION: BOTH P1 and P2 present AND a second rule triggers conflicting Y_alt -> CONTRADICTION!
    """
    rng = random.Random(seed)
    pool = list(entity_pool)
    out: List[Episode] = []
    for g in range(n_groups):
        x, y1, y2, u, v, w = rng.sample(pool, 6)
        p1, p2, p3, p4 = rng.sample(PROPERTIES, 4)
        q = ["query", ":", x, "triggers", "?", "ans", ":"]
        pid = f"and_{g:04d}"

        rule_main = ["rule", ":", "if", x, "has", p1, "and", x, "has", p2, "then", x, "triggers", y1, "."]
        rule_dist = ["rule", ":", "if", u, "has", p3, "and", u, "has", p4, "then", u, "triggers", v, "."]
        dist_facts = [["fact", ":", u, "has", p3, "."], ["fact", ":", u, "has", p4, "."]]

        # 1. ANSWERABLE (both p1 & p2 hold for x!)
        ans_stmts = [rule_main, rule_dist, ["fact", ":", x, "has", p1, "."], ["fact", ":", x, "has", p2, "."]] + dist_facts
        out.append(Episode(f"{pid}_ans", "and_gate", "four_logic", 2, _shuffle_statements(ans_stmts, rng) + q, y1, pair_id=pid, status="ANSWERABLE"))

        # 2. INSUFFICIENT (drop p1 or p2 for x, give it to unrelated entity w -> exact same length & properties!)
        drop_first = rng.random() < 0.5
        f_keep = ["fact", ":", x, "has", p2 if drop_first else p1, "."]
        f_miss = ["fact", ":", w, "has", p1 if drop_first else p2, "."]
        ins_stmts = [rule_main, rule_dist, f_keep, f_miss] + dist_facts
        out.append(Episode(f"{pid}_ins", "and_gate", "four_logic", 2, _shuffle_statements(ins_stmts, rng) + q, "INSUFFICIENT", pair_id=pid, status="INSUFFICIENT"))

        # 3. CONTRADICTION (both p1 & p2 hold for x AND conflicting rule triggers y2!)
        rule_con = ["rule", ":", "if", x, "has", p1, "and", x, "has", p2, "then", x, "triggers", y2, "."]
        con_stmts = [rule_main, rule_con, ["fact", ":", x, "has", p1, "."], ["fact", ":", x, "has", p2, "."]] + dist_facts[:1]
        out.append(Episode(f"{pid}_con", "and_gate", "four_logic", 2, _shuffle_statements(con_stmts, rng) + q, "CONTRADICTION", pair_id=pid, status="CONTRADICTION"))
    return out


def build_four_logic_mix(entity_pool: Sequence[str], n_per_logic: int, seed: int) -> dict:
    chains_and_neg = generate_paired_relational_episodes(
        entity_pool, n_groups=n_per_logic * 2, hop_range=(1, 4), distractor_range=(1, 3),
        seed=seed, regime="four_logic", include_conflict=True, include_negation=True, hard_distractors=True,
    )
    chains = [e for e in chains_and_neg if e.task_type == "chain"]
    negs = [e for e in chains_and_neg if e.task_type == "negation"]
    orders = generate_transitive_order_episodes(entity_pool, n_groups=n_per_logic, seed=seed + 11)
    and_gates = generate_conjunctive_and_episodes(entity_pool, n_groups=n_per_logic, seed=seed + 22)
    return {"chain": chains, "negation": negs, "order": orders, "and_gate": and_gates, "all": chains + negs + orders + and_gates}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--n-per-logic", type=int, default=260)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="results/exp9")
    parser.add_argument("--only", nargs="+", default=None)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    svocab = FourLogicStructVocab()
    fvocab = FourLogicFixedVocab(STATIC_ENTITIES + TRAIN_EXTRA_ENTITIES + UNSEEN_ENTITIES)
    tr_mix = build_four_logic_mix(STATIC_ENTITIES + TRAIN_EXTRA_ENTITIES, n_per_logic=args.n_per_logic, seed=args.seed)
    ev_mix = build_four_logic_mix(UNSEEN_ENTITIES, n_per_logic=100, seed=args.seed + 500)
    print(f"Unified 4-Logic Train: {len(tr_mix['all'])} eps | Unseen Eval: {len(ev_mix['all'])} eps "
          f"(chain={len(ev_mix['chain'])}, neg={len(ev_mix['negation'])}, order={len(ev_mix['order'])}, and={len(ev_mix['and_gate'])})")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "exp9_four_logic_results.json"
    existing = json.loads(out_path.read_text()) if out_path.exists() else []
    by_name = {r["name"]: r for r in existing}

    specs = [
        ("Dense_FourLogic_Baseline", False, 2e-3),
        ("SE_ELR_v3_FourLogic_Unified", True, 3e-3),
    ]
    if args.only:
        specs = [s for s in specs if s[0] in set(args.only)]

    for name, is_eq, lr in specs:
        print(f"\n{'='*80}\nTraining {name}...\n{'='*80}")
        torch.manual_seed(args.seed)
        if is_eq:
            model = SEELRv3Reasoner(len(svocab), d_s=96, d_e=48, n_slots=4, n_heads=4, d_ff=192, default_loops=6, bidirectional=True)
            eq_diff = model.verify_equivariance(device="cpu")
            print(f"Params: {count_trainable_params(model):,} | Exact O(d_e) equivariance diff = {eq_diff:.2e}")
        else:
            model = StandardCausalLM(len(fvocab), d_model=128, n_layers=6, n_heads=4, d_ff=512, max_len=256)
            eq_diff = None
            print(f"Params: {count_trainable_params(model):,}")

        t0 = time.time()
        train_model(
            model, tr_mix["all"], is_equivariant=is_eq, fvocab=fvocab, svocab=svocab,
            epochs=args.epochs, batch_size=64, lr=lr, n_loops=6,
            deep_supervision=is_eq, random_loop_range=(5, 8) if is_eq else None,
            fp_loss_weight=0.05 if is_eq else 0.0, device=args.device, seed=args.seed, verbose=True,
        )
        row = {
            "name": name,
            "params": count_trainable_params(model),
            "K_entity_bits": 0.0 if is_eq else None,
            "equivariance_diff": eq_diff,
            "train_s": round(time.time() - t0, 1),
        }
        for lk in ["chain", "negation", "order", "and_gate", "all"]:
            r = evaluate_episodes(model, ev_mix[lk], is_eq, fvocab, svocab, n_loops=6, device=args.device)
            row[f"{lk}_acc"] = round(r["acc"], 4)
            row[f"{lk}_triplet"] = round(r.get("triplet_exact_acc", 0.0), 4)
        by_name[name] = row
        out_path.write_text(json.dumps(list(by_name.values()), indent=2))
        print(
            f"SUMMARY [{name:28s}] Params={row['params']/1e3:6.1f}K | "
            f"Chain={row['chain_acc']*100:5.1f}% | Neg={row['negation_acc']*100:5.1f}% | "
            f"Order={row['order_acc']*100:5.1f}% | AND-Gate={row['and_gate_acc']*100:5.1f}% | "
            f"OVERALL={row['all_acc']*100:5.1f}% (trip={row['all_triplet']*100:4.1f}%)"
        )
        if is_eq:
            torch.save({"state_dict": model.state_dict(), "row": row}, out_dir / f"{name}.pt")

    print(f"\nSaved Exp 9 -> {out_path}")


if __name__ == "__main__":
    main()
