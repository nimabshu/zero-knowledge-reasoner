#!/usr/bin/env python3
"""Experiment 6 (Track 2 -> Natural Language Scaling): Does SE-ELR-Equiv work on messy,
varied Natural-Language English prose — including passive/reversed syntax, multi-template
paraphrases, and strictly held-out unseen English phrasing — with ZERO parser & 0.00 bits
of entity world knowledge?

Compares:
  - StandardCausalLM (fixed vocab, ~1.2M params) trained on static-world English prose
  - SE-ELR-Equiv (Two-Stream O(d_e)-Equivariant Looped, ~140K params) with a closed ~110-word
    English structural vocabulary and ephemeral orthonormal binding for ALL open-class entity nouns!
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
import torch.nn.functional as F

from zkr.benchmarks.formal_worlds import (
    Episode,
    STATIC_CHAINS,
    STATIC_ENTITIES,
    TRAIN_EXTRA_ENTITIES,
    UNSEEN_ENTITIES,
)
from zkr.denovo.models import (
    EquivariantTwoStreamLoopedReasoner,
    StandardCausalLM,
)
from zkr.denovo.models_v2 import DoubleEquivariantLoopedReasoner
from zkr.denovo.train_eval import count_trainable_params


# Closed-class English structural vocabulary (~95 words — NO entity nouns at all!)
NL_STRUCTURAL_WORDS = [
    "<pad>", "<bos>", "<eos>", "<unk>", "INSUFFICIENT", "CONTRADICTION", "<ENT>",
    ".", ",", "?", ":", ";",
    "the", "a", "an", "of", "in", "within", "inside", "under", "to", "by", "from", "for", "with", "on", "at",
    "is", "are", "was", "were", "lies", "sits", "belongs", "falls", "resides", "rests", "stands",
    "located", "situated", "contained", "placed", "found", "part", "member", "region", "domain", "area",
    "causes", "triggers", "produces", "creates", "generates", "leads", "results", "yields", "drives",
    "caused", "triggered", "produced", "created", "driven", "linked",
    "either", "or", "not", "false", "neither", "nor", "only", "both", "if", "then", "every", "all",
    "has", "holds", "possesses", "carries", "lacks", "without", "it", "that", "which", "who", "what", "where",
    "does", "do", "must", "can", "based", "strictly", "given", "facts", "passage", "question", "answer",
    "ultimately", "directly", "finally", "outcome", "effect", "property", "feature", "true", "indeed",
    "red", "cold", "fast", "solid", "hollow", "loud", "bright", "heavy",
]


class NLStructuralVocab:
    def __init__(self):
        self.tokens = list(dict.fromkeys(NL_STRUCTURAL_WORDS))
        self.tok2id = {t: i for i, t in enumerate(self.tokens)}
        self.pad_id = self.tok2id["<pad>"]
        self.ent_id = self.tok2id["<ENT>"]
        self.structural_set = set(self.tokens) - {"<ENT>"}

    def __len__(self) -> int:
        return len(self.tokens)

    def is_entity(self, tok: str) -> bool:
        return tok not in self.structural_set


class NLFixedVocab:
    def __init__(self, extra_entities: Sequence[str]):
        self.tokens = list(dict.fromkeys(NL_STRUCTURAL_WORDS + list(extra_entities)))
        self.tok2id = {t: i for i, t in enumerate(self.tokens)}
        self.id2tok = {i: t for i, t in enumerate(self.tokens)}
        self.pad_id = self.tok2id["<pad>"]
        self.unk_id = self.tok2id["<unk>"]

    def __len__(self) -> int:
        return len(self.tokens)

    def encode(self, toks: Sequence[str]) -> List[int]:
        return [self.tok2id.get(t, self.unk_id) for t in toks]


# Diverse English phrasing templates (including PASSIVE / REVERSED argument order!)
CHAIN_TEMPLATES_TRAIN = [
    lambda u, v: [u, "is", "located", "within", v, "."],
    lambda u, v: [u, "lies", "inside", v, "."],
    lambda u, v: [u, "belongs", "to", "the", "region", "of", v, "."],
    lambda u, v: [v, "is", "the", "area", "that", "holds", u, "."],  # REVERSED order!
]

CHAIN_TEMPLATES_UNSEEN = [
    lambda u, v: [u, "resides", "under", "the", "domain", "of", v, "."],
    lambda u, v: [u, "is", "contained", "in", v, "."],
    lambda u, v: [u, "sits", "within", "the", "region", "of", v, "."],
]

GOAL_TEMPLATES_TRAIN = [
    lambda u, v: [u, "directly", "triggers", v, "."],
    lambda u, v: [u, "leads", "to", v, "."],
    lambda u, v: [v, "is", "triggered", "by", u, "."],  # PASSIVE REVERSED order!
    lambda u, v: [u, "produces", "the", "effect", v, "."],
]

GOAL_TEMPLATES_UNSEEN = [
    lambda u, v: [u, "ultimately", "causes", v, "."],
    lambda u, v: [v, "is", "produced", "by", u, "."],  # UNSEEN PASSIVE REVERSED!
    lambda u, v: [u, "yields", "the", "outcome", v, "."],
]

QUERY_TEMPLATES_TRAIN = [
    lambda x: ["question", ":", "what", "does", x, "ultimately", "trigger", "?", "answer", ":"],
    lambda x: ["question", ":", "based", "strictly", "on", "the", "passage", ",", "what", "effect", "does", x, "produce", "?", "answer", ":"],
]

QUERY_TEMPLATES_UNSEEN = [
    lambda x: ["question", ":", "what", "outcome", "does", x, "finally", "cause", "?", "answer", ":"],
    lambda x: ["question", ":", "based", "on", "the", "given", "facts", ",", "what", "is", "triggered", "by", x, "?", "answer", ":"],
]

UNSEEN_REAL_ENTITIES = [
    "einstein", "newton", "darwin", "curie", "galileo", "tesla", "edison", "fleming",
    "mercury", "jupiter", "saturn", "neptune", "amazon", "danube", "everest", "pacific",
    "hamlet", "odyssey", "orwell", "homer", "dante", "mozart", "chopin", "vivaldi",
    "copper", "silver", "cobalt", "nickel", "oxygen", "helium", "carbon", "sodium",
]


def generate_nl_episodes(
    entity_pool: Sequence[str],
    n_groups: int,
    hop_range: Tuple[int, int] = (1, 4),
    distractor_range: Tuple[int, int] = (1, 2),
    use_unseen_templates: bool = False,
    seed: int = 42,
    regime: str = "nl_train",
) -> List[Episode]:
    rng = random.Random(seed)
    pool = list(entity_pool)
    c_tmpls = CHAIN_TEMPLATES_UNSEEN if use_unseen_templates else CHAIN_TEMPLATES_TRAIN
    g_tmpls = GOAL_TEMPLATES_UNSEEN if use_unseen_templates else GOAL_TEMPLATES_TRAIN
    q_tmpls = QUERY_TEMPLATES_UNSEEN if use_unseen_templates else QUERY_TEMPLATES_TRAIN
    episodes: List[Episode] = []

    for g in range(n_groups):
        hops = rng.randint(hop_range[0], hop_range[1])
        n_dist = rng.randint(distractor_range[0], distractor_range[1])
        sampled = rng.sample(pool, min(len(pool), hops + 2 + 2 * n_dist + 4))
        chain = sampled[:hops]
        y_true = sampled[hops]
        y_alt = sampled[hops + 1]
        rem = sampled[hops + 2 :]

        path_sents = []
        for i in range(hops - 1):
            path_sents.append(rng.choice(c_tmpls)(chain[i], chain[i + 1]))
        path_sents.append(rng.choice(g_tmpls)(chain[-1], y_true))

        dist_sents = []
        ptr = 0
        for d in range(n_dist):
            u, v = rem[ptr % len(rem)], rem[(ptr + 1) % len(rem)]
            if u == v:
                v = rem[(ptr + 2) % len(rem)]
            ptr += 2
            tmpl = rng.choice(g_tmpls) if d == 0 else rng.choice(c_tmpls)
            dist_sents.append(tmpl(u, v))

        q_toks = rng.choice(q_tmpls)(chain[0])
        pid = f"{regime}_g{g:04d}"

        def _pack(sents):
            s = list(sents)
            rng.shuffle(s)
            out = ["passage", ":"]
            for sent in s:
                out.extend(sent)
            return out + q_toks

        # 1. ANSWERABLE
        episodes.append(Episode(f"{pid}_ans", "nl_chain", regime, hops, _pack(path_sents + dist_sents), y_true, pair_id=pid, status="ANSWERABLE"))
        # 2. INSUFFICIENT (replace 1 load-bearing sentence with same-type distractor sentence!)
        drop_i = rng.randrange(len(path_sents))
        u_r, v_r = rem[ptr % len(rem)], rem[(ptr + 1) % len(rem)]
        if u_r == v_r:
            v_r = rem[(ptr + 2) % len(rem)]
        rep_sent = rng.choice(g_tmpls)(u_r, v_r) if drop_i == len(path_sents) - 1 else rng.choice(c_tmpls)(u_r, v_r)
        broken = [s for idx, s in enumerate(path_sents) if idx != drop_i] + [rep_sent]
        episodes.append(Episode(f"{pid}_ins", "nl_chain", regime, hops, _pack(broken + dist_sents), "INSUFFICIENT", pair_id=pid, status="INSUFFICIENT"))
        # 3. CONTRADICTION
        con_node = chain[-1] if rng.random() < 0.7 else rng.choice(chain)
        con_sents = list(path_sents) + [rng.choice(g_tmpls)(con_node, y_alt)]
        episodes.append(Episode(f"{pid}_con", "nl_chain", regime, hops, _pack(con_sents + dist_sents[:1]), "CONTRADICTION", pair_id=pid, status="CONTRADICTION"))

    return episodes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--n-groups", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="results/exp6")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    svocab = NLStructuralVocab()
    all_ents = STATIC_ENTITIES + TRAIN_EXTRA_ENTITIES + UNSEEN_ENTITIES + UNSEEN_REAL_ENTITIES
    fvocab = NLFixedVocab(all_ents)

    train_eps = generate_nl_episodes(
        STATIC_ENTITIES + TRAIN_EXTRA_ENTITIES, n_groups=args.n_groups, hop_range=(1, 4),
        use_unseen_templates=False, seed=args.seed, regime="nl_train"
    )
    ev_seen_tmpl_unseen_ent = generate_nl_episodes(
        UNSEEN_REAL_ENTITIES, n_groups=100, hop_range=(1, 4),
        use_unseen_templates=False, seed=args.seed + 100, regime="unseen_ent"
    )
    ev_unseen_tmpl_unseen_ent = generate_nl_episodes(
        UNSEEN_REAL_ENTITIES, n_groups=100, hop_range=(1, 4),
        use_unseen_templates=True, seed=args.seed + 200, regime="unseen_tmpl_and_ent"
    )
    ev_ood_depth_nl = generate_nl_episodes(
        UNSEEN_REAL_ENTITIES, n_groups=80, hop_range=(5, 6),
        use_unseen_templates=False, seed=args.seed + 300, regime="nl_ood_depth"
    )

    # Local train/eval helpers using our NL vocabs
    from zkr.denovo.train_eval import evaluate_episodes, train_model

    print(f"\n{'='*80}\nEXP 6: Natural-Language Varied-Prose & Passive-Syntax Test of SE-ELR-Equiv\n{'='*80}")
    print(f"Structural vocab size: {len(svocab)} words | Train episodes: {len(train_eps)}")

    results = []
    for name, ctor, is_eq, lr in [
        ("Dense_NL_FixedVocab", lambda: StandardCausalLM(len(fvocab), d_model=128, n_layers=6, n_heads=4, d_ff=512, max_len=320), False, 2e-3),
        ("SE_ELR_v1_NL", lambda: EquivariantTwoStreamLoopedReasoner(len(svocab), d_s=96, d_e=32, n_slots=4, n_heads=4, d_ff=192, max_len=320, default_loops=6), True, 3e-3),
        ("SE_ELR_v2_DoubleEquiv_NL", lambda: DoubleEquivariantLoopedReasoner(len(svocab), d_s=96, d_e=32, n_slots=4, n_heads=4, d_ff=192, default_loops=6), True, 3e-3),
    ]:
        print(f"\nTraining {name}...")
        torch.manual_seed(args.seed)
        model = ctor()
        n_params = count_trainable_params(model)
        t0 = time.time()
        train_model(
            model, train_eps, is_equivariant=is_eq, fvocab=fvocab, svocab=svocab,
            epochs=args.epochs, batch_size=64, lr=lr, n_loops=6, deep_supervision=True,
            device=args.device, seed=args.seed, verbose=True,
        )
        r_ent = evaluate_episodes(model, ev_seen_tmpl_unseen_ent, is_eq, fvocab, svocab, n_loops=6, device=args.device)
        r_tmpl = evaluate_episodes(model, ev_unseen_tmpl_unseen_ent, is_eq, fvocab, svocab, n_loops=6, device=args.device)
        r_ood6 = evaluate_episodes(model, ev_ood_depth_nl, is_eq, fvocab, svocab, n_loops=6, device=args.device)
        r_ood10 = evaluate_episodes(model, ev_ood_depth_nl, is_eq, fvocab, svocab, n_loops=10, device=args.device)

        row = {
            "name": name,
            "params": n_params,
            "train_s": round(time.time() - t0, 1),
            "unseen_real_ent_acc": round(r_ent["acc"], 4),
            "unseen_real_ent_triplet": round(r_ent.get("triplet_exact_acc", 0.0), 4),
            "unseen_paraphrase_acc": round(r_tmpl["acc"], 4),
            "unseen_paraphrase_triplet": round(r_tmpl.get("triplet_exact_acc", 0.0), 4),
            "ood_5to6_K6_acc": round(r_ood6["acc"], 4),
            "ood_5to6_K10_acc": round(r_ood10["acc"], 4),
        }
        results.append(row)
        print(
            f"SUMMARY [{name:22s}] Params={n_params/1e3:6.1f}K | "
            f"UnseenRealEnt={row['unseen_real_ent_acc']*100:5.1f}% (trip={row['unseen_real_ent_triplet']*100:4.1f}%) | "
            f"UnseenParaphrase={row['unseen_paraphrase_acc']*100:5.1f}% (trip={row['unseen_paraphrase_triplet']*100:4.1f}%) | "
            f"OOD5-6(K6->K10)={row['ood_5to6_K6_acc']*100:4.1f}%->{row['ood_5to6_K10_acc']*100:4.1f}%"
        )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "exp6_nl_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Exp 6 NL results -> {out_dir / 'exp6_nl_results.json'}")


if __name__ == "__main__":
    main()
