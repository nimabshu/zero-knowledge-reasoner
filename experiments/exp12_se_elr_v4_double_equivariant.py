#!/usr/bin/env python3
"""Experiment 12 (Track 2 Frontier Breakthrough — Directly Synthesizing Papers #1, #4, #7, #11, #12):
`SE-ELR-v4`: Triple-Equivariant (`O(d_e) x O(d_r) x Z`) Zero-Knowledge Reasoner over BOTH
Unseen Entities AND Brand-New Invented Relations + Deep-Loop Stability (`K=4..24`) +
Omega(log L) Margin Anti-Dilution & Coherence-Gated `Eq-qTTT`!

Directly tests four frontier hypotheses:
  1. Double Equivariance in O(T^2) Time (Paper #7 `2302.01313` + Paper #1 ICML 2026 `2601.23169`):
     Can a single ~145K-param Transformer with exact O(d_e) x O(d_r) x Z symmetry (0.00 bits of
     entity memory AND 0.00 bits of relation-name memorization!) execute brand-new INVENTED
     relational rules (`blorps`, `zinks`, `quuxes`, `snarfs`...) defined purely in-context over
     100% unseen real-world entities (`Einstein`, `Curie`, `Tokyo`...), while both an entity-only
     equivariant model (`SE-ELR-v3`) and a 1.3M Dense Transformer collapse on novel relations?
  2. Persistent-Input Convex Equilibrium Loop (Paper #12 Dec 2026 `2612.21644` §3.2-3.3):
     Does replacing `SE-ELR-v3`'s shrinking `retain_s * s` with persistent-input convex gating
     + depth-randomized training (`K in {4, 6, 8}`) completely eliminate `SE-ELR-v3`'s `K=14/20`
     zero-collapse, staying rock-solid all the way to `K = 24`?
  3. OOD Depth Extrapolation with Invented Relations (5-7 Hops, 100% unseen entities & relations!):
     Can `SE-ELR-v4` extrapolate from 1-4 hop training to 5-7 hop chains over novel invented rules?
  4. Score Dilution Defense & Coherence-Gated `Eq-qTTT` (Paper #11 ICLR 2026 `2512.13898`):
     How does explicit Omega(log L) symbol-match margin scaling + optional 3-step coherence-gated
     unsupervised `Eq-qTTT` perform under extreme distractor flooding (`dist = 2, 6, 10, 14, 18`)?
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from zkr.denovo.models_v3 import SEELRv3Reasoner
from zkr.denovo.models_v4 import SEELRv4DoubleEquivariantReasoner
from zkr.denovo.train_eval import count_trainable_params


# Pure logical glue vocabulary — ZERO entities AND ZERO relation names!
V4_STRUCT_TOKENS = [
    "<pad>", "<ENT>", "<REL>",
    "rule", "facts", "query", ":", ".", ";", "?", "+", "->",
    "trans", "comp", "inv",
]

TRAIN_ENTITIES = [f"ent_{i:02d}" for i in range(80)]
TEST_ENTITIES = [
    "Einstein", "Curie", "Newton", "Darwin", "Tesla", "Turing", "Lovelace", "Galileo",
    "Tokyo", "Paris", "Cairo", "Nairobi", "Lima", "Oslo", "Vienna", "Kyoto",
    "Mars", "Venus", "Saturn", "Europa", "Titan", "Ceres", "Orion", "Vega",
    "Mozart", "Bach", "Chopin", "Vivaldi", "Sahara", "Everest", "Amazon", "Danube",
    "Helium", "Carbon", "Cobalt", "Quartz", "Amber", "Granite", "Basalt", "Silver",
]

TRAIN_RELATIONS = [f"rel_{i:02d}" for i in range(32)]
TEST_INVENTED_RELATIONS = [
    "blorps", "zinks", "quuxes", "snarfs", "vlexes", "glims", "trons", "plibs",
    "wumps", "krells", "frops", "daxes", "morgs", "spels", "trixes", "zurbs",
]


@dataclass
class DoubleEqEpisode:
    ep_id: str
    rule_type: str     # "trans", "comp", "inv"
    hops: int
    status: str        # "ANSWERABLE", "INSUFFICIENT", "CONTRADICTION"
    tokens: List[str]
    entity_set: List[str]
    relation_set: List[str]
    answer: str        # entity string or "INSUFFICIENT" / "CONTRADICTION"


def generate_double_eq_episodes(
    entity_pool: Sequence[str],
    rel_pool: Sequence[str],
    n_groups: int,
    hop_range: Tuple[int, int] = (1, 4),
    n_dist_range: Tuple[int, int] = (1, 3),
    rule_types: Sequence[str] = ("trans", "comp", "inv"),
    seed: int = 42,
    prefix: str = "deq",
) -> List[DoubleEqEpisode]:
    """Generate hard-matched (ANSWERABLE, INSUFFICIENT, CONTRADICTION) triplets where BOTH
    entities AND relation names are freshly sampled per episode and rules are defined inline!"""
    rng = random.Random(seed)
    e_pool = list(entity_pool)
    r_pool = list(rel_pool)
    episodes: List[DoubleEqEpisode] = []

    for g in range(n_groups):
        rtype = rule_types[g % len(rule_types)]
        hops = rng.randint(hop_range[0], hop_range[1])
        n_dist = rng.randint(n_dist_range[0], n_dist_range[1])

        # Sample distinct relations for this episode
        rels = rng.sample(r_pool, min(len(r_pool), 6))
        r1, r2, r3, r_noise1, r_noise2 = rels[0], rels[1], rels[2], rels[3], rels[4]

        # Sample distinct entities
        n_core = max(hops + 3, 5)
        core = rng.sample(e_pool, n_core)
        rem = [e for e in e_pool if e not in core]

        def _make_distractors(k_dist: int, used_pairs: set) -> List[List[str]]:
            out = []
            for d_i in range(k_dist):
                # Include up to 2 direct core-node wrong-relation traps, then flood with realistic background facts!
                if d_i < 2 and d_i % 2 == 1:
                    a = core[d_i % hops]
                    b = rem[d_i % len(rem)] if rem else core[-1]
                    rel_d = r_noise1 if d_i % 2 == 0 else r_noise2
                elif len(rem) >= 2:
                    a, b = rng.sample(rem, 2)
                    rel_d = r1 if d_i % 3 == 0 else (r_noise1 if d_i % 2 == 0 else r_noise2)
                else:
                    a = core[d_i % hops]
                    b = core[(d_i + 1) % len(core)]
                    rel_d = r_noise2
                if (a, rel_d, b) not in used_pairs:
                    out.append([a, rel_d, b, "."])
                    used_pairs.add((a, rel_d, b))
            return out

        def _pack(rule_toks: List[str], fact_list: List[List[str]], q_ent: str, q_rel: str) -> Tuple[List[str], List[str], List[str]]:
            fl = [list(f) for f in fact_list]
            rng.shuffle(fl)
            toks = ["rule", ":"] + rule_toks + ["facts", ":"]
            for f in fl:
                toks.extend(f)
            toks.extend(["query", ":", q_ent, q_rel, "?"])
            eset = sorted({t for t in toks if t in e_pool})
            rset = sorted({t for t in toks if t in r_pool})
            return toks, eset, rset

        used = set()
        if rtype == "trans":
            # rule : trans r1 .
            # chain: e0 r1 e1 . e1 r1 e2 . ... e_{h-1} r1 y_true .
            chain = core[:hops]
            y_true, y_alt = core[hops], core[hops + 1]
            rule_toks = ["trans", r1, "."]
            path = [[chain[i], r1, chain[i + 1], "."] for i in range(hops - 1)]
            path.append([chain[-1], r1, y_true, "."])
            for p in path:
                used.add((p[0], p[1], p[2]))
            dists = _make_distractors(n_dist, used)
            q_ent, q_rel = chain[0], r1

            # 1. ANSWERABLE
            t, es, rs = _pack(rule_toks, path + dists, q_ent, q_rel)
            episodes.append(DoubleEqEpisode(f"{prefix}_{g:04d}_ans", rtype, hops, "ANSWERABLE", t, es, rs, y_true))

            # 2. INSUFFICIENT (50% missing link, 50% WRONG relation r_noise1 on one link — tests relation invariance!)
            drop_i = rng.randrange(len(path))
            broken = [list(p) for p in path]
            if g % 2 == 0:
                broken[drop_i][1] = r_noise1  # same entities, WRONG relation!
            else:
                broken.pop(drop_i)
                if len(rem) >= 2:
                    u_r, v_r = rng.sample(rem, 2)
                    broken.append([u_r, r1, v_r, "."])
            t, es, rs = _pack(rule_toks, broken + dists, q_ent, q_rel)
            episodes.append(DoubleEqEpisode(f"{prefix}_{g:04d}_ins", rtype, hops, "INSUFFICIENT", t, es, rs, "INSUFFICIENT"))

            # 3. CONTRADICTION (branch at final node to y_alt via r1!)
            con_facts = list(path) + [[chain[-1], r1, y_alt, "."]]
            t, es, rs = _pack(rule_toks, con_facts + dists, q_ent, q_rel)
            episodes.append(DoubleEqEpisode(f"{prefix}_{g:04d}_con", rtype, hops, "CONTRADICTION", t, es, rs, "CONTRADICTION"))

        elif rtype == "comp":
            # rule : trans r1 ; comp r1 + r2 -> r3 .
            # chain of (h-1) hops of r1 (at least 1 hop of r1) followed by 1 hop of r2 derives r3!
            h_r1 = max(1, hops - 1)
            chain = core[: h_r1 + 1]
            y_true, y_alt = core[h_r1 + 1], core[h_r1 + 2]
            rule_toks = ["trans", r1, ";", "comp", r1, "+", r2, "->", r3, "."]
            path = [[chain[i], r1, chain[i + 1], "."] for i in range(h_r1)]
            path.append([chain[-1], r2, y_true, "."])
            for p in path:
                used.add((p[0], p[1], p[2]))
            dists = _make_distractors(n_dist, used)
            q_ent, q_rel = chain[0], r3

            # 1. ANSWERABLE
            t, es, rs = _pack(rule_toks, path + dists, q_ent, q_rel)
            episodes.append(DoubleEqEpisode(f"{prefix}_{g:04d}_ans", rtype, h_r1 + 1, "ANSWERABLE", t, es, rs, y_true))

            # 2. INSUFFICIENT (swap final r2 -> r_noise1 OR drop a link!)
            broken = [list(p) for p in path]
            if g % 2 == 0:
                broken[-1][1] = r_noise1  # wrong second relation!
            else:
                broken.pop(rng.randrange(len(broken)))
                if len(rem) >= 2:
                    u_r, v_r = rng.sample(rem, 2)
                    broken.append([u_r, r2, v_r, "."])
            t, es, rs = _pack(rule_toks, broken + dists, q_ent, q_rel)
            episodes.append(DoubleEqEpisode(f"{prefix}_{g:04d}_ins", rtype, h_r1 + 1, "INSUFFICIENT", t, es, rs, "INSUFFICIENT"))

            # 3. CONTRADICTION (second r2 edge from chain[-1] to y_alt!)
            con_facts = list(path) + [[chain[-1], r2, y_alt, "."]]
            t, es, rs = _pack(rule_toks, con_facts + dists, q_ent, q_rel)
            episodes.append(DoubleEqEpisode(f"{prefix}_{g:04d}_con", rtype, h_r1 + 1, "CONTRADICTION", t, es, rs, "CONTRADICTION"))

        else:  # "inv"
            # rule : inv r1 -> r2 ; trans r2 .
            # All edges in facts are written BACKWARDS using r1: e_{i+1} r1 e_i .
            # Query asks forward e0 r2 ? -> must invert r1 to follow chain!
            chain = core[:hops]
            y_true, y_alt = core[hops], core[hops + 1]
            rule_toks = ["inv", r1, "->", r2, ";", "trans", r2, "."]
            path = [[chain[i + 1], r1, chain[i], "."] for i in range(hops - 1)]
            path.append([y_true, r1, chain[-1], "."])
            for p in path:
                used.add((p[0], p[1], p[2]))
            dists = _make_distractors(n_dist, used)
            q_ent, q_rel = chain[0], r2

            # 1. ANSWERABLE
            t, es, rs = _pack(rule_toks, path + dists, q_ent, q_rel)
            episodes.append(DoubleEqEpisode(f"{prefix}_{g:04d}_ans", rtype, hops, "ANSWERABLE", t, es, rs, y_true))

            # 2. INSUFFICIENT (either reverse one edge to wrong direction OR replace r1 with r_noise1!)
            broken = [list(p) for p in path]
            idx = rng.randrange(len(broken))
            if g % 2 == 0:
                broken[idx][1] = r_noise1
            else:
                broken.pop(idx)
                if len(rem) >= 2:
                    u_r, v_r = rng.sample(rem, 2)
                    broken.append([u_r, r1, v_r, "."])
            t, es, rs = _pack(rule_toks, broken + dists, q_ent, q_rel)
            episodes.append(DoubleEqEpisode(f"{prefix}_{g:04d}_ins", rtype, hops, "INSUFFICIENT", t, es, rs, "INSUFFICIENT"))

            # 3. CONTRADICTION (second reversed edge y_alt r1 chain[-1]!)
            con_facts = list(path) + [[y_alt, r1, chain[-1], "."]]
            t, es, rs = _pack(rule_toks, con_facts + dists, q_ent, q_rel)
            episodes.append(DoubleEqEpisode(f"{prefix}_{g:04d}_con", rtype, hops, "CONTRADICTION", t, es, rs, "CONTRADICTION"))

    return episodes


def _encode_v4_batch(batch: List[DoubleEqEpisode], s_tok2id: Dict[str, int], device: str):
    ent_id = s_tok2id["<ENT>"]
    rel_id = s_tok2id["<REL>"]
    pad_id = s_tok2id["<pad>"]
    B = len(batch)
    max_len = max(len(ep.tokens) for ep in batch)

    s_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
    e_ids = torch.full((B, max_len), -1, dtype=torch.long)
    r_ids = torch.full((B, max_len), -1, dtype=torch.long)
    n_ents = torch.zeros(B, dtype=torch.long)
    n_rels = torch.zeros(B, dtype=torch.long)
    lens = torch.zeros(B, dtype=torch.long)
    targets = torch.zeros(B, dtype=torch.long)

    for b, ep in enumerate(batch):
        eset = set(ep.entity_set)
        rset = set(ep.relation_set)
        emap: Dict[str, int] = {}
        rmap: Dict[str, int] = {}
        for t, tok in enumerate(ep.tokens):
            if tok in eset:
                if tok not in emap:
                    emap[tok] = len(emap)
                s_ids[b, t] = ent_id
                e_ids[b, t] = emap[tok]
            elif tok in rset:
                if tok not in rmap:
                    rmap[tok] = len(rmap)
                s_ids[b, t] = rel_id
                r_ids[b, t] = rmap[tok]
            else:
                s_ids[b, t] = s_tok2id[tok]
        n_ents[b] = max(1, len(emap))
        n_rels[b] = max(1, len(rmap))
        lens[b] = len(ep.tokens)
        if ep.answer == "INSUFFICIENT":
            targets[b] = 0
        elif ep.answer == "CONTRADICTION":
            targets[b] = 1
        else:
            targets[b] = 2 + emap[ep.answer]

    return (
        s_ids.to(device), e_ids.to(device), r_ids.to(device),
        n_ents.to(device), n_rels.to(device), lens.to(device), targets.to(device),
    )


@torch.no_grad()
def eval_v4(
    model: SEELRv4DoubleEquivariantReasoner,
    episodes: List[DoubleEqEpisode],
    s_tok2id: Dict[str, int],
    n_loops: int = 6,
    batch_size: int = 64,
    device: str = "cpu",
    use_eq_qttt: bool = False,
) -> Dict:
    model.eval()
    correct = 0
    by_status = {"ANSWERABLE": [0, 0], "INSUFFICIENT": [0, 0], "CONTRADICTION": [0, 0]}
    by_rule = {"trans": [0, 0], "comp": [0, 0], "inv": [0, 0]}
    group_ok: Dict[str, List[bool]] = {}

    for start in range(0, len(episodes), batch_size):
        batch = episodes[start : start + batch_size]
        s_ids, e_ids, r_ids, n_ents, n_rels, lens, targets = _encode_v4_batch(batch, s_tok2id, device)
        if use_eq_qttt:
            with torch.enable_grad():
                logits = model.forward_with_eq_qttt(s_ids, e_ids, r_ids, n_ents, n_rels, lens, n_loops=n_loops, qttt_steps=5, qttt_lr=0.8)
        else:
            logits = model(s_ids, e_ids, r_ids, n_ents, n_rels, lens, n_loops=n_loops)
        preds = logits.argmax(dim=-1).cpu().tolist()
        tgts = targets.cpu().tolist()
        for ep, p, t in zip(batch, preds, tgts):
            ok = (p == t)
            correct += int(ok)
            by_status[ep.status][0] += int(ok)
            by_status[ep.status][1] += 1
            by_rule[ep.rule_type][0] += int(ok)
            by_rule[ep.rule_type][1] += 1
            gid = "_".join(ep.ep_id.split("_")[:-1])
            group_ok.setdefault(gid, []).append(ok)

    triplet = sum(1 for v in group_ok.values() if len(v) == 3 and all(v)) / max(1, len(group_ok))
    return {
        "overall": round(correct / max(1, len(episodes)), 4),
        "triplet": round(triplet, 4),
        "ans": round(by_status["ANSWERABLE"][0] / max(1, by_status["ANSWERABLE"][1]), 4),
        "ins": round(by_status["INSUFFICIENT"][0] / max(1, by_status["INSUFFICIENT"][1]), 4),
        "con": round(by_status["CONTRADICTION"][0] / max(1, by_status["CONTRADICTION"][1]), 4),
        "by_rule": {k: round(v[0] / max(1, v[1]), 4) for k, v in by_rule.items() if v[1] > 0},
    }


def _encode_v3_entity_only_batch(batch: List[DoubleEqEpisode], s_tok2id: Dict[str, int], device: str):
    """Entity-only equivariant baseline (`SE-ELR-v3`): entities use O(d_e) codes, relations use fixed vocab (<unk> for unseen!)."""
    ent_id = s_tok2id["<ENT>"]
    unk_id = s_tok2id["<unk>"]
    pad_id = s_tok2id["<pad>"]
    B = len(batch)
    max_len = max(len(ep.tokens) for ep in batch)
    s_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
    e_ids = torch.full((B, max_len), -1, dtype=torch.long)
    n_ents = torch.zeros(B, dtype=torch.long)
    lens = torch.zeros(B, dtype=torch.long)
    targets = torch.zeros(B, dtype=torch.long)

    for b, ep in enumerate(batch):
        eset = set(ep.entity_set)
        emap: Dict[str, int] = {}
        for t, tok in enumerate(ep.tokens):
            if tok in eset:
                if tok not in emap:
                    emap[tok] = len(emap)
                s_ids[b, t] = ent_id
                e_ids[b, t] = emap[tok]
            else:
                s_ids[b, t] = s_tok2id.get(tok, unk_id)
        n_ents[b] = max(1, len(emap))
        lens[b] = len(ep.tokens)
        targets[b] = 0 if ep.answer == "INSUFFICIENT" else (1 if ep.answer == "CONTRADICTION" else 2 + emap[ep.answer])
    return s_ids.to(device), e_ids.to(device), n_ents.to(device), lens.to(device), targets.to(device)


class DenseDoubleBaseline(nn.Module):
    """Standard 1.3M fixed-vocab Transformer encoder + candidate-pointer head."""

    def __init__(self, vocab_size: int, d_model: int = 192, n_heads: int = 4, n_layers: int = 3, max_len: int = 192):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        enc = nn.TransformerEncoderLayer(d_model, n_heads, d_model * 3, dropout=0.0, batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(enc, num_layers=n_layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d_model)
        self.epi = nn.Linear(d_model, 2)
        self.ent_proj = nn.Linear(d_model, d_model)

    def forward(self, tok_ids: torch.Tensor, lens: torch.Tensor, ent_first_pos: torch.Tensor, n_ents: torch.Tensor):
        B, T = tok_ids.shape
        dev = tok_ids.device
        pos = torch.arange(T, device=dev).unsqueeze(0)
        pad_mask = pos >= lens.unsqueeze(1)
        h = self.emb(tok_ids) + self.pos(pos.clamp(max=self.pos.num_embeddings - 1))
        h = self.ln(self.blocks(h, src_key_padding_mask=pad_mask))
        b_idx = torch.arange(B, device=dev)
        last_h = h[b_idx, lens - 1]
        epi = self.epi(last_h)
        E_max = ent_first_pos.shape[1]
        cand_h = h[b_idx.unsqueeze(1), ent_first_pos.clamp(min=0)]  # [B, E_max, d]
        q = self.ent_proj(last_h).unsqueeze(1)
        ent_logits = (q * cand_h).sum(dim=-1) / (h.shape[-1] ** 0.5)
        e_range = torch.arange(E_max, device=dev).unsqueeze(0)
        ent_logits = ent_logits.masked_fill(e_range >= n_ents.unsqueeze(1), -1e9)
        return torch.cat([epi, ent_logits], dim=-1)


def _encode_dense_batch(batch: List[DoubleEqEpisode], tok2id: Dict[str, int], device: str):
    pad_id, unk_id = tok2id["<pad>"], tok2id["<unk>"]
    B = len(batch)
    max_len = max(len(ep.tokens) for ep in batch)
    ids = torch.full((B, max_len), pad_id, dtype=torch.long)
    lens = torch.zeros(B, dtype=torch.long)
    targets = torch.zeros(B, dtype=torch.long)
    first_pos_list = []
    n_ents = torch.zeros(B, dtype=torch.long)

    for b, ep in enumerate(batch):
        eset = set(ep.entity_set)
        emap: Dict[str, int] = {}
        fpos: List[int] = []
        for t, tok in enumerate(ep.tokens):
            ids[b, t] = tok2id.get(tok, unk_id)
            if tok in eset and tok not in emap:
                emap[tok] = len(emap)
                fpos.append(t)
        lens[b] = len(ep.tokens)
        n_ents[b] = max(1, len(emap))
        first_pos_list.append(fpos if fpos else [0])
        targets[b] = 0 if ep.answer == "INSUFFICIENT" else (1 if ep.answer == "CONTRADICTION" else 2 + emap[ep.answer])
    E_max = max(len(x) for x in first_pos_list)
    efp = torch.zeros((B, E_max), dtype=torch.long)
    for b, fp in enumerate(first_pos_list):
        efp[b, : len(fp)] = torch.tensor(fp, dtype=torch.long)
    return ids.to(device), lens.to(device), efp.to(device), n_ents.to(device), targets.to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=26)
    parser.add_argument("--n-groups", type=int, default=420)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--part", type=str, choices=["all", "v4", "baselines"], default="all")
    parser.add_argument("--resume", action="store_true", help="Resume SE-ELR-v4 from saved checkpoint")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="results/exp12")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "exp12_se_elr_v4_results.json"
    summary = json.loads(out_path.read_text()) if out_path.exists() else {}

    print(f"\n{'='*90}\nEXP 12 (Part {args.part}): SE-ELR-v4 — Triple-Equivariant (O(d_e) x O(d_r) x Z) Zero-Knowledge Reasoner\n{'='*90}")

    # Generate training set (ONLY synthetic entities & synthetic relations, 1-4 hops, 1-5 distractors so log(L) calibrates!)
    train_eps = generate_double_eq_episodes(
        TRAIN_ENTITIES, TRAIN_RELATIONS, n_groups=args.n_groups, hop_range=(1, 4), n_dist_range=(1, 5), seed=args.seed, prefix="tr"
    )
    eval_unseen_ent_seen_rel = generate_double_eq_episodes(
        TEST_ENTITIES, TRAIN_RELATIONS, n_groups=120, hop_range=(1, 4), n_dist_range=(1, 3), seed=args.seed + 100, prefix="ev_sr"
    )
    eval_both_unseen = generate_double_eq_episodes(
        TEST_ENTITIES, TEST_INVENTED_RELATIONS, n_groups=150, hop_range=(1, 4), n_dist_range=(1, 3), seed=args.seed + 200, prefix="ev_bu"
    )
    eval_ood_5_7 = generate_double_eq_episodes(
        TEST_ENTITIES, TEST_INVENTED_RELATIONS, n_groups=90, hop_range=(5, 7), n_dist_range=(1, 2), seed=args.seed + 300, prefix="ev_ood"
    )
    print(
        f"Train (1-4h, synth ents & rels, dist 1-5): {len(train_eps)} | "
        f"Unseen-Ent+Seen-Rel: {len(eval_unseen_ent_seen_rel)} | "
        f"BOTH-Unseen (Real Ents + Invented Rels): {len(eval_both_unseen)} | "
        f"OOD 5-7h BOTH-Unseen: {len(eval_ood_5_7)}"
    )

    rng = random.Random(args.seed + (1000 if args.resume else 0))

    if args.part in ("all", "v4"):
        s_tok2id = {t: i for i, t in enumerate(V4_STRUCT_TOKENS)}
        model_v4 = SEELRv4DoubleEquivariantReasoner(
            n_struct_tokens=len(V4_STRUCT_TOKENS),
            d_s=96, d_e=48, d_r=16, n_ent_slots=4, n_rel_slots=3, n_heads=4, d_ff=192, default_loops=6,
        ).to(args.device)
        ckpt_file = out_dir / "SE_ELR_v4_DoubleEq.pt"
        if args.resume and ckpt_file.exists():
            model_v4.load_state_dict(torch.load(ckpt_file, map_location=args.device, weights_only=True))
            print(f"Resumed SE-ELR-v4 weights from {ckpt_file}!")
        eq_diff = model_v4.verify_double_equivariance(args.device)
        v4_params = count_trainable_params(model_v4)
        print(
            f"\nSE-ELR-v4 Params: {v4_params:,} ({v4_params/1e3:.1f}K) | "
            f"Simultaneous O(d_e) x O(d_r) Equivariance Diff = {eq_diff:.2e} "
            f"(0.00 bits entities AND 0.00 bits relations!)"
        )

        # Train SE-ELR-v4 with Paper #12 Depth-Randomized Multi-Step Equilibrium Training (K in {5, 6, 8})!
        base_lr = 1.6e-3 if args.resume else 2.8e-3
        opt = torch.optim.AdamW(model_v4.parameters(), lr=base_lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1.5e-4)
        t0 = time.time()
        for ep in range(1, args.epochs + 1):
            model_v4.train()
            order = list(range(len(train_eps)))
            rng.shuffle(order)
            tot_loss, tot_ok, tot_n = 0.0, 0, 0
            for start in range(0, len(order), args.batch_size):
                batch = [train_eps[i] for i in order[start : start + args.batch_size]]
                s_ids, e_ids, r_ids, n_ents, n_rels, lens, targets = _encode_v4_batch(batch, s_tok2id, args.device)
                K_cur = rng.choice([5, 6, 8])
                opt.zero_grad()
                final_logits, step_logits = model_v4(
                    s_ids, e_ids, r_ids, n_ents, n_rels, lens, n_loops=K_cur, return_all_steps=True
                )
                loss_main = F.cross_entropy(final_logits, targets)
                loss_prev = F.cross_entropy(step_logits[-2], targets)
                p_last = F.log_softmax(final_logits, dim=-1)
                p_prev = F.softmax(step_logits[-2].detach(), dim=-1)
                loss_cons = F.kl_div(p_last, p_prev, reduction="batchmean")
                loss = loss_main + 0.35 * loss_prev + 0.05 * loss_cons
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model_v4.parameters(), 1.0)
                opt.step()
                tot_loss += float(loss_main.item()) * len(batch)
                tot_ok += int((final_logits.argmax(dim=-1) == targets).sum().item())
                tot_n += len(batch)
            sched.step()
            if ep in (1, 5, 10, 15, 20, args.epochs):
                print(f"  [SE-ELR-v4] epoch {ep:02d}/{args.epochs} | loss={tot_loss/tot_n:.4f} | tr_acc={100*tot_ok/tot_n:5.1f}% | t={time.time()-t0:.1f}s")

        res_sr = eval_v4(model_v4, eval_unseen_ent_seen_rel, s_tok2id, n_loops=6, device=args.device)
        res_bu = eval_v4(model_v4, eval_both_unseen, s_tok2id, n_loops=6, device=args.device)
        res_ood_k8 = eval_v4(model_v4, eval_ood_5_7, s_tok2id, n_loops=8, device=args.device)
        res_ood_k12 = eval_v4(model_v4, eval_ood_5_7, s_tok2id, n_loops=12, device=args.device)

        print("\n--- BENCHMARK 12A: Zero-Shot Generalization to UNSEEN ENTITIES + INVENTED RELATIONS ---")
        print(f"  SE-ELR-v4 | Unseen Ent + Seen Rel   (1-4h, K=6) : overall={res_sr['overall']*100:5.1f}% | trip={res_sr['triplet']*100:5.1f}% | {res_sr['by_rule']}")
        print(f"  SE-ELR-v4 | BOTH UNSEEN (Invented!) (1-4h, K=6) : overall={res_bu['overall']*100:5.1f}% | trip={res_bu['triplet']*100:5.1f}% | {res_bu['by_rule']}")
        print(f"  SE-ELR-v4 | OOD 5-7 Hops BOTH UNSEEN (K=8)      : overall={res_ood_k8['overall']*100:5.1f}% | trip={res_ood_k8['triplet']*100:5.1f}% | (ans={res_ood_k8['ans']*100:.0f}%, ins={res_ood_k8['ins']*100:.0f}%, con={res_ood_k8['con']*100:.0f}%)")
        print(f"  SE-ELR-v4 | OOD 5-7 Hops BOTH UNSEEN (K=12)     : overall={res_ood_k12['overall']*100:5.1f}% | trip={res_ood_k12['triplet']*100:5.1f}% | (ans={res_ood_k12['ans']*100:.0f}%, ins={res_ood_k12['ins']*100:.0f}%, con={res_ood_k12['con']*100:.0f}%)")

        print("\n--- BENCHMARK 12B-1: Deep-Loop Fixed-Point Stability (K = 4 .. 24, BOTH UNSEEN!) ---")
        k_sweep = {}
        for K_eval in (4, 6, 8, 12, 16, 20, 24):
            rk = eval_v4(model_v4, eval_both_unseen, s_tok2id, n_loops=K_eval, device=args.device)
            k_sweep[str(K_eval)] = rk
            print(f"  K={K_eval:2d} | overall={rk['overall']*100:5.1f}% | trip={rk['triplet']*100:5.1f}% | (ans={rk['ans']*100:3.0f}%, ins={rk['ins']*100:3.0f}%, con={rk['con']*100:3.0f}%)")

        print("\n--- BENCHMARK 12B-2: Distractor Flooding (dist=2..18, BOTH UNSEEN) + Paper #11 Eq-qTTT ---")
        dist_sweep = {}
        for nd in (2, 6, 10, 14, 18):
            ev_d = generate_double_eq_episodes(
                TEST_ENTITIES, TEST_INVENTED_RELATIONS, n_groups=60, hop_range=(1, 4),
                n_dist_range=(nd, nd), seed=args.seed + 500 + nd, prefix=f"dist{nd}",
            )
            r_std = eval_v4(model_v4, ev_d, s_tok2id, n_loops=8, device=args.device, use_eq_qttt=False)
            r_qttt = eval_v4(model_v4, ev_d, s_tok2id, n_loops=8, device=args.device, use_eq_qttt=True)
            dist_sweep[str(nd)] = {"standard": r_std, "eq_qttt": r_qttt}
            print(
                f"  dist={nd:2d} | SE-ELR-v4: {r_std['overall']*100:5.1f}% (trip={r_std['triplet']*100:4.1f}%, ans={r_std['ans']*100:3.0f}%, ins={r_std['ins']*100:3.0f}%, con={r_std['con']*100:3.0f}%) | "
                f"+Eq-qTTT: {r_qttt['overall']*100:5.1f}% (trip={r_qttt['triplet']*100:4.1f}%, ans={r_qttt['ans']*100:3.0f}%, ins={r_qttt['ins']*100:3.0f}%, con={r_qttt['con']*100:3.0f}%)"
            )

        torch.save(model_v4.state_dict(), out_dir / "SE_ELR_v4_DoubleEq.pt")
        summary["SE_ELR_v4"] = {
            "params": v4_params,
            "double_equivariance_diff": eq_diff,
            "K_entity_bits": 0.0,
            "K_relation_bits": 0.0,
            "unseen_ent_seen_rel_1_4h": res_sr,
            "both_unseen_invented_rels_1_4h": res_bu,
            "ood_5_7h_both_unseen_K8": res_ood_k8,
            "ood_5_7h_both_unseen_K12": res_ood_k12,
            "deep_loop_K_sweep": k_sweep,
            "distractor_flooding_and_eq_qttt": dist_sweep,
        }
        out_path.write_text(json.dumps(summary, indent=2))
        print(f"Saved SE-ELR-v4 results -> {out_path}")

    if args.part in ("all", "baselines"):
        print("\nTraining Baseline 1: SE-ELR-v3 Entity-Only Equivariant (fixed relation vocab)...")
        v3_vocab = V4_STRUCT_TOKENS + ["<unk>"] + TRAIN_RELATIONS
        v3_tok2id = {t: i for i, t in enumerate(v3_vocab)}
        model_v3 = SEELRv3Reasoner(
            n_struct_tokens=len(v3_vocab), d_s=96, d_e=32, n_slots=4, n_heads=4, d_ff=192, default_loops=6
        ).to(args.device)
        opt_v3 = torch.optim.AdamW(model_v3.parameters(), lr=3e-3, weight_decay=1e-4)
        t_v3 = time.time()
        for ep in range(1, 15):
            model_v3.train()
            order = list(range(len(train_eps)))
            rng.shuffle(order)
            for start in range(0, len(order), args.batch_size):
                batch = [train_eps[i] for i in order[start : start + args.batch_size]]
                s_ids, e_ids, n_ents, lens, targets = _encode_v3_entity_only_batch(batch, v3_tok2id, args.device)
                opt_v3.zero_grad()
                logits = model_v3(s_ids, e_ids, n_ents, lens, n_loops=6)
                F.cross_entropy(logits, targets).backward()
                torch.nn.utils.clip_grad_norm_(model_v3.parameters(), 1.0)
                opt_v3.step()

        @torch.no_grad()
        def _eval_v3(eps):
            model_v3.eval()
            ok, tot = 0, 0
            for start in range(0, len(eps), 64):
                batch = eps[start : start + 64]
                s_ids, e_ids, n_ents, lens, targets = _encode_v3_entity_only_batch(batch, v3_tok2id, args.device)
                preds = model_v3(s_ids, e_ids, n_ents, lens, n_loops=6).argmax(dim=-1)
                ok += int((preds == targets).sum().item())
                tot += len(batch)
            return round(ok / max(1, tot), 4)

        v3_sr = _eval_v3(eval_unseen_ent_seen_rel)
        v3_bu = _eval_v3(eval_both_unseen)
        print(f"  SE-ELR-v3 (Entity-Only, {count_trainable_params(model_v3)/1e3:.1f}K, {time.time()-t_v3:.1f}s) | Seen-Rel={v3_sr*100:.1f}% | UNSEEN Invented Rels={v3_bu*100:.1f}%")

        print("Training Baseline 2: Standard Fixed-Vocab Dense Transformer (1.3M params)...")
        d_vocab = V4_STRUCT_TOKENS + ["<unk>"] + TRAIN_RELATIONS + TRAIN_ENTITIES
        d_tok2id = {t: i for i, t in enumerate(d_vocab)}
        model_d = DenseDoubleBaseline(len(d_vocab), d_model=192, n_heads=4, n_layers=3).to(args.device)
        opt_d = torch.optim.AdamW(model_d.parameters(), lr=1e-3, weight_decay=1e-4)
        t_d = time.time()
        for ep in range(1, 15):
            model_d.train()
            order = list(range(len(train_eps)))
            rng.shuffle(order)
            for start in range(0, len(order), args.batch_size):
                batch = [train_eps[i] for i in order[start : start + args.batch_size]]
                ids, lens, efp, n_ents, targets = _encode_dense_batch(batch, d_tok2id, args.device)
                opt_d.zero_grad()
                F.cross_entropy(model_d(ids, lens, efp, n_ents), targets).backward()
                torch.nn.utils.clip_grad_norm_(model_d.parameters(), 1.0)
                opt_d.step()

        @torch.no_grad()
        def _eval_dense(eps):
            model_d.eval()
            ok, tot = 0, 0
            for start in range(0, len(eps), 64):
                batch = eps[start : start + 64]
                ids, lens, efp, n_ents, targets = _encode_dense_batch(batch, d_tok2id, args.device)
                preds = model_d(ids, lens, efp, n_ents).argmax(dim=-1)
                ok += int((preds == targets).sum().item())
                tot += len(batch)
            return round(ok / max(1, tot), 4)

        d_sr = _eval_dense(eval_unseen_ent_seen_rel)
        d_bu = _eval_dense(eval_both_unseen)
        print(f"  Dense Transformer ({count_trainable_params(model_d)/1e3:.1f}K, {time.time()-t_d:.1f}s) | Seen-Rel={d_sr*100:.1f}% | BOTH-Unseen={d_bu*100:.1f}%")

        summary["SE_ELR_v3_EntityOnly"] = {
            "params": count_trainable_params(model_v3),
            "unseen_ent_seen_rel_1_4h": v3_sr,
            "both_unseen_invented_rels_1_4h": v3_bu,
        }
        summary["Dense_FixedVocab_Baseline"] = {
            "params": count_trainable_params(model_d),
            "unseen_ent_seen_rel_1_4h": d_sr,
            "both_unseen_invented_rels_1_4h": d_bu,
        }
        out_path.write_text(json.dumps(summary, indent=2))
        print(f"Saved Exp 12 baselines -> {out_path}")


if __name__ == "__main__":
    main()
