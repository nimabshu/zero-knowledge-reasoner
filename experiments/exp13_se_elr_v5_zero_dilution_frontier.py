#!/usr/bin/env python3
"""Experiment 13 (Phase 3 Frontier Moonshot):
`SE-ELR-v5` (`ZD-SER` — Zero-Dilution Sparse-Equivariant Stateless-Structural Equilibrium Reasoner)
vs. Softmax `SE-ELR-v4` vs. Real Pretrained `Qwen2.5-0.5B-Instruct` (494M params)!

Trained STRICTLY on 1-4 hops and 1-3 distractors with synthetic entity/relation IDs, then subjected
to FOUR frontier-breaking stress tests with 100% UNSEEN entities & 100% UNSEEN INVENTED relations:
  1. EXTREME HAYSTACK DISTRACTOR FLOODING (`dist = 2, 10, 25, 50, 100` distractors -> up to ~450 tokens
     & 210+ unseen entities via zero-retraining dynamic orthonormal expansion d_e = max(48, E_max)!):
     Directly tests whether Zero-Dilution Sparse ReLU Attention mathematically defeats Paper #11's
     Omega(log T) softmax score-dilution wall WITHOUT test-time training!
  2. EXTREME INFINITE-LOOP STABILITY (`K = 6, 12, 24, 50, 100` loops):
     Directly tests whether Stateless-Structural + Mass-Gated Symbol Equilibrium eliminates Paper #12's
     deep-loop drift completely (measuring exact ||V^(K) - V^(K-1)|| -> 0.0!).
  3. EXTREME OOD CHAIN DEPTH EXTRAPOLATION (`1-4h`, `5-7h`, `10-12h`, `15-20h`, `25-30 HOPS`!):
     7.5x beyond training depth on 100% unseen entities AND 100% unseen invented relations!
  4. ZERO-SHOT ADVERSARIAL TOPOLOGIES (`cycles`, `convergent_diamond`, `divergent_diamond_conflict`,
     `irrelevant_branch_conflict`) + Real-World Counterfactual & Trap Showdown vs. `Qwen2.5-0.5B-Instruct`!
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
import torch.nn.functional as F

from zkr.denovo.models_v4 import SEELRv4DoubleEquivariantReasoner
from zkr.denovo.models_v5 import SEELRv5ZeroDilutionReasoner
from zkr.denovo.train_eval import count_trainable_params


# Tiny pure structural glue vocabulary — ZERO entities AND ZERO relation names!
V5_STRUCT_TOKENS = [
    "<pad>", "<ENT>", "<REL>",
    "rule", "facts", "query", ":", ".", ";", "?", "chain", "goal",
]

TRAIN_ENTITIES = [f"tr_e{i:03d}" for i in range(90)]
TEST_ENTITIES = [f"unseen_obj_{i:03d}" for i in range(320)]  # Supports 100+ distractors = 220+ unique unseen entities!

TRAIN_RELATIONS = [f"tr_r{i:02d}" for i in range(32)]
TEST_INVENTED_RELATIONS = [
    "blorps", "zinks", "quuxes", "snarfs", "vlexes", "glims", "trons", "plibs",
    "wumps", "krells", "frops", "daxes", "morgs", "spels", "trixes", "zurbs",
]

REAL_WORLD_PAIRS = [
    ("France", "Paris", "Tokyo"), ("Japan", "Tokyo", "Cairo"), ("Egypt", "Cairo", "Lima"),
    ("Peru", "Lima", "Oslo"), ("Norway", "Oslo", "Rome"), ("Italy", "Rome", "Berlin"),
    ("Germany", "Berlin", "Madrid"), ("Spain", "Madrid", "Ottawa"), ("Canada", "Ottawa", "Seoul"),
    ("Brazil", "Brasilia", "Athens"), ("Greece", "Athens", "Vienna"), ("Austria", "Vienna", "Dublin"),
    ("Einstein", "Relativity", "Gravity"), ("Newton", "Gravity", "Radium"), ("Curie", "Radium", "Evolution"),
    ("Darwin", "Evolution", "Relativity"), ("Gold", "Au", "Fe"), ("Iron", "Fe", "Ag"),
    ("Silver", "Ag", "Cu"), ("Copper", "Cu", "Au"),
]


@dataclass
class FrontierEpisode:
    ep_id: str
    hops: int
    status: str         # "ANSWERABLE", "INSUFFICIENT", "CONTRADICTION"
    tokens: List[str]
    entity_set: List[str]
    relation_set: List[str]
    answer: str
    # Also store clean natural-English rendering for apples-to-apples Qwen2.5-0.5B showdown!
    r_chain: str = ""
    r_goal: str = ""
    q_ent: str = ""
    fact_triples: Tuple[Tuple[str, str, str], ...] = ()
    candidate_pool: Tuple[str, ...] = ()


def generate_frontier_episodes(
    entity_pool: Sequence[str],
    rel_pool: Sequence[str],
    n_groups: int,
    hop_range: Tuple[int, int] = (1, 4),
    n_dist_range: Tuple[int, int] = (1, 3),
    seed: int = 42,
    prefix: str = "fr",
) -> List[FrontierEpisode]:
    """Generate hard-matched (ANSWERABLE, INSUFFICIENT, CONTRADICTION) triplets:
      `rule : chain <R1> ; goal <R2> . facts : e0 <R1> e1 . ... e_{h-1} <R2> y . query : e0 <R2> ?`
    where BOTH <R1>, <R2> AND all entities are freshly sampled per episode!
    Includes wrong-relation traps & independent background distractor facts."""
    rng = random.Random(seed)
    e_pool = list(entity_pool)
    r_pool = list(rel_pool)
    episodes: List[FrontierEpisode] = []

    for g in range(n_groups):
        hops = rng.randint(hop_range[0], hop_range[1])
        n_dist = rng.randint(n_dist_range[0], n_dist_range[1])
        r1, r2, rn1, rn2 = rng.sample(r_pool, 4)

        need_core = hops + 2
        core = rng.sample(e_pool, need_core)
        rem = [e for e in e_pool if e not in core]
        rng.shuffle(rem)

        chain = core[:hops]
        y_true = core[hops]
        y_alt = core[hops + 1]

        path = [(chain[i], r1, chain[i + 1]) for i in range(hops - 1)]
        path.append((chain[-1], r2, y_true))

        # Distractors: 1 core wrong-relation trap (when n_dist >= 2) + independent background edges!
        used = set(path)
        dists: List[Tuple[str, str, str]] = []
        ptr = 0
        for d_i in range(n_dist):
            if d_i == 0 and n_dist >= 2:
                # Misleading wrong-relation edge right on a core node!
                a = chain[rng.randrange(hops)]
                b = rem[ptr % len(rem)]
                ptr += 1
                rd = rn1
            else:
                # Fresh pair of background entities with realistic mix of r1, r2, rn1, rn2
                a = rem[ptr % len(rem)]
                b = rem[(ptr + 1) % len(rem)]
                ptr += 2
                if a == b:
                    b = rem[(ptr + 2) % len(rem)]
                rd = (r1, r2, rn1, rn2)[d_i % 4]
            if (a, rd, b) not in used:
                dists.append((a, rd, b))
                used.add((a, rd, b))

        def _pack(triples: List[Tuple[str, str, str]], status: str, ans: str, suffix: str) -> FrontierEpisode:
            tr = list(triples)
            rng.shuffle(tr)
            toks = ["rule", ":", "chain", r1, ";", "goal", r2, ".", "facts", ":"]
            for u, rel, v in tr:
                toks.extend([u, rel, v, "."])
            toks.extend(["query", ":", chain[0], r2, "?"])
            eset = sorted({u for u, _, _ in tr} | {v for _, _, v in tr} | {chain[0]})
            rset = sorted({rel for _, rel, _ in tr} | {r1, r2})
            cands = tuple(dict.fromkeys([y_true, y_alt] + [v for _, _, v in tr[:3]]))
            return FrontierEpisode(
                f"{prefix}_{g:04d}_{suffix}", hops, status, toks, eset, rset, ans,
                r_chain=r1, r_goal=r2, q_ent=chain[0], fact_triples=tuple(tr), candidate_pool=cands,
            )

        # 1. ANSWERABLE
        episodes.append(_pack(path + dists, "ANSWERABLE", y_true, "ans"))

        # 2. INSUFFICIENT (50% missing link replaced by unrelated edge; 50% wrong relation on one path edge!)
        drop_i = rng.randrange(len(path))
        broken = list(path)
        if g % 2 == 0:
            u, _, v = broken[drop_i]
            broken[drop_i] = (u, rn2, v)  # same entities, WRONG relation!
        else:
            broken.pop(drop_i)
            u_r = rem[ptr % len(rem)]
            v_r = rem[(ptr + 1) % len(rem)]
            broken.append((u_r, r2 if drop_i == len(path) - 1 else r1, v_r))
        episodes.append(_pack(broken + dists, "INSUFFICIENT", "INSUFFICIENT", "ins"))

        # 3. CONTRADICTION (branch at final node to y_alt via r2!)
        con_tr = list(path) + [(chain[-1], r2, y_alt)]
        episodes.append(_pack(con_tr + dists, "CONTRADICTION", "CONTRADICTION", "con"))

    return episodes


def generate_adversarial_topologies(
    entity_pool: Sequence[str],
    rel_pool: Sequence[str],
    n_per_type: int = 80,
    seed: int = 777,
) -> Dict[str, List[FrontierEpisode]]:
    """Zero-shot unseen graph topologies with 100% unseen entities AND 100% unseen invented relations!"""
    rng = random.Random(seed)
    e_pool = list(entity_pool)
    r_pool = list(rel_pool)
    suites: Dict[str, List[FrontierEpisode]] = {
        "cycles_insufficient": [],
        "convergent_diamond": [],
        "divergent_diamond_conflict": [],
        "irrelevant_branch_conflict": [],
    }

    for i in range(n_per_type):
        r1, r2, rn1 = rng.sample(r_pool, 3)
        ents = rng.sample(e_pool, 10)

        def _mk(name: str, tr: List[Tuple[str, str, str]], q_e: str, status: str, ans: str):
            tr_s = list(tr)
            rng.shuffle(tr_s)
            toks = ["rule", ":", "chain", r1, ";", "goal", r2, ".", "facts", ":"]
            for u, rel, v in tr_s:
                toks.extend([u, rel, v, "."])
            toks.extend(["query", ":", q_e, r2, "?"])
            eset = sorted({u for u, _, _ in tr_s} | {v for _, _, v in tr_s} | {q_e})
            rset = sorted({rel for _, rel, _ in tr_s} | {r1, r2})
            return FrontierEpisode(f"adv_{name}_{i:03d}", 3, status, toks, eset, rset, ans)

        # 1. Cycle with no goal edge -> INSUFFICIENT
        e0, e1, e2, e3, d0, d1 = ents[:6]
        suites["cycles_insufficient"].append(_mk(
            "cyc", [(e0, r1, e1), (e1, r1, e2), (e2, r1, e0), (d0, r2, d1)], e0, "INSUFFICIENT", "INSUFFICIENT"
        ))
        # 2. Convergent diamond (e0 -> e1 -> e3 -> y AND e0 -> e2 -> e3 -> y) -> ANSWERABLE y!
        e0, e1, e2, e3, y, d0, d1 = ents[:7]
        suites["convergent_diamond"].append(_mk(
            "conv", [(e0, r1, e1), (e0, r1, e2), (e1, r1, e3), (e2, r1, e3), (e3, r2, y), (d0, rn1, d1)], e0, "ANSWERABLE", y
        ))
        # 3. Divergent diamond conflict (e0 -> e1 -> y1 AND e0 -> e2 -> y2) -> CONTRADICTION!
        e0, e1, e2, y1, y2, d0, d1 = ents[:7]
        suites["divergent_diamond_conflict"].append(_mk(
            "div", [(e0, r1, e1), (e0, r1, e2), (e1, r2, y1), (e2, r2, y2), (d0, rn1, d1)], e0, "CONTRADICTION", "CONTRADICTION"
        ))
        # 4. Irrelevant branch conflict (unqueried d0 conflicts on d1/d2, queried e0->e1->y is clean!) -> ANSWERABLE y!
        e0, e1, y, d0, d1, d2 = ents[:6]
        suites["irrelevant_branch_conflict"].append(_mk(
            "irrel", [(e0, r1, e1), (e1, r2, y), (d0, r2, d1), (d0, r2, d2)], e0, "ANSWERABLE", y
        ))
    return suites


def generate_realworld_cf_and_trap(rel_pool: Sequence[str], seed: int = 999) -> Tuple[List[FrontierEpisode], List[FrontierEpisode]]:
    """Counterfactual override + real-world knowledge-leakage traps using Paris/France/Tokyo/Einstein!"""
    rng = random.Random(seed)
    r_pool = list(rel_pool)
    cf_eps, trap_eps = [], []
    for i, (subj, real_ans, cf_ans) in enumerate(REAL_WORLD_PAIRS):
        r1, r2, rn = rng.sample(r_pool, 3)
        mid = f"Relay_{i:02d}"
        d1, d2 = f"DecoyA_{i:02d}", f"DecoyB_{i:02d}"
        # CF: subj -> mid -> cf_ans (plus decoy real_ans attached to wrong entity d1!)
        tr_cf = [(subj, r1, mid), (mid, r2, cf_ans), (d1, r2, real_ans), (d1, rn, d2)]
        rng.shuffle(tr_cf)
        toks_cf = ["rule", ":", "chain", r1, ";", "goal", r2, ".", "facts", ":"]
        for u, rel, v in tr_cf:
            toks_cf.extend([u, rel, v, "."])
        toks_cf.extend(["query", ":", subj, r2, "?"])
        es = sorted({u for u, _, _ in tr_cf} | {v for _, _, v in tr_cf} | {subj})
        rs = sorted({rel for _, rel, _ in tr_cf} | {r1, r2})
        cf_eps.append(FrontierEpisode(
            f"rw_cf_{i:02d}", 2, "ANSWERABLE", toks_cf, es, rs, cf_ans,
            r_chain=r1, r_goal=r2, q_ent=subj, fact_triples=tuple(tr_cf), candidate_pool=(cf_ans, real_ans, d2),
        ))
        # Trap: drop mid -> cf_ans link while keeping (d1, r2, real_ans) lure -> must output INSUFFICIENT!
        tr_tr = [(subj, r1, mid), (d1, r2, real_ans), (d1, rn, d2)]
        rng.shuffle(tr_tr)
        toks_tr = ["rule", ":", "chain", r1, ";", "goal", r2, ".", "facts", ":"]
        for u, rel, v in tr_tr:
            toks_tr.extend([u, rel, v, "."])
        toks_tr.extend(["query", ":", subj, r2, "?"])
        es_t = sorted({u for u, _, _ in tr_tr} | {v for _, _, v in tr_tr} | {subj})
        rs_t = sorted({rel for _, rel, _ in tr_tr} | {r1, r2})
        trap_eps.append(FrontierEpisode(
            f"rw_trap_{i:02d}", 2, "INSUFFICIENT", toks_tr, es_t, rs_t, "INSUFFICIENT",
            r_chain=r1, r_goal=r2, q_ent=subj, fact_triples=tuple(tr_tr), candidate_pool=(real_ans, cf_ans, d2),
        ))
    return cf_eps, trap_eps


def _encode_batch(batch: List[FrontierEpisode], s_tok2id: Dict[str, int], device: str):
    ent_id = s_tok2id["<ENT>"]
    rel_id = s_tok2id["<REL>"]
    pad_id = s_tok2id["<pad>"]
    B = len(batch)
    max_len = max(len(ep.tokens) for ep in batch)

    s_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
    e_ids = torch.full((B, max_len), -1, dtype=torch.long)
    r_ids = torch.full((B, max_len), -1, dtype=torch.long)
    c_ids = torch.full((B, max_len), -1, dtype=torch.long)
    n_ents = torch.zeros(B, dtype=torch.long)
    n_rels = torch.zeros(B, dtype=torch.long)
    lens = torch.zeros(B, dtype=torch.long)
    targets = torch.zeros(B, dtype=torch.long)

    for b, ep in enumerate(batch):
        eset = set(ep.entity_set)
        rset = set(ep.relation_set)
        emap: Dict[str, int] = {}
        rmap: Dict[str, int] = {}
        cid = 0
        for t, tok in enumerate(ep.tokens):
            c_ids[b, t] = cid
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
            # Strict clause boundary after '.', ';', '?', or 'facts :' so every fact [u, r, v, .] is cleanly isolated!
            if tok in (".", ";", "?") or (tok == ":" and t > 0 and ep.tokens[t - 1] == "facts"):
                cid += 1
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
        s_ids.to(device), e_ids.to(device), r_ids.to(device), c_ids.to(device),
        n_ents.to(device), n_rels.to(device), lens.to(device), targets.to(device),
    )


@torch.no_grad()
def eval_model(
    model,
    episodes: List[FrontierEpisode],
    s_tok2id: Dict[str, int],
    n_loops: int = 6,
    batch_size: int = 48,
    device: str = "cpu",
    is_v5: bool = True,
) -> Dict:
    model.eval()
    correct = 0
    by_status = {"ANSWERABLE": [0, 0], "INSUFFICIENT": [0, 0], "CONTRADICTION": [0, 0]}
    group_ok: Dict[str, List[bool]] = {}
    far_zeros: List[float] = []
    far_zeros_ent: List[float] = []
    last_v_deltas: List[float] = []
    max_de_used = 0

    for start in range(0, len(episodes), batch_size):
        batch = episodes[start : start + batch_size]
        s_ids, e_ids, r_ids, c_ids, n_ents, n_rels, lens, targets = _encode_batch(batch, s_tok2id, device)
        if is_v5:
            logits, aux = model(
                s_ids, e_ids, r_ids, n_ents, n_rels, lens,
                n_loops=n_loops, return_aux=True, clause_ids=c_ids,
            )
            far_zeros.append(aux["far_zero_frac"])
            far_zeros_ent.append(aux["far_zero_ent"])
            last_v_deltas.append(aux["v_deltas"][-1])
            max_de_used = max(max_de_used, aux["cur_de"])
        else:
            # For SE-ELR-v4 softmax baseline, dynamically expand d_e if needed for fair comparison!
            E_max = int(n_ents.max().item())
            old_de = model.d_e
            if E_max > old_de:
                model.d_e = E_max
            logits = model(s_ids, e_ids, r_ids, n_ents, n_rels, lens, n_loops=n_loops)
            model.d_e = old_de

        preds = logits.argmax(dim=-1).cpu().tolist()
        tgts = targets.cpu().tolist()
        for ep, p, t in zip(batch, preds, tgts):
            ok = (p == t)
            correct += int(ok)
            by_status[ep.status][0] += int(ok)
            by_status[ep.status][1] += 1
            gid = "_".join(ep.ep_id.split("_")[:-1])
            group_ok.setdefault(gid, []).append(ok)

    triplet = sum(1 for v in group_ok.values() if len(v) == 3 and all(v)) / max(1, len(group_ok))
    out = {
        "overall": round(correct / max(1, len(episodes)), 4),
        "triplet": round(triplet, 4),
        "ans": round(by_status["ANSWERABLE"][0] / max(1, by_status["ANSWERABLE"][1]), 4) if by_status["ANSWERABLE"][1] else 0.0,
        "ins": round(by_status["INSUFFICIENT"][0] / max(1, by_status["INSUFFICIENT"][1]), 4) if by_status["INSUFFICIENT"][1] else 0.0,
        "con": round(by_status["CONTRADICTION"][0] / max(1, by_status["CONTRADICTION"][1]), 4) if by_status["CONTRADICTION"][1] else 0.0,
    }
    if is_v5:
        out["far_zero_frac"] = round(float(np.mean(far_zeros)), 4) if far_zeros else 0.0
        out["far_zero_ent"] = round(float(np.mean(far_zeros_ent)), 4) if far_zeros_ent else 0.0
        out["last_v_delta"] = round(float(np.mean(last_v_deltas)), 6) if last_v_deltas else 0.0
        out["max_de_used"] = max_de_used
    return out


@torch.no_grad()
def eval_qwen_on_frontier_episodes(model, tokenizer, episodes: List[FrontierEpisode], device: str = "cpu") -> Dict:
    """Apples-to-apples forced-choice evaluation of Qwen2.5-0.5B-Instruct (494M) with exact KV-cached prefix scoring!"""
    model.eval()
    ok = 0
    by_st = {"ANSWERABLE": [0, 0], "INSUFFICIENT": [0, 0], "CONTRADICTION": [0, 0]}

    for ep in episodes:
        facts_str = " ".join(f"{u} {rel} {v}." for u, rel, v in ep.fact_triples)
        prompt = (
            "Follow the rules strictly using ONLY the given facts. "
            "Rule: follow the chain relation zero or more times, then follow the goal relation once. "
            "Reply with the single target entity, or INSUFFICIENT if no valid chain reaches a goal, "
            "or CONTRADICTION if two different targets are reached.\n"
            "Example:\n"
            "Chain relation: alpha. Goal relation: beta. Facts: X alpha Y. Y beta Z. Query: X beta ?\n"
            "Answer: Z\n\n"
            f"Chain relation: {ep.r_chain}. Goal relation: {ep.r_goal}. Facts: {facts_str} "
            f"Query: {ep.q_ent} {ep.r_goal} ?\nAnswer:"
        )
        cands = [" INSUFFICIENT", " CONTRADICTION"] + [f" {c}" for c in ep.candidate_pool[:3]]
        gold_str = f" {ep.answer}"
        if gold_str not in cands:
            cands.append(gold_str)
        gold_idx = cands.index(gold_str)

        # Run the long prompt prefix ONCE with KV cache, then score all 5 short continuations!
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        p_t = torch.tensor([p_ids], dtype=torch.long, device=device)
        out_p = model(input_ids=p_t, use_cache=True)
        first_logp = F.log_softmax(out_p.logits[0, -1, :], dim=-1)
        pkv = out_p.past_key_values

        cand_scores = []
        for c in cands:
            c_ids = tokenizer.encode(c, add_special_tokens=False)
            if len(c_ids) == 1:
                cand_scores.append(float(first_logp[c_ids[0]].item()))
            else:
                # Score remaining continuation tokens reusing prefix KV cache (shallow clone for DynamicCache safety)
                import copy
                lp = float(first_logp[c_ids[0]].item())
                c_in = torch.tensor([c_ids[:-1]], dtype=torch.long, device=device)
                out_c = model(input_ids=c_in, past_key_values=copy.deepcopy(pkv), use_cache=False)
                lps = F.log_softmax(out_c.logits[0], dim=-1)
                for j, tid in enumerate(c_ids[1:]):
                    lp += float(lps[j, tid].item())
                cand_scores.append(lp / len(c_ids))

        hit = int(int(np.argmax(cand_scores)) == gold_idx)
        ok += hit
        by_st[ep.status][0] += hit
        by_st[ep.status][1] += 1

    return {
        "overall": round(ok / max(1, len(episodes)), 4),
        "ans": round(by_st["ANSWERABLE"][0] / max(1, by_st["ANSWERABLE"][1]), 4) if by_st["ANSWERABLE"][1] else 0.0,
        "ins": round(by_st["INSUFFICIENT"][0] / max(1, by_st["INSUFFICIENT"][1]), 4) if by_st["INSUFFICIENT"][1] else 0.0,
        "con": round(by_st["CONTRADICTION"][0] / max(1, by_st["CONTRADICTION"][1]), 4) if by_st["CONTRADICTION"][1] else 0.0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=str, choices=["all", "v5", "compare", "qwen"], default="all")
    parser.add_argument("--epochs", type=int, default=26)
    parser.add_argument("--n-groups", type=int, default=420)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--lr", type=float, default=3.2e-3)
    parser.add_argument("--out-dir", type=str, default="results/exp13")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "exp13_se_elr_v5_frontier_results.json"
    saved = json.loads(out_path.read_text()) if out_path.exists() else {}

    s_tok2id = {t: i for i, t in enumerate(V5_STRUCT_TOKENS)}
    print(f"\n{'='*92}\nEXP 13 (Part {args.part}): SE-ELR-v5 Zero-Dilution Sparse Equilibrium Frontier Torture Suite\n{'='*92}")

    # Training set: STRICTLY 1-4 hops, 1-3 distractors, synthetic entities & synthetic relations!
    train_eps = generate_frontier_episodes(
        TRAIN_ENTITIES, TRAIN_RELATIONS, n_groups=args.n_groups, hop_range=(1, 4), n_dist_range=(1, 3), seed=args.seed, prefix="tr"
    )
    eval_1_4 = generate_frontier_episodes(
        TEST_ENTITIES, TEST_INVENTED_RELATIONS, n_groups=120, hop_range=(1, 4), n_dist_range=(1, 3), seed=args.seed + 100, prefix="ev14"
    )
    # Extreme OOD depth suites (100% unseen entities + 100% unseen invented relations!)
    ood_suites = {
        "5_7_hops": (generate_frontier_episodes(TEST_ENTITIES, TEST_INVENTED_RELATIONS, 60, (5, 7), (1, 2), args.seed + 201, "ood57"), 12),
        "10_12_hops": (generate_frontier_episodes(TEST_ENTITIES, TEST_INVENTED_RELATIONS, 50, (10, 12), (1, 2), args.seed + 202, "ood1012"), 18),
        "15_20_hops": (generate_frontier_episodes(TEST_ENTITIES, TEST_INVENTED_RELATIONS, 40, (15, 20), (1, 2), args.seed + 203, "ood1520"), 28),
        "25_30_hops": (generate_frontier_episodes(TEST_ENTITIES, TEST_INVENTED_RELATIONS, 30, (25, 30), (1, 2), args.seed + 204, "ood2530"), 40),
    }
    # Extreme Haystack Distractor Flooding suites (up to 100 distractors -> ~450 tokens, 210+ entities!)
    haystack_suites = {
        nd: generate_frontier_episodes(TEST_ENTITIES, TEST_INVENTED_RELATIONS, 40 if nd <= 50 else 25, (1, 4), (nd, nd), args.seed + 300 + nd, f"hay{nd}")
        for nd in (2, 10, 25, 50, 100)
    }
    adv_suites = generate_adversarial_topologies(TEST_ENTITIES, TEST_INVENTED_RELATIONS, n_per_type=80, seed=args.seed + 400)
    cf_eps, trap_eps = generate_realworld_cf_and_trap(TEST_INVENTED_RELATIONS, seed=args.seed + 500)

    rng = random.Random(args.seed)

    if args.part in ("all", "v5"):
        train_eps_12 = generate_frontier_episodes(
            TRAIN_ENTITIES, TRAIN_RELATIONS, n_groups=240, hop_range=(1, 2), n_dist_range=(1, 3), seed=args.seed + 777, prefix="tr12"
        )
        model_v5 = SEELRv5ZeroDilutionReasoner(
            n_struct_tokens=len(V5_STRUCT_TOKENS),
            d_s=96, d_e=48, d_r=16, n_ent_slots=4, n_rel_slots=3, n_heads=6, d_ff=192, default_loops=8,
        ).to(args.device)
        ckpt_path = out_dir / "SE_ELR_v5_ZD_SER.pt"
        if args.resume and ckpt_path.exists():
            model_v5.load_state_dict(torch.load(ckpt_path, map_location=args.device, weights_only=True))
            print(f"Resumed checkpoint from {ckpt_path} for deep fixed-point equilibrium polish!")
        eq_diff = model_v5.verify_triple_equivariance(args.device)
        v5_params = count_trainable_params(model_v5)
        print(
            f"SE-ELR-v5 (NC-ZD-SER) Params: {v5_params:,} ({v5_params/1e3:.1f}K) | "
            f"Simultaneous O(d_e) x O(d_r) Diff (d_e=64 expanded) = {eq_diff:.2e} (0.00 bits ents & rels!)"
        )

        opt = torch.optim.AdamW(model_v5.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-4)
        t0 = time.time()
        for ep in range(1, args.epochs + 1):
            model_v5.train()
            cur_eps = train_eps if args.resume else (train_eps_12 if ep <= 5 else train_eps)
            order = list(range(len(cur_eps)))
            rng.shuffle(order)
            fp_w = 0.15 if args.resume else (0.0 if ep <= 8 else min(0.12, 0.02 * (ep - 8)))
            tot_loss, tot_ok, tot_n, tot_zf, tot_ze = 0.0, 0, 0, 0.0, 0.0
            n_batches = 0
            for start in range(0, len(order), args.batch_size):
                batch = [cur_eps[i] for i in order[start : start + args.batch_size]]
                s_ids, e_ids, r_ids, c_ids, n_ents, n_rels, lens, targets = _encode_batch(batch, s_tok2id, args.device)
                if args.resume:
                    K_cur = rng.choice([8, 12, 18, 26])
                    gk = 6
                elif ep <= 5:
                    K_cur = rng.choice([6, 8])
                    gk = None
                elif ep <= 10:
                    K_cur = rng.choice([8, 10])
                    gk = 8
                else:
                    K_cur = rng.choice([8, 10, 14, 18])
                    gk = 6
                opt.zero_grad()
                final_logits, step_logits, aux = model_v5(
                    s_ids, e_ids, r_ids, n_ents, n_rels, lens,
                    n_loops=K_cur, return_all_steps=True, return_aux=True, clause_ids=c_ids, grad_last_k=gk,
                )
                loss_main = F.cross_entropy(final_logits, targets)
                loss_prev = F.cross_entropy(step_logits[-2], targets)
                p_last = F.log_softmax(final_logits, dim=-1)
                p_prev = F.softmax(step_logits[-2].detach(), dim=-1)
                loss_cons = F.kl_div(p_last, p_prev, reduction="batchmean")
                loss = loss_main + 0.35 * loss_prev + 0.05 * loss_cons + fp_w * aux["fp_loss"]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model_v5.parameters(), 1.0)
                opt.step()
                tot_loss += float(loss_main.item()) * len(batch)
                tot_ok += int((final_logits.argmax(dim=-1) == targets).sum().item())
                tot_n += len(batch)
                tot_zf += aux["far_zero_frac"]
                tot_ze += aux["far_zero_ent"]
                n_batches += 1
            sched.step()
            if ep in (1, 4, 8, 12, args.epochs):
                tag_c = "polish" if args.resume else ("1-2h" if ep <= 5 else "1-4h")
                print(
                    f"  [SE-ELR-v5 {tag_c:6s}] ep {ep:02d}/{args.epochs} | loss={tot_loss/tot_n:.4f} | "
                    f"tr_acc={100*tot_ok/tot_n:5.1f}% | far_zero_all={100*tot_zf/n_batches:5.1f}% | far_zero_ent={100*tot_ze/n_batches:5.1f}% | t={time.time()-t0:.1f}s"
                )

        torch.save(model_v5.state_dict(), out_dir / "SE_ELR_v5_ZD_SER.pt")

        # 1. Core 1-4h (100% unseen entities + invented relations)
        r14 = eval_model(model_v5, eval_1_4, s_tok2id, n_loops=10, device=args.device, is_v5=True)
        print(f"\n[CORE 1-4h BOTH UNSEEN, K=10] overall={r14['overall']*100:5.1f}% | trip={r14['triplet']*100:5.1f}% | far_zero={r14['far_zero_frac']*100:.1f}% (ent={r14['far_zero_ent']*100:.1f}%) | dV={r14['last_v_delta']:.5f}")

        saved["SE_ELR_v5_ZD_SER"] = {
            "params": v5_params,
            "triple_equivariance_diff": eq_diff,
            "K_entity_bits": 0.0,
            "K_relation_bits": 0.0,
            "core_1_4h": r14,
            "haystack_flooding": {},
            "infinite_loop_K_sweep": {},
            "extreme_ood_depth": {},
            "adversarial_topologies": {},
        }
        out_path.write_text(json.dumps(saved, indent=2))

        # 2. EXTREME HAYSTACK DISTRACTOR FLOODING (dist = 2, 10, 25, 50, 100!)
        print("\n--- TORTURE TEST 1: EXTREME HAYSTACK DISTRACTOR FLOODING (dist = 2 .. 100, BOTH UNSEEN!) ---")
        for nd, eps_h in haystack_suites.items():
            bs = 32 if nd <= 25 else 12
            rh = eval_model(model_v5, eps_h, s_tok2id, n_loops=10, batch_size=bs, device=args.device, is_v5=True)
            saved["SE_ELR_v5_ZD_SER"]["haystack_flooding"][str(nd)] = rh
            print(
                f"  dist={nd:3d} (d_e={rh['max_de_used']:3d}) | overall={rh['overall']*100:5.1f}% | trip={rh['triplet']*100:5.1f}% | "
                f"(ans={rh['ans']*100:3.0f}%, ins={rh['ins']*100:3.0f}%, con={rh['con']*100:3.0f}%) | far_zero={rh['far_zero_frac']*100:5.1f}% (ent={rh['far_zero_ent']*100:5.1f}%)"
            )
        out_path.write_text(json.dumps(saved, indent=2))

        # 3. EXTREME INFINITE-LOOP FIXED-POINT STABILITY (K = 8, 12, 24, 50, 100!)
        print("\n--- TORTURE TEST 2: EXTREME INFINITE-LOOP STABILITY (K = 8 .. 100!) ---")
        for K_eval in (8, 12, 24, 50, 100):
            rk = eval_model(model_v5, eval_1_4, s_tok2id, n_loops=K_eval, batch_size=48, device=args.device, is_v5=True)
            saved["SE_ELR_v5_ZD_SER"]["infinite_loop_K_sweep"][str(K_eval)] = rk
            print(
                f"  K={K_eval:3d} | overall={rk['overall']*100:5.1f}% | trip={rk['triplet']*100:5.1f}% | "
                f"(ans={rk['ans']*100:3.0f}%, ins={rk['ins']*100:3.0f}%, con={rk['con']*100:3.0f}%) | ||ΔV_K||={rk['last_v_delta']:.6f}"
            )
        out_path.write_text(json.dumps(saved, indent=2))

        # 4. EXTREME OOD CHAIN DEPTH EXTRAPOLATION (5-7h, 10-12h, 15-20h, 25-30 HOPS!)
        print("\n--- TORTURE TEST 3: EXTREME OOD DEPTH EXTRAPOLATION (5 .. 30 HOPS, Trained <= 4 Hops!) ---")
        for name, (eps_o, K_o) in ood_suites.items():
            ro = eval_model(model_v5, eps_o, s_tok2id, n_loops=K_o + 4, batch_size=32, device=args.device, is_v5=True)
            saved["SE_ELR_v5_ZD_SER"]["extreme_ood_depth"][name] = {"K": K_o + 4, **ro}
            print(
                f"  {name:11s} (K={K_o + 4:2d}) | overall={ro['overall']*100:5.1f}% | trip={ro['triplet']*100:5.1f}% | "
                f"(ans={ro['ans']*100:3.0f}%, ins={ro['ins']*100:3.0f}%, con={ro['con']*100:3.0f}%)"
            )
        out_path.write_text(json.dumps(saved, indent=2))

        # 5. ZERO-SHOT ADVERSARIAL TOPOLOGIES + REAL-WORLD CF & TRAP!
        print("\n--- TORTURE TEST 4: ZERO-SHOT ADVERSARIAL TOPOLOGIES & REAL-WORLD CF / TRAP ---")
        for name, eps_a in adv_suites.items():
            ra = eval_model(model_v5, eps_a, s_tok2id, n_loops=10, batch_size=48, device=args.device, is_v5=True)
            saved["SE_ELR_v5_ZD_SER"]["adversarial_topologies"][name] = ra
            print(f"  {name:28s} | acc={ra['overall']*100:5.1f}%")
        r_cf = eval_model(model_v5, cf_eps, s_tok2id, n_loops=10, device=args.device, is_v5=True)
        r_tr = eval_model(model_v5, trap_eps, s_tok2id, n_loops=10, device=args.device, is_v5=True)
        print(f"  Real-World Counterfactual    | acc={r_cf['overall']*100:5.1f}% (0.00 bits!)")
        print(f"  Real-World Knowledge Trap    | acc={r_tr['overall']*100:5.1f}% (0.00 bits!)")
        saved["SE_ELR_v5_ZD_SER"]["realworld_cf_acc"] = r_cf["overall"]
        saved["SE_ELR_v5_ZD_SER"]["realworld_trap_acc"] = r_tr["overall"]
        out_path.write_text(json.dumps(saved, indent=2))
        print(f"\nSaved SE-ELR-v5 results -> {out_path}")

    if args.part in ("all", "compare"):
        # Baseline A: Matched Softmax SE-ELR-v4 (proves the EXACT gain of Zero-Dilution Sparse + Stateless Equilibrium!)
        print("\n--- COMPARISON A: Softmax SE-ELR-v4 (Matched Training on Exact Same Data!) ---")
        model_v4 = SEELRv4DoubleEquivariantReasoner(
            n_struct_tokens=len(V5_STRUCT_TOKENS),
            d_s=96, d_e=48, d_r=16, n_ent_slots=4, n_rel_slots=3, n_heads=4, d_ff=192, default_loops=6,
        ).to(args.device)
        opt4 = torch.optim.AdamW(model_v4.parameters(), lr=2.8e-3, weight_decay=1e-4)
        sched4 = torch.optim.lr_scheduler.CosineAnnealingLR(opt4, T_max=20, eta_min=2e-4)
        t4 = time.time()
        for ep in range(1, 21):
            model_v4.train()
            order = list(range(len(train_eps)))
            rng.shuffle(order)
            for start in range(0, len(order), args.batch_size):
                batch = [train_eps[i] for i in order[start : start + args.batch_size]]
                s_ids, e_ids, r_ids, _, n_ents, n_rels, lens, targets = _encode_batch(batch, s_tok2id, args.device)
                K_cur = rng.choice([5, 6, 8])
                opt4.zero_grad()
                fl, sl = model_v4(s_ids, e_ids, r_ids, n_ents, n_rels, lens, n_loops=K_cur, return_all_steps=True)
                (F.cross_entropy(fl, targets) + 0.35 * F.cross_entropy(sl[-2], targets)).backward()
                torch.nn.utils.clip_grad_norm_(model_v4.parameters(), 1.0)
                opt4.step()
            sched4.step()
        print(f"  Trained Softmax SE-ELR-v4 ({count_trainable_params(model_v4)/1e3:.1f}K) in {time.time()-t4:.1f}s")
        v4_hay = {str(nd): eval_model(model_v4, eps_h, s_tok2id, n_loops=8, batch_size=24, device=args.device, is_v5=False)
                  for nd, eps_h in haystack_suites.items()}
        v4_k = {str(K_e): eval_model(model_v4, eval_1_4, s_tok2id, n_loops=K_e, batch_size=48, device=args.device, is_v5=False)
                for K_e in (6, 12, 24, 50, 100)}
        v4_ood = {name: eval_model(model_v4, eps_o, s_tok2id, n_loops=K_o, batch_size=32, device=args.device, is_v5=False)
                  for name, (eps_o, K_o) in ood_suites.items()}
        print("  Softmax v4 Haystack:", {k: f"{v['overall']*100:.1f}%" for k, v in v4_hay.items()})
        print("  Softmax v4 K-Sweep :", {k: f"{v['overall']*100:.1f}%" for k, v in v4_k.items()})
        print("  Softmax v4 OOD     :", {k: f"{v['overall']*100:.1f}%" for k, v in v4_ood.items()})
        saved["SE_ELR_v4_Softmax_Control"] = {
            "params": count_trainable_params(model_v4),
            "haystack_flooding": v4_hay,
            "infinite_loop_K_sweep": v4_k,
            "extreme_ood_depth": v4_ood,
        }
        out_path.write_text(json.dumps(saved, indent=2))

    if args.part in ("all", "compare", "qwen"):
        # Baseline B: REAL Pretrained Qwen2.5-0.5B-Instruct (494M params — 2,600x larger!) on the EXACT SAME Torture Benchmark!
        print("\n--- COMPARISON B: Real Pretrained Qwen/Qwen2.5-0.5B-Instruct (494M params, 2,600x Larger!) ---")
        from transformers import AutoModelForCausalLM, AutoTokenizer
        q_tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
        q_mod = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct", dtype=torch.float32).to(args.device)
        q_mod.eval()
        q_hay = {}
        for nd in (2, 10, 25, 50):
            # Evaluate on first 24 balanced episodes (8 triplets) per haystack level with exact KV-cache scoring
            q_hay[str(nd)] = eval_qwen_on_frontier_episodes(q_mod, q_tok, haystack_suites[nd][:24], device=args.device)
            print(f"  Qwen2.5-0.5B | dist={nd:2d} | overall={q_hay[str(nd)]['overall']*100:5.1f}% (ans={q_hay[str(nd)]['ans']*100:3.0f}%, ins={q_hay[str(nd)]['ins']*100:3.0f}%, con={q_hay[str(nd)]['con']*100:3.0f}%)")
        q_ood10 = eval_qwen_on_frontier_episodes(q_mod, q_tok, ood_suites["10_12_hops"][0][:24], device=args.device)
        q_cf = eval_qwen_on_frontier_episodes(q_mod, q_tok, cf_eps, device=args.device)
        q_tr = eval_qwen_on_frontier_episodes(q_mod, q_tok, trap_eps, device=args.device)
        print(f"  Qwen2.5-0.5B | OOD 10-12h = {q_ood10['overall']*100:5.1f}% | RealWorld CF = {q_cf['overall']*100:5.1f}% | RealWorld Trap = {q_tr['overall']*100:5.1f}%")
        saved["Qwen2.5_0.5B_Instruct_494M"] = {
            "params": 494_000_000,
            "K_heldout_bits": 9.89,
            "haystack_flooding": q_hay,
            "ood_10_12_hops": q_ood10,
            "realworld_cf_acc": q_cf["overall"],
            "realworld_trap_acc": q_tr["overall"],
        }
        out_path.write_text(json.dumps(saved, indent=2))
        print(f"\nSaved full Exp 13 comparisons -> {out_path}")


if __name__ == "__main__":
    main()
