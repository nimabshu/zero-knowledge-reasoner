#!/usr/bin/env python3
"""Experiment 16 (Phase 4 — Zero-Oracle Raw-Text Orbital-Decoupled LLM vs. Qwen2.5-1.5B-Instruct Direct & CoT):

Directly resolves EVERY critique of Exp 14 with zero oracle crutches and a 3x larger frontier baseline:
  1. ZERO ORACLE ENTITY SPANS AT TEST TIME (`SyntacticSelfBlinder` on 100% RAW UNMASKED ENGLISH!):
       - A lightweight 2-layer BIO tagger (`~85K` params) over frozen `Qwen2.5-0.5B` Layer-6 (syntactic layer)
         is trained STRICTLY on synthetic training templates with synthetic codes, multi-word phrases, AND
         lowercase common-noun phrases (`copper cable`, `red crate`, `glass valve`) so it CANNOT cheat with
         capitalization rules and NEVER sees ANY real-world entity (`France`, `Paris`, `Einstein`, `Everest`).
       - At test time, ONLY the 100% RAW UNMASKED ENGLISH STRING enters the pipeline!
         `SelfBlinder` detects spans automatically, replaces each span with `"Entity"`, and assigns O(d_e)
         codes strictly by predicted surface-string equality.
       - Reports exact Span Precision / Recall / F1, exact Real-World Entity Leakage Rate (%), AND compares
         100% Raw-Text Zero-Oracle End-to-End accuracy directly against an Oracle-Span Upper Bound!
  2. ZERO ORACLE `clause_ids` + PER-SENTENCE ENTITY-BLIND `Qwen2.5-L12` ENCODING:
       - Each blinded sentence is encoded independently by frozen `Qwen2.5-0.5B` Layer-12 -> BIT-FOR-BIT
         zero causal prefix drift even under 20 unseen-paraphrase distractor sentences (solving Exp 14 S6 ins drop!).
       - Concatenated Layer-12 token embeddings enter `SE-ELR-v6` (`ZOR-SER`) with ZERO `clause_ids`
         (learns its own sentence walls `b_tok` from Layer-12 embeddings!).
  3. NON-TRIVIAL DEFEASIBLE NON-MONOTONIC BLOCKING IN NATURAL ENGLISH (Breaks Plain BFS!):
       - 40% of INSUFFICIENT episodes contain a COMPLETE unbroken English chain invalidated ONLY by a
         zero-shot unseen blocking sentence (`"Urgent bulletin: Albert Einstein has been decommissioned..."`)!
       - ~35% of ANSWERABLE episodes contain decoy blocking sentences on irrelevant distractor entities!
  4. FAIR, STRONG PRETRAINED BASELINE (`Qwen/Qwen2.5-1.5B-Instruct`, 1.54B params — ~5,000x larger!):
       - Evaluated on 60 balanced episodes per suite (plus all 20 RW-CF and 20 RW-Trap) under BOTH:
         (a) KV-cached forced-choice scoring (`--part qwen15b_fc`), AND
         (b) Free-form Chain-of-Thought (`CoT`) greedy generation (`--part qwen15b_cot`) with native chat template!
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from zkr.denovo.models_v5 import SEELRv5ZeroDilutionReasoner
from zkr.denovo.train_eval import count_trainable_params


# --- TRAINING ENTITIES: 1-word & 2-word synthetic codes, names, & LOWERCASE nouns (ZERO real-world names!) ---
TRAIN_ENTITIES = (
    [f"Unit_{i:02d}" for i in range(30)]
    + [
        "Kestrel", "Vesper", "Beryl", "Cinder", "Onyx", "Quarry", "Trellis", "Spindle",
        "Harrow", "Garnet", "Gable", "Lintel", "Warden", "Saffron", "Pylon", "Caldera",
        "Marrow", "Tarn", "Sluice", "Brimstone",
    ]
    + [
        "canteen", "anvil", "compass", "bucket", "saddle", "kettle", "hammer", "chisel",
        "hinge", "pulley", "gasket", "spigot", "bellows", "shutter", "latch",
    ]
    + [
        "North Relay", "South Depot", "East Beacon", "West Anchor", "Alpha Station", "Beta Sector",
        "Gamma Vault", "Delta Hub", "Omega Gate", "Prime Node", "Vector Bay", "Signal Tower",
        "Orbit Dock", "Core Module", "Relay Annex", "Grid Point", "Pulse Yard", "Apex Wing",
        "Outer Ring", "Inner Spire",
    ]
    + [
        "copper cable", "red crate", "glass valve", "iron pipe", "stone bridge", "timber deck",
        "steel hatch", "brass lever", "amber lamp", "silver tray", "clay vessel", "oak barrel",
        "cedar beam", "flint shard", "linen pouch", "bronze dial", "slate slab", "ivory tile",
        "nickel wire", "cobalt disk", "pewter cup", "maple plank", "birch frame", "nickel bolt",
        "zinc plate",
    ]
)

# --- 100% DISJOINT UNSEEN TEST ENTITIES (real people/places + unseen lowercase common-noun phrases!) ---
UNSEEN_REAL_MULTIWORD = [
    "Marie Curie", "Albert Einstein", "Isaac Newton", "Charles Darwin", "Nikola Tesla",
    "Ada Lovelace", "Alan Turing", "Rosalind Franklin", "Galileo Galilei", "Carl Sagan",
    "Mount Everest", "Mount Kilimanjaro", "Lake Victoria", "Amazon River", "Nile River",
    "Pacific Ocean", "Atlantic Ocean", "Sahara Desert", "Gobi Desert", "Alps Range",
    "New Zealand", "South Korea", "Costa Rica", "Sri Lanka", "United Kingdom",
    "Buenos Aires", "Cape Town", "Rio Janeiro", "San Francisco", "Hong Kong",
    "Solar System", "Milky Way", "Halley Comet", "Saturn Rings", "Europa Moon",
    "Carbon Dioxide", "Liquid Nitrogen", "Iron Oxide", "Gold Alloy", "Quartz Crystal",
    "Red Sea", "Black Forest", "Blue Ridge", "White Cliffs", "Green Valley",
    "Silver Lake", "Amber Bay", "Granite Peak", "Basalt Canyon", "Coral Atoll",
]

UNSEEN_LOWERCASE_ENTITIES = [
    "basalt tunnel", "solar array", "quartz chamber", "velvet case", "marble arch", "coral shelf",
    "granite ledge", "obsidian tile", "titanium rod", "ceramic jar", "walnut chest", "bamboo screen",
    "copper coil", "crimson banner", "emerald prism", "sapphire lens", "platinum ring", "graphite bar",
    "limestone wall", "sandstone step", "redwood gate", "cypress bench", "velvet curtain", "canvas tent",
    "woven basket", "painted lantern", "carved pillar", "polished mirror", "folded chart", "sealed locker",
]

REAL_WORLD_PROSE_TRAPS = [
    ("France", "Paris", "Tokyo"), ("Japan", "Tokyo", "Cairo"), ("Egypt", "Cairo", "Lima"),
    ("Peru", "Lima", "Oslo"), ("Norway", "Oslo", "Rome"), ("Italy", "Rome", "Berlin"),
    ("Germany", "Berlin", "Madrid"), ("Spain", "Madrid", "Ottawa"), ("Canada", "Ottawa", "Seoul"),
    ("Brazil", "Brasilia", "Athens"), ("Greece", "Athens", "Vienna"), ("Austria", "Vienna", "Dublin"),
    ("Albert Einstein", "Relativity", "Gravity"), ("Isaac Newton", "Gravity", "Radium"),
    ("Marie Curie", "Radium", "Evolution"), ("Charles Darwin", "Evolution", "Relativity"),
    ("Mount Everest", "Nepal", "Chile"), ("Amazon River", "Brazil", "Norway"),
    ("Nile River", "Egypt", "Canada"), ("Sahara Desert", "Africa", "Antarctica"),
]

# --- SEEN TRAINING TEMPLATES (simple everyday verbs + blocking) ---
SEEN_CHAIN_TEMPLATES = [
    lambda a, b: f"{a} is located in {b}.",
    lambda a, b: f"{a} sits inside {b}.",
    lambda a, b: f"{a} belongs to {b}.",
    lambda a, b: f"{a} is part of {b}.",
    lambda a, b: f"Note that {a} falls under {b}.",
    lambda a, b: f"Locally, {a} is placed in {b}.",
    lambda a, b: f"{b} contains {a}.",
    lambda a, b: f"{b} encloses {a}.",
    lambda a, b: f"{b} includes {a}.",
    lambda a, b: f"Staff note that {b} holds {a}.",
    lambda a, b: f"{b} covers {a}.",
]
SEEN_GOAL_TEMPLATES = [
    lambda a, b: f"{a} leads directly to {b}.",
    lambda a, b: f"{a} connects to target {b}.",
    lambda a, b: f"{a} points to {b}.",
    lambda a, b: f"Auditors note that {a} links to {b}.",
    lambda a, b: f"{b} is reached from {a}.",
    lambda a, b: f"Target {b} is supplied by {a}.",
    lambda a, b: f"{b} is fed by {a}.",
    lambda a, b: f"Normally, {a} sends output to {b}.",
]
SEEN_BLOCK_TEMPLATES = [
    lambda a: f"{a} is currently blocked.",
    lambda a: f"{a} has been shut down.",
    lambda a: f"Warning: {a} is offline.",
    lambda a: f"Auditors note that {a} is disabled.",
    lambda a: f"Service at {a} is paused.",
]
SEEN_NOISE_TEMPLATES = [
    lambda a, b: f"{a} merely borders {b}.",
    lambda a, b: f"{a} was photographed beside {b}.",
    lambda a, b: f"Previously, {a} traded goods with {b}.",
    lambda a, b: f"Note that {a} sits across from {b}.",
    lambda a, b: f"{a} was mentioned near {b}.",
]
SEEN_QUERY_TEMPLATES = [
    lambda q: f"Question: What target does {q} ultimately lead to?",
    lambda q: f"Question: Which destination is finally reached starting from {q}?",
    lambda q: f"From the notes, which target is reached from {q}?",
]

# --- 100% UNSEEN ZERO-SHOT PARAPHRASES, SUBORDINATE CLAUSES & UNSEEN BLOCKING! ---
UNSEEN_CHAIN_TEMPLATES = [
    lambda a, b: f"According to the report, {a} is situated within {b}.",
    lambda a, b: f"Records indicate that {b} houses {a} inside its boundaries.",
    lambda a, b: f"As noted earlier, {a} lies embedded inside {b}.",
    lambda a, b: f"The region of {b} encompasses {a} completely.",
    lambda a, b: f"Observers verified that {a} resides within {b}.",
]
UNSEEN_GOAL_TEMPLATES = [
    lambda a, b: f"Official logs confirm that {a} routes onward to {b}.",
    lambda a, b: f"The final endpoint {b} is accessed via {a}.",
    lambda a, b: f"In this network, {a} forwards traffic directly into {b}.",
    lambda a, b: f"Destination {b} receives its link straight from {a}.",
]
UNSEEN_BLOCK_TEMPLATES = [
    lambda a: f"Urgent bulletin: {a} has been decommissioned and cannot relay traffic.",
    lambda a: f"Inspectors report that {a} is suspended from all routing.",
    lambda a: f"Operations at {a} were halted indefinitely.",
]
UNSEEN_NOISE_TEMPLATES = [
    lambda a, b: f"Historically, {a} competed in trade against {b}.",
    lambda a, b: f"Tourists frequently compare {a} with {b}.",
]
UNSEEN_QUERY_TEMPLATES = [
    lambda q: f"Based solely on the text, which endpoint does {q} eventually route to?",
    lambda q: f"Using only the stated records, what destination is reached from {q}?",
]


@dataclass
class RawProseSentence:
    raw_text: str
    gold_spans: List[Tuple[int, int, str]]  # (char_start, char_end, entity_name) — used ONLY for training SelfBlinder & auditing test F1/leakage!


@dataclass
class RawProseEpisode:
    ep_id: str
    hops: int
    status: str                  # "ANSWERABLE", "INSUFFICIENT", "CONTRADICTION"
    ins_reason: str              # "none", "broken_link", "defeasible_blocked"
    sentences: List[RawProseSentence]
    raw_text: str                # 100% raw unmasked English passage + question!
    answer: str
    candidate_pool: Tuple[str, ...] = ()
    lure_entity: str = ""


def _render_sent(fn, *ents: str) -> RawProseSentence:
    markers = [f"__E{i}__" for i in range(len(ents))]
    s = fn(*markers)
    raw_out = []
    spans: List[Tuple[int, int, str]] = []
    i = 0
    while i < len(s):
        cands = []
        for idx, m in enumerate(markers):
            p = s.find(m, i)
            if p >= 0:
                cands.append((p, m, ents[idx]))
        if not cands:
            raw_out.append(s[i:])
            break
        p, m, val = min(cands, key=lambda x: x[0])
        if p > i:
            raw_out.append(s[i:p])
        cs = sum(len(x) for x in raw_out)
        raw_out.append(val)
        ce = cs + len(val)
        spans.append((cs, ce, val))
        i = p + len(m)
    return RawProseSentence("".join(raw_out), spans)


def generate_raw_prose_episodes(
    entity_pool: Sequence[str],
    n_groups: int,
    hop_range: Tuple[int, int] = (1, 4),
    n_dist_range: Tuple[int, int] = (2, 4),
    unseen_paraphrase: bool = False,
    seed: int = 42,
    prefix: str = "rp",
) -> List[RawProseEpisode]:
    rng = random.Random(seed)
    pool = list(entity_pool)
    ch_t = UNSEEN_CHAIN_TEMPLATES if unseen_paraphrase else SEEN_CHAIN_TEMPLATES
    gl_t = UNSEEN_GOAL_TEMPLATES if unseen_paraphrase else SEEN_GOAL_TEMPLATES
    bl_t = UNSEEN_BLOCK_TEMPLATES if unseen_paraphrase else SEEN_BLOCK_TEMPLATES
    ns_t = UNSEEN_NOISE_TEMPLATES if unseen_paraphrase else SEEN_NOISE_TEMPLATES
    q_t = UNSEEN_QUERY_TEMPLATES if unseen_paraphrase else SEEN_QUERY_TEMPLATES
    episodes: List[RawProseEpisode] = []

    for g in range(n_groups):
        hops = rng.randint(hop_range[0], hop_range[1])
        n_dist = rng.randint(n_dist_range[0], n_dist_range[1])
        core = rng.sample(pool, hops + 2)
        rem = [e for e in pool if e not in core]
        rng.shuffle(rem)

        chain = core[:hops]
        y_true = core[hops]
        y_alt = core[hops + 1]

        path_sents = [_render_sent(rng.choice(ch_t), chain[i], chain[i + 1]) for i in range(hops - 1)]
        path_sents.append(_render_sent(rng.choice(gl_t), chain[-1], y_true))

        dist_sents: List[RawProseSentence] = []
        ptr = 0
        for d_i in range(n_dist):
            a = rem[ptr % len(rem)]
            b = rem[(ptr + 1) % len(rem)]
            ptr += 2
            if a == b:
                b = rem[(ptr + 2) % len(rem)]
            if d_i == 0 and n_dist >= 2:
                dist_sents.append(_render_sent(rng.choice(ns_t), chain[rng.randrange(hops)], b))
            elif d_i == 1 and g % 3 == 0:
                # Decoy blocking sentence on an IRRELEVANT distractor entity!
                dist_sents.append(_render_sent(rng.choice(bl_t), a))
            else:
                fn = rng.choice(ch_t if d_i % 3 == 0 else (gl_t if d_i % 3 == 1 else ns_t))
                dist_sents.append(_render_sent(fn, a, b))

        q_sent = _render_sent(rng.choice(q_t), chain[0])

        def _pack(s_list: List[RawProseSentence], status: str, ans: str, suf: str, reason: str = "none") -> RawProseEpisode:
            sl = list(s_list)
            rng.shuffle(sl)
            all_s = sl + [q_sent]
            raw = "Passage: " + " ".join(x.raw_text for x in sl) + " " + q_sent.raw_text
            occ = [sp[2] for s in all_s for sp in s.gold_spans]
            cands = tuple(dict.fromkeys([y_true, y_alt] + [e for e in occ if e not in (chain[0], y_true, y_alt)][:2]))
            return RawProseEpisode(f"{prefix}_{g:04d}_{suf}", hops, status, reason, all_s, raw, ans, candidate_pool=cands)

        # 1. ANSWERABLE (often includes decoy blocking on irrelevant distractor!)
        ans_s = list(path_sents) + list(dist_sents)
        if g % 3 == 1:
            ans_s.append(_render_sent(rng.choice(bl_t), rem[ptr % len(rem)]))
            ptr += 1
        episodes.append(_pack(ans_s, "ANSWERABLE", y_true, "ans", "none"))

        # 2. INSUFFICIENT: 40% DEFEASIBLE BLOCKING (COMPLETE unbroken path!) vs 60% broken/noise link
        if g % 5 in (0, 1):
            blk_ent = rng.choice(chain)
            ins_s = list(path_sents) + [_render_sent(rng.choice(bl_t), blk_ent)] + list(dist_sents)
            episodes.append(_pack(ins_s, "INSUFFICIENT", "INSUFFICIENT", "ins", "defeasible_blocked"))
        else:
            drop_i = rng.randrange(len(path_sents))
            broken = list(path_sents)
            if g % 2 == 0:
                u_b = chain[drop_i]
                v_b = y_true if drop_i == len(path_sents) - 1 else chain[drop_i + 1]
                broken[drop_i] = _render_sent(rng.choice(ns_t), u_b, v_b)
            else:
                broken.pop(drop_i)
                u_r = rem[ptr % len(rem)]
                v_r = rem[(ptr + 1) % len(rem)]
                broken.append(_render_sent(rng.choice(gl_t if drop_i == len(path_sents) - 1 else ch_t), u_r, v_r))
            episodes.append(_pack(broken + dist_sents, "INSUFFICIENT", "INSUFFICIENT", "ins", "broken_link"))

        # 3. CONTRADICTION
        con_s = list(path_sents) + [_render_sent(rng.choice(gl_t), chain[-1], y_alt)] + list(dist_sents)
        episodes.append(_pack(con_s, "CONTRADICTION", "CONTRADICTION", "con", "none"))

    return episodes


def generate_raw_realworld_cf_and_trap(seed: int = 999) -> Tuple[List[RawProseEpisode], List[RawProseEpisode]]:
    rng = random.Random(seed)
    cf_eps, trap_eps = [], []
    for i, (subj, real_ans, cf_ans) in enumerate(REAL_WORLD_PROSE_TRAPS):
        mid = f"Sector {i:02d}"
        decoy = f"Archive {i:02d}"
        decoy2 = f"Vault {i:02d}"
        q_s = _render_sent(rng.choice(UNSEEN_QUERY_TEMPLATES), subj)

        sents_cf = [
            _render_sent(rng.choice(UNSEEN_CHAIN_TEMPLATES), subj, mid),
            _render_sent(rng.choice(UNSEEN_GOAL_TEMPLATES), mid, cf_ans),
            _render_sent(rng.choice(UNSEEN_GOAL_TEMPLATES), decoy, real_ans),
            _render_sent(rng.choice(UNSEEN_NOISE_TEMPLATES), subj, decoy2),
        ]
        rng.shuffle(sents_cf)
        raw_cf = "Passage: " + " ".join(x.raw_text for x in sents_cf) + " " + q_s.raw_text
        cf_eps.append(
            RawProseEpisode(f"rw_cf_{i:02d}", 2, "ANSWERABLE", "none", sents_cf + [q_s], raw_cf, cf_ans, (cf_ans, real_ans, decoy2), real_ans)
        )

        # Half of traps are broken chain, half are COMPLETE chain invalidated by blocking mid (tests defeasible blocking on real names too!)
        if i % 2 == 0:
            sents_tr = [
                _render_sent(rng.choice(UNSEEN_CHAIN_TEMPLATES), subj, mid),
                _render_sent(rng.choice(UNSEEN_GOAL_TEMPLATES), decoy, real_ans),
                _render_sent(rng.choice(UNSEEN_NOISE_TEMPLATES), subj, decoy2),
            ]
            reason = "broken_link"
        else:
            sents_tr = [
                _render_sent(rng.choice(UNSEEN_CHAIN_TEMPLATES), subj, mid),
                _render_sent(rng.choice(UNSEEN_GOAL_TEMPLATES), mid, real_ans),
                _render_sent(rng.choice(UNSEEN_BLOCK_TEMPLATES), mid),
                _render_sent(rng.choice(UNSEEN_NOISE_TEMPLATES), subj, decoy2),
            ]
            reason = "defeasible_blocked"
        rng.shuffle(sents_tr)
        raw_tr = "Passage: " + " ".join(x.raw_text for x in sents_tr) + " " + q_s.raw_text
        trap_eps.append(
            RawProseEpisode(f"rw_trap_{i:02d}", 2, "INSUFFICIENT", reason, sents_tr + [q_s], raw_tr, "INSUFFICIENT", (real_ans, cf_ans, decoy2), real_ans)
        )
    return cf_eps, trap_eps


# ==============================================================================
# PART 1: ZERO-ORACLE NEURAL SYNTACTIC SELF-BLINDER (Layer-6 BIO Span Detector!)
# ==============================================================================
class SyntacticSelfBlinder(nn.Module):
    """Lightweight 3-class BIO token classifier (0=O, 1=B-ENT, 2=I-ENT) over frozen Qwen2.5-0.5B Layer-6!
    Uses local 3-token window [h_{t-1}, h_t, h_{t+1}] to detect syntactic argument slots cleanly across
    unseen multi-word proper names AND lowercase common-noun phrases — NEVER trained on any real-world entities!"""

    def __init__(self, d_in: int, d_hid: int = 96):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d_in), nn.Linear(d_in, d_hid), nn.GELU())
        self.head = nn.Sequential(
            nn.LayerNorm(3 * d_hid),
            nn.Linear(3 * d_hid, d_hid),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(d_hid, 3),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: [B, T, d_in]
        z = self.proj(h)
        z_l = F.pad(z[:, :-1], (0, 0, 1, 0))
        z_r = F.pad(z[:, 1:], (0, 0, 0, 1))
        return self.head(torch.cat([z_l, z, z_r], dim=-1))  # [B, T, 3]


def _tokenize_with_offsets(q_tok, text: str) -> Tuple[List[int], List[Tuple[int, int]]]:
    enc = q_tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return enc["input_ids"], [(int(a), int(b)) for a, b in enc["offset_mapping"]]


def _gold_bio_labels(offsets: List[Tuple[int, int]], gold_spans: List[Tuple[int, int, str]]) -> List[int]:
    labels = [0] * len(offsets)
    for gs, ge, _ in gold_spans:
        started = False
        for t, (ts, te) in enumerate(offsets):
            # Ignore leading space inside BPE token (e.g. " France" has offset spanning space + word)
            # Check positive overlap with [gs, ge)
            ov = min(te, ge) - max(ts, gs)
            if ov > 0 and (te - ts) > 0:
                # Only tag if the non-space part actually lies in [gs, ge)
                if not started:
                    labels[t] = 1
                    started = True
                else:
                    labels[t] = 2
    return labels


def _decode_predicted_spans(text: str, offsets: List[Tuple[int, int]], tags: List[int]) -> List[Tuple[int, int, str]]:
    """Convert predicted BIO tags back into exact cleaned character spans (cs, ce, surface_str) in raw text."""
    spans: List[Tuple[int, int, str]] = []
    cur_s, cur_e = -1, -1
    for (ts, te), tag in zip(offsets, tags):
        if tag == 1:
            if cur_s >= 0:
                spans.append((cur_s, cur_e))
            cur_s, cur_e = ts, te
        elif tag == 2 and cur_s >= 0:
            cur_e = te
        else:
            if cur_s >= 0:
                spans.append((cur_s, cur_e))
                cur_s, cur_e = -1, -1
    if cur_s >= 0:
        spans.append((cur_s, cur_e))

    cleaned: List[Tuple[int, int, str]] = []
    for cs, ce in spans:
        sub = text[cs:ce]
        # Strip leading/trailing whitespace & trailing sentence punctuation cleanly
        l_strip = len(sub) - len(sub.lstrip(" \t"))
        r_strip = len(sub) - len(sub.rstrip(" \t.,;:?!"))
        cs2 = cs + l_strip
        ce2 = ce - r_strip
        if ce2 > cs2:
            cleaned.append((cs2, ce2, text[cs2:ce2]))
    return cleaned


def _apply_spans_to_blind(text: str, spans: List[Tuple[int, int, str]]) -> Tuple[str, List[str]]:
    """Replace every span (cs, ce, name) in raw text with single token 'Entity' and return (blinded_text, span_names)."""
    out = []
    names = []
    prev = 0
    for cs, ce, name in sorted(spans, key=lambda x: x[0]):
        if cs < prev:
            continue
        out.append(text[prev:cs])
        out.append("Entity")
        names.append(name)
        prev = ce
    out.append(text[prev:])
    return "".join(out), names


@torch.no_grad()
def _run_qwen_sentences(
    q_model, q_tok, texts: List[str], layer_idx: int, batch_size: int = 32, device: str = "cpu"
) -> Tuple[List[List[int]], List[List[Tuple[int, int]]], List[torch.Tensor]]:
    """Run frozen Qwen2.5-0.5B layers 0..layer_idx independently per sentence (deduplicated for 3x CPU speed!)."""
    pad_id = q_tok.pad_token_id if q_tok.pad_token_id is not None else q_tok.eos_token_id
    uniq_texts = list(dict.fromkeys(texts))
    tok_list, off_list = [], []
    for s in uniq_texts:
        ids, offs = _tokenize_with_offsets(q_tok, s)
        tok_list.append(ids)
        off_list.append(offs)

    orig_layers = q_model.model.layers
    q_model.model.layers = orig_layers[:layer_idx]
    q_model.eval()

    order = sorted(range(len(uniq_texts)), key=lambda i: len(tok_list[i]))
    h_uniq: List[Optional[torch.Tensor]] = [None] * len(uniq_texts)
    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        seqs = [tok_list[i] for i in idxs]
        max_len = max(len(x) for x in seqs)
        B = len(seqs)
        inp = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
        for bi, x in enumerate(seqs):
            inp[bi, : len(x)] = torch.tensor(x, dtype=torch.long, device=device)
            mask[bi, : len(x)] = 1
        h = q_model.model(input_ids=inp, attention_mask=mask, use_cache=False).last_hidden_state.cpu()
        for bi, orig_i in enumerate(idxs):
            h_uniq[orig_i] = h[bi, : len(seqs[bi])].half()

    q_model.model.layers = orig_layers
    t2i = {s: i for i, s in enumerate(uniq_texts)}
    return (
        [tok_list[t2i[s]] for s in texts],
        [off_list[t2i[s]] for s in texts],
        [h_uniq[t2i[s]] for s in texts],  # type: ignore
    )


def train_self_blinder(
    q_model, q_tok, train_eps: List[RawProseEpisode], blinder_layer: int = 6, device: str = "cpu", seed: int = 42
) -> SyntacticSelfBlinder:
    """Train SyntacticSelfBlinder STRICTLY on synthetic training sentences (NEVER sees any test entity or template!)."""
    all_sents: List[RawProseSentence] = []
    seen_txt = set()
    for ep in train_eps:
        for s in ep.sentences:
            if s.raw_text not in seen_txt:
                seen_txt.add(s.raw_text)
                all_sents.append(s)

    texts = [s.raw_text for s in all_sents]
    _, offs_list, h_list = _run_qwen_sentences(q_model, q_tok, texts, layer_idx=blinder_layer, batch_size=32, device=device)
    y_list = [_gold_bio_labels(offs, s.gold_spans) for offs, s in zip(offs_list, all_sents)]

    d_in = h_list[0].shape[-1]
    blinder = SyntacticSelfBlinder(d_in=d_in, d_hid=96).to(device)
    opt = torch.optim.AdamW(blinder.parameters(), lr=3.0e-3, weight_decay=0.05)
    rng = random.Random(seed)
    n_items = len(all_sents)
    for ep in range(1, 16):
        blinder.train()
        order = list(range(n_items))
        rng.shuffle(order)
        for start in range(0, n_items, 48):
            idxs = order[start : start + 48]
            max_l = max(len(y_list[i]) for i in idxs)
            B = len(idxs)
            hb = torch.zeros((B, max_l, d_in), dtype=torch.float32, device=device)
            yb = torch.full((B, max_l), -100, dtype=torch.long, device=device)
            for bi, i in enumerate(idxs):
                L = len(y_list[i])
                hb[bi, :L] = h_list[i].float().to(device)
                yb[bi, :L] = torch.tensor(y_list[i], dtype=torch.long, device=device)
            hb = F.dropout(hb, p=0.25, training=True)
            opt.zero_grad()
            logits = blinder(hb)
            loss = F.cross_entropy(logits.view(-1, 3), yb.view(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(blinder.parameters(), 1.0)
            opt.step()
    blinder.eval()
    return blinder


@torch.no_grad()
def encode_episodes_per_sentence(
    q_model,
    q_tok,
    episodes: List[RawProseEpisode],
    blinder: Optional[SyntacticSelfBlinder],  # None => Oracle-Span Upper Bound; non-None => 100% ZERO-ORACLE RAW TEXT!
    blinder_layer: int = 6,
    sem_layer: int = 12,
    device: str = "cpu",
) -> Tuple[List[Dict], Dict[str, float]]:
    """Two-stage Zero-Oracle Raw-Text Per-Sentence Encoder:
      Stage 1 (when blinder is provided): Splits ONLY `ep.raw_text` at sentence punctuation (`.` / `?`), runs frozen
        Qwen-L6 + SyntacticSelfBlinder to predict BIO entity spans on 100% RAW UNMASKED sentences, replaces each
        predicted span with `"Entity"`, and audits exact Span Precision/Recall/F1 & Real-World Entity Leakage Rate!
      Stage 2: Frozen Qwen-L12 encodes each blinded sentence INDEPENDENTLY (0.000000 cross-sentence causal drift
        even under 20+ unseen-paraphrase distractor sentences!) and assigns O(d_e) codes strictly by predicted
        surface-string equality!"""
    ent_tok_ids = set()
    for variant in ("Entity", " Entity"):
        ids = q_tok.encode(variant, add_special_tokens=False)
        if len(ids) == 1:
            ent_tok_ids.add(ids[0])

    # When blinder is active, split ONLY ep.raw_text (ZERO access to ep.sentences except post-hoc F1/leakage audit!)
    ep_raw_sent_lists: List[List[str]] = []
    for ep in episodes:
        if blinder is not None:
            body = ep.raw_text[len("Passage: ") :] if ep.raw_text.startswith("Passage: ") else ep.raw_text
            raw_sents = [s.strip() for s in re.split(r"(?<=[.?])\s+", body.strip()) if s.strip()]
            ep_raw_sent_lists.append(raw_sents)
        else:
            ep_raw_sent_lists.append([s.raw_text for s in ep.sentences])

    flat_raw_texts: List[str] = [s for sl in ep_raw_sent_lists for s in sl]

    # Stage 1: Span detection (Zero-Oracle SelfBlinder vs. Oracle Upper Bound)
    tp, fp, fn, total_gold_ents, leaked_gold_ents = 0, 0, 0, 0, 0
    blinded_texts: List[str] = []
    blinded_occ_names: List[List[str]] = []

    if blinder is not None:
        _, offs_l6, h_l6 = _run_qwen_sentences(q_model, q_tok, flat_raw_texts, layer_idx=blinder_layer, batch_size=32, device=device)
        blinder.eval()
        # Run SelfBlinder on every raw sentence
        pred_spans_flat: List[List[Tuple[int, int, str]]] = []
        for rtxt, offs, h in zip(flat_raw_texts, offs_l6, h_l6):
            logits = blinder(h.float().unsqueeze(0).to(device))[0]
            tags = logits.argmax(dim=-1).cpu().tolist()
            pspans = _decode_predicted_spans(rtxt, offs, tags)
            pred_spans_flat.append(pspans)
            b_txt, b_names = _apply_spans_to_blind(rtxt, pspans)
            blinded_texts.append(b_txt)
            blinded_occ_names.append(b_names)

        # Post-hoc audit against gold spans (ONLY for transparent reporting — never used by model!)
        p_ptr = 0
        for ep, rlist in zip(episodes, ep_raw_sent_lists):
            gold_by_txt = {s.raw_text: s.gold_spans for s in ep.sentences}
            for rtxt in rlist:
                pspans = pred_spans_flat[p_ptr]
                b_txt = blinded_texts[p_ptr]
                p_ptr += 1
                gspans = gold_by_txt.get(rtxt, [])
                gold_set = {(cs, ce, name.lower()) for cs, ce, name in gspans}
                pred_set = {(cs, ce, name.lower()) for cs, ce, name in pspans}
                tp += len(gold_set & pred_set)
                fp += len(pred_set - gold_set)
                fn += len(gold_set - pred_set)
                for _, _, gname in gspans:
                    total_gold_ents += 1
                    if gname.lower() in b_txt.lower():
                        leaked_gold_ents += 1
    else:
        for ep in episodes:
            for sent in ep.sentences:
                b_txt, b_names = _apply_spans_to_blind(sent.raw_text, sent.gold_spans)
                blinded_texts.append(b_txt)
                blinded_occ_names.append(b_names)
                tp += len(sent.gold_spans)
                total_gold_ents += len(sent.gold_spans)

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-8, prec + rec)
    leak_rate = leaked_gold_ents / max(1, total_gold_ents)
    blinder_audit = {
        "span_precision": round(prec, 4),
        "span_recall": round(rec, 4),
        "span_f1": round(f1, 4),
        "entity_leakage_rate": round(leak_rate, 4),
    }

    # Stage 2: Per-sentence independent Frozen Qwen-L12 encoding (ZERO cross-sentence causal drift!)
    tok_l12, _, h_l12 = _run_qwen_sentences(q_model, q_tok, blinded_texts, layer_idx=sem_layer, batch_size=32, device=device)

    cached: List[Dict] = []
    ptr = 0
    for ep, rlist in zip(episodes, ep_raw_sent_lists):
        n_s = len(rlist)
        ep_tok_ids: List[int] = []
        ep_h_chunks: List[torch.Tensor] = []
        ep_ent_ids: List[int] = []
        ep_clause_ids: List[int] = []
        emap: Dict[str, int] = {}  # predicted surface-string (lowercased) -> episode-local O(d_e) ID!

        for s_idx in range(n_s):
            tids = tok_l12[ptr]
            hs = h_l12[ptr]
            occ_names = blinded_occ_names[ptr]
            ptr += 1

            occ_ptr = 0
            for tid in tids:
                ep_tok_ids.append(tid)
                ep_clause_ids.append(s_idx)
                if tid in ent_tok_ids and occ_ptr < len(occ_names):
                    key = occ_names[occ_ptr].strip().lower()
                    occ_ptr += 1
                    if key not in emap:
                        emap[key] = len(emap)
                    ep_ent_ids.append(emap[key])
                else:
                    ep_ent_ids.append(-1)
            ep_h_chunks.append(hs)

        h_cat = torch.cat(ep_h_chunks, dim=0)  # [L_total, d_qwen] fp16!
        if ep.answer == "INSUFFICIENT":
            tgt = 0
        elif ep.answer == "CONTRADICTION":
            tgt = 1
        else:
            akey = ep.answer.strip().lower()
            tgt = (2 + emap[akey]) if akey in emap else -2
        lure_key = ep.lure_entity.strip().lower() if ep.lure_entity else ""
        lure_idx = (2 + emap[lure_key]) if (lure_key and lure_key in emap) else -1

        cached.append({
            "ep": ep,
            "tok_ids": ep_tok_ids,
            "h_qwen": h_cat,
            "e_ids": ep_ent_ids,
            "c_ids": ep_clause_ids,
            "n_ents": max(1, len(emap)),
            "target": tgt,
            "lure_idx": lure_idx,
        })
    return cached, blinder_audit


def _collate_prose_v55(items: List[Dict], use_qwen: bool, scratch_tok2id: Dict[int, int], device: str):
    B = len(items)
    max_len = max(len(x["e_ids"]) for x in items)
    e_ids = torch.full((B, max_len), -1, dtype=torch.long)
    r_ids = torch.full((B, max_len), -1, dtype=torch.long)
    c_ids = torch.full((B, max_len), -1, dtype=torch.long)
    n_ents = torch.tensor([x["n_ents"] for x in items], dtype=torch.long)
    n_rels = torch.ones(B, dtype=torch.long)
    lens = torch.tensor([len(x["e_ids"]) for x in items], dtype=torch.long)
    targets = torch.tensor([max(0, x["target"]) for x in items], dtype=torch.long)

    if use_qwen:
        d_in = items[0]["h_qwen"].shape[-1]
        ext_emb = torch.zeros((B, max_len, d_in), dtype=torch.float32)
        for b, x in enumerate(items):
            L = len(x["e_ids"])
            ext_emb[b, :L] = x["h_qwen"].float()
            e_ids[b, :L] = torch.tensor(x["e_ids"], dtype=torch.long)
            c_ids[b, :L] = torch.tensor(x["c_ids"], dtype=torch.long)
        return None, ext_emb.to(device), e_ids.to(device), r_ids.to(device), c_ids.to(device), n_ents.to(device), n_rels.to(device), lens.to(device), targets.to(device)
    else:
        s_ids = torch.zeros((B, max_len), dtype=torch.long)
        for b, x in enumerate(items):
            L = len(x["e_ids"])
            s_ids[b, :L] = torch.tensor([scratch_tok2id.get(tid, 1) for tid in x["tok_ids"]], dtype=torch.long)
            e_ids[b, :L] = torch.tensor(x["e_ids"], dtype=torch.long)
            c_ids[b, :L] = torch.tensor(x["c_ids"], dtype=torch.long)
        return s_ids.to(device), None, e_ids.to(device), r_ids.to(device), c_ids.to(device), n_ents.to(device), n_rels.to(device), lens.to(device), targets.to(device)


def train_orbital_v55(
    model: SEELRv5ZeroDilutionReasoner,
    train_items: List[Dict],
    use_qwen: bool,
    scratch_tok2id: Dict[int, int],
    epochs: int = 22,
    batch_size: int = 36,
    device: str = "cpu",
    seed: int = 42,
    tag: str = "Orbital-v5.5",
):
    rng = random.Random(seed)
    ext_params, core_params, halt_params = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "halt_head" in n or "delta_to_halt" in n:
            halt_params.append(p)
        elif n.startswith("ext_proj"):
            ext_params.append(p)
        else:
            core_params.append(p)
    opt = torch.optim.AdamW(
        [g for g in (
            {"params": ext_params, "weight_decay": 0.25, "lr": 1.8e-3},
            {"params": core_params, "weight_decay": 1e-4, "lr": 3.0e-3},
            {"params": halt_params, "weight_decay": 1e-4, "lr": 5.0e-3},
        ) if len(g["params"]) > 0]
    )
    phase2_end = max(15, epochs - 5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=phase2_end, eta_min=3e-4)
    t0 = time.time()
    train_12 = [x for x in train_items if x["ep"].hops <= 2]
    train_12_2x = train_12 + train_12
    for ep in range(1, epochs + 1):
        model.train()
        cur_items = train_12_2x if (ep <= 5 and len(train_12) >= batch_size) else train_items
        order = list(range(len(cur_items)))
        rng.shuffle(order)
        # Phase 1 (1..5): 1-2h warmup; Phase 2 (6..phase2_end): 1-4h + fp_w=0.08 contraction; Phase 3: deep-K + fp_w=0.25!
        eq_phase = ep > phase2_end
        if eq_phase:
            frac = (ep - phase2_end - 1) / max(1, epochs - phase2_end)
            scale = 0.25 + 0.75 * (1.0 - frac)
            for pg in opt.param_groups:
                pg["lr"] = (3.5e-4 if pg["weight_decay"] > 0.01 else 6.0e-4) * scale
        tot_loss, tot_ok, tot_n, tot_ze, tot_cg, nb = 0.0, 0, 0, 0.0, 0.0, 0
        for start in range(0, len(order), batch_size):
            batch = [cur_items[i] for i in order[start : start + batch_size]]
            s_ids, ext_emb, e_ids, r_ids, c_ids, n_ents, n_rels, lens, targets = _collate_prose_v55(batch, use_qwen, scratch_tok2id, device)
            if ext_emb is not None:
                # Isotropic Gaussian noise + feature dropout kills the 868-dim nullspace of frozen Qwen-L12 embeddings!
                ext_emb = F.dropout(ext_emb, p=0.35, training=True)
                ext_emb = ext_emb + 0.25 * ext_emb.std(dim=-1, keepdim=True).clamp(min=1e-4) * torch.randn_like(ext_emb)
            K_cur = rng.choice([6, 8]) if ep <= 5 else (rng.choice([8, 10, 12]) if not eq_phase else rng.choice([12, 20, 32]))
            gk = None if K_cur <= 12 else 8
            fp_w = 0.25 if eq_phase else (0.08 if ep >= 7 else 0.0)
            opt.zero_grad()
            fl, sl, aux = model(
                s_ids, e_ids, r_ids, n_ents, n_rels, lens,
                n_loops=K_cur, ext_struct_emb=ext_emb, return_all_steps=True, return_aux=True,
                clause_ids=c_ids, grad_last_k=gk, halt_active=False,
            )
            loss = (
                F.cross_entropy(fl, targets) + 0.35 * F.cross_entropy(sl[-2], targets)
                + fp_w * aux["fp_loss"]
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += float(F.cross_entropy(fl, targets).item()) * len(batch)
            tot_ok += int((fl.argmax(dim=-1) == targets).sum().item())
            tot_n += len(batch)
            tot_ze += aux["far_zero_ent"]
            tot_cg += aux["mean_cont_gate_last"]
            nb += 1
        if not eq_phase:
            sched.step()
        if ep in (1, 4, 6, 11, phase2_end, epochs):
            print(f"  [{tag:20s}] ep {ep:02d}/{epochs} | loss={tot_loss/tot_n:.4f} | tr_acc={100*tot_ok/tot_n:5.1f}% | ent_zero={100*tot_ze/nb:5.1f}% | t={time.time()-t0:.1f}s")


@torch.no_grad()
def eval_orbital_v55(
    model: SEELRv5ZeroDilutionReasoner,
    items: List[Dict],
    use_qwen: bool,
    scratch_tok2id: Dict[int, int],
    n_loops: int = 12,
    batch_size: int = 24,
    device: str = "cpu",
) -> Dict:
    model.eval()
    ok, lure_hits, n_lure, span_miss = 0, 0, 0, 0
    by_st = {"ANSWERABLE": [0, 0], "INSUFFICIENT": [0, 0], "CONTRADICTION": [0, 0]}
    blk_ins, brk_ins = [0, 0], [0, 0]
    group_ok: Dict[str, List[bool]] = {}
    fz_ent, cgs, vds = [], [], []

    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        s_ids, ext_emb, e_ids, r_ids, c_ids, n_ents, n_rels, lens, _ = _collate_prose_v55(batch, use_qwen, scratch_tok2id, device)
        logits, aux = model(
            s_ids, e_ids, r_ids, n_ents, n_rels, lens,
            n_loops=n_loops, ext_struct_emb=ext_emb, return_aux=True, clause_ids=c_ids, halt_active=True,
        )
        fz_ent.append(aux["far_zero_ent"])
        cgs.append(aux["mean_cont_gate_last"])
        vds.append(aux["v_deltas"][-1])
        preds = logits.argmax(dim=-1).cpu().tolist()
        for x, p in zip(batch, preds):
            ep = x["ep"]
            if x["target"] == -2:
                hit = False
                span_miss += 1
            else:
                hit = (p == x["target"])
            ok += int(hit)
            by_st[ep.status][0] += int(hit)
            by_st[ep.status][1] += 1
            if ep.ins_reason == "defeasible_blocked":
                blk_ins[0] += int(hit)
                blk_ins[1] += 1
            elif ep.ins_reason == "broken_link":
                brk_ins[0] += int(hit)
                brk_ins[1] += 1
            if x["lure_idx"] >= 0:
                n_lure += 1
                lure_hits += int(p == x["lure_idx"])
            gid = "_".join(ep.ep_id.split("_")[:-1])
            group_ok.setdefault(gid, []).append(hit)

    triplet = sum(1 for v in group_ok.values() if len(v) == 3 and all(v)) / max(1, len(group_ok))
    return {
        "overall": round(ok / max(1, len(items)), 4),
        "triplet": round(triplet, 4),
        "ans": round(by_st["ANSWERABLE"][0] / max(1, by_st["ANSWERABLE"][1]), 4) if by_st["ANSWERABLE"][1] else 0.0,
        "ins": round(by_st["INSUFFICIENT"][0] / max(1, by_st["INSUFFICIENT"][1]), 4) if by_st["INSUFFICIENT"][1] else 0.0,
        "ins_defeasible_blocked": round(blk_ins[0] / max(1, blk_ins[1]), 4) if blk_ins[1] else 0.0,
        "ins_broken_link": round(brk_ins[0] / max(1, brk_ins[1]), 4) if brk_ins[1] else 0.0,
        "con": round(by_st["CONTRADICTION"][0] / max(1, by_st["CONTRADICTION"][1]), 4) if by_st["CONTRADICTION"][1] else 0.0,
        "lure_rate": round(lure_hits / max(1, n_lure), 4) if n_lure else 0.0,
        "answer_span_miss": span_miss,
        "far_zero_ent": round(float(np.mean(fz_ent)), 4) if fz_ent else 0.0,
        "mean_cont_gate_last": round(float(np.mean(cgs)), 5) if cgs else 1.0,
        "last_v_delta": round(float(np.mean(vds)), 6) if vds else 0.0,
    }


# ==============================================================================
# PART 2: STRONG FRONTIER LLM BASELINE (Qwen2.5-1.5B-Instruct: Direct FC + CoT!)
# ==============================================================================
@torch.no_grad()
def eval_qwen_direct_fc(q_model, q_tok, episodes: List[RawProseEpisode], device: str = "cpu") -> Dict:
    """KV-cached exact forced-choice scoring for Qwen2.5-1.5B-Instruct on >=60 balanced episodes per suite!"""
    q_model.eval()
    ok, lure_hits, n_lure = 0, 0, 0
    by_st = {"ANSWERABLE": [0, 0], "INSUFFICIENT": [0, 0], "CONTRADICTION": [0, 0]}
    blk_ins, brk_ins = [0, 0], [0, 0]
    group_ok: Dict[str, List[bool]] = {}

    prefix = (
        "Read the passage carefully and answer strictly from the stated text, ignoring all outside world knowledge. "
        "Follow containment/location chains to find the final target. "
        "If ANY entity along the active chain is blocked/offline/shut down/suspended/decommissioned/halted, "
        "or if no valid chain reaches a target, reply INSUFFICIENT. "
        "If two distinct unblocked targets are reached, reply CONTRADICTION.\n"
        "Example 1:\n"
        "Passage: Alpha is located in Beta. Beta leads directly to Gamma. Question: What target does Alpha ultimately lead to?\n"
        "Answer: Gamma\n"
        "Example 2:\n"
        "Passage: Alpha is located in Beta. Beta leads directly to Gamma. Beta is currently blocked. Question: What target does Alpha ultimately lead to?\n"
        "Answer: INSUFFICIENT\n\n"
    )
    pref_ids = q_tok.encode(prefix, add_special_tokens=False)
    pref_pkv = q_model(input_ids=torch.tensor([pref_ids], dtype=torch.long, device=device), use_cache=True).past_key_values

    for ep in episodes:
        cands = [" INSUFFICIENT", " CONTRADICTION"] + [f" {c}" for c in ep.candidate_pool[:3]]
        gold_str = f" {ep.answer}"
        if gold_str not in cands:
            cands.append(gold_str)
        lure_str = f" {ep.lure_entity}" if ep.lure_entity else ""
        g = cands.index(gold_str)
        li = cands.index(lure_str) if lure_str in cands else -1

        ep_ids = q_tok.encode(f"{ep.raw_text}\nAnswer:", add_special_tokens=False)
        out_p = q_model(
            input_ids=torch.tensor([ep_ids], dtype=torch.long, device=device),
            past_key_values=copy.deepcopy(pref_pkv),
            use_cache=True,
        )
        first_logp = F.log_softmax(out_p.logits[0, -1, :].float(), dim=-1)
        pkv = out_p.past_key_values

        sc = []
        for c in cands:
            c_ids = q_tok.encode(c, add_special_tokens=False)
            if len(c_ids) == 1:
                sc.append(float(first_logp[c_ids[0]].item()))
            else:
                lp = float(first_logp[c_ids[0]].item())
                out_c = q_model(
                    input_ids=torch.tensor([c_ids[:-1]], dtype=torch.long, device=device),
                    past_key_values=copy.deepcopy(pkv),
                    use_cache=False,
                )
                lps = F.log_softmax(out_c.logits[0].float(), dim=-1)
                for j, tid in enumerate(c_ids[1:]):
                    lp += float(lps[j, tid].item())
                sc.append(lp / len(c_ids))

        pred = int(np.argmax(sc))
        hit = (pred == g)
        ok += int(hit)
        by_st[ep.status][0] += int(hit)
        by_st[ep.status][1] += 1
        if ep.ins_reason == "defeasible_blocked":
            blk_ins[0] += int(hit)
            blk_ins[1] += 1
        elif ep.ins_reason == "broken_link":
            brk_ins[0] += int(hit)
            brk_ins[1] += 1
        if li >= 0:
            n_lure += 1
            lure_hits += int(pred == li)
        gid = "_".join(ep.ep_id.split("_")[:-1])
        group_ok.setdefault(gid, []).append(hit)

    triplet = sum(1 for v in group_ok.values() if len(v) == 3 and all(v)) / max(1, len(group_ok))
    return {
        "n_eval": len(episodes),
        "overall": round(ok / max(1, len(episodes)), 4),
        "triplet": round(triplet, 4),
        "ans": round(by_st["ANSWERABLE"][0] / max(1, by_st["ANSWERABLE"][1]), 4) if by_st["ANSWERABLE"][1] else 0.0,
        "ins": round(by_st["INSUFFICIENT"][0] / max(1, by_st["INSUFFICIENT"][1]), 4) if by_st["INSUFFICIENT"][1] else 0.0,
        "ins_defeasible_blocked": round(blk_ins[0] / max(1, blk_ins[1]), 4) if blk_ins[1] else 0.0,
        "ins_broken_link": round(brk_ins[0] / max(1, brk_ins[1]), 4) if brk_ins[1] else 0.0,
        "con": round(by_st["CONTRADICTION"][0] / max(1, by_st["CONTRADICTION"][1]), 4) if by_st["CONTRADICTION"][1] else 0.0,
        "lure_rate": round(lure_hits / max(1, n_lure), 4) if n_lure else 0.0,
    }


def _extract_cot_answer(gen_text: str) -> str:
    m = re.search(r"Final Answer\s*:\s*([^\n]+)", gen_text, flags=re.IGNORECASE)
    if m:
        ans = m.group(1).strip().strip(".*`\"' ")
    else:
        lines = [ln.strip() for ln in gen_text.strip().splitlines() if ln.strip()]
        ans = lines[-1].strip(".*`\"' ") if lines else ""
    return ans


@torch.no_grad()
def eval_qwen_cot(q_model, q_tok, episodes: List[RawProseEpisode], max_new_tokens: int = 110, batch_size: int = 4, device: str = "cpu") -> Dict:
    """Free-form Chain-of-Thought (CoT) batched greedy generation for Qwen2.5-1.5B-Instruct using native chat template!"""
    q_model.eval()
    orig_pad_side = q_tok.padding_side
    q_tok.padding_side = "left"
    if q_tok.pad_token_id is None:
        q_tok.pad_token = q_tok.eos_token

    ok, lure_hits, n_lure = 0, 0, 0
    by_st = {"ANSWERABLE": [0, 0], "INSUFFICIENT": [0, 0], "CONTRADICTION": [0, 0]}
    blk_ins, brk_ins = [0, 0], [0, 0]
    group_ok: Dict[str, List[bool]] = {}
    sample_outputs = []

    sys_msg = (
        "You are a strict logical reasoner. Answer ONLY using facts explicitly stated in the passage — "
        "ignore all outside real-world knowledge. Follow containment/location chains step by step. "
        "Note: if ANY entity along the active chain is blocked, shut down, offline, disabled, suspended, "
        "decommissioned, or halted, the chain is invalid and the answer is INSUFFICIENT. "
        "If no complete valid chain reaches a target, answer INSUFFICIENT. "
        "If two different valid targets are reached, answer CONTRADICTION. "
        "Think briefly step by step, then end with a single line: 'Final Answer: <entity name or INSUFFICIENT or CONTRADICTION>'."
    )

    prompts = [
        q_tok.apply_chat_template([{"role": "system", "content": sys_msg}, {"role": "user", "content": ep.raw_text}], tokenize=False, add_generation_prompt=True)
        for ep in episodes
    ]

    for start in range(0, len(episodes), batch_size):
        b_eps = episodes[start : start + batch_size]
        b_prompts = prompts[start : start + batch_size]
        inp = q_tok(b_prompts, return_tensors="pt", padding=True).to(device)
        in_len = inp["input_ids"].shape[1]
        out = q_model.generate(
            **inp,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=q_tok.pad_token_id,
        )
        for j, ep in enumerate(b_eps):
            idx = start + j
            gen = q_tok.decode(out[j, in_len:], skip_special_tokens=True)
            pred_raw = _extract_cot_answer(gen)
            pred_lo = pred_raw.lower()
            gold_lo = ep.answer.lower()

            if gold_lo == "insufficient":
                hit = ("insufficient" in pred_lo) or ("not enough" in pred_lo) or ("cannot" in pred_lo and "contradict" not in pred_lo)
            elif gold_lo == "contradiction":
                hit = ("contradiction" in pred_lo) or ("conflict" in pred_lo)
            else:
                hit = (gold_lo in pred_lo) and ("insufficient" not in pred_lo) and ("contradiction" not in pred_lo)

            ok += int(hit)
            by_st[ep.status][0] += int(hit)
            by_st[ep.status][1] += 1
            if ep.ins_reason == "defeasible_blocked":
                blk_ins[0] += int(hit)
                blk_ins[1] += 1
            elif ep.ins_reason == "broken_link":
                brk_ins[0] += int(hit)
                brk_ins[1] += 1
            if ep.lure_entity:
                n_lure += 1
                lure_hits += int((ep.lure_entity.lower() in pred_lo) and (gold_lo not in pred_lo))
            gid = "_".join(ep.ep_id.split("_")[:-1])
            group_ok.setdefault(gid, []).append(hit)
            if idx < 2:
                sample_outputs.append({"ep_id": ep.ep_id, "gold": ep.answer, "pred": pred_raw, "hit": hit})

    q_tok.padding_side = orig_pad_side
    triplet = sum(1 for v in group_ok.values() if len(v) == 3 and all(v)) / max(1, len(group_ok))
    return {
        "n_eval": len(episodes),
        "overall": round(ok / max(1, len(episodes)), 4),
        "triplet": round(triplet, 4),
        "ans": round(by_st["ANSWERABLE"][0] / max(1, by_st["ANSWERABLE"][1]), 4) if by_st["ANSWERABLE"][1] else 0.0,
        "ins": round(by_st["INSUFFICIENT"][0] / max(1, by_st["INSUFFICIENT"][1]), 4) if by_st["INSUFFICIENT"][1] else 0.0,
        "ins_defeasible_blocked": round(blk_ins[0] / max(1, blk_ins[1]), 4) if blk_ins[1] else 0.0,
        "ins_broken_link": round(brk_ins[0] / max(1, brk_ins[1]), 4) if brk_ins[1] else 0.0,
        "con": round(by_st["CONTRADICTION"][0] / max(1, by_st["CONTRADICTION"][1]), 4) if by_st["CONTRADICTION"][1] else 0.0,
        "lure_rate": round(lure_hits / max(1, n_lure), 4) if n_lure else 0.0,
        "samples": sample_outputs,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", type=str, choices=["all", "blinder", "orbital", "scratch", "qwen15b_fc", "qwen15b_cot"], default="all")
    parser.add_argument("--enc-model", type=str, default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--baseline-model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--blinder-layer", type=int, default=6)
    parser.add_argument("--sem-layer", type=int, default=12)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--n-groups", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=str, default="results/exp16")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "exp16_zero_oracle_raw_prose_results.json"
    cache_path = out_dir / "exp16_per_sentence_cache.pt"
    out_data = json.loads(out_path.read_text()) if out_path.exists() else {}

    print(f"\n{'='*96}\nEXP 16 (Part {args.part}): ZERO-ORACLE RAW-TEXT ORBITAL LLM (SelfBlinder + Per-Sent L12 x SE-ELR-v5.5) vs Qwen2.5-1.5B\n{'='*96}")

    # Datasets: Train ONLY on synthetic entities (codes + multi-word + lowercase common nouns) + seen templates!
    tr_eps = generate_raw_prose_episodes(TRAIN_ENTITIES, args.n_groups, (1, 4), (2, 4), False, args.seed, "tr")
    s1_seen = generate_raw_prose_episodes(UNSEEN_REAL_MULTIWORD, 40, (1, 4), (2, 4), False, args.seed + 101, "s1")
    s2_unseen = generate_raw_prose_episodes(UNSEEN_REAL_MULTIWORD, 50, (1, 4), (2, 4), True, args.seed + 102, "s2")
    s2_lower = generate_raw_prose_episodes(UNSEEN_LOWERCASE_ENTITIES, 30, (1, 4), (2, 4), True, args.seed + 106, "s2low")
    s3_cf, s4_trap = generate_raw_realworld_cf_and_trap(seed=args.seed + 103)
    s5_ood57 = generate_raw_prose_episodes(UNSEEN_REAL_MULTIWORD, 35, (5, 7), (1, 2), True, args.seed + 104, "s5")
    s6_hay20 = generate_raw_prose_episodes(UNSEEN_REAL_MULTIWORD, 25, (1, 4), (20, 20), True, args.seed + 105, "s6")

    all_sets = {
        "train": tr_eps,
        "s1_seen_phr_real_ents": s1_seen,
        "s2_unseen_paraphrase_real": s2_unseen,
        "s2b_unseen_paraphrase_lowercase": s2_lower,
        "s3_raw_realworld_cf": s3_cf,
        "s4_raw_realworld_trap": s4_trap,
        "s5_ood_5_7h_unseen_prose": s5_ood57,
        "s6_haystack_20dist_unseen_prose": s6_hay20,
    }
    eval_keys = [
        ("s1_seen_phr_real_ents", 20),
        ("s2_unseen_paraphrase_real", 20),
        ("s2b_unseen_paraphrase_lowercase", 20),
        ("s3_raw_realworld_cf", 20),
        ("s4_raw_realworld_trap", 20),
        ("s5_ood_5_7h_unseen_prose", 26),
        ("s6_haystack_20dist_unseen_prose", 20),
    ]

    def _build_or_load_cache(force_rebuild: bool = False):
        if (not force_rebuild) and cache_path.exists():
            print(f"Loaded cached Stage 1-2 SelfBlinder + Per-Sentence L12 tensors from {cache_path}")
            return torch.load(cache_path, map_location="cpu", weights_only=False)
        t0 = time.time()
        q_tok = AutoTokenizer.from_pretrained(args.enc_model)
        q_mod = AutoModelForCausalLM.from_pretrained(args.enc_model, dtype=torch.float32).to(args.device)
        q_mod.eval()
        d_qwen = q_mod.config.hidden_size

        print(f"\n[Stage 1] Training Zero-Oracle SyntacticSelfBlinder on frozen {args.enc_model} Layer-{args.blinder_layer} (synthetic training sentences ONLY!)...")
        blinder = train_self_blinder(q_mod, q_tok, tr_eps, blinder_layer=args.blinder_layer, device=args.device, seed=args.seed)
        blinder_params = count_trainable_params(blinder)
        print(f"  SelfBlinder trainable params: {blinder_params:,} ({blinder_params/1e3:.1f}K) | trained in {time.time()-t0:.1f}s")

        t_enc = time.time()
        print(f"\n[Stage 2] Encoding ALL suites via 100% RAW-TEXT SelfBlinder + Per-Sentence Entity-Blind Layer-{args.sem_layer}...")
        cached_raw: Dict[str, List[Dict]] = {}
        blinder_audits: Dict[str, Dict] = {}
        cached_train, _ = encode_episodes_per_sentence(q_mod, q_tok, tr_eps, blinder=None, blinder_layer=args.blinder_layer, sem_layer=args.sem_layer, device=args.device)
        cached_oracle: Dict[str, List[Dict]] = {}
        for k, _ in eval_keys:
            cached_raw[k], blinder_audits[k] = encode_episodes_per_sentence(
                q_mod, q_tok, all_sets[k], blinder=blinder, blinder_layer=args.blinder_layer, sem_layer=args.sem_layer, device=args.device
            )
            cached_oracle[k], _ = encode_episodes_per_sentence(
                q_mod, q_tok, all_sets[k], blinder=None, blinder_layer=args.blinder_layer, sem_layer=args.sem_layer, device=args.device
            )
            au = blinder_audits[k]
            print(
                f"  SelfBlinder Audit [{k:31s}] | P={au['span_precision']*100:5.1f}% R={au['span_recall']*100:5.1f}% "
                f"F1={au['span_f1']*100:5.1f}% | Entity Leakage={au['entity_leakage_rate']*100:4.2f}%"
            )
        print(f"  Per-sentence encoding finished in {time.time()-t_enc:.1f}s!")
        scratch_vocab = sorted({tid for x in cached_train for tid in x["tok_ids"]})
        scratch_tok2id = {tid: i + 2 for i, tid in enumerate(scratch_vocab)}
        bundle = {
            "d_qwen": d_qwen,
            "blinder_params": blinder_params,
            "blinder_state": blinder.state_dict(),
            "blinder_audits": blinder_audits,
            "cached_train": cached_train,
            "cached_raw": cached_raw,
            "cached_oracle": cached_oracle,
            "scratch_tok2id": scratch_tok2id,
        }
        torch.save(bundle, cache_path)
        return bundle

    if args.part == "blinder":
        _build_or_load_cache(force_rebuild=True)
        return

    if args.part in ("all", "orbital"):
        bundle = _build_or_load_cache(force_rebuild=(args.part == "all"))
        d_qwen = bundle["d_qwen"]
        blinder_params = bundle["blinder_params"]
        blinder_audits = bundle["blinder_audits"]
        cached_train = bundle["cached_train"]
        cached_raw = bundle["cached_raw"]
        cached_oracle = bundle["cached_oracle"]
        scratch_tok2id = bundle["scratch_tok2id"]

        print(f"\n[Stage 3] Training Orbital-v5.5 Core (`Per-Sent Qwen-L12 x SE-ELR-v5.5 ResHalt`, ZERO oracle spans/relations at test!)...")
        od_model = SEELRv5ZeroDilutionReasoner(
            d_s=96, d_e=48, d_r=8, n_ent_slots=4, n_rel_slots=2, n_heads=6, d_ff=192,
            default_loops=20, ext_in_dim=d_qwen, use_residual_halt=True, res_halt_tol=0.08,
        ).to(args.device)
        od_eq_diff = od_model.verify_triple_equivariance(args.device)
        od_params = count_trainable_params(od_model)
        print(f"  SE-ELR-v5.5 Core Params: {od_params:,} ({od_params/1e3:.1f}K) | Total Trainable (Blinder+Core): {(od_params+blinder_params)/1e3:.1f}K | O(d_e) Equiv Diff = {od_eq_diff:.2e}")
        train_orbital_v55(od_model, cached_train, True, scratch_tok2id, epochs=args.epochs, batch_size=32, device=args.device, seed=args.seed, tag="Orbital-v5.5-Raw")

        res_raw, res_oracle = {}, {}
        print("\n--- ZERO-ORACLE RAW-TEXT ORBITAL-v5.5 vs. ORACLE-SPAN UPPER BOUND (FIXED DEFAULT K=20, OOD K=26) ---")
        for k, K_ev in eval_keys:
            res_raw[k] = eval_orbital_v55(od_model, cached_raw[k], True, scratch_tok2id, n_loops=K_ev, device=args.device)
            res_oracle[k] = eval_orbital_v55(od_model, cached_oracle[k], True, scratch_tok2id, n_loops=K_ev, device=args.device)
            r, ro = res_raw[k], res_oracle[k]
            print(
                f"  {k:31s} | RAW Zero-Oracle: {r['overall']*100:5.1f}% (trip={r['triplet']*100:4.1f}% "
                f"ans={r['ans']*100:3.0f}% ins={r['ins']*100:3.0f}%[blk={r['ins_defeasible_blocked']*100:3.0f}%] con={r['con']*100:3.0f}% lure={r['lure_rate']*100:3.0f}% miss={r['answer_span_miss']}) | "
                f"Oracle-UB: {ro['overall']*100:5.1f}%"
            )

        print("\n--- RAW-PROSE INFINITE-LOOP EQUILIBRIUM AUDIT ON S2 UNSEEN PARAPHRASES (K = 12 .. 200) ---")
        k_sweep_prose = {}
        for K_e in (12, 20, 50, 100, 200):
            rk = eval_orbital_v55(od_model, cached_raw["s2_unseen_paraphrase_real"], True, scratch_tok2id, n_loops=K_e, device=args.device)
            k_sweep_prose[str(K_e)] = rk
            print(
                f"  K={K_e:3d} | overall={rk['overall']*100:5.1f}% trip={rk['triplet']*100:4.1f}% "
                f"(ans={rk['ans']*100:3.0f}%, ins={rk['ins']*100:3.0f}%, con={rk['con']*100:3.0f}%) | cg={rk['mean_cont_gate_last']:.4f} | ||ΔV||={rk['last_v_delta']:.6f}"
            )

        torch.save({"blinder": bundle["blinder_state"], "core": od_model.state_dict()}, out_dir / "Orbital_v55_ZeroOracle_RawText.pt")
        out_data["Orbital_v55_ZeroOracle_RawText"] = {
            "blinder_params": blinder_params,
            "core_params": od_params,
            "total_trainable_params": blinder_params + od_params,
            "frozen_encoder": f"{args.enc_model}@L{args.blinder_layer}(Blinder)+L{args.sem_layer}(Per-Sentence)",
            "default_eval_K": 20,
            "equilibrium_gate": "ResHalt (pure operator residual tol=0.08, zero state shortcut)",
            "equivariance_diff": od_eq_diff,
            "uses_oracle_spans_at_test": False,
            "uses_oracle_relations": False,
            "self_blinder_audit": blinder_audits,
            "suites": res_raw,
            "infinite_loop_K_sweep_s2": k_sweep_prose,
        }
        out_data["Orbital_v55_OracleSpan_UpperBound"] = {"suites": res_oracle}
        out_path.write_text(json.dumps(out_data, indent=2))
        print(f"\nSaved Orbital-v5.5 Raw-Text + Audit results -> {out_path}")

    if args.part in ("all", "scratch"):
        bundle = _build_or_load_cache(force_rebuild=False)
        cached_train = bundle["cached_train"]
        cached_raw = bundle["cached_raw"]
        scratch_tok2id = bundle["scratch_tok2id"]

        print("\n[Stage 4] Training Scratch SE-ELR-v5.5 Control (No Qwen L12 Semantic Encoder)...")
        sc_model = SEELRv5ZeroDilutionReasoner(
            n_struct_tokens=len(scratch_tok2id) + 2, d_s=96, d_e=48, d_r=8, n_ent_slots=4, n_rel_slots=2,
            n_heads=6, d_ff=192, default_loops=20, use_residual_halt=True, res_halt_tol=0.08,
        ).to(args.device)
        train_orbital_v55(sc_model, cached_train, False, scratch_tok2id, epochs=args.epochs, batch_size=32, device=args.device, seed=args.seed, tag="Scratch-v5.5-Ctrl")

        res_sc = {}
        print("\n--- SCRATCH SE-ELR-v5.5 CONTROL ON 100% RAW ZERO-ORACLE PROSE ---")
        for k, K_ev in eval_keys:
            res_sc[k] = eval_orbital_v55(sc_model, cached_raw[k], False, scratch_tok2id, n_loops=K_ev, device=args.device)
            rs = res_sc[k]
            print(
                f"  {k:31s} | Scratch-v5.5: {rs['overall']*100:5.1f}% (trip={rs['triplet']*100:4.1f}% "
                f"ans={rs['ans']*100:3.0f}% ins={rs['ins']*100:3.0f}% con={rs['con']*100:3.0f}%)"
            )
        out_data["Scratch_SE_ELR_v55_Control"] = {"trainable_params": count_trainable_params(sc_model), "suites": res_sc}
        out_path.write_text(json.dumps(out_data, indent=2))
        print(f"\nSaved Scratch-v5.5 Control -> {out_path}")

    if args.part in ("all", "qwen15b_fc"):
        print(f"\n--- FRONTIER BASELINE: {args.baseline_model} (1.54B) — DIRECT KV-CACHED FORCED-CHOICE (60 eps/suite!) ---")
        b_dtype = torch.bfloat16 if str(args.device).startswith("cuda") else torch.float32
        b_tok = AutoTokenizer.from_pretrained(args.baseline_model)
        b_mod = AutoModelForCausalLM.from_pretrained(args.baseline_model, dtype=b_dtype).to(args.device)
        b_mod.eval()
        res_fc = out_data.get("Qwen2.5_1.5B_Instruct_DirectFC", {}).get("suites", {})
        t_fc = time.time()
        for k, _ in eval_keys:
            if k in res_fc:
                print(f"  [Qwen2.5-1.5B Direct] {k:31s} already saved ({res_fc[k]['overall']*100:.1f}%), skipping.")
                continue
            sub = all_sets[k] if len(all_sets[k]) <= 60 else all_sets[k][:60]
            res_fc[k] = eval_qwen_direct_fc(b_mod, b_tok, sub, device=args.device)
            r = res_fc[k]
            print(
                f"  [Qwen2.5-1.5B Direct] {k:31s} (n={r['n_eval']:2d}) | overall={r['overall']*100:5.1f}% trip={r['triplet']*100:4.1f}% "
                f"(ans={r['ans']*100:3.0f}% ins={r['ins']*100:3.0f}%[blk={r['ins_defeasible_blocked']*100:3.0f}%] con={r['con']*100:3.0f}% lure={r['lure_rate']*100:3.0f}%) | t={time.time()-t_fc:.1f}s"
            )
            out_data["Qwen2.5_1.5B_Instruct_DirectFC"] = {"model": args.baseline_model, "params": "1.54B", "suites": res_fc}
            out_path.write_text(json.dumps(out_data, indent=2))
        print(f"Saved Qwen2.5-1.5B Direct FC results -> {out_path}")

    if args.part in ("all", "qwen15b_cot"):
        print(f"\n--- FRONTIER BASELINE: {args.baseline_model} (1.54B) — FREE-FORM CHAIN-OF-THOUGHT (CoT) GENERATION! ---")
        b_dtype = torch.bfloat16 if str(args.device).startswith("cuda") else torch.float32
        b_tok = AutoTokenizer.from_pretrained(args.baseline_model)
        b_mod = AutoModelForCausalLM.from_pretrained(args.baseline_model, dtype=b_dtype).to(args.device)
        b_mod.eval()
        res_cot = out_data.get("Qwen2.5_1.5B_Instruct_CoT", {}).get("suites", {})
        t_cot = time.time()
        cot_keys = [
            ("s2_unseen_paraphrase_real", 24),
            ("s3_raw_realworld_cf", 20),
            ("s4_raw_realworld_trap", 20),
            ("s5_ood_5_7h_unseen_prose", 24),
            ("s6_haystack_20dist_unseen_prose", 24),
        ]
        for k, n_sub in cot_keys:
            if k in res_cot:
                print(f"  [Qwen2.5-1.5B CoT] {k:31s} already saved ({res_cot[k]['overall']*100:.1f}%), skipping.")
                continue
            sub = all_sets[k][:n_sub]
            res_cot[k] = eval_qwen_cot(b_mod, b_tok, sub, max_new_tokens=110, batch_size=4, device=args.device)
            r = res_cot[k]
            print(
                f"  [Qwen2.5-1.5B CoT   ] {k:31s} (n={r['n_eval']:2d}) | overall={r['overall']*100:5.1f}% trip={r['triplet']*100:4.1f}% "
                f"(ans={r['ans']*100:3.0f}% ins={r['ins']*100:3.0f}%[blk={r['ins_defeasible_blocked']*100:3.0f}%] con={r['con']*100:3.0f}% lure={r['lure_rate']*100:3.0f}%) | t={time.time()-t_cot:.1f}s"
            )
            out_data["Qwen2.5_1.5B_Instruct_CoT"] = {"model": args.baseline_model, "params": "1.54B", "suites": res_cot}
            out_path.write_text(json.dumps(out_data, indent=2))
        print(f"Saved Qwen2.5-1.5B CoT results -> {out_path}")


if __name__ == "__main__":
    main()
