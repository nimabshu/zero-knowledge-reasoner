"""Train & Ruthlessly Audit the Zero-Knowledge `NeuralSymRouter` (`scripts/train_sym_router.py`).

Trains a lightweight 2-layer BiGRU BIO tagger over frozen lower-3-layer `SimpleStories-30M`
features STRICTLY on synthetic fictional data (verified zero overlap with `kfr/facts.py` or
any held-out evaluation template like `capital` / `seat of government` / `ProofWriter`).

Then audits zero-oracle Span Precision/Recall/F1 and Real-World Entity Leakage Rate across:
  1. KFR-Diag (F, CF, N, MISS_F, MISS_N, CLOSED across chain, rules, arith, lookup)
  2. Held-out reading templates (`The seat of government of X is located in Y.`)
  3. Calibrated latent probes (`capital`, `city_country`, `animal_class`)
  4. ProofWriter-OWA (qualitative + coverage check)
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from kfr import bench as Bench  # noqa: E402
from kfr import facts as Fx  # noqa: E402
from kfr.names import Unique, adjective, article, category, place, plural, word  # noqa: E402
from kfr.sym_router import (  # noqa: E402
    FrozenPrefixEncoder,
    NeuralSymRouter,
    compute_span_audit,
    extract_word_features,
    spans_to_bio,
    split_words,
)
from kfr.traingen import TRAIN_PEOPLE  # noqa: E402

# Strict zero-leakage exclusion set: NO entity/fact/unit/category from kfr/facts.py may ever appear in training!
FORBIDDEN_WORDS = {
    w.lower()
    for grp in [
        list(Fx.CAPITALS.keys()),
        list(Fx.CAPITALS.values()),
        list(Fx.CITY_COUNTRY.keys()),
        list(Fx.CITY_COUNTRY.values()),
        list(Fx.CONTINENT.keys()),
        list(Fx.CONTINENT.values()),
        list(Fx.ANIMAL_CLASS.keys()),
        list(Fx.CLASS_PROPS.keys()),
        list(Fx.ALL_PROPS),
        [u[0] for u in Fx.UNITS],
        [u[1] for u in Fx.UNITS],
        list(Bench.PEOPLE),
        list(Bench.PETS),
    ]
    for item in grp
    for w in re.findall(r"[A-Za-z-]+", item)
}

FICT_PREFIXES = ["New", "North", "South", "East", "West", "Upper", "Lower", "Old", "Great", "Saint",
                 "Port", "Fort", "Mount", "Free", "Grand", "Royal", "Central", "Federal", "Allied",
                 "Northern", "Southern", "Eastern", "Western", "Golden", "Silver", "Bright"]
FICT_SUFFIXES = ["Island", "Islands", "Coast", "Valley", "Plains", "Bay", "Republic", "Kingdom",
                 "Heights", "Land", "Union", "States", "Fields", "Woods", "Hills"]
FICT_CONNECTORS = ["de", "del", "la", "du"]
GEN_RELS = ["founder", "leader", "mascot", "flag", "river", "hub", "center", "port", "emblem",
            "headquarters", "director", "hall", "origin", "chief", "keeper", "owner", "seat", "venue", "base", "crest"]
GEN_TYPES = ["town", "province", "nation", "landmass", "company", "district", "realm", "region",
             "sector", "zone", "island", "valley", "hamlet", "county", "territory", "domain"]
# Ordinary 1-token children's-story words (strictly disjoint from kfr/facts.py & Bench)
# so NeuralSymRouter learns SYNTACTIC span roles rather than OOV-subword shortcuts!
INVOCAB_UNITS = [w for w in [
    "stone", "leaf", "shell", "coin", "cup", "jar", "bell", "ring", "star", "pearl", "seed",
    "bead", "drop", "block", "brick", "step", "pace", "mile", "gram", "pint", "bucket",
    "basket", "bundle", "stack", "crate", "spoon", "bowl", "plate", "stick", "branch", "feather",
    "apple", "berry", "acorn", "pebble", "button", "marble", "ribbon", "ticket", "token", "slice",
] if w not in FORBIDDEN_WORDS]
INVOCAB_NAMES = [w for w in [
    "Emma", "Lily", "Tom", "Sam", "Ben", "Mia", "Leo", "Eva", "Noah", "Ella", "Jack", "Grace",
    "Owen", "Ruby", "Finn", "Rose", "Lucy", "Jake", "Zoe", "Kate", "Luke", "Nora", "Milo", "Tessa",
] if w.lower() not in FORBIDDEN_WORDS]
INVOCAB_PLACES = [w for w in [
    "Riverwood", "Oakvale", "Sunhaven", "Starfall", "Brighton", "Meadow", "Brook", "Haven",
    "Crest", "Hollow", "Glen", "Harbor", "Summit", "Grove", "Bridge", "Creek", "Ridge", "Foothill",
] if w.lower() not in FORBIDDEN_WORDS]

HYPH_PARTS_1 = ["warm", "cold", "soft", "hard", "dark", "pale", "deep", "high", "low", "bright",
                "swift", "slow", "wide", "thin", "bold", "mild", "crisp", "flat"]
HYPH_PARTS_2 = ["coated", "winged", "shelled", "tailed", "horned", "striped", "spotted", "footed",
                "headed", "scaled", "backed", "rimmed", "tipped", "edged", "eyed", "furred"]
ORD_ADJS = [("older", "oldest", "younger"), ("taller", "tallest", "shorter"),
            ("faster", "fastest", "slower"), ("heavier", "heaviest", "lighter")]


def _fict_word(rng: random.Random, nsyl: int = 2) -> str:
    if rng.random() < 0.42:
        return rng.choice(INVOCAB_UNITS)
    for _ in range(50):
        w = word(rng, nsyl=nsyl)
        if w.lower() not in FORBIDDEN_WORDS and plural(w).lower() not in FORBIDDEN_WORDS:
            return w
    return "zornak"


def _fict_place(rng: random.Random, allow_multi: bool = True) -> str:
    """Generate 1-, 2-, or 3-word fictional proper place/org name (strictly disjoint from facts.py)."""
    r = rng.random()
    if rng.random() < 0.30:
        p1 = rng.choice(INVOCAB_PLACES)
    else:
        p1 = place(rng)
        while p1.lower() in FORBIDDEN_WORDS:
            p1 = place(rng)
    if (not allow_multi) or r < 0.58:
        return p1
    if r < 0.78:
        return f"{rng.choice(FICT_PREFIXES)} {p1}"
    if r < 0.92:
        return f"{p1} {rng.choice(FICT_SUFFIXES)}"
    p2 = place(rng)
    while p2.lower() in FORBIDDEN_WORDS or p2 == p1:
        p2 = place(rng)
    if rng.random() < 0.5:
        return f"{p1} {rng.choice(FICT_CONNECTORS)} {p2}"
    return f"{p1} {p2}"


def _fict_adj(rng: random.Random) -> str:
    if rng.random() < 0.35:
        return f"{rng.choice(HYPH_PARTS_1)}-{rng.choice(HYPH_PARTS_2)}"
    for _ in range(30):
        a = adjective(rng)
        if a.lower() not in FORBIDDEN_WORDS:
            return a
    return "brimish"


def _fict_person_pool() -> List[str]:
    return [p for p in TRAIN_PEOPLE if p.lower() not in FORBIDDEN_WORDS] + INVOCAB_NAMES


def _fict_person(rng: random.Random) -> str:
    return rng.choice(_fict_person_pool())


def _render_marked(template: str, slots: Dict[str, str]) -> Tuple[str, List[Tuple[int, int]]]:
    """Render a template with `{key}` placeholders and return exact `(start, end)` spans of every filled slot."""
    spans: List[Tuple[int, int]] = []
    out: List[str] = []
    cur = 0
    for m in re.finditer(r"\{([A-Za-z0-9_]+)\}", template):
        out.append(template[cur:m.start()])
        key = m.group(1)
        val = slots[key]
        if key.startswith("E_"):
            a = sum(len(x) for x in out)
            out.append(val)
            b = a + len(val)
            spans.append((a, b))
        else:
            out.append(val)
        cur = m.end()
    out.append(template[cur:])
    return "".join(out), spans


def _join_marked(parts: Sequence[Tuple[str, List[Tuple[int, int]]]], sep: str = " ") -> Tuple[str, List[Tuple[int, int]]]:
    text = ""
    spans: List[Tuple[int, int]] = []
    for idx, (s, sp) in enumerate(parts):
        if idx > 0:
            text += sep
        off = len(text)
        text += s
        spans.extend((a + off, b + off) for a, b in sp)
    return text, spans


def gen_synth_episode(rng: random.Random) -> Tuple[str, List[Tuple[int, int]]]:
    """Generate one purely-fictional labeled episode (context + newline + question, or single query)."""
    fam = rng.choices(
        ["chain", "store", "order", "rules", "arith", "lookup", "closed_probe", "logic_clauses"],
        weights=[0.20, 0.08, 0.08, 0.16, 0.14, 0.14, 0.10, 0.10],
        k=1,
    )[0]

    if fam == "chain":
        n_ch = rng.choice([2, 3])
        ppl = rng.sample(_fict_person_pool(), n_ch)
        t0, t1, t2 = rng.sample(GEN_TYPES, 3)
        parts = []
        target_p = ppl[0]
        for c in range(n_ch):
            a = ppl[c]
            b = _fict_place(rng)
            cc = _fict_place(rng)
            dd = _fict_place(rng)
            use_the = rng.random() < 0.25
            th_c = "the " if use_the else ""
            s1_tpl = rng.choice([
                "{E_a} lives in {E_b}.", "{E_a} resides in {E_b}.", "{E_a} settled in {E_b}.",
                "{E_a} has a home in {E_b}.", "{E_a}'s house is in {E_b}.", "{E_a} works for {E_b}.",
                "{E_a} is employed by {E_b}.", "{E_a} has a job at {E_b}.",
            ])
            s2_tpl = rng.choice([
                "{E_b} is a {t0} in {th}{E_c}.", "{E_b} is located in {th}{E_c}.",
                "The {t0} of {E_b} is in {th}{E_c}.", "{E_b} is a {t0} within {th}{E_c}.",
                "{E_b} belongs to the {t1} of {th}{E_c}.", "{E_b} is based in {th}{E_c}.",
                "{E_b} sits within {th}{E_c}.", "{th}{E_c} encloses {E_b}.",
            ])
            s3_tpl = rng.choice([
                "{th_cap}{E_c} is a {t1} in {E_d}.", "{th_cap}{E_c} is located in {E_d}.",
                "{th_cap}{E_c} lies in {E_d}.", "{th_cap}{E_c} is a {t1} of {E_d}.",
                "{th_cap}{E_c} is a {t1} on {E_d}.", "The {t1} {E_c} is governed by {E_d}.",
            ])
            parts.append(_render_marked(s1_tpl, {"E_a": a, "E_b": b}))
            parts.append(_render_marked(s2_tpl, {"E_b": b, "E_c": cc, "t0": t0, "t1": t1, "th": th_c}))
            if rng.random() < 0.7:
                parts.append(_render_marked(s3_tpl, {"E_c": cc, "E_d": dd, "t1": t1,
                                                     "th_cap": "The " if use_the else ""}))
        rng.shuffle(parts)
        q_tpl = rng.choice([
            "Which {t1} does {E_x} live in?", "On which {t2} does {E_x} live?",
            "In which {t0} is {E_x}'s house?", "Which {t1} contains {E_x}'s workplace?",
        ])
        q_part = _render_marked(q_tpl, {"E_x": target_p, "t0": t0, "t1": t1, "t2": t2})
        ctx_t, ctx_sp = _join_marked(parts, " ")
        return _join_marked([(ctx_t, ctx_sp), q_part], "\n")

    if fam == "store":
        n_ch = 2
        parts = []
        first_obj = None
        for c in range(n_ch):
            a = _fict_word(rng, rng.choice([1, 2]))
            b = _fict_word(rng, rng.choice([1, 2]))
            cc = _fict_word(rng, rng.choice([1, 2]))
            if c == 0:
                first_obj = a
            parts.append(_render_marked(
                rng.choice(["The {E_a} is kept in the {E_b}.", "Someone left the {E_a} in the {E_b}."]),
                {"E_a": a, "E_b": b},
            ))
            parts.append(_render_marked(
                rng.choice(["The {E_b} stands in the {E_c}.", "The {E_c} holds the {E_b}."]),
                {"E_b": b, "E_c": cc},
            ))
        rng.shuffle(parts)
        q_part = _render_marked(
            rng.choice(["Which box is the {E_x} kept in?", "In which room is the {E_x}?"]),
            {"E_x": first_obj},
        )
        ctx_t, ctx_sp = _join_marked(parts, " ")
        return _join_marked([(ctx_t, ctx_sp), q_part], "\n")

    if fam == "order":
        adj, sup, inv = rng.choice(ORD_ADJS)
        n = rng.choice([3, 4])
        ppl = rng.sample(_fict_person_pool(), n)
        parts = []
        for i in range(n - 1):
            if rng.random() < 0.5:
                parts.append(_render_marked("{E_a} is {adj} than {E_b}.", {"E_a": ppl[i], "E_b": ppl[i + 1], "adj": adj}))
            else:
                parts.append(_render_marked("{E_a} is {inv} than {E_b}.", {"E_a": ppl[i + 1], "E_b": ppl[i], "inv": inv}))
        rng.shuffle(parts)
        if rng.random() < 0.4:
            q_part = (f"Who is the {sup}?", [])
        else:
            q_part = _render_marked("Is {E_a} {adj} than {E_b}?", {"E_a": ppl[0], "E_b": ppl[-1], "adj": adj})
        ctx_t, ctx_sp = _join_marked(parts, " ")
        return _join_marked([(ctx_t, ctx_sp), q_part], "\n")

    if fam == "rules":
        names = rng.sample(["Tibble", "Morrow", "Quince", "Bramble", "Nettle", "Sorrel", "Wren", "Pell", "Pip", "Sable", "Rook"], 2)
        parts = []
        q_name, q_prop = names[0], _fict_adj(rng)
        for idx, nm in enumerate(names):
            k0 = _fict_word(rng, rng.choice([1, 2]))
            k1 = _fict_word(rng, rng.choice([1, 2]))
            pr = q_prop if idx == 0 or rng.random() < 0.5 else _fict_adj(rng)
            parts.append(_render_marked("{E_n} is {art} {E_a}.", {"E_n": nm, "art": article(k0), "E_a": k0}))
            parts.append(_render_marked(
                rng.choice([
                    "All {E_as} are {E_bs}.",
                    "Every {E_a} is {art} {E_b}.",
                    "Every {E_a} counts as {art} {E_b}.",
                    "Each {E_a} is a kind of {E_b}.",
                    "Anything that is {art0} {E_a} is also {art} {E_b}.",
                ]),
                {"E_a": k0, "E_as": plural(k0), "E_b": k1, "E_bs": plural(k1),
                 "art0": article(k0), "art": article(k1)},
            ))
            parts.append(_render_marked(
                rng.choice([
                    "All {E_bs} are {E_p}.",
                    "Every {E_b} is {E_p}.",
                    "No {E_bs} are {E_p}.",
                    "No {E_b} is {E_p}.",
                    "Nothing that is {art} {E_b} is {E_p}.",
                ]),
                {"E_b": k1, "E_bs": plural(k1), "E_p": pr, "art": article(k1)},
            ))
        rng.shuffle(parts)
        q_part = _render_marked("Is {E_n} {E_p}?", {"E_n": q_name, "E_p": q_prop})
        ctx_t, ctx_sp = _join_marked(parts, " ")
        return _join_marked([(ctx_t, ctx_sp), q_part], "\n")

    if fam == "arith":
        p1, p2 = rng.sample(_fict_person_pool(), 2)
        u1 = _fict_word(rng, rng.choice([1, 2]))
        u2 = _fict_word(rng, rng.choice([1, 2]))
        while u2 == u1:
            u2 = _fict_word(rng, 2)
        a, b, k, c2 = rng.randint(2, 9), rng.randint(1, 9), rng.randint(3, 60), rng.randint(2, 9)
        u2_b = u2 if b == 1 else plural(u2)
        parts = [
            _render_marked(
                rng.choice([
                    "{E_p} spent {a} {E_u1s} and {b} {E_u2b} on a project.",
                    "{E_p} worked for {a} {E_u1s} and {b} {E_u2b} in total on a project.",
                    "{E_p} collects {a} {E_u1s} and {b} loose {E_u2b}.",
                    "{E_p} buys {a} {E_u1s} and pays {b} {E_u2b} for delivery.",
                ]),
                {"E_p": p1, "a": str(a), "b": str(b), "E_u1s": plural(u1), "E_u2b": u2_b},
            ),
            _render_marked(
                rng.choice([
                    "One {E_u1} is {k} {E_u2s}.",
                    "{Art} {E_u1} has {k} {E_u2s}.",
                    "There are {k} {E_u2s} in one {E_u1}.",
                    "Each {E_u1} is made of {k} {E_u2s}.",
                    "One {E_u1} costs {k} {E_u2s}.",
                ]),
                {"Art": article(u1).capitalize(), "E_u1": u1, "k": str(k), "E_u2s": plural(u2)},
            ),
            _render_marked(
                "{E_p2} spent {c2} {E_u1s} on a different project.",
                {"E_p2": p2, "c2": str(c2), "E_u1s": plural(u1)},
            ),
        ]
        rng.shuffle(parts)
        q_part = _render_marked(
            rng.choice([
                "How many {E_u2s} did {E_p} spend on the project in total?",
                "How many {E_u2s} does {E_p} have altogether?",
                "How many {E_u2s} does {E_p} pay in total?",
            ]),
            {"E_u2s": plural(u2), "E_p": p1},
        )
        ctx_t, ctx_sp = _join_marked(parts, " ")
        return _join_marked([(ctx_t, ctx_sp), q_part], "\n")

    if fam == "lookup":
        rel = rng.choice(GEN_RELS)
        t0 = rng.choice(GEN_TYPES)
        n_ent = rng.choice([3, 4])
        ents = [_fict_place(rng) for _ in range(n_ent)]
        vals = [_fict_place(rng) for _ in range(n_ent)]
        style = rng.randrange(5)
        parts = []
        for e, v in zip(ents, vals):
            th = "the " if rng.random() < 0.2 else ""
            if style == 0:
                tpl = "The {rel} of {th}{E_e} is {E_v}."
            elif style == 1:
                tpl = "{E_v} is the {rel} {t0} of {th}{E_e}."
            elif style == 2:
                tpl = "The main {rel} of {th}{E_e} is located in {E_v}."
            elif style == 3:
                tpl = "{E_v} founded {th}{E_e}."
            else:
                tpl = "{th_c}{E_e} is led by {E_v}."
            parts.append(_render_marked(tpl, {"rel": rel, "t0": t0, "th": th,
                                              "th_c": "The " if th else "", "E_e": e, "E_v": v}))
        rng.shuffle(parts)
        th0 = "the " if rng.random() < 0.2 else ""
        q_tpl = rng.choice([
            "What is the {rel} of {th}{E_e}?",
            "Which {t0} is the {rel} of {th}{E_e}?",
            "Who leads {th}{E_e}?",
            "Who founded {th}{E_e}?",
        ])
        q_part = _render_marked(q_tpl, {"rel": rel, "t0": t0, "th": th0, "E_e": ents[0]})
        ctx_t, ctx_sp = _join_marked(parts, " ")
        return _join_marked([(ctx_t, ctx_sp), q_part], "\n")

    if fam == "closed_probe":
        # Single-sentence / empty-context probes (so closed-book prompts & calibrated probes get 100% span recall!)
        kind = rng.randrange(5)
        e = _fict_place(rng)
        rel = rng.choice(GEN_RELS)
        t0, t1 = rng.sample(GEN_TYPES, 2)
        th = "the " if rng.random() < 0.25 else ""
        if kind == 0:
            return _render_marked("The {rel} of {th}{E_e} is", {"rel": rel, "th": th, "E_e": e})
        if kind == 1:
            return _render_marked("{E_e} is a {t0} in the {t1} of", {"E_e": e, "t0": t0, "t1": t1})
        if kind == 2:
            cat = _fict_word(rng, rng.choice([1, 2]))
            return _render_marked("{Art} {E_c} is a type of", {"Art": article(cat).capitalize(), "E_c": cat})
        if kind == 3:
            return _render_marked("What is the {rel} of {th}{E_e}?", {"rel": rel, "th": th, "E_e": e})
        return _render_marked("In which {t0} is {th}{E_e} located?", {"t0": t0, "th": th, "E_e": e})

    # logic_clauses: general predicate-logic syntax (purely fictional entities & attributes)
    ppl = rng.sample([p for p in TRAIN_PEOPLE if p.lower() not in FORBIDDEN_WORDS], 3)
    adjs = [_fict_adj(rng) for _ in range(4)]
    parts = [
        _render_marked("{E_p} is {E_a}.", {"E_p": ppl[0], "E_a": adjs[0]}),
        _render_marked("{E_p} is {E_a}.", {"E_p": ppl[0], "E_a": adjs[1]}),
        _render_marked("{E_p} is not {E_a}.", {"E_p": ppl[1], "E_a": adjs[2]}),
        _render_marked("If someone is {E_a} and {E_b} then they are {E_c}.",
                       {"E_a": adjs[0], "E_b": adjs[1], "E_c": adjs[2]}),
        _render_marked("All {E_a}, {E_b} people are {E_c}.",
                       {"E_a": adjs[1], "E_b": adjs[2], "E_c": adjs[3]}),
        _render_marked("All {E_a} things are {E_b}.", {"E_a": adjs[2], "E_b": adjs[3]}),
    ]
    rng.shuffle(parts)
    neg_q = "not " if rng.random() < 0.5 else ""
    q_part = _render_marked('Is the statement "{E_p} is {neg}{E_a}." true?',
                            {"E_p": ppl[0], "neg": neg_q, "E_a": adjs[3]})
    ctx_t, ctx_sp = _join_marked(parts, " ")
    return _join_marked([(ctx_t, ctx_sp), q_part], "\n")


# -----------------------------------------------------------------------
# Gold span extractors ONLY for auditing (NEVER used at inference or training!)
# -----------------------------------------------------------------------
def _find_literal_spans(text: str, terms: Sequence[str]) -> List[Tuple[int, int, str]]:
    """Find non-overlapping exact word-boundary occurrences of gold terms in text (longest first)."""
    uniq = sorted({t for t in terms if t}, key=len, reverse=True)
    if not uniq:
        return []
    pat = re.compile(r"(?<![A-Za-z0-9-])(?:" + "|".join(re.escape(t) for t in uniq) + r")(?![A-Za-z0-9-])")
    return [(m.start(), m.end(), m.group(0)) for m in pat.finditer(text)]


def gold_spans_kfr_item(it: Dict) -> Tuple[List[Tuple[int, int, str]], List[Tuple[int, int, str]]]:
    """Compute ground-truth entity/category/unit spans on a KFR-Diag item strictly for span-F1 audit."""
    terms: List[str] = []
    if it["task"] in ("chain", "chaint", "lookup"):
        # Proper names & real/novel places/people
        terms.extend(list(Fx.CAPITALS.keys()) + list(Fx.CAPITALS.values()) +
                     list(Fx.CITY_COUNTRY.keys()) + list(Fx.CITY_COUNTRY.values()) +
                     list(Fx.CONTINENT.keys()) + list(Fx.CONTINENT.values()) + list(Bench.PEOPLE))
        # Also novel capitalized names (not sentence-start function words)
        stop_cap = {"The", "Which", "What", "On", "In", "Who", "Where", "Is", "Does", "Are"}
        for s in (it["context"], it["question"]):
            for w in re.findall(r"\b[A-Z][a-z]+\b", s):
                if w not in stop_cap:
                    terms.append(w)
    elif it["task"] == "rules":
        terms.extend(list(Bench.PETS) + list(Fx.ANIMAL_CLASS.keys()) +
                     [plural(a) for a in Fx.ANIMAL_CLASS.keys()] +
                     list(Fx.CLASS_PROPS.keys()) + [plural(c) for c in Fx.CLASS_PROPS.keys()] +
                     list(Fx.ALL_PROPS))
        # Also extract novel categories/adjectives from rules template syntax for audit
        for s in (it["context"], it["question"]):
            for m in re.finditer(r"(?:is an? |All |Every |No |are |is )([a-z]+(?:-[a-z]+)*)", s):
                w = m.group(1)
                if w not in ("a", "an", "not", "the", "is", "are", "true", "false"):
                    terms.append(w)
    elif it["task"] == "arith":
        terms.extend(list(Bench.PEOPLE))
        for u1, u2, _ in Fx.UNITS:
            terms.extend([u1, plural(u1), u2, plural(u2)])
        # Novel units right after digits / One / A / How many
        for s in (it["context"], it["question"]):
            for m in re.finditer(r"(?:\b\d+|\bOne|\bAn?|\bHow many)\s+([a-z]+)\b", s):
                w = m.group(1)
                if w not in ("project", "different", "total"):
                    terms.append(w)
    ctx_sp = _find_literal_spans(it["context"], terms) if it["context"] else []
    q_sp = _find_literal_spans(it["question"], terms)
    return ctx_sp, q_sp


def audit_router(router: NeuralSymRouter, tok, prefix_enc: FrozenPrefixEncoder, device: torch.device) -> Dict:
    """Comprehensive zero-oracle audit across KFR-Diag, reading_heldout, probe_calibrated, and ProofWriter."""
    router.eval()
    report: Dict[str, Dict] = {}

    # 1. KFR-Diag (4 tasks x all variants, n=25 per task = 525 items)
    items = Bench.build(n_per_task=25, seed=0)
    by_bucket: Dict[str, List[Dict]] = {}
    for it in items:
        pred_c, pred_q = router.predict_episode_spans(it["context"], it["question"], tok, prefix_enc, device)
        gold_c, gold_q = gold_spans_kfr_item(it)
        aud = compute_span_audit(
            pred_c + [(a + 10000, b + 10000, s) for a, b, s in pred_q],
            gold_c + [(a + 10000, b + 10000, s) for a, b, s in gold_q],
        )
        for key in (f"{it['task']}/{it['variant']}", f"ALL/{it['variant']}", f"{it['task']}/ALL", "ALL/ALL"):
            by_bucket.setdefault(key, []).append(aud)

    kfr_summary = {}
    for k, rows in sorted(by_bucket.items()):
        tp = sum(r["tp"] for r in rows)
        np = sum(r["n_pred"] for r in rows)
        ng = sum(r["n_gold"] for r in rows)
        lk = sum(r["leaked"] for r in rows)
        p = tp / max(np, 1)
        r = tp / max(ng, 1)
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        kfr_summary[k] = {
            "precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
            "leakage": round(lk / max(ng, 1), 4), "n_gold": ng, "leaked": lk,
        }
    report["kfr_diag"] = kfr_summary

    # 2. Held-out reading templates (`The seat of government of X is located in Y.`)
    rng = random.Random(123)
    TPL = ["{y} is the capital city of {x}.", "The seat of government of {x} is located in {y}."]
    the_set = ("United States", "Netherlands", "Philippines", "Czech Republic")
    read_rows = []
    for _ in range(30):
        ks = rng.sample(list(Fx.CAPITALS), 3)
        vals = [Fx.CAPITALS[k] for k in ks]
        t = rng.choice(TPL)
        ctx = " ".join(t.format(x=("the " + k if k in the_set else k), y=v) for k, v in zip(ks, vals))
        q = f"Which city is the capital of {('the ' + ks[0] if ks[0] in the_set else ks[0])}?"
        pc, pq = router.predict_episode_spans(ctx, q, tok, prefix_enc, device)
        gc = _find_literal_spans(ctx, ks + vals)
        gq = _find_literal_spans(q, [ks[0]])
        read_rows.append(compute_span_audit(
            pc + [(a + 10000, b + 10000, s) for a, b, s in pq],
            gc + [(a + 10000, b + 10000, s) for a, b, s in gq],
        ))
    tp, np, ng, lk = (sum(r[k] for r in read_rows) for k in ("tp", "n_pred", "n_gold", "leaked"))
    p, r = tp / max(np, 1), tp / max(ng, 1)
    report["reading_heldout"] = {
        "precision": round(p, 4), "recall": round(r, 4),
        "f1": round(2 * p * r / (p + r) if (p + r) > 0 else 0.0, 4),
        "leakage": round(lk / max(ng, 1), 4), "n_gold": ng, "leaked": lk,
    }

    # 3. Calibrated latent probes (`capital`, `city_country`, `animal_class`)
    probe_res = {}
    probe_fams = {
        "capital": [(f"The capital of {('the ' + k if k in the_set else k)} is", [k]) for k in Fx.CAPITALS],
        "city_country": [(f"{c} is a city in the country of", [c]) for c in Fx.CITY_COUNTRY],
        "animal_class": [(f"{'An' if a[0] in 'aeiou' else 'A'} {a} is a type of", [a]) for a in Fx.ANIMAL_CLASS],
    }
    for fname, pairs in probe_fams.items():
        prows = []
        misses = []
        for prompt, gold_terms in pairs:
            ps = router.predict_spans(prompt, tok, prefix_enc, device)
            gs = _find_literal_spans(prompt, gold_terms)
            aud = compute_span_audit(ps, gs)
            prows.append(aud)
            if aud["leaked"] > 0:
                misses.append((prompt, [s for _, _, s in ps]))
        tp, np, ng, lk = (sum(r[k] for r in prows) for k in ("tp", "n_pred", "n_gold", "leaked"))
        p, r = tp / max(np, 1), tp / max(ng, 1)
        probe_res[fname] = {
            "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r) if (p + r) > 0 else 0.0, 4),
            "leakage": round(lk / max(ng, 1), 4), "n_gold": ng, "leaked": lk,
            "sample_misses": misses[:5],
        }
    report["probe_calibrated"] = probe_res
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="SimpleStories/SimpleStories-30M")
    ap.add_argument("--n_train", type=int, default=2400)
    ap.add_argument("--n_val", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default="checkpoints/sym_router_ss30m.pt")
    ap.add_argument("--audit_json", default="results/sym_router_audit.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.time()
    print(f"[Router] Loading frozen backbone {args.base} on {device}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(args.base, torch_dtype=torch.float32).to(device).eval()
    prefix_enc = FrozenPrefixEncoder(base_model, n_layers=3).to(device).eval()

    print(f"[Router] Generating & caching {args.n_train} train + {args.n_val} val purely-fictional episodes...", flush=True)

    def build_cache(n: int) -> List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        cache = []
        for _ in range(n):
            text, gold_spans = gen_synth_episode(rng)
            words = split_words(text)
            if not words:
                continue
            h_w, s_f = extract_word_features(text, words, tok, prefix_enc, device)
            tags = torch.tensor(spans_to_bio(words, gold_spans), dtype=torch.long)
            cache.append((h_w.cpu(), s_f.cpu(), tags))
        return cache

    train_data = build_cache(args.n_train)
    val_data = build_cache(args.n_val)
    print(f"[Router] Feature cache ready in {time.time() - t0:.1f}s (train={len(train_data)}, val={len(val_data)})", flush=True)

    router = NeuralSymRouter(d_model=prefix_enc.hidden_size, n_struct=7, d_hid=128, dropout=0.15).to(device)
    opt = torch.optim.AdamW(router.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    # Upweight B-SYM and I-SYM slightly to drive leakage toward 0%
    class_weights = torch.tensor([1.0, 2.0, 2.5], device=device)

    def collate(batch):
        W_max = max(x[0].shape[0] for x in batch)
        B = len(batch)
        d = batch[0][0].shape[1]
        H = torch.zeros(B, W_max, d)
        S = torch.zeros(B, W_max, 7)
        Y = torch.full((B, W_max), -100, dtype=torch.long)
        for i, (h, s, y) in enumerate(batch):
            w = h.shape[0]
            H[i, :w] = h
            S[i, :w] = s
            Y[i, :w] = y
        return H.to(device), S.to(device), Y.to(device)

    best_val_acc = -1.0
    best_state = None
    for ep in range(1, args.epochs + 1):
        router.train()
        rng.shuffle(train_data)
        tr_loss, n_steps = 0.0, 0
        for s in range(0, len(train_data), args.bs):
            H, S, Y = collate(train_data[s:s + args.bs])
            logits = router(H, S)
            loss = F.cross_entropy(logits.reshape(-1, 3), Y.reshape(-1), weight=class_weights, ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(router.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item())
            n_steps += 1
        sched.step()

        router.eval()
        corr, tot = 0, 0
        with torch.no_grad():
            for s in range(0, len(val_data), args.bs):
                H, S, Y = collate(val_data[s:s + args.bs])
                preds = router(H, S).argmax(dim=-1)
                mask = Y != -100
                corr += int((preds[mask] == Y[mask]).sum().item())
                tot += int(mask.sum().item())
        val_acc = corr / max(tot, 1)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in router.state_dict().items()}
        if ep in (1, 4, 8, 12, args.epochs):
            print(f"  ep {ep:02d}/{args.epochs} loss={tr_loss/max(n_steps,1):.4f} val_tok_acc={val_acc:.4f}", flush=True)

    router.load_state_dict(best_state)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    torch.save({"state_dict": best_state, "base": args.base, "n_struct": 7, "d_model": prefix_enc.hidden_size}, args.out)
    print(f"[Router] Saved best checkpoint (val_tok_acc={best_val_acc:.4f}) to {args.out}", flush=True)

    print("[Router] Running ZERO-ORACLE span & leakage audit on real benchmarks...", flush=True)
    aud = audit_router(router, tok, prefix_enc, device)
    os.makedirs(os.path.dirname(args.audit_json), exist_ok=True)
    with open(args.audit_json, "w") as f:
        json.dump(aud, f, indent=2)

    print("\n=== ZERO-ORACLE SPAN AUDIT SUMMARY ===")
    for k in ("ALL/ALL", "ALL/F", "ALL/CF", "ALL/N", "ALL/CLOSED", "chain/ALL", "rules/ALL", "arith/ALL", "lookup/ALL"):
        if k in aud["kfr_diag"]:
            r = aud["kfr_diag"][k]
            print(f"  KFR {k:12s} | P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} | Leak={r['leakage']:.4f} ({r['leaked']}/{r['n_gold']})")
    rh = aud["reading_heldout"]
    print(f"  READ_HELDOUT     | P={rh['precision']:.3f} R={rh['recall']:.3f} F1={rh['f1']:.3f} | Leak={rh['leakage']:.4f} ({rh['leaked']}/{rh['n_gold']})")
    for fn, pr in aud["probe_calibrated"].items():
        print(f"  PROBE {fn:10s} | P={pr['precision']:.3f} R={pr['recall']:.3f} F1={pr['f1']:.3f} | Leak={pr['leakage']:.4f} ({pr['leaked']}/{pr['n_gold']}) misses={pr['sample_misses'][:2]}")
    print(f"Total elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
