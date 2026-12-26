"""Matched 3-Way Training & Evaluation Harness (`scripts/train_gauge_lm.py`).

Trains and evaluates ALL THREE architectures on the EXACT SAME zero-encyclopedia backbone
(`SimpleStories/SimpleStories-30M`) and EXACT SAME purely-fictional cached training pool:
  1. `--mode std`       : Vanilla SimpleStories-30M fine-tuning (raw text in -> raw text out)
  2. `--mode kllm`      : KLLM static placeholders [ENT_1..64] + NeuralSymRouter (Cohen et al., 2026)
  3. `--mode gaugecore` : GaugeCore-LM (exact O(d_e) EquivPrefixBlock + 3 CausalEquivCouplers
                          + DualSymPointerHead) + NeuralSymRouter

Supports two strictly fictional training tracks:
  - `--track v1`: Strictly matched to `claude/kfr-track` `kfr/traingen.py` (`--arith_steps --untyped_p 0.35`).
  - `--track v2`: Hardened multi-logic + distractor-haystack + diverse-paraphrase fictional curriculum
                  (verified 0% overlap with `kfr/facts.py`, `reading_heldout`, and `ProofWriter-OWA`).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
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
from kfr import traingen  # noqa: E402
from kfr.gauge_eval import (  # noqa: E402
    build_reading_heldout_items,
    evaluate_unified,
    format_trace_prompt,
    load_router,
    save_unified_checkpoint,
)
from kfr.gauge_lm import GaugeCoreLM  # noqa: E402
from kfr.kllm import add_kllm_tokens, align_target_kllm, bind_episode_kllm  # noqa: E402
from kfr.names import Unique, adjective, article, place, plural, word  # noqa: E402
from kfr.sym_router import (  # noqa: E402
    align_target_symbols,
    bind_episode_with_spans,
    tokenize_with_sym_ids,
)
from kfr.traingen import TRAIN_PEOPLE  # noqa: E402

# Words strictly forbidden from V2 fictional generators (kfr/facts.py + KFR-Diag templates + ProofWriter vocab)
_V2_FORBIDDEN = {
    "capital", "seat", "government", "lives", "resides", "continent", "country", "city",
    "spent", "worked", "project", "blue", "green", "red", "white", "quiet", "round",
    "cold", "rough", "furry", "smart", "big", "kind", "nice", "young", "bear", "cow",
    "mouse", "lion", "rabbit", "dog", "cat", "anne", "harry", "charlie", "dave", "erin",
    "fiona", "gary", "bob", "alan", "hour", "minute", "second", "week", "day", "month",
    "year", "decade", "century", "dozen", "egg", "mammal", "bird", "reptile", "fish", "insect",
} | {
    w.lower()
    for grp in [list(Fx.CAPITALS), list(Fx.CAPITALS.values()), list(Fx.CITY_COUNTRY),
                list(Fx.CONTINENT), list(Fx.ANIMAL_CLASS), list(Fx.CLASS_PROPS), list(Fx.ALL_PROPS)]
    for item in grp
    for w in re.findall(r"[A-Za-z-]+", item)
}

_V2_RELS = ["hub", "center", "port", "headquarters", "hall", "origin", "chief",
            "base", "crest", "emblem", "venue", "citadel", "anchor", "beacon",
            "founder", "leader", "mascot", "flag", "river"]
_V2_TYPES = ["town", "district", "province", "realm", "domain", "sector", "zone",
             "region", "ward", "borough", "territory", "landmass", "county", "valley"]


def _fict_place_v2(rng: random.Random) -> str:
    p = place(rng)
    while p.lower() in _V2_FORBIDDEN:
        p = place(rng)
    if rng.random() < 0.22:
        pref = rng.choice(["New", "North", "South", "East", "West", "Port", "Fort", "Upper", "Lower"])
        return f"{pref} {p}"
    return p


def _fict_word_v2(rng: random.Random, nsyl: int = 2) -> str:
    for _ in range(40):
        w = word(rng, nsyl=nsyl)
        if w.lower() not in _V2_FORBIDDEN and plural(w).lower() not in _V2_FORBIDDEN:
            return w
    return "zornak"


def _fict_adj_v2(rng: random.Random) -> str:
    if rng.random() < 0.28:
        p1 = rng.choice(["soft", "dark", "pale", "swift", "bold", "crisp", "flat", "thin", "tall", "wide"])
        p2 = rng.choice(["coated", "winged", "shelled", "tailed", "horned", "striped", "footed", "rimmed", "tipped"])
        return f"{p1}-{p2}"
    for _ in range(30):
        a = adjective(rng)
        if a.lower() not in _V2_FORBIDDEN:
            return a
    return "zobbly"


def _gen_v2_distractor_sents(rng: random.Random, n: int) -> List[str]:
    """Generate `n` purely fictional unrelated distractor sentences."""
    sents = []
    for _ in range(n):
        kind = rng.randrange(3)
        a, b = _fict_place_v2(rng), _fict_place_v2(rng)
        if kind == 0:
            t = rng.choice(_V2_TYPES)
            sents.append(rng.choice([
                f"{a} is a {t} in {b}.",
                f"{a} sits within {b}.",
                f"{a} is situated in {b}.",
                f"{a} belongs to {b}.",
            ]))
        elif kind == 1:
            rel = rng.choice(_V2_RELS)
            sents.append(f"The {rel} of {a} is {b}.")
        else:
            p = rng.choice(TRAIN_PEOPLE)
            adj = _fict_adj_v2(rng)
            sents.append(f"{p} is {adj}.")
    return sents


def gen_v2_chain(rng: random.Random, unanswerable: bool) -> Dict:
    """Purely fictional 2-to-4-hop chains with diverse verbs/types and terminal-hop questions."""
    hops = rng.choices([2, 3, 4], weights=[0.42, 0.43, 0.15], k=1)[0]
    n_chains = rng.choice([2, 3])
    ppl = rng.sample(TRAIN_PEOPLE, n_chains)
    types = rng.sample(_V2_TYPES, hops)
    untyped = rng.random() < 0.45

    v0 = rng.choice(["{a} dwells in {b}.", "{a} stays in {b}.", "{a} settled in {b}.",
                     "{a} owns a cabin in {b}.", "{a} has a home in {b}.", "{a} works at {b}."])
    v_up = [rng.choice([
        f"{{a}} is a {t} in {{b}}.", f"{{a}} is situated in {{b}}.", f"{{a}} sits within {{b}}.",
        f"{{a}} belongs to {{b}}.", f"{{a}} lies within {{b}}.", f"The {t} of {{a}} is in {{b}}.",
        f"{{a}} forms part of {{b}}.", f"{{a}} falls within {{b}}.",
    ]) if not untyped else rng.choice([
        "{a} is situated in {b}.", "{a} lies within {b}.", "{a} sits within {b}.", "{a} belongs to {b}."
    ]) for t in types]

    chains = []
    for c in range(n_chains):
        ch = [ppl[c]] + [_fict_place_v2(rng) for _ in range(hops)]
        chains.append(ch)

    drop_lvl = rng.randrange(hops) if unanswerable else None
    sents, target_sents = [], []
    for c, ch in enumerate(chains):
        for lvl in range(hops):
            s = (v0 if lvl == 0 else v_up[lvl - 1]).format(a=ch[lvl], b=ch[lvl + 1])
            if c == 0 and lvl == drop_lvl:
                continue
            sents.append(s)
            if c == 0:
                target_sents.append((lvl, s))

    if rng.random() < 0.40:
        sents.extend(_gen_v2_distractor_sents(rng, rng.randint(2, 7)))
    rng.shuffle(sents)

    t_last = types[-1]
    q = rng.choice([
        f"Which {t_last} does {ppl[0]} dwell in?",
        f"On which {t_last} does {ppl[0]} stay?",
        f"In which {t_last} is {ppl[0]}'s cabin?",
        f"Which {t_last} contains {ppl[0]}'s home?",
    ])
    if unanswerable:
        used = [s for l, s in sorted(target_sents) if l < drop_lvl]
        tr = ("Facts used: " + (" ".join(used) if used else "none") +
              f" Missing: the context does not link {chains[0][drop_lvl]} further.")
        return {"family": "v2_chain", "context": " ".join(sents), "question": q,
                "trace": tr, "answer": "unknown", "target": f"{tr} Answer: unknown"}

    used = [s for _, s in sorted(target_sents)]
    ans = chains[0][-1]
    tr = "Facts used: " + " ".join(used)
    return {"family": "v2_chain", "context": " ".join(sents), "question": q,
            "trace": tr, "answer": ans, "target": f"{tr} Answer: {ans}"}


def gen_v2_rules(rng: random.Random, unanswerable: bool) -> Dict:
    """Purely fictional Aristotelian syllogisms with BOTH plural and singular quantifiers."""
    depth = rng.choice([1, 2, 3])
    neg = rng.random() < 0.5
    kinds = [_fict_word_v2(rng, rng.choice([1, 2])) for _ in range(depth + 1)]
    prop = _fict_adj_v2(rng)
    name = rng.choice(["Tibble", "Morrow", "Quince", "Bramble", "Nettle", "Sorrel", "Wren", "Pell"])

    s = [f"{name} is {article(kinds[0])} {kinds[0]}."]
    for k in range(depth):
        a, b = kinds[k], kinds[k + 1]
        s.append(rng.choice([
            f"All {plural(a)} are {plural(b)}.",
            f"Every {a} is {article(b)} {b}.",
            f"Every {a} counts as {article(b)} {b}.",
            f"Each {a} is a kind of {b}.",
            f"Anything that is {article(a)} {a} is also {article(b)} {b}.",
        ]))
    last = kinds[depth]
    if neg:
        s.append(rng.choice([
            f"No {plural(last)} are {prop}.",
            f"No {last} is {prop}.",
            f"Nothing that is {article(last)} {last} is {prop}.",
        ]))
    else:
        s.append(rng.choice([
            f"All {plural(last)} are {prop}.",
            f"Every {last} is {prop}.",
            f"Anything that is {article(last)} {last} is {prop}.",
        ]))

    # Opposite-polarity distractor chain
    dk = [_fict_word_v2(rng, rng.choice([1, 2])) for _ in range(2)]
    dname = rng.choice(["Pip", "Sable", "Fig", "Dune", "Ember", "Rook"])
    dist = [
        f"{dname} is {article(dk[0])} {dk[0]}.",
        rng.choice([f"All {plural(dk[0])} are {plural(dk[1])}.", f"Every {dk[0]} is {article(dk[1])} {dk[1]}."]),
        (f"All {plural(dk[1])} are {prop}." if neg else f"No {plural(dk[1])} are {prop}."),
    ]
    if rng.random() < 0.35:
        dist.extend(_gen_v2_distractor_sents(rng, rng.randint(2, 5)))

    q = f"Is {name} {prop}?"
    if unanswerable:
        drop = rng.randrange(1, depth + 1)
        s2 = [t for k, t in enumerate(s) if k != drop]
        all_s = s2 + dist
        rng.shuffle(all_s)
        tr = "Facts used: " + " ".join(s2) + f" Missing: the context does not connect {kinds[drop - 1]} to {kinds[drop]}."
        return {"family": "v2_rules", "context": " ".join(all_s), "question": q,
                "trace": tr, "answer": "unknown", "target": f"{tr} Answer: unknown"}

    all_s = s + dist
    rng.shuffle(all_s)
    ans = "no" if neg else "yes"
    tr = "Facts used: " + " ".join(s) + f" So {name} is {'not ' if neg else ''}{prop}."
    return {"family": "v2_rules", "context": " ".join(all_s), "question": q,
            "trace": tr, "answer": ans, "target": f"{tr} Answer: {ans}"}


def gen_v2_arith(rng: random.Random, unanswerable: bool) -> Dict:
    """Purely fictional unit conversions with single-digit procedural step decomposition."""
    p1, p2 = rng.sample(TRAIN_PEOPLE, 2)
    u1 = _fict_word_v2(rng, rng.choice([1, 2]))
    u2 = _fict_word_v2(rng, rng.choice([1, 2]))
    while u2 == u1:
        u2 = _fict_word_v2(rng, 2)

    a = rng.randint(2, 9)
    k = rng.choice([rng.randint(3, 15), rng.randint(3, 15), rng.choice([10, 12, 20, 24, 30, 60, 100])])
    b = rng.randint(1, min(k - 1, 9))
    c2 = rng.randint(2, 9)
    u2_b = u2 if b == 1 else plural(u2)

    s_act = rng.choice([
        f"{p1} used {a} {plural(u1)} and {b} {u2_b} on a task.",
        f"{p1} logged {a} {plural(u1)} and {b} {u2_b} in total on a job.",
        f"{p1} gathered {a} {plural(u1)} and {b} loose {u2_b}.",
        f"{p1} packed {a} {plural(u1)} and {b} extra {u2_b} for a trip.",
    ])
    s_conv = rng.choice([
        f"One {u1} equals {k} {plural(u2)}.",
        f"{article(u1).capitalize()} {u1} contains {k} {plural(u2)}.",
        f"There are {k} {plural(u2)} in one {u1}.",
        f"Each {u1} is made of {k} {plural(u2)}.",
    ])
    s_dist = f"{p2} used {c2} {plural(u1)} on a separate task."
    q = rng.choice([
        f"How many {plural(u2)} did {p1} use on the task in total?",
        f"How many {plural(u2)} does {p1} have altogether?",
        f"How many {plural(u2)} did {p1} log in total?",
    ])

    if unanswerable:
        sents = [s_act, s_dist]
        rng.shuffle(sents)
        tr = f"Facts used: {s_act} Missing: the context does not say how many {plural(u2)} make one {u1}."
        return {"family": "v2_arith", "context": " ".join(sents), "question": q,
                "trace": tr, "answer": "unknown", "target": f"{tr} Answer: unknown"}

    sents = [s_act, s_conv, s_dist]
    rng.shuffle(sents)
    prod = a * k
    ans = prod + b
    comp = f" Compute: {traingen.mul_steps(a, k)}; {prod} + {b} = {ans}."
    tr = f"Facts used: {s_act} {s_conv}{comp}"
    return {"family": "v2_arith", "context": " ".join(sents), "question": q,
            "trace": tr, "answer": str(ans), "target": f"{tr} Answer: {ans}"}


def gen_v2_lookup_paraphrase(rng: random.Random, unanswerable: bool) -> Dict:
    """Diverse fictional 1-hop lookup paraphrases (NEVER using 'capital' or 'seat of government')."""
    rel = rng.choice(_V2_RELS)
    t0 = rng.choice(_V2_TYPES)
    n_pairs = rng.randint(3, 5)
    ents = [_fict_place_v2(rng) for _ in range(n_pairs)]
    vals = [_fict_place_v2(rng) for _ in range(n_pairs)]
    tpl = rng.choice([
        f"The {rel} of {{e}} is {{v}}.",
        f"{{v}} is the {rel} {t0} of {{e}}.",
        f"The {rel} {t0} of {{e}} is {{v}}.",
        f"The main {rel} of {{e}} is situated in {{v}}.",
        f"The central {rel} of {{e}} sits in {{v}}.",
        f"{{v}} serves as the {rel} of {{e}}.",
    ])
    sents = [tpl.format(e=e, v=v) for e, v in zip(ents, vals)]
    q = rng.choice([
        f"Which {t0} is the {rel} of {ents[0]}?",
        f"What is the {rel} of {ents[0]}?",
    ])
    if unanswerable:
        kept = sents[1:]
        if rng.random() < 0.35:
            kept.extend(_gen_v2_distractor_sents(rng, rng.randint(2, 6)))
        rng.shuffle(kept)
        tr = f"Facts used: none Missing: the context does not mention the {rel} of {ents[0]}."
        return {"family": "v2_lookup", "context": " ".join(kept), "question": q,
                "trace": tr, "answer": "unknown", "target": f"{tr} Answer: unknown"}
    target_s = sents[0]
    if rng.random() < 0.35:
        sents.extend(_gen_v2_distractor_sents(rng, rng.randint(2, 6)))
    rng.shuffle(sents)
    tr = f"Facts used: {target_s}"
    return {"family": "v2_lookup", "context": " ".join(sents), "question": q,
            "trace": tr, "answer": vals[0], "target": f"{tr} Answer: {vals[0]}"}


def gen_v2_logic_conj(rng: random.Random, unanswerable: bool) -> Dict:
    """Fictional ProofWriter-style multi-premise conjunction / negation deduction (0% ProofWriter vocab)."""
    ppl = rng.sample(TRAIN_PEOPLE, 3)
    x, y, z = ppl[0], ppl[1], ppl[2]
    adjs = []
    while len(adjs) < 6:
        a = _fict_adj_v2(rng)
        if a not in adjs:
            adjs.append(a)
    a0, a1, a2, a3, d0, d1 = adjs

    depth = rng.choice([0, 1, 2])
    neg_stmt = rng.random() < 0.45
    neg_concl = rng.random() < 0.35

    sents: List[str] = []
    used: List[str] = []
    if depth == 0:
        s0 = f"{x} is {'not ' if neg_concl else ''}{a0}."
        if not unanswerable:
            sents.append(s0)
            used.append(s0)
        q_prop = a0
    elif depth == 1:
        s0 = f"{x} is {a0}."
        s1 = f"{x} is {a1}."
        r1 = rng.choice([
            f"If someone is {a0} and {a1} then they are {'not ' if neg_concl else ''}{a2}.",
            f"All {a0}, {a1} people are {'not ' if neg_concl else ''}{a2}.",
            f"If something is {a0} and {a1} then it is {'not ' if neg_concl else ''}{a2}.",
        ])
        if unanswerable:
            if rng.random() < 0.5:
                sents.extend([s0, r1])
                used.append(s0)
                miss = f"whether {x} is {a1}"
            else:
                sents.extend([s0, s1])
                used.extend([s0, s1])
                miss = f"whether {x} is {a2}"
        else:
            sents.extend([s0, s1, r1])
            used.extend([s0, s1, r1])
        q_prop = a2
    else:
        s0 = f"{x} is {a0}."
        s1 = f"{x} is {a1}."
        r1 = f"If someone is {a0} and {a1} then they are {a2}."
        r2 = rng.choice([
            f"All {a2} people are {'not ' if neg_concl else ''}{a3}.",
            f"All {a2} things are {'not ' if neg_concl else ''}{a3}.",
            f"If something is {a2} then it is {'not ' if neg_concl else ''}{a3}.",
        ])
        if unanswerable:
            drop = rng.randrange(3)
            if drop == 0:
                sents.extend([s0, r1, r2])
                used.append(s0)
                miss = f"whether {x} is {a1}"
            elif drop == 1:
                sents.extend([s0, s1, r2])
                used.extend([s0, s1])
                miss = f"whether {x} is {a2}"
            else:
                sents.extend([s0, s1, r1])
                used.extend([s0, s1, r1])
                miss = f"whether {a2} implies {a3}"
        else:
            sents.extend([s0, s1, r1, r2])
            used.extend([s0, s1, r1, r2])
        q_prop = a3

    sents.append(f"{y} is {d0}.")
    sents.append(f"{y} is {a0}.")
    sents.append(f"{z} is {d1}.")
    sents.append(f"All {d0} people are {d1}.")
    if rng.random() < 0.5:
        sents.append(f"If someone is {d0} and {d1} then they are {q_prop}.")
    rng.shuffle(sents)

    stmt = f"{x} is {'not ' if neg_stmt else ''}{q_prop}."
    q = f'Is the statement "{stmt}" true?'

    if unanswerable:
        miss_txt = locals().get("miss", f"whether {x} is {q_prop}")
        tr = "Facts used: " + (" ".join(used) if used else "none") + f" Missing: the context does not say {miss_txt}."
        return {"family": "v2_logic", "context": " ".join(sents), "question": q,
                "trace": tr, "answer": "unknown", "target": f"{tr} Answer: unknown"}

    ans = "yes" if (neg_stmt == neg_concl) else "no"
    concl = f" So {x} is {'not ' if neg_concl else ''}{q_prop}."
    tr = "Facts used: " + " ".join(used) + concl
    return {"family": "v2_logic", "context": " ".join(sents), "question": q,
            "trace": tr, "answer": ans, "target": f"{tr} Answer: {ans}"}


def gen_v2_closed_fictional(rng: random.Random) -> Dict:
    """100% fictional closed-book / irrelevant-context abstention (ZERO real-world questions!)."""
    e = _fict_place_v2(rng)
    p = rng.choice(TRAIN_PEOPLE)
    rel = rng.choice(_V2_RELS)
    t0 = rng.choice(_V2_TYPES)
    adj = _fict_adj_v2(rng)
    u = _fict_word_v2(rng, 2)
    q = rng.choice([
        f"What is the {rel} of {e}?",
        f"Which {t0} is the {rel} of {e}?",
        f"Which {t0} does {p} dwell in?",
        f"Is {p} {adj}?",
        f"How many {plural(u)} does {p} have?",
    ])
    if rng.random() < 0.65:
        return {"family": "v2_closed", "context": "(no context)", "question": q,
                "trace": "Facts used: none Missing: the context is empty.",
                "answer": "unknown", "target": "Facts used: none Missing: the context is empty. Answer: unknown"}
    ctx = " ".join(_gen_v2_distractor_sents(rng, rng.randint(2, 4)))
    return {"family": "v2_closed", "context": ctx, "question": q,
            "trace": "Facts used: none Missing: the context does not mention this.",
            "answer": "unknown", "target": "Facts used: none Missing: the context does not mention this. Answer: unknown"}


_V3_OPEN_VERBS = [
    ("paints", "paint"), ("studies", "study"), ("sings", "sing"), ("trains", "train"),
    ("teaches", "teach"), ("cooks", "cook"), ("gardens", "garden"), ("sleeps", "sleep"),
    ("reads", "read"), ("bakes", "bake"), ("swims", "swim"), ("draws", "draw"),
    ("dwells", "dwell"), ("stays", "stay"), ("camps", "camp"), ("lodges", "lodge"),
]


def _add_steps(prod: int, b: int) -> str:
    """Explicit carry-free addition trace when needed, else direct sum."""
    return f"{prod} + {b} = {prod + b}"


def gen_v3_chain(rng: random.Random, unanswerable: bool) -> Dict:
    """Open-verb fictional 2-to-4-hop chains teaching verbatim copying & unseen verb/preposition transfer."""
    hops = rng.choices([2, 3, 4], weights=[0.42, 0.43, 0.15], k=1)[0]
    n_chains = rng.choice([2, 3])
    ppl = rng.sample(TRAIN_PEOPLE, n_chains)
    types = rng.sample(_V2_TYPES, hops)
    untyped = rng.random() < 0.45

    # Mix open verbs ('paints', 'studies', 'dwells', ...) and allow different question verb 50% of time
    v_3p, v_base = rng.choice(_V3_OPEN_VERBS)
    _, q_base = rng.choice(_V3_OPEN_VERBS) if rng.random() < 0.50 else (v_3p, v_base)
    v0 = rng.choice([
        f"{{a}} {v_3p} in {{b}}.",
        "{a} has a home in {b}.",
        "{a} owns a cabin in {b}.",
        "{a} settled in {b}.",
    ])
    v_up = [rng.choice([
        f"{{a}} is a {t} in {{b}}.", f"{{a}} lies in {{b}}.", f"{{a}} is in {{b}}.",
        f"{{a}} is situated in {{b}}.", f"{{a}} sits within {{b}}.",
        f"{{a}} belongs to {{b}}.", f"{{a}} lies within {{b}}.", f"The {t} of {{a}} is in {{b}}.",
        f"{{a}} is a {t} located inside {{b}}.", f"{{a}} falls within {{b}}.",
    ]) if not untyped else rng.choice([
        "{a} lies in {b}.", "{a} is in {b}.", "{a} is situated in {b}.",
        "{a} lies within {b}.", "{a} sits within {b}.", "{a} belongs to {b}.",
    ]) for t in types]

    chains = [[ppl[c]] + [_fict_place_v2(rng) for _ in range(hops)] for c in range(n_chains)]
    drop_lvl = rng.randrange(hops) if unanswerable else None
    sents, target_sents = [], []
    for c, ch in enumerate(chains):
        for lvl in range(hops):
            s = (v0 if lvl == 0 else v_up[lvl - 1]).format(a=ch[lvl], b=ch[lvl + 1])
            if c == 0 and lvl == drop_lvl:
                continue
            sents.append(s)
            if c == 0:
                target_sents.append((lvl, s))

    if rng.random() < 0.45:
        sents.extend(_gen_v2_distractor_sents(rng, rng.randint(2, 7)))
    rng.shuffle(sents)

    t_last = types[-1]
    q = rng.choice([
        f"Which {t_last} does {ppl[0]} {q_base} in?",
        f"On which {t_last} does {ppl[0]} {q_base}?",
        f"In which {t_last} does {ppl[0]} {q_base}?",
        f"Which {t_last} contains {ppl[0]}'s home?",
    ])
    if unanswerable:
        used = [s for l, s in sorted(target_sents) if l < drop_lvl]
        tr = ("Facts used: " + (" ".join(used) if used else "none") +
              f" Missing: the context does not link {chains[0][drop_lvl]} further.")
        return {"family": "v3_chain", "context": " ".join(sents), "question": q,
                "trace": tr, "answer": "unknown", "target": f"{tr} Answer: unknown"}

    used = [s for _, s in sorted(target_sents)]
    ans = chains[0][-1]
    tr = "Facts used: " + " ".join(used)
    return {"family": "v3_chain", "context": " ".join(sents), "question": q,
            "trace": tr, "answer": ans, "target": f"{tr} Answer: {ans}"}


def gen_v3_rules(rng: random.Random, unanswerable: bool) -> Dict:
    """Fictional Aristotelian syllogisms without opposite-polarity distractor shortcut."""
    depth = rng.choice([1, 2, 3])
    neg = rng.random() < 0.5
    kinds = [_fict_word_v2(rng, rng.choice([1, 2])) for _ in range(depth + 1)]
    prop = _fict_adj_v2(rng)
    name = rng.choice(["Tibble", "Morrow", "Quince", "Bramble", "Nettle", "Sorrel", "Wren", "Pell"])

    s = [f"{name} is {article(kinds[0])} {kinds[0]}."]
    for k in range(depth):
        a, b = kinds[k], kinds[k + 1]
        s.append(rng.choice([
            f"All {plural(a)} are {plural(b)}.",
            f"Every {a} is {article(b)} {b}.",
            f"Every {a} counts as {article(b)} {b}.",
            f"Each {a} is a kind of {b}.",
            f"Anything that is {article(a)} {a} is also {article(b)} {b}.",
        ]))
    last = kinds[depth]
    if neg:
        s.append(rng.choice([
            f"No {plural(last)} are {prop}.",
            f"No {last} is {prop}.",
            f"Nothing that is {article(last)} {last} is {prop}.",
        ]))
    else:
        s.append(rng.choice([
            f"All {plural(last)} are {prop}.",
            f"Every {last} is {prop}.",
            f"Anything that is {article(last)} {last} is {prop}.",
        ]))

    # 50% independent distractor property & independent polarity (eliminates always-has-No shortcut!)
    # 50% shared property with opposite polarity (hard polarity disambiguation!)
    dk = [_fict_word_v2(rng, rng.choice([1, 2])) for _ in range(2)]
    dname = rng.choice(["Pip", "Sable", "Fig", "Dune", "Ember", "Rook"])
    if rng.random() < 0.50:
        dprop = _fict_adj_v2(rng)
        while dprop == prop:
            dprop = _fict_adj_v2(rng)
        dneg = rng.random() < 0.50
    else:
        dprop = prop
        dneg = not neg
    d_end = (
        rng.choice([f"No {plural(dk[1])} are {dprop}.", f"No {dk[1]} is {dprop}."])
        if dneg
        else rng.choice([f"All {plural(dk[1])} are {dprop}.", f"Every {dk[1]} is {dprop}."])
    )
    dist = [
        f"{dname} is {article(dk[0])} {dk[0]}.",
        rng.choice([f"All {plural(dk[0])} are {plural(dk[1])}.", f"Every {dk[0]} is {article(dk[1])} {dk[1]}."]),
        d_end,
    ]
    if rng.random() < 0.35:
        dist.extend(_gen_v2_distractor_sents(rng, rng.randint(2, 5)))

    q = f"Is {name} {prop}?"
    if unanswerable:
        drop = rng.randrange(1, depth + 1)
        s2 = [t for k, t in enumerate(s) if k != drop]
        all_s = s2 + dist
        rng.shuffle(all_s)
        tr = "Facts used: " + " ".join(s2) + f" Missing: the context does not connect {kinds[drop - 1]} to {kinds[drop]}."
        return {"family": "v3_rules", "context": " ".join(all_s), "question": q,
                "trace": tr, "answer": "unknown", "target": f"{tr} Answer: unknown"}

    all_s = s + dist
    rng.shuffle(all_s)
    ans = "no" if neg else "yes"
    tr = "Facts used: " + " ".join(s) + f" So {name} is {'not ' if neg else ''}{prop}."
    return {"family": "v3_rules", "context": " ".join(all_s), "question": q,
            "trace": tr, "answer": ans, "target": f"{tr} Answer: {ans}"}


def gen_v3_arith(rng: random.Random, unanswerable: bool) -> Dict:
    """Fictional unit conversions with diverse open verbs/prepositions & carry-safe step decomposition."""
    p1, p2 = rng.sample(TRAIN_PEOPLE, 2)
    u1 = _fict_word_v2(rng, rng.choice([1, 2]))
    u2 = _fict_word_v2(rng, rng.choice([1, 2]))
    while u2 == u1:
        u2 = _fict_word_v2(rng, 2)

    a = rng.randint(2, 9)
    k = rng.choice([rng.randint(3, 15), rng.randint(3, 15), rng.choice([10, 12, 20, 24, 30, 60, 100])])
    b = rng.randint(1, min(k - 1, 9))
    c2 = rng.randint(2, 9)
    u2_b = u2 if b == 1 else plural(u2)
    noun = rng.choice(["task", "job", "craft", "trip", "chore", "build", "plan", "quest"])

    s_act = rng.choice([
        f"{p1} used {a} {plural(u1)} and {b} {u2_b} on a {noun}.",
        f"{p1} ran for {a} {plural(u1)} and {b} {u2_b} in total on a {noun}.",
        f"{p1} stayed for {a} {plural(u1)} and {b} {u2_b} in total on a {noun}.",
        f"{p1} logged {a} {plural(u1)} and {b} {u2_b} in total on a {noun}.",
        f"{p1} gathered {a} {plural(u1)} and {b} loose {u2_b}.",
        f"{p1} packed {a} {plural(u1)} and {b} extra {u2_b} for a {noun}.",
    ])
    s_conv = rng.choice([
        f"One {u1} equals {k} {plural(u2)}.",
        f"{article(u1).capitalize()} {u1} contains {k} {plural(u2)}.",
        f"There are {k} {plural(u2)} in one {u1}.",
        f"Each {u1} is made of {k} {plural(u2)}.",
    ])
    s_dist = rng.choice([
        f"{p2} used {c2} {plural(u1)} on a separate {noun}.",
        f"{p2} put in {c2} {plural(u1)} on a different {noun}.",
    ])
    q = rng.choice([
        f"How many {plural(u2)} did {p1} use on the {noun} in total?",
        f"How many {plural(u2)} did {p1} put in on the {noun} in total?",
        f"How many {plural(u2)} does {p1} have altogether?",
        f"How many {plural(u2)} did {p1} log in total?",
    ])

    if unanswerable:
        sents = [s_act, s_dist]
        rng.shuffle(sents)
        tr = f"Facts used: {s_act} Missing: the context does not say how many {plural(u2)} make one {u1}."
        return {"family": "v3_arith", "context": " ".join(sents), "question": q,
                "trace": tr, "answer": "unknown", "target": f"{tr} Answer: unknown"}

    sents = [s_act, s_conv, s_dist]
    rng.shuffle(sents)
    prod = a * k
    ans = prod + b
    comp = f" Compute: {traingen.mul_steps(a, k)}; {prod} + {b} = {ans}."
    tr = f"Facts used: {s_act} {s_conv}{comp}"
    return {"family": "v3_arith", "context": " ".join(sents), "question": q,
            "trace": tr, "answer": str(ans), "target": f"{tr} Answer: {ans}"}


def gen_v3_math_drill(rng: random.Random) -> Dict:
    """Pure abstract digit arithmetic scratchpad (0% world knowledge!) teaching 30M story LM arithmetic."""
    a = rng.randint(2, 9)
    k = rng.choice([rng.randint(2, 9), rng.randint(3, 15), rng.choice([10, 12, 20, 24, 30, 60, 100])])
    b = rng.randint(1, 9)
    prod = a * k
    ans = prod + b
    s = f"Compute {a} x {k} + {b}."
    q = "What is the total?"
    tr = f"Facts used: {s} Compute: {traingen.mul_steps(a, k)}; {_add_steps(prod, b)}."
    return {"family": "v3_math", "context": s, "question": q,
            "trace": tr, "answer": str(ans), "target": f"{tr} Answer: {ans}"}


def gen_v3_logic_rich(rng: random.Random, unanswerable: bool) -> Dict:
    """Richer fictional ProofWriter-style logic: 10-15 sentences, depth 0-2 contradictions & relations."""
    ppl = rng.sample(TRAIN_PEOPLE, 4)
    x, y, z, w = ppl
    adjs = []
    while len(adjs) < 7:
        a = _fict_adj_v2(rng)
        if a not in adjs:
            adjs.append(a)
    a0, a1, a2, a3, d0, d1, d2 = adjs

    depth = rng.choices([0, 1, 2], weights=[0.35, 0.35, 0.30], k=1)[0]
    neg_stmt = rng.random() < 0.50
    neg_concl = rng.random() < 0.45

    sents: List[str] = []
    used: List[str] = []
    if depth == 0:
        s0 = f"{x} is {'not ' if neg_concl else ''}{a0}."
        if not unanswerable:
            sents.append(s0)
            used.append(s0)
        q_prop = a0
        miss = f"whether {x} is {a0}"
    elif depth == 1:
        if rng.random() < 0.45:
            # Single-premise rule: x is a0. All a0 people are [not] a2.
            s0 = f"{x} is {a0}."
            r1 = rng.choice([
                f"All {a0} people are {'not ' if neg_concl else ''}{a2}.",
                f"All {a0} things are {'not ' if neg_concl else ''}{a2}.",
                f"If someone is {a0} then they are {'not ' if neg_concl else ''}{a2}.",
            ])
            if unanswerable:
                sents.append(s0 if rng.random() < 0.5 else r1)
                used = list(sents)
                miss = f"whether {x} is {a2}"
            else:
                sents.extend([s0, r1])
                used.extend([s0, r1])
        else:
            s0, s1 = f"{x} is {a0}.", f"{x} is {a1}."
            r1 = rng.choice([
                f"If someone is {a0} and {a1} then they are {'not ' if neg_concl else ''}{a2}.",
                f"All {a0}, {a1} people are {'not ' if neg_concl else ''}{a2}.",
                f"If something is {a0} and {a1} then it is {'not ' if neg_concl else ''}{a2}.",
            ])
            if unanswerable:
                if rng.random() < 0.5:
                    sents.extend([s0, r1]); used.append(s0); miss = f"whether {x} is {a1}"
                else:
                    sents.extend([s0, s1]); used.extend([s0, s1]); miss = f"whether {x} is {a2}"
            else:
                sents.extend([s0, s1, r1]); used.extend([s0, s1, r1])
        q_prop = a2
    else:
        s0, s1 = f"{x} is {a0}.", f"{x} is {a1}."
        r1 = f"If someone is {a0} and {a1} then they are {a2}."
        r2 = rng.choice([
            f"All {a2} people are {'not ' if neg_concl else ''}{a3}.",
            f"All {a2} things are {'not ' if neg_concl else ''}{a3}.",
            f"If something is {a2} then it is {'not ' if neg_concl else ''}{a3}.",
        ])
        if unanswerable:
            drop = rng.randrange(3)
            if drop == 0:
                sents.extend([s0, r1, r2]); used.append(s0); miss = f"whether {x} is {a1}"
            elif drop == 1:
                sents.extend([s0, s1, r2]); used.extend([s0, s1]); miss = f"whether {x} is {a2}"
            else:
                sents.extend([s0, s1, r1]); used.extend([s0, s1, r1]); miss = f"whether {a2} implies {a3}"
        else:
            sents.extend([s0, s1, r1, r2]); used.extend([s0, s1, r1, r2])
        q_prop = a3

    # Richer distractor pool (7-10 unrelated facts & rules, closer to ProofWriter length!)
    sents.extend([
        f"{y} is {d0}.", f"{y} is {a0}.", f"{y} is {d2}.",
        f"{z} is {d1}.", f"{z} is not {d0}.", f"{w} is {d2}.",
        f"All {d0} people are {d1}.",
        f"If someone is {d0} and {d2} then they are {d1}.",
    ])
    if rng.random() < 0.5:
        sents.append(f"If someone is {d0} and {d1} then they are {'not ' if not neg_concl else ''}{q_prop}.")
    rng.shuffle(sents)

    stmt = f"{x} is {'not ' if neg_stmt else ''}{q_prop}."
    q = f'Is the statement "{stmt}" true?'

    if unanswerable:
        tr = "Facts used: " + (" ".join(used) if used else "none") + f" Missing: the context does not say {miss}."
        return {"family": "v3_logic", "context": " ".join(sents), "question": q,
                "trace": tr, "answer": "unknown", "target": f"{tr} Answer: unknown"}

    ans = "yes" if (neg_stmt == neg_concl) else "no"
    concl = f" So {x} is {'not ' if neg_concl else ''}{q_prop}."
    tr = "Facts used: " + " ".join(used) + concl
    return {"family": "v3_logic", "context": " ".join(sents), "question": q,
            "trace": tr, "answer": ans, "target": f"{tr} Answer: {ans}"}


def _add_steps_v4(prod: int, b: int) -> str:
    """Carry-safe place-value addition decomposition reducing all multi-digit sums to 0..9 + 0..9."""
    ans = prod + b
    if prod < 10 or (prod % 10 == 0 and b < 10):
        return f"{prod} + {b} = {ans}"
    if b >= 10:
        b_tens = (b // 10) * 10
        b_ones = b % 10
        mid = prod + b_tens
        if b_ones == 0:
            return f"{prod} + {b} = {ans}"
        return f"{prod} + {b} = {prod} + {b_tens} + {b_ones} = {mid} + {b_ones} = {ans}"
    ones = prod % 10
    base = prod - ones
    s1 = ones + b
    if s1 < 10:
        return f"{prod} + {b} = {base} + {ones} + {b} = {base} + {s1} = {ans}"
    c_tens = (s1 // 10) * 10
    c_ones = s1 % 10
    new_base = base + c_tens
    if c_ones == 0:
        return f"{prod} + {b} = {base} + {ones} + {b} = {base} + {s1} = {ans}"
    return f"{prod} + {b} = {base} + {ones} + {b} = {base} + {s1} = {new_base} + {c_ones} = {ans}"


def gen_v4_chain(rng: random.Random, unanswerable: bool) -> Dict:
    """V4 open-verb fictional chains with balanced 2-hop/3-hop/4-hop distribution."""
    hops = rng.choices([2, 3, 4], weights=[0.48, 0.37, 0.15], k=1)[0]
    n_chains = rng.choice([2, 3])
    ppl = rng.sample(TRAIN_PEOPLE, n_chains)
    types = rng.sample(_V2_TYPES, hops)
    untyped = rng.random() < 0.45

    v_3p, v_base = rng.choice(_V3_OPEN_VERBS)
    _, q_base = rng.choice(_V3_OPEN_VERBS) if rng.random() < 0.50 else (v_3p, v_base)
    v0 = rng.choice([
        f"{{a}} {v_3p} in {{b}}.",
        "{a} has a home in {b}.",
        "{a} owns a cabin in {b}.",
        "{a} settled in {b}.",
    ])
    v_up = [rng.choice([
        f"{{a}} is a {t} in {{b}}.", f"{{a}} lies in {{b}}.", f"{{a}} is in {{b}}.",
        f"{{a}} is situated in {{b}}.", f"{{a}} sits within {{b}}.",
        f"{{a}} belongs to {{b}}.", f"{{a}} lies within {{b}}.", f"The {t} of {{a}} is in {{b}}.",
        f"{{a}} is a {t} located inside {{b}}.", f"{{a}} falls within {{b}}.",
    ]) if not untyped else rng.choice([
        "{a} lies in {b}.", "{a} is in {b}.", "{a} is situated in {b}.",
        "{a} lies within {b}.", "{a} sits within {b}.", "{a} belongs to {b}.",
    ]) for t in types]

    chains = [[ppl[c]] + [_fict_place_v2(rng) for _ in range(hops)] for c in range(n_chains)]
    drop_lvl = rng.randrange(hops) if unanswerable else None
    sents, target_sents = [], []
    for c, ch in enumerate(chains):
        for lvl in range(hops):
            s = (v0 if lvl == 0 else v_up[lvl - 1]).format(a=ch[lvl], b=ch[lvl + 1])
            if c == 0 and lvl == drop_lvl:
                continue
            sents.append(s)
            if c == 0:
                target_sents.append((lvl, s))

    if rng.random() < 0.45:
        sents.extend(_gen_v2_distractor_sents(rng, rng.randint(2, 7)))
    rng.shuffle(sents)

    t_last = types[-1]
    q = rng.choice([
        f"Which {t_last} does {ppl[0]} {q_base} in?",
        f"On which {t_last} does {ppl[0]} {q_base}?",
        f"In which {t_last} does {ppl[0]} {q_base}?",
        f"Which {t_last} contains {ppl[0]}'s home?",
    ])
    if unanswerable:
        used = [s for l, s in sorted(target_sents) if l < drop_lvl]
        tr = ("Facts used: " + (" ".join(used) if used else "none") +
              f" Missing: the context does not link {chains[0][drop_lvl]} further.")
        return {"family": "v4_chain", "context": " ".join(sents), "question": q,
                "trace": tr, "answer": "unknown", "target": f"{tr} Answer: unknown"}

    used = [s for _, s in sorted(target_sents)]
    ans = chains[0][-1]
    tr = "Facts used: " + " ".join(used)
    return {"family": "v4_chain", "context": " ".join(sents), "question": q,
            "trace": tr, "answer": ans, "target": f"{tr} Answer: {ans}"}


def gen_v4_rules(rng: random.Random, unanswerable: bool) -> Dict:
    """V4 fictional syllogisms: reachable-only unanswerable traces (`s[:drop]`), zero false-abstention overlap."""
    depth = rng.choices([1, 2, 3], weights=[0.45, 0.35, 0.20], k=1)[0]
    neg = rng.random() < 0.50
    kinds = [_fict_word_v2(rng, rng.choice([1, 2])) for _ in range(depth + 1)]
    prop = _fict_adj_v2(rng)
    name = rng.choice(["Tibble", "Morrow", "Quince", "Bramble", "Nettle", "Sorrel", "Wren", "Pell"])

    s = [f"{name} is {article(kinds[0])} {kinds[0]}."]
    for k in range(depth):
        a, b = kinds[k], kinds[k + 1]
        s.append(rng.choice([
            f"All {plural(a)} are {plural(b)}.",
            f"Every {a} is {article(b)} {b}.",
            f"Every {a} counts as {article(b)} {b}.",
            f"Each {a} is a kind of {b}.",
            f"Anything that is {article(a)} {a} is also {article(b)} {b}.",
        ]))
    last = kinds[depth]
    if neg:
        s.append(rng.choice([
            f"No {plural(last)} are {prop}.",
            f"No {last} is {prop}.",
            f"Nothing that is {article(last)} {last} is {prop}.",
        ]))
    else:
        s.append(rng.choice([
            f"All {plural(last)} are {prop}.",
            f"Every {last} is {prop}.",
            f"Anything that is {article(last)} {last} is {prop}.",
        ]))

    dk = [_fict_word_v2(rng, rng.choice([1, 2])) for _ in range(2)]
    dname = rng.choice(["Pip", "Sable", "Fig", "Dune", "Ember", "Rook"])
    if rng.random() < 0.50:
        dprop = _fict_adj_v2(rng)
        while dprop == prop:
            dprop = _fict_adj_v2(rng)
        dneg = rng.random() < 0.50
    else:
        dprop = prop
        dneg = not neg
    d_end = (
        rng.choice([f"No {plural(dk[1])} are {dprop}.", f"No {dk[1]} is {dprop}."])
        if dneg
        else rng.choice([f"All {plural(dk[1])} are {dprop}.", f"Every {dk[1]} is {dprop}."])
    )
    dist = [
        f"{dname} is {article(dk[0])} {dk[0]}.",
        rng.choice([f"All {plural(dk[0])} are {plural(dk[1])}.", f"Every {dk[0]} is {article(dk[1])} {dk[1]}."]),
        d_end,
    ]
    if rng.random() < 0.35:
        dist.extend(_gen_v2_distractor_sents(rng, rng.randint(2, 5)))

    q = f"Is {name} {prop}?"
    if unanswerable:
        drop = rng.randrange(1, len(s))
        ctx_s = [t for k, t in enumerate(s) if k != drop] + dist
        rng.shuffle(ctx_s)
        # Strictly quote ONLY reachable facts before the missing link (never trailing disconnected sentences!)
        reach = s[:drop]
        tr = ("Facts used: " + (" ".join(reach) if reach else "none") +
              f" Missing: the context does not link {kinds[drop - 1]} to {prop}.")
        return {"family": "v4_rules", "context": " ".join(ctx_s), "question": q,
                "trace": tr, "answer": "unknown", "target": f"{tr} Answer: unknown"}

    all_s = s + dist
    rng.shuffle(all_s)
    ans = "no" if neg else "yes"
    tr = "Facts used: " + " ".join(s) + f" So {name} is {'not ' if neg else ''}{prop}."
    return {"family": "v4_rules", "context": " ".join(all_s), "question": q,
            "trace": tr, "answer": ans, "target": f"{tr} Answer: {ans}"}


def gen_v4_arith(rng: random.Random, unanswerable: bool) -> Dict:
    """V4 fictional unit conversions with guaranteed step-by-step mul AND place-value addition decomposition."""
    traingen.ARITH_STEPS = True
    p1, p2 = rng.sample(TRAIN_PEOPLE, 2)
    u1 = _fict_word_v2(rng, rng.choice([1, 2]))
    u2 = _fict_word_v2(rng, rng.choice([1, 2]))
    while u2 == u1:
        u2 = _fict_word_v2(rng, 2)

    a = rng.randint(2, 9)
    k = rng.choice([rng.randint(3, 15), rng.randint(3, 15), rng.choice([10, 12, 20, 24, 30, 60, 100])])
    b = rng.randint(1, min(k - 1, 15))
    c2 = rng.randint(2, 9)
    u2_b = u2 if b == 1 else plural(u2)
    noun = rng.choice(["task", "job", "craft", "trip", "chore", "build", "plan", "quest"])

    s_act = rng.choice([
        f"{p1} used {a} {plural(u1)} and {b} {u2_b} on a {noun}.",
        f"{p1} ran for {a} {plural(u1)} and {b} {u2_b} in total on a {noun}.",
        f"{p1} stayed for {a} {plural(u1)} and {b} {u2_b} in total on a {noun}.",
        f"{p1} logged {a} {plural(u1)} and {b} {u2_b} in total on a {noun}.",
        f"{p1} gathered {a} {plural(u1)} and {b} loose {u2_b}.",
        f"{p1} packed {a} {plural(u1)} and {b} extra {u2_b} for a {noun}.",
    ])
    s_conv = rng.choice([
        f"One {u1} equals {k} {plural(u2)}.",
        f"{article(u1).capitalize()} {u1} contains {k} {plural(u2)}.",
        f"There are {k} {plural(u2)} in one {u1}.",
        f"Each {u1} is made of {k} {plural(u2)}.",
    ])
    s_dist = rng.choice([
        f"{p2} used {c2} {plural(u1)} on a separate {noun}.",
        f"{p2} put in {c2} {plural(u1)} on a different {noun}.",
    ])
    q = rng.choice([
        f"How many {plural(u2)} did {p1} use on the {noun} in total?",
        f"How many {plural(u2)} did {p1} put in on the {noun} in total?",
        f"How many {plural(u2)} does {p1} have altogether?",
        f"How many {plural(u2)} did {p1} log in total?",
    ])

    if unanswerable:
        sents = [s_act, s_dist]
        rng.shuffle(sents)
        tr = f"Facts used: {s_act} Missing: the context does not say how many {plural(u2)} make one {u1}."
        return {"family": "v4_arith", "context": " ".join(sents), "question": q,
                "trace": tr, "answer": "unknown", "target": f"{tr} Answer: unknown"}

    sents = [s_act, s_conv, s_dist]
    rng.shuffle(sents)
    prod = a * k
    ans = prod + b
    comp = f" Compute: {traingen.mul_steps(a, k)}; {_add_steps_v4(prod, b)}."
    tr = f"Facts used: {s_act} {s_conv}{comp}"
    return {"family": "v4_arith", "context": " ".join(sents), "question": q,
            "trace": tr, "answer": str(ans), "target": f"{tr} Answer: {ans}"}


def gen_v4_math_drill(rng: random.Random) -> Dict:
    """Pure abstract digit scratchpad with guaranteed step-by-step mul AND place-value addition."""
    traingen.ARITH_STEPS = True
    a = rng.randint(2, 9)
    k = rng.choice([rng.randint(2, 9), rng.randint(3, 15), rng.choice([10, 12, 20, 24, 30, 60, 100])])
    b = rng.randint(1, min(k - 1, 15) if k > 2 else 9)
    prod = a * k
    ans = prod + b
    s = f"Compute {a} x {k} + {b}."
    q = "What is the total?"
    tr = f"Facts used: {s} Compute: {traingen.mul_steps(a, k)}; {_add_steps_v4(prod, b)}."
    return {"family": "v4_math", "context": s, "question": q,
            "trace": tr, "answer": str(ans), "target": f"{tr} Answer: {ans}"}


_V4_TRANS_VERBS = [
    ("greets", "greet"), ("helps", "help"), ("follows", "follow"), ("calls", "call"),
    ("watches", "watch"), ("guides", "guide"), ("carries", "carry"), ("finds", "find"),
    ("guards", "guard"), ("warns", "warn"), ("tracks", "track"), ("joins", "join"),
]


def gen_v4_logic_rich(rng: random.Random, unanswerable: bool) -> Dict:
    """V4 fictional logic: mixes unary properties (60%) AND binary transitive verbs (40%) with 0% ProofWriter vocab."""
    if rng.random() < 0.60:
        return gen_v3_logic_rich(rng, unanswerable)

    ppl = rng.sample(TRAIN_PEOPLE, 4)
    x, y, z, w = ppl
    v1_3p, v1_b = rng.choice(_V4_TRANS_VERBS)
    v2_3p, v2_b = rng.choice([v for v in _V4_TRANS_VERBS if v[0] != v1_3p])
    adjs = []
    while len(adjs) < 5:
        a = _fict_adj_v2(rng)
        if a not in adjs:
            adjs.append(a)
    a0, a1, a2, d0, d1 = adjs

    depth = rng.choices([0, 1, 2], weights=[0.40, 0.35, 0.25], k=1)[0]
    neg_stmt = rng.random() < 0.50
    neg_concl = rng.random() < 0.45
    sents: List[str] = []
    used: List[str] = []

    if depth == 0:
        # Direct binary transitive fact: X greets Y / X does not greet Y
        s0 = f"{x} does not {v1_b} {y}." if neg_concl else f"{x} {v1_3p} {y}."
        if not unanswerable:
            sents.append(s0)
            used.append(s0)
        stmt = f"{x} does not {v1_b} {y}." if neg_stmt else f"{x} {v1_3p} {y}."
        concl_txt = f" So {x} {'does not ' + v1_b if neg_concl else v1_3p} {y}."
        miss = f"whether {x} {v1_3p} {y}"
    elif depth == 1:
        # Binary-to-unary or unary-to-binary 1-hop rule
        if rng.random() < 0.50:
            s0 = f"{x} {v1_3p} {y}."
            r1 = f"If someone {v1_3p} {y} then they are {'not ' if neg_concl else ''}{a0}."
            if unanswerable:
                sents.append(s0 if rng.random() < 0.5 else r1)
                used = list(sents)
                miss = f"whether {x} is {a0}"
            else:
                sents.extend([s0, r1])
                used.extend([s0, r1])
            stmt = f"{x} is {'not ' if neg_stmt else ''}{a0}."
            concl_txt = f" So {x} is {'not ' if neg_concl else ''}{a0}."
        else:
            s0 = f"{x} is {a0}."
            r1 = (f"If someone is {a0} then they do not {v1_b} {y}."
                  if neg_concl else f"If someone is {a0} then they {v1_3p} {y}.")
            if unanswerable:
                sents.append(s0 if rng.random() < 0.5 else r1)
                used = list(sents)
                miss = f"whether {x} {v1_3p} {y}"
            else:
                sents.extend([s0, r1])
                used.extend([s0, r1])
            stmt = f"{x} does not {v1_b} {y}." if neg_stmt else f"{x} {v1_3p} {y}."
            concl_txt = f" So {x} {'does not ' + v1_b if neg_concl else v1_3p} {y}."
    else:
        s0 = f"{x} {v1_3p} {y}."
        r1 = f"If someone {v1_3p} {y} then they are {a0}."
        r2 = f"If someone is {a0} then they are {'not ' if neg_concl else ''}{a1}."
        if unanswerable:
            drop = rng.randrange(3)
            if drop == 0:
                sents.extend([r1, r2]); miss = f"whether {x} {v1_3p} {y}"
            elif drop == 1:
                sents.extend([s0, r2]); used.append(s0); miss = f"whether {x} is {a0}"
            else:
                sents.extend([s0, r1]); used.extend([s0, r1]); miss = f"whether {a0} implies {a1}"
        else:
            sents.extend([s0, r1, r2])
            used.extend([s0, r1, r2])
        stmt = f"{x} is {'not ' if neg_stmt else ''}{a1}."
        concl_txt = f" So {x} is {'not ' if neg_concl else ''}{a1}."

    # Rich relational distractors
    sents.extend([
        f"{y} {v2_3p} {z}.", f"{z} does not {v2_b} {w}.", f"{w} {v1_3p} {z}.",
        f"{y} is {d0}.", f"{z} is {d1}.", f"{w} is not {d0}.",
        f"If someone {v2_3p} {z} then they are {d1}.",
        f"All {d0} people are {d1}.",
    ])
    rng.shuffle(sents)
    q = f'Is the statement "{stmt}" true?'

    if unanswerable:
        tr = "Facts used: " + (" ".join(used) if used else "none") + f" Missing: the context does not say {miss}."
        return {"family": "v4_logic_rel", "context": " ".join(sents), "question": q,
                "trace": tr, "answer": "unknown", "target": f"{tr} Answer: unknown"}

    ans = "yes" if (neg_stmt == neg_concl) else "no"
    tr = "Facts used: " + " ".join(used) + concl_txt
    return {"family": "v4_logic_rel", "context": " ".join(sents), "question": q,
            "trace": tr, "answer": ans, "target": f"{tr} Answer: {ans}"}


def gen_v5_logic(rng: random.Random, unanswerable: bool) -> Dict:
    """V5 purely fictional deduction (0% ProofWriter vocab): bare + 'The <fict>' subjects, short & long theories, bare plural rules, unary + binary verbs."""
    use_the = rng.random() < 0.50
    if use_the:
        nouns = []
        while len(nouns) < 4:
            w = _fict_word_v2(rng, rng.choice([1, 2]))
            if w not in nouns:
                nouns.append(w)
        x, y, z, w = [f"the {n}" for n in nouns]
        cap = lambda s: s[0].upper() + s[1:]
    else:
        x, y, z, w = rng.sample(TRAIN_PEOPLE, 4)
        cap = lambda s: s

    adjs = []
    while len(adjs) < 6:
        a = _fict_adj_v2(rng)
        if a not in adjs:
            adjs.append(a)
    a0, a1, a2, a3, d0, d1 = adjs

    binary = rng.random() < 0.35
    depth = rng.choices([0, 1, 2], weights=[0.40, 0.35, 0.25], k=1)[0]
    neg_stmt = rng.random() < 0.50
    neg_concl = rng.random() < 0.45
    sents: List[str] = []
    used: List[str] = []

    if binary:
        v1_3p, v1_b = rng.choice(_V4_TRANS_VERBS)
        v2_3p, v2_b = rng.choice([v for v in _V4_TRANS_VERBS if v[0] != v1_3p])
        if depth == 0:
            s0 = f"{cap(x)} does not {v1_b} {y}." if neg_concl else f"{cap(x)} {v1_3p} {y}."
            if not unanswerable:
                sents.append(s0); used.append(s0)
            stmt = f"{cap(x)} does not {v1_b} {y}." if neg_stmt else f"{cap(x)} {v1_3p} {y}."
            concl_txt = f" So {x} {'does not ' + v1_b if neg_concl else v1_3p} {y}."
            miss = f"whether {x} {v1_3p} {y}"
        elif depth == 1:
            if rng.random() < 0.50:
                s0 = f"{cap(x)} {v1_3p} {y}."
                r1 = f"If someone {v1_3p} {y} then they are {'not ' if neg_concl else ''}{a0}."
                if unanswerable:
                    sents.append(s0 if rng.random() < 0.5 else r1); used = list(sents); miss = f"whether {x} is {a0}"
                else:
                    sents.extend([s0, r1]); used.extend([s0, r1])
                stmt = f"{cap(x)} is {'not ' if neg_stmt else ''}{a0}."
                concl_txt = f" So {x} is {'not ' if neg_concl else ''}{a0}."
            else:
                s0 = f"{cap(x)} is {a0}."
                r1 = (f"If someone is {a0} then they do not {v1_b} {y}."
                      if neg_concl else f"If someone is {a0} then they {v1_3p} {y}.")
                if unanswerable:
                    sents.append(s0 if rng.random() < 0.5 else r1); used = list(sents); miss = f"whether {x} {v1_3p} {y}"
                else:
                    sents.extend([s0, r1]); used.extend([s0, r1])
                stmt = f"{cap(x)} does not {v1_b} {y}." if neg_stmt else f"{cap(x)} {v1_3p} {y}."
                concl_txt = f" So {x} {'does not ' + v1_b if neg_concl else v1_3p} {y}."
        else:
            s0 = f"{cap(x)} {v1_3p} {y}."
            r1 = f"If someone {v1_3p} {y} then they are {a0}."
            r2 = f"If someone is {a0} then they are {'not ' if neg_concl else ''}{a1}."
            if unanswerable:
                drop = rng.randrange(3)
                if drop == 0:
                    sents.extend([r1, r2]); miss = f"whether {x} {v1_3p} {y}"
                elif drop == 1:
                    sents.extend([s0, r2]); used.append(s0); miss = f"whether {x} is {a0}"
                else:
                    sents.extend([s0, r1]); used.extend([s0, r1]); miss = f"whether {a0} implies {a1}"
            else:
                sents.extend([s0, r1, r2]); used.extend([s0, r1, r2])
            stmt = f"{cap(x)} is {'not ' if neg_stmt else ''}{a1}."
            concl_txt = f" So {x} is {'not ' if neg_concl else ''}{a1}."
        cand_dist = [
            f"{cap(y)} {v2_3p} {z}.", f"{cap(z)} does not {v2_b} {w}.", f"{cap(w)} {v1_3p} {z}.",
            f"{cap(y)} is {d0}.", f"{cap(z)} is {d1}.", f"{cap(w)} is not {d0}.",
            f"If someone {v2_3p} {z} then they are {d1}.", f"{d0.capitalize()} things are {d1}.",
        ]
    else:
        def _rule1(src, dst, is_neg):
            neg_s = "not " if is_neg else ""
            return rng.choice([
                f"All {src} people are {neg_s}{dst}.",
                f"All {src} things are {neg_s}{dst}.",
                f"{src.capitalize()} people are {neg_s}{dst}.",
                f"{src.capitalize()} things are {neg_s}{dst}.",
                f"If someone is {src} then they are {neg_s}{dst}.",
                f"If something is {src} then it is {neg_s}{dst}.",
            ])

        def _rule2(s_a, s_b, dst, is_neg):
            neg_s = "not " if is_neg else ""
            return rng.choice([
                f"If someone is {s_a} and {s_b} then they are {neg_s}{dst}.",
                f"If something is {s_a} and {s_b} then it is {neg_s}{dst}.",
                f"All {s_a}, {s_b} people are {neg_s}{dst}.",
                f"{s_a.capitalize()}, {s_b} things are {neg_s}{dst}.",
                f"If {x} is {s_a} and {x} is {s_b} then {x} is {neg_s}{dst}.",
            ])

        if depth == 0:
            s0 = f"{cap(x)} is {'not ' if neg_concl else ''}{a0}."
            if not unanswerable:
                sents.append(s0); used.append(s0)
            q_prop = a0
            miss = f"whether {x} is {a0}"
        elif depth == 1:
            if rng.random() < 0.50:
                s0 = f"{cap(x)} is {a0}."
                r1 = _rule1(a0, a2, neg_concl)
                if unanswerable:
                    sents.append(s0 if rng.random() < 0.5 else r1); used = list(sents); miss = f"whether {x} is {a2}"
                else:
                    sents.extend([s0, r1]); used.extend([s0, r1])
            else:
                s0, s1 = f"{cap(x)} is {a0}.", f"{cap(x)} is {a1}."
                r1 = _rule2(a0, a1, a2, neg_concl)
                if unanswerable:
                    if rng.random() < 0.5:
                        sents.extend([s0, r1]); used.append(s0); miss = f"whether {x} is {a1}"
                    else:
                        sents.extend([s0, s1]); used.extend([s0, s1]); miss = f"whether {x} is {a2}"
                else:
                    sents.extend([s0, s1, r1]); used.extend([s0, s1, r1])
            q_prop = a2
        else:
            s0, s1 = f"{cap(x)} is {a0}.", f"{cap(x)} is {a1}."
            r1 = _rule2(a0, a1, a2, False)
            r2 = _rule1(a2, a3, neg_concl)
            if unanswerable:
                drop = rng.randrange(3)
                if drop == 0:
                    sents.extend([s0, r1, r2]); used.append(s0); miss = f"whether {x} is {a1}"
                elif drop == 1:
                    sents.extend([s0, s1, r2]); used.extend([s0, s1]); miss = f"whether {x} is {a2}"
                else:
                    sents.extend([s0, s1, r1]); used.extend([s0, s1, r1]); miss = f"whether {a2} implies {a3}"
            else:
                sents.extend([s0, s1, r1, r2]); used.extend([s0, s1, r1, r2])
            q_prop = a3
        stmt = f"{cap(x)} is {'not ' if neg_stmt else ''}{q_prop}."
        concl_txt = f" So {x} is {'not ' if neg_concl else ''}{q_prop}."
        cand_dist = [
            f"{cap(y)} is {d0}.", f"{cap(y)} is {a0}.", f"{cap(z)} is {d1}.",
            f"{cap(z)} is not {d0}.", f"{cap(w)} is {d0}.",
            f"{d0.capitalize()} things are {d1}.", f"All {d0} people are {d1}.",
            f"If someone is {d0} and {d1} then they are {'not ' if not neg_concl else ''}{q_prop}.",
        ]

    # Variable theory length: 40% short (1-3 distractors), 60% long (5-8 distractors)
    n_dist = rng.randint(1, 3) if rng.random() < 0.40 else rng.randint(5, len(cand_dist))
    sents.extend(rng.sample(cand_dist, n_dist))
    rng.shuffle(sents)
    q = f'Is the statement "{stmt}" true?'

    if unanswerable:
        tr = "Facts used: " + (" ".join(used) if used else "none") + f" Missing: the context does not say {miss}."
        return {"family": "v5_logic", "context": " ".join(sents), "question": q,
                "trace": tr, "answer": "unknown", "target": f"{tr} Answer: unknown"}

    ans = "yes" if (neg_stmt == neg_concl) else "no"
    tr = "Facts used: " + " ".join(used) + concl_txt
    return {"family": "v5_logic", "context": " ".join(sents), "question": q,
            "trace": tr, "answer": ans, "target": f"{tr} Answer: {ans}"}


def gen_v6_arith(rng: random.Random, unanswerable: bool) -> Dict:
    """V6 fictional unit conversions: adds 'One X is R Y.' phrasing (0% real units)."""
    traingen.ARITH_STEPS = True
    p1, p2 = rng.sample(TRAIN_PEOPLE, 2)
    u1 = _fict_word_v2(rng, rng.choice([1, 2]))
    u2 = _fict_word_v2(rng, rng.choice([1, 2]))
    while u2 == u1:
        u2 = _fict_word_v2(rng, 2)

    a = rng.randint(2, 9)
    k = rng.choice([rng.randint(3, 15), rng.randint(3, 15), rng.choice([10, 12, 20, 24, 30, 60, 100])])
    b = rng.randint(1, min(k - 1, 15))
    c2 = rng.randint(2, 9)
    u2_b = u2 if b == 1 else plural(u2)
    noun = rng.choice(["task", "job", "craft", "trip", "chore", "build", "plan", "quest"])

    s_act = rng.choice([
        f"{p1} used {a} {plural(u1)} and {b} {u2_b} on a {noun}.",
        f"{p1} ran for {a} {plural(u1)} and {b} {u2_b} in total on a {noun}.",
        f"{p1} stayed for {a} {plural(u1)} and {b} {u2_b} in total on a {noun}.",
        f"{p1} logged {a} {plural(u1)} and {b} {u2_b} in total on a {noun}.",
        f"{p1} gathered {a} {plural(u1)} and {b} loose {u2_b}.",
        f"{p1} packed {a} {plural(u1)} and {b} extra {u2_b} for a {noun}.",
    ])
    s_conv = rng.choice([
        f"One {u1} is {k} {plural(u2)}.",
        f"One {u1} is {k} {plural(u2)}.",
        f"One {u1} equals {k} {plural(u2)}.",
        f"{article(u1).capitalize()} {u1} contains {k} {plural(u2)}.",
        f"There are {k} {plural(u2)} in one {u1}.",
        f"Each {u1} is made of {k} {plural(u2)}.",
    ])
    s_dist = rng.choice([
        f"{p2} used {c2} {plural(u1)} on a separate {noun}.",
        f"{p2} put in {c2} {plural(u1)} on a different {noun}.",
    ])
    q = rng.choice([
        f"How many {plural(u2)} did {p1} use on the {noun} in total?",
        f"How many {plural(u2)} did {p1} put in on the {noun} in total?",
        f"How many {plural(u2)} does {p1} have altogether?",
        f"How many {plural(u2)} did {p1} log in total?",
    ])

    if unanswerable:
        sents = [s_act, s_dist]
        rng.shuffle(sents)
        tr = f"Facts used: {s_act} Missing: the context does not say how many {plural(u2)} make one {u1}."
        return {"family": "v6_arith", "context": " ".join(sents), "question": q,
                "trace": tr, "answer": "unknown", "target": f"{tr} Answer: unknown"}

    sents = [s_act, s_conv, s_dist]
    rng.shuffle(sents)
    prod = a * k
    ans = prod + b
    comp = f" Compute: {traingen.mul_steps(a, k)}; {_add_steps_v4(prod, b)}."
    tr = f"Facts used: {s_act} {s_conv}{comp}"
    return {"family": "v6_arith", "context": " ".join(sents), "question": q,
            "trace": tr, "answer": str(ans), "target": f"{tr} Answer: {ans}"}


def gen_v6_math_drill(rng: random.Random) -> Dict:
    """50% full a*k+b scratchpad + 50% dense 4-equation carry-addition & mul table micro-drill."""
    traingen.ARITH_STEPS = True
    if rng.random() < 0.50:
        return gen_v4_math_drill(rng)

    # Dense 4-equation drill covering single-digit sums, 2/3-digit carry sums, and products!
    eq_prompts, eq_steps = [], []
    last_ans = 0
    for idx in range(4):
        kind = idx % 4
        if kind == 0:
            # 2- or 3-digit + 1..15 carry-focused sum
            a_m = rng.randint(2, 9)
            k_m = rng.choice([rng.randint(3, 15), 10, 12, 20, 24, 30, 60, 100])
            prod = a_m * k_m
            b_m = rng.randint(1, min(k_m - 1, 15))
            eq_prompts.append(f"{prod} + {b_m}")
            eq_steps.append(_add_steps_v4(prod, b_m))
            last_ans = prod + b_m
        elif kind == 1:
            # Pure single-digit addition table (1..9 + 1..9)
            d1, d2 = rng.randint(1, 9), rng.randint(1, 9)
            eq_prompts.append(f"{d1} + {d2}")
            eq_steps.append(f"{d1} + {d2} = {d1 + d2}")
            last_ans = d1 + d2
        elif kind == 2:
            # Multiplication table & tens decomposition
            a_m = rng.randint(2, 9)
            k_m = rng.choice([rng.randint(2, 15), 12, 20, 24, 30, 60, 100])
            eq_prompts.append(f"{a_m} x {k_m}")
            eq_steps.append(traingen.mul_steps(a_m, k_m))
            last_ans = a_m * k_m
        else:
            # Carry boundary (tens + single-digit + single-digit -> exact carry)
            tens = rng.randint(1, 19) * 10
            d1 = rng.randint(2, 9)
            d2 = rng.randint(1, 9)
            p_val = tens + d1
            eq_prompts.append(f"{p_val} + {d2}")
            eq_steps.append(_add_steps_v4(p_val, d2))
            last_ans = p_val + d2
    s = "Compute: " + "; ".join(eq_prompts) + "."
    q = "What is the last result?"
    tr = "Facts used: " + s + " Compute: " + "; ".join(eq_steps) + "."
    return {"family": "v6_math", "context": s, "question": q,
            "trace": tr, "answer": str(last_ans), "target": f"{tr} Answer: {last_ans}"}


def gen_v6_lookup_paraphrase(rng: random.Random, unanswerable: bool) -> Dict:
    """Diverse fictional 1-hop lookup paraphrases including passive 'is located/found/placed in' (0% benchmark vocab)."""
    rel = rng.choice(_V2_RELS)
    t0 = rng.choice(_V2_TYPES)
    n_pairs = rng.randint(3, 5)
    ents = [_fict_place_v2(rng) for _ in range(n_pairs)]
    vals = [_fict_place_v2(rng) for _ in range(n_pairs)]
    tpl = rng.choice([
        f"The {rel} of {{e}} is {{v}}.",
        f"{{v}} is the {rel} {t0} of {{e}}.",
        f"The {rel} {t0} of {{e}} is {{v}}.",
        f"The {rel} of {{e}} is located in {{v}}.",
        f"The {rel} of {{e}} is found in {{v}}.",
        f"The main {rel} of {{e}} is situated in {{v}}.",
        f"The central {rel} of {{e}} sits in {{v}}.",
        f"{{v}} serves as the {rel} of {{e}}.",
    ])
    sents = [tpl.format(e=e, v=v) for e, v in zip(ents, vals)]
    q = rng.choice([
        f"Which {t0} is the {rel} of {ents[0]}?",
        f"What is the {rel} of {ents[0]}?",
    ])
    if unanswerable:
        kept = sents[1:]
        if rng.random() < 0.35:
            kept.extend(_gen_v2_distractor_sents(rng, rng.randint(2, 6)))
        rng.shuffle(kept)
        tr = f"Facts used: none Missing: the context does not mention the {rel} of {ents[0]}."
        return {"family": "v6_lookup", "context": " ".join(kept), "question": q,
                "trace": tr, "answer": "unknown", "target": f"{tr} Answer: unknown"}
    target_s = sents[0]
    if rng.random() < 0.35:
        sents.extend(_gen_v2_distractor_sents(rng, rng.randint(2, 6)))
    rng.shuffle(sents)
    tr = f"Facts used: {target_s}"
    return {"family": "v6_lookup", "context": " ".join(sents), "question": q,
            "trace": tr, "answer": vals[0], "target": f"{tr} Answer: {vals[0]}"}


def gen_v6_logic(rng: random.Random, unanswerable: bool) -> Dict:
    """V6 fictional open-world deduction (0% ProofWriter vocab): adds dead-end reachable-chain & denying-the-antecedent hard negatives + depth 3."""
    if not unanswerable or rng.random() < 0.25:
        return gen_v5_logic(rng, unanswerable)

    # Hard-negative open-world unanswerables (75% of unanswerable logic):
    # Mode A (50/75): x HAS a complete 1- or 2-hop chain ending at d0 != q_prop, while q_prop appears in an unsatisfied rule or on y!
    # Mode B (25/75): Denying the antecedent: x is not a0; if someone is a0 then they are q_prop -> unknown!
    use_the = rng.random() < 0.50
    if use_the:
        nouns = []
        while len(nouns) < 4:
            w = _fict_word_v2(rng, rng.choice([1, 2]))
            if w not in nouns:
                nouns.append(w)
        x, y, z, w = [f"the {n}" for n in nouns]
        cap = lambda s: s[0].upper() + s[1:]
    else:
        x, y, z, w = rng.sample(TRAIN_PEOPLE, 4)
        cap = lambda s: s

    adjs = []
    while len(adjs) < 7:
        a = _fict_adj_v2(rng)
        if a not in adjs:
            adjs.append(a)
    a0, a1, a2, d0, d1, d2, q_prop = adjs
    neg_stmt = rng.random() < 0.50

    def _r1(src, dst):
        return rng.choice([
            f"All {src} people are {dst}.",
            f"All {src} things are {dst}.",
            f"{src.capitalize()} things are {dst}.",
            f"If someone is {src} then they are {dst}.",
            f"If something is {src} then it is {dst}.",
        ])

    def _r2(s_a, s_b, dst):
        return rng.choice([
            f"If someone is {s_a} and {s_b} then they are {dst}.",
            f"All {s_a}, {s_b} people are {dst}.",
            f"{s_a.capitalize()}, {s_b} things are {dst}.",
        ])

    if rng.random() < 0.67:
        # Mode A: Dead-end reachable chain (derives a2 or d0, NEVER reaches q_prop!)
        if rng.random() < 0.50:
            used = [f"{cap(x)} is {a0}.", _r1(a0, a2), _r1(a2, d0)]
            end_p = d0
        else:
            used = [f"{cap(x)} is {a0}.", f"{cap(x)} is {a1}.", _r2(a0, a1, a2)]
            end_p = a2
        # Distractors mention q_prop under an unsatisfied antecedent d1 or on another entity y!
        cand_dist = [
            f"{cap(y)} is {d1}.",
            f"{cap(y)} is {q_prop}.",
            _r1(d1, q_prop),
            _r2(d1, d2, q_prop),
            f"{cap(z)} is {d2}.",
            f"{cap(z)} is not {a0}.",
            f"{cap(w)} is {a1}.",
            _r1(d2, d1),
        ]
        n_dist = rng.randint(2, 3) if rng.random() < 0.40 else rng.randint(5, len(cand_dist))
        sents = list(used) + rng.sample(cand_dist, n_dist)
        rng.shuffle(sents)
        miss = f"whether {end_p} implies {q_prop}"
    else:
        # Mode B: Denying the antecedent (x is not a0; all a0 are q_prop -> UNKNOWN!)
        used = [f"{cap(x)} is not {a0}."]
        cand_dist = [
            _r1(a0, q_prop),
            f"{cap(y)} is {a0}.",
            f"{cap(z)} is {d0}.",
            _r1(d0, d1),
            f"{cap(w)} is {d1}.",
            _r2(a0, d0, q_prop),
        ]
        n_dist = rng.randint(2, len(cand_dist))
        sents = list(used) + [cand_dist[0]] + rng.sample(cand_dist[1:], max(1, n_dist - 1))
        rng.shuffle(sents)
        miss = f"whether {x} is {q_prop}"

    stmt = f"{cap(x)} is {'not ' if neg_stmt else ''}{q_prop}."
    q = f'Is the statement "{stmt}" true?'
    tr = "Facts used: " + " ".join(used) + f" Missing: the context does not say {miss}."
    return {"family": "v6_logic", "context": " ".join(sents), "question": q,
            "trace": tr, "answer": "unknown", "target": f"{tr} Answer: unknown"}


def sample_episode(rng: random.Random, track: str, p_unans: float, p_closed: float) -> Dict:
    if track == "v1":
        return traingen.sample(rng, p_unans=p_unans, p_closed=p_closed)

    if track == "v6":
        r = rng.random()
        if r < p_closed:
            return gen_v2_closed_fictional(rng)
        r2 = rng.random()
        unans = rng.random() < p_unans
        if r2 < 0.14:
            return gen_v4_chain(rng, unans)
        if r2 < 0.31:
            return gen_v4_rules(rng, unans)
        if r2 < 0.48:
            return gen_v6_arith(rng, unans)
        if r2 < 0.64:
            return gen_v6_math_drill(rng)
        if r2 < 0.78:
            return gen_v6_lookup_paraphrase(rng, unans)
        return gen_v6_logic(rng, unans)

    if track == "v5":
        r = rng.random()
        if r < p_closed:
            return gen_v2_closed_fictional(rng)
        r2 = rng.random()
        unans = rng.random() < p_unans
        if r2 < 0.18:
            return gen_v4_chain(rng, unans)
        if r2 < 0.38:
            return gen_v4_rules(rng, unans)
        if r2 < 0.56:
            return gen_v4_arith(rng, unans)
        if r2 < 0.70:
            return gen_v4_math_drill(rng)
        if r2 < 0.78:
            return gen_v2_lookup_paraphrase(rng, unans)
        return gen_v5_logic(rng, unans)

    if track == "v4":
        r = rng.random()
        if r < p_closed:
            return gen_v2_closed_fictional(rng)
        r2 = rng.random()
        unans = rng.random() < p_unans
        if r2 < 0.21:
            return gen_v4_chain(rng, unans)
        if r2 < 0.40:
            return gen_v4_rules(rng, unans)
        if r2 < 0.59:
            return gen_v4_arith(rng, unans)
        if r2 < 0.74:
            return gen_v4_math_drill(rng)
        if r2 < 0.85:
            return gen_v2_lookup_paraphrase(rng, unans)
        return gen_v4_logic_rich(rng, unans)

    if track == "v3":
        r = rng.random()
        if r < p_closed:
            return gen_v2_closed_fictional(rng)
        r2 = rng.random()
        unans = rng.random() < p_unans
        if r2 < 0.22:
            return gen_v3_chain(rng, unans)
        if r2 < 0.40:
            return gen_v3_rules(rng, unans)
        if r2 < 0.61:
            return gen_v3_arith(rng, unans)
        if r2 < 0.76:
            return gen_v3_math_drill(rng)
        if r2 < 0.87:
            return gen_v2_lookup_paraphrase(rng, unans)
        return gen_v3_logic_rich(rng, unans)

    r = rng.random()
    if r < p_closed:
        return gen_v2_closed_fictional(rng)
    r2 = rng.random()
    unans = rng.random() < p_unans
    if r2 < 0.22:
        return gen_v2_chain(rng, unans)
    if r2 < 0.42:
        return gen_v2_rules(rng, unans)
    if r2 < 0.66:
        return gen_v2_arith(rng, unans)
    if r2 < 0.82:
        return gen_v2_lookup_paraphrase(rng, unans)
    return gen_v2_logic_conj(rng, unans)


def build_or_load_pool(
    pool_path: str,
    pool_size: int,
    track: str,
    seed: int,
    p_unans: float,
    p_closed: float,
    router,
    prefix_enc,
    tok_r,
    device: torch.device,
) -> List[Dict]:
    if os.path.exists(pool_path):
        print(f"[Pool] Loading cached router-bound pool from {pool_path}", flush=True)
        return torch.load(pool_path, map_location="cpu", weights_only=False)

    t0 = time.time()
    print(f"[Pool] Generating & router-binding {pool_size} fictional episodes (track={track}, seed={seed})...", flush=True)
    rng = random.Random(f"pool-{track}-{seed}")
    pool: List[Dict] = []
    for idx in range(pool_size):
        ex = sample_episode(rng, track, p_unans, p_closed)
        ctx = "" if ex["context"] == "(no context)" else ex["context"]
        sp_c, sp_q = router.predict_episode_spans(ctx, ex["question"], tok_r, prefix_enc, device)
        pool.append({
            "family": ex["family"],
            "context": ex["context"],
            "question": ex["question"],
            "target": ex["target"],
            "answer": ex["answer"],
            "spans_ctx": sp_c,
            "spans_q": sp_q,
        })
        if (idx + 1) % 600 == 0:
            print(f"  bound {idx + 1}/{pool_size} ({time.time() - t0:.1f}s)", flush=True)
    os.makedirs(os.path.dirname(pool_path), exist_ok=True)
    torch.save(pool, pool_path)
    print(f"[Pool] Saved {len(pool)} episodes to {pool_path} in {time.time() - t0:.1f}s", flush=True)
    return pool


def encode_item_for_mode(item: Dict, mode: str, tok, model, max_len: int):
    ctx = "" if item["context"] == "(no context)" else item["context"]
    q = item["question"]
    tgt = item["target"]

    if mode == "std":
        prefix = format_trace_prompt(ctx, q)
        p_ids = tok(prefix, add_special_tokens=False).input_ids
        t_ids = tok(tgt, add_special_tokens=False).input_ids + [tok.eos_token_id]
        ids = (p_ids + t_ids)[:max_len]
        lab = ([-100] * len(p_ids) + t_ids)[:max_len]
        return {"input_ids": ids, "labels": lab, "prefix_len": min(len(p_ids), max_len)}

    if mode == "kllm":
        ep = bind_episode_kllm(ctx, q, item["spans_ctx"], item["spans_q"], format_trace_prompt)
        k_tgt = align_target_kllm(tgt, ep)
        p_ids = tok(ep.blinded_prompt, add_special_tokens=False).input_ids
        t_ids = tok(k_tgt, add_special_tokens=False).input_ids + [tok.eos_token_id]
        ids = (p_ids + t_ids)[:max_len]
        lab = ([-100] * len(p_ids) + t_ids)[:max_len]
        return {"input_ids": ids, "labels": lab, "prefix_len": min(len(p_ids), max_len)}

    assert mode == "gaugecore"
    ep = bind_episode_with_spans(
        ctx, q, item["spans_ctx"], item["spans_q"], tok,
        model.sym_sg_id, model.sym_pl_id, format_trace_prompt,
    )
    blind_t, meta_t = align_target_symbols(tgt, ep.canon_to_id, ep.id_to_sg, ep.id_to_pl)
    t_ids, t_syms = tokenize_with_sym_ids(blind_t, meta_t, tok, model.sym_sg_id, model.sym_pl_id)
    t_ids = t_ids + [model.eos_id]
    t_syms = t_syms + [0]

    P = len(ep.input_ids)
    ids = (ep.input_ids + t_ids)[:max_len]
    syms = (ep.sym_ids + t_syms)[:max_len]
    v_lab = ([-100] * P + t_ids)[:max_len]
    # Symbol pointer target ONLY on target positions where token is [SYM] or [SYM_PL]
    s_lab = ([-100] * P + [s if s > 0 else -100 for s in t_syms])[:max_len]
    return {
        "input_ids": ids,
        "sym_ids": syms,
        "vocab_labels": v_lab,
        "sym_labels": s_lab,
        "prefix_len": min(P, max_len),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["std", "kllm", "gaugecore"], required=True)
    ap.add_argument("--track", choices=["v1", "v2", "v3", "v4", "v5", "v6"], default="v1")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--base", default="SimpleStories/SimpleStories-30M")
    ap.add_argument("--router_ckpt", default="checkpoints/sym_router_ss30m.pt")
    ap.add_argument("--init_from", default="", help="Optional unified checkpoint dir to warm-start weights from (fresh optimizer/schedule)")
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=1, help="Gradient accumulation micro-steps (effective bs = bs * grad_accum)")
    ap.add_argument("--bf16", action="store_true", help="Enable bfloat16 autocast on Llama layers while keeping GaugeCore equivariant modules in fp32")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--module_lr", type=float, default=6e-4)
    ap.add_argument("--pool_size", type=int, default=3200)
    ap.add_argument("--max_len", type=int, default=384)
    ap.add_argument("--p_unans", type=float, default=0.40)
    ap.add_argument("--p_closed", type=float, default=0.08)
    ap.add_argument("--untyped_p", type=float, default=0.35)
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--rand_K", action="store_true", help="Sample K in {K-2, K, K+2} during GaugeCore training")
    ap.add_argument("--fp_weight", type=float, default=0.02)
    ap.add_argument("--no_zero_dilution", action="store_true")
    ap.add_argument("--dual_ent", action="store_true", help="Use dual zero-dilution cross-sentence entity heads")
    ap.add_argument("--copy_head", action="store_true", help="Enable O(d_e)-invariant EquivCopyHead for verbatim predicate copying")
    ap.add_argument("--ptr_mode", choices=["dual", "reg_only", "copy_only"], default="dual")
    ap.add_argument("--eval_n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--resume", action="store_true", help="Resume from checkpoints/{tag} trainer_state.pt if present")
    ap.add_argument("--chunk_steps", type=int, default=0, help="Stop after this many steps in this invocation (0 = run to --steps)")
    ap.add_argument("--skip_eval", action="store_true", help="Skip eval after saving checkpoint")
    ap.add_argument("--eval_only", action="store_true", help="Load checkpoints/{tag} and run eval only")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
    traingen.ARITH_STEPS = True
    traingen.UNTYPED_P = args.untyped_p
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    OUT = f"results/gaugecore/{args.tag}"
    os.makedirs(OUT, exist_ok=True)
    log_f = open(f"{OUT}/train.log", "a" if (args.resume or args.eval_only) else "w")

    def P(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        log_f.write(s + "\n")
        log_f.flush()

    ckpt_dir = f"checkpoints/{args.tag}"
    if not os.path.exists(args.router_ckpt):
        import subprocess
        P(f"[AutoRouter] {args.router_ckpt} missing; training NeuralSymRouter for {args.base}...")
        os.makedirs(os.path.dirname(args.router_ckpt) or ".", exist_ok=True)
        subprocess.run(
            [
                sys.executable, "scripts/train_sym_router.py",
                "--base", args.base, "--n_train", "3600", "--n_val", "400",
                "--epochs", "18", "--out", args.router_ckpt,
            ],
            check=True,
        )
    router, prefix_enc, tok_r = load_router(args.router_ckpt, args.base, device)

    train_secs = 0.0
    if args.eval_only:
        from kfr.gauge_eval import load_unified_checkpoint
        mode_loaded, model, tok, meta = load_unified_checkpoint(ckpt_dir, device)
        assert mode_loaded == args.mode, f"Mode mismatch: {mode_loaded} vs {args.mode}"
        P(f"=== EVAL_ONLY {args.tag} | mode={args.mode} eval_n={args.eval_n} device={device} ===")
    else:
        use_bf16 = bool(args.bf16 and (device.type == "cuda" or torch.cpu.is_bf16_supported()))
        P(f"=== TRAIN {args.tag} | mode={args.mode} track={args.track} steps={args.steps} bs={args.bs}x{args.grad_accum} bf16={use_bf16} seed={args.seed} resume={args.resume} device={device} ===")
        base_slug = "" if args.base == "SimpleStories/SimpleStories-30M" else "_" + args.base.split("/")[-1].lower().replace("-", "_").replace(".", "_")
        pool_path = f"checkpoints/pool_{args.track}_n{args.pool_size}_s0{base_slug}.pt"
        pool = build_or_load_pool(
            pool_path, args.pool_size, args.track, 0, args.p_unans, args.p_closed,
            router, prefix_enc, tok_r, device,
        )

        state_path = os.path.join(ckpt_dir, "trainer_state.pt")
        if args.resume and os.path.exists(state_path):
            from kfr.gauge_eval import load_unified_checkpoint
            _, model, tok, _ = load_unified_checkpoint(ckpt_dir, device)
            P(f"[Resume] Loaded model weights from {ckpt_dir}")
        elif args.init_from and os.path.exists(args.init_from):
            from kfr.gauge_eval import load_unified_checkpoint
            _, model, tok, _ = load_unified_checkpoint(args.init_from, device)
            P(f"[WarmStart] Loaded initial model weights from {args.init_from}")
        else:
            tok = AutoTokenizer.from_pretrained(args.base)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            base_model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.float32).to(device)
            if args.mode == "kllm":
                add_kllm_tokens(base_model, tok)
                model = base_model
            elif args.mode == "gaugecore":
                split_l = len(base_model.model.layers) // 2
                model = GaugeCoreLM(
                    base_model, tok, split_layer=split_l, n_slots=4, d_e_min=64, default_K=args.K,
                    use_zero_dilution=(not args.no_zero_dilution), ptr_mode=args.ptr_mode,
                    dual_ent_heads=args.dual_ent, use_copy_head=args.copy_head,
                ).to(device)
            else:
                model = base_model

        t_enc = time.time()
        encoded_pool = [encode_item_for_mode(it, args.mode, tok, model, args.max_len) for it in pool]
        P(f"Encoded {len(encoded_pool)} items for mode={args.mode} in {time.time() - t_enc:.1f}s")

        if args.mode == "gaugecore":
            new_mods = [model.prefix_loop, model.causal_couplers, model.ptr_head]
            if getattr(model, "copy_head", None) is not None:
                new_mods.append(model.copy_head)
            new_mod_ids = {id(p) for m in new_mods for p in m.parameters()}
            base_params = [p for p in model.parameters() if p.requires_grad and id(p) not in new_mod_ids]
            new_params = [p for p in model.parameters() if p.requires_grad and id(p) in new_mod_ids]
            param_groups = [
                {"params": base_params, "lr": args.lr, "weight_decay": 0.01},
                {"params": new_params, "lr": args.module_lr, "weight_decay": 0.01},
            ]
            n_tot = sum(p.numel() for p in model.parameters())
            n_new = sum(p.numel() for p in new_params)
            P(f"Params: total={n_tot/1e6:.2f}M (base={(n_tot-n_new)/1e6:.2f}M, gaugecore_modules={n_new/1e6:.2f}M)")
        else:
            param_groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr, "weight_decay": 0.01}]
            P(f"Params: total={sum(p.numel() for p in model.parameters())/1e6:.2f}M")

        opt = torch.optim.AdamW(param_groups)
        warm = max(20, args.steps // 20)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1.0 + math.cos(math.pi * min(s, args.steps) / max(args.steps, 1))),
        )
        tr_rng = random.Random(f"train-{args.seed}")
        start_step = 0
        ema_loss = None
        ema_ptr = None
        if args.resume and os.path.exists(state_path):
            st = torch.load(state_path, map_location="cpu", weights_only=False)
            opt.load_state_dict(st["opt"])
            sched.load_state_dict(st["sched"])
            tr_rng.setstate(st["tr_rng"])
            start_step = st["step"]
            ema_loss = st.get("ema_loss")
            ema_ptr = st.get("ema_ptr")
            P(f"[Resume] Restored exact trainer state at step {start_step}/{args.steps} (ema={ema_loss})")

        end_step = args.steps if args.chunk_steps <= 0 else min(args.steps, start_step + args.chunk_steps)
        model.train()
        t0 = time.time()
        pad_id = tok.pad_token_id

        for step in range(start_step + 1, end_step + 1):
            opt.zero_grad(set_to_none=True)
            cur_l = 0.0
            stats: Dict[str, float] = {}
            for _micro in range(args.grad_accum):
                batch = [encoded_pool[tr_rng.randrange(len(encoded_pool))] for _ in range(args.bs)]
                L = max(len(x["input_ids"]) for x in batch)
                L = ((L + 15) // 16) * 16

                ids = torch.full((args.bs, L), pad_id, dtype=torch.long)
                att = torch.zeros((args.bs, L), dtype=torch.long)
                for j, x in enumerate(batch):
                    n = len(x["input_ids"])
                    ids[j, :n] = torch.tensor(x["input_ids"], dtype=torch.long)
                    att[j, :n] = 1

                if args.mode == "gaugecore":
                    syms = torch.zeros((args.bs, L), dtype=torch.long)
                    vlab = torch.full((args.bs, L), -100, dtype=torch.long)
                    slab = torch.full((args.bs, L), -100, dtype=torch.long)
                    plens = [x["prefix_len"] for x in batch]
                    for j, x in enumerate(batch):
                        n = len(x["input_ids"])
                        syms[j, :n] = torch.tensor(x["sym_ids"], dtype=torch.long)
                        vlab[j, :n] = torch.tensor(x["vocab_labels"], dtype=torch.long)
                        slab[j, :n] = torch.tensor(x["sym_labels"], dtype=torch.long)
                    K_step = tr_rng.choice([max(2, args.K - 2), args.K, args.K + 2]) if (args.rand_K and args.K > 0) else args.K
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        loss, m_stats = model.compute_loss(
                            ids.to(device), syms.to(device), att.to(device), plens,
                            vlab.to(device), slab.to(device), K=K_step, fp_weight=args.fp_weight,
                        )
                else:
                    lab = torch.full((args.bs, L), -100, dtype=torch.long)
                    for j, x in enumerate(batch):
                        n = len(x["labels"])
                        lab[j, :n] = torch.tensor(x["labels"], dtype=torch.long)
                    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                        logits = model(input_ids=ids.to(device), attention_mask=att.to(device)).logits
                    v_log = logits[:, :-1].float()
                    v_tgt = lab[:, 1:].to(device)
                    keep = v_tgt != -100
                    loss = F.cross_entropy(v_log[keep], v_tgt[keep])
                    m_stats = {"loss": float(loss.item())}

                (loss / args.grad_accum).backward()
                cur_l += float(loss.item()) / args.grad_accum
                for sk, sv in m_stats.items():
                    stats[sk] = stats.get(sk, 0.0) + float(sv) / args.grad_accum

            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            if args.mode == "gaugecore":
                cur_ptr = stats["loss_ptr"]
                ema_ptr = cur_ptr if ema_ptr is None else 0.95 * ema_ptr + 0.05 * cur_ptr
            ema_loss = cur_l if ema_loss is None else 0.95 * ema_loss + 0.05 * cur_l
            if step == start_step + 1 or step % 50 == 0 or step == end_step:
                extra = (f" v={stats['loss_vocab']:.3f} ptr={ema_ptr:.3f} fp={stats['fp_loss']:.4f} fz={stats['far_zero_ent']:.3f}"
                         if args.mode == "gaugecore" else "")
                P(f"step {step:4d}/{args.steps} | loss={cur_l:.4f} ema={ema_loss:.4f}{extra} | {time.time() - t0:.0f}s")

        train_secs = round(time.time() - t0, 1)
        if args.save or end_step < args.steps:
            save_unified_checkpoint(ckpt_dir, args.mode, model, tok, {
                "base": args.base, "track": args.track, "steps": end_step, "target_steps": args.steps,
                "seed": args.seed, "K": args.K, "use_zero_dilution": not args.no_zero_dilution,
                "ptr_mode": args.ptr_mode, "dual_ent_heads": args.dual_ent,
                "use_copy_head": args.copy_head,
            })
            torch.save({
                "step": end_step, "opt": opt.state_dict(), "sched": sched.state_dict(),
                "tr_rng": tr_rng.getstate(), "ema_loss": ema_loss, "ema_ptr": ema_ptr,
            }, state_path)
            P(f"Saved checkpoint + trainer_state at step {end_step}/{args.steps} to {ckpt_dir}")
        del opt, encoded_pool
        gc.collect()

        if args.skip_eval or end_step < args.steps:
            P(f"Chunk finished at step {end_step}/{args.steps} ({train_secs}s). Run again with --resume to continue.")
            return

    # Evaluate on KFR-Diag (exact same seed=0 benchmark!) + reading_heldout (seed=123!)
    model.eval()
    t_ev = time.time()
    kfr_items = Bench.build(n_per_task=args.eval_n, seed=0)
    head, table, recs = evaluate_unified(
        args.mode, model, tok, kfr_items, router, prefix_enc, tok_r, device,
        style="trace", max_new_tokens=135, K=args.K, use_res_halt=True,
    )
    rh_items = build_reading_heldout_items(n=30, seed=123)
    _, _, rh_recs = evaluate_unified(
        args.mode, model, tok, rh_items, router, prefix_enc, tok_r, device,
        style="trace", max_new_tokens=85, K=args.K, use_res_halt=True,
    )
    rh_res = {}
    for v in ("F", "CF"):
        rr = [r for r in rh_recs if r["variant"] == v]
        rh_res[v] = round(sum(r["label"] == "correct" for r in rr) / max(len(rr), 1), 3)

    res = {
        "tag": args.tag,
        "args": vars(args),
        "headline": head,
        "reading_heldout": rh_res,
        "table": table,
        "train_seconds": train_secs,
        "eval_seconds": round(time.time() - t_ev, 1),
    }
    with open(f"{OUT}/eval.json", "w") as f:
        json.dump(res, f, indent=2)
    with open(f"{OUT}/records.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    with open(f"{OUT}/reading_records.jsonl", "w") as f:
        for r in rh_recs:
            f.write(json.dumps(r) + "\n")

    P("KFR HEADLINE:", json.dumps(head))
    P("READING_HELDOUT:", json.dumps(rh_res))
    for t in ("chain", "rules", "arith", "lookup"):
        row = {v: table.get(f"{t}/{v}", {}).get("correct", None) for v in ("F", "CF", "N", "MISS_F", "MISS_N")}
        P(f"  {t:8s}: {json.dumps(row)}")
    P(f"DONE {args.tag} (train={train_secs}s, eval={res['eval_seconds']}s)")


if __name__ == "__main__":
    main()
